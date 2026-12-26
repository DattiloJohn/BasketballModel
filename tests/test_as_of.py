"""Tests for src.warehouse.as_of, the timed predictions and the fetch stamps (synthetic, in memory)."""

from __future__ import annotations

import unittest
from datetime import UTC, date, datetime

import duckdb
import pandas as pd

from dashboards import build_betting_roi_dashboard as rd
from src.modeling import predict
from src.nba import fetch_game_logs, fetch_schedule
from src.warehouse import as_of, daily_update
from src.warehouse.warehouse import bootstrap, validate_warehouse
from src.warehouse.warehouse_meta import to_utc_column
from tests.support import query_int, query_value

NOW = datetime(2026, 11, 2, 12, 0, tzinfo=UTC)
TIPOFF = datetime(2026, 11, 3, 0, 0, tzinfo=UTC)


def connection_with_schemas() -> duckdb.DuckDBPyConnection:
    connection = duckdb.connect()
    bootstrap(connection)
    return connection


def checks(issues: list[as_of.TimingIssue]) -> set[tuple[str, str]]:
    return {(issue.table, issue.check) for issue in issues}


class TestTimingIssues(unittest.TestCase):
    def setUp(self) -> None:
        self.connection = connection_with_schemas()

    def test_legacy_rows_are_counted_and_new_rows_without_a_time_are_flagged(self) -> None:
        self.connection.execute("""
            CREATE TABLE bronze.nba_team_game_log AS SELECT * FROM (VALUES
                (DATE '2026-10-20', CAST(NULL AS TIMESTAMPTZ)),
                (DATE '2026-11-01', TIMESTAMPTZ '2026-11-02 08:00:00+00'),
                (DATE '2026-11-01', CAST(NULL AS TIMESTAMPTZ))
            ) AS t(game_date, fetched_at)""")
        issues = as_of.timing_issues(self.connection, now=NOW)
        self.assertEqual(checks(issues), {("bronze.nba_team_game_log", "unstamped")})
        report = {timing.table: timing for timing in as_of.timing_report(self.connection)}
        timing = report["bronze.nba_team_game_log"]
        self.assertEqual((timing.stamped, timing.legacy), (1, 1))

    def test_missing_column_wrong_type_and_future_times_are_flagged(self) -> None:
        self.connection.execute("CREATE TABLE bronze.nba_team_misc (game_date DATE)")
        self.connection.execute(
            "CREATE TABLE bronze.nba_schedule (game_date_est DATE, fetched_at TIMESTAMP)"
        )
        self.connection.execute(
            "CREATE TABLE bronze.espn_injury_reports AS "
            "SELECT TIMESTAMPTZ '2026-11-03 12:00:00+00' AS fetched_at"
        )
        found = checks(as_of.timing_issues(self.connection, now=NOW))
        self.assertEqual(
            found,
            {
                ("bronze.nba_team_misc", "time column"),
                ("bronze.nba_schedule", "time type"),
                ("bronze.espn_injury_reports", "future"),
            },
        )

    def test_an_unregistered_fetched_table_is_flagged(self) -> None:
        issues = as_of.coverage_issues(["bronze.nba_schedule", "bronze.new_feed"])
        self.assertEqual(checks(issues), {("bronze.new_feed", "registered")})

    def test_every_daily_update_fetch_writes_a_registered_source(self) -> None:
        written = daily_update.fetched_tables()
        self.assertIn("bronze.nba_player_bio", written)
        self.assertEqual(as_of.coverage_issues(written), [])

    def test_validate_warehouse_reports_timing_issues(self) -> None:
        self.connection.execute(
            "CREATE TABLE bronze.nba_team_misc (game_id VARCHAR, team_id BIGINT, game_date DATE)"
        )
        found = {
            (issue.table, issue.check)
            for issue in validate_warehouse(self.connection, ["bronze.new_feed"])
        }
        self.assertIn(("bronze.nba_team_misc", "time column"), found)
        self.assertIn(("bronze.new_feed", "registered"), found)


def upcoming(connection: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    """Two upcoming games: 001 tips off at TIPOFF, 002 tipped off an hour before NOW."""
    connection.execute("""
        CREATE TABLE silver.upcoming_games AS SELECT * FROM (VALUES
            ('001', TIMESTAMP '2026-11-03 00:00:00'),
            ('002', TIMESTAMP '2026-11-02 11:00:00')
        ) AS t(game_id, tipoff_utc)""")
    return pd.DataFrame(
        {
            "game_id": ["001", "002"],
            "game_date": [date(2026, 11, 2)] * 2,
            "home_team": ["BOS", "NYK"],
            "away_team": ["MIA", "PHI"],
            "home_win_probability": [0.6, 0.55],
            "elo_prob_home": [0.58, 0.5],
        }
    )


class TestTimedPredictions(unittest.TestCase):
    def setUp(self) -> None:
        self.connection = connection_with_schemas()
        self.games = upcoming(self.connection)
        self.connection.execute(
            "CREATE TABLE bronze.espn_injury_reports AS "
            "SELECT TIMESTAMPTZ '2026-11-02 10:00:00+00' AS fetched_at"
        )

    def save(self, at: datetime, probability: float = 0.6) -> int:
        games = self.games.assign(home_win_probability=probability)
        return predict.save_predictions(
            self.connection, games, date(2026, 11, 1), "m", predicted_at=at
        )

    def test_saves_times_and_skips_games_that_have_tipped_off(self) -> None:
        self.assertEqual(self.save(NOW), 1)
        row = self.connection.execute(
            "SELECT game_id, tipoff_utc, lead_minutes, inputs_as_of FROM meta.game_predictions"
        ).fetchone()
        assert row is not None
        self.assertEqual(row[0], "001")
        self.assertEqual(row[1], TIPOFF)
        self.assertEqual(row[2], 12 * 60)
        self.assertEqual(row[3], datetime(2026, 11, 2, 10, 0, tzinfo=UTC))

    def test_refuses_a_prediction_made_before_its_inputs(self) -> None:
        with self.assertRaises(ValueError):
            self.save(datetime(2026, 11, 2, 9, 0, tzinfo=UTC))

    def test_prediction_at_lead_takes_the_latest_prediction_made_in_time(self) -> None:
        self.save(datetime(2026, 11, 2, 18, 0, tzinfo=UTC), 0.6)
        self.save(datetime(2026, 11, 2, 22, 30, tzinfo=UTC), 0.7)
        chances = {
            lead: as_of.prediction_at_lead(self.connection, lead, "m")["home_win_probability"]
            .round(2)
            .tolist()
            for lead in (360, 120, 60, 0)
        }
        self.assertEqual(chances, {360: [0.6], 120: [0.6], 60: [0.7], 0: [0.7]})
        self.assertTrue(as_of.prediction_at_lead(self.connection, 600, "m").empty)

    def test_a_prediction_after_tip_off_is_flagged(self) -> None:
        self.save(NOW)
        self.connection.execute(
            "UPDATE meta.game_predictions SET predicted_at = tipoff_utc + INTERVAL 5 MINUTE"
        )
        self.assertIn(
            ("meta.game_predictions", "after tip-off"),
            checks(as_of.prediction_issues(self.connection)),
        )

    def test_an_older_table_becomes_utc_with_its_tip_offs(self) -> None:
        self.connection.execute("""
            CREATE TABLE meta.game_predictions AS SELECT
                TIMESTAMP '2026-11-02 14:00:00' AS predicted_at, 'm' AS model,
                DATE '2026-11-01' AS fitted_through, '001' AS game_id,
                DATE '2026-11-02' AS game_date, 'BOS' AS home_team, 'MIA' AS away_team,
                0.6 AS home_win_probability, 0.58 AS elo_prob_home""")
        self.connection.execute(
            "CREATE TABLE bronze.nba_schedule AS "
            "SELECT '001' AS game_id, TIMESTAMP '2026-11-03 00:00:00' AS tipoff_utc"
        )
        predict.ensure_predictions_table(self.connection)
        predicted_at, lead = self.connection.execute(
            "SELECT predicted_at, lead_minutes FROM meta.game_predictions"
        ).fetchone() or (None, None)
        self.assertEqual(predicted_at, datetime(2026, 11, 2, 19, 0, tzinfo=UTC))  # 14:00 EST
        self.assertEqual(lead, 5 * 60)


class TestFetchStamps(unittest.TestCase):
    def setUp(self) -> None:
        self.connection = connection_with_schemas()

    def test_schedule_rows_are_stamped_in_utc(self) -> None:
        frame = pd.DataFrame(
            [{column: None for column in fetch_schedule.COLUMNS if column != "fetched_at"}]
        ).assign(game_id="001", season=2026, game_date_est="2026-11-02")
        fetch_schedule.load_into(self.connection, frame, fetched_at=NOW)
        stamped = query_value(self.connection, "SELECT fetched_at FROM bronze.nba_schedule")
        self.assertEqual(stamped, NOW)

    def test_game_logs_keep_old_rows_unstamped_and_stamp_new_ones(self) -> None:
        old = {column: None for column in fetch_game_logs.stored_columns("team")}
        old.pop("fetched_at")
        self.connection.execute(fetch_game_logs.create_table_sql("team").replace(
            ",\n    fetched_at TIMESTAMPTZ", ""
        ))  # fmt: skip
        self.connection.execute(
            "INSERT INTO bronze.nba_team_game_log (game_id, team_id, game_date) "
            "VALUES ('001', 1, DATE '2026-10-20')"
        )
        new = pd.DataFrame([old]).assign(game_id="002", team_id=1, game_date=date(2026, 11, 1))
        self.assertEqual(fetch_game_logs.load_into(self.connection, "team", new, fetched_at=NOW), 1)
        rows = self.connection.execute(
            "SELECT game_id, fetched_at FROM bronze.nba_team_game_log ORDER BY game_id"
        ).fetchall()
        self.assertEqual(rows, [("001", None), ("002", NOW)])

    def test_naive_local_meta_times_become_utc(self) -> None:
        self.connection.execute(
            "CREATE TABLE meta.old_log AS SELECT TIMESTAMP '2026-07-01 12:00:00' AS loaded_at"
        )
        self.assertTrue(to_utc_column(self.connection, "meta.old_log", "loaded_at"))
        self.assertFalse(to_utc_column(self.connection, "meta.old_log", "loaded_at"))
        self.assertEqual(
            query_value(self.connection, "SELECT loaded_at FROM meta.old_log"),
            datetime(2026, 7, 1, 16, 0, tzinfo=UTC),  # 12:00 EDT
        )
        self.assertEqual(
            query_int(
                self.connection,
                "SELECT count(*) FROM information_schema.columns "
                "WHERE table_name = 'build_state' AND data_type = 'TIMESTAMP WITH TIME ZONE'",
            ),
            1,
        )


class TestDashboardChances(unittest.TestCase):
    def test_a_logged_prediction_replaces_the_final_one_at_its_lead(self) -> None:
        model = {"p": [5000, 6000, 7000], "logged": [[[1, 5500]], []]}
        self.assertEqual(rd.chances_at(model, 0), [5000, 5500, 7000])
        self.assertEqual(rd.chances_at(model, 1), [5000, 6000, 7000])
        self.assertEqual(rd.chances_at({"p": [1], "logged": []}, 0), [1])  # not a logged model


if __name__ == "__main__":
    unittest.main()
