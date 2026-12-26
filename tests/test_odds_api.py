"""Tests for the Odds API load, match and close: synthetic feeds, in-memory DuckDB, no network."""

from __future__ import annotations

import inspect
import json
import tempfile
import unittest
from pathlib import Path
from typing import Any
from unittest import mock

import duckdb
import pandas as pd

from src.odds import odds_api_close as close
from src.odds import odds_api_load as load
from src.odds import odds_api_match as match
from src.warehouse.warehouse_meta import materialize_table
from tests.support import query_int, query_value

BOS, NYK, LAC = 1610612738, 1610612752, 1610612746
TEAMS = {"Boston Celtics": BOS, "New York Knicks": NYK, "LA Clippers": LAC}


def _book(key: str, home: str, away: str, home_price: int, away_price: int) -> dict[str, object]:
    return {
        "key": key,
        "last_update": "2024-11-01T23:20:00Z",
        "markets": [
            {
                "key": "h2h",
                "last_update": "2024-11-01T23:20:00Z",
                "outcomes": [
                    {"name": home, "price": home_price},
                    {"name": away, "price": away_price},
                ],
            }
        ],
    }


def _event(
    event_id: str, home: str, away: str, books: list[dict[str, object]], commence: str
) -> dict[str, object]:
    return {
        "id": event_id,
        "sport_key": "basketball_nba",
        "commence_time": commence,
        "home_team": home,
        "away_team": away,
        "bookmakers": books,
    }


def _record(requested: str, snapshot: str, events: list[dict[str, object]]) -> dict[str, object]:
    return {
        "requested": requested,
        "remaining": "1000",
        "snapshot": {"timestamp": snapshot, "data": events},
    }


COMMENCE = "2024-11-02T00:00:00Z"
"""Tip-off of the synthetic game: 8 pm New York on 2024-11-01."""


def _feed() -> list[dict[str, object]]:
    """Two snapshots of one game (the second lists the event twice) and one after tip-off."""
    early = [_event("e1", "Boston Celtics", "New York Knicks", [
        _book("draftkings", "Boston Celtics", "New York Knicks", -200, 170),
        _book("fanduel", "Boston Celtics", "New York Knicks", -190, 160),
    ], COMMENCE)]  # fmt: skip
    late_books = [
        _book("draftkings", "Boston Celtics", "New York Knicks", -220, 185),
        _book("fanduel", "Boston Celtics", "New York Knicks", -210, 175),
        _book("betmgm", "Boston Celtics", "New York Knicks", 300, -400),  # an outlier
    ]
    late = [
        _event("e1", "Boston Celtics", "New York Knicks", late_books, COMMENCE),
        _event("e1", "Boston Celtics", "New York Knicks", late_books[:1], COMMENCE),
    ]
    in_play = [_event("e1", "Boston Celtics", "New York Knicks", [
        _book("draftkings", "Boston Celtics", "New York Knicks", -2000, 1000),
    ], COMMENCE)]  # fmt: skip
    return [
        _record("2024-11-01T23:00:00Z", "2024-11-01T22:55:00Z", early),
        _record("2024-11-02T00:00:00Z", "2024-11-01T23:55:00Z", late),
        _record("2024-11-02T01:00:00Z", "2024-11-02T00:55:00Z", in_play),
    ]


def _write(records: list[dict[str, object]]) -> Path:
    path = Path(tempfile.mkdtemp()) / "pull.jsonl"
    path.write_text("".join(json.dumps(record) + "\n" for record in records))
    return path


class TestLoad(unittest.TestCase):
    def setUp(self) -> None:
        self.connection = duckdb.connect()

    def test_loads_every_instant_listing_and_price(self) -> None:
        summary = load.load_file(_write(_feed()), self.connection)
        self.assertEqual(summary.instants, 3)
        self.assertEqual(summary.event_listings, 4)
        self.assertEqual(summary.price_rows, 2 * (2 + 3 + 1 + 1))
        self.assertEqual(
            query_int(
                self.connection, "SELECT max(copies_in_snapshot) FROM silver.odds_api_events"
            ),
            2,
        )

    def test_an_outcome_naming_neither_team_is_refused(self) -> None:
        bad = _feed()
        event = bad[0]["snapshot"]["data"][0]  # type: ignore[index]
        event["bookmakers"][0]["markets"][0]["outcomes"][0]["name"] = "Somebody"
        with self.assertRaisesRegex(ValueError, "neither team"):
            load.load_file(_write(bad), self.connection)

    def test_a_failure_while_publishing_keeps_all_three_old_tables(self) -> None:
        load.load_file(_write(_feed()[:1]), self.connection)
        counts = [f"SELECT count(*) FROM {build.table}" for build in
                  (load.BRONZE_BUILD, load.EVENTS_BUILD, load.PRICES_BUILD)]  # fmt: skip
        before = [query_int(self.connection, sql) for sql in counts]

        def fails_on_prices(connection: duckdb.DuckDBPyConnection, build: Any, sql: str) -> int:
            if build is load.PRICES_BUILD:
                raise RuntimeError("stopped")
            return materialize_table(connection, build, sql)

        with (
            mock.patch.object(load, "materialize_table", fails_on_prices),
            self.assertRaisesRegex(RuntimeError, "stopped"),
        ):
            load.load_file(_write(_feed()), self.connection)
        self.assertEqual([query_int(self.connection, sql) for sql in counts], before)

    def test_a_repeated_instant_is_refused_and_nothing_is_published(self) -> None:
        records = _feed()
        with self.assertRaisesRegex(load.StagingError, "duplicate"):
            load.load_file(_write([*records, records[0]]), self.connection)
        self.assertEqual(
            query_int(
                self.connection,
                "SELECT count(*) FROM information_schema.tables "
                "WHERE table_name = 'odds_api_h2h_prices'",
            ),
            0,
        )


def _schedule_games(*rows: tuple[str, str, str, int, int, int]) -> pd.DataFrame:
    return pd.DataFrame(
        rows,
        columns=[
            "game_id",
            "game_date",
            "tipoff_utc",
            "game_status",
            "home_team_id",
            "away_team_id",
        ],
    )


def _events(*rows: tuple[str, str, str, str, int]) -> pd.DataFrame:
    return pd.DataFrame(
        rows, columns=["event_id", "commence_ts", "home_team", "away_team", "n_instants"]
    )


class TestMatch(unittest.TestCase):
    def test_roles_tiers_and_aliases(self) -> None:
        games = _schedule_games(
            ("001", "2024-11-01", "2024-11-02 00:00", 3, BOS, NYK),
            ("002", "2024-11-03", "2024-11-03 23:30", 3, LAC, BOS),
            ("003", "2024-11-05", "2024-11-06 00:00", 1, NYK, BOS),
        )
        events = _events(
            ("a", COMMENCE, "Boston Celtics", "New York Knicks", 20),
            ("b", "2024-11-02T01:00:00Z", "Boston Celtics", "New York Knicks", 3),
            ("c", "2024-11-03T23:30:00Z", "Boston Celtics", "Los Angeles Clippers", 20),
            ("d", "2024-11-05T00:00:00Z", "New York Knicks", "Boston Celtics", 20),
            ("e", "2024-12-25T17:00:00Z", "New York Knicks", "Boston Celtics", 5),
            ("f", COMMENCE, "Seattle SuperSonics", "Boston Celtics", 5),
        )
        matched = match.match_events(events, games, TEAMS).set_index("event_id")
        self.assertEqual(matched.loc["a", "role"], "primary")
        self.assertEqual(matched.loc["b", "role"], "secondary")
        self.assertEqual(matched.loc["b", "game_id"], "001")
        self.assertEqual(matched.loc["c", "game_id"], "002")
        self.assertTrue(matched.loc["c", "home_away_swapped"])
        self.assertEqual(matched.loc["d", "role"], "unplayed")
        self.assertEqual(matched.loc["d", "match_tier"], "adjacent_day")
        self.assertEqual(matched.loc["e", "reason"], match.REASON_NO_GAME)
        self.assertEqual(matched.loc["f", "reason"], match.REASON_UNMAPPED)


class TestPrices(unittest.TestCase):
    def test_conversions(self) -> None:
        prices = pd.Series([-200.0, 150.0])
        self.assertEqual(close.american_to_probability(prices).round(4).tolist(), [0.6667, 0.4])
        decimal = close.american_to_decimal(prices)
        self.assertEqual(decimal.tolist(), [1.5, 2.5])
        self.assertEqual(close.decimal_to_american(decimal).tolist(), [-200.0, 150.0])

    def test_a_pair_summing_outside_the_valid_range_is_invalid(self) -> None:
        rows = pd.DataFrame({"home_price": [-110, -10000], "away_price": [-110, -10000]})
        flagged = close.add_prices_and_validity(rows)
        self.assertEqual(flagged["invalid"].tolist(), [False, True])


class TestClose(unittest.TestCase):
    def setUp(self) -> None:
        self.connection = duckdb.connect()
        load.load_file(_write(_feed()), self.connection)
        self.connection.execute("""
            CREATE TABLE bronze.nba_schedule AS SELECT '0022400001' AS game_id,
                2024 AS season, TIMESTAMPTZ '2024-11-02 00:00:00+00' AS tipoff_utc,
                CAST(1610612738 AS BIGINT) AS home_team_id, CAST(1610612752 AS BIGINT) AS away_team_id
        """)
        self.connection.execute("""
            CREATE TABLE bronze.nba_team_game_log AS SELECT * FROM (VALUES
                ('Boston Celtics', CAST(1610612738 AS BIGINT), DATE '2024-11-01'),
                ('New York Knicks', CAST(1610612752 AS BIGINT), DATE '2024-11-01'))
                AS t(team_name, team_id, game_date)
        """)
        self.connection.execute("""
            CREATE TABLE silver.odds_api_event_games AS SELECT 'e1' AS event_id,
                '0022400001' AS game_id, 'primary' AS role,
                TIMESTAMPTZ '2024-11-02 00:00:00+00' AS tipoff_utc
        """)
        self.closes = close.build_book_closes(self.connection).set_index("bookmaker_key")

    def test_the_close_is_the_last_snapshot_before_tipoff(self) -> None:
        self.assertEqual(self.closes.loc["draftkings", "home_price"], -220)
        lead = self.closes["lead_minutes"].to_dict()["draftkings"]
        self.assertAlmostEqual(lead, 5.0)

    def test_an_in_play_snapshot_is_never_a_close(self) -> None:
        self.assertTrue((self.closes["home_price"] > -2000).all())

    def test_an_outlier_book_is_left_out_of_the_consensus(self) -> None:
        self.assertTrue(self.closes.loc["betmgm", "outlier"])
        games = close.consensus(self.closes.reset_index())
        self.assertEqual(games["n_books"].iloc[0], 2)
        self.assertGreater(games["home_prob_novig"].iloc[0], 0.6)

    def test_home_and_away_follow_the_schedule_not_the_feed(self) -> None:
        self.connection.execute(
            "UPDATE bronze.nba_schedule SET home_team_id = 1610612752, away_team_id = 1610612738"
        )
        swapped = close.build_book_closes(self.connection).set_index("bookmaker_key")
        self.assertEqual(swapped.loc["draftkings", "home_price"], 185)

    def test_a_lead_moves_the_cutoff_and_zero_is_the_close(self) -> None:
        zero = close.build_book_closes(self.connection, 0).set_index("bookmaker_key")
        self.assertEqual(zero.loc["draftkings", "home_price"], -220)
        earlier = close.build_book_closes(self.connection, 60).set_index("bookmaker_key")
        self.assertLess(earlier["close_ts"].max(), zero["close_ts"].max())
        self.assertTrue((earlier["lead_minutes"] >= 0).all())

    def test_a_played_games_sides_follow_silver_games_where_a_neutral_game_differs(self) -> None:
        # the schedule designates Boston home; silver.games filed New York (the lower id is
        # Boston's 1610612738, so a neutral game would file Boston: here the roles are reversed)
        self.connection.execute("""
            CREATE TABLE silver.games AS SELECT '0022400001' AS game_id,
                CAST(1610612752 AS INTEGER) AS home_team_id, CAST(1610612738 AS INTEGER) AS away_team_id
        """)
        followed = close.build_book_closes(self.connection).set_index("bookmaker_key")
        self.assertEqual(followed.loc["draftkings", "home_price"], 185)

    def _played_games(self, *games: tuple[str, str, int, int]) -> None:
        """``silver.games`` of 2024 with ``(game_id, date, home id, away id)`` rows."""
        self.connection.execute("""
            CREATE TABLE silver.games (game_id VARCHAR, game_date DATE, season INTEGER,
                season_type VARCHAR, home_team VARCHAR, away_team VARCHAR, home_team_id INTEGER,
                away_team_id INTEGER)
        """)
        names = {BOS: "BOS", NYK: "NYK"}
        for game_id, date, home, away in games:
            self.connection.execute(
                "INSERT INTO silver.games VALUES (?, ?, 2024, 'Regular Season', ?, ?, ?, ?)",
                [game_id, date, names[home], names[away], home, away],
            )
        self.connection.execute("CREATE SCHEMA IF NOT EXISTS gold")
        self.connection.execute("CREATE SCHEMA IF NOT EXISTS platinum")

    def test_platinum_lists_every_played_game_of_the_covered_seasons(self) -> None:
        self._played_games(
            ("0022400001", "2024-11-01", BOS, NYK),
            ("0022400002", "2024-11-02", NYK, BOS),
        )
        with self.assertRaisesRegex(Exception, "1/2 played games have a close"):
            close.build_closes(self.connection)
        # the failed gate rolled the build back (atomic_build) and still recorded its outcome
        self.assertEqual(
            query_int(
                self.connection,
                "SELECT count(*) FROM information_schema.tables WHERE table_name = 'game_odds'",
            ),
            0,
        )
        self.assertGreater(
            query_int(self.connection, "SELECT count(*) FROM meta.dq_results WHERE NOT passed"), 0
        )
        # outside the transaction the table can be read as it was built
        with self.assertRaisesRegex(Exception, "1/2 played games have a close"):
            inspect.unwrap(close.build_closes)(self.connection)
        self.assertEqual(query_int(self.connection, "SELECT count(*) FROM platinum.game_odds"), 2)
        self.assertIs(
            query_value(
                self.connection,
                "SELECT has_close FROM platinum.game_odds WHERE game_id = '0022400002'",
            ),
            False,
        )

    def test_platinum_leaves_out_games_before_the_first_covered_day(self) -> None:
        # the covered season began before the odds did (the 2019-20 bubble): 'old' has no close
        # and is not counted as a missing one
        self._played_games(
            ("0021900001", "2019-10-22", BOS, NYK),
            ("0022400001", "2024-11-01", BOS, NYK),
        )
        counts = close.build_closes(self.connection)
        self.assertEqual(counts[close.GAME_ODDS_TABLE], 1)
        self.assertEqual(
            query_int(self.connection, "SELECT count(*) FROM platinum.game_odds WHERE has_close"), 1
        )

    def test_platinum_leaves_out_games_after_the_last_pulled_snapshot(self) -> None:
        # the pull stopped at 2024-11-02 00:55 UTC: 'later' tips off after it, so it has no close
        # yet and is not counted as a missing one
        self.connection.execute("""
            INSERT INTO bronze.nba_schedule VALUES ('0022400009', 2024,
                TIMESTAMPTZ '2024-11-03 00:00:00+00', 1610612752, 1610612738)
        """)
        self._played_games(
            ("0022400001", "2024-11-01", BOS, NYK),
            ("0022400009", "2024-11-02", NYK, BOS),
        )
        counts = close.build_closes(self.connection)
        self.assertEqual(counts[close.GAME_ODDS_TABLE], 1)


if __name__ == "__main__":
    unittest.main()
