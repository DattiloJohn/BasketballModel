"""Tests for src.features.player_availability: pools, rotation, missing players and the leak guards."""

from __future__ import annotations

import unittest

import duckdb
import pandas as pd

from src.features import player_availability as pa
from src.nba import fetch_game_logs as fgl
from src.warehouse import warehouse
from tests.support import game_rows, load_league

A, B = 1610612737, 1610612738
STAR, ROLE, BENCH, ROOKIE = 1, 2, 3, 4


def _player(
    game_id: str, player_id: int, team_id: int, minutes: float, points: int
) -> dict[str, object]:
    row: dict[str, object] = {column: 0 for column in fgl.stored_columns("player")}
    row.update(
        player_id=player_id, player_name=f"P{player_id}", team_id=team_id, game_id=game_id,
        game_date="2024-11-01", min=minutes, pts=points, fgm=points // 2, fga=points,
        season=2024, season_type="Regular Season", team_abbreviation="T", team_name="T",
        season_id="22024", matchup="T vs. U", wl="W",
    )  # fmt: skip
    return row


def _league(players: list[dict[str, object]]) -> duckdb.DuckDBPyConnection:
    """Four games of team A against B on 2024-11-01, -03, -05 and -07, and A's players."""
    connection = duckdb.connect()
    load_league(
        connection,
        [
            game_rows(f"00{day}", A, B, 110, 100, game_date=f"2024-11-0{day}")
            for day in (1, 3, 5, 7)
        ],
    )
    fgl.load_into(connection, "player", pd.DataFrame(players))
    return connection


def _regulars(game_id: str) -> list[dict[str, object]]:
    return [
        _player(game_id, STAR, A, 36, 30),
        _player(game_id, ROLE, A, 24, 10),
        _player(game_id, BENCH, A, 5, 2),
    ]


def _cell(table: pd.DataFrame, game_id: str, column: str) -> float:
    """One value of the availability table as a float."""
    return float(table[column].to_dict()[game_id])


class _AvailabilityCase(unittest.TestCase):
    def build(self, players: list[dict[str, object]]) -> pd.DataFrame:
        connection = _league(players)
        spine = warehouse.game_spine_sql().split("UNION ALL")[0]
        frame = connection.execute(pa.team_availability_sql(spine)).df()
        return frame[frame["team_id"] == A].set_index("game_id")


class TestAvailability(_AvailabilityCase):
    def test_season_opener_has_no_rotation(self) -> None:
        table = self.build([row for game in ("001", "003") for row in _regulars(game)])
        self.assertEqual(_cell(table, "001", "rotation_size"), 0)

    def test_rotation_excludes_the_deep_bench(self) -> None:
        table = self.build([row for game in ("001", "003") for row in _regulars(game)])
        self.assertEqual(_cell(table, "003", "rotation_size"), 2)
        self.assertEqual(_cell(table, "003", "missing_players"), 0)

    def test_a_missing_star_is_counted_at_his_expected_minutes(self) -> None:
        players = [*_regulars("001"), *_regulars("003"), *_regulars("005")[1:]]
        table = self.build(players)
        self.assertEqual(_cell(table, "005", "missing_players"), 1)
        self.assertEqual(_cell(table, "005", "missing_minutes"), 36.0)
        self.assertGreater(_cell(table, "005", "missing_strength"), 0)

    def test_a_missing_bench_player_never_counts(self) -> None:
        players = [*_regulars("001"), *_regulars("003"), *_regulars("005")[:2]]
        self.assertEqual(_cell(self.build(players), "005", "missing_players"), 0)

    def test_tonights_minutes_and_box_score_never_enter(self) -> None:
        quiet = [*_regulars("001"), *_regulars("003"), _player("005", STAR, A, 2, 0)]
        loud = [*_regulars("001"), *_regulars("003"), _player("005", STAR, A, 48, 60)]
        columns = ["available_strength", "missing_strength", "missing_minutes"]
        pd.testing.assert_frame_equal(
            self.build(quiet).loc[["005"], columns], self.build(loud).loc[["005"], columns]
        )

    def test_a_player_traded_away_leaves_the_old_pool(self) -> None:
        traded = [*_regulars("001"), _player("003", STAR, B, 36, 30), *_regulars("005")[1:]]
        table = self.build(traded)
        self.assertEqual(_cell(table, "005", "missing_players"), 0)

    def test_a_newcomer_starts_near_replacement(self) -> None:
        players = [*_regulars("001"), _player("001", ROOKIE, A, 30, 40), *_regulars("003")]
        table = self.build(players)
        rookie_only = self.build(
            [_player("001", ROOKIE, A, 30, 40), _player("003", ROOKIE, A, 30, 40)]
        )
        per_minute = _cell(rookie_only, "003", "available_strength") / (30 / 48)
        self.assertLess(per_minute, 10.0)
        self.assertGreater(_cell(table, "003", "available_strength"), 0)


class TestUpcoming(unittest.TestCase):
    def test_upcoming_games_assume_everyone_plays(self) -> None:
        connection = _league([row for game in ("001", "003") for row in _regulars(game)])
        connection.execute("""
            CREATE OR REPLACE TABLE silver.upcoming_games AS
            SELECT '009' AS game_id, DATE '2024-11-09' AS game_date, TIMESTAMP '2024-11-10 00:00'
                   AS tipoff_utc, CAST(2024 AS SMALLINT) AS season, 'Regular Season' AS season_type,
                   1610612737 AS home_team_id, 1610612738 AS away_team_id, 'T37' AS home_team,
                   'T38' AS away_team, FALSE AS neutral_site
        """)
        frame = connection.execute(pa.team_availability_sql(warehouse.game_spine_sql())).df()
        row = frame[(frame["game_id"] == "009") & (frame["team_id"] == A)]
        self.assertEqual(int(row["rotation_size"].iloc[0]), 2)
        self.assertEqual(int(row["missing_players"].iloc[0]), 0)

    def test_a_reported_absence_counts_as_not_appearing(self) -> None:
        connection = _league([row for game in ("001", "003") for row in _regulars(game)])
        connection.execute("""
            CREATE OR REPLACE TABLE silver.upcoming_games AS
            SELECT '009' AS game_id, DATE '2024-11-09' AS game_date, TIMESTAMP '2024-11-10 00:00'
                   AS tipoff_utc, CAST(2024 AS SMALLINT) AS season, 'Regular Season' AS season_type,
                   1610612737 AS home_team_id, 1610612738 AS away_team_id, 'T37' AS home_team,
                   'T38' AS away_team, FALSE AS neutral_site
        """)
        connection.execute(
            "CREATE TABLE silver.injury_absences AS SELECT '009' AS game_id, "
            "CAST(1610612737 AS BIGINT) AS team_id, CAST(1 AS BIGINT) AS player_id"
        )
        sql = pa.team_availability_sql(warehouse.game_spine_sql(), with_injuries=True)
        frame = connection.execute(sql).df()
        row = frame[(frame["game_id"] == "009") & (frame["team_id"] == A)]
        self.assertEqual(int(row["missing_players"].iloc[0]), 1)
        self.assertEqual(float(row["missing_minutes"].iloc[0]), 36.0)
        played = frame[(frame["game_id"] == "003") & (frame["team_id"] == A)]
        self.assertEqual(int(played["missing_players"].iloc[0]), 0)


if __name__ == "__main__":
    unittest.main()
