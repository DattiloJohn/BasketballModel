"""Tests for src.features.position_allowed: buckets, lagged surprises and season resets."""

from __future__ import annotations

import unittest

import duckdb
import pandas as pd

from src.features import player_game_features as pgf
from src.features import position_allowed as pa
from src.warehouse import warehouse
from tests.test_player_game_features import A, B, _league, _player

GUARD, BIG = 11, 12


def _with_bios(players: list[dict[str, object]]) -> duckdb.DuckDBPyConnection:
    """Team A's guard (6'2") and big (7'0") face team B in four games."""
    connection = _league(players)
    connection.execute(
        f"INSERT INTO bronze.nba_player_bio VALUES (2024, {GUARD}, 'G', {A}, 25, 74, 190, 2018, 5,"
        f" NULL), (2024, {BIG}, 'C', {A}, 25, 84, 250, 2018, 6, NULL)"
    )
    spine = warehouse.game_spine_sql().split("UNION ALL")[0]
    connection.execute(
        f"CREATE TABLE gold.player_game_features AS {pgf.player_game_features_sql(spine)}"
    )
    return connection


def _table(connection: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    spine = warehouse.game_spine_sql().split("UNION ALL")[0]
    frame = connection.execute(pa.position_allowed_sql(spine)).df()
    return frame[frame["team_id"] == B].set_index(["game_id", "bucket"])


def _games(guard_points: tuple[int, ...]) -> list[dict[str, object]]:
    rows = []
    for game, points in zip(("001", "003", "005", "007"), guard_points, strict=True):
        rows += [_player(game, GUARD, A, 30, points), _player(game, BIG, A, 30, 10)]
    return rows


class TestBuckets(unittest.TestCase):
    def test_heights_map_to_guard_wing_big(self) -> None:
        connection = duckdb.connect()
        values = connection.execute(
            f"SELECT {pa.bucket_sql('h')} FROM (VALUES (74), (77), (78), (81), (82), (NULL)) t(h)"
        ).fetchall()
        self.assertEqual([v[0] for v in values], [0, 0, 1, 1, 2, None])


class TestSurprises(unittest.TestCase):
    def test_six_rows_per_game_and_the_opener_is_zero(self) -> None:
        table = _table(_with_bios(_games((10, 10, 10, 10))))
        self.assertEqual(len(table), 4 * 3)
        self.assertEqual(float(table["pos_pts_allowed"].to_dict()[("001", 0)]), 0.0)

    def test_a_defence_is_charged_with_surprises_in_earlier_games_only(self) -> None:
        # the guard averages 10, then scores 40 against B in game 005
        table = _table(_with_bios(_games((10, 10, 40, 10))))
        allowed = table["pos_pts_allowed"].to_dict()
        self.assertEqual(allowed[("005", 0)], 0.0)  # game 005 does not see itself
        self.assertGreater(allowed[("007", 0)], 0.0)  # game 007 sees the 40-point night
        self.assertEqual(allowed[("007", 2)], 0.0)  # the big's bucket is untouched

    def test_tonights_box_score_never_enters(self) -> None:
        quiet = _table(_with_bios(_games((10, 10, 10, 0))))
        loud = _table(_with_bios(_games((10, 10, 10, 60))))
        self.assertEqual(
            quiet.loc[("007", 0), "pos_pts_allowed"], loud.loc[("007", 0), "pos_pts_allowed"]
        )

    def test_the_surprise_is_shrunk_toward_zero(self) -> None:
        table = _table(_with_bios(_games((10, 10, 40, 10))))
        value = float(table["pos_pts_allowed"].to_dict()[("007", 0)])
        # games 003 (+0) and 005 (+30) count; game 001 has no 20-game form yet
        self.assertAlmostEqual(value, 30.0 / (2 + pa.SHRINK_PLAYER_GAMES), places=6)


if __name__ == "__main__":
    unittest.main()
