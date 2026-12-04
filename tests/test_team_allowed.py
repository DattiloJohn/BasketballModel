"""Tests for src.features.team_allowed: lagged allowed rates, season resets and the gates."""

from __future__ import annotations

import unittest

import duckdb
import pandas as pd

from src.features import team_allowed as ta
from src.warehouse import warehouse
from tests.support import game_rows, load_league

A, B = 1610612737, 1610612738


def _game(game_id: str, date: str, season: int, opponent_assists: int) -> list[dict[str, object]]:
    """A game in which B (the opponent of A) records ``opponent_assists`` assists."""
    rows = game_rows(game_id, A, B, 110, 100, game_date=date, season=season)
    rows[1]["ast"] = opponent_assists
    return rows


def _table() -> pd.DataFrame:
    connection = duckdb.connect()
    load_league(
        connection,
        [
            _game("001", "2024-11-01", 2024, 20),
            _game("003", "2024-11-03", 2024, 30),
            _game("005", "2024-11-05", 2024, 10),
            _game("101", "2025-11-01", 2025, 25),
        ],
    )
    spine = warehouse.game_spine_sql().split("UNION ALL")[0]
    frame = connection.execute(ta.team_allowed_sql(spine)).df()
    return frame[frame["team_id"] == A].set_index("game_id")


class TestTeamAllowed(unittest.TestCase):
    def setUp(self) -> None:
        self.table = _table()

    def test_the_season_opener_has_no_history(self) -> None:
        self.assertTrue(pd.isna(self.table.loc["001", "opp_ast_per100"]))
        self.assertTrue(pd.isna(self.table.loc["101", "opp_ast_per100"]))

    def test_a_game_sees_only_earlier_games(self) -> None:
        second = float(self.table["opp_ast_per100"].to_dict()["003"])
        third = float(self.table["opp_ast_per100"].to_dict()["005"])
        self.assertGreater(second, 0)
        self.assertGreater(third, second)  # the 30-assist game entered after game 003

    def test_tonights_box_score_never_enters(self) -> None:
        connection = duckdb.connect()
        load_league(
            connection,
            [_game("001", "2024-11-01", 2024, 20), _game("003", "2024-11-03", 2024, 99)],
        )
        spine = warehouse.game_spine_sql().split("UNION ALL")[0]
        frame = connection.execute(ta.team_allowed_sql(spine)).df()
        quiet = frame[(frame["team_id"] == A) & (frame["game_id"] == "003")]
        base = self.table.loc[["003"], "opp_ast_per100"]
        self.assertEqual(float(quiet["opp_ast_per100"].iloc[0]), float(base.iloc[0]))

    def test_the_recent_window_matches_the_season_early_in_a_season(self) -> None:
        row = self.table.loc["005"]
        self.assertAlmostEqual(
            float(row["opp_ast_per100"]), float(row[f"opp_ast_per100_r{ta.RECENT_GAMES}"])
        )

    def test_two_rows_per_game(self) -> None:
        connection = duckdb.connect()
        load_league(connection, [_game("001", "2024-11-01", 2024, 20)])
        spine = warehouse.game_spine_sql().split("UNION ALL")[0]
        self.assertEqual(len(connection.execute(ta.team_allowed_sql(spine)).df()), 2)


if __name__ == "__main__":
    unittest.main()
