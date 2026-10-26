"""Tests for src.features.team_form: lag-1 windows, season resets, rest, upcoming games."""

from __future__ import annotations

import unittest

import duckdb
import pandas as pd

from src.features import team_form
from src.warehouse import warehouse
from tests.support import game_rows, load_league

A, B, C = 1610612737, 1610612738, 1610612739


class _FormTestCase(unittest.TestCase):
    def setUp(self) -> None:
        self.connection = duckdb.connect()
        load_league(
            self.connection,
            [
                game_rows("001", A, B, 120, 100, game_date="2023-04-01", season=2023),
                game_rows("002", A, C, 110, 100, game_date="2024-11-01"),
                game_rows("003", B, A, 100, 90, game_date="2024-11-02"),
                game_rows("004", A, C, 105, 101, game_date="2024-11-06"),
            ],
        )
        team_form.build_team_form(self.connection)

    def tearDown(self) -> None:
        self.connection.close()

    def row(self, game_id: str, team_id: int) -> dict[str, float]:
        frame = self.connection.execute(
            "SELECT * FROM gold.team_form WHERE game_id = ? AND team_id = ?", [game_id, team_id]
        ).df()
        self.assertEqual(len(frame), 1)
        record: dict[str, float] = frame.iloc[0].to_dict()
        return record


class TestWindows(_FormTestCase):
    def test_season_opener_has_no_history_but_knows_last_season(self) -> None:
        opener = self.row("002", A)
        self.assertEqual(opener["games_played"], 0)
        self.assertTrue(pd.isna(float(opener["net_rating"])))
        self.assertEqual(opener["net_rating_shrunk"], 0.0)
        self.assertGreater(opener["prior_net_rating"], 0)

    def test_a_game_sees_only_earlier_games(self) -> None:
        second = self.row("003", A)
        self.assertEqual(second["games_played"], 1)
        self.assertEqual(second["win_pct"], 1.0)
        third = self.row("004", A)
        self.assertEqual(third["games_played"], 2)
        self.assertEqual(third["win_pct"], 0.5)

    def test_rest_and_back_to_back(self) -> None:
        self.assertEqual(self.row("003", A)["rest_days"], 1)
        self.assertEqual(self.row("003", A)["back_to_back"], 1)
        self.assertEqual(self.row("004", A)["rest_days"], 4)
        self.assertEqual(self.row("002", C)["rest_days"], team_form.MAX_REST_DAYS)

    def test_games_in_the_previous_six_days(self) -> None:
        self.assertEqual(self.row("004", A)["games_last_7_days"], 2)


class TestUpcoming(_FormTestCase):
    def test_upcoming_game_gets_features_from_every_played_game(self) -> None:
        self.connection.execute("""
            CREATE OR REPLACE TABLE silver.upcoming_games AS
            SELECT '009' AS game_id, DATE '2024-11-07' AS game_date, TIMESTAMP '2024-11-08 00:00'
                   AS tipoff_utc, CAST(2024 AS SMALLINT) AS season, 'Regular Season' AS season_type,
                   1610612738 AS home_team_id, 1610612737 AS away_team_id, 'T38' AS home_team,
                   'T37' AS away_team, FALSE AS neutral_site
        """)
        team_form.build_team_form(self.connection)
        upcoming = self.row("009", A)
        self.assertEqual(upcoming["games_played"], 3)
        self.assertEqual(upcoming["back_to_back"], 1)

    def test_hiding_a_result_changes_no_earlier_row(self) -> None:
        full = self.connection.execute(
            team_form.team_form_sql(warehouse.game_spine_sql().split("UNION ALL")[0])
        ).df()
        spine = warehouse.load_game_spine(self.connection)
        hidden = spine["game_id"] == "004"
        spine.loc[hidden, ["home_score", "away_score"]] = None
        spine.loc[hidden, "played"] = False
        self.connection.register("_spine", spine)
        cut = self.connection.execute(team_form.team_form_sql("SELECT * FROM _spine")).df()
        pd.testing.assert_frame_equal(
            full.sort_values(["game_id", "team_id"]).reset_index(drop=True),
            cut.sort_values(["game_id", "team_id"]).reset_index(drop=True),
            check_dtype=False,
        )


if __name__ == "__main__":
    unittest.main()
