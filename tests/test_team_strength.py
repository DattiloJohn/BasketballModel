"""Tests for src.features.team_strength: Elo updates, neutral sites, unplayed games, the build."""

from __future__ import annotations

import unittest

import duckdb
import pandas as pd

from src.features import team_strength
from src.features.team_strength import EloSettings, elo_ratings, margin_multiplier
from tests.support import game_rows, load_league, query_int

A, B = 1610612737, 1610612738


def _games(*rows: tuple[int, int, int, float | None, float | None, bool, bool]) -> pd.DataFrame:
    """Rows of (season, home, away, home score, away score, neutral, played)."""
    return pd.DataFrame(
        rows,
        columns=[
            "season", "home_team_id", "away_team_id", "home_score", "away_score",
            "neutral_site", "played",
        ],
    )  # fmt: skip


class TestElo(unittest.TestCase):
    def test_first_game_uses_the_mean_and_home_advantage(self) -> None:
        settings = EloSettings(home_advantage=100.0)
        ratings = elo_ratings(_games((2024, A, B, 110, 100, False, True)), settings)
        self.assertEqual(ratings["home_elo_pre"].iloc[0], 1500.0)
        self.assertAlmostEqual(ratings["elo_prob_home"].iloc[0], 1 / (1 + 10 ** (-100 / 400)))

    def test_neutral_site_has_no_home_advantage(self) -> None:
        ratings = elo_ratings(_games((2024, A, B, 110, 100, True, True)))
        self.assertAlmostEqual(ratings["elo_prob_home"].iloc[0], 0.5)

    def test_a_game_never_sees_its_own_result(self) -> None:
        win = elo_ratings(
            _games((2024, A, B, 130, 100, False, True), (2024, A, B, 0, 0, False, False))
        )
        loss = elo_ratings(
            _games((2024, A, B, 90, 100, False, True), (2024, A, B, 0, 0, False, False))
        )
        self.assertEqual(win["elo_prob_home"].iloc[0], loss["elo_prob_home"].iloc[0])
        self.assertGreater(win["home_elo_pre"].iloc[1], loss["home_elo_pre"].iloc[1])

    def test_updates_are_zero_sum(self) -> None:
        ratings = elo_ratings(
            _games((2024, A, B, 120, 100, False, True), (2024, B, A, 0, 0, False, False))
        )
        self.assertAlmostEqual(
            ratings["home_elo_pre"].iloc[1] + ratings["away_elo_pre"].iloc[1], 3000.0
        )

    def test_unplayed_games_update_nothing(self) -> None:
        ratings = elo_ratings(
            _games(
                (2024, A, B, None, None, False, False),
                (2024, A, B, None, None, False, False),
            )
        )
        self.assertEqual(ratings["home_elo_pre"].tolist(), [1500.0, 1500.0])

    def test_ratings_revert_toward_the_mean_between_seasons(self) -> None:
        settings = EloSettings(season_reversion=0.5)
        games = _games((2023, A, B, 130, 90, False, True), (2024, A, B, None, None, False, False))
        ratings = elo_ratings(games, settings)
        after_one_game = elo_ratings(games.assign(season=2023), settings)
        gained = after_one_game["home_elo_pre"].iloc[1] - 1500
        self.assertAlmostEqual(ratings["home_elo_pre"].iloc[1] - 1500, gained / 2)

    def test_a_favourites_blowout_moves_ratings_less(self) -> None:
        self.assertLess(
            margin_multiplier(20, winner_gap=200), margin_multiplier(20, winner_gap=-200)
        )
        self.assertGreater(margin_multiplier(20, 0), margin_multiplier(2, 0))


class TestBuild(unittest.TestCase):
    def test_build_writes_one_row_per_game_and_passes_its_gates(self) -> None:
        connection = duckdb.connect()
        load_league(
            connection,
            [
                game_rows("001", A, B, 110, 100, game_date="2024-11-01"),
                game_rows("002", B, A, 99, 104, game_date="2024-11-03"),
            ],
        )
        self.assertEqual(team_strength.build_team_strength(connection), 2)
        self.assertEqual(query_int(connection, "SELECT count(*) FROM gold.team_strength"), 2)


if __name__ == "__main__":
    unittest.main()
