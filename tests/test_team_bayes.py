"""Tests for src.features.team_bayes: the Kalman strength filter, its leakage rules and the build."""

from __future__ import annotations

import math
import unittest

import duckdb
import pandas as pd

from src.features import team_bayes
from src.features.team_bayes import KalmanSettings, kalman_ratings
from tests.support import game_rows, load_league, query_int

A, B, C = 1610612737, 1610612738, 1610612739
SETTINGS = KalmanSettings(
    process_variance=0.1,
    observation_variance=144.0,
    prior_variance=25.0,
    season_carry=0.5,
    season_variance=2.0,
    home_advantage_prior=2.5,
    home_advantage_variance=1.0,
    home_advantage_drift=0.0,
)


def _games(*rows: tuple[int, int, int, float | None, float | None, bool, bool]) -> pd.DataFrame:
    """Rows of (season, home, away, home score, away score, neutral, played)."""
    return pd.DataFrame(
        rows,
        columns=[
            "season", "home_team_id", "away_team_id", "home_score", "away_score",
            "neutral_site", "played",
        ],
    )  # fmt: skip


class TestSameDay(unittest.TestCase):
    def _day(self, second_margin: float) -> pd.DataFrame:
        """Two games on one day between disjoint teams, then a next-day game."""
        games = _games(
            (2024, A, B, 110, 100, False, True),
            (2024, C, 4, 100 + second_margin, 100, False, True),
            (2024, A, C, 105, 100, False, True),
        )
        return games.assign(game_date=pd.to_datetime(["2024-11-01", "2024-11-01", "2024-11-02"]))

    def test_a_game_does_not_see_the_other_games_played_the_same_day(self) -> None:
        low = kalman_ratings(self._day(-20.0), SETTINGS)
        high = kalman_ratings(self._day(20.0), SETTINGS)
        for column in ("home_advantage", "strength_diff", "margin", "margin_sd"):
            self.assertEqual(low[column].iloc[0], high[column].iloc[0])
            self.assertEqual(low[column].iloc[1], high[column].iloc[1])
        self.assertNotEqual(low["home_advantage"].iloc[2], high["home_advantage"].iloc[2])

    def test_every_game_of_a_day_is_read_from_the_same_state(self) -> None:
        rated = kalman_ratings(self._day(5.0), SETTINGS)
        self.assertEqual(rated["home_advantage"].iloc[0], rated["home_advantage"].iloc[1])


class TestFilter(unittest.TestCase):
    def test_first_game_prediction_is_the_prior(self) -> None:
        rated = kalman_ratings(_games((2024, A, B, 110, 100, False, True)), SETTINGS)
        self.assertEqual(rated["strength_diff"].iloc[0], 0.0)
        self.assertEqual(rated["margin"].iloc[0], 2.5)
        total = 25 + 25 + 1 + 2 * 0.1 + 144
        self.assertAlmostEqual(rated["margin_sd"].iloc[0], math.sqrt(total))
        self.assertAlmostEqual(
            rated["prob_home"].iloc[0], 0.5 * (1 + math.erf(2.5 / math.sqrt(2 * total)))
        )

    def test_update_matches_the_closed_form(self) -> None:
        rated = kalman_ratings(
            _games((2024, A, B, 110, 100, False, True), (2024, A, B, None, None, False, False)),
            SETTINGS,
        )
        total = 25 + 25 + 1 + 2 * 0.1 + 144
        gain_team = (25 + 0.1) / total
        surprise = 10 - 2.5
        self.assertAlmostEqual(rated["home_strength"].iloc[1], gain_team * surprise)
        self.assertAlmostEqual(rated["away_strength"].iloc[1], -gain_team * surprise)
        self.assertAlmostEqual(rated["home_advantage"].iloc[1], 2.5 + surprise / total)

    def test_a_game_never_sees_its_own_result(self) -> None:
        win = kalman_ratings(
            _games((2024, A, B, 130, 100, False, True), (2024, A, B, 0, 0, False, False)), SETTINGS
        )
        loss = kalman_ratings(
            _games((2024, A, B, 90, 100, False, True), (2024, A, B, 0, 0, False, False)), SETTINGS
        )
        self.assertEqual(win["prob_home"].iloc[0], loss["prob_home"].iloc[0])
        self.assertGreater(win["home_strength"].iloc[1], loss["home_strength"].iloc[1])

    def test_unplayed_games_update_nothing(self) -> None:
        rated = kalman_ratings(
            _games(
                (2024, A, B, None, None, False, False),
                (2024, A, B, None, None, False, False),
            ),
            SETTINGS,
        )
        self.assertEqual(rated["home_strength"].tolist(), [0.0, 0.0])
        self.assertEqual(rated["strength_sd"].iloc[0], rated["strength_sd"].iloc[1])

    def test_a_game_moves_the_opponents_of_its_opponents(self) -> None:
        rated = kalman_ratings(
            _games(
                (2024, A, B, 120, 100, False, True),
                (2024, B, C, 100, 100, True, True),
                (2024, A, C, 0, 0, False, False),
            ),
            SETTINGS,
        )
        self.assertGreater(rated["home_strength"].iloc[2], 0.0)
        self.assertGreater(rated["strength_diff"].iloc[2], rated["strength_diff"].iloc[0])

    def test_neutral_sites_have_no_home_advantage_and_do_not_move_it(self) -> None:
        rated = kalman_ratings(
            _games((2024, A, B, 120, 100, True, True), (2024, A, B, 0, 0, False, False)), SETTINGS
        )
        self.assertEqual(rated["margin"].iloc[0], 0.0)
        self.assertEqual(rated["home_advantage"].iloc[1], 2.5)

    def test_strengths_shrink_between_seasons_and_season_variance_adds_uncertainty(self) -> None:
        games = _games((2023, A, B, 130, 90, False, True), (2024, A, B, None, None, False, False))
        rated = kalman_ratings(games, SETTINGS)
        same_season = kalman_ratings(games.assign(season=2023), SETTINGS)
        self.assertAlmostEqual(
            rated["home_strength"].iloc[1], 0.5 * same_season["home_strength"].iloc[1]
        )
        noisier = kalman_ratings(games, SETTINGS.model_copy(update={"season_variance": 20.0}))
        self.assertGreater(noisier["strength_sd"].iloc[1], rated["strength_sd"].iloc[1])

    def test_an_unseen_team_starts_at_the_prior_when_it_first_plays(self) -> None:
        rated = kalman_ratings(
            _games(
                (2023, A, B, 110, 100, False, True),
                (2024, A, C, None, None, False, False),
            ),
            SETTINGS,
        )
        self.assertEqual(rated["away_strength"].iloc[1], 0.0)

    def test_output_is_deterministic(self) -> None:
        games = _games(
            (2023, A, B, 110, 100, False, True),
            (2023, B, C, 98, 101, False, True),
            (2024, C, A, 105, 99, False, True),
        )
        pd.testing.assert_frame_equal(
            kalman_ratings(games, SETTINGS), kalman_ratings(games, SETTINGS)
        )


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
        self.assertEqual(team_bayes.build_game_kalman(connection), 2)
        self.assertEqual(query_int(connection, "SELECT count(*) FROM gold.game_kalman"), 2)

    def test_frame_columns(self) -> None:
        games = _games((2024, A, B, 110, 100, False, True)).assign(game_id="001")
        frame = team_bayes.game_kalman_frame(games, SETTINGS)
        self.assertEqual(
            frame.columns.tolist(),
            [
                "game_id", "kalman_strength_diff", "kalman_sd_diff", "kalman_home_adv",
                "kalman_margin", "kalman_margin_sd", "kalman_logit", "kalman_prob_home",
            ],
        )  # fmt: skip

    def test_tuning_brier_uses_only_the_tuning_seasons(self) -> None:
        early = _games((2012, A, B, 110, 100, False, True), (2012, B, A, 90, 100, False, True))
        late = _games((2024, A, B, 0, 120, False, True))
        both = pd.concat([early, late], ignore_index=True)
        self.assertEqual(
            team_bayes.tuning_brier(early, SETTINGS), team_bayes.tuning_brier(both, SETTINGS)
        )


if __name__ == "__main__":
    unittest.main()
