"""Tests for src.features.team_rapm (stint RAPM behind tonight's rotation). Synthetic data only."""

from __future__ import annotations

import unittest

import pandas as pd

from src.features import team_rapm as tr
from src.research.stint_ratings import rapm
from tests.test_research_stint_ratings import _synthetic


class TestRatingsByDate(unittest.TestCase):
    stints: pd.DataFrame

    @classmethod
    def setUpClass(cls) -> None:
        cls.stints = _synthetic(n_games=120)[0].sort_values("game_date", kind="stable")

    def test_a_fit_reads_only_the_window_before_its_date(self) -> None:
        first = pd.Timestamp(self.stints["game_date"].min())
        dates = [first, first + pd.Timedelta(days=60), first + pd.Timedelta(days=90)]
        ratings = tr.ratings_by_date(self.stints, dates, window_days=30, n_jobs=1)
        self.assertNotIn(first, set(ratings["game_date"]))  # nothing before the first game
        later = ratings[ratings["game_date"] == dates[2]].set_index("player_id")
        window = self.stints[
            (self.stints["game_date"] >= dates[2] - pd.Timedelta(days=30))
            & (self.stints["game_date"] < dates[2])
        ]
        expected = rapm(window, dates[2]).set_index("player_id")
        pd.testing.assert_series_equal(later["rapm"], expected["rapm"])

    def test_later_games_do_not_change_an_earlier_fit(self) -> None:
        date = pd.Timestamp(self.stints["game_date"].min()) + pd.Timedelta(days=50)
        full = tr.ratings_by_date(self.stints, [date], n_jobs=1)
        cut = tr.ratings_by_date(self.stints[self.stints["game_date"] < date], [date], n_jobs=1)
        pd.testing.assert_frame_equal(full, cut)

    def test_threads_give_the_same_ratings(self) -> None:
        start = pd.Timestamp(self.stints["game_date"].min())
        dates = [start + pd.Timedelta(days=d) for d in (40, 60, 80, 100)]
        one = tr.ratings_by_date(self.stints, dates, n_jobs=1)
        pd.testing.assert_frame_equal(one, tr.ratings_by_date(self.stints, dates, n_jobs=3))


class TestTeamFrame(unittest.TestCase):
    def test_sums_by_availability_and_keeps_every_team_game(self) -> None:
        day = pd.Timestamp("2021-01-05")
        team_games = pd.DataFrame(
            {"game_id": ["g1", "g1"], "team_id": [1, 2], "game_date": [day, day],
             "season": [2020, 2020]}
        )  # fmt: skip
        rotation = pd.DataFrame(
            {"game_id": "g1", "team_id": 1, "game_date": day, "player_id": [10, 11, 12],
             "exp_min": [48.0, 24.0, 24.0], "available": [True, True, False]}
        )  # fmt: skip
        ratings = pd.DataFrame(
            {"game_date": day, "player_id": [10, 11], "o_rapm": [2.0, 1.0],
             "d_rapm": [1.0, -1.0], "rapm": [3.0, 0.0]}
        )  # fmt: skip
        frame = tr.team_rapm_frame(team_games, rotation, ratings)
        first = frame[frame["team_id"] == 1].iloc[0]
        self.assertAlmostEqual(float(first["rapm_available_o"]), 2.0 + 0.5)
        self.assertAlmostEqual(float(first["rapm_available"]), 3.0 + 0.0)
        self.assertAlmostEqual(float(first["rapm_missing"]), 0.0)  # no rating counts 0
        second = frame[frame["team_id"] == 2][list(tr.COLUMNS)]
        self.assertTrue(bool(second.isna().all(axis=None)))  # no rotation: an empty row
        self.assertEqual(len(frame), 2)

    def test_a_rating_of_another_date_is_not_used(self) -> None:
        day = pd.Timestamp("2021-01-05")
        team_games = pd.DataFrame({"game_id": ["g1"], "team_id": [1], "game_date": [day],
                                   "season": [2020]})  # fmt: skip
        rotation = pd.DataFrame({"game_id": ["g1"], "team_id": [1], "game_date": [day],
                                 "player_id": [10], "exp_min": [48.0], "available": [True]})  # fmt: skip
        ratings = pd.DataFrame({"game_date": [day + pd.Timedelta(days=1)], "player_id": [10],
                                "o_rapm": [5.0], "d_rapm": [5.0], "rapm": [10.0]})  # fmt: skip
        frame = tr.team_rapm_frame(team_games, rotation, ratings)
        self.assertEqual(float(frame["rapm_available"].iloc[0]), 0.0)


class TestQualityRules(unittest.TestCase):
    def test_unrated_upcoming_games_do_not_fail_the_rated_share(self) -> None:
        team_games = pd.DataFrame(
            {"game_id": ["g1", "g1", "g2", "g2"], "team_id": [1, 2, 1, 2],
             "season": 2020, "played": [True, True, False, False]}
        )  # fmt: skip
        frame = team_games.drop(columns="played").assign(
            rapm_available=pd.Series([1.0, -1.0, None, None], dtype=float), rapm_missing=0.0, rapm_available_o=0.0,
            rapm_available_d=0.0, rapm_missing_o=0.0, rapm_missing_d=0.0,
        )  # fmt: skip
        rules = {rule.check_name: rule for rule in tr.quality_rules(frame, team_games)}
        self.assertTrue(rules["rated_from_2011"].passed)
        unrated = frame.assign(rapm_available=pd.Series([1.0, None, None, None], dtype=float))
        rules = {rule.check_name: rule for rule in tr.quality_rules(unrated, team_games)}
        self.assertFalse(rules["rated_from_2011"].passed)


if __name__ == "__main__":
    unittest.main()
