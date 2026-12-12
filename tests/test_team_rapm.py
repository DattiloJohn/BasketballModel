"""Tests for src.features.team_rapm (stint RAPM behind tonight's rotation). Synthetic data only."""

from __future__ import annotations

import unittest
from unittest import mock

import duckdb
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


class TestFitCache(unittest.TestCase):
    """The cache returns what a build without it returns, and refits only what changed."""

    stints: pd.DataFrame
    dates: list[pd.Timestamp]

    @classmethod
    def setUpClass(cls) -> None:
        stints = _synthetic(n_games=100)[0]
        cls.stints = stints.sort_values("game_date", kind="stable").reset_index(drop=True)
        first = pd.Timestamp(cls.stints["game_date"].min())
        cls.dates = [first + pd.Timedelta(days=d) for d in range(1, 110, 9)]

    def run_cached(
        self,
        connection: duckdb.DuckDBPyConnection,
        stints: pd.DataFrame,
        dates: list[pd.Timestamp],
    ) -> tuple[pd.DataFrame, list[int]]:
        """The cached ratings and the number of dates in each call of the fit."""
        calls: list[int] = []

        def spy(frame: pd.DataFrame, asked: list[pd.Timestamp]) -> pd.DataFrame:
            calls.append(len(asked))
            return tr.ratings_by_date(frame, asked, n_jobs=1)

        return tr.cached_ratings(connection, stints, dates, fit=spy), calls

    def test_cold_and_warm_builds_equal_a_build_without_the_cache(self) -> None:
        connection = duckdb.connect()
        plain = tr.ratings_by_date(self.stints, self.dates, n_jobs=1)
        cold, cold_calls = self.run_cached(connection, self.stints, self.dates)
        warm, warm_calls = self.run_cached(connection, self.stints, self.dates)
        pd.testing.assert_frame_equal(cold, plain)
        pd.testing.assert_frame_equal(warm, plain)
        self.assertEqual(cold_calls, [len(plain["game_date"].unique())])
        self.assertTrue(all(count == 1 for count in warm_calls))  # only the self-check refits
        self.assertLessEqual(len(warm_calls), tr.SELF_CHECK)

    def test_later_games_leave_earlier_dates_cached(self) -> None:
        connection = duckdb.connect()
        cut = self.dates[5]
        before = self.stints[self.stints["game_date"] < cut].reset_index(drop=True)
        self.run_cached(connection, before, self.dates[:6])
        full, calls = self.run_cached(connection, self.stints, self.dates)
        pd.testing.assert_frame_equal(full, tr.ratings_by_date(self.stints, self.dates, n_jobs=1))
        self.assertIn(len(self.dates) - 6, calls)  # the dates after the cut are refit

    def test_a_changed_stint_refits_the_windows_that_read_it(self) -> None:
        connection = duckdb.connect()
        self.run_cached(connection, self.stints, self.dates)
        changed = self.stints.copy()
        row = int(changed.index[changed["game_date"] >= self.dates[6]][0])
        changed["home_pts"] = changed["home_pts"].where(
            changed.index != row, changed["home_pts"] + 3.0
        )
        result, calls = self.run_cached(connection, changed, self.dates)
        pd.testing.assert_frame_equal(result, tr.ratings_by_date(changed, self.dates, n_jobs=1))
        refit = max(calls)
        self.assertGreater(refit, 1)
        self.assertLess(refit, len(self.dates))

    def test_a_new_environment_refits_everything(self) -> None:
        connection = duckdb.connect()
        self.run_cached(connection, self.stints, self.dates)
        with mock.patch.object(tr, "fit_environment", return_value="another library version"):
            _, calls = self.run_cached(connection, self.stints, self.dates)
        self.assertEqual(max(calls), len(self.dates))  # every date has a window

    def test_a_corrupted_cache_is_caught_by_the_self_check(self) -> None:
        connection = duckdb.connect()
        self.run_cached(connection, self.stints, self.dates)
        connection.execute(f"UPDATE {tr.FITS_TABLE} SET rapm = rapm + 1.0")
        result, calls = self.run_cached(connection, self.stints, self.dates)
        pd.testing.assert_frame_equal(result, tr.ratings_by_date(self.stints, self.dates, n_jobs=1))
        self.assertGreater(max(calls), 1)

    def test_missing_rows_are_not_read_back(self) -> None:
        connection = duckdb.connect()
        self.run_cached(connection, self.stints, self.dates)
        connection.execute(f"DELETE FROM {tr.FITS_TABLE} WHERE player_id % 7 = 0")
        result, _ = self.run_cached(connection, self.stints, self.dates)
        pd.testing.assert_frame_equal(result, tr.ratings_by_date(self.stints, self.dates, n_jobs=1))

    def test_dates_no_longer_asked_for_are_dropped(self) -> None:
        connection = duckdb.connect()
        self.run_cached(connection, self.stints, self.dates)
        self.run_cached(connection, self.stints, self.dates[:4])
        stored = connection.execute(f"SELECT count(DISTINCT game_date) FROM {tr.FITS_TABLE}")
        self.assertEqual(stored.fetchone(), (4,))

    def test_no_dates_with_a_window_gives_an_empty_frame(self) -> None:
        connection = duckdb.connect()
        first = pd.Timestamp(self.stints["game_date"].min())
        result, calls = self.run_cached(connection, self.stints, [first])
        self.assertTrue(result.empty)
        self.assertEqual(calls, [])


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
