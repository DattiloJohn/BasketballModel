"""Tests for the injury-report rescoring (200-ideas 60). Synthetic only."""

from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from src.analysis import injury_rescoring as rescoring
from src.core.sql_helpers import SqlText
from src.features.lineup_metrics import lineup_metrics_sql
from src.features.player_availability import rotation_ctes
from src.features.roster_detail import player_rows_sql
from src.modeling import win_model
from tests.test_research_stint_ratings import _at


def _rotation(weights: list[float]) -> pd.DataFrame:
    return pd.DataFrame(
        {"game_id": "g", "team_id": 1, "player_id": [1, 2, 3], "value": [4.0, 2.0, 1.0],
         "exp_min": [30.0, 20.0, 16.0], "rapm_value": [1.5, -0.5, 0.25], "p": weights}
    )  # fmt: skip


class TestWeightedSums(unittest.TestCase):
    def test_in_or_out_matches_the_availability_table(self) -> None:
        out = rescoring.weighted_team_sums(_rotation([1.0, 0.0, 1.0]), "p").iloc[0]
        self.assertEqual(out["available_strength"], 5.0)
        self.assertEqual(out["missing_strength"], 2.0)
        self.assertEqual(out["missing_minutes"], 20.0)
        self.assertEqual(out["rapm_available"], 1.75)
        self.assertEqual(out["rapm_missing"], -0.5)

    def test_probabilities_split_each_player(self) -> None:
        out = rescoring.weighted_team_sums(_rotation([0.5, 1.0, 0.25]), "p").iloc[0]
        self.assertAlmostEqual(out["available_strength"], 2.0 + 2.0 + 0.25)
        self.assertAlmostEqual(out["missing_strength"], 2.0 + 0.75)
        self.assertAlmostEqual(out["missing_minutes"], 15.0 + 12.0)

    def test_nobody_available_leaves_available_strength_empty(self) -> None:
        out = rescoring.weighted_team_sums(_rotation([0.0, 0.0, 0.0]), "p").iloc[0]
        self.assertTrue(np.isnan(out["available_strength"]))
        self.assertEqual(out["missing_strength"], 7.0)


class TestGameDiffs(unittest.TestCase):
    def test_home_minus_away(self) -> None:
        sums = pd.concat(
            [
                rescoring.weighted_team_sums(_rotation([1.0, 1.0, 1.0]), "p"),
                rescoring.weighted_team_sums(_rotation([1.0, 0.0, 0.0]).assign(team_id=2), "p"),
            ]
        )
        games = pd.DataFrame({"game_id": ["g"], "home_team_id": [2], "away_team_id": [1]})
        out = rescoring.game_diffs(sums, games).iloc[0]
        self.assertEqual(out["available_strength_diff"], 4.0 - 7.0)
        self.assertEqual(out["missing_minutes_diff"], 36.0)


class TestCoverage(unittest.TestCase):
    def test_both_teams_must_have_submitted_before_the_cut(self) -> None:
        tip = pd.Timestamp("2022-01-05 00:00", tz="UTC")
        reports = pd.DataFrame(
            {"as_of_utc": [tip - pd.Timedelta(hours=h) for h in (3, 3, 3, 0.5)],
             "tipoff_utc": tip, "game_date": "01/04/2022", "team_id": [1, 2, 3, 4],
             "status": ["Out", "Available", "Not Yet Submitted", "Out"]}
        )  # fmt: skip
        games = pd.DataFrame(
            {"game_date": pd.to_datetime(["2022-01-04"] * 2),
             "home_team_id": [1, 3], "away_team_id": [2, 4]}
        )  # fmt: skip
        covered = rescoring.covered_games(reports, games, 1.0)
        self.assertEqual(covered.tolist(), [True, False])


class TestUnlistedMisses(unittest.TestCase):
    def test_each_miss_is_counted_by_the_next_team(self) -> None:
        day = pd.Timestamp("2022-01-04")
        probabilities = pd.DataFrame(
            {"game_date": day, "team_id": 1, "player_id": [1, 2, 3, 4],
             "status": ["Not Listed", "Not Listed", "Not Listed", "Out"], "appeared": 0}
        )  # fmt: skip
        appearances = pd.DataFrame(
            {"player_id": [1, 2, 2, 4], "team_id": [1, 1, 5, 1],
             "game_date": [day + pd.Timedelta(days=2), day, day + pd.Timedelta(days=3),
                           day + pd.Timedelta(days=1)]}
        )  # fmt: skip
        out = rescoring.unlisted_misses(probabilities, appearances)["misses"]
        self.assertEqual(out.to_dict(), {"same team": 1, "another team": 1, "no later game": 1})


class TestPairedTable(unittest.TestCase):
    def test_differences_are_the_second_minus_the_first(self) -> None:
        scored = pd.DataFrame(
            {"model": "m", "covered": [True, True, True, False], "label": [1, 0, 1, 1],
             "game_date": pd.to_datetime(["2022-01-01", "2022-01-02", "2022-01-03", "2022-01-04"]),
             "season": 2021, "original": 0.6, "binary": 0.5, "expected": 0.7}
        )  # fmt: skip
        out = rescoring.paired_table(scored).set_index("comparison")
        binary = ((0.5 - 1) ** 2 * 2 + 0.25) / 3 - ((0.4**2) * 2 + 0.36) / 3
        self.assertAlmostEqual(_at(out, "binary - original", "difference"), binary)
        self.assertEqual(out.loc["binary - original", "seasons_lower"], "0/1")


class TestReportAbsences(unittest.TestCase):
    def test_out_and_doubtful_are_ruled_out_of_their_game(self) -> None:
        day = pd.Timestamp("2022-01-04")
        latest = pd.DataFrame(
            {"game_date": day, "team_id": [1, 2, 2, 3], "player_id": [10, 20, 21, 30],
             "status": ["Out", "Doubtful", "Questionable", "Out"]}
        )  # fmt: skip
        games = pd.DataFrame(
            {"game_id": ["g", "h"], "game_date": [day, day + pd.Timedelta(days=1)],
             "home_team_id": [1, 3], "away_team_id": [2, 4]}
        )  # fmt: skip
        out = rescoring.report_absences(latest, games)
        self.assertEqual(sorted(map(tuple, out.to_numpy().tolist())), [("g", 1, 10), ("g", 2, 20)])

    def test_the_absences_relation_is_a_parameter_with_the_live_default(self) -> None:
        spine = SqlText("SELECT * FROM silver.games")
        self.assertIn("silver.injury_absences", rotation_ctes(spine, True))
        custom = rotation_ctes(spine, True, "report_absences")
        self.assertIn("FROM report_absences AS i", custom)
        self.assertNotIn("injury_absences", custom)
        self.assertIn("report_absences", player_rows_sql(spine, True, "report_absences"))
        self.assertIn("report_absences", lineup_metrics_sql(spine, True, 14, "report_absences"))


class TestRescoreSeason(unittest.TestCase):
    frame: pd.DataFrame

    @classmethod
    def setUpClass(cls) -> None:
        rng = np.random.default_rng(7)
        n = 600
        signal = rng.normal(size=n)
        cls.frame = pd.DataFrame(
            {"game_id": [f"g{i}" for i in range(n)], "season": np.repeat([2019, 2020, 2021], 200),
             "game_date": pd.Timestamp("2020-01-01") + pd.to_timedelta(np.arange(n), "D"),
             "available_strength_diff": signal, "other": rng.normal(size=n),
             "home_win": (signal + rng.normal(size=n) > 0).astype(int)}
        )  # fmt: skip

    def _rescore(self, frame: pd.DataFrame, variants: dict[str, pd.DataFrame]) -> pd.DataFrame:
        chosen = win_model.Candidate(name="t", kind="logistic", inverse_regularization=1.0)
        columns = ["available_strength_diff", "other"]
        return rescoring.rescore_season(chosen, frame, columns, 2021, variants)

    def test_the_same_inputs_give_the_same_probabilities(self) -> None:
        same = self.frame[["game_id", "available_strength_diff"]]
        out = self._rescore(self.frame, {"appeared": same})
        np.testing.assert_array_equal(out["original"], out["appeared"])
        self.assertEqual(len(out), 200)

    def test_a_swap_changes_only_the_test_season(self) -> None:
        test_games = self.frame[self.frame["season"] == 2021]
        swapped = test_games[["game_id"]].assign(available_strength_diff=0.0)
        out = self._rescore(self.frame, {"report": swapped})
        self.assertFalse(np.allclose(out["original"], out["report"]))
        test_season = self.frame["season"] == 2021
        flipped = self.frame.assign(
            home_win=self.frame["home_win"].where(~test_season, 1 - self.frame["home_win"])
        )
        refit = self._rescore(flipped, {"report": swapped})  # the fit never reads season 2021
        np.testing.assert_array_equal(refit["original"], out["original"])
        np.testing.assert_array_equal(refit["report"], out["report"])


if __name__ == "__main__":
    unittest.main()
