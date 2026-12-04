"""Tests for src.research.protocol (200-ideas sections F and L). Synthetic frames only."""

from __future__ import annotations

import unittest
from typing import Any

import numpy as np
import pandas as pd
from scipy.special import expit

from src.modeling.calibration_metrics import PairedBrierComparison
from src.research import protocol as pr


def _at(frame: pd.DataFrame, key: object, column: str) -> Any:
    return frame[column].to_dict()[key]


def _comparison(mean: float, half_width: float) -> PairedBrierComparison:
    return PairedBrierComparison(
        games=1000, mean_difference=mean, ci_low=mean - half_width, ci_high=mean + half_width,
        season_differences={2019: mean}, seasons_improved=int(mean < 0),
    )  # fmt: skip


class TestLeadLadder(unittest.TestCase):
    def test_each_lead_reads_the_latest_prediction_made_by_then(self) -> None:
        predictions = pd.DataFrame(
            {"game_id": ["a", "a", "a", "b"], "model": "m",
             "lead_minutes": [1500, 400, 45, 70], "home_win_probability": [0.5, 0.6, 0.9, 0.3]}
        )  # fmt: skip
        outcomes = pd.DataFrame({"game_id": ["a", "b"], "home_win": [1, 0]})
        out = pr.brier_by_lead(predictions, outcomes).set_index("lead_minutes")
        self.assertEqual(int(_at(out, 1440, "games")), 1)
        self.assertAlmostEqual(float(_at(out, 1440, "brier")), 0.25)
        self.assertAlmostEqual(float(_at(out, 360, "brier")), 0.16)
        self.assertAlmostEqual(float(_at(out, 30, "brier")), (0.01 + 0.09) / 2)


class TestFalseDiscoveries(unittest.TestCase):
    def test_p_values_follow_the_interval(self) -> None:
        self.assertLess(pr.comparison_p_value(_comparison(-0.002, 0.001)), 0.01)
        self.assertGreater(pr.comparison_p_value(_comparison(0.001, 0.001)), 0.9)

    def test_benjamini_hochberg_matches_the_textbook_example(self) -> None:
        p = pd.Series([0.01, 0.04, 0.03, 0.005], index=list("abcd"))
        out = pr.benjamini_hochberg(p, q=0.05)
        np.testing.assert_allclose(out["adjusted"], [0.02, 0.04, 0.04, 0.02])
        self.assertTrue(out["discovery"].all())
        self.assertEqual(list(out.index), list("abcd"))


class TestReliability(unittest.TestCase):
    def test_a_calibrated_model_has_small_gaps(self) -> None:
        rng = np.random.default_rng(0)
        p = pd.Series(rng.uniform(0.05, 0.95, 50000))
        y = pd.Series((rng.random(50000) < p).astype(float))
        table = pr.reliability_by_favourite(y, p)
        self.assertTrue((table["actual_minus_predicted"].abs() < 0.02).all())
        self.assertEqual(int(table["games"].sum()), 50000)


class TestSplitsAndPlacebos(unittest.TestCase):
    def test_odd_even_choice(self) -> None:
        losses = pd.DataFrame(
            {"a": [0.20, 0.21, 0.20, 0.21], "b": [0.21, 0.20, 0.21, 0.20]},
            index=[2013, 2014, 2015, 2016],
        )
        table = pr.odd_even_choice(losses)
        self.assertTrue(bool(_at(table, "a", "chosen_on_odd")))
        self.assertTrue(bool(_at(table, "b", "chosen_on_even")))
        self.assertEqual(float(_at(table, "a", "rank_even")), 2.0)

    def test_placebos_keep_each_seasons_values(self) -> None:
        frame = pd.DataFrame({"season": [1, 1, 1, 2, 2, 2], "x": [1.0, 2, 3, 10, 20, 30]})
        out = pr.placebo_columns(frame, ["x"])
        self.assertEqual(sorted(out["placebo_x"][:3]), [1.0, 2.0, 3.0])
        self.assertEqual(sorted(out["placebo_x"][3:]), [10.0, 20.0, 30.0])
        self.assertIn("placebo_noise_0", out.columns)

    def test_adversarial_validation_finds_the_drifted_input(self) -> None:
        rng = np.random.default_rng(1)
        seasons = np.repeat(np.arange(2012, 2026), 200)
        frame = pd.DataFrame(
            {"season": seasons, "steady": rng.normal(size=len(seasons)),
             "three_rate": (seasons - 2012) * 0.02 + rng.normal(0, 0.05, len(seasons))}
        )  # fmt: skip
        auc, shares = pr.adversarial_validation(frame, ["steady", "three_rate"])
        self.assertGreater(auc, 0.9)
        self.assertEqual(shares.index[0], "three_rate")


class TestGapDecomposition(unittest.TestCase):
    def test_a_class_that_holds_the_markets_edge_closes_the_gap(self) -> None:
        rng = np.random.default_rng(2)
        n = 6000
        strength, news = rng.normal(size=n), rng.normal(size=n)
        truth = expit(strength + news)
        games = pd.DataFrame(
            {"season": np.repeat(np.arange(6), n // 6), "label": (rng.random(n) < truth),
             "close": truth, "model": expit(strength), "news": news,
             "noise": rng.normal(size=n)}
        ).assign(label=lambda f: f["label"].astype(int))  # fmt: skip
        table = pr.gap_decomposition(games, "model", {"noise": ["noise"], "news": ["news"]})
        self.assertGreater(float(table["remaining"].iloc[0]), 0.01)
        self.assertLess(abs(float(table["change"].iloc[1])), 0.001)
        self.assertLess(abs(float(table["remaining"].iloc[-1])), 0.003)


class TestExperimentQueue(unittest.TestCase):
    def test_every_test_is_counted_and_placebos_measure_the_rule(self) -> None:
        queue = pr.ExperimentQueue()
        queue.register(pr.Experiment("real", lambda: _comparison(-0.003, 0.001)))
        queue.register(pr.Experiment("placebo", lambda: _comparison(0.0002, 0.001), placebo=True))
        with self.assertRaises(ValueError):
            queue.register(pr.Experiment("real", lambda: _comparison(0.0, 0.001)))
        table = queue.run().set_index("name")
        self.assertTrue(bool(_at(table, "real", "meets_rule")))
        self.assertEqual(int(_at(table, "real", "tests_run")), 2)
        self.assertEqual(queue.placebo_pass_rate(), 0.0)
        self.assertGreaterEqual(float(_at(table, "real", "adjusted")),
                                float(_at(table, "real", "p_value")))  # fmt: skip


if __name__ == "__main__":
    unittest.main()
