"""Tests for src.modeling.prop_bayes: the hierarchical negative-binomial model on synthetic rows."""

from __future__ import annotations

import functools
import unittest

import numpy as np
import numpy.typing as npt
import pandas as pd

from src.modeling import prop_model
from src.modeling.prop_bayes import HierarchicalPredictor

COLUMNS = ["rate_input", "noise_input"]
PLAYERS = 40


def _rows(count: int = 4000, seed: int = 0) -> tuple[pd.DataFrame, npt.NDArray[np.float64]]:
    rng = np.random.default_rng(seed)
    truth = rng.normal(0, 0.3, PLAYERS)
    player = rng.integers(0, PLAYERS, count)
    minutes = rng.uniform(10, 38, count)
    signal = rng.normal(size=count)
    log_mu = np.log(minutes) - 1.4 + 0.25 * signal + truth[player]
    frame = pd.DataFrame(
        {
            "rate_input": signal,
            "noise_input": rng.normal(size=count),
            "exp_min": minutes,
            "player_id": player + 100,
            "opponent_team_id": rng.integers(0, 8, count),
            "pts": rng.negative_binomial(8, 8 / (8 + np.exp(log_mu))),
        }
    )
    return frame, truth


@functools.cache
def _fitted() -> tuple[HierarchicalPredictor, pd.DataFrame, npt.NDArray[np.float64]]:
    frame, truth = _rows()
    model = HierarchicalPredictor("pts", COLUMNS, frame, iterations=4000, batch_size=1024)
    return model, frame, truth


class TestHierarchicalPredictor(unittest.TestCase):
    def test_recovers_the_input_effect_and_ignores_noise(self) -> None:
        model, _, _ = _fitted()
        coefficient = dict(zip(COLUMNS, model.beta.mean(axis=0), strict=True))
        self.assertAlmostEqual(coefficient["rate_input"], 0.25, delta=0.08)
        self.assertLess(abs(coefficient["noise_input"]), 0.08)

    def test_player_effects_follow_the_truth(self) -> None:
        model, _, truth = _fitted()
        learned = model.player_effect.mean(axis=0)[:-1]
        order = model.players.to_numpy() - 100
        self.assertGreater(np.corrcoef(learned, truth[order])[0, 1], 0.8)
        self.assertGreater(model.sd_player, 0.15)

    def test_predictions_are_positive_and_track_the_truth(self) -> None:
        model, frame, _ = _fitted()
        means = model(frame)
        self.assertTrue((means > 0).all() and np.isfinite(means).all())
        self.assertAlmostEqual(means.sum() / frame["pts"].sum(), 1.0, delta=0.05)
        self.assertGreater(np.corrcoef(means, frame["pts"])[0, 1], 0.5)

    def test_a_new_player_and_a_new_opponent_get_no_effect(self) -> None:
        model, frame, _ = _fitted()
        row = frame.head(1).assign(player_id=999_999, opponent_team_id=999)
        fixed = frame.head(1)
        self.assertGreater(float(model(row)[0]), 0.0)
        np.testing.assert_allclose(model(row), model(row.assign(player_id=888_888)))
        self.assertNotEqual(float(model(row)[0]), float(model(fixed)[0]))

    def test_missing_inputs_take_the_fit_median(self) -> None:
        model, frame, _ = _fitted()
        rows = frame.head(4).copy()
        rows["noise_input"] = np.nan
        filled = rows.assign(noise_input=float(model.medians["noise_input"]))
        np.testing.assert_allclose(model(rows), model(filled))

    def test_importance_sums_to_one(self) -> None:
        model, _, _ = _fitted()
        weights = model.importance()
        self.assertAlmostEqual(float(weights.sum()), 1.0)
        self.assertGreater(weights["rate_input"], weights["noise_input"])


class TestCandidate(unittest.TestCase):
    def test_the_hierarchical_candidates_are_registered(self) -> None:
        for name in ("pymc hierarchical core mean-binned", "pymc hierarchical all mean-binned"):
            registered = prop_model.candidate(name)
            self.assertEqual(registered.kind, "pymc")
            self.assertEqual(registered.dispersion, "binned_mean")

    def test_they_are_not_in_the_choice_pool(self) -> None:
        for market in prop_model.MARKETS.values():
            kinds = {c.kind for c in prop_model.candidates_for(market)}
            self.assertNotIn("pymc", kinds)


if __name__ == "__main__":
    unittest.main()
