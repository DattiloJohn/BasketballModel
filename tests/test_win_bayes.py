"""Tests for src.modeling.win_bayes: the grouped-shrinkage logistic model on a small synthetic set."""

from __future__ import annotations

import functools
import unittest

import numpy as np
import numpy.typing as npt
import pandas as pd

from src.modeling import win_bayes, win_model
from src.modeling.win_bayes import HierarchicalLogit

COLUMNS = ["signal_a", "signal_b", "noise_a", "noise_b", "noise_c", "noise_d"]
GROUPS = ["real", "real", "junk", "junk", "junk", "junk"]


def _data(rows: int = 600, seed: int = 0) -> tuple[pd.DataFrame, npt.NDArray[np.int_]]:
    rng = np.random.default_rng(seed)
    x = pd.DataFrame(rng.normal(size=(rows, len(COLUMNS))), columns=COLUMNS)
    logits = 0.2 + 1.0 * x["signal_a"] - 0.8 * x["signal_b"]
    wins = (rng.random(rows) < 1 / (1 + np.exp(-logits))).astype(int)
    return x, wins


@functools.cache
def _fitted() -> tuple[HierarchicalLogit, pd.DataFrame]:
    x, y = _data()
    model = HierarchicalLogit(COLUMNS, GROUPS, draws=400, tune=400, chains=2, seed=3)
    return model.fit(x, y), x


class TestFit(unittest.TestCase):
    def test_recovers_the_signs_and_shrinks_the_noise_group(self) -> None:
        model, _ = _fitted()
        beta = model.coefficients()
        self.assertGreater(beta["signal_a"], 0.5)
        self.assertLess(beta["signal_b"], -0.4)
        self.assertLess(beta[["noise_a", "noise_b", "noise_c", "noise_d"]].abs().max(), 0.3)
        self.assertLess(model.group_scale["junk"], model.group_scale["real"])

    def test_probabilities_are_proper_and_follow_the_signal(self) -> None:
        model, x = _fitted()
        probabilities = model.predict_proba(x)
        self.assertEqual(probabilities.shape, (len(x), 2))
        np.testing.assert_allclose(probabilities.sum(axis=1), 1.0)
        self.assertTrue(((probabilities > 0) & (probabilities < 1)).all())
        signal = x["signal_a"] - x["signal_b"]
        self.assertGreater(np.corrcoef(probabilities[:, 1], signal)[0, 1], 0.8)

    def test_diagnostics_are_recorded(self) -> None:
        model, _ = _fitted()
        self.assertLessEqual(model.divergences, 2)
        self.assertLess(model.max_rhat, 1.1)

    def test_missing_values_take_the_fit_median(self) -> None:
        model, x = _fitted()
        rows = x.head(5).copy()
        rows.loc[:, "noise_a"] = np.nan
        filled = rows.assign(noise_a=float(model.medians["noise_a"]))
        np.testing.assert_allclose(model.predict_proba(rows), model.predict_proba(filled))

    def test_same_seed_same_posterior(self) -> None:
        model, x = _fitted()
        _, y = _data()
        again = HierarchicalLogit(COLUMNS, GROUPS, draws=400, tune=400, chains=2, seed=3).fit(x, y)
        np.testing.assert_allclose(again.beta_draws, model.beta_draws, rtol=1e-6)


class TestGroupsAndBuilder(unittest.TestCase):
    def test_columns_take_their_family_or_other(self) -> None:
        groups = win_bayes.column_groups(["elo_logit", "kalman_margin", "made_up_column"])
        self.assertEqual(groups[0], "elo")
        self.assertEqual(groups[1], "kalman")
        self.assertEqual(groups[2], win_bayes.OTHER_GROUP)

    def test_the_candidates_are_registered_and_have_builders(self) -> None:
        for name in ("bayes availability", "bayes availability+kalman", "bayes all columns"):
            registered = win_model.candidate(name)
            self.assertEqual(registered.kind, "bayes_logistic")
            self.assertTrue(callable(registered.builder()))

    def test_the_builder_fits_on_fit_and_calibration_rows_together(self) -> None:
        x, y = _data(rows=300)
        build = win_bayes.hierarchical_logit_builder(
            dict(zip(COLUMNS, GROUPS, strict=True)), 100, 100
        )
        model = build(x.iloc[:200], pd.Series(y[:200]), x.iloc[200:], pd.Series(y[200:]))
        assert isinstance(model, HierarchicalLogit)
        self.assertEqual(model.beta_draws.shape[1], len(COLUMNS))
        self.assertEqual(model.predict_proba(x).shape, (300, 2))


if __name__ == "__main__":
    unittest.main()
