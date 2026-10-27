"""Tests for src.modeling.model_search (BaseballModel's model search) and its report."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from numpy.typing import NDArray
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from src.modeling import model_search as ms
from src.modeling import reporting


def _synthetic(rows: int = 600, seed: int = 0) -> tuple[pd.DataFrame, pd.Series[int]]:
    """A weak, mostly linear home-win signal with one missing value."""
    rng = np.random.default_rng(seed)
    features = pd.DataFrame(
        {"elo_logit": rng.normal(0.3, 0.6, rows), "noise": rng.normal(size=rows)}
    )
    home_win = (rng.random(rows) < 1 / (1 + np.exp(-features["elo_logit"]))).astype(int)
    features.loc[3, "noise"] = np.nan
    return features, pd.Series(home_win)


def _small_registry() -> dict[str, ms.ModelSpec]:
    return {
        "Logistic": ms.ModelSpec(
            estimator=LogisticRegression(max_iter=500),
            parameter_space={"C": [0.1, 1.0]},
            search_iterations=None,
        ),
        "XGBoost": ms.ModelSpec(
            estimator=XGBClassifier(n_estimators=20, max_depth=1, n_jobs=1, verbosity=0),
            parameter_space={"learning_rate": [0.05, 0.1]},
            search_iterations=None,
        ),
        "LightGBM": ms.ModelSpec(
            estimator=LGBMClassifier(n_estimators=20, num_leaves=3, verbose=-1, n_jobs=1),
            parameter_space={"learning_rate": [0.05, 0.1]},
            search_iterations=None,
        ),
    }


class TestRegistry(unittest.TestCase):
    def test_the_ten_baseball_model_families(self) -> None:
        self.assertEqual(
            list(ms.build_model_registry()),
            [
                "LDA", "Logistic", "XGBoost", "LightGBM", "CatBoost", "Random Forest",
                "Gradient Boosting", "HistGradientBoosting", "AdaBoost", "MLP",
            ],
        )  # fmt: skip


class TestSplits(unittest.TestCase):
    def test_season_split_trains_on_early_seasons_with_their_medians(self) -> None:
        features = pd.DataFrame({"x": [1.0, np.nan, 3.0, 100.0, np.nan]})
        labels = pd.Series([0, 1, 0, 1, 1])
        seasons = pd.Series([2010, 2011, 2012, 2019, 2019])
        split = ms.season_split(features, labels, seasons, train=(2011, 2018), test=(2019, 2025))
        self.assertEqual(len(split.x_train), 2)  # 2010 is the burn-in
        self.assertEqual(split.x_test["x"].tolist(), [100.0, 3.0])  # gap filled from training
        self.assertEqual(split.y_test.tolist(), [1, 1])

    def test_selection_slices_are_in_order_and_non_empty(self) -> None:
        features, labels = _synthetic(100)
        splits = ms.split_for_selection(features, labels)
        self.assertEqual((len(splits.x_fit), len(splits.x_cal), len(splits.x_sel)), (60, 20, 20))
        self.assertEqual(splits.x_sel.index[0], 80)
        with self.assertRaises(ValueError):
            ms.split_for_selection(features.iloc[:2], labels.iloc[:2])


class TestComposites(unittest.TestCase):
    def test_shrinkage_weight_one_is_the_identity(self) -> None:
        features, labels = _synthetic(200)
        model = ms.EloProbability()
        shrunk = ms.ShrinkageWrapper(model, 1.0, 0.5).fit(features, labels)
        np.testing.assert_allclose(shrunk.predict_proba(features), model.predict_proba(features))
        halfway = ms.ShrinkageWrapper(model, 0.0, 0.6).fit(features, labels)
        np.testing.assert_allclose(halfway.predict_proba(features)[:, 1], 0.6)

    def test_ensemble_weights_are_convex(self) -> None:
        labels = pd.Series([0, 1, 1, 0, 1] * 20)
        good = labels.to_numpy(dtype=float) * 0.6 + 0.2
        weights = ms.optimize_ensemble_weights([good, np.full(len(labels), 0.5)], labels)
        self.assertAlmostEqual(float(weights.sum()), 1.0, places=6)
        self.assertGreater(weights[0], weights[1])

    def test_elo_probability_is_the_logistic_of_elo_logit(self) -> None:
        frame = pd.DataFrame({"elo_logit": [0.0, np.log(3.0)]})
        np.testing.assert_allclose(ms.EloProbability().predict_proba(frame)[:, 1], [0.5, 0.75])


class TestRunAllModels(unittest.TestCase):
    def test_search_calibrates_ensembles_and_scores_every_model_on_test(self) -> None:
        features, labels = _synthetic(800)
        features = features.fillna(0.0)
        result = ms.run_all_models(
            features.iloc[:600], features.iloc[600:], labels.iloc[:600], labels.iloc[600:],
            registry=_small_registry(), show_progress=False,
        )  # fmt: skip
        self.assertEqual(
            set(result.test_brier), {"Logistic", "XGBoost", "LightGBM", ms.ENSEMBLE_NAME}
        )
        best = min(result.shrinkage, key=lambda name: result.shrinkage[name].selection_brier)
        self.assertEqual(result.best_model_name, best)
        self.assertTrue(all(0 < brier < 0.3 for brier in result.test_brier.values()))

        models = reporting.searched_models(result, {"Elo alone": ms.EloProbability()})
        table = reporting.model_leaderboard(
            models, features.iloc[600:], labels.iloc[600:], features.iloc[:600], labels.iloc[:600]
        )
        self.assertEqual(len(table), 5)
        self.assertTrue(table["test_brier"].is_monotonic_increasing)
        self.assertIn("Test Brier", reporting.search_summary(result, labels.iloc[600:]))
        reporting.plot_roc_curves(models, features.iloc[600:], labels.iloc[600:])
        reporting.plot_calibration_curves(models, features.iloc[600:], labels.iloc[600:])


class TestWinnerBuilder(unittest.TestCase):
    def _search(self, registry: dict[str, ms.ModelSpec]) -> ms.ModelSearchResult:
        features, labels = _synthetic(800)
        features = features.fillna(0.0)
        return ms.run_all_models(
            features.iloc[:600], features.iloc[600:], labels.iloc[:600], labels.iloc[600:],
            registry=registry, show_progress=False,
        )  # fmt: skip

    def _refit_and_predict(self, result: ms.ModelSearchResult) -> NDArray[np.float64]:
        features, labels = _synthetic(500, seed=1)
        features = features.fillna(0.0)
        model = ms.winner_builder(result)(
            features.iloc[:320], labels.iloc[:320], features.iloc[320:400], labels.iloc[320:400]
        )
        probabilities: NDArray[np.float64] = model.predict_proba(features.iloc[400:])[:, 1]
        return probabilities

    def test_an_ensemble_winner_refits_its_three_tuned_boosters(self) -> None:
        registry = _small_registry()
        registry.pop("Logistic")
        registry["CatBoost"] = ms.ModelSpec(
            estimator=ms.build_model_registry()["CatBoost"].estimator,
            parameter_space={"iterations": [30], "depth": [1]},
            search_iterations=None,
        )
        result = self._search(registry)
        result = result.model_copy(update={"best_model_name": ms.ENSEMBLE_NAME})
        members = ms.tuned_members(result)
        self.assertEqual(list(members), list(ms.ENSEMBLE_MEMBERS))
        self.assertEqual(members["CatBoost"].estimator.get_params()["iterations"], 30)
        probabilities = self._refit_and_predict(result)
        self.assertEqual(len(probabilities), 100)
        self.assertTrue(((probabilities > 0) & (probabilities < 1)).all())

    def test_a_single_winner_keeps_its_tuned_parameters_and_calibration(self) -> None:
        registry = {
            "Logistic": ms.ModelSpec(
                estimator=Pipeline([("scaler", StandardScaler()), ("lr", LogisticRegression())]),
                parameter_space={"lr__C": [0.01]},
                search_iterations=None,
            )
        }
        result = self._search(registry)
        member = ms.tuned_members(result)["Logistic"]
        self.assertEqual(member.estimator.get_params()["lr__C"], 0.01)
        self.assertIn(member.calibration_method, ms.CALIBRATION_METHODS)
        self.assertEqual(len(self._refit_and_predict(result)), 100)


class TestSavedSearch(unittest.TestCase):
    def test_a_search_is_found_only_for_the_same_data(self) -> None:
        features, labels = _synthetic(300)
        features = features.fillna(0.0)
        result = ms.run_all_models(
            features.iloc[:200], features.iloc[200:], labels.iloc[:200], labels.iloc[200:],
            registry={"Logistic": _small_registry()["Logistic"]}, show_progress=False,
        )  # fmt: skip
        with tempfile.TemporaryDirectory() as directory:
            ms.save_search(result, features, labels, Path(directory))
            loaded = ms.load_search(features, labels, Path(directory))
            self.assertEqual(loaded.best_model_name, result.best_model_name)
            with self.assertRaises(ms.ModelLoadError):
                ms.load_search(features.iloc[:-1], labels.iloc[:-1], Path(directory))
            ms.search_path(features, labels, Path(directory)).write_bytes(b"not a pickle")
            with self.assertRaises(ms.ModelLoadError):
                ms.load_search(features, labels, Path(directory))


if __name__ == "__main__":
    unittest.main()
