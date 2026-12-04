"""BaseballModel's model search, run on the NBA home-win model's inputs.

:func:`run_all_models` searches a registry of classifiers for the best Brier score under
time-series cross-validation, calibrates each on a held-out slice (Platt/sigmoid and isotonic,
keeping whichever calibrates better on a clean selection slice), builds a Brier-weighted
soft-voting ensemble of the boosters, fits base-rate shrinkage, picks the winner on the selection
slice and returns everything — with each model's test Brier as an honest holdout score — in a
:class:`ModelSearchResult`. The registry, search spaces and budgets are BaseballModel's
(``src/modeling/run_models.py`` there), so the two projects run the same ten families: LDA,
Logistic, XGBoost, LightGBM, CatBoost, Random Forest, Gradient Boosting, HistGradientBoosting,
AdaBoost and an MLP, plus the XGBoost + LightGBM + CatBoost ensemble.

This is a comparison, not the model choice: the adopted model is chosen by walk-forward
(:mod:`src.modeling.win_model`). :func:`season_split` trains on 2011-2018 and tests on
2019-2025, so the confirmation seasons inform nothing here either. Every split inside the
training rows is positional, so the rows must be in game order.

Plots and tables live in :mod:`src.modeling.reporting`.
"""

from __future__ import annotations

import argparse
import pickle
import sys
import time
import warnings
from collections.abc import Mapping, Sequence
from datetime import datetime
from pathlib import Path
from typing import Any, Final, NamedTuple, TypeAlias

import joblib
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict, PositiveInt
from scipy.optimize import minimize, minimize_scalar
from scipy.special import expit
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import (
    AdaBoostClassifier,
    GradientBoostingClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.exceptions import ConvergenceWarning, FitFailedWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV, TimeSeriesSplit
from sklearn.model_selection import ParameterGrid as GridCandidates
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
from tqdm import tqdm  # type: ignore[import-untyped]  # no stubs installed
from xgboost import XGBClassifier

from src.core.config import PROJECT_ROOT, get_logger, get_settings
from src.features.feature_sets import build_feature_set, load_allowed_feature_columns
from src.modeling import win_model
from src.modeling.model_runs import environment, input_hash
from src.modeling.run_models import (
    SEED,
    EstimatorBuilder,
    Features,
    Labels,
    Probabilities,
    ProbabilityModel,
    home_win_probability,
    logistic_builder,
)
from src.warehouse.warehouse import connect

logger = get_logger(__name__)

CV_SPLITS: Final[int] = 5
SCORING: Final[str] = "neg_brier_score"
CALIBRATION_SLICE_FRACTION: Final[float] = 0.2
"""Share of the training rows (after the fit slice) that fits each calibrator."""
SELECTION_SLICE_FRACTION: Final[float] = 0.2
"""Tail share of the training rows that picks calibration, shrinkage and the winner."""
CALIBRATION_METHODS: Final[tuple[str, ...]] = ("sigmoid", "isotonic")
SHRINKAGE_IDENTITY_THRESHOLD: Final[float] = 0.999
"""A fitted shrinkage weight at or above this is treated as no shrinkage."""
N_JOBS: Final[int] = get_settings().runtime.n_jobs
DECISION_THRESHOLD: Final[float] = 0.5
"""A home win is called at or above this probability (the project's accuracy convention)."""
ENSEMBLE_NAME: Final[str] = "Ensemble (XGB+LGBM+Cat)"
ENSEMBLE_MEMBERS: Final[tuple[str, ...]] = ("XGBoost", "LightGBM", "CatBoost")
TRAIN_SEASONS: Final[tuple[int, int]] = (2011, 2018)
"""Training seasons, inclusive: 2010-11 is Elo's burn-in and 2019 on confirms."""
TEST_SEASONS: Final[tuple[int, int]] = (2019, 2025)
SEARCHES_DIR: Final[Path] = PROJECT_ROOT / "data" / "models" / "searches"
"""Saved model searches, one file per training matrix: ``search_<input hash>.joblib``."""

ParameterGrid: TypeAlias = dict[str, list[object]]


class ModelLoadError(RuntimeError):
    """No saved search for this data, or it was built with other library versions."""


# ---------------------------------------------------------------------------
# Composite estimators
# ---------------------------------------------------------------------------
class ProbabilityEnsemble(ClassifierMixin, BaseEstimator):  # type: ignore[misc]  # sklearn is untyped
    """Weighted soft vote over already-fitted members' calibrated probabilities.

    ``weights`` (convex, summing to 1) are optimised for Brier; ``None`` averages.
    """

    def __init__(
        self,
        members: Sequence[ProbabilityModel] | None = None,
        weights: NDArray[np.float64] | None = None,
    ) -> None:
        """Store the fitted members and their weights (``None`` = equal weights)."""
        self.members = members
        self.weights = weights

    def fit(self, features: Features, labels: Labels | None = None) -> ProbabilityEnsemble:
        """Mark the ensemble fitted; the members already are."""
        self.classes_ = np.array([0, 1])
        return self

    def predict_proba(self, features: Features) -> Probabilities:
        """Weighted average of the members' class probabilities.

        Raises:
            ValueError: If the ensemble has no members.
        """
        members = list(self.members or [])
        if not members:
            raise ValueError("ProbabilityEnsemble has no members")
        stacked = np.stack([member.predict_proba(features) for member in members])
        weights: NDArray[np.float64]
        if self.weights is None:
            weights = np.full(len(members), 1 / len(members), dtype=np.float64)
        else:
            weights = np.asarray(self.weights, dtype=np.float64)
        blended = np.asarray(np.tensordot(weights, stacked, axes=(0, 0)), dtype=np.float64)
        return blended

    def predict(self, features: Features) -> NDArray[np.int64]:
        """Home win (1) when the blended probability reaches :data:`DECISION_THRESHOLD`."""
        calls: NDArray[np.int64] = (
            self.predict_proba(features)[:, 1] >= DECISION_THRESHOLD
        ).astype(int)
        return calls


class ShrinkageWrapper(ClassifierMixin, BaseEstimator):  # type: ignore[misc]  # sklearn is untyped
    """Blend a model's home-win probability toward the base rate.

    ``p' = weight * p + (1 - weight) * base_rate``; ``weight = 1`` is the identity.
    """

    def __init__(
        self, model: ProbabilityModel | None = None, weight: float = 1.0, base_rate: float = 0.5
    ) -> None:
        """Store the fitted model, the blend weight and the base rate to shrink toward."""
        self.model = model
        self.weight = weight
        self.base_rate = base_rate

    def fit(self, features: Features, labels: Labels | None = None) -> ShrinkageWrapper:
        """Mark the wrapper fitted; the wrapped model already is."""
        self.classes_ = np.array([0, 1])
        return self

    def predict_proba(self, features: Features) -> Probabilities:
        """Class probabilities after shrinkage.

        Raises:
            ValueError: If there is no model to wrap.
        """
        if self.model is None:
            raise ValueError("ShrinkageWrapper has no model to wrap")
        home = home_win_probability(self.model, features)
        home = self.weight * home + (1 - self.weight) * self.base_rate
        shrunk: Probabilities = np.column_stack([1 - home, home])
        return shrunk


class EloProbability:
    """Elo alone as a model: the home-win probability is the logistic of ``elo_logit``."""

    def predict_proba(self, features: Features) -> Probabilities:
        """``(away, home)`` probabilities from the ``elo_logit`` column."""
        home = np.asarray(expit(features["elo_logit"].to_numpy(dtype=float)), dtype=np.float64)
        probabilities: Probabilities = np.column_stack([1 - home, home])
        return probabilities


def optimize_ensemble_weights(
    member_probabilities: Sequence[Probabilities], labels: Labels
) -> NDArray[np.float64]:
    """Convex weights minimising the blend's Brier score (equal weights if unconverged)."""
    probability_matrix = np.column_stack(member_probabilities)
    outcomes = np.asarray(labels, dtype=float)
    member_count = probability_matrix.shape[1]
    equal_weights = np.full(member_count, 1 / member_count)
    solution = minimize(
        lambda weights: np.mean((probability_matrix @ weights - outcomes) ** 2),
        equal_weights,
        method="SLSQP",
        bounds=[(0.0, 1.0)] * member_count,
        constraints={"type": "eq", "fun": lambda weights: weights.sum() - 1.0},
    )
    if not solution.success:
        logger.warning(
            "ensemble weights did not converge (%s); using equal weights", solution.message
        )
        return equal_weights
    weights: NDArray[np.float64] = solution.x
    return weights


def optimize_shrinkage(probabilities: Probabilities, labels: Labels, base_rate: float) -> float:
    """Blend weight in [0, 1] minimising the Brier score of ``w*p + (1-w)*base_rate``."""
    predicted = np.asarray(probabilities, dtype=float)
    outcomes = np.asarray(labels, dtype=float)
    solution = minimize_scalar(
        lambda weight: np.mean((weight * predicted + (1 - weight) * base_rate - outcomes) ** 2),
        bounds=(0.0, 1.0),
        method="bounded",
    )
    return float(solution.x)


# ---------------------------------------------------------------------------
# Model registry (BaseballModel's spaces and budgets)
# ---------------------------------------------------------------------------
class ModelSpec(BaseModel):
    """One model family: an unfitted estimator, its search space and search budget."""

    model_config = ConfigDict(frozen=True, extra="forbid", arbitrary_types_allowed=True)

    estimator: object
    parameter_space: ParameterGrid | list[ParameterGrid]
    search_iterations: PositiveInt | None
    """Randomised-search samples; ``None`` searches the full grid."""


def _linear_specs() -> dict[str, ModelSpec]:
    return {
        "LDA": ModelSpec(
            estimator=Pipeline(
                [("scaler", StandardScaler()), ("lda", LinearDiscriminantAnalysis())]
            ),
            parameter_space=[
                {"lda__solver": ["svd"], "lda__shrinkage": [None]},
                {
                    "lda__solver": ["lsqr", "eigen"],
                    "lda__shrinkage": [None, "auto", 0.1, 0.25, 0.5, 0.75],
                },
            ],
            search_iterations=None,
        ),
        "Logistic": ModelSpec(
            estimator=Pipeline(
                [
                    ("scaler", StandardScaler()),
                    ("lr", LogisticRegression(max_iter=2000, random_state=SEED)),
                ]
            ),
            parameter_space=[
                {
                    "lr__penalty": ["l2"],
                    "lr__solver": ["lbfgs"],
                    "lr__C": [0.0003, 0.001, 0.003, 0.01, 0.03, 0.1, 1.0],
                },
                {
                    "lr__penalty": ["l1"],
                    "lr__solver": ["liblinear"],
                    "lr__C": [0.003, 0.01, 0.03, 0.1, 1.0],
                },
            ],
            search_iterations=None,
        ),
    }


def _booster_specs() -> dict[str, ModelSpec]:
    return {
        "XGBoost": ModelSpec(
            estimator=XGBClassifier(
                objective="binary:logistic", eval_metric="logloss",
                random_state=SEED, n_jobs=1, verbosity=0,
            ),
            parameter_space={
                "n_estimators": [200, 400, 800, 2000],
                "max_depth": [1, 2, 3, None],
                "learning_rate": [0.001, 0.005, 0.01, 0.02, 0.03],
                "subsample": [0.5, 0.6, 0.7],
                "colsample_bytree": [0.3, 0.4, 0.5],
                "colsample_bylevel": [0.5, 0.7, 1.0],
                "min_child_weight": [100, 200, 400],
                "reg_lambda": [50, 150, 400, 1000],
                "reg_alpha": [0, 1, 10],
                "gamma": [0, 0.5, 2.0],
            },
            search_iterations=60,
        ),
        "LightGBM": ModelSpec(
            estimator=LGBMClassifier(
                objective="binary", random_state=SEED, verbose=-1, n_jobs=1, subsample_freq=1
            ),
            parameter_space={
                "n_estimators": [200, 400, 800, 2000],
                "num_leaves": [3, 5, 7, 15],
                "max_depth": [2, 3, -1],
                "learning_rate": [0.005, 0.01, 0.02],
                "subsample": [0.5, 0.6, 0.7],
                "colsample_bytree": [0.3, 0.4, 0.5],
                "min_child_samples": [200, 400, 800],
                "reg_lambda": [50, 150, 400, 1000],
                "reg_alpha": [0, 1, 10],
                "min_split_gain": [0.0, 0.5, 2.0],
                "path_smoothing": [0.0, 1.0, 10.0],
                "extra_trees": [False, True],
            },
            search_iterations=60,
        ),
        "CatBoost": ModelSpec(
            estimator=CatBoostClassifier(
                loss_function="Logloss", eval_metric="Logloss", verbose=False,
                random_seed=SEED, thread_count=1, bootstrap_type="Bernoulli",
                allow_writing_files=False,
            ),
            parameter_space={
                "iterations": [200, 400, 800],
                "depth": [1, 2, 3, 4],
                "learning_rate": [0.005, 0.01, 0.02],
                "l2_leaf_reg": [10, 30, 100, 300],
                "random_strength": [1.0, 5.0, 20.0],
                "rsm": [0.3, 0.4, 0.5],
                "subsample": [0.5, 0.7],
                "border_count": [32, 64, 128],
                "leaf_estimation_iterations": [1, 5],
            },
            search_iterations=50,
        ),
    }  # fmt: skip


def _tree_specs() -> dict[str, ModelSpec]:
    return {
        "Random Forest": ModelSpec(
            estimator=RandomForestClassifier(random_state=SEED, n_jobs=1),
            parameter_space={
                "n_estimators": [300, 500, 1000, 2000],
                "max_depth": [3, 4, 6, 8, 10, 20],
                "min_samples_leaf": [50, 100, 200, 400],
                "min_samples_split": [20, 50, 100],
                "max_features": ["sqrt", 0.2, 0.3, 0.5],
                "max_samples": [0.5, 0.7, 0.9],
                "ccp_alpha": [0.0, 1e-5, 1e-4],
                "criterion": ["gini", "log_loss"],
            },
            search_iterations=40,
        ),
        "Gradient Boosting": ModelSpec(
            estimator=GradientBoostingClassifier(random_state=SEED),
            parameter_space={
                "n_estimators": [200, 400, 800, 2000],
                "learning_rate": [0.001, 0.005, 0.01, 0.02],
                "max_depth": [1, 2, 5, 10, 20, 40],
                "subsample": [0.5, 0.6, 0.8],
                "min_samples_leaf": [50, 100, 200, 400],
                "min_samples_split": [20, 50, 100],
                "max_features": ["sqrt", 0.3, 0.5],
                "ccp_alpha": [0.0, 1e-5, 1e-4],
            },
            search_iterations=40,
        ),
        "HistGradientBoosting": ModelSpec(
            estimator=HistGradientBoostingClassifier(random_state=SEED, early_stopping=False),
            parameter_space={
                "learning_rate": [0.001, 0.005, 0.01, 0.02],
                "max_iter": [200, 400, 800, 2000],
                "max_leaf_nodes": [3, 7, 15, 20],
                "max_depth": [2, 3, None],
                "l2_regularization": [10.0, 50.0, 150.0, 500.0],
                "min_samples_leaf": [100, 200, 400, 800],
                "max_features": [0.3, 0.5, 1.0],
                "max_bins": [32, 64, 255],
            },
            search_iterations=40,
        ),
        "AdaBoost": ModelSpec(
            estimator=AdaBoostClassifier(
                estimator=DecisionTreeClassifier(max_depth=1), random_state=SEED
            ),
            parameter_space={
                "n_estimators": [50, 100, 200, 400, 800],
                "learning_rate": [0.01, 0.03, 0.1, 0.3, 1.0],
                "estimator__max_depth": [1, 2, 3],
                "estimator__min_samples_leaf": [50, 100, 200, 400],
            },
            search_iterations=30,
        ),
    }


def _neural_specs() -> dict[str, ModelSpec]:
    return {
        "MLP": ModelSpec(
            estimator=Pipeline(
                [
                    ("scaler", StandardScaler()),
                    (
                        "mlp",
                        MLPClassifier(
                            solver="adam", random_state=SEED, early_stopping=True,
                            n_iter_no_change=10, tol=1e-6, max_iter=20000,
                        ),
                    ),
                ]
            ),
            parameter_space={
                "mlp__hidden_layer_sizes": [
                    (1,), (2,), (4,), (8,), (16,), (32,), (4, 2), (8, 4), (16, 8), (32, 16),
                ],
                "mlp__alpha": [0.03, 0.1, 0.3, 1.0, 2.0, 3.0, 5.0],
                "mlp__learning_rate_init": [0.0001, 0.0003, 0.001, 0.003, 0.01],
                "mlp__activation": ["relu", "tanh", "logistic"],
                "mlp__batch_size": [32, 64, 128, 256, 512],
                "mlp__n_iter_no_change": [10, 20],
                "mlp__validation_fraction": [0.1, 0.2],
            },
            search_iterations=30,
        ),
    }  # fmt: skip


def build_model_registry() -> dict[str, ModelSpec]:
    """Every model family searched by :func:`run_all_models`, in search order.

    BaseballModel's registry unchanged: shallow, heavily regularised boosters, large leaves, and
    a "refuse the split" control in every booster space, because a home-win target carries
    little signal and every model that fit the training set harder generalised worse there.
    """
    return {**_linear_specs(), **_booster_specs(), **_tree_specs(), **_neural_specs()}


# ---------------------------------------------------------------------------
# Splits
# ---------------------------------------------------------------------------
class SeasonSplit(NamedTuple):
    """Training and test rows cut by season (both in game order)."""

    x_train: Features
    x_test: Features
    y_train: Labels
    y_test: Labels
    train_medians: pd.Series[float]


def season_split(
    features: Features,
    labels: Labels,
    seasons: pd.Series[int],
    train: tuple[int, int] = TRAIN_SEASONS,
    test: tuple[int, int] = TEST_SEASONS,
) -> SeasonSplit:
    """Train on ``train`` seasons, test on ``test`` seasons; fill gaps with training medians.

    Raises:
        ValueError: If either side has no rows.
    """
    in_train = seasons.between(*train).to_numpy()
    in_test = seasons.between(*test).to_numpy()
    if not in_train.any() or not in_test.any():
        raise ValueError(f"no rows for training seasons {train} or test seasons {test}")
    medians = features[in_train].median(numeric_only=True).fillna(0.0)
    return SeasonSplit(
        x_train=features[in_train].fillna(medians).reset_index(drop=True),
        x_test=features[in_test].fillna(medians).reset_index(drop=True),
        y_train=labels[in_train].reset_index(drop=True),
        y_test=labels[in_test].reset_index(drop=True),
        train_medians=medians,
    )


class SelectionSplits(NamedTuple):
    """The training rows split, in time order, into fit, calibration and selection slices."""

    x_fit: Features
    y_fit: Labels
    x_cal: Features
    y_cal: Labels
    x_sel: Features
    y_sel: Labels


def split_for_selection(x_train: Features, y_train: Labels) -> SelectionSplits:
    """Split the training rows by position into fit / calibration / selection slices.

    Raises:
        ValueError: If a slice would be empty (too few training rows).
    """
    row_count = len(x_train)
    fit_end = int(row_count * (1 - CALIBRATION_SLICE_FRACTION - SELECTION_SLICE_FRACTION))
    calibration_end = int(row_count * (1 - SELECTION_SLICE_FRACTION))
    if not 0 < fit_end < calibration_end < row_count:
        raise ValueError(
            f"{row_count} training rows are too few for non-empty fit / calibration / "
            "selection slices"
        )
    return SelectionSplits(
        x_fit=x_train.iloc[:fit_end],
        y_fit=y_train.iloc[:fit_end],
        x_cal=x_train.iloc[fit_end:calibration_end],
        y_cal=y_train.iloc[fit_end:calibration_end],
        x_sel=x_train.iloc[calibration_end:],
        y_sel=y_train.iloc[calibration_end:],
    )


# ---------------------------------------------------------------------------
# Search, calibration, ensemble and selection
# ---------------------------------------------------------------------------
class ModelSearchScore(BaseModel):
    """The best hyper-parameters found for a family and their cross-validated score."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    best_params: dict[str, object]
    best_cv_negative_brier: float


class ShrinkageFit(BaseModel):
    """Shrinkage weight fitted on the selection slice and the resulting Brier score."""

    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")

    weight: float
    selection_brier: float


class ModelSearchResult(BaseModel):
    """Everything :func:`run_all_models` produces."""

    model_config = ConfigDict(frozen=True, extra="forbid", arbitrary_types_allowed=True)

    best_model_name: str
    """The model with the lowest deployed-form Brier on the selection slice."""
    best_estimator: object
    search_scores: dict[str, ModelSearchScore]
    models: dict[str, object]
    """Calibrated models plus the ensemble, unshrunk."""
    deployed_models: dict[str, object]
    shrinkage: dict[str, ShrinkageFit]
    test_brier: dict[str, float]
    """Deployed-form test Brier per model: an honest holdout score, never used to choose."""
    base_rate: float
    training_seconds: float


def make_search(spec: ModelSpec, cv: TimeSeriesSplit) -> GridSearchCV | RandomizedSearchCV:
    """The full grid when ``spec`` sets no ``search_iterations``, otherwise seeded random draws."""
    if spec.search_iterations is None:
        return GridSearchCV(
            spec.estimator, spec.parameter_space, scoring=SCORING, cv=cv, n_jobs=N_JOBS
        )
    return RandomizedSearchCV(
        spec.estimator,
        spec.parameter_space,
        n_iter=spec.search_iterations,
        scoring=SCORING,
        cv=cv,
        n_jobs=N_JOBS,
        random_state=SEED,
    )


def search_fit_count(spec: ModelSpec, cv: TimeSeriesSplit) -> int:
    """Model fits one family's search runs: its candidates times the folds."""
    candidates = spec.search_iterations or len(GridCandidates(spec.parameter_space))
    return int(candidates * cv.get_n_splits())


def search_models(
    registry: Mapping[str, ModelSpec],
    x_fit: Features,
    y_fit: Labels,
    cv: TimeSeriesSplit,
    show_progress: bool = False,
) -> dict[str, GridSearchCV | RandomizedSearchCV]:
    """Fit every family's hyper-parameter search on the fit slice.

    Two expected warnings are silenced here only. The MLP's stopping rule usually ends training
    before ``max_iter`` (``ConvergenceWarning``). A setting that cannot be fit on a fold scores
    NaN and is never chosen (``FitFailedWarning`` and the search's "non-finite" warning): LDA's
    eigen solver without shrinkage fails on the earliest fold, where ``is_playoffs`` is constant.
    Such settings are logged instead.
    """
    searches: dict[str, GridSearchCV | RandomizedSearchCV] = {}
    progress = tqdm(registry.items(), total=len(registry), unit="model", disable=not show_progress)
    for name, spec in progress:
        progress.set_postfix_str(f"searching {name} ({search_fit_count(spec, cv)} fits)")
        search = make_search(spec, cv)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=ConvergenceWarning)
            warnings.simplefilter("ignore", category=FitFailedWarning)
            warnings.filterwarnings(
                "ignore", message="One or more of the test scores are non-finite"
            )
            search.fit(x_fit, y_fit)
        failed = int(np.isnan(np.asarray(search.cv_results_["mean_test_score"], dtype=float)).sum())
        if failed:
            logger.info("  %s: %d setting(s) could not be fit on every fold; skipped", name, failed)
        searches[name] = search
    return searches


def calibrate_prefit(
    estimator: object, method: str, x_cal: Features, y_cal: Labels
) -> CalibratedClassifierCV:
    """Calibrate an already-fitted estimator on ``(x_cal, y_cal)`` without refitting it."""
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=".*cv='prefit'.*deprecated", category=UserWarning)
        calibrated: CalibratedClassifierCV = CalibratedClassifierCV(
            estimator, method=method, cv="prefit"
        ).fit(x_cal, y_cal)
    return calibrated


def calibrate_best_estimators(
    searches: Mapping[str, GridSearchCV | RandomizedSearchCV], splits: SelectionSplits
) -> dict[str, CalibratedClassifierCV]:
    """Keep each best estimator's better calibration (sigmoid or isotonic) on the selection slice.

    Raises:
        ValueError: If no calibration of a model scores a finite selection Brier.
    """
    models: dict[str, CalibratedClassifierCV] = {}
    for name, search in searches.items():
        best_calibrated, best_brier = None, np.inf
        for method in CALIBRATION_METHODS:
            calibrated = calibrate_prefit(
                search.best_estimator_, method, splits.x_cal, splits.y_cal
            )
            brier = brier_score_loss(splits.y_sel, home_win_probability(calibrated, splits.x_sel))
            if brier < best_brier:
                best_calibrated, best_brier = calibrated, brier
        if best_calibrated is None:
            raise ValueError(f"no calibration of {name} gave a finite selection Brier")
        models[name] = best_calibrated
    return models


def weighted_booster_ensemble(
    models: Mapping[str, ProbabilityModel], splits: SelectionSplits
) -> ProbabilityEnsemble | None:
    """Brier-weighted soft vote of the calibrated boosters (``None`` if fewer than two)."""
    members = [models[name] for name in ENSEMBLE_MEMBERS if name in models]
    if len(members) < 2:
        return None
    member_probabilities = [home_win_probability(member, splits.x_sel) for member in members]
    weights = optimize_ensemble_weights(member_probabilities, splits.y_sel)
    return ProbabilityEnsemble(members, weights).fit(splits.x_sel, splits.y_sel)


def fit_shrinkage(
    models: Mapping[str, ProbabilityModel], splits: SelectionSplits, base_rate: float
) -> dict[str, ShrinkageFit]:
    """Per-model shrinkage weight fitted on the selection slice (never the test set)."""
    fits: dict[str, ShrinkageFit] = {}
    for name, model in models.items():
        probabilities = home_win_probability(model, splits.x_sel)
        weight = optimize_shrinkage(probabilities, splits.y_sel, base_rate)
        shrunk = weight * probabilities + (1 - weight) * base_rate
        fits[name] = ShrinkageFit(
            weight=weight, selection_brier=float(brier_score_loss(splits.y_sel, shrunk))
        )
    return fits


def deploy_with_shrinkage(
    models: Mapping[str, ProbabilityModel],
    shrinkage: Mapping[str, ShrinkageFit],
    base_rate: float,
    splits: SelectionSplits,
) -> dict[str, ProbabilityModel]:
    """Wrap each model in its shrinkage unless the fitted weight is effectively 1."""
    deployed: dict[str, ProbabilityModel] = {}
    for name, model in models.items():
        weight = shrinkage[name].weight
        if weight < SHRINKAGE_IDENTITY_THRESHOLD:
            deployed[name] = ShrinkageWrapper(model, weight, base_rate).fit(
                splits.x_sel, splits.y_sel
            )
        else:
            deployed[name] = model
    return deployed


def run_all_models(
    x_train: Features,
    x_test: Features,
    y_train: Labels,
    y_test: Labels,
    registry: Mapping[str, ModelSpec] | None = None,
    show_progress: bool = True,
) -> ModelSearchResult:
    """Search, calibrate, ensemble and shrink every model; pick the best on the selection slice.

    The test set never influences any choice, so every ``test_brier`` is an honest holdout score.
    """
    started_at = time.time()
    base_rate = float(np.asarray(y_train).mean())
    splits = split_for_selection(x_train, y_train)
    searches = search_models(
        registry if registry is not None else build_model_registry(),
        splits.x_fit,
        splits.y_fit,
        TimeSeriesSplit(n_splits=CV_SPLITS),
        show_progress=show_progress,
    )
    models: dict[str, ProbabilityModel] = dict(calibrate_best_estimators(searches, splits))
    ensemble = weighted_booster_ensemble(models, splits)
    if ensemble is not None:
        models[ENSEMBLE_NAME] = ensemble
    shrinkage = fit_shrinkage(models, splits, base_rate)
    deployed = deploy_with_shrinkage(models, shrinkage, base_rate, splits)
    test_brier = {
        name: float(brier_score_loss(y_test, home_win_probability(model, x_test)))
        for name, model in deployed.items()
    }
    best_model_name = min(shrinkage, key=lambda name: shrinkage[name].selection_brier)
    return ModelSearchResult(
        best_model_name=best_model_name,
        best_estimator=deployed[best_model_name],
        search_scores={
            name: ModelSearchScore(
                best_params=dict(search.best_params_),
                best_cv_negative_brier=float(search.best_score_),
            )
            for name, search in searches.items()
        },
        models=dict(models),
        deployed_models=dict(deployed),
        shrinkage=shrinkage,
        test_brier=test_brier,
        base_rate=base_rate,
        training_seconds=time.time() - started_at,
    )


# ---------------------------------------------------------------------------
# Saved searches
# ---------------------------------------------------------------------------
class SavedSearch(NamedTuple):
    """A search with the hash of the data it ran on and the library versions it used."""

    result: ModelSearchResult
    input_hash: str
    environment: dict[str, str]
    saved_at: datetime


def search_path(features: Features, labels: Labels, directory: Path = SEARCHES_DIR) -> Path:
    """Where the search for exactly these features and labels is (or would be) saved."""
    return directory / f"search_{input_hash(features, labels)[:20]}.joblib"


def save_search(
    result: ModelSearchResult, features: Features, labels: Labels, directory: Path = SEARCHES_DIR
) -> Path:
    """Write a whole model search to ``directory``, replacing one for the same data."""
    path = search_path(features, labels, directory)
    directory.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        SavedSearch(result, input_hash(features, labels), environment(), datetime.now()), path
    )
    return path


def load_search(
    features: Features, labels: Labels, directory: Path = SEARCHES_DIR
) -> ModelSearchResult:
    """The model search saved for exactly these features and labels.

    Raises:
        ModelLoadError: If none was saved for this data, or it was built with other libraries.
    """
    path = search_path(features, labels, directory)
    if not path.exists():
        raise ModelLoadError(f"no saved search for this data ({path.name})")
    try:
        saved = joblib.load(path)
    except (
        AttributeError, EOFError, ImportError, IndexError, KeyError, TypeError, ValueError,
        pickle.UnpicklingError,
    ) as error:  # fmt: skip
        raise ModelLoadError(f"{path.name} cannot be read ({error})") from error
    if not isinstance(saved, SavedSearch) or saved.input_hash != input_hash(features, labels):
        raise ModelLoadError(f"{path.name} is not a search of this data")
    if saved.environment != environment():
        raise ModelLoadError(f"{path.name} was saved with other library versions")
    return saved.result


# ---------------------------------------------------------------------------
# Refitting the winner (for walk-forward and the betting backtest)
# ---------------------------------------------------------------------------
class TunedMember(NamedTuple):
    """One searched family with its tuned hyper-parameters and the calibration it kept."""

    estimator: Any
    """An unfitted scikit-learn-style estimator (the libraries ship no types)."""
    calibration_method: str


def tuned_members(result: ModelSearchResult) -> dict[str, TunedMember]:
    """The winner's families (the three boosters for the ensemble), unfitted, as tuned.

    Raises:
        ValueError: If a family's calibrated model is missing from the search.
    """
    name = result.best_model_name
    families = ENSEMBLE_MEMBERS if name == ENSEMBLE_NAME else (name,)
    registry = build_model_registry()
    members: dict[str, TunedMember] = {}
    for family in families:
        calibrated = result.models.get(family)
        if not isinstance(calibrated, CalibratedClassifierCV):
            raise ValueError(f"the search has no calibrated {family} model")
        estimator = clone(registry[family].estimator)
        estimator.set_params(**result.search_scores[family].best_params)
        members[family] = TunedMember(estimator, str(calibrated.method))
    return members


def winner_builder(result: ModelSearchResult) -> EstimatorBuilder:
    """Refit the search winner on new training rows, exactly as the search built it.

    The training rows are cut into the search's fit / calibration / selection slices; each
    tuned family is fit on the fit slice and calibrated (with the method the search kept) on the
    calibration slice; the ensemble's weights and any shrinkage are fit on the selection slice.
    Only the hyper-parameters and the calibration method are carried over, and they were chosen
    on 2011-2018, so a fold of a later season learns nothing from the season it predicts.
    """
    name = result.best_model_name
    members = tuned_members(result)
    shrinks = result.shrinkage[name].weight < SHRINKAGE_IDENTITY_THRESHOLD

    def build(x_fit: Features, y_fit: Labels, x_cal: Features, y_cal: Labels) -> ProbabilityModel:
        x_train = pd.concat([x_fit, x_cal]).reset_index(drop=True)
        y_train = pd.concat([y_fit, y_cal]).reset_index(drop=True)
        splits = split_for_selection(x_train, y_train)
        fitted: dict[str, ProbabilityModel] = {}
        for family, member in members.items():
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", category=ConvergenceWarning)
                estimator = clone(member.estimator).fit(splits.x_fit, splits.y_fit)
            fitted[family] = calibrate_prefit(
                estimator, member.calibration_method, splits.x_cal, splits.y_cal
            )
        model: ProbabilityModel
        if name == ENSEMBLE_NAME:
            ensemble = weighted_booster_ensemble(fitted, splits)
            if ensemble is None:
                raise ValueError("the ensemble needs at least two boosters")
            model = ensemble
        else:
            model = fitted[name]
        if not shrinks:
            return model
        base_rate = float(np.asarray(y_train).mean())
        weight = optimize_shrinkage(
            home_win_probability(model, splits.x_sel), splits.y_sel, base_rate
        )
        wrapped: ProbabilityModel = ShrinkageWrapper(model, weight, base_rate).fit(
            splits.x_sel, splits.y_sel
        )
        return wrapped

    return build


# ---------------------------------------------------------------------------
# Inputs and references
# ---------------------------------------------------------------------------
class SearchInputs(NamedTuple):
    """The adopted model's inputs for every played game from 2011-12, in game order."""

    features: Features
    labels: Labels
    seasons: pd.Series[int]


def load_search_inputs() -> SearchInputs:
    """The search base model's (``FAMILY_BASELINE``) checked feature columns, the label and the season of every game.

    Raises:
        ValueError: If the base model has no feature set.
    """
    adopted = win_model.candidate(win_model.FAMILY_BASELINE)
    if adopted.feature_set is None:
        raise ValueError(f"{win_model.FAMILY_BASELINE} has no feature set")
    with connect(read_only=True) as connection:
        frame = win_model.load_training_frame(connection)
        feature_set = build_feature_set(
            adopted.feature_set, sorted(load_allowed_feature_columns(connection))
        )
    return SearchInputs(
        features=frame[list(feature_set.columns)],
        labels=frame[win_model.LABEL].astype(int),
        seasons=frame["season"].astype(int),
    )


def reference_models(x_train: Features, y_train: Labels) -> dict[str, ProbabilityModel]:
    """The search base model fitted on the same training rows, and Elo alone, for comparison."""
    adopted = win_model.candidate(win_model.FAMILY_BASELINE)
    fitted = logistic_builder(adopted.inverse_regularization)(
        x_train, y_train, x_train.iloc[:0], y_train.iloc[:0]
    )
    return {f"Previous model ({win_model.FAMILY_BASELINE})": fitted, "Elo alone": EloProbability()}


def main(argv: list[str] | None = None) -> int:
    """Run the search on 2011-2018, score 2019-2025 and save it (the notebook loads it)."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--no-progress", action="store_true", help="hide the progress bar")
    arguments = parser.parse_args(argv)
    inputs = load_search_inputs()
    split = season_split(inputs.features, inputs.labels, inputs.seasons)
    result = run_all_models(
        split.x_train, split.x_test, split.y_train, split.y_test,
        show_progress=not arguments.no_progress,
    )  # fmt: skip
    path = save_search(result, inputs.features, inputs.labels)
    print(f"best on the selection slice: {result.best_model_name}")
    for name, brier in sorted(result.test_brier.items(), key=lambda item: item[1]):
        print(f"  {name:28s} test Brier {brier:.5f}")
    print(f"searched in {result.training_seconds:.0f}s; saved {path}")
    return 0


if __name__ == "__main__":
    # Run main from the importable module, not __main__, so the saved search pickles its
    # classes under src.modeling.model_search and the notebook can load it.
    from src.modeling import model_search

    sys.exit(model_search.main())
