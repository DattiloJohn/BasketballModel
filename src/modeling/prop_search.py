"""BaseballModel's strikeout model search, run on the player prop markets.

BaseballModel chooses its starting-pitcher strikeout model with a search
(``src/strikeouts/strikeout_models.py`` there, on its totals machinery). This module runs that
search, with the strikeout registry unchanged (families, search spaces and budgets), on each prop
market. The steps are the strikeout search's:

1. the training rows are cut in time order into fit / calibration / selection slices
   (60 / 20 / 20);
2. every family (Ridge, a Poisson GLM, XGBoost and LightGBM with a Poisson objective, CatBoost
   with squared error, Random Forest, histogram boosting with a Poisson loss and a small MLP) is
   searched on the fit slice by five-fold time-series cross-validation, scored by squared error
   (the full grid for the linear models, seeded random draws for the rest);
3. each family's best estimator is kept as it is or corrected by a straight line fitted on the
   calibration slice, whichever has the lower squared error on the selection slice;
4. the three boosters are blended with convex weights fitted on the calibration slice;
5. each model is shrunk toward the training mean when that lowers the selection slice's squared
   error, and a negative binomial dispersion is fitted around it on the held-out rows;
6. the winner is the model with the lowest squared error on the selection slice.

The rows are the walk-forward's training rows (every player-game with an earlier appearance) and
the inputs are the market's adopted model's (``prop_all`` or ``prop_all_pos``), with missing
values filled with the training medians. As in the moneyline's search
(:mod:`src.modeling.model_search`) the search trains on 2011-2018 and scores 2019-2025 as a
holdout that informs nothing.

The search's winner is then a walk-forward candidate (``prop_model.SEARCH_CANDIDATES``): each
season it is refit on the earlier seasons exactly as the search built it
(:class:`SearchedPredictor`), carrying over only the hyper-parameters, the corrections kept and
whether it shrank. It is judged like any candidate, by the paired CRPS against the adopted model
on both season sets; its hyper-parameters were tuned on 2011-2018, so only the confirmation
seasons are an honest test of them.

    python -m src.modeling.prop_search --market points
    python -m src.modeling.prop_search --market rebounds assists --no-progress
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
import warnings
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Final, NamedTuple, Protocol

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from lightgbm import LGBMRegressor
from numpy.typing import ArrayLike, NDArray
from pydantic import BaseModel, ConfigDict
from sklearn.base import clone
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.exceptions import ConvergenceWarning, FitFailedWarning
from sklearn.linear_model import PoissonRegressor, Ridge
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV, TimeSeriesSplit
from sklearn.model_selection import ParameterGrid as GridCandidates
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from tqdm import tqdm  # type: ignore[import-untyped]  # no stubs installed
from xgboost import XGBRegressor

from src.core.config import get_logger
from src.features.player_feature_sets import build_player_feature_set
from src.modeling import prop_distributions as dist
from src.modeling import prop_model
from src.modeling.model_runs import environment, input_hash
from src.modeling.model_search import (
    N_JOBS,
    SEARCHES_DIR,
    SHRINKAGE_IDENTITY_THRESHOLD,
    ModelLoadError,
    ModelSpec,
    SelectionSplits,
    optimize_ensemble_weights,
    optimize_shrinkage,
    split_for_selection,
)
from src.modeling.run_models import SEED, Features
from src.warehouse.warehouse import connect

logger = get_logger(__name__)

FloatArray = NDArray[np.float64]

SEARCH_SEASONS: Final[tuple[int, int]] = (2011, 2018)
"""The search trains on these seasons (the choice seasons and 2011, as the moneyline's search)."""
TEST_SEASONS: Final[tuple[int, int]] = (2019, 2025)
"""Scored as a holdout; never used to choose."""
CV_SPLITS: Final[int] = 5
SCORING: Final[str] = "neg_mean_squared_error"
"""What the hyper-parameter search maximises: minus the squared error of the mean."""
RECALIBRATION_METHODS: Final[tuple[str, ...]] = ("identity", "linear")
ENSEMBLE_NAME: Final[str] = "Ensemble (XGB+LGBM+Cat)"
ENSEMBLE_MEMBERS: Final[tuple[str, ...]] = ("XGBoost", "LightGBM", "CatBoost")
REFERENCE_NAME: Final[str] = "Adopted settings (LightGBM, fixed)"
"""The adopted model's fixed booster, fitted on the same slices, for comparison."""
SEARCH_PREFIX: Final[str] = "prop_search_"
THREAD_PARAMETERS: Final[tuple[str, ...]] = ("n_jobs", "thread_count")
"""A refit uses every allowed thread (the search ran one per fit, in parallel)."""


class MeanModel(Protocol):
    """Anything fitted that predicts an expected count per row (a regressor or a wrapper)."""

    def predict(self, features: Features) -> ArrayLike:
        """Expected count for each row."""
        ...


# ---------------------------------------------------------------------------
# Fitted models (the strikeout search's wrappers)
# ---------------------------------------------------------------------------
def _floor(means: ArrayLike) -> FloatArray:
    return np.maximum(np.asarray(means, dtype=np.float64), dist.MIN_MEAN)


class RecalibratedMean:
    """``intercept + slope * model.predict(x)``; the identity when slope 1 and intercept 0."""

    def __init__(self, model: MeanModel, intercept: float = 0.0, slope: float = 1.0) -> None:
        """Wrap a fitted regressor with a straight-line correction of its mean."""
        self.model = model
        self.intercept = intercept
        self.slope = slope

    def predict(self, features: Features) -> FloatArray:
        """Each row's expected count after the correction, floored."""
        raw = np.asarray(self.model.predict(features), dtype=np.float64)
        return _floor(self.intercept + self.slope * raw)


def recalibrate(model: MeanModel, x_cal: Features, y_cal: pd.Series[int]) -> RecalibratedMean:
    """Least-squares straight line from the model's means to the counts of the calibration rows."""
    raw = np.asarray(model.predict(x_cal), dtype=np.float64)
    if np.ptp(raw) == 0:
        return RecalibratedMean(model)
    slope, intercept = np.polyfit(raw, np.asarray(y_cal, dtype=np.float64), 1)
    return RecalibratedMean(model, float(intercept), float(slope))


class MeanEnsemble:
    """Weighted average of already-fitted members' means (weights convex, summing to 1)."""

    def __init__(self, members: Sequence[MeanModel], weights: FloatArray) -> None:
        """Store the fitted members and their weights."""
        self.members = list(members)
        self.weights = np.asarray(weights, dtype=np.float64)

    def predict(self, features: Features) -> FloatArray:
        """The members' means weighted by ``weights``, floored."""
        stacked = np.column_stack(
            [np.asarray(member.predict(features), dtype=np.float64) for member in self.members]
        )
        return _floor(stacked @ self.weights)


class ShrunkMean:
    """``weight * mean + (1 - weight) * training_mean``."""

    def __init__(self, model: MeanModel, weight: float, training_mean: float) -> None:
        """Wrap a fitted model with its blend weight toward the training mean."""
        self.model = model
        self.weight = weight
        self.training_mean = training_mean

    def predict(self, features: Features) -> FloatArray:
        """Each row's expected count pulled toward ``training_mean`` by ``weight``, floored."""
        raw = np.asarray(self.model.predict(features), dtype=np.float64)
        return _floor(self.weight * raw + (1 - self.weight) * self.training_mean)


def squared_error(counts: ArrayLike, means: ArrayLike) -> float:
    """Mean squared error of ``means`` as predictions of ``counts``."""
    difference = np.asarray(means, dtype=np.float64) - np.asarray(counts, dtype=np.float64)
    return float(np.mean(difference**2))


# ---------------------------------------------------------------------------
# The strikeout registry (BaseballModel's families, spaces and budgets, unchanged)
# ---------------------------------------------------------------------------
def _linear_specs() -> dict[str, ModelSpec]:
    return {
        "Ridge": ModelSpec(
            estimator=Pipeline([("scaler", StandardScaler()), ("ridge", Ridge())]),
            parameter_space={"ridge__alpha": [1.0, 10.0, 100.0, 300.0, 1000.0, 3000.0, 10000.0]},
            search_iterations=None,
        ),
        "Poisson GLM": ModelSpec(
            estimator=Pipeline(
                [("scaler", StandardScaler()), ("glm", PoissonRegressor(max_iter=3000))]
            ),
            parameter_space={"glm__alpha": [0.0001, 0.0003, 0.001, 0.003, 0.01, 0.03, 0.1]},
            search_iterations=None,
        ),
    }


def _booster_specs() -> dict[str, ModelSpec]:
    return {
        "XGBoost": ModelSpec(
            estimator=XGBRegressor(
                objective="count:poisson", random_state=SEED, n_jobs=1, verbosity=0,
                max_delta_step=0.7,
            ),
            parameter_space={
                "n_estimators": [200, 400, 800, 1200, 2000],
                "max_depth": [1, 2, 3, 4],
                "learning_rate": [0.005, 0.01, 0.02, 0.03, 0.05],
                "subsample": [0.5, 0.6, 0.7, 0.8, 0.9],
                "colsample_bytree": [0.3, 0.4, 0.5, 0.6, 0.8],
                "min_child_weight": [100, 250, 500, 1000, 2000, 4000],
                "reg_lambda": [10, 25, 50, 100, 250, 500],
                "reg_alpha": [0, 0.1, 1, 5, 10],
                "gamma": [0, 0.1, 0.5, 1, 2],
            },
            search_iterations=40,
        ),
        "LightGBM": ModelSpec(
            estimator=LGBMRegressor(
                objective="poisson", random_state=SEED, verbose=-1, n_jobs=1, subsample_freq=1
            ),
            parameter_space={
                "n_estimators": [200, 400, 800, 1200, 2000],
                "num_leaves": [2, 3, 5, 7, 10, 15, 31],
                "max_depth": [-1, 2, 3, 4, 5],
                "learning_rate": [0.005, 0.01, 0.02, 0.03, 0.05],
                "subsample": [0.5, 0.6, 0.7, 0.8, 0.9],
                "colsample_bytree": [0.3, 0.4, 0.5, 0.6, 0.8],
                "min_child_samples": [40, 100, 200, 400, 800],
                "reg_lambda": [1, 10, 25, 50, 100, 250],
                "reg_alpha": [0, 0.1, 1, 5, 10],
                "min_split_gain": [0, 0.1, 0.5, 1],
            },
            search_iterations=40,
        ),
        # squared error, not Poisson: CatBoost's Poisson loss starts every row at a mean of 1
        "CatBoost": ModelSpec(
            estimator=CatBoostRegressor(
                loss_function="RMSE", verbose=False, random_seed=SEED, thread_count=1,
                bootstrap_type="Bernoulli", allow_writing_files=False,
            ),
            parameter_space={
                "iterations": [200, 400, 800, 1200],
                "depth": [1, 2, 3, 4, 5],
                "learning_rate": [0.01, 0.02, 0.03, 0.05, 0.1],
                "l2_leaf_reg": [1, 3, 10, 30, 100],
                "random_strength": [0.1, 1, 5, 10],
                "rsm": [0.3, 0.5, 0.8],
                "subsample": [0.5, 0.7, 0.9],
            },
            search_iterations=25,
        ),
    }  # fmt: skip


def _tree_specs() -> dict[str, ModelSpec]:
    return {
        "Random Forest": ModelSpec(
            estimator=RandomForestRegressor(random_state=SEED, n_jobs=1),
            parameter_space={
                "n_estimators": [300, 500, 800],
                "max_depth": [4, 6, 8, 10, 15],
                "min_samples_leaf": [25, 50, 100, 200, 400],
                "max_features": ["sqrt", 0.1, 0.2, 0.3, 0.5],
                "max_samples": [0.5, 0.7, 0.9],
            },
            search_iterations=20,
        ),
        "HistGradientBoosting": ModelSpec(
            estimator=HistGradientBoostingRegressor(
                loss="poisson", random_state=SEED, early_stopping=False
            ),
            parameter_space={
                "learning_rate": [0.01, 0.02, 0.03, 0.05, 0.1],
                "max_iter": [200, 400, 800, 1200],
                "max_leaf_nodes": [3, 5, 7, 15, 31],
                "max_depth": [1, 2, 3, 4, None],
                "l2_regularization": [0, 1, 10, 50, 150],
                "min_samples_leaf": [25, 50, 100, 200, 400],
                "max_features": [0.3, 0.5, 0.7, 1.0],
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
                        MLPRegressor(
                            solver="adam", random_state=SEED, early_stopping=True,
                            n_iter_no_change=10, tol=1e-6, max_iter=2000,
                        ),
                    ),
                ]
            ),
            parameter_space={
                "mlp__hidden_layer_sizes": [(4,), (8,), (16,), (32,), (8, 4), (16, 8), (32, 16)],
                "mlp__alpha": [0.01, 0.1, 1, 3, 10, 30],
                "mlp__learning_rate_init": [0.0003, 0.001, 0.003],
                "mlp__activation": ["relu", "tanh"],
                "mlp__batch_size": [128, 256, 512],
            },
            search_iterations=20,
        ),
    }  # fmt: skip


def build_prop_registry() -> dict[str, ModelSpec]:
    """BaseballModel's strikeout registry, in its search order."""
    return {**_linear_specs(), **_booster_specs(), **_tree_specs(), **_neural_specs()}


# ---------------------------------------------------------------------------
# The saved result
# ---------------------------------------------------------------------------
class FamilySearch(BaseModel):
    """A family's best hyper-parameters, their cross-validated error and the correction kept."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    best_params: dict[str, Any]
    best_cv_mse: float
    recalibration: str
    """``identity`` or ``linear`` (chosen on the selection slice)."""
    fits: int


class DeployedScore(BaseModel):
    """One deployed model: how it was built, its selection error and its holdout scores."""

    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")

    recalibration: str
    shrinkage_weight: float
    selection_mse: float
    alpha: float
    """The negative binomial dispersion fitted on the held-out rows (one for every row)."""
    test_mse: float
    """Holdout squared error on every row (honest; never used to choose)."""
    test_scope_mse: float
    test_scope_crps: float
    """Holdout squared error and CRPS on the scoring population (15+ expected minutes)."""


class PropSearchResult(BaseModel):
    """Everything one market's search produces, without the fitted models (they are refit)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    market: str
    feature_set: str
    columns: list[str]
    best_model_name: str
    families: dict[str, FamilySearch]
    models: dict[str, DeployedScore]
    """Every family, the booster blend and the fixed reference, deployed."""
    training_mean: float
    training_rows: int
    test_rows: int
    test_scope_rows: int
    input_hash: str
    environment: dict[str, str]
    saved_at: str
    training_seconds: float

    def fingerprint(self) -> str:
        """A hash of what a refit of the winner depends on (walk-forward caches key on it)."""
        winner = self.models[self.best_model_name]
        shrinks = winner.shrinkage_weight < SHRINKAGE_IDENTITY_THRESHOLD
        families = {name: self.families[name].model_dump() for name in winner_families(self)}
        text = json.dumps(
            [self.best_model_name, families, shrinks, self.columns], sort_keys=True, default=str
        )
        return hashlib.sha1(text.encode()).hexdigest()[:12]


def winner_families(result: PropSearchResult) -> tuple[str, ...]:
    """The searched families the winner is built from (the three boosters for the blend)."""
    if result.best_model_name == ENSEMBLE_NAME:
        return tuple(name for name in ENSEMBLE_MEMBERS if name in result.families)
    return (result.best_model_name,)


def search_path(market: str, feature_set: str, directory: Path = SEARCHES_DIR) -> Path:
    """Where one market's search is saved."""
    return directory / f"{SEARCH_PREFIX}{market}_{feature_set}.json"


def save_prop_search(result: PropSearchResult, directory: Path = SEARCHES_DIR) -> Path:
    """Write a market's search, replacing an earlier one for the same market and inputs."""
    path = search_path(result.market, result.feature_set, directory)
    directory.mkdir(parents=True, exist_ok=True)
    path.write_text(result.model_dump_json(indent=2))
    return path


def load_prop_search(
    market: str, feature_set: str, columns: Sequence[str], directory: Path = SEARCHES_DIR
) -> PropSearchResult:
    """The search saved for ``market`` on ``feature_set``.

    Raises:
        ModelLoadError: If none was saved, or it searched other inputs than ``columns``.
    """
    path = search_path(market, feature_set, directory)
    if not path.exists():
        raise ModelLoadError(
            f"no saved prop search for {market} on {feature_set} ({path.name}); run "
            f"python -m src.modeling.prop_search --market {market}"
        )
    result = PropSearchResult.model_validate_json(path.read_text())
    if result.columns != list(columns):
        raise ModelLoadError(f"{path.name} searched other inputs; run the search again")
    return result


# ---------------------------------------------------------------------------
# The search
# ---------------------------------------------------------------------------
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


def search_families(
    registry: Mapping[str, ModelSpec],
    splits: SelectionSplits,
    show_progress: bool = False,
) -> dict[str, GridSearchCV | RandomizedSearchCV]:
    """Fit every family's hyper-parameter search on the fit slice."""
    cv = TimeSeriesSplit(n_splits=CV_SPLITS)
    searches: dict[str, GridSearchCV | RandomizedSearchCV] = {}
    progress = tqdm(registry.items(), total=len(registry), unit="model", disable=not show_progress)
    for name, spec in progress:
        progress.set_postfix_str(f"searching {name} ({search_fit_count(spec, cv)} fits)")
        started = time.time()
        search = make_search(spec, cv)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=ConvergenceWarning)
            warnings.simplefilter("ignore", category=FitFailedWarning)
            warnings.filterwarnings(
                "ignore", message="One or more of the test scores are non-finite"
            )
            search.fit(splits.x_fit, splits.y_fit)
        logger.info("  %s: cv mse %.4f in %.0fs", name, -search.best_score_, time.time() - started)
        searches[name] = search
    return searches


def recalibrated(
    searches: Mapping[str, GridSearchCV | RandomizedSearchCV], splits: SelectionSplits
) -> tuple[dict[str, RecalibratedMean], dict[str, str]]:
    """Keep each best estimator's better correction (identity or linear) on the selection slice."""
    models: dict[str, RecalibratedMean] = {}
    methods: dict[str, str] = {}
    for name, search in searches.items():
        options = {
            "identity": RecalibratedMean(search.best_estimator_),
            "linear": recalibrate(search.best_estimator_, splits.x_cal, splits.y_cal),
        }
        errors = {
            method: squared_error(splits.y_sel, model.predict(splits.x_sel))
            for method, model in options.items()
        }
        chosen = min(RECALIBRATION_METHODS, key=lambda method: errors[method])
        models[name], methods[name] = options[chosen], chosen
    return models, methods


def booster_blend(
    models: Mapping[str, MeanModel], x_cal: Features, y_cal: pd.Series[int]
) -> MeanEnsemble | None:
    """Squared-error-weighted blend of the boosters, weights fitted on the calibration slice."""
    members = [models[name] for name in ENSEMBLE_MEMBERS if name in models]
    if len(members) < 2:
        return None
    weights = optimize_ensemble_weights(
        [np.asarray(member.predict(x_cal), dtype=np.float64) for member in members], y_cal
    )
    return MeanEnsemble(members, weights)


class Deployed(NamedTuple):
    """A model in its deployed form and how it got there."""

    model: MeanModel
    weight: float
    alpha: float


def deploy(model: MeanModel, training_mean: float, splits: SelectionSplits) -> Deployed:
    """Shrink toward the training mean when it helps the selection slice; fit the dispersion."""
    weight = optimize_shrinkage(
        np.asarray(model.predict(splits.x_sel), dtype=np.float64), splits.y_sel, training_mean
    )
    deployed: MeanModel = (
        ShrunkMean(model, weight, training_mean) if weight < SHRINKAGE_IDENTITY_THRESHOLD else model
    )
    held_out_x = pd.concat([splits.x_cal, splits.x_sel])
    held_out_y = np.concatenate([np.asarray(splits.y_cal), np.asarray(splits.y_sel)])
    alpha = dist.fit_dispersion(held_out_y, _floor(deployed.predict(held_out_x)))
    return Deployed(deployed, weight, alpha)


class Holdout(NamedTuple):
    """The test rows, their counts and which are in the scoring population."""

    x: Features
    y: pd.Series[int]
    scope: NDArray[np.bool_]


def score_deployed(
    deployed: Deployed,
    recalibration: str,
    splits: SelectionSplits,
    holdout: Holdout,
    cap: int,
) -> DeployedScore:
    """Selection error and holdout scores of one deployed model."""
    means = _floor(deployed.model.predict(holdout.x))
    actual = np.asarray(holdout.y, dtype=np.float64)
    scoped = holdout.scope
    crps = dist.rps(actual[scoped], means[scoped], np.full(int(scoped.sum()), deployed.alpha), cap)
    return DeployedScore(
        recalibration=recalibration,
        shrinkage_weight=float(deployed.weight),
        selection_mse=squared_error(splits.y_sel, deployed.model.predict(splits.x_sel)),
        alpha=float(deployed.alpha),
        test_mse=squared_error(actual, means),
        test_scope_mse=squared_error(actual[scoped], means[scoped]),
        test_scope_crps=float(np.mean(crps)),
    )


class ReferenceBooster:
    """The adopted model's fixed LightGBM settings, fitted on the fit slice."""

    def __init__(self, x_fit: Features, y_fit: pd.Series[int]) -> None:
        """Fit the fixed booster."""
        frame = x_fit.assign(__y__=np.asarray(y_fit))
        self.booster = prop_model.BoosterPredictor("__y__", list(x_fit.columns), frame, "poisson")

    def predict(self, features: Features) -> FloatArray:
        """The booster's mean."""
        return self.booster(features)


def run_prop_search(
    train: tuple[Features, pd.Series[int]],
    holdout: Holdout,
    cap: int,
    registry: Mapping[str, ModelSpec] | None = None,
    show_progress: bool = True,
) -> tuple[str, dict[str, FamilySearch], dict[str, DeployedScore], float]:
    """Search, correct, blend and shrink every model; pick the best on the selection slice.

    Returns:
        The winner's name, each family's search, each deployed model's scores (with the fixed
        reference) and the training mean.
    """
    x_train, y_train = train
    training_mean = float(np.asarray(y_train, dtype=np.float64).mean())
    splits = split_for_selection(x_train, y_train)
    chosen_registry = registry if registry is not None else build_prop_registry()
    searches = search_families(chosen_registry, splits, show_progress)
    corrected, methods = recalibrated(searches, splits)
    models: dict[str, MeanModel] = dict(corrected)
    blend = booster_blend(corrected, splits.x_cal, splits.y_cal)
    if blend is not None:
        models[ENSEMBLE_NAME], methods[ENSEMBLE_NAME] = blend, "weighted blend"
    scores = {
        name: score_deployed(
            deploy(model, training_mean, splits), methods[name], splits, holdout, cap
        )
        for name, model in models.items()
    }
    best = min(scores, key=lambda name: scores[name].selection_mse)
    reference = ReferenceBooster(splits.x_fit, splits.y_fit)
    scores[REFERENCE_NAME] = score_deployed(
        Deployed(reference, 1.0, deploy(reference, training_mean, splits).alpha),
        "identity",
        splits,
        holdout,
        cap,
    )
    cv = TimeSeriesSplit(n_splits=CV_SPLITS)
    families = {
        name: FamilySearch(
            best_params=dict(search.best_params_),
            best_cv_mse=float(-search.best_score_),
            recalibration=methods[name],
            fits=search_fit_count(chosen_registry[name], cv),
        )
        for name, search in searches.items()
    }
    return best, families, scores, training_mean


# ---------------------------------------------------------------------------
# Inputs
# ---------------------------------------------------------------------------
def adopted_feature_set(market: prop_model.PropMarket) -> str:
    """The feature set of the market's adopted model (the search's inputs)."""
    adopted = prop_model.candidate(prop_model.ADOPTED_BEFORE_ENGINEERED[market.name])
    name = adopted.feature_set_name(market)
    if name is None:
        raise ValueError(f"{adopted.name} has no feature set")
    return name


class SearchInputs(NamedTuple):
    """One market's training and holdout rows, filled with the training medians."""

    x_train: Features
    y_train: pd.Series[int]
    holdout: Holdout


def search_inputs(
    frame: pd.DataFrame, market: prop_model.PropMarket, columns: Sequence[str]
) -> SearchInputs:
    """The walk-forward's training rows (an earlier appearance) cut into search and holdout seasons.

    Raises:
        ValueError: If either side has no rows.
    """
    played = frame["n_prior"] >= 1
    train = frame[played & frame["season"].between(*SEARCH_SEASONS)]
    test = frame[played & frame["season"].between(*TEST_SEASONS)]
    if train.empty or test.empty:
        raise ValueError(f"no rows for seasons {SEARCH_SEASONS} or {TEST_SEASONS}")
    medians = train[list(columns)].median(numeric_only=True).fillna(0.0)
    return SearchInputs(
        x_train=train[list(columns)].astype(float).fillna(medians).reset_index(drop=True),
        y_train=train[market.stat].astype(int).reset_index(drop=True),
        holdout=Holdout(
            x=test[list(columns)].astype(float).fillna(medians).reset_index(drop=True),
            y=test[market.stat].astype(int).reset_index(drop=True),
            scope=prop_model.in_scope(test).to_numpy(),
        ),
    )


def search_market(
    frame: pd.DataFrame,
    market: prop_model.PropMarket,
    allowed: Sequence[str],
    registry: Mapping[str, ModelSpec] | None = None,
    show_progress: bool = True,
) -> PropSearchResult:
    """Run the search for one market on its adopted model's inputs."""
    started = time.time()
    feature_set = adopted_feature_set(market)
    columns = list(build_player_feature_set(feature_set, list(allowed)).columns)
    inputs = search_inputs(frame, market, columns)
    best, families, scores, training_mean = run_prop_search(
        (inputs.x_train, inputs.y_train), inputs.holdout, market.cap, registry, show_progress
    )
    return PropSearchResult(
        market=market.name,
        feature_set=feature_set,
        columns=columns,
        best_model_name=best,
        families=families,
        models=scores,
        training_mean=training_mean,
        training_rows=len(inputs.x_train),
        test_rows=len(inputs.holdout.x),
        test_scope_rows=int(inputs.holdout.scope.sum()),
        input_hash=input_hash(inputs.x_train, inputs.y_train),
        environment=environment(),
        saved_at=datetime.now(UTC).isoformat(timespec="seconds"),
        training_seconds=time.time() - started,
    )


# ---------------------------------------------------------------------------
# Refitting the winner (the walk-forward candidate)
# ---------------------------------------------------------------------------
def tuned_estimator(family: str, params: Mapping[str, Any]) -> Any:
    """A family's registry estimator, unfitted, with the searched hyper-parameters."""
    estimator = clone(build_prop_registry()[family].estimator)
    estimator.set_params(**_restored(params))
    available = estimator.get_params()
    threads = {name: N_JOBS for name in THREAD_PARAMETERS if name in available}
    if threads:
        estimator.set_params(**threads)
    return estimator


def _restored(params: Mapping[str, Any]) -> dict[str, Any]:
    """Hyper-parameters as the registry wrote them (JSON turns tuples into lists)."""
    return {
        name: tuple(value) if isinstance(value, list) else value for name, value in params.items()
    }


def _importance(model: Any, columns: Sequence[str]) -> FloatArray:
    """Each input's share of a fitted estimator's importance (zeros if it has none)."""
    final = model[-1] if isinstance(model, Pipeline) else model
    values = getattr(final, "feature_importances_", None)
    if values is None:
        values = np.abs(np.ravel(getattr(final, "coef_", np.zeros(len(columns)))))
    raw = np.asarray(values, dtype=np.float64)
    return raw / max(float(raw.sum()), 1e-12)


class SearchedPredictor:
    """The search's winner, refit on new training rows exactly as the search built it.

    The rows are filled with their own medians and cut into fit / calibration / selection slices;
    each tuned family is fit on the fit slice and corrected (with the method the search kept) on
    the calibration slice; the blend's weights are fit on the calibration slice and any shrinkage
    on the selection slice.
    """

    def __init__(
        self, stat: str, columns: Sequence[str], fit: pd.DataFrame, result: PropSearchResult
    ) -> None:
        """Refit the winner of ``result`` on ``fit``'s ``stat``."""
        self.columns = list(columns)
        matrix = fit[self.columns].astype(float)
        self.medians = matrix.median().fillna(0.0)
        x_train = matrix.fillna(self.medians).reset_index(drop=True)
        y_train = fit[stat].astype(int).reset_index(drop=True)
        splits = split_for_selection(x_train, y_train)
        self.fitted: dict[str, Any] = {}
        corrected: dict[str, MeanModel] = {}
        for family in winner_families(result):
            search = result.families[family]
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", category=ConvergenceWarning)
                estimator = tuned_estimator(family, search.best_params).fit(
                    splits.x_fit, splits.y_fit
                )
            self.fitted[family] = estimator
            corrected[family] = (
                recalibrate(estimator, splits.x_cal, splits.y_cal)
                if search.recalibration == "linear"
                else RecalibratedMean(estimator)
            )
        self.model = self._combined(result, corrected, splits)
        self.model = self._shrunk(result, y_train, splits)

    def _combined(
        self,
        result: PropSearchResult,
        corrected: Mapping[str, MeanModel],
        splits: SelectionSplits,
    ) -> MeanModel:
        if result.best_model_name != ENSEMBLE_NAME:
            return corrected[result.best_model_name]
        blend = booster_blend(corrected, splits.x_cal, splits.y_cal)
        if blend is None:
            raise ValueError("the blend needs at least two boosters")
        return blend

    def _shrunk(
        self, result: PropSearchResult, y_train: pd.Series[int], splits: SelectionSplits
    ) -> MeanModel:
        if result.models[result.best_model_name].shrinkage_weight >= SHRINKAGE_IDENTITY_THRESHOLD:
            return self.model
        training_mean = float(np.asarray(y_train, dtype=np.float64).mean())
        return deploy(self.model, training_mean, splits).model

    def __call__(self, rows: pd.DataFrame) -> FloatArray:
        """The predicted mean of each row."""
        matrix = rows[self.columns].astype(float).fillna(self.medians)
        return _floor(self.model.predict(matrix))

    def importance(self) -> pd.Series[float]:
        """Each input's share of the members' importance, averaged."""
        shares = [_importance(model, self.columns) for model in self.fitted.values()]
        return pd.Series(np.mean(shares, axis=0), index=self.columns)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def summary_table(result: PropSearchResult) -> pd.DataFrame:
    """One row per deployed model: selection error, holdout scores and how it was built."""
    rows = [
        {
            "model": name,
            "selection_mse": score.selection_mse,
            "test_mse": score.test_mse,
            "test_scope_mse": score.test_scope_mse,
            "test_scope_crps": score.test_scope_crps,
            "recalibration": score.recalibration,
            "shrinkage_weight": score.shrinkage_weight,
            "alpha": score.alpha,
            "winner": name == result.best_model_name,
        }
        for name, score in result.models.items()
    ]
    return pd.DataFrame(rows).set_index("model").sort_values("selection_mse")


def family_table(result: PropSearchResult) -> pd.DataFrame:
    """One row per searched family: its cross-validated error, fits and best hyper-parameters."""
    rows = [
        {
            "family": name,
            "cv_mse": family.best_cv_mse,
            "fits": family.fits,
            "recalibration": family.recalibration,
            "best_params": ", ".join(f"{k}={v}" for k, v in sorted(family.best_params.items())),
        }
        for name, family in result.families.items()
    ]
    return pd.DataFrame(rows).set_index("family").sort_values("cv_mse")


def main(argv: list[str] | None = None) -> int:
    """Run the search for each market on 2011-2018, score 2019-2025 and save it."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--market", nargs="+", choices=list(prop_model.MARKETS), required=True)
    parser.add_argument("--no-progress", action="store_true", help="hide the progress bar")
    arguments = parser.parse_args(argv)
    with connect(read_only=True) as connection:
        frame = prop_model.load_prop_frame(connection)
        allowed = prop_model.load_allowed(connection)
    for name in arguments.market:
        result = search_market(
            frame, prop_model.MARKETS[name], allowed, show_progress=not arguments.no_progress
        )
        path = save_prop_search(result)
        print(f"{name}: best on the selection slice: {result.best_model_name}", flush=True)
        print(summary_table(result).round(4).to_string(), flush=True)
        print(f"searched in {result.training_seconds:.0f}s; saved {path}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
