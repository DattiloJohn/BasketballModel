"""The shared search for a player's count, run on the player prop markets.

BaseballModel chooses its starting-pitcher strikeout model with the same models, settings and
search, which live in the ``sports_core`` package (:func:`sports_core.model_lists.count_models`,
:func:`sports_core.model_search.search_means`). The steps:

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
from typing import Any, Final, NamedTuple

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike, NDArray
from pydantic import BaseModel, ConfigDict, ValidationError
from sklearn.base import clone
from sklearn.exceptions import ConvergenceWarning
from sklearn.pipeline import Pipeline
from sports_core import model_search
from sports_core.model_lists import ModelSpec, count_models
from sports_core.model_search import (
    ENSEMBLE_MEMBERS,
    ENSEMBLE_NAME,
    SHRINKAGE_IDENTITY_THRESHOLD,
    MeanModel,
    MeanTypes,
    SelectionSplits,
    ShrunkFit,
    recalibrate,
    search_fit_count,
    search_means,
    shrink_mean,
    split_for_selection,
    squared_error,
    weighted_booster_mean,
)

from src.core.config import get_logger
from src.features.player_feature_sets import build_player_feature_set
from src.modeling import prop_distributions as dist
from src.modeling import prop_model
from src.modeling.model_runs import environment, input_hash
from src.modeling.model_search import N_JOBS, SEARCH_SETTINGS, SEARCHES_DIR, ModelLoadError
from src.modeling.run_models import SEED, Features
from src.warehouse.warehouse import connect

logger = get_logger(__name__)

FloatArray = NDArray[np.float64]

SEARCH_SEASONS: Final[tuple[int, int]] = (2011, 2018)
"""The search trains on these seasons (the choice seasons and 2011, as the moneyline's search)."""
TEST_SEASONS: Final[tuple[int, int]] = (2019, 2025)
"""Scored as a holdout; never used to choose."""
REFERENCE_NAME: Final[str] = "Adopted settings (LightGBM, fixed)"
"""The adopted model's fixed booster, fitted on the same slices, for comparison."""
SEARCH_PREFIX: Final[str] = "prop_search_"
THREAD_PARAMETERS: Final[tuple[str, ...]] = ("n_jobs", "thread_count")
"""A refit uses every allowed thread (the search ran one per fit, in parallel)."""


# ---------------------------------------------------------------------------
# Fitted models (the shared wrappers, with this project's lowest count)
# ---------------------------------------------------------------------------
def _floor(means: ArrayLike) -> FloatArray:
    return np.maximum(np.asarray(means, dtype=np.float64), dist.MIN_MEAN)


class RecalibratedMean(model_search.RecalibratedMean):
    """The shared straight-line correction, floored at ``dist.MIN_MEAN``."""

    minimum = dist.MIN_MEAN


class MeanEnsemble(model_search.MeanEnsemble):
    """The shared weighted blend, floored at ``dist.MIN_MEAN``."""

    minimum = dist.MIN_MEAN


class ShrunkMean(model_search.ShrunkMean):
    """The shared pull toward the average, floored at ``dist.MIN_MEAN``."""

    minimum = dist.MIN_MEAN


MEAN_TYPES: Final[MeanTypes] = MeanTypes(RecalibratedMean, MeanEnsemble, ShrunkMean)


def build_prop_registry() -> dict[str, ModelSpec]:
    """The families searched, in order (:func:`sports_core.model_lists.count_models`)."""
    return count_models(SEED)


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
        ModelLoadError: If none was saved, its file is damaged, or it searched other inputs than
            ``columns``.
    """
    path = search_path(market, feature_set, directory)
    if not path.exists():
        raise ModelLoadError(
            f"no saved prop search for {market} on {feature_set} ({path.name}); run "
            f"python -m src.modeling.prop_search --market {market}"
        )
    content = path.read_bytes()
    try:
        result = PropSearchResult.model_validate_json(content)
    except ValidationError as error:
        raise ModelLoadError(f"{path.name} is damaged; run the search again") from error
    if result.columns != list(columns):
        raise ModelLoadError(f"{path.name} searched other inputs; run the search again")
    return result


# ---------------------------------------------------------------------------
# The search
# ---------------------------------------------------------------------------


class Deployed(NamedTuple):
    """A model in its deployed form and how it got there."""

    model: MeanModel
    weight: float
    alpha: float


def with_dispersion(shrunk: ShrunkFit, splits: SelectionSplits) -> Deployed:
    """Fit the dispersion around a model on the rows no family learned from."""
    held_out_x = pd.concat([splits.x_cal, splits.x_sel])
    held_out_y = np.concatenate([np.asarray(splits.y_cal), np.asarray(splits.y_sel)])
    alpha = dist.fit_dispersion(held_out_y, _floor(shrunk.model.predict(held_out_x)))
    return Deployed(shrunk.model, shrunk.weight, alpha)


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
    chosen_registry = registry if registry is not None else build_prop_registry()
    found = search_means(
        x_train, y_train, chosen_registry, SEARCH_SETTINGS, MEAN_TYPES, show_progress
    )
    splits, training_mean = found.splits, found.training_mean
    scores = {
        name: score_deployed(
            with_dispersion(shrunk, splits), found.recalibration[name], splits, holdout, cap
        )
        for name, shrunk in found.shrunk.items()
    }
    best = min(scores, key=lambda name: scores[name].selection_mse)
    reference = ReferenceBooster(splits.x_fit, splits.y_fit)
    reference_alpha = with_dispersion(
        shrink_mean(reference, training_mean, splits, ShrunkMean), splits
    ).alpha
    scores[REFERENCE_NAME] = score_deployed(
        Deployed(reference, 1.0, reference_alpha), "identity", splits, holdout, cap
    )
    families = {
        name: FamilySearch(
            best_params=dict(search.best_params_),
            best_cv_mse=float(-search.best_score_),
            recalibration=found.recalibration[name],
            fits=search_fit_count(chosen_registry[name]),
        )
        for name, search in found.searches.items()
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
                recalibrate(estimator, splits.x_cal, splits.y_cal, RecalibratedMean)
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
        blend = weighted_booster_mean(corrected, splits.x_cal, splits.y_cal, MeanEnsemble)
        if blend is None:
            raise ValueError("the blend needs at least two boosters")
        return blend

    def _shrunk(
        self, result: PropSearchResult, y_train: pd.Series[int], splits: SelectionSplits
    ) -> MeanModel:
        if result.models[result.best_model_name].shrinkage_weight >= SHRINKAGE_IDENTITY_THRESHOLD:
            return self.model
        training_mean = float(np.asarray(y_train, dtype=np.float64).mean())
        return shrink_mean(self.model, training_mean, splits, ShrunkMean).model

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
