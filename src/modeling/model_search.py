"""The shared model search, run on the NBA home-win model's inputs.

:func:`run_all_models` searches a registry of classifiers for the best Brier score under
time-series cross-validation, calibrates each on a held-out slice (Platt/sigmoid and isotonic,
keeping whichever calibrates better on a clean selection slice), builds a Brier-weighted
soft-voting ensemble of the boosters, fits base-rate shrinkage, picks the winner on the selection
slice and returns everything, with each model's test Brier as an honest holdout score, in a
:class:`ModelSearchResult`. The models, their settings and the search itself are shared with
BaseballModel and live in the ``sports_core`` package (:mod:`sports_core.model_lists`,
:mod:`sports_core.model_search`), so the two projects run the same ten families plus the
XGBoost + LightGBM + CatBoost ensemble.

This is a comparison, not the model choice: the adopted model is chosen by walk-forward
(:mod:`src.modeling.win_model`). :func:`season_split` trains on 2011-2018 and tests on
2019-2025, so the confirmation seasons inform nothing here either. Every split inside the
training rows is positional, so the rows must be in game order.

Plots and tables live in :mod:`src.modeling.reporting`.
"""

from __future__ import annotations

import argparse
import pickle
import struct
import sys
import warnings
from collections.abc import Mapping
from datetime import datetime
from pathlib import Path
from typing import Any, Final, NamedTuple

import joblib
import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.exceptions import ConvergenceWarning
from sports_core.model_lists import ModelSpec, classifier_models
from sports_core.model_search import (
    ENSEMBLE_MEMBERS,
    ENSEMBLE_NAME,
    SHRINKAGE_IDENTITY_THRESHOLD,
    SearchSettings,
    calibrate_prefit,
    optimize_shrinkage,
    run_classifier_search,
    split_for_selection,
    weighted_booster_ensemble,
)
from sports_core.model_search import ModelSearchResult as ModelSearchResult
from sports_core.model_search import ModelSearchScore as ModelSearchScore
from sports_core.model_search import ProbabilityEnsemble as ProbabilityEnsemble
from sports_core.model_search import ShrinkageFit as ShrinkageFit
from sports_core.model_search import ShrinkageWrapper as ShrinkageWrapper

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

N_JOBS: Final[int] = get_settings().runtime.n_jobs
SEARCH_SETTINGS: Final[SearchSettings] = SearchSettings(seed=SEED, n_jobs=N_JOBS)
"""What the shared search (:mod:`sports_core.model_search`) takes from this project."""
DECISION_THRESHOLD: Final[float] = 0.5
"""A home win is called at or above this probability (the project's accuracy convention)."""
TRAIN_SEASONS: Final[tuple[int, int]] = (2011, 2018)
"""Training seasons, inclusive: 2010-11 is Elo's burn-in and 2019 on confirms."""
TEST_SEASONS: Final[tuple[int, int]] = (2019, 2025)
SEARCHES_DIR: Final[Path] = PROJECT_ROOT / "data" / "models" / "searches"
"""Saved model searches, one file per training matrix: ``search_<input hash>.joblib``."""


class ModelLoadError(RuntimeError):
    """No saved search for this data, or it was built with other library versions."""


class EloProbability:
    """Elo alone as a model: the home-win probability is the logistic of ``elo_logit``."""

    def predict_proba(self, features: Features) -> Probabilities:
        """``(away, home)`` probabilities from the ``elo_logit`` column."""
        home = np.asarray(expit(features["elo_logit"].to_numpy(dtype=float)), dtype=np.float64)
        probabilities: Probabilities = np.column_stack([1 - home, home])
        return probabilities


def build_model_registry() -> dict[str, ModelSpec]:
    """The families :func:`run_all_models` searches (:func:`sports_core.model_lists.classifier_models`)."""
    return classifier_models(SEED)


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


def run_all_models(
    x_train: Features,
    x_test: Features,
    y_train: Labels,
    y_test: Labels,
    registry: Mapping[str, ModelSpec] | None = None,
    show_progress: bool = True,
) -> ModelSearchResult:
    """:func:`sports_core.model_search.run_classifier_search` with this project's settings."""
    return run_classifier_search(
        x_train,
        x_test,
        y_train,
        y_test,
        registry if registry is not None else build_model_registry(),
        SEARCH_SETTINGS,
        show_progress,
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
        pickle.UnpicklingError, struct.error,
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
