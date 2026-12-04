"""Walk-forward validation and the model builders it fits.

Each test season is predicted by a model fit on every earlier season only. Inside a fold the
training rows stay in time order: the last :data:`CALIBRATION_FRACTION` of them is the
calibration slice (used by models that need calibrating), and missing values are filled with
the medians of the fit slice, so nothing from the test season or the calibration slice informs
the fill.

Builders take ``(x_fit, y_fit, x_cal, y_cal)`` and return a fitted model with ``predict_proba``:

* :func:`logistic_builder` — standardised L2 logistic regression (already calibrated, so the
  calibration slice is folded back into the fit), as the Baseball Model's compact model;
* :func:`lightgbm_builder` — a shallow, regularised LightGBM, Platt-calibrated on the slice;
* :class:`WeightedLogisticBuilder` — the logistic regression with per-row weights, for a
  :class:`TrainingPolicy` with a half-life;
* :func:`margin_ridge_builder` — a ridge regression on the home margin, turned into a home-win
  probability with the normal CDF (the labels it is fit on are margins, not wins).

A :class:`TrainingPolicy` changes which earlier seasons a fold trains on (a rolling window,
excluded seasons) and how much each counts (a half-life in seasons). Without one, every earlier
season counts fully, as before.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Final, Protocol, TypeAlias, runtime_checkable

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict
from scipy.special import expit, logit
from scipy.stats import norm
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler

from src.core.config import get_settings

SEED: Final[int] = 2026
CALIBRATION_FRACTION: Final[float] = 0.2
"""Tail share of the training rows used for calibration in walk-forward evaluation."""
PROBABILITY_FLOOR: Final[float] = 1e-6
"""Probabilities are kept inside [floor, 1 − floor] before taking log-odds."""

Features: TypeAlias = pd.DataFrame
Labels: TypeAlias = "pd.Series[int]"
Probabilities: TypeAlias = NDArray[np.float64]


@runtime_checkable
class ProbabilityModel(Protocol):
    """Anything that returns ``(n, 2)`` class probabilities."""

    def predict_proba(self, features: Features) -> Probabilities:
        """Probabilities of (away win, home win) for each row."""
        ...


EstimatorBuilder: TypeAlias = Callable[[Features, Labels, Features, Labels], ProbabilityModel]
"""``(x_fit, y_fit, x_cal, y_cal) -> fitted, calibrated model``."""


def home_win_probability(model: ProbabilityModel, features: Features) -> Probabilities:
    """The model's home-win probability for each row."""
    probabilities: Probabilities = model.predict_proba(features)[:, 1]
    return probabilities


# ---------------------------------------------------------------------------
# Builders
# ---------------------------------------------------------------------------
def logistic_builder(inverse_regularization: float) -> EstimatorBuilder:
    """Standardise and fit an L2 logistic regression with ``C = inverse_regularization``."""

    def build(x_fit: Features, y_fit: Labels, x_cal: Features, y_cal: Labels) -> Pipeline:
        features = pd.concat([x_fit, x_cal])
        labels = pd.concat([pd.Series(np.asarray(y_fit)), pd.Series(np.asarray(y_cal))])
        model = make_pipeline(
            StandardScaler(), LogisticRegression(C=inverse_regularization, max_iter=1000)
        )
        fitted: Pipeline = model.fit(features, labels)
        return fitted

    return build


@runtime_checkable
class SupportsSampleWeight(Protocol):
    """A builder that can also fit with one weight per training row."""

    def fit_weighted(
        self,
        x_fit: Features,
        y_fit: Labels,
        x_cal: Features,
        y_cal: Labels,
        weights: NDArray[np.float64],
    ) -> ProbabilityModel:
        """Fit on the fit and calibration rows, weighting row ``i`` by ``weights[i]``."""
        ...


class WeightedLogisticBuilder:
    """:func:`logistic_builder`, plus :meth:`fit_weighted` for weighted training rows."""

    def __init__(self, inverse_regularization: float) -> None:
        """Store ``C``."""
        self.inverse_regularization = inverse_regularization

    def __call__(self, x_fit: Features, y_fit: Labels, x_cal: Features, y_cal: Labels) -> Pipeline:
        """Fit unweighted, exactly as :func:`logistic_builder`."""
        weights = np.ones(len(x_fit) + len(x_cal))
        return self.fit_weighted(x_fit, y_fit, x_cal, y_cal, weights)

    def fit_weighted(
        self,
        x_fit: Features,
        y_fit: Labels,
        x_cal: Features,
        y_cal: Labels,
        weights: NDArray[np.float64],
    ) -> Pipeline:
        """Standardise (unweighted) and fit the L2 logistic regression with row weights.

        The weights are rescaled to average 1, so ``C`` means what it does unweighted.
        """
        features = pd.concat([x_fit, x_cal])
        labels = np.concatenate([np.asarray(y_fit), np.asarray(y_cal)])
        scaled = np.asarray(weights, dtype=float) / float(np.mean(weights))
        model = make_pipeline(
            StandardScaler(), LogisticRegression(C=self.inverse_regularization, max_iter=1000)
        )
        fitted: Pipeline = model.fit(features, labels, logisticregression__sample_weight=scaled)
        return fitted


class MarginModel:
    """A margin regression read as a home-win probability: ``P(margin > 0) = Φ(μ / σ)``."""

    def __init__(self, regression: Pipeline, residual_sd: float) -> None:
        """Store the fitted regression and the margin's residual standard deviation."""
        self.regression = regression
        self.residual_sd = residual_sd

    def predict_proba(self, features: Features) -> Probabilities:
        """``(n, 2)`` probabilities of (away win, home win)."""
        mean = np.asarray(self.regression.predict(features), dtype=float)
        home = norm.cdf(mean / self.residual_sd)
        probabilities: Probabilities = np.column_stack([1 - home, home])
        return probabilities


def margin_ridge_builder(alpha: float) -> EstimatorBuilder:
    """Fit a standardised ridge on the home margin (the labels are margins).

    The residual standard deviation comes from the calibration slice, predicted by a ridge fit on
    the fit slice only; the regression that predicts is then refit on both slices.
    """

    def build(x_fit: Features, y_fit: Labels, x_cal: Features, y_cal: Labels) -> MarginModel:
        early = make_pipeline(StandardScaler(), Ridge(alpha=alpha)).fit(x_fit, np.asarray(y_fit))
        residuals = np.asarray(y_cal, dtype=float) - early.predict(x_cal)
        residual_sd = float(np.sqrt(np.mean(residuals**2)))
        features = pd.concat([x_fit, x_cal])
        margins = np.concatenate([np.asarray(y_fit), np.asarray(y_cal)])
        regression: Pipeline = make_pipeline(StandardScaler(), Ridge(alpha=alpha)).fit(
            features, margins
        )
        return MarginModel(regression, residual_sd)

    return build


class TrainingPolicy(BaseModel):
    """Which earlier seasons a fold trains on, and how much each counts.

    ``window_seasons`` keeps only the last N seasons before the test season; ``excluded_seasons``
    are never trained on; ``half_life_seasons`` weights a row by ``0.5 ** (age / half_life)``,
    where ``age`` is 0 for the season just before the test season.
    """

    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")

    window_seasons: int | None = None
    excluded_seasons: tuple[int, ...] = ()
    half_life_seasons: float | None = None

    def keeps(self, seasons: pd.Series[int], test_season: int) -> pd.Series[bool]:
        """Rows of an earlier season that this policy trains on."""
        kept = seasons < test_season
        if self.window_seasons is not None:
            kept &= seasons >= test_season - self.window_seasons
        if self.excluded_seasons:
            kept &= ~seasons.isin(self.excluded_seasons)
        return kept

    def weights(self, seasons: pd.Series[int], test_season: int) -> NDArray[np.float64] | None:
        """Each training row's weight, or ``None`` when every row counts fully."""
        if self.half_life_seasons is None:
            return None
        age = (test_season - 1 - seasons.to_numpy()).astype(float)
        weights: NDArray[np.float64] = 0.5 ** (age / self.half_life_seasons)
        return weights


class PlattCalibrated:
    """A fitted model whose home-win log-odds are re-scaled by a logistic fit (Platt scaling)."""

    def __init__(self, model: ProbabilityModel, slope: float, intercept: float) -> None:
        """Store the underlying model and the calibration line."""
        self.model = model
        self.slope = slope
        self.intercept = intercept

    def predict_proba(self, features: Features) -> Probabilities:
        """``(n, 2)`` calibrated probabilities."""
        raw = _clipped_logit(home_win_probability(self.model, features))
        home = expit(self.intercept + self.slope * raw)
        probabilities: Probabilities = np.column_stack([1 - home, home])
        return probabilities


def _clipped_logit(probabilities: Probabilities) -> NDArray[np.float64]:
    clipped = np.clip(probabilities, PROBABILITY_FLOOR, 1 - PROBABILITY_FLOOR)
    values: NDArray[np.float64] = logit(clipped)
    return values


class LightGbmSettings(BaseModel):
    """A shallow, strongly regularised booster (fixed in advance, not searched)."""

    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")

    n_estimators: int = 300
    learning_rate: float = 0.03
    num_leaves: int = 7
    min_child_samples: int = 200
    subsample: float = 0.8
    colsample_bytree: float = 0.8
    reg_lambda: float = 5.0


def lightgbm_builder(settings: LightGbmSettings | None = None) -> EstimatorBuilder:
    """Fit LightGBM on the fit slice and Platt-calibrate it on the calibration slice."""
    chosen = settings or LightGbmSettings()

    def build(x_fit: Features, y_fit: Labels, x_cal: Features, y_cal: Labels) -> PlattCalibrated:
        booster = LGBMClassifier(
            **chosen.model_dump(),
            subsample_freq=1,
            random_state=SEED,
            n_jobs=get_settings().runtime.n_jobs,
            verbose=-1,
        )
        booster.fit(x_fit, np.asarray(y_fit))
        raw = _clipped_logit(home_win_probability(booster, x_cal)).reshape(-1, 1)
        line = LogisticRegression(C=1e6).fit(raw, np.asarray(y_cal))
        return PlattCalibrated(booster, float(line.coef_[0, 0]), float(line.intercept_[0]))

    return build


# ---------------------------------------------------------------------------
# Walk-forward
# ---------------------------------------------------------------------------
def training_medians(x_fit: Features) -> pd.Series[float]:
    """``x_fit``'s column medians (0 for a column with no value): what fills a missing input."""
    return x_fit.median(numeric_only=True).fillna(0.0)


def fill_with_training_medians(x_fit: Features, *others: Features) -> tuple[Features, ...]:
    """Fill every frame's missing values with ``x_fit``'s column medians (0 if all missing)."""
    medians = training_medians(x_fit)
    return tuple(frame.fillna(medians) for frame in (x_fit, *others))


def fold_probabilities(
    train: tuple[Features, Labels],
    x_test: Features,
    estimator_builder: EstimatorBuilder,
    calibration_fraction: float = CALIBRATION_FRACTION,
    weights: NDArray[np.float64] | None = None,
) -> Probabilities:
    """Fit on ``train`` (time-ordered fit/calibration split) and predict ``x_test``.

    With ``weights`` (one per training row), the builder must support them.

    Raises:
        TypeError: If ``weights`` are given to a builder without :meth:`fit_weighted`.
    """
    x_train, y_train = train
    split = int(len(x_train) * (1 - calibration_fraction))
    x_fit, x_cal = x_train.iloc[:split], x_train.iloc[split:]
    y_fit, y_cal = y_train.iloc[:split], y_train.iloc[split:]
    x_fit, x_cal, x_test_filled = fill_with_training_medians(x_fit, x_cal, x_test)
    if weights is None:
        model = estimator_builder(x_fit, y_fit, x_cal, y_cal)
    elif isinstance(estimator_builder, SupportsSampleWeight):
        model = estimator_builder.fit_weighted(x_fit, y_fit, x_cal, y_cal, weights)
    else:
        raise TypeError("this builder cannot fit with row weights")
    return home_win_probability(model, x_test_filled)


def walk_forward_predictions(
    features: Features,
    labels: Labels,
    seasons: pd.Series[int],
    estimator_builder: EstimatorBuilder,
    test_seasons: Sequence[int],
    calibration_fraction: float = CALIBRATION_FRACTION,
    policy: TrainingPolicy | None = None,
) -> pd.DataFrame:
    """Out-of-sample probability for every game of ``test_seasons``.

    Each test season is predicted by a model fit on every row of an earlier season (or the
    earlier seasons ``policy`` keeps, weighted as it says). Rows must be in game order.

    Returns:
        One row per test game, indexed like ``features``, with ``season``, ``label`` and
        ``probability``.

    Raises:
        ValueError: If a test season has no earlier rows to train on.
    """
    labels = pd.Series(np.asarray(labels), index=features.index)
    seasons = pd.Series(np.asarray(seasons), index=features.index)
    chosen = policy or TrainingPolicy()
    folds: list[pd.DataFrame] = []
    for test_season in test_seasons:
        in_train, in_test = chosen.keeps(seasons, test_season), seasons == test_season
        if not in_train.any():
            raise ValueError(f"season {test_season} has no earlier season to train on")
        if not in_test.any():
            continue
        train = (features[in_train].reset_index(drop=True), labels[in_train].reset_index(drop=True))
        probabilities = fold_probabilities(
            train,
            features[in_test].reset_index(drop=True),
            estimator_builder,
            calibration_fraction,
            chosen.weights(seasons[in_train], test_season),
        )
        folds.append(
            pd.DataFrame(
                {"season": test_season, "label": labels[in_test], "probability": probabilities},
                index=features.index[in_test],
            )
        )
    return pd.concat(folds)


class SeasonScore(BaseModel):
    """Out-of-sample scores of one set of probabilities."""

    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")

    games: int
    brier: float
    log_loss: float
    roc_auc: float
    accuracy: float


def score(labels: Labels, probabilities: Probabilities) -> SeasonScore:
    """Brier, log loss, AUC and accuracy (a home win is called above 0.5)."""
    outcome = np.asarray(labels)
    return SeasonScore(
        games=len(outcome),
        brier=float(brier_score_loss(outcome, probabilities)),
        log_loss=float(log_loss(outcome, probabilities, labels=[0, 1])),
        roc_auc=float(roc_auc_score(outcome, probabilities)),
        accuracy=float(np.mean((np.asarray(probabilities) > 0.5) == outcome)),
    )
