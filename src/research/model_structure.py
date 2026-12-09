"""Moneyline model structure (200-ideas report, section E: 87-89, 92-99, 101-104, 119).

Estimators follow :data:`src.modeling.run_models.EstimatorBuilder`: a builder takes
``(x_fit, y_fit, x_cal, y_cal)`` and returns a model with ``predict_proba`` (columns: away win,
home win), so a batch can register any of them as a ``win_model`` kind. Frame helpers return
new columns or rows and never read a test row while fitting.

* **87** :class:`HeteroscedasticMargin`: margin ~ N(μ(x), σ(z)²), σ from pace and three-point
  rate; P(home win) = Φ(μ/σ). It also predicts the total.
* **88** :class:`HeteroscedasticLogit`: P = logistic(x·β / exp(z·γ)).
* **89** :class:`OrdinalMargin`: a multinomial logistic over margin bins; P(win) sums the bins
  above 0.
* **92** :class:`DynamicLogistic`: coefficients that drift as a random walk (an extended Kalman
  filter), predicting each game before learning from it.
* **93** :func:`inner_walk_forward_elastic_net`: C and the L1 ratio chosen by a walk-forward
  inside the training seasons.
* **94** :class:`GroupLassoLogistic`: a group penalty by family (proximal gradient).
* **95** :class:`EloBoostedGBM`: a shallow monotone booster started from Elo's logit.
* **96** :func:`spline_logistic_builder`: a GAM-like logistic on spline bases.
* **97** :class:`NonNegativeStack`: non-negative weights on members' logits.
* **98** :func:`bma_weights`: Bayesian model averaging weights from earlier log losses.
* **99** :class:`BetaCalibrator`, :class:`PhaseCalibrator`: walk-forward recalibration by phase.
* **101** :func:`monthly_refit_predictions`: refit at each month of the test season.
* **102** :func:`with_playoff_interactions`; **103** :func:`symmetrise`;
  **104** :func:`team_home_effects`; **119** :func:`shrink_early_season`.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import Final

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from numpy.typing import NDArray
from scipy.optimize import minimize
from scipy.special import expit, logit
from scipy.stats import norm
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import SplineTransformer, StandardScaler

from src.modeling.run_models import EstimatorBuilder, Features, Labels, Probabilities

FloatArray = NDArray[np.float64]
FLOOR: Final[float] = 1e-6


def _two_columns(home: FloatArray) -> Probabilities:
    p = np.clip(np.asarray(home, dtype=float), FLOOR, 1 - FLOOR)
    return np.column_stack([1 - p, p])


def _log_loss(p: FloatArray, y: FloatArray) -> float:
    q = np.clip(p, FLOOR, 1 - FLOOR)
    return float(-(y * np.log(q) + (1 - y) * np.log(1 - q)).mean())


class _Standardised:
    """Column means and scales from the training rows, applied to any rows."""

    def __init__(self, x: pd.DataFrame) -> None:
        self.columns = list(x.columns)
        self.medians = x.median()
        filled = x.fillna(self.medians)
        self.mean = filled.mean()
        self.scale = filled.std(ddof=0).replace(0, 1.0)

    def __call__(self, x: pd.DataFrame) -> FloatArray:
        filled = x[self.columns].fillna(self.medians)
        return np.asarray(((filled - self.mean) / self.scale).to_numpy(dtype=float))


# ---------------------------------------------------------------- 87: heteroscedastic margin
class HeteroscedasticMargin:
    """Idea 87: a ridge for the mean margin and the total, and log σ linear in ``variance``.

    ``fit`` takes the margin and the total (``home_score + away_score``); ``variance`` names the
    inputs that scale the spread (pace, three-point attempt rate).
    """

    def __init__(self, variance: Sequence[str], alpha: float = 1000.0) -> None:
        """Store the variance inputs and the ridge penalty."""
        self.variance, self.alpha = list(variance), alpha

    def fit(self, x: pd.DataFrame, margin: FloatArray, total: FloatArray) -> HeteroscedasticMargin:
        """Fit the mean and total ridges, then σ by maximum likelihood on the residuals."""
        self.mean_scale = _Standardised(x)
        self.var_scale = _Standardised(x[self.variance])
        features = self.mean_scale(x)
        self.mean = Ridge(alpha=self.alpha).fit(features, margin)
        self.total = Ridge(alpha=self.alpha).fit(features, total)
        residual = np.asarray(margin, dtype=float) - self.mean.predict(features)
        z = np.column_stack([np.ones(len(x)), self.var_scale(x[self.variance])])

        def negative_log_likelihood(gamma: FloatArray) -> float:
            log_sigma = z @ gamma
            return float(np.sum(log_sigma + 0.5 * residual**2 * np.exp(-2 * log_sigma)))

        start = np.zeros(z.shape[1])
        start[0] = np.log(residual.std())
        self.gamma = minimize(negative_log_likelihood, start, method="L-BFGS-B").x
        return self

    def sigma(self, x: pd.DataFrame) -> FloatArray:
        """The predicted spread of the margin."""
        z = np.column_stack([np.ones(len(x)), self.var_scale(x[self.variance])])
        return np.asarray(np.exp(z @ self.gamma))

    def predict_total(self, x: pd.DataFrame) -> FloatArray:
        """The predicted total points."""
        return np.asarray(self.total.predict(self.mean_scale(x)))

    def predict_proba(self, x: pd.DataFrame) -> Probabilities:
        """P(home win) = Φ(μ / σ)."""
        mu = self.mean.predict(self.mean_scale(x))
        return _two_columns(norm.cdf(mu / self.sigma(x)))


# ---------------------------------------------------------------- 88: heteroscedastic logit
class HeteroscedasticLogit:
    """Idea 88: P(home win) = logistic(a + x·β, divided by exp(z·γ)), fit by penalised MLE."""

    def __init__(self, variance: Sequence[str], l2: float = 1.0) -> None:
        """Store the variance inputs and the L2 penalty (on β and γ)."""
        self.variance, self.l2 = list(variance), l2

    def _scores(self, params: FloatArray, x: FloatArray, z: FloatArray) -> FloatArray:
        k = x.shape[1] + 1
        beta, gamma = params[:k], params[k:]
        return np.asarray((beta[0] + x @ beta[1:]) / np.exp(z @ gamma))

    def fit(self, x: pd.DataFrame, y: Labels) -> HeteroscedasticLogit:
        """Maximise the penalised likelihood from β = γ = 0."""
        self.x_scale, self.z_scale = _Standardised(x), _Standardised(x[self.variance])
        features, z = self.x_scale(x), self.z_scale(x[self.variance])
        labels = np.asarray(y, dtype=float)

        def loss(params: FloatArray) -> float:
            p = expit(self._scores(params, features, z))
            return _log_loss(p, labels) * len(labels) + self.l2 * float(params[1:] @ params[1:])

        start = np.zeros(features.shape[1] + 1 + z.shape[1])
        self.params = minimize(loss, start, method="L-BFGS-B").x
        return self

    def predict_proba(self, x: pd.DataFrame) -> Probabilities:
        """Class probabilities."""
        scores = self._scores(self.params, self.x_scale(x), self.z_scale(x[self.variance]))
        return _two_columns(expit(scores))


# ---------------------------------------------------------------- 89: ordinal margin
MARGIN_EDGES: Final[tuple[float, ...]] = (-15.5, -9.5, -4.5, -0.5, 4.5, 9.5, 15.5)
"""Bin edges of the home margin; the middle edge splits wins from losses (no ties)."""


class OrdinalMargin:
    """Idea 89: a multinomial logistic over margin bins; P(win) = Σ P(bins above 0)."""

    def __init__(self, c: float = 0.01, edges: Sequence[float] = MARGIN_EDGES) -> None:
        """Store ``C`` and the edges."""
        self.c, self.edges = c, np.asarray(edges, dtype=float)

    def fit(self, x: pd.DataFrame, margin: FloatArray) -> OrdinalMargin:
        """Bin the margins and fit the multinomial logistic."""
        bins = np.searchsorted(self.edges, np.asarray(margin, dtype=float))
        self.model = make_pipeline(StandardScaler(), LogisticRegression(C=self.c, max_iter=2000))
        self.model.fit(x, bins)
        self.winning = np.asarray(self.model.classes_) > np.searchsorted(self.edges, 0.0) - 1
        return self

    def predict_proba(self, x: pd.DataFrame) -> Probabilities:
        """P(home win) from the winning bins."""
        return _two_columns(self.model.predict_proba(x)[:, self.winning].sum(axis=1))


# ---------------------------------------------------------------- 92: dynamic logistic
class DynamicLogistic:
    """Idea 92: logistic coefficients that drift as a random walk (an extended Kalman filter).

    Rows are processed in game order: each is predicted with the current coefficients, then
    used to update them, so every prediction is out of sample. ``drift`` is the variance the
    coefficients gain per game.
    """

    def __init__(self, drift: float = 1e-5, prior_variance: float = 1.0) -> None:
        """Store the drift and the prior variance."""
        self.drift, self.prior_variance = drift, prior_variance

    def run(self, x: FloatArray, y: FloatArray) -> FloatArray:
        """One-step-ahead P(home win) for each row (``x`` standardised, with no intercept)."""
        design = np.column_stack([np.ones(len(x)), x])
        k = design.shape[1]
        mean, cov = np.zeros(k), np.eye(k) * self.prior_variance
        out = np.empty(len(x))
        for i, row in enumerate(design):
            cov = cov + np.eye(k) * self.drift
            p = float(expit(row @ mean))
            out[i] = p
            weight = p * (1 - p)
            gain = cov @ row / (1 + weight * row @ cov @ row)
            mean = mean + gain * (y[i] - p)
            cov = cov - weight * np.outer(gain, row @ cov)
        self.coefficients = mean
        return out


# ---------------------------------------------------------------- 93: inner walk-forward
ELASTIC_GRID: Final[tuple[tuple[float, float], ...]] = tuple(
    (c, r) for c in (0.003, 0.01, 0.03, 0.1) for r in (0.0, 0.5, 1.0)
)
"""(C, L1 ratio) pairs the inner walk-forward chooses from."""


def _elastic(c: float, ratio: float) -> Pipeline:
    return make_pipeline(
        StandardScaler(),
        LogisticRegression(C=c, l1_ratio=ratio, penalty="elasticnet", solver="saga",
                           max_iter=3000, random_state=0),
    )  # fmt: skip


def inner_walk_forward_elastic_net(
    x: pd.DataFrame,
    y: Labels,
    seasons: pd.Series[int],
    grid: Sequence[tuple[float, float]] = ELASTIC_GRID,
    inner_seasons: int = 2,
) -> tuple[Pipeline, tuple[float, float]]:
    """Idea 93: choose (C, L1 ratio) on the last ``inner_seasons`` of the training seasons.

    Each of those seasons is predicted from the seasons before it; the pair with the lowest mean
    log loss is refit on every training row. The test season never enters. Only seasons with an
    earlier training season can be predicted, so the first training season is never one of them.

    Raises:
        ValueError: With a single training season (nothing to choose on).
    """
    filled = x.fillna(x.median())
    labels = np.asarray(y, dtype=float)
    order = sorted(seasons.unique())
    inner = order[1:][-inner_seasons:]
    if not inner:
        raise ValueError("an inner walk-forward needs at least two training seasons")
    losses = []
    for c, ratio in grid:
        loss = 0.0
        for season in inner:
            train, test = (seasons < season).to_numpy(), (seasons == season).to_numpy()
            model = _elastic(c, ratio).fit(filled[train], labels[train])
            loss += _log_loss(model.predict_proba(filled[test])[:, 1], labels[test])
        losses.append(loss)
    chosen = grid[int(np.argmin(losses))]
    return _elastic(*chosen).fit(filled, labels), chosen


# ---------------------------------------------------------------- 94: group lasso
class GroupLassoLogistic:
    """Idea 94: logistic loss + λ Σ_g √|g| ‖β_g‖, by proximal gradient (groups = families)."""

    def __init__(self, groups: Mapping[str, Sequence[str]], penalty: float = 0.01,
                 iterations: int = 500) -> None:  # fmt: skip
        """Store the groups (name -> columns), λ and the iterations."""
        self.groups = {name: list(cols) for name, cols in groups.items()}
        self.penalty, self.iterations = penalty, iterations

    def fit(self, x: pd.DataFrame, y: Labels) -> GroupLassoLogistic:
        """Fit β; a group whose norm shrinks to 0 is dropped as a whole."""
        self.columns = [c for cols in self.groups.values() for c in cols]
        self.scale = _Standardised(x[self.columns])
        features, labels = self.scale(x[self.columns]), np.asarray(y, dtype=float)
        n, k = features.shape
        step = 4.0 * n / max(float(np.linalg.norm(features, 2)) ** 2, 1e-9)
        beta, intercept = np.zeros(k), float(logit(np.clip(labels.mean(), 0.01, 0.99)))
        slices, start = [], 0
        for cols in self.groups.values():
            slices.append(slice(start, start + len(cols)))
            start += len(cols)
        for _ in range(self.iterations):
            residual = expit(intercept + features @ beta) - labels
            intercept -= step * float(residual.mean())
            beta = beta - step * features.T @ residual / n
            for part in slices:
                norm_g = float(np.linalg.norm(beta[part]))
                threshold = step * self.penalty * np.sqrt(part.stop - part.start)
                beta[part] = 0.0 if norm_g <= threshold else beta[part] * (1 - threshold / norm_g)
        self.beta, self.intercept = beta, intercept
        self.kept = [name for name, part in zip(self.groups, slices, strict=True)
                     if np.any(beta[part] != 0)]  # fmt: skip
        return self

    def predict_proba(self, x: pd.DataFrame) -> Probabilities:
        """Class probabilities."""
        return _two_columns(expit(self.intercept + self.scale(x[self.columns]) @ self.beta))


# ---------------------------------------------------------------- 95: boosted from Elo
class EloBoostedGBM:
    """Idea 95: a shallow LightGBM whose starting score is Elo's logit, monotone where asked.

    ``monotone`` maps a column to +1 or -1 (e.g. +1 on ``elo_diff``); the booster only learns
    corrections to Elo, so it can stay small.
    """

    def __init__(self, elo_column: str, monotone: Mapping[str, int] | None = None,
                 trees: int = 100, depth: int = 2) -> None:  # fmt: skip
        """Store the settings."""
        self.elo_column, self.monotone = elo_column, dict(monotone or {})
        self.trees, self.depth = trees, depth

    def fit(self, x: pd.DataFrame, y: Labels) -> EloBoostedGBM:
        """Fit the booster on top of Elo's logit."""
        self.columns = list(x.columns)
        constraints = [self.monotone.get(c, 0) for c in self.columns]
        self.model = LGBMClassifier(
            n_estimators=self.trees, max_depth=self.depth, num_leaves=2**self.depth,
            learning_rate=0.03, min_child_samples=100, monotone_constraints=constraints,
            verbose=-1, random_state=0,
        )  # fmt: skip
        self.model.fit(x, np.asarray(y), init_score=self._start(x))
        return self

    def _start(self, x: pd.DataFrame) -> FloatArray:
        return np.asarray(
            logit(np.clip(x[self.elo_column].to_numpy(dtype=float), FLOOR, 1 - FLOOR))
        )

    def predict_proba(self, x: pd.DataFrame) -> Probabilities:
        """Elo's logit plus the booster's raw score."""
        raw = np.asarray(self.model.predict(x[self.columns], raw_score=True), dtype=float)
        return _two_columns(expit(self._start(x) + raw))


# ---------------------------------------------------------------- 96: splines
def spline_logistic_builder(
    smooth: Sequence[str], c: float = 0.1, knots: int = 5
) -> EstimatorBuilder:
    """Idea 96: a logistic regression on cubic spline bases of ``smooth``, linear in the rest."""

    def build(x_fit: Features, y_fit: Labels, x_cal: Features, y_cal: Labels) -> Pipeline:
        features = pd.concat([x_fit, x_cal])
        labels = np.concatenate([np.asarray(y_fit), np.asarray(y_cal)])
        filled = features.fillna(features.median())
        rest = [c for c in features.columns if c not in smooth]
        bases = ColumnTransformer(
            [("spline", SplineTransformer(n_knots=knots, degree=3), list(smooth)),
             ("linear", "passthrough", rest)]
        )  # fmt: skip
        model = make_pipeline(bases, StandardScaler(), LogisticRegression(C=c, max_iter=2000))
        fitted: Pipeline = model.fit(filled, labels)
        return fitted

    return build


# ---------------------------------------------------------------- 97, 98: combining models
class NonNegativeStack:
    """Idea 97: P = logistic(a + Σ w_m · logit(p_m)), every w_m ≥ 0, fit on out-of-fold rows."""

    def fit(self, members: pd.DataFrame, y: Labels) -> NonNegativeStack:
        """``members``: one column of out-of-fold probabilities per model."""
        logits = np.asarray(logit(np.clip(members.to_numpy(dtype=float), FLOOR, 1 - FLOOR)))
        labels = np.asarray(y, dtype=float)
        k = logits.shape[1]

        def loss(params: FloatArray) -> float:
            return _log_loss(expit(params[0] + logits @ params[1:]), labels)

        start = np.r_[0.0, np.full(k, 1.0 / k)]
        bounds = [(None, None), *[(0.0, None)] * k]
        self.params = minimize(loss, start, method="L-BFGS-B", bounds=bounds).x
        self.columns = list(members.columns)
        return self

    @property
    def weights(self) -> dict[str, float]:
        """Each member's weight."""
        return {c: float(w) for c, w in zip(self.columns, self.params[1:], strict=True)}

    def predict_proba(self, members: pd.DataFrame) -> Probabilities:
        """The stacked probability."""
        logits = logit(np.clip(members[self.columns].to_numpy(dtype=float), FLOOR, 1 - FLOOR))
        return _two_columns(expit(self.params[0] + logits @ self.params[1:]))


def bma_weights(season_losses: pd.DataFrame, games_per_season: float = 1230.0) -> pd.Series[float]:
    """Idea 98: weights ∝ exp(−games × total log loss), from earlier seasons' losses only.

    ``season_losses``: one row per earlier season, one column per model (mean log loss). The
    weights are each model's posterior probability under equal priors.
    """
    evidence = -games_per_season * season_losses.sum()
    weights: pd.Series[float] = np.exp(evidence - evidence.max())
    normalised: pd.Series[float] = weights / weights.sum()
    return normalised


# ---------------------------------------------------------------- 99: recalibration
class BetaCalibrator:
    """Idea 99: beta calibration, logistic(a·log p − b·log(1 − p) + c), fit on earlier rows."""

    def fit(self, p: FloatArray, y: FloatArray) -> BetaCalibrator:
        """Fit (a, b, c)."""
        q = np.clip(np.asarray(p, dtype=float), FLOOR, 1 - FLOOR)
        design = np.column_stack([np.log(q), -np.log(1 - q)])
        self.model = LogisticRegression(C=1e4, max_iter=1000).fit(design, np.asarray(y))
        return self

    def __call__(self, p: FloatArray) -> FloatArray:
        """The recalibrated probabilities."""
        q = np.clip(np.asarray(p, dtype=float), FLOOR, 1 - FLOOR)
        return np.asarray(
            self.model.predict_proba(np.column_stack([np.log(q), -np.log(1 - q)]))[:, 1]
        )


PHASE_EDGES: Final[tuple[int, ...]] = (20, 60)
"""A team's season game number splitting early, middle and late season."""


def season_phase(game_number: pd.Series[float]) -> pd.Series[int]:
    """0 early (games 1-20), 1 middle (21-60), 2 late (61 on and the playoffs)."""
    return pd.Series(np.searchsorted(PHASE_EDGES, game_number.to_numpy(), side="left"),
                     index=game_number.index)  # fmt: skip


class PhaseCalibrator:
    """Idea 99: one :class:`BetaCalibrator` per season phase, fit on earlier seasons."""

    def fit(self, p: FloatArray, y: FloatArray, phase: FloatArray) -> PhaseCalibrator:
        """Fit each phase's calibrator (a phase whose labels are all one class is skipped)."""
        probabilities, labels, phases = np.asarray(p), np.asarray(y), np.asarray(phase)
        self.by_phase = {
            int(k): BetaCalibrator().fit(probabilities[phases == k], labels[phases == k])
            for k in np.unique(phases)
            if len(np.unique(labels[phases == k])) == 2
        }
        return self

    def __call__(self, p: FloatArray, phase: FloatArray) -> FloatArray:
        """Recalibrate each row by its phase (unseen phases are left as they are)."""
        out = np.asarray(p, dtype=float).copy()
        for k, calibrator in self.by_phase.items():
            at = np.asarray(phase) == k
            if at.any():
                out[at] = calibrator(out[at])
        return out


# ---------------------------------------------------------------- 101: monthly refit
def monthly_refit_predictions(
    frame: pd.DataFrame,
    features: Sequence[str],
    label: str,
    test_season: int,
    fit: Callable[[pd.DataFrame, pd.Series[int]], Callable[[pd.DataFrame], FloatArray]],
) -> pd.Series[float]:
    """Idea 101: predict each month of ``test_season`` from every game before that month.

    ``fit(x, y)`` returns a predictor of P(home win). The first month is predicted from earlier
    seasons only, as the walk-forward does; later months add the season's earlier months.
    """
    test = frame[frame["season"] == test_season]
    months = pd.to_datetime(test["game_date"]).dt.to_period("M")
    out = pd.Series(np.nan, index=test.index)
    for month in sorted(months.unique()):
        start = month.start_time
        train = frame[pd.to_datetime(frame["game_date"]) < start]
        train = train[train["season"] <= test_season]
        predictor = fit(train[list(features)], train[label].astype(int))
        rows = test[months == month]
        out[rows.index] = predictor(rows[list(features)])
    return out


# ---------------------------------------------------------------- 102-104, 119: frame helpers
def with_playoff_interactions(frame: pd.DataFrame, columns: Sequence[str]) -> pd.DataFrame:
    """Idea 102: add ``playoff_x_<column>`` = ``is_playoffs`` × column for each column."""
    playoffs = frame["is_playoffs"].astype(float)
    return frame.assign(**{f"playoff_x_{c}": frame[c] * playoffs for c in columns})


def symmetrise(
    x: pd.DataFrame, y: Labels, diff_columns: Sequence[str], neutral: pd.Series[bool]
) -> tuple[pd.DataFrame, pd.Series[int]]:
    """Idea 103: each game twice, from both sides, with ``home_side`` +1, −1 or 0 (neutral).

    The mirrored row negates every home-minus-away column and the label, so the model's only
    home-court term is ``home_side``'s coefficient. Columns not in ``diff_columns`` are kept.
    """
    side = np.where(neutral.to_numpy(), 0.0, 1.0)
    original = x.assign(home_side=side)
    mirrored = x.assign(**{c: -x[c] for c in diff_columns}).assign(home_side=-side)
    labels = pd.Series(np.r_[np.asarray(y), 1 - np.asarray(y)].astype(int))
    return pd.concat([original, mirrored], ignore_index=True), labels


def team_home_effects(train: pd.DataFrame, shrink: float = 400.0) -> dict[int, float]:
    """Idea 104: each team's extra home edge on the logit scale, shrunk toward 0.

    ``train``: earlier games' ``home_team_id``, ``label`` and the base model's ``probability``.
    The effect is Σ (y − p) / (Σ p(1 − p) + ``shrink``): one Newton step of a random intercept
    with a normal prior.
    """
    p = train["probability"].clip(FLOOR, 1 - FLOOR)
    frame = train.assign(score=train["label"] - p, info=p * (1 - p))
    sums = frame.groupby("home_team_id")[["score", "info"]].sum()
    effects = sums["score"] / (sums["info"] + shrink)
    return {int(str(team)): float(effect) for team, effect in effects.items()}


EARLY_GAMES: Final[float] = 10.0
"""Games after which a team's own season numbers carry as much weight as its prior."""


def shrink_early_season(
    frame: pd.DataFrame, current: str, prior: str, games_played: str, k: float = EARLY_GAMES
) -> pd.DataFrame:
    """Idea 119: ``(n·current + k·prior) / (n + k)`` and an ``early_season`` flag.

    A season-to-date input with few games is shrunk toward its prior (last season's value, or the
    league mean) instead of being imputed; the flag lets the model weigh early games apart.
    """
    n = frame[games_played].astype(float)
    value = frame[current].fillna(frame[prior])
    shrunk = (n * value + k * frame[prior]) / (n + k)
    return frame.assign(**{f"{current}_shrunk": shrunk, "early_season": (n < k).astype(int)})
