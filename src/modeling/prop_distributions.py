"""The negative binomial for a player's counting stat, and the scores of a count distribution.

A player's points, rebounds, assists or PRA in one game is a count. The prop models predict its
**mean** and a **dispersion** ``alpha``: the variance is ``mean + alpha * mean ** 2``, so
``alpha = 0`` is the Poisson (variance equal to the mean) and a larger ``alpha`` is more spread
(a player whose minutes vary has more). From the two numbers every line follows:

* :func:`p_over` - P(stat > line); :func:`p_under` - P(stat < line); a whole-number line can push
* :func:`median` and :func:`fair_line` - the half-point line with P(over) closest to one half

Scores of a predicted distribution against what happened:

* :func:`rps` - the discrete CRPS (ranked probability score), summed over every threshold. At one
  threshold it is the Brier score of "stat <= k", so it measures every line at once.
* :func:`log_score`, :func:`poisson_deviance`, :func:`pit` and :func:`interval_coverage`.

Everything is vectorised over rows; ``alpha`` may be one number or one per row.
"""

from __future__ import annotations

from typing import Final

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy import stats
from scipy.optimize import minimize_scalar

FloatArray = NDArray[np.float64]

MIN_ALPHA: Final[float] = 1e-6
"""Dispersions below this are the Poisson."""
MAX_ALPHA: Final[float] = 5.0
MIN_MEAN: Final[float] = 1e-3
"""A mean is floored here so a zero-rate prediction still has a distribution."""
MAX_ZERO: Final[float] = 0.5
"""The largest extra share of zeros a zero-inflated row can carry (idea 161)."""
RPS_CHUNK: Final[int] = 20_000
"""Rows scored at once, to bound memory (rows x thresholds)."""


def _arrays(mean: ArrayLike, alpha: ArrayLike) -> tuple[FloatArray, FloatArray]:
    """Mean and dispersion as broadcast float arrays, with the floors applied."""
    mu = np.maximum(np.asarray(mean, dtype=float), MIN_MEAN)
    spread = np.clip(np.asarray(alpha, dtype=float), MIN_ALPHA, MAX_ALPHA)
    mu, spread = np.broadcast_arrays(mu, spread)
    return np.array(mu, dtype=float), np.array(spread, dtype=float)


def cdf(
    k: ArrayLike, mean: ArrayLike, alpha: ArrayLike, zero: ArrayLike | None = None
) -> FloatArray:
    """P(stat <= k) under the negative binomial (``k`` below zero gives 0).

    ``zero`` adds a share of extra zeros (:func:`zero_inflated_cdf`).
    """
    if zero is not None:
        return zero_inflated_cdf(k, mean, alpha, zero)
    mu, spread = _arrays(mean, alpha)
    size = 1.0 / spread
    values: FloatArray = np.asarray(stats.nbinom.cdf(k, size, size / (size + mu)), dtype=float)
    return values


def pmf(k: ArrayLike, mean: ArrayLike, alpha: ArrayLike) -> FloatArray:
    """P(stat = k)."""
    mu, spread = _arrays(mean, alpha)
    size = 1.0 / spread
    values: FloatArray = np.asarray(stats.nbinom.pmf(k, size, size / (size + mu)), dtype=float)
    return values


def p_over(
    mean: ArrayLike, alpha: ArrayLike, line: ArrayLike, zero: ArrayLike | None = None
) -> FloatArray:
    """P(stat > line); for a half-point line this is P(stat >= line + 0.5)."""
    return np.asarray(1.0 - cdf(np.floor(np.asarray(line, dtype=float)), mean, alpha, zero))


def p_under(
    mean: ArrayLike, alpha: ArrayLike, line: ArrayLike, zero: ArrayLike | None = None
) -> FloatArray:
    """P(stat < line); for a half-point line this is P(stat <= line - 0.5)."""
    return cdf(np.ceil(np.asarray(line, dtype=float)) - 1, mean, alpha, zero)


def p_over_no_push(
    mean: ArrayLike, alpha: ArrayLike, line: ArrayLike, zero: ArrayLike | None = None
) -> FloatArray:
    """P(over) given the bet is not a push (what a book's no-vig probability estimates)."""
    over, under = p_over(mean, alpha, line, zero), p_under(mean, alpha, line, zero)
    return np.asarray(over / (over + under))


def _zero_share(zero: ArrayLike | None, like: FloatArray) -> FloatArray:
    """Each row's extra share of zeros (0 when ``zero`` is ``None``), clipped to [0, MAX_ZERO]."""
    if zero is None:
        return np.zeros_like(like)
    return np.clip(np.broadcast_to(np.asarray(zero, dtype=float), like.shape), 0.0, MAX_ZERO)


def zero_inflated_cdf(
    k: ArrayLike, mean: ArrayLike, alpha: ArrayLike, zero: ArrayLike
) -> FloatArray:
    """P(stat <= k) when a share ``zero`` of games are extra zeros (idea 161).

    The negative binomial part has mean ``mean / (1 - zero)``, so the overall mean is ``mean``.
    """
    mu, spread = _arrays(mean, alpha)
    share = _zero_share(zero, mu)
    inner = cdf(k, mu / (1.0 - share), spread)
    values: FloatArray = np.where(np.asarray(k) < 0, 0.0, share + (1.0 - share) * inner)
    return values


def quantile(
    q: float, mean: ArrayLike, alpha: ArrayLike, zero: ArrayLike | None = None
) -> FloatArray:
    """The smallest count whose cumulative probability is at least ``q``."""
    mu, spread = _arrays(mean, alpha)
    share = _zero_share(zero, mu)
    inner = np.clip((q - share) / (1.0 - share), 0.0, 1.0)
    size = 1.0 / spread
    counts = stats.nbinom.ppf(inner, size, size / (size + mu / (1.0 - share)))
    values: FloatArray = np.where(q <= share, 0.0, np.maximum(np.asarray(counts, dtype=float), 0.0))
    return values


def median(mean: ArrayLike, alpha: ArrayLike, zero: ArrayLike | None = None) -> FloatArray:
    """The median count."""
    return quantile(0.5, mean, alpha, zero)


def fair_line(mean: ArrayLike, alpha: ArrayLike, zero: ArrayLike | None = None) -> FloatArray:
    """The half-point line whose P(over) is closest to one half (ties go to the lower line)."""
    middle = median(mean, alpha, zero)
    candidates = np.stack([np.maximum(middle + shift, 0.0) + 0.5 for shift in (-1, 0, 1)])
    closeness = np.abs(p_over(mean, alpha, candidates, zero) - 0.5)
    chosen = np.argmin(closeness, axis=0)
    return np.asarray(np.take_along_axis(candidates, chosen[None, :], axis=0)[0])


def log_likelihood(y: ArrayLike, mean: ArrayLike, alpha: ArrayLike) -> FloatArray:
    """Each row's log P(stat = y)."""
    mu, spread = _arrays(mean, alpha)
    size = 1.0 / spread
    values: FloatArray = np.asarray(
        stats.nbinom.logpmf(np.asarray(y), size, size / (size + mu)), dtype=float
    )
    return values


def zero_inflated_log_likelihood(
    y: ArrayLike, mean: ArrayLike, alpha: ArrayLike, zero: ArrayLike
) -> FloatArray:
    """Each row's log P(stat = y) with a share ``zero`` of extra zeros (mean kept at ``mean``)."""
    mu, spread = _arrays(mean, alpha)
    share = _zero_share(zero, mu)
    outcome = np.asarray(y, dtype=float)
    inner = log_likelihood(outcome, mu / (1.0 - share), spread)
    at_zero = np.log(share + (1.0 - share) * np.exp(inner))
    values: FloatArray = np.where(outcome == 0, at_zero, np.log1p(-share) + inner)
    return values


def log_score(
    y: ArrayLike, mean: ArrayLike, alpha: ArrayLike, zero: ArrayLike | None = None
) -> FloatArray:
    """Each row's negative log-likelihood (lower is better)."""
    if zero is None:
        return -log_likelihood(y, mean, alpha)
    return -zero_inflated_log_likelihood(y, mean, alpha, zero)


def poisson_deviance(y: ArrayLike, mean: ArrayLike) -> FloatArray:
    """Each row's Poisson deviance ``2 (y log(y / mu) - (y - mu))`` (0 log 0 = 0)."""
    outcome = np.asarray(y, dtype=float)
    mu = np.maximum(np.asarray(mean, dtype=float), MIN_MEAN)
    ratio = np.where(outcome > 0, outcome / mu, 1.0)
    return np.asarray(2.0 * (outcome * np.log(ratio) - (outcome - mu)))


def fit_dispersion(y: ArrayLike, mean: ArrayLike) -> float:
    """The ``alpha`` that maximises the negative binomial likelihood of ``y`` given ``mean``."""
    outcome, mu = np.asarray(y, dtype=float), np.asarray(mean, dtype=float)
    if len(outcome) == 0:
        raise ValueError("cannot fit a dispersion without rows")

    def loss(log_alpha: float) -> float:
        return float(-log_likelihood(outcome, mu, np.exp(log_alpha)).sum())

    fitted = minimize_scalar(loss, bounds=(np.log(MIN_ALPHA), np.log(MAX_ALPHA)), method="bounded")
    return float(np.exp(fitted.x))


def bin_edges(values: ArrayLike, n_bins: int) -> FloatArray:
    """Interior quantile edges that split ``values`` into ``n_bins`` equal-count bins."""
    interior = np.linspace(0, 1, n_bins + 1)[1:-1]
    return np.asarray(np.unique(np.nanquantile(np.asarray(values, dtype=float), interior)))


def fit_dispersion_binned(
    y: ArrayLike, mean: ArrayLike, key: ArrayLike, edges: ArrayLike
) -> FloatArray:
    """One ``alpha`` per bin of ``key`` (``len(edges) + 1`` of them); an empty bin gets the pooled."""
    outcome, mu = np.asarray(y, dtype=float), np.asarray(mean, dtype=float)
    bins = np.digitize(np.asarray(key, dtype=float), np.asarray(edges, dtype=float))
    pooled = fit_dispersion(outcome, mu)
    alphas = np.full(len(np.asarray(edges)) + 1, pooled)
    for number in range(len(alphas)):
        chosen = bins == number
        if chosen.sum() >= 200:
            alphas[number] = fit_dispersion(outcome[chosen], mu[chosen])
    return alphas


def dispersion_for(key: ArrayLike, edges: ArrayLike, alphas: ArrayLike) -> FloatArray:
    """Each row's ``alpha`` from its bin of ``key`` (a missing key gets the middle bin's)."""
    values = np.asarray(key, dtype=float)
    table = np.asarray(alphas, dtype=float)
    bins = np.digitize(np.where(np.isnan(values), np.nanmedian(values), values), np.asarray(edges))
    return np.asarray(table[bins])


def rps(
    y: ArrayLike, mean: ArrayLike, alpha: ArrayLike, cap: int, zero: ArrayLike | None = None
) -> FloatArray:
    """Each row's discrete CRPS: ``sum over k < cap of (F(k) - 1[y <= k]) ** 2``.

    ``cap`` is above any count that can happen (more than the stat's record), so the sum is
    complete. At a single threshold this is the Brier score of "stat <= k". ``zero`` adds a
    share of extra zeros (:func:`zero_inflated_cdf`).
    """
    outcome = np.asarray(y, dtype=float)
    mu, spread = _arrays(mean, alpha)
    share = _zero_share(zero, mu)
    thresholds = np.arange(cap, dtype=float)
    scores = np.empty(len(outcome))
    for start in range(0, len(outcome), RPS_CHUNK):
        rows = slice(start, start + RPS_CHUNK)
        part = share[rows, None]
        inner = cdf(thresholds[None, :], mu[rows, None] / (1.0 - part), spread[rows, None])
        probability = part + (1.0 - part) * inner
        happened = (thresholds[None, :] >= outcome[rows, None]).astype(float)
        scores[rows] = ((probability - happened) ** 2).sum(axis=1)
    return scores


def pit(
    y: ArrayLike, mean: ArrayLike, alpha: ArrayLike, seed: int = 0, zero: ArrayLike | None = None
) -> FloatArray:
    """Randomised probability integral transform: uniform on [0, 1] if the distribution is right."""
    outcome = np.asarray(y, dtype=float)
    upper = cdf(outcome, mean, alpha, zero)
    lower = cdf(outcome - 1, mean, alpha, zero)
    draws = np.random.default_rng(seed).uniform(size=len(outcome))
    return np.asarray(lower + draws * (upper - lower))


def interval_coverage(
    y: ArrayLike, mean: ArrayLike, alpha: ArrayLike, level: float, zero: ArrayLike | None = None
) -> tuple[float, float]:
    """(observed share inside the central ``level`` interval, the share the model expects).

    The interval runs from the lower to the upper quantile; a count distribution puts a little
    more than ``level`` inside, which is why the expected share is reported too.
    """
    outcome = np.asarray(y, dtype=float)
    tail = (1.0 - level) / 2.0
    low, high = quantile(tail, mean, alpha, zero), quantile(1.0 - tail, mean, alpha, zero)
    observed = float(np.mean((outcome >= low) & (outcome <= high)))
    expected = float(np.mean(cdf(high, mean, alpha, zero) - cdf(low - 1, mean, alpha, zero)))
    return observed, expected
