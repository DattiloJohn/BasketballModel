"""Player ratings behind availability (200-ideas report, section B: ideas 31, 32, 38, 43, 45).

The availability rating (:mod:`src.features.player_availability`) is Game Score per 36 minutes
over 82 appearances, shrunk toward replacement. These are the alternatives the report lists:

* **31** :func:`kalman_rates`: per stat, a rate that decays with time and is updated after each
  appearance (DARKO's recipe): a Kalman filter per player whose state variance grows with the days
  between games and whose measurement noise falls with the minutes played.
* **32** :func:`aging_curve` and :func:`age_adjusted_prior`: the mean season-to-season change in
  rating by age (the delta method, minutes-weighted), applied to each player's prior.
* **38** :func:`star_power_strength`: team strength as Σ sign(v)·|v|^p, so p > 1 weights stars.
* **43** :func:`rating_variance` and :func:`team_rating_uncertainty`: the posterior variance of
  each shrunk rating, summed over the available rotation.
* **45** :func:`rolling_rating`: the same shrunk rolling rating on any per-game metric (PIE, the
  on-court net rating of ``bronze.nba_player_advanced``) in place of Game Score.

Every function reads earlier appearances only: a value for a game is the state *before* it.
"""

from __future__ import annotations

import itertools
from collections.abc import Mapping, Sequence
from typing import Final

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from src.features.player_availability import (
    RATING_APPEARANCES,
    REPLACEMENT_GAME_SCORE,
    SHRINK_MINUTES,
)

FloatArray = NDArray[np.float64]

ORDER: Final[list[str]] = ["player_id", "game_date", "game_id"]
"""The order a player's appearances were played in."""

# ---------------------------------------------------------------- 31: Kalman rates
PROCESS_VARIANCE_PER_DAY: Final[float] = 0.02
"""How much a per-36 rate's variance grows per day between appearances (tuned in a batch)."""
SEASON_BREAK_VARIANCE: Final[float] = 2.0
"""Extra variance added when a new season starts (summer changes)."""
MEASUREMENT_VARIANCE_36: Final[float] = 40.0
"""Variance of one appearance's per-36 rate over 36 minutes; a shorter game is noisier."""
PRIOR_VARIANCE: Final[float] = 10.0


def _kalman_one(
    rate: FloatArray,
    minutes: FloatArray,
    gap_days: FloatArray,
    new_season: NDArray[np.bool_],
    prior: float,
) -> tuple[FloatArray, FloatArray]:
    """One player's pre-game mean and variance for each appearance (in order)."""
    mean, variance = prior, PRIOR_VARIANCE
    means, variances = np.empty(len(rate)), np.empty(len(rate))
    for i in range(len(rate)):
        variance += PROCESS_VARIANCE_PER_DAY * gap_days[i] + SEASON_BREAK_VARIANCE * new_season[i]
        means[i], variances[i] = mean, variance
        if minutes[i] <= 0:
            continue
        noise = MEASUREMENT_VARIANCE_36 * 36.0 / minutes[i]
        gain = variance / (variance + noise)
        mean += gain * (rate[i] - mean)
        variance *= 1 - gain
    return means, variances


def kalman_rates(
    appearances: pd.DataFrame, stats: Sequence[str], priors: Mapping[str, float]
) -> pd.DataFrame:
    """Idea 31: each player's pre-game Kalman rate per 36 minutes, and its variance, per stat.

    ``appearances`` (``bronze.nba_player_game_log`` with ``silver.games``' date and season):
    ``player_id``, ``game_id``, ``game_date``, ``season``, ``min`` and each stat. ``priors``
    holds each stat's starting rate per 36 minutes, from earlier seasons only (required: a
    league rate taken over the frame would read later games into earlier ones).

    Returns:
        One row per appearance: the keys and ``{stat}_k36`` and ``{stat}_k36_var`` before it.
    """
    rows = appearances.sort_values(ORDER).reset_index(drop=True)
    minutes = rows["min"].to_numpy(dtype=float)
    dates = pd.to_datetime(rows["game_date"])
    same_player = rows["player_id"].eq(rows["player_id"].shift())
    gap = dates.diff().dt.days.where(same_player, 0).fillna(0).to_numpy(dtype=float)
    new_season = (same_player & rows["season"].ne(rows["season"].shift())).to_numpy()
    out = rows[["player_id", "game_id", "game_date"]].copy()
    starts = np.flatnonzero(~same_player.to_numpy())
    bounds = [*starts, len(rows)]
    for stat in stats:
        values = rows[stat].to_numpy(dtype=float)
        rate = np.divide(36.0 * values, minutes, out=np.zeros_like(values), where=minutes > 0)
        prior = priors[stat]
        means, variances = np.empty(len(rows)), np.empty(len(rows))
        for start, end in itertools.pairwise(bounds):
            m, v = _kalman_one(
                rate[start:end], minutes[start:end], gap[start:end], new_season[start:end], prior
            )
            means[start:end], variances[start:end] = m, v
        out[f"{stat}_k36"], out[f"{stat}_k36_var"] = means, variances
    return out


# ---------------------------------------------------------------- 32: aging curve
MIN_SEASON_MINUTES: Final[float] = 500.0
"""Minutes in both seasons for a player's change to count toward the curve."""


def aging_curve(player_seasons: pd.DataFrame, smooth: int = 3) -> pd.Series[float]:
    """Idea 32: the mean change in rating from age ``a`` to ``a + 1`` (the delta method).

    ``player_seasons``: ``player_id``, ``season``, ``age``, ``rating``, ``minutes``. Each pair of
    consecutive seasons with :data:`MIN_SEASON_MINUTES` in both counts, weighted by the harmonic
    mean of the two seasons' minutes; the curve is smoothed over ``smooth`` ages. Fit it on the
    training seasons only.
    """
    rows = player_seasons.sort_values(["player_id", "season"])
    following = rows.groupby("player_id").shift(-1)
    pair = (following["season"] == rows["season"] + 1) & (rows["minutes"] >= MIN_SEASON_MINUTES)
    pair &= following["minutes"] >= MIN_SEASON_MINUTES
    change = (following["rating"] - rows["rating"])[pair]
    weight = 2 / (1 / rows["minutes"][pair] + 1 / following["minutes"][pair])
    ages = rows["age"][pair].round().astype(int)
    frame = pd.DataFrame({"age": ages, "wc": change * weight, "w": weight})
    by_age = frame.groupby("age")[["wc", "w"]].sum()
    curve = (by_age["wc"] / by_age["w"]).sort_index()
    full = curve.reindex(range(int(curve.index.min()), int(curve.index.max()) + 1))
    smoothed: pd.Series[float] = (
        full.interpolate().rolling(smooth, center=True, min_periods=1).mean()
    )
    return smoothed


def age_adjusted_prior(
    rating: pd.Series[float], age: pd.Series[float], curve: pd.Series[float]
) -> pd.Series[float]:
    """A player's prior for next season: his rating plus the curve's change at his age.

    Ages outside the curve take its nearest end.
    """
    ages = age.round().clip(curve.index.min(), curve.index.max()).astype(int)
    return rating + curve.reindex(ages.to_numpy()).to_numpy()


# ---------------------------------------------------------------- 38: star nonlinearity
def star_power_strength(rotation: pd.DataFrame, power: float) -> pd.DataFrame:
    """Idea 38: available and missing strength as Σ sign(value)·|value|^power per team-game.

    ``rotation``: the rows of ``player_availability.rotation_rows_sql`` (``game_id``,
    ``team_id``, ``value``, ``available``). ``power`` 1 gives the adopted sums.
    """
    weighted = np.sign(rotation["value"]) * rotation["value"].abs() ** power
    frame = rotation[["game_id", "team_id"]].assign(
        available_power=weighted.where(rotation["available"], 0.0),
        missing_power=weighted.where(~rotation["available"].astype(bool), 0.0),
    )
    return frame.groupby(["game_id", "team_id"], as_index=False)[
        ["available_power", "missing_power"]
    ].sum()


# ---------------------------------------------------------------- 43: rating uncertainty
GAME_SCORE_VARIANCE_36: Final[float] = 30.0
"""Variance of one minute-weighted Game Score per 36 (about 5.5² over 36 minutes)."""


def rating_variance(window_minutes: pd.Series[float]) -> pd.Series[float]:
    """Idea 43: the variance of a shrunk rating with ``window_minutes`` minutes behind it.

    The rating is a minutes-weighted mean with :data:`SHRINK_MINUTES` minutes of prior, so its
    variance falls as 36 / (minutes + prior) of one 36-minute game's.
    """
    return GAME_SCORE_VARIANCE_36 * 36.0 / (window_minutes + SHRINK_MINUTES)


def team_rating_uncertainty(rotation: pd.DataFrame) -> pd.DataFrame:
    """Idea 43: Σ (exp_min / 48)² × rating variance over the available rotation, per team-game.

    ``rotation`` holds ``game_id``, ``team_id``, ``exp_min``, ``available`` and
    ``window_minutes`` (his minutes in the rating window).
    """
    contribution = (rotation["exp_min"] / 48.0) ** 2 * rating_variance(rotation["window_minutes"])
    frame = rotation[["game_id", "team_id"]].assign(
        strength_variance=contribution.where(rotation["available"], 0.0)
    )
    return frame.groupby(["game_id", "team_id"], as_index=False)[["strength_variance"]].sum()


# ---------------------------------------------------------------- 45: other rating metrics
PIE_REPLACEMENT: Final[float] = 0.07
"""PIE of a replacement-level player (the league average is 0.10 by construction)."""
NET_RATING_REPLACEMENT: Final[float] = -6.0
"""On-court net rating of a replacement-level player (points per 100 possessions)."""
GAME_SCORE_REPLACEMENT: Final[float] = REPLACEMENT_GAME_SCORE


def rolling_rating(
    appearances: pd.DataFrame,
    metric: str,
    replacement: float,
    window: int = RATING_APPEARANCES,
    shrink_minutes: float = SHRINK_MINUTES,
) -> pd.DataFrame:
    """Idea 45: a minutes-weighted rating of ``metric`` over the previous ``window`` appearances.

    ``appearances``: ``player_id``, ``game_id``, ``game_date``, ``min`` and ``metric`` (a
    per-game rate such as ``pie`` or ``net_rating`` from ``bronze.nba_player_advanced``). The
    rating is shrunk toward ``replacement`` with ``shrink_minutes`` minutes of prior, and a game
    sees only the appearances before it (``window_minutes`` is what it rests on, for idea 43).
    """
    rows = appearances.sort_values(ORDER).reset_index(drop=True)
    weighted = rows["min"] * rows[metric]
    by_player = rows["player_id"]

    def earlier(series: pd.Series[float]) -> pd.Series[float]:
        summed = series.groupby(by_player).transform(
            lambda s: s.shift(1).rolling(window, min_periods=1).sum()
        )
        return summed.fillna(0.0)

    weighted_sum, minutes = earlier(weighted), earlier(rows["min"].astype(float))
    rating = (weighted_sum + shrink_minutes * replacement) / (minutes + shrink_minutes)
    return rows[["player_id", "game_id", "game_date"]].assign(
        **{f"{metric}_rating": rating, "window_minutes": minutes}
    )
