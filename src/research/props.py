"""Player-prop ideas (200-ideas report, sections G-I).

Ideas 131, 149-151, 155, 163, 164, 166, 170, 172, 174 and 175.

Distributions follow :mod:`src.modeling.prop_distributions` (a mean, a dispersion ``alpha`` and
optionally a share of extra zeros); predictors follow ``prop_model``'s ``rows -> array``.

* **131** :func:`overtime_probability`: P(a tie after regulation) from the projected margin.
* **149** :class:`Archetypes` and :func:`allowed_by_archetype`: players clustered by their rate
  profile; what each defence allowed each archetype in earlier games.
* **150** :func:`player_opponent_embeddings`: a low-rank player × opponent residual factorisation.
* **151** :func:`situational_effect`: a player's own back-to-back or home effect, shrunk.
* **155** :func:`development_slope`: the within-season trend of a young player's rate.
* **163** :class:`CountClassifier`: a multiclass booster over counts (a direct CDF).
* **164** :func:`com_poisson_cdf`: a Conway-Maxwell-Poisson with the predicted mean.
* **166** :func:`simulate_possessions`: a possession-level game simulation of every player's
  points, rebounds and assists together.
* **170** :func:`fit_minutes_regimes` and :func:`regime_mixture_cdf`: limited, normal and extended
  minutes as a mixture.
* **172** :func:`threshold_weighted_rps`: the CRPS weighted around the line.
* **174** :class:`OffsetPoissonBooster`: a Poisson booster with a log expected-minutes offset and
  monotone constraints.
* **175** :class:`PerMinuteBooster`: the per-minute rate as the target, weighted by minutes.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Final

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier, LGBMRegressor
from numpy.typing import ArrayLike, NDArray
from scipy.special import gammaln
from scipy.stats import norm
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

from src.modeling import prop_distributions as dist
from src.research.team_ratings import StyleClash

FloatArray = NDArray[np.float64]
SEED: Final[int] = 2026


# ---------------------------------------------------------------- 131: overtime
MARGIN_SD: Final[float] = 12.5
"""Spread of the final margin around a good pre-game projection (points)."""
OVERTIME_MINUTES: Final[float] = 5.0


def overtime_probability(margin: ArrayLike, sd: float = MARGIN_SD) -> FloatArray:
    """Idea 131: P(the regulation margin is 0), the normal mass within half a point of 0."""
    mu = np.asarray(margin, dtype=float)
    return np.asarray(norm.cdf((0.5 - mu) / sd) - norm.cdf((-0.5 - mu) / sd))


def overtime_minutes(exp_min: ArrayLike, margin: ArrayLike, sd: float = MARGIN_SD) -> FloatArray:
    """Idea 131: expected extra minutes, P(overtime) × 5 × his share of the 48 minutes.

    One overtime is assumed (a second is rare); add it to ``exp_min`` for the count's mean.
    """
    share = np.asarray(exp_min, dtype=float) / 48.0
    return overtime_probability(margin, sd) * OVERTIME_MINUTES * share


# ---------------------------------------------------------------- 149: archetypes
class Archetypes:
    """Idea 149: k-means clusters of players' standardised per-36 profiles (training seasons)."""

    def __init__(self, columns: Sequence[str], clusters: int = 8) -> None:
        """Store the profile columns and the number of archetypes."""
        self.columns, self.clusters = list(columns), clusters

    def fit(self, profiles: pd.DataFrame) -> Archetypes:
        """Fit the scaler and k-means on one row per player-season."""
        values = profiles[self.columns].fillna(profiles[self.columns].median())
        self.scaler = StandardScaler().fit(values)
        self.medians = values.median()
        self.model = KMeans(self.clusters, n_init=10, random_state=SEED)
        self.model.fit(self.scaler.transform(values))
        return self

    def predict(self, profiles: pd.DataFrame) -> NDArray[np.int64]:
        """Each row's archetype."""
        values = profiles[self.columns].fillna(self.medians)
        return np.asarray(self.model.predict(self.scaler.transform(values)), dtype=np.int64)


ALLOWED_SHRINK: Final[float] = 30.0
"""Player-games of prior (at 0 surprise) in each defence-archetype mean."""


def allowed_by_archetype(rows: pd.DataFrame, shrink: float = ALLOWED_SHRINK) -> pd.Series[float]:
    """Idea 149: what the opponent allowed this archetype above its players' projections.

    ``rows``: player-games with ``opponent_team_id``, ``season``, ``game_date``, ``game_id``,
    ``archetype`` and ``surprise`` (actual minus projection). Each row reads the same defence's
    earlier games against the archetype this season, shrunk toward 0; tonight never enters.
    """
    ordered = rows.sort_values(["game_date", "game_id"])
    keys = [ordered["opponent_team_id"], ordered["season"], ordered["archetype"]]
    by_date = ordered.groupby([*keys, ordered["game_date"]])["surprise"].agg(["sum", "count"])
    cumulative = by_date.groupby(level=[0, 1, 2]).cumsum() - by_date
    shrunk = cumulative["sum"] / (cumulative["count"] + shrink)
    index = pd.MultiIndex.from_arrays([*keys, ordered["game_date"]])
    values = shrunk.reindex(index).to_numpy()
    return pd.Series(values, index=ordered.index).reindex(rows.index)


# ---------------------------------------------------------------- 150: embeddings
def player_opponent_embeddings(train: pd.DataFrame, rank: int = 2, l2: float = 50.0) -> StyleClash:
    """Idea 150: residual ≈ u_player · v_opponent, fit on training rows only.

    ``train``: ``player_id``, ``opponent_team_id`` and ``residual`` (actual minus projection,
    per 36 minutes is steadier). Predict with ``.predict(rows.rename(...))`` as below.
    """
    renamed = train.rename(
        columns={"player_id": "home_team_id", "opponent_team_id": "away_team_id"}
    )
    return StyleClash(rank=rank, l2=l2).fit(renamed)


def embedding_residual(model: StyleClash, rows: pd.DataFrame) -> FloatArray:
    """Idea 150: the factorised residual for each player-game (0 for an unseen player)."""
    renamed = rows.rename(columns={"player_id": "home_team_id", "opponent_team_id": "away_team_id"})
    return model.predict(renamed)


# ---------------------------------------------------------------- 151: situational effects
SITUATION_SHRINK: Final[float] = 40.0


def situational_effect(
    rows: pd.DataFrame, flag: str, shrink: float = SITUATION_SHRINK
) -> pd.Series[float]:
    """Idea 151: the player's mean residual when ``flag`` holds minus when it does not, shrunk.

    ``rows``: ``player_id``, ``game_date``, ``game_id``, ``residual`` and a 0/1 ``flag``
    (``back_to_back``, ``is_home``). Earlier games only, across seasons; each side's mean is
    shrunk toward 0 with ``shrink`` games.
    """
    ordered = rows.sort_values(["player_id", "game_date", "game_id"])
    on = ordered[flag].astype(bool)

    def earlier(values: pd.Series[float]) -> pd.Series[float]:
        return (
            values.groupby(ordered["player_id"]).transform(lambda s: s.shift(1).cumsum()).fillna(0)
        )

    residual = ordered["residual"]
    with_sum, with_n = earlier(residual.where(on, 0.0)), earlier(on.astype(float))
    without_sum, without_n = earlier(residual.where(~on, 0.0)), earlier((~on).astype(float))
    effect = with_sum / (with_n + shrink) - without_sum / (without_n + shrink)
    return effect.reindex(rows.index)


# ---------------------------------------------------------------- 155: development
YOUNG_AGE: Final[float] = 24.0
SLOPE_WINDOW: Final[int] = 20


def development_slope(
    appearances: pd.DataFrame, stat: str, window: int = SLOPE_WINDOW
) -> pd.Series[float]:
    """Idea 155: the slope of his per-36 ``stat`` over his last ``window`` games this season.

    Per game, before tonight; 0 for players aged :data:`YOUNG_AGE` or more, and until three
    earlier games exist. ``appearances``: ``player_id``, ``season``, ``game_date``, ``game_id``,
    ``age``, ``min`` and ``stat``.
    """
    ordered = appearances.sort_values(["player_id", "game_date", "game_id"])
    rate = 36 * ordered[stat] / ordered["min"].where(ordered["min"] > 0)

    def slope(values: pd.Series[float]) -> pd.Series[float]:
        def fit(window_values: FloatArray) -> float:
            ok = np.isfinite(window_values)
            if ok.sum() < 3:
                return 0.0
            x = np.arange(len(window_values))[ok]
            return float(np.polyfit(x, window_values[ok], 1)[0])

        return values.shift(1).rolling(window, min_periods=1).apply(fit, raw=True).fillna(0.0)

    slopes = rate.groupby([ordered["player_id"], ordered["season"]]).transform(slope)
    slopes = slopes.where(ordered["age"] < YOUNG_AGE, 0.0)
    return slopes.reindex(appearances.index)


# ---------------------------------------------------------------- 163: direct CDF
class CountClassifier:
    """Idea 163: a multiclass booster over counts 0..``top`` (``top`` holds ``top`` and above).

    Its class probabilities are the predicted distribution, scored by the same ranked
    probability score as the negative binomial (:meth:`rps`).
    """

    def __init__(self, top: int = 40, trees: int = 200) -> None:
        """Store the largest class and the number of boosting rounds."""
        self.top, self.trees = top, trees

    def fit(self, x: pd.DataFrame, y: ArrayLike) -> CountClassifier:
        """Fit on capped counts."""
        labels = np.minimum(np.asarray(y, dtype=int), self.top)
        self.model = LGBMClassifier(n_estimators=self.trees, learning_rate=0.05, num_leaves=15,
                                    min_child_samples=50, verbose=-1, random_state=SEED)  # fmt: skip
        self.model.fit(x, labels)
        self.classes = np.asarray(self.model.classes_, dtype=int)
        return self

    def pmf(self, x: pd.DataFrame) -> FloatArray:
        """P(count = k) for k = 0..top (unseen classes get 0)."""
        out = np.zeros((len(x), self.top + 1))
        out[:, self.classes] = self.model.predict_proba(x)
        return out

    def rps(self, x: pd.DataFrame, y: ArrayLike) -> FloatArray:
        """The ranked probability score of each row (lower is better)."""
        cdf = np.cumsum(self.pmf(x), axis=1)
        observed = np.minimum(np.asarray(y, dtype=int), self.top)
        steps = (np.arange(self.top + 1)[None, :] >= observed[:, None]).astype(float)
        return np.asarray(((cdf - steps) ** 2).sum(axis=1))


# ---------------------------------------------------------------- 164: COM-Poisson
COM_TOP: Final[int] = 120


def _com_log_weights(log_lam: FloatArray, nu: float, top: int) -> FloatArray:
    k = np.arange(top + 1)
    return np.asarray(k[None, :] * log_lam[:, None] - nu * gammaln(k + 1)[None, :])


def com_poisson_pmf(mean: ArrayLike, nu: float, top: int = COM_TOP) -> FloatArray:
    """Idea 164: Conway-Maxwell-Poisson probabilities 0..``top`` with the given means.

    ν > 1 is under-dispersed (rebounds, assists can be), ν < 1 over-dispersed, ν = 1 Poisson.
    λ is found by bisection so the distribution's mean equals ``mean``.
    """
    target = np.atleast_1d(np.asarray(mean, dtype=float))
    low: FloatArray = np.full(len(target), -10.0)
    high: FloatArray = np.full(len(target), 10.0)
    k = np.arange(top + 1)
    for _ in range(60):
        middle = (low + high) / 2
        weights = _com_log_weights(middle, nu, top)
        p = np.exp(weights - weights.max(axis=1, keepdims=True))
        p /= p.sum(axis=1, keepdims=True)
        too_low = (p * k).sum(axis=1) < target
        low = np.asarray(np.where(too_low, middle, low), dtype=float)
        high = np.asarray(np.where(too_low, high, middle), dtype=float)
    weights = _com_log_weights((low + high) / 2, nu, top)
    p = np.exp(weights - weights.max(axis=1, keepdims=True))
    return np.asarray(p / p.sum(axis=1, keepdims=True))


def com_poisson_cdf(k: ArrayLike, mean: ArrayLike, nu: float) -> FloatArray:
    """Idea 164: P(stat ≤ k) per row."""
    cdf = np.cumsum(com_poisson_pmf(mean, nu), axis=1)
    index = np.clip(np.asarray(k, dtype=int), 0, COM_TOP)
    return np.asarray(np.take_along_axis(cdf, np.atleast_1d(index)[:, None], axis=1)[:, 0])


def fit_com_nu(
    y: ArrayLike, mean: ArrayLike, grid: Sequence[float] = (0.6, 0.8, 1.0, 1.2, 1.5)
) -> float:
    """Idea 164: the ν on ``grid`` with the highest likelihood at the given means."""
    observed = np.minimum(np.asarray(y, dtype=int), COM_TOP)
    scores = []
    for nu in grid:
        pmf = com_poisson_pmf(mean, nu)
        scores.append(
            float(np.log(np.clip(pmf[np.arange(len(observed)), observed], 1e-300, None)).sum())
        )
    return float(grid[int(np.argmax(scores))])


# ---------------------------------------------------------------- 166: possession simulation
@dataclass(frozen=True)
class SimulatedPlayer:
    """One player's per-possession tendencies on the floor (from earlier games)."""

    usage: float
    """Share of the team's shots he takes while playing (weights within the lineup)."""
    minutes: float
    two_pct: float
    three_rate: float
    three_pct: float
    assist_share: float
    rebound_share: float


def simulate_possessions(
    players: Sequence[SimulatedPlayer],
    possessions: float = 100.0,
    simulations: int = 2000,
    seed: int = SEED,
) -> FloatArray:
    """Idea 166: (simulations, players, 3) points, rebounds and assists from one team's game.

    Each possession one shot is taken by a player drawn by usage × his share of minutes; it goes
    in at his rate (a made two or three), a make is assisted with probability 0.6 by a teammate
    drawn by assist share (by nobody if no teammate has one), and a miss is rebounded by a player
    drawn by rebound share (offensive rebounds are not re-simulated). Free throws are left out.
    The counts come out jointly, so their correlation (PRA's) is built in.
    """
    rng = np.random.default_rng(seed)
    n = len(players)
    on_floor = np.array([p.minutes / 48.0 for p in players])
    shooter_p = np.array([p.usage for p in players]) * on_floor
    assist_p = np.array([p.assist_share for p in players]) * on_floor
    rebound_p = np.array([p.rebound_share for p in players]) * on_floor
    shooter_p, rebound_p = (v / v.sum() for v in (shooter_p, rebound_p))
    passer_cdf = np.cumsum(assist_p * (1.0 - np.eye(n)), axis=1)  # one row per shooter
    has_passer = passer_cdf[:, -1] > 0
    passer_cdf[has_passer] /= passer_cdf[has_passer, -1:]
    three_rate = np.array([p.three_rate for p in players])
    make = np.array([[p.two_pct, p.three_pct] for p in players])
    out = np.zeros((simulations, n, 3))
    counts = rng.poisson(possessions, simulations)
    for s in range(simulations):
        shooters = rng.choice(n, counts[s], p=shooter_p)
        threes = rng.random(counts[s]) < three_rate[shooters]
        made = rng.random(counts[s]) < make[shooters, threes.astype(int)]
        np.add.at(out[s, :, 0], shooters[made], np.where(threes[made], 3.0, 2.0))
        assisted = made & (rng.random(counts[s]) < 0.6) & has_passer[shooters]
        draws = rng.random(int(assisted.sum()))
        passers = (passer_cdf[shooters[assisted]] <= draws[:, None]).sum(axis=1)
        np.add.at(out[s, :, 2], passers, 1.0)
        rebounders = rng.choice(n, int((~made).sum()), p=rebound_p)
        np.add.at(out[s, :, 1], rebounders, 1.0)
    return out


# ---------------------------------------------------------------- 170: minutes regimes
@dataclass(frozen=True)
class MinutesRegimes:
    """Idea 170: each regime's share and its minutes as a ratio of expected minutes."""

    shares: tuple[float, float, float]
    ratios: tuple[float, float, float]


LIMITED: Final[float] = 0.6
EXTENDED: Final[float] = 1.2


def fit_minutes_regimes(min_actual: ArrayLike, exp_min: ArrayLike) -> MinutesRegimes:
    """Idea 170: split games into limited (< 0.6 × expected), normal and extended (> 1.2 ×).

    Fit on training rows; the shares and mean ratios define the mixture.
    """
    ratio = np.asarray(min_actual, dtype=float) / np.asarray(exp_min, dtype=float)
    regimes = [ratio < LIMITED, (ratio >= LIMITED) & (ratio <= EXTENDED), ratio > EXTENDED]
    shares = tuple(float(r.mean()) for r in regimes)
    ratios = tuple(float(ratio[r].mean()) if r.any() else 1.0 for r in regimes)
    return MinutesRegimes((shares[0], shares[1], shares[2]), (ratios[0], ratios[1], ratios[2]))


def regime_mixture_cdf(
    k: ArrayLike, mean: ArrayLike, alpha: ArrayLike, regimes: MinutesRegimes
) -> FloatArray:
    """Idea 170: P(stat ≤ k) as Σ share × NB(mean × ratio / mean ratio, alpha) over regimes.

    The ratios are rescaled to average 1 under the shares, so the mixture keeps ``mean``.
    """
    average = sum(s * r for s, r in zip(regimes.shares, regimes.ratios, strict=True))
    total = np.zeros(np.broadcast(np.asarray(k), np.asarray(mean)).shape)
    for share, ratio in zip(regimes.shares, regimes.ratios, strict=True):
        total += share * dist.cdf(k, np.asarray(mean, dtype=float) * ratio / average, alpha)
    return total


# ---------------------------------------------------------------- 172: threshold-weighted CRPS
LINE_WIDTH: Final[float] = 3.0


def threshold_weighted_rps(
    y: ArrayLike,
    mean: ArrayLike,
    alpha: ArrayLike,
    line: ArrayLike,
    width: float = LINE_WIDTH,
    zero: ArrayLike | None = None,
    top: int = 80,
) -> FloatArray:
    """Idea 172: Σ_k w(k) (F(k) − 1{y ≤ k})², w a normal bump of ``width`` around the line.

    The weights sum to 1 per row, so the score is the CRPS where books set lines.
    """
    k = np.arange(top + 1)[None, :]
    line_arr = np.asarray(line, dtype=float)[:, None]
    weights = np.exp(-0.5 * ((k - line_arr) / width) ** 2)
    weights /= weights.sum(axis=1, keepdims=True)
    mean_arr = np.asarray(mean, dtype=float)[:, None]
    alpha_arr = np.asarray(alpha, dtype=float)[:, None]
    zero_arr = None if zero is None else np.asarray(zero, dtype=float)[:, None]
    cdf = dist.cdf(k, mean_arr, alpha_arr, zero_arr)
    observed = (np.asarray(y, dtype=float)[:, None] <= k).astype(float)
    return np.asarray((weights * (cdf - observed) ** 2).sum(axis=1))


# ---------------------------------------------------------------- 174, 175: boosters
class OffsetPoissonBooster:
    """Idea 174: a Poisson booster on log(expected minutes) as its offset, monotone where asked.

    The booster learns a per-minute rate; ``monotone`` maps columns to +1 / −1.
    """

    def __init__(self, minutes: str = "exp_min", monotone: Mapping[str, int] | None = None,
                 trees: int = 300) -> None:  # fmt: skip
        """Store the offset column, the constraints and the rounds."""
        self.minutes, self.monotone, self.trees = minutes, dict(monotone or {}), trees

    def _offset(self, x: pd.DataFrame) -> FloatArray:
        return np.asarray(np.log(x[self.minutes].clip(lower=1.0).to_numpy(dtype=float)))

    def fit(self, x: pd.DataFrame, y: ArrayLike) -> OffsetPoissonBooster:
        """Fit with the offset as the initial score."""
        self.columns = list(x.columns)
        constraints = [self.monotone.get(c, 0) for c in self.columns]
        self.model = LGBMRegressor(objective="poisson", n_estimators=self.trees,
                                   learning_rate=0.05, num_leaves=31, min_child_samples=50,
                                   monotone_constraints=constraints, verbose=-1,
                                   random_state=SEED)  # fmt: skip
        self.model.fit(x, np.asarray(y, dtype=float), init_score=self._offset(x))
        return self

    def predict(self, x: pd.DataFrame) -> FloatArray:
        """The predicted mean count: exp(offset + raw score)."""
        raw = np.asarray(self.model.predict(x[self.columns], raw_score=True), dtype=float)
        return np.asarray(np.exp(self._offset(x) + raw))


class PerMinuteBooster:
    """Idea 175: the target is the count per minute, each row weighted by its minutes.

    Fit on actual minutes and rate (``min_actual``), predict the rate times expected minutes, so
    the booster separates how much he plays from how much he produces while playing.
    """

    def __init__(self, trees: int = 300) -> None:
        """Store the rounds."""
        self.trees = trees

    def fit(self, x: pd.DataFrame, y: ArrayLike, minutes: ArrayLike) -> PerMinuteBooster:
        """Fit on rows with minutes above 0."""
        played = np.asarray(minutes, dtype=float)
        keep = played > 0
        rate = np.asarray(y, dtype=float)[keep] / played[keep]
        self.model = LGBMRegressor(n_estimators=self.trees, learning_rate=0.05, num_leaves=31,
                                   min_child_samples=50, verbose=-1, random_state=SEED)  # fmt: skip
        self.model.fit(x[keep], rate, sample_weight=played[keep])
        return self

    def predict(self, x: pd.DataFrame, exp_min: ArrayLike) -> FloatArray:
        """The predicted mean count: rate × expected minutes."""
        rate = np.clip(np.asarray(self.model.predict(x), dtype=float), 0.0, None)
        return np.asarray(rate * np.asarray(exp_min, dtype=float), dtype=float)
