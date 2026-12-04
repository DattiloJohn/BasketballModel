"""Betting and market ideas (200-ideas report, sections J and K).

Ideas 180, 186, 191 and 195. Prices stay benchmarks and backtest prices: nothing here makes a
price a model input (README §4). Prices are American odds, converted by
:func:`src.odds.odds_api_close.american_to_decimal`.

* **180** :func:`ladder_edges` and :func:`best_rungs`: the prop model priced against every
  alternate line a book offers (push-aware expected value per side).
* **186** :func:`market_move_regression`: what predicts the open→close move, fit leaving one
  season out (a diagnostic of the information the market adds, never an input).
* **191** :func:`kelly_fraction`, :func:`uncertainty_threshold`, :func:`bankroll_path` and
  :func:`simulate_bankroll`: fractional Kelly stakes, an edge threshold that grows with the
  prediction's uncertainty, and the bankroll over the bets in order or under simulation.
* **195** :func:`cap_game_exposure`, :func:`same_game_variance` and :func:`scale_to_variance`:
  stakes capped per game and the variance of correlated same-game bets.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Final

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike, NDArray
from scipy.special import logit
from sklearn.linear_model import Ridge

from src.modeling import prop_distributions as dist
from src.odds.odds_api_close import american_to_decimal

FloatArray = NDArray[np.float64]
SEED: Final[int] = 2026


# ---------------------------------------------------------------- 180: ladders
def ladder_edges(ladder: pd.DataFrame) -> pd.DataFrame:
    """Idea 180: each rung's win, push and loss chances and expected value per unit, per side.

    ``ladder``: one row per (player-game, book, line) with the model's ``mean``, ``alpha``,
    optional ``zero``, the ``line`` and American ``over_price`` and ``under_price`` (either may be
    missing when a book offers one side). A push returns the stake, so on a whole-number line the
    expected value is p_win × (decimal − 1) − p_lose.
    """
    zero = ladder["zero"].to_numpy(dtype=float) if "zero" in ladder else None
    mean, alpha = ladder["mean"].to_numpy(dtype=float), ladder["alpha"].to_numpy(dtype=float)
    line = ladder["line"].to_numpy(dtype=float)
    over = dist.p_over(mean, alpha, line, zero)
    under = dist.p_under(mean, alpha, line, zero)
    out = ladder.assign(p_over=over, p_under=under, p_push=1.0 - over - under)
    for side, win, lose in (("over", over, under), ("under", under, over)):
        decimal = american_to_decimal(ladder[f"{side}_price"].astype(float)).to_numpy()
        out[f"ev_{side}"] = win * (decimal - 1.0) - lose
    return out


def best_rungs(edges: pd.DataFrame, keys: Sequence[str], min_ev: float = 0.0) -> pd.DataFrame:
    """Idea 180: per player-game (``keys``), the single rung and side with the largest value.

    Only rungs whose expected value is at least ``min_ev`` are kept; one bet per player-game, so
    the ladder's rungs (strongly correlated) are never stacked.
    """
    long = pd.concat(
        [edges.assign(side=side, ev=edges[f"ev_{side}"]) for side in ("over", "under")],
        ignore_index=True,
    )
    long = long[long["ev"].notna() & (long["ev"] >= min_ev)]
    order = long.sort_values([*keys, "ev", "line"], ascending=[True] * len(keys) + [False, True])
    return order.groupby(list(keys), sort=False).head(1).reset_index(drop=True)


# ---------------------------------------------------------------- 186: the market's move
PROBABILITY_FLOOR: Final[float] = 1e-4


def market_move_regression(
    games: pd.DataFrame, columns: Sequence[str], l2: float = 1.0
) -> tuple[pd.DataFrame, pd.Series[float]]:
    """Idea 186: regress logit(close) − logit(open) on ``columns``, leaving one season out.

    ``games``: ``season``, ``open_probability``, ``close_probability`` (de-vigged home chances)
    and the candidate columns, all known before the open. Returns each season's out-of-season
    R² (a season never fits itself) and the standardised coefficients of the fit on every
    season. A column that predicts the move holds information the market adds after the open;
    it ranks research and never becomes a price input.
    """
    clipped = games[["open_probability", "close_probability"]].clip(
        PROBABILITY_FLOOR, 1 - PROBABILITY_FLOOR
    )
    move = logit(clipped["close_probability"]) - logit(clipped["open_probability"])
    x = games[list(columns)]

    def scaled(rows: pd.DataFrame, by: pd.DataFrame) -> pd.DataFrame:
        return (rows - by.mean()) / by.std(ddof=0).replace(0.0, 1.0)

    rows = []
    for season in sorted(games["season"].unique()):
        test = (games["season"] == season).to_numpy()
        model = Ridge(alpha=l2).fit(scaled(x[~test], x[~test]), move[~test])
        residual = move[test] - model.predict(scaled(x[test], x[~test]))
        baseline = move[test] - move[~test].mean()
        rows.append({"season": season, "games": int(test.sum()),
                     "r2": 1.0 - float((residual**2).sum() / (baseline**2).sum())})  # fmt: skip
    full = Ridge(alpha=l2).fit(scaled(x, x), move)
    coefficients = pd.Series(full.coef_, index=list(columns)).sort_values(
        key=np.abs, ascending=False
    )
    return pd.DataFrame(rows), coefficients


# ---------------------------------------------------------------- 191: staking
def kelly_fraction(
    probability: ArrayLike, decimal: ArrayLike, fraction: float = 0.25
) -> FloatArray:
    """Idea 191: ``fraction`` × the Kelly stake (p·b − (1 − p)) / b, b = decimal − 1; 0 if negative."""
    p, b = np.asarray(probability, dtype=float), np.asarray(decimal, dtype=float) - 1.0
    return np.asarray(fraction * np.clip((p * b - (1.0 - p)) / b, 0.0, None))


def uncertainty_threshold(sd: ArrayLike, base: float = 0.02, z: float = 1.0) -> FloatArray:
    """Idea 191: the edge a bet must clear, ``base`` + ``z`` × the prediction's standard deviation.

    ``sd`` can come from seed bags, bootstrap refits or the rating variance (idea 43).
    """
    return np.asarray(base + z * np.asarray(sd, dtype=float))


def bankroll_path(
    bets: pd.DataFrame, fraction: float = 0.25, cap: float = 0.05, day_cap: float = 0.25
) -> pd.DataFrame:
    """Idea 191: the bankroll (start 1) after each day of ``bets``, staked by fractional Kelly.

    ``bets``: ``game_date``, ``probability`` (the model's), American ``price`` and ``won`` (1, 0;
    0.5 is a push). Every bet of a day is staked from that day's opening bankroll, each stake at
    most ``cap`` of it and the day's stakes at most ``day_cap`` together (scaled down alike), so
    a day of many prop bets can never stake more than the bankroll. Returns one row per day with
    the bankroll and the day's stakes.
    """
    decimal = american_to_decimal(bets["price"].astype(float)).to_numpy()
    stake_share = np.minimum(kelly_fraction(bets["probability"], decimal, fraction), cap)
    day_total = pd.Series(stake_share).groupby(bets["game_date"].to_numpy()).transform("sum")
    total = day_total.to_numpy(dtype=float)
    stake_share = stake_share * np.where(total > day_cap, day_cap / np.maximum(total, 1e-12), 1.0)
    won = bets["won"].to_numpy(dtype=float)
    unit_return = np.where(won == 0.5, 0.0, won * (decimal - 1.0) - (1.0 - won))
    frame = pd.DataFrame(
        {"game_date": bets["game_date"].to_numpy(), "share": stake_share,
         "share_return": stake_share * unit_return}
    )  # fmt: skip
    days = frame.groupby("game_date", sort=True)[["share", "share_return"]].sum()
    bankroll = np.cumprod(1.0 + days["share_return"].to_numpy())
    return pd.DataFrame(
        {"game_date": days.index, "staked_share": days["share"].to_numpy(), "bankroll": bankroll}
    )


def simulate_bankroll(
    true_probability: ArrayLike,
    model_probability: ArrayLike,
    decimal: ArrayLike,
    fraction: float = 0.25,
    simulations: int = 2000,
    seed: int = SEED,
) -> pd.Series[float]:
    """Idea 191: the final bankroll's distribution over ``simulations`` seasons of these bets.

    Stakes follow the model's probability; outcomes are drawn from ``true_probability`` (the
    close's, or a blend), so the gap between them is what the simulation prices. Bets run one
    after another, each staked from the running bankroll. Returns the median, the 5th and 95th
    percentiles and the share of seasons that lost half the bankroll.
    """
    rng = np.random.default_rng(seed)
    d = np.asarray(decimal, dtype=float)
    share = kelly_fraction(model_probability, d, fraction)
    wins = rng.random((simulations, len(d))) < np.asarray(true_probability, dtype=float)
    growth = np.where(wins, 1.0 + share * (d - 1.0), 1.0 - share)
    final = np.prod(growth, axis=1)
    return pd.Series(
        {"median": float(np.median(final)), "p05": float(np.quantile(final, 0.05)),
         "p95": float(np.quantile(final, 0.95)), "lost_half": float((final < 0.5).mean())}
    )  # fmt: skip


# ---------------------------------------------------------------- 195: same-game exposure
def cap_game_exposure(bets: pd.DataFrame, game: str = "game_id", cap: float = 0.05) -> FloatArray:
    """Idea 195: each bet's ``stake`` scaled down so a game's stakes sum to at most ``cap``."""
    total = bets.groupby(game)["stake"].transform("sum").to_numpy(dtype=float)
    stake = bets["stake"].to_numpy(dtype=float)
    scale = np.where(total > cap, cap / np.where(total > 0, total, 1.0), 1.0)
    return np.asarray(stake * scale)


def same_game_variance(
    stakes: ArrayLike, decimal: ArrayLike, probability: ArrayLike, correlation: ArrayLike
) -> float:
    """Idea 195: the variance of one game's total profit, its bets' outcomes correlated.

    A bet's profit is stake × (decimal − 1) on a win and −stake on a loss, so its standard
    deviation is stake × decimal × sqrt(p (1 − p)). ``correlation`` is the outcomes' correlation
    matrix (from the possession simulation, idea 166, or from settled history).
    """
    s, d = np.asarray(stakes, dtype=float), np.asarray(decimal, dtype=float)
    p = np.asarray(probability, dtype=float)
    sd = s * d * np.sqrt(p * (1.0 - p))
    return float(sd @ np.asarray(correlation, dtype=float) @ sd)


def scale_to_variance(
    stakes: ArrayLike, decimal: ArrayLike, probability: ArrayLike, correlation: ArrayLike
) -> FloatArray:
    """Idea 195: stakes rescaled so the game's variance equals what independent bets would give.

    The stakes shrink when the outcomes are positively correlated (an over on a player and his
    team's total), keeping the risk the staking rule assumed; an identity ``correlation`` leaves
    them as they are.
    """
    s = np.asarray(stakes, dtype=float)
    assumed = same_game_variance(s, decimal, probability, np.eye(len(s)))
    actual = same_game_variance(s, decimal, probability, correlation)
    return np.asarray(s * np.sqrt(assumed / actual)) if actual > 0 else s
