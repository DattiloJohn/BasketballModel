"""Backtest the prop models against the closing line: flat bets on the over or the under.

The closing consensus (``platinum.player_prop_lines``, 2023-24 to 2025-26) is a benchmark and a
price, never a model input. For each priced, played player-market the model's P(over the line) is
compared with the book's price at the close:

* ``over`` edge = P(over) - 1 / over decimal odds; ``under`` edge = P(under) - 1 / under odds,
  with P(over) and P(under) renormalised without a push (every line seen is a half point);
* a bet is placed on the side with the larger edge when it exceeds the setting's edge, one unit
  flat, at the **median** price across the books at the line (the primary price) or at the **best**
  price (shown as a secondary result: shopping seven books overstates what one account earns);
* the bet wins ``decimal - 1`` and loses 1; a push is refunded.

Bets are placed at the close only: the historical availability is who appeared (known by the
close), so betting an earlier snapshot would give the model information the market lacked.

The honest test is :func:`choose_then_bet`: choose the (side, edge) on season N-1 and bet it in
season N, so nothing is tuned on the season it is judged on. Standard errors resample calendar days,
because the bets of one night are correlated.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Final, Literal

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict

from src.modeling.calibration_metrics import calendar_day_codes

Side = Literal["over", "under", "both"]
Price = Literal["median", "best"]

BET_SEASONS: Final[tuple[int, ...]] = (2024, 2025)
EDGES: Final[tuple[float, ...]] = tuple(round(0.01 * step, 2) for step in range(0, 11))
"""The pre-registered edge grid: 0 to 10 percentage points."""
SIDES: Final[tuple[Side, ...]] = ("over", "under", "both")
MIN_BETS: Final[int] = 200
N_RESAMPLES: Final[int] = 1000


def american_to_decimal(price: pd.Series[float]) -> pd.Series[float]:
    """American odds to decimal odds."""
    positive = 1.0 + price / 100.0
    negative = 1.0 + 100.0 / price.abs()
    return pd.Series(np.where(price > 0, positive, negative), index=price.index)


def with_prices(games: pd.DataFrame, price: Price = "median") -> pd.DataFrame:
    """Add ``over_decimal`` and ``under_decimal`` at the chosen price basis."""
    if price == "best":
        over = american_to_decimal(games["best_over_american"].astype(float))
        under = american_to_decimal(games["best_under_american"].astype(float))
    else:
        over = games["median_over_decimal"].astype(float)
        under = games["median_under_decimal"].astype(float)
    return games.assign(over_decimal=over, under_decimal=under)


def value_bets(
    games: pd.DataFrame, edge: float, side: Side, price: Price = "median"
) -> pd.DataFrame:
    """The bets a setting places on ``games`` (``with_book`` rows), with their profit per unit."""
    priced = with_prices(games, price)
    p_over = priced["model_p_over"]
    over_edge = p_over - 1.0 / priced["over_decimal"]
    under_edge = (1.0 - p_over) - 1.0 / priced["under_decimal"]
    if side == "over":
        bet_over = np.ones(len(priced), dtype=bool)
        used = over_edge.to_numpy()
    elif side == "under":
        bet_over = np.zeros(len(priced), dtype=bool)
        used = under_edge.to_numpy()
    else:
        bet_over = (over_edge >= under_edge).to_numpy()
        used = np.where(bet_over, over_edge.to_numpy(), under_edge.to_numpy())
    chosen = used > edge
    bets = priced[chosen].copy()
    bets["bet_over"] = bet_over[chosen]
    bets["edge"] = used[chosen]
    won = np.where(bets["bet_over"], bets["outcome"] == "over", bets["outcome"] == "under")
    pushed = bets["outcome"] == "push"
    decimal = np.where(bets["bet_over"], bets["over_decimal"], bets["under_decimal"])
    bets["profit"] = np.where(pushed, 0.0, np.where(won, decimal - 1.0, -1.0))
    bets["won"] = won
    return bets


class BetResult(BaseModel):
    """One setting's bets over a set of games."""

    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")

    side: str
    edge: float
    bets: int
    win_pct: float
    roi_pct: float
    roi_low: float
    roi_high: float
    """95% interval of the ROI, resampling calendar days."""


def roi_interval(
    bets: pd.DataFrame, n_resamples: int = N_RESAMPLES, seed: int = 0
) -> tuple[float, float]:
    """The 95% bootstrap interval of the ROI (percent), resampling whole calendar days."""
    if bets.empty:
        return float("nan"), float("nan")
    codes = calendar_day_codes(bets["game_date"])
    sums = np.bincount(codes, weights=bets["profit"].to_numpy(dtype=float))
    counts = np.bincount(codes).astype(float)
    draws = np.random.default_rng(seed).integers(0, len(sums), size=(n_resamples, len(sums)))
    resampled = 100.0 * sums[draws].sum(axis=1) / counts[draws].sum(axis=1)
    return float(np.quantile(resampled, 0.025)), float(np.quantile(resampled, 0.975))


def bet_result(bets: pd.DataFrame, side: str, edge: float) -> BetResult:
    """Summarise ``bets`` (the output of :func:`value_bets`)."""
    if bets.empty:
        nan = float("nan")
        return BetResult(
            side=side, edge=edge, bets=0, win_pct=nan, roi_pct=nan, roi_low=nan, roi_high=nan
        )
    low, high = roi_interval(bets)
    return BetResult(
        side=side,
        edge=edge,
        bets=len(bets),
        win_pct=100.0 * float(bets["won"].mean()),
        roi_pct=100.0 * float(bets["profit"].mean()),
        roi_low=low,
        roi_high=high,
    )


def value_bet_table(
    games: pd.DataFrame, edges: Sequence[float] = EDGES, price: Price = "median"
) -> pd.DataFrame:
    """Bets, win rate and ROI for every side and edge on ``games``."""
    rows = [
        bet_result(value_bets(games, edge, side, price), side, edge).model_dump()
        for side in SIDES
        for edge in edges
    ]
    return pd.DataFrame(rows)


class ChosenThenBet(BaseModel):
    """The honest test for one season: the setting chosen on the previous season, then bet."""

    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")

    season: int
    chosen_side: str | None
    chosen_edge: float | None
    chosen_roi_pct: float | None
    """ROI on the season it was chosen on."""
    result: BetResult | None


def choose_then_bet(
    bettable: dict[int, pd.DataFrame],
    bet_seasons: Sequence[int] = BET_SEASONS,
    edges: Sequence[float] = EDGES,
    price: Price = "median",
    min_bets: int = MIN_BETS,
) -> list[ChosenThenBet]:
    """Choose the best setting on season N-1 (at least ``min_bets`` bets, positive ROI) and bet N.

    With no setting that made money on N-1 nothing is carried forward and no bets are placed.
    """
    results = []
    for season in bet_seasons:
        earlier = value_bet_table(bettable[season - 1], edges, price)
        eligible = earlier[(earlier["bets"] >= min_bets) & (earlier["roi_pct"] > 0)]
        if eligible.empty:
            results.append(
                ChosenThenBet(
                    season=season,
                    chosen_side=None,
                    chosen_edge=None,
                    chosen_roi_pct=None,
                    result=None,
                )
            )
            continue
        best = eligible.sort_values(["roi_pct", "bets"], ascending=False).iloc[0]
        bets = value_bets(bettable[season], float(best["edge"]), str(best["side"]), price)  # type: ignore[arg-type]
        results.append(
            ChosenThenBet(
                season=season,
                chosen_side=str(best["side"]),
                chosen_edge=float(best["edge"]),
                chosen_roi_pct=float(best["roi_pct"]),
                result=bet_result(bets, str(best["side"]), float(best["edge"])),
            )
        )
    return results
