"""Season out-of-sample predictions and a value-bet backtest against the closing moneyline.

BaseballModel's backtest, on NBA games. Every season is predicted by the adopted model fit on
every earlier season only (the walk-forward fold of :mod:`src.modeling.win_model`). Bets are
placed against the multi-book consensus closing line (``platinum.game_odds``, written by
:mod:`src.odds.odds_api_close`): for each game, the side whose model probability beats the
vig-included implied probability (``1 / decimal odds``) by more than ``min_edge``, a flat stake,
settled at the consensus decimal odds. A negative ROI means the model does not beat the vig.

Two readings, as in BaseballModel:

* :func:`value_bet_table` — every edge threshold on one season (or the seasons pooled), inside
  the probability band and over the full range. Looking at the best row of such a table after
  the fact is choosing on the results, so it is description, not evidence.
* :func:`choose_then_bet` — the honest test: the band and edge are chosen on season N−1 (from a
  grid fixed in advance, :func:`setting_grid`), then applied untouched to season N. A setting
  that lost on the choosing season is not carried forward (no bets).

The odds cover 2023-24 to 2025-26, so the honest test bets 2024-25 and 2025-26.

The same backtest runs on the model search's winner (:func:`search_winner_predictions`), refit
for each season on the earlier seasons only.

CLI
---
    python -m src.modeling.backtest
    python -m src.modeling.backtest --search-winner
    python -m src.modeling.backtest --candidate "availability+lineup14 C=0.01"
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Callable, Mapping, Sequence
from typing import Final

import duckdb
import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict

from src.modeling import model_search, win_model
from src.modeling.run_models import walk_forward_predictions
from src.warehouse.warehouse import connect

ODDS_COLUMNS: Final[list[str]] = [
    "game_id", "close_home_dec", "close_away_dec", "close_home_prob_novig", "close_n_books",
]  # fmt: skip
ODDS_SEASONS: Final[tuple[int, ...]] = (2023, 2024, 2025)
"""Seasons with closing lines in ``platinum.game_odds``."""
BET_SEASONS: Final[tuple[int, ...]] = (2024, 2025)
"""Seasons the honest test bets: each has a closing-line season before it to choose on."""


class BacktestSettings(BaseModel):
    """Stake, the calibrated probability band and the edge thresholds to report."""

    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")

    stake: float = 100.0
    band_low: float = 0.35
    band_high: float = 0.65
    """Home-win probability band where the model is trusted (its reliability curve lies on the
    diagonal there; README §7)."""
    min_edges: tuple[float, ...] = (0.0, 0.02, 0.04, 0.06, 0.08, 0.1)


class BacktestResultRow(BaseModel):
    """Outcome of betting every qualifying game at one edge threshold."""

    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")

    min_edge: float
    n_bets: int
    record: str
    """``wins-losses``."""
    win_pct: float
    profit: float
    roi_pct: float
    roi_se_pct: float
    """Standard error of the ROI (per-bet profits' standard deviation over the root of the bet
    count, as a % of stake): a ROI within about two of these of zero is not distinguishable from
    breaking even."""


# ---------------------------------------------------------------------------
# Predictions and odds
# ---------------------------------------------------------------------------
LINEUP_COMPARISON: Final[str] = "availability+lineup14 C=0.01"
"""The lineup14 family's best candidate on the availability inputs, backtested next to the adopted
model for comparison (README §7: not adopted, so it is description, never a choice)."""
PREVIOUS_COMPARISON: Final[str] = win_model.FAMILY_BASELINE
"""The model adopted before the all-columns model (``availability C=0.1``), backtested and logged
next to the adopted model for comparison."""
ALL_COLUMNS_COMPARISON: Final[str] = "all columns C=0.01"
"""The all-columns model adopted from 2026-11-04 to 2026-12-21 (every column in the research plan
at ``C=0.01``; README §7), kept for comparison."""
ALL_COLUMNS_LINEUP10_COMPARISON: Final[str] = "all columns lineup10 C=0.01"
"""The all-columns model with the lineup inputs over 10 games instead of 14 (best C as for 14),
backtested for comparison: no better than the 14-game model (README §7)."""
RAPM_COMPARISON: Final[str] = "availability+rapm C=0.01"
"""The previous model with the rotation's stint RAPM (family ``rapm``), backtested for comparison:
meets the rule against it on both season sets, not adopted (README §7, 2026-12-04)."""
ALL_COLUMNS_RAPM_COMPARISON: Final[str] = "all columns+rapm C=0.01"
"""The every-column model at ``C=0.01`` with the two RAPM columns, backtested for comparison: better
than it on 2012-2018, not confirmed on 2019-2025; not adopted (README §7, 2026-12-04)."""


def out_of_sample_predictions(
    connection: duckdb.DuckDBPyConnection,
    seasons: Sequence[int] = ODDS_SEASONS,
    candidate: str = win_model.ADOPTED_MODEL,
    use_cache: bool = False,
) -> pd.DataFrame:
    """A registered candidate's probability for every game of ``seasons``.

    ``candidate`` defaults to the adopted model. Each season is predicted by a model fit on
    earlier seasons only. ``use_cache`` reuses a saved run (:func:`win_model.predictions_for`).

    Returns:
        Columns ``game_id, game_date, season, home_win, p_home``.
    """
    frame = win_model.load_training_frame(connection)
    allowed = win_model.allowed_columns_of(connection)
    chosen = win_model.candidate(candidate)
    predictions = win_model.predictions_for(chosen, frame, allowed, seasons, use_cache)
    return predictions.rename(columns={"probability": "p_home", "label": "home_win"})[
        ["game_id", "game_date", "season", "home_win", "p_home"]
    ]


def search_winner_predictions(
    connection: duckdb.DuckDBPyConnection,
    result: model_search.ModelSearchResult,
    seasons: Sequence[int] = ODDS_SEASONS,
) -> pd.DataFrame:
    """The model search winner's probability for every game of ``seasons``, out of sample.

    The winner (:func:`model_search.winner_builder`: its tuned families, calibration, ensemble
    weights and shrinkage) is refit for each season on the earlier seasons only, on the same
    inputs as the search.

    Returns:
        Columns ``game_id, game_date, season, home_win, p_home``, like
        :func:`out_of_sample_predictions`.
    """
    frame = win_model.load_training_frame(connection)
    inputs = model_search.load_search_inputs()
    predictions = walk_forward_predictions(
        frame[list(inputs.features.columns)],
        frame[win_model.LABEL],
        frame["season"],
        model_search.winner_builder(result),
        seasons,
    )
    games = frame.loc[predictions.index, ["game_id", "game_date", "season"]]
    return games.assign(home_win=predictions["label"], p_home=predictions["probability"])[
        ["game_id", "game_date", "season", "home_win", "p_home"]
    ].reset_index(drop=True)


def load_game_odds(connection: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    """``platinum.game_odds`` as written by :mod:`src.odds.odds_api_close`."""
    return connection.execute("SELECT * FROM platinum.game_odds").df()


def bettable_games(predictions: pd.DataFrame, game_odds: pd.DataFrame) -> pd.DataFrame:
    """Predictions joined to their consensus closing odds (games without a close dropped).

    Raises:
        ValueError: If there are predictions but none of their games has a closing line.
    """
    with_close = game_odds[game_odds["has_close"]][ODDS_COLUMNS]
    games = predictions.merge(with_close, on="game_id", how="inner")
    if games.empty and not predictions.empty:
        raise ValueError(
            f"none of the {len(predictions)} predicted games has a closing line in "
            f"platinum.game_odds, which covers {ODDS_SEASONS[0]}-{ODDS_SEASONS[-1]}"
        )
    return games.reset_index(drop=True)


def in_probability_band(games: pd.DataFrame, settings: BacktestSettings) -> pd.Series[bool]:
    """Games whose predicted home-win probability lies in the band."""
    return (games["p_home"] >= settings.band_low) & (games["p_home"] <= settings.band_high)


# ---------------------------------------------------------------------------
# Betting rule
# ---------------------------------------------------------------------------
def bet_profits(
    games: pd.DataFrame, min_edge: float, stake: float, band: tuple[float, float] | None = None
) -> pd.Series[float]:
    """Each bet's profit (games not bet are left out).

    The side with the larger edge over its vig-included implied probability is bet when that
    edge exceeds ``min_edge``.
    """
    if band is not None:
        low, high = band
        games = games[(games["p_home"] >= low) & (games["p_home"] <= high)]
    home_edge = games["p_home"] - 1 / games["close_home_dec"]
    away_edge = (1 - games["p_home"]) - 1 / games["close_away_dec"]
    bet_home = (home_edge >= away_edge) & (home_edge > min_edge)
    bet_away = (away_edge > home_edge) & (away_edge > min_edge)
    home_profit = np.where(games["home_win"] == 1, (games["close_home_dec"] - 1) * stake, -stake)
    away_profit = np.where(games["home_win"] == 0, (games["close_away_dec"] - 1) * stake, -stake)
    profits = pd.Series(np.where(bet_home, home_profit, away_profit), index=games.index)
    return profits[bet_home | bet_away]


def value_bets(
    games: pd.DataFrame, min_edge: float, stake: float, band: tuple[float, float] | None = None
) -> BacktestResultRow:
    """The result of betting ``games`` at one edge threshold (see :func:`bet_profits`)."""
    profits = bet_profits(games, min_edge, stake, band)
    bets = len(profits)
    wins = int((profits > 0).sum())
    total = float(profits.sum())
    spread = float(profits.std(ddof=1)) if bets > 1 else 0.0
    return BacktestResultRow(
        min_edge=min_edge,
        n_bets=bets,
        record=f"{wins}-{bets - wins}",
        win_pct=round(wins / bets, 3) if bets else 0.0,
        profit=round(total, 0),
        roi_pct=round(total / (bets * stake) * 100, 2) if bets else 0.0,
        roi_se_pct=round(spread / np.sqrt(bets) / stake * 100, 2) if bets > 1 else 0.0,
    )


BetsAtEdge = Callable[[pd.DataFrame, float, float, "tuple[float, float] | None"], BacktestResultRow]
"""A betting rule: ``(games, min_edge, stake, band) -> result``, e.g. :func:`value_bets`."""


def value_bet_table(
    games: pd.DataFrame, settings: BacktestSettings, use_band: bool = True
) -> pd.DataFrame:
    """:func:`value_bets` at every threshold in ``settings.min_edges``."""
    band = (settings.band_low, settings.band_high) if use_band else None
    rows = [value_bets(games, edge, settings.stake, band) for edge in settings.min_edges]
    return pd.DataFrame([row.model_dump() for row in rows])


def bet_all_home_roi_pct(games: pd.DataFrame, stake: float) -> float:
    """ROI (%) of betting every home team — the naive baseline."""
    profits = np.where(games["home_win"] == 1, (games["close_home_dec"] - 1) * stake, -stake)
    return float(profits.sum() / (len(games) * stake) * 100)


def brier_versus_market(games: pd.DataFrame) -> pd.DataFrame:
    """Per season and pooled: games, the model's Brier and the no-vig closing line's."""
    parts = pd.DataFrame(
        {
            "season": games["season"],
            "model_brier": (games["p_home"] - games["home_win"]) ** 2,
            "market_brier": (games["close_home_prob_novig"] - games["home_win"]) ** 2,
        }
    )
    table = parts.groupby("season").mean()
    table.loc["all"] = parts.drop(columns="season").mean()
    table.insert(0, "games", parts.groupby("season").size().reindex(table.index))
    table.loc["all", "games"] = len(parts)
    return table.round(5)


# ---------------------------------------------------------------------------
# Choose the betting setting on one season, bet the next
# ---------------------------------------------------------------------------
class BetSetting(BaseModel):
    """One betting setting: the band of the model's probability it is trusted in, and the edge."""

    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")

    band_low: float
    band_high: float
    min_edge: float

    def label(self) -> str:
        """``band 0.40-0.60, edge 0.03`` (``no band`` for the full range)."""
        band = (
            "no band"
            if (self.band_low, self.band_high) == (0.0, 1.0)
            else f"band {self.band_low:.2f}-{self.band_high:.2f}"
        )
        return f"{band}, edge {self.min_edge:.2f}"


CHOICE_BANDS: Final[tuple[tuple[float, float], ...]] = (
    (0.40, 0.60), (0.35, 0.65), (0.30, 0.70), (0.0, 1.0),
)  # fmt: skip
CHOICE_EDGES: Final[tuple[float, ...]] = (0.0, 0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.08, 0.1)
MIN_CHOICE_BETS: Final[int] = 100
"""A setting needs this many bets on the choosing season to be chosen: fewer is mostly noise."""


def setting_grid(
    bands: Sequence[tuple[float, float]] = CHOICE_BANDS,
    edges: Sequence[float] = CHOICE_EDGES,
) -> list[BetSetting]:
    """Every band crossed with every minimum edge (fixed in advance; BaseballModel's grid)."""
    return [
        BetSetting(band_low=low, band_high=high, min_edge=edge)
        for low, high in bands
        for edge in edges
    ]


def bets_at(
    games: pd.DataFrame, setting: BetSetting, rule: BetsAtEdge = value_bets, stake: float = 100.0
) -> BacktestResultRow:
    """The betting ``rule`` under one setting."""
    return rule(games, setting.min_edge, stake, (setting.band_low, setting.band_high))


def grid_results(
    games: pd.DataFrame,
    grid: Sequence[BetSetting],
    rule: BetsAtEdge = value_bets,
    stake: float = 100.0,
) -> pd.DataFrame:
    """Every setting's result on ``games``: ``setting`` plus the result fields."""
    return pd.DataFrame(
        [
            {"setting": setting.label(), **bets_at(games, setting, rule, stake).model_dump()}
            for setting in grid
        ]
    )


def choose_setting(
    games: pd.DataFrame,
    grid: Sequence[BetSetting],
    rule: BetsAtEdge = value_bets,
    stake: float = 100.0,
    min_bets: int = MIN_CHOICE_BETS,
) -> BetSetting | None:
    """The setting with the best ROI on ``games`` among those with ``min_bets`` bets or more.

    Returns ``None`` (bet nothing) when no such setting made money. Ties go to the earlier
    setting in ``grid``.
    """
    best: tuple[float, BetSetting] | None = None
    for setting in grid:
        result = bets_at(games, setting, rule, stake)
        if result.n_bets < min_bets:
            continue
        if best is None or result.roi_pct > best[0]:
            best = (result.roi_pct, setting)
    if best is None or best[0] <= 0:
        return None
    return best[1]


class ChosenBetResult(BaseModel):
    """A setting chosen on one season and its result on the next, untouched."""

    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")

    choose_season: int
    bet_season: int
    setting: str
    """The chosen setting's label, or ``no bets`` when none made money on the choosing season."""
    choose_bets: int
    choose_roi_pct: float
    bet_bets: int
    bet_record: str
    bet_profit: float
    bet_roi_pct: float
    bet_roi_se_pct: float


def choose_then_bet(
    bettable: Mapping[int, pd.DataFrame],
    bet_seasons: Sequence[int] = BET_SEASONS,
    rule: BetsAtEdge = value_bets,
    grid: Sequence[BetSetting] | None = None,
    stake: float = 100.0,
    min_bets: int = MIN_CHOICE_BETS,
) -> pd.DataFrame:
    """Choose the setting on season N−1, then bet season N with it; one row per bet season.

    Each season's games carry out-of-sample predictions (fit on the seasons before it), so the
    bet season's results never inform its setting.

    Raises:
        ValueError: If a bet season or the season before it has no bettable games.
    """
    settings = grid if grid is not None else setting_grid()
    rows: list[ChosenBetResult] = []
    for season in bet_seasons:
        choose = season - 1
        if choose not in bettable or season not in bettable:
            raise ValueError(f"betting {season} needs bettable games for {choose} and {season}")
        chosen = choose_setting(bettable[choose], settings, rule, stake, min_bets)
        if chosen is None:
            rows.append(
                ChosenBetResult(
                    choose_season=choose,
                    bet_season=season,
                    setting="no bets",
                    choose_bets=0,
                    choose_roi_pct=0.0,
                    bet_bets=0,
                    bet_record="0-0",
                    bet_profit=0.0,
                    bet_roi_pct=0.0,
                    bet_roi_se_pct=0.0,
                )
            )
            continue
        on_choose = bets_at(bettable[choose], chosen, rule, stake)
        on_bet = bets_at(bettable[season], chosen, rule, stake)
        rows.append(
            ChosenBetResult(
                choose_season=choose,
                bet_season=season,
                setting=chosen.label(),
                choose_bets=on_choose.n_bets,
                choose_roi_pct=on_choose.roi_pct,
                bet_bets=on_bet.n_bets,
                bet_record=on_bet.record,
                bet_profit=on_bet.profit,
                bet_roi_pct=on_bet.roi_pct,
                bet_roi_se_pct=on_bet.roi_se_pct,
            )
        )
    return pd.DataFrame([row.model_dump() for row in rows])


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def load_bettable(
    connection: duckdb.DuckDBPyConnection,
    seasons: Sequence[int] = ODDS_SEASONS,
    predictions: pd.DataFrame | None = None,
    use_cache: bool = False,
) -> dict[int, pd.DataFrame]:
    """Each season's bettable games, predicted out of sample.

    ``predictions`` (columns as :func:`out_of_sample_predictions`) replace the adopted model's,
    e.g. :func:`search_winner_predictions`.
    """
    if predictions is None:
        predictions = out_of_sample_predictions(connection, seasons, use_cache=use_cache)
    games = bettable_games(predictions, load_game_odds(connection))
    return {
        int(season): games[games["season"] == season].reset_index(drop=True)
        for season in sorted(games["season"].unique())
    }


def print_report(bettable: Mapping[int, pd.DataFrame], settings: BacktestSettings) -> None:
    """Print the model-vs-market Brier, the per-season and pooled tables and choose-then-bet."""
    pooled = pd.concat(bettable.values(), ignore_index=True)
    band = f"[{settings.band_low:.2f}, {settings.band_high:.2f}]"
    print("Brier on the bettable games (lower is better):")
    print(brier_versus_market(pooled).to_string())
    sections = [(f"{season}-{(season + 1) % 100:02d}", games) for season, games in bettable.items()]
    for label, games in [*sections, ("pooled", pooled)]:
        print(f"\n===== {label}: {len(games):,} games, value bets in band p_home {band} =====")
        print(value_bet_table(games, settings).to_string(index=False))
        print("----- full range, no band -----")
        print(value_bet_table(games, settings, use_band=False).to_string(index=False))
        print(
            f"baseline  bet every home team  ROI={bet_all_home_roi_pct(games, settings.stake):+.2f}%"
        )
    print("\n===== Choose on season N-1, bet season N (the honest test) =====")
    print(choose_then_bet(bettable).to_string(index=False))


def main(argv: list[str] | None = None) -> int:
    """Run the backtest on every season with closing lines."""
    parser = argparse.ArgumentParser(description="Value-bet backtest against the closing line")
    parser.add_argument(
        "--search-winner",
        action="store_true",
        help="bet the saved model search's winner (python -m src.modeling.model_search)",
    )
    parser.add_argument(
        "--candidate",
        help=f"bet a registered candidate instead of the adopted model (e.g. {LINEUP_COMPARISON!r})",
    )
    arguments = parser.parse_args(argv)
    predictions = None
    if arguments.candidate:
        print(f"model: {arguments.candidate}")
        with connect(read_only=True) as connection:
            predictions = out_of_sample_predictions(
                connection, candidate=arguments.candidate, use_cache=True
            )
    elif arguments.search_winner:
        inputs = model_search.load_search_inputs()
        result = model_search.load_search(inputs.features, inputs.labels)
        print(f"model: {result.best_model_name} (the model search's winner)")
        with connect(read_only=True) as connection:
            predictions = search_winner_predictions(connection, result)
    with connect(read_only=True) as connection:
        bettable = load_bettable(connection, predictions=predictions, use_cache=True)
    print_report(bettable, BacktestSettings())
    return 0


if __name__ == "__main__":
    sys.exit(main())
