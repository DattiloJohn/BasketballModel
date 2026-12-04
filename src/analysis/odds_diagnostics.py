"""Ideas 184, 187, 188 and 189: diagnostics on the benchmark prices. Nothing becomes an input.

* :func:`devig` (188): four ways to strip the vig from a two-way price (multiplicative, additive,
  power, Shin), scored on moneyline book closes and on prop book lines
  (:func:`devig_scores`).
* :func:`favourite_longshot` (189): the consensus close's calibration by favourite band.
* :func:`off_consensus_lines` and :func:`off_consensus_prices` (187): bet a book whose prop line,
  or whose price at the consensus line, is off the consensus, at that book.
* :func:`line_value_by_hour` (184): does the line move toward a model between an hour before
  tip-off and the close?

Results: report §M3 and §M4.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path
from typing import Final

import duckdb
import numpy as np
import pandas as pd
from numpy.typing import NDArray
from scipy.optimize import brentq

from src.analysis.diagnostic_predictions import COMPACT_MODEL, load_walk_forward_table
from src.core.sql_helpers import SqlText
from src.modeling import win_model
from src.warehouse.warehouse import connect

FloatArray = NDArray[np.float64]

DEVIG_METHODS: Final[tuple[str, ...]] = ("multiplicative", "additive", "power", "shin")
POWER_BRACKET: Final[tuple[float, float]] = (0.5, 3.0)
SHIN_MAX: Final[float] = 0.4
"""The largest share of insider money Shin's z is searched up to."""
PROP_SAMPLE: Final[int] = 150_000
"""Prop book lines scored by the de-vig comparison (a fixed random sample, seed 0)."""
FAVOURITE_BANDS: Final[tuple[float, ...]] = (0.5, 0.6, 0.7, 0.8, 0.9, 1.0)
PRICE_THRESHOLDS: Final[tuple[float, ...]] = (0.03, 0.05)
"""How far a book's no-vig P(over) must be from the consensus to bet it (187; two were tried)."""
LEADS: Final[tuple[int, ...]] = (1, 2, 3, 6, 12, 24)
"""Hours before tip-off at which the line is compared with the close (184)."""
EDGE: Final[float] = 0.03
CLIP: Final[float] = 1e-6


# ---------------------------------------------------------------- 188: de-vig
def power_devig(home: float, away: float) -> float:
    """The power method: ``k`` with ``home**k + away**k = 1``; returns ``home**k``."""
    k = brentq(lambda k: home**k + away**k - 1, *POWER_BRACKET)
    return float(home**k)


def _shin_probability(q: float, z: float, booksum: float) -> float:
    return float((np.sqrt(z * z + 4 * (1 - z) * q * q / booksum) - z) / (2 * (1 - z)))


def shin_devig(home: float, away: float) -> float:
    """Shin's method: the insider share ``z`` at which both probabilities sum to 1."""
    booksum = home + away

    def excess(z: float) -> float:
        return sum(_shin_probability(q, z, booksum) for q in (home, away)) - 1

    z = brentq(excess, 0.0, SHIN_MAX) if excess(0.0) > 0 else 0.0
    return _shin_probability(home, z, booksum)


def devig(home: FloatArray, away: FloatArray) -> dict[str, FloatArray]:
    """No-vig P(first side) by each method, from the two implied probabilities (1 / decimal)."""
    total = home + away
    pairs = list(zip(home, away, strict=True))
    return {
        "multiplicative": home / total,
        "additive": home - (total - 1) / 2,
        "power": np.array([power_devig(h, a) for h, a in pairs]),
        "shin": np.array([shin_devig(h, a) for h, a in pairs]),
    }


def brier_and_log_loss(probability: FloatArray, outcome: FloatArray) -> tuple[float, float]:
    """The Brier score and the log loss."""
    p = np.clip(probability, CLIP, 1 - CLIP)
    log_loss = -(outcome * np.log(p) + (1 - outcome) * np.log(1 - p))
    return float(((p - outcome) ** 2).mean()), float(log_loss.mean())


def devig_scores(
    prices: pd.DataFrame, first: str, second: str, outcome: str, group: str | None = None
) -> pd.DataFrame:
    """Each method's Brier and log loss on every row, and on the consensus (mean per ``group``).

    Adds one column per method to ``prices`` (in place) so callers can reuse them.
    """
    methods = devig(prices[first].to_numpy(dtype=float), prices[second].to_numpy(dtype=float))
    y = prices[outcome].to_numpy(dtype=float)
    rows = []
    for name, probability in methods.items():
        prices[name] = probability
        brier, log_loss = brier_and_log_loss(probability, y)
        row = {"method": name, "brier": brier, "log_loss": log_loss,
               "mean_p": float(probability.mean())}  # fmt: skip
        if group is not None:
            consensus = prices.groupby(group).agg(p=(name, "mean"), y=(outcome, "first"))
            c_brier, c_log_loss = brier_and_log_loss(
                consensus["p"].to_numpy(dtype=float), consensus["y"].to_numpy(dtype=float)
            )
            row |= {"consensus_brier": c_brier, "consensus_log_loss": c_log_loss}
        rows.append(row)
    return pd.DataFrame(rows)


def moneyline_closes_sql() -> SqlText:
    """Every usable book close with the implied probabilities and the outcome."""
    return SqlText("""
        SELECT c.game_id, c.bookmaker_key, 1 / c.home_dec AS qh, 1 / c.away_dec AS qa,
               g.home_win::INT AS y, g.season
        FROM silver.odds_api_close_h2h c JOIN silver.games g USING (game_id)
        WHERE c.usable ORDER BY c.game_id, c.bookmaker_key
    """)


# ---------------------------------------------------------------- 189: favourite-longshot
def favourite_longshot(
    consensus: pd.DataFrame, bands: Sequence[float] = FAVOURITE_BANDS
) -> pd.DataFrame:
    """The favourite's implied and actual win rate by band (``consensus``: ``p``, ``y``)."""
    favourite_p = np.maximum(consensus["p"], 1 - consensus["p"])
    favourite_won = np.where(consensus["p"] >= 0.5, consensus["y"], 1 - consensus["y"])
    frame = pd.DataFrame({"fav_p": favourite_p, "fav_won": favourite_won})
    table = frame.groupby(pd.cut(frame["fav_p"], list(bands)), observed=True).agg(
        games=("fav_won", "size"), implied=("fav_p", "mean"), actual=("fav_won", "mean")
    )
    table["actual_minus_implied"] = table["actual"] - table["implied"]
    table["se"] = np.sqrt(table["actual"] * (1 - table["actual"]) / table["games"])
    return table


# ---------------------------------------------------------------- 187: book vs consensus
def prop_lines_sql() -> SqlText:
    """Every book's prop line with the consensus line and price, for played, settled props."""
    return SqlText("""
        SELECT b.game_id, b.player_id, b.market_key, b.bookmaker_key, b.fallback, b.point,
               1 / b.over_decimal AS qo, 1 / b.under_decimal AS qu,
               b.over_decimal, b.under_decimal, l.consensus_line,
               l.p_over_novig AS cons_p_over, l.actual, l.season
        FROM silver.odds_api_player_prop_book_lines b
        JOIN platinum.player_prop_lines l USING (game_id, player_id, market_key)
        WHERE l.played AND l.actual IS NOT NULL AND b.over_decimal > 1 AND b.under_decimal > 1
    """)


def settled(props: pd.DataFrame) -> pd.DataFrame:
    """Drop pushes and add ``y`` (1 = the over won)."""
    kept = props[props["actual"] != props["point"]].reset_index(drop=True)
    return kept.assign(y=(kept["actual"] > kept["point"]).astype(int))


def profit(bets: pd.DataFrame, side: pd.Series[str]) -> FloatArray:
    """Profit per unit staked on ``side`` ('over' or 'under') at the book's decimal price."""
    over = np.where(bets["y"] == 1, bets["over_decimal"] - 1, -1.0)
    under = np.where(bets["y"] == 0, bets["under_decimal"] - 1, -1.0)
    return np.asarray(np.where(side == "over", over, under), dtype=float)


def roi(bets: pd.DataFrame, by: str | list[str]) -> pd.DataFrame:
    """Bets, ROI and its standard error (percent) by ``by``."""
    table = bets.groupby(by).agg(
        bets=("profit", "size"), roi=("profit", "mean"), sd=("profit", "std")
    )
    table["se"] = table["sd"] / np.sqrt(table["bets"])
    out = table.drop(columns="sd")
    out[["roi", "se"]] *= 100
    return out


def off_consensus_lines(props: pd.DataFrame) -> pd.DataFrame:
    """Bets where a book's line is off the consensus: a higher line takes the under."""
    side = np.where(
        props["point"] > props["consensus_line"], "under",
        np.where(props["point"] < props["consensus_line"], "over", "same"),
    )  # fmt: skip
    off = side != "same"
    bets: pd.DataFrame = props[off].assign(side=side[off])
    out: pd.DataFrame = bets.assign(profit=profit(bets, bets["side"]))
    return out


def off_consensus_prices(props: pd.DataFrame, threshold: float) -> pd.DataFrame:
    """Bets at the consensus line where the book's no-vig P(over) is off by over ``threshold``.

    The book thinking the over less likely than the consensus makes the over cheap there.
    """
    same = props[props["point"] == props["consensus_line"]]
    delta = same["qo"] / (same["qo"] + same["qu"]) - same["cons_p_over"]
    bets = same[delta.abs() > threshold].assign(delta=delta)
    bets = bets.assign(side=np.where(bets["delta"] < 0, "over", "under"))
    out: pd.DataFrame = bets.assign(profit=profit(bets, bets["side"]))
    return out


# ---------------------------------------------------------------- 184: line value by hour
def hourly_market_sql() -> SqlText:
    """The median no-vig home price across books at each hourly snapshot before tip-off."""
    return SqlText("""
        WITH p AS (
          SELECT e.game_id, h.requested_ts, h.bookmaker_key,
                 max(CASE WHEN outcome_side = 'home' THEN price END) AS hp,
                 max(CASE WHEN outcome_side = 'away' THEN price END) AS ap,
                 any_value(e.tipoff_utc) AS tip
          FROM silver.odds_api_h2h_prices h
          JOIN silver.odds_api_event_games e ON e.event_id = h.event_id AND e.role = 'primary'
          WHERE h.copy_no = 0 AND h.requested_ts < e.tipoff_utc AND NOT e.home_away_swapped
          GROUP BY ALL
        ), d AS (
          SELECT *, CASE WHEN hp > 0 THEN 1 + hp / 100 ELSE 1 + 100 / -hp END AS hd,
                    CASE WHEN ap > 0 THEN 1 + ap / 100 ELSE 1 + 100 / -ap END AS ad
          FROM p WHERE hp IS NOT NULL AND ap IS NOT NULL
        )
        SELECT game_id, requested_ts, round(epoch(tip - requested_ts) / 3600) AS lead_h,
               median((1 / hd) / (1 / hd + 1 / ad)) AS p_mkt, count(*) AS books
        FROM d GROUP BY ALL ORDER BY game_id, requested_ts
    """)


def close_sql() -> SqlText:
    """Each game's no-vig consensus close."""
    return SqlText(
        "SELECT game_id, close_home_prob_novig AS p_close FROM platinum.game_odds WHERE has_close"
    )


def line_move(games: pd.DataFrame, model: str) -> dict[str, float]:
    """Slope of (close - market) on (model - market), and the share of big edges it moved toward.

    A slope of 0 means the market learns nothing later that agrees with the model.
    """
    edge = games[model] - games["p_mkt"]
    move = games["p_close"] - games["p_mkt"]
    big = edge.abs() > EDGE
    return {
        "slope": float(np.polyfit(edge, move, 1)[0]),
        "toward_share": float((np.sign(move[big]) == np.sign(edge[big])).mean()),
        "big_edges": float(big.sum()),
    }


def line_value_by_hour(
    hourly: pd.DataFrame, models: Sequence[str], leads: Sequence[int] = LEADS
) -> pd.DataFrame:
    """Idea 184 per lead: the market's and the close's Brier, and each model's line move.

    ``hourly`` holds ``lead_h``, ``p_mkt``, ``p_close``, ``label`` and one column per model.
    """
    rows = []
    for lead, games in hourly[hourly["lead_h"].isin(leads)].groupby("lead_h"):
        row: dict[str, float] = {
            "lead_h": float(str(lead)),
            "games": float(len(games)),
            "market_brier": float(((games["p_mkt"] - games["label"]) ** 2).mean()),
            "close_brier": float(((games["p_close"] - games["label"]) ** 2).mean()),
            "mean_abs_move_to_close": float((games["p_close"] - games["p_mkt"]).abs().mean()),
        }
        for model in models:
            row |= {f"{model}: {k}": v for k, v in line_move(games, model).items()}
        rows.append(row)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- loading and printing
LINE_VALUE_MODELS: Final[tuple[str, ...]] = (
    "elo_prob_home", COMPACT_MODEL, win_model.ADOPTED_MODEL
)  # fmt: skip


def load_hourly(connection: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    """Hourly market prices joined to the close and the walk-forward predictions."""
    table = load_walk_forward_table(connection)
    keep = ["game_id", "label", *LINE_VALUE_MODELS]
    return (
        connection.execute(hourly_market_sql()).df()
        .merge(connection.execute(close_sql()).df(), on="game_id")
        .merge(table[keep], on="game_id")
    )  # fmt: skip


def price_report(connection: duckdb.DuckDBPyConnection) -> dict[str, pd.DataFrame]:
    """Ideas 187, 188 and 189 (they read only the odds tables)."""
    closes = connection.execute(moneyline_closes_sql()).df()
    tables = {"devig_moneyline": devig_scores(closes, "qh", "qa", "y", group="game_id")}
    consensus = closes.groupby("game_id").agg(p=("multiplicative", "mean"), y=("y", "first"))
    tables["favourite_longshot"] = favourite_longshot(consensus)
    props = settled(connection.execute(prop_lines_sql()).df())
    sample = props.sample(n=min(len(props), PROP_SAMPLE), random_state=0).reset_index(drop=True)
    tables["devig_props"] = devig_scores(sample, "qo", "qu", "y")
    lines = off_consensus_lines(props)
    tables["off_line_by_season"] = roi(lines, "season")
    tables["off_line_by_book"] = roi(lines, ["bookmaker_key", "market_key"])
    for threshold in PRICE_THRESHOLDS:
        prices = off_consensus_prices(props, threshold)
        for key in ("season", "fallback", "side", "market_key", "bookmaker_key"):
            tables[f"off_price_{threshold:g}_by_{key}"] = roi(prices, key)
    return tables


def main(argv: list[str] | None = None) -> int:
    """Print every table; ``--out`` also writes each as CSV. ``--no-hourly`` skips 184."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, help="write one CSV per table to this folder")
    parser.add_argument("--no-hourly", action="store_true", help="skip 184 (needs predictions)")
    args = parser.parse_args(argv)
    with connect(read_only=True) as connection:
        tables = price_report(connection)
        if not args.no_hourly:
            tables["line_value_by_hour"] = line_value_by_hour(
                load_hourly(connection), LINE_VALUE_MODELS
            )
    pd.set_option("display.width", 200)
    for name, table in tables.items():
        print(f"\n{name}\n{table.round(5).to_string()}")
        if args.out:
            table.to_csv(args.out / f"{name}.csv")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
