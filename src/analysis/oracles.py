"""Idea 196: oracle upper bounds for the moneyline.

Each oracle is a deliberately leaky input added to a model's logit: a two-input logistic, fit
leave one season out, so the base is recalibrated the same way. The Brier change is the most
that class of information could add:

* **season strength**: each team's average margin over the whole season, tonight left out;
* **local strength**: its average margin over the :data:`WINDOW` games either side of tonight,
  tonight left out;
* **the close** (games with odds): the market's no-vig closing probability.

The oracles use results after tip-off on purpose: they are upper bounds, never inputs.
Results: report §M5.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path
from typing import Final

import duckdb
import numpy as np
import pandas as pd
from numpy.typing import ArrayLike, NDArray
from sklearn.linear_model import LogisticRegression

from src.analysis.diagnostic_predictions import COMPACT_MODEL, load_walk_forward_table
from src.core.sql_helpers import SqlText
from src.modeling import win_model
from src.warehouse.warehouse import connect

FloatArray = NDArray[np.float64]

WINDOW: Final[int] = 10
"""Games either side of tonight in the local strength oracle."""
BASES: Final[tuple[str, ...]] = (win_model.ADOPTED_MODEL, COMPACT_MODEL)
CLIP: Final[float] = 1e-4


def team_margins_sql() -> SqlText:
    """Every team game's final margin, in the order each team played."""
    return SqlText("""
        SELECT game_id, team_id, season, game_date, points_scored - points_allowed AS margin
        FROM silver.team_game ORDER BY team_id, game_date, game_id
    """)


def close_sql() -> SqlText:
    """Each game's no-vig consensus close (a benchmark)."""
    return SqlText(
        "SELECT game_id, close_home_prob_novig AS close FROM platinum.game_odds WHERE has_close"
    )


def leave_one_out_mean(margins: pd.Series[float]) -> pd.Series[float]:
    """The mean of the other games' margins (the whole group, tonight left out)."""
    return (margins.sum() - margins) / (len(margins) - 1)


def local_leave_one_out(margins: pd.Series[float], window: int = WINDOW) -> pd.Series[float]:
    """The mean margin over the ``window`` games either side, tonight left out."""
    rolling = margins.rolling(2 * window + 1, center=True, min_periods=1)
    return (rolling.sum() - margins) / (rolling.count() - 1)


def strength_oracles(team_games: pd.DataFrame) -> pd.DataFrame:
    """Per team game: the season and local leave-one-out mean margins (``team_games`` in order)."""
    margins = team_games.groupby(["team_id", "season"])["margin"]
    return team_games[["game_id", "team_id"]].assign(
        season_loo=margins.transform(leave_one_out_mean),
        local_loo=margins.transform(local_leave_one_out),
    )


def game_oracles(games: pd.DataFrame, oracles: pd.DataFrame) -> pd.DataFrame:
    """Add ``oracle_season`` and ``oracle_local`` (home minus away) to each game."""
    out = games
    for side in ("home", "away"):
        renamed = oracles.rename(
            columns={"team_id": f"{side}_team_id", "season_loo": f"{side}_season",
                     "local_loo": f"{side}_local"}
        )  # fmt: skip
        out = out.merge(renamed, on=["game_id", f"{side}_team_id"], how="left")
    return out.assign(
        oracle_season=out["home_season"] - out["away_season"],
        oracle_local=out["home_local"] - out["away_local"],
    )


def logit(probability: ArrayLike) -> FloatArray:
    """The log-odds, clipped away from 0 and 1."""
    p = np.clip(np.asarray(probability, dtype=float), CLIP, 1 - CLIP)
    return np.asarray(np.log(p / (1 - p)))


def leave_one_season_out(games: pd.DataFrame, base: str, extra: Sequence[str]) -> FloatArray:
    """P(home win) from the base's logit and ``extra``, each season fit on the others only."""
    inputs = np.c_[logit(games[base]), *(games[e].to_numpy(dtype=float) for e in extra)]
    label = games["label"].to_numpy(dtype=int)
    seasons = games["season"].to_numpy()
    out = np.empty(len(games))
    for season in np.unique(seasons):
        test = seasons == season
        fit = LogisticRegression(C=1e6, max_iter=1000).fit(inputs[~test], label[~test])
        out[test] = fit.predict_proba(inputs[test])[:, 1]
    return out


def brier(probability: ArrayLike, label: pd.Series[float]) -> float:
    """The Brier score."""
    return float(((np.asarray(probability, dtype=float) - label.to_numpy(dtype=float)) ** 2).mean())


def oracle_row(games: pd.DataFrame, base: str, with_close: bool) -> dict[str, float | str]:
    """The base's recalibrated Brier and each oracle's change from it."""
    reference = brier(leave_one_season_out(games, base, []), games["label"])
    row: dict[str, float | str] = {"base": base, "games": float(len(games)),
                                   "base_brier": reference}  # fmt: skip
    for name, column in (("season strength", "oracle_season"), ("local strength", "oracle_local")):
        gain = brier(leave_one_season_out(games, base, [column]), games["label"]) - reference
        row[f"+ {name} (oracle)"] = gain
    if with_close:
        games = games.assign(close_logit=logit(games["close"]))
        row["+ the close"] = (
            brier(leave_one_season_out(games, base, ["close_logit"]), games["label"]) - reference
        )
        row["close alone"] = brier(games["close"], games["label"]) - reference
    return row


def oracle_table(games: pd.DataFrame) -> pd.DataFrame:
    """Every base on all games, then on the games with a close (``close`` not missing)."""
    known = games.dropna(subset=["oracle_season", "oracle_local"]).reset_index(drop=True)
    with_odds = known.dropna(subset=["close"]).reset_index(drop=True)
    rows = [
        {"set": label, **oracle_row(subset, base, with_close)}
        for label, subset, with_close in (
            ("2012-2025", known, False),
            ("odds games", with_odds, True),
        )
        for base in BASES
    ]
    return pd.DataFrame(rows)


def load_games(connection: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    """The walk-forward predictions with both strength oracles and the close."""
    table = load_walk_forward_table(connection)
    oracles = strength_oracles(connection.execute(team_margins_sql()).df())
    close = connection.execute(close_sql()).df()
    return game_oracles(table, oracles).merge(close, on="game_id", how="left")


def main(argv: list[str] | None = None) -> int:
    """Print the oracle table; ``--out`` also writes it as CSV."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, help="write oracles.csv to this folder")
    args = parser.parse_args(argv)
    with connect(read_only=True) as connection:
        games = load_games(connection)
    table = oracle_table(games)
    pd.set_option("display.width", 200)
    print(table.round(5).to_string(index=False))
    if args.out:
        table.to_csv(args.out / "oracles.csv", index=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
