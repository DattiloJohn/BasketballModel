"""Ideas 113 and 114: where the model loses to the close, and what the market's view goes with.

* :func:`segment_gaps` (113): model minus close Brier by segment, with each segment's share of
  the total gap.
* :func:`disagreement_inputs` (114): the correlation of every model input with the market's
  disagreement (close logit minus model logit) and with the model's residual.
* :func:`disagreement_fit` (114): how much of the disagreement the inputs explain out of season
  (a ridge, leave one season out), whether correcting the model by that part helps, and the
  disagreement's coefficient in a logistic of the outcome (1 = the market is right where they
  differ).

Diagnostics only: the close is a benchmark and never an input. Results: report §M2.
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
from sklearn.linear_model import LogisticRegression, RidgeCV
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.analysis.diagnostic_predictions import load_walk_forward_table
from src.core.sql_helpers import SqlText
from src.modeling import win_model
from src.warehouse.warehouse import connect

FloatArray = NDArray[np.float64]

GAME_NUMBER_BINS: Final[tuple[int, ...]] = (0, 10, 20, 41, 72, 82, 200)
FAVOURITE_BINS: Final[tuple[float, ...]] = (0, 0.1, 0.2, 0.3, 0.5)
"""Bins of the close favourite's margin over 50%."""
RIDGE_ALPHAS: Final[FloatArray] = np.logspace(-1, 4, 20, dtype=np.float64)
CLIP: Final[float] = 1e-4


def close_sql() -> SqlText:
    """Each game's no-vig consensus close (a benchmark)."""
    return SqlText(
        "SELECT game_id, close_home_prob_novig AS close FROM platinum.game_odds WHERE has_close"
    )


def game_number_sql() -> SqlText:
    """The home team's game number in its season."""
    return SqlText(
        "SELECT game_id, team_id AS home_team_id, season_game_number AS home_game_number "
        "FROM gold.team_schedule"
    )


def logit(probability: ArrayLike) -> FloatArray:
    """The log-odds, clipped away from 0 and 1."""
    p = np.clip(np.asarray(probability, dtype=float), CLIP, 1 - CLIP)
    return np.asarray(np.log(p / (1 - p)))


def with_losses(games: pd.DataFrame, model: str) -> pd.DataFrame:
    """Add each game's Brier for the model, the close and Elo, and ``gap`` (model - close)."""
    label = games["label"].astype(float)
    out = games.assign(
        b_model=(games[model] - label) ** 2,
        b_close=(games["close"] - label) ** 2,
        b_elo=(games["elo_prob_home"] - label) ** 2,
    )
    return out.assign(gap=out["b_model"] - out["b_close"])


def segment(games: pd.DataFrame, name: str, key: ArrayLike) -> pd.DataFrame:
    """Games, both Briers, the gap and its share of the total gap, by one segmentation."""
    keys = pd.Series(np.asarray(key), index=games.index)
    grouped = games.groupby(keys, observed=True)
    table = grouped.agg(
        games=("gap", "size"), model=("b_model", "mean"), close=("b_close", "mean"),
        gap=("gap", "mean"),
    )  # fmt: skip
    table["share_of_gap"] = grouped["gap"].sum() / games["gap"].sum()
    table.index = pd.Index([f"{name}: {value}" for value in table.index])
    return table


def segment_gaps(games: pd.DataFrame) -> pd.DataFrame:
    """Idea 113: the gap by season, game type, game number, rest, health and favourite size.

    ``games`` comes from :func:`with_losses` and holds the context columns and
    ``home_game_number``.
    """
    favourite = (games["close"] - 0.5).abs()
    missing = games["home_missing_strength"].fillna(0) + games["away_missing_strength"].fillna(0)
    back_to_back = (games["home_back_to_back"] + games["away_back_to_back"]) > 0
    return pd.concat(
        [
            segment(games, "all", np.full(len(games), "all")),
            segment(games, "season", games["season"]),
            segment(games, "type", np.where(games["is_playoffs"] == 1, "playoffs", "regular")),
            segment(games, "home game no.", pd.cut(games["home_game_number"], GAME_NUMBER_BINS)),
            segment(games, "any b2b", np.where(back_to_back, "yes", "no")),
            segment(games, "missing strength (both)", pd.qcut(missing, 4, duplicates="drop")),
            segment(games, "close favourite margin", pd.cut(favourite, FAVOURITE_BINS)),
            segment(games, "month", pd.to_datetime(games["game_date"]).dt.month),
        ]
    )


def disagreement(games: pd.DataFrame, model: str) -> pd.Series[float]:
    """The market's disagreement with the model: close logit minus model logit."""
    return pd.Series(logit(games["close"]) - logit(games[model]), index=games.index)


def input_matrix(games: pd.DataFrame, columns: Sequence[str]) -> pd.DataFrame:
    """The model's inputs as floats, missing values filled with the column median."""
    inputs = games[list(columns)].astype(float)
    return inputs.fillna(inputs.median())


def disagreement_inputs(games: pd.DataFrame, model: str, columns: Sequence[str]) -> pd.DataFrame:
    """Idea 114: each input's correlation with the disagreement and with the model's residual."""
    inputs = input_matrix(games, columns)
    residual = games["label"].astype(float) - games[model]
    table = pd.concat(
        [
            inputs.corrwith(disagreement(games, model)).rename("corr_with_disagreement"),
            inputs.corrwith(residual).rename("corr_with_model_residual"),
        ],
        axis=1,
    )
    return table.sort_values("corr_with_disagreement", key=np.abs, ascending=False)


def predicted_disagreement(games: pd.DataFrame, model: str, columns: Sequence[str]) -> FloatArray:
    """The disagreement predicted from the inputs by a ridge fit without the game's season."""
    inputs = input_matrix(games, columns)
    target = disagreement(games, model)
    ridge = make_pipeline(StandardScaler(), RidgeCV(alphas=RIDGE_ALPHAS))
    predicted = np.zeros(len(games))
    folds = GroupKFold(n_splits=games["season"].nunique())
    for train, test in folds.split(inputs, target, games["season"]):
        ridge.fit(inputs.iloc[train], target.iloc[train])
        predicted[test] = ridge.predict(inputs.iloc[test])
    return predicted


def disagreement_fit(games: pd.DataFrame, model: str, columns: Sequence[str]) -> dict[str, float]:
    """Idea 114: the out-of-season R² of the disagreement and what correcting by it does.

    ``corrected_brier`` is an upper-bound diagnostic (the correction is never an input);
    ``disagreement_coefficient`` is the disagreement's weight in a logistic of the outcome on
    the model's logit and the disagreement.
    """
    target = disagreement(games, model)
    predicted = predicted_disagreement(games, model, columns)
    r2 = 1 - ((target - predicted) ** 2).sum() / ((target - target.mean()) ** 2).sum()
    label = games["label"].astype(float)
    corrected = 1 / (1 + np.exp(-(logit(games[model]) + predicted)))
    outcome = LogisticRegression(C=1e6).fit(
        np.c_[logit(games[model]), target], games["label"].astype(int)
    )
    return {
        "games": float(len(games)),
        "disagreement_sd": float(target.std()),
        "out_of_season_r2": float(r2),
        "model_brier": float(((games[model] - label) ** 2).mean()),
        "close_brier": float(((games["close"] - label) ** 2).mean()),
        "corrected_brier": float(((corrected - label) ** 2).mean()),
        "model_logit_coefficient": float(outcome.coef_[0][0]),
        "disagreement_coefficient": float(outcome.coef_[0][1]),
    }


def load_games(
    connection: duckdb.DuckDBPyConnection, model: str = win_model.ADOPTED_MODEL
) -> tuple[pd.DataFrame, list[str]]:
    """The games with a close: predictions, losses, the model's inputs and the game number."""
    table = load_walk_forward_table(connection)
    frame = win_model.load_training_frame(connection)
    allowed = win_model.allowed_columns_of(connection)
    feature_set = win_model.feature_set_for(win_model.candidate(model), allowed)
    columns = list(feature_set.columns) if feature_set is not None else []
    extra = ["game_id", *(c for c in columns if c not in table.columns)]
    games = (
        table.merge(connection.execute(close_sql()).df(), on="game_id")
        .merge(frame[extra], on="game_id", how="left")
        .merge(
            connection.execute(game_number_sql()).df(),
            on=["game_id", "home_team_id"],
            how="left",
        )
    )
    return with_losses(games, model), columns


def main(argv: list[str] | None = None) -> int:
    """Print the segment table, the top correlations and the disagreement fit."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, help="write the CSVs to this folder")
    args = parser.parse_args(argv)
    model = win_model.ADOPTED_MODEL
    with connect(read_only=True) as connection:
        games, columns = load_games(connection, model)
    segments = segment_gaps(games)
    correlations = disagreement_inputs(games, model, columns)
    pd.set_option("display.width", 200)
    print(segments.round(5).to_string())
    print(correlations.head(25).round(3).to_string())
    print(pd.Series(disagreement_fit(games, model, columns)).round(5).to_string())
    if args.out:
        segments.round(6).to_csv(args.out / "vs_close_segments.csv")
        correlations.round(4).to_csv(args.out / "vs_close_correlations.csv")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
