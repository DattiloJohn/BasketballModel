"""Predict upcoming games with the adopted home-win model.

Fits :data:`~src.modeling.win_model.ADOPTED_MODEL` on every played game (from 2011-12) and scores
the games in ``platinum.inference_set`` — the schedule's games not played yet, with features from
every result known today. Predictions are saved to ``meta.game_predictions`` (one row per game
and run), so they can be checked against the results once the games are played.

Keep the inputs current first: top up the game logs and the schedule, then rebuild silver, gold
and platinum (README §1, "Daily update").

CLI
---
    python -m src.modeling.predict                    # the next day with games
    python -m src.modeling.predict --date 2026-10-28
    python -m src.modeling.predict --days 3           # the next three days with games
    python -m src.modeling.predict --no-save          # print only
"""

from __future__ import annotations

import argparse
import sys
from datetime import date, datetime
from typing import Final

import duckdb
import numpy as np
import pandas as pd

from src.modeling.run_models import (
    CALIBRATION_FRACTION,
    ProbabilityModel,
    fill_with_training_medians,
    home_win_probability,
)
from src.modeling.win_model import (
    ADOPTED_MODEL,
    LABEL,
    _allowed,
    candidate,
    feature_set_for,
    load_training_frame,
)
from src.warehouse.warehouse import connect

PREDICTIONS_TABLE: Final[str] = "meta.game_predictions"
DISPLAY_COLUMNS: Final[tuple[str, ...]] = (
    "game_date",
    "away_team",
    "home_team",
    "home_win_probability",
    "elo_prob_home",
    "pick",
)


def fit_adopted(
    frame: pd.DataFrame, allowed: list[str]
) -> tuple[ProbabilityModel, list[str], pd.Series[float]]:
    """Fit the adopted model on every played game, split as walk-forward splits a fold.

    Returns:
        The fitted model, its input columns and the training medians used to fill gaps.

    Raises:
        ValueError: If the adopted model is Elo alone (nothing to fit).
    """
    chosen = candidate(ADOPTED_MODEL)
    feature_set = feature_set_for(chosen, allowed)
    if feature_set is None:
        raise ValueError("the adopted model is Elo alone; read elo_prob_home instead")
    columns = list(feature_set.columns)
    split = int(len(frame) * (1 - CALIBRATION_FRACTION))
    x_fit, x_cal = fill_with_training_medians(
        frame[columns].iloc[:split], frame[columns].iloc[split:]
    )
    medians = frame[columns].iloc[:split].median(numeric_only=True).fillna(0.0)
    model = chosen.builder()(x_fit, frame[LABEL].iloc[:split], x_cal, frame[LABEL].iloc[split:])
    return model, columns, medians


def load_upcoming(
    connection: duckdb.DuckDBPyConnection, on: date | None, days: int
) -> pd.DataFrame:
    """Upcoming games on ``on`` (or the next ``days`` dates with games from today)."""
    upcoming = connection.execute(
        "SELECT * FROM platinum.inference_set WHERE game_date >= current_date "
        "ORDER BY game_date, game_id"
    ).df()
    if upcoming.empty:
        return upcoming
    dates = pd.to_datetime(upcoming["game_date"]).dt.date
    if on is not None:
        return upcoming[dates == on].reset_index(drop=True)
    wanted = sorted(dates.unique())[:days]
    return upcoming[dates.isin(wanted)].reset_index(drop=True)


def predict(
    model: ProbabilityModel, columns: list[str], medians: pd.Series[float], upcoming: pd.DataFrame
) -> pd.DataFrame:
    """The upcoming games with the model's home-win probability and the pick."""
    filled = upcoming[columns].fillna(medians)
    probabilities = home_win_probability(model, filled)
    result = upcoming.assign(home_win_probability=probabilities)
    result["pick"] = np.where(probabilities > 0.5, result["home_team"], result["away_team"])
    return result


def save_predictions(
    connection: duckdb.DuckDBPyConnection, predictions: pd.DataFrame, fitted_through: date
) -> None:
    """Append the predictions to :data:`PREDICTIONS_TABLE`."""
    connection.execute(f"""
        CREATE TABLE IF NOT EXISTS {PREDICTIONS_TABLE} (
            predicted_at TIMESTAMP, model VARCHAR, fitted_through DATE, game_id VARCHAR,
            game_date DATE, home_team VARCHAR, away_team VARCHAR,
            home_win_probability DOUBLE, elo_prob_home DOUBLE
        )""")
    rows = predictions[
        ["game_id", "game_date", "home_team", "away_team", "home_win_probability", "elo_prob_home"]
    ].assign(predicted_at=datetime.now(), model=ADOPTED_MODEL, fitted_through=fitted_through)
    connection.register("_predictions", rows)
    try:
        connection.execute(f"INSERT INTO {PREDICTIONS_TABLE} BY NAME SELECT * FROM _predictions")
    finally:
        connection.unregister("_predictions")


def main(argv: list[str] | None = None) -> int:
    """Print (and by default save) predictions for the next games."""
    parser = argparse.ArgumentParser(description="Predict upcoming NBA games")
    parser.add_argument("--date", type=date.fromisoformat, help="a single date, YYYY-MM-DD")
    parser.add_argument("--days", type=int, default=1, help="next N dates with games")
    parser.add_argument("--no-save", action="store_true", help="do not save to meta")
    arguments = parser.parse_args(argv)
    with connect(read_only=arguments.no_save) as connection:
        frame, allowed = load_training_frame(connection), _allowed(connection)
        upcoming = load_upcoming(connection, arguments.date, arguments.days)
        if upcoming.empty:
            print("no upcoming games found — top up the schedule and rebuild (README §1)")
            return 0
        model, columns, medians = fit_adopted(frame, allowed)
        predictions = predict(model, columns, medians, upcoming)
        fitted_through = pd.to_datetime(frame["game_date"]).max().date()
        if not arguments.no_save:
            save_predictions(connection, predictions, fitted_through)
    table = predictions[list(DISPLAY_COLUMNS)].copy()
    table["home_win_probability"] = table["home_win_probability"].round(3)
    table["elo_prob_home"] = table["elo_prob_home"].round(3)
    print(f"{ADOPTED_MODEL}, fitted on games through {fitted_through}:\n")
    print(table.to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
