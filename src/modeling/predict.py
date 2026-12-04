"""Predict upcoming games with the adopted home-win model.

Fits :data:`~src.modeling.win_model.ADOPTED_MODEL` on every played game (from 2011-12) and scores
the games in ``platinum.inference_set`` — the schedule's games not played yet, with features from
every result known today. Predictions are saved to ``meta.game_predictions`` (one row per game
and run), so they can be checked against the results once the games are played.

Each saved prediction is timed: ``predicted_at`` (UTC), the game's ``tipoff_utc``, ``lead_minutes``
before it, the ESPN injury snapshot it used (``injury_snapshot_at``) and the latest input time it
could have read (``inputs_as_of``, :func:`src.warehouse.as_of.latest_input_time`). A prediction
is refused if its inputs are newer than it, and a game that has tipped off is not saved, so
``as_of.prediction_at_lead`` can replay the bets a model would have made X hours before tip-off.
Run it again closer to tip-off (``--refresh-injuries`` first takes a new injury report) to log
a later prediction; every run is kept.

Keep the inputs current first: top up the game logs and the schedule, then rebuild silver, gold
and platinum (README §1, "Daily update").

CLI
---
    python -m src.modeling.predict                    # the next day with games
    python -m src.modeling.predict --date 2026-10-28
    python -m src.modeling.predict --days 3           # the next three days with games
    python -m src.modeling.predict --no-save          # print only
    python -m src.modeling.predict --model "availability C=0.1"   # any registered candidate
    python -m src.modeling.predict --refresh-injuries   # new injury report, then predict and log
    python -m src.modeling.predict --model "all columns C=0.01" "availability C=0.1"  # several
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from datetime import date, datetime
from typing import Final

import duckdb
import numpy as np
import pandas as pd

from src.core.config import get_logger
from src.core.sql_helpers import table_exists
from src.features.feature_sets import COLUMN_DESCRIPTIONS
from src.modeling.run_models import (
    CALIBRATION_FRACTION,
    ProbabilityModel,
    SupportsSampleWeight,
    home_win_probability,
    training_medians,
)
from src.modeling.win_model import (
    ADOPTED_MODEL,
    CURRENT_SEASON,
    allowed_columns_of,
    candidate,
    feature_set_for,
    load_training_frame,
)
from src.warehouse import as_of
from src.warehouse.warehouse import connect
from src.warehouse.warehouse_meta import to_utc_column, utc_now

logger = get_logger(__name__)

PREDICTIONS_TABLE: Final[str] = as_of.PREDICTIONS_TABLE
TIMING_COLUMNS: Final[dict[str, str]] = {
    "tipoff_utc": "TIMESTAMPTZ",
    "lead_minutes": "DOUBLE",
    "injury_snapshot_at": "TIMESTAMPTZ",
    "inputs_as_of": "TIMESTAMPTZ",
}
"""The prediction-time columns, added to older prediction tables in place."""
INJURY_REFRESH_STEPS: Final[tuple[str, ...]] = (
    "fetch injuries",
    "injury report",
    "team_availability",
    "team_roster_detail",
    "team_lineup_metrics",
    "player_game_features",
    "position_allowed",
    "player_bayes",
    "player_extra",
    "platinum",
    "player platinum",
)
"""Daily-update steps that bring in a new injury report and rebuild what reads it."""
DISPLAY_COLUMNS: Final[tuple[str, ...]] = (
    "game_date",
    "away_team",
    "home_team",
    "home_win_probability",
    "elo_prob_home",
    "pick",
)


def fit_candidate(
    frame: pd.DataFrame, allowed: list[str], name: str = ADOPTED_MODEL
) -> tuple[ProbabilityModel, list[str], pd.Series[float]]:
    """Fit a registered candidate on every played game, split as walk-forward splits a fold.

    Returns:
        The fitted model, its input columns and the training medians used to fill gaps.

    Raises:
        ValueError: If the candidate is Elo alone (nothing to fit).
    """
    chosen = candidate(name)
    feature_set = feature_set_for(chosen, allowed)
    if feature_set is None:
        raise ValueError(f"{name} is Elo alone; read elo_prob_home instead")
    columns = list(feature_set.columns)
    # the next season is the one walk-forward would be predicting, so a policy keeps and weights
    # the same rows it would
    policy, next_season = chosen.training_policy(), int(frame["season"].max()) + 1
    rows = frame[policy.keeps(frame["season"], next_season)].reset_index(drop=True)
    weights = policy.weights(rows["season"], next_season)
    labels = chosen.fit_labels(rows)
    split = int(len(rows) * (1 - CALIBRATION_FRACTION))
    medians = training_medians(rows[columns].iloc[:split])
    x_fit = rows[columns].iloc[:split].fillna(medians)
    x_cal = rows[columns].iloc[split:].fillna(medians)
    y_fit, y_cal = labels.iloc[:split], labels.iloc[split:]
    builder = chosen.builder()
    if weights is not None and isinstance(builder, SupportsSampleWeight):
        model = builder.fit_weighted(x_fit, y_fit, x_cal, y_cal, weights)
    else:
        model = builder(x_fit, y_fit, x_cal, y_cal)
    return model, columns, medians


def fit_adopted(
    frame: pd.DataFrame, allowed: list[str]
) -> tuple[ProbabilityModel, list[str], pd.Series[float]]:
    """:func:`fit_candidate` for the adopted model."""
    return fit_candidate(frame, allowed, ADOPTED_MODEL)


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


def input_table(
    model: ProbabilityModel,
    columns: list[str],
    medians: pd.Series[float],
    upcoming: pd.DataFrame,
) -> pd.DataFrame:
    """Every game's value for every model input and what it adds to the home-win log-odds.

    Only a standardised logistic regression has per-input contributions. ``contribution`` is the
    coefficient times the standardised (median-filled) value, so a game's contributions plus
    ``intercept`` are its home-win log-odds.

    Returns:
        One row per game and input: ``game_id, away_team, home_team, column, value, filled``
        (the value was missing and the training median was used), ``z`` (standardised),
        ``coefficient``, ``contribution``, ``description`` and ``source``; ``intercept`` is in
        the frame's ``attrs``.

    Raises:
        TypeError: If the model is not a scaler plus logistic regression pipeline.
    """
    steps = getattr(model, "steps", None)
    if not steps or not hasattr(steps[-1][1], "coef_"):
        raise TypeError("input contributions need a standardised logistic regression")
    scaler, logistic = steps[0][1], steps[-1][1]
    raw = upcoming[columns]
    filled = raw.fillna(medians)
    z = (filled.to_numpy(dtype=float) - scaler.mean_) / scaler.scale_
    coefficients = np.asarray(logistic.coef_, dtype=float).ravel()
    contributions = z * coefficients
    long = pd.DataFrame(
        {
            "game_id": np.repeat(upcoming["game_id"].to_numpy(), len(columns)),
            "away_team": np.repeat(upcoming["away_team"].to_numpy(), len(columns)),
            "home_team": np.repeat(upcoming["home_team"].to_numpy(), len(columns)),
            "column": np.tile(columns, len(upcoming)),
            "value": filled.to_numpy(dtype=float).ravel(),
            "filled": raw.isna().to_numpy().ravel(),
            "z": z.ravel(),
            "coefficient": np.tile(coefficients, len(upcoming)),
            "contribution": contributions.ravel(),
        }
    )
    long["description"] = [
        COLUMN_DESCRIPTIONS[c].description if c in COLUMN_DESCRIPTIONS else ""
        for c in long["column"]
    ]
    long["source"] = [
        COLUMN_DESCRIPTIONS[c].source if c in COLUMN_DESCRIPTIONS else "" for c in long["column"]
    ]
    long.attrs["intercept"] = float(np.asarray(logistic.intercept_).ravel()[0])
    return long


def ensure_predictions_table(connection: duckdb.DuckDBPyConnection) -> None:
    """Create :data:`PREDICTIONS_TABLE`, or bring an older one up to the timed columns.

    An older table's local ``predicted_at`` becomes UTC, and its rows get their game's
    scheduled tip-off and lead (their injury snapshot and input times are unknown: ``NULL``).
    """
    connection.execute(f"""
        CREATE TABLE IF NOT EXISTS {PREDICTIONS_TABLE} (
            predicted_at TIMESTAMPTZ, model VARCHAR, fitted_through DATE, game_id VARCHAR,
            game_date DATE, home_team VARCHAR, away_team VARCHAR,
            home_win_probability DOUBLE, elo_prob_home DOUBLE
        )""")
    to_utc_column(connection, PREDICTIONS_TABLE, "predicted_at")
    for column, column_type in TIMING_COLUMNS.items():
        connection.execute(
            f"ALTER TABLE {PREDICTIONS_TABLE} ADD COLUMN IF NOT EXISTS {column} {column_type}"
        )
    if table_exists(connection, "bronze", "nba_schedule"):
        connection.execute(f"""
            UPDATE {PREDICTIONS_TABLE} AS p
            SET tipoff_utc = timezone('UTC', s.tipoff_utc),
                lead_minutes = date_diff('second', p.predicted_at, timezone('UTC', s.tipoff_utc)) / 60.0
            FROM bronze.nba_schedule AS s
            WHERE s.game_id = p.game_id AND p.tipoff_utc IS NULL AND s.tipoff_utc IS NOT NULL
        """)


def tipoffs(
    connection: duckdb.DuckDBPyConnection, game_ids: Sequence[str]
) -> pd.Series[pd.Timestamp]:
    """Each game's scheduled tip-off (UTC), indexed by ``game_id``."""
    if not table_exists(connection, "silver", "upcoming_games"):
        return pd.Series(pd.NaT, index=pd.Index(game_ids), dtype="datetime64[ns, UTC]")
    frame = connection.execute(
        "SELECT game_id, timezone('UTC', tipoff_utc) AS tipoff_utc FROM silver.upcoming_games"
    ).df()
    times = pd.to_datetime(frame["tipoff_utc"], utc=True)
    return pd.Series(times.to_numpy(), index=frame["game_id"]).reindex(pd.Index(game_ids))


def injury_snapshot_time(connection: duckdb.DuckDBPyConnection) -> datetime | None:
    """When the injury report the availability features used was fetched (``None`` if none)."""
    if not table_exists(connection, "silver", "injury_report"):
        return None
    row = connection.execute("SELECT max(fetched_at) FROM silver.injury_report").fetchone()
    return row[0] if row else None


def _timestamp(moment: datetime | None) -> pd.Timestamp:
    """``moment`` as a pandas time (``NaT`` for ``None``)."""
    return pd.Timestamp(moment) if moment is not None else pd.Timestamp("NaT")


def timed_rows(
    connection: duckdb.DuckDBPyConnection,
    predictions: pd.DataFrame,
    fitted_through: date,
    model: str,
    predicted_at: datetime,
) -> pd.DataFrame:
    """The rows to save, with their times; games that have tipped off are left out.

    Raises:
        ValueError: If an input was loaded after ``predicted_at`` (a clock or replay error).
    """
    inputs_as_of = as_of.latest_input_time(connection)
    if inputs_as_of is not None and inputs_as_of > predicted_at:
        raise ValueError(f"inputs loaded at {inputs_as_of}, after the prediction at {predicted_at}")
    rows = predictions[
        ["game_id", "game_date", "home_team", "away_team", "home_win_probability", "elo_prob_home"]
    ].reset_index(drop=True)
    tipoff = tipoffs(connection, rows["game_id"].tolist()).reset_index(drop=True)
    stamp = pd.Timestamp(predicted_at)
    rows = rows.assign(
        predicted_at=stamp,
        model=model,
        fitted_through=fitted_through,
        tipoff_utc=tipoff,
        lead_minutes=(tipoff - stamp).dt.total_seconds() / 60,
        injury_snapshot_at=_timestamp(injury_snapshot_time(connection)),
        inputs_as_of=_timestamp(inputs_as_of),
    )
    started = rows["lead_minutes"] <= 0
    if started.any():
        logger.warning(
            "not saving %d games that have tipped off: %s",
            int(started.sum()),
            ", ".join(rows.loc[started, "game_id"]),
        )
    return rows[~started].reset_index(drop=True)


def save_predictions(
    connection: duckdb.DuckDBPyConnection,
    predictions: pd.DataFrame,
    fitted_through: date,
    model: str = ADOPTED_MODEL,
    predicted_at: datetime | None = None,
) -> int:
    """Append the predictions to :data:`PREDICTIONS_TABLE` with their times (:func:`timed_rows`).

    Returns:
        The number of predictions saved.
    """
    ensure_predictions_table(connection)
    rows = timed_rows(connection, predictions, fitted_through, model, predicted_at or utc_now())
    connection.register("_predictions", rows)
    try:
        connection.execute(f"INSERT INTO {PREDICTIONS_TABLE} BY NAME SELECT * FROM _predictions")
    finally:
        connection.unregister("_predictions")
    return len(rows)


def refresh_injuries() -> int:
    """Run the :data:`INJURY_REFRESH_STEPS` of the daily update; 1 if one failed."""
    from src.warehouse import daily_update  # imported here: the update imports the model stack

    plan = [
        step for step in daily_update.steps(CURRENT_SEASON) if step.name in INJURY_REFRESH_STEPS
    ]
    results = daily_update.run_daily_update(plan=plan)
    return int(any(result.status == "failed" for result in results))


def main(argv: list[str] | None = None) -> int:
    """Print (and by default save) predictions for the next games."""
    parser = argparse.ArgumentParser(description="Predict upcoming NBA games")
    parser.add_argument("--date", type=date.fromisoformat, help="a single date, YYYY-MM-DD")
    parser.add_argument("--days", type=int, default=1, help="next N dates with games")
    parser.add_argument("--no-save", action="store_true", help="do not save to meta")
    parser.add_argument(
        "--model",
        nargs="+",
        default=[ADOPTED_MODEL],
        help="registered candidates' names (each is fitted, printed and saved)",
    )
    parser.add_argument(
        "--refresh-injuries",
        action="store_true",
        help="fetch the injury report and rebuild what reads it first",
    )
    arguments = parser.parse_args(argv)
    if arguments.refresh_injuries and refresh_injuries():
        print("the injury refresh failed; nothing predicted")
        return 1
    with connect(read_only=arguments.no_save) as connection:
        frame, allowed = load_training_frame(connection), allowed_columns_of(connection)
        upcoming = load_upcoming(connection, arguments.date, arguments.days)
        if upcoming.empty:
            print("no upcoming games found — top up the schedule and rebuild (README §1)")
            return 0
        fitted_through = pd.to_datetime(frame["game_date"]).max().date()
        for name in arguments.model:
            model, columns, medians = fit_candidate(frame, allowed, name)
            predictions = predict(model, columns, medians, upcoming)
            saved = None
            if not arguments.no_save:
                saved = save_predictions(connection, predictions, fitted_through, name)
            print_predictions(name, predictions, fitted_through, saved)
    return 0


def print_predictions(
    name: str, predictions: pd.DataFrame, fitted_through: date, saved: int | None
) -> None:
    """Print one model's predictions and how many were saved (``None``: not saved)."""
    table = predictions[list(DISPLAY_COLUMNS)].copy()
    table["home_win_probability"] = table["home_win_probability"].round(3)
    table["elo_prob_home"] = table["elo_prob_home"].round(3)
    print(f"{name}, fitted on games through {fitted_through}:\n")
    print(table.to_string(index=False))
    if saved is not None:
        print(
            f"\nsaved {saved} predictions to {PREDICTIONS_TABLE} at {utc_now():%Y-%m-%d %H:%M} UTC"
        )
    print()


if __name__ == "__main__":
    sys.exit(main())
