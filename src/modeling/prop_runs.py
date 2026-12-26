"""Record a prop model's walk-forward run: what was predicted, with which code and data.

The moneyline's ``meta.model_runs`` is one row per game; a prop run is one row per player-game, so
it has its own tables:

* ``meta.prop_model_runs`` - one row per run: market, model, seasons, rows, the scores, the code
  version (:func:`src.modeling.model_runs.code_state`) and the environment;
* ``meta.prop_model_run_predictions`` - the run's predicted mean, dispersion and share
  of extra zeros (``zero``, 0 for a model without one) of every player-game (key ``run_id,
  game_id, player_id``), so any run can be re-scored later.
"""

from __future__ import annotations

import json
import uuid
from collections.abc import Mapping, Sequence
from typing import Final

import duckdb
import pandas as pd

from src.modeling.model_runs import code_state, insert_frame, run_environment, to_json
from src.modeling.prop_model import MODEL_VERSION, PropMarket, candidate, score_predictions
from src.warehouse.warehouse_meta import utc_now

RUNS_TABLE: Final[str] = "meta.prop_model_runs"
PREDICTIONS_TABLE: Final[str] = "meta.prop_model_run_predictions"


def ensure_prop_run_tables(connection: duckdb.DuckDBPyConnection) -> None:
    """Create the two run tables if they do not exist."""
    connection.execute(f"""
        CREATE TABLE IF NOT EXISTS {RUNS_TABLE} (
            run_id VARCHAR PRIMARY KEY, recorded_at TIMESTAMPTZ, market VARCHAR, model VARCHAR,
            seasons VARCHAR, player_games BIGINT, scored_games BIGINT, crps DOUBLE, mae DOUBLE,
            rmse DOUBLE, log_score DOUBLE, code_version VARCHAR, code_dirty BOOLEAN,
            model_version VARCHAR, config VARCHAR, environment VARCHAR)""")
    connection.execute(f"""
        CREATE TABLE IF NOT EXISTS {PREDICTIONS_TABLE} (
            run_id VARCHAR, game_id VARCHAR, player_id BIGINT, season INTEGER, mean DOUBLE,
            alpha DOUBLE, zero DOUBLE, actual DOUBLE, in_scope BOOLEAN,
            PRIMARY KEY (run_id, game_id, player_id))""")


def record_prop_run(
    connection: duckdb.DuckDBPyConnection,
    market: PropMarket,
    name: str,
    predictions: pd.DataFrame,
    seasons: Sequence[int],
    config: Mapping[str, object] | None = None,
) -> str:
    """Save a walk-forward run (its predictions and scores) and return its run id.

    Raises:
        KeyError: If ``name`` is not a registered candidate.
    """
    candidate(name)
    ensure_prop_run_tables(connection)
    score = score_predictions(predictions, market)
    state = code_state()
    run_id = uuid.uuid4().hex[:12]
    row = pd.DataFrame(
        [
            {
                "run_id": run_id,
                "recorded_at": pd.Timestamp(utc_now()),
                "market": market.name,
                "model": name,
                "seasons": f"{min(seasons)}-{max(seasons)}",
                "player_games": len(predictions),
                "scored_games": score.rows,
                "crps": score.crps,
                "mae": score.mae,
                "rmse": score.rmse,
                "log_score": score.log_score,
                "code_version": state.version,
                "code_dirty": state.dirty,
                "model_version": MODEL_VERSION,
                "config": to_json(dict(config or {})),
                "environment": json.dumps(run_environment()),
            }
        ]
    )
    insert_frame(connection, RUNS_TABLE, row)
    saved = predictions.assign(run_id=run_id, zero=predictions.get("zero", 0.0))
    columns = ["run_id", "game_id", "player_id", "season", "mean", "alpha", "zero", "actual"]
    insert_frame(connection, PREDICTIONS_TABLE, saved[[*columns, "in_scope"]])
    return run_id


def load_prop_runs(connection: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    """Every recorded prop run, newest first."""
    ensure_prop_run_tables(connection)
    return connection.execute(f"SELECT * FROM {RUNS_TABLE} ORDER BY recorded_at DESC").df()
