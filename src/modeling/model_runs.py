"""Saved model runs: the walk-forward results of a model, recorded in the warehouse.

A recorded run answers "what produced this number?" later on. :func:`record_run` writes three
``meta`` tables in one transaction:

* ``meta.model_runs``: one row per run. When it ran, the code (the git commit, plus a digest of
  any uncommitted changes), the training matrix (``input_hash``), the data builds it read, the
  seed, the configuration, the environment and the pooled out-of-sample metrics.
* ``meta.model_run_seasons``: the season-by-season walk-forward metrics.
* ``meta.model_run_predictions``: every out-of-sample probability, keyed by ``game_id``, so two
  runs can be compared game by game without retraining.

Nothing is recorded unless a caller asks (``python -m src.modeling.win_model --record``).

CLI
---
    python -m src.modeling.model_runs --history      # recorded runs, newest first
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import subprocess
import sys
import uuid
from collections.abc import Mapping, Sequence
from datetime import datetime
from importlib import metadata
from pathlib import Path
from typing import Final, NamedTuple

import duckdb
import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict

from src.core.config import PROJECT_ROOT
from src.modeling.run_models import SEED, score
from src.warehouse.warehouse import connect
from src.warehouse.warehouse_meta import read_build_state

RUNS_TABLE: Final[str] = "meta.model_runs"
RUN_SEASONS_TABLE: Final[str] = "meta.model_run_seasons"
RUN_PREDICTIONS_TABLE: Final[str] = "meta.model_run_predictions"
DATA_TABLES: Final[tuple[str, ...]] = (
    "platinum.game_features",
    "gold.team_strength",
    "gold.team_form",
)
"""The warehouse tables a walk-forward run reads; their builds are recorded with the run."""
ENVIRONMENT_PACKAGES: Final[tuple[str, ...]] = (
    "numpy",
    "pandas",
    "scikit-learn",
    "lightgbm",
    "xgboost",
    "catboost",
    "duckdb",
)

_TABLE_DDL: Final[tuple[str, ...]] = (
    f"""CREATE TABLE IF NOT EXISTS {RUNS_TABLE} (
        run_id VARCHAR PRIMARY KEY, run_at TIMESTAMP, name VARCHAR, code_version VARCHAR,
        dirty BOOLEAN, input_hash VARCHAR, data_versions VARCHAR, seed INTEGER,
        config VARCHAR, environment VARCHAR, games INTEGER, brier DOUBLE, log_loss DOUBLE,
        roc_auc DOUBLE, accuracy DOUBLE
    )""",
    f"""CREATE TABLE IF NOT EXISTS {RUN_SEASONS_TABLE} (
        run_id VARCHAR, season INTEGER, games INTEGER, brier DOUBLE, log_loss DOUBLE,
        roc_auc DOUBLE, accuracy DOUBLE, PRIMARY KEY (run_id, season)
    )""",
    f"""CREATE TABLE IF NOT EXISTS {RUN_PREDICTIONS_TABLE} (
        run_id VARCHAR, game_id VARCHAR, season INTEGER, label INTEGER, probability DOUBLE,
        PRIMARY KEY (run_id, game_id)
    )""",
)


class ModelRun(BaseModel):
    """One row of :data:`RUNS_TABLE`."""

    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")

    run_id: str
    run_at: datetime
    name: str
    code_version: str
    dirty: bool
    input_hash: str
    data_versions: str
    seed: int
    config: str
    environment: str
    games: int
    brier: float
    log_loss: float
    roc_auc: float
    accuracy: float


class CodeState(NamedTuple):
    """The git state of the checkout a run came from."""

    version: str
    dirty: bool


def _git(root: Path, *args: str) -> bytes:
    return subprocess.run(["git", *args], cwd=root, capture_output=True, check=True).stdout


def code_state(root: Path = PROJECT_ROOT) -> CodeState:
    """The commit of ``root``, and whether it has uncommitted changes.

    A dirty tree is versioned as ``<commit>+<digest>`` (the digest covers the diff against HEAD
    and the untracked files), so two dirty runs with different edits never share a version.
    Without git the version is ``unknown`` and the run counts as dirty.
    """
    try:
        commit = _git(root, "rev-parse", "--short", "HEAD").decode().strip()
        if not _git(root, "status", "--porcelain").strip():
            return CodeState(commit, dirty=False)
        digest = hashlib.sha256(_git(root, "diff", "HEAD", "--binary"))
        untracked = _git(root, "ls-files", "--others", "--exclude-standard").decode().splitlines()
        for name in untracked:
            digest.update(name.encode())
            if (root / name).is_file():
                digest.update((root / name).read_bytes())
    except (OSError, subprocess.CalledProcessError):
        return CodeState("unknown", dirty=True)
    return CodeState(f"{commit}+{digest.hexdigest()[:12]}", dirty=True)


def input_hash(features: pd.DataFrame, labels: pd.Series[int]) -> str:
    """SHA-256 of the training matrix: column names, then each row's features and label."""
    table = features.reset_index(drop=True).assign(__label__=np.asarray(labels))
    digest = hashlib.sha256(",".join(table.columns).encode())
    digest.update(pd.util.hash_pandas_object(table, index=False).to_numpy().tobytes())
    return digest.hexdigest()


def environment() -> dict[str, str]:
    """Python and the numerical packages a run depends on, by version."""
    versions = {"python": platform.python_version()}
    for package in ENVIRONMENT_PACKAGES:
        try:
            versions[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            versions[package] = "missing"
    return versions


def data_versions(
    connection: duckdb.DuckDBPyConnection, tables: Sequence[str] = DATA_TABLES
) -> dict[str, dict[str, object] | None]:
    """The build each of ``tables`` was read from: its rows, build time and code fingerprint."""
    state = read_build_state(connection)
    versions: dict[str, dict[str, object] | None] = {}
    for table in tables:
        build = state.get(table)
        versions[table] = (
            None
            if build is None
            else {
                "rows": build.rows,
                "built_at": build.built_at.isoformat(),
                "code_fingerprint": build.code_fingerprint,
            }
        )
    return versions


def to_json(value: object) -> str:
    """Canonical JSON text (sorted keys), for the JSON columns of the ``meta`` tables."""
    return json.dumps(value, sort_keys=True, default=str)


def prediction_rows(run_id: str, games: pd.DataFrame) -> pd.DataFrame:
    """One :data:`RUN_PREDICTIONS_TABLE` row per game of ``games``.

    Raises:
        ValueError: If a probability is missing or outside [0, 1], or a game appears twice.
    """
    probabilities = games["probability"].to_numpy(dtype="float64")
    if np.isnan(probabilities).any() or ((probabilities < 0) | (probabilities > 1)).any():
        raise ValueError("every prediction needs a probability between 0 and 1")
    if games["game_id"].duplicated().any():
        raise ValueError("a game appears twice in the predictions")
    return pd.DataFrame(
        {
            "run_id": run_id,
            "game_id": games["game_id"].astype(str).to_numpy(),
            "season": games["season"].to_numpy(dtype="int64"),
            "label": games["label"].to_numpy(dtype="int64"),
            "probability": probabilities,
        }
    )


def season_rows(run_id: str, games: pd.DataFrame) -> pd.DataFrame:
    """One :data:`RUN_SEASONS_TABLE` row per season of ``games``."""
    rows = [
        {
            "run_id": run_id,
            "season": int(season),
            **score(group["label"], group["probability"].to_numpy()).model_dump(),
        }
        for season in sorted(games["season"].unique())
        for group in [games[games["season"] == season]]
    ]
    return pd.DataFrame(rows)


def insert_frame(connection: duckdb.DuckDBPyConnection, table: str, rows: pd.DataFrame) -> None:
    """Append ``rows`` to ``table``, matching columns by name."""
    connection.register("_run_rows", rows)
    try:
        connection.execute(f"INSERT INTO {table} BY NAME SELECT * FROM _run_rows")
    finally:
        connection.unregister("_run_rows")


def ensure_run_tables(connection: duckdb.DuckDBPyConnection) -> None:
    """Create the run tables if absent."""
    connection.execute("CREATE SCHEMA IF NOT EXISTS meta")
    for statement in _TABLE_DDL:
        connection.execute(statement)


def record_run(
    connection: duckdb.DuckDBPyConnection,
    *,
    name: str,
    features: pd.DataFrame,
    labels: pd.Series[int],
    games: pd.DataFrame,
    config: Mapping[str, object],
    root: Path = PROJECT_ROOT,
) -> ModelRun:
    """Save one walk-forward run and return its record.

    Args:
        connection: A read-write warehouse connection.
        name: A short label for the run, e.g. ``"compact walk-forward"``.
        features: The training matrix, in time order, exactly as walk-forward saw it.
        labels: Home-win labels aligned to ``features``.
        games: Walk-forward output with ``game_id``, ``season``, ``label`` and ``probability``.
        config: What the run was configured with. Stored as JSON.
        root: The checkout whose git state is recorded.
    """
    run_id = uuid.uuid4().hex
    state = code_state(root)
    predictions = prediction_rows(run_id, games)
    pooled = score(games["label"], games["probability"].to_numpy(dtype="float64"))
    run = ModelRun(
        run_id=run_id,
        run_at=datetime.now(),
        name=name,
        code_version=state.version,
        dirty=state.dirty,
        input_hash=input_hash(features, labels),
        data_versions=to_json(data_versions(connection)),
        seed=SEED,
        config=to_json(config),
        environment=to_json(environment()),
        games=pooled.games,
        brier=pooled.brier,
        log_loss=pooled.log_loss,
        roc_auc=pooled.roc_auc,
        accuracy=pooled.accuracy,
    )
    ensure_run_tables(connection)
    connection.execute("BEGIN TRANSACTION")
    try:
        insert_frame(connection, RUNS_TABLE, pd.DataFrame([run.model_dump()]))
        insert_frame(connection, RUN_SEASONS_TABLE, season_rows(run_id, games))
        insert_frame(connection, RUN_PREDICTIONS_TABLE, predictions)
        connection.execute("COMMIT")
    except duckdb.Error:
        connection.execute("ROLLBACK")
        raise
    return run


def load_runs(connection: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    """Recorded runs, newest first (empty when none were recorded)."""
    ensure_run_tables(connection)
    return connection.execute(
        f"SELECT run_id, run_at, name, code_version, dirty, games, brier, log_loss, roc_auc, "
        f"accuracy FROM {RUNS_TABLE} ORDER BY run_at DESC"
    ).df()


def main(argv: list[str] | None = None) -> int:
    """``--history``: print the recorded runs."""
    parser = argparse.ArgumentParser(description="Inspect saved model runs")
    parser.add_argument("--history", action="store_true", help="recorded runs, newest first")
    parser.parse_args(argv)
    with connect() as connection:
        print(load_runs(connection).to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
