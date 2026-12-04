"""When each game-day input was updated: the times a backtest X hours before tip-off relies on.

Everything that can change on the day of a game is registered in :data:`GAME_DAY_SOURCES` with
the column that says when it was written:

* the stats.nba.com tables (game logs, advanced logs, player bio, schedule) carry ``fetched_at``,
  the UTC time of the fetch that wrote each row;
* the ESPN injury report keeps one snapshot per fetch (``fetched_at``) and the Odds API one per
  hour (``snapshot_ts``);
* ``meta.game_predictions`` records when each prediction was made (``predicted_at``), the game's
  tip-off and the latest input time it could have used (``inputs_as_of``).

Rows fetched before the stamps existed have no time. They are **legacy** (counted, not an issue)
when the row's own date is before :data:`STAMPED_SINCE`; any other row without a time fails
``warehouse --validate``, as does a time in the future, a prediction made at or after tip-off or
one made before its inputs were loaded. A daily-update fetch that writes an unregistered table
fails too, so a new game-day source cannot arrive without a time.

:func:`prediction_at_lead` reads the predictions back as the ROI backtest needs them: for each
game, the latest prediction made at least ``lead`` minutes before tip-off.

    python -m src.warehouse.warehouse --validate   # includes these checks
    python -m src.warehouse.warehouse --check      # latest time and legacy rows per source
"""

from __future__ import annotations

from collections.abc import Iterable
from datetime import date, datetime, timedelta
from typing import Final, Literal, NamedTuple, TypeAlias

import duckdb
import pandas as pd
from pydantic import BaseModel, ConfigDict

from src.core.sql_helpers import fetch_count
from src.warehouse.warehouse_meta import FETCHED_AT, utc_now

SourceKind: TypeAlias = Literal["appended", "replaced", "snapshot"]
"""``appended``: rows are added once and never changed; ``replaced``: a fetch rewrites its
season, stamping every row again; ``snapshot``: every fetch is kept whole."""

STAMPED_SINCE: Final[date] = date(2026, 10, 31)
"""The first day fetches were stamped. A row dated earlier with no time is legacy."""
PREDICTIONS_TABLE: Final[str] = "meta.game_predictions"
PROP_PREDICTIONS_TABLE: Final[str] = "meta.player_prop_predictions"
FUTURE_TOLERANCE: Final[timedelta] = timedelta(minutes=5)
"""Clock skew allowed before a time counts as in the future."""


class TimedSource(BaseModel):
    """A table that can change on a game day and the column that says when each row was written."""

    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")

    table: str
    time_column: str
    kind: SourceKind
    row_date: str | None = None
    """SQL for the row's own date. A row dated before :data:`STAMPED_SINCE` may lack a time
    (legacy); ``None`` means every row must have one."""
    model_input: bool = True
    """The model reads it (its latest time bounds a prediction's ``inputs_as_of``)."""


def _stats_source(
    table: str, kind: SourceKind = "appended", row_date: str = "game_date"
) -> TimedSource:
    return TimedSource(table=table, time_column=FETCHED_AT, kind=kind, row_date=row_date)


GAME_DAY_SOURCES: Final[tuple[TimedSource, ...]] = (
    _stats_source("bronze.nba_team_game_log"),
    _stats_source("bronze.nba_player_game_log"),
    _stats_source("bronze.nba_team_advanced"),
    _stats_source("bronze.nba_team_misc"),
    _stats_source("bronze.nba_team_scoring"),
    _stats_source("bronze.nba_player_advanced"),
    _stats_source("bronze.nba_player_bio", "replaced", "make_date(season + 1, 6, 30)"),
    _stats_source("bronze.nba_schedule", "replaced", "game_date_est"),
    TimedSource(table="bronze.espn_injury_reports", time_column=FETCHED_AT, kind="snapshot"),
    TimedSource(
        table="bronze.odds_api_snapshots", time_column="snapshot_ts", kind="snapshot",
        model_input=False,
    ),
    TimedSource(
        table="bronze.odds_api_player_prop_snapshots", time_column="snapshot_ts", kind="snapshot",
        row_date="CAST(cutoff_ts AS DATE)", model_input=False,
    ),
    TimedSource(
        table=PREDICTIONS_TABLE, time_column="predicted_at", kind="appended", model_input=False
    ),
    TimedSource(
        table=PROP_PREDICTIONS_TABLE, time_column="predicted_at", kind="appended",
        model_input=False,
    ),
    TimedSource(table="meta.ingest_log", time_column="loaded_at", kind="appended", model_input=False),
)  # fmt: skip
"""Every game-day source, with its time column. Add a new source here before fetching it."""


class TimingIssue(NamedTuple):
    """One problem with a source's times."""

    table: str
    check: str
    detail: str


class SourceTiming(NamedTuple):
    """A source's times: the latest, and how many rows have one."""

    table: str
    time_column: str
    latest: datetime | None
    stamped: int
    legacy: int
    """Rows dated before :data:`STAMPED_SINCE` without a time."""


def _exists(connection: duckdb.DuckDBPyConnection, table: str) -> bool:
    schema, name = table.split(".")
    return (
        fetch_count(
            connection,
            "SELECT count(*) FROM information_schema.tables "
            "WHERE table_schema = ? AND table_name = ?",
            [schema, name],
        )
        > 0
    )


def column_types(connection: duckdb.DuckDBPyConnection, table: str) -> dict[str, str]:
    """``table``'s column -> DuckDB type (empty if the table does not exist)."""
    schema, name = table.split(".")
    rows = connection.execute(
        "SELECT column_name, data_type FROM information_schema.columns "
        "WHERE table_schema = ? AND table_name = ?",
        [schema, name],
    ).fetchall()
    return {str(column): str(data_type) for column, data_type in rows}


def _legacy_sql(source: TimedSource) -> str:
    """SQL condition: a row without a time that is allowed (dated before the stamps)."""
    if source.row_date is None:
        return "FALSE"
    return f"({source.row_date}) < DATE '{STAMPED_SINCE}'"


def source_timing(
    connection: duckdb.DuckDBPyConnection, source: TimedSource
) -> SourceTiming | None:
    """``source``'s latest time and stamped and legacy row counts (``None`` if not readable)."""
    if source.time_column not in column_types(connection, source.table):
        return None
    latest, stamped, legacy = connection.execute(
        f"SELECT max({source.time_column}), count({source.time_column}), "
        f"count(*) FILTER (WHERE {source.time_column} IS NULL AND {_legacy_sql(source)}) "
        f"FROM {source.table}"
    ).fetchone() or (None, 0, 0)
    return SourceTiming(source.table, source.time_column, latest, int(stamped), int(legacy))


def timing_report(
    connection: duckdb.DuckDBPyConnection, sources: Iterable[TimedSource] = GAME_DAY_SOURCES
) -> list[SourceTiming]:
    """:func:`source_timing` of every registered source that exists."""
    report = []
    for source in sources:
        timing = source_timing(connection, source)
        if timing is not None:
            report.append(timing)
    return report


def _source_issues(
    connection: duckdb.DuckDBPyConnection, source: TimedSource, now: datetime
) -> list[TimingIssue]:
    types = column_types(connection, source.table)
    if not types:
        return []  # a missing table is the contracts' issue (warehouse --validate)
    column = source.time_column
    if column not in types:
        return [TimingIssue(source.table, "time column", f"no {column} column")]
    if types[column] != "TIMESTAMP WITH TIME ZONE":
        return [
            TimingIssue(source.table, "time type", f"{column} is {types[column]}, not TIMESTAMPTZ")
        ]
    issues = []
    unstamped = fetch_count(
        connection,
        f"SELECT count(*) FROM {source.table} WHERE {column} IS NULL AND NOT {_legacy_sql(source)}",
    )
    if unstamped:
        issues.append(TimingIssue(source.table, "unstamped", f"{unstamped} rows without {column}"))
    future = fetch_count(
        connection,
        f"SELECT count(*) FROM {source.table} WHERE {column} > ?",
        [now + FUTURE_TOLERANCE],
    )
    if future:
        issues.append(TimingIssue(source.table, "future", f"{future} rows with {column} after now"))
    return issues


def prediction_issues(
    connection: duckdb.DuckDBPyConnection,
    tables: Iterable[str] = (PREDICTIONS_TABLE, PROP_PREDICTIONS_TABLE),
) -> list[TimingIssue]:
    """Predictions made at or after tip-off, or before the latest input they could have used.

    Checks each saved-predictions table that exists (the game and the player prop predictions).
    """
    issues = []
    checks = (
        ("tipoff_utc", "after tip-off", "predicted_at >= tipoff_utc", "made at or after tip-off"),
        ("inputs_as_of", "inputs after", "inputs_as_of > predicted_at", "made before their inputs"),
    )
    for table in tables:
        columns = column_types(connection, table)
        for column, check, condition, detail in checks:
            if column not in columns:
                continue
            count = fetch_count(connection, f"SELECT count(*) FROM {table} WHERE {condition}")
            if count:
                issues.append(TimingIssue(table, check, f"{count} predictions {detail}"))
    return issues


def timing_issues(
    connection: duckdb.DuckDBPyConnection,
    sources: Iterable[TimedSource] = GAME_DAY_SOURCES,
    now: datetime | None = None,
) -> list[TimingIssue]:
    """Every registered source's time problems, then the predictions' order problems."""
    moment = now or utc_now()
    issues = [issue for source in sources for issue in _source_issues(connection, source, moment)]
    return issues + prediction_issues(connection)


def coverage_issues(
    written: Iterable[str], sources: Iterable[TimedSource] = GAME_DAY_SOURCES
) -> list[TimingIssue]:
    """Tables a daily-update fetch writes that are not registered in :data:`GAME_DAY_SOURCES`."""
    registered = {source.table for source in sources}
    return [
        TimingIssue(table, "registered", "a game-day fetch writes it; add it to GAME_DAY_SOURCES")
        for table in sorted(set(written) - registered)
    ]


def latest_input_time(
    connection: duckdb.DuckDBPyConnection, sources: Iterable[TimedSource] = GAME_DAY_SOURCES
) -> datetime | None:
    """The latest time over the sources the model reads: no prediction may come before it."""
    times = [
        timing.latest
        for source in sources
        if source.model_input
        for timing in [source_timing(connection, source)]
        if timing is not None and timing.latest is not None
    ]
    return max(times) if times else None


def prediction_at_lead(
    connection: duckdb.DuckDBPyConnection, lead_minutes: int, model: str | None = None
) -> pd.DataFrame:
    """Each game's latest logged prediction made at least ``lead_minutes`` before tip-off.

    A game's tip-off is the one its latest prediction recorded (the schedule can move it).

    Returns:
        ``game_id, model, home_win_probability, predicted_at, tipoff_utc``, one row per game and
        model; empty when nothing was logged in time (or the table has no tip-offs yet).
    """
    columns = ["game_id", "model", "home_win_probability", "predicted_at", "tipoff_utc"]
    if "tipoff_utc" not in column_types(connection, PREDICTIONS_TABLE):
        return pd.DataFrame(columns=columns)
    model_filter = "AND model = $model" if model is not None else ""
    parameters: dict[str, object] = {"lead": lead_minutes}
    if model is not None:
        parameters["model"] = model
    predictions: pd.DataFrame = connection.execute(
        f"""
        WITH timed AS (
            SELECT game_id, model, home_win_probability, predicted_at,
                   max_by(tipoff_utc, predicted_at) OVER (PARTITION BY game_id) AS tipoff_utc
            FROM {PREDICTIONS_TABLE}
            WHERE tipoff_utc IS NOT NULL {model_filter}
        )
        SELECT {", ".join(columns)} FROM timed
        WHERE predicted_at <= tipoff_utc - to_minutes(CAST($lead AS BIGINT))
        QUALIFY row_number() OVER (PARTITION BY game_id, model ORDER BY predicted_at DESC) = 1
        ORDER BY game_id, model
        """,
        parameters,
    ).df()
    return predictions
