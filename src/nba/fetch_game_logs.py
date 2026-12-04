"""Fetch NBA team and player game logs into ``bronze.nba_team_game_log`` and ``bronze.nba_player_game_log``.

stats.nba.com's ``leaguegamelog`` endpoint returns a whole season in one response: one row per
team per game (``PlayerOrTeam=T``) or one row per player per game (``PlayerOrTeam=P``), each with
the box-score line. This pulls the regular season, the play-in and the playoffs for the requested
seasons. Loading is idempotent: rows whose key is already stored are skipped, so re-running a
season in progress adds only its new games. A game fetched while it was being played is listed
with the box score so far and no result (``wl``); its rows are replaced once a fetch has the
result.

    python -m src.nba.fetch_game_logs --seasons 2015 2016 2017
    python -m src.nba.fetch_game_logs --seasons 2026 --kinds team

Seasons are named by the year they start (``2024`` = 2024-25). Payloads are validated by the
Pydantic models below, and every column is cast to a declared type on load, so a changed
response fails loudly instead of loading a silently wrong row.
"""

from __future__ import annotations

import argparse
import sys
import time
from collections.abc import Callable, Sequence
from datetime import datetime
from typing import Any, Final, Literal, TypeAlias

import duckdb
import pandas as pd
import requests
from pydantic import BaseModel, ConfigDict, Field

from src.core.config import get_logger
from src.core.http_client import RetryPolicy, with_retries
from src.core.sql_helpers import SqlText, count_rows
from src.nba.stats_api import (
    SEASON_TYPES,
    SeasonType,
    is_season_type_game,
    season_label,
    season_types_for,
)
from src.warehouse.warehouse import bootstrap, connect
from src.warehouse.warehouse_meta import (
    FETCHED_AT,
    TableBuild,
    add_fetched_at,
    record_build,
    record_ingest,
    utc_now,
)

logger = get_logger(__name__)

LogKind: TypeAlias = Literal["team", "player"]
"""Which game log: one row per team per game, or one row per player per game."""
LOG_KINDS: Final[tuple[LogKind, ...]] = ("team", "player")

RETRY_POLICY: Final[RetryPolicy] = RetryPolicy(
    attempts=4, first_wait_seconds=5.0, growth="exponential", max_wait_seconds=60.0
)
"""Four tries, waiting 5, 10 and 20 seconds: stats.nba.com throttles bursts and times out."""
REQUEST_TIMEOUT_SECONDS: Final[int] = 60
DEFAULT_PAUSE_SECONDS: Final[float] = 1.0
"""Pause between requests, to stay under stats.nba.com's rate limit."""

# ---------------------------------------------------------------------------
# Bronze schemas
# ---------------------------------------------------------------------------
_SHARED_LEADING: Final[dict[str, str]] = {
    "SEASON_ID": "VARCHAR",
    "TEAM_ID": "BIGINT",
    "TEAM_ABBREVIATION": "VARCHAR",
    "TEAM_NAME": "VARCHAR",
    "GAME_ID": "VARCHAR",
    "GAME_DATE": "DATE",
    "MATCHUP": "VARCHAR",
    "WL": "VARCHAR",
    "MIN": "DOUBLE",
}
_BOX_SCORE: Final[dict[str, str]] = {
    "FGM": "INTEGER",
    "FGA": "INTEGER",
    "FG_PCT": "DOUBLE",
    "FG3M": "INTEGER",
    "FG3A": "INTEGER",
    "FG3_PCT": "DOUBLE",
    "FTM": "INTEGER",
    "FTA": "INTEGER",
    "FT_PCT": "DOUBLE",
    "OREB": "INTEGER",
    "DREB": "INTEGER",
    "REB": "INTEGER",
    "AST": "INTEGER",
    "STL": "INTEGER",
    "BLK": "INTEGER",
    "TOV": "INTEGER",
    "PF": "INTEGER",
    "PTS": "INTEGER",
    "PLUS_MINUS": "DOUBLE",
}

API_COLUMNS: Final[dict[LogKind, dict[str, str]]] = {
    "team": {**_SHARED_LEADING, **_BOX_SCORE, "VIDEO_AVAILABLE": "INTEGER"},
    "player": {
        "PLAYER_ID": "BIGINT",
        "PLAYER_NAME": "VARCHAR",
        **_SHARED_LEADING,
        **_BOX_SCORE,
        "FANTASY_PTS": "DOUBLE",
        "VIDEO_AVAILABLE": "INTEGER",
    },
}
"""API header -> DuckDB type of each stored column, per log. Stored names are lower case."""

ADDED_COLUMNS: Final[dict[str, str]] = {
    "season": "INTEGER",
    "season_type": "VARCHAR",
    FETCHED_AT: "TIMESTAMPTZ",
}
"""Columns the loader adds: the season's start year, the API's season type and the fetch time."""

TABLES: Final[dict[LogKind, str]] = {
    "team": "bronze.nba_team_game_log",
    "player": "bronze.nba_player_game_log",
}
TABLE_KEYS: Final[dict[LogKind, tuple[str, ...]]] = {
    "team": ("game_id", "team_id"),
    "player": ("game_id", "player_id"),
}
"""Each table's grain: a row is new when this key is not yet stored."""

GAME_LOG_BUILDS: Final[dict[LogKind, TableBuild]] = {
    kind: TableBuild(
        table=TABLES[kind],
        layer="bronze",
        sources=("src/nba/fetch_game_logs.py",),
        builder=f"python -m src.nba.fetch_game_logs --seasons <seasons> --kinds {kind}",
    )
    for kind in LOG_KINDS
}


class GameLogShapeError(ValueError):
    """Raised when a game-log response lacks the result set or a column the table needs."""


# ---------------------------------------------------------------------------
# API payload models
# ---------------------------------------------------------------------------
class StatsApiModel(BaseModel):
    """Base for stats.nba.com payloads: strict types, unknown fields ignored."""

    model_config = ConfigDict(strict=True, frozen=True, extra="ignore", populate_by_name=True)


class ResultSet(StatsApiModel):
    """One named table in a response: its column headers and its rows."""

    name: str
    headers: list[str]
    row_set: list[list[Any]] = Field(alias="rowSet")


class GameLogResponse(StatsApiModel):
    """``/stats/leaguegamelog`` response."""

    result_sets: list[ResultSet] = Field(alias="resultSets")

    def game_log(self) -> ResultSet:
        """The ``LeagueGameLog`` result set.

        Raises:
            GameLogShapeError: If the response does not contain it.
        """
        for result_set in self.result_sets:
            if result_set.name == "LeagueGameLog":
                return result_set
        raise GameLogShapeError("response has no LeagueGameLog result set")


class GameLogRequest(BaseModel):
    """One ``leaguegamelog`` request: a season, a season type and a log kind."""

    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")

    season: int
    season_type: SeasonType
    kind: LogKind

    def describe(self) -> str:
        """Short label for logs, e.g. ``2024-25 Playoffs team``."""
        return f"{season_label(self.season)} {self.season_type} {self.kind}"


PayloadFetcher: TypeAlias = Callable[[GameLogRequest], object]
"""Returns the decoded JSON for a request (the network call; tests pass a fake)."""


# ---------------------------------------------------------------------------
# HTTP
# ---------------------------------------------------------------------------
def fetch_payload_from_api(request: GameLogRequest) -> object:
    """Call ``leaguegamelog`` through ``nba_api`` and return the decoded JSON."""
    from nba_api.stats.endpoints import leaguegamelog  # imported here: slow, network-only

    endpoint = leaguegamelog.LeagueGameLog(
        season=season_label(request.season),
        season_type_all_star=request.season_type,
        player_or_team_abbreviation="T" if request.kind == "team" else "P",
        timeout=REQUEST_TIMEOUT_SECONDS,
    )
    payload: object = endpoint.get_dict()
    return payload


def fetch_game_log(
    request: GameLogRequest, fetch_payload: PayloadFetcher = fetch_payload_from_api
) -> pd.DataFrame:
    """One season's game log as a frame with the stored column names and the added columns.

    Raises:
        requests.RequestException: If every attempt failed.
        pydantic.ValidationError: If the response has an unexpected shape.
        GameLogShapeError: If the game log or a needed column is missing.
    """

    def attempt(_attempt: int) -> object:
        return fetch_payload(request)

    def log_retry(attempt_number: int, error: Exception, wait: float) -> None:
        logger.warning(
            "  %s: attempt %s failed (%s); retrying in %.0fs",
            request.describe(),
            attempt_number,
            error,
            wait,
        )

    payload = with_retries(
        attempt, RETRY_POLICY, (requests.RequestException, ValueError), on_retry=log_retry
    )
    return game_log_frame(GameLogResponse.model_validate(payload).game_log(), request)


def game_log_frame(result_set: ResultSet, request: GameLogRequest) -> pd.DataFrame:
    """The declared columns of ``result_set`` (lower-cased) plus ``season`` and ``season_type``.

    Only the request's own season type's games are kept (``stats_api.SEASON_TYPE_CODES``): the
    Cup log repeats the Cup's regular-season games. Columns the API sends beyond the declared
    ones are dropped (and logged): bronze keeps a fixed schema so a new API column cannot change
    a table's shape between loads.

    Raises:
        GameLogShapeError: If a declared column is missing.
    """
    declared = API_COLUMNS[request.kind]
    missing = [header for header in declared if header not in result_set.headers]
    if missing:
        raise GameLogShapeError(f"{request.describe()}: missing columns {missing}")
    extra = [header for header in result_set.headers if header not in declared]
    if extra:
        logger.info("  %s: ignoring new API columns %s", request.describe(), extra)
    frame = pd.DataFrame(result_set.row_set, columns=result_set.headers)[list(declared)]
    frame.columns = [header.lower() for header in declared]
    frame["season"] = request.season
    frame["season_type"] = request.season_type
    own_games = [
        is_season_type_game(str(game_id), request.season_type) for game_id in frame["game_id"]
    ]
    return frame[own_games].reset_index(drop=True)


def requests_for(
    seasons: Sequence[int],
    kinds: Sequence[LogKind] = LOG_KINDS,
    season_types: Sequence[SeasonType] = SEASON_TYPES,
) -> list[GameLogRequest]:
    """Every request needed for ``seasons``, skipping season types a season did not have."""
    return [
        GameLogRequest(season=season, season_type=season_type, kind=kind)
        for kind in kinds
        for season in seasons
        for season_type in season_types_for(season)
        if season_type in season_types
    ]


def fetch_game_logs(
    requests_to_make: Sequence[GameLogRequest],
    fetch_payload: PayloadFetcher = fetch_payload_from_api,
    pause_seconds: float = DEFAULT_PAUSE_SECONDS,
    sleep: Callable[[float], None] = time.sleep,
) -> dict[LogKind, pd.DataFrame]:
    """Run every request, pausing between them, and stack the results per log kind.

    A season type with no games yet (the playoffs of a season in progress) yields no rows.
    """
    frames: dict[LogKind, list[pd.DataFrame]] = {kind: [] for kind in LOG_KINDS}
    for position, request in enumerate(requests_to_make):
        if position and pause_seconds > 0:
            sleep(pause_seconds)
        frame = fetch_game_log(request, fetch_payload)
        logger.info("  %-32s %8s rows", request.describe(), f"{len(frame):,}")
        if not frame.empty:
            frames[request.kind].append(frame)
    return {
        kind: pd.concat(kind_frames, ignore_index=True)
        for kind, kind_frames in frames.items()
        if kind_frames
    }


# ---------------------------------------------------------------------------
# Warehouse load
# ---------------------------------------------------------------------------
def stored_columns(kind: LogKind) -> dict[str, str]:
    """Stored column name -> DuckDB type, in table order."""
    columns = {header.lower(): sql_type for header, sql_type in API_COLUMNS[kind].items()}
    return {**columns, **ADDED_COLUMNS}


def create_table_sql(kind: LogKind) -> SqlText:
    """``CREATE TABLE IF NOT EXISTS`` for the kind's bronze table, with its declared types."""
    columns = ",\n    ".join(
        f"{name} {sql_type}" for name, sql_type in stored_columns(kind).items()
    )
    return f"CREATE TABLE IF NOT EXISTS {TABLES[kind]} (\n    {columns}\n)"


def insert_new_rows_sql(kind: LogKind, staged: str) -> SqlText:
    """Insert rows of the registered frame ``staged`` whose key is not yet stored.

    Each column is cast to its declared type (a value that does not fit fails the load), and
    a key repeated inside the fetched rows is inserted once.
    """
    columns = stored_columns(kind)
    projection = ", ".join(
        f"CAST({name} AS {sql_type}) AS {name}" for name, sql_type in columns.items()
    )
    key = ", ".join(TABLE_KEYS[kind])
    return f"""
        INSERT INTO {TABLES[kind]} ({", ".join(columns)})
        SELECT * FROM (SELECT {projection} FROM {staged}) AS fetched
        ANTI JOIN {TABLES[kind]} AS stored USING ({key})
        QUALIFY row_number() OVER (PARTITION BY {key}) = 1
    """


def unfinished_games_sql(kind: LogKind, staged: str) -> SqlText:
    """The games stored without a result that the registered frame ``staged`` has a result for.

    A log fetched while a game is being played lists it with the box score so far and no ``wl``;
    the game's stored rows are replaced once a fetch has the final box score.
    """
    return f"""
        SELECT DISTINCT game_id FROM {TABLES[kind]} WHERE wl IS NULL
        INTERSECT
        SELECT DISTINCT CAST(game_id AS VARCHAR) FROM {staged} WHERE wl IS NOT NULL
    """


def delete_unfinished_games(
    connection: duckdb.DuckDBPyConnection, kind: LogKind, staged: str
) -> list[str]:
    """Delete every stored row of :func:`unfinished_games_sql`'s games; return their ids."""
    games = sorted(
        row[0] for row in connection.execute(unfinished_games_sql(kind, staged)).fetchall()
    )
    if games:
        connection.execute(
            f"DELETE FROM {TABLES[kind]} WHERE game_id IN ({', '.join('?' for _ in games)})", games
        )
        logger.info("  %s: replacing %d games stored mid-game: %s", kind, len(games), games)
    return games


def load_into(
    connection: duckdb.DuckDBPyConnection,
    kind: LogKind,
    fetched: pd.DataFrame,
    replace: bool = False,
    fetched_at: datetime | None = None,
) -> int:
    """Insert fetched rows into the kind's bronze table and return the rows written.

    Idempotent: rows whose key is already stored are skipped, except a game stored without a
    result (fetched while it was being played), whose rows are replaced once the fetch has its
    result. New rows are stamped with ``fetched_at`` (now, in UTC, by default). The build is
    recorded only when rows were written, so a no-op run leaves downstream tables fresh.
    """
    table = TABLES[kind]
    connection.execute("CREATE SCHEMA IF NOT EXISTS bronze")
    if replace:
        connection.execute(f"DROP TABLE IF EXISTS {table}")
    connection.execute(create_table_sql(kind))
    add_fetched_at(connection, table)
    fetched = fetched.assign(**{FETCHED_AT: fetched_at or utc_now()})
    connection.register("_nba_fetched", fetched)
    try:
        delete_unfinished_games(connection, kind, "_nba_fetched")
        rows_before = count_rows(connection, table)
        connection.execute(insert_new_rows_sql(kind, "_nba_fetched"))
    finally:
        connection.unregister("_nba_fetched")
    inserted = count_rows(connection, table) - rows_before
    record_ingest(
        connection, "nba_stats_api", f"leaguegamelog {kind} ({len(fetched)} fetched)", inserted
    )
    if inserted:
        record_build(connection, GAME_LOG_BUILDS[kind])
    return inserted


def load_to_warehouse(
    logs: dict[LogKind, pd.DataFrame], replace: bool = False
) -> dict[LogKind, int]:
    """Open the warehouse and :func:`load_into` it for every fetched log."""
    fetched_at = utc_now()
    with connect() as connection:
        bootstrap(connection)
        return {
            kind: load_into(connection, kind, frame, replace=replace, fetched_at=fetched_at)
            for kind, frame in logs.items()
        }


def main(argv: list[str] | None = None) -> int:
    """Fetch ``--seasons`` game logs from stats.nba.com into the bronze game-log tables."""
    parser = argparse.ArgumentParser(description="Fetch NBA game logs into the warehouse")
    parser.add_argument(
        "--seasons", type=int, nargs="+", required=True, help="start years, e.g. 2024 = 2024-25"
    )
    parser.add_argument("--kinds", nargs="+", choices=LOG_KINDS, default=list(LOG_KINDS))
    parser.add_argument(
        "--season-types", nargs="+", choices=SEASON_TYPES, default=list(SEASON_TYPES)
    )
    parser.add_argument("--pause", type=float, default=DEFAULT_PAUSE_SECONDS)
    parser.add_argument(
        "--replace", action="store_true", help="drop the tables first instead of appending"
    )
    arguments = parser.parse_args(argv)

    logs = fetch_game_logs(
        requests_for(arguments.seasons, arguments.kinds, arguments.season_types),
        pause_seconds=arguments.pause,
    )
    if not logs:
        print("\nnothing fetched")
        return 0
    inserted = load_to_warehouse(logs, replace=arguments.replace)
    print()
    for kind, frame in logs.items():
        print(
            f"{TABLES[kind]}: inserted {inserted[kind]:,} new rows "
            f"({len(frame) - inserted[kind]:,} already present)"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
