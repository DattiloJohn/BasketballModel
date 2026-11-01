"""Fetch the NBA league schedule into ``bronze.nba_schedule``.

stats.nba.com's ``scheduleleaguev2`` endpoint lists every game of a season — played and still to
come — with its tip-off time, home and away teams, arena and an ``isNeutral`` flag. The model
reads it for the games not played yet (``silver.upcoming_games``), which the game logs do not have.

A schedule changes (results, postponements, playoff games added as series are set), so it is a
snapshot: loading a season replaces that season's rows instead of appending.

    python -m src.nba.fetch_schedule --seasons 2026

Seasons are named by the year they start (``2026`` = 2026-27). Past schedules leave ``isNeutral``
false even for neutral-site games, so only the current season's flag is trusted (README §9).
"""

from __future__ import annotations

import argparse
import sys
import time
from collections.abc import Callable, Sequence
from datetime import datetime
from typing import Final, TypeAlias

import duckdb
import pandas as pd
import requests
from pydantic import BaseModel, ConfigDict, Field
from pydantic.alias_generators import to_camel

from src.core.config import get_logger
from src.core.http_client import RetryPolicy, with_retries
from src.core.sql_helpers import SqlText, count_rows
from src.nba.stats_api import season_label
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

TABLE: Final[str] = "bronze.nba_schedule"
RETRY_POLICY: Final[RetryPolicy] = RetryPolicy(
    attempts=4, first_wait_seconds=5.0, growth="exponential", max_wait_seconds=60.0
)
REQUEST_TIMEOUT_SECONDS: Final[int] = 60
DEFAULT_PAUSE_SECONDS: Final[float] = 1.0

SCHEDULE_BUILD: Final[TableBuild] = TableBuild(
    table=TABLE,
    layer="bronze",
    sources=("src/nba/fetch_schedule.py",),
    builder="python -m src.nba.fetch_schedule --seasons <seasons>",
)

COLUMNS: Final[dict[str, str]] = {
    "game_id": "VARCHAR",
    "season": "INTEGER",
    "game_status": "INTEGER",
    "game_status_text": "VARCHAR",
    "game_label": "VARCHAR",
    "game_date_est": "DATE",
    "tipoff_utc": "TIMESTAMP",
    "home_team_id": "BIGINT",
    "away_team_id": "BIGINT",
    "home_team": "VARCHAR",
    "away_team": "VARCHAR",
    "is_neutral": "BOOLEAN",
    "arena_name": "VARCHAR",
    "arena_city": "VARCHAR",
    "postponed_status": "VARCHAR",
    "if_necessary": "VARCHAR",
    FETCHED_AT: "TIMESTAMPTZ",
}
"""Stored column -> DuckDB type, in table order (``fetched_at``: when the row was fetched, UTC)."""

FINAL_STATUS: Final[int] = 3
"""``gameStatus`` of a finished game (1 = scheduled, 2 = in progress)."""


# ---------------------------------------------------------------------------
# API payload models
# ---------------------------------------------------------------------------
class ScheduleModel(BaseModel):
    """Base for schedule payloads: camelCase JSON, strict types, unknown fields ignored."""

    model_config = ConfigDict(
        strict=True, frozen=True, extra="ignore", alias_generator=to_camel, populate_by_name=True
    )


class ScheduleTeam(ScheduleModel):
    """One side of a scheduled game. ``team_id`` is 0 while a playoff opponent is unknown."""

    team_id: int
    team_tricode: str | None = None


class ScheduledGame(ScheduleModel):
    """One game in the schedule."""

    game_id: str
    game_status: int
    game_status_text: str
    game_label: str = ""
    game_date_est: str
    game_date_time_utc: str = Field(alias="gameDateTimeUTC")
    home_team: ScheduleTeam
    away_team: ScheduleTeam
    is_neutral: bool = False
    arena_name: str | None = None
    arena_city: str | None = None
    postponed_status: str | None = None
    if_necessary: str | None = None


class GameDate(ScheduleModel):
    """The games on one date."""

    games: list[ScheduledGame] = Field(default_factory=list)


class LeagueSchedule(ScheduleModel):
    """The season's dates."""

    game_dates: list[GameDate] = Field(default_factory=list)


class ScheduleResponse(ScheduleModel):
    """``/stats/scheduleleaguev2`` response."""

    league_schedule: LeagueSchedule


ScheduleFetcher: TypeAlias = Callable[[int], object]
"""Returns the decoded JSON for a season (the network call; tests pass a fake)."""


# ---------------------------------------------------------------------------
# HTTP
# ---------------------------------------------------------------------------
def fetch_payload_from_api(season: int) -> object:
    """Call ``scheduleleaguev2`` through ``nba_api`` and return the decoded JSON."""
    from nba_api.stats.endpoints import scheduleleaguev2  # imported here: slow, network-only

    endpoint = scheduleleaguev2.ScheduleLeagueV2(
        season=season_label(season), timeout=REQUEST_TIMEOUT_SECONDS
    )
    payload: object = endpoint.get_dict()
    return payload


def fetch_schedule(
    season: int, fetch_payload: ScheduleFetcher = fetch_payload_from_api
) -> pd.DataFrame:
    """One season's schedule, one row per game, in the stored columns.

    Raises:
        requests.RequestException: If every attempt failed.
        pydantic.ValidationError: If the response has an unexpected shape.
    """

    def attempt(_attempt: int) -> object:
        return fetch_payload(season)

    payload = with_retries(attempt, RETRY_POLICY, (requests.RequestException, ValueError))
    return schedule_frame(ScheduleResponse.model_validate(payload), season)


def schedule_frame(schedule: ScheduleResponse, season: int) -> pd.DataFrame:
    """Flatten the schedule into rows (a game listed under two dates is kept once)."""
    rows = [
        {
            "game_id": game.game_id,
            "season": season,
            "game_status": game.game_status,
            "game_status_text": game.game_status_text,
            "game_label": game.game_label,
            "game_date_est": game.game_date_est[:10],
            "tipoff_utc": game.game_date_time_utc.rstrip("Z"),
            "home_team_id": game.home_team.team_id,
            "away_team_id": game.away_team.team_id,
            "home_team": game.home_team.team_tricode,
            "away_team": game.away_team.team_tricode,
            "is_neutral": game.is_neutral,
            "arena_name": game.arena_name,
            "arena_city": game.arena_city,
            "postponed_status": game.postponed_status,
            "if_necessary": game.if_necessary,
        }
        for game_date in schedule.league_schedule.game_dates
        for game in game_date.games
    ]
    frame = pd.DataFrame(rows, columns=[column for column in COLUMNS if column != FETCHED_AT])
    return frame.drop_duplicates(subset="game_id", keep="last").reset_index(drop=True)


# ---------------------------------------------------------------------------
# Warehouse load
# ---------------------------------------------------------------------------
def create_table_sql() -> SqlText:
    """``CREATE TABLE IF NOT EXISTS`` for ``bronze.nba_schedule`` with its declared types."""
    columns = ",\n    ".join(f"{name} {sql_type}" for name, sql_type in COLUMNS.items())
    return f"CREATE TABLE IF NOT EXISTS {TABLE} (\n    {columns}\n)"


def load_into(
    connection: duckdb.DuckDBPyConnection,
    schedules: pd.DataFrame,
    fetched_at: datetime | None = None,
) -> int:
    """Replace the fetched seasons' rows of ``bronze.nba_schedule``; return the rows written.

    The rows are stamped ``fetched_at`` (now, in UTC, by default).
    """
    connection.execute("CREATE SCHEMA IF NOT EXISTS bronze")
    connection.execute(create_table_sql())
    add_fetched_at(connection, TABLE)
    seasons = sorted({int(season) for season in schedules["season"]})
    projection = ", ".join(f"CAST({name} AS {sql_type})" for name, sql_type in COLUMNS.items())
    schedules = schedules.assign(**{FETCHED_AT: fetched_at or utc_now()})
    connection.register("_nba_schedule", schedules)
    try:
        connection.execute("BEGIN TRANSACTION")
        connection.execute(f"DELETE FROM {TABLE} WHERE list_contains(?, season)", [seasons])
        connection.execute(
            f"INSERT INTO {TABLE} ({', '.join(COLUMNS)}) SELECT {projection} FROM _nba_schedule"
        )
        connection.execute("COMMIT")
    except duckdb.Error:
        connection.execute("ROLLBACK")
        raise
    finally:
        connection.unregister("_nba_schedule")
    written = len(schedules)
    record_ingest(connection, "nba_stats_api", f"scheduleleaguev2 seasons {seasons}", written)
    record_build(connection, SCHEDULE_BUILD)
    return written


def fetch_schedules(
    seasons: Sequence[int],
    fetch_payload: ScheduleFetcher = fetch_payload_from_api,
    pause_seconds: float = DEFAULT_PAUSE_SECONDS,
    sleep: Callable[[float], None] = time.sleep,
) -> pd.DataFrame:
    """Every requested season's schedule, stacked."""
    frames: list[pd.DataFrame] = []
    for position, season in enumerate(seasons):
        if position and pause_seconds > 0:
            sleep(pause_seconds)
        frame = fetch_schedule(season, fetch_payload)
        logger.info("  %s schedule %8s games", season_label(season), f"{len(frame):,}")
        frames.append(frame)
    return pd.concat(frames, ignore_index=True)


def main(argv: list[str] | None = None) -> int:
    """Fetch ``--seasons`` schedules from stats.nba.com into ``bronze.nba_schedule``."""
    parser = argparse.ArgumentParser(description="Fetch the NBA schedule into the warehouse")
    parser.add_argument(
        "--seasons", type=int, nargs="+", required=True, help="start years, e.g. 2026 = 2026-27"
    )
    parser.add_argument("--pause", type=float, default=DEFAULT_PAUSE_SECONDS)
    arguments = parser.parse_args(argv)
    schedules = fetch_schedules(arguments.seasons, pause_seconds=arguments.pause)
    with connect() as connection:
        bootstrap(connection)
        written = load_into(connection, schedules)
        total = count_rows(connection, TABLE)
    print(f"\n{TABLE}: wrote {written:,} games for {arguments.seasons} ({total:,} stored)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
