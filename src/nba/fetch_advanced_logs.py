"""Fetch season-wide advanced game logs and player bios from stats.nba.com.

``TeamGameLogs`` and ``PlayerGameLogs`` take a measure type and return a whole season of per-game
rows in one request, so the advanced box score costs one request per season, season type and
measure (not one per game). Loaded, one table per measure:

    bronze.nba_team_advanced    team ratings, PIE, TS%, assist and rebound rates, possessions
    bronze.nba_team_misc        paint, fast-break, second-chance and off-turnover points, both sides
    bronze.nba_team_scoring     shot and assist mix (share of FGA from three, unassisted makes …)
    bronze.nba_player_advanced  each player's on-court ratings, usage, PIE and possessions
    bronze.nba_player_bio       per season: age, height, weight and draft year (no season stats:
                                ``LeagueDashPlayerBioStats`` sums the whole season, which would leak)

Every declared column is cast on load (a missing one fails the load; extra API columns are
dropped). Loading is idempotent: rows whose key is stored are skipped, and a game still being
played is not stored.

    python -m src.nba.fetch_advanced_logs --seasons 2010 2011 … 2026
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
from src.nba.stats_api import SeasonType, is_season_type_game, season_label, season_types_for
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

Entity: TypeAlias = Literal["team", "player"]
RETRY_POLICY: Final[RetryPolicy] = RetryPolicy(
    attempts=4, first_wait_seconds=5.0, growth="exponential", max_wait_seconds=60.0
)
REQUEST_TIMEOUT_SECONDS: Final[int] = 60
DEFAULT_PAUSE_SECONDS: Final[float] = 1.0
BUILDER: Final[str] = "python -m src.nba.fetch_advanced_logs --seasons <seasons>"


class Measure(BaseModel):
    """One season-wide log: the endpoint, measure type, table and the numeric columns kept."""

    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")

    name: str
    entity: Entity
    measure_type: str
    table: str
    columns: tuple[str, ...]

    def keys(self) -> tuple[str, ...]:
        """The table's grain."""
        return ("game_id", "team_id") if self.entity == "team" else ("game_id", "player_id")


MEASURES: Final[tuple[Measure, ...]] = (
    Measure(
        name="team_advanced", entity="team", measure_type="Advanced",
        table="bronze.nba_team_advanced",
        columns=("OFF_RATING", "DEF_RATING", "NET_RATING", "AST_PCT", "AST_TO", "AST_RATIO",
                 "OREB_PCT", "DREB_PCT", "REB_PCT", "TM_TOV_PCT", "EFG_PCT", "TS_PCT", "PACE",
                 "POSS", "PIE"),
    ),
    Measure(
        name="team_misc", entity="team", measure_type="Misc", table="bronze.nba_team_misc",
        columns=("PTS_OFF_TOV", "PTS_2ND_CHANCE", "PTS_FB", "PTS_PAINT", "OPP_PTS_OFF_TOV",
                 "OPP_PTS_2ND_CHANCE", "OPP_PTS_FB", "OPP_PTS_PAINT"),
    ),
    Measure(
        name="team_scoring", entity="team", measure_type="Scoring",
        table="bronze.nba_team_scoring",
        columns=("PCT_FGA_2PT", "PCT_FGA_3PT", "PCT_PTS_2PT", "PCT_PTS_2PT_MR", "PCT_PTS_3PT",
                 "PCT_PTS_FB", "PCT_PTS_FT", "PCT_PTS_OFF_TOV", "PCT_PTS_PAINT", "PCT_AST_2PM",
                 "PCT_UAST_2PM", "PCT_AST_3PM", "PCT_UAST_3PM", "PCT_AST_FGM", "PCT_UAST_FGM"),
    ),
    Measure(
        name="player_advanced", entity="player", measure_type="Advanced",
        table="bronze.nba_player_advanced",
        columns=("MIN", "OFF_RATING", "DEF_RATING", "NET_RATING", "USG_PCT", "PIE", "POSS"),
    ),
)  # fmt: skip
MEASURE_NAMES: Final[tuple[str, ...]] = tuple(measure.name for measure in MEASURES)

BIO_TABLE: Final[str] = "bronze.nba_player_bio"
BIO_COLUMNS: Final[dict[str, str]] = {
    "season": "INTEGER",
    "player_id": "BIGINT",
    "player_name": "VARCHAR",
    "team_id": "BIGINT",
    "age": "DOUBLE",
    "height_inches": "DOUBLE",
    "weight_lbs": "DOUBLE",
    "draft_year": "INTEGER",
    "draft_number": "INTEGER",
    FETCHED_AT: "TIMESTAMPTZ",
}
BIO_FIELDS: Final[dict[str, str]] = {
    "player_id": "PLAYER_ID",
    "player_name": "PLAYER_NAME",
    "team_id": "TEAM_ID",
    "age": "AGE",
    "height_inches": "PLAYER_HEIGHT_INCHES",
    "weight_lbs": "PLAYER_WEIGHT",
    "draft_year": "DRAFT_YEAR",
    "draft_number": "DRAFT_NUMBER",
}
"""Stored column -> API header. Only facts known before the season; season stats are not kept."""


class ShapeError(ValueError):
    """Raised when a response lacks a result set or a column the table needs."""


class ResultSet(BaseModel):
    """One named table of a stats.nba.com response."""

    model_config = ConfigDict(strict=True, frozen=True, extra="ignore", populate_by_name=True)

    name: str
    headers: list[str]
    row_set: list[list[Any]] = Field(alias="rowSet")


class StatsResponse(BaseModel):
    """A stats.nba.com response with one or more result sets."""

    model_config = ConfigDict(strict=True, frozen=True, extra="ignore", populate_by_name=True)

    result_sets: list[ResultSet] = Field(alias="resultSets")

    def first(self) -> ResultSet:
        """The first result set (these endpoints return one).

        Raises:
            ShapeError: If there is none.
        """
        if not self.result_sets:
            raise ShapeError("response has no result set")
        return self.result_sets[0]


class LogRequest(BaseModel):
    """One request: a measure, a season and a season type."""

    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")

    measure: str
    season: int
    season_type: SeasonType

    def describe(self) -> str:
        """``team_misc 2024-25 Playoffs``."""
        return f"{self.measure} {season_label(self.season)} {self.season_type}"


PayloadFetcher: TypeAlias = Callable[[LogRequest], object]
BioFetcher: TypeAlias = Callable[[int], object]


def measure(name: str) -> Measure:
    """The registered measure called ``name``.

    Raises:
        KeyError: If there is none.
    """
    for registered in MEASURES:
        if registered.name == name:
            return registered
    raise KeyError(name)


def fetch_payload_from_api(request: LogRequest) -> object:
    """Call ``TeamGameLogs`` / ``PlayerGameLogs`` through ``nba_api``."""
    from nba_api.stats.endpoints import playergamelogs, teamgamelogs  # network-only

    chosen = measure(request.measure)
    endpoint = (
        teamgamelogs.TeamGameLogs if chosen.entity == "team" else playergamelogs.PlayerGameLogs
    )
    payload: object = endpoint(
        season_nullable=season_label(request.season),
        season_type_nullable=request.season_type,
        measure_type_player_game_logs_nullable=chosen.measure_type,
        timeout=REQUEST_TIMEOUT_SECONDS,
    ).get_dict()
    return payload


def fetch_bio_from_api(season: int) -> object:
    """Call ``LeagueDashPlayerBioStats`` for a season through ``nba_api``."""
    from nba_api.stats.endpoints import leaguedashplayerbiostats  # network-only

    payload: object = leaguedashplayerbiostats.LeagueDashPlayerBioStats(
        season=season_label(season), timeout=REQUEST_TIMEOUT_SECONDS
    ).get_dict()
    return payload


def _with_retries(fetch: Callable[[], object], where: str) -> object:
    def attempt(_attempt: int) -> object:
        return fetch()

    def log_retry(number: int, error: Exception, wait: float) -> None:
        logger.warning(
            "  %s: attempt %s failed (%s); retrying in %.0fs", where, number, error, wait
        )

    return with_retries(
        attempt, RETRY_POLICY, (requests.RequestException, ValueError), on_retry=log_retry
    )


def log_frame(request: LogRequest, result: ResultSet) -> pd.DataFrame:
    """Stored columns (lower case) of one response, with ``season`` and ``season_type`` added.

    A game without a result (``WL``) is still being played and is left out: a stored row is never
    replaced, so its partial figures would stay. A later fetch stores the final ones.

    Raises:
        ShapeError: If a needed column is missing.
    """
    chosen = measure(request.measure)
    ids = ["GAME_ID", "TEAM_ID", "GAME_DATE", *(["PLAYER_ID"] if chosen.entity == "player" else [])]
    needed = [*ids, *chosen.columns]
    missing = [column for column in (*needed, "WL") if column not in result.headers]
    if missing:
        raise ShapeError(f"{request.describe()}: missing columns {missing}")
    fetched = pd.DataFrame(result.row_set, columns=result.headers)
    frame = fetched.loc[fetched["WL"].notna(), needed]
    frame.columns = [column.lower() for column in needed]
    frame["game_date"] = pd.to_datetime(frame["game_date"]).dt.date
    frame["season"] = request.season
    frame["season_type"] = request.season_type
    own_games = [
        is_season_type_game(str(game_id), request.season_type) for game_id in frame["game_id"]
    ]
    return frame[own_games].reset_index(drop=True)


def stored_columns(chosen: Measure) -> dict[str, str]:
    """Stored column -> DuckDB type."""
    ids = {"game_id": "VARCHAR", "team_id": "BIGINT", "game_date": "DATE"}
    if chosen.entity == "player":
        ids["player_id"] = "BIGINT"
    numeric = {column.lower(): "DOUBLE" for column in chosen.columns}
    return {
        **ids,
        **numeric,
        "season": "INTEGER",
        "season_type": "VARCHAR",
        FETCHED_AT: "TIMESTAMPTZ",
    }


def load_into(
    connection: duckdb.DuckDBPyConnection,
    chosen: Measure,
    fetched: pd.DataFrame,
    fetched_at: datetime | None = None,
) -> int:
    """Insert rows whose key is not stored yet, stamped ``fetched_at`` (now, UTC, by default).

    The build is recorded when rows were added.
    """
    columns = stored_columns(chosen)
    ddl = ", ".join(f"{name} {sql_type}" for name, sql_type in columns.items())
    connection.execute("CREATE SCHEMA IF NOT EXISTS bronze")
    connection.execute(f"CREATE TABLE IF NOT EXISTS {chosen.table} ({ddl})")
    add_fetched_at(connection, chosen.table)
    before = count_rows(connection, chosen.table)
    fetched = fetched.assign(**{FETCHED_AT: fetched_at or utc_now()})
    projection = ", ".join(
        f"CAST({name} AS {sql_type}) AS {name}" for name, sql_type in columns.items()
    )
    keys = ", ".join(chosen.keys())
    connection.register("_advanced", fetched)
    try:
        connection.execute(f"""
            INSERT INTO {chosen.table} ({", ".join(columns)})
            SELECT * FROM (SELECT {projection} FROM _advanced) AS fetched
            ANTI JOIN {chosen.table} AS stored USING ({keys})
            QUALIFY row_number() OVER (PARTITION BY {keys}) = 1
        """)
    finally:
        connection.unregister("_advanced")
    inserted = count_rows(connection, chosen.table) - before
    record_ingest(connection, "nba_stats_api", f"{chosen.name} ({len(fetched)} fetched)", inserted)
    if inserted:
        record_build(
            connection,
            TableBuild(
                table=chosen.table, layer="bronze", sources=("src/nba/fetch_advanced_logs.py",),
                builder=BUILDER,
            ),
        )  # fmt: skip
    return inserted


def bio_frame(result: ResultSet, season: int) -> pd.DataFrame:
    """The kept bio columns for a season.

    Raises:
        ShapeError: If a needed column is missing.
    """
    missing = [header for header in BIO_FIELDS.values() if header not in result.headers]
    if missing:
        raise ShapeError(f"bio {season_label(season)}: missing columns {missing}")
    frame = pd.DataFrame(result.row_set, columns=result.headers)
    out = pd.DataFrame({column: frame[header] for column, header in BIO_FIELDS.items()})
    for column in ("age", "height_inches", "weight_lbs", "draft_year", "draft_number"):
        out[column] = pd.to_numeric(out[column], errors="coerce")  # "Undrafted" -> NaN
    out.insert(0, "season", season)
    return out


def load_bio(
    connection: duckdb.DuckDBPyConnection, frame: pd.DataFrame, fetched_at: datetime | None = None
) -> int:
    """Replace the fetched seasons' bio rows, stamped ``fetched_at``; return the rows written."""
    ddl = ", ".join(f"{name} {sql_type}" for name, sql_type in BIO_COLUMNS.items())
    connection.execute(f"CREATE TABLE IF NOT EXISTS {BIO_TABLE} ({ddl})")
    add_fetched_at(connection, BIO_TABLE)
    seasons = sorted({int(season) for season in frame["season"]})
    projection = ", ".join(f"CAST({name} AS {sql_type})" for name, sql_type in BIO_COLUMNS.items())
    frame = frame.assign(**{FETCHED_AT: fetched_at or utc_now()})
    connection.register("_bio", frame)
    try:
        connection.execute(f"DELETE FROM {BIO_TABLE} WHERE list_contains(?, season)", [seasons])
        connection.execute(
            f"INSERT INTO {BIO_TABLE} ({', '.join(BIO_COLUMNS)}) SELECT {projection} FROM _bio"
        )
    finally:
        connection.unregister("_bio")
    record_ingest(connection, "nba_stats_api", f"player bio {seasons}", len(frame))
    record_build(
        connection,
        TableBuild(
            table=BIO_TABLE,
            layer="bronze",
            sources=("src/nba/fetch_advanced_logs.py",),
            builder=BUILDER,
        ),
    )
    return len(frame)


def requests_for(
    seasons: Sequence[int], measures: Sequence[str] = MEASURE_NAMES
) -> list[LogRequest]:
    """Every request for ``seasons``, skipping season types a season did not have."""
    return [
        LogRequest(measure=name, season=season, season_type=season_type)
        for name in measures
        for season in seasons
        for season_type in season_types_for(season)
    ]


def fetch_all(
    requests_to_make: Sequence[LogRequest],
    fetch_payload: PayloadFetcher = fetch_payload_from_api,
    pause_seconds: float = DEFAULT_PAUSE_SECONDS,
    sleep: Callable[[float], None] = time.sleep,
) -> dict[str, pd.DataFrame]:
    """Run every request, pausing between them; frames stacked per measure."""
    frames: dict[str, list[pd.DataFrame]] = {}
    for position, request in enumerate(requests_to_make):
        if position and pause_seconds > 0:
            sleep(pause_seconds)
        payload = _with_retries(lambda request=request: fetch_payload(request), request.describe())  # type: ignore[misc]
        frame = log_frame(request, StatsResponse.model_validate(payload).first())
        logger.info("  %-40s %8s rows", request.describe(), f"{len(frame):,}")
        if not frame.empty:
            frames.setdefault(request.measure, []).append(frame)
    return {name: pd.concat(parts, ignore_index=True) for name, parts in frames.items()}


def fetch_bios(
    seasons: Sequence[int],
    fetch_payload: BioFetcher = fetch_bio_from_api,
    pause_seconds: float = DEFAULT_PAUSE_SECONDS,
    sleep: Callable[[float], None] = time.sleep,
) -> pd.DataFrame:
    """Every season's bio rows, stacked."""
    parts = []
    for position, season in enumerate(seasons):
        if position and pause_seconds > 0:
            sleep(pause_seconds)
        payload = _with_retries(lambda season=season: fetch_payload(season), f"bio {season}")  # type: ignore[misc]
        parts.append(bio_frame(StatsResponse.model_validate(payload).first(), season))
    return pd.concat(parts, ignore_index=True)


def create_sql(chosen: Measure) -> SqlText:
    """``CREATE TABLE IF NOT EXISTS`` for a measure's table (used by tests)."""
    ddl = ", ".join(f"{name} {sql_type}" for name, sql_type in stored_columns(chosen).items())
    return f"CREATE TABLE IF NOT EXISTS {chosen.table} ({ddl})"


def main(argv: list[str] | None = None) -> int:
    """Fetch the advanced logs and bios for ``--seasons``."""
    parser = argparse.ArgumentParser(description="Fetch season-wide advanced logs and player bios")
    parser.add_argument("--seasons", type=int, nargs="+", required=True)
    parser.add_argument("--measures", nargs="+", choices=MEASURE_NAMES, default=list(MEASURE_NAMES))
    parser.add_argument("--no-bio", action="store_true")
    parser.add_argument("--pause", type=float, default=DEFAULT_PAUSE_SECONDS)
    arguments = parser.parse_args(argv)
    logs = fetch_all(
        requests_for(arguments.seasons, arguments.measures), pause_seconds=arguments.pause
    )
    bios = (
        None if arguments.no_bio else fetch_bios(arguments.seasons, pause_seconds=arguments.pause)
    )
    fetched_at = utc_now()
    with connect() as connection:
        bootstrap(connection)
        for name, frame in logs.items():
            inserted = load_into(connection, measure(name), frame, fetched_at)
            print(
                f"{measure(name).table}: inserted {inserted:,} ({len(frame) - inserted:,} already stored)"
            )
        if bios is not None:
            print(f"{BIO_TABLE}: wrote {load_bio(connection, bios, fetched_at):,} rows")
    return 0


if __name__ == "__main__":
    sys.exit(main())
