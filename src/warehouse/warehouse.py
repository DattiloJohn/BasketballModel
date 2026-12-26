"""Layered DuckDB warehouse — the single source of truth for the pipeline.

External data is ingested once into ``bronze``; every downstream layer is derived
inside the database.

========  ====================================================================
bronze    Raw, as received. Only the type coercion needed to load.
silver    Cleaned, conformed and deduplicated; conformed keys; no feature logic.
gold      Aggregated basketball analytics.
platinum  Model-ready features — information available before tip-off only.
meta      Build provenance, run history, ingest log and data-quality results.
========  ====================================================================

This module builds the tables it owns (silver and ``platinum.game_features``). Bronze
tables are loaded by their own modules (``python -m src.nba.fetch_game_logs``); the full
build order is documented in docs/markdown/README.md and reported by ``--check``.

CLI
---
    python -m src.warehouse.warehouse --layers silver
    python -m src.warehouse.warehouse --layers all
    python -m src.warehouse.warehouse --check        # per-table freshness, exit 1 if anything is stale
    python -m src.warehouse.warehouse --validate     # schema and grain checks (read-only)
    python -m src.warehouse.warehouse --auto         # rebuild stale layers this module owns
    python -m src.warehouse.warehouse --list
"""

from __future__ import annotations

import argparse
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Final, Literal

import duckdb
import pandas as pd
from pydantic import BaseModel, ConfigDict

from src.core.arenas import NEUTRAL_VENUE_HOSTS, NEUTRAL_VENUES
from src.core.config import get_logger, get_settings
from src.core.http_client import RetryPolicy, with_retries
from src.core.sql_helpers import SqlText, count_rows, fetch_count, table_exists
from src.warehouse import as_of
from src.warehouse.warehouse_meta import (
    LAYER_ORDER,
    WAREHOUSE_SCHEMAS,
    Layer,
    QualityRule,
    TableBuild,
    TableFreshness,
    atomic_build,
    enforce_quality_rules,
    ensure_meta_tables,
    freshness_report,
    list_warehouse_tables,
    record_build,
    record_layer_run,
)

logger = get_logger(__name__)

WAREHOUSE_SOURCES: Final[tuple[str, ...]] = (
    "src/warehouse/warehouse.py",
    "src/core/sql_helpers.py",
)
"""Source files that determine the silver tables built here."""

REGULATION_MINUTES: Final[int] = 240
"""A team's minutes in a regulation game: five players for 48 minutes."""
OVERTIME_MINUTES: Final[int] = 25
"""A team's minutes per overtime period: five players for five minutes."""
BUBBLE_FIRST_DATE: Final[str] = "2020-07-30"
BUBBLE_LAST_DATE: Final[str] = "2020-10-11"
"""The 2019-20 restart in the Orlando bubble: every game at one neutral site."""
SCHEDULE_FINAL_STATUS: Final[int] = 3
"""``bronze.nba_schedule.game_status`` of a finished game (1 = scheduled, 2 = in progress)."""
FINAL_GRACE_HOURS: Final[int] = 6
"""Hours after tip-off within which a final game may still be missing its box score."""


LOCK_RETRY: Final[RetryPolicy] = RetryPolicy(
    attempts=10, first_wait_seconds=2.0, growth="exponential", max_wait_seconds=30.0
)
"""Tries to open a locked warehouse: waits of 2, 4, 8, 16, then 30 seconds (about 3 minutes)."""


class WarehouseLockedError(duckdb.IOException):
    """Raised when another process still holds the warehouse's lock after every retry."""


class WarehouseNotBuiltError(FileNotFoundError):
    """Raised when a read-only connection is requested but the warehouse file does not exist."""


# ---------------------------------------------------------------------------
# Connection and bootstrap
# ---------------------------------------------------------------------------
def connect(read_only: bool = False, path: Path | None = None) -> duckdb.DuckDBPyConnection:
    """Open the warehouse.

    Args:
        read_only: Open without write access (consumers; never blocks a writer's reads).
        path: Warehouse file; defaults to the configured warehouse path.

    Raises:
        WarehouseNotBuiltError: If ``read_only`` and the file does not exist.
    """
    settings = get_settings()
    warehouse_path = path or settings.paths.warehouse_path
    if read_only and not warehouse_path.exists():
        raise WarehouseNotBuiltError(
            f"warehouse not built yet: {warehouse_path}\n"
            "Load it with: python -m src.nba.fetch_game_logs --seasons <seasons>"
        )
    warehouse_path.parent.mkdir(parents=True, exist_ok=True)
    connection = _open_when_unlocked(warehouse_path, read_only)
    if settings.runtime.duckdb_threads is not None:
        connection.execute(f"SET threads={settings.runtime.duckdb_threads}")
    return connection


def _open_when_unlocked(warehouse_path: Path, read_only: bool) -> duckdb.DuckDBPyConnection:
    """Open the file, waiting (:data:`LOCK_RETRY`) while another process holds its lock.

    DuckDB lets one process write, and a writer shuts every other process out. The scheduled
    jobs and an open notebook share the file, so a busy lock is waited out, not raised at once.
    """

    def attempt(_number: int) -> duckdb.DuckDBPyConnection:
        try:
            return duckdb.connect(str(warehouse_path), read_only=read_only)
        except duckdb.IOException as error:
            if "lock" in str(error).lower():
                raise WarehouseLockedError(str(error)) from error
            raise

    def log_retry(number: int, _error: Exception, wait: float) -> None:
        logger.warning(
            "warehouse is locked by another process (attempt %d); retrying in %.0fs", number, wait
        )

    return with_retries(attempt, LOCK_RETRY, (WarehouseLockedError,), on_retry=log_retry)


def bootstrap(connection: duckdb.DuckDBPyConnection) -> None:
    """Create the schemas, the reusable SQL macros and the ``meta`` tables."""
    for schema in WAREHOUSE_SCHEMAS:
        connection.execute(f"CREATE SCHEMA IF NOT EXISTS {schema}")
    # Convenience macros for ad-hoc SQL against the warehouse.
    connection.execute(
        "CREATE OR REPLACE MACRO safe_div(n, d) AS CASE WHEN d IS NULL OR d = 0 THEN NULL ELSE n / d END"
    )
    connection.execute(
        "CREATE OR REPLACE MACRO american_to_prob(o) AS "
        "CASE WHEN o IS NULL THEN NULL WHEN o > 0 THEN 100.0/(o+100.0) ELSE (-o)/((-o)+100.0) END"
    )
    connection.execute(
        "CREATE OR REPLACE MACRO american_to_decimal(o) AS "
        "CASE WHEN o IS NULL THEN NULL WHEN o > 0 THEN 1 + o/100.0 ELSE 1 + 100.0/(-o) END"
    )
    # Possessions estimate (the standard 0.44 free-throw weight).
    connection.execute(
        "CREATE OR REPLACE MACRO possessions(fga, oreb, tov, fta) AS "
        "CAST(fga - oreb + tov AS DOUBLE) + 0.44 * fta"
    )
    ensure_meta_tables(connection)


def _materialise(
    connection: duckdb.DuckDBPyConnection,
    run_id: int,
    build: TableBuild,
    create: Callable[[], None],
    date_column: str | None = "game_date",
) -> None:
    """Run ``create``, then record the table's run history and provenance."""
    started_at = time.time()
    create()
    row_count = record_layer_run(
        connection, run_id, build.layer, build.table, started_at, date_column
    )
    record_build(connection, build)
    logger.info(
        "  %-38s %10s rows  (%.1fs)", build.table, f"{row_count:,}", time.time() - started_at
    )


# ---------------------------------------------------------------------------
# SILVER — cleaned and conformed
# ---------------------------------------------------------------------------
def _silver_build(table: str, depends_on: Sequence[str]) -> TableBuild:
    return TableBuild(
        table=table,
        layer="silver",
        sources=WAREHOUSE_SOURCES,
        depends_on=tuple(depends_on),
        builder="python -m src.warehouse.warehouse --layers silver",
    )


def _side_sql(alias: str) -> SqlText:
    """``'home'``, ``'away'`` or ``NULL`` for a team-log row, read from its ``matchup``.

    ``"BOS vs. NYK"`` is Boston at home and ``"BOS @ NYK"`` is Boston away. At a neutral site
    the API lists both teams with ``@``.
    """
    return (
        f"CASE WHEN {alias}.matchup LIKE '% vs. %' THEN 'home' "
        f"WHEN {alias}.matchup LIKE '% @ %' THEN 'away' END"
    )


def schedule_city_sql(arena_city: str) -> SqlText:
    """SQL for the schedule's city without a country (``src.core.arenas.schedule_city``)."""
    return f"trim(split_part({arena_city}, ',', 1))"


def neutral_city_sql(city: str, home_team_id: str) -> SqlText:
    """SQL that is true when ``city`` is a neutral venue for the home team ``home_team_id``."""
    conditions = []
    for name in NEUTRAL_VENUES:
        host = NEUTRAL_VENUE_HOSTS.get(name)
        exception = f" AND {home_team_id} <> {host}" if host is not None else ""
        conditions.append(f"({city} = '{name}'{exception})")
    return f"coalesce({' OR '.join(conditions)}, FALSE)"


def silver_games_select(has_schedule: bool = False) -> SqlText:
    """Game spine: one row per ``game_id``, home and away side by side.

    The home side is the team whose matchup reads ``vs.``. A game with no such team (both read
    ``@``: international games and NBA Cup semifinals since 2024-25) is a neutral-site game, and
    its lower ``team_id`` is filed as home. ``neutral_site`` also covers the 2020 Orlando bubble
    and, with ``has_schedule``, every game the schedule places in a neutral city (London, Mexico
    City, Paris, the Las Vegas Cup games): before 2024-25 the API names a designated home team for
    these. A game without a result (cancelled, such as Indiana at Boston on 2013-04-16) is left out.
    """
    city = schedule_city_sql("s.arena_city") if has_schedule else "CAST(NULL AS VARCHAR)"
    schedule_join = (
        "LEFT JOIN bronze.nba_schedule AS s ON s.game_id = h.game_id" if has_schedule else ""
    )
    return f"""
        WITH sides AS (
            SELECT t.*, {_side_sql("t")} AS side,
                   count(*) FILTER (WHERE t.matchup LIKE '% vs. %')
                       OVER (PARTITION BY t.game_id) = 0 AS no_home_listed,
                   row_number() OVER (PARTITION BY t.game_id ORDER BY t.team_id) AS team_order
            FROM bronze.nba_team_game_log AS t
            WHERE t.wl IS NOT NULL
        ),
        ranked AS (
            SELECT *,
                   CASE WHEN no_home_listed THEN team_order = 1 ELSE side = 'home' END AS filed_home
            FROM sides
        )
        SELECT h.game_id,
               h.game_date,
               CAST(h.season AS SMALLINT)                         AS season,
               h.season_type,
               CAST(h.team_id AS INTEGER)                         AS home_team_id,
               CAST(a.team_id AS INTEGER)                         AS away_team_id,
               h.team_abbreviation                                AS home_team,
               a.team_abbreviation                                AS away_team,
               h.team_name                                        AS home_team_name,
               a.team_name                                        AS away_team_name,
               CAST(h.pts AS SMALLINT)                            AS home_score,
               CAST(a.pts AS SMALLINT)                            AS away_score,
               h.pts > a.pts                                      AS home_win,
               CAST((h.min - {REGULATION_MINUTES}) / {OVERTIME_MINUTES} AS SMALLINT) AS overtimes,
               h.no_home_listed
                   OR h.game_date BETWEEN DATE '{BUBBLE_FIRST_DATE}' AND DATE '{BUBBLE_LAST_DATE}'
                   OR {neutral_city_sql(city, "h.team_id")}
                                                                  AS neutral_site
        FROM ranked AS h
        JOIN ranked AS a ON a.game_id = h.game_id AND NOT a.filed_home
        {schedule_join}
        WHERE h.filed_home
        ORDER BY h.game_date, h.game_id
    """


def build_silver_games(connection: duckdb.DuckDBPyConnection, run_id: int) -> None:
    """``silver.games`` — the spine every source maps to (``game_id`` is the primary key)."""

    def create() -> None:
        connection.execute("""
            CREATE OR REPLACE TABLE silver.games (
                game_id VARCHAR PRIMARY KEY,
                game_date DATE,
                season SMALLINT,
                season_type VARCHAR,
                home_team_id INTEGER, away_team_id INTEGER,
                home_team VARCHAR, away_team VARCHAR,
                home_team_name VARCHAR, away_team_name VARCHAR,
                home_score SMALLINT, away_score SMALLINT,
                home_win BOOLEAN,
                overtimes SMALLINT,
                neutral_site BOOLEAN
            )""")
        connection.execute(f"INSERT INTO silver.games {silver_games_select(has_schedule)}")
        enforce_quality_rules(connection, "silver.games", silver_games_quality_rules(connection))

    has_schedule = table_exists(connection, "bronze", "nba_schedule")
    sources = ["bronze.nba_team_game_log", *(["bronze.nba_schedule"] if has_schedule else [])]
    _materialise(connection, run_id, _silver_build("silver.games", sources), create)


def schedule_finals_missing_sql() -> SqlText:
    """Count the games the schedule lists as final that are not in ``silver.games``.

    Only games that tipped off at least :data:`FINAL_GRACE_HOURS` ago count, so stats.nba.com
    publishing a final box score a little after the schedule marks the game final is not a
    failure. The cancelled 2013 game is never final, so it is not counted.
    """
    digits = ", ".join(f"'{digit}'" for digit in SEASON_TYPE_BY_GAME_ID_DIGIT)
    return f"""
        SELECT count(*) FROM bronze.nba_schedule AS s
        WHERE s.game_status = {SCHEDULE_FINAL_STATUS}
          AND substr(s.game_id, 3, 1) IN ({digits})
          AND s.tipoff_utc <= now() - INTERVAL {FINAL_GRACE_HOURS} HOUR
          AND s.game_id NOT IN (SELECT game_id FROM silver.games)
    """


def silver_games_quality_rules(connection: duckdb.DuckDBPyConnection) -> list[QualityRule]:
    """Every bronze game reaches the spine once, with a valid home side, length and result."""
    bronze_games = fetch_count(
        connection,
        "SELECT count(DISTINCT game_id) FROM bronze.nba_team_game_log WHERE wl IS NOT NULL",
    )
    spine_games = count_rows(connection, "silver.games")
    unexpected_sides = fetch_count(
        connection,
        "SELECT count(*) FROM (SELECT game_id FROM bronze.nba_team_game_log WHERE wl IS NOT NULL "
        "GROUP BY game_id "
        "HAVING count(*) <> 2 OR (count(*) FILTER (WHERE matchup LIKE '% vs. %') <> 1 "
        "AND count(*) FILTER (WHERE matchup LIKE '% @ %') <> 2))",
    )
    bad_lengths = fetch_count(
        connection,
        f"SELECT count(*) FROM bronze.nba_team_game_log WHERE wl IS NOT NULL "
        f"AND (min < {REGULATION_MINUTES} OR (min - {REGULATION_MINUTES}) % {OVERTIME_MINUTES} <> 0)",
    )
    ties = fetch_count(
        connection, "SELECT count(*) FROM silver.games WHERE home_score = away_score"
    )
    finals_missing = (
        fetch_count(connection, schedule_finals_missing_sql())
        if table_exists(connection, "bronze", "nba_schedule")
        else 0
    )
    return [
        QualityRule(
            check_name="every_schedule_final_game",
            passed=finals_missing == 0,
            detail=(
                f"{finals_missing} games final on the schedule for {FINAL_GRACE_HOURS} hours "
                "are not in silver.games (a box score fetched mid-game? refetch the game logs)"
            ),
        ),
        QualityRule(
            check_name="every_game_once",
            passed=bronze_games == spine_games,
            detail=f"{spine_games} spine games for {bronze_games} bronze games with a result",
        ),
        QualityRule(
            check_name="one_home_one_away_or_neutral",
            passed=unexpected_sides == 0,
            detail=f"{unexpected_sides} games without one home and one away team",
        ),
        QualityRule(
            check_name="minutes_are_regulation_plus_overtimes",
            passed=bad_lengths == 0,
            detail=f"{bad_lengths} team rows whose minutes are not 240 + 25 per overtime",
        ),
        QualityRule(check_name="no_ties", passed=ties == 0, detail=f"{ties} tied games"),
    ]


TEAM_BOX_COLUMNS: Final[tuple[str, ...]] = (
    "fgm", "fga", "fg3m", "fg3a", "ftm", "fta",
    "oreb", "dreb", "reb", "ast", "stl", "blk", "tov", "pf",
)  # fmt: skip
"""Counting stats kept per side; percentages and plus-minus are derivable and left out."""


def silver_team_game_select() -> SqlText:
    """One row per team-game: the team's line, its opponent's line, venue and result."""
    own = ", ".join(f"CAST(t.{column} AS SMALLINT) AS {column}" for column in TEAM_BOX_COLUMNS)
    theirs = ", ".join(
        f"CAST(o.{column} AS SMALLINT) AS opp_{column}" for column in TEAM_BOX_COLUMNS
    )
    return f"""
        SELECT g.game_id, g.game_date, g.season, g.season_type,
               CAST(t.team_id AS INTEGER)                AS team_id,
               t.team_abbreviation                       AS team,
               t.team_name,
               CAST(o.team_id AS INTEGER)                AS opponent_id,
               o.team_abbreviation                       AS opponent,
               o.team_name                               AS opponent_name,
               CASE WHEN g.neutral_site THEN 'neutral'
                    WHEN t.team_id = g.home_team_id THEN 'home'
                    ELSE 'away' END                      AS venue,
               venue = 'home'                            AS is_home,
               t.pts > o.pts                             AS won,
               g.overtimes,
               CAST(t.pts AS SMALLINT)                   AS points_scored,
               CAST(o.pts AS SMALLINT)                   AS points_allowed,
               {own},
               {theirs}
        FROM silver.games AS g
        JOIN bronze.nba_team_game_log AS t ON t.game_id = g.game_id
        JOIN bronze.nba_team_game_log AS o ON o.game_id = g.game_id AND o.team_id <> t.team_id
        ORDER BY team_id, g.game_date, g.game_id
    """


def build_silver_team_game(connection: duckdb.DuckDBPyConnection, run_id: int) -> None:
    """``silver.team_game`` — one row per team-game, the grain team aggregates join on.

    A team plays at most one game a day, so ``(team_id, game_date)`` orders a team's games.
    """

    def create() -> None:
        connection.execute(
            f"CREATE OR REPLACE TABLE silver.team_game AS {silver_team_game_select()}"
        )
        games = count_rows(connection, "silver.games")
        team_games = count_rows(connection, "silver.team_game")
        enforce_quality_rules(
            connection,
            "silver.team_game",
            [
                QualityRule(
                    check_name="two_rows_per_game",
                    passed=team_games == 2 * games,
                    detail=f"{team_games} team-games for {games} games",
                )
            ],
        )

    build = _silver_build("silver.team_game", ["silver.games", "bronze.nba_team_game_log"])
    _materialise(connection, run_id, build, create)


SEASON_TYPE_BY_GAME_ID_DIGIT: Final[dict[str, str]] = {
    "2": "Regular Season",
    "4": "Playoffs",
    "5": "PlayIn",
    "6": "IST",
}
"""Third digit of ``game_id`` -> season type for the games kept (``6`` is the NBA Cup final, a
real game that does not count in the standings; ``1`` is pre-season, ``3`` All-Star)."""


def silver_upcoming_games_select() -> SqlText:
    """Counted games on the schedule that are not finished and have both teams set.

    A game the schedule marks final but whose box score is not loaded yet is in neither
    ``silver.games`` nor here until the game logs are topped up.
    """
    season_type = " ".join(
        f"WHEN '{digit}' THEN '{label}'" for digit, label in SEASON_TYPE_BY_GAME_ID_DIGIT.items()
    )
    digits = ", ".join(f"'{digit}'" for digit in SEASON_TYPE_BY_GAME_ID_DIGIT)
    return f"""
        SELECT s.game_id,
               s.game_date_est                                    AS game_date,
               s.tipoff_utc,
               CAST(s.season AS SMALLINT)                         AS season,
               CASE substr(s.game_id, 3, 1) {season_type} END     AS season_type,
               CAST(s.home_team_id AS INTEGER)                    AS home_team_id,
               CAST(s.away_team_id AS INTEGER)                    AS away_team_id,
               s.home_team, s.away_team,
               s.is_neutral OR {neutral_city_sql(schedule_city_sql("s.arena_city"), "s.home_team_id")}
                                                                  AS neutral_site
        FROM bronze.nba_schedule AS s
        WHERE substr(s.game_id, 3, 1) IN ({digits})
          AND s.game_status <> {SCHEDULE_FINAL_STATUS}
          AND s.home_team_id <> 0 AND s.away_team_id <> 0
          AND s.game_id NOT IN (SELECT game_id FROM silver.games)
        ORDER BY s.tipoff_utc, s.game_id
    """


def build_silver_upcoming_games(connection: duckdb.DuckDBPyConnection, run_id: int) -> None:
    """``silver.upcoming_games`` — the games still to play (skipped without a schedule)."""
    if not table_exists(connection, "bronze", "nba_schedule"):
        logger.info("  (no bronze.nba_schedule — run python -m src.nba.fetch_schedule)")
        return

    def create() -> None:
        connection.execute(
            f"CREATE OR REPLACE TABLE silver.upcoming_games AS {silver_upcoming_games_select()}"
        )

    build = _silver_build("silver.upcoming_games", ["bronze.nba_schedule", "silver.games"])
    _materialise(connection, run_id, build, create)


def game_spine_sql() -> SqlText:
    """Every game the features describe: played games, then upcoming ones (if loaded).

    The gold builders compute each game's pre-game values from the games before it, so an
    upcoming game gets the same features a played one did, from every result known today.
    """
    upcoming = """
        UNION ALL
        SELECT game_id, game_date, season, season_type, home_team_id, away_team_id,
               home_team, away_team, neutral_site,
               CAST(NULL AS SMALLINT) AS home_score, CAST(NULL AS SMALLINT) AS away_score,
               FALSE AS played
        FROM silver.upcoming_games
    """
    return f"""
        SELECT game_id, game_date, season, season_type, home_team_id, away_team_id,
               home_team, away_team, neutral_site, home_score, away_score, TRUE AS played
        FROM silver.games
        {upcoming}
    """


def load_game_spine(connection: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    """:func:`game_spine_sql` in game order (date, then ``game_id``).

    Upcoming games are included only when ``silver.upcoming_games`` exists.
    """
    sql = game_spine_sql()
    if not table_exists(connection, "silver", "upcoming_games"):
        sql = sql.split("UNION ALL")[0]
    return connection.execute(f"SELECT * FROM ({sql}) ORDER BY game_date, game_id").df()


@atomic_build
def build_silver(connection: duckdb.DuckDBPyConnection, run_id: int) -> None:
    """Build every silver table owned by this module."""
    logger.info("\nSILVER (cleaned / conformed)")
    build_silver_games(connection, run_id)
    build_silver_team_game(connection, run_id)
    build_silver_upcoming_games(connection, run_id)


# ---------------------------------------------------------------------------
# PLATINUM — model-ready features, pre-game information only
# ---------------------------------------------------------------------------
PLATINUM_UPSTREAMS: Final[tuple[str, ...]] = ("silver.games", "gold.team_strength")
TEAM_FEATURE_TABLES: Final[tuple[str, ...]] = (
    "gold.team_form",
    "gold.team_availability",
    "gold.team_schedule",
    "gold.team_strength_variants",
    "gold.team_standings",
    "gold.team_style",
    "gold.team_roster_detail",
    "gold.team_lineup_metrics",
    "gold.team_lineup10_metrics",
    "gold.team_rapm",
    "gold.team_rapm_variants",
    "gold.team_pbp_strength",
    "gold.team_availability_variants",
)
"""Team-grain gold tables (one row per team per game) whose numeric columns enter
``platinum.game_features`` as ``home_*``, ``away_*`` and ``*_diff``. ``gold.team_form`` is
required; a later table is joined when it has been built."""
NOT_IN_DAILY_UPDATE: Final[frozenset[str]] = frozenset(
    {"gold.team_rapm_variants", "gold.team_pbp_strength", "gold.team_availability_variants"}
)
"""Team tables that ``daily_update`` does not rebuild (their inputs are loaded by hand, or they
live on the research copy). They are LEFT JOINed into ``platinum.game_features``: a game
scheduled after their last build (a play-in, playoff or Cup game) gets empty values instead of
dropping out and failing the ``every_played_game`` gate."""
GAME_FEATURE_TABLES: Final[tuple[str, ...]] = (
    "gold.game_context",
    "gold.game_kalman",
    "gold.league_trends",
    "gold.game_officials",
)
"""Game-grain gold tables (one row per game) whose numeric columns enter as they are."""
SAFE_ID_COLUMNS: Final[tuple[str, ...]] = (
    "game_id",
    "game_date",
    "season",
    "season_type",
    "home_team_id",
    "away_team_id",
    "home_team",
    "away_team",
)
"""Identifiers and scheduling facts that are known before tip-off."""
SPINE_ONLY_COLUMNS: Final[frozenset[str]] = frozenset({"played"})
"""Columns of ``platinum.game_features`` that are bookkeeping, never model inputs."""
TEAM_FEATURE_KEYS: Final[frozenset[str]] = frozenset({"game_id", "team_id", "game_date", "season"})
NUMERIC_TYPES: Final[tuple[str, ...]] = (
    "DOUBLE", "FLOAT", "INTEGER", "BIGINT", "SMALLINT", "TINYINT", "DECIMAL", "HUGEINT",
)  # fmt: skip


def team_feature_columns(
    connection: duckdb.DuckDBPyConnection, tables: Sequence[str] = TEAM_FEATURE_TABLES
) -> dict[str, list[str]]:
    """Each built table's numeric non-key columns, in table order (tables not built are skipped)."""
    columns: dict[str, list[str]] = {}
    for table in tables:
        schema, name = table.split(".")
        if not table_exists(connection, schema, name):
            continue
        rows = connection.execute(f"DESCRIBE {table}").fetchall()
        columns[table] = [
            str(column)
            for column, column_type, *_ in rows
            if column not in TEAM_FEATURE_KEYS and str(column_type).startswith(NUMERIC_TYPES)
        ]
    return columns


def game_features_select(
    table_columns: Mapping[str, Sequence[str]],
    has_upcoming: bool,
    game_columns: Mapping[str, Sequence[str]] | None = None,
) -> SqlText:
    """One row per game: identifiers, Elo, and the gold tables' columns.

    Each team table's columns enter per side and differenced; each game table's as they are.
    """
    sides: list[str] = []
    joins: list[str] = []
    for position, (table, columns) in enumerate(table_columns.items()):
        home, away = f"h{position}", f"a{position}"
        kind = "LEFT JOIN" if table in NOT_IN_DAILY_UPDATE else "JOIN"
        joins.append(
            f"{kind} {table} AS {home} ON {home}.game_id = s.game_id "
            f"AND {home}.team_id = s.home_team_id\n"
            f"        {kind} {table} AS {away} ON {away}.game_id = s.game_id "
            f"AND {away}.team_id = s.away_team_id"
        )
        sides.extend(
            f"{home}.{column} AS home_{column}, {away}.{column} AS away_{column}, "
            f"{home}.{column} - {away}.{column} AS {column}_diff"
            for column in columns
        )
    for position, (table, columns) in enumerate((game_columns or {}).items()):
        alias = f"g{position}"
        joins.append(f"LEFT JOIN {table} AS {alias} ON {alias}.game_id = s.game_id")
        sides.extend(f"{alias}.{column}" for column in columns)
    selected = ",\n               ".join(sides)
    joined = "\n        ".join(joins)
    spine = game_spine_sql()
    if not has_upcoming:
        spine = spine.split("UNION ALL")[0]
    return f"""
        SELECT s.game_id, s.game_date, s.season, s.season_type,
               s.home_team_id, s.away_team_id, s.home_team, s.away_team, s.played,
               CAST(s.neutral_site AS INTEGER)                    AS neutral_site,
               CAST(s.season_type = 'Playoffs' AS INTEGER)        AS is_playoffs,
               t.home_elo_pre, t.away_elo_pre,
               t.home_elo_pre - t.away_elo_pre                    AS elo_diff,
               t.elo_prob_home,
               ln(t.elo_prob_home / (1 - t.elo_prob_home))        AS elo_logit,
               {selected}
        FROM ({spine}) AS s
        JOIN gold.team_strength AS t USING (game_id)
        {joined}
        ORDER BY s.game_date, s.game_id
    """


def feature_columns(game_feature_columns: Sequence[str]) -> list[str]:
    """Pre-tip-off columns of ``platinum.game_features``, decided by provenance.

    Every column the gold builders *create* is lagged by construction; the identifiers are known
    before tip-off. Scores and results never enter ``platinum.game_features`` at all (they live in
    ``silver.games``), and the bookkeeping columns are left out, so a new column is an input only
    if a builder made it.
    """
    identifiers = [column for column in SAFE_ID_COLUMNS if column in game_feature_columns]
    engineered = [
        column
        for column in game_feature_columns
        if column not in SAFE_ID_COLUMNS and column not in SPINE_ONLY_COLUMNS
    ]
    return identifiers + engineered


def create_serving_views(
    connection: duckdb.DuckDBPyConnection, allowed_columns: Sequence[str]
) -> None:
    """Publish the feature allowlist and the leakage-safe training/inference views."""
    connection.execute("CREATE OR REPLACE TABLE meta.feature_columns (column_name VARCHAR)")
    connection.executemany(
        "INSERT INTO meta.feature_columns VALUES (?)", [[column] for column in allowed_columns]
    )
    selected = ", ".join(f"f.{column}" for column in allowed_columns)
    connection.execute(f"""
        CREATE OR REPLACE VIEW platinum.training_set AS
        SELECT {selected},
               CAST(g.home_score > g.away_score AS TINYINT) AS home_win,
               g.home_score, g.away_score
        FROM platinum.game_features f
        JOIN silver.games g USING (game_id)
        WHERE f.played
    """)
    connection.execute(f"""
        CREATE OR REPLACE VIEW platinum.inference_set AS
        SELECT {selected}
        FROM platinum.game_features f
        WHERE NOT f.played
    """)


@atomic_build
def build_platinum(connection: duckdb.DuckDBPyConnection, run_id: int) -> None:
    """Materialise ``platinum.game_features`` and publish the serving views.

    Raises:
        DataQualityError: If a played game is missing a feature row or a join fanned out.
    """
    logger.info("\nPLATINUM (model-ready, pre-game only)")
    table_columns = team_feature_columns(connection)
    game_columns = team_feature_columns(connection, GAME_FEATURE_TABLES)
    has_upcoming = table_exists(connection, "silver", "upcoming_games")

    def create() -> None:
        connection.execute(
            "CREATE OR REPLACE TABLE platinum.game_features AS "
            + game_features_select(table_columns, has_upcoming, game_columns)
        )
        enforce_quality_rules(
            connection, "platinum.game_features", platinum_quality_rules(connection)
        )

    upstreams = [
        *PLATINUM_UPSTREAMS,
        *table_columns,
        *game_columns,
        *(["silver.upcoming_games"] if has_upcoming else []),
    ]
    build = TableBuild(
        table="platinum.game_features",
        layer="platinum",
        sources=WAREHOUSE_SOURCES,
        depends_on=tuple(upstreams),
        builder="python -m src.warehouse.warehouse --layers platinum",
    )
    _materialise(connection, run_id, build, create)
    columns = [row[0] for row in connection.execute("DESCRIBE platinum.game_features").fetchall()]
    create_serving_views(connection, feature_columns(columns))


def platinum_quality_rules(connection: duckdb.DuckDBPyConnection) -> list[QualityRule]:
    """Every played game has exactly one feature row and an Elo probability."""
    games = count_rows(connection, "silver.games")
    played = fetch_count(connection, "SELECT count(*) FROM platinum.game_features WHERE played")
    distinct = fetch_count(connection, "SELECT count(DISTINCT game_id) FROM platinum.game_features")
    rows = count_rows(connection, "platinum.game_features")
    missing_elo = fetch_count(
        connection, "SELECT count(*) FROM platinum.game_features WHERE elo_prob_home IS NULL"
    )
    return [
        QualityRule(
            check_name="every_played_game",
            passed=played == games,
            detail=f"{played} played feature rows for {games} games",
        ),
        QualityRule(
            check_name="one_row_per_game",
            passed=distinct == rows,
            detail=f"{rows} rows for {distinct} games",
        ),
        QualityRule(
            check_name="elo_present",
            passed=missing_elo == 0,
            detail=f"{missing_elo} rows without an Elo probability",
        ),
    ]


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------
class TableContract(BaseModel):
    """A documented warehouse table or view and its uniqueness grain."""

    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")

    table: str
    kind: Literal["table", "view"] = "table"
    grain: tuple[str, ...] = ()
    optional: bool = False
    """Created on first use (a saved run or prediction), so a missing table is not an issue."""


class ValidationIssue(BaseModel):
    """One problem found by :func:`validate_warehouse`."""

    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")

    table: str
    check: str
    detail: str


def _contract(table: str, grain: str = "", optional: bool = False) -> TableContract:
    columns = tuple(column.strip() for column in grain.split(",") if column.strip())
    return TableContract(table=table, grain=columns, optional=optional)


WAREHOUSE_CONTRACTS: Final[tuple[TableContract, ...]] = (
    _contract("bronze.nba_team_game_log", "game_id, team_id"),
    _contract("bronze.nba_player_game_log", "game_id, player_id"),
    _contract("silver.games", "game_id"),
    _contract("silver.team_game", "game_id, team_id"),
    _contract("silver.upcoming_games", "game_id"),
    _contract("bronze.nba_schedule", "game_id"),
    _contract("gold.team_strength", "game_id"),
    _contract("gold.team_form", "game_id, team_id"),
    _contract("gold.team_availability", "game_id, team_id"),
    _contract("gold.team_schedule", "game_id, team_id"),
    _contract("gold.team_strength_variants", "game_id, team_id"),
    _contract("gold.team_standings", "game_id, team_id"),
    _contract("gold.game_context", "game_id"),
    _contract("gold.team_style", "game_id, team_id"),
    _contract("gold.team_roster_detail", "game_id, team_id"),
    _contract("gold.team_lineup_metrics", "game_id, team_id"),
    _contract("gold.team_lineup10_metrics", "game_id, team_id"),
    _contract("gold.team_rapm", "game_id, team_id"),
    _contract("gold.team_rapm_variants", "game_id, team_id"),
    _contract("gold.team_pbp_strength", "game_id, team_id"),
    _contract("gold.team_availability_variants", "game_id, team_id", optional=True),
    _contract("gold.game_officials", "game_id"),
    _contract("bronze.nba_team_advanced", "game_id, team_id"),
    _contract("bronze.nba_team_misc", "game_id, team_id"),
    _contract("bronze.nba_team_scoring", "game_id, team_id"),
    _contract("bronze.nba_player_advanced", "game_id, player_id"),
    _contract("bronze.nba_player_bio", "season, player_id, team_id"),
    _contract("bronze.nba_team_rosters", "season, team_id, player_id"),
    _contract("bronze.espn_injury_reports", "fetched_at, espn_team, player_name"),
    _contract("bronze.nba_pbp", "game_id, seq"),
    _contract("bronze.nba_rotation", "game_id, player_id, in_time"),
    _contract("bronze.nba_game_summary", "game_id"),
    _contract("bronze.nba_officials", "game_id, official_id"),
    _contract("bronze.nba_period_scores", "game_id, team_id, period"),
    _contract("silver.stints", "game_id, stint"),
    _contract("bronze.nba_injury_reports", "file, game_date, matchup, team_id, player"),
    _contract("silver.injury_report", "espn_team, player_name"),
    _contract("silver.injury_absences", "game_id, team_id, player_id"),
    _contract("gold.team_allowed", "game_id, team_id"),
    _contract("gold.player_game_features", "game_id, player_id"),
    _contract("gold.team_allowed_by_position", "game_id, team_id, bucket"),
    _contract("gold.game_kalman", "game_id"),
    _contract("gold.league_trends", "game_id"),
    _contract("gold.player_bayes_rates", "game_id, player_id"),
    _contract("gold.player_extra_features", "game_id, player_id"),
    _contract("bronze.nba_player_tracking", "game_id, player_id", optional=True),
    _contract("gold.player_tracking_features", "game_id, player_id", optional=True),
    _contract("platinum.game_features", "game_id"),
    _contract("platinum.player_game_features", "game_id, player_id"),
    _contract("bronze.odds_api_snapshots", "requested_ts"),
    _contract("silver.odds_api_events", "requested_ts, event_id, copy_no"),
    _contract(
        "silver.odds_api_h2h_prices", "requested_ts, event_id, copy_no, bookmaker_key, outcome_side"
    ),
    _contract("silver.odds_api_event_games", "event_id"),
    _contract("silver.odds_api_close_h2h", "game_id, bookmaker_key"),
    _contract("gold.odds_api_close_by_game", "game_id"),
    _contract("platinum.game_odds", "game_id"),
    _contract("bronze.odds_api_player_prop_snapshots", "event_id, offset_minutes, request_markets"),
    _contract(
        "silver.odds_api_player_prop_prices",
        "game_id, market_key, player_name, bookmaker_key, offset_minutes, outcome_name, point, "
        "line_copy",
    ),
    _contract("silver.odds_api_player_prop_players", "game_id, player_name"),
    _contract(
        "silver.odds_api_player_prop_book_lines", "game_id, player_id, market_key, bookmaker_key"
    ),
    _contract("platinum.player_prop_lines", "game_id, player_id, market_key"),
    _contract("meta.build_state", "table_name", optional=True),
    _contract("meta.ingest_log", "source, loaded_at", optional=True),
    _contract("meta.feature_columns", "column_name", optional=True),
    _contract("meta.player_feature_columns", "column_name", optional=True),
    _contract("meta.game_predictions", "predicted_at, model, game_id", optional=True),
    _contract("meta.model_runs", "run_id", optional=True),
    _contract("meta.model_run_seasons", "run_id, season", optional=True),
    _contract("meta.model_run_predictions", "run_id, game_id", optional=True),
    _contract("meta.model_experiments", "run_at, family", optional=True),
    _contract("meta.prop_model_runs", "run_id", optional=True),
    _contract("meta.prop_model_run_predictions", "run_id, game_id, player_id", optional=True),
    _contract("meta.player_prop_predictions", optional=True),
    TableContract(table="platinum.training_set", kind="view"),
    TableContract(table="platinum.inference_set", kind="view"),
    TableContract(table="platinum.player_training_set", kind="view"),
    TableContract(table="platinum.player_inference_set", kind="view"),
)


def _contract_issues(
    connection: duckdb.DuckDBPyConnection, contract: TableContract
) -> list[ValidationIssue]:
    schema, table_name = contract.table.split(".")
    if not table_exists(connection, schema, table_name):
        if contract.optional:
            return []
        return [ValidationIssue(table=contract.table, check="exists", detail="missing")]
    try:
        connection.execute(f"SELECT * FROM {contract.table} LIMIT 0").fetchall()
    except duckdb.Error as error:
        return [
            ValidationIssue(table=contract.table, check="binds", detail=str(error).splitlines()[0])
        ]
    issues: list[ValidationIssue] = []
    if contract.grain:
        grain = ", ".join(contract.grain)
        duplicates = fetch_count(
            connection,
            f"SELECT count(*) FROM (SELECT {grain} FROM {contract.table} GROUP BY ALL HAVING count(*) > 1)",
        )
        if duplicates:
            issues.append(
                ValidationIssue(
                    table=contract.table, check="grain", detail=f"{duplicates} duplicate ({grain})"
                )
            )
    return issues


def validate_warehouse(
    connection: duckdb.DuckDBPyConnection, fetched_tables: Sequence[str] = ()
) -> list[ValidationIssue]:
    """Check every documented table and view: existence, binding and grain; then the update times.

    Tables present in the warehouse but not documented in :data:`WAREHOUSE_CONTRACTS`
    are reported too, so the documentation cannot silently fall behind. The game-day sources'
    times are checked by :func:`as_of.timing_issues`, and every table in ``fetched_tables``
    (those the daily update's fetches write) must be registered in ``as_of.GAME_DAY_SOURCES``.
    """
    issues = [
        issue
        for contract in WAREHOUSE_CONTRACTS
        for issue in _contract_issues(connection, contract)
    ]
    documented = {contract.table for contract in WAREHOUSE_CONTRACTS}
    for table in list_warehouse_tables(connection):
        if table not in documented:
            issues.append(
                ValidationIssue(
                    table=table, check="documented", detail="not in WAREHOUSE_CONTRACTS"
                )
            )
    timing = as_of.timing_issues(connection) + as_of.coverage_issues(fetched_tables)
    return issues + [
        ValidationIssue(table=issue.table, check=issue.check, detail=issue.detail)
        for issue in timing
    ]


# ---------------------------------------------------------------------------
# Orchestration and CLI
# ---------------------------------------------------------------------------
LAYER_BUILDERS: Final[dict[Layer, Callable[[duckdb.DuckDBPyConnection, int], None]]] = {
    "silver": build_silver,
    "platinum": build_platinum,
}
"""Layers this module builds. Bronze is loaded by ``src.nba`` and gold by ``src.features``."""


def build_layers(layers: Sequence[Layer]) -> None:
    """Bootstrap, then build the given layers in order on a read-write connection."""
    with connect() as connection:
        bootstrap(connection)
        run_id = int(time.time())
        logger.info(
            "Building warehouse -> %s  (run_id=%d)", get_settings().paths.warehouse_path, run_id
        )
        for layer in layers:
            builder = LAYER_BUILDERS.get(layer)
            if builder is None:
                logger.info("\n%s: nothing built here yet", layer.upper())
                continue
            builder(connection, run_id)
        log_layer_summary(connection)


def log_layer_summary(connection: duckdb.DuckDBPyConnection) -> None:
    """Log the number of tables in each schema."""
    rows = connection.execute("""
        SELECT table_schema, count(*) FROM information_schema.tables
        WHERE table_schema IN ('bronze','silver','gold','platinum','meta')
        GROUP BY 1 ORDER BY 1
    """).fetchall()
    logger.info("layers: %s", ", ".join(f"{schema}={count}" for schema, count in rows))


def _built_here(verdict: TableFreshness) -> bool:
    """Whether ``warehouse.py`` itself builds the table."""
    return (verdict.builder or "").startswith("python -m src.warehouse.warehouse")


def owned_layers_to_rebuild(report: Sequence[TableFreshness]) -> list[Layer]:
    """Layers containing a stale table that ``warehouse.py`` itself rebuilds."""
    stale_layers = {
        verdict.layer for verdict in report if verdict.status == "stale" and _built_here(verdict)
    }
    return [layer for layer in LAYER_ORDER if layer in stale_layers and layer in LAYER_BUILDERS]


def print_freshness(report: Sequence[TableFreshness]) -> int:
    """Print the freshness report and return the number of stale tables."""
    stale_count = 0
    for verdict in report:
        marker = {"ok": " ok  ", "stale": "STALE", "legacy": "legacy", "untracked": "untracked"}[
            verdict.status
        ]
        print(f"  [{marker:9}] {verdict.table:40} {verdict.reason}")
        if verdict.status == "stale":
            stale_count += 1
            print(f"               rebuild: {verdict.builder}")
    return stale_count


def list_tables() -> None:
    """Print every warehouse table and view with its row count."""
    with connect(read_only=True) as connection:
        rows = connection.execute("""
            SELECT table_schema, table_name, table_type FROM information_schema.tables
            WHERE table_schema IN ('bronze','silver','gold','platinum','meta')
            ORDER BY 1, 2""").fetchall()
        for schema, table_name, table_type in rows:
            row_count = count_rows(connection, f'"{schema}"."{table_name}"')
            kind = "view" if table_type == "VIEW" else ""
            print(f"  {schema + '.' + table_name:44} {row_count:>10,} {kind}")


def print_update_times(report: Sequence[as_of.SourceTiming]) -> None:
    """Print each game-day source's latest update time (UTC) and its legacy rows."""
    print("\nGame-day update times (UTC):")
    for timing in report:
        latest: object = "never" if timing.latest is None else pd.Timestamp(timing.latest)
        if isinstance(
            latest, pd.Timestamp
        ):  # a naive time is shown as stored (--validate flags it)
            latest = latest.tz_convert("UTC") if latest.tzinfo else f"{latest} (no time zone)"
        legacy = f", {timing.legacy:,} legacy rows (before stamps)" if timing.legacy else ""
        print(
            f"  {timing.table:32} {timing.time_column:13} latest {latest}  "
            f"{timing.stamped:,} stamped{legacy}"
        )


def run_freshness_check() -> int:
    """``--check``: print per-table freshness and update times; return 1 if any table is stale."""
    with connect(read_only=True) as connection:
        report = freshness_report(connection)
        times = as_of.timing_report(connection)
    stale_count = print_freshness(report)
    print_update_times(times)
    print("\nup to date" if stale_count == 0 else f"\n{stale_count} stale table(s)")
    return 1 if stale_count else 0


def run_validation() -> int:
    """``--validate``: print schema/grain issues and return 1 if any were found."""
    from src.warehouse import daily_update  # imported here: it imports this module

    with connect(read_only=True) as connection:
        issues = validate_warehouse(connection, daily_update.fetched_tables())
    for issue in issues:
        print(f"  [{issue.check}] {issue.table}: {issue.detail}")
    print("\nwarehouse valid" if not issues else f"\n{len(issues)} issue(s)")
    return 1 if issues else 0


def run_auto_rebuild() -> int:
    """``--auto``: rebuild stale layers owned here and list stale tables owned elsewhere."""
    with connect(read_only=True) as connection:
        report = freshness_report(connection)
    layers_to_rebuild = owned_layers_to_rebuild(report)
    if layers_to_rebuild:
        build_layers(layers_to_rebuild)
    for verdict in report:
        rebuilt = _built_here(verdict) and verdict.layer in layers_to_rebuild
        if verdict.status == "stale" and not rebuilt:
            print(f"  still stale: {verdict.table} — run: {verdict.builder}")
    return 0


def main(argv: list[str] | None = None) -> int:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(description="Build and inspect the layered DuckDB warehouse")
    parser.add_argument(
        "--layers",
        nargs="+",
        default=["silver"],
        choices=["silver", "gold", "platinum", "all"],
        help="layers to build (bronze is loaded by src.nba.fetch_game_logs)",
    )
    parser.add_argument("--list", action="store_true", help="list tables and row counts")
    parser.add_argument(
        "--check", action="store_true", help="per-table freshness; exit 1 if any is stale"
    )
    parser.add_argument(
        "--validate", action="store_true", help="schema and grain checks (read-only)"
    )
    parser.add_argument(
        "--auto", action="store_true", help="rebuild stale layers owned by this module"
    )
    arguments = parser.parse_args(argv)

    if arguments.list:
        list_tables()
        return 0
    if arguments.check:
        return run_freshness_check()
    if arguments.validate:
        return run_validation()
    if arguments.auto:
        return run_auto_rebuild()
    requested_layers: list[Layer] = (
        [layer for layer in LAYER_ORDER if layer != "bronze"]
        if "all" in arguments.layers
        else list(arguments.layers)
    )
    build_layers(requested_layers)
    return 0


if __name__ == "__main__":
    sys.exit(main())
