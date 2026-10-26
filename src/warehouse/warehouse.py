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

This module builds the tables it owns (``silver.games``, ``silver.team_game``). Bronze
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
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Final, Literal

import duckdb
from pydantic import BaseModel, ConfigDict

from src.core.config import get_logger, get_settings
from src.core.sql_helpers import SqlText, count_rows, fetch_count, table_exists
from src.warehouse.warehouse_meta import (
    LAYER_ORDER,
    WAREHOUSE_SCHEMAS,
    Layer,
    QualityRule,
    TableBuild,
    TableFreshness,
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
    connection = duckdb.connect(str(warehouse_path), read_only=read_only)
    if settings.runtime.duckdb_threads is not None:
        connection.execute(f"SET threads={settings.runtime.duckdb_threads}")
    return connection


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


def silver_games_select() -> SqlText:
    """Game spine: one row per ``game_id``, home and away side by side.

    The home side is the team whose matchup reads ``vs.``. A game with no such team (both read
    ``@``: international games and NBA Cup semifinals since 2024-25) is a neutral-site game, and
    its lower ``team_id`` is filed as home. ``neutral_site`` also covers the 2020 Orlando bubble,
    where the API still names a designated home team.
    """
    return f"""
        WITH sides AS (
            SELECT t.*, {_side_sql("t")} AS side,
                   count(*) FILTER (WHERE t.matchup LIKE '% vs. %')
                       OVER (PARTITION BY t.game_id) = 0 AS no_home_listed,
                   row_number() OVER (PARTITION BY t.game_id ORDER BY t.team_id) AS team_order
            FROM bronze.nba_team_game_log AS t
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
                                                                  AS neutral_site
        FROM ranked AS h
        JOIN ranked AS a ON a.game_id = h.game_id AND NOT a.filed_home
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
        connection.execute(f"INSERT INTO silver.games {silver_games_select()}")
        enforce_quality_rules(connection, "silver.games", silver_games_quality_rules(connection))

    _materialise(
        connection, run_id, _silver_build("silver.games", ["bronze.nba_team_game_log"]), create
    )


def silver_games_quality_rules(connection: duckdb.DuckDBPyConnection) -> list[QualityRule]:
    """Every bronze game reaches the spine once, with a valid home side, length and result."""
    bronze_games = fetch_count(
        connection, "SELECT count(DISTINCT game_id) FROM bronze.nba_team_game_log"
    )
    spine_games = count_rows(connection, "silver.games")
    unexpected_sides = fetch_count(
        connection,
        "SELECT count(*) FROM (SELECT game_id FROM bronze.nba_team_game_log GROUP BY game_id "
        "HAVING count(*) <> 2 OR (count(*) FILTER (WHERE matchup LIKE '% vs. %') <> 1 "
        "AND count(*) FILTER (WHERE matchup LIKE '% @ %') <> 2))",
    )
    bad_lengths = fetch_count(
        connection,
        f"SELECT count(*) FROM bronze.nba_team_game_log WHERE min < {REGULATION_MINUTES} "
        f"OR (min - {REGULATION_MINUTES}) % {OVERTIME_MINUTES} <> 0",
    )
    ties = fetch_count(
        connection, "SELECT count(*) FROM silver.games WHERE home_score = away_score"
    )
    return [
        QualityRule(
            check_name="every_game_once",
            passed=bronze_games == spine_games,
            detail=f"{spine_games} spine games for {bronze_games} bronze games",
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


def build_silver(connection: duckdb.DuckDBPyConnection, run_id: int) -> None:
    """Build every silver table owned by this module."""
    logger.info("\nSILVER (cleaned / conformed)")
    build_silver_games(connection, run_id)
    build_silver_team_game(connection, run_id)


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------
class TableContract(BaseModel):
    """A documented warehouse table or view and its uniqueness grain."""

    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")

    table: str
    kind: Literal["table", "view"] = "table"
    grain: tuple[str, ...] = ()


class ValidationIssue(BaseModel):
    """One problem found by :func:`validate_warehouse`."""

    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")

    table: str
    check: str
    detail: str


def _contract(table: str, grain: str = "") -> TableContract:
    columns = tuple(column.strip() for column in grain.split(",") if column.strip())
    return TableContract(table=table, grain=columns)


WAREHOUSE_CONTRACTS: Final[tuple[TableContract, ...]] = (
    _contract("bronze.nba_team_game_log", "game_id, team_id"),
    _contract("bronze.nba_player_game_log", "game_id, player_id"),
    _contract("silver.games", "game_id"),
    _contract("silver.team_game", "game_id, team_id"),
)


def _contract_issues(
    connection: duckdb.DuckDBPyConnection, contract: TableContract
) -> list[ValidationIssue]:
    schema, table_name = contract.table.split(".")
    if not table_exists(connection, schema, table_name):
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


def validate_warehouse(connection: duckdb.DuckDBPyConnection) -> list[ValidationIssue]:
    """Check every documented table and view: existence, binding and grain.

    Tables present in the warehouse but not documented in :data:`WAREHOUSE_CONTRACTS`
    are reported too, so the documentation cannot silently fall behind.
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
    return issues


# ---------------------------------------------------------------------------
# Orchestration and CLI
# ---------------------------------------------------------------------------
LAYER_BUILDERS: Final[dict[Layer, Callable[[duckdb.DuckDBPyConnection, int], None]]] = {
    "silver": build_silver,
}
"""Layers this module builds. Bronze is loaded by ``src.nba.fetch_game_logs``."""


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


def owned_layers_to_rebuild(report: Sequence[TableFreshness]) -> list[Layer]:
    """Layers containing a stale table that ``warehouse.py`` itself rebuilds."""
    stale_layers = {
        verdict.layer
        for verdict in report
        if verdict.status == "stale"
        and (verdict.builder or "").startswith("python -m src.warehouse.warehouse")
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


def run_freshness_check() -> int:
    """``--check``: print per-table freshness and return 1 if any table is stale."""
    with connect(read_only=True) as connection:
        report = freshness_report(connection)
    stale_count = print_freshness(report)
    print("\nup to date" if stale_count == 0 else f"\n{stale_count} stale table(s)")
    return 1 if stale_count else 0


def run_validation() -> int:
    """``--validate``: print schema/grain issues and return 1 if any were found."""
    with connect(read_only=True) as connection:
        issues = validate_warehouse(connection)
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
        if verdict.status == "stale" and verdict.layer not in layers_to_rebuild:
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
