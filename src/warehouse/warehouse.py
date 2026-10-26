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

Bronze tables are loaded by their own modules (``python -m src.nba.fetch_game_logs``); the
full build order is documented in docs/markdown/README.md and reported by ``--check``.

CLI
---
    python -m src.warehouse.warehouse                # create the schemas, macros and meta tables
    python -m src.warehouse.warehouse --check        # per-table freshness, exit 1 if anything is stale
    python -m src.warehouse.warehouse --validate     # schema and grain checks (read-only)
    python -m src.warehouse.warehouse --list
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Final, Literal

import duckdb
from pydantic import BaseModel, ConfigDict

from src.core.config import get_logger, get_settings
from src.core.sql_helpers import count_rows, fetch_count, table_exists
from src.warehouse.warehouse_meta import (
    WAREHOUSE_SCHEMAS,
    TableFreshness,
    ensure_meta_tables,
    freshness_report,
    list_warehouse_tables,
)

logger = get_logger(__name__)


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
# CLI
# ---------------------------------------------------------------------------
def initialise() -> None:
    """Create the warehouse file, its schemas, macros and ``meta`` tables."""
    with connect() as connection:
        bootstrap(connection)
        log_layer_summary(connection)
    logger.info("warehouse ready -> %s", get_settings().paths.warehouse_path)


def log_layer_summary(connection: duckdb.DuckDBPyConnection) -> None:
    """Log the number of tables in each schema."""
    rows = connection.execute("""
        SELECT table_schema, count(*) FROM information_schema.tables
        WHERE table_schema IN ('bronze','silver','gold','platinum','meta')
        GROUP BY 1 ORDER BY 1
    """).fetchall()
    logger.info("layers: %s", ", ".join(f"{schema}={count}" for schema, count in rows))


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


def main(argv: list[str] | None = None) -> int:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(description="Build and inspect the layered DuckDB warehouse")
    parser.add_argument("--list", action="store_true", help="list tables and row counts")
    parser.add_argument(
        "--check", action="store_true", help="per-table freshness; exit 1 if any is stale"
    )
    parser.add_argument(
        "--validate", action="store_true", help="schema and grain checks (read-only)"
    )
    arguments = parser.parse_args(argv)

    if arguments.list:
        list_tables()
        return 0
    if arguments.check:
        return run_freshness_check()
    if arguments.validate:
        return run_validation()
    initialise()
    return 0


if __name__ == "__main__":
    sys.exit(main())
