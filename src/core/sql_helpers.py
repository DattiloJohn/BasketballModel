"""Small, pure helpers for generating and running DuckDB SQL.

Builders assemble their SQL from Python so windows, metric lists and thresholds live
in one place. The fragments they share are defined here once.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from typing import TypeAlias

import duckdb

SqlText: TypeAlias = str
"""A SQL statement or fragment."""

QualifiedTableName: TypeAlias = str
"""A ``schema.table`` name such as ``bronze.nba_team_game_log``."""


def sql_string_literal(value: str) -> SqlText:
    """Quote ``value`` as a SQL string literal, escaping embedded quotes."""
    escaped = value.replace("'", "''")
    return f"'{escaped}'"


def sql_in_list(values: Iterable[str]) -> SqlText:
    """Render strings as a parenthesised SQL ``IN`` list, e.g. ``('BOS', 'NYK')``."""
    return "(" + ", ".join(sql_string_literal(value) for value in values) + ")"


def table_exists(
    connection: duckdb.DuckDBPyConnection, schema: str, table: str, catalog: str | None = None
) -> bool:
    """Return whether ``schema.table`` (a table or view) exists.

    Args:
        connection: Open DuckDB connection.
        schema: Schema name, e.g. ``bronze``.
        table: Table or view name.
        catalog: Restrict to an attached database (e.g. ``wh``); ``None`` searches all.
    """
    sql = "SELECT count(*) FROM information_schema.tables WHERE table_schema = ? AND table_name = ?"
    parameters: list[str] = [schema, table]
    if catalog is not None:
        sql += " AND table_catalog = ?"
        parameters.append(catalog)
    return fetch_count(connection, sql, parameters) > 0


def fetch_count(
    connection: duckdb.DuckDBPyConnection, sql: SqlText, parameters: Sequence[object] | None = None
) -> int:
    """Run a query whose first column of the first row is an integer and return it."""
    if parameters:
        row = connection.execute(sql, parameters).fetchone()
    else:
        row = connection.execute(sql).fetchone()
    if row is None or row[0] is None:
        return 0
    return int(row[0])


def fetch_optional_float(connection: duckdb.DuckDBPyConnection, sql: SqlText) -> float | None:
    """Run a query returning a single number (or NULL) and return it as ``float | None``."""
    row = connection.execute(sql).fetchone()
    if row is None or row[0] is None:
        return None
    return float(row[0])


def count_rows(connection: duckdb.DuckDBPyConnection, table: QualifiedTableName) -> int:
    """Return the number of rows in ``table``."""
    return fetch_count(connection, f"SELECT count(*) FROM {table}")
