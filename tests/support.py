"""Shared helpers for the test suite: typed scalar queries."""

from __future__ import annotations

import duckdb


def query_value(connection: duckdb.DuckDBPyConnection, sql: str) -> object:
    """First column of the first row (``None`` for SQL NULL)."""
    row = connection.execute(sql).fetchone()
    assert row is not None, f"query returned no rows: {sql}"
    value: object = row[0]
    return value


def query_int(connection: duckdb.DuckDBPyConnection, sql: str) -> int:
    """First column of the first row as an integer; fails the test if it is NULL."""
    value = query_value(connection, sql)
    assert isinstance(value, int), f"expected an integer, got {value!r}"
    return value
