"""Tests for src.warehouse.warehouse: bootstrap and table contracts."""

from __future__ import annotations

import unittest

import duckdb

from src.warehouse.warehouse import bootstrap, validate_warehouse
from tests.support import query_value


class TestBootstrap(unittest.TestCase):
    def test_creates_schemas_and_macros(self) -> None:
        connection = duckdb.connect()
        bootstrap(connection)
        schemas = {
            row[0]
            for row in connection.execute("SELECT schema_name FROM duckdb_schemas()").fetchall()
        }
        self.assertLessEqual({"bronze", "silver", "gold", "platinum", "meta"}, schemas)
        self.assertEqual(query_value(connection, "SELECT possessions(80, 10, 12, 20)"), 90.8)
        self.assertIsNone(query_value(connection, "SELECT safe_div(1, 0)"))


class TestValidateWarehouse(unittest.TestCase):
    def setUp(self) -> None:
        self.connection = duckdb.connect()
        bootstrap(self.connection)

    def test_missing_tables_are_reported(self) -> None:
        checks = {(issue.table, issue.check) for issue in validate_warehouse(self.connection)}
        self.assertIn(("bronze.nba_team_game_log", "exists"), checks)

    def test_duplicate_grain_and_undocumented_tables_are_reported(self) -> None:
        self.connection.execute(
            "CREATE TABLE bronze.nba_team_game_log AS "
            "SELECT * FROM (VALUES ('001', 1), ('001', 1)) AS t(game_id, team_id)"
        )
        self.connection.execute("CREATE TABLE bronze.stray AS SELECT 1 AS x")
        checks = {(issue.table, issue.check) for issue in validate_warehouse(self.connection)}
        self.assertIn(("bronze.nba_team_game_log", "grain"), checks)
        self.assertIn(("bronze.stray", "documented"), checks)


if __name__ == "__main__":
    unittest.main()
