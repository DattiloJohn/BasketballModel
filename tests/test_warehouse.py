"""Tests for src.warehouse.warehouse: bootstrap and table contracts."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest import mock

import duckdb

from src.warehouse import warehouse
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

    def test_meta_tables_are_optional_but_their_grain_is_checked(self) -> None:
        checks = {(issue.table, issue.check) for issue in validate_warehouse(self.connection)}
        self.assertNotIn(("meta.model_runs", "exists"), checks)
        self.connection.execute(
            "CREATE TABLE meta.model_runs AS SELECT * FROM (VALUES ('a'), ('a')) AS t(run_id)"
        )
        checks = {(issue.table, issue.check) for issue in validate_warehouse(self.connection)}
        self.assertIn(("meta.model_runs", "grain"), checks)


class TestLockedWarehouse(unittest.TestCase):
    def setUp(self) -> None:
        self.path = Path(tempfile.mkdtemp()) / "warehouse.duckdb"
        self.real_connect = duckdb.connect
        self.waits: list[float] = []

    def _locked_times(self, failures: int, message: str) -> mock.Mock:
        outcomes: list[object] = [duckdb.IOException(message)] * failures
        return mock.Mock(side_effect=[*outcomes, self.real_connect()])

    def test_a_busy_lock_is_waited_out(self) -> None:
        opener = self._locked_times(2, "IO Error: Could not set lock on file")
        with (
            mock.patch.object(duckdb, "connect", opener),
            mock.patch("time.sleep", self.waits.append),
        ):
            connection = warehouse.connect(path=self.path)
        self.assertEqual(connection.execute("SELECT 1").fetchone(), (1,))
        self.assertEqual(self.waits, [2.0, 4.0])

    def test_a_lock_that_never_clears_is_raised(self) -> None:
        opener = self._locked_times(warehouse.LOCK_RETRY.attempts, "Could not set lock on file")
        with (
            mock.patch.object(duckdb, "connect", opener),
            mock.patch("time.sleep", self.waits.append),
            self.assertRaises(warehouse.WarehouseLockedError),
        ):
            warehouse.connect(path=self.path)

    def test_other_io_errors_are_not_retried(self) -> None:
        opener = self._locked_times(1, "IO Error: disk full")
        with (
            mock.patch.object(duckdb, "connect", opener),
            mock.patch("time.sleep", self.waits.append),
            self.assertRaisesRegex(duckdb.IOException, "disk full"),
        ):
            warehouse.connect(path=self.path)
        self.assertEqual(self.waits, [])


class TestStaleFeatureTables(unittest.TestCase):
    def test_tables_the_daily_update_skips_are_left_joined(self) -> None:
        sql = warehouse.game_features_select(
            {"gold.team_form": ["a"], "gold.team_rapm_variants": ["b"]}, has_upcoming=False
        )  # fmt: skip
        self.assertIn("LEFT JOIN gold.team_rapm_variants AS h1", sql)
        self.assertIn("LEFT JOIN gold.team_rapm_variants AS a1", sql)
        self.assertIn("JOIN gold.team_form AS h0", sql)
        self.assertNotIn("LEFT JOIN gold.team_form", sql)

    def test_the_skipped_tables_are_not_daily_update_steps_and_have_the_right_contract(
        self,
    ) -> None:
        from src.warehouse import daily_update

        names = {step.name for step in daily_update.steps(2026)}
        skipped = {"team_rapm_variants", "team_pbp_strength", "team_availability_variants"}
        self.assertFalse((skipped | {"game_officials"}) & names)
        self.assertEqual(
            warehouse.NOT_IN_DAILY_UPDATE,
            {f"gold.{name}" for name in skipped},
        )
        contracts = {c.table: c for c in warehouse.WAREHOUSE_CONTRACTS}
        self.assertTrue(contracts["gold.team_availability_variants"].optional)
        self.assertFalse(contracts["gold.team_rapm_variants"].optional)
        self.assertEqual(
            warehouse.NOT_IN_DAILY_UPDATE & set(warehouse.TEAM_FEATURE_TABLES),
            warehouse.NOT_IN_DAILY_UPDATE,
        )


if __name__ == "__main__":
    unittest.main()
