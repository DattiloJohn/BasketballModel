"""Tests for src.core.data_sync: backup and restore safety, with no network or rclone."""

from __future__ import annotations

import tempfile
import unittest
from collections.abc import Sequence
from pathlib import Path

import duckdb

from src.core.config import ProjectPaths
from src.core.data_sync import DataSyncError, SyncConfig, pull, push


class FakeCommands:
    """Records commands and imitates the bucket listing and zstd's output file."""

    def __init__(self, snapshots: Sequence[str] = (), previous_size: int = 0) -> None:
        self.snapshots = list(snapshots)
        self.previous_size = previous_size
        self.commands: list[list[str]] = []

    def __call__(self, command: Sequence[str]) -> str:
        self.commands.append(list(command))
        if command[:2] == ["rclone", "lsf"]:
            if "--format" in command:
                return f"{self.previous_size}\n"
            return "\n".join(self.snapshots)
        if command[0] == "zstd":
            Path(command[-1]).write_bytes(b"data")
        if command[:2] == ["rclone", "copyto"] and command[-1].startswith("R2:"):
            self.snapshots.append(command[-1].rsplit("/", 1)[1])
        return ""

    def verbs(self) -> list[str]:
        return [command[1] for command in self.commands if command[0] == "rclone"]


class TestDataSync(unittest.TestCase):
    def setUp(self) -> None:
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.paths = ProjectPaths.for_project_root(Path(folder.name))
        (self.paths.data_dir / "raw").mkdir(parents=True)
        (self.paths.data_dir / "raw" / "file.json").write_text("{}")
        duckdb.connect(str(self.paths.warehouse_path)).close()

    def test_push_copies_prunes_and_never_syncs(self) -> None:
        old = [f"warehouse-2026010{day}T000000Z.duckdb.zst" for day in (1, 2, 3)]
        commands = FakeCommands(old)
        push(SyncConfig(paths=self.paths), commands)
        self.assertNotIn("sync", commands.verbs())
        deleted = [command[-1] for command in commands.commands if "deletefile" in command]
        self.assertEqual(deleted, [f"R2:nba-data/warehouse/{old[0]}"])
        self.assertEqual(list(self.paths.data_dir.glob("*.zst")), [])

    def test_push_refuses_missing_or_unfinished_sources(self) -> None:
        commands = FakeCommands()
        Path(f"{self.paths.warehouse_path}.wal").touch()
        with self.assertRaises(DataSyncError):
            push(SyncConfig(paths=self.paths), commands)
        Path(f"{self.paths.warehouse_path}.wal").unlink()
        (self.paths.data_dir / "raw" / "file.json").unlink()
        with self.assertRaises(DataSyncError):
            push(SyncConfig(paths=self.paths), commands)
        self.assertEqual(commands.commands, [])

    def test_push_refuses_a_warehouse_open_for_writing(self) -> None:
        writer = duckdb.connect(str(self.paths.warehouse_path))
        self.addCleanup(writer.close)
        with self.assertRaises(DataSyncError):
            push(SyncConfig(paths=self.paths), FakeCommands())

    def test_push_refuses_a_much_smaller_snapshot(self) -> None:
        commands = FakeCommands(["warehouse-20260101T000000Z.duckdb.zst"], previous_size=1000)
        with self.assertRaises(DataSyncError):
            push(SyncConfig(paths=self.paths), commands)
        self.assertNotIn("copyto", commands.verbs())

    def test_pull_keeps_a_local_warehouse_unless_forced(self) -> None:
        commands = FakeCommands(["warehouse-20260101T000000Z.duckdb.zst"])
        with self.assertRaises(DataSyncError):
            pull(SyncConfig(paths=self.paths), commands)
        self.assertEqual(commands.commands, [])
        pull(SyncConfig(paths=self.paths, force=True), commands)
        self.assertEqual(self.paths.warehouse_path.read_bytes(), b"data")

    def test_pull_needs_a_snapshot(self) -> None:
        self.paths.warehouse_path.unlink()
        with self.assertRaises(DataSyncError):
            pull(SyncConfig(paths=self.paths), FakeCommands())


if __name__ == "__main__":
    unittest.main()
