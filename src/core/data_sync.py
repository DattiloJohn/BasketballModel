"""Back up the data folder to Cloudflare R2 and restore it, using ``rclone`` and ``zstd``.

The warehouse is uploaded as a compressed, dated snapshot (the newest few are kept) and
``data/raw/`` (optionally ``data/models/``) as plain files. Nothing is ever synced, so a
file deleted locally stays in the bucket.

``NBA_DATA_REMOTE`` names the rclone destination (default ``R2:nba-data``; remote names are
case-sensitive). Credentials live in rclone's own config, never in this project.
"""

from __future__ import annotations

import argparse
import os
import subprocess
from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Final

import duckdb
from pydantic import BaseModel, ConfigDict, Field

from src.core.config import ProjectPaths, get_logger, get_settings

REMOTE_VARIABLE: Final[str] = "NBA_DATA_REMOTE"
DEFAULT_REMOTE: Final[str] = "R2:nba-data"
SNAPSHOT_SUFFIX: Final[str] = ".duckdb.zst"
# A token scoped to one bucket may not create buckets, and raw/ is very many small files.
UPLOAD_FLAGS: Final[tuple[str, ...]] = ("-P", "--s3-no-check-bucket", "--transfers=32")

CommandRunner = Callable[[Sequence[str]], str]

LOGGER = get_logger(__name__)


class DataSyncError(RuntimeError):
    """Raised when a backup or restore would be unsafe or incomplete."""


class SyncConfig(BaseModel):
    """Where the data lives locally and remotely, and how much history to keep."""

    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")

    paths: ProjectPaths
    remote: str = DEFAULT_REMOTE
    include_models: bool = False
    force: bool = False
    snapshots_kept: int = Field(default=3, ge=1)

    @property
    def folders(self) -> tuple[str, ...]:
        """Data folders copied file by file."""
        return ("raw", "models") if self.include_models else ("raw",)


def run_command(command: Sequence[str]) -> str:
    """Run a command and return its standard output; progress and errors go to the console."""
    return subprocess.run(command, check=True, stdout=subprocess.PIPE, text=True).stdout


def list_snapshots(config: SyncConfig, run: CommandRunner) -> list[str]:
    """Return the warehouse snapshot names in the bucket, oldest first."""
    listing = run(["rclone", "lsf", "--files-only", f"{config.remote}/warehouse"])
    return sorted(name for name in listing.splitlines() if name.endswith(SNAPSHOT_SUFFIX))


def _require_sources(config: SyncConfig) -> None:
    warehouse = config.paths.warehouse_path
    if not warehouse.is_file():
        raise DataSyncError(f"No warehouse to back up at {warehouse}")
    if Path(f"{warehouse}.wal").exists():
        raise DataSyncError("The warehouse has a .wal file: a write is running or unfinished")
    for name in config.folders:
        folder = config.paths.data_dir / name
        if not folder.is_dir() or not any(folder.iterdir()):
            raise DataSyncError(f"Nothing to back up in {folder}")


def _compress_warehouse(config: SyncConfig, archive: Path, run: CommandRunner) -> None:
    """Compress the warehouse while a read-only connection keeps writers out."""
    try:
        connection = duckdb.connect(str(config.paths.warehouse_path), read_only=True)
    except duckdb.Error as error:
        raise DataSyncError(f"The warehouse is in use, try again later: {error}") from error
    try:
        LOGGER.info("Compressing the warehouse (scheduled jobs cannot write until this ends)")
        run(["zstd", "-f", "-q", "-T4", str(config.paths.warehouse_path), "-o", str(archive)])
    finally:
        connection.close()


def _require_plausible_size(config: SyncConfig, archive: Path, run: CommandRunner) -> None:
    """Stop a half-built warehouse from pushing good snapshots out of the history."""
    snapshots = list_snapshots(config, run)
    if not snapshots or config.force:
        return
    latest = f"{config.remote}/warehouse/{snapshots[-1]}"
    previous_size = int(run(["rclone", "lsf", "--format", "s", latest]).strip())
    if archive.stat().st_size < previous_size / 2:
        raise DataSyncError(
            "This snapshot is under half the size of the last one; check the warehouse, "
            "or rerun with --force"
        )


def push(config: SyncConfig, run: CommandRunner = run_command) -> None:
    """Upload the data folders and a new warehouse snapshot, then drop the oldest snapshots.

    Args:
        config: Local paths, remote and retention.
        run: Command runner (replaced in tests).

    Raises:
        DataSyncError: If a source is missing, in use, or implausibly small.
    """
    _require_sources(config)
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    archive = config.paths.data_dir / f"warehouse-{stamp}{SNAPSHOT_SUFFIX}"
    try:
        _compress_warehouse(config, archive, run)
        _require_plausible_size(config, archive, run)
        target = f"{config.remote}/warehouse/{archive.name}"
        run(["rclone", "copyto", *UPLOAD_FLAGS, str(archive), target])
    finally:
        archive.unlink(missing_ok=True)
    for name in config.folders:
        source = str(config.paths.data_dir / name)
        run(["rclone", "copy", *UPLOAD_FLAGS, "--fast-list", source, f"{config.remote}/{name}"])
    for old in list_snapshots(config, run)[: -config.snapshots_kept]:
        run(["rclone", "deletefile", f"{config.remote}/warehouse/{old}"])
    LOGGER.info("Backup finished: %s", config.remote)


def pull(config: SyncConfig, run: CommandRunner = run_command) -> None:
    """Restore the newest warehouse snapshot and the data folders.

    Args:
        config: Local paths and remote; ``force`` allows overwriting local files.
        run: Command runner (replaced in tests).

    Raises:
        DataSyncError: If there is no snapshot, or a local warehouse would be overwritten.
    """
    warehouse = config.paths.warehouse_path
    if Path(f"{warehouse}.wal").exists() or (warehouse.exists() and not config.force):
        raise DataSyncError(f"{warehouse} (or its .wal) exists; move it, or use --force")
    snapshots = list_snapshots(config, run)
    if not snapshots:
        raise DataSyncError(f"No warehouse snapshot in {config.remote}/warehouse")
    warehouse.parent.mkdir(parents=True, exist_ok=True)
    archive = warehouse.parent / snapshots[-1]
    restored = Path(f"{warehouse}.restoring")
    try:
        run(["rclone", "copyto", "-P", f"{config.remote}/warehouse/{archive.name}", str(archive)])
        run(["zstd", "-d", "-f", "-q", str(archive), "-o", str(restored)])
        restored.replace(warehouse)
    finally:
        archive.unlink(missing_ok=True)
        restored.unlink(missing_ok=True)
    keep_local = [] if config.force else ["--ignore-existing"]
    for name in config.folders:
        source, target = f"{config.remote}/{name}", str(config.paths.data_dir / name)
        run(["rclone", "copy", "-P", *keep_local, source, target])
    LOGGER.info("Restored %s from %s", warehouse, archive.name)


def main(arguments: Sequence[str] | None = None) -> None:
    """Command line: ``push`` or ``pull``."""
    parser = argparse.ArgumentParser(description="Back up or restore the data folder.")
    parser.add_argument("action", choices=("push", "pull"))
    parser.add_argument("--include-models", action="store_true", help="also copy data/models")
    parser.add_argument("--force", action="store_true", help="override the safety checks")
    options = parser.parse_args(arguments)
    config = SyncConfig(
        paths=get_settings().paths,
        remote=os.environ.get(REMOTE_VARIABLE, DEFAULT_REMOTE),
        include_models=options.include_models,
        force=options.force,
    )
    action = push if options.action == "push" else pull
    action(config)


if __name__ == "__main__":
    main()
