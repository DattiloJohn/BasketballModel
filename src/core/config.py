"""Project-wide settings: filesystem locations, resource limits and logging.

Every path is derived from the repository root (the parent of ``src/``), never from
the current working directory, so the pipeline behaves identically whether it is run
from the repo root, a notebook, or an IDE.

Three environment variables tune a run without code changes:

``NBA_N_JOBS``
    CPU parallelism for model search (default 4; ``-1`` = all cores). Kept low by
    default because the machine is shared with other work.
``NBA_DUCKDB_THREADS``
    DuckDB worker threads (default: DuckDB's own choice). Set to ``1`` for bit-for-bit
    reproducible SQL builds — parallel float aggregation can otherwise round a handful
    of values differently from run to run.
``NBA_WAREHOUSE``
    Alternative warehouse file, e.g. a scratch copy for experiments.
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from functools import cache
from pathlib import Path
from typing import Final

from pydantic import BaseModel, ConfigDict
from sports_core.settings import (
    DEFAULT_N_JOBS,
    RuntimeSettings,
    SettingsError,
    get_logger,
    read_runtime_settings,
)

__all__ = [
    "DEFAULT_N_JOBS",
    "ENVIRONMENT_PREFIX",
    "PROJECT_ROOT",
    "WAREHOUSE_VARIABLE",
    "ProjectPaths",
    "ProjectSettings",
    "RuntimeSettings",
    "SettingsError",
    "get_logger",
    "get_settings",
]

PROJECT_ROOT: Final[Path] = Path(__file__).resolve().parents[2]

ENVIRONMENT_PREFIX: Final[str] = "NBA"
"""Every setting's name starts with this, e.g. ``NBA_N_JOBS``."""
WAREHOUSE_VARIABLE: Final[str] = f"{ENVIRONMENT_PREFIX}_WAREHOUSE"


class ProjectPaths(BaseModel):
    """Every filesystem location the pipeline reads from or writes to."""

    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")

    project_root: Path
    data_dir: Path
    warehouse_path: Path

    @classmethod
    def for_project_root(
        cls, project_root: Path, warehouse_path: Path | None = None
    ) -> ProjectPaths:
        """Build the standard layout under ``project_root``.

        Args:
            project_root: Repository root directory.
            warehouse_path: Optional replacement for ``data/warehouse.duckdb``.

        Returns:
            The resolved project paths.
        """
        data_dir = project_root / "data"
        return cls(
            project_root=project_root,
            data_dir=data_dir,
            warehouse_path=warehouse_path or data_dir / "warehouse.duckdb",
        )


class ProjectSettings(BaseModel):
    """Paths plus runtime limits — the single configuration object for a run."""

    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")

    paths: ProjectPaths
    runtime: RuntimeSettings

    @classmethod
    def from_environment(cls, environment: Mapping[str, str] | None = None) -> ProjectSettings:
        """Read settings from environment variables (see the module docstring).

        Args:
            environment: Variables to read; defaults to ``os.environ``.

        Returns:
            Validated project settings.

        Raises:
            SettingsError: If a variable is set to an unusable value.
        """
        variables = os.environ if environment is None else environment
        warehouse_override = variables.get(WAREHOUSE_VARIABLE)
        paths = ProjectPaths.for_project_root(
            PROJECT_ROOT,
            warehouse_path=Path(warehouse_override) if warehouse_override else None,
        )
        return cls(paths=paths, runtime=read_runtime_settings(variables, ENVIRONMENT_PREFIX))


@cache
def get_settings() -> ProjectSettings:
    """Return the process-wide settings, read from the environment on first use."""
    return ProjectSettings.from_environment()
