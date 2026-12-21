"""Run the daily update and log timed predictions on a schedule (macOS launchd agents).

Four LaunchAgents, in the Mac's local time (New York): three inside the 3 PM to 11 PM game window
and a backup after it.

* ``com.nba.stay-awake`` at 14:25: ``caffeinate -i -s`` until 23:15, so a laptop on power does
  not sleep while the window runs (closing the lid still sleeps it).
* ``com.nba.daily-update`` at 14:30: ``python -m src.warehouse.daily_update`` (last night's
  results, the schedule, the injury report and every rebuild), done before the first prediction.
* ``com.nba.log-predictions`` every half hour at :15 and :45 from 15:15 to 22:45:
  ``python -m src.modeling.predict --refresh-injuries --days 2 --model …`` for the models the
  betting dashboard reads, plus ``all columns C=0.01`` (:data:`LOGGED_MODELS`). Each run (about
  two minutes) takes a new
  injury report, predicts the next two dates with games and saves them with their time; a game
  that has tipped off is skipped, and the evening runs cover the next day's early games. Tip-offs
  are on the hour or the half hour, so the last run before one is 13-15 minutes ahead of it (the
  :45 run for an on-the-hour tip-off, the :15 run for a half-hour one), and the dashboard finds
  a prediction at every hour from 6 to 1 hours before tip-off and right before it. Games that
  tip off before 3 PM (weekend afternoons) get their last prediction from the previous evening.
* ``com.nba.backup`` at 23:00: ``python -m src.core.data_sync push`` (warehouse and raw files to
  R2), under its own ``caffeinate`` so the upload can outlast the stay-awake job.

A Mac that is asleep at a run time runs the job once when it wakes; one that is off skips it.
To wake a sleeping laptop for the window, run ``sudo pmset repeat wakeorpoweron MTWRFSU 14:20:00``
(README §1). Output goes to ``data/logs/<label>.log``.

    python -m src.warehouse.game_day_jobs --install
    python -m src.warehouse.game_day_jobs --status
    python -m src.warehouse.game_day_jobs --remove
"""

from __future__ import annotations

import argparse
import os
import plistlib
import subprocess
import sys
from pathlib import Path
from typing import Any, Final

from pydantic import BaseModel, ConfigDict

from src.core.config import PROJECT_ROOT
from src.modeling.backtest import (
    ALL_COLUMNS_COMPARISON,
    LINEUP_COMPARISON,
    PREVIOUS_COMPARISON,
)
from src.modeling.win_model import ADOPTED_MODEL

PYTHON: Final[str] = "/Library/Frameworks/Python.framework/Versions/3.12/bin/python3"
AGENTS_DIRECTORY: Final[Path] = Path.home() / "Library" / "LaunchAgents"
LOG_DIRECTORY: Final[Path] = PROJECT_ROOT / "data" / "logs"
LOGGED_MODELS: Final[tuple[str, ...]] = (
    ADOPTED_MODEL,
    LINEUP_COMPARISON,
    PREVIOUS_COMPARISON,
    ALL_COLUMNS_COMPARISON,
)
"""The models logged every hour: the ones the betting dashboard bets by hour, and the every-column
model at ``C=0.01`` (adopted until 2026-12-21), kept as a shadow of the adopted one."""
PREDICTION_HOURS: Final[tuple[int, ...]] = tuple(range(15, 23))
PREDICTION_MINUTES: Final[tuple[int, ...]] = (15, 45)
"""Runs at :15 and :45 from 15:15 to 22:45: the 3 PM to 11 PM window."""
STAY_AWAKE_SECONDS: Final[int] = 8 * 3600 + 50 * 60
"""From 14:25 to 23:15."""
TOOL_PATH: Final[str] = "/opt/homebrew/bin:/opt/miniconda3/bin:/usr/bin:/bin:/usr/sbin:/sbin"
"""launchd's own PATH misses ``rclone`` (Homebrew) and ``zstd`` (conda), which the backup runs."""


class Job(BaseModel):
    """One scheduled command."""

    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")

    label: str
    program: tuple[str, ...]
    """The command and its arguments."""
    times: tuple[tuple[int, int], ...]
    """(hour, minute) in local time."""


def python_module(module: str, *arguments: str) -> tuple[str, ...]:
    """The command that runs ``python -m module arguments``."""
    return (PYTHON, "-m", module, *arguments)


JOBS: Final[tuple[Job, ...]] = (
    Job(
        label="com.nba.stay-awake",
        program=("/usr/bin/caffeinate", "-i", "-s", "-t", str(STAY_AWAKE_SECONDS)),
        times=((14, 25),),
    ),
    Job(
        label="com.nba.daily-update",
        program=python_module("src.warehouse.daily_update"),
        times=((14, 30),),
    ),
    Job(
        label="com.nba.log-predictions",
        program=python_module(
            "src.modeling.predict", "--refresh-injuries", "--days", "2", "--model", *LOGGED_MODELS
        ),
        times=tuple((hour, minute) for hour in PREDICTION_HOURS for minute in PREDICTION_MINUTES),
    ),
    Job(
        label="com.nba.backup",
        program=("/usr/bin/caffeinate", "-i", *python_module("src.core.data_sync", "push")),
        times=((23, 0),),
    ),
)


def plist(job: Job) -> dict[str, Any]:
    """The launchd property list that runs ``job`` from the repository root."""
    log = str(LOG_DIRECTORY / f"{job.label}.log")
    return {
        "Label": job.label,
        "ProgramArguments": list(job.program),
        "WorkingDirectory": str(PROJECT_ROOT),
        "StartCalendarInterval": [{"Hour": hour, "Minute": minute} for hour, minute in job.times],
        "StandardOutPath": log,
        "StandardErrorPath": log,
        "EnvironmentVariables": {"PYTHONUNBUFFERED": "1", "PATH": TOOL_PATH},
    }


def agent_path(job: Job) -> Path:
    """Where the job's property list is installed."""
    return AGENTS_DIRECTORY / f"{job.label}.plist"


def _launchctl(*arguments: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(["launchctl", *arguments], capture_output=True, text=True, check=False)


def _domain() -> str:
    return f"gui/{os.getuid()}"


def install(jobs: tuple[Job, ...] = JOBS) -> None:
    """Write each job's property list and (re)load it into launchd.

    Raises:
        RuntimeError: If launchd refuses a job.
    """
    AGENTS_DIRECTORY.mkdir(parents=True, exist_ok=True)
    LOG_DIRECTORY.mkdir(parents=True, exist_ok=True)
    for job in jobs:
        path = agent_path(job)
        _launchctl("bootout", f"{_domain()}/{job.label}")  # not loaded yet is fine
        path.write_bytes(plistlib.dumps(plist(job)))
        loaded = _launchctl("bootstrap", _domain(), str(path))
        if loaded.returncode != 0:
            raise RuntimeError(f"launchctl bootstrap {job.label}: {loaded.stderr.strip()}")


def remove(jobs: tuple[Job, ...] = JOBS) -> None:
    """Unload each job and delete its property list."""
    for job in jobs:
        _launchctl("bootout", f"{_domain()}/{job.label}")
        agent_path(job).unlink(missing_ok=True)


def status(job: Job) -> str:
    """One line: whether the job is installed and loaded, its last exit code and its log."""
    if not agent_path(job).exists():
        return f"{job.label}: not installed"
    loaded = _launchctl("print", f"{_domain()}/{job.label}")
    if loaded.returncode != 0:
        return f"{job.label}: installed, not loaded (run --install)"
    exit_codes = [
        line.split("=", 1)[1].strip()
        for line in loaded.stdout.splitlines()
        if line.strip().startswith("last exit code")
    ]
    last = exit_codes[0] if exit_codes else "never run"
    times = ", ".join(f"{hour:02d}:{minute:02d}" for hour, minute in job.times)
    return f"{job.label}: loaded; runs at {times}; last exit {last}; log {LOG_DIRECTORY / job.label}.log"


def main(argv: list[str] | None = None) -> int:
    """Install, remove or report the game-day jobs."""
    parser = argparse.ArgumentParser(
        description="Schedule the daily update, logged predictions and backup"
    )
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--install", action="store_true", help="install (or reinstall) the jobs")
    action.add_argument("--remove", action="store_true", help="unload and delete the jobs")
    action.add_argument("--status", action="store_true", help="whether each job is loaded")
    arguments = parser.parse_args(argv)
    if arguments.install:
        install()
    elif arguments.remove:
        remove()
    for job in JOBS:
        print(status(job))
    return 0


if __name__ == "__main__":
    sys.exit(main())
