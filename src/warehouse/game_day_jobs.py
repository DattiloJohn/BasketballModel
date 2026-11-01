"""Run the daily update and log timed predictions on a schedule (macOS launchd agents).

Two LaunchAgents, in the Mac's local time (New York):

* ``com.nba.daily-update`` at 05:00: ``python -m src.warehouse.daily_update`` (last night's
  results, the schedule, the injury report and every rebuild).
* ``com.nba.log-predictions`` every hour at :15 from 06:15 to 23:15:
  ``python -m src.modeling.predict --refresh-injuries --days 2 --model …`` for the models the
  betting dashboard reads (:data:`LOGGED_MODELS`). Each run (about two minutes) takes a new
  injury report, predicts the next two dates with games and saves them with their time; a game
  that has tipped off is skipped, and the evening runs cover the next day's early games. Tip-offs
  are on the hour or the half hour, so a run at :15 is saved before the next cutoff and the
  dashboard finds a prediction at every hour from 6 to 1 hours before tip-off.

A Mac that is asleep at a run time runs the job once when it wakes; one that is off skips it.
Output goes to ``data/logs/<label>.log``.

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
from src.modeling.backtest import ALL_COLUMNS_COMPARISON, LINEUP_COMPARISON
from src.modeling.win_model import ADOPTED_MODEL

PYTHON: Final[str] = "/Library/Frameworks/Python.framework/Versions/3.12/bin/python3"
AGENTS_DIRECTORY: Final[Path] = Path.home() / "Library" / "LaunchAgents"
LOG_DIRECTORY: Final[Path] = PROJECT_ROOT / "data" / "logs"
LOGGED_MODELS: Final[tuple[str, ...]] = (ADOPTED_MODEL, LINEUP_COMPARISON, ALL_COLUMNS_COMPARISON)
"""The models logged every hour: the ones the betting dashboard bets by hour."""
PREDICTION_HOURS: Final[tuple[int, ...]] = tuple(range(6, 24))
PREDICTION_MINUTE: Final[int] = 15


class Job(BaseModel):
    """One scheduled command."""

    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")

    label: str
    module: str
    arguments: tuple[str, ...] = ()
    times: tuple[tuple[int, int], ...]
    """(hour, minute) in local time."""


JOBS: Final[tuple[Job, ...]] = (
    Job(label="com.nba.daily-update", module="src.warehouse.daily_update", times=((5, 0),)),
    Job(
        label="com.nba.log-predictions",
        module="src.modeling.predict",
        arguments=("--refresh-injuries", "--days", "2", "--model", *LOGGED_MODELS),
        times=tuple((hour, PREDICTION_MINUTE) for hour in PREDICTION_HOURS),
    ),
)


def plist(job: Job) -> dict[str, Any]:
    """The launchd property list that runs ``job`` from the repository root."""
    log = str(LOG_DIRECTORY / f"{job.label}.log")
    return {
        "Label": job.label,
        "ProgramArguments": [PYTHON, "-m", job.module, *job.arguments],
        "WorkingDirectory": str(PROJECT_ROOT),
        "StartCalendarInterval": [{"Hour": hour, "Minute": minute} for hour, minute in job.times],
        "StandardOutPath": log,
        "StandardErrorPath": log,
        "EnvironmentVariables": {"PYTHONUNBUFFERED": "1"},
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
    parser = argparse.ArgumentParser(description="Schedule the daily update and logged predictions")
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
