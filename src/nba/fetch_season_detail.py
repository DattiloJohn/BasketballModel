"""Season-level stats.nba.com dashboards, saved as raw JSON (200-ideas ideas 9, 10, 13, 22, 24, 25).

* ``rim_defense``: ``LeagueDashPtDefend`` at under 6 feet, per defender (idea 9).
* ``lineups5`` and ``lineups2``: ``LeagueDashLineups``, five- and two-man units (idea 10).
* ``roster_<team>``: ``CommonTeamRoster``, the roster and the coaching staff (idea 13).
* ``gleague_players``: the G League's player game logs (``LeagueGameLog``, league 20; idea 22).
* ``combine``: ``DraftCombinePlayerAnthro``, wingspan and standing reach (idea 24).
* ``playtype_<type>_<offensive|defensive>_<P|T>``: ``SynergyPlayTypes`` (2015-16 on; idea 25).

The dashboards are season totals as fetched, so a feature may read only a *previous* season's
values (or a refetch with ``date_to``); the coaching staff is the season's last. Files go to
``data/raw/season_detail/<season>/<name>.json.gz``; a saved file is fetched again only with
``--refetch`` (the current season's rosters change). ``--only roster`` fetches the jobs whose
name starts with ``roster`` (the rosters :mod:`src.nba.load_team_rosters` loads). Run it on its
own, never beside :mod:`src.nba.fetch_game_detail` (one puller at a time).
"""

from __future__ import annotations

import argparse
import sys
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Final

import requests

from src.core.config import get_logger
from src.core.http_client import with_retries
from src.nba.fetch_game_detail import (
    MAX_CONSECUTIVE_FAILURES,
    PAUSE_SECONDS,
    REQUEST_TIMEOUT_SECONDS,
    RETRY_POLICY,
    write_payload,
)
from src.nba.stats_api import TEAM_ID_RANGE, season_label

logger = get_logger(__name__)

RAW_ROOT: Final[Path] = Path("data/raw/season_detail")
PLAY_TYPES: Final[tuple[str, ...]] = (
    "Transition", "Isolation", "PRBallHandler", "PRRollman", "Postup", "Spotup", "Handoff", "Cut",
    "OffScreen", "OffRebound", "Misc",
)  # fmt: skip
FIRST_SYNERGY_SEASON: Final[int] = 2015
FIRST_COMBINE_SEASON: Final[int] = 2000


@dataclass(frozen=True)
class Job:
    """One season-level request: a file name and the call that fetches it."""

    season: int
    name: str
    endpoint: str
    params: tuple[tuple[str, object], ...]


def jobs_for(season: int) -> list[Job]:
    """Every request for ``season`` (Synergy from 2015-16)."""
    label = season_label(season)
    jobs = [
        Job(season, "rim_defense", "LeagueDashPtDefend",
            (("season", label), ("defense_category", "Less Than 6Ft"), ("per_mode_simple", "Totals"))),
        Job(season, "lineups5", "LeagueDashLineups",
            (("season", label), ("group_quantity", 5), ("per_mode_detailed", "Totals"))),
        Job(season, "lineups2", "LeagueDashLineups",
            (("season", label), ("group_quantity", 2), ("per_mode_detailed", "Totals"))),
        Job(season, "gleague_players", "LeagueGameLog",
            (("season", label), ("league_id", "20"), ("player_or_team_abbreviation", "P"))),
        Job(season, "combine", "DraftCombinePlayerAnthro", (("season_year", label),)),
    ]  # fmt: skip
    jobs += [
        Job(season, f"roster_{team}", "CommonTeamRoster", (("season", label), ("team_id", team)))
        for team in range(TEAM_ID_RANGE[0], TEAM_ID_RANGE[1] + 1)
    ]
    if season >= FIRST_SYNERGY_SEASON:
        jobs += [
            Job(season, f"playtype_{play}_{grouping}_{who}", "SynergyPlayTypes",
                (("season", label), ("play_type_nullable", play),
                 ("type_grouping_nullable", grouping), ("player_or_team_abbreviation", who),
                 ("per_mode_simple", "Totals")))
            for play in PLAY_TYPES for grouping in ("offensive", "defensive") for who in ("P", "T")
        ]  # fmt: skip
    return jobs


def path_for(root: Path, job: Job) -> Path:
    """Where a job's response is saved."""
    return root / str(job.season) / f"{job.name}.json.gz"


def fetch_payload_from_api(job: Job) -> object:
    """Call the job's endpoint through ``nba_api``."""
    from nba_api.stats import endpoints as nba  # imported here: slow, network-only

    endpoint = getattr(nba, job.endpoint)
    payload: object = endpoint(**dict(job.params), timeout=REQUEST_TIMEOUT_SECONDS).get_dict()
    return payload


def _attempt(fetcher: Callable[[Job], object], job: Job) -> Callable[[int], object]:
    def attempt(_attempt: int) -> object:
        return fetcher(job)

    return attempt


def fetch_jobs(
    jobs: Sequence[Job],
    root: Path,
    fetcher: Callable[[Job], object] = fetch_payload_from_api,
    sleep: Callable[[float], None] = time.sleep,
    pause: float = PAUSE_SECONDS,
    refetch: bool = False,
) -> tuple[int, int, bool]:
    """Fetch the unsaved jobs (every job with ``refetch``) in turn; (saved, failed, stopped)."""
    saved = failed = in_a_row = 0
    errors = (requests.RequestException, ValueError, KeyError, AttributeError)
    for job in jobs:
        if path_for(root, job).exists() and not refetch:
            continue
        try:
            payload = with_retries(_attempt(fetcher, job), RETRY_POLICY, errors, sleep=sleep)
        except errors as error:
            failed, in_a_row = failed + 1, in_a_row + 1
            logger.warning("%s %s failed: %s", job.season, job.name, error)
            if in_a_row >= MAX_CONSECUTIVE_FAILURES:
                return saved, failed, True
        else:
            write_payload(path_for(root, job), payload)
            saved, in_a_row = saved + 1, 0
        sleep(pause)
    return saved, failed, False


def main(argv: list[str] | None = None) -> int:
    """Fetch the season dashboards for the given seasons (resumes)."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--seasons", type=int, nargs="+", default=list(range(2010, 2027)))
    parser.add_argument("--root", type=Path, default=RAW_ROOT)
    parser.add_argument("--only", help="fetch only the jobs whose name starts with this")
    parser.add_argument("--refetch", action="store_true", help="fetch saved files again")
    args = parser.parse_args(argv)
    jobs = [job for season in args.seasons for job in jobs_for(season)
            if args.only is None or job.name.startswith(args.only)]  # fmt: skip
    saved, failed, stopped = fetch_jobs(jobs, args.root, refetch=args.refetch)
    print(f"{len(jobs)} jobs: saved {saved}, failed {failed}, stopped early: {stopped}")
    return 1 if stopped else 0


if __name__ == "__main__":
    sys.exit(main())
