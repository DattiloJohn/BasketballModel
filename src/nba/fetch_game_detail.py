"""Per-game detail from stats.nba.com, saved as raw JSON files before anything enters bronze.

Three endpoints per played game (200-ideas report, ideas 1, 2, 4, 6, 20, 21):

* ``pbp``: ``PlayByPlayV3``, every action with its clock, score and shot location (x, y).
* ``rotation``: ``GameRotation``, each player's stints on the floor (in and out, in tenths of a
  second); starters are the players in at 0.
* ``summary``: ``BoxScoreSummaryV3``, officials, attendance, broadcasters and period scores.

``tracking``, ``hustle`` and ``matchups`` (props only; 2013-14, 2016-17 and 2017-18 on) are a
second pass, fetched only when named.

A pull of every season is about 62,000 requests (about 21 hours at one per second), so it never
holds the warehouse: the game ids are read once, read-only, and each response is written to
``data/raw/game_detail/<season>/<game_id>.<endpoint>.json.gz``. A file that exists is never
fetched again, so a rerun resumes; :mod:`src.nba.load_game_detail` loads the files into bronze.
A response with no data is not saved, so the next run asks for that game again.
The pull stops after :data:`MAX_CONSECUTIVE_FAILURES` failed games in a row (a block or an
outage), or after ``--max-minutes`` (the daily update's limit), rather than retrying for ever.
"""

from __future__ import annotations

import argparse
import gzip
import json
import math
import sys
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Final, Literal, TypeAlias, get_args

import duckdb
import requests

from src.core.config import PROJECT_ROOT, get_logger, get_settings
from src.core.http_client import with_retries
from src.nba.stats_api import RETRY_POLICY

logger = get_logger(__name__)

Endpoint: TypeAlias = Literal["pbp", "rotation", "summary", "tracking", "hustle", "matchups"]
ENDPOINTS: Final[tuple[Endpoint, ...]] = get_args(Endpoint)
FIRST_PASS: Final[tuple[Endpoint, ...]] = ("pbp", "rotation", "summary")
FIRST_SEASON: Final[dict[Endpoint, int]] = {
    "pbp": 2010, "rotation": 2010, "summary": 2010, "tracking": 2013, "hustle": 2016,
    "matchups": 2017,
}  # fmt: skip
"""The first season each endpoint has data for."""

RAW_ROOT: Final[Path] = PROJECT_ROOT / "data" / "raw" / "game_detail"
REQUEST_TIMEOUT_SECONDS: Final[int] = 30
PAUSE_SECONDS: Final[float] = 0.8
"""Wait after each request: with the response time, about one request a second."""
MAX_CONSECUTIVE_FAILURES: Final[int] = 10

Fetcher: TypeAlias = Callable[[Endpoint, str], object]
"""Returns the decoded JSON for (endpoint, game id); tests pass a fake."""


@dataclass(frozen=True)
class Target:
    """One response to fetch."""

    season: int
    game_id: str
    endpoint: Endpoint


def fetch_payload_from_api(endpoint: Endpoint, game_id: str) -> object:
    """Call one per-game endpoint through ``nba_api`` and return the decoded JSON.

    The response is saved as sent, without ``nba_api``'s parser: the parser fails on some games
    (``BoxScoreSummaryV3`` with no arena), and the project's own parsers read the raw JSON.
    """
    from nba_api.stats import endpoints as nba  # imported here: slow, network-only
    from nba_api.stats.library.http import NBAStatsHTTP

    classes = {
        "pbp": nba.playbyplayv3.PlayByPlayV3,
        "rotation": nba.gamerotation.GameRotation,
        "summary": nba.boxscoresummaryv3.BoxScoreSummaryV3,
        "tracking": nba.boxscoreplayertrackv3.BoxScorePlayerTrackV3,
        "hustle": nba.boxscorehustlev2.BoxScoreHustleV2,
        "matchups": nba.boxscorematchupsv3.BoxScoreMatchupsV3,
    }
    request = classes[endpoint](game_id=game_id, get_request=False)
    response = NBAStatsHTTP().send_api_request(
        endpoint=request.endpoint, parameters=request.parameters, timeout=REQUEST_TIMEOUT_SECONDS
    )
    payload: object = response.get_dict()
    return payload


def raw_path(root: Path, season: int, game_id: str, endpoint: Endpoint) -> Path:
    """Where one response is saved."""
    return root / str(season) / f"{game_id}.{endpoint}.json.gz"


def write_payload(path: Path, payload: object) -> None:
    """Write gzipped JSON atomically (a half-written file is never left under the final name)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(".part")
    with gzip.open(partial, "wt", encoding="utf-8") as handle:
        json.dump(payload, handle, separators=(",", ":"))
    partial.replace(path)


def read_payload(path: Path) -> object:
    """The decoded JSON of a saved response."""
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        payload: object = json.load(handle)
    return payload


def targets_for(
    games: Sequence[tuple[int, str]], endpoints: Sequence[Endpoint], root: Path
) -> list[Target]:
    """Every (game, endpoint) not saved yet, in game order, for seasons the endpoint covers."""
    return [
        Target(season, game_id, endpoint)
        for season, game_id in sorted(games)
        for endpoint in endpoints
        if season >= FIRST_SEASON[endpoint]
        and not raw_path(root, season, game_id, endpoint).exists()
    ]


def spread_sample(games: Sequence[tuple[int, str]], per_season: int) -> list[tuple[int, str]]:
    """``per_season`` games evenly spaced through each season (for checking before a full pull)."""
    by_season: dict[int, list[str]] = {}
    for season, game_id in sorted(games):
        by_season.setdefault(season, []).append(game_id)
    sample = []
    for season, ids in by_season.items():
        step = max(len(ids) // per_season, 1)
        sample += [(season, game_id) for game_id in ids[::step][:per_season]]
    return sample


def _request(fetcher: Fetcher, target: Target) -> Callable[[int], object]:
    def attempt(_attempt: int) -> object:
        return fetcher(target.endpoint, target.game_id)

    return attempt


@dataclass
class PullResult:
    """What a pull did."""

    saved: int = 0
    empty: int = 0
    failed: int = 0
    stopped_early: bool = False


def fetch_all(
    targets: Sequence[Target],
    root: Path,
    fetcher: Fetcher = fetch_payload_from_api,
    pause: float = PAUSE_SECONDS,
    sleep: Callable[[float], None] = time.sleep,
    max_consecutive_failures: int = MAX_CONSECUTIVE_FAILURES,
    max_minutes: float = math.inf,
    clock: Callable[[], float] = time.monotonic,
) -> PullResult:
    """Fetch and save each target in turn, pausing between requests.

    A target that fails every retry, or whose response holds no data, is not saved (a rerun tries
    it again); after ``max_consecutive_failures`` in a row or ``max_minutes`` the pull stops.
    """
    result, in_a_row = PullResult(), 0
    deadline = clock() + 60.0 * max_minutes
    for number, target in enumerate(targets, start=1):
        if clock() >= deadline:
            logger.error("%s minutes are up; stopping (rerun to resume)", max_minutes)
            result.stopped_early = True
            return result
        try:
            payload = with_retries(
                _request(fetcher, target),
                RETRY_POLICY, (requests.RequestException, ValueError, KeyError), sleep=sleep,
            )  # fmt: skip
        except (requests.RequestException, ValueError, KeyError) as error:
            result.failed += 1
            in_a_row += 1
            logger.warning("%s %s failed: %s", target.game_id, target.endpoint, error)
            if in_a_row >= max_consecutive_failures:
                logger.error("%s failures in a row; stopping (rerun to resume)", in_a_row)
                result.stopped_early = True
                return result
        else:
            in_a_row = 0
            if is_empty(target.endpoint, payload):
                result.empty += 1
                logger.warning("%s %s has no data yet", target.game_id, target.endpoint)
            else:
                path = raw_path(root, target.season, target.game_id, target.endpoint)
                write_payload(path, payload)
                result.saved += 1
        if number % 500 == 0:
            logger.info("%s of %s (%s failed)", number, len(targets), result.failed)
        sleep(pause)
    return result


def played_games(warehouse: Path, seasons: Sequence[int]) -> list[tuple[int, str]]:
    """(season, game_id) of every played game in ``seasons``, read once and read-only."""
    connection = duckdb.connect(str(warehouse), read_only=True)
    try:
        rows = connection.execute(
            "SELECT season, game_id FROM silver.games "
            "WHERE home_score IS NOT NULL AND season IN (SELECT unnest(?)) ORDER BY game_id",
            [list(seasons)],
        ).fetchall()
    finally:
        connection.close()
    return [(int(season), str(game_id)) for season, game_id in rows]


def is_empty(endpoint: Endpoint, payload: object) -> bool:
    """Whether a saved response holds no data (a game the API had nothing for, yet)."""
    if not isinstance(payload, dict):
        return True
    if endpoint == "pbp":
        return not payload.get("game", {}).get("actions")
    if endpoint == "rotation":
        return not any(r.get("rowSet") for r in payload.get("resultSets", []))
    if endpoint == "summary":  # the API can send a shell with every field null (0022500259)
        return not (payload.get("boxScoreSummary") or {}).get("gameId")
    if endpoint == "tracking":
        box = payload.get("boxScorePlayerTrack") or {}
        return not all((box.get(side) or {}).get("players") for side in ("homeTeam", "awayTeam"))
    return False


def empty_files(root: Path) -> list[Path]:
    """Saved first-pass responses with no data: delete them and rerun the pull to refetch."""
    found = []
    for path in sorted(root.glob("*/*.json.gz")):
        endpoint = path.name.split(".")[1]
        if endpoint in FIRST_PASS and is_empty(endpoint, read_payload(path)):
            found.append(path)
    return found


def main(argv: list[str] | None = None) -> int:
    """Pull the per-game detail for the given seasons (resumes; never writes the warehouse)."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--seasons", type=int, nargs="+", default=list(range(2010, 2027)))
    parser.add_argument("--endpoints", nargs="+", choices=ENDPOINTS, default=list(FIRST_PASS))
    parser.add_argument("--sample", type=int, default=0, help="only N games per season")
    parser.add_argument("--root", type=Path, default=RAW_ROOT)
    parser.add_argument("--warehouse", type=Path, default=get_settings().paths.warehouse_path)
    parser.add_argument("--pause", type=float, default=PAUSE_SECONDS)
    parser.add_argument("--max-minutes", type=float, default=math.inf, help="then stop")
    parser.add_argument("--list-empty", action="store_true", help="list saved empty responses")
    args = parser.parse_args(argv)
    if args.list_empty:
        empty = empty_files(args.root)
        print("\n".join(str(path) for path in empty) or "no empty responses")
        return 1 if empty else 0
    games = played_games(args.warehouse, args.seasons)
    if args.sample:
        games = spread_sample(games, args.sample)
    targets = targets_for(games, args.endpoints, args.root)
    print(f"{len(games)} games, {len(targets)} responses to fetch")
    result = fetch_all(targets, args.root, pause=args.pause, max_minutes=args.max_minutes)
    print(f"saved {result.saved}, no data yet {result.empty}, failed {result.failed}, "
          f"stopped early: {result.stopped_early}")  # fmt: skip
    return 1 if result.stopped_early else 0


if __name__ == "__main__":
    sys.exit(main())
