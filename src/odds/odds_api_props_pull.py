"""Pull historical NBA player prop odds from The Odds API, one game at a time.

The spec of BaseballModel's pitcher prop pull. Props come only from the historical event-odds
endpoint, which covers one event per request. For every game with a closing moneyline
(``gold.odds_api_close_by_game``, 2023-24 on), the pull takes the snapshot at seven points
before the game's cutoff (its scheduled tip-off): 0 (the close: the last snapshot strictly
before the cutoff), 30, 60, 90, 120, 150 and 180 minutes. The event is the one the game's
closing moneyline came from (``silver.odds_api_close_h2h``).

Requests run closes first, for every game, and then each earlier offset in turn, so a pull
that stops at the credit reserve leaves complete layers rather than a few complete games.

Markets: ``--markets`` (required) names the player markets, from :data:`STANDARD_MARKETS`, or
``standard`` for all of them; alternate lines are left out, as in the MLB pull. A record keeps
the markets it asked for, so a later run with other markets adds to the same file without
refetching. Books: the seven of the moneyline pull.

Credits: a historical event-odds request costs 10 per region per market. The seven books are
one region, so a request costs at most 10 per market. Each record keeps the
``x-requests-last`` header, the credits it was actually billed, which is lower when markets
come back empty.

``--probe N`` asks for the close of N games spread evenly over the seasons, into a separate
file, to see which markets the books carried before paying for the full pull.

Set the key in your terminal, never in a file:

    export ODDS_API_KEY=...
    python -m src.odds.odds_api_props_pull --markets standard --probe 12
    python -m src.odds.odds_api_props_pull --markets player_points,player_rebounds --dry-run
    python -m src.odds.odds_api_props_pull --markets player_points,player_rebounds

Output is JSON Lines in ``data/raw/odds_api/nba_player_props_2023_2025.jsonl`` (gitignored), one
line per (event, offset, markets). A rerun skips requests already in the file. An event the API
does not have at a requested time (HTTP 404) is written as a record with status 404 and no
snapshot, and is not requested again.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import re
import sys
from collections.abc import Iterator, Sequence
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from dataclasses import dataclass
from pathlib import Path
from typing import Final, TextIO

import duckdb
import requests
from pydantic import BaseModel, ConfigDict

from src.core.config import get_logger, get_settings
from src.core.http_client import StatusGetter, StatusResponse, with_retries
from src.odds.odds_api_pull import (
    API_ROOT,
    CREDITS_PER_MARKET_REGION,
    DEFAULT_BOOKS,
    IN_FLIGHT_PER_WORKER,
    LOCAL_TIME,
    MAX_ATTEMPTS,
    REGION,
    REQUEST_TIMEOUT_SECONDS,
    RETRY_POLICY,
    SPORT,
    OddsApiError,
    books_regions,
    drop_partial_last_line,
    iso_utc,
    parse_date,
    redact,
)
from src.warehouse.warehouse import connect

logger = get_logger(__name__, timestamped=True)

STANDARD_MARKETS: Final[tuple[str, ...]] = (
    "player_points",
    "player_rebounds",
    "player_assists",
    "player_threes",
    "player_blocks",
    "player_steals",
    "player_blocks_steals",
    "player_turnovers",
    "player_points_rebounds_assists",
    "player_points_rebounds",
    "player_points_assists",
    "player_rebounds_assists",
    "player_field_goals",
    "player_frees_made",
    "player_frees_attempts",
    "player_points_q1",
    "player_rebounds_q1",
    "player_assists_q1",
    "player_first_basket",
    "player_first_team_basket",
    "player_double_double",
    "player_triple_double",
    "player_method_of_first_basket",
)
"""The Odds API's standard NBA player markets. ``player_fantasy_points`` is left out: it is
offered only by daily-fantasy sites, none of which is among the seven books."""

PROPS_HISTORY_START: Final[dt.date] = dt.date(2023, 5, 3)
"""The first day The Odds API has historical player-prop odds. Games before it are skipped."""
OFFSETS_MINUTES: Final[tuple[int, ...]] = (0, 30, 60, 90, 120, 150, 180)
"""Minutes before the cutoff of each snapshot, in request order (the close first)."""

CLOSE_NUDGE: Final[dt.timedelta] = dt.timedelta(seconds=1)
"""The close is requested this long before the cutoff, so a snapshot taken exactly at tip-off
is not used (a historical request returns the snapshot at or before the time asked)."""

NOT_FOUND: Final[int] = 404
OUTPUT_NAME: Final[str] = "nba_player_props_2023_2025.jsonl"
PROBE_NAME: Final[str] = "nba_player_props_probe.jsonl"
RECORD_START: Final[re.Pattern[str]] = re.compile(r'^\{"key": "([^"]+)"')
"""Start of one output line; used to read the completed requests cheaply."""

CLOSE_GAMES_SQL: Final[str] = """
    SELECT g.game_id, any_value(h.event_id) AS event_id, g.cutoff_ts
    FROM gold.odds_api_close_by_game g
    JOIN silver.odds_api_close_h2h h ON h.game_id = g.game_id AND h.usable
    GROUP BY g.game_id, g.cutoff_ts
    HAVING count(DISTINCT h.event_id) = 1
    ORDER BY g.cutoff_ts, g.game_id
"""
"""Each game with a close, the one event its usable book closes came from, and its cutoff."""


class PropRequest(BaseModel):
    """One planned request: a game's event at one offset before the cutoff, for some markets."""

    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")

    game_id: str
    event_id: str
    cutoff: dt.datetime
    offset_minutes: int
    markets: tuple[str, ...]

    @property
    def key(self) -> str:
        """The identity written at the start of each record, ``event|offset|markets``."""
        return f"{self.event_id}|{self.offset_minutes}|{','.join(self.markets)}"

    @property
    def instant(self) -> dt.datetime:
        """The ``date`` the request asks for."""
        if self.offset_minutes == 0:
            return self.cutoff - CLOSE_NUDGE
        return self.cutoff - dt.timedelta(minutes=self.offset_minutes)


@dataclass(frozen=True)
class PropResponse:
    """What one request returned: the HTTP status, body (None for a 404) and credit headers."""

    status: int
    body: dict[str, object] | None
    remaining: str | None
    last_cost: str | None


class _TransientRequestError(Exception):
    """A failure worth another try: a network error, a 429 (rate limit) or a 5xx."""


Game = tuple[str, str, dt.datetime]
"""``(game_id, event_id, cutoff)``."""


def close_games(connection: duckdb.DuckDBPyConnection) -> list[Game]:
    """Every game with a closing moneyline, its closing event and its cutoff, in cutoff order."""
    rows = connection.execute(CLOSE_GAMES_SQL).fetchall()
    return [(str(game), str(event), cutoff.astimezone(dt.UTC)) for game, event, cutoff in rows]


def request_plan(
    games: Sequence[Game], markets: Sequence[str], offsets: Sequence[int] = OFFSETS_MINUTES
) -> list[PropRequest]:
    """Every request, grouped by offset in ``offsets`` order and by cutoff within an offset."""
    return [
        PropRequest(
            game_id=game_id,
            event_id=event_id,
            cutoff=cutoff,
            offset_minutes=offset,
            markets=tuple(markets),
        )
        for offset in offsets
        for game_id, event_id, cutoff in games
    ]


def probe_games(games: Sequence[Game], count: int) -> list[Game]:
    """``count`` games spread evenly from the first to the last (all of them if fewer)."""
    if count >= len(games):
        return list(games)
    if count == 1:
        return [games[0]]
    step = (len(games) - 1) / (count - 1)
    return [games[round(index * step)] for index in range(count)]


def credits_per_request(books: Sequence[str], markets: Sequence[str]) -> int:
    """The most one event-odds request can cost: 10 x markets x region equivalents."""
    return CREDITS_PER_MARKET_REGION * len(markets) * books_regions(books)


def parse_markets(text: str) -> tuple[str, ...]:
    """Market keys from a comma-separated list (or ``standard``), in the standard order."""
    if text.strip() == "standard":
        return STANDARD_MARKETS
    chosen = {part.strip() for part in text.split(",") if part.strip()}
    unknown = chosen - set(STANDARD_MARKETS)
    if unknown:
        raise argparse.ArgumentTypeError(
            f"unknown market(s): {', '.join(sorted(unknown))}; choose from "
            f"{', '.join(STANDARD_MARKETS)} or 'standard'"
        )
    if not chosen:
        raise argparse.ArgumentTypeError("name at least one market")
    return tuple(market for market in STANDARD_MARKETS if market in chosen)


def parse_offsets(text: str) -> tuple[int, ...]:
    """Offsets in minutes from a comma-separated list, kept in the order given, without repeats."""
    try:
        values = [int(part) for part in text.split(",") if part.strip()]
    except ValueError:
        raise argparse.ArgumentTypeError(f"offsets must be whole minutes: {text}") from None
    if not values or any(value < 0 for value in values):
        raise argparse.ArgumentTypeError("name at least one offset, none negative")
    return tuple(dict.fromkeys(values))


def completed_keys(path: Path) -> set[str]:
    """Request keys already written. A line counts only if it is a complete record."""
    if not path.exists():
        return set()
    done: set[str] = set()
    with path.open() as handle:
        for line in handle:
            match = RECORD_START.match(line)
            if match and line.rstrip().endswith("}"):
                done.add(match.group(1))
    return done


def _prop_response(response: StatusResponse, where: str, api_key: str) -> PropResponse:
    """The result of a 200 holding an event snapshot, or of a 404."""
    remaining = response.headers.get("x-requests-remaining")
    last_cost = response.headers.get("x-requests-last")
    if response.status_code == NOT_FOUND:
        return PropResponse(NOT_FOUND, None, remaining, last_cost)
    try:
        body = response.json()
    except ValueError as error:
        detail = redact(str(error), api_key)
        raise OddsApiError(f"unreadable 200 body for {where}: {detail}") from None
    if not isinstance(body, dict) or not isinstance(body.get("data"), dict):
        detail = redact(response.text[:200], api_key)
        raise OddsApiError(f"200 without an event snapshot for {where}: {detail}")
    return PropResponse(200, body, remaining, last_cost)


def fetch_event_odds(
    get: StatusGetter, api_key: str, request: PropRequest, books: Sequence[str]
) -> PropResponse:
    """One historical event-odds request.

    A 404 (the event is not in the snapshot asked for) is returned as a result. 429, 5xx and
    network errors are retried with a growing pause. Any other error raises at once, and so
    does a 200 whose body is not an event snapshot, so no error text is stored as data.
    """
    params: dict[str, str] = {
        "apiKey": api_key,
        "regions": REGION,
        "bookmakers": ",".join(books),
        "markets": ",".join(request.markets),
        "oddsFormat": "american",
        "date": iso_utc(request.instant),
    }
    url = f"{API_ROOT}/historical/sports/{SPORT}/events/{request.event_id}/odds"
    where = f"{request.event_id} at {iso_utc(request.instant)}"

    def request_once(_attempt: int) -> PropResponse:
        try:
            response = get(url, params=params, timeout=REQUEST_TIMEOUT_SECONDS)
        except requests.RequestException as error:
            # the error text can carry the request URL, and the URL carries the key
            raise _TransientRequestError(
                redact(f"{type(error).__name__}: {error}", api_key)
            ) from None
        if response.status_code in (200, NOT_FOUND):
            return _prop_response(response, where, api_key)
        if response.status_code != 429 and response.status_code < 500:
            detail = redact(response.text[:200], api_key)
            raise OddsApiError(f"HTTP {response.status_code} for {where}: {detail}")
        raise _TransientRequestError(f"HTTP {response.status_code}")

    def log_retry(_attempt: int, failure: Exception, wait_seconds: float) -> None:
        logger.warning("%s for %s; retrying in %ds", failure, where, wait_seconds)

    try:
        return with_retries(
            request_once, RETRY_POLICY, (_TransientRequestError,), on_retry=log_retry
        )
    except _TransientRequestError as failure:
        raise OddsApiError(
            f"no success after {MAX_ATTEMPTS} attempts for {where}: {failure}"
        ) from None


@dataclass
class _Progress:
    """Running totals for one pull: records written, 404s, credits billed and credits left."""

    fetched: int = 0
    not_found: int = 0
    billed: int = 0
    remaining: int | None = None

    def below(self, reserve: int) -> bool:
        """True once the credits left are under the reserve, so no new request should start."""
        return self.remaining is not None and self.remaining < reserve

    def add(self, sink: TextIO, request: PropRequest, result: PropResponse) -> None:
        """Write one finished request as a JSON Lines record and update the totals."""
        record = {
            "key": request.key,
            "game_id": request.game_id,
            "event_id": request.event_id,
            "offset_minutes": request.offset_minutes,
            "markets": list(request.markets),
            "cutoff": iso_utc(request.cutoff),
            "requested": iso_utc(request.instant),
            "status": result.status,
            "remaining": result.remaining,
            "last_cost": result.last_cost,
            "snapshot": result.body,
        }
        sink.write(json.dumps(record) + "\n")
        self.fetched += 1
        self.not_found += result.status == NOT_FOUND
        if result.last_cost is not None:
            self.billed += int(result.last_cost)
        if result.remaining is not None:
            seen = int(result.remaining)
            self.remaining = seen if self.remaining is None else min(self.remaining, seen)
        if self.fetched % 500 == 0:
            logger.info(
                "%d fetched (%d not found), %d credits billed, %s remaining",
                self.fetched,
                self.not_found,
                self.billed,
                self.remaining,
            )


@dataclass(frozen=True)
class PullSettings:
    """What every request of one pull shares."""

    get: StatusGetter
    api_key: str
    books: Sequence[str]
    workers: int
    reserve: int


def _drain(pending: Sequence[PropRequest], out: Path, settings: PullSettings) -> _Progress:
    """Run the pending requests with a bounded window, writing each one as it lands.

    New requests stop once the credits fall below the reserve. An error from a request
    propagates, and requests still queued at that point are cancelled so they are not billed.
    """
    window = max(1, settings.workers) * IN_FLIGHT_PER_WORKER
    queue: Iterator[PropRequest] = iter(pending)
    in_flight: dict[Future[PropResponse], PropRequest] = {}
    progress = _Progress()

    def fetch(request: PropRequest) -> PropResponse:
        return fetch_event_odds(settings.get, settings.api_key, request, settings.books)

    with out.open("a") as sink, ThreadPoolExecutor(max_workers=settings.workers) as pool:
        try:
            while True:
                while not progress.below(settings.reserve) and len(in_flight) < window:
                    request = next(queue, None)
                    if request is None:
                        break
                    in_flight[pool.submit(fetch, request)] = request
                if not in_flight:
                    break
                finished, _ = wait(in_flight, return_when=FIRST_COMPLETED)
                for future in [f for f in in_flight if f in finished]:
                    progress.add(sink, in_flight.pop(future), future.result())
                sink.flush()
        finally:
            for future in in_flight:
                future.cancel()
    return progress


def run_pull(
    *, plan: Sequence[PropRequest], out: Path, settings: PullSettings, max_requests: int
) -> int:
    """Fetch every pending request and append it to ``out``. Returns a process exit code."""
    done = completed_keys(out)
    pending = [request for request in plan if request.key not in done]
    already = len(plan) - len(pending)
    if max_requests:
        pending = pending[:max_requests]
    logger.info(
        "%d requests in the plan | %d already done | %d to fetch", len(plan), already, len(pending)
    )
    logger.info("books: %s", ", ".join(settings.books))
    if plan:
        logger.info("markets: %s", ", ".join(plan[0].markets))
        cost = len(pending) * credits_per_request(settings.books, plan[0].markets)
        logger.info("most it can cost: %s credits", f"{cost:,}")
    if not pending:
        return 0

    out.parent.mkdir(parents=True, exist_ok=True)
    cut = drop_partial_last_line(out)
    if cut:
        logger.warning("removed %d bytes of an unfinished record from %s", cut, out)
    progress = _drain(pending, out, settings)
    if progress.below(settings.reserve) and progress.fetched < len(pending):
        logger.error(
            "stopping: %d credits remain, below the reserve of %d. Rerun to resume.",
            progress.remaining,
            settings.reserve,
        )
        return 2
    logger.info(
        "done: %d fetched (%d not found), %d credits billed, %s remaining",
        progress.fetched,
        progress.not_found,
        progress.billed,
        progress.remaining,
    )
    return 0


def summarize_probe(path: Path) -> dict[str, dict[str, int]]:
    """Per market, how many probe games had it and at how many books in total."""
    summary: dict[str, dict[str, int]] = {}
    with path.open() as handle:
        for line in handle:
            record = json.loads(line)
            data = (record.get("snapshot") or {}).get("data") or {}
            seen: dict[str, int] = {}
            for book in data.get("bookmakers", []):
                for market in book.get("markets", []):
                    seen[market["key"]] = seen.get(market["key"], 0) + 1
            for market in record["markets"]:
                entry = summary.setdefault(market, {"games": 0, "book_listings": 0})
                entry["games"] += market in seen
                entry["book_listings"] += seen.get(market, 0)
    return summary


def parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    """Command-line options; ``argv=None`` reads ``sys.argv``."""
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n", 1)[0])
    parser.add_argument(
        "--markets",
        type=parse_markets,
        required=True,
        help="comma-separated player markets, or 'standard' for all standard markets",
    )
    parser.add_argument(
        "--offsets",
        type=parse_offsets,
        default=OFFSETS_MINUTES,
        help="comma-separated minutes before the cutoff, in request order (default: 0,30,...,180)",
    )
    parser.add_argument(
        "--since",
        type=parse_date,
        default=PROPS_HISTORY_START,
        help=f"skip games before this date (default: {PROPS_HISTORY_START}, when the history starts)",
    )
    parser.add_argument(
        "--probe",
        type=int,
        default=0,
        help="ask for the close of this many games, spread over the seasons, into the probe file",
    )
    parser.add_argument(
        "--out", type=Path, default=None, help=f"output file (default: {OUTPUT_NAME})"
    )
    parser.add_argument("--workers", type=int, default=4, help="parallel requests (default 4)")
    parser.add_argument(
        "--reserve", type=int, default=1000, help="stop when this many credits remain"
    )
    parser.add_argument(
        "--max-requests", type=int, default=0, help="cap the run, for a test (0 = no cap)"
    )
    parser.add_argument("--dry-run", action="store_true", help="print the plan; no odds calls")
    return parser.parse_args(argv)


def output_path(args: argparse.Namespace) -> Path:
    """The ``--out`` file, or the default props file (the probe file for ``--probe``)."""
    if args.out is not None:
        return Path(args.out)
    name = PROBE_NAME if args.probe else OUTPUT_NAME
    return get_settings().paths.data_dir / "raw" / "odds_api" / name


def games_since(games: Sequence[Game], since: dt.date) -> list[Game]:
    """The games whose New York tip-off date is ``since`` or later."""
    return [game for game in games if game[2].astimezone(LOCAL_TIME).date() >= since]


def build_plan(args: argparse.Namespace, games: Sequence[Game]) -> list[PropRequest]:
    """The requests for these options: the probe's closes, or every offset of every game."""
    if args.probe:
        return request_plan(probe_games(games, args.probe), args.markets, (0,))
    return request_plan(games, args.markets, args.offsets)


def _log_dry_run(plan: Sequence[PropRequest], games: int, out: Path) -> None:
    cost = credits_per_request(DEFAULT_BOOKS, plan[0].markets)
    done = completed_keys(out)
    pending = sum(1 for request in plan if request.key not in done)
    logger.info("dry run: %d games, %d requests", games, len(plan))
    logger.info("markets (%d): %s", len(plan[0].markets), ", ".join(plan[0].markets))
    logger.info("books: %s", ", ".join(DEFAULT_BOOKS))
    logger.info("most a request can cost: %d credits", cost)
    logger.info("full plan: at most %s credits", f"{len(plan) * cost:,}")
    logger.info("still to fetch: %d requests, at most %s credits", pending, f"{pending * cost:,}")
    logger.info("output: %s", out)


def _log_probe(out: Path) -> None:
    for market, entry in summarize_probe(out).items():
        logger.info(
            "  %-32s %3d games  %4d book listings", market, entry["games"], entry["book_listings"]
        )


def main(argv: Sequence[str] | None = None) -> int:
    """Pull the player prop snapshots still missing from the output file.

    ``--dry-run`` only prints the plan and its most possible cost; no odds request is made.
    """
    args = parse_args(argv)
    with connect(read_only=True) as connection:
        games = games_since(close_games(connection), args.since)
    plan = build_plan(args, games)
    out = output_path(args)
    if not plan:
        print("no games with a closing line in gold.odds_api_close_by_game", file=sys.stderr)
        return 1
    if args.dry_run:
        _log_dry_run(plan, len({request.game_id for request in plan}), out)
        return 0

    api_key = os.environ.get("ODDS_API_KEY", "")
    if not api_key:
        print("Set ODDS_API_KEY in this terminal first: export ODDS_API_KEY=...", file=sys.stderr)
        return 1
    settings = PullSettings(
        get=requests.get,
        api_key=api_key,
        books=DEFAULT_BOOKS,
        workers=args.workers,
        reserve=args.reserve,
    )
    try:
        code = run_pull(plan=plan, out=out, settings=settings, max_requests=args.max_requests)
    except OddsApiError as error:
        logger.error("%s", redact(str(error), api_key))
        return 1
    if args.probe and out.exists():
        logger.info("probe: games (of %d) and book listings per market", len(plan))
        _log_probe(out)
    return code


if __name__ == "__main__":
    sys.exit(main())
