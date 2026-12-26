"""Pull historical NBA moneyline odds from The Odds API, hourly around the clock.

For every game day in ``silver.games`` of the chosen seasons (regular season, play-in and
playoffs: the counted games), requests the snapshot at each hour of the New York day: 24 a day
(23 on the spring-forward day, 25 on fall-back). A historical request returns the snapshot at or
before the hour, so the grid samples the market once an hour. Days with only uncounted games
(the NBA Cup final, the All-Star game) are not in ``silver.games`` and are not requested.

Books: DraftKings, FanDuel, BetMGM, Caesars (``williamhill_us``), BetRivers, Fanatics and Hard
Rock, the seven of BaseballModel's pulls. Hard Rock is in the ``us2`` region; a bookmaker list
may mix regions.

Credits: a historical request costs 10 per region per market, and every 10 bookmakers count as
one region, so each hourly moneyline snapshot of the seven books costs 10 credits.

Set the key in your terminal, never in a file:

    export ODDS_API_KEY=...
    python -m src.odds.odds_api_pull --dry-run
    python -m src.odds.odds_api_pull --max-requests 2
    python -m src.odds.odds_api_pull

Output is JSON Lines in ``data/raw/odds_api/nba_h2h_moneyline_2023_2025.jsonl`` (gitignored), one
line per instant: ``{"requested": ..., "remaining": ..., "snapshot": ...}``. A rerun skips
instants already in the file, so an interrupted pull resumes where it stopped.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import os
import re
import sys
from collections.abc import Iterable, Iterator, Sequence
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from dataclasses import dataclass
from pathlib import Path
from typing import Final, TextIO
from zoneinfo import ZoneInfo

import duckdb
import requests

from src.core.config import get_logger, get_settings
from src.core.http_client import RetryPolicy, StatusGetter, StatusResponse, with_retries
from src.warehouse.warehouse import connect

logger = get_logger(__name__, timestamped=True)

API_ROOT: Final[str] = "https://api.the-odds-api.com/v4"
SPORT: Final[str] = "basketball_nba"
MARKETS: Final[tuple[str, ...]] = ("h2h",)
REGION: Final[str] = "us"
DEFAULT_BOOKS: Final[tuple[str, ...]] = (
    "draftkings",
    "fanduel",
    "betmgm",
    "williamhill_us",
    "betrivers",
    "fanatics",
    "hardrockbet",
)
DEFAULT_SEASONS: Final[tuple[int, ...]] = (2023, 2024, 2025)
"""Seasons by start year: 2023 is 2023-24."""
HISTORY_START: Final[dt.date] = dt.date(2020, 6, 6)
"""The first day The Odds API has historical featured-market (moneyline) odds. Game days before
it are skipped, so the 2019-20 season is pulled from the bubble (2020-07-30) on."""
LOCAL_TIME: Final[ZoneInfo] = ZoneInfo("America/New_York")
SLOT: Final[dt.timedelta] = dt.timedelta(hours=1)
CREDITS_PER_MARKET_REGION: Final[int] = 10
BOOKS_PER_REGION: Final[int] = 10
MAX_ATTEMPTS: Final[int] = 5
RETRY_POLICY: Final[RetryPolicy] = RetryPolicy(
    attempts=MAX_ATTEMPTS, first_wait_seconds=1.0, growth="exponential", max_wait_seconds=60.0
)
"""Five tries for a snapshot, waiting 1, 2, 4 and 8 seconds."""
REQUEST_TIMEOUT_SECONDS: Final[int] = 60
IN_FLIGHT_PER_WORKER: Final[int] = 2
"""Requests queued per worker; a small window keeps a failed pull from billing many more."""
BLOCK_BYTES: Final[int] = 1 << 16
OUTPUT_NAME: Final[str] = "nba_h2h_moneyline_2023_2025.jsonl"
RECORD_START: Final[re.Pattern[str]] = re.compile(r'^\{"requested": "([^"]+)"')
"""Start of one output line; used to read the completed instants cheaply."""

GAME_DATES_SQL: Final[str] = """
    SELECT DISTINCT game_date FROM silver.games
    WHERE season IN (SELECT unnest(?::INTEGER[]))
    ORDER BY game_date
"""

Snapshot = tuple[dict[str, object], str | None]
"""The response body and the remaining-credits header of one historical request."""


class OddsApiError(RuntimeError):
    """A request the pull cannot recover from. Messages never contain the API key."""


class _TransientRequestError(Exception):
    """A failure worth another try: a network error, a 429 (rate limit) or a 5xx."""


def iso_utc(instant: dt.datetime) -> str:
    """ISO 8601 UTC text, as the ``date`` parameter expects."""
    return instant.astimezone(dt.UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def redact(text: str, api_key: str) -> str:
    """Remove the key from any text that might be logged or raised."""
    return text.replace(api_key, "***") if api_key else text


def game_dates(
    connection: duckdb.DuckDBPyConnection,
    seasons: Sequence[int],
    since: dt.date = HISTORY_START,
) -> list[dt.date]:
    """Every date from ``since`` with a counted game in ``seasons``, from ``silver.games``."""
    rows = connection.execute(GAME_DATES_SQL, [list(seasons)]).fetchall()
    return [row[0] for row in rows if row[0] >= since]


def day_instants(day: dt.date) -> list[dt.datetime]:
    """Every hour from New York midnight to the next New York midnight (23, 24 or 25)."""
    start = dt.datetime.combine(day, dt.time(0), tzinfo=LOCAL_TIME).astimezone(dt.UTC)
    end = dt.datetime.combine(day + dt.timedelta(days=1), dt.time(0), tzinfo=LOCAL_TIME)
    end = end.astimezone(dt.UTC)
    instants: list[dt.datetime] = []
    current = start
    while current < end:
        instants.append(current)
        current += SLOT
    return instants


def request_plan(dates: Iterable[dt.date]) -> list[dt.datetime]:
    """Sorted, de-duplicated hourly instants for every date."""
    return sorted({instant for day in dates for instant in day_instants(day)})


def books_regions(books: Sequence[str]) -> int:
    """Region equivalents the bookmaker list is billed as: one per 10 books, at least one."""
    return max(1, math.ceil(len(books) / BOOKS_PER_REGION))


def credits_per_request(books: Sequence[str]) -> int:
    """Credits one historical moneyline request costs: 10 x markets x region equivalents."""
    return CREDITS_PER_MARKET_REGION * len(MARKETS) * books_regions(books)


def completed_instants(path: Path) -> set[str]:
    """Requested instants already written. A line counts only if it is a complete record."""
    if not path.exists():
        return set()
    done: set[str] = set()
    with path.open() as handle:
        for line in handle:
            match = RECORD_START.match(line)
            if match and line.rstrip().endswith("}"):
                done.add(match.group(1))
    return done


def _is_json(text: bytes) -> bool:
    """Whether the bytes are one whole JSON value."""
    try:
        json.loads(text)
    except ValueError:
        return False
    return True


def drop_partial_last_line(path: Path) -> int:
    """Cut the unfinished last line a killed run can leave behind. Returns the bytes removed.

    A whole record that only lacks its newline is kept and given one.
    """
    if not path.exists():
        return 0
    with path.open("rb+") as handle:
        size = handle.seek(0, os.SEEK_END)
        if size == 0:
            return 0
        handle.seek(size - 1)
        if handle.read(1) == b"\n":
            return 0
        cut = 0
        end = size
        while end > 0:
            start = max(0, end - BLOCK_BYTES)
            handle.seek(start)
            index = handle.read(end - start).rfind(b"\n")
            if index != -1:
                cut = start + index + 1
                break
            end = start
        handle.seek(cut)
        if _is_json(handle.read()):
            handle.write(b"\n")
            return 0
        handle.truncate(cut)
    return size - cut


def _snapshot(response: StatusResponse, instant: dt.datetime, api_key: str) -> Snapshot:
    """The body and remaining-credits header of a 200 response that holds a snapshot."""
    try:
        body = response.json()
    except ValueError as error:
        detail = redact(str(error), api_key)
        raise OddsApiError(f"unreadable 200 body at {iso_utc(instant)}: {detail}") from None
    if not isinstance(body, dict) or not isinstance(body.get("data"), list):
        detail = redact(response.text[:200], api_key)
        raise OddsApiError(f"200 without a snapshot at {iso_utc(instant)}: {detail}")
    return body, response.headers.get("x-requests-remaining")


def fetch_snapshot(
    get: StatusGetter, api_key: str, instant: dt.datetime, books: Sequence[str]
) -> Snapshot:
    """One historical moneyline request. Returns the body and the remaining-credits header.

    Retries 429, 5xx and network errors with a growing pause. Any other error raises at once,
    and so does a 200 whose body is not a snapshot, so no error text is stored as data.
    """
    params: dict[str, str] = {
        "apiKey": api_key,
        "regions": REGION,
        "bookmakers": ",".join(books),
        "markets": ",".join(MARKETS),
        "oddsFormat": "american",
        "date": iso_utc(instant),
    }
    url = f"{API_ROOT}/historical/sports/{SPORT}/odds"

    def request_snapshot(_attempt: int) -> Snapshot:
        try:
            response = get(url, params=params, timeout=REQUEST_TIMEOUT_SECONDS)
        except requests.RequestException as error:
            # the error text can carry the request URL, and the URL carries the key
            raise _TransientRequestError(
                redact(f"{type(error).__name__}: {error}", api_key)
            ) from None
        if response.status_code == 200:
            return _snapshot(response, instant, api_key)
        if response.status_code != 429 and response.status_code < 500:
            detail = redact(response.text[:200], api_key)
            raise OddsApiError(f"HTTP {response.status_code} at {iso_utc(instant)}: {detail}")
        raise _TransientRequestError(f"HTTP {response.status_code}")

    def log_retry(_attempt: int, failure: Exception, wait_seconds: float) -> None:
        logger.warning("%s at %s; retrying in %ds", failure, iso_utc(instant), wait_seconds)

    try:
        return with_retries(
            request_snapshot, RETRY_POLICY, (_TransientRequestError,), on_retry=log_retry
        )
    except _TransientRequestError as failure:
        raise OddsApiError(
            f"no success after {MAX_ATTEMPTS} attempts at {iso_utc(instant)}: {failure}"
        ) from None


@dataclass
class _Progress:
    """Running totals for one pull: records written and the lowest credit count seen."""

    fetched: int = 0
    remaining: int | None = None

    def below(self, reserve: int) -> bool:
        """True once the credits left are under the reserve, so no new request should start."""
        return self.remaining is not None and self.remaining < reserve

    def add(self, sink: TextIO, instant: dt.datetime, snapshot: Snapshot) -> None:
        """Write one finished request as a JSON Lines record and update the totals."""
        body, header = snapshot
        record = {"requested": iso_utc(instant), "remaining": header, "snapshot": body}
        sink.write(json.dumps(record) + "\n")
        self.fetched += 1
        if header is not None:
            seen = int(header)
            self.remaining = seen if self.remaining is None else min(self.remaining, seen)
        if self.fetched % 500 == 0:
            logger.info("%d fetched, %s credits remaining", self.fetched, self.remaining)


@dataclass(frozen=True)
class PullSettings:
    """What every request of one pull shares."""

    get: StatusGetter
    api_key: str
    books: Sequence[str]
    workers: int
    reserve: int


def _drain(pending: Sequence[dt.datetime], out: Path, settings: PullSettings) -> _Progress:
    """Run the pending requests with a bounded window, writing each one as it lands.

    New requests stop once the credits fall below the reserve. An error from a request
    propagates, and requests still queued at that point are cancelled so they are not billed.
    """
    window = max(1, settings.workers) * IN_FLIGHT_PER_WORKER
    queue: Iterator[dt.datetime] = iter(pending)
    in_flight: dict[Future[Snapshot], dt.datetime] = {}
    progress = _Progress()

    def fetch(instant: dt.datetime) -> Snapshot:
        return fetch_snapshot(settings.get, settings.api_key, instant, settings.books)

    with out.open("a") as sink, ThreadPoolExecutor(max_workers=settings.workers) as pool:
        try:
            while True:
                while not progress.below(settings.reserve) and len(in_flight) < window:
                    instant = next(queue, None)
                    if instant is None:
                        break
                    in_flight[pool.submit(fetch, instant)] = instant
                if not in_flight:
                    break
                finished, _ = wait(in_flight, return_when=FIRST_COMPLETED)
                # submission order, so the file is written in a stable order
                for future in [f for f in in_flight if f in finished]:
                    progress.add(sink, in_flight.pop(future), future.result())
                sink.flush()
        finally:
            for future in in_flight:
                future.cancel()
    return progress


def run_pull(
    *, dates: Sequence[dt.date], out: Path, settings: PullSettings, max_requests: int
) -> int:
    """Fetch every pending instant and append it to ``out``. Returns a process exit code."""
    cut = drop_partial_last_line(out)
    if cut:
        logger.warning("removed %d bytes of an unfinished record from %s", cut, out)
    plan = request_plan(dates)
    done = completed_instants(out)
    pending = [instant for instant in plan if iso_utc(instant) not in done]
    already = len(plan) - len(pending)
    if max_requests:
        pending = pending[:max_requests]
    logger.info(
        "%d game days | %d instants in the plan | %d already done | %d to fetch",
        len(dates),
        len(plan),
        already,
        len(pending),
    )
    logger.info("books: %s", ", ".join(settings.books))
    cost = len(pending) * credits_per_request(settings.books)
    logger.info("expected cost: %s credits", f"{cost:,}")
    if not pending:
        return 0

    out.parent.mkdir(parents=True, exist_ok=True)
    progress = _drain(pending, out, settings)
    if progress.below(settings.reserve) and progress.fetched < len(pending):
        logger.error(
            "stopping: %d credits remain, below the reserve of %d. Rerun to resume.",
            progress.remaining,
            settings.reserve,
        )
        return 2
    logger.info("done: %d fetched, %s credits remaining", progress.fetched, progress.remaining)
    return 0


def parse_seasons(text: str) -> tuple[int, ...]:
    """Season start years from a comma-separated list, sorted, without repeats."""
    try:
        seasons = sorted({int(part) for part in text.split(",") if part.strip()})
    except ValueError:
        raise argparse.ArgumentTypeError(f"seasons must be years: {text}") from None
    if not seasons:
        raise argparse.ArgumentTypeError("name at least one season")
    return tuple(seasons)


def parse_date(text: str) -> dt.date:
    """A ``YYYY-MM-DD`` date."""
    try:
        return dt.date.fromisoformat(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"not a YYYY-MM-DD date: {text}") from None


def parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    """Command-line options; ``argv=None`` reads ``sys.argv``."""
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n", 1)[0])
    parser.add_argument(
        "--seasons",
        type=parse_seasons,
        default=DEFAULT_SEASONS,
        help="season start years, comma-separated (default: 2023,2024,2025)",
    )
    parser.add_argument(
        "--since",
        type=parse_date,
        default=HISTORY_START,
        help=f"skip game days before this date (default: {HISTORY_START}, when the history starts)",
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
    """The ``--out`` file, or the default moneyline file under ``data/raw/odds_api/``."""
    if args.out is not None:
        return Path(args.out)
    return get_settings().paths.data_dir / "raw" / "odds_api" / OUTPUT_NAME


def _log_dry_run(dates: Sequence[dt.date], out: Path) -> None:
    plan = request_plan(dates)
    cost = credits_per_request(DEFAULT_BOOKS)
    done = completed_instants(out)
    pending = sum(1 for instant in plan if iso_utc(instant) not in done)
    logger.info("dry run: %d game days, %d hourly instants", len(dates), len(plan))
    logger.info("first and last game day: %s to %s", dates[0], dates[-1])
    logger.info(
        "books: %s (%d region equivalent)", ", ".join(DEFAULT_BOOKS), books_regions(DEFAULT_BOOKS)
    )
    logger.info("credits per request: %d", cost)
    logger.info("full pull: %s credits", f"{len(plan) * cost:,}")
    logger.info("still to fetch: %d instants, %s credits", pending, f"{pending * cost:,}")
    logger.info("output: %s", out)


def main(argv: Sequence[str] | None = None) -> int:
    """Pull the hourly moneyline snapshots still missing from the output file.

    ``--dry-run`` only prints the plan and its credit cost; no odds request is made.
    """
    args = parse_args(argv)
    out = output_path(args)
    with connect(read_only=True) as connection:
        dates = game_dates(connection, args.seasons, args.since)
    if not dates:
        print(f"no games in silver.games for seasons {list(args.seasons)}", file=sys.stderr)
        return 1
    if args.dry_run:
        _log_dry_run(dates, out)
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
        return run_pull(dates=dates, out=out, settings=settings, max_requests=args.max_requests)
    except OddsApiError as error:
        logger.error("%s", redact(str(error), api_key))
        return 1


if __name__ == "__main__":
    sys.exit(main())
