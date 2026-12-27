"""The NBA's official injury-report archive: PDFs, 2020-21 on (200-ideas ideas 3 and 51).

The league publishes its reports at ``ak-static.cms.nba.com/referee/injury/``. Until 21 December
2025 they came hourly, named ``Injury-Report_YYYY-MM-DD_HHPM.pdf``; this saves those of
:data:`HOURS` (10 AM to 9 PM Eastern), among which is the latest report an hour before any
tip-off. From 22 December 2025 they come every 15 minutes, named ``..._HH_MMPM.pdf``; on such a
day this saves every one in :data:`QUARTER_SLOTS` (10 AM to 11:45 PM), so the report 15 minutes
before each tip-off is there (idea 51, the late scratch). A report's time as of is read from its
own header, never from the file name (``_05PM`` is stamped 05:30 PM inside; see
:mod:`src.nba.injury_report_parse`).

A missing file is answered 403. Such misses are expected (off days, hours with no report): they
leave a ``.missing`` marker so a rerun does not ask again (never for today or later), and
never count as failures. A day is
probed at 5 PM, then 1 PM; with neither it is marked ``.noreport`` and skipped (a day found in
the newer name form is marked ``.new``). Only errors
(connection, 429, 5xx, after retries) count toward :data:`MAX_CONSECUTIVE_FAILURES`.

Files go to ``data/raw/injury_reports/<season>/<date>_<HH>.pdf`` on the hour and
``<date>_<HH>_<MM>.pdf`` at a quarter past, half past and a quarter to (24-hour time). This host
is a CDN, not stats.nba.com, so it may run beside :mod:`src.nba.fetch_game_detail`.

    python -m src.nba.fetch_injury_reports --seasons 2020 2021 2022 2023 2024 2025 2026
"""

from __future__ import annotations

import argparse
import math
import sys
import time
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Final, Protocol
from zoneinfo import ZoneInfo

import requests

from src.core.config import get_logger
from src.core.http_client import RetryPolicy, with_retries

logger = get_logger(__name__)

EASTERN: Final[ZoneInfo] = ZoneInfo("America/New_York")
BASE_URL: Final[str] = "https://ak-static.cms.nba.com/referee/injury/"
RAW_ROOT: Final[Path] = Path("data/raw/injury_reports")
HOURS: Final[tuple[int, ...]] = tuple(range(10, 22))
"""Eastern hours fetched on a day of hourly reports, 24-hour: 10 AM to 9 PM."""
QUARTER_SLOTS: Final[tuple[tuple[int, int], ...]] = tuple(
    (hour, minute) for hour in range(10, 24) for minute in (0, 15, 30, 45)
)
"""(hour, minute) fetched on a day of quarter-hour reports (the newer name form): 10 AM to 11:45 PM."""
PROBE_HOURS: Final[tuple[int, int]] = (17, 13)
FIRST_SEASON: Final[int] = 2020
PAUSE_SECONDS: Final[float] = 1.0
MAX_CONSECUTIVE_FAILURES: Final[int] = 10
TIMEOUT_SECONDS: Final[int] = 30
RETRY_POLICY: Final[RetryPolicy] = RetryPolicy(
    attempts=4, first_wait_seconds=5.0, growth="exponential", max_wait_seconds=60.0
)
MISSING_STATUSES: Final[frozenset[int]] = frozenset({403, 404})
USER_AGENT: Final[str] = "Mozilla/5.0 (research archive; one request per second)"


class Response(Protocol):
    """The members of ``requests.Response`` read here."""

    @property
    def status_code(self) -> int:
        """The HTTP status."""
        ...

    @property
    def content(self) -> bytes:
        """The body."""
        ...


Getter = Callable[[str], Response]


class ServerError(requests.RequestException):
    """A status worth another try (429 or 5xx)."""


def season_days(season: int, today: date) -> Iterator[date]:
    """Every date the season's reports could fall on (2020-21 began in December)."""
    start = date(2020, 12, 15) if season == 2020 else date(season, 10, 1)
    end = min(date(season + 1, 7, 25) if season == 2020 else date(season + 1, 6, 30), today)
    day = start
    while day <= end:
        yield day
        day += timedelta(days=1)


def file_names(day: date, hour: int, minute: int = 0) -> tuple[str, str]:
    """The two ways the archive names the report of ``day`` at ``hour:minute`` (old form first).

    The old form exists on the hour only.
    """
    clock = f"{(hour - 1) % 12 + 1:02d}"
    half = "AM" if hour < 12 else "PM"
    stem = f"Injury-Report_{day.isoformat()}_{clock}"
    return f"{stem}{half}.pdf", f"{stem}_{minute:02d}{half}.pdf"


def local_path(root: Path, season: int, day: date, hour: int, minute: int = 0) -> Path:
    """Where the report of ``day`` at ``hour:minute`` is saved (no minutes on the hour)."""
    clock = f"{hour:02d}" if minute == 0 else f"{hour:02d}_{minute:02d}"
    return root / str(season) / f"{day.isoformat()}_{clock}.pdf"


def get_with_requests(url: str) -> Response:
    """Fetch ``url``."""
    response: Response = requests.get(
        url, headers={"User-Agent": USER_AGENT}, timeout=TIMEOUT_SECONDS
    )
    return response


def fetch_pdf(get: Getter, url: str) -> bytes | None:
    """The PDF at ``url``; None when the archive has none (403/404).

    Raises:
        ServerError: On 429 or any other unexpected status (retried by the caller).
    """
    response = get(url)
    if response.status_code in MISSING_STATUSES:
        return None
    if response.status_code not in (200, 206) or not response.content.startswith(b"%PDF"):
        raise ServerError(f"{url}: status {response.status_code}")
    return response.content


@dataclass
class Tally:
    """What a run did."""

    saved: int = 0
    missing: int = 0
    failed: int = 0
    in_a_row: int = 0
    stopped: bool = False


@dataclass(frozen=True)
class Puller:
    """Fetches and saves reports, counting failures."""

    root: Path
    get: Getter = get_with_requests
    sleep: Callable[[float], None] = time.sleep
    pause: float = PAUSE_SECONDS
    today: date = field(default_factory=date.today)
    """Days from this one on get no markers: their reports may still be published."""
    latest_slot: tuple[int, int] = (23, 59)
    """The Eastern (hour, minute) after which today's reports are not asked for yet."""
    deadline: float = math.inf
    """The ``clock`` time at which the run stops."""
    clock: Callable[[], float] = time.monotonic

    def _attempt(self, url: str) -> Callable[[int], bytes | None]:
        def attempt(_attempt: int) -> bytes | None:
            return fetch_pdf(self.get, url)

        return attempt

    def one(self, url: str, tally: Tally) -> bytes | Exception | None:
        """Fetch one URL with retries; an exception is returned (and counted), not raised."""
        errors = (requests.RequestException,)
        try:
            content = with_retries(self._attempt(url), RETRY_POLICY, errors, sleep=self.sleep)
        except errors as error:
            tally.failed, tally.in_a_row = tally.failed + 1, tally.in_a_row + 1
            tally.stopped = tally.in_a_row >= MAX_CONSECUTIVE_FAILURES
            logger.warning("%s failed: %s", url, error)
            return error
        finally:
            self.sleep(self.pause)
            tally.stopped = tally.stopped or self.clock() >= self.deadline
        tally.in_a_row = 0
        return content

    def report(
        self, season: int, day: date, slot: tuple[int, int], forms: Sequence[int], tally: Tally
    ) -> int:
        """Save the report of one (hour, minute), trying the given name forms; the form found.

        Returns -1 when the archive has none, -2 on an error.
        """
        path = local_path(self.root, season, day, *slot)
        new_form = path.parent / f"{day.isoformat()}.new"
        if path.exists():
            return 1 if new_form.exists() else 0
        marker = path.with_suffix(".missing")
        if marker.exists():
            return -1
        names = file_names(day, *slot)
        for form in forms:
            content = self.one(BASE_URL + names[form], tally)
            if isinstance(content, Exception):
                return -2
            if content is not None:
                path.parent.mkdir(parents=True, exist_ok=True)
                partial = path.with_suffix(".part")
                partial.write_bytes(content)
                partial.replace(path)
                if form == 1:
                    new_form.touch()
                tally.saved += 1
                return form
        tally.missing += 1
        if day < self.today:
            marker.parent.mkdir(parents=True, exist_ok=True)
            marker.touch()
        return -1

    def day(self, season: int, day: date, tally: Tally) -> None:
        """Save a day's reports: probe it, then fetch each slot of the form that answered.

        A day in the old name form is hourly (:data:`HOURS`); one in the new form has a report
        every 15 minutes (:data:`QUARTER_SLOTS`).
        """
        no_report = self.root / str(season) / f"{day.isoformat()}.noreport"
        if no_report.exists():
            return
        form = -1
        for hour in PROBE_HOURS:
            form = self.report(season, day, (hour, 0), (0, 1), tally)
            if form >= 0 or form == -2 or tally.stopped:
                break
        if form == -1:
            if day < self.today and not tally.stopped:  # stopped: not every hour was probed
                no_report.touch()
            return
        if form < 0:
            return
        slots = QUARTER_SLOTS if form == 1 else tuple((hour, 0) for hour in HOURS)
        for slot in slots:
            if tally.stopped or (day >= self.today and slot > self.latest_slot):
                return
            self.report(season, day, slot, (form,), tally)


def fetch_seasons(puller: Puller, seasons: Sequence[int], today: date) -> Tally:
    """Fetch every season's reports in date order; stop after too many failures in a row."""
    tally = Tally()
    for season in seasons:
        (puller.root / str(season)).mkdir(parents=True, exist_ok=True)
        for day in season_days(season, today):
            puller.day(season, day, tally)
            if tally.stopped:
                return tally
        logger.info("%s done: %s", season, tally)
    return tally


def main(argv: list[str] | None = None) -> int:
    """Fetch the archive for the given seasons (resumes)."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--seasons", type=int, nargs="+", default=list(range(FIRST_SEASON, 2027)))
    parser.add_argument("--root", type=Path, default=RAW_ROOT)
    parser.add_argument("--max-minutes", type=float, default=math.inf, help="then stop")
    args = parser.parse_args(argv)
    now = datetime.now(EASTERN)
    puller = Puller(
        args.root, today=now.date(), latest_slot=(now.hour, now.minute),
        deadline=time.monotonic() + 60.0 * args.max_minutes,
    )  # fmt: skip
    tally = fetch_seasons(puller, args.seasons, now.date())
    print(f"saved {tally.saved}, missing {tally.missing}, failed {tally.failed}, "
          f"stopped early: {tally.stopped}")  # fmt: skip
    return 1 if tally.stopped else 0


if __name__ == "__main__":
    sys.exit(main())
