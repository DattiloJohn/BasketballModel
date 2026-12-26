"""Basketball-Reference pages, saved as raw HTML (200-ideas ideas 11, 12, 14, 23, 44, 54).

* ``transactions``: ``/leagues/NBA_<end>_transactions.html`` per season: trades, signings,
  waivers, two-way and 10-day contracts, conversions and league suspensions (ideas 11, 54).
* ``team_<code>``: ``/teams/<code>/<end>.html`` per team-season; its ``salaries2`` table (inside
  an HTML comment) gives each player's salary that season (idea 12).
* ``draft``: ``/draft/NBA_<year>.html`` per draft: slot, team, player and college (ideas 14,
  23, 44). The draft after season N is ``NBA_<N+1>``.

The site allows these paths (``robots.txt``) with a crawl delay of 3 s and blocks an address
that goes faster than about 20 requests a minute, so this waits :data:`PAUSE_SECONDS` between
requests and stops at the first 429. A page the site does not have (404) is marked ``.missing``,
except the current season's; ``--refresh-current`` fetches that season's saved pages again.
Files go to ``data/raw/bbref/<season>/<name>.html.gz``; a saved page is never fetched again.

    python -m src.bbref.fetch_bbref --seasons 2010 2011 ... 2026
"""

from __future__ import annotations

import argparse
import gzip
import sys
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Final, Protocol

import requests

from src.core.config import get_logger

logger = get_logger(__name__)

BASE_URL: Final[str] = "https://www.basketball-reference.com"
RAW_ROOT: Final[Path] = Path("data/raw/bbref")
PAUSE_SECONDS: Final[float] = 4.0
TIMEOUT_SECONDS: Final[int] = 30
USER_AGENT: Final[str] = "Mozilla/5.0 (research archive; one request every 4 seconds)"

NBA_CODES: Final[dict[str, str]] = {
    "ATL": "ATL", "BOS": "BOS", "BRK": "BKN", "NJN": "BKN", "CHO": "CHA", "CHA": "CHA",
    "CHI": "CHI", "CLE": "CLE", "DAL": "DAL", "DEN": "DEN", "DET": "DET", "GSW": "GSW",
    "HOU": "HOU", "IND": "IND", "LAC": "LAC", "LAL": "LAL", "MEM": "MEM", "MIA": "MIA",
    "MIL": "MIL", "MIN": "MIN", "NOP": "NOP", "NOH": "NOP", "NYK": "NYK", "OKC": "OKC",
    "ORL": "ORL", "PHI": "PHI", "PHO": "PHX", "POR": "POR", "SAC": "SAC", "SAS": "SAS",
    "TOR": "TOR", "UTA": "UTA", "WAS": "WAS",
}  # fmt: skip
"""Basketball-Reference team code → NBA abbreviation (Nets, Pelicans and Hornets renamed)."""


def team_codes(season: int) -> list[str]:
    """The 30 Basketball-Reference team codes in ``season`` (its start year)."""
    end = season + 1
    codes = {
        "BKN": "NJN" if end <= 2012 else "BRK", "NOP": "NOH" if end <= 2013 else "NOP",
        "CHA": "CHA" if end <= 2014 else "CHO", "PHX": "PHO",
    }  # fmt: skip
    return sorted(codes.get(nba, nba) for nba in set(NBA_CODES.values()))


@dataclass(frozen=True)
class Page:
    """One page to save."""

    season: int
    name: str
    path: str


def pages_for(season: int) -> list[Page]:
    """Every page for ``season``: transactions, the draft that followed it, and 30 team pages."""
    end = season + 1
    pages = [Page(season, "transactions", f"/leagues/NBA_{end}_transactions.html"),
             Page(season, "draft", f"/draft/NBA_{end}.html")]  # fmt: skip
    pages += [
        Page(season, f"team_{code}", f"/teams/{code}/{end}.html") for code in team_codes(season)
    ]
    return pages


def saved_path(root: Path, page: Page) -> Path:
    """Where a page is saved."""
    return root / str(page.season) / f"{page.name}.html.gz"


def read_page(path: Path) -> str:
    """A saved page's HTML, with names spoiled by a wrong character set repaired.

    Pages saved before 2026-12-03 were decoded as ISO-8859-1 (the sites send no charset, so
    ``requests`` guessed it) and stored as UTF-8: ``GinÃ³bili`` for ``Ginóbili``. Reading them
    back as ISO-8859-1 bytes undoes that exactly; a page saved correctly fails the round trip and
    is returned as it is.
    """
    text = gzip.decompress(path.read_bytes()).decode("utf-8")
    try:
        return text.encode("latin-1").decode("utf-8")
    except (UnicodeEncodeError, UnicodeDecodeError):
        return text


class Response(Protocol):
    """The members of ``requests.Response`` read here."""

    @property
    def status_code(self) -> int:
        """The HTTP status."""
        ...

    @property
    def text(self) -> str:
        """The body."""
        ...


def get_with_requests(url: str) -> Response:
    """Fetch ``url``."""
    response = requests.get(url, headers={"User-Agent": USER_AGENT}, timeout=TIMEOUT_SECONDS)
    response.encoding = "utf-8"  # the sites send no charset: requests would guess ISO-8859-1
    return response


@dataclass
class Tally:
    """What a run did."""

    saved: int = 0
    missing: int = 0
    failed: int = 0
    stopped: str = ""


def save_page(path: Path, text: str) -> None:
    """Write ``text`` gzipped to ``path``, whole or not at all."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.with_suffix(".part").write_bytes(gzip.compress(text.encode("utf-8")))
    path.with_suffix(".part").replace(path)


def current_season(today: date) -> int:
    """The season under way (or next) on ``today``: it starts in October."""
    return today.year if today.month >= 8 else today.year - 1


def fetch_pages(
    pages: Sequence[Page],
    root: Path,
    get: Callable[[str], Response] = get_with_requests,
    sleep: Callable[[float], None] = time.sleep,
    pause: float = PAUSE_SECONDS,
    current: int | None = None,
    refresh: bool = False,
) -> Tally:
    """Fetch the unsaved pages in turn; stop at a 429 or three failures in a row.

    Pages of seasons from ``current`` on are never marked missing, and with ``refresh`` are
    fetched again even if saved: they still change (this season's transactions, next June's draft).
    """
    tally, in_a_row = Tally(), 0
    for page in pages:
        path = saved_path(root, page)
        marker = path.with_suffix(".missing")
        live = current is not None and page.season >= current
        if (path.exists() or marker.exists()) and not (live and refresh):
            continue
        try:
            response = get(BASE_URL + page.path)
        except requests.RequestException as error:
            response = None
            logger.warning("%s failed: %s", page.path, error)
        sleep(pause)
        status = response.status_code if response is not None else 0
        if status == 429:
            tally.stopped = "rate limited (429): wait an hour before resuming"
            return tally
        if status == 404 and live:
            tally.missing += 1
        elif status == 404:
            marker.parent.mkdir(parents=True, exist_ok=True)
            marker.touch()
            tally.missing += 1
        elif status == 200 and response is not None:
            save_page(path, response.text)
            tally.saved, in_a_row = tally.saved + 1, 0
            continue
        else:
            tally.failed, in_a_row = tally.failed + 1, in_a_row + 1
            if in_a_row >= 3:
                tally.stopped = f"three failures in a row (last status {status})"
                return tally
    return tally


def main(argv: list[str] | None = None) -> int:
    """Fetch the pages of the given seasons (resumes)."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--seasons", type=int, nargs="+", default=list(range(2010, 2027)))
    parser.add_argument("--root", type=Path, default=RAW_ROOT)
    parser.add_argument(
        "--refresh-current",
        action="store_true",
        help="fetch the current season's pages again (they still change)",
    )
    args = parser.parse_args(argv)
    pages = [page for season in args.seasons for page in pages_for(season)]
    tally = fetch_pages(pages, args.root, current=current_season(date.today()),
                        refresh=args.refresh_current)  # fmt: skip
    print(f"{len(pages)} pages: saved {tally.saved}, missing {tally.missing}, "
          f"failed {tally.failed}{'; stopped: ' + tally.stopped if tally.stopped else ''}")  # fmt: skip
    return 1 if tally.stopped else 0


if __name__ == "__main__":
    sys.exit(main())
