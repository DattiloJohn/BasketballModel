"""College statistics of drafted players, from Sports-Reference (200-ideas ideas 23 and 44).

For every pick in the saved draft pages (:mod:`src.bbref.fetch_bbref`) with a college, this
saves the player's Basketball-Reference page (``data/raw/bbref/players/<id>.html.gz``), follows
its link to his college page and saves that (``data/raw/cbb/<id>.html.gz``). The college page's
address cannot be guessed from the name (a ``-1`` slug may redirect to ``-2``), so the link is
read. Both sites allow these paths; one request every :data:`PAUSE_SECONDS`, stopping at a 429.
Run it after :mod:`src.bbref.fetch_bbref` has finished (one Basketball-Reference puller at a time).

:func:`college_seasons` reads a college page's per-game table.

    python -m src.bbref.fetch_college
"""

from __future__ import annotations

import argparse
import gzip
import re
import sys
import time
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Final

import pandas as pd
from bs4 import BeautifulSoup, Tag

from src.bbref.fetch_bbref import (
    BASE_URL,
    PAUSE_SECONDS,
    RAW_ROOT,
    Response,
    get_with_requests,
    read_page,
)
from src.bbref.parse_bbref import draft
from src.core.config import get_logger

logger = get_logger(__name__)

CBB_ROOT: Final[Path] = Path("data/raw/cbb")
_CBB_LINK = re.compile(r"https://www\.sports-reference\.com/cbb/players/[a-z0-9-]+\.html")
STATS: Final[tuple[str, ...]] = (
    "games", "mp_per_g", "pts_per_g", "trb_per_g", "ast_per_g", "stl_per_g", "blk_per_g",
    "tov_per_g", "fg3a_per_g", "fta_per_g", "fga_per_g", "efg_pct", "ft_pct", "fg3_pct",
)  # fmt: skip


def drafted_with_college(root: Path) -> pd.DataFrame:
    """Every saved draft's picks that went to college: ``season`` (the season before), etc."""
    frames = []
    for path in sorted(root.glob("*/draft.html.gz")):
        picks = draft(read_page(path)).assign(season=int(path.parent.name))
        frames.append(picks[picks["college"].notna() & picks["bbref_id"].notna()])
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def college_link(html: str) -> str | None:
    """The college page linked from a Basketball-Reference player page."""
    found = _CBB_LINK.search(html)
    return found.group(0) if found else None


def _save(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.with_suffix(".part").write_bytes(gzip.compress(text.encode("utf-8")))
    path.with_suffix(".part").replace(path)


def _fetch(get: Callable[[str], Response], url: str, sleep: Callable[[float], None]) -> Response:
    response = get(url)
    sleep(PAUSE_SECONDS)
    return response


def fetch_college_pages(
    bbref_ids: Iterable[str], root: Path = RAW_ROOT, cbb_root: Path = CBB_ROOT,
    get: Callable[[str], Response] = get_with_requests, sleep: Callable[[float], None] = time.sleep,
) -> tuple[int, str]:  # fmt: skip
    """Save each player's page and college page; (college pages saved, reason stopped or "")."""
    saved = 0
    for bbref_id in bbref_ids:
        college = cbb_root / f"{bbref_id}.html.gz"
        player = root / "players" / f"{bbref_id}.html.gz"
        if college.exists() or college.with_suffix(".missing").exists():
            continue
        if not player.exists():
            response = _fetch(get, f"{BASE_URL}/players/{bbref_id[0]}/{bbref_id}.html", sleep)
            if response.status_code != 200:
                return saved, f"player page {bbref_id}: status {response.status_code}"
            _save(player, response.text)
        link = college_link(read_page(player))
        if link is None:
            college.with_suffix(".missing").parent.mkdir(parents=True, exist_ok=True)
            college.with_suffix(".missing").touch()
            continue
        response = _fetch(get, link, sleep)
        if response.status_code != 200:
            return saved, f"college page {link}: status {response.status_code}"
        _save(college, response.text)
        saved += 1
    return saved, ""


def college_seasons(html: str) -> pd.DataFrame:
    """A college page's per-game rows (one per season; the career row dropped)."""
    table = BeautifulSoup(html, "html.parser").find("table", id="players_per_game")
    body = table.find("tbody") if isinstance(table, Tag) else None
    rows = []
    for row in body.find_all("tr") if isinstance(body, Tag) else []:
        if not isinstance(row, Tag):
            continue
        cells = {str(c.get("data-stat")): c.get_text(strip=True) for c in row.find_all(["th", "td"])
                 if isinstance(c, Tag)}  # fmt: skip
        if not re.fullmatch(r"\d{4}-\d{2}", cells.get("year_id", "")):
            continue
        record: dict[str, object] = {"year": cells["year_id"], "school": cells.get("team_name_abbr"),
                                     "class": cells.get("class")}  # fmt: skip
        for stat in STATS:
            value = cells.get(stat, "")
            record[stat] = float(value) if value else None
        rows.append(record)
    return pd.DataFrame(rows, columns=["year", "school", "class", *STATS])


def main(argv: list[str] | None = None) -> int:
    """Fetch the college pages of every drafted college player (resumes)."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", type=Path, default=RAW_ROOT)
    args = parser.parse_args(argv)
    picks = drafted_with_college(args.root)
    saved, stopped = fetch_college_pages(picks["bbref_id"].drop_duplicates().tolist(), args.root)
    print(
        f"{len(picks)} drafted college players: saved {saved}"
        + (f"; stopped: {stopped}" if stopped else "")
    )
    return 1 if stopped else 0


if __name__ == "__main__":
    sys.exit(main())
