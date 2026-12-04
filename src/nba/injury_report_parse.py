"""Read the NBA's official injury report (:mod:`src.nba.fetch_injury_reports`) into rows.

The report is a table printed across pages: game date, game time, matchup, team, player, status
and reason, where a cell is printed only when it changes. :func:`parse_lines` works on the text
lines of the PDF (pure, testable without a PDF library); :func:`extract_lines` gets them with
``pdfplumber`` (imported when called).

A line is read from the left: a date (``01/15/2025``), a time (``07:00 (ET)``), a matchup
(``NYK@PHI``) and a team name are each recognised by pattern and carried forward, across page
breaks, until a new one appears. What is left is a player row when it holds ``Last, First``
followed by a status word, a team's ``NOT YET SUBMITTED``, or else the wrapped end of the previous
row's reason. The header line, the column headings and ``Page N of M`` are dropped, and so are the
All-Star game's rows (``Non-NBA Team``).

The report's time as of comes from its own header (``Injury Report: 01/15/25 05:30 PM``, Eastern),
never from the file name: the ``_05PM`` file is stamped 05:30 PM.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Final, TypeAlias
from zoneinfo import ZoneInfo

import pandas as pd

from src.espn.injury_report import normalize_name

EASTERN: Final[ZoneInfo] = ZoneInfo("America/New_York")
STATUSES: Final[tuple[str, ...]] = ("Out", "Doubtful", "Questionable", "Probable", "Available")
NOT_SUBMITTED: Final[str] = "Not Yet Submitted"
NON_NBA: Final[str] = "Non-NBA Team"
"""The All-Star game's teams (matchup ``UNK@UNK``): its rows are dropped."""
TEAMS: Final[dict[str, tuple[int, str]]] = {
    "Atlanta Hawks": (1610612737, "ATL"), "Boston Celtics": (1610612738, "BOS"),
    "Brooklyn Nets": (1610612751, "BKN"), "Charlotte Hornets": (1610612766, "CHA"),
    "Chicago Bulls": (1610612741, "CHI"), "Cleveland Cavaliers": (1610612739, "CLE"),
    "Dallas Mavericks": (1610612742, "DAL"), "Denver Nuggets": (1610612743, "DEN"),
    "Detroit Pistons": (1610612765, "DET"), "Golden State Warriors": (1610612744, "GSW"),
    "Houston Rockets": (1610612745, "HOU"), "Indiana Pacers": (1610612754, "IND"),
    "LA Clippers": (1610612746, "LAC"), "Los Angeles Lakers": (1610612747, "LAL"),
    "Memphis Grizzlies": (1610612763, "MEM"), "Miami Heat": (1610612748, "MIA"),
    "Milwaukee Bucks": (1610612749, "MIL"), "Minnesota Timberwolves": (1610612750, "MIN"),
    "New Orleans Pelicans": (1610612740, "NOP"), "New York Knicks": (1610612752, "NYK"),
    "Oklahoma City Thunder": (1610612760, "OKC"), "Orlando Magic": (1610612753, "ORL"),
    "Philadelphia 76ers": (1610612755, "PHI"), "Phoenix Suns": (1610612756, "PHX"),
    "Portland Trail Blazers": (1610612757, "POR"), "Sacramento Kings": (1610612758, "SAC"),
    "San Antonio Spurs": (1610612759, "SAS"), "Toronto Raptors": (1610612761, "TOR"),
    "Utah Jazz": (1610612762, "UTA"), "Washington Wizards": (1610612764, "WAS"),
}  # fmt: skip
"""The report's team names (the Clippers are "LA Clippers") → (NBA team id, abbreviation)."""
COLUMNS: Final[tuple[str, ...]] = (
    "as_of_utc", "game_date", "tipoff_utc", "matchup", "team_id", "team", "side", "player",
    "player_key", "status", "reason",
)  # fmt: skip

Word: TypeAlias = dict[str, Any]
"""A word on a page: ``text``, ``x0`` (left edge) and ``top``, in points."""
WORD_GAP: Final[float] = 1.5
ROW_REACH: Final[float] = 20.0
"""How far (points) a wrapped cell's line can sit from its row's status word: a cell's lines are
14 points apart and centred on the row (a three-line reason reaches 14 above and below), and rows
are at least 22 apart."""
_HEADINGS: Final[tuple[str, ...]] = ("Game", "Matchup", "Team", "Player", "Current", "Reason")
"""Words starting the column headings (``Game Date`` and ``Game Time`` both start ``Game``)."""
_COLUMNS: Final[int] = 7
_STATUS_COLUMN: Final[int] = 5

_HEADER = re.compile(r"^Injury Report: (\d{2}/\d{2}/\d{2}) (\d{2}:\d{2} [AP]M)")
_SKIP = re.compile(r"^(Injury Report:|Game Date Game Time|Page \d+ of \d+)")
_DATE = re.compile(r"^(\d{2}/\d{2}/\d{4})(?: |$)")
_TIME = re.compile(r"^(\d{2}:\d{2}) \(ET\)(?: |$)")
_MATCHUP = re.compile(r"^([A-Z]{2,3})@([A-Z]{2,3})(?: |$)")
_PLAYER = re.compile(
    r"^(?P<player>[^,]+, .+?) (?P<status>" + "|".join(STATUSES) + r")(?: (?P<reason>.*))?$"
)


class ReportFormatError(ValueError):
    """The text is not an injury report (no header line)."""


def report_time(lines: Sequence[str]) -> datetime:
    """The report's time as of, in UTC, from its header line.

    Raises:
        ReportFormatError: If no line is the report header.
    """
    for line in lines:
        found = _HEADER.match(line.strip())
        if found:
            local = datetime.strptime(" ".join(found.groups()), "%m/%d/%y %I:%M %p")
            return local.replace(tzinfo=EASTERN).astimezone(UTC)
    raise ReportFormatError("no 'Injury Report:' header line")


def tipoff(game_date: str, game_time: str) -> datetime:
    """A game's tip-off in UTC from the report's ``MM/DD/YYYY`` and ``HH:MM`` (always p.m.)."""
    hour, minute = (int(part) for part in game_time.split(":"))
    day = datetime.strptime(game_date, "%m/%d/%Y")
    local = day.replace(hour=hour % 12 + 12, minute=minute, tzinfo=EASTERN)
    return local.astimezone(UTC)


def first_name_first(player: str) -> str:
    """``McCullar Jr., Kevin`` → ``Kevin McCullar Jr.``."""
    last, _, first = player.partition(", ")
    return f"{first} {last}".strip()


@dataclass
class _State:
    """The cells carried forward from earlier lines."""

    game_date: str | None = None
    game_time: str | None = None
    matchup: tuple[str, str] | None = None
    team: str | None = None
    rows: list[dict[str, object]] = field(default_factory=list)


def _take_prefixes(line: str, state: _State) -> str:
    """Strip the date, time, matchup and team cells off ``line`` into ``state``; the rest."""
    for pattern, name in ((_DATE, "game_date"), (_TIME, "game_time")):
        found = pattern.match(line)
        if found:
            setattr(state, name, found.group(1))
            line = line[found.end() :]
    found = _MATCHUP.match(line)
    if found:
        state.matchup = (found.group(1), found.group(2))
        line = line[found.end() :]
    for team in (*TEAMS, NON_NBA):
        if line == team or line.startswith(team + " "):
            state.team, line = (None if team == NON_NBA else team), line[len(team) :].strip()
            break
    return line


def _row(state: _State, player: str | None, status: str, reason: str) -> dict[str, object]:
    team_id, abbreviation = TEAMS[state.team] if state.team else (None, None)
    away, home = state.matchup or (None, None)
    side = "home" if abbreviation == home else "away" if abbreviation == away else None
    when = tipoff(state.game_date, state.game_time) if state.game_date and state.game_time else None
    return {
        "game_date": state.game_date, "tipoff_utc": when,
        "matchup": f"{away}@{home}" if state.matchup else None, "team_id": team_id,
        "team": state.team, "side": side, "player": first_name_first(player) if player else None,
        "player_key": normalize_name(first_name_first(player)) if player else None,
        "status": status, "reason": reason,
    }  # fmt: skip


def parse_lines(lines: Sequence[str]) -> pd.DataFrame:
    """Every row of a report's text: one per listed player, and one per team not yet submitted.

    Raises:
        ReportFormatError: If the text has no report header.
    """
    as_of = report_time(lines)
    state = _State()
    for raw in lines:
        line = raw.strip()
        if not line or _SKIP.match(line):
            continue
        rest = _take_prefixes(line, state)
        player = _PLAYER.match(rest)
        if rest == "NOT YET SUBMITTED":
            state.rows.append(_row(state, None, NOT_SUBMITTED, ""))
        elif player:
            reason = player.group("reason") or ""
            state.rows.append(_row(state, player.group("player"), player.group("status"), reason))
        elif rest and rest == line and state.rows:
            previous = state.rows[-1]
            previous["reason"] = f"{previous['reason']} {rest}".strip()
    frame = pd.DataFrame(state.rows, columns=[c for c in COLUMNS if c != "as_of_utc"])
    frame = frame[frame["team"].notna()].reset_index(drop=True)  # the All-Star game
    frame.insert(0, "as_of_utc", pd.Timestamp(as_of))
    return frame


def column_starts(words: Sequence[Word]) -> list[float]:
    """The left edge of each column heading (``Game Date`` … ``Reason``), or none on the page.

    Only a report's first page prints the headings; later pages use the first page's columns.
    """
    reason = next((w for w in words if w["text"] == "Reason"), None)
    if reason is None:
        return []
    heading = [w for w in words if w["text"] in _HEADINGS and abs(w["top"] - reason["top"]) < 1]
    return sorted(w["x0"] for w in heading) if len(heading) == _COLUMNS else []


def _anchor_tops(words: Sequence[Word], status_x: float) -> list[float]:
    """The top of each table row: its status word, or the ``SUBMITTED`` of a team's row."""
    tops = {
        w["top"]
        for w in words
        if (w["text"] in STATUSES and w["x0"] >= status_x - 1.0) or w["text"] == "SUBMITTED"
    }
    return sorted(tops)


def _join(group: Sequence[Word]) -> str:
    return " ".join(w["text"] for w in sorted(group, key=lambda w: (w["top"], w["x0"])))


def layout_lines(words: Sequence[Word], starts: Sequence[float]) -> list[str]:
    """One page's text lines from its words, one line per table row.

    A cell that wraps is centred on its row, so the first part of a two-line reason sits above
    the player's name: read top to bottom it would come first. Each word is given instead to the
    row whose status word is nearest vertically (within :data:`ROW_REACH` points), and a row reads
    column by column, each column top to bottom. The title, the headings and ``Page N of M``
    (found by their text) and words near no row stay lines of their own. ``starts`` are the
    columns' left edges (:func:`column_starts`); with none the page is read top to bottom.
    """
    anchors = _anchor_tops(words, starts[_STATUS_COLUMN]) if starts else []
    rows: dict[float, list[Word]] = {top: [] for top in anchors}
    loose = [w for group in _group_lines(words) if _SKIP.match(_text(group)) for w in group]
    furniture = {id(w) for w in loose}
    for word in words:
        if id(word) in furniture:
            continue
        near = min(anchors, key=lambda top: abs(top - word["top"]), default=None)
        if near is not None and abs(near - word["top"]) <= ROW_REACH:
            rows[near].append(word)
        else:
            loose.append(word)
    lines: list[tuple[float, str]] = []
    for top, group in rows.items():
        columns = [[w for w in group if _column(w, starts) == i] for i in range(len(starts))]
        lines.append((top, " ".join(_join(c) for c in columns if c)))
    lines += _loose_lines(loose)
    return [text for _, text in sorted(lines, key=lambda line: line[0])]


def _column(word: Word, starts: Sequence[float]) -> int:
    return max((i for i, x in enumerate(starts) if word["x0"] >= x - 1.0), default=0)


def _group_lines(words: Sequence[Word]) -> list[list[Word]]:
    """Words grouped into lines by their top (within 3 points), each line left to right."""
    lines: list[list[Word]] = []
    for word in sorted(words, key=lambda w: (w["top"], w["x0"])):
        if lines and word["top"] - lines[-1][0]["top"] <= 3.0:
            lines[-1].append(word)
        else:
            lines.append([word])
    return lines


def _text(group: Sequence[Word]) -> str:
    return " ".join(w["text"] for w in group)


def _loose_lines(words: Sequence[Word]) -> list[tuple[float, str]]:
    """Words outside the table rows, as lines of their own."""
    return [(group[0]["top"], _text(group)) for group in _group_lines(words)]


def extract_lines(path: Path) -> list[str]:
    """The text lines of a report PDF, page by page (needs ``pdfplumber``).

    Letters are set close together, so words are split at gaps over 1.5 points (pdfplumber's
    default of 3 runs ``Right Knee`` together as ``RightKnee``); :func:`layout_lines` orders them.
    """
    import pdfplumber  # imported here: optional, only the loader reads PDFs

    lines: list[str] = []
    starts: list[float] = []
    with pdfplumber.open(path) as pdf:
        for page in pdf.pages:
            words = [_word(w) for w in page.extract_words(x_tolerance=WORD_GAP)]
            starts = column_starts(words) or starts
            lines.extend(layout_lines(words, starts))
    return lines


def _word(raw: Mapping[str, object]) -> Word:
    return {"text": str(raw["text"]), "x0": float(str(raw["x0"])), "top": float(str(raw["top"]))}


def parse_files(paths: Iterable[Path]) -> pd.DataFrame:
    """Every report's rows, with the file each came from."""
    frames = [parse_lines(extract_lines(path)).assign(file=path.name) for path in paths]
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=COLUMNS)
