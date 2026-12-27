"""Fetch ESPN's NBA injury report into ``bronze.espn_injury_reports``.

The NBA's official injury report refuses plain requests (as stats.nba.com does), so this reads
ESPN's public injuries feed (``site.api.espn.com``): every team's injured players with ESPN's
status (``Out`` or ``Day-To-Day``), the date of the latest note, the expected return date for
``Out`` players, and the news comment, which usually quotes the official designation for the
next game ("is doubtful for Monday's game against the Warriors").

The feed shows only the current report, so each fetch is kept as a snapshot (``fetched_at``):
loading appends, and the latest snapshot is the one :mod:`src.espn.injury_report` applies.

    python -m src.espn.fetch_injuries

Nothing here is a model input for played games: the model is trained on who actually appeared.
The report only stands in for that list in games not played yet (README §4).
"""

from __future__ import annotations

import argparse
import re
import sys
from collections.abc import Callable
from datetime import UTC, datetime
from typing import Any, Final, Literal, TypeAlias

import duckdb
import pandas as pd
import requests
from pydantic import BaseModel, ConfigDict, Field
from pydantic.alias_generators import to_camel

from src.core.config import get_logger
from src.core.http_client import RetryPolicy, with_retries
from src.core.sql_helpers import SqlText, count_rows
from src.warehouse.warehouse import bootstrap, connect
from src.warehouse.warehouse_meta import TableBuild, record_build, record_ingest

logger = get_logger(__name__)

INJURIES_URL: Final[str] = "https://site.api.espn.com/apis/site/v2/sports/basketball/nba/injuries"
TABLE: Final[str] = "bronze.espn_injury_reports"
REQUEST_TIMEOUT_SECONDS: Final[int] = 30
RETRY_POLICY: Final[RetryPolicy] = RetryPolicy(
    attempts=3, first_wait_seconds=2.0, growth="exponential"
)
BUILD: Final[TableBuild] = TableBuild(
    table=TABLE,
    layer="bronze",
    sources=("src/espn/fetch_injuries.py",),
    builder="python -m src.espn.fetch_injuries",
)

Designation: TypeAlias = Literal["out", "doubtful", "questionable", "probable"]
DESIGNATION_PATTERNS: Final[dict[Designation, str]] = {
    "out": (
        r"\b(?:is out|be out|ruled out|will not play|won't play|will miss|"
        r"(?:been )?held out|will sit|sidelined for)\b"
    ),
    "doubtful": r"\bdoubtful\b",
    "questionable": r"\b(?:questionable|game-time decision)\b",
    "probable": r"\bprobable\b",
}
"""Phrases of each designation in a comment. ``out`` excludes "did not return" and "will not
return" (an exit from a game already played), which say nothing about the next one."""
WEEKDAYS: Final[tuple[str, ...]] = (
    "monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday",
)  # fmt: skip
WEEKDAY_PATTERN: Final[re.Pattern[str]] = re.compile(r"\b(" + "|".join(WEEKDAYS) + r")\b")
SENTENCE_END_PATTERN: Final[re.Pattern[str]] = re.compile(
    r"(?<!\b\w)(?<!\bvs)(?<!\bst)(?<!\bjr)[.!?]\s"
)
"""The end of a sentence, not of an abbreviation ("vs.", "p.m.", "K.C.", "St.", "Jr.")."""
PAST_DAY_BEFORE: Final[re.Pattern[str]] = re.compile(
    r"\b(?:(?:said|stated|announced)"
    r"|(?:after|since|following|during|missed|missing|sat out|sitting out|held out|practiced"
    r"|did not play|didn't play)(?:\s+(?!(?:for|and|but|is)\b)[\w'-]+){0,5})\s+$"
)
PAST_DAY_AFTER: Final[re.Pattern[str]] = re.compile(
    r"\s+for\b|'s (?:[\d-]+ )?(?:win|loss|practice|shootaround)\b"
)
"""The words around a weekday already past: "after sitting out Saturday", "said Monday",
"Wednesday's win", "ruled out Thursday for Friday's game"."""
PAST_DESIGNATION_BEFORE: Final[re.Pattern[str]] = re.compile(r"\b(?:was|were|had been)\s+$")
"""The words before a designation for an earlier game: "He was questionable Thursday"."""
PRESENT_WHEN_PAST: Final[frozenset[Designation]] = frozenset({"out"})
"""Still true when put in the past tense: "was ruled out for Friday's game"."""
COMING_DAY_BEFORE: Final[re.Pattern[str]] = re.compile(
    r"\b(?:for|in|ahead of|before|ruled out)\s+$"
)
"""The words before the weekday of the game a comment is about."""
ATHLETE_ID_PATTERN: Final[re.Pattern[str]] = re.compile(r"/id/(\d+)/")

COLUMNS: Final[dict[str, str]] = {
    "fetched_at": "TIMESTAMPTZ",
    "feed_timestamp": "TIMESTAMPTZ",
    "espn_team": "VARCHAR",
    "espn_team_abbreviation": "VARCHAR",
    "espn_athlete_id": "VARCHAR",
    "player_name": "VARCHAR",
    "espn_status": "VARCHAR",
    "note_date": "TIMESTAMPTZ",
    "return_date": "DATE",
    "designation": "VARCHAR",
    "designation_weekday": "VARCHAR",
    "short_comment": "VARCHAR",
}


# ---------------------------------------------------------------------------
# Payload models
# ---------------------------------------------------------------------------
class EspnModel(BaseModel):
    """Base for ESPN payloads: camelCase JSON, strict types, unknown fields ignored."""

    model_config = ConfigDict(
        strict=True, frozen=True, extra="ignore", alias_generator=to_camel, populate_by_name=True
    )


class AthleteLink(EspnModel):
    """A link on the athlete record (the player card carries ESPN's athlete id)."""

    href: str


class AthleteTeam(EspnModel):
    """The athlete's team as ESPN lists it."""

    display_name: str
    abbreviation: str


class Athlete(EspnModel):
    """An injured player."""

    display_name: str
    team: AthleteTeam | None = None
    links: list[AthleteLink] = Field(default_factory=list)

    def espn_id(self) -> str | None:
        """ESPN's athlete id, from the first link that carries one."""
        for link in self.links:
            found = ATHLETE_ID_PATTERN.search(link.href)
            if found:
                return found.group(1)
        return None


class InjuryDetails(EspnModel):
    """Structured details; ``return_date`` is ESPN's expected return for an ``Out`` player."""

    return_date: str | None = None


class Injury(EspnModel):
    """One injured player's entry."""

    status: str
    date: str
    athlete: Athlete
    short_comment: str = ""
    details: InjuryDetails = InjuryDetails()


class TeamInjuries(EspnModel):
    """One team's injured players (teams with none are not listed)."""

    display_name: str
    injuries: list[Injury] = Field(default_factory=list)


class InjuriesResponse(EspnModel):
    """The injuries feed."""

    timestamp: str
    injuries: list[TeamInjuries]


# ---------------------------------------------------------------------------
# Parsing
# ---------------------------------------------------------------------------
def _day_rank(text: str, weekday: re.Match[str]) -> int:
    """0 for the weekday of the coming game, 2 for one already past, 1 if the words do not say."""
    before = text[: weekday.start()]
    if PAST_DAY_BEFORE.search(before) or PAST_DAY_AFTER.match(text, weekday.end()):
        return 2
    return 0 if COMING_DAY_BEFORE.search(before) else 1


def designation_for(comment: str) -> tuple[Designation | None, str | None]:
    """The designation a comment gives for a named game, and that game's weekday.

    Of every designation phrase and weekday, the best pair wins: a current designation before an
    earlier one ("was questionable"), then in the same sentence first, then the coming game's
    weekday over a past one (:func:`_day_rank`), then a weekday after its designation, then the
    fewest characters between them, then the first named. So "sat out Sunday, questionable for
    Monday's game" gives ``questionable`` for Monday. A comment with a designation but no weekday
    gives that designation and no weekday; with two designations and no weekday, the strongest. No
    designation gives ``(None, None)``.
    """
    text = comment.lower()
    found = [
        (match.start(), match.end(), designation)
        for designation, pattern in DESIGNATION_PATTERNS.items()
        for match in re.finditer(pattern, text)
    ]
    if not found:
        return None, None
    weekdays = list(WEEKDAY_PATTERN.finditer(text))
    if not weekdays:
        order = list(DESIGNATION_PATTERNS)
        return min((designation for *_, designation in found), key=order.index), None
    pairs = []
    for start, end, designation in found:
        earlier = designation not in PRESENT_WHEN_PAST and bool(
            PAST_DESIGNATION_BEFORE.search(text[:start])
        )
        for weekday in weekdays:
            before = weekday.start() < start
            between = text[weekday.end() : start] if before else text[end : weekday.start()]
            other_sentence = SENTENCE_END_PATTERN.search(between) is not None
            rank = (
                earlier, other_sentence, _day_rank(text, weekday), before, len(between), start
            )  # fmt: skip
            pairs.append((rank, designation, weekday.group(1)))
    _, designation, day = min(pairs)
    return designation, day


def report_rows(response: InjuriesResponse, fetched_at: datetime) -> list[dict[str, Any]]:
    """One row per injured player in the feed."""
    rows: list[dict[str, Any]] = []
    for team in response.injuries:
        for injury in team.injuries:
            designation, weekday = (
                designation_for(injury.short_comment) if injury.status != "Out" else ("out", None)
            )
            athlete_team = injury.athlete.team
            rows.append(
                {
                    "fetched_at": fetched_at,
                    "feed_timestamp": response.timestamp,
                    "espn_team": team.display_name,
                    "espn_team_abbreviation": athlete_team.abbreviation if athlete_team else None,
                    "espn_athlete_id": injury.athlete.espn_id(),
                    "player_name": injury.athlete.display_name,
                    "espn_status": injury.status,
                    "note_date": injury.date,
                    "return_date": (injury.details.return_date or None),
                    "designation": designation,
                    "designation_weekday": weekday,
                    "short_comment": injury.short_comment,
                }
            )
    return rows


PayloadFetcher: TypeAlias = Callable[[], object]


def fetch_payload_from_api() -> object:
    """GET the injuries feed and return the decoded JSON."""
    response = requests.get(INJURIES_URL, timeout=REQUEST_TIMEOUT_SECONDS)
    response.raise_for_status()
    payload: object = response.json()
    return payload


def fetch_report(
    fetch_payload: PayloadFetcher = fetch_payload_from_api, now: datetime | None = None
) -> pd.DataFrame:
    """The current injury report as rows, stamped with the fetch time.

    Raises:
        requests.RequestException: If every attempt failed.
        pydantic.ValidationError: If the payload has an unexpected shape.
    """

    def attempt(_attempt: int) -> object:
        return fetch_payload()

    payload = with_retries(attempt, RETRY_POLICY, (requests.RequestException, ValueError))
    response = InjuriesResponse.model_validate(payload)
    fetched_at = now or datetime.now(UTC)
    frame = pd.DataFrame(report_rows(response, fetched_at), columns=list(COLUMNS))
    # ESPN writes minutes without seconds ("2026-10-19T19:38Z"), which DuckDB will not cast
    for column in ("feed_timestamp", "note_date"):
        frame[column] = pd.to_datetime(frame[column], utc=True)
    frame["return_date"] = pd.to_datetime(frame["return_date"]).dt.date
    return frame


# ---------------------------------------------------------------------------
# Load
# ---------------------------------------------------------------------------
def create_table_sql() -> SqlText:
    """``CREATE TABLE IF NOT EXISTS`` for the snapshot table."""
    columns = ",\n    ".join(f"{name} {sql_type}" for name, sql_type in COLUMNS.items())
    return f"CREATE TABLE IF NOT EXISTS {TABLE} (\n    {columns}\n)"


def load_into(connection: duckdb.DuckDBPyConnection, report: pd.DataFrame) -> int:
    """Append one snapshot and return its rows (a snapshot already stored is not added twice)."""
    connection.execute("CREATE SCHEMA IF NOT EXISTS bronze")
    connection.execute(create_table_sql())
    projection = ", ".join(f"CAST({name} AS {sql_type})" for name, sql_type in COLUMNS.items())
    connection.register("_injuries", report)
    try:
        connection.execute(f"""
            INSERT INTO {TABLE}
            SELECT {projection} FROM _injuries
            WHERE CAST(fetched_at AS TIMESTAMPTZ) NOT IN (SELECT fetched_at FROM {TABLE})
        """)
    finally:
        connection.unregister("_injuries")
    record_ingest(connection, "espn", f"injuries ({len(report)} players)", len(report))
    record_build(connection, BUILD)
    return len(report)


def main(argv: list[str] | None = None) -> int:
    """Fetch the current injury report and append it as a snapshot."""
    argparse.ArgumentParser(description="Fetch ESPN's NBA injury report").parse_args(argv)
    report = fetch_report()
    with connect() as connection:
        bootstrap(connection)
        rows = load_into(connection, report)
        stored = count_rows(connection, TABLE)
    counts = report["designation"].fillna("none").value_counts().to_dict()
    print(f"{TABLE}: {rows} players in this snapshot ({stored:,} rows stored); {counts}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
