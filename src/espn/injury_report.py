"""Match the latest ESPN injury report to NBA players and to the upcoming games it rules them out of.

The model is trained on who actually appeared in each game (:mod:`src.features.player_availability`).
For a game not played yet, the injury report stands in for that list: a player expected to miss
the game counts as not appearing. Questionable and probable players count as playing.

Which games an entry covers:

* ``Out`` (ESPN's status, usually with an expected return date) — every upcoming game of the
  player's team before the return date (all of them when no date is given).
* ``Day-To-Day`` with a comment that says out or doubtful for a named weekday ("is doubtful for
  Monday's game") — the team's game on that weekday's occurrence nearest the note's New York date
  (3 days either side; the note date is ESPN's last update), if it is still to be played. A note
  about a game already played covers nothing.
* ``Day-To-Day`` out or doubtful with no weekday — the team's next game, if it is on the note's
  date or the day after.

Players are matched to NBA ids by name (accents, punctuation and suffixes such as "Jr." removed)
among the players whose latest appearance was for the same team, then among all players if the
name is unique. A player not matched cannot be in a team's pool, so leaving him out changes
nothing (an unmatched name is reported).

Tables written:

    silver.injury_report      the latest snapshot, one row per player, with the NBA team and player
    silver.injury_absences    one row per (upcoming game, team, player) expected to miss it

    python -m src.espn.injury_report
"""

from __future__ import annotations

import argparse
import re
import sys
import unicodedata
from datetime import date, timedelta
from typing import Any, Final, cast

import duckdb
import pandas as pd

from src.core.config import get_logger
from src.core.sql_helpers import table_exists
from src.espn.fetch_injuries import TABLE as BRONZE_TABLE
from src.espn.fetch_injuries import WEEKDAYS
from src.warehouse.warehouse import connect
from src.warehouse.warehouse_meta import TableBuild, atomic_build, materialize_table

logger = get_logger(__name__)

LOCAL_TIME_ZONE: Final[str] = "America/New_York"
MISSING_DESIGNATIONS: Final[frozenset[str]] = frozenset({"out", "doubtful"})
"""Day-To-Day designations that count as missing the game."""
NO_WEEKDAY_DAYS: Final[int] = 1
"""An out or doubtful note naming no weekday covers the team's next game within this many days."""
NAME_SUFFIXES: Final[frozenset[str]] = frozenset({"jr", "sr", "ii", "iii", "iv", "v"})
REPORT_TABLE: Final[str] = "silver.injury_report"
ABSENCES_TABLE: Final[str] = "silver.injury_absences"
SOURCES: Final[tuple[str, ...]] = ("src/espn/injury_report.py", "src/espn/fetch_injuries.py")
BUILDER_COMMAND: Final[str] = "python -m src.espn.injury_report"
REPORT_BUILD: Final[TableBuild] = TableBuild(
    table=REPORT_TABLE,
    layer="silver",
    sources=SOURCES,
    depends_on=(BRONZE_TABLE, "bronze.nba_player_game_log"),
    builder=BUILDER_COMMAND,
)
ABSENCES_BUILD: Final[TableBuild] = TableBuild(
    table=ABSENCES_TABLE,
    layer="silver",
    sources=SOURCES,
    depends_on=(REPORT_TABLE, "silver.upcoming_games"),
    builder=BUILDER_COMMAND,
)


def normalize_name(name: str) -> str:
    """A name reduced for matching: lower case, no accents, punctuation or generational suffix.

    "Nikola Jokić" -> "nikola jokic"; "Mikel Brown Jr." -> "mikel brown".
    """
    plain = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode()
    words = re.sub(r"[^a-z ]", "", plain.lower().replace("-", " ")).split()
    return " ".join(word for word in words if word not in NAME_SUFFIXES)


# ---------------------------------------------------------------------------
# Players
# ---------------------------------------------------------------------------
PLAYERS_SQL: Final[str] = """
    SELECT player_id, arg_max(player_name, game_date) AS player_name,
           arg_max(team_id, game_date) AS last_team_id
    FROM bronze.nba_player_game_log GROUP BY player_id
"""
TEAMS_SQL: Final[str] = """
    SELECT team_name, arg_max(team_id, game_date) AS team_id
    FROM bronze.nba_team_game_log GROUP BY team_name
"""


def match_players(
    report: pd.DataFrame, players: pd.DataFrame, teams: dict[str, int]
) -> pd.DataFrame:
    """Add ``team_id``, ``player_id`` and ``match_method`` (``team``, ``league`` or ``unmatched``)."""
    report = report.copy()
    report["team_id"] = report["espn_team"].map(teams).astype("Int64")
    players = players.assign(key=players["player_name"].map(normalize_name))
    by_team = players.groupby(["key", "last_team_id"])["player_id"].apply(list).to_dict()
    by_name = players.groupby("key")["player_id"].apply(list).to_dict()
    ids: list[object] = []
    methods: list[str] = []
    for name, team_id in zip(report["player_name"], report["team_id"], strict=True):
        key = normalize_name(str(name))
        on_team = by_team.get((key, team_id), []) if pd.notna(team_id) else []
        anywhere = by_name.get(key, [])
        if len(on_team) == 1:
            ids.append(on_team[0])
            methods.append("team")
        elif len(anywhere) == 1:
            ids.append(anywhere[0])
            methods.append("league")
        else:
            ids.append(None)
            methods.append("unmatched")
    report["player_id"] = pd.array(ids, dtype="Int64")
    report["match_method"] = methods
    return report


# ---------------------------------------------------------------------------
# Games each entry covers
# ---------------------------------------------------------------------------
WEEKDAY_REACH_DAYS: Final[int] = 3
"""A weekday in a comment is read as its occurrence nearest the note date, up to this many days
before or after it."""


def weekday_target(note_day: date, weekday: str) -> date:
    """The date ``weekday`` refers to: its occurrence nearest ``note_day`` (3 days either side).

    ESPN's note date is when the entry was last updated, not when the comment was written, so a
    Monday update can still say "out for Sunday's game": that Sunday is yesterday, not next week.
    """
    offset = (WEEKDAYS.index(weekday) - note_day.weekday()) % 7
    if offset > WEEKDAY_REACH_DAYS:
        offset -= 7
    return note_day + timedelta(days=offset)


def covered_games(entry: dict[str, Any], team_games: pd.DataFrame) -> list[tuple[str, str]]:
    """``(game_id, reason)`` of the upcoming games one matched entry rules the player out of.

    ``team_games`` holds the team's upcoming games (``game_id``, ``game_date``) in date order.
    """
    if team_games.empty:
        return []
    dates = pd.to_datetime(team_games["game_date"]).dt.date
    if entry["espn_status"] == "Out":
        return_date = entry["return_date"]
        before = dates < return_date if pd.notna(return_date) else dates == dates
        return [(str(game), "out until return") for game in team_games.loc[before, "game_id"]]
    if entry["designation"] not in MISSING_DESIGNATIONS:
        return []
    note_day = cast(date, entry["note_day"])
    weekday = entry["designation_weekday"]
    if isinstance(weekday, str):
        target = weekday_target(note_day, weekday)
        chosen = team_games.loc[dates == target, "game_id"]
        return [(str(game), f"{entry['designation']} for {weekday}") for game in chosen]
    soon = team_games.loc[(dates >= note_day) & (dates <= note_day + timedelta(NO_WEEKDAY_DAYS))]
    return (
        [(str(soon["game_id"].iloc[0]), f"{entry['designation']}, next game")] if len(soon) else []
    )


def absences(report: pd.DataFrame, upcoming: pd.DataFrame) -> pd.DataFrame:
    """One row per (upcoming game, team, player) the matched report entries rule out."""
    rows: list[dict[str, object]] = []
    matched = report[report["player_id"].notna()]
    for entry in cast(list[dict[str, Any]], matched.to_dict("records")):
        team_games = upcoming[
            (upcoming["home_team_id"] == entry["team_id"])
            | (upcoming["away_team_id"] == entry["team_id"])
        ].sort_values("game_date")
        for game_id, reason in covered_games(entry, team_games):
            rows.append(
                {
                    "game_id": game_id,
                    "team_id": int(entry["team_id"]),
                    "player_id": int(entry["player_id"]),
                    "player_name": entry["player_name"],
                    "espn_status": entry["espn_status"],
                    "designation": entry["designation"],
                    "reason": reason,
                }
            )
    columns = [
        "game_id",
        "team_id",
        "player_id",
        "player_name",
        "espn_status",
        "designation",
        "reason",
    ]
    return pd.DataFrame(rows, columns=columns)


def latest_report(connection: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    """The latest snapshot of the injury report, with each note's New York date."""
    report = connection.execute(
        f"SELECT * FROM {BRONZE_TABLE} WHERE fetched_at = (SELECT max(fetched_at) FROM {BRONZE_TABLE})"
    ).df()
    note = pd.to_datetime(report["note_date"], utc=True).dt.tz_convert(LOCAL_TIME_ZONE)
    report["note_day"] = note.dt.date
    report["return_date"] = pd.to_datetime(report["return_date"]).dt.date
    return report


@atomic_build
def build_injury_tables(connection: duckdb.DuckDBPyConnection) -> tuple[int, int]:
    """Write :data:`REPORT_TABLE` and :data:`ABSENCES_TABLE`; returns their row counts."""
    teams = {str(name): int(team_id) for name, team_id in connection.execute(TEAMS_SQL).fetchall()}
    report = match_players(latest_report(connection), connection.execute(PLAYERS_SQL).df(), teams)
    upcoming = (
        connection.execute(
            "SELECT game_id, game_date, home_team_id, away_team_id FROM silver.upcoming_games"
        ).df()
        if table_exists(connection, "silver", "upcoming_games")
        else pd.DataFrame(columns=["game_id", "game_date", "home_team_id", "away_team_id"])
    )
    out = absences(report, upcoming)
    connection.register("_injury_report", report.drop(columns=["note_day"]))
    connection.register("_injury_absences", out)
    try:
        reported = materialize_table(
            connection,
            REPORT_BUILD,
            "SELECT * REPLACE (CAST(player_id AS BIGINT) AS player_id, "
            "CAST(team_id AS BIGINT) AS team_id) FROM _injury_report",
        )
        absent = materialize_table(
            connection,
            ABSENCES_BUILD,
            "SELECT CAST(game_id AS VARCHAR) AS game_id, CAST(team_id AS BIGINT) AS team_id, "
            "CAST(player_id AS BIGINT) AS player_id, CAST(player_name AS VARCHAR) AS player_name, "
            "CAST(espn_status AS VARCHAR) AS espn_status, CAST(designation AS VARCHAR) AS designation, "
            "CAST(reason AS VARCHAR) AS reason FROM _injury_absences",
        )
    finally:
        connection.unregister("_injury_report")
        connection.unregister("_injury_absences")
    unmatched = report.loc[report["match_method"] == "unmatched", "player_name"].tolist()
    if unmatched:
        logger.info("  unmatched injury-report names (no NBA appearance found): %s", unmatched)
    return reported, absent


def main(argv: list[str] | None = None) -> int:
    """Build the injury tables from the latest snapshot."""
    argparse.ArgumentParser(
        description="Apply the ESPN injury report to upcoming games"
    ).parse_args(argv)
    with connect() as connection:
        reported, absent = build_injury_tables(connection)
    print(f"{REPORT_TABLE}: {reported} players; {ABSENCES_TABLE}: {absent} game absences")
    return 0


if __name__ == "__main__":
    sys.exit(main())
