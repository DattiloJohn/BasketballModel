"""Match the Odds API events to NBA ``game_id``, using the NBA schedule as the reference.

An Odds API event carries no game id, so it is matched on its teams and start time, as in
BaseballModel's ``odds_api.match``. The reference is ``bronze.nba_schedule`` (every game of a
season with its status and scheduled tip-off), not ``silver.games``: the schedule also lists the
NBA Cup final, which the books price but ``silver.games`` leaves out.

Each event gets one role:

    primary     the event for a played game (schedule status final), one per game
    secondary   a further event for a game already taken by a primary (a duplicate listing or a
                time change); it keeps the game_id
    unplayed    the game was not played (postponed, or not yet); it keeps the game_id
    unmatched   no scheduled game with these teams within a day; the reason says why

Teams are mapped to NBA team ids by name (the game logs' names, plus :data:`TEAM_NAME_ALIASES`)
and compared as an unordered pair, so a feed that lists home and away the other way round still
matches; such a match is flagged ``home_away_swapped``. The event's New York date is tried
first; an event with no game on that date may take an unclaimed game with the same teams one
day either side (``match_tier = 'adjacent_day'``).

Writes ``silver.odds_api_event_games``.

    python -m src.odds.odds_api_match
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from typing import Any, Final, cast

import duckdb
import pandas as pd

from src.core.config import get_logger
from src.warehouse.warehouse import connect
from src.warehouse.warehouse_meta import TableBuild, materialize_table

logger = get_logger(__name__, timestamped=True)

LOCAL_TIME_ZONE: Final[str] = "America/New_York"
SCHEDULE_FINAL_STATUS: Final[int] = 3
MATCHED_GAME_DIGITS: Final[tuple[str, ...]] = ("2", "4", "5", "6")
"""Third digit of the schedule's ``game_id``: regular season, playoffs, play-in, NBA Cup final."""
TEAM_NAME_ALIASES: Final[dict[str, str]] = {"Los Angeles Clippers": "LA Clippers"}
"""Odds API name -> the NBA's name, where they differ."""

ROLE_PRIMARY: Final[str] = "primary"
ROLE_SECONDARY: Final[str] = "secondary"
ROLE_UNPLAYED: Final[str] = "unplayed"
ROLE_UNMATCHED: Final[str] = "unmatched"
TIER_SAME_DAY: Final[str] = "same_day"
TIER_ADJACENT_DAY: Final[str] = "adjacent_day"
REASON_UNMAPPED: Final[str] = "team name not mapped"
REASON_NO_GAME: Final[str] = "no scheduled game with these teams within a day"

TABLE: Final[str] = "silver.odds_api_event_games"
MATCH_BUILD: Final[TableBuild] = TableBuild(
    table=TABLE,
    layer="silver",
    sources=("src/odds/odds_api_match.py",),
    depends_on=("silver.odds_api_events", "bronze.nba_schedule", "bronze.nba_team_game_log"),
    builder="python -m src.odds.odds_api_match",
)

EVENTS_SQL: Final[str] = """
    SELECT event_id,
           arg_max(commence_ts, requested_ts) AS commence_ts,
           arg_max(home_team, requested_ts)   AS home_team,
           arg_max(away_team, requested_ts)   AS away_team,
           count(DISTINCT requested_ts)        AS n_instants
    FROM silver.odds_api_events
    GROUP BY event_id
"""
"""One row per event, described by its last listing (a rescheduled event moves its start)."""

TEAMS_SQL: Final[str] = """
    SELECT team_name, arg_max(team_id, game_date) AS team_id
    FROM bronze.nba_team_game_log GROUP BY team_name
"""


def schedule_sql() -> str:
    """The schedule's matchable games with their New York date and scheduled tip-off (UTC)."""
    digits = ", ".join(f"'{digit}'" for digit in MATCHED_GAME_DIGITS)
    return f"""
        SELECT game_id, game_date_est AS game_date, tipoff_utc, game_status,
               home_team_id, away_team_id
        FROM bronze.nba_schedule
        WHERE substr(game_id, 3, 1) IN ({digits}) AND home_team_id <> 0 AND away_team_id <> 0
    """


def team_ids(names: pd.Series[str], teams: dict[str, int]) -> pd.Series[float]:
    """Each Odds API team name's NBA team id (NaN when the name is not known)."""
    return names.map(lambda name: teams.get(TEAM_NAME_ALIASES.get(str(name), str(name)))).astype(
        "float64"
    )


def _pair(first: pd.Series[float], second: pd.Series[float]) -> pd.Series[str]:
    """An order-free key for two team ids (None when either is missing)."""
    low = pd.concat([first, second], axis=1).min(axis=1)
    high = pd.concat([first, second], axis=1).max(axis=1)
    key = low.astype("Int64").astype(str) + "-" + high.astype("Int64").astype(str)
    return key.where(first.notna() & second.notna())


def _candidates(events: pd.DataFrame, games: pd.DataFrame) -> pd.DataFrame:
    """Every (event, game) pair with the same teams on the same date, or one day apart."""
    same_day = events.merge(games, on=["local_date", "team_pair"], suffixes=("", "_game"))
    same_day["match_tier"], same_day["tier_rank"] = TIER_SAME_DAY, 0
    without = events[~events["event_id"].isin(same_day["event_id"])]
    loose = without.merge(games, on="team_pair", suffixes=("", "_game"))
    apart = (
        (pd.to_datetime(loose["local_date"]) - pd.to_datetime(loose["local_date_game"]))
        .abs()
        .dt.days
    )
    adjacent = loose[apart <= 1].copy()
    adjacent["match_tier"], adjacent["tier_rank"] = TIER_ADJACENT_DAY, 1
    pairs = pd.concat([same_day, adjacent], ignore_index=True)
    pairs["home_away_swapped"] = pairs["home_id"] != pairs["home_team_id"]
    pairs["start_gap_min"] = (
        pairs["commence_ts"] - pairs["tipoff_utc"]
    ).abs().dt.total_seconds() / 60
    return pairs


def match_events(events: pd.DataFrame, games: pd.DataFrame, teams: dict[str, int]) -> pd.DataFrame:
    """One row per event with its game, role, match tier and start-time gap.

    Args:
        events: ``event_id``, ``commence_ts`` (UTC), ``home_team``, ``away_team``,
            ``n_instants``.
        games: the schedule: ``game_id``, ``game_date`` (New York), ``tipoff_utc``,
            ``game_status``, ``home_team_id``, ``away_team_id``.
        teams: NBA team name -> team id.
    """
    events = events.copy()
    events["commence_ts"] = pd.to_datetime(events["commence_ts"], utc=True)
    events["local_date"] = events["commence_ts"].dt.tz_convert(LOCAL_TIME_ZONE).dt.date
    events["home_id"] = team_ids(events["home_team"], teams)
    events["away_id"] = team_ids(events["away_team"], teams)
    events["team_pair"] = _pair(events["home_id"], events["away_id"])

    games = games.copy()
    games["local_date"] = pd.to_datetime(games["game_date"]).dt.date
    games["tipoff_utc"] = pd.to_datetime(games["tipoff_utc"], utc=True)
    games["team_pair"] = _pair(
        games["home_team_id"].astype("float64"), games["away_team_id"].astype("float64")
    )
    pairs = _candidates(events[events["team_pair"].notna()], games)

    # one game per event and one event per game: same-day pairs first, then the closest start,
    # then the orientation the feed and the schedule agree on, then the listings count
    ordered = pairs.sort_values(
        ["tier_rank", "start_gap_min", "home_away_swapped", "n_instants", "event_id", "game_id"],
        ascending=[True, True, True, False, True, True],
    )
    assigned: dict[str, dict[str, Any]] = {}
    taken: set[str] = set()
    for pair in _records(ordered):
        if pair["event_id"] in assigned or pair["game_id"] in taken:
            continue
        assigned[str(pair["event_id"])] = pair
        taken.add(str(pair["game_id"]))
    nearest = {
        str(pair["event_id"]): pair for pair in _records(ordered.drop_duplicates("event_id"))
    }
    return pd.DataFrame([_event_row(event, assigned, nearest) for event in _records(events)])


def _records(frame: pd.DataFrame) -> list[dict[str, Any]]:
    """The frame's rows as dicts keyed by column name."""
    return cast(list[dict[str, Any]], frame.to_dict("records"))


def _event_row(
    event: dict[str, Any], assigned: dict[str, dict[str, Any]], nearest: dict[str, dict[str, Any]]
) -> dict[str, object]:
    event_id = str(event["event_id"])
    row: dict[str, object] = {
        "event_id": event_id,
        "commence_ts": event["commence_ts"],
        "home_team": event["home_team"],
        "away_team": event["away_team"],
        "n_instants": int(event["n_instants"]),
        "game_id": None,
        "tipoff_utc": None,
        "match_tier": None,
        "home_away_swapped": None,
        "start_gap_min": None,
        "role": ROLE_UNMATCHED,
        "reason": None,
    }
    pair = assigned.get(event_id)
    if pair is None and event_id in nearest:
        pair = nearest[event_id]
        row["role"] = ROLE_SECONDARY
    if pair is None:
        unmapped = pd.isna(event["home_id"]) or pd.isna(event["away_id"])
        row["reason"] = REASON_UNMAPPED if unmapped else REASON_NO_GAME
        return row
    if row["role"] == ROLE_UNMATCHED:
        final = int(pair["game_status"]) == SCHEDULE_FINAL_STATUS
        row["role"] = ROLE_PRIMARY if final else ROLE_UNPLAYED
    row.update(
        game_id=pair["game_id"],
        tipoff_utc=pair["tipoff_utc"],
        match_tier=pair["match_tier"],
        home_away_swapped=bool(pair["home_away_swapped"]),
        start_gap_min=float(pair["start_gap_min"]),
    )
    return row


def build_event_games(connection: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    """Match every event and write :data:`TABLE`; returns the matched frame."""
    events = connection.execute(EVENTS_SQL).df()
    games = connection.execute(schedule_sql()).df()
    teams = {str(name): int(team_id) for name, team_id in connection.execute(TEAMS_SQL).fetchall()}
    matched = match_events(events, games, teams)
    connection.register("_event_games", matched)
    try:
        materialize_table(
            connection,
            MATCH_BUILD,
            "SELECT event_id, CAST(game_id AS VARCHAR) AS game_id, role, match_tier, "
            "CAST(home_away_swapped AS BOOLEAN) AS home_away_swapped, "
            "CAST(start_gap_min AS DOUBLE) AS start_gap_min, n_instants, "
            "CAST(commence_ts AS TIMESTAMPTZ) AS commence_ts, "
            "CAST(tipoff_utc AS TIMESTAMPTZ) AS tipoff_utc, home_team, away_team, reason "
            "FROM _event_games ORDER BY event_id",
        )
    finally:
        connection.unregister("_event_games")
    return matched


def main(argv: Sequence[str] | None = None) -> int:
    """Match the loaded events to the schedule and print the roles."""
    argparse.ArgumentParser(description="Match Odds API events to NBA games").parse_args(argv)
    with connect() as connection:
        matched = build_event_games(connection)
    print(matched.groupby(["role", "match_tier"], dropna=False).size().to_string())
    return 0


if __name__ == "__main__":
    sys.exit(main())
