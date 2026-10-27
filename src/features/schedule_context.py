"""Schedule, fatigue and travel entering each game (research report rows 1-19).

One row per team per game (played and upcoming). Almost everything here is known from the
schedule before tip-off: where each game is played, the days between games, the length of a road
trip, the miles and time zones a team crosses, the altitude. Two columns look at results, both
from earlier games only: overtime minutes in the last three games and the team's own home edge
over the two previous seasons.

Where a game is played: the home team's arena for the season (``src.core.arenas``); a neutral-site
game at the venue the schedule names (2023-24 on), in the Orlando bubble for the 2020 restart, and
otherwise (older international games the API does not flag) at the home team's arena. Tip-off
times come from ``bronze.nba_schedule`` where it is loaded; elsewhere 7:30 pm local time is
assumed.

Streaks, game counts and travel reset each season; a team's first game of a season starts from its
home arena.

``gold.team_schedule`` columns:

* fatigue: ``three_in_four``, ``four_in_six``, ``games_last_14_days``, ``road_trip_game``,
  ``home_stand_game``, ``season_game_number``, ``after_long_break``, ``b2b_with_travel``,
  ``ot_minutes_last_3``, ``season_end_stretch``
* travel: ``travel_miles``, ``travel_miles_7d``, ``tz_shift`` (hours, east positive),
  ``body_clock_tip_hour`` (tip-off in the team's home time zone), ``venue_altitude_ft``,
  ``altitude_change_ft``, ``road_trip_cities``, ``home_after_long_trip``, ``team_home_edge``
  (half the gap between home and road margin over the two previous seasons, shrunk toward 0)

CLI
---
    python -m src.features.schedule_context    # build gold.team_schedule
"""

from __future__ import annotations

import argparse
import sys
from datetime import date, datetime
from typing import Any, Final
from zoneinfo import ZoneInfo

import duckdb
import numpy as np
import pandas as pd

from src.core.arenas import NEUTRAL_VENUES, ORLANDO_BUBBLE, Venue, home_arena, miles_between
from src.core.config import get_logger
from src.core.frames import records
from src.core.sql_helpers import table_exists
from src.warehouse.warehouse import (
    BUBBLE_FIRST_DATE,
    BUBBLE_LAST_DATE,
    connect,
    load_game_spine,
)
from src.warehouse.warehouse_meta import (
    QualityRule,
    TableBuild,
    enforce_quality_rules,
    materialize_table,
)

logger = get_logger(__name__)

SOURCES: Final[tuple[str, ...]] = (
    "src/features/schedule_context.py",
    "src/core/arenas.py",
    "src/warehouse/warehouse.py",
)
BUILDER_COMMAND: Final[str] = "python -m src.features.schedule_context"
TABLE: Final[str] = "gold.team_schedule"

SEASON_GAMES: Final[dict[int, int]] = {2011: 66, 2020: 72}
"""Regular-season games per team, where a season was planned shorter than 82 (known before it
started; 2019-20 was planned at 82 and cut short later)."""
REGULAR_SEASON_GAMES: Final[int] = 82
SEASON_END_GAMES: Final[int] = 10
LONG_BREAK_DAYS: Final[int] = 4
LONG_TRIP_GAMES: Final[int] = 3
DEFAULT_LOCAL_TIP: Final[tuple[int, int]] = (19, 30)
HOME_EDGE_SHRINK_GAMES: Final[float] = 82.0
"""Games of 0 home edge added to the two previous seasons' games (about one season)."""

COLUMNS: Final[tuple[str, ...]] = (
    "three_in_four", "four_in_six", "games_last_14_days", "road_trip_game", "home_stand_game",
    "season_game_number", "after_long_break", "b2b_with_travel", "ot_minutes_last_3",
    "season_end_stretch", "travel_miles", "travel_miles_7d", "tz_shift", "body_clock_tip_hour",
    "venue_altitude_ft", "altitude_change_ft", "road_trip_cities", "home_after_long_trip",
    "team_home_edge",
)  # fmt: skip


# ---------------------------------------------------------------------------
# Venues and clocks
# ---------------------------------------------------------------------------
def game_venue(game: dict[str, Any], season: int) -> Venue:
    """Where a game was played (see the module docstring)."""
    home = home_arena(int(game["home_team_id"]), season)
    if not bool(game["neutral_site"]):
        return home
    city = game.get("arena_city")
    if isinstance(city, str) and city in NEUTRAL_VENUES:
        return NEUTRAL_VENUES[city]
    day = pd.Timestamp(game["game_date"]).date()
    if date.fromisoformat(BUBBLE_FIRST_DATE) <= day <= date.fromisoformat(BUBBLE_LAST_DATE):
        return ORLANDO_BUBBLE
    return home


def utc_offset_hours(zone: str, day: date) -> float:
    """The zone's offset from UTC at 7:30 pm local on ``day``, in hours (daylight time included)."""
    local = datetime(day.year, day.month, day.day, *DEFAULT_LOCAL_TIP, tzinfo=ZoneInfo(zone))
    offset = local.utcoffset()
    return offset.total_seconds() / 3600 if offset is not None else 0.0


def tip_hour_in_zone(tipoff_utc: object, venue: Venue, day: date, zone: str) -> float:
    """Tip-off as a decimal hour in ``zone`` (7:30 pm venue time when the time is unknown)."""
    if isinstance(tipoff_utc, pd.Timestamp) and not pd.isna(tipoff_utc):
        stamp = tipoff_utc.tz_localize("UTC") if tipoff_utc.tzinfo is None else tipoff_utc
    else:
        stamp = pd.Timestamp(
            datetime(
                day.year, day.month, day.day, *DEFAULT_LOCAL_TIP, tzinfo=ZoneInfo(venue.time_zone)
            )
        )
    local = stamp.tz_convert(zone)
    return float(local.hour + local.minute / 60)


# ---------------------------------------------------------------------------
# Team-game frame
# ---------------------------------------------------------------------------
def load_games(connection: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    """The game spine with overtimes, tip-off times and the schedule's arena city."""
    spine = load_game_spine(connection)
    overtimes = connection.execute("SELECT game_id, overtimes FROM silver.games").df()
    spine = spine.merge(overtimes, on="game_id", how="left")
    if table_exists(connection, "bronze", "nba_schedule"):
        schedule = connection.execute(
            "SELECT game_id, tipoff_utc, trim(split_part(arena_city, ',', 1)) AS arena_city "
            "FROM bronze.nba_schedule"
        ).df()
        spine = spine.merge(schedule, on="game_id", how="left")
    else:
        spine["tipoff_utc"], spine["arena_city"] = pd.NaT, None
    return spine


def team_rows(games: pd.DataFrame) -> pd.DataFrame:
    """Two rows per game (one per team) with the venue, home flag and opponent."""
    venues = [game_venue(game, int(game["season"])) for game in records(games)]
    games = games.assign(venue=pd.Series(venues, index=games.index, dtype=object))
    sides = []
    for side, team in (("home", "home_team_id"), ("away", "away_team_id")):
        part = games.assign(
            team_id=games[team].astype(int),
            is_home=(side == "home") & ~games["neutral_site"].astype(bool),
            margin=(games["home_score"].astype(float) - games["away_score"].astype(float))
            * (1 if side == "home" else -1),
        )
        sides.append(part)
    rows = pd.concat(sides, ignore_index=True)
    rows["game_date"] = pd.to_datetime(rows["game_date"]).dt.date
    return rows.sort_values(["team_id", "game_date", "game_id"]).reset_index(drop=True)


def _streak_positions(flags: list[bool]) -> list[int]:
    """1-based position in the current run of True values (0 where False)."""
    out, run = [], 0
    for flag in flags:
        run = run + 1 if flag else 0
        out.append(run)
    return out


def _count_in_window(days: list[date], position: int, lookback: int) -> int:
    """Earlier games within ``lookback`` days before ``days[position]`` (the game itself excluded)."""
    today = days[position]
    return sum(1 for day in days[:position] if 0 < (today - day).days <= lookback)


def season_features(group: pd.DataFrame) -> pd.DataFrame:
    """Every column for one team's games in one season, in game order."""
    team, season = int(group["team_id"].iloc[0]), int(group["season"].iloc[0])
    home = home_arena(team, season)
    days: list[date] = group["game_date"].tolist()
    venues: list[Venue] = group["venue"].tolist()
    is_home: list[bool] = group["is_home"].astype(bool).tolist()
    regular = (group["season_type"] == "Regular Season").tolist()
    overtimes = group["overtimes"].fillna(0).astype(float).tolist()
    tipoffs = group["tipoff_utc"].tolist()
    planned = SEASON_GAMES.get(season, REGULAR_SEASON_GAMES)

    road_positions = _streak_positions([not flag for flag in is_home])
    home_positions = _streak_positions(is_home)
    records: list[dict[str, float]] = []
    legs: list[tuple[date, float]] = []
    regular_number = 0
    for i, day in enumerate(days):
        previous_venue = venues[i - 1] if i else home
        gap = (day - days[i - 1]).days if i else None
        miles = miles_between(previous_venue, venues[i])
        legs.append((day, miles))
        regular_number += int(regular[i])
        trip_start = i - road_positions[i] + 1
        previous_trip = road_positions[i - 1] if i else 0
        records.append(
            {
                "three_in_four": float(_count_in_window(days, i, 3) >= 2),
                "four_in_six": float(_count_in_window(days, i, 5) >= 3),
                "games_last_14_days": float(_count_in_window(days, i, 14)),
                "road_trip_game": float(road_positions[i]),
                "home_stand_game": float(home_positions[i]),
                "season_game_number": float(i + 1),
                "after_long_break": float(gap is None or gap >= LONG_BREAK_DAYS),
                "b2b_with_travel": float(gap == 1 and miles > 0),
                "ot_minutes_last_3": float(5 * sum(overtimes[max(0, i - 3) : i])),
                "season_end_stretch": float(
                    regular[i] and regular_number > planned - SEASON_END_GAMES
                ),
                "travel_miles": miles,
                "travel_miles_7d": float(sum(m for d, m in legs if 0 <= (day - d).days < 7)),
                "tz_shift": utc_offset_hours(venues[i].time_zone, day)
                - utc_offset_hours(previous_venue.time_zone, day),
                "body_clock_tip_hour": tip_hour_in_zone(tipoffs[i], venues[i], day, home.time_zone),
                "venue_altitude_ft": venues[i].altitude_ft,
                "altitude_change_ft": venues[i].altitude_ft - previous_venue.altitude_ft,
                "road_trip_cities": float(
                    len({venue.name for venue in venues[trip_start : i + 1]})
                    if road_positions[i]
                    else 0
                ),
                "home_after_long_trip": float(is_home[i] and previous_trip >= LONG_TRIP_GAMES),
            }
        )
    return pd.DataFrame(records, index=group.index)


def home_edges(rows: pd.DataFrame) -> pd.Series[float]:
    """Each row's team home edge, from the two previous seasons' played games.

    Half of (home margin − road margin), shrunk toward 0 by :data:`HOME_EDGE_SHRINK_GAMES`.
    """
    played = rows[rows["played"] & rows["margin"].notna()]
    venue = np.where(played["is_home"], "home", np.where(played["neutral_site"], "neutral", "road"))
    by_season = (
        played.assign(venue=venue)
        .groupby(["team_id", "season", "venue"])["margin"]
        .agg(["sum", "count"])
        .unstack("venue")
    )
    edges: dict[tuple[int, int], float] = {}
    for team, season in rows[["team_id", "season"]].drop_duplicates().itertuples(index=False):
        earlier = [
            (team, season - back) for back in (1, 2) if (team, season - back) in by_season.index
        ]
        if not earlier:
            edges[(team, season)] = 0.0
            continue
        totals = by_season.loc[earlier].sum()
        home_n, road_n = totals.get(("count", "home"), 0), totals.get(("count", "road"), 0)
        if not home_n or not road_n:
            edges[(team, season)] = 0.0
            continue
        gap = totals[("sum", "home")] / home_n - totals[("sum", "road")] / road_n
        games = home_n + road_n
        edges[(team, season)] = float(gap / 2 * games / (games + HOME_EDGE_SHRINK_GAMES))
    return pd.Series(
        [
            edges[(team, season)]
            for team, season in zip(rows["team_id"], rows["season"], strict=True)
        ],
        index=rows.index,
    )


def team_schedule_frame(games: pd.DataFrame) -> pd.DataFrame:
    """``gold.team_schedule`` rows from the game spine (see :func:`load_games`)."""
    rows = team_rows(games)
    features = pd.concat(
        [season_features(group) for _, group in rows.groupby(["team_id", "season"], sort=False)]
    ).loc[rows.index]
    features["team_home_edge"] = home_edges(rows)
    keys = rows[["game_id", "team_id", "game_date", "season"]]
    return pd.concat([keys, features[list(COLUMNS)]], axis=1)


def build_team_schedule(connection: duckdb.DuckDBPyConnection) -> int:
    """Create ``gold.team_schedule``, record it and run its quality gates."""
    games = load_games(connection)
    frame = team_schedule_frame(games)
    has_upcoming = bool((~games["played"]).any())
    build = TableBuild(
        table=TABLE,
        layer="gold",
        sources=SOURCES,
        depends_on=(
            "silver.games",
            "bronze.nba_schedule",
            *(("silver.upcoming_games",) if has_upcoming else ()),
        ),
        builder=BUILDER_COMMAND,
    )
    connection.register("_team_schedule", frame)
    try:
        rows = materialize_table(connection, build, "SELECT * FROM _team_schedule")
    finally:
        connection.unregister("_team_schedule")
    enforce_quality_rules(connection, TABLE, quality_rules(frame, len(games)))
    return rows


def quality_rules(frame: pd.DataFrame, games: int) -> list[QualityRule]:
    """Two rows per game, travel and altitude in range, every value present."""
    miles = frame["travel_miles"]
    return [
        QualityRule(
            check_name="two_rows_per_game",
            passed=len(frame) == 2 * games,
            detail=f"{len(frame)} rows for {games} games",
        ),
        QualityRule(
            check_name="travel_in_range",
            passed=bool(miles.between(0, 6000).all()),
            detail=f"travel_miles in [{miles.min():.0f}, {miles.max():.0f}]",
        ),
        QualityRule(
            check_name="no_missing_values",
            passed=not frame[list(COLUMNS)].isna().any().any(),
            detail=f"{int(frame[list(COLUMNS)].isna().sum().sum())} missing values",
        ),
    ]


def main(argv: list[str] | None = None) -> int:
    """Build ``gold.team_schedule``."""
    argparse.ArgumentParser(description="Build gold.team_schedule").parse_args(argv)
    with connect() as connection:
        rows = build_team_schedule(connection)
    print(f"{TABLE}: {rows:,} team-games")
    return 0


if __name__ == "__main__":
    sys.exit(main())
