"""Standings and motivation entering each game (research report rows 87-92).

One row per team per game (played and upcoming). The standings are the regular season's as of the
morning of the game: every regular-season game played on an earlier date, nothing from that day.
Conferences come from ``src.core.arenas.TEAM_GROUPS``. Ties in the table are not broken (the NBA's
tiebreakers need head-to-head results and division standings); a tied team takes the better rank.

``gold.team_standings`` columns:

* ``conference_rank`` (1 = first), ``games_back_playoffs`` (from the 6th seed; negative = ahead)
* ``games_remaining`` (of the planned regular season)
* ``clinched`` (fewer than 6 other conference teams can still reach the team's wins),
  ``eliminated`` (at least :func:`postseason_spots` other conference teams already have more wins
  than the team can reach: 10 from 2020-21, when the play-in began, 8 before)
* ``tank_mode`` (from February 1 on, one of the league's 5 worst records)
* ``play_in_race`` (from 2020-21: seeded 7-10, or below 10th within 2 games of it)

Playoff and play-in games carry the final regular-season table, with ``games_remaining`` 0.

CLI
---
    python -m src.features.standings    # build gold.team_standings
"""

from __future__ import annotations

import argparse
import sys
from datetime import date
from typing import Any, Final, NamedTuple, cast

import duckdb
import numpy as np
import pandas as pd
from numpy.typing import NDArray

from src.core.arenas import TEAM_GROUPS
from src.core.config import get_logger
from src.core.frames import records
from src.features.schedule_context import REGULAR_SEASON_GAMES, SEASON_GAMES
from src.nba.stats_api import FIRST_PLAY_IN_SEASON
from src.warehouse.warehouse import connect, load_game_spine
from src.warehouse.warehouse_meta import (
    QualityRule,
    TableBuild,
    atomic_build,
    enforce_quality_rules,
    materialize_frame,
)

logger = get_logger(__name__)

SOURCES: Final[tuple[str, ...]] = (
    "src/features/standings.py",
    "src/core/arenas.py",
    "src/warehouse/warehouse.py",
)
BUILDER_COMMAND: Final[str] = "python -m src.features.standings"
TABLE: Final[str] = "gold.team_standings"
DIRECT_PLAYOFF_SEEDS: Final[int] = 6
TANK_TEAMS: Final[int] = 5
PLAY_IN_MARGIN_GAMES: Final[float] = 2.0
COLUMNS: Final[tuple[str, ...]] = (
    "conference_rank", "games_back_playoffs", "games_remaining", "clinched", "eliminated",
    "tank_mode", "play_in_race",
)  # fmt: skip


TEAM_IDS: Final[tuple[int, ...]] = tuple(TEAM_GROUPS)
TEAM_INDEX: Final[dict[int, int]] = {team: position for position, team in enumerate(TEAM_IDS)}
CONFERENCES: Final[NDArray[np.str_]] = np.array([TEAM_GROUPS[team].conference for team in TEAM_IDS])
CONFERENCE_NAMES: Final[tuple[str, ...]] = tuple(dict.fromkeys(CONFERENCES.tolist()))


def postseason_spots(season: int) -> int:
    """Conference teams that reach the postseason: 10 with the play-in, 8 before it."""
    return 10 if season >= FIRST_PLAY_IN_SEASON else 8


class Table(NamedTuple):
    """The league table as arrays, one entry per team (the standings' working form)."""

    conference: NDArray[np.str_]
    wins: NDArray[np.float64]
    losses: NDArray[np.float64]
    games: NDArray[np.float64]
    pct: NDArray[np.float64]
    conference_rank: NDArray[np.float64]
    remaining: NDArray[np.float64]


def table_from_counts(wins: NDArray[np.float64], games: NDArray[np.float64], season: int) -> Table:
    """The table from each team's wins and games played, in :data:`TEAM_IDS` order."""
    pct = np.where(games > 0, wins / np.clip(games, 1, None), 0.5)
    rank = np.empty(len(pct))
    for conference in CONFERENCE_NAMES:
        members = conference == CONFERENCES
        # a tied team takes the better rank: one more than the teams strictly ahead of it
        rank[members] = (pct[members][None, :] > pct[members][:, None]).sum(axis=1) + 1.0
    remaining = np.clip(SEASON_GAMES.get(season, REGULAR_SEASON_GAMES) - games, 0, None)
    return Table(CONFERENCES, wins, games - wins, games, pct, rank, remaining)


def table_on(results: pd.DataFrame, season: int) -> pd.DataFrame:
    """The standings from ``results`` (one row per team-game won or lost): wins, losses, rank."""
    wins, games = np.zeros(len(TEAM_IDS)), np.zeros(len(TEAM_IDS))
    record = results.groupby("team_id")["won"].agg(wins="sum", games="size")
    for team, row in record.iterrows():
        if team in TEAM_INDEX:
            wins[TEAM_INDEX[team]], games[TEAM_INDEX[team]] = row["wins"], row["games"]
    table = table_from_counts(wins, games, season)
    return pd.DataFrame({"team_id": list(TEAM_IDS), **table._asdict()})


def _table_of(frame: pd.DataFrame) -> Table:
    return Table(
        *(
            frame[field].to_numpy(dtype=str if field == "conference" else float)
            for field in Table._fields
        )
    )


def team_values(table: pd.DataFrame, team: int, season: int, day: date) -> dict[str, float]:
    """One team's standings columns from the conference table (:func:`table_on`)."""
    position = int(np.flatnonzero(table["team_id"].to_numpy() == team)[0])
    return table_values(_table_of(table), position, season, day)


def table_values(table: Table, position: int, season: int, day: date) -> dict[str, float]:
    """The standings columns of the team at ``position`` of ``table``."""
    wins, losses = table.wins[position], table.losses[position]
    members = np.flatnonzero(table.conference == table.conference[position])
    others = members[members != position]
    # best record first; tied teams stay in table order (the table's ties are not broken)
    ordered = members[np.argsort(-table.pct[members], kind="stable")]
    sixth, tenth = ordered[DIRECT_PLAYOFF_SEEDS - 1], ordered[9]
    games_back = ((table.wins[sixth] - wins) + (losses - table.losses[sixth])) / 2
    back_of_tenth = ((table.wins[tenth] - wins) + (losses - table.losses[tenth])) / 2
    best_possible = wins + table.remaining[position]
    league_rank = int((table.pct < table.pct[position]).sum()) + 1  # 1 = worst record
    rank = float(table.conference_rank[position])
    can_reach = int(((table.wins[others] + table.remaining[others]) >= wins).sum())
    return {
        "conference_rank": rank,
        "games_back_playoffs": float(games_back),
        "games_remaining": float(table.remaining[position]),
        "clinched": float(can_reach < DIRECT_PLAYOFF_SEEDS) if table.games[position] else 0.0,
        "eliminated": float(
            int((table.wins[others] > best_possible).sum()) >= postseason_spots(season)
        ),
        "tank_mode": float(day >= date(season + 1, 2, 1) and league_rank <= TANK_TEAMS),
        "play_in_race": float(
            season >= FIRST_PLAY_IN_SEASON
            and (7 <= rank <= 10 or (rank > 10 and back_of_tenth <= PLAY_IN_MARGIN_GAMES))
        ),
    }


def _season_rows(games: pd.DataFrame, results: pd.DataFrame, season: int) -> list[dict[str, Any]]:
    """One season's rows: the table is carried forward a day at a time, never rebuilt."""
    results = results.sort_values("game_date", kind="stable")
    result_days = results["game_date"].tolist()
    result_teams = [TEAM_INDEX.get(int(team)) for team in results["team_id"]]
    result_wins = results["won"].astype(bool).tolist()
    wins, played = np.zeros(len(TEAM_IDS)), np.zeros(len(TEAM_IDS))
    cursor = 0
    rows: list[dict[str, Any]] = []
    for key, on_day in games.groupby("game_date"):
        day = cast(date, key)
        while cursor < len(result_days) and result_days[cursor] < day:
            team = result_teams[cursor]
            if team is not None:
                played[team] += 1
                wins[team] += result_wins[cursor]
            cursor += 1
        table = table_from_counts(wins.copy(), played.copy(), season)
        for game in records(on_day):
            for team_id in (int(game["home_team_id"]), int(game["away_team_id"])):
                values = table_values(table, TEAM_INDEX[team_id], season, day)
                if game["season_type"] != "Regular Season":
                    values["games_remaining"] = 0.0
                rows.append(
                    {
                        "game_id": game["game_id"],
                        "team_id": team_id,
                        "game_date": day,
                        "season": season,
                        **values,
                    }
                )
    return rows


def standings_frame(spine: pd.DataFrame) -> pd.DataFrame:
    """``gold.team_standings`` rows for every team-game of the spine."""
    spine = spine.assign(game_date=pd.to_datetime(spine["game_date"]).dt.date)
    regular = spine[spine["played"] & (spine["season_type"] == "Regular Season")]
    results = pd.concat(
        [
            regular.assign(
                team_id=regular["home_team_id"], won=regular["home_score"] > regular["away_score"]
            ),
            regular.assign(
                team_id=regular["away_team_id"], won=regular["away_score"] > regular["home_score"]
            ),
        ]
    )[["season", "game_date", "team_id", "won"]]
    rows: list[dict[str, Any]] = []
    for season in sorted(int(season) for season in spine["season"].unique()):
        rows.extend(
            _season_rows(
                spine[spine["season"] == season], results[results["season"] == season], season
            )
        )
    return pd.DataFrame(rows)


@atomic_build
def build_standings(connection: duckdb.DuckDBPyConnection) -> int:
    """Create ``gold.team_standings``, record it and run its quality gates."""
    spine = load_game_spine(connection)
    frame = standings_frame(spine)
    has_upcoming = bool((~spine["played"]).any())
    build = TableBuild(
        table=TABLE,
        layer="gold",
        sources=SOURCES,
        depends_on=("silver.games", *(("silver.upcoming_games",) if has_upcoming else ())),
        builder=BUILDER_COMMAND,
    )
    rows = materialize_frame(connection, build, frame)
    enforce_quality_rules(connection, TABLE, quality_rules(frame, len(spine)))
    return rows


def quality_rules(frame: pd.DataFrame, games: int) -> list[QualityRule]:
    """Two rows per game, ranks 1-15, never clinched and eliminated at once."""
    both = int((frame["clinched"].astype(bool) & frame["eliminated"].astype(bool)).sum())
    return [
        QualityRule(
            check_name="two_rows_per_game",
            passed=len(frame) == 2 * games,
            detail=f"{len(frame)} rows for {games} games",
        ),
        QualityRule(
            check_name="ranks_in_range",
            passed=bool(frame["conference_rank"].between(1, 15).all()),
            detail=f"ranks {frame['conference_rank'].min()}-{frame['conference_rank'].max()}",
        ),
        QualityRule(
            check_name="never_clinched_and_eliminated", passed=both == 0, detail=f"{both} rows"
        ),
    ]


def main(argv: list[str] | None = None) -> int:
    """Build ``gold.team_standings``."""
    argparse.ArgumentParser(description="Build gold.team_standings").parse_args(argv)
    with connect() as connection:
        rows = build_standings(connection)
    print(f"{TABLE}: {rows:,} team-games")
    return 0


if __name__ == "__main__":
    sys.exit(main())
