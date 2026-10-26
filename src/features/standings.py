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
from typing import Any, Final

import duckdb
import numpy as np
import pandas as pd

from src.core.arenas import TEAM_GROUPS
from src.core.config import get_logger
from src.core.frames import records
from src.features.schedule_context import REGULAR_SEASON_GAMES, SEASON_GAMES
from src.nba.stats_api import FIRST_PLAY_IN_SEASON
from src.warehouse.warehouse import connect, load_game_spine
from src.warehouse.warehouse_meta import (
    QualityRule,
    TableBuild,
    enforce_quality_rules,
    materialize_table,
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


def postseason_spots(season: int) -> int:
    """Conference teams that reach the postseason: 10 with the play-in, 8 before it."""
    return 10 if season >= FIRST_PLAY_IN_SEASON else 8


def table_on(results: pd.DataFrame, season: int) -> pd.DataFrame:
    """The standings from ``results`` (one row per team-game won or lost): wins, losses, rank."""
    teams = pd.DataFrame({"team_id": list(TEAM_GROUPS)})
    record = results.groupby("team_id")["won"].agg(wins="sum", games="size").reset_index()
    table = teams.merge(record, on="team_id", how="left").fillna({"wins": 0, "games": 0})
    table["losses"] = table["games"] - table["wins"]
    table["conference"] = table["team_id"].map(lambda team: TEAM_GROUPS[team].conference)
    table["pct"] = np.where(table["games"] > 0, table["wins"] / table["games"].clip(lower=1), 0.5)
    table["conference_rank"] = table.groupby("conference")["pct"].rank(
        ascending=False, method="min"
    )
    table["remaining"] = (SEASON_GAMES.get(season, REGULAR_SEASON_GAMES) - table["games"]).clip(
        lower=0
    )
    return table


def team_values(table: pd.DataFrame, team: int, season: int, day: date) -> dict[str, float]:
    """One team's standings columns from the conference table."""
    row = table.loc[table["team_id"] == team].iloc[0]
    conference = table[(table["conference"] == row["conference"]) & (table["team_id"] != team)]
    ordered = table[table["conference"] == row["conference"]].sort_values("pct", ascending=False)
    sixth = ordered.iloc[DIRECT_PLAYOFF_SEEDS - 1]
    tenth = ordered.iloc[9]
    games_back = ((sixth["wins"] - row["wins"]) + (row["losses"] - sixth["losses"])) / 2
    back_of_tenth = ((tenth["wins"] - row["wins"]) + (row["losses"] - tenth["losses"])) / 2
    best_possible = row["wins"] + row["remaining"]
    league_rank = (table["pct"] < row["pct"]).sum() + 1  # 1 = worst record
    rank = float(row["conference_rank"])
    return {
        "conference_rank": rank,
        "games_back_playoffs": float(games_back),
        "games_remaining": float(row["remaining"]),
        "clinched": float(
            ((conference["wins"] + conference["remaining"]) >= row["wins"]).sum()
            < DIRECT_PLAYOFF_SEEDS
        )
        if row["games"]
        else 0.0,
        "eliminated": float((conference["wins"] > best_possible).sum() >= postseason_spots(season)),
        "tank_mode": float(day >= date(season + 1, 2, 1) and league_rank <= TANK_TEAMS),
        "play_in_race": float(
            season >= FIRST_PLAY_IN_SEASON
            and (7 <= rank <= 10 or (rank > 10 and back_of_tenth <= PLAY_IN_MARGIN_GAMES))
        ),
    }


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
    for (season, day), games in spine.groupby(["season", "game_date"]):
        season, day = int(season), day
        table = table_on(
            results[(results["season"] == season) & (results["game_date"] < day)], season
        )
        for game in records(games):
            for team in (int(game["home_team_id"]), int(game["away_team_id"])):
                values = team_values(table, team, season, day)
                if game["season_type"] != "Regular Season":
                    values["games_remaining"] = 0.0
                rows.append(
                    {
                        "game_id": game["game_id"],
                        "team_id": team,
                        "game_date": day,
                        "season": season,
                        **values,
                    }
                )
    return pd.DataFrame(rows)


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
    connection.register("_standings", frame)
    try:
        rows = materialize_table(connection, build, "SELECT * FROM _standings")
    finally:
        connection.unregister("_standings")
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
