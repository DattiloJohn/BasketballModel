"""Load the saved player tracking box scores into ``bronze.nba_player_tracking``.

``BoxScorePlayerTrackV3`` files saved by ``fetch_game_detail --endpoints tracking`` (2013-14 on;
200-ideas report, idea 5). One row per (game, player) with minutes above zero: rebound chances
(offensive, defensive), touches, passes, secondary and free-throw assists, contested and
uncontested field goals, shots defended at the rim, distance and speed. The box score carries no
potential assists, drives or contested rebounds.

The table is rebuilt whole from the saved files, in one transaction. Quality gates, against
``bronze.nba_player_game_log``: nearly every row has a box-score line, and assists agree with it.

These are post-game facts: every feature built on them reads earlier games only (README §4). The
daily update neither fetches nor loads them.

CLI
---
    python -m src.nba.load_tracking    # outside the game-day window
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Final

import duckdb
import pandas as pd

from src.core.config import get_logger
from src.nba.fetch_game_detail import RAW_ROOT, raw_path, read_payload
from src.warehouse.warehouse import connect
from src.warehouse.warehouse_meta import (
    TableBuild,
    atomic_build,
    enforce_quality_rules,
    materialize_frame,
    range_rule,
    record_ingest,
)

logger = get_logger(__name__)

TABLE: Final[str] = "bronze.nba_player_tracking"
BUILDER_COMMAND: Final[str] = "python -m src.nba.load_tracking"
SOURCES: Final[tuple[str, ...]] = ("src/nba/load_tracking.py",)
MIN_BOX_MATCH: Final[float] = 0.995
"""Share of tracking rows that must have a box-score line for the same game and player."""
MIN_ASSIST_AGREEMENT: Final[float] = 0.98
"""Share of matched rows whose assists must equal the box score's."""

STATISTICS: Final[dict[str, str]] = {
    "reboundChancesOffensive": "oreb_chances",
    "reboundChancesDefensive": "dreb_chances",
    "reboundChancesTotal": "reb_chances",
    "touches": "touches",
    "passes": "passes",
    "assists": "assists",
    "secondaryAssists": "secondary_assists",
    "freeThrowAssists": "ft_assists",
    "contestedFieldGoalsMade": "contested_fgm",
    "contestedFieldGoalsAttempted": "contested_fga",
    "uncontestedFieldGoalsMade": "uncontested_fgm",
    "uncontestedFieldGoalsAttempted": "uncontested_fga",
    "defendedAtRimFieldGoalsMade": "rim_dfgm",
    "defendedAtRimFieldGoalsAttempted": "rim_dfga",
    "distance": "distance",
    "speed": "speed",
}
"""API statistic -> column."""


def tracking_minutes(clock: str) -> float:
    """``"36:05"`` -> 36.083; 0 when blank."""
    if not clock:
        return 0.0
    minutes, _, seconds = clock.partition(":")
    return float(minutes) + float(seconds or 0) / 60.0


def tracking_frame(payload: dict[str, Any], game_id: str) -> pd.DataFrame:
    """One row per player who was on the floor; empty for a response without players."""
    box = payload.get("boxScorePlayerTrack") or {}
    rows = [
        {
            "game_id": game_id,
            "team_id": int(team["teamId"]),
            "player_id": int(player["personId"]),
            "minutes": tracking_minutes(player["statistics"]["minutes"]),
            **{column: player["statistics"][name] for name, column in STATISTICS.items()},
        }
        for team in (box.get("homeTeam"), box.get("awayTeam"))
        if team
        for player in team.get("players") or []
    ]
    columns = ["game_id", "team_id", "player_id", "minutes", *STATISTICS.values()]
    frame = pd.DataFrame(rows, columns=columns)
    return frame[frame["minutes"] > 0].reset_index(drop=True)


def saved_frame(root: Path, games: list[tuple[int, str]]) -> pd.DataFrame:
    """Every saved game's rows, in game and player order, with the season."""
    parts = []
    for season, game_id in games:
        path = raw_path(root, season, game_id, "tracking")
        if not path.exists():
            continue
        payload = read_payload(path)
        frame = tracking_frame(payload if isinstance(payload, dict) else {}, game_id)
        if not frame.empty:
            parts.append(frame.assign(season=season))
    if not parts:
        raise FileNotFoundError(f"no tracking responses under {root}")
    stacked = pd.concat(parts, ignore_index=True)
    return stacked.sort_values(["game_id", "player_id"], ignore_index=True)


def box_agreement(connection: duckdb.DuckDBPyConnection) -> tuple[float, float]:
    """(share of rows with a box-score line, share of those whose assists agree)."""
    row = connection.execute(
        f"""
        SELECT count(b.player_id) / count(*),
               count(*) FILTER (WHERE b.ast = t.assists) / nullif(count(b.player_id), 0)
        FROM {TABLE} AS t
        LEFT JOIN bronze.nba_player_game_log AS b USING (game_id, player_id)
        """
    ).fetchone()
    assert row is not None
    return float(row[0]), float(row[1] or 0.0)


@atomic_build
def load_tracking(connection: duckdb.DuckDBPyConnection, root: Path = RAW_ROOT) -> int:
    """Rebuild the table from the saved files of played games; return the rows written."""
    games = connection.execute(
        "SELECT season, game_id FROM silver.games WHERE home_score IS NOT NULL ORDER BY game_id"
    ).fetchall()
    frame = saved_frame(root, [(int(season), str(game_id)) for season, game_id in games])
    build = TableBuild(table=TABLE, layer="bronze", sources=SOURCES, builder=BUILDER_COMMAND)
    rows = materialize_frame(connection, build, frame)
    matched, agreeing = box_agreement(connection)
    enforce_quality_rules(
        connection,
        TABLE,
        [
            range_rule("box_score_match_share", matched, MIN_BOX_MATCH, 1.0),
            range_rule("assist_agreement_share", agreeing, MIN_ASSIST_AGREEMENT, 1.0),
        ],
    )
    record_ingest(
        connection, "nba_stats_api", f"player tracking, {frame['game_id'].nunique()} games", rows
    )
    return rows


def main(argv: list[str] | None = None) -> int:
    """Load every saved tracking response."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", type=Path, default=RAW_ROOT)
    args = parser.parse_args(argv)
    with connect() as connection:
        rows = load_tracking(connection, args.root)
    print(f"{TABLE}: {rows:,} player-games")
    return 0


if __name__ == "__main__":
    sys.exit(main())
