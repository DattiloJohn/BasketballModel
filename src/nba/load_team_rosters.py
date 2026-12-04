"""Load the saved team rosters (:mod:`src.nba.fetch_season_detail`) into bronze.

``bronze.nba_team_rosters``: one row per (season, team, player) from ``CommonTeamRoster``, as
the API gives it. For a past season this is the roster at the season's end; for the current one,
the roster on the day it was saved (``saved_at``; refetch with
``fetch_season_detail --only roster --refetch``). It names the players no box score has yet: a
rookie hurt all season (Chet Holmgren in 2022-23) and this season's players before their first
game. :mod:`src.nba.load_injury_reports` matches report names against it. It identifies
players only and is never a feature (README §4).

Quality gate: every season with a saved roster has all 30 teams' rosters, and no row lacks a
player id.

    python -m src.nba.fetch_season_detail --only roster   # 30 requests a season
    python -m src.nba.load_team_rosters
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Callable, Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Final

import duckdb
import pandas as pd

from src.core.config import get_logger
from src.nba.fetch_game_detail import read_payload
from src.nba.fetch_season_detail import RAW_ROOT
from src.nba.stats_api import TEAM_ID_RANGE
from src.research.season_detail_features import result_frame
from src.warehouse.warehouse import connect
from src.warehouse.warehouse_meta import TableBuild, atomic_build, materialize_frame, record_ingest

logger = get_logger(__name__)

TABLE: Final[str] = "bronze.nba_team_rosters"
BUILD: Final[TableBuild] = TableBuild(
    table=TABLE, layer="bronze",
    sources=("src/nba/load_team_rosters.py", "src/nba/fetch_season_detail.py"),
    builder="python -m src.nba.load_team_rosters",
)  # fmt: skip
COLUMNS: Final[tuple[str, ...]] = (
    "season", "team_id", "player_id", "player_name", "position", "experience", "school",
    "saved_at",
)  # fmt: skip
TEAMS: Final[int] = TEAM_ID_RANGE[1] - TEAM_ID_RANGE[0] + 1


class RosterError(ValueError):
    """A season's saved rosters are incomplete or name a player without an id."""


def roster_frame(
    payload: Mapping[str, Any], season: int, team_id: int, saved_at: datetime
) -> pd.DataFrame:
    """One team-season's players from a ``CommonTeamRoster`` response."""
    roster = result_frame(payload, "CommonTeamRoster")
    if roster.empty:
        return pd.DataFrame(columns=list(COLUMNS))
    return pd.DataFrame({
        "season": season, "team_id": team_id,
        "player_id": pd.to_numeric(roster["PLAYER_ID"], errors="coerce").astype("Int64"),
        "player_name": roster["PLAYER"].astype(str),
        "position": roster["POSITION"].astype(str), "experience": roster["EXP"].astype(str),
        "school": roster["SCHOOL"].astype(str), "saved_at": saved_at,
    })[list(COLUMNS)]  # fmt: skip


def season_rosters(folder: Path) -> pd.DataFrame:
    """Every saved roster of one season folder (``roster_<team_id>.json.gz``).

    Raises:
        RosterError: If the folder has rosters but not all 30, or a player has no id.
    """
    season = int(folder.name)
    paths = sorted(folder.glob("roster_*.json.gz"))
    if paths and len(paths) != TEAMS:
        raise RosterError(f"{season}: {len(paths)} of {TEAMS} rosters saved")
    frames = []
    for path in paths:
        team_id = int(path.name.removeprefix("roster_").removesuffix(".json.gz"))
        saved_at = datetime.fromtimestamp(path.stat().st_mtime, tz=UTC)
        payload = read_payload(path)
        frames.append(roster_frame(payload if isinstance(payload, dict) else {}, season,
                                   team_id, saved_at))  # fmt: skip
    frame = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=list(COLUMNS))
    if frame["player_id"].isna().any():
        raise RosterError(f"{season}: {int(frame['player_id'].isna().sum())} players have no id")
    return frame


@atomic_build
def load(connection: duckdb.DuckDBPyConnection, root: Path) -> int:
    """Rebuild the table from every season's saved rosters; return the rows written.

    Raises:
        RosterError: If a season's rosters are incomplete (the table is left as it was).
    """
    folders = sorted(p for p in root.iterdir() if p.is_dir() and p.name.isdigit())
    seasons = [frame for frame in map(season_rosters, folders) if not frame.empty]
    if not seasons:
        raise RosterError(f"no rosters saved under {root}")
    frame = pd.concat(seasons, ignore_index=True).sort_values(
        ["season", "team_id", "player_id"], kind="stable"
    )
    written = materialize_frame(connection, BUILD, frame.reset_index(drop=True))
    record_ingest(connection, "nba_team_rosters",
                  f"{len(seasons)} seasons, {frame['player_id'].nunique()} players", written)  # fmt: skip
    return written


def main(
    argv: list[str] | None = None, opener: Callable[[], duckdb.DuckDBPyConnection] = connect
) -> int:
    """Load the saved rosters (run outside the game-day window)."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", type=Path, default=RAW_ROOT)
    args = parser.parse_args(argv)
    connection = opener()
    try:
        print(f"{TABLE}: {load(connection, args.root)} rows")
    finally:
        connection.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
