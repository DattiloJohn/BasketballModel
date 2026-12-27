"""Load the saved per-game detail (:mod:`src.nba.fetch_game_detail`) into bronze, and the stints.

One season at a time, each in one transaction (``atomic_build``): the season's games are
replaced in every table, so a rerun after more files arrive is safe.

* ``bronze.nba_pbp``: every play (:func:`src.nba.game_detail_parse.pbp_frame`).
* ``bronze.nba_rotation``: every player stint on the floor.
* ``bronze.nba_game_summary``, ``bronze.nba_officials``, ``bronze.nba_period_scores``.
* ``silver.stints``: ten-player stints (:func:`src.features.stints.game_stints`), with
  ``reconciled`` per game. Quality gate: at least :data:`MIN_RECONCILED` of the season's saved
  games have stints with five players a side whose points add up to the final score in
  ``silver.games`` (a saved game without stints counts against it). The ingest log records the
  share of played games saved.

These are post-game facts: nothing here is read before tip-off, and every feature built on them
reads earlier games only (README §4).
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Callable, Collection
from pathlib import Path
from typing import Final

import duckdb
import pandas as pd

from src.core.config import get_logger
from src.features.stints import game_stints
from src.nba.fetch_game_detail import RAW_ROOT, raw_path, read_payload
from src.nba.game_detail_parse import pbp_frame, rotation_frame, summary_frames
from src.warehouse.warehouse import connect
from src.warehouse.warehouse_meta import (
    TableBuild,
    atomic_build,
    read_build_state,
    record_build,
    record_ingest,
    source_fingerprint,
)

logger = get_logger(__name__)

BUILDER: Final[str] = "python -m src.nba.load_game_detail"
SOURCES: Final[tuple[str, ...]] = (
    "src/nba/load_game_detail.py", "src/nba/game_detail_parse.py", "src/features/stints.py",
)  # fmt: skip
BRONZE_TABLES: Final[tuple[str, ...]] = (
    "bronze.nba_pbp", "bronze.nba_rotation", "bronze.nba_game_summary", "bronze.nba_officials",
    "bronze.nba_period_scores",
)  # fmt: skip
STINTS_TABLE: Final[str] = "silver.stints"
MIN_RECONCILED: Final[float] = 0.98


class ReconciliationError(ValueError):
    """Too few of a season's games have stints that add up."""


def season_frames(
    root: Path, season: int, game_ids: list[str]
) -> tuple[dict[str, pd.DataFrame], list[str]]:
    """Every table's rows for the season's games with all three responses saved, and those ids."""
    parts: dict[str, list[pd.DataFrame]] = {t: [] for t in (*BRONZE_TABLES, STINTS_TABLE)}
    saved = []
    for game_id in game_ids:
        paths = {e: raw_path(root, season, game_id, e) for e in ("pbp", "rotation", "summary")}
        if not all(path.exists() for path in paths.values()):
            continue
        saved.append(game_id)
        pbp = pbp_frame(_payload(paths["pbp"]), game_id)
        rotation = rotation_frame(_payload(paths["rotation"]))
        summary = summary_frames(_payload(paths["summary"]), game_id)
        parts["bronze.nba_pbp"].append(pbp)
        parts["bronze.nba_rotation"].append(rotation)
        parts["bronze.nba_game_summary"].append(summary["game"])
        parts["bronze.nba_officials"].append(summary["officials"])
        parts["bronze.nba_period_scores"].append(summary["periods"])
        parts[STINTS_TABLE].append(game_stints(rotation, pbp))
    frames = {
        table: pd.concat([f for f in frames if not f.empty], ignore_index=True).assign(season=season)
        if any(not f.empty for f in frames) else pd.DataFrame()
        for table, frames in parts.items()
    }  # fmt: skip
    return frames, saved


def _payload(path: Path) -> dict[str, object]:
    payload = read_payload(path)
    return payload if isinstance(payload, dict) else {}


def reconciled_games(
    stints: pd.DataFrame, games: pd.DataFrame, saved: list[str]
) -> pd.Series[bool]:
    """Per saved game, whether its stints have five a side and add up to the final score.

    Scores are matched by team: at a neutral site the rotation's home team can be the one
    ``silver.games`` lists as away (ten games, 2024-25 on). A saved game with no stints (an
    empty response) counts as not reconciled, so it lowers the season's share instead of
    vanishing from it.
    """
    if stints.empty:
        return pd.Series(False, index=pd.Index(saved, name="game_id"))
    sums = stints.groupby("game_id").agg(
        home=("home_pts", "sum"), away=("away_pts", "sum"), team=("home_team_id", "first"),
        five=("home_count", lambda s: bool((s == 5).all())),
        five_away=("away_count", lambda s: bool((s == 5).all())),
    )  # fmt: skip
    scores = games.set_index("game_id")[["home_team_id", "home_score", "away_score"]]
    joined = sums.join(scores, how="inner")
    same = joined["team"] == joined["home_team_id"]
    ok = (
        (joined["home"] == joined["home_score"].where(same, joined["away_score"]))
        & (joined["away"] == joined["away_score"].where(same, joined["home_score"]))
        & joined["five"] & joined["five_away"]
    )  # fmt: skip
    result: pd.Series[bool] = ok.reindex(saved, fill_value=False).astype(bool)
    return result


def _replace_rows(connection: duckdb.DuckDBPyConnection, table: str, frame: pd.DataFrame) -> None:
    """Replace the frame's games in ``table`` (created from the frame's columns if new)."""
    schema = table.split(".")[0]
    connection.execute(f"CREATE SCHEMA IF NOT EXISTS {schema}")
    view = "_" + table.replace(".", "_")
    connection.register(view, frame)
    try:
        connection.execute(f"CREATE TABLE IF NOT EXISTS {table} AS SELECT * FROM {view} LIMIT 0")
        connection.execute(f"DELETE FROM {table} WHERE game_id IN (SELECT game_id FROM {view})")
        columns = ", ".join(f'"{column}"' for column in frame.columns)
        connection.execute(f"INSERT INTO {table} ({columns}) SELECT {columns} FROM {view}")
    finally:
        connection.unregister(view)


@atomic_build
def load_season(connection: duckdb.DuckDBPyConnection, root: Path, season: int) -> int:
    """Load one season's saved games; return the number of games loaded.

    Raises:
        ReconciliationError: If fewer than :data:`MIN_RECONCILED` of the games reconcile (the
            season's tables are then left as they were).
    """
    games = connection.execute(
        "SELECT game_id, home_team_id, home_score, away_score FROM silver.games "
        "WHERE season = ? AND home_score IS NOT NULL ORDER BY game_id", [season],
    ).df()  # fmt: skip
    frames, saved = season_frames(root, season, games["game_id"].tolist())
    stints = frames[STINTS_TABLE]
    if not saved:
        return 0
    reconciled = reconciled_games(stints, games, saved)
    share = float(reconciled.mean())
    if share < MIN_RECONCILED:
        raise ReconciliationError(f"{season}: only {share:.1%} of saved games reconcile")
    frames[STINTS_TABLE] = stints.assign(reconciled=stints["game_id"].map(reconciled).astype(bool))
    coverage = len(saved) / max(len(games), 1)
    for table, frame in frames.items():
        if not frame.empty:
            _replace_rows(connection, table, frame)
    loaded = int(stints["game_id"].nunique())
    record_ingest(
        connection, "nba_stats_api",
        f"game detail {season} ({coverage:.1%} of played games saved, {share:.1%} reconcile)", loaded,
    )  # fmt: skip
    return loaded


def _all_rows_are_current(connection: duckdb.DuckDBPyConnection, loaded: Collection[int]) -> bool:
    """Whether every stored season's stints come from the current code.

    True if this run loaded them all, or if the recorded build already has today's code.
    """
    stored = connection.execute(
        f"SELECT DISTINCT games.season FROM {STINTS_TABLE} JOIN silver.games USING (game_id)"
    ).fetchall()
    recorded = read_build_state(connection).get(STINTS_TABLE)
    return {season for (season,) in stored} <= set(loaded) or (
        recorded is not None and recorded.code_fingerprint == source_fingerprint(SOURCES)
    )


def record_builds(connection: duckdb.DuckDBPyConnection, loaded: Collection[int]) -> None:
    """Record every table's build, given the seasons this run loaded.

    If another season's stints were made by older code, their old record stays, so the freshness
    check keeps asking for a full load. The bronze records are always renewed: their build time
    is what marks the tables built from them stale.
    """
    if not loaded:
        return
    for table in BRONZE_TABLES:
        record_build(
            connection, TableBuild(table=table, layer="bronze", sources=SOURCES, builder=BUILDER)
        )
    if not _all_rows_are_current(connection, loaded):
        logger.warning("other seasons were loaded by older code; run %s for them all", BUILDER)
        return
    record_build(
        connection,
        TableBuild(table=STINTS_TABLE, layer="silver", sources=SOURCES,
                   depends_on=("bronze.nba_pbp", "bronze.nba_rotation", "silver.games"),
                   builder=BUILDER),
    )  # fmt: skip


def saved_seasons(root: Path) -> list[int]:
    """The seasons with a folder of saved responses."""
    return sorted(int(p.name) for p in root.iterdir() if p.is_dir() and p.name.isdigit())


def main(
    argv: list[str] | None = None, opener: Callable[[], duckdb.DuckDBPyConnection] = connect
) -> int:
    """Load the saved seasons into the warehouse (run outside the game-day window)."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--seasons", type=int, nargs="+")
    parser.add_argument("--latest", action="store_true", help="only the newest saved season")
    parser.add_argument("--root", type=Path, default=RAW_ROOT)
    args = parser.parse_args(argv)
    connection = opener()
    loaded, failed = [], []
    try:
        for season in args.seasons or saved_seasons(args.root)[-1 if args.latest else 0 :]:
            try:
                games = load_season(connection, args.root, season)
                print(f"{season}: {games} games")
                if games:
                    loaded.append(season)
            except ReconciliationError as error:
                print(f"{season}: not loaded ({error})")
                failed.append(season)
        record_builds(connection, loaded)
    finally:
        connection.close()
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
