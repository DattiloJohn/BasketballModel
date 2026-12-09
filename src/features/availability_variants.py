"""Who takes a missing player's minutes (200-ideas 34 and 35), from the whole player pool.

``gold.team_availability`` counts a missing rotation player at his full value above replacement
level. Two alternatives, both from the pool of :func:`~src.features.player_availability.rotation_ctes`
with no minutes floor (every player who appeared for the team in the last 30 days, with his
expected minutes and Game Score rating from earlier appearances; available as in
``gold.team_availability``):

* ``net_missing_strength`` (idea 34,
  :func:`~src.research.availability.replacement_aware_missing`): Σ over missing rotation players
  of expected minutes / 48 × (his rating − the rating of the available players outside the
  rotation, minutes-weighted), the players who take his minutes; replacement level if there are
  none.
* ``projected_strength`` (idea 35, :func:`~src.research.availability.redistribute_minutes`): the
  available players' expected minutes scaled up to 240 (none above 42), then Σ projected minutes
  / 48 × (rating − replacement).

Registered 2026-12-04 before scoring (families ``replacement_missing`` and ``projected_minutes``).
Both read who appeared among the rotation, which the backtest flatters (report §M14); a bench
player (under 15 expected minutes) always counts as available, since his appearance depends on
garbage time and so on the result (report §M17). A family that meets the
adoption rule therefore counts only after it is also rescored on 2021-2025 with the injury
report's live rule (:mod:`src.analysis.injury_rescoring`, through ``rotation_ctes``'s
``absences``).

``gold.team_availability_variants``: one row per team-game, played and upcoming (empty where the
team has no pool).

CLI
---
    python -m src.features.availability_variants    # build gold.team_availability_variants
"""

from __future__ import annotations

import argparse
import sys
from typing import Final

import duckdb
import pandas as pd

from src.core.config import get_logger
from src.core.sql_helpers import SqlText, table_exists
from src.features import team_rapm
from src.features.player_availability import ABSENCES, rotation_rows_sql
from src.research.availability import (
    projected_strength,
    redistribute_minutes,
    replacement_aware_missing,
)
from src.warehouse.warehouse import connect, game_spine_sql
from src.warehouse.warehouse_meta import (
    QualityRule,
    TableBuild,
    atomic_build,
    enforce_quality_rules,
    materialize_frame,
)

logger = get_logger(__name__)

TABLE: Final[str] = "gold.team_availability_variants"
SOURCES: Final[tuple[str, ...]] = (
    "src/features/availability_variants.py",
    "src/features/player_availability.py",
    "src/features/team_rapm.py",
    "src/research/availability.py",
    "src/warehouse/warehouse.py",
)
BUILDER_COMMAND: Final[str] = "python -m src.features.availability_variants"
COLUMNS: Final[tuple[str, ...]] = ("net_missing_strength", "projected_strength")
KEYS: Final[list[str]] = ["game_id", "team_id"]
MAX_ABS_STRENGTH: Final[float] = 60.0


def pool_rows_sql(spine: SqlText, with_injuries: bool, absences: str = ABSENCES) -> SqlText:
    """Every pool player of every team-game of ``spine`` (no minutes floor).

    A played game reads the appearance of rotation players only; every bench player counts as
    available, as in an upcoming game (``bench_appearance=False``).
    """
    return rotation_rows_sql(spine, with_injuries, absences, min_minutes=0.0,
                             bench_appearance=False)  # fmt: skip


def availability_variants_frame(pool: pd.DataFrame, team_games: pd.DataFrame) -> pd.DataFrame:
    """One row per team-game of ``team_games`` with :data:`COLUMNS` (empty without a pool).

    ``pool``: :func:`pool_rows_sql` rows (``exp_min``, ``rating``, ``available``).
    """
    rows = pool.sort_values([*KEYS, "player_id"], kind="stable").reset_index(drop=True)
    net = replacement_aware_missing(rows)
    projected = projected_strength(redistribute_minutes(rows))
    out = team_games.merge(net, on=KEYS, how="left").merge(projected, on=KEYS, how="left")
    keys = [*KEYS, "game_date", "season"]
    return (
        out[[*keys, *COLUMNS]]
        .sort_values(["team_id", "game_date", "game_id"])
        .reset_index(drop=True)
    )


def quality_rules(frame: pd.DataFrame, team_games: pd.DataFrame) -> list[QualityRule]:
    """One row per team-game, most played team-games from 2011-12 rated, plausible values."""
    played = team_games.loc[team_games["played"] & (team_games["season"] >= 2011), KEYS]
    rated = float(frame.merge(played, on=KEYS)["projected_strength"].notna().mean())
    largest = float(frame[list(COLUMNS)].abs().max().max())
    return [
        QualityRule(
            check_name="one_row_per_team_game",
            passed=len(frame) == len(team_games) and not frame.duplicated(KEYS).any(),
            detail=f"{len(frame)} rows for {len(team_games)} team-games",
        ),
        QualityRule(
            check_name="rated_from_2011",
            passed=rated >= 0.95,
            detail=f"{rated:.3f} of played team-games from 2011-12 have a projected strength",
        ),
        QualityRule(
            check_name="plausible_strength",
            passed=largest < MAX_ABS_STRENGTH,
            detail=f"largest |value| {largest:.1f}",
        ),
    ]


@atomic_build
def build_availability_variants(connection: duckdb.DuckDBPyConnection) -> int:
    """Create ``gold.team_availability_variants``, record it and run its quality gates."""
    has_upcoming = table_exists(connection, "silver", "upcoming_games")
    spine = game_spine_sql()
    if not has_upcoming:
        spine = spine.split("UNION ALL")[0]
    with_injuries = has_upcoming and table_exists(connection, "silver", "injury_absences")
    team_games = connection.execute(team_rapm.team_games_sql(spine)).df()
    pool = connection.execute(pool_rows_sql(spine, with_injuries)).df()
    logger.info("pool: %s player rows", len(pool))
    frame = availability_variants_frame(pool, team_games.drop(columns="played"))
    build = TableBuild(
        table=TABLE,
        layer="gold",
        sources=SOURCES,
        depends_on=(
            "silver.games",
            "bronze.nba_player_game_log",
            *(("silver.upcoming_games",) if has_upcoming else ()),
            *(("silver.injury_absences",) if with_injuries else ()),
        ),
        builder=BUILDER_COMMAND,
    )
    rows = materialize_frame(connection, build, frame)
    enforce_quality_rules(connection, TABLE, quality_rules(frame, team_games))
    return rows


def main(argv: list[str] | None = None) -> int:
    """Build ``gold.team_availability_variants``."""
    argparse.ArgumentParser(description="Build gold.team_availability_variants").parse_args(argv)
    with connect() as connection:
        rows = build_availability_variants(connection)
    print(f"{TABLE}: {rows:,} team-games")
    return 0


if __name__ == "__main__":
    sys.exit(main())
