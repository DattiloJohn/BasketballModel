"""What each defence allows to guards, wings and bigs: the opponent-vs-position columns.

A defence that funnels the ball to bigs, or switches everything onto guards, moves a player's
points, rebounds and assists away from his own form. For every played player-game this builder
takes the player's surprise against his own form - his points, rebounds and assists minus his
mean over his previous 20 appearances (``gold.player_game_features``, read before the game) - and
credits it to the defence he faced and his **position bucket** by height:

* ``0`` guard - 77 inches (6'5") or shorter
* ``1`` wing - 78 to 81 inches
* ``2`` big - 82 inches (6'10") or taller

``gold.team_allowed_by_position`` (one row per team-game and bucket, played and upcoming) holds,
for each defence, the season-to-date mean surprise it has allowed to that bucket in its *earlier*
games, shrunk toward 0 by :data:`SHRINK_PLAYER_GAMES` player-games (fixed in advance, not tuned):
``pos_pts_allowed``, ``pos_reb_allowed``, ``pos_ast_allowed`` and ``pos_player_games``. A season
opener has 0. Windows end at ``1 PRECEDING`` (a team never plays twice in a day).

CLI
---
    python -m src.features.position_allowed    # build gold.team_allowed_by_position
"""

from __future__ import annotations

import argparse
import sys
from typing import Final

import duckdb

from src.core.config import get_logger
from src.core.sql_helpers import SqlText, count_rows, fetch_count, table_exists
from src.warehouse.warehouse import connect, game_spine_sql
from src.warehouse.warehouse_meta import (
    QualityRule,
    TableBuild,
    atomic_build,
    enforce_quality_rules,
    materialize_table,
)

logger = get_logger(__name__)

SOURCES: Final[tuple[str, ...]] = (
    "src/features/position_allowed.py",
    "src/warehouse/warehouse.py",
)
BUILDER_COMMAND: Final[str] = "python -m src.features.position_allowed"
TABLE: Final[str] = "gold.team_allowed_by_position"

GUARD_MAX_INCHES: Final[int] = 77
WING_MAX_INCHES: Final[int] = 81
BUCKETS: Final[tuple[int, ...]] = (0, 1, 2)
SHRINK_PLAYER_GAMES: Final[float] = 50.0
"""Player-games of a zero surprise added to every defence's sum, so a value fades in."""
STATS: Final[tuple[str, ...]] = ("pts", "reb", "ast")
MAX_ABS_SURPRISE: Final[float] = 15.0
"""No shrunk season mean comes near this; a larger value is a data error."""


def bucket_sql(height: str) -> SqlText:
    """The position bucket of a height in inches (NULL if unknown)."""
    return (
        f"CASE WHEN {height} IS NULL THEN NULL WHEN {height} <= {GUARD_MAX_INCHES} THEN 0 "
        f"WHEN {height} <= {WING_MAX_INCHES} THEN 1 ELSE 2 END"
    )


def surprises_sql() -> SqlText:
    """One row per (game, defence, bucket): the summed surprise of the players it faced."""
    # ordered sums: a parallel float sum is not bit-identical between builds
    sums = ",\n               ".join(
        f"sum(l.{stat} - p.{stat}_g20 ORDER BY p.player_id) AS {stat}_surprise" for stat in STATS
    )
    return f"""
        SELECT p.game_id, p.opponent_team_id AS team_id, {bucket_sql("p.height_inches")} AS bucket,
               {sums},
               count(*) AS player_games
        FROM gold.player_game_features AS p
        JOIN bronze.nba_player_game_log AS l USING (game_id, player_id)
        WHERE p.played AND p.pts_g20 IS NOT NULL AND p.height_inches IS NOT NULL
        GROUP BY ALL
    """


def position_allowed_sql(spine: SqlText) -> SqlText:
    """``gold.team_allowed_by_position`` for every team-game of ``spine`` and every bucket."""
    frame = (
        "OVER (PARTITION BY s.team_id, s.season, s.bucket ORDER BY s.game_date, s.game_id "
        "ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING)"
    )
    columns = ",\n               ".join(
        f"coalesce(sum(coalesce(g.{stat}_surprise, 0)) {frame}, 0)"
        f" / (coalesce(sum(coalesce(g.player_games, 0)) {frame}, 0) + {SHRINK_PLAYER_GAMES})"
        f" AS pos_{stat}_allowed"
        for stat in STATS
    )
    buckets = ", ".join(f"({bucket})" for bucket in BUCKETS)
    return f"""
        WITH spine AS ({spine}),
        sides AS (
            SELECT game_id, game_date, season, home_team_id AS team_id FROM spine
            UNION ALL
            SELECT game_id, game_date, season, away_team_id FROM spine
        ),
        slots AS (
            SELECT sides.*, b.bucket FROM sides CROSS JOIN (VALUES {buckets}) AS b(bucket)
        ),
        surprises AS ({surprises_sql()})
        SELECT s.game_id, s.team_id, s.game_date, s.season, s.bucket,
               {columns},
               coalesce(sum(coalesce(g.player_games, 0)) {frame}, 0) AS pos_player_games
        FROM slots AS s
        LEFT JOIN surprises AS g
               ON g.game_id = s.game_id AND g.team_id = s.team_id AND g.bucket = s.bucket
        ORDER BY s.team_id, s.game_date, s.game_id, s.bucket
    """


@atomic_build
def build_position_allowed(connection: duckdb.DuckDBPyConnection) -> int:
    """Create ``gold.team_allowed_by_position``, record it and run its quality gates."""
    has_upcoming = table_exists(connection, "silver", "upcoming_games")
    spine = game_spine_sql()
    if not has_upcoming:
        spine = spine.split("UNION ALL")[0]
    build = TableBuild(
        table=TABLE,
        layer="gold",
        sources=SOURCES,
        depends_on=(
            "silver.games",
            "gold.player_game_features",
            "bronze.nba_player_game_log",
            *(("silver.upcoming_games",) if has_upcoming else ()),
        ),
        builder=BUILDER_COMMAND,
    )
    rows = materialize_table(connection, build, position_allowed_sql(spine))
    enforce_quality_rules(connection, TABLE, quality_rules(connection, spine))
    return rows


def quality_rules(connection: duckdb.DuckDBPyConnection, spine: SqlText) -> list[QualityRule]:
    """Six rows per game, values in range, and season openers at zero."""
    spine_games = fetch_count(connection, f"SELECT count(*) FROM ({spine})")
    rows = count_rows(connection, TABLE)
    out_of_range = fetch_count(
        connection,
        f"SELECT count(*) FROM {TABLE} WHERE "
        + " OR ".join(f"abs(pos_{stat}_allowed) > {MAX_ABS_SURPRISE}" for stat in STATS),
    )
    openers = fetch_count(
        connection,
        f"SELECT count(*) FROM (SELECT *, row_number() OVER (PARTITION BY team_id, season, bucket "
        f"ORDER BY game_date, game_id) AS n FROM {TABLE}) WHERE n = 1 AND pos_player_games <> 0",
    )
    return [
        QualityRule(
            check_name="six_rows_per_game",
            passed=rows == 2 * len(BUCKETS) * spine_games,
            detail=f"{rows} rows for {spine_games} games",
        ),
        QualityRule(
            check_name="values_in_range",
            passed=out_of_range == 0,
            detail=f"{out_of_range} rows with a surprise over {MAX_ABS_SURPRISE}",
        ),
        QualityRule(
            check_name="season_opener_has_no_history",
            passed=openers == 0,
            detail=f"{openers} season openers with earlier games counted",
        ),
    ]


def main(argv: list[str] | None = None) -> int:
    """Build ``gold.team_allowed_by_position``."""
    argparse.ArgumentParser(description="Build gold.team_allowed_by_position").parse_args(argv)
    with connect() as connection:
        rows = build_position_allowed(connection)
    print(f"{TABLE}: {rows:,} team-game-buckets")
    return 0


if __name__ == "__main__":
    sys.exit(main())
