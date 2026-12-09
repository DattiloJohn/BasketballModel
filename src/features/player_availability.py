"""Player availability: the minutes-weighted strength of the rotation players each team has tonight.

Team results (Elo, net rating) cannot see that a star sits out tonight; the market can. This
builder measures it from the player game logs, in the way BaseballModel's lineup features use the
posted lineup:

* **Who plays** — the players who appeared in the game (``bronze.nba_player_game_log``). That is
  known at tip-off (the injury report, then the starting lineups), before the close
  (README §4). It is the one same-game fact used, and only as a yes/no per player.
* **How good and how much** — only from the player's earlier appearances: his expected minutes
  (:data:`MINUTES_APPEARANCES` previous appearances) and his rating (Hollinger Game Score per 36
  minutes over his previous :data:`RATING_APPEARANCES` appearances, any team, shrunk toward
  :data:`REPLACEMENT_GAME_SCORE` with :data:`SHRINK_MINUTES` minutes of prior). Tonight's
  minutes and box score never enter.
* **The team's pool** — players whose latest appearance before tonight was for this team, in this
  season, within :data:`POOL_DAYS` days. A player traded away leaves the old pool once he plays
  for his new team; a long absence (over :data:`POOL_DAYS` days) drops out, by which time Elo and
  the net ratings have absorbed it.
* **The rotation** — pool players expected to play at least :data:`ROTATION_MINUTES` minutes.
  Only they count as missing: a deep-bench player's appearance depends on garbage time, which
  depends on the score, so counting it would leak the result.

``gold.team_availability`` columns (one row per team per game, played and upcoming):

* ``rotation_size``: rotation players in the pool
* ``available_strength``: Σ over available rotation players of expected minutes / 48 × (rating −
  replacement) — game score above replacement the available rotation brings
* ``missing_strength``: the same sum over rotation players who did not appear
* ``missing_minutes``: their expected minutes
* ``missing_players``: their count

An upcoming game's appearances are not known yet. The injury report stands in for them
(``silver.injury_absences``, from :mod:`src.espn.injury_report`): a rotation player expected to
miss the game (ESPN ``Out``, or out or doubtful for that game) counts as not appearing, exactly as
in training; everyone else, questionable and probable included, counts as available. Without an
injury report every pool player counts as available.

CLI
---
    python -m src.features.player_availability    # build gold.team_availability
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
    "src/features/player_availability.py",
    "src/warehouse/warehouse.py",
)
BUILDER_COMMAND: Final[str] = "python -m src.features.player_availability"
TABLE: Final[str] = "gold.team_availability"

RATING_APPEARANCES: Final[int] = 82
"""Appearances in the rating window (about a season), across teams and seasons."""
MINUTES_APPEARANCES: Final[int] = 10
"""Appearances in the expected-minutes window."""
REPLACEMENT_GAME_SCORE: Final[float] = 8.0
"""Game Score per 36 minutes of a replacement player: about the 20th percentile of players with
500+ minutes in a season, 2011-2018 (10th 7.2, 20th 8.3, median 10.8)."""
SHRINK_MINUTES: Final[float] = 500.0
"""Minutes of replacement-level play added to every rating, so a newcomer starts near
replacement and earns his rating."""
POOL_DAYS: Final[int] = 30
"""A player belongs to a team's pool if his latest appearance was for it within this many days."""
ROTATION_MINUTES: Final[float] = 15.0
"""Expected minutes that make a pool player part of the rotation (about the 25th percentile of
regulars' minutes per appearance)."""
GAME_SCORE_SQL: Final[SqlText] = (
    "(pts + 0.4 * fgm - 0.7 * fga - 0.4 * (fta - ftm) + 0.7 * oreb + 0.3 * dreb + stl"
    " + 0.7 * ast + 0.7 * blk - 0.4 * pf - tov)"
)
"""Hollinger's Game Score of one player-game."""


def player_state_sql() -> SqlText:
    """One row per appearance in a played game, with the player's state *after* it.

    ``exp_min_after`` and ``rating_after`` include the appearance itself; a game reads them from
    the player's latest appearance *before* its date, so it sees only earlier games.
    """
    order = "PARTITION BY player_id ORDER BY game_date, game_id"
    return f"""
        WITH appearances AS (
            SELECT p.player_id, p.team_id, p.game_id, g.game_date, g.season, p.min,
                   {GAME_SCORE_SQL} AS game_score
            FROM bronze.nba_player_game_log AS p
            JOIN silver.games AS g USING (game_id)
        )
        SELECT player_id, team_id, game_id, game_date, season,
               avg(min) OVER ({order} ROWS BETWEEN {MINUTES_APPEARANCES - 1} PRECEDING
                                     AND CURRENT ROW)                      AS exp_min_after,
               36.0 * (sum(game_score) OVER ({order} ROWS BETWEEN {RATING_APPEARANCES - 1}
                                                    PRECEDING AND CURRENT ROW)
                       + {SHRINK_MINUTES} * {REPLACEMENT_GAME_SCORE} / 36.0)
                    / (sum(min) OVER ({order} ROWS BETWEEN {RATING_APPEARANCES - 1}
                                             PRECEDING AND CURRENT ROW)
                       + {SHRINK_MINUTES})                                 AS rating_after
        FROM appearances
    """


ABSENCES: Final[str] = "silver.injury_absences"
"""Where an upcoming game's ruled-out players are read (``game_id``, ``team_id``, ``player_id``)."""


def _upcoming_available_sql(with_injuries: bool, absences: str = ABSENCES) -> SqlText:
    if not with_injuries:
        return "TRUE"
    return f"""NOT EXISTS (
                       SELECT 1 FROM {absences} AS i
                       WHERE i.game_id = lt.game_id AND i.team_id = lt.team_id
                         AND i.player_id = lt.player_id
                   )"""


def rotation_ctes(
    spine: SqlText,
    with_injuries: bool = False,
    absences: str = ABSENCES,
    min_minutes: float = ROTATION_MINUTES,
    bench_appearance: bool = True,
) -> SqlText:
    """The CTEs up to ``rotation`` (shared by the availability and roster-detail tables).

    ``rotation`` has one row per (team-game, rotation player) with his expected minutes, rating,
    ``value`` and whether he is ``available``. A played game's availability is who appeared; an
    upcoming game's is everyone but the players ``silver.injury_absences`` rules out
    (``with_injuries``), or everyone. ``absences`` names the relation of ruled-out players
    (another one only for research: the archived report's, in
    :mod:`src.analysis.injury_rescoring`). ``min_minutes`` is the expected minutes that make a
    pool player part of ``rotation`` (0: the whole pool, for
    :mod:`src.features.availability_variants`). Whether a player *below* the rotation line
    appeared depends on garbage time, so on the result: with ``bench_appearance`` False a played
    game counts every such player as available (as an upcoming game does, minus the report's
    ruled-out players), and only a rotation player's appearance is read.
    """
    appeared = "EXISTS" if bench_appearance else f"lt.exp_min < {ROTATION_MINUTES} OR EXISTS"
    return f"""
        spine AS ({spine}),
        team_games AS (
            SELECT game_id, game_date, season, home_team_id AS team_id, played FROM spine
            UNION ALL
            SELECT game_id, game_date, season, away_team_id, played FROM spine
        ),
        state AS ({player_state_sql()}),
        candidates AS (
            SELECT DISTINCT tg.game_id, tg.team_id, tg.game_date, tg.played, s.player_id
            FROM team_games AS tg
            JOIN state AS s
              ON s.team_id = tg.team_id AND s.season = tg.season
             AND s.game_date < tg.game_date
             AND s.game_date >= tg.game_date - INTERVAL {POOL_DAYS} DAY
        ),
        latest AS (
            SELECT c.*, l.team_id AS last_team_id, l.exp_min_after AS exp_min,
                   l.rating_after AS rating
            FROM candidates AS c
            ASOF JOIN state AS l ON l.player_id = c.player_id AND c.game_date > l.game_date
        ),
        rotation AS (
            SELECT lt.*,
                   CASE WHEN lt.played THEN {appeared} (
                       SELECT 1 FROM bronze.nba_player_game_log AS p
                       WHERE p.game_id = lt.game_id AND p.team_id = lt.team_id
                         AND p.player_id = lt.player_id
                   ) ELSE {_upcoming_available_sql(with_injuries, absences)} END AS available,
                   lt.exp_min / 48.0 * (lt.rating - {REPLACEMENT_GAME_SCORE}) AS value
            FROM latest AS lt
            WHERE lt.last_team_id = lt.team_id AND lt.exp_min >= {min_minutes}
        )
    """


def rotation_rows_sql(
    spine: SqlText,
    with_injuries: bool = False,
    absences: str = ABSENCES,
    min_minutes: float = ROTATION_MINUTES,
    bench_appearance: bool = True,
) -> SqlText:
    """One row per (team-game, rotation player) (see :func:`rotation_ctes` for the options)."""
    return f"""
        WITH {rotation_ctes(spine, with_injuries, absences, min_minutes, bench_appearance)}
        SELECT game_id, team_id, game_date, played, player_id, exp_min, rating, value, available
        FROM rotation
    """


def team_availability_sql(spine: SqlText, with_injuries: bool = False) -> SqlText:
    """``gold.team_availability`` for every team-game of ``spine`` (played and upcoming)."""
    return f"""
        WITH {rotation_ctes(spine, with_injuries)},
        totals AS (
            SELECT game_id, team_id,
                   count(*)                                          AS rotation_size,
                   -- ordered sums: a parallel float sum is not bit-identical between builds
                   sum(value ORDER BY player_id) FILTER (WHERE available) AS available_strength,
                   coalesce(sum(value ORDER BY player_id) FILTER (WHERE NOT available), 0)
                                                                     AS missing_strength,
                   coalesce(sum(exp_min ORDER BY player_id) FILTER (WHERE NOT available), 0)
                                                                     AS missing_minutes,
                   count(*) FILTER (WHERE NOT available)             AS missing_players
            FROM rotation GROUP BY game_id, team_id
        )
        SELECT tg.game_id, tg.team_id, tg.game_date, tg.season,
               coalesce(t.rotation_size, 0)   AS rotation_size,
               t.available_strength,
               t.missing_strength,
               t.missing_minutes,
               t.missing_players
        FROM team_games AS tg
        LEFT JOIN totals AS t USING (game_id, team_id)
        ORDER BY tg.team_id, tg.game_date, tg.game_id
    """


@atomic_build
def build_team_availability(connection: duckdb.DuckDBPyConnection) -> int:
    """Create ``gold.team_availability``, record it and run its quality gates."""
    has_upcoming = fetch_count(
        connection,
        "SELECT count(*) FROM information_schema.tables "
        "WHERE table_schema = 'silver' AND table_name = 'upcoming_games'",
    )
    spine = game_spine_sql()
    if not has_upcoming:
        spine = spine.split("UNION ALL")[0]
    with_injuries = bool(has_upcoming) and table_exists(connection, "silver", "injury_absences")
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
    rows = materialize_table(connection, build, team_availability_sql(spine, with_injuries))
    enforce_quality_rules(connection, TABLE, quality_rules(connection, spine, with_injuries))
    return rows


def quality_rules(
    connection: duckdb.DuckDBPyConnection, spine: SqlText, with_injuries: bool = False
) -> list[QualityRule]:
    """Two rows per game, a rotation for most games, and upcoming absences only from the report."""
    spine_games = fetch_count(connection, f"SELECT count(*) FROM ({spine})")
    rows = count_rows(connection, TABLE)
    played_rows = fetch_count(
        connection,
        f"SELECT count(*) FROM {TABLE} WHERE game_id IN (SELECT game_id FROM silver.games)",
    )
    with_rotation = fetch_count(
        connection,
        f"SELECT count(*) FROM {TABLE} WHERE rotation_size > 0 "
        "AND game_id IN (SELECT game_id FROM silver.games)",
    )
    reported = (
        "(SELECT count(DISTINCT player_id) FROM silver.injury_absences i "
        "WHERE i.game_id = t.game_id AND i.team_id = t.team_id)"
        if with_injuries
        else "0"
    )
    upcoming_missing = fetch_count(
        connection,
        f"SELECT count(*) FROM {TABLE} t WHERE t.missing_players > {reported} "
        "AND t.game_id NOT IN (SELECT game_id FROM silver.games)",
    )
    share = with_rotation / played_rows if played_rows else 0.0
    return [
        QualityRule(
            check_name="two_rows_per_game",
            passed=rows == 2 * spine_games,
            detail=f"{rows} team rows for {spine_games} games",
        ),
        QualityRule(
            check_name="rotation_known_for_most_games",
            passed=share >= MIN_ROTATION_SHARE,
            detail=f"{share:.3f} of played team-games have a rotation (season openers do not)",
        ),
        QualityRule(
            check_name="upcoming_absences_only_from_the_injury_report",
            passed=upcoming_missing == 0,
            detail=f"{upcoming_missing} upcoming team-games missing more players than reported",
        ),
    ]


MIN_ROTATION_SHARE: Final[float] = 0.98
"""Share of played team-games that must have a rotation: all but the season openers (1 of 82)."""


def main(argv: list[str] | None = None) -> int:
    """Build ``gold.team_availability``."""
    argparse.ArgumentParser(description="Build gold.team_availability").parse_args(argv)
    with connect() as connection:
        rows = build_team_availability(connection)
    print(f"{TABLE}: {rows:,} team-games")
    return 0


if __name__ == "__main__":
    sys.exit(main())
