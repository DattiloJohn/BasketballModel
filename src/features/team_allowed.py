"""What a team's defence allows: the opponent's rebounds, assists, threes and free throws per 100.

Player props ride on the opponent. ``gold.team_form`` already holds the defence's points allowed
(``def_rating``) and its four factors; this table adds the counts a rebound or assist prop reads:
how many rebounds, offensive rebounds, assists, three-point attempts and free-throw attempts the
team's opponents took per 100 possessions, and how many missed shots there were to rebound.

One row per team per game (played and upcoming). Every value comes from the team's earlier games:
window frames end at ``1 PRECEDING``, season windows reset each season, and a team never plays
twice in a day, so ordering by date then ``game_id`` is the order played.

``gold.team_allowed`` columns (all pre-game), each over the season to date and, with the suffix
``_r15``, over the previous :data:`RECENT_GAMES` games:

* ``opp_reb_per100``, ``opp_oreb_per100``, ``opp_ast_per100``, ``opp_fg3a_per100``,
  ``opp_fta_per100``: what opponents took against this team, per 100 possessions
* ``opp_ast_rate``: the share of opponents' made field goals that were assisted
* ``rebound_chances_per100``: missed shots by both teams per 100 possessions

CLI
---
    python -m src.features.team_allowed    # build gold.team_allowed
"""

from __future__ import annotations

import argparse
import sys
from typing import Final

import duckdb

from src.core.config import get_logger
from src.core.sql_helpers import SqlText, count_rows, fetch_count
from src.warehouse.warehouse import connect, game_spine_sql
from src.warehouse.warehouse_meta import (
    QualityRule,
    TableBuild,
    atomic_build,
    enforce_quality_rules,
    materialize_table,
)

logger = get_logger(__name__)

SOURCES: Final[tuple[str, ...]] = ("src/features/team_allowed.py", "src/warehouse/warehouse.py")
BUILDER_COMMAND: Final[str] = "python -m src.features.team_allowed"
TABLE: Final[str] = "gold.team_allowed"

RECENT_GAMES: Final[int] = 15
"""Games in the recent window."""
RATE_STATS: Final[tuple[str, ...]] = ("reb", "oreb", "ast", "fg3a", "fta")
"""Opponent counts reported per 100 possessions."""
SEASON_FRAME: Final[SqlText] = "ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING"
RECENT_FRAME: Final[SqlText] = f"ROWS BETWEEN {RECENT_GAMES} PRECEDING AND 1 PRECEDING"
MAX_PER_100: Final[float] = 150.0
"""No allowed count per 100 possessions comes near this; a larger value is a data error."""


def team_rows_sql(spine: SqlText) -> SqlText:
    """Two rows per spine game (one per team) with the played game's counts, NULL if unplayed."""
    return f"""
        WITH spine AS ({spine}),
        sides AS (
            SELECT game_id, game_date, season, home_team_id AS team_id, played FROM spine
            UNION ALL
            SELECT game_id, game_date, season, away_team_id, played FROM spine
        )
        SELECT s.game_id, s.game_date, s.season, s.team_id, s.played,
               (tg.fga - tg.oreb + tg.tov + 0.44 * tg.fta
                + tg.opp_fga - tg.opp_oreb + tg.opp_tov + 0.44 * tg.opp_fta) / 2.0 AS poss,
               tg.opp_reb, tg.opp_oreb, tg.opp_ast, tg.opp_fg3a, tg.opp_fta, tg.opp_fgm,
               (tg.fga - tg.fgm) + (tg.opp_fga - tg.opp_fgm) AS missed_shots
        FROM sides AS s
        LEFT JOIN silver.team_game AS tg
               ON tg.game_id = s.game_id AND tg.team_id = s.team_id AND s.played
    """


def _sum(column: str, frame: SqlText) -> SqlText:
    return f"sum({column}) OVER (PARTITION BY team_id, season ORDER BY game_date, game_id {frame})"


def _window_columns() -> SqlText:
    """The season and recent sums of every count and of possessions."""
    columns: list[str] = []
    for suffix, frame in (("s", SEASON_FRAME), ("r", RECENT_FRAME)):
        for name in ("poss", "opp_fgm", "missed_shots", *(f"opp_{stat}" for stat in RATE_STATS)):
            columns.append(f"{_sum(name, frame)} AS {name}_{suffix}")
    return ",\n                   ".join(columns)


def _output_columns() -> SqlText:
    """The per-100 rates for the season (no suffix) and the recent window (``_r15``)."""
    columns: list[str] = []
    for suffix, label in (("s", ""), ("r", f"_r{RECENT_GAMES}")):
        for stat in RATE_STATS:
            columns.append(
                f"100.0 * w.opp_{stat}_{suffix} / nullif(w.poss_{suffix}, 0) "
                f"AS opp_{stat}_per100{label}"
            )
        columns.append(f"w.opp_ast_{suffix} / nullif(w.opp_fgm_{suffix}, 0) AS opp_ast_rate{label}")
        columns.append(
            f"100.0 * w.missed_shots_{suffix} / nullif(w.poss_{suffix}, 0) "
            f"AS rebound_chances_per100{label}"
        )
    return ",\n               ".join(columns)


def team_allowed_sql(spine: SqlText) -> SqlText:
    """``gold.team_allowed``: every column from the team's earlier games only."""
    return f"""
        WITH team_rows AS ({team_rows_sql(spine)}),
        windows AS (
            SELECT game_id, team_id, game_date, season,
                   {_window_columns()}
            FROM team_rows
        )
        SELECT w.game_id, w.team_id, w.game_date, w.season,
               {_output_columns()}
        FROM windows AS w
        ORDER BY w.team_id, w.game_date, w.game_id
    """


@atomic_build
def build_team_allowed(connection: duckdb.DuckDBPyConnection) -> int:
    """Create ``gold.team_allowed``, record it and run its quality gates."""
    has_upcoming = fetch_count(
        connection,
        "SELECT count(*) FROM information_schema.tables "
        "WHERE table_schema = 'silver' AND table_name = 'upcoming_games'",
    )
    spine = game_spine_sql()
    if not has_upcoming:
        spine = spine.split("UNION ALL")[0]
    build = TableBuild(
        table=TABLE,
        layer="gold",
        sources=SOURCES,
        depends_on=(
            "silver.games",
            "silver.team_game",
            *(("silver.upcoming_games",) if has_upcoming else ()),
        ),
        builder=BUILDER_COMMAND,
    )
    rows = materialize_table(connection, build, team_allowed_sql(spine))
    enforce_quality_rules(connection, TABLE, quality_rules(connection, spine))
    return rows


def quality_rules(connection: duckdb.DuckDBPyConnection, spine: SqlText) -> list[QualityRule]:
    """Two rows per game, rates in a plausible range, and season openers with no history."""
    spine_games = fetch_count(connection, f"SELECT count(*) FROM ({spine})")
    rows = count_rows(connection, TABLE)
    rate_columns = [f"opp_{stat}_per100" for stat in RATE_STATS]
    out_of_range = fetch_count(
        connection,
        f"SELECT count(*) FROM {TABLE} WHERE "
        + " OR ".join(f"{c} < 0 OR {c} > {MAX_PER_100}" for c in rate_columns),
    )
    openers_with_history = fetch_count(
        connection,
        f"SELECT count(*) FROM (SELECT *, row_number() OVER (PARTITION BY team_id, season "
        f"ORDER BY game_date, game_id) AS n FROM {TABLE}) "
        "WHERE n = 1 AND opp_reb_per100 IS NOT NULL",
    )
    return [
        QualityRule(
            check_name="two_rows_per_game",
            passed=rows == 2 * spine_games,
            detail=f"{rows} team rows for {spine_games} games",
        ),
        QualityRule(
            check_name="rates_in_range",
            passed=out_of_range == 0,
            detail=f"{out_of_range} rows outside 0 to {MAX_PER_100} per 100 possessions",
        ),
        QualityRule(
            check_name="season_opener_has_no_history",
            passed=openers_with_history == 0,
            detail=f"{openers_with_history} season openers with earlier games counted",
        ),
    ]


def main(argv: list[str] | None = None) -> int:
    """Build ``gold.team_allowed``."""
    argparse.ArgumentParser(description="Build gold.team_allowed").parse_args(argv)
    with connect() as connection:
        rows = build_team_allowed(connection)
    print(f"{TABLE}: {rows:,} team-games")
    return 0


if __name__ == "__main__":
    sys.exit(main())
