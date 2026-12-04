"""Advanced team box and shooting luck entering each game (research report rows 37-57).

One row per team per game (played and upcoming). Season-to-date values from the team's earlier
games only (frames end at ``1 PRECEDING``), built from the box score (``silver.team_game``) and the
season-wide advanced logs (``bronze.nba_team_advanced``, ``_misc``, ``_scoring``). Rates are summed
counts over summed counts where the box score allows it; per-game rates from the advanced logs
(PIE, unassisted share) are weighted averages.

Shooting luck compares a team with the league *as of the game's date* (every game before that
day this season), so no later game enters.

``gold.team_style`` columns:

* style: ``pie``, ``ts_pct``, ``opp_ts_pct``, ``ast_pct`` (assisted share of made shots),
  ``ast_to``, ``pct_pts_paint``, ``opp_pts_paint``, ``pts_fb``, ``opp_pts_fb``,
  ``pts_2nd_chance``, ``pts_off_tov``, ``opp_pts_off_tov`` (all per game), ``pct_fga_3pt``,
  ``opp_fg3a_rate``, ``opp_fg3_pct``, ``pct_uast_fgm``
* luck: ``fg3_pct_above_league``, ``opp_fg3_pct_above_league``, ``ft_pct``, ``fg3_pct_trend``
  (last 10 games minus season), ``efg_luck`` (actual eFG minus the eFG the team's shot mix would
  give at the league's two- and three-point percentages)

CLI
---
    python -m src.features.team_style    # build gold.team_style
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

SOURCES: Final[tuple[str, ...]] = ("src/features/team_style.py", "src/warehouse/warehouse.py")
BUILDER_COMMAND: Final[str] = "python -m src.features.team_style"
TABLE: Final[str] = "gold.team_style"
RECENT_GAMES: Final[int] = 10
SEASON: Final[SqlText] = "ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING"
RECENT: Final[SqlText] = f"ROWS BETWEEN {RECENT_GAMES} PRECEDING AND 1 PRECEDING"
COLUMNS: Final[tuple[str, ...]] = (
    "pie", "ts_pct", "opp_ts_pct", "ast_pct", "ast_to", "pct_pts_paint", "opp_pts_paint",
    "pts_fb", "opp_pts_fb", "pts_2nd_chance", "pts_off_tov", "opp_pts_off_tov", "pct_fga_3pt",
    "opp_fg3a_rate", "opp_fg3_pct", "pct_uast_fgm", "fg3_pct_above_league",
    "opp_fg3_pct_above_league", "ft_pct", "fg3_pct_trend", "efg_luck",
)  # fmt: skip
ADVANCED_TABLES: Final[tuple[str, ...]] = (
    "bronze.nba_team_advanced",
    "bronze.nba_team_misc",
    "bronze.nba_team_scoring",
)


def _sum(column: str, frame: SqlText = SEASON) -> SqlText:
    return f"sum({column}) OVER (PARTITION BY team_id, season ORDER BY game_date, game_id {frame})"


def team_style_sql(spine: SqlText) -> SqlText:
    """``gold.team_style`` for every team-game of ``spine``."""
    s = _sum
    return f"""
        WITH spine AS ({spine}),
        sides AS (
            SELECT game_id, game_date, season, home_team_id AS team_id, played FROM spine
            UNION ALL
            SELECT game_id, game_date, season, away_team_id, played FROM spine
        ),
        rows AS (
            SELECT s.game_id, s.game_date, s.season, s.team_id, s.played,
                   CASE WHEN s.played THEN 1 END AS g,
                   tg.points_scored AS pts, tg.points_allowed AS opp_pts,
                   tg.fgm, tg.fga, tg.fg3m, tg.fg3a, tg.ftm, tg.fta, tg.ast, tg.tov,
                   tg.opp_fgm, tg.opp_fga, tg.opp_fg3m, tg.opp_fg3a, tg.opp_fta,
                   ad.pie, mi.pts_paint, mi.opp_pts_paint, mi.pts_fb, mi.opp_pts_fb,
                   mi.pts_2nd_chance, mi.pts_off_tov, mi.opp_pts_off_tov,
                   sc.pct_uast_fgm * tg.fgm AS uast_fgm
            FROM sides AS s
            LEFT JOIN silver.team_game AS tg
                   ON tg.game_id = s.game_id AND tg.team_id = s.team_id AND s.played
            LEFT JOIN bronze.nba_team_advanced AS ad
                   ON ad.game_id = s.game_id AND ad.team_id = s.team_id AND s.played
            LEFT JOIN bronze.nba_team_misc AS mi
                   ON mi.game_id = s.game_id AND mi.team_id = s.team_id AND s.played
            LEFT JOIN bronze.nba_team_scoring AS sc
                   ON sc.game_id = s.game_id AND sc.team_id = s.team_id AND s.played
        ),
        league_daily AS (
            SELECT season, game_date,
                   sum(sum(fg3m)) OVER w AS fg3m, sum(sum(fg3a)) OVER w AS fg3a,
                   sum(sum(fgm - fg3m)) OVER w AS fg2m, sum(sum(fga - fg3a)) OVER w AS fg2a
            FROM rows WHERE played GROUP BY season, game_date
            WINDOW w AS (PARTITION BY season ORDER BY game_date)
        ),
        windows AS (
            SELECT r.game_id, r.team_id, r.game_date, r.season,
                   {s("g")} AS games, {s("pts")} AS pts, {s("opp_pts")} AS opp_pts,
                   {s("fgm")} AS fgm, {s("fga")} AS fga, {s("fg3m")} AS fg3m, {s("fg3a")} AS fg3a,
                   {s("ftm")} AS ftm, {s("fta")} AS fta, {s("ast")} AS ast, {s("tov")} AS tov,
                   {s("opp_fga")} AS opp_fga, {s("opp_fg3m")} AS opp_fg3m,
                   {s("opp_fg3a")} AS opp_fg3a, {s("opp_fta")} AS opp_fta,
                   {s("pie")} AS pie_sum, {s("CASE WHEN pie IS NOT NULL THEN 1 END")} AS pie_n,
                   {s("pts_paint")} AS pts_paint, {s("opp_pts_paint")} AS opp_pts_paint,
                   {s("pts_fb")} AS pts_fb, {s("opp_pts_fb")} AS opp_pts_fb,
                   {s("pts_2nd_chance")} AS pts_2nd, {s("pts_off_tov")} AS pts_off_tov,
                   {s("opp_pts_off_tov")} AS opp_pts_off_tov,
                   {s("CASE WHEN pts_paint IS NOT NULL THEN 1 END")} AS misc_n,
                   {s("uast_fgm")} AS uast_fgm,
                   {s("CASE WHEN uast_fgm IS NOT NULL THEN fgm END")} AS uast_base,
                   {s("fg3m", RECENT)} AS fg3m_r, {s("fg3a", RECENT)} AS fg3a_r
            FROM rows AS r
        )
        SELECT w.game_id, w.team_id, w.game_date, w.season,
               w.pie_sum / nullif(w.pie_n, 0)                                   AS pie,
               w.pts / nullif(2 * (w.fga + 0.44 * w.fta), 0)                    AS ts_pct,
               w.opp_pts / nullif(2 * (w.opp_fga + 0.44 * w.opp_fta), 0)        AS opp_ts_pct,
               w.ast / nullif(w.fgm, 0)                                          AS ast_pct,
               w.ast / nullif(w.tov, 0)                                          AS ast_to,
               w.pts_paint / nullif(w.pts, 0)                                    AS pct_pts_paint,
               w.opp_pts_paint / nullif(w.misc_n, 0)                             AS opp_pts_paint,
               w.pts_fb / nullif(w.misc_n, 0)                                    AS pts_fb,
               w.opp_pts_fb / nullif(w.misc_n, 0)                                AS opp_pts_fb,
               w.pts_2nd / nullif(w.misc_n, 0)                                   AS pts_2nd_chance,
               w.pts_off_tov / nullif(w.misc_n, 0)                               AS pts_off_tov,
               w.opp_pts_off_tov / nullif(w.misc_n, 0)                           AS opp_pts_off_tov,
               w.fg3a / nullif(w.fga, 0)                                         AS pct_fga_3pt,
               w.opp_fg3a / nullif(w.opp_fga, 0)                                 AS opp_fg3a_rate,
               w.opp_fg3m / nullif(w.opp_fg3a, 0)                                AS opp_fg3_pct,
               w.uast_fgm / nullif(w.uast_base, 0)                               AS pct_uast_fgm,
               w.fg3m / nullif(w.fg3a, 0) - l.fg3m / nullif(l.fg3a, 0)          AS fg3_pct_above_league,
               w.opp_fg3m / nullif(w.opp_fg3a, 0) - l.fg3m / nullif(l.fg3a, 0)  AS opp_fg3_pct_above_league,
               w.ftm / nullif(w.fta, 0)                                          AS ft_pct,
               w.fg3m_r / nullif(w.fg3a_r, 0) - w.fg3m / nullif(w.fg3a, 0)      AS fg3_pct_trend,
               (w.fgm + 0.5 * w.fg3m) / nullif(w.fga, 0)
                 - ((w.fga - w.fg3a) * l.fg2m / nullif(l.fg2a, 0)
                    + 1.5 * w.fg3a * l.fg3m / nullif(l.fg3a, 0)) / nullif(w.fga, 0) AS efg_luck
        FROM windows AS w
        ASOF LEFT JOIN league_daily AS l
               ON l.season = w.season AND w.game_date > l.game_date
        ORDER BY w.team_id, w.game_date, w.game_id
    """


@atomic_build
def build_team_style(connection: duckdb.DuckDBPyConnection) -> int:
    """Create ``gold.team_style``, record it and run its quality gates."""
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
            "silver.team_game",
            *ADVANCED_TABLES,
            *(("silver.upcoming_games",) if has_upcoming else ()),
        ),
        builder=BUILDER_COMMAND,
    )
    rows = materialize_table(connection, build, team_style_sql(spine))
    enforce_quality_rules(connection, TABLE, quality_rules(connection, spine))
    return rows


def quality_rules(connection: duckdb.DuckDBPyConnection, spine: SqlText) -> list[QualityRule]:
    """Two rows per game; shooting rates inside [0, 1]; advanced logs joined for most games."""
    games = fetch_count(connection, f"SELECT count(*) FROM ({spine})")
    rows = count_rows(connection, TABLE)
    bad_rates = fetch_count(
        connection,
        f"SELECT count(*) FROM {TABLE} WHERE NOT (ts_pct BETWEEN 0 AND 1 AND opp_fg3_pct BETWEEN 0 AND 1"
        " AND pct_fga_3pt BETWEEN 0 AND 1)",
    )
    with_pie = fetch_count(connection, f"SELECT count(*) FROM {TABLE} WHERE pie IS NOT NULL")
    with_ts = fetch_count(connection, f"SELECT count(*) FROM {TABLE} WHERE ts_pct IS NOT NULL")
    coverage = with_pie / with_ts if with_ts else 0.0
    return [
        QualityRule(
            check_name="two_rows_per_game",
            passed=rows == 2 * games,
            detail=f"{rows} rows for {games} games",
        ),
        QualityRule(
            check_name="rates_inside_0_1", passed=bad_rates == 0, detail=f"{bad_rates} rows"
        ),
        QualityRule(
            check_name="advanced_logs_joined",
            passed=coverage >= 0.99,
            detail=f"{coverage:.4f} of rows with box-score history also have PIE",
        ),
    ]


def main(argv: list[str] | None = None) -> int:
    """Build ``gold.team_style``."""
    argparse.ArgumentParser(description="Build gold.team_style").parse_args(argv)
    with connect() as connection:
        rows = build_team_style(connection)
    print(f"{TABLE}: {rows:,} team-games")
    return 0


if __name__ == "__main__":
    sys.exit(main())
