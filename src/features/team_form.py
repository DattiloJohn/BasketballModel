"""Team form entering each game: rolling efficiency, the four factors, pace and rest.

One row per team per game (played and upcoming). Every value comes from the team's earlier games:
window frames end at ``1 PRECEDING``, and a team never plays twice in a day, so ordering a team's
games by date (then ``game_id``) is the order they were played. Season windows reset each season;
rest and schedule density look across seasons.

Rates are computed from summed counts (not averaged per-game rates), so a game counts by its
possessions. Possessions are the average of the two teams' estimates
(``FGA − OREB + TOV + 0.44 × FTA``), as both teams have the same number.

``gold.team_form`` columns (all pre-game):

* ``games_played``, ``win_pct``: this season's games before this one
* ``net_rating``, ``off_rating``, ``def_rating``: points per 100 possessions, season to date
* ``net_rating_shrunk``: season net rating with :data:`SHRINK_POSSESSIONS` of league-average
  (0) play added, so it exists from game one and fades in as games accumulate
* ``net_rating_r10``: the last 10 games' net rating
* ``efg``, ``tov_pct``, ``orb_pct``, ``ft_rate`` and the defence's ``opp_efg``, ``opp_tov_pct``,
  ``drb_pct``, ``opp_ft_rate``: Dean Oliver's four factors, season to date
* ``pace``: possessions per game, season to date
* ``prior_net_rating``: last season's full net rating
* ``rest_days`` (days since the team's previous game, capped at :data:`MAX_REST_DAYS`),
  ``back_to_back`` and ``games_last_7_days`` (games in the six days before), from the schedule

CLI
---
    python -m src.features.team_form    # build gold.team_form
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

SOURCES: Final[tuple[str, ...]] = ("src/features/team_form.py", "src/warehouse/warehouse.py")
BUILDER_COMMAND: Final[str] = "python -m src.features.team_form"
TABLE: Final[str] = "gold.team_form"

RECENT_GAMES: Final[int] = 10
"""Games in the recent-form window."""
SHRINK_POSSESSIONS: Final[float] = 1000.0
"""League-average possessions added to ``net_rating_shrunk`` (about ten games). Fixed in advance,
not tuned."""
MAX_REST_DAYS: Final[int] = 7
"""Rest is capped here: the first game of a season, or after a long break, counts as full rest."""

SEASON_FRAME: Final[SqlText] = "ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING"
RECENT_FRAME: Final[SqlText] = f"ROWS BETWEEN {RECENT_GAMES} PRECEDING AND 1 PRECEDING"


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
               CAST(tg.won AS INTEGER) AS won,
               tg.points_scored AS pts, tg.points_allowed AS opp_pts,
               (tg.fga - tg.oreb + tg.tov + 0.44 * tg.fta
                + tg.opp_fga - tg.opp_oreb + tg.opp_tov + 0.44 * tg.opp_fta) / 2.0 AS poss,
               tg.fgm, tg.fga, tg.fg3m, tg.ftm, tg.oreb, tg.dreb, tg.tov,
               tg.opp_fgm, tg.opp_fga, tg.opp_fg3m, tg.opp_ftm, tg.opp_oreb, tg.opp_dreb,
               tg.opp_tov
        FROM sides AS s
        LEFT JOIN silver.team_game AS tg
               ON tg.game_id = s.game_id AND tg.team_id = s.team_id AND s.played
    """


def _season_sum(column: str, frame: SqlText = SEASON_FRAME) -> SqlText:
    return f"sum({column}) OVER (PARTITION BY team_id, season ORDER BY game_date, game_id {frame})"


def team_form_sql(spine: SqlText) -> SqlText:
    """``gold.team_form``: every column from the team's earlier games only."""
    s = _season_sum
    return f"""
        WITH team_rows AS ({team_rows_sql(spine)}),
        season_totals AS (
            SELECT team_id, season,
                   -- ordered: a parallel float sum is not bit-identical between builds
                   100.0 * (sum(pts) - sum(opp_pts)) / sum(poss ORDER BY game_id)
                                                                AS full_season_net_rating
            FROM team_rows WHERE played GROUP BY ALL
        ),
        windows AS (
            SELECT game_id, team_id, game_date, season,
                   {s("CAST(pts IS NOT NULL AS INTEGER)")}      AS games_played,
                   {s("won")}                                    AS wins,
                   {s("pts")}  AS pts_s,  {s("opp_pts")} AS opp_pts_s, {s("poss")} AS poss_s,
                   {s("pts", RECENT_FRAME)}     AS pts_r,
                   {s("opp_pts", RECENT_FRAME)} AS opp_pts_r,
                   {s("poss", RECENT_FRAME)}    AS poss_r,
                   {s("fgm")} AS fgm_s, {s("fga")} AS fga_s, {s("fg3m")} AS fg3m_s,
                   {s("ftm")} AS ftm_s, {s("oreb")} AS oreb_s, {s("dreb")} AS dreb_s,
                   {s("tov")} AS tov_s,
                   {s("opp_fgm")} AS opp_fgm_s, {s("opp_fga")} AS opp_fga_s,
                   {s("opp_fg3m")} AS opp_fg3m_s, {s("opp_ftm")} AS opp_ftm_s,
                   {s("opp_oreb")} AS opp_oreb_s, {s("opp_dreb")} AS opp_dreb_s,
                   {s("opp_tov")} AS opp_tov_s,
                   date_diff('day',
                             lag(game_date) OVER (PARTITION BY team_id ORDER BY game_date, game_id),
                             game_date)                                        AS days_since_previous,
                   count(*) OVER (PARTITION BY team_id ORDER BY game_date
                                  RANGE BETWEEN INTERVAL 6 DAY PRECEDING AND INTERVAL 1 DAY PRECEDING)
                       AS games_last_7_days
            FROM team_rows
        )
        SELECT w.game_id, w.team_id, w.game_date, w.season,
               coalesce(w.games_played, 0)                                AS games_played,
               w.wins / nullif(w.games_played, 0)                         AS win_pct,
               100.0 * (w.pts_s - w.opp_pts_s) / nullif(w.poss_s, 0)      AS net_rating,
               100.0 * w.pts_s / nullif(w.poss_s, 0)                      AS off_rating,
               100.0 * w.opp_pts_s / nullif(w.poss_s, 0)                  AS def_rating,
               100.0 * coalesce(w.pts_s - w.opp_pts_s, 0)
                   / (coalesce(w.poss_s, 0) + {SHRINK_POSSESSIONS})       AS net_rating_shrunk,
               100.0 * (w.pts_r - w.opp_pts_r) / nullif(w.poss_r, 0)      AS net_rating_r10,
               (w.fgm_s + 0.5 * w.fg3m_s) / nullif(w.fga_s, 0)            AS efg,
               w.tov_s / nullif(w.poss_s, 0)                              AS tov_pct,
               w.oreb_s / nullif(w.oreb_s + w.opp_dreb_s, 0)              AS orb_pct,
               w.ftm_s / nullif(w.fga_s, 0)                               AS ft_rate,
               (w.opp_fgm_s + 0.5 * w.opp_fg3m_s) / nullif(w.opp_fga_s, 0) AS opp_efg,
               w.opp_tov_s / nullif(w.poss_s, 0)                          AS opp_tov_pct,
               w.dreb_s / nullif(w.dreb_s + w.opp_oreb_s, 0)              AS drb_pct,
               w.opp_ftm_s / nullif(w.opp_fga_s, 0)                       AS opp_ft_rate,
               w.poss_s / nullif(w.games_played, 0)                       AS pace,
               p.full_season_net_rating                                   AS prior_net_rating,
               least(coalesce(w.days_since_previous, {MAX_REST_DAYS}), {MAX_REST_DAYS})
                                                                          AS rest_days,
               CAST(w.days_since_previous = 1 AS INTEGER)                 AS back_to_back,
               w.games_last_7_days
        FROM windows AS w
        LEFT JOIN season_totals AS p ON p.team_id = w.team_id AND p.season = w.season - 1
        ORDER BY w.team_id, w.game_date, w.game_id
    """


@atomic_build
def build_team_form(connection: duckdb.DuckDBPyConnection) -> int:
    """Create ``gold.team_form``, record it and run its quality gates."""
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
    rows = materialize_table(connection, build, team_form_sql(spine))
    enforce_quality_rules(connection, TABLE, quality_rules(connection, spine))
    return rows


def quality_rules(connection: duckdb.DuckDBPyConnection, spine: SqlText) -> list[QualityRule]:
    """Two rows per spine game, rest in range, rates inside [0, 1], no future game counted."""
    spine_games = fetch_count(connection, f"SELECT count(*) FROM ({spine})")
    rows = count_rows(connection, TABLE)
    bad_rest = fetch_count(
        connection,
        f"SELECT count(*) FROM {TABLE} WHERE rest_days NOT BETWEEN 0 AND {MAX_REST_DAYS}",
    )
    bad_rates = fetch_count(
        connection,
        f"SELECT count(*) FROM {TABLE} WHERE NOT (efg BETWEEN 0 AND 1 AND orb_pct BETWEEN 0 AND 1 "
        "AND drb_pct BETWEEN 0 AND 1 AND tov_pct BETWEEN 0 AND 1)",
    )
    first_games_with_history = fetch_count(
        connection,
        f"SELECT count(*) FROM (SELECT *, row_number() OVER (PARTITION BY team_id, season "
        f"ORDER BY game_date, game_id) AS n FROM {TABLE}) WHERE n = 1 AND games_played IS DISTINCT FROM 0",
    )
    return [
        QualityRule(
            check_name="two_rows_per_game",
            passed=rows == 2 * spine_games,
            detail=f"{rows} team rows for {spine_games} games",
        ),
        QualityRule(
            check_name="rest_in_range", passed=bad_rest == 0, detail=f"{bad_rest} rows out of range"
        ),
        QualityRule(
            check_name="rates_inside_0_1", passed=bad_rates == 0, detail=f"{bad_rates} rows"
        ),
        QualityRule(
            check_name="season_opener_has_no_history",
            passed=first_games_with_history == 0,
            detail=f"{first_games_with_history} season openers with earlier games counted",
        ),
    ]


def main(argv: list[str] | None = None) -> int:
    """Build ``gold.team_form``."""
    argparse.ArgumentParser(description="Build gold.team_form").parse_args(argv)
    with connect() as connection:
        rows = build_team_form(connection)
    print(f"{TABLE}: {rows:,} team-games")
    return 0


if __name__ == "__main__":
    sys.exit(main())
