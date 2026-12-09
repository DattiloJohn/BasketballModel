"""The projected lineup's efficiency over each player's last 14 games, and the team's last-14 defence.

The table is built for two window lengths (:data:`WINDOWS`): 14 games (``gold.team_lineup_metrics``,
columns ``lineup14_*`` and ``team14_*``, the model's inputs) and 10 games
(``gold.team_lineup10_metrics``, ``lineup10_*`` and ``team10_*``), the same metrics over each
player's and team's last 10 games, for the comparison of the two lengths. The text below is
written for 14.

For every team-game (played and upcoming), the **projected lineup** is the rotation of
:func:`src.features.player_availability.rotation_ctes`: the pool players expected to play 15+
minutes who play tonight (who appeared in a played game; everyone the injury report does not rule
out of an upcoming one), each with his expected minutes. Every player's metrics come from the
summed box scores of his last :data:`WINDOW_GAMES` appearances *before* tonight (any team, across
seasons), together with his teams' and their opponents' totals in those same games — the
Basketball-Reference definitions, applied to 14-game sums as Basketball-Reference applies them to
season sums. Tonight's box score never enters.

League constants (PER's ``factor``, ``VOP``, ``DRB%``, league pace and the league-average aPER;
Win Shares' league points per possession and per game) come from the **previous** season, so a
game sees no league total that includes itself or anything after it; 2010-11 has no previous
season and gets no PER or WS/48.

``gold.team_lineup_metrics`` columns (one row per team-game):

Projected box score — Σ over the lineup of expected minutes × each player's per-minute rate:

* ``lineup14_efg_pct``: (FGM + 0.5 × 3PM) / FGA
* ``lineup14_ts_pct``: PTS / (2 × (FGA + 0.44 × FTA))
* ``lineup14_tov_pct``: 100 × TOV / (FGA + 0.44 × FTA + TOV)
* ``lineup14_ft_rate``: FTM / FGA (Dean Oliver's free-throw factor)
* ``lineup14_ast_to``: AST / TOV

Player metrics, averaged over the lineup by expected minutes:

* ``lineup14_orb_pct``, ``lineup14_drb_pct``: Basketball-Reference ORB% and DRB%
  (``100 × ORB × (Tm MP / 5) / (MP × (Tm ORB + Opp DRB))``, and the defensive mirror)
* ``lineup14_usg_pct``: Basketball-Reference USG%
* ``lineup14_per``: Hollinger's PER (Basketball-Reference's uPER, pace adjustment and the scaling
  that makes the league average 15)
* ``lineup14_ws48``: Win Shares per 48 minutes (Dean Oliver's points produced, offensive
  possessions and defensive rating; Basketball-Reference's marginal offence, marginal defence and
  marginal points per win)
* ``lineup14_net_rating``: the NBA's on-court net rating, possession-weighted
* ``lineup14_pie``: the NBA's Player Impact Estimate (the player's PIE total over the games' PIE
  totals, both teams)

The team's own last 14 games (team level: box scores cannot split defence by player):

* ``team14_opp_efg_pct``, ``team14_opp_tov_pct``, ``team14_drb_pct`` (DRB / (DRB + Opp ORB)),
  ``team14_opp_ft_rate``: the defensive four factors

CLI
---
    python -m src.features.lineup_metrics    # build both gold.team_lineup_metrics tables
"""

from __future__ import annotations

import argparse
import sys
from typing import Final

import duckdb

from src.core.config import get_logger
from src.core.sql_helpers import SqlText, count_rows, fetch_count, table_exists
from src.features.player_availability import ABSENCES, rotation_ctes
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
    "src/features/lineup_metrics.py",
    "src/features/player_availability.py",
    "src/warehouse/warehouse.py",
)
BUILDER_COMMAND: Final[str] = "python -m src.features.lineup_metrics"
TABLE: Final[str] = "gold.team_lineup_metrics"
WINDOW_GAMES: Final[int] = 14
"""Each player's (and each team's) games in the rolling window of :data:`TABLE`."""
TABLES: Final[dict[int, str]] = {14: TABLE, 10: "gold.team_lineup10_metrics"}
"""Window length (games) -> the table built for it."""
WINDOWS: Final[tuple[int, ...]] = tuple(TABLES)
LINEUP_COLUMNS: Final[tuple[str, ...]] = (
    "lineup14_efg_pct", "lineup14_ts_pct", "lineup14_tov_pct", "lineup14_ft_rate",
    "lineup14_ast_to", "lineup14_orb_pct", "lineup14_drb_pct", "lineup14_usg_pct",
    "lineup14_per", "lineup14_ws48", "lineup14_net_rating", "lineup14_pie",
)  # fmt: skip
TEAM_COLUMNS: Final[tuple[str, ...]] = (
    "team14_opp_efg_pct", "team14_opp_tov_pct", "team14_drb_pct", "team14_opp_ft_rate",
)  # fmt: skip
COLUMNS: Final[tuple[str, ...]] = (*LINEUP_COLUMNS, *TEAM_COLUMNS)
COUNTS: Final[tuple[str, ...]] = (
    "fgm", "fga", "fg3m", "ftm", "fta", "oreb", "dreb", "reb", "ast", "stl", "blk", "tov", "pf",
)  # fmt: skip
"""Box-score counts kept for the player, his team and the opponent."""


# ---------------------------------------------------------------------------
# Formulas (SQL expressions over summed counts)
# ---------------------------------------------------------------------------
def possessions_sql(team: str, opponent: str) -> SqlText:
    """Basketball-Reference's possession estimate for one game (both teams averaged)."""

    def side(own: str, other: str) -> str:
        return (
            f"({own}fga + 0.4 * {own}fta - 1.07 * ({own}oreb / nullif({own}oreb + {other}dreb, 0))"
            f" * ({own}fga - {own}fgm) + {own}tov)"
        )

    return f"0.5 * ({side(team, opponent)} + {side(opponent, team)})"


def pie_sql(points: str, count: str) -> SqlText:
    """The NBA's PIE total: ``points`` plus the counts named by ``count`` (a ``{}`` template).

    ``PTS + FGM + FTM − FGA − FTA + DREB + 0.5 × OREB + AST + STL + 0.5 × BLK − PF − TOV``.
    """
    c = count.format
    return (
        f"({points} + {c('fgm')} + {c('ftm')} - {c('fga')} - {c('fta')} + {c('dreb')}"
        f" + 0.5 * {c('oreb')} + {c('ast')} + {c('stl')} + 0.5 * {c('blk')} - {c('pf')}"
        f" - {c('tov')})"
    )


def per_bracket_sql(team_ast_per_fg: str, lg: str) -> SqlText:
    """Hollinger's uPER bracket (uPER × MP) over the player's summed counts.

    ``team_ast_per_fg`` is the team's AST / FG over the same games; ``lg`` the league constants'
    alias (``factor``, ``vop``, ``drb_pct``, ``lg_ft``, ``lg_fta``, ``lg_pf``).
    """
    r = team_ast_per_fg
    return f"""(
        fg3m + (2.0 / 3.0) * ast
        + (2 - {lg}.factor * {r}) * fgm
        + ftm * 0.5 * (1 + (1 - {r}) + (2.0 / 3.0) * {r})
        - {lg}.vop * tov
        - {lg}.vop * {lg}.drb_pct * (fga - fgm)
        - {lg}.vop * 0.44 * (0.44 + 0.56 * {lg}.drb_pct) * (fta - ftm)
        + {lg}.vop * (1 - {lg}.drb_pct) * (reb - oreb)
        + {lg}.vop * {lg}.drb_pct * oreb
        + {lg}.vop * stl
        + {lg}.vop * {lg}.drb_pct * blk
        - pf * ({lg}.lg_ft / {lg}.lg_pf - 0.44 * ({lg}.lg_fta / {lg}.lg_pf) * {lg}.vop)
    )"""


def league_sql() -> SqlText:
    """League constants per season from every played team-game (``team_box`` rows)."""
    return """
        SELECT season,
               sum(pts) AS pts, sum(fgm) AS fg, sum(fga) AS fga, sum(ftm) AS ft,
               sum(fta) AS fta, sum(oreb) AS orb, sum(reb) AS trb, sum(ast) AS ast,
               sum(tov) AS tov, sum(pf) AS pf,
               sum(poss ORDER BY game_id, team_id) AS poss, sum(team_min) AS team_min,
               count(*) AS team_games
        FROM team_box GROUP BY season
    """


def league_constants_sql() -> SqlText:
    """``league`` plus PER's factor, VOP, DRB%, pace and WS's points per possession and game."""
    return """
        SELECT season, ft AS lg_ft, fta AS lg_fta, pf AS lg_pf,
               2.0 / 3.0 - (0.5 * (ast / fg)) / (2 * (fg / ft))   AS factor,
               pts / (fga - orb + tov + 0.44 * fta)               AS vop,
               (trb - orb) / trb                                  AS drb_pct,
               48 * poss / (team_min / 5)                         AS pace,
               pts / poss                                         AS ppp,
               pts / team_games                                   AS ppg
        FROM league
    """


def win_shares_sql(lg: str) -> SqlText:
    """Win Shares over the summed counts (``t_``: team, ``o_``: opponent, ``poss``: possessions).

    Dean Oliver's points produced, total possessions and defensive rating, as Basketball-Reference
    gives them; marginal offence ``PProd − 0.92 × lg PPP × TotPoss``, marginal defence
    ``(MP / Tm MP) × Tm Poss × (1.08 × lg PPP − DRtg / 100)``, each over marginal points per win
    ``0.32 × lg PPG × (team pace / lg pace)``.
    """
    ft_miss = "CASE WHEN fta > 0 THEN power(1 - ftm / fta, 2) ELSE 1 END"
    shot_share = "CASE WHEN fga > 0 THEN (pts - ftm) / (2 * fga) ELSE 0 END"
    team_ft_made = "(1 - power(1 - t_ftm / t_fta, 2))"
    scoring_poss = f"(t_fgm + {team_ft_made} * t_fta * 0.4)"
    team_orb_pct = "(t_oreb / (t_oreb + (o_reb - o_oreb)))"
    play_pct = f"({scoring_poss} / (t_fga + t_fta * 0.4 + t_tov))"
    orb_weight = (
        f"(((1 - {team_orb_pct}) * {play_pct}) / ((1 - {team_orb_pct}) * {play_pct}"
        f" + {team_orb_pct} * (1 - {play_pct})))"
    )
    q_ast = (
        "((min / (t_min / 5)) * (1.14 * ((t_ast - ast) / t_fgm))"
        " + ((((t_ast / t_min) * min * 5 - ast) / nullif((t_fgm / t_min) * min * 5 - fgm, 0))"
        " * (1 - (min / (t_min / 5)))))"
    )
    fg_part = f"(fgm * (1 - 0.5 * {shot_share} * {q_ast}))"
    others_shot = "(((t_pts - t_ftm) - (pts - ftm)) / (2 * (t_fga - fga)))"
    ast_part = f"(0.5 * {others_shot} * ast)"
    ft_part = f"((1 - {ft_miss}) * 0.4 * fta)"
    orb_part = f"(oreb * {orb_weight} * {play_pct})"
    orb_discount = f"(1 - (t_oreb / {scoring_poss}) * {orb_weight} * {play_pct})"
    sc_poss = f"(({fg_part} + {ast_part} + {ft_part}) * {orb_discount} + {orb_part})"
    tot_poss = (
        f"({sc_poss} + (fga - fgm) * (1 - 1.07 * {team_orb_pct}) + {ft_miss} * 0.4 * fta + tov)"
    )
    pprod_fg = f"(2 * (fgm + 0.5 * fg3m) * (1 - 0.5 * {shot_share} * {q_ast}))"
    pprod_ast = (
        f"(2 * ((t_fgm - fgm + 0.5 * (t_fg3m - fg3m)) / (t_fgm - fgm)) * 0.5 * {others_shot} * ast)"
    )
    pprod_orb = f"({orb_part} * (t_pts / {scoring_poss}))"
    pprod = f"(({pprod_fg} + {pprod_ast} + ftm) * {orb_discount} + {pprod_orb})"
    dor_pct = "(o_oreb / (o_oreb + t_dreb))"
    dfg_pct = "(o_fgm / o_fga)"
    fm_wt = (
        f"(({dfg_pct} * (1 - {dor_pct})) / ({dfg_pct} * (1 - {dor_pct})"
        f" + (1 - {dfg_pct}) * {dor_pct}))"
    )
    stops1 = f"(stl + blk * {fm_wt} * (1 - 1.07 * {dor_pct}) + dreb * (1 - {fm_wt}))"
    stops2 = (
        f"((((o_fga - o_fgm - t_blk) / t_min) * {fm_wt} * (1 - 1.07 * {dor_pct})"
        f" + ((o_tov - t_stl) / t_min)) * min"
        f" + (pf / t_pf) * 0.4 * o_fta * power(1 - o_ftm / o_fta, 2))"
    )
    stop_pct = f"((({stops1} + {stops2}) * t_min) / (poss * min))"
    team_drtg = "(100 * (o_pts / poss))"
    d_pts_per_sc = "(o_pts / (o_fgm + (1 - power(1 - o_ftm / o_fta, 2)) * o_fta * 0.4))"
    drtg = f"({team_drtg} + 0.2 * (100 * {d_pts_per_sc} * (1 - {stop_pct}) - {team_drtg}))"
    marginal_offense = f"({pprod} - 0.92 * {lg}.ppp * {tot_poss})"
    marginal_defense = f"((min / t_min) * poss * (1.08 * {lg}.ppp - {drtg} / 100))"
    team_pace = "(48 * poss / (t_min / 5))"
    points_per_win = f"(0.32 * {lg}.ppg * ({team_pace} / {lg}.pace))"
    return f"(({marginal_offense} + {marginal_defense}) / {points_per_win})"


# ---------------------------------------------------------------------------
# The table
# ---------------------------------------------------------------------------
def _sums(prefixes: tuple[str, ...], extra: tuple[str, ...], window: str) -> str:
    columns = [f"{p}{c}" for p in prefixes for c in COUNTS] + list(extra)
    return ",\n".join(f"sum({column}) OVER {window} AS {column}" for column in columns)


def named_for_window(sql: SqlText, window: int) -> SqlText:
    """``sql`` written for the 14-game table, with its column names for ``window`` games."""
    if window == WINDOW_GAMES:
        return sql
    return sql.replace("lineup14_", f"lineup{window}_").replace("team14_", f"team{window}_")


def lineup_metrics_sql(
    spine: SqlText,
    with_injuries: bool = False,
    window: int = WINDOW_GAMES,
    absences: str = ABSENCES,
) -> SqlText:
    """A lineup-metrics table for every team-game of ``spine`` (played and upcoming).

    Args:
        spine: The game spine (:func:`src.warehouse.warehouse.game_spine_sql`).
        with_injuries: Whether the injury report stands in for who appears in upcoming games.
        window: Games in each player's and team's rolling window; the columns are named for it
            (``lineup{window}_*``, ``team{window}_*``).
        absences: Where ruled-out players are read
            (:func:`~src.features.player_availability.rotation_ctes`).
    """
    return named_for_window(_lineup_metrics_sql(spine, with_injuries, window, absences), window)


def _lineup_metrics_sql(
    spine: SqlText, with_injuries: bool, window: int, absences: str = ABSENCES
) -> SqlText:
    counts = ", ".join(f"t.{c} AS t_{c}, t.opp_{c} AS o_{c}" for c in COUNTS)
    player_counts = ", ".join(f"p.{c}" for c in COUNTS)
    order = f"ORDER BY game_date, game_id ROWS BETWEEN {window - 1} PRECEDING AND CURRENT ROW"
    player_window = f"(PARTITION BY player_id {order})"
    extra = (
        "pts", "min", "t_pts", "o_pts", "t_min", "poss", "pie_num", "pie_den", "net_poss",
        "adv_poss",
    )  # fmt: skip
    ratio = "(t_ast / nullif(t_fgm, 0))"
    per_value = (
        f"(lg.pace / (48 * poss / (t_min / 5))) * {per_bracket_sql(ratio, 'lg')} / min"
        " * 15 / lg.lg_aper"
    )
    weighted = ", ".join(
        f"sum(exp_min * {m} ORDER BY player_id) FILTER (WHERE {m} IS NOT NULL)"
        f" / nullif(sum(exp_min ORDER BY player_id) FILTER (WHERE {m} IS NOT NULL), 0)"
        f" AS lineup14_{m}"
        for m in ("orb_pct", "drb_pct", "usg_pct", "per", "ws48", "net_rating", "pie")
    )
    projected = ", ".join(
        f"sum(exp_min * {c} / min ORDER BY player_id) AS proj_{c}"
        for c in ("fgm", "fga", "fg3m", "ftm", "fta", "ast", "tov", "pts")
    )
    team_window = f"(PARTITION BY team_id {order})"
    return f"""
        WITH {rotation_ctes(spine, with_injuries, absences)},
        team_box AS (
            SELECT t.game_id, t.team_id, t.game_date, t.season,
                   240.0 + 25.0 * t.overtimes AS team_min,
                   t.points_scored AS pts, t.points_allowed AS opp_pts,
                   t.fgm, t.fga, t.fg3m, t.ftm, t.fta, t.oreb, t.dreb, t.reb, t.ast, t.stl,
                   t.blk, t.tov, t.pf,
                   t.opp_fgm, t.opp_fga, t.opp_fg3m, t.opp_ftm, t.opp_fta, t.opp_oreb,
                   t.opp_dreb, t.opp_reb, t.opp_ast, t.opp_stl, t.opp_blk, t.opp_tov, t.opp_pf,
                   {possessions_sql("t.", "t.opp_")} AS poss
            FROM silver.team_game AS t
        ),
        league AS ({league_sql()}),
        league_constants AS ({league_constants_sql()}),
        player_box AS (
            SELECT p.player_id, p.team_id, p.game_id, t.game_date, t.season, {player_counts},
                   p.pts, p.min,
                   {counts}, t.points_scored AS t_pts, t.points_allowed AS o_pts,
                   tb.team_min AS t_min, tb.poss,
                   {pie_sql("p.pts", "p.{}")} AS pie_num,
                   {pie_sql("(t.points_scored + t.points_allowed)", "(t.{0} + t.opp_{0})")}
                                                                          AS pie_den,
                   a.net_rating * a.poss AS net_poss,
                   CASE WHEN a.net_rating IS NOT NULL THEN a.poss END AS adv_poss
            FROM bronze.nba_player_game_log AS p
            JOIN silver.team_game AS t ON t.game_id = p.game_id AND t.team_id = p.team_id
            JOIN team_box AS tb ON tb.game_id = p.game_id AND tb.team_id = p.team_id
            LEFT JOIN bronze.nba_player_advanced AS a
              ON a.game_id = p.game_id AND a.player_id = p.player_id
            WHERE p.min > 0
        ),
        season_stints AS (
            SELECT player_id, season, team_id,
                   {", ".join(f"sum({c}) AS {c}" for c in COUNTS)}, sum(min) AS min
            FROM player_box GROUP BY player_id, season, team_id
        ),
        team_seasons AS (
            SELECT team_id, season, sum(ast) / sum(fgm) AS ast_per_fg,
                   48 * sum(poss ORDER BY game_id) / (sum(team_min) / 5) AS pace
            FROM team_box GROUP BY team_id, season
        ),
        league_aper AS (
            SELECT s.season,
                   sum((lc.pace / ts.pace) * {per_bracket_sql("ts.ast_per_fg", "lc")}
                       ORDER BY s.player_id, s.team_id)
                       / sum(s.min) AS lg_aper
            FROM season_stints AS s
            JOIN team_seasons AS ts USING (team_id, season)
            JOIN league_constants AS lc USING (season)
            GROUP BY s.season
        ),
        prior_league AS (
            SELECT lc.season + 1 AS target_season, lc.*, la.lg_aper
            FROM league_constants AS lc JOIN league_aper AS la USING (season)
        ),
        player_state AS (
            SELECT player_id, game_id, game_date,
                   {_sums(("", "t_", "o_"), extra, player_window)}
            FROM player_box
        ),
        lineup_players AS (
            SELECT r.game_id, r.team_id, r.player_id, r.exp_min, tg.season,
                   ps.* EXCLUDE (game_id, game_date, player_id)
            FROM rotation AS r
            JOIN team_games AS tg ON tg.game_id = r.game_id AND tg.team_id = r.team_id
            ASOF JOIN player_state AS ps
              ON ps.player_id = r.player_id AND r.game_date > ps.game_date
            WHERE r.available
        ),
        player_metrics AS (
            SELECT lp.game_id, lp.team_id, lp.player_id, lp.exp_min, lp.min,
                   {", ".join(f"lp.{c}" for c in ("fgm", "fga", "fg3m", "ftm", "fta", "ast", "tov", "pts"))},
                   100 * (oreb * (t_min / 5)) / nullif(min * (t_oreb + o_dreb), 0) AS orb_pct,
                   100 * (dreb * (t_min / 5)) / nullif(min * (t_dreb + o_oreb), 0) AS drb_pct,
                   100 * ((fga + 0.44 * fta + tov) * (t_min / 5))
                       / nullif(min * (t_fga + 0.44 * t_fta + t_tov), 0)       AS usg_pct,
                   {per_value}                                                 AS per,
                   48 * {win_shares_sql("lg")} / min                           AS ws48,
                   net_poss / nullif(adv_poss, 0)                              AS net_rating,
                   pie_num / nullif(pie_den, 0)                                AS pie
            FROM lineup_players AS lp
            LEFT JOIN prior_league AS lg ON lg.target_season = lp.season
        ),
        lineup AS (
            SELECT game_id, team_id, {weighted}, {projected}
            FROM player_metrics GROUP BY game_id, team_id
        ),
        team_state AS (
            SELECT team_id, game_id, game_date,
                   {_sums(("opp_",), (), team_window)},
                   sum(dreb) OVER {team_window} AS own_dreb
            FROM team_box
        ),
        team_defence AS (
            SELECT tg.game_id, tg.team_id,
                   (s.opp_fgm + 0.5 * s.opp_fg3m) / nullif(s.opp_fga, 0)          AS team14_opp_efg_pct,
                   100 * s.opp_tov / nullif(s.opp_fga + 0.44 * s.opp_fta + s.opp_tov, 0)
                                                                                   AS team14_opp_tov_pct,
                   100 * s.own_dreb / nullif(s.own_dreb + s.opp_oreb, 0)           AS team14_drb_pct,
                   s.opp_ftm / nullif(s.opp_fga, 0)                                AS team14_opp_ft_rate
            FROM team_games AS tg
            ASOF JOIN team_state AS s ON s.team_id = tg.team_id AND tg.game_date > s.game_date
        )
        SELECT tg.game_id, tg.team_id, tg.game_date, tg.season,
               (l.proj_fgm + 0.5 * l.proj_fg3m) / nullif(l.proj_fga, 0)      AS lineup14_efg_pct,
               l.proj_pts / nullif(2 * (l.proj_fga + 0.44 * l.proj_fta), 0)  AS lineup14_ts_pct,
               100 * l.proj_tov / nullif(l.proj_fga + 0.44 * l.proj_fta + l.proj_tov, 0)
                                                                             AS lineup14_tov_pct,
               l.proj_ftm / nullif(l.proj_fga, 0)                            AS lineup14_ft_rate,
               l.proj_ast / nullif(l.proj_tov, 0)                            AS lineup14_ast_to,
               l.lineup14_orb_pct, l.lineup14_drb_pct, l.lineup14_usg_pct, l.lineup14_per,
               l.lineup14_ws48, l.lineup14_net_rating, l.lineup14_pie,
               d.team14_opp_efg_pct, d.team14_opp_tov_pct, d.team14_drb_pct,
               d.team14_opp_ft_rate
        FROM team_games AS tg
        LEFT JOIN lineup AS l USING (game_id, team_id)
        LEFT JOIN team_defence AS d USING (game_id, team_id)
        ORDER BY tg.team_id, tg.game_date, tg.game_id
    """


@atomic_build
def build_lineup_metrics(connection: duckdb.DuckDBPyConnection, window: int = WINDOW_GAMES) -> int:
    """Create the ``window``-game table (:data:`TABLES`), record it and run its quality gates."""
    table = TABLES[window]
    has_upcoming = table_exists(connection, "silver", "upcoming_games")
    spine = game_spine_sql()
    if not has_upcoming:
        spine = spine.split("UNION ALL")[0]
    with_injuries = has_upcoming and table_exists(connection, "silver", "injury_absences")
    build = TableBuild(
        table=table,
        layer="gold",
        sources=SOURCES,
        depends_on=(
            "silver.games",
            "silver.team_game",
            "bronze.nba_player_game_log",
            "bronze.nba_player_advanced",
            *(("silver.upcoming_games",) if has_upcoming else ()),
            *(("silver.injury_absences",) if with_injuries else ()),
        ),
        builder=BUILDER_COMMAND,
    )
    rows = materialize_table(connection, build, lineup_metrics_sql(spine, with_injuries, window))
    enforce_quality_rules(connection, table, quality_rules(connection, spine, window))
    return rows


def build_lineup10_metrics(connection: duckdb.DuckDBPyConnection) -> int:
    """:func:`build_lineup_metrics` for the 10-game table (a builder with only a connection)."""
    return build_lineup_metrics(connection, window=10)


PLAUSIBLE: Final[dict[str, tuple[float, float]]] = {
    "lineup14_efg_pct": (0.3, 0.85),
    "lineup14_ts_pct": (0.35, 0.8),
    "lineup14_tov_pct": (3.0, 25.0),
    "lineup14_usg_pct": (5.0, 40.0),
    "lineup14_per": (-10.0, 45.0),
    "team14_opp_efg_pct": (0.35, 0.7),
}
"""Ranges every value must fall in (wide: a gate against unit and formula errors, not outliers).
The highest lineup eFG% is 0.78: Brooklyn on 2022-12-10 rested 8 of its 9 rotation players."""


def quality_rules(
    connection: duckdb.DuckDBPyConnection, spine: SqlText, window: int = WINDOW_GAMES
) -> list[QualityRule]:
    """Two rows per game and plausible ranges, for the ``window``-game table."""
    table = TABLES[window]
    spine_games = fetch_count(connection, f"SELECT count(*) FROM ({spine})")
    rows = count_rows(connection, table)
    rules = [
        QualityRule(
            check_name="two_rows_per_game",
            passed=rows == 2 * spine_games,
            detail=f"{rows} team rows for {spine_games} games",
        )
    ]
    for name, (low, high) in PLAUSIBLE.items():
        column = named_for_window(name, window)
        outside = fetch_count(
            connection, f"SELECT count(*) FROM {table} WHERE {column} NOT BETWEEN {low} AND {high}"
        )
        rules.append(
            QualityRule(
                check_name=f"{column}_plausible",
                passed=outside == 0,
                detail=f"{outside} values outside [{low}, {high}]",
            )
        )
    return rules


def main(argv: list[str] | None = None) -> int:
    """Build ``gold.team_lineup_metrics`` and ``gold.team_lineup10_metrics``."""
    argparse.ArgumentParser(description="Build the gold.team_lineup*_metrics tables").parse_args(
        argv
    )
    with connect() as connection:
        for window in WINDOWS:
            rows = build_lineup_metrics(connection, window)
            print(f"{TABLES[window]}: {rows:,} team-games")
    return 0


if __name__ == "__main__":
    sys.exit(main())
