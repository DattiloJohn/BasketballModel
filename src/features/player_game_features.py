"""Player-game features: each player's pre-game state, for the points, rebounds, assists and PRA props.

One row per (game, player), for every game of the spine:

* **Played games** — every player who appeared (``bronze.nba_player_game_log`` with minutes above
  zero). That is the one same-game fact used (README §4): it matches how a prop settles (a player
  who does not play voids the bet) and it is known at tip-off. The row's *features* come only from
  the player's earlier appearances.
* **Upcoming games** — the team's pool (players whose latest appearance was for this team, this
  season, within :data:`~src.features.player_availability.POOL_DAYS` days) minus the players the
  ESPN injury report rules out (``silver.injury_absences``) and minus players whose current-season
  bio team is another team.

Prop prices never decide who is in the table (whether a book prices a player is market
information).

Every value is read from the player's latest appearance *before* the game's date (an ASOF join,
the pattern of :mod:`src.features.player_availability`), so tonight's minutes and box score never
enter. A player never plays twice in a day.

``gold.player_game_features`` columns:

* **Minutes**: ``exp_min`` (mean of the last 10 appearances), ``min_mean_3/5/20``, ``min_sd10``,
  ``min_trend`` (last 5 minus last 20), ``min_season_mean``, ``prev_min``
* **Recent form**: ``{pts,reb,ast,pra}_g5/g10/g20`` per-game means over the last 5, 10 and 20
  appearances and ``{stat}_per36_10`` over the last 10; ``{stat}_sd20`` their spread over 20
* **Blended rates**: ``{stat}_per36_season`` (this season's per-36 rate shrunk toward the career
  rate by :data:`SEASON_SHRINK_MINUTES` minutes) and ``{stat}_per36_career`` (the career rate
  shrunk toward the league's running rate by :data:`CAREER_SHRINK_MINUTES` minutes)
* **Role rates over 20 games**: ``usg20``, ``orb_pct20``, ``drb_pct20``, ``ast_pct20``,
  ``ts_pct20``, ``ft_rate20``, ``fg3a_rate20``, ``fga_per36_20``, ``tov_per36_20``, and
  ``rating`` (Game Score per 36 over 82 appearances, shrunk)
* **Player schedule**: ``player_rest_days``, ``player_b2b``, ``games_missed_before`` (team games
  missed since his last appearance for this team this season), ``first_game_back``,
  ``team_tenure_games`` and ``new_team``
* **Projected role** (rotation players only, ``exp_min`` of at least
  :data:`~src.features.player_availability.ROTATION_MINUTES`): ``proj_starter`` (top five in
  ``exp_min`` among the available rotation), ``usage_rank_on_team``, ``min_rank_on_team``
* **Teammates out**: ``vacated_minutes``, ``vacated_usage``, ``vacated_pts``, ``vacated_reb``,
  ``vacated_ast``, ``missing_teammates`` and ``star_teammate_missing`` from the rotation players
  who are not available
* **Bio**: ``age``, ``height_inches``, ``experience_years`` (seasons since the draft year, or
  since the first season played for an undrafted player; data start in 2010-11)
* ``n_prior``: appearances before this game (any team)

A debutant has no earlier appearance: his state columns are NULL and ``n_prior`` is 0. Modelling
filters on ``n_prior``.

CLI
---
    python -m src.features.player_game_features    # build gold.player_game_features
"""

from __future__ import annotations

import argparse
import sys
from typing import Final

import duckdb

from src.core.config import get_logger
from src.core.sql_helpers import SqlText, count_rows, fetch_count, table_exists
from src.features.player_availability import (
    GAME_SCORE_SQL,
    POOL_DAYS,
    RATING_APPEARANCES,
    REPLACEMENT_GAME_SCORE,
    ROTATION_MINUTES,
    SHRINK_MINUTES,
)
from src.features.player_sources import played_minutes_sql, player_bio_sql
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
    "src/features/player_game_features.py",
    "src/features/player_availability.py",
    "src/features/player_sources.py",
    "src/warehouse/warehouse.py",
)
BUILDER_COMMAND: Final[str] = "python -m src.features.player_game_features"
TABLE: Final[str] = "gold.player_game_features"

STATS: Final[tuple[str, ...]] = ("pts", "reb", "ast", "pra")
"""The four prop stats; ``pra`` is points plus rebounds plus assists."""
BASE_STATS: Final[tuple[str, ...]] = ("pts", "reb", "ast")
FORM_WINDOWS: Final[tuple[int, ...]] = (5, 10, 20)
"""Appearances in the recent per-game windows."""
MINUTES_WINDOWS: Final[tuple[int, ...]] = (3, 5, 10, 20)
EXPECTED_MINUTES_WINDOW: Final[int] = 10
"""``exp_min`` is the mean of this many appearances (the same window as player_availability)."""
ROLE_WINDOW: Final[int] = 20
"""Appearances behind the usage, rebound, assist and shooting rates."""
SPREAD_WINDOW: Final[int] = 20
SEASON_SHRINK_MINUTES: Final[float] = 250.0
"""Minutes of the player's career rate added to his season rate, so a new season starts at his
career rate and fades in. Fixed in advance, not tuned."""
CAREER_SHRINK_MINUTES: Final[float] = 500.0
"""Minutes of the league's running rate added to a career rate (a rookie starts at the league)."""
STARTERS: Final[int] = 5
"""Players per team counted as projected starters."""
FIRST_GAME_BACK_MISSED: Final[int] = 3
"""Team games missed that make a return a ``first_game_back``."""
NEW_TEAM_GAMES: Final[int] = 10
"""A veteran with fewer career appearances than this for his team is ``new_team``."""
VETERAN_APPEARANCES: Final[int] = 10
MAX_REST_DAYS: Final[int] = 14
"""Rest is capped here: the first game of a season counts as a fortnight's rest."""
MAX_PER36: Final[float] = 90.0
"""No per-36 stat rate nears this; a larger value is a data error."""

PLAYER: Final[SqlText] = "PARTITION BY player_id ORDER BY game_date, game_id"
PLAYER_SEASON: Final[SqlText] = "PARTITION BY player_id, season ORDER BY game_date, game_id"
PLAYER_TEAM: Final[SqlText] = "PARTITION BY player_id, team_id ORDER BY game_date, game_id"
UP_TO_NOW: Final[SqlText] = "ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW"


def _over(partition: SqlText, rows: int | None) -> SqlText:
    """A window over the last ``rows`` appearances up to and including this one (or all)."""
    frame = UP_TO_NOW if rows is None else f"ROWS BETWEEN {rows - 1} PRECEDING AND CURRENT ROW"
    return f"OVER ({partition} {frame})"


def appearances_sql() -> SqlText:
    """One row per appearance (minutes above zero) with team and opponent totals.

    ``minutes`` is the advanced log's fractional minutes, or the base log's whole minutes when
    the advanced row is missing or disagrees
    (:func:`~src.features.player_sources.played_minutes_sql`). ``team_min`` is the team's minutes
    in the game (240 plus 25 per overtime).
    """
    return f"""
        SELECT *, {GAME_SCORE_SQL} AS game_score
        FROM (
            SELECT p.player_id, p.player_name, p.team_id, p.game_id, g.game_date, g.season,
                   g.season_type,
                   CASE WHEN p.team_id = g.home_team_id THEN g.away_team_id
                        ELSE g.home_team_id END                          AS opp_team_id,
                   {played_minutes_sql()}                                AS minutes,
                   p.pts, p.reb, p.ast, p.pts + p.reb + p.ast            AS pra,
                   p.fgm, p.fga, p.ftm, p.fta, p.fg3a, p.oreb, p.dreb, p.tov, p.stl, p.blk, p.pf,
                   240 + 25 * coalesce(t.overtimes, 0)                   AS team_min,
                   t.fga AS team_fga, t.fta AS team_fta, t.tov AS team_tov, t.fgm AS team_fgm,
                   t.oreb + t.opp_dreb AS team_oreb_chances,
                   t.dreb + t.opp_oreb AS team_dreb_chances
            FROM bronze.nba_player_game_log AS p
            JOIN silver.games AS g USING (game_id)
            LEFT JOIN silver.team_game AS t ON t.game_id = p.game_id AND t.team_id = p.team_id
            LEFT JOIN bronze.nba_player_advanced AS a
                   ON a.game_id = p.game_id AND a.player_id = p.player_id
            WHERE {played_minutes_sql()} > 0
        )
    """


def _sums(rows: int, names: tuple[str, ...], prefix: str) -> SqlText:
    return ",\n               ".join(
        f"sum({name}) {_over(PLAYER, rows)} AS {prefix}_{name}" for name in names
    )


def state_sql() -> SqlText:
    """One row per appearance with the player's state *after* it (read by an ASOF join later).

    The values include the appearance itself; a game reads them from the player's latest
    appearance *before* its date, so it sees only earlier games.
    """
    role_names = (
        "minutes", "team_min", "pts", "fga", "fta", "fgm", "ftm", "fg3a", "tov", "oreb", "dreb",
        "ast", "team_fga", "team_fta", "team_tov", "team_fgm", "team_oreb_chances",
        "team_dreb_chances",
    )  # fmt: skip
    averages = [
        f"avg({stat}) {_over(PLAYER, window)} AS {stat}_g{window}"
        for stat in STATS
        for window in FORM_WINDOWS
    ]
    minutes = [
        f"avg(minutes) {_over(PLAYER, window)} AS min_mean_{window}" for window in MINUTES_WINDOWS
    ]
    spreads = [
        f"stddev_samp({stat}) {_over(PLAYER, SPREAD_WINDOW)} AS {stat}_sd20" for stat in STATS
    ]
    ten = [
        f"sum({stat}) {_over(PLAYER, EXPECTED_MINUTES_WINDOW)} AS {stat}_sum10" for stat in STATS
    ]
    career = [f"sum({stat}) {_over(PLAYER, None)} AS c_{stat}" for stat in BASE_STATS]
    season = [f"sum({stat}) {_over(PLAYER_SEASON, None)} AS s_{stat}" for stat in BASE_STATS]
    return f"""
        SELECT player_id, player_name, team_id, game_id, game_date, season, minutes,
               tgn AS tgn_after,
               count(*) {_over(PLAYER, None)}                       AS n_career,
               sum(minutes) {_over(PLAYER, None)}                   AS c_min,
               sum(minutes) {_over(PLAYER_SEASON, None)}            AS s_min,
               avg(minutes) {_over(PLAYER_SEASON, None)}            AS min_season_mean,
               count(*) {_over(PLAYER_TEAM, None)}                  AS team_n,
               stddev_samp(minutes) {_over(PLAYER, EXPECTED_MINUTES_WINDOW)} AS min_sd10,
               sum(minutes) {_over(PLAYER, EXPECTED_MINUTES_WINDOW)} AS min_sum10,
               sum(game_score) {_over(PLAYER, RATING_APPEARANCES)}  AS gs_sum82,
               sum(minutes) {_over(PLAYER, RATING_APPEARANCES)}     AS min_sum82,
               {", ".join(averages)},
               {", ".join(minutes)},
               {", ".join(spreads)},
               {", ".join(ten)},
               {", ".join(career)},
               {", ".join(season)},
               {_sums(ROLE_WINDOW, role_names, "x")}
        FROM appearances
    """


def league_sql() -> SqlText:
    """The league's per-minute rates over every earlier day (integer sums, so exact)."""
    return """
        SELECT game_date,
               sum(pts) OVER w AS lg_pts, sum(reb) OVER w AS lg_reb, sum(ast) OVER w AS lg_ast,
               sum(min100) OVER w AS lg_min100
        FROM (
            SELECT game_date, sum(pts) AS pts, sum(reb) AS reb, sum(ast) AS ast,
                   sum(CAST(round(minutes * 100) AS BIGINT)) AS min100
            FROM appearances GROUP BY game_date
        )
        WINDOW w AS (ORDER BY game_date ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW)
    """


def _career_rate(stat: str) -> SqlText:
    """Career rate per minute, shrunk toward the league's running rate."""
    league = f"(g.lg_{stat} / (g.lg_min100 / 100.0))"
    return (
        f"((coalesce(l.c_{stat}, 0) + {CAREER_SHRINK_MINUTES} * {league})"
        f" / (coalesce(l.c_min, 0) + {CAREER_SHRINK_MINUTES}))"
    )


def _season_rate(stat: str) -> SqlText:
    """This season's rate per minute, shrunk toward the career rate (zero minutes if a new season)."""
    same = "l.season = c.season"
    season_stat = f"CASE WHEN {same} THEN l.s_{stat} ELSE 0 END"
    season_min = f"CASE WHEN {same} THEN l.s_min ELSE 0 END"
    return (
        f"(({season_stat} + {SEASON_SHRINK_MINUTES} * {_career_rate(stat)})"
        f" / ({season_min} + {SEASON_SHRINK_MINUTES}))"
    )


def _rate_columns() -> list[SqlText]:
    """Blended per-36 rates, recent per-36 rates and the role rates over 20 games."""
    columns: list[str] = []
    for kind, builder in (("season", _season_rate), ("career", _career_rate)):
        for stat in BASE_STATS:
            columns.append(f"36.0 * {builder(stat)} AS {stat}_per36_{kind}")
        columns.append(
            "36.0 * (" + " + ".join(builder(stat) for stat in BASE_STATS) + f") AS pra_per36_{kind}"
        )
    for stat in STATS:
        columns.append(f"36.0 * l.{stat}_sum10 / nullif(l.min_sum10, 0) AS {stat}_per36_10")
    return columns


ROLE_COLUMNS: Final[tuple[SqlText, ...]] = (
    "100.0 * (l.x_fga + 0.44 * l.x_fta + l.x_tov) * (l.x_team_min / 5.0)"
    " / nullif(l.x_minutes * (l.x_team_fga + 0.44 * l.x_team_fta + l.x_team_tov), 0) AS usg20",
    "100.0 * l.x_oreb * (l.x_team_min / 5.0)"
    " / nullif(l.x_minutes * l.x_team_oreb_chances, 0) AS orb_pct20",
    "100.0 * l.x_dreb * (l.x_team_min / 5.0)"
    " / nullif(l.x_minutes * l.x_team_dreb_chances, 0) AS drb_pct20",
    "100.0 * l.x_ast / nullif((l.x_minutes / (l.x_team_min / 5.0)) * l.x_team_fgm - l.x_fgm, 0)"
    " AS ast_pct20",
    "l.x_pts / nullif(2.0 * (l.x_fga + 0.44 * l.x_fta), 0) AS ts_pct20",
    "l.x_fta / nullif(l.x_fga, 0) AS ft_rate20",
    "l.x_fg3a / nullif(l.x_fga, 0) AS fg3a_rate20",
    "36.0 * l.x_fga / nullif(l.x_minutes, 0) AS fga_per36_20",
    "36.0 * l.x_tov / nullif(l.x_minutes, 0) AS tov_per36_20",
)
"""Basketball-Reference's usage, rebound and assist percentages over the last 20 games' sums."""


def _slot_columns() -> SqlText:
    """Every per-slot column computed from the player's state ``l`` and the slot ``c``."""
    same_team = "l.team_id = c.team_id AND l.season = c.season"
    columns = [
        "coalesce(l.n_career, 0) AS n_prior",
        "l.min_mean_10 AS exp_min",
        "l.min_mean_3, l.min_mean_5, l.min_mean_20, l.min_sd10",
        "l.min_mean_5 - l.min_mean_20 AS min_trend",
        "CASE WHEN l.season = c.season THEN l.min_season_mean END AS min_season_mean",
        "l.minutes AS prev_min",
        *(f"l.{stat}_g{window}" for stat in STATS for window in FORM_WINDOWS),
        *(f"l.{stat}_sd20" for stat in STATS),
        *_rate_columns(),
        *ROLE_COLUMNS,
        f"36.0 * (l.gs_sum82 + {SHRINK_MINUTES} * {REPLACEMENT_GAME_SCORE} / 36.0)"
        f" / (l.min_sum82 + {SHRINK_MINUTES}) AS rating",
        f"least(date_diff('day', l.game_date, c.game_date) - 1, {MAX_REST_DAYS}) AS player_rest_days",
        "CAST(date_diff('day', l.game_date, c.game_date) = 1 AS INTEGER) AS player_b2b",
        f"CASE WHEN {same_team} THEN c.tgn - l.tgn_after - 1 ELSE 0 END AS games_missed_before",
        "CASE WHEN l.team_id = c.team_id THEN l.team_n ELSE 0 END AS team_tenure_games",
        f"CAST({same_team} AND c.game_date - l.game_date <= {POOL_DAYS} AS INTEGER) AS in_pool",
        "c.tgn",
    ]
    return ",\n               ".join(columns)


def _injury_filter(with_injuries: bool) -> SqlText:
    if not with_injuries:
        return "TRUE"
    return """NOT EXISTS (
                       SELECT 1 FROM silver.injury_absences AS i
                       WHERE i.game_id = c.game_id AND i.team_id = c.team_id
                         AND i.player_id = c.player_id)"""


def _slots_sql(with_injuries: bool) -> SqlText:
    """Every (team-game, player) the table describes, before the state is attached.

    ``available`` is whether he appears (played game) or the injury report does not rule him out
    (upcoming game). Pool players who did not appear in a played game, or are out for an upcoming
    one, are the *absent* slots the teammates-out columns sum.
    """
    return f"""
        appeared AS (
            SELECT game_id, team_id, opp_team_id, game_date, season, season_type, player_id,
                   player_name, played, TRUE AS available, TRUE AS is_appearance
            FROM appearances
        ),
        candidates AS (
            SELECT DISTINCT tg.game_id, tg.team_id, tg.opp_team_id, tg.game_date, tg.season,
                   tg.season_type, s.player_id, tg.played
            FROM team_games AS tg
            JOIN state AS s
              ON s.team_id = tg.team_id AND s.season = tg.season
             AND s.game_date < tg.game_date
             AND s.game_date >= tg.game_date - INTERVAL {POOL_DAYS} DAY
        ),
        pool AS (
            SELECT c.game_id, c.team_id, c.opp_team_id, c.game_date, c.season, c.season_type,
                   c.player_id, CAST(NULL AS VARCHAR) AS player_name, c.played,
                   CASE WHEN c.played THEN FALSE ELSE
                        {_injury_filter(with_injuries)}
                        AND (NOT EXISTS (SELECT 1 FROM bio AS b
                                         WHERE b.season = c.season AND b.player_id = c.player_id)
                             OR EXISTS (SELECT 1 FROM bio AS b
                                        WHERE b.season = c.season AND b.player_id = c.player_id
                                          AND b.team_id = c.team_id))
                   END AS available,
                   FALSE AS is_appearance
            FROM candidates AS c
            WHERE NOT (c.played AND EXISTS (
                SELECT 1 FROM appearances AS a
                WHERE a.game_id = c.game_id AND a.team_id = c.team_id
                  AND a.player_id = c.player_id))
        ),
        slots AS (
            SELECT * FROM appeared
            UNION ALL
            SELECT * FROM pool
        )
    """


def player_game_features_sql(spine: SqlText, with_injuries: bool = False) -> SqlText:
    """``gold.player_game_features`` for every game of ``spine`` (played and upcoming)."""
    return f"""
        WITH spine AS ({spine}),
        sides AS (
            SELECT game_id, game_date, season, season_type, home_team_id AS team_id,
                   away_team_id AS opp_team_id, played FROM spine
            UNION ALL
            SELECT game_id, game_date, season, season_type, away_team_id, home_team_id, played
            FROM spine
        ),
        team_games AS (
            SELECT *, row_number() OVER (PARTITION BY team_id, season
                                         ORDER BY game_date, game_id) AS tgn
            FROM sides
        ),
        raw_appearances AS ({appearances_sql()}),
        appearances AS (
            SELECT a.*, tg.tgn, tg.played
            FROM raw_appearances AS a
            JOIN team_games AS tg ON tg.game_id = a.game_id AND tg.team_id = a.team_id
        ),
        state AS ({state_sql()}),
        league AS ({league_sql()}),
        bio AS (
            SELECT season, player_id, team_id FROM bronze.nba_player_bio
        ),
        bio_player AS (
            SELECT season, player_id, min(age) AS age, min(height_inches) AS height_inches,
                   min(draft_year) AS draft_year
            FROM ({player_bio_sql()}) GROUP BY season, player_id
        ),
        first_season AS (
            SELECT player_id, min(season) AS first_season FROM raw_appearances GROUP BY player_id
        ),
        {_slots_sql(with_injuries)},
        slot_tgn AS (
            SELECT s.*, tg.tgn
            FROM slots AS s
            JOIN team_games AS tg ON tg.game_id = s.game_id AND tg.team_id = s.team_id
        ),
        with_state AS (
            SELECT c.game_id, c.team_id, c.opp_team_id AS opponent_team_id, c.game_date, c.season,
                   c.season_type, c.player_id, coalesce(c.player_name, l.player_name) AS player_name,
                   c.played, c.available, c.is_appearance,
                   {_slot_columns()}
            FROM slot_tgn AS c
            ASOF LEFT JOIN state AS l ON l.player_id = c.player_id AND c.game_date > l.game_date
            ASOF LEFT JOIN league AS g ON c.game_date > g.game_date
        ),
        with_bio AS (
            SELECT w.*,
                   b.age + (w.season - b.season) AS age,
                   b.height_inches,
                   w.season - coalesce(b.draft_year, fs.first_season) AS experience_years,
                   CAST(w.games_missed_before >= {FIRST_GAME_BACK_MISSED} AS INTEGER)
                       AS first_game_back,
                   CAST(w.n_prior >= {VETERAN_APPEARANCES}
                        AND w.team_tenure_games < {NEW_TEAM_GAMES} AS INTEGER) AS new_team,
                   w.exp_min / 48.0 * (w.rating - {REPLACEMENT_GAME_SCORE}) AS value
            FROM with_state AS w
            ASOF LEFT JOIN bio_player AS b ON b.player_id = w.player_id AND w.season >= b.season
            LEFT JOIN first_season AS fs
                   ON fs.player_id = w.player_id AND fs.first_season <= w.season
            WHERE w.is_appearance OR w.in_pool = 1
        ),
        rotation AS (
            SELECT game_id, team_id, player_id, available, usg20, exp_min, value
            FROM with_bio
            WHERE in_pool = 1 AND exp_min >= {ROTATION_MINUTES}
        ),
        ranks AS (
            SELECT game_id, team_id, player_id,
                   row_number() OVER (PARTITION BY game_id, team_id
                                      ORDER BY exp_min DESC, player_id) AS min_rank,
                   row_number() OVER (PARTITION BY game_id, team_id
                                      ORDER BY usg20 DESC NULLS LAST, player_id) AS usage_rank
            FROM rotation WHERE available
        ),
        stars AS (
            SELECT game_id, team_id, CAST(NOT available AS INTEGER) AS star_missing
            FROM (
                SELECT *, row_number() OVER (PARTITION BY game_id, team_id
                                             ORDER BY value DESC NULLS LAST, player_id) AS n
                FROM rotation
            )
            WHERE n = 1
        ),
        absent AS (
            SELECT w.game_id, w.team_id,
                   count(*)                                              AS missing_teammates,
                   sum(w.exp_min ORDER BY w.player_id)                   AS vacated_minutes,
                   sum(w.usg20 / 100.0 * w.exp_min / 48.0 ORDER BY w.player_id)
                                                                         AS vacated_usage,
                   sum(w.pts_per36_season * w.exp_min / 36.0 ORDER BY w.player_id)
                                                                         AS vacated_pts,
                   sum(w.reb_per36_season * w.exp_min / 36.0 ORDER BY w.player_id)
                                                                         AS vacated_reb,
                   sum(w.ast_per36_season * w.exp_min / 36.0 ORDER BY w.player_id)
                                                                         AS vacated_ast
            FROM with_bio AS w
            WHERE NOT w.available AND w.in_pool = 1 AND w.exp_min >= {ROTATION_MINUTES}
            GROUP BY w.game_id, w.team_id
        )
        SELECT w.* EXCLUDE (available, is_appearance, in_pool, tgn, value),
               CASE WHEN w.in_pool = 1
                    THEN CAST(coalesce(r.min_rank, 99) <= {STARTERS} AS INTEGER) END AS proj_starter,
               r.usage_rank                                              AS usage_rank_on_team,
               r.min_rank                                                AS min_rank_on_team,
               coalesce(a.vacated_minutes, 0)                            AS vacated_minutes,
               coalesce(a.vacated_usage, 0)                              AS vacated_usage,
               coalesce(a.vacated_pts, 0)                                AS vacated_pts,
               coalesce(a.vacated_reb, 0)                                AS vacated_reb,
               coalesce(a.vacated_ast, 0)                                AS vacated_ast,
               coalesce(a.missing_teammates, 0)                          AS missing_teammates,
               coalesce(st.star_missing, 0)                              AS star_teammate_missing
        FROM with_bio AS w
        LEFT JOIN ranks AS r USING (game_id, team_id, player_id)
        LEFT JOIN absent AS a USING (game_id, team_id)
        LEFT JOIN stars AS st USING (game_id, team_id)
        WHERE w.available
        ORDER BY w.game_date, w.game_id, w.team_id, w.player_id
    """


@atomic_build
def build_player_game_features(connection: duckdb.DuckDBPyConnection) -> int:
    """Create ``gold.player_game_features``, record it and run its quality gates."""
    has_upcoming = table_exists(connection, "silver", "upcoming_games")
    spine = game_spine_sql()
    if not has_upcoming:
        spine = spine.split("UNION ALL")[0]
    with_injuries = has_upcoming and table_exists(connection, "silver", "injury_absences")
    build = TableBuild(
        table=TABLE,
        layer="gold",
        sources=SOURCES,
        depends_on=(
            "silver.games",
            "silver.team_game",
            "bronze.nba_player_game_log",
            "bronze.nba_player_advanced",
            "bronze.nba_player_bio",
            *(("silver.upcoming_games",) if has_upcoming else ()),
            *(("silver.injury_absences",) if with_injuries else ()),
        ),
        builder=BUILDER_COMMAND,
    )
    rows = materialize_table(connection, build, player_game_features_sql(spine, with_injuries))
    enforce_quality_rules(connection, TABLE, quality_rules(connection, with_injuries))
    return rows


def quality_rules(
    connection: duckdb.DuckDBPyConnection, with_injuries: bool = False
) -> list[QualityRule]:
    """Unique grain, every appearance present, upcoming rows off the injury report, sane rates."""
    rows = count_rows(connection, TABLE)
    distinct = fetch_count(
        connection, f"SELECT count(*) FROM (SELECT DISTINCT game_id, player_id FROM {TABLE})"
    )
    appearances = fetch_count(
        connection,
        "SELECT count(*) FROM bronze.nba_player_game_log AS p JOIN silver.games USING (game_id) "
        "LEFT JOIN bronze.nba_player_advanced AS a "
        "ON a.game_id = p.game_id AND a.player_id = p.player_id "
        f"WHERE {played_minutes_sql()} > 0",
    )
    played = fetch_count(connection, f"SELECT count(*) FROM {TABLE} WHERE played")
    on_report = (
        fetch_count(
            connection,
            f"SELECT count(*) FROM {TABLE} AS t JOIN silver.injury_absences AS i "
            "ON i.game_id = t.game_id AND i.team_id = t.team_id AND i.player_id = t.player_id "
            "WHERE NOT t.played",
        )
        if with_injuries
        else 0
    )
    stat_columns = [f"{stat}_per36_{kind}" for stat in STATS for kind in ("season", "career")]
    bad_rates = fetch_count(
        connection,
        f"SELECT count(*) FROM {TABLE} WHERE exp_min > 48 OR exp_min < 0 OR "
        + " OR ".join(f"{c} < 0 OR {c} > {MAX_PER36}" for c in stat_columns),
    )
    return [
        QualityRule(
            check_name="one_row_per_game_player",
            passed=rows == distinct,
            detail=f"{rows} rows, {distinct} distinct (game, player) pairs",
        ),
        QualityRule(
            check_name="every_appearance_has_a_row",
            passed=played == appearances,
            detail=f"{played} played rows for {appearances} appearances with minutes",
        ),
        QualityRule(
            check_name="upcoming_rows_are_not_on_the_injury_report",
            passed=on_report == 0,
            detail=f"{on_report} upcoming rows for players the report rules out",
        ),
        QualityRule(
            check_name="rates_in_range",
            passed=bad_rates == 0,
            detail=f"{bad_rates} rows with minutes outside 0 to 48 or per-36 rates outside "
            f"0 to {MAX_PER36}",
        ),
    ]


def main(argv: list[str] | None = None) -> int:
    """Build ``gold.player_game_features``."""
    argparse.ArgumentParser(description="Build gold.player_game_features").parse_args(argv)
    with connect() as connection:
        rows = build_player_game_features(connection)
    print(f"{TABLE}: {rows:,} player-games")
    return 0


if __name__ == "__main__":
    sys.exit(main())
