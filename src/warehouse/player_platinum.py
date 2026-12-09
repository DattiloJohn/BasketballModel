"""Platinum layer for the player props: model-ready player-game rows, pre-game information only.

``platinum.player_game_features`` is ``gold.player_game_features`` (one row per game and player)
plus the moneyline model's team columns, each seen from the player's side:

* ``team_*`` is the player's team, ``opp_*`` and ``allowed_*`` the opposing team and defence;
* ``team_elo_prob``, ``elo_diff_team`` and ``abs_elo_diff`` carry the game script (a lopsided game
  cuts the starters' minutes);
* the spine adds ``is_home``, ``neutral_site`` and ``is_playoffs``.

The moneyline *close* and every prop price are never joined: they are benchmarks (README §4).

The allowlist ``meta.player_feature_columns`` is decided by provenance exactly like
``meta.feature_columns``: the identifiers known before tip-off plus every column a builder made.
``platinum.player_training_set`` adds the labels (``pts``, ``reb``, ``ast``, ``pra``,
``min_actual``, ``overtimes``) read from the box score inside the view, so they never enter the
allowlist; ``platinum.player_inference_set`` holds the upcoming rows.

CLI
---
    python -m src.warehouse.player_platinum    # build the table, the allowlist and both views
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from typing import Final, NamedTuple

import duckdb

from src.core.config import get_logger
from src.core.sql_helpers import SqlText, count_rows, fetch_count, table_exists
from src.features.player_availability import ROTATION_MINUTES
from src.features.player_bayes import TABLE_COLUMNS as BAYES_TABLE_COLUMNS
from src.features.player_extra import EXTRA_COLUMNS as EXTRA_TABLE_COLUMNS
from src.features.player_sources import played_minutes_sql
from src.features.player_tracking import TABLE as TRACKING_TABLE
from src.features.player_tracking import TRACKING_COLUMNS
from src.features.position_allowed import bucket_sql
from src.warehouse.warehouse import (
    NUMERIC_TYPES,
    TEAM_FEATURE_KEYS,
    connect,
    game_spine_sql,
)
from src.warehouse.warehouse_meta import (
    QualityRule,
    TableBuild,
    atomic_build,
    enforce_quality_rules,
    materialize_table,
)

logger = get_logger(__name__)

SOURCES: Final[tuple[str, ...]] = (
    "src/warehouse/player_platinum.py",
    "src/features/player_game_features.py",
    "src/features/position_allowed.py",
    "src/features/player_bayes.py",
    "src/features/player_sources.py",
)
BUILDER_COMMAND: Final[str] = "python -m src.warehouse.player_platinum"
TABLE: Final[str] = "platinum.player_game_features"
ALLOWLIST_TABLE: Final[str] = "meta.player_feature_columns"
TRAINING_VIEW: Final[str] = "platinum.player_training_set"
INFERENCE_VIEW: Final[str] = "platinum.player_inference_set"

PLAYER_SAFE_ID_COLUMNS: Final[tuple[str, ...]] = (
    "game_id",
    "game_date",
    "season",
    "season_type",
    "player_id",
    "player_name",
    "team_id",
    "opponent_team_id",
)
"""Identifiers and scheduling facts known before tip-off."""
PLAYER_SPINE_ONLY_COLUMNS: Final[frozenset[str]] = frozenset({"played"})
"""Bookkeeping columns, never model inputs."""


class TeamColumn(NamedTuple):
    """One team column joined to a player row: ``output = table.column`` of one side."""

    output: str
    table: str
    column: str
    side: str  # "team" (the player's team) or "opp" (the opponent)


TEAM_COLUMNS: Final[tuple[TeamColumn, ...]] = (
    TeamColumn("team_pace", "gold.team_form", "pace", "team"),
    TeamColumn("team_off_rating", "gold.team_form", "off_rating", "team"),
    TeamColumn("team_net_rating", "gold.team_form", "net_rating_shrunk", "team"),
    TeamColumn("team_rest_days", "gold.team_form", "rest_days", "team"),
    TeamColumn("team_b2b", "gold.team_form", "back_to_back", "team"),
    TeamColumn("team_games_last_7", "gold.team_form", "games_last_7_days", "team"),
    TeamColumn("team_missing_strength", "gold.team_availability", "missing_strength", "team"),
    TeamColumn("team_missing_minutes", "gold.team_availability", "missing_minutes", "team"),
    TeamColumn("team_star_missing", "gold.team_roster_detail", "star_missing", "team"),
    TeamColumn("team_tank_mode", "gold.team_standings", "tank_mode", "team"),
    TeamColumn("team_clinched", "gold.team_standings", "clinched", "team"),
    TeamColumn("opp_pace", "gold.team_form", "pace", "opp"),
    TeamColumn("opp_def_rating", "gold.team_form", "def_rating", "opp"),
    TeamColumn("opp_net_rating", "gold.team_form", "net_rating_shrunk", "opp"),
    TeamColumn("opp_drb_pct", "gold.team_form", "drb_pct", "opp"),
    TeamColumn("opp_orb_pct", "gold.team_form", "orb_pct", "opp"),
    TeamColumn("opp_efg_allowed", "gold.team_form", "opp_efg", "opp"),
    TeamColumn("opp_rest_days", "gold.team_form", "rest_days", "opp"),
    TeamColumn("opp_b2b", "gold.team_form", "back_to_back", "opp"),
    TeamColumn("opp_missing_strength", "gold.team_availability", "missing_strength", "opp"),
    TeamColumn("opp_missing_minutes", "gold.team_availability", "missing_minutes", "opp"),
    TeamColumn("opp_star_missing", "gold.team_roster_detail", "star_missing", "opp"),
)
"""The moneyline model's team columns a player prop reads, from the player's side."""
ALLOWED_TABLE: Final[str] = "gold.team_allowed"
"""Its columns all join from the opponent as ``allowed_*``."""
GAME_CONTEXT_COLUMNS: Final[tuple[str, ...]] = (
    "pace_product",
    "league_ortg_30d",
    "series_game",
    "elimination_game",
    "both_b2b",
)
"""``gold.game_context`` columns (one row per game) that enter as they are."""
POSITION_TABLE: Final[str] = "gold.team_allowed_by_position"
"""The opponent-vs-position columns: joined by the opponent and the player's height bucket."""


BAYES_TABLE: Final[str] = "gold.player_bayes_rates"
EXTRA_TABLE: Final[str] = "gold.player_extra_features"
"""The 200-ideas report's player columns (:mod:`src.features.player_extra`, 2026-11-16)."""


class OptionalJoin(NamedTuple):
    """A gold table joined to the player rows when it has been built (``{a}`` is its alias)."""

    table: str
    keys: tuple[str, ...]
    selects: tuple[str, ...]


OPTIONAL_JOINS: Final[tuple[OptionalJoin, ...]] = (
    OptionalJoin(
        BAYES_TABLE,
        ("game_id", "player_id"),
        tuple(f"{{a}}.{column}" for column in BAYES_TABLE_COLUMNS),
    ),
    OptionalJoin(
        "gold.game_kalman",
        ("game_id",),
        (
            "CASE WHEN s.home_team_id = p.team_id THEN {a}.kalman_margin "
            "ELSE -{a}.kalman_margin END AS team_kalman_margin",
            "abs({a}.kalman_margin) AS abs_kalman_margin",
            "{a}.kalman_margin_sd AS kalman_margin_sd",
        ),
    ),
    OptionalJoin(
        EXTRA_TABLE,
        ("game_id", "player_id"),
        tuple(f"{{a}}.{column}" for column in EXTRA_TABLE_COLUMNS),
    ),
    OptionalJoin(
        TRACKING_TABLE,
        ("game_id", "player_id"),
        tuple(f"{{a}}.{column}" for column in TRACKING_COLUMNS),
    ),
)
"""Tables built after the first prop models (the Bayesian rates and the Kalman margin): joined only
when they exist, so a warehouse without them builds the same table as before."""
UPSTREAMS: Final[tuple[str, ...]] = (
    "gold.player_game_features",
    POSITION_TABLE,
    "gold.team_strength",
    "gold.game_context",
    ALLOWED_TABLE,
    *sorted({column.table for column in TEAM_COLUMNS}),
)


def allowed_output(column: str) -> str:
    """``opp_reb_per100`` -> ``allowed_reb_per100`` (other columns just gain the prefix)."""
    return "allowed_" + column.removeprefix("opp_")


def player_platinum_sql(
    allowed_columns: Sequence[str],
    has_upcoming: bool,
    optional: Sequence[OptionalJoin] = (),
) -> SqlText:
    """``platinum.player_game_features``: the gold rows, with team context from the player's side.

    ``optional`` tables are left-joined on their keys and add their selects.
    """
    spine = game_spine_sql()
    if not has_upcoming:
        spine = spine.split("UNION ALL")[0]
    tables = sorted({column.table for column in TEAM_COLUMNS})
    joins = "\n        ".join(
        f"LEFT JOIN {table} AS {_alias(table, 'm')} "
        f"ON {_alias(table, 'm')}.game_id = p.game_id AND {_alias(table, 'm')}.team_id = p.team_id\n"
        f"        LEFT JOIN {table} AS {_alias(table, 'o')} "
        f"ON {_alias(table, 'o')}.game_id = p.game_id "
        f"AND {_alias(table, 'o')}.team_id = p.opponent_team_id"
        for table in tables
    )
    selected = [
        f"{_alias(column.table, 'm' if column.side == 'team' else 'o')}.{column.column} "
        f"AS {column.output}"
        for column in TEAM_COLUMNS
    ]
    selected += [f"ta_o.{column} AS {allowed_output(column)}" for column in allowed_columns]
    selected += [f"gc.{column}" for column in GAME_CONTEXT_COLUMNS]
    selected += [
        "pa.pos_pts_allowed AS opp_pos_pts",
        "pa.pos_reb_allowed AS opp_pos_reb",
        "pa.pos_ast_allowed AS opp_pos_ast",
        "pa.pos_pts_allowed + pa.pos_reb_allowed + pa.pos_ast_allowed AS opp_pos_pra",
    ]
    optional_joins = ""
    for position, extra in enumerate(optional):
        alias = f"x{position}"
        keys = " AND ".join(f"{alias}.{key} = p.{key}" for key in extra.keys)
        optional_joins += f"\n        LEFT JOIN {extra.table} AS {alias} ON {keys}"
        selected += [select.format(a=alias) for select in extra.selects]
    base = f"""
        SELECT p.*,
               CAST(s.home_team_id = p.team_id AS INTEGER)           AS is_home,
               CAST(s.neutral_site AS INTEGER)                      AS neutral_site,
               CAST(p.season_type = 'Playoffs' AS INTEGER)          AS is_playoffs,
               CASE WHEN s.home_team_id = p.team_id THEN t.elo_prob_home
                    ELSE 1 - t.elo_prob_home END                    AS team_elo_prob,
               CASE WHEN s.home_team_id = p.team_id THEN t.home_elo_pre - t.away_elo_pre
                    ELSE t.away_elo_pre - t.home_elo_pre END        AS elo_diff_team,
               abs(t.home_elo_pre - t.away_elo_pre)                 AS abs_elo_diff,
               {",\n               ".join(selected)}
        FROM gold.player_game_features AS p
        JOIN ({spine}) AS s USING (game_id)
        JOIN gold.team_strength AS t USING (game_id)
        LEFT JOIN gold.game_context AS gc USING (game_id)
        {joins}{optional_joins}
        LEFT JOIN {ALLOWED_TABLE} AS ta_o
               ON ta_o.game_id = p.game_id AND ta_o.team_id = p.opponent_team_id
        LEFT JOIN {POSITION_TABLE} AS pa
               ON pa.game_id = p.game_id AND pa.team_id = p.opponent_team_id
              AND pa.bucket = {bucket_sql("p.height_inches")}
    """
    if any(extra.table == BAYES_TABLE for extra in optional):
        return engineered_sql(base)
    return base + "\n        ORDER BY p.game_date, p.game_id, p.team_id, p.player_id\n"


def engineered_sql(base: SqlText) -> SqlText:
    """``base`` with the :data:`ENGINEERED_COLUMNS`, ordered as the platinum table is."""
    stats = ("pts", "reb", "ast")
    projections = ",\n               ".join(
        f"b.exp_min * b.bayes_{stat}_rate AS eng_{stat}_proj" for stat in stats
    )
    totals = ",\n               ".join(
        f"sum(eng_{stat}_proj ORDER BY player_id) FILTER (WHERE exp_min >= {ROTATION_MINUTES})"
        f" AS t_{stat}"
        for stat in stats
    )
    shares = ",\n           ".join(
        f"pr.eng_{stat}_proj / tm.t_{stat} AS eng_{stat}_share" for stat in stats
    )
    team = ",\n           ".join(f"tm.t_{stat} AS eng_team_proj_{stat}" for stat in stats)
    opponent = ",\n           ".join(f"op.t_{stat} AS eng_opp_proj_{stat}" for stat in stats)
    return f"""
        WITH base AS ({base}),
        proj AS (
            SELECT b.*,
               {projections},
               (b.team_pace + b.opp_pace) / 2 AS eng_pace_avg,
               b.exp_min * b.abs_elo_diff / 100 AS eng_blowout_min
            FROM base AS b
        ),
        team AS (
            SELECT game_id, team_id,
               {totals},
               sum(exp_min ORDER BY player_id) FILTER (WHERE exp_min >= {ROTATION_MINUTES}) AS t_min
            FROM proj GROUP BY game_id, team_id
        )
        SELECT pr.*,
           pr.eng_pts_proj + pr.eng_reb_proj + pr.eng_ast_proj AS eng_pra_proj,
           {shares},
           pr.exp_min / tm.t_min AS eng_min_share,
           {team},
           {opponent}
        FROM proj AS pr
        JOIN team AS tm ON tm.game_id = pr.game_id AND tm.team_id = pr.team_id
        LEFT JOIN team AS op ON op.game_id = pr.game_id AND op.team_id = pr.opponent_team_id
        ORDER BY pr.game_date, pr.game_id, pr.team_id, pr.player_id
    """


def _alias(table: str, side: str) -> str:
    return f"{table.split('.')[1]}_{side}"


def player_feature_columns(columns: Sequence[str]) -> list[str]:
    """Pre-tip-off columns of ``platinum.player_game_features``, decided by provenance.

    The identifiers are known before tip-off; every other column was made by a builder from
    earlier games. Labels never enter the table (the training view reads them from the box score),
    and the bookkeeping columns are left out.
    """
    identifiers = [column for column in PLAYER_SAFE_ID_COLUMNS if column in columns]
    engineered = [
        column
        for column in columns
        if column not in PLAYER_SAFE_ID_COLUMNS and column not in PLAYER_SPINE_ONLY_COLUMNS
    ]
    return identifiers + engineered


def serving_views_sql(allowed: Sequence[str]) -> list[SqlText]:
    """The two views: played rows with their labels, and upcoming rows."""
    selected = ", ".join(f"f.{column}" for column in allowed)
    training = f"""
        CREATE OR REPLACE VIEW {TRAINING_VIEW} AS
        SELECT {selected},
               l.pts, l.reb, l.ast, l.pts + l.reb + l.ast AS pra,
               {played_minutes_sql("a", "l")} AS min_actual,
               g.overtimes
        FROM {TABLE} AS f
        JOIN bronze.nba_player_game_log AS l ON l.game_id = f.game_id AND l.player_id = f.player_id
        LEFT JOIN bronze.nba_player_advanced AS a
               ON a.game_id = f.game_id AND a.player_id = f.player_id
        JOIN silver.games AS g ON g.game_id = f.game_id
        WHERE f.played
    """
    inference = f"""
        CREATE OR REPLACE VIEW {INFERENCE_VIEW} AS
        SELECT {selected} FROM {TABLE} AS f WHERE NOT f.played
    """
    return [training, inference]


def publish_allowlist(connection: duckdb.DuckDBPyConnection, allowed: Sequence[str]) -> None:
    """Write ``meta.player_feature_columns`` and (re)create the serving views."""
    connection.execute(f"CREATE OR REPLACE TABLE {ALLOWLIST_TABLE} (column_name VARCHAR)")
    connection.executemany(
        f"INSERT INTO {ALLOWLIST_TABLE} VALUES (?)", [[column] for column in allowed]
    )
    for statement in serving_views_sql(allowed):
        connection.execute(statement)


def allowed_columns_of(connection: duckdb.DuckDBPyConnection) -> list[str]:
    """The numeric non-key columns of ``gold.team_allowed``."""
    rows = connection.execute(f"DESCRIBE {ALLOWED_TABLE}").fetchall()
    return [
        str(name)
        for name, kind, *_ in rows
        if name not in TEAM_FEATURE_KEYS and str(kind).startswith(NUMERIC_TYPES)
    ]


@atomic_build
def build_player_platinum(connection: duckdb.DuckDBPyConnection) -> int:
    """Create the platinum player table, the allowlist and the views; run the quality gates."""
    has_upcoming = table_exists(connection, "silver", "upcoming_games")
    allowed = allowed_columns_of(connection)
    optional = [
        extra
        for extra in OPTIONAL_JOINS
        if table_exists(connection, *extra.table.split(".", maxsplit=1))
    ]
    build = TableBuild(
        table=TABLE,
        layer="platinum",
        sources=SOURCES,
        depends_on=(
            *UPSTREAMS,
            *(extra.table for extra in optional),
            "silver.games",
            *(("silver.upcoming_games",) if has_upcoming else ()),
        ),
        builder=BUILDER_COMMAND,
    )
    rows = materialize_table(
        connection, build, player_platinum_sql(allowed, has_upcoming, optional)
    )
    enforce_quality_rules(connection, TABLE, quality_rules(connection))
    columns = [row[0] for row in connection.execute(f"DESCRIBE {TABLE}").fetchall()]
    publish_allowlist(connection, player_feature_columns(columns))
    return rows


def quality_rules(connection: duckdb.DuckDBPyConnection) -> list[QualityRule]:
    """No join fanned out or dropped a row, and the game-script columns are present."""
    rows = count_rows(connection, TABLE)
    gold = count_rows(connection, "gold.player_game_features")
    distinct = fetch_count(
        connection, f"SELECT count(*) FROM (SELECT DISTINCT game_id, player_id FROM {TABLE})"
    )
    missing_elo = fetch_count(
        connection, f"SELECT count(*) FROM {TABLE} WHERE team_elo_prob IS NULL"
    )
    return [
        QualityRule(
            check_name="row_count_matches_gold",
            passed=rows == gold,
            detail=f"{rows} platinum rows for {gold} gold rows",
        ),
        QualityRule(
            check_name="one_row_per_game_player",
            passed=rows == distinct,
            detail=f"{rows} rows, {distinct} distinct (game, player) pairs",
        ),
        QualityRule(
            check_name="elo_present",
            passed=missing_elo == 0,
            detail=f"{missing_elo} rows without a team Elo probability",
        ),
    ]


def main(argv: list[str] | None = None) -> int:
    """Build the player platinum table, allowlist and views."""
    argparse.ArgumentParser(description="Build platinum.player_game_features").parse_args(argv)
    with connect() as connection:
        rows = build_player_platinum(connection)
    print(f"{TABLE}: {rows:,} player-games")
    return 0


if __name__ == "__main__":
    sys.exit(main())
