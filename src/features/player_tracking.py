"""Player tracking inputs for the props (200-ideas report, ideas 138 and 139).

One row per row of ``gold.player_game_features`` (played and upcoming), from
``bronze.nba_player_tracking`` (2013-14 on).

**Every rate is measured against the same game's total**, so ``1.0`` is the average player on the
floor that night: ``sum(x) / sum(minutes * game_x / game_minutes)`` over his last
:data:`WINDOW` tracked appearances. The tracking provider's levels move (rebound chances per 36
fell from 13.6 in 2013-14 to 9.8 in 2025-26, with 755 games of that season far below the rest),
and a within-game share is unaffected when a game's counts are all scaled alike (the 2025-26 fault
is not quite uniform: bigs' chance share ran about 4% low and guards' 7% high). Games recorded as
all zeros are left out.

* **Idea 139, rebounding.** ``trk_{reb,oreb,dreb}_chance_idx``; ``trk_reb_conv_idx`` (rebounds
  per chance, against the game's); ``trk_exp_game_reb``: both teams' mean rebounds in their games
  (both sides, last :data:`TEAM_WINDOW`), the expected misses; ``trk_reb_proj`` = chance index ×
  conversion × expected rebounds per player-minute × expected minutes.
* **Idea 138, playmaking.** The box score has no potential assists, so passing stands in:
  ``trk_touch_idx``, ``trk_pass_idx``, ``trk_ast_per_pass_idx``, ``trk_hockey_ast_idx``
  (secondary and free-throw assists); ``trk_mates_efg``: the expected effective FG% of his
  rotation teammates in this game, weighted by their expected attempts; ``trk_ast_proj`` = pass
  index × assists per pass × his team's assists per player-minute × expected minutes.
* ``trk_open_shot_idx``: the uncontested share of his field-goal attempts against the game's.

Everything comes from dates before the game; ``trk_mates_efg`` also uses who appears, for
rotation players only (README §4). The daily update does not load tracking, so this table is
rebuilt by hand and an upcoming game without it has no tracking inputs.

CLI
---
    python -m src.features.player_tracking    # after src.nba.load_tracking
"""

from __future__ import annotations

import sys
from typing import Final

import duckdb
import pandas as pd

from src.core.config import get_logger
from src.core.sql_helpers import SqlText, count_rows
from src.features.player_availability import ROTATION_MINUTES
from src.warehouse.warehouse import connect
from src.warehouse.warehouse_meta import (
    QualityRule,
    TableBuild,
    atomic_build,
    enforce_quality_rules,
    materialize_frame,
    range_rule,
)

logger = get_logger(__name__)

TABLE: Final[str] = "gold.player_tracking_features"
SOURCE_TABLE: Final[str] = "gold.player_game_features"
EXTRA_TABLE: Final[str] = "gold.player_extra_features"
TRACKING_TABLE: Final[str] = "bronze.nba_player_tracking"
BUILDER_COMMAND: Final[str] = "python -m src.features.player_tracking"
SOURCES: Final[tuple[str, ...]] = ("src/features/player_tracking.py",)

WINDOW: Final[int] = 20
"""Tracked appearances behind each index (the role rates' window)."""
TEAM_WINDOW: Final[int] = 15
"""Team games behind the expected rebounds and assists."""
GAME_PLAYER_MINUTES: Final[float] = 480.0
TEAM_PLAYER_MINUTES: Final[float] = 240.0

MINUTE_INDEXES: Final[dict[str, str]] = {
    "trk_reb_chance_idx": "reb_chances",
    "trk_oreb_chance_idx": "oreb_chances",
    "trk_dreb_chance_idx": "dreb_chances",
    "trk_touch_idx": "touches",
    "trk_pass_idx": "passes",
    "trk_hockey_ast_idx": "hockey_ast",
}
"""Column -> the count whose per-minute rate is compared with the game's."""
RATIO_INDEXES: Final[dict[str, tuple[str, str]]] = {
    "trk_reb_conv_idx": ("reb", "reb_chances"),
    "trk_ast_per_pass_idx": ("ast", "passes"),
    "trk_open_shot_idx": ("uncontested_fga", "tracked_fga"),
}
"""Column -> (successes, chances) whose ratio is compared with the game's."""

REBOUNDING_COLUMNS: Final[tuple[str, ...]] = (
    "trk_reb_chance_idx", "trk_oreb_chance_idx", "trk_dreb_chance_idx", "trk_reb_conv_idx",
    "trk_exp_game_reb", "trk_reb_proj",
)  # fmt: skip
PLAYMAKING_COLUMNS: Final[tuple[str, ...]] = (
    "trk_touch_idx", "trk_pass_idx", "trk_ast_per_pass_idx", "trk_hockey_ast_idx",
    "trk_mates_efg", "trk_ast_proj",
)  # fmt: skip
TRACKING_COLUMNS: Final[tuple[str, ...]] = (
    *REBOUNDING_COLUMNS,
    *PLAYMAKING_COLUMNS,
    "trk_open_shot_idx",
)


def appearances_sql() -> SqlText:
    """Every tracked appearance with its box rebounds and assists, in player and date order.

    A game whose players have no touches or no rebound chances at all was not tracked.
    """
    return f"""
        WITH tracked AS (
            SELECT game_id FROM {TRACKING_TABLE}
            GROUP BY game_id HAVING sum(touches) > 0 AND sum(reb_chances) > 0
        )
        SELECT t.player_id, t.game_id, g.game_date, t.minutes,
               t.reb_chances, t.oreb_chances, t.dreb_chances, t.touches, t.passes,
               t.secondary_assists + t.ft_assists AS hockey_ast,
               b.reb, b.ast, t.uncontested_fga,
               t.contested_fga + t.uncontested_fga AS tracked_fga
        FROM {TRACKING_TABLE} AS t
        JOIN tracked USING (game_id)
        JOIN silver.games AS g USING (game_id)
        JOIN bronze.nba_player_game_log AS b
          ON b.game_id = t.game_id AND b.player_id = t.player_id
        ORDER BY t.player_id, g.game_date, t.game_id
    """


def index_state(app: pd.DataFrame) -> pd.DataFrame:
    """Each index after each appearance (``app`` in player, date order, this one included)."""
    counts = sorted(
        {"minutes", *MINUTE_INDEXES.values(), *(c for pair in RATIO_INDEXES.values() for c in pair)}
    )
    game = app.groupby("game_id")[counts].transform("sum")
    terms = app[["player_id"]].copy()
    parts: dict[str, tuple[str, str]] = {}
    for column, count in MINUTE_INDEXES.items():
        terms[count] = app[count]
        terms[f"avg_{count}"] = app["minutes"] * game[count] / game["minutes"]
        parts[column] = (count, f"avg_{count}")
    for column, (made, chances) in RATIO_INDEXES.items():
        terms[made] = app[made]
        rate = game[made] / game[chances].where(game[chances] > 0)
        terms[f"avg_{column}"] = (app[chances] * rate).fillna(0.0)
        parts[column] = (made, f"avg_{column}")
    values = [column for column in terms.columns if column != "player_id"]
    summed = (
        terms.groupby("player_id", sort=False)[values]
        .rolling(WINDOW, min_periods=1)
        .sum()
        .reset_index(level=0, drop=True)
        .sort_index()
    )
    out = app[["player_id", "game_date"]].copy()
    for column, (top, bottom) in parts.items():
        out[column] = summed[top] / summed[bottom].where(summed[bottom] > 0)
    return out


def team_state(team_games: pd.DataFrame) -> pd.DataFrame:
    """Each team's mean game rebounds (both sides) and own assists after each of its games.

    ``team_games`` holds ``team_id``, ``game_date``, ``game_reb`` and ``ast`` in team, date order.
    """
    means = (
        team_games.groupby("team_id", sort=False)[["game_reb", "ast"]]
        .rolling(TEAM_WINDOW, min_periods=1)
        .mean()
        .reset_index(level=0, drop=True)
        .sort_index()
    )
    return team_games[["team_id", "game_date"]].assign(
        exp_game_reb=means["game_reb"], exp_team_ast=means["ast"]
    )


def teammates_efg(targets: pd.DataFrame) -> pd.Series[float]:
    """The attempt-weighted expected eFG% of each row's rotation teammates in the same game.

    ``targets`` holds ``game_id``, ``team_id``, ``exp_min``, ``fga_per36_20``, ``fg3a_rate20``,
    ``fg2_pct_stab`` and ``fg3_pct_stab``.
    """
    threes = targets["fg3a_rate20"]
    efg = (1 - threes) * targets["fg2_pct_stab"] + 1.5 * threes * targets["fg3_pct_stab"]
    attempts = targets["fga_per36_20"] * targets["exp_min"] / 36.0
    counted = attempts.where((targets["exp_min"] >= ROTATION_MINUTES) & efg.notna(), 0.0)
    counted = counted.fillna(0.0)
    made = counted * efg.fillna(0.0)
    keys = [targets["game_id"], targets["team_id"]]
    others = counted.groupby(keys).transform("sum") - counted
    others_made = made.groupby(keys).transform("sum") - made
    result: pd.Series[float] = others_made / others.where(others > 1e-9)
    return result


def _as_of(rows: pd.DataFrame, state: pd.DataFrame, by: str) -> pd.DataFrame:
    """``rows`` with the latest ``state`` of ``by`` from a date before each row's."""
    return pd.merge_asof(
        rows.astype({by: "int64"}).sort_values("game_date", kind="stable"),
        state.astype({by: "int64"}).sort_values("game_date", kind="stable"),
        on="game_date",
        by=by,
        allow_exact_matches=False,
    )


def tracking_features(
    targets: pd.DataFrame, app: pd.DataFrame, team_games: pd.DataFrame
) -> pd.DataFrame:
    """Every tracking column for every target row, from games on earlier dates."""
    rows = targets.sort_values(["game_id", "team_id", "player_id"], ignore_index=True)
    rows = rows.assign(trk_mates_efg=teammates_efg(rows))
    joined = _as_of(rows, index_state(app), "player_id")
    teams = team_state(team_games)
    joined = _as_of(joined, teams, "team_id")
    opponent = teams[["team_id", "game_date", "exp_game_reb"]].rename(
        columns={"team_id": "opponent_team_id", "exp_game_reb": "opp_game_reb"}
    )
    joined = _as_of(joined, opponent, "opponent_team_id")
    joined["trk_exp_game_reb"] = (joined["exp_game_reb"] + joined["opp_game_reb"]) / 2
    joined["trk_reb_proj"] = (
        joined["trk_reb_chance_idx"]
        * joined["trk_reb_conv_idx"]
        * joined["trk_exp_game_reb"]
        / GAME_PLAYER_MINUTES
        * joined["exp_min"]
    )
    joined["trk_ast_proj"] = (
        joined["trk_pass_idx"]
        * joined["trk_ast_per_pass_idx"]
        * joined["exp_team_ast"]
        / TEAM_PLAYER_MINUTES
        * joined["exp_min"]
    )
    return joined[["game_id", "player_id", *TRACKING_COLUMNS]].sort_values(
        ["game_id", "player_id"], ignore_index=True
    )


def tracking_frame(connection: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    """Read the inputs and build every row of ``gold.player_tracking_features``."""
    targets = connection.execute(
        f"""
        SELECT p.game_id, p.player_id, p.team_id, p.opponent_team_id, p.game_date, p.exp_min,
               p.fga_per36_20, p.fg3a_rate20, e.fg2_pct_stab, e.fg3_pct_stab
        FROM {SOURCE_TABLE} AS p
        LEFT JOIN {EXTRA_TABLE} AS e USING (game_id, player_id)
        ORDER BY p.game_id, p.player_id
        """
    ).df()
    team_games = connection.execute(
        "SELECT team_id, game_date, reb + opp_reb AS game_reb, ast FROM silver.team_game "
        "ORDER BY team_id, game_date, game_id"
    ).df()
    return tracking_features(targets, connection.execute(appearances_sql()).df(), team_games)


def quality_rules(frame: pd.DataFrame, source_rows: int) -> list[QualityRule]:
    """One row per source row, and indexes centred where an average player sits.

    The level checks apply once any row has a tracked appearance behind it (none before 2013-14,
    as in the truncation check's early cutoffs).
    """
    rules = [
        QualityRule(
            check_name="one_row_per_player_game",
            passed=len(frame) == source_rows
            and not frame.duplicated(["game_id", "player_id"]).any(),
            detail=f"{len(frame)} rows for {source_rows} player-games",
        )
    ]
    if frame["trk_reb_chance_idx"].notna().any():
        levels = {
            "trk_reb_chance_idx": (0.8, 1.2),
            "trk_pass_idx": (0.8, 1.2),
            "trk_reb_conv_idx": (0.8, 1.2),
            "trk_exp_game_reb": (75.0, 100.0),
            "trk_mates_efg": (0.45, 0.58),
        }
        rules += [
            range_rule(f"mean_{column}", float(frame[column].mean()), low, high)
            for column, (low, high) in levels.items()
        ]
    return rules


@atomic_build
def build_player_tracking(connection: duckdb.DuckDBPyConnection) -> int:
    """Create ``gold.player_tracking_features``, record it and run its quality gates."""
    frame = tracking_frame(connection)
    build = TableBuild(
        table=TABLE,
        layer="gold",
        sources=SOURCES,
        depends_on=(
            TRACKING_TABLE,
            SOURCE_TABLE,
            EXTRA_TABLE,
            "silver.games",
            "silver.team_game",
            "bronze.nba_player_game_log",
        ),
        builder=BUILDER_COMMAND,
    )
    written = materialize_frame(connection, build, frame)
    enforce_quality_rules(
        connection, TABLE, quality_rules(frame, count_rows(connection, SOURCE_TABLE))
    )
    return written


def main(argv: list[str] | None = None) -> int:
    """Build the player tracking features."""
    with connect() as connection:
        rows = build_player_tracking(connection)
    print(f"{TABLE}: {rows:,} player-games")
    return 0


if __name__ == "__main__":
    sys.exit(main())
