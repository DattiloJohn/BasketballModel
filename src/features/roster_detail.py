"""Roster detail and player fatigue entering each game (research report rows 58-76 and 99).

One row per team per game (played and upcoming), built on the same rotation rows as
``gold.team_availability`` (:func:`src.features.player_availability.rotation_ctes`): who plays is
who appeared (the injury report for upcoming games), and every player's expected minutes, rating
and value come from earlier appearances. Each rotation player also carries, as of the morning of
the game:

* his on-court net rating, offensive rating and usage over his previous :data:`ADVANCED_GAMES`
  appearances (``bronze.nba_player_advanced``, weighted by possessions; the net rating shrunk with
  :data:`ONOFF_SHRINK_POSSESSIONS` possessions of 0)
* his earlier appearances for this team and the date of his first
* his minutes in the team's previous game and in the three days before
* the team games he has missed since his last appearance for it
* his age, height and draft year for the season (``bronze.nba_player_bio``)

``gold.team_roster_detail`` columns (the available rotation unless said otherwise):

* roster: ``star_missing`` (the most valuable rotation player is out), ``top2_missing_strength``,
  ``star_rating``, ``top3_available_strength``, ``bench_strength`` (beyond the 5 with the most
  expected minutes), ``starters_strength`` (those 5), ``available_onoff_strength``,
  ``available_usage_ortg``, ``minutes_continuity`` (expected-minute share of players with 20+
  earlier games for the team), ``new_player_minutes`` (share of players who joined in the last 30
  days), ``rookie_minutes``, ``rotation_age``, ``rotation_height``, ``returning_strength``
  (players back from missing 3+ team games)
* fatigue: ``starters_minutes_last``, ``starters_minutes_3d``, ``heavy_minute_players`` (rotation
  players with 40+ minutes last game), ``star_b2b_minutes`` (the best player's minutes last game,
  on the second night of a back-to-back), ``rotation_ot_minutes`` (last game's overtime minutes ×
  rotation players who played 30+ in it)
* environment: ``rotation_experience`` (seasons since the draft, or since the first season in the
  logs for an undrafted player)

All settings are fixed in advance, not tuned.

CLI
---
    python -m src.features.roster_detail    # build gold.team_roster_detail
"""

from __future__ import annotations

import argparse
import sys
from datetime import timedelta
from typing import Final

import duckdb
import numpy as np
import pandas as pd

from src.core.config import get_logger
from src.core.sql_helpers import SqlText, table_exists
from src.features.player_availability import rotation_ctes
from src.warehouse.warehouse import connect, game_spine_sql
from src.warehouse.warehouse_meta import (
    QualityRule,
    TableBuild,
    enforce_quality_rules,
    materialize_table,
)

logger = get_logger(__name__)

SOURCES: Final[tuple[str, ...]] = (
    "src/features/roster_detail.py",
    "src/features/player_availability.py",
    "src/warehouse/warehouse.py",
)
BUILDER_COMMAND: Final[str] = "python -m src.features.roster_detail"
TABLE: Final[str] = "gold.team_roster_detail"
ADVANCED_GAMES: Final[int] = 82
ONOFF_SHRINK_POSSESSIONS: Final[float] = 2000.0
STARTERS: Final[int] = 5
CONTINUITY_GAMES: Final[int] = 20
NEW_PLAYER_DAYS: Final[int] = 30
RETURN_AFTER_MISSED: Final[int] = 3
HEAVY_MINUTES: Final[float] = 40.0
OT_PLAYER_MINUTES: Final[float] = 30.0
COLUMNS: Final[tuple[str, ...]] = (
    "star_missing", "top2_missing_strength", "star_rating", "top3_available_strength",
    "bench_strength", "starters_strength", "available_onoff_strength", "available_usage_ortg",
    "minutes_continuity", "new_player_minutes", "rookie_minutes", "rotation_age",
    "rotation_height", "returning_strength", "starters_minutes_last", "starters_minutes_3d",
    "heavy_minute_players", "star_b2b_minutes", "rotation_ot_minutes", "rotation_experience",
)  # fmt: skip


def player_rows_sql(spine: SqlText, with_injuries: bool) -> SqlText:
    """One row per (team-game, rotation player) with every as-of fact the columns need."""
    window = f"ROWS BETWEEN {ADVANCED_GAMES - 1} PRECEDING AND CURRENT ROW"
    return f"""
        WITH {rotation_ctes(spine, with_injuries)},
        appearances AS (
            SELECT p.player_id, p.team_id, p.game_id, g.game_date, g.season, p.min
            FROM bronze.nba_player_game_log AS p JOIN silver.games AS g USING (game_id)
        ),
        advanced AS (
            SELECT a.player_id, g.game_date,
                   sum(a.net_rating * a.poss) OVER w AS net_poss,
                   sum(a.off_rating * a.poss) OVER w AS off_poss,
                   sum(a.usg_pct * a.poss) OVER w AS usg_poss,
                   sum(a.poss) OVER w AS poss
            FROM bronze.nba_player_advanced AS a JOIN silver.games AS g USING (game_id)
            WINDOW w AS (PARTITION BY a.player_id ORDER BY g.game_date, a.game_id {window})
        ),
        team_apps AS (
            SELECT player_id, team_id, game_date,
                   count(*) OVER (PARTITION BY player_id, team_id ORDER BY game_date, game_id)
                       AS apps_after,
                   min(game_date) OVER (PARTITION BY player_id, team_id) AS first_team_date_all
            FROM appearances
        ),
        team_sequence AS (
            SELECT tg.*, row_number() OVER (PARTITION BY team_id ORDER BY game_date, game_id) AS idx,
                   lag(game_id) OVER (PARTITION BY team_id ORDER BY game_date, game_id) AS prev_game_id,
                   lag(game_date) OVER (PARTITION BY team_id ORDER BY game_date, game_id) AS prev_date
            FROM team_games AS tg
        ),
        first_season AS (
            SELECT player_id, min(season) AS first_season FROM appearances GROUP BY player_id
        ),
        bio AS (
            SELECT player_id, season, any_value(age) AS age, any_value(height_inches) AS height,
                   any_value(draft_year) AS draft_year
            FROM bronze.nba_player_bio GROUP BY player_id, season
        )
        SELECT r.game_id, r.team_id, r.game_date, ts.season, r.player_id, r.exp_min, r.rating,
               r.value, r.available,
               adv.net_poss / (adv.poss + {ONOFF_SHRINK_POSSESSIONS}) AS onoff,
               adv.off_poss / nullif(adv.poss, 0) AS ortg,
               adv.usg_poss / nullif(adv.poss, 0) AS usg,
               ta.apps_after AS team_apps, ta.game_date AS last_team_date,
               ta.first_team_date_all AS first_team_date,
               coalesce(prev.min, 0) AS prev_minutes, ts.prev_date,
               pg.overtimes AS prev_overtimes,
               (SELECT coalesce(sum(a3.min), 0) FROM appearances AS a3
                 WHERE a3.player_id = r.player_id
                   AND a3.game_date BETWEEN r.game_date - INTERVAL 3 DAY AND r.game_date - INTERVAL 1 DAY)
                   AS minutes_3d,
               ts.idx - last_seq.idx - 1 AS missed_team_games,
               bio.age, bio.height, bio.draft_year, fs.first_season
        FROM rotation AS r
        JOIN team_sequence AS ts ON ts.game_id = r.game_id AND ts.team_id = r.team_id
        ASOF LEFT JOIN advanced AS adv
               ON adv.player_id = r.player_id AND r.game_date > adv.game_date
        ASOF LEFT JOIN team_apps AS ta
               ON ta.player_id = r.player_id AND ta.team_id = r.team_id AND r.game_date > ta.game_date
        LEFT JOIN team_sequence AS last_seq
               ON last_seq.team_id = r.team_id AND last_seq.game_date = ta.game_date
        LEFT JOIN appearances AS prev
               ON prev.game_id = ts.prev_game_id AND prev.player_id = r.player_id
        LEFT JOIN silver.games AS pg ON pg.game_id = ts.prev_game_id
        LEFT JOIN bio ON bio.player_id = r.player_id AND bio.season = ts.season
        LEFT JOIN first_season AS fs ON fs.player_id = r.player_id
    """


def _share(mask: pd.Series[bool], minutes: pd.Series[float]) -> float:
    total = float(minutes.sum())
    return float(minutes[mask].sum() / total) if total else np.nan


def _weighted(values: pd.Series[float], minutes: pd.Series[float]) -> float:
    known = values.notna()
    total = float(minutes[known].sum())
    return float((values[known] * minutes[known]).sum() / total) if total else np.nan


def team_values(group: pd.DataFrame) -> dict[str, float]:
    """The columns for one team-game from its rotation players."""
    available = group[group["available"]]
    # ties broken by value, then player id, so the same rows always give the same split
    by_value = group.sort_values(["value", "player_id"], ascending=[False, True])
    by_minutes = available.sort_values(
        ["exp_min", "value", "player_id"], ascending=[False, False, True]
    )
    starters = by_minutes.head(STARTERS)
    bench = by_minutes.iloc[STARTERS:]
    day = group["game_date"].iloc[0]
    season = int(group["season"].iloc[0])
    star = available.sort_values(["value", "player_id"], ascending=[False, True]).head(1)
    rookie = (available["draft_year"] == season) | (
        available["draft_year"].isna() & (available["first_season"] == season) & (season > 2010)
    )
    experience = np.where(
        available["draft_year"].notna(),
        season - available["draft_year"],
        season - available["first_season"],
    )
    usage_weight = available["usg"] * available["exp_min"]
    known_ortg = available["ortg"].notna() & usage_weight.notna()
    back_to_back = pd.notna(group["prev_date"].iloc[0]) and (
        pd.Timestamp(day) - pd.Timestamp(group["prev_date"].iloc[0]) == pd.Timedelta(days=1)
    )
    minutes = available["exp_min"]
    return {
        "star_missing": float(not bool(by_value["available"].iloc[0])),
        "top2_missing_strength": float(
            by_value.head(2).loc[~by_value.head(2)["available"], "value"].sum()
        ),
        "star_rating": float(available["rating"].max()) if len(available) else np.nan,
        "top3_available_strength": float(available["value"].nlargest(3).sum()),
        "bench_strength": float(bench["value"].sum()),
        "starters_strength": float(starters["value"].sum()),
        "available_onoff_strength": float((available["exp_min"] / 48 * available["onoff"]).sum()),
        "available_usage_ortg": float(
            (usage_weight[known_ortg] * available.loc[known_ortg, "ortg"]).sum()
            / usage_weight[known_ortg].sum()
        )
        if known_ortg.any() and usage_weight[known_ortg].sum() > 0
        else np.nan,
        "minutes_continuity": _share(available["team_apps"].fillna(0) >= CONTINUITY_GAMES, minutes),
        "new_player_minutes": _share(
            pd.to_datetime(available["first_team_date"])
            >= pd.Timestamp(day - timedelta(days=NEW_PLAYER_DAYS)),
            minutes,
        ),
        "rookie_minutes": _share(rookie, minutes),
        "rotation_age": _weighted(available["age"], minutes),
        "rotation_height": _weighted(available["height"], minutes),
        "returning_strength": float(
            available.loc[available["missed_team_games"] >= RETURN_AFTER_MISSED, "value"].sum()
        ),
        "starters_minutes_last": float(starters["prev_minutes"].sum()),
        "starters_minutes_3d": float(starters["minutes_3d"].sum()),
        "heavy_minute_players": float((group["prev_minutes"] >= HEAVY_MINUTES).sum()),
        "star_b2b_minutes": float(star["prev_minutes"].iloc[0])
        if back_to_back and len(star)
        else 0.0,
        "rotation_ot_minutes": float(
            5
            * (group["prev_overtimes"].fillna(0).iloc[0])
            * (group["prev_minutes"] >= OT_PLAYER_MINUTES).sum()
        ),
        "rotation_experience": _weighted(
            pd.Series(experience, index=available.index, dtype=float), minutes
        ),
    }


def roster_detail_frame(players: pd.DataFrame, team_games: pd.DataFrame) -> pd.DataFrame:
    """``gold.team_roster_detail`` rows: one per team-game (empty columns without a rotation)."""
    rolled = [
        {"game_id": game_id, "team_id": team_id, **team_values(group)}
        for (game_id, team_id), group in players.groupby(["game_id", "team_id"], sort=False)
    ]
    detail = pd.DataFrame(rolled, columns=["game_id", "team_id", *COLUMNS])
    return team_games.merge(detail, on=["game_id", "team_id"], how="left")


def build_roster_detail(connection: duckdb.DuckDBPyConnection) -> int:
    """Create ``gold.team_roster_detail``, record it and run its quality gates."""
    has_upcoming = table_exists(connection, "silver", "upcoming_games")
    spine = game_spine_sql()
    if not has_upcoming:
        spine = spine.split("UNION ALL")[0]
    with_injuries = has_upcoming and table_exists(connection, "silver", "injury_absences")
    # a fixed row order (sorted here, not in SQL, where ORDER BY slows the query badly): the
    # roll-up's float sums depend on it, and a build must be bit-for-bit reproducible
    players = (
        connection.execute(player_rows_sql(spine, with_injuries))
        .df()
        .sort_values(["game_id", "team_id", "player_id"], kind="stable")
        .reset_index(drop=True)
    )
    team_games = connection.execute(f"""
        WITH spine AS ({spine})
        SELECT game_id, home_team_id AS team_id, game_date, season FROM spine
        UNION ALL SELECT game_id, away_team_id, game_date, season FROM spine
    """).df()
    frame = roster_detail_frame(players, team_games)
    build = TableBuild(
        table=TABLE,
        layer="gold",
        sources=SOURCES,
        depends_on=(
            "silver.games",
            "bronze.nba_player_game_log",
            "bronze.nba_player_advanced",
            "bronze.nba_player_bio",
            *(("silver.upcoming_games",) if has_upcoming else ()),
            *(("silver.injury_absences",) if with_injuries else ()),
        ),
        builder=BUILDER_COMMAND,
    )
    connection.register("_roster_detail", frame)
    try:
        rows = materialize_table(connection, build, "SELECT * FROM _roster_detail")
    finally:
        connection.unregister("_roster_detail")
    enforce_quality_rules(connection, TABLE, quality_rules(frame, len(team_games)))
    return rows


def quality_rules(frame: pd.DataFrame, team_games: int) -> list[QualityRule]:
    """One row per team-game; shares inside [0, 1]; ages plausible."""
    shares = frame[["minutes_continuity", "new_player_minutes", "rookie_minutes"]]
    bad_shares = int(((shares < 0) | (shares > 1)).sum().sum())
    ages = frame["rotation_age"].dropna()
    return [
        QualityRule(
            check_name="one_row_per_team_game",
            passed=len(frame) == team_games,
            detail=f"{len(frame)} rows for {team_games} team-games",
        ),
        QualityRule(
            check_name="shares_inside_0_1", passed=bad_shares == 0, detail=f"{bad_shares} values"
        ),
        QualityRule(
            check_name="ages_plausible",
            passed=bool(ages.between(18, 45).all()),
            detail=f"rotation_age in [{ages.min():.1f}, {ages.max():.1f}]",
        ),
    ]


def main(argv: list[str] | None = None) -> int:
    """Build ``gold.team_roster_detail``."""
    argparse.ArgumentParser(description="Build gold.team_roster_detail").parse_args(argv)
    with connect() as connection:
        rows = build_roster_detail(connection)
    print(f"{TABLE}: {rows:,} team-games")
    return 0


if __name__ == "__main__":
    sys.exit(main())
