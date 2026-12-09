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
from typing import Any, Final, NamedTuple

import duckdb
import numpy as np
import pandas as pd
from numpy.typing import NDArray

from src.core.config import get_logger
from src.core.sql_helpers import SqlText, table_exists
from src.features.player_availability import ABSENCES, rotation_ctes
from src.features.player_sources import player_bio_sql
from src.warehouse.warehouse import connect, game_spine_sql
from src.warehouse.warehouse_meta import (
    QualityRule,
    TableBuild,
    atomic_build,
    enforce_quality_rules,
    materialize_frame,
)

logger = get_logger(__name__)

SOURCES: Final[tuple[str, ...]] = (
    "src/features/roster_detail.py",
    "src/features/player_availability.py",
    "src/features/player_sources.py",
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


def player_rows_sql(spine: SqlText, with_injuries: bool, absences: str = ABSENCES) -> SqlText:
    """One row per (team-game, rotation player) with every as-of fact the columns need.

    ``absences``: see :func:`~src.features.player_availability.rotation_ctes`.
    """
    window = f"ROWS BETWEEN {ADVANCED_GAMES - 1} PRECEDING AND CURRENT ROW"
    return f"""
        WITH {rotation_ctes(spine, with_injuries, absences)},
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
            FROM ({player_bio_sql()}) GROUP BY player_id, season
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


class Rotation(NamedTuple):
    """Rotation-player rows as arrays (missing values are ``NaN`` / ``NaT``)."""

    player_id: NDArray[np.int64]
    game_date: NDArray[np.datetime64]
    season: NDArray[np.float64]
    exp_min: NDArray[np.float64]
    rating: NDArray[np.float64]
    value: NDArray[np.float64]
    available: NDArray[np.bool_]
    onoff: NDArray[np.float64]
    ortg: NDArray[np.float64]
    usg: NDArray[np.float64]
    team_apps: NDArray[np.float64]
    first_team_date: NDArray[np.datetime64]
    prev_minutes: NDArray[np.float64]
    prev_date: NDArray[np.datetime64]
    prev_overtimes: NDArray[np.float64]
    minutes_3d: NDArray[np.float64]
    missed_team_games: NDArray[np.float64]
    age: NDArray[np.float64]
    height: NDArray[np.float64]
    draft_year: NDArray[np.float64]
    first_season: NDArray[np.float64]


def rotation_arrays(players: pd.DataFrame) -> Rotation:
    """The columns of :func:`player_rows_sql` rows the roll-up reads, as arrays."""

    def column(name: str) -> NDArray[Any]:
        values = players[name]
        if name == "player_id":
            return values.to_numpy(dtype=np.int64)
        if name == "available":
            return values.to_numpy(dtype=np.bool_)
        if name in ("game_date", "first_team_date", "prev_date"):
            return pd.to_datetime(values).to_numpy(dtype="datetime64[ns]")
        return pd.to_numeric(values).to_numpy(dtype=np.float64, na_value=np.nan)

    return Rotation(*(column(name) for name in Rotation._fields))


def _rows(rotation: Rotation, rows: NDArray[np.intp] | slice) -> Rotation:
    return Rotation._make(column[rows] for column in rotation)


def _total(values: NDArray[np.float64]) -> float:
    """The sum in row order, missing values as 0 (as ``Series.sum``)."""
    return float(np.where(np.isnan(values), 0.0, values).sum())


def _share(mask: NDArray[np.bool_], minutes: NDArray[np.float64]) -> float:
    total = _total(minutes)
    return _total(minutes[mask]) / total if total else np.nan


def _weighted(values: NDArray[np.float64], minutes: NDArray[np.float64]) -> float:
    known = ~np.isnan(values)
    total = _total(minutes[known])
    return _total(values[known] * minutes[known]) / total if total else np.nan


def _usage_ortg(available: Rotation) -> float:
    usage_weight = available.usg * available.exp_min
    known = ~np.isnan(available.ortg) & ~np.isnan(usage_weight)
    weight = _total(usage_weight[known])
    if not known.any() or weight <= 0:
        return np.nan
    return _total(usage_weight[known] * available.ortg[known]) / weight


def _roster_values(group: Rotation, available: Rotation) -> dict[str, float]:
    """The roster columns (who is available and who they are)."""
    # ties broken by value, then player id, so the same rows always give the same split
    top2 = np.lexsort((group.player_id, -group.value))[:2]
    season = float(group.season[0])
    day = group.game_date[0]
    drafted = ~np.isnan(available.draft_year)
    rookie = (available.draft_year == season) | (
        ~drafted & (available.first_season == season) & (season > 2010)
    )
    experience = np.where(drafted, season - available.draft_year, season - available.first_season)
    values = available.value[~np.isnan(available.value)]
    minutes = available.exp_min
    known_ratings = available.rating[~np.isnan(available.rating)]
    return {
        "star_missing": float(not bool(group.available[top2[0]])),
        "top2_missing_strength": _total(group.value[top2][~group.available[top2]]),
        "star_rating": float(known_ratings.max()) if len(known_ratings) else np.nan,
        "top3_available_strength": _total(np.sort(values)[::-1][:3]),
        "available_onoff_strength": _total(available.exp_min / 48 * available.onoff),
        "available_usage_ortg": _usage_ortg(available),
        "minutes_continuity": _share(available.team_apps >= CONTINUITY_GAMES, minutes),
        "new_player_minutes": _share(
            available.first_team_date >= day - np.timedelta64(NEW_PLAYER_DAYS, "D"), minutes
        ),
        "rookie_minutes": _share(rookie, minutes),
        "rotation_age": _weighted(available.age, minutes),
        "rotation_height": _weighted(available.height, minutes),
        "returning_strength": _total(
            available.value[available.missed_team_games >= RETURN_AFTER_MISSED]
        ),
        "rotation_experience": _weighted(experience, minutes),
    }


def _fatigue_values(group: Rotation, available: Rotation) -> dict[str, float]:
    """The starters / bench split and the fatigue columns."""
    by_minutes = np.lexsort((available.player_id, -available.value, -available.exp_min))
    starters, bench = by_minutes[:STARTERS], by_minutes[STARTERS:]
    star = np.lexsort((available.player_id, -available.value))[:1]
    day, previous = group.game_date[0], group.prev_date[0]
    back_to_back = not np.isnat(previous) and day - previous == np.timedelta64(1, "D")
    overtimes = 0.0 if np.isnan(group.prev_overtimes[0]) else float(group.prev_overtimes[0])
    return {
        "bench_strength": _total(available.value[bench]),
        "starters_strength": _total(available.value[starters]),
        "starters_minutes_last": _total(available.prev_minutes[starters]),
        "starters_minutes_3d": _total(available.minutes_3d[starters]),
        "heavy_minute_players": float((group.prev_minutes >= HEAVY_MINUTES).sum()),
        "star_b2b_minutes": float(available.prev_minutes[star[0]])
        if back_to_back and len(star)
        else 0.0,
        "rotation_ot_minutes": float(
            5 * overtimes * (group.prev_minutes >= OT_PLAYER_MINUTES).sum()
        ),
    }


def rotation_values(group: Rotation) -> dict[str, float]:
    """The columns for one team-game from its rotation players' arrays."""
    available = _rows(group, np.flatnonzero(group.available))
    return {**_roster_values(group, available), **_fatigue_values(group, available)}


def team_values(group: pd.DataFrame) -> dict[str, float]:
    """The columns for one team-game from its rotation players."""
    return rotation_values(rotation_arrays(group))


def roster_detail_frame(players: pd.DataFrame, team_games: pd.DataFrame) -> pd.DataFrame:
    """``gold.team_roster_detail`` rows: one per team-game (empty columns without a rotation)."""
    # each team-game's rows together, in the order given (the roll-up's float sums depend on it)
    players = players.sort_values(["game_id", "team_id"], kind="stable")
    game_ids, team_ids = players["game_id"].to_numpy(), players["team_id"].to_numpy()
    changed = (game_ids[1:] != game_ids[:-1]) | (team_ids[1:] != team_ids[:-1])
    starts = (
        np.concatenate([[0], np.flatnonzero(changed) + 1]) if len(players) else np.array([], int)
    )
    stops = np.append(starts[1:], len(players))
    rotation = rotation_arrays(players)
    rolled = [
        {
            "game_id": game_ids[start],
            "team_id": team_ids[start],
            **rotation_values(_rows(rotation, slice(start, stop))),
        }
        for start, stop in zip(starts.tolist(), stops.tolist(), strict=True)
    ]
    detail = pd.DataFrame(rolled, columns=["game_id", "team_id", *COLUMNS])
    return team_games.merge(detail, on=["game_id", "team_id"], how="left")


@atomic_build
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
    rows = materialize_frame(connection, build, frame)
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
