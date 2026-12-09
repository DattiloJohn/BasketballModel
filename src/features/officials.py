"""Referee crews' tendencies (200-ideas 69), from the officials of each game's box-score summary.

For each official, his earlier games give three tendencies, each shrunk toward 0 with
:data:`~src.research.game_detail_features.OFFICIAL_SHRINK` games at the league mean (settings
registered 2026-12-04 before scoring):

* ``home_edge``: home wins above the pre-game Elo probability;
* ``fouls_above``: personal fouls per game (both teams) above the league's mean over the
  :data:`LEAGUE_DAYS` days before that game (so the league's drift over the years is not read as
  a tendency);
* ``pace_above``: possessions per game above the league's mean over the same days.

A game's crew columns are its officials' means (an official with no earlier game counts 0):
``crew_home_edge``, ``crew_fouls_above``, ``crew_pace_above``. An official's games are before the
game by construction: he works one game a day.

**Live use is not covered.** The crews come from the box-score summary of played games; upcoming
games have none (their columns are empty) until the league's 9 am assignment is fetched on game
day (idea 4's live half, not built). The columns are a backtest of the idea only.

``gold.game_officials``: one row per game, played and upcoming.

CLI
---
    python -m src.features.officials    # build gold.game_officials
"""

from __future__ import annotations

import argparse
import sys
from typing import Final

import duckdb
import numpy as np
import pandas as pd

from src.core.config import get_logger
from src.core.sql_helpers import table_exists
from src.research.game_detail_features import OFFICIAL_SHRINK
from src.warehouse.warehouse import connect, game_spine_sql
from src.warehouse.warehouse_meta import (
    QualityRule,
    TableBuild,
    atomic_build,
    enforce_quality_rules,
    materialize_frame,
)

logger = get_logger(__name__)

TABLE: Final[str] = "gold.game_officials"
SOURCES: Final[tuple[str, ...]] = (
    "src/features/officials.py",
    "src/research/game_detail_features.py",
    "src/warehouse/warehouse.py",
)
BUILDER_COMMAND: Final[str] = "python -m src.features.officials"
TENDENCIES: Final[tuple[str, ...]] = ("home_edge", "fouls_above", "pace_above")
COLUMNS: Final[tuple[str, ...]] = tuple(f"crew_{name}" for name in TENDENCIES)
LEAGUE_DAYS: Final[int] = 365
"""Days of league games behind the mean a game's fouls and pace are measured against."""
GAMES_SQL: Final[str] = """
    SELECT g.game_id, g.game_date, CAST(g.home_score > g.away_score AS DOUBLE) AS home_win,
           s.elo_prob_home AS expected,
           sum(t.pf) AS fouls,
           avg(t.fga - t.oreb + t.tov + 0.44 * t.fta) AS possessions
    FROM silver.games AS g
    JOIN gold.team_strength AS s USING (game_id)
    JOIN silver.team_game AS t USING (game_id)
    GROUP BY ALL
    ORDER BY g.game_date, g.game_id
"""
OFFICIALS_SQL: Final[str] = """
    SELECT DISTINCT game_id, official_id FROM bronze.nba_officials ORDER BY game_id, official_id
"""


def game_deviations(games: pd.DataFrame) -> pd.DataFrame:
    """Each played game's residual and its fouls and pace against the league's trailing mean.

    The trailing mean is over games of the :data:`LEAGUE_DAYS` days before the game's date (not
    the day itself); a game with none before it gets no deviation.
    """
    ordered = games.sort_values(["game_date", "game_id"]).reset_index(drop=True)
    dates = pd.to_datetime(ordered["game_date"]).to_numpy()
    out = ordered[["game_id", "game_date"]].assign(
        residual=ordered["home_win"] - ordered["expected"]
    )
    for column, name in (("fouls", "fouls_dev"), ("possessions", "pace_dev")):
        cumulative = np.concatenate([[0.0], ordered[column].to_numpy(dtype=float).cumsum()])
        start = np.searchsorted(dates, dates - np.timedelta64(LEAGUE_DAYS, "D"))
        end = np.searchsorted(dates, dates)  # the first game of the same date
        count = end - start
        mean = np.where(
            count > 0, (cumulative[end] - cumulative[start]) / np.maximum(count, 1), np.nan
        )
        out[name] = ordered[column].to_numpy(dtype=float) - mean
    return out


def crew_tendencies(
    spine: pd.DataFrame, crews: pd.DataFrame, deviations: pd.DataFrame
) -> pd.DataFrame:
    """One row per spine game: its crew's mean shrunk tendencies from earlier dates only."""
    rows = crews.merge(spine[["game_id", "game_date"]], on="game_id").merge(
        deviations[["game_id", "residual", "fouls_dev", "pace_dev"]], on="game_id", how="left"
    )
    sums = ["games", "residual", "fouls_dev", "pace_dev"]
    complete = rows[["residual", "fouls_dev", "pace_dev"]].notna().all(axis=1)
    rows = rows.assign(games=complete.astype(float))
    rows[sums[1:]] = rows[sums[1:]].where(complete, 0.0)  # a partly known game counts for none
    daily = rows.groupby(["official_id", "game_date"])[sums].sum().sort_index()
    before = (daily.groupby(level="official_id").cumsum() - daily).reset_index()
    joined = rows[["game_id", "official_id", "game_date"]].merge(
        before, on=["official_id", "game_date"], how="left"
    )
    for name, column in zip(TENDENCIES, sums[1:], strict=True):
        joined[name] = joined[column] / (joined["games"] + OFFICIAL_SHRINK)
    crew = joined.groupby("game_id", as_index=False)[list(TENDENCIES)].mean()
    crew = crew.rename(columns={name: f"crew_{name}" for name in TENDENCIES})
    return spine[["game_id"]].merge(crew, on="game_id", how="left", validate="one_to_one")


def quality_rules(frame: pd.DataFrame, spine: pd.DataFrame) -> list[QualityRule]:
    """One row per game; most played games from 2011-12 have a crew; plausible values."""
    played = spine.loc[spine["played"] & (spine["season"] >= 2011), ["game_id"]]
    filled = float(frame.merge(played, on="game_id")["crew_home_edge"].notna().mean())
    edge = float(frame["crew_home_edge"].abs().max())
    return [
        QualityRule(
            check_name="one_row_per_game",
            passed=len(frame) == len(spine) and not frame["game_id"].duplicated().any(),
            detail=f"{len(frame)} rows for {len(spine)} games",
        ),
        QualityRule(
            check_name="crews_from_2011",
            passed=filled >= 0.95,
            detail=f"{filled:.3f} of played games from 2011-12 have a crew",
        ),
        QualityRule(
            check_name="plausible_home_edge",
            passed=edge < 0.2,
            detail=f"largest |crew_home_edge| {edge:.3f}",
        ),
    ]


@atomic_build
def build_game_officials(connection: duckdb.DuckDBPyConnection) -> int:
    """Create ``gold.game_officials``, record it and run its quality gates."""
    has_upcoming = table_exists(connection, "silver", "upcoming_games")
    spine_sql = game_spine_sql()
    if not has_upcoming:
        spine_sql = spine_sql.split("UNION ALL")[0]
    spine = connection.execute(
        f"SELECT game_id, game_date, season, played FROM ({spine_sql}) ORDER BY game_date, game_id"
    ).df()
    deviations = game_deviations(connection.execute(GAMES_SQL).df())
    frame = crew_tendencies(spine, connection.execute(OFFICIALS_SQL).df(), deviations)
    build = TableBuild(
        table=TABLE,
        layer="gold",
        sources=SOURCES,
        depends_on=(
            "silver.games",
            "silver.team_game",
            "gold.team_strength",
            "bronze.nba_officials",
            *(("silver.upcoming_games",) if has_upcoming else ()),
        ),
        builder=BUILDER_COMMAND,
    )
    rows = materialize_frame(connection, build, frame)
    enforce_quality_rules(connection, TABLE, quality_rules(frame, spine))
    return rows


def main(argv: list[str] | None = None) -> int:
    """Build ``gold.game_officials``."""
    argparse.ArgumentParser(description="Build gold.game_officials").parse_args(argv)
    with connect() as connection:
        rows = build_game_officials(connection)
    print(f"{TABLE}: {rows:,} games")
    return 0


if __name__ == "__main__":
    sys.exit(main())
