"""League-wide trends before each game: the home edge as it stands now, and era-relative styles.

Two research ideas (``data/research/reports/200 research ideas 2026-11-16.md``):

* **100, an online home advantage.** Elo's home bonus is fixed and the home-win rate fell from
  about 59% to about 55% (README §9, item 2). These columns give the model the league's recent
  home edge directly: the mean home margin and home-win rate over the last 500 and the last 1,230
  (one season of) played games at a home venue.
* **118, era-relative inputs.** The adopted model's few level inputs that grow with the era
  (``pace_product``, the five style matchups and ``league_ortg_30d``) are restated as z-scores
  against the 1,230 played games before: a fast game in 2013 and in 2024 then read alike.

Every value uses games on **earlier dates only** (a game never sees its own day), so a game played
today and an upcoming one get the same value. Only played games enter a window.

``gold.league_trends``  one row per game (played and upcoming), joined into
``platinum.game_features`` as it is.

CLI
---
    python -m src.features.league_trends    # build gold.league_trends (after gold.game_context)
"""

from __future__ import annotations

import sys
from collections.abc import Sequence
from typing import Final

import duckdb
import numpy as np
import numpy.typing as npt
import pandas as pd

from src.core.config import get_logger
from src.warehouse.warehouse import connect, load_game_spine
from src.warehouse.warehouse_meta import (
    QualityRule,
    TableBuild,
    atomic_build,
    enforce_quality_rules,
    materialize_frame,
    range_rule,
)

logger = get_logger(__name__)

FloatArray = npt.NDArray[np.float64]

SOURCES: Final[tuple[str, ...]] = ("src/features/league_trends.py", "src/warehouse/warehouse.py")
BUILDER_COMMAND: Final[str] = "python -m src.features.league_trends"
TABLE: Final[str] = "gold.league_trends"
CONTEXT_TABLE: Final[str] = "gold.game_context"

HOME_WINDOWS: Final[tuple[int, ...]] = (500, 1230)
"""Played home-venue games in each home-edge window (about 40% of a season, and one season)."""
ERA_WINDOW: Final[int] = 1230
"""Played games the era z-scores are measured against (one season)."""
ERA_COLUMNS: Final[tuple[str, ...]] = (
    "pace_product",
    "home_3pt_matchup",
    "away_3pt_matchup",
    "oreb_matchup",
    "tov_matchup",
    "paint_matchup",
    "league_ortg_30d",
)
"""``gold.game_context``'s level inputs that drift with the era (the rest are flags or
home − away differences, in which the league level cancels)."""
MIN_ERA_GAMES: Final[int] = 100
"""Fewer earlier games than this leave a z-score missing (filled with the training median)."""


def era_column(column: str) -> str:
    """The z-scored name of an era column."""
    return f"{column}_era_z"


def games_before(event_dates: FloatArray, dates: FloatArray) -> npt.NDArray[np.int64]:
    """For each date, how many events (sorted by date) fall on an earlier date."""
    counts: npt.NDArray[np.int64] = np.searchsorted(event_dates, dates, side="left")
    return counts


def trailing_mean(
    values: FloatArray, before: npt.NDArray[np.int64], window: int, minimum: int = 1
) -> FloatArray:
    """Mean of the last ``window`` values before each position (``NaN`` under ``minimum``).

    ``values`` are in date order and ``before[i]`` is how many of them precede row ``i``.
    """
    cumulative = np.concatenate([[0.0], np.cumsum(values)])
    start = np.maximum(before - window, 0)
    count = (before - start).astype(float)
    total = cumulative[before] - cumulative[start]
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = total / count
    result: FloatArray = np.where(count >= minimum, mean, np.nan)
    return result


def trailing_z(
    values: FloatArray, before: npt.NDArray[np.int64], window: int, current: FloatArray
) -> FloatArray:
    """``current`` as a z-score against the last ``window`` values before each row."""
    present = ~np.isnan(values)
    kept = values[present]
    # positions count only the values that exist
    seen = np.concatenate([[0], np.cumsum(present)])[before]
    mean = trailing_mean(kept, seen, window, MIN_ERA_GAMES)
    square = trailing_mean(kept**2, seen, window, MIN_ERA_GAMES)
    sd = np.sqrt(np.maximum(square - mean**2, 0.0))
    with np.errstate(invalid="ignore", divide="ignore"):
        z: FloatArray = np.where(sd > 0, (current - mean) / sd, np.nan)
    return z


def _day_numbers(dates: pd.Series[pd.Timestamp]) -> FloatArray:
    days: FloatArray = pd.to_datetime(dates).to_numpy(dtype="datetime64[D]").astype(float)
    return days


def league_trends_frame(
    spine: pd.DataFrame, context: pd.DataFrame, era_columns: Sequence[str] = ERA_COLUMNS
) -> pd.DataFrame:
    """One row per spine game: the home-edge windows and the era z-scores.

    Args:
        spine: :func:`load_game_spine` (game order, with ``played`` and the scores).
        context: ``gold.game_context`` with ``game_id`` and ``era_columns``.
        era_columns: The context columns to restate as era z-scores.
    """
    spine = spine.sort_values(["game_date", "game_id"]).reset_index(drop=True)
    days = _day_numbers(spine["game_date"])
    out = pd.DataFrame({"game_id": spine["game_id"]})

    home = spine[spine["played"] & ~spine["neutral_site"].astype(bool)]
    home_days = _day_numbers(home["game_date"])
    before = games_before(home_days, days)
    margin = (home["home_score"] - home["away_score"]).to_numpy(dtype=float)
    won = (margin > 0).astype(float)
    for window in HOME_WINDOWS:
        out[f"league_home_margin_g{window}"] = trailing_mean(margin, before, window)
        out[f"league_home_win_g{window}"] = trailing_mean(won, before, window)

    joined = spine[["game_id", "played"]].merge(
        context[["game_id", *era_columns]], on="game_id", how="left"
    )
    played = joined["played"].to_numpy(dtype=bool)
    played_before = games_before(days[played], days)
    for column in era_columns:
        current = joined[column].to_numpy(dtype=float)
        out[era_column(column)] = trailing_z(current[played], played_before, ERA_WINDOW, current)
    return out


def quality_rules(frame: pd.DataFrame, spine_games: int) -> list[QualityRule]:
    """One row per spine game, and league home edges in a plausible range."""
    return [
        QualityRule(
            check_name="one_row_per_game",
            passed=len(frame) == spine_games and frame["game_id"].is_unique,
            detail=f"{len(frame)} rows for {spine_games} spine games",
        ),
        range_rule(
            "mean_home_margin_g1230", float(frame["league_home_margin_g1230"].mean()), 1.0, 5.0
        ),
        range_rule("mean_home_win_g1230", float(frame["league_home_win_g1230"].mean()), 0.5, 0.65),
        range_rule("mean_pace_z", float(frame[era_column("pace_product")].abs().mean()), 0.2, 2.0),
    ]


@atomic_build
def build_league_trends(connection: duckdb.DuckDBPyConnection) -> int:
    """Create ``gold.league_trends`` from the game spine and ``gold.game_context``."""
    spine = load_game_spine(connection)
    context = connection.execute(
        f"SELECT game_id, {', '.join(ERA_COLUMNS)} FROM {CONTEXT_TABLE} ORDER BY game_id"
    ).df()
    frame = league_trends_frame(spine, context)
    has_upcoming = bool((~spine["played"]).any())
    build = TableBuild(
        table=TABLE,
        layer="gold",
        sources=SOURCES,
        depends_on=(
            "silver.games",
            CONTEXT_TABLE,
            *(("silver.upcoming_games",) if has_upcoming else ()),
        ),
        builder=BUILDER_COMMAND,
    )
    rows = materialize_frame(connection, build, frame)
    enforce_quality_rules(connection, TABLE, quality_rules(frame, len(spine)))
    return rows


def main(argv: list[str] | None = None) -> int:
    """Build ``gold.league_trends``."""
    del argv
    with connect() as connection:
        rows = build_league_trends(connection)
    print(f"{TABLE}: {rows:,} games")
    return 0


if __name__ == "__main__":
    sys.exit(main())
