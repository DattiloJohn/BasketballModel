"""Stint-based player ratings (RAPM) behind each team's rotation tonight (200-ideas 26, 29, 45, 80).

The availability rating (:mod:`src.features.player_availability`) is Game Score: box-score
production, no defence, no on/off. This table rates the same rotation with ridge-adjusted
plus-minus (:func:`src.research.stint_ratings.rapm`) from ``silver.stints``:

* **The ratings** — on every game date, RAPM is refit on the reconciled stints of the
  :data:`WINDOW_DAYS` days *before* that date (per 100 possessions, offence and defence, ridge
  penalty :data:`~src.research.stint_ratings.RAPM_L2` toward 0). A game reads the fit of its own
  date, which saw only earlier games.
* **The rotation** — the rotation rows of :func:`src.features.player_availability.rotation_rows_sql`
  unchanged: pool players expected to play 15+ minutes, available if they appeared (played games)
  or if the injury report does not rule them out (upcoming games), each with expected minutes from
  earlier appearances.

``gold.team_rapm`` columns (one row per team-game, played and upcoming; empty where the team has no
rotation or no rating yet): Σ over rotation players of expected minutes / 48 × rating, for the
available and the missing players (:func:`~src.research.stint_ratings.split_strength`):

* ``rapm_available``, ``rapm_missing``: offence plus defence
* ``rapm_available_o``, ``rapm_available_d``, ``rapm_missing_o``, ``rapm_missing_d``: the parts

A player without a rating (no stint in the window) counts 0, the league average.

CLI
---
    python -m src.features.team_rapm    # build gold.team_rapm (about 6 minutes)
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from typing import Final

import duckdb
import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from src.core.config import get_logger, get_settings
from src.core.sql_helpers import SqlText, table_exists
from src.features.player_availability import rotation_rows_sql
from src.research.stint_ratings import rapm, split_strength
from src.warehouse.warehouse import connect, game_spine_sql
from src.warehouse.warehouse_meta import (
    QualityRule,
    TableBuild,
    atomic_build,
    enforce_quality_rules,
    materialize_frame,
)

logger = get_logger(__name__)

TABLE: Final[str] = "gold.team_rapm"
SOURCES: Final[tuple[str, ...]] = (
    "src/features/team_rapm.py",
    "src/research/stint_ratings.py",
    "src/features/player_availability.py",
    "src/warehouse/warehouse.py",
)
BUILDER_COMMAND: Final[str] = "python -m src.features.team_rapm"
WINDOW_DAYS: Final[int] = 1095
"""Days of stints behind each fit: about three seasons (registered 2026-12-04 before scoring)."""
PARTS: Final[dict[str, str]] = {
    "rapm_available_o": "available_o", "rapm_available_d": "available_d",
    "rapm_missing_o": "missing_o", "rapm_missing_d": "missing_d",
}  # fmt: skip
COLUMNS: Final[tuple[str, ...]] = ("rapm_available", "rapm_missing", *PARTS)
STINTS_SQL: Final[str] = """
    SELECT s.*, g.game_date
    FROM silver.stints AS s JOIN silver.games AS g USING (game_id)
    WHERE s.reconciled
    ORDER BY g.game_date, s.game_id, s.stint
"""
MAX_ABS_STRENGTH: Final[float] = 40.0
"""Plausible bound on a team's summed rating (points per 100 possessions): a gate on units."""


def _fit_on(
    stints: pd.DataFrame,
    date: pd.Timestamp,
    points: str,
    prior: pd.DataFrame | None,
    default_prior: tuple[float, float],
) -> pd.DataFrame:
    fit = rapm(stints, date, prior=prior, points=points, default_prior=default_prior)
    return fit.assign(game_date=date)


def ratings_by_date(
    stints: pd.DataFrame,
    dates: Sequence[pd.Timestamp],
    window_days: int = WINDOW_DAYS,
    n_jobs: int | None = None,
    points: str = "pts",
    prior: pd.DataFrame | None = None,
    default_prior: tuple[float, float] = (0.0, 0.0),
) -> pd.DataFrame:
    """One RAPM fit per date on the stints of the ``window_days`` days before it.

    ``stints`` must be sorted by ``game_date``. ``points``, ``prior`` and ``default_prior`` go to
    :func:`rapm` (ideas 27 and 28). Returns :func:`rapm`'s columns plus ``game_date``; a date
    with no earlier stint in the window gets no rows.
    """
    stint_dates = pd.to_datetime(stints["game_date"]).to_numpy()
    jobs = []
    for date in sorted(pd.Timestamp(d) for d in dates):
        start = np.searchsorted(
            stint_dates, (date - pd.Timedelta(days=window_days)).to_datetime64()
        )
        end = np.searchsorted(stint_dates, date.to_datetime64())
        if end > start:
            jobs.append((stints.iloc[start:end], date))
    workers = n_jobs if n_jobs is not None else get_settings().runtime.n_jobs
    # threads: the fits share the stints without copying them (results identical to one worker)
    fits = Parallel(n_jobs=workers, prefer="threads")(
        delayed(_fit_on)(window, date, points, prior, default_prior) for window, date in jobs
    )
    return pd.concat(fits, ignore_index=True) if fits else pd.DataFrame()


def team_rapm_frame(
    team_games: pd.DataFrame, rotation: pd.DataFrame, ratings: pd.DataFrame
) -> pd.DataFrame:
    """One row per team-game with the rotation's summed ratings (:data:`COLUMNS`).

    ``rotation``: :func:`rotation_rows_sql` rows; ``ratings``: :func:`ratings_by_date`.
    """
    rows = rotation.assign(game_date=pd.to_datetime(rotation["game_date"])).sort_values(
        ["game_id", "team_id", "player_id"], kind="stable"
    )
    if ratings.empty:
        parts = pd.DataFrame(columns=["game_id", "team_id", *PARTS.values()])
    else:
        rated = ratings.assign(game_date=pd.to_datetime(ratings["game_date"]))
        parts = split_strength(rows, rated, on=("game_date", "player_id"))
    frame = parts.rename(columns={v: k for k, v in PARTS.items()})
    frame["rapm_available"] = frame["rapm_available_o"] + frame["rapm_available_d"]
    frame["rapm_missing"] = frame["rapm_missing_o"] + frame["rapm_missing_d"]
    out = team_games.merge(frame, on=["game_id", "team_id"], how="left")
    keys = ["game_id", "team_id", "game_date", "season"]
    return (
        out[[*keys, *COLUMNS]]
        .sort_values(["team_id", "game_date", "game_id"])
        .reset_index(drop=True)
    )


def team_games_sql(spine: SqlText) -> SqlText:
    """One row per team-game of ``spine`` (``game_id``, ``team_id``, date, season, ``played``)."""
    return f"""
        WITH spine AS ({spine})
        SELECT game_id, home_team_id AS team_id, game_date, season, played FROM spine
        UNION ALL
        SELECT game_id, away_team_id, game_date, season, played FROM spine
    """


@atomic_build
def build_team_rapm(connection: duckdb.DuckDBPyConnection) -> int:
    """Create ``gold.team_rapm``, record it and run its quality gates."""
    has_upcoming = table_exists(connection, "silver", "upcoming_games")
    spine = game_spine_sql()
    if not has_upcoming:
        spine = spine.split("UNION ALL")[0]
    with_injuries = has_upcoming and table_exists(connection, "silver", "injury_absences")
    team_games = connection.execute(team_games_sql(spine)).df()
    rotation = connection.execute(rotation_rows_sql(spine, with_injuries)).df()
    stints = connection.execute(STINTS_SQL).df()
    dates = sorted(pd.to_datetime(team_games["game_date"]).unique())
    logger.info("fitting RAPM on %s dates", len(dates))
    frame = team_rapm_frame(
        team_games.drop(columns="played"), rotation, ratings_by_date(stints, dates)
    )
    build = TableBuild(
        table=TABLE,
        layer="gold",
        sources=SOURCES,
        depends_on=(
            "silver.games",
            "silver.stints",
            "bronze.nba_player_game_log",
            *(("silver.upcoming_games",) if has_upcoming else ()),
            *(("silver.injury_absences",) if with_injuries else ()),
        ),
        builder=BUILDER_COMMAND,
    )
    rows = materialize_frame(connection, build, frame)
    enforce_quality_rules(connection, TABLE, quality_rules(frame, team_games))
    return rows


MIN_RATED_SHARE: Final[float] = 0.95
"""Share of played team-games from 2011-12 on that must have a rating (openers have no rotation).

Upcoming games are left out: only the next weeks have a rotation (as in the availability table).
"""


def quality_rules(
    frame: pd.DataFrame, team_games: pd.DataFrame, columns: Sequence[str] = COLUMNS
) -> list[QualityRule]:
    """One row per team-game, most later played games rated, values in a plausible range.

    ``team_games``: every team-game of the spine with its ``played`` flag; ``columns``: the
    rating columns, the first of which must be filled for a rated team-game.
    """
    played = team_games.loc[team_games["played"] & (team_games["season"] >= 2011)]
    later = frame.merge(played[["game_id", "team_id"]], on=["game_id", "team_id"])
    rated = float(later[columns[0]].notna().mean()) if len(later) else 0.0
    largest = float(frame[list(columns)].abs().max().max())
    return [
        QualityRule(
            check_name="one_row_per_team_game",
            passed=len(frame) == len(team_games)
            and not frame.duplicated(["game_id", "team_id"]).any(),
            detail=f"{len(frame)} rows for {len(team_games)} team-games",
        ),
        QualityRule(
            check_name="rated_from_2011",
            passed=rated >= MIN_RATED_SHARE,
            detail=f"{rated:.3f} of played team-games from 2011-12 have a rating",
        ),
        QualityRule(
            check_name="plausible_strength",
            passed=largest < MAX_ABS_STRENGTH,
            detail=f"largest absolute value {largest:.2f} (bound {MAX_ABS_STRENGTH})",
        ),
    ]


def main(argv: list[str] | None = None) -> int:
    """Build ``gold.team_rapm``."""
    argparse.ArgumentParser(description="Build gold.team_rapm").parse_args(argv)
    with connect() as connection:
        rows = build_team_rapm(connection)
    print(f"{TABLE}: {rows:,} team-games")
    return 0


if __name__ == "__main__":
    sys.exit(main())
