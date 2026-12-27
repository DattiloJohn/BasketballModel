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

**The fit cache** (``meta.team_rapm_fits`` and ``meta.team_rapm_fit_keys``): a fit depends only on
the stints of its window and the code and libraries that fit them, so each date's fit is kept with
a key made of a checksum of its window's stints (row hashes, summed), the row count and
:func:`fit_environment`. A later build reuses a date whose key and row count still match and refits
the rest: the dates after a reloaded or changed stint, and each new upcoming date. The cache is
written in the build's own transaction, so a failed gate rolls it back, and :data:`SELF_CHECK`
cached dates are refitted on every build and compared bit for bit, else every date is refit.
The cached ratings are identical to a build without it.

CLI
---
    python -m src.features.team_rapm    # build gold.team_rapm (about 6 minutes cold, seconds warm)
"""

from __future__ import annotations

import argparse
import hashlib
import sys
from collections.abc import Callable, Mapping, Sequence
from typing import Final

import duckdb
import numpy as np
import pandas as pd
import scipy
import sklearn
from joblib import Parallel, delayed

from src.core.config import get_logger, get_settings
from src.core.sql_helpers import SqlText, table_exists
from src.features.player_availability import rotation_rows_sql
from src.research.stint_ratings import RAPM_L2, rapm, split_strength
from src.warehouse.warehouse import connect, game_spine_sql
from src.warehouse.warehouse_meta import (
    QualityRule,
    TableBuild,
    atomic_build,
    enforce_quality_rules,
    materialize_frame,
    source_fingerprint,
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
FITS_TABLE: Final[str] = "meta.team_rapm_fits"
KEYS_TABLE: Final[str] = "meta.team_rapm_fit_keys"
FIT_SOURCES: Final[tuple[str, ...]] = (
    "src/research/stint_ratings.py",
    "src/features/team_rapm.py",
)
"""The code a cached fit depends on (not the rotation's SQL: it never enters a fit)."""
SELF_CHECK: Final[int] = 3
"""Cached dates refitted and compared on every build: the oldest, the middle one and the newest."""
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


def window_bounds(
    stints: pd.DataFrame, dates: Sequence[pd.Timestamp], window_days: int = WINDOW_DAYS
) -> list[tuple[pd.Timestamp, int, int]]:
    """(date, first row, end row) of the stints before each date within ``window_days``.

    ``stints`` must be sorted by ``game_date``; a date with no earlier stint in the window is left
    out. The one place that cuts the windows, so a cache key reads the rows a fit reads.
    """
    stint_dates = pd.to_datetime(stints["game_date"]).to_numpy()
    bounds = []
    for date in sorted(pd.Timestamp(d) for d in dates):
        start = np.searchsorted(
            stint_dates, (date - pd.Timedelta(days=window_days)).to_datetime64()
        )
        end = np.searchsorted(stint_dates, date.to_datetime64())
        if end > start:
            bounds.append((date, int(start), int(end)))
    return bounds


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
    jobs = [
        (stints.iloc[start:end], date)
        for date, start, end in window_bounds(stints, dates, window_days)
    ]
    workers = n_jobs if n_jobs is not None else get_settings().runtime.n_jobs
    # threads: the fits share the stints without copying them (results identical to one worker)
    fits = Parallel(n_jobs=workers, prefer="threads")(
        delayed(_fit_on)(window, date, points, prior, default_prior) for window, date in jobs
    )
    return pd.concat(fits, ignore_index=True) if fits else pd.DataFrame()


def fit_environment() -> str:
    """What a cached fit depends on besides its stints: the fitting code, settings and libraries."""
    versions = (pd.__version__, np.__version__, scipy.__version__, sklearn.__version__)
    return "|".join((source_fingerprint(FIT_SOURCES), str(WINDOW_DAYS), str(RAPM_L2), *versions))


def rows_checksum(rows: pd.DataFrame) -> int:
    """The sum (modulo 2^64) of the hashes of every row, over all columns."""
    hashes = pd.util.hash_pandas_object(rows, index=False).to_numpy(dtype=np.uint64)
    return int(hashes.sum(dtype=np.uint64))


def window_keys(
    stints: pd.DataFrame,
    bounds: Sequence[tuple[pd.Timestamp, int, int]],
    settings: Mapping[pd.Timestamp, str] | None = None,
) -> dict[pd.Timestamp, tuple[str, int]]:
    """Each date's cache key and the number of stints in its window.

    The key hashes the environment, the date, the sum (modulo 2^64) of the hashes of every
    stint in the window, over all of the stints' columns, and the date's ``settings`` (whatever
    else a variant's fit depends on).
    """
    row_hashes = pd.util.hash_pandas_object(stints, index=False).to_numpy(dtype=np.uint64)
    running = np.concatenate([np.zeros(1, dtype=np.uint64), np.cumsum(row_hashes, dtype=np.uint64)])
    environment = fit_environment()
    keys = {}
    for date, start, end in bounds:
        checksum = (int(running[end]) - int(running[start])) % 2**64
        text = f"{environment}|{date.date()}|{end - start}|{checksum}"
        if settings is not None:
            text += f"|{settings[date]}"
        digest = hashlib.sha256(text.encode())
        keys[date] = (digest.hexdigest()[:24], end - start)
    return keys


def cache_tables(variant: str = "") -> tuple[str, str]:
    """The fits and keys tables of a variant (of plain RAPM by default)."""
    suffix = f"_{variant}" if variant else ""
    return f"{FITS_TABLE}{suffix}", f"{KEYS_TABLE}{suffix}"


def ensure_fit_cache(connection: duckdb.DuckDBPyConnection, variant: str = "") -> None:
    """Create the cache's tables if they are missing."""
    fits_table, keys_table = cache_tables(variant)
    connection.execute("CREATE SCHEMA IF NOT EXISTS meta")
    connection.execute(
        f"CREATE TABLE IF NOT EXISTS {fits_table} (game_date DATE, player_id BIGINT, "
        "o_rapm DOUBLE, d_rapm DOUBLE, rapm DOUBLE, possessions DOUBLE)"
    )
    connection.execute(
        f"CREATE TABLE IF NOT EXISTS {keys_table} "
        "(game_date DATE, window_key VARCHAR, n_stints BIGINT, n_players BIGINT)"
    )


def _cached_fits(
    connection: duckdb.DuckDBPyConnection,
    keys: dict[pd.Timestamp, tuple[str, int]],
    variant: str = "",
) -> dict[pd.Timestamp, pd.DataFrame]:
    """The stored fit of every date whose key, stint count and player count still match."""
    fits_table, keys_table = cache_tables(variant)
    stored = connection.execute(
        f"SELECT game_date, window_key, n_stints, n_players FROM {keys_table}"
    ).fetchall()
    matching = {
        pd.Timestamp(day): players
        for day, key, stints, players in stored
        if keys.get(pd.Timestamp(day)) == (key, stints)
    }
    if not matching:
        return {}
    rows = connection.execute(
        f"SELECT game_date, player_id, o_rapm, d_rapm, rapm, possessions FROM {fits_table} "
        "ORDER BY game_date, player_id"
    ).df()
    asked = {date: date for date in keys}  # the dates as asked, so a fit's date has their dtype
    fits = {}
    for day, group in rows.groupby("game_date", sort=True):
        date = asked.get(pd.Timestamp(str(day)))
        if date is not None and date in matching and len(group) == matching[date]:
            fits[date] = (
                group.drop(columns="game_date").reset_index(drop=True).assign(game_date=date)
            )
    return fits


def _self_check(
    stints: pd.DataFrame, cached: dict[pd.Timestamp, pd.DataFrame], fit: Callable[..., pd.DataFrame]
) -> bool:
    """Whether refitting the oldest, middle and newest cached dates gives the cached ratings."""
    dates = sorted(cached)
    chosen = sorted({dates[0], dates[len(dates) // 2], dates[-1]})[:SELF_CHECK]
    return all(fit(stints, [date]).equals(cached[date]) for date in chosen)


def _store_fits(
    connection: duckdb.DuckDBPyConnection,
    kept: Sequence[pd.Timestamp],
    fresh: dict[pd.Timestamp, pd.DataFrame],
    keys: dict[pd.Timestamp, tuple[str, int]],
    variant: str = "",
) -> None:
    """Keep the stored fits of ``kept`` dates, drop the rest and add the newly ``fresh`` ones."""
    fits_table, keys_table = cache_tables(variant)
    connection.register("_kept_dates", pd.DataFrame({"game_date": pd.to_datetime(list(kept))}))
    for table in (fits_table, keys_table):
        connection.execute(
            f"DELETE FROM {table} WHERE game_date NOT IN "
            "(SELECT CAST(game_date AS DATE) FROM _kept_dates)"
        )
    connection.unregister("_kept_dates")
    if not fresh:
        return
    new_keys = pd.DataFrame(
        [(date, *keys[date], len(fit)) for date, fit in fresh.items()],
        columns=["game_date", "window_key", "n_stints", "n_players"],
    )
    new_fits = pd.concat(fresh.values())
    for name, frame, table in (
        ("_new_fits", new_fits, fits_table),
        ("_new_keys", new_keys, keys_table),
    ):
        connection.register(name, frame)
        connection.execute(
            f"INSERT INTO {table} BY NAME SELECT * REPLACE (CAST(game_date AS DATE) AS game_date) "
            f"FROM {name}"
        )
        connection.unregister(name)


def cached_ratings(
    connection: duckdb.DuckDBPyConnection,
    stints: pd.DataFrame,
    dates: Sequence[pd.Timestamp],
    fit: Callable[..., pd.DataFrame] = ratings_by_date,
    variant: str = "",
    settings: Mapping[pd.Timestamp, str] | None = None,
) -> pd.DataFrame:
    """:func:`ratings_by_date` with the fits of unchanged windows read back from the cache.

    The result equals ``fit(stints, dates)`` cell for cell: a date is read back only
    when its window's key and counts match, and a refit of the oldest, middle and newest cached
    dates must reproduce them (else the cache is ignored). New and changed dates are refit and
    stored; stored dates that are no longer asked for are dropped. ``fit``
    is :func:`ratings_by_date` for plain RAPM; another ``variant`` has its own cache tables, and
    ``settings`` names what each date's fit depends on besides its window (``window_keys``).
    """
    bounds = window_bounds(stints, dates)
    keys = window_keys(stints, bounds, settings)
    ensure_fit_cache(connection, variant)
    cached = _cached_fits(connection, keys, variant)
    if cached and not _self_check(stints, cached, fit):
        logger.warning("the RAPM fit cache failed its self-check: refitting every date")
        cached = {}
    missing = [date for date, _, _ in bounds if date not in cached]
    fitted = fit(stints, missing) if missing else pd.DataFrame()
    logger.info(
        "%s RAPM fits: %s read from the cache, %s refit",
        variant or "plain", len(cached), len(missing),
    )  # fmt: skip
    fresh = {
        pd.Timestamp(str(day)): group.reset_index(drop=True)
        for day, group in (fitted.groupby("game_date") if len(fitted) else [])
    }
    _store_fits(connection, list(cached), fresh, keys, variant)
    parts = [cached[date] if date in cached else fresh[date] for date, _, _ in bounds]
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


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
        team_games.drop(columns="played"), rotation, cached_ratings(connection, stints, dates)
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
