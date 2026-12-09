"""Leakage check: rebuild the gold tables with every later result hidden; nothing earlier may move.

For each cutoff date, an in-memory copy of the warehouse is made in which every game after the
cutoff becomes a game not played yet: it moves from ``silver.games`` to ``silver.upcoming_games``
(no score), and its box scores (``silver.team_game``) and player rows
(``bronze.nba_player_game_log``) are removed. The gold tables are rebuilt there with their own
builders and compared with the live warehouse tables, cell by cell:

* tables built only from earlier results must match through the day after the cutoff (a game on
  that day sees only results up to the cutoff);
* ``gold.team_availability`` and ``gold.player_game_features`` use who appeared in the game
  itself, so they must match through the cutoff;
* for tables in :data:`NEXT_DAY_TOTALS`, sums that do not depend on who appeared must also match
  on the first game day after the cutoff. A comparison through the cutoff cannot see an input
  read from the game's own date (those games stay played in the copy); this one can.

Only the tables asked for and those they are built from are rebuilt; a table the warehouse does
not hold is skipped with a warning. Read-only for the warehouse (the rebuilds happen in memory).
Any difference is a leak.

    python -m src.analysis.truncation_check
    python -m src.analysis.truncation_check --cutoffs 2015-01-10 2024-03-01 --tables gold.team_schedule
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Callable, Collection, Mapping, Sequence
from datetime import date, timedelta
from typing import Final, NamedTuple

import duckdb
import numpy as np
import pandas as pd

from src.core.config import get_logger, get_settings
from src.features import (
    availability_variants,
    game_context,
    league_trends,
    lineup_metrics,
    officials,
    pbp_strength,
    player_availability,
    player_bayes,
    player_extra,
    player_game_features,
    player_tracking,
    position_allowed,
    roster_detail,
    schedule_context,
    standings,
    strength_variants,
    team_allowed,
    team_bayes,
    team_form,
    team_rapm,
    team_rapm_variants,
    team_strength,
    team_style,
)
from src.warehouse.warehouse_meta import list_warehouse_tables, read_build_state

logger = get_logger(__name__)

Builder = Callable[[duckdb.DuckDBPyConnection], int]

BUILDERS: Final[dict[str, tuple[Builder, int]]] = {
    "gold.team_strength": (team_strength.build_team_strength, 1),
    "gold.team_form": (team_form.build_team_form, 1),
    "gold.team_availability": (player_availability.build_team_availability, 0),
    "gold.team_schedule": (schedule_context.build_team_schedule, 1),
    "gold.team_strength_variants": (strength_variants.build_strength_variants, 1),
    "gold.team_standings": (standings.build_standings, 1),
    "gold.team_style": (team_style.build_team_style, 1),
    "gold.team_roster_detail": (roster_detail.build_roster_detail, 0),
    "gold.team_lineup_metrics": (lineup_metrics.build_lineup_metrics, 0),
    "gold.team_lineup10_metrics": (lineup_metrics.build_lineup10_metrics, 0),
    "gold.team_rapm": (team_rapm.build_team_rapm, 0),
    "gold.team_rapm_variants": (team_rapm_variants.build_team_rapm_variants, 0),
    "gold.team_pbp_strength": (pbp_strength.build_pbp_strength, 0),
    "gold.team_availability_variants": (availability_variants.build_availability_variants, 0),
    "gold.game_officials": (officials.build_game_officials, 1),
    "gold.game_context": (game_context.build_game_context, 1),
    "gold.league_trends": (league_trends.build_league_trends, 1),
    "gold.team_allowed": (team_allowed.build_team_allowed, 1),
    "gold.player_game_features": (player_game_features.build_player_game_features, 0),
    "gold.team_allowed_by_position": (position_allowed.build_position_allowed, 1),
    "gold.game_kalman": (team_bayes.build_game_kalman, 1),
    "gold.player_bayes_rates": (player_bayes.build_player_bayes, 0),
    "gold.player_extra_features": (player_extra.build_player_extra, 0),
    "gold.player_tracking_features": (player_tracking.build_player_tracking, 0),
}
"""Table -> (builder, days after the cutoff that must still match), in build order."""

NEXT_DAY_TOTALS: Final[dict[str, dict[str, tuple[str, ...]]]] = {
    "gold.team_rapm": {
        "rapm_total": ("rapm_available", "rapm_missing"),
        "rapm_total_o": ("rapm_available_o", "rapm_missing_o"),
        "rapm_total_d": ("rapm_available_d", "rapm_missing_d"),
    },
    "gold.team_rapm_variants": {
        "rapm_box_total": ("rapm_box_available", "rapm_box_missing"),
        "rapm_luck_total": ("rapm_luck_available", "rapm_luck_missing"),
    },
    "gold.team_pbp_strength": {  # the columns that do not use who appeared, each alone
        column: (column,)
        for column in ("garbage_net_shrunk", "garbage_net_r10", "xefg_off", "xefg_def")
    },
}
"""Table -> {total: its parts}: whole-rotation sums that do not use who appeared, so a game on the
first day after the cutoff (upcoming in the copy) must get the same ones. A rating fit that read
stints from its own date would move them."""
DEFAULT_CUTOFFS: Final[tuple[str, ...]] = (
    "2012-02-01", "2014-03-15", "2016-12-20", "2019-04-10", "2020-08-05", "2022-01-15",
    "2024-05-01", "2026-02-10",
)  # fmt: skip
COPIED: Final[tuple[str, ...]] = (
    "silver.games", "silver.team_game", "silver.upcoming_games", "bronze.nba_player_game_log",
    "bronze.nba_team_game_log", "bronze.nba_schedule", "bronze.nba_team_advanced",
    "bronze.nba_team_misc", "bronze.nba_team_scoring", "bronze.nba_player_advanced",
    "bronze.nba_player_bio", "silver.stints", "bronze.nba_officials", "bronze.nba_pbp",
    "bronze.nba_player_tracking",
)  # fmt: skip
COPIED_ROWS: Final[dict[str, str]] = {"bronze.nba_pbp": "is_field_goal = 1"}
"""Tables copied in part: only the rows a builder reads (the shots of the play-by-play)."""


def truncated_copy(cutoff: date) -> duckdb.DuckDBPyConnection:
    """An in-memory warehouse in which no game after ``cutoff`` has been played."""
    connection = duckdb.connect()
    path = get_settings().paths.warehouse_path
    connection.execute(f"ATTACH '{path}' AS wh (READ_ONLY)")
    for schema in ("bronze", "silver", "gold", "platinum", "meta"):
        connection.execute(f"CREATE SCHEMA {schema}")
    for table in COPIED:
        where = f" WHERE {COPIED_ROWS[table]}" if table in COPIED_ROWS else ""
        connection.execute(f"CREATE TABLE {table} AS SELECT * FROM wh.{table}{where}")
    after = f"(SELECT game_id FROM silver.games WHERE game_date > DATE '{cutoff}')"
    connection.execute(f"""
        INSERT INTO silver.upcoming_games
        SELECT game_id, game_date, NULL, season, season_type, home_team_id, away_team_id,
               home_team, away_team, neutral_site
        FROM silver.games WHERE game_date > DATE '{cutoff}'
    """)
    for table in (
        "silver.team_game", "bronze.nba_player_game_log", "bronze.nba_team_advanced",
        "bronze.nba_team_misc", "bronze.nba_team_scoring", "bronze.nba_player_advanced",
        "silver.stints", "bronze.nba_pbp", "bronze.nba_player_tracking",
    ):  # fmt: skip
        connection.execute(f"DELETE FROM {table} WHERE game_id IN {after}")
    connection.execute(f"DELETE FROM silver.games WHERE game_date > DATE '{cutoff}'")
    connection.execute("DETACH wh")
    return connection


def differing_cells(live: pd.DataFrame, rebuilt: pd.DataFrame, through: date) -> int:
    """Cells that differ between the two versions on rows dated on or before ``through``."""
    keys = [
        column for column in ("game_id", "team_id", "player_id", "bucket") if column in live.columns
    ]
    if "game_date" not in live.columns:
        dates = live[["game_id"]].assign(game_date=live["game_id"].map(_GAME_DATES))
        live = live.assign(game_date=dates["game_date"])
    live = live[pd.to_datetime(live["game_date"]).dt.date <= through]
    merged = live.merge(rebuilt, on=keys, how="left", suffixes=("", "__cut"))
    bad = 0
    for column in rebuilt.columns:
        if column in keys or column == "game_date" or f"{column}__cut" not in merged:
            continue
        a, b = merged[column], merged[f"{column}__cut"]
        if pd.api.types.is_numeric_dtype(a) and pd.api.types.is_numeric_dtype(b):
            same = np.isclose(a.astype(float), b.astype(float), equal_nan=True, atol=1e-9)
        else:
            same = (a.astype(str) == b.astype(str)).to_numpy()
        bad += int((~same).sum())
    return bad


_GAME_DATES: dict[str, date] = {}


def next_game_day(after: date) -> date:
    """The first date after ``after`` with a game (played or upcoming), else ``after``."""
    later = [day for day in _GAME_DATES.values() if day > after]
    return min(later) if later else after


def with_totals(frame: pd.DataFrame, totals: dict[str, tuple[str, ...]]) -> pd.DataFrame:
    """The key and date columns of ``frame`` with each total as the sum of its parts."""
    keys = [column for column in ("game_id", "team_id", "game_date") if column in frame.columns]
    summed = {
        name: frame[list(parts)].sum(axis=1, min_count=len(parts)) for name, parts in totals.items()
    }
    return frame[keys].assign(**summed)


class TruncationResult(NamedTuple):
    """One table at one cutoff."""

    cutoff: date
    table: str
    horizon_days: int
    differing_cells: int


def verdict(
    results: Sequence[TruncationResult], requested: Sequence[str], named: bool
) -> tuple[str, int]:
    """The summary line and exit code: leaks fail, and so does skipping a table named by hand."""
    leaks = sum(result.differing_cells > 0 for result in results)
    skipped = sorted(set(requested) - {result.table for result in results})
    note = f" (not in the warehouse, not checked: {', '.join(skipped)})" if skipped else ""
    if leaks:
        return f"FAIL: {leaks} table-cutoffs differ{note}", 1
    if skipped and named:
        return f"FAIL: requested tables were skipped{note}", 1
    return f"PASS: no leaks{note}", 0


def build_plan(
    tables: Sequence[str],
    present: Collection[str],
    depends_on: Mapping[str, Sequence[str]],
) -> tuple[list[str], list[str]]:
    """The ``tables`` the warehouse holds, and what must be built to compare them.

    Returns:
        ``(compare, build)``: ``build`` adds every builder table that ``compare`` is built from
        (``depends_on``), in :data:`BUILDERS` order.

    Raises:
        ValueError: If the warehouse holds none of ``tables``.
    """
    compare = [table for table in tables if table in present]
    if skipped := sorted(set(tables) - set(compare)):
        logger.warning("not in the warehouse, not checked: %s", ", ".join(skipped))
    if not compare:
        raise ValueError("none of the requested tables is in the warehouse")
    needed: set[str] = set()
    pending = list(compare)
    while pending:
        table = pending.pop()
        if table in BUILDERS and table not in needed:
            needed.add(table)
            pending.extend(depends_on.get(table, ()))
    return compare, [table for table in BUILDERS if table in needed]


def check(
    cutoffs: Sequence[date], tables: Sequence[str], echo: bool = False
) -> list[TruncationResult]:
    """Rebuild the gold tables with later results hidden and count the cells that moved."""
    live = duckdb.connect(str(get_settings().paths.warehouse_path), read_only=True)
    _GAME_DATES.update(
        {
            str(g): d
            for g, d in live.execute("SELECT game_id, game_date FROM silver.games").fetchall()
        }
    )
    _GAME_DATES.update(
        {
            str(g): d
            for g, d in live.execute(
                "SELECT game_id, game_date FROM silver.upcoming_games"
            ).fetchall()
        }
    )
    state = read_build_state(live)
    compare, build = build_plan(
        tables,
        list_warehouse_tables(live),
        {table: row.depends_on or () for table, row in state.items()},
    )
    results: list[TruncationResult] = []
    for cutoff in cutoffs:
        copy = truncated_copy(cutoff)
        for table in build:  # in order: later tables read earlier ones
            builder, horizon = BUILDERS[table]
            builder(copy)
            if table not in compare:
                continue
            bad = differing_cells(
                live.execute(f"SELECT * FROM {table}").df(),
                copy.execute(f"SELECT * FROM {table}").df(),
                cutoff + timedelta(days=horizon),
            )
            found = [TruncationResult(cutoff, table, horizon, bad)]
            if table in NEXT_DAY_TOTALS:
                found.append(_next_day_result(live, copy, cutoff, table))
            results.extend(found)
            if echo:
                for result in found:
                    print(
                        f"{cutoff}  {result.table:32} through +{result.horizon_days} day: "
                        f"{result.differing_cells} differing cells",
                        flush=True,
                    )
        copy.close()
    live.close()
    return results


def _next_day_result(
    live: duckdb.DuckDBPyConnection,
    copy: duckdb.DuckDBPyConnection,
    cutoff: date,
    table: str,
) -> TruncationResult:
    """The table's :data:`NEXT_DAY_TOTALS` compared through the first game day after ``cutoff``."""
    totals = NEXT_DAY_TOTALS[table]
    through = next_game_day(cutoff)
    bad = differing_cells(
        with_totals(live.execute(f"SELECT * FROM {table}").df(), totals),
        with_totals(copy.execute(f"SELECT * FROM {table}").df(), totals),
        through,
    )
    return TruncationResult(cutoff, f"{table} totals", (through - cutoff).days, bad)


def main(argv: list[str] | None = None) -> int:
    """Run the check; exit 1 on any leak."""
    parser = argparse.ArgumentParser(description="Truncation leakage check for the gold tables")
    parser.add_argument("--cutoffs", nargs="+", default=list(DEFAULT_CUTOFFS))
    parser.add_argument("--tables", nargs="+", choices=list(BUILDERS), help="default: all")
    arguments = parser.parse_args(argv)
    tables = arguments.tables or list(BUILDERS)
    cutoffs = [date.fromisoformat(day) for day in arguments.cutoffs]
    results = check(cutoffs, tables, echo=True)
    line, code = verdict(results, tables, named=arguments.tables is not None)
    print(line)
    return code


if __name__ == "__main__":
    sys.exit(main())
