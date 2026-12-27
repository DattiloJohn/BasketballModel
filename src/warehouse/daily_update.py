"""The README §1 daily update as one call: top up the data, then rebuild every table downstream.

Each step is an existing module's ``main(argv)``, run in the README's order; the first required
step that exits non-zero stops the update. The last step prints ``warehouse --check`` and fails
only for a stale table of a required step. Library code logs; the CLI prints the step table.

    python -m src.warehouse.daily_update
    python -m src.warehouse.daily_update --season 2026 --skip-fetch

:func:`refresh` is the notebook's choice: the whole update, or only the injury report and what it
feeds once an update has finished today.
"""

from __future__ import annotations

import argparse
import sys
import time
from collections.abc import Callable, Sequence
from datetime import date, datetime, timedelta
from typing import Final, Literal, NamedTuple, get_args
from zoneinfo import ZoneInfo

import duckdb
import pandas as pd

from src.core.config import get_logger
from src.espn import fetch_injuries, injury_report
from src.features import (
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
from src.modeling.win_model import CURRENT_SEASON
from src.nba import (
    fetch_advanced_logs,
    fetch_game_detail,
    fetch_game_logs,
    fetch_injury_reports,
    fetch_schedule,
    load_game_detail,
    load_injury_reports,
    load_tracking,
)
from src.odds import odds_api_close, odds_api_match, odds_api_props_close, odds_api_props_players
from src.warehouse import player_platinum, warehouse
from src.warehouse.warehouse_meta import record_ingest, stale_among_builders

logger = get_logger(__name__)

Main = Callable[[list[str] | None], int]
RefreshMode = Literal["injuries", "full", "none"]
INJURY_REFRESH_STEPS: Final[tuple[str, ...]] = (
    "fetch injuries",
    "injury report",
    "team_availability",
    "team_roster_detail",
    "team_lineup_metrics",
    "team_rapm",
    "team_rapm_variants",
    "team_pbp_strength",
    "player_game_features",
    "position_allowed",
    "player_bayes",
    "player_extra",
    "player_tracking",
    "platinum",
    "player platinum",
)
"""The steps a new injury report changes: what the half-hourly predictions rebuild."""
FULL_UPDATE_SOURCE: Final[str] = "daily_update"
"""``meta.ingest_log`` source of the whole update's records: ``started``, then ``finished`` only
if it fetched and every step succeeded."""
DETAIL_ENDPOINTS: Final[tuple[str, ...]] = (*fetch_game_detail.FIRST_PASS, "tracking")
"""The per-game responses fetched every day: the ones a table is built from."""
MAX_MINUTES: Final[str] = "8"
"""Each detail download stops after this long and resumes the next day, so that a blocked or slow
site cannot hold the update up into the 15:15 predictions. A normal day takes about a minute."""
EASTERN: Final[ZoneInfo] = ZoneInfo("America/New_York")


class Step(NamedTuple):
    """One command of the update: a name, the module's ``main`` and its arguments."""

    name: str
    main: Main
    arguments: tuple[str, ...] = ()
    fetches: bool = False
    """The step reads the network (skipped by ``--skip-fetch``)."""
    writes: tuple[str, ...] = ()
    """Bronze tables a fetch writes: each must be a timed game-day source (``as_of``). Empty for a
    fetch that only saves files (game detail, the injury archive), which a later step loads."""
    required: bool = True
    """Whether a failure stops the update. The research tables are not required: no adopted model
    reads them, so a failure leaves them stale and the predictions still run."""


class StepResult(NamedTuple):
    """What a step did."""

    name: str
    status: str
    """``ok``, ``failed`` (the update stopped here), ``incomplete`` (an optional step failed) or
    ``skipped``."""
    seconds: float


def steps(season: int) -> tuple[Step, ...]:
    """The update's steps in README §1 order for ``season``."""
    year = str(season)
    return (
        Step(
            "fetch game logs",
            fetch_game_logs.main,
            ("--seasons", year),
            fetches=True,
            writes=tuple(fetch_game_logs.TABLES.values()),
        ),
        Step(
            "fetch schedule",
            fetch_schedule.main,
            ("--seasons", year),
            fetches=True,
            writes=(fetch_schedule.TABLE,),
        ),
        Step(
            "fetch advanced logs",
            fetch_advanced_logs.main,
            ("--seasons", year),
            fetches=True,
            writes=(
                *(chosen.table for chosen in fetch_advanced_logs.MEASURES),
                fetch_advanced_logs.BIO_TABLE,
            ),
        ),
        Step("silver", warehouse.main, ("--layers", "silver")),
        Step(
            "fetch game detail",  # after silver: it asks for the games silver says were played
            fetch_game_detail.main,
            ("--seasons", year, "--endpoints", *DETAIL_ENDPOINTS, "--max-minutes", MAX_MINUTES),
            fetches=True,
            required=False,
        ),
        Step(
            "fetch injury archive",
            fetch_injury_reports.main,
            ("--seasons", year, "--max-minutes", MAX_MINUTES),
            fetches=True,
            required=False,
        ),
        Step("game detail", load_game_detail.main, ("--seasons", year), required=False),
        Step("tracking box scores", load_tracking.main, required=False),
        Step(
            "parse injury archive",
            load_injury_reports.main,
            ("--parse", "--new-only", "--seasons", year),
            required=False,
        ),
        Step("injury archive", load_injury_reports.main, required=False),
        Step("team_strength", team_strength.main),
        Step("game_officials", officials.main, required=False),
        Step("game_kalman", team_bayes.main),
        Step("team_form", team_form.main),
        Step("fetch injuries", fetch_injuries.main, fetches=True, writes=(fetch_injuries.TABLE,)),
        Step("injury report", injury_report.main),
        Step("team_availability", player_availability.main),
        Step("team_schedule", schedule_context.main),
        Step("team_strength_variants", strength_variants.main),
        Step("team_standings", standings.main),
        Step("team_style", team_style.main),
        Step("team_roster_detail", roster_detail.main),
        Step("team_lineup_metrics", lineup_metrics.main),
        Step("team_rapm", team_rapm.main),
        Step("team_rapm_variants", team_rapm_variants.main, required=False),
        Step("team_pbp_strength", pbp_strength.main, required=False),
        Step("game_context", game_context.main),
        Step("league_trends", league_trends.main),
        Step("team_allowed", team_allowed.main),
        Step("player_game_features", player_game_features.main),
        Step("position_allowed", position_allowed.main),
        Step("player_bayes", player_bayes.main),
        Step("player_extra", player_extra.main),
        Step("player_tracking", player_tracking.main, required=False),
        Step("platinum", warehouse.main, ("--layers", "platinum")),
        Step("player platinum", player_platinum.main),
        Step("odds match", odds_api_match.main),
        Step("odds close", odds_api_close.main),
        Step("prop players", odds_api_props_players.main),
        Step("prop close", odds_api_props_close.main),
        Step("check", check_update_tables),
    )


def check_update_tables(argv: list[str] | None = None) -> int:
    """``warehouse --check``, failing only for a stale table of a required step.

    A stale table of an optional step (one that failed, or stints of an older season after a
    change to their loader) is reported but does not fail the update.

    Returns:
        1 if a required step's table is stale for a reason of its own, else 0.
    """
    warehouse.main(["--check"])  # the full report, optional tables included
    modules = {step.main.__module__ for step in steps(CURRENT_SEASON) if step.required}
    with warehouse.connect(read_only=True) as connection:
        stale = stale_among_builders(connection, modules)
    for verdict in stale:
        logger.error("%s is stale after the update: %s", verdict.table, verdict.reason)
    if not stale:
        logger.info("every required table is current; any stale one above is a research table")
    return int(bool(stale))


def fetched_tables(season: int = CURRENT_SEASON) -> list[str]:
    """Every bronze table the update's fetches write."""
    return [table for step in steps(season) for table in step.writes]


def run_daily_update(
    season: int = CURRENT_SEASON, skip_fetch: bool = False, plan: Sequence[Step] | None = None
) -> list[StepResult]:
    """Run the steps in order, stopping at the first failure of a required step.

    Without a ``plan`` this is the whole update, recorded as :data:`FULL_UPDATE_SOURCE`.

    Returns:
        One result per step; steps after a failure are ``skipped``.
    """
    if plan is None:
        _record_full_update("started")
    results: list[StepResult] = []
    failed = False
    for step in plan if plan is not None else steps(season):
        if failed or (skip_fetch and step.fetches):
            results.append(StepResult(step.name, "skipped", 0.0))
            continue
        started = time.perf_counter()
        try:
            code = step.main(list(step.arguments))
        except SystemExit as error:  # argparse and some CLIs exit instead of returning
            code = int(error.code) if isinstance(error.code, int) else 1
        except Exception:  # a failed gate, a locked warehouse, a bad response: stop here
            logger.exception("%s raised", step.name)
            code = 1
        failed = code != 0 and step.required
        status = "ok" if code == 0 else "failed" if failed else "incomplete"
        logger.info("%s: exit %s", step.name, code)
        results.append(StepResult(step.name, status, time.perf_counter() - started))
    if plan is None and not skip_fetch and not failed:
        _record_full_update("finished")
    return results


def _record_full_update(detail: str) -> None:
    with warehouse.connect() as connection:
        record_ingest(connection, FULL_UPDATE_SOURCE, detail, 0)


def injury_refresh_plan(season: int = CURRENT_SEASON) -> list[Step]:
    """The :data:`INJURY_REFRESH_STEPS` of the update, in its order."""
    return [step for step in steps(season) if step.name in INJURY_REFRESH_STEPS]


def full_update_ran_on(connection: duckdb.DuckDBPyConnection, day: date) -> bool:
    """Whether the warehouse is ready for ``day``'s predictions without a full update.

    The latest whole update must have finished on ``day`` (US Eastern) or later, and every game
    scheduled the day before must have its result (an update run just after midnight can precede
    the last games), unless it was postponed or cancelled.
    """
    latest = connection.execute(
        "SELECT detail, loaded_at FROM meta.ingest_log WHERE source = ? "
        "ORDER BY loaded_at DESC LIMIT 1",
        [FULL_UPDATE_SOURCE],
    ).fetchone()
    if not latest or latest[0] != "finished" or latest[1].astimezone(EASTERN).date() < day:
        return False
    counted = ", ".join(f"'{digit}'" for digit in warehouse.SEASON_TYPE_BY_GAME_ID_DIGIT)
    unplayed = connection.execute(
        f"""
        SELECT count(*) FROM bronze.nba_schedule
        WHERE game_date_est = ? AND substr(game_id, 3, 1) IN ({counted})
          AND home_team_id <> 0 AND away_team_id <> 0
          AND trim(coalesce(game_status_text, '')) NOT IN ('PPD', 'CNCL')
          AND game_id NOT IN (SELECT game_id FROM silver.games)
        """,
        [day - timedelta(days=1)],
    ).fetchone()
    return unplayed == (0,)


def refresh(mode: RefreshMode, season: int = CURRENT_SEASON) -> list[StepResult]:
    """Refresh the warehouse before predicting.

    ``"injuries"`` runs :func:`injury_refresh_plan` if an update has finished today, and the
    whole update otherwise, so last night's results are never missing.

    Returns:
        The step results; empty for ``"none"``.

    Raises:
        ValueError: If ``mode`` is not a :data:`RefreshMode`.
    """
    if mode not in get_args(RefreshMode):
        raise ValueError(f"refresh mode must be one of {get_args(RefreshMode)}, not {mode!r}")
    if mode == "none":
        return []
    if mode == "injuries":
        with warehouse.connect(read_only=True) as connection:
            current = full_update_ran_on(connection, datetime.now(EASTERN).date())
        if current:
            return run_daily_update(season, plan=injury_refresh_plan(season))
        logger.warning("no full update has finished today: running it instead")
    return run_daily_update(season)


def result_table(results: Sequence[StepResult]) -> pd.DataFrame:
    """The results as a table."""
    return pd.DataFrame(results).round({"seconds": 1})


def main(argv: list[str] | None = None) -> int:
    """Run the daily update; exit 1 if a step failed."""
    parser = argparse.ArgumentParser(description="Top up the data and rebuild everything")
    parser.add_argument("--season", type=int, default=CURRENT_SEASON)
    parser.add_argument("--skip-fetch", action="store_true", help="rebuild only, no network")
    arguments = parser.parse_args(argv)
    results = run_daily_update(arguments.season, arguments.skip_fetch)
    print(result_table(results).to_string(index=False))
    return int(any(result.status == "failed" for result in results))


if __name__ == "__main__":
    sys.exit(main())
