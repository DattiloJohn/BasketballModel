"""Project the upcoming games' player props: mean, fair line and P(over) at common lines.

Fits one prop candidate on every played player-game (split as a walk-forward fold is: the first
80% fits the mean, the last 20% sets the dispersion) and projects the rows of
``platinum.player_inference_set``: the players the injury report does not rule out, with features
from every result known today. For each player it reports

* ``mean`` and ``alpha`` - the predicted distribution (negative binomial),
* ``fair_line`` - the half-point line whose P(over) is closest to one half, and
* P(over) at the fair line and at the lines around it (:data:`LINE_OFFSETS`), with the American
  odds that probability is worth, so a posted line and price can be read against the model.

There is no live props pull: the notebooks show the projection, and a posted line is compared by
hand (or with :func:`prop_distributions.p_over`). Saved projections go to
``meta.player_prop_predictions`` with the times the moneyline predictions carry: ``predicted_at``,
``tipoff_utc``, ``lead_minutes``, ``injury_snapshot_at`` and ``inputs_as_of``. A projection is
refused if its inputs are newer than it, and a game that has tipped off is not saved.

CLI
---
    python -m src.modeling.prop_predict --market points              # next day with games
    python -m src.modeling.prop_predict --market pra --days 2 --no-save
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import date, datetime
from typing import Final

import duckdb
import numpy as np
import pandas as pd

from src.core.config import get_logger
from src.modeling import prop_distributions as dist
from src.modeling.predict import injury_snapshot_time, tipoffs
from src.modeling.prop_model import (
    ADOPTED_MIN20_MODELS,
    ADOPTED_PROP_MODELS,
    MARKETS,
    MIN_EXPECTED_MINUTES,
    MIN_PRIOR_APPEARANCES,
    FloatArray,
    PropMarket,
    ZeroInflatedAlpha,
    candidate,
    fit_distribution,
    load_allowed,
    load_prop_frame,
)
from src.warehouse import as_of
from src.warehouse.warehouse import connect
from src.warehouse.warehouse_meta import utc_now

logger = get_logger(__name__)

TABLE: Final[str] = as_of.PROP_PREDICTIONS_TABLE
LINE_OFFSETS: Final[tuple[int, ...]] = (-2, -1, 0, 1, 2)
"""Lines shown around the fair line (the lines books post move in whole numbers)."""
WIDE_LINE_OFFSETS: Final[tuple[int, ...]] = (-3, -2, -1, 0, 1, 2, 3)
"""Points and PRA have a wider spread of posted lines."""
WIDE_MARKETS: Final[frozenset[str]] = frozenset({"points", "pra"})
TIMED_COLUMNS: Final[dict[str, str]] = {
    "predicted_at": "TIMESTAMPTZ",
    "model": "VARCHAR",
    "market": "VARCHAR",
    "fitted_through": "DATE",
    "game_id": "VARCHAR",
    "game_date": "DATE",
    "player_id": "BIGINT",
    "player_name": "VARCHAR",
    "team_id": "BIGINT",
    "opponent_team_id": "BIGINT",
    "exp_min": "DOUBLE",
    "mean": "DOUBLE",
    "alpha": "DOUBLE",
    "zero": "DOUBLE",
    "median": "DOUBLE",
    "fair_line": "DOUBLE",
    "p_over_fair": "DOUBLE",
    "tipoff_utc": "TIMESTAMPTZ",
    "lead_minutes": "DOUBLE",
    "injury_snapshot_at": "TIMESTAMPTZ",
    "inputs_as_of": "TIMESTAMPTZ",
}
"""Columns of the saved projections (``zero``: the share of extra zeros, 0 for a plain negative
binomial; added 2026-11-24, so earlier rows hold NULL)."""


@dataclass(frozen=True)
class FittedProp:
    """A prop model fitted on every played game: its mean model and its dispersion."""

    market: PropMarket
    name: str
    predict_mean: Callable[[pd.DataFrame], FloatArray]
    predict_alpha: Callable[[pd.DataFrame], FloatArray]
    fitted_through: date
    min_expected_minutes: float = MIN_EXPECTED_MINUTES
    """Players expected to play less are not projected (a 20+ minute model's own floor)."""
    predict_zero: Callable[[pd.DataFrame], FloatArray] | None = None
    """A zero-inflated model's share of extra zeros (``None``: a plain negative binomial)."""


def fit_prop_candidate(
    frame: pd.DataFrame, market: PropMarket, name: str, allowed: Sequence[str]
) -> FittedProp:
    """Fit a registered candidate on every played player-game with an earlier appearance."""
    chosen = candidate(name)
    train = frame[frame["n_prior"] >= 1]
    if chosen.min_expected_minutes is not None:
        train = train[train["exp_min"] >= chosen.min_expected_minutes]
    predictor, alpha = fit_distribution(chosen, market, train, allowed)
    through = pd.Timestamp(train["game_date"].max()).date()
    floor = max(MIN_EXPECTED_MINUTES, chosen.min_expected_minutes or 0.0)
    zero = alpha.zero if isinstance(alpha, ZeroInflatedAlpha) else None
    return FittedProp(market, name, predictor, alpha, through, floor, zero)


def load_upcoming_players(
    connection: duckdb.DuckDBPyConnection, on: date | None, days: int
) -> pd.DataFrame:
    """Upcoming player rows on ``on`` (or the next ``days`` dates with games from today)."""
    upcoming = connection.execute(
        "SELECT i.*, u.home_team, u.away_team, u.home_team_id "
        "FROM platinum.player_inference_set AS i "
        "JOIN silver.upcoming_games AS u USING (game_id) "
        "WHERE i.game_date >= current_date ORDER BY i.game_date, i.game_id, i.team_id, i.player_id"
    ).df()
    if upcoming.empty:
        return upcoming
    dates = pd.to_datetime(upcoming["game_date"]).dt.date
    if on is not None:
        return upcoming[dates == on].reset_index(drop=True)
    wanted = sorted(dates.unique())[:days]
    return upcoming[dates.isin(wanted)].reset_index(drop=True)


def fair_american(probability: FloatArray) -> FloatArray:
    """The American odds a probability is worth (no vig)."""
    p = np.clip(probability, 1e-4, 1 - 1e-4)
    return np.asarray(np.where(p >= 0.5, -100.0 * p / (1.0 - p), 100.0 * (1.0 - p) / p))


def project(
    fitted: FittedProp,
    upcoming: pd.DataFrame,
    min_expected_minutes: float = MIN_EXPECTED_MINUTES,
    min_prior: int = MIN_PRIOR_APPEARANCES,
) -> pd.DataFrame:
    """The scoring-population players with their projection, fair line and P(over) ladder.

    ``team`` and ``opponent`` are the players' side's and the other side's abbreviations.
    """
    floor = max(min_expected_minutes, fitted.min_expected_minutes)
    rows = upcoming[
        (upcoming["exp_min"] >= floor) & (upcoming["n_prior"] >= min_prior)
    ].reset_index(drop=True)
    if rows.empty:
        return rows
    mean = np.maximum(fitted.predict_mean(rows), dist.MIN_MEAN)
    alpha = fitted.predict_alpha(rows)
    zero = fitted.predict_zero(rows) if fitted.predict_zero else np.zeros(len(rows))
    fair = dist.fair_line(mean, alpha, zero)
    home = rows["team_id"] == rows["home_team_id"]
    identifiers = [
        "game_id", "game_date", "player_id", "player_name", "team_id", "opponent_team_id", "exp_min"
    ]  # fmt: skip
    result = rows[identifiers].assign(
        team=np.where(home, rows["home_team"], rows["away_team"]),
        opponent=np.where(home, rows["away_team"], rows["home_team"]),
        mean=mean,
        alpha=alpha,
        zero=zero,
        median=dist.median(mean, alpha, zero),
        fair_line=fair,
    )
    result["p_over_fair"] = dist.p_over_no_push(mean, alpha, fair, zero)
    offsets = WIDE_LINE_OFFSETS if fitted.market.name in WIDE_MARKETS else LINE_OFFSETS
    for offset in offsets:
        label = f"{offset:+d}"
        result[f"p_over_{label}"] = dist.p_over_no_push(mean, alpha, fair + offset, zero)
        result[f"odds_over_{label}"] = np.round(fair_american(result[f"p_over_{label}"].to_numpy()))
    ordered = result.sort_values(["game_date", "game_id", "mean"], ascending=[True, True, False])
    return ordered.reset_index(drop=True)


def ensure_prop_predictions_table(connection: duckdb.DuckDBPyConnection) -> None:
    """Create :data:`TABLE` if it does not exist."""
    columns = ", ".join(f'"{name}" {kind}' for name, kind in TIMED_COLUMNS.items())
    connection.execute(f"CREATE TABLE IF NOT EXISTS {TABLE} ({columns})")
    connection.execute(f"ALTER TABLE {TABLE} ADD COLUMN IF NOT EXISTS zero DOUBLE")


def _timestamp(moment: datetime | None) -> pd.Timestamp:
    """``moment`` as a pandas time (``NaT`` for ``None``)."""
    return pd.Timestamp(moment) if moment is not None else pd.Timestamp("NaT")


def timed_prop_rows(
    connection: duckdb.DuckDBPyConnection,
    projections: pd.DataFrame,
    market: PropMarket,
    model: str,
    fitted_through: date,
    predicted_at: datetime,
) -> pd.DataFrame:
    """The rows to save, with their times; games that have tipped off are left out.

    Raises:
        ValueError: If an input was loaded after ``predicted_at`` (a clock or replay error).
    """
    inputs_as_of = as_of.latest_input_time(connection)
    if inputs_as_of is not None and inputs_as_of > predicted_at:
        raise ValueError(f"inputs loaded at {inputs_as_of}, after the prediction at {predicted_at}")
    rows = projections.reset_index(drop=True)
    tipoff = tipoffs(connection, rows["game_id"].tolist()).reset_index(drop=True)
    stamp = pd.Timestamp(predicted_at)
    snapshot = injury_snapshot_time(connection)
    rows = rows.assign(
        predicted_at=stamp,
        model=model,
        market=market.name,
        fitted_through=fitted_through,
        tipoff_utc=tipoff,
        lead_minutes=(tipoff - stamp).dt.total_seconds() / 60,
        injury_snapshot_at=_timestamp(snapshot),
        inputs_as_of=_timestamp(inputs_as_of),
    )
    started = rows["lead_minutes"] <= 0
    if started.any():
        logger.warning("not saving %d players of games that have tipped off", int(started.sum()))
    return rows[~started][list(TIMED_COLUMNS)].reset_index(drop=True)


def save_prop_predictions(
    connection: duckdb.DuckDBPyConnection,
    projections: pd.DataFrame,
    market: PropMarket,
    model: str,
    fitted_through: date,
    predicted_at: datetime | None = None,
) -> int:
    """Append the projections to :data:`TABLE` with their times; return the rows saved."""
    ensure_prop_predictions_table(connection)
    rows = timed_prop_rows(
        connection, projections, market, model, fitted_through, predicted_at or utc_now()
    )
    connection.register("_prop_predictions", rows)
    try:
        connection.execute(f"INSERT INTO {TABLE} BY NAME SELECT * FROM _prop_predictions")
    finally:
        connection.unregister("_prop_predictions")
    return len(rows)


def main(argv: list[str] | None = None) -> int:
    """Project the next day's props for one market."""
    parser = argparse.ArgumentParser(description="Project upcoming player props")
    parser.add_argument("--market", choices=list(MARKETS), required=True)
    parser.add_argument("--model", help="a registered prop candidate (default: the adopted one)")
    parser.add_argument(
        "--min20", action="store_true", help="the 20+ minute model (players averaging 20+ minutes)"
    )
    parser.add_argument("--date", type=date.fromisoformat, help="one date (default: next)")
    parser.add_argument("--days", type=int, default=1)
    parser.add_argument("--no-save", action="store_true")
    arguments = parser.parse_args(argv)
    market = MARKETS[arguments.market]
    adopted = ADOPTED_MIN20_MODELS if arguments.min20 else ADOPTED_PROP_MODELS
    name = arguments.model or adopted[market.name]
    with connect(read_only=arguments.no_save) as connection:
        frame = load_prop_frame(connection)
        allowed = load_allowed(connection)
        fitted = fit_prop_candidate(frame, market, name, allowed)
        upcoming = load_upcoming_players(connection, arguments.date, arguments.days)
        projections = project(fitted, upcoming)
        if projections.empty:
            print("no upcoming players")
            return 0
        print(projections.round(3).to_string())
        if not arguments.no_save:
            saved = save_prop_predictions(
                connection, projections, market, name, fitted.fitted_through
            )
            print(f"saved {saved} projections to {TABLE}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
