"""Team strength as a Kalman filter on the scoring margin: a Bayesian rating with uncertainty.

Elo moves a rating by a fixed step after each game. This is the Bayesian version of the same idea.
Each team's strength ``s`` (points per game above an average team) has a Gaussian posterior, and
the home advantage ``h`` is a state of its own. A played game with home side ``i`` and away side
``j`` is one noisy observation::

    margin = h * (1 - neutral) + s_i - s_j + noise        noise ~ N(0, observation_variance)

The filter keeps one joint mean and covariance over every team and ``h``, so a game also moves the
teams the two sides have played (through their shared opponents). Between games a team's strength
drifts (``process_variance`` per game played). Between seasons every strength shrinks toward the
league mean by ``season_carry`` and gains ``season_variance``, and ``h`` drifts by
``home_advantage_drift``: this tests the README §9 item 2 claim that the home advantage fell.

Values are recorded *before* each game updates them, and an upcoming game updates nothing, as for
Elo (README §4). The home-win probability is the normal CDF of the predicted margin over its
predictive standard deviation.

``gold.game_kalman``  one row per game (played and upcoming), joined into
``platinum.game_features`` as it is.

CLI
---
    python -m src.features.team_bayes          # build gold.game_kalman
    python -m src.features.team_bayes --tune   # parameter sweep on seasons <= 2018, no writes
"""

from __future__ import annotations

import argparse
import itertools
import math
import sys
from collections.abc import Sequence
from typing import Final

import duckdb
import numpy as np
import numpy.typing as npt
import pandas as pd
from pydantic import BaseModel, ConfigDict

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

SOURCES: Final[tuple[str, ...]] = (
    "src/features/team_bayes.py",
    "src/warehouse/warehouse.py",
)
BUILDER_COMMAND: Final[str] = "python -m src.features.team_bayes"
TABLE: Final[str] = "gold.game_kalman"

FIRST_SCORED_SEASON: Final[int] = 2011
"""2010-11 starts every team at the mean, so it is a burn-in season and never scored."""
LAST_TUNING_SEASON: Final[int] = 2018
"""Parameters are tuned on seasons up to here; later seasons stay out of every choice."""
LOGIT_LIMIT: Final[float] = 8.0
OUTPUT_COLUMNS: Final[tuple[str, ...]] = (
    "home_strength",
    "away_strength",
    "strength_diff",
    "strength_sd",
    "home_advantage",
    "margin",
    "margin_sd",
    "prob_home",
)


class KalmanSettings(BaseModel):
    """The filter's variances and the between-season shrinkage (points and points squared)."""

    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")

    process_variance: float = 0.1
    """Variance a team's strength gains per game it plays."""
    observation_variance: float = 144.0
    """Variance of a game's margin around the strengths (the margin's standard deviation is ~12)."""
    prior_variance: float = 25.0
    """A team's variance the first time it is seen (strength standard deviation 5)."""
    season_carry: float = 0.9
    """Share of a strength kept into the next season (the rest returns to the league mean)."""
    season_variance: float = 6.0
    """Variance added to every strength between seasons."""
    home_advantage_prior: float = 2.5
    home_advantage_variance: float = 1.0
    home_advantage_drift: float = 0.0
    """Variance the home advantage gains between seasons (0: one constant home advantage)."""


KALMAN: Final[KalmanSettings] = KalmanSettings()
"""The settings in use (chosen 2026-11-02 with ``--tune``, Brier on 2011-2018 only).

The surface is a plateau: 0.20884 for process variance 0.1, observation variance 121-144, carry
0.9-1.0 and season variance 6, against Elo's 0.20920 at its best. A drifting home advantage (0.1
or 0.2) was a little worse on 2011-2018 (0.20894), so the constant one was kept; whether it
matters after 2018, when the real home advantage fell, is for the confirmation seasons to say."""

TUNING_GRID: Final[dict[str, tuple[float, ...]]] = {
    "process_variance": (0.1, 0.2, 0.4),
    "season_carry": (0.9, 0.95, 1.0),
    "season_variance": (6.0, 10.0, 16.0),
    "home_advantage_drift": (0.0, 0.1),
    "observation_variance": (121.0, 144.0),
}
"""The ``--tune`` sweep (108 settings). Round 1 (fixed in advance: process variance 0.02-0.1, carry
0.6-0.9, season variance 3-6, drift 0-0.2, observation variance 144 and 169) put its best setting
on the upper edge of three axes (Brier 0.20884 against Elo's 0.20920), so round 2 moved the grid
up; both rounds read 2011-2018 only."""


def _next_season(
    mean: FloatArray, cov: FloatArray, seen: npt.NDArray[np.bool_], settings: KalmanSettings
) -> tuple[FloatArray, FloatArray]:
    """Shrink every strength toward 0, inflate the seen teams' variance, let ``h`` drift."""
    teams = len(mean) - 1
    scale = np.ones(len(mean))
    scale[:teams] = settings.season_carry
    mean = mean * scale
    cov = cov * np.outer(scale, scale)
    seen_teams = np.flatnonzero(seen)
    cov[seen_teams, seen_teams] += settings.season_variance
    cov[teams, teams] += settings.home_advantage_drift
    return mean, cov


def _normal_cdf(value: float) -> float:
    return 0.5 * (1.0 + math.erf(value / math.sqrt(2.0)))


def _update_day(
    mean: FloatArray,
    cov: FloatArray,
    played: Sequence[tuple[int, int, float, float]],
    q: float,
    noise: float,
    home_state: int,
) -> tuple[FloatArray, FloatArray]:
    """Apply one day's played games, in order, to the state every game of the day was read from.

    Each entry is ``(home, away, home-court indicator, margin)``. Reading all of a day's
    games before any update keeps a game's features free of the other games played that day (they
    share the home advantage and, through the covariance, the strengths).
    """
    for i, j, court, margin in played:
        direction = np.zeros(home_state + 1)
        direction[i], direction[j], direction[home_state] = 1.0, -1.0, court
        cov[i, i] += q
        cov[j, j] += q
        covariance_direction = cov @ direction
        total = float(direction @ covariance_direction) + noise
        gain = covariance_direction / total
        mean = mean + gain * (margin - float(direction @ mean))
        cov = cov - np.outer(gain, covariance_direction)
    return mean, cov


def kalman_ratings(games: pd.DataFrame, settings: KalmanSettings = KALMAN) -> pd.DataFrame:
    """Pre-game strengths, home advantage, predicted margin and home-win probability per game.

    ``games`` must be in game order and carry ``season``, ``home_team_id``, ``away_team_id``,
    ``neutral_site``, ``home_score``, ``away_score`` and ``played``; the result has the
    :data:`OUTPUT_COLUMNS` in the frame's order. Before each game the stored state is read; after a
    played game it is updated. An unplayed game updates nothing.
    """
    teams = sorted(
        {int(team) for team in pd.concat([games["home_team_id"], games["away_team_id"]])}
    )
    index = {team: position for position, team in enumerate(teams)}
    home_state = len(teams)
    mean: FloatArray = np.zeros(home_state + 1)
    mean[home_state] = settings.home_advantage_prior
    cov: FloatArray = np.diag(
        [settings.prior_variance] * home_state + [settings.home_advantage_variance]
    )
    seen = np.zeros(home_state, dtype=bool)
    season: int | None = None
    q, noise = settings.process_variance, settings.observation_variance
    output = np.empty((len(games), len(OUTPUT_COLUMNS)))
    rows = zip(
        games["season"], games["home_team_id"], games["away_team_id"], games["neutral_site"],
        games["home_score"], games["away_score"], games["played"], strict=True,
    )  # fmt: skip
    days = (
        games["game_date"].to_numpy() if "game_date" in games else np.arange(len(games))
    )  # without dates every game is its own day
    pending: list[tuple[int, int, float, float]] = []
    previous_day = None
    for position, (game_season, home, away, neutral, home_pts, away_pts, played) in enumerate(rows):
        if days[position] != previous_day:
            mean, cov = _update_day(mean, cov, pending, q, noise, home_state)
            pending, previous_day = [], days[position]
        if game_season != season:
            if season is not None:
                mean, cov = _next_season(mean, cov, seen, settings)
            season = int(game_season)
        i, j = index[int(home)], index[int(away)]
        for team in (i, j):
            if not seen[team]:
                seen[team], mean[team], cov[team, team] = True, 0.0, settings.prior_variance
        direction = np.zeros(home_state + 1)
        direction[i], direction[j], direction[home_state] = 1.0, -1.0, 0.0 if neutral else 1.0
        strength_variance = float(direction @ cov @ direction) + 2 * q
        predicted = float(direction @ mean)
        total = strength_variance + noise
        difference_variance = cov[i, i] + cov[j, j] - 2 * cov[i, j] + 2 * q
        output[position] = (
            mean[i], mean[j], mean[i] - mean[j], math.sqrt(difference_variance),
            mean[home_state], predicted, math.sqrt(total), _normal_cdf(predicted / math.sqrt(total)),
        )  # fmt: skip
        if played:
            pending.append((i, j, 0.0 if neutral else 1.0, float(home_pts - away_pts)))
    _update_day(mean, cov, pending, q, noise, home_state)
    return pd.DataFrame(output, columns=list(OUTPUT_COLUMNS), index=games.index)


def game_kalman_frame(games: pd.DataFrame, settings: KalmanSettings = KALMAN) -> pd.DataFrame:
    """``gold.game_kalman`` rows: ``game_id`` and the pre-game Kalman columns."""
    rated = kalman_ratings(games, settings)
    probability = rated["prob_home"].clip(1e-9, 1 - 1e-9)
    logit = np.log(probability / (1 - probability)).clip(-LOGIT_LIMIT, LOGIT_LIMIT)
    frame = pd.DataFrame(
        {
            "game_id": games["game_id"],
            "kalman_strength_diff": rated["strength_diff"],
            "kalman_sd_diff": rated["strength_sd"],
            "kalman_home_adv": rated["home_advantage"],
            "kalman_margin": rated["margin"],
            "kalman_margin_sd": rated["margin_sd"],
            "kalman_logit": logit,
            "kalman_prob_home": rated["prob_home"],
        }
    )
    return frame


@atomic_build
def build_game_kalman(connection: duckdb.DuckDBPyConnection) -> int:
    """Create ``gold.game_kalman`` from the game spine, record it and run its quality gates."""
    games = load_game_spine(connection)
    frame = game_kalman_frame(games)
    has_upcoming = bool((~games["played"]).any())
    build = TableBuild(
        table=TABLE,
        layer="gold",
        sources=SOURCES,
        depends_on=("silver.games", *(("silver.upcoming_games",) if has_upcoming else ())),
        builder=BUILDER_COMMAND,
    )
    rows = materialize_frame(connection, build, frame)
    enforce_quality_rules(connection, TABLE, quality_rules(frame, len(games)))
    return rows


def quality_rules(frame: pd.DataFrame, spine_games: int) -> list[QualityRule]:
    """One row per spine game, probabilities inside (0, 1), a plausible mean home advantage."""
    probabilities = frame["kalman_prob_home"]
    return [
        QualityRule(
            check_name="one_row_per_game",
            passed=len(frame) == spine_games and frame["game_id"].is_unique,
            detail=f"{len(frame)} rows for {spine_games} spine games",
        ),
        QualityRule(
            check_name="probabilities_inside_0_1",
            passed=bool(((probabilities > 0) & (probabilities < 1)).all()),
            detail=f"kalman_prob_home in [{probabilities.min():.4f}, {probabilities.max():.4f}]",
        ),
        range_rule("mean_home_advantage", float(frame["kalman_home_adv"].mean()), 0.5, 5.0),
        range_rule("mean_strength_difference", float(frame["kalman_strength_diff"].mean()), -1, 1),
    ]


# ---------------------------------------------------------------------------
# Tuning
# ---------------------------------------------------------------------------
def tuning_brier(games: pd.DataFrame, settings: KalmanSettings) -> float:
    """The filter's Brier on played games of seasons ``FIRST_SCORED_SEASON..LAST_TUNING_SEASON``."""
    probabilities = kalman_ratings(games, settings)["prob_home"]
    scored = games["played"] & games["season"].between(FIRST_SCORED_SEASON, LAST_TUNING_SEASON)
    outcome = (games.loc[scored, "home_score"] > games.loc[scored, "away_score"]).astype(float)
    return float(((probabilities[scored] - outcome) ** 2).mean())


def tune_kalman(games: pd.DataFrame) -> pd.DataFrame:
    """Brier of every :data:`TUNING_GRID` setting on the tuning seasons, best first."""
    names = list(TUNING_GRID)
    results = []
    for values in itertools.product(*TUNING_GRID.values()):
        settings = KalmanSettings(**dict(zip(names, values, strict=True)))
        results.append({**settings.model_dump(), "brier": tuning_brier(games, settings)})
    return pd.DataFrame(results).sort_values("brier").reset_index(drop=True)


def main(argv: list[str] | None = None) -> int:
    """Build ``gold.game_kalman``, or ``--tune`` the filter's settings (read-only)."""
    parser = argparse.ArgumentParser(description="Build or tune gold.game_kalman (Kalman strength)")
    parser.add_argument("--tune", action="store_true", help="sweep settings on seasons <= 2018")
    arguments = parser.parse_args(argv)
    if arguments.tune:
        with connect(read_only=True) as connection:
            games = load_game_spine(connection)
        print(tune_kalman(games).round(5).head(15).to_string())
        return 0
    with connect() as connection:
        rows = build_game_kalman(connection)
    print(f"{TABLE}: {rows:,} games")
    return 0


if __name__ == "__main__":
    sys.exit(main())
