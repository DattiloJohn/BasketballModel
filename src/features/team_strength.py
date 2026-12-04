"""Team strength that carries across seasons: Elo ratings (after FiveThirtyEight's NBA model).

Every rolling feature resets each season, so on opening night the model has no view of a team.
Elo fills that gap: ratings update after every game, scaled by the margin of victory, move part of
the way back to the mean between seasons, and give the home side a fixed bonus (none at a neutral
site). Values are recorded *before* each game updates them, so no game sees its own result.

Upcoming games (``silver.upcoming_games``) get their pre-game ratings from every result known
today and update nothing.

``gold.team_strength``  one row per game (played and upcoming): each side's Elo before the game
and the Elo home-win probability.

CLI
---
    python -m src.features.team_strength          # build gold.team_strength
    python -m src.features.team_strength --tune   # parameter sweep on seasons <= 2018, no writes
"""

from __future__ import annotations

import argparse
import itertools
import sys
from collections.abc import Mapping
from typing import Final

import duckdb
import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict

from src.core.config import get_logger
from src.warehouse.warehouse import connect, load_game_spine
from src.warehouse.warehouse_meta import (
    QualityRule,
    TableBuild,
    atomic_build,
    enforce_quality_rules,
    materialize_table,
    range_rule,
)

logger = get_logger(__name__)

SOURCES: Final[tuple[str, ...]] = (
    "src/features/team_strength.py",
    "src/warehouse/warehouse.py",
)
BUILDER_COMMAND: Final[str] = "python -m src.features.team_strength"
TABLE: Final[str] = "gold.team_strength"

FIRST_SCORED_SEASON: Final[int] = 2011
"""2010-11 starts every team at the mean, so it is a burn-in season and never scored."""
LAST_TUNING_SEASON: Final[int] = 2018
"""Parameters are tuned on seasons up to here; later seasons stay out of every choice."""


class EloSettings(BaseModel):
    """Elo ratings with a margin-of-victory multiplier (FiveThirtyEight's NBA Elo)."""

    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")

    mean_rating: float = 1500.0
    k_factor: float = 20.0
    """Rating points moved per unit of surprise, before the margin multiplier (538: 20)."""
    home_advantage: float = 80.0
    """Elo points for the home side; 0 at a neutral site (538: 100).

    ``--tune`` (Elo Brier on 2011-2018 only, 2010-11 burn-in; chosen 2026-10-26): home advantage
    80 beat 100 at every K and reversion (0.20922 vs 0.21023 at K 20, reversion 1/4) and 60
    (0.20941). The K surface is flat (15: 0.20921, 20: 0.20922, 25: 0.20972), so 538's K was kept;
    reversion 1/4 beat 0.4 at K 20 and home advantage 80 (0.20922 vs 0.20935).
    """
    season_reversion: float = 0.25
    """Share of each rating's distance from the mean removed between seasons (538: 1/4)."""


ELO: Final[EloSettings] = EloSettings()

TUNING_GRID: Final[dict[str, tuple[float, ...]]] = {
    "k_factor": (15.0, 20.0, 25.0),
    "home_advantage": (60.0, 80.0, 100.0),
    "season_reversion": (0.25, 0.4),
}
"""The ``--tune`` sweep, fixed in advance."""


def margin_multiplier(margin: float, winner_gap: float) -> float:
    """FiveThirtyEight's NBA margin-of-victory multiplier.

    ``(|margin| + 3) ** 0.8 / (7.5 + 0.006 * winner_gap)``, where ``winner_gap`` is the winner's
    rating edge including home court: a favourite's blowout moves ratings less than an underdog's.
    """
    return float((abs(margin) + 3) ** 0.8 / (7.5 + 0.006 * winner_gap))


def _reverted_to_mean(ratings: dict[int, float], settings: EloSettings) -> dict[int, float]:
    """Every team's rating moved ``season_reversion`` of the way back to the mean (new season)."""
    return {
        team: settings.mean_rating
        + (rating - settings.mean_rating) * (1 - settings.season_reversion)
        for team, rating in ratings.items()
    }


def elo_ratings(
    games: pd.DataFrame,
    settings: EloSettings = ELO,
    home_advantage_by_season: Mapping[int, float] | None = None,
) -> pd.DataFrame:
    """Pre-game Elo and home-win probability for every game, in the frame's order.

    ``games`` must be in game order and carry ``season``, ``home_team_id``, ``away_team_id``,
    ``neutral_site``, ``home_score``, ``away_score`` and ``played``. Before each game the stored
    ratings are read; after a played game they are updated. An unplayed game updates nothing.
    ``home_advantage_by_season`` replaces ``settings.home_advantage`` in the seasons it lists.
    """
    ratings: dict[int, float] = {}
    season: int | None = None
    home_advantage = settings.home_advantage
    output = np.empty((len(games), 3))
    rows = zip(
        games["season"], games["home_team_id"], games["away_team_id"], games["neutral_site"],
        games["home_score"], games["away_score"], games["played"], strict=True,
    )  # fmt: skip
    for position, (game_season, home, away, neutral, home_pts, away_pts, played) in enumerate(rows):
        if game_season != season:
            season = int(game_season)
            ratings = _reverted_to_mean(ratings, settings)
            home_advantage = (home_advantage_by_season or {}).get(season, settings.home_advantage)
        home_rating = ratings.setdefault(int(home), settings.mean_rating)
        away_rating = ratings.setdefault(int(away), settings.mean_rating)
        gap = home_rating - away_rating + (0.0 if neutral else home_advantage)
        home_probability = 1 / (1 + 10 ** (-gap / 400))
        output[position] = (home_rating, away_rating, home_probability)
        if not played:
            continue
        home_won = home_pts > away_pts
        winner_gap = gap if home_won else -gap
        shift = (
            settings.k_factor
            * margin_multiplier(home_pts - away_pts, winner_gap)
            * (float(home_won) - home_probability)
        )
        ratings[int(home)] = home_rating + shift
        ratings[int(away)] = away_rating - shift
    return pd.DataFrame(
        output, columns=["home_elo_pre", "away_elo_pre", "elo_prob_home"], index=games.index
    )


def team_strength_frame(games: pd.DataFrame, settings: EloSettings = ELO) -> pd.DataFrame:
    """``gold.team_strength`` rows: ``game_id`` and the pre-game Elo columns."""
    return pd.concat([games[["game_id"]], elo_ratings(games, settings)], axis=1)


@atomic_build
def build_team_strength(connection: duckdb.DuckDBPyConnection) -> int:
    """Create ``gold.team_strength`` from the game spine, record it and run its quality gates."""
    games = load_game_spine(connection)
    strength = team_strength_frame(games)
    connection.register("_team_strength", strength)
    has_upcoming = bool((~games["played"]).any())
    build = TableBuild(
        table=TABLE,
        layer="gold",
        sources=SOURCES,
        depends_on=("silver.games", *(("silver.upcoming_games",) if has_upcoming else ())),
        builder=BUILDER_COMMAND,
    )
    try:
        rows = materialize_table(
            connection,
            build,
            "SELECT game_id, home_elo_pre, away_elo_pre, elo_prob_home FROM _team_strength",
        )
    finally:
        connection.unregister("_team_strength")
    enforce_quality_rules(connection, TABLE, quality_rules(strength, len(games)))
    return rows


def quality_rules(strength: pd.DataFrame, spine_games: int) -> list[QualityRule]:
    """One row per spine game, probabilities strictly inside (0, 1), ratings near the mean."""
    probabilities = strength["elo_prob_home"]
    return [
        QualityRule(
            check_name="one_row_per_game",
            passed=len(strength) == spine_games and strength["game_id"].is_unique,
            detail=f"{len(strength)} rows for {spine_games} spine games",
        ),
        QualityRule(
            check_name="probabilities_inside_0_1",
            passed=bool(((probabilities > 0) & (probabilities < 1)).all()),
            detail=f"elo_prob_home in [{probabilities.min():.4f}, {probabilities.max():.4f}]",
        ),
        range_rule(
            "mean_pre_game_rating",
            float(pd.concat([strength["home_elo_pre"], strength["away_elo_pre"]]).mean()),
            1450.0,
            1550.0,
        ),
    ]


# ---------------------------------------------------------------------------
# Tuning
# ---------------------------------------------------------------------------
def tuning_brier(games: pd.DataFrame, settings: EloSettings) -> float:
    """Elo's Brier on played games of seasons ``FIRST_SCORED_SEASON..LAST_TUNING_SEASON``."""
    probabilities = elo_ratings(games, settings)["elo_prob_home"]
    scored = games["played"] & games["season"].between(FIRST_SCORED_SEASON, LAST_TUNING_SEASON)
    outcome = (games.loc[scored, "home_score"] > games.loc[scored, "away_score"]).astype(float)
    return float(((probabilities[scored] - outcome) ** 2).mean())


def tune_elo(games: pd.DataFrame) -> pd.DataFrame:
    """Brier of every :data:`TUNING_GRID` setting on the tuning seasons, best first."""
    names = list(TUNING_GRID)
    results = []
    for values in itertools.product(*TUNING_GRID.values()):
        settings = EloSettings(**dict(zip(names, values, strict=True)))
        results.append({**settings.model_dump(), "brier": tuning_brier(games, settings)})
    return pd.DataFrame(results).sort_values("brier").reset_index(drop=True)


def main(argv: list[str] | None = None) -> int:
    """Build ``gold.team_strength``, or ``--tune`` the Elo settings (read-only)."""
    parser = argparse.ArgumentParser(description="Build or tune gold.team_strength (Elo)")
    parser.add_argument("--tune", action="store_true", help="sweep settings on seasons <= 2018")
    arguments = parser.parse_args(argv)
    if arguments.tune:
        with connect(read_only=True) as connection:
            games = load_game_spine(connection)
        print(tune_elo(games).round(5).to_string())
        return 0
    with connect() as connection:
        rows = build_team_strength(connection)
    print(f"{TABLE}: {rows:,} games")
    return 0


if __name__ == "__main__":
    sys.exit(main())
