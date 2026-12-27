"""Box-prior and luck-adjusted stint RAPM behind each team's rotation (200-ideas 27, 28).

Two variants of :mod:`src.features.team_rapm`, fitted the same way (on every game date, RAPM on the
reconciled stints of the :data:`~src.features.team_rapm.WINDOW_DAYS` days before it) and summed
over the same rotation. Each variant's settings for a season come only from the stints and box
scores of the window before the season's first game:

* **Box prior** (idea 28, the EPM/RPM recipe): instead of shrinking toward 0, the ridge shrinks
  each player toward a box-score prior. At each season's start, plain RAPM (as of that date) is
  regressed on per-36-minute box rates (:data:`BOX_STATS`, each player's rates over the window
  with :data:`PRIOR_MINUTES` minutes at the league's rates added;
  :func:`~src.research.stint_ratings.fit_box_prior`); during the season every player's prior is
  that regression applied to his rates at the season's start. A player with no minutes in the
  window, and one who first appears after the season starts, gets the prior of a league-average
  player (``rapm``'s ``default_prior``).
* **Luck-adjusted** (idea 27): free throws count at the league's rate (the window's FT%) instead
  of the makes, on both sides; the opponent's threes do too, for the defence only
  (:func:`~src.research.stint_ratings.luck_adjusted_points`). Two fits per date: the offensive
  ratings come from the fit with free-throw luck removed (a team's own three-point shooting is
  skill), the defensive ratings from the fit with three-point luck removed as well.

``gold.team_rapm_variants`` columns (one row per team-game, played and upcoming; empty where the
team has no rotation or no rating yet): ``rapm_box_available``, ``rapm_box_missing``,
``rapm_luck_available``, ``rapm_luck_missing`` (Σ expected minutes / 48 × rating, offence plus
defence, as in ``gold.team_rapm``).

CLI
---
    python -m src.features.team_rapm_variants    # build gold.team_rapm_variants (13 minutes, or
                                                 # seconds once the fits are cached)
"""

from __future__ import annotations

import argparse
import sys
from typing import Final

import duckdb
import pandas as pd

from src.core.config import get_logger
from src.core.sql_helpers import table_exists
from src.features import team_rapm
from src.features.player_availability import rotation_rows_sql
from src.research.stint_ratings import (
    box_prior,
    fit_box_prior,
    luck_adjusted_points,
    rapm,
)
from src.warehouse.warehouse import connect, game_spine_sql
from src.warehouse.warehouse_meta import (
    TableBuild,
    atomic_build,
    enforce_quality_rules,
    materialize_frame,
    source_fingerprint,
)

logger = get_logger(__name__)

TABLE: Final[str] = "gold.team_rapm_variants"
SOURCES: Final[tuple[str, ...]] = (
    "src/features/team_rapm_variants.py",
    *team_rapm.SOURCES,
)
BUILDER_COMMAND: Final[str] = "python -m src.features.team_rapm_variants"
VARIANTS: Final[tuple[str, ...]] = ("box", "luck")
COLUMNS: Final[tuple[str, ...]] = tuple(
    f"rapm_{variant}_{part}" for variant in VARIANTS for part in ("available", "missing")
)
BOX_STATS: Final[tuple[str, ...]] = (
    "pts", "fga", "fg3a", "fta", "oreb", "dreb", "ast", "stl", "blk", "tov", "pf",
)  # fmt: skip
"""Box-score counts whose per-36-minute rates predict a player's RAPM (registered 2026-12-04)."""
BOX_RATES: Final[tuple[str, ...]] = tuple(f"{stat}_36" for stat in BOX_STATS)
PRIOR_MINUTES: Final[float] = 500.0
"""League-average minutes added to each player's window before his rates are taken."""
BOX_SQL: Final[str] = f"""
    SELECT player_id, game_date, min, {", ".join(BOX_STATS)}
    FROM bronze.nba_player_game_log
    WHERE min > 0
    ORDER BY game_date, game_id, player_id
"""


def season_starts(team_games: pd.DataFrame) -> pd.Series[pd.Timestamp]:
    """Each season's first game date (played or upcoming)."""
    dates = pd.to_datetime(team_games["game_date"])
    starts: pd.Series[pd.Timestamp] = dates.groupby(team_games["season"]).min()
    return starts


def _window(frame: pd.DataFrame, start: pd.Timestamp, days: int) -> pd.DataFrame:
    dates = pd.to_datetime(frame["game_date"])
    return frame[(dates >= start - pd.Timedelta(days=days)) & (dates < start)]


def box_rates(box: pd.DataFrame, start: pd.Timestamp, days: int) -> pd.DataFrame:
    """Each player's per-36 rates over the ``days`` before ``start``, shrunk to the league's.

    :data:`PRIOR_MINUTES` minutes at the window's league rates are added to every player.
    """
    part = _window(box, start, days)
    sums = part.groupby("player_id")[["min", *BOX_STATS]].sum()
    league = sums[list(BOX_STATS)].sum() / sums["min"].sum()
    minutes = sums["min"] + PRIOR_MINUTES
    rates: pd.DataFrame = (sums[list(BOX_STATS)] + PRIOR_MINUTES * league).div(minutes, axis=0)
    return (36.0 * rates).rename(columns=lambda stat: f"{stat}_36").reset_index()


def league_rates(stints: pd.DataFrame, start: pd.Timestamp, days: int) -> tuple[float, float]:
    """The window's league 3P% and FT% (both sides' stints before ``start``)."""
    part = _window(stints, start, days)
    made = sum(part[f"{side}_fg3m"].sum() for side in ("home", "away"))
    tried = sum(part[f"{side}_fg3a"].sum() for side in ("home", "away"))
    free_made = sum(part[f"{side}_ftm"].sum() for side in ("home", "away"))
    free_tried = sum(part[f"{side}_fta"].sum() for side in ("home", "away"))
    return float(made / tried), float(free_made / free_tried)


def season_prior(
    stints: pd.DataFrame, box: pd.DataFrame, start: pd.Timestamp, days: int
) -> tuple[pd.DataFrame, tuple[float, float]]:
    """Idea 28: every player's box-score prior for the season starting at ``start``.

    Fitted on plain RAPM as of ``start`` and the window's box rates. Returns the players' priors
    and the prior of league-average rates (for players absent from the window).
    """
    ratings = rapm(_window(stints, start, days), start)
    rates = box_rates(box, start, days)
    models = fit_box_prior(rates, ratings, BOX_RATES)
    priors = box_prior(models, rates, BOX_RATES)
    league = box_prior(models, pd.DataFrame([{"player_id": -1, **_league(box, start, days)}]),
                       BOX_RATES)  # fmt: skip
    ids = pd.Index(sorted(set(ratings["player_id"]) | set(priors["player_id"])), name="player_id")
    filled = priors.set_index("player_id").reindex(ids)
    filled = filled.fillna({"o_prior": float(league["o_prior"].iloc[0]),
                            "d_prior": float(league["d_prior"].iloc[0])})  # fmt: skip
    default = (float(league["o_prior"].iloc[0]), float(league["d_prior"].iloc[0]))
    return filled.reset_index(), default


def _league(box: pd.DataFrame, start: pd.Timestamp, days: int) -> dict[str, float]:
    sums = _window(box, start, days)[["min", *BOX_STATS]].sum()
    return {f"{stat}_36": float(sums[stat] / sums["min"] * 36.0) for stat in BOX_STATS}


def combine_luck_fits(offence: pd.DataFrame, defence: pd.DataFrame) -> pd.DataFrame:
    """Idea 27: offensive ratings from the ``offence`` fit, defensive ratings from ``defence``.

    Both come from :func:`~src.features.team_rapm.ratings_by_date` over the same dates and
    stints, so they hold the same (``game_date``, ``player_id``) rows and possessions.
    """
    keys = ["game_date", "player_id"]
    columns = ["player_id", "o_rapm", "d_rapm", "rapm", "possessions", "game_date"]
    joined = offence[[*keys, "o_rapm", "possessions"]].merge(
        defence[[*keys, "d_rapm"]], on=keys, validate="one_to_one"
    )
    return joined.assign(rapm=joined["o_rapm"] + joined["d_rapm"])[columns]


def variant_ratings(
    stints: pd.DataFrame,
    box: pd.DataFrame,
    dates: list[pd.Timestamp],
    starts: pd.Series[pd.Timestamp],
    variant: str,
    days: int = team_rapm.WINDOW_DAYS,
    n_jobs: int | None = None,
) -> pd.DataFrame:
    """One fit per date for ``variant`` (``box`` or ``luck``), settings fixed per season.

    ``dates`` are matched to the season that starts on or before them; a season without stints
    in the window before it is skipped.
    """
    stints = stints.sort_values("game_date", kind="stable")
    fits = []
    ordered = starts.sort_values()
    for position, (season, start) in enumerate(ordered.items()):
        end = ordered.iloc[position + 1] if position + 1 < len(ordered) else pd.Timestamp.max
        chosen = [d for d in dates if start <= d < end]
        if not chosen or _window(stints, start, days).empty:
            continue
        logger.info("%s RAPM for season %s: %s dates", variant, season, len(chosen))
        if variant == "box":
            prior, default = season_prior(stints, box, start, days)
            fits.append(team_rapm.ratings_by_date(stints, chosen, days, n_jobs, prior=prior,
                                                  default_prior=default))  # fmt: skip
        else:
            three, free = league_rates(stints, start, days)
            lucky = luck_adjusted_points(stints, three, free)
            offence = team_rapm.ratings_by_date(lucky, chosen, days, n_jobs, points="ftlucky_pts")
            defence = team_rapm.ratings_by_date(lucky, chosen, days, n_jobs, points="lucky_pts")
            fits.append(combine_luck_fits(offence, defence))
    return pd.concat(fits, ignore_index=True) if fits else pd.DataFrame()


def season_settings(
    stints: pd.DataFrame,
    box: pd.DataFrame,
    dates: list[pd.Timestamp],
    starts: pd.Series[pd.Timestamp],
    days: int = team_rapm.WINDOW_DAYS,
) -> dict[pd.Timestamp, str]:
    """What fixes each date's season settings: the code and the rows before the season's start.

    A date of a season with no stints before it is left out, as in :func:`variant_ratings`.
    """
    code = source_fingerprint(SOURCES[:1])
    settings = {}
    ordered = starts.sort_values()
    for position, start in enumerate(ordered):
        end = ordered.iloc[position + 1] if position + 1 < len(ordered) else pd.Timestamp.max
        before = _window(stints, start, days)
        if before.empty:
            continue
        rows = (before, _window(box, start, days))
        text = "|".join([code, str(start), *(str(team_rapm.rows_checksum(r)) for r in rows)])
        settings.update({date: text for date in dates if start <= date < end})
    return settings


def cached_variant_ratings(
    connection: duckdb.DuckDBPyConnection,
    stints: pd.DataFrame,
    box: pd.DataFrame,
    dates: list[pd.Timestamp],
    starts: pd.Series[pd.Timestamp],
    variant: str,
) -> pd.DataFrame:
    """:func:`variant_ratings`, with unchanged dates read from the variant's fit cache."""
    settings = season_settings(stints, box, dates, starts)

    def fit(rows: pd.DataFrame, asked: list[pd.Timestamp]) -> pd.DataFrame:
        return variant_ratings(rows, box, asked, starts, variant)

    return team_rapm.cached_ratings(connection, stints, list(settings), fit, variant, settings)


def team_variants_frame(
    team_games: pd.DataFrame, rotation: pd.DataFrame, ratings: dict[str, pd.DataFrame]
) -> pd.DataFrame:
    """One row per team-game with each variant's available and missing sums (:data:`COLUMNS`)."""
    out = team_games[["game_id", "team_id", "game_date", "season"]]
    for variant, rated in ratings.items():
        frame = team_rapm.team_rapm_frame(team_games, rotation, rated)
        renamed = frame[["game_id", "team_id", "rapm_available", "rapm_missing"]].rename(
            columns={"rapm_available": f"rapm_{variant}_available",
                     "rapm_missing": f"rapm_{variant}_missing"}
        )  # fmt: skip
        out = out.merge(renamed, on=["game_id", "team_id"], how="left", validate="one_to_one")
    return out.sort_values(["team_id", "game_date", "game_id"]).reset_index(drop=True)


@atomic_build
def build_team_rapm_variants(connection: duckdb.DuckDBPyConnection) -> int:
    """Create ``gold.team_rapm_variants``, record it and run its quality gates."""
    has_upcoming = table_exists(connection, "silver", "upcoming_games")
    spine = game_spine_sql()
    if not has_upcoming:
        spine = spine.split("UNION ALL")[0]
    with_injuries = has_upcoming and table_exists(connection, "silver", "injury_absences")
    team_games = connection.execute(team_rapm.team_games_sql(spine)).df()
    rotation = connection.execute(rotation_rows_sql(spine, with_injuries)).df()
    stints = connection.execute(team_rapm.STINTS_SQL).df()
    box = connection.execute(BOX_SQL).df()
    dates = sorted(pd.Timestamp(d) for d in pd.to_datetime(team_games["game_date"]).unique())
    starts = season_starts(team_games)
    ratings = {
        v: cached_variant_ratings(connection, stints, box, dates, starts, v) for v in VARIANTS
    }
    frame = team_variants_frame(team_games.drop(columns="played"), rotation, ratings)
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
    enforce_quality_rules(connection, TABLE, team_rapm.quality_rules(frame, team_games, COLUMNS))
    return rows


def main(argv: list[str] | None = None) -> int:
    """Build ``gold.team_rapm_variants``."""
    argparse.ArgumentParser(description="Build gold.team_rapm_variants").parse_args(argv)
    with connect() as connection:
        rows = build_team_rapm_variants(connection)
    print(f"{TABLE}: {rows:,} team-games")
    return 0


if __name__ == "__main__":
    sys.exit(main())
