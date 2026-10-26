"""Curated model feature sets and the guard that every input is known before tip-off.

``platinum.game_features`` carries every engineered column; the models use named subsets, each a
list of columns of that table. :func:`require_pre_game_features` refuses a set that uses a column
outside ``meta.feature_columns``, the allowlist the platinum build derives from provenance.

``elo_only``
    Elo's log-odds alone: a recalibrated Elo, the baseline any added signal must beat.
``compact``
    Elo's log-odds plus a few strong signals Elo does not see: season and recent net rating,
    rest and schedule density, the playoffs and neutral sites. Mirrors the Baseball Model's
    Elo-anchored compact model.
``four_factors``
    ``compact`` plus each side's four factors on offence and defence, pace and last season's
    net rating (as home − away differences).
``availability``
    ``compact`` plus tonight's player availability (``gold.team_availability``): the available
    rotation's strength, the missing rotation players' strength and their expected minutes, as
    home − away differences.
``missing_only``
    ``compact`` plus the missing rotation players' strength alone.
``full``
    Every engineered column (home, away and difference columns), for the booster.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from typing import Final, Literal

import duckdb
from pydantic import BaseModel, ConfigDict

FeatureSetName = Literal[
    "elo_only", "compact", "four_factors", "availability", "missing_only", "full"
]

COMPACT_COLUMNS: Final[tuple[str, ...]] = (
    "elo_logit",
    "net_rating_shrunk_diff",
    "net_rating_r10_diff",
    "rest_days_diff",
    "home_back_to_back",
    "away_back_to_back",
    "games_last_7_days_diff",
    "is_playoffs",
    "neutral_site",
)
FOUR_FACTOR_COLUMNS: Final[tuple[str, ...]] = (
    "efg_diff",
    "tov_pct_diff",
    "orb_pct_diff",
    "ft_rate_diff",
    "opp_efg_diff",
    "opp_tov_pct_diff",
    "drb_pct_diff",
    "opp_ft_rate_diff",
    "pace_diff",
    "prior_net_rating_diff",
)
AVAILABILITY_COLUMNS: Final[tuple[str, ...]] = (
    "available_strength_diff",
    "missing_strength_diff",
    "missing_minutes_diff",
)
IDENTIFIER_COLUMNS: Final[frozenset[str]] = frozenset(
    {
        "game_id",
        "game_date",
        "season",
        "season_type",
        "home_team_id",
        "away_team_id",
        "home_team",
        "away_team",
    }
)
"""Allowlisted (known before tip-off) but never model inputs."""


class FeatureLeakageError(ValueError):
    """Raised when a feature set uses a column that is not known to be pre-tip-off."""


class FeatureSet(BaseModel):
    """A named, ordered list of ``platinum.game_features`` columns."""

    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")

    name: FeatureSetName
    columns: tuple[str, ...]


def load_allowed_feature_columns(connection: duckdb.DuckDBPyConnection) -> frozenset[str]:
    """The pre-tip-off allowlist published by the platinum build in ``meta.feature_columns``."""
    rows = connection.execute("SELECT column_name FROM meta.feature_columns").fetchall()
    return frozenset(str(row[0]) for row in rows)


def require_pre_game_features(feature_set: FeatureSet, allowed_columns: Iterable[str]) -> None:
    """Fail unless every column of ``feature_set`` is on the allowlist and not an identifier.

    Raises:
        FeatureLeakageError: Listing the offending columns.
    """
    allowed = set(allowed_columns)
    unknown = [column for column in feature_set.columns if column not in allowed]
    if unknown:
        raise FeatureLeakageError(
            f"{feature_set.name} uses columns outside the pre-game allowlist: {unknown}"
        )
    identifiers = [column for column in feature_set.columns if column in IDENTIFIER_COLUMNS]
    if identifiers:
        raise FeatureLeakageError(f"{feature_set.name} uses identifiers as inputs: {identifiers}")


def build_feature_set(name: FeatureSetName, allowed_columns: Sequence[str]) -> FeatureSet:
    """The named set; ``full`` is every allowlisted column that is not an identifier.

    ``allowed_columns`` is the allowlist in table order, so ``full`` keeps that order.
    """
    if name == "elo_only":
        columns: tuple[str, ...] = ("elo_logit",)
    elif name == "compact":
        columns = COMPACT_COLUMNS
    elif name == "four_factors":
        columns = (*COMPACT_COLUMNS, *FOUR_FACTOR_COLUMNS)
    elif name == "availability":
        columns = (*COMPACT_COLUMNS, *AVAILABILITY_COLUMNS)
    elif name == "missing_only":
        columns = (*COMPACT_COLUMNS, "missing_strength_diff")
    else:
        columns = tuple(column for column in allowed_columns if column not in IDENTIFIER_COLUMNS)
    feature_set = FeatureSet(name=name, columns=columns)
    require_pre_game_features(feature_set, allowed_columns)
    return feature_set
