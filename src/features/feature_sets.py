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
from typing import Final, NamedTuple, TypeAlias

import duckdb
from pydantic import BaseModel, ConfigDict

FeatureSetName: TypeAlias = str
"""A base set (:data:`BASE_SETS`), optionally followed by ``+family`` for each family added, e.g.
``availability+schedule+travel``."""
BASE_SETS: Final[tuple[str, ...]] = (
    "elo_only", "compact", "four_factors", "availability", "missing_only", "full",
)  # fmt: skip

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


class ColumnDescription(NamedTuple):
    """What a model input means and the table it is built in."""

    description: str
    source: str


COLUMN_DESCRIPTIONS: Final[dict[str, ColumnDescription]] = {
    "elo_logit": ColumnDescription(
        "Elo's home-win log-odds before tip-off (K 20, home +80, none at a neutral site)",
        "gold.team_strength",
    ),
    "net_rating_shrunk_diff": ColumnDescription(
        "Home − away season net rating (points per 100 possessions), shrunk toward 0 with "
        "1,000 league-average possessions",
        "gold.team_form",
    ),
    "net_rating_r10_diff": ColumnDescription(
        "Home − away net rating over each team's last 10 games", "gold.team_form"
    ),
    "rest_days_diff": ColumnDescription(
        "Home − away days since the previous game (capped at 7)", "gold.team_form"
    ),
    "home_back_to_back": ColumnDescription(
        "1 if the home team played the day before", "gold.team_form"
    ),
    "away_back_to_back": ColumnDescription(
        "1 if the away team played the day before", "gold.team_form"
    ),
    "games_last_7_days_diff": ColumnDescription(
        "Home − away games played in the six days before", "gold.team_form"
    ),
    "is_playoffs": ColumnDescription("1 for a playoff game", "silver.games"),
    "neutral_site": ColumnDescription(
        "1 when neither team is at home (international, NBA Cup knockouts, the 2020 bubble)",
        "silver.games",
    ),
    "available_strength_diff": ColumnDescription(
        "Home − away strength of the rotation players who play tonight: Σ expected minutes / 48 "
        "× Game Score per 36 above replacement, rated from earlier games only",
        "gold.team_availability",
    ),
    "missing_strength_diff": ColumnDescription(
        "Home − away strength of the rotation players who miss tonight (same measure)",
        "gold.team_availability",
    ),
    "missing_minutes_diff": ColumnDescription(
        "Home − away expected minutes of the rotation players who miss tonight",
        "gold.team_availability",
    ),
    "lineup14_efg_pct_diff": ColumnDescription(
        "Home − away eFG% of tonight's projected lineup (each player's last 14 games, weighted by expected minutes)",
        "gold.team_lineup_metrics",
    ),
    "lineup14_ts_pct_diff": ColumnDescription(
        "Home − away TS% of the projected lineup, last 14 games",
        "gold.team_lineup_metrics",
    ),
    "lineup14_tov_pct_diff": ColumnDescription(
        "Home − away turnover % (TOV per 100 plays) of the projected lineup, last 14 games",
        "gold.team_lineup_metrics",
    ),
    "lineup14_ft_rate_diff": ColumnDescription(
        "Home − away free-throw rate (FTM / FGA) of the projected lineup, last 14 games",
        "gold.team_lineup_metrics",
    ),
    "lineup14_ast_to_diff": ColumnDescription(
        "Home − away assist-to-turnover ratio of the projected lineup, last 14 games",
        "gold.team_lineup_metrics",
    ),
    "lineup14_orb_pct_diff": ColumnDescription(
        "Home − away offensive rebound % of the projected lineup (minutes-weighted), last 14 games",
        "gold.team_lineup_metrics",
    ),
    "lineup14_drb_pct_diff": ColumnDescription(
        "Home − away defensive rebound % of the projected lineup (minutes-weighted), last 14 games",
        "gold.team_lineup_metrics",
    ),
    "lineup14_usg_pct_diff": ColumnDescription(
        "Home − away usage % of the projected lineup (minutes-weighted), last 14 games",
        "gold.team_lineup_metrics",
    ),
    "lineup14_per_diff": ColumnDescription(
        "Home − away PER of the projected lineup (minutes-weighted; league average 15), last 14 games",
        "gold.team_lineup_metrics",
    ),
    "lineup14_ws48_diff": ColumnDescription(
        "Home − away Win Shares per 48 minutes of the projected lineup, last 14 games",
        "gold.team_lineup_metrics",
    ),
    "lineup14_net_rating_diff": ColumnDescription(
        "Home − away on-court net rating of the projected lineup, last 14 games",
        "gold.team_lineup_metrics",
    ),
    "lineup14_pie_diff": ColumnDescription(
        "Home − away Player Impact Estimate of the projected lineup, last 14 games",
        "gold.team_lineup_metrics",
    ),
    "team14_opp_efg_pct_diff": ColumnDescription(
        "Home − away opponents' eFG% over each team's last 14 games",
        "gold.team_lineup_metrics",
    ),
    "team14_opp_tov_pct_diff": ColumnDescription(
        "Home − away opponents' turnover % over each team's last 14 games",
        "gold.team_lineup_metrics",
    ),
    "team14_drb_pct_diff": ColumnDescription(
        "Home − away defensive rebound % over each team's last 14 games",
        "gold.team_lineup_metrics",
    ),
    "team14_opp_ft_rate_diff": ColumnDescription(
        "Home − away opponents' free-throw rate over each team's last 14 games",
        "gold.team_lineup_metrics",
    ),
}
"""Plain-language meaning and source of each adopted-model input and of the lineup14 family
(the notebook's column tables)."""

FAMILY_COLUMNS: Final[dict[str, tuple[str, ...]]] = {
    # research report "100 potential datapoints 2026-10-26": registered before any was scored.
    # Team values enter as home − away differences; a value that only matters for one side, or is
    # the same for both (the venue), enters per side or as a game-level column.
    "schedule": (
        "three_in_four_diff", "four_in_six_diff", "games_last_14_days_diff", "road_trip_game_diff",
        "home_stand_game_diff", "season_game_number_diff", "after_long_break_diff",
        "b2b_with_travel_diff", "ot_minutes_last_3_diff", "season_end_stretch_diff",
    ),
    "travel": (
        "travel_miles_diff", "travel_miles_7d_diff", "tz_shift_diff", "body_clock_tip_hour_diff",
        "home_venue_altitude_ft", "altitude_change_ft_diff", "road_trip_cities_diff",
        "home_after_long_trip_diff", "home_team_home_edge", "league_home_rate_prior",
    ),
    "strength": (
        "elo_logit_hfa", "elo_change_10_diff", "marcel_net_rating_diff", "blended_net_rating_diff",
        "srs_diff", "srs_off_diff", "srs_def_diff", "sos_elo_diff",
    ),
    "form": (
        "net_rating_r5_diff", "net_rating_r20_diff", "streak_diff", "margin_sd_diff",
        "close_game_win_pct_diff", "pythag_luck_diff", "net_rating_trend_diff",
        "blowout_win_share_diff",
    ),
    "style": (
        "pie_diff", "ts_pct_diff", "opp_ts_pct_diff", "ast_pct_diff", "ast_to_diff",
        "pct_pts_paint_diff", "opp_pts_paint_diff", "pts_fb_diff", "opp_pts_fb_diff",
        "pts_2nd_chance_diff", "pts_off_tov_diff", "opp_pts_off_tov_diff", "pct_fga_3pt_diff",
        "opp_fg3a_rate_diff", "opp_fg3_pct_diff", "pct_uast_fgm_diff",
    ),
    "luck": (
        "fg3_pct_above_league_diff", "opp_fg3_pct_above_league_diff", "ft_pct_diff",
        "fg3_pct_trend_diff", "efg_luck_diff",
    ),
    "roster": (
        "star_missing_diff", "top2_missing_strength_diff", "star_rating_diff",
        "top3_available_strength_diff", "bench_strength_diff", "starters_strength_diff",
        "available_onoff_strength_diff", "available_usage_ortg_diff", "minutes_continuity_diff",
        "new_player_minutes_diff", "rookie_minutes_diff", "rotation_age_diff",
        "rotation_height_diff", "returning_strength_diff",
    ),
    "fatigue": (
        "starters_minutes_last_diff", "starters_minutes_3d_diff", "heavy_minute_players_diff",
        "star_b2b_minutes_diff", "rotation_ot_minutes_diff",
    ),
    "matchup": (
        "pace_product", "home_3pt_matchup", "away_3pt_matchup", "oreb_matchup", "tov_matchup",
        "paint_matchup", "h2h_margin_season", "h2h_margin_prior", "revenge_home", "revenge_away",
        "division_game", "conference_game", "both_b2b",
    ),
    "standings": (
        "games_back_playoffs_diff", "conference_rank_diff", "home_clinched", "away_clinched",
        "home_eliminated", "away_eliminated", "home_tank_mode", "away_tank_mode",
        "games_remaining_diff", "play_in_race_diff", "series_game", "series_lead",
        "elimination_game",
    ),
    "splits": ("venue_split_net_rating_diff", "home_road_gap_diff"),
    "environment": ("league_ortg_30d", "rotation_experience_diff", "last_margin_diff"),
    # gold.team_lineup_metrics, registered 2026-10-26 before it was scored: the projected
    # lineup's last-14-game efficiency (PER, TS%, eFG%, USG%, WS/48, net rating, AST/TO, PIE and
    # the offensive four factors) and the team's last-14 defensive four factors
    "lineup14": (
        "lineup14_efg_pct_diff", "lineup14_ts_pct_diff", "lineup14_tov_pct_diff",
        "lineup14_ft_rate_diff", "lineup14_ast_to_diff", "lineup14_orb_pct_diff",
        "lineup14_drb_pct_diff", "lineup14_usg_pct_diff", "lineup14_per_diff",
        "lineup14_ws48_diff", "lineup14_net_rating_diff", "lineup14_pie_diff",
        "team14_opp_efg_pct_diff", "team14_opp_tov_pct_diff", "team14_drb_pct_diff",
        "team14_opp_ft_rate_diff",
    ),
}  # fmt: skip
"""Feature families by name: the research report's 12, then later ones."""
RESEARCH_FAMILIES: Final[tuple[str, ...]] = (
    "schedule", "travel", "strength", "form", "style", "luck", "roster", "fatigue", "matchup",
    "standings", "splits", "environment",
)  # fmt: skip
"""The research report's 12 families (the LightGBM candidate registered with them uses these)."""
ALL_COLUMNS_SET: Final[FeatureSetName] = "availability+" + "+".join(FAMILY_COLUMNS)
"""Every column in the research plan: the adopted model's 12 inputs and all 13 families."""
INPUT_GROUPS: Final[dict[str, tuple[str, ...]]] = {
    "elo": ("elo_logit",),
    "team_form": ("net_rating_shrunk_diff", "net_rating_r10_diff"),
    "rest": ("rest_days_diff", "home_back_to_back", "away_back_to_back", "games_last_7_days_diff"),
    "game_type": ("is_playoffs", "neutral_site"),
    "availability": AVAILABILITY_COLUMNS,
    **FAMILY_COLUMNS,
}
"""The all-columns model's inputs in groups, for "which inputs help": the adopted model's inputs
split by kind, then the families in the research report's order."""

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


class UnknownFeatureSetError(ValueError):
    """Raised for a set name that is neither a base set nor a base set plus known families."""


def build_feature_set(name: FeatureSetName, allowed_columns: Sequence[str]) -> FeatureSet:
    """The named set; ``full`` is every allowlisted column that is not an identifier.

    ``base+family+…`` is the base set followed by each family's columns (duplicates kept once).
    ``allowed_columns`` is the allowlist in table order, so ``full`` keeps that order.

    Raises:
        UnknownFeatureSetError: For an unknown base set or family.
        FeatureLeakageError: If a column is not on the allowlist (a family not built yet).
    """
    base, *families = name.split("+")
    if base not in BASE_SETS or any(family not in FAMILY_COLUMNS for family in families):
        raise UnknownFeatureSetError(f"unknown feature set {name!r}")
    base_columns = _base_columns(base, allowed_columns)
    columns = tuple(
        dict.fromkeys([*base_columns, *(c for family in families for c in FAMILY_COLUMNS[family])])
    )
    feature_set = FeatureSet(name=name, columns=columns)
    require_pre_game_features(feature_set, allowed_columns)
    return feature_set


def _base_columns(name: str, allowed_columns: Sequence[str]) -> tuple[str, ...]:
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
    return columns
