"""Input sets for the player prop models: ``platinum.player_game_features`` columns by group.

The prop models predict a player's points, rebounds, assists or points + rebounds + assists (PRA)
in one game. Each market has a **core** set (the inputs a basketball analyst would start from)
and every market shares ``prop_all`` (every allowlisted column). The allowlist is
``meta.player_feature_columns`` (provenance, as for the moneyline); :func:`build_player_feature_set`
refuses a set with a column outside it or an identifier.

Group meanings
--------------
``minutes``
    The biggest driver of every counting stat: expected minutes and their stability.
``scoring``, ``rebounding``, ``playmaking``, ``pra``
    The player's own rates: per game over 5, 10 and 20 appearances, per 36 minutes (this season
    and career, shrunk) and the spread over 20.
``role``
    Usage, rating, projected starter and rank on the team.
``teammates_out``
    Minutes, usage and production vacated by rotation teammates who are not available.
``opponent``
    The opposing team and defence: pace, rating, rebounds, assists and shots allowed per 100.
``game_script``
    Elo win probability (a lopsided game cuts starters' minutes), pace and the team's strength.
``schedule``
    The player's and both teams' rest.
``game_type``
    Home, playoffs, neutral site, series and elimination games, standings pressure.
``team_context``
    The player's team's own availability.
``bio``
    Age, height, experience and appearances so far.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Final

from src.features.feature_sets import (
    ColumnDescription,
    FeatureLeakageError,
    FeatureSet,
    UnknownFeatureSetError,
    require_pre_game_features,
)
from src.features.player_bayes import BAYES_COLUMNS, EWM_COLUMNS, H2H_COLUMNS
from src.features.player_tracking import (
    PLAYMAKING_COLUMNS,
    REBOUNDING_COLUMNS,
    TRACKING_COLUMNS,
)

PLAYER_IDENTIFIER_COLUMNS: Final[frozenset[str]] = frozenset(
    {
        "game_id",
        "game_date",
        "season",
        "season_type",
        "player_id",
        "player_name",
        "team_id",
        "opponent_team_id",
    }
)
"""Allowlisted (known before tip-off) but never model inputs."""

PLAYER_INPUT_GROUPS: Final[dict[str, tuple[str, ...]]] = {
    "minutes": (
        "exp_min", "min_mean_3", "min_mean_5", "min_mean_20", "min_sd10", "min_trend",
        "min_season_mean", "prev_min",
    ),
    "scoring": (
        "pts_g5", "pts_g10", "pts_g20", "pts_per36_season", "pts_per36_career", "pts_per36_10",
        "pts_sd20", "ts_pct20", "fga_per36_20", "ft_rate20", "fg3a_rate20",
    ),
    "rebounding": (
        "reb_g5", "reb_g10", "reb_g20", "reb_per36_season", "reb_per36_career", "reb_per36_10",
        "reb_sd20", "orb_pct20", "drb_pct20",
    ),
    "playmaking": (
        "ast_g5", "ast_g10", "ast_g20", "ast_per36_season", "ast_per36_career", "ast_per36_10",
        "ast_sd20", "ast_pct20", "tov_per36_20",
    ),
    "pra": (
        "pra_g5", "pra_g10", "pra_g20", "pra_per36_season", "pra_per36_career", "pra_per36_10",
        "pra_sd20",
    ),
    "role": (
        "usg20", "rating", "proj_starter", "usage_rank_on_team", "min_rank_on_team",
    ),
    "teammates_out": (
        "vacated_minutes", "vacated_usage", "vacated_pts", "vacated_reb", "vacated_ast",
        "missing_teammates", "star_teammate_missing",
    ),
    "opponent": (
        "opp_pace", "opp_def_rating", "opp_net_rating", "opp_drb_pct", "opp_orb_pct",
        "opp_efg_allowed", "opp_missing_strength", "opp_missing_minutes", "opp_star_missing",
        "allowed_reb_per100", "allowed_oreb_per100", "allowed_ast_per100", "allowed_fg3a_per100",
        "allowed_fta_per100", "allowed_ast_rate", "allowed_rebound_chances_per100",
        "allowed_reb_per100_r15", "allowed_oreb_per100_r15", "allowed_ast_per100_r15",
        "allowed_fg3a_per100_r15", "allowed_fta_per100_r15", "allowed_ast_rate_r15",
        "allowed_rebound_chances_per100_r15",
    ),
    "game_script": (
        "team_elo_prob", "elo_diff_team", "abs_elo_diff", "pace_product", "league_ortg_30d",
        "team_pace", "team_off_rating", "team_net_rating",
    ),
    "schedule": (
        "player_rest_days", "player_b2b", "games_missed_before", "first_game_back",
        "team_tenure_games", "new_team", "team_rest_days", "team_b2b", "team_games_last_7",
        "opp_rest_days", "opp_b2b", "both_b2b",
    ),
    "game_type": (
        "is_home", "neutral_site", "is_playoffs", "series_game", "elimination_game",
        "team_tank_mode", "team_clinched",
    ),
    "team_context": ("team_missing_strength", "team_missing_minutes", "team_star_missing"),
    "bio": ("age", "height_inches", "experience_years", "n_prior"),
}  # fmt: skip
"""Every input of ``prop_all`` in groups, for "which inputs help"."""

PROP_CORE_COLUMNS: Final[dict[str, tuple[str, ...]]] = {
    "pts": (
        "exp_min", "min_mean_5", "min_sd10", "pts_per36_season", "pts_per36_10", "pts_g10",
        "pts_sd20", "usg20", "ts_pct20", "fga_per36_20", "proj_starter", "vacated_usage",
        "vacated_pts", "star_teammate_missing", "abs_elo_diff", "team_elo_prob", "opp_def_rating",
        "opp_pace", "team_pace", "is_home", "is_playoffs", "player_b2b",
    ),
    "reb": (
        "exp_min", "min_mean_5", "min_sd10", "reb_per36_season", "reb_per36_10", "reb_g10",
        "reb_sd20", "orb_pct20", "drb_pct20", "proj_starter", "vacated_reb", "vacated_minutes",
        "allowed_reb_per100", "allowed_rebound_chances_per100", "abs_elo_diff", "team_elo_prob",
        "opp_pace", "team_pace", "height_inches", "is_home", "is_playoffs", "player_b2b",
    ),
    "ast": (
        "exp_min", "min_mean_5", "min_sd10", "ast_per36_season", "ast_per36_10", "ast_g10",
        "ast_sd20", "ast_pct20", "usg20", "proj_starter", "vacated_ast", "vacated_usage",
        "allowed_ast_per100", "allowed_ast_rate", "abs_elo_diff", "team_elo_prob", "opp_pace",
        "team_pace", "is_home", "is_playoffs", "player_b2b",
    ),
    "pra": (
        "exp_min", "min_mean_5", "min_sd10", "pra_per36_season", "pra_per36_10", "pra_g10",
        "pra_sd20", "usg20", "proj_starter", "vacated_minutes", "vacated_usage", "vacated_pts",
        "allowed_reb_per100", "allowed_ast_per100", "opp_def_rating", "abs_elo_diff",
        "team_elo_prob", "opp_pace", "team_pace", "is_home", "is_playoffs", "player_b2b",
    ),
}  # fmt: skip
"""The starting inputs per stat (``pts``, ``reb``, ``ast``, ``pra``)."""


STAT_LABELS: Final[tuple[tuple[str, str], ...]] = (
    ("pts", "Points"),
    ("reb", "Rebounds"),
    ("ast", "Assists"),
    ("pra", "PRA"),
)
PLAYER_COLUMN_DESCRIPTIONS: Final[dict[str, ColumnDescription]] = {
    "exp_min": ColumnDescription(
        "Expected minutes: mean of the last 10 appearances", "gold.player_game_features"
    ),
    "min_mean_3": ColumnDescription(
        "Mean minutes, last 3 appearances", "gold.player_game_features"
    ),
    "min_mean_5": ColumnDescription(
        "Mean minutes, last 5 appearances", "gold.player_game_features"
    ),
    "min_mean_20": ColumnDescription(
        "Mean minutes, last 20 appearances", "gold.player_game_features"
    ),
    "min_sd10": ColumnDescription(
        "Standard deviation of minutes, last 10 appearances", "gold.player_game_features"
    ),
    "min_trend": ColumnDescription(
        "Mean minutes last 5 minus last 20 (a rising or falling role)", "gold.player_game_features"
    ),
    "min_season_mean": ColumnDescription(
        "Mean minutes this season so far", "gold.player_game_features"
    ),
    "prev_min": ColumnDescription(
        "Minutes in his previous appearance", "gold.player_game_features"
    ),
    "ts_pct20": ColumnDescription(
        "True shooting % over the last 20 appearances", "gold.player_game_features"
    ),
    "fga_per36_20": ColumnDescription(
        "Field-goal attempts per 36 minutes, last 20 appearances", "gold.player_game_features"
    ),
    "ft_rate20": ColumnDescription(
        "Free-throw attempts per field-goal attempt, last 20", "gold.player_game_features"
    ),
    "fg3a_rate20": ColumnDescription(
        "Share of field-goal attempts from three, last 20", "gold.player_game_features"
    ),
    "orb_pct20": ColumnDescription(
        "Offensive rebound %, last 20 appearances", "gold.player_game_features"
    ),
    "drb_pct20": ColumnDescription(
        "Defensive rebound %, last 20 appearances", "gold.player_game_features"
    ),
    "ast_pct20": ColumnDescription(
        "Assist % (teammates' baskets he assisted), last 20", "gold.player_game_features"
    ),
    "tov_per36_20": ColumnDescription(
        "Turnovers per 36 minutes, last 20 appearances", "gold.player_game_features"
    ),
    "usg20": ColumnDescription("Usage %, last 20 appearances", "gold.player_game_features"),
    "rating": ColumnDescription(
        "Game Score per 36 minutes over 82 appearances, shrunk to replacement",
        "gold.player_game_features",
    ),
    "proj_starter": ColumnDescription(
        "1 if among the five rotation players with most expected minutes (NULL if no pool)",
        "gold.player_game_features",
    ),
    "usage_rank_on_team": ColumnDescription(
        "Rank in usage among the team's available rotation players", "gold.player_game_features"
    ),
    "min_rank_on_team": ColumnDescription(
        "Rank in expected minutes among the team's available rotation players",
        "gold.player_game_features",
    ),
    "vacated_minutes": ColumnDescription(
        "Expected minutes of rotation teammates who are out", "gold.player_game_features"
    ),
    "vacated_usage": ColumnDescription(
        "Usage (share of possessions) of rotation teammates who are out",
        "gold.player_game_features",
    ),
    "vacated_pts": ColumnDescription(
        "Points per game of rotation teammates who are out", "gold.player_game_features"
    ),
    "vacated_reb": ColumnDescription(
        "Rebounds per game of rotation teammates who are out", "gold.player_game_features"
    ),
    "vacated_ast": ColumnDescription(
        "Assists per game of rotation teammates who are out", "gold.player_game_features"
    ),
    "missing_teammates": ColumnDescription(
        "Rotation teammates who are out", "gold.player_game_features"
    ),
    "star_teammate_missing": ColumnDescription(
        "1 if the team's best rotation player is out", "gold.player_game_features"
    ),
    "player_rest_days": ColumnDescription(
        "Days since his previous appearance (capped at 14)", "gold.player_game_features"
    ),
    "player_b2b": ColumnDescription("1 if he played yesterday", "gold.player_game_features"),
    "games_missed_before": ColumnDescription(
        "Team games missed since his last appearance for this team this season",
        "gold.player_game_features",
    ),
    "first_game_back": ColumnDescription(
        "1 if he missed at least 3 team games before this one", "gold.player_game_features"
    ),
    "team_tenure_games": ColumnDescription(
        "Career appearances for this team before this game", "gold.player_game_features"
    ),
    "new_team": ColumnDescription(
        "1 for a veteran (10+ appearances) with under 10 for this team", "gold.player_game_features"
    ),
    "age": ColumnDescription("Age (bio table, advanced to this season)", "bronze.nba_player_bio"),
    "height_inches": ColumnDescription("Height in inches", "bronze.nba_player_bio"),
    "experience_years": ColumnDescription(
        "Seasons since the draft year (undrafted: since the first season played)",
        "bronze.nba_player_bio",
    ),
    "n_prior": ColumnDescription(
        "Appearances before this game (any team)", "gold.player_game_features"
    ),
    "is_home": ColumnDescription("1 if his team is the home team", "silver.games"),
    "neutral_site": ColumnDescription("1 if the game is at a neutral site", "silver.games"),
    "is_playoffs": ColumnDescription("1 for a playoff game", "silver.games"),
    "team_elo_prob": ColumnDescription(
        "His team's Elo win probability before tip-off", "gold.team_strength"
    ),
    "elo_diff_team": ColumnDescription("His team's Elo minus the opponent's", "gold.team_strength"),
    "abs_elo_diff": ColumnDescription(
        "Absolute Elo gap: the blowout and game-script proxy", "gold.team_strength"
    ),
    "pace_product": ColumnDescription("Product of the two teams' paces", "gold.game_context"),
    "league_ortg_30d": ColumnDescription(
        "League points per 100 possessions over the last 30 days", "gold.game_context"
    ),
    "series_game": ColumnDescription("Game number in a playoff series", "gold.game_context"),
    "elimination_game": ColumnDescription("1 if a team can be eliminated", "gold.game_context"),
    "both_b2b": ColumnDescription("1 if both teams played yesterday", "gold.game_context"),
    "team_pace": ColumnDescription(
        "His team's possessions per game, season to date", "gold.team_form"
    ),
    "team_off_rating": ColumnDescription(
        "His team's points per 100 possessions, season to date", "gold.team_form"
    ),
    "team_net_rating": ColumnDescription("His team's shrunk net rating", "gold.team_form"),
    "team_rest_days": ColumnDescription("His team's days of rest", "gold.team_form"),
    "team_b2b": ColumnDescription("1 if his team played yesterday", "gold.team_form"),
    "team_games_last_7": ColumnDescription(
        "His team's games in the previous 6 days", "gold.team_form"
    ),
    "team_missing_strength": ColumnDescription(
        "Strength of his team's missing rotation players", "gold.team_availability"
    ),
    "team_missing_minutes": ColumnDescription(
        "Expected minutes of his team's missing rotation players", "gold.team_availability"
    ),
    "team_star_missing": ColumnDescription(
        "His team's star-missing score", "gold.team_roster_detail"
    ),
    "team_tank_mode": ColumnDescription(
        "Standings pressure: his team is tanking", "gold.team_standings"
    ),
    "team_clinched": ColumnDescription(
        "Standings pressure: his team has clinched", "gold.team_standings"
    ),
    "opp_pace": ColumnDescription("The opponent's possessions per game", "gold.team_form"),
    "opp_def_rating": ColumnDescription(
        "The opponent's points allowed per 100 possessions", "gold.team_form"
    ),
    "opp_net_rating": ColumnDescription("The opponent's shrunk net rating", "gold.team_form"),
    "opp_drb_pct": ColumnDescription("The opponent's defensive rebound %", "gold.team_form"),
    "opp_orb_pct": ColumnDescription("The opponent's offensive rebound %", "gold.team_form"),
    "opp_efg_allowed": ColumnDescription(
        "Effective FG% the opponent's defence allows", "gold.team_form"
    ),
    "opp_rest_days": ColumnDescription("The opponent's days of rest", "gold.team_form"),
    "opp_b2b": ColumnDescription("1 if the opponent played yesterday", "gold.team_form"),
    "opp_missing_strength": ColumnDescription(
        "Strength of the opponent's missing rotation players", "gold.team_availability"
    ),
    "opp_missing_minutes": ColumnDescription(
        "Expected minutes of the opponent's missing rotation players", "gold.team_availability"
    ),
    "opp_star_missing": ColumnDescription(
        "The opponent's star-missing score", "gold.team_roster_detail"
    ),
}
PLAYER_COLUMN_DESCRIPTIONS.update(
    {
        f"opp_pos_{stat}": ColumnDescription(
            f"{label} above his own 20-game form that this defence allowed to his position "
            "bucket (guard, wing, big by height) this season, earlier games, shrunk",
            "gold.team_allowed_by_position",
        )
        for stat, label in STAT_LABELS
    }
)
PLAYER_COLUMN_DESCRIPTIONS.update(
    {
        **{
            f"{stat}_g{window}": ColumnDescription(
                f"{label} per game over his last {window} appearances", "gold.player_game_features"
            )
            for stat, label in STAT_LABELS
            for window in (5, 10, 20)
        },
        **{
            f"{stat}_per36_{kind}": ColumnDescription(
                f"{label} per 36 minutes, {text}", "gold.player_game_features"
            )
            for stat, label in STAT_LABELS
            for kind, text in (
                ("season", "this season shrunk to his career rate"),
                ("career", "career shrunk to the league rate"),
                ("10", "last 10 appearances"),
            )
        },
        **{
            f"{stat}_sd20": ColumnDescription(
                f"Standard deviation of {label.lower()} over his last 20 appearances",
                "gold.player_game_features",
            )
            for stat, label in STAT_LABELS
        },
        **{
            column: ColumnDescription(
                "Opponents' "
                + column.removeprefix("allowed_").replace("_", " ")
                + " against the opposing defence (per 100 possessions; _r15 = last 15 games)",
                "gold.team_allowed",
            )
            for column in PLAYER_INPUT_GROUPS["opponent"]
            if column.startswith("allowed_")
        },
    }
)
PLAYER_ALL_COLUMNS: Final[tuple[str, ...]] = tuple(
    column for columns in PLAYER_INPUT_GROUPS.values() for column in columns
)
"""Every input of ``prop_all``, in group order."""
POSITION_COLUMNS: Final[tuple[str, ...]] = (
    "opp_pos_pts",
    "opp_pos_reb",
    "opp_pos_ast",
    "opp_pos_pra",
)
"""The opponent-vs-position columns (``gold.team_allowed_by_position``), added 2026-11-02 after
``prop_all`` was scored, so they form their own set ``prop_all_pos`` rather than changing it."""

PLAYER_STATS: Final[tuple[str, ...]] = ("pts", "reb", "ast", "pra")

ENGINEERED_COLUMNS: Final[tuple[str, ...]] = (
    "eng_pts_proj", "eng_reb_proj", "eng_ast_proj", "eng_pra_proj", "eng_pace_avg",
    "eng_blowout_min", "eng_pts_share", "eng_reb_share", "eng_ast_share", "eng_min_share",
    "eng_team_proj_pts", "eng_team_proj_reb", "eng_team_proj_ast", "eng_opp_proj_pts",
    "eng_opp_proj_reb", "eng_opp_proj_ast",
)  # fmt: skip
"""Columns made from other columns of the same game (registered 2026-11-02): his expected minutes
times his Bayesian rate (``eng_*_proj``), his share of his team's projected total (``eng_*_share``),
the team's and the opponent's projected totals, the two teams' mean pace and the minutes at risk
in a blowout. Only rotation players (expected minutes of 15 or more among those who appeared, or
the projected pool) are summed, so a garbage-time appearance never enters a total or a share. Built
when ``gold.player_bayes_rates`` is (:func:`src.warehouse.player_platinum.engineered_sql`)."""
KALMAN_PLAYER_COLUMNS: Final[tuple[str, ...]] = (
    "team_kalman_margin",
    "abs_kalman_margin",
    "kalman_margin_sd",
)
"""The Kalman filter's predicted margin for the player's team, its size and its uncertainty
(``gold.game_kalman``): the game script, in the filter's terms rather than Elo's."""
EXTRA_GROUPS: Final[dict[str, tuple[str, ...]]] = {
    "bayes": BAYES_COLUMNS,
    "ewm": EWM_COLUMNS,
    "h2h": H2H_COLUMNS,
    "kalman": KALMAN_PLAYER_COLUMNS,
    "engineered": ENGINEERED_COLUMNS,
    # gold.player_extra_features (the 200-ideas report, 2026-11-16), registered before scored
    "position_out": ("vac_min_same_bucket",),
    "with_without": ("ww_min", "ww_pts", "ww_reb", "ww_ast", "ww_games"),
    "role_shift": ("role_shift", "role_run"),
    "return_ramp": ("games_since_return", "last_absence_games"),
    # the context batch (ideas 141, 148, 125, 133; 2026-11-17), registered before scored
    "competition": (
        "mates_pts_proj", "mates_reb_proj", "mates_ast_proj",
        "pts_share_proj", "reb_share_proj", "ast_share_proj",
    ),
    "per_possession": (
        "poss_per_min20", "pts_per100_20", "reb_per100_20", "ast_per100_20",
        "pts_poss_proj", "reb_poss_proj", "ast_poss_proj",
    ),
    "game_script": ("blowout_p", "min_close", "min_blowout", "blowout_gap", "script_min_adj"),
    "shooting": (
        "fg2_pct_stab", "fg3_pct_stab", "ft_pct_stab", "pts_comp_per36", "pts_comp_proj",
    ),
    # gold.player_tracking_features (ideas 139, 138; 2026-12-07), registered before scored
    "trk_rebounding": REBOUNDING_COLUMNS,
    "trk_playmaking": PLAYMAKING_COLUMNS,
    "tracking": TRACKING_COLUMNS,
}  # fmt: skip
"""Input groups added after ``prop_all`` was scored (2026-11-02): a set name followed by
``+group`` adds a group, e.g. ``prop_all+bayes+kalman``. They are not part of ``prop_all``."""


PRUNED_GROUPS: Final[dict[str, tuple[str, ...]]] = {
    "pts": ("rebounding", "pra", "game_script", "game_type"),
    "reb": ("scoring", "playmaking", "pra", "game_script", "game_type", "bio"),
    "ast": ("scoring", "rebounding", "pra", "game_script", "bio"),
    "pra": ("rebounding", "game_script", "game_type", "bio"),
}
"""The groups ``prop_pruned_<stat>`` leaves out of ``prop_all``: those whose removal lowered the
market's 2012-2018 CRPS in the input-group ablation (``prop_input_groups``, Poisson GLM, run
2026-11-16; 200-ideas report, idea 199). Fixed from the choice seasons only, before any pruned
candidate was scored."""


def pruned_columns(stat: str) -> tuple[str, ...]:
    """``prop_all`` without :data:`PRUNED_GROUPS` for ``stat``.

    Raises:
        UnknownFeatureSetError: For a stat that is not a prop stat.
    """
    if stat not in PRUNED_GROUPS:
        raise UnknownFeatureSetError(f"unknown prop stat {stat!r}")
    dropped = set(PRUNED_GROUPS[stat])
    return tuple(
        c for group, cols in PLAYER_INPUT_GROUPS.items() if group not in dropped for c in cols
    )


def core_columns(stat: str) -> tuple[str, ...]:
    """The starting inputs for one stat.

    Raises:
        UnknownFeatureSetError: For a stat that is not a prop stat.
    """
    if stat not in PROP_CORE_COLUMNS:
        raise UnknownFeatureSetError(f"unknown prop stat {stat!r}")
    return PROP_CORE_COLUMNS[stat]


def build_player_feature_set(name: str, allowed_columns: Sequence[str]) -> FeatureSet:
    """``prop_core_<stat>``, ``prop_all``, ``prop_all_pos`` or ``minutes_only``.

    Refuses a column off the allowlist.

    Raises:
        UnknownFeatureSetError: For an unknown name.
        FeatureLeakageError: If a column is not on the allowlist or is an identifier.
    """
    base, *groups = name.split("+")
    if any(group not in EXTRA_GROUPS for group in groups):
        raise UnknownFeatureSetError(f"unknown player feature set {name!r}")
    name = base
    if name == "prop_all":
        columns = PLAYER_ALL_COLUMNS
    elif name == "prop_all_pos":
        columns = (*PLAYER_ALL_COLUMNS, *POSITION_COLUMNS)
    elif name == "minutes_only":
        columns = PLAYER_INPUT_GROUPS["minutes"]
    elif name.startswith("prop_pruned_pos_"):
        columns = (*pruned_columns(name.removeprefix("prop_pruned_pos_")), *POSITION_COLUMNS)
    elif name.startswith("prop_pruned_"):
        columns = pruned_columns(name.removeprefix("prop_pruned_"))
    elif name.startswith("prop_core_"):
        columns = core_columns(name.removeprefix("prop_core_"))
    else:
        raise UnknownFeatureSetError(f"unknown player feature set {name!r}")
    columns = (*columns, *(column for group in groups for column in EXTRA_GROUPS[group]))
    feature_set = FeatureSet(name="+".join([base, *groups]), columns=tuple(dict.fromkeys(columns)))
    require_pre_game_features(feature_set, allowed_columns, PLAYER_IDENTIFIER_COLUMNS)
    return feature_set


__all__ = [
    "ENGINEERED_COLUMNS",
    "EXTRA_GROUPS",
    "KALMAN_PLAYER_COLUMNS",
    "PLAYER_ALL_COLUMNS",
    "PLAYER_COLUMN_DESCRIPTIONS",
    "PLAYER_IDENTIFIER_COLUMNS",
    "PLAYER_INPUT_GROUPS",
    "PLAYER_STATS",
    "POSITION_COLUMNS",
    "PROP_CORE_COLUMNS",
    "PRUNED_GROUPS",
    "FeatureLeakageError",
    "build_player_feature_set",
    "core_columns",
]
