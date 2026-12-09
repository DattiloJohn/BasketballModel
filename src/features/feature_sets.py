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
    "kalman_only", "availability_kalman",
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
    "kalman_logit": ColumnDescription(
        "Kalman filter's home-win log-odds before tip-off (strengths and home advantage with "
        "uncertainty, on the scoring margin)",
        "gold.game_kalman",
    ),
    "kalman_strength_diff": ColumnDescription(
        "Home − away: Kalman team strength (points per game above average)", "gold.game_kalman"
    ),
    "kalman_sd_diff": ColumnDescription(
        "Standard deviation of the home − away Kalman strength difference", "gold.game_kalman"
    ),
    "kalman_home_adv": ColumnDescription(
        "The filter's current home advantage in points (learned, not fixed)", "gold.game_kalman"
    ),
    "kalman_margin": ColumnDescription(
        "Kalman predicted home margin (strength difference plus home advantage)",
        "gold.game_kalman",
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
    # the research report's 12 families (descriptions from the report's rows)
    "three_in_four_diff": ColumnDescription(
        "Home − away: third game in four nights", "gold.team_schedule"
    ),
    "four_in_six_diff": ColumnDescription(
        "Home − away: fourth game in six nights", "gold.team_schedule"
    ),
    "games_last_14_days_diff": ColumnDescription(
        "Home − away: games in the last 14 days", "gold.team_schedule"
    ),
    "road_trip_game_diff": ColumnDescription(
        "Home − away: road-trip game number", "gold.team_schedule"
    ),
    "home_stand_game_diff": ColumnDescription(
        "Home − away: home-stand game number", "gold.team_schedule"
    ),
    "season_game_number_diff": ColumnDescription(
        "Home − away: game number of the season", "gold.team_schedule"
    ),
    "after_long_break_diff": ColumnDescription(
        "Home − away: first game after a 4+ day break (All-Star, opener)", "gold.team_schedule"
    ),
    "b2b_with_travel_diff": ColumnDescription(
        "Home − away: back-to-back with travel (second night in another city)", "gold.team_schedule"
    ),
    "ot_minutes_last_3_diff": ColumnDescription(
        "Home − away: overtime minutes in the last 3 games", "gold.team_schedule"
    ),
    "season_end_stretch_diff": ColumnDescription(
        "Home − away: last 10 games of the regular season", "gold.team_schedule"
    ),
    "travel_miles_diff": ColumnDescription(
        "Home − away: miles travelled since the last game", "gold.team_schedule"
    ),
    "travel_miles_7d_diff": ColumnDescription(
        "Home − away: miles travelled in the last 7 days", "gold.team_schedule"
    ),
    "tz_shift_diff": ColumnDescription(
        "Home − away: time zones crossed since the last game (signed east/west)",
        "gold.team_schedule",
    ),
    "body_clock_tip_hour_diff": ColumnDescription(
        "Home − away: body-clock tip time (tip-off in the team's home time zone)",
        "gold.team_schedule",
    ),
    "home_venue_altitude_ft": ColumnDescription(
        "Home team: altitude of the venue", "gold.team_schedule"
    ),
    "altitude_change_ft_diff": ColumnDescription(
        "Home − away: altitude change since the last game", "gold.team_schedule"
    ),
    "road_trip_cities_diff": ColumnDescription(
        "Home − away: cities on the current road trip", "gold.team_schedule"
    ),
    "home_after_long_trip_diff": ColumnDescription(
        "Home − away: first home game after a 3+ game trip", "gold.team_schedule"
    ),
    "home_team_home_edge": ColumnDescription(
        "Home team: team-specific home advantage (home minus road net rating, prior 2 seasons, shrunk)",
        "gold.team_schedule",
    ),
    "league_home_rate_prior": ColumnDescription(
        "League home-win rate over earlier seasons", "gold.game_context"
    ),
    "elo_logit_hfa": ColumnDescription(
        "Elo with a season-varying home advantage", "gold.game_context"
    ),
    "elo_change_10_diff": ColumnDescription(
        "Home − away: elo change over the last 10 games", "gold.team_strength_variants"
    ),
    "marcel_net_rating_diff": ColumnDescription(
        "Home − away: marcel prior net rating (3 seasons, 5/4/3, regressed)",
        "gold.team_strength_variants",
    ),
    "blended_net_rating_diff": ColumnDescription(
        "Home − away: prior and season net rating blended (prior fades over 20 games)",
        "gold.team_strength_variants",
    ),
    "srs_diff": ColumnDescription(
        "Home − away: opponent-adjusted net rating (SRS-style, lagged)",
        "gold.team_strength_variants",
    ),
    "srs_off_diff": ColumnDescription(
        "Home − away: opponent-adjusted offensive rating", "gold.team_strength_variants"
    ),
    "srs_def_diff": ColumnDescription(
        "Home − away: opponent-adjusted defensive rating", "gold.team_strength_variants"
    ),
    "sos_elo_diff": ColumnDescription(
        "Home − away: strength of schedule to date (mean opponent Elo faced)",
        "gold.team_strength_variants",
    ),
    "net_rating_r5_diff": ColumnDescription(
        "Home − away: net rating, last 5 games", "gold.team_strength_variants"
    ),
    "net_rating_r20_diff": ColumnDescription(
        "Home − away: net rating, last 20 games", "gold.team_strength_variants"
    ),
    "streak_diff": ColumnDescription(
        "Home − away: win/loss streak (signed)", "gold.team_strength_variants"
    ),
    "margin_sd_diff": ColumnDescription(
        "Home − away: season margin standard deviation", "gold.team_strength_variants"
    ),
    "close_game_win_pct_diff": ColumnDescription(
        "Home − away: record in games decided by 5 or fewer", "gold.team_strength_variants"
    ),
    "pythag_luck_diff": ColumnDescription(
        "Home − away: pythagorean minus actual win %", "gold.team_strength_variants"
    ),
    "net_rating_trend_diff": ColumnDescription(
        "Home − away: net-rating trend (last 5 minus season)", "gold.team_strength_variants"
    ),
    "blowout_win_share_diff": ColumnDescription(
        "Home − away: share of wins by 15+", "gold.team_strength_variants"
    ),
    "pie_diff": ColumnDescription("Home − away: player Impact Estimate (team)", "gold.team_style"),
    "ts_pct_diff": ColumnDescription("Home − away: true shooting %", "gold.team_style"),
    "opp_ts_pct_diff": ColumnDescription(
        "Home − away: opponent true shooting %", "gold.team_style"
    ),
    "ast_pct_diff": ColumnDescription("Home − away: assist %", "gold.team_style"),
    "ast_to_diff": ColumnDescription("Home − away: assist to turnover", "gold.team_style"),
    "pct_pts_paint_diff": ColumnDescription(
        "Home − away: share of points in the paint", "gold.team_style"
    ),
    "opp_pts_paint_diff": ColumnDescription(
        "Home − away: opponent paint points per game", "gold.team_style"
    ),
    "pts_fb_diff": ColumnDescription("Home − away: fast-break points", "gold.team_style"),
    "opp_pts_fb_diff": ColumnDescription(
        "Home − away: opponent fast-break points", "gold.team_style"
    ),
    "pts_2nd_chance_diff": ColumnDescription(
        "Home − away: second-chance points", "gold.team_style"
    ),
    "pts_off_tov_diff": ColumnDescription("Home − away: points off turnovers", "gold.team_style"),
    "opp_pts_off_tov_diff": ColumnDescription(
        "Home − away: opponent points off turnovers", "gold.team_style"
    ),
    "pct_fga_3pt_diff": ColumnDescription("Home − away: 3-point attempt rate", "gold.team_style"),
    "opp_fg3a_rate_diff": ColumnDescription(
        "Home − away: opponent 3-point attempt rate", "gold.team_style"
    ),
    "opp_fg3_pct_diff": ColumnDescription(
        "Home − away: opponent 3-point % allowed", "gold.team_style"
    ),
    "pct_uast_fgm_diff": ColumnDescription(
        "Home − away: unassisted share of made field goals", "gold.team_style"
    ),
    "fg3_pct_above_league_diff": ColumnDescription(
        "Home − away: own 3P% minus league 3P% (season)", "gold.team_style"
    ),
    "opp_fg3_pct_above_league_diff": ColumnDescription(
        "Home − away: opponent 3P% minus league", "gold.team_style"
    ),
    "ft_pct_diff": ColumnDescription("Home − away: free-throw %", "gold.team_style"),
    "fg3_pct_trend_diff": ColumnDescription(
        "Home − away: 3P% last 10 minus season", "gold.team_style"
    ),
    "efg_luck_diff": ColumnDescription(
        "Home − away: actual minus expected eFG (from shot mix at league rates)", "gold.team_style"
    ),
    "star_missing_diff": ColumnDescription(
        "Home − away: best player missing", "gold.team_roster_detail"
    ),
    "top2_missing_strength_diff": ColumnDescription(
        "Home − away: strength of the two best missing players", "gold.team_roster_detail"
    ),
    "star_rating_diff": ColumnDescription(
        "Home − away: best available player's rating", "gold.team_roster_detail"
    ),
    "top3_available_strength_diff": ColumnDescription(
        "Home − away: top-3 available strength", "gold.team_roster_detail"
    ),
    "bench_strength_diff": ColumnDescription(
        "Home − away: bench strength (rotation beyond the top 5)", "gold.team_roster_detail"
    ),
    "starters_strength_diff": ColumnDescription(
        "Home − away: starters' strength (top 5 by expected minutes)", "gold.team_roster_detail"
    ),
    "available_onoff_strength_diff": ColumnDescription(
        "Home − away: available strength rated by on-court net rating (shrunk)",
        "gold.team_roster_detail",
    ),
    "available_usage_ortg_diff": ColumnDescription(
        "Home − away: usage-weighted offensive rating available", "gold.team_roster_detail"
    ),
    "minutes_continuity_diff": ColumnDescription(
        "Home − away: minutes continuity (share from players with 20+ games on the team)",
        "gold.team_roster_detail",
    ),
    "new_player_minutes_diff": ColumnDescription(
        "Home − away: minute share of players acquired in the last 30 days",
        "gold.team_roster_detail",
    ),
    "rookie_minutes_diff": ColumnDescription(
        "Home − away: rookie minute share", "gold.team_roster_detail"
    ),
    "rotation_age_diff": ColumnDescription(
        "Home − away: minutes-weighted age", "gold.team_roster_detail"
    ),
    "rotation_height_diff": ColumnDescription(
        "Home − away: minutes-weighted height", "gold.team_roster_detail"
    ),
    "returning_strength_diff": ColumnDescription(
        "Home − away: strength of players back from a 3+ game absence", "gold.team_roster_detail"
    ),
    "starters_minutes_last_diff": ColumnDescription(
        "Home − away: starters' minutes last game", "gold.team_roster_detail"
    ),
    "starters_minutes_3d_diff": ColumnDescription(
        "Home − away: starters' minutes in the last 3 days", "gold.team_roster_detail"
    ),
    "heavy_minute_players_diff": ColumnDescription(
        "Home − away: players with 40+ minutes last game", "gold.team_roster_detail"
    ),
    "star_b2b_minutes_diff": ColumnDescription(
        "Home − away: best player's minutes last game, when on a back-to-back",
        "gold.team_roster_detail",
    ),
    "rotation_ot_minutes_diff": ColumnDescription(
        "Home − away: rotation overtime minutes last game", "gold.team_roster_detail"
    ),
    "pace_product": ColumnDescription("Pace × pace", "gold.game_context"),
    "home_3pt_matchup": ColumnDescription(
        "Home team's 3-point attempt rate × the away team's opponent 3P% allowed",
        "gold.game_context",
    ),
    "away_3pt_matchup": ColumnDescription(
        "Away team's 3-point attempt rate × the home team's opponent 3P% allowed",
        "gold.game_context",
    ),
    "oreb_matchup": ColumnDescription(
        "Offensive-rebound % × opponent defensive-rebound %", "gold.game_context"
    ),
    "tov_matchup": ColumnDescription(
        "Turnovers forced × opponent turnover rate", "gold.game_context"
    ),
    "paint_matchup": ColumnDescription(
        "Paint scoring × opponent paint points allowed", "gold.game_context"
    ),
    "h2h_margin_season": ColumnDescription("Head-to-head margin this season", "gold.game_context"),
    "h2h_margin_prior": ColumnDescription("Head-to-head margin last season", "gold.game_context"),
    "revenge_home": ColumnDescription(
        "Home team lost the last meeting (revenge)", "gold.game_context"
    ),
    "revenge_away": ColumnDescription(
        "Away team lost the last meeting (revenge)", "gold.game_context"
    ),
    "division_game": ColumnDescription("1 for a game between division rivals", "gold.game_context"),
    "conference_game": ColumnDescription(
        "1 for a game between teams of the same conference", "gold.game_context"
    ),
    "both_b2b": ColumnDescription("Both teams on a back-to-back", "gold.game_context"),
    "games_back_playoffs_diff": ColumnDescription(
        "Home − away: games back from the playoff line (6th seed)", "gold.team_standings"
    ),
    "conference_rank_diff": ColumnDescription(
        "Home − away: conference rank", "gold.team_standings"
    ),
    "home_clinched": ColumnDescription(
        "Home team has clinched a playoff place", "gold.team_standings"
    ),
    "away_clinched": ColumnDescription(
        "Away team has clinched a playoff place", "gold.team_standings"
    ),
    "home_eliminated": ColumnDescription(
        "Home team is eliminated from the playoffs", "gold.team_standings"
    ),
    "away_eliminated": ColumnDescription(
        "Away team is eliminated from the playoffs", "gold.team_standings"
    ),
    "home_tank_mode": ColumnDescription(
        "Home team: tanking indicator (bottom 5 after Feb 1)", "gold.team_standings"
    ),
    "away_tank_mode": ColumnDescription(
        "Away team: tanking indicator (bottom 5 after Feb 1)", "gold.team_standings"
    ),
    "games_remaining_diff": ColumnDescription(
        "Home − away: games remaining", "gold.team_standings"
    ),
    "play_in_race_diff": ColumnDescription(
        "Home − away: in the play-in race (seeds 7-10 within 2 games)", "gold.team_standings"
    ),
    "series_game": ColumnDescription("Game number within the playoff series", "gold.game_context"),
    "series_lead": ColumnDescription(
        "Home team's series lead before the game (playoffs)", "gold.game_context"
    ),
    "elimination_game": ColumnDescription("Elimination game", "gold.game_context"),
    "venue_split_net_rating_diff": ColumnDescription(
        "Home team's home-only net rating minus the away team's road-only net rating (season)",
        "gold.team_strength_variants",
    ),
    "home_road_gap_diff": ColumnDescription(
        "Home − away: gap between a team's home and road net rating", "gold.team_strength_variants"
    ),
    "league_ortg_30d": ColumnDescription(
        "League scoring level over the last 30 days", "gold.game_context"
    ),
    "rotation_experience_diff": ColumnDescription(
        "Home − away: minutes-weighted league experience (seasons)", "gold.team_roster_detail"
    ),
    "last_margin_diff": ColumnDescription(
        "Home − away: last game's margin", "gold.team_strength_variants"
    ),
}
"""Plain-language meaning and source of every column in the research plan: the adopted
model's inputs and all 13 families (the notebook's column tables)."""

ERA_LEVEL_COLUMNS: Final[frozenset[str]] = frozenset(
    {
        "pace_product",
        "home_3pt_matchup",
        "away_3pt_matchup",
        "oreb_matchup",
        "tov_matchup",
        "paint_matchup",
        "league_ortg_30d",
    }
)
"""The level inputs that drift with the era; ``gold.league_trends`` z-scores each as
``<column>_era_z`` (``league_trends.ERA_COLUMNS`` builds the same list)."""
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
VARIANT_FAMILIES: Final[dict[str, tuple[str, ...]]] = {
    # gold.game_kalman (a Kalman filter on the scoring margin, README §7), registered 2026-11-02
    # before it was scored: kept out of FAMILY_COLUMNS so "all columns" stays the same 135
    "kalman": (
        "kalman_strength_diff", "kalman_sd_diff", "kalman_home_adv", "kalman_margin",
        "kalman_logit",
    ),
    # the lineup14 family over 10 games (gold.team_lineup10_metrics), registered 2026-11-01 to
    # compare window lengths: kept out of FAMILY_COLUMNS so "all columns" stays the same 135
    "lineup10": tuple(column.replace("14", "10") for column in FAMILY_COLUMNS["lineup14"]),
    # gold.league_trends (the 200-ideas report, idea 100), registered 2026-11-16 before it was
    # scored: the league's recent home edge, as margins and win rates over 500 and 1,230 games
    "home_trend": (
        "league_home_margin_g500", "league_home_margin_g1230", "league_home_win_g500",
        "league_home_win_g1230",
    ),
    # idea 118, registered 2026-11-16 before it was scored: the matchup and environment families
    # with their era-drifting level columns restated as era z-scores (gold.league_trends)
    "matchup_era": tuple(
        f"{column}_era_z" if column in ERA_LEVEL_COLUMNS else column
        for column in FAMILY_COLUMNS["matchup"]
    ),
    "environment_era": tuple(
        f"{column}_era_z" if column in ERA_LEVEL_COLUMNS else column
        for column in FAMILY_COLUMNS["environment"]
    ),
    # gold.team_rapm (the 200-ideas report, ideas 26, 29, 45, 80), registered 2026-12-04 before it
    # was scored: the rotation rated by stint RAPM, in total and split into offence and defence
    "rapm": ("rapm_available_diff", "rapm_missing_diff"),
    "rapm_split": (
        "rapm_available_o_diff", "rapm_available_d_diff", "rapm_missing_o_diff",
        "rapm_missing_d_diff",
    ),
    # the stint and play-by-play batch (the 200-ideas report, ideas 27, 28, 61, 63, 65, 69),
    # registered 2026-12-04 before any was scored: RAPM toward a box-score prior and with threes
    # and free throws at league rates, garbage-time-filtered net rating, expected eFG% from shot
    # zones, net rating of lineups without tonight's missing players, and the referee crew
    "rapm_box": ("rapm_box_available_diff", "rapm_box_missing_diff"),
    "rapm_luck": ("rapm_luck_available_diff", "rapm_luck_missing_diff"),
    "garbage_net": ("garbage_net_shrunk_diff", "garbage_net_r10_diff"),
    "xefg": ("xefg_off_diff", "xefg_def_diff"),
    "lineup_avail": ("lineup_avail_net_diff", "lineup_avail_gap_diff"),
    "officials": ("crew_home_edge", "crew_fouls_above", "crew_pace_above"),
    # the availability batch (the 200-ideas report, ideas 34, 35), registered 2026-12-04 before
    # either was scored: missing strength net of the players who take the minutes, and the
    # available players' strength with their minutes scaled up to 240
    "replacement_missing": ("net_missing_strength_diff",),
    "projected_minutes": ("projected_strength_diff",),
}  # fmt: skip
"""Families that are alternatives to a family above, not part of the research plan: usable in a
set name (``availability+lineup10``) but not in :data:`ALL_COLUMNS_SET` or :data:`INPUT_GROUPS`."""
for _window, _span in ((500, "500"), (1230, "1,230")):
    COLUMN_DESCRIPTIONS[f"league_home_margin_g{_window}"] = ColumnDescription(
        f"League mean home margin over the last {_span} played home-venue games before today",
        "gold.league_trends",
    )
    COLUMN_DESCRIPTIONS[f"league_home_win_g{_window}"] = ColumnDescription(
        f"League home-win rate over the last {_span} played home-venue games before today",
        "gold.league_trends",
    )
for _column in sorted(ERA_LEVEL_COLUMNS):
    COLUMN_DESCRIPTIONS[f"{_column}_era_z"] = ColumnDescription(
        f"{_column} as a z-score against the 1,230 played games before today",
        "gold.league_trends",
    )
for _column, _meaning in (
    ("rapm_available", "available rotation players' RAPM"),
    ("rapm_missing", "missing rotation players' RAPM"),
    ("rapm_available_o", "available rotation players' offensive RAPM"),
    ("rapm_available_d", "available rotation players' defensive RAPM"),
    ("rapm_missing_o", "missing rotation players' offensive RAPM"),
    ("rapm_missing_d", "missing rotation players' defensive RAPM"),
):
    COLUMN_DESCRIPTIONS[f"{_column}_diff"] = ColumnDescription(
        f"Home − away Σ expected minutes / 48 × {_meaning} (stints of the 3 years before today)",
        "gold.team_rapm",
    )
for _column, _meaning, _table in (
    ("rapm_box_available", "available rotation players' box-prior RAPM", "gold.team_rapm_variants"),
    ("rapm_box_missing", "missing rotation players' box-prior RAPM", "gold.team_rapm_variants"),
    ("rapm_luck_available", "available rotation players' luck-adjusted RAPM",
     "gold.team_rapm_variants"),
    ("rapm_luck_missing", "missing rotation players' luck-adjusted RAPM", "gold.team_rapm_variants"),
    ("garbage_net_shrunk", "season net rating without garbage time, shrunk",
     "gold.team_pbp_strength"),
    ("garbage_net_r10", "last 10 games' net rating without garbage time", "gold.team_pbp_strength"),
    ("xefg_off", "season expected eFG% of the shots taken (league zone values)",
     "gold.team_pbp_strength"),
    ("xefg_def", "season expected eFG% of the shots allowed (league zone values)",
     "gold.team_pbp_strength"),
    ("lineup_avail_net", "last year's net rating in lineups without tonight's missing players",
     "gold.team_pbp_strength"),
    ("lineup_avail_gap", "that net rating minus the team's over all its lineups",
     "gold.team_pbp_strength"),
):  # fmt: skip
    COLUMN_DESCRIPTIONS[f"{_column}_diff"] = ColumnDescription(f"Home − away {_meaning}", _table)
for _column, _meaning in (
    ("net_missing_strength", "missing rotation players' strength above the bench that takes "
     "their minutes"),
    ("projected_strength", "available players' strength with their minutes scaled up to 240"),
):  # fmt: skip
    COLUMN_DESCRIPTIONS[f"{_column}_diff"] = ColumnDescription(
        f"Home − away {_meaning}", "gold.team_availability_variants"
    )
for _column, _meaning in (
    ("crew_home_edge", "home wins above Elo"),
    ("crew_fouls_above", "fouls per game above the league's last year"),
    ("crew_pace_above", "possessions per game above the league's last year"),
):
    COLUMN_DESCRIPTIONS[_column] = ColumnDescription(
        f"The referee crew's earlier games: {_meaning}, shrunk (not known live)",
        "gold.game_officials",
    )
for _column in FAMILY_COLUMNS["lineup14"]:
    _described = COLUMN_DESCRIPTIONS[_column]
    COLUMN_DESCRIPTIONS[_column.replace("14", "10")] = ColumnDescription(
        _described.description.replace("14", "10"), "gold.team_lineup10_metrics"
    )
RESEARCH_FAMILIES: Final[tuple[str, ...]] = (
    "schedule", "travel", "strength", "form", "style", "luck", "roster", "fatigue", "matchup",
    "standings", "splits", "environment",
)  # fmt: skip
"""The research report's 12 families (the LightGBM candidate registered with them uses these)."""
ALL_COLUMNS_SET: Final[FeatureSetName] = "availability+" + "+".join(FAMILY_COLUMNS)
"""Every column in the research plan: the adopted model's 12 inputs and all 13 families."""
ALL_COLUMNS_LINEUP10_SET: Final[FeatureSetName] = "availability+" + "+".join(
    "lineup10" if family == "lineup14" else family for family in FAMILY_COLUMNS
)
""":data:`ALL_COLUMNS_SET` with the lineup family over 10 games instead of 14 (same 135 inputs)."""
ALL_COLUMNS_ERA_SET: Final[FeatureSetName] = "availability+" + "+".join(
    {"matchup": "matchup_era", "environment": "environment_era"}.get(family, family)
    for family in FAMILY_COLUMNS
)
""":data:`ALL_COLUMNS_SET` with the era-drifting level inputs as era z-scores (same 135 inputs)."""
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


def require_pre_game_features(
    feature_set: FeatureSet,
    allowed_columns: Iterable[str],
    identifiers: frozenset[str] = IDENTIFIER_COLUMNS,
) -> None:
    """Fail unless every column of ``feature_set`` is on the allowlist and not an identifier.

    ``identifiers`` are the columns that are allowlisted but never inputs; the player props pass
    their own (:data:`src.features.player_feature_sets.PLAYER_IDENTIFIER_COLUMNS`).

    Raises:
        FeatureLeakageError: Listing the offending columns.
    """
    allowed = set(allowed_columns)
    unknown = [column for column in feature_set.columns if column not in allowed]
    if unknown:
        raise FeatureLeakageError(
            f"{feature_set.name} uses columns outside the pre-game allowlist: {unknown}"
        )
    used = [column for column in feature_set.columns if column in identifiers]
    if used:
        raise FeatureLeakageError(f"{feature_set.name} uses identifiers as inputs: {used}")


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
    known = {**FAMILY_COLUMNS, **VARIANT_FAMILIES}
    if base not in BASE_SETS or any(family not in known for family in families):
        raise UnknownFeatureSetError(f"unknown feature set {name!r}")
    base_columns = _base_columns(base, allowed_columns)
    columns = tuple(
        dict.fromkeys([*base_columns, *(c for family in families for c in known[family])])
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
    elif name == "kalman_only":
        columns = ("kalman_logit",)
    elif name == "availability_kalman":
        columns = ("kalman_logit", *COMPACT_COLUMNS[1:], *AVAILABILITY_COLUMNS)
    elif name == "missing_only":
        columns = (*COMPACT_COLUMNS, "missing_strength_diff")
    else:
        columns = tuple(column for column in allowed_columns if column not in IDENTIFIER_COLUMNS)
    return columns
