"""How the player builders read two bronze sources: minutes played and the season bio.

* **Minutes.** The advanced log (``bronze.nba_player_advanced``) has fractional minutes and the
  base log (``bronze.nba_player_game_log``) whole minutes. The advanced value is used unless it is
  missing or more than :data:`MINUTES_DISAGREEMENT` minutes from the base log's, when the base log
  wins: its box score is gated (points add up to the team's, minutes to 240 plus overtimes), and
  the advanced log has rows that are plainly wrong (Devin Booker, 2026-10-26: 34 minutes in the box
  score, 0.0 in the advanced log).
* **Bio.** ``bronze.nba_player_bio`` as delivered, with two values set to ``NULL``: a draft number
  of 0 (the API's undrafted marker on a few rows; the others are already ``NULL``) and a draft year
  before the player turned :data:`MIN_DRAFT_AGE` (a parent's record, e.g. Walker Russell, 2011,
  listed as drafted in 1982).

    from src.features.player_sources import played_minutes_sql, player_bio_sql
"""

from __future__ import annotations

from typing import Final

from src.core.sql_helpers import SqlText

MINUTES_DISAGREEMENT: Final[float] = 5.0
"""Minutes the two logs may differ by before the base log is trusted (rounding is under one)."""
MIN_DRAFT_AGE: Final[int] = 17
"""No player is drafted younger than this; an earlier draft year is not his."""


def played_minutes_sql(advanced: str = "a", box: str = "p") -> SqlText:
    """A player's minutes in a game from the advanced row ``advanced`` and the base row ``box``."""
    return (
        f"CASE WHEN {advanced}.min IS NULL "
        f"OR abs({advanced}.min - {box}.min) > {MINUTES_DISAGREEMENT} "
        f"THEN {box}.min ELSE {advanced}.min END"
    )


def player_bio_sql() -> SqlText:
    """``bronze.nba_player_bio`` with the impossible draft years and the zero draft numbers cleared."""
    return f"""
        SELECT season, player_id, player_name, team_id, age, height_inches, weight_lbs,
               CASE WHEN age IS NOT NULL AND draft_year < season - age + {MIN_DRAFT_AGE}
                    THEN NULL ELSE draft_year END AS draft_year,
               nullif(draft_number, 0) AS draft_number
        FROM bronze.nba_player_bio
    """
