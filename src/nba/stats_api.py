"""Fixed facts about the NBA stats API (stats.nba.com), shared by every module that reads it.

The project reads the API through the ``nba_api`` package, which sends the request headers
stats.nba.com expects. Seasons are named by the calendar year they start in: ``2024`` is the
2024-25 season, which the API calls ``"2024-25"``.
"""

from __future__ import annotations

from typing import Final, Literal, TypeAlias

SeasonType: TypeAlias = Literal["Regular Season", "PlayIn", "Playoffs"]
"""The API's ``SeasonType`` values for games that count (pre-season and All-Star left out)."""

SEASON_TYPES: Final[tuple[SeasonType, ...]] = ("Regular Season", "PlayIn", "Playoffs")
"""Every counted season type, in the order the games are played."""

SEASON_TYPE_CODES: Final[dict[SeasonType, str]] = {
    "Regular Season": "2",
    "Playoffs": "4",
    "PlayIn": "5",
}
"""First digit of ``SEASON_ID`` and the third digit of ``GAME_ID`` for each season type."""

FIRST_PLAY_IN_SEASON: Final[int] = 2020
"""The play-in tournament began after the 2020-21 regular season."""

TEAM_ID_RANGE: Final[tuple[int, int]] = (1610612737, 1610612766)
"""The 30 current franchises' ``TEAM_ID`` values, inclusive."""

GAME_ID_LENGTH: Final[int] = 10
"""``GAME_ID`` is ten digits with leading zeros (``0022400062``), so it is kept as text."""


def season_label(season: int) -> str:
    """The API's name for the season starting in ``season``: ``2024`` -> ``"2024-25"``."""
    return f"{season}-{(season + 1) % 100:02d}"


def season_types_for(season: int) -> tuple[SeasonType, ...]:
    """The counted season types that exist for ``season`` (no play-in before 2020-21)."""
    if season >= FIRST_PLAY_IN_SEASON:
        return SEASON_TYPES
    return tuple(season_type for season_type in SEASON_TYPES if season_type != "PlayIn")
