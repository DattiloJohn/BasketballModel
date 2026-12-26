"""Fixed facts about the NBA stats API (stats.nba.com), shared by every module that reads it.

The project reads the API through the ``nba_api`` package, which sends the request headers
stats.nba.com expects. Seasons are named by the calendar year they start in: ``2024`` is the
2024-25 season, which the API calls ``"2024-25"``.
"""

from __future__ import annotations

from datetime import date
from typing import Final, Literal, TypeAlias

from src.core.http_client import RetryPolicy

RETRY_POLICY: Final[RetryPolicy] = RetryPolicy(
    attempts=4, first_wait_seconds=5.0, growth="exponential", max_wait_seconds=60.0
)
"""Four tries, waiting 5, 10 and 20 seconds: stats.nba.com throttles bursts and times out."""

SeasonType: TypeAlias = Literal["Regular Season", "IST", "PlayIn", "Playoffs"]
"""The API's ``SeasonType`` values for real games (pre-season and All-Star left out). ``IST`` is
the NBA Cup: only its final (``GAME_ID`` ``006…``) is kept, since the API also repeats the Cup's
group and knockout games, which are regular-season games."""

SEASON_TYPES: Final[tuple[SeasonType, ...]] = ("Regular Season", "IST", "PlayIn", "Playoffs")
"""Every season type, in the order the games are played."""

SEASON_TYPE_CODES: Final[dict[SeasonType, str]] = {
    "Regular Season": "2",
    "Playoffs": "4",
    "PlayIn": "5",
    "IST": "6",
}
"""Third digit of ``GAME_ID`` for each season type (a log keeps only its own type's games)."""

FIRST_PLAY_IN_SEASON: Final[int] = 2020
"""The play-in tournament began after the 2020-21 regular season (seeds 7-10)."""
BUBBLE_PLAY_IN_SEASON: Final[int] = 2019
"""2019-20 had one play-in game in the Orlando bubble (Portland vs Memphis, 2020-08-15)."""
FIRST_CUP_FINAL_SEASON: Final[int] = 2023
"""The NBA Cup (In-Season Tournament) began in 2023-24; its final does not count in the standings."""

TEAM_ID_RANGE: Final[tuple[int, int]] = (1610612737, 1610612766)
"""The 30 current franchises' ``TEAM_ID`` values, inclusive."""


SEASON_FIRST_MONTH: Final[int] = 10
"""October: a season's games (preseason included) start then; the Finals end in June."""


def season_on(day: date) -> int:
    """The season in progress on ``day``, by start year (the last one, over the summer)."""
    return day.year if day.month >= SEASON_FIRST_MONTH else day.year - 1


def season_label(season: int) -> str:
    """The API's name for the season starting in ``season``: ``2024`` -> ``"2024-25"``."""
    return f"{season}-{(season + 1) % 100:02d}"


def season_types_for(season: int) -> tuple[SeasonType, ...]:
    """The season types that exist for ``season``.

    The play-in exists from 2020-21 and once in 2019-20 (the bubble); the Cup final from 2023-24.
    """
    has_play_in = season >= FIRST_PLAY_IN_SEASON or season == BUBBLE_PLAY_IN_SEASON
    has_cup_final = season >= FIRST_CUP_FINAL_SEASON
    return tuple(
        season_type
        for season_type in SEASON_TYPES
        if (season_type != "PlayIn" or has_play_in) and (season_type != "IST" or has_cup_final)
    )


def is_season_type_game(game_id: str, season_type: SeasonType) -> bool:
    """Whether ``game_id`` belongs to ``season_type`` (its third digit is the type's code)."""
    return game_id[2:3] == SEASON_TYPE_CODES[season_type]
