"""Fixed facts about where NBA games are played: arenas, neutral venues, conferences and divisions.

A hand-built table (no download): each team's home arena with its coordinates, time zone and
altitude, by the seasons it was used (Golden State left Oakland for San Francisco in 2019-20, the
Clippers moved to the Intuit Dome in 2024-25, Detroit left Auburn Hills in 2017-18, the Nets left
Newark for Brooklyn in 2012-13, Toronto played its 2020-21 home games in Tampa), and the neutral
venues the schedule names. Conferences and divisions have not changed since 2004-05.

Coordinates are the arenas' published locations to about 0.01°, altitudes in feet above sea level;
the travel features need distances to a few miles and altitudes to a few hundred feet.
"""

from __future__ import annotations

import math
from typing import Final, Literal, TypeAlias

from pydantic import BaseModel, ConfigDict

Conference: TypeAlias = Literal["East", "West"]


class Venue(BaseModel):
    """A place games are played."""

    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")

    name: str
    latitude: float
    longitude: float
    time_zone: str
    altitude_ft: float


class HomeArena(BaseModel):
    """A team's home arena for a range of seasons (start years, inclusive)."""

    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")

    team_id: int
    first_season: int
    last_season: int
    venue: Venue


class TeamGroup(BaseModel):
    """A team's conference and division."""

    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")

    conference: Conference
    division: str


NY: Final[str] = "America/New_York"
CHI: Final[str] = "America/Chicago"
DEN: Final[str] = "America/Denver"
LA: Final[str] = "America/Los_Angeles"


def _venue(name: str, latitude: float, longitude: float, zone: str, altitude: float) -> Venue:
    return Venue(
        name=name, latitude=latitude, longitude=longitude, time_zone=zone, altitude_ft=altitude
    )


def _home(team_id: int, venue: Venue, first: int = 2000, last: int = 2100) -> HomeArena:
    return HomeArena(team_id=team_id, first_season=first, last_season=last, venue=venue)


CRYPTO_COM: Final[Venue] = _venue("Crypto.com Arena", 34.043, -118.267, LA, 270)
SCOTIABANK: Final[Venue] = _venue("Scotiabank Arena", 43.644, -79.379, "America/Toronto", 250)

HOME_ARENAS: Final[tuple[HomeArena, ...]] = (
    _home(1610612737, _venue("State Farm Arena", 33.757, -84.396, NY, 1050)),
    _home(1610612738, _venue("TD Garden", 42.366, -71.062, NY, 20)),
    _home(1610612739, _venue("Rocket Arena", 41.497, -81.688, NY, 650)),
    _home(1610612740, _venue("Smoothie King Center", 29.949, -90.082, CHI, 5)),
    _home(1610612741, _venue("United Center", 41.881, -87.674, CHI, 595)),
    _home(1610612742, _venue("American Airlines Center", 32.791, -96.810, CHI, 430)),
    _home(1610612743, _venue("Ball Arena", 39.749, -105.008, DEN, 5280)),
    _home(1610612744, _venue("Oracle Arena", 37.750, -122.203, LA, 10), last=2018),
    _home(1610612744, _venue("Chase Center", 37.768, -122.388, LA, 10), first=2019),
    _home(1610612745, _venue("Toyota Center", 29.751, -95.362, CHI, 50)),
    _home(1610612746, CRYPTO_COM, last=2023),
    _home(1610612746, _venue("Intuit Dome", 33.945, -118.341, LA, 100), first=2024),
    _home(1610612747, CRYPTO_COM),
    _home(1610612748, _venue("Kaseya Center", 25.781, -80.187, NY, 10)),
    _home(1610612749, _venue("Fiserv Forum", 43.045, -87.917, CHI, 600)),
    _home(1610612750, _venue("Target Center", 44.980, -93.276, CHI, 830)),
    _home(1610612751, _venue("Prudential Center", 40.733, -74.171, NY, 40), last=2011),
    _home(1610612751, _venue("Barclays Center", 40.683, -73.975, NY, 30), first=2012),
    _home(1610612752, _venue("Madison Square Garden", 40.751, -73.993, NY, 30)),
    _home(1610612753, _venue("Kia Center", 28.539, -81.384, NY, 100)),
    _home(1610612754, _venue("Gainbridge Fieldhouse", 39.764, -86.156, NY, 715)),
    _home(1610612755, _venue("Wells Fargo Center", 39.901, -75.172, NY, 40)),
    _home(1610612756, _venue("Footprint Center", 33.446, -112.071, "America/Phoenix", 1090)),
    _home(1610612757, _venue("Moda Center", 45.532, -122.667, LA, 50)),
    _home(1610612758, _venue("Golden 1 Center", 38.580, -121.500, LA, 30)),
    _home(1610612759, _venue("Frost Bank Center", 29.427, -98.438, CHI, 650)),
    _home(1610612760, _venue("Paycom Center", 35.463, -97.515, CHI, 1200)),
    _home(1610612761, SCOTIABANK, last=2019),
    _home(1610612761, _venue("Amalie Arena", 27.943, -82.452, NY, 10), first=2020, last=2020),
    _home(1610612761, SCOTIABANK, first=2021),
    _home(1610612762, _venue("Delta Center", 40.768, -111.901, DEN, 4230)),
    _home(1610612763, _venue("FedExForum", 35.138, -90.051, CHI, 260)),
    _home(1610612764, _venue("Capital One Arena", 38.898, -77.021, NY, 50)),
    _home(1610612765, _venue("Palace of Auburn Hills", 42.697, -83.246, NY, 950), last=2016),
    _home(1610612765, _venue("Little Caesars Arena", 42.341, -83.055, NY, 600), first=2017),
    _home(1610612766, _venue("Spectrum Center", 35.225, -80.839, NY, 750)),
)

NEUTRAL_VENUES: Final[dict[str, Venue]] = {
    "Mexico City": _venue("Arena CDMX", 19.404, -99.096, "America/Mexico_City", 7350),
    "Paris": _venue("Accor Arena", 48.839, 2.379, "Europe/Paris", 115),
    "London": _venue("The O2", 51.503, 0.003, "Europe/London", 20),
    "Berlin": _venue("Uber Arena", 52.505, 13.443, "Europe/Berlin", 110),
    "Las Vegas": _venue("T-Mobile Arena", 36.103, -115.178, LA, 2000),
    "Indianapolis": _venue("Gainbridge Fieldhouse", 39.764, -86.156, NY, 715),
    "Manchester": _venue("Co-op Live", 53.484, -2.199, "Europe/London", 120),
}
"""Neutral venues by the schedule's city (``arena_city`` up to its first comma: older schedules
write ``"Mexico City, Mexico"``). A game in one of these cities is a neutral-site game (README §5)."""
NEUTRAL_VENUE_HOSTS: Final[dict[str, int]] = {"Indianapolis": 1610612754}
"""A neutral-venue city that is also a team's home: that team's games there are home games."""
ORLANDO_BUBBLE: Final[Venue] = _venue("ESPN Wide World of Sports", 28.337, -81.556, NY, 100)

_ATLANTIC = (1610612738, 1610612751, 1610612752, 1610612755, 1610612761)
_CENTRAL = (1610612739, 1610612741, 1610612749, 1610612754, 1610612765)
_SOUTHEAST = (1610612737, 1610612748, 1610612753, 1610612764, 1610612766)
_NORTHWEST = (1610612743, 1610612750, 1610612757, 1610612760, 1610612762)
_PACIFIC = (1610612744, 1610612746, 1610612747, 1610612756, 1610612758)
_SOUTHWEST = (1610612740, 1610612742, 1610612745, 1610612759, 1610612763)

_DIVISIONS: Final[tuple[tuple[Conference, str, tuple[int, ...]], ...]] = (
    ("East", "Atlantic", _ATLANTIC),
    ("East", "Central", _CENTRAL),
    ("East", "Southeast", _SOUTHEAST),
    ("West", "Northwest", _NORTHWEST),
    ("West", "Pacific", _PACIFIC),
    ("West", "Southwest", _SOUTHWEST),
)
TEAM_GROUPS: Final[dict[int, TeamGroup]] = {
    team: TeamGroup(conference=conference, division=division)
    for conference, division, teams in _DIVISIONS
    for team in teams
}


class UnknownArenaError(KeyError):
    """Raised when a team has no home arena listed for a season."""


def schedule_city(arena_city: str) -> str:
    """The schedule's ``arena_city`` without a country or province (``"Paris, France"`` -> ``"Paris"``)."""
    return arena_city.split(",")[0].strip()


def home_arena(team_id: int, season: int) -> Venue:
    """The team's home arena in ``season`` (start year).

    Raises:
        UnknownArenaError: If the table has no arena for that team and season.
    """
    for arena in HOME_ARENAS:
        if arena.team_id == team_id and arena.first_season <= season <= arena.last_season:
            return arena.venue
    raise UnknownArenaError(f"no home arena for team {team_id} in {season}")


EARTH_RADIUS_MILES: Final[float] = 3958.8


def miles_between(first: Venue, second: Venue) -> float:
    """Great-circle distance between two venues in miles (haversine)."""
    lat1, lat2 = math.radians(first.latitude), math.radians(second.latitude)
    dlat = lat2 - lat1
    dlon = math.radians(second.longitude - first.longitude)
    a = math.sin(dlat / 2) ** 2 + math.cos(lat1) * math.cos(lat2) * math.sin(dlon / 2) ** 2
    return 2 * EARTH_RADIUS_MILES * math.asin(math.sqrt(a))
