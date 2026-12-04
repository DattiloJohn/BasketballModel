"""Match the player names in the prop odds to NBA player ids.

The books name a player in their own spelling (``silver.odds_api_player_prop_prices``
``player_name``). Each (game, name) is matched to an NBA ``player_id`` within the game it was
offered for, so two players with one name are told apart by who could have played in that game.
The candidate pools, tried in order until one answers:

1. ``played_in_game``: the players with a row in the game's box score
   (``bronze.nba_player_game_log``), including those who did not leave the bench.
2. ``team_season``: the players who appeared for either team that season. This covers a player
   who was priced and then ruled out, or whose box score row is missing.
3. ``played_in_game_loose`` and ``team_season_loose``: pools 1 and 2 again with a loose match.
4. ``league_season``: every player who appeared in the league that season, by exact name.

Names are compared after removing accents, punctuation, suffixes (Jr., III) and a trailing team tag
("Daniel Theis (IND)"), and a name with a middle initial also matches without it. A loose match is
the same last name and first initial (Nic / Nicolas, Cam / Cameron), or first and last name
swapped. A feed spelling that none of this reaches is listed in :data:`FEED_ALIASES`.

A name that more than one player fits in the first pool with any match is left unmatched
(``ambiguous``), and so is a name no pool matches (``unmatched``); neither gets an id.

    silver.odds_api_player_prop_players   one row per (game_id, player_name) in the prop prices

    python -m src.odds.odds_api_props_players
"""

from __future__ import annotations

import collections
import re
import sys
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Final, NamedTuple

import duckdb
import pandas as pd

from src.core.config import get_logger
from src.espn.injury_report import normalize_name
from src.warehouse.warehouse import connect
from src.warehouse.warehouse_meta import TableBuild, materialize_table

logger = get_logger(__name__, timestamped=True)

PRICES_TABLE: Final[str] = "silver.odds_api_player_prop_prices"
PLAYERS_TABLE: Final[str] = "silver.odds_api_player_prop_players"
BUILDER: Final[str] = "python -m src.odds.odds_api_props_players"

FEED_ALIASES: Final[dict[str, str]] = {
    "carlton carrington": "bub carrington",
    "bojan bogdanovich": "bojan bogdanovic",
    "danilo galinari": "danilo gallinari",
    "gary payton ll": "gary payton",
}
"""A book's spelling -> the NBA box score's, both after :func:`normalize_name`, for names that the
exact and loose matches do not reach."""

PLAYERS_BUILD: Final[TableBuild] = TableBuild(
    table=PLAYERS_TABLE,
    layer="silver",
    sources=("src/odds/odds_api_props_players.py",),
    depends_on=(PRICES_TABLE, "silver.games", "bronze.nba_player_game_log"),
    builder=BUILDER,
)
OUTPUT_COLUMNS: Final[tuple[str, ...]] = (
    "game_id",
    "player_name",
    "season",
    "player_id",
    "team_id",
    "match_method",
    "n_candidates",
    "played_in_game",
)


TEAM_TAG: Final[re.Pattern[str]] = re.compile(r"\s*\([A-Za-z]{2,4}\)\s*$")
"""A book's trailing team tag that tells two players of one name apart: "Kyle Lowry (Phi)"."""


def name_keys(name: str | None) -> frozenset[str]:
    """The normalized name, and the same without one-letter words (middle initials)."""
    full = normalize_name(TEAM_TAG.sub("", name or ""))
    without_initials = " ".join(word for word in full.split() if len(word) > 1)
    return frozenset(key for key in (full, without_initials) if key)


def prop_keys(name: str) -> frozenset[str]:
    """The keys a book's name is matched on: its own, and its alias's."""
    keys = set(name_keys(name))
    for key in tuple(keys):
        if key in FEED_ALIASES:
            keys |= name_keys(FEED_ALIASES[key])
    return frozenset(keys)


@dataclass(frozen=True)
class Pools:
    """Who could have played: per game, per (season, team) and per season, with names."""

    names: Mapping[int, frozenset[str]]
    in_game: Mapping[str, frozenset[int]]
    team_season: Mapping[tuple[int, int], frozenset[int]]
    season: Mapping[int, frozenset[int]]
    team_in_game: Mapping[tuple[str, int], int]
    minutes: Mapping[tuple[str, int], float]
    """Minutes per (game, player); 0 for a roster player who did not play."""


@dataclass(frozen=True)
class Match:
    """The answer for one (game, name)."""

    player_id: int | None
    method: str
    n_candidates: int


def exact(name: str, pool: Iterable[int], names: Mapping[int, frozenset[str]]) -> set[int]:
    """Players in ``pool`` one of whose names shares a key with ``name``."""
    keys = prop_keys(name)
    return {player for player in pool if keys & names.get(player, frozenset())}


def _words(key: str) -> tuple[str, str] | None:
    words = key.split()
    return (words[0], words[-1]) if len(words) >= 2 else None


def loose(name: str, pool: Iterable[int], names: Mapping[int, frozenset[str]]) -> set[int]:
    """Players with the same last name and first initial, or the two names swapped."""
    wanted = [words for key in prop_keys(name) if (words := _words(key))]
    found: set[int] = set()
    for player in pool:
        for key in names.get(player, frozenset()):
            theirs = _words(key)
            if theirs is None:
                continue
            for first, last in wanted:
                same_last = last == theirs[1] and first[0] == theirs[0][0]
                swapped = first == theirs[1] and last == theirs[0]
                if same_last or swapped:
                    found.add(player)
    return found


Finder = Callable[[str, Iterable[int], Mapping[int, frozenset[str]]], set[int]]


def match_name(name: str, game_id: str, season: int, teams: Sequence[int], pools: Pools) -> Match:
    """Match one book name in one game; see the module docstring for the order of the pools."""
    team_pool = frozenset().union(
        *(pools.team_season.get((season, team), frozenset()) for team in teams)
    )
    game_pool = pools.in_game.get(game_id, frozenset())
    steps: list[tuple[str, frozenset[int], Finder]] = [
        ("played_in_game", game_pool, exact),
        ("team_season", team_pool, exact),
        ("played_in_game_loose", game_pool, loose),
        ("team_season_loose", team_pool, loose),
        ("league_season", pools.season.get(season, frozenset()), exact),
    ]
    for method, pool, finder in steps:
        found = finder(name, pool, pools.names)
        if len(found) == 1:
            return Match(next(iter(found)), method, 1)
        if len(found) > 1:
            return Match(None, "ambiguous", len(found))
    return Match(None, "unmatched", 0)


class Appearance(NamedTuple):
    """A player's row in a game's box score."""

    game_id: str
    player_id: int
    player_name: str
    season: int
    team_id: int
    minutes: float


class Prop(NamedTuple):
    """One (game, book name) to match, with the game's season and team ids."""

    game_id: str
    player_name: str
    season: int
    home_id: int
    away_id: int


def build_pools(appearances: Sequence[Appearance]) -> Pools:
    """The candidate pools, player names, teams in each game and minutes."""
    names: dict[int, set[str]] = collections.defaultdict(set)
    in_game: dict[str, set[int]] = collections.defaultdict(set)
    team_season: dict[tuple[int, int], set[int]] = collections.defaultdict(set)
    season: dict[int, set[int]] = collections.defaultdict(set)
    for seen in appearances:
        names[seen.player_id] |= name_keys(seen.player_name)
        in_game[seen.game_id].add(seen.player_id)
        team_season[(seen.season, seen.team_id)].add(seen.player_id)
        season[seen.season].add(seen.player_id)
    return Pools(
        names={player: frozenset(keys) for player, keys in names.items()},
        in_game={key: frozenset(value) for key, value in in_game.items()},
        team_season={key: frozenset(value) for key, value in team_season.items()},
        season={key: frozenset(value) for key, value in season.items()},
        team_in_game={(seen.game_id, seen.player_id): seen.team_id for seen in appearances},
        minutes={(seen.game_id, seen.player_id): seen.minutes for seen in appearances},
    )


def match_prop(prop: Prop, pools: Pools) -> dict[str, object]:
    """The output row for one prop."""
    found = match_name(
        prop.player_name, prop.game_id, prop.season, [prop.home_id, prop.away_id], pools
    )
    player = found.player_id
    key = (prop.game_id, player) if player is not None else None
    return {
        "game_id": prop.game_id,
        "player_name": prop.player_name,
        "season": prop.season,
        "player_id": player,
        "team_id": pools.team_in_game.get(key) if key else None,
        "match_method": found.method,
        "n_candidates": found.n_candidates,
        "played_in_game": (pools.minutes.get(key, 0.0) > 0) if key else None,
    }


def match_all(props: Iterable[Prop], pools: Pools) -> pd.DataFrame:
    """One typed output row per prop."""
    frame = pd.DataFrame([match_prop(prop, pools) for prop in props], columns=list(OUTPUT_COLUMNS))
    for column in ("player_id", "team_id"):
        frame[column] = frame[column].astype("Int64")
    frame["played_in_game"] = frame["played_in_game"].astype("boolean")
    return frame


PROPS_SQL: Final[str] = f"""
    SELECT DISTINCT p.game_id, p.player_name, g.season, g.home_team_id, g.away_team_id
    FROM {PRICES_TABLE} p
    JOIN silver.games g USING (game_id)
    ORDER BY p.game_id, p.player_name
"""
APPEARANCES_SQL: Final[str] = """
    SELECT DISTINCT game_id, player_id, player_name, season, team_id, coalesce("min", 0)
    FROM bronze.nba_player_game_log
    WHERE season >= ?
"""


def load_props_and_pools(connection: duckdb.DuckDBPyConnection) -> tuple[list[Prop], Pools]:
    """The props to match and the candidate pools.

    Raises:
        RuntimeError: If a priced game is missing from ``silver.games``.
    """
    props = [Prop(*row) for row in connection.execute(PROPS_SQL).fetchall()]
    priced = connection.execute(f"SELECT count(DISTINCT game_id) FROM {PRICES_TABLE}").fetchone()
    games = len({prop.game_id for prop in props})
    if priced is None or int(priced[0]) != games:
        raise RuntimeError(
            f"{int(priced[0]) if priced else 0} priced games, {games} in silver.games"
        )
    first = min(prop.season for prop in props)
    appearances = [
        Appearance(*row) for row in connection.execute(APPEARANCES_SQL, [first]).fetchall()
    ]
    return props, build_pools(appearances)


def build(connection: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    """Match every prop name and write the players table. Returns the matches."""
    props, pools = load_props_and_pools(connection)
    matches = match_all(props, pools)
    connection.register("_prop_players", matches)
    try:
        materialize_table(
            connection, PLAYERS_BUILD, "SELECT * FROM _prop_players ORDER BY game_id, player_name"
        )
    finally:
        connection.unregister("_prop_players")
    return matches


def main(argv: Sequence[str] | None = None) -> int:
    """Rebuild ``silver.odds_api_player_prop_players`` and log how each name was matched."""
    del argv
    with connect() as connection:
        matches = build(connection)
    for method, count in matches["match_method"].value_counts().items():
        logger.info("%-24s %6d", method, count)
    matched = int(matches["player_id"].notna().sum())
    logger.info("matched %d of %d (game, name) pairs", matched, len(matches))
    return 0


if __name__ == "__main__":
    sys.exit(main())
