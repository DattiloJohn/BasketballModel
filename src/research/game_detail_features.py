"""Features from the per-game detail: shots, officials, attendance, TV, halves and starters.

200-ideas report ideas 20, 21, 63, 64, 67, 69, 70, 122, 126, 140, 142, 146 and 147, on the frames
of :mod:`src.nba.game_detail_parse` and :mod:`src.features.stints`. Some functions return a game's
own values (:func:`zone_profile`, :func:`expected_efg`, :func:`long_miss_rate`,
:func:`attendance_share`'s numerator, :func:`half_margins`, :func:`national_tv`): lag those with
:func:`pre_game`, which reads only a team's earlier games, before using them as inputs
(national TV is scheduled before tip-off and needs no lag). The officials', arena and coach
records and :func:`start_share` already read earlier games only.

* **63, 64** :func:`shot_zone`, :func:`zone_profile`, :func:`league_zone_values` and
  :func:`expected_efg`: shot zones taken and allowed, and the eFG% they are worth.
* **140** :func:`long_miss_rate`: the share of a team's shots that become long rebounds.
* **142** :func:`zone_matchup`: a player's zones × what the opponent allows there.
* **69** :func:`official_tendencies` and :func:`crew_features`: each official's home-win,
  foul and pace record before the date, shrunk; a crew is their mean.
* **126, 146, 147** :func:`foul_trouble_risk`, :func:`free_throw_drawing` and
  :func:`projected_possessions`.
* **20, 70** :func:`attendance_share` and :func:`arena_home_edge`.
* **21** :func:`national_tv`. **67** :func:`half_margins`. **122** :func:`start_share`.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Final

import numpy as np
import pandas as pd

ZONES: Final[tuple[str, ...]] = (
    "rim",
    "short_mid",
    "long_mid",
    "corner_three",
    "above_break_three",
)
CORNER_Y: Final[int] = 92
"""Legacy y (tenths of a foot from the basket) below which a three is a corner three."""


def pre_game(
    frame: pd.DataFrame, column: str, key: str = "team_id", window: int = 20
) -> pd.Series[float]:
    """The mean of ``column`` over ``key``'s previous ``window`` games (by date, then game id).

    The game itself never enters (``shift(1)``); NaN until a team has played.
    """
    ordered = frame.sort_values(["game_date", "game_id"])
    values = ordered.groupby(key)[column].transform(
        lambda s: s.shift(1).rolling(window, min_periods=1).mean()
    )
    return values.reindex(frame.index)


# ---------------------------------------------------------------- 63, 64, 140, 142: shots
def shot_zone(shots: pd.DataFrame) -> pd.Series[str]:
    """Idea 64: each field-goal attempt's zone from its value, distance and legacy y.

    A shot with x, y and distance all 0 has no recorded location (the feed fills missing
    coordinates with 0: 4.6% of twos from 2020 on, 0.016% before, no threes; a corner three with
    distance 0 still has its x of about ±229): its zone is missing and the zone profiles leave it
    out.
    """
    three = shots["shot_value"] == 3
    distance = shots["shot_distance"]
    unlocated = (distance == 0) & (shots["y"] == 0) & (shots["x"] == 0)
    zone = np.select(
        [three & (shots["y"] <= CORNER_Y), three, distance <= 3, distance <= 13],
        ["corner_three", "above_break_three", "rim", "short_mid"],
        "long_mid",
    )
    return pd.Series(zone, index=shots.index).mask(unlocated)


def _with_defence(shots: pd.DataFrame) -> pd.DataFrame:
    """Adds ``defence_id``: the other team in the game."""
    teams = shots[shots["team_id"] != 0].groupby("game_id")["team_id"].unique()
    pairs = {g: list(t) for g, t in teams.items()}
    other = [
        next((t for t in pairs.get(g, []) if t != team), 0)
        for g, team in zip(shots["game_id"], shots["team_id"], strict=True)
    ]
    return shots.assign(defence_id=np.array(other, dtype=np.int64))


def zone_profile(pbp: pd.DataFrame, side: str = "team_id") -> pd.DataFrame:
    """Idea 64: each zone's attempts, makes and share of attempts per game and team.

    ``side="team_id"`` counts a team's own shots (offence); ``"defence_id"`` the shots it allowed.
    """
    shots = _with_defence(pbp[pbp["is_field_goal"] == 1]).assign(zone=lambda f: shot_zone(f))
    keys = ["game_id", side]
    attempts = shots.pivot_table(index=keys, columns="zone", values="shot_made", aggfunc="size",
                                 fill_value=0).reindex(columns=list(ZONES), fill_value=0)  # fmt: skip
    makes = shots.pivot_table(index=keys, columns="zone", values="shot_made", aggfunc="sum",
                              fill_value=0).reindex(columns=list(ZONES), fill_value=0)  # fmt: skip
    share = attempts.div(attempts.sum(axis=1), axis=0)
    out = pd.concat(
        [attempts.add_suffix("_fga"), makes.add_suffix("_fgm"), share.add_suffix("_share")], axis=1
    )
    return out.reset_index().rename(columns={side: "team_id"})


def league_zone_values(profile: pd.DataFrame) -> pd.Series[float]:
    """Idea 63: the league's eFG% in each zone (pass earlier games only)."""
    values: dict[str, float] = {}
    for zone in ZONES:
        weight = 1.5 if zone.endswith("three") else 1.0
        attempts = float(profile[f"{zone}_fga"].sum())
        values[zone] = weight * float(profile[f"{zone}_fgm"].sum()) / max(attempts, 1.0)
    out: pd.Series[float] = pd.Series(values)
    return out


def expected_efg(profile: pd.DataFrame, values: pd.Series[float]) -> pd.Series[float]:
    """Idea 63: Σ zone share × the zone's league eFG%, per row of :func:`zone_profile`."""
    shares = profile[[f"{z}_share" for z in ZONES]].to_numpy(dtype=float)
    weights = values.reindex(list(ZONES)).to_numpy(dtype=float)
    out: pd.Series[float] = pd.Series(shares @ weights, index=profile.index)
    return out


def long_miss_rate(profile: pd.DataFrame) -> pd.Series[float]:
    """Idea 140: misses from three and long mid-range per field-goal attempt (long rebounds)."""
    long_zones = ("long_mid", "corner_three", "above_break_three")
    misses = sum(profile[f"{z}_fga"] - profile[f"{z}_fgm"] for z in long_zones)
    attempts = profile[[f"{z}_fga" for z in ZONES]].sum(axis=1)
    return pd.Series(misses / attempts.where(attempts > 0), index=profile.index)


def zone_matchup(player_share: pd.Series[float], allowed_fg: pd.Series[float],
                 league_fg: pd.Series[float]) -> float:  # fmt: skip
    """Idea 142: Σ his share of shots in a zone × (opponent FG% allowed there − league FG%).

    All three are indexed by zone and come from earlier games; positive means his shots come
    where this defence is weak.
    """
    gap = allowed_fg.reindex(list(ZONES)) - league_fg.reindex(list(ZONES))
    return float((player_share.reindex(list(ZONES)).fillna(0) * gap.fillna(0)).sum())


# ---------------------------------------------------------------- 69: officials
OFFICIAL_SHRINK: Final[float] = 100.0
"""Games of prior (at the league mean) in each official's tendencies."""


def official_tendencies(
    history: pd.DataFrame, before: pd.Timestamp | str, shrink: float = OFFICIAL_SHRINK
) -> pd.DataFrame:
    """Idea 69: each official's games before ``before`` and his shrunk deviations from the mean.

    ``history``: one row per (game, official) with ``game_date``, ``home_win``, ``expected``
    (the pre-game home-win probability), ``fouls`` and ``possessions``. Returns per official:
    ``games``, ``home_edge`` (home wins above expectation), ``fouls_above`` and ``pace_above``.
    """
    part = history[pd.to_datetime(history["game_date"]) < pd.Timestamp(before)]
    league_fouls, league_pace = part["fouls"].mean(), part["possessions"].mean()
    frame = part.assign(
        residual=part["home_win"] - part["expected"],
        fouls_dev=part["fouls"] - league_fouls,
        pace_dev=part["possessions"] - league_pace,
    )
    sums = frame.groupby("official_id")[["residual", "fouls_dev", "pace_dev"]].sum()
    games = frame.groupby("official_id").size()
    return pd.DataFrame(
        {"games": games, "home_edge": sums["residual"] / (games + shrink),
         "fouls_above": sums["fouls_dev"] / (games + shrink),
         "pace_above": sums["pace_dev"] / (games + shrink)}
    ).reset_index()  # fmt: skip


def crew_features(crews: pd.DataFrame, tendencies: pd.DataFrame) -> pd.DataFrame:
    """Idea 69: per game, the crew's mean tendencies (an unseen official counts 0)."""
    joined = crews.merge(tendencies, on="official_id", how="left").fillna(
        {"home_edge": 0.0, "fouls_above": 0.0, "pace_above": 0.0}
    )
    out: pd.DataFrame = joined.groupby("game_id", as_index=False)[
        ["home_edge", "fouls_above", "pace_above"]
    ].mean()
    return out.rename(columns=lambda c: c if c == "game_id" else f"crew_{c}")


def foul_trouble_risk(pf_per_minute: float, opp_fta_rate: float, league_fta_rate: float,
                      crew_fouls_above: float, league_fouls: float) -> float:  # fmt: skip
    """Idea 126: his fouls per minute scaled by the opponent's free-throw drawing and the crew."""
    return pf_per_minute * (opp_fta_rate / league_fta_rate) * (1 + crew_fouls_above / league_fouls)


def free_throw_drawing(fta_rate: float, opp_fouls_rate: float, league_fouls_rate: float,
                       crew_fouls_above: float, league_fouls: float) -> float:  # fmt: skip
    """Idea 146: his free-throw rate scaled by the opponent's fouling and the crew's whistle."""
    return fta_rate * (opp_fouls_rate / league_fouls_rate) * (1 + crew_fouls_above / league_fouls)


def projected_possessions(home_pace: float, away_pace: float, league_pace: float,
                          crew_pace_above: float = 0.0) -> float:  # fmt: skip
    """Idea 147: the game's possessions, home pace × away pace / league pace, plus the crew's."""
    return home_pace * away_pace / league_pace + crew_pace_above


# ---------------------------------------------------------------- 20, 70: attendance, arenas
def attendance_share(summary: pd.DataFrame) -> pd.Series[float]:
    """Idea 20: attendance / the arena's capacity, capacity = the most it held in earlier games.

    ``summary``: ``game_id``, ``game_date``, ``arena_id``, ``attendance``. NaN at an arena's
    first game and when attendance is missing or 0 (the bubble, empty arenas count as 0 when
    the arena has a capacity).
    """
    ordered = summary.sort_values(["game_date", "game_id"])
    capacity = ordered.groupby("arena_id")["attendance"].transform(lambda s: s.shift(1).cummax())
    share = ordered["attendance"] / capacity.where(capacity > 0)
    return share.reindex(summary.index)


ARENA_SHRINK: Final[float] = 200.0


def arena_home_edge(games: pd.DataFrame, shrink: float = ARENA_SHRINK) -> pd.Series[float]:
    """Idea 70: the arena's home wins above expectation in earlier games, shrunk toward 0.

    ``games``: ``game_id``, ``game_date``, ``arena_id``, ``home_win``, ``expected``.
    """
    ordered = games.sort_values(["game_date", "game_id"])
    residual = ordered["home_win"] - ordered["expected"]
    grouped = residual.groupby(ordered["arena_id"])
    total = grouped.transform(lambda s: s.shift(1).cumsum()).fillna(0.0)
    count = grouped.cumcount()
    denominator = (count + shrink).where(count + shrink > 0)
    return (total / denominator).fillna(0.0).reindex(games.index)


# ---------------------------------------------------------------- 21, 67, 122
def national_tv(summary: pd.DataFrame) -> pd.Series[int]:
    """Idea 21: 1 when a national TV broadcaster carried the game (scheduled before tip-off)."""
    return (summary["national_tv"].fillna("") != "").astype(int)


def half_margins(periods: pd.DataFrame) -> pd.DataFrame:
    """Idea 67: per team-game, first-half and second-half (with overtime) point margins."""
    totals = (
        periods.groupby(["game_id", "team_id", periods["period"] > 2])["points"]
        .sum()
        .unstack(fill_value=0)
    )
    totals.columns = ["first_half", "second_half"]
    totals = totals.reset_index()
    game_sum = totals.groupby("game_id")[["first_half", "second_half"]].transform("sum")
    return totals.assign(
        first_half_margin=2 * totals["first_half"] - game_sum["first_half"],
        second_half_margin=2 * totals["second_half"] - game_sum["second_half"],
    )[["game_id", "team_id", "first_half_margin", "second_half_margin"]]


def start_share(
    appearances: pd.DataFrame, starters: pd.DataFrame, window: int = 10
) -> pd.Series[float]:
    """Idea 122: the share of his previous ``window`` appearances he started (before tonight).

    ``appearances``: ``player_id``, ``game_id``, ``game_date``; ``starters``: ``game_id``,
    ``player_id`` (:func:`src.features.stints.starters`).
    """
    started = pd.MultiIndex.from_frame(starters[["game_id", "player_id"]])
    flags = pd.MultiIndex.from_frame(appearances[["game_id", "player_id"]]).isin(started)
    frame = appearances.assign(started=flags.astype(float))
    return pre_game(frame, "started", key="player_id", window=window)


def keep_columns(frame: pd.DataFrame, columns: Sequence[str]) -> pd.DataFrame:
    """The listed columns (a helper for callers building one table)."""
    return frame[list(columns)]
