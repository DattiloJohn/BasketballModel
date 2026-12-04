"""Stints: stretches of a game with the same ten players on the floor (200-ideas idea 1).

Built from a game's ``GameRotation`` rows (who was in, from when to when) and its play-by-play
(:mod:`src.nba.game_detail_parse`). A new stint starts at every substitution time and at every
period start. Each play is credited to the stint it happened in; a play logged at the exact time
of a substitution (free throws around a change, most often) counts for the lineup *before* it, as
the NBA's own plus-minus does (it matches the box score's plus-minus for 99.99% of player-games),
and a play after a period's ``Start of`` line counts for the new period's lineup.

Per stint and side: points, field-goal attempts, threes attempted, free throws attempted,
offensive rebounds, turnovers and the usual possession estimate FGA + 0.44 FTA − OREB + TOV.
"""

from __future__ import annotations

from typing import Final

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from src.core.config import get_logger
from src.nba.game_detail_parse import REGULATION_TENTHS, period_start
from src.nba.stats_api import TEAM_ID_RANGE

logger = get_logger(__name__)

PLAYERS_PER_SIDE: Final[int] = 5
FREE_THROW_WEIGHT: Final[float] = 0.44
SIDES: Final[tuple[str, str]] = ("home", "away")
COUNTS: Final[tuple[str, ...]] = ("pts", "fga", "fg3a", "fg3m", "fta", "ftm", "oreb", "tov")


_POINTS_TAG: Final[str] = r"\(\d+ PTS\)"
_REBOUND_COUNTER: Final[str] = r"\(Off:(\d+) Def:\d+\)"


SNAP_TENTHS: Final[int] = 15
"""How far (tenths of a second) a rotation time may sit from its substitution in the plays."""


def snap_rotation(rotation: pd.DataFrame, pbp: pd.DataFrame) -> pd.DataFrame:
    """Move each rotation time onto the play-by-play time of its substitution.

    ``GameRotation`` times carry fractions of a second (1418.9 s) where the plays' clock reads
    whole seconds (1419.0 s), so a free throw shot at the substitution's second would fall on
    the wrong side of the boundary and credit points to the wrong lineup. A time within
    :data:`SNAP_TENTHS` of a substitution (or a period's start) takes that time; a row left
    with no length is dropped.
    """
    if rotation.empty or pbp.empty:
        return rotation
    end = int(rotation["out_time"].max())
    anchors = np.unique(np.concatenate([
        pbp.loc[pbp["action_type"] == "Substitution", "elapsed"].to_numpy(dtype=np.int64),
        np.array([period_start(p) for p in range(1, 20) if period_start(p) <= end], dtype=np.int64),
    ]))  # fmt: skip
    if anchors.size == 0:
        return rotation

    def snap(times: pd.Series[int]) -> NDArray[np.int64]:
        values = times.to_numpy(dtype=np.int64)
        index = np.clip(np.searchsorted(anchors, values), 1, anchors.size - 1)
        left, right = anchors[index - 1], anchors[np.minimum(index, anchors.size - 1)]
        nearest = np.where(np.abs(values - left) <= np.abs(right - values), left, right)
        return np.where(np.abs(nearest - values) <= SNAP_TENTHS, nearest, values)

    snapped = rotation.assign(
        in_time=snap(rotation["in_time"]), out_time=snap(rotation["out_time"])
    )
    return snapped[snapped["out_time"] > snapped["in_time"]].reset_index(drop=True)


def _boundaries(rotation: pd.DataFrame) -> NDArray[np.int64]:
    end = int(rotation["out_time"].max())
    periods = [period_start(p) for p in range(1, 20) if period_start(p) < end]
    times = np.concatenate([rotation["in_time"], rotation["out_time"], periods, [end]])
    return np.unique(times.astype(np.int64))


def _lineups(
    rotation: pd.DataFrame, starts: NDArray[np.int64], ends: NDArray[np.int64]
) -> pd.DataFrame:
    """Each stint's five players per side (sorted ids; fewer or more when the data is off)."""
    out: dict[str, list[object]] = {}
    for side, is_home in (("home", 1), ("away", 0)):
        rows = rotation[rotation["is_home"] == is_home]
        on = (rows["in_time"].to_numpy()[:, None] <= starts[None, :]) & (
            rows["out_time"].to_numpy()[:, None] >= ends[None, :]
        )
        ids = rows["player_id"].to_numpy()
        players = [sorted(int(p) for p in ids[on[:, k]]) for k in range(len(starts))]
        out[f"{side}_count"] = [len(p) for p in players]
        for slot in range(PLAYERS_PER_SIDE):
            out[f"{side}_{slot + 1}"] = [p[slot] if slot < len(p) else 0 for p in players]
    return pd.DataFrame(out)


def _event_stint(pbp: pd.DataFrame, bounds: NDArray[np.int64]) -> NDArray[np.int64]:
    """The stint index of each play (stint k spans ``bounds[k]`` to ``bounds[k + 1]``).

    A play logged at a substitution's time counts for the lineup before it (as the NBA's
    plus-minus does: free throws, technical ones included, go to the lineup of the foul); a play
    after a period's ``Start of`` line counts for the new period's lineup.
    """
    elapsed = pbp["elapsed"].to_numpy()
    stint = np.searchsorted(bounds, elapsed, side="left") - 1
    start = (pbp["action_type"] == "period") & pbp["description"].str.startswith("Start of")
    first_start = pd.Series(np.where(start, pbp["seq"], np.inf)).groupby(elapsed).transform("min")
    after_start = pbp["seq"].to_numpy() > first_start.to_numpy()
    at_boundary = np.isin(elapsed, bounds)
    shifted = np.where(at_boundary & after_start, stint + 1, stint)
    return np.clip(shifted, 0, len(bounds) - 2).astype(np.int64)


def _free_throw_made(pbp: pd.DataFrame) -> pd.Series[bool]:
    """Made free throws: the description carries the shooter's points, ``(12 PTS)``.

    Not "no ``MISS`` prefix": some feeds add a blank ``Free Throw 2 of 2`` row for a miss.
    """
    made: pd.Series[bool] = (pbp["action_type"] == "Free Throw") & pbp["description"].str.contains(
        _POINTS_TAG
    )
    return made


def _offensive_rebounds(pbp: pd.DataFrame) -> NDArray[np.float64]:
    """Offensive rebounds per play, as the box score counts them.

    A player rebound's description carries his running counts, ``(Off:3 Def:5)``: it is
    the rise in his ``Off`` count (2 when the feed skipped a rebound row). Without a counter,
    it is one when his team took the last missed shot or free throw. Team rebounds never count
    (as in the box score).
    """
    rebound = (pbp["action_type"] == "Rebound") & (pbp["team_id"] != 0)
    player = rebound & (pbp["player_id"] != 0) & ~pbp["player_id"].between(*TEAM_ID_RANGE)
    counted = pbp["description"].str.extract(_REBOUND_COUNTER)[0].astype(float).where(player)
    previous = counted.groupby(pbp["player_id"]).transform(lambda s: s.ffill().shift()).fillna(0.0)
    by_counter = (counted - previous).clip(lower=0.0).where(player & counted.notna(), 0.0)
    missed = pbp["action_type"].isin(["Missed Shot", "Heave"]) | (
        (pbp["action_type"] == "Free Throw") & ~_free_throw_made(pbp)
    )
    last_miss_team = pbp["team_id"].where(missed).ffill()
    by_miss = player & counted.isna() & (pbp["team_id"] == last_miss_team)
    return np.asarray(by_counter + by_miss.astype(float), dtype=np.float64)


def play_points(pbp: pd.DataFrame) -> pd.Series[float]:
    """Points per play from the play itself: a made shot's value, one for a made free throw.

    Not the rise in the running score: from 2016-17 the feed can list a free-throw pair's
    scores swapped, or carry a stray score onto a row, and a dip and rise in the score counts
    points twice (2017-18: 14% of games off the final score; this rule: none of 6,574 games in
    five seasons, 2026-12-04).
    """
    made_shot = (pbp["is_field_goal"] == 1) & (pbp["shot_made"] == 1)
    points: pd.Series[float] = (
        pbp["shot_value"].where(made_shot, 0) + _free_throw_made(pbp).astype(int)
    ).astype(float)
    return points


def _event_counts(pbp: pd.DataFrame, home_team: int) -> pd.DataFrame:
    """Per play and side, the points scored and the box counts."""
    points = play_points(pbp)
    field_goal = pbp["is_field_goal"] == 1
    three = field_goal & (pbp["shot_value"] == 3)
    free_throw = pbp["action_type"] == "Free Throw"
    free_throw_made = _free_throw_made(pbp)
    three_made = three & (pbp["shot_made"] == 1)
    turnover = (pbp["action_type"] == "Turnover") & (pbp["team_id"] != 0)
    oreb = _offensive_rebounds(pbp)
    counts = {}
    for side in ("home", "away"):
        mine = (
            (pbp["team_id"] == home_team)
            if side == "home"
            else ((pbp["team_id"] != home_team) & (pbp["team_id"] != 0))
        )
        counts.update({
            f"{side}_pts": points * mine, f"{side}_fga": field_goal & mine, f"{side}_fg3a": three & mine,
            f"{side}_fg3m": three_made & mine, f"{side}_fta": free_throw & mine,
            f"{side}_ftm": free_throw_made & mine, f"{side}_oreb": oreb * mine,
            f"{side}_tov": turnover & mine,
        })  # fmt: skip
    return pd.DataFrame(counts).astype(float)


def game_stints(rotation: pd.DataFrame, pbp: pd.DataFrame) -> pd.DataFrame:
    """One game's stints, with lineups and per-side counts.

    Empty when either input is, when the rotation lacks a team (the NBA's feed sometimes has a
    team's rows out of order, which the parser drops), or when any stint is not five a side
    (a handful of 2010-12 rotations are broken for the whole game): such a game cannot
    reconcile.
    """
    if rotation.empty or pbp.empty or rotation["is_home"].nunique() < 2:
        return pd.DataFrame()
    rotation = snap_rotation(rotation, pbp)
    bounds = _boundaries(rotation)
    starts, ends = bounds[:-1], bounds[1:]
    home_team = int(rotation.loc[rotation["is_home"] == 1, "team_id"].iloc[0])
    away_team = int(rotation.loc[rotation["is_home"] == 0, "team_id"].iloc[0])
    counts = _event_counts(pbp, home_team).groupby(_event_stint(pbp, bounds)).sum()
    counts = counts.reindex(range(len(starts)), fill_value=0.0)
    period = np.where(
        starts < REGULATION_TENTHS, starts // 7200 + 1, 5 + (starts - REGULATION_TENTHS) // 3000
    )
    frame = pd.DataFrame(
        {"game_id": str(rotation["game_id"].iloc[0]), "stint": np.arange(len(starts)),
         "period": period, "start": starts, "end": ends, "seconds": (ends - starts) / 10.0,
         "home_team_id": home_team, "away_team_id": away_team}
    )  # fmt: skip
    frame = pd.concat(
        [frame, _lineups(rotation, starts, ends), counts.reset_index(drop=True)], axis=1
    )
    for side in SIDES:
        frame[f"{side}_poss"] = (
            frame[f"{side}_fga"] + FREE_THROW_WEIGHT * frame[f"{side}_fta"]
            - frame[f"{side}_oreb"] + frame[f"{side}_tov"]
        )  # fmt: skip
    frame = frame[frame["seconds"] > 0].reset_index(drop=True)
    five = (frame["home_count"] == PLAYERS_PER_SIDE) & (frame["away_count"] == PLAYERS_PER_SIDE)
    if not five.all():
        logger.warning("%s: %d stints not five a side; game skipped", frame["game_id"].iloc[0],
                       int((~five).sum()))  # fmt: skip
        return pd.DataFrame()
    return frame


def label_events(rotation: pd.DataFrame, pbp: pd.DataFrame) -> pd.Series[int]:
    """Each play's stint number in :func:`game_stints`' numbering (before empty stints drop)."""
    bounds = _boundaries(snap_rotation(rotation, pbp))
    stint = _event_stint(pbp, bounds)
    kept = np.cumsum(np.diff(bounds) > 0) - 1
    return pd.Series(kept[stint], index=pbp.index)


def starters(rotation: pd.DataFrame) -> pd.DataFrame:
    """Idea 2: the players in at tip-off (``in_time`` 0), one row per game, team and player."""
    first = rotation[rotation["in_time"] == 0]
    return first[["game_id", "team_id", "player_id"]].drop_duplicates().reset_index(drop=True)


def boundary_points_share(pbp: pd.DataFrame, rotation: pd.DataFrame) -> float:
    """Share of the game's points scored at the exact time of a substitution (attribution risk)."""
    if pbp.empty or rotation.empty:
        return 0.0
    points = play_points(pbp).to_numpy(dtype=float)
    at = np.isin(pbp["elapsed"], np.concatenate([rotation["in_time"], rotation["out_time"]]))
    total = float(points.sum())
    return float(points[at].sum()) / total if total else 0.0


def player_seconds(stints: pd.DataFrame) -> pd.DataFrame:
    """Each player's seconds on the floor in each game, from the stints."""
    parts = [
        stints[["game_id", f"{side}_{slot}", "seconds"]].rename(columns={f"{side}_{slot}": "player_id"})
        for side in SIDES for slot in range(1, PLAYERS_PER_SIDE + 1)
    ]  # fmt: skip
    long = pd.concat(parts, ignore_index=True)
    long = long[long["player_id"] != 0]
    seconds: pd.DataFrame = long.groupby(["game_id", "player_id"], as_index=False)[
        ["seconds"]
    ].sum()
    return seconds
