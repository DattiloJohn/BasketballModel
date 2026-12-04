"""Frames from the saved per-game responses of :mod:`src.nba.fetch_game_detail` (pure).

Game time is kept as ``elapsed``: tenths of a second since tip-off, with 12-minute quarters
(7,200 tenths) and 5-minute overtimes (3,000), the unit ``GameRotation`` already uses.
"""

from __future__ import annotations

import re
from typing import Any, Final

import numpy as np
import pandas as pd

from src.nba.stats_api import TEAM_ID_RANGE

QUARTER_TENTHS: Final[int] = 7200
OVERTIME_TENTHS: Final[int] = 3000
REGULATION_TENTHS: Final[int] = 4 * QUARTER_TENTHS
_CLOCK = re.compile(r"PT(?:(\d+)M)?([\d.]+)S")


def clock_seconds(clock: str) -> float:
    """Seconds left in the period from an ISO clock (``PT11M36.00S``); 0 when blank."""
    match = _CLOCK.fullmatch(clock or "")
    if match is None:
        return 0.0
    return 60.0 * float(match.group(1) or 0) + float(match.group(2))


def period_start(period: int) -> int:
    """Elapsed tenths at the start of ``period`` (1-4 quarters, 5+ overtimes)."""
    if period <= 4:
        return (period - 1) * QUARTER_TENTHS
    return REGULATION_TENTHS + (period - 5) * OVERTIME_TENTHS


def period_length(period: int) -> int:
    """Tenths in ``period``."""
    return QUARTER_TENTHS if period <= 4 else OVERTIME_TENTHS


def elapsed_tenths(period: int, clock: str) -> int:
    """Tenths since tip-off of an action at ``clock`` in ``period``."""
    left = round(10 * clock_seconds(clock))
    return period_start(period) + period_length(period) - left


PBP_COLUMNS: Final[tuple[str, ...]] = (
    "game_id", "seq", "action_number", "period", "elapsed", "team_id", "player_id", "player_name",
    "player_name_i", "action_type", "sub_type", "description", "home_score", "away_score", "is_field_goal",
    "shot_value", "shot_made", "x", "y", "shot_distance",
)  # fmt: skip


def pbp_frame(payload: dict[str, Any], game_id: str) -> pd.DataFrame:
    """One row per action, in the order given, scores forward-filled from 0.

    Plays without a score carry a blank (or, in older seasons, 0-0); both are filled from the
    last score.

    ``x`` and ``y`` are the legacy shot coordinates (tenths of a foot from the basket); a
    missed free throw's description starts with ``MISS``. ``player_name`` is the surname
    (``O'Neal``); ``player_name_i`` the name descriptions use when a surname is shared or a
    player goes by one name (``S. O'Neal``, ``Nene``).
    """
    actions = payload.get("game", {}).get("actions", [])
    if not actions:
        return pd.DataFrame(columns=list(PBP_COLUMNS))
    raw = pd.DataFrame(actions)
    scores = raw[["scoreHome", "scoreAway"]].apply(pd.to_numeric, errors="coerce").astype(float)
    # older seasons put 0-0 (not blanks) on plays without a score; 0-0 is real only before any
    scores = scores.where((scores["scoreHome"] > 0) | (scores["scoreAway"] > 0)).ffill().fillna(0)
    frame = pd.DataFrame(
        {"game_id": game_id, "seq": np.arange(len(raw)),
         "action_number": raw["actionNumber"].astype(int), "period": raw["period"].astype(int),
         "elapsed": [elapsed_tenths(int(p), str(c)) for p, c in zip(raw["period"], raw["clock"],
                                                                     strict=True)],
         "team_id": raw["teamId"].fillna(0).astype(int),
         "player_id": raw["personId"].fillna(0).astype(int),
         "player_name": _text(raw, "playerName"), "player_name_i": _text(raw, "playerNameI"),
         "action_type": raw["actionType"].astype(str), "sub_type": raw["subType"].astype(str),
         "description": raw["description"].astype(str),
         "home_score": scores["scoreHome"].astype(int), "away_score": scores["scoreAway"].astype(int),
         "is_field_goal": raw["isFieldGoal"].fillna(0).astype(int),
         "shot_value": raw["shotValue"].fillna(0).astype(int),
         "shot_made": (raw["shotResult"] == "Made").astype(int),
         "x": raw["xLegacy"].fillna(0).astype(int), "y": raw["yLegacy"].fillna(0).astype(int),
         "shot_distance": raw["shotDistance"].fillna(0).astype(int)}
    )  # fmt: skip
    return _without_duplicate_free_throws(_team_turnovers(frame))


def _text(raw: pd.DataFrame, column: str) -> pd.Series[str]:
    """A text column of the actions, blank where missing (and when the feed lacks it)."""
    values = raw[column] if column in raw else pd.Series("", index=raw.index)
    return values.fillna("").astype(str)


def _team_turnovers(frame: pd.DataFrame) -> pd.DataFrame:
    """Give team turnovers (shot clock, 8 seconds...) their team.

    They carry the team's id as the player and team id 0; left so, they belong to no side and a
    team-game's turnovers come out 0.66 short of the box score.
    """
    team_turnover = (
        (frame["action_type"] == "Turnover") & (frame["team_id"] == 0)
        & frame["player_id"].between(*TEAM_ID_RANGE)
    )  # fmt: skip
    frame.loc[team_turnover, "team_id"] = frame.loc[team_turnover, "player_id"]
    frame.loc[team_turnover, "player_id"] = 0
    return frame


_FREE_THROW_NUMBER = r"(Free Throw (?:\d of \d|Technical|Flagrant \d of \d))"


def _without_duplicate_free_throws(frame: pd.DataFrame) -> pd.DataFrame:
    """Drop a blank free-throw row (no shooter's name) that the same shot's real row follows.

    A blank ``Free Throw 2 of 2`` is usually the feed's miss, but now and then it repeats the
    next row (``Anthony Free Throw 2 of 2 (35 PTS)``) and would count an attempt twice.
    """
    shot = frame["description"].str.extract(_FREE_THROW_NUMBER, expand=False)
    free_throw = frame["action_type"] == "Free Throw"
    blank = free_throw & frame["description"].str.startswith("Free Throw")
    following = frame[free_throw]
    next_shot = shot[free_throw].shift(-1).reindex(frame.index)
    next_player = following["player_id"].shift(-1).reindex(frame.index)
    next_time = following["elapsed"].shift(-1).reindex(frame.index)
    duplicate = (
        blank & (next_shot == shot) & (next_player == frame["player_id"])
        & (next_time == frame["elapsed"])
    )  # fmt: skip
    kept = frame[~duplicate].reset_index(drop=True)
    return kept.assign(seq=np.arange(len(kept)))


ROTATION_COLUMNS: Final[tuple[str, ...]] = (
    "game_id", "team_id", "is_home", "player_id", "in_time", "out_time", "points", "pt_diff",
    "first_name", "last_name",
)  # fmt: skip


def rotation_frame(payload: dict[str, Any]) -> pd.DataFrame:
    """One row per player stint from ``GameRotation`` (times in elapsed tenths).

    Zero-length rows (in and out at the same instant, which repeat a real row) are dropped.
    ``first_name`` and ``last_name`` name the player (play descriptions abbreviate them).
    """
    parts = []
    for result in payload.get("resultSets", []):
        if not result["rowSet"]:
            continue
        rows = pd.DataFrame(result["rowSet"], columns=result["headers"])
        parts.append(
            pd.DataFrame(
                {
                    "game_id": rows["GAME_ID"].astype(str),
                    "team_id": rows["TEAM_ID"].astype(int),
                    "is_home": int(result["name"] == "HomeTeam"),
                    "player_id": rows["PERSON_ID"].astype(int),
                    "in_time": rows["IN_TIME_REAL"].astype(float).round().astype(int),
                    "out_time": rows["OUT_TIME_REAL"].astype(float).round().astype(int),
                    "points": pd.to_numeric(rows["PLAYER_PTS"], errors="coerce")
                    .fillna(0)
                    .astype(int),
                    "pt_diff": pd.to_numeric(rows["PT_DIFF"], errors="coerce").fillna(0.0),
                    "first_name": _text(rows, "PLAYER_FIRST"),
                    "last_name": _text(rows, "PLAYER_LAST"),
                }
            )
        )
    if not parts:
        return pd.DataFrame(columns=list(ROTATION_COLUMNS))
    frame = pd.concat(parts, ignore_index=True)
    frame = frame[frame["out_time"] > frame["in_time"]]  # zero-length rows repeat a real one
    return frame.sort_values(["is_home", "player_id", "in_time"]).reset_index(drop=True)


def summary_frames(payload: dict[str, Any], game_id: str) -> dict[str, pd.DataFrame]:
    """``game`` (attendance, sellout, duration, arena, national TV), ``officials`` and ``periods``.

    ``national_tv`` joins the national TV broadcasters (``NBC``, ``ESPN``, ``TNT``...); blank
    when there were none. A shell the API sends with every field null (no ``gameId``) gives no
    game row, not an attendance of 0.
    """
    summary = payload.get("boxScoreSummary") or {}
    broadcasters = summary.get("broadcasters") or {}
    national = sorted({b["broadcastDisplay"] for b in broadcasters.get("nationalBroadcasters", [])})
    arena = summary.get("arena") or {}
    game = pd.DataFrame(
        [{"game_id": game_id, "attendance": summary.get("attendance"),
          "sellout": summary.get("sellout"), "duration": summary.get("duration"),
          "arena_id": arena.get("arenaId"), "arena_name": arena.get("arenaName"),
          "national_tv": ",".join(national)}] if summary.get("gameId") else [],
        columns=["game_id", "attendance", "sellout", "duration", "arena_id", "arena_name",
                 "national_tv"],
    )  # fmt: skip
    officials = pd.DataFrame(
        [{"game_id": game_id, "official_id": int(o["personId"]), "official_name": o["name"],
          "jersey_num": o.get("jerseyNum", "")} for o in summary.get("officials") or []],
        columns=["game_id", "official_id", "official_name", "jersey_num"],
    )  # fmt: skip
    periods = [
        {"game_id": game_id, "team_id": int(team["teamId"]), "period": int(p["period"]),
         "points": int(p["score"])}
        for side in ("homeTeam", "awayTeam") if (team := summary.get(side))
        for p in team.get("periods") or []
    ]  # fmt: skip
    return {"game": game, "officials": officials,
            "periods": pd.DataFrame(periods, columns=["game_id", "team_id", "period", "points"])}  # fmt: skip
