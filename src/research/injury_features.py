"""Features from the official injury-report archive (``bronze.nba_injury_reports``).

200-ideas report ideas 46, 48, 55, 60 and 130. Every function reads a report only if it was
published before the cut-off (``as_of_utc <= tipoff_utc - hours_before``), and calibrations read
earlier games only (``before``).

* **46** :func:`latest_before` → :func:`designation_rates`: P(plays) by designation, shrunk.
* **130** :func:`expected_availability`: each rotation player's P(plays) for a game (also the
  upcoming ones: a listed player gets his designation's rate, an unlisted one the unlisted rate).
* **60** :func:`expected_availability` in place of who appeared, and :func:`flattery` (how often
  the two disagree): the input for rescoring the backtest with the report an hour before tip.
* **48** :func:`injury_class`, :func:`absence_spells` and :func:`return_effects`.
* **55** :func:`illness_clusters`.
"""

from __future__ import annotations

import re
from typing import Final

import numpy as np
import pandas as pd

NOT_LISTED: Final[str] = "Not Listed"
NOT_SUBMITTED: Final[str] = "Not Yet Submitted"
HOURS_BEFORE: Final[float] = 1.0
RATE_SHRINK: Final[float] = 20.0
KEYS: Final[list[str]] = ["game_date", "team_id", "player_id"]


def latest_before(reports: pd.DataFrame, hours_before: float = HOURS_BEFORE) -> pd.DataFrame:
    """Each (game date, team, player)'s row in the last report published by tip − ``hours_before``.

    ``reports``: ``bronze.nba_injury_reports`` rows (``as_of_utc``, ``tipoff_utc``,
    ``game_date`` as ``MM/DD/YYYY``, ``team_id``, ``player_id``, ``status``, ``reason``). Rows
    without a player id (unmatched names) are dropped.

    Which report speaks for a team: the latest one covering its game. A team missing from it has
    nobody listed (a player listed earlier and then dropped is no longer listed); a team marked
    not yet submitted in it keeps its own latest submitted report.
    """
    cut = reports["tipoff_utc"] - pd.Timedelta(hours=hours_before)
    known = reports[(reports["as_of_utc"] <= cut)].copy()
    known["game_date"] = pd.to_datetime(known["game_date"], format="%m/%d/%Y")
    game_last = known.groupby(["game_date", "matchup"])["as_of_utc"].transform("max")
    in_last = known.loc[known["as_of_utc"] == game_last, ["game_date", "team_id"]]
    submitted = known[known["status"] != NOT_SUBMITTED]
    team_last = submitted.groupby(["game_date", "team_id"])["as_of_utc"].transform("max")
    current = submitted[submitted["as_of_utc"] == team_last].merge(
        in_last.drop_duplicates(), on=["game_date", "team_id"]
    )
    current = current[current["player_id"].notna()]
    current = current.astype({"player_id": "int64", "team_id": "int64"})
    return current.drop_duplicates(KEYS, keep="last")[[*KEYS, "status", "reason", "as_of_utc"]]


def _with_status(appearances: pd.DataFrame, latest: pd.DataFrame) -> pd.DataFrame:
    """Rotation rows (``game_date``, ``team_id``, ``player_id``, ``appeared``) with the status."""
    rows = appearances.assign(game_date=pd.to_datetime(appearances["game_date"]))
    merged = rows.merge(latest[[*KEYS, "status", "reason"]], on=KEYS, how="left")
    return merged.assign(status=merged["status"].fillna(NOT_LISTED),
                         reason=merged["reason"].fillna(""))  # fmt: skip


def designation_rates(
    appearances: pd.DataFrame, latest: pd.DataFrame, before: str, shrink: float = RATE_SHRINK
) -> pd.Series[float]:
    """Idea 46: P(plays) per designation from games before ``before``, shrunk to the overall rate.

    ``appearances``: availability rotation rows with ``appeared`` (1 if he played). Includes
    :data:`NOT_LISTED`.
    """
    rows = _with_status(appearances, latest)
    rows = rows[rows["game_date"] < pd.Timestamp(before)]
    overall = float(rows["appeared"].mean())
    grouped = rows.groupby("status")["appeared"].agg(["sum", "count"])
    return (grouped["sum"] + shrink * overall) / (grouped["count"] + shrink)


def expected_availability(
    appearances: pd.DataFrame, latest: pd.DataFrame, rates: pd.Series[float]
) -> pd.DataFrame:
    """Ideas 60 and 130: each rotation player's P(plays) from his designation an hour before tip.

    ``appearances`` needs no ``appeared`` column (upcoming games): only the keys. A designation
    never seen in training gets the not-listed rate.
    """
    rows = _with_status(appearances, latest)
    fallback = float(rates.get(NOT_LISTED, 1.0))
    return rows.assign(p_plays=rows["status"].map(rates).fillna(fallback).astype(float))


def flattery(expected: pd.DataFrame) -> pd.Series[float]:
    """Idea 60: how far the known-at-tip ``appeared`` sits from the report's P(plays).

    ``share_surprised``: rotation player-games where the report's best guess (P ≥ 0.5) was
    wrong; ``brier``: the report's Brier score on appearing.
    """
    guess = (expected["p_plays"] >= 0.5).astype(int)
    return pd.Series({
        "share_surprised": float((guess != expected["appeared"]).mean()),
        "brier": float(((expected["p_plays"] - expected["appeared"]) ** 2).mean()),
        "player_games": float(len(expected)),
    })  # fmt: skip


# ---------------------------------------------------------------- 48: injury types
INJURY_CLASSES: Final[tuple[tuple[str, str], ...]] = (
    ("g_league", r"g league"), ("concussion", r"concussion|\bhead\b"),
    ("protocols", r"health and safety|protocol|self isolat"),
    ("trade", r"trade pending"), ("suspension", r"suspen"),
    ("rest", r"\brest\b|load management|injury management|coach's decision"),
    ("personal", r"personal|not with team"),
    ("illness", r"illness;|\billness\b(?!\s*-)|sick|virus|flu|respiratory|gastro"),
    ("face", r"nasal|nose|face|eye|orbital|jaw|dental|tooth|mouth"),
    ("ankle", r"ankle"), ("knee", r"knee|acl|mcl|patell|menisc"), ("hamstring", r"hamstring"),
    ("foot", r"foot|toe|plantar|achilles|heel|mtp|metatarsal"),
    ("back", r"back|spine|lumbar|neck|cervical|tailbone|coccyx"),
    ("hip_groin", r"hip|groin|adductor|abdom|oblique"),
    ("thigh", r"thigh|quad"), ("calf", r"calf|shin|tibia|fibula|soleus|\bleg\b"),
    ("torso", r"\brib|chest|pectoral|sternum|\bside\b"),
    ("shoulder", r"shoulder|elbow|arm\b|acromioclavicular|clavicle|bicep|tricep"),
    ("hand", r"hand|wrist|finger|thumb|metacarpal|perilunate|scapho"),
)  # fmt: skip
_CLASS_PATTERNS: Final[list[tuple[str, re.Pattern[str]]]] = [
    (name, re.compile(pattern)) for name, pattern in INJURY_CLASSES
]


def injury_class(reason: str) -> str:
    """Idea 48: a report reason's class (``other`` when none matches).

    ``Injury/Illness - Left Ankle; Sprain`` → ``ankle``; ``Injury/Illness - Illness`` →
    ``illness``; the "Injury/Illness" label itself is not an illness.
    """
    text = reason.lower().replace("injury/illness", "")
    for name, pattern in _CLASS_PATTERNS:
        if pattern.search(text):
            return name
    return "other"


def absence_spells(statuses: pd.DataFrame) -> pd.DataFrame:
    """Idea 48: runs of consecutive missed games per player, with the class of the run's reasons.

    ``statuses``: one row per rotation player-game in date order (``player_id``, ``game_date``,
    ``appeared``, ``reason``). Returns ``player_id``, ``start``, ``games``, ``return_date`` (the
    next game he played; NaT if none yet) and ``injury_class`` (the most listed class in the run).
    """
    rows = statuses.sort_values(["player_id", "game_date"]).reset_index(drop=True)
    new_run = (rows["appeared"] != rows.groupby("player_id")["appeared"].shift()).cumsum()
    rows = rows.assign(run=new_run, injury_class=rows["reason"].map(injury_class))
    out = rows[rows["appeared"] == 0].groupby(["player_id", "run"]).agg(
        start=("game_date", "min"), games=("game_date", "size"),
        injury_class=("injury_class", lambda s: s[s != "other"].mode().iloc[0]
                      if (s != "other").any() else "other"),
    ).reset_index()  # fmt: skip
    first_back = rows[rows["appeared"] == 1].assign(run=lambda f: f["run"] - 1)
    back = first_back.groupby(["player_id", "run"])["game_date"].min().rename("return_date")
    return out.merge(back.reset_index(), on=["player_id", "run"], how="left").drop(columns="run")


RETURN_GAMES: Final[int] = 3
BASELINE_GAMES: Final[int] = 10
RETURN_SHRINK: Final[float] = 15.0


def return_effects(
    spells: pd.DataFrame, performance: pd.DataFrame, before: str, shrink: float = RETURN_SHRINK
) -> pd.Series[float]:
    """Idea 48: per injury class, the mean change in a rating over the first games back.

    ``performance``: ``player_id``, ``game_date``, ``rating`` (e.g. Game Score) per game played.
    A spell's change is its first :data:`RETURN_GAMES` games back minus its
    :data:`BASELINE_GAMES` before the spell; only spells whose return is before ``before``
    count. Each class's mean is shrunk toward 0 by ``shrink`` spells.
    """
    done = spells[spells["return_date"] < pd.Timestamp(before)]
    by_player = {p: f.sort_values("game_date") for p, f in performance.groupby("player_id")}
    changes: list[tuple[str, float]] = []
    for spell in done.itertuples(index=False):
        games = by_player.get(spell.player_id)
        if games is None:
            continue
        prior = games[games["game_date"] < spell.start]["rating"].tail(BASELINE_GAMES)
        after = games[games["game_date"] >= spell.return_date]["rating"].head(RETURN_GAMES)
        if len(prior) >= 3 and len(after):
            changes.append((str(spell.injury_class), float(after.mean() - prior.mean())))
    if not changes:
        return pd.Series(dtype=float)
    frame = pd.DataFrame(changes, columns=["injury_class", "change"])
    grouped = frame.groupby("injury_class")["change"].agg(["sum", "count"])
    return grouped["sum"] / (grouped["count"] + shrink)


def illness_clusters(latest: pd.DataFrame, at_least: int = 2) -> pd.DataFrame:
    """Idea 55: per (game date, team), illness listings and whether there are ``at_least``."""
    classes = latest["reason"].fillna("").map(injury_class)
    counts = (
        latest.assign(ill=classes.isin(["illness", "protocols"]).astype(int))
        .groupby(["game_date", "team_id"])["ill"].sum().rename("illness_listed").reset_index()
    )  # fmt: skip
    return counts.assign(illness_cluster=(counts["illness_listed"] >= at_least).astype(np.int64))
