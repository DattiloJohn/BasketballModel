"""FiveThirtyEight's RAPTOR as a benchmark for our own player ratings (200-ideas idea 16).

The CSVs come from github.com/fivethirtyeight/data (``nba-raptor``), saved as published in
``data/raw/raptor/``: ``modern_RAPTOR_by_player.csv`` (2013-14 to 2021-22, tracking era) and
``historical_RAPTOR_by_player.csv`` (to 2021-22; before 2013-14 a box score + plus-minus blend).
RAPTOR names a season by its end year and players by Basketball-Reference ids; here a season is
its start year (README §6) and players get NBA ids by name.

A season's RAPTOR is computed from the whole season, so it is never an input: it is the yardstick
:func:`rating_agreement` holds our ratings against (same season, and next season for how well a
rating predicts).
"""

from __future__ import annotations

from pathlib import Path
from typing import Final

import numpy as np
import numpy.typing as npt
import pandas as pd

from src.espn.injury_report import normalize_name

RAW_ROOT: Final[Path] = Path("data/raw/raptor")
MODERN: Final[str] = "modern_RAPTOR_by_player.csv"
HISTORICAL: Final[str] = "historical_RAPTOR_by_player.csv"
FIRST_MODERN_SEASON: Final[int] = 2013
COLUMNS: Final[tuple[str, ...]] = (
    "raptor_offense", "raptor_defense", "raptor_total", "war_total", "mp", "poss",
)  # fmt: skip


def load_raptor(root: Path = RAW_ROOT, first_season: int = 2010) -> pd.DataFrame:
    """Per player-season RAPTOR from ``first_season`` (start year): modern where it exists."""
    modern = pd.read_csv(root / MODERN)
    historical = pd.read_csv(root / HISTORICAL)
    historical = historical[historical["season"] - 1 < FIRST_MODERN_SEASON]
    frame = pd.concat([historical, modern], ignore_index=True)
    frame = frame.assign(season=frame["season"] - 1, bbref_id=frame["player_id"])
    frame = frame[frame["season"] >= first_season]
    return frame[["player_name", "bbref_id", "season", *COLUMNS]].reset_index(drop=True)


def match_nba_ids(raptor: pd.DataFrame, players: pd.DataFrame) -> pd.DataFrame:
    """Add ``player_id`` (NBA): by normalised name within the season, then across seasons.

    ``players``: ``player_id``, ``player_name``, ``season`` (e.g. from the player game log). A
    name shared by two NBA players in the same season stays unmatched.
    """
    keyed = players.assign(key=players["player_name"].map(normalize_name))
    keyed = keyed.drop_duplicates(["key", "season", "player_id"])
    in_season = keyed.groupby(["key", "season"])["player_id"].agg(list).to_dict()
    anywhere = keyed.drop_duplicates(["key", "player_id"]).groupby("key")["player_id"].agg(list)
    ids = []
    for name, season in zip(raptor["player_name"], raptor["season"], strict=True):
        key = normalize_name(str(name))
        found = in_season.get((key, season)) or anywhere.get(key, [])
        ids.append(found[0] if len(found) == 1 else None)
    return raptor.assign(player_id=pd.array(ids, dtype="Int64"))


def _weighted_corr(
    x: npt.NDArray[np.float64], y: npt.NDArray[np.float64], w: npt.NDArray[np.float64]
) -> float:
    mx, my = np.average(x, weights=w), np.average(y, weights=w)
    cov = np.average((x - mx) * (y - my), weights=w)
    return float(cov / np.sqrt(np.average((x - mx) ** 2, weights=w)
                               * np.average((y - my) ** 2, weights=w)))  # fmt: skip


def rating_agreement(
    ours: pd.DataFrame, raptor: pd.DataFrame, rating: str, lead: int = 0, min_minutes: float = 500
) -> pd.DataFrame:
    """Per season, how our ``rating`` lines up with RAPTOR ``lead`` seasons later.

    ``ours``: ``player_id``, ``season`` and ``rating`` (e.g. the rating as of the season's end,
    or as of opening night with ``lead=0`` for a prior). Players need ``min_minutes`` of RAPTOR
    minutes. Returns ``players``, ``pearson``, ``spearman`` and the minutes-weighted correlation.
    """
    target = raptor.dropna(subset=["player_id"]).assign(season=raptor["season"] - lead)
    target = target[target["mp"] >= min_minutes].astype({"player_id": "int64"})
    joined = ours.merge(target, on=["player_id", "season"]).dropna(subset=[rating])
    rows = []
    for season, part in joined.groupby("season"):
        if len(part) < 3:
            continue
        x, y = part[rating].to_numpy(float), part["raptor_total"].to_numpy(float)
        rows.append({
            "season": season, "players": len(part), "pearson": float(np.corrcoef(x, y)[0, 1]),
            "spearman": float(part[rating].rank().corr(part["raptor_total"].rank())),
            "weighted": _weighted_corr(x, y, part["mp"].to_numpy(float)),
        })  # fmt: skip
    return pd.DataFrame(rows, columns=["season", "players", "pearson", "spearman", "weighted"])
