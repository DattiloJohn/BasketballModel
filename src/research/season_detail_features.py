"""Features from the season-level dashboards (:mod:`src.nba.fetch_season_detail`).

200-ideas report ideas 9/158, 13/71/72/127, 22, 24 and 25/144. A dashboard is a season total,
so a feature for a game reads an earlier season's values; coaches and minutes read earlier
games.

* **9, 158** :func:`rim_protector_scores` and :func:`protector_out`.
* **13, 71** :func:`head_coaches`, :func:`coach_tenure` and :func:`coach_edge`.
* **72** :func:`coach_edge` on back-to-back games. **127** :func:`rotation_habits`.
* **22** :func:`per36` and :func:`translation_factor`: G League rates as call-up priors.
* **24** :func:`combine_profile`. **25, 144** :func:`playtype_matchup`.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Final

import numpy as np
import pandas as pd


def result_frame(payload: Mapping[str, Any], name: str | None = None) -> pd.DataFrame:
    """A ``resultSets`` (or ``resultSet``) table as a frame: the named one, else the first."""
    sets = payload.get("resultSets") or payload.get("resultSet") or []
    if isinstance(sets, dict):
        sets = [sets]
    for result in sets:
        if name is None or result.get("name") == name:
            return pd.DataFrame(result["rowSet"], columns=result["headers"])
    return pd.DataFrame()


# ---------------------------------------------------------------- 9, 158: rim protection
MIN_RIM_ATTEMPTS: Final[int] = 150


def rim_protector_scores(
    rim: pd.DataFrame, min_attempts: int = MIN_RIM_ATTEMPTS
) -> pd.Series[float]:
    """Idea 9: per defender, shots at the rim held below normal × volume (higher is better).

    ``rim``: ``LeagueDashPtDefend`` under 6 feet (``CLOSE_DEF_PERSON_ID``, ``D_FGA``,
    ``PLUSMINUS`` = FG% allowed − normal FG%). Defenders below ``min_attempts`` get no score.
    """
    kept = rim[rim["D_FGA"] >= min_attempts]
    score = -kept["PLUSMINUS"].astype(float) * kept["D_FGA"].astype(float)
    return pd.Series(score.to_numpy(), index=kept["CLOSE_DEF_PERSON_ID"].astype(int).to_numpy())


def protector_out(rows: pd.DataFrame, scores: pd.Series[float]) -> pd.DataFrame:
    """Idea 158: per team-game, whether its best rim protector (last season's score) is out.

    ``rows``: availability rotation rows (``game_id``, ``team_id``, ``player_id``,
    ``available``). A team with no scored player gets 0. Join it to the *opponent* for a
    player's prop.
    """
    scored = rows.assign(score=rows["player_id"].map(scores)).dropna(subset=["score"])
    best = scored.sort_values("score", ascending=False).groupby(["game_id", "team_id"]).head(1)
    out = (
        rows[["game_id", "team_id"]]
        .drop_duplicates()
        .merge(best[["game_id", "team_id", "available"]], on=["game_id", "team_id"], how="left")
    )
    return out.assign(protector_out=(out["available"] == 0).astype(int)).drop(columns="available")


# ---------------------------------------------------------------- 13, 71, 72, 127: coaches
def head_coaches(rosters: Mapping[tuple[int, int], Mapping[str, Any]]) -> pd.DataFrame:
    """Idea 13: (season, team) → its head coach from ``CommonTeamRoster``'s ``Coaches`` table.

    The roster's staff is the season's last, so a mid-season change shows only its successor.
    """
    rows = []
    for (season, team), payload in rosters.items():
        coaches = result_frame(payload, "Coaches")
        if coaches.empty:
            continue
        head = coaches[coaches["COACH_TYPE"].astype(str).str.lower() == "head coach"]
        for coach_id, name in zip(head["COACH_ID"], head["COACH_NAME"], strict=True):
            rows.append(
                {"season": season, "team_id": team, "coach_id": str(coach_id), "coach_name": name}
            )
    return pd.DataFrame(rows, columns=["season", "team_id", "coach_id", "coach_name"])


def coach_tenure(coaches: pd.DataFrame) -> pd.DataFrame:
    """Idea 71: earlier consecutive seasons with this team; ``new_coach`` when there are none."""
    ordered = coaches.sort_values(["team_id", "season"]).reset_index(drop=True)
    tenure = []
    for _, part in ordered.groupby("team_id", sort=False):
        run, previous_coach, previous_season = 0, None, None
        for coach, season in zip(part["coach_id"], part["season"], strict=True):
            same = coach == previous_coach and previous_season == season - 1
            run = run + 1 if same else 0
            tenure.append(run)
            previous_coach, previous_season = coach, season
    out = ordered.assign(tenure=np.array(tenure, dtype=np.int64))
    return out.assign(new_coach=(out["tenure"] == 0).astype(int))


COACH_SHRINK: Final[float] = 82.0


def coach_edge(games: pd.DataFrame, shrink: float = COACH_SHRINK) -> pd.Series[float]:
    """Ideas 71 and 72: the coach's wins above expectation in his earlier games, shrunk.

    ``games``: one row per team-game with ``coach_id``, ``game_date``, ``game_id``, ``won`` and
    ``expected`` (the pre-game win probability). Pass only back-to-back games for idea 72.
    """
    ordered = games.sort_values(["game_date", "game_id"])
    residual = (ordered["won"] - ordered["expected"]).groupby(ordered["coach_id"])
    total = residual.transform(lambda s: s.shift(1).cumsum()).fillna(0.0)
    count = residual.cumcount()
    return (total / (count + shrink)).reindex(games.index)


ROTATION_MINUTES: Final[float] = 10.0


def rotation_habits(appearances: pd.DataFrame) -> pd.DataFrame:
    """Idea 127: per coach-game, depth and starters' share of minutes, then their earlier means.

    ``appearances``: ``coach_id``, ``game_id``, ``game_date``, ``team_id``, ``player_id``,
    ``minutes``. Depth counts players with at least :data:`ROTATION_MINUTES`; the top five by
    minutes stand for the starters. The features (``depth_before``, ``top5_share_before``) read
    the coach's earlier games only.
    """

    def per_game(part: pd.DataFrame) -> pd.Series[float]:
        minutes = np.sort(part["minutes"].to_numpy(dtype=float))[::-1]
        return pd.Series({"depth": float((minutes >= ROTATION_MINUTES).sum()),
                          "top5_share": float(minutes[:5].sum() / max(minutes.sum(), 1e-9))})  # fmt: skip

    keys = ["coach_id", "game_id", "game_date", "team_id"]
    games = appearances.groupby(keys).apply(per_game, include_groups=False).reset_index()
    games = games.sort_values(["game_date", "game_id"])
    for column in ("depth", "top5_share"):
        games[f"{column}_before"] = games.groupby("coach_id")[column].transform(
            lambda s: s.shift(1).expanding().mean()
        )
    return games


# ---------------------------------------------------------------- 22: G League priors
def per36(logs: pd.DataFrame, stats: tuple[str, ...] = ("PTS", "REB", "AST")) -> pd.DataFrame:
    """Idea 22: each player's season per-36 rates from game logs (``PLAYER_ID``, ``MIN``)."""
    totals = logs.groupby("PLAYER_ID")[["MIN", *stats]].sum()
    rates = totals[list(stats)].div(totals["MIN"].where(totals["MIN"] > 0), axis=0) * 36
    return rates.add_suffix("_per36").assign(minutes=totals["MIN"]).reset_index()


def translation_factor(
    gleague: pd.DataFrame, nba: pd.DataFrame, stat: str, min_minutes: float = 200
) -> float:
    """Idea 22: NBA rate / G League rate for players with enough minutes in both (earlier seasons).

    Multiply a call-up's G League rate by it for his prior; a minutes-weighted ratio of means.
    """
    joined = gleague.merge(nba, on="PLAYER_ID", suffixes=("_g", "_n"))
    joined = joined[(joined["minutes_g"] >= min_minutes) & (joined["minutes_n"] >= min_minutes)]
    if joined.empty:
        return float("nan")
    weights = np.minimum(joined["minutes_g"], joined["minutes_n"])
    return float(np.average(joined[f"{stat}_per36_n"], weights=weights)
                 / np.average(joined[f"{stat}_per36_g"], weights=weights))  # fmt: skip


# ---------------------------------------------------------------- 24: combine
def combine_profile(anthro: pd.DataFrame) -> pd.DataFrame:
    """Idea 24: wingspan minus height and standing reach (inches), per player."""
    height = anthro["HEIGHT_WO_SHOES"].astype(float)
    return pd.DataFrame(
        {"player_id": anthro["PLAYER_ID"].astype(int),
         "wingspan_plus": anthro["WINGSPAN"].astype(float) - height,
         "standing_reach": anthro["STANDING_REACH"].astype(float)}
    )  # fmt: skip


# ---------------------------------------------------------------- 25, 144: play types
def playtype_matchup(player_mix: pd.Series[float], opponent_ppp: pd.Series[float],
                     league_ppp: pd.Series[float]) -> float:  # fmt: skip
    """Idea 144: Σ his share of possessions by play type × (opponent PPP allowed − league PPP).

    All indexed by play type and from the previous season; positive means his play types are
    the ones this defence allows.
    """
    types = player_mix.index
    gap = opponent_ppp.reindex(types) - league_ppp.reindex(types)
    return float((player_mix * gap.fillna(0.0)).sum())
