"""Features from Basketball-Reference and college pages (:mod:`src.bbref`).

200-ideas report ideas 11/56, 57, 54, 12/160, 14/81 and 23/44. Every feature for a game reads
transactions dated before the game's date, and every fitted prior reads earlier drafts only.

* **56** :func:`trade_limbo`: players a team traded away or received in the days before.
* **57** :func:`contract_types` and :func:`short_contract_share`: minutes going to two-way and
  10-day players.
* **54** :func:`suspended_games`: the team games a league suspension covers.
* **12, 160** :func:`salary_features` (salary, rank and payroll share) and
  :func:`former_team` (facing a team he played for).
* **14, 81** :func:`lottery_expected_picks` and :func:`tank_incentive` (the lottery odds a
  loss buys); :func:`owns_lottery_pick`, a proxy read from the draft that followed.
* **23, 44** :func:`college_rates` and :class:`RookiePrior` (draft slot plus final college
  season → rookie rating).
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass
from functools import cache
from typing import Final

import numpy as np
import numpy.typing as npt
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

Vector = npt.NDArray[np.float64]


# ---------------------------------------------------------------- 56: trade limbo
def trade_limbo(transactions: pd.DataFrame, games: pd.DataFrame, days: int = 3) -> pd.DataFrame:
    """Idea 56: per team-game, players traded away and received in the ``days`` before it.

    ``transactions``: :func:`src.bbref.parse_bbref.transactions` rows. ``games``: ``game_id``,
    ``game_date``, ``team_id`` and ``team`` (NBA abbreviation). A trade on the game's own date is
    not counted (it may come after tip-off).
    """
    trades = transactions[transactions["kind"] == "traded"].assign(
        date=lambda f: pd.to_datetime(f["date"])
    )
    rows = games.assign(game_date=pd.to_datetime(games["game_date"]))
    out = []
    for team, part in rows.groupby("team"):
        dates = part["game_date"].to_numpy()
        for column, name in (("from_team", "traded_away"), ("to_team", "received")):
            moved = trades.loc[trades[column] == team, "date"].to_numpy()
            counts = [int(((moved < d) & (moved >= d - np.timedelta64(days, "D"))).sum())
                      for d in dates]  # fmt: skip
            part = part.copy()
            part[name] = counts
        out.append(part)
    return pd.concat(out).sort_index() if out else rows.assign(traded_away=0, received=0)


# ---------------------------------------------------------------- 57: short contracts
def contract_types(transactions: pd.DataFrame) -> pd.DataFrame:
    """Each player's contract over time: one row per signing or conversion (date, type)."""
    signed = transactions[transactions["kind"].isin(["signed", "converted"])]
    signed = signed[signed["contract"].isin(["two_way", "ten_day", "regular"])]
    out = signed[["bbref_id", "date", "contract"]].assign(date=lambda f: pd.to_datetime(f["date"]))
    return out.sort_values(["date", "bbref_id"]).reset_index(drop=True)


def short_contract_share(expected: pd.DataFrame, contracts: pd.DataFrame) -> pd.DataFrame:
    """Idea 57: per team-game, the share of expected minutes on two-way or 10-day contracts.

    ``expected``: ``game_id``, ``game_date``, ``team_id``, ``bbref_id``, ``minutes``. A player's
    contract is his latest signing before the game's date (regular when none is on record).
    """
    rows = expected.assign(game_date=pd.to_datetime(expected["game_date"])).sort_values("game_date")
    known = contracts.rename(columns={"date": "signed_on"}).sort_values("signed_on")
    joined = pd.merge_asof(rows, known, left_on="game_date", right_on="signed_on", by="bbref_id",
                           allow_exact_matches=False)  # fmt: skip
    short = joined["contract"].isin(["two_way", "ten_day"]).astype(float)
    weighted = joined.assign(short=short * joined["minutes"])
    sums = weighted.groupby(["game_id", "team_id"])[["short", "minutes"]].sum()
    return (
        (sums["short"] / sums["minutes"].where(sums["minutes"] > 0))
        .rename("short_contract_share")
        .reset_index()
    )


# ---------------------------------------------------------------- 54: suspensions
def suspended_games(transactions: pd.DataFrame, team_games: pd.DataFrame) -> pd.DataFrame:
    """Idea 54: the (player, game) pairs a league suspension rules him out of.

    ``team_games``: ``bbref_id``, ``team_id``, ``game_id``, ``game_date``: each player's team's
    games (his team as of the suspension). A suspension of N games covers his team's next N games
    on or after the announcement date (``kind == "suspended"`` rows with ``games``).
    """
    suspensions = transactions[
        (transactions["kind"] == "suspended") & transactions["games"].notna()
    ]
    games = team_games.assign(game_date=pd.to_datetime(team_games["game_date"]))
    rows: list[dict[str, object]] = []
    starts = pd.to_datetime(suspensions["date"])
    for player, start, count in zip(suspensions["bbref_id"], starts,
                                    suspensions["games"].astype(int), strict=True):  # fmt: skip
        own = games[(games["bbref_id"] == player) & (games["game_date"] >= start)]
        first = own.sort_values("game_date").head(count)
        rows.extend({"bbref_id": player, "game_id": g, "team_id": t}
                    for g, t in zip(first["game_id"], first["team_id"], strict=True))  # fmt: skip
    return pd.DataFrame(rows, columns=["bbref_id", "game_id", "team_id"]).drop_duplicates()


# ---------------------------------------------------------------- 12, 160: salaries, old teams
def salary_features(salaries: pd.DataFrame) -> pd.DataFrame:
    """Idea 12: per player-season, salary, its rank on the team and its share of team payroll.

    ``salaries``: ``season``, ``team``, ``bbref_id``, ``salary`` (one team page each). A salary
    is fixed before the season, so it is known before every game of it.
    """
    rows = salaries.dropna(subset=["salary"])
    team = rows.groupby(["season", "team"])["salary"]
    return rows.assign(salary_rank=team.rank(ascending=False, method="min"),
                       payroll_share=rows["salary"] / team.transform("sum"))  # fmt: skip


def former_team(appearances: pd.DataFrame) -> pd.Series[int]:
    """Idea 160: whether the player faces a team he appeared for in an earlier game.

    ``appearances``: ``player_id``, ``game_date``, ``game_id``, ``team_id``, ``opponent_id``.
    """
    ordered = appearances.sort_values(["game_date", "game_id"])
    seen: dict[int, set[int]] = {}
    flags = []
    for player, team, opponent in zip(ordered["player_id"], ordered["team_id"],
                                      ordered["opponent_id"], strict=True):  # fmt: skip
        teams = seen.setdefault(int(player), set())
        flags.append(int(int(opponent) in teams))
        teams.add(int(team))
    return pd.Series(flags, index=ordered.index, dtype="int64").reindex(appearances.index)


# ---------------------------------------------------------------- 14, 81: the lottery
LOTTERY_CHANCES: Final[dict[str, tuple[int, ...]]] = {
    "2019": (140, 140, 140, 125, 105, 90, 75, 60, 45, 30, 20, 15, 10, 5),
    "1994": (250, 199, 156, 119, 88, 63, 43, 28, 17, 11, 8, 7, 6, 5),
}
"""Lottery combinations of 1,000 by rank (1 = worst record): the 2019 reform and before."""
LOTTERY_DRAWS: Final[dict[str, int]] = {"2019": 4, "1994": 3}


def lottery_era(draft_year: int) -> str:
    """The lottery rules of a draft (the June after the season)."""
    return "2019" if draft_year >= 2019 else "1994"


@cache
def lottery_expected_picks(era: str) -> tuple[float, ...]:
    """Idea 14: each lottery rank's expected pick, from the exact draw probabilities."""
    chances = np.array(LOTTERY_CHANCES[era], dtype=float)
    draws, teams = LOTTERY_DRAWS[era], len(chances)
    expected = np.zeros(teams)
    for order in itertools.permutations(range(teams), draws):
        probability, left = 1.0, chances.sum()
        for team in order:
            probability *= chances[team] / left
            left -= chances[team]
        rest = [t for t in range(teams) if t not in order]
        for pick, team in enumerate([*order, *rest], start=1):
            expected[team] += probability * pick
    return tuple(float(x) for x in expected)


def tank_incentive(rank: int, era: str) -> float:
    """Idea 81: picks gained in expectation by falling one place (rank 1 = worst; 0 above 14)."""
    picks = lottery_expected_picks(era)
    if not 2 <= rank <= len(picks):
        return 0.0
    return picks[rank - 1] - picks[rank - 2]


def owns_lottery_pick(draft: pd.DataFrame, lottery_teams: list[str]) -> dict[str, bool]:
    """Idea 81 proxy: whether each lottery team made a lottery pick in the draft that followed.

    Read from the draft, this sees protections resolved by the lottery, so it is a research
    label for sizing the effect, not a pre-game input (a time-safe flag needs the trade terms).
    """
    picked = set(draft.loc[draft["pick"] <= len(lottery_teams), "team"])
    return {team: team in picked for team in lottery_teams}


# ---------------------------------------------------------------- 23, 44: rookie priors
def college_rates(seasons: pd.DataFrame) -> pd.Series[float]:
    """Idea 23: a player's final college season per 40 minutes, with his shooting and years."""
    last = seasons.iloc[-1]
    per40 = 40.0 / max(float(last["mp_per_g"] or 0.0), 1.0)
    out = {f"{s}_per40": float(last[f"{s}_per_g"] or 0.0) * per40
           for s in ("pts", "trb", "ast", "stl", "blk", "tov", "fg3a", "fta")}  # fmt: skip
    out.update({"efg_pct": float(last["efg_pct"] or 0.0), "ft_pct": float(last["ft_pct"] or 0.0),
                "college_years": float(len(seasons))})  # fmt: skip
    return pd.Series(out)


@dataclass(frozen=True)
class RookiePrior:
    """Idea 44: rookie-season rating from draft slot and college rates (ridge, standardised)."""

    columns: tuple[str, ...]
    scaler: StandardScaler
    model: Ridge

    @classmethod
    def fit(cls, frame: pd.DataFrame, target: str, alpha: float = 10.0) -> RookiePrior:
        """Fit on earlier drafts: ``pick``, the :func:`college_rates` columns and ``target``."""
        columns = tuple(c for c in frame.columns if c not in (target, "season", "player_id"))
        design = cls._design(frame, columns)
        scaler = StandardScaler().fit(design)
        model = Ridge(alpha=alpha).fit(scaler.transform(design), frame[target].to_numpy(float))
        return cls(columns, scaler, model)

    @staticmethod
    def _design(frame: pd.DataFrame, columns: tuple[str, ...]) -> Vector:
        design = frame[list(columns)].astype(float).fillna(0.0)
        design = design.assign(pick=np.log(design["pick"].clip(lower=1)))
        values: Vector = design.to_numpy(dtype=np.float64)
        return values

    def predict(self, frame: pd.DataFrame) -> Vector:
        """The prior for new rookies (same columns as the fit)."""
        out: Vector = self.model.predict(self.scaler.transform(self._design(frame, self.columns)))
        return out
