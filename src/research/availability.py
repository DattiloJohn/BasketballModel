"""Availability ideas (200-ideas report, sections B and C: 33-37, 42, 49, 52, 53, 58, 59).

Most read the rotation rows of :func:`src.features.player_availability.rotation_rows_sql`
(``game_id``, ``team_id``, ``game_date``, ``player_id``, ``exp_min``, ``rating``, ``value``,
``available``), whose values come from earlier appearances only, plus who appeared:

* **33** :func:`carried_absences`: players out since opening night, from last season's rotation.
* **34** :func:`replacement_aware_missing`: the missing player's rating minus his replacement's.
* **35** :func:`redistribute_minutes`: tonight's minutes for each available player, and the
  team's rating over them.
* **36** :func:`missing_by_bucket`: missing strength by position bucket (guards, wings, bigs).
* **37** :func:`lineup_fit`: shooters, a rim protector and a ball-handler in the projected five.
* **42** :func:`playoff_rotation_strength`: playoff minutes concentrated in the top eight.
* **49** :func:`fit_rest_model`: P(a rotation player sits) from load, age and the schedule.
* **52** :func:`games_missed_to_date`: the team's games missed by rotation players this season.
* **53** :func:`top_five_continuity`: games the projected five have played together, and days
  since the team's best player returned.
* **58** :func:`shutdown_signal`: veterans' minutes trend on eliminated teams.
* **59** :func:`seed_locked`: a team whose seed can no longer change.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Final

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler

from src.features.player_availability import REPLACEMENT_GAME_SCORE, ROTATION_MINUTES

FloatArray = NDArray[np.float64]
TEAM_GAME: Final[list[str]] = ["game_id", "team_id"]


def _per_team_game(frame: pd.DataFrame, columns: Sequence[str]) -> pd.DataFrame:
    return frame.groupby(TEAM_GAME, as_index=False)[list(columns)].sum()


# ---------------------------------------------------------------- 33: out since opening night
def carried_absences(
    team_games: pd.DataFrame,
    last_rotation: pd.DataFrame,
    appearances: pd.DataFrame,
    reported: pd.DataFrame,
) -> pd.DataFrame:
    """Idea 33: last season's rotation players reported out who have not played this season.

    The pool only holds players who appeared this season, so a player hurt since opening night is
    invisible to ``missing_strength``. This adds him back when the injury report lists him.

    Args:
        team_games: ``game_id``, ``team_id``, ``season``, ``game_date``.
        last_rotation: each player's state at the end of a season (``season``, ``team_id``,
            ``player_id``, ``exp_min``, ``rating``); a player counts for ``season + 1``.
        appearances: ``player_id``, ``season``, ``game_date`` of every appearance.
        reported: ``game_id``, ``team_id``, ``player_id`` listed out for the game.

    Returns:
        Per team-game: ``carried_missing_strength`` and ``carried_missing_players``.
    """
    carried = last_rotation[last_rotation["exp_min"] >= ROTATION_MINUTES].assign(
        season=lambda f: f["season"] + 1
    )
    rows = (
        team_games.merge(reported, on=TEAM_GAME)
        .merge(carried, on=["season", "team_id", "player_id"])
    )  # fmt: skip
    first = appearances.groupby(["player_id", "season"], as_index=False)[["game_date"]].min()
    rows = rows.merge(first.rename(columns={"game_date": "first_game"}), how="left",
                      on=["player_id", "season"])  # fmt: skip
    unseen = rows["first_game"].isna() | (rows["first_game"] >= rows["game_date"])
    rows = rows[unseen].assign(
        carried_missing_strength=lambda f: (
            f["exp_min"] / 48 * (f["rating"] - REPLACEMENT_GAME_SCORE)
        ),
        carried_missing_players=1,
    )
    totals = _per_team_game(rows, ["carried_missing_strength", "carried_missing_players"])
    return (
        team_games[TEAM_GAME]
        .merge(totals, on=TEAM_GAME, how="left")
        .fillna({"carried_missing_strength": 0.0, "carried_missing_players": 0})
    )


# ---------------------------------------------------------------- 34: replacement-aware
def replacement_aware_missing(pool: pd.DataFrame) -> pd.DataFrame:
    """Idea 34: Σ over missing rotation players of exp_min / 48 × (his rating − replacement's).

    ``pool``: every pool player of each team-game, rotation or not (``exp_min``, ``rating``,
    ``available``). The replacement is the minutes-weighted rating of the available players
    outside the rotation (who take the freed minutes), or replacement level if there are none.
    """
    bench = pool[(pool["exp_min"] < ROTATION_MINUTES) & pool["available"].astype(bool)]
    bench_rating = (
        bench.assign(w=bench["exp_min"], wr=bench["exp_min"] * bench["rating"])
        .groupby(TEAM_GAME)[["w", "wr"]].sum()
    )  # fmt: skip
    replacement = (bench_rating["wr"] / bench_rating["w"]).rename("replacement_rating")
    missing = pool[(pool["exp_min"] >= ROTATION_MINUTES) & ~pool["available"].astype(bool)]
    missing = missing.join(replacement, on=TEAM_GAME)
    missing = missing.assign(
        replacement_rating=missing["replacement_rating"].fillna(REPLACEMENT_GAME_SCORE)
    )
    missing = missing.assign(
        net_missing_strength=missing["exp_min"]
        / 48
        * (missing["rating"] - missing["replacement_rating"])
    )
    totals = _per_team_game(missing, ["net_missing_strength"])
    teams = pool[TEAM_GAME].drop_duplicates()
    return teams.merge(totals, on=TEAM_GAME, how="left").fillna({"net_missing_strength": 0.0})


# ---------------------------------------------------------------- 35: minutes redistribution
TEAM_MINUTES: Final[float] = 240.0
MAX_MINUTES: Final[float] = 42.0


def _fill(expected: FloatArray, total: float, cap: float) -> FloatArray:
    """Scale ``expected`` up to ``total`` minutes, no player above ``cap``."""
    minutes = expected.astype(float).copy()
    if minutes.sum() <= 0:
        return minutes
    for _ in range(len(minutes) + 1):
        free = minutes < cap
        short = total - minutes.sum()
        if short <= 1e-9 or not free.any():
            break
        minutes[free] += short * minutes[free] / minutes[free].sum()
        minutes = np.minimum(minutes, cap)
    return minutes


def redistribute_minutes(
    pool: pd.DataFrame, total: float = TEAM_MINUTES, cap: float = MAX_MINUTES
) -> pd.DataFrame:
    """Idea 35: each available player's projected minutes and the team's projected strength.

    The available pool players' expected minutes are scaled up to fill ``total`` (240 in
    regulation), no player above ``cap``, in proportion to their expected minutes. The team's
    ``projected_strength`` is Σ projected minutes / 48 × (rating − replacement).
    """
    available = pool[pool["available"].astype(bool)].copy()
    available["projected_min"] = 0.0
    for _, index in available.groupby(TEAM_GAME).groups.items():
        expected = available.loc[index, "exp_min"].to_numpy(dtype=float)
        available.loc[index, "projected_min"] = _fill(expected, total, cap)
    available["projected_value"] = (
        available["projected_min"] / 48 * (available["rating"] - REPLACEMENT_GAME_SCORE)
    )
    return available


def projected_strength(projected: pd.DataFrame) -> pd.DataFrame:
    """Idea 35, per team-game: Σ of :func:`redistribute_minutes`' ``projected_value``."""
    return _per_team_game(projected, ["projected_value"]).rename(
        columns={"projected_value": "projected_strength"}
    )


# ---------------------------------------------------------------- 36: by position bucket
BUCKET_NAMES: Final[dict[int, str]] = {0: "guards", 1: "wings", 2: "bigs"}
"""``position_allowed.bucket_sql``'s height buckets."""


def missing_by_bucket(rotation: pd.DataFrame) -> pd.DataFrame:
    """Idea 36: missing strength per team-game in each position bucket (``bucket`` 0, 1, 2)."""
    missing = rotation[~rotation["available"].astype(bool)]
    table = missing.pivot_table(
        index=TEAM_GAME, columns="bucket", values="value", aggfunc="sum", fill_value=0.0
    ).reindex(columns=list(BUCKET_NAMES), fill_value=0.0)
    names = [f"missing_strength_{BUCKET_NAMES[int(b)]}" for b in list(table.columns)]
    table = table.set_axis(names, axis=1)
    teams = rotation[TEAM_GAME].drop_duplicates()
    return teams.merge(table.reset_index(), on=TEAM_GAME, how="left").fillna(0.0)


# ---------------------------------------------------------------- 37: lineup fit
SHOOTER_FG3A_36: Final[float] = 5.0
SHOOTER_FG3_PCT: Final[float] = 0.36
RIM_PROTECTOR_BLK_36: Final[float] = 1.8
HANDLER_AST_36: Final[float] = 6.0
LINEUP_SIZE: Final[int] = 5


def projected_five(pool: pd.DataFrame) -> pd.DataFrame:
    """The five available players with the most expected minutes, per team-game."""
    available = pool[pool["available"].astype(bool)]
    ranked = available.sort_values([*TEAM_GAME, "exp_min", "player_id"],
                                   ascending=[True, True, False, True])  # fmt: skip
    return ranked.groupby(TEAM_GAME).head(LINEUP_SIZE)


def lineup_fit(pool: pd.DataFrame) -> pd.DataFrame:
    """Idea 37: flags for the projected five from each player's earlier rates.

    ``pool`` adds pre-game ``fg3a_36``, ``fg3_pct``, ``blk_36`` and ``ast_36``. Returns
    ``shooters`` (count), ``has_rim_protector`` and ``has_ball_handler`` per team-game.
    """
    five = projected_five(pool)
    flags = five[TEAM_GAME].assign(
        shooters=((five["fg3a_36"] >= SHOOTER_FG3A_36) & (five["fg3_pct"] >= SHOOTER_FG3_PCT)),
        has_rim_protector=five["blk_36"] >= RIM_PROTECTOR_BLK_36,
        has_ball_handler=five["ast_36"] >= HANDLER_AST_36,
    )
    return flags.groupby(TEAM_GAME, as_index=False).agg(
        shooters=("shooters", "sum"),
        has_rim_protector=("has_rim_protector", "any"),
        has_ball_handler=("has_ball_handler", "any"),
    )


# ---------------------------------------------------------------- 42: playoff rotation
PLAYOFF_ROTATION: Final[int] = 8


def playoff_rotation_strength(pool: pd.DataFrame, top: int = PLAYOFF_ROTATION) -> pd.DataFrame:
    """Idea 42: strength with 240 minutes spread over the top ``top`` available players only.

    Apply it to playoff games; the regular season keeps :func:`redistribute_minutes`.
    """
    available = pool[pool["available"].astype(bool)]
    ranked = available.sort_values([*TEAM_GAME, "exp_min", "player_id"],
                                   ascending=[True, True, False, True])  # fmt: skip
    rotation = ranked.groupby(TEAM_GAME).head(top)
    projected = redistribute_minutes(rotation)
    return projected_strength(projected).rename(columns={"projected_strength": "playoff_strength"})


# ---------------------------------------------------------------- 49: rest predictor
REST_FEATURES: Final[tuple[str, ...]] = (
    "age", "minutes_last_7_days", "back_to_back", "exp_min", "team_win_pct", "games_remaining",
)  # fmt: skip
"""Pre-game inputs of the rest model: all known before the injury report."""


def fit_rest_model(
    train: pd.DataFrame, features: Sequence[str] = REST_FEATURES, label: str = "sat"
) -> Pipeline:
    """Idea 49: a logistic regression of whether a healthy rotation player sits.

    ``train`` holds one row per rotation player and game with ``features`` and ``sat`` (he did
    not appear and was not on the injury report as out). Fit on earlier seasons only; its
    probability stands in for the report when predicting a day ahead.
    """
    model = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=1000))
    fitted: Pipeline = model.fit(train[list(features)], train[label].astype(int))
    return fitted


def rest_probability(
    model: Pipeline, rows: pd.DataFrame, features: Sequence[str] = REST_FEATURES
) -> FloatArray:
    """Idea 49: P(sits) for each row."""
    return np.asarray(model.predict_proba(rows[list(features)])[:, 1], dtype=float)


def minutes_last_days(appearances: pd.DataFrame, days: int = 7) -> pd.Series[float]:
    """His minutes in the ``days`` days before each appearance (tonight excluded).

    ``appearances``: ``player_id``, ``game_date``, ``min``, in any order; the result is aligned
    to its index.
    """
    rows = appearances.sort_values(["player_id", "game_date"])
    dated = rows.set_index(pd.to_datetime(rows["game_date"]))
    totals = dated.groupby("player_id")["min"].transform(
        lambda s: s.rolling(f"{days}D", closed="left").sum()
    )
    return pd.Series(totals.fillna(0.0).to_numpy(), index=rows.index).reindex(appearances.index)


# ---------------------------------------------------------------- 52: games missed to date
def games_missed_to_date(availability: pd.DataFrame) -> pd.DataFrame:
    """Idea 52: rotation-player games missed by the team this season before tonight.

    ``availability``: ``gold.team_availability`` (``team_id``, ``season``, ``game_date``,
    ``game_id``, ``missing_players``, ``missing_minutes``).
    """
    rows = availability.sort_values(["team_id", "game_date", "game_id"])
    grouped = rows.groupby(["team_id", "season"])
    return rows[TEAM_GAME].assign(
        games_missed_to_date=grouped["missing_players"].transform(
            lambda s: s.shift(1).fillna(0).cumsum()
        ),
        minutes_missed_to_date=grouped["missing_minutes"].transform(
            lambda s: s.shift(1).fillna(0).cumsum()
        ),
    )


# ---------------------------------------------------------------- 53: continuity
def top_five_continuity(pool: pd.DataFrame, appearances: pd.DataFrame) -> pd.DataFrame:
    """Idea 53: earlier games this season in which tonight's projected five all appeared.

    ``pool`` as :func:`projected_five` (with ``season`` and ``game_date``); ``appearances``:
    ``game_id``, ``team_id``, ``player_id``, ``season``, ``game_date``.
    """
    five = projected_five(pool)
    rows = []
    games = appearances.groupby(["team_id", "season", "game_id", "game_date"])["player_id"]
    by_team: dict[tuple[int, int], list[tuple[pd.Timestamp, frozenset[int]]]] = {}
    for (team, season, _, date), players in games:
        by_team.setdefault((int(team), int(season)), []).append(
            (pd.Timestamp(date), frozenset(int(p) for p in players))
        )
    for (game, team), lineup in five.groupby(TEAM_GAME):
        season, date = int(lineup["season"].iloc[0]), pd.Timestamp(lineup["game_date"].iloc[0])
        wanted = frozenset(int(p) for p in lineup["player_id"])
        earlier = by_team.get((int(team), season), [])
        together = sum(1 for d, players in earlier if d < date and wanted <= players)
        rows.append({"game_id": game, "team_id": team, "five_games_together": together})
    return pd.DataFrame(rows)


def days_since_star_return(rotation: pd.DataFrame) -> pd.DataFrame:
    """Idea 53: days since the team's highest-rated rotation player last came back from a miss.

    ``rotation``: rows with ``team_id``, ``game_id``, ``game_date``, ``season``, ``player_id``,
    ``rating``, ``available``. A return is a game he played after a rotation game he missed
    (who appeared is the one same-game fact, README §4). NaN if he has not returned from a miss
    this season, or misses tonight.
    """
    ordered = rotation.sort_values(["team_id", "game_date", "game_id", "rating"],
                                   ascending=[True, True, True, False])  # fmt: skip
    star = (
        ordered.groupby(TEAM_GAME)
        .head(1)
        .assign(game_date=lambda f: pd.to_datetime(f["game_date"]))
    )
    history = rotation.sort_values(["player_id", "season", "game_date", "game_id"])
    previous = history.groupby(["player_id", "season"])["available"].shift(1)
    came_back = history["available"].astype(bool) & previous.eq(False)
    returns = history.loc[came_back, ["player_id", "season", "game_date"]].rename(
        columns={"game_date": "returned"}
    )
    returns = returns.assign(returned=pd.to_datetime(returns["returned"]))
    merged = pd.merge_asof(
        star.sort_values("game_date"),
        returns.sort_values("returned"),
        left_on="game_date",
        right_on="returned",
        by=["player_id", "season"],
        direction="backward",
    )
    days = (merged["game_date"] - merged["returned"]).dt.days
    merged = merged.assign(days_since_star_return=days.where(merged["available"].astype(bool)))
    return merged[[*TEAM_GAME, "days_since_star_return"]]


# ---------------------------------------------------------------- 58: shutdown detection
VETERAN_AGE: Final[float] = 30.0
TREND_SHORT: Final[int] = 3
TREND_LONG: Final[int] = 10


def minutes_trend(appearances: pd.DataFrame) -> pd.Series[float]:
    """His mean minutes over the last 3 appearances minus the last 10, before each appearance."""
    rows = appearances.sort_values(["player_id", "game_date", "game_id"])
    by_player = rows.groupby("player_id")["min"]
    short = by_player.transform(lambda s: s.shift(1).rolling(TREND_SHORT, min_periods=1).mean())
    long = by_player.transform(lambda s: s.shift(1).rolling(TREND_LONG, min_periods=1).mean())
    return (short - long).reindex(appearances.index)


def shutdown_signal(rotation: pd.DataFrame) -> pd.DataFrame:
    """Idea 58: on an eliminated team, the minutes-weighted minutes trend of its veterans.

    ``rotation`` adds ``age``, ``minutes_trend`` (:func:`minutes_trend`) and the team's
    ``eliminated`` flag (``gold.team_standings``). 0 for a team still in contention.
    """
    veterans = rotation[rotation["age"] >= VETERAN_AGE]
    weighted = veterans.assign(
        w=veterans["exp_min"], wt=veterans["exp_min"] * veterans["minutes_trend"]
    )
    totals = weighted.groupby(TEAM_GAME)[["w", "wt"]].sum()
    trend = (totals["wt"] / totals["w"]).rename("veteran_minutes_trend").reset_index()
    flags = rotation.groupby(TEAM_GAME, as_index=False)["eliminated"].first()
    out = flags.merge(trend, on=TEAM_GAME, how="left").fillna({"veteran_minutes_trend": 0.0})
    signal: pd.DataFrame = out.assign(
        shutdown_signal=out["veteran_minutes_trend"] * out["eliminated"].astype(float)
    )[[*TEAM_GAME, "shutdown_signal"]]
    return signal


# ---------------------------------------------------------------- 59: seed locked
def seed_locked(standings: pd.DataFrame) -> pd.DataFrame:
    """Idea 59: teams whose conference seed can no longer move up or down.

    ``standings``: one row per team on one date (``conference``, ``team_id``, ``wins``,
    ``games_remaining``), from the games before that date. A team is locked when the team above
    it cannot be caught (its wins exceed this team's best possible record) and the team below
    cannot catch it. Ties count as not locked (tiebreakers are not modelled).
    """
    out = []
    for _, teams in standings.groupby("conference"):
        ranked = teams.sort_values("wins", ascending=False).reset_index(drop=True)
        best = ranked["wins"] + ranked["games_remaining"]
        above, below = ranked["wins"].shift(1), best.shift(-1)
        locked = (above.isna() | (above > best)) & (below.isna() | (below < ranked["wins"]))
        out.append(
            ranked[["team_id"]].assign(seed=np.arange(1, len(ranked) + 1), seed_locked=locked)
        )
    return pd.concat(out, ignore_index=True)
