"""Ratings and features from stints and play-by-play (200-ideas report, ideas that need idea 1).

Ideas 26-30, 39-41, 61, 65, 66, 68, 136, 152, 156 and 157. Inputs are frames shaped like
:func:`src.features.stints.game_stints` (plus ``game_date``) and the play-by-play of
:func:`src.nba.game_detail_parse.pbp_frame` (plus ``stint`` from
:func:`src.features.stints.label_events`). The ratings (:func:`rapm`, :func:`on_off`,
:func:`pair_ratings`, :func:`lineup_history`, :func:`available_lineup_rating`,
:func:`with_without`) take ``before``, a date, and read only earlier, reconciled games. The
per-game views (:func:`filtered_net_rating`, :func:`mean_win_probability`,
:func:`unit_net_ratings`) are a game's own values: lag them with
:func:`src.research.game_detail_features.pre_game` before use. :func:`assist_network` reads the
events it is given, so pass earlier games only.

* **26** :func:`rapm`: offensive and defensive ridge-adjusted plus-minus, per 100 possessions.
* **27** :func:`luck_adjusted_points`: stint points with free throws (offence) and threes too
  (defence) at expected rates.
* **28, 30** :func:`fit_box_prior` and :func:`box_prior`: RAPM regressed on box-score rates, the
  prior :func:`rapm` shrinks toward.
* **29** :func:`split_strength`: available and missing strength in offensive and defensive parts.
* **80** :func:`blend_with_elo`: a player-based team rating blended with Elo's.
* **85** :func:`preseason_prior`: each team's opening rating from its current roster's ratings.
* **39** :func:`on_off`: team net rating with each player on and off, shrunk.
* **40** :func:`pair_ratings`: two-man net ratings. **41** :func:`lineup_history`: a five's
  earlier possessions and net rating.
* **61, 152** :func:`garbage_time`: stints played after the game was decided.
* **65** :func:`available_lineup_rating`: net rating of stints using only tonight's players.
* **66** :func:`win_probability` and :func:`mean_win_probability`: in-game win probability.
* **68** :func:`unit_net_ratings`: net rating with the starters on and with the bench on.
* **136** :func:`player_events` and :func:`with_without`: a player's rates with a teammate on
  and off. **156, 157** :func:`assist_network`, :func:`assists_to_absent` and
  :func:`network_shooting`.
"""

from __future__ import annotations

import re
from collections.abc import Collection, Sequence
from typing import Final

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from scipy import sparse
from scipy.stats import norm
from sklearn.linear_model import Ridge

from src.nba.stats_api import TEAM_ID_RANGE

FloatArray = NDArray[np.float64]
SLOTS: Final[tuple[int, ...]] = (1, 2, 3, 4, 5)
SIDES: Final[tuple[str, str]] = ("home", "away")
RAPM_L2: Final[float] = 3000.0
MAX_DENSE_SPAN: Final[int] = 1 << 24
"""Widest player-id range :func:`_positions` maps with a lookup table (134 MB); the real one is 1.6M."""
"""Ridge penalty in possession-weighted points per 100 (the usual range is 1,000-5,000)."""


def _players(stints: pd.DataFrame, side: str) -> NDArray[np.int64]:
    return stints[[f"{side}_{s}" for s in SLOTS]].to_numpy(dtype=np.int64)


def earlier(stints: pd.DataFrame, before: pd.Timestamp | str) -> pd.DataFrame:
    """Stints from games before ``before`` (the leakage guard), reconciled games only.

    ``silver.stints`` marks each game ``reconciled`` (its stints add up to the final score);
    a game that does not is left out of every rating.
    """
    kept = stints[pd.to_datetime(stints["game_date"]) < pd.Timestamp(before)]
    return kept[kept["reconciled"].astype(bool)] if "reconciled" in kept else kept


# ---------------------------------------------------------------- 26-28, 30: RAPM
def _observations(stints: pd.DataFrame, points: str = "pts") -> pd.DataFrame:
    """Two rows per stint: each side on offence, its points, possessions and both fives."""
    parts = []
    for offence, defence, home in (("home", "away", 1.0), ("away", "home", 0.0)):
        part = pd.DataFrame(
            {"points": stints[f"{offence}_{points}"].to_numpy(dtype=float),
             "poss": stints[f"{offence}_poss"].to_numpy(dtype=float), "home": home}
        )  # fmt: skip
        for s in SLOTS:
            part[f"o{s}"] = stints[f"{offence}_{s}"].to_numpy()
            part[f"d{s}"] = stints[f"{defence}_{s}"].to_numpy()
        parts.append(part)
    frame = pd.concat(parts, ignore_index=True)
    return frame[frame["poss"] > 0].reset_index(drop=True)


def _positions(ids: NDArray[np.int64], *values: NDArray[np.int64]) -> list[NDArray[np.intp]]:
    """Each array's index in the sorted, unique ``ids``: ``np.searchsorted`` for ids that are in it.

    Every value must be in ``ids``. Signed-integer ids in a range under :data:`MAX_DENSE_SPAN` use
    a lookup table (a third of a fit's time was ``searchsorted`` over a million ids); anything
    else, and an empty ``ids``, falls back to ``np.searchsorted``.
    """
    dense = (
        ids.size > 0
        and ids.dtype.kind == "i"
        and all(array.dtype.kind == "i" for array in values)
        and int(ids[-1]) - int(ids[0]) < MAX_DENSE_SPAN
    )
    if not dense:
        return [np.searchsorted(ids, array) for array in values]
    lookup = np.full(int(ids[-1]) - int(ids[0]) + 1, -1, dtype=np.intp)
    lookup[ids - ids[0]] = np.arange(ids.size)
    return [lookup[array - ids[0]] for array in values]


def _design(
    obs: pd.DataFrame, offence: NDArray[np.intp], defence: NDArray[np.intp], players: int
) -> sparse.csr_matrix:
    """The sparse design: each stint's offensive and defensive players and the home flag.

    ``offence`` and ``defence`` are the players' positions, five per observation in row order.
    """
    n, p = len(obs), players
    rows = np.repeat(np.arange(n), 5)
    data = np.ones(10 * n)
    columns = np.concatenate([offence, defence + p, np.full(n, 2 * p)])
    all_rows = np.concatenate([rows, rows, np.arange(n)])
    values = np.concatenate([data, obs["home"].to_numpy(dtype=float)])
    return sparse.csr_matrix((values, (all_rows, columns)), shape=(n, 2 * p + 1))


def rapm(
    stints: pd.DataFrame,
    before: pd.Timestamp | str,
    l2: float = RAPM_L2,
    prior: pd.DataFrame | None = None,
    points: str = "pts",
    default_prior: tuple[float, float] = (0.0, 0.0),
) -> pd.DataFrame:
    """Idea 26: ridge-adjusted plus-minus from stints before ``before``, per 100 possessions.

    Each stint is two observations (each side on offence), weighted by possessions; the inputs
    are the five offensive and five defensive players and a home flag. ``prior`` (``player_id``,
    ``o_prior``, ``d_prior``; ideas 28 and 30, or last season's RAPM) is what the ridge shrinks
    toward instead of 0; a player missing from it (new since the prior was fitted) gets
    ``default_prior`` (offence, defence). ``points`` names the stint points column (``pts``,
    ``ftlucky_pts`` or ``lucky_pts`` from :func:`luck_adjusted_points` for idea 27). Returns
    ``player_id``, ``o_rapm`` (points added on offence), ``d_rapm`` (points saved on defence),
    ``rapm``
    and ``possessions``.
    """
    obs = _observations(earlier(stints, before), points)
    offence_slots = obs[[f"o{s}" for s in SLOTS]].to_numpy().ravel()
    defence_slots = obs[[f"d{s}" for s in SLOTS]].to_numpy().ravel()
    ids = np.unique(np.concatenate([offence_slots, defence_slots]))
    offence, defence = _positions(ids, offence_slots, defence_slots)
    x = _design(obs, offence, defence, len(ids))
    y = 100.0 * obs["points"].to_numpy() / obs["poss"].to_numpy()
    shift = np.zeros(2 * len(ids) + 1)
    if prior is not None:
        indexed = prior.set_index("player_id").reindex(ids)
        indexed = indexed.fillna({"o_prior": default_prior[0], "d_prior": default_prior[1]})
        shift[: len(ids)] = indexed["o_prior"].to_numpy()
        shift[len(ids) : 2 * len(ids)] = -indexed["d_prior"].to_numpy()
    model = Ridge(alpha=l2).fit(x, y - x @ shift, sample_weight=obs["poss"].to_numpy())
    coef = model.coef_ + shift
    weights = obs["poss"].to_numpy()
    on = np.bincount(offence, weights=np.repeat(weights, 5), minlength=len(ids))
    o, d = coef[: len(ids)], -coef[len(ids) : 2 * len(ids)]
    return pd.DataFrame(
        {"player_id": ids, "o_rapm": o, "d_rapm": d, "rapm": o + d, "possessions": on}
    )


def luck_adjusted_points(
    stints: pd.DataFrame, three_pct: float, free_throw_pct: float
) -> pd.DataFrame:
    """Idea 27: each side's points with free throws (and threes) at the league's rates.

    The defence has little control over the opponent's three-point percentage, and neither side
    controls much of its free-throw percentage. Two columns per side: ``<side>_ftlucky_pts``
    (made free throws replaced by attempts × ``free_throw_pct``; fits the offence, whose own
    three-point shooting is skill) and ``<side>_lucky_pts`` (made threes replaced by attempts ×
    ``three_pct`` as well; fits the defence). The rates are the league's, from earlier seasons.
    """
    out = stints.copy()
    for side in SIDES:
        free = free_throw_pct * out[f"{side}_fta"] - out[f"{side}_ftm"]
        three = 3 * (three_pct * out[f"{side}_fg3a"] - out[f"{side}_fg3m"])
        out[f"{side}_ftlucky_pts"] = out[f"{side}_pts"] + free
        out[f"{side}_lucky_pts"] = out[f"{side}_pts"] + free + three
    return out


def fit_box_prior(
    rates: pd.DataFrame, ratings: pd.DataFrame, columns: Sequence[str]
) -> dict[str, Ridge]:
    """Ideas 28 and 30 (our BPM): offensive and defensive RAPM regressed on box-score rates.

    ``rates``: one row per player (``player_id`` and per-100 box rates, from the seasons the
    ratings cover); ``ratings``: :func:`rapm` output. Weighted by possessions.
    """
    joined = rates.merge(ratings, on="player_id")
    x, w = joined[list(columns)].fillna(0.0), joined["possessions"]
    return {
        side: Ridge(alpha=1.0).fit(x, joined[f"{side}_rapm"], sample_weight=w)
        for side in ("o", "d")
    }


def box_prior(
    models: dict[str, Ridge], rates: pd.DataFrame, columns: Sequence[str]
) -> pd.DataFrame:
    """Ideas 28 and 30: each player's box-score prior, ready for :func:`rapm`'s ``prior``."""
    x = rates[list(columns)].fillna(0.0)
    return pd.DataFrame(
        {"player_id": rates["player_id"].to_numpy(), "o_prior": models["o"].predict(x),
         "d_prior": models["d"].predict(x)}
    )  # fmt: skip


def split_strength(
    rows: pd.DataFrame, ratings: pd.DataFrame, on: Sequence[str] = ("player_id",)
) -> pd.DataFrame:
    """Idea 29: Σ expected minutes / 48 × offensive (and defensive) RAPM, available and missing.

    ``rows``: availability rotation rows (``game_id``, ``team_id``, ``player_id``, ``exp_min``,
    ``available``); a player without a rating counts 0. ``on``: the join keys (add
    ``game_date`` when ``ratings`` holds one rating set per date).
    """
    keys = list(on)
    joined = rows.merge(ratings[[*keys, "o_rapm", "d_rapm"]], on=keys, how="left")
    share = joined["exp_min"] / 48.0
    available = joined["available"].astype(bool)
    frame = joined.assign(
        available_o=share * joined["o_rapm"].fillna(0) * available,
        available_d=share * joined["d_rapm"].fillna(0) * available,
        missing_o=share * joined["o_rapm"].fillna(0) * ~available,
        missing_d=share * joined["d_rapm"].fillna(0) * ~available,
    )
    columns = ["available_o", "available_d", "missing_o", "missing_d"]
    out: pd.DataFrame = frame.groupby(["game_id", "team_id"], as_index=False)[columns].sum()
    return out


ELO_POINTS: Final[float] = 28.0
"""Elo points per point of margin (538's NBA scale: 100 Elo is about 3.5 points)."""


def blend_with_elo(
    elo_diff: pd.Series[float], player_diff: pd.Series[float], weight: float
) -> pd.Series[float]:
    """Idea 80: (1 − w) × Elo difference + w × the player-based difference in Elo points.

    ``player_diff``: home minus away of Σ expected minutes / 48 × rating (points per 100,
    e.g. :func:`split_strength`'s available parts summed, or idea 35's projected strength);
    choose ``weight`` on 2012-2018.
    """
    return (1.0 - weight) * elo_diff + weight * ELO_POINTS * player_diff


def preseason_prior(
    roster: pd.DataFrame, ratings: pd.DataFrame, minutes: str = "exp_min"
) -> pd.DataFrame:
    """Idea 85: per team, Σ last season's rating × this season's projected minutes / 48.

    ``roster``: the opening-night roster (``team_id``, ``player_id`` and projected minutes, e.g.
    last season's minutes per game, so offseason moves are seen); ``ratings``: ``player_id``,
    ``rapm`` from games before the season. A player without a rating counts 0.
    """
    joined = roster.merge(ratings[["player_id", "rapm"]], on="player_id", how="left")
    value = joined[minutes] / 48.0 * joined["rapm"].fillna(0.0)
    prior: pd.DataFrame = (
        joined.assign(prior=value).groupby("team_id", as_index=False)[["prior"]].sum()
    )
    return prior


# ---------------------------------------------------------------- team-side views of stints
def team_view(stints: pd.DataFrame) -> pd.DataFrame:
    """Each stint from each team's side.

    Columns: ``team_id``, its five (``p1``-``p5``), points and possessions for and against, and
    the team's margin before the stint.
    """
    stints = stints.sort_values(["game_id", "start"])
    margin_before = (stints["home_pts"] - stints["away_pts"]).groupby(
        stints["game_id"]
    ).cumsum() - (stints["home_pts"] - stints["away_pts"])
    parts = []
    for side, other, sign in (("home", "away", 1.0), ("away", "home", -1.0)):
        part = stints[["game_id", "stint", "period", "start", "end", "seconds"]].copy()
        for column in ("game_date", "reconciled"):
            if column in stints:
                part[column] = stints[column]
        part["team_id"] = stints[f"{side}_team_id"].to_numpy()
        for s in SLOTS:
            part[f"p{s}"] = stints[f"{side}_{s}"].to_numpy()
        part["pts_for"], part["pts_against"] = stints[f"{side}_pts"], stints[f"{other}_pts"]
        part["poss_for"], part["poss_against"] = stints[f"{side}_poss"], stints[f"{other}_poss"]
        part["margin_before"] = sign * margin_before
        parts.append(part)
    return pd.concat(parts, ignore_index=True)


def _on(view: pd.DataFrame, player: int) -> NDArray[np.bool_]:
    return np.asarray((view[[f"p{s}" for s in SLOTS]].to_numpy() == player).any(axis=1))


def _net(part: pd.DataFrame) -> tuple[float, float]:
    poss = float((part["poss_for"] + part["poss_against"]).sum()) / 2
    net = float((part["pts_for"] - part["pts_against"]).sum())
    return (100.0 * net / poss if poss > 0 else 0.0), poss


ON_OFF_SHRINK: Final[float] = 2000.0


def on_off(view: pd.DataFrame, team: int, before: pd.Timestamp | str,
           shrink: float = ON_OFF_SHRINK) -> pd.DataFrame:  # fmt: skip
    """Idea 39: each player's on-court minus off-court net rating for ``team`` before a date.

    Shrunk by possessions on: × poss_on / (poss_on + ``shrink``); NaN for a player the team
    never played without.
    """
    part = earlier(view[view["team_id"] == team], before)
    rows = []
    for player in np.unique(part[[f"p{s}" for s in SLOTS]].to_numpy()):
        on = _on(part, int(player))
        net_on, poss_on = _net(part[on])
        net_off, poss_off = _net(part[~on])
        raw = net_on - net_off if poss_off > 0 else np.nan
        rows.append({"player_id": int(player), "net_on": net_on, "net_off": net_off,
                     "possessions_on": poss_on, "on_off": raw * poss_on / (poss_on + shrink)})  # fmt: skip
    return pd.DataFrame(rows)


PAIR_SHRINK: Final[float] = 500.0


def pair_ratings(view: pd.DataFrame, team: int, players: Collection[int],
                 before: pd.Timestamp | str, shrink: float = PAIR_SHRINK) -> pd.DataFrame:  # fmt: skip
    """Idea 40: net rating per 100 with both of each pair on, shrunk toward 0."""
    part = earlier(view[view["team_id"] == team], before)
    ids = sorted(int(p) for p in players)
    rows = []
    for i, a in enumerate(ids):
        for b in ids[i + 1 :]:
            net, poss = _net(part[_on(part, a) & _on(part, b)])
            rows.append({"player_a": a, "player_b": b, "possessions": poss,
                         "net": net * poss / (poss + shrink) if poss + shrink > 0 else np.nan})  # fmt: skip
    return pd.DataFrame(rows)


def lineup_history(view: pd.DataFrame, team: int, five: Collection[int],
                   before: pd.Timestamp | str) -> tuple[float, float]:  # fmt: skip
    """Idea 41: (possessions, net rating per 100) of exactly this five before a date."""
    part = earlier(view[view["team_id"] == team], before)
    together = np.ones(len(part), dtype=bool)
    for player in five:
        together &= _on(part, int(player))
    net, poss = _net(part[together])
    return poss, net


# ---------------------------------------------------------------- 61, 152: garbage time
GARBAGE_MARGINS: Final[tuple[tuple[int, int], ...]] = ((5400, 25), (3600, 20), (0, 10))
"""(fourth-quarter tenths left at most, margin at least): 12-9 minutes 25, 9-6 20, under 6 10."""


def garbage_time(stints: pd.DataFrame) -> pd.Series[bool]:
    """Ideas 61 and 152: stints that start in the fourth quarter or later with the game decided.

    Decided (the Cleaning the Glass rule without its starters clause): a margin of 25+ with
    9-12 minutes left, 20+ with 6-9, 10+ under 6; overtime is never garbage time.
    """
    ordered = stints.sort_values(["game_id", "start"])
    diff = ordered["home_pts"] - ordered["away_pts"]
    margin = (diff.groupby(ordered["game_id"]).cumsum() - diff).abs()
    left = 4 * 7200 - ordered["start"]
    in_fourth = (ordered["period"] == 4) & (left > 0)
    decided = pd.Series(False, index=ordered.index)
    upper = 7200
    for lower, needed in GARBAGE_MARGINS:
        decided |= in_fourth & (left > lower) & (left <= upper) & (margin >= needed)
        upper = lower
    return decided.reindex(stints.index)


def filtered_net_rating(view: pd.DataFrame, garbage: pd.Series[bool]) -> pd.DataFrame:
    """Idea 61: each team-game's net rating per 100 without garbage-time stints."""
    kept = view[~garbage.to_numpy()]
    sums = kept.groupby(["game_id", "team_id"])[
        ["pts_for", "pts_against", "poss_for", "poss_against"]
    ].sum()
    poss = (sums["poss_for"] + sums["poss_against"]) / 2
    return (100 * (sums["pts_for"] - sums["pts_against"]) / poss).rename("net_rating").reset_index()


# ---------------------------------------------------------------- 65, 68: lineups tonight
def available_lineup_rating(
    view: pd.DataFrame, team: int, available: Collection[int], before: pd.Timestamp | str,
    shrink: float = ON_OFF_SHRINK,
) -> float:  # fmt: skip
    """Idea 65: net rating per 100 over earlier stints whose five are all available tonight.

    Shrunk toward the team's overall net rating with ``shrink`` possessions.
    """
    part = earlier(view[view["team_id"] == team], before)
    ok: NDArray[np.bool_] = np.asarray(
        np.isin(part[[f"p{s}" for s in SLOTS]].to_numpy(), list(available)).all(axis=1)
    )
    overall, _ = _net(part)
    net, poss = _net(part[ok])
    return (net * poss + overall * shrink) / (poss + shrink)


def unit_net_ratings(view: pd.DataFrame, starters: pd.DataFrame) -> pd.DataFrame:
    """Idea 68: per team-game, net rating with 4-5 starters on and with 0-1 on.

    ``starters``: ``game_id``, ``team_id``, ``player_id`` (:func:`src.features.stints.starters`).
    """
    keyed = starters.groupby(["game_id", "team_id"])["player_id"].apply(set).to_dict()
    players = view[[f"p{s}" for s in SLOTS]].to_numpy()
    counts = [
        sum(int(p) in keyed.get((g, t), set()) for p in row)
        for g, t, row in zip(view["game_id"], view["team_id"], players, strict=True)
    ]
    labelled = view.assign(unit=np.select([np.array(counts) >= 4, np.array(counts) <= 1],
                                          ["starters", "bench"], "mixed"))  # fmt: skip
    rows = []
    for (game, team, unit), part in labelled.groupby(["game_id", "team_id", "unit"]):
        net, poss = _net(part)
        rows.append(
            {"game_id": game, "team_id": team, "unit": unit, "net": net, "possessions": poss}
        )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- 66: win probability
GAME_MARGIN_SD: Final[float] = 17.0
"""Full-game SD of the margin's walk, fitted to in-game results (chosen on the 2010-11 and
2011-12 stints, 2026-12-03: Brier is flat over 16-18 and the tails are calibrated at 17-18).
The final-margin SD (13.6 over 2011-2018) is overconfident in-game: leads shrink more often than
a walk with that spread allows."""
GAME_TENTHS: Final[float] = 4 * 7200.0


def win_probability(margin: pd.Series[float] | FloatArray, tenths_left: pd.Series[float] | FloatArray,
                    edge: float | FloatArray = 0.0, sd: float = GAME_MARGIN_SD) -> FloatArray:  # fmt: skip
    """Idea 66: P(the side wins) leading by ``margin`` with ``tenths_left`` to play.

    The side is expected to outscore the other by ``edge`` points over a full game; the margin
    moves as a Brownian motion with full-game SD ``sd``.
    """
    m, left = (
        np.asarray(margin, dtype=float),
        np.clip(np.asarray(tenths_left, dtype=float), 0, None),
    )
    share = left / GAME_TENTHS
    spread = sd * np.sqrt(np.maximum(share, 1e-9))
    p = norm.cdf((m + np.asarray(edge, dtype=float) * share) / spread)
    return np.asarray(np.where(share <= 0, (m > 0) + 0.5 * (m == 0), p), dtype=float)


def mean_win_probability(view: pd.DataFrame) -> pd.DataFrame:
    """Idea 66: each team-game's seconds-weighted mean win probability (no pre-game edge).

    A team that led comfortably all game scores near 1 whatever the final margin, so coasting
    late is not counted against it.
    """
    left = np.maximum(GAME_TENTHS - view["start"].to_numpy(dtype=float), 0.0)
    p = win_probability(view["margin_before"].to_numpy(dtype=float), left)
    frame = view.assign(weighted=p * view["seconds"])
    sums = frame.groupby(["game_id", "team_id"])[["weighted", "seconds"]].sum()
    return (sums["weighted"] / sums["seconds"]).rename("mean_win_probability").reset_index()


# ---------------------------------------------------------------- 136, 152, 156, 157: players
_ASSIST = re.compile(r"\(([^()]+?) \d+ AST\)")


def _assister_id(names: dict[tuple[str, int, str], int], key: tuple[str, int], name: str) -> int:
    """The teammate called ``name``; ``Ar. Johnson`` falls back to the one teammate ``Johnson``."""
    found = names.get((key[0], key[1], name))
    if found is None:
        found = names.get((key[0], key[1], name.split(". ", 1)[-1]))
    return int(found) if found is not None else 0


def roster_names(rotation: pd.DataFrame) -> pd.DataFrame:
    """Every way a play description may name a player who checked in.

    Columns ``game_id``, ``team_id``, ``name``, ``player_id``. The surname (or the one name),
    and the first name's leading letters with a full stop before it (``J. Crawford``,
    ``Ja. Crawford``, ``Jam. Crawford`` ...).
    """
    people = rotation.drop_duplicates(["game_id", "player_id"])
    rows: list[tuple[str, int, str, int]] = []
    for game, team, player, first, last in zip(
        people["game_id"], people["team_id"], people["player_id"], people["first_name"],
        people["last_name"], strict=True,
    ):  # fmt: skip
        key = (str(game), int(team))
        rows.append((*key, str(last or first), int(player)))
        if first and last:
            rows.extend((*key, f"{first[:k]}. {last}", int(player)) for k in range(1, len(first)))
    return pd.DataFrame(rows, columns=["game_id", "team_id", "name", "player_id"])


def _description_names(plays: pd.DataFrame) -> pd.DataFrame:
    """The names a player's own plays open with (one to three words, after ``MISS``).

    Descriptions keep the name of the day (``Kanter``, ``Butler``, ``Marc Morris``) where the
    feed's name fields carry today's (``Freedom``, ``Butler III``, ``Morris Sr.``).
    """
    own = plays[~plays["action_type"].isin(["Substitution", "Jump Ball"])]
    words = own["description"].str.removeprefix("MISS ").str.split()
    keys = own[["game_id", "team_id", "player_id"]]
    return pd.concat([keys.assign(name=words.str[:k].str.join(" ")) for k in (1, 2, 3)])


def player_events(pbp: pd.DataFrame, rotation: pd.DataFrame | None = None) -> pd.DataFrame:
    """Per player play (not a team's): points, FGA, FTA, rebounds, turnovers and the assister.

    The assister is read from the description's ``(Name N AST)`` and matched to a teammate's
    play-by-play surname, initialed name (``S. O'Neal``, ``Nene``) or the name his own plays
    open with (``Kanter``, though the feed now says ``Freedom``) in the same game (initials
    dropped when only one teammate has the surname); with the game's ``rotation`` also to every
    name :func:`roster_names` gives (``Ja. Crawford`` beside ``Jo. Crawford``, and players whose
    only play was the assist). Each source fills only names the ones before it left unmatched
    (feed names, then the rotation's, then the plays' openings); within one, a name two teammates
    share matches nobody. ``assist_by`` is 0 when unassisted or unmatched.

    People whose only plays are replay reviews, ejections or technical fouls (coaches, players
    who never checked in) are dropped: they have no statistics.
    """
    team_play = pbp["player_id"].between(*TEAM_ID_RANGE)  # team rebounds and turnovers
    plays = pbp[(pbp["player_id"] != 0) & ~team_play]
    # people whose only plays are replay reviews, ejections or technicals (coaches, mostly)
    clerical = plays["action_type"].isin(["Instant Replay", "Ejection"]) | (
        (plays["action_type"] == "Foul") & plays["description"].str.contains(r"T\.FOUL|Technical")
    )
    playing = (~clerical).groupby([plays["game_id"], plays["player_id"]]).transform("any")
    plays = plays[playing].copy()
    feed = pd.concat([
        plays[["game_id", "team_id", column, "player_id"]].rename(columns={column: "name"})
        for column in ("player_name", "player_name_i") if column in plays
    ])  # fmt: skip
    tiers = [feed]
    if rotation is not None and "first_name" in rotation:
        tiers.append(roster_names(rotation))
    tiers.append(_description_names(plays))
    names: dict[tuple[str, int, str], int] = {}
    for tier in tiers:  # an earlier tier's match stands; a name two teammates share: none
        by_name = tier.groupby(["game_id", "team_id", "name"])["player_id"].agg(
            ["first", "nunique"]
        )
        unique = by_name.loc[by_name["nunique"] == 1, "first"].to_dict()
        names |= {key: int(found) for key, found in unique.items() if key not in names}
    assister = plays["description"].str.extract(_ASSIST.pattern, expand=True)[0]
    plays["assist_by"] = [
        _assister_id(names, (g, t), a) if isinstance(a, str) else 0
        for g, t, a in zip(plays["game_id"], plays["team_id"], assister, strict=True)
    ]
    # the shooter's running total, "(35 PTS)": the score can move a row late
    tally = plays["description"].str.extract(r"\((\d+) PTS\)", expand=False).astype(float)
    so_far = tally.groupby([plays["game_id"], plays["player_id"]]).transform(
        lambda t: t.ffill().shift().fillna(0.0)
    )
    plays["pts"] = (tally - so_far).where(tally.notna(), 0.0)
    plays["fga"] = (plays["is_field_goal"] == 1).astype(float)
    plays["fta"] = (plays["action_type"] == "Free Throw").astype(float)
    plays["reb"] = (plays["action_type"] == "Rebound").astype(float)
    plays["tov"] = (plays["action_type"] == "Turnover").astype(float)
    return plays


def with_without(
    events: pd.DataFrame, view: pd.DataFrame, player: int, teammate: int, stat: str,
    before: pd.Timestamp | str,
) -> dict[str, float]:  # fmt: skip
    """Idea 136: ``player``'s ``stat`` per 100 team possessions with ``teammate`` on and off.

    Only stints before ``before`` with ``player`` on count; ``events`` need ``stint`` and
    ``game_id`` (a later game's events match no earlier stint). Assists are
    ``stat="ast"`` (counted from ``assist_by``).
    """
    earlier_view = earlier(view, before)
    team = earlier_view[_on(earlier_view, player)]
    mate_on = _on(team, teammate)
    if stat == "ast":
        mine = events[events["assist_by"] == player].assign(ast=1.0)
    else:
        mine = events[events["player_id"] == player]
    totals = mine.groupby(["game_id", "stint"])[stat].sum()
    out = {}
    for label, part in (("with", team[mate_on]), ("without", team[~mate_on])):
        keys = pd.MultiIndex.from_frame(part[["game_id", "stint"]])
        count = float(totals.reindex(keys).fillna(0).sum())
        poss = float(part["poss_for"].sum())
        out[f"{label}_per100"] = 100 * count / poss if poss > 0 else np.nan
        out[f"{label}_possessions"] = poss
    return out


def assist_network(events: pd.DataFrame) -> pd.DataFrame:
    """Idea 156: each passer's share of his assists that went to each scorer (earlier games)."""
    assisted = events[(events["assist_by"] != 0) & (events["action_type"] == "Made Shot")]
    pairs = assisted.groupby(["assist_by", "player_id"]).size().rename("assists").reset_index()
    pairs["share"] = pairs["assists"] / pairs.groupby("assist_by")["assists"].transform("sum")
    return pairs.rename(columns={"assist_by": "passer_id", "player_id": "scorer_id"})


def assists_to_absent(network: pd.DataFrame, passer: int, absent: Collection[int]) -> float:
    """Idea 156: the share of ``passer``'s assists that went to teammates out tonight."""
    part = network[network["passer_id"] == passer]
    return float(part.loc[part["scorer_id"].isin(list(absent)), "share"].sum())


def network_shooting(network: pd.DataFrame, passer: int, efg: pd.Series[float],
                     available: Collection[int]) -> float:  # fmt: skip
    """Idea 157: available teammates' eFG% weighted by ``passer``'s assist shares to them.

    ``efg``: each player's earlier eFG%, indexed by player id; the shares are renormalised over
    the available scorers.
    """
    part = network[(network["passer_id"] == passer) & network["scorer_id"].isin(list(available))]
    if part.empty:
        return float("nan")
    weights = part["share"] / part["share"].sum()
    return float((weights * efg.reindex(part["scorer_id"]).to_numpy()).sum())
