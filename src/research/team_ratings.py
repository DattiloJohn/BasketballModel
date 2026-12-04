"""Moneyline features (200-ideas report, section D: 62, 73-75, 77-79, 82-84; and 120).

Team-level ideas on ``silver.games``, ``silver.team_game`` and ``gold.team_schedule``. Every rating
is read before a game and updated after it, as ``team_strength.elo_ratings`` does:

* **62** :func:`luck_adjusted_points`: points with the opponent's threes and both teams' free
  throws at expected rates; :func:`pre_game_mean` rolls any per-game column forward.
* **73** :func:`schedule_spot_index`, **74** :func:`circadian_index`: one pre-registered index
  each in place of a family of columns.
* **75** :class:`FamilyComponents`: one principal component per feature family, fitted on the
  training rows only.
* **77** :func:`elo_variant` with ``roster_shift``: the summer carry-over moves with roster change.
* **78** :func:`offense_defense_ratings`: points-based offensive and defensive ratings.
* **79** :func:`glicko2_ratings`: Glicko-2, whose rating deviation measures early-season doubt.
* **82** :func:`playoff_leverage`: the change in playoff odds from a win against a loss.
* **83** :func:`series_state`: the playoff series before each game.
* **84** :class:`StyleClash`: a low-rank team × team factorisation of the model's residuals.
* **120** :func:`elo_variant` with ``k_early``: a K factor that decays with games played.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Final

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from src.features.team_strength import ELO, EloSettings, margin_multiplier

FloatArray = NDArray[np.float64]
TEAM_ORDER: Final[list[str]] = ["team_id", "game_date", "game_id"]


# ---------------------------------------------------------------- 62: luck-adjusted
def luck_adjusted_points(team_games: pd.DataFrame, fg3_pct: float, ft_pct: float) -> pd.DataFrame:
    """Idea 62: each team-game's points for and against with luck removed.

    The opponent's threes count at ``fg3_pct`` of their attempts (a defence controls attempts
    more than makes) and both teams' free throws at ``ft_pct``. Pass league rates from earlier
    seasons. ``team_games``: ``silver.team_game`` (``points_scored``, ``points_allowed``,
    ``fta``, ``ftm``, ``opp_fg3a``, ``opp_fg3m``, ``opp_fta``, ``opp_ftm`` and the possession
    inputs ``fga``, ``oreb``, ``tov``).

    Returns:
        The keys, ``adj_points_for``, ``adj_points_against`` and ``adj_net_per100``.
    """
    points_for = team_games["points_scored"] + team_games["fta"] * ft_pct - team_games["ftm"]
    against = (
        team_games["points_allowed"]
        + 3 * (team_games["opp_fg3a"] * fg3_pct - team_games["opp_fg3m"])
        + team_games["opp_fta"] * ft_pct
        - team_games["opp_ftm"]
    )
    possessions = (
        team_games["fga"] - team_games["oreb"] + team_games["tov"] + 0.44 * team_games["fta"]
    )
    return team_games[["game_id", "team_id", "game_date", "season"]].assign(
        adj_points_for=points_for,
        adj_points_against=against,
        adj_net_per100=100 * (points_for - against) / possessions,
    )


def pre_game_mean(frame: pd.DataFrame, column: str, window: int | None = None) -> pd.Series[float]:
    """The team's mean of ``column`` this season before each game (last ``window`` if given)."""
    rows = frame.sort_values(TEAM_ORDER)
    grouped = rows.groupby(["team_id", "season"])[column]
    if window is None:
        means = grouped.transform(lambda s: s.shift(1).expanding().mean())
    else:
        means = grouped.transform(lambda s: s.shift(1).rolling(window, min_periods=1).mean())
    return means.reindex(frame.index)


# ---------------------------------------------------------------- 73, 74: indices
REST_CLIP: Final[float] = 2.0
B2B_TRAVEL_WEIGHT: Final[float] = 0.5
MILES_SCALE: Final[float] = 5000.0
BODY_CLOCK_NORMAL: Final[float] = 19.5
"""A 7:30 pm tip-off on the team's own clock: no circadian cost."""


def schedule_spot_index(games: pd.DataFrame) -> pd.Series[float]:
    """Idea 73: one pre-registered schedule index from the home side (positive favours home).

    ``clip(rest_days_diff, ±2) / 2``, minus half the gap in back-to-backs with travel, minus the
    gap in miles over the last 7 days over 5,000 (``gold.team_schedule`` columns, home and away).
    """
    rest = games["rest_days_diff"].clip(-REST_CLIP, REST_CLIP) / REST_CLIP
    b2b = games["home_b2b_with_travel"].astype(float) - games["away_b2b_with_travel"].astype(float)
    miles = (games["home_travel_miles_7d"] - games["away_travel_miles_7d"]) / MILES_SCALE
    return rest - B2B_TRAVEL_WEIGHT * b2b - miles


def circadian_index(games: pd.DataFrame) -> pd.Series[float]:
    """Idea 74: home minus away of tz_shift × (body-clock tip hour − 19.5) / 3.

    A team that flew east (positive shift) and tips early on its own clock, or west and tips
    late, plays away from its rhythm; the index is the home side's edge in that.
    """

    def cost(side: str) -> pd.Series[float]:
        hour = games[f"{side}_body_clock_tip_hour"] - BODY_CLOCK_NORMAL
        return -(games[f"{side}_tz_shift"] * hour).abs() / 3

    return cost("home") - cost("away")


# ---------------------------------------------------------------- 75: one component per family
class FamilyComponents:
    """Idea 75: the first principal component of each family, fitted on training rows only.

    Columns are standardised and missing values filled with the training medians, so a
    test row never changes the transform.
    """

    def __init__(self, families: Mapping[str, Sequence[str]]) -> None:
        """Store each family's columns."""
        self.families = {name: list(columns) for name, columns in families.items()}
        self.medians: dict[str, pd.Series[float]] = {}
        self.fitted: dict[str, tuple[StandardScaler, PCA]] = {}

    def fit(self, train: pd.DataFrame) -> FamilyComponents:
        """Fit each family's scaler and one-component PCA on ``train``."""
        for name, columns in self.families.items():
            medians = train[columns].median()
            values = train[columns].fillna(medians)
            scaler = StandardScaler().fit(values)
            pca = PCA(n_components=1).fit(scaler.transform(values))
            self.medians[name], self.fitted[name] = medians, (scaler, pca)
        return self

    def transform(self, rows: pd.DataFrame) -> pd.DataFrame:
        """One column per family, ``pc_<family>``."""
        out = {}
        for name, columns in self.families.items():
            scaler, pca = self.fitted[name]
            values = scaler.transform(rows[columns].fillna(self.medians[name]))
            out[f"pc_{name}"] = pca.transform(values)[:, 0]
        return pd.DataFrame(out, index=rows.index)


# ---------------------------------------------------------------- 77, 120: Elo variants
@dataclass(frozen=True)
class EloVariant:
    """Idea 77 (``roster_weight``) and idea 120 (``k_early``, ``k_half_life``) on the adopted Elo."""

    settings: EloSettings = ELO
    k_early: float | None = None
    """K at a team's first game of the season, decaying to ``settings.k_factor`` (120)."""
    k_half_life: float = 10.0
    """Games for the extra K to halve (120)."""
    roster_weight: float = 0.0
    """Elo points per unit of roster shift added at each new season (77)."""

    def k_factor(self, games_played: int) -> float:
        """K for a team that has played ``games_played`` games this season."""
        base = self.settings.k_factor
        if self.k_early is None:
            return base
        return float(base + (self.k_early - base) * 0.5 ** (games_played / self.k_half_life))


def _new_season(
    ratings: dict[int, float],
    variant: EloVariant,
    season: int,
    roster_shift: Mapping[tuple[int, int], float],
) -> dict[int, float]:
    mean, keep = variant.settings.mean_rating, 1 - variant.settings.season_reversion
    out = {team: mean + (rating - mean) * keep for team, rating in ratings.items()}
    for (shift_season, team), shift in roster_shift.items():
        if shift_season == season:
            out[team] = out.get(team, mean) + variant.roster_weight * shift
    return out


def elo_variant(
    games: pd.DataFrame,
    variant: EloVariant,
    roster_shift: Mapping[tuple[int, int], float] | None = None,
) -> pd.DataFrame:
    """Ideas 77 and 120: pre-game Elo with a roster-aware carry-over and a decaying K.

    ``games`` as ``team_strength.elo_ratings`` (in game order). ``roster_shift`` maps
    ``(season, team_id)`` to the change in the team's player value over the summer (incoming
    minus outgoing, from :mod:`src.research.availability`'s values), known before the season.
    With the default variant the output equals ``team_strength.elo_ratings``.
    """
    shifts = roster_shift or {}
    ratings: dict[int, float] = {}
    played: dict[int, int] = {}
    season: int | None = None
    settings = variant.settings
    output = np.empty((len(games), 3))
    rows = zip(
        games["season"], games["home_team_id"], games["away_team_id"], games["neutral_site"],
        games["home_score"], games["away_score"], games["played"], strict=True,
    )  # fmt: skip
    for position, (game_season, home, away, neutral, home_pts, away_pts, done) in enumerate(rows):
        if game_season != season:
            season = int(game_season)
            ratings, played = _new_season(ratings, variant, season, shifts), {}
        home_rating = ratings.setdefault(int(home), settings.mean_rating)
        away_rating = ratings.setdefault(int(away), settings.mean_rating)
        gap = home_rating - away_rating + (0.0 if neutral else settings.home_advantage)
        probability = 1 / (1 + 10 ** (-gap / 400))
        output[position] = (home_rating, away_rating, probability)
        if not done:
            continue
        home_won = home_pts > away_pts
        surprise = margin_multiplier(home_pts - away_pts, gap if home_won else -gap) * (
            float(home_won) - probability
        )
        ratings[int(home)] = home_rating + variant.k_factor(played.get(int(home), 0)) * surprise
        ratings[int(away)] = away_rating - variant.k_factor(played.get(int(away), 0)) * surprise
        played[int(home)] = played.get(int(home), 0) + 1
        played[int(away)] = played.get(int(away), 0) + 1
    return pd.DataFrame(
        output, columns=["home_elo_pre", "away_elo_pre", "elo_prob_home"], index=games.index
    )


# ---------------------------------------------------------------- 78: offence and defence
POINTS_K: Final[float] = 0.08
"""Share of a game's points surprise moved into a rating."""
HOME_POINTS: Final[float] = 2.5
LEAGUE_POINTS: Final[float] = 110.0
POINTS_REVERSION: Final[float] = 0.3


def offense_defense_ratings(
    games: pd.DataFrame, k: float = POINTS_K, home_points: float = HOME_POINTS
) -> pd.DataFrame:
    """Idea 78: pre-game offensive and defensive ratings in points, and the expected scores.

    Expected home points = league + home offence − away defence + half the home edge (and the
    mirror for the away side). After a game each rating moves ``k`` of its surprise; between
    seasons they revert :data:`POINTS_REVERSION` toward 0. ``games`` as ``elo_ratings``.
    """
    offence: dict[int, float] = {}
    defence: dict[int, float] = {}
    season: int | None = None
    output = np.empty((len(games), 2))
    rows = zip(
        games["season"], games["home_team_id"], games["away_team_id"], games["neutral_site"],
        games["home_score"], games["away_score"], games["played"], strict=True,
    )  # fmt: skip
    for position, (game_season, home, away, neutral, home_pts, away_pts, done) in enumerate(rows):
        if game_season != season:
            season = int(game_season)
            offence = {t: r * (1 - POINTS_REVERSION) for t, r in offence.items()}
            defence = {t: r * (1 - POINTS_REVERSION) for t, r in defence.items()}
        edge = 0.0 if neutral else home_points / 2
        h, a = int(home), int(away)
        expected_home = LEAGUE_POINTS + offence.get(h, 0.0) - defence.get(a, 0.0) + edge
        expected_away = LEAGUE_POINTS + offence.get(a, 0.0) - defence.get(h, 0.0) - edge
        output[position] = (expected_home, expected_away)
        if not done:
            continue
        home_surprise, away_surprise = home_pts - expected_home, away_pts - expected_away
        offence[h] = offence.get(h, 0.0) + k * home_surprise
        defence[a] = defence.get(a, 0.0) - k * home_surprise
        offence[a] = offence.get(a, 0.0) + k * away_surprise
        defence[h] = defence.get(h, 0.0) - k * away_surprise
    return pd.DataFrame(output, columns=["expected_home_points", "expected_away_points"],
                        index=games.index).assign(
        expected_margin=lambda f: f["expected_home_points"] - f["expected_away_points"]
    )  # fmt: skip


# ---------------------------------------------------------------- 79: Glicko-2
GLICKO_SCALE: Final[float] = 173.7178
GLICKO_START_RD: Final[float] = 200.0
GLICKO_START_VOLATILITY: Final[float] = 0.06
GLICKO_TAU: Final[float] = 0.5
GLICKO_DAILY_VOLATILITY_DAYS: Final[float] = 3.0
"""Days that count as one rating period of inactivity (the deviation grows with time off)."""


@dataclass
class GlickoState:
    """One team's Glicko-2 state on the Glicko-2 scale."""

    mu: float = 0.0
    phi: float = GLICKO_START_RD / GLICKO_SCALE
    sigma: float = GLICKO_START_VOLATILITY


def _g(phi: float) -> float:
    return float(1 / np.sqrt(1 + 3 * phi**2 / np.pi**2))


def _new_volatility(state: GlickoState, delta: float, v: float) -> float:
    a = np.log(state.sigma**2)

    def f(x: float) -> float:
        ex = np.exp(x)
        return float(
            ex * (delta**2 - state.phi**2 - v - ex) / (2 * (state.phi**2 + v + ex) ** 2)
            - (x - a) / GLICKO_TAU**2
        )

    low = a
    high = np.log(delta**2 - state.phi**2 - v) if delta**2 > state.phi**2 + v else a - GLICKO_TAU
    while delta**2 <= state.phi**2 + v and f(high) < 0:
        high -= GLICKO_TAU
    f_low, f_high = f(low), f(high)
    for _ in range(60):
        mid = high + (high - low) * f_high / (f_low - f_high)
        f_mid = f(mid)
        if f_mid * f_high <= 0:
            low, f_low = high, f_high
        else:
            f_low /= 2
        high, f_high = mid, f_mid
        if abs(high - low) < 1e-6:
            break
    return float(np.exp(low / 2))


def glicko2_update(state: GlickoState, opponent: GlickoState, score: float) -> GlickoState:
    """One game's Glicko-2 update (a rating period of one game)."""
    g = _g(opponent.phi)
    expected = 1 / (1 + np.exp(-g * (state.mu - opponent.mu)))
    v = 1 / (g**2 * expected * (1 - expected))
    delta = v * g * (score - expected)
    sigma = _new_volatility(state, delta, v)
    phi_star = np.sqrt(state.phi**2 + sigma**2)
    phi = 1 / np.sqrt(1 / phi_star**2 + 1 / v)
    mu = state.mu + phi**2 * g * (score - expected)
    return GlickoState(float(mu), float(phi), sigma)


def _age(state: GlickoState, days: float) -> GlickoState:
    periods = max(days, 0.0) / GLICKO_DAILY_VOLATILITY_DAYS
    phi = min(np.sqrt(state.phi**2 + periods * state.sigma**2), GLICKO_START_RD / GLICKO_SCALE)
    return GlickoState(state.mu, float(phi), state.sigma)


def glicko2_ratings(games: pd.DataFrame) -> pd.DataFrame:
    """Idea 79: pre-game Glicko-2 rating and deviation (Glicko scale) for both teams.

    ``games`` as ``elo_ratings`` plus ``game_date``. The deviation grows with days off (capped
    at the starting 200) and shrinks with each game: a new season's first games carry more
    doubt, which a model can read as an input.
    """
    states: dict[int, GlickoState] = {}
    last_played: dict[int, pd.Timestamp] = {}
    output = np.empty((len(games), 4))
    rows = zip(
        pd.to_datetime(games["game_date"]), games["home_team_id"], games["away_team_id"],
        games["home_score"], games["away_score"], games["played"], strict=True,
    )  # fmt: skip
    for position, (date, home, away, home_pts, away_pts, done) in enumerate(rows):
        h, a = int(home), int(away)
        for team in (h, a):
            previous = last_played.get(team)
            gap = (date - previous).days if previous is not None else 0.0
            states[team] = _age(states.get(team, GlickoState()), float(gap))
        sh, sa = states[h], states[a]
        output[position] = (
            1500 + GLICKO_SCALE * sh.mu, GLICKO_SCALE * sh.phi,
            1500 + GLICKO_SCALE * sa.mu, GLICKO_SCALE * sa.phi,
        )  # fmt: skip
        if not done:
            continue
        home_score = float(home_pts > away_pts)
        states[h] = glicko2_update(sh, sa, home_score)
        states[a] = glicko2_update(sa, sh, 1 - home_score)
        last_played[h] = last_played[a] = date
    return pd.DataFrame(
        output, columns=["home_glicko", "home_glicko_rd", "away_glicko", "away_glicko_rd"],
        index=games.index,
    )  # fmt: skip


# ---------------------------------------------------------------- 82: leverage
PLAYOFF_SPOTS: Final[int] = 6
"""Seeds that qualify directly (the play-in decides 7-10 from 2020-21)."""


def _playoff_odds(
    wins: Mapping[int, float],
    remaining: pd.DataFrame,
    conference: Mapping[int, str],
    spots: int,
    draws: FloatArray,
) -> dict[int, float]:
    """Share of simulations in which each team finishes in its conference's top ``spots``."""
    home_won = draws < remaining["p_home"].to_numpy()[None, :]
    teams = sorted(wins)
    index = {team: i for i, team in enumerate(teams)}
    totals = np.tile(np.array([wins[t] for t in teams], dtype=float), (len(draws), 1))
    for j, (home, away) in enumerate(zip(remaining["home_team_id"], remaining["away_team_id"],
                                         strict=True)):  # fmt: skip
        totals[:, index[int(home)]] += home_won[:, j]
        totals[:, index[int(away)]] += ~home_won[:, j]
    totals += np.random.default_rng(0).random(totals.shape) * 1e-3  # random tiebreaks
    made = np.zeros(len(teams))
    for name in set(conference.values()):
        members = [index[t] for t in teams if conference[t] == name]
        ranks = (-totals[:, members]).argsort(axis=1).argsort(axis=1)
        made[members] = (ranks < spots).mean(axis=0)
    return {team: float(made[index[team]]) for team in teams}


def playoff_leverage(
    wins: Mapping[int, float],
    remaining: pd.DataFrame,
    conference: Mapping[int, str],
    spots: int = PLAYOFF_SPOTS,
    simulations: int = 2000,
    seed: int = 0,
) -> pd.DataFrame:
    """Idea 82: for tonight's game (``remaining``' first row), P(playoffs | win) − P(| loss).

    ``wins``: each team's wins before tonight; ``remaining``: every unplayed game of the season
    in order, tonight's first, with ``home_team_id``, ``away_team_id`` and a pre-game
    ``p_home`` (Elo's). The same random draws are used for both outcomes.
    """
    rng = np.random.default_rng(seed)
    draws = rng.random((simulations, len(remaining)))
    home, away = int(remaining["home_team_id"].iloc[0]), int(remaining["away_team_id"].iloc[0])
    rows = []
    for home_wins in (True, False):
        p_home = remaining["p_home"].to_numpy(dtype=float, copy=True)
        p_home[0] = 1.0 if home_wins else 0.0
        forced = remaining.assign(p_home=p_home)
        odds = _playoff_odds(wins, forced, conference, spots, draws)
        rows.append((odds[home], odds[away]))
    (home_if_win, away_if_loss), (home_if_loss, away_if_win) = rows
    return pd.DataFrame(
        {"team_id": [home, away],
         "leverage": [home_if_win - home_if_loss, away_if_win - away_if_loss]}
    )  # fmt: skip


# ---------------------------------------------------------------- 83: series state
def series_state(games: pd.DataFrame) -> pd.DataFrame:
    """Idea 83: each playoff game's series state before it, from the home side.

    ``games``: ``silver.games`` (``game_id``, ``game_date``, ``season``, ``season_type``,
    ``home_team_id``, ``away_team_id``, ``home_score``, ``away_score``). A series is the
    playoff games of one season between the same two teams.

    Returns:
        ``series_game`` (1-7), ``home_series_wins``, ``away_series_wins``,
        ``home_series_margin`` (the home side's points margin so far) and ``home_lost_last``.
    """
    playoffs = games[games["season_type"] == "Playoffs"].sort_values(["game_date", "game_id"])
    pair = (
        playoffs[["home_team_id", "away_team_id"]].min(axis=1).astype(str)
        + "-"
        + playoffs[["home_team_id", "away_team_id"]].max(axis=1).astype(str)
    )
    rows = []
    for _, series in playoffs.groupby([playoffs["season"], pair], sort=False):
        wins: dict[int, int] = {}
        margin: dict[int, float] = {}
        last_winner: int | None = None
        columns = ("game_id", "home_team_id", "away_team_id", "home_score", "away_score")
        games_in_order = zip(*(series[c].tolist() for c in columns), strict=True)
        for number, (game_id, home, away, home_score, away_score) in enumerate(games_in_order, 1):
            rows.append({
                "game_id": game_id, "series_game": number,
                "home_series_wins": wins.get(home, 0), "away_series_wins": wins.get(away, 0),
                "home_series_margin": margin.get(home, 0.0),
                "home_lost_last": last_winner is not None and last_winner != home,
            })  # fmt: skip
            diff = float(home_score) - float(away_score)
            last_winner = home if diff > 0 else away
            wins[last_winner] = wins.get(last_winner, 0) + 1
            margin[home] = margin.get(home, 0.0) + diff
            margin[away] = margin.get(away, 0.0) - diff
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- 84: style clash
class StyleClash:
    """Idea 84: residual ≈ u_home · v_away, a rank-``rank`` factorisation fit by ridge ALS.

    Fit on training games only (``home_team_id``, ``away_team_id``, ``residual``: the outcome
    minus the base model's probability); a pair never seen predicts from the shrunk factors.
    """

    def __init__(self, rank: int = 2, l2: float = 20.0, iterations: int = 30, seed: int = 0):
        """Store the settings."""
        self.rank, self.l2, self.iterations, self.seed = rank, l2, iterations, seed
        self.home_factors: dict[int, FloatArray] = {}
        self.away_factors: dict[int, FloatArray] = {}

    def _solve(
        self, rows: pd.DataFrame, fixed: dict[int, FloatArray], key: str, other: str
    ) -> dict[int, FloatArray]:
        out = {}
        for team, games in rows.groupby(key):
            design = np.array([fixed[int(t)] for t in games[other]])
            target = games["residual"].to_numpy(dtype=float)
            gram = design.T @ design + self.l2 * np.eye(self.rank)
            out[int(str(team))] = np.linalg.solve(gram, design.T @ target)
        return out

    def fit(self, train: pd.DataFrame) -> StyleClash:
        """Alternate ridge solves for the home and away factors."""
        rng = np.random.default_rng(self.seed)
        teams = sorted(set(train["home_team_id"]) | set(train["away_team_id"]))
        self.away_factors = {int(t): rng.normal(0, 0.1, self.rank) for t in teams}
        self.home_factors = {int(t): np.zeros(self.rank) for t in teams}
        for _ in range(self.iterations):
            self.home_factors |= self._solve(
                train, self.away_factors, "home_team_id", "away_team_id"
            )
            self.away_factors |= self._solve(
                train, self.home_factors, "away_team_id", "home_team_id"
            )
        return self

    def predict(self, games: pd.DataFrame) -> FloatArray:
        """The predicted residual of each game (0 for a team not seen in training)."""
        zero = np.zeros(self.rank)
        return np.array(
            [
                float(self.home_factors.get(int(h), zero) @ self.away_factors.get(int(a), zero))
                for h, a in zip(games["home_team_id"], games["away_team_id"], strict=True)
            ]
        )
