"""Tests for src.research.team_ratings (200-ideas section D and idea 120). Synthetic games only."""

from __future__ import annotations

import unittest
from typing import Any

import numpy as np
import pandas as pd

from src.features.team_strength import elo_ratings
from src.research import team_ratings as tr


def _at(frame: pd.DataFrame, key: object, column: str) -> Any:
    return frame[column].to_dict()[key]


def _games(n: int = 300, teams: int = 6, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    strength = np.linspace(-6, 6, teams)
    rows = []
    for i in range(n):
        home, away = rng.choice(teams, 2, replace=False)
        margin = strength[home] - strength[away] + 2 + rng.normal(0, 12)
        rows.append(
            {
                "game_id": f"{i:04d}",
                "game_date": pd.Timestamp("2022-10-20") + pd.Timedelta(days=i // 3),
                "season": 2022 if i < n // 2 else 2023,
                "home_team_id": int(home),
                "away_team_id": int(away),
                "neutral_site": False,
                "home_score": 110 + round(margin / 2),
                "away_score": 110 - round(margin / 2) - (1 if round(margin) == 0 else 0),
                "played": True,
            }
        )
    return pd.DataFrame(rows)


def _changed_last_result(games: pd.DataFrame) -> pd.DataFrame:
    changed = games.copy()
    changed.loc[changed.index[-1], ["home_score", "away_score"]] = [150, 80]
    return changed


class TestEloVariants(unittest.TestCase):
    def test_the_default_variant_is_the_adopted_elo(self) -> None:
        games = _games()
        pd.testing.assert_frame_equal(tr.elo_variant(games, tr.EloVariant()), elo_ratings(games))

    def test_a_decaying_k_moves_early_games_more(self) -> None:
        variant = tr.EloVariant(k_early=60.0)
        self.assertAlmostEqual(variant.k_factor(0), 60.0)
        self.assertAlmostEqual(variant.k_factor(10), 40.0)
        out = tr.elo_variant(_games(), variant)
        self.assertFalse(np.allclose(out["home_elo_pre"], elo_ratings(_games())["home_elo_pre"]))

    def test_the_roster_shift_moves_a_team_at_the_new_season(self) -> None:
        games = _games()
        first_2023 = int(np.flatnonzero(games["season"].to_numpy() == 2023)[0])
        team = int(games["home_team_id"].to_numpy()[first_2023])
        out = tr.elo_variant(games, tr.EloVariant(roster_weight=10.0), {(2023, team): 3.0})
        base = elo_ratings(games)
        shift = out["home_elo_pre"].to_numpy() - base["home_elo_pre"].to_numpy()
        self.assertAlmostEqual(float(shift[first_2023]), 30.0)

    def test_tonights_result_never_enters_tonights_rating(self) -> None:
        games = _games()
        for compute in (
            lambda g: tr.elo_variant(g, tr.EloVariant(k_early=50.0)),
            tr.offense_defense_ratings,
            tr.glicko2_ratings,
        ):
            before, after = compute(games), compute(_changed_last_result(games))
            pd.testing.assert_series_equal(before.iloc[-1], after.iloc[-1])


class TestOtherRatings(unittest.TestCase):
    def test_offence_and_defence_find_the_better_teams(self) -> None:
        games = _games(n=900)
        out = tr.offense_defense_ratings(games)
        late = games.index >= 600
        strong = games["home_team_id"] == 5
        weak = games["home_team_id"] == 0
        self.assertGreater(out.loc[late & strong, "expected_margin"].mean(),
                           out.loc[late & weak, "expected_margin"].mean())  # fmt: skip

    def test_glicko_deviation_falls_with_games_and_grows_with_rest(self) -> None:
        games = _games()
        out = tr.glicko2_ratings(games)
        self.assertAlmostEqual(float(out["home_glicko_rd"].iloc[0]), tr.GLICKO_START_RD)
        self.assertLess(float(out["home_glicko_rd"].iloc[-1]), 120.0)
        state = tr.GlickoState(phi=0.3)
        self.assertGreater(tr._age(state, 30).phi, state.phi)

    def test_a_glicko_win_raises_the_rating(self) -> None:
        state = tr.GlickoState()
        won = tr.glicko2_update(state, tr.GlickoState(), 1.0)
        lost = tr.glicko2_update(state, tr.GlickoState(), 0.0)
        self.assertGreater(won.mu, 0)
        self.assertLess(lost.mu, 0)
        self.assertLess(won.phi, state.phi)


class TestLuckAndIndices(unittest.TestCase):
    def test_luck_adjusted_points(self) -> None:
        team_games = pd.DataFrame(
            {"game_id": ["1"], "team_id": [1], "game_date": [pd.Timestamp("2024-11-01")],
             "season": [2024], "points_scored": [100], "points_allowed": [110], "fta": [20],
             "ftm": [20], "opp_fg3a": [40], "opp_fg3m": [20], "opp_fta": [10], "opp_ftm": [5],
             "fga": [85], "oreb": [10], "tov": [15]}
        )  # fmt: skip
        out = tr.luck_adjusted_points(team_games, fg3_pct=0.35, ft_pct=0.8).iloc[0]
        self.assertAlmostEqual(float(out["adj_points_for"]), 96.0)
        self.assertAlmostEqual(float(out["adj_points_against"]), 110 + 3 * (14 - 20) + 3)

    def test_pre_game_mean_reads_earlier_games(self) -> None:
        frame = pd.DataFrame(
            {"team_id": 1, "season": [2024, 2024, 2024, 2025], "game_id": ["a", "b", "c", "d"],
             "game_date": pd.date_range("2024-11-01", periods=4), "x": [1.0, 3.0, 5.0, 7.0]}
        )  # fmt: skip
        means = tr.pre_game_mean(frame, "x")
        self.assertTrue(np.isnan(means.iloc[0]))
        self.assertEqual(means.tolist()[1:3], [1.0, 2.0])
        self.assertTrue(np.isnan(means.iloc[3]))  # a new season starts empty

    def test_indices_are_antisymmetric(self) -> None:
        games = pd.DataFrame(
            {"rest_days_diff": [3.0], "home_b2b_with_travel": [0], "away_b2b_with_travel": [1],
             "home_travel_miles_7d": [500.0], "away_travel_miles_7d": [3000.0],
             "home_tz_shift": [0.0], "away_tz_shift": [3.0], "home_body_clock_tip_hour": [19.5],
             "away_body_clock_tip_hour": [16.5]}
        )  # fmt: skip
        self.assertAlmostEqual(float(tr.schedule_spot_index(games).iloc[0]), 1 + 0.5 + 0.5)
        self.assertAlmostEqual(float(tr.circadian_index(games).iloc[0]), 3.0)

    def test_the_circadian_index_charges_only_the_team_off_its_rhythm(self) -> None:
        # the home side: flew east and tips early, or west and late (bad); east-late, west-early
        games = pd.DataFrame(
            {"home_tz_shift": [3.0, -3.0, 3.0, -3.0], "away_tz_shift": 0.0,
             "home_body_clock_tip_hour": [16.5, 22.5, 22.5, 16.5], "away_body_clock_tip_hour": 19.5}
        )  # fmt: skip
        self.assertEqual(tr.circadian_index(games).tolist(), [-3.0, -3.0, 3.0, 3.0])


class TestFamilyComponents(unittest.TestCase):
    def test_a_test_row_never_changes_the_transform(self) -> None:
        rng = np.random.default_rng(3)
        frame = pd.DataFrame(rng.normal(size=(200, 4)), columns=["a", "b", "c", "d"])
        frame["b"] = frame["a"] * 0.9 + rng.normal(0, 0.1, 200)
        families = {"one": ["a", "b"], "two": ["c", "d"]}
        train, test = frame.iloc[:150], frame.iloc[150:]
        first = tr.FamilyComponents(families).fit(train).transform(test)
        extreme = test.copy()
        extreme.iloc[0] = 1e6
        second = tr.FamilyComponents(families).fit(train).transform(extreme)
        pd.testing.assert_frame_equal(first.iloc[1:], second.iloc[1:])
        self.assertEqual(list(first.columns), ["pc_one", "pc_two"])


class TestSeasonStakes(unittest.TestCase):
    def test_leverage_is_positive_for_a_bubble_team_and_zero_when_settled(self) -> None:
        wins = {1: 50.0, 2: 40.0, 3: 40.0, 4: 10.0}
        conference = dict.fromkeys(wins, "East")
        remaining = pd.DataFrame(
            {"home_team_id": [2, 3, 2], "away_team_id": [3, 4, 4], "p_home": 0.5}
        )
        out = tr.playoff_leverage(wins, remaining, conference, spots=2).set_index("team_id")
        self.assertGreater(float(_at(out, 2, "leverage")), 0.3)
        self.assertGreater(float(_at(out, 3, "leverage")), 0.3)
        settled = tr.playoff_leverage(
            wins, remaining.iloc[[1, 0, 2]].reset_index(drop=True), conference, spots=2
        ).set_index("team_id")
        self.assertEqual(float(_at(settled, 4, "leverage")), 0.0)

    def test_series_state(self) -> None:
        games = pd.DataFrame(
            {"game_id": ["p1", "p2", "p3", "r1"], "season": 2024,
             "game_date": pd.to_datetime(["2025-04-20", "2025-04-22", "2025-04-25", "2025-03-01"]),
             "season_type": ["Playoffs"] * 3 + ["Regular Season"],
             "home_team_id": [1, 1, 2, 1], "away_team_id": [2, 2, 1, 2],
             "home_score": [100, 90, 110, 100], "away_score": [95, 99, 100, 99]}
        )  # fmt: skip
        out = tr.series_state(games).set_index("game_id")
        self.assertEqual(out["series_game"].tolist(), [1, 2, 3])
        self.assertEqual(int(_at(out, "p3", "home_series_wins")), 1)  # team 2 won game 2
        self.assertEqual(int(_at(out, "p3", "away_series_wins")), 1)
        self.assertEqual(float(_at(out, "p3", "home_series_margin")), -5 + 9)
        self.assertFalse(bool(_at(out, "p3", "home_lost_last")))
        self.assertTrue(bool(_at(out, "p2", "home_lost_last")) is False)


class TestStyleClash(unittest.TestCase):
    def test_it_recovers_a_planted_pair_effect(self) -> None:
        rng = np.random.default_rng(4)
        n = 4000
        home = rng.integers(0, 8, n)
        away = rng.integers(0, 8, n)
        planted = np.where((home % 2 == 0) & (away % 2 == 1), 0.1, -0.02)
        train = pd.DataFrame(
            {"home_team_id": home, "away_team_id": away,
             "residual": planted + rng.normal(0, 0.3, n)}
        )  # fmt: skip
        model = tr.StyleClash(rank=1, l2=5.0).fit(train)
        test = pd.DataFrame({"home_team_id": [0, 1], "away_team_id": [1, 0]})
        clash, other = model.predict(test)
        self.assertGreater(clash, other)
        unseen = model.predict(pd.DataFrame({"home_team_id": [99], "away_team_id": [0]}))
        self.assertEqual(float(unseen[0]), 0.0)


if __name__ == "__main__":
    unittest.main()
