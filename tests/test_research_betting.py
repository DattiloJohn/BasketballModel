"""Tests for src.research.betting (200-ideas sections J and K). Synthetic frames only."""

from __future__ import annotations

import unittest

import numpy as np
import pandas as pd
from scipy.special import expit, logit

from src.research import betting as bt


class TestLadder(unittest.TestCase):
    def _ladder(self) -> pd.DataFrame:
        return pd.DataFrame(
            {"player_id": [1, 1, 1, 2], "book": ["a", "a", "b", "a"], "mean": [20.0, 20.0, 20.0, 5.0],
             "alpha": 0.05, "line": [15.5, 20.0, 24.5, 4.5],
             "over_price": [-300.0, -110.0, 250.0, np.nan], "under_price": [220.0, -110.0, -350.0, -110.0]}
        )  # fmt: skip

    def test_chances_add_up_and_a_whole_line_pushes(self) -> None:
        edges = bt.ladder_edges(self._ladder())
        total = edges["p_over"] + edges["p_under"] + edges["p_push"]
        np.testing.assert_allclose(total, 1.0)
        self.assertGreater(float(edges["p_push"].iloc[1]), 0.0)
        self.assertAlmostEqual(float(edges["p_push"].iloc[0]), 0.0)
        self.assertTrue(np.isnan(edges["ev_over"].iloc[3]))

    def test_expected_value_matches_by_hand(self) -> None:
        edges = bt.ladder_edges(self._ladder())
        row = edges.iloc[1]
        expected = row["p_over"] * (100 / 110) - row["p_under"]
        self.assertAlmostEqual(float(row["ev_over"]), float(expected))

    def test_one_rung_per_player_game(self) -> None:
        best = bt.best_rungs(bt.ladder_edges(self._ladder()), ["player_id"], min_ev=-1.0)
        self.assertEqual(sorted(best["player_id"]), [1, 2])
        edges = bt.ladder_edges(self._ladder())
        top = edges[edges["player_id"] == 1][["ev_over", "ev_under"]].max().max()
        self.assertAlmostEqual(float(best.loc[best["player_id"] == 1, "ev"].iloc[0]), float(top))
        self.assertTrue(bt.best_rungs(edges, ["player_id"], min_ev=5.0).empty)


class TestMarketMove(unittest.TestCase):
    def test_a_column_the_market_learns_after_the_open_predicts_the_move(self) -> None:
        rng = np.random.default_rng(0)
        n = 3000
        news, noise = rng.normal(size=n), rng.normal(size=n)
        opening = rng.uniform(0.25, 0.75, n)
        close = expit(logit(opening) + 0.3 * news + rng.normal(0, 0.05, n))
        games = pd.DataFrame({"season": np.repeat([2021, 2022, 2023], n // 3),
                              "open_probability": opening, "close_probability": close,
                              "news": news, "noise": noise})  # fmt: skip
        seasons, coefficients = bt.market_move_regression(games, ["noise", "news"])
        self.assertTrue((seasons["r2"] > 0.8).all())
        self.assertEqual(coefficients.index[0], "news")
        self.assertLess(abs(float(coefficients["noise"])), 0.02)


class TestStaking(unittest.TestCase):
    def test_kelly_by_hand(self) -> None:
        stake = bt.kelly_fraction([0.55, 0.40], [2.0, 2.0], fraction=1.0)
        np.testing.assert_allclose(stake, [0.10, 0.0])
        self.assertAlmostEqual(float(bt.kelly_fraction([0.55], [2.0])[0]), 0.025)
        np.testing.assert_allclose(bt.uncertainty_threshold([0.0, 0.03], base=0.02), [0.02, 0.05])

    def test_bankroll_path_stakes_each_day_from_its_opening_bankroll(self) -> None:
        bets = pd.DataFrame(
            {"game_date": ["d1", "d1", "d2"], "probability": 0.6, "price": 100.0,
             "won": [1.0, 0.0, 0.5]}
        )  # fmt: skip
        path = bt.bankroll_path(bets, fraction=1.0, cap=0.1)
        # each stake is min(0.2, 0.1) = 0.1; day 1: +0.1 − 0.1; day 2: a push
        np.testing.assert_allclose(path["bankroll"], [1.0, 1.0])
        np.testing.assert_allclose(path["staked_share"], [0.2, 0.1])

    def test_a_day_of_many_losing_bets_never_stakes_the_whole_bankroll(self) -> None:
        bets = pd.DataFrame({"game_date": "d1", "probability": np.full(40, 0.7), "price": 100.0,
                             "won": 0.0})  # fmt: skip
        path = bt.bankroll_path(bets, fraction=1.0, cap=0.05, day_cap=0.25)
        self.assertAlmostEqual(float(path["staked_share"].iloc[0]), 0.25)
        self.assertAlmostEqual(float(path["bankroll"].iloc[0]), 0.75)

    def test_a_real_edge_grows_and_a_false_one_shrinks(self) -> None:
        n = 500
        good = bt.simulate_bankroll(np.full(n, 0.55), np.full(n, 0.55), np.full(n, 2.0))
        bad = bt.simulate_bankroll(np.full(n, 0.48), np.full(n, 0.55), np.full(n, 2.0))
        self.assertGreater(good["median"], 1.0)
        self.assertLess(bad["median"], 1.0)
        self.assertGreaterEqual(bad["lost_half"], good["lost_half"])


class TestExposure(unittest.TestCase):
    def test_a_games_stakes_are_capped(self) -> None:
        bets = pd.DataFrame({"game_id": ["a", "a", "b"], "stake": [0.04, 0.04, 0.03]})
        np.testing.assert_allclose(bt.cap_game_exposure(bets, cap=0.05), [0.025, 0.025, 0.03])

    def test_correlated_bets_carry_more_variance_and_are_scaled_down(self) -> None:
        stakes, decimal, p = [0.02, 0.02], [1.91, 1.91], [0.5, 0.5]
        corr = np.array([[1.0, 0.6], [0.6, 1.0]])
        independent = bt.same_game_variance(stakes, decimal, p, np.eye(2))
        correlated = bt.same_game_variance(stakes, decimal, p, corr)
        self.assertAlmostEqual(correlated / independent, 1.6)
        scaled = bt.scale_to_variance(stakes, decimal, p, corr)
        self.assertAlmostEqual(bt.same_game_variance(scaled, decimal, p, corr), independent)
        np.testing.assert_allclose(bt.scale_to_variance(stakes, decimal, p, np.eye(2)), stakes)


if __name__ == "__main__":
    unittest.main()
