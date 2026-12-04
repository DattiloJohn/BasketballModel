"""Tests for src.modeling.prop_backtest: sides, edges, settlement and the honest test."""

from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from src.modeling import prop_backtest as bt


def _games(
    rows: list[tuple[float, str]], season: int = 2024, decimal: float = 1.91
) -> pd.DataFrame:
    """Games with the model's P(over), the outcome and flat decimal prices on both sides."""
    n = len(rows)
    return pd.DataFrame(
        {
            "game_date": pd.Timestamp(f"{season}-01-01") + pd.to_timedelta(np.arange(n), unit="D"),
            "season": season,
            "model_p_over": [p for p, _ in rows],
            "outcome": [o for _, o in rows],
            "median_over_decimal": decimal,
            "median_under_decimal": decimal,
            "best_over_american": -105,
            "best_under_american": -105,
        }
    )


class TestSettlement(unittest.TestCase):
    def test_a_winning_over_pays_the_price_minus_the_stake(self) -> None:
        bets = bt.value_bets(_games([(0.7, "over")]), 0.0, "over")
        self.assertAlmostEqual(float(bets["profit"].iloc[0]), 0.91)

    def test_a_losing_bet_loses_the_unit(self) -> None:
        bets = bt.value_bets(_games([(0.7, "under")]), 0.0, "over")
        self.assertEqual(float(bets["profit"].iloc[0]), -1.0)

    def test_an_under_bet_wins_on_an_under(self) -> None:
        bets = bt.value_bets(_games([(0.2, "under")]), 0.0, "under")
        self.assertAlmostEqual(float(bets["profit"].iloc[0]), 0.91)

    def test_a_push_is_refunded(self) -> None:
        bets = bt.value_bets(_games([(0.7, "push")]), 0.0, "over")
        self.assertEqual(float(bets["profit"].iloc[0]), 0.0)

    def test_both_sides_takes_the_larger_edge(self) -> None:
        bets = bt.value_bets(_games([(0.75, "over"), (0.2, "under")]), 0.0, "both")
        self.assertEqual(bets["bet_over"].tolist(), [True, False])

    def test_the_edge_threshold_excludes_small_edges(self) -> None:
        games = _games([(0.55, "over"), (0.70, "over")])
        self.assertEqual(len(bt.value_bets(games, 0.0, "over")), 2)
        self.assertEqual(len(bt.value_bets(games, 0.10, "over")), 1)

    def test_the_best_price_pays_more_than_the_median_price(self) -> None:
        games = _games([(0.7, "over")], decimal=1.80)
        median = bt.value_bets(games, 0.0, "over", "median")["profit"].iloc[0]
        best = bt.value_bets(games, 0.0, "over", "best")["profit"].iloc[0]
        self.assertGreater(best, median)

    def test_american_odds_convert_to_decimal(self) -> None:
        decimal = bt.american_to_decimal(pd.Series([100.0, -200.0, 150.0]))
        np.testing.assert_allclose(decimal, [2.0, 1.5, 2.5])


class TestTable(unittest.TestCase):
    def test_the_table_has_every_side_and_edge(self) -> None:
        rng = np.random.default_rng(0)
        rows = [
            (float(rng.uniform(0.3, 0.7)), str(rng.choice(["over", "under"]))) for _ in range(300)
        ]
        table = bt.value_bet_table(_games(rows), edges=(0.0, 0.05))
        self.assertEqual(len(table), 6)
        self.assertTrue((table["roi_low"] <= table["roi_high"]).all())

    def test_no_bets_gives_nan_not_an_error(self) -> None:
        result = bt.bet_result(bt.value_bets(_games([(0.5, "over")]), 0.5, "over"), "over", 0.5)
        self.assertEqual(result.bets, 0)
        self.assertTrue(np.isnan(result.roi_pct))


class TestHonestTest(unittest.TestCase):
    def _season(self, season: int, over_wins: bool, n: int = 400) -> pd.DataFrame:
        outcome = "over" if over_wins else "under"
        return _games([(0.8, outcome)] * n, season=season)

    def test_the_setting_is_chosen_on_the_previous_season(self) -> None:
        bettable = {2023: self._season(2023, True), 2024: self._season(2024, False)}
        result = bt.choose_then_bet(bettable, bet_seasons=(2024,), min_bets=100)[0]
        self.assertEqual(result.chosen_side, "over")
        assert result.result is not None
        self.assertLess(result.result.roi_pct, 0)  # it lost in the season it was bet

    def test_no_setting_that_made_money_means_no_bets(self) -> None:
        bettable = {2023: self._season(2023, False), 2024: self._season(2024, True)}
        result = bt.choose_then_bet(bettable, bet_seasons=(2024,), min_bets=100)[0]
        self.assertIsNone(result.chosen_side)
        self.assertIsNone(result.result)

    def test_too_few_bets_are_never_chosen(self) -> None:
        bettable = {2023: self._season(2023, True, n=20), 2024: self._season(2024, True)}
        result = bt.choose_then_bet(bettable, bet_seasons=(2024,), min_bets=100)[0]
        self.assertIsNone(result.chosen_side)

    def test_the_bet_season_cannot_change_the_choice(self) -> None:
        early = {2023: self._season(2023, True), 2024: self._season(2024, False)}
        late = {2023: self._season(2023, True), 2024: self._season(2024, True)}
        one = bt.choose_then_bet(early, bet_seasons=(2024,), min_bets=100)[0]
        two = bt.choose_then_bet(late, bet_seasons=(2024,), min_bets=100)[0]
        self.assertEqual((one.chosen_side, one.chosen_edge), (two.chosen_side, two.chosen_edge))


if __name__ == "__main__":
    unittest.main()
