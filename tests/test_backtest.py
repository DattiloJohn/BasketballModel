"""Tests for src.modeling.backtest: the betting rule, the tables and choose-then-bet."""

from __future__ import annotations

import unittest

import pandas as pd

from src.features import feature_sets
from src.modeling import backtest, win_model
from src.modeling.backtest import BacktestSettings, BetSetting


def _games(*rows: tuple[float, float, float, int]) -> pd.DataFrame:
    """Rows of (model home probability, home decimal odds, away decimal odds, home won)."""
    frame = pd.DataFrame(rows, columns=["p_home", "close_home_dec", "close_away_dec", "home_win"])
    frame["close_home_prob_novig"] = 0.5
    frame["season"] = 2024
    return frame


class TestBettingRule(unittest.TestCase):
    def test_bets_the_side_with_the_larger_edge_and_settles_at_the_odds(self) -> None:
        games = _games(
            (0.60, 2.0, 1.9, 1),  # home edge 0.10: bet home, wins 100
            (0.30, 2.0, 1.9, 1),  # away edge 0.17: bet away, loses 100
            (0.50, 1.9, 1.9, 1),  # no edge over the vig: no bet
        )
        result = backtest.value_bets(games, min_edge=0.0, stake=100.0)
        self.assertEqual(result.n_bets, 2)
        self.assertEqual(result.record, "1-1")
        self.assertEqual(result.profit, 0.0)

    def test_min_edge_and_band_filter_bets(self) -> None:
        games = _games((0.60, 2.0, 1.9, 1), (0.80, 1.5, 2.8, 1))
        self.assertEqual(backtest.value_bets(games, 0.12, 100.0).n_bets, 1)
        self.assertEqual(backtest.value_bets(games, 0.0, 100.0, band=(0.35, 0.65)).n_bets, 1)

    def test_roi_and_its_standard_error(self) -> None:
        games = _games((0.6, 2.0, 1.9, 1), (0.6, 2.0, 1.9, 0))
        result = backtest.value_bets(games, 0.0, 100.0)
        self.assertEqual(result.roi_pct, 0.0)
        self.assertAlmostEqual(result.roi_se_pct, 100.0)

    def test_bet_every_home_team(self) -> None:
        games = _games((0.5, 2.0, 1.9, 1), (0.5, 2.0, 1.9, 0))
        self.assertEqual(backtest.bet_all_home_roi_pct(games, 100.0), 0.0)

    def test_threshold_table_has_one_row_per_edge(self) -> None:
        games = _games((0.6, 2.0, 1.9, 1))
        table = backtest.value_bet_table(games, BacktestSettings(min_edges=(0.0, 0.05, 0.2)))
        self.assertEqual(table["n_bets"].tolist(), [1, 1, 0])


class TestBettableGames(unittest.TestCase):
    def test_games_without_a_close_are_dropped(self) -> None:
        predictions = pd.DataFrame({"game_id": ["a", "b"], "p_home": [0.6, 0.4]})
        odds = pd.DataFrame(
            {"game_id": ["a", "b"], "has_close": [True, False], "close_home_dec": [2.0, None],
             "close_away_dec": [1.9, None], "close_home_prob_novig": [0.5, None],
             "close_n_books": [7, None]}
        )  # fmt: skip
        self.assertEqual(backtest.bettable_games(predictions, odds)["game_id"].tolist(), ["a"])

    def test_no_close_at_all_is_an_error(self) -> None:
        predictions = pd.DataFrame({"game_id": ["a"], "p_home": [0.6]})
        odds = pd.DataFrame(
            {"game_id": ["z"], "has_close": [True], "close_home_dec": [2.0],
             "close_away_dec": [1.9], "close_home_prob_novig": [0.5], "close_n_books": [7]}
        )  # fmt: skip
        with self.assertRaises(ValueError):
            backtest.bettable_games(predictions, odds)


class TestChooseThenBet(unittest.TestCase):
    winning = _games(*[(0.6, 2.0, 1.9, 1)] * 3)
    losing = _games(*[(0.6, 2.0, 1.9, 0)] * 3)

    def test_a_setting_that_lost_is_not_carried_forward(self) -> None:
        grid = [BetSetting(band_low=0.0, band_high=1.0, min_edge=0.0)]
        self.assertIsNone(backtest.choose_setting(self.losing, grid, min_bets=1))

    def test_the_bet_season_never_informs_its_setting(self) -> None:
        grid = [
            BetSetting(band_low=0.0, band_high=1.0, min_edge=0.0),
            BetSetting(band_low=0.0, band_high=1.0, min_edge=0.5),
        ]
        result = backtest.choose_then_bet(
            {2023: self.winning, 2024: self.losing}, (2024,), grid=grid, min_bets=1
        )
        row = result.iloc[0]
        self.assertEqual(row["setting"], "no band, edge 0.00")
        self.assertEqual(row["choose_roi_pct"], 100.0)
        self.assertEqual(row["bet_roi_pct"], -100.0)

    def test_a_missing_choosing_season_is_an_error(self) -> None:
        with self.assertRaises(ValueError):
            backtest.choose_then_bet({2024: self.winning}, (2024,))


class TestBrierVersusMarket(unittest.TestCase):
    def test_per_season_and_pooled(self) -> None:
        games = _games((1.0, 2.0, 1.9, 1), (0.0, 2.0, 1.9, 1))
        table = backtest.brier_versus_market(games)
        self.assertEqual(table.loc["all", "model_brier"], 0.5)
        self.assertEqual(table.loc["all", "market_brier"], 0.25)


class TestComparisonCandidate(unittest.TestCase):
    def test_the_lineup_comparison_is_a_registered_candidate_that_adds_lineup14(self) -> None:
        compared = win_model.candidate(backtest.LINEUP_COMPARISON)
        adopted = win_model.candidate(win_model.FAMILY_BASELINE)
        self.assertEqual(compared.feature_set, f"{adopted.feature_set}+lineup14")
        self.assertNotEqual(backtest.LINEUP_COMPARISON, win_model.ADOPTED_MODEL)
        everything = win_model.candidate(backtest.ALL_COLUMNS_COMPARISON)
        self.assertEqual(everything.feature_set, feature_sets.ALL_COLUMNS_SET)


if __name__ == "__main__":
    unittest.main()
