"""Tests for dashboards/build_betting_roi_dashboard.py on hand-made games and prices.

No warehouse: the page data is built by hand, so every bet and its settlement can be worked out.
"""

from __future__ import annotations

import math
import tempfile
import unittest
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from dashboards import build_betting_roi_dashboard as rd
from dashboards import page_builder

BOOKS = [{"key": "a", "name": "A"}, {"key": "b", "name": "B"}]


def page_data() -> dict[str, Any]:
    """Four games, two books, two leads (60 and 0); chances in ten-thousandths."""
    return {
        "leads": [60, 0],
        "books": BOOKS,
        "games": {
            "id": ["001", "002", "003", "004"],
            "date": ["2024-01-01", "2024-01-01", "2025-05-02", "2025-11-03"],
            "season": [2023, 2023, 2024, 2025],
            "type": [0, 0, 2, 0],  # regular, regular, playoffs, regular
            "away": ["AAA", "BBB", "CCC", "DDD"],
            "home": ["EEE", "FFF", "GGG", "HHH"],
            "home_score": [105, 98, 110, 100],
            "away_score": [100, 110, 100, 101],
            "neutral": [0, 0, 0, 1],
        },
        "prices": {
            "moneyline": {
                # [lead][book] -> American price per game (0 = no price)
                "home": [[[-110, 150, -120, 100], [-105, 160, 0, 110]], [[-110, 150, -120, 100], [0, 0, 0, 0]]],
                "away": [[[-110, -170, 100, -120], [-115, -180, 0, -130]], [[-110, -170, 100, -120], [0, 0, 0, 0]]],
            },
        },
        "market": {
            "consensus": [[5000, 4000, 5500, 5000], [5000, 4000, 5500, 5000]],
            "close_home": [5000, 4000, 0, 5000],
        },
        "models": {"moneyline": []},
    }  # fmt: skip


class TestConversions(unittest.TestCase):
    def test_american_to_decimal(self) -> None:
        decimal = rd.american_to_decimal([150, -200, 100, 0])
        np.testing.assert_allclose(decimal[:3], [2.5, 1.5, 2.0])
        self.assertTrue(math.isnan(decimal[3]))

    def test_scaled_marks_missing_values_as_zero(self) -> None:
        self.assertEqual(rd.scaled([0.5, np.nan, 0.12346], 10_000), [5000, 0, 1235])

    def test_grid_aligns_prices_to_the_game_order(self) -> None:
        prices = pd.DataFrame(
            {
                "game_id": ["002", "001", "001"],
                "lead": [60, 60, 0],
                "bookmaker_key": ["a", "a", "b"],
                "home_price": [150, -110, 120],
            }
        )
        order = pd.Series(["001", "002", "003"])
        result = rd.grid(prices, order, ["a", "b"], "home_price", leads=(60, 0))
        self.assertEqual(result[0], [[-110, 150, 0], [0, 0, 0]])
        self.assertEqual(result[1], [[0, 0, 0], [120, 0, 0]])

    def test_lead_consensus_needs_enough_books(self) -> None:
        prices = pd.DataFrame(
            {
                "game_id": ["001"] * 3 + ["002"] * 2,
                "lead": [60] * 5,
                "bookmaker_key": ["a", "b", "c", "a", "b"],
                "home_prob_novig": [0.50, 0.52, 0.60, 0.4, 0.4],
            }
        )
        consensus = rd.lead_consensus(prices)
        self.assertEqual(consensus["game_id"].tolist(), ["001"])
        self.assertAlmostEqual(float(consensus["home_prob"].iloc[0]), 0.52)


class TestBets(unittest.TestCase):
    def test_best_price_and_the_first_book_on_a_tie(self) -> None:
        data = page_data()
        best, book = rd.best_prices(data["prices"]["moneyline"]["home"], 0, [0, 1])
        np.testing.assert_allclose(best[:2], [1 + 100 / 105, 2.6])
        self.assertEqual(book.tolist(), [1, 1, 0, 1])
        best_tie, book_tie = rd.best_prices(data["prices"]["moneyline"]["home"], 1, [0, 1])
        self.assertEqual(book_tie.tolist(), [0, 0, 0, 0])
        self.assertEqual(int(np.isnan(best_tie).sum()), 0)

    def test_bets_edges_and_settlement(self) -> None:
        data = page_data()
        # game 1: home 60% at the best home price 1.952 (edge .088): a home bet, wins
        # game 2: away 70% at the best away price 1.588 (-170 at book a; edge .070) beats home
        #         30% at 2.6: an away bet, wins; game 3 has no prediction, so no bet
        # game 4: home 50% at 2.1 (edge .024): a home bet, loses (100-101)
        chances = [6000, 3000, 0, 5000]
        bets = rd.moneyline_bets(data, chances, rd.Filters(lead_index=0))
        self.assertEqual([(b.game, b.side) for b in bets], [(0, "home"), (1, "away"), (3, "home")])
        self.assertAlmostEqual(bets[0].profit, 100 / 105)
        self.assertAlmostEqual(bets[1].decimal, 1 + 100 / 170)
        self.assertAlmostEqual(bets[2].profit, -1.0)
        self.assertEqual(rd.summarize(bets).wins, 2)

    def test_minimum_edge_is_strict_and_filters_apply(self) -> None:
        data = page_data()
        chances = [6000, 3000, 5500, 5000]
        everything = rd.moneyline_bets(data, chances, rd.Filters(lead_index=0))
        self.assertGreater(len(everything), 0)
        none = rd.moneyline_bets(data, chances, rd.Filters(lead_index=0, min_edge=0.5))
        self.assertEqual(none, [])
        only_a = rd.moneyline_bets(data, chances, rd.Filters(lead_index=0, books=(0,)))
        self.assertTrue(all(bet.book == 0 for bet in only_a))
        seasons = rd.moneyline_bets(data, chances, rd.Filters(lead_index=0, seasons=(2024,)))
        self.assertEqual({bet.game for bet in seasons} - {2}, set())
        playoffs = rd.moneyline_bets(data, chances, rd.Filters(lead_index=0, kind="playoffs"))
        self.assertEqual({bet.game for bet in playoffs} - {2}, set())
        regular = rd.moneyline_bets(data, chances, rd.Filters(lead_index=0, kind="regular"))
        self.assertNotIn(2, {bet.game for bet in regular})
        no_books = rd.moneyline_bets(data, chances, rd.Filters(lead_index=0, books=()))
        self.assertEqual(no_books, [])

    def test_equal_edges_go_home_and_missing_predictions_are_skipped(self) -> None:
        data = page_data()
        data["prices"]["moneyline"]["home"][1] = [[100, 100, 100, 100], [0, 0, 0, 0]]
        data["prices"]["moneyline"]["away"][1] = [[100, 100, 100, 100], [0, 0, 0, 0]]
        bets = rd.moneyline_bets(data, [5100, 5000, 0, 4900], rd.Filters(lead_index=1))
        sides = {bet.game: bet.side for bet in bets}
        self.assertEqual(sides, {0: "home", 3: "away"})  # game 2's edges tie at 0 -> not above 0

    def test_band_max_edge_and_side_settings(self) -> None:
        data = page_data()
        chances = [6000, 3000, 5500, 5000]
        mid = rd.moneyline_bets(data, chances, rd.Filters(lead_index=0, band="mid"))
        self.assertNotIn(1, {bet.game for bet in mid})  # 30% is outside 40%-60%
        self.assertIn(0, {bet.game for bet in mid})  # 60% is on the band's edge
        wide = rd.moneyline_bets(data, chances, rd.Filters(lead_index=0, band="wide"))
        self.assertNotIn(1, {bet.game for bet in wide})
        custom = rd.moneyline_bets(
            data, chances, rd.Filters(lead_index=0, band="custom", chance_min=0.25, chance_max=0.55)
        )
        self.assertIn(1, {bet.game for bet in custom})  # 30% is inside 25%-55%
        self.assertNotIn(0, {bet.game for bet in custom})  # 60% is above it
        self.assertIn(2, {bet.game for bet in custom})  # 55% is on the range's edge
        capped = rd.moneyline_bets(data, chances, rd.Filters(lead_index=0, max_edge=0.06))
        self.assertTrue(all(bet.edge <= 0.06 for bet in capped))
        home_only = rd.moneyline_bets(data, chances, rd.Filters(lead_index=0, side="home"))
        self.assertTrue(all(bet.side == "home" for bet in home_only))
        favourites = rd.moneyline_bets(data, chances, rd.Filters(lead_index=0, side="fav"))
        dogs = rd.moneyline_bets(data, chances, rd.Filters(lead_index=0, side="dog"))
        everything = rd.moneyline_bets(data, chances, rd.Filters(lead_index=0))
        self.assertEqual(len(favourites) + len(dogs), len(everything))
        self.assertTrue(all(bet.decimal < 2.0 for bet in favourites) or len(favourites) == 0)

    def test_no_skill_bets_both_sides_at_the_best_price(self) -> None:
        data = page_data()
        bets = rd.no_skill_bets(data, rd.Filters(lead_index=0))
        self.assertEqual(len(bets), 8)
        self.assertTrue(all(math.isnan(bet.edge) for bet in bets))
        summary = rd.summarize(bets)
        self.assertEqual(summary.wins, 4)  # exactly one side of each game wins
        home_only = rd.no_skill_bets(data, rd.Filters(lead_index=0, side="home"))
        self.assertEqual(len(home_only), 4)

    def test_closing_line_value_uses_the_closing_chance(self) -> None:
        data = page_data()
        bets = rd.moneyline_bets(data, [6000, 3000, 5500, 5000], rd.Filters(lead_index=0))
        first = next(bet for bet in bets if bet.game == 0)
        self.assertAlmostEqual(first.clv, first.decimal * 0.5 - 1)
        no_close = next(bet for bet in bets if bet.game == 2)
        self.assertTrue(math.isnan(no_close.clv))

    def test_neutral_flag_and_ties_do_not_exist_in_the_settlement(self) -> None:
        data = page_data()
        data["games"]["home_score"][3] = 101
        data["games"]["away_score"][3] = 100
        bets = rd.moneyline_bets(data, [0, 0, 0, 6000], rd.Filters(lead_index=0))
        self.assertEqual(len(bets), 1)
        self.assertGreater(bets[0].profit, 0)  # home wins by one


class TestCalibration(unittest.TestCase):
    def test_calibrated_chance_runs_from_the_market_to_the_model(self) -> None:
        market, model = 0.5, 0.7
        np.testing.assert_allclose(rd.calibrated_chance(market, model, 0.0), market)
        np.testing.assert_allclose(rd.calibrated_chance(market, model, 1.0), model)

    def test_fit_recovers_the_weight_and_stops_at_0_and_1(self) -> None:
        rng = np.random.default_rng(1)
        market = rng.uniform(0.3, 0.7, 20_000)
        model = np.clip(market + rng.normal(0, 0.08, 20_000), 0.05, 0.95)
        truth = rd.calibrated_chance(market, model, 0.4)
        outcome = (rng.random(20_000) < truth).astype(float)
        self.assertAlmostEqual(rd.fit_market_weight(market, model, outcome), 0.4, delta=0.08)
        pure_market = (rng.random(20_000) < market).astype(float)
        weight = rd.fit_market_weight(market, model, pure_market)
        self.assertLess(weight, 0.15)
        anti = (rng.random(20_000) < rd.calibrated_chance(market, model, -1.0)).astype(float)
        self.assertEqual(rd.fit_market_weight(market, model, anti), 0.0)

    def test_weights_use_earlier_seasons_only(self) -> None:
        rng = np.random.default_rng(2)
        n = 1200
        market = rng.uniform(0.3, 0.7, n)
        model = np.clip(market + rng.normal(0, 0.05, n), 0.05, 0.95)
        seasons = np.repeat([2023, 2024, 2025], n // 3)
        outcome = (rng.random(n) < market).astype(float)
        weights = rd._season_weights((market, model, outcome), seasons, [2023, 2024, 2025])
        self.assertIsNone(weights[0])  # nothing before the first season
        self.assertIsNone(weights[1])  # 400 earlier games: under MIN_CALIBRATION_GAMES
        self.assertIsNotNone(weights[2])
        changed = outcome.copy()
        changed[seasons == 2025] = 1 - changed[seasons == 2025]
        again = rd._season_weights((market, model, changed), seasons, [2023, 2024, 2025])
        self.assertEqual(weights[2], again[2])  # the bet season's results never change its weight

    def test_calibrated_returns_follow_the_fitted_weight(self) -> None:
        data = page_data()
        data["calibration"] = {
            "seasons": [2023, 2024, 2025],
            "moneyline": {"m": [[None, 0.0, 1.0], [None, 0.0, 1.0]]},
        }
        chances = [6000, 3000, 5500, 5000]
        bets = rd.moneyline_bets(data, chances, rd.Filters(lead_index=0))
        returns = rd.calibrated_returns(data, bets, chances, "m", 0)
        for bet, value in zip(bets, returns, strict=True):
            season = data["games"]["season"][bet.game]
            if season == 2023:
                self.assertTrue(math.isnan(value))  # no fitted weight in the first season
            elif season == 2024:  # weight 0: the market's chance
                market = data["market"]["consensus"][0][bet.game] / 10_000
                side = market if bet.side == "home" else 1 - market
                self.assertAlmostEqual(value, side * bet.decimal - 1)
            else:  # weight 1: the model's own chance
                chance = chances[bet.game] / 10_000
                side = chance if bet.side == "home" else 1 - chance
                self.assertAlmostEqual(value, side * bet.decimal - 1)


class TestPage(unittest.TestCase):
    def test_the_template_has_one_data_placeholder_and_the_page_embeds_the_data(self) -> None:
        template = rd.FILES.template.read_text(encoding="utf-8")
        self.assertEqual(template.count(page_builder.DATA_PLACEHOLDER), 1)
        with tempfile.TemporaryDirectory() as directory:
            files = page_builder.DashboardFiles(
                template=rd.FILES.template,
                page=Path(directory) / "page.html",
                data=Path(directory) / "data.json",
            )
            page_builder.write_page(files, {"built": "2026-10-27T08:00:00-04:00", "games": {}})
            page = files.page.read_text(encoding="utf-8")
        self.assertNotIn(page_builder.DATA_PLACEHOLDER, page)
        self.assertIn("10/27/2026 8:00 AM EDT", page)

    def test_the_games_filter_matches_the_pages_game_types(self) -> None:
        self.assertEqual(rd.GAME_TYPES["Regular Season"], 0)
        self.assertEqual({rd.GAME_TYPES["PlayIn"], rd.GAME_TYPES["Playoffs"]}, {1, 2})
        template = rd.FILES.template.read_text(encoding="utf-8")
        self.assertIn("G.type[g] === 1 || G.type[g] === 2", template)


if __name__ == "__main__":
    unittest.main()
