"""Tests for the 200-ideas report's diagnostics (ideas 109, 113, 114, 184, 187, 188, 189, 196).

Synthetic frames only: no warehouse, no network.
"""

from __future__ import annotations

import unittest
from unittest import mock

import numpy as np
import pandas as pd

from src.analysis import adoption_power as ap
from src.analysis import diagnostic_predictions as dp
from src.analysis import model_vs_close as mvc
from src.analysis import odds_diagnostics as od
from src.analysis import oracles
from src.modeling import win_model

DEVIG_METHODS = ("multiplicative", "additive", "power", "shin")


def _season_games(
    seasons: int = 7, days: int = 80, per_day: int = 5, seed: int = 0
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = seasons * days * per_day
    season = np.repeat(np.arange(2012, 2012 + seasons), days * per_day)
    day = np.tile(np.repeat(np.arange(days), per_day), seasons)
    truth = rng.uniform(0.2, 0.8, rows)
    return pd.DataFrame(
        {
            "season": season,
            "game_date": pd.to_datetime(season.astype(str) + "-11-01")
            + pd.to_timedelta(day, unit="D"),
            "label": (rng.random(rows) < truth).astype(int),
            "base": np.clip(truth + rng.normal(0, 0.05, rows), 0.01, 0.99),
            "challenger": np.clip(truth + rng.normal(0, 0.05, rows), 0.01, 0.99),
        }
    )


class TestDevig(unittest.TestCase):
    def test_each_method_sums_to_one_across_the_two_sides(self) -> None:
        home = np.array([0.55, 0.30, 0.80, 0.52])
        away = np.array([0.50, 0.74, 0.25, 0.52])
        forward, backward = od.devig(home, away), od.devig(away, home)
        for method in DEVIG_METHODS:
            np.testing.assert_allclose(forward[method] + backward[method], 1.0, atol=1e-9)

    def test_without_an_overround_every_method_returns_the_prices(self) -> None:
        home = np.array([0.3, 0.5, 0.75])
        for method, probability in od.devig(home, 1 - home).items():
            np.testing.assert_allclose(probability, home, atol=1e-9, err_msg=method)

    def test_shin_moves_favourites_less_than_longshots(self) -> None:
        # Shin assigns the overround mostly to the longshot: the favourite keeps more of its price
        shin, multiplicative = od.shin_devig(0.80, 0.25), 0.80 / 1.05
        self.assertGreater(shin, multiplicative)

    def test_scores_add_one_column_per_method(self) -> None:
        prices = pd.DataFrame(
            {"g": [1, 1, 2, 2], "qh": [0.6, 0.62, 0.4, 0.41], "qa": [0.45, 0.43, 0.65, 0.64],
             "y": [1, 1, 0, 0]}
        )  # fmt: skip
        scores = od.devig_scores(prices, "qh", "qa", "y", group="g")
        self.assertEqual(list(scores["method"]), list(DEVIG_METHODS))
        self.assertTrue(set(DEVIG_METHODS) <= set(prices.columns))
        self.assertTrue((scores["consensus_brier"] < 0.25).all())


class TestFavouriteLongshot(unittest.TestCase):
    def test_bands_read_the_favourite_on_either_side(self) -> None:
        consensus = pd.DataFrame({"p": [0.65, 0.35, 0.95, 0.05], "y": [1, 0, 1, 1]})
        table = od.favourite_longshot(consensus)
        sixty = table.iloc[0]
        self.assertEqual(int(sixty["games"]), 2)
        self.assertAlmostEqual(float(sixty["implied"]), 0.65)
        self.assertAlmostEqual(float(sixty["actual"]), 1.0)  # both favourites won
        ninety = table.iloc[-1]
        self.assertAlmostEqual(float(ninety["actual"]), 0.5)


def _props() -> pd.DataFrame:
    return od.settled(
        pd.DataFrame(
            {
                "point": [20.5, 19.5, 20.5, 20.5, 20.5],
                "consensus_line": [19.5, 20.5, 20.5, 20.5, 20.5],
                "qo": [0.52, 0.52, 0.45, 0.58, 0.52],
                "qu": [0.52, 0.52, 0.60, 0.47, 0.52],
                "over_decimal": [1.9, 1.9, 2.2, 1.7, 1.9],
                "under_decimal": [1.9, 1.9, 1.65, 2.1, 1.9],
                "cons_p_over": [0.5] * 5,
                "actual": [18.0, 22.0, 25.0, 10.0, 20.5],
                "season": 2024,
            }
        )
    )


class TestBookAgainstConsensus(unittest.TestCase):
    def test_pushes_are_dropped(self) -> None:
        self.assertEqual(len(_props()), 4)

    def test_an_off_consensus_line_takes_the_side_it_favours(self) -> None:
        bets = od.off_consensus_lines(_props())
        self.assertEqual(list(bets["side"]), ["under", "over"])
        np.testing.assert_allclose(bets["profit"], [0.9, 0.9])  # both won at 1.9

    def test_an_off_consensus_price_bets_the_cheap_side(self) -> None:
        bets = od.off_consensus_prices(_props(), 0.05)
        self.assertEqual(list(bets["side"]), ["over", "under"])
        np.testing.assert_allclose(bets["profit"], [1.2, 1.1])
        table = od.roi(bets, "season")
        self.assertAlmostEqual(float(table["roi"].iloc[0]), 115.0)


class TestLineValue(unittest.TestCase):
    def test_a_model_that_knows_the_close_has_slope_one(self) -> None:
        rng = np.random.default_rng(2)
        n = 400
        market = rng.uniform(0.3, 0.7, n)
        close = np.clip(market + rng.normal(0, 0.05, n), 0.01, 0.99)
        hourly = pd.DataFrame(
            {"lead_h": 6.0, "p_mkt": market, "p_close": close, "label": rng.integers(0, 2, n),
             "oracle": close, "noise": rng.uniform(0.3, 0.7, n)}
        )  # fmt: skip
        table = od.line_value_by_hour(hourly, ["oracle", "noise"]).iloc[0]
        self.assertAlmostEqual(float(table["oracle: slope"]), 1.0, places=6)
        self.assertEqual(float(table["oracle: toward_share"]), 1.0)
        self.assertLess(abs(float(table["noise: slope"])), 0.2)


class TestAdoptionPower(unittest.TestCase):
    def test_no_gain_rarely_passes_and_a_large_gain_nearly_always(self) -> None:
        curve = ap.power_curve(
            _season_games(), "base", "challenger", np.random.default_rng(0), (0.0, -0.01), 300
        )
        power = curve.set_index("gain")["power"]
        self.assertLess(float(power[0.0]), 0.1)
        self.assertGreater(float(power[-0.01]), 0.95)

    def test_the_rule_reads_seasons_and_the_interval(self) -> None:
        sums = np.array([[-1.0] * 6 + [1.0], [1.0] * 7])
        counts = np.full((2, 7), 1000.0)
        passes = ap.rule_passes(sums, counts, gain=-0.0004, standard_error=1.0)
        self.assertEqual(passes.tolist(), [True, False])  # 6 of 7 better and a gain >= 0.0003
        self.assertTrue(ap.rule_passes(sums, counts, -0.01, 0.001).all())  # the interval

    def test_day_blocks_sum_every_game_once(self) -> None:
        games = _season_games(seasons=2, days=3, per_day=2)
        difference = pd.Series(np.arange(len(games), dtype=float))
        blocks = ap.day_blocks(difference, games["game_date"], games["season"])
        self.assertEqual(len(blocks), 2)
        self.assertAlmostEqual(sum(float(s.sum()) for s, _ in blocks), float(difference.sum()))
        self.assertEqual(sum(float(c.sum()) for _, c in blocks), len(games))


def _close_games() -> pd.DataFrame:
    games = _season_games(seasons=3, days=40, per_day=4, seed=3)
    rng = np.random.default_rng(3)
    n = len(games)
    games = games.rename(columns={"base": "model", "challenger": "close"}).assign(
        elo_prob_home=0.5,
        is_playoffs=(rng.random(n) < 0.1).astype(int),
        home_game_number=rng.integers(1, 83, n),
        home_back_to_back=rng.integers(0, 2, n),
        away_back_to_back=rng.integers(0, 2, n),
        home_missing_strength=rng.random(n),
        away_missing_strength=rng.random(n),
        x1=rng.normal(size=n),
        x2=rng.normal(size=n),
    )
    return mvc.with_losses(games, "model")


class TestModelAgainstClose(unittest.TestCase):
    def test_each_segmentation_shares_out_the_whole_gap(self) -> None:
        segments = mvc.segment_gaps(_close_games())
        names = segments.index.str.split(":").str[0]
        for name, part in segments.groupby(names):
            self.assertAlmostEqual(float(part["share_of_gap"].sum()), 1.0, msg=name)
            self.assertEqual(int(part["games"].sum()), len(_close_games()), name)

    def test_the_disagreement_fit_reports_every_number(self) -> None:
        games = _close_games()
        fit = mvc.disagreement_fit(games, "model", ["x1", "x2"])
        self.assertEqual(fit["games"], len(games))
        self.assertTrue(all(np.isfinite(v) for v in fit.values()))
        correlations = mvc.disagreement_inputs(games, "model", ["x1", "x2"])
        self.assertEqual(correlations.columns[0], "corr_with_disagreement")


class TestOracles(unittest.TestCase):
    def test_leave_one_out_means_leave_tonight_out(self) -> None:
        margins = pd.Series([10.0, -2.0, 4.0, 0.0])
        np.testing.assert_allclose(oracles.leave_one_out_mean(margins), [2 / 3, 14 / 3, 8 / 3, 4])
        local = oracles.local_leave_one_out(margins, window=1)
        np.testing.assert_allclose(local, [-2.0, 7.0, -1.0, 4.0])

    def test_a_season_is_never_fit_on_itself(self) -> None:
        games = _season_games(seasons=4, days=50, per_day=4, seed=5)
        rng = np.random.default_rng(5)
        # the extra input is the outcome in 2012 only and noise elsewhere
        leaky = np.where(
            games["season"] == 2012, games["label"] * 2 - 1, rng.normal(size=len(games))
        )
        games = games.assign(leaky=leaky)
        predicted = oracles.leave_one_season_out(games, "base", ["leaky"])
        first = (games["season"] == 2012).to_numpy()
        in_sample = oracles.brier(predicted[first], games.loc[first, "label"])
        self.assertGreater(in_sample, 0.1)  # a fit that saw 2012 would score near 0

    def test_game_oracles_take_home_minus_away(self) -> None:
        teams = pd.DataFrame(
            {"game_id": ["1", "1"], "team_id": [10, 20], "season_loo": [5.0, -1.0],
             "local_loo": [2.0, 3.0]}
        )  # fmt: skip
        games = pd.DataFrame({"game_id": ["1"], "home_team_id": [10], "away_team_id": [20]})
        out = oracles.game_oracles(games, teams).iloc[0]
        self.assertEqual(float(out["oracle_season"]), 6.0)
        self.assertEqual(float(out["oracle_local"]), -1.0)


class TestWalkForwardTable(unittest.TestCase):
    def test_one_probability_column_per_model_and_the_context(self) -> None:
        frame = pd.DataFrame({"game_id": ["1", "2"], "home_team_id": [10, 20], "other": [0, 0]})

        def predictions(chosen: object, *_: object, **__: object) -> pd.DataFrame:
            return pd.DataFrame(
                {"game_id": ["1", "2"], "game_date": pd.Timestamp("2024-11-01"), "season": 2024,
                 "label": [1, 0], "elo_prob_home": 0.5,
                 "probability": [0.6, 0.4] if chosen == "a" else [0.7, 0.2]}
            )  # fmt: skip

        with (
            mock.patch.object(dp, "registered_candidates", return_value={"m1": "a", "m2": "b"}),
            mock.patch.object(win_model, "predictions_for", side_effect=predictions),
        ):
            table = dp.walk_forward_table(frame, [], names=("m1", "m2"))
        self.assertEqual(table["m1"].tolist(), [0.6, 0.4])
        self.assertEqual(table["m2"].tolist(), [0.7, 0.2])
        self.assertIn("home_team_id", table.columns)
        self.assertNotIn("other", table.columns)


if __name__ == "__main__":
    unittest.main()
