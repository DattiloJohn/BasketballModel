"""Tests for src.research.model_structure (200-ideas section E). Synthetic games only."""

from __future__ import annotations

import unittest
from collections.abc import Callable
from unittest import mock

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from scipy.special import expit

from src.research import model_structure as ms


def _data(n: int = 3000, seed: int = 0) -> tuple[pd.DataFrame, pd.Series[int], NDArray[np.float64]]:
    rng = np.random.default_rng(seed)
    x = pd.DataFrame(
        {"elo_diff": rng.normal(size=n), "rest": rng.normal(size=n),
         "noise": rng.normal(size=n), "pace": rng.normal(size=n)}
    )  # fmt: skip
    margin = 6 * x["elo_diff"] + 2 * x["rest"] + rng.normal(size=n) * 12 * np.exp(0.3 * x["pace"])
    margin = np.where(np.round(margin) == 0, 1.0, np.round(margin))
    return x, pd.Series((margin > 0).astype(int)), np.asarray(margin, dtype=float)


def _valid(test: unittest.TestCase, probabilities: NDArray[np.float64]) -> None:
    test.assertEqual(probabilities.shape[1], 2)
    np.testing.assert_allclose(probabilities.sum(axis=1), 1.0)
    test.assertTrue(((probabilities > 0) & (probabilities < 1)).all())


def _log_loss(p: NDArray[np.float64], y: pd.Series[int]) -> float:
    return ms._log_loss(p, np.asarray(y, dtype=float))


class TestMarginModels(unittest.TestCase):
    def test_the_spread_grows_with_pace(self) -> None:
        x, _, margin = _data()
        total = 220 + 5 * x["pace"].to_numpy()
        model = ms.HeteroscedasticMargin(["pace"]).fit(x, margin, total)
        self.assertGreater(model.gamma[1], 0.1)
        _valid(self, model.predict_proba(x))
        self.assertGreater(np.corrcoef(model.predict_total(x), total)[0, 1], 0.9)

    def test_heteroscedastic_logit_beats_a_constant(self) -> None:
        x, y, _ = _data()
        model = ms.HeteroscedasticLogit(["pace"]).fit(x, y)
        p = model.predict_proba(x)
        _valid(self, p)
        self.assertLess(_log_loss(p[:, 1], y), _log_loss(np.full(len(y), y.mean()), y) - 0.05)

    def test_ordinal_bins_rise_with_strength(self) -> None:
        x, _, margin = _data()
        model = ms.OrdinalMargin().fit(x, margin)
        rows = x.head(2).assign(elo_diff=np.array([-2.0, 2.0]))
        low, high = model.predict_proba(rows)[:, 1]
        self.assertLess(low, 0.3)
        self.assertGreater(high, 0.7)


class TestDynamicLogistic(unittest.TestCase):
    def test_a_row_is_predicted_before_it_is_learned(self) -> None:
        x, y, _ = _data(n=500)
        values, labels = x.to_numpy(), y.to_numpy(dtype=float)
        first = ms.DynamicLogistic().run(values, labels)
        flipped = labels.copy()
        flipped[-1] = 1 - flipped[-1]
        second = ms.DynamicLogistic().run(values, flipped)
        self.assertEqual(first[-1], second[-1])

    def test_it_follows_a_coefficient_that_changes_sign(self) -> None:
        rng = np.random.default_rng(1)
        x = rng.normal(size=(6000, 1))
        slope = np.where(np.arange(6000) < 3000, 1.5, -1.5)
        y = (rng.random(6000) < expit(slope * x[:, 0])).astype(float)
        model = ms.DynamicLogistic(drift=1e-3)
        model.run(x, y)
        self.assertLess(model.coefficients[1], -0.5)


class TestPenalised(unittest.TestCase):
    def test_the_inner_walk_forward_picks_from_the_grid(self) -> None:
        x, y, _ = _data(n=1500)
        seasons = pd.Series(np.repeat([2015, 2016, 2017], 500))
        model, chosen = ms.inner_walk_forward_elastic_net(
            x, y, seasons, grid=((0.01, 0.0), (0.1, 1.0))
        )
        self.assertIn(chosen, ((0.01, 0.0), (0.1, 1.0)))
        _valid(self, model.predict_proba(x))

    def test_the_inner_walk_forward_never_scores_the_first_training_season(self) -> None:
        x, y, _ = _data(n=1500)
        seasons = pd.Series(np.repeat([2015, 2016, 2017], 500))
        grid = ((0.01, 0.0), (0.1, 1.0))
        with mock.patch.object(ms, "_log_loss", wraps=ms._log_loss) as scored:
            ms.inner_walk_forward_elastic_net(x, y, seasons, grid=grid, inner_seasons=3)
        self.assertEqual(scored.call_count, 2 * len(grid))  # 2016 and 2017 only, never 2015

    def test_the_inner_walk_forward_needs_two_training_seasons(self) -> None:
        x, y, _ = _data(n=500)
        with self.assertRaises(ValueError):
            ms.inner_walk_forward_elastic_net(x, y, pd.Series(np.repeat([2015], 500)))

    def test_group_lasso_drops_a_noise_family(self) -> None:
        x, y, _ = _data()
        groups = {"strength": ["elo_diff", "rest"], "noise": ["noise", "pace"]}
        model = ms.GroupLassoLogistic(groups, penalty=0.02).fit(x, y)
        self.assertEqual(model.kept, ["strength"])
        _valid(self, model.predict_proba(x))


class TestBoostersAndSplines(unittest.TestCase):
    def test_the_booster_starts_from_elo(self) -> None:
        x, y, _ = _data()
        frame = x.assign(elo_prob=expit(0.5 * x["elo_diff"]))
        model = ms.EloBoostedGBM("elo_prob", monotone={"elo_diff": 1}, trees=50).fit(frame, y)
        p = model.predict_proba(frame)[:, 1]
        _valid(self, model.predict_proba(frame))
        self.assertLess(_log_loss(p, y), _log_loss(frame["elo_prob"].to_numpy(), y))
        ordered = frame.head(2).assign(elo_diff=np.array([-1.0, 1.0]), elo_prob=0.5)
        low, high = model.predict_proba(ordered)[:, 1]
        self.assertLessEqual(low, high)  # monotone in elo_diff

    def test_the_spline_builder_fits(self) -> None:
        x, y, _ = _data(n=800)
        build = ms.spline_logistic_builder(["rest"])
        model = build(x.iloc[:600], y.iloc[:600], x.iloc[600:], y.iloc[600:])
        self.assertEqual(model.predict_proba(x).shape, (800, 2))


class TestCombining(unittest.TestCase):
    def test_the_stack_gives_noise_no_weight(self) -> None:
        x, y, _ = _data()
        rng = np.random.default_rng(2)
        members = pd.DataFrame(
            {"good": expit(0.6 * x["elo_diff"] + 0.2 * x["rest"]),
             "noise": rng.uniform(0.2, 0.8, len(x))}
        )  # fmt: skip
        stack = ms.NonNegativeStack().fit(members, y)
        self.assertGreater(stack.weights["good"], 0.5)
        self.assertLess(stack.weights["noise"], 0.15)
        self.assertTrue(all(w >= 0 for w in stack.weights.values()))
        _valid(self, stack.predict_proba(members))

    def test_bma_prefers_the_lower_loss(self) -> None:
        losses = pd.DataFrame({"a": [0.62, 0.63], "b": [0.625, 0.632]})
        weights = ms.bma_weights(losses, games_per_season=100)
        self.assertAlmostEqual(float(weights.sum()), 1.0)
        self.assertGreater(float(weights["a"]), float(weights["b"]))


class TestCalibration(unittest.TestCase):
    def test_beta_calibration_repairs_overconfidence(self) -> None:
        rng = np.random.default_rng(3)
        truth = rng.uniform(0.2, 0.8, 20000)
        y = (rng.random(20000) < truth).astype(float)
        overconfident = expit(2.5 * (np.log(truth / (1 - truth))))
        calibrator = ms.BetaCalibrator().fit(overconfident[:10000], y[:10000])
        fixed = calibrator(overconfident[10000:])
        after = ms._log_loss(fixed, y[10000:])
        self.assertLess(after, ms._log_loss(overconfident[10000:], y[10000:]) - 0.01)

    def test_phases(self) -> None:
        phase = ms.season_phase(pd.Series([1.0, 20.0, 21.0, 60.0, 61.0, 85.0]))
        self.assertEqual(phase.tolist(), [0, 0, 1, 1, 2, 2])
        rng = np.random.default_rng(4)
        phases = np.repeat([0, 1, 2], 400)
        wins = rng.random(1200) < np.array([0.6, 0.8, 0.4])[phases]
        calibrator = ms.PhaseCalibrator().fit(np.full(1200, 0.6), wins.astype(float), phases)
        out = calibrator(np.full(6, 0.6), phase.to_numpy())
        self.assertGreater(out[2], out[4])  # middle-season favourites won more often


class TestMonthlyRefit(unittest.TestCase):
    def test_each_month_is_fit_on_games_before_it(self) -> None:
        dates = pd.date_range("2023-10-01", "2025-04-30", freq="3D")
        frame = pd.DataFrame(
            {"game_date": dates, "season": np.where(dates < pd.Timestamp("2024-07-01"), 2023, 2024),
             "x": np.arange(len(dates), dtype=float), "home_win": np.arange(len(dates)) % 2}
        )  # fmt: skip
        seen: list[pd.Timestamp] = []

        def fit(
            x: pd.DataFrame, y: pd.Series[int]
        ) -> Callable[[pd.DataFrame], NDArray[np.float64]]:
            seen.append(pd.Timestamp(frame.loc[x.index, "game_date"].max()))
            return lambda rows: np.full(len(rows), 0.5)

        out = ms.monthly_refit_predictions(frame, ["x"], "home_win", 2024, fit)
        self.assertFalse(out.isna().any())
        test_months = pd.to_datetime(frame.loc[frame["season"] == 2024, "game_date"])
        starts = sorted(test_months.dt.to_period("M").unique())
        for latest, month in zip(seen, starts, strict=True):
            self.assertLess(latest, month.start_time)


class TestFrameHelpers(unittest.TestCase):
    def test_playoff_interactions(self) -> None:
        frame = pd.DataFrame({"is_playoffs": [0, 1], "elo_diff": [3.0, 3.0]})
        out = ms.with_playoff_interactions(frame, ["elo_diff"])
        self.assertEqual(out["playoff_x_elo_diff"].tolist(), [0.0, 3.0])

    def test_symmetrise_mirrors_each_game(self) -> None:
        x = pd.DataFrame({"elo_diff": [2.0, -1.0], "total_pace": [100.0, 98.0]})
        rows, labels = ms.symmetrise(x, pd.Series([1, 0]), ["elo_diff"], pd.Series([False, True]))
        self.assertEqual(rows["elo_diff"].tolist(), [2.0, -1.0, -2.0, 1.0])
        self.assertEqual(rows["total_pace"].tolist(), [100.0, 98.0, 100.0, 98.0])
        self.assertEqual(rows["home_side"].tolist(), [1.0, 0.0, -1.0, -0.0])
        self.assertEqual(labels.tolist(), [1, 0, 0, 1])

    def test_team_home_effects_shrink_toward_zero(self) -> None:
        train = pd.DataFrame(
            {"home_team_id": [1] * 200 + [2] * 200, "probability": 0.6,
             "label": [1] * 160 + [0] * 40 + [1] * 120 + [0] * 80}
        )  # fmt: skip
        effects = ms.team_home_effects(train, shrink=50.0)
        self.assertGreater(effects[1], 0.0)
        self.assertAlmostEqual(effects[2], 0.0)
        self.assertLess(effects[1], ms.team_home_effects(train, shrink=0.0)[1])

    def test_early_season_shrinkage(self) -> None:
        frame = pd.DataFrame({"net": [10.0, 10.0, np.nan], "prior": [0.0, 0.0, 4.0],
                              "games": [0, 10, 0]})  # fmt: skip
        out = ms.shrink_early_season(frame, "net", "prior", "games")
        self.assertEqual(out["net_shrunk"].tolist(), [0.0, 5.0, 4.0])
        self.assertEqual(out["early_season"].tolist(), [1, 0, 1])


if __name__ == "__main__":
    unittest.main()
