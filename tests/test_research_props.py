"""Tests for src.research.props (200-ideas sections G-I). Synthetic frames only."""

from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from src.research import props as pp


def _games(n_players: int = 4, n_games: int = 30, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2023-10-25", periods=n_games, freq="2D")
    rows = [
        {"player_id": p, "game_id": f"g{g:03d}", "game_date": dates[g], "season": 2023,
         "opponent_team_id": g % 3, "archetype": p % 2, "back_to_back": int(g % 4 == 0),
         "residual": rng.normal(), "age": 21 + 3 * p}
        for p in range(n_players) for g in range(n_games)
    ]  # fmt: skip
    frame = pd.DataFrame(rows)
    return frame.assign(surprise=frame["residual"])


class TestOvertime(unittest.TestCase):
    def test_a_close_game_goes_to_overtime_most_often(self) -> None:
        p = pp.overtime_probability([0.0, 5.0, 15.0])
        self.assertGreater(p[0], p[1])
        self.assertGreater(p[1], p[2])
        self.assertAlmostEqual(float(p[0]), 0.032, places=2)
        minutes = pp.overtime_minutes([36.0], [0.0])
        self.assertAlmostEqual(float(minutes[0]), float(p[0]) * 5 * 36 / 48)


class TestLeakage(unittest.TestCase):
    """Changing the last game's values must not change any game's feature."""

    def _unchanged(self, feature: pd.Series[float], changed: pd.Series[float]) -> None:
        np.testing.assert_allclose(feature.to_numpy(), changed.to_numpy())

    def _last_changed(self, frame: pd.DataFrame, column: str) -> pd.DataFrame:
        last = frame["game_date"] == frame["game_date"].max()
        return frame.assign(**{column: frame[column].where(~last, 99.0)})

    def test_allowed_by_archetype(self) -> None:
        frame = _games()
        first = pp.allowed_by_archetype(frame)
        second = pp.allowed_by_archetype(self._last_changed(frame, "surprise"))
        self._unchanged(first, second)
        self.assertTrue((first[frame["game_id"] == "g000"] == 0).all())

    def test_situational_effect(self) -> None:
        frame = _games()
        first = pp.situational_effect(frame, "back_to_back")
        second = pp.situational_effect(self._last_changed(frame, "residual"), "back_to_back")
        self._unchanged(first, second)

    def test_development_slope(self) -> None:
        frame = _games().assign(min=30.0, pts=lambda f: 10 + np.arange(len(f)) % 30 * 0.5)
        first = pp.development_slope(frame, "pts")
        second = pp.development_slope(self._last_changed(frame, "pts"), "pts")
        self._unchanged(first, second)
        young = frame["age"] < pp.YOUNG_AGE
        self.assertTrue((first[~young] == 0).all())
        self.assertGreater(float(first[young & (frame["game_id"] == "g020")].iloc[0]), 0.0)


class TestArchetypesAndEmbeddings(unittest.TestCase):
    def test_archetypes_separate_two_profiles(self) -> None:
        rng = np.random.default_rng(1)
        profiles = pd.DataFrame(
            {"reb36": np.r_[rng.normal(12, 1, 50), rng.normal(4, 1, 50)],
             "ast36": np.r_[rng.normal(2, 1, 50), rng.normal(8, 1, 50)]}
        )  # fmt: skip
        labels = pp.Archetypes(["reb36", "ast36"], clusters=2).fit(profiles).predict(profiles)
        self.assertEqual(len(set(labels[:50])), 1)
        self.assertNotEqual(labels[0], labels[-1])

    def test_embeddings_recover_a_player_opponent_pattern(self) -> None:
        rng = np.random.default_rng(2)
        player, opponent = rng.integers(0, 20, 4000), rng.integers(0, 10, 4000)
        u, v = rng.normal(size=20), rng.normal(size=10)
        train = pd.DataFrame({"player_id": player, "opponent_team_id": opponent,
                              "residual": 3 * u[player] * v[opponent] + rng.normal(size=4000)})  # fmt: skip
        model = pp.player_opponent_embeddings(train, rank=1, l2=1.0)
        fitted = pp.embedding_residual(model, train)
        self.assertGreater(np.corrcoef(fitted, 3 * u[player] * v[opponent])[0, 1], 0.8)


class TestDistributions(unittest.TestCase):
    def test_com_poisson_keeps_the_mean_and_nu_sets_the_spread(self) -> None:
        k = np.arange(pp.COM_TOP + 1)
        for nu in (0.7, 1.0, 1.5):
            pmf = pp.com_poisson_pmf([6.0], nu)[0]
            self.assertAlmostEqual(float((pmf * k).sum()), 6.0, places=3)
        under, poisson = pp.com_poisson_pmf([6.0], 1.5)[0], pp.com_poisson_pmf([6.0], 1.0)[0]
        self.assertLess(float((under * (k - 6) ** 2).sum()), float((poisson * (k - 6) ** 2).sum()))
        self.assertAlmostEqual(float((poisson * (k - 6) ** 2).sum()), 6.0, places=3)

    def test_com_nu_is_found_for_poisson_data(self) -> None:
        rng = np.random.default_rng(3)
        mean = rng.uniform(3, 9, 3000)
        y = rng.poisson(mean)
        self.assertEqual(pp.fit_com_nu(y, mean), 1.0)
        self.assertLess(float(pp.com_poisson_cdf([6], [6.0], 1.0)[0]), 1.0)

    def test_regime_mixture_keeps_the_mean(self) -> None:
        rng = np.random.default_rng(4)
        exp_min = np.full(5000, 30.0)
        actual = np.where(rng.random(5000) < 0.1, 12.0, rng.normal(30, 3, 5000))
        regimes = pp.fit_minutes_regimes(actual, exp_min)
        self.assertAlmostEqual(sum(regimes.shares), 1.0)
        self.assertGreater(regimes.shares[0], 0.08)
        k = np.arange(200)
        cdf = pp.regime_mixture_cdf(k, np.full(200, 20.0), np.full(200, 0.05), regimes)
        pmf = np.diff(np.r_[0.0, cdf])
        self.assertAlmostEqual(float((pmf * k).sum()), 20.0, places=1)

    def test_threshold_weighted_rps_is_lower_for_the_right_mean(self) -> None:
        y, line = np.array([20.0, 22.0]), np.array([20.5, 20.5])
        good = pp.threshold_weighted_rps(y, [21.0, 21.0], [0.05, 0.05], line)
        bad = pp.threshold_weighted_rps(y, [30.0, 30.0], [0.05, 0.05], line)
        self.assertTrue((good < bad).all())
        self.assertTrue((good >= 0).all())

    def test_count_classifier_gives_a_distribution(self) -> None:
        rng = np.random.default_rng(5)
        x = pd.DataFrame({"mean": rng.uniform(2, 10, 3000)})
        y = rng.poisson(x["mean"])
        model = pp.CountClassifier(top=25, trees=40).fit(x, y)
        np.testing.assert_allclose(model.pmf(x.head(5)).sum(axis=1), 1.0)
        flat = pd.DataFrame({"mean": np.full(3000, 6.0)})
        constant_rps = pp.CountClassifier(top=25, trees=40).fit(flat, y).rps(flat, y).mean()
        self.assertLess(float(model.rps(x, y).mean()), float(constant_rps))


class TestSimulation(unittest.TestCase):
    def test_counts_are_joint_and_sensible(self) -> None:
        star = pp.SimulatedPlayer(usage=0.3, minutes=36, two_pct=0.55, three_rate=0.4,
                                  three_pct=0.38, assist_share=0.3, rebound_share=0.15)  # fmt: skip
        role = pp.SimulatedPlayer(usage=0.12, minutes=24, two_pct=0.5, three_rate=0.3,
                                  three_pct=0.35, assist_share=0.1, rebound_share=0.25)  # fmt: skip
        out = pp.simulate_possessions([star] + [role] * 7, simulations=300)
        self.assertEqual(out.shape, (300, 8, 3))
        self.assertGreater(out[:, 0, 0].mean(), out[:, 1, 0].mean())
        self.assertTrue((out >= 0).all())
        team_points = out[:, :, 0].sum(axis=1).mean()
        self.assertTrue(80 < team_points < 130)

    @staticmethod
    def _player(usage: float, minutes: float, assist_share: float) -> pp.SimulatedPlayer:
        return pp.SimulatedPlayer(usage=usage, minutes=minutes, two_pct=0.5, three_rate=0.3,
                                  three_pct=0.35, assist_share=assist_share, rebound_share=0.2)  # fmt: skip

    def test_a_shooters_own_assist_is_redrawn_by_assist_share(self) -> None:
        star, bench, passer = (
            self._player(1, 36, 0.5),
            self._player(0, 0, 0),
            self._player(0, 36, 0.5),
        )
        assists = pp.simulate_possessions([star, bench, passer], simulations=50)[:, :, 2].sum(
            axis=0
        )
        self.assertEqual(assists[:2].tolist(), [0.0, 0.0])
        self.assertGreater(assists[2], 0)

    def test_with_no_teammate_to_pass_a_basket_is_unassisted(self) -> None:
        players = [self._player(1, 36, 0.5), self._player(0, 36, 0)]
        out = pp.simulate_possessions(players, simulations=50)
        self.assertEqual(out[:, :, 2].sum(), 0.0)
        self.assertGreater(out[:, 0, 0].sum(), 0)


class TestBoosters(unittest.TestCase):
    def _data(self) -> tuple[pd.DataFrame, pd.Series[float], pd.Series[float]]:
        rng = np.random.default_rng(6)
        n = 4000
        x = pd.DataFrame({"exp_min": rng.uniform(10, 36, n), "usage": rng.uniform(0.1, 0.3, n)})
        minutes = pd.Series(np.clip(x["exp_min"] + rng.normal(0, 4, n), 0, 48))
        y = pd.Series(rng.poisson(minutes * x["usage"] * 2.5).astype(float))
        return x, y, minutes

    def test_offset_booster_is_monotone_and_scales_with_minutes(self) -> None:
        x, y, _ = self._data()
        model = pp.OffsetPoissonBooster(monotone={"usage": 1}, trees=60).fit(x, y)
        rows = pd.DataFrame({"exp_min": [20.0, 20.0, 40.0], "usage": [0.15, 0.25, 0.15]})
        low, high, longer = model.predict(rows)
        self.assertLessEqual(low, high)
        self.assertGreater(longer, low)

    def test_per_minute_booster_tracks_the_mean(self) -> None:
        x, y, minutes = self._data()
        prediction = pp.PerMinuteBooster(trees=60).fit(x, y, minutes).predict(x, x["exp_min"])
        self.assertGreater(np.corrcoef(prediction, y)[0, 1], 0.6)
        self.assertAlmostEqual(float(prediction.mean() / y.mean()), 1.0, delta=0.1)


if __name__ == "__main__":
    unittest.main()
