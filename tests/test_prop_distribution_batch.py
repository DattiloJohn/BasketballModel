"""Tests for the 200-ideas report's distribution batch (ideas 161, 165).

Zero-inflation, the joint PRA dispersion and the batch's registration.
"""

from __future__ import annotations

import unittest

import duckdb
import numpy as np
import pandas as pd

from src.modeling import prop_distributions as dist
from src.modeling import prop_model as pm
from src.modeling import prop_runs


class TestZeroInflatedDistribution(unittest.TestCase):
    def test_no_extra_zeros_is_the_negative_binomial(self) -> None:
        k = np.arange(30)
        np.testing.assert_allclose(dist.zero_inflated_cdf(k, 8.0, 0.3, 0.0), dist.cdf(k, 8.0, 0.3))
        y = np.array([0.0, 3.0, 12.0])
        np.testing.assert_allclose(
            dist.rps(y, np.full(3, 8.0), np.full(3, 0.3), 60, np.zeros(3)),
            dist.rps(y, np.full(3, 8.0), np.full(3, 0.3), 60),
        )

    def test_the_mean_is_kept_and_the_probabilities_sum_to_one(self) -> None:
        k = np.arange(200, dtype=float)
        log_p = dist.zero_inflated_log_likelihood(k, np.full(200, 8.0), np.full(200, 0.3), 0.1)
        p = np.exp(log_p)
        self.assertAlmostEqual(float(p.sum()), 1.0, places=6)
        self.assertAlmostEqual(float((k * p).sum()), 8.0, places=4)
        self.assertAlmostEqual(float(p[0]), float(dist.zero_inflated_cdf(0, 8.0, 0.3, 0.1)))

    def test_quantiles_below_the_zero_share_are_zero(self) -> None:
        self.assertEqual(float(dist.quantile(0.05, 20.0, 0.1, 0.1)), 0.0)
        self.assertGreater(float(dist.quantile(0.5, 20.0, 0.1, 0.1)), 0.0)
        self.assertEqual(float(dist.median(20.0, 0.1)), float(dist.median(20.0, 0.1, 0.0)))


def _zero_inflated_draws(n: int, share: float, seed: int = 4) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    mean, alpha = 10.0, 0.2
    inner = mean / (1 - share)
    draws = rng.negative_binomial(1 / alpha, 1 / (1 + alpha * inner), size=n).astype(float)
    draws[rng.random(n) < share] = 0.0
    return pd.DataFrame({"pts": draws, "exp_min": rng.uniform(15, 36, size=n)})


class TestZeroLayer(unittest.TestCase):
    def _layer(self, rows: pd.DataFrame) -> pm.Layer:
        scoped = np.ones(len(rows), dtype=bool)
        return pm.Layer(pm.MARKETS["points"], rows, rows, rows, scoped, [])

    def test_it_recovers_a_known_share_of_extra_zeros(self) -> None:
        rows = _zero_inflated_draws(60_000, 0.08)
        alpha = pm._zero_layer(
            self._layer(rows), lambda r: np.full(len(r), 10.0), lambda r: np.full(len(r), 0.2)
        )
        assert isinstance(alpha, pm.ZeroInflatedAlpha)
        self.assertAlmostEqual(float(alpha.zero(rows).mean()), 0.08, delta=0.015)
        self.assertAlmostEqual(float(alpha(rows).mean()), 0.2, delta=0.04)

    def test_without_extra_zeros_the_share_is_near_zero(self) -> None:
        rows = _zero_inflated_draws(60_000, 0.0)
        alpha = pm._zero_layer(
            self._layer(rows), lambda r: np.full(len(r), 10.0), lambda r: np.full(len(r), 0.2)
        )
        assert isinstance(alpha, pm.ZeroInflatedAlpha)
        self.assertLess(float(alpha.zero(rows).mean()), 0.01)


class TestJoint(unittest.TestCase):
    def test_the_variance_adds_the_covariances(self) -> None:
        rows = pd.DataFrame({"exp_min": [20.0, 30.0]})

        def constant(value: float) -> pm.MeanPredictor:
            return lambda r: np.full(len(r), value)

        parts = [(constant(10.0), constant(0.1)), (constant(4.0), constant(0.2))]
        edges = np.array([25.0])
        joint = pm.JointAlpha(parts, constant(14.0), edges, {(0, 1): np.array([0.0, 0.5])})
        var_a, var_b = 10 + 0.1 * 100, 4 + 0.2 * 16
        expected = np.array(
            [var_a + var_b, var_a + var_b + 2 * 0.5 * np.sqrt(var_a) * np.sqrt(var_b)]
        )
        np.testing.assert_allclose(joint.variance(rows), expected)
        np.testing.assert_allclose(joint(rows), (expected - 14) / 14**2)

    def test_the_correlation_of_standardised_residuals(self) -> None:
        rng = np.random.default_rng(1)
        a = rng.normal(size=50_000)
        b = 0.6 * a + 0.8 * rng.normal(size=50_000)
        self.assertAlmostEqual(pm._correlation(a, b), 0.6, delta=0.01)
        self.assertEqual(pm._correlation(np.array([]), np.array([])), 0.0)

    def test_the_joint_layer_needs_components(self) -> None:
        rows = pd.DataFrame({"exp_min": [20.0], "pts": [10.0]})
        layer = pm.Layer(pm.MARKETS["points"], rows, rows, rows, np.ones(1, dtype=bool), [])
        with self.assertRaises(ValueError):
            pm._joint_layer(layer, lambda r: np.ones(len(r)), lambda r: np.ones(len(r)))


class TestRegistration(unittest.TestCase):
    def test_each_market_adds_layers_to_its_adopted_model(self) -> None:
        for market in pm.MARKETS.values():
            adopted = pm.candidate(pm.ADOPTED_BEFORE_ZERO_INFLATION[market.name])
            found = pm.distribution_batch_candidates(market)
            self.assertEqual(len(found), 3 if market.name == "pra" else 1, market.name)
            for registered in found:
                self.assertEqual(registered.feature_set, adopted.feature_set)
                self.assertTrue(registered.dispersion.startswith(adopted.dispersion + "_"))
                self.assertIs(pm.candidate(registered.name), registered)

    def test_the_joint_components_are_the_adopted_component_models(self) -> None:
        by_stat = {m.stat: m.name for m in pm.MARKETS.values()}
        for stat, name in pm.JOINT_COMPONENT_MODELS.items():
            self.assertEqual(name, pm.ADOPTED_BEFORE_ZERO_INFLATION[by_stat[stat]])

    def test_a_zero_inflated_score_reads_the_zero_column(self) -> None:
        predictions = pd.DataFrame(
            {"actual": [0.0, 5.0], "mean": [5.0, 5.0], "alpha": [0.2, 0.2], "in_scope": True}
        )
        plain = pm.row_crps(predictions, pm.MARKETS["points"])
        inflated = pm.row_crps(predictions.assign(zero=0.2), pm.MARKETS["points"])
        self.assertLess(inflated[0], plain[0])  # the zero was more likely
        pm.score_predictions(predictions.assign(zero=0.2), pm.MARKETS["points"])


class TestPairedComparison(unittest.TestCase):
    def test_the_challengers_zero_share_is_scored(self) -> None:
        n = 40
        base = pd.DataFrame(
            {
                "game_id": [f"{g:03d}" for g in range(n)],
                "player_id": 1,
                "game_date": pd.date_range("2024-11-01", periods=n),
                "season": 2024,
                "actual": [0.0] * (n // 2) + [6.0] * (n // 2),
                "mean": 5.0,
                "alpha": 0.2,
                "in_scope": True,
            }
        )
        inflated = base.assign(zero=0.3)
        market = pm.MARKETS["points"]
        paired = pm.paired_crps(base, inflated, market)
        expected = float((pm.row_crps(inflated, market) - pm.row_crps(base, market)).mean())
        self.assertAlmostEqual(paired.mean_difference, expected, places=9)
        self.assertNotAlmostEqual(paired.mean_difference, 0.0)
        reverse = pm.paired_crps(inflated, base, market)
        self.assertAlmostEqual(reverse.mean_difference, -expected, places=9)


class TestRecordedRuns(unittest.TestCase):
    market, name = pm.MARKETS["points"], pm.ADOPTED_PROP_MODELS["points"]

    @staticmethod
    def _predictions() -> pd.DataFrame:
        return pd.DataFrame(
            {
                "game_id": ["001", "002"],
                "player_id": 1,
                "season": 2024,
                "actual": [0.0, 5.0],
                "mean": [5.0, 6.0],
                "alpha": [0.2, 0.3],
                "in_scope": True,
            }
        )

    def test_a_run_is_added_to_a_table_made_before_the_zero_share(self) -> None:
        predictions = self._predictions().assign(zero=0.2)
        with duckdb.connect() as connection:
            connection.execute("CREATE SCHEMA meta")
            prop_runs.record_prop_run(connection, self.market, self.name, predictions, [2023])
            connection.execute(f"ALTER TABLE {prop_runs.PREDICTIONS_TABLE} DROP COLUMN zero")
            run_id = prop_runs.record_prop_run(
                connection, self.market, self.name, predictions, [2024]
            )
            saved = connection.execute(
                f"SELECT run_id = ?, zero FROM {prop_runs.PREDICTIONS_TABLE} ORDER BY 1", [run_id]
            ).fetchall()
        self.assertEqual(saved, [(False, None)] * 2 + [(True, 0.2)] * 2)

    def test_a_failed_save_leaves_no_run_without_predictions(self) -> None:
        repeated = pd.concat([self._predictions()] * 2)  # breaks the predictions' key
        with duckdb.connect() as connection:
            connection.execute("CREATE SCHEMA meta")
            prop_runs.ensure_prop_run_tables(connection)
            with self.assertRaises(duckdb.ConstraintException):
                prop_runs.record_prop_run(connection, self.market, self.name, repeated, [2024])
            runs = connection.execute(f"SELECT count(*) FROM {prop_runs.RUNS_TABLE}").fetchone()
        self.assertEqual(runs, (0,))

    def test_a_saved_run_scores_the_same_when_read_back(self) -> None:
        market, plain = self.market, self._predictions()
        with duckdb.connect() as connection:
            connection.execute("CREATE SCHEMA meta")
            for predictions in (plain, plain.assign(zero=np.array([0.2, 0.1]))):
                run_id = prop_runs.record_prop_run(
                    connection, market, self.name, predictions, [2024]
                )
                saved = connection.execute(
                    f"SELECT * FROM {prop_runs.PREDICTIONS_TABLE} WHERE run_id = ? ORDER BY game_id",
                    [run_id],
                ).df()
                np.testing.assert_allclose(
                    pm.row_crps(saved, market), pm.row_crps(predictions, market)
                )


class TestAdoption(unittest.TestCase):
    def test_points_and_rebounds_took_zero_inflation(self) -> None:
        for market, name in pm.ADOPTED_PROP_MODELS.items():
            before = pm.ADOPTED_BEFORE_ZERO_INFLATION[market]
            inflated = market in ("points", "rebounds")
            self.assertEqual(name, before + " zero-inflated" if inflated else before)
            self.assertEqual(pm.candidate(name).dispersion.endswith("_zero"), inflated)

    def test_pricing_reads_the_zero_share(self) -> None:
        mean, alpha = np.full(3, 6.0), np.full(3, 0.2)
        line = np.array([0.5, 5.5, 9.5])
        plain = dist.p_over_no_push(mean, alpha, line)
        np.testing.assert_allclose(dist.p_over_no_push(mean, alpha, line, np.zeros(3)), plain)
        inflated = dist.p_over_no_push(mean, alpha, line, np.full(3, 0.1))
        self.assertLess(inflated[0], plain[0])  # more zeros: the over at 0.5 is less likely
        self.assertGreater(inflated[2], plain[2])  # the same mean: the rest of the mass moves up
        self.assertTrue((dist.fair_line(mean, alpha, np.full(3, 0.1)) >= 0.5).all())

    def test_the_book_comparison_reads_the_zero_share(self) -> None:
        predictions = pd.DataFrame(
            {
                "game_id": ["001"], "player_id": [1], "season": [2024],
                "game_date": [pd.Timestamp("2024-11-01")], "actual": [0.0],
                "mean": [6.0], "alpha": [0.2], "zero": [0.1],
            }
        )  # fmt: skip
        lines = pd.DataFrame(
            {"game_id": ["001"], "player_id": [1], "consensus_line": [0.5], "outcome": ["under"]}
        )
        joined = pm.with_book(predictions, lines)
        expected = dist.p_over_no_push(6.0, 0.2, 0.5, 0.1)
        self.assertAlmostEqual(float(joined["model_p_over"].iloc[0]), float(expected))


if __name__ == "__main__":
    unittest.main()
