"""Tests for src.modeling.prop_distributions: the negative binomial and its scores."""

from __future__ import annotations

import unittest

import numpy as np
from scipy import stats

from src.modeling import prop_distributions as dist


class TestDistribution(unittest.TestCase):
    def test_the_moments_follow_mean_and_alpha(self) -> None:
        mean, alpha = 12.0, 0.2
        support = np.arange(0, 400)
        pmf = np.diff(dist.cdf(support, mean, alpha), prepend=0.0)
        self.assertAlmostEqual(float(pmf.sum()), 1.0, places=6)
        average = float((support * pmf).sum())
        variance = float(((support - average) ** 2 * pmf).sum())
        self.assertAlmostEqual(average, mean, places=4)
        self.assertAlmostEqual(variance, mean + alpha * mean**2, places=3)

    def test_zero_alpha_is_the_poisson(self) -> None:
        support = np.arange(0, 40)
        np.testing.assert_allclose(
            dist.cdf(support, 6.0, 0.0), stats.poisson.cdf(support, 6.0), atol=1e-4
        )

    def test_the_dispersion_is_recovered_from_simulated_counts(self) -> None:
        rng = np.random.default_rng(3)
        mean = rng.uniform(3, 25, 60_000)
        size = 1 / 0.15
        counts = rng.negative_binomial(size, size / (size + mean))
        self.assertAlmostEqual(dist.fit_dispersion(counts, mean), 0.15, delta=0.01)

    def test_over_and_under_and_push_cover_every_outcome(self) -> None:
        for line in (9.5, 10.0):
            over = dist.p_over(10.0, 0.1, line)
            under = dist.p_under(10.0, 0.1, line)
            push = stats.nbinom.pmf(10, 10, 0.5) if line == 10.0 else 0.0
            self.assertAlmostEqual(float(over + under + push), 1.0, places=9)

    def test_p_over_falls_as_the_line_rises(self) -> None:
        lines = np.arange(0.5, 30.5, 1.0)
        probabilities = dist.p_over(12.0, 0.15, lines)
        self.assertTrue(np.all(np.diff(probabilities) < 0))

    def test_a_half_point_line_never_pushes(self) -> None:
        over = dist.p_over_no_push(10.0, 0.1, 9.5)
        self.assertAlmostEqual(float(over), float(dist.p_over(10.0, 0.1, 9.5)), places=12)

    def test_the_fair_line_is_a_half_point_next_to_the_median(self) -> None:
        mean = np.array([0.4, 4.2, 10.0, 25.0])
        fair = dist.fair_line(mean, 0.1)
        middle = dist.median(mean, 0.1)
        self.assertTrue(np.all(fair % 1 == 0.5))
        self.assertTrue(np.all(np.abs(fair - middle) <= 1.0))
        self.assertTrue(np.all(np.abs(dist.p_over(mean, 0.1, fair) - 0.5) < 0.2))


class TestScores(unittest.TestCase):
    def test_rps_matches_brute_force(self) -> None:
        outcome, mean, alpha, cap = 7, 6.0, 0.1, 80
        brute = sum(
            (float(dist.cdf(k, mean, alpha)) - (1.0 if k >= outcome else 0.0)) ** 2
            for k in range(cap)
        )
        self.assertAlmostEqual(float(dist.rps([outcome], [mean], [alpha], cap)[0]), brute, places=9)

    def test_rps_at_one_threshold_is_the_brier_score(self) -> None:
        rng = np.random.default_rng(1)
        outcomes = rng.poisson(6, 500)
        probability = dist.cdf(5, 6.0, 0.0)
        brier = float(((probability - (outcomes <= 5)) ** 2).mean())
        thresholds = dist.rps(outcomes, np.full(500, 6.0), 0.0, 6) - dist.rps(
            outcomes, np.full(500, 6.0), 0.0, 5
        )
        self.assertAlmostEqual(float(thresholds.mean()), brier, places=9)

    def test_the_true_distribution_scores_better_than_a_wrong_one(self) -> None:
        rng = np.random.default_rng(2)
        mean = rng.uniform(4, 20, 20_000)
        size = 1 / 0.2
        counts = rng.negative_binomial(size, size / (size + mean))
        right = dist.rps(counts, mean, 0.2, 100).mean()
        shifted = dist.rps(counts, mean * 1.3, 0.2, 100).mean()
        self.assertLess(right, shifted)

    def test_pit_is_uniform_under_the_true_distribution(self) -> None:
        rng = np.random.default_rng(4)
        mean = rng.uniform(4, 20, 30_000)
        size = 1 / 0.2
        counts = rng.negative_binomial(size, size / (size + mean))
        histogram, _ = np.histogram(dist.pit(counts, mean, 0.2), bins=10, range=(0, 1))
        self.assertLess(histogram.max() / histogram.min(), 1.15)

    def test_interval_coverage_matches_what_the_model_expects(self) -> None:
        rng = np.random.default_rng(5)
        mean = rng.uniform(4, 20, 30_000)
        size = 1 / 0.2
        counts = rng.negative_binomial(size, size / (size + mean))
        observed, expected = dist.interval_coverage(counts, mean, 0.2, 0.8)
        self.assertAlmostEqual(observed, expected, delta=0.01)

    def test_poisson_deviance_is_zero_for_a_perfect_mean(self) -> None:
        self.assertAlmostEqual(float(dist.poisson_deviance([5.0], [5.0])[0]), 0.0)
        self.assertGreater(float(dist.poisson_deviance([0.0], [2.0])[0]), 0)

    def test_binned_dispersion_picks_up_a_difference_between_bins(self) -> None:
        rng = np.random.default_rng(6)
        key = rng.uniform(0, 40, 40_000)
        mean = np.full(40_000, 8.0)
        alpha = np.where(key < 20, 0.05, 0.4)
        size = 1 / alpha
        counts = rng.negative_binomial(size, size / (size + mean))
        edges = np.array([20.0])
        fitted = dist.fit_dispersion_binned(counts, mean, key, edges)
        self.assertAlmostEqual(float(fitted[0]), 0.05, delta=0.02)
        self.assertAlmostEqual(float(fitted[1]), 0.4, delta=0.04)
        per_row = dist.dispersion_for(np.array([5.0, 30.0]), edges, fitted)
        self.assertLess(per_row[0], per_row[1])


if __name__ == "__main__":
    unittest.main()
