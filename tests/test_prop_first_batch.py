"""Tests for the 200-ideas report's first prop batch.

The modeled and per-player dispersions, the bagged booster, the market-pruned inputs and their
registration.
"""

from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from src.features.player_feature_sets import (
    ENGINEERED_COLUMNS,
    PLAYER_ALL_COLUMNS,
    PLAYER_IDENTIFIER_COLUMNS,
    PLAYER_INPUT_GROUPS,
    POSITION_COLUMNS,
    PRUNED_GROUPS,
    build_player_feature_set,
    pruned_columns,
)
from src.modeling import prop_distributions as dist
from src.modeling import prop_model as pm
from tests.test_prop_model import _frame

ALLOWED = [
    *PLAYER_IDENTIFIER_COLUMNS,
    *PLAYER_ALL_COLUMNS,
    *POSITION_COLUMNS,
    *ENGINEERED_COLUMNS,
    "played",
]


def _engineered_frame() -> pd.DataFrame:
    frame = _frame()
    rng = np.random.default_rng(2)
    for column in (*ENGINEERED_COLUMNS, *POSITION_COLUMNS):
        frame[column] = rng.normal(size=len(frame))
    frame["min_sd10"] = rng.uniform(1, 6, size=len(frame))
    frame["pts_sd20"] = rng.uniform(2, 8, size=len(frame))
    return frame


class TestPrunedInputs(unittest.TestCase):
    def test_pruned_sets_leave_out_exactly_the_pruned_groups(self) -> None:
        for stat, dropped in PRUNED_GROUPS.items():
            columns = set(pruned_columns(stat))
            for group, group_columns in PLAYER_INPUT_GROUPS.items():
                inside = set(group_columns) <= columns
                self.assertEqual(inside, group not in dropped, (stat, group))

    def test_the_pos_variant_adds_the_position_columns(self) -> None:
        built = build_player_feature_set("prop_pruned_pos_reb+engineered", ALLOWED)
        self.assertTrue(set(POSITION_COLUMNS) <= set(built.columns))
        self.assertTrue(set(ENGINEERED_COLUMNS) <= set(built.columns))
        self.assertNotIn("pts_g5", built.columns)  # scoring is pruned for rebounds

    def test_a_pruned_candidate_reads_its_markets_set(self) -> None:
        chosen = pm.candidate("lightgbm poisson pruned+pos+engineered binned")
        self.assertEqual(
            chosen.feature_set_name(pm.MARKETS["assists"]), "prop_pruned_pos_ast+engineered"
        )


class TestDispersions(unittest.TestCase):
    def test_the_moment_estimate_recovers_a_known_dispersion(self) -> None:
        rng = np.random.default_rng(3)
        mean, alpha = 12.0, 0.2
        draws = rng.negative_binomial(1 / alpha, 1 / (1 + alpha * mean), size=200_000)
        estimate = pm.moment_dispersion(draws.astype(float), np.full(len(draws), mean)).mean()
        self.assertAlmostEqual(float(estimate), alpha, delta=0.02)

    def test_player_factors_shrink_toward_one(self) -> None:
        players = np.array([1] * 5 + [2] * 500, dtype=np.int64)
        moment = np.array([1.0] * 5 + [1.0] * 500)
        base = np.full(len(players), 0.5)
        factors = pm.player_factors(players, moment, base)
        self.assertGreater(factors[2], factors[1])  # more rows, closer to the raw ratio of 2
        self.assertGreater(factors[1], 1.0)
        self.assertAlmostEqual(factors[2], (500 * 2 + 30) / 530, places=6)

    def test_every_first_batch_candidate_predicts_a_valid_distribution(self) -> None:
        frame = _engineered_frame()
        market = pm.MARKETS["points"]
        for chosen in pm.first_batch_candidates(market):
            fold = pm.fold_predictions(frame, market, chosen, 2014, ALLOWED)
            self.assertTrue((fold["mean"] > 0).all(), chosen.name)
            self.assertTrue(fold["alpha"].between(0, dist.MAX_ALPHA).all(), chosen.name)
            self.assertTrue(np.isfinite(pm.row_crps(fold, market)).all(), chosen.name)

    def test_an_unseen_player_keeps_the_binned_dispersion(self) -> None:
        frame = _engineered_frame()
        market = pm.MARKETS["points"]
        newcomer = frame["season"] == 2014
        frame.loc[newcomer, "player_id"] = 10_000 + frame.loc[newcomer, "player_id"]
        player = pm.fold_predictions(
            frame,
            market,
            pm.candidate("lightgbm poisson all+engineered mean-binned player-dispersion"),
            2014,
            ALLOWED,
        )
        plain = pm.fold_predictions(
            frame,
            market,
            pm.candidate("lightgbm poisson all+engineered mean-binned"),
            2014,
            ALLOWED,
        )
        np.testing.assert_allclose(player["alpha"], plain["alpha"])


class TestBagging(unittest.TestCase):
    def test_the_bag_averages_three_seeded_boosters(self) -> None:
        frame = _engineered_frame()
        fit = frame[frame["season"] < 2014]
        chosen = pm.candidate("lightgbm poisson bagged all+engineered mean-binned")
        bagged = pm.fit_mean(chosen, pm.MARKETS["points"], fit, ALLOWED)
        assert isinstance(bagged, pm.BaggedBoosterPredictor)
        rows = frame[frame["season"] == 2014]
        parts = np.mean([part(rows) for part in bagged.parts], axis=0)
        np.testing.assert_allclose(bagged(rows), parts)
        self.assertEqual(len(bagged.parts), len(pm.BAG_SEEDS))


class TestRegistration(unittest.TestCase):
    def test_each_market_gets_four_candidates_on_its_adopted_configuration(self) -> None:
        for market in pm.MARKETS.values():
            adopted = pm.candidate(pm.ADOPTED_BEFORE_FIRST_BATCH[market.name])
            found = pm.first_batch_candidates(market)
            self.assertEqual(len(found), 4, market.name)
            for registered in found:
                if registered.dispersion not in ("modeled",):
                    self.assertTrue(registered.dispersion.startswith(adopted.dispersion))

    def test_the_points_combination_joins_both_gains(self) -> None:
        (combined,) = pm.COMBINATION_CANDIDATES
        inputs = pm.candidate(
            "lightgbm poisson all+engineered+position_out+with_without+role_shift+shooting "
            "mean-binned"
        )
        dispersion = pm.candidate("lightgbm poisson all+engineered mean-binned player-dispersion")
        self.assertEqual(combined.feature_set, inputs.feature_set)
        self.assertEqual(combined.dispersion, dispersion.dispersion)
        self.assertEqual(combined.kind, inputs.kind)

    def test_older_candidates_keep_their_serialisation(self) -> None:
        # no field was added to PropCandidate, so saved runs keep their cache keys
        self.assertEqual(
            set(pm.candidate(pm.BASELINE).model_dump()),
            {"name", "kind", "feature_set", "dispersion", "recalibrate", "min_expected_minutes"},
        )


if __name__ == "__main__":
    unittest.main()
