"""Tests for the 200-ideas report's minutes batch (ideas 121, 129, 128, 47).

The minutes model's spread, the dispersion it scales and the batch's registration.
"""

from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from src.features import player_extra as px
from src.modeling import prop_distributions as dist
from src.modeling import prop_model as pm
from tests.test_prop_first_batch import ALLOWED, _engineered_frame


def _minutes_frame() -> pd.DataFrame:
    frame = _engineered_frame()
    rng = np.random.default_rng(5)
    # half the rows have steady minutes, half swing widely around the same expectation
    noisy = rng.random(len(frame)) < 0.5
    frame["min_sd10"] = np.where(noisy, 9.0, 1.0)
    frame["min_actual"] = frame["exp_min"] + rng.normal(size=len(frame)) * frame["min_sd10"]
    return frame


class TestMinutesSpread(unittest.TestCase):
    def test_the_spread_is_wider_where_minutes_swing(self) -> None:
        frame = _minutes_frame()
        spread = pm.MinutesSpread(frame[frame["season"] < 2014], ALLOWED)
        rows = frame[frame["season"] == 2014]
        values = spread(rows)
        self.assertTrue((values >= 0).all())
        wide = rows["min_sd10"].to_numpy() > 5
        self.assertGreater(values[wide].mean(), values[~wide].mean())

    def test_it_reads_only_allowed_inputs(self) -> None:
        spread = pm.MinutesSpread(_minutes_frame(), ALLOWED)
        self.assertNotIn(pm.MINUTES_LABEL, spread.columns)
        self.assertTrue(set(spread.columns) <= set(ALLOWED))

    def test_every_minutes_candidate_predicts_a_valid_distribution(self) -> None:
        frame = _minutes_frame()
        for market in pm.MARKETS.values():
            for chosen in pm.minutes_batch_candidates(market):
                if "return_ramp" in chosen.feature_set or "position_out" in chosen.feature_set:
                    continue  # the synthetic frame has no gold.player_extra_features columns
                fold = pm.fold_predictions(frame, market, chosen, 2014, ALLOWED)
                self.assertTrue(fold["alpha"].between(0, dist.MAX_ALPHA).all(), chosen.name)
                self.assertTrue(np.isfinite(pm.row_crps(fold, market)).all(), chosen.name)


class TestRegistration(unittest.TestCase):
    def test_each_market_gets_three_candidates_on_its_adopted_model(self) -> None:
        for market in pm.MARKETS.values():
            adopted = pm.candidate(pm.ADOPTED_BEFORE_MINUTES_BATCH[market.name])
            found = pm.minutes_batch_candidates(market)
            self.assertEqual(len(found), 3, market.name)
            for registered in found:
                self.assertTrue(registered.feature_set.startswith(adopted.feature_set))
                self.assertTrue(registered.dispersion.startswith(adopted.dispersion))

    def test_points_rebounds_and_pra_took_their_minutes_batch_winner(self) -> None:
        winners = {"points": "+return_ramp", "rebounds": "", "pra": "+return_ramp"}
        for market in pm.MARKETS.values():
            now = pm.candidate(pm.ADOPTED_BEFORE_PRA_COMBINATION[market.name])
            before = pm.candidate(pm.ADOPTED_BEFORE_MINUTES_BATCH[market.name])
            if market.name not in winners:
                self.assertEqual(now, before)  # assists kept its model
                continue
            self.assertIn(now, pm.minutes_batch_candidates(market))
            self.assertEqual(now.feature_set, before.feature_set + winners[market.name])
            self.assertEqual(now.dispersion, f"{before.dispersion}_minutes")


class TestPraCombination(unittest.TestCase):
    def test_it_joins_the_new_inputs_and_the_minutes_spread(self) -> None:
        inputs = pm.candidate(
            "lightgbm poisson all+engineered+position_out+with_without+role_shift+shooting "
            "mean-binned"
        )
        adopted = pm.candidate(pm.ADOPTED_BEFORE_PRA_COMBINATION["pra"])
        for combined in pm.PRA_COMBINATION_CANDIDATES:
            self.assertTrue(combined.feature_set.startswith(inputs.feature_set))
            self.assertEqual(combined.dispersion, adopted.dispersion)
            self.assertIs(pm.candidate(combined.name), combined)
        names = {c.name for c in pm.PRA_COMBINATION_CANDIDATES}
        self.assertNotIn(adopted.name, names)
        self.assertEqual(len(names), 2)

    def test_only_pra_took_the_combination(self) -> None:
        (with_ramp, _) = pm.PRA_COMBINATION_CANDIDATES
        for market, name in pm.ADOPTED_BEFORE_ZERO_INFLATION.items():
            expected = (
                with_ramp.name if market == "pra" else pm.ADOPTED_BEFORE_PRA_COMBINATION[market]
            )
            self.assertEqual(name, expected)


class TestReturnRamp(unittest.TestCase):
    def test_the_ramp_counts_appearances_since_a_return(self) -> None:
        missed = [0, 0, 4, 0, 0, 1, 0]
        rows = pd.DataFrame(
            {
                "game_id": [f"{g:03d}" for g in range(len(missed))],
                "player_id": 1,
                "season": 2024,
                "game_date": pd.date_range("2024-11-01", periods=len(missed), freq="2D"),
                "games_missed_before": missed,
            }
        )
        ramp = px.return_ramp(rows).set_index("game_id")
        cap = px.RAMP_CAP
        self.assertEqual(ramp["games_since_return"].tolist(), [cap, cap, 0, 1, 2, 3, 4])
        self.assertEqual(ramp["last_absence_games"].tolist(), [0, 0, 4, 4, 4, 4, 4])

    def test_the_ramp_ends_at_the_cap_and_resets_each_season(self) -> None:
        missed = [5] + [0] * (px.RAMP_CAP + 1) + [0]
        rows = pd.DataFrame(
            {
                "game_id": [f"{g:03d}" for g in range(len(missed))],
                "player_id": 1,
                "season": [2024] * (len(missed) - 1) + [2025],
                "game_date": pd.date_range("2024-11-01", periods=len(missed), freq="2D"),
                "games_missed_before": missed,
            }
        )
        ramp = px.return_ramp(rows).set_index("game_id")
        self.assertEqual(int(ramp["games_since_return"].iloc[px.RAMP_CAP]), px.RAMP_CAP)
        self.assertEqual(int(ramp["last_absence_games"].iloc[px.RAMP_CAP]), 0)
        self.assertEqual(int(ramp["games_since_return"].iloc[-1]), px.RAMP_CAP)  # new season


if __name__ == "__main__":
    unittest.main()
