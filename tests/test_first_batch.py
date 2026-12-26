"""Tests for the 200-ideas report's first batch.

Training policies, the margin model, the league trends table's windows and the registered
candidates.
"""

from __future__ import annotations

import unittest

import numpy as np
import pandas as pd
from pydantic import ValidationError

from src.features import feature_sets, league_trends
from src.modeling import model_experiments, run_models, win_model


def _frame(seasons: tuple[int, ...] = (2011, 2012, 2013, 2014), games: int = 200) -> pd.DataFrame:
    rng = np.random.default_rng(1)
    rows = len(seasons) * games
    strength = rng.normal(size=rows)
    margin = np.round(8 * strength + rng.normal(scale=12, size=rows)).astype(int)
    margin[margin == 0] = 1
    return pd.DataFrame(
        {
            "season": np.repeat(seasons, games),
            "x": strength,
            "margin": margin,
            "label": (margin > 0).astype(int),
        }
    )


class TestTrainingPolicy(unittest.TestCase):
    def test_window_and_exclusions_choose_the_training_seasons(self) -> None:
        seasons = pd.Series([2010, 2011, 2012, 2013, 2014])
        window = run_models.TrainingPolicy(window_seasons=2)
        self.assertEqual(seasons[window.keeps(seasons, 2014)].tolist(), [2012, 2013])
        excluded = run_models.TrainingPolicy(excluded_seasons=(2012,))
        self.assertEqual(seasons[excluded.keeps(seasons, 2014)].tolist(), [2010, 2011, 2013])

    def test_half_life_halves_the_weight_each_half_life(self) -> None:
        policy = run_models.TrainingPolicy(half_life_seasons=2.0)
        weights = policy.weights(pd.Series([2013, 2011, 2009]), 2014)
        assert weights is not None
        np.testing.assert_allclose(weights, [1.0, 0.5, 0.25])
        self.assertIsNone(run_models.TrainingPolicy().weights(pd.Series([2013]), 2014))

    def test_walk_forward_trains_only_on_the_kept_seasons(self) -> None:
        frame = _frame()
        seen: list[int] = []

        def spy(
            x_fit: pd.DataFrame, y_fit: pd.Series[int], x_cal: pd.DataFrame, y_cal: pd.Series[int]
        ) -> run_models.ProbabilityModel:
            seen.append(len(x_fit) + len(x_cal))
            return run_models.logistic_builder(1.0)(x_fit, y_fit, x_cal, y_cal)

        run_models.walk_forward_predictions(
            frame[["x"]],
            frame["label"],
            frame["season"],
            spy,
            (2013, 2014),
            policy=run_models.TrainingPolicy(window_seasons=1),
        )
        self.assertEqual(seen, [200, 200])

    def test_weights_need_a_builder_that_takes_them(self) -> None:
        frame = _frame()
        with self.assertRaises(TypeError):
            run_models.walk_forward_predictions(
                frame[["x"]],
                frame["label"],
                frame["season"],
                run_models.logistic_builder(1.0),
                (2013,),
                policy=run_models.TrainingPolicy(half_life_seasons=2.0),
            )


class TestWeightedLogistic(unittest.TestCase):
    def test_equal_weights_match_the_plain_logistic(self) -> None:
        frame = _frame()
        x, y = frame[["x"]], frame["label"]
        plain = run_models.logistic_builder(0.1)(x[:600], y[:600], x[600:], y[600:])
        weighted = run_models.WeightedLogisticBuilder(0.1)(x[:600], y[:600], x[600:], y[600:])
        np.testing.assert_allclose(
            plain.predict_proba(x)[:, 1], weighted.predict_proba(x)[:, 1], rtol=1e-6
        )

    def test_a_half_life_changes_the_walk_forward(self) -> None:
        frame = _frame()

        def predictions(half_life: float | None) -> pd.Series[float]:
            return run_models.walk_forward_predictions(
                frame[["x"]],
                frame["label"],
                frame["season"],
                run_models.WeightedLogisticBuilder(1.0),
                (2013, 2014),
                policy=run_models.TrainingPolicy(half_life_seasons=half_life),
            )["probability"]

        self.assertFalse(np.allclose(predictions(1.0), predictions(None)))


class TestMarginRidge(unittest.TestCase):
    def test_margins_become_calibrated_win_probabilities(self) -> None:
        frame = _frame(games=1000)
        predictions = run_models.walk_forward_predictions(
            frame[["x"]],
            frame["margin"],
            frame["season"],
            run_models.margin_ridge_builder(1.0),
            (2014,),
        )
        won = (frame.loc[predictions.index, "margin"] > 0).astype(int)
        probability = predictions["probability"]
        self.assertTrue(probability.between(0, 1).all())
        # stronger home sides get higher probabilities, and the mean is about right
        self.assertGreater(np.corrcoef(probability, frame.loc[predictions.index, "x"])[0, 1], 0.9)
        self.assertAlmostEqual(float(probability.mean()), float(won.mean()), delta=0.04)

    def test_a_margin_candidate_is_fit_on_margins(self) -> None:
        chosen = win_model.candidate("availability C=0.1 margin ridge alpha=30")
        rows = pd.DataFrame({"home_score": [110, 90], "away_score": [100, 95], "home_win": [1, 0]})
        self.assertEqual(chosen.fit_labels(rows).tolist(), [10, -5])
        plain = win_model.candidate(win_model.FAMILY_BASELINE)
        self.assertEqual(plain.fit_labels(rows).tolist(), [1, 0])


class TestFirstBatchCandidates(unittest.TestCase):
    def test_every_idea_is_registered_on_both_bases(self) -> None:
        suites = model_experiments.first_batch_suites()
        # six ideas on the adopted model, five on the family baseline (no era inputs there)
        self.assertEqual(len(suites), 11)
        registered = {c.name for c in win_model.CANDIDATES}
        for _, base, candidates in suites:
            self.assertIn(base, registered)
            self.assertTrue(all(c.name.startswith(base) for c in candidates))
            self.assertTrue(all(c.name in registered for c in candidates))

    def test_policy_candidates_stay_out_of_the_older_suites(self) -> None:
        self.assertTrue(all(c.policy is None for c in model_experiments.all_columns_candidates()))

    def test_a_half_life_needs_a_logistic_candidate(self) -> None:
        with self.assertRaises(ValidationError):
            win_model.Candidate(
                name="x",
                kind="lightgbm",
                feature_set="availability",
                policy=run_models.TrainingPolicy(half_life_seasons=2.0),
            )

    def test_the_era_set_swaps_only_the_level_columns(self) -> None:
        allowed = [
            *feature_sets.build_feature_set(feature_sets.ALL_COLUMNS_SET, _allow_all()).columns,
            *(f"{c}_era_z" for c in feature_sets.ERA_LEVEL_COLUMNS),
        ]
        plain = feature_sets.build_feature_set(feature_sets.ALL_COLUMNS_SET, allowed).columns
        era = feature_sets.build_feature_set(feature_sets.ALL_COLUMNS_ERA_SET, allowed).columns
        self.assertEqual(len(plain), len(era))
        swapped = {c for c in plain if c not in era}
        self.assertEqual(swapped, set(feature_sets.ERA_LEVEL_COLUMNS))
        self.assertEqual(set(league_trends.ERA_COLUMNS), set(feature_sets.ERA_LEVEL_COLUMNS))


def _allow_all() -> list[str]:
    columns: list[str] = [
        *feature_sets.COMPACT_COLUMNS,
        *feature_sets.AVAILABILITY_COLUMNS,
        *(c for family in feature_sets.FAMILY_COLUMNS.values() for c in family),
    ]
    return list(dict.fromkeys(columns))


class TestLeagueTrends(unittest.TestCase):
    def test_a_window_never_includes_its_own_day(self) -> None:
        event_days = np.array([1.0, 1.0, 2.0, 3.0])
        self.assertEqual(league_trends.games_before(event_days, np.array([1.0, 2.0, 4.0])).tolist(),
                         [0, 2, 4])  # fmt: skip

    def test_trailing_mean_uses_the_last_values_only(self) -> None:
        values = np.array([1.0, 2.0, 3.0, 4.0])
        means = league_trends.trailing_mean(values, np.array([0, 2, 4]), window=2)
        self.assertTrue(np.isnan(means[0]))
        np.testing.assert_allclose(means[1:], [1.5, 3.5])

    def test_frame_home_edge_ignores_neutral_and_later_games(self) -> None:
        spine = pd.DataFrame(
            {
                "game_id": ["1", "2", "3", "4"],
                "game_date": pd.to_datetime(
                    ["2020-01-01", "2020-01-01", "2020-01-02", "2020-01-03"]
                ),
                "played": [True, True, True, False],
                "neutral_site": [False, True, False, False],
                "home_score": [110, 100, 90, None],
                "away_score": [100, 120, 100, None],
            }
        )
        context = pd.DataFrame({"game_id": ["1", "2", "3", "4"], "pace": [1.0, 2.0, 3.0, 4.0]})
        frame = league_trends.league_trends_frame(spine, context, era_columns=("pace",))
        margin = frame.set_index("game_id")["league_home_margin_g500"]
        self.assertTrue(np.isnan(margin["1"]) and np.isnan(margin["2"]))
        self.assertEqual(margin["3"], 10.0)  # game 1 only: game 2 is neutral
        self.assertEqual(margin["4"], 0.0)  # games 1 and 3
        self.assertIn("pace_era_z", frame.columns)


if __name__ == "__main__":
    unittest.main()
