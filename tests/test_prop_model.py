"""Tests for src.modeling.prop_model: candidates, walk-forward folds and the book comparison."""

from __future__ import annotations

import unittest
from collections.abc import Sequence
from typing import Any
from unittest import mock

import numpy as np
import pandas as pd

from src.features.feature_sets import FeatureLeakageError, FeatureSet, require_pre_game_features
from src.features.player_feature_sets import (
    PLAYER_ALL_COLUMNS,
    PLAYER_IDENTIFIER_COLUMNS,
    build_player_feature_set,
    core_columns,
)
from src.modeling import prop_distributions as dist
from src.modeling import prop_model as pm
from src.modeling.calibration_metrics import paired_brier_difference, paired_loss_difference

ALLOWED = [*PLAYER_IDENTIFIER_COLUMNS, *PLAYER_ALL_COLUMNS, "played"]


def _frame(
    n_per_season: int = 400, seasons: tuple[int, ...] = (2011, 2012, 2013, 2014)
) -> pd.DataFrame:
    """A synthetic player-game frame where points follow minutes times a player rate."""
    rng = np.random.default_rng(0)
    rows = []
    game = 0
    for season in seasons:
        for index in range(n_per_season):
            rate = rng.uniform(0.2, 0.8)
            minutes = rng.uniform(10, 38)
            row: dict[str, Any] = {column: rng.normal() for column in PLAYER_ALL_COLUMNS}
            row.update(
                season=season,
                game_date=pd.Timestamp(f"{season}-11-01") + pd.Timedelta(days=index // 4),
                game_id=f"{game:010d}",
                player_id=index % 50,
                n_prior=10 + index,
                exp_min=minutes,
                min_season_mean=minutes,
                pts_per36_season=36 * rate,
                pts_g10=minutes * rate,
                pts=int(rng.poisson(minutes * rate)),
                reb=int(rng.poisson(5)),
                ast=int(rng.poisson(3)),
            )
            rows.append(row)
            game += 1
    frame = pd.DataFrame(rows)
    frame["pra"] = frame["pts"] + frame["reb"] + frame["ast"]
    return frame


class TestRegistry(unittest.TestCase):
    def test_candidate_names_are_unique(self) -> None:
        names = [c.name for c in pm.PROP_CANDIDATES]
        self.assertEqual(len(names), len(set(names)))

    def test_the_baseline_and_the_adopted_models_are_registered(self) -> None:
        pm.candidate(pm.BASELINE)
        for name in [*pm.ADOPTED_PROP_MODELS.values(), *pm.ADOPTED_BEFORE_ENGINEERED.values()]:
            pm.candidate(name)

    def test_the_pre_batch_models_are_the_earlier_ones_with_the_engineered_columns(self) -> None:
        for market in pm.MARKETS:
            before = pm.candidate(pm.ADOPTED_BEFORE_ENGINEERED[market])
            now = pm.candidate(pm.ADOPTED_BEFORE_FIRST_BATCH[market])
            self.assertEqual(now.feature_set, before.feature_set + "+engineered")
            self.assertEqual(now.dispersion, before.dispersion)

    def test_only_points_took_the_first_batch_combination(self) -> None:
        for market, name in pm.ADOPTED_BEFORE_MINUTES_BATCH.items():
            expected = (
                pm.COMBINATION_CANDIDATES[0].name
                if market == "points"
                else pm.ADOPTED_BEFORE_FIRST_BATCH[market]
            )
            self.assertEqual(name, expected)

    def test_an_unregistered_candidate_is_refused(self) -> None:
        with self.assertRaises(KeyError):
            pm.candidate("not registered")

    def test_sum_of_components_applies_to_pra_only(self) -> None:
        names = {c.name for c in pm.candidates_for(pm.MARKETS["points"])}
        self.assertNotIn("sum of components", names)
        pra = {c.name for c in pm.candidates_for(pm.MARKETS["pra"])}
        self.assertIn("sum of components", pra)

    def test_every_market_has_a_core_set_on_the_allowlist(self) -> None:
        for market in pm.MARKETS.values():
            self.assertTrue(core_columns(market.stat))
            build_player_feature_set(f"prop_core_{market.stat}", ALLOWED)

    def test_the_player_identifier_guard_works(self) -> None:
        leaky = FeatureSet(name="leaky", columns=("exp_min", "player_id"))
        with self.assertRaises(FeatureLeakageError):
            require_pre_game_features(leaky, ALLOWED, PLAYER_IDENTIFIER_COLUMNS)
        unknown = FeatureSet(name="unknown", columns=("exp_min", "actual_points"))
        with self.assertRaises(FeatureLeakageError):
            require_pre_game_features(unknown, ALLOWED, PLAYER_IDENTIFIER_COLUMNS)

    def test_labels_are_not_inputs(self) -> None:
        for label in ("pts", "reb", "ast", "pra", "min_actual", "overtimes"):
            self.assertNotIn(label, PLAYER_ALL_COLUMNS)


class TestWalkForward(unittest.TestCase):
    def setUp(self) -> None:
        self.frame = _frame()
        self.market = pm.MARKETS["points"]

    def test_a_fold_trains_on_earlier_seasons_only(self) -> None:
        trained: list[set[int]] = []
        original = pm.fit_mean

        def spy(
            chosen: pm.PropCandidate,
            market: pm.PropMarket,
            fit: pd.DataFrame,
            allowed: Sequence[str],
            columns: Sequence[str] | None = None,
        ) -> pm.MeanPredictor:
            trained.append(set(fit["season"]))
            return original(chosen, market, fit, allowed, columns)

        pm.fit_mean = spy
        try:
            fold = pm.fold_predictions(
                self.frame, self.market, pm.candidate("minutes x rate"), 2013, ALLOWED
            )
        finally:
            pm.fit_mean = original
        self.assertEqual(set(fold["season"]), {2013})
        self.assertTrue(all(season < 2013 for seasons in trained for season in seasons))

    def test_the_first_season_has_nothing_to_train_on(self) -> None:
        with self.assertRaises(ValueError):
            pm.fold_predictions(self.frame, self.market, pm.candidate(pm.BASELINE), 2011, ALLOWED)

    def test_changing_a_test_label_does_not_change_the_prediction(self) -> None:
        chosen = pm.candidate("glm core")
        base = pm.fold_predictions(self.frame, self.market, chosen, 2013, ALLOWED)
        edited = self.frame.copy()
        edited.loc[edited["season"] == 2013, "pts"] += 50
        again = pm.fold_predictions(edited, self.market, chosen, 2013, ALLOWED)
        np.testing.assert_allclose(base["mean"], again["mean"])
        np.testing.assert_allclose(base["alpha"], again["alpha"])

    def test_a_model_that_knows_minutes_beats_the_season_average(self) -> None:
        base = pm.fold_predictions(
            self.frame, self.market, pm.candidate(pm.BASELINE), 2013, ALLOWED
        )
        better = pm.fold_predictions(
            self.frame, self.market, pm.candidate("minutes x rate"), 2013, ALLOWED
        )
        self.assertLess(
            pm.score_predictions(better, self.market).crps,
            pm.score_predictions(base, self.market).crps + 1e-9,
        )

    def test_a_rebuilt_newer_column_changes_the_fingerprint_but_an_older_one_does_not(self) -> None:
        frame = pd.DataFrame(
            {
                "game_id": ["a", "b"],
                "pts": [10, 20],
                "reb": [1, 2],
                "ast": [3, 4],
                "eng_pts_proj": [1.0, 2.0],
                "exp_min": [30.0, 31.0],
            }
        )
        changed = frame.copy()
        changed["eng_pts_proj"] = [1.0, 2.5]
        changed["exp_min"] = [30.0, 32.0]
        self.assertEqual(
            pm.frame_fingerprint(frame, ["exp_min"]), pm.frame_fingerprint(changed, ["exp_min"])
        )
        self.assertNotEqual(
            pm.frame_fingerprint(frame, ["exp_min", "eng_pts_proj"]),
            pm.frame_fingerprint(changed, ["exp_min", "eng_pts_proj"]),
        )
        # from the next model version every input column counts, not only the newer ones
        with mock.patch.object(pm, "MODEL_VERSION", str(pm.FULL_FINGERPRINT_VERSION)):
            self.assertNotEqual(
                pm.frame_fingerprint(frame, ["exp_min"]),
                pm.frame_fingerprint(changed, ["exp_min"]),
            )

    def test_scoring_uses_the_scoring_population(self) -> None:
        fold = pm.fold_predictions(
            self.frame, self.market, pm.candidate("minutes x rate"), 2013, ALLOWED
        )
        score = pm.score_predictions(fold, self.market)
        self.assertEqual(score.rows, int(fold["in_scope"].sum()))
        self.assertLess(score.rows, len(fold))
        self.assertGreater(score.crps, 0)

    def test_the_saved_run_is_reused_only_for_the_same_data(self) -> None:
        market = self.market
        chosen = pm.candidate(pm.BASELINE)
        one = pm.cache_path(market, chosen, (2012, 2013), "100-a-5", ())
        same = pm.cache_path(market, chosen, (2012, 2013), "100-a-5", ())
        other = pm.cache_path(market, chosen, (2012, 2013), "101-a-5", ())
        self.assertEqual(one, same)
        self.assertTrue(one.is_absolute())
        self.assertNotEqual(one, other)


class TestFeatureEngineering(unittest.TestCase):
    def test_extra_groups_extend_a_base_set(self) -> None:
        from src.features.player_feature_sets import EXTRA_GROUPS, POSITION_COLUMNS

        allowed = [
            *ALLOWED,
            *POSITION_COLUMNS,
            *(c for group in EXTRA_GROUPS.values() for c in group),
        ]
        plain = build_player_feature_set("prop_all_pos", allowed)
        extended = build_player_feature_set("prop_all_pos+bayes+kalman", allowed)
        self.assertEqual(extended.columns[: len(plain.columns)], plain.columns)
        self.assertEqual(
            extended.columns[len(plain.columns) :],
            (*EXTRA_GROUPS["bayes"], *EXTRA_GROUPS["kalman"]),
        )
        self.assertEqual(extended.name, "prop_all_pos+bayes+kalman")

    def test_extra_columns_must_be_on_the_allowlist(self) -> None:
        with self.assertRaises(FeatureLeakageError):
            build_player_feature_set("prop_all+bayes", ALLOWED)

    def test_unknown_groups_are_refused(self) -> None:
        from src.features.feature_sets import UnknownFeatureSetError

        with self.assertRaises(UnknownFeatureSetError):
            build_player_feature_set("prop_all+nonsense", ALLOWED)
        with self.assertRaises(ValueError):
            pm.PropCandidate(name="x", kind="lightgbm_poisson", feature_set="all+nonsense")

    def test_old_candidates_keep_their_serialisation(self) -> None:
        adopted = pm.candidate("lightgbm poisson all mean-binned")
        self.assertIn('"feature_set":"all"', adopted.model_dump_json())
        self.assertEqual(adopted.feature_set_name(pm.MARKETS["points"]), "prop_all")

    def test_each_market_gets_candidates_on_its_adopted_inputs(self) -> None:
        for market in pm.MARKETS.values():
            adopted = pm.candidate(pm.ADOPTED_BEFORE_ENGINEERED[market.name])
            own = [c for c in pm.fe_candidates(market) if c.kind == "lightgbm_poisson"]
            self.assertEqual(len(own), len(pm.FE_GROUP_SETS))
            for registered in own:
                self.assertEqual(registered.feature_set.split("+")[0], adopted.feature_set)
                self.assertEqual(registered.dispersion, adopted.dispersion)
            self.assertIn("bayes rate x minutes", [c.name for c in pm.fe_candidates(market)])

    def test_fe_candidates_are_registered_but_not_in_the_choice_pool(self) -> None:
        names = [c.name for c in pm.ALL_CANDIDATES]
        self.assertEqual(len(names), len(set(names)))
        for market in pm.MARKETS.values():
            self.assertFalse(set(pm.FE_CANDIDATES) & set(pm.candidates_for(market)))

    def test_bayes_rate_is_expected_minutes_times_the_rate(self) -> None:
        rows = pd.DataFrame({"exp_min": [30.0, 10.0], "bayes_pts_rate": [0.5, 0.4]})
        predictor = pm.fit_mean(
            pm.candidate("bayes rate x minutes"), pm.MARKETS["points"], rows, ALLOWED
        )
        np.testing.assert_allclose(predictor(rows), [15.0, 4.0])


class TestPairedLoss(unittest.TestCase):
    def test_it_equals_the_brier_difference_on_brier_losses(self) -> None:
        rng = np.random.default_rng(7)
        n = 2_000
        labels = rng.integers(0, 2, n)
        baseline = rng.uniform(0.2, 0.8, n)
        candidate = np.clip(baseline + rng.normal(0, 0.05, n), 0.01, 0.99)
        dates = pd.Timestamp("2020-01-01") + pd.to_timedelta(rng.integers(0, 60, n), unit="D")
        seasons = np.where(np.arange(n) < n // 2, 2019, 2020)
        brier = paired_brier_difference(labels, baseline, candidate, dates, seasons)
        generic = paired_loss_difference(
            (baseline - labels) ** 2, (candidate - labels) ** 2, dates, seasons
        )
        self.assertEqual(brier.model_dump(), generic.model_dump())


class TestBook(unittest.TestCase):
    def test_a_model_equal_to_the_book_has_no_difference(self) -> None:
        rng = np.random.default_rng(8)
        n = 1_000
        p = rng.uniform(0.3, 0.7, n)
        joined = pd.DataFrame(
            {
                "over": (rng.uniform(size=n) < p).astype(int),
                "model_p_over": p,
                "p_over_novig": p,
                "game_date": pd.Timestamp("2024-01-01")
                + pd.to_timedelta(rng.integers(0, 30, n), unit="D"),
                "season": 2024,
            }
        )
        result = pm.book_comparison(joined)
        self.assertAlmostEqual(result.comparison.mean_difference, 0.0)
        self.assertAlmostEqual(result.brier_model, result.brier_book)

    def test_with_book_computes_the_models_p_over_at_the_consensus_line(self) -> None:
        predictions = pd.DataFrame(
            {
                "game_id": ["g"], "player_id": [1], "season": [2024],
                "game_date": [pd.Timestamp("2024-01-01")], "actual": [12.0],
                "mean": [10.0], "alpha": [0.1],
            }
        )  # fmt: skip
        lines = pd.DataFrame(
            {
                "game_id": ["g"], "player_id": [1], "season": [2024],
                "game_date": [pd.Timestamp("2024-01-01")], "consensus_line": [9.5],
                "p_over_novig": [0.5], "outcome": ["over"], "actual": [12.0],
            }
        )  # fmt: skip
        joined = pm.with_book(predictions, lines)
        self.assertAlmostEqual(
            float(joined["model_p_over"].iloc[0]), float(dist.p_over(10.0, 0.1, 9.5)), places=9
        )
        self.assertEqual(int(joined["over"].iloc[0]), 1)


if __name__ == "__main__":
    unittest.main()


class TestMinutesFloor(unittest.TestCase):
    def setUp(self) -> None:
        self.frame = _frame()
        self.market = pm.MARKETS["points"]

    def test_the_20_minute_family_mirrors_the_registry(self) -> None:
        self.assertEqual(len(pm.MIN20_CANDIDATES), len(pm.BASE_CANDIDATES))
        for base, floored in zip(pm.BASE_CANDIDATES, pm.MIN20_CANDIDATES, strict=True):
            self.assertEqual(floored.name, "20+ " + base.name)
            self.assertEqual(floored.kind, base.kind)
            self.assertEqual(floored.min_expected_minutes, 20.0)
            self.assertIsNone(base.min_expected_minutes)
        names = [c.name for c in pm.ALL_CANDIDATES]
        self.assertEqual(len(names), len(set(names)))

    def test_each_family_has_its_own_baseline(self) -> None:
        self.assertEqual(pm.baseline_name("lightgbm poisson all"), pm.BASELINE)
        self.assertEqual(pm.baseline_name("20+ glm core"), "20+ season average")
        for name in pm.ADOPTED_MIN20_MODELS.values():
            pm.candidate(name)

    def test_the_candidate_lists_are_separate(self) -> None:
        everyone = {c.name for c in pm.candidates_for(self.market)}
        floored = {c.name for c in pm.candidates_for(self.market, minutes=True)}
        self.assertFalse(everyone & floored)
        self.assertNotIn("20+ sum of components", floored)

    def test_a_20_minute_model_trains_and_predicts_only_such_players(self) -> None:
        seen: list[float] = []
        original = pm.fit_mean

        def spy(
            chosen: pm.PropCandidate,
            market: pm.PropMarket,
            fit: pd.DataFrame,
            allowed: Sequence[str],
            columns: Sequence[str] | None = None,
        ) -> pm.MeanPredictor:
            seen.append(float(fit["exp_min"].min()))
            return original(chosen, market, fit, allowed, columns)

        pm.fit_mean = spy
        try:
            fold = pm.fold_predictions(
                self.frame, self.market, pm.candidate("20+ glm core"), 2013, ALLOWED
            )
        finally:
            pm.fit_mean = original
        self.assertTrue(all(minimum >= 20 for minimum in seen))
        self.assertTrue((fold["exp_min"] >= 20).all())
        self.assertTrue(fold["in_scope"].all())

    def test_the_all_players_model_still_sees_every_player(self) -> None:
        fold = pm.fold_predictions(self.frame, self.market, pm.candidate("glm core"), 2013, ALLOWED)
        self.assertTrue((fold["exp_min"] < 20).any())
        self.assertFalse(fold["in_scope"].all())

    def test_restrict_keeps_the_same_rows_the_20_minute_model_scores(self) -> None:
        everyone = pm.fold_predictions(
            self.frame, self.market, pm.candidate("minutes x rate"), 2013, ALLOWED
        )
        kept = pm.restrict(everyone, 20.0)
        dedicated = pm.fold_predictions(
            self.frame, self.market, pm.candidate("20+ minutes x rate"), 2013, ALLOWED
        )
        self.assertEqual(set(kept["player_id"]) <= set(everyone["player_id"]), True)
        self.assertEqual(len(kept), len(dedicated))
        self.assertTrue(kept["in_scope"].all())

    def test_versus_general_compares_the_same_rows(self) -> None:
        result = pm.versus_general(
            self.frame,
            self.market,
            ALLOWED,
            "20+ minutes x rate",
            "minutes x rate",
            (2013, 2014),
        )
        self.assertGreater(result.games, 0)
        with self.assertRaises(ValueError):
            pm.versus_general(
                self.frame, self.market, ALLOWED, "minutes x rate", "minutes x rate", (2013,)
            )

    def test_a_20_minute_model_is_not_the_same_run_as_the_general_one(self) -> None:
        general = pm.cache_path(self.market, pm.candidate("glm core"), (2013,), "f", ())
        floored = pm.cache_path(self.market, pm.candidate("20+ glm core"), (2013,), "f", ())
        self.assertNotEqual(general, floored)


class TestImprovements(unittest.TestCase):
    def setUp(self) -> None:
        self.frame = _frame()
        for column in ("opp_pos_pts", "opp_pos_reb", "opp_pos_ast", "opp_pos_pra"):
            self.frame[column] = 0.0
        self.market = pm.MARKETS["points"]
        self.allowed = [*ALLOWED, "opp_pos_pts", "opp_pos_reb", "opp_pos_ast", "opp_pos_pra"]

    def test_the_improvements_are_registered_before_scoring(self) -> None:
        names = {c.name for c in pm.candidates_for(self.market)}
        for improvement in pm.IMPROVEMENT_CANDIDATES:
            self.assertIn(improvement.name, names)
        self.assertNotIn(
            "20+ lightgbm poisson all mean-binned", {c.name for c in pm.ALL_CANDIDATES}
        )

    def test_the_position_set_adds_four_columns_to_prop_all(self) -> None:
        position = build_player_feature_set("prop_all_pos", self.allowed).columns
        everything = build_player_feature_set("prop_all", self.allowed).columns
        self.assertEqual(position[: len(everything)], everything)
        self.assertEqual(len(position) - len(everything), 4)
        with self.assertRaises(FeatureLeakageError):
            build_player_feature_set("prop_all_pos", ALLOWED)

    def test_recalibration_makes_the_calibration_mean_match(self) -> None:
        chosen = pm.PropCandidate(
            name="t", kind="minutes_x_rate", dispersion="global", recalibrate=True
        )
        train = self.frame[self.frame["season"] < 2014].copy()
        train["pts"] = train["pts"] * 2
        predictor, _ = pm.fit_distribution(chosen, self.market, train, self.allowed)
        split = int(len(train) * (1 - pm.CALIBRATION_FRACTION))
        calibration = train.iloc[split:]
        scoped = pm.in_scope(calibration).to_numpy()
        ratio = calibration["pts"][scoped].sum() / predictor(calibration)[scoped].sum()
        self.assertAlmostEqual(float(ratio), 1.0, places=9)
        assert isinstance(predictor, pm.ScaledPredictor)
        self.assertGreater(predictor.scale, 1.5)

    def test_a_mean_binned_dispersion_varies_with_the_predicted_mean(self) -> None:
        chosen = pm.PropCandidate(name="t", kind="minutes_x_rate", dispersion="binned_mean")
        big = _frame(n_per_season=6000, seasons=(2011, 2012, 2013))
        for column in ("opp_pos_pts", "opp_pos_reb", "opp_pos_ast", "opp_pos_pra"):
            big[column] = 0.0
        _, alpha = pm.fit_distribution(chosen, self.market, big, self.allowed)
        values = alpha(self.frame[self.frame["season"] == 2014])
        self.assertGreater(len(set(values.round(6))), 1)

    def test_compare_can_be_against_the_adopted_model(self) -> None:
        verdict = pm.compare(
            self.frame.assign(season=self.frame["season"]),
            self.market,
            self.allowed,
            "minutes x rate",
            against="season average",
        )
        self.assertEqual(verdict.name, "minutes x rate")
