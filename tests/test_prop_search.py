"""The strikeout model search on the prop markets: synthetic rows, a small registry, no warehouse."""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from lightgbm import LGBMRegressor
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sports_core.model_lists import ModelSpec
from sports_core.model_search import CV_SPLITS, ENSEMBLE_NAME, RECALIBRATION_METHODS
from xgboost import XGBRegressor

from src.modeling import prop_distributions as dist
from src.modeling import prop_model, prop_search
from src.modeling.model_search import ModelLoadError

COLUMNS = ["exp_min", "pts_g10", "noise"]


def _rows(count: int, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    minutes = rng.uniform(5, 38, count)
    rate = rng.uniform(0.2, 0.8, count)
    frame = pd.DataFrame(
        {
            "exp_min": minutes,
            "pts_g10": minutes * rate + rng.normal(0, 1, count),
            "noise": rng.normal(0, 1, count),
            "n_prior": rng.integers(0, 40, count),
        }
    )
    frame["pts"] = rng.poisson(np.maximum(minutes * rate, 0.1))
    return frame


def _small_registry() -> dict[str, ModelSpec]:
    return {
        "Ridge": ModelSpec(
            estimator=Pipeline([("scaler", StandardScaler()), ("ridge", Ridge())]),
            parameter_space={"ridge__alpha": [1.0, 100.0]},
            search_iterations=None,
        ),
        "XGBoost": ModelSpec(
            estimator=XGBRegressor(objective="count:poisson", n_jobs=1, verbosity=0),
            parameter_space={"n_estimators": [20, 40], "max_depth": [2, 3]},
            search_iterations=2,
        ),
        "LightGBM": ModelSpec(
            estimator=LGBMRegressor(objective="poisson", verbose=-1, n_jobs=1),
            parameter_space={"n_estimators": [20, 40], "num_leaves": [3, 7]},
            search_iterations=2,
        ),
    }


def _result(tmp_path: Path | None = None) -> prop_search.PropSearchResult:
    train, test = _rows(3000, 1), _rows(1000, 2)
    holdout = prop_search.Holdout(
        x=test[COLUMNS], y=test["pts"], scope=(test["exp_min"] >= 15).to_numpy()
    )
    best, families, scores, mean = prop_search.run_prop_search(
        (train[COLUMNS], train["pts"]), holdout, 100, _small_registry(), show_progress=False
    )
    return prop_search.PropSearchResult(
        market="points",
        feature_set="prop_all",
        columns=COLUMNS,
        best_model_name=best,
        families=families,
        models=scores,
        training_mean=mean,
        training_rows=len(train),
        test_rows=len(test),
        test_scope_rows=int(holdout.scope.sum()),
        input_hash="x",
        environment={},
        saved_at="2026-11-02T00:00:00+00:00",
        training_seconds=0.0,
    )


@pytest.fixture(scope="module")
def result() -> prop_search.PropSearchResult:
    return _result()


class TestRegistry:
    def test_strikeout_families_and_budgets(self) -> None:
        registry = prop_search.build_prop_registry()
        budgets = {name: spec.search_iterations for name, spec in registry.items()}
        assert budgets == {
            "Ridge": None,
            "Poisson GLM": None,
            "XGBoost": 40,
            "LightGBM": 40,
            "CatBoost": 25,
            "Random Forest": 20,
            "HistGradientBoosting": 30,
            "MLP": 20,
        }

    def test_regressors_with_count_objectives(self) -> None:
        registry = prop_search.build_prop_registry()
        lightgbm, xgboost, histogram = (
            registry[name].estimator for name in ("LightGBM", "XGBoost", "HistGradientBoosting")
        )
        assert isinstance(lightgbm, LGBMRegressor) and lightgbm.objective == "poisson"
        assert isinstance(xgboost, XGBRegressor) and xgboost.objective == "count:poisson"
        assert isinstance(histogram, HistGradientBoostingRegressor)
        assert histogram.loss == "poisson"


class TestSearch:
    def test_winner_has_the_lowest_selection_error(
        self, result: prop_search.PropSearchResult
    ) -> None:
        searched = {
            name: score
            for name, score in result.models.items()
            if name != prop_search.REFERENCE_NAME
        }
        best = min(searched, key=lambda name: searched[name].selection_mse)
        assert result.best_model_name == best

    def test_blend_reference_and_families_are_scored(
        self, result: prop_search.PropSearchResult
    ) -> None:
        assert ENSEMBLE_NAME in result.models
        assert prop_search.REFERENCE_NAME in result.models
        assert set(result.families) == {"Ridge", "XGBoost", "LightGBM"}
        for family in result.families.values():
            assert family.recalibration in RECALIBRATION_METHODS
        assert result.families["Ridge"].fits == 2 * CV_SPLITS

    def test_holdout_scores_are_finite(self, result: prop_search.PropSearchResult) -> None:
        for score in result.models.values():
            assert np.isfinite(score.test_scope_crps) and score.test_scope_crps > 0
            assert 0.0 <= score.shrinkage_weight <= 1.0
            assert score.alpha > 0


class TestSaved:
    def test_round_trip(self, result: prop_search.PropSearchResult, tmp_path: Path) -> None:
        prop_search.save_prop_search(result, tmp_path)
        loaded = prop_search.load_prop_search("points", "prop_all", COLUMNS, tmp_path)
        assert loaded == result
        assert loaded.fingerprint() == result.fingerprint()

    def test_other_inputs_or_no_search_refuse(
        self, result: prop_search.PropSearchResult, tmp_path: Path
    ) -> None:
        prop_search.save_prop_search(result, tmp_path)
        with pytest.raises(ModelLoadError, match="other inputs"):
            prop_search.load_prop_search("points", "prop_all", ["exp_min"], tmp_path)
        with pytest.raises(ModelLoadError, match="no saved prop search"):
            prop_search.load_prop_search("rebounds", "prop_all", COLUMNS, tmp_path)

    def test_a_damaged_file_refuses(
        self, result: prop_search.PropSearchResult, tmp_path: Path
    ) -> None:
        path = prop_search.save_prop_search(result, tmp_path)
        whole = path.read_bytes()
        for damaged in (b"", b"garbage", b"\xff\xfe", whole[: len(whole) // 2], whole[:-5]):
            path.write_bytes(damaged)
            with pytest.raises(ModelLoadError, match="damaged"):
                prop_search.load_prop_search("points", "prop_all", COLUMNS, tmp_path)

    def test_fingerprint_follows_the_winners_settings(
        self, result: prop_search.PropSearchResult
    ) -> None:
        family = prop_search.winner_families(result)[0]
        changed = result.families[family].model_copy(update={"best_params": {"changed": 1}})
        other = result.model_copy(update={"families": {**result.families, family: changed}})
        assert other.fingerprint() != result.fingerprint()

    def test_tuples_restored(self) -> None:
        restored = prop_search._restored({"mlp__hidden_layer_sizes": [16, 8], "alpha": 1.0})
        assert restored == {"mlp__hidden_layer_sizes": (16, 8), "alpha": 1.0}


class TestRefit:
    @pytest.mark.parametrize("winner", ["Ridge", ENSEMBLE_NAME])
    def test_refit_predicts_every_row(
        self, result: prop_search.PropSearchResult, winner: str
    ) -> None:
        chosen = result.model_copy(update={"best_model_name": winner})
        fit = _rows(2000, 3)
        fit.loc[::7, "pts_g10"] = np.nan
        predictor = prop_search.SearchedPredictor("pts", COLUMNS, fit, chosen)
        rows = _rows(300, 4)
        rows.loc[::5, "noise"] = np.nan
        means = predictor(rows)
        assert means.shape == (300,)
        assert np.all(means > 0) and np.isfinite(means).all()
        assert predictor.importance().index.tolist() == COLUMNS

    def test_blend_members_are_the_boosters(self, result: prop_search.PropSearchResult) -> None:
        chosen = result.model_copy(update={"best_model_name": ENSEMBLE_NAME})
        assert prop_search.winner_families(chosen) == ("XGBoost", "LightGBM")


class TestCandidates:
    def test_each_market_has_its_search_candidate(self) -> None:
        for market in prop_model.MARKETS.values():
            searched = prop_model.search_candidate(market)
            adopted = prop_model.candidate(prop_model.ADOPTED_BEFORE_ENGINEERED[market.name])
            assert searched.kind == "searched"
            assert searched.feature_set_name(market) == adopted.feature_set_name(market)
            assert searched.dispersion == adopted.dispersion

    def test_search_candidates_are_not_in_the_choice_pool(self) -> None:
        for market in prop_model.MARKETS.values():
            kinds = {c.kind for c in prop_model.candidates_for(market)}
            assert "searched" not in kinds

    def test_cache_key_unchanged_without_extra(self) -> None:
        market = prop_model.MARKETS["points"]
        chosen = prop_model.candidate(prop_model.BASELINE)
        path = prop_model.cache_path(market, chosen, (2019, 2025), "f", ())
        text = f"{prop_model.MODEL_VERSION}|{chosen.model_dump_json()}|[2019, 2025]|f|[]|pts"
        assert hashlib.sha1(text.encode()).hexdigest()[:12] in path.name
        searched = prop_model.cache_path(market, chosen, (2019, 2025), "f", (), "abc")
        assert searched != path


def test_no_model_can_predict_below_the_lowest_mean() -> None:
    assert {kind.minimum for kind in prop_search.MEAN_TYPES} == {dist.MIN_MEAN}
