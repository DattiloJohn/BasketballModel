"""Tests for src.modeling.searches: what each search is and when a saved one is reused."""

from __future__ import annotations

from types import SimpleNamespace

import pandas as pd
import pytest
from sports_core.run_models import list_tried

from src.modeling import model_search, prop_model, prop_search, searches
from src.modeling.model_runs import input_hash


def test_one_search_per_question() -> None:
    assert list(searches.SEARCHES) == ["win", *prop_model.MARKETS]
    assert repr(searches.SEARCHES["win"].models()) == repr(model_search.build_model_registry())
    for market in prop_model.MARKETS:
        job = searches.SEARCHES[market]
        assert repr(job.models()) == repr(prop_search.build_prop_registry())
        assert prop_model.MARKETS[market].name in job.question
        assert market in job.path(None).name


@pytest.mark.parametrize("same_rows", [True, False])
def test_a_saved_prop_search_must_have_learned_from_the_same_rows(
    monkeypatch: pytest.MonkeyPatch, same_rows: bool
) -> None:
    rows = SimpleNamespace(
        x_train=pd.DataFrame({"minutes": [30.0, 12.0]}), y_train=pd.Series([20, 4])
    )
    learned_from = input_hash(rows.x_train, rows.y_train) if same_rows else "older rows"
    found = SimpleNamespace(input_hash=learned_from)
    monkeypatch.setattr(
        searches, "build_player_feature_set", lambda *_: SimpleNamespace(columns=("minutes",))
    )
    monkeypatch.setattr(prop_search, "load_prop_search", lambda *_: found)
    monkeypatch.setattr(prop_search, "search_inputs", lambda *_: rows)
    saved = searches.SEARCHES["points"].saved(searches.PropData(pd.DataFrame(), ["minutes"]))
    assert (saved is found) == same_rows


def test_nothing_saved_yet() -> None:
    made_up = model_search.SearchInputs(
        pd.DataFrame({"a": [1.0]}), pd.Series([1]), pd.Series([2011])
    )
    assert searches.SEARCHES["win"].saved(made_up) is None


def test_the_win_search_trains_on_the_early_seasons_and_is_saved(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seasons = pd.Series([2011, 2018, 2019, 2025])
    games = model_search.SearchInputs(
        pd.DataFrame({"a": [1.0, 2.0, 3.0, 4.0]}), pd.Series([0, 1, 0, 1]), seasons
    )
    seen: dict[str, object] = {}

    def search(
        x_train: pd.DataFrame, x_test: pd.DataFrame, *labels: object, **options: object
    ) -> str:
        seen.update(train=x_train["a"].tolist(), test=x_test["a"].tolist(), **options)
        seen["labels"] = [list(part) for part in labels]  # type: ignore[call-overload]  # two series
        return "result"

    monkeypatch.setattr(model_search, "run_all_models", search)
    monkeypatch.setattr(model_search, "save_search", lambda *given: seen.update(saved=given))
    job = searches.SEARCHES["win"]
    models = job.models()
    result = job.search(games, models)
    assert (seen["train"], seen["test"]) == ([1.0, 2.0], [3.0, 4.0])
    assert seen["labels"] == [[0, 1], [0, 1]] and seen["registry"] is models
    job.save(games, result)
    assert seen["saved"] == ("result", games.features, games.labels)


def test_a_prop_search_uses_its_market_and_list_and_is_saved(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen: dict[str, object] = {}

    def search(*given: object, registry: object) -> str:
        seen.update(given=given, registry=registry)
        return "result"

    monkeypatch.setattr(prop_search, "search_market", search)
    monkeypatch.setattr(prop_search, "save_prop_search", lambda result: seen.update(saved=result))
    data = searches.PropData(pd.DataFrame(), ["minutes"])
    for market in prop_model.MARKETS:
        job = searches.SEARCHES[market]
        models = job.models()
        job.save(data, job.search(data, models))
        assert seen["given"] == (data.frame, prop_model.MARKETS[market], data.allowed)
        assert seen["registry"] is models and seen["saved"] == "result"


def test_the_models_settings_and_seed_are_the_agreed_ones() -> None:
    # Changed on purpose, or a library now names its settings differently? Copy the new values.
    tried = {name: list_tried(job.models())[:16] for name, job in searches.SEARCHES.items()}
    assert tried == {
        "win": "7d43b8b764ef81df",
        "points": "0f1cd4dad3ac0beb",
        "rebounds": "0f1cd4dad3ac0beb",
        "assists": "0f1cd4dad3ac0beb",
        "pra": "0f1cd4dad3ac0beb",
    }
    assert model_search.SEARCH_SETTINGS.seed == 2026
