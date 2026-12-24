"""The model searches this project can run from the shared command.

In plain words: this file says which games each search learns from and where its result is kept.
The models, their settings and the search are shared code (``sports_core``). Run them with::

    python -m sports_core.run_models NBA
    python -m sports_core.run_models NBA:points --check

They are the searches of :mod:`src.modeling.model_search` (who wins) and
:mod:`src.modeling.prop_search` (points, rebounds, assists and PRA), with the same games, inputs
and files.
"""

from __future__ import annotations

from collections.abc import Mapping
from functools import cache
from pathlib import Path
from typing import Any, Final, NamedTuple

import pandas as pd
from sports_core.model_lists import ModelSpec
from sports_core.model_search import CV_SPLITS
from sports_core.run_models import SearchJob

from src.features.player_feature_sets import build_player_feature_set
from src.modeling import model_search, prop_model, prop_search, reporting
from src.modeling.model_runs import input_hash
from src.warehouse.warehouse import connect


class WinSearch(SearchJob[model_search.SearchInputs, model_search.ModelSearchResult]):
    """Who wins? Learns from 2011-2018 and is tested on 2019-2025."""

    question = "Will the home team win?"

    def models(self) -> dict[str, ModelSpec]:
        """Ten kinds of win/lose model."""
        return model_search.build_model_registry()

    def load(self) -> model_search.SearchInputs:
        """The base model's inputs for every played game."""
        return model_search.load_search_inputs()

    def path(self, data: model_search.SearchInputs) -> Path:
        """Where the search of these games is kept."""
        return model_search.search_path(data.features, data.labels)

    def saved(self, data: model_search.SearchInputs) -> model_search.ModelSearchResult | None:
        """The search saved for these games, unless it is missing or no longer trusted."""
        try:
            return model_search.load_search(data.features, data.labels)
        except model_search.ModelLoadError:
            return None

    def search(
        self, data: model_search.SearchInputs, models: Mapping[str, ModelSpec]
    ) -> model_search.ModelSearchResult:
        """Try every model."""
        split = model_search.season_split(*data)
        return model_search.run_all_models(
            split.x_train, split.x_test, split.y_train, split.y_test, registry=models
        )

    def save(self, data: model_search.SearchInputs, result: model_search.ModelSearchResult) -> None:
        """Save the search, with every fitted model in it."""
        model_search.save_search(result, data.features, data.labels)

    def scores(
        self, data: model_search.SearchInputs, result: model_search.ModelSearchResult
    ) -> pd.DataFrame:
        """Every model by its error on the test seasons."""
        split = model_search.season_split(*data)
        deployed: dict[str, Any] = result.deployed_models
        return reporting.model_leaderboard(deployed, split.x_test, split.y_test)


class PropData(NamedTuple):
    """Every player's games, and the columns known before a game."""

    frame: pd.DataFrame
    allowed: list[str]


@cache
def _prop_data() -> PropData:
    """Read once and used by all four markets (read only: do not change the frame)."""
    with connect(read_only=True) as connection:
        return PropData(
            prop_model.load_prop_frame(connection), list(prop_model.load_allowed(connection))
        )


class PropSearch(SearchJob[PropData, prop_search.PropSearchResult]):
    """How many for each player? Learns from 2011-2018 and is tested on 2019-2025."""

    def __init__(self, market: str) -> None:
        """The search of one market (a key of ``prop_model.MARKETS``)."""
        self.market = prop_model.MARKETS[market]
        self.feature_set = prop_search.adopted_feature_set(self.market)

    @property
    def question(self) -> str:  # type: ignore[override]  # one class, a question per market
        """What the models answer."""
        return f"How many {self.market.name} for each player?"

    def models(self) -> dict[str, ModelSpec]:
        """Eight kinds of model for a player's count."""
        return prop_search.build_prop_registry()

    def load(self) -> PropData:
        """The player-game rows."""
        return _prop_data()

    def path(self, data: PropData) -> Path:
        """Where this market's search is kept."""
        return prop_search.search_path(self.market.name, self.feature_set)

    def saved(self, data: PropData) -> prop_search.PropSearchResult | None:
        """The market's saved search, if it learned from exactly these rows."""
        columns = list(build_player_feature_set(self.feature_set, data.allowed).columns)
        try:
            result = prop_search.load_prop_search(self.market.name, self.feature_set, columns)
        except model_search.ModelLoadError:
            return None
        inputs = prop_search.search_inputs(data.frame, self.market, columns)
        return result if result.input_hash == input_hash(inputs.x_train, inputs.y_train) else None

    def search(
        self, data: PropData, models: Mapping[str, ModelSpec]
    ) -> prop_search.PropSearchResult:
        """Try every model."""
        return prop_search.search_market(data.frame, self.market, data.allowed, registry=models)

    def save(self, data: PropData, result: prop_search.PropSearchResult) -> None:
        """Save the winner's recipe (its model is refit each season)."""
        prop_search.save_prop_search(result)

    def scores(self, data: PropData, result: prop_search.PropSearchResult) -> pd.DataFrame:
        """Every model by its error on the choosing games."""
        return prop_search.summary_table(result)


SEARCHES: Final[dict[str, SearchJob[Any, Any]]] = {
    "win": WinSearch(),
    **{market: PropSearch(market) for market in prop_model.MARKETS},
}
"""Every search ``sports_core.run_models`` can run here, by name."""
CHOICES: Final[dict[str, object]] = {
    "seed": model_search.SEARCH_SETTINGS.seed,
    "time-ordered folds": CV_SPLITS,
}
"""Settings all of them share. A test checks these and every model against ``agreed_models.json``."""
