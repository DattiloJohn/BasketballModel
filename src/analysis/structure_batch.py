"""The model-structure batch (200-ideas 75 and 93): the same inputs, fitted another way.

* **75, one component per family** (``all columns family-pc C=…``): the availability inputs enter
  as they are, and each of the 13 feature families of the all-columns model enters as its first
  principal component (:class:`~src.research.team_ratings.FamilyComponents`), fitted on each
  fold's training rows only. A standardised L2 logistic regression is fitted on the result, with
  ``C`` from :data:`FAMILY_PC_C` chosen on 2012-2018. PCA only: the idea also names PLS, which
  is not tried. Judged against the adopted model only (the family baseline has no families).
* **93, an elastic net chosen inside each fold** (``<base> inner elastic net``): for each test
  season, (C, L1 ratio) is chosen from
  :data:`~src.research.model_structure.ELASTIC_GRID` by predicting the last two training
  seasons from the seasons before each
  (:func:`~src.research.model_structure.inner_walk_forward_elastic_net`), then refitted on every
  training row. A fold with one training season (2012-13, trained on 2011-12 alone) has nothing
  to choose on and uses its base's ``C`` with no L1 (rule set 2026-12-04 after the first run
  stopped on that fold, before any idea-93 result). Inputs are filled with the training medians. Unlike
  the registered candidates, there is no fit/calibration split: the procedure is the candidate.
  Tried on the adopted model's inputs and the family baseline's, each judged against its own
  base.

Registered 2026-12-04 before any was scored. Read-only: every candidate is refit here and
nothing is saved to the warehouse.

CLI
---
    python -m src.analysis.structure_batch                 # both ideas
    python -m src.analysis.structure_batch --ideas 93      # one
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Mapping, Sequence
from typing import Final, NamedTuple

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler

from src.core.config import get_logger
from src.features.feature_sets import (
    ALL_COLUMNS_SET,
    FAMILY_COLUMNS,
    FeatureSetName,
    build_feature_set,
)
from src.modeling import win_model
from src.modeling.calibration_metrics import PairedBrierComparison, paired_brier_difference
from src.modeling.run_models import (
    EstimatorBuilder,
    Features,
    Labels,
    Probabilities,
    training_medians,
    walk_forward_predictions,
)
from src.research.model_structure import _elastic, inner_walk_forward_elastic_net
from src.research.team_ratings import FamilyComponents
from src.warehouse.warehouse import connect

logger = get_logger(__name__)

FAMILY_PC_C: Final[tuple[float, ...]] = (0.01, 0.1, 1.0)
"""Idea 75: ``C`` of the logistic regression on the availability inputs and the 13 components."""
INNER_BASES: Final[dict[str, FeatureSetName]] = {
    win_model.ADOPTED_MODEL: ALL_COLUMNS_SET,
    win_model.FAMILY_BASELINE: "availability",
}
"""Idea 93: the registered model whose inputs each inner elastic net uses, and is judged against."""
SEASON_SETS: Final[dict[str, tuple[int, ...]]] = {
    "selection": win_model.SELECTION_SEASONS,
    "confirmation": win_model.CONFIRMATION_SEASONS,
}


class FamilyPcLogistic:
    """Raw inputs outside the families, one component per family, then an L2 logistic."""

    def __init__(self, families: Mapping[str, Sequence[str]], inverse_regularization: float):
        """Store the families (only columns present at fit time are used) and ``C``."""
        self.families = families
        self.inverse_regularization = inverse_regularization
        self.raw: list[str] = []
        self.components = FamilyComponents({})
        self.model: Pipeline | None = None

    def _design(self, x: Features) -> pd.DataFrame:
        return pd.concat([x[self.raw], self.components.transform(x)], axis=1)

    def fit(self, x: Features, y: Labels) -> FamilyPcLogistic:
        """Fit the components and the regression on ``x``."""
        present = {
            name: [c for c in columns if c in x.columns] for name, columns in self.families.items()
        }
        present = {name: columns for name, columns in present.items() if columns}
        in_family = {c for columns in present.values() for c in columns}
        self.raw = [c for c in x.columns if c not in in_family]
        self.components = FamilyComponents(present).fit(x)
        self.model = make_pipeline(
            StandardScaler(), LogisticRegression(C=self.inverse_regularization, max_iter=1000)
        ).fit(self._design(x), np.asarray(y))
        return self

    def predict_proba(self, x: Features) -> Probabilities:
        """``(n, 2)`` probabilities of (away win, home win).

        Raises:
            RuntimeError: Before :meth:`fit`.
        """
        if self.model is None:
            raise RuntimeError("fit the model first")
        probabilities: Probabilities = self.model.predict_proba(self._design(x))
        return probabilities


def family_pc_builder(inverse_regularization: float) -> EstimatorBuilder:
    """Idea 75 as a walk-forward builder: fit on the fit and calibration slices together."""

    def build(x_fit: Features, y_fit: Labels, x_cal: Features, y_cal: Labels) -> FamilyPcLogistic:
        labels = np.concatenate([np.asarray(y_fit), np.asarray(y_cal)])
        model = FamilyPcLogistic(FAMILY_COLUMNS, inverse_regularization)
        return model.fit(pd.concat([x_fit, x_cal]), labels)

    return build


def _as_predictions(frame: pd.DataFrame, probability: pd.Series[float]) -> pd.DataFrame:
    """``win_model.predictions_for``'s shape for the games of ``probability``'s index."""
    keys = list(win_model.KEY_COLUMNS)
    return (
        frame.loc[probability.index, keys]
        .assign(label=frame.loc[probability.index, win_model.LABEL], probability=probability)
        .reset_index(drop=True)
    )


def family_pc_predictions(
    frame: pd.DataFrame, allowed: Sequence[str], c: float, seasons: Sequence[int]
) -> pd.DataFrame:
    """Idea 75's out-of-sample probabilities for every game of ``seasons``."""
    columns = list(build_feature_set(ALL_COLUMNS_SET, allowed).columns)
    predictions = walk_forward_predictions(
        frame[columns], frame[win_model.LABEL], frame["season"], family_pc_builder(c), seasons
    )
    return _as_predictions(frame, predictions["probability"])


def inner_elastic_predictions(
    frame: pd.DataFrame, columns: Sequence[str], seasons: Sequence[int], fallback_c: float
) -> tuple[pd.DataFrame, dict[int, tuple[float, float]]]:
    """Idea 93's probabilities for every game of ``seasons``, and the pair chosen per season.

    A season with a single training season before it uses ``(fallback_c, 0)``.
    """
    probabilities: list[pd.Series[float]] = []
    chosen: dict[int, tuple[float, float]] = {}
    for season in seasons:
        train, test = frame["season"] < season, frame["season"] == season
        medians = training_medians(frame.loc[train, list(columns)])
        x_train = frame.loc[train, list(columns)].fillna(medians)
        y_train = frame.loc[train, win_model.LABEL].reset_index(drop=True)
        train_seasons = frame.loc[train, "season"].reset_index(drop=True)
        if train_seasons.nunique() < 2:
            chosen[season] = (fallback_c, 0.0)
            model = _elastic(*chosen[season]).fit(x_train, y_train)
        else:
            model, chosen[season] = inner_walk_forward_elastic_net(
                x_train.reset_index(drop=True), y_train, train_seasons
            )
        x_test = frame.loc[test, list(columns)].fillna(medians)
        probabilities.append(pd.Series(model.predict_proba(x_test)[:, 1], index=x_test.index))
        logger.info("season %s: C=%g, L1 ratio=%g", season, *chosen[season])
    return _as_predictions(frame, pd.concat(probabilities)), chosen


def compare_predictions(base: pd.DataFrame, new: pd.DataFrame) -> PairedBrierComparison:
    """``new`` minus ``base``, game by game (the same games in the same order).

    Raises:
        ValueError: If the two sets of games differ.
    """
    if not base["game_id"].equals(new["game_id"]):
        raise ValueError("the two runs cover different games")
    return paired_brier_difference(
        base["label"], base["probability"], new["probability"], base["game_date"], base["season"]
    )


class BatchResult(NamedTuple):
    """One idea's best candidate against its base on both season sets."""

    candidate: str
    base: str
    comparisons: dict[str, PairedBrierComparison]

    def describe(self) -> str:
        """One line per season set and the verdict (as ``model_experiments.describe``)."""
        lines = [f"{self.candidate} vs {self.base}"]
        for label, comparison in self.comparisons.items():
            lines.append(
                f"  {label:12} {comparison.mean_difference:+.5f} "
                f"(95% CI {comparison.ci_low:+.5f} to {comparison.ci_high:+.5f}), "
                f"{comparison.seasons_improved}/{len(comparison.season_differences)} seasons "
                f"better; rule {'met' if comparison.meets_adoption_rule() else 'not met'}"
            )
            lines.append("    by season " + ", ".join(
                f"{season} {d:+.5f}" for season, d in comparison.season_differences.items()
            ))  # fmt: skip
        adoptable = all(c.meets_adoption_rule() for c in self.comparisons.values())
        lines.append(f"  adoptable: {'YES' if adoptable else 'no'}")
        return "\n".join(lines)


def _base_runs(frame: pd.DataFrame, allowed: Sequence[str], base: str) -> dict[str, pd.DataFrame]:
    chosen = win_model.candidate(base)
    return {
        label: win_model.predictions_for(chosen, frame, allowed, seasons, use_cache=True)
        for label, seasons in SEASON_SETS.items()
    }


def _brier(predictions: pd.DataFrame) -> float:
    return float(np.mean((predictions["probability"] - predictions["label"]) ** 2))


def run_family_pc(frame: pd.DataFrame, allowed: Sequence[str]) -> BatchResult:
    """Idea 75: choose ``C`` on 2012-2018, then compare with the adopted model."""
    selection = {
        c: family_pc_predictions(frame, allowed, c, win_model.SELECTION_SEASONS)
        for c in FAMILY_PC_C
    }
    for c, predictions in selection.items():
        logger.info("family-pc C=%g: selection Brier %.5f", c, _brier(predictions))
    best = min(FAMILY_PC_C, key=lambda c: _brier(selection[c]))
    runs = {
        "selection": selection[best],
        "confirmation": family_pc_predictions(frame, allowed, best, win_model.CONFIRMATION_SEASONS),
    }
    base = _base_runs(frame, allowed, win_model.ADOPTED_MODEL)
    comparisons = {label: compare_predictions(base[label], runs[label]) for label in SEASON_SETS}
    return BatchResult(f"all columns family-pc C={best:g}", win_model.ADOPTED_MODEL, comparisons)


def run_inner_elastic(frame: pd.DataFrame, allowed: Sequence[str], base: str) -> BatchResult:
    """Idea 93 on ``base``'s inputs, compared with ``base``; logs the pair chosen per season."""
    columns = build_feature_set(INNER_BASES[base], allowed).columns
    runs: dict[str, pd.DataFrame] = {}
    for label, seasons in SEASON_SETS.items():
        fallback = win_model.candidate(base).inverse_regularization
        runs[label], chosen = inner_elastic_predictions(frame, columns, seasons, fallback)
        logger.info("%s inner elastic net, %s: %s", base, label, ", ".join(
            f"{season} C={c:g}/L1={r:g}" for season, (c, r) in chosen.items()
        ))  # fmt: skip
    base_runs = _base_runs(frame, allowed, base)
    comparisons = {label: compare_predictions(base_runs[label], runs[label]) for label in runs}
    return BatchResult(f"{base} inner elastic net", base, comparisons)


def main(argv: list[str] | None = None) -> int:
    """Score the batch and print each idea's verdict."""
    parser = argparse.ArgumentParser(description="Score 200-ideas 75 and 93")
    parser.add_argument("--ideas", nargs="+", choices=("75", "93"), default=["75", "93"])
    args = parser.parse_args(argv)
    with connect(read_only=True) as connection:
        frame = win_model.load_training_frame(connection)
        allowed = win_model.allowed_columns_of(connection)
    if "75" in args.ideas:
        print(run_family_pc(frame, allowed).describe(), flush=True)
    if "93" in args.ideas:
        for base in INNER_BASES:
            print(run_inner_elastic(frame, allowed, base).describe(), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
