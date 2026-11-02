"""The home-win model: pre-registered candidates, chosen on early seasons, confirmed on later ones.

The protocol is the Baseball Model's:

1. Every candidate is listed in :data:`CANDIDATES` before any is scored.
2. ``--choose`` scores each one walk-forward on the selection seasons
   (:data:`SELECTION_SEASONS`, 2012-13 to 2018-19): every test season is predicted by a model fit
   on every earlier season (from 2011-12; 2010-11 is Elo's burn-in). The lowest Brier is chosen.
3. ``--confirm`` scores the chosen model on the confirmation seasons
   (:data:`CONFIRMATION_SEASONS`, 2019-20 to 2025-26), which informed no choice, against Elo
   alone, game by game (:func:`paired_brier_difference`, bootstrap by date). The adoption rule:
   the interval of the difference excludes zero, or nearly every season improves by at least
   0.0003.
4. ``--record`` saves the adopted model's full walk-forward run to ``meta.model_runs``.

Every game of a test season is scored: regular season, play-in and playoffs. Every input is
checked against the pre-tip-off allowlist (``meta.feature_columns``) before anything is fit.

CLI
---
    python -m src.modeling.win_model --choose     # score every candidate on 2012-2018
    python -m src.modeling.win_model --confirm    # adopted model vs Elo on 2019-2025
    python -m src.modeling.win_model --record     # save the adopted model's walk-forward run
    python -m src.modeling.win_model --compare NAME   # a candidate vs the adopted model, both sets
    python -m src.modeling.win_model --compare NAME --against OTHER   # ... vs another candidate
    python -m src.modeling.win_model --choose --only "all columns"   # just the matching candidates
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from typing import Final, Literal

import duckdb
import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict

from src.features.feature_sets import (
    ALL_COLUMNS_LINEUP10_SET,
    ALL_COLUMNS_SET,
    FAMILY_COLUMNS,
    RESEARCH_FAMILIES,
    FeatureSet,
    FeatureSetName,
    build_feature_set,
    load_allowed_feature_columns,
)
from src.modeling.calibration_metrics import PairedBrierComparison, paired_brier_difference
from src.modeling.model_runs import record_run
from src.modeling.run_models import (
    EstimatorBuilder,
    lightgbm_builder,
    logistic_builder,
    score,
    walk_forward_predictions,
)
from src.warehouse.warehouse import connect

FAMILY_INVERSE_REGULARIZATION: Final[tuple[float, ...]] = (0.01, 0.1, 1.0)
FIRST_TRAINING_SEASON: Final[int] = 2011
"""2010-11 is Elo's burn-in (every team starts at the mean), so it is never trained on."""
SELECTION_SEASONS: Final[tuple[int, ...]] = tuple(range(2012, 2019))
"""Test seasons that choose the model: 2012-13 to 2018-19."""
CONFIRMATION_SEASONS: Final[tuple[int, ...]] = tuple(range(2019, 2026))
"""Test seasons that confirm it and informed no choice: 2019-20 to 2025-26."""
CURRENT_SEASON: Final[int] = 2026
"""The season in progress: reported, never part of a choice."""
LABEL: Final[str] = "home_win"

ModelKind = Literal["elo", "logistic", "lightgbm"]


class Candidate(BaseModel):
    """One pre-registered model: its inputs and how it is fit."""

    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")

    name: str
    kind: ModelKind
    feature_set: FeatureSetName | None = None
    """``None`` only for Elo alone, which is not fit."""
    inverse_regularization: float = 1.0
    """``C`` of the logistic regression (logistic candidates only)."""

    def builder(self) -> EstimatorBuilder:
        """The estimator builder walk-forward fits.

        Raises:
            ValueError: For Elo alone, which has no builder.
        """
        if self.kind == "logistic":
            return logistic_builder(self.inverse_regularization)
        if self.kind == "lightgbm":
            return lightgbm_builder()
        raise ValueError("Elo alone is read from the table, not fit")


CANDIDATES: Final[tuple[Candidate, ...]] = (
    Candidate(name="elo", kind="elo"),
    Candidate(name="elo recalibrated", kind="logistic", feature_set="elo_only"),
    *(
        Candidate(
            name=f"{feature_set} C={c}",
            kind="logistic",
            feature_set=feature_set,
            inverse_regularization=c,
        )
        for feature_set in ("compact", "four_factors")
        for c in (0.01, 0.1, 1.0)
    ),
    Candidate(name="lightgbm full", kind="lightgbm", feature_set="full"),
    # player availability (gold.team_availability), registered 2026-10-26 before it was scored
    *(
        Candidate(
            name=f"availability C={c}",
            kind="logistic",
            feature_set="availability",
            inverse_regularization=c,
        )
        for c in (0.01, 0.1, 1.0)
    ),
    Candidate(
        name="missing_only C=0.1",
        kind="logistic",
        feature_set="missing_only",
        inverse_regularization=0.1,
    ),
    # the feature families on top of the adopted availability model, each registered before it
    # was scored: the research report's 12 on 2026-10-26, then lineup14 (2026-10-26)
    # (src.modeling.model_experiments runs them)
    *(
        Candidate(
            name=f"availability+{family} C={c}",
            kind="logistic",
            feature_set=f"availability+{family}",
            inverse_regularization=c,
        )
        for family in FAMILY_COLUMNS
        for c in FAMILY_INVERSE_REGULARIZATION
    ),
    # lineup14 in place of the availability inputs (both describe tonight's lineup), registered
    # 2026-10-26 before it was scored
    *(
        Candidate(
            name=f"compact+lineup14 C={c}",
            kind="logistic",
            feature_set="compact+lineup14",
            inverse_regularization=c,
        )
        for c in FAMILY_INVERSE_REGULARIZATION
    ),
    # every column in the research plan (the adopted inputs and all 13 families), registered
    # 2026-10-26 before it was scored
    *(
        Candidate(
            name=f"all columns C={c}",
            kind="logistic",
            feature_set=ALL_COLUMNS_SET,
            inverse_regularization=c,
        )
        for c in FAMILY_INVERSE_REGULARIZATION
    ),
    # the same with the lineup family over 10 games instead of 14, registered 2026-11-01 before it
    # was scored
    *(
        Candidate(
            name=f"all columns lineup10 C={c}",
            kind="logistic",
            feature_set=ALL_COLUMNS_LINEUP10_SET,
            inverse_regularization=c,
        )
        for c in FAMILY_INVERSE_REGULARIZATION
    ),
    Candidate(
        name="lightgbm availability+all families",
        kind="lightgbm",
        feature_set="availability+" + "+".join(RESEARCH_FAMILIES),
    ),
)
"""The first nine were registered 2026-10-26 before any was scored; the four availability
candidates later that day, before they were scored; then the 36 research-family candidates and
the LightGBM on their columns, before any of them was scored; then, each before it was scored,
the lineup14 candidates, the compact+lineup14 candidates and the all-columns candidates. Every
candidate is registered before it is scored."""

ADOPTED_MODEL: Final[str] = "availability C=0.1"
"""The adopted model (README §7). ``--confirm``, the backtest and the predictions use it.

2026-10-26, player availability: ``--choose`` picked ``availability C=0.1`` on 2012-2018 (Brier
0.20534 against 0.20864 for the previously adopted ``compact C=0.1`` and 0.20942 for Elo alone).
``--compare`` against ``compact C=0.1``: −0.00330 on 2012-2018 (95% interval −0.00445 to
−0.00209, 7/7 seasons) and −0.00511 on 2019-2025 (−0.00685 to −0.00341, 7/7); the adoption rule
holds on both. Before it, ``compact C=0.1`` (chosen earlier that day: 0.20864, 7/7 seasons
against Elo)."""


def candidate(name: str) -> Candidate:
    """The registered candidate called ``name``.

    Raises:
        KeyError: If no candidate has that name.
    """
    for registered in CANDIDATES:
        if registered.name == name:
            return registered
    raise KeyError(f"no candidate named {name!r}")


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
def load_training_frame(connection: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    """Every played game from :data:`FIRST_TRAINING_SEASON` on, in game order, with its label.

    Raises:
        ValueError: If a game appears twice.
    """
    frame = connection.execute(
        f"SELECT * FROM platinum.training_set WHERE season >= {FIRST_TRAINING_SEASON} "
        "ORDER BY game_date, game_id"
    ).df()
    if frame["game_id"].duplicated().any():
        raise ValueError("training frame has duplicate games")
    return frame.reset_index(drop=True)


def feature_set_for(chosen: Candidate, allowed_columns: Sequence[str]) -> FeatureSet | None:
    """The candidate's checked feature set (``None`` for Elo alone)."""
    if chosen.feature_set is None:
        return None
    return build_feature_set(chosen.feature_set, allowed_columns)


# ---------------------------------------------------------------------------
# Walk-forward
# ---------------------------------------------------------------------------
def predictions_for(
    chosen: Candidate,
    frame: pd.DataFrame,
    allowed_columns: Sequence[str],
    test_seasons: Sequence[int],
) -> pd.DataFrame:
    """Out-of-sample probabilities of ``chosen`` for every game of ``test_seasons``.

    Returns:
        One row per game: ``game_id``, ``game_date``, ``season``, ``label``, ``probability``
        and Elo's ``elo_prob_home`` for comparison.
    """
    games = frame[frame["season"].isin(test_seasons)]
    keep = ["game_id", "game_date", "season", "elo_prob_home"]
    feature_set = feature_set_for(chosen, allowed_columns)
    if feature_set is None:
        result = games[keep].assign(label=games[LABEL], probability=games["elo_prob_home"])
        return result.reset_index(drop=True)
    predictions = walk_forward_predictions(
        frame[list(feature_set.columns)],
        frame[LABEL],
        frame["season"],
        chosen.builder(),
        test_seasons,
    )
    return (
        frame.loc[predictions.index, keep]
        .join(predictions[["label", "probability"]])
        .reset_index(drop=True)
    )


class CandidateScore(BaseModel):
    """A candidate's pooled out-of-sample scores on a set of seasons, and its gain over Elo."""

    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")

    name: str
    games: int
    brier: float
    log_loss: float
    accuracy: float
    brier_vs_elo: float
    """Candidate − Elo Brier on the same games (negative = better than Elo)."""
    seasons_better_than_elo: int


def candidate_score(name: str, predictions: pd.DataFrame) -> CandidateScore:
    """Pooled scores of one candidate's predictions, with the per-season comparison to Elo."""
    probabilities = predictions["probability"].to_numpy(dtype=float)
    pooled = score(predictions["label"], probabilities)
    elo = (predictions["elo_prob_home"] - predictions["label"]) ** 2
    model = (predictions["probability"] - predictions["label"]) ** 2
    by_season = (model - elo).groupby(predictions["season"]).mean()
    return CandidateScore(
        name=name,
        games=pooled.games,
        brier=pooled.brier,
        log_loss=pooled.log_loss,
        accuracy=pooled.accuracy,
        brier_vs_elo=float((model - elo).mean()),
        seasons_better_than_elo=int((by_season < 0).sum()),
    )


def choose(
    frame: pd.DataFrame,
    allowed_columns: Sequence[str],
    candidates: Sequence[Candidate] = CANDIDATES,
) -> list[CandidateScore]:
    """Every candidate scored on :data:`SELECTION_SEASONS`, best Brier first."""
    scores = [
        candidate_score(
            registered.name,
            predictions_for(registered, frame, allowed_columns, SELECTION_SEASONS),
        )
        for registered in candidates
    ]
    return sorted(scores, key=lambda result: result.brier)


def confirm(
    frame: pd.DataFrame, allowed_columns: Sequence[str], name: str = ADOPTED_MODEL
) -> tuple[pd.DataFrame, PairedBrierComparison]:
    """The adopted model against Elo alone on :data:`CONFIRMATION_SEASONS`.

    Returns:
        The per-season table (games, model and Elo Brier, accuracy of each) and the paired
        comparison over every confirmation game.
    """
    predictions = predictions_for(candidate(name), frame, allowed_columns, CONFIRMATION_SEASONS)
    return season_report(predictions), paired_brier_difference(
        predictions["label"],
        predictions["elo_prob_home"],
        predictions["probability"],
        predictions["game_date"],
        predictions["season"],
    )


def season_report(predictions: pd.DataFrame) -> pd.DataFrame:
    """Per-season Brier and accuracy of the model and of Elo alone, plus an ``all`` row."""
    label = predictions["label"]
    parts = pd.DataFrame(
        {
            "season": predictions["season"],
            "model_brier": (predictions["probability"] - label) ** 2,
            "elo_brier": (predictions["elo_prob_home"] - label) ** 2,
            "model_accuracy": ((predictions["probability"] > 0.5) == label).astype(float),
            "elo_accuracy": ((predictions["elo_prob_home"] > 0.5) == label).astype(float),
        }
    )
    report = parts.groupby("season").mean()
    report.loc["all"] = parts.drop(columns="season").mean()
    report.insert(0, "games", parts.groupby("season").size().reindex(report.index))
    report.loc["all", "games"] = len(parts)
    return report.round(5)


class AdoptionVerdict(BaseModel):
    """A candidate against the adopted model on both season sets (BaseballModel's experiments)."""

    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")

    candidate: str
    baseline: str
    selection: PairedBrierComparison
    confirmation: PairedBrierComparison

    def adopt(self) -> bool:
        """The adoption rule holds on the selection seasons and on the confirmation seasons."""
        return self.selection.meets_adoption_rule() and self.confirmation.meets_adoption_rule()


def compare(
    frame: pd.DataFrame,
    allowed_columns: Sequence[str],
    name: str,
    baseline: str = ADOPTED_MODEL,
) -> AdoptionVerdict:
    """Candidate ``name`` against ``baseline``, game by game, on both season sets."""
    results: dict[str, PairedBrierComparison] = {}
    for label, seasons in (
        ("selection", SELECTION_SEASONS),
        ("confirmation", CONFIRMATION_SEASONS),
    ):
        base = predictions_for(candidate(baseline), frame, allowed_columns, seasons)
        new = predictions_for(candidate(name), frame, allowed_columns, seasons)
        results[label] = paired_brier_difference(
            base["label"],
            base["probability"],
            new["probability"],
            base["game_date"],
            base["season"],
        )
    return AdoptionVerdict(candidate=name, baseline=baseline, **results)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def _allowed(connection: duckdb.DuckDBPyConnection) -> list[str]:
    allowed = load_allowed_feature_columns(connection)
    columns = [row[0] for row in connection.execute("DESCRIBE platinum.game_features").fetchall()]
    return [column for column in columns if column in allowed]


def run_choose(only: str | None = None) -> int:
    """``--choose``: print every candidate's selection-season scores.

    With ``only``, just the candidates whose name contains it.
    """
    with connect(read_only=True) as connection:
        frame, allowed = load_training_frame(connection), _allowed(connection)
    candidates = [c for c in CANDIDATES if only is None or only in c.name]
    scores = choose(frame, allowed, candidates)
    table = pd.DataFrame([result.model_dump() for result in scores]).round(5)
    print(f"Selection seasons {SELECTION_SEASONS[0]}-{SELECTION_SEASONS[-1]} (best first):\n")
    print(table.to_string(index=False))
    print(f"\nchosen: {scores[0].name}")
    return 0


def run_confirm() -> int:
    """``--confirm``: print the adopted model against Elo on the confirmation seasons."""
    with connect(read_only=True) as connection:
        frame, allowed = load_training_frame(connection), _allowed(connection)
    report, comparison = confirm(frame, allowed)
    print(f"{ADOPTED_MODEL} vs Elo alone, confirmation seasons:\n")
    print(report.to_string())
    print(
        f"\npaired Brier difference {comparison.mean_difference:+.5f} "
        f"(95% CI {comparison.ci_low:+.5f} to {comparison.ci_high:+.5f}), "
        f"{comparison.seasons_improved}/{len(comparison.season_differences)} seasons improved; "
        f"adoption rule {'met' if comparison.meets_adoption_rule() else 'NOT met'}"
    )
    current = predictions_for(candidate(ADOPTED_MODEL), frame, allowed, (CURRENT_SEASON,))
    if not current.empty:
        print(f"\n{CURRENT_SEASON} so far (not part of any choice):")
        print(season_report(current).to_string())
    return 0


def run_compare(name: str, against: str = ADOPTED_MODEL) -> int:
    """``--compare NAME``: the candidate against ``against`` (the adopted model) on both season sets."""
    with connect(read_only=True) as connection:
        frame, allowed = load_training_frame(connection), _allowed(connection)
    verdict = compare(frame, allowed, name, against)
    for label, result in (("selection", verdict.selection), ("confirmation", verdict.confirmation)):
        print(
            f"{label:12} {name} − {verdict.baseline}: {result.mean_difference:+.5f} "
            f"(95% CI {result.ci_low:+.5f} to {result.ci_high:+.5f}), "
            f"{result.seasons_improved}/{len(result.season_differences)} seasons better; "
            f"rule {'met' if result.meets_adoption_rule() else 'not met'}"
        )
    print(f"\nadopt {name}: {'yes' if verdict.adopt() else 'no'}")
    return 0


def run_record() -> int:
    """``--record``: save the adopted model's walk-forward run over every test season."""
    test_seasons = (*SELECTION_SEASONS, *CONFIRMATION_SEASONS, CURRENT_SEASON)
    with connect() as connection:
        frame, allowed = load_training_frame(connection), _allowed(connection)
        chosen = candidate(ADOPTED_MODEL)
        predictions = predictions_for(chosen, frame, allowed, test_seasons)
        feature_set = feature_set_for(chosen, allowed)
        columns = list(feature_set.columns) if feature_set else ["elo_prob_home"]
        run = record_run(
            connection,
            name=f"{ADOPTED_MODEL} walk-forward",
            features=frame[columns],
            labels=frame[LABEL],
            games=predictions,
            config={
                "candidate": chosen.model_dump(),
                "columns": columns,
                "test_seasons": test_seasons,
            },
        )
    print(f"recorded run {run.run_id}: {run.games:,} games, Brier {run.brier:.5f}")
    return 0


def main(argv: list[str] | None = None) -> int:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(description="Choose, confirm and record the home-win model")
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--choose", action="store_true", help="score candidates on 2012-2018")
    action.add_argument("--confirm", action="store_true", help="adopted model vs Elo, 2019-2025")
    action.add_argument("--record", action="store_true", help="save the adopted model's run")
    action.add_argument("--compare", metavar="NAME", help="a candidate vs the adopted model")
    parser.add_argument("--against", default=ADOPTED_MODEL, help="--compare against this candidate")
    parser.add_argument("--only", help="--choose: only candidates whose name contains this")
    arguments = parser.parse_args(argv)
    if arguments.choose:
        return run_choose(arguments.only)
    if arguments.confirm:
        return run_confirm()
    if arguments.compare:
        return run_compare(arguments.compare, arguments.against)
    return run_record()


if __name__ == "__main__":
    np.seterr(all="ignore")
    sys.exit(main())
