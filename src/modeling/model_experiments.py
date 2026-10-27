"""Feature-family experiments: each research-report family tested on top of the adopted model.

The protocol is BaseballModel's feature-family suites. A family's candidates are registered in
:data:`src.modeling.win_model.CANDIDATES` before any is scored: the adopted model's inputs plus the
family's columns (:data:`src.features.feature_sets.FAMILY_COLUMNS`) at C = 0.01 / 0.1 / 1. A suite

1. scores the family's candidates walk-forward on the selection seasons (2012-2018) and keeps the
   best Brier;
2. compares it with the adopted model game by game on the selection and the confirmation seasons
   (:func:`src.modeling.win_model.compare`);
3. records the verdict in ``meta.model_experiments``. A family is adoptable only when the adoption
   rule holds on both season sets.

Stacking (adopting several families) is done by hand, one family at a time: after adopting one,
register the next candidates on top of the new adopted set and run the suites again, so every
step is re-checked against what is adopted at the time.

CLI
---
    python -m src.modeling.model_experiments --suite schedule
    python -m src.modeling.model_experiments --suite schedule travel strength --record
    python -m src.modeling.model_experiments --all-columns --record
    python -m src.modeling.model_experiments --history
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from datetime import datetime
from typing import Final

import duckdb
import pandas as pd
from pydantic import BaseModel, ConfigDict

from src.core.sql_helpers import table_exists
from src.features.feature_sets import ALL_COLUMNS_SET, FAMILY_COLUMNS
from src.modeling import win_model
from src.modeling.calibration_metrics import PairedBrierComparison
from src.modeling.model_runs import code_state
from src.warehouse.warehouse import connect

TABLE: Final[str] = "meta.model_experiments"
_DDL: Final[str] = f"""
    CREATE TABLE IF NOT EXISTS {TABLE} (
        run_at TIMESTAMP, code_version VARCHAR, family VARCHAR, candidate VARCHAR,
        baseline VARCHAR, selection_brier DOUBLE, baseline_selection_brier DOUBLE,
        selection_difference DOUBLE, selection_ci_low DOUBLE, selection_ci_high DOUBLE,
        selection_seasons_better INTEGER, confirmation_difference DOUBLE,
        confirmation_ci_low DOUBLE, confirmation_ci_high DOUBLE,
        confirmation_seasons_better INTEGER, seasons INTEGER, adoptable BOOLEAN
    )
"""


class FamilyResult(BaseModel):
    """One family's suite: its best candidate and the verdict against the adopted model."""

    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")

    family: str
    candidate: str
    baseline: str
    selection_brier: float
    baseline_selection_brier: float
    selection: PairedBrierComparison
    confirmation: PairedBrierComparison

    def adoptable(self) -> bool:
        """The adoption rule holds on both season sets."""
        return self.selection.meets_adoption_rule() and self.confirmation.meets_adoption_rule()


def family_candidates(family: str, base: str | None = None) -> list[win_model.Candidate]:
    """The registered candidates that add ``family`` to the adopted model's set.

    Raises:
        KeyError: If the family has no registered candidates on that base.
    """
    base_set = base or win_model.candidate(win_model.ADOPTED_MODEL).feature_set
    wanted = f"{base_set}+{family}"
    found = [
        registered
        for registered in win_model.CANDIDATES
        if registered.feature_set == wanted and registered.kind == "logistic"
    ]
    if not found:
        raise KeyError(f"no registered candidates for {wanted!r}")
    return found


ALL_COLUMNS_LABEL: Final[str] = "all columns"
"""How the all-columns model's verdict is labelled in :data:`TABLE`."""


def all_columns_candidates() -> list[win_model.Candidate]:
    """The registered logistic candidates on every column in the research plan."""
    return [
        registered
        for registered in win_model.CANDIDATES
        if registered.feature_set == ALL_COLUMNS_SET and registered.kind == "logistic"
    ]


def run_family(
    frame: pd.DataFrame, allowed: Sequence[str], family: str, base: str | None = None
) -> FamilyResult:
    """Score a family's candidates, then compare the best with the adopted model.

    With ``base`` the family is added to that set instead of the adopted model's (``compact``:
    lineup14 in place of the availability inputs), and the result is labelled
    ``family on base``.
    """
    label = family if base is None else f"{family} on {base}"
    return run_candidates(frame, allowed, label, family_candidates(family, base))


def run_candidates(
    frame: pd.DataFrame,
    allowed: Sequence[str],
    label: str,
    candidates: Sequence[win_model.Candidate],
) -> FamilyResult:
    """Score registered candidates, then compare the best with the adopted model.

    The candidates are scored on the selection seasons; the comparison covers both season sets.
    """
    scores = win_model.choose(frame, allowed, candidates)
    best = scores[0]
    baseline = win_model.choose(frame, allowed, [win_model.candidate(win_model.ADOPTED_MODEL)])[0]
    verdict = win_model.compare(frame, allowed, best.name)
    return FamilyResult(
        family=label,
        candidate=best.name,
        baseline=win_model.ADOPTED_MODEL,
        selection_brier=best.brier,
        baseline_selection_brier=baseline.brier,
        selection=verdict.selection,
        confirmation=verdict.confirmation,
    )


def record(connection: duckdb.DuckDBPyConnection, results: Sequence[FamilyResult]) -> None:
    """Append the results to :data:`TABLE`."""
    connection.execute(_DDL)
    state = code_state()
    for result in results:
        connection.execute(
            f"INSERT INTO {TABLE} VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            [
                datetime.now(),
                state.version,
                result.family,
                result.candidate,
                result.baseline,
                result.selection_brier,
                result.baseline_selection_brier,
                result.selection.mean_difference,
                result.selection.ci_low,
                result.selection.ci_high,
                result.selection.seasons_improved,
                result.confirmation.mean_difference,
                result.confirmation.ci_low,
                result.confirmation.ci_high,
                result.confirmation.seasons_improved,
                len(result.selection.season_differences),
                result.adoptable(),
            ],
        )


def describe(result: FamilyResult) -> str:
    """One line per season set and the verdict."""
    lines = [f"{result.family}: best {result.candidate}"]
    for label, comparison in (
        ("selection", result.selection),
        ("confirmation", result.confirmation),
    ):
        lines.append(
            f"  {label:12} {comparison.mean_difference:+.5f} "
            f"(95% CI {comparison.ci_low:+.5f} to {comparison.ci_high:+.5f}), "
            f"{comparison.seasons_improved}/{len(comparison.season_differences)} seasons better; "
            f"rule {'met' if comparison.meets_adoption_rule() else 'not met'}"
        )
    lines.append(f"  adoptable: {'YES' if result.adoptable() else 'no'}")
    return "\n".join(lines)


def history(connection: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    """Recorded experiments, newest first (empty when none were recorded)."""
    if not table_exists(connection, "meta", "model_experiments"):
        return pd.DataFrame()
    return connection.execute(
        f"SELECT run_at, family, candidate, round(selection_difference, 5) AS sel, "
        f"round(confirmation_difference, 5) AS conf, selection_seasons_better AS sel_better, "
        f"confirmation_seasons_better AS conf_better, adoptable FROM {TABLE} ORDER BY run_at DESC"
    ).df()


def main(argv: list[str] | None = None) -> int:
    """Run family suites, or print the recorded history."""
    parser = argparse.ArgumentParser(description="Feature-family experiments")
    parser.add_argument("--suite", nargs="+", choices=[*FAMILY_COLUMNS, "all"])
    parser.add_argument(
        "--all-columns",
        action="store_true",
        help="score the model on every column in the research plan against the adopted model",
    )
    parser.add_argument(
        "--base", help="add the families to this set instead of the adopted model's (e.g. compact)"
    )
    parser.add_argument("--record", action="store_true", help="save to meta.model_experiments")
    parser.add_argument("--history", action="store_true")
    arguments = parser.parse_args(argv)
    if arguments.history:
        with connect(read_only=True) as connection:
            print(history(connection).to_string(index=False))
        return 0
    if not arguments.suite and not arguments.all_columns:
        parser.error("give --suite, --all-columns or --history")
    families = list(FAMILY_COLUMNS) if "all" in (arguments.suite or []) else arguments.suite or []
    with connect(read_only=not arguments.record) as connection:
        frame, allowed = win_model.load_training_frame(connection), win_model._allowed(connection)
        results = []
        for family in families:
            result = run_family(frame, allowed, family, arguments.base)
            print(describe(result), flush=True)
            results.append(result)
        if arguments.all_columns:
            result = run_candidates(frame, allowed, ALL_COLUMNS_LABEL, all_columns_candidates())
            print(describe(result), flush=True)
            results.append(result)
        if arguments.record:
            record(connection, results)
    return 0


if __name__ == "__main__":
    sys.exit(main())
