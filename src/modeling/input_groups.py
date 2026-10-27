"""Which inputs help: the all-columns model refitted without each input group, and grown group by group.

BaseballModel's strikeout ``group_ablation``, on the NBA home-win model. The inputs are every column
in the research plan (:data:`src.features.feature_sets.ALL_COLUMNS_SET`), in the groups of
:data:`src.features.feature_sets.INPUT_GROUPS`: the adopted model's inputs split by kind (Elo,
team form, rest, game type, availability), then the 13 feature families. Each input set is
scored walk-forward — every season predicted by a logistic regression fit on earlier seasons
only — and reported as the mean of its season Brier scores on the choosing seasons (2012-2018)
and on the confirming seasons (2019-2025). ``change_*`` is a row's Brier minus the full set's:
positive means the error rises without the group, so the group helps. Choices are read off the
choosing seasons; the confirming seasons only confirm (README §4). Walk-forward fits a season on
earlier seasons only, so a confirming season never informs a choosing one.

CLI
---
    python -m src.modeling.input_groups            # the table (a few minutes)
    python -m src.modeling.input_groups --c 0.1    # at another inverse regularisation
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Mapping, Sequence
from typing import Final

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from src.core.config import get_settings
from src.features.feature_sets import INPUT_GROUPS
from src.modeling import win_model
from src.modeling.run_models import logistic_builder, walk_forward_predictions
from src.warehouse.warehouse import connect

DEFAULT_INVERSE_REGULARIZATION: Final[float] = 0.01
"""C of the ablation's logistic regressions: the all-columns candidate chosen on 2012-2018."""
FULL_SET: Final[str] = "all groups"
COLUMNS: Final[tuple[str, ...]] = (
    "n_inputs", "brier_choose", "brier_confirm", "change_choose", "change_confirm",
)  # fmt: skip


def input_sets(groups: Mapping[str, Sequence[str]]) -> dict[str, list[str]]:
    """The full set, the full set without each group, and the groups grown one at a time."""
    names = list(groups)
    sets: dict[str, list[str]] = {FULL_SET: [c for g in names for c in groups[g]]}
    for name in names:
        sets[f"without {name}"] = [c for g in names if g != name for c in groups[g]]
    for size in range(1, len(names)):
        sets[" + ".join(names[:size])] = [c for g in names[:size] for c in groups[g]]
    return {label: list(dict.fromkeys(columns)) for label, columns in sets.items()}


def season_briers(
    frame: pd.DataFrame, columns: Sequence[str], inverse_regularization: float
) -> pd.Series[float]:
    """Walk-forward Brier of each choosing and confirming season with ``columns`` as inputs."""
    seasons = (*win_model.SELECTION_SEASONS, *win_model.CONFIRMATION_SEASONS)
    games = walk_forward_predictions(
        frame[list(columns)],
        frame[win_model.LABEL],
        frame["season"],
        logistic_builder(inverse_regularization),
        seasons,
    )
    squared = (games["probability"] - games["label"]) ** 2
    briers: pd.Series[float] = squared.groupby(games["season"]).mean()
    return briers


def group_ablation(
    frame: pd.DataFrame,
    groups: Mapping[str, Sequence[str]] = INPUT_GROUPS,
    inverse_regularization: float = DEFAULT_INVERSE_REGULARIZATION,
    n_jobs: int | None = None,
) -> pd.DataFrame:
    """One row per input set (:func:`input_sets`) with its choosing and confirming Brier.

    Returns:
        Indexed by ``inputs``: ``n_inputs``, ``brier_choose`` (mean over 2012-2018),
        ``brier_confirm`` (mean over 2019-2025) and each one's change against the full set
        (positive = worse without the group, so the group helps).
    """
    sets = input_sets(groups)
    workers = n_jobs if n_jobs is not None else get_settings().runtime.n_jobs
    briers = Parallel(n_jobs=workers)(
        delayed(season_briers)(frame, columns, inverse_regularization) for columns in sets.values()
    )
    choose = list(win_model.SELECTION_SEASONS)
    confirm = list(win_model.CONFIRMATION_SEASONS)
    brier_choose = [float(np.mean(b.reindex(choose))) for b in briers]
    brier_confirm = [float(np.mean(b.reindex(confirm))) for b in briers]
    full = list(sets).index(FULL_SET)
    table = pd.DataFrame(
        {
            "n_inputs": [len(columns) for columns in sets.values()],
            "brier_choose": brier_choose,
            "brier_confirm": brier_confirm,
            "change_choose": [b - brier_choose[full] for b in brier_choose],
            "change_confirm": [b - brier_confirm[full] for b in brier_confirm],
        },
        index=pd.Index(list(sets), name="inputs"),
    )
    return table[list(COLUMNS)]


def helping_groups(
    table: pd.DataFrame, groups: Sequence[str] = tuple(INPUT_GROUPS)
) -> pd.DataFrame:
    """The "without" rows as one row per group, ordered by how much the group helps (2012-2018)."""
    rows = table.loc[[f"without {group}" for group in groups]]
    rows = rows.rename(index=lambda label: label.removeprefix("without "))
    rows.index.name = "group"
    rows = rows.assign(
        helps_choose=rows["change_choose"] > 0, helps_confirm=rows["change_confirm"] > 0
    )
    return rows.sort_values("change_choose", ascending=False)


def main(argv: list[str] | None = None) -> int:
    """Print the ablation table and the groups ranked by how much they help."""
    parser = argparse.ArgumentParser(description="Which input groups help (walk-forward Brier)")
    parser.add_argument("--c", type=float, default=DEFAULT_INVERSE_REGULARIZATION)
    arguments = parser.parse_args(argv)
    with connect(read_only=True) as connection:
        frame = win_model.load_training_frame(connection)
    table = group_ablation(frame, inverse_regularization=arguments.c)
    print("===== WHICH INPUT GROUPS HELP (walk-forward Brier, mean of season Briers) =====")
    print(table.round(5).to_string())
    print("\n===== GROUPS RANKED BY HOW MUCH THEY HELP ON 2012-2018 =====")
    print(helping_groups(table).round(5).to_string())
    print(
        "\n  change_* = this row's Brier minus the full set's (positive = the group helps).\n"
        "  Choices are read off 2012-2018; 2019-2025 only confirms them (README §4)."
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
