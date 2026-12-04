"""Which input groups help a prop model: leave one group out, and grow the groups one at a time.

The same question as :mod:`src.modeling.input_groups` asks of the moneyline, for the player props.
Each input set is scored by walk-forward CRPS on the choice seasons (2012-2018) and the
confirmation seasons (2019-2025) with the Poisson GLM (cheap and stable, so a group's effect is
not the booster's noise):

* ``all inputs`` - every group;
* ``without <group>`` - every group but one (a group *helps* if removing it raises the CRPS);
* ``minutes`` grown by one group at a time, in :data:`PLAYER_INPUT_GROUPS` order, so the table
  shows what each group adds to the one before.
"""

from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Final

import pandas as pd
from joblib import Parallel, delayed

from src.core.config import get_settings
from src.features.player_feature_sets import PLAYER_INPUT_GROUPS
from src.modeling.prop_model import (
    CONFIRMATION_SEASONS,
    MARKETS,
    SELECTION_SEASONS,
    PropMarket,
    candidate,
    fold_predictions,
    load_allowed,
    load_prop_frame,
    score_predictions,
)
from src.warehouse.warehouse import connect

FIRST_GROUP: Final[str] = "minutes"
"""The group every grown set starts from: nothing predicts a count without the minutes."""
GLM_NAME: Final[str] = "glm core"


def input_sets(
    groups: Mapping[str, tuple[str, ...]] = PLAYER_INPUT_GROUPS,
) -> dict[str, tuple[str, ...]]:
    """The full set, the full set without each group, and the groups grown from ``minutes``."""
    names = list(groups)
    sets: dict[str, tuple[str, ...]] = {
        "all inputs": tuple(column for name in names for column in groups[name])
    }
    for name in names:
        sets[f"without {name}"] = tuple(
            column for other in names if other != name for column in groups[other]
        )
    grown: list[str] = []
    for name in [FIRST_GROUP, *(n for n in names if n != FIRST_GROUP)]:
        grown.append(name)
        label = FIRST_GROUP if len(grown) == 1 else f"+ {name}"
        sets[f"grow: {label}"] = tuple(column for added in grown for column in groups[added])
    return sets


def season_crps(
    frame: pd.DataFrame,
    market: PropMarket,
    columns: Sequence[str],
    seasons: Sequence[int],
    allowed: Sequence[str],
) -> float:
    """Walk-forward CRPS of the Poisson GLM on ``columns`` over ``seasons``."""
    chosen = candidate(GLM_NAME)
    folds = [fold_predictions(frame, market, chosen, s, allowed, columns) for s in seasons]
    return score_predictions(pd.concat(folds, ignore_index=True), market).crps


def _score_set(
    name: str,
    columns: tuple[str, ...],
    frame: pd.DataFrame,
    market: PropMarket,
    allowed: Sequence[str],
) -> dict[str, object]:
    return {
        "set": name,
        "inputs": len(columns),
        "crps_selection": season_crps(frame, market, columns, SELECTION_SEASONS, allowed),
        "crps_confirmation": season_crps(frame, market, columns, CONFIRMATION_SEASONS, allowed),
    }


def group_ablation(
    frame: pd.DataFrame,
    market: PropMarket,
    allowed: Sequence[str],
    groups: Mapping[str, tuple[str, ...]] = PLAYER_INPUT_GROUPS,
    n_jobs: int | None = None,
) -> pd.DataFrame:
    """Score every input set (in parallel); ``vs_all`` columns are the set minus ``all inputs``."""
    jobs = n_jobs if n_jobs is not None else get_settings().runtime.n_jobs
    rows = Parallel(n_jobs=jobs)(
        delayed(_score_set)(name, columns, frame, market, allowed)
        for name, columns in input_sets(groups).items()
    )
    table = pd.DataFrame(rows)
    full = table[table["set"] == "all inputs"].iloc[0]
    table["vs_all_selection"] = table["crps_selection"] - float(full["crps_selection"])
    table["vs_all_confirmation"] = table["crps_confirmation"] - float(full["crps_confirmation"])
    return table


def helping_groups(
    table: pd.DataFrame, groups: Mapping[str, tuple[str, ...]] = PLAYER_INPUT_GROUPS
) -> list[str]:
    """Groups whose removal raises the CRPS on both the choice and the confirmation seasons."""
    helping = []
    for name in groups:
        row = table[table["set"] == f"without {name}"]
        if row.empty:
            continue
        if (
            float(row["vs_all_selection"].iloc[0]) > 0
            and float(row["vs_all_confirmation"].iloc[0]) > 0
        ):
            helping.append(name)
    return helping


def main(argv: list[str] | None = None) -> int:
    """Idea 199: run :func:`group_ablation` for each market and print it (report §M7).

    ``--out`` also writes ``prop_ablation_<market>.csv``.
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--market", choices=sorted(MARKETS), action="append")
    parser.add_argument("--out", type=Path, help="write one CSV per market to this folder")
    args = parser.parse_args(argv)
    with connect(read_only=True) as connection:
        frame = load_prop_frame(connection)
        allowed = load_allowed(connection)
    for key in args.market or list(MARKETS):
        table = group_ablation(frame, MARKETS[key], allowed)
        print(f"{key}\n{table.to_string()}\nhelping: {helping_groups(table)}")
        if args.out:
            table.to_csv(args.out / f"prop_ablation_{key}.csv", index=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
