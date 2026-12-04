"""Idea 109: how large a true Brier gain the adoption rule detects on seven seasons.

For a real pair of models, the per-game loss difference (candidate minus baseline) is centred
within a season set, so its true effect is 0, then shifted by a known gain and resampled by
calendar day within each season. Each replicate applies the rule
(:meth:`~src.modeling.calibration_metrics.PairedBrierComparison.meets_adoption_rule`): the
interval is below 0 (a normal interval from the real data's day-bootstrap standard error), or
6 of 7 seasons improve with a mean gain of at least 0.0003. The share of replicates that pass is
the rule's power at that gain. Results: report §M1.
"""

from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Final

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from src.analysis.diagnostic_predictions import (
    ROSTER_MODEL,
    SCHEDULE_MODEL,
    load_walk_forward_table,
)
from src.modeling import win_model
from src.modeling.calibration_metrics import paired_brier_difference
from src.warehouse.warehouse import connect

FloatArray = NDArray[np.float64]

PAIRS: Final[dict[str, str]] = {
    "small (+schedule)": SCHEDULE_MODEL,
    "medium (+roster)": ROSTER_MODEL,
    "large (all columns)": win_model.ADOPTED_MODEL,
}
"""Each pair's candidate; the baseline is :data:`win_model.FAMILY_BASELINE`."""
SEASON_SETS: Final[dict[str, tuple[int, ...]]] = {
    "2012-2018": win_model.SELECTION_SEASONS,
    "2019-2025": win_model.CONFIRMATION_SEASONS,
}
GAINS: Final[tuple[float, ...]] = (
    0.0, -0.0001, -0.0002, -0.0003, -0.0005, -0.00075, -0.001, -0.0015, -0.002
)  # fmt: skip
"""True Brier gains tried (negative = the candidate is better)."""
REPLICATES: Final[int] = 2000
MIN_SEASONS_SHARE: Final[float] = 6 / 7
MIN_GAIN: Final[float] = 0.0003
Z_95: Final[float] = 1.96


def day_blocks(
    difference: pd.Series[float], dates: pd.Series[pd.Timestamp], seasons: pd.Series[int]
) -> list[tuple[FloatArray, FloatArray]]:
    """Per season (in order): the sum of the differences on each calendar day, and the games."""
    frame = pd.DataFrame(
        {"d": difference.to_numpy(), "day": pd.to_datetime(dates).dt.normalize().to_numpy()}
    )
    blocks = []
    for _, games in frame.groupby(seasons.to_numpy(), sort=True):
        days = games.groupby("day")["d"].agg(["sum", "count"])
        blocks.append((days["sum"].to_numpy(dtype=float), days["count"].to_numpy(dtype=float)))
    return blocks


def resample_seasons(
    blocks: Sequence[tuple[FloatArray, FloatArray]], replicates: int, rng: np.random.Generator
) -> tuple[FloatArray, FloatArray]:
    """Day-bootstrap within each season: (replicates x seasons) sums and game counts."""
    sums = np.empty((replicates, len(blocks)))
    counts = np.empty((replicates, len(blocks)))
    for j, (day_sums, day_counts) in enumerate(blocks):
        draws = rng.integers(0, len(day_sums), size=(replicates, len(day_sums)))
        sums[:, j] = day_sums[draws].sum(axis=1)
        counts[:, j] = day_counts[draws].sum(axis=1)
    return sums, counts


def rule_passes(
    sums: FloatArray, counts: FloatArray, gain: float, standard_error: float
) -> NDArray[np.bool_]:
    """Whether each replicate, shifted by ``gain``, meets the adoption rule."""
    season_means = sums / counts + gain
    mean = sums.sum(axis=1) / counts.sum(axis=1) + gain
    improved = (season_means < 0).sum(axis=1)
    consistent = improved >= MIN_SEASONS_SHARE * sums.shape[1] - 1e-9
    return np.asarray((mean + Z_95 * standard_error < 0) | (consistent & (mean <= -MIN_GAIN)))


def power_curve(
    games: pd.DataFrame,
    baseline: str,
    challenger: str,
    gains: Sequence[float] = GAINS,
    replicates: int = REPLICATES,
    rng: np.random.Generator | None = None,
) -> pd.DataFrame:
    """The rule's power at each true gain for one model pair on one set of games.

    ``games`` holds ``label``, ``game_date``, ``season`` and both models' probabilities.
    """
    rng = rng if rng is not None else np.random.default_rng(0)
    label = games["label"].astype(float)
    difference = (games[challenger] - label) ** 2 - (games[baseline] - label) ** 2
    real = paired_brier_difference(
        label, games[baseline], games[challenger], games["game_date"], games["season"]
    )
    standard_error = (real.ci_high - real.ci_low) / (2 * Z_95)
    blocks = day_blocks(difference - difference.mean(), games["game_date"], games["season"])
    sums, counts = resample_seasons(blocks, replicates, rng)
    return pd.DataFrame(
        {
            "gain": list(gains),
            "power": [rule_passes(sums, counts, g, standard_error).mean() for g in gains],
            "se": standard_error,
            "real_difference": real.mean_difference,
        }
    )


def power_table(
    table: pd.DataFrame,
    pairs: Mapping[str, str] = PAIRS,
    season_sets: Mapping[str, Sequence[int]] = SEASON_SETS,
    baseline: str = win_model.FAMILY_BASELINE,
    replicates: int = REPLICATES,
) -> pd.DataFrame:
    """:func:`power_curve` for every pair and season set, drawing from one generator (seed 0)."""
    rows = []
    rng = np.random.default_rng(0)
    for pair, challenger in pairs.items():
        for set_name, seasons in season_sets.items():
            games = table[table["season"].isin(seasons)]
            curve = power_curve(games, baseline, challenger, replicates=replicates, rng=rng)
            rows.append(curve.assign(pair=pair, set=set_name))
    return pd.concat(rows, ignore_index=True)[
        ["pair", "set", "gain", "power", "se", "real_difference"]
    ]


def both_sets(power: pd.DataFrame) -> pd.DataFrame:
    """Power by pair and gain on each set, and on both (the product: the sets are independent)."""
    wide = power.pivot_table(index=["pair", "gain"], columns="set", values="power")
    wide["both sets"] = wide.prod(axis=1)
    return wide


def main(argv: list[str] | None = None) -> int:
    """Print the power table; ``--out`` also writes it as CSV."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, help="write power.csv to this folder")
    parser.add_argument("--replicates", type=int, default=REPLICATES)
    args = parser.parse_args(argv)
    with connect(read_only=True) as connection:
        table = load_walk_forward_table(connection)
    power = power_table(table, replicates=args.replicates)
    summary = power.drop_duplicates(["pair", "set"])[["pair", "set", "se", "real_difference"]]
    print(summary.to_string(index=False))
    print(both_sets(power).round(3).to_string())
    if args.out:
        power.to_csv(args.out / "power.csv", index=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
