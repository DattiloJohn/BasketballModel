"""Protocol, validation and research tooling (200-ideas report: 50, 110, 112, 115-117, 197, 200).

* **50** :func:`brier_by_lead`: Brier of the logged predictions at 24 h, 6 h, 1 h and 30 min
  before tip-off (``meta.game_predictions``).
* **110** :func:`benjamini_hochberg` and :func:`comparison_p_value`: false-discovery control over
  every candidate tried.
* **112** :func:`reliability_by_favourite`: calibration and log loss by favourite size.
* **115** :func:`odd_even_choice`: choose on odd seasons, confirm on even ones.
* **116** :func:`placebo_columns`: random and season-shuffled columns, the adoption rule's control.
* **117** :func:`adversarial_validation`: which inputs tell 2012-2018 from 2019-2025.
* **197** :func:`gap_decomposition`: the model's Brier gap to the close, step by information
  class.
* **200** :class:`ExperimentQueue`: registered candidates run in order with placebos, the count of
  tests and adjusted p-values.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Final

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from numpy.typing import NDArray
from scipy.stats import norm
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

from src.analysis.oracles import leave_one_season_out
from src.modeling.calibration_metrics import PairedBrierComparison

FloatArray = NDArray[np.float64]
FLOOR: Final[float] = 1e-6

# ---------------------------------------------------------------- 50: prediction ladder
LEADS_MINUTES: Final[tuple[int, ...]] = (24 * 60, 6 * 60, 60, 30)


def brier_by_lead(
    predictions: pd.DataFrame, outcomes: pd.DataFrame, leads: Sequence[int] = LEADS_MINUTES
) -> pd.DataFrame:
    """Idea 50: per model and lead, the Brier of each game's latest prediction at that lead.

    ``predictions``: ``meta.game_predictions`` (``game_id``, ``model``, ``lead_minutes``,
    ``home_win_probability``). ``outcomes``: ``game_id``, ``home_win``. A game counts at a lead
    only if it was predicted at least that long before tip-off, so each lead's games differ;
    ``games`` says how many.
    """
    joined = predictions.merge(outcomes, on="game_id")
    rows = []
    for lead in leads:
        early = joined[joined["lead_minutes"] >= lead]
        latest = early.sort_values("lead_minutes").groupby(["model", "game_id"]).head(1)
        error = (latest["home_win_probability"] - latest["home_win"]) ** 2
        for model, part in latest.assign(error=error).groupby("model"):
            rows.append({"model": model, "lead_minutes": lead, "games": len(part),
                         "brier": float(part["error"].mean())})  # fmt: skip
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- 110: false discoveries
def comparison_p_value(comparison: PairedBrierComparison) -> float:
    """One-sided p-value that the candidate is no better, from the day-bootstrap interval."""
    se = (comparison.ci_high - comparison.ci_low) / (2 * 1.96)
    if se <= 0:
        return 0.0 if comparison.mean_difference < 0 else 1.0
    return float(norm.cdf(comparison.mean_difference / se))


def benjamini_hochberg(p_values: pd.Series[float], q: float = 0.1) -> pd.DataFrame:
    """Idea 110: Benjamini-Hochberg adjusted p-values and which tests survive at level ``q``.

    Pass every candidate ever scored, not only this batch's: the count is the point.
    """
    order = p_values.sort_values()
    m = len(order)
    ranked = order.to_numpy() * m / np.arange(1, m + 1)
    adjusted = np.minimum.accumulate(ranked[::-1])[::-1].clip(max=1.0)
    out = pd.DataFrame({"p_value": order.to_numpy(), "adjusted": adjusted}, index=order.index)
    out["discovery"] = out["adjusted"] <= q
    return out.reindex(p_values.index)


# ---------------------------------------------------------------- 112: reliability
FAVOURITE_BANDS: Final[tuple[float, ...]] = (0.5, 0.6, 0.7, 0.8, 1.0)


def reliability_by_favourite(
    y: pd.Series[float], p: pd.Series[float], bands: Sequence[float] = FAVOURITE_BANDS
) -> pd.DataFrame:
    """Idea 112: by the favourite's predicted probability, its predicted and actual win rate.

    Adds the log loss and Brier per band; the decile table is
    ``calibration_metrics.calibration_table``.
    """
    favourite_p = np.maximum(p, 1 - p)
    favourite_won = np.where(p >= 0.5, y, 1 - y)
    q = np.clip(favourite_p, FLOOR, 1 - FLOOR)
    frame = pd.DataFrame(
        {"favourite_p": favourite_p, "won": favourite_won,
         "log_loss": -(favourite_won * np.log(q) + (1 - favourite_won) * np.log(1 - q)),
         "brier": (favourite_p - favourite_won) ** 2}
    )  # fmt: skip
    table = frame.groupby(pd.cut(frame["favourite_p"], list(bands), include_lowest=True),
                          observed=True).agg(
        games=("won", "size"), predicted=("favourite_p", "mean"), actual=("won", "mean"),
        log_loss=("log_loss", "mean"), brier=("brier", "mean"),
    )  # fmt: skip
    table["actual_minus_predicted"] = table["actual"] - table["predicted"]
    return table


# ---------------------------------------------------------------- 115: odd / even split
def odd_even_choice(season_losses: pd.DataFrame) -> pd.DataFrame:
    """Idea 115: each candidate's mean loss on odd and even seasons, and the choice on each.

    ``season_losses``: one row per season (index), one column per candidate. The candidate
    chosen on odd seasons is ranked on even seasons, and the other way round
    (``chosen_on_odd``, ``chosen_on_even``).
    """
    seasons = season_losses.index.to_numpy()
    odd = season_losses[seasons % 2 == 1].mean()
    even = season_losses[seasons % 2 == 0].mean()
    table = pd.DataFrame({"odd": odd, "even": even})
    table["rank_odd"] = table["odd"].rank()
    table["rank_even"] = table["even"].rank()
    best_odd, best_even = table["odd"].idxmin(), table["even"].idxmin()
    table["chosen_on_odd"] = table.index == best_odd
    table["chosen_on_even"] = table.index == best_even
    return table.sort_values("odd")


# ---------------------------------------------------------------- 116: placebos
def placebo_columns(frame: pd.DataFrame, columns: Sequence[str], seed: int = 0) -> pd.DataFrame:
    """Idea 116: ``placebo_noise_i`` (normal noise) and ``placebo_<column>`` (shuffled in season).

    A shuffled column keeps its distribution and season level but loses any link to the game; a
    rule that adopts placebos at more than its nominal rate is too loose.
    """
    rng = np.random.default_rng(seed)
    out = {f"placebo_noise_{i}": rng.normal(size=len(frame)) for i in range(len(columns))}
    for column in columns:
        shuffled = frame.groupby("season")[column].transform(
            lambda s: pd.Series(rng.permutation(s.to_numpy()), index=s.index)
        )
        out[f"placebo_{column}"] = shuffled.to_numpy()
    return pd.DataFrame(out, index=frame.index)


# ---------------------------------------------------------------- 117: adversarial validation
def adversarial_validation(
    frame: pd.DataFrame, columns: Sequence[str], split_season: int = 2019, folds: int = 5
) -> tuple[float, pd.Series[float]]:
    """Idea 117: cross-validated AUC of telling seasons ≥ ``split_season`` from earlier ones.

    Returns the AUC (0.5 = no drift) and each input's share of the classifier's gain (the inputs
    that drifted most first).
    """
    x = frame[list(columns)]
    y = (frame["season"] >= split_season).astype(int).to_numpy()
    scores = np.zeros(len(frame))
    gains = np.zeros(len(columns))
    for train, test in StratifiedKFold(folds, shuffle=True, random_state=0).split(x, y):
        model = LGBMClassifier(n_estimators=200, num_leaves=15, verbose=-1, random_state=0,
                               importance_type="gain")  # fmt: skip
        model.fit(x.iloc[train], y[train])
        scores[test] = model.predict_proba(x.iloc[test])[:, 1]
        gains += model.feature_importances_
    shares = pd.Series(gains / max(gains.sum(), 1e-12), index=list(columns))
    return float(roc_auc_score(y, scores)), shares.sort_values(ascending=False)


# ---------------------------------------------------------------- 197: gap decomposition
def gap_decomposition(
    games: pd.DataFrame, base: str, steps: Mapping[str, Sequence[str]]
) -> pd.DataFrame:
    """Idea 197: the Brier gap to the close, closed one information class at a time.

    Each step adds its columns to the logistic on the base model's logit (leave one season out,
    so a season never fits itself), on top of every earlier step. ``games``: ``label``,
    ``season``, ``close``, ``base`` and every step's columns. The last row's ``remaining`` is
    the part of the gap no listed class explains.
    """
    label = games["label"].astype(float)
    close = float(((games["close"] - label) ** 2).mean())
    used: list[str] = []
    previous = float(((leave_one_season_out(games, base, []) - label) ** 2).mean())
    rows = [{"step": "recalibrated base", "brier": previous, "remaining": previous - close}]
    for name, columns in steps.items():
        used += list(columns)
        brier = float(((leave_one_season_out(games, base, used) - label) ** 2).mean())
        rows.append({"step": f"+ {name}", "brier": brier, "change": brier - previous,
                     "remaining": brier - close})  # fmt: skip
        previous = brier
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- 200: experiment queue
@dataclass
class Experiment:
    """One registered experiment: a name, whether it is a placebo, and how to score it."""

    name: str
    run: Callable[[], PairedBrierComparison]
    placebo: bool = False
    registered_at: pd.Timestamp = field(default_factory=lambda: pd.Timestamp.now(tz="UTC"))


class ExperimentQueue:
    """Idea 200: register candidates before scoring, run them in order, count every test.

    Each result carries the rule's verdict, a one-sided p-value and its Benjamini-Hochberg
    adjustment over every test run so far, placebos included; the placebos' pass rate is the
    rule's observed false-positive rate.
    """

    def __init__(self) -> None:
        """An empty queue."""
        self.pending: list[Experiment] = []
        self.results: list[dict[str, object]] = []

    def register(self, experiment: Experiment) -> None:
        """Add an experiment; a name can be registered once."""
        names = {e.name for e in self.pending} | {str(r["name"]) for r in self.results}
        if experiment.name in names:
            raise ValueError(f"{experiment.name} is already registered")
        self.pending.append(experiment)

    def run(self) -> pd.DataFrame:
        """Score every pending experiment and return the table of all results."""
        while self.pending:
            experiment = self.pending.pop(0)
            comparison = experiment.run()
            self.results.append({
                "name": experiment.name, "placebo": experiment.placebo,
                "mean_difference": comparison.mean_difference,
                "meets_rule": comparison.meets_adoption_rule(),
                "p_value": comparison_p_value(comparison),
            })  # fmt: skip
        table = pd.DataFrame(self.results)
        adjusted = benjamini_hochberg(table["p_value"])
        return table.assign(adjusted=adjusted["adjusted"], tests_run=len(table))

    def placebo_pass_rate(self) -> float:
        """Share of placebo experiments that met the adoption rule."""
        placebos = [r for r in self.results if r["placebo"]]
        return float(np.mean([bool(r["meets_rule"]) for r in placebos])) if placebos else np.nan
