"""Tables and plots for the model notebook: candidates, seasons, calibration, weights, picks.

Library modules compute; this module presents. Every function returns the table it shows (and
the plotting functions return their figure), so the notebook can keep working with them.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Final

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from sklearn.calibration import calibration_curve
from sklearn.metrics import accuracy_score, brier_score_loss, log_loss, roc_auc_score, roc_curve
from sklearn.pipeline import Pipeline

from src.features.feature_sets import COLUMN_DESCRIPTIONS, ColumnDescription
from src.modeling.model_search import DECISION_THRESHOLD, ModelSearchResult
from src.modeling.run_models import Features, Labels, ProbabilityModel, home_win_probability
from src.modeling.win_model import ADOPTED_MODEL, CandidateScore

MODEL_COLOR: Final[str] = "#2a6fdb"
ELO_COLOR: Final[str] = "#9aa0a6"
HIGHLIGHT_COLOR: Final[str] = "#e8710a"
CALIBRATION_PLOT_BINS: Final[int] = 20
LEADERBOARD_COLUMNS: Final[tuple[str, ...]] = (
    "model", "test_brier", "test_logloss", "test_acc", "test_auc",
    "train_brier", "train_logloss", "train_acc", "brier_gap", "acc_gap",
)  # fmt: skip


def feature_table(
    frame: pd.DataFrame,
    columns: Sequence[str],
    descriptions: Mapping[str, ColumnDescription] = COLUMN_DESCRIPTIONS,
) -> pd.DataFrame:
    """One row per model input, in model order: meaning, source table and summary statistics.

    ``descriptions`` names each column (the player props pass their own).

    ``missing_pct`` is the share of games with no value (season openers have no form yet; the
    model fills them with training medians).
    """
    rows = []
    for position, column in enumerate(columns, start=1):
        described = descriptions.get(column)
        values = pd.to_numeric(frame[column], errors="coerce")
        rows.append(
            {
                "#": position,
                "column": column,
                "description": described.description if described else "",
                "source": described.source if described else "",
                "mean": values.mean(),
                "std": values.std(),
                "min": values.min(),
                "max": values.max(),
                "missing_pct": 100 * values.isna().mean(),
            }
        )
    return pd.DataFrame(rows).set_index("#")


def candidate_table(scores: Sequence[CandidateScore]) -> pd.DataFrame:
    """One row per candidate, best Brier first, with the adopted model marked."""
    table = pd.DataFrame([result.model_dump() for result in scores])
    table.insert(1, "adopted", table["name"] == ADOPTED_MODEL)
    return table.sort_values("brier").reset_index(drop=True)


def plot_candidates(table: pd.DataFrame) -> Figure:
    """Horizontal bars of each candidate's Brier minus Elo's (left of zero beats Elo)."""
    ordered = table.sort_values("brier_vs_elo", ascending=False)
    colors = [
        HIGHLIGHT_COLOR if name == ADOPTED_MODEL else (ELO_COLOR if gain >= 0 else MODEL_COLOR)
        for name, gain in zip(ordered["name"], ordered["brier_vs_elo"], strict=True)
    ]
    figure, axis = plt.subplots(figsize=(8, 0.45 * len(ordered) + 1))
    axis.barh(ordered["name"], ordered["brier_vs_elo"], color=colors)
    axis.axvline(0, color="black", linewidth=0.8)
    axis.set_xlabel("Brier minus Elo alone (negative = better)")
    axis.set_title("Candidates on the selection seasons")
    figure.tight_layout()
    return figure


def plot_season_briers(report: pd.DataFrame, title: str) -> Figure:
    """Model and Elo Brier by season (the ``all`` row of a season report is left out)."""
    seasons = report.drop(index="all", errors="ignore")
    labels = [f"{int(season)}-{(int(season) + 1) % 100:02d}" for season in seasons.index]
    figure, axis = plt.subplots(figsize=(8, 4))
    axis.plot(labels, seasons["elo_brier"], marker="o", color=ELO_COLOR, label="Elo alone")
    axis.plot(labels, seasons["model_brier"], marker="o", color=MODEL_COLOR, label=ADOPTED_MODEL)
    axis.set_ylabel("Brier score (lower is better)")
    axis.set_title(title)
    axis.legend()
    axis.tick_params(axis="x", rotation=45)
    figure.tight_layout()
    return figure


def plot_reliability(table: pd.DataFrame) -> Figure:
    """Reliability curve per model from :func:`calibration_table`, with ±2 standard errors."""
    figure, axis = plt.subplots(figsize=(5.5, 5.5))
    axis.plot([0, 1], [0, 1], color="black", linewidth=0.8, linestyle="--", label="perfect")
    colors = {ADOPTED_MODEL: MODEL_COLOR, "Elo alone": ELO_COLOR}
    for name, bins in table.groupby("model", sort=False):
        axis.errorbar(
            bins["mean_pred"],
            bins["frac_pos"],
            yerr=2 * bins["se"],
            marker="o",
            capsize=3,
            color=colors.get(str(name)),
            label=str(name),
        )
    axis.set_xlabel("Predicted home-win probability")
    axis.set_ylabel("Observed home-win rate")
    axis.set_xlim(0, 1)
    axis.set_ylim(0, 1)
    axis.set_title("Calibration, confirmation seasons")
    axis.legend()
    figure.tight_layout()
    return figure


def model_weights(model: Pipeline, columns: Sequence[str]) -> pd.Series[float]:
    """Standardised logistic coefficients (log-odds per standard deviation), largest first."""
    coefficients = np.asarray(model[-1].coef_, dtype=float).ravel()
    weights = pd.Series(coefficients, index=list(columns), name="log_odds_per_sd")
    return weights.reindex(weights.abs().sort_values(ascending=False).index)


def plot_weights(weights: pd.Series[float]) -> Figure:
    """Horizontal bars of the standardised coefficients."""
    ordered = weights.iloc[::-1]
    colors = [MODEL_COLOR if value >= 0 else HIGHLIGHT_COLOR for value in ordered]
    figure, axis = plt.subplots(figsize=(8, 0.45 * len(ordered) + 1))
    axis.barh(ordered.index, ordered.to_numpy(), color=colors)
    axis.axvline(0, color="black", linewidth=0.8)
    axis.set_xlabel("Change in home-win log-odds per standard deviation")
    axis.set_title(f"What {ADOPTED_MODEL} weighs")
    figure.tight_layout()
    return figure


def home_advantage_table(frame: pd.DataFrame) -> pd.DataFrame:
    """Per season (non-neutral games): the home-win rate and Elo's mean home-win probability."""
    home_games = frame[frame["neutral_site"] == 0]
    table = home_games.groupby("season").agg(
        games=("home_win", "size"),
        home_win_rate=("home_win", "mean"),
        elo_expected=("elo_prob_home", "mean"),
    )
    return table.round(3)


def plot_home_advantage(table: pd.DataFrame) -> Figure:
    """Home-win rate against Elo's expectation, season by season."""
    labels = [f"{int(season)}-{(int(season) + 1) % 100:02d}" for season in table.index]
    figure, axis = plt.subplots(figsize=(8, 4))
    axis.plot(labels, table["elo_expected"], marker="o", color=ELO_COLOR, label="Elo expects")
    axis.plot(labels, table["home_win_rate"], marker="o", color=MODEL_COLOR, label="Home teams won")
    axis.set_ylabel("Home-win rate")
    axis.set_title("Home-court advantage by season (neutral sites excluded)")
    axis.legend()
    axis.tick_params(axis="x", rotation=45)
    figure.tight_layout()
    return figure


def picks_table(predictions: pd.DataFrame) -> pd.DataFrame:
    """Upcoming games as the notebook shows them: matchup, probabilities, pick and confidence."""
    table = predictions[
        ["game_date", "away_team", "home_team", "home_win_probability", "elo_prob_home", "pick"]
    ].copy()
    table["pick_probability"] = np.where(
        table["home_win_probability"] > 0.5,
        table["home_win_probability"],
        1 - table["home_win_probability"],
    )
    return table.round(3).reset_index(drop=True)


CERTAINTY: Final[float] = 1e-9
"""Chances this close to 0 or 1 are rounding, not a price."""
BREAK_EVEN_EDGES: Final[tuple[float, ...]] = (0.0, 0.01, 0.02, 0.03, 0.04, 0.05, 0.10)
"""Edges (model chance minus the price's implied chance) for the break-even odds table."""


def american_odds(probability: float) -> float:
    """The American odds whose implied chance (1 / decimal odds) is ``probability``.

    NaN outside (0, 1), within rounding of 0 or 1: no price implies a certainty.
    """
    if not CERTAINTY < probability < 1 - CERTAINTY:
        return float("nan")
    if probability >= 0.5:
        return -100 * probability / (1 - probability)
    return 100 * (1 - probability) / probability


def _signed(odds: float) -> str:
    """American odds as a bettor writes them: ``-150``, ``+120``; empty when there is none."""
    if np.isnan(odds):
        return ""
    rounded = round(odds)
    return f"+{rounded}" if rounded > 0 else str(rounded)


def team_odds_table(
    predictions: pd.DataFrame, edges: Sequence[float] = BREAK_EVEN_EDGES
) -> pd.DataFrame:
    """One row per team: the model's win chance and the odds needed to bet it at each edge.

    A bet at edge ``e`` needs the price's implied chance to be at most ``p - e``, so the column
    ``edge_e`` holds the American odds implying ``p - e``; that price or longer clears the edge.
    Empty where ``p - e <= 0`` (no price is long enough).
    """
    rows = []
    for order, game in enumerate(predictions.to_dict("records")):
        home = float(game["home_win_probability"])
        for venue, team, opponent, chance in (
            ("home", game["home_team"], game["away_team"], home),
            ("away", game["away_team"], game["home_team"], 1 - home),
        ):
            row: dict[str, object] = {
                "game_date": game["game_date"],
                "team": team,
                "opponent": opponent,
                "venue": venue,
                "model_probability": round(chance, 3),
            }
            for edge in edges:
                row[f"edge_{edge:.2f}"] = _signed(american_odds(chance - edge))
            row["_order"] = order
            rows.append(row)
    table = pd.DataFrame(rows).sort_values(["game_date", "_order"], kind="stable")
    return table.drop(columns="_order").reset_index(drop=True)


# ---------------------------------------------------------------------------
# Model search (BaseballModel's leaderboard, ROC and calibration curves)
# ---------------------------------------------------------------------------
def _classification_metrics(
    model: ProbabilityModel, features: Features, labels: Labels
) -> dict[str, float]:
    probabilities = home_win_probability(model, features)
    calls = (probabilities >= DECISION_THRESHOLD).astype(int)
    return {
        "brier": float(brier_score_loss(labels, probabilities)),
        "logloss": float(log_loss(labels, probabilities)),
        "acc": float(accuracy_score(labels, calls)),
        "auc": float(roc_auc_score(labels, probabilities)),
    }


def model_leaderboard(
    models: Mapping[str, ProbabilityModel],
    x_test: Features,
    y_test: Labels,
    x_train: Features | None = None,
    y_train: Labels | None = None,
) -> pd.DataFrame:
    """Every model ranked by test Brier, with in-sample metrics and gaps when given training data.

    Both gaps are oriented so that positive means better on train than test (overfitting).
    """
    rows: list[dict[str, object]] = []
    for name, model in models.items():
        test = _classification_metrics(model, x_test, y_test)
        row: dict[str, object] = {"model": name, **{f"test_{k}": v for k, v in test.items()}}
        if x_train is not None and y_train is not None:
            train = _classification_metrics(model, x_train, y_train)
            row.update(
                train_brier=train["brier"],
                train_logloss=train["logloss"],
                train_acc=train["acc"],
                brier_gap=test["brier"] - train["brier"],
                acc_gap=train["acc"] - test["acc"],
            )
        rows.append(row)
    table = pd.DataFrame(rows).sort_values("test_brier").reset_index(drop=True)
    return table[[column for column in LEADERBOARD_COLUMNS if column in table.columns]]


def search_summary(result: ModelSearchResult, y_test: Labels) -> str:
    """The winner, its shrinkage and Brier scores, the search time and the base-rate baseline."""
    best = result.best_model_name
    base_rate = float(np.asarray(y_test).mean())
    lines = [
        "===== BEST MODEL OVERALL (by selection-slice Brier) =====",
        f"Model: {best}  (shrinkage weight={result.shrinkage[best].weight:.3f}, "
        f"base_rate={result.base_rate:.3f})",
        f"Test Brier: {result.test_brier[best]:.5f}   "
        f"(selection-set Brier: {result.shrinkage[best].selection_brier:.5f})",
        "  Chosen on the selection slice (end of 2011-2018), so the test Brier (2019-2025) is an "
        "honest holdout score.",
    ]
    if best in result.search_scores:
        lines.append(f"Params: {result.search_scores[best].best_params}")
    lines += [
        f"\n===== TOTAL TRAINING TIME =====\n{result.training_seconds:.2f} seconds",
        f"\nBaseline test Brier (always predict base rate {base_rate:.3f}): "
        f"{base_rate * (1 - base_rate):.4f}",
    ]
    return "\n".join(lines)


def searched_models(
    result: ModelSearchResult, references: Mapping[str, ProbabilityModel] | None = None
) -> dict[str, ProbabilityModel]:
    """The search's calibrated models (and the ensemble), then any reference models."""
    models: dict[str, ProbabilityModel] = {
        name: model for name, model in result.models.items() if isinstance(model, ProbabilityModel)
    }
    return {**models, **(references or {})}


def plot_roc_curves(
    models: Mapping[str, ProbabilityModel], x_test: Features, y_test: Labels
) -> Figure:
    """ROC curve of every model on the test rows, with its AUC in the legend."""
    figure, axis = plt.subplots(figsize=(10, 6))
    for name, model in models.items():
        probabilities = home_win_probability(model, x_test)
        false_positive_rate, true_positive_rate, _ = roc_curve(y_test, probabilities)
        auc = roc_auc_score(y_test, probabilities)
        axis.plot(false_positive_rate, true_positive_rate, label=f"{name} (AUC = {auc:.3f})")
    axis.plot([0, 1], [0, 1], linestyle="--", color="red", label="Random")
    axis.set_xlabel("False Positive Rate")
    axis.set_ylabel("True Positive Rate")
    axis.set_title("ROC Curves for All Models (test seasons 2019-2025)")
    axis.legend(loc="center left", bbox_to_anchor=(1.02, 0.5))
    figure.tight_layout()
    return figure


def plot_calibration_curves(
    models: Mapping[str, ProbabilityModel], x_test: Features, y_test: Labels
) -> Figure:
    """Reliability diagram of every model on the test rows, with its Brier in the legend."""
    figure, axis = plt.subplots(figsize=(10, 6))
    axis.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Perfectly calibrated")
    for name, model in models.items():
        probabilities = home_win_probability(model, x_test)
        fraction_positive, mean_prediction = calibration_curve(
            y_test, probabilities, n_bins=CALIBRATION_PLOT_BINS
        )
        brier = brier_score_loss(y_test, probabilities)
        axis.plot(mean_prediction, fraction_positive, marker="o", label=f"{name} (BS={brier:.4f})")
    axis.set_xlabel("Mean Predicted Probability")
    axis.set_ylabel("Fraction of Positives")
    axis.set_title("Calibration Curves (Reliability Diagrams)")
    axis.legend(loc="center left", bbox_to_anchor=(1.02, 0.5))
    figure.tight_layout()
    return figure
