"""Tables and plots for the model notebook: candidates, seasons, calibration, weights, picks.

Library modules compute; this module presents. Every function returns the table it shows (and
the plotting functions return their figure), so the notebook can keep working with them.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Final

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from sklearn.pipeline import Pipeline

from src.modeling.win_model import ADOPTED_MODEL, CandidateScore

MODEL_COLOR: Final[str] = "#2a6fdb"
ELO_COLOR: Final[str] = "#9aa0a6"
HIGHLIGHT_COLOR: Final[str] = "#e8710a"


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
