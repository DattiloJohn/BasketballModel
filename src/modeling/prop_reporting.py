"""Tables and plots for the player prop notebooks: data quality, candidates, calibration, the book.

Library modules compute; this module presents. Every function returns the table it shows (and the
plotting functions return their figure), so a notebook can keep working with them.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Final

import duckdb
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from sklearn.metrics import roc_curve

from src.core.sql_helpers import fetch_count
from src.modeling import prop_distributions as dist
from src.modeling.prop_model import (
    BASELINE,
    CONFIRMATION_SEASONS,
    ODDS_SEASONS,
    SELECTION_SEASONS,
    BookComparison,
    PropCandidateScore,
    PropMarket,
    PropVerdict,
    book_comparison,
    candidate,
    in_scope,
    predictions_for,
    restrict,
    row_crps,
    score_predictions,
    versus_general,
    with_book,
    zero_share,
)
from src.modeling.reporting import ELO_COLOR, HIGHLIGHT_COLOR, MODEL_COLOR

MINUTE_BUCKETS: Final[tuple[tuple[str, float, float], ...]] = (
    ("under 10", 0.0, 10.0),
    ("10 to 20", 10.0, 20.0),
    ("20 to 30", 20.0, 30.0),
    ("30 to 40", 30.0, 40.0),
    ("40 and over", 40.0, 100.0),
)
"""Expected-minutes buckets for the stat profile."""
BLOWOUT_BUCKETS: Final[tuple[tuple[str, float, float], ...]] = (
    ("Elo gap under 50", 0.0, 50.0),
    ("50 to 100", 50.0, 100.0),
    ("100 to 200", 100.0, 200.0),
    ("200 and over", 200.0, 10_000.0),
)
"""Elo-gap buckets (the blowout proxy)."""
COVERAGE_LEVELS: Final[tuple[float, ...]] = (0.5, 0.8, 0.9)
RELIABILITY_BINS: Final[int] = 10
LEADERBOARD_ROUND: Final[int] = 4


def stat_profile(frame: pd.DataFrame, market: PropMarket) -> pd.DataFrame:
    """The stat's mean, variance and dispersion by expected minutes, on the scoring population.

    ``alpha`` is the method-of-moments negative binomial dispersion ``(variance - mean) / mean**2``;
    a stat that is Poisson has ``alpha`` near 0 and a variance equal to its mean.
    """
    rows = []
    scoped = frame[in_scope(frame)]
    for label, low, high in MINUTE_BUCKETS:
        group = scoped[(scoped["exp_min"] >= low) & (scoped["exp_min"] < high)][market.stat]
        if group.empty:
            continue
        mean, variance = float(np.mean(group)), float(np.var(group, ddof=1))
        rows.append(
            {
                "expected minutes": label,
                "player-games": len(group),
                "mean": mean,
                "variance": variance,
                "variance / mean": variance / mean,
                "alpha": (variance - mean) / mean**2,
            }
        )
    return pd.DataFrame(rows).set_index("expected minutes")


def _share(part: int, whole: int) -> float:
    return 100.0 * part / whole if whole else float("nan")


def data_quality_table(
    connection: duckdb.DuckDBPyConnection, frame: pd.DataFrame, market: PropMarket
) -> pd.DataFrame:
    """The data checks an analyst would run before trusting a prop model, each with its count.

    Covers appearances with no minutes, season types, overtime, debutants, blowout buckets, missing
    inputs, new teams and the share of the scoring population.
    """
    logged = fetch_count(connection, "SELECT count(*) FROM bronze.nba_player_game_log")
    zero = fetch_count(
        connection, "SELECT count(*) FROM bronze.nba_player_game_log WHERE coalesce(min, 0) = 0"
    )
    total = len(frame)
    rows: list[tuple[str, int, int]] = [
        ("box-score rows with no minutes (not player-games)", zero, logged),
        ("player-games (minutes above 0)", total, total),
        ("playoff player-games", int((frame["season_type"] == "Playoffs").sum()), total),
        (
            "play-in and other non-regular player-games",
            int((~frame["season_type"].isin(["Regular Season", "Playoffs"])).sum()),
            total,
        ),
        ("overtime player-games", int((frame["overtimes"] > 0).sum()), total),
        ("debut rows (no earlier appearance)", int((frame["n_prior"] == 0).sum()), total),
        ("fewer than 5 earlier appearances", int((frame["n_prior"] < 5).sum()), total),
        ("expected minutes missing", int(frame["exp_min"].isna().sum()), total),
        ("new to the team (veteran, under 10 games)", int((frame["new_team"] == 1).sum()), total),
        (
            "scoring population (15+ expected minutes, 5+ appearances)",
            int(in_scope(frame).sum()),
            total,
        ),
        (
            f"{market.stat} is zero in the scoring population",
            int((frame.loc[in_scope(frame), market.stat] == 0).sum()),
            int(in_scope(frame).sum()),
        ),
    ]
    for label, low, high in BLOWOUT_BUCKETS:
        chosen = (frame["abs_elo_diff"] >= low) & (frame["abs_elo_diff"] < high)
        rows.append((f"blowout risk: {label}", int(chosen.sum()), total))
    table = pd.DataFrame(rows, columns=["check", "rows", "of"])
    table["share_pct"] = [
        _share(int(r), int(w)) for r, w in zip(table["rows"], table["of"], strict=True)
    ]
    return table.set_index("check")


def blowout_profile(frame: pd.DataFrame, market: PropMarket) -> pd.DataFrame:
    """Minutes and the stat by Elo-gap bucket for starters (a lopsided game cuts their minutes)."""
    starters = frame[in_scope(frame) & (frame["proj_starter"] == 1)]
    rows = []
    for label, low, high in BLOWOUT_BUCKETS:
        group = starters[(starters["abs_elo_diff"] >= low) & (starters["abs_elo_diff"] < high)]
        if group.empty:
            continue
        rows.append(
            {
                "elo gap": label,
                "starter-games": len(group),
                "minutes": float(group["min_actual"].mean()),
                f"mean {market.stat}": float(group[market.stat].mean()),
                f"{market.stat} per 36": float(
                    36 * group[market.stat].sum() / group["min_actual"].sum()
                ),
            }
        )
    return pd.DataFrame(rows).set_index("elo gap")


def candidate_table(
    results: Sequence[PropCandidateScore], adopted: str | None = None
) -> pd.DataFrame:
    """One row per candidate, best CRPS first, with the baseline and the adopted model marked."""
    rows = []
    for result in results:
        rows.append(
            {
                "candidate": result.name,
                "baseline": result.name == BASELINE,
                "adopted": result.name == adopted,
                "crps": result.score.crps,
                "crps_vs_baseline": result.crps_vs_baseline,
                "mae": result.score.mae,
                "rmse": result.score.rmse,
                "deviance": result.score.deviance,
                "log_score": result.score.log_score,
                "bias": result.score.bias,
                "seasons_better": f"{result.seasons_better}/{result.seasons}",
            }
        )
    return pd.DataFrame(rows).sort_values("crps").reset_index(drop=True)


def plot_candidates(table: pd.DataFrame) -> Figure:
    """Horizontal bars of each candidate's CRPS minus the baseline's (left of zero is better)."""
    ordered = table.sort_values("crps_vs_baseline", ascending=False)
    colors = [
        HIGHLIGHT_COLOR if adopted else (ELO_COLOR if gain >= 0 else MODEL_COLOR)
        for adopted, gain in zip(ordered["adopted"], ordered["crps_vs_baseline"], strict=True)
    ]
    figure, axis = plt.subplots(figsize=(8, 0.45 * len(ordered) + 1))
    axis.barh(ordered["candidate"], ordered["crps_vs_baseline"], color=colors)
    axis.axvline(0, color="black", linewidth=0.8)
    axis.set_xlabel(f"CRPS minus the {BASELINE} (lower is better)")
    axis.set_title("Candidates on the choice seasons, 2012-2018")
    figure.tight_layout()
    return figure


def distribution_choice(predictions: pd.DataFrame, market: PropMarket) -> pd.DataFrame:
    """The same means under three spreads: Poisson, one dispersion, one per expected-minutes decile.

    The dispersions are fitted on these rows (two to eleven numbers on ~100,000 rows), so the
    comparison shows which shape fits, not out-of-sample skill.
    """
    scoped = predictions[predictions["in_scope"]]
    actual, mean = scoped["actual"].to_numpy(), scoped["mean"].to_numpy()
    global_alpha = dist.fit_dispersion(actual, mean)
    edges = dist.bin_edges(scoped["exp_min"], 10)
    alphas = dist.fit_dispersion_binned(actual, mean, scoped["exp_min"], edges)
    variants = {
        "poisson": np.full(len(mean), dist.MIN_ALPHA),
        f"negative binomial, alpha {global_alpha:.3f}": np.full(len(mean), global_alpha),
        "negative binomial, alpha by minutes decile": dist.dispersion_for(
            scoped["exp_min"], edges, alphas
        ),
    }
    rows = []
    for name, alpha in variants.items():
        rows.append(
            {
                "spread": name,
                "crps": float(dist.rps(actual, mean, alpha, market.cap).mean()),
                "log_score": float(dist.log_score(actual, mean, alpha).mean()),
                "coverage_80": dist.interval_coverage(actual, mean, alpha, 0.8)[0],
            }
        )
    return pd.DataFrame(rows).set_index("spread")


def verdict_table(verdict: PropVerdict) -> pd.DataFrame:
    """The adoption rule on both season sets: paired CRPS difference, interval and seasons."""
    rows = []
    for label, comparison, passed in (
        ("choice seasons 2012-2018", verdict.selection, verdict.selection_ok),
        ("confirmation seasons 2019-2025", verdict.confirmation, verdict.confirmation_ok),
    ):
        rows.append(
            {
                "seasons": label,
                "player-games": comparison.games,
                "crps_difference": comparison.mean_difference,
                "ci_low": comparison.ci_low,
                "ci_high": comparison.ci_high,
                "seasons_improved": f"{comparison.seasons_improved}/{len(comparison.season_differences)}",
                "rule_met": passed,
            }
        )
    return pd.DataFrame(rows).set_index("seasons")


def plot_season_losses(reports: Mapping[str, pd.DataFrame], title: str) -> Figure:
    """CRPS by season for each named season report (lower is better)."""
    figure, axis = plt.subplots(figsize=(8, 4))
    for name, report in reports.items():
        axis.plot(report.index, report["crps"], marker="o", label=name)
    axis.set_xlabel("season")
    axis.set_ylabel("CRPS")
    axis.set_title(title)
    axis.legend()
    figure.tight_layout()
    return figure


def coverage_table(predictions: pd.DataFrame) -> pd.DataFrame:
    """Observed vs expected share of results inside the central intervals (scoring population)."""
    scoped = predictions[predictions["in_scope"]]
    rows = []
    for level in COVERAGE_LEVELS:
        observed, expected = dist.interval_coverage(
            scoped["actual"], scoped["mean"], scoped["alpha"], level, zero_share(scoped)
        )
        rows.append({"interval": f"{level:.0%}", "observed": observed, "model expects": expected})
    return pd.DataFrame(rows).set_index("interval")


def plot_pit(predictions: pd.DataFrame) -> Figure:
    """Histogram of the randomised PIT: flat if the predicted distribution is right."""
    scoped = predictions[predictions["in_scope"]]
    values = dist.pit(scoped["actual"], scoped["mean"], scoped["alpha"], zero=zero_share(scoped))
    figure, axis = plt.subplots(figsize=(7, 3.5))
    axis.hist(values, bins=20, range=(0, 1), color=MODEL_COLOR, edgecolor="white")
    axis.axhline(len(values) / 20, color="red", linestyle="--", label="uniform")
    axis.set_xlabel("PIT")
    axis.set_ylabel("player-games")
    axis.set_title("Probability integral transform (flat = calibrated)")
    axis.legend()
    figure.tight_layout()
    return figure


def reliability_table(probability: pd.Series[float], over: pd.Series[int]) -> pd.DataFrame:
    """P(over) in equal-count bins against how often the over happened."""
    frame = pd.DataFrame({"p": probability.to_numpy(), "over": over.to_numpy()})
    frame["bin"] = pd.qcut(frame["p"], RELIABILITY_BINS, duplicates="drop")
    table = frame.groupby("bin", observed=True).agg(
        n=("over", "size"), mean_p_over=("p", "mean"), observed_over=("over", "mean")
    )
    table["gap"] = table["observed_over"] - table["mean_p_over"]
    return table.reset_index(drop=True)


def plot_reliability(tables: Mapping[str, pd.DataFrame]) -> Figure:
    """Reliability diagram of each named table (model and book)."""
    figure, axis = plt.subplots(figsize=(6, 6))
    axis.plot([0, 1], [0, 1], linestyle="--", color="gray", label="perfect")
    for name, table in tables.items():
        axis.plot(table["mean_p_over"], table["observed_over"], marker="o", label=name)
    axis.set_xlabel("predicted P(over)")
    axis.set_ylabel("observed share over")
    axis.set_title("P(over) reliability")
    axis.legend()
    figure.tight_layout()
    return figure


def importance_table(importance: pd.Series[float], top: int = 25) -> pd.DataFrame:
    """The inputs with the largest weight (by absolute value), with their signed weight."""
    ordered = importance.reindex(importance.abs().sort_values(ascending=False).index).head(top)
    return ordered.rename("weight").to_frame()


def plot_importance(importance: pd.Series[float], top: int = 20) -> Figure:
    """Bars of the largest input weights."""
    ordered = importance.reindex(importance.abs().sort_values().index).tail(top)
    figure, axis = plt.subplots(figsize=(8, 0.35 * len(ordered) + 1))
    axis.barh(ordered.index, ordered.to_numpy(), color=MODEL_COLOR)
    axis.axvline(0, color="black", linewidth=0.8)
    axis.set_title("What the model weighs")
    figure.tight_layout()
    return figure


def book_table(joined: pd.DataFrame, overall: BookComparison) -> pd.DataFrame:
    """Model and book Brier by season and overall; negative ``model_minus_book`` favours the model."""
    rows = []
    for season, group in joined.groupby("season"):
        over = group["over"].to_numpy()
        model_brier = float(((group["model_p_over"].to_numpy() - over) ** 2).mean())
        book_brier = float(((group["p_over_novig"].to_numpy() - over) ** 2).mean())
        rows.append(
            {
                "season": str(season),
                "lines": len(group),
                "brier_model": model_brier,
                "brier_book": book_brier,
                "model_minus_book": model_brier - book_brier,
            }
        )
    rows.append(
        {
            "season": "all",
            "lines": overall.rows,
            "brier_model": overall.brier_model,
            "brier_book": overall.brier_book,
            "model_minus_book": overall.brier_model - overall.brier_book,
        }
    )
    return pd.DataFrame(rows).set_index("season")


def plot_book_curves(joined: pd.DataFrame) -> Figure:
    """ROC and reliability curves of the model and of the book on the same lines."""
    figure, (roc_axis, rel_axis) = plt.subplots(1, 2, figsize=(12, 5))
    over = joined["over"].to_numpy()
    for name, column in (("model", "model_p_over"), ("book (no-vig)", "p_over_novig")):
        probability = joined[column].to_numpy(dtype=float)
        fpr, tpr, _ = roc_curve(over, probability)
        auc = float(np.trapezoid(tpr, fpr))
        roc_axis.plot(fpr, tpr, label=f"{name} (AUC = {auc:.3f})")
        table = reliability_table(pd.Series(probability), pd.Series(over))
        rel_axis.plot(table["mean_p_over"], table["observed_over"], marker="o", label=name)
    roc_axis.plot([0, 1], [0, 1], linestyle="--", color="red", label="random")
    roc_axis.set_xlabel("false positive rate")
    roc_axis.set_ylabel("true positive rate")
    roc_axis.set_title("ROC: P(over) at the closing line, 2023-2025")
    roc_axis.legend()
    rel_axis.plot([0, 1], [0, 1], linestyle="--", color="gray")
    rel_axis.set_xlabel("predicted P(over)")
    rel_axis.set_ylabel("observed share over")
    rel_axis.set_title("Calibration")
    rel_axis.legend()
    figure.tight_layout()
    return figure


def projection_table(projections: pd.DataFrame, market: PropMarket) -> pd.DataFrame:
    """The upcoming projections as the notebook shows them: players, mean, fair line, P(over)."""
    ladder = [c for c in projections.columns if c.startswith(("p_over_+", "p_over_-"))]
    odds = [c for c in projections.columns if c.startswith("odds_over_")]
    columns = [
        "game_date", "team", "opponent", "player_name", "exp_min", "mean", "median",
        "fair_line", "p_over_fair", *ladder, *odds,
    ]  # fmt: skip
    del market
    return projections[columns].round(3)


def versus_general_table(
    frame: pd.DataFrame,
    market: PropMarket,
    allowed: Sequence[str],
    name: str,
    general: str,
) -> pd.DataFrame:
    """A population-floor model against the all-players model on the same floor-or-above rows.

    ``crps_general`` is the all-players model's CRPS on the rows the dedicated model scores;
    negative ``crps_difference`` means training on only those players helps.
    """
    floor = candidate(name).min_expected_minutes
    if floor is None:
        raise ValueError(f"{name} has no population floor")
    rows = []
    for label, seasons in (
        ("choice seasons 2012-2018", SELECTION_SEASONS),
        ("confirmation seasons 2019-2025", CONFIRMATION_SEASONS),
    ):
        dedicated = predictions_for(frame, market, candidate(name), seasons, allowed)
        everyone = restrict(
            predictions_for(frame, market, candidate(general), seasons, allowed), floor
        )
        comparison = versus_general(frame, market, allowed, name, general, seasons)
        rows.append(
            {
                "seasons": label,
                "player-games": comparison.games,
                "crps_general": float(row_crps(everyone[everyone["in_scope"]], market).mean()),
                "crps_20_plus": score_predictions(dedicated, market).crps,
                "crps_difference": comparison.mean_difference,
                "ci_low": comparison.ci_low,
                "ci_high": comparison.ci_high,
                "seasons_improved": f"{comparison.seasons_improved}/{len(comparison.season_differences)}",
            }
        )
    return pd.DataFrame(rows).set_index("seasons")


def population_book_table(
    frame: pd.DataFrame,
    market: PropMarket,
    allowed: Sequence[str],
    lines: pd.DataFrame,
    name: str,
    general: str,
) -> pd.DataFrame:
    """Brier of the 20+ model, the all-players model and the book on the same priced 20+ lines."""
    floor = candidate(name).min_expected_minutes
    if floor is None:
        raise ValueError(f"{name} has no population floor")
    dedicated = with_book(
        predictions_for(frame, market, candidate(name), ODDS_SEASONS, allowed), lines
    )
    everyone = with_book(
        restrict(predictions_for(frame, market, candidate(general), ODDS_SEASONS, allowed), floor),
        lines,
    )
    dedicated, everyone = dedicated[dedicated["in_scope"]], everyone[everyone["in_scope"]]
    shared = dedicated.merge(everyone[["game_id", "player_id"]], on=["game_id", "player_id"])
    everyone = everyone.merge(shared[["game_id", "player_id"]], on=["game_id", "player_id"])
    rows = []
    for label, joined in ((name, shared), (general + " (same rows)", everyone)):
        result = book_comparison(joined)
        rows.append(
            {
                "model": label,
                "lines": result.rows,
                "brier_model": result.brier_model,
                "brier_book": result.brier_book,
                "model_minus_book": result.brier_model - result.brier_book,
                "ci_low": result.comparison.ci_low,
                "ci_high": result.comparison.ci_high,
                "auc_model": result.auc_model,
                "auc_book": result.auc_book,
            }
        )
    return pd.DataFrame(rows).set_index("model")
