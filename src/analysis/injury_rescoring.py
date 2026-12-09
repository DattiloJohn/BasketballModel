"""Idea 60: how much "who appeared" flatters the backtest (200-ideas 3, 46, 60).

The models are fitted and backtested on who appeared in each game, which is known only at tip-off.
Live, the injury report stands in for it. This rescoring keeps every season's fit as it was (on
the earlier seasons' appeared-based rows). It then predicts each season of 2021-2025 again, with
the availability inputs taken from the official injury report (``bronze.nba_injury_reports``)
as it stood :data:`~src.research.injury_features.HOURS_BEFORE` hour before tip-off. The Brier gap
between the two predictions is the flattery.

Two report-based variants (registered 2026-12-04 before scoring):

* ``expected`` (idea 46): each rotation player counts with P(plays) for his designation
  (:func:`~src.research.injury_features.designation_rates`, fitted on the report seasons before
  the test season, from 2020-21 on).
  * Available strength is Σ value × p.
  * Missing strength is Σ value × (1 − p).
  * Missing minutes is Σ expected minutes × (1 − p).
  * The RAPM sums are weighted the same way.
* ``binary``: Out and Doubtful count as missing and everyone else as available. This is the live
  rule of :mod:`src.espn.injury_report`.

What is swapped, by model:

* ``availability C=0.1`` and ``availability+rapm C=0.01``: every input that depends on
  availability is swapped.
* ``binary_full`` (added 2026-12-04, the live rule only): the every-column model also gets its
  roster-detail and lineup inputs rebuilt by their own builders. Each test game reads who plays
  from the report's ruled-out players, as an upcoming game reads the live report
  (``rotation_ctes``'s ``absences``). Under ``expected`` and ``binary`` those inputs stay
  appeared-based, so for that model those two are lower bounds.

A game is scored only if both teams had submitted a report before the cut. Before any swap, two
identity gates check that the inputs rebuilt from who appeared reproduce platinum's (the sums,
and the roster and lineup columns).

**Idea 50, the prediction ladder** (``--ladder``; registered 2026-12-04 before scoring):

* The rungs: the live rule applied to every input that reads who plays (as ``binary_full``),
  from the report as it stood :data:`LADDER_HOURS` (24, 6, 3, 1 and 0.5) hours before tip.
* Two anchors: who appeared (the top) and :data:`NO_REPORT` (every rotation player available,
  the floor).
* One fit per season.
* Every rung is scored on the games covered at the 1 h cut, paired with who appeared.

This is the NBA report only. Live use reads ESPN's, which lists long-term absences a day ahead, so
the early rungs understate what live use knows.

Results: report §M14.

CLI
---
    python -m src.analysis.injury_rescoring [--out FILE.parquet]   # about 5 minutes, read-only
    python -m src.analysis.injury_rescoring --ladder                # idea 50, about 10 minutes
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path
from typing import Final, NamedTuple

import duckdb
import numpy as np
import pandas as pd

from src.core.config import get_logger
from src.core.sql_helpers import SqlText
from src.features.lineup_metrics import COLUMNS as LINEUP_COLUMNS
from src.features.lineup_metrics import WINDOW_GAMES, lineup_metrics_sql
from src.features.player_availability import rotation_rows_sql
from src.features.roster_detail import COLUMNS as ROSTER_COLUMNS
from src.features.roster_detail import player_rows_sql, roster_detail_frame
from src.features.team_rapm import STINTS_SQL, ratings_by_date
from src.modeling import win_model
from src.modeling.calibration_metrics import paired_brier_difference
from src.modeling.run_models import fold_probabilities
from src.research.injury_features import (
    HOURS_BEFORE,
    NOT_LISTED,
    NOT_SUBMITTED,
    designation_rates,
    expected_availability,
    flattery,
    latest_before,
)
from src.warehouse.warehouse import connect, game_spine_sql

logger = get_logger(__name__)

FIRST_REPORT_SEASON: Final[int] = 2020
TEST_SEASONS: Final[tuple[int, ...]] = tuple(range(2021, 2026))
MODELS: Final[tuple[str, ...]] = (
    win_model.FAMILY_BASELINE,
    "availability+rapm C=0.01",
    win_model.ADOPTED_MODEL,
)
BINARY_MISSING: Final[frozenset[str]] = frozenset({"Out", "Doubtful"})
"""Designations the live rule counts as missing (:mod:`src.espn.injury_report`)."""
TEAM_COLUMNS: Final[tuple[str, ...]] = (
    "available_strength",
    "missing_strength",
    "missing_minutes",
    "rapm_available",
    "rapm_missing",
)
SWAPPED: Final[tuple[str, ...]] = tuple(f"{column}_diff" for column in TEAM_COLUMNS)
VARIANTS: Final[tuple[str, ...]] = ("appeared", "expected", "binary")
IDENTITY_TOLERANCE: Final[float] = 1e-9
CONTEXT_SEASON: Final[int] = 2018
"""First season of the spine the roster and lineup columns are rebuilt on (earlier games give
the test seasons' previous-game and last-appearance facts)."""
REPORT_ABSENCES: Final[str] = "report_absences"
"""Name the live rule's ruled-out players are registered under on the connection."""
ROSTER_LINEUP_COLUMNS: Final[tuple[str, ...]] = (*ROSTER_COLUMNS, *LINEUP_COLUMNS)
FULL_VARIANT: Final[str] = "binary_full"
"""The live rule applied to every input that reads who plays (the adopted model's 39)."""
SCORED: Final[tuple[str, ...]] = (*VARIANTS, FULL_VARIANT)
LADDER_HOURS: Final[tuple[float, ...]] = (24.0, 6.0, 3.0, 1.0, 0.5)
NO_REPORT: Final[str] = "no_report"
COMPARISONS: Final[tuple[tuple[str, str], ...]] = (
    ("original", "binary"),
    ("original", "expected"),
    ("binary", "expected"),
    ("original", FULL_VARIANT),
)
APPEARANCES_SQL: Final[str] = f"""
    SELECT p.player_id, p.team_id, g.game_date
    FROM bronze.nba_player_game_log AS p JOIN silver.games AS g USING (game_id)
    WHERE g.season >= {FIRST_REPORT_SEASON}
"""
REPORTS_SQL: Final[str] = """
    SELECT as_of_utc, tipoff_utc, game_date, matchup, team_id, player_id, status, reason
    FROM bronze.nba_injury_reports
"""
GAMES_SQL: Final[str] = f"""
    SELECT game_id, game_date, season, home_team_id, away_team_id
    FROM silver.games WHERE season >= {FIRST_REPORT_SEASON} ORDER BY game_date, game_id
"""


# ---------------------------------------------------------------- the report's availability
def report_probabilities(
    rotation: pd.DataFrame, latest: pd.DataFrame, season_starts: pd.Series[pd.Timestamp]
) -> pd.DataFrame:
    """Each test-season rotation row with ``status`` and the two report-based P(plays).

    ``rotation``: rotation rows with ``season`` and ``appeared``. ``expected`` comes from the
    designation rates of the report games before the season's start; ``binary`` is 0 for
    :data:`BINARY_MISSING` and 1 otherwise.
    """
    frames = []
    for season in TEST_SEASONS:
        start = pd.Timestamp(season_starts[season])
        rates = designation_rates(rotation, latest, str(start.date()))
        rows = expected_availability(rotation[rotation["season"] == season], latest, rates)
        frames.append(rows.rename(columns={"p_plays": "expected"}))
    out = pd.concat(frames, ignore_index=True)
    return out.assign(binary=(~out["status"].isin(BINARY_MISSING)).astype(float))


def weighted_team_sums(rows: pd.DataFrame, weight: str) -> pd.DataFrame:
    """Per team-game, the availability and RAPM sums with each player counted by ``weight``.

    ``rows``: rotation rows with ``value``, ``exp_min``, ``rapm_value`` (expected minutes / 48 ×
    offence + defence RAPM, 0 when unrated) and the weight column (1 = available). Like
    :func:`~src.features.player_availability.team_availability_sql`, available strength is empty
    when nobody counts as available.
    """
    p = rows[weight].astype(float)
    parts = rows[["game_id", "team_id"]].assign(
        available_strength=(rows["value"] * p).where(p > 0),
        missing_strength=rows["value"] * (1 - p),
        missing_minutes=rows["exp_min"] * (1 - p),
        rapm_available=rows["rapm_value"] * p,
        rapm_missing=rows["rapm_value"] * (1 - p),
    )
    grouped = parts.groupby(["game_id", "team_id"])
    out = grouped[list(TEAM_COLUMNS)].sum()
    out["available_strength"] = grouped["available_strength"].sum(min_count=1)
    return out.reset_index()


def game_diffs(
    sums: pd.DataFrame, games: pd.DataFrame, columns: Sequence[str] = TEAM_COLUMNS
) -> pd.DataFrame:
    """Home minus away of every team column in ``columns`` (``*_diff``), one row per game."""
    sides = [
        games[["game_id", f"{side}_team_id"]].merge(
            sums.rename(columns={"team_id": f"{side}_team_id"}),
            on=["game_id", f"{side}_team_id"],
            how="left",
            validate="one_to_one",
        )
        for side in ("home", "away")
    ]
    diffs = {
        f"{column}_diff": sides[0][column].to_numpy() - sides[1][column].to_numpy()
        for column in columns
    }
    return pd.DataFrame({"game_id": games["game_id"].to_numpy(), **diffs})


def covered_games(
    reports: pd.DataFrame, games: pd.DataFrame, hours_before: float
) -> pd.Series[bool]:
    """Whether both teams of each game had submitted a report by tip − ``hours_before``."""
    cut = reports["tipoff_utc"] - pd.Timedelta(hours=hours_before)
    known = reports[(reports["as_of_utc"] <= cut) & (reports["status"] != NOT_SUBMITTED)]
    submitted = pd.DataFrame(
        {
            "game_date": pd.to_datetime(known["game_date"], format="%m/%d/%Y"),
            "team_id": known["team_id"],
        }
    ).drop_duplicates()
    submitted = submitted[submitted["team_id"].notna()].astype({"team_id": "int64"})
    keys = games.assign(game_date=pd.to_datetime(games["game_date"]))
    both = pd.Series(True, index=games.index)
    for side in ("home", "away"):
        side_keys = keys[["game_date", f"{side}_team_id"]].rename(
            columns={f"{side}_team_id": "team_id"}
        )
        found = side_keys.merge(
            submitted.assign(found=True), on=["game_date", "team_id"], how="left"
        )
        both &= found["found"].notna().to_numpy()
    return both


# ---------------------------------------------------------------- rescoring
def swap_columns(test: pd.DataFrame, diffs: pd.DataFrame, columns: Sequence[str]) -> pd.DataFrame:
    """``test[columns]`` with every column ``diffs`` also has taken from ``diffs`` by game."""
    by_game = diffs.set_index("game_id")
    swapped = test[list(columns)].copy()
    for column in sorted(set(by_game.columns) & set(columns)):
        swapped[column] = test["game_id"].map(by_game[column]).to_numpy()
    return swapped


def rescore_season(
    chosen: win_model.Candidate,
    frame: pd.DataFrame,
    columns: Sequence[str],
    season: int,
    variants: dict[str, pd.DataFrame],
) -> pd.DataFrame:
    """One fit on the seasons before ``season`` (as walk-forward fits it), predicting its games.

    Returns one row per game of the season: ``game_id``, ``label``, ``original`` (platinum's
    inputs) and one probability column per entry of ``variants`` (game diffs to swap in).
    """
    policy = chosen.training_policy()
    seasons = frame["season"]
    in_train = policy.keeps(seasons, season)
    test = frame[seasons == season]
    x_tests = [test[list(columns)], *(swap_columns(test, d, columns) for d in variants.values())]
    probabilities = fold_probabilities(
        (
            frame.loc[in_train, list(columns)].reset_index(drop=True),
            chosen.fit_labels(frame[in_train]).reset_index(drop=True),
        ),
        pd.concat(x_tests, ignore_index=True),
        chosen.builder(),
        weights=policy.weights(seasons[in_train], season),
    )
    split = np.split(np.asarray(probabilities, dtype=float), len(x_tests))
    names = ["original", *variants]
    return pd.DataFrame(
        {
            "game_id": test["game_id"].to_numpy(),
            "game_date": test["game_date"].to_numpy(),
            "label": test[win_model.LABEL].to_numpy(),
            **dict(zip(names, split, strict=True)),
        }
    )


def brier_table(scored: pd.DataFrame) -> pd.DataFrame:
    """Brier per model and season on covered games, and each variant's change from original."""
    errors = scored.assign(
        **{
            name: (scored[name] - scored["label"]) ** 2
            for name in ("original", *SCORED)
            if name in scored
        }
    )
    covered = errors[errors["covered"]]
    table = covered.groupby(["model", "season"])[["original", *SCORED]].mean()
    table.insert(0, "games", covered.groupby(["model", "season"]).size())
    pooled = covered.groupby("model")[["original", *SCORED]].mean()
    pooled.insert(0, "games", covered.groupby("model").size())
    pooled["season"] = "2021-2025"
    table = pd.concat([table.reset_index(), pooled.reset_index()], ignore_index=True)
    for variant in SCORED:
        table[f"{variant}_change"] = table[variant] - table["original"]
    return table


def paired_table(
    scored: pd.DataFrame, comparisons: Sequence[tuple[str, str]] = COMPARISONS
) -> pd.DataFrame:
    """Each of ``comparisons`` per model on covered games: the second minus the first.

    The difference's 95% interval resamples calendar days
    (:func:`~src.modeling.calibration_metrics.paired_brier_difference`); ``seasons_lower`` counts
    the seasons where the second is lower.
    """
    rows = []
    covered = scored[scored["covered"]]
    for model, games in covered.groupby("model", sort=False):
        for base, other in (pair for pair in comparisons if pair[1] in games):
            result = paired_brier_difference(
                games["label"], games[base], games[other], games["game_date"], games["season"]
            )
            rows.append(
                {
                    "model": model,
                    "comparison": f"{other} - {base}",
                    "difference": result.mean_difference,
                    "ci_low": result.ci_low,
                    "ci_high": result.ci_high,
                    "seasons_lower": f"{result.seasons_improved}/{len(result.season_differences)}",
                }
            )
    return pd.DataFrame(rows)


def unlisted_misses(probabilities: pd.DataFrame, appearances: pd.DataFrame) -> pd.DataFrame:
    """Where the unlisted rotation players who did not appear played next.

    ``appearances``: every game-log row (``player_id``, ``team_id``, ``game_date``). Each miss is
    counted by the team of the player's next appearance: the same team, another team (traded,
    waived or signed elsewhere), or none since.
    """
    misses = probabilities[
        (probabilities["status"] == NOT_LISTED) & (probabilities["appeared"] == 0)
    ].sort_values("game_date")
    misses = misses.assign(game_date=misses["game_date"].astype("datetime64[ns]"))
    later = (
        appearances.rename(columns={"team_id": "next_team_id", "game_date": "next_date"})
        .assign(next_date=lambda f: pd.to_datetime(f["next_date"]).astype("datetime64[ns]"))
        .sort_values("next_date")
    )
    nexts = pd.merge_asof(
        misses[["game_date", "team_id", "player_id"]],
        later,
        left_on="game_date",
        right_on="next_date",
        by="player_id",
        direction="forward",
        allow_exact_matches=False,
    )
    where = np.select(
        [nexts["next_team_id"].isna(), nexts["next_team_id"] == nexts["team_id"]],
        ["no later game", "same team"],
        "another team",
    )
    counts = pd.Series(where).value_counts()
    return pd.DataFrame({"misses": counts, "share": counts / counts.sum()}).rename_axis("next")


# ---------------------------------------------------------------- loading and the gate
def load_rotation(connection: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    """Rotation rows of played games from :data:`FIRST_REPORT_SEASON` on, with ``appeared``."""
    played = game_spine_sql().split("UNION ALL")[0]
    spine = f"SELECT * FROM ({played}) WHERE season >= {FIRST_REPORT_SEASON}"
    rotation = connection.execute(rotation_rows_sql(spine)).df()
    seasons = connection.execute(
        f"SELECT game_id, season FROM silver.games WHERE season >= {FIRST_REPORT_SEASON}"
    ).df()
    rotation = rotation.merge(seasons, on="game_id", validate="many_to_one")
    rotation = rotation.assign(
        game_date=pd.to_datetime(rotation["game_date"]),
        appeared=rotation["available"].astype(int),
    )
    return rotation.sort_values(["game_id", "team_id", "player_id"]).reset_index(drop=True)


def with_rapm_values(rotation: pd.DataFrame, stints: pd.DataFrame) -> pd.DataFrame:
    """Add ``rapm_value`` (expected minutes / 48 × RAPM of the game's date, 0 when unrated)."""
    dates = sorted(rotation["game_date"].unique())
    ratings = ratings_by_date(stints, [pd.Timestamp(d) for d in dates])
    rated = ratings.assign(game_date=pd.to_datetime(ratings["game_date"]))
    rows = rotation.merge(
        rated[["game_date", "player_id", "o_rapm", "d_rapm"]],
        on=["game_date", "player_id"],
        how="left",
        validate="many_to_one",
    )
    rating = rows["o_rapm"].fillna(0.0) + rows["d_rapm"].fillna(0.0)
    return rows.assign(rapm_value=rows["exp_min"] / 48.0 * rating)


def report_absences(latest: pd.DataFrame, games: pd.DataFrame) -> pd.DataFrame:
    """The live rule's ruled-out players (:data:`BINARY_MISSING`) by ``game_id``."""
    out = latest[latest["status"].isin(BINARY_MISSING)]
    keyed = games.assign(game_date=pd.to_datetime(games["game_date"]))
    sides = [
        out.merge(
            keyed[["game_id", "game_date", f"{side}_team_id"]],
            left_on=["game_date", "team_id"],
            right_on=["game_date", f"{side}_team_id"],
        )
        for side in ("home", "away")
    ]
    rows = pd.concat(sides, ignore_index=True)[["game_id", "team_id", "player_id"]]
    return rows.drop_duplicates().reset_index(drop=True)


def roster_lineup_sums(connection: duckdb.DuckDBPyConnection, from_report: bool) -> pd.DataFrame:
    """Per team-game, the roster-detail and lineup columns (:data:`ROSTER_LINEUP_COLUMNS`).

    With ``from_report``, the test seasons' games read who plays from the registered relation
    :data:`REPORT_ABSENCES` (every rotation player not in it plays), as an upcoming game reads
    the live report; otherwise every game reads who appeared, as the gold tables do.
    """
    played = game_spine_sql().split("UNION ALL")[0]
    flag = f"played AND season < {TEST_SEASONS[0]}" if from_report else "played"
    spine = SqlText(
        f"SELECT * REPLACE ({flag} AS played) FROM ({played}) WHERE season >= {CONTEXT_SEASON}"
    )
    team_games = connection.execute(f"""
        WITH spine AS ({spine})
        SELECT game_id, home_team_id AS team_id, game_date, season FROM spine
        UNION ALL SELECT game_id, away_team_id, game_date, season FROM spine
    """).df()
    players = (
        connection.execute(player_rows_sql(spine, from_report, REPORT_ABSENCES))
        .df()
        .sort_values(["game_id", "team_id", "player_id"], kind="stable")
        .reset_index(drop=True)
    )
    roster = roster_detail_frame(players, team_games)
    lineup = connection.execute(
        lineup_metrics_sql(spine, from_report, WINDOW_GAMES, REPORT_ABSENCES)
    ).df()
    return roster[["game_id", "team_id", *ROSTER_COLUMNS]].merge(
        lineup[["game_id", "team_id", *LINEUP_COLUMNS]],
        on=["game_id", "team_id"],
        validate="one_to_one",
    )


def identity_gap(appeared: pd.DataFrame, frame: pd.DataFrame) -> float:
    """Largest |recomputed − platinum| over ``appeared``'s columns, test seasons' games."""
    test = frame[frame["season"].isin(TEST_SEASONS)]
    columns = [column for column in appeared.columns if column != "game_id"]
    mine = swap_columns(test, appeared, columns)
    gaps = (mine - test[columns]).abs()
    both_empty = mine.isna() & test[columns].isna()
    one_empty = mine.isna() ^ test[columns].isna()
    if one_empty.to_numpy().any():
        return float("inf")
    return float(gaps.where(~both_empty, 0.0).to_numpy().max())


def status_table(probabilities: pd.DataFrame) -> pd.DataFrame:
    """Per designation an hour before tip: rotation player-games and the share who appeared."""
    grouped = probabilities.groupby("status")["appeared"]
    return pd.DataFrame({"player_games": grouped.size(), "appeared": grouped.mean()}).sort_values(
        "appeared"
    )


def flattery_table(probabilities: pd.DataFrame) -> pd.DataFrame:
    """:func:`flattery` per test season, for the expected and the binary P(plays)."""
    rows = []
    for season, group in probabilities.groupby("season"):
        for variant in ("expected", "binary"):
            stats = flattery(group.assign(p_plays=group[variant]))
            rows.append({"season": season, "variant": variant, **stats.to_dict()})
    return pd.DataFrame(rows)


class Inputs(NamedTuple):
    """What every rescoring reads (:func:`load_inputs`)."""

    frame: pd.DataFrame
    allowed: list[str]
    games: pd.DataFrame
    reports: pd.DataFrame
    rotation: pd.DataFrame


def load_inputs(connection: duckdb.DuckDBPyConnection) -> Inputs:
    """Load the inputs and pass both identity gates.

    Raises:
        ValueError: If the inputs rebuilt from who appeared miss platinum's.
    """
    frame = win_model.load_training_frame(connection)
    games = connection.execute(GAMES_SQL).df()
    rotation = with_rapm_values(load_rotation(connection), connection.execute(STINTS_SQL).df())
    gates = {
        "sums": game_diffs(weighted_team_sums(rotation, "appeared"), games),
        "roster and lineup": game_diffs(
            roster_lineup_sums(connection, False), games, ROSTER_LINEUP_COLUMNS
        ),
    }
    for name, appeared in gates.items():
        gap = identity_gap(appeared, frame)
        logger.info("identity gate, %s: largest gap %.3g", name, gap)
        if not gap <= IDENTITY_TOLERANCE:
            raise ValueError(f"the {name} rebuilt from who appeared miss platinum's by {gap}")
    return Inputs(
        frame,
        win_model.allowed_columns_of(connection),
        games,
        connection.execute(REPORTS_SQL).df(),
        rotation,
    )


def live_rule_diffs(
    connection: duckdb.DuckDBPyConnection, inputs: Inputs, latest: pd.DataFrame
) -> pd.DataFrame:
    """Game diffs of every input that reads who plays, under the live rule from ``latest``."""
    connection.register(REPORT_ABSENCES, report_absences(latest, inputs.games))
    test = inputs.rotation[inputs.rotation["season"].isin(TEST_SEASONS)]
    rows = expected_availability(test, latest, pd.Series(dtype=float))
    rows = rows.assign(binary=(~rows["status"].isin(BINARY_MISSING)).astype(float))
    sums = game_diffs(weighted_team_sums(rows, "binary"), inputs.games)
    context = game_diffs(roster_lineup_sums(connection, True), inputs.games, ROSTER_LINEUP_COLUMNS)
    return sums.merge(context, on="game_id", validate="one_to_one")


def score_models(inputs: Inputs, variants: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Every model of :data:`MODELS`, every test season, one fit each, every variant.

    ``covered`` marks the games both teams had reported by the 1 h cut.
    """
    scored = []
    for name in MODELS:
        chosen = win_model.candidate(name)
        feature_set = win_model.feature_set_for(chosen, inputs.allowed)
        if feature_set is None:
            continue
        for season in TEST_SEASONS:
            logger.info("%s: season %s", name, season)
            predictions = rescore_season(
                chosen, inputs.frame, feature_set.columns, season, variants
            )
            scored.append(predictions.assign(model=name, season=season))
    results = pd.concat(scored, ignore_index=True)
    covered = covered_games(inputs.reports, inputs.games, HOURS_BEFORE).to_numpy()
    results["covered"] = results["game_id"].isin(inputs.games.loc[covered, "game_id"])
    return results


def coverage_table(inputs: Inputs, hours: Sequence[float]) -> pd.DataFrame:
    """Per test season, the share of games both teams had reported ``hours`` before tip."""
    test = inputs.games["season"].isin(TEST_SEASONS).to_numpy()
    columns = {
        f"{h:g}h": covered_games(inputs.reports, inputs.games, h).to_numpy()[test] for h in hours
    }
    table = pd.DataFrame({"season": inputs.games.loc[test, "season"].to_numpy(), **columns})
    return table.groupby("season").mean().reset_index()


def run(connection: duckdb.DuckDBPyConnection) -> dict[str, pd.DataFrame]:
    """Every table of the rescoring (see :func:`main`).

    Raises:
        ValueError: If an identity gate fails (the recomputed inputs miss platinum's).
    """
    inputs = load_inputs(connection)
    games = inputs.games
    latest = latest_before(inputs.reports, HOURS_BEFORE)
    starts = games.groupby("season")["game_date"].min().map(pd.Timestamp)
    probabilities = report_probabilities(inputs.rotation, latest, starts)
    variants = {
        variant: game_diffs(weighted_team_sums(probabilities, variant), games)
        for variant in VARIANTS
    }
    variants[FULL_VARIANT] = live_rule_diffs(connection, inputs, latest)
    results = score_models(inputs, variants)
    return {
        "brier": brier_table(results),
        "coverage": coverage_table(inputs, (HOURS_BEFORE,)),
        "statuses": status_table(probabilities).reset_index(),
        "unlisted_misses": unlisted_misses(
            probabilities, connection.execute(APPEARANCES_SQL).df()
        ).reset_index(),
        "flattery": flattery_table(probabilities),
        "paired": paired_table(results),
        "predictions": results,
    }


def run_ladder(connection: duckdb.DuckDBPyConnection) -> dict[str, pd.DataFrame]:
    """Idea 50: each rung's Brier change from who appeared (see the module docstring).

    Raises:
        ValueError: If an identity gate fails.
    """
    inputs = load_inputs(connection)
    variants: dict[str, pd.DataFrame] = {}
    latest = pd.DataFrame()
    for hours in LADDER_HOURS:
        latest = latest_before(inputs.reports, hours)
        logger.info("rung %gh: %s listings", hours, len(latest))
        variants[f"{hours:g}h"] = live_rule_diffs(connection, inputs, latest)
    variants[NO_REPORT] = live_rule_diffs(connection, inputs, latest.iloc[0:0])
    results = score_models(inputs, variants)
    rungs = [("original", name) for name in variants]
    return {
        "coverage": coverage_table(inputs, LADDER_HOURS),
        "ladder": paired_table(results, rungs),
        "predictions": results,
    }


def main(argv: list[str] | None = None) -> int:
    """Print the rescoring: coverage, designations, the report's misses and the Brier gaps."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, help="write the per-game predictions here (parquet)")
    parser.add_argument("--ladder", action="store_true", help="idea 50: the prediction ladder")
    args = parser.parse_args(argv)
    with connect(read_only=True) as connection:
        tables = run_ladder(connection) if args.ladder else run(connection)
    predictions = tables.pop("predictions")
    if args.out:
        predictions.to_parquet(args.out)
    pd.set_option("display.width", 200)
    for name, table in tables.items():
        print(f"\n== {name}")
        print(table.round(5).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
