"""Player scoring, rebounding and assist rates as a Bayesian (Gamma-Poisson) update per appearance.

Every player-stat has a per-minute rate ``lambda``. Its belief is a Gamma(a, b) distribution (the
conjugate prior of a Poisson count over ``minutes`` of exposure: ``a`` counts, ``b`` minutes of
evidence), so the posterior mean rate is ``a / b`` and its standard deviation ``sqrt(a) / b``.
After each appearance with ``y`` counted in ``t`` minutes::

    a <- retention * a + (1 - retention) * a0 + y
    b <- retention * b + (1 - retention) * b0 + t

``(a0, b0)`` is the prior: the league's per-minute rate for the player's height bucket in the
*previous* season (the season's first uses its own, and 2010-11 is never scored), worth
``prior_minutes`` minutes. ``retention`` below 1 forgets old games, but the prior keeps pulling the
belief toward the league rate, so a player with few minutes stays near his bucket. Between seasons
the belief moves toward the new season's prior by ``1 - season_carry``.

A game reads the belief *before* its own result (the state after the player's latest earlier
appearance), and an upcoming game updates nothing, as for Elo (README §4). The recursion is
vectorised over players by appearance rank (each player is independent).

``gold.player_bayes_rates``  one row per ``gold.player_game_features`` row (played and upcoming):
``bayes_{pts,reb,ast,pra}_rate`` (posterior mean per minute), ``bayes_{...}_sd`` (posterior
standard deviation) and ``bayes_evidence_min`` (the minutes of evidence ``b``). PRA's rate is the
sum of the three and its standard deviation assumes they are independent.

CLI
---
    python -m src.features.player_bayes          # build gold.player_bayes_rates
    python -m src.features.player_bayes --tune   # parameter sweep on seasons <= 2018, no writes
"""

from __future__ import annotations

import argparse
import itertools
import sys
from typing import Final

import duckdb
import numpy as np
import numpy.typing as npt
import pandas as pd
from pydantic import BaseModel, ConfigDict

from src.core.config import get_logger
from src.features.player_game_features import appearances_sql
from src.features.position_allowed import BUCKETS, bucket_sql
from src.warehouse.warehouse import connect
from src.warehouse.warehouse_meta import (
    QualityRule,
    TableBuild,
    atomic_build,
    enforce_quality_rules,
    materialize_frame,
    range_rule,
)

logger = get_logger(__name__)

FloatArray = npt.NDArray[np.float64]
IntArray = npt.NDArray[np.int64]

SOURCES: Final[tuple[str, ...]] = (
    "src/features/player_bayes.py",
    "src/features/player_game_features.py",
    "src/features/position_allowed.py",
    "src/warehouse/warehouse.py",
)
BUILDER_COMMAND: Final[str] = "python -m src.features.player_bayes"
TABLE: Final[str] = "gold.player_bayes_rates"
STATS: Final[tuple[str, ...]] = ("pts", "reb", "ast")
FIRST_SCORED_SEASON: Final[int] = 2011
LAST_TUNING_SEASON: Final[int] = 2018
"""Parameters are tuned on seasons up to here; later seasons stay out of every choice."""
MIN_PRIOR_APPEARANCES: Final[int] = 5
"""Tuning scores only appearances with at least this many earlier ones (the props' population)."""
DEFAULT_BUCKET: Final[int] = 1
"""Players with no height on file take the middle bucket's prior."""
BAYES_COLUMNS: Final[tuple[str, ...]] = (
    *(f"bayes_{stat}_rate" for stat in (*STATS, "pra")),
    *(f"bayes_{stat}_sd" for stat in (*STATS, "pra")),
    "bayes_evidence_min",
)
"""The Gamma-Poisson columns."""
HALF_LIVES: Final[tuple[int, ...]] = (3, 7, 15)
"""Half-lives, in appearances, of the exponentially weighted minutes."""
EWM_COLUMNS: Final[tuple[str, ...]] = tuple(f"ewm_min_{half_life}" for half_life in HALF_LIVES)
H2H_SHRINK_MINUTES: Final[float] = 150.0
"""Minutes of the player's own rate that a head-to-head rate is shrunk toward (fixed in advance)."""
H2H_COLUMNS: Final[tuple[str, ...]] = (
    "h2h_minutes",
    *(f"h2h_{stat}_ratio" for stat in (*STATS, "pra")),
)
TABLE_COLUMNS: Final[tuple[str, ...]] = (*BAYES_COLUMNS, *EWM_COLUMNS, *H2H_COLUMNS)
"""Every feature column of the table (the keys are ``game_id`` and ``player_id``)."""


class BayesSettings(BaseModel):
    """The belief's prior weight, forgetting and between-season carry-over."""

    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")

    prior_minutes: float = 25.0
    """Minutes of evidence the league-rate prior is worth."""
    retention: float = 0.97
    """Share of the belief kept after each appearance (1: nothing is forgotten)."""
    season_carry: float = 0.5
    """Share of the belief kept into a new season (the rest returns to the new prior)."""


BAYES: Final[BayesSettings] = BayesSettings()
"""The settings in use (chosen 2026-11-02 with ``--tune``, relative Poisson deviance on 2011-2018).

Relative to the league prior alone the chosen setting scores 0.7530. The surface is flat in the
prior (25 and 50 minutes differ by 0.00004) and nearly so in the carry (0.25: 0.7534); forgetting
matters most: retention 0.97 (an effective memory of about 33 appearances) beat 0.985 and 1.0."""

TUNING_GRID: Final[dict[str, tuple[float, ...]]] = {
    "prior_minutes": (25.0, 50.0, 100.0),
    "retention": (0.93, 0.95, 0.97, 0.985),
    "season_carry": (0.25, 0.5, 0.75),
}
"""The ``--tune`` sweep (36 settings). Round 1 (fixed in advance: prior 100/250/500 minutes,
retention 0.97-1.0, carry 0.5-0.9) put its best setting (relative deviance 0.7559) on the lower
edge of all three axes, so round 2 moved the grid down; both rounds read 2011-2018 only."""


def input_sql() -> str:
    """Every ``gold.player_game_features`` row with the box score of the games he played."""
    return f"""
        SELECT f.game_id, f.player_id, f.opponent_team_id, f.game_date, f.season, f.played,
               {bucket_sql("f.height_inches")} AS bucket,
               a.minutes, a.pts, a.reb, a.ast
        FROM gold.player_game_features AS f
        LEFT JOIN ({appearances_sql()}) AS a
               ON a.game_id = f.game_id AND a.player_id = f.player_id
        ORDER BY f.player_id, f.game_date, f.game_id
    """


def league_rates(rows: pd.DataFrame, seasons: IntArray) -> FloatArray:
    """Per-minute rate of each stat by season and bucket (shape ``seasons x buckets x stats``).

    A (season, bucket) with no minutes takes the all-bucket rate of its season.
    """
    played = rows["played"].to_numpy(dtype=bool)
    season_index = np.searchsorted(seasons, rows["season"].to_numpy())[played]
    bucket = rows["bucket"].fillna(DEFAULT_BUCKET).to_numpy(dtype=np.int64)[played]
    counts = np.zeros((len(seasons), len(BUCKETS), len(STATS)))
    minutes = np.zeros((len(seasons), len(BUCKETS)))
    for position, stat in enumerate(STATS):
        np.add.at(counts[:, :, position], (season_index, bucket), rows[stat].to_numpy()[played])
    np.add.at(minutes, (season_index, bucket), rows["minutes"].to_numpy()[played])
    overall = counts.sum(axis=1) / np.maximum(minutes.sum(axis=1), 1e-9)[:, None]
    with np.errstate(invalid="ignore", divide="ignore"):
        rates = counts / minutes[:, :, None]
    return np.where(minutes[:, :, None] > 0, rates, overall[:, None, :])


def prior_rates(rows: pd.DataFrame) -> FloatArray:
    """Each row's league prior rate per minute (``rows x stats``): its bucket, previous season."""
    seasons = np.unique(rows["season"].to_numpy())
    season_index = np.searchsorted(seasons, rows["season"].to_numpy()).astype(np.int64)
    bucket = rows["bucket"].fillna(DEFAULT_BUCKET).to_numpy(dtype=np.int64)
    rates = league_rates(rows, seasons)
    return np.asarray(rates[np.maximum(season_index - 1, 0), bucket], dtype=float)


def _ranks(player: IntArray) -> list[IntArray]:
    """Row positions grouped by each player's appearance rank (rows must be sorted by player)."""
    starts = np.r_[0, np.flatnonzero(np.diff(player)) + 1]
    sizes = np.diff(np.r_[starts, len(player)])
    rank = np.arange(len(player)) - np.repeat(starts, sizes)
    order = np.argsort(rank, kind="stable")
    boundaries = np.cumsum(np.bincount(rank))[:-1]
    return np.split(order, boundaries)


def bayes_rates(rows: pd.DataFrame, settings: BayesSettings = BAYES) -> pd.DataFrame:
    """The :data:`BAYES_COLUMNS` for every row, read before the row's own result.

    ``rows`` must be sorted by ``player_id``, ``game_date`` and carry ``player_id``, ``season``,
    ``bucket`` (NULL allowed), ``played``, ``minutes``, ``pts``, ``reb`` and ``ast`` (the last
    four NULL for an upcoming game).
    """
    seasons = np.unique(rows["season"].to_numpy())
    season_index = np.searchsorted(seasons, rows["season"].to_numpy()).astype(np.int64)
    prior_counts = prior_rates(rows) * settings.prior_minutes
    player = pd.factorize(rows["player_id"])[0].astype(np.int64)
    played = rows["played"].to_numpy(dtype=bool)
    observed = np.nan_to_num(rows[[*STATS]].to_numpy(dtype=float))
    minutes = np.nan_to_num(rows["minutes"].to_numpy(dtype=float))
    counts_state = np.zeros((player.max() + 1, len(STATS)))
    minutes_state = np.zeros(player.max() + 1)
    last_season = np.full(player.max() + 1, -1, dtype=np.int64)
    shape = np.empty((len(rows), len(STATS)))
    evidence = np.empty(len(rows))
    m, keep, carry = settings.prior_minutes, settings.retention, settings.season_carry
    for index in _ranks(player):
        who, season = player[index], season_index[index]
        fresh = last_season[who] < 0
        counts_state[who[fresh]] = prior_counts[index][fresh]
        minutes_state[who[fresh]] = m
        moved = ~fresh & (last_season[who] != season)
        counts_state[who[moved]] = (
            carry * counts_state[who[moved]] + (1 - carry) * prior_counts[index][moved]
        )
        minutes_state[who[moved]] = carry * minutes_state[who[moved]] + (1 - carry) * m
        last_season[who] = season
        shape[index], evidence[index] = counts_state[who], minutes_state[who]
        seen = played[index]
        who_seen = who[seen]
        counts_state[who_seen] = (
            keep * counts_state[who_seen]
            + (1 - keep) * prior_counts[index][seen]
            + observed[index][seen]
        )
        minutes_state[who_seen] = (
            keep * minutes_state[who_seen] + (1 - keep) * m + minutes[index][seen]
        )
    return _columns(shape, evidence)


def _columns(shape: FloatArray, evidence: FloatArray) -> pd.DataFrame:
    """The posterior mean and standard deviation per minute, for each stat and for PRA."""
    rate = shape / evidence[:, None]
    sd = np.sqrt(shape) / evidence[:, None]
    frame: dict[str, FloatArray] = {}
    for position, stat in enumerate(STATS):
        frame[f"bayes_{stat}_rate"], frame[f"bayes_{stat}_sd"] = rate[:, position], sd[:, position]
    frame["bayes_pra_rate"] = rate.sum(axis=1)
    frame["bayes_pra_sd"] = np.sqrt((sd**2).sum(axis=1))
    frame["bayes_evidence_min"] = evidence
    return pd.DataFrame(frame)[list(BAYES_COLUMNS)]


def ewm_minutes(rows: pd.DataFrame) -> pd.DataFrame:
    """Each player's exponentially weighted minutes before the row (NaN before his first game).

    The weights halve every :data:`HALF_LIVES` appearances; the first appearance seeds the average.
    """
    player = pd.factorize(rows["player_id"])[0].astype(np.int64)
    played = rows["played"].to_numpy(dtype=bool)
    minutes = np.nan_to_num(rows["minutes"].to_numpy(dtype=float))
    retain = 0.5 ** (1 / np.array(HALF_LIVES, dtype=float))
    state = np.full((player.max() + 1, len(HALF_LIVES)), np.nan)
    output = np.empty((len(rows), len(HALF_LIVES)))
    for index in _ranks(player):
        who = player[index]
        output[index] = state[who]
        seen = played[index]
        current, new = state[who[seen]], minutes[index][seen][:, None]
        state[who[seen]] = np.where(np.isnan(current), new, retain * current + (1 - retain) * new)
    return pd.DataFrame(output, columns=list(EWM_COLUMNS), index=rows.index)


def head_to_head(rows: pd.DataFrame, rated: pd.DataFrame) -> pd.DataFrame:
    """The player's rate against this opponent in earlier games, relative to his own rate.

    ``h2h_<stat>_ratio`` is ``(S + K r) / (M + K) / r``: his counts ``S`` and minutes ``M`` against
    the opponent so far, shrunk toward his belief ``r`` (the Gamma-Poisson rate before the game)
    by ``K`` = :data:`H2H_SHRINK_MINUTES` minutes. 1 means no history against this opponent.
    """
    parts = {"minutes": rows["minutes"].fillna(0.0).to_numpy(dtype=float)}
    for stat in STATS:
        parts[stat] = rows[stat].fillna(0.0).to_numpy(dtype=float)
    parts["pra"] = parts["pts"] + parts["reb"] + parts["ast"]
    frame = pd.DataFrame(parts, index=rows.index)
    keys = [rows["player_id"], rows["opponent_team_id"]]
    earlier = frame.groupby(keys, sort=False).cumsum() - frame
    output = {"h2h_minutes": earlier["minutes"]}
    for stat in (*STATS, "pra"):
        rate = rated[f"bayes_{stat}_rate"].to_numpy()
        pooled = (earlier[stat] + H2H_SHRINK_MINUTES * rate) / (
            earlier["minutes"] + H2H_SHRINK_MINUTES
        )
        output[f"h2h_{stat}_ratio"] = pooled / rate
    return pd.DataFrame(output, index=rows.index)[list(H2H_COLUMNS)]


def player_bayes_frame(rows: pd.DataFrame, settings: BayesSettings = BAYES) -> pd.DataFrame:
    """``gold.player_bayes_rates`` rows: ``game_id``, ``player_id`` and the :data:`TABLE_COLUMNS`."""
    rated = bayes_rates(rows, settings)
    rated.index = rows.index
    keys = rows[["game_id", "player_id"]]
    return pd.concat([keys, rated, ewm_minutes(rows), head_to_head(rows, rated)], axis=1)


def load_rows(connection: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    """The builder's input rows (played and upcoming), in player order."""
    return connection.execute(input_sql()).df()


@atomic_build
def build_player_bayes(connection: duckdb.DuckDBPyConnection) -> int:
    """Create ``gold.player_bayes_rates``, record it and run its quality gates."""
    rows = load_rows(connection)
    frame = player_bayes_frame(rows).sort_values(["game_id", "player_id"], ignore_index=True)
    build = TableBuild(
        table=TABLE,
        layer="gold",
        sources=SOURCES,
        depends_on=("gold.player_game_features",),
        builder=BUILDER_COMMAND,
    )
    written = materialize_frame(connection, build, frame)
    enforce_quality_rules(connection, TABLE, quality_rules(frame, len(rows)))
    return written


def quality_rules(frame: pd.DataFrame, source_rows: int) -> list[QualityRule]:
    """One row per player-game, finite positive rates, plausible league-wide means."""
    rates = frame[[f"bayes_{stat}_rate" for stat in STATS]]
    return [
        QualityRule(
            check_name="one_row_per_player_game",
            passed=len(frame) == source_rows
            and not frame.duplicated(["game_id", "player_id"]).any(),
            detail=f"{len(frame)} rows for {source_rows} player-games",
        ),
        QualityRule(
            check_name="rates_finite_and_positive",
            passed=bool(np.isfinite(rates.to_numpy()).all() and (rates.to_numpy() > 0).all()),
            detail="bayes_{pts,reb,ast}_rate",
        ),
        range_rule("mean_points_per_minute", float(frame["bayes_pts_rate"].mean()), 0.25, 0.6),
        range_rule("mean_rebounds_per_minute", float(frame["bayes_reb_rate"].mean()), 0.1, 0.3),
        range_rule("mean_assists_per_minute", float(frame["bayes_ast_rate"].mean()), 0.05, 0.25),
        range_rule("mean_ewm_minutes_7", float(frame["ewm_min_7"].mean()), 10.0, 40.0),
        QualityRule(
            check_name="head_to_head_ratios_finite_and_positive",
            passed=bool(
                np.isfinite(frame[list(H2H_COLUMNS[1:])].to_numpy()).all()
                and (frame[list(H2H_COLUMNS[1:])].to_numpy() > 0).all()
            ),
            detail="h2h_{pts,reb,ast,pra}_ratio",
        ),
    ]


# ---------------------------------------------------------------------------
# Tuning
# ---------------------------------------------------------------------------
def _deviance(count: FloatArray, mean: FloatArray) -> float:
    """Mean Poisson deviance of ``count`` against ``mean``."""
    with np.errstate(divide="ignore", invalid="ignore"):
        log_term = np.where(count > 0, count * np.log(count / mean), 0.0)
    return float(np.mean(2 * (log_term - (count - mean))))


def tuning_score(rows: pd.DataFrame, settings: BayesSettings) -> float:
    """Relative Poisson deviance on 2011-2018 appearances (lower is better).

    Each stat's deviance of ``rate x actual minutes`` is divided by the deviance of the league
    prior's rate alone, then averaged over the three stats. Actual minutes isolate the rate (the
    expected-minutes model is separate); this is a tuning measure, not a prop score.
    """
    rated = bayes_rates(rows, settings)
    history = rows.groupby("player_id").cumcount().to_numpy()
    scored = (
        rows["played"].to_numpy(dtype=bool)
        & rows["season"].between(FIRST_SCORED_SEASON, LAST_TUNING_SEASON).to_numpy()
        & (history >= MIN_PRIOR_APPEARANCES)
    )
    minutes = rows["minutes"].to_numpy(dtype=float)[scored]
    prior = prior_rates(rows)[scored]
    relative = []
    for position, stat in enumerate(STATS):
        count = rows[stat].to_numpy(dtype=float)[scored]
        model = rated[f"bayes_{stat}_rate"].to_numpy()[scored] * minutes
        flat = prior[:, position] * minutes
        relative.append(_deviance(count, model) / _deviance(count, flat))
    return float(np.mean(relative))


def tune_bayes(rows: pd.DataFrame) -> pd.DataFrame:
    """Relative deviance of every :data:`TUNING_GRID` setting, best first."""
    names = list(TUNING_GRID)
    results = []
    for values in itertools.product(*TUNING_GRID.values()):
        settings = BayesSettings(**dict(zip(names, values, strict=True)))
        results.append({**settings.model_dump(), "relative_deviance": tuning_score(rows, settings)})
    return pd.DataFrame(results).sort_values("relative_deviance").reset_index(drop=True)


def main(argv: list[str] | None = None) -> int:
    """Build ``gold.player_bayes_rates``, or ``--tune`` the settings (read-only)."""
    parser = argparse.ArgumentParser(description="Build or tune gold.player_bayes_rates")
    parser.add_argument("--tune", action="store_true", help="sweep settings on seasons <= 2018")
    arguments = parser.parse_args(argv)
    if arguments.tune:
        with connect(read_only=True) as connection:
            rows = load_rows(connection)
        print(tune_bayes(rows).round(5).head(15).to_string())
        return 0
    with connect() as connection:
        written = build_player_bayes(connection)
    print(f"{TABLE}: {written:,} player-games")
    return 0


if __name__ == "__main__":
    sys.exit(main())
