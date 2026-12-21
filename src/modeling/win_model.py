"""The home-win model: pre-registered candidates, chosen on early seasons, confirmed on later ones.

The protocol is the Baseball Model's:

1. Every candidate is listed in :data:`CANDIDATES` before any is scored.
2. ``--choose`` scores each one walk-forward on the selection seasons
   (:data:`SELECTION_SEASONS`, 2012-13 to 2018-19): every test season is predicted by a model fit
   on every earlier season (from 2011-12; 2010-11 is Elo's burn-in). The lowest Brier is chosen.
3. ``--confirm`` scores the chosen model on the confirmation seasons
   (:data:`CONFIRMATION_SEASONS`, 2019-20 to 2025-26), which informed no choice, against Elo
   alone, game by game (:func:`paired_brier_difference`, bootstrap by date). The adoption rule:
   the interval of the difference excludes zero, or nearly every season improves by at least
   0.0003.
4. ``--record`` saves the adopted model's full walk-forward run to ``meta.model_runs``.

Every game of a test season is scored: regular season, play-in and playoffs. Every input is
checked against the pre-tip-off allowlist (``meta.feature_columns``) before anything is fit.

CLI
---
    python -m src.modeling.win_model --choose     # score every candidate on 2012-2018
    python -m src.modeling.win_model --confirm    # adopted model vs Elo on 2019-2025
    python -m src.modeling.win_model --record     # save the adopted model's walk-forward run
    python -m src.modeling.win_model --compare NAME   # a candidate vs the adopted model, both sets
    python -m src.modeling.win_model --compare NAME --against OTHER   # ... vs another candidate
    python -m src.modeling.win_model --choose --only "all columns"   # just the matching candidates
"""

from __future__ import annotations

import argparse
import hashlib
import sys
from collections.abc import Sequence
from datetime import date
from pathlib import Path
from typing import Final, Literal

import duckdb
import pandas as pd
from joblib import Parallel, delayed
from pydantic import BaseModel, ConfigDict, model_validator

from src.core.config import get_logger, get_settings
from src.features.feature_sets import (
    ALL_COLUMNS_ERA_SET,
    ALL_COLUMNS_LINEUP10_SET,
    ALL_COLUMNS_SET,
    FAMILY_COLUMNS,
    RESEARCH_FAMILIES,
    FeatureSet,
    FeatureSetName,
    build_feature_set,
    load_allowed_feature_columns,
)
from src.modeling.calibration_metrics import PairedBrierComparison, paired_brier_difference
from src.modeling.model_runs import record_run
from src.modeling.run_models import (
    EstimatorBuilder,
    TrainingPolicy,
    WeightedLogisticBuilder,
    lightgbm_builder,
    logistic_builder,
    margin_ridge_builder,
    score,
    walk_forward_predictions,
)
from src.nba.stats_api import season_on
from src.warehouse.warehouse import connect
from src.warehouse.warehouse_meta import source_fingerprint

logger = get_logger(__name__)

FAMILY_BASELINE: Final[str] = "availability C=0.1"
"""The model the feature-family experiments build on and are compared with: the model adopted
2026-10-26, before the all-columns model was adopted (README §7). Not ``ADOPTED_MODEL``."""
FAMILY_INVERSE_REGULARIZATION: Final[tuple[float, ...]] = (0.01, 0.1, 1.0)
STINT_BATCH_FAMILIES: Final[tuple[str, ...]] = (
    "rapm_box", "rapm_luck", "garbage_net", "xefg", "lineup_avail", "officials",
)  # fmt: skip
"""The stint and play-by-play batch's families (200-ideas 28, 27, 61, 63, 65, 69)."""
AVAILABILITY_BATCH_FAMILIES: Final[tuple[str, ...]] = ("replacement_missing", "projected_minutes")
"""The availability batch's families (200-ideas 34, 35). Registered 2026-12-04 with a rule: a family
that meets the adoption rule counts only after it is also rescored on 2021-2025 with the injury
report's live rule (:mod:`src.analysis.injury_rescoring`)."""
EXTRA_INVERSE_REGULARIZATION: Final[tuple[float, ...]] = (0.0001, 0.0003, 0.001, 0.003, 0.03, 0.3)
"""A finer ``C`` grid around the three tracked models, registered 2026-11-04 before it was scored."""
FIRST_TRAINING_SEASON: Final[int] = 2011
"""2010-11 is Elo's burn-in (every team starts at the mean), so it is never trained on."""
SELECTION_SEASONS: Final[tuple[int, ...]] = tuple(range(2012, 2019))
"""Test seasons that choose the model: 2012-13 to 2018-19."""
CONFIRMATION_SEASONS: Final[tuple[int, ...]] = tuple(range(2019, 2026))
"""Test seasons that confirm it and informed no choice: 2019-20 to 2025-26."""
CURRENT_SEASON: Final[int] = season_on(date.today())
"""The season in progress (by today's date): reported, never part of a choice."""
REPORTED_SEASONS: Final[tuple[int, ...]] = tuple(
    range(CONFIRMATION_SEASONS[-1] + 1, CURRENT_SEASON + 1)
)
"""Seasons after the confirmation set, up to the one in progress: reported, never part of a choice."""
CACHE_SUBDIRECTORY: Final[Path] = Path("models") / "win"
"""Saved walk-forward runs, under the project's ``data`` directory (as the prop models')."""
CACHE_SOURCES: Final[tuple[str, ...]] = ("src/modeling/run_models.py", "src/modeling/win_bayes.py")
"""The code that fits a candidate: a saved run is reused only while these files are unchanged."""
LABEL: Final[str] = "home_win"

ModelKind = Literal["elo", "logistic", "lightgbm", "bayes_logistic", "margin_ridge"]
MARGIN_COLUMNS: Final[tuple[str, str]] = ("home_score", "away_score")
"""What a ``margin_ridge`` candidate is fit on (the home margin), read from the training rows."""


class Candidate(BaseModel):
    """One pre-registered model: its inputs and how it is fit."""

    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")

    name: str
    kind: ModelKind
    feature_set: FeatureSetName | None = None
    """``None`` only for Elo alone, which is not fit."""
    inverse_regularization: float = 1.0
    """``C`` of the logistic regression (logistic candidates only)."""
    ridge_alpha: float = 1.0
    """``alpha`` of the margin ridge (``margin_ridge`` candidates only)."""
    policy: TrainingPolicy | None = None
    """Which earlier seasons each fold trains on and their weights (``None``: all, equally)."""

    @model_validator(mode="after")
    def _weights_need_a_weighted_fit(self) -> Candidate:
        if self.policy and self.policy.half_life_seasons is not None and self.kind != "logistic":
            raise ValueError("a half-life needs a logistic candidate")
        return self

    def training_policy(self) -> TrainingPolicy:
        """:attr:`policy`, or the default that trains on every earlier season equally."""
        return self.policy or TrainingPolicy()

    def fit_labels(self, rows: pd.DataFrame) -> pd.Series[int]:
        """What the candidate is fit on: the home margin for a margin model, else the home win."""
        if self.kind == "margin_ridge":
            home, away = MARGIN_COLUMNS
            margins: pd.Series[int] = (rows[home] - rows[away]).astype(int)
            return margins
        labels: pd.Series[int] = rows[LABEL]
        return labels

    def builder(self) -> EstimatorBuilder:
        """The estimator builder walk-forward fits.

        Raises:
            ValueError: For Elo alone, which has no builder.
        """
        if self.kind == "logistic" and self.policy and self.policy.half_life_seasons is not None:
            return WeightedLogisticBuilder(self.inverse_regularization)
        if self.kind == "logistic":
            return logistic_builder(self.inverse_regularization)
        if self.kind == "margin_ridge":
            return margin_ridge_builder(self.ridge_alpha)
        if self.kind == "lightgbm":
            return lightgbm_builder()
        if self.kind == "bayes_logistic":
            from src.modeling.win_bayes import hierarchical_logit_builder  # deferred: PyMC

            return hierarchical_logit_builder()
        raise ValueError("Elo alone is read from the table, not fit")


BATCH_BASES: Final[dict[str, tuple[FeatureSetName, float]]] = {
    "all columns C=0.01": (ALL_COLUMNS_SET, 0.01),
    "availability C=0.1": ("availability", 0.1),
}
"""The two models each first-batch idea is tried on: the model adopted then and the family baseline,
with their inputs and ``C``. A batch candidate is named ``<base> <idea>`` and judged against its
base."""
HALF_LIVES: Final[tuple[float, ...]] = (2.0, 4.0, 8.0)
"""Idea 90: training rows weighted by ``0.5 ** (age in seasons / half-life)``."""
WINDOWS: Final[tuple[int, ...]] = (3, 5)
"""Idea 91: train on the last N seasons only."""
SHORT_SEASONS: Final[tuple[int, ...]] = (2019, 2020)
"""Idea 106: the bubble season and the 72-game season with few fans, never trained on."""
RIDGE_ALPHAS: Final[tuple[float, ...]] = (1.0, 30.0, 1000.0)
"""Idea 86: ``alpha`` of the margin ridge (inputs standardised, about 10,000-17,000 rows)."""


def _logistic(
    name: str, feature_set: FeatureSetName, c: float, policy: TrainingPolicy | None = None
) -> Candidate:
    return Candidate(
        name=name, kind="logistic", feature_set=feature_set, inverse_regularization=c, policy=policy
    )


def _first_batch() -> tuple[Candidate, ...]:
    """Ideas 86, 90, 91, 100, 106 and 118 on :data:`BATCH_BASES`."""
    batch: list[Candidate] = []
    for base, (feature_set, c) in BATCH_BASES.items():
        batch += [
            _logistic(
                f"{base} half-life {h:g}", feature_set, c, TrainingPolicy(half_life_seasons=h)
            )
            for h in HALF_LIVES
        ]
        batch += [
            _logistic(f"{base} window {n}", feature_set, c, TrainingPolicy(window_seasons=n))
            for n in WINDOWS
        ]
        batch.append(
            _logistic(
                f"{base} without 2019-2020",
                feature_set,
                c,
                TrainingPolicy(excluded_seasons=SHORT_SEASONS),
            )
        )
        batch += [
            Candidate(
                name=f"{base} margin ridge alpha={a:g}",
                kind="margin_ridge",
                feature_set=feature_set,
                ridge_alpha=a,
            )
            for a in RIDGE_ALPHAS
        ]
        batch.append(_logistic(f"{base} +home_trend", f"{feature_set}+home_trend", c))
    era_base, (_, era_c) = next(iter(BATCH_BASES.items()))
    batch.append(_logistic(f"{era_base} era", ALL_COLUMNS_ERA_SET, era_c))
    return tuple(batch)


FIRST_BATCH_CANDIDATES: Final[tuple[Candidate, ...]] = _first_batch()
"""Registered 2026-11-16 before any was scored. Idea 118 (era z-scores) applies only to
``all columns C=0.01``: the family baseline has none of the era-drifting level inputs."""

CANDIDATES: Final[tuple[Candidate, ...]] = (
    Candidate(name="elo", kind="elo"),
    Candidate(name="elo recalibrated", kind="logistic", feature_set="elo_only"),
    *(
        Candidate(
            name=f"{feature_set} C={c}",
            kind="logistic",
            feature_set=feature_set,
            inverse_regularization=c,
        )
        for feature_set in ("compact", "four_factors")
        for c in (0.01, 0.1, 1.0)
    ),
    Candidate(name="lightgbm full", kind="lightgbm", feature_set="full"),
    # player availability (gold.team_availability), registered 2026-10-26 before it was scored
    *(
        Candidate(
            name=f"availability C={c}",
            kind="logistic",
            feature_set="availability",
            inverse_regularization=c,
        )
        for c in (0.01, 0.1, 1.0)
    ),
    Candidate(
        name="missing_only C=0.1",
        kind="logistic",
        feature_set="missing_only",
        inverse_regularization=0.1,
    ),
    # the feature families on top of the adopted availability model, each registered before it
    # was scored: the research report's 12 on 2026-10-26, then lineup14 (2026-10-26)
    # (src.modeling.model_experiments runs them)
    *(
        Candidate(
            name=f"availability+{family} C={c}",
            kind="logistic",
            feature_set=f"availability+{family}",
            inverse_regularization=c,
        )
        for family in FAMILY_COLUMNS
        for c in FAMILY_INVERSE_REGULARIZATION
    ),
    # lineup14 in place of the availability inputs (both describe tonight's lineup), registered
    # 2026-10-26 before it was scored
    *(
        Candidate(
            name=f"compact+lineup14 C={c}",
            kind="logistic",
            feature_set="compact+lineup14",
            inverse_regularization=c,
        )
        for c in FAMILY_INVERSE_REGULARIZATION
    ),
    # every column in the research plan (the adopted inputs and all 13 families), registered
    # 2026-10-26 before it was scored
    *(
        Candidate(
            name=f"all columns C={c}",
            kind="logistic",
            feature_set=ALL_COLUMNS_SET,
            inverse_regularization=c,
        )
        for c in FAMILY_INVERSE_REGULARIZATION
    ),
    # the same with the lineup family over 10 games instead of 14, registered 2026-11-01 before it
    # was scored
    *(
        Candidate(
            name=f"all columns lineup10 C={c}",
            kind="logistic",
            feature_set=ALL_COLUMNS_LINEUP10_SET,
            inverse_regularization=c,
        )
        for c in FAMILY_INVERSE_REGULARIZATION
    ),
    # finer C grid for the three tracked models, registered 2026-11-04 before it was scored
    *(
        Candidate(
            name=f"{label} C={c}",
            kind="logistic",
            feature_set=feature_set,
            inverse_regularization=c,
        )
        for label, feature_set in (
            ("availability", "availability"),
            ("availability+lineup14", "availability+lineup14"),
            ("all columns", ALL_COLUMNS_SET),
        )
        for c in EXTRA_INVERSE_REGULARIZATION
    ),
    # the Kalman filter on the scoring margin (gold.game_kalman), registered 2026-11-02 before it
    # was scored: alone, in place of Elo in the adopted model, and added to it
    Candidate(name="kalman recalibrated", kind="logistic", feature_set="kalman_only"),
    *(
        Candidate(
            name=f"availability kalman-for-elo C={c}",
            kind="logistic",
            feature_set="availability_kalman",
            inverse_regularization=c,
        )
        for c in FAMILY_INVERSE_REGULARIZATION
    ),
    *(
        Candidate(
            name=f"availability+kalman C={c}",
            kind="logistic",
            feature_set="availability+kalman",
            inverse_regularization=c,
        )
        for c in FAMILY_INVERSE_REGULARIZATION
    ),
    # the hierarchical Bayesian logistic regression (src.modeling.win_bayes), registered 2026-11-02
    # before it was scored: the adopted inputs, with the Kalman family, and every column
    Candidate(name="bayes availability", kind="bayes_logistic", feature_set="availability"),
    Candidate(
        name="bayes availability+kalman", kind="bayes_logistic", feature_set="availability+kalman"
    ),
    Candidate(name="bayes all columns", kind="bayes_logistic", feature_set=ALL_COLUMNS_SET),
    Candidate(
        name="lightgbm availability+all families",
        kind="lightgbm",
        feature_set="availability+" + "+".join(RESEARCH_FAMILIES),
    ),
    # the 200-ideas report's first batch (data/research/reports), registered 2026-11-16 before
    # any was scored, each on the adopted model and on the family baseline (BATCH_BASES)
    *FIRST_BATCH_CANDIDATES,
    # stint RAPM behind tonight's rotation (gold.team_rapm; 200-ideas 26, 29, 45, 80), registered
    # 2026-12-04 before any was scored: added to the family baseline, split into offence and
    # defence, in place of the Game Score availability inputs, and added to the adopted model
    *(
        Candidate(
            name=f"{label} C={c}",
            kind="logistic",
            feature_set=feature_set,
            inverse_regularization=c,
        )
        for label, feature_set in (
            ("availability+rapm", "availability+rapm"),
            ("availability+rapm_split", "availability+rapm_split"),
            ("compact+rapm", "compact+rapm"),
        )
        for c in FAMILY_INVERSE_REGULARIZATION
    ),
    Candidate(
        name="all columns+rapm C=0.01",
        kind="logistic",
        feature_set=f"{ALL_COLUMNS_SET}+rapm",
        inverse_regularization=0.01,
    ),
    # the stint and play-by-play batch (200-ideas 27, 28, 61, 63, 65, 69), registered
    # 2026-12-04 before any was scored, each family added to the family baseline
    *(
        Candidate(
            name=f"availability+{family} C={c}",
            kind="logistic",
            feature_set=f"availability+{family}",
            inverse_regularization=c,
        )
        for family in STINT_BATCH_FAMILIES
        for c in FAMILY_INVERSE_REGULARIZATION
    ),
    # 2026-12-04 before either was scored (the availability batch, ideas 34 and 35)
    *(
        Candidate(
            name=f"availability+{family} C={c}",
            kind="logistic",
            feature_set=f"availability+{family}",
            inverse_regularization=c,
        )
        for family in AVAILABILITY_BATCH_FAMILIES
        for c in FAMILY_INVERSE_REGULARIZATION
    ),
    # 2026-12-07 before either was scored: the two RAPM variants that met the rule against the
    # family baseline, added to the adopted model's inputs at its C
    *(
        Candidate(
            name=f"all columns+{family} C=0.01",
            kind="logistic",
            feature_set=f"{ALL_COLUMNS_SET}+{family}",
            inverse_regularization=0.01,
        )
        for family in ("rapm_box", "rapm_luck")
    ),
)
"""The first nine were registered 2026-10-26 before any was scored; the four availability
candidates later that day, before they were scored; then the 36 research-family candidates and
the LightGBM on their columns, before any of them was scored; then, each before it was scored,
the lineup14 candidates, the compact+lineup14 candidates and the all-columns candidates, then the
six stint-batch family candidates and the two availability-batch families (2026-12-04), and the
adopted inputs plus box-prior and luck-adjusted RAPM (2026-12-07). The
structure batch's ideas 75 and 93 are not here: the inner elastic net is not a fixed estimator, and
both were registered in :mod:`src.analysis.structure_batch`'s docstring before they were scored.
Every candidate is registered before it is scored."""

ADOPTED_MODEL: Final[str] = "all columns C=0.001"
"""The adopted model (README §7). ``--confirm``, the backtest and the predictions use it.

2026-12-21, adopted by the owner's decision: ``all columns C=0.001`` (the same 135 inputs,
shrunk ten times harder; Brier 0.20514 on 2012-2018). ``--compare`` against ``all columns C=0.01``,
the model adopted before it: −0.00256 on 2012-2018 (95% interval −0.00349 to −0.00165, 7/7
seasons better) and −0.00083 on 2019-2025 (−0.00122 to −0.00041, 6/7): the rule holds on both.
Against ``availability C=0.1`` it is −0.00025 on 2012-2018 (not significant) and −0.00234 on
2019-2025 (7/7). Caveats: it is the best of a widened ``C`` grid
(:data:`EXTRA_INVERSE_REGULARIZATION`), and its 2019-2025 score had been seen on 2026-11-04.

Before it, from 2026-11-04, overriding the adoption rule: ``all columns C=0.01``
(135 inputs; Brier 0.20770 on 2012-2018). ``--compare`` against ``availability C=0.1``: +0.00231
on 2012-2018 (95% interval +0.00084 to +0.00373, 2/7 seasons better: the rule is NOT met) and
−0.00152 on 2019-2025 (−0.00288 to −0.00021, 5/7). Fit once on 2011-2021 and tested on 2022-2025
it scores 0.20687 against 0.20908. ``all columns C=0.001`` was adopted for a few hours that day
and then reverted. The family experiments build on :data:`FAMILY_BASELINE`.
Before it, ``availability C=0.1``:

2026-10-26, player availability: ``--choose`` picked ``availability C=0.1`` on 2012-2018 (Brier
0.20534 against 0.20864 for the previously adopted ``compact C=0.1`` and 0.20942 for Elo alone).
``--compare`` against ``compact C=0.1``: −0.00330 on 2012-2018 (95% interval −0.00445 to
−0.00209, 7/7 seasons) and −0.00511 on 2019-2025 (−0.00685 to −0.00341, 7/7); the adoption rule
holds on both. Before it, ``compact C=0.1`` (chosen earlier that day: 0.20864, 7/7 seasons
against Elo)."""


def candidate(name: str) -> Candidate:
    """The registered candidate called ``name``.

    Raises:
        KeyError: If no candidate has that name.
    """
    for registered in CANDIDATES:
        if registered.name == name:
            return registered
    raise KeyError(f"no candidate named {name!r}")


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
def load_training_frame(connection: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    """Every played game from :data:`FIRST_TRAINING_SEASON` on, in game order, with its label.

    Raises:
        ValueError: If a game appears twice.
    """
    frame = connection.execute(
        f"SELECT * FROM platinum.training_set WHERE season >= {FIRST_TRAINING_SEASON} "
        "ORDER BY game_date, game_id"
    ).df()
    if frame["game_id"].duplicated().any():
        raise ValueError("training frame has duplicate games")
    return frame.reset_index(drop=True)


def feature_set_for(chosen: Candidate, allowed_columns: Sequence[str]) -> FeatureSet | None:
    """The candidate's checked feature set (``None`` for Elo alone)."""
    if chosen.feature_set is None:
        return None
    return build_feature_set(chosen.feature_set, allowed_columns)


# ---------------------------------------------------------------------------
# Walk-forward
# ---------------------------------------------------------------------------
KEY_COLUMNS: Final[tuple[str, ...]] = ("game_id", "game_date", "season", "elo_prob_home")


def cache_path(
    chosen: Candidate, frame: pd.DataFrame, columns: Sequence[str], test_seasons: Sequence[int]
) -> Path:
    """Where a walk-forward run is saved, keyed by everything that determines it.

    The key covers the candidate, the test seasons, the fitting code (:data:`CACHE_SOURCES`) and
    the values of every row the run reads: its games, labels and input columns. A rebuilt table,
    a new game or an edited builder therefore gives a new key, never a stale run.
    """
    margins = list(MARGIN_COLUMNS) if chosen.kind == "margin_ridge" else []
    used = frame[[*KEY_COLUMNS, LABEL, *margins, *columns]]
    rows = pd.util.hash_pandas_object(used, index=False).to_numpy()
    text = "|".join(
        (
            chosen.model_dump_json(),
            str(list(test_seasons)),
            str(list(columns)),
            source_fingerprint(CACHE_SOURCES),
            hashlib.sha256(rows.tobytes()).hexdigest(),
        )
    )
    key = hashlib.sha256(text.encode()).hexdigest()[:16]
    slug = chosen.name.replace(" ", "_").replace("/", "-")
    name = f"{slug}__{test_seasons[0]}-{test_seasons[-1]}__{key}.parquet"
    return get_settings().paths.data_dir / CACHE_SUBDIRECTORY / name


def predictions_for(
    chosen: Candidate,
    frame: pd.DataFrame,
    allowed_columns: Sequence[str],
    test_seasons: Sequence[int],
    use_cache: bool = False,
) -> pd.DataFrame:
    """Out-of-sample probabilities of ``chosen`` for every game of ``test_seasons``.

    With ``use_cache``, a run saved for the same candidate, seasons, code and data
    (:func:`cache_path`) is read back instead of being refit, and a new run is saved.

    Returns:
        One row per game: ``game_id``, ``game_date``, ``season``, ``label``, ``probability``
        and Elo's ``elo_prob_home`` for comparison.
    """
    games = frame[frame["season"].isin(test_seasons)]
    keep = list(KEY_COLUMNS)
    feature_set = feature_set_for(chosen, allowed_columns)
    if feature_set is None:
        result = games[keep].assign(label=games[LABEL], probability=games["elo_prob_home"])
        return result.reset_index(drop=True)
    columns = list(feature_set.columns)
    path = cache_path(chosen, frame, columns, test_seasons) if use_cache else None
    if path is not None and path.exists():
        logger.info("%s: saved run %s", chosen.name, path.name)
        return pd.read_parquet(path)
    predictions = walk_forward_predictions(
        frame[columns],
        chosen.fit_labels(frame),
        frame["season"],
        chosen.builder(),
        test_seasons,
        policy=chosen.policy,
    )
    result = (
        frame.loc[predictions.index, keep]
        .assign(label=frame.loc[predictions.index, LABEL])
        .join(predictions[["probability"]])
        .reset_index(drop=True)
    )
    if path is not None:
        path.parent.mkdir(parents=True, exist_ok=True)
        result.to_parquet(path)
    return result


class CandidateScore(BaseModel):
    """A candidate's pooled out-of-sample scores on a set of seasons, and its gain over Elo."""

    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")

    name: str
    games: int
    brier: float
    log_loss: float
    accuracy: float
    brier_vs_elo: float
    """Candidate − Elo Brier on the same games (negative = better than Elo)."""
    seasons_better_than_elo: int


def candidate_score(name: str, predictions: pd.DataFrame) -> CandidateScore:
    """Pooled scores of one candidate's predictions, with the per-season comparison to Elo."""
    probabilities = predictions["probability"].to_numpy(dtype=float)
    pooled = score(predictions["label"], probabilities)
    elo = (predictions["elo_prob_home"] - predictions["label"]) ** 2
    model = (predictions["probability"] - predictions["label"]) ** 2
    by_season = (model - elo).groupby(predictions["season"]).mean()
    return CandidateScore(
        name=name,
        games=pooled.games,
        brier=pooled.brier,
        log_loss=pooled.log_loss,
        accuracy=pooled.accuracy,
        brier_vs_elo=float((model - elo).mean()),
        seasons_better_than_elo=int((by_season < 0).sum()),
    )


def _selection_score(
    registered: Candidate, frame: pd.DataFrame, allowed_columns: Sequence[str], use_cache: bool
) -> CandidateScore:
    predictions = predictions_for(registered, frame, allowed_columns, SELECTION_SEASONS, use_cache)
    return candidate_score(registered.name, predictions)


def _inputs_of(
    registered: Candidate, frame: pd.DataFrame, allowed_columns: Sequence[str]
) -> pd.DataFrame:
    """The rows a worker needs to score ``registered``: the keys, the label and its inputs."""
    feature_set = feature_set_for(registered, allowed_columns)
    columns = list(feature_set.columns) if feature_set else []
    return frame[list(dict.fromkeys([*KEY_COLUMNS, LABEL, *columns]))]


def choose(
    frame: pd.DataFrame,
    allowed_columns: Sequence[str],
    candidates: Sequence[Candidate] = CANDIDATES,
    use_cache: bool = False,
    n_jobs: int = 1,
) -> list[CandidateScore]:
    """Every candidate scored on :data:`SELECTION_SEASONS`, best Brier first.

    With ``n_jobs`` above 1 the logistic regressions are scored in that many processes; the
    boosters and the Bayesian models, which use several cores each, are scored one at a time.
    Every fit is seeded, so the scores do not depend on ``n_jobs``.
    """
    alone = [c for c in candidates if n_jobs == 1 or c.kind != "logistic"]
    together = [c for c in candidates if c not in alone]
    scores = [_selection_score(c, frame, allowed_columns, use_cache) for c in alone]
    if together:
        scores += Parallel(n_jobs=n_jobs)(
            delayed(_selection_score)(
                c, _inputs_of(c, frame, allowed_columns), allowed_columns, use_cache
            )
            for c in together
        )
    return sorted(scores, key=lambda result: result.brier)


def confirm(
    frame: pd.DataFrame,
    allowed_columns: Sequence[str],
    name: str = ADOPTED_MODEL,
    use_cache: bool = False,
) -> tuple[pd.DataFrame, PairedBrierComparison]:
    """The adopted model against Elo alone on :data:`CONFIRMATION_SEASONS`.

    Returns:
        The per-season table (games, model and Elo Brier, accuracy of each) and the paired
        comparison over every confirmation game.
    """
    predictions = predictions_for(
        candidate(name), frame, allowed_columns, CONFIRMATION_SEASONS, use_cache
    )
    return season_report(predictions), paired_brier_difference(
        predictions["label"],
        predictions["elo_prob_home"],
        predictions["probability"],
        predictions["game_date"],
        predictions["season"],
    )


def season_report(predictions: pd.DataFrame) -> pd.DataFrame:
    """Per-season Brier and accuracy of the model and of Elo alone, plus an ``all`` row."""
    label = predictions["label"]
    parts = pd.DataFrame(
        {
            "season": predictions["season"],
            "model_brier": (predictions["probability"] - label) ** 2,
            "elo_brier": (predictions["elo_prob_home"] - label) ** 2,
            "model_accuracy": ((predictions["probability"] > 0.5) == label).astype(float),
            "elo_accuracy": ((predictions["elo_prob_home"] > 0.5) == label).astype(float),
        }
    )
    report = parts.groupby("season").mean()
    report.loc["all"] = parts.drop(columns="season").mean()
    report.insert(0, "games", parts.groupby("season").size().reindex(report.index))
    report.loc["all", "games"] = len(parts)
    return report.round(5)


class AdoptionVerdict(BaseModel):
    """A candidate against the adopted model on both season sets (BaseballModel's experiments)."""

    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")

    candidate: str
    baseline: str
    selection: PairedBrierComparison
    confirmation: PairedBrierComparison

    def adopt(self) -> bool:
        """The adoption rule holds on the selection seasons and on the confirmation seasons."""
        return self.selection.meets_adoption_rule() and self.confirmation.meets_adoption_rule()


def compare(
    frame: pd.DataFrame,
    allowed_columns: Sequence[str],
    name: str,
    baseline: str = ADOPTED_MODEL,
    use_cache: bool = False,
) -> AdoptionVerdict:
    """Candidate ``name`` against ``baseline``, game by game, on both season sets."""
    results: dict[str, PairedBrierComparison] = {}
    for label, seasons in (
        ("selection", SELECTION_SEASONS),
        ("confirmation", CONFIRMATION_SEASONS),
    ):
        base = predictions_for(candidate(baseline), frame, allowed_columns, seasons, use_cache)
        new = predictions_for(candidate(name), frame, allowed_columns, seasons, use_cache)
        results[label] = paired_brier_difference(
            base["label"],
            base["probability"],
            new["probability"],
            base["game_date"],
            base["season"],
        )
    return AdoptionVerdict(candidate=name, baseline=baseline, **results)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def allowed_columns_of(connection: duckdb.DuckDBPyConnection) -> list[str]:
    """``platinum.game_features``' columns on the pre-tip-off allowlist, in table order."""
    allowed = load_allowed_feature_columns(connection)
    columns = [row[0] for row in connection.execute("DESCRIBE platinum.game_features").fetchall()]
    return [column for column in columns if column in allowed]


def run_choose(only: str | None = None, use_cache: bool = True) -> int:
    """``--choose``: print every candidate's selection-season scores.

    With ``only``, just the candidates whose name contains it.
    """
    with connect(read_only=True) as connection:
        frame, allowed = load_training_frame(connection), allowed_columns_of(connection)
    candidates = [c for c in CANDIDATES if only is None or only in c.name]
    scores = choose(frame, allowed, candidates, use_cache, get_settings().runtime.n_jobs)
    table = pd.DataFrame([result.model_dump() for result in scores]).round(5)
    print(f"Selection seasons {SELECTION_SEASONS[0]}-{SELECTION_SEASONS[-1]} (best first):\n")
    print(table.to_string(index=False))
    print(f"\nchosen: {scores[0].name}")
    return 0


def run_confirm(use_cache: bool = True) -> int:
    """``--confirm``: print the adopted model against Elo on the confirmation seasons."""
    with connect(read_only=True) as connection:
        frame, allowed = load_training_frame(connection), allowed_columns_of(connection)
    report, comparison = confirm(frame, allowed, use_cache=use_cache)
    print(f"{ADOPTED_MODEL} vs Elo alone, confirmation seasons:\n")
    print(report.to_string())
    print(
        f"\npaired Brier difference {comparison.mean_difference:+.5f} "
        f"(95% CI {comparison.ci_low:+.5f} to {comparison.ci_high:+.5f}), "
        f"{comparison.seasons_improved}/{len(comparison.season_differences)} seasons improved; "
        f"adoption rule {'met' if comparison.meets_adoption_rule() else 'NOT met'}"
    )
    current = predictions_for(candidate(ADOPTED_MODEL), frame, allowed, REPORTED_SEASONS, use_cache)
    if not current.empty:
        print(
            f"\nSince the confirmation seasons, to {CURRENT_SEASON} so far (not part of any choice):"
        )
        print(season_report(current).to_string())
    return 0


def run_compare(name: str, against: str = ADOPTED_MODEL, use_cache: bool = True) -> int:
    """``--compare NAME``: the candidate against ``against`` (the adopted model) on both season sets."""
    with connect(read_only=True) as connection:
        frame, allowed = load_training_frame(connection), allowed_columns_of(connection)
    verdict = compare(frame, allowed, name, against, use_cache)
    for label, result in (("selection", verdict.selection), ("confirmation", verdict.confirmation)):
        print(
            f"{label:12} {name} − {verdict.baseline}: {result.mean_difference:+.5f} "
            f"(95% CI {result.ci_low:+.5f} to {result.ci_high:+.5f}), "
            f"{result.seasons_improved}/{len(result.season_differences)} seasons better; "
            f"rule {'met' if result.meets_adoption_rule() else 'not met'}"
        )
    print(f"\nadopt {name}: {'yes' if verdict.adopt() else 'no'}")
    return 0


def run_record() -> int:
    """``--record``: save the adopted model's walk-forward run over every test season."""
    test_seasons = (*SELECTION_SEASONS, *CONFIRMATION_SEASONS, *REPORTED_SEASONS)
    with connect() as connection:
        frame, allowed = load_training_frame(connection), allowed_columns_of(connection)
        chosen = candidate(ADOPTED_MODEL)
        predictions = predictions_for(chosen, frame, allowed, test_seasons)
        feature_set = feature_set_for(chosen, allowed)
        columns = list(feature_set.columns) if feature_set else ["elo_prob_home"]
        run = record_run(
            connection,
            name=f"{ADOPTED_MODEL} walk-forward",
            features=frame[columns],
            labels=frame[LABEL],
            games=predictions,
            config={
                "candidate": chosen.model_dump(),
                "columns": columns,
                "test_seasons": test_seasons,
            },
        )
    print(f"recorded run {run.run_id}: {run.games:,} games, Brier {run.brier:.5f}")
    return 0


def main(argv: list[str] | None = None) -> int:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(description="Choose, confirm and record the home-win model")
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--choose", action="store_true", help="score candidates on 2012-2018")
    action.add_argument("--confirm", action="store_true", help="adopted model vs Elo, 2019-2025")
    action.add_argument("--record", action="store_true", help="save the adopted model's run")
    action.add_argument("--compare", metavar="NAME", help="a candidate vs the adopted model")
    parser.add_argument("--against", default=ADOPTED_MODEL, help="--compare against this candidate")
    parser.add_argument("--only", help="--choose: only candidates whose name contains this")
    parser.add_argument(
        "--no-cache", action="store_true", help="refit every run; neither read nor save runs"
    )
    arguments = parser.parse_args(argv)
    use_cache = not arguments.no_cache
    if arguments.choose:
        return run_choose(arguments.only, use_cache)
    if arguments.confirm:
        return run_confirm(use_cache)
    if arguments.compare:
        return run_compare(arguments.compare, arguments.against, use_cache)
    return run_record()


if __name__ == "__main__":
    sys.exit(main())
