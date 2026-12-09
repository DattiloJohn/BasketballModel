"""Player prop models: a stat's mean and dispersion, scored by walk-forward validation.

For each market (points, rebounds, assists, PRA) a candidate predicts the player's **mean** for the
game from ``platinum.player_game_features`` and a **dispersion** (see
:mod:`src.modeling.prop_distributions`); P(over any line) follows. The protocol is the moneyline's:

* walk-forward: each test season is predicted by a model fit on every earlier season (from
  2011-12; 2010-11 is the feature burn-in), the first 80% of the rows in time order fitting the
  mean and the last 20% estimating the dispersion;
* candidates are chosen on 2012-2018 (:data:`SELECTION_SEASONS`) and confirmed on 2019-2025
  (:data:`CONFIRMATION_SEASONS`); a confirmation season never informs a choice;
* a candidate is registered in :data:`PROP_CANDIDATES` before it is scored.

Pre-registered choices (fixed before any score was seen):

* **Scoring population** - players with ``exp_min`` of at least :data:`MIN_EXPECTED_MINUTES` and
  :data:`MIN_PRIOR_APPEARANCES` earlier appearances, which approximates who the books price. The
  dispersion is fitted on the same population. Every appearance is scored too (``in_scope=False``
  rows are kept).
* **Primary metric** - the mean discrete CRPS (ranked probability score), the Brier score summed
  over every line. MAE of the median, RMSE of the mean, Poisson deviance, log score and interval
  coverage are reported with it.
* **Baseline** - ``season average``: the shrunk season per-game mean. A candidate is adopted only
  by the adoption rule (the interval of the paired CRPS difference excludes 0, or at least 6 of 7
  seasons improve by at least :attr:`PropMarket.min_gain_share` of the baseline's CRPS) on both
  season sets.
* **The book** - the closing line is a benchmark: P(over) at the consensus line against the
  no-vig price, 2023-2025, on priced and played rows (``platinum.player_prop_lines``).

    python -m src.modeling.prop_model --market points --choose
    python -m src.modeling.prop_model --market points --confirm
    python -m src.modeling.prop_model --market points --book
"""

from __future__ import annotations

import argparse
import hashlib
import sys
from collections.abc import Callable, Mapping, Sequence
from datetime import date
from pathlib import Path
from typing import Any, Final, Literal, NamedTuple, cast

import duckdb
import numpy as np
import numpy.typing as npt
import pandas as pd
from lightgbm import LGBMRegressor
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict, field_validator
from scipy.optimize import minimize
from sklearn.linear_model import PoissonRegressor
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.core.config import get_logger, get_settings
from src.features.player_feature_sets import (
    EXTRA_GROUPS,
    PLAYER_INPUT_GROUPS,
    build_player_feature_set,
)
from src.modeling import prop_distributions as dist
from src.modeling.calibration_metrics import (
    PairedBrierComparison,
    paired_brier_difference,
    paired_loss_difference,
)
from src.nba.stats_api import season_on
from src.warehouse.warehouse import connect

logger = get_logger(__name__)

FIRST_TRAINING_SEASON: Final[int] = 2011
SELECTION_SEASONS: Final[tuple[int, ...]] = tuple(range(2012, 2019))
CONFIRMATION_SEASONS: Final[tuple[int, ...]] = tuple(range(2019, 2026))
ODDS_SEASONS: Final[tuple[int, ...]] = (2023, 2024, 2025)
CURRENT_SEASON: Final[int] = season_on(date.today())
MIN_EXPECTED_MINUTES: Final[float] = 15.0
MIN_PRIOR_APPEARANCES: Final[int] = 5
CALIBRATION_FRACTION: Final[float] = 0.2
DISPERSION_BINS: Final[int] = 10
MIN_BIN_ROWS: Final[int] = 200
BASELINE: Final[str] = "season average"
MODEL_VERSION: Final[str] = "1"
"""Bump to invalidate every saved walk-forward run."""
FULL_FINGERPRINT_VERSION: Final[int] = 2
"""The first :data:`MODEL_VERSION` whose saved runs are keyed by every input column's values."""
SEED: Final[int] = 0
CACHE_SUBDIRECTORY: Final[Path] = Path("models") / "props"
"""Under the project's ``data`` directory, so a notebook and a CLI share one cache."""

FloatArray = NDArray[np.float64]


class PropMarket(BaseModel):
    """One prop market: the odds feed's key, the stat that settles it and its scoring settings."""

    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")

    name: str
    market_key: str
    stat: str
    cap: int
    """Counts above this cannot happen; the CRPS sums thresholds below it."""
    min_gain_share: float = 0.005
    """Share of the baseline's CRPS a candidate must gain for the adoption rule's season clause."""
    components: tuple[str, ...] = ()


MARKETS: Final[dict[str, PropMarket]] = {
    "points": PropMarket(name="points", market_key="player_points", stat="pts", cap=100),
    "rebounds": PropMarket(name="rebounds", market_key="player_rebounds", stat="reb", cap=45),
    "assists": PropMarket(name="assists", market_key="player_assists", stat="ast", cap=40),
    "pra": PropMarket(
        name="pra",
        market_key="player_points_rebounds_assists",
        stat="pra",
        cap=140,
        components=("pts", "reb", "ast"),
    ),
}

Dispersion = Literal[
    "global",
    "binned",
    "binned_mean",
    "modeled",
    "binned_player",
    "binned_mean_player",
    "binned_minutes",
    "binned_mean_minutes",
    "binned_mean_player_minutes",
    "binned_zero",
    "binned_minutes_zero",
    "binned_mean_minutes_zero",
    "binned_mean_player_minutes_zero",
    "binned_mean_minutes_joint",
    "binned_mean_minutes_joint_zero",
]
"""``modeled`` (idea 162): a booster on each row's moment estimate of the dispersion.
``*_player`` (idea 171): the binned dispersion times a per-player factor shrunk toward 1.
``*_minutes`` (ideas 121, 129): the base dispersion times a factor by the minutes model's spread.
``*_joint`` (idea 165, PRA only): the variance built from the three component models and their
residual correlations by expected minutes. ``*_zero`` (idea 161): a share of extra zeros and a
dispersion factor per expected-minutes decile, fitted together by likelihood."""
FEATURE_SET_BASES: Final[frozenset[str]] = frozenset(
    {"none", "core", "all", "all_pos", "pruned", "pruned_pos"}
)
"""``pruned`` and ``pruned_pos``: ``all`` / ``all_pos`` without the groups whose removal lowered
the market's 2012-2018 CRPS in the input-group ablation (:data:`PRUNED_GROUPS`)."""

Kind = Literal[
    "season_average",
    "recent_average",
    "minutes_x_rate",
    "poisson_glm",
    "lightgbm_poisson",
    "lightgbm_tweedie",
    "sum_of_components",
    "searched",
    "bayes_rate",
    "pymc",
    "lightgbm_poisson_bagged",
]


class PropCandidate(BaseModel):
    """A mean model and how its dispersion is set. Feature sets are named per market."""

    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")

    name: str
    kind: Kind
    feature_set: str = "none"
    """``none``, ``core``, ``all`` or ``all_pos``, optionally followed by ``+group`` for each of
    :data:`~src.features.player_feature_sets.EXTRA_GROUPS` added (``all_pos+bayes+kalman``)."""
    dispersion: Dispersion = "global"
    """One dispersion, one per expected-minutes decile, or one per predicted-mean decile."""
    recalibrate: bool = False
    """Rescale the mean so it sums to the actual total on the calibration slice's scoring rows."""
    min_expected_minutes: float | None = None
    """A population floor: only players expected to play at least this many minutes are trained
    on and scored (``None``: every appearance trains, and the scoring population is 15+)."""

    @field_validator("feature_set")
    @classmethod
    def _known_feature_set(cls, value: str) -> str:
        base, *groups = value.split("+")
        if base not in FEATURE_SET_BASES or any(group not in EXTRA_GROUPS for group in groups):
            raise ValueError(f"unknown feature set {value!r}")
        return value

    def feature_set_name(self, market: PropMarket) -> str | None:
        """The player feature set this candidate reads for ``market`` (``None`` for baselines)."""
        if self.kind == "sum_of_components":
            return "prop_all"
        base, *groups = self.feature_set.split("+")
        names = {
            "none": None,
            "core": f"prop_core_{market.stat}",
            "all": "prop_all",
            "all_pos": "prop_all_pos",
            "pruned": f"prop_pruned_{market.stat}",
            "pruned_pos": f"prop_pruned_pos_{market.stat}",
        }
        name = names[base]
        return name if name is None else "+".join([name, *groups])


BASE_CANDIDATES: Final[tuple[PropCandidate, ...]] = (
    PropCandidate(name=BASELINE, kind="season_average"),
    PropCandidate(name="last10 average", kind="recent_average"),
    PropCandidate(name="minutes x rate", kind="minutes_x_rate"),
    PropCandidate(name="glm core", kind="poisson_glm", feature_set="core"),
    PropCandidate(name="lightgbm poisson core", kind="lightgbm_poisson", feature_set="core"),
    PropCandidate(name="lightgbm poisson all", kind="lightgbm_poisson", feature_set="all"),
    PropCandidate(
        name="lightgbm poisson all binned",
        kind="lightgbm_poisson",
        feature_set="all",
        dispersion="binned",
    ),
    PropCandidate(name="lightgbm tweedie all", kind="lightgbm_tweedie", feature_set="all"),
    PropCandidate(name="sum of components", kind="sum_of_components", feature_set="all"),
)
"""The first candidates (2026-11-02), registered before they were scored. ``sum of components`` is
for PRA only: it sums the three component stats' ``lightgbm poisson all`` means and refits the
dispersion on PRA."""
IMPROVEMENT_CANDIDATES: Final[tuple[PropCandidate, ...]] = (
    PropCandidate(
        name="lightgbm poisson all binned recalibrated",
        kind="lightgbm_poisson",
        feature_set="all",
        dispersion="binned",
        recalibrate=True,
    ),
    PropCandidate(
        name="lightgbm poisson all mean-binned",
        kind="lightgbm_poisson",
        feature_set="all",
        dispersion="binned_mean",
    ),
    PropCandidate(
        name="lightgbm poisson all+pos binned",
        kind="lightgbm_poisson",
        feature_set="all_pos",
        dispersion="binned",
    ),
    PropCandidate(
        name="lightgbm poisson all+pos mean-binned recalibrated",
        kind="lightgbm_poisson",
        feature_set="all_pos",
        dispersion="binned_mean",
        recalibrate=True,
    ),
)
"""The research round's three ideas (README §7, 2026-11-02), each alone and all together,
registered before any was scored: the mean rescaled on the calibration slice, the dispersion set
by the predicted mean, and the opponent-vs-position columns."""
PROP_CANDIDATES: Final[tuple[PropCandidate, ...]] = (*BASE_CANDIDATES, *IMPROVEMENT_CANDIDATES)
"""Every all-players candidate."""

MIN20_FLOOR: Final[float] = 20.0
MIN20_PREFIX: Final[str] = "20+ "
MIN20_CANDIDATES: Final[tuple[PropCandidate, ...]] = tuple(
    registered.model_copy(
        update={"name": MIN20_PREFIX + registered.name, "min_expected_minutes": MIN20_FLOOR}
    )
    for registered in BASE_CANDIDATES
)
"""The first candidates for players who average at least 20 minutes (``exp_min``, the mean of the last
10 appearances): trained only on such players and scored only on them, each against its own
``20+ season average``. Registered here, before any is scored."""
SEARCH_CANDIDATES: Final[tuple[PropCandidate, ...]] = (
    PropCandidate(
        name="search winner all mean-binned",
        kind="searched",
        feature_set="all",
        dispersion="binned_mean",
    ),
    PropCandidate(
        name="search winner all+pos binned",
        kind="searched",
        feature_set="all_pos",
        dispersion="binned",
    ),
)
"""BaseballModel's strikeout search (:mod:`src.modeling.prop_search`) in the adopted model's place
(2026-11-02, registered before the search ran): its winner's mean, refit each season as the search
built it, on the adopted model's inputs with the adopted model's dispersion. Each market is
judged by :func:`search_candidate` against its adopted model, not chosen among the others."""
FE_GROUP_SETS: Final[tuple[str, ...]] = (
    "bayes",
    "bayes+ewm",
    "kalman",
    "engineered",
    "h2h",
    "bayes+ewm+h2h+kalman+engineered",
)
"""The input groups added to the adopted inputs, one set per candidate (registered 2026-11-02,
before any was scored): the Gamma-Poisson rates, those and the exponentially weighted minutes, the
Kalman game script, the engineered projections and shares, the head-to-head rates, and all five."""
FE_BASES: Final[tuple[tuple[str, str, Dispersion], ...]] = (
    ("all", "mean-binned", "binned_mean"),
    ("all_pos", "binned", "binned"),
)
"""The adopted inputs and dispersion: ``all`` with the dispersion by predicted mean (points and
PRA), ``all_pos`` with it by expected minutes (rebounds and assists)."""
FE_CANDIDATES: Final[tuple[PropCandidate, ...]] = (
    *(
        PropCandidate(
            name=f"lightgbm poisson {base.replace('_', '+')}+{groups} {label}",
            kind="lightgbm_poisson",
            feature_set=f"{base}+{groups}",
            dispersion=dispersion,
        )
        for base, label, dispersion in FE_BASES
        for groups in FE_GROUP_SETS
    ),
    PropCandidate(name="bayes rate x minutes", kind="bayes_rate", dispersion="binned_mean"),
)
"""Feature engineering and the exact Bayesian model (README §7, 2026-11-02): LightGBM on the adopted
inputs plus each of :data:`FE_GROUP_SETS`, and the Gamma-Poisson rate times expected minutes on its
own (dispersion by predicted mean). Judged by :func:`fe_candidates` against the adopted model."""
PYMC_CANDIDATES: Final[tuple[PropCandidate, ...]] = (
    PropCandidate(
        name="pymc hierarchical core mean-binned",
        kind="pymc",
        feature_set="core",
        dispersion="binned_mean",
    ),
    PropCandidate(
        name="pymc hierarchical all mean-binned",
        kind="pymc",
        feature_set="all",
        dispersion="binned_mean",
    ),
)
"""The hierarchical Bayesian model (:mod:`src.modeling.prop_bayes`, registered 2026-11-02 before it
was scored) on the market's core inputs and on all of them, with the dispersion by predicted mean.
Judged by ``--pymc`` against the adopted model, not chosen among the others."""
FIRST_BATCH_BASES: Final[tuple[tuple[str, str, Dispersion], ...]] = (
    ("all", "mean-binned", "binned_mean"),
    ("all_pos", "binned", "binned"),
)
"""The adopted inputs (before ``+engineered``) and dispersion of each market's model."""


def _first_batch_props() -> tuple[PropCandidate, ...]:
    batch: list[PropCandidate] = []
    for base, label, dispersion in FIRST_BATCH_BASES:
        inputs = f"{base}+engineered"
        shown = inputs.replace("_", "+")
        pruned = f"{base.replace('all', 'pruned')}+engineered"
        player: Dispersion = "binned_player" if dispersion == "binned" else "binned_mean_player"
        batch += [
            PropCandidate(
                name=f"lightgbm poisson {shown} modeled-dispersion",
                kind="lightgbm_poisson",
                feature_set=inputs,
                dispersion="modeled",
            ),
            PropCandidate(
                name=f"lightgbm poisson {shown} {label} player-dispersion",
                kind="lightgbm_poisson",
                feature_set=inputs,
                dispersion=player,
            ),
            PropCandidate(
                name=f"lightgbm poisson bagged {shown} {label}",
                kind="lightgbm_poisson_bagged",
                feature_set=inputs,
                dispersion=dispersion,
            ),
            PropCandidate(
                name=f"lightgbm poisson {pruned.replace('_', '+')} {label}",
                kind="lightgbm_poisson",
                feature_set=pruned,
                dispersion=dispersion,
            ),
        ]
    return tuple(batch)


FIRST_BATCH_PROP_CANDIDATES: Final[tuple[PropCandidate, ...]] = _first_batch_props()
"""The 200-ideas report's first prop batch (2026-11-16), registered before any was scored, each on
the adopted model's inputs and dispersion: a modeled dispersion (idea 162), a per-player factor on
the dispersion (171), three boosters averaged (173) and the market-pruned inputs (199). Judged by
:func:`first_batch_candidates` against the adopted model."""

FEATURE_BATCH_GROUPS: Final[tuple[str, ...]] = (
    "position_out",
    "with_without",
    "role_shift",
    "shooting",
    "position_out+with_without+role_shift+shooting",
)
"""Ideas 123, 124, 132 and 153/154 (``gold.player_extra_features``), each alone and all four."""
FEATURE_BATCH_CANDIDATES: Final[tuple[PropCandidate, ...]] = tuple(
    PropCandidate(
        name=f"lightgbm poisson {base.replace('_', '+')}+engineered+{groups} {label}",
        kind="lightgbm_poisson",
        feature_set=f"{base}+engineered+{groups}",
        dispersion=dispersion,
    )
    for base, label, dispersion in FIRST_BATCH_BASES
    for groups in FEATURE_BATCH_GROUPS
)
"""The new player features on each market's adopted model, registered 2026-11-16 before any was
scored. Judged by :func:`feature_batch_candidates` against the adopted model."""

COMBINATION_CANDIDATES: Final[tuple[PropCandidate, ...]] = (
    PropCandidate(
        name=(
            "lightgbm poisson all+engineered+position_out+with_without+role_shift+shooting"
            " mean-binned player-dispersion"
        ),
        kind="lightgbm_poisson",
        feature_set="all+engineered+position_out+with_without+role_shift+shooting",
        dispersion="binned_mean_player",
    ),
)
"""The two points gains of the first prop batch together (the new inputs on the mean, the
per-player factor on the dispersion), registered 2026-11-17 before it was scored. Judged with
``--compare`` against the adopted points model."""

MINUTES_BATCH_BASES: Final[tuple[tuple[str, str, Dispersion], ...]] = (
    (
        "all+engineered+position_out+with_without+role_shift+shooting",
        "mean-binned player-dispersion",
        "binned_mean_player",
    ),
    ("all_pos+engineered", "binned", "binned"),
    ("all+engineered", "mean-binned", "binned_mean"),
)
"""The adopted inputs and dispersion of each market's model on 2026-11-17 (points; rebounds and
assists; PRA)."""


def _minutes_batch() -> tuple[PropCandidate, ...]:
    batch: list[PropCandidate] = []
    for inputs, label, dispersion in MINUTES_BATCH_BASES:
        shown = inputs.replace("all_pos", "all+pos")
        spread = cast(Dispersion, f"{dispersion}_minutes")
        for feature_set, chosen, suffix in (
            (inputs, spread, " minutes-spread"),
            (f"{inputs}+return_ramp", dispersion, ""),
            (f"{inputs}+return_ramp", spread, " minutes-spread"),
        ):
            ramp = "+return_ramp" if feature_set.endswith("return_ramp") else ""
            batch.append(
                PropCandidate(
                    name=f"lightgbm poisson {shown}{ramp} {label}{suffix}",
                    kind="lightgbm_poisson",
                    feature_set=feature_set,
                    dispersion=chosen,
                )
            )
    return tuple(batch)


MINUTES_BATCH_CANDIDATES: Final[tuple[PropCandidate, ...]] = _minutes_batch()
"""The 200-ideas report's minutes batch, registered 2026-11-17 before any was scored, on each
market's adopted model: the dispersion scaled by the minutes model's spread (ideas 121, 129),
the return ramp (128, 47), and both. Judged by :func:`minutes_batch_candidates`."""

PRA_NEW_INPUTS: Final[str] = "all+engineered+position_out+with_without+role_shift+shooting"
"""PRA's adoptable new-input set from the first prop batch (README §7)."""
PRA_COMBINATION_CANDIDATES: Final[tuple[PropCandidate, ...]] = tuple(
    PropCandidate(
        name=f"lightgbm poisson {PRA_NEW_INPUTS}{ramp} mean-binned minutes-spread",
        kind="lightgbm_poisson",
        feature_set=f"{PRA_NEW_INPUTS}{ramp}",
        dispersion="binned_mean_minutes",
    )
    for ramp in ("+return_ramp", "")
)
"""PRA's two adoptable gains together (the first batch's new inputs on the mean, the minutes
spread on the dispersion), with and without the return ramp, registered 2026-11-17 before either
was scored. Judged against the adopted PRA model (``--pra-combination``)."""

_EARLIER_CANDIDATES: Final[tuple[PropCandidate, ...]] = (
    *PROP_CANDIDATES,
    *MIN20_CANDIDATES,
    *SEARCH_CANDIDATES,
    *FE_CANDIDATES,
    *PYMC_CANDIDATES,
    *FIRST_BATCH_PROP_CANDIDATES,
    *FEATURE_BATCH_CANDIDATES,
    *COMBINATION_CANDIDATES,
    *MINUTES_BATCH_CANDIDATES,
    *PRA_COMBINATION_CANDIDATES,
)

ADOPTED_BEFORE_ENGINEERED: Final[dict[str, str]] = {
    "points": "lightgbm poisson all mean-binned",
    "rebounds": "lightgbm poisson all+pos binned",
    "assists": "lightgbm poisson all+pos binned",
    "pra": "lightgbm poisson all mean-binned",
}
"""The model adopted before the engineered columns (2026-11-03), which the feature-engineering and
search challengers are built on and judged against (README §7)."""
ADOPTED_BEFORE_FIRST_BATCH: Final[dict[str, str]] = {
    "points": "lightgbm poisson all+engineered mean-binned",
    "rebounds": "lightgbm poisson all+pos+engineered binned",
    "assists": "lightgbm poisson all+pos+engineered binned",
    "pra": "lightgbm poisson all+engineered mean-binned",
}
"""The models adopted before the 200-ideas report's first prop batch (2026-11-03 to 2026-11-17),
which that batch's candidates are built on and judged against (README §7)."""
ADOPTED_BEFORE_MINUTES_BATCH: Final[dict[str, str]] = {
    **ADOPTED_BEFORE_FIRST_BATCH,
    "points": COMBINATION_CANDIDATES[0].name,
}
"""The models adopted before the minutes batch (2026-11-17), which that batch's candidates are
built on and judged against (README §7)."""
ADOPTED_BEFORE_PRA_COMBINATION: Final[dict[str, str]] = {
    **ADOPTED_BEFORE_MINUTES_BATCH,
    "points": (
        "lightgbm poisson all+engineered+position_out+with_without+role_shift+shooting"
        "+return_ramp mean-binned player-dispersion minutes-spread"
    ),
    "rebounds": "lightgbm poisson all+pos+engineered binned minutes-spread",
    "pra": "lightgbm poisson all+engineered+return_ramp mean-binned minutes-spread",
}
"""The models adopted after the minutes batch and before the PRA combination (2026-11-17), which
:data:`PRA_COMBINATION_CANDIDATES` is judged against (README §7)."""
ADOPTED_BEFORE_ZERO_INFLATION: Final[dict[str, str]] = {
    **ADOPTED_BEFORE_PRA_COMBINATION,
    "pra": PRA_COMBINATION_CANDIDATES[0].name,
}
"""The models adopted before zero-inflation (2026-11-17 to 2026-11-24), which the context and
distribution batches are built on and judged against (README §7)."""
ADOPTED_PROP_MODELS: Final[dict[str, str]] = {
    **ADOPTED_BEFORE_ZERO_INFLATION,
    "points": ADOPTED_BEFORE_ZERO_INFLATION["points"] + " zero-inflated",
    "rebounds": ADOPTED_BEFORE_ZERO_INFLATION["rebounds"] + " zero-inflated",
}
"""The model adopted for each market (README §7). First ``lightgbm poisson all binned`` for every
market (2026-11-02); then the research round's best candidate replaced it where it met the adoption
rule against it on both season sets: the dispersion by predicted mean for points and PRA, the
opponent-vs-position columns for rebounds and assists. On 2026-11-03 the engineered columns
(``eng_*``: expected minutes times the Bayesian rate, shares of the team's rotation total, team and
opponent totals) were added to every market's inputs, meeting the rule against
:data:`ADOPTED_BEFORE_ENGINEERED` on both season sets (7/7 seasons each). On 2026-11-17 points
took the first prop batch's combination (``gold.player_extra_features`` inputs with per-player
dispersion), which met the rule against :data:`ADOPTED_BEFORE_FIRST_BATCH` on both season sets
(7/7 seasons each). Later on 2026-11-17 points, rebounds and PRA took the minutes batch's best
candidate (the dispersion scaled by the minutes model's spread; for points and PRA also the return
ramp), which met the rule against :data:`ADOPTED_BEFORE_MINUTES_BATCH` on both season sets;
assists kept its model. Then PRA took the PRA combination (the first batch's new inputs with the
minutes spread and return ramp), which met the rule against
:data:`ADOPTED_BEFORE_PRA_COMBINATION` on both season sets. On 2026-11-24 points and rebounds took
zero-inflation (idea 161), which met the rule against :data:`ADOPTED_BEFORE_ZERO_INFLATION` on
both season sets; their predictions carry ``zero``, the share of extra zeros."""
CONTEXT_GROUPS: Final[tuple[str, ...]] = (
    "competition",
    "per_possession",
    "game_script",
    "competition+per_possession+game_script",
)
"""Ideas 141 (the competition for each stat), 148 (per possession) and 125/133 (the game script),
each alone and all three (``gold.player_extra_features``)."""


def _context_batch() -> tuple[PropCandidate, ...]:
    earlier = {registered.name: registered for registered in _EARLIER_CANDIDATES}
    batch: list[PropCandidate] = []
    for market in MARKETS:
        adopted = earlier[ADOPTED_BEFORE_ZERO_INFLATION[market]]
        shown = adopted.feature_set.replace("all_pos", "all+pos")
        for groups in CONTEXT_GROUPS:
            fields = adopted.model_dump()
            fields["name"] = adopted.name.replace(shown, f"{shown}+{groups}", 1)
            fields["feature_set"] = f"{adopted.feature_set}+{groups}"
            batch.append(PropCandidate(**fields))
    return tuple(batch)


CONTEXT_BATCH_CANDIDATES: Final[tuple[PropCandidate, ...]] = _context_batch()
"""The 200-ideas report's context batch, registered 2026-11-17 before any was scored: each group
of :data:`CONTEXT_GROUPS` on each market's adopted model (inputs and dispersion unchanged).
Judged by :func:`context_batch_candidates` against :data:`ADOPTED_BEFORE_ZERO_INFLATION`."""

DISTRIBUTION_LAYERS: Final[dict[str, tuple[tuple[str, str], ...]]] = {
    "points": (("_zero", " zero-inflated"),),
    "rebounds": (("_zero", " zero-inflated"),),
    "assists": (("_zero", " zero-inflated"),),
    "pra": (
        ("_zero", " zero-inflated"),
        ("_joint", " joint"),
        ("_joint_zero", " joint zero-inflated"),
    ),
}
"""Each market's distribution-batch layers (dispersion suffix, name suffix): zero-inflation (161)
everywhere, the joint PRA dispersion (165) with and without it."""


def _distribution_batch() -> tuple[PropCandidate, ...]:
    earlier = {registered.name: registered for registered in _EARLIER_CANDIDATES}
    batch: list[PropCandidate] = []
    for market, layers in DISTRIBUTION_LAYERS.items():
        adopted = earlier[ADOPTED_BEFORE_ZERO_INFLATION[market]]
        for suffix, label in layers:
            fields = adopted.model_dump()
            fields["name"] = adopted.name + label
            fields["dispersion"] = adopted.dispersion + suffix
            batch.append(PropCandidate(**fields))
    return tuple(batch)


DISTRIBUTION_BATCH_CANDIDATES: Final[tuple[PropCandidate, ...]] = _distribution_batch()
"""The 200-ideas report's distribution batch, registered 2026-11-17 before any was scored: each
market's adopted model with zero-inflation (161), and for PRA the joint dispersion (165) with and
without it. Judged by :func:`distribution_batch_candidates` against
:data:`ADOPTED_BEFORE_ZERO_INFLATION`."""

ADOPTED_BEFORE_TRACKING: Final[dict[str, str]] = dict(ADOPTED_PROP_MODELS)
"""The models the tracking batch is built on and judged against."""
TRACKING_GROUPS: Final[dict[str, tuple[str, ...]]] = {
    "points": ("tracking",),
    "rebounds": ("trk_rebounding", "tracking"),
    "assists": ("trk_playmaking", "tracking"),
    "pra": ("tracking",),
}
"""Each market's tracking inputs: rebounding (idea 139), playmaking (138) or all of
``gold.player_tracking_features``."""


def _tracking_batch() -> tuple[PropCandidate, ...]:
    earlier = {
        registered.name: registered
        for registered in (*_EARLIER_CANDIDATES, *DISTRIBUTION_BATCH_CANDIDATES)
    }
    batch: list[PropCandidate] = []
    for market, groups in TRACKING_GROUPS.items():
        adopted = earlier[ADOPTED_BEFORE_TRACKING[market]]
        shown = adopted.feature_set.replace("all_pos", "all+pos")
        for group in groups:
            fields = adopted.model_dump()
            fields["name"] = adopted.name.replace(shown, f"{shown}+{group}", 1)
            fields["feature_set"] = f"{adopted.feature_set}+{group}"
            batch.append(PropCandidate(**fields))
    return tuple(batch)


TRACKING_BATCH_CANDIDATES: Final[tuple[PropCandidate, ...]] = _tracking_batch()
"""The tracking batch, registered 2026-12-07 before any was scored: :data:`TRACKING_GROUPS` on
each market's adopted model (dispersion unchanged). Tracking starts in 2013-14, so the 2012 and
2013 selection seasons train on no tracking values."""

ALL_CANDIDATES: Final[tuple[PropCandidate, ...]] = (
    *_EARLIER_CANDIDATES,
    *CONTEXT_BATCH_CANDIDATES,
    *DISTRIBUTION_BATCH_CANDIDATES,
    *TRACKING_BATCH_CANDIDATES,
)

FIRST_ADOPTED: Final[str] = "lightgbm poisson all binned"
"""The model first adopted for every market, kept for comparison."""

ADOPTED_MIN20_MODELS: Final[dict[str, str]] = {
    "points": MIN20_PREFIX + "lightgbm poisson all binned",
    "rebounds": MIN20_PREFIX + "lightgbm poisson all binned",
    "assists": MIN20_PREFIX + "lightgbm poisson all binned",
    "pra": MIN20_PREFIX + "lightgbm poisson all binned",
}
"""The 20+ minute model for each market (set from the choice-season runs, README §7)."""

LOGGED_COLUMNS: Final[frozenset[str]] = frozenset(
    {"exp_min", "min_mean_3", "min_mean_5", "min_mean_20", "prev_min", "vacated_minutes"}
    | {f"{s}_{suffix}" for s in ("pts", "reb", "ast", "pra") for suffix in (
        "g5", "g10", "g20", "per36_season", "per36_career", "per36_10")}
)  # fmt: skip
"""Columns the Poisson GLM sees on a log scale (a log link makes rates multiply)."""


def candidate(name: str) -> PropCandidate:
    """The registered candidate called ``name``.

    Raises:
        KeyError: If it is not registered.
    """
    for registered in ALL_CANDIDATES:
        if registered.name == name:
            return registered
    raise KeyError(f"unregistered prop candidate {name!r}")


def candidates_for(market: PropMarket, minutes: bool = False) -> tuple[PropCandidate, ...]:
    """The candidates that apply to ``market`` (``sum of components`` only for PRA).

    ``minutes`` selects the 20+ minute family instead of the all-players family.
    """
    pool = MIN20_CANDIDATES if minutes else PROP_CANDIDATES
    return tuple(c for c in pool if c.kind != "sum_of_components" or market.components)


def search_candidate(market: PropMarket) -> PropCandidate:
    """The search candidate with the market's adopted inputs and dispersion.

    Raises:
        ValueError: If no search candidate matches the adopted model.
    """
    adopted = candidate(ADOPTED_BEFORE_ENGINEERED[market.name])
    for registered in SEARCH_CANDIDATES:
        same = (registered.feature_set, registered.dispersion)
        if same == (adopted.feature_set, adopted.dispersion):
            return registered
    raise ValueError(f"no search candidate matches {adopted.name}")


def fe_candidates(market: PropMarket) -> tuple[PropCandidate, ...]:
    """The feature-engineering candidates on ``market``'s adopted inputs, and the Bayesian rate."""
    adopted = candidate(ADOPTED_BEFORE_ENGINEERED[market.name])
    return tuple(
        registered
        for registered in FE_CANDIDATES
        if registered.kind == "bayes_rate"
        or registered.feature_set.split("+")[0] == adopted.feature_set
    )


def first_batch_candidates(market: PropMarket) -> tuple[PropCandidate, ...]:
    """The first prop batch's candidates built on ``market``'s adopted inputs and dispersion."""
    adopted = candidate(ADOPTED_BEFORE_FIRST_BATCH[market.name])
    base = adopted.feature_set.split("+")[0]
    pruned = base.replace("all", "pruned")
    return tuple(
        registered
        for registered in FIRST_BATCH_PROP_CANDIDATES
        if registered.feature_set.split("+")[0] in (base, pruned)
        and registered.feature_set.split("+")[0].endswith("_pos") == base.endswith("_pos")
    )


def feature_batch_candidates(market: PropMarket) -> tuple[PropCandidate, ...]:
    """The new-feature candidates built on ``market``'s adopted inputs and dispersion."""
    adopted = candidate(ADOPTED_BEFORE_FIRST_BATCH[market.name])
    return tuple(
        registered
        for registered in FEATURE_BATCH_CANDIDATES
        if registered.feature_set.startswith(adopted.feature_set + "+")
        and registered.dispersion == adopted.dispersion
    )


def minutes_batch_candidates(market: PropMarket) -> tuple[PropCandidate, ...]:
    """The minutes batch's candidates built on ``market``'s adopted inputs and dispersion."""
    adopted = candidate(ADOPTED_BEFORE_MINUTES_BATCH[market.name])
    return tuple(
        registered
        for registered in MINUTES_BATCH_CANDIDATES
        if registered.feature_set in (adopted.feature_set, f"{adopted.feature_set}+return_ramp")
        and registered.dispersion in (adopted.dispersion, f"{adopted.dispersion}_minutes")
    )


def context_batch_candidates(market: PropMarket) -> tuple[PropCandidate, ...]:
    """The context batch's candidates built on ``market``'s adopted model."""
    adopted = candidate(ADOPTED_BEFORE_ZERO_INFLATION[market.name])
    wanted = {f"{adopted.feature_set}+{groups}" for groups in CONTEXT_GROUPS}
    return tuple(
        registered
        for registered in CONTEXT_BATCH_CANDIDATES
        if registered.feature_set in wanted and registered.dispersion == adopted.dispersion
    )


def distribution_batch_candidates(market: PropMarket) -> tuple[PropCandidate, ...]:
    """The distribution batch's candidates built on ``market``'s adopted model."""
    adopted = ADOPTED_BEFORE_ZERO_INFLATION[market.name]
    wanted = {adopted + label for _, label in DISTRIBUTION_LAYERS[market.name]}
    return tuple(c for c in DISTRIBUTION_BATCH_CANDIDATES if c.name in wanted)


def tracking_batch_candidates(market: PropMarket) -> tuple[PropCandidate, ...]:
    """The tracking batch's candidates built on ``market``'s adopted model."""
    wanted = TRACKING_GROUPS[market.name]
    return tuple(
        c
        for c in TRACKING_BATCH_CANDIDATES
        if c.feature_set.split("+")[-1] in wanted
        and candidate(ADOPTED_BEFORE_TRACKING[market.name]).feature_set
        == c.feature_set.rsplit("+", 1)[0]
        and candidate(ADOPTED_BEFORE_TRACKING[market.name]).dispersion == c.dispersion
    )


def baseline_name(name: str) -> str:
    """The baseline a candidate is judged against: its own family's ``season average``."""
    return MIN20_PREFIX + BASELINE if candidate(name).min_expected_minutes else BASELINE


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
def load_allowed(connection: duckdb.DuckDBPyConnection) -> list[str]:
    """``meta.player_feature_columns`` in the order of ``platinum.player_game_features``."""
    rows = connection.execute("SELECT column_name FROM meta.player_feature_columns").fetchall()
    allowed = {str(row[0]) for row in rows}
    described = connection.execute("DESCRIBE platinum.player_game_features").fetchall()
    return [str(row[0]) for row in described if row[0] in allowed]


def load_prop_frame(connection: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    """Every played player-game from :data:`FIRST_TRAINING_SEASON` on, in game order, with labels.

    Raises:
        ValueError: If a (game, player) appears twice.
    """
    frame = connection.execute(
        f"SELECT * FROM platinum.player_training_set WHERE season >= {FIRST_TRAINING_SEASON} "
        "ORDER BY game_date, game_id, player_id"
    ).df()
    if frame.duplicated(["game_id", "player_id"]).any():
        raise ValueError("platinum.player_training_set has a player twice in a game")
    return frame


def in_scope(frame: pd.DataFrame, floor: float = MIN_EXPECTED_MINUTES) -> pd.Series[bool]:
    """The pre-registered scoring population (``floor`` expected minutes, 5+ earlier appearances)."""
    return (frame["exp_min"] >= floor) & (frame["n_prior"] >= MIN_PRIOR_APPEARANCES)


# ---------------------------------------------------------------------------
# Mean models
# ---------------------------------------------------------------------------
MeanPredictor = Callable[[pd.DataFrame], FloatArray]
"""``rows -> predicted mean`` for each row."""


def _season_average(stat: str) -> MeanPredictor:
    """The shrunk season per-game mean: per-36 rate times the season's mean minutes."""

    def predict(rows: pd.DataFrame) -> FloatArray:
        minutes = rows["min_season_mean"].fillna(rows["exp_min"])
        return np.asarray(rows[f"{stat}_per36_season"] * minutes / 36.0, dtype=float)

    return predict


def _recent_average(stat: str) -> MeanPredictor:
    def predict(rows: pd.DataFrame) -> FloatArray:
        return np.asarray(rows[f"{stat}_g10"], dtype=float)

    return predict


def _minutes_x_rate(stat: str) -> MeanPredictor:
    def predict(rows: pd.DataFrame) -> FloatArray:
        return np.asarray(rows["exp_min"] * rows[f"{stat}_per36_season"] / 36.0, dtype=float)

    return predict


def _bayes_rate(stat: str) -> MeanPredictor:
    """Expected minutes times the Gamma-Poisson per-minute rate (``gold.player_bayes_rates``)."""

    def predict(rows: pd.DataFrame) -> FloatArray:
        return np.asarray(rows["exp_min"] * rows[f"bayes_{stat}_rate"], dtype=float)

    return predict


def _glm_matrix(rows: pd.DataFrame, columns: Sequence[str]) -> pd.DataFrame:
    matrix = rows[list(columns)].astype(float)
    for column in columns:
        if column in LOGGED_COLUMNS:
            matrix[column] = np.log1p(matrix[column].clip(lower=0))
    return matrix


class GlmPredictor:
    """A Poisson GLM on standardised inputs (rates and minutes on a log scale)."""

    def __init__(self, stat: str, columns: Sequence[str], fit: pd.DataFrame) -> None:
        """Fit on ``fit``'s ``stat`` with the inputs ``columns``."""
        self.columns = list(columns)
        matrix = _glm_matrix(fit, self.columns)
        self.medians = matrix.median().fillna(0.0)
        self.model = make_pipeline(StandardScaler(), PoissonRegressor(alpha=1e-4, max_iter=500))
        self.model.fit(matrix.fillna(self.medians), fit[stat])

    def __call__(self, rows: pd.DataFrame) -> FloatArray:
        """The predicted mean of each row."""
        matrix = _glm_matrix(rows, self.columns).fillna(self.medians)
        return np.asarray(self.model.predict(matrix), dtype=float)

    def importance(self) -> pd.Series[float]:
        """Standardised coefficients (log-mean change per standard deviation of the input)."""
        coefficients = np.asarray(self.model[-1].coef_, dtype=float)
        return pd.Series(coefficients, index=self.columns)


class BoosterPredictor:
    """A shallow, regularised LightGBM booster (fixed in advance, not searched).

    Missing inputs are left to LightGBM, which routes them down the better branch.
    """

    def __init__(
        self,
        stat: str,
        columns: Sequence[str],
        fit: pd.DataFrame,
        objective: str,
        seed: int = SEED,
    ) -> None:
        """Fit on ``fit``'s ``stat`` with the inputs ``columns`` (``seed`` sets the subsampling)."""
        settings: dict[str, Any] = {
            "objective": objective,
            "n_estimators": 300,
            "learning_rate": 0.05,
            "num_leaves": 31,
            "min_child_samples": 300,
            "subsample": 0.8,
            "subsample_freq": 1,
            "colsample_bytree": 0.8,
            "reg_lambda": 5.0,
            "random_state": seed,
            "n_jobs": get_settings().runtime.n_jobs,
            "verbose": -1,
            "importance_type": "gain",
        }
        if objective == "tweedie":
            settings["tweedie_variance_power"] = 1.5
        self.columns = list(columns)
        self.booster = LGBMRegressor(**settings)
        self.booster.fit(fit[self.columns], fit[stat])

    def __call__(self, rows: pd.DataFrame) -> FloatArray:
        """The predicted mean of each row."""
        return np.asarray(self.booster.predict(rows[self.columns]), dtype=float)

    def importance(self) -> pd.Series[float]:
        """Each input's share of the total split gain."""
        gain = np.asarray(self.booster.feature_importances_, dtype=float)
        shares: pd.Series[float] = pd.Series(gain / max(gain.sum(), 1e-12), index=self.columns)
        return shares


BAG_SEEDS: Final[tuple[int, ...]] = (SEED, SEED + 1, SEED + 2)
"""Idea 173: the boosters a bagged candidate averages (row and column subsampling differ)."""


class BaggedBoosterPredictor:
    """The mean of :data:`BAG_SEEDS` Poisson boosters that differ only in their random seed."""

    def __init__(self, stat: str, columns: Sequence[str], fit: pd.DataFrame) -> None:
        """Fit one booster per seed."""
        self.parts = [BoosterPredictor(stat, columns, fit, "poisson", seed) for seed in BAG_SEEDS]

    def __call__(self, rows: pd.DataFrame) -> FloatArray:
        """The average predicted mean of each row."""
        return np.asarray(np.mean([part(rows) for part in self.parts], axis=0), dtype=float)

    def importance(self) -> pd.Series[float]:
        """The boosters' gain shares, averaged."""
        total = pd.concat([part.importance() for part in self.parts], axis=1).mean(axis=1)
        return total.astype(float)


class ComponentsPredictor:
    """PRA's mean as the sum of the component stats' means (each a ``lightgbm poisson all``)."""

    def __init__(self, market: PropMarket, columns: Sequence[str], fit: pd.DataFrame) -> None:
        """Fit one booster per component stat."""
        self.parts = [BoosterPredictor(stat, columns, fit, "poisson") for stat in market.components]

    def __call__(self, rows: pd.DataFrame) -> FloatArray:
        """The predicted mean of each row."""
        return np.asarray(sum(part(rows) for part in self.parts), dtype=float)

    def importance(self) -> pd.Series[float]:
        """The components' gain shares, averaged."""
        total = pd.concat([part.importance() for part in self.parts], axis=1).mean(axis=1)
        return total.astype(float)


def fit_mean(
    chosen: PropCandidate,
    market: PropMarket,
    fit: pd.DataFrame,
    allowed: Sequence[str],
    columns: Sequence[str] | None = None,
) -> MeanPredictor:
    """Fit ``chosen``'s mean model on ``fit`` (baselines fit nothing).

    ``columns`` replaces the candidate's feature set (for the input-group ablation only).
    """
    stat = market.stat
    kinds: dict[str, Callable[[], MeanPredictor]] = {
        "season_average": lambda: _season_average(stat),
        "recent_average": lambda: _recent_average(stat),
        "minutes_x_rate": lambda: _minutes_x_rate(stat),
    }
    if chosen.kind in kinds:
        return kinds[chosen.kind]()
    if chosen.kind == "bayes_rate":
        return _bayes_rate(stat)
    name = chosen.feature_set_name(market)
    if columns is None:
        if name is None:
            raise ValueError(f"{chosen.name} has no feature set")
        columns = build_player_feature_set(name, list(allowed)).columns
    fitted: dict[str, Callable[[Sequence[str]], MeanPredictor]] = {
        "poisson_glm": lambda used: GlmPredictor(stat, used, fit),
        "lightgbm_poisson": lambda used: BoosterPredictor(stat, used, fit, "poisson"),
        "lightgbm_tweedie": lambda used: BoosterPredictor(stat, used, fit, "tweedie"),
        "lightgbm_poisson_bagged": lambda used: BaggedBoosterPredictor(stat, used, fit),
    }
    if chosen.kind in fitted:
        return fitted[chosen.kind](columns)
    if chosen.kind == "searched":
        return _searched(market, name, columns, fit)
    if chosen.kind == "pymc":
        from src.modeling.prop_bayes import HierarchicalPredictor  # deferred: PyMC

        return HierarchicalPredictor(stat, columns, fit)
    return ComponentsPredictor(market, columns, fit)


def _searched(
    market: PropMarket, feature_set: str | None, columns: Sequence[str], fit: pd.DataFrame
) -> MeanPredictor:
    """The saved search's winner for ``market``, refit on ``fit``."""
    from src.modeling import prop_search  # deferred: prop_search imports this module

    if feature_set is None:
        raise ValueError("a searched candidate needs a feature set")
    result = prop_search.load_prop_search(market.name, feature_set, columns)
    return prop_search.SearchedPredictor(market.stat, columns, fit, result)


def search_fingerprint(market: PropMarket, chosen: PropCandidate, columns: Sequence[str]) -> str:
    """The saved search's fingerprint for a searched candidate (empty for every other kind)."""
    from src.modeling import prop_search  # deferred: prop_search imports this module

    name = chosen.feature_set_name(market)
    if chosen.kind != "searched" or name is None:
        return ""
    return prop_search.load_prop_search(market.name, name, columns).fingerprint()


# ---------------------------------------------------------------------------
# Walk-forward
# ---------------------------------------------------------------------------
AlphaPredictor = Callable[[pd.DataFrame], FloatArray]
"""``rows -> dispersion`` for each row."""


class ScaledPredictor:
    """A mean model whose predictions are multiplied by one factor (the recalibration)."""

    def __init__(self, base: MeanPredictor, scale: float) -> None:
        """Wrap ``base``; ``scale`` multiplies every prediction."""
        self.base = base
        self.scale = scale

    def __call__(self, rows: pd.DataFrame) -> FloatArray:
        """The rescaled mean of each row."""
        return np.asarray(self.base(rows) * self.scale, dtype=float)

    def importance(self) -> pd.Series[float]:
        """The wrapped model's input weights."""
        weights: pd.Series[float] = getattr(self.base, "importance")()  # noqa: B009
        return weights


MOMENT_TARGET_LIMITS: Final[tuple[float, float]] = (-1.0, 10.0)
"""Each row's moment estimate of the dispersion, ``((y - mean)^2 - mean) / mean^2``, is clipped
here before the dispersion booster fits it: one wild game must not set a player's spread."""
PLAYER_DISPERSION_PRIOR_ROWS: Final[float] = 30.0
"""Idea 171: a player's dispersion factor is shrunk toward 1 as if he had this many rows at 1."""
PLAYER_FACTOR_LIMITS: Final[tuple[float, float]] = (0.25, 4.0)
MINUTES_QUANTILES: Final[tuple[float, float]] = (0.1, 0.9)
"""Ideas 121 and 129: the minutes model's spread is its 90th minus its 10th percentile."""
MINUTES_SPREAD_BINS: Final[int] = 5
MINUTES_SPREAD_GROUPS: Final[tuple[str, ...]] = (
    "minutes",
    "role",
    "teammates_out",
    "schedule",
    "game_type",
    "team_context",
    "bio",
)
"""The input groups the minutes model reads (with the new player columns when they exist)."""
MINUTES_SPREAD_EXTRA: Final[tuple[str, ...]] = (
    "vac_min_same_bucket",
    "ww_min",
    "role_shift",
    "role_run",
    "games_since_return",
    "last_absence_games",
)
MINUTES_LABEL: Final[str] = "min_actual"


class MinutesSpread:
    """Ideas 121 and 129: two quantile boosters on minutes; ``rows -> q90 - q10`` (minutes)."""

    def __init__(self, fit: pd.DataFrame, allowed: Sequence[str]) -> None:
        """Fit both quantiles on ``fit``'s played rows, from the allowed minutes inputs."""
        grouped = [c for g in MINUTES_SPREAD_GROUPS for c in PLAYER_INPUT_GROUPS[g]]
        wanted = [*grouped, *MINUTES_SPREAD_EXTRA]
        self.columns = [c for c in wanted if c in fit.columns and c in allowed]
        rows = fit[fit[MINUTES_LABEL].notna()]
        self.boosters = [
            LGBMRegressor(
                objective="quantile",
                alpha=quantile,
                n_estimators=200,
                learning_rate=0.05,
                num_leaves=31,
                min_child_samples=500,
                random_state=SEED,
                n_jobs=get_settings().runtime.n_jobs,
                verbose=-1,
            ).fit(rows[self.columns], rows[MINUTES_LABEL].to_numpy(dtype=float))
            for quantile in MINUTES_QUANTILES
        ]

    def __call__(self, rows: pd.DataFrame) -> FloatArray:
        """Each row's predicted 10th-to-90th percentile range of minutes."""
        low, high = (np.asarray(b.predict(rows[self.columns]), dtype=float) for b in self.boosters)
        spread: FloatArray = np.maximum(high - low, 0.0)
        return spread


def minutes_spread_dispersion(
    base_for: AlphaPredictor,
    spread_for: MinutesSpread,
    calibration: pd.DataFrame,
    moment: FloatArray,
    scoped: npt.NDArray[np.bool_],
) -> AlphaPredictor:
    """The base dispersion times a factor per quintile of the minutes spread (ideas 121, 129).

    Each quintile's factor is its rows' mean moment estimate over their mean base dispersion,
    computed like :func:`player_factors` (with the quintile as the "player").
    """
    spread = spread_for(calibration[scoped])
    edges = dist.bin_edges(spread, MINUTES_SPREAD_BINS)
    bins = np.digitize(spread, edges).astype(np.int64)
    factors = player_factors(bins, moment, base_for(calibration[scoped]))

    def alpha_for(rows: pd.DataFrame) -> FloatArray:
        keys = np.digitize(spread_for(rows), edges)
        factor = np.array([factors.get(int(k), 1.0) for k in keys], dtype=float)
        alphas: FloatArray = np.clip(base_for(rows) * factor, dist.MIN_ALPHA, dist.MAX_ALPHA)
        return alphas

    return alpha_for


class Layer(NamedTuple):
    """What a dispersion layer (``*_minutes``, ``*_joint``, ``*_zero``) is fitted from."""

    market: PropMarket
    train: pd.DataFrame
    fit: pd.DataFrame
    calibration: pd.DataFrame
    scoped: npt.NDArray[np.bool_]
    allowed: Sequence[str]

    def actual(self) -> FloatArray:
        """The calibration slice's in-scope outcomes."""
        return self.calibration[self.market.stat].to_numpy(dtype=float)[self.scoped]


def _minutes_layer(
    layer: Layer, base_mean: MeanPredictor, base_for: AlphaPredictor
) -> AlphaPredictor:
    """Ideas 121, 129: :func:`minutes_spread_dispersion` on the base distribution."""
    rows = layer.calibration[layer.scoped]
    moment = moment_dispersion(layer.actual(), np.maximum(base_mean(rows), 1e-3))
    spread = MinutesSpread(layer.fit, layer.allowed)
    return minutes_spread_dispersion(base_for, spread, layer.calibration, moment, layer.scoped)


ZERO_START: Final[float] = 0.02
"""The extra share of zeros each decile's fit starts from (idea 161)."""


class ZeroInflatedAlpha:
    """Idea 161: the base dispersion times a factor, plus a share of extra zeros, by decile.

    Both come from expected minutes' decile on the calibration slice; :meth:`zero` gives each
    row's share (the predictions carry it as ``zero``).
    """

    def __init__(
        self, base_for: AlphaPredictor, edges: FloatArray, zeros: FloatArray, scales: FloatArray
    ) -> None:
        """Hold the deciles' edges, shares and factors."""
        self.base_for, self.edges, self.zeros, self.scales = base_for, edges, zeros, scales

    def _bins(self, rows: pd.DataFrame) -> npt.NDArray[np.intp]:
        values = rows["exp_min"].to_numpy(dtype=float)
        filled = np.where(np.isnan(values), np.nanmedian(values), values)
        return np.digitize(filled, self.edges)

    def __call__(self, rows: pd.DataFrame) -> FloatArray:
        """Each row's dispersion of the negative binomial part."""
        alphas: FloatArray = np.clip(
            self.base_for(rows) * self.scales[self._bins(rows)], dist.MIN_ALPHA, dist.MAX_ALPHA
        )
        return alphas

    def zero(self, rows: pd.DataFrame) -> FloatArray:
        """Each row's extra share of zeros."""
        shares: FloatArray = self.zeros[self._bins(rows)]
        return shares


def _fit_zero(actual: FloatArray, mean: FloatArray, alpha: FloatArray) -> tuple[float, float]:
    """The (extra zero share, dispersion factor) that maximise the zero-inflated likelihood."""

    def loss(point: FloatArray) -> float:
        share = dist.MAX_ZERO / (1.0 + np.exp(-point[0]))
        spread = alpha * np.exp(point[1])
        return float(-dist.zero_inflated_log_likelihood(actual, mean, spread, share).sum())

    start = np.array([np.log(ZERO_START / (dist.MAX_ZERO - ZERO_START)), 0.0])
    fitted = minimize(loss, start, method="Nelder-Mead", options={"xatol": 1e-4, "fatol": 1e-3})
    return float(dist.MAX_ZERO / (1.0 + np.exp(-fitted.x[0]))), float(np.exp(fitted.x[1]))


def _zero_layer(layer: Layer, base_mean: MeanPredictor, base_for: AlphaPredictor) -> AlphaPredictor:
    """Idea 161: :class:`ZeroInflatedAlpha` fitted on the calibration slice's in-scope rows."""
    rows = layer.calibration[layer.scoped]
    actual = layer.actual()
    mean = np.maximum(base_mean(rows), dist.MIN_MEAN)
    alpha = base_for(rows)
    edges = dist.bin_edges(rows["exp_min"], DISPERSION_BINS)
    bins = np.digitize(rows["exp_min"].to_numpy(dtype=float), edges)
    pooled = _fit_zero(actual, mean, alpha)
    zeros, scales = np.full(len(edges) + 1, pooled[0]), np.full(len(edges) + 1, pooled[1])
    for number in range(len(zeros)):
        chosen = bins == number
        if chosen.sum() >= MIN_BIN_ROWS:
            zeros[number], scales[number] = _fit_zero(actual[chosen], mean[chosen], alpha[chosen])
    return ZeroInflatedAlpha(base_for, edges, zeros, scales)


JOINT_COMPONENT_MODELS: Final[dict[str, str]] = {
    "pts": (
        "lightgbm poisson all+engineered+position_out+with_without+role_shift+shooting"
        "+return_ramp mean-binned player-dispersion minutes-spread"
    ),
    "reb": "lightgbm poisson all+pos+engineered binned minutes-spread",
    "ast": "lightgbm poisson all+pos+engineered binned",
}
"""The component models the joint PRA dispersion is built from (idea 165): the models adopted for
points, rebounds and assists when it was registered (2026-11-17), fixed so its runs stay valid."""
JOINT_BINS: Final[int] = 5
"""Expected-minutes bins for the components' residual correlations."""


class JointAlpha:
    """Idea 165: PRA's dispersion from its components' variances and residual correlations."""

    def __init__(
        self,
        parts: Sequence[tuple[MeanPredictor, AlphaPredictor]],
        mean_for: MeanPredictor,
        edges: FloatArray,
        correlations: dict[tuple[int, int], FloatArray],
    ) -> None:
        """Hold the fitted components, PRA's mean and the correlations by bin."""
        self.parts, self.mean_for = parts, mean_for
        self.edges, self.correlations = edges, correlations

    def variance(self, rows: pd.DataFrame) -> FloatArray:
        """Each row's variance of the sum of the components."""
        means = [np.maximum(mean(rows), dist.MIN_MEAN) for mean, _ in self.parts]
        sds = [
            np.sqrt(m + alpha(rows) * m**2) for m, (_, alpha) in zip(means, self.parts, strict=True)
        ]
        values = rows["exp_min"].to_numpy(dtype=float)
        bins = np.digitize(np.where(np.isnan(values), np.nanmedian(values), values), self.edges)
        total: FloatArray = np.asarray(sum(sd**2 for sd in sds), dtype=float)
        for (i, j), by_bin in self.correlations.items():
            total = total + 2.0 * by_bin[bins] * sds[i] * sds[j]
        return total

    def __call__(self, rows: pd.DataFrame) -> FloatArray:
        """Each row's negative binomial dispersion matching that variance at PRA's mean."""
        mean = np.maximum(self.mean_for(rows), dist.MIN_MEAN)
        alphas: FloatArray = np.clip(
            (self.variance(rows) - mean) / mean**2, dist.MIN_ALPHA, dist.MAX_ALPHA
        )
        return alphas


def _joint_layer(
    layer: Layer, base_mean: MeanPredictor, base_for: AlphaPredictor
) -> AlphaPredictor:
    """Idea 165: :class:`JointAlpha`, with correlations from the calibration slice.

    Raises:
        ValueError: If the market has no components.
    """
    del base_for
    if not layer.market.components:
        raise ValueError(f"{layer.market.name} has no components to join")
    by_stat = {market.stat: market for market in MARKETS.values()}
    parts = [
        fit_distribution(candidate(JOINT_COMPONENT_MODELS[stat]), by_stat[stat], layer.train,
                         layer.allowed)
        for stat in layer.market.components
    ]  # fmt: skip
    rows = layer.calibration[layer.scoped]
    edges = dist.bin_edges(rows["exp_min"], JOINT_BINS)
    bins = np.digitize(rows["exp_min"].to_numpy(dtype=float), edges)
    residuals = []
    for stat, (mean_for, alpha_for) in zip(layer.market.components, parts, strict=True):
        mean = np.maximum(mean_for(rows), dist.MIN_MEAN)
        sd = np.sqrt(mean + alpha_for(rows) * mean**2)
        residuals.append((rows[stat].to_numpy(dtype=float) - mean) / sd)
    correlations: dict[tuple[int, int], FloatArray] = {}
    for i in range(len(parts)):
        for j in range(i + 1, len(parts)):
            correlations[(i, j)] = np.array(
                [_correlation(residuals[i][bins == b], residuals[j][bins == b])
                 for b in range(len(edges) + 1)]
            )  # fmt: skip
    return JointAlpha(parts, base_mean, edges, correlations)


def _correlation(first: FloatArray, second: FloatArray) -> float:
    """The uncentred correlation of two standardised residual series (0 without rows)."""
    scale = float(np.sqrt((first**2).sum() * (second**2).sum()))
    return float((first * second).sum() / scale) if scale > 0 else 0.0


DISPERSION_LAYERS: Final[
    dict[str, Callable[[Layer, MeanPredictor, AlphaPredictor], AlphaPredictor]]
] = {"_zero": _zero_layer, "_joint": _joint_layer, "_minutes": _minutes_layer}
"""Dispersion suffixes fitted on top of the base dispersion, outermost first."""


def moment_dispersion(actual: FloatArray, mean: FloatArray) -> FloatArray:
    """Each row's (clipped) moment estimate of the negative binomial ``alpha``."""
    raw = ((actual - mean) ** 2 - mean) / np.maximum(mean, dist.MIN_MEAN) ** 2
    low, high = MOMENT_TARGET_LIMITS
    clipped: FloatArray = np.clip(raw, low, high)
    return clipped


def dispersion_inputs(rows: pd.DataFrame, mean: FloatArray, stat: str) -> pd.DataFrame:
    """What the dispersion booster reads: the log mean, minutes, their spread and the stat's."""
    return pd.DataFrame(
        {
            "log_mean": np.log(np.maximum(mean, dist.MIN_MEAN)),
            "exp_min": rows["exp_min"].to_numpy(dtype=float),
            "min_sd10": rows["min_sd10"].to_numpy(dtype=float),
            "stat_sd20": rows[f"{stat}_sd20"].to_numpy(dtype=float),
            "n_prior": rows["n_prior"].to_numpy(dtype=float),
        }
    )


def modeled_dispersion(
    calibration: pd.DataFrame,
    mean: FloatArray,
    stat: str,
    scoped: npt.NDArray[np.bool_],
    predictor: MeanPredictor,
) -> AlphaPredictor:
    """Idea 162: a shallow booster on each scoring row's moment estimate of ``alpha``."""
    actual = calibration[stat].to_numpy(dtype=float)[scoped]
    target = moment_dispersion(actual, mean[scoped])
    booster = LGBMRegressor(
        n_estimators=200,
        learning_rate=0.05,
        num_leaves=15,
        min_child_samples=2000,
        random_state=SEED,
        n_jobs=get_settings().runtime.n_jobs,
        verbose=-1,
    )
    booster.fit(dispersion_inputs(calibration[scoped], mean[scoped], stat), target)

    def alpha_for(rows: pd.DataFrame) -> FloatArray:
        inputs = dispersion_inputs(rows, np.maximum(predictor(rows), dist.MIN_MEAN), stat)
        predicted = np.asarray(booster.predict(inputs), dtype=float)
        alphas: FloatArray = np.clip(predicted, 1e-3, dist.MAX_ALPHA)
        return alphas

    return alpha_for


def player_factors(
    players: npt.NDArray[np.int64], moment: FloatArray, base: FloatArray
) -> dict[int, float]:
    """Idea 171: each player's dispersion relative to the base, shrunk toward 1.

    ``factor = (n * mean(moment) / mean(base) + K) / (n + K)``, with ``K`` =
    :data:`PLAYER_DISPERSION_PRIOR_ROWS`, clipped to :data:`PLAYER_FACTOR_LIMITS`.
    """
    table = pd.DataFrame({"player": players, "moment": moment, "base": base})
    grouped = table.groupby("player").agg(
        n=("moment", "size"), m=("moment", "mean"), b=("base", "mean")
    )
    ratio = grouped["m"] / grouped["b"].clip(lower=1e-6)
    prior = PLAYER_DISPERSION_PRIOR_ROWS
    factor = ((grouped["n"] * ratio + prior) / (grouped["n"] + prior)).clip(*PLAYER_FACTOR_LIMITS)
    ids, values = factor.index.to_numpy(dtype=np.int64), factor.to_numpy(dtype=float)
    return {int(player): float(value) for player, value in zip(ids, values, strict=True)}


def dispersion_model(
    chosen: PropCandidate,
    calibration: pd.DataFrame,
    mean: FloatArray,
    stat: str,
    predictor: MeanPredictor | None = None,
) -> AlphaPredictor:
    """Fit the dispersion on the calibration slice's scoring population; return its predictor.

    ``binned_mean`` bins by the predicted mean, so it needs ``predictor`` to place new rows (as do
    ``modeled`` and ``binned_mean_player``). A ``*_player`` dispersion is the binned one times a
    per-player factor (:func:`player_factors`); a player not in the calibration slice gets 1.
    """
    scoped = in_scope(calibration, chosen.min_expected_minutes or MIN_EXPECTED_MINUTES).to_numpy()
    if chosen.dispersion == "modeled":
        if predictor is None:
            raise ValueError("a modeled dispersion needs the mean model")
        return modeled_dispersion(calibration, mean, stat, scoped, predictor)
    if chosen.dispersion in ("binned_player", "binned_mean_player"):
        plain = "binned" if chosen.dispersion == "binned_player" else "binned_mean"
        base_for = dispersion_model(
            chosen.model_copy(update={"dispersion": plain}), calibration, mean, stat, predictor
        )
        actual = calibration[stat].to_numpy(dtype=float)[scoped]
        factors = player_factors(
            calibration["player_id"].to_numpy(dtype=np.int64)[scoped],
            moment_dispersion(actual, mean[scoped]),
            base_for(calibration[scoped]),
        )

        def with_player(rows: pd.DataFrame) -> FloatArray:
            factor = rows["player_id"].map(factors).fillna(1.0).to_numpy(dtype=float)
            alphas: FloatArray = np.clip(base_for(rows) * factor, dist.MIN_ALPHA, dist.MAX_ALPHA)
            return alphas

        return with_player
    actual = calibration[stat].to_numpy(dtype=float)[scoped]
    fitted = mean[scoped]
    if chosen.dispersion == "global" or scoped.sum() < DISPERSION_BINS * MIN_BIN_ROWS:
        alpha = dist.fit_dispersion(actual, fitted)
        return lambda rows: np.full(len(rows), alpha)
    if chosen.dispersion == "binned_mean":
        if predictor is None:
            raise ValueError("a mean-binned dispersion needs the mean model")
        edges = dist.bin_edges(fitted, DISPERSION_BINS)
        by_mean = dist.fit_dispersion_binned(actual, fitted, fitted, edges)
        return lambda rows: dist.dispersion_for(predictor(rows), edges, by_mean)
    key = calibration["exp_min"].to_numpy(dtype=float)[scoped]
    edges = dist.bin_edges(key, DISPERSION_BINS)
    alphas = dist.fit_dispersion_binned(actual, fitted, key, edges)
    return lambda rows: dist.dispersion_for(rows["exp_min"], edges, alphas)


def fit_distribution(
    chosen: PropCandidate,
    market: PropMarket,
    train: pd.DataFrame,
    allowed: Sequence[str],
    columns: Sequence[str] | None = None,
) -> tuple[MeanPredictor, AlphaPredictor]:
    """Fit the mean on the first 80% of ``train`` (in time order) and the rest on the last 20%.

    The calibration slice sets the dispersion and, for a ``recalibrate`` candidate, the factor
    that makes the mean sum to the actual total on its scoring rows.
    """
    split = int(len(train) * (1 - CALIBRATION_FRACTION))
    fit, calibration = train.iloc[:split], train.iloc[split:]
    for suffix, layer in DISPERSION_LAYERS.items():
        if chosen.dispersion.endswith(suffix):
            base = cast(Dispersion, chosen.dispersion.removesuffix(suffix))
            plain = chosen.model_copy(update={"dispersion": base})
            base_mean, base_for = fit_distribution(plain, market, train, allowed, columns)
            floor = chosen.min_expected_minutes or MIN_EXPECTED_MINUTES
            scoped = in_scope(calibration, floor).to_numpy()
            layered = Layer(market, train, fit, calibration, scoped, allowed)
            return base_mean, layer(layered, base_mean, base_for)
    predictor: MeanPredictor = fit_mean(chosen, market, fit, allowed, columns)
    mean = np.maximum(predictor(calibration), 1e-3)
    if chosen.recalibrate:
        floor = chosen.min_expected_minutes or MIN_EXPECTED_MINUTES
        scoped = in_scope(calibration, floor).to_numpy()
        scale = float(calibration[market.stat].to_numpy(dtype=float)[scoped].sum())
        scale /= float(mean[scoped].sum())
        predictor = ScaledPredictor(predictor, scale)
        mean = mean * scale
    return predictor, dispersion_model(chosen, calibration, mean, market.stat, predictor)


def fold_predictions(
    frame: pd.DataFrame,
    market: PropMarket,
    chosen: PropCandidate,
    test_season: int,
    allowed: Sequence[str],
    columns: Sequence[str] | None = None,
) -> pd.DataFrame:
    """Fit on every earlier season and predict one test season.

    Raises:
        ValueError: If the test season has no earlier season to train on.
    """
    floor = chosen.min_expected_minutes
    played = frame["n_prior"] >= 1
    if floor is not None:
        played = played & (frame["exp_min"] >= floor)
    train = frame[(frame["season"] < test_season) & played]
    test = frame[(frame["season"] == test_season) & played]
    if train.empty:
        raise ValueError(f"season {test_season} has no earlier season to train on")
    predictor, alpha_for = fit_distribution(chosen, market, train, allowed, columns)
    mean = np.maximum(predictor(test), dist.MIN_MEAN)
    zero = {"zero": alpha_for.zero(test)} if isinstance(alpha_for, ZeroInflatedAlpha) else {}
    return pd.DataFrame(
        {
            "season": test["season"].to_numpy(),
            "game_date": test["game_date"].to_numpy(),
            "game_id": test["game_id"].to_numpy(),
            "player_id": test["player_id"].to_numpy(),
            "mean": mean,
            "alpha": alpha_for(test),
            "actual": test[market.stat].to_numpy(dtype=float),
            "exp_min": test["exp_min"].to_numpy(dtype=float),
            "n_prior": test["n_prior"].to_numpy(),
            "in_scope": in_scope(test, floor or MIN_EXPECTED_MINUTES).to_numpy(),
            **zero,
        }
    )


def frame_fingerprint(frame: pd.DataFrame, columns: Sequence[str] = ()) -> str:
    """A short hash of the frame's rows and labels, so a saved run is reused only for its data.

    The columns added since 2026-11-02 (:data:`EXTRA_GROUPS`) also contribute a digest of their
    values, because a rebuilt table can change them without changing its rows or labels; the
    older columns keep the short form, so their saved runs stay valid. From
    :data:`FULL_FINGERPRINT_VERSION` of :data:`MODEL_VERSION` on (the next bump, which discards
    every saved run anyway), every column used is digested, so no rebuilt input can be missed.
    """
    labels = int(frame[["pts", "reb", "ast"]].sum().sum())
    text = f"{len(frame)}-{frame['game_id'].iloc[-1]}-{labels}"
    newer = sorted({c for group in EXTRA_GROUPS.values() for c in group} & set(columns))
    if int(MODEL_VERSION) >= FULL_FINGERPRINT_VERSION:
        newer = sorted(set(columns) & set(frame.columns))
    if newer:
        values = pd.util.hash_pandas_object(frame[newer], index=False).to_numpy()
        text += f"-{hashlib.sha1(values.tobytes()).hexdigest()[:10]}"
    return text


def cache_path(
    market: PropMarket,
    chosen: PropCandidate,
    seasons: Sequence[int],
    fingerprint: str,
    columns: Sequence[str],
    extra: str = "",
) -> Path:
    """Where a walk-forward run is saved, keyed by everything that determines it.

    ``extra`` adds what else a run depends on (a searched candidate's saved search).
    """
    text = (
        f"{MODEL_VERSION}|{chosen.model_dump_json()}|{list(seasons)}|{fingerprint}|{list(columns)}"
        f"|{market.stat}"
    )
    key = hashlib.sha1((text + (f"|{extra}" if extra else "")).encode()).hexdigest()[:12]
    slug = chosen.name.replace(" ", "_")
    return (
        get_settings().paths.data_dir
        / CACHE_SUBDIRECTORY
        / market.name
        / f"{slug}__{seasons[0]}-{seasons[-1]}__{key}.parquet"
    )


def predictions_for(
    frame: pd.DataFrame,
    market: PropMarket,
    chosen: PropCandidate,
    test_seasons: Sequence[int],
    allowed: Sequence[str],
    use_cache: bool = True,
) -> pd.DataFrame:
    """Out-of-sample mean and dispersion for every player-game of ``test_seasons``.

    A saved run for the same candidate, seasons, columns and data is reused.
    """
    name = chosen.feature_set_name(market)
    columns = build_player_feature_set(name, list(allowed)).columns if name else ()
    extra = search_fingerprint(market, chosen, columns)
    path = cache_path(
        market, chosen, test_seasons, frame_fingerprint(frame, columns), columns, extra
    )
    if use_cache and path.exists():
        return pd.read_parquet(path)
    folds = []
    for season in test_seasons:
        logger.info("%s / %s: season %d", market.name, chosen.name, season)
        folds.append(fold_predictions(frame, market, chosen, season, allowed))
    predictions = pd.concat(folds, ignore_index=True)
    if use_cache:
        path.parent.mkdir(parents=True, exist_ok=True)
        predictions.to_parquet(path)
    return predictions


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------
class PropScore(BaseModel):
    """Out-of-sample scores of one candidate on the scoring population."""

    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")

    rows: int
    crps: float
    mae: float
    rmse: float
    deviance: float
    log_score: float
    bias: float
    coverage_80: float
    coverage_80_expected: float


DISTRIBUTION_COLUMNS: Final[tuple[str, ...]] = ("mean", "alpha", "zero")
"""The prediction columns that define a row's distribution (``zero`` only for ``*_zero``)."""


def zero_share(predictions: pd.DataFrame) -> FloatArray | None:
    """The rows' extra share of zeros (a ``*_zero`` candidate's ``zero`` column), else ``None``."""
    if "zero" not in predictions.columns:
        return None
    return predictions["zero"].to_numpy(dtype=float)


def row_crps(predictions: pd.DataFrame, market: PropMarket) -> FloatArray:
    """Each row's discrete CRPS."""
    return dist.rps(
        predictions["actual"],
        predictions["mean"],
        predictions["alpha"],
        market.cap,
        zero_share(predictions),
    )


def score_predictions(predictions: pd.DataFrame, market: PropMarket) -> PropScore:
    """Score the scoring-population rows of ``predictions``."""
    scoped = predictions[predictions["in_scope"]]
    actual, mean, alpha = scoped["actual"], scoped["mean"], scoped["alpha"]
    zero = zero_share(scoped)
    observed, expected = dist.interval_coverage(actual, mean, alpha, 0.8, zero)
    return PropScore(
        rows=len(scoped),
        crps=float(row_crps(scoped, market).mean()),
        mae=float(np.abs(dist.median(mean, alpha, zero) - actual).mean()),
        rmse=float(np.sqrt(((mean - actual) ** 2).mean())),
        deviance=float(dist.poisson_deviance(actual, mean).mean()),
        log_score=float(dist.log_score(actual, mean, alpha, zero).mean()),
        bias=float((mean - actual).mean()),
        coverage_80=observed,
        coverage_80_expected=expected,
    )


def season_report(predictions: pd.DataFrame, market: PropMarket) -> pd.DataFrame:
    """Scores by season on the scoring population."""
    rows = []
    for season, group in predictions[predictions["in_scope"]].groupby("season"):
        rows.append({"season": season, **score_predictions(group, market).model_dump()})
    return pd.DataFrame(rows).set_index("season")


def paired_crps(
    baseline: pd.DataFrame, challenger: pd.DataFrame, market: PropMarket
) -> PairedBrierComparison:
    """Challenger-minus-baseline CRPS on the same scoring rows (negative = challenger better)."""
    keys = ["game_id", "player_id"]
    shape = [c for c in DISTRIBUTION_COLUMNS if c in challenger.columns]
    theirs = challenger[[*keys, *shape]].rename(columns={c: f"{c}_challenger" for c in shape})
    baseline_frame = baseline[baseline["in_scope"]].merge(theirs, on=keys)
    challenger_frame = baseline_frame.drop(
        columns=[c for c in DISTRIBUTION_COLUMNS if c in baseline_frame.columns]
    ).rename(columns={f"{c}_challenger": c for c in shape})
    return paired_loss_difference(
        row_crps(baseline_frame, market),
        row_crps(challenger_frame, market),
        baseline_frame["game_date"],
        baseline_frame["season"],
    )


class PropCandidateScore(BaseModel):
    """One candidate's choice-season score and its gain on the baseline."""

    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")

    name: str
    score: PropScore
    crps_vs_baseline: float
    """Candidate minus baseline mean CRPS (negative = better)."""
    seasons_better: int
    seasons: int


def choose(
    frame: pd.DataFrame,
    market: PropMarket,
    allowed: Sequence[str],
    candidates: Sequence[PropCandidate] | None = None,
    seasons: Sequence[int] = SELECTION_SEASONS,
    use_cache: bool = True,
) -> list[PropCandidateScore]:
    """Score every candidate on ``seasons`` (the choice seasons), best CRPS first."""
    chosen_set = tuple(candidates) if candidates is not None else candidates_for(market)
    own_baseline = baseline_name(chosen_set[0].name)
    runs = {
        c.name: predictions_for(frame, market, c, seasons, allowed, use_cache) for c in chosen_set
    }
    baseline = runs.get(own_baseline)
    if baseline is None:
        baseline = predictions_for(frame, market, candidate(own_baseline), seasons, allowed)
    base_by_season = season_report(baseline, market)["crps"]
    base_crps = score_predictions(baseline, market).crps
    results = []
    for name, predictions in runs.items():
        score = score_predictions(predictions, market)
        by_season = season_report(predictions, market)["crps"]
        results.append(
            PropCandidateScore(
                name=name,
                score=score,
                crps_vs_baseline=score.crps - base_crps,
                seasons_better=int((by_season < base_by_season).sum()),
                seasons=len(by_season),
            )
        )
    return sorted(results, key=lambda result: result.score.crps)


class PropVerdict(BaseModel):
    """A challenger against the baseline on both season sets."""

    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")

    name: str
    selection: PairedBrierComparison
    confirmation: PairedBrierComparison
    selection_ok: bool
    confirmation_ok: bool

    def adopt(self) -> bool:
        """Adopted only if the rule holds on the choice seasons and the confirmation seasons."""
        return self.selection_ok and self.confirmation_ok


def confirm(
    frame: pd.DataFrame, market: PropMarket, allowed: Sequence[str], name: str
) -> tuple[pd.DataFrame, PairedBrierComparison]:
    """Run ``name`` and the baseline on the confirmation seasons and compare them.

    Returns:
        The challenger's predictions and its paired CRPS difference from the baseline.
    """
    base = predictions_for(
        frame, market, candidate(baseline_name(name)), CONFIRMATION_SEASONS, allowed
    )
    challenger = predictions_for(frame, market, candidate(name), CONFIRMATION_SEASONS, allowed)
    return challenger, paired_crps(base, challenger, market)


def compare(
    frame: pd.DataFrame,
    market: PropMarket,
    allowed: Sequence[str],
    name: str,
    against: str | None = None,
) -> PropVerdict:
    """The adoption rule for ``name`` on both season sets, against ``against``.

    ``against`` defaults to the family's baseline; pass the adopted model to ask whether a
    challenger should replace it.
    """
    reference = against or baseline_name(name)
    comparisons: dict[str, tuple[PairedBrierComparison, bool]] = {}
    for label, seasons in (
        ("selection", SELECTION_SEASONS),
        ("confirmation", CONFIRMATION_SEASONS),
    ):
        base = predictions_for(frame, market, candidate(reference), seasons, allowed)
        challenger = predictions_for(frame, market, candidate(name), seasons, allowed)
        difference = paired_crps(base, challenger, market)
        gain = market.min_gain_share * score_predictions(base, market).crps
        comparisons[label] = (difference, difference.meets_adoption_rule(min_gain=gain))
    return PropVerdict(
        name=name,
        selection=comparisons["selection"][0],
        confirmation=comparisons["confirmation"][0],
        selection_ok=comparisons["selection"][1],
        confirmation_ok=comparisons["confirmation"][1],
    )


def restrict(predictions: pd.DataFrame, floor: float) -> pd.DataFrame:
    """The rows of ``predictions`` for players expected to play at least ``floor`` minutes, scored."""
    keep = predictions["exp_min"] >= floor
    return predictions[keep].assign(in_scope=predictions.loc[keep, "in_scope"])


def versus_general(
    frame: pd.DataFrame,
    market: PropMarket,
    allowed: Sequence[str],
    name: str,
    general: str,
    seasons: Sequence[int],
) -> PairedBrierComparison:
    """A 20+ minute model against the all-players model ``general`` on the same 20+ rows.

    Both predict the same players (expected minutes at the floor or above, five earlier
    appearances); the difference is whether training on only those players helps. Negative means
    the dedicated model is better.

    Raises:
        ValueError: If ``name`` is not a population-floor candidate.
    """
    floor = candidate(name).min_expected_minutes
    if floor is None:
        raise ValueError(f"{name} has no population floor")
    dedicated = predictions_for(frame, market, candidate(name), seasons, allowed)
    everyone = restrict(predictions_for(frame, market, candidate(general), seasons, allowed), floor)
    return paired_crps(everyone, dedicated, market)


# ---------------------------------------------------------------------------
# Against the book
# ---------------------------------------------------------------------------
def load_lines(
    connection: duckdb.DuckDBPyConnection, market: PropMarket, seasons: Sequence[int] = ODDS_SEASONS
) -> pd.DataFrame:
    """The closing consensus lines of players who played (voids and pushes are not bets)."""
    listed = ", ".join(str(season) for season in seasons)
    return connection.execute(
        f"""SELECT game_id, player_id, season, game_date, consensus_line, p_over_novig, n_books,
                   median_over_decimal, median_under_decimal, best_over_american,
                   best_under_american, actual, outcome
            FROM platinum.player_prop_lines
            WHERE market_key = '{market.market_key}' AND outcome IN ('over', 'under')
              AND season IN ({listed})
            ORDER BY game_id, player_id"""
    ).df()


def with_book(predictions: pd.DataFrame, lines: pd.DataFrame) -> pd.DataFrame:
    """Predictions joined to the closing line, with the model's and the book's P(over)."""
    keys = ["game_id", "player_id"]
    joined = lines.merge(
        predictions.drop(columns=["season", "game_date", "actual"]), on=keys, how="inner"
    )
    joined["model_p_over"] = dist.p_over_no_push(
        joined["mean"], joined["alpha"], joined["consensus_line"], zero_share(joined)
    )
    joined["over"] = (joined["outcome"] == "over").astype(int)
    return joined


class BookComparison(BaseModel):
    """The model's P(over) against the book's no-vig P(over) on the same lines."""

    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")

    rows: int
    brier_model: float
    brier_book: float
    auc_model: float
    auc_book: float
    comparison: PairedBrierComparison
    """Model minus book Brier (negative = the model beats the book)."""


def book_comparison(joined: pd.DataFrame) -> BookComparison:
    """Brier, AUC and the paired difference of the model and the book (``with_book`` rows)."""
    over = joined["over"].to_numpy()
    book = joined["p_over_novig"].to_numpy(dtype=float)
    model = joined["model_p_over"].to_numpy(dtype=float)
    return BookComparison(
        rows=len(joined),
        brier_model=float(((model - over) ** 2).mean()),
        brier_book=float(((book - over) ** 2).mean()),
        auc_model=float(roc_auc_score(over, model)),
        auc_book=float(roc_auc_score(over, book)),
        comparison=paired_brier_difference(
            over, book, model, joined["game_date"], joined["season"]
        ),
    )


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def _print_choice(results: Sequence[PropCandidateScore]) -> None:
    print(f"{'candidate':32} {'crps':>8} {'vs base':>9} {'mae':>7} {'rmse':>7} {'seasons':>8}")
    for r in results:
        print(
            f"{r.name:32} {r.score.crps:8.4f} {r.crps_vs_baseline:+9.4f} {r.score.mae:7.3f} "
            f"{r.score.rmse:7.3f} {r.seasons_better:>4}/{r.seasons}"
        )


def _best_against_adopted(
    frame: pd.DataFrame,
    market: PropMarket,
    allowed: Sequence[str],
    challengers: Sequence[PropCandidate],
    reference: Mapping[str, str] = ADOPTED_PROP_MODELS,
) -> None:
    """Score the adopted model (or ``reference``'s) and the challengers, then the best against it."""
    adopted = reference[market.name]
    others = [c for c in challengers if c.name != adopted]
    scores = choose(frame, market, allowed, [candidate(adopted), *others])
    _print_choice(scores)
    best = next(score.name for score in scores if score.name != adopted)
    print(f"best challenger: {best}")
    print(compare(frame, market, allowed, best, adopted))


def _run_challengers(
    arguments: argparse.Namespace,
    frame: pd.DataFrame,
    market: PropMarket,
    allowed: Sequence[str],
) -> None:
    """The challenger flags: the model search's winner, the hierarchical model, feature engineering."""
    if arguments.search:
        challenger = search_candidate(market).name
        print(compare(frame, market, allowed, challenger, ADOPTED_BEFORE_ENGINEERED[market.name]))
    if arguments.pymc:
        _best_against_adopted(frame, market, allowed, PYMC_CANDIDATES)
    if arguments.fe:
        _best_against_adopted(frame, market, allowed, fe_candidates(market))
    batches = (
        (arguments.first_batch, first_batch_candidates, ADOPTED_BEFORE_FIRST_BATCH),
        (arguments.new_features, feature_batch_candidates, ADOPTED_BEFORE_FIRST_BATCH),
        (arguments.minutes_batch, minutes_batch_candidates, ADOPTED_BEFORE_MINUTES_BATCH),
        (arguments.context_batch, context_batch_candidates, ADOPTED_BEFORE_ZERO_INFLATION),
        (
            arguments.distribution_batch,
            distribution_batch_candidates,
            ADOPTED_BEFORE_ZERO_INFLATION,
        ),
        (arguments.tracking_batch, tracking_batch_candidates, ADOPTED_BEFORE_TRACKING),
    )
    for wanted, batch, reference in batches:
        if wanted:
            _best_against_adopted(frame, market, allowed, batch(market), reference)
    if arguments.pra_combination:
        _best_against_adopted(
            frame,
            MARKETS["pra"],
            allowed,
            PRA_COMBINATION_CANDIDATES,
            ADOPTED_BEFORE_PRA_COMBINATION,
        )


def main(argv: list[str] | None = None) -> int:
    """Choose, confirm or benchmark the prop models of one market."""
    parser = argparse.ArgumentParser(description="Player prop models")
    parser.add_argument("--market", choices=list(MARKETS), required=True)
    parser.add_argument("--choose", action="store_true", help="score every candidate, 2012-2018")
    parser.add_argument("--confirm", action="store_true", help="the adopted model, 2019-2025")
    parser.add_argument("--compare", metavar="NAME", help="adoption rule for one candidate")
    parser.add_argument("--against", metavar="NAME", help="--compare against this candidate")
    parser.add_argument("--book", action="store_true", help="the adopted model against the close")
    parser.add_argument("--only", nargs="+", help="restrict --choose to these candidates")
    parser.add_argument(
        "--min20", action="store_true", help="the 20+ minute family (trained and scored on them)"
    )
    parser.add_argument(
        "--vs-general", action="store_true", help="the 20+ model against the all-players model"
    )
    parser.add_argument(
        "--search", action="store_true", help="the model search's winner against the adopted model"
    )
    parser.add_argument(
        "--pymc",
        action="store_true",
        help="the hierarchical Bayesian model: choose between its two sets, then the best vs adopted",
    )
    parser.add_argument(
        "--fe",
        action="store_true",
        help="feature engineering and the Bayesian rate model: choose, then the best vs adopted",
    )
    parser.add_argument(
        "--first-batch",
        action="store_true",
        help="the 200-ideas report's first prop batch: choose, then the best vs adopted",
    )
    parser.add_argument(
        "--new-features",
        action="store_true",
        help="the new player features (gold.player_extra_features): choose, then the best vs adopted",
    )
    parser.add_argument(
        "--minutes-batch",
        action="store_true",
        help="the 200-ideas minutes batch (121, 129, 128, 47): choose, then the best vs adopted",
    )
    parser.add_argument(
        "--context-batch",
        action="store_true",
        help="the 200-ideas context batch (141, 148, 125, 133): choose, then the best vs adopted",
    )
    parser.add_argument(
        "--distribution-batch",
        action="store_true",
        help="the 200-ideas distribution batch (161 zero-inflation, 165 joint PRA): best vs adopted",
    )
    parser.add_argument(
        "--tracking-batch",
        action="store_true",
        help="the tracking inputs (ideas 138, 139): choose, then the best vs adopted",
    )
    parser.add_argument(
        "--pra-combination",
        action="store_true",
        help="PRA's new inputs with the minutes spread (use with --market pra): best vs adopted",
    )
    arguments = parser.parse_args(argv)
    market = MARKETS[arguments.market]
    name = (ADOPTED_MIN20_MODELS if arguments.min20 else ADOPTED_PROP_MODELS)[market.name]
    with connect(read_only=True) as connection:
        frame = load_prop_frame(connection)
        allowed = load_allowed(connection)
        lines = load_lines(connection, market)
    if arguments.choose:
        chosen = [candidate(n) for n in arguments.only] if arguments.only else None
        if chosen is None and arguments.min20:
            chosen = list(candidates_for(market, minutes=True))
        _print_choice(choose(frame, market, allowed, chosen))
    if arguments.confirm:
        predictions, difference = confirm(frame, market, allowed, name)
        print(season_report(predictions, market).round(4).to_string())
        print(difference)
    if arguments.compare:
        print(compare(frame, market, allowed, arguments.compare, arguments.against))
    if arguments.vs_general:
        general = ADOPTED_PROP_MODELS[market.name]
        for label, seasons in (
            ("choice", SELECTION_SEASONS),
            ("confirmation", CONFIRMATION_SEASONS),
        ):
            print(label, versus_general(frame, market, allowed, name, general, seasons))
    _run_challengers(arguments, frame, market, allowed)
    if arguments.book:
        predictions = predictions_for(frame, market, candidate(name), ODDS_SEASONS, allowed)
        joined = with_book(predictions, lines)
        print(book_comparison(joined[joined["in_scope"]]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
