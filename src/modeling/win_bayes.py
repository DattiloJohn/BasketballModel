"""A hierarchical Bayesian logistic regression for the home win (PyMC, NUTS).

The adopted model is a logistic regression whose L2 penalty is one number for every input. This is
the Bayesian version with the penalty learned: each input's coefficient has a Normal prior whose
scale is shared by the input's *group* (Elo or Kalman strength, form, rest, availability, and each
research family) and itself learned, with a half-normal hyper-prior::

    home win ~ Bernoulli(sigmoid(a + x . b))        x standardised on the fit rows
    a ~ Normal(0, 2)
    b_j = tau_g(j) * z_j,  z_j ~ Normal(0, 1)       tau_g ~ HalfNormal(0.5)  (non-centred)

A group of inputs that do not help gets a small ``tau`` and is shrunk hard; one that helps is let
go. The prediction is the posterior mean of the win probability (it averages over the uncertainty
in the coefficients instead of using one fit). Sampling is NUTS with fixed seeds; the divergences
and the largest R-hat of each fit are kept on the model and logged.

The builder has the signature of :data:`~src.modeling.run_models.EstimatorBuilder`, so
:func:`src.modeling.win_model.choose` and ``compare`` score it walk-forward like the logistic
regression it competes with.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Final

import numpy as np
import numpy.typing as npt
import pandas as pd
from scipy.special import expit

from src.core.config import get_logger
from src.features.feature_sets import INPUT_GROUPS, VARIANT_FAMILIES
from src.modeling.run_models import EstimatorBuilder, Features, Labels, Probabilities

logger = get_logger(__name__)

FloatArray = npt.NDArray[np.float64]

DRAWS: Final[int] = 500
TUNE: Final[int] = 500
CHAINS: Final[int] = 2
SEED: Final[int] = 20261102
INTERCEPT_SCALE: Final[float] = 2.0
GROUP_SCALE: Final[float] = 0.5
"""Scale of the half-normal prior on each group's coefficient scale (fixed in advance)."""
MAX_RHAT: Final[float] = 1.05
OTHER_GROUP: Final[str] = "other"


def column_groups(columns: Sequence[str]) -> list[str]:
    """The group of each column: its research family or adopted-model group, else ``other``."""
    lookup: dict[str, str] = {}
    for group, members in {**INPUT_GROUPS, **VARIANT_FAMILIES}.items():
        for column in members:
            lookup.setdefault(column, group)
    return [lookup.get(column, OTHER_GROUP) for column in columns]


class HierarchicalLogit:
    """The fitted model: posterior draws of the intercept and coefficients."""

    def __init__(
        self,
        columns: Sequence[str],
        groups: Sequence[str],
        draws: int = DRAWS,
        tune: int = TUNE,
        chains: int = CHAINS,
        seed: int = SEED,
    ) -> None:
        """Set the sampler; ``fit`` runs it."""
        self.columns = list(columns)
        self.groups = list(groups)
        self.draws, self.tune, self.chains, self.seed = draws, tune, chains, seed
        self.divergences = 0
        self.max_rhat = float("nan")
        self.group_scale: dict[str, float] = {}

    def fit(
        self, features: pd.DataFrame, labels: Labels | npt.NDArray[np.int_]
    ) -> HierarchicalLogit:
        """Sample the posterior on ``features`` (standardised here) and ``labels``."""
        import pymc as pm  # deferred: importing PyMC takes seconds

        x = features[self.columns]
        self.medians = x.median()
        filled = x.fillna(self.medians).to_numpy(dtype=float)
        self.mean = filled.mean(axis=0)
        self.scale = np.where(filled.std(axis=0) > 0, filled.std(axis=0), 1.0)
        standardised = (filled - self.mean) / self.scale
        names = sorted(set(self.groups))
        index = np.array([names.index(group) for group in self.groups])
        with pm.Model():
            tau = pm.HalfNormal("tau", GROUP_SCALE, shape=len(names))
            offsets = pm.Normal("offsets", 0.0, 1.0, shape=len(self.columns))
            beta = pm.Deterministic("beta", tau[index] * offsets)
            intercept = pm.Normal("intercept", 0.0, INTERCEPT_SCALE)
            pm.Bernoulli(
                "win",
                logit_p=intercept + pm.math.dot(standardised, beta),
                observed=np.asarray(labels, dtype=int),
            )
            trace = pm.sample(
                draws=self.draws,
                tune=self.tune,
                chains=self.chains,
                cores=self.chains,
                random_seed=self.seed,
                progressbar=False,
                compute_convergence_checks=False,
            )
        posterior = trace.posterior
        self.beta_draws = posterior["beta"].to_numpy().reshape(-1, len(self.columns))
        self.intercept_draws = posterior["intercept"].to_numpy().reshape(-1)
        self.group_scale = dict(
            zip(names, posterior["tau"].mean(("chain", "draw")).to_numpy(), strict=True)
        )
        self.divergences = int(trace.sample_stats["diverging"].sum())
        self.max_rhat = _max_rhat(trace)
        logger.info(
            "hierarchical logit: %d divergences, max R-hat %.3f, group scales %s",
            self.divergences,
            self.max_rhat,
            {name: round(float(value), 3) for name, value in self.group_scale.items()},
        )
        return self

    def predict_proba(self, features: Features) -> Probabilities:
        """``(n, 2)`` posterior-mean probabilities of (away win, home win)."""
        x = features[self.columns].fillna(self.medians).to_numpy(dtype=float)
        standardised = (x - self.mean) / self.scale
        logits = self.intercept_draws[None, :] + standardised @ self.beta_draws.T
        home: FloatArray = expit(logits).mean(axis=1)
        probabilities: Probabilities = np.column_stack([1 - home, home])
        return probabilities

    def coefficients(self) -> pd.Series[float]:
        """The posterior mean of each standardised coefficient."""
        mean: pd.Series[float] = pd.Series(self.beta_draws.mean(axis=0), index=self.columns)
        return mean


def _max_rhat(trace: object) -> float:
    """The largest split R-hat over the coefficients (NaN with a single chain)."""
    import arviz as az

    summary = az.rhat(trace)
    values = [
        float(np.nanmax(summary[name].to_numpy()))
        for name in ("beta", "intercept", "tau")
        if name in summary
    ]
    return max(values) if values else float("nan")


def hierarchical_logit_builder(
    groups: Mapping[str, str] | None = None, draws: int = DRAWS, tune: int = TUNE
) -> EstimatorBuilder:
    """A builder that fits :class:`HierarchicalLogit` on the fit and calibration rows together.

    ``groups`` maps a column to its group (default :func:`column_groups`).
    """

    def build(x_fit: Features, y_fit: Labels, x_cal: Features, y_cal: Labels) -> HierarchicalLogit:
        features = pd.concat([x_fit, x_cal])
        labels = np.concatenate([np.asarray(y_fit), np.asarray(y_cal)])
        columns = list(features.columns)
        assigned = (
            [groups.get(column, OTHER_GROUP) for column in columns]
            if groups is not None
            else column_groups(columns)
        )
        return HierarchicalLogit(columns, assigned, draws=draws, tune=tune).fit(features, labels)

    return build
