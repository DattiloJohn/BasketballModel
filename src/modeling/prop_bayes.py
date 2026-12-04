"""A hierarchical Bayesian negative-binomial model for a player's points, rebounds or assists (PyMC).

LightGBM fits one function to every player-game. This model says instead that a player's stat is
his expected minutes times a per-minute rate, and the rate is the same for every player *except*
for a few things it learns, each partially pooled::

    stat ~ NegativeBinomial(mu, alpha)
    log mu = log(minutes) + b0 + x . b + u[player] + w[opponent]
    u ~ Normal(0, sd_player)           a player's rate above or below what his inputs say
    w ~ Normal(0, sd_opponent)         the opposing defence's effect
    b ~ Normal(0, 0.5)                 standardised inputs

A player with few games keeps ``u`` near 0 (his inputs speak for him); a player with many gets his
own. ``sd_player`` and ``sd_opponent`` are learned. The posterior is approximated by mean-field ADVI
on minibatches (NUTS cannot handle ~250,000 rows and ~2,000 player effects in a walk-forward); the
fit's last-10% mean loss and the number of iterations are kept on the model.

Used as a mean model: :class:`HierarchicalPredictor` returns the posterior-mean stat for a row (the
average of ``mu`` over posterior draws), and the walk-forward fits the dispersion on the calibration
slice as for every other candidate, so the scores stay comparable.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Final

import numpy as np
import numpy.typing as npt
import pandas as pd

from src.core.config import get_logger

logger = get_logger(__name__)

FloatArray = npt.NDArray[np.float64]

ITERATIONS: Final[int] = 30_000
BATCH_SIZE: Final[int] = 4_096
LEARNING_RATE: Final[float] = 0.03
POSTERIOR_DRAWS: Final[int] = 100
SEED: Final[int] = 20261102
COEFFICIENT_SCALE: Final[float] = 0.5
PLAYER_SCALE: Final[float] = 0.3
OPPONENT_SCALE: Final[float] = 0.1
MIN_EXPOSURE: Final[float] = 1.0
PREDICT_CHUNK: Final[int] = 20_000


class HierarchicalPredictor:
    """The fitted model; calling it with rows returns each row's posterior-mean stat."""

    def __init__(
        self,
        stat: str,
        columns: Sequence[str],
        fit: pd.DataFrame,
        iterations: int = ITERATIONS,
        batch_size: int = BATCH_SIZE,
        seed: int = SEED,
    ) -> None:
        """Fit on ``fit`` (rows with ``exp_min``, ``player_id``, ``opponent_team_id`` and the inputs)."""
        import pymc as pm  # deferred: importing PyMC takes seconds

        self.stat, self.columns = stat, list(columns)
        self.medians = fit[self.columns].median()
        x = self._standardise_fit(fit)
        self.players = pd.Index(fit["player_id"].unique())
        self.opponents = pd.Index(fit["opponent_team_id"].unique())
        player = self.players.get_indexer(fit["player_id"]).astype(np.int64)
        opponent = self.opponents.get_indexer(fit["opponent_team_id"]).astype(np.int64)
        log_minutes = np.log(np.maximum(fit["exp_min"].to_numpy(dtype=float), MIN_EXPOSURE))
        counts = fit[stat].to_numpy(dtype=float)
        with pm.Model():
            x_b, y_b, t_b, p_b, o_b = pm.Minibatch(
                x, counts, log_minutes, player, opponent, batch_size=batch_size
            )
            intercept = pm.Normal("intercept", 0.0, 2.0)
            beta = pm.Normal("beta", 0.0, COEFFICIENT_SCALE, shape=len(self.columns))
            sd_player = pm.HalfNormal("sd_player", PLAYER_SCALE)
            z_player = pm.Normal("z_player", 0.0, 1.0, shape=len(self.players))
            sd_opponent = pm.HalfNormal("sd_opponent", OPPONENT_SCALE)
            z_opponent = pm.Normal("z_opponent", 0.0, 1.0, shape=len(self.opponents))
            log_alpha = pm.Normal("log_alpha", 2.0, 1.0)
            eta = (
                intercept
                + t_b
                + pm.math.dot(x_b, beta)
                + (sd_player * z_player)[p_b]
                + (sd_opponent * z_opponent)[o_b]
            )
            pm.NegativeBinomial(
                "obs",
                mu=pm.math.exp(eta),
                alpha=pm.math.exp(log_alpha),
                observed=y_b,
                total_size=len(counts),
            )
            approximation = pm.fit(
                n=iterations,
                method="advi",
                obj_optimizer=pm.adam(learning_rate=LEARNING_RATE),
                random_seed=seed,
                progressbar=False,
            )
            draws = approximation.sample(POSTERIOR_DRAWS, random_seed=seed).posterior
        history = np.asarray(approximation.hist, dtype=float)
        self.final_loss = float(history[-max(len(history) // 10, 1) :].mean())
        self.iterations = iterations
        self.intercept = draws["intercept"].to_numpy().reshape(-1)
        self.beta = draws["beta"].to_numpy().reshape(-1, len(self.columns))
        self.player_effect = self._effect(draws, "sd_player", "z_player")
        self.opponent_effect = self._effect(draws, "sd_opponent", "z_opponent")
        self.sd_player = float(draws["sd_player"].mean())
        self.sd_opponent = float(draws["sd_opponent"].mean())
        logger.info(
            "hierarchical %s: %d players, loss %.3f, sd_player %.3f, sd_opponent %.3f",
            stat,
            len(self.players),
            self.final_loss,
            self.sd_player,
            self.sd_opponent,
        )

    @staticmethod
    def _effect(draws: object, scale: str, offset: str) -> FloatArray:
        """Draws of a random effect (``draws x levels``) with a zero level appended for new levels."""
        sd = draws[scale].to_numpy().reshape(-1, 1)  # type: ignore[index]
        z = draws[offset].to_numpy()  # type: ignore[index]
        z = z.reshape(-1, z.shape[-1])
        effect: FloatArray = np.hstack([sd * z, np.zeros((len(z), 1))])
        return effect

    def _standardise_fit(self, rows: pd.DataFrame) -> FloatArray:
        filled = rows[self.columns].fillna(self.medians).to_numpy(dtype=float)
        self.center = filled.mean(axis=0)
        spread = filled.std(axis=0)
        self.spread = np.where(spread > 0, spread, 1.0)
        standardised: FloatArray = (filled - self.center) / self.spread
        return standardised

    def __call__(self, rows: pd.DataFrame) -> FloatArray:
        """The posterior-mean stat of each row (an unseen player or opponent has no effect)."""
        x = rows[self.columns].fillna(self.medians).to_numpy(dtype=float) - self.center
        x = x / self.spread
        player = self.players.get_indexer(rows["player_id"])
        opponent = self.opponents.get_indexer(rows["opponent_team_id"])
        player = np.where(player < 0, len(self.players), player)
        opponent = np.where(opponent < 0, len(self.opponents), opponent)
        minutes = np.maximum(rows["exp_min"].to_numpy(dtype=float), MIN_EXPOSURE)
        output = np.empty(len(rows))
        for start in range(0, len(rows), PREDICT_CHUNK):
            part = slice(start, start + PREDICT_CHUNK)
            eta = (
                self.intercept[None, :]
                + x[part] @ self.beta.T
                + self.player_effect[:, player[part]].T
                + self.opponent_effect[:, opponent[part]].T
            )
            output[part] = minutes[part] * np.exp(eta).mean(axis=1)
        return output

    def importance(self) -> pd.Series[float]:
        """Each input's share of the total absolute standardised coefficient."""
        size = np.abs(self.beta.mean(axis=0))
        shares: pd.Series[float] = pd.Series(size / max(size.sum(), 1e-12), index=self.columns)
        return shares
