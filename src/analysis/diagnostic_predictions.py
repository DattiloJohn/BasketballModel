"""The walk-forward predictions the 200-ideas report's diagnostics read (ideas 109, 113, 184, 196).

One row per game of 2012-2025 with every diagnostic model's out-of-sample probability, the
outcome, Elo's probability and a few context columns for segmenting. The runs come from
:func:`src.modeling.win_model.predictions_for` and its cache, so a second call is cheap. Nothing
here is a candidate or an input: the diagnostics only read what the registered models predicted.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Final

import duckdb
import pandas as pd

from src.modeling import model_experiments, win_model

COMPACT_MODEL: Final[str] = "compact C=0.1"
"""The model without availability inputs (ideas 184, 196 compare it with the adopted model)."""
ROSTER_MODEL: Final[str] = "availability+roster C=0.01"
SCHEDULE_MODEL: Final[str] = "availability+schedule C=0.01"
DIAGNOSTIC_MODELS: Final[tuple[str, ...]] = (
    win_model.FAMILY_BASELINE,
    win_model.ADOPTED_MODEL,
    ROSTER_MODEL,
    SCHEDULE_MODEL,
    COMPACT_MODEL,
)
"""Every model a diagnostic reads; each becomes a probability column named for the model."""
FAMILIES: Final[tuple[str, ...]] = ("roster", "schedule")
"""The feature families whose candidates the power analysis (109) uses as real model pairs."""
CONTEXT_COLUMNS: Final[tuple[str, ...]] = (
    "home_team_id",
    "away_team_id",
    "season_type",
    "is_playoffs",
    "neutral_site",
    "home_back_to_back",
    "away_back_to_back",
    "rest_days_diff",
    "missing_strength_diff",
    "home_missing_strength",
    "away_missing_strength",
    "elo_diff",
)
"""Pre-game columns kept for the segment tables (idea 113), when the training frame has them."""
KEY_COLUMNS: Final[tuple[str, ...]] = ("game_date", "season", "label", "elo_prob_home")


def registered_candidates() -> dict[str, win_model.Candidate]:
    """The registered moneyline candidates by name, with the family candidates added."""
    registered = {chosen.name: chosen for chosen in win_model.CANDIDATES}
    for family in FAMILIES:
        for chosen in model_experiments.family_candidates(family):
            registered.setdefault(chosen.name, chosen)
    return registered


def walk_forward_table(
    frame: pd.DataFrame,
    allowed: Sequence[str],
    names: Sequence[str] = DIAGNOSTIC_MODELS,
    use_cache: bool = True,
) -> pd.DataFrame:
    """Every model's walk-forward probability on 2012-2025, one column per model.

    Raises:
        KeyError: If a name is not a registered candidate.
    """
    registered = registered_candidates()
    seasons = [*win_model.SELECTION_SEASONS, *win_model.CONFIRMATION_SEASONS]
    parts: list[pd.Series[float]] = []
    keys = pd.DataFrame()
    for name in names:
        predictions = win_model.predictions_for(
            registered[name], frame, allowed, seasons, use_cache=use_cache
        ).set_index("game_id")
        parts.append(predictions["probability"].rename(name))
        keys = predictions[list(KEY_COLUMNS)]
    table = keys.join(pd.concat(parts, axis=1)).reset_index()
    context = ["game_id", *(c for c in CONTEXT_COLUMNS if c in frame.columns)]
    return table.merge(frame[context], on="game_id", how="left")


def load_walk_forward_table(
    connection: duckdb.DuckDBPyConnection,
    names: Sequence[str] = DIAGNOSTIC_MODELS,
    use_cache: bool = True,
) -> pd.DataFrame:
    """:func:`walk_forward_table` on the warehouse's training frame and allowlist."""
    frame = win_model.load_training_frame(connection)
    allowed = win_model.allowed_columns_of(connection)
    return walk_forward_table(frame, allowed, names, use_cache)
