"""The notebook's leakage confirmation: five checks, each a small pass/fail table.

1. :func:`allowlist_check` — every model input is on the pre-tip-off allowlist and none is an id.
2. :func:`walk_forward_folds` — every test season was predicted from earlier seasons only.
3. :func:`final_fit_check` — the model predicting today was fit on games before today.
4. :func:`single_input_auc` — no single input predicts the result implausibly well.
5. :func:`truncation` — the model's gold tables rebuilt with later results hidden do not move
   (:mod:`src.analysis.truncation_check`).
"""

from __future__ import annotations

from collections.abc import Sequence
from datetime import date
from typing import Final

import duckdb
import pandas as pd
from sklearn.metrics import roc_auc_score

from src.analysis import truncation_check
from src.features.feature_sets import (
    COLUMN_DESCRIPTIONS,
    IDENTIFIER_COLUMNS,
    FeatureLeakageError,
    FeatureSet,
    require_pre_game_features,
)
from src.warehouse.warehouse import (
    GAME_FEATURE_TABLES,
    SAFE_ID_COLUMNS,
    connect,
    team_feature_columns,
)

ELO_COLUMNS: Final[tuple[str, ...]] = (
    "home_elo_pre", "away_elo_pre", "elo_diff", "elo_prob_home", "elo_logit",
)  # fmt: skip
SUSPICIOUS_AUC: Final[float] = 0.75
"""A single input this good at calling the winner would be a post-game fact (Elo reaches ~0.69)."""
LABEL: Final[str] = "home_win"


def allowlist_check(feature_set: FeatureSet, allowed: Sequence[str]) -> pd.DataFrame:
    """One row per input: on the allowlist, not an identifier, and the table it comes from."""
    rows = []
    for column in feature_set.columns:
        described = COLUMN_DESCRIPTIONS.get(column)
        rows.append(
            {
                "column": column,
                "source": described.source if described else "",
                "on_allowlist": column in set(allowed),
                "identifier": column in IDENTIFIER_COLUMNS,
            }
        )
    table = pd.DataFrame(rows)
    table["passed"] = table["on_allowlist"] & ~table["identifier"]
    try:
        require_pre_game_features(feature_set, allowed)
    except FeatureLeakageError:
        table["passed"] = False
    return table


def walk_forward_folds(frame: pd.DataFrame, test_seasons: Sequence[int]) -> pd.DataFrame:
    """Per test season: the training seasons and dates, and whether training ends before testing.

    Mirrors ``run_models.walk_forward_predictions``, which trains on ``season < test_season``.
    """
    dates = pd.to_datetime(frame["game_date"])
    rows = []
    for season in test_seasons:
        train, test = frame["season"] < season, frame["season"] == season
        if not test.any():
            continue
        last_train = dates[train].max() if train.any() else pd.NaT
        first_test = dates[test].min()
        rows.append(
            {
                "test_season": season,
                "train_seasons": f"{frame.loc[train, 'season'].min()}-{season - 1}"
                if train.any()
                else "",
                "last_train_game": last_train,
                "first_test_game": first_test,
                "test_in_train": int((train & test).sum()),
                "passed": bool(train.any() and last_train < first_test),
            }
        )
    return pd.DataFrame(rows)


def final_fit_check(frame: pd.DataFrame, upcoming: pd.DataFrame) -> pd.DataFrame:
    """The fit that predicts the upcoming games: all training dates precede them and no overlap."""
    last_train = pd.to_datetime(frame["game_date"]).max()
    first_upcoming = pd.to_datetime(upcoming["game_date"]).min()
    overlap = int(upcoming["game_id"].isin(frame["game_id"]).sum())
    scored = int(upcoming[LABEL].notna().sum()) if LABEL in upcoming else 0
    return pd.DataFrame(
        [
            {
                "check": "last training game is before the first predicted game",
                "detail": f"{last_train.date()} < {first_upcoming.date()}",
                "passed": bool(last_train < first_upcoming),
            },
            {
                "check": "no predicted game is in the training frame",
                "detail": f"{overlap} shared games",
                "passed": overlap == 0,
            },
            {
                "check": "predicted games carry no result",
                "detail": f"{scored} with a result",
                "passed": scored == 0,
            },
        ]
    )


def single_input_auc(frame: pd.DataFrame, columns: Sequence[str]) -> pd.DataFrame:
    """Each input's AUC alone against the home win (folded around 0.5), strongest first.

    An input far above Elo's ~0.69 would be a post-game fact; flagged above :data:`SUSPICIOUS_AUC`.
    """
    played = frame[frame[LABEL].notna()]
    rows = []
    for column in columns:
        values = pd.to_numeric(played[column], errors="coerce")
        keep = values.notna()
        if keep.sum() < 100 or values[keep].nunique() < 2:
            continue
        auc = float(roc_auc_score(played.loc[keep, LABEL].astype(int), values[keep]))
        rows.append({"column": column, "auc": auc, "strength": max(auc, 1 - auc)})
    table = pd.DataFrame(rows).sort_values("strength", ascending=False).reset_index(drop=True)
    table["passed"] = table["strength"] < SUSPICIOUS_AUC
    return table


def column_tables(connection: duckdb.DuckDBPyConnection) -> dict[str, str]:
    """Each ``platinum.game_features`` input's source table, as ``game_features_select`` joins it."""
    sources = dict.fromkeys(("neutral_site", "is_playoffs", *SAFE_ID_COLUMNS), "silver.games")
    sources |= dict.fromkeys(ELO_COLUMNS, "gold.team_strength")
    for table, names in team_feature_columns(connection).items():
        for name in names:
            sources |= dict.fromkeys((f"home_{name}", f"away_{name}", f"{name}_diff"), table)
    for table, names in team_feature_columns(connection, GAME_FEATURE_TABLES).items():
        sources |= dict.fromkeys(names, table)
    return sources


def model_tables(connection: duckdb.DuckDBPyConnection, columns: Sequence[str]) -> list[str]:
    """The gold tables ``columns`` are read from, in build order.

    Raises:
        ValueError: If a column's source is unknown, or the truncation check cannot rebuild it.
    """
    sources = column_tables(connection)
    if untraced := sorted(set(columns) - set(sources)):
        raise ValueError(f"no source table known for {', '.join(untraced)}")
    gold = {sources[column] for column in columns if sources[column].startswith("gold.")}
    if unknown := sorted(gold - set(truncation_check.BUILDERS)):
        raise ValueError(f"no truncation builder for {', '.join(unknown)}")
    return [table for table in truncation_check.BUILDERS if table in gold]


def truncation(cutoffs: Sequence[date], columns: Sequence[str]) -> pd.DataFrame:
    """Rebuild the tables behind ``columns`` with later results hidden; count the cells moved.

    Raises:
        ValueError: If one of those tables is not in the warehouse.
    """
    with connect(read_only=True) as connection:
        tables = model_tables(connection, columns)
    table = pd.DataFrame(truncation_check.check(cutoffs, tables))
    if missing := sorted(set(tables) - set(table["table"])):
        raise ValueError(f"the model reads tables that were not checked: {', '.join(missing)}")
    table["passed"] = table["differing_cells"] == 0
    return table


def summary(checks: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """One row per check: how many items were checked, how many failed, and the verdict."""
    rows = [
        {
            "check": name,
            "items": len(table),
            "failed": int((~table["passed"]).sum()),
            "verdict": "PASS" if bool(table["passed"].all()) else "FAIL",
        }
        for name, table in checks.items()
    ]
    return pd.DataFrame(rows)
