"""Typed access to DataFrame rows.

``DataFrame.iterrows`` and ``itertuples`` give values the type checker cannot narrow; the builders
that walk games one by one read them as plain dicts instead.
"""

from __future__ import annotations

from typing import Any, cast

import pandas as pd


def records(frame: pd.DataFrame) -> list[dict[str, Any]]:
    """The frame's rows as dicts keyed by column name, in row order."""
    return cast(list[dict[str, Any]], frame.to_dict("records"))
