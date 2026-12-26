"""Load the raw NBA moneyline pull from The Odds API into the warehouse.

Reads the JSON Lines file written by :mod:`src.odds.odds_api_pull` (one line per hourly instant)
and rebuilds three tables from it on every run, as BaseballModel's ``odds_api.load`` does:

    bronze.odds_api_snapshots     one row per instant; the snapshot JSON is kept as text
    silver.odds_api_events        one row per event listing, including listings with no prices
    silver.odds_api_h2h_prices    one row per (instant, event listing, bookmaker, outcome)

The feed sometimes lists one event twice in the same snapshot. Both copies are kept, numbered by
``copy_no`` (0 for the first listed) with ``copies_in_snapshot`` giving the count; choosing
between them is left to the close (:mod:`src.odds.odds_api_close`).

Snapshots after an event's ``commence_ts`` are in-play. They are kept, not dropped: every price
row carries ``commence_ts`` and the bookmaker's and market's ``last_update``, so the close can be
chosen later. Nothing here spends credits.

Staging checks refuse the load on a duplicate key, a missing price, a non-American price, an
outcome that names neither team, a market without exactly two outcomes, or event listings that
disagree with the snapshot counts.

    python -m src.odds.odds_api_load [--in PATH]
"""

from __future__ import annotations

import argparse
import collections
import itertools
import json
import sys
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

import duckdb
import pandas as pd

from src.core.config import get_logger, get_settings
from src.core.duckdb_queries import query_row
from src.core.sql_helpers import fetch_count
from src.odds.odds_api_pull import OUTPUT_NAME
from src.warehouse.warehouse import bootstrap, connect
from src.warehouse.warehouse_meta import TableBuild, atomic_build, materialize_table

logger = get_logger(__name__, timestamped=True)

SOURCES: Final[tuple[str, ...]] = ("src/odds/odds_api_load.py", "src/odds/odds_api_pull.py")
BUILDER_COMMAND: Final[str] = "python -m src.odds.odds_api_load"
BATCH_INSTANTS: Final[int] = 500
"""Instants read per batch; each batch is written to the staging tables in one insert."""
MARKET: Final[str] = "h2h"
MIN_AMERICAN_PRICE: Final[int] = 100
"""Every American price is at least +100 or at most -100."""

BRONZE_TABLE: Final[str] = "bronze.odds_api_snapshots"
EVENTS_TABLE: Final[str] = "silver.odds_api_events"
PRICES_TABLE: Final[str] = "silver.odds_api_h2h_prices"

BRONZE_COLUMNS: Final[dict[str, str]] = {
    "requested_ts": "TIMESTAMPTZ",
    "snapshot_ts": "TIMESTAMPTZ",
    "previous_ts": "TIMESTAMPTZ",
    "next_ts": "TIMESTAMPTZ",
    "credits_remaining": "BIGINT",
    "n_events": "INTEGER",
    "snapshot": "VARCHAR",
}
EVENT_COLUMNS: Final[dict[str, str]] = {
    "requested_ts": "TIMESTAMPTZ",
    "snapshot_ts": "TIMESTAMPTZ",
    "event_id": "VARCHAR",
    "copy_no": "INTEGER",
    "copies_in_snapshot": "INTEGER",
    "commence_ts": "TIMESTAMPTZ",
    "home_team": "VARCHAR",
    "away_team": "VARCHAR",
    "n_bookmakers": "INTEGER",
}
PRICE_COLUMNS: Final[dict[str, str]] = {
    "requested_ts": "TIMESTAMPTZ",
    "snapshot_ts": "TIMESTAMPTZ",
    "event_id": "VARCHAR",
    "copy_no": "INTEGER",
    "copies_in_snapshot": "INTEGER",
    "commence_ts": "TIMESTAMPTZ",
    "home_team": "VARCHAR",
    "away_team": "VARCHAR",
    "bookmaker_key": "VARCHAR",
    "bookmaker_last_update": "TIMESTAMPTZ",
    "market_last_update": "TIMESTAMPTZ",
    "outcome_side": "VARCHAR",
    "outcome_name": "VARCHAR",
    "price": "INTEGER",
}
"""Each table's columns and DuckDB types, in order."""

STAGES: Final[dict[str, dict[str, str]]] = {
    "_stage_bronze": BRONZE_COLUMNS,
    "_stage_events": EVENT_COLUMNS,
    "_stage_prices": PRICE_COLUMNS,
}


def _build(table: str, layer: str, depends_on: tuple[str, ...] = ()) -> TableBuild:
    return TableBuild(
        table=table,
        layer=layer,  # type: ignore[arg-type]  # a Layer literal, checked by the model
        sources=SOURCES,
        depends_on=depends_on,
        builder=BUILDER_COMMAND,
    )


BRONZE_BUILD: Final[TableBuild] = _build(BRONZE_TABLE, "bronze")
EVENTS_BUILD: Final[TableBuild] = _build(EVENTS_TABLE, "silver", (BRONZE_TABLE,))
PRICES_BUILD: Final[TableBuild] = _build(PRICES_TABLE, "silver", (BRONZE_TABLE,))


@dataclass(frozen=True)
class LoadSummary:
    """Row counts from one load."""

    instants: int
    event_listings: int
    events: int
    price_rows: int
    bookmakers: int
    first_instant: str
    last_instant: str


# ---------------------------------------------------------------------------
# Parsing
# ---------------------------------------------------------------------------
def read_records(path: Path) -> Iterator[dict[str, Any]]:
    """Each complete JSON line of the pull file, in file order."""
    with path.open() as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def bronze_row(record: dict[str, Any]) -> dict[str, object]:
    """One instant as a bronze row: its timestamps, credits and the snapshot as text."""
    snapshot = record["snapshot"]
    remaining = record.get("remaining")
    return {
        "requested_ts": record["requested"],
        "snapshot_ts": snapshot.get("timestamp"),
        "previous_ts": snapshot.get("previous_timestamp"),
        "next_ts": snapshot.get("next_timestamp"),
        "credits_remaining": int(remaining) if remaining is not None else None,
        "n_events": len(snapshot.get("data", [])),
        "snapshot": json.dumps(snapshot, separators=(",", ":")),
    }


def _listings(record: dict[str, Any]) -> Iterator[tuple[dict[str, Any], int, int]]:
    """Each event listing of an instant with its ``copy_no`` and ``copies_in_snapshot``."""
    events = record["snapshot"].get("data", [])
    copies = collections.Counter(event["id"] for event in events)
    seen: collections.Counter[str] = collections.Counter()
    for event in events:
        copy_no = seen[event["id"]]
        seen[event["id"]] += 1
        yield event, copy_no, copies[event["id"]]


def _outcome_side(name: str, home: str, away: str, event_id: str) -> str:
    """``home`` or ``away`` for a moneyline outcome.

    Raises:
        ValueError: If the outcome names neither team.
    """
    if name == home:
        return "home"
    if name == away:
        return "away"
    raise ValueError(f"outcome {name!r} names neither team of event {event_id}")


def event_rows(record: dict[str, Any]) -> list[dict[str, object]]:
    """One row per event listing in an instant, including listings with no bookmaker prices."""
    return [
        {
            "requested_ts": record["requested"],
            "snapshot_ts": record["snapshot"].get("timestamp"),
            "event_id": event["id"],
            "copy_no": copy_no,
            "copies_in_snapshot": copies,
            "commence_ts": event.get("commence_time"),
            "home_team": event.get("home_team"),
            "away_team": event.get("away_team"),
            "n_bookmakers": len(event.get("bookmakers", [])),
        }
        for event, copy_no, copies in _listings(record)
    ]


def price_rows(record: dict[str, Any]) -> list[dict[str, object]]:
    """Every moneyline outcome price in one instant, with its event and bookmaker timestamps.

    Raises:
        ValueError: If a market is not the moneyline or does not have two outcomes, or an
            outcome names neither team.
    """
    rows: list[dict[str, object]] = []
    for event, copy_no, copies in _listings(record):
        home, away = event["home_team"], event["away_team"]
        for book in event.get("bookmakers", []):
            for market in book.get("markets", []):
                outcomes = market.get("outcomes", [])
                if market.get("key") != MARKET or len(outcomes) != 2:
                    raise ValueError(
                        f"unexpected market {market.get('key')!r} with {len(outcomes)} outcomes "
                        f"for event {event['id']}"
                    )
                for outcome in outcomes:
                    rows.append(
                        {
                            "requested_ts": record["requested"],
                            "snapshot_ts": record["snapshot"].get("timestamp"),
                            "event_id": event["id"],
                            "copy_no": copy_no,
                            "copies_in_snapshot": copies,
                            "commence_ts": event.get("commence_time"),
                            "home_team": home,
                            "away_team": away,
                            "bookmaker_key": book["key"],
                            "bookmaker_last_update": book.get("last_update"),
                            "market_last_update": market.get("last_update"),
                            "outcome_side": _outcome_side(outcome["name"], home, away, event["id"]),
                            "outcome_name": outcome["name"],
                            "price": outcome.get("price"),
                        }
                    )
    return rows


# ---------------------------------------------------------------------------
# Staging and checks
# ---------------------------------------------------------------------------
def _stage(connection: duckdb.DuckDBPyConnection) -> None:
    for stage, columns in STAGES.items():
        ddl = ", ".join(f"{name} {sql_type}" for name, sql_type in columns.items())
        connection.execute(f"CREATE OR REPLACE TEMP TABLE {stage} ({ddl})")


def _append(
    connection: duckdb.DuckDBPyConnection, stage: str, rows: Sequence[dict[str, object]]
) -> None:
    """Insert rows into a staging table, cast to its declared types."""
    columns = STAGES[stage]
    frame = pd.DataFrame(list(rows), columns=list(columns))
    projection = ", ".join(f"CAST({name} AS {sql_type})" for name, sql_type in columns.items())
    connection.register("_batch", frame)
    try:
        connection.execute(f"INSERT INTO {stage} SELECT {projection} FROM _batch")
    finally:
        connection.unregister("_batch")


STAGING_CHECKS: Final[dict[str, str]] = {
    "duplicate price keys": """
        SELECT count(*) - count(DISTINCT (requested_ts, event_id, copy_no, bookmaker_key,
                                          outcome_side))
        FROM _stage_prices""",
    "missing prices": "SELECT count(*) FROM _stage_prices WHERE price IS NULL",
    "prices that are not American odds": f"""
        SELECT count(*) FROM _stage_prices WHERE abs(price) < {MIN_AMERICAN_PRICE}""",
    "price pairs without one home and one away outcome": """
        SELECT count(*) FROM (
            SELECT 1 FROM _stage_prices
            GROUP BY requested_ts, event_id, copy_no, bookmaker_key
            HAVING count(*) FILTER (WHERE outcome_side = 'home') <> 1
                OR count(*) FILTER (WHERE outcome_side = 'away') <> 1
        )""",
    "event listings differ from bronze n_events": """
        SELECT (SELECT count(*) FROM _stage_events)
             - (SELECT coalesce(sum(n_events), 0) FROM _stage_bronze)""",
    "duplicate event keys": """
        SELECT count(*) - count(DISTINCT (requested_ts, event_id, copy_no)) FROM _stage_events""",
    "duplicate instants": """
        SELECT count(*) - count(DISTINCT requested_ts) FROM _stage_bronze""",
    "price rows for an instant with no bronze row": """
        SELECT count(*) FROM (
            SELECT requested_ts FROM _stage_prices
            EXCEPT SELECT requested_ts FROM _stage_bronze
        )""",
}


class StagingError(RuntimeError):
    """Raised when the staged rows break a key or price rule; nothing is published."""


def check_staging(connection: duckdb.DuckDBPyConnection) -> None:
    """Refuse to publish tables that break the keys or the price rules.

    Raises:
        StagingError: Naming every failed check and its count.
    """
    failures = {name: fetch_count(connection, sql) for name, sql in STAGING_CHECKS.items()}
    failed = {name: count for name, count in failures.items() if count}
    if failed:
        raise StagingError(f"staging checks failed: {failed}")


@atomic_build
def _publish(connection: duckdb.DuckDBPyConnection) -> None:
    """Replace the three tables with the staged rows, all or none."""
    materialize_table(connection, BRONZE_BUILD, "SELECT * FROM _stage_bronze")
    materialize_table(connection, EVENTS_BUILD, "SELECT * FROM _stage_events")
    materialize_table(connection, PRICES_BUILD, "SELECT * FROM _stage_prices")


def load_file(path: Path, connection: duckdb.DuckDBPyConnection) -> LoadSummary:
    """Read the pull file and rebuild the three tables from it.

    Raises:
        StagingError: If a staging check fails (the published tables are left as they were).
        RuntimeError: If the file has no records.
    """
    _stage(connection)
    instants: list[str] = []
    for batch in itertools.batched(read_records(path), BATCH_INSTANTS):
        instants.extend(record["requested"] for record in batch)
        _append(connection, "_stage_bronze", [bronze_row(record) for record in batch])
        _append(
            connection, "_stage_events", [row for record in batch for row in event_rows(record)]
        )
        _append(
            connection, "_stage_prices", [row for record in batch for row in price_rows(record)]
        )
        logger.info("staged %d instants", len(instants))
    if not instants:
        raise RuntimeError(f"no records in {path}")
    check_staging(connection)
    _publish(connection)
    for stage in STAGES:
        connection.execute(f"DROP TABLE {stage}")
    listings = fetch_count(connection, f"SELECT count(*) FROM {EVENTS_TABLE}")
    distinct_events, books, prices = query_row(
        connection,
        f"SELECT count(DISTINCT event_id), count(DISTINCT bookmaker_key), count(*) "
        f"FROM {PRICES_TABLE}",
    )
    return LoadSummary(
        instants=len(instants),
        event_listings=listings,
        events=int(distinct_events),
        price_rows=int(prices),
        bookmakers=int(books),
        first_instant=min(instants),
        last_instant=max(instants),
    )


def default_input() -> Path:
    """The pull's output file under ``data/raw/odds_api``."""
    return get_settings().paths.data_dir / "raw" / "odds_api" / OUTPUT_NAME


def main(argv: Sequence[str] | None = None) -> int:
    """Load the pull file into bronze and silver."""
    parser = argparse.ArgumentParser(description="Load the NBA Odds API moneyline pull")
    parser.add_argument("--in", dest="path", type=Path, default=None, help="pull file")
    arguments = parser.parse_args(argv)
    path = arguments.path or default_input()
    with connect() as connection:
        bootstrap(connection)
        summary = load_file(path, connection)
    print(
        f"{summary.instants:,} instants ({summary.first_instant} to {summary.last_instant}): "
        f"{summary.event_listings:,} event listings, {summary.events:,} events, "
        f"{summary.price_rows:,} price rows from {summary.bookmakers} books"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
