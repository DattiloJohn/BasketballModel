"""Load the raw NBA player prop pull into the warehouse.

Reads the JSON Lines file written by :mod:`src.odds.odds_api_props_pull` (one line per game event,
offset before tip-off and set of markets) and rebuilds two tables from it on every run, as
BaseballModel's ``odds_api.props_load`` does for pitcher props:

    bronze.odds_api_player_prop_snapshots   one row per request: the game, event, offset, markets
                                            asked for, cutoff, status (200 or 404), snapshot
                                            times, credits, and the snapshot JSON as text
    silver.odds_api_player_prop_prices      one row per (request, book, market, outcome)

A price row names the player (``player_name``, the feed's outcome description), the side
(``Over``/``Under``) and the line (``point``). Every outcome is kept as listed:

- ``outcome_index`` is the outcome's position in the book's market list.
- ``line_copy`` numbers repeats of one (player, side, line) in a book's market: 0 for the first
  listed, 1 for the second. Some books list a line twice, sometimes at different prices.
- ``paired`` is true when the opposite side of the same player, line and ``line_copy`` is also
  listed. Over-only ladders have ``paired`` false.

The records name their game (``game_id``, from the closing moneyline event), so no game matching
is needed. Choosing between repeated lines, or matching players to NBA ids, is left to later steps
(:mod:`src.odds.odds_api_props_players`). Only the Over/Under markets can be loaded; Yes/No
markets (first basket, double double) have no line and stop the load.

Closing lines and props are benchmarks, never model inputs. Nothing here spends credits.

    python -m src.odds.odds_api_props_load [--in PATH]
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
from src.odds.odds_api_props_pull import OUTPUT_NAME, STANDARD_MARKETS
from src.warehouse.warehouse import bootstrap, connect
from src.warehouse.warehouse_meta import TableBuild, materialize_table

logger = get_logger(__name__, timestamped=True)

SOURCES: Final[tuple[str, ...]] = (
    "src/odds/odds_api_props_load.py",
    "src/odds/odds_api_props_pull.py",
)
BRONZE_TABLE: Final[str] = "bronze.odds_api_player_prop_snapshots"
PRICES_TABLE: Final[str] = "silver.odds_api_player_prop_prices"
CLOSE_TABLE: Final[str] = "gold.odds_api_close_by_game"
BUILDER: Final[str] = "python -m src.odds.odds_api_props_load"
BATCH_RECORDS: Final[int] = 500
"""Records read per batch (about 300,000 price rows); each batch is one insert."""

YES_NO_MARKETS: Final[frozenset[str]] = frozenset(
    {
        "player_first_basket",
        "player_first_team_basket",
        "player_double_double",
        "player_triple_double",
        "player_method_of_first_basket",
    }
)
"""Standard markets whose outcomes have no line. They are not loaded."""
OVER_UNDER_MARKETS: Final[frozenset[str]] = frozenset(STANDARD_MARKETS) - YES_NO_MARKETS
SIDES: Final[tuple[str, str]] = ("Over", "Under")

BRONZE_BUILD: Final[TableBuild] = TableBuild(
    table=BRONZE_TABLE, layer="bronze", sources=SOURCES, builder=BUILDER
)
PRICES_BUILD: Final[TableBuild] = TableBuild(
    table=PRICES_TABLE,
    layer="silver",
    sources=SOURCES,
    depends_on=(BRONZE_TABLE,),
    builder=BUILDER,
)

BRONZE_COLUMNS: Final[tuple[str, ...]] = (
    "game_id",
    "event_id",
    "offset_minutes",
    "request_markets",
    "cutoff_ts",
    "requested_ts",
    "status",
    "snapshot_ts",
    "previous_ts",
    "next_ts",
    "credits_remaining",
    "credits_billed",
    "n_bookmakers",
    "snapshot",
)
PRICE_COLUMNS: Final[tuple[str, ...]] = (
    "game_id",
    "event_id",
    "offset_minutes",
    "request_markets",
    "cutoff_ts",
    "requested_ts",
    "snapshot_ts",
    "commence_ts",
    "home_team",
    "away_team",
    "bookmaker_key",
    "bookmaker_last_update",
    "market_key",
    "market_last_update",
    "player_name",
    "outcome_name",
    "point",
    "price",
    "outcome_index",
    "line_copy",
)
INTEGER_COLUMNS: Final[dict[str, tuple[str, ...]]] = {
    "bronze": (
        "offset_minutes",
        "status",
        "credits_remaining",
        "credits_billed",
        "n_bookmakers",
    ),
    "prices": ("offset_minutes", "price", "outcome_index", "line_copy"),
}
TIMESTAMP_COLUMNS: Final[dict[str, tuple[str, ...]]] = {
    "bronze": ("cutoff_ts", "requested_ts", "snapshot_ts", "previous_ts", "next_ts"),
    "prices": (
        "cutoff_ts",
        "requested_ts",
        "snapshot_ts",
        "commence_ts",
        "bookmaker_last_update",
        "market_last_update",
    ),
}

BRONZE_DDL: Final[str] = """
CREATE OR REPLACE TEMP TABLE _stage_prop_bronze (
    game_id VARCHAR, event_id VARCHAR, offset_minutes INTEGER, request_markets VARCHAR,
    cutoff_ts TIMESTAMPTZ, requested_ts TIMESTAMPTZ, status INTEGER, snapshot_ts TIMESTAMPTZ,
    previous_ts TIMESTAMPTZ, next_ts TIMESTAMPTZ, credits_remaining INTEGER,
    credits_billed INTEGER, n_bookmakers INTEGER, snapshot VARCHAR
)
"""
PRICES_DDL: Final[str] = """
CREATE OR REPLACE TEMP TABLE _stage_prop_prices (
    game_id VARCHAR, event_id VARCHAR, offset_minutes INTEGER, request_markets VARCHAR,
    cutoff_ts TIMESTAMPTZ, requested_ts TIMESTAMPTZ, snapshot_ts TIMESTAMPTZ,
    commence_ts TIMESTAMPTZ, home_team VARCHAR, away_team VARCHAR, bookmaker_key VARCHAR,
    bookmaker_last_update TIMESTAMPTZ, market_key VARCHAR, market_last_update TIMESTAMPTZ,
    player_name VARCHAR, outcome_name VARCHAR, point DOUBLE, price INTEGER,
    outcome_index INTEGER, line_copy INTEGER
)
"""

LINE_PARTITION: Final[str] = (
    "PARTITION BY event_id, offset_minutes, request_markets, bookmaker_key, market_key,"
    " player_name, point, line_copy"
)
PRICES_SELECT: Final[str] = f"""
    SELECT *,
           count(*) OVER ({LINE_PARTITION}) = 2
           AND count(DISTINCT outcome_name) OVER ({LINE_PARTITION}) = 2 AS paired
    FROM _stage_prop_prices
    ORDER BY game_id, offset_minutes, bookmaker_key, market_key, outcome_index
"""
"""The price table: staged rows plus ``paired``."""


@dataclass(frozen=True)
class LoadSummary:
    """Row counts from one load."""

    requests: int
    not_found: int
    games: int
    price_rows: int
    bookmakers: int
    players: int
    unpaired_rows: int
    repeated_lines: int


def read_records(path: Path) -> Iterator[dict[str, Any]]:
    """Each JSON line of the pull file, in file order."""
    with path.open() as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def _optional_int(value: object) -> int | None:
    return int(str(value)) if value is not None else None


def request_markets(record: dict[str, Any]) -> str:
    """The markets a request asked for, as the comma-joined text stored in both tables."""
    return ",".join(record["markets"])


def bronze_row(record: dict[str, Any]) -> dict[str, object]:
    """One request as a bronze row. A 404 has no snapshot, so its snapshot columns are NULL."""
    snapshot = record["snapshot"] or {}
    data = snapshot.get("data") or {}
    return {
        "game_id": record["game_id"],
        "event_id": record["event_id"],
        "offset_minutes": record["offset_minutes"],
        "request_markets": request_markets(record),
        "cutoff_ts": record["cutoff"],
        "requested_ts": record["requested"],
        "status": record["status"],
        "snapshot_ts": snapshot.get("timestamp"),
        "previous_ts": snapshot.get("previous_timestamp"),
        "next_ts": snapshot.get("next_timestamp"),
        "credits_remaining": _optional_int(record.get("remaining")),
        "credits_billed": _optional_int(record.get("last_cost")),
        "n_bookmakers": len(data.get("bookmakers", [])) if record["snapshot"] else None,
        "snapshot": json.dumps(record["snapshot"], separators=(",", ":"))
        if record["snapshot"]
        else None,
    }


def _check_outcome(market_key: str, outcome: dict[str, Any], where: str) -> float:
    """The outcome's line, after checking its side, player and line fit an Over/Under market.

    Raises:
        ValueError: If the side is not Over or Under, the player or the line is missing.
    """
    if outcome.get("name") not in SIDES:
        raise ValueError(f"{market_key} outcome {outcome.get('name')!r} in {where}")
    if not outcome.get("description"):
        raise ValueError(f"{market_key} outcome without a player in {where}")
    if outcome.get("point") is None:
        raise ValueError(f"{market_key} outcome without a line in {where}")
    return float(outcome["point"])


def _check_market(market_key: str, record: dict[str, Any], where: str) -> None:
    """Refuse a market that is not an Over/Under market or was not asked for.

    Raises:
        ValueError: With the market and request named.
    """
    if market_key in YES_NO_MARKETS:
        raise ValueError(f"{market_key} has no line and cannot be loaded ({where})")
    if market_key not in OVER_UNDER_MARKETS:
        raise ValueError(f"unexpected market {market_key!r} in {where}")
    if market_key not in record["markets"]:
        raise ValueError(f"market {market_key!r} was not requested in {where}")


def price_rows(record: dict[str, Any]) -> list[dict[str, object]]:
    """Every outcome price in one request, with its game, book and market timestamps.

    Raises:
        ValueError: If the snapshot is for another event, or a market or outcome does not fit.
    """
    snapshot = record["snapshot"]
    if not snapshot:
        return []
    data = snapshot["data"]
    if data.get("id") != record["event_id"]:
        raise ValueError(f"request {record['key']} returned event {data.get('id')!r}")
    shared = {
        "game_id": record["game_id"],
        "event_id": record["event_id"],
        "offset_minutes": record["offset_minutes"],
        "request_markets": request_markets(record),
        "cutoff_ts": record["cutoff"],
        "requested_ts": record["requested"],
        "snapshot_ts": snapshot.get("timestamp"),
        "commence_ts": data.get("commence_time"),
        "home_team": data.get("home_team"),
        "away_team": data.get("away_team"),
    }
    rows: list[dict[str, object]] = []
    for book in data.get("bookmakers", []):
        for market in book.get("markets", []):
            where = f"{record['key']} {book['key']}"
            _check_market(market["key"], record, where)
            seen: collections.Counter[tuple[object, ...]] = collections.Counter()
            for index, outcome in enumerate(market.get("outcomes", [])):
                point = _check_outcome(market["key"], outcome, where)
                line = (outcome["description"], outcome["name"], point)
                rows.append(
                    {
                        **shared,
                        "bookmaker_key": book["key"],
                        "bookmaker_last_update": book.get("last_update"),
                        "market_key": market["key"],
                        "market_last_update": market.get("last_update"),
                        "player_name": outcome["description"],
                        "outcome_name": outcome["name"],
                        "point": point,
                        "price": int(outcome["price"]),
                        "outcome_index": index,
                        "line_copy": seen[line],
                    }
                )
                seen[line] += 1
    return rows


def _frame(rows: Sequence[dict[str, object]], columns: Sequence[str], group: str) -> pd.DataFrame:
    """Rows as a frame in column order, with timestamp, float and integer columns typed."""
    frame = pd.DataFrame(list(rows), columns=list(columns))
    for column in TIMESTAMP_COLUMNS[group]:
        frame[column] = pd.to_datetime(frame[column], utc=True, format="ISO8601")
    if "point" in frame:
        frame["point"] = frame["point"].astype("float64")
    for column in INTEGER_COLUMNS[group]:
        frame[column] = frame[column].astype("Int64")
    return frame


def _append(connection: duckdb.DuckDBPyConnection, table: str, frame: pd.DataFrame) -> None:
    connection.register("_batch", frame)
    try:
        connection.execute(f"INSERT INTO {table} SELECT * FROM _batch")
    finally:
        connection.unregister("_batch")


STAGING_CHECKS: Final[dict[str, str]] = {
    "duplicate request keys": """
        SELECT count(*) - count(DISTINCT (event_id, offset_minutes, request_markets))
        FROM _stage_prop_bronze""",
    "statuses other than 200 and 404": """
        SELECT count(*) FROM _stage_prop_bronze WHERE status NOT IN (200, 404)""",
    "200s without a snapshot": """
        SELECT count(*) FROM _stage_prop_bronze WHERE status = 200 AND snapshot_ts IS NULL""",
    "snapshots at or after the cutoff": """
        SELECT count(*) FROM _stage_prop_bronze WHERE snapshot_ts >= cutoff_ts""",
    "snapshots after the requested time": """
        SELECT count(*) FROM _stage_prop_bronze WHERE snapshot_ts > requested_ts""",
    "games with more than one event": """
        SELECT count(*) FROM (
            SELECT game_id FROM _stage_prop_bronze GROUP BY game_id
            HAVING count(DISTINCT event_id) > 1
        )""",
    "games without a closing moneyline": f"""
        SELECT count(*) FROM (
            SELECT game_id FROM _stage_prop_bronze EXCEPT SELECT game_id FROM {CLOSE_TABLE}
        )""",
    "duplicate price keys": """
        SELECT count(*) - count(DISTINCT (event_id, offset_minutes, request_markets,
                                          bookmaker_key, market_key, player_name, outcome_name,
                                          point, line_copy))
        FROM _stage_prop_prices""",
    "prices that are not American odds": """
        SELECT count(*) FROM _stage_prop_prices WHERE price IS NULL OR abs(price) < 100""",
    "price rows without a 200 request": """
        SELECT count(*) FROM (
            SELECT event_id, offset_minutes, request_markets FROM _stage_prop_prices
            EXCEPT SELECT event_id, offset_minutes, request_markets FROM _stage_prop_bronze
            WHERE status = 200
        )""",
    "price rows from another snapshot than the request's": """
        SELECT count(*) FROM _stage_prop_prices p
        JOIN _stage_prop_bronze b USING (event_id, offset_minutes, request_markets)
        WHERE p.snapshot_ts IS DISTINCT FROM b.snapshot_ts OR p.game_id <> b.game_id""",
}
"""Each must count zero, or the load stops before any table is replaced."""


def check_staging(connection: duckdb.DuckDBPyConnection) -> None:
    """Refuse to publish tables that break the keys, the timing or the price rules.

    Raises:
        RuntimeError: Naming every failed check and its count.
    """
    failures = {name: fetch_count(connection, sql) for name, sql in STAGING_CHECKS.items()}
    failures = {name: count for name, count in failures.items() if count}
    if failures:
        raise RuntimeError(f"staging checks failed: {failures}")


def load_file(path: Path, connection: duckdb.DuckDBPyConnection) -> LoadSummary:
    """Read the pull file and rebuild the two player prop tables from it.

    Raises:
        RuntimeError: If the file has no records or a staging check fails (the published tables
            are left as they were).
    """
    connection.execute(BRONZE_DDL)
    connection.execute(PRICES_DDL)
    try:
        staged = 0
        for batch in itertools.batched(read_records(path), BATCH_RECORDS):
            staged += len(batch)
            bronze = _frame([bronze_row(record) for record in batch], BRONZE_COLUMNS, "bronze")
            prices = _frame(
                [row for record in batch for row in price_rows(record)], PRICE_COLUMNS, "prices"
            )
            _append(connection, "_stage_prop_bronze", bronze)
            _append(connection, "_stage_prop_prices", prices)
            if staged % 5_000 < BATCH_RECORDS:
                logger.info("staged %d requests", staged)
        if not staged:
            raise RuntimeError(f"no records in {path}")
        check_staging(connection)
        connection.execute("BEGIN TRANSACTION")
        try:
            materialize_table(connection, BRONZE_BUILD, "SELECT * FROM _stage_prop_bronze")
            materialize_table(connection, PRICES_BUILD, PRICES_SELECT)
            connection.execute("COMMIT")
        except BaseException:
            connection.execute("ROLLBACK")
            raise
    finally:
        connection.execute("DROP TABLE IF EXISTS _stage_prop_bronze")
        connection.execute("DROP TABLE IF EXISTS _stage_prop_prices")
    return summarize(connection)


def summarize(connection: duckdb.DuckDBPyConnection) -> LoadSummary:
    """Counts from the two published tables."""
    requests, not_found, games = query_row(
        connection,
        f"SELECT count(*), count(*) FILTER (WHERE status = 404), count(DISTINCT game_id)"
        f" FROM {BRONZE_TABLE}",
    )
    rows, books, players, unpaired, repeated = query_row(
        connection,
        f"""SELECT count(*), count(DISTINCT bookmaker_key), count(DISTINCT player_name),
                   count(*) FILTER (WHERE NOT paired), count(*) FILTER (WHERE line_copy > 0)
            FROM {PRICES_TABLE}""",
    )
    return LoadSummary(
        requests=requests,
        not_found=not_found,
        games=games,
        price_rows=rows,
        bookmakers=books,
        players=players,
        unpaired_rows=unpaired,
        repeated_lines=repeated,
    )


def default_input() -> Path:
    """The player prop pull's default output file."""
    return get_settings().paths.data_dir / "raw" / "odds_api" / OUTPUT_NAME


def main(argv: Sequence[str] | None = None) -> int:
    """Load the player prop pull file into its bronze and silver tables."""
    parser = argparse.ArgumentParser(description="Load the NBA player prop pull into the warehouse")
    parser.add_argument(
        "--in",
        dest="source",
        type=Path,
        default=None,
        help=f"pull file (default: data/raw/odds_api/{OUTPUT_NAME})",
    )
    args = parser.parse_args(argv)
    source = args.source if args.source is not None else default_input()
    if not source.exists():
        print(f"no pull file at {source}", file=sys.stderr)
        return 1
    with connect() as connection:
        bootstrap(connection)
        summary = load_file(source, connection)
    logger.info(
        "loaded %d requests (%d not found) for %d games | %d price rows | %d bookmakers | "
        "%d players | %d unpaired rows | %d repeated-line rows",
        summary.requests,
        summary.not_found,
        summary.games,
        summary.price_rows,
        summary.bookmakers,
        summary.players,
        summary.unpaired_rows,
        summary.repeated_lines,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
