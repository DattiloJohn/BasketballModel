"""Tests for src/odds/odds_api_props_load.py: counts, line repeats, pairing and refusals.

Synthetic pull records and an in-memory DuckDB only; no warehouse file, no network.
"""

from __future__ import annotations

import copy
import json
import tempfile
import unittest
from pathlib import Path
from typing import Any

import duckdb

from src.odds import odds_api_props_load as pl

MARKETS = ["player_points", "player_rebounds"]
CUTOFF = "2025-01-10T00:30:00Z"


def outcome(side: str, player: str, point: float, price: int) -> dict[str, object]:
    return {"name": side, "description": player, "price": price, "point": point}


def market(key: str, outcomes: list[dict[str, object]]) -> dict[str, object]:
    return {"key": key, "last_update": "2025-01-10T00:20:30Z", "outcomes": outcomes}


def record(
    game_id: str = "g1", event_id: str = "ev1", offset: int = 0, books: list[Any] | None = None
) -> dict[str, Any]:
    if books is None:
        books = [
            {
                "key": "draftkings",
                "last_update": "2025-01-10T00:20:00Z",
                "markets": [
                    market(
                        "player_points",
                        [
                            outcome("Over", "Ann A", 20.5, -110),
                            outcome("Under", "Ann A", 20.5, -110),
                            outcome("Over", "Bo B", 10.5, 120),
                        ],
                    ),
                    market(
                        "player_rebounds",
                        [
                            outcome("Over", "Ann A", 5.5, -120),
                            outcome("Under", "Ann A", 5.5, 100),
                            outcome("Over", "Ann A", 5.5, -125),
                            outcome("Under", "Ann A", 5.5, 105),
                        ],
                    ),
                ],
            }
        ]
    return {
        "key": f"{event_id}|{offset}|{','.join(MARKETS)}",
        "game_id": game_id,
        "event_id": event_id,
        "offset_minutes": offset,
        "markets": MARKETS,
        "cutoff": CUTOFF,
        "requested": "2025-01-10T00:29:59Z",
        "status": 200,
        "remaining": "4999000",
        "last_cost": "20",
        "snapshot": {
            "timestamp": "2025-01-10T00:25:00Z",
            "previous_timestamp": "2025-01-10T00:20:00Z",
            "next_timestamp": "2025-01-10T00:30:00Z",
            "data": {
                "id": event_id,
                "commence_time": CUTOFF,
                "home_team": "Home",
                "away_team": "Away",
                "bookmakers": books,
            },
        },
    }


def not_found(game_id: str = "g2", event_id: str = "ev2") -> dict[str, Any]:
    return {
        **record(game_id, event_id),
        "status": 404,
        "remaining": None,
        "last_cost": None,
        "snapshot": None,
    }


def connection_with_games(*games: str) -> duckdb.DuckDBPyConnection:
    connection = duckdb.connect()
    connection.execute("CREATE SCHEMA gold")
    connection.execute("CREATE SCHEMA bronze")
    connection.execute("CREATE SCHEMA silver")
    connection.execute("CREATE SCHEMA meta")
    rows = ", ".join(f"('{game}')" for game in games)
    connection.execute(
        f"CREATE TABLE gold.odds_api_close_by_game AS SELECT * FROM (VALUES {rows}) t(game_id)"
    )
    return connection


def write(directory: str, records: list[dict[str, Any]]) -> Path:
    path = Path(directory) / "props.jsonl"
    path.write_text("".join(json.dumps(item) + "\n" for item in records))
    return path


class TestRows(unittest.TestCase):
    def test_price_rows_number_repeated_lines_and_keep_every_outcome(self) -> None:
        rows = pl.price_rows(record())
        self.assertEqual(len(rows), 7)
        repeats = [r for r in rows if r["market_key"] == "player_rebounds"]
        self.assertEqual([r["line_copy"] for r in repeats], [0, 0, 1, 1])
        self.assertEqual([r["outcome_index"] for r in repeats], [0, 1, 2, 3])
        self.assertEqual(rows[0]["player_name"], "Ann A")
        self.assertEqual(rows[0]["request_markets"], "player_points,player_rebounds")

    def test_a_404_has_a_bronze_row_with_empty_snapshot_columns_and_no_prices(self) -> None:
        item = not_found()
        row = pl.bronze_row(item)
        self.assertEqual((row["status"], row["snapshot_ts"], row["snapshot"]), (404, None, None))
        self.assertEqual(pl.price_rows(item), [])

    def test_refusals(self) -> None:
        bad_side = record()
        bad_side["snapshot"]["data"]["bookmakers"][0]["markets"][0]["outcomes"][0]["name"] = "Yes"
        no_line = record()
        del no_line["snapshot"]["data"]["bookmakers"][0]["markets"][0]["outcomes"][0]["point"]
        other_event = record()
        other_event["snapshot"]["data"]["id"] = "other"
        yes_no = record(
            books=[{"key": "dk", "markets": [market("player_first_basket", [])]}],
        )
        unrequested = record(
            books=[{"key": "dk", "markets": [market("player_threes", [])]}],
        )
        unknown = record(books=[{"key": "dk", "markets": [market("player_dunks", [])]}])
        for bad in (bad_side, no_line, other_event, yes_no, unrequested, unknown):
            with self.assertRaises(ValueError):
                pl.price_rows(bad)


class TestLoad(unittest.TestCase):
    def setUp(self) -> None:
        self.directory = tempfile.TemporaryDirectory()

    def tearDown(self) -> None:
        self.directory.cleanup()

    def load(self, records: list[dict[str, Any]], games: tuple[str, ...] = ("g1", "g2")) -> Any:
        connection = connection_with_games(*games)
        summary = pl.load_file(write(self.directory.name, records), connection)
        return connection, summary

    def test_counts_pairing_and_the_404(self) -> None:
        connection, summary = self.load([record(), not_found()])
        self.assertEqual((summary.requests, summary.not_found, summary.games), (2, 1, 2))
        self.assertEqual((summary.price_rows, summary.bookmakers, summary.players), (7, 1, 2))
        paired = dict(
            connection.execute(
                "SELECT player_name || point || line_copy, bool_and(paired) "
                "FROM silver.odds_api_player_prop_prices GROUP BY ALL"
            ).fetchall()
        )
        self.assertTrue(paired["Ann A20.50"])
        self.assertFalse(paired["Bo B10.50"])
        self.assertEqual(summary.unpaired_rows, 1)
        self.assertEqual(summary.repeated_lines, 2)

    def test_a_rerun_replaces_the_tables(self) -> None:
        connection, _ = self.load([record(), record(offset=30)])
        pl.load_file(write(self.directory.name, [record()]), connection)
        self.assertEqual(
            connection.execute(
                "SELECT count(*) FROM bronze.odds_api_player_prop_snapshots"
            ).fetchone(),
            (1,),
        )

    def assert_refused(
        self, records: list[dict[str, Any]], games: tuple[str, ...] = ("g1", "g2")
    ) -> None:
        connection = connection_with_games(*games)
        with self.assertRaises(RuntimeError):
            pl.load_file(write(self.directory.name, records), connection)
        published = connection.execute(
            "SELECT count(*) FROM information_schema.tables "
            "WHERE table_name LIKE 'odds_api_player_prop%'"
        ).fetchone()
        self.assertEqual(published, (0,))

    def test_staging_checks_refuse_and_publish_nothing(self) -> None:
        late = record()
        late["snapshot"]["timestamp"] = "2025-01-10T00:31:00Z"
        after_request = record()
        after_request["snapshot"]["timestamp"] = "2025-01-10T00:29:59.5Z"
        bad_price = copy.deepcopy(record())
        bad_price["snapshot"]["data"]["bookmakers"][0]["markets"][0]["outcomes"][0]["price"] = 50
        self.assert_refused([record(), record()])  # a repeated request
        self.assert_refused([late])  # a snapshot at or after the cutoff
        self.assert_refused([after_request])  # a snapshot after the requested time
        self.assert_refused([bad_price])  # not an American price
        self.assert_refused([record(), record(event_id="ev9", offset=30)])  # two events, one game
        self.assert_refused([record(game_id="g9")])  # a game with no closing moneyline
        self.assert_refused([])  # an empty file


if __name__ == "__main__":
    unittest.main()
