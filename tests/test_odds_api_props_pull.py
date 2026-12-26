"""Tests for src/odds/odds_api_props_pull.py: the plan, probe, cost, resume and errors.

Fake HTTP getters and an in-memory DuckDB only; no network call and no API key.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import duckdb

from src.odds import odds_api_props_pull as pp
from src.odds.odds_api_pull import DEFAULT_BOOKS, OddsApiError, PullSettings, iso_utc
from tests.test_odds_api_pull import FakeResponse, RecordingGetter

KEY = "secret-key-123"
CUTOFF = dt.datetime(2025, 1, 10, 0, 30, tzinfo=dt.UTC)
GAMES: list[pp.Game] = [
    ("0022400500", "ev_a", CUTOFF),
    ("0022400501", "ev_b", CUTOFF + dt.timedelta(hours=1)),
]
MARKETS = ("player_points", "player_rebounds")


def snapshot(event_id: str = "ev_a", markets: tuple[str, ...] = MARKETS) -> dict[str, object]:
    return {
        "timestamp": "2025-01-10T00:25:00Z",
        "data": {
            "id": event_id,
            "bookmakers": [
                {"key": "draftkings", "markets": [{"key": m, "outcomes": []} for m in markets]}
            ],
        },
    }


def ok(remaining: int = 5000, last: int = 20) -> FakeResponse:
    headers = {"x-requests-remaining": str(remaining), "x-requests-last": str(last)}
    return FakeResponse(200, snapshot(), headers)


def settings(getter: object, reserve: int = 0) -> PullSettings:
    return PullSettings(
        get=getter,  # type: ignore[arg-type]
        api_key=KEY,
        books=DEFAULT_BOOKS,
        workers=1,
        reserve=reserve,
    )


class TestPlan(unittest.TestCase):
    def test_closes_come_first_then_each_earlier_offset(self) -> None:
        plan = pp.request_plan(GAMES, MARKETS, (0, 30))
        self.assertEqual(
            [request.key for request in plan],
            [
                "ev_a|0|player_points,player_rebounds",
                "ev_b|0|player_points,player_rebounds",
                "ev_a|30|player_points,player_rebounds",
                "ev_b|30|player_points,player_rebounds",
            ],
        )

    def test_the_close_is_asked_for_one_second_before_tip_off(self) -> None:
        close, half_hour = pp.request_plan(GAMES[:1], MARKETS, (0, 30))
        self.assertEqual(iso_utc(close.instant), "2025-01-10T00:29:59Z")
        self.assertEqual(iso_utc(half_hour.instant), "2025-01-10T00:00:00Z")

    def test_default_offsets_are_every_half_hour_for_three_hours(self) -> None:
        self.assertEqual(pp.OFFSETS_MINUTES, (0, 30, 60, 90, 120, 150, 180))

    def test_cost_is_ten_per_market_for_up_to_ten_books(self) -> None:
        self.assertEqual(pp.credits_per_request(DEFAULT_BOOKS, MARKETS), 20)
        self.assertEqual(pp.credits_per_request(DEFAULT_BOOKS, pp.STANDARD_MARKETS), 230)

    def test_standard_markets_have_no_alternates_or_fantasy(self) -> None:
        self.assertEqual(len(pp.STANDARD_MARKETS), 23)
        self.assertFalse(any(m.endswith("_alternate") for m in pp.STANDARD_MARKETS))
        self.assertNotIn("player_fantasy_points", pp.STANDARD_MARKETS)

    def test_parse_markets(self) -> None:
        self.assertEqual(pp.parse_markets("standard"), pp.STANDARD_MARKETS)
        self.assertEqual(
            pp.parse_markets("player_rebounds, player_points"), ("player_points", "player_rebounds")
        )
        for bad in ("", "player_points_alternate", "h2h"):
            with self.assertRaises(argparse.ArgumentTypeError):
                pp.parse_markets(bad)

    def test_parse_offsets(self) -> None:
        self.assertEqual(pp.parse_offsets("0, 30,30,60"), (0, 30, 60))
        with self.assertRaises(argparse.ArgumentTypeError):
            pp.parse_offsets("-5")

    def test_probe_games_are_spread_from_first_to_last(self) -> None:
        games: list[pp.Game] = [(str(i), f"e{i}", CUTOFF) for i in range(10)]
        self.assertEqual([g[0] for g in pp.probe_games(games, 3)], ["0", "4", "9"])
        self.assertEqual(len(pp.probe_games(games, 50)), 10)
        self.assertEqual([g[0] for g in pp.probe_games(games, 1)], ["0"])


class TestSince(unittest.TestCase):
    def test_games_before_the_history_starts_are_skipped_by_new_york_date(self) -> None:
        games: list[pp.Game] = [
            ("old", "e0", dt.datetime(2023, 5, 3, 3, 0, tzinfo=dt.UTC)),  # 2 May, 11 PM in New York
            ("first", "e1", dt.datetime(2023, 5, 3, 23, 30, tzinfo=dt.UTC)),
            ("later", "e2", dt.datetime(2024, 1, 5, 1, 0, tzinfo=dt.UTC)),
        ]
        self.assertEqual(pp.PROPS_HISTORY_START, dt.date(2023, 5, 3))
        self.assertEqual(
            [g[0] for g in pp.games_since(games, pp.PROPS_HISTORY_START)], ["first", "later"]
        )
        self.assertEqual([g[0] for g in pp.games_since(games, dt.date(2024, 1, 1))], ["later"])

    def test_since_defaults_to_the_history_start(self) -> None:
        args = pp.parse_args(["--markets", "player_points"])
        self.assertEqual(args.since, pp.PROPS_HISTORY_START)
        args = pp.parse_args(["--markets", "player_points", "--since", "2024-01-01"])
        self.assertEqual(args.since, dt.date(2024, 1, 1))


class TestCloseGames(unittest.TestCase):
    def test_one_event_per_game_from_its_usable_closes(self) -> None:
        connection = duckdb.connect()
        connection.execute("CREATE SCHEMA gold")
        connection.execute("CREATE SCHEMA silver")
        connection.execute("""
            CREATE TABLE gold.odds_api_close_by_game AS SELECT * FROM (VALUES
                ('g2', TIMESTAMPTZ '2025-01-10 01:30:00+00'),
                ('g1', TIMESTAMPTZ '2025-01-10 00:30:00+00'),
                ('g3', TIMESTAMPTZ '2025-01-10 02:30:00+00')
            ) t(game_id, cutoff_ts)""")
        connection.execute("""
            CREATE TABLE silver.odds_api_close_h2h AS SELECT * FROM (VALUES
                ('g1', 'e1', true), ('g1', 'e1', true), ('g1', 'e9', false),
                ('g2', 'e2', true),
                ('g3', 'e3', true), ('g3', 'e4', true)
            ) t(game_id, event_id, usable)""")
        games = pp.close_games(connection)
        self.assertEqual([(g, e) for g, e, _ in games], [("g1", "e1"), ("g2", "e2")])
        self.assertEqual(games[0][2], CUTOFF)


class TestFetch(unittest.TestCase):
    REQUEST = pp.request_plan(GAMES[:1], MARKETS, (0,))[0]

    def test_requests_the_event_endpoint_with_books_markets_and_time(self) -> None:
        getter = RecordingGetter([ok()])
        result = pp.fetch_event_odds(getter, KEY, self.REQUEST, DEFAULT_BOOKS)
        self.assertEqual((result.status, result.last_cost), (200, "20"))
        call = getter.calls[0]
        self.assertTrue(call.url.endswith("/historical/sports/basketball_nba/events/ev_a/odds"))
        self.assertEqual(call.params["markets"], "player_points,player_rebounds")
        self.assertEqual(call.params["bookmakers"], ",".join(DEFAULT_BOOKS))
        self.assertEqual(call.params["date"], "2025-01-10T00:29:59Z")

    def test_a_404_is_a_result(self) -> None:
        getter = RecordingGetter([FakeResponse(404, {"message": "Event not found"})])
        result = pp.fetch_event_odds(getter, KEY, self.REQUEST, DEFAULT_BOOKS)
        self.assertEqual((result.status, result.body), (404, None))

    def test_other_client_errors_raise_without_the_key(self) -> None:
        getter = RecordingGetter([FakeResponse(401, text=f"bad {KEY}")])
        with self.assertRaises(OddsApiError) as caught:
            pp.fetch_event_odds(getter, KEY, self.REQUEST, DEFAULT_BOOKS)
        self.assertNotIn(KEY, str(caught.exception))

    def test_a_200_without_an_event_snapshot_raises(self) -> None:
        getter = RecordingGetter([FakeResponse(200, {"data": []})])
        with self.assertRaises(OddsApiError):
            pp.fetch_event_odds(getter, KEY, self.REQUEST, DEFAULT_BOOKS)

    def test_server_errors_are_retried(self) -> None:
        getter = RecordingGetter([FakeResponse(503, text="busy"), ok()])
        with mock.patch("time.sleep"):
            result = pp.fetch_event_odds(getter, KEY, self.REQUEST, DEFAULT_BOOKS)
        self.assertEqual((result.status, len(getter.calls)), (200, 2))


class TestRunPull(unittest.TestCase):
    def setUp(self) -> None:
        self.directory = tempfile.TemporaryDirectory()
        self.out = Path(self.directory.name) / "props.jsonl"

    def tearDown(self) -> None:
        self.directory.cleanup()

    def test_writes_one_record_per_request_including_404s(self) -> None:
        getter = RecordingGetter([ok(), FakeResponse(404, {"message": "no"})])
        plan = pp.request_plan(GAMES, MARKETS, (0,))
        code = pp.run_pull(plan=plan, out=self.out, settings=settings(getter), max_requests=0)
        records = [json.loads(line) for line in self.out.read_text().splitlines()]
        self.assertEqual(code, 0)
        self.assertEqual([r["status"] for r in records], [200, 404])
        self.assertEqual(records[0]["game_id"], "0022400500")
        self.assertEqual(records[0]["markets"], list(MARKETS))
        self.assertEqual(records[0]["last_cost"], "20")
        self.assertIsNone(records[1]["snapshot"])
        self.assertNotIn(KEY, self.out.read_text())

    def test_a_rerun_skips_finished_requests_but_not_other_markets(self) -> None:
        plan = pp.request_plan(GAMES, MARKETS, (0,))
        pp.run_pull(
            plan=plan,
            out=self.out,
            settings=settings(RecordingGetter([ok(), ok()])),
            max_requests=0,
        )
        again = RecordingGetter([])
        pp.run_pull(plan=plan, out=self.out, settings=settings(again), max_requests=0)
        self.assertEqual(len(again.calls), 0)
        other = pp.request_plan(GAMES, ("player_assists",), (0,))
        more = RecordingGetter([ok(), ok()])
        pp.run_pull(plan=other, out=self.out, settings=settings(more), max_requests=0)
        self.assertEqual(len(more.calls), 2)

    def test_stops_below_the_reserve(self) -> None:
        plan = pp.request_plan(GAMES, MARKETS, (0, 30, 60))
        getter = RecordingGetter([ok(remaining=900) for _ in range(6)])
        code = pp.run_pull(plan=plan, out=self.out, settings=settings(getter, 1000), max_requests=0)
        self.assertEqual(code, 2)
        self.assertLess(len(getter.calls), len(plan))

    def test_a_fatal_error_stops_the_pull(self) -> None:
        plan = pp.request_plan(GAMES, MARKETS, (0,))
        getter = RecordingGetter([FakeResponse(401, text="bad"), ok()])
        with self.assertRaises(OddsApiError):
            pp.run_pull(plan=plan, out=self.out, settings=settings(getter), max_requests=0)

    def test_the_probe_summary_counts_games_and_book_listings_per_market(self) -> None:
        plan = pp.request_plan(GAMES, MARKETS, (0,))
        getter = RecordingGetter(
            [
                ok(),
                FakeResponse(
                    200,
                    snapshot("ev_b", ("player_points",)),
                    {"x-requests-remaining": "1", "x-requests-last": "10"},
                ),
            ]
        )
        pp.run_pull(plan=plan, out=self.out, settings=settings(getter), max_requests=0)
        self.assertEqual(
            pp.summarize_probe(self.out),
            {
                "player_points": {"games": 2, "book_listings": 2},
                "player_rebounds": {"games": 1, "book_listings": 1},
            },
        )


class TestMain(unittest.TestCase):
    def test_dry_run_and_missing_key_make_no_odds_request(self) -> None:
        with (
            mock.patch.object(pp, "connect"),
            mock.patch.object(pp, "close_games", return_value=GAMES),
            mock.patch("requests.get") as get,
            mock.patch.dict("os.environ", {"ODDS_API_KEY": ""}),
            tempfile.TemporaryDirectory() as directory,
        ):
            out = str(Path(directory) / "p.jsonl")
            self.assertEqual(pp.main(["--markets", "standard", "--dry-run", "--out", out]), 0)
            self.assertEqual(pp.main(["--markets", "player_points", "--out", out]), 1)
            self.assertEqual(pp.main(["--markets", "standard", "--probe", "1", "--out", out]), 1)
        get.assert_not_called()

    def test_markets_are_required(self) -> None:
        with self.assertRaises(SystemExit):
            pp.parse_args([])


if __name__ == "__main__":
    unittest.main()
