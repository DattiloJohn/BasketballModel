"""Tests for src/odds/odds_api_pull.py: game days, the hourly grid, cost, resume and errors.

Fake HTTP getters and an in-memory DuckDB only; no network call and no API key.
"""

from __future__ import annotations

import datetime as dt
import json
import tempfile
import unittest
from pathlib import Path
from typing import NamedTuple
from unittest import mock

import duckdb
import requests

from src.odds import odds_api_pull as oap

KEY = "secret-key-123"


class FakeResponse:
    def __init__(
        self,
        status: int,
        body: object = None,
        headers: dict[str, str] | None = None,
        text: str = "",
    ) -> None:
        self.status_code = status
        self._body = body
        self.headers = headers or {}
        self.text = text or json.dumps(body)

    def json(self) -> object:
        return self._body

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            raise RuntimeError(f"HTTP {self.status_code}")


class RecordedCall(NamedTuple):
    url: str
    params: dict[str, str]


class RecordingGetter:
    """A stand-in for ``requests.get``: returns the queued responses in order, records each call."""

    def __init__(self, responses: list[FakeResponse]) -> None:
        self.responses = responses
        self.calls: list[RecordedCall] = []

    def __call__(
        self, url: str, params: dict[str, str] | None = None, timeout: int = 0
    ) -> FakeResponse:
        self.calls.append(RecordedCall(url, params or {}))
        return self.responses.pop(0)


def ok(remaining: int = 5000) -> FakeResponse:
    return FakeResponse(
        200, {"timestamp": "x", "data": []}, {"x-requests-remaining": str(remaining)}
    )


def settings(getter: RecordingGetter, reserve: int = 0) -> oap.PullSettings:
    return oap.PullSettings(
        get=getter, api_key=KEY, books=oap.DEFAULT_BOOKS, workers=1, reserve=reserve
    )


class TestGameDates(unittest.TestCase):
    def test_distinct_dates_of_the_chosen_seasons(self) -> None:
        connection = duckdb.connect()
        connection.execute("CREATE SCHEMA silver")
        connection.execute("""
            CREATE TABLE silver.games AS SELECT * FROM (VALUES
                (2022, DATE '2023-06-12'), (2023, DATE '2023-10-24'), (2023, DATE '2023-10-24'),
                (2023, DATE '2024-06-17'), (2025, DATE '2025-10-21')
            ) t(season, game_date)""")
        self.assertEqual(
            oap.game_dates(connection, [2023, 2025]),
            [dt.date(2023, 10, 24), dt.date(2024, 6, 17), dt.date(2025, 10, 21)],
        )


class TestSince(unittest.TestCase):
    def test_game_days_before_the_history_starts_are_skipped(self) -> None:
        connection = duckdb.connect()
        connection.execute("CREATE SCHEMA silver")
        connection.execute("""
            CREATE TABLE silver.games AS SELECT * FROM (VALUES
                (2019, DATE '2020-03-10'), (2019, DATE '2020-06-05'), (2019, DATE '2020-06-06'),
                (2019, DATE '2020-07-30'), (2020, DATE '2020-12-22')
            ) t(season, game_date)""")
        seasons = [2019, 2020]
        self.assertEqual(
            oap.game_dates(connection, seasons),
            [dt.date(2020, 6, 6), dt.date(2020, 7, 30), dt.date(2020, 12, 22)],
        )
        self.assertEqual(
            oap.game_dates(connection, seasons, since=dt.date(2020, 8, 1)), [dt.date(2020, 12, 22)]
        )
        self.assertEqual(oap.HISTORY_START, dt.date(2020, 6, 6))

    def test_since_is_a_date(self) -> None:
        self.assertEqual(oap.parse_args(["--since", "2021-01-02"]).since, dt.date(2021, 1, 2))
        self.assertEqual(oap.parse_args([]).since, oap.HISTORY_START)
        with self.assertRaises(SystemExit):
            oap.parse_args(["--since", "soon"])


class TestPlan(unittest.TestCase):
    def test_hourly_instants_in_new_york_time(self) -> None:
        instants = oap.day_instants(dt.date(2024, 1, 15))
        self.assertEqual(len(instants), 24)
        self.assertEqual(oap.iso_utc(instants[0]), "2024-01-15T05:00:00Z")
        self.assertEqual(oap.iso_utc(instants[-1]), "2024-01-16T04:00:00Z")

    def test_clock_change_days(self) -> None:
        self.assertEqual(len(oap.day_instants(dt.date(2024, 3, 10))), 23)
        self.assertEqual(len(oap.day_instants(dt.date(2023, 11, 5))), 25)

    def test_the_plan_is_sorted_and_without_repeats(self) -> None:
        plan = oap.request_plan([dt.date(2024, 1, 16), dt.date(2024, 1, 15), dt.date(2024, 1, 15)])
        self.assertEqual(len(plan), 48)
        self.assertEqual(plan, sorted(plan))

    def test_seven_books_are_one_region_so_a_snapshot_costs_ten(self) -> None:
        self.assertEqual(oap.credits_per_request(oap.DEFAULT_BOOKS), 10)
        self.assertEqual(oap.credits_per_request(["b"] * 11), 20)

    def test_parse_seasons(self) -> None:
        self.assertEqual(oap.parse_seasons("2025, 2023,2023"), (2023, 2025))


class TestFetch(unittest.TestCase):
    INSTANT = dt.datetime(2024, 1, 15, 23, tzinfo=dt.UTC)

    def test_requests_the_nba_moneyline(self) -> None:
        getter = RecordingGetter([ok()])
        _, remaining = oap.fetch_snapshot(getter, KEY, self.INSTANT, oap.DEFAULT_BOOKS)
        self.assertEqual(remaining, "5000")
        call = getter.calls[0]
        self.assertTrue(call.url.endswith("/historical/sports/basketball_nba/odds"))
        self.assertEqual(call.params["markets"], "h2h")
        self.assertEqual(call.params["bookmakers"], ",".join(oap.DEFAULT_BOOKS))
        self.assertEqual(call.params["date"], "2024-01-15T23:00:00Z")

    def test_a_client_error_raises_without_the_key(self) -> None:
        getter = RecordingGetter([FakeResponse(401, text=f"bad {KEY}")])
        with self.assertRaises(oap.OddsApiError) as caught:
            oap.fetch_snapshot(getter, KEY, self.INSTANT, oap.DEFAULT_BOOKS)
        self.assertNotIn(KEY, str(caught.exception))

    def test_a_200_without_a_snapshot_raises(self) -> None:
        getter = RecordingGetter([FakeResponse(200, {"message": "no"})])
        with self.assertRaises(oap.OddsApiError):
            oap.fetch_snapshot(getter, KEY, self.INSTANT, oap.DEFAULT_BOOKS)

    def test_server_and_network_errors_are_retried(self) -> None:
        calls: list[int] = []

        def get(url: str, params: dict[str, str] | None = None, timeout: int = 0) -> FakeResponse:
            calls.append(1)
            if len(calls) == 1:
                raise requests.ConnectionError(f"failed for {url}?apiKey={KEY}")
            if len(calls) == 2:
                return FakeResponse(503, text="busy")
            return ok()

        with mock.patch("time.sleep"):
            oap.fetch_snapshot(get, KEY, self.INSTANT, oap.DEFAULT_BOOKS)
        self.assertEqual(len(calls), 3)


class TestRunPull(unittest.TestCase):
    DAY = (dt.date(2024, 1, 15),)

    def setUp(self) -> None:
        self.directory = tempfile.TemporaryDirectory()
        self.out = Path(self.directory.name) / "nba.jsonl"

    def tearDown(self) -> None:
        self.directory.cleanup()

    def test_writes_one_record_per_hour_and_resumes(self) -> None:
        first = RecordingGetter([ok() for _ in range(5)])
        oap.run_pull(dates=self.DAY, out=self.out, settings=settings(first), max_requests=5)
        rest = RecordingGetter([ok() for _ in range(19)])
        code = oap.run_pull(dates=self.DAY, out=self.out, settings=settings(rest), max_requests=0)
        records = [json.loads(line) for line in self.out.read_text().splitlines()]
        self.assertEqual((code, len(records), len(rest.calls)), (0, 24, 19))
        self.assertEqual(len({record["requested"] for record in records}), 24)
        self.assertNotIn(KEY, self.out.read_text())

    def test_a_partial_last_line_is_dropped_and_refetched(self) -> None:
        self.out.write_text('{"requested": "2024-01-15T05:00:00Z", "remaining": "1", "snap')
        getter = RecordingGetter([ok() for _ in range(24)])
        oap.run_pull(dates=self.DAY, out=self.out, settings=settings(getter), max_requests=0)
        self.assertEqual(len(getter.calls), 24)
        self.assertEqual(len(self.out.read_text().splitlines()), 24)

    def test_a_whole_last_record_without_its_newline_is_kept(self) -> None:
        getter = RecordingGetter([ok() for _ in range(24)])
        oap.run_pull(dates=self.DAY, out=self.out, settings=settings(getter), max_requests=0)
        whole = self.out.read_text()
        self.out.write_text(whole.rstrip("\n"))
        again = RecordingGetter([])
        oap.run_pull(dates=self.DAY, out=self.out, settings=settings(again), max_requests=0)
        self.assertEqual(len(again.calls), 0)
        self.assertEqual(self.out.read_text(), whole)

    def test_a_cut_record_that_ends_in_a_brace_is_refetched_in_the_same_run(self) -> None:
        self.out.write_text('{"requested": "2024-01-15T05:00:00Z", "snapshot": {"data": [{}')
        getter = RecordingGetter([ok() for _ in range(24)])
        oap.run_pull(dates=self.DAY, out=self.out, settings=settings(getter), max_requests=0)
        self.assertEqual(len(getter.calls), 24)
        self.assertEqual(len(self.out.read_text().splitlines()), 24)

    def test_stops_below_the_reserve(self) -> None:
        getter = RecordingGetter([ok(remaining=900) for _ in range(24)])
        code = oap.run_pull(
            dates=self.DAY, out=self.out, settings=settings(getter, 1000), max_requests=0
        )
        self.assertEqual(code, 2)
        self.assertLess(len(getter.calls), 24)

    def test_a_fatal_error_stops_the_pull(self) -> None:
        getter = RecordingGetter([FakeResponse(401, text="bad"), *[ok() for _ in range(23)]])
        with self.assertRaises(oap.OddsApiError):
            oap.run_pull(dates=self.DAY, out=self.out, settings=settings(getter), max_requests=0)


class TestMain(unittest.TestCase):
    def test_dry_run_and_missing_key_make_no_odds_request(self) -> None:
        with (
            mock.patch.object(oap, "connect"),
            mock.patch.object(oap, "game_dates", return_value=[dt.date(2024, 1, 15)]),
            mock.patch("requests.get") as get,
            mock.patch.dict("os.environ", {"ODDS_API_KEY": ""}),
            tempfile.TemporaryDirectory() as directory,
        ):
            out = str(Path(directory) / "n.jsonl")
            self.assertEqual(oap.main(["--dry-run", "--out", out]), 0)
            self.assertEqual(oap.main(["--out", out]), 1)
        get.assert_not_called()

    def test_no_games_for_the_seasons_stops(self) -> None:
        with (
            mock.patch.object(oap, "connect"),
            mock.patch.object(oap, "game_dates", return_value=[]),
        ):
            self.assertEqual(oap.main(["--dry-run", "--seasons", "1990"]), 1)


if __name__ == "__main__":
    unittest.main()
