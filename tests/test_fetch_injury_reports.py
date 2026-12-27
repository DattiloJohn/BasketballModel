"""Tests for src.nba.fetch_injury_reports: a fake archive, no network."""

from __future__ import annotations

import tempfile
import unittest
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import requests

from src.nba import fetch_injury_reports as fi


@dataclass(frozen=True)
class _Response:
    status_code: int
    content: bytes = b""


class _Archive:
    """Serves the named files; anything else is a 403. Counts requests."""

    def __init__(self, names: set[str], broken: bool = False) -> None:
        self.names, self.broken, self.calls = names, broken, 0

    def __call__(self, url: str) -> fi.Response:
        self.calls += 1
        if self.broken:
            raise requests.ConnectionError("down")
        name = url.rsplit("/", 1)[-1]
        return (
            _Response(206, b"%PDF-1.7 " + name.encode()) if name in self.names else _Response(403)
        )


def _puller(root: Path, archive: _Archive) -> fi.Puller:
    return fi.Puller(root, get=archive, sleep=lambda _s: None)


class TestNames(unittest.TestCase):
    def test_file_names_and_days(self) -> None:
        self.assertEqual(fi.file_names(date(2025, 1, 15), 17),
                         ("Injury-Report_2025-01-15_05PM.pdf", "Injury-Report_2025-01-15_05_00PM.pdf"))  # fmt: skip
        self.assertEqual(
            fi.file_names(date(2025, 1, 15), 10)[0], "Injury-Report_2025-01-15_10AM.pdf"
        )
        self.assertEqual(
            fi.file_names(date(2025, 1, 15), 12)[0], "Injury-Report_2025-01-15_12PM.pdf"
        )
        self.assertEqual(fi.file_names(date(2025, 12, 22), 19, 15)[1],
                         "Injury-Report_2025-12-22_07_15PM.pdf")  # fmt: skip
        root = Path("r")
        self.assertEqual(
            fi.local_path(root, 2025, date(2025, 12, 22), 19).name, "2025-12-22_19.pdf"
        )
        self.assertEqual(fi.local_path(root, 2025, date(2025, 12, 22), 23, 45).name,
                         "2025-12-22_23_45.pdf")  # fmt: skip
        days = list(fi.season_days(2024, date(2024, 10, 3)))
        self.assertEqual(days, [date(2024, 10, 1), date(2024, 10, 2), date(2024, 10, 3)])
        self.assertEqual(next(fi.season_days(2020, date(2030, 1, 1))), date(2020, 12, 15))

    def test_fetch_pdf(self) -> None:
        self.assertIsNone(fi.fetch_pdf(lambda _u: _Response(403), "x"))
        with self.assertRaises(fi.ServerError):
            fi.fetch_pdf(lambda _u: _Response(503), "x")
        with self.assertRaises(fi.ServerError):
            fi.fetch_pdf(lambda _u: _Response(200, b"<html>"), "x")


class TestPull(unittest.TestCase):
    def test_a_day_in_each_form_and_an_off_day(self) -> None:
        old = {fi.file_names(date(2024, 10, 1), h)[0] for h in (13, 17, 19)}
        new = {fi.file_names(date(2024, 10, 2), h)[1] for h in (17, 20)}
        archive = _Archive(old | new)
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            tally = fi.fetch_seasons(_puller(root, archive), [2024], date(2024, 10, 3))
            self.assertEqual((tally.saved, tally.failed, tally.stopped), (5, 0, False))
            saved = sorted(p.name for p in (root / "2024").glob("*.pdf"))
            self.assertEqual(saved, ["2024-10-01_13.pdf", "2024-10-01_17.pdf", "2024-10-01_19.pdf",
                                     "2024-10-02_17.pdf", "2024-10-02_20.pdf"])  # fmt: skip
            self.assertTrue((root / "2024" / "2024-10-03.noreport").exists())
            self.assertTrue((root / "2024" / "2024-10-02.new").exists())
            calls = archive.calls
            again = fi.fetch_seasons(_puller(root, archive), [2024], date(2024, 10, 3))
            self.assertEqual((again.saved, again.missing, archive.calls), (0, 0, calls))

    def test_a_new_form_day_gets_every_quarter_hour_and_resumes_on_the_archive(self) -> None:
        day = date(2025, 12, 22)
        slots = [(17, 0), (19, 0), (19, 15), (22, 30), (23, 45)]
        archive = _Archive({fi.file_names(day, h, m)[1] for h, m in slots})
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            folder_2025 = root / "2025"
            folder_2025.mkdir()
            (folder_2025 / "2025-12-22_17.pdf").write_bytes(b"%PDF saved by the hourly pull")
            (folder_2025 / "2025-12-22.new").touch()
            puller = fi.Puller(root, get=archive, sleep=lambda _s: None, today=date(2025, 12, 23))
            tally = fi.Tally()
            puller.day(2025, day, tally)
            saved = sorted(p.name for p in folder_2025.glob("*.pdf"))
            self.assertEqual(saved, ["2025-12-22_17.pdf", "2025-12-22_19.pdf",
                                     "2025-12-22_19_15.pdf", "2025-12-22_22_30.pdf",
                                     "2025-12-22_23_45.pdf"])  # fmt: skip
            # the probe found the saved 5 PM file; every other quarter-hour was asked once
            self.assertEqual(archive.calls, len(fi.QUARTER_SLOTS) - 1)
            self.assertEqual((tally.saved, tally.missing), (4, len(fi.QUARTER_SLOTS) - 5))
            puller.day(2025, day, fi.Tally())
            self.assertEqual(archive.calls, len(fi.QUARTER_SLOTS) - 1)  # markers: nothing asked

    def test_misses_never_stop_but_errors_do(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            quiet = fi.fetch_seasons(_puller(root, _Archive(set())), [2024], date(2024, 11, 30))
            self.assertFalse(quiet.stopped)
            self.assertEqual(quiet.failed, 0)
            broken = fi.fetch_seasons(
                _puller(root / "b", _Archive(set(), broken=True)), [2024], date(2024, 11, 30)
            )
            self.assertTrue(broken.stopped)
            self.assertEqual(broken.failed, fi.MAX_CONSECUTIVE_FAILURES)

    def test_todays_later_reports_are_not_asked_for_and_the_time_limit_stops(self) -> None:
        day = date(2026, 12, 26)
        names = {fi.file_names(day, hour, minute)[1] for hour, minute in fi.QUARTER_SLOTS}
        early = [s for s in fi.QUARTER_SLOTS if s <= (14, 30)]
        published = {fi.file_names(day, *slot)[1] for slot in early}
        with tempfile.TemporaryDirectory() as folder:
            archive = _Archive(published)
            tally = fi.Tally()
            fi.Puller(Path(folder), get=archive, sleep=lambda _s: None, today=day,
                      latest_slot=(14, 30)).day(2026, day, tally)  # fmt: skip
            self.assertEqual(tally.saved, len(early))
            self.assertEqual(archive.calls, len(early) + 3)  # 5 PM twice, 1 PM in the old form
        with tempfile.TemporaryDirectory() as folder:
            ticks = iter(range(100))
            tally = fi.Tally()
            fi.Puller(Path(folder), get=_Archive(names), sleep=lambda _s: None, deadline=4.0,
                      today=date(2026, 12, 27), clock=lambda: float(next(ticks)),
                      ).day(2026, day, tally)  # fmt: skip
            self.assertTrue(tally.stopped)
            self.assertLess(tally.saved, 6)

    def test_a_day_the_time_limit_cut_short_is_asked_for_again(self) -> None:
        day = date(2026, 12, 20)
        published = {fi.file_names(day, hour)[1] for hour in (13, 14)}  # nothing at 5 PM
        with tempfile.TemporaryDirectory() as folder:
            archive = _Archive(published)
            for deadline, saved in ((2.0, 0), (float("inf"), 2)):
                tally = fi.Tally()
                fi.Puller(
                    Path(folder), get=archive, sleep=lambda _s: None, today=date(2026, 12, 22),
                    deadline=deadline, clock=lambda: float(archive.calls),
                ).day(2026, day, tally)  # fmt: skip
                self.assertEqual(tally.saved, saved)

    def test_today_gets_no_markers(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            puller = fi.Puller(
                root, get=_Archive(set()), sleep=lambda _s: None, today=date(2024, 10, 2)
            )
            fi.fetch_seasons(puller, [2024], date(2024, 10, 2))
            self.assertTrue((root / "2024" / "2024-10-01.noreport").exists())
            self.assertEqual(list((root / "2024").glob("2024-10-02*")), [])


if __name__ == "__main__":
    unittest.main()
