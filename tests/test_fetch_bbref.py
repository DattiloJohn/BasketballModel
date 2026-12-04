"""Tests for src.bbref.fetch_bbref: a fake site, no network."""

from __future__ import annotations

import gzip
import tempfile
import unittest
from dataclasses import dataclass
from datetime import date
from pathlib import Path

from src.bbref import fetch_bbref as fb


@dataclass(frozen=True)
class _Response:
    status_code: int
    text: str = ""


class TestFetch(unittest.TestCase):
    def test_pages(self) -> None:
        pages = fb.pages_for(2014)
        self.assertEqual(len(pages), 32)
        self.assertIn("/teams/CHO/2015.html", [p.path for p in pages])
        self.assertIn("/leagues/NBA_2015_transactions.html", [p.path for p in pages])

    def test_saves_marks_and_stops_at_429(self) -> None:
        statuses = iter([200, 404, 429, 200])
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            pages = fb.pages_for(2014)[:4]
            tally = fb.fetch_pages(pages, root, lambda _u: _Response(next(statuses), "<html>é"),
                                   sleep=lambda _s: None)  # fmt: skip
            self.assertEqual((tally.saved, tally.missing), (1, 1))
            self.assertIn("429", tally.stopped)
            self.assertEqual(fb.read_page(fb.saved_path(root, pages[0])), "<html>é")
            again = fb.fetch_pages(pages, root, lambda _u: _Response(500), sleep=lambda _s: None)
            self.assertEqual((again.failed, again.stopped[:5]), (2, ""))

    def test_the_current_season_is_never_marked_and_can_be_refreshed(self) -> None:
        self.assertEqual(fb.current_season(date(2026, 12, 2)), 2026)
        self.assertEqual(fb.current_season(date(2027, 3, 1)), 2026)
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            pages = fb.pages_for(2026)[:2]  # transactions, then next June's draft
            out = fb.fetch_pages(pages, root, lambda u: _Response(404 if "draft" in u else 200, "a"),
                                 sleep=lambda _s: None, current=2026)  # fmt: skip
            self.assertEqual((out.saved, out.missing), (1, 1))
            self.assertFalse(fb.saved_path(root, pages[1]).with_suffix(".missing").exists())
            again = fb.fetch_pages(pages, root, lambda _u: _Response(200, "b"), sleep=lambda _s: None,
                                   current=2026, refresh=True)  # fmt: skip
            self.assertEqual(again.saved, 2)
            self.assertEqual(fb.read_page(fb.saved_path(root, pages[0])), "b")


class TestReadPage(unittest.TestCase):
    def test_a_page_saved_with_the_wrong_charset_is_repaired_and_a_good_one_kept(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "page.html.gz"
            spoiled = "Ginóbili".encode().decode("latin-1")  # what requests produced
            path.write_bytes(gzip.compress(spoiled.encode("utf-8")))
            self.assertEqual(fb.read_page(path), "Ginóbili")
            path.write_bytes(gzip.compress("Ginóbili, Dončić".encode()))
            self.assertEqual(fb.read_page(path), "Ginóbili, Dončić")


if __name__ == "__main__":
    unittest.main()
