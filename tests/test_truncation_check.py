"""Tests for src.analysis.truncation_check's next-day totals comparison. Synthetic frames only."""

from __future__ import annotations

import unittest
from datetime import date

import pandas as pd

from src.analysis import truncation_check as tc

TOTALS: dict[str, tuple[str, ...]] = {"total": ("available", "missing")}
CUTOFF = date(2021, 1, 5)
NEXT = date(2021, 1, 7)  # no game on the 6th


def _frame(available: list[float], missing: list[float]) -> pd.DataFrame:
    return pd.DataFrame(
        {"game_id": ["g1", "g2"], "team_id": [1, 1],
         "game_date": pd.to_datetime([CUTOFF, NEXT]),
         "available": available, "missing": missing}
    )  # fmt: skip


class TestNextDayTotals(unittest.TestCase):
    def setUp(self) -> None:
        self.saved = dict(tc._GAME_DATES)
        tc._GAME_DATES.clear()
        tc._GAME_DATES.update({"g1": CUTOFF, "g2": NEXT})

    def tearDown(self) -> None:
        tc._GAME_DATES.clear()
        tc._GAME_DATES.update(self.saved)

    def test_the_next_game_day_skips_days_without_games(self) -> None:
        self.assertEqual(tc.next_game_day(CUTOFF), NEXT)
        self.assertEqual(tc.next_game_day(NEXT), NEXT)  # nothing later: the day itself

    def test_a_total_is_the_sum_of_its_parts_and_empty_if_a_part_is(self) -> None:
        totals = tc.with_totals(_frame([1.0, 2.0], [0.5, float("nan")]), TOTALS)
        self.assertEqual(list(totals.columns), ["game_id", "team_id", "game_date", "total"])
        self.assertEqual(float(totals["total"].iloc[0]), 1.5)
        self.assertTrue(pd.isna(totals["total"].iloc[1]))

    def test_a_new_split_with_the_same_total_passes(self) -> None:
        live = tc.with_totals(_frame([1.0, 2.0], [0.5, 1.0]), TOTALS)
        upcoming = tc.with_totals(_frame([1.0, 3.0], [0.5, 0.0]), TOTALS)  # who appears unknown
        self.assertEqual(tc.differing_cells(live, upcoming, tc.next_game_day(CUTOFF)), 0)

    def test_a_moved_total_the_next_game_day_is_a_leak(self) -> None:
        live = tc.with_totals(_frame([1.0, 2.0], [0.5, 1.0]), TOTALS)
        leaked = tc.with_totals(_frame([1.0, 2.5], [0.5, 1.0]), TOTALS)
        self.assertEqual(tc.differing_cells(live, leaked, CUTOFF), 0)  # unseen through the cutoff
        self.assertEqual(tc.differing_cells(live, leaked, tc.next_game_day(CUTOFF)), 1)

    def test_every_next_day_part_is_a_column_of_its_table(self) -> None:
        from src.features import team_rapm

        for parts in tc.NEXT_DAY_TOTALS["gold.team_rapm"].values():
            self.assertTrue(set(parts) <= set(team_rapm.COLUMNS))


if __name__ == "__main__":
    unittest.main()
