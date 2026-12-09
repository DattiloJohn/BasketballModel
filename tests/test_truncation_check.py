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
        from src.features import pbp_strength, team_rapm, team_rapm_variants

        columns = {
            "gold.team_rapm": team_rapm.COLUMNS,
            "gold.team_rapm_variants": team_rapm_variants.COLUMNS,
            "gold.team_pbp_strength": pbp_strength.COLUMNS,
        }
        self.assertEqual(set(tc.NEXT_DAY_TOTALS), set(columns))
        for table, totals in tc.NEXT_DAY_TOTALS.items():
            for parts in totals.values():
                self.assertTrue(set(parts) <= set(columns[table]), table)

    def test_every_feature_table_has_a_truncation_builder(self) -> None:
        from src.warehouse import warehouse

        feature_tables = {*warehouse.TEAM_FEATURE_TABLES, *warehouse.GAME_FEATURE_TABLES}
        self.assertEqual(feature_tables - set(tc.BUILDERS), set())


class TestVerdict(unittest.TestCase):
    CLEAN = (tc.TruncationResult(CUTOFF, "gold.team_form", 1, 0),)
    TABLES = ("gold.team_form", "gold.team_availability_variants")

    def test_a_skipped_table_fails_only_when_it_was_named(self) -> None:
        self.assertEqual(tc.verdict(self.CLEAN, self.TABLES, named=True)[1], 1)
        line, code = tc.verdict(self.CLEAN, self.TABLES, named=False)
        self.assertEqual(code, 0)
        self.assertIn("gold.team_availability_variants", line)


class TestBuildPlan(unittest.TestCase):
    def test_upstream_tables_are_built_but_not_compared(self) -> None:
        depends_on = {
            "gold.league_trends": ("gold.game_context", "silver.games"),
            "gold.game_context": ("gold.team_form",),
        }
        compare, build = tc.build_plan(["gold.league_trends"], {"gold.league_trends"}, depends_on)
        self.assertEqual(compare, ["gold.league_trends"])
        self.assertEqual(build, ["gold.team_form", "gold.game_context", "gold.league_trends"])

    def test_a_table_the_warehouse_lacks_is_skipped(self) -> None:
        tables = ["gold.team_form", "gold.team_availability_variants"]
        compare, build = tc.build_plan(tables, {"gold.team_form"}, {})
        self.assertEqual((compare, build), (["gold.team_form"], ["gold.team_form"]))

    def test_nothing_to_compare_is_an_error_not_a_pass(self) -> None:
        with self.assertRaises(ValueError):
            tc.build_plan(["gold.team_form"], set(), {})


if __name__ == "__main__":
    unittest.main()
