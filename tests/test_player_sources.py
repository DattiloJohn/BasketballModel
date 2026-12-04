"""Tests for src/features/player_sources.py: which minutes count, and the cleaned bio."""

from __future__ import annotations

import unittest

import duckdb

from src.features.player_sources import (
    MIN_DRAFT_AGE,
    MINUTES_DISAGREEMENT,
    played_minutes_sql,
    player_bio_sql,
)


class TestPlayedMinutes(unittest.TestCase):
    def minutes(self, advanced: float | None, box: float) -> float:
        connection = duckdb.connect()
        value = connection.execute(
            f"SELECT {played_minutes_sql()} FROM (SELECT ? AS min) AS a, (SELECT ? AS min) AS p",
            [advanced, box],
        ).fetchone()
        assert value is not None
        return float(value[0])

    def test_the_advanced_log_gives_fractional_minutes(self) -> None:
        self.assertEqual(self.minutes(32.6, 33.0), 32.6)

    def test_a_missing_advanced_row_falls_back_to_the_box_score(self) -> None:
        self.assertEqual(self.minutes(None, 33.0), 33.0)

    def test_a_disagreeing_advanced_row_loses_to_the_box_score(self) -> None:
        self.assertEqual(self.minutes(0.0, 34.0), 34.0)
        self.assertEqual(self.minutes(34.0 + MINUTES_DISAGREEMENT + 1, 34.0), 34.0)


class TestPlayerBio(unittest.TestCase):
    def setUp(self) -> None:
        self.connection = duckdb.connect()
        self.connection.execute("CREATE SCHEMA bronze")
        self.connection.execute(
            "CREATE TABLE bronze.nba_player_bio (season INTEGER, player_id BIGINT, "
            "player_name VARCHAR, team_id BIGINT, age DOUBLE, height_inches DOUBLE, "
            "weight_lbs DOUBLE, draft_year INTEGER, draft_number INTEGER)"
        )
        self.connection.execute(
            "INSERT INTO bronze.nba_player_bio VALUES "
            "(2011, 1, 'Walker Russell', 10, 29, 72, 170, 1982, 78), "
            "(2017, 2, 'Undrafted', 10, 28, 77, 230, 2012, 0), "
            "(2024, 3, 'Rookie', 10, 19, 80, 220, 2024, 3), "
            "(2024, 4, 'No age', 10, NULL, 80, 220, 1990, 5)"
        )

    def bio(self) -> list[tuple[object, ...]]:
        return self.connection.execute(
            f"SELECT player_id, draft_year, draft_number FROM ({player_bio_sql()}) ORDER BY 1"
        ).fetchall()

    def test_a_draft_year_before_the_minimum_draft_age_is_cleared(self) -> None:
        self.assertEqual(self.bio()[0], (1, None, 78))

    def test_draft_number_zero_means_undrafted(self) -> None:
        self.assertEqual(self.bio()[1], (2, 2012, None))

    def test_ordinary_and_unknown_age_rows_are_kept(self) -> None:
        self.assertEqual(self.bio()[2:], [(3, 2024, 3), (4, 1990, 5)])

    def test_the_youngest_possible_draftee_is_kept(self) -> None:
        self.connection.execute(
            "INSERT INTO bronze.nba_player_bio VALUES "
            f"(2024, 5, 'Young', 10, 20, 80, 220, {2024 - 20 + MIN_DRAFT_AGE}, 1)"
        )
        self.assertEqual(self.bio()[-1], (5, 2024 - 20 + MIN_DRAFT_AGE, 1))


if __name__ == "__main__":
    unittest.main()
