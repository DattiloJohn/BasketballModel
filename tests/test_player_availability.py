"""Tests for src.features.player_availability: pools, rotation, missing players and the leak guards."""

from __future__ import annotations

import unittest

import pandas as pd

from src.features import player_availability as pa
from src.warehouse import warehouse
from tests.test_player_game_features import _add_upcoming, _league, _player, _regulars

A, B = 1610612737, 1610612738
STAR, ROLE, BENCH, ROOKIE = 1, 2, 3, 4


def _cell(table: pd.DataFrame, game_id: str, column: str) -> float:
    """One value of the availability table as a float."""
    return float(table[column].to_dict()[game_id])


class _AvailabilityCase(unittest.TestCase):
    def build(self, players: list[dict[str, object]]) -> pd.DataFrame:
        connection = _league(players)
        spine = warehouse.game_spine_sql().split("UNION ALL")[0]
        frame = connection.execute(pa.team_availability_sql(spine)).df()
        return frame[frame["team_id"] == A].set_index("game_id")


class TestAvailability(_AvailabilityCase):
    def test_season_opener_has_no_rotation(self) -> None:
        table = self.build([row for game in ("001", "003") for row in _regulars(game)])
        self.assertEqual(_cell(table, "001", "rotation_size"), 0)

    def test_rotation_excludes_the_deep_bench(self) -> None:
        table = self.build([row for game in ("001", "003") for row in _regulars(game)])
        self.assertEqual(_cell(table, "003", "rotation_size"), 2)
        self.assertEqual(_cell(table, "003", "missing_players"), 0)

    def test_a_missing_star_is_counted_at_his_expected_minutes(self) -> None:
        players = [*_regulars("001"), *_regulars("003"), *_regulars("005")[1:]]
        table = self.build(players)
        self.assertEqual(_cell(table, "005", "missing_players"), 1)
        self.assertEqual(_cell(table, "005", "missing_minutes"), 36.0)
        self.assertGreater(_cell(table, "005", "missing_strength"), 0)

    def test_a_missing_bench_player_never_counts(self) -> None:
        players = [*_regulars("001"), *_regulars("003"), *_regulars("005")[:2]]
        self.assertEqual(_cell(self.build(players), "005", "missing_players"), 0)

    def test_tonights_minutes_and_box_score_never_enter(self) -> None:
        quiet = [*_regulars("001"), *_regulars("003"), _player("005", STAR, A, 2, 0)]
        loud = [*_regulars("001"), *_regulars("003"), _player("005", STAR, A, 48, 60)]
        columns = ["available_strength", "missing_strength", "missing_minutes"]
        pd.testing.assert_frame_equal(
            self.build(quiet).loc[["005"], columns], self.build(loud).loc[["005"], columns]
        )

    def test_a_player_traded_away_leaves_the_old_pool(self) -> None:
        traded = [*_regulars("001"), _player("003", STAR, B, 36, 30), *_regulars("005")[1:]]
        table = self.build(traded)
        self.assertEqual(_cell(table, "005", "missing_players"), 0)

    def test_a_newcomer_starts_near_replacement(self) -> None:
        players = [*_regulars("001"), _player("001", ROOKIE, A, 30, 40), *_regulars("003")]
        table = self.build(players)
        rookie_only = self.build(
            [_player("001", ROOKIE, A, 30, 40), _player("003", ROOKIE, A, 30, 40)]
        )
        per_minute = _cell(rookie_only, "003", "available_strength") / (30 / 48)
        self.assertLess(per_minute, 10.0)
        self.assertGreater(_cell(table, "003", "available_strength"), 0)


class TestUpcoming(unittest.TestCase):
    def test_upcoming_games_assume_everyone_plays(self) -> None:
        connection = _league([row for game in ("001", "003") for row in _regulars(game)])
        _add_upcoming(connection)
        frame = connection.execute(pa.team_availability_sql(warehouse.game_spine_sql())).df()
        row = frame[(frame["game_id"] == "009") & (frame["team_id"] == A)]
        self.assertEqual(int(row["rotation_size"].iloc[0]), 2)
        self.assertEqual(int(row["missing_players"].iloc[0]), 0)

    def test_a_reported_absence_counts_as_not_appearing(self) -> None:
        connection = _league([row for game in ("001", "003") for row in _regulars(game)])
        _add_upcoming(connection, absent=[STAR])
        sql = pa.team_availability_sql(warehouse.game_spine_sql(), with_injuries=True)
        frame = connection.execute(sql).df()
        row = frame[(frame["game_id"] == "009") & (frame["team_id"] == A)]
        self.assertEqual(int(row["missing_players"].iloc[0]), 1)
        self.assertEqual(float(row["missing_minutes"].iloc[0]), 36.0)
        played = frame[(frame["game_id"] == "003") & (frame["team_id"] == A)]
        self.assertEqual(int(played["missing_players"].iloc[0]), 0)


if __name__ == "__main__":
    unittest.main()
