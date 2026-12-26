"""Tests for the silver builds in src.warehouse.warehouse: the game spine and team-games.

Synthetic bronze team-log rows in an in-memory warehouse: no network, no warehouse file.
"""

from __future__ import annotations

import contextlib
import io
import unittest
from datetime import datetime
from unittest import mock

import duckdb
import pandas as pd

from src.nba import fetch_game_logs as fgl
from src.nba import fetch_schedule
from src.warehouse import warehouse
from src.warehouse.warehouse_meta import DataQualityError, TableFreshness
from tests.support import query_int, query_value

BOS, NYK, LAL = 1610612738, 1610612752, 1610612747
IND = 1610612754
ABBREVIATIONS = {BOS: "BOS", NYK: "NYK", LAL: "LAL", IND: "IND"}


def _row(
    game_id: str,
    team_id: int,
    opponent_id: int,
    separator: str,
    points: int,
    *,
    game_date: str = "2024-11-01",
    minutes: float = 240.0,
) -> dict[str, object]:
    """One bronze team-log row; ``separator`` is ``"vs."`` (home) or ``"@"`` (away)."""
    row: dict[str, object] = {column: 1 for column in fgl.stored_columns("team")}
    team, opponent = ABBREVIATIONS[team_id], ABBREVIATIONS[opponent_id]
    row.update(
        season_id="22024",
        team_id=team_id,
        team_abbreviation=team,
        team_name=f"Team {team}",
        game_id=game_id,
        game_date=game_date,
        matchup=f"{team} {separator} {opponent}",
        min=minutes,
        pts=points,
        fga=80 + team_id % 10,
        season=2024,
        season_type="Regular Season",
    )
    return row


def _game(
    game_id: str,
    home: int,
    away: int,
    home_points: int,
    away_points: int,
    *,
    neutral: bool = False,
    game_date: str = "2024-11-01",
    minutes: float = 240.0,
) -> list[dict[str, object]]:
    home_separator = "@" if neutral else "vs."
    return [
        _row(
            game_id, home, away, home_separator, home_points, game_date=game_date, minutes=minutes
        ),
        _row(game_id, away, home, "@", away_points, game_date=game_date, minutes=minutes),
    ]


class _SilverTestCase(unittest.TestCase):
    def setUp(self) -> None:
        self.connection = duckdb.connect()
        warehouse.bootstrap(self.connection)

    def tearDown(self) -> None:
        self.connection.close()

    def load(self, *games: list[dict[str, object]]) -> None:
        rows = [row for game in games for row in game]
        fgl.load_into(self.connection, "team", pd.DataFrame(rows))

    def build(self) -> None:
        warehouse.build_silver(self.connection, run_id=1)

    def game(self, column: str, game_id: str) -> object:
        return query_value(
            self.connection, f"SELECT {column} FROM silver.games WHERE game_id = '{game_id}'"
        )

    def team_game(self, column: str, game_id: str, team_id: int) -> object:
        return query_value(
            self.connection,
            f"SELECT {column} FROM silver.team_game "
            f"WHERE game_id = '{game_id}' AND team_id = {team_id}",
        )


class TestSilverGames(_SilverTestCase):
    def test_home_side_comes_from_the_matchup(self) -> None:
        self.load(_game("001", home=NYK, away=BOS, home_points=101, away_points=110))
        self.build()
        self.assertEqual(self.game("home_team", "001"), "NYK")
        self.assertEqual(self.game("away_team", "001"), "BOS")
        self.assertEqual(self.game("home_score", "001"), 101)
        self.assertIs(self.game("home_win", "001"), False)
        self.assertIs(self.game("neutral_site", "001"), False)

    def test_overtimes_come_from_team_minutes(self) -> None:
        self.load(
            _game("001", BOS, NYK, 100, 99),
            _game("002", BOS, LAL, 120, 118, game_date="2024-11-03", minutes=290.0),
        )
        self.build()
        self.assertEqual(self.game("overtimes", "001"), 0)
        self.assertEqual(self.game("overtimes", "002"), 2)

    def test_game_without_a_listed_home_team_is_neutral_with_lower_id_filed_home(self) -> None:
        self.load(_game("001", home=NYK, away=BOS, home_points=90, away_points=95, neutral=True))
        self.build()
        self.assertIs(self.game("neutral_site", "001"), True)
        self.assertEqual(self.game("home_team_id", "001"), min(BOS, NYK))

    def test_bubble_games_are_neutral_but_keep_the_designated_home_team(self) -> None:
        self.load(
            _game("001", home=NYK, away=BOS, home_points=90, away_points=95, game_date="2020-08-05")
        )
        self.build()
        self.assertIs(self.game("neutral_site", "001"), True)
        self.assertEqual(self.game("home_team", "001"), "NYK")

    def place(self, game_id: str, home: int, arena_city: str) -> None:
        """A schedule row putting ``game_id`` in ``arena_city`` (designated home ``home``)."""
        self.connection.execute(fetch_schedule.create_table_sql())
        self.connection.execute(
            "INSERT INTO bronze.nba_schedule (game_id, season, home_team_id, arena_city) "
            "VALUES (?, 2024, ?, ?)",
            [game_id, home, arena_city],
        )

    def test_schedule_neutral_city_makes_a_designated_home_game_neutral(self) -> None:
        self.load(_game("001", home=NYK, away=BOS, home_points=90, away_points=95))
        self.place("001", NYK, "Mexico City, Mexico")
        self.build()
        self.assertIs(self.game("neutral_site", "001"), True)
        self.assertEqual(self.game("home_team", "001"), "NYK")

    def test_a_neutral_city_is_a_home_game_for_its_own_team(self) -> None:
        self.load(
            _game("001", home=IND, away=BOS, home_points=90, away_points=95),
            _game("002", home=NYK, away=BOS, home_points=90, away_points=95),
        )
        self.place("001", IND, "Indianapolis")
        self.place("002", NYK, "Indianapolis")
        self.build()
        self.assertIs(self.game("neutral_site", "001"), False)
        self.assertIs(self.game("neutral_site", "002"), True)

    def test_home_city_on_the_schedule_stays_a_home_game(self) -> None:
        self.load(_game("001", home=NYK, away=BOS, home_points=90, away_points=95))
        self.place("001", NYK, "New York")
        self.build()
        self.assertIs(self.game("neutral_site", "001"), False)

    def test_two_home_teams_fail_the_quality_gate(self) -> None:
        game = _game("001", BOS, NYK, 100, 99)
        game[1]["matchup"] = "NYK vs. BOS"
        self.load(game)
        with self.assertRaisesRegex(DataQualityError, "without one home and one away"):
            self.build()

    def test_odd_minutes_fail_the_quality_gate(self) -> None:
        self.load(_game("001", BOS, NYK, 100, 99, minutes=250.0))
        with self.assertRaisesRegex(DataQualityError, "minutes"):
            self.build()

    def schedule_final(self, game_id: str, hours_ago: int) -> None:
        """A schedule row for a regular-season ``game_id`` that is final and tipped off then."""
        self.connection.execute(fetch_schedule.create_table_sql())
        self.connection.execute(
            "INSERT INTO bronze.nba_schedule (game_id, season, game_status, tipoff_utc, "
            "home_team_id, away_team_id) "
            f"VALUES (?, 2024, 3, now() - INTERVAL {hours_ago} HOUR, {BOS}, {NYK})",
            [game_id],
        )

    def test_a_final_game_missing_from_silver_fails_the_quality_gate(self) -> None:
        mid_game = _game("0022400002", BOS, NYK, 49, 49, minutes=120.0)
        for row in mid_game:
            row["wl"] = None
        self.load(_game("0022400001", BOS, NYK, 100, 99), mid_game)
        self.schedule_final("0022400001", hours_ago=30)
        self.schedule_final("0022400002", hours_ago=30)
        with self.assertRaisesRegex(DataQualityError, "1 games final on the schedule"):
            self.build()

    def test_a_game_that_just_ended_may_still_be_missing(self) -> None:
        self.load(_game("0022400001", BOS, NYK, 100, 99))
        self.schedule_final("0022400001", hours_ago=30)
        self.schedule_final("0022400002", hours_ago=warehouse.FINAL_GRACE_HOURS - 3)
        self.build()
        self.assertEqual(query_value(self.connection, "SELECT count(*) FROM silver.games"), 1)

    def test_build_is_recorded_with_its_run(self) -> None:
        self.load(_game("001", BOS, NYK, 100, 99))
        self.build()
        self.assertEqual(
            query_int(
                self.connection, "SELECT count(*) FROM meta.build_state WHERE layer = 'silver'"
            ),
            2,
        )
        self.assertEqual(
            query_int(self.connection, "SELECT count(*) FROM meta.pipeline_run WHERE run_id = 1"), 2
        )
        silver_issues = [
            issue
            for issue in warehouse.validate_warehouse(self.connection)
            if issue.table in ("silver.games", "silver.team_game")
        ]
        self.assertEqual(silver_issues, [])


class TestSilverTeamGame(_SilverTestCase):
    def test_two_rows_per_game_with_opponent_and_result(self) -> None:
        self.load(_game("001", home=NYK, away=BOS, home_points=101, away_points=110))
        self.build()
        self.assertEqual(query_int(self.connection, "SELECT count(*) FROM silver.team_game"), 2)
        self.assertEqual(self.team_game("opponent", "001", BOS), "NYK")
        self.assertEqual(self.team_game("venue", "001", BOS), "away")
        self.assertIs(self.team_game("is_home", "001", NYK), True)
        self.assertIs(self.team_game("won", "001", BOS), True)
        self.assertEqual(self.team_game("points_scored", "001", BOS), 110)
        self.assertEqual(self.team_game("points_allowed", "001", BOS), 101)

    def test_opponent_box_score_mirrors_the_other_row(self) -> None:
        self.load(_game("001", NYK, BOS, 101, 110))
        self.build()
        self.assertEqual(self.team_game("opp_fga", "001", BOS), self.team_game("fga", "001", NYK))
        self.assertNotEqual(self.team_game("fga", "001", BOS), self.team_game("fga", "001", NYK))

    def test_neutral_site_has_no_home_team(self) -> None:
        self.load(_game("001", NYK, BOS, 90, 95, neutral=True))
        self.build()
        self.assertEqual(
            query_int(self.connection, "SELECT count(*) FROM silver.team_game WHERE is_home"), 0
        )
        self.assertEqual(self.team_game("venue", "001", BOS), "neutral")


class TestOwnedLayersToRebuild(unittest.TestCase):
    @staticmethod
    def _verdict(table: str, layer: str, builder: str) -> TableFreshness:
        return TableFreshness(
            table=table,
            layer=layer,
            status="stale",
            reason="",
            built_at=datetime(2026, 1, 1),
            builder=builder,
        )

    def test_only_layers_this_module_builds(self) -> None:
        report = [
            self._verdict(
                "silver.games", "silver", "python -m src.warehouse.warehouse --layers silver"
            ),
            self._verdict(
                "bronze.nba_team_game_log", "bronze", "python -m src.nba.fetch_game_logs"
            ),
        ]
        self.assertEqual(warehouse.owned_layers_to_rebuild(report), ["silver"])

    def test_auto_names_a_stale_table_of_another_builder_in_a_rebuilt_layer(self) -> None:
        games = self._verdict(
            "silver.games", "silver", "python -m src.warehouse.warehouse --layers silver"
        )
        stints = self._verdict("silver.stints", "silver", "python -m src.nba.load_game_detail")
        # rebuilt from a gold table that is itself stale, so still stale after the rebuild
        features = self._verdict(
            "platinum.game_features", "platinum",
            "python -m src.warehouse.warehouse --layers platinum",
        )  # fmt: skip
        reports = [[games, stints, features], [stints, features]]
        with (
            mock.patch.object(warehouse, "connect"),
            mock.patch.object(warehouse, "freshness_report", side_effect=reports),
            mock.patch.object(warehouse, "build_layers") as build,
            contextlib.redirect_stdout(io.StringIO()) as printed,
        ):
            self.assertEqual(warehouse.run_auto_rebuild(), 0)
        build.assert_called_once_with(["silver", "platinum"])
        self.assertIn("still stale: silver.stints", printed.getvalue())
        self.assertIn("still stale: platinum.game_features", printed.getvalue())
        self.assertNotIn("silver.games", printed.getvalue())


if __name__ == "__main__":
    unittest.main()
