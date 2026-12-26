"""Tests for the research-report feature families.

Arenas, schedule, strength variants, standings, game context, team style, roster detail, the
advanced-log loader and the family experiments.
"""

from __future__ import annotations

import unittest
from datetime import date
from typing import Any, cast

import duckdb
import numpy as np
import pandas as pd

from src.core import arenas
from src.core.frames import records
from src.features import (
    feature_sets,
    game_context,
    roster_detail,
    schedule_context,
    standings,
    strength_variants,
    team_form,
    team_strength,
    team_style,
)
from src.features.feature_sets import FeatureLeakageError, UnknownFeatureSetError
from src.modeling import model_experiments, win_model
from src.nba import fetch_advanced_logs as fal
from tests.support import game_rows, load_league

ATL, BOS, LAL, DEN = 1610612737, 1610612738, 1610612747, 1610612743


class TestArenas(unittest.TestCase):
    def test_moves_are_dated(self) -> None:
        self.assertEqual(arenas.home_arena(1610612744, 2018).name, "Oracle Arena")
        self.assertEqual(arenas.home_arena(1610612744, 2019).name, "Chase Center")
        self.assertEqual(arenas.home_arena(1610612746, 2024).name, "Intuit Dome")
        raptors = [arenas.home_arena(1610612761, season).name for season in (2019, 2020, 2021)]
        self.assertEqual(raptors, ["Scotiabank Arena", "Amalie Arena", "Scotiabank Arena"])

    def test_distances(self) -> None:
        boston, lakers = arenas.home_arena(BOS, 2024), arenas.home_arena(LAL, 2024)
        self.assertAlmostEqual(arenas.miles_between(boston, lakers), 2600, delta=60)
        self.assertEqual(arenas.miles_between(boston, boston), 0.0)

    def test_every_team_has_a_conference_and_an_arena(self) -> None:
        self.assertEqual(len(arenas.TEAM_GROUPS), 30)
        conferences = [group.conference for group in arenas.TEAM_GROUPS.values()]
        self.assertEqual(conferences.count("East"), 15)
        for team in arenas.TEAM_GROUPS:
            arenas.home_arena(team, 2015)
        with self.assertRaises(arenas.UnknownArenaError):
            arenas.home_arena(1, 2015)


def _spine(*games: tuple[str, str, int, int, int | None, int | None]) -> pd.DataFrame:
    """Rows of (game_id, date, home, away, home score, away score); no score = upcoming."""
    frame = pd.DataFrame(
        games,
        columns=[
            "game_id",
            "game_date",
            "home_team_id",
            "away_team_id",
            "home_score",
            "away_score",
        ],
    )
    frame["season"] = 2024
    frame["season_type"] = "Regular Season"
    frame["neutral_site"] = False
    frame["played"] = frame["home_score"].notna()
    frame["overtimes"] = 0
    frame["tipoff_utc"] = pd.NaT
    frame["arena_city"] = None
    frame["game_date"] = pd.to_datetime(frame["game_date"])
    return frame


class TestSchedule(unittest.TestCase):
    def setUp(self) -> None:
        games = _spine(
            ("001", "2024-11-01", BOS, ATL, 110, 100),
            ("002", "2024-11-02", LAL, BOS, 100, 90),
            ("003", "2024-11-03", DEN, BOS, 100, 95),
            ("004", "2024-11-10", BOS, LAL, None, None),
        )
        frame = schedule_context.team_schedule_frame(games)
        self.boston: dict[str, dict[str, Any]] = cast(
            dict[str, dict[str, Any]],
            frame[frame["team_id"] == BOS].set_index("game_id").to_dict("index"),
        )

    def test_road_trip_and_travel(self) -> None:
        self.assertEqual(self.boston["001"]["road_trip_game"], 0)
        self.assertEqual(self.boston["003"]["road_trip_game"], 2)
        self.assertEqual(self.boston["001"]["travel_miles"], 0)
        self.assertGreater(self.boston["002"]["travel_miles"], 2000)
        self.assertEqual(self.boston["002"]["tz_shift"], -3)
        self.assertEqual(self.boston["003"]["venue_altitude_ft"], 5280)

    def test_fatigue_flags(self) -> None:
        self.assertEqual(self.boston["003"]["three_in_four"], 1)
        self.assertEqual(self.boston["002"]["b2b_with_travel"], 1)
        self.assertEqual(self.boston["004"]["after_long_break"], 1)
        self.assertEqual(self.boston["004"]["home_after_long_trip"], 0)
        self.assertEqual(self.boston["004"]["team_home_edge"], 0)


class TestStandingsAndContext(unittest.TestCase):
    def test_home_advantage_points(self) -> None:
        self.assertAlmostEqual(game_context.home_advantage_points(0.5), 0.0)
        self.assertGreater(game_context.home_advantage_points(0.6), 60)

    def test_series_state_counts_earlier_playoff_games_only(self) -> None:
        meetings = game_context._meetings(
            _spine(
                ("p1", "2025-04-20", BOS, ATL, 100, 90), ("p2", "2025-04-22", BOS, ATL, 90, 100)
            ).assign(season_type="Playoffs")
        )
        game = {"game_id": "p3", "game_date": pd.Timestamp("2025-04-25"), "home_team_id": ATL,
                "away_team_id": BOS, "season": 2024, "season_type": "Playoffs"}  # fmt: skip
        state = game_context.series_state(game, meetings)
        self.assertEqual(state, {"series_game": 3.0, "series_lead": 0.0, "elimination_game": 0.0})

    def test_head_to_head_is_shrunk_and_signed_for_the_home_team(self) -> None:
        meetings = game_context._meetings(_spine(("a", "2024-11-01", BOS, ATL, 110, 100)))
        game = {
            "home_team_id": ATL,
            "away_team_id": BOS,
            "season": 2024,
            "game_date": pd.Timestamp("2024-12-01"),
        }
        h2h = game_context.head_to_head(game, meetings)
        self.assertAlmostEqual(h2h["h2h_margin_season"], -10 / 3)
        self.assertEqual(h2h["revenge_home"], 1.0)

    def test_standings_use_earlier_days_only(self) -> None:
        spine = _spine(
            ("001", "2024-11-01", BOS, ATL, 110, 100),
            ("002", "2024-11-02", BOS, ATL, 90, 100),
        )
        frame = standings.standings_frame(spine)
        first = frame[(frame["game_id"] == "001") & (frame["team_id"] == BOS)].iloc[0]
        second = frame[(frame["game_id"] == "002") & (frame["team_id"] == BOS)].iloc[0]
        self.assertEqual(first["games_remaining"], 82)
        self.assertEqual(second["games_remaining"], 81)
        self.assertEqual(second["conference_rank"], 1)

    def test_tank_mode_only_from_february(self) -> None:
        boston = standings.TEAM_INDEX[BOS]
        wins, games = np.zeros(len(standings.TEAM_IDS)), np.zeros(len(standings.TEAM_IDS))
        games[boston] = 1  # one loss
        table = standings.table_from_counts(wins, games, 2024)
        for day, expected in ((date(2024, 12, 1), 0.0), (date(2025, 2, 2), 1.0)):
            values = standings.table_values(table, boston, 2024, day)
            self.assertEqual(values["tank_mode"], expected)


def _league() -> duckdb.DuckDBPyConnection:
    connection = duckdb.connect()
    games = [
        game_rows(
            f"{day:03d}",
            BOS if day % 2 else ATL,
            ATL if day % 2 else BOS,
            100 + day,
            95,
            game_date=f"2024-11-{day:02d}",
        )
        for day in range(1, 15)
    ]
    load_league(connection, games)
    team_strength.build_team_strength(connection)
    team_form.build_team_form(connection)
    for measure in fal.MEASURES:
        connection.execute(fal.create_sql(measure))
    for table, columns in (
        ("bronze.nba_team_advanced", "pie"),
        ("bronze.nba_team_misc", "pts_paint, opp_pts_paint, pts_fb, opp_pts_fb"),
        ("bronze.nba_team_scoring", "pct_uast_fgm"),
    ):
        values = ", ".join("0.4" for _ in columns.split(","))
        connection.execute(
            f"INSERT INTO {table} (game_id, team_id, game_date, {columns}) "
            f"SELECT game_id, team_id, game_date, {values} FROM silver.team_game"
        )
    return connection


class TestStrengthVariants(unittest.TestCase):
    def test_variants_on_a_small_league(self) -> None:
        connection = _league()
        strength_variants.build_strength_variants(connection)
        frame = connection.execute(
            "SELECT * FROM gold.team_strength_variants ORDER BY game_date"
        ).df()
        boston = records(frame[frame["team_id"] == BOS])
        self.assertTrue(np.isnan(boston[0]["srs"]))
        self.assertEqual(boston[1]["last_margin"], 6.0)
        self.assertEqual(boston[2]["streak"], -1.0)  # won the first game, lost the second
        self.assertTrue(frame["marcel_net_rating"].notna().all())


class TestTeamStyle(unittest.TestCase):
    def test_style_is_lagged(self) -> None:
        connection = _league()
        team_style.build_team_style(connection)
        boston = records(
            connection.execute(
                "SELECT * FROM gold.team_style WHERE team_id = 1610612738 ORDER BY game_date"
            ).df()
        )
        self.assertTrue(np.isnan(boston[0]["ts_pct"]))
        self.assertGreater(boston[1]["ts_pct"], 0)


class TestRosterDetail(unittest.TestCase):
    def test_roll_up_of_one_team_game(self) -> None:
        group = pd.DataFrame(
            {
                "game_date": [date(2024, 11, 5)] * 3, "season": [2024] * 3,
                "exp_min": [36.0, 30.0, 20.0], "rating": [20.0, 12.0, 9.0],
                "value": [9.0, 2.5, 0.4], "available": [False, True, True],
                "onoff": [5.0, 1.0, -1.0], "ortg": [120.0, 110.0, 100.0], "usg": [0.3, 0.2, 0.15],
                "team_apps": [50, 10, 30], "first_team_date": [date(2023, 1, 1), date(2024, 10, 20), date(2023, 1, 1)],
                "prev_minutes": [40.0, 32.0, 0.0], "prev_date": [date(2024, 11, 4)] * 3,
                "prev_overtimes": [1, 1, 1], "minutes_3d": [40.0, 32.0, 20.0], "missed_team_games": [0, 0, 4],
                "age": [28.0, 22.0, 30.0], "height": [80.0, 77.0, 75.0], "draft_year": [2015, 2024, np.nan],
                "first_season": [2015, 2024, 2013], "player_id": [1, 2, 3],
            }
        )  # fmt: skip
        values = roster_detail.rotation_values(roster_detail.rotation_arrays(group))
        self.assertEqual(values["star_missing"], 1.0)
        self.assertEqual(values["top2_missing_strength"], 9.0)
        self.assertEqual(values["star_rating"], 12.0)
        self.assertAlmostEqual(values["new_player_minutes"], 30 / 50)
        self.assertAlmostEqual(values["rookie_minutes"], 30 / 50)
        self.assertEqual(values["returning_strength"], 0.4)
        self.assertEqual(values["heavy_minute_players"], 1.0)
        self.assertEqual(values["star_b2b_minutes"], 32.0)
        self.assertEqual(values["rotation_ot_minutes"], 10.0)

    def test_ties_split_the_same_way_whatever_the_row_order(self) -> None:
        group = pd.DataFrame(
            {"game_date": [date(2024, 11, 5)] * 7, "season": [2024] * 7, "exp_min": [30.0] * 7,
             "rating": [10.0] * 7, "value": [1.0, 2, 3, 4, 5, 6, 7], "available": [True] * 7,
             "onoff": [0.0] * 7, "ortg": [100.0] * 7, "usg": [0.2] * 7, "team_apps": [30] * 7,
             "first_team_date": [date(2023, 1, 1)] * 7, "prev_minutes": [30.0, 0, 0, 0, 0, 0, 10],
             "prev_date": [date(2024, 11, 3)] * 7, "prev_overtimes": [0] * 7, "minutes_3d": [0.0] * 7,
             "missed_team_games": [0] * 7, "age": [25.0] * 7, "height": [78.0] * 7,
             "draft_year": [2018.0] * 7, "first_season": [2018] * 7, "player_id": list(range(7))}
        )  # fmt: skip
        forward = roster_detail.rotation_values(roster_detail.rotation_arrays(group))
        backward = roster_detail.rotation_values(roster_detail.rotation_arrays(group.iloc[::-1]))
        self.assertEqual(forward, backward)
        self.assertEqual(forward["starters_strength"], 25.0)


class TestAdvancedLogs(unittest.TestCase):
    def _result(self, headers: list[str], rows: list[list[object]]) -> fal.ResultSet:
        return fal.ResultSet.model_validate(
            {"name": "TeamGameLogs", "headers": headers, "rowSet": rows}
        )

    def test_a_game_being_played_is_left_out_until_it_is_final(self) -> None:
        chosen = fal.measure("team_misc")
        headers = ["GAME_ID", "TEAM_ID", "GAME_DATE", "WL", *chosen.columns]
        request = fal.LogRequest(measure="team_misc", season=2024, season_type="Regular Season")

        def frame(second_result: str | None, value: int) -> pd.DataFrame:
            rows: list[list[object]] = [
                [game_id, BOS, "2024-11-01T00:00:00", result, *[points] * len(chosen.columns)]
                for game_id, result, points in (
                    ("0022400001", "W", 40),
                    ("0022400002", second_result, value),
                )
            ]
            return fal.log_frame(request, self._result(headers, rows))

        connection = duckdb.connect()
        self.assertEqual(fal.load_into(connection, chosen, frame(None, 5)), 1)
        self.assertEqual(fal.load_into(connection, chosen, frame("L", 50)), 1)
        stored = connection.execute(
            f"SELECT pts_paint FROM {chosen.table} ORDER BY game_id"
        ).fetchall()
        self.assertEqual(stored, [(40.0,), (50.0,)])

    def test_frame_and_idempotent_load(self) -> None:
        chosen = fal.measure("team_misc")
        headers = ["GAME_ID", "TEAM_ID", "GAME_DATE", "WL", *chosen.columns, "EXTRA"]
        row: list[object] = [
            "0022400001",
            BOS,
            "2024-11-01T00:00:00",
            "W",
            *range(len(chosen.columns)),
            9,
        ]
        request = fal.LogRequest(measure="team_misc", season=2024, season_type="Regular Season")
        frame = fal.log_frame(request, self._result(headers, [row]))
        self.assertNotIn("extra", frame.columns)
        connection = duckdb.connect()
        self.assertEqual(fal.load_into(connection, chosen, frame), 1)
        self.assertEqual(fal.load_into(connection, chosen, frame), 0)

    def test_missing_column_fails(self) -> None:
        request = fal.LogRequest(measure="team_misc", season=2024, season_type="Regular Season")
        with self.assertRaises(fal.ShapeError):
            fal.log_frame(request, self._result(["GAME_ID", "TEAM_ID", "GAME_DATE"], []))

    def test_bio_keeps_no_season_stats(self) -> None:
        headers = [*fal.BIO_FIELDS.values(), "NET_RATING", "PTS"]
        row = [1, "Player", BOS, 25.0, 78, "210", "Undrafted", "Undrafted", 3.2, 500]
        frame = fal.bio_frame(self._result(headers, [row]), 2024)
        self.assertNotIn("net_rating", frame.columns)
        self.assertTrue(np.isnan(frame["draft_year"].iloc[0]))


class TestPlayerBio(unittest.TestCase):
    def test_a_failed_insert_keeps_the_stored_bios(self) -> None:
        connection = duckdb.connect()
        connection.execute("CREATE SCHEMA bronze")
        row = dict.fromkeys(fal.BIO_COLUMNS, 1) | {"season": 2025, "player_name": "A"}
        good = pd.DataFrame([row]).drop(columns=fal.FETCHED_AT)
        self.assertEqual(fal.load_bio(connection, good), 1)
        with self.assertRaises(duckdb.ConversionException):
            fal.load_bio(connection, good.assign(age="not a number"))
        stored = connection.execute(f"SELECT player_name, age FROM {fal.BIO_TABLE}").fetchall()
        self.assertEqual(stored, [("A", 1.0)])


class TestFamilies(unittest.TestCase):
    def test_family_sets_and_guards(self) -> None:
        allowed = [
            *feature_sets.COMPACT_COLUMNS,
            *feature_sets.AVAILABILITY_COLUMNS,
            *feature_sets.FAMILY_COLUMNS["splits"],
        ]
        built = feature_sets.build_feature_set("availability+splits", allowed)
        self.assertEqual(built.columns[-2:], feature_sets.FAMILY_COLUMNS["splits"])
        with self.assertRaises(UnknownFeatureSetError):
            feature_sets.build_feature_set("availability+nonsense", allowed)
        with self.assertRaises(FeatureLeakageError):
            feature_sets.build_feature_set("availability+style", allowed)

    def test_families_registered_with_three_candidates_each(self) -> None:
        self.assertEqual(len(feature_sets.FAMILY_COLUMNS), 13)
        research = feature_sets.RESEARCH_FAMILIES
        self.assertEqual(len(research), 12)
        self.assertEqual(sum(len(feature_sets.FAMILY_COLUMNS[f]) for f in research), 107)
        self.assertEqual(len(feature_sets.FAMILY_COLUMNS["lineup14"]), 16)
        # the LightGBM candidate keeps the 12 families it was registered and scored with
        booster = win_model.candidate("lightgbm availability+all families")
        self.assertEqual(booster.feature_set, "availability+" + "+".join(research))
        for family in feature_sets.FAMILY_COLUMNS:
            extra = len(win_model.EXTRA_INVERSE_REGULARIZATION) if family == "lineup14" else 0
            self.assertEqual(len(model_experiments.family_candidates(family)), 3 + extra)
        with self.assertRaises(KeyError):
            model_experiments.family_candidates("nonsense")
        swapped = model_experiments.family_candidates("lineup14", base="compact")
        self.assertEqual(
            [candidate.name for candidate in swapped],
            [f"compact+lineup14 C={c}" for c in win_model.FAMILY_INVERSE_REGULARIZATION],
        )
        with self.assertRaises(KeyError):
            model_experiments.family_candidates("roster", base="compact")

    def test_the_lineup10_variant_swaps_the_lineup_family_only(self) -> None:
        lineup14 = feature_sets.FAMILY_COLUMNS["lineup14"]
        lineup10 = feature_sets.VARIANT_FAMILIES["lineup10"]
        self.assertEqual(len(lineup10), 16)
        self.assertEqual(lineup10, tuple(c.replace("14", "10") for c in lineup14))
        self.assertNotIn("lineup10", feature_sets.FAMILY_COLUMNS)  # "all columns" is unchanged
        self.assertEqual(len(feature_sets.FAMILY_COLUMNS), 13)
        allowed = [
            *feature_sets.COMPACT_COLUMNS,
            *feature_sets.AVAILABILITY_COLUMNS,
            *(c for columns in feature_sets.FAMILY_COLUMNS.values() for c in columns),
            *lineup10,
        ]
        every = feature_sets.build_feature_set(feature_sets.ALL_COLUMNS_SET, allowed)
        swapped = feature_sets.build_feature_set(feature_sets.ALL_COLUMNS_LINEUP10_SET, allowed)
        self.assertEqual(len(swapped.columns), 135)
        self.assertEqual(set(swapped.columns) - set(every.columns), set(lineup10))
        self.assertEqual(set(every.columns) - set(swapped.columns), set(lineup14))
        for column in lineup10:
            described = feature_sets.COLUMN_DESCRIPTIONS[column]
            self.assertEqual(described.source, "gold.team_lineup10_metrics")
            self.assertIn("10", described.description)
            self.assertNotIn("14", described.description)
        names = [
            c.name
            for c in win_model.CANDIDATES
            if c.feature_set == feature_sets.ALL_COLUMNS_LINEUP10_SET
        ]
        self.assertEqual(
            names, [f"all columns lineup10 C={c}" for c in win_model.FAMILY_INVERSE_REGULARIZATION]
        )

    def test_the_all_columns_model_and_its_input_groups(self) -> None:
        groups = feature_sets.INPUT_GROUPS
        grouped = [column for columns in groups.values() for column in columns]
        self.assertEqual(len(grouped), len(set(grouped)))  # every input in exactly one group
        self.assertEqual(len(grouped), 135)
        adopted = [*feature_sets.COMPACT_COLUMNS, *feature_sets.AVAILABILITY_COLUMNS]
        self.assertEqual(set(grouped[: len(adopted)]), set(adopted))
        built = feature_sets.build_feature_set(feature_sets.ALL_COLUMNS_SET, grouped)
        self.assertEqual(set(built.columns), set(grouped))
        names = [
            c.name
            for c in win_model.CANDIDATES
            if c.feature_set == feature_sets.ALL_COLUMNS_SET
            and c.kind == "logistic"
            and c.policy is None  # the first batch's policy candidates are judged on their own
        ]
        grid = (*win_model.FAMILY_INVERSE_REGULARIZATION, *win_model.EXTRA_INVERSE_REGULARIZATION)
        self.assertEqual(names, [f"all columns C={c}" for c in grid])


if __name__ == "__main__":
    unittest.main()
