"""Tests for src/nba/fetch_game_logs.py: payload validation, request planning and loading.

Hand-built ``leaguegamelog`` payloads shaped like real 2024-25 responses — no network.
"""

from __future__ import annotations

import unittest
from unittest import mock

import duckdb
import pandas as pd
import requests
from pydantic import ValidationError

from src.nba import fetch_game_logs as fgl
from src.nba.fetch_game_logs import GameLogRequest, GameLogShapeError
from src.nba.stats_api import is_season_type_game, season_label, season_types_for
from src.warehouse import warehouse_meta
from tests.support import query_int, query_value

JsonObject = dict[str, object]

TEAM_HEADERS: list[str] = list(fgl.API_COLUMNS["team"])
PLAYER_HEADERS: list[str] = list(fgl.API_COLUMNS["player"])

REGULAR_TEAM = GameLogRequest(season=2024, season_type="Regular Season", kind="team")
REGULAR_PLAYER = GameLogRequest(season=2024, season_type="Regular Season", kind="player")


def _team_row(game_id: str, team_id: int, abbreviation: str, points: int) -> list[object]:
    box = [35, 85, 0.412, 13, 41, 0.317, 20, 27, 0.741, 12, 35, 47, 17, 4, 1, 16, 22, points, -7]
    return ["22024", team_id, abbreviation, f"Team {abbreviation}", game_id, "2024-10-22",
            f"{abbreviation} @ LAL", "L", 240, *box, 1]  # fmt: skip


def _player_row(game_id: str, player_id: int) -> list[object]:
    box = [4, 7, 0.571, 3, 5, 0.6, 0, 0, None, 0, 3, 3, 5, 1, 1, 0, 2, 11, 19]
    return [player_id, "Al Horford", "22024", 1610612738, "BOS", "Boston Celtics", game_id,
            "2024-10-22", "BOS vs. NYK", "W", 26, *box, 28.1, 1]  # fmt: skip


def _payload(
    headers: list[str], rows: list[list[object]], name: str = "LeagueGameLog"
) -> JsonObject:
    return {
        "resource": "leaguegamelog",
        "parameters": {"Season": "2024-25"},
        "resultSets": [{"name": name, "headers": headers, "rowSet": rows}],
    }


def _without_result(frame: pd.DataFrame) -> pd.DataFrame:
    """The rows as a log fetched mid-game lists them: no ``wl``."""
    return frame.assign(wl=pd.Series([None] * len(frame), dtype="object"))


TEAM_PAYLOAD: JsonObject = _payload(
    TEAM_HEADERS,
    [
        _team_row("0022400062", 1610612750, "MIN", 103),
        _team_row("0022400062", 1610612747, "LAL", 110),
    ],
)
PLAYER_PAYLOAD: JsonObject = _payload(PLAYER_HEADERS, [_player_row("0022400061", 201143)])


class TestStatsApi(unittest.TestCase):
    def test_season_label_spans_the_new_year(self) -> None:
        self.assertEqual(season_label(2024), "2024-25")
        self.assertEqual(season_label(1999), "1999-00")
        self.assertEqual(season_label(2009), "2009-10")

    def test_play_in_from_2020_21_and_once_in_the_bubble(self) -> None:
        self.assertEqual(season_types_for(2018), ("Regular Season", "Playoffs"))
        self.assertEqual(season_types_for(2019), ("Regular Season", "PlayIn", "Playoffs"))
        self.assertIn("PlayIn", season_types_for(2020))

    def test_cup_final_from_2023_24(self) -> None:
        self.assertNotIn("IST", season_types_for(2022))
        self.assertEqual(season_types_for(2023), ("Regular Season", "IST", "PlayIn", "Playoffs"))

    def test_a_log_keeps_only_its_own_season_type(self) -> None:
        self.assertTrue(is_season_type_game("0062300001", "IST"))
        self.assertFalse(is_season_type_game("0022300001", "IST"))
        self.assertTrue(is_season_type_game("0051900111", "PlayIn"))


class TestRequestsFor(unittest.TestCase):
    def test_one_request_per_kind_season_and_existing_season_type(self) -> None:
        planned = fgl.requests_for([2018, 2024])
        self.assertEqual(len(planned), 2 * (2 + 4))
        self.assertNotIn(GameLogRequest(season=2018, season_type="PlayIn", kind="team"), planned)
        self.assertIn(GameLogRequest(season=2024, season_type="IST", kind="team"), planned)

    def test_cup_log_drops_the_repeated_regular_season_games(self) -> None:
        request = GameLogRequest(season=2024, season_type="IST", kind="team")
        payload = _payload(
            TEAM_HEADERS,
            [
                _team_row("0022400001", 1610612738, "BOS", 100),
                _team_row("0062400001", 1610612738, "BOS", 100),
            ],
        )
        frame = fgl.fetch_game_log(request, lambda _request: payload)
        self.assertEqual(frame["game_id"].tolist(), ["0062400001"])

    def test_filters_kinds_and_season_types(self) -> None:
        planned = fgl.requests_for([2024], kinds=["player"], season_types=["Playoffs"])
        self.assertEqual(
            planned, [GameLogRequest(season=2024, season_type="Playoffs", kind="player")]
        )


class TestGameLogFrame(unittest.TestCase):
    def test_columns_are_lower_cased_with_season_and_type_added(self) -> None:
        frame = fgl.fetch_game_log(REGULAR_TEAM, lambda _request: TEAM_PAYLOAD)
        fetched_columns = [c for c in fgl.stored_columns("team") if c != warehouse_meta.FETCHED_AT]
        self.assertEqual(list(frame.columns), fetched_columns)  # fetched_at is added on load
        self.assertEqual(frame["season"].tolist(), [2024, 2024])
        self.assertEqual(frame["season_type"].iloc[0], "Regular Season")
        self.assertEqual(frame["game_id"].iloc[0], "0022400062")

    def test_new_api_columns_are_dropped(self) -> None:
        payload = _payload(
            [*TEAM_HEADERS, "NEW_STAT"],
            [[*_team_row("0022400062", 1610612750, "MIN", 103), 9]],
        )
        frame = fgl.fetch_game_log(REGULAR_TEAM, lambda _request: payload)
        self.assertNotIn("new_stat", frame.columns)

    def test_missing_column_fails(self) -> None:
        headers = [header for header in TEAM_HEADERS if header != "PTS"]
        payload = _payload(headers, [])
        with self.assertRaisesRegex(GameLogShapeError, "PTS"):
            fgl.fetch_game_log(REGULAR_TEAM, lambda _request: payload)

    def test_missing_result_set_fails(self) -> None:
        payload = _payload(TEAM_HEADERS, [], name="SomethingElse")
        with self.assertRaises(GameLogShapeError):
            fgl.fetch_game_log(REGULAR_TEAM, lambda _request: payload)

    def test_malformed_payload_fails_validation(self) -> None:
        with self.assertRaises(ValidationError):
            fgl.fetch_game_log(REGULAR_TEAM, lambda _request: {"resultSets": [{"name": 1}]})


class TestRetries(unittest.TestCase):
    def test_a_timeout_is_retried(self) -> None:
        calls: list[int] = []

        def flaky(_request: GameLogRequest) -> object:
            calls.append(1)
            if len(calls) == 1:
                raise requests.ReadTimeout("slow")
            return TEAM_PAYLOAD

        with mock.patch("src.core.http_client.time.sleep"):
            frame = fgl.fetch_game_log(REGULAR_TEAM, flaky)
        self.assertEqual(len(calls), 2)
        self.assertEqual(len(frame), 2)


class TestFetchGameLogs(unittest.TestCase):
    def test_stacks_per_kind_and_pauses_between_requests(self) -> None:
        payloads = {"team": TEAM_PAYLOAD, "player": PLAYER_PAYLOAD}
        pauses: list[float] = []
        logs = fgl.fetch_game_logs(
            [REGULAR_TEAM, REGULAR_PLAYER],
            lambda request: payloads[request.kind],
            pause_seconds=0.5,
            sleep=pauses.append,
        )
        self.assertEqual(len(logs["team"]), 2)
        self.assertEqual(len(logs["player"]), 1)
        self.assertEqual(pauses, [0.5])

    def test_a_season_type_with_no_games_yields_no_frame(self) -> None:
        logs = fgl.fetch_game_logs(
            [REGULAR_TEAM], lambda _request: _payload(TEAM_HEADERS, []), pause_seconds=0
        )
        self.assertEqual(logs, {})


class TestLoadInto(unittest.TestCase):
    def setUp(self) -> None:
        self.connection = duckdb.connect()
        self.team = fgl.fetch_game_log(REGULAR_TEAM, lambda _request: TEAM_PAYLOAD)

    def tearDown(self) -> None:
        self.connection.close()

    def test_first_load_creates_the_typed_table(self) -> None:
        self.assertEqual(fgl.load_into(self.connection, "team", self.team), 2)
        types = dict(
            self.connection.execute(
                "SELECT column_name, data_type FROM information_schema.columns "
                "WHERE table_schema = 'bronze' AND table_name = 'nba_team_game_log'"
            ).fetchall()
        )
        self.assertEqual(types["game_id"], "VARCHAR")
        self.assertEqual(types["game_date"], "DATE")
        self.assertEqual(types["pts"], "INTEGER")
        self.assertEqual(types["season"], "INTEGER")

    def test_reloading_inserts_nothing_and_records_no_new_build(self) -> None:
        fgl.load_into(self.connection, "team", self.team)
        first_build = query_value(self.connection, "SELECT built_at FROM meta.build_state")
        self.assertEqual(fgl.load_into(self.connection, "team", self.team), 0)
        self.assertEqual(
            query_int(self.connection, "SELECT count(*) FROM bronze.nba_team_game_log"), 2
        )
        self.assertEqual(
            query_value(self.connection, "SELECT built_at FROM meta.build_state"), first_build
        )
        self.assertEqual(query_int(self.connection, "SELECT count(*) FROM meta.ingest_log"), 2)

    def test_only_new_keys_are_added(self) -> None:
        fgl.load_into(self.connection, "team", self.team.iloc[:1])
        self.assertEqual(fgl.load_into(self.connection, "team", self.team), 1)

    def test_a_key_repeated_in_the_fetch_is_stored_once(self) -> None:
        doubled = pd.concat([self.team, self.team], ignore_index=True)
        self.assertEqual(fgl.load_into(self.connection, "team", doubled), 2)

    def test_null_percentages_load_as_null(self) -> None:
        player = fgl.fetch_game_log(REGULAR_PLAYER, lambda _request: PLAYER_PAYLOAD)
        fgl.load_into(self.connection, "player", player)
        self.assertIsNone(
            query_value(self.connection, "SELECT ft_pct FROM bronze.nba_player_game_log")
        )

    def test_replace_drops_existing_rows(self) -> None:
        fgl.load_into(self.connection, "team", self.team)
        self.assertEqual(
            fgl.load_into(self.connection, "team", self.team.iloc[:1], replace=True), 1
        )

    def _mid_game(self) -> pd.DataFrame:
        return _without_result(self.team.assign(min=120.0, pts=pd.Series([49, 52])))

    def test_a_game_stored_mid_game_is_replaced_by_its_final_box_score(self) -> None:
        fgl.load_into(self.connection, "team", self._mid_game())
        first_build = query_value(self.connection, "SELECT built_at FROM meta.build_state")
        self.assertEqual(fgl.load_into(self.connection, "team", self.team), 2)
        rows = self.connection.execute(
            "SELECT wl, min, pts FROM bronze.nba_team_game_log ORDER BY pts"
        ).fetchall()
        self.assertEqual(rows, [("L", 240.0, 103), ("L", 240.0, 110)])
        self.assertNotEqual(
            query_value(self.connection, "SELECT built_at FROM meta.build_state"), first_build
        )

    def test_a_game_still_without_a_result_is_left_alone(self) -> None:
        fgl.load_into(self.connection, "team", self._mid_game())
        self.assertEqual(fgl.load_into(self.connection, "team", self._mid_game()), 0)
        self.assertEqual(
            query_int(self.connection, "SELECT count(*) FROM bronze.nba_team_game_log"), 2
        )

    def test_a_final_game_is_never_replaced(self) -> None:
        fgl.load_into(self.connection, "team", self.team)
        changed = self.team.assign(pts=pd.Series([1, 2]))
        self.assertEqual(fgl.load_into(self.connection, "team", changed), 0)
        self.assertEqual(
            query_int(self.connection, "SELECT sum(pts) FROM bronze.nba_team_game_log"), 213
        )

    def test_a_mid_game_player_log_is_replaced_whole(self) -> None:
        player = fgl.fetch_game_log(REGULAR_PLAYER, lambda _request: PLAYER_PAYLOAD)
        both = pd.concat([player, player.assign(player_id=201144)], ignore_index=True)
        first_half = _without_result(both.assign(min=10.0))
        fgl.load_into(self.connection, "player", first_half)
        self.assertEqual(fgl.load_into(self.connection, "player", player), 1)
        self.assertEqual(
            self.connection.execute(
                "SELECT player_id, wl, min FROM bronze.nba_player_game_log"
            ).fetchall(),
            [(201143, "W", 26.0)],
        )

    def test_build_is_recorded_with_its_rebuild_command(self) -> None:
        fgl.load_into(self.connection, "team", self.team)
        state = warehouse_meta.read_build_state(self.connection)
        self.assertEqual(state["bronze.nba_team_game_log"].rows, 2)
        self.assertIn("--kinds team", state["bronze.nba_team_game_log"].builder or "")


if __name__ == "__main__":
    unittest.main()
