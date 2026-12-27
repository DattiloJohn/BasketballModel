"""Tests for the per-game detail pull, its parser and the stints. Fake payloads, no network."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from typing import Any
from unittest import mock

import duckdb
import numpy as np
import pandas as pd
import requests

from src.core.config import WAREHOUSE_VARIABLE, ProjectSettings
from src.features import stints as st
from src.nba import fetch_game_detail as fd
from src.nba import game_detail_parse as gp
from src.nba import load_game_detail as ld
from src.warehouse.warehouse_meta import read_build_state

HOME, AWAY = 1610612737, 1610612738


def _action(
    order: int, period: int, clock: str, team: int, kind: str, home: str = "", away: str = "",
    description: str = "", player: int = 0, field_goal: int = 0, value: int = 0,
) -> dict[str, Any]:  # fmt: skip
    return {"actionNumber": order, "clock": clock, "period": period, "teamId": team,
            "personId": player, "actionType": kind, "subType": "", "description": description,
            "scoreHome": home, "scoreAway": away, "isFieldGoal": field_goal, "shotValue": value,
            "shotResult": "Made" if kind == "Made Shot" else "", "xLegacy": 10, "yLegacy": 20,
            "shotDistance": 2}  # fmt: skip


def _pbp_payload() -> dict[str, Any]:
    """One quarter's plays.

    Home scores 2 early, away misses and home rebounds (defensive), a home foul and sub at 6:00
    with the away free throw made after the sub, then away scores a three.
    """
    actions = [
        _action(1, 1, "PT12M00.00S", 0, "period", "0", "0"),
        _action(2, 1, "PT11M00.00S", HOME, "Made Shot", "2", "0", field_goal=1, value=2),
        _action(3, 1, "PT10M00.00S", AWAY, "Missed Shot", field_goal=1, value=3),
        _action(4, 1, "PT09M58.00S", HOME, "Rebound"),
        _action(5, 1, "PT06M00.00S", HOME, "Foul"),
        _action(6, 1, "PT06M00.00S", HOME, "Substitution"),
        _action(7, 1, "PT06M00.00S", AWAY, "Free Throw", "2", "1", "X Free Throw 1 of 1 (1 PTS)"),
        _action(8, 1, "PT03M00.00S", AWAY, "Made Shot", "2", "4", field_goal=1, value=3),
        _action(9, 1, "PT01M00.00S", HOME, "Turnover"),
    ]
    return {"game": {"actions": actions}}


def _rotation_payload() -> dict[str, Any]:
    headers = ["GAME_ID", "TEAM_ID", "PERSON_ID", "IN_TIME_REAL", "OUT_TIME_REAL", "PLAYER_PTS",
               "PT_DIFF"]  # fmt: skip
    home = [["g", HOME, p, 0.0, 7200.0, 0, 0.0] for p in (1, 2, 3, 4)]
    home += [["g", HOME, 5, 0.0, 3600.0, 2, 0.0], ["g", HOME, 6, 3600.0, 7200.0, 0, 0.0]]
    away = [["g", AWAY, p, 0.0, 7200.0, 0, 0.0] for p in (11, 12, 13, 14, 15)]
    away.append(["g", AWAY, 11, 7200.0, 7200.0, 0, 0.0])  # a zero-length repeat
    return {"resultSets": [{"name": "AwayTeam", "headers": headers, "rowSet": away},
                           {"name": "HomeTeam", "headers": headers, "rowSet": home}]}  # fmt: skip


class TestClock(unittest.TestCase):
    def test_elapsed_tenths(self) -> None:
        self.assertEqual(gp.elapsed_tenths(1, "PT12M00.00S"), 0)
        self.assertEqual(gp.elapsed_tenths(2, "PT06M00.00S"), 7200 + 3600)
        self.assertEqual(gp.elapsed_tenths(5, "PT00M00.00S"), 28800 + 3000)
        self.assertEqual(gp.elapsed_tenths(4, "PT00M00.50S"), 28795)


class TestParse(unittest.TestCase):
    def test_scores_fill_forward_including_old_zero_scores(self) -> None:
        payload = _pbp_payload()
        payload["game"]["actions"][2]["scoreHome"] = "0"  # an old season's 0-0 on a miss
        payload["game"]["actions"][2]["scoreAway"] = "0"
        frame = gp.pbp_frame(payload, "g")
        self.assertEqual(frame["home_score"].tolist(), [0, 2, 2, 2, 2, 2, 2, 2, 2])
        self.assertEqual(frame["away_score"].iloc[-1], 4)

    def test_rotation_and_summary(self) -> None:
        rotation = gp.rotation_frame(_rotation_payload())
        self.assertEqual(int(rotation["is_home"].sum()), 6)
        summary = {"boxScoreSummary": {
            "gameId": "g", "attendance": 18000, "sellout": "1", "arena": {"arenaId": 1, "arenaName": "A"},
            "officials": [{"personId": 7, "name": "Ref One", "jerseyNum": "7"}],
            "broadcasters": {"nationalBroadcasters": [{"broadcastDisplay": "TNT"}]},
            "homeTeam": {"teamId": HOME, "periods": [{"period": 1, "score": 30}]},
        }}  # fmt: skip
        frames = gp.summary_frames(summary, "g")
        self.assertEqual(frames["game"]["national_tv"].iloc[0], "TNT")
        self.assertEqual(frames["officials"]["official_id"].tolist(), [7])
        self.assertEqual(frames["periods"]["points"].tolist(), [30])


class TestStints(unittest.TestCase):
    def setUp(self) -> None:
        self.rotation = gp.rotation_frame(_rotation_payload()).assign(game_id="g")
        self.pbp = gp.pbp_frame(_pbp_payload(), "g")
        self.stints = st.game_stints(self.rotation, self.pbp)

    def test_lineups_and_boundaries(self) -> None:
        self.assertEqual(self.stints["start"].tolist(), [0, 3600])
        self.assertTrue((self.stints[["home_count", "away_count"]] == 5).all().all())
        self.assertEqual(int(self.stints["home_5"].iloc[0]), 5)
        self.assertEqual(int(self.stints["home_5"].iloc[1]), 6)

    def test_points_add_up_and_a_free_throw_goes_to_the_lineup_of_its_foul(self) -> None:
        # the NBA's plus-minus rule: the foul came before the sub, so the old lineup
        self.assertEqual(self.stints["home_pts"].tolist(), [2.0, 0.0])
        self.assertEqual(self.stints["away_pts"].tolist(), [1.0, 3.0])
        self.assertEqual(self.stints["away_fta"].tolist(), [1.0, 0.0])
        self.assertEqual(self.stints["away_ftm"].tolist(), [1.0, 0.0])

    def test_any_play_at_the_sub_time_counts_for_the_lineup_before_it(self) -> None:
        actions = _pbp_payload()["game"]["actions"]
        actions[4] = _action(5, 1, "PT06M00.00S", HOME, "Timeout")
        actions[6] = _action(
            7, 1, "PT06M00.00S", AWAY, "Made Shot", "2", "2", field_goal=1, value=2
        )
        actions[7] = _action(
            8, 1, "PT03M00.00S", AWAY, "Made Shot", "2", "5", field_goal=1, value=3
        )
        stints = st.game_stints(self.rotation, gp.pbp_frame({"game": {"actions": actions}}, "g"))
        self.assertEqual(stints["away_pts"].tolist(), [2.0, 3.0])  # as the NBA counts it

    def test_a_play_after_a_period_start_goes_to_the_new_period(self) -> None:
        pbp = pd.DataFrame({"seq": [0, 1, 2], "elapsed": [7200, 7200, 7200],
                            "action_type": ["period", "period", "Foul"],
                            "description": ["End of 1st Period", "Start of 2nd Period", "X"]})  # fmt: skip
        bounds = np.array([0, 7200, 14400])
        self.assertEqual(st._event_stint(pbp, bounds).tolist(), [0, 0, 1])

    def test_counts_and_possessions(self) -> None:
        first, second = self.stints.iloc[0], self.stints.iloc[1]
        self.assertEqual(first["home_oreb"], 0.0)  # a rebound of the other team's miss
        self.assertEqual(second["home_tov"], 1.0)
        self.assertEqual(second["away_fg3a"], 1.0)
        self.assertAlmostEqual(float(second["away_poss"]), 1.0)
        self.assertAlmostEqual(float(first["away_poss"]), 1 + 0.44)

    def test_starters_and_seconds(self) -> None:
        self.assertEqual(sorted(st.starters(self.rotation)["player_id"]),
                         [1, 2, 3, 4, 5, 11, 12, 13, 14, 15])  # fmt: skip
        self.assertEqual(self.stints["seconds"].tolist(), [360.0, 360.0])


class TestFeedQuirks(unittest.TestCase):
    """What the real feed does, found reconciling it with the box scores (2026-12-02)."""

    def test_a_team_turnover_belongs_to_its_team(self) -> None:
        shot_clock = _action(1, 1, "PT01M00.00S", 0, "Turnover", player=HOME,
                             description="HAWKS Turnover: Shot Clock (T#5)")  # fmt: skip
        pbp = gp.pbp_frame({"game": {"actions": [shot_clock]}}, "g")
        self.assertEqual((int(pbp["team_id"].iloc[0]), int(pbp["player_id"].iloc[0])), (HOME, 0))

    def test_points_come_from_the_plays_not_the_running_score(self) -> None:
        # 0021700001: a free-throw pair listed with its scores swapped (2-2, then 2-1),
        # and a stray final score carried onto a rebound row (0021700025)
        actions = [
            _action(1, 1, "PT11M00.00S", HOME, "Made Shot", "2", "0", field_goal=1, value=2),
            _action(2, 1, "PT10M00.00S", AWAY, "Free Throw", "2", "2", "X Free Throw 1 of 2 (2 PTS)"),
            _action(3, 1, "PT10M00.00S", AWAY, "Free Throw", "2", "1", "X Free Throw 2 of 2 (1 PTS)"),
            _action(4, 1, "PT09M00.00S", HOME, "Rebound", "120", "128"),
            _action(5, 1, "PT08M00.00S", HOME, "Made Shot", "4", "2", field_goal=1, value=2),
            _action(6, 1, "PT07M00.00S", AWAY, "Free Throw", "4", "2", "MISS X Free Throw 1 of 1"),
        ]  # fmt: skip
        pbp = gp.pbp_frame({"game": {"actions": actions}}, "g")
        self.assertEqual(st.play_points(pbp).tolist(), [2.0, 1.0, 1.0, 0.0, 2.0, 0.0])
        stints = st.game_stints(gp.rotation_frame(_rotation_payload()).assign(game_id="g"), pbp)
        self.assertEqual((stints["home_pts"].sum(), stints["away_pts"].sum()), (4.0, 2.0))

    def test_a_blank_free_throw_row_is_a_miss(self) -> None:
        actions = [
            _action(1, 1, "PT05M00.00S", HOME, "Free Throw", "1", "0", "Rose Free Throw 1 of 2 (1 PTS)"),
            _action(2, 1, "PT05M00.00S", HOME, "Free Throw", "1", "0", "Free Throw 2 of 2"),
        ]  # fmt: skip
        pbp = gp.pbp_frame({"game": {"actions": actions}}, "g")
        self.assertEqual(st._free_throw_made(pbp).tolist(), [True, False])

    def test_a_blank_free_throw_row_repeating_the_next_is_dropped(self) -> None:
        actions = [
            _action(1, 1, "PT05M00.00S", HOME, "Free Throw", "0", "0", "MISS Rose Free Throw 1 of 2"),
            _action(2, 1, "PT05M00.00S", HOME, "Free Throw", "0", "0", "Free Throw 2 of 2"),
            _action(3, 1, "PT05M00.00S", HOME, "Free Throw", "1", "0", "Rose Free Throw 2 of 2 (1 PTS)"),
        ]  # fmt: skip
        pbp = gp.pbp_frame({"game": {"actions": actions}}, "g")
        self.assertEqual(pbp["action_number"].tolist(), [1, 3])
        self.assertEqual(pbp["seq"].tolist(), [0, 1])

    def test_offensive_rebounds_follow_the_players_counter(self) -> None:
        def rebound(order: int, player: int, off: int, defensive: int) -> dict[str, Any]:
            return _action(order, 1, f"PT0{9 - order}M00.00S", HOME, "Rebound", player=player,
                           description=f"Y REBOUND (Off:{off} Def:{defensive})")  # fmt: skip

        actions = [
            rebound(1, 7, 0, 1),
            rebound(2, 7, 1, 1),
            rebound(3, 7, 3, 1),  # a row skipped
            _action(4, 1, "PT04M00.00S", HOME, "Rebound", player=HOME),
        ]  # team rebound
        pbp = gp.pbp_frame({"game": {"actions": actions}}, "g")
        self.assertEqual(st._offensive_rebounds(pbp).tolist(), [0.0, 1.0, 2.0, 0.0])

    def test_a_rotation_with_one_team_gives_no_stints(self) -> None:
        rotation = gp.rotation_frame(_rotation_payload())
        pbp = gp.pbp_frame(_pbp_payload(), "g")
        self.assertTrue(st.game_stints(rotation[rotation["is_home"] == 1], pbp).empty)

    def test_a_rotation_short_of_five_gives_no_stints(self) -> None:
        rotation = gp.rotation_frame(_rotation_payload())
        pbp = gp.pbp_frame(_pbp_payload(), "g")
        short = rotation.drop(rotation.index[rotation["is_home"] == 0][:1])
        with self.assertLogs("src.features.stints", "WARNING"):
            self.assertTrue(st.game_stints(short, pbp).empty)


class TestFetch(unittest.TestCase):
    def test_saves_skips_saved_files_and_stops_after_failures(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            games = [(2012, "0021200001"), (2012, "0021200002")]
            calls: list[tuple[str, str]] = []

            def fetcher(endpoint: fd.Endpoint, game_id: str) -> object:
                calls.append((endpoint, game_id))
                return {"game": {"gameId": game_id, "actions": [1]}}

            targets = fd.targets_for(games, ["pbp", "hustle"], root)
            self.assertEqual(len(targets), 2)  # hustle starts in 2016
            result = fd.fetch_all(targets, root, fetcher, sleep=lambda _s: None)
            self.assertEqual(result.saved, 2)
            self.assertEqual(fd.read_payload(fd.raw_path(root, 2012, "0021200001", "pbp")),
                             {"game": {"gameId": "0021200001", "actions": [1]}})  # fmt: skip
            self.assertEqual(fd.targets_for(games, ["pbp"], root), [])

            def failing(endpoint: fd.Endpoint, game_id: str) -> object:
                raise requests.ConnectionError("blocked")

            more = fd.targets_for([(2013, f"00213000{i:02d}") for i in range(20)], ["pbp"], root)
            stopped = fd.fetch_all(more, root, failing, sleep=lambda _s: None,
                                   max_consecutive_failures=3)  # fmt: skip
            self.assertTrue(stopped.stopped_early)
            self.assertEqual(stopped.failed, 3)

    def test_a_response_without_data_is_asked_for_again(self) -> None:
        empty = {
            "pbp": {"game": {"actions": []}},
            "tracking": {"boxScorePlayerTrack": {"homeTeam": {"players": [1]}, "awayTeam": None}},
        }
        with tempfile.TemporaryDirectory() as folder:
            root, games = Path(folder), [(2026, "0022600001")]
            targets = fd.targets_for(games, ["pbp", "tracking"], root)
            result = fd.fetch_all(targets, root, lambda e, _g: empty[e], sleep=lambda _s: None)
            self.assertEqual((result.saved, result.empty, result.failed), (0, 2, 0))
            self.assertEqual(fd.targets_for(games, ["pbp", "tracking"], root), targets)
        full = {
            "boxScorePlayerTrack": {side: {"players": [1]} for side in ("homeTeam", "awayTeam")}
        }
        self.assertFalse(fd.is_empty("tracking", full))

    def test_the_time_limit_stops_the_pull(self) -> None:
        minutes = iter(range(0, 6000, 60))  # every look at the clock is a minute later
        with tempfile.TemporaryDirectory() as folder:
            targets = [fd.Target(2026, f"{i:010d}", "pbp") for i in range(9)]
            result = fd.fetch_all(targets, Path(folder), lambda _e, _g: {"game": {"actions": [1]}},
                                  sleep=lambda _s: None, max_minutes=4,
                                  clock=lambda: float(next(minutes)))  # fmt: skip
        self.assertEqual((result.saved, result.stopped_early), (3, True))

    def test_the_game_list_comes_from_the_chosen_warehouse(self) -> None:
        copy = ProjectSettings.from_environment({WAREHOUSE_VARIABLE: "/tmp/copy.duckdb"})
        with (
            mock.patch.object(fd, "get_settings", return_value=copy),
            mock.patch.object(fd, "played_games", return_value=[]) as played,
        ):
            fd.main(["--seasons", "2026"])
        played.assert_called_once_with(Path("/tmp/copy.duckdb"), [2026])
        self.assertTrue(fd.RAW_ROOT.is_absolute())  # the same folder from any working directory

    def test_spread_sample(self) -> None:
        games = [(2012, f"{i:010d}") for i in range(100)] + [(2013, f"{i:010d}") for i in range(7)]
        sample = fd.spread_sample(games, 5)
        self.assertEqual(len(sample), 10)
        self.assertEqual(sample[1], (2012, f"{20:010d}"))
        self.assertTrue(np.all([s in games for s in sample]))


class TestLoad(unittest.TestCase):
    GAME = "0021200001"

    def _save(self, root: Path) -> None:
        rotation = _rotation_payload()
        for result in rotation["resultSets"]:
            result["rowSet"] = [[self.GAME, *row[1:]] for row in result["rowSet"]]
        home = {"teamId": HOME, "periods": [{"period": 1, "score": 2}]}
        officials = [{"personId": 7, "name": "R"}]
        summary = {
            "boxScoreSummary": {
                "gameId": self.GAME,
                "attendance": 100,
                "officials": officials,
                "homeTeam": home,
            }
        }
        payloads: dict[fd.Endpoint, dict[str, Any]] = {
            "pbp": _pbp_payload(), "rotation": rotation, "summary": summary,
        }  # fmt: skip
        for endpoint, payload in payloads.items():
            fd.write_payload(fd.raw_path(root, 2012, self.GAME, endpoint), payload)

    def _connection(
        self, home_score: int, home_team: int = HOME, away_score: int = 4
    ) -> duckdb.DuckDBPyConnection:
        connection = duckdb.connect()
        connection.execute("CREATE SCHEMA silver")
        connection.execute(
            "CREATE TABLE silver.games AS SELECT ? AS game_id, 2012 AS season, ? AS home_team_id, "
            "? AS home_score, ? AS away_score", [self.GAME, home_team, home_score, away_score],
        )  # fmt: skip
        return connection

    def test_loads_reruns_and_records(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            self._save(root)
            connection = self._connection(home_score=2)
            self.assertEqual(ld.load_season(connection, root, 2012), 1)
            self.assertEqual(ld.load_season(connection, root, 2012), 1)  # a rerun replaces
            counts = {t: connection.execute(f"SELECT count(*) FROM {t}").fetchone()
                      for t in (*ld.BRONZE_TABLES, ld.STINTS_TABLE)}  # fmt: skip
            self.assertEqual(counts["silver.stints"], (2,))
            self.assertEqual(counts["bronze.nba_rotation"], (11,))
            self.assertEqual(counts["bronze.nba_officials"], (1,))
            ld.record_builds(connection, [2012])
            built = connection.execute("SELECT count(*) FROM meta.build_state").fetchone()
            self.assertEqual(built, (6,))

    def test_a_partial_load_is_recorded_only_if_the_other_seasons_have_todays_code(self) -> None:
        connection = duckdb.connect()
        connection.execute("CREATE SCHEMA silver; CREATE SCHEMA bronze")
        connection.execute(
            "CREATE TABLE silver.games AS SELECT * FROM (VALUES ('a', 2024), ('b', 2025)) "
            "t(game_id, season)"
        )
        for table in (*ld.BRONZE_TABLES, ld.STINTS_TABLE):
            connection.execute(f"CREATE TABLE {table} AS SELECT game_id FROM silver.games")

        def stamp() -> str | None:
            return read_build_state(connection)[ld.STINTS_TABLE].code_fingerprint

        ld.record_builds(connection, [2024, 2025])
        current = stamp()
        connection.execute("UPDATE meta.build_state SET code_fingerprint = 'old'")
        ld.record_builds(connection, [])  # every season refused
        officials = read_build_state(connection)["bronze.nba_officials"].built_at
        ld.record_builds(connection, [2025])  # 2024 still has the old code's rows
        self.assertEqual(stamp(), "old")
        # its new rows still make the tables built from it stale
        self.assertGreater(read_build_state(connection)["bronze.nba_officials"].built_at, officials)
        ld.record_builds(connection, [2024, 2025])
        self.assertEqual(stamp(), current)
        built = read_build_state(connection)[ld.STINTS_TABLE].built_at
        ld.record_builds(connection, [2025])  # a routine load of the newest season
        self.assertGreater(read_build_state(connection)[ld.STINTS_TABLE].built_at, built)

    def test_an_empty_response_counts_against_the_season(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            self._save(root)
            empty = {"resultSets": [{"name": "HomeTeam", "headers": [], "rowSet": []}]}
            fd.write_payload(fd.raw_path(root, 2012, self.GAME, "rotation"), empty)
            self.assertEqual(fd.empty_files(root), [fd.raw_path(root, 2012, self.GAME, "rotation")])
            with self.assertRaises(ld.ReconciliationError):
                ld.load_season(self._connection(home_score=2), root, 2012)

    def test_a_summary_shell_with_no_game_is_empty_and_gives_no_game_row(self) -> None:
        shell: dict[str, Any] = {"meta": {}, "boxScoreSummary": {"gameId": None, "attendance": 0, "arena": None,
                                                 "officials": [], "homeTeam": None}}  # fmt: skip
        self.assertTrue(fd.is_empty("summary", shell))
        frames = gp.summary_frames(shell, self.GAME)
        self.assertTrue(frames["game"].empty)
        self.assertIn("attendance", frames["game"].columns)

    def test_stints_are_marked_reconciled(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            self._save(root)
            connection = self._connection(home_score=2)
            ld.load_season(connection, root, 2012)
            marked = connection.execute("SELECT bool_and(reconciled) FROM silver.stints").fetchone()
            self.assertEqual(marked, (True,))
            self.assertEqual(fd.empty_files(root), [])

    def test_a_neutral_site_game_with_the_other_team_as_home_reconciles(self) -> None:
        # 0062400001: the rotation's home team is the one silver.games lists as away
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            self._save(root)
            connection = self._connection(home_score=4, home_team=AWAY, away_score=2)
            self.assertEqual(ld.load_season(connection, root, 2012), 1)

    def test_a_season_that_does_not_reconcile_changes_nothing(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            self._save(root)
            connection = self._connection(home_score=50)
            with self.assertRaises(ld.ReconciliationError):
                ld.load_season(connection, root, 2012)
            tables = connection.execute(
                "SELECT count(*) FROM information_schema.tables WHERE table_schema = 'bronze'"
            ).fetchone()
            self.assertEqual(tables, (0,))


if __name__ == "__main__":
    unittest.main()
