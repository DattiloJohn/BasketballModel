"""Tests for the team-roster loader: saved ``CommonTeamRoster`` responses into bronze."""

from __future__ import annotations

import tempfile
import unittest
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path

import duckdb

from src.nba import load_team_rosters as lr
from src.nba.fetch_game_detail import write_payload
from src.nba.stats_api import TEAM_ID_RANGE

HEADERS = [
    "TeamID", "SEASON", "LeagueID", "PLAYER", "PLAYER_SLUG", "NUM", "POSITION", "HEIGHT",
    "WEIGHT", "BIRTH_DATE", "AGE", "EXP", "SCHOOL", "PLAYER_ID",
]  # fmt: skip


def _payload(team: int, players: Sequence[tuple[int | None, str]]) -> dict[str, object]:
    rows = [[team, "2022", "00", name, "", "7", "F-C", "7-1", "208", "", 21.0, "R", "Gonzaga", pid]
            for pid, name in players]  # fmt: skip
    return {"resultSets": [{"name": "CommonTeamRoster", "headers": HEADERS, "rowSet": rows},
                           {"name": "Coaches", "headers": ["TEAM_ID"], "rowSet": []}]}  # fmt: skip


def _save_season(root: Path, season: int, teams: int) -> None:
    for offset in range(teams):
        team = TEAM_ID_RANGE[0] + offset
        players = [(1631096, "Chet Holmgren")] if offset == 0 else [(team * 10, f"Player {offset}")]
        write_payload(root / str(season) / f"roster_{team}.json.gz", _payload(team, players))


class TestRosters(unittest.TestCase):
    def test_load_keeps_every_rostered_player(self) -> None:
        connection = duckdb.connect()
        connection.execute("CREATE SCHEMA bronze")
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            _save_season(root, 2022, 30)
            self.assertEqual(lr.load(connection, root), 30)
        row = connection.execute(
            "SELECT season, team_id, player_name, experience, school FROM bronze.nba_team_rosters "
            "WHERE player_id = 1631096"
        ).fetchone()
        self.assertEqual(row, (2022, TEAM_ID_RANGE[0], "Chet Holmgren", "R", "Gonzaga"))

    def test_a_season_short_of_30_rosters_fails_and_keeps_the_last_table(self) -> None:
        connection = duckdb.connect()
        connection.execute("CREATE SCHEMA bronze")
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            _save_season(root, 2022, 30)
            lr.load(connection, root)
            _save_season(root, 2023, 29)
            with self.assertRaises(lr.RosterError):
                lr.load(connection, root)
        count = connection.execute("SELECT count(*) FROM bronze.nba_team_rosters").fetchone()
        self.assertEqual(count, (30,))

    def test_a_player_without_an_id_fails(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            _save_season(root, 2022, 30)
            team = TEAM_ID_RANGE[0]
            write_payload(root / "2022" / f"roster_{team}.json.gz", _payload(team, [(None, "X")]))
            with self.assertRaises(lr.RosterError):
                lr.season_rosters(root / "2022")

    def test_an_empty_response_gives_no_rows(self) -> None:
        frame = lr.roster_frame({"resultSets": []}, 2022, TEAM_ID_RANGE[0], datetime.now(UTC))
        self.assertTrue(frame.empty)
        self.assertEqual(tuple(frame.columns), lr.COLUMNS)


if __name__ == "__main__":
    unittest.main()
