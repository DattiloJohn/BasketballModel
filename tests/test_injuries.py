"""Tests for the ESPN injury report: parsing, name matching, games covered and the availability link."""

from __future__ import annotations

import unittest
from datetime import UTC, date, datetime

import duckdb
import pandas as pd
from pydantic import ValidationError

from src.espn import fetch_injuries as fi
from src.espn import injury_report as ir
from tests.support import query_int


def _injury(
    name: str, status: str, comment: str, note: str, return_date: str | None = None
) -> dict[str, object]:
    return {
        "status": status,
        "date": note,
        "shortComment": comment,
        "athlete": {
            "displayName": name,
            "team": {"displayName": "Denver Nuggets", "abbreviation": "DEN"},
            "links": [
                {"href": f"https://www.espn.com/nba/player/_/id/{abs(hash(name)) % 10**6}/x"}
            ],
        },
        "details": {"returnDate": return_date} if return_date else {},
    }


PAYLOAD: dict[str, object] = {
    "timestamp": "2026-10-26T18:00:00Z",
    "status": "success",
    "injuries": [
        {
            "displayName": "Denver Nuggets",
            "injuries": [
                _injury(
                    "Nikola Jokić",
                    "Out",
                    "Jokic (knee) will miss two weeks.",
                    "2026-10-25T20:00Z",
                    "2026-11-03",
                ),
                _injury(
                    "Cameron Johnson",
                    "Day-To-Day",
                    "Johnson (ankle) is doubtful to play Monday against the Warriors.",
                    "2026-10-25T20:00Z",
                ),
                _injury(
                    "Aaron Gordon",
                    "Day-To-Day",
                    "Gordon (calf) is questionable for Monday's game.",
                    "2026-10-25T20:00Z",
                ),
                _injury(
                    "Peyton Watson",
                    "Day-To-Day",
                    "Watson (hip) was ruled out for Sunday's game against the Suns.",
                    "2026-10-25T20:00Z",
                ),
                _injury(
                    "Christian Braun",
                    "Day-To-Day",
                    "Braun (ankle) did not return to Sunday's game.",
                    "2026-10-25T20:00Z",
                ),
            ],
        }
    ],
}


class TestDesignation(unittest.TestCase):
    def test_designations_and_weekdays(self) -> None:
        self.assertEqual(
            fi.designation_for("is doubtful for Monday's game"), ("doubtful", "monday")
        )
        self.assertEqual(
            fi.designation_for("has been ruled out for Sunday's game"), ("out", "sunday")
        )
        self.assertEqual(fi.designation_for("listed as probable"), ("probable", None))
        self.assertEqual(fi.designation_for("did not return to Sunday's game"), (None, None))

    def test_a_designation_takes_the_weekday_it_is_about(self) -> None:
        expected = {
            "Smith sat out Sunday. He is questionable for Monday's game.": (
                "questionable",
                "monday",
            ),
            "Smith sat out Sunday, questionable for Monday's game.": ("questionable", "monday"),
            "Smith did not play Sunday. He is doubtful to play Monday.": ("doubtful", "monday"),
            "In Monday's game he is doubtful.": ("doubtful", "monday"),
            "Smith, ruled out Sunday, is questionable for Tuesday.": ("out", "sunday"),
            "Ruled out for Friday's game. He was questionable after Wednesday's win.": (
                "out",
                "friday",
            ),
        }
        for comment, designation in expected.items():
            with self.subTest(comment):
                self.assertEqual(fi.designation_for(comment), designation)

    def test_a_past_day_never_beats_the_coming_game(self) -> None:
        expected = {
            "For Monday's game, Smith is questionable after sitting out Saturday.": (
                "questionable", "monday"),
            "In Monday's game Smith is doubtful, and he could return Wednesday.": (
                "doubtful", "monday"),
            "Ahead of Friday's game, Smith is probable after practicing Thursday.": (
                "probable", "friday"),
            "Smith did not play Sunday and is questionable vs. Boston on Monday.": (
                "questionable", "monday"),
            "Smith (knee) did not play Sunday at 7 p.m. and is doubtful for Monday.": (
                "doubtful", "monday"),
            "Smith was held out Sunday and is questionable for Monday.": (
                "questionable", "monday"),
            "Smith has been ruled out Thursday for Friday's game.": ("out", "friday"),
            "Coach Lee said Saturday that Smith is probable for Sunday's game.": (
                "probable", "sunday"),
            "Smith did not play in Sunday's game and is questionable to play Monday.": (
                "questionable", "monday"),
            "Smith is questionable after missing practice for Monday's game.": (
                "questionable", "monday"),
            "Smith was held out Sunday.": ("out", "sunday"),
            "Smith is ruled out for Tuesday's game and is doubtful for Thursday.": (
                "out", "tuesday"),
            "Smith is probable for the 7:30 p.m. tip Friday. He was questionable Thursday.": (
                "probable", "friday"),
            "Smith was questionable Thursday but is probable to play Friday.": (
                "probable", "friday"),
            "Smith was questionable for Friday's game.": ("questionable", "friday"),
            "Smith was ruled out Friday.": ("out", "friday"),
        }  # fmt: skip
        for comment, designation in expected.items():
            with self.subTest(comment):
                self.assertEqual(fi.designation_for(comment), designation)

    def test_report_rows_and_types(self) -> None:
        frame = fi.fetch_report(lambda: PAYLOAD, now=datetime(2026, 10, 26, 18, tzinfo=UTC))
        self.assertEqual(len(frame), 5)
        jokic = frame[frame["player_name"] == "Nikola Jokić"].iloc[0]
        self.assertEqual(jokic["designation"], "out")
        self.assertEqual(jokic["return_date"], date(2026, 11, 3))
        self.assertTrue(frame["espn_athlete_id"].notna().all())

    def test_a_malformed_payload_is_refused(self) -> None:
        with self.assertRaises(ValidationError):
            fi.fetch_report(lambda: {"timestamp": "x", "injuries": [{"injuries": []}]})

    def test_a_snapshot_is_stored_once(self) -> None:
        connection = duckdb.connect()
        frame = fi.fetch_report(lambda: PAYLOAD, now=datetime(2026, 10, 26, 18, tzinfo=UTC))
        fi.load_into(connection, frame)
        fi.load_into(connection, frame)
        self.assertEqual(query_int(connection, f"SELECT count(*) FROM {fi.TABLE}"), 5)


class TestMatching(unittest.TestCase):
    def test_names_ignore_accents_punctuation_and_suffixes(self) -> None:
        self.assertEqual(ir.normalize_name("Nikola Jokić"), "nikola jokic")
        self.assertEqual(ir.normalize_name("Mikel Brown Jr."), "mikel brown")
        self.assertEqual(ir.normalize_name("Shai Gilgeous-Alexander"), "shai gilgeous alexander")

    def test_team_first_then_unique_league_name(self) -> None:
        players = pd.DataFrame(
            {
                "player_id": [1, 2, 3, 4],
                "player_name": ["Nikola Jokić", "Jalen Williams", "Jalen Williams", "Ben Simmons"],
                "last_team_id": [10, 20, 30, 40],
            }
        )
        report = pd.DataFrame(
            {
                "player_name": [
                    "Nikola Jokic",
                    "Jalen Williams",
                    "Jalen Williams",
                    "Ben Simmons",
                    "Rookie Guy",
                ],
                "espn_team": ["DEN", "OKC", "XXX", "SAC", "DEN"],
            }
        )
        teams = {"DEN": 10, "OKC": 20, "SAC": 50}
        matched = ir.match_players(report, players, teams)
        self.assertEqual(
            matched["match_method"].tolist(), ["team", "team", "unmatched", "league", "unmatched"]
        )
        self.assertEqual(matched["player_id"].iloc[1], 2)


def _team_games(*days: str) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "game_id": [f"g{day}" for day in days],
            "game_date": [date.fromisoformat(day) for day in days],
        }
    )


class TestCoveredGames(unittest.TestCase):
    games = _team_games("2026-10-26", "2026-10-28", "2026-11-03", "2026-11-05")
    monday_note = date(2026, 10, 26)

    def _entry(
        self,
        status: str,
        designation: str | None,
        weekday: str | None,
        return_date: date | None = None,
    ) -> dict[str, object]:
        return {
            "espn_status": status,
            "designation": designation,
            "designation_weekday": weekday,
            "note_day": self.monday_note,
            "return_date": return_date,
        }

    def test_out_covers_games_before_the_return_date(self) -> None:
        covered = ir.covered_games(self._entry("Out", "out", None, date(2026, 11, 3)), self.games)
        self.assertEqual([game for game, _ in covered], ["g2026-10-26", "g2026-10-28"])

    def test_out_without_a_return_date_covers_every_game(self) -> None:
        self.assertEqual(
            len(ir.covered_games(self._entry("Out", "out", None, None), self.games)), 4
        )

    def test_doubtful_covers_only_the_named_day(self) -> None:
        covered = ir.covered_games(self._entry("Day-To-Day", "doubtful", "monday"), self.games)
        self.assertEqual([game for game, _ in covered], ["g2026-10-26"])

    def test_a_note_about_a_game_already_played_covers_nothing(self) -> None:
        note = self._entry("Day-To-Day", "out", "sunday")
        note["note_day"] = date(2026, 10, 25)
        self.assertEqual(ir.covered_games(note, self.games), [])

    def test_questionable_and_probable_play(self) -> None:
        for designation in ("questionable", "probable", None):
            self.assertEqual(
                ir.covered_games(self._entry("Day-To-Day", designation, "monday"), self.games), []
            )

    def test_out_without_a_weekday_covers_the_next_game_if_it_is_soon(self) -> None:
        covered = ir.covered_games(self._entry("Day-To-Day", "out", None), self.games)
        self.assertEqual([game for game, _ in covered], ["g2026-10-26"])
        later = _team_games("2026-10-30")
        self.assertEqual(ir.covered_games(self._entry("Day-To-Day", "out", None), later), [])

    def test_weekday_target(self) -> None:
        self.assertEqual(ir.weekday_target(date(2026, 10, 26), "monday"), date(2026, 10, 26))
        self.assertEqual(ir.weekday_target(date(2026, 10, 26), "sunday"), date(2026, 10, 25))
        self.assertEqual(ir.weekday_target(date(2026, 10, 25), "monday"), date(2026, 10, 26))
        self.assertEqual(ir.weekday_target(date(2026, 10, 26), "thursday"), date(2026, 10, 29))

    def test_a_monday_update_about_sundays_game_covers_nothing(self) -> None:
        note = self._entry("Day-To-Day", "out", "sunday")
        games = _team_games("2026-10-28", "2026-11-01")
        self.assertEqual(ir.covered_games(note, games), [])


if __name__ == "__main__":
    unittest.main()
