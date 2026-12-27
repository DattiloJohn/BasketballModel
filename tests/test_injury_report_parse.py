"""Tests for src.nba.injury_report_parse on lines taken from real reports (PDF text, trimmed)."""

from __future__ import annotations

import tempfile
import unittest
from datetime import UTC, datetime, timedelta
from pathlib import Path

import duckdb
import pandas as pd

from src.nba import injury_report_parse as ip
from src.nba import load_injury_reports as li

# 2025-01-15 _05PM: a wrapped reason, both teams of a game, and a page break inside Boston's rows.
REPORT_2025 = """Injury Report: 01/15/25 05:30 PM
Game Date Game Time Matchup Team Player Name Current Status Reason
01/15/2025 07:00 (ET) NYK@PHI New York Knicks Brunson, Jalen Probable Injury/Illness - Right Shoulder;
Soreness
McCullar Jr., Kevin Out G League - Two-Way
Towns, Karl-Anthony Doubtful Injury/Illness - Right Thumb;
Sprained
Philadelphia 76ers Embiid, Joel Out Injury/Illness - Left Foot; Sprain
07:30 (ET) BOS@TOR Boston Celtics Davison, JD Out G League - Two-Way
Page 1 of 10
Injury Report: 01/15/25 05:30 PM
Peterson, Drew Out G League - Two-Way
Toronto Raptors Quickley, Immanuel Out Injury/Illness - Left Hip; Strain
Page 2 of 10""".splitlines()

# 2021-03-15 _05PM: teams not yet submitted, one with its own time and matchup; the Clippers.
REPORT_2021 = """Injury Report: 03/15/21 05:30 PM
Game Date Game Time Matchup Team Player Name Current Status Reason
03/15/2021 07:00 (ET) MIL@WAS Washington Wizards Bertans, Davis Questionable Injury/Illness - Right Calf; Right calf tightness
Utah Jazz NOT YET SUBMITTED
08:00 (ET) ATL@HOU Atlanta Hawks NOT YET SUBMITTED
LAC@SAS LA Clippers Beverley, Patrick Out Injury/Illness - Right Knee; Soreness""".splitlines()  # noqa: E501


class TestParse(unittest.TestCase):
    def test_rows_carry_cells_across_lines_and_pages(self) -> None:
        rows = ip.parse_lines(REPORT_2025)
        self.assertEqual(len(rows), 7)
        self.assertEqual(
            rows["player"].tolist(),
            ["Jalen Brunson", "Kevin McCullar Jr.", "Karl-Anthony Towns", "Joel Embiid",
             "JD Davison", "Drew Peterson", "Immanuel Quickley"],
        )  # fmt: skip
        self.assertEqual(rows["reason"].iloc[0], "Injury/Illness - Right Shoulder; Soreness")
        self.assertEqual(rows["reason"].iloc[2], "Injury/Illness - Right Thumb; Sprained")
        self.assertEqual(rows["side"].tolist(), ["away"] * 3 + ["home", "away", "away", "home"])
        peterson = rows.iloc[5]
        self.assertEqual((peterson["team"], peterson["matchup"]), ("Boston Celtics", "BOS@TOR"))
        self.assertEqual(peterson["tipoff_utc"], datetime(2025, 1, 16, 0, 30, tzinfo=UTC))
        self.assertEqual(rows["player_key"].iloc[1], "kevin mccullar")

    def test_as_of_comes_from_the_header(self) -> None:
        rows = ip.parse_lines(REPORT_2025)
        self.assertEqual(rows["as_of_utc"].iloc[0], datetime(2025, 1, 15, 22, 30, tzinfo=UTC))
        with self.assertRaises(ip.ReportFormatError):
            ip.parse_lines(["Page 1 of 1"])

    def test_teams_not_yet_submitted(self) -> None:
        rows = ip.parse_lines(REPORT_2021)
        self.assertEqual(rows["status"].tolist(),
                         ["Questionable", ip.NOT_SUBMITTED, ip.NOT_SUBMITTED, "Out"])  # fmt: skip
        utah = rows.iloc[1]
        self.assertEqual((utah["team_id"], utah["side"]), (1610612762, None))  # not MIL@WAS
        hawks = rows.iloc[2]
        self.assertEqual((hawks["matchup"], hawks["side"]), ("ATL@HOU", "away"))
        self.assertEqual(rows.iloc[3]["team_id"], 1610612746)
        self.assertEqual(rows.iloc[3]["tipoff_utc"], datetime(2021, 3, 16, 0, 0, tzinfo=UTC))

    def test_the_all_star_game_is_dropped(self) -> None:
        lines = ["Injury Report: 03/06/21 01:30 PM",
                 "03/07/2021 08:00 (ET) UNK@UNK Non-NBA Team NOT YET SUBMITTED",
                 "NOT YET SUBMITTED", "Page 1 of 1"]  # fmt: skip
        self.assertEqual(len(ip.parse_lines(lines)), 0)
        self.assertEqual(len(ip.parse_lines([*lines, *REPORT_2021[2:]])), 4)

    def test_noon_and_names(self) -> None:
        self.assertEqual(ip.tipoff("12/25/2024", "12:00"), datetime(2024, 12, 25, 17, tzinfo=UTC))
        self.assertEqual(ip.first_name_first("Walker IV, Lonnie"), "Lonnie Walker IV")


def _words(*rows: tuple[float, float, str]) -> list[ip.Word]:
    """Words from (top, x0, text); one per space-separated piece, 6 points apart."""
    words = []
    for top, x0, text in rows:
        for i, piece in enumerate(text.split()):
            words.append({"text": piece, "x0": x0 + 6 * i, "top": top})
    return words


# A page as pdfplumber reads it: Prince's reason wraps and is centred on his row, so its first line
# sits 7 points above his name; the next page has no headings.
HEADINGS = _words((70, 23, "Game Date"), (70, 119, "Game Time"), (70, 200, "Matchup"),
                  (70, 264, "Team"), (70, 425, "Player Name"), (70, 586, "Current Status"),
                  (70, 667, "Reason"))  # fmt: skip
PAGE = [*_words((45, 23, "Injury Report: 11/24/26 07:00 PM")), *HEADINGS,
        *_words((100, 23, "11/24/2026"), (100, 119, "07:00 (ET)"), (100, 200, "DET@ORL"),
                (100, 264, "Detroit Pistons"), (100, 426, "Onyenso, Ugonna"), (100, 587, "Out"),
                (100, 667, "G League - Two-Way"), (122, 667, "Injury/Illness - Right Knee"),
                (129, 426, "Prince, Taurean"), (129, 587, "Out"), (136, 667, "Arthroscopy"),
                (580, 700, "Page 1 of 2"))]  # fmt: skip


class TestLayout(unittest.TestCase):
    def test_a_wrapped_reason_joins_its_row_in_order(self) -> None:
        starts = ip.column_starts(PAGE)
        self.assertEqual(len(starts), 7)
        lines = ip.layout_lines(PAGE, starts)
        self.assertEqual(lines, [
            "Injury Report: 11/24/26 07:00 PM",
            "Game Date Game Time Matchup Team Player Name Current Status Reason",
            "11/24/2026 07:00 (ET) DET@ORL Detroit Pistons Onyenso, Ugonna Out G League - Two-Way",
            "Prince, Taurean Out Injury/Illness - Right Knee Arthroscopy",
            "Page 1 of 2",
        ])  # fmt: skip
        rows = ip.parse_lines(lines)
        self.assertEqual(rows["reason"].tolist(),
                         ["G League - Two-Way", "Injury/Illness - Right Knee Arthroscopy"])  # fmt: skip

    def test_a_three_line_reason_and_a_close_footer(self) -> None:
        # Haliburton's row 22 points above Smith's; Smith's reason spans 14 above to 14 below; the
        # page number sits 18 points under Smith's row and stays a line of its own.
        page = [*HEADINGS, *_words(
            (100, 264, "Indiana Pacers"), (100, 426, "Haliburton, Tyrese"),
            (100, 587, "Questionable"), (100, 667, "Injury/Illness - Right Knee; Bruise"),
            (122, 667, "Injury/Illness - Left Knee, Heel; Left"), (136, 426, "Smith, Jalen"),
            (136, 587, "Out"), (136, 667, "Knee Bone Bruise, Left"), (150, 667, "Heel Contusion"),
            (154, 400, "Page 6 of 6"))]  # fmt: skip
        lines = ip.layout_lines(page, ip.column_starts(PAGE))
        self.assertEqual(lines[-3:], [
            "Indiana Pacers Haliburton, Tyrese Questionable Injury/Illness - Right Knee; Bruise",
            "Smith, Jalen Out Injury/Illness - Left Knee, Heel; Left Knee Bone Bruise, Left Heel "
            "Contusion",
            "Page 6 of 6",
        ])  # fmt: skip

    def test_a_page_without_headings_uses_the_first_pages_columns(self) -> None:
        page2 = _words((45, 23, "Injury Report: 11/24/26 07:00 PM"), (80, 667, "Sprain"),
                       (95, 667, "Injury/Illness - Left Knee"), (102, 264, "Orlando Magic"),
                       (102, 426, "Banchero, Paolo"), (102, 587, "Questionable"),
                       (109, 667, "Soreness"))  # fmt: skip
        self.assertEqual(ip.column_starts(page2), [])
        self.assertEqual(ip.layout_lines(page2, ip.column_starts(PAGE)), [
            "Injury Report: 11/24/26 07:00 PM", "Sprain",
            "Orlando Magic Banchero, Paolo Questionable Injury/Illness - Left Knee Soreness",
        ])  # fmt: skip
        # with no columns at all the page reads top to bottom
        self.assertEqual(ip.layout_lines(page2, [])[2], "Injury/Illness - Left Knee")


class TestLoad(unittest.TestCase):
    def test_file_date_must_match_its_header(self) -> None:
        rows = li.parse_file(Path("2025-01-15_17.pdf"), lambda _p: REPORT_2025)
        self.assertEqual(set(rows["file"]), {"2025-01-15_17.pdf"})
        with self.assertRaises(li.ReportFileError):
            li.parse_file(Path("2025-01-16_17.pdf"), lambda _p: REPORT_2025)

    def test_players_matched_by_team_then_league(self) -> None:
        rows = ip.parse_lines(REPORT_2021)
        players = pd.DataFrame({"player_id": [1, 2, 3], "player_name": ["Davis Bertans",
                                "Patrick Beverley", "Patrick Beverley"],
                                "last_team_id": [1610612764, 1610612746, 1610612750]})  # fmt: skip
        out = li.with_player_ids(rows, players)
        self.assertEqual(out["player_id"].tolist(), [1, pd.NA, pd.NA, 2])
        self.assertEqual(out["match_method"].tolist(), ["team", "none", "none", "team"])

    def test_players_of_the_two_seasons_before_are_candidates(self) -> None:
        connection = duckdb.connect()
        connection.execute("CREATE SCHEMA bronze")
        connection.execute(  # hurt all of 2024-25: his last game was in 2022-23
            "CREATE TABLE bronze.nba_player_game_log AS SELECT * FROM (VALUES "
            "(1, 'Klay Thompson', 1610612744, DATE '2023-04-09', 2022), "
            "(2, 'Old Timer', 1610612744, DATE '2022-04-10', 2021), "
            "(3, 'Steph Curry', 1610612744, DATE '2025-01-10', 2024)) "
            "AS t(player_id, player_name, team_id, game_date, season)"
        )
        connection.execute(  # a rookie hurt all season: on a roster, in no box score
            "CREATE TABLE bronze.nba_team_rosters AS SELECT * FROM (VALUES "
            "(2024, 1610612760, 4, 'Chet Holmgren'), (2024, 1610612744, 3, 'Steph Curry'), "
            "(2020, 1610612744, 5, 'Too Long Ago')) AS t(season, team_id, player_id, player_name)"
        )
        players = connection.execute(li.PLAYERS_SQL, [2024]).df()
        self.assertEqual(players["player_id"].tolist(), [1, 3, 4])
        self.assertEqual(players["last_team_id"].tolist(), [1610612744] * 2 + [1610612760])

    def test_parse_then_load(self) -> None:
        connection = duckdb.connect()
        connection.execute("CREATE SCHEMA bronze")
        connection.execute(
            "CREATE TABLE bronze.nba_player_game_log AS SELECT 1 AS player_id, "
            "'Joel Embiid' AS player_name, 1610612755 AS team_id, DATE '2025-01-10' AS game_date, "
            "2024 AS season"
        )
        connection.execute(
            "CREATE TABLE bronze.nba_team_rosters AS SELECT 2024 AS season, 1610612755 AS team_id, "
            "1 AS player_id, 'Joel Embiid' AS player_name"
        )
        connection.execute(  # the schedule says NYK@PHI tipped at 7:30, not the printed 7:00
            "CREATE TABLE bronze.nba_schedule AS SELECT DATE '2025-01-15' AS game_date_est, "
            "'NYK' AS away_team, 'PHI' AS home_team, TIMESTAMP '2025-01-16 00:30' AS tipoff_utc"
        )
        with tempfile.TemporaryDirectory() as folder:
            season = Path(folder) / "2024"
            season.mkdir()
            (season / "2025-01-15_17.pdf").write_bytes(b"%PDF")
            (season / "2025-01-16_17.pdf").write_bytes(b"%PDF")  # dated unlike its header
            self.assertEqual(li.parse_season(season, lambda _p: REPORT_2025), 1)
            self.assertIn("2025-01-16_17.pdf", (season / li.FAILURES).read_text())
            with self.assertRaises(li.ReportFileError):  # one of two files failed
                li.load(connection, Path(folder))
            (season / li.FAILURES).write_text("")
            self.assertEqual(li.load(connection, Path(folder)), 7)
        rows = connection.execute(
            "SELECT player_id, season, tipoff_utc, report_tipoff_utc FROM bronze.nba_injury_reports "
            "WHERE player = 'Joel Embiid'"
        ).fetchall()
        self.assertEqual(rows[0][:2], (1, 2024))
        self.assertEqual(rows[0][2] - rows[0][3], timedelta(minutes=30))


class TestParseNewOnly(unittest.TestCase):
    def test_only_new_and_failed_files_are_read_and_the_result_equals_a_full_parse(self) -> None:
        read: list[str] = []

        def reader(path: Path) -> list[str]:
            read.append(path.name)
            if path.stat().st_size == 0:
                raise ValueError("cut")
            return REPORT_2025

        with tempfile.TemporaryDirectory() as folder:
            season = Path(folder)
            (season / "2025-01-15_16.pdf").write_bytes(b"x")
            (season / "2025-01-15_17.pdf").touch()
            self.assertEqual(li.parse_season(season, reader, new_only=True), 1)
            self.assertIn("2025-01-15_17.pdf", (season / li.FAILURES).read_text())
            read.clear()
            (season / "2025-01-15_17.pdf").write_bytes(b"x")
            (season / "2025-01-15_18.pdf").write_bytes(b"x")
            self.assertEqual(li.parse_season(season, reader, new_only=True), 2)
            self.assertEqual(read, ["2025-01-15_17.pdf", "2025-01-15_18.pdf"])
            self.assertEqual((season / li.FAILURES).read_text(), "")
            added = pd.read_parquet(season / li.PARSED)
            self.assertEqual(li.parse_season(season, reader, new_only=True), 0)
            pd.testing.assert_frame_equal(pd.read_parquet(season / li.PARSED), added)
            self.assertEqual(li.parse_season(season, reader), 3)
            pd.testing.assert_frame_equal(pd.read_parquet(season / li.PARSED), added)


class TestBuildRecord(unittest.TestCase):
    def test_the_record_names_every_table_and_module_the_load_reads(self) -> None:
        self.assertIn("bronze.nba_schedule", li.BUILD.depends_on)
        self.assertIn("src/espn/injury_report.py", li.BUILD.sources)


if __name__ == "__main__":
    unittest.main()
