"""Tests for the season-level dashboards: the fetcher (fake, no network) and the features."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from typing import Any
from unittest import mock

import numpy as np
import pandas as pd
import requests

from src.nba import fetch_season_detail as fs
from src.nba.fetch_game_detail import MAX_CONSECUTIVE_FAILURES
from src.research import season_detail_features as sf


def _at(frame: pd.DataFrame, key: object, column: str) -> Any:
    return frame[column].to_dict()[key]


class TestFetcher(unittest.TestCase):
    def test_jobs(self) -> None:
        names = [job.name for job in fs.jobs_for(2014)]
        self.assertEqual(len(names), 35)  # five dashboards and 30 rosters, no Synergy
        self.assertEqual(len(fs.jobs_for(2015)), 35 + 44)
        self.assertEqual(len(set(names)), len(names))

    def test_only_rosters_and_refetch_reach_the_fetch(self) -> None:
        calls: list[tuple[list[str], bool]] = []

        def fake(jobs: list[fs.Job], root: Path, refetch: bool = False) -> tuple[int, int, bool]:
            calls.append(([job.name for job in jobs], refetch))
            return 0, 0, False

        with mock.patch.object(fs, "fetch_jobs", fake):  # no network
            fs.main(["--seasons", "2014", "--only", "roster", "--refetch"])
        names, refetch = calls[0]
        self.assertEqual(len(names), 30)
        self.assertTrue(all(name.startswith("roster_") for name in names))
        self.assertTrue(refetch)

    def test_saves_skips_and_stops(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            jobs = fs.jobs_for(2014)[:3]
            saved, failed, stopped = fs.fetch_jobs(jobs, root, lambda job: {"name": job.name},
                                                   sleep=lambda _s: None)  # fmt: skip
            self.assertEqual((saved, failed, stopped), (3, 0, False))
            self.assertEqual(
                fs.fetch_jobs(jobs, root, lambda job: {}, sleep=lambda _s: None), (0, 0, False)
            )
            refetched = fs.fetch_jobs(jobs[:1], root, lambda job: {"again": 1},
                                      sleep=lambda _s: None, refetch=True)  # fmt: skip
            self.assertEqual(refetched, (1, 0, False))

            def failing(job: fs.Job) -> object:
                raise requests.ConnectionError("blocked")

            out = fs.fetch_jobs(fs.jobs_for(2015), root, failing, sleep=lambda _s: None)
            self.assertEqual(out, (0, MAX_CONSECUTIVE_FAILURES, True))


class TestParsing(unittest.TestCase):
    def test_result_frame(self) -> None:
        payload = {"resultSets": [{"name": "A", "headers": ["X"], "rowSet": [[1]]},
                                  {"name": "Coaches", "headers": ["Y"], "rowSet": [[2], [3]]}]}  # fmt: skip
        self.assertEqual(sf.result_frame(payload, "Coaches")["Y"].tolist(), [2, 3])
        self.assertEqual(sf.result_frame(payload)["X"].tolist(), [1])
        single = {"resultSet": {"name": "B", "headers": ["Z"], "rowSet": [[4]]}}
        self.assertEqual(sf.result_frame(single)["Z"].tolist(), [4])


class TestRimProtection(unittest.TestCase):
    def test_the_best_protector_out(self) -> None:
        rim = pd.DataFrame({"CLOSE_DEF_PERSON_ID": [1, 2, 3], "D_FGA": [400, 300, 50],
                            "PLUSMINUS": [-0.08, -0.02, -0.30]})  # fmt: skip
        scores = sf.rim_protector_scores(rim)
        self.assertEqual(list(scores.index), [1, 2])  # player 3 has too few attempts
        rows = pd.DataFrame({"game_id": ["a", "a", "b", "b", "c"], "team_id": [10, 10, 10, 10, 20],
                             "player_id": [1, 2, 1, 2, 9], "available": [0, 1, 1, 1, 1]})  # fmt: skip
        out = sf.protector_out(rows, scores).set_index("game_id")
        self.assertEqual(out["protector_out"].to_dict(), {"a": 1, "b": 0, "c": 0})


class TestCoaches(unittest.TestCase):
    def test_head_coaches_and_tenure(self) -> None:
        def roster(coach: str) -> dict[str, Any]:
            return {"resultSets": [{"name": "Coaches", "headers": ["COACH_ID", "COACH_NAME", "COACH_TYPE"],
                                    "rowSet": [[coach, coach.upper(), "Head Coach"],
                                               ["z", "Z", "Assistant Coach"]]}]}  # fmt: skip

        rosters = {(2012, 1): roster("a"), (2013, 1): roster("a"), (2014, 1): roster("b"),
                   (2016, 1): roster("b")}  # fmt: skip
        coaches = sf.head_coaches(rosters)
        self.assertEqual(coaches["coach_id"].tolist(), ["a", "a", "b", "b"])
        tenure = sf.coach_tenure(coaches)
        self.assertEqual(tenure["tenure"].tolist(), [0, 1, 0, 0])  # 2015 is missing: a new run
        self.assertEqual(tenure["new_coach"].tolist(), [1, 0, 1, 1])

    def test_coach_edge_reads_earlier_games(self) -> None:
        games = pd.DataFrame({"coach_id": "a", "game_id": ["1", "2", "3"],
                              "game_date": pd.date_range("2021-01-01", periods=3),
                              "won": [1, 1, 0], "expected": 0.5})  # fmt: skip
        self.assertEqual(sf.coach_edge(games, shrink=0.0).tolist()[1:], [0.5, 0.5])
        self.assertEqual(float(sf.coach_edge(games, shrink=2.0).iloc[0]), 0.0)

    def test_rotation_habits(self) -> None:
        minutes = [[40, 38, 36, 34, 30, 20, 12, 10, 8], [48, 48, 48, 48, 48, 0, 0, 0, 0]]
        rows = [{"coach_id": "a", "game_id": f"g{g}", "game_date": pd.Timestamp("2021-01-01") + pd.Timedelta(days=g),
                 "team_id": 1, "player_id": p, "minutes": float(m)}
                for g, game in enumerate(minutes) for p, m in enumerate(game)]  # fmt: skip
        habits = sf.rotation_habits(pd.DataFrame(rows)).set_index("game_id")
        self.assertEqual(float(_at(habits, "g0", "depth")), 8.0)
        self.assertTrue(np.isnan(_at(habits, "g0", "depth_before")))
        self.assertEqual(float(_at(habits, "g1", "depth_before")), 8.0)
        self.assertAlmostEqual(float(_at(habits, "g1", "top5_share")), 1.0)


class TestPriors(unittest.TestCase):
    def test_per36_and_translation(self) -> None:
        logs = pd.DataFrame({"PLAYER_ID": [1, 1, 2], "MIN": [30, 42, 0], "PTS": [20, 16, 0],
                             "REB": [5, 7, 0], "AST": [2, 4, 0]})  # fmt: skip
        rates = sf.per36(logs).set_index("PLAYER_ID")
        self.assertAlmostEqual(float(_at(rates, 1, "PTS_per36")), 18.0)
        self.assertTrue(np.isnan(_at(rates, 2, "PTS_per36")))
        gleague = pd.DataFrame(
            {"PLAYER_ID": [1, 2], "PTS_per36": [20.0, 30.0], "minutes": [500.0, 500.0]}
        )
        nba = pd.DataFrame(
            {"PLAYER_ID": [1, 2], "PTS_per36": [12.0, 18.0], "minutes": [400.0, 400.0]}
        )
        self.assertAlmostEqual(sf.translation_factor(gleague, nba, "PTS"), 0.6)

    def test_combine_and_play_types(self) -> None:
        anthro = pd.DataFrame({"PLAYER_ID": [1], "HEIGHT_WO_SHOES": [78.0], "WINGSPAN": [84.5],
                               "STANDING_REACH": [106.0]})  # fmt: skip
        self.assertEqual(float(sf.combine_profile(anthro)["wingspan_plus"].iloc[0]), 6.5)
        mix = pd.Series({"Isolation": 0.5, "Spotup": 0.5})
        opponent = pd.Series({"Isolation": 1.0, "Spotup": 1.1})
        league = pd.Series({"Isolation": 0.9, "Spotup": 1.0})
        self.assertAlmostEqual(sf.playtype_matchup(mix, opponent, league), 0.1)


if __name__ == "__main__":
    unittest.main()
