"""Tests for src.research.game_detail_features (shots, officials, attendance, halves, starters)."""

from __future__ import annotations

import unittest
from typing import Any

import numpy as np
import pandas as pd

from src.research import game_detail_features as gf


def _at(frame: pd.DataFrame, key: object, column: str) -> Any:
    return frame[column].to_dict()[key]


def _shots() -> pd.DataFrame:
    """Team 1 shoots at the rim (made) and a corner three (missed); team 2 a long two (made)."""
    return pd.DataFrame(
        {"game_id": "g", "team_id": [1, 1, 2, 0], "is_field_goal": [1, 1, 1, 0],
         "shot_value": [2, 3, 2, 0], "shot_distance": [1, 23, 18, 0], "x": [3, 230, 40, 0],
         "y": [5, 10, 150, 0],
         "shot_made": [1, 0, 1, 0]}
    )  # fmt: skip


class TestShots(unittest.TestCase):
    def test_zones(self) -> None:
        zones = gf.shot_zone(_shots().head(3)).tolist()
        self.assertEqual(zones, ["rim", "corner_three", "long_mid"])

    def test_a_shot_without_a_location_has_no_zone(self) -> None:
        shots = _shots().head(4)
        shots["shot_value"] = [2, 3, 2, 3]
        shots["shot_distance"] = [1, 0, 18, 0]
        shots["x"] = [3, 0, 40, 229]
        shots["y"] = [5, 0, 150, 0]
        zones = gf.shot_zone(shots)
        self.assertEqual(zones.tolist()[0::2], ["rim", "long_mid"])
        self.assertTrue(pd.isna(zones.iloc[1]))  # x, y and distance all 0
        self.assertEqual(zones.iloc[3], "corner_three")  # distance 0 but a real corner x
        counts = gf.zone_profile(shots.assign(is_field_goal=1)).set_index("team_id")
        self.assertEqual(int(_at(counts, 1, "rim_fga")), 1)
        self.assertEqual(int(_at(counts, 1, "corner_three_fga")), 0)  # the unlocated three is out

    def test_profiles_for_offence_and_defence(self) -> None:
        offence = gf.zone_profile(_shots()).set_index("team_id")
        self.assertEqual(int(_at(offence, 1, "rim_fga")), 1)
        self.assertAlmostEqual(float(_at(offence, 1, "corner_three_share")), 0.5)
        defence = gf.zone_profile(_shots(), "defence_id").set_index("team_id")
        self.assertEqual(int(_at(defence, 2, "rim_fga")), 1)  # team 2 allowed team 1's shots
        self.assertEqual(int(_at(defence, 1, "long_mid_fgm")), 1)

    def test_values_expected_efg_and_long_misses(self) -> None:
        profile = gf.zone_profile(_shots())
        values = gf.league_zone_values(profile)
        self.assertEqual(float(values["rim"]), 1.0)
        self.assertEqual(float(values["corner_three"]), 0.0)
        xefg = gf.expected_efg(profile, values).tolist()
        self.assertAlmostEqual(xefg[0], 0.5)  # half at the rim (1.0), half corner threes (0.0)
        self.assertEqual(gf.long_miss_rate(profile).tolist(), [0.5, 0.0])

    def test_zone_matchup(self) -> None:
        share = pd.Series({"rim": 0.5, "corner_three": 0.5})
        allowed = pd.Series({z: 0.5 for z in gf.ZONES})
        league = pd.Series({z: 0.4 for z in gf.ZONES})
        self.assertAlmostEqual(gf.zone_matchup(share, allowed, league), 0.1)


class TestOfficials(unittest.TestCase):
    def _history(self) -> pd.DataFrame:
        dates = pd.date_range("2020-01-01", periods=40)
        return pd.DataFrame(
            {"game_id": np.repeat([f"g{i}" for i in range(20)], 2),
             "game_date": np.repeat(dates[:20], 2), "official_id": [7, 8] * 20,
             "home_win": np.repeat([1] * 20, 2), "expected": 0.6,
             "fouls": [44.0, 40.0] * 20, "possessions": [100.0, 98.0] * 20}
        )  # fmt: skip

    def test_tendencies_are_shrunk_and_use_earlier_games(self) -> None:
        history = self._history()
        table = gf.official_tendencies(history, "2020-01-11", shrink=10.0).set_index("official_id")
        self.assertEqual(int(_at(table, 7, "games")), 10)
        self.assertAlmostEqual(float(_at(table, 7, "home_edge")), 10 * 0.4 / 20)
        self.assertAlmostEqual(float(_at(table, 7, "fouls_above")), 10 * 2.0 / 20)
        later = history.assign(home_win=np.where(history["game_date"] >= "2020-01-11", 0, 1))
        again = gf.official_tendencies(later, "2020-01-11", shrink=10.0).set_index("official_id")
        self.assertEqual(float(_at(table, 7, "home_edge")), float(_at(again, 7, "home_edge")))

    def test_crew_means_and_unknown_officials(self) -> None:
        tendencies = pd.DataFrame({"official_id": [7], "home_edge": [0.02], "fouls_above": [2.0],
                                   "pace_above": [1.0]})  # fmt: skip
        crews = pd.DataFrame({"game_id": "x", "official_id": [7, 99]})
        out = gf.crew_features(crews, tendencies).iloc[0]
        self.assertAlmostEqual(float(out["crew_home_edge"]), 0.01)
        self.assertAlmostEqual(float(out["crew_fouls_above"]), 1.0)

    def test_scalings(self) -> None:
        self.assertAlmostEqual(gf.foul_trouble_risk(0.1, 0.3, 0.25, 2.0, 40.0), 0.1 * 1.2 * 1.05)
        self.assertAlmostEqual(gf.free_throw_drawing(0.3, 22.0, 20.0, 0.0, 40.0), 0.33)
        self.assertAlmostEqual(gf.projected_possessions(102.0, 98.0, 100.0, 0.5), 100.46)


class TestArenasAndGames(unittest.TestCase):
    def test_attendance_share_uses_earlier_games(self) -> None:
        summary = pd.DataFrame(
            {"game_id": ["a", "b", "c"], "game_date": pd.date_range("2021-01-01", periods=3),
             "arena_id": 1, "attendance": [18000.0, 9000.0, 20000.0]}
        )  # fmt: skip
        share = gf.attendance_share(summary).tolist()
        self.assertTrue(np.isnan(share[0]))
        self.assertEqual(share[1:], [0.5, 20000 / 18000])

    def test_arena_edge_reads_earlier_games(self) -> None:
        games = pd.DataFrame(
            {"game_id": ["a", "b", "c"], "game_date": pd.date_range("2021-01-01", periods=3),
             "arena_id": 1, "home_win": [1, 1, 0], "expected": 0.5}
        )  # fmt: skip
        edge = gf.arena_home_edge(games, shrink=0.0).tolist()
        self.assertEqual(edge[0], 0.0)
        self.assertEqual(edge[1:], [0.5, 0.5])

    def test_tv_halves_and_starts(self) -> None:
        self.assertEqual(
            gf.national_tv(pd.DataFrame({"national_tv": ["TNT", "", None]})).tolist(), [1, 0, 0]
        )
        periods = pd.DataFrame({"game_id": "g", "team_id": [1] * 5 + [2] * 5, "period": [1, 2, 3, 4, 5] * 2,
                                "points": [30, 20, 25, 25, 10, 25, 20, 30, 25, 5]})  # fmt: skip
        halves = gf.half_margins(periods).set_index("team_id")
        self.assertEqual(int(_at(halves, 1, "first_half_margin")), 5)
        self.assertEqual(int(_at(halves, 1, "second_half_margin")), 0)
        appearances = pd.DataFrame({"player_id": 1, "game_id": ["a", "b", "c"],
                                    "game_date": pd.date_range("2021-01-01", periods=3)})  # fmt: skip
        starters = pd.DataFrame({"game_id": ["a", "c"], "player_id": 1})
        share = gf.start_share(appearances, starters).tolist()
        self.assertTrue(np.isnan(share[0]))
        self.assertEqual(share[1:], [1.0, 0.5])  # tonight's start never counts


if __name__ == "__main__":
    unittest.main()
