"""Tests for src.research.injury_features (designations, availability, injury types, illness)."""

from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from src.research import injury_features as inj

TIP = pd.Timestamp("2025-01-16 00:00", tz="UTC")


def _report(as_of: str, rows: list[tuple[int, int | None, str, str]]) -> pd.DataFrame:
    """Report rows (team, player, status, reason) for the NYK@PHI game, published at ``as_of``."""
    return pd.DataFrame(
        {"as_of_utc": pd.Timestamp(as_of, tz="UTC"), "tipoff_utc": TIP, "game_date": "01/15/2025",
         "matchup": "NYK@PHI", "team_id": [r[0] for r in rows],
         "player_id": pd.array([r[1] for r in rows], dtype="Int64"),
         "status": [r[2] for r in rows], "reason": [r[3] for r in rows]}
    )  # fmt: skip


class TestLatest(unittest.TestCase):
    def test_the_latest_report_before_the_cut_off_decides(self) -> None:
        reports = pd.concat([
            _report("2025-01-15 17:30", [(1, 10, "Questionable", "Injury/Illness - Left Ankle; Sprain"),
                                         (1, 11, "Out", "Rest"), (2, 20, "Out", "G League - Two-Way")]),
            _report("2025-01-15 22:30", [(1, 10, "Out", "Injury/Illness - Left Ankle; Sprain"),
                                         (2, None, inj.NOT_SUBMITTED, "")]),
            _report("2025-01-15 23:30", [(1, 10, "Available", "")]),  # after tip - 1 h
        ])  # fmt: skip
        latest = inj.latest_before(reports).set_index("player_id")
        self.assertEqual(latest["status"].to_dict(), {10: "Out", 20: "Out"})  # 11 was dropped
        self.assertEqual(latest.loc[20, "as_of_utc"], pd.Timestamp("2025-01-15 17:30", tz="UTC"))

    def test_a_team_missing_from_the_latest_report_has_nobody_listed(self) -> None:
        reports = pd.concat([_report("2025-01-15 17:30", [(1, 10, "Out", ""), (2, 20, "Out", "")]),
                             _report("2025-01-15 21:30", [(1, 10, "Out", "")])])  # fmt: skip
        self.assertEqual(inj.latest_before(reports)["player_id"].tolist(), [10])


class TestRates(unittest.TestCase):
    def _rows(self) -> tuple[pd.DataFrame, pd.DataFrame]:
        appearances = pd.DataFrame(
            {"game_date": pd.to_datetime(["2025-01-15"] * 4 + ["2025-02-01"]),
             "team_id": 1, "player_id": [10, 11, 12, 13, 10], "appeared": [0, 1, 1, 1, 1]}
        )  # fmt: skip
        latest = pd.DataFrame(
            {"game_date": pd.to_datetime(["2025-01-15", "2025-01-15", "2025-02-01"]),
             "team_id": 1, "player_id": [10, 11, 10],
             "status": ["Out", "Questionable", "Questionable"], "reason": ""}
        )  # fmt: skip
        return appearances, latest

    def test_rates_use_earlier_games_and_shrink(self) -> None:
        appearances, latest = self._rows()
        rates = inj.designation_rates(appearances, latest, "2025-02-01", shrink=0.0)
        self.assertEqual(rates.to_dict(), {inj.NOT_LISTED: 1.0, "Out": 0.0, "Questionable": 1.0})
        shrunk = inj.designation_rates(appearances, latest, "2025-02-01", shrink=4.0)
        self.assertAlmostEqual(float(shrunk["Out"]), 4 * 0.75 / 5)

    def test_expected_availability_and_flattery(self) -> None:
        appearances, latest = self._rows()
        rates = pd.Series({inj.NOT_LISTED: 0.98, "Out": 0.02, "Questionable": 0.6})
        expected = inj.expected_availability(appearances, latest, rates)
        self.assertEqual(expected["p_plays"].tolist(), [0.02, 0.6, 0.98, 0.98, 0.6])
        summary = inj.flattery(expected)
        self.assertEqual(float(summary["share_surprised"]), 0.0)
        self.assertGreater(float(summary["brier"]), 0.0)
        unseen = inj.expected_availability(appearances, latest.assign(status="Doubtful"), rates)
        self.assertEqual(unseen["p_plays"].iloc[0], 0.98)


class TestInjuryTypes(unittest.TestCase):
    def test_classes(self) -> None:
        cases = {"Injury/Illness - Left Ankle; Sprain": "ankle", "Injury/Illness - Illness": "illness",
                 "G League - Two-Way": "g_league", "Health and Safety Protocols": "protocols",
                 "Injury/Illness - Right Hamstring; Strain": "hamstring", "Rest": "rest",
                 "Injury/Illness - Left Foot; Plantar Fasciitis": "foot", "": "other"}  # fmt: skip
        self.assertEqual({r: inj.injury_class(r) for r in cases}, cases)

    def test_spells_and_return_effects(self) -> None:
        dates = pd.date_range("2025-01-01", periods=10)
        appeared = [1, 1, 1, 0, 0, 1, 1, 1, 1, 1]
        statuses = pd.DataFrame({"player_id": 7, "game_date": dates, "appeared": appeared,
                                 "reason": ["", "", "", "Left Knee; Sprain", "Left Knee; Sprain",
                                            "", "", "", "", ""]})  # fmt: skip
        spells = inj.absence_spells(statuses)
        self.assertEqual(spells[["games", "injury_class"]].values.tolist(), [[2, "knee"]])
        self.assertEqual(spells["return_date"].iloc[0], dates[5])
        played = statuses[statuses["appeared"] == 1]
        performance = played.assign(rating=np.where(played["game_date"] < dates[5], 20.0, 14.0))
        effect = inj.return_effects(spells, performance, "2025-02-01", shrink=0.0)
        self.assertEqual(effect.to_dict(), {"knee": -6.0})
        self.assertTrue(inj.return_effects(spells, performance, "2025-01-05").empty)

    def test_illness_clusters(self) -> None:
        latest = pd.DataFrame({"game_date": "d", "team_id": [1, 1, 2],
                               "reason": ["Injury/Illness - Illness", "Injury/Illness - Illness",
                                          "Injury/Illness - Illness"]})  # fmt: skip
        out = inj.illness_clusters(latest).set_index("team_id")
        self.assertEqual(out["illness_cluster"].to_dict(), {1: 1, 2: 0})


if __name__ == "__main__":
    unittest.main()
