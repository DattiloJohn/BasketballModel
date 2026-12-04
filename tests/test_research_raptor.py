"""Tests for src.research.raptor on small synthetic CSVs."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from src.research import raptor as rp

HEADER = "player_name,player_id,season,poss,mp,raptor_offense,raptor_defense,raptor_total,war_total"


def _write(root: Path, name: str, rows: list[str]) -> None:
    (root / name).write_text("\n".join([HEADER, *rows]) + "\n")


class TestRaptor(unittest.TestCase):
    def test_load_prefers_modern_and_shifts_seasons(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            _write(root, rp.HISTORICAL, ["A,a01,2011,1,600,1,1,2,1", "A,a01,2015,1,600,9,9,9,9",
                                         "A,a01,2009,1,600,0,0,0,0"])  # fmt: skip
            _write(root, rp.MODERN, ["A,a01,2015,1,600,1,2,3,1"])
            frame = rp.load_raptor(root)
        self.assertEqual(frame["season"].tolist(), [2010, 2014])
        self.assertEqual(frame["raptor_total"].tolist(), [2.0, 3.0])

    def test_names_match_within_the_season_first(self) -> None:
        raptor = pd.DataFrame({"player_name": ["Nikola Jokić", "Tony Mitchell", "Nobody"],
                               "season": [2020, 2013, 2020]})  # fmt: skip
        players = pd.DataFrame({"player_id": [1, 2, 3], "player_name": ["Nikola Jokic",
                                "Tony Mitchell", "Tony Mitchell"], "season": [2020, 2013, 2014]})  # fmt: skip
        self.assertEqual(rp.match_nba_ids(raptor, players)["player_id"].tolist(), [1, 2, pd.NA])

    def test_agreement_by_season_and_lead(self) -> None:
        raptor = pd.DataFrame({"player_id": pd.array([1, 2, 3, 4], dtype="Int64"),
                               "season": 2021, "mp": [900.0, 900.0, 900.0, 100.0],
                               "raptor_total": [3.0, 1.0, -2.0, 9.0]})  # fmt: skip
        ours = pd.DataFrame(
            {"player_id": [1, 2, 3, 4], "season": 2020, "r": [2.0, 0.5, -1.0, -9.0]}
        )
        same = rp.rating_agreement(ours.assign(season=2021), raptor, "r")
        self.assertEqual(int(same["players"].iloc[0]), 3)  # player 4 has too few minutes
        self.assertAlmostEqual(float(same["spearman"].iloc[0]), 1.0)
        ahead = rp.rating_agreement(ours, raptor, "r", lead=1)
        self.assertEqual(int(ahead["season"].iloc[0]), 2020)
        self.assertTrue(np.isclose(ahead["weighted"].iloc[0], ahead["pearson"].iloc[0]))


if __name__ == "__main__":
    unittest.main()
