"""Tests for src.modeling.input_groups: the input sets and the ablation table."""

from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from src.modeling import input_groups as ig
from src.modeling import win_model


class TestInputSets(unittest.TestCase):
    def test_full_without_each_and_grown(self) -> None:
        sets = ig.input_sets({"a": ["x"], "b": ["y", "z"], "c": ["w"]})
        self.assertEqual(sets[ig.FULL_SET], ["x", "y", "z", "w"])
        self.assertEqual(sets["without b"], ["x", "w"])
        self.assertEqual(sets["a"], ["x"])
        self.assertEqual(sets["a + b"], ["x", "y", "z"])
        self.assertNotIn("a + b + c", sets)  # the full set already covers it
        self.assertEqual(len(sets), 1 + 3 + 2)


class TestAblation(unittest.TestCase):
    def test_a_useful_group_shows_a_positive_change(self) -> None:
        rng = np.random.default_rng(0)
        seasons = [2010, *win_model.SELECTION_SEASONS, *win_model.CONFIRMATION_SEASONS]
        rows = 150
        frame = pd.DataFrame(
            {
                "season": np.repeat(seasons, rows),
                "signal": rng.normal(size=rows * len(seasons)),
                "noise": rng.normal(size=rows * len(seasons)),
            }
        )
        frame[win_model.LABEL] = (
            rng.random(len(frame)) < 1 / (1 + np.exp(-2 * frame["signal"]))
        ).astype(int)
        table = ig.group_ablation(frame, {"signal": ["signal"], "noise": ["noise"]}, 1.0, n_jobs=1)
        self.assertEqual(
            list(table.columns),
            ["n_inputs", "brier_choose", "brier_confirm", "change_choose", "change_confirm"],
        )
        change = table["change_choose"].to_dict()
        self.assertEqual(change[ig.FULL_SET], 0.0)
        self.assertGreater(change["without signal"], 0.02)
        self.assertLess(abs(change["without noise"]), 0.01)
        ranked = ig.helping_groups(table, ["signal", "noise"])
        self.assertEqual(ranked.index[0], "signal")
        self.assertTrue(bool(ranked["helps_choose"].to_dict()["signal"]))


if __name__ == "__main__":
    unittest.main()
