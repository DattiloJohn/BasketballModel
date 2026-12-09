"""Tests for the model-structure batch (200-ideas 75 and 93). Synthetic only."""

from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from src.analysis import structure_batch as batch


def _frame(
    n_per_season: int = 150, seasons: tuple[int, ...] = (2014, 2015, 2016, 2017)
) -> pd.DataFrame:
    rng = np.random.default_rng(3)
    n = n_per_season * len(seasons)
    signal = rng.normal(size=n)
    return pd.DataFrame(
        {"game_id": [f"{i:010d}" for i in range(n)],
         "game_date": pd.Timestamp("2014-10-01") + pd.to_timedelta(np.arange(n), "D"),
         "season": np.repeat(seasons, n_per_season), "elo_prob_home": 0.6,
         "base": signal, "a1": signal + rng.normal(size=n), "a2": signal + rng.normal(size=n),
         "b1": rng.normal(size=n), "home_win": (signal + rng.normal(size=n) > 0).astype(int)}
    )  # fmt: skip


class TestFamilyPcLogistic(unittest.TestCase):
    def test_one_component_per_present_family_beside_the_raw_columns(self) -> None:
        frame = _frame()
        families = {"a": ("a1", "a2", "not_built"), "b": ("b1",), "absent": ("zz",)}
        model = batch.FamilyPcLogistic(families, 1.0).fit(frame[["base", "a1", "a2", "b1"]],
                                                           frame["home_win"])  # fmt: skip
        self.assertEqual(model.raw, ["base"])
        design = model._design(frame[["base", "a1", "a2", "b1"]])
        self.assertEqual(list(design.columns), ["base", "pc_a", "pc_b"])
        probabilities = model.predict_proba(frame[["base", "a1", "a2", "b1"]])
        self.assertEqual(probabilities.shape, (len(frame), 2))

    def test_predicting_before_fitting_raises(self) -> None:
        with self.assertRaises(RuntimeError):
            batch.FamilyPcLogistic({}, 1.0).predict_proba(_frame()[["base"]])


class TestInnerElastic(unittest.TestCase):
    def test_the_test_season_never_informs_its_own_prediction(self) -> None:
        frame = _frame()
        columns = ["base", "a1", "b1"]
        out, chosen = batch.inner_elastic_predictions(frame, columns, [2017], 0.1)
        self.assertEqual(list(chosen), [2017])
        test = frame["season"] == 2017
        flipped = frame.assign(home_win=frame["home_win"].where(~test, 1 - frame["home_win"]))
        again, chosen_again = batch.inner_elastic_predictions(flipped, columns, [2017], 0.1)
        np.testing.assert_array_equal(out["probability"], again["probability"])
        self.assertEqual(chosen, chosen_again)
        self.assertEqual(out["game_id"].tolist(), frame.loc[test, "game_id"].tolist())

    def test_a_fold_with_one_training_season_uses_the_fallback(self) -> None:
        _, chosen = batch.inner_elastic_predictions(_frame(), ["base", "a1"], [2015, 2016], 0.1)
        self.assertEqual(chosen[2015], (0.1, 0.0))


class TestComparePredictions(unittest.TestCase):
    def test_different_games_are_refused(self) -> None:
        base = pd.DataFrame({"game_id": ["1", "2"], "label": 1, "probability": 0.5,
                             "game_date": pd.Timestamp("2020-01-01"), "season": 2019})  # fmt: skip
        with self.assertRaises(ValueError):
            batch.compare_predictions(base, base.assign(game_id=pd.Series(["1", "3"])))


if __name__ == "__main__":
    unittest.main()
