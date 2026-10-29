"""Tests for src.modeling.reporting: the notebook's tables and plots."""

from __future__ import annotations

import unittest

import matplotlib

matplotlib.use("Agg")

import numpy as np
import pandas as pd

from src.features import feature_sets
from src.modeling import reporting, run_models, win_model
from src.modeling.calibration_metrics import calibration_table


class TestReporting(unittest.TestCase):
    def test_candidate_table_marks_the_adopted_model_and_sorts_by_brier(self) -> None:
        scores = [
            win_model.CandidateScore(
                name=name, games=10, brier=brier, log_loss=0.6, accuracy=0.6,
                brier_vs_elo=brier - 0.21, seasons_better_than_elo=1,
            )
            for name, brier in (("elo", 0.21), (win_model.ADOPTED_MODEL, 0.2))
        ]  # fmt: skip
        table = reporting.candidate_table(scores)
        self.assertEqual(table["name"].iloc[0], win_model.ADOPTED_MODEL)
        self.assertTrue(table["adopted"].iloc[0])
        reporting.plot_candidates(table)

    def test_feature_table_describes_every_adopted_input_in_order(self) -> None:
        columns = [
            *feature_sets.COMPACT_COLUMNS,
            *feature_sets.AVAILABILITY_COLUMNS,
            *feature_sets.FAMILY_COLUMNS["lineup14"],
        ]
        frame = pd.DataFrame({column: [1.0, 3.0, None] for column in columns})
        table = reporting.feature_table(frame, columns)
        self.assertEqual(table["column"].tolist(), columns)
        self.assertTrue((table["description"] != "").all())
        self.assertTrue((table["source"] != "").all())
        self.assertEqual(table["mean"].iloc[0], 2.0)
        self.assertAlmostEqual(table["missing_pct"].iloc[0], 100 / 3)

    def test_every_column_in_the_plan_is_described(self) -> None:
        planned = [c for columns in feature_sets.INPUT_GROUPS.values() for c in columns]
        missing = [c for c in planned if c not in feature_sets.COLUMN_DESCRIPTIONS]
        self.assertEqual(missing, [])

    def test_weights_are_sorted_by_size(self) -> None:
        x = pd.DataFrame({"big": [0.0, 1.0, 2.0, 3.0] * 25, "small": [1.0, 0.0, 1.0, 0.0] * 25})
        y = pd.Series([0, 0, 1, 1] * 25)
        model = run_models.logistic_builder(1.0)(x, y, x.iloc[:0], y.iloc[:0])
        weights = reporting.model_weights(model, ["big", "small"])
        self.assertEqual(weights.index[0], "big")
        reporting.plot_weights(weights)

    def test_home_advantage_leaves_out_neutral_sites(self) -> None:
        frame = pd.DataFrame(
            {"season": [2020, 2020, 2020], "neutral_site": [0, 0, 1], "home_win": [1, 0, 1],
             "elo_prob_home": [0.6, 0.6, 0.5]}
        )  # fmt: skip
        table = reporting.home_advantage_table(frame)
        self.assertEqual(table.loc[2020, "games"], 2)
        self.assertEqual(table.loc[2020, "home_win_rate"], 0.5)
        reporting.plot_home_advantage(table)

    def test_pick_probability_is_the_picked_sides(self) -> None:
        predictions = pd.DataFrame(
            {"game_date": ["2026-10-26"] * 2, "away_team": ["A", "C"], "home_team": ["B", "D"],
             "home_win_probability": [0.7, 0.4], "elo_prob_home": [0.6, 0.5], "pick": ["B", "C"]}
        )  # fmt: skip
        self.assertEqual(
            reporting.picks_table(predictions)["pick_probability"].tolist(), [0.7, 0.6]
        )

    def test_american_odds_of_a_chance(self) -> None:
        self.assertAlmostEqual(reporting.american_odds(0.6), -150.0)
        self.assertAlmostEqual(reporting.american_odds(0.4), 150.0)
        self.assertAlmostEqual(abs(reporting.american_odds(0.5)), 100.0)
        self.assertTrue(np.isnan(reporting.american_odds(0.0)))

    def test_team_odds_table_has_a_row_per_team(self) -> None:
        predictions = pd.DataFrame(
            {
                "game_date": ["2026-10-29", "2026-10-29"],
                "away_team": ["MEM", "SAC"],
                "home_team": ["POR", "NOP"],
                "home_win_probability": [0.835, 0.6],
            }
        )
        table = reporting.team_odds_table(predictions)
        self.assertEqual(table["team"].tolist(), ["POR", "MEM", "NOP", "SAC"])
        pairs = table["model_probability"].to_numpy().reshape(-1, 2).sum(axis=1)
        np.testing.assert_allclose(pairs, 1.0)
        por, mem = table.iloc[0], table.iloc[1]
        self.assertEqual((por["edge_0.00"], por["edge_0.10"]), ("-506", "-277"))
        self.assertEqual((mem["edge_0.00"], mem["edge_0.10"]), ("+506", "+1438"))
        self.assertEqual(table.iloc[3]["edge_0.10"], "+233")  # 0.4 - 0.1 = 0.3
        long_shot = reporting.team_odds_table(predictions.assign(home_win_probability=0.95))
        self.assertEqual(long_shot.iloc[1]["edge_0.05"], "")  # 0.05 - 0.05 leaves nothing

    def test_a_larger_edge_needs_longer_odds(self) -> None:
        for chance in (0.2, 0.5, 0.8):
            odds = [reporting.american_odds(chance - e) for e in reporting.BREAK_EVEN_EDGES]
            payouts = [100 / -o if o < 0 else o / 100 for o in odds]
            self.assertEqual(payouts, sorted(payouts))

    def test_season_and_reliability_plots_draw(self) -> None:
        report = pd.DataFrame(
            {
                "games": [10, 10, 20],
                "model_brier": [0.2, 0.21, 0.205],
                "elo_brier": [0.21, 0.22, 0.215],
            },
            index=pd.Index([2019, 2020, "all"], dtype=object),
        )
        reporting.plot_season_briers(report, "test")
        labels = [0, 1] * 50
        table = calibration_table(labels, {win_model.ADOPTED_MODEL: [0.4, 0.6] * 50}, n_bins=2)
        reporting.plot_reliability(table)


if __name__ == "__main__":
    unittest.main()
