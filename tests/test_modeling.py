"""Tests for feature sets, walk-forward folds, the candidates, saved runs and the platinum build."""

from __future__ import annotations

import unittest

import duckdb
import numpy as np
import pandas as pd

from src.features import feature_sets, team_form, team_strength
from src.features.feature_sets import FeatureLeakageError, FeatureSet
from src.modeling import model_runs, predict, run_models, win_model
from src.warehouse import warehouse
from tests.support import game_rows, load_league, query_int

A, B, C = 1610612737, 1610612738, 1610612739


class TestFeatureSets(unittest.TestCase):
    def test_columns_off_the_allowlist_are_refused(self) -> None:
        with self.assertRaisesRegex(FeatureLeakageError, "home_score"):
            feature_sets.require_pre_game_features(
                FeatureSet(name="compact", columns=("elo_logit", "home_score")), ["elo_logit"]
            )

    def test_identifiers_are_refused_as_inputs(self) -> None:
        with self.assertRaisesRegex(FeatureLeakageError, "identifiers"):
            feature_sets.require_pre_game_features(
                FeatureSet(name="compact", columns=("home_team_id",)), ["home_team_id"]
            )

    def test_full_set_is_every_allowed_non_identifier(self) -> None:
        full = feature_sets.build_feature_set(
            "full", ["game_id", "season", "elo_logit", "pace_diff"]
        )
        self.assertEqual(full.columns, ("elo_logit", "pace_diff"))


def _synthetic_frame(
    seasons: tuple[int, ...] = (2011, 2012, 2013), games: int = 300
) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    rows = len(seasons) * games
    strength = rng.normal(size=rows)
    return pd.DataFrame(
        {
            "season": np.repeat(seasons, games),
            "x": strength,
            "noise": rng.normal(size=rows),
            "label": (rng.random(rows) < 1 / (1 + np.exp(-1.5 * strength))).astype(int),
        }
    )


class TestWalkForward(unittest.TestCase):
    def test_each_season_trains_only_on_earlier_seasons(self) -> None:
        frame = _synthetic_frame()
        seen: list[int] = []

        def spy(
            x_fit: pd.DataFrame, y_fit: pd.Series[int], x_cal: pd.DataFrame, y_cal: pd.Series[int]
        ) -> run_models.ProbabilityModel:
            seen.append(len(x_fit) + len(x_cal))
            return run_models.logistic_builder(1.0)(x_fit, y_fit, x_cal, y_cal)

        predictions = run_models.walk_forward_predictions(
            frame[["x"]], frame["label"], frame["season"], spy, (2012, 2013)
        )
        self.assertEqual(seen, [300, 600])
        self.assertEqual(sorted(predictions["season"].unique()), [2012, 2013])

    def test_medians_come_from_the_fit_slice(self) -> None:
        fit = pd.DataFrame({"x": [1.0, 3.0, np.nan]})
        test = pd.DataFrame({"x": [np.nan]})
        _, filled = run_models.fill_with_training_medians(fit, test)
        self.assertEqual(filled["x"].iloc[0], 2.0)

    def test_a_season_without_history_is_refused(self) -> None:
        frame = _synthetic_frame()
        with self.assertRaises(ValueError):
            run_models.walk_forward_predictions(
                frame[["x"]],
                frame["label"],
                frame["season"],
                run_models.logistic_builder(1.0),
                (2011,),
            )

    def test_lightgbm_is_calibrated_into_0_1(self) -> None:
        frame = _synthetic_frame()
        predictions = run_models.walk_forward_predictions(
            frame[["x", "noise"]],
            frame["label"],
            frame["season"],
            run_models.lightgbm_builder(),
            (2013,),
        )
        self.assertTrue(predictions["probability"].between(0, 1).all())


class TestCandidates(unittest.TestCase):
    def test_names_are_unique_and_the_adopted_model_is_registered(self) -> None:
        names = [registered.name for registered in win_model.CANDIDATES]
        self.assertEqual(len(names), len(set(names)))
        self.assertIn(win_model.ADOPTED_MODEL, names)

    def test_selection_and_confirmation_do_not_overlap(self) -> None:
        self.assertFalse(set(win_model.SELECTION_SEASONS) & set(win_model.CONFIRMATION_SEASONS))
        self.assertGreater(min(win_model.SELECTION_SEASONS), win_model.FIRST_TRAINING_SEASON)

    def test_candidate_score_compares_with_elo_on_the_same_games(self) -> None:
        predictions = pd.DataFrame(
            {
                "season": [2012, 2012],
                "label": [1, 0],
                "probability": [0.8, 0.2],
                "elo_prob_home": [0.6, 0.4],
            }
        )
        result = win_model.candidate_score("x", predictions)
        self.assertAlmostEqual(result.brier_vs_elo, 0.04 - 0.16)
        self.assertEqual(result.seasons_better_than_elo, 1)


def _league() -> duckdb.DuckDBPyConnection:
    connection = duckdb.connect()
    games = []
    for day in range(1, 21):
        home, away = (A, B) if day % 2 else (B, C)
        games.append(
            game_rows(f"{day:03d}", home, away, 100 + day % 7, 98, game_date=f"2024-11-{day:02d}")
        )
    load_league(connection, games)
    team_strength.build_team_strength(connection)
    team_form.build_team_form(connection)
    warehouse.build_platinum(connection, run_id=1)
    return connection


class TestPlatinum(unittest.TestCase):
    def test_allowlist_and_views(self) -> None:
        connection = _league()
        allowed = feature_sets.load_allowed_feature_columns(connection)
        self.assertIn("elo_logit", allowed)
        self.assertIn("net_rating_shrunk_diff", allowed)
        self.assertNotIn("played", allowed)
        self.assertEqual(query_int(connection, "SELECT count(*) FROM platinum.training_set"), 20)
        self.assertEqual(query_int(connection, "SELECT count(*) FROM platinum.inference_set"), 0)
        columns = connection.execute("SELECT * FROM platinum.inference_set LIMIT 0").df().columns
        self.assertNotIn("home_score", columns)


class TestModelRuns(unittest.TestCase):
    def test_record_run_writes_the_run_its_seasons_and_predictions(self) -> None:
        connection = duckdb.connect()
        games = pd.DataFrame(
            {"game_id": ["001", "002", "003"], "season": [2012, 2012, 2013], "label": [1, 0, 1],
             "probability": [0.7, 0.4, 0.6]}
        )  # fmt: skip
        run = model_runs.record_run(
            connection,
            name="test",
            features=pd.DataFrame({"x": [1.0, 2.0, 3.0]}),
            labels=games["label"],
            games=games,
            config={"columns": ["x"]},
        )
        self.assertEqual(run.games, 3)
        self.assertEqual(query_int(connection, "SELECT count(*) FROM meta.model_run_seasons"), 2)
        self.assertEqual(
            query_int(connection, "SELECT count(*) FROM meta.model_run_predictions"), 3
        )

    def test_duplicate_games_are_refused(self) -> None:
        games = pd.DataFrame(
            {
                "game_id": ["001", "001"],
                "season": [2012, 2012],
                "label": [1, 0],
                "probability": [0.5, 0.5],
            }
        )
        with self.assertRaises(ValueError):
            model_runs.prediction_rows("run", games)


class TestPredict(unittest.TestCase):
    def test_pick_follows_the_probability(self) -> None:
        upcoming = pd.DataFrame(
            {"x": [2.0, -2.0], "home_team": ["H1", "H2"], "away_team": ["A1", "A2"]}
        )
        frame = _synthetic_frame()
        model = run_models.logistic_builder(1.0)(
            frame[["x"]], frame["label"], frame[["x"]].iloc[:0], frame["label"].iloc[:0]
        )
        predictions = predict.predict(model, ["x"], pd.Series({"x": 0.0}), upcoming)
        self.assertEqual(predictions["pick"].tolist(), ["H1", "A2"])


if __name__ == "__main__":
    unittest.main()
