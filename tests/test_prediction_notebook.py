"""The prediction notebook's pieces on synthetic frames (no warehouse, no network).

Any-candidate fits, input contributions, the leakage checks and the daily update.
"""

from __future__ import annotations

import unittest

import numpy as np
import pandas as pd
from scipy.special import expit

from src.analysis import leakage_report
from src.features.feature_sets import build_feature_set
from src.modeling import predict, win_model
from src.warehouse import daily_update


def synthetic_frame(rows: int = 600, seed: int = 0) -> tuple[pd.DataFrame, list[str]]:
    """Games with the compact set's columns, the label driven by one of them."""
    generator = np.random.default_rng(seed)
    feature_set = win_model.candidate("availability C=0.01").feature_set
    assert feature_set is not None
    columns = list(build_feature_set(feature_set, _all_columns(feature_set)).columns)
    data = {column: generator.normal(size=rows) for column in columns}
    logit = 0.8 * data[columns[0]]
    frame = pd.DataFrame(data)
    frame["game_id"] = [f"{i:010d}" for i in range(rows)]
    frame["game_date"] = pd.date_range("2013-10-01", periods=rows, freq="D")
    frame["season"] = 2012 + np.arange(rows) * 4 // rows
    frame[win_model.LABEL] = (generator.random(rows) < expit(logit)).astype(int)
    frame["away_team"], frame["home_team"] = "AAA", "BBB"
    return frame, columns


def _all_columns(feature_set: str) -> list[str]:
    from src.features import feature_sets

    base, *families = feature_set.split("+")
    columns: list[str] = []
    for name in (base, *families):
        columns += list(feature_sets.FAMILY_COLUMNS.get(name, ()))
    columns += list(feature_sets.INPUT_GROUPS["elo"] + feature_sets.INPUT_GROUPS["team_form"])
    columns += list(feature_sets.INPUT_GROUPS["rest"] + feature_sets.INPUT_GROUPS["game_type"])
    columns += list(feature_sets.AVAILABILITY_COLUMNS)
    return list(dict.fromkeys(columns))


class FitCandidateTest(unittest.TestCase):
    def test_fits_a_non_adopted_candidate_and_contributions_sum_to_the_log_odds(self) -> None:
        frame, columns = synthetic_frame()
        allowed = _all_columns("availability")
        name = "availability C=0.01"
        self.assertNotEqual(name, win_model.ADOPTED_MODEL)
        model, used, medians = predict.fit_candidate(frame, allowed, name)
        self.assertEqual(used, columns)
        upcoming = frame.tail(5).reset_index(drop=True)
        upcoming.loc[0, columns[1]] = np.nan  # a missing input is filled with the training median
        table = predict.input_table(model, used, medians, upcoming)
        self.assertEqual(len(table), 5 * len(columns))
        self.assertTrue(
            table.loc[
                (table["game_id"] == upcoming["game_id"][0]) & (table["column"] == columns[1]),
                "filled",
            ].all()
        )
        log_odds = (
            table.groupby("game_id", sort=False)["contribution"].sum() + table.attrs["intercept"]
        )
        probabilities = predict.predict(model, used, medians, upcoming)["home_win_probability"]
        np.testing.assert_allclose(expit(log_odds.to_numpy()), probabilities.to_numpy(), atol=1e-9)

    def test_elo_alone_has_nothing_to_fit(self) -> None:
        frame, _ = synthetic_frame(60)
        with self.assertRaises(ValueError):
            predict.fit_candidate(frame, [], "elo")


class LeakageReportTest(unittest.TestCase):
    def test_walk_forward_folds_pass_and_fail(self) -> None:
        frame, _ = synthetic_frame()
        folds = leakage_report.walk_forward_folds(frame, [2013, 2014])
        self.assertTrue(folds["passed"].all())
        shuffled = frame.assign(
            game_date=frame["game_date"].sample(frac=1, random_state=1).to_numpy()
        )
        self.assertFalse(leakage_report.walk_forward_folds(shuffled, [2013])["passed"].all())

    def test_final_fit_check_fails_when_a_predicted_game_was_trained_on(self) -> None:
        frame, _ = synthetic_frame(40)
        upcoming = frame.tail(2).assign(
            game_id=pd.Series(["9000000001", "9000000002"], index=frame.tail(2).index),
            game_date=pd.Timestamp("2030-01-01"),
            **{win_model.LABEL: np.nan},
        )
        self.assertTrue(leakage_report.final_fit_check(frame, upcoming)["passed"].all())
        overlapping = leakage_report.final_fit_check(frame, frame.tail(2))
        self.assertFalse(overlapping["passed"].all())

    def test_single_input_auc_flags_a_copy_of_the_label(self) -> None:
        frame, columns = synthetic_frame()
        frame["leak"] = frame[win_model.LABEL] + np.random.default_rng(1).normal(
            0, 0.05, len(frame)
        )
        table = leakage_report.single_input_auc(frame, [*columns[:3], "leak"])
        self.assertEqual(table.iloc[0]["column"], "leak")
        self.assertFalse(bool(table.iloc[0]["passed"]))
        self.assertTrue(table.iloc[1:]["passed"].all())

    def test_allowlist_check_flags_columns_off_the_list(self) -> None:
        feature_set = build_feature_set("availability", _all_columns("availability"))
        good = leakage_report.allowlist_check(feature_set, _all_columns("availability"))
        self.assertTrue(good["passed"].all())
        bad = leakage_report.allowlist_check(feature_set, list(feature_set.columns[1:]))
        self.assertFalse(bad["passed"].all())

    def test_summary_verdicts(self) -> None:
        checks = {
            "a": pd.DataFrame({"passed": [True, True]}),
            "b": pd.DataFrame({"passed": [True, False]}),
        }
        verdicts = leakage_report.summary(checks).set_index("check")["verdict"]
        self.assertEqual(verdicts.to_dict(), {"a": "PASS", "b": "FAIL"})


class DailyUpdateTest(unittest.TestCase):
    def test_stops_at_the_first_failing_step(self) -> None:
        calls: list[str] = []

        def ok(_: list[str] | None) -> int:
            calls.append("ok")
            return 0

        def broken(_: list[str] | None) -> int:
            calls.append("broken")
            return 1

        plan = (
            daily_update.Step("one", ok, fetches=True),
            daily_update.Step("two", broken),
            daily_update.Step("three", ok),
        )
        results = daily_update.run_daily_update(plan=plan)
        self.assertEqual([r.status for r in results], ["ok", "failed", "skipped"])
        self.assertEqual(calls, ["ok", "broken"])

    def test_skip_fetch_leaves_network_steps_out(self) -> None:
        plan = (
            daily_update.Step("net", lambda _: 1, fetches=True),
            daily_update.Step("db", lambda _: 0),
        )
        results = daily_update.run_daily_update(skip_fetch=True, plan=plan)
        self.assertEqual([r.status for r in results], ["skipped", "ok"])


if __name__ == "__main__":
    unittest.main()
