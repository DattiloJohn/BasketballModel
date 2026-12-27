"""The prediction notebook's pieces on synthetic frames (no warehouse, no network).

Any-candidate fits, input contributions, the leakage checks and the daily update.
"""

from __future__ import annotations

import unittest
from datetime import UTC, date, datetime
from unittest import mock

import duckdb
import numpy as np
import pandas as pd
from scipy.special import expit

from src.analysis import leakage_report
from src.features.feature_sets import build_feature_set
from src.modeling import predict, win_model
from src.warehouse import daily_update
from src.warehouse.warehouse_meta import ensure_meta_tables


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


class ModelTablesTest(unittest.TestCase):
    def setUp(self) -> None:
        self.connection = duckdb.connect()
        self.connection.execute("CREATE SCHEMA gold")
        for table, column in (("team_form", "efg"), ("team_rapm", "rapm_available")):
            self.connection.execute(
                f"CREATE TABLE gold.{table} (game_id VARCHAR, team_id INTEGER, {column} DOUBLE)"
            )

    def tearDown(self) -> None:
        self.connection.close()

    def test_every_kind_of_input_is_traced_in_build_order(self) -> None:
        columns = ["rapm_available_diff", "home_efg", "elo_logit", "neutral_site"]
        self.assertEqual(
            leakage_report.model_tables(self.connection, columns),
            ["gold.team_strength", "gold.team_form", "gold.team_rapm"],
        )

    def test_an_untraced_input_is_an_error_not_skipped(self) -> None:
        with self.assertRaises(ValueError):
            leakage_report.model_tables(self.connection, ["made_up_diff"])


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


class RefreshTest(unittest.TestCase):
    def refreshed(self, mode: daily_update.RefreshMode, ran_today: bool) -> list[str] | None:
        """The step names of the plan ``refresh`` ran (``None``: the whole update)."""
        with (
            mock.patch("src.warehouse.warehouse.connect"),
            mock.patch.object(daily_update, "full_update_ran_on", return_value=ran_today),
            mock.patch.object(daily_update, "run_daily_update", return_value=[]) as run,
        ):
            daily_update.refresh(mode)
        plan = run.call_args.kwargs.get("plan")
        return None if plan is None else [step.name for step in plan]

    def test_injuries_runs_only_the_injury_steps_after_todays_update(self) -> None:
        names = self.refreshed("injuries", ran_today=True)
        self.assertEqual(names, list(daily_update.INJURY_REFRESH_STEPS))

    def test_injuries_without_todays_update_and_full_run_everything(self) -> None:
        self.assertIsNone(self.refreshed("injuries", ran_today=False))
        self.assertIsNone(self.refreshed("full", ran_today=True))

    def test_none_runs_nothing_and_an_old_boolean_setting_is_refused(self) -> None:
        self.assertEqual(daily_update.refresh("none"), [])
        with self.assertRaises(ValueError):
            daily_update.refresh(True)  # type: ignore[arg-type]


class FullUpdateStampTest(unittest.TestCase):
    TODAY = date(2026, 12, 8)
    AFTERNOON = datetime(2026, 12, 8, 19, 30, tzinfo=UTC)  # 2:30 pm Eastern

    def setUp(self) -> None:
        self.connection = duckdb.connect()
        ensure_meta_tables(self.connection)
        self.connection.execute("CREATE SCHEMA bronze")
        self.connection.execute("CREATE SCHEMA silver")
        self.connection.execute(
            "CREATE TABLE bronze.nba_schedule (game_id VARCHAR, game_date_est DATE, "
            "home_team_id INTEGER, away_team_id INTEGER, game_status_text VARCHAR)"
        )
        self.connection.execute("CREATE TABLE silver.games (game_id VARCHAR)")

    def tearDown(self) -> None:
        self.connection.close()

    def stamp(self, detail: str, at: datetime) -> None:
        self.connection.execute(
            "INSERT INTO meta.ingest_log VALUES (?, ?, 0, ?)",
            [daily_update.FULL_UPDATE_SOURCE, detail, at],
        )

    def ready(self) -> bool:
        return daily_update.full_update_ran_on(self.connection, self.TODAY)

    def test_only_a_finish_today_counts(self) -> None:
        self.assertFalse(self.ready())
        self.stamp("finished", datetime(2026, 12, 7, 20, tzinfo=UTC))
        self.assertFalse(self.ready())
        self.stamp("finished", self.AFTERNOON)
        self.assertTrue(self.ready())

    def test_a_later_run_that_did_not_finish_cancels_an_earlier_finish(self) -> None:
        self.stamp("finished", self.AFTERNOON)
        self.stamp("started", datetime(2026, 12, 8, 22, tzinfo=UTC))
        self.assertFalse(self.ready())

    def test_a_missing_result_from_last_night_needs_a_full_update(self) -> None:
        self.stamp("finished", self.AFTERNOON)
        self.connection.execute(
            "INSERT INTO bronze.nba_schedule VALUES "
            "('0022600001', DATE '2026-12-07', 1, 2, '10:00 pm ET'), "
            "('0022600002', DATE '2026-12-07', 3, 4, 'PPD')"
        )
        self.assertFalse(self.ready())
        self.connection.execute("INSERT INTO silver.games VALUES ('0022600001')")
        self.assertTrue(self.ready())  # the postponed game is not waited for

    def recorded(self, codes: list[int], skip_fetch: bool = False) -> list[str]:
        """The stamps a whole update writes when its steps exit with ``codes``."""
        exit_codes = iter(codes)

        def step(_: list[str] | None) -> int:
            return next(exit_codes)

        plan = tuple(daily_update.Step(str(number), step) for number in range(len(codes)))
        with (
            mock.patch.object(daily_update, "steps", return_value=plan),
            mock.patch.object(daily_update, "_record_full_update") as record,
        ):
            daily_update.run_daily_update(skip_fetch=skip_fetch)
        return [call.args[0] for call in record.call_args_list]

    def test_finished_is_recorded_only_when_every_step_succeeds_after_fetching(self) -> None:
        self.assertEqual(self.recorded([0, 0]), ["started", "finished"])
        self.assertEqual(self.recorded([0, 1]), ["started"])
        self.assertEqual(self.recorded([0, 0], skip_fetch=True), ["started"])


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

    def test_an_optional_step_that_fails_stops_nothing(self) -> None:
        def raises(_: list[str] | None) -> int:
            raise RuntimeError("no saved files")

        plan = (
            daily_update.Step("research", raises, required=False),
            daily_update.Step("needed", lambda _: 0),
        )
        with (
            mock.patch.object(daily_update, "steps", return_value=plan),
            mock.patch.object(daily_update, "_record_full_update") as record,
            mock.patch("builtins.print"),
        ):
            self.assertEqual(daily_update.main([]), 0)
            results = daily_update.run_daily_update()
        self.assertEqual([r.status for r in results], ["incomplete", "ok"])
        self.assertEqual(record.call_args_list[-1].args, ("finished",))

    def test_the_injury_refresh_rebuilds_every_table_its_own_steps_make_stale(self) -> None:
        """A table left out would read as stale from the first half-hourly run of the day."""
        names = [step.name for step in daily_update.steps(2026)]
        refreshed = [name for name in names if name in daily_update.INJURY_REFRESH_STEPS]
        self.assertEqual(refreshed, list(daily_update.INJURY_REFRESH_STEPS))
        for name in ("team_rapm_variants", "team_pbp_strength", "player_tracking"):
            self.assertIn(name, refreshed)

    def test_the_research_steps_run_after_their_inputs(self) -> None:
        names = [step.name for step in daily_update.steps(2026)]
        for first, then in (
            ("silver", "fetch game detail"), ("fetch game detail", "game detail"),
            ("fetch game detail", "tracking box scores"), ("game detail", "team_rapm"),
            ("tracking box scores", "player_tracking"),
            ("fetch injury archive", "parse injury archive"),
            ("parse injury archive", "injury archive"),
            ("team_strength", "game_officials"), ("game_officials", "platinum"),
            ("team_rapm_variants", "platinum"), ("team_pbp_strength", "platinum"),
            ("player_extra", "player_tracking"), ("player_tracking", "player platinum"),
        ):  # fmt: skip
            self.assertLess(names.index(first), names.index(then), (first, then))

    def test_the_detail_downloads_have_a_time_limit_and_cannot_stop_the_update(self) -> None:
        for name in ("fetch game detail", "fetch injury archive"):
            step = next(step for step in daily_update.steps(2026) if step.name == name)
            self.assertTrue(step.fetches)
            self.assertFalse(step.required)
            self.assertIn("--max-minutes", step.arguments)

    def test_only_a_required_steps_stale_table_fails_the_check(self) -> None:
        with (
            mock.patch("src.warehouse.warehouse.main"),
            mock.patch("src.warehouse.warehouse.connect"),
            mock.patch.object(daily_update, "stale_among_builders", return_value=[]) as stale,
        ):
            self.assertEqual(daily_update.check_update_tables(), 0)
        modules = stale.call_args.args[1]
        self.assertIn("src.features.team_rapm", modules)
        self.assertNotIn("src.features.team_rapm_variants", modules)
        self.assertNotIn("src.nba.load_game_detail", modules)

    def test_skip_fetch_leaves_network_steps_out(self) -> None:
        plan = (
            daily_update.Step("net", lambda _: 1, fetches=True),
            daily_update.Step("db", lambda _: 0),
        )
        results = daily_update.run_daily_update(skip_fetch=True, plan=plan)
        self.assertEqual([r.status for r in results], ["skipped", "ok"])


if __name__ == "__main__":
    unittest.main()
