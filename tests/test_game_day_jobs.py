"""Tests for src.warehouse.game_day_jobs: the scheduled commands (no launchd)."""

from __future__ import annotations

import plistlib
import unittest

from src.core.config import PROJECT_ROOT
from src.warehouse import game_day_jobs as jobs


def job(label: str) -> jobs.Job:
    return next(found for found in jobs.JOBS if found.label == f"com.nba.{label}")


class TestGameDayJobs(unittest.TestCase):
    def test_the_laptop_wakes_then_updates_then_predicts_inside_the_window(self) -> None:
        awake, update, predictions = (
            job("stay-awake"), job("daily-update"), job("log-predictions")
        )  # fmt: skip
        self.assertLess(max(awake.times), min(update.times))
        self.assertLess(max(update.times), min(predictions.times))
        first, last = min(predictions.times), max(predictions.times)
        self.assertGreaterEqual(first[0], 15)  # 3 PM
        self.assertLess(last[0] * 60 + last[1], 23 * 60)  # before 11 PM
        # caffeinate holds the Mac awake until the last prediction has finished
        start = awake.times[0][0] * 60 + awake.times[0][1]
        self.assertGreater(start + jobs.STAY_AWAKE_SECONDS // 60, last[0] * 60 + last[1] + 10)

    def test_predictions_are_logged_every_half_hour_for_the_dashboard_models(self) -> None:
        listed = jobs.plist(job("log-predictions"))
        arguments = listed["ProgramArguments"]
        self.assertEqual(arguments[:3], [jobs.PYTHON, "-m", "src.modeling.predict"])
        self.assertIn("--refresh-injuries", arguments)
        self.assertEqual(arguments[-len(jobs.LOGGED_MODELS) :], list(jobs.LOGGED_MODELS))
        runs = [(entry["Hour"], entry["Minute"]) for entry in listed["StartCalendarInterval"]]
        self.assertEqual(runs, [(h, m) for h in range(15, 23) for m in (15, 45)])
        # tip-offs fall on :00 and :30: every one has a run 10-20 minutes before it
        for tip in (0, 30):
            ahead = [(tip - m) % 60 for _, m in runs]
            self.assertTrue(any(10 <= minutes <= 20 for minutes in ahead))

    def test_the_backup_runs_after_the_last_prediction_and_can_find_its_tools(self) -> None:
        backup = job("backup")
        self.assertGreater(min(backup.times), max(job("log-predictions").times))
        listed = jobs.plist(backup)
        self.assertEqual(listed["ProgramArguments"][-2:], ["src.core.data_sync", "push"])
        self.assertIn("/opt/homebrew/bin", listed["EnvironmentVariables"]["PATH"])

    def test_the_property_list_runs_from_the_repository_and_serialises(self) -> None:
        listed = jobs.plist(job("daily-update"))
        self.assertEqual(listed["WorkingDirectory"], str(PROJECT_ROOT))
        self.assertTrue(listed["StandardOutPath"].endswith("com.nba.daily-update.log"))
        self.assertEqual(plistlib.loads(plistlib.dumps(listed)), listed)


if __name__ == "__main__":
    unittest.main()
