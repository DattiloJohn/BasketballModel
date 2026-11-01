"""Tests for src.warehouse.game_day_jobs: the scheduled commands (no launchd)."""

from __future__ import annotations

import plistlib
import unittest

from src.core.config import PROJECT_ROOT
from src.warehouse import game_day_jobs as jobs


class TestGameDayJobs(unittest.TestCase):
    def test_the_daily_update_runs_before_the_first_prediction(self) -> None:
        update, predictions = jobs.JOBS
        first_prediction = min(predictions.times)
        self.assertLess(max(update.times), first_prediction)

    def test_predictions_are_logged_every_hour_for_the_dashboard_models(self) -> None:
        listed = jobs.plist(jobs.JOBS[1])
        arguments = listed["ProgramArguments"]
        self.assertEqual(arguments[:3], [jobs.PYTHON, "-m", "src.modeling.predict"])
        self.assertIn("--refresh-injuries", arguments)
        self.assertEqual(arguments[-len(jobs.LOGGED_MODELS) :], list(jobs.LOGGED_MODELS))
        hours = [entry["Hour"] for entry in listed["StartCalendarInterval"]]
        self.assertEqual(hours, list(range(6, 24)))
        # tip-offs fall on :00 and :30, so a run at :15 is saved before the next cutoff
        self.assertTrue(all(0 < entry["Minute"] < 30 for entry in listed["StartCalendarInterval"]))

    def test_the_property_list_runs_from_the_repository_and_serialises(self) -> None:
        listed = jobs.plist(jobs.JOBS[0])
        self.assertEqual(listed["WorkingDirectory"], str(PROJECT_ROOT))
        self.assertTrue(listed["StandardOutPath"].endswith("com.nba.daily-update.log"))
        self.assertEqual(plistlib.loads(plistlib.dumps(listed)), listed)


if __name__ == "__main__":
    unittest.main()
