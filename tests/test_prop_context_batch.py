"""Tests for the 200-ideas report's context batch (ideas 141, 148, 125, 133).

The competition for each stat, per-possession rates, the game script and the batch's registration.
"""

from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from src.features import player_extra as px
from src.features.player_availability import ROTATION_MINUTES
from src.modeling import prop_model as pm
from tests.test_player_extra import _build, _season
from tests.test_player_game_features import ROLE


def _at(frame: pd.DataFrame, key: object, column: str) -> float:
    return float(frame[column].to_dict()[key])


def _targets() -> pd.DataFrame:
    rates = {
        f"{s}_per36_{w}": [np.nan, 10.0, 6.0, 3.0]
        for s in px.COMPETITION_STATS
        for w in ("10", "season", "career")
    }
    rates["reb_per36_season"] = [12.0, 10.0, 6.0, 3.0]
    return pd.DataFrame(
        {
            "game_id": ["001"] * 4,
            "team_id": [1, 1, 1, 1],
            "player_id": [1, 2, 3, 4],
            "exp_min": [36.0, 36.0, 18.0, ROTATION_MINUTES - 1],
            **rates,
        }
    )


class TestCompetition(unittest.TestCase):
    def test_teammates_sum_the_rotation_players_projections(self) -> None:
        frame = px.competition_frame(_targets()).set_index("player_id")
        # player 1 falls back to his season rate: 12 per 36 over 36 minutes
        own = {1: 12.0, 2: 10.0, 3: 3.0}
        self.assertAlmostEqual(_at(frame, 1, "mates_reb_proj"), own[2] + own[3])
        self.assertAlmostEqual(_at(frame, 2, "mates_reb_proj"), own[1] + own[3])
        # player 4 is below the rotation threshold: he sees all three, and nobody sees him
        self.assertAlmostEqual(_at(frame, 4, "mates_reb_proj"), sum(own.values()))
        total = sum(own.values())
        self.assertAlmostEqual(_at(frame, 1, "reb_share_proj"), own[1] / total)


class TestContextState(unittest.TestCase):
    def _app(self) -> pd.DataFrame:
        n = 30
        margin = np.where(np.arange(n) % 2 == 0, 3, 30)
        return pd.DataFrame(
            {
                "player_id": 1,
                "game_date": pd.date_range("2024-11-01", periods=n, freq="2D"),
                "minutes": np.where(margin > px.BLOWOUT_MARGIN, 20.0, 36.0),
                "poss": 70.0,
                "margin": margin,
                "pts": 14.0,
                "reb": 7.0,
                "ast": 0.0,
            }
        )

    def test_rates_per_possession(self) -> None:
        state = px.context_state(self._app())
        self.assertAlmostEqual(state["pts_per100_20"].iloc[-1], 20.0)
        self.assertAlmostEqual(state["reb_per100_20"].iloc[-1], 10.0)
        self.assertAlmostEqual(state["poss_per_min20"].iloc[-1], 70 * 20 / (10 * 36 + 10 * 20))

    def test_minutes_in_blowouts_are_shrunk_toward_his_mean(self) -> None:
        last = px.context_state(self._app()).iloc[-1]
        shrink = px.SCRIPT_SHRINK
        overall = 28.0
        self.assertAlmostEqual(last["min_close"], (15 * 36 + shrink * overall) / (15 + shrink))
        self.assertAlmostEqual(last["min_blowout"], (15 * 20 + shrink * overall) / (15 + shrink))

    def test_blowout_probability_is_symmetric_and_grows_with_the_margin(self) -> None:
        margin = pd.Series([0.0, 8.0, -8.0, 15.0])
        p = px.blowout_probability(margin, pd.Series([12.4] * 4))
        self.assertAlmostEqual(p[1], p[2])
        self.assertTrue(p[0] < p[1] < p[3] < 1)


class TestContextFrame(unittest.TestCase):
    def test_tonights_box_score_never_enters(self) -> None:
        _, quiet = _build(_season(role_points_tonight=0))
        _, loud = _build(_season(role_points_tonight=40))
        columns = [c for c in px.EXTRA_COLUMNS if c in quiet.columns]
        pd.testing.assert_frame_equal(
            quiet.loc[[("007", ROLE)]][columns], loud.loc[[("007", ROLE)]][columns]
        )

    def test_every_new_column_is_built(self) -> None:
        _, frame = _build(_season())
        for column in px.EXTRA_COLUMNS:
            self.assertIn(column, frame.columns)
        self.assertGreater(_at(frame, ("003", ROLE), "mates_pts_proj"), 0)  # the star plays
        self.assertEqual(_at(frame, ("007", ROLE), "mates_pts_proj"), 0)  # he sits, bench < 15
        self.assertTrue(frame["blowout_p"].isna().all())  # no gold.game_kalman in the fixture


class TestRegistration(unittest.TestCase):
    def test_each_market_gets_four_candidates_on_its_adopted_model(self) -> None:
        for market in pm.MARKETS.values():
            adopted = pm.candidate(pm.ADOPTED_BEFORE_ZERO_INFLATION[market.name])
            found = pm.context_batch_candidates(market)
            self.assertEqual(len(found), len(pm.CONTEXT_GROUPS), market.name)
            for registered in found:
                self.assertTrue(registered.feature_set.startswith(adopted.feature_set + "+"))
                self.assertEqual(registered.dispersion, adopted.dispersion)
                self.assertEqual(registered.kind, adopted.kind)
                self.assertIs(pm.candidate(registered.name), registered)

    def test_names_are_unique(self) -> None:
        names = [c.name for c in pm.ALL_CANDIDATES]
        self.assertEqual(len(names), len(set(names)))


if __name__ == "__main__":
    unittest.main()
