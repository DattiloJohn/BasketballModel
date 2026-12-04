"""Tests for src.features.player_extra.

Absences at a position, with/without, role shifts and stabilised shooting.
"""

from __future__ import annotations

import unittest

import duckdb
import numpy as np
import pandas as pd

from src.features import player_extra as px
from src.features import player_game_features as pgf
from src.warehouse import warehouse
from tests.test_player_game_features import BENCH, ROLE, STAR, A, _league, _player


def _build(players: list[dict[str, object]]) -> tuple[duckdb.DuckDBPyConnection, pd.DataFrame]:
    connection = _league(players)
    for player, height in ((STAR, 75), (ROLE, 74), (BENCH, 84)):
        connection.execute(
            "INSERT INTO bronze.nba_player_bio (season, player_id, team_id, height_inches) "
            f"VALUES (2024, {player}, {A}, {height})"
        )
    spine = warehouse.game_spine_sql().split("UNION ALL")[0]
    connection.execute(
        f"CREATE TABLE gold.player_game_features AS {pgf.player_game_features_sql(spine)}"
    )
    frame = px.player_extra_frame(connection).set_index(["game_id", "player_id"])
    return connection, frame


def _season(role_last: float = 34, role_points_tonight: int = 10) -> list[dict[str, object]]:
    """The star plays games 1 and 3, sits 5 and 7; the role player gets more minutes without him."""
    return [
        _player("001", STAR, A, 36, 30),
        _player("003", STAR, A, 36, 30),
        _player("001", ROLE, A, 24, 10),
        _player("003", ROLE, A, 24, 10),
        _player("005", ROLE, A, role_last, 18),
        _player("007", ROLE, A, 30, role_points_tonight),
        *(_player(g, BENCH, A, 10, 2) for g in ("001", "003", "005", "007")),
    ]


class TestAbsences(unittest.TestCase):
    def test_with_without_is_the_shrunk_difference_of_earlier_games(self) -> None:
        _, frame = _build(_season())
        # before game 7: two games with the star (24, 24), one without (34): 1/(1+5) * 10
        self.assertAlmostEqual(float(frame["ww_min"].to_dict()[("007", ROLE)]), 10 / 6, places=6)
        self.assertEqual(frame.loc[("007", ROLE), "ww_games"], 1)
        # game 5 is the first without him: no earlier game without him, so no evidence yet
        self.assertEqual(frame.loc[("005", ROLE), "ww_min"], 0)

    def test_vacated_minutes_count_only_his_height_bucket(self) -> None:
        _, frame = _build(_season())
        self.assertEqual(frame.loc[("007", ROLE), "vac_min_same_bucket"], 36.0)  # both guards
        self.assertEqual(frame.loc[("007", BENCH), "vac_min_same_bucket"], 0.0)  # a big

    def test_tonights_box_score_never_enters(self) -> None:
        _, quiet = _build(_season(role_points_tonight=0))
        _, loud = _build(_season(role_points_tonight=40))
        pd.testing.assert_frame_equal(quiet.loc[[("007", ROLE)]], loud.loc[[("007", ROLE)]])

    def test_two_builds_are_identical(self) -> None:
        _, first = _build(_season())
        _, second = _build(_season())
        pd.testing.assert_frame_equal(first, second)


class TestRoleShift(unittest.TestCase):
    def test_a_new_minutes_level_is_a_shift_and_a_run(self) -> None:
        minutes = np.array([20.0] * 10 + [30.0, 30.0, 30.0])
        shift, run = px.role_state(minutes)
        self.assertAlmostEqual(shift[-1], 10.0)
        self.assertEqual(run[-1], 3)
        self.assertTrue(np.isnan(shift[: px.ROLE_RECENT + px.ROLE_OLDER - 1]).all())

    def test_a_steady_player_has_no_run(self) -> None:
        shift, run = px.role_state(np.full(15, 25.0))
        self.assertEqual(shift[-1], 0.0)
        self.assertEqual(run[-1], 0)


class TestShooting(unittest.TestCase):
    def test_percentages_shrink_toward_the_league(self) -> None:
        app = pd.DataFrame(
            {
                "player_id": [1, 2],
                "game_id": ["001", "002"],
                "game_date": pd.to_datetime(["2024-11-01", "2024-11-01"]),
                "minutes": [30.0, 30.0],
                **{c: [0, 0] for c in ("pts", "reb", "ast")},
                "fg2m": [10, 0], "fg2a": [10, 10], "fg3m": [0, 0], "fg3a": [0, 0],
                "ftm": [0, 0], "fta": [0, 0],
            }
        )  # fmt: skip
        targets = pd.DataFrame(
            {
                "game_id": ["003", "003"],
                "player_id": [1, 2],
                "game_date": pd.to_datetime(["2024-11-03", "2024-11-03"]),
                "exp_min": [30.0, 30.0],
            }
        )
        state = px.player_state_frame(targets, app).set_index("player_id")
        prior = px.SHOT_PRIORS["fg2"]
        # the league made 10 of 20 two-pointers; one player 10 of 10, the other 0 of 10
        self.assertAlmostEqual(
            float(state["fg2_pct_stab"].to_dict()[1]), (10 + prior * 0.5) / (10 + prior)
        )
        self.assertAlmostEqual(
            float(state["fg2_pct_stab"].to_dict()[2]), (0 + prior * 0.5) / (10 + prior)
        )


if __name__ == "__main__":
    unittest.main()
