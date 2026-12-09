"""Tests for the tracking load, its features (ideas 138, 139) and the batch's registration."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import pandas as pd

from src.features import player_tracking as pt
from src.features.player_feature_sets import EXTRA_GROUPS
from src.modeling import prop_model as pm
from src.nba import load_tracking as lt
from src.nba.fetch_game_detail import raw_path, write_payload
from src.warehouse.warehouse_meta import DataQualityError


def _player(player_id: int, minutes: str, assists: int = 2) -> dict[str, Any]:
    statistics: dict[str, Any] = {name: 4 for name in lt.STATISTICS}
    statistics |= {"minutes": minutes, "assists": assists}
    return {"personId": player_id, "statistics": statistics}


def _payload(*players: dict[str, Any]) -> dict[str, Any]:
    return {"boxScorePlayerTrack": {"homeTeam": {"teamId": 1, "players": list(players)}}}


def _warehouse(box_assists: int = 2) -> duckdb.DuckDBPyConnection:
    connection = duckdb.connect()
    connection.execute("CREATE SCHEMA silver; CREATE SCHEMA bronze")
    connection.execute(
        "CREATE TABLE silver.games AS SELECT 2024 AS season, '001' AS game_id, 90 AS home_score"
    )
    connection.execute(
        "CREATE TABLE bronze.nba_player_game_log AS "
        f"SELECT '001' AS game_id, 10 AS player_id, {box_assists} AS ast"
    )
    return connection


class TestLoad(unittest.TestCase):
    def test_minutes_and_players_who_never_played(self) -> None:
        frame = lt.tracking_frame(_payload(_player(10, "36:30"), _player(11, "0:00")), "001")
        self.assertEqual(frame["player_id"].tolist(), [10])
        self.assertAlmostEqual(float(frame["minutes"].iloc[0]), 36.5)
        self.assertTrue(lt.tracking_frame({}, "001").empty)

    def _load(self, box_assists: int) -> duckdb.DuckDBPyConnection:
        connection = _warehouse(box_assists)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            write_payload(raw_path(root, 2024, "001", "tracking"), _payload(_player(10, "30:00")))
            lt.load_tracking(connection, root)
        return connection

    def test_loads_rows_that_agree_with_the_box_score(self) -> None:
        connection = self._load(box_assists=2)
        self.assertEqual(lt.box_agreement(connection), (1.0, 1.0))

    def test_assists_that_disagree_roll_the_load_back(self) -> None:
        with self.assertRaises(DataQualityError):
            self._load(box_assists=9)


def _app(night_level: float = 1.0) -> pd.DataFrame:
    """Two games of two players; player 1 has three quarters of the chances.

    ``night_level`` scales every tracking count of the second game.
    """
    rows = []
    for game, (day, level) in enumerate((("2024-11-01", 1.0), ("2024-11-03", night_level))):
        for player, chances in ((1, 12.0), (2, 4.0)):
            rows.append(
                {
                    "player_id": player, "game_id": f"00{game}", "game_date": pd.Timestamp(day),
                    "minutes": 30.0, "reb_chances": chances * level,
                    "oreb_chances": chances * level / 4, "dreb_chances": chances * level * 3 / 4,
                    "touches": 40.0, "passes": 30.0, "hockey_ast": 1.0, "reb": chances / 2,
                    "ast": 3.0, "uncontested_fga": 5.0, "tracked_fga": 10.0,
                }
            )  # fmt: skip
    return pd.DataFrame(rows).sort_values(["player_id", "game_date"], ignore_index=True)


def _targets(*days: str) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "game_id": f"T{index}", "player_id": 1, "team_id": 7, "opponent_team_id": 8,
                "game_date": pd.Timestamp(day), "exp_min": 30.0, "fga_per36_20": 12.0,
                "fg3a_rate20": 0.5, "fg2_pct_stab": 0.5, "fg3_pct_stab": 0.4,
            }
            for index, day in enumerate(days)
        ]
    )  # fmt: skip


def _team_games() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "team_id": [7, 8],
            "game_date": pd.to_datetime(["2024-11-01", "2024-11-01"]),
            "game_reb": [80.0, 96.0],
            "ast": [24.0, 20.0],
        }
    )


def _at(frame: pd.DataFrame, key: object, column: str) -> float:
    return float(frame[column].to_dict()[key])


class TestFeatures(unittest.TestCase):
    def test_an_index_compares_him_with_the_average_player_that_night(self) -> None:
        last = pt.index_state(_app()).query("player_id == 1").iloc[-1]
        self.assertAlmostEqual(last["trk_reb_chance_idx"], 1.5)
        self.assertAlmostEqual(last["trk_pass_idx"], 1.0)
        self.assertAlmostEqual(last["trk_reb_conv_idx"], 1.0)

    def test_a_night_recorded_at_another_level_changes_nothing(self) -> None:
        columns = [*pt.MINUTE_INDEXES]
        np.testing.assert_allclose(
            pt.index_state(_app(night_level=0.6))[columns], pt.index_state(_app())[columns]
        )

    def test_a_game_never_reads_its_own_date(self) -> None:
        frame = pt.tracking_features(
            _targets("2024-11-01", "2024-11-03"), _app(), _team_games()
        ).set_index("game_id")
        self.assertTrue(np.isnan(_at(frame, "T0", "trk_reb_chance_idx")))
        self.assertTrue(np.isnan(_at(frame, "T0", "trk_exp_game_reb")))
        self.assertAlmostEqual(_at(frame, "T1", "trk_exp_game_reb"), 88.0)
        # 1.5 x the chances x average conversion x 88 rebounds over 480 player-minutes x 30
        self.assertAlmostEqual(_at(frame, "T1", "trk_reb_proj"), 1.5 * 88 / 480 * 30)

    def test_teammates_efg_leaves_the_player_out(self) -> None:
        rows = _targets("2024-11-03", "2024-11-03").assign(game_id="G", player_id=np.array([1, 2]))
        rows["fg2_pct_stab"] = [0.5, 0.6]
        rows["fg3_pct_stab"] = [0.4, 0.4]
        efg = pt.teammates_efg(rows)
        self.assertAlmostEqual(efg[0], 0.5 * 0.6 + 1.5 * 0.5 * 0.4)
        self.assertAlmostEqual(efg[1], 0.5 * 0.5 + 1.5 * 0.5 * 0.4)


class TestRegistration(unittest.TestCase):
    def test_every_market_adds_tracking_to_its_adopted_model(self) -> None:
        for market in pm.MARKETS.values():
            adopted = pm.candidate(pm.ADOPTED_BEFORE_TRACKING[market.name])
            batch = pm.tracking_batch_candidates(market)
            self.assertEqual(len(batch), len(pm.TRACKING_GROUPS[market.name]))
            for challenger in batch:
                base, group = challenger.feature_set.rsplit("+", 1)
                self.assertEqual(base, adopted.feature_set)
                self.assertIn(group, pm.TRACKING_GROUPS[market.name])
                self.assertEqual(challenger.dispersion, adopted.dispersion)

    def test_the_groups_cover_the_table(self) -> None:
        self.assertEqual(set(EXTRA_GROUPS["tracking"]), set(pt.TRACKING_COLUMNS))
        self.assertTrue(set(EXTRA_GROUPS["trk_rebounding"]) <= set(pt.TRACKING_COLUMNS))
        self.assertTrue(set(EXTRA_GROUPS["trk_playmaking"]) <= set(pt.TRACKING_COLUMNS))


if __name__ == "__main__":
    unittest.main()
