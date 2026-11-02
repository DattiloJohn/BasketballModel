"""Tests for src.features.lineup_metrics: the projected lineup's last-14 metrics and team defence."""

from __future__ import annotations

import unittest
from datetime import date, timedelta

import duckdb
import numpy as np
import pandas as pd

from src.features import lineup_metrics as lm
from src.nba import fetch_advanced_logs as fal
from src.nba import fetch_game_logs as fgl
from src.warehouse import warehouse
from tests.support import game_rows, load_league

A, B = 1610612737, 1610612738
STAR, ROLE = 1, 2
FIRST_DAY = date(2024, 11, 1)


def _game_id(index: int) -> str:
    return f"{index:03d}"


def _player(
    index: int, player_id: int, minutes: float, fgm: int, fga: int, fg3m: int, tov: int
) -> dict[str, object]:
    row: dict[str, object] = {column: 0 for column in fgl.stored_columns("player")}
    row.update(
        player_id=player_id, player_name=f"P{player_id}", team_id=A, game_id=_game_id(index),
        game_date=str(FIRST_DAY + timedelta(days=2 * index)), min=minutes,
        fgm=fgm, fga=fga, fg3m=fg3m, fg3a=fg3m, tov=tov, ast=4, pts=2 * fgm + fg3m,
        season=2024, season_type="Regular Season", team_abbreviation="T", team_name="T",
        season_id="22024", matchup="T vs. U", wl="W",
    )  # fmt: skip
    return row


def _star(index: int, fgm: int = 10) -> dict[str, object]:
    return _player(index, STAR, 36, fgm, 20, 2, 2)


def _role(index: int) -> dict[str, object]:
    return _player(index, ROLE, 24, 4, 10, 0, 1)


def _build(games: int, players: list[dict[str, object]], window: int = 14) -> pd.DataFrame:
    """A plays B every other day from 2024-11-01; A's ``window``-game lineup rows by game_id."""
    connection = duckdb.connect()
    load_league(
        connection,
        [
            game_rows(
                _game_id(index),
                A,
                B,
                110,
                100,
                game_date=str(FIRST_DAY + timedelta(days=2 * index)),
            )
            for index in range(games)
        ],
    )
    fgl.load_into(connection, "player", pd.DataFrame(players))
    connection.execute(fal.create_sql(fal.measure("player_advanced")))
    spine = warehouse.game_spine_sql().split("UNION ALL")[0]
    frame = connection.execute(lm.lineup_metrics_sql(spine, window=window)).df()
    return frame[frame["team_id"] == A].set_index("game_id")


def _value(frame: pd.DataFrame, game: int, column: str) -> float:
    return float(frame[column].to_dict()[_game_id(game)])


class TestProjectedLineup(unittest.TestCase):
    def test_the_opener_has_no_history_and_later_games_read_earlier_ones(self) -> None:
        players = [p for index in range(3) for p in (_star(index), _role(index))]
        frame = _build(3, players)
        self.assertTrue(np.isnan(_value(frame, 0, "lineup14_efg_pct")))
        # star 36 min of (10 FGM, 20 FGA, 2 3PM), role 24 min of (4, 10, 0): per-minute rates
        # times expected minutes give the projected box (10 + 4 FGM, 20 + 10 FGA, 2 3PM)
        self.assertAlmostEqual(_value(frame, 1, "lineup14_efg_pct"), (14 + 1) / 30)
        self.assertAlmostEqual(_value(frame, 1, "lineup14_ast_to"), 8 / 3)

    def test_tonights_box_score_never_enters(self) -> None:
        quiet = [_star(0), _role(0), _star(1, fgm=0), _role(1)]
        loud = [_star(0), _role(0), _star(1, fgm=20), _role(1)]
        self.assertAlmostEqual(
            _value(_build(2, quiet), 1, "lineup14_efg_pct"),
            _value(_build(2, loud), 1, "lineup14_efg_pct"),
        )

    def test_a_missing_player_leaves_the_projected_lineup(self) -> None:
        players = [_star(0), _role(0), _star(1), _role(1), _role(2)]  # the star sits game 2
        frame = _build(3, players)
        self.assertAlmostEqual(_value(frame, 2, "lineup14_efg_pct"), 4 / 10)

    def test_only_each_players_last_14_games_count(self) -> None:
        cold = [_star(index, fgm=2) for index in range(2)]
        hot = [_star(index, fgm=10) for index in range(2, 16)]
        frame = _build(17, [*cold, *hot, _star(16)])
        self.assertAlmostEqual(_value(frame, 16, "lineup14_efg_pct"), 11 / 20)
        self.assertLess(_value(frame, 15, "lineup14_efg_pct"), 11 / 20)

    def test_the_10_game_window_forgets_games_the_14_game_window_keeps(self) -> None:
        cold = [_star(index, fgm=2) for index in range(6)]
        hot = [_star(index, fgm=10) for index in range(6, 16)]
        players = [*cold, *hot, _star(16)]
        ten = _build(17, players, window=10)
        fourteen = _build(17, players, window=14)
        self.assertAlmostEqual(_value(ten, 16, "lineup10_efg_pct"), 11 / 20)  # the last 10 are hot
        self.assertLess(_value(fourteen, 16, "lineup14_efg_pct"), 11 / 20)  # 4 cold games count

    def test_columns_are_named_for_the_window(self) -> None:
        players = [p for index in range(3) for p in (_star(index), _role(index))]
        ten, fourteen = _build(3, players, window=10), _build(3, players)
        self.assertEqual(list(ten.columns), [c.replace("14", "10") for c in fourteen.columns])
        self.assertEqual(lm.TABLES[10], "gold.team_lineup10_metrics")
        self.assertEqual(lm.named_for_window("lineup14_per", 14), "lineup14_per")
        self.assertEqual(lm.named_for_window("team14_drb_pct", 10), "team10_drb_pct")

    def test_per_and_win_shares_need_a_previous_season(self) -> None:
        frame = _build(3, [p for index in range(3) for p in (_star(index), _role(index))])
        self.assertTrue(frame["lineup14_per"].isna().all())
        self.assertTrue(frame["lineup14_ws48"].isna().all())


class TestTeamDefence(unittest.TestCase):
    def test_opponent_shooting_over_the_teams_earlier_games(self) -> None:
        frame = _build(3, [_role(0)])
        # B (away) shoots 35 of 90 with 12 threes in every game (tests.support.game_rows)
        self.assertTrue(np.isnan(_value(frame, 0, "team14_opp_efg_pct")))
        self.assertAlmostEqual(_value(frame, 2, "team14_opp_efg_pct"), (35 + 6) / 90)
        self.assertAlmostEqual(_value(frame, 2, "team14_drb_pct"), 100 * 33 / (33 + 10))


class TestFormulas(unittest.TestCase):
    def test_possessions_and_pie(self) -> None:
        row = {
            "fga": 85.0, "fta": 20.0, "oreb": 10.0, "dreb": 33.0, "fgm": 35.0, "tov": 13.0,
            "o_fga": 90.0, "o_fta": 20.0, "o_oreb": 10.0, "o_dreb": 33.0, "o_fgm": 35.0,
            "o_tov": 13.0,
        }  # fmt: skip
        columns = ", ".join(f"{value} AS {name}" for name, value in row.items())
        connection = duckdb.connect()
        own = 85 + 0.4 * 20 - 1.07 * (10 / 43) * 50 + 13
        other = 90 + 0.4 * 20 - 1.07 * (10 / 43) * 55 + 13
        poss = connection.execute(
            f"SELECT {lm.possessions_sql('', 'o_')} FROM (SELECT {columns})"
        ).fetchone()
        assert poss is not None
        self.assertAlmostEqual(float(poss[0]), 0.5 * (own + other))
        pie = connection.execute(
            f"SELECT {lm.pie_sql('10', '{}')} FROM (SELECT 4 AS fgm, 2 AS ftm, 9 AS fga, 2 AS fta, "
            "5 AS dreb, 2 AS oreb, 3 AS ast, 1 AS stl, 2 AS blk, 3 AS pf, 2 AS tov)"
        ).fetchone()
        assert pie is not None
        self.assertAlmostEqual(float(pie[0]), 10 + 4 + 2 - 9 - 2 + 5 + 1 + 3 + 1 + 1 - 3 - 2)


if __name__ == "__main__":
    unittest.main()
