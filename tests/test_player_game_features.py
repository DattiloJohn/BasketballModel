"""Tests for src.features.player_game_features: who is a row, the leak guards and the role columns."""

from __future__ import annotations

import unittest

import duckdb
import pandas as pd

from src.features import player_game_features as pgf
from src.nba import fetch_game_logs as fgl
from src.warehouse import warehouse
from tests.support import game_rows, load_league

A, B = 1610612737, 1610612738
STAR, ROLE, BENCH = 1, 2, 3
DATES = {"001": "2024-11-01", "003": "2024-11-03", "005": "2024-11-05", "007": "2024-11-07"}
FEATURES = ["n_prior", "exp_min", "pts_g5", "pts_per36_season", "usg20", "min_sd10", "rating"]


def _player(
    game_id: str,
    player_id: int,
    team_id: int,
    minutes: float,
    points: int,
    *,
    season: int = 2024,
    date: str | None = None,
) -> dict[str, object]:
    row: dict[str, object] = {column: 0 for column in fgl.stored_columns("player")}
    row.update(
        player_id=player_id, player_name=f"P{player_id}", team_id=team_id, game_id=game_id,
        game_date=date or DATES[game_id], min=minutes, pts=points, fgm=points // 2, fga=points,
        reb=5, ast=3, season=season, season_type="Regular Season", team_abbreviation="T",
        team_name="T", season_id=f"2{season}", matchup="T vs. U", wl="W",
    )  # fmt: skip
    return row


def _league(
    players: list[dict[str, object]], extra_games: list[list[dict[str, object]]] | None = None
) -> duckdb.DuckDBPyConnection:
    """Four games of A against B (2024-11-01 to -07), A's players, and empty advanced/bio logs."""
    connection = duckdb.connect()
    games = [
        game_rows(f"00{day}", A, B, 110, 100, game_date=DATES[f"00{day}"]) for day in (1, 3, 5, 7)
    ]
    load_league(connection, games + (extra_games or []))
    fgl.load_into(connection, "player", pd.DataFrame(players))
    connection.execute("""
        CREATE TABLE bronze.nba_player_advanced (
            game_id VARCHAR, team_id BIGINT, game_date DATE, player_id BIGINT, min DOUBLE,
            off_rating DOUBLE, def_rating DOUBLE, net_rating DOUBLE, usg_pct DOUBLE, pie DOUBLE,
            poss DOUBLE, season INTEGER, season_type VARCHAR, fetched_at TIMESTAMPTZ)""")
    connection.execute("""
        CREATE TABLE bronze.nba_player_bio (
            season INTEGER, player_id BIGINT, player_name VARCHAR, team_id BIGINT, age DOUBLE,
            height_inches DOUBLE, weight_lbs DOUBLE, draft_year INTEGER, draft_number INTEGER,
            fetched_at TIMESTAMPTZ)""")
    return connection


def _add_upcoming(connection: duckdb.DuckDBPyConnection, absent: list[int] | None = None) -> None:
    connection.execute("""
        CREATE OR REPLACE TABLE silver.upcoming_games AS
        SELECT '009' AS game_id, DATE '2024-11-09' AS game_date,
               TIMESTAMP '2024-11-10 00:00' AS tipoff_utc, CAST(2024 AS SMALLINT) AS season,
               'Regular Season' AS season_type, 1610612737 AS home_team_id,
               1610612738 AS away_team_id, 'T37' AS home_team, 'T38' AS away_team,
               FALSE AS neutral_site
    """)
    connection.execute(
        "CREATE TABLE silver.injury_absences (game_id VARCHAR, team_id BIGINT, player_id BIGINT)"
    )
    for player in absent or []:
        connection.execute(f"INSERT INTO silver.injury_absences VALUES ('009', {A}, {player})")


def _regulars(game_id: str) -> list[dict[str, object]]:
    return [
        _player(game_id, STAR, A, 36, 30),
        _player(game_id, ROLE, A, 24, 10),
        _player(game_id, BENCH, A, 5, 2),
    ]


def build(connection: duckdb.DuckDBPyConnection, upcoming: bool = False) -> pd.DataFrame:
    """The table for team A's players (the spine includes upcoming games if ``upcoming``)."""
    spine = warehouse.game_spine_sql()
    if not upcoming:
        spine = spine.split("UNION ALL")[0]
    frame = connection.execute(pgf.player_game_features_sql(spine, upcoming)).df()
    return frame[frame["team_id"] == A].set_index(["game_id", "player_id"])


def _value(table: pd.DataFrame, game_id: str, player_id: int, column: str) -> float:
    return float(table[column].to_dict()[(game_id, player_id)])


class TestRows(unittest.TestCase):
    def test_every_appearance_with_minutes_has_one_row(self) -> None:
        players = [row for game in ("001", "003") for row in _regulars(game)]
        table = build(_league(players))
        self.assertEqual(len(table.loc["001"]), 3)
        self.assertEqual(len(table.loc["003"]), 3)
        self.assertTrue(table.index.is_unique)

    def test_a_zero_minute_row_is_not_a_player_game(self) -> None:
        players = [*_regulars("001"), _player("001", 4, A, 0, 0)]
        table = build(_league(players))
        self.assertNotIn(4, table.loc["001"].index)

    def test_a_debutant_has_no_history(self) -> None:
        table = build(_league(_regulars("001")))
        self.assertEqual(_value(table, "001", STAR, "n_prior"), 0)
        self.assertTrue(pd.isna(table.loc[("001", STAR), "exp_min"]))


class TestNoLeak(unittest.TestCase):
    def test_tonights_minutes_and_box_score_never_enter(self) -> None:
        history = [row for game in ("001", "003") for row in _regulars(game)]
        quiet = build(_league([*history, _player("005", STAR, A, 2, 0)]))
        loud = build(_league([*history, _player("005", STAR, A, 48, 60)]))
        quiet_row = quiet.reset_index().query("game_id == '005' and player_id == 1")
        loud_row = loud.reset_index().query("game_id == '005' and player_id == 1")
        pd.testing.assert_frame_equal(
            quiet_row[FEATURES].reset_index(drop=True), loud_row[FEATURES].reset_index(drop=True)
        )

    def test_exp_min_is_the_mean_of_earlier_appearances_only(self) -> None:
        players = [
            _player("001", STAR, A, 30, 10),
            _player("003", STAR, A, 40, 20),
            _player("005", STAR, A, 10, 5),
        ]
        table = build(_league(players))
        self.assertEqual(_value(table, "003", STAR, "exp_min"), 30.0)
        self.assertEqual(_value(table, "005", STAR, "exp_min"), 35.0)

    def test_two_builds_are_identical(self) -> None:
        players = [row for game in ("001", "003", "005") for row in _regulars(game)]
        pd.testing.assert_frame_equal(
            build(_league(players)).reset_index(), build(_league(players)).reset_index()
        )


class TestSeasons(unittest.TestCase):
    def test_season_to_date_resets_and_the_career_carries(self) -> None:
        new_season = [game_rows("101", A, B, 100, 90, game_date="2025-11-01", season=2025)]
        players = [
            *_regulars("001"),
            *_regulars("003"),
            _player("101", STAR, A, 30, 12, season=2025, date="2025-11-01"),
        ]
        connection = _league(players, new_season)
        spine = warehouse.game_spine_sql().split("UNION ALL")[0]
        frame = connection.execute(pgf.player_game_features_sql(spine)).df()
        opener = frame[(frame["game_id"] == "101") & (frame["player_id"] == STAR)].iloc[0]
        self.assertTrue(pd.isna(opener["min_season_mean"]))
        self.assertEqual(opener["n_prior"], 2)
        self.assertEqual(opener["exp_min"], 36.0)
        self.assertEqual(opener["player_rest_days"], pgf.MAX_REST_DAYS)


class TestTeammatesOut(unittest.TestCase):
    def test_a_missing_rotation_teammate_vacates_minutes_and_usage(self) -> None:
        players = [*_regulars("001"), *_regulars("003"), *_regulars("005")[1:]]
        table = build(_league(players))
        self.assertEqual(_value(table, "005", ROLE, "missing_teammates"), 1)
        self.assertEqual(_value(table, "005", ROLE, "vacated_minutes"), 36.0)
        self.assertGreater(_value(table, "005", ROLE, "vacated_pts"), 0)
        self.assertEqual(_value(table, "003", ROLE, "missing_teammates"), 0)

    def test_a_missing_bench_player_never_counts(self) -> None:
        players = [*_regulars("001"), *_regulars("003"), *_regulars("005")[:2]]
        table = build(_league(players))
        self.assertEqual(_value(table, "005", STAR, "missing_teammates"), 0)

    def test_the_star_missing_flag(self) -> None:
        players = [*_regulars("001"), *_regulars("003"), *_regulars("005")[1:]]
        table = build(_league(players))
        self.assertEqual(_value(table, "005", ROLE, "star_teammate_missing"), 1)
        self.assertEqual(_value(table, "003", ROLE, "star_teammate_missing"), 0)

    def test_the_starters_are_the_five_with_most_expected_minutes(self) -> None:
        players = [row for game in ("001", "003") for row in _regulars(game)]
        table = build(_league(players))
        self.assertEqual(_value(table, "003", STAR, "proj_starter"), 1)
        self.assertEqual(_value(table, "003", ROLE, "min_rank_on_team"), 2)


class TestTrades(unittest.TestCase):
    def test_a_traded_players_rates_follow_him_but_his_team_changes(self) -> None:
        players = [*_regulars("001"), *_regulars("003"), _player("005", STAR, B, 36, 30)]
        connection = _league(players)
        spine = warehouse.game_spine_sql().split("UNION ALL")[0]
        frame = connection.execute(pgf.player_game_features_sql(spine)).df()
        row = frame[(frame["game_id"] == "005") & (frame["player_id"] == STAR)].iloc[0]
        self.assertEqual(row["team_id"], B)
        self.assertEqual(row["n_prior"], 2)
        self.assertEqual(row["exp_min"], 36.0)
        self.assertEqual(row["team_tenure_games"], 0)


class TestUpcoming(unittest.TestCase):
    def test_upcoming_rows_are_the_pool_minus_the_injury_report(self) -> None:
        players = [row for game in ("001", "003") for row in _regulars(game)]
        connection = _league(players)
        _add_upcoming(connection, absent=[STAR])
        table = build(connection, upcoming=True)
        self.assertEqual(set(table.loc["009"].index), {ROLE, BENCH})
        self.assertEqual(_value(table, "009", ROLE, "vacated_minutes"), 36.0)
        self.assertFalse(table.loc["009"]["played"].any())

    def test_everyone_in_the_pool_plays_without_a_report(self) -> None:
        players = [row for game in ("001", "003") for row in _regulars(game)]
        connection = _league(players)
        _add_upcoming(connection)
        table = build(connection, upcoming=True)
        self.assertEqual(set(table.loc["009"].index), {STAR, ROLE, BENCH})

    def test_a_player_whose_bio_team_changed_is_dropped(self) -> None:
        players = [row for game in ("001", "003") for row in _regulars(game)]
        connection = _league(players)
        _add_upcoming(connection)
        connection.execute(
            f"INSERT INTO bronze.nba_player_bio VALUES (2024, {STAR}, 'P1', {B}, 30, 80, 200, "
            "2015, 10, NULL)"
        )
        table = build(connection, upcoming=True)
        self.assertNotIn(STAR, table.loc["009"].index)


if __name__ == "__main__":
    unittest.main()
