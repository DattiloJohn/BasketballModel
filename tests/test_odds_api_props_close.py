"""Tests for src.odds.odds_api_props_close: main lines, the consensus, the rules and settlement."""

from __future__ import annotations

import unittest

import duckdb
import pandas as pd

from src.odds import odds_api_props_close as close

HOME, AWAY = 10, 20
PLAYER = 7
CUTOFF = "2024-01-10 19:00:00-05"
FRESH = "2024-01-10 18:55:00-05"
STALE = "2024-01-10 17:30:00-05"
OLDER = "2024-01-10 18:10:00-05"


def _connection(
    box: list[tuple[int, float, int, int, int]] | None = None,
) -> duckdb.DuckDBPyConnection:
    """A warehouse with one game, one matched player and his box score (min, pts, reb, ast)."""
    connection = duckdb.connect()
    for schema in ("bronze", "silver", "platinum"):
        connection.execute(f"CREATE SCHEMA {schema}")
    connection.execute("""
        CREATE TABLE silver.odds_api_player_prop_prices (
            game_id VARCHAR, market_key VARCHAR, player_name VARCHAR, bookmaker_key VARCHAR,
            offset_minutes INTEGER, point DOUBLE, line_copy INTEGER, outcome_name VARCHAR,
            price INTEGER, snapshot_ts TIMESTAMPTZ, cutoff_ts TIMESTAMPTZ, paired BOOLEAN)""")
    connection.execute("""
        CREATE TABLE silver.odds_api_player_prop_players (
            game_id VARCHAR, player_name VARCHAR, season INTEGER, player_id BIGINT,
            team_id BIGINT, match_method VARCHAR, n_candidates INTEGER, played_in_game BOOLEAN)""")
    connection.execute(f"""
        CREATE TABLE silver.games AS SELECT 'G1' AS game_id, DATE '2024-01-10' AS game_date,
            CAST(2023 AS SMALLINT) AS season, {HOME} AS home_team_id, {AWAY} AS away_team_id""")
    connection.execute(
        "CREATE TABLE bronze.nba_player_game_log (game_id VARCHAR, player_id BIGINT, "
        "team_id BIGINT, min DOUBLE, pts INTEGER, reb INTEGER, ast INTEGER)"
    )
    connection.execute(
        "CREATE TABLE bronze.nba_player_advanced (game_id VARCHAR, player_id BIGINT, min DOUBLE)"
    )
    for minutes, points, rebounds, assists, player in box or [(30, 25, 6, 4, PLAYER)]:
        connection.execute(
            f"INSERT INTO bronze.nba_player_game_log VALUES ('G1', {player}, {HOME}, {minutes}, "
            f"{points}, {rebounds}, {assists})"
        )
    connection.execute(
        f"INSERT INTO silver.odds_api_player_prop_players VALUES "
        f"('G1', 'Pat Player', 2023, {PLAYER}, {HOME}, 'played_in_game', 1, TRUE)"
    )
    return connection


def _pair(
    connection: duckdb.DuckDBPyConnection,
    book: str,
    point: float,
    over: int,
    under: int,
    *,
    market: str = "player_points",
    name: str = "Pat Player",
    offset: int = 0,
    snapshot: str = FRESH,
    copy: int = 0,
    paired: bool = True,
) -> None:
    for side, price in (("Over", over), ("Under", under)):
        connection.execute(
            "INSERT INTO silver.odds_api_player_prop_prices VALUES "
            f"('G1', '{market}', '{name}', '{book}', {offset}, {point}, {copy}, '{side}', "
            f"{price}, TIMESTAMPTZ '{snapshot}', TIMESTAMPTZ '{CUTOFF}', {paired})"
        )


def _build(connection: duckdb.DuckDBPyConnection) -> tuple[pd.DataFrame, pd.DataFrame]:
    connection.execute(f"CREATE TABLE {close.BOOK_LINES_TABLE} AS {close.book_lines_sql()}")
    connection.execute(f"CREATE TABLE {close.LINES_TABLE} AS {close.prop_lines_sql()}")
    return (
        connection.execute(f"SELECT * FROM {close.BOOK_LINES_TABLE}").df(),
        connection.execute(f"SELECT * FROM {close.LINES_TABLE}").df(),
    )


class TestBookLines(unittest.TestCase):
    def test_a_ladder_resolves_to_the_line_nearest_a_coin_flip(self) -> None:
        connection = _connection()
        _pair(connection, "betrivers", 18.5, -250, 190)
        _pair(connection, "betrivers", 22.5, -105, -115)
        _pair(connection, "betrivers", 26.5, 200, -270)
        books, _ = _build(connection)
        self.assertEqual(books["point"].tolist(), [22.5])
        self.assertEqual(int(books["n_lines_offered"].iloc[0]), 3)

    def test_unpaired_extreme_and_overpriced_rows_are_dropped(self) -> None:
        connection = _connection()
        _pair(connection, "unpaired", 20.5, -110, -110, paired=False)
        _pair(connection, "extreme", 20.5, -100000, 5000)
        _pair(connection, "margin", 20.5, -300, -300)
        _pair(connection, "good", 20.5, -110, -110)
        books, _ = _build(connection)
        self.assertEqual(books["bookmaker_key"].tolist(), ["good"])

    def test_a_line_listed_twice_keeps_the_copy_with_the_lowest_overround(self) -> None:
        connection = _connection()
        _pair(connection, "dup", 20.5, -125, -105, copy=0)
        _pair(connection, "dup", 20.5, -110, -110, copy=1)
        books, _ = _build(connection)
        self.assertEqual(len(books), 1)
        self.assertEqual(int(books["over_price"].iloc[0]), -110)

    def test_a_stale_close_falls_back_to_an_earlier_fresh_enough_snapshot(self) -> None:
        connection = _connection()
        _pair(connection, "late", 20.5, -110, -110, offset=0, snapshot=STALE)
        _pair(connection, "late", 21.5, -110, -110, offset=30, snapshot=OLDER)
        books, _ = _build(connection)
        self.assertEqual(books["point"].tolist(), [21.5])
        self.assertTrue(bool(books["fallback"].iloc[0]))

    def test_a_snapshot_too_old_for_any_rule_is_dropped(self) -> None:
        connection = _connection()
        _pair(connection, "ancient", 20.5, -110, -110, offset=0, snapshot=STALE)
        books, _ = _build(connection)
        self.assertTrue(books.empty)

    def test_ambiguous_and_league_wide_names_are_excluded(self) -> None:
        connection = _connection()
        connection.execute(
            "INSERT INTO silver.odds_api_player_prop_players VALUES "
            "('G1', 'Amb Player', 2023, NULL, NULL, 'ambiguous', 2, FALSE), "
            "('G1', 'League Guy', 2023, 99, NULL, 'league_season', 1, FALSE)"
        )
        _pair(connection, "x", 10.5, -110, -110, name="Amb Player")
        _pair(connection, "x", 10.5, -110, -110, name="League Guy")
        books, _ = _build(connection)
        self.assertTrue(books.empty)


class TestConsensus(unittest.TestCase):
    def test_the_line_most_books_post_is_the_consensus(self) -> None:
        connection = _connection()
        for book in ("a", "b", "c"):
            _pair(connection, book, 20.5, -110, -110)
        _pair(connection, "d", 21.5, -110, -110)
        _, lines = _build(connection)
        self.assertEqual(float(lines["consensus_line"].iloc[0]), 20.5)
        self.assertEqual(int(lines["n_books"].iloc[0]), 4)
        self.assertEqual(int(lines["n_books_at_line"].iloc[0]), 3)
        self.assertEqual(float(lines["line_spread"].iloc[0]), 1.0)

    def test_a_tie_goes_to_the_line_nearest_the_median_then_the_lower(self) -> None:
        connection = _connection()
        _pair(connection, "a", 20.5, -110, -110)
        _pair(connection, "b", 21.5, -110, -110)
        _, lines = _build(connection)
        self.assertEqual(float(lines["consensus_line"].iloc[0]), 20.5)

    def test_the_median_no_vig_probability_is_used(self) -> None:
        connection = _connection()
        _pair(connection, "a", 20.5, -110, -110)
        _pair(connection, "b", 20.5, -130, 100)
        _pair(connection, "c", 20.5, -120, -100)
        _, lines = _build(connection)
        row = lines.iloc[0]
        self.assertTrue(0.5 < float(row["p_over_novig"]) < 0.6)
        self.assertEqual(float(row["best_over_american"]), -110)
        self.assertEqual(row["best_over_book"], "a")

    def test_an_outlier_book_is_flagged_and_left_out(self) -> None:
        connection = _connection()
        for book in ("a", "b"):
            _pair(connection, book, 20.5, -110, -110)
        _pair(connection, "c", 20.5, -110, -110)
        _pair(connection, "wild", 20.5, -900, 600)
        _, lines = _build(connection)
        row = lines.iloc[0]
        self.assertEqual(int(row["n_outliers"]), 1)
        self.assertAlmostEqual(float(row["p_over_novig"]), 0.5, places=3)


class TestSettlement(unittest.TestCase):
    def test_the_stat_that_settles_each_market(self) -> None:
        connection = _connection()
        for market in close.MARKET_STATS:
            _pair(connection, "a", 10.5, -110, -110, market=market)
        _, lines = _build(connection)
        actual = lines.set_index("market_key")["actual"].to_dict()
        self.assertEqual(actual["player_points"], 25)
        self.assertEqual(actual["player_rebounds"], 6)
        self.assertEqual(actual["player_assists"], 4)
        self.assertEqual(actual["player_points_rebounds_assists"], 35)

    def test_over_under_and_push(self) -> None:
        connection = _connection()
        _pair(connection, "a", 20.5, -110, -110, market="player_points")
        _pair(connection, "a", 30.5, -110, -110, market="player_points", name="Pat Player")
        _, lines = _build(connection)
        self.assertEqual(lines["outcome"].tolist(), ["over"])
        connection = _connection()
        _pair(connection, "a", 25.0, -110, -110)
        _, lines = _build(connection)
        self.assertEqual(lines["outcome"].tolist(), ["push"])

    def test_a_player_who_did_not_play_voids_the_bet(self) -> None:
        connection = _connection(box=[(0, 0, 0, 0, PLAYER)])
        _pair(connection, "a", 20.5, -110, -110)
        _, lines = _build(connection)
        self.assertEqual(lines["outcome"].tolist(), ["void"])
        self.assertFalse(bool(lines["played"].iloc[0]))

    def test_a_game_with_no_box_score_is_unsettled(self) -> None:
        connection = _connection()
        connection.execute("DELETE FROM bronze.nba_player_game_log")
        _pair(connection, "a", 20.5, -110, -110)
        _, lines = _build(connection)
        self.assertTrue(pd.isna(lines["played"].iloc[0]))
        self.assertTrue(pd.isna(lines["outcome"].iloc[0]))


class TestGates(unittest.TestCase):
    def test_a_clean_build_passes_every_gate(self) -> None:
        connection = _connection()
        for book in ("a", "b", "c"):
            _pair(connection, book, 20.5, -110, -110)
        _build(connection)
        rules = close.quality_rules(connection)
        self.assertTrue(all(rule.passed for rule in rules), [r for r in rules if not r.passed])

    def test_rule_report_counts_what_was_removed(self) -> None:
        connection = _connection()
        _pair(connection, "extreme", 20.5, -100000, 5000)
        _pair(connection, "good", 20.5, -110, -110)
        _build(connection)
        report = close.rule_report(connection).set_index("check")["rows"]
        self.assertEqual(int(report["book main lines kept"]), 1)
        self.assertEqual(int(report["consensus lines"]), 1)


if __name__ == "__main__":
    unittest.main()
