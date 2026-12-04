"""Tests for src.warehouse.player_platinum: the allowlist, the views and the team columns."""

from __future__ import annotations

import unittest

from src.features.player_feature_sets import PLAYER_ALL_COLUMNS, PLAYER_IDENTIFIER_COLUMNS
from src.warehouse import player_platinum as pp


class TestAllowlist(unittest.TestCase):
    def test_identifiers_come_first_and_the_spine_column_is_left_out(self) -> None:
        columns = ["game_id", "player_id", "played", "exp_min", "future_stat", "game_date"]
        allowed = pp.player_feature_columns(columns)
        self.assertEqual(allowed[:3], ["game_id", "game_date", "player_id"])
        self.assertNotIn("played", allowed)
        self.assertIn("exp_min", allowed)

    def test_the_labels_never_enter_the_allowlist(self) -> None:
        columns = [*pp.PLAYER_SAFE_ID_COLUMNS, *PLAYER_ALL_COLUMNS, "played"]
        allowed = set(pp.player_feature_columns(columns))
        for label in ("pts", "reb", "ast", "pra", "min_actual", "overtimes"):
            self.assertNotIn(label, allowed)

    def test_the_safe_identifiers_match_the_guard(self) -> None:
        self.assertEqual(set(pp.PLAYER_SAFE_ID_COLUMNS), set(PLAYER_IDENTIFIER_COLUMNS))


class TestViews(unittest.TestCase):
    def test_the_training_view_reads_the_labels_from_the_box_score(self) -> None:
        training, inference = pp.serving_views_sql(["game_id", "exp_min"])
        for label in ("l.pts", "l.reb", "l.ast", "min_actual", "overtimes"):
            self.assertIn(label, training)
        self.assertIn("WHERE f.played", training)
        self.assertIn("NOT f.played", inference)
        self.assertNotIn("l.pts", inference)


class TestTeamColumns(unittest.TestCase):
    def test_no_odds_table_is_joined(self) -> None:
        sql = pp.player_platinum_sql(["opp_reb_per100"], has_upcoming=True)
        self.assertNotIn("odds", sql.lower())
        self.assertNotIn("prop_lines", sql)

    def test_team_columns_are_the_players_side_and_the_opponents(self) -> None:
        sides = {column.side for column in pp.TEAM_COLUMNS}
        self.assertEqual(sides, {"team", "opp"})
        outputs = [column.output for column in pp.TEAM_COLUMNS]
        self.assertEqual(len(outputs), len(set(outputs)))
        self.assertTrue(
            all(o.startswith(c.side) for c, o in zip(pp.TEAM_COLUMNS, outputs, strict=True))
        )

    def test_every_output_is_a_known_model_input(self) -> None:
        produced = {column.output for column in pp.TEAM_COLUMNS}
        self.assertTrue(produced <= set(PLAYER_ALL_COLUMNS))

    def test_allowed_columns_are_renamed(self) -> None:
        self.assertEqual(pp.allowed_output("opp_reb_per100"), "allowed_reb_per100")
        self.assertEqual(
            pp.allowed_output("rebound_chances_per100_r15"), "allowed_rebound_chances_per100_r15"
        )

    def test_the_sql_joins_the_opponent_for_every_team_table(self) -> None:
        sql = pp.player_platinum_sql(["opp_reb_per100"], has_upcoming=False)
        self.assertIn("p.opponent_team_id", sql)
        self.assertIn("allowed_reb_per100", sql)


class TestOptionalJoins(unittest.TestCase):
    def test_nothing_is_joined_unless_asked(self) -> None:
        sql = pp.player_platinum_sql(["opp_reb_per100"], has_upcoming=False)
        self.assertNotIn("player_bayes_rates", sql)
        self.assertNotIn("game_kalman", sql)

    def test_optional_tables_join_on_their_keys_and_add_their_columns(self) -> None:
        sql = pp.player_platinum_sql(
            ["opp_reb_per100"], has_upcoming=False, optional=pp.OPTIONAL_JOINS
        )
        self.assertIn("LEFT JOIN gold.player_bayes_rates AS x0 ON x0.game_id = p.game_id", sql)
        self.assertIn("x0.player_id = p.player_id", sql)
        self.assertIn("x0.bayes_pts_rate", sql)
        self.assertIn("LEFT JOIN gold.game_kalman AS x1 ON x1.game_id = p.game_id", sql)
        self.assertIn("ELSE -x1.kalman_margin END AS team_kalman_margin", sql)

    def test_the_sql_makes_every_engineered_and_kalman_column(self) -> None:
        from src.features.player_feature_sets import ENGINEERED_COLUMNS, KALMAN_PLAYER_COLUMNS

        sql = pp.player_platinum_sql(["opp_reb_per100"], False, pp.OPTIONAL_JOINS)
        for column in ENGINEERED_COLUMNS:
            self.assertIn(f"AS {column}", sql)
        outputs = {
            select.split(" AS ")[-1] for extra in pp.OPTIONAL_JOINS for select in extra.selects
        }
        self.assertTrue(set(KALMAN_PLAYER_COLUMNS) <= outputs)

    def test_engineered_sums_are_ordered_for_reproducibility(self) -> None:
        sql = pp.player_platinum_sql(["opp_reb_per100"], False, pp.OPTIONAL_JOINS)
        self.assertIn("ORDER BY player_id)", sql)

    def test_a_deep_bench_appearance_never_enters_a_total_or_a_share(self) -> None:
        import duckdb
        import pandas as pd

        def base(extra: str) -> str:
            rows = [
                "SELECT 'g' AS game_id, 1 AS team_id, 2 AS opponent_team_id, 10 AS player_id,"
                " DATE '2024-01-01' AS game_date, 30.0 AS exp_min, 0.5 AS bayes_pts_rate,"
                " 0.2 AS bayes_reb_rate, 0.1 AS bayes_ast_rate, 98.0 AS team_pace,"
                " 100.0 AS opp_pace, 40.0 AS abs_elo_diff",
                "SELECT 'g', 1, 2, 11, DATE '2024-01-01', 20.0, 0.4, 0.1, 0.2, 98.0, 100.0, 40.0",
            ]
            return " UNION ALL ".join([*rows, *([extra] if extra else [])])

        bench = "SELECT 'g', 1, 2, 12, DATE '2024-01-01', 4.0, 0.6, 0.3, 0.1, 98.0, 100.0, 40.0"
        connection = duckdb.connect(":memory:")
        without = connection.execute(pp.engineered_sql(base(""))).fetchdf()
        with_bench = connection.execute(pp.engineered_sql(base(bench))).fetchdf()
        rotation = with_bench[with_bench["player_id"].isin([10, 11])].reset_index(drop=True)
        columns = [c for c in without.columns if c.startswith("eng_")]
        pd.testing.assert_frame_equal(
            without.sort_values("player_id")[columns].reset_index(drop=True),
            rotation.sort_values("player_id")[columns].reset_index(drop=True),
        )

    def test_outputs_are_unique(self) -> None:
        outputs = [
            select.split(" AS ")[-1].split(".")[-1]
            for extra in pp.OPTIONAL_JOINS
            for select in extra.selects
        ]
        self.assertEqual(len(outputs), len(set(outputs)))


class TestTruncationKeys(unittest.TestCase):
    def test_player_rows_are_matched_by_player_not_by_position(self) -> None:
        import pandas as pd

        from src.analysis.truncation_check import differing_cells

        live = pd.DataFrame(
            {
                "game_id": ["g", "g"],
                "team_id": [1, 1],
                "player_id": [10, 11],
                "game_date": [pd.Timestamp("2024-01-01")] * 2,
                "exp_min": [30.0, 20.0],
            }
        )
        rebuilt = live.iloc[::-1].reset_index(drop=True)
        self.assertEqual(differing_cells(live, rebuilt, pd.Timestamp("2024-01-02").date()), 0)
        moved = rebuilt.copy()
        moved["exp_min"] = [20.0, 31.0]
        self.assertEqual(differing_cells(live, moved, pd.Timestamp("2024-01-02").date()), 1)

    def test_position_rows_are_matched_by_bucket(self) -> None:
        import pandas as pd

        from src.analysis.truncation_check import differing_cells

        live = pd.DataFrame(
            {
                "game_id": ["g"] * 3,
                "team_id": [1] * 3,
                "bucket": [0, 1, 2],
                "game_date": [pd.Timestamp("2024-01-01")] * 3,
                "pos_pts_allowed": [0.1, 0.2, 0.3],
            }
        )
        rebuilt = live.iloc[::-1].reset_index(drop=True)
        self.assertEqual(differing_cells(live, rebuilt, pd.Timestamp("2024-01-02").date()), 0)

    def test_the_player_tables_are_checked_for_leaks(self) -> None:
        from src.analysis.truncation_check import BUILDERS

        self.assertEqual(BUILDERS["gold.player_game_features"][1], 0)
        self.assertEqual(BUILDERS["gold.team_allowed"][1], 1)


if __name__ == "__main__":
    unittest.main()
