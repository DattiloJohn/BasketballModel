"""Tests for src.modeling.prop_predict: projections, fair lines and the timed saves."""

from __future__ import annotations

import unittest
from datetime import UTC, date, datetime, timedelta
from unittest.mock import patch

import duckdb
import numpy as np
import pandas as pd

from src.modeling import prop_distributions as dist
from src.modeling import prop_predict as pp
from src.warehouse import as_of

TIPOFF = datetime(2030, 1, 10, 0, 0, tzinfo=UTC)


def _fitted(market: str = "points") -> pp.FittedProp:
    from src.modeling.prop_model import MARKETS

    return pp.FittedProp(
        MARKETS[market],
        "minutes x rate",
        lambda rows: np.asarray(rows["exp_min"] * 0.5),
        lambda rows: np.full(len(rows), 0.1),
        date(2029, 12, 31),
    )


def _upcoming() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "game_id": ["g1", "g1", "g1"],
            "game_date": [pd.Timestamp("2030-01-10")] * 3,
            "player_id": [1, 2, 3],
            "player_name": ["Star", "Role", "Bench"],
            "team_id": [10, 10, 20],
            "opponent_team_id": [20, 20, 10],
            "exp_min": [34.0, 22.0, 8.0],
            "n_prior": [100, 50, 3],
            "home_team": ["HOM"] * 3,
            "away_team": ["AWY"] * 3,
            "home_team_id": [10] * 3,
        }
    )


class TestProject(unittest.TestCase):
    def test_only_the_scoring_population_is_projected(self) -> None:
        projections = pp.project(_fitted(), _upcoming())
        self.assertEqual(set(projections["player_name"]), {"Star", "Role"})

    def test_the_fair_line_is_a_half_point_with_p_over_near_one_half(self) -> None:
        projections = pp.project(_fitted(), _upcoming())
        self.assertTrue((projections["fair_line"] % 1 == 0.5).all())
        self.assertTrue(((projections["p_over_fair"] - 0.5).abs() < 0.2).all())

    def test_p_over_falls_as_the_line_rises(self) -> None:
        projections = pp.project(_fitted(), _upcoming())
        ladder = [c for c in projections.columns if c.startswith(("p_over_+", "p_over_-"))]
        offsets = sorted(int(c.removeprefix("p_over_")) for c in ladder)
        values = projections[[f"p_over_{o:+d}" for o in offsets]].to_numpy()
        self.assertTrue((np.diff(values, axis=1) < 0).all())

    def test_points_and_pra_show_a_wider_ladder(self) -> None:
        wide = pp.project(_fitted("points"), _upcoming())
        narrow = pp.project(_fitted("rebounds"), _upcoming())
        self.assertIn("p_over_+3", wide.columns)
        self.assertNotIn("p_over_+3", narrow.columns)

    def test_the_players_side_and_opponent_are_named(self) -> None:
        projections = pp.project(_fitted(), _upcoming()).set_index("player_name")
        self.assertEqual(projections.loc["Star", "team"], "HOM")
        self.assertEqual(projections.loc["Star", "opponent"], "AWY")

    def test_fair_odds_invert_the_probability(self) -> None:
        odds = pp.fair_american(np.array([0.5, 0.6, 0.4]))
        self.assertAlmostEqual(float(odds[1]), -150.0)
        self.assertAlmostEqual(float(odds[2]), 150.0)

    def test_the_projection_matches_the_distribution(self) -> None:
        projections = pp.project(_fitted(), _upcoming()).set_index("player_name")
        star = projections.loc[["Star"]]
        self.assertAlmostEqual(
            float(star["p_over_fair"].iloc[0]),
            float(dist.p_over_no_push(17.0, 0.1, float(star["fair_line"].iloc[0]))),
        )


class TestZeroInflated(unittest.TestCase):
    def _inflated(self) -> pp.FittedProp:
        plain = _fitted()
        return pp.FittedProp(
            plain.market,
            plain.name,
            plain.predict_mean,
            plain.predict_alpha,
            plain.fitted_through,
            predict_zero=lambda rows: np.full(len(rows), 0.1),
        )

    def test_the_projection_prices_the_extra_zeros(self) -> None:
        star = pp.project(self._inflated(), _upcoming()).set_index("player_name").loc["Star"]
        self.assertAlmostEqual(float(star["zero"]), 0.1)
        line = float(star["fair_line"])
        expected = dist.p_over_no_push(17.0, 0.1, line, 0.1)
        self.assertAlmostEqual(float(star["p_over_fair"]), float(expected))
        self.assertEqual(float(star["median"]), float(dist.median(17.0, 0.1, 0.1)))

    def test_a_plain_model_saves_no_extra_zeros(self) -> None:
        projections = pp.project(_fitted(), _upcoming())
        self.assertTrue((projections["zero"] == 0).all())

    def test_an_older_table_gains_the_zero_column(self) -> None:
        connection = _warehouse()
        columns = ", ".join(
            f'"{name}" {kind}' for name, kind in pp.TIMED_COLUMNS.items() if name != "zero"
        )
        connection.execute(f"CREATE TABLE {pp.TABLE} ({columns})")
        before = TIPOFF - timedelta(hours=3)
        projections = pp.project(self._inflated(), _upcoming())
        pp.save_prop_predictions(
            connection, projections, _fitted().market, "m", date(2029, 12, 31), before
        )
        zeros = connection.execute(f"SELECT zero FROM {pp.TABLE}").df()["zero"]
        self.assertTrue((zeros == 0.1).all())


def _warehouse(tipoff: datetime = TIPOFF) -> duckdb.DuckDBPyConnection:
    connection = duckdb.connect()
    connection.execute("CREATE SCHEMA silver")
    connection.execute("CREATE SCHEMA meta")
    connection.execute("CREATE TABLE silver.upcoming_games (game_id VARCHAR, tipoff_utc TIMESTAMP)")
    connection.execute(
        "INSERT INTO silver.upcoming_games VALUES ('g1', ?)", [tipoff.replace(tzinfo=None)]
    )
    return connection


class TestMinutesFloor(unittest.TestCase):
    def test_a_20_minute_model_projects_only_players_averaging_20_minutes(self) -> None:
        fitted = pp.FittedProp(
            _fitted().market,
            "20+ minutes x rate",
            lambda rows: np.asarray(rows["exp_min"] * 0.5),
            lambda rows: np.full(len(rows), 0.1),
            date(2029, 12, 31),
            20.0,
        )
        projections = pp.project(fitted, _upcoming())
        self.assertEqual(set(projections["player_name"]), {"Star", "Role"})
        self.assertTrue((projections["exp_min"] >= 20).all())
        floor_25 = pp.project(fitted, _upcoming(), min_expected_minutes=25.0)
        self.assertEqual(set(floor_25["player_name"]), {"Star"})


class TestSave(unittest.TestCase):
    def setUp(self) -> None:
        self.projections = pp.project(_fitted(), _upcoming())
        self.market = _fitted().market

    def test_a_projection_is_saved_with_its_times(self) -> None:
        connection = _warehouse()
        before = TIPOFF - timedelta(hours=3)
        saved = pp.save_prop_predictions(
            connection, self.projections, self.market, "minutes x rate", date(2029, 12, 31), before
        )
        self.assertEqual(saved, 2)
        row = connection.execute(f"SELECT * FROM {pp.TABLE}").df().iloc[0]
        self.assertAlmostEqual(float(row["lead_minutes"]), 180.0)
        self.assertEqual(row["market"], "points")

    def test_a_game_that_has_tipped_off_is_not_saved(self) -> None:
        connection = _warehouse()
        after = TIPOFF + timedelta(minutes=5)
        saved = pp.save_prop_predictions(
            connection, self.projections, self.market, "m", date(2029, 12, 31), after
        )
        self.assertEqual(saved, 0)

    def test_inputs_newer_than_the_prediction_are_refused(self) -> None:
        connection = _warehouse()
        with (
            patch.object(as_of, "latest_input_time", return_value=TIPOFF),
            self.assertRaises(ValueError),
        ):
            pp.timed_prop_rows(
                connection,
                self.projections,
                self.market,
                "m",
                date(2029, 12, 31),
                TIPOFF - timedelta(hours=3),
            )

    def test_the_timing_check_flags_a_late_prop_prediction(self) -> None:
        connection = _warehouse()
        pp.ensure_prop_predictions_table(connection)
        connection.execute(
            f"INSERT INTO {pp.TABLE} (predicted_at, tipoff_utc, inputs_as_of) VALUES "
            "(TIMESTAMPTZ '2030-01-10 01:00:00+00', TIMESTAMPTZ '2030-01-10 00:00:00+00', NULL)"
        )
        issues = as_of.prediction_issues(connection)
        self.assertEqual([issue.table for issue in issues], [pp.TABLE])
        self.assertEqual(issues[0].check, "after tip-off")

    def test_the_prop_table_is_a_registered_game_day_source(self) -> None:
        tables = {source.table for source in as_of.GAME_DAY_SOURCES}
        self.assertIn(as_of.PROP_PREDICTIONS_TABLE, tables)


if __name__ == "__main__":
    unittest.main()
