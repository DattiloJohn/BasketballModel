"""Tests for src.features.player_bayes: the Gamma-Poisson update, its leakage rules and the build."""

from __future__ import annotations

import unittest

import numpy as np
import numpy.typing as npt
import pandas as pd

from src.features import player_bayes
from src.features.player_bayes import BayesSettings, bayes_rates, prior_rates
from src.features.player_game_features import player_game_features_sql
from src.warehouse import warehouse
from tests.support import query_int
from tests.test_player_game_features import STAR, A, _league, _player

SETTINGS = BayesSettings(prior_minutes=100.0, retention=0.9, season_carry=0.6)
STATS = ("pts", "reb", "ast")
RATE_COLUMNS = ["bayes_pts_rate", "bayes_reb_rate", "bayes_ast_rate"]
FloatArray = npt.NDArray[np.float64]


def _rows(spec: list[tuple[int, int, int, bool, float, float, float, float]]) -> pd.DataFrame:
    """Rows of (player, season, day, played, minutes, pts, reb, ast), sorted for the builder."""
    frame = pd.DataFrame(
        spec, columns=["player_id", "season", "day", "played", "minutes", "pts", "reb", "ast"]
    )
    frame["game_id"] = [f"{i:04d}" for i in range(len(frame))]
    frame["game_date"] = pd.to_datetime("2010-10-01") + pd.to_timedelta(
        (frame["season"] - 2010) * 400 + frame["day"], unit="D"
    )
    frame["bucket"] = 1.0
    frame.loc[frame["player_id"] == 3, "bucket"] = np.nan
    frame.loc[~frame["played"], ["minutes", "pts", "reb", "ast"]] = np.nan
    return frame.sort_values(["player_id", "game_date"], ignore_index=True)


def _reference(rows: pd.DataFrame, settings: BayesSettings) -> tuple[FloatArray, FloatArray]:
    """The same recursion written as a plain loop over each player's rows."""
    prior = prior_rates(rows) * settings.prior_minutes
    players, seasons = rows["player_id"].to_numpy(), rows["season"].to_numpy()
    played, minutes = rows["played"].to_numpy(dtype=bool), rows["minutes"].to_numpy(dtype=float)
    stats = rows[list(STATS)].to_numpy(dtype=float)
    rates = np.zeros((len(rows), 3))
    evidence = np.zeros(len(rows))
    state: dict[int, tuple[FloatArray, float, int]] = {}
    for position in range(len(rows)):
        player, season = int(players[position]), int(seasons[position])
        if player not in state:
            state[player] = (prior[position].copy(), settings.prior_minutes, season)
        a, b, last = state[player]
        if season != last:
            carry = settings.season_carry
            a = carry * a + (1 - carry) * prior[position]
            b = carry * b + (1 - carry) * settings.prior_minutes
        rates[position], evidence[position] = a / b, b
        if played[position]:
            keep = settings.retention
            a = keep * a + (1 - keep) * prior[position] + stats[position]
            b = keep * b + (1 - keep) * settings.prior_minutes + minutes[position]
        state[player] = (a, b, season)
    return rates, evidence


def _league_rows() -> pd.DataFrame:
    spec: list[tuple[int, int, int, bool, float, float, float, float]] = []
    rng = np.random.default_rng(3)
    for player in (1, 2, 3, 4):
        for season in (2010, 2011, 2012):
            for day in range(0, 40, 4):
                played = bool(rng.random() > 0.15) or (season, day) == (2012, 36)
                minutes = float(rng.uniform(8, 38))
                pts, reb, ast = (float(count) for count in rng.poisson(minutes * 0.3, 3))
                spec.append((player, season, day, played, minutes, pts, reb, ast))
    spec.extend((player, 2012, 40 + player, False, 0, 0, 0, 0) for player in (1, 2, 3))
    spec.extend((player, 2012, 60 + player, False, 0, 0, 0, 0) for player in (1, 2, 3))
    return _rows(spec)


class TestLeagueRates(unittest.TestCase):
    def test_rate_is_total_count_over_total_minutes_of_the_previous_season(self) -> None:
        rows = _rows(
            [
                (1, 2010, 1, True, 30.0, 12.0, 6.0, 3.0),
                (2, 2010, 1, True, 10.0, 8.0, 0.0, 1.0),
                (1, 2011, 1, True, 20.0, 99.0, 99.0, 99.0),
            ]
        )
        prior = prior_rates(rows)
        np.testing.assert_allclose(prior[0], [20 / 40, 6 / 40, 4 / 40])
        np.testing.assert_allclose(prior[2], [20 / 40, 6 / 40, 4 / 40])

    def test_the_first_season_uses_its_own_rate(self) -> None:
        rows = _rows([(1, 2010, 1, True, 10.0, 5.0, 1.0, 1.0)])
        np.testing.assert_allclose(prior_rates(rows)[0], [0.5, 0.1, 0.1])


class TestUpdate(unittest.TestCase):
    def test_conjugate_closed_form_without_forgetting(self) -> None:
        settings = BayesSettings(prior_minutes=100.0, retention=1.0, season_carry=1.0)
        rows = _rows(
            [
                (1, 2010, 1, True, 30.0, 12.0, 6.0, 3.0),
                (1, 2010, 2, True, 20.0, 10.0, 2.0, 5.0),
                (1, 2010, 3, False, 0, 0, 0, 0),
            ]
        )
        rated = bayes_rates(rows, settings)
        rate = prior_rates(rows)[0]
        expected = (rate * 100 + np.array([22.0, 8.0, 8.0])) / (100 + 50)
        np.testing.assert_allclose(
            rated.iloc[2][RATE_COLUMNS].to_numpy(dtype=float),
            expected,
        )
        self.assertAlmostEqual(float(rated["bayes_evidence_min"].iloc[2]), 150.0)
        self.assertAlmostEqual(
            float(rated["bayes_pts_sd"].iloc[2]), float(np.sqrt(rate[0] * 100 + 22) / 150)
        )

    def test_a_players_first_row_is_the_prior(self) -> None:
        rows = _league_rows()
        rated = bayes_rates(rows, SETTINGS)
        first = rows.groupby("player_id").head(1).index
        np.testing.assert_allclose(
            rated.loc[first, "bayes_pts_rate"].to_numpy(), prior_rates(rows)[first, 0]
        )

    def test_pra_is_the_sum_of_its_parts(self) -> None:
        rated = bayes_rates(_league_rows(), SETTINGS)
        np.testing.assert_allclose(
            rated["bayes_pra_rate"],
            rated[["bayes_pts_rate", "bayes_reb_rate", "bayes_ast_rate"]].sum(axis=1),
        )
        np.testing.assert_allclose(
            rated["bayes_pra_sd"] ** 2,
            (rated[["bayes_pts_sd", "bayes_reb_sd", "bayes_ast_sd"]] ** 2).sum(axis=1),
        )

    def test_vectorised_update_matches_a_plain_loop(self) -> None:
        rows = _league_rows()
        rated = bayes_rates(rows, SETTINGS)
        rates, evidence = _reference(rows, SETTINGS)
        np.testing.assert_allclose(rated[RATE_COLUMNS].to_numpy(), rates)
        np.testing.assert_allclose(rated["bayes_evidence_min"], evidence)

    def test_a_season_change_moves_the_belief_toward_the_new_prior(self) -> None:
        settings = BayesSettings(prior_minutes=100.0, retention=1.0, season_carry=0.5)
        rows = _rows(
            [
                (1, 2010, 1, True, 40.0, 40.0, 0.0, 0.0),
                (1, 2011, 1, False, 0, 0, 0, 0),
                (2, 2010, 1, True, 40.0, 0.0, 0.0, 0.0),
            ]
        )
        rated = bayes_rates(rows, settings)
        prior = prior_rates(rows)
        end_counts, end_minutes = prior[0, 0] * 100 + 40, 140.0
        expected = (0.5 * end_counts + 0.5 * prior[1, 0] * 100) / (0.5 * end_minutes + 0.5 * 100)
        self.assertAlmostEqual(float(rated["bayes_pts_rate"].iloc[1]), float(expected))


class TestEwmAndHeadToHead(unittest.TestCase):
    def test_ewm_minutes_follow_the_half_lives(self) -> None:
        rows = _rows(
            [
                (1, 2010, 1, True, 30.0, 0, 0, 0),
                (1, 2010, 2, True, 10.0, 0, 0, 0),
                (1, 2010, 3, False, 0, 0, 0, 0),
            ]
        )
        ewm = player_bayes.ewm_minutes(rows)
        self.assertTrue(ewm.iloc[0].isna().all())
        self.assertEqual(ewm.iloc[1].tolist(), [30.0, 30.0, 30.0])
        for column, half_life in zip(
            player_bayes.EWM_COLUMNS, player_bayes.HALF_LIVES, strict=True
        ):
            keep = 0.5 ** (1 / half_life)
            self.assertAlmostEqual(ewm[column].iloc[2], keep * 30 + (1 - keep) * 10)

    def test_ewm_minutes_equal_a_plain_loop(self) -> None:
        rows = _league_rows()
        ewm = player_bayes.ewm_minutes(rows)["ewm_min_7"].to_numpy()
        players = rows["player_id"].to_numpy()
        played = rows["played"].to_numpy(dtype=bool)
        minutes = rows["minutes"].to_numpy(dtype=float)
        keep = 0.5 ** (1 / 7)
        level: dict[int, float] = {}
        for position in range(len(rows)):
            player = int(players[position])
            if player in level:
                self.assertAlmostEqual(ewm[position], level[player])
            else:
                self.assertTrue(np.isnan(ewm[position]))
            if played[position]:
                previous = level.get(player)
                level[player] = (
                    minutes[position]
                    if previous is None
                    else keep * previous + (1 - keep) * minutes[position]
                )

    def test_head_to_head_is_one_without_history_and_moves_with_it(self) -> None:
        rows = _rows(
            [
                (1, 2010, 1, True, 40.0, 40.0, 0.0, 0.0),
                (1, 2010, 2, True, 40.0, 10.0, 0.0, 0.0),
                (1, 2010, 3, True, 40.0, 10.0, 0.0, 0.0),
            ]
        ).assign(opponent_team_id=np.array([7, 8, 7]))
        rated = bayes_rates(rows, SETTINGS)
        rated.index = rows.index
        h2h = player_bayes.head_to_head(rows, rated)
        self.assertEqual(h2h["h2h_pts_ratio"].iloc[0], 1.0)
        self.assertEqual(h2h["h2h_pts_ratio"].iloc[1], 1.0)
        self.assertEqual(h2h["h2h_minutes"].tolist(), [0.0, 0.0, 40.0])
        rate = rated["bayes_pts_rate"].iloc[2]
        expected = (
            (40 + player_bayes.H2H_SHRINK_MINUTES * rate)
            / (40 + player_bayes.H2H_SHRINK_MINUTES)
            / rate
        )
        self.assertAlmostEqual(h2h["h2h_pts_ratio"].iloc[2], expected)

    def test_head_to_head_never_sees_its_own_game(self) -> None:
        rows = _rows(
            [
                (2, 2010, 1, True, 30.0, 10.0, 5.0, 5.0),
                *[(1, 2011, day, True, 30.0, 10.0 * day, 1.0, 1.0) for day in (1, 2, 3)],
            ]
        ).assign(opponent_team_id=7)
        changed = rows.copy()
        changed.loc[2, "pts"] = 500.0
        before = player_bayes.player_bayes_frame(rows, SETTINGS)
        after = player_bayes.player_bayes_frame(changed, SETTINGS)
        pd.testing.assert_frame_equal(before.iloc[:3], after.iloc[:3])


class TestNoLeak(unittest.TestCase):
    def test_a_game_never_sees_its_own_result_but_the_next_one_does(self) -> None:
        base = _league_rows()
        target = base[(base["player_id"] == 2) & base["played"] & (base["season"] == 2011)].index[3]
        changed = base.copy()
        changed.loc[target, ["pts", "reb", "ast"]] = 90.0
        before, after = bayes_rates(base, SETTINGS), bayes_rates(changed, SETTINGS)
        earlier = (base["game_date"] <= base.loc[target, "game_date"]).to_numpy()
        np.testing.assert_allclose(before[earlier], after[earlier])
        self.assertGreater(
            after.loc[target + 1, "bayes_pts_rate"], before.loc[target + 1, "bayes_pts_rate"]
        )

    def test_an_upcoming_game_updates_nothing(self) -> None:
        rows = _league_rows()
        rated = bayes_rates(rows, SETTINGS)
        upcoming = rows[~rows["played"] & (rows["season"] == 2012) & (rows["day"] > 40)]
        for _, group in upcoming.groupby("player_id"):
            values = rated.loc[group.index, "bayes_pts_rate"].to_numpy()
            self.assertEqual(len(set(values)), 1)

    def test_deterministic(self) -> None:
        rows = _league_rows()
        pd.testing.assert_frame_equal(bayes_rates(rows, SETTINGS), bayes_rates(rows, SETTINGS))


class TestTuning(unittest.TestCase):
    def test_a_model_that_stays_at_the_prior_scores_one(self) -> None:
        rows = _league_rows()
        fixed = BayesSettings(prior_minutes=1e12, retention=0.9, season_carry=0.0)
        score = player_bayes.tuning_score(rows.assign(season=rows["season"] + 1), fixed)
        self.assertAlmostEqual(score, 1.0, places=6)


class TestBuild(unittest.TestCase):
    def test_build_writes_a_row_per_player_game_and_passes_its_gates(self) -> None:
        players = [
            _player(game, player, A, minutes, points)
            for game in ("001", "003", "005", "007")
            for player, minutes, points in ((STAR, 36, 15), (2, 30, 12), (4, 25, 9))
        ]
        connection = _league(players)
        spine = warehouse.game_spine_sql().split("UNION ALL")[0]
        connection.execute(
            f"CREATE TABLE gold.player_game_features AS {player_game_features_sql(spine, False)}"
        )
        written = player_bayes.build_player_bayes(connection)
        self.assertEqual(
            written, query_int(connection, "SELECT count(*) FROM gold.player_game_features")
        )
        duplicated = query_int(
            connection,
            "SELECT count(*) - count(DISTINCT (game_id, player_id)) FROM gold.player_bayes_rates",
        )
        self.assertEqual(duplicated, 0)


if __name__ == "__main__":
    unittest.main()
