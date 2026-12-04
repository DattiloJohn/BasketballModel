"""Tests for src.research.ratings and src.research.availability (200-ideas sections B and C).

Synthetic frames only. Every pre-game value is checked not to move when tonight's box score or
result changes.
"""

from __future__ import annotations

import unittest
from typing import Any

import numpy as np
import pandas as pd

from src.features.player_availability import REPLACEMENT_GAME_SCORE, ROTATION_MINUTES
from src.research import availability as av
from src.research import ratings as rt


def _at(frame: pd.DataFrame, key: object, column: str) -> Any:
    return frame[column].to_dict()[key]


def _appearances(n: int = 30, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for player in (1, 2):
        for i in range(n):
            rows.append(
                {
                    "player_id": player,
                    "game_id": f"{player}{i:03d}",
                    "game_date": pd.Timestamp("2023-10-25") + pd.Timedelta(days=2 * i),
                    "season": 2023 if i < n // 2 else 2024,
                    "min": float(rng.uniform(10, 38)),
                    "pts": float(rng.poisson(20 if player == 1 else 8)),
                    "pie": float(rng.normal(0.15 if player == 1 else 0.07, 0.03)),
                }
            )
    return pd.DataFrame(rows)


def _changed_tonight(frame: pd.DataFrame, game: str) -> pd.DataFrame:
    changed = frame.copy()
    at = changed["game_id"] == game
    changed.loc[at, ["pts", "pie", "min"]] = [99.0, 0.9, 48.0]
    return changed


class TestKalmanRates(unittest.TestCase):
    def test_tonights_game_never_enters_its_own_rate(self) -> None:
        frame = _appearances()
        priors = {"pts": 20.0}
        before = rt.kalman_rates(frame, ["pts"], priors).set_index("game_id")
        changed = _changed_tonight(frame, "1010")
        after = rt.kalman_rates(changed, ["pts"], priors).set_index("game_id")
        self.assertEqual(before.loc["1010", "pts_k36"], after.loc["1010", "pts_k36"])
        self.assertNotEqual(before.loc["1011", "pts_k36"], after.loc["1011", "pts_k36"])

    def test_rates_separate_players_and_variance_shrinks(self) -> None:
        out = rt.kalman_rates(_appearances(), ["pts"], {"pts": 15.0})
        last = out.groupby("player_id").last()
        self.assertGreater(float(_at(last, 1, "pts_k36")), float(_at(last, 2, "pts_k36")))
        first = out.groupby("player_id").first()
        self.assertTrue((last["pts_k36_var"] < first["pts_k36_var"]).all())


class TestAging(unittest.TestCase):
    def test_the_curve_recovers_a_known_decline(self) -> None:
        rows = [
            {"player_id": p, "season": 2010 + k, "age": 24 + p % 8 + k,
             "rating": 15.0 - max(0, 24 + p % 8 + k - 28) * 0.5, "minutes": 1500.0}
            for p in range(40) for k in range(4)
        ]  # fmt: skip
        curve = rt.aging_curve(pd.DataFrame(rows), smooth=1)
        self.assertAlmostEqual(float(curve.loc[25]), 0.0)
        self.assertAlmostEqual(float(curve.loc[32]), -0.5)
        prior = rt.age_adjusted_prior(pd.Series([15.0]), pd.Series([40.0]), curve)
        self.assertAlmostEqual(float(prior.iloc[0]), 15.0 + float(curve.iloc[-1]))


def _rotation() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "game_id": ["g1"] * 4 + ["g2"] * 2,
            "team_id": [1] * 4 + [2] * 2,
            "player_id": [1, 2, 3, 4, 5, 6],
            "exp_min": [34.0, 30.0, 20.0, 10.0, 30.0, 25.0],
            "rating": [20.0, 12.0, 10.0, 9.0, 14.0, 11.0],
            "available": [False, True, True, True, True, True],
            "bucket": [0, 1, 2, 2, 0, 1],
            "window_minutes": [2000.0, 1500.0, 800.0, 100.0, 2000.0, 1200.0],
        }
    ).assign(value=lambda f: f["exp_min"] / 48 * (f["rating"] - REPLACEMENT_GAME_SCORE))


class TestStrengthTransforms(unittest.TestCase):
    def test_power_one_is_the_adopted_sum(self) -> None:
        rotation = _rotation()
        out = rt.star_power_strength(rotation, 1.0).set_index("game_id")
        missing = float(_at(rotation, 0, "value"))
        self.assertAlmostEqual(float(_at(out, "g1", "missing_power")), missing)
        star = rt.star_power_strength(rotation, 2.0).set_index("game_id")
        self.assertAlmostEqual(float(_at(star, "g1", "missing_power")), missing**2)

    def test_uncertainty_falls_with_minutes(self) -> None:
        variance = rt.rating_variance(pd.Series([0.0, 1000.0, 5000.0]))
        self.assertTrue(variance.is_monotonic_decreasing)
        team = rt.team_rating_uncertainty(_rotation()).set_index("game_id")
        self.assertGreater(float(_at(team, "g1", "strength_variance")), 0)

    def test_rolling_rating_reads_earlier_games_and_starts_at_replacement(self) -> None:
        frame = _appearances()
        out = rt.rolling_rating(frame, "pie", rt.PIE_REPLACEMENT).set_index("game_id")
        self.assertAlmostEqual(float(_at(out, "1000", "pie_rating")), rt.PIE_REPLACEMENT)
        changed = rt.rolling_rating(_changed_tonight(frame, "1010"), "pie", rt.PIE_REPLACEMENT)
        changed = changed.set_index("game_id")
        self.assertEqual(out.loc["1010", "pie_rating"], changed.loc["1010", "pie_rating"])
        self.assertNotEqual(out.loc["1011", "pie_rating"], changed.loc["1011", "pie_rating"])


class TestCarriedAbsences(unittest.TestCase):
    def test_a_player_out_since_opening_night_is_counted_until_he_plays(self) -> None:
        team_games = pd.DataFrame(
            {"game_id": ["a", "b"], "team_id": 1, "season": 2024,
             "game_date": pd.to_datetime(["2024-10-25", "2024-11-20"])}
        )  # fmt: skip
        last = pd.DataFrame(
            {"season": [2023, 2023], "team_id": 1, "player_id": [7, 8], "exp_min": [32.0, 8.0],
             "rating": [18.0, 12.0]}
        )  # fmt: skip
        appearances = pd.DataFrame(
            {"player_id": [7], "season": [2024], "game_date": [pd.Timestamp("2024-11-01")]}
        )
        reported = pd.DataFrame({"game_id": ["a", "a", "b"], "team_id": 1, "player_id": [7, 8, 7]})
        out = av.carried_absences(team_games, last, appearances, reported).set_index("game_id")
        self.assertEqual(int(_at(out, "a", "carried_missing_players")), 1)  # 8 is not rotation
        self.assertAlmostEqual(float(_at(out, "a", "carried_missing_strength")), 32 / 48 * 10)
        self.assertEqual(int(_at(out, "b", "carried_missing_players")), 0)  # 7 played since


class TestMinutes(unittest.TestCase):
    def _pool(self) -> pd.DataFrame:
        bench = pd.DataFrame(
            {"game_id": ["g1", "g1"], "team_id": 1, "player_id": [9, 10],
             "exp_min": [10.0, 6.0], "rating": [6.0, 4.0], "available": True,
             "season": 2024, "game_date": pd.Timestamp("2024-12-01")}
        )  # fmt: skip
        rotation = _rotation().assign(season=2024, game_date=pd.Timestamp("2024-12-01"))
        return pd.concat([rotation, bench], ignore_index=True)

    def test_the_replacement_is_the_bench_not_replacement_level(self) -> None:
        out = av.replacement_aware_missing(self._pool()).set_index("game_id")
        bench_rating = (10 * 9.0 + 10 * 6 + 6 * 4) / (10 + 10 + 6)  # players 4, 9, 10
        self.assertAlmostEqual(
            float(_at(out, "g1", "net_missing_strength")), 34 / 48 * (20 - bench_rating)
        )
        self.assertEqual(float(_at(out, "g2", "net_missing_strength")), 0.0)

    def test_minutes_fill_the_game_under_the_cap(self) -> None:
        projected = av.redistribute_minutes(self._pool())
        totals = projected.groupby("game_id")["projected_min"].sum()
        self.assertAlmostEqual(float(totals["g1"]), 5 * av.MAX_MINUTES)  # five players, capped
        self.assertAlmostEqual(float(totals["g2"]), 2 * av.MAX_MINUTES)
        self.assertTrue((projected["projected_min"] <= av.MAX_MINUTES + 1e-9).all())
        self.assertNotIn(1, projected["player_id"].tolist())  # the missing star gets none
        strength = av.projected_strength(projected)
        self.assertEqual(len(strength), 2)

    def test_playoff_strength_uses_the_top_eight(self) -> None:
        out = av.playoff_rotation_strength(self._pool(), top=2).set_index("game_id")
        self.assertAlmostEqual(
            float(_at(out, "g1", "playoff_strength")),
            42 / 48 * (12 - REPLACEMENT_GAME_SCORE) + 42 / 48 * (10 - REPLACEMENT_GAME_SCORE),
        )

    def test_missing_by_bucket_splits_the_missing_strength(self) -> None:
        out = av.missing_by_bucket(_rotation()).set_index("game_id")
        self.assertAlmostEqual(
            float(_at(out, "g1", "missing_strength_guards")), float(_rotation()["value"].iloc[0])
        )
        self.assertEqual(float(_at(out, "g1", "missing_strength_bigs")), 0.0)

    def test_lineup_fit_reads_the_projected_five(self) -> None:
        pool = self._pool().assign(
            fg3a_36=np.array([0, 7, 6, 1, 8, 2, 9, 9]), fg3_pct=0.4, blk_36=np.array([0, 0, 2.5, 0, 0, 0, 0, 0]),
            ast_36=np.array([9, 2, 2, 2, 7, 2, 2, 2]),
        )  # fmt: skip
        out = av.lineup_fit(pool).set_index("game_id")
        self.assertEqual(int(_at(out, "g1", "shooters")), 4)  # 2, 3, 9 and 10; not 4
        self.assertTrue(bool(_at(out, "g1", "has_rim_protector")))
        self.assertFalse(bool(_at(out, "g1", "has_ball_handler")))  # the handler is out
        self.assertTrue(bool(_at(out, "g2", "has_ball_handler")))


class TestRest(unittest.TestCase):
    def test_the_model_learns_that_load_predicts_rest(self) -> None:
        rng = np.random.default_rng(1)
        n = 2000
        train = pd.DataFrame({f: rng.normal(size=n) for f in av.REST_FEATURES})
        train["sat"] = rng.random(n) < 1 / (1 + np.exp(-(train["minutes_last_7_days"] * 2 - 3)))
        model = av.fit_rest_model(train)
        rows = train.head(2).assign(minutes_last_7_days=np.array([-2.0, 2.0]))
        low, high = av.rest_probability(model, rows)
        self.assertLess(low, high)

    def test_minutes_in_the_last_days_exclude_tonight(self) -> None:
        frame = _appearances(n=6)
        before = av.minutes_last_days(frame, days=5)
        after = av.minutes_last_days(_changed_tonight(frame, "1003"), days=5)
        at = frame["game_id"] == "1003"
        self.assertEqual(float(before[at].iloc[0]), float(after[at].iloc[0]))
        expected = frame.loc[frame["game_id"].isin(["1001", "1002"]), "min"].sum()
        self.assertAlmostEqual(float(before[at].iloc[0]), float(expected))


class TestSeasonCounts(unittest.TestCase):
    def test_games_missed_count_earlier_games_only(self) -> None:
        availability = pd.DataFrame(
            {"game_id": ["a", "b", "c", "d"], "team_id": 1, "season": [2024, 2024, 2024, 2025],
             "game_date": pd.date_range("2024-11-01", periods=4), "missing_players": [2, 1, 0, 3],
             "missing_minutes": [50.0, 20.0, 0.0, 70.0]}
        )  # fmt: skip
        out = av.games_missed_to_date(availability).set_index("game_id")
        self.assertEqual(out["games_missed_to_date"].tolist(), [0, 2, 3, 0])

    def test_continuity_counts_games_the_five_shared(self) -> None:
        pool = pd.DataFrame(
            {"game_id": "z", "team_id": 1, "season": 2024, "game_date": pd.Timestamp("2024-12-10"),
             "player_id": [1, 2, 3, 4, 5, 6], "exp_min": [36, 34, 32, 30, 28, 5.0],
             "available": True}
        )  # fmt: skip
        appearances = pd.DataFrame(
            [{"game_id": g, "team_id": 1, "season": 2024, "game_date": pd.Timestamp(d),
              "player_id": p}
             for g, d, players in (("x", "2024-12-01", [1, 2, 3, 4, 5]),
                                   ("y", "2024-12-03", [1, 2, 3, 4, 6]),
                                   ("z", "2024-12-10", [1, 2, 3, 4, 5]))
             for p in players]
        )  # fmt: skip
        out = av.top_five_continuity(pool, appearances)
        self.assertEqual(int(out["five_games_together"].iloc[0]), 1)  # tonight not counted

    def test_days_since_the_star_returned(self) -> None:
        rotation = pd.DataFrame(
            {"team_id": 1, "season": 2024, "player_id": 1, "rating": 20.0,
             "game_id": ["a", "b", "c", "d"],
             "game_date": pd.to_datetime(["2024-11-01", "2024-11-03", "2024-11-05", "2024-11-09"]),
             "available": [True, False, True, True]}
        )  # fmt: skip
        out = av.days_since_star_return(rotation).set_index("game_id")
        self.assertTrue(np.isnan(_at(out, "a", "days_since_star_return")))
        self.assertTrue(np.isnan(_at(out, "b", "days_since_star_return")))  # he sits tonight
        self.assertEqual(float(_at(out, "c", "days_since_star_return")), 0.0)
        self.assertEqual(float(_at(out, "d", "days_since_star_return")), 4.0)


class TestEndOfSeason(unittest.TestCase):
    def test_minutes_trend_excludes_tonight(self) -> None:
        frame = _appearances(n=12)
        before = av.minutes_trend(frame)
        after = av.minutes_trend(_changed_tonight(frame, "1008"))
        at = (frame["game_id"] == "1008").to_numpy()
        self.assertEqual(float(before[at].iloc[0]), float(after[at].iloc[0]))

    def test_shutdown_only_counts_eliminated_teams(self) -> None:
        rotation = _rotation().assign(
            age=np.array([33, 25, 31, 22, 34, 24]), minutes_trend=np.array([-6, 0, -4, 0, -5, 1]),
            eliminated=np.array([True] * 4 + [False] * 2),
        )  # fmt: skip
        out = av.shutdown_signal(rotation).set_index("game_id")
        self.assertAlmostEqual(float(_at(out, "g1", "shutdown_signal")), (34 * -6 + 20 * -4) / 54)
        self.assertEqual(float(_at(out, "g2", "shutdown_signal")), 0.0)

    def test_seed_locked(self) -> None:
        standings = pd.DataFrame(
            {"conference": "East", "team_id": [1, 2, 3, 4], "wins": [60, 50, 49, 30],
             "games_remaining": [2, 2, 2, 2]}
        )  # fmt: skip
        out = av.seed_locked(standings).set_index("team_id")
        self.assertEqual(out["seed_locked"].tolist(), [True, False, False, True])
        self.assertEqual(out["seed"].tolist(), [1, 2, 3, 4])


class TestThresholds(unittest.TestCase):
    def test_the_rotation_threshold_is_the_adopted_one(self) -> None:
        self.assertEqual(ROTATION_MINUTES, 15.0)


if __name__ == "__main__":
    unittest.main()
