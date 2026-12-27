"""Tests for the stint and play-by-play batch (200-ideas 27, 28, 61, 63, 65, 69). Synthetic only."""

from __future__ import annotations

import unittest
from unittest import mock

import duckdb
import numpy as np
import pandas as pd

from src.features import (
    availability_variants,
    officials,
    pbp_strength,
    team_rapm,
    team_rapm_variants,
)
from src.features.player_availability import rotation_rows_sql
from src.research import stint_ratings
from src.research.game_detail_features import ZONES
from src.warehouse import warehouse
from tests.test_player_game_features import BENCH, STAR, A, _league, _regulars
from tests.test_research_stint_ratings import _at, _synthetic

DAY = pd.Timestamp("2021-01-05")


def _team_games(rows: list[tuple[str, int, str, int]]) -> pd.DataFrame:
    return pd.DataFrame(rows, columns=["game_id", "team_id", "game_date", "season"]).assign(
        game_date=lambda f: pd.to_datetime(f["game_date"])
    )


class TestRapmVariants(unittest.TestCase):
    stints: pd.DataFrame
    box: pd.DataFrame

    @classmethod
    def setUpClass(cls) -> None:
        cls.stints = _synthetic(n_games=200)[0].assign(reconciled=True)
        players = [t * 100 + k for t in range(1, 5) for k in range(1, 9)]
        dates = sorted(cls.stints["game_date"].unique())
        cls.box = pd.DataFrame(
            [{"player_id": int(p), "game_date": d, "min": 24.0,
              **{stat: float((p * 7 + i) % 5) for i, stat in enumerate(team_rapm_variants.BOX_STATS)}}
             for d in dates[::5] for p in players]
        )  # fmt: skip

    def test_box_rates_add_league_minutes(self) -> None:
        start = pd.Timestamp(self.stints["game_date"].max())
        rates = team_rapm_variants.box_rates(self.box, start, 1095).set_index("player_id")
        played = self.box[self.box["game_date"] < start]
        league = played["pts"].sum() / played["min"].sum()
        mine = played[played["player_id"] == 101]
        expected = (mine["pts"].sum() + 500 * league) / (mine["min"].sum() + 500) * 36
        self.assertAlmostEqual(_at(rates, 101, "pts_36"), float(expected))

    def test_a_season_fit_ignores_later_stints_and_box_scores(self) -> None:
        first = pd.Timestamp(self.stints["game_date"].min())
        starts = pd.Series({2020: first, 2021: first + pd.Timedelta(days=100)})
        dates = [first + pd.Timedelta(days=d) for d in (110, 130)]
        for variant in team_rapm_variants.VARIANTS:
            full = team_rapm_variants.variant_ratings(
                self.stints, self.box, dates, starts, variant, days=365, n_jobs=1
            )
            cut = team_rapm_variants.variant_ratings(
                self.stints[self.stints["game_date"] < dates[0]],
                self.box[self.box["game_date"] < starts[2021]],
                dates[:1], starts, variant, days=365, n_jobs=1,
            )  # fmt: skip
            pd.testing.assert_frame_equal(
                full[full["game_date"] == dates[0]].reset_index(drop=True), cut
            )

    def test_the_box_prior_ignores_stints_and_box_scores_from_the_season(self) -> None:
        start = pd.Timestamp(self.stints["game_date"].min()) + pd.Timedelta(days=100)
        full, default = team_rapm_variants.season_prior(self.stints, self.box, start, 365)
        cut, cut_default = team_rapm_variants.season_prior(
            self.stints[self.stints["game_date"] < start],
            self.box[self.box["game_date"] < start], start, 365,
        )  # fmt: skip
        pd.testing.assert_frame_equal(full, cut)
        self.assertEqual(default, cut_default)

    def test_a_player_new_to_the_prior_gets_the_default_not_zero(self) -> None:
        before = pd.Timestamp(self.stints["game_date"].max()) + pd.Timedelta(days=1)
        ids = pd.unique(self.stints[[f"home_{s}" for s in "12345"]].to_numpy().ravel())
        known = pd.DataFrame({"player_id": ids[:-1], "o_prior": 0.0, "d_prior": 0.0})
        out = stint_ratings.rapm(
            self.stints, before, l2=1e9, prior=known, default_prior=(2.0, 3.0)
        ).set_index("player_id")  # fmt: skip
        self.assertAlmostEqual(_at(out, int(ids[-1]), "o_rapm"), 2.0, places=3)
        self.assertAlmostEqual(_at(out, int(ids[-1]), "d_rapm"), 3.0, places=3)

    def test_luck_keeps_a_sides_own_threes_for_its_offence_only(self) -> None:
        row = {f"{side}_{stat}": value for side in ("home", "away")
               for stat, value in (("pts", 10.0), ("fg3a", 4.0), ("fg3m", 1.0),
                                   ("fta", 4.0), ("ftm", 2.0))}  # fmt: skip
        out = stint_ratings.luck_adjusted_points(pd.DataFrame([row]), 0.35, 0.75)
        self.assertAlmostEqual(float(out["home_ftlucky_pts"].iloc[0]), 11.0)  # +1 at the line
        self.assertAlmostEqual(float(out["home_lucky_pts"].iloc[0]), 12.2)  # and +3 × 0.4 threes

    def test_the_luck_fit_takes_offence_from_one_fit_and_defence_from_the_other(self) -> None:
        keys = {"game_date": pd.Timestamp("2021-01-05"), "player_id": [1, 2], "possessions": 9.0}
        offence = pd.DataFrame({**keys, "o_rapm": [1.0, 2.0], "d_rapm": [9.0, 9.0]})
        defence = pd.DataFrame({**keys, "o_rapm": [9.0, 9.0], "d_rapm": [0.5, -1.0]})
        out = team_rapm_variants.combine_luck_fits(offence, defence)
        self.assertEqual(out["o_rapm"].tolist(), [1.0, 2.0])
        self.assertEqual(out["d_rapm"].tolist(), [0.5, -1.0])
        self.assertEqual(out["rapm"].tolist(), [1.5, 1.0])

    def test_the_luck_variant_fits_offence_and_defence_on_their_own_points(self) -> None:
        rng = np.random.default_rng(5)
        stints = self.stints.copy()
        for side in ("home", "away"):  # shooting luck that differs from the league rate
            stints[f"{side}_fg3a"] = 4
            stints[f"{side}_fg3m"] = rng.integers(0, 5, len(stints))
            stints[f"{side}_fta"] = 4
            stints[f"{side}_ftm"] = rng.integers(0, 5, len(stints))
        first = pd.Timestamp(stints["game_date"].min())
        start = first + pd.Timedelta(days=100)
        starts = pd.Series({2020: start})
        dates = [first + pd.Timedelta(days=d) for d in (110, 130)]
        out = team_rapm_variants.variant_ratings(
            stints, self.box, dates, starts, "luck", days=365, n_jobs=1
        ).set_index(["game_date", "player_id"])  # fmt: skip
        three, free = team_rapm_variants.league_rates(stints, start, 365)
        lucky = stint_ratings.luck_adjusted_points(stints, three, free)
        offence = team_rapm.ratings_by_date(lucky, dates, 365, 1, points="ftlucky_pts")
        defence = team_rapm.ratings_by_date(lucky, dates, 365, 1, points="lucky_pts")
        keys = ["game_date", "player_id"]
        pd.testing.assert_series_equal(out["o_rapm"], offence.set_index(keys)["o_rapm"])
        pd.testing.assert_series_equal(out["d_rapm"], defence.set_index(keys)["d_rapm"])
        self.assertGreater(
            float((out["o_rapm"] - defence.set_index(keys)["o_rapm"]).abs().max()), 0
        )

    def test_the_box_variant_passes_the_seasons_default_prior_on(self) -> None:
        first = pd.Timestamp(self.stints["game_date"].min())
        starts = pd.Series({2020: first + pd.Timedelta(days=100)})
        dates = [first + pd.Timedelta(days=130)]
        _, default = team_rapm_variants.season_prior(self.stints, self.box, starts[2020], 365)
        self.assertNotEqual(default, (0.0, 0.0))
        with mock.patch.object(
            team_rapm, "ratings_by_date", wraps=team_rapm.ratings_by_date
        ) as fit:
            team_rapm_variants.variant_ratings(
                self.stints, self.box, dates, starts, "box", days=365, n_jobs=1
            )  # fmt: skip
        self.assertEqual(fit.call_args.kwargs["default_prior"], default)

    def test_the_cached_variants_equal_a_build_without_the_cache(self) -> None:
        first = pd.Timestamp(self.stints["game_date"].min())
        starts = pd.Series({2019: first, 2020: first + pd.Timedelta(days=60),
                            2021: first + pd.Timedelta(days=100)})  # fmt: skip
        dates = [first + pd.Timedelta(days=d) for d in (20, 70, 80, 90, 110, 120, 130)]
        stints = self.stints.sort_values("game_date", kind="stable")
        connection = duckdb.connect()
        cache = team_rapm_variants.cached_variant_ratings
        plain = {v: team_rapm_variants.variant_ratings(stints, self.box, dates, starts, v)
                 for v in team_rapm_variants.VARIANTS}  # fmt: skip
        for variant, expected in plain.items():  # the first season has no stints before it
            self.assertNotIn(dates[0], set(expected["game_date"]))
            cold = cache(connection, stints, self.box, dates, starts, variant)
            pd.testing.assert_frame_equal(cold, expected)
        for variant, expected in plain.items():
            with mock.patch.object(
                team_rapm_variants, "variant_ratings", wraps=team_rapm_variants.variant_ratings
            ) as fit:
                warm = cache(connection, stints, self.box, dates, starts, variant)
            pd.testing.assert_frame_equal(warm, expected)
            self.assertEqual([len(call.args[2]) for call in fit.call_args_list], [1, 1, 1])
        # a changed box score before 2021 refits that season's box dates and no earlier season's
        box = self.box.copy()
        between = (box["game_date"] >= starts[2020]) & (box["game_date"] < starts[2021])
        box["pts"] = box["pts"].where(box.index != box.index[between][0], box["pts"] + 20)
        with mock.patch.object(
            team_rapm_variants, "variant_ratings", wraps=team_rapm_variants.variant_ratings
        ) as fit:
            changed = cache(connection, stints, box, dates, starts, "box")
        self.assertEqual(max(len(call.args[2]) for call in fit.call_args_list), 3)
        pd.testing.assert_frame_equal(
            changed, team_rapm_variants.variant_ratings(stints, box, dates, starts, "box")
        )

    def test_a_season_without_earlier_stints_is_skipped(self) -> None:
        first = pd.Timestamp(self.stints["game_date"].min())
        starts = pd.Series({2020: first})
        out = team_rapm_variants.variant_ratings(
            self.stints, self.box, [first + pd.Timedelta(days=5)], starts, "luck", n_jobs=1
        )
        self.assertTrue(out.empty)


class TestGarbageNet(unittest.TestCase):
    def test_a_game_reads_only_earlier_games_of_its_season(self) -> None:
        games = _team_games([("g1", 1, "2021-01-01", 2020), ("g2", 1, "2021-01-03", 2020),
                             ("g3", 1, "2021-10-20", 2021)])  # fmt: skip
        totals = pd.DataFrame({"game_id": ["g1", "g2", "g3"], "team_id": 1,
                               "diff": [10.0, -4.0, 7.0], "poss": [100.0, 100.0, 100.0]})  # fmt: skip
        out = pbp_strength.garbage_net(games, totals).set_index("game_id")
        self.assertEqual(_at(out, "g1", "garbage_net_shrunk"), 0.0)
        self.assertAlmostEqual(_at(out, "g2", "garbage_net_shrunk"), 1000 / 1100)
        self.assertEqual(_at(out, "g3", "garbage_net_shrunk"), 0.0)  # a new season
        self.assertAlmostEqual(_at(out, "g2", "garbage_net_r10"), 10.0)
        self.assertTrue(np.isnan(_at(out, "g1", "garbage_net_r10")))

    def test_garbage_stints_are_left_out(self) -> None:
        stints = _synthetic(n_games=1)[0]
        stints.loc[stints["stint"] == 10, "home_pts"] = 200.0  # decided before the last stint
        stints.loc[stints["stint"] == 11, "home_pts"] = 500.0  # garbage time (4 minutes left)
        totals = pbp_strength.game_totals(stints)
        home = int(stints["home_team_id"].iloc[0])
        kept = stints[stints["stint"] < 11]
        diff = float(totals.loc[totals["team_id"] == home, "diff"].iloc[0])
        self.assertAlmostEqual(diff, float((kept["home_pts"] - kept["away_pts"]).sum()))


class TestExpectedEfg(unittest.TestCase):
    def test_earlier_games_and_the_league_before_the_season(self) -> None:
        zones = [f"{z}_fga" for z in ZONES] + [f"{z}_fgm" for z in ZONES]
        counts = pd.DataFrame(
            [{"game_id": g, "team_id": 1, **dict.fromkeys(zones, 0)} for g in ("g0", "g1", "g2")]
        )
        counts.loc[0, ["rim_fga", "rim_fgm", "above_break_three_fga", "above_break_three_fgm"]] = [
            50, 30, 50, 15,
        ]  # fmt: skip
        counts.loc[1, ["rim_fga", "rim_fgm"]] = [80, 50]
        counts.loc[2, ["above_break_three_fga", "above_break_three_fgm"]] = [80, 20]
        dates = pd.Series(pd.to_datetime(["2020-01-01", "2021-01-01", "2021-01-03"]),
                          index=["g0", "g1", "g2"])  # fmt: skip
        games = _team_games([("g1", 1, "2021-01-01", 2020), ("g2", 1, "2021-01-03", 2020)])
        games = pd.concat([_team_games([("g0", 1, "2020-01-01", 2019)]), games])
        out = pbp_strength.expected_efg(games, counts, dates, "x").set_index("game_id")
        rim, three = 30 / 50, 1.5 * 15 / 50  # the 2019 season's league values
        self.assertAlmostEqual(_at(out, "g1", "x"), 0.5 * rim + 0.5 * three)
        after = (80 * rim + 150 * rim + 150 * three) / 380  # g1's 80 rim shots + 300 at the shares
        self.assertAlmostEqual(_at(out, "g2", "x"), after)
        self.assertTrue(np.isnan(_at(out, "g0", "x")))  # nothing before the first season


class TestLineupRatings(unittest.TestCase):
    def test_lineups_with_a_missing_player_are_left_out(self) -> None:
        view = pd.DataFrame(
            {"team_id": 1, "game_date": pd.to_datetime(["2021-01-01", "2021-01-02", "2021-01-05"]),
             "p1": [9, 1, 1], "p2": 2, "p3": 3, "p4": 4, "p5": 5,
             "pts_for": [30.0, 10.0, 99.0], "pts_against": [10.0, 10.0, 0.0],
             "poss_for": 20.0, "poss_against": 20.0}
        )  # fmt: skip
        games = _team_games([("g", 1, "2021-01-05", 2020), ("h", 1, "2021-01-05", 2020)])
        missing = pd.DataFrame({"game_id": ["g"], "team_id": [1], "player_id": [9]})
        out = pbp_strength.lineup_ratings(games, view, missing).set_index("game_id")
        overall = 100 * 20 / 40  # both earlier stints; the stint on the day itself is not read
        without = 0.0  # only the stint without player 9
        shrunk = (without * 20 + overall * 2000) / 2020
        self.assertAlmostEqual(_at(out, "g", "lineup_avail_net"), shrunk)
        self.assertAlmostEqual(_at(out, "g", "lineup_avail_gap"), shrunk - overall)
        self.assertEqual(_at(out, "h", "lineup_avail_gap"), 0.0)  # nobody missing


class TestOfficials(unittest.TestCase):
    def test_league_means_come_from_earlier_days(self) -> None:
        games = pd.DataFrame(
            {"game_id": ["a", "b", "c"], "game_date": pd.to_datetime(["2021-01-01", "2021-01-05", "2021-01-05"]),
             "home_win": [1.0, 0.0, 1.0], "expected": 0.5, "fouls": [40.0, 50.0, 30.0],
             "possessions": [100.0, 90.0, 110.0]}
        )  # fmt: skip
        out = officials.game_deviations(games).set_index("game_id")
        self.assertTrue(np.isnan(_at(out, "a", "fouls_dev")))
        self.assertEqual(_at(out, "b", "fouls_dev"), 10.0)  # against game a only
        self.assertEqual(_at(out, "c", "fouls_dev"), -10.0)

    def test_a_crew_reads_only_its_officials_earlier_dates(self) -> None:
        spine = pd.DataFrame({"game_id": ["a", "b", "c"],
                              "game_date": pd.to_datetime(["2021-01-01", "2021-01-02", "2021-01-05"])})  # fmt: skip
        crews = pd.DataFrame({"game_id": ["a", "b", "c", "c"], "official_id": [7, 7, 7, 8]})
        deviations = pd.DataFrame({"game_id": ["a", "b", "c"], "residual": [0.5, 0.3, -0.9],
                                   "fouls_dev": [1.0, 1.0, 1.0], "pace_dev": [0.0, 0.0, 0.0]})  # fmt: skip
        out = officials.crew_tendencies(spine, crews, deviations).set_index("game_id")
        self.assertEqual(_at(out, "a", "crew_home_edge"), 0.0)
        self.assertAlmostEqual(_at(out, "b", "crew_home_edge"), 0.5 / 101)
        self.assertAlmostEqual(_at(out, "c", "crew_home_edge"), (0.8 / 102 + 0.0) / 2)

    def test_a_game_with_a_missing_deviation_counts_for_none(self) -> None:
        spine = pd.DataFrame({"game_id": ["a", "b"],
                              "game_date": pd.to_datetime(["2021-01-01", "2021-01-05"])})  # fmt: skip
        crews = pd.DataFrame({"game_id": ["a", "b"], "official_id": [7, 7]})
        deviations = pd.DataFrame({"game_id": ["a", "b"], "residual": [0.5, 0.1],
                                   "fouls_dev": [float("nan"), 1.0], "pace_dev": [0.0, 0.0]})  # fmt: skip
        out = officials.crew_tendencies(spine, crews, deviations).set_index("game_id")
        self.assertEqual(_at(out, "b", "crew_home_edge"), 0.0)  # game a was not fully known


class TestAvailabilityVariants(unittest.TestCase):
    def test_bench_takes_the_minutes_and_minutes_fill_240(self) -> None:
        pool = pd.DataFrame(
            {"game_id": "g", "team_id": 1, "player_id": [1, 2, 3, 4],
             "exp_min": [30.0, 40.0, 10.0, 10.0], "rating": [20.0, 10.0, 6.0, 4.0],
             "available": [False, True, True, True]}
        )  # fmt: skip
        team_games = pd.DataFrame(
            {"game_id": ["g", "h"], "team_id": [1, 2],
             "game_date": pd.to_datetime(["2021-01-05"] * 2), "season": 2020}
        )  # fmt: skip
        out = availability_variants.availability_variants_frame(pool, team_games).set_index(
            "team_id"
        )
        bench = (10 * 6.0 + 10 * 4.0) / 20  # the available players outside the rotation
        self.assertAlmostEqual(_at(out, 1, "net_missing_strength"), 30 / 48 * (20.0 - bench))
        replacement = 8.0  # REPLACEMENT_GAME_SCORE; three players reach 240 only at the 42 cap
        projected = 42 * ((10.0 - replacement) + (6.0 - replacement) + (4.0 - replacement)) / 48
        self.assertAlmostEqual(_at(out, 1, "projected_strength"), projected)
        self.assertTrue(np.isnan(_at(out, 2, "projected_strength")))  # no pool

    def test_the_pool_has_no_minutes_floor(self) -> None:
        sql = availability_variants.pool_rows_sql("SELECT * FROM silver.games", False)
        self.assertIn("lt.exp_min >= 0.0", sql)

    def test_a_bench_players_appearance_never_enters(self) -> None:
        """He sits in a blowout or plays in garbage time: the features must not tell."""
        spine = warehouse.game_spine_sql().split("UNION ALL")[0]
        history = [*_regulars("001"), *_regulars("003")]
        without_bench = [*history, *_regulars("005")[:2]]  # BENCH did not appear on 005
        with_bench = [*history, *_regulars("005")]
        sql = availability_variants.pool_rows_sql(spine, False)
        shown = {}
        for name, players in (("without", without_bench), ("with", with_bench)):
            rows = _league(players).execute(sql).df()
            rows = rows[(rows["game_id"] == "005") & (rows["team_id"] == A)]
            shown[name] = rows.set_index("player_id")["available"]
        self.assertTrue(shown["without"][BENCH])
        self.assertTrue(shown["with"][BENCH])
        # the rotation's appearance is still read: the star is out of the one game
        missing_star = [*history, *_regulars("005")[1:]]
        rows = _league(missing_star).execute(sql).df()
        self.assertFalse(rows[(rows["game_id"] == "005") & (rows["player_id"] == STAR)]
                         ["available"].iloc[0])  # fmt: skip
        # the default of rotation_rows_sql keeps reading every appearance
        default = _league(without_bench).execute(rotation_rows_sql(spine, min_minutes=0.0)).df()
        bench = default[(default["game_id"] == "005") & (default["player_id"] == BENCH)]
        self.assertFalse(bench["available"].iloc[0])


if __name__ == "__main__":
    unittest.main()
