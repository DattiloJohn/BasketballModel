"""Tests for src.research.stint_ratings (ideas built on stints). Synthetic stints only."""

from __future__ import annotations

import unittest
from typing import Any

import numpy as np
import pandas as pd

from src.research import stint_ratings as sr

TEAMS = (100, 200, 300, 400)


def _synthetic(n_games: int = 600, seed: int = 0) -> tuple[pd.DataFrame, pd.Series[float]]:
    """Stints between four teams of eight players with known offensive and defensive values."""
    rng = np.random.default_rng(seed)
    players = {t: np.arange(t + 1, t + 9) for t in TEAMS}
    truth = pd.Series(rng.normal(0, 4, 32), index=np.concatenate(list(players.values())))
    dates = pd.date_range("2020-10-20", periods=n_games, freq="D")
    rows = []
    for g in range(n_games):
        home, away = rng.choice(TEAMS, 2, replace=False)
        margin = 0.0
        for k in range(12):
            h = np.sort(rng.choice(players[home], 5, replace=False))
            a = np.sort(rng.choice(players[away], 5, replace=False))
            edge = truth[h].sum() - truth[a].sum()
            poss = 10.0
            hp = rng.normal(poss * (1.10 + edge / 200), 3)
            ap = rng.normal(poss * (1.10 - edge / 200), 3)
            row = {"game_id": f"g{g:04d}", "game_date": dates[g], "stint": k, "period": k // 3 + 1,
                   "start": k * 2400, "end": (k + 1) * 2400, "seconds": 240.0,
                   "home_team_id": home, "away_team_id": away, "home_pts": hp, "away_pts": ap,
                   "home_poss": poss, "away_poss": poss, "home_fg3a": 3.0, "home_fg3m": 1.0,
                   "home_fta": 2.0, "home_ftm": 2.0, "away_fg3a": 3.0, "away_fg3m": 1.0,
                   "away_fta": 2.0, "away_ftm": 1.0}  # fmt: skip
            row.update({f"home_{s}": int(p) for s, p in zip(sr.SLOTS, h, strict=True)})
            row.update({f"away_{s}": int(p) for s, p in zip(sr.SLOTS, a, strict=True)})
            rows.append(row)
            margin += hp - ap
    return pd.DataFrame(rows), truth


def _at(frame: pd.DataFrame, key: object, column: str) -> Any:
    return frame[column].to_dict()[key]


class TestRapm(unittest.TestCase):
    stints: pd.DataFrame
    truth: pd.Series[float]

    @classmethod
    def setUpClass(cls) -> None:
        cls.stints, cls.truth = _synthetic()

    def test_recovers_the_players(self) -> None:
        ratings = sr.rapm(self.stints, "2030-01-01", l2=50.0).set_index("player_id")
        fitted = ratings["rapm"].reindex(self.truth.index)
        self.assertGreater(np.corrcoef(fitted, self.truth)[0, 1], 0.8)
        self.assertTrue((ratings["possessions"] > 0).all())

    def test_a_later_game_never_changes_a_rating(self) -> None:
        cutoff = self.stints["game_date"].iloc[len(self.stints) // 2]
        first = sr.rapm(self.stints, cutoff)
        later = self.stints["game_date"] >= cutoff
        changed = self.stints.assign(home_pts=self.stints["home_pts"].where(~later, 99.0))
        pd.testing.assert_frame_equal(first, sr.rapm(changed, cutoff))

    def test_the_prior_pulls_a_rarely_seen_player(self) -> None:
        few = self.stints.head(24)
        prior = pd.DataFrame({"player_id": [101], "o_prior": [5.0], "d_prior": [2.0]})
        ratings = sr.rapm(few, "2030-01-01", l2=1e6, prior=prior).set_index("player_id")
        self.assertAlmostEqual(float(_at(ratings, 101, "o_rapm")), 5.0, places=2)
        self.assertAlmostEqual(float(_at(ratings, 101, "d_rapm")), 2.0, places=2)

    def test_box_prior_round_trip(self) -> None:
        ratings = sr.rapm(self.stints, "2030-01-01", l2=50.0)
        rates = pd.DataFrame({"player_id": self.truth.index, "box": self.truth.to_numpy()})
        models = sr.fit_box_prior(rates, ratings, ["box"])
        prior = sr.box_prior(models, rates, ["box"])
        self.assertGreater(np.corrcoef(prior["o_prior"] + prior["d_prior"], self.truth)[0, 1], 0.8)

    def test_luck_adjustment(self) -> None:
        out = sr.luck_adjusted_points(self.stints.head(1), three_pct=0.5, free_throw_pct=0.75)
        row = out.iloc[0]
        self.assertAlmostEqual(row["home_lucky_pts"], row["home_pts"] - 5 + 4.5 + 1.5)
        self.assertAlmostEqual(row["away_lucky_pts"], row["away_pts"] - 4 + 4.5 + 1.5)


class TestPositions(unittest.TestCase):
    """The lookup gives what ``np.searchsorted`` gives, and falls back when it cannot."""

    def check(self, ids: np.ndarray[Any, Any], values: np.ndarray[Any, Any]) -> None:
        (found,) = sr._positions(ids, values)
        np.testing.assert_array_equal(found, np.searchsorted(ids, values))

    def test_random_ids_match_searchsorted(self) -> None:
        rng = np.random.default_rng(1)
        ids = np.unique(rng.integers(255, 1_650_000, 900))
        self.check(ids, rng.choice(ids, 50_000))

    def test_negative_zero_and_offset_ids(self) -> None:
        self.check(np.array([-7, 0, 3, 90]), np.array([90, -7, 0, 0, 3]))
        self.check(np.array([2_000_000, 2_000_004]), np.array([2_000_004, 2_000_000]))

    def test_a_single_id_and_int32_ids(self) -> None:
        self.check(np.array([42]), np.array([42, 42]))
        self.check(np.array([5, 9, 11], dtype=np.int32), np.array([11, 5], dtype=np.int32))

    def test_a_wide_range_float_ids_or_no_ids_fall_back(self) -> None:
        wide = np.array([1, 10**12])
        self.check(wide, np.array([10**12, 1]))
        self.check(np.array([1.0, 2.0]), np.array([2.0, 1.0]))
        (empty,) = sr._positions(np.array([], dtype=np.int64), np.array([], dtype=np.int64))
        self.assertEqual(len(empty), 0)

    def test_two_arrays_share_one_lookup(self) -> None:
        ids = np.array([3, 5, 8])
        first, second = sr._positions(ids, np.array([8, 3]), np.array([5]))
        self.assertEqual((first.tolist(), second.tolist()), ([2, 0], [1]))


class TestSplitStrength(unittest.TestCase):
    def test_offence_and_defence_are_split_by_availability(self) -> None:
        rows = pd.DataFrame({"game_id": "g", "team_id": 1, "player_id": [1, 2],
                             "exp_min": [48.0, 24.0], "available": [1, 0]})  # fmt: skip
        ratings = pd.DataFrame({"player_id": [1, 2], "o_rapm": [2.0, 4.0], "d_rapm": [1.0, -2.0]})
        out = sr.split_strength(rows, ratings).iloc[0]
        self.assertEqual((out["available_o"], out["available_d"]), (2.0, 1.0))
        self.assertEqual((out["missing_o"], out["missing_d"]), (2.0, -1.0))


class TestPlayerBasedRatings(unittest.TestCase):
    def test_blend_and_preseason_prior(self) -> None:
        blended = sr.blend_with_elo(pd.Series([100.0]), pd.Series([2.0]), weight=0.5)
        self.assertAlmostEqual(float(blended.iloc[0]), 50.0 + 0.5 * sr.ELO_POINTS * 2.0)
        roster = pd.DataFrame(
            {"team_id": [1, 1, 2], "player_id": [7, 8, 9], "exp_min": [48.0, 24.0, 30.0]}
        )
        ratings = pd.DataFrame({"player_id": [7, 8], "rapm": [3.0, -2.0]})
        prior = sr.preseason_prior(roster, ratings).set_index("team_id")["prior"]
        self.assertEqual(prior.to_dict(), {1: 2.0, 2: 0.0})


def _view() -> pd.DataFrame:
    """Team 1: with player 9 on it wins every stint by 4; without him it loses each by 2."""
    rows = []
    for g in range(10):
        for k in range(4):
            star = k < 2
            five = [9, 2, 3, 4, 5] if star else [6, 2, 3, 4, 5]
            rows.append({"game_id": f"g{g}", "stint": k, "period": k + 1, "start": k * 7200,
                         "end": (k + 1) * 7200, "seconds": 720.0, "team_id": 1,
                         "game_date": pd.Timestamp("2021-01-01") + pd.Timedelta(days=g),
                         "pts_for": 24.0 if star else 18.0, "pts_against": 20.0,
                         "poss_for": 20.0, "poss_against": 20.0, "margin_before": 0.0,
                         **{f"p{s}": p for s, p in zip(sr.SLOTS, five, strict=True)}})  # fmt: skip
    return pd.DataFrame(rows)


class TestOnOff(unittest.TestCase):
    def test_on_off_pairs_lineups(self) -> None:
        view = _view()
        table = sr.on_off(view, 1, "2030-01-01", shrink=0.0).set_index("player_id")
        self.assertAlmostEqual(float(_at(table, 9, "on_off")), 30.0)  # +20 on, −10 off per 100
        self.assertTrue(np.isnan(_at(table, 2, "on_off")))  # never off the floor
        pairs = sr.pair_ratings(view, 1, [9, 2, 6], "2030-01-01", shrink=0.0)
        both = pairs[(pairs["player_a"] == 2) & (pairs["player_b"] == 9)]
        self.assertAlmostEqual(float(both["net"].iloc[0]), 20.0)
        poss, net = sr.lineup_history(view, 1, [9, 2, 3, 4, 5], "2021-01-04")
        self.assertEqual((poss, net), (120.0, 20.0))  # three earlier games, two stints each

    def test_a_later_game_never_changes_on_off_or_with_without(self) -> None:
        view = _view()
        later = view["game_date"] >= pd.Timestamp("2021-01-06")
        changed = view.assign(pts_for=view["pts_for"].where(~later, 99.0))
        first = sr.on_off(view, 1, "2021-01-06", shrink=0.0)
        pd.testing.assert_frame_equal(first, sr.on_off(changed, 1, "2021-01-06", shrink=0.0))
        events = pd.DataFrame({"game_id": ["g0", "g9"], "stint": [0, 0], "player_id": [2, 2],
                               "pts": [2.0, 50.0], "assist_by": [0, 0]})  # fmt: skip
        out = sr.with_without(events, view, 2, 9, "pts", "2021-01-06")
        self.assertAlmostEqual(out["with_per100"], 100 * 2 / (5 * 2 * 20))  # g9 is later

    def test_unreconciled_games_are_left_out(self) -> None:
        view = _view().assign(reconciled=lambda f: f["game_id"] != "g0")
        table = sr.on_off(view, 1, "2030-01-01", shrink=0.0).set_index("player_id")
        self.assertAlmostEqual(float(_at(table, 9, "possessions_on")), 9 * 2 * 20.0)

    def test_tonights_lineups_and_units(self) -> None:
        view = _view()
        without_star = sr.available_lineup_rating(
            view, 1, [2, 3, 4, 5, 6], "2030-01-01", shrink=0.0
        )
        self.assertAlmostEqual(without_star, -10.0)
        starters = pd.DataFrame({"game_id": "g0", "team_id": 1, "player_id": [9, 2, 3, 4, 5]})
        units = sr.unit_net_ratings(view[view["game_id"] == "g0"], starters).set_index("unit")
        self.assertAlmostEqual(float(_at(units, "starters", "net")), 5.0)
        self.assertEqual(set(units.index), {"starters"})  # four of five starters stay on


class TestGarbageTime(unittest.TestCase):
    def test_only_a_decided_fourth_quarter_counts(self) -> None:
        stints = pd.DataFrame(
            {"game_id": "g", "period": [1, 3, 4, 4], "start": [0, 14400, 21600, 25200],
             "home_pts": [30.0, 0.0, 0.0, 0.0], "away_pts": [0.0, 0.0, 0.0, 0.0]}
        )  # fmt: skip
        flags = sr.garbage_time(stints).tolist()
        self.assertEqual(flags, [False, False, True, True])
        close = stints.assign(home_pts=np.array([8.0, 0.0, 0.0, 0.0]))
        self.assertEqual(sr.garbage_time(close).tolist(), [False, False, False, False])

    def test_filtered_net_rating(self) -> None:
        view = _view()
        garbage = pd.Series(view["stint"] >= 2)
        out = sr.filtered_net_rating(view, garbage)
        self.assertTrue(np.allclose(out["net_rating"], 20.0))


class TestWinProbability(unittest.TestCase):
    def test_shape(self) -> None:
        p = sr.win_probability(np.array([0.0, 10.0, 10.0, -3.0]),
                               np.array([28800.0, 28800.0, 600.0, 0.0]))  # fmt: skip
        self.assertAlmostEqual(float(p[0]), 0.5)
        self.assertGreater(p[2], p[1])
        self.assertEqual(float(p[3]), 0.0)
        edge = sr.win_probability(np.array([0.0]), np.array([28800.0]), edge=5.0)
        self.assertGreater(float(edge[0]), 0.6)

    def test_a_team_that_led_all_game_scores_near_one(self) -> None:
        view = _view().assign(margin_before=lambda f: 4.0 * f["stint"] + 20.0)
        table = sr.mean_win_probability(view[view["game_id"] == "g0"])
        self.assertGreater(float(table["mean_win_probability"].iloc[0]), 0.8)


class TestPlayers(unittest.TestCase):
    def _events(self) -> pd.DataFrame:
        return pd.DataFrame(
            {"game_id": "g0", "stint": [0, 0, 2, 2], "player_id": [2, 2, 2, 3],
             "action_type": ["Made Shot", "Rebound", "Made Shot", "Made Shot"],
             "pts": [2.0, 0.0, 3.0, 2.0], "reb": [0.0, 1.0, 0.0, 0.0], "assist_by": [9, 0, 6, 2]}
        )  # fmt: skip

    def test_with_and_without_a_teammate(self) -> None:
        view = _view().query("game_id == 'g0'")
        out = sr.with_without(self._events(), view, 2, 9, "pts", "2030-01-01")
        self.assertAlmostEqual(out["with_per100"], 100 * 2 / 40)
        self.assertAlmostEqual(out["without_per100"], 100 * 3 / 40)
        assists = sr.with_without(self._events(), view, 2, 9, "ast", "2030-01-01")
        self.assertAlmostEqual(assists["without_per100"], 100 * 1 / 40)

    def test_assist_network(self) -> None:
        events = pd.DataFrame({"action_type": "Made Shot", "player_id": [2, 2, 3, 4],
                               "assist_by": [9, 9, 9, 0]})  # fmt: skip
        network = sr.assist_network(events)
        self.assertAlmostEqual(sr.assists_to_absent(network, 9, [2]), 2 / 3)
        efg = pd.Series({2: 0.6, 3: 0.4})
        self.assertAlmostEqual(
            sr.network_shooting(network, 9, efg, [2, 3]), 2 / 3 * 0.6 + 1 / 3 * 0.4
        )
        self.assertAlmostEqual(sr.network_shooting(network, 9, efg, [3]), 0.4)

    def test_player_events_match_assisters(self) -> None:
        pbp = pd.DataFrame(
            {"game_id": "g", "team_id": 1, "player_id": [7, 8, 9], "player_name": ["Dort", "Johnson", "Holmgren"],
             "action_type": ["Made Shot", "Rebound", "Made Shot"],
             "description": ["Dort 3PT (3 PTS)", "Johnson REBOUND", "Holmgren Layup (2 PTS) (Ar. Johnson 1 AST)"],
             "is_field_goal": [1, 0, 1], "home_score": [3, 3, 5], "away_score": 0}
        )  # fmt: skip
        events = sr.player_events(pbp)
        self.assertEqual(events["assist_by"].tolist(), [0, 0, 8])
        self.assertEqual(events["pts"].tolist(), [3.0, 0.0, 2.0])

    def test_an_assister_renamed_since_is_found_by_his_plays_and_a_shared_word_is_not(self) -> None:
        pbp = pd.DataFrame(
            {"game_id": "g", "team_id": 1, "player_id": [5, 6, 7, 8],
             "player_name": ["Freedom", "Carter", "Carter Jr.", "Bane"],
             "action_type": ["Rebound", "Missed Shot", "Made Shot", "Made Shot"],
             "description": ["Kanter REBOUND", "MISS Carter 3PT", "Carter Jr. Layup (2 PTS)",
                             "Bane 3PT (3 PTS) (Kanter 1 AST)"],
             "is_field_goal": [0, 1, 1, 1], "home_score": [0, 0, 2, 5], "away_score": 0}
        )  # fmt: skip
        self.assertEqual(sr.player_events(pbp)["assist_by"].tolist(), [0, 0, 0, 5])
        pbp.loc[3, "description"] = "Bane 3PT (3 PTS) (Carter 1 AST)"  # the feed's own name wins
        self.assertEqual(sr.player_events(pbp)["assist_by"].tolist(), [0, 0, 0, 6])

    def test_player_points_come_from_the_shooters_tally_not_the_score(self) -> None:
        pbp = pd.DataFrame(
            {
                "game_id": "g",
                "team_id": 1,
                "player_id": 7,
                "player_name": "Beringer",
                "action_type": ["Made Shot", "Free Throw", "Rebound"],
                "description": [
                    "Beringer Dunk (6 PTS)",
                    "Beringer Free Throw 1 of 2 (7 PTS)",
                    "Beringer REBOUND (Off:1 Def:0)",
                ],
                "is_field_goal": [1, 0, 0],
                "home_score": [6, 6, 7],
                "away_score": 0,
            }
        )  # the score moves a row late
        self.assertEqual(sr.player_events(pbp)["pts"].tolist(), [6.0, 1.0, 0.0])


if __name__ == "__main__":
    unittest.main()
