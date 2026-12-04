"""Tests for src/odds/odds_api_props_players.py: the pools, loose matches and ties.

Hand-made box score rows only; no warehouse, no network.
"""

from __future__ import annotations

import unittest
from unittest import mock

from src.odds import odds_api_props_players as pp

HOME, AWAY, OTHER = 1, 2, 3
APPEARANCES = [
    pp.Appearance("g1", 10, "Nikola Jokić", 2024, HOME, 30.0),
    pp.Appearance("g1", 11, "Jaren Jackson Jr.", 2024, AWAY, 28.0),
    pp.Appearance("g1", 12, "Bench Guy", 2024, AWAY, 0.0),
    pp.Appearance("g0", 13, "Nicolas Claxton", 2024, HOME, 25.0),
    pp.Appearance("g0", 14, "Scratched Star", 2024, AWAY, 30.0),
    pp.Appearance("g0", 15, "Elsewhere Player", 2024, OTHER, 20.0),
    pp.Appearance("g0", 16, "Sam Smith", 2024, HOME, 20.0),
    pp.Appearance("g0", 17, "Sam Smith", 2024, AWAY, 20.0),
    pp.Appearance("g0", 18, "P.J. Tucker", 2024, HOME, 20.0),
]
POOLS = pp.build_pools(APPEARANCES)


def match(name: str, game: str = "g1") -> pp.Match:
    return pp.match_name(name, game, 2024, [HOME, AWAY], POOLS)


class TestNames(unittest.TestCase):
    def test_keys_drop_accents_suffixes_and_middle_initials(self) -> None:
        self.assertEqual(pp.name_keys("Nikola Jokić"), {"nikola jokic"})
        self.assertEqual(pp.name_keys("Jaren Jackson Jr."), {"jaren jackson"})
        self.assertEqual(pp.name_keys("Carlos F. Smith"), {"carlos f smith", "carlos smith"})

    def test_a_trailing_team_tag_is_dropped_but_a_year_in_the_name_is_not_a_tag(self) -> None:
        self.assertEqual(pp.name_keys("Daniel Theis (IND)"), {"daniel theis"})
        self.assertEqual(pp.name_keys("Kyle Lowry (Phi)"), {"kyle lowry"})
        self.assertEqual(pp.name_keys("Jalen (2001) Johnson"), {"jalen johnson"})

    def test_the_feed_aliases_reach_the_box_score_names(self) -> None:
        self.assertIn("bub carrington", pp.prop_keys("Carlton Carrington"))
        self.assertIn("bojan bogdanovic", pp.prop_keys("Bojan Bogdanovich"))
        self.assertIn("danilo gallinari", pp.prop_keys("Danilo Galinari"))
        self.assertIn("gary payton", pp.prop_keys("Gary Payton ll"))

    def test_an_alias_adds_the_box_score_spelling(self) -> None:
        with mock.patch.dict(pp.FEED_ALIASES, {"mo bamba": "mohamed bamba"}):
            self.assertEqual(pp.prop_keys("Mo Bamba"), {"mo bamba", "mohamed bamba"})


class TestMatch(unittest.TestCase):
    def test_exact_names_in_the_game_match_whatever_the_accents_and_suffix(self) -> None:
        self.assertEqual(match("Nikola Jokic"), pp.Match(10, "played_in_game", 1))
        self.assertEqual(match("Jaren Jackson"), pp.Match(11, "played_in_game", 1))

    def test_a_rostered_player_who_did_not_play_matches_in_the_game(self) -> None:
        self.assertEqual(match("Bench Guy"), pp.Match(12, "played_in_game", 1))

    def test_a_player_of_either_team_who_missed_the_game_matches_by_team_season(self) -> None:
        self.assertEqual(match("Scratched Star"), pp.Match(14, "team_season", 1))

    def test_loose_names_match_in_the_game_then_the_teams(self) -> None:
        self.assertEqual(match("Nic Claxton", "g0"), pp.Match(13, "played_in_game_loose", 1))
        self.assertEqual(match("Nic Claxton", "g1"), pp.Match(13, "team_season_loose", 1))

    def test_a_swapped_name_matches_loosely(self) -> None:
        self.assertEqual(match("Claxton Nicolas", "g0"), pp.Match(13, "played_in_game_loose", 1))

    def test_a_middle_initial_in_the_feed_still_matches(self) -> None:
        self.assertEqual(match("Pj Tucker", "g0").player_id, 18)

    def test_league_season_is_the_last_resort_for_another_team(self) -> None:
        self.assertEqual(match("Elsewhere Player"), pp.Match(15, "league_season", 1))

    def test_two_players_of_one_name_are_ambiguous_not_guessed(self) -> None:
        self.assertEqual(match("Sam Smith", "g0"), pp.Match(None, "ambiguous", 2))

    def test_an_unknown_name_is_unmatched(self) -> None:
        self.assertEqual(match("Nobody Atall"), pp.Match(None, "unmatched", 0))


class TestRows(unittest.TestCase):
    def test_the_output_row_has_team_and_whether_the_player_played(self) -> None:
        props = [
            pp.Prop("g1", "Nikola Jokic", 2024, HOME, AWAY),
            pp.Prop("g1", "Bench Guy", 2024, HOME, AWAY),
            pp.Prop("g1", "Scratched Star", 2024, HOME, AWAY),
            pp.Prop("g1", "Nobody Atall", 2024, HOME, AWAY),
        ]
        frame = pp.match_all(props, POOLS)
        self.assertEqual(frame["player_id"].tolist()[:3], [10, 12, 14])
        self.assertTrue(frame["player_id"].isna().iloc[3])
        self.assertEqual(frame["team_id"].tolist()[:2], [HOME, AWAY])
        self.assertTrue(frame["team_id"].isna().iloc[2])  # not in this game's box score
        self.assertEqual(frame["played_in_game"].tolist()[:3], [True, False, False])
        self.assertTrue(frame["played_in_game"].isna().iloc[3])


if __name__ == "__main__":
    unittest.main()
