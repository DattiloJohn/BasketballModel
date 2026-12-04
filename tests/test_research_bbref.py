"""Tests for the Basketball-Reference parsers (HTML in the sites' structure) and features."""

from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from src.bbref import fetch_college as fc
from src.bbref import parse_bbref as pb
from src.research import bbref_features as bf

TRANSACTIONS = """<ul class="page_index">
<li><span>June 26, 2024</span><p>The <a data-attr-from="NYK" href="/teams/NYK/2025.html">New York
Knicks</a> traded <a href="/players/g/georgky01.html">Kyshawn George</a> to the <a data-attr-to="WAS"
href="/teams/WAS/2025.html">Washington Wizards</a> for <a href="/players/j/jonesdi01.html">Dillon
Jones</a>.</p></li>
<li><span>November 5, 2024</span><p><a href="/players/e/embiijo01.html">Joel Embiid</a> was suspended
by the league. (3-game suspension)</p><p>The <a data-attr-to="CHO" href="/teams/CHO/2025.html">Charlotte
Hornets</a> signed <a href="/players/s/simsja01.html">Jaylen Sims</a> to a 10-day contract.</p></li>
<li><span>November 9, 2024</span><p>The <a data-attr-from="BOS" href="/teams/BOS/2025.html">Boston
Celtics</a> converted <a href="/players/d/davisjd01.html">JD Davison</a> from a two-way contract to a
regular contract.</p><p>The <a data-attr-from="BOS" href="/teams/BOS/2025.html">Boston Celtics</a>
assigned <a href="/players/d/davisjd01.html">JD Davison</a> to the Maine Celtics of the G-League.</p>
</li></ul>"""

TRADES_2010 = """<ul class="page_index"><li><span>July 8, 2010</span>
<p>The <a data-attr-from="CHI" href="/teams/CHI/2011.html">Chicago Bulls</a> traded <a
href="/players/a/austima01.html">Mario Austin</a> to the <a data-attr-to="UTA"
href="/teams/UTA/2011.html">Utah Jazz</a> for <a href="/players/b/boozeca01.html">Carlos Boozer</a>
and a 2011 2nd round draft pick (<a href="/players/l/leema01.html">Malcolm Lee</a> was later
selected).</p></li>
<li><span>August 11, 2010</span><p>In a 4-team trade, the <a data-attr-from="HOU"
href="/teams/HOU/2011.html">Houston Rockets</a> traded <a href="/players/a/arizatr01.html">Trevor
Ariza</a> to the <a data-attr-to="NOH" href="/teams/NOH/2011.html">New Orleans Hornets</a>; the <a
data-attr-from="IND" href="/teams/IND/2011.html">Indiana Pacers</a> traded <a
href="/players/m/murphtr01.html">Troy Murphy</a> to the <a data-attr-to="NJN"
href="/teams/NJN/2011.html">New Jersey Nets</a>; the <a data-attr-from="NJN"
href="/teams/NJN/2011.html">New Jersey Nets</a> traded <a href="/players/l/leeco01.html">Courtney
Lee</a> to the <a data-attr-to="HOU" href="/teams/HOU/2011.html">Houston Rockets</a>; and the <a
data-attr-from="NOH" href="/teams/NOH/2011.html">New Orleans Hornets</a> traded <a
href="/players/c/collida01.html">Darren Collison</a> and <a href="/players/p/poseyja01.html">James
Posey</a> to the <a data-attr-to="IND" href="/teams/IND/2011.html">Indiana Pacers</a>.</p></li>
</ul>"""

TEAM_PAGE = """<div><!--
<table id="salaries2"><thead><tr><th data-stat="ranker">Rk</th></tr></thead><tbody>
<tr><th data-stat="ranker">1</th><td data-stat="player" data-append-csv="brownja02">Jaylen Brown</td>
<td data-stat="salary">$49,205,800</td></tr>
<tr><th data-stat="ranker">2</th><td data-stat="player" data-append-csv="x01">X</td>
<td data-stat="salary"></td></tr></tbody></table>
--></div>"""

DRAFT_PAGE = """<table id="stats"><tbody>
<tr><th data-stat="ranker">1</th><td data-stat="pick_overall"><a href="#">1</a></td>
<td data-stat="team_id"><a href="/teams/CHO/draft.html">CHO</a></td><td data-stat="player">
<a href="/players/s/sheppre01.html">Reed Sheppard</a></td><td data-stat="college_name">Kentucky</td></tr>
<tr class="thead"><td data-stat="pick_overall">Pk</td></tr>
<tr><th data-stat="ranker">2</th><td data-stat="pick_overall"><a href="#">2</a></td>
<td data-stat="team_id">WAS</td><td data-stat="player"><a href="/players/s/sarral01.html">Alex
Sarr</a></td><td data-stat="college_name"></td></tr></tbody></table>"""

COLLEGE_PAGE = """<table id="players_per_game"><tbody>
<tr><th data-stat="year_id">2023-24</th><td data-stat="team_name_abbr">Kentucky</td>
<td data-stat="class">FR</td><td data-stat="games">33</td><td data-stat="mp_per_g">20.0</td>
<td data-stat="pts_per_g">12.5</td><td data-stat="efg_pct">.679</td></tr>
<tr><th data-stat="year_id">Career</th><td data-stat="games">33</td></tr></tbody></table>"""


class TestParsers(unittest.TestCase):
    def test_transactions(self) -> None:
        rows = pb.transactions(TRANSACTIONS)
        self.assertEqual(
            rows["kind"].tolist(),
            ["traded", "traded", "suspended", "signed", "converted", "assigned"],
        )
        self.assertEqual(rows["contract"].tolist(), ["", "", "", "ten_day", "regular", ""])
        self.assertEqual((rows["from_team"].iloc[0], rows["to_team"].iloc[0]), ("NYK", "WAS"))
        self.assertEqual((rows["from_team"].iloc[1], rows["to_team"].iloc[1]), ("WAS", "NYK"))
        self.assertEqual(rows["to_team"].iloc[3], "CHA")  # CHO is the NBA's CHA
        self.assertEqual(int(rows["games"].iloc[2]), 3)
        self.assertEqual(rows["bbref_id"].iloc[2], "embiijo01")

    def test_multi_team_trades_and_players_named_for_picks(self) -> None:
        rows = pb.transactions(TRADES_2010)
        moves = list(zip(rows["player"], rows["from_team"], rows["to_team"], strict=True))
        self.assertEqual(moves, [
            ("Mario Austin", "CHI", "UTA"), ("Carlos Boozer", "UTA", "CHI"),  # Malcolm Lee: a pick
            ("Trevor Ariza", "HOU", "NOP"), ("Troy Murphy", "IND", "BKN"),
            ("Courtney Lee", "BKN", "HOU"), ("Darren Collison", "NOP", "IND"),
            ("James Posey", "NOP", "IND"),
        ])  # fmt: skip

    def test_salaries_inside_a_comment(self) -> None:
        table = pb.salaries(TEAM_PAGE)
        self.assertEqual(table["salary"].iloc[0], 49205800)
        self.assertTrue(pd.isna(table["salary"].iloc[1]))

    def test_draft_and_college(self) -> None:
        picks = pb.draft(DRAFT_PAGE)
        self.assertEqual(picks["pick"].tolist(), [1, 2])
        self.assertEqual(picks["team"].tolist(), ["CHA", "WAS"])
        self.assertEqual((picks["college"].iloc[0], picks["college"].iloc[1]), ("Kentucky", None))
        seasons = fc.college_seasons(COLLEGE_PAGE)
        self.assertEqual(len(seasons), 1)
        self.assertEqual(float(seasons["efg_pct"].iloc[0]), 0.679)
        rates = bf.college_rates(seasons)
        self.assertEqual(float(rates["pts_per40"]), 25.0)
        html = (
            'x <a href="https://www.sports-reference.com/cbb/players/reed-sheppard-2.html?utm=1">'
        )
        self.assertEqual(fc.college_link(html),
                         "https://www.sports-reference.com/cbb/players/reed-sheppard-2.html")  # fmt: skip


class TestFeatures(unittest.TestCase):
    def test_trade_limbo_counts_the_days_before(self) -> None:
        trades = pb.transactions(TRANSACTIONS)
        games = pd.DataFrame({"game_id": ["a", "b", "c"], "team_id": 1, "team": "NYK",
                              "game_date": ["2024-06-26", "2024-06-28", "2024-07-01"]})  # fmt: skip
        out = bf.trade_limbo(trades, games)
        self.assertEqual(out["traded_away"].tolist(), [0, 1, 0])  # same day never counts
        self.assertEqual(out["received"].tolist(), [0, 1, 0])

    def test_short_contract_share(self) -> None:
        contracts = bf.contract_types(pb.transactions(TRANSACTIONS))
        expected = pd.DataFrame({"game_id": ["g", "g", "h", "h"], "team_id": 1,
                                 "game_date": ["2024-11-06", "2024-11-06", "2024-11-10", "2024-11-10"],
                                 "bbref_id": ["simsja01", "z", "davisjd01", "z"],
                                 "minutes": [12.0, 36.0, 10.0, 30.0]})  # fmt: skip
        out = bf.short_contract_share(expected, contracts).set_index("game_id")
        self.assertAlmostEqual(out["short_contract_share"].to_dict()["g"], 0.25)
        self.assertEqual(out["short_contract_share"].to_dict()["h"], 0.0)  # converted to regular

    def test_suspended_games(self) -> None:
        team_games = pd.DataFrame({"bbref_id": "embiijo01", "team_id": 20,
                                   "game_id": ["a", "b", "c", "d", "e"],
                                   "game_date": pd.date_range("2024-11-03", periods=5, freq="2D")})  # fmt: skip
        out = bf.suspended_games(pb.transactions(TRANSACTIONS), team_games)
        self.assertEqual(out["game_id"].tolist(), ["b", "c", "d"])

    def test_salaries_and_former_teams(self) -> None:
        salaries = pd.DataFrame({"season": 2024, "team": "BOS", "bbref_id": ["a", "b"],
                                 "salary": [30.0, 10.0]})  # fmt: skip
        out = bf.salary_features(salaries)
        self.assertEqual(out["salary_rank"].tolist(), [1.0, 2.0])
        self.assertEqual(out["payroll_share"].tolist(), [0.75, 0.25])
        appearances = pd.DataFrame({"player_id": 1, "game_id": ["1", "2", "3"],
                                    "game_date": pd.date_range("2024-01-01", periods=3),
                                    "team_id": [10, 20, 20], "opponent_id": [20, 10, 30]})  # fmt: skip
        self.assertEqual(bf.former_team(appearances).tolist(), [0, 1, 0])

    def test_lottery(self) -> None:
        for era in ("2019", "1994"):
            picks = np.array(bf.lottery_expected_picks(era))
            self.assertAlmostEqual(picks.sum(), sum(range(1, 15)))
            self.assertTrue(np.all(np.diff(picks) >= -1e-9))  # a worse record never hurts
        self.assertAlmostEqual(bf.lottery_expected_picks("2019")[0], 3.7, places=1)
        self.assertGreater(bf.tank_incentive(5, "2019"), 0.0)
        self.assertEqual(bf.tank_incentive(15, "2019"), 0.0)
        self.assertEqual(bf.lottery_era(2019), "2019")
        draft = pd.DataFrame({"pick": [1, 2, 3], "team": ["A", "C", "D"]})
        self.assertEqual(
            bf.owns_lottery_pick(draft, ["A", "B", "C"]), {"A": True, "B": False, "C": True}
        )

    def test_rookie_prior(self) -> None:
        rng = np.random.default_rng(0)
        frame = pd.DataFrame({"pick": rng.integers(1, 61, 80), "pts_per40": rng.normal(20, 4, 80)})
        frame["rating"] = -np.log(frame["pick"]) + 0.1 * frame["pts_per40"]
        prior = bf.RookiePrior.fit(frame, "rating", alpha=0.01)
        new = pd.DataFrame({"pick": [1, 60], "pts_per40": [20.0, 20.0]})
        first, last = prior.predict(new)
        self.assertGreater(first, last)


if __name__ == "__main__":
    unittest.main()
