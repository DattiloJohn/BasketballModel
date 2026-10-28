# 100 potential datapoints for the NBA home-win model: research table, then build and test

Researched 2026-10-26 for the home-win model (**W**). Each row is a hypothesis to test
under the project's rules (lag-1 or known before tip-off; chosen on 2012-2018, confirmed on
2019-2025), not a promised gain. The closing line beats the model (Brier 0.1993 vs 0.2045,
2023-2025), so most of these can at best improve accuracy, not betting returns.

**Status (updated 2026-10-26, after the follow-ups).**

- All 100 datapoints were built (six gold tables plus a hand-built arena table) and tested as 12
  families, plus one follow-up family of 16 columns (`lineup14`, section 13). **None was
  adopted**: the adopted model is still `availability C=0.1` with 12 inputs.
- Every family, the follow-up included, helps only on 2019-2025, the seasons that confirm a
  choice, never clearly on 2012-2018, where choices are made. The largest effects: roster
  (−0.00053 / −0.00111) and lineup14 (−0.00017 / −0.00091).
- **All the columns at once** (the adopted 12 inputs and all 13 families: 135 inputs, section 15):
  clearly worse than the adopted model on 2012-2018 (+0.00230, interval above zero, 2/7
  seasons) and better on 2019-2025 (−0.00152, 5/7), so not adopted. "Which inputs help" (the
  strikeout model's group ablation) shows the gain is in the adopted 12 inputs: grown from Elo,
  those 12 reach 0.20538 on 2012-2018 and schedule 0.20534; every larger set is worse than that
  (0.20620 to 0.20770), and inside the full model matchup and travel hurt most.
- Replacing the availability inputs with lineup14 is worse in every season. The 10-model search
  (LightGBM, XGBoost, CatBoost, MLP and others) finds nothing better than the adopted logistic
  model on its 12 inputs.
- Betting: no model beats the closing line reliably. In comparison-only backtests, adding lineup14
  closes about a quarter of the Brier gap to the market (0.20325 against 0.20453 and 0.19926)
  and the model on every column about half (0.20178), with positive honest-test returns in both
  bet seasons (+6.38% and +9.03%) that are each under one standard error. These odds seasons lie
  inside 2019-2025, where every addition looks better, so none of it overrides 2012-2018.
- Every number here was checked: the leakage check finds 0 differences in all 10 gold tables at
  8 cutoffs, and an independent re-implementation reproduces every feature, model score and
  backtest figure (section 14).

**Test results (2026-10-26, re-scored after the data fixes).** All 100 were built and tested;
**no family was adopted**. The numbers below are from after 26 past neutral-site games were
flagged and the 2020 bubble play-in and the NBA Cup finals were added (README §5); the first run
reached the same verdict for every family.
Each family was added to the adopted model (`availability C=0.1`) as 3 candidates (C = 0.01 / 0.1 / 1)
registered before scoring; the best on 2012-2018 was compared with the adopted model game by game
(`python -m src.modeling.model_experiments`, recorded in `meta.model_experiments`). Adoption needs the
rule on both season sets. **Effect** below = the family's Brier change, 2012-2018 / 2019-2025
(negative = better); every row of a family shows the family's result.

| Family | Rows | Best candidate | 2012-2018 (95% CI, seasons better) | 2019-2025 (95% CI, seasons better) | Adopted |
|---|---|---|---|---|---|
| schedule | 1-10 | `availability+schedule C=0.01` | -0.00006 (-0.00065 to +0.00049, 4/7) | -0.00004 (-0.00040 to +0.00033, 5/7) | no |
| travel | 11-20 | `availability+travel C=0.01` | +0.00093 (+0.00035 to +0.00150, 3/7) | -0.00027 (-0.00070 to +0.00014, 6/7) | no |
| strength | 21-28 | `availability+strength C=0.01` | -0.00001 (-0.00052 to +0.00047, 4/7) | -0.00020 (-0.00056 to +0.00015, 6/7) | no |
| form | 29-36 | `availability+form C=0.01` | +0.00006 (-0.00041 to +0.00054, 2/7) | -0.00029 (-0.00062 to +0.00002, 5/7) | no |
| style | 37-52 | `availability+style C=0.01` | +0.00000 (-0.00071 to +0.00069, 3/7) | -0.00062 (-0.00115 to -0.00011, 5/7) | no |
| luck | 53-57 | `availability+luck C=0.01` | +0.00010 (-0.00035 to +0.00055, 4/7) | -0.00030 (-0.00053 to -0.00008, 5/7) | no |
| roster | 58-71 | `availability+roster C=0.01` | -0.00053 (-0.00134 to +0.00024, 4/7) | -0.00111 (-0.00190 to -0.00037, 6/7) | no |
| fatigue | 72-76 | `availability+fatigue C=0.01` | -0.00009 (-0.00055 to +0.00035, 5/7) | -0.00034 (-0.00066 to -0.00006, 6/7) | no |
| matchup | 77-86 | `availability+matchup C=0.01` | +0.00108 (+0.00032 to +0.00178, 3/7) | -0.00054 (-0.00099 to -0.00007, 6/7) | no |
| standings | 87-94 | `availability+standings C=0.01` | +0.00015 (-0.00035 to +0.00069, 3/7) | -0.00033 (-0.00066 to +0.00001, 6/7) | no |
| splits | 95-97 | `availability+splits C=0.01` | +0.00029 (-0.00026 to +0.00083, 2/7) | -0.00030 (-0.00060 to -0.00001, 7/7) | no |
| environment | 98-100 | `availability+environment C=0.01` | -0.00003 (-0.00054 to +0.00047, 5/7) | -0.00044 (-0.00087 to -0.00002, 7/7) | no |

LightGBM on the adopted inputs plus all 107 family columns (registered with the families): +0.00337 on
2012-2018 (+0.00195 to +0.00473, 2/7 seasons) and −0.00016 on 2019-2025 (−0.00144 to +0.00103, 5/7): worse.
(A tree model, it moved slightly when the warehouse was made bit-for-bit reproducible; it was
+0.00329 / −0.00010 before. The verdict is the same.)

**Reading.** Nothing beats the adopted model where choices are made (2012-2018); every family's
interval there includes zero or lies above it. Every family helps a little on 2019-2025, and
eight (style, luck, roster, fatigue, matchup, standings, splits, environment) meet the rule there
alone — roster most (−0.00111, 6/7). A gain that shows only after 2019 is what the protocol exists to refuse: the
choice would be made on the seasons that are meant to confirm it. Twelve families were tested,
so some passing on one season set is expected by chance alone; that is a second reason not to
adopt on 2019-2025 alone.

**Not the home-advantage drift** (checked 2026-10-26). After 2019 the adopted model over-predicts
home wins (mean 57.5% against 55.3% actual), but roster raises that mean (57.6%) rather than
lowering it. With each season's mean home bias removed from both models (a per-season logit
shift to the actual home-win rate, a diagnostic only), the 2019-2025 differences are: roster
−0.00114 (6/7), style −0.00067 (5/7), standings −0.00035 (6/7), fatigue −0.00033 (6/7), luck
−0.00031 (5/7), matchup −0.00027 (6/7), environment −0.00023 (5/7). The drift explains about half
of the matchup and environment gains and none of the roster or style gains, which more likely
reflect the newer era (more rest and load management). The column-missing rate is the same in
both season sets (about 1%, season openers), so the 2012-2018 test is not handicapped. Roster is
the one family with a sizeable selection-period gain (−0.00053, 4/7) and is the best case for a separate,
pre-registered re-test.

**Leakage check** (`python -m src.analysis.truncation_check`, every later result hidden at 8 cutoffs,
2012-02-01 to 2026-02-10): 0 differing cells in all ten gold tables (the nine above and
`gold.team_lineup_metrics`; 80 of 80 checks, re-run 2026-10-26). Its first run flagged
`gold.team_roster_detail` (96 to 1,199 cells per cutoff, only in the starters/bench split): not a
leak but a tie — players with equal expected minutes were split by row order, which changes
between rebuilds. Ties now go to value, then player id (commit 3c7c9e4); the re-check found 0
differences, and the roster, fatigue and environment results above are from after the fix.

**As built** (where a row differs from its first wording): 95-96 are one column,
`venue_split_net_rating` (the home team's home split and the away team's road split, differenced);
20, 21, 93, 94 and 98 are game-level columns in `gold.game_context`; the standings flags enter per
side (`home_clinched`, `away_clinched`, …); 76 is last game's overtime minutes × rotation players
with 30+ minutes in it; the family candidates use 107 columns in all (some rows enter per side).

**Already in the model or already tested, so left out:** Elo (K 20, home +80); season, shrunk and
last-10 net rating; rest days, back-to-backs, games in the last 7 days; neutral site; playoffs;
player availability (available/missing rotation strength, missing minutes) and the ESPN injury
report; the four factors, pace and last season's net rating (`four_factors` candidates, not
adopted); LightGBM on every column (not adopted); the closing line (a benchmark, never an input).

**Checked against the warehouse (read-only, 2026-10-26):**
- `bronze.nba_team_game_log` / `nba_player_game_log` (2010-2026): box score per team and player;
  no per-game advanced fields.
- `bronze.nba_schedule`: tip-off times for 2023-2026 only at first; since the data fixes it is
  loaded for every season from 2010-11, with arena cities (used to flag 26 past neutral-site
  games) and tip-off times.
- `stats.nba.com` season-wide logs, one request per season (probed 2026-10-26): team **Advanced**
  (off/def/net rating, PIE, TS%, AST%, POSS), **Misc** (paint, fast-break, second-chance, off-TOV
  points, both sides), **Scoring** (shot and assist mix), **Opponent**; player **Advanced** (on-court
  net rating, usage, PIE) and **Usage**; `LeagueDashPlayerBioStats` (age, height, experience).
  About 120 requests for 2010-2026.
- Not used (your choice): per-game box scores for referees, hustle, tracking and play-by-play
  (~1,300 requests per season each).

**Codes.** Source: **have** = already in the warehouse; **pull** = a season-wide stats.nba.com log
(cheap); **static** = a hand-built arena table (coordinates, time zone, altitude). Priority:
**A** = test first (cheap, plausible, leakage-safe); **B** = worth a test; **C** = long shot.
**Effect** = walk-forward Brier with the family added to the adopted model, minus without it
(negative = better), 2012-2018 / 2019-2025; filled in when tested.

### 1. Schedule and fatigue (family `schedule`, table `gold.team_schedule`)

| # | Datapoint | Source | Columns | Notes | Pri | Effect | Status |
|---|---|---|---|---|---|---|---|
| 1 | Third game in four nights | have | `three_in_four` | Known pre-game (schedule) | A | -0.00006 / -0.00004 | Built (`gold.team_schedule`); family `schedule` tested, **not adopted** |
| 2 | Fourth game in six nights | have | `four_in_six` | Known pre-game | A | -0.00006 / -0.00004 | Built (`gold.team_schedule`); family `schedule` tested, **not adopted** |
| 3 | Games in the last 14 days | have | `games_last_14_days` | Longer load than the 7-day count already in | B | -0.00006 / -0.00004 | Built (`gold.team_schedule`); family `schedule` tested, **not adopted** |
| 4 | Road-trip game number | have | `road_trip_game` | 0 at home; trips wear on teams | A | -0.00006 / -0.00004 | Built (`gold.team_schedule`); family `schedule` tested, **not adopted** |
| 5 | Home-stand game number | have | `home_stand_game` | 0 on the road | B | -0.00006 / -0.00004 | Built (`gold.team_schedule`); family `schedule` tested, **not adopted** |
| 6 | Game number of the season | have | `season_game_number` | Early-season uncertainty | B | -0.00006 / -0.00004 | Built (`gold.team_schedule`); family `schedule` tested, **not adopted** |
| 7 | First game after a 4+ day break (All-Star, opener) | have | `after_long_break` | Rust | B | -0.00006 / -0.00004 | Built (`gold.team_schedule`); family `schedule` tested, **not adopted** |
| 8 | Back-to-back with travel (second night in another city) | have + static | `b2b_with_travel` | Splits the existing b2b flag | A | -0.00006 / -0.00004 | Built (`gold.team_schedule`); family `schedule` tested, **not adopted** |
| 9 | Overtime minutes in the last 3 games | have | `ot_minutes_last_3` | Hidden load | B | -0.00006 / -0.00004 | Built (`gold.team_schedule`); family `schedule` tested, **not adopted** |
| 10 | Last 10 games of the regular season | have | `season_end_stretch` | Rest and tanking season | B | -0.00006 / -0.00004 | Built (`gold.team_schedule`); family `schedule` tested, **not adopted** |

### 2. Travel and venue (family `travel`, table `gold.team_schedule`)

| # | Datapoint | Source | Columns | Notes | Pri | Effect | Status |
|---|---|---|---|---|---|---|---|
| 11 | Miles travelled since the last game | static | `travel_miles` | Great-circle between arenas | A | +0.00093 / -0.00027 | Built (`gold.team_schedule`); family `travel` tested, **not adopted** |
| 12 | Miles travelled in the last 7 days | static | `travel_miles_7d` | Cumulative | B | +0.00093 / -0.00027 | Built (`gold.team_schedule`); family `travel` tested, **not adopted** |
| 13 | Time zones crossed since the last game (signed east/west) | static | `tz_shift` | Jet lag, eastward worse | A | +0.00093 / -0.00027 | Built (`gold.team_schedule`); family `travel` tested, **not adopted** |
| 14 | Body-clock tip time (tip-off in the team's home time zone) | static + have | `body_clock_tip_hour` | West teams in 12 pm ET games; real tip times for every season (the schedule now covers 2010-11 on) | B | +0.00093 / -0.00027 | Built (`gold.team_schedule`); family `travel` tested, **not adopted** |
| 15 | Altitude of the venue | static | `venue_altitude_ft` | Denver, Utah | A | +0.00093 / -0.00027 | Built (`gold.team_schedule`); family `travel` tested, **not adopted** |
| 16 | Altitude change since the last game | static | `altitude_change_ft` | Arriving at altitude | B | +0.00093 / -0.00027 | Built (`gold.team_schedule`); family `travel` tested, **not adopted** |
| 17 | Cities on the current road trip | have + static | `road_trip_cities` | | C | +0.00093 / -0.00027 | Built (`gold.team_schedule`); family `travel` tested, **not adopted** |
| 18 | First home game after a 3+ game trip | have | `home_after_long_trip` | "Return home" letdown | B | +0.00093 / -0.00027 | Built (`gold.team_schedule`); family `travel` tested, **not adopted** |
| 19 | Team-specific home advantage (home minus road net rating, prior 2 seasons, shrunk) | have | `team_home_edge` | Some arenas are stronger | B | +0.00093 / -0.00027 | Built (`gold.team_schedule`); family `travel` tested, **not adopted** |
| 20 | League home-win rate over earlier seasons | have | `league_home_rate_prior` (game-level) | Fixes README §9 item 2 (home edge fell from 59% to 55%) | A | +0.00093 / -0.00027 | Built (`gold.game_context`); family `travel` tested, **not adopted** |

### 3. Strength variants (family `strength`, table `gold.team_strength_variants`)

| # | Datapoint | Source | Columns | Notes | Pri | Effect | Status |
|---|---|---|---|---|---|---|---|
| 21 | Elo with a season-varying home advantage | have | `elo_logit_hfa` (game-level) | Home edge from earlier seasons; replaces the fixed 80 | A | -0.00001 / -0.00020 | Built (`gold.game_context`); family `strength` tested, **not adopted** |
| 22 | Elo change over the last 10 games | have | `elo_change_10` | Momentum in Elo | C | -0.00001 / -0.00020 | Built (`gold.team_strength_variants`); family `strength` tested, **not adopted** |
| 23 | Marcel prior net rating (3 seasons, 5/4/3, regressed) | have | `marcel_net_rating` | More than last season alone (tested) | B | -0.00001 / -0.00020 | Built (`gold.team_strength_variants`); family `strength` tested, **not adopted** |
| 24 | Prior and season net rating blended (prior fades over 20 games) | have | `blended_net_rating` | | B | -0.00001 / -0.00020 | Built (`gold.team_strength_variants`); family `strength` tested, **not adopted** |
| 25 | Opponent-adjusted net rating (SRS-style, lagged) | have | `srs` | Schedule-strength corrected | A | -0.00001 / -0.00020 | Built (`gold.team_strength_variants`); family `strength` tested, **not adopted** |
| 26 | Opponent-adjusted offensive rating | have | `srs_off` | | B | -0.00001 / -0.00020 | Built (`gold.team_strength_variants`); family `strength` tested, **not adopted** |
| 27 | Opponent-adjusted defensive rating | have | `srs_def` | | B | -0.00001 / -0.00020 | Built (`gold.team_strength_variants`); family `strength` tested, **not adopted** |
| 28 | Strength of schedule to date (mean opponent Elo faced) | have | `sos_elo` | | B | -0.00001 / -0.00020 | Built (`gold.team_strength_variants`); family `strength` tested, **not adopted** |

### 4. Form and luck (family `form`, table `gold.team_strength_variants`)

| # | Datapoint | Source | Columns | Notes | Pri | Effect | Status |
|---|---|---|---|---|---|---|---|
| 29 | Net rating, last 5 games | have | `net_rating_r5` | | B | +0.00006 / -0.00029 | Built (`gold.team_strength_variants`); family `form` tested, **not adopted** |
| 30 | Net rating, last 20 games | have | `net_rating_r20` | | B | +0.00006 / -0.00029 | Built (`gold.team_strength_variants`); family `form` tested, **not adopted** |
| 31 | Win/loss streak (signed) | have | `streak` | Likely no signal | C | +0.00006 / -0.00029 | Built (`gold.team_strength_variants`); family `form` tested, **not adopted** |
| 32 | Season margin standard deviation | have | `margin_sd` | Consistency | C | +0.00006 / -0.00029 | Built (`gold.team_strength_variants`); family `form` tested, **not adopted** |
| 33 | Record in games decided by 5 or fewer | have | `close_game_win_pct` | Luck that regresses | B | +0.00006 / -0.00029 | Built (`gold.team_strength_variants`); family `form` tested, **not adopted** |
| 34 | Pythagorean minus actual win % | have | `pythag_luck` | Luck that regresses | A | +0.00006 / -0.00029 | Built (`gold.team_strength_variants`); family `form` tested, **not adopted** |
| 35 | Net-rating trend (last 5 minus season) | have | `net_rating_trend` | | C | +0.00006 / -0.00029 | Built (`gold.team_strength_variants`); family `form` tested, **not adopted** |
| 36 | Share of wins by 15+ | have | `blowout_win_share` | Dominance | C | +0.00006 / -0.00029 | Built (`gold.team_strength_variants`); family `form` tested, **not adopted** |

### 5. Advanced team box (family `style`, table `gold.team_style`)

All season-to-date from earlier games (frames end at `1 PRECEDING`).

| # | Datapoint | Source | Columns | Notes | Pri | Effect | Status |
|---|---|---|---|---|---|---|---|
| 37 | Player Impact Estimate (team) | pull (Advanced) | `pie` | | B | +0.00000 / -0.00062 | Built (`gold.team_style`); family `style` tested, **not adopted** |
| 38 | True shooting % | pull | `ts_pct` | | B | +0.00000 / -0.00062 | Built (`gold.team_style`); family `style` tested, **not adopted** |
| 39 | Opponent true shooting % | pull | `opp_ts_pct` | | B | +0.00000 / -0.00062 | Built (`gold.team_style`); family `style` tested, **not adopted** |
| 40 | Assist % | pull | `ast_pct` | Ball movement | C | +0.00000 / -0.00062 | Built (`gold.team_style`); family `style` tested, **not adopted** |
| 41 | Assist to turnover | pull | `ast_to` | | C | +0.00000 / -0.00062 | Built (`gold.team_style`); family `style` tested, **not adopted** |
| 42 | Share of points in the paint | pull (Scoring) | `pct_pts_paint` | | C | +0.00000 / -0.00062 | Built (`gold.team_style`); family `style` tested, **not adopted** |
| 43 | Opponent paint points per game | pull (Misc) | `opp_pts_paint` | Rim protection | B | +0.00000 / -0.00062 | Built (`gold.team_style`); family `style` tested, **not adopted** |
| 44 | Fast-break points | pull (Misc) | `pts_fb` | Transition | C | +0.00000 / -0.00062 | Built (`gold.team_style`); family `style` tested, **not adopted** |
| 45 | Opponent fast-break points | pull (Misc) | `opp_pts_fb` | Transition defence | C | +0.00000 / -0.00062 | Built (`gold.team_style`); family `style` tested, **not adopted** |
| 46 | Second-chance points | pull (Misc) | `pts_2nd_chance` | | C | +0.00000 / -0.00062 | Built (`gold.team_style`); family `style` tested, **not adopted** |
| 47 | Points off turnovers | pull (Misc) | `pts_off_tov` | | C | +0.00000 / -0.00062 | Built (`gold.team_style`); family `style` tested, **not adopted** |
| 48 | Opponent points off turnovers | pull (Misc) | `opp_pts_off_tov` | | C | +0.00000 / -0.00062 | Built (`gold.team_style`); family `style` tested, **not adopted** |
| 49 | 3-point attempt rate | pull (Scoring) | `pct_fga_3pt` | Variance and style | B | +0.00000 / -0.00062 | Built (`gold.team_style`); family `style` tested, **not adopted** |
| 50 | Opponent 3-point attempt rate | pull (Opponent) | `opp_fg3a_rate` | | B | +0.00000 / -0.00062 | Built (`gold.team_style`); family `style` tested, **not adopted** |
| 51 | Opponent 3-point % allowed | pull (Opponent) | `opp_fg3_pct` | Mostly luck: test as regression | B | +0.00000 / -0.00062 | Built (`gold.team_style`); family `style` tested, **not adopted** |
| 52 | Unassisted share of made field goals | pull (Scoring) | `pct_uast_fgm` | Shot creation | C | +0.00000 / -0.00062 | Built (`gold.team_style`); family `style` tested, **not adopted** |

### 6. Shooting luck (family `luck`, table `gold.team_style`)

| # | Datapoint | Source | Columns | Notes | Pri | Effect | Status |
|---|---|---|---|---|---|---|---|
| 53 | Own 3P% minus league 3P% (season) | have | `fg3_pct_above_league` | Regresses toward league | A | +0.00010 / -0.00030 | Built (`gold.team_style`); family `luck` tested, **not adopted** |
| 54 | Opponent 3P% minus league | have | `opp_fg3_pct_above_league` | Defence has little control | A | +0.00010 / -0.00030 | Built (`gold.team_style`); family `luck` tested, **not adopted** |
| 55 | Free-throw % | have | `ft_pct` | Close games | C | +0.00010 / -0.00030 | Built (`gold.team_style`); family `luck` tested, **not adopted** |
| 56 | 3P% last 10 minus season | have | `fg3_pct_trend` | Hot/cold; likely noise | C | +0.00010 / -0.00030 | Built (`gold.team_style`); family `luck` tested, **not adopted** |
| 57 | Actual minus expected eFG (from shot mix at league rates) | have + pull | `efg_luck` | Shot quality vs make luck | B | +0.00010 / -0.00030 | Built (`gold.team_style`); family `luck` tested, **not adopted** |

### 7. Player availability v2 (family `roster`, table `gold.team_roster_detail`)

Pool, rotation and injury-report logic reused from `player_availability.py`.

| # | Datapoint | Source | Columns | Notes | Pri | Effect | Status |
|---|---|---|---|---|---|---|---|
| 58 | Best player missing | have | `star_missing` | Top-rated rotation player absent | A | -0.00053 / -0.00111 | Built (`gold.team_roster_detail`); family `roster` tested, **not adopted** |
| 59 | Strength of the two best missing players | have | `top2_missing_strength` | | B | -0.00053 / -0.00111 | Built (`gold.team_roster_detail`); family `roster` tested, **not adopted** |
| 60 | Best available player's rating | have | `star_rating` | Star power | A | -0.00053 / -0.00111 | Built (`gold.team_roster_detail`); family `roster` tested, **not adopted** |
| 61 | Top-3 available strength | have | `top3_available_strength` | | B | -0.00053 / -0.00111 | Built (`gold.team_roster_detail`); family `roster` tested, **not adopted** |
| 62 | Bench strength (rotation beyond the top 5) | have | `bench_strength` | Depth | B | -0.00053 / -0.00111 | Built (`gold.team_roster_detail`); family `roster` tested, **not adopted** |
| 63 | Starters' strength (top 5 by expected minutes) | have | `starters_strength` | | B | -0.00053 / -0.00111 | Built (`gold.team_roster_detail`); family `roster` tested, **not adopted** |
| 64 | Available strength rated by on-court net rating (shrunk) | pull (player Advanced) | `available_onoff_strength` | Captures defence that Game Score misses | A | -0.00053 / -0.00111 | Built (`gold.team_roster_detail`); family `roster` tested, **not adopted** |
| 65 | Usage-weighted offensive rating available | pull (player Advanced) | `available_usage_ortg` | | B | -0.00053 / -0.00111 | Built (`gold.team_roster_detail`); family `roster` tested, **not adopted** |
| 66 | Minutes continuity (share from players with 20+ games on the team) | have | `minutes_continuity` | Chemistry | B | -0.00053 / -0.00111 | Built (`gold.team_roster_detail`); family `roster` tested, **not adopted** |
| 67 | Minute share of players acquired in the last 30 days | have | `new_player_minutes` | Trades | B | -0.00053 / -0.00111 | Built (`gold.team_roster_detail`); family `roster` tested, **not adopted** |
| 68 | Rookie minute share | have + pull (bio) | `rookie_minutes` | | C | -0.00053 / -0.00111 | Built (`gold.team_roster_detail`); family `roster` tested, **not adopted** |
| 69 | Minutes-weighted age | pull (bio) | `rotation_age` | | C | -0.00053 / -0.00111 | Built (`gold.team_roster_detail`); family `roster` tested, **not adopted** |
| 70 | Minutes-weighted height | pull (bio) | `rotation_height` | | C | -0.00053 / -0.00111 | Built (`gold.team_roster_detail`); family `roster` tested, **not adopted** |
| 71 | Strength of players back from a 3+ game absence | have | `returning_strength` | Rust or a boost | B | -0.00053 / -0.00111 | Built (`gold.team_roster_detail`); family `roster` tested, **not adopted** |

### 8. Player fatigue (family `fatigue`, table `gold.team_roster_detail`)

| # | Datapoint | Source | Columns | Notes | Pri | Effect | Status |
|---|---|---|---|---|---|---|---|
| 72 | Starters' minutes last game | have | `starters_minutes_last` | | B | -0.00009 / -0.00034 | Built (`gold.team_roster_detail`); family `fatigue` tested, **not adopted** |
| 73 | Starters' minutes in the last 3 days | have | `starters_minutes_3d` | | B | -0.00009 / -0.00034 | Built (`gold.team_roster_detail`); family `fatigue` tested, **not adopted** |
| 74 | Players with 40+ minutes last game | have | `heavy_minute_players` | | C | -0.00009 / -0.00034 | Built (`gold.team_roster_detail`); family `fatigue` tested, **not adopted** |
| 75 | Best player's minutes last game, when on a back-to-back | have | `star_b2b_minutes` | | C | -0.00009 / -0.00034 | Built (`gold.team_roster_detail`); family `fatigue` tested, **not adopted** |
| 76 | Rotation overtime minutes last game | have | `rotation_ot_minutes` | | C | -0.00009 / -0.00034 | Built (`gold.team_roster_detail`); family `fatigue` tested, **not adopted** |

### 9. Matchup and style (family `matchup`, table `gold.game_context`, game-level)

| # | Datapoint | Source | Columns | Notes | Pri | Effect | Status |
|---|---|---|---|---|---|---|---|
| 77 | Pace × pace | have | `pace_product` | Fast vs slow | C | +0.00108 / -0.00054 | Built (`gold.game_context`); family `matchup` tested, **not adopted** |
| 78 | Home 3PA rate × away 3P% allowed (and the reverse) | pull | `home_3pt_matchup`, `away_3pt_matchup` | | B | +0.00108 / -0.00054 | Built (`gold.game_context`); family `matchup` tested, **not adopted** |
| 79 | Offensive-rebound % × opponent defensive-rebound % | have | `oreb_matchup` | | C | +0.00108 / -0.00054 | Built (`gold.game_context`); family `matchup` tested, **not adopted** |
| 80 | Turnovers forced × opponent turnover rate | have | `tov_matchup` | | C | +0.00108 / -0.00054 | Built (`gold.game_context`); family `matchup` tested, **not adopted** |
| 81 | Paint scoring × opponent paint points allowed | pull | `paint_matchup` | | C | +0.00108 / -0.00054 | Built (`gold.game_context`); family `matchup` tested, **not adopted** |
| 82 | Head-to-head margin this season | have | `h2h_margin_season` | Shrunk; small samples | B | +0.00108 / -0.00054 | Built (`gold.game_context`); family `matchup` tested, **not adopted** |
| 83 | Head-to-head margin last season | have | `h2h_margin_prior` | | C | +0.00108 / -0.00054 | Built (`gold.game_context`); family `matchup` tested, **not adopted** |
| 84 | Lost the last meeting ("revenge") | have | `revenge_home`, `revenge_away` | Likely noise | C | +0.00108 / -0.00054 | Built (`gold.game_context`); family `matchup` tested, **not adopted** |
| 85 | Division and conference game flags | static | `division_game`, `conference_game` | Familiarity | C | +0.00108 / -0.00054 | Built (`gold.game_context`); family `matchup` tested, **not adopted** |
| 86 | Both teams on a back-to-back | have | `both_b2b` | | B | +0.00108 / -0.00054 | Built (`gold.game_context`); family `matchup` tested, **not adopted** |

### 10. Standings and motivation (family `standings`, table `gold.team_standings`)

Standings computed from `silver.games` as of the day before the game.

| # | Datapoint | Source | Columns | Notes | Pri | Effect | Status |
|---|---|---|---|---|---|---|---|
| 87 | Games back from the playoff line (6th seed) | have + static (conferences) | `games_back_playoffs` | | B | +0.00015 / -0.00033 | Built (`gold.team_standings`); family `standings` tested, **not adopted** |
| 88 | Conference rank | have + static | `conference_rank` | | B | +0.00015 / -0.00033 | Built (`gold.team_standings`); family `standings` tested, **not adopted** |
| 89 | Clinched or eliminated | have | `clinched`, `eliminated` | Resting starters; tanking | A | +0.00015 / -0.00033 | Built (`gold.team_standings`); family `standings` tested, **not adopted** |
| 90 | Tanking indicator (bottom 5 after Feb 1) | have | `tank_mode` | | A | +0.00015 / -0.00033 | Built (`gold.team_standings`); family `standings` tested, **not adopted** |
| 91 | Games remaining | have | `games_remaining` | | C | +0.00015 / -0.00033 | Built (`gold.team_standings`); family `standings` tested, **not adopted** |
| 92 | In the play-in race (seeds 7-10 within 2 games) | have + static | `play_in_race` | | B | +0.00015 / -0.00033 | Built (`gold.team_standings`); family `standings` tested, **not adopted** |
| 93 | Playoff series game number and series lead | have | `series_game`, `series_lead` (game-level) | Playoffs only | B | +0.00015 / -0.00033 | Built (`gold.game_context`); family `standings` tested, **not adopted** |
| 94 | Elimination game | have | `elimination_game` (game-level) | Playoffs only | B | +0.00015 / -0.00033 | Built (`gold.game_context`); family `standings` tested, **not adopted** |

### 11. Home and road splits (family `splits`, table `gold.team_strength_variants`)

| # | Datapoint | Source | Columns | Notes | Pri | Effect | Status |
|---|---|---|---|---|---|---|---|
| 95 | Home team's home-only net rating (season) | have | `home_split_net_rating` | | B | +0.00029 / -0.00030 | Built (`gold.team_strength_variants`); family `splits` tested, **not adopted** |
| 96 | Away team's road-only net rating (season) | have | `road_split_net_rating` | | B | +0.00029 / -0.00030 | Built (`gold.team_strength_variants`); family `splits` tested, **not adopted** |
| 97 | Gap between a team's home and road net rating | have | `home_road_gap` | Overlaps 19 | C | +0.00029 / -0.00030 | Built (`gold.team_strength_variants`); family `splits` tested, **not adopted** |

### 12. Environment and experience (family `environment`)

| # | Datapoint | Source | Columns | Notes | Pri | Effect | Status |
|---|---|---|---|---|---|---|---|
| 98 | League scoring level over the last 30 days | have | `league_ortg_30d` (game-level) | Rule and era shifts | C | -0.00003 / -0.00044 | Built (`gold.game_context`); family `environment` tested, **not adopted** |
| 99 | Minutes-weighted league experience (seasons) | pull (bio) | `rotation_experience` | | C | -0.00003 / -0.00044 | Built (`gold.team_roster_detail`); family `environment` tested, **not adopted** |
| 100 | Last game's margin | have | `last_margin` | Momentum; likely none | C | -0.00003 / -0.00044 | Built (`gold.team_strength_variants`); family `environment` tested, **not adopted** |

### 13. Follow-up: the projected lineup's last 14 games (family `lineup14`, table `gold.team_lineup_metrics`)

Added after the report on request; registered as 3 candidates (adopted inputs + family,
C = 0.01 / 0.1 / 1) before scoring. The **projected lineup** is the availability rotation: the
players who play tonight (who appeared in a played game; everyone the injury report does not rule
out of an upcoming one), each weighted by expected minutes. Every player is rated from the summed
box scores of his last 14 appearances before tonight, with his teams' and opponents' totals in
those games, by Basketball-Reference's formulas; PER and Win Shares use the previous season's
league constants. Defence cannot be split by player from box scores, so the defensive four
factors are the team's over its last 14 games. BPM and VORP were left out: BPM 2.0's team
shooting-context baseline is not published.

| # | Datapoint | Source | Columns | Notes | Pri | Effect | Status |
|---|---|---|---|---|---|---|---|
| 101 | Lineup eFG% (projected box score) | have | `lineup14_efg_pct` | (FGM + 0.5 × 3PM) / FGA | B | -0.00017 / -0.00091 | Built; family `lineup14` tested, **not adopted** |
| 102 | Lineup true shooting % | have | `lineup14_ts_pct` | PTS / (2 × (FGA + 0.44 × FTA)) | B | -0.00017 / -0.00091 | Built; family `lineup14` tested, **not adopted** |
| 103 | Lineup turnover % | have | `lineup14_tov_pct` | 100 × TOV / (FGA + 0.44 × FTA + TOV) | B | -0.00017 / -0.00091 | Built; family `lineup14` tested, **not adopted** |
| 104 | Lineup free-throw rate | have | `lineup14_ft_rate` | FTM / FGA (Oliver's factor) | B | -0.00017 / -0.00091 | Built; family `lineup14` tested, **not adopted** |
| 105 | Lineup assist-to-turnover ratio | have | `lineup14_ast_to` | AST / TOV | C | -0.00017 / -0.00091 | Built; family `lineup14` tested, **not adopted** |
| 106 | Lineup offensive rebound % | have | `lineup14_orb_pct` | B-Ref ORB%, minutes-weighted | B | -0.00017 / -0.00091 | Built; family `lineup14` tested, **not adopted** |
| 107 | Lineup defensive rebound % | have | `lineup14_drb_pct` | B-Ref DRB%, minutes-weighted | B | -0.00017 / -0.00091 | Built; family `lineup14` tested, **not adopted** |
| 108 | Lineup usage % | have | `lineup14_usg_pct` | B-Ref USG%, minutes-weighted | C | -0.00017 / -0.00091 | Built; family `lineup14` tested, **not adopted** |
| 109 | Lineup PER | have | `lineup14_per` | Hollinger PER, league average 15 | A | -0.00017 / -0.00091 | Built; family `lineup14` tested, **not adopted** |
| 110 | Lineup Win Shares per 48 | have | `lineup14_ws48` | Oliver ratings; B-Ref marginal points | A | -0.00017 / -0.00091 | Built; family `lineup14` tested, **not adopted** |
| 111 | Lineup on-court net rating | pull (player Advanced) | `lineup14_net_rating` | Possession-weighted | A | -0.00017 / -0.00091 | Built; family `lineup14` tested, **not adopted** |
| 112 | Lineup Player Impact Estimate | have | `lineup14_pie` | NBA formula over whole-game totals | B | -0.00017 / -0.00091 | Built; family `lineup14` tested, **not adopted** |
| 113 | Opponents' eFG% (team, last 14) | have | `team14_opp_efg_pct` | Defensive four factor | B | -0.00017 / -0.00091 | Built; family `lineup14` tested, **not adopted** |
| 114 | Opponents' turnover % (team, last 14) | have | `team14_opp_tov_pct` | Defensive four factor | B | -0.00017 / -0.00091 | Built; family `lineup14` tested, **not adopted** |
| 115 | Defensive rebound % (team, last 14) | have | `team14_drb_pct` | DRB / (DRB + Opp ORB) | B | -0.00017 / -0.00091 | Built; family `lineup14` tested, **not adopted** |
| 116 | Opponents' free-throw rate (team, last 14) | have | `team14_opp_ft_rate` | Defensive four factor | B | -0.00017 / -0.00091 | Built; family `lineup14` tested, **not adopted** |

**Results.**

| Candidate | 2012-2018 (95% CI, seasons better) | 2019-2025 (95% CI, seasons better) | Adopted |
|---|---|---|---|
| `availability+lineup14 C=0.01` (added to the adopted model) | -0.00017 (-0.00086 to +0.00048, 4/7) | -0.00091 (-0.00144 to -0.00041, 7/7) | no |
| `compact+lineup14 C=0.1` (in place of the availability inputs; registered separately) | +0.00126 (+0.00020 to +0.00232, 0/7) | +0.00141 (+0.00016 to +0.00269, 0/7) | no |

Added to the adopted model, lineup14 has the strongest 2019-2025 result of any family (7/7
seasons) but nothing clear on 2012-2018, the same pattern as the research families. In place of
the availability inputs it is worse in every season of both sets: the 14-game efficiency recovers
about 60% of what the availability inputs (82-game ratings of who is missing tonight) add, so it
can complement them at best.

**Checks.** Season-level PER, WS, WS/48, TS%, USG%, ORB% and DRB% from these formulas match
Basketball-Reference to its rounding for 19 player-seasons (Jokić 2016-17 to 2024-25, Draymond
Green 2015-16 to 2024-25). PIE uses the NBA's published whole-game formula; the NBA's per-game
advanced log uses on-court totals instead, and matches ours exactly for the 76 player-games
played start to finish. The leakage check finds 0 differing cells at all 8 cutoffs.

### 14. Other tests after the report

**BaseballModel's model search** (`python -m src.modeling.model_search`, notebook section 10):
the ten BaseballModel families on the adopted model's 12 inputs, trained on 2011-2018 and scored
on 2019-2025 (8,919 games). The adopted model fit once on 2011-2018 scores best (Brier 0.2125, AUC
0.718), then LDA 0.2131, the XGBoost + LightGBM + CatBoost ensemble 0.2132 (the search's pick on
its selection slice), MLP 0.2133, Logistic 0.2134, CatBoost 0.2136, Gradient Boosting 0.2137,
Random Forest 0.2140, LightGBM 0.2142, XGBoost 0.2144, HistGradientBoosting 0.2150, AdaBoost
0.2155 and Elo alone 0.2202 (AUC 0.696). Every family's AUC is 0.709-0.716: the signal is
near-linear, and the searched boosters fit the training seasons harder without scoring better.

**Betting backtest** (re-run 2026-10-27 after the closing prices of 8 neutral-site games were
re-sided to match `silver.games`: the market's Brier moved from 0.19956 to 0.19926; 2023-24 to
2025-26, 3,959 games with a close; each season fit on earlier
seasons only; the honest test chooses the band and edge on season N−1 and bets season N):

| Model | Brier | Market Brier | Pooled ROI, band 0.35-0.65, edge 0 | Honest test, 2025-26 |
|---|---|---|---|---|
| Adopted (`availability C=0.1`) | 0.20453 | 0.19926 | −4.96% (1,276 bets) | −18.23% (86 bets, SE 12.64) |
| Adopted + lineup14 (comparison only) | 0.20325 | 0.19926 | +1.04% (1,306 bets, SE 3.22) | −1.99% (263 bets, SE 7.94) |
| Search winner (ensemble) | 0.20544 | 0.19926 | −6.47% (1,351 bets) | +25.07% (121 bets, SE 15.48) |
| Every column (`all columns C=0.01`, comparison only) | 0.20178 | 0.19926 | −0.08% (1,343 bets, SE 3.22) | +9.03% (186 bets, SE 9.82); 2024-25 +6.38% (133 bets, SE 12.86) |

No model beats the market. The positive figures are within noise (well under two standard
errors), and the odds seasons lie inside the confirmation seasons, so none of them is a reason to
change the model. Of these, only the model on every column placed bets on 2024-25 in its honest test (the others
found no setting that made money on 2023-24).

**Validation** (2026-10-26): lint, strict types and the full test suite pass in both environments. An
independent re-implementation, written from the definitions and sharing no code with the
builders, reproduces with 0 mismatches: Elo (21,697 games), every team-form column (43,394
team-games), the platinum home/away/difference wiring and labels, availability and all 16 lineup14
columns on a 500-game sample (PER and Win Shares by a second implementation), the walk-forward
Brier (0.21200 against Elo's 0.22022) and its per-game probabilities, the paired comparison and
its bootstrap interval, every backtest table row, the model search's stored test scores and all
1,157 upcoming predictions.

### 15. Every column in the model, and which inputs help

**The model on every column.** The adopted model's 12 inputs and all 13 families (135 inputs,
`feature_sets.ALL_COLUMNS_SET`), registered as 3 logistic candidates before scoring
(`model_experiments --all-columns --record`). Best on 2012-2018: C = 0.01 (Brier 0.20770; C = 0.1
0.21155, C = 1 0.21382; the adopted model 0.20539).

| Candidate | 2012-2018 (95% CI, seasons better) | 2019-2025 (95% CI, seasons better) | Adopted |
|---|---|---|---|
| `all columns C=0.01` | +0.00230 (+0.00084 to +0.00372, 2/7) | -0.00152 (-0.00288 to -0.00021, 5/7) | no |

The strongest version of the pattern every family showed: clearly worse where choices are made,
better on the confirming seasons. Notebook section 5 lists it with the families; section 11
backtests it for comparison.

**Which inputs help** (`python -m src.modeling.input_groups`, notebook section 6): BaseballModel's
strikeout group ablation. The model on every column (C = 0.01) refitted walk-forward without each
of the 18 input groups (`feature_sets.INPUT_GROUPS`) and grown group by group from Elo; each value
is the mean of the season Brier scores, 2012-2018 / 2019-2025, and `change` is a row minus the
full set (**positive = the group helps**).

| Without | Inputs | Brier 2012-2018 | Brier 2019-2025 | Change 2012-2018 | Change 2019-2025 |
|---|---|---|---|---|---|
| (all groups) | 135 | 0.20770 | 0.21073 | 0 | 0 |
| roster | 121 | 0.20782 | 0.21116 | +0.00012 | +0.00043 |
| fatigue | 130 | 0.20776 | 0.21071 | +0.00007 | -0.00001 |
| splits | 133 | 0.20775 | 0.21078 | +0.00006 | +0.00006 |
| rest | 131 | 0.20775 | 0.21068 | +0.00005 | -0.00005 |
| elo | 134 | 0.20771 | 0.21075 | +0.00001 | +0.00003 |
| game_type | 133 | 0.20769 | 0.21081 | -0.00001 | +0.00009 |
| team_form | 133 | 0.20767 | 0.21072 | -0.00003 | -0.00001 |
| lineup14 | 119 | 0.20767 | 0.21079 | -0.00003 | +0.00006 |
| availability | 132 | 0.20765 | 0.21078 | -0.00004 | +0.00005 |
| schedule | 125 | 0.20764 | 0.21056 | -0.00005 | -0.00017 |
| standings | 122 | 0.20759 | 0.21079 | -0.00011 | +0.00007 |
| form | 127 | 0.20757 | 0.21072 | -0.00012 | -0.00001 |
| environment | 132 | 0.20755 | 0.21069 | -0.00014 | -0.00004 |
| style | 119 | 0.20755 | 0.21034 | -0.00015 | -0.00039 |
| strength | 127 | 0.20752 | 0.21057 | -0.00017 | -0.00016 |
| luck | 130 | 0.20740 | 0.21067 | -0.00030 | -0.00006 |
| travel | 125 | 0.20689 | 0.21064 | -0.00081 | -0.00009 |
| matchup | 122 | 0.20671 | 0.21078 | -0.00099 | +0.00005 |

| Grown from Elo | Inputs | Brier 2012-2018 | Brier 2019-2025 |
|---|---|---|---|
| elo | 1 | 0.20995 | 0.21912 |
| + team_form | 3 | 0.20943 | 0.21834 |
| + rest | 7 | 0.20881 | 0.21719 |
| + game_type | 9 | 0.20888 | 0.21721 |
| + availability (the adopted model's inputs) | 12 | **0.20538** | 0.21200 |
| + schedule | 22 | 0.20534 | 0.21213 |
| + travel | 32 | 0.20627 | 0.21203 |
| … + roster (12 groups) | 83 | 0.20646 | 0.21097 |
| all 18 groups | 135 | 0.20770 | 0.21073 |

**Reading.** Inside the all-columns model, with so many overlapping inputs, no group is worth
much on its own: the largest help on 2012-2018 is roster's +0.00012. Roster, splits and Elo help
on both season sets (Elo and splits by +0.00006 or less). Two groups hurt on 2012-2018 by about
0.001 each — matchup and travel — and dropping both still leaves the model behind the adopted one
(0.20592 against 0.20539). Grown from Elo, the error falls as team form, rest and above all
availability come in (game type alone adds 0.00007), reaching 0.20538 with the adopted model's 12
inputs (this table's C = 0.01 and mean of season Briers; the adopted model itself, C = 0.1 and
pooled over games, scores 0.20539 / 0.21200); schedule takes it to 0.20534. Travel then adds
0.00093, and every later set stays worse on 2012-2018 than the 12 inputs, although a few groups
(strength, form, roster, splits) lower it slightly where they are added; 2019-2025 improves
overall (0.21200 to 0.21073) but not at every step. The gain is in the adopted 12 inputs; the
families carry the post-2019 lift seen throughout this report.

**What is left.** A separate, pre-registered re-test of roster (the one family with a sizeable
2012-2018 gain). BPM and VORP, if Basketball-Reference's shooting-context baseline becomes
available. Beyond box scores: play-by-play (on/off, lineup combinations), referees, tracking —
the data the closing line most likely carries and these 116 datapoints (123 family columns) do not.

**Test first** (priority A, cheapest): 1, 2, 4, 8 (schedule); 11, 13, 15, 20 (travel); 21, 25 (strength);
34 (form); 53, 54 (luck); 58, 60, 64 (roster); 89, 90 (standings).

**Leakage reminders.** Every result-based value uses earlier games only (frames end at
`1 PRECEDING`; standings as of the day before). Schedule, travel, altitude, conferences and series
state are known before tip-off. Player items reuse the availability rule: who plays is who appeared
(the injury report for upcoming games); ratings, minutes, age and experience come from earlier
appearances or the season's bio. Game-level interactions multiply lagged values only.

**Sources consulted.** The warehouse (read-only queries above), the stats.nba.com probes listed,
the Baseball report and README §9, and README §7/§9 of this project (four factors and LightGBM
not adopted; the home-advantage drift). For section 13: Basketball-Reference's methodology pages
for PER, Win Shares, Dean Oliver's individual ratings, BPM 2.0 and the glossary (USG%, ORB%, DRB%,
TS%, eFG%, possessions), and its player pages for the season values the formulas were checked
against.
