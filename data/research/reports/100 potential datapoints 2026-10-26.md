# 100 potential datapoints for the NBA home-win model

Researched 2026-10-26 for the home-win model (**W**). Each row is a hypothesis to test
under the project's rules (lag-1 or known before tip-off; chosen on 2012-2018, confirmed on
2019-2025), not a promised gain. The closing line beats the model (Brier 0.1996 vs 0.2045,
2023-2025), so most of these can at best improve accuracy, not betting returns.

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

LightGBM on the adopted inputs plus all 107 family columns (registered with the families): +0.00329 on
2012-2018 (+0.00186 to +0.00462, 2/7 seasons) and −0.00010 on 2019-2025 (−0.00138 to +0.00106, 4/7): worse.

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
2012-02-01 to 2026-02-10): 0 differing cells in all nine gold tables. Its first run flagged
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
- `bronze.nba_schedule`: tip-off times for 2023-2026 only; earlier seasons have dates.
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
| 14 | Body-clock tip time (tip-off in the team's home time zone) | static + have | `body_clock_tip_hour` | West teams in 12 pm ET games; tip times 2023+, else the typical local 7:30 pm | B | +0.00093 / -0.00027 | Built (`gold.team_schedule`); family `travel` tested, **not adopted** |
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

**Test first** (priority A, cheapest): 1, 2, 4, 8 (schedule); 11, 13, 15, 20 (travel); 21, 25 (strength);
34 (form); 53, 54 (luck); 58, 60, 64 (roster); 89, 90 (standings).

**Leakage reminders.** Every result-based value uses earlier games only (frames end at
`1 PRECEDING`; standings as of the day before). Schedule, travel, altitude, conferences and series
state are known before tip-off. Player items reuse the availability rule: who plays is who appeared
(the injury report for upcoming games); ratings, minutes, age and experience come from earlier
appearances or the season's bio. Game-level interactions multiply lagged values only.

**Sources consulted.** The warehouse (read-only queries above), the stats.nba.com probes listed,
the Baseball report and README §9, and README §7/§9 of this project (four factors and LightGBM
not adopted; the home-advantage drift).
