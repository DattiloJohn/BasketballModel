# 200 research ideas for the moneyline, prop and betting models (2026-11-16)

Each row is a hypothesis to register and test under the project's rules, not a promised gain. **Updated** says at a glance where each idea stands; **Effect** (2012-2018 / 2019-2025, negative = better) and **Status** give the result and the section of M with the details.

**Progress (2026-12-04): 177 of 200 ideas updated (ideas 3, 34, 35, 46, 50, 60, 75 and 93 scored 12-04).** The functions built for the report were checked against the raw data on 2026-12-03 (`validation of the 200-ideas build 2026-12-03.md`, with a module-by-module coverage table): nine fixes; the injury parser is verified on all 15,036 reports (pdfplumber against PDFKit, row for row, 12-03). On 12-04 the play-by-play of every season and the injury archive with its quarter-hour reports were loaded and tied out (README §2); the season dashboards were pulled and checked (12-04).

| Updated | Ideas | Count |
|---|---|---|
| **Adopted** 11-17 / 11-24 | 123, 124, 132, 153, 154 (points and PRA), 171 (points); 121, 129, 128, 47 (the minutes batch: points, rebounds, PRA); 161 (zero-inflation: points, rebounds, 11-24) | 11 |
| **Adoptable**, your call | 86 (moneyline margin model), 173 (rebounds bagging) | 2 |
| Tested, no | 90, 91, 100, 106, 118, 162; 125, 133, 141, 148 (the context batch); 165; 27, 61, 63, 65, 69 (the stint batch, 12-04); 34, 35 (the availability batch, 12-04); 75, 93 (the structure batch, 12-04); 138, 139 (the tracking batch, 12-07) and 5, their data | 23 |
| **Scored**, meets the family rule; not better than the adopted model (12-04) | 26, 29 (stint RAPM), 45 (its RAPM part), 80 (blended with Elo), 28 (box-prior RAPM) | 5 |
| Diagnostic done | 109, 113, 114, 184, 187, 188, 189, 196, 199; 3, 46, 60 (the injury-report rescoring, 12-04); 50 (the ladder, backtest version, 12-04) | 13 |
| Already in | 76, 107, 134, 137, 159, 169 | 6 |
| Deferred | 167, 168 | 2 |
| Built as a function, not scored (12-02) | 16, 20, 21, 30, 31, 32, 33, 36, 37, 38, 39, 40, 41, 42, 43, 44, 48, 49, 52, 53, 54, 55, 56, 57, 58, 59, 62, 64, 66, 67, 68, 70, 71, 72, 73, 74, 77, 78, 79, 81, 82, 83, 84, 85, 87, 88, 89, 92, 94, 95, 96, 97, 98, 99, 101, 102, 103, 104, 110, 112, 115, 116, 117, 119, 120, 122, 126, 127, 130, 131, 136, 140, 142, 144, 146, 147, 149, 150, 151, 152, 155, 156, 157, 158, 160, 163, 164, 166, 170, 172, 174, 175, 180, 186, 191, 195, 197, 200 | 98 |
| Pulled, not loaded (12-05) | 7, 8 (of tracking, hustle, matchups: 29,881 requests saved in the last run, 0 failed; 17,123, 13,177 and 11,868 files on disk; 28 matchups, 1 tracking and 1 hustle file are empty or partial and are not refetched) | 2 |
| Loaded, not scored (12-04) | 1, 2, 4, 6, 51 | 5 |
| Data pulled, not scored (12-03 / 12-04) | 9, 11, 12, 13, 14, 22, 23, 24, 25 | 9 |
| Superseded (12-04) | 10 (by the stints of idea 1) | 1 |
| Source found, not built (12-03) | 18, 19 | 2 |
| — (not started) | the other 21 | 21 |

## Context

What the repository already shows, and what it means for where to look next:

- **Moneyline.** The signal is near-linear (10 model families tie; AUC 0.709-0.716). 116 datapoints
  in 13 families were built from box scores, schedules and season dashboards; every one helps only
  on 2019-2025. The close beats the model by about 0.005 Brier (0.1993 vs 0.2045). More box-score
  roll-ups will not close that gap. What the market has and the model lacks: **better player
  ratings** (the availability rating is Game Score, no defence, no on/off), **true pre-tip
  availability** (players out since opening night are invisible; no designations; no history of
  reports before 2026-10-26), **play-by-play-derived strength** (garbage time, luck, lineups) and
  **referees**. The report's own "what is left" says the same.
- **Props.** Minutes are the largest error (knowing them would cut CRPS 6-12%); the books know
  starters, minutes limits and the game total. Tested and flat: opponent style allowed, travel,
  usage/PIE, EWM minutes, H2H, Kalman margin alone, PyMC, the 10-family search. Adopted: mean-binned
  dispersion, opponent-vs-position, the `eng_*` columns. Untested: starters, a real minutes
  distribution, teammate-absence redistribution, tracking data, zero-inflation, joint PRA.
- **Betting.** Only 2-3 odds seasons; nothing beats the close. Rebound/assist unders are a lead.
  Hourly moneyline snapshots since 2020 and 30-minute prop offsets exist but are used only at the close.

So the 200 ideas lean to new information (sections A-C), then modelling changes that address
the era effect (E-F), then props minutes and distributions (G-I). None repeats the 116 tested
datapoints or the tested prop groups.

**Key.** Model: **W** moneyline, **P** props, **B** betting, **X** all. Cost: **have** (in the
warehouse), **pull** (season-wide stats.nba.com, cheap), **heavy** (per-game requests, ~1,300 per
season), **ext** (outside source), **$** (Odds API credits). Priority **A/B/C**. ⚠ = touches the
"prices are never inputs" rule and needs your decision first.

---

## A. New data sources (1-25)

| # | Updated | Idea | Model | Cost | Pri | Effect | Status |
|---|---|---|---|---|---|---|---|
| 1 | Loaded, not scored (12-04) | Play-by-play for every season → `silver.stints` (ten players on court, possessions, points per stint). The base for 26-29, 39-41, 61, 65, 136, 156 | X | heavy | A |  | `nba.fetch_game_detail` (play-by-play, rotations), `nba.load_game_detail` → `bronze.nba_pbp`, `bronze.nba_rotation`, `silver.stints`; a 105-game sample reconciles exactly (scores, margins, five a side, minutes within 0.05); validated 12-03 on a sample; pulled and loaded 12-04 for every season 2010-11 to 2026-27 (20,551 games, 10.1 million plays, 627,309 stints), after a fix (points from each play, not the running score the feed garbles from 2016-17); tied to the box scores on every game: final score 100% to 2023-24 and 99.4-99.7% after, player box counts 99.993%, plus-minus 99.37% (README §2, `stints.py`) |
| 2 | Loaded, not scored (12-04) | Historical starters (`START_POSITION` from per-game box scores) | X | heavy | A |  | Starters from the rotation (in at tip-off): `features.stints.starters`; five per team-game on the sample; the rotations of every season loaded 12-04 (`bronze.nba_rotation`, 1.31 million stints) |
| 3 | Diagnostic done (12-04) | NBA official injury report archive (hourly PDFs, 2021-22 on): designations as of each hour, so past seasons can be backtested time-safely | X | ext | A |  | `src.nba.fetch_injury_reports` (hourly PDFs 10 AM-9 PM ET, 2020-21 on; started 12-02), `injury_report_parse` (checked on reports from six seasons), `load_injury_reports` → `bronze.nba_injury_reports`; the load waits on `pdfplumber` being installed; archive pulled 12-03 (15,036 reports, 2020-21 to 2026-12-02); parser validated on all of it as PDFKit text (Out → appeared 0.09%, players matched 97.6% on box scores, 99.3% with the team rosters `load_team_rosters` adds); parsed with pdfplumber and checked against PDFKit on every report (12-03); loaded 12-04 with the quarter-hour reports: 24,235 reports, 2,014,938 rows, 99.26% of listings matched (99.0% worst season); every header time falls in its file's slot (hourly files 2020-21 to 2024-25 are stamped :30); used for the rescoring of ideas 46 and 60 (§M14) |
| 4 | Loaded, not scored (12-04) | Referee crews per game (box-score summary) and the 9 am ET daily assignment for upcoming games | X | heavy | A |  | Officials from `BoxScoreSummaryV3` → `bronze.nba_officials` (loaded 12-04: 62,882 rows, 20,816 game summaries; three 2025-26 summaries empty at the source); the 9 am daily assignment (an outside page) is not built |
| 5 | Loaded (12-07), no gain through 138, 139 | Player tracking box scores (2013-14 on): potential assists, rebound chances, touches, passes, drives, distance | P | heavy | A |  | `load_tracking` → `bronze.nba_player_tracking`, 363,957 player-games (§M19). The box score has **no potential assists, drives or contested rebounds** |
| 6 | Loaded, not scored (12-04) | Shot-chart detail (every shot's location, all seasons) | X | pull (per team-season) | A |  | Shot locations come with the play-by-play (x, y, distance): no separate shot-chart pull; loaded with it 12-04 (`bronze.nba_pbp`) |
| 7 | Pulled, not loaded (12-05) | Hustle box scores (2016 on): deflections, contested shots, box-outs, screen assists | X | heavy | B |  | `fetch_game_detail --endpoints hustle` (2016-17 on), a second pass |
| 8 | Pulled, not loaded (12-05) | Matchup box scores (2017 on): who guarded whom, possessions, points allowed | P | heavy | B |  | `fetch_game_detail --endpoints matchups` (2017-18 on; about 214 KB a game), a second pass |
| 9 | Data pulled, not scored (12-04) | Rim-protection dashboard (`leaguedashptdefend`): FG% allowed at the rim per defender | X | pull | B |  | `fetch_season_detail` (`rim_defense`), queued after the per-game pull |
| 10 | Superseded by idea 1 (12-04) | Five-man and two-man lineup dashboards by season (a cheap stand-in for stints) | W | pull | B |  | `fetch_season_detail` (`lineups5`, `lineups2`); season totals, so the stints (idea 1) replace them for anything within a season. Pulled 12-04: the API stops at 2,000 lineups a season (33-70% of a team's minutes), so the dashboards are partial; `silver.stints` holds every lineup game by game |
| 11 | Data pulled, not scored (12-03) | Transactions log (trades, signings, waivers, 10-days, two-ways, G-League assignments) | X | ext | B |  | `src.bbref.fetch_bbref` (season transactions pages), `parse_bbref.transactions`; started 12-02; trades now read clause by clause (98.9% next play for the receiving team; was 33%); page names repaired (charset) |
| 12 | Data pulled, not scored (12-03) | Salaries and contract years | X | ext | C |  | `fetch_bbref` team pages (`salaries2`), `parse_bbref.salaries`; contract years are not on these pages, so 160's contract-year flag is not built |
| 13 | Data pulled, not scored (12-04) | Head coach per game, tenure, mid-season changes | X | pull | B |  | `fetch_season_detail` (`roster_<team>`): the season's last head coach only, so mid-season changes are not seen |
| 14 | Data pulled, not scored (12-03) | Draft-pick ownership and lottery odds by season (the true tanking incentive) | W | ext | B |  | `fetch_bbref` draft pages; Tankathon disallows Claude in robots.txt and RealGM refuses scripted requests, so pick ownership is a draft-outcome proxy (`bbref_features.owns_lottery_pick`); lottery odds computed exactly (`lottery_expected_picks`) |
| 15 | — | ⚠ Preseason win totals (historical) as a team prior | W | ext | B |  | Not tested |
| 16 | Built, not scored | Public rating archives (RAPTOR to 2023, DARKO) as benchmarks for our own player ratings | X | ext | B |  | `research.raptor`: RAPTOR CSVs saved (2010-11 to 2021-22), `match_nba_ids`, `rating_agreement`; DARKO not pulled; 99.5% of player-seasons matched (12-03) |
| 17 | — | Spreads and totals from the Odds API: benchmarks for a margin/total model and the game script the books give props | X | $ | A |  | Not tested |
| 18 | Source found (12-03) | Game-day projected starting lineups (stamped `fetched_at`, registered in `as_of.GAME_DAY_SOURCES`) | X | ext | A |  | Not built. NBA.com's daily lineups file (`stats.nba.com/js/data/leaders/00_daily_lineups_YYYYMMDD.json`, no key): per game and team, five starters with positions (`Expected`, then `Confirmed`), the rest of the roster and the inactive list (`rosterStatus`), NBA player ids. Saved files exist from October 2023, but only in their final, confirmed state, so they give history of starters and inactives, not of projections; projections need our own stamped fetches from now on. |
| 19 | Source found (12-03) | ESPN depth charts, fetched daily | P | ext | B |  | Not built. `sports.core.api.espn.com/v2/.../seasons/<year>/teams/<id>/depthcharts`: ranked players at PG, SG, SF, PF and C (a player can be listed at several positions), ESPN athlete ids (matched to NBA ids by name). One snapshot per season, with no history, so only daily fetches from now on count. Weaker than 18: NBA.com's starters and inactives cover most of it; depth beyond the starters helps prop minutes (135). |
| 20 | Built, not scored | Attendance per game (box-score summary), lagged, with arena capacity | W | heavy (same call as 4) | C |  | Function `game_detail_features.attendance_share`; needs the game-detail pull loaded (`bronze.nba_game_summary`, `bronze.nba_officials`); not scored |
| 21 | Built, not scored | National-TV flag and broadcaster from the schedule | X | have/pull | C |  | Function `game_detail_features.national_tv`; needs the game-detail pull loaded (`bronze.nba_game_summary`, `bronze.nba_officials`); not scored |
| 22 | Data pulled, not scored (12-04) | G-League game logs: priors for call-ups | P | pull | C |  | `fetch_season_detail` (`gleague_players`); `season_detail_features.per36` / `translation_factor` |
| 23 | Data pulled, not scored (12-03) | College/international stats and draft slot: priors for rookies | X | ext | C |  | `src.bbref.fetch_college` (player page → linked college page), `college_seasons`; runs after `fetch_bbref`; pulled 12-03: 763 of 766 drafted college players (3 have no college link), all parse |
| 24 | Data pulled, not scored (12-04) | Combine measurements (wingspan, standing reach) for role and position | P | pull | C |  | `fetch_season_detail` (`combine`); `season_detail_features.combine_profile` |
| 25 | Data pulled, not scored (12-04) | Play-type dashboards (2015 on): pick-and-roll, isolation, spot-up, post-up frequency and points per possession, offence and defence | X | pull | B |  | `fetch_season_detail` (`playtype_*`, 2015-16 on) |

## B. Player ratings behind availability (26-45)

| # | Updated | Idea | Model | Cost | Pri | Effect | Status |
|---|---|---|---|---|---|---|---|
| 26 | **Scored**, meets the family rule (12-04) | RAPM (ridge adjusted plus-minus) from stints, refit as of each date with a prior-season prior | W | 1 | A | −0.00198 / −0.00129 (7/7, 7/7) | `gold.team_rapm`, family `rapm` on `availability C=0.1` (§M12); a three-season window and ridge toward 0 stand in for the prior-season prior. Added to the adopted model: −0.00086 / −0.00036 (6/7, 4/7), not confirmed |
| 27 | Tested, no (12-04) | Luck-adjusted RAPM (opponent 3P% and both teams' FT% set to expected) | W | 1 | B | −0.00185 / −0.00135 (6/7, 7/7) | `gold.team_rapm_variants`, family `rapm_luck` (§M13, rebuilt to the idea's spec in §M17): meets the rule against the family baseline but adds nothing to plain RAPM (+0.00013 / −0.00006); on the adopted model −0.00071 (6/7) / −0.00036 (4/7), not adopted (§M18) |
| 28 | **Scored**, meets the family rule (12-04) | Box-prior RAPM: ridge toward a box-score composite, the EPM/RPM recipe | W | 1 | A | −0.00214 / −0.00125 (7/7, 7/7) | `gold.team_rapm_variants`, family `rapm_box` (§M13, rebuilt in §M17): against plain RAPM −0.00015 (6/7) / +0.00004 (4/7), not confirmed; on the adopted model −0.00099 (7/7) / −0.00042 (3/7), not adopted (§M18) |
| 29 | **Scored**, meets the family rule (12-04) | Offensive and defensive RAPM entered separately in available/missing strength | W | 1 | B | −0.00203 / −0.00124 (7/7, 7/7) | Family `rapm_split` (§M12); no better than the totals (−0.00005 / +0.00005) |
| 30 | Built, not scored | Our own BPM: regress RAPM on box rates (solves the unpublished BPM 2.0 baseline) | X | 1 | B |  | Function `stint_ratings.fit_box_prior` / `box_prior`; needs the game-detail pull loaded (`silver.stints`); not scored |
| 31 | Built, not scored | DARKO-style ratings: per-stat exponential decay + Kalman per player, updated daily | X | have | A |  | Function `research.ratings.kalman_rates`; not scored |
| 32 | Built, not scored | Aging curve applied to each player's cross-season prior | X | have | B |  | Function `research.ratings.aging_curve`; not scored |
| 33 | Built, not scored | Count players out since opening night: carry last season's rotation into the pool when the injury report lists them (README §9.1) | W | have | A |  | Function `research.availability.carried_absences`; not scored |
| 34 | Tested, no (12-04) | Replacement-aware missing strength: the absent player's rating minus that of whoever takes his minutes | W | have | A | −0.00001 / −0.00020 (vs `availability C=0.1`); +0.00000 / −0.00004 (vs the same C) (§M17: bench appearance removed) | `gold.team_availability_variants`, family `replacement_missing` (§M15); correlation 0.94 with `missing_strength_diff` |
| 35 | Tested, no (12-04) | Minutes-redistribution model: predict each available player's minutes tonight, then team rating = Σ rating × minutes | X | have | A | +0.00006 / −0.00026 (vs `availability C=0.1`); +0.00007 / −0.00011 (6/7, vs the same C) (§M17: bench appearance removed) | `gold.team_availability_variants`, family `projected_minutes` (§M15, §M17): the 2019-2025 gain halved once the bench's appearance was removed, no longer significant; correlation 0.98 with `available_strength_diff` |
| 36 | Built, not scored | Missing strength by position bucket (guards, wings, bigs) | W | have | B |  | Function `research.availability.missing_by_bucket`; not scored |
| 37 | Built, not scored | Lineup-fit flags for the projected top five: shooters on the floor, a rim protector, a primary ball-handler | W | have | B |  | Function `research.availability.lineup_fit`; not scored |
| 38 | Built, not scored | Star nonlinearity: Σ rating^p with p tuned on 2011-2018 | W | have | B |  | Function `research.ratings.star_power_strength`; not scored |
| 39 | Built, not scored | With/without splits: team net rating with each player on and off the floor, shrunk | W | 1 | B |  | Function `stint_ratings.on_off`; needs the game-detail pull loaded (`silver.stints`); not scored |
| 40 | Built, not scored | Two-man pair net ratings among projected starters | W | 1/10 | C |  | Function `stint_ratings.pair_ratings`; needs the game-detail pull loaded (`silver.stints`); not scored |
| 41 | Built, not scored | Projected starting five's earlier possessions together and their net rating | W | 1/10 | B |  | Function `stint_ratings.lineup_history`; needs the game-detail pull loaded (`silver.stints`); not scored |
| 42 | Built, not scored | Playoff rotation weights (minutes concentrate in the top 7-8) | W | have | B |  | Function `research.availability.playoff_rotation_strength`; not scored |
| 43 | Built, not scored | Rating uncertainty: summed posterior variance of the available players (new rosters → shrink toward 0.5) | W | have | B |  | Function `research.ratings.team_rating_uncertainty`; not scored |
| 44 | Built, not scored | Rookie and new-player priors from draft slot and college numbers, not zero | X | 23 | C |  | `bbref_features.college_rates`, `RookiePrior` (ridge on log draft slot and final-season college rates) |
| 45 | RAPM part scored (12-04) | Swap Game Score for PIE, WS/48, on-court net rating or RAPM in the 82-game availability rating, one registered candidate each | W | have | A | RAPM: −0.00198 / −0.00129 | RAPM entered beside Game Score, not in place of it (§M12); PIE, WS/48 and net rating (`research.ratings.rolling_rating`) not scored |

## C. Injury and availability information (46-60)

| # | Updated | Idea | Model | Cost | Pri | Effect | Status |
|---|---|---|---|---|---|---|---|
| 46 | Diagnostic done (12-04) | Calibrated P(plays) by designation (Probable/Questionable/Doubtful/GTD) → expected availability instead of in/out | X | 3 | A | 2021-2025, vs the live rule: −0.00042 (availability), −0.00027 (+RAPM); intervals cross 0 | `injury_features.latest_before`, `designation_rates` (§M14): Out 0.005%, Doubtful 1.6%, Questionable 59%, Probable 96%, not listed 94% appeared; not clearly better than the in/out rule (3/5 seasons) |
| 47 | **Adopted** 11-17 | Minutes limits after an absence: expected-minutes haircut for the first games back, learned by absence length | X | have | A | with 128 | Tested with 128 (§M9): adopted with it (2026-11-17) |
| 48 | Built, not scored | Performance after return by injury type (text classes: ankle, knee, hamstring, illness) | X | 3 | C |  | `injury_features.injury_class`, `absence_spells`, `return_effects` |
| 49 | Built, not scored | Rest predictor: P(star sits a back-to-back) from age, minutes load, record and TV, for predictions made before the report | X | have | B |  | Function `research.availability.fit_rest_model`; not scored |
| 50 | Diagnostic done (12-04), backtest version | Prediction ladder at 24 h, 6 h, 1 h and 30 min before tip: Brier by lead time on 2026-27 | X | have | A | adopted model, 2021-2025: 24 h +0.0040, 6 h +0.0022, 3 h +0.0015, 1 h +0.0008, 30 min +0.0003; no report +0.0060 | `injury_rescoring --ladder` (§M14), with the NBA report on 2021-2025, the live rule on every input that reads who plays. The 2026-27 version (`research.protocol.brier_by_lead`, the logged ESPN-based predictions) is not scored yet |
| 51 | Built, loaded, not scored (12-04) | Late-scratch news feed (stamped) between the report and tip-off | X | ext | B |  | `fetch_injury_reports` now saves every quarter-hour report (10 AM-11:45 PM) on days in the new name form; backfilled 12-04 (9,277 PDFs, 0 failed; 8,843 off-the-hour reports, 22 Dec 2025 to 2 Dec 2026), parsed with 0 failures, each header equal to its file's quarter-hour (one 5 minutes late), and loaded into `bronze.nba_injury_reports`. Daily fetching of these for upcoming games is not scheduled (launchd change, your call). The official injury report every 15 minutes, until 11:45 PM ET, since 22 December 2025 (`Injury-Report_<date>_07_15PM.pdf`); before that hourly, 10 AM-9 PM, which is what the archive holds. It reuses the verified parser; a backfill is about 11,000 PDFs (game days, 10 AM-11:45 PM). Gives designations 15 minutes before every tip, and so time-safe tests of ideas 50 and 60 at short lead times. ESPN's news feed was checked and rejected: general stories, not injury updates. |
| 52 | Built, not scored | Team games-missed-to-date this season (disruption) | W | have | C |  | Function `research.availability.games_missed_to_date`; not scored |
| 53 | Built, not scored | Games the current top five have played together; days since the star returned | W | have | B |  | Function `research.availability.top_five_continuity`; not scored |
| 54 | Built, not scored | League suspensions | X | ext | C |  | Suspensions are in the Basketball-Reference transactions log (no ProSportsTransactions pull needed): `bbref_features.suspended_games`; Basketball-Reference lists suspensions for 2013-14 and 2018-19 on only; 3 of 395 covered player-games played (a retroactive suspension) |
| 55 | Built, not scored | Illness clusters: two or more "illness" listings on a team | X | 3 | C |  | `injury_features.illness_clusters` |
| 56 | Built, not scored | Trade limbo: traded players not yet reported, thin rosters around the deadline | X | 11 | B |  | `bbref_features.trade_limbo`; rests on the corrected trade directions (12-03) |
| 57 | Built, not scored | Share of projected minutes going to two-way and 10-day players | W | 11 | C |  | `bbref_features.contract_types`, `short_contract_share` |
| 58 | Built, not scored | Shutdown detection: veterans' minutes trend on eliminated teams | X | have | B |  | Function `research.availability.shutdown_signal`; not scored |
| 59 | Built, not scored | Seed-locked rest: a team's seed cannot change in its last games → P(rest) | W | have | B |  | Function `research.availability.seed_locked`; not scored |
| 60 | Diagnostic done (12-04) | Measure how much "who appeared" flatters the backtest: rescore 2021-2025 with the archived report as of 1 h before tip | X | 3 | A | 2021-2025, live rule: +0.00084 (adopted model, all 39 inputs; +0.00003 to +0.00162, 4/5), +0.00068 (availability), +0.00050 (+RAPM; both intervals cross 0) | `analysis.injury_rescoring` (§M14): the adopted model's backtest is flattered by about 0.0008, a sixth of the gap to the close |

## D. Moneyline features (61-85)

| # | Updated | Idea | Cost | Pri | Effect | Status |
|---|---|---|---|---|---|---|
| 61 | Tested, no (12-04) | Garbage-time-filtered net rating | 1 | A | +0.00000 / −0.00001 (vs `availability C=0.01`) | `gold.team_pbp_strength`, family `garbage_net` (§M13); correlation 0.99 with `net_rating_shrunk` |
| 62 | Built, not scored | Luck-adjusted net rating (opponent 3P%, FT% at expected values) | have | B |  | Function `research.team_ratings.luck_adjusted_points`; not scored |
| 63 | Tested, no (12-04) | Expected eFG% from shot locations, offence and defence | 6 | A | −0.00021 / +0.00005 (vs `availability C=0.01`; no zone for a shot without a location, §M17) | `gold.team_pbp_strength`, family `xefg` (§M13) |
| 64 | Built, not scored | Shot-zone frequencies taken and allowed (rim, short mid, long mid, corner three, above the break) | 6 | B |  | Function `game_detail_features.shot_zone` / `zone_profile`; needs the game-detail pull loaded (`bronze.nba_pbp`); not scored |
| 65 | Tested, no (12-04) | Lineup-adjusted team rating: net rating recomputed from stints that used only tonight's available players | 1 | A | −0.00051 / +0.00011 (6/7, 2/7; vs `availability C=0.01`) | `gold.team_pbp_strength`, family `lineup_avail` (§M13): helps on 2012-2018 only |
| 66 | Built, not scored | Win-probability-based strength: mean in-game win probability rather than final margin (discounts coasting) | 1 | B |  | Function `stint_ratings.win_probability` / `mean_win_probability`; needs the game-detail pull loaded (`silver.stints`); not scored; margin SD now 17, fitted to in-game results (13 was overconfident) |
| 67 | Built, not scored | First-half vs second-half net rating (line scores) | pull | C |  | Function `game_detail_features.half_margins` (`bronze.nba_period_scores`); not scored |
| 68 | Built, not scored | Starters-on vs bench-on net rating from stints | 1 | B |  | Function `stint_ratings.unit_net_ratings`; needs the game-detail pull loaded (`silver.stints`); not scored |
| 69 | Tested, no (12-04) | Referee crew: home-win rate above expectation, fouls per game, pace; × team free-throw dependence | 4 | A | +0.00007 / −0.00017 (vs `availability C=0.01`) | `gold.game_officials`, family `officials` (§M13); backtest only (no live crews) |
| 70 | Built, not scored | Arena-specific home advantage over time, with attendance share | 20 | C |  | Function `game_detail_features.arena_home_edge`; needs the game-detail pull loaded (`bronze.nba_game_summary`, `bronze.nba_officials`); not scored |
| 71 | Built, not scored | Coach: tenure, wins above Elo expectation, new-coach and interim flags | 13 | B |  | Function `season_detail_features.coach_tenure` / `coach_edge`; needs the season-dashboard pull (`fetch_season_detail`); not scored |
| 72 | Built, not scored | Coach-specific back-to-back and rest results | 13 | C |  | Function `season_detail_features.coach_edge` on back-to-backs; needs the season-dashboard pull (`fetch_season_detail`); not scored |
| 73 | Built, not scored | One pre-registered "schedule spot" index (rest difference × travel × road), not ten columns | have | B |  | Function `research.team_ratings.schedule_spot_index`; not scored |
| 74 | Built, not scored | One circadian index (direction × tip hour) replacing the travel family that hurt | have | C |  | Function `research.team_ratings.circadian_index`; not scored |
| 75 | Tested, no (12-04) | One PLS/PCA component per family, fitted inside each training fold, in place of 135 raw columns | have | A | −0.00250 / +0.00002 (vs the adopted model) | `analysis.structure_batch` (§M16): PCA (no PLS), C=0.01; helps on 2012-2018 only |
| 76 | Already in | Elo with a margin-of-victory multiplier and autocorrelation correction, if not already in | have | A | already in | Already in: Elo uses 538's margin multiplier with the autocorrelation term |
| 77 | Built, not scored | Elo season carry-over adjusted for roster change (minutes-weighted rating in and out) | have | A |  | Function `research.team_ratings.elo_variant (roster_weight)`; not scored |
| 78 | Built, not scored | Offensive and defensive Elo (points-based) | have | B |  | Function `research.team_ratings.offense_defense_ratings`; not scored |
| 79 | Built, not scored | Glicko-2/TrueSkill: rating deviation as an early-season uncertainty input | have | B |  | Function `research.team_ratings.glicko2_ratings`; not scored |
| 80 | **Scored** with RAPM (12-04) | Player-based team rating (Σ player rating × projected minutes) blended with team Elo | 31/26 | A | −0.00198 / −0.00129 | The logistic on Elo + RAPM rotation sums is the blend, weights fitted per fold (§M12); with idea 31's ratings not scored |
| 81 | Built, not scored | Real tanking incentive: owns its pick, lottery-odds slope at current rank, seller at the deadline | 14, 11 | B |  | `bbref_features.tank_incentive`, `owns_lottery_pick` (proxy), `trade_limbo` for deadline sellers |
| 82 | Built, not scored | Leverage index: change in playoff/seed probability from a win vs a loss (season simulation from Elo) | have | B |  | Function `research.team_ratings.playoff_leverage`; not scored |
| 83 | Built, not scored | Playoff series state beyond game number: margin of earlier games in the series, home team after a loss | have | C |  | Function `research.team_ratings.series_state`; not scored |
| 84 | Built, not scored | Learned team × team style clash (low-rank factorisation of residuals), instead of hand interactions | have | C |  | Function `research.team_ratings.StyleClash`; not scored |
| 85 | Built, not scored | Preseason team prior from current-roster player ratings × projected minutes (sees offseason moves) | 31 | A |  | Function `stint_ratings.preseason_prior` (ratings from idea 26 or 31); not scored |

## E. Moneyline model structure and targets (86-105)

| # | Updated | Idea | Pri | Effect | Status |
|---|---|---|---|---|---|
| 86 | **Adoptable**, your call | Predict the point margin (ridge), convert with a fitted normal/t CDF; margin carries more than win/loss | A | −0.00234 / −0.00087 | **Adoptable (§M6)**, owner's decision |
| 87 | Built, not scored | Joint margin and total model; variance depends on pace and three-point rate | B |  | Function `research.model_structure.HeteroscedasticMargin`; not scored |
| 88 | Built, not scored | Heteroscedastic logit: variance inputs (3PA rate, pace, margin SD) scale the slope, not the mean | B |  | Function `research.model_structure.HeteroscedasticLogit`; not scored |
| 89 | Built, not scored | Ordinal margin bins or quantile regression, stacked | C |  | Function `research.model_structure.OrdinalMargin`; not scored |
| 90 | Tested, no | Time-decayed sample weights, half-life tuned on 2011-2018 (the era effect) | A | +0.00012 / +0.00026 | Tested 2026-11-16, not adopted (§M6) |
| 91 | Tested, no | Rolling training window (last N seasons) vs expanding | A | +0.00019 / +0.00166 | Tested 2026-11-16, not adopted (§M6) |
| 92 | Built, not scored | Dynamic logistic regression: coefficients drift as a random walk | B |  | Function `research.model_structure.DynamicLogistic`; not scored |
| 93 | Tested, no (12-04) | Elastic net with C and L1 ratio chosen by an inner walk-forward in each fold | A | −0.00181 / −0.00042 (adopted model's inputs); +0.00014 / −0.00004 (family baseline's) | `analysis.structure_batch` (§M16): confirmation interval crosses 0 |
| 94 | Built, not scored | Group lasso by family with nested selection: register the procedure, not the columns | B |  | Function `research.model_structure.GroupLassoLogistic`; not scored |
| 95 | Built, not scored | Shallow monotone GBM boosted from the Elo logit (`init_score`) | B |  | Function `research.model_structure.EloBoostedGBM`; not scored |
| 96 | Built, not scored | GAM: splines on rest days, Elo difference and missing strength | B |  | Function `research.model_structure.spline_logistic_builder`; not scored |
| 97 | Built, not scored | Non-negative stack of logistic, Kalman, margin ridge and GBM, weights from inner folds | B |  | Function `research.model_structure.NonNegativeStack`; not scored |
| 98 | Built, not scored | Bayesian model averaging over registered candidates, weights from earlier seasons' log loss | C |  | Function `research.model_structure.bma_weights`; not scored |
| 99 | Built, not scored | Walk-forward recalibration (beta or temperature), by season phase | B |  | Function `research.model_structure.PhaseCalibrator`; not scored |
| 100 | Tested, no | Online home-advantage intercept from the trailing N league games (the drift diagnostic made legal) | A | +0.00115 / +0.00011 | Tested 2026-11-16, not adopted (§M6) |
| 101 | Built, not scored | Refit monthly within the season | B |  | Function `research.model_structure.monthly_refit_predictions`; not scored |
| 102 | Built, not scored | Playoff interactions (home advantage, rotation tightening) or a playoff model | B |  | Function `research.model_structure.with_playoff_interactions`; not scored |
| 103 | Built, not scored | Symmetrised training (each game from both sides) so the intercept is home advantage alone | C |  | Function `research.model_structure.symmetrise`; not scored |
| 104 | Built, not scored | Team-specific home-advantage random effect | C |  | Function `research.model_structure.team_home_effects`; not scored |
| 105 | — | Sequence model (GRU/Transformer over each team's last 20 box scores) or TabPFN | C |  | Not tested |

## F. Protocol, validation and diagnostics (106-120)

| # | Updated | Idea | Pri | Effect | Status |
|---|---|---|---|---|---|
| 106 | Tested, no | Registered candidate that drops 2019-20 and 2020-21 from training (README §9.3) | A | 0 / +0.00058 | Tested 2026-11-16, not adopted (§M6) |
| 107 | Already in | Bubble games as neutral; an attendance-limited flag for 2020-21 | A | already in | Already in: all 172 bubble games are neutral; 2020-21 folded into 106 |
| 108 | — | The pre-registered roster re-test the report asks for | A |  | Not tested |
| 109 | Diagnostic done | Power analysis: the smallest Brier change seven seasons can detect | A | see §M1 | Done 2026-11-16 (§M1) |
| 110 | Built, not scored | False-discovery accounting across all candidates tried | B |  | Function `research.protocol.benjamini_hochberg`; not scored |
| 111 | — | Shadow mode: every registered challenger logs daily to `meta.game_predictions`; 2026-27 becomes an untouched third set | A |  | Not tested |
| 112 | Built, not scored | Log loss beside Brier; reliability by decile and by favourite size | B |  | Function `research.protocol.reliability_by_favourite (deciles: calibration_metrics.calibration_table)`; not scored |
| 113 | Diagnostic done | Where the model loses to the close, by segment (back-to-backs, injuries, early season, playoffs) | A | gap +0.0033 | Done 2026-11-16 (§M2) |
| 114 | Diagnostic done | Diagnostic regression of (close logit − model logit) on candidate features, to rank research, never as an input | A | R² 0.34, no signal | Done 2026-11-16 (§M2) |
| 115 | Built, not scored | Sensitivity to the split: choose on odd seasons, confirm on even (every family helps only post-2019) | B |  | Function `research.protocol.odd_even_choice`; not scored |
| 116 | Built, not scored | Placebo families of random columns to measure the adoption rule's false-positive rate | B |  | Function `research.protocol.placebo_columns`; not scored |
| 117 | Built, not scored | Adversarial validation (2012-18 vs 2019-25) to find drifted inputs | B |  | Function `research.protocol.adversarial_validation`; not scored |
| 118 | Tested, no | Within-season z-scores or ranks for era-inflated inputs (pace, 3PA rate, offensive rating) | A | −0.00014 / −0.00001 | Tested 2026-11-16, not adopted (§M6) |
| 119 | Built, not scored | Early-season indicators × shrunk priors instead of imputation | B |  | Function `research.model_structure.shrink_early_season`; not scored |
| 120 | Built, not scored | Elo K that decays with games played in the season | B |  | Function `research.team_ratings.elo_variant (k_early)`; not scored |

## G. Props: minutes (121-135)

| # | Updated | Idea | Cost | Pri | Effect | Status |
|---|---|---|---|---|---|---|
| 121 | **Adopted** 11-17 | A dedicated minutes model with a distribution output (quantile LightGBM or beta regression) | have | A | PRA −0.0039, points −0.0011 (2012-18) | Tested (§M9) as the minutes spread with 129: **adopted for points, rebounds, PRA** (2026-11-17) |
| 122 | Built, not scored | Starter flag: historical from 2, projected from 18 | 2, 18 | A |  | Function `game_detail_features.start_share` (historical starters, `features.stints.starters`; the projected half needs idea 18); not scored |
| 123 | **Adopted** 11-17 | Minutes vacated tonight at the player's position bucket | have | A | PRA −0.0019 alone (2012-18) | Tested (§M8): in the four-group set adopted for points and PRA (2026-11-17) |
| 124 | **Adopted** 11-17 | His earlier minutes when the same teammates were out | have | A | points −0.0012 alone (2012-18) | Tested (§M8): in the four-group set adopted for points and PRA (2026-11-17) |
| 125 | Tested, no | Blowout mixture: P(margin > 20) from the Kalman margin × role | have | B | PRA −0.00083 (3/7) / −0.00026 (3/7), with 133 | Tested (§M10, group `game_script`): not adopted |
| 126 | Built, not scored | Foul-trouble risk: his fouls per minute × the opponent's free-throw drawing × the crew's foul rate | 4 | B |  | Function `game_detail_features.foul_trouble_risk`; needs the game-detail pull loaded (`bronze.nba_game_summary`, `bronze.nba_officials`); not scored |
| 127 | Built, not scored | Coach rotation habits: depth, starters' share, back-to-back policy | 13 | B |  | Function `season_detail_features.rotation_habits`; not scored |
| 128 | **Adopted** 11-17 | Games since return from an absence (ramp) | have | A | points −0.0008 alone (2012-18); ~0 elsewhere | Tested (§M9): **adopted** in the points and PRA models (2026-11-17); no help alone elsewhere |
| 129 | **Adopted** 11-17 | Integrate the count distribution over the minutes distribution of 121 | have | A | with 121 | Tested with 121 (§M9), moment-matched in the dispersion: adopted with it (2026-11-17) |
| 130 | Built, not scored | P(plays) model for upcoming games: void-aware projections | 3 | B |  | `injury_features.expected_availability` on upcoming games |
| 131 | Built, not scored | Overtime probability from the projected margin | have | C |  | Function `props.overtime_probability` / `overtime_minutes`; not scored |
| 132 | **Adopted** 11-17 | Role changepoint detection so expected minutes adapt faster than a 10-game mean | have | A | PRA −0.0014 alone (2012-18) | Tested (§M8): in the four-group set adopted for points and PRA (2026-11-17) |
| 133 | Tested, no | Minutes by game script: his share in close games vs blowouts, wins vs losses | have | B | with 125 | Tested with 125 (§M10): not adopted |
| 134 | Already in | Fractional minutes from the advanced log (README §9.7) | have | B | already in | Already in for props: `player_game_features.appearances_sql` reads `player_sources.played_minutes_sql` (the advanced log's fractional minutes), so `exp_min` and the minutes means use them; the moneyline availability rating still reads the base log's whole minutes |
| 135 | — | Depth-chart rank from 19 | 19 | C |  | Not tested |

## H. Props: rates and features (136-160)

| # | Updated | Idea | Cost | Pri | Effect | Status |
|---|---|---|---|---|---|---|
| 136 | Built, not scored | With/without-teammate rates from stints (usage, rebounds, assists per possession with the star off) | 1 | A |  | Function `stint_ratings.player_events` / `with_without`; needs the game-detail pull loaded (`silver.stints`); not scored |
| 137 | Already in | Vacated production tonight: absent teammates' FGA, assists, rebounds per game | have | A | already in | Already in: `vacated_pts`, `vacated_reb`, `vacated_ast` (teammates_out group) |
| 138 | Tested, no (12-07) | Potential assists × available teammates' shooting | 5 | A | assists CRPS −0.00021 / −0.00043 (5/7, 7/7) | Passing numbers stand in for potential assists (group `trk_playmaking`, §M19): confirmed on 2019-2025, not on 2012-2018 |
| 139 | Tested, no (12-07) | Rebound chances and contested share; expected misses in the game | 5 | A | rebounds CRPS +0.00014 / −0.00050 (4/7, 7/7) | Rebound chances, conversion and expected game rebounds; no contested share in the data (§M19): fails on 2012-2018 |
| 140 | Built, not scored | Opponent's shot profile → long rebounds for guards | 6 | C |  | Function `game_detail_features.long_miss_rate`; needs the game-detail pull loaded (`bronze.nba_pbp`); not scored |
| 141 | Tested, no | Rebounding competition: available teammates' rebound rates | have | B | rebounds +0.0001 alone (2012-18) | Tested (§M10, group `competition`, for points, rebounds and assists): not adopted |
| 142 | Built, not scored | His shot zones × the opponent's FG% allowed by zone | 6 | B |  | Function `game_detail_features.zone_matchup`; needs the game-detail pull loaded (`bronze.nba_pbp`); not scored |
| 143 | — | Likely primary defender's points allowed per matchup possession | 8 | C |  | Not tested |
| 144 | Built, not scored | His play-type mix × the opponent's defence by play type | 25 | B |  | Function `season_detail_features.playtype_matchup`; needs the season-dashboard pull (`fetch_season_detail`); not scored |
| 145 | — | Touches, time of possession and drives as role descriptors | 5 | B |  | Not tested |
| 146 | Built, not scored | Free-throw drawing × opponent foul rate × crew foul rate | 4 | B |  | Function `game_detail_features.free_throw_drawing`; needs the game-detail pull loaded (`bronze.nba_game_summary`, `bronze.nba_officials`); not scored |
| 147 | Built, not scored | Game possessions projected from both teams' pace and the crew | 4 | B |  | Function `game_detail_features.projected_possessions`; needs the game-detail pull loaded (`bronze.nba_game_summary`, `bronze.nba_officials`); not scored |
| 148 | Tested, no | Rates per possession (the advanced log's POSS) instead of per minute | have | A | worse in every market alone (2012-18) | Tested (§M10, group `per_possession`, beside the per-minute rates): not adopted |
| 149 | Built, not scored | Opponent allowed by player archetype (clustered), not three position buckets | have | B |  | Function `props.Archetypes` / `allowed_by_archetype`; not scored |
| 150 | Built, not scored | Player and opponent embeddings (factorised residuals or entity embeddings) | have | C |  | Function `props.player_opponent_embeddings` / `embedding_residual`; not scored |
| 151 | Built, not scored | Player-specific rest, back-to-back and home/road effects, shrunk | have | C |  | Function `props.situational_effect`; not scored |
| 152 | Built, not scored | Garbage-time-excluded rates | 1 | B |  | Function `stint_ratings.garbage_time` with `player_events`; needs the game-detail pull loaded (`silver.stints`); not scored |
| 153 | **Adopted** 11-17 | Stabilised shooting: shrink FG%, 3P% and FT% separately toward career | have | A | points −0.0016 alone (2012-18) | Tested (§M8): best single group for points; adopted for points and PRA in the four-group set (2026-11-17) |
| 154 | **Adopted** 11-17 | Points built from components: 2PA, 3PA, FTA volumes × stabilised percentages | have | A | with 153 | Tested with 153 (§M8): in the four-group set adopted for points and PRA (2026-11-17) |
| 155 | Built, not scored | Within-season development slope for players under 24 | have | C |  | Function `props.development_slope`; not scored |
| 156 | Built, not scored | Assist network: share of his assists that go to tonight's absent teammates | 1 | B |  | Function `stint_ratings.assist_network` / `assists_to_absent`; needs the game-detail pull loaded (`silver.stints`); not scored |
| 157 | Built, not scored | Available teammates' eFG% weighted by that network | 1 | C |  | Function `stint_ratings.network_shooting`; needs the game-detail pull loaded (`silver.stints`); not scored |
| 158 | Built, not scored | Opponent's rim protector or best perimeter defender out | have/9 | B |  | Function `season_detail_features.rim_protector_scores` / `protector_out`; needs the season-dashboard pull (`fetch_season_detail`); not scored |
| 159 | Already in | Opponent availability in general (their missing strength → pace and blowout) | have | A | already in | Already in: `opp_missing_strength`, `opp_missing_minutes`, `opp_star_missing` (opponent group) |
| 160 | Built, not scored | Narrative flags: former team, national TV, contract year | 11, 12, 21 | C |  | `bbref_features.former_team`; national TV is `game_detail_features.national_tv`; contract year not buildable from these sources |

## I. Props: the distribution (161-175)

| # | Updated | Idea | Pri | Effect | Status |
|---|---|---|---|---|---|
| 161 | **Adopted** 11-24 | Zero-inflated or hurdle negative binomial (named in the README, never registered) | A | points −0.0031 / −0.0037 (7/7, 7/7); rebounds −0.00015 / −0.00016 | Tested (§M11): **adopted for points and rebounds** (2026-11-24); not assists or PRA |
| 162 | Tested, no | Model the dispersion (a second LightGBM on squared Pearson residuals) instead of deciles | A | points +0.0064; worst or next-to-worst in all four | Tested (§M8): no |
| 163 | Built, not scored | Direct CDF: ordinal/multiclass LightGBM over counts, or boosting on CRPS (NGBoost) | B |  | Function `props.CountClassifier`; not scored |
| 164 | Built, not scored | Generalised or Conway-Maxwell Poisson for rebounds and assists | C |  | Function `props.com_poisson_pmf` / `com_poisson_cdf` / `fit_com_nu`; not scored |
| 165 | Tested, no | PRA as a joint of the three components with role-specific correlations | A | −0.00111 (6/7) / −0.00031 (5/7) | Tested (§M11) as the joint PRA dispersion: meets the rule on 2012-2018, not confirmed on 2019-2025 |
| 166 | Built, not scored | Possession-level game simulation producing every prop jointly | C |  | Function `props.simulate_possessions`; not scored |
| 167 | Deferred | Walk-forward PIT recalibration per market and mean bucket | A |  | Deferred: changes the distribution's form |
| 168 | Deferred | Fix the fair-line bias (overs hit 51.9% where 50% was predicted) | A |  | Deferred with 167 |
| 169 | Already in | Push probability on whole-number lines | B |  | Already in: `prop_distributions.p_over` / `p_under` give the push mass on a whole-number line, and `p_over_no_push` prices without it |
| 170 | Built, not scored | Three-regime mixture: limited, normal, extended minutes | B |  | Function `props.fit_minutes_regimes` / `regime_mixture_cdf`; not scored |
| 171 | **Adopted** 11-17 | Player-level dispersion by empirical Bayes | A | points −0.0027 / −0.0034 (7/7, 7/7) | Tested (§M8): **adopted for points** (with the new inputs, 2026-11-17); worse for the other three |
| 172 | Built, not scored | Threshold-weighted CRPS around where lines are set | B |  | Function `props.threshold_weighted_rps`; not scored |
| 173 | **Adoptable**, your call | Seed-bagged LightGBM, and a blend with the GLM and Bayesian rate | A | rebounds −0.00057 / −0.00033 (7/7, 7/7) | Tested (§M8, bagging only): **adoptable for rebounds**; not for assists or PRA |
| 174 | Built, not scored | Monotone constraints and a log(expected minutes) offset | B |  | Function `props.OffsetPoissonBooster`; not scored |
| 175 | Built, not scored | Per-minute-rate target with minute weights vs the raw count | B |  | Function `props.PerMinuteBooster`; not scored |

## J. New markets (176-183)

| # | Updated | Idea | Cost | Pri | Effect | Status |
|---|---|---|---|---|---|---|
| 176 | — | Threes made | $ for lines | A |  | Not tested |
| 177 | — | Steals, blocks, turnovers | $ | B |  | Not tested |
| 178 | — | Pair combos (PR, PA, RA) from 165 | $ | B |  | Not tested |
| 179 | — | Double-double and triple-double from 165 | $ | C |  | Not tested |
| 180 | Built, not scored | Alternate lines and ladders (the CRPS model prices them already; `n_lines_offered` shows where they exist) | have | B |  | Function `betting.ladder_edges` / `best_rungs`; not scored |
| 181 | — | Game spread and total from 86-87, benchmarked on 17 | $ | A |  | Not tested |
| 182 | — | First-quarter and first-half moneylines (starters matter more) | $ | C |  | Not tested |
| 183 | — | Same-game correlation pricing from 165/166 | $ | C |  | Not tested |

## K. Betting and market analysis (184-195)

| # | Updated | Idea | Cost | Pri | Effect | Status |
|---|---|---|---|---|---|---|
| 184 | Diagnostic done | Closing-line value: bet at each hour's price, score against the close (hourly snapshots since 2020) | have | A | none (clean test) | Done 2026-11-16 (§M3) |
| 185 | — | Time-safe bet-timing backtest from the 2026-27 logged predictions | have | A |  | Not tested |
| 186 | Built, not scored | What predicts the open→close move (the information the market adds) | have | A |  | Function `betting.market_move_regression`; not scored |
| 187 | Diagnostic done | Book-vs-consensus: which book's prop lines sit off the consensus and lose (a strategy that needs no model) | have | A | −2.2% ROI | Done 2026-11-16 (§M4); lead → 192 |
| 188 | Diagnostic done | De-vig comparison (multiplicative, power, Shin, additive), above all for props where overs are shaded | have | A | < 0.0001 | Done 2026-11-16 (§M4): keep multiplicative |
| 189 | Diagnostic done | Favourite-longshot bias in the moneyline close by band | have | B | within 1 SE | Done 2026-11-16 (§M4) |
| 190 | — | ⚠ A separate market-aware model: our logit + the opening line → outcome; outside the no-prices rule | have | B |  | Not tested |
| 191 | Built, not scored | Fractional Kelly and bankroll simulation; edge thresholds scaled by prediction uncertainty | have | B |  | Function `betting.kelly_fraction` / `uncertainty_threshold` / `bankroll_path` / `simulate_bankroll`; not scored |
| 192 | — | Rebound/assist unders as a registered out-of-sample test on a 2026-27 pull | $ | A |  | Not tested |
| 193 | — | Live props pull for upcoming games, stamped and logged with edges | $ | A |  | Not tested |
| 194 | — | News latency: how fast prop lines react to a teammate ruled out (30-minute offsets × 3) | have, 3 | B |  | Not tested |
| 195 | Built, not scored | Same-game exposure caps and correlation-aware staking | have | C |  | Function `betting.cap_game_exposure` / `same_game_variance` / `scale_to_variance`; not scored |

## L. Infrastructure for research (196-200)

| # | Updated | Idea | Pri | Effect | Status |
|---|---|---|---|---|---|
| 196 | Diagnostic done | Oracle experiments for the moneyline, as done for props: true starters, true minutes, the market total — upper bounds that rank what data to buy | A | ceilings in §M5 | Done 2026-11-16 (§M5) |
| 197 | Built, not scored | Decompose the Brier gap to the close by information class (timing, ratings, home advantage) | A |  | Function `research.protocol.gap_decomposition`; not scored |
| 198 | — | Extend `truncation_check` to stint-derived tables | A (with 1) |  | Not tested |
| 199 | Diagnostic done | Run `prop_input_groups` (implemented, never run) | A | see §M7 | Done 2026-11-16 (§M7); pruned sets registered |
| 200 | Built, not scored | A registry-driven experiment queue: candidate → walk-forward → `meta.model_experiments`, with placebo controls and the count of tests | B |  | Function `research.protocol.ExperimentQueue`; not scored |

---

## Recommended first batch (cheap, highest expected value)

No new data: **199, 196, 113/114, 109, 188, 184, 187** (diagnostics that rank everything else),
then **86, 90, 91, 100, 118, 76, 106/107** (moneyline) and **161, 162, 171, 173, 153/154, 123, 124,
137, 132, 167/168** (props). One data project: **1 + 2** (play-by-play and starters), which unlocks
about 25 ideas; then **3** (injury archive) and **4** (referees).

## M. Results: the diagnostics batch (2026-11-16)

Read-only analyses of the saved walk-forward runs (2012-2025, the cached `predictions_for` runs
of `availability C=0.1`, `all columns C=0.01`, `compact C=0.1` and two family candidates) and the
odds tables. No candidate was registered or adopted, nothing was written to the warehouse, and
no price became an input. Every benchmark price stays a benchmark.

Code (recovered 2026-12-02 from the session's scratch scripts): `src.analysis.adoption_power`
(M1), `model_vs_close` (M2), `odds_diagnostics` (M3, M4) and `oracles` (M5), all reading
`diagnostic_predictions`; rerun on 2026-12-02, they reproduce M1-M5 exactly. M7 runs as
`python -m src.modeling.prop_input_groups` (an entry point added then, not rerun).

### M1. Power of the adoption rule (idea 109)

Real per-game loss differences of three model pairs, centred to a true effect of 0, shifted by
a known gain and resampled by calendar day within season (2,000 replicates); each replicate
applies the rule (interval below 0, or 6 of 7 seasons better with a mean gain of 0.0003 or more).
The day-bootstrap standard error of the paired mean depends on how different the two models are:
0.00019-0.00029 for a small change (+schedule), 0.00039-0.00040 for a medium one (+roster),
0.00068-0.00074 for a large one (every column).

| True gain | Small change: both sets | Medium (roster-sized): 2012-2018 / 2019-2025 / both | Large (every column): both |
|---|---|---|---|
| 0 (false positive) | 0.1% | 4.3% / 4.4% / 0.2% | 0.1% |
| −0.0003 | 11% | 16% / 16% / 2% | 0.6% |
| −0.0005 | 41% | 29% / 31% / 9% | 1.5% |
| −0.00075 | 79% | 51% / 54% / 28% | 4% |
| −0.0010 | 95% | 74% / 77% / 57% | 10% |
| −0.0015 | 100% | 97% / 98% / 95% | 34% |

**Reading.** The rule is very conservative (about 0.2% false adoptions on both sets) and almost
blind to the effects this project has been finding. The roster family's observed 2012-2018 gain
(−0.00053) would pass on both sets about 9% of the time even if it were real; a 135-column change
needs a true gain near −0.002 to be adopted reliably. So "not adopted" for the 12 families mostly
means "too small to see", not "no effect". Consequences for the list: prefer **few-input
candidates** (one index per idea, 73-75), which have smaller standard errors; treat the 2026-27
shadow log (111) as a third season set; and pre-register the roster re-test (108) with the power
it has (about 30% per set) stated up front.

### M2. Where the model loses to the close (ideas 113, 114)

7,944 games with a close (the 2020 bubble to 2025-26): the adopted model's Brier 0.21044, the
close 0.20713, gap **+0.00330**. By segment (model minus close):

| Segment | Games | Gap | Share of the gap |
|---|---|---|---|
| Close favourite under 60% (toss-ups) | 2,406 | +0.0055 | 51% |
| Favourite 60-70% | 2,313 | +0.0048 | 42% |
| Favourite 70-80% | 1,870 | −0.0002 | −1% |
| Home team's games 1-20 of the season | 1,803 | +0.0056 | 39% |
| Games 73-82 (rest, tanking) | 881 | +0.0060 | 20% |
| Games 21-72 | 4,757 | +0.0022 | 40% |
| Lowest quarter of missing strength (both teams healthy) | 1,986 | +0.0051 | 39% |
| Back-to-back games | 2,249 | +0.0019 | 16% |
| Playoffs | 590 | +0.0025 | 6% |
| By season: bubble 2019 / 2020 / 2021 / 2022 / 2023 / 2024 / 2025 | | +0.0153 / +0.0039 / +0.0044 / +0.0025 / +0.0043 / +0.0031 / **+0.0002** | |

**The market's disagreement** (close logit − model logit, sd 0.33 logits) against the 135 inputs:
it is most correlated with the roster and star columns (`rookie_minutes_diff` +0.19,
`lineup14_pie_diff` −0.19, `star_rating_diff` −0.18, `top3_available_strength_diff` −0.18): the
market rates star-led, experienced rosters a little lower than the model does. Those same columns
do not predict the model's residual (|r| ≤ 0.03), and a ridge on all 135 inputs explains 34% of
the disagreement out of season, but correcting the model by that predicted part makes it **worse**
(Brier 0.21181 against 0.21044). The part of the disagreement that carries information is the
part our inputs cannot see: in a logistic of the outcome on the model logit and the disagreement,
the disagreement's coefficient is 0.84 (1 would mean the market is fully right where they differ).

**Reading.** The market's edge is information outside the warehouse, concentrated in close games,
early-season games and end-of-season games (rest and tanking decisions known on game day), not
in the injury-heavy games the availability inputs already handle. Note 2025-26: the gap nearly
closed (+0.00015). That points to new data (sections A and C: 1-4, 18, 46, 59, 60) and early-
season priors (32, 77, 85, 119), not more box-score columns.

### M3. Line value by hour (idea 184)

Hourly median no-vig price from the snapshots (multiplicative, primary event match), 7,910 games.
The market's own Brier falls from 0.2094 at 24 hours to 0.2073 at one hour (close 0.2070): about
0.002 of information arrives on game day. Does the line move toward a model's view? (Slope of
close-minus-market on model-minus-market; share of edges above 3 points where the close moved
the model's way.)

| Hours before tip | Elo slope, toward | `compact` (no availability) slope, toward | Adopted slope, toward |
|---|---|---|---|
| 24 | 0.052, 49% | 0.080, 51% | 0.345, 70% |
| 12 | 0.041, 50% | 0.058, 51% | 0.317, 70% |
| 6 | 0.019, 47% | 0.019, 47% | 0.211, 64% |
| 1 | 0.014, 32% | 0.013, 31% | 0.074, 38% |

**Reading.** Models without availability inputs have no line value: the line moves their way no
more often than chance. The adopted model's apparent line value (70% at 24 hours) is the known
backtest bias (README §9.1): its availability inputs know who appeared, which the market learns
on game day. It cannot be measured honestly before the 2026-27 logged predictions (185) or the
injury-report archive (3, 60).

### M4. Prices: de-vig, favourite-longshot, book against consensus (ideas 187, 188, 189)

* **De-vig (188).** On 46,015 moneyline book closes the four methods differ by under 0.0001 Brier
  (multiplicative best, 0.20551; power worst, 0.20564). On 150,000 prop book lines (pushes and voids
  dropped) they differ by under 0.00002; every method gives P(over) about 0.497 against an
  over rate of 0.484. Keep multiplicative; the method is not where the prop edge is.
* **Favourite-longshot (189).** The consensus is calibrated within one standard error in every
  band from 50% to 90% (actual minus implied −0.007 to +0.010). Favourites above 90% won 95.7%
  against 91.5% implied (140 games, +2.4 standard errors): too few games to act on.
* **Book against consensus (187).** Betting the book whose line is off the consensus (a higher line
  → the under) at that book's price lost in every season (131,143 bets: −2.2% to −4.0% in the full seasons,
  −6.1% on 831 bets in 2022-23). That is
  better than the vig, but no strategy. At the consensus line, with a price more than 5 points off
  the consensus no-vig P(over): +3.9% on 6,340 bets (SE 1.3), positive in all three full
  seasons. But stale fallback snapshots (604 bets, +14.8%) inflate it, and without them it is
  +2.8% (SE 1.4). It sits in the **unders** (+6.6%) and in rebounds (+3.9%) and assists (+7.0%),
  the same lead as the prop backtest's unders (README §7). One lead, not two; the threshold was
  chosen after the fact (two tried). It goes into 192 as a pre-registered 2026-27 test: "the under
  at the consensus line when a book's price is more than 5 points off the consensus, no fallback
  snapshots".

### M5. Oracle upper bounds (idea 196)

Each oracle is a deliberately leaky input added to a model's logit (a two-input logistic fit
leave-one-season-out, so the base is recalibrated the same way). The Brier change is the most that
information class could add:

| Base | Games | Base Brier | + perfect season strength¹ | + perfect local strength² | + the close |
|---|---|---|---|---|---|
| Adopted | 2012-2025 (18,112) | 0.20886 | −0.00267 | −0.00142 | |
| `compact` | 2012-2025 | 0.21273 | −0.00288 | −0.00126 | |
| Adopted | odds games (7,944) | 0.21039 | −0.00206 | −0.00077 | −0.00320 (close alone −0.00325) |
| `compact` | odds games | 0.21712 | −0.00296 | −0.00113 | −0.00989 |

¹ The team's average margin over the whole season, tonight's game left out. ² Over the 10 games
either side of tonight, tonight left out.

**Reading.**
* Knowing each team's true season strength would gain at most 0.0027, and on the odds games 0.0021,
  less than the gap to the close (0.0032). Any realistic rating improvement (26-31, 76-80) gets a
  fraction of that ceiling, around 0.0003-0.0008, which the adoption rule detects 10-50% of the
  time (M1).
* The model adds nothing to the close: model + close scores the same as the close alone (−0.00320
  against −0.00325), even with its knowledge of who appeared.
* So the market's lead over the model is game-specific information (lineups, minutes limits, rest
  decisions) more than better team ratings. This ranks the data projects: **3** (the injury-report
  archive), **18** (projected lineups) and **2** (starters) ahead of new rating systems. Play-by-play
  (**1**) matters mostly for the props (136, 152, 156) and for player ratings that drive
  availability (34, 35), not for team strength.

### M6. The first moneyline batch (ideas 86, 90, 91, 100, 106, 118; 2026-11-16)

21 candidates registered in `win_model.FIRST_BATCH_CANDIDATES` before any was scored, each idea on
the adopted model (`all columns C=0.01`) and the family baseline (`availability C=0.1`); each
idea's best on 2012-2018 is judged against its own base on both season sets
(`model_experiments --first-batch --record`; README §7 has the full table).

* **86, the margin model, meets the adoption rule** on the adopted model's inputs: a ridge on the
  home margin (alpha 1000) read as `Φ(μ/σ)`, −0.00234 on 2012-2018 (7/7 seasons) and −0.00087 on
  2019-2025 (7/7). It ties the family baseline on 2012-2018 and beats it by 0.0024 on 2019-2025,
  and narrows the gap to the close by a quarter (+0.00330 → +0.00247). The margin carries more
  information per game than the win, which is what a 135-input model needed: the logistic
  version over-fit those inputs (it lost to the 12-input baseline on 2012-2018), the margin
  version does not. Open: alpha 1000 is the largest alpha registered, and the calibration slope
  is 1.11-1.13, so a wider alpha grid and a recalibrated version are the natural next candidates
  (to be registered before they are scored).
* **90, 91, 106 (training windows and weights): no.** Every way of discounting old seasons loses
  a little; the era effect is not a reason to train on less data.
* **100 (league home trend): no**, it hurts on 2012-2018. **118 (era z-scores): no effect**, as
  expected once almost every input is a home − away difference.
* **76, 107, 137: already in the model**, so not built.

### M7. Which inputs help the props (idea 199)

`prop_input_groups.group_ablation` (the Poisson GLM, walk-forward CRPS; every input, every input
but one group, and the groups grown from minutes), run for all four markets. Removing a group
that helps raises the CRPS; the change is shown as a share of the full set's CRPS, 2012-2018 /
2019-2025.

| Group | Points | Rebounds | Assists | PRA |
|---|---|---|---|---|
| minutes | +0.47% / +0.54% | +0.47% / +0.59% | +0.45% / +0.37% | +0.74% / +0.85% |
| the market's own stat | scoring +0.16% / +0.17% | rebounding +1.58% / +1.40% | playmaking +3.14% / +2.95% | pra +0.19% / +0.25% |
| role | +0.13% / +0.22% | +0.05% / +0.05% | +0.14% / +0.21% | +0.18% / +0.28% |
| teammates out | +0.05% / +0.10% | +0.08% / +0.08% | +0.22% / +0.30% | +0.04% / +0.09% |
| schedule | +0.12% / +0.08% | +0.10% / +0.08% | +0.12% / +0.09% | +0.19% / +0.12% |
| opponent | +0.02% / +0.03% | +0.08% / +0.10% | +0.23% / −0.26% | +0.05% / +0.02% |

Groups whose removal **lowered** the 2012-2018 CRPS (they hurt where choices are made): points:
rebounding, pra, game script, game type; rebounds: scoring, playmaking, pra, game script, game
type, bio; assists: scoring, rebounding, pra, game script, bio; PRA: rebounding, game script, game
type, bio. Each is under 0.2% of the CRPS. The game script (Elo, pace) hurts in all four: the
engineered team and opponent totals carry it better.

**Reading.** Each market is carried by its own stat's history and the minutes; role, teammates out
and schedule help everywhere; the other stats' groups are noise for a market. That is a registered
candidate now: `prop_pruned_<stat>` (``player_feature_sets.PRUNED_GROUPS``, fixed from the
2012-2018 column above only) on each market's adopted model (§M8). The GLM is not the adopted
booster, so the test is the booster's.

### M8. The first prop batch (ideas 123, 124, 132, 153/154, 162, 171, 173; 2026-11-17)

Every candidate was registered in `prop_model` before it was scored, on each market's adopted
configuration (`prop_model --market <m> --first-batch`, `--new-features`). The best on
2012-2018 is judged against the adopted model on both season sets. The figures are CRPS
differences (negative is better), with the seasons that improved; the CLI labels the comparison
`PairedBrierComparison`, but the scores are CRPS.

**Model changes (`--first-batch`: 162, 171, 173 and the pruned inputs from §M7)**

| Market | Best on 2012-2018 | 2012-2018 | 2019-2025 | Adoptable |
|---|---|---|---|---|
| Points | 171 player dispersion | **−0.00271 (7/7)** | **−0.00345 (7/7)** | **yes** |
| Rebounds | 173 bagged booster | **−0.00057 (7/7)** | **−0.00033 (7/7)** | **yes** |
| Assists | 173 bagged booster | −0.00008 (5/7, interval crosses 0) | −0.00021 (6/7) | no |
| PRA | 173 bagged booster | −0.00185 (7/7) | −0.00024 (4/7, interval crosses 0) | no |

* **162, the modeled dispersion: no.** It is worst or next-to-worst in all four markets
  (points 3.2229 against 3.2165). The decile bins already capture how the dispersion follows the
  mean, and the second booster adds noise.
* **The pruned inputs (§M7): no.** They are worse in all four markets. What hurts the GLM does not
  hurt the booster, which ignores weak inputs on its own.
* **171, per-player dispersion**, helps points only. For the other markets the player factors add
  more noise than they remove.

**New inputs (`--new-features`: `gold.player_extra_features`, the four groups alone and
together)**

| Market | Best on 2012-2018 | 2012-2018 | 2019-2025 | Adoptable |
|---|---|---|---|---|
| Points | all four groups | **−0.00218 (6/7)** | **−0.00135 (5/7, interval −0.0023 to −0.0005)** | **yes** |
| Rebounds | all four groups | −0.00101 (6/7) | −0.00014 (4/7) | no |
| Assists | (the adopted model) | +0.00013 (2/7) | −0.00043 (7/7) | no |
| PRA | all four groups | **−0.00243 (6/7)** | **−0.00259 (7/7)** | **yes** |

On 2012-2018, by group alone: shooting (153/154) does most for points, and vacated minutes at
the position (123) do most for PRA. Every group helps PRA. Each group alone is small (0.02-0.05%
of the CRPS); together they reach 0.07% (points) and 0.06% (PRA).

**Reading.** Four candidates meet the rule: points with per-player dispersion, points with the
new inputs, rebounds bagged, and PRA with the new inputs. The two points gains are on different
axes (dispersion, mean), so the combination was
registered and scored next (below). The single candidates were not adopted (the owner's decision). The gains
are small against the gap minutes leave (§M7: knowing the minutes would cut CRPS 6-12%), so
121/129 (a minutes distribution) and 122 (starters) stay the larger opportunity.

**The points combination** (registered 2026-11-17 before it was scored,
`prop_model.COMBINATION_CANDIDATES`: the four new groups with per-player dispersion;
`--compare`):

| Against | 2012-2018 | 2019-2025 |
|---|---|---|
| the adopted points model | **−0.00497 (7/7, −0.0062 to −0.0037)** | **−0.00477 (7/7, −0.0060 to −0.0037)** |
| per-player dispersion alone | −0.00226 (6/7) | −0.00132 (5/7) |
| the new inputs alone | −0.00279 (7/7) | −0.00342 (7/7) |

The two gains add up almost exactly (0.0027 + 0.0022 on 2012-2018, 0.0034 + 0.0013 on
2019-2025), as expected when one change acts on the mean and the other on the spread. The
combination beats each part on both sets and is the best points model so far, about 0.15% of
the CRPS. **Adopted for points on 2026-11-17** by the owner's decision
(`ADOPTED_PROP_MODELS["points"]`; the earlier models stay in `ADOPTED_BEFORE_FIRST_BATCH`).
**Leakage**: `gold.player_extra_features` matches its truncated rebuild at all 8 cutoffs.

### M9. The minutes batch (ideas 121, 129, 128, 47; 2026-11-17)

Nine candidates were registered in `prop_model.MINUTES_BATCH_CANDIDATES` before any was scored,
three on each adopted model (`prop_model --market <m> --minutes-batch`). The judge is the model
adopted on 2026-11-17, so points is compared with the combination.

* **121 + 129, the minutes spread.** In each fold, two quantile boosters fit on the fit slice
  predict the 10th and 90th percentile of minutes. The dispersion is the base's times a factor
  per quintile of that spread, fitted on the calibration slice. It stays a negative binomial,
  moment-matched.
* **128 + 47, the return ramp.** `games_since_return` and `last_absence_games` in
  `gold.player_extra_features` (leak check: PASS at all 8 cutoffs).

| Market | Best on 2012-2018 | 2012-2018 | 2019-2025 | Meets the rule |
|---|---|---|---|---|
| Points | spread + ramp | **−0.00177 (7/7)** | **−0.00079 (6/7, −0.0015 to −0.0002)** | **yes** |
| Rebounds | spread | **−0.00013 (5/7, −0.00024 to −0.00002)** | **−0.00016 (6/7)** | **yes** (small) |
| Assists | spread | +0.00021 (1/7) | −0.00004 (3/7) | no |
| PRA | spread + ramp | **−0.00398 (7/7)** | **−0.00219 (7/7)** | **yes** |

On 2012-2018 the spread does most of the work. For PRA the spread alone scores 4.1802 against
4.1801 with the ramp, and 4.1841 for the adopted model. For points the spread alone is −0.0011,
the ramp alone −0.0008, and both −0.0018. Alone, the ramp is flat or slightly worse for
rebounds, assists and PRA.

**Reading.** The minutes uncertainty that the dispersion bins could not see is real for the
counting stats driven by minutes: PRA gains the most (0.10% of the CRPS), the largest single
prop gain so far. Assists do not gain, perhaps because their variance is driven by role rather
than minutes. PRA's new-input candidate (§M8, also adoptable) and the minutes spread act on
different parts (mean, spread), so the PRA combination is the next candidate to register.
**Adopted on 2026-11-17** by the owner's decision for points (spread + ramp), rebounds (spread)
and PRA (spread + ramp): `ADOPTED_PROP_MODELS` names them, and `ADOPTED_BEFORE_MINUTES_BATCH`
keeps the models the batch was judged against (`--minutes-batch` still compares with those).
Assists keeps its model.

**The PRA combination** (registered 2026-11-17 before it was scored,
`prop_model.PRA_COMBINATION_CANDIDATES`: the first batch's four new groups on the mean with the
minutes spread on the dispersion, with and without the return ramp; `--market pra
--pra-combination`, judged against the adopted PRA model, spread + ramp):

| Candidate | CRPS 2012-2018 | vs adopted 2012-2018 | vs adopted 2019-2025 |
|---|---|---|---|
| adopted (spread + ramp) | 4.1802 | | |
| new inputs + spread | 4.1788 | | |
| **new inputs + ramp + spread** | **4.1773** | **−0.00296 (6/7, −0.0044 to −0.0015)** | **−0.00377 (7/7, −0.0050 to −0.0026)** |

It meets the rule on both sets. As with points, the gains on the mean and the spread add up:
the new inputs alone gained 0.0024 / 0.0026 in §M8, and here they add 0.0030 / 0.0038 on top of
the spread. Against the PRA model adopted before the minutes batch it is about −0.0069 on
2012-2018 (0.17% of the CRPS), the largest prop gain so far. **Adopted for PRA on 2026-11-17**
by the owner's decision (`ADOPTED_PROP_MODELS["pra"]`; `ADOPTED_BEFORE_PRA_COMBINATION` keeps the
model it was judged against). Ideas 123, 124, 132 and 153/154 are now in the points and PRA
models.

### What this changes in the first batch

1. Move **3, 18, 2** (game-day information) ahead of **1** (play-by-play) for the moneyline.
2. Register candidates with few inputs (one index per idea), and state each test's power.
3. Start the 2026-27 shadow log (111) and the time-safe timing backtest (185): the only honest
   measure of line value.
4. Pre-register the prop under/price-gap test (192) for 2026-27 now, before the season's lines
   are pulled.

### M10. The context batch (ideas 141, 148, 125, 133; 2026-11-17)

Sixteen candidates were registered in `prop_model.CONTEXT_BATCH_CANDIDATES` before any was
scored: each new group alone and all three, on each market's adopted model, with its inputs and
dispersion otherwise unchanged (`prop_model --market <m> --context-batch`). The new columns are in
`gold.player_extra_features` (leak check: PASS at all 8 cutoffs).

* **141, the competition** (`competition`): his rotation teammates' projected points, rebounds and
  assists in the game, and his share of the team's projection.
* **148, per possession** (`per_possession`): last-20 possessions per minute and rates per 100
  possessions, and their projection over his expected minutes, beside the per-minute rates.
* **125 + 133, the game script** (`game_script`): P(|margin| > 20) from the Kalman margin and its
  spread; his minutes in close games (≤ 10) and blowouts (> 20) over his last 82 appearances,
  shrunk to his mean with 5 games; their gap and P × gap.

CRPS on 2012-2018 (the adopted model, then each group):

| Market | Adopted | competition | per_possession | game_script | all three |
|---|---|---|---|---|---|
| Points | 3.2100 | 3.2099 | 3.2107 | 3.2097 | **3.2096** |
| Rebounds | 1.3748 | 1.3749 | 1.3752 | 1.3747 | **1.3747** |
| Assists | **0.8953** | 0.8956 | 0.8956 | 0.8955 | 0.8954 |
| PRA | 4.1773 | 4.1785 | 4.1779 | **4.1764** | 4.1765 |

The best of each market against its adopted model:

| Market | Best on 2012-2018 | 2012-2018 | 2019-2025 | Meets the rule |
|---|---|---|---|---|
| Points | all three | −0.00037 (3/7, −0.0013 to +0.0006) | −0.00100 (5/7) | no |
| Rebounds | all three | −0.00010 (4/7, −0.0005 to +0.0003) | −0.00053 (6/7) | no |
| Assists | all three | +0.00013 (2/7) | −0.00013 (4/7) | no |
| PRA | game script | −0.00083 (3/7, −0.0021 to +0.0004) | −0.00026 (3/7) | no |

**Reading.** None meets the rule: every interval on 2012-2018 crosses 0. Possession rates are
worse than the per-minute rates already in, for every market (the possessions per minute mostly
restate the team's pace, which `pace_product` carries). The competition columns largely restate
the vacated-production inputs (137) from the other side. The game script is the only group that
helps alone, and only a little: the adopted models' minutes spread already prices much of the
blowout risk. Rebounds and points do better on 2019-2025 (−0.0005, −0.0010), the familiar
pattern of help that appears only after 2019; by the protocol that is not enough. **Nothing is
adopted.** The columns stay in the table (they cost about a second to build) for later
combinations.

### M11. The distribution batch (ideas 161, 165; 2026-11-17)

Six candidates were registered in `prop_model.DISTRIBUTION_BATCH_CANDIDATES` before any was
scored, each a layer on a market's adopted model (`prop_model --market <m> --distribution-batch`).

* **161, zero-inflation** (`*_zero`). A diagnostic on the adopted models' 2012-2018 predictions
  motivated it. Points had 5.4% zeros where the model predicted 2.1%; among players expected
  15-20 minutes, 14.1% against 6.4%. PRA had 1.1% against 0.4%. Rebounds and assists were close
  (6.3% vs 5.9%, 21.8% vs 21.3%). The zeros are mostly short appearances (an early exit).
  Each expected-minutes decile of the calibration slice gets a share of extra zeros π and a
  factor on the dispersion, fitted together by likelihood. The negative binomial part's mean is
  μ / (1 − π), so the overall mean is unchanged.
* **165, the joint PRA dispersion** (`*_joint`). PRA's variance is built from the three
  component models adopted today (`JOINT_COMPONENT_MODELS`, fitted in each fold): Σ variances +
  2 Σ ρ × sd × sd. The residual correlations ρ are set by expected-minutes quintile on the
  calibration slice, then matched to a negative binomial at PRA's own mean. A version with
  zero-inflation on top was registered too.

| Market | Candidate | CRPS 2012-2018 (adopted) | 2012-2018 | 2019-2025 | Meets the rule |
|---|---|---|---|---|---|
| Points | zero-inflated | 3.2069 (3.2100) | **−0.00313 (7/7, −0.0035 to −0.0027)** | **−0.00371 (7/7, −0.0041 to −0.0033)** | **yes** |
| Rebounds | zero-inflated | 1.3746 (1.3748) | **−0.00015 (4/7, −0.00023 to −0.00007)** | **−0.00016 (7/7)** | **yes** (small) |
| Assists | zero-inflated | 0.8952 (0.8953) | −0.00003 (4/7, −0.00008 to +0.00001) | −0.00003 (6/7) | no |
| PRA | zero-inflated | 4.1776 (4.1773) | +0.00028 (3/7) | −0.00004 (4/7) | no |
| PRA | joint | 4.1762 | **−0.00111 (6/7, −0.0018 to −0.0004)** | −0.00031 (5/7, −0.0010 to +0.0004) | no (not confirmed) |
| PRA | joint + zero-inflated | 4.1771 | −0.00019 (3/7) | +0.00047 (2/7) | no |

**Reading.** The zeros the negative binomial misses are real for points. Zero-inflation is the
second-largest single points gain (0.1% of the CRPS), steady in all 14 seasons. It is a gain in
shape, not in the mean (MAE and RMSE are unchanged). For PRA, zeros are too rare to matter: the
rebounds and assists of a short appearance usually lift PRA above 0. The joint dispersion helps
PRA on 2012-2018 but fails confirmation (2019 is worse, and the interval crosses 0).

**Before adoption.** The pricing code (`prop_predict`, the notebook template, the book
comparison) reads only `mean` and `alpha`. A zero-inflated model needs `zero` carried through
`p_over`, `fair_line` and the quantiles (17 call sites) first. While scoring, `paired_crps`
was found to drop the challenger's `zero` column. It is fixed and tested; no earlier candidate
had that column, so no earlier result is affected.

**Adopted for points and rebounds on 2026-11-24** by the owner's decision
(`ADOPTED_PROP_MODELS`; `ADOPTED_BEFORE_ZERO_INFLATION` keeps the models the batch was judged
against, and the context and distribution batches stay built on those). The share of extra zeros
now runs through every pricing function (`cdf`, `p_over`, `p_under`, `p_over_no_push`,
`fair_line`, `pit`), `prop_predict` (projections carry `zero`, saved in
`meta.player_prop_predictions`), the book comparison, the coverage and PIT reports, and the
notebook template. Assists and PRA keep their models.

### M12. Stint player ratings (ideas 26, 29, 45, 80; 2026-12-04)

`gold.team_rapm` (README §2) rates each team's rotation tonight with RAPM instead of Game Score.
On every game date, ridge-adjusted plus-minus (`stint_ratings.rapm`, per 100 possessions, offence
and defence, penalty `RAPM_L2` = 3000 toward 0, set from the literature, not tuned) is refit on
the reconciled stints of the 1,095 days before that date. The rotation is the availability
table's own (expected minutes from earlier games, available if he appeared), summed as expected
minutes / 48 × rating for the available and the missing players. A player with no stint in the
window counts 0. About 98.9% of team-games from 2011-12 have a rating. The near-term upcoming games are covered in full: coverage
matches `gold.team_availability` exactly, whose rotation reaches about four weeks ahead.
Correlations: `rapm_available_diff` with `available_strength_diff` 0.69 and with `elo_logit`
0.85; `rapm_missing_diff` with `missing_strength_diff` 0.61.

Registered in `win_model.CANDIDATES` before scoring (C 0.01, 0.1, 1). Brier differences,
negative = better, 95% CI, seasons better:

| Candidate | Against | 2012-2018 | 2019-2025 | Rule |
|---|---|---|---|---|
| `availability+rapm C=0.01` | `availability C=0.1` (family baseline) | **−0.00198 (−0.0028 to −0.0012), 7/7** | **−0.00129 (−0.0021 to −0.0005), 7/7** | **met** |
| `availability+rapm C=0.01` | `availability C=0.01` (same C) | **−0.00197, 7/7** | **−0.00114, 7/7** | **met** |
| `availability+rapm_split C=0.01` | `availability C=0.1` | **−0.00203, 7/7** | **−0.00124, 7/7** | **met** |
| `availability+rapm_split C=0.01` | `availability+rapm C=0.01` | −0.00005, 5/7 | +0.00005, 4/7 | no |
| `compact+rapm C=0.01` | `availability C=0.1` | −0.00131, 5/7 | +0.00015, 3/7 | no |
| `all columns+rapm C=0.01` | `all columns C=0.01` (adopted) | **−0.00086 (−0.0013 to −0.0005), 6/7** | −0.00036 (−0.0008 to +0.0001), 4/7 | no |
| `availability+rapm C=0.01` | `all columns C=0.01` (adopted) | **−0.00429, 7/7** | +0.00022, 4/7 | no |

**Reading.** RAPM is the first input of either research round that helps on 2012-2018 as much as
on 2019-2025: all 116 datapoints and 13 families before it helped only after 2019. The gain is
the rating, not the penalty (against `availability C=0.01` it is the same −0.002). Offence and
defence apart add nothing to the total. Inside the 135-column model the gain shrinks to a
third and is not confirmed on 2019-2025, where the other columns already carry what RAPM adds.
The smaller model with RAPM ties the adopted one on 2019-2025 (+0.0002, 4/7) and is far better on
2012-2018 (−0.0043, 7/7), where the adopted model misses the rule.

**Your call.** No candidate beats the adopted model on both season sets. The options are:
`all columns+rapm C=0.01` (better on 2012-2018, not confirmed), or `availability+rapm C=0.01`
(14 inputs against 135, meets the rule on both sets against the family baseline, ties the adopted
model on 2019-2025). `gold.team_rapm` passes the truncation check: 0 differing cells at the eight
default cutoffs (2012-02-01 to 2026-02-10), compared through the cutoff day.

**Leakage audit** (2026-12-04, an independent check of every RAPM candidate on the real data; no
leakage found):

| Check | Result |
|---|---|
| Ratings read only earlier stints (29 fit dates: openers, playoffs, the bubble, back-to-back dates, upcoming dates) | Latest stint always before the fit date; ratings identical with every stint from that date on removed or scrambled |
| Stored values | 154 team-games recomputed by an independent ridge within 0.0012; 294 more exactly |
| `silver.stints` | Built from the game's own play-by-play and rotation; `reconciled` uses only the game's own final score, which enters only later fits |
| Rotation | Pool and expected minutes from earlier appearances only; the one same-game fact is who appeared (allowed, §4); 66 team-games recomputed, 0 mismatches |
| Truncation | 0 cells at six more cutoffs (2013-11-08 to 2026-11-25); the day after four cutoffs, available + missing totals unchanged (this catches a same-day stint, which the through-the-cutoff comparison cannot). Now built into `truncation_check` (`NEXT_DAY_TOTALS`): 0 differing totals on the first game day after each of the eight default cutoffs (e.g. 2022-01-16: 8 team-games, upcoming in the copy, all with totals) |
| Allowlist | All 18 RAPM columns allowed; `require_pre_game_features` passes for all 10 candidates |
| Walk-forward | 2016 predictions identical with every later label flipped and later RAPM inputs scrambled; C chosen on 2012-2018 only; `RAPM_L2` and `WINDOW_DAYS` are fixed constants |
| Single-input AUC | `rapm_available_diff` 0.719 pooled (Elo 0.705), others ≤ 0.694; the whole-rotation sum without who appeared gives 0.704 |
| Platinum | Home, away and diff columns match the right team in every row, neutral sites included |

Caveats, not leakage: who appeared makes every availability-based backtest optimistic against
the real pre-tip report (idea 60); live ratings stop at the last `load_game_detail`; the base of
`all columns+rapm` was adopted with the confirmation seasons in view (the owner's decision of
11-04); the RAPM code is not committed, so git cannot show the constants were fixed first.

### M13. The stint and play-by-play batch (ideas 27, 28, 61, 63, 65, 69; 2026-12-04)

Three tables (README §2), six variant families and 18 candidates (`win_model.STINT_BATCH_FAMILIES`,
each family added to `availability` at C 0.01, 0.1 and 1), all registered before any was scored:

* `gold.team_rapm_variants`: **box-prior RAPM** (28; the ridge shrinks each player toward a
  regression of RAPM on per-36 box rates, fitted at each season's start on the 3 years before
  it) and **luck-adjusted RAPM** (27; threes and free throws at the window's league rates).
* `gold.team_pbp_strength`: **garbage-time-filtered net rating** (61; `team_form`'s shrunk season
  and last-10 net rating without decided-game stints), **expected eFG%** taken and allowed (63;
  the season's shot zones at league zone values) and **lineups tonight** (65; the last 365 days'
  net rating in lineups without tonight's missing rotation players, and its gap to the overall).
* `gold.game_officials`: the **referee crew's** earlier home edge above Elo, fouls and pace (69).
  Backtest only: upcoming games have no crew until the 9 am assignment is fetched (not built).

Scored on a copy of the warehouse taken at 14:00 (games through 2026-12-02; the live warehouse is
closed during the game-day window). Each family's best was C=0.01, so it is also compared with
the same C (`availability C=0.01`), and the RAPM variants with plain RAPM:

| Family | vs `availability C=0.1` (2012-2018 / 2019-2025) | vs the same C, or plain RAPM | Rule |
|---|---|---|---|
| `rapm_box` (28) | **−0.00214 (7/7) / −0.00125 (7/7)** | vs `availability+rapm`: −0.00015 (6/7, −0.0003 to −0.0000) / +0.00004 (4/7, interval crosses 0) | met vs the baseline; not better than RAPM on 2019-2025 |
| `rapm_luck` (27) | −0.00185 (6/7) / −0.00135 (7/7) | vs `availability+rapm`: +0.00013 (3/7) / −0.00006 (2/7) | no better than RAPM |
| `garbage_net` (61) | −0.00001 (4/7) / −0.00017 (6/7) | +0.00000 / −0.00001 | no |
| `xefg` (63) | −0.00022 (4/7) / −0.00011 (5/7) | −0.00021 (5/7) / +0.00005 (2/7) | no |
| `lineup_avail` (65) | −0.00052 (6/7) / −0.00004 (3/7) | −0.00051 (6/7) / +0.00011 (2/7) | no (2012-2018 only) |
| `officials` (69) | +0.00005 (2/7) / −0.00032 (7/7) | +0.00007 / −0.00017 (6/7, interval crosses 0) | no |

**Reading.** Nothing here adds to stint RAPM. The box prior moves RAPM a little in the right
direction on 2012-2018 (correlation 0.97 between `rapm_box_available_diff` and
`rapm_available_diff`) but is not confirmed; luck adjustment, rebuilt to the idea's specification
(§M17), no longer hurts but adds nothing (correlation 0.95). Removing garbage time changes the net rating almost nowhere (correlation 0.99). Shot
quality and the referee crew carry nothing the baseline lacks; the crews' 2019-2025 gain was the
smaller penalty (C=0.01) alone. Lineups without tonight's missing players help on 2012-2018 only,
the reverse of the usual era pattern, and are not confirmed. The confirmation-period gains of
`garbage_net` and `officials` against `availability C=0.1` come from C=0.01, not from the
columns.

**Leakage check.** `python -m src.analysis.truncation_check --tables gold.team_rapm_variants
gold.team_pbp_strength gold.game_officials` passed on the slim copy (2026-12-04). It covers all
eight cutoffs, 2012-02-01 to 2026-02-10. Every row through each cutoff matches the full build
(0 differing cells), with the next game day's totals too.

### M14. The injury-report rescoring and the prediction ladder (ideas 3, 46, 50, 60; 2026-12-04)

Every backtest reads who appeared in each game, a fact known only at tip-off; live, the injury
report stands in for it. `src.analysis.injury_rescoring` keeps each season's fit as it was (on
the earlier seasons' appeared-based rows) and predicts each season of 2021-2025 again, with the
availability inputs rebuilt from the official report as it stood an hour before tip-off. Both
variants were registered before scoring:

* **binary**: Out and Doubtful are missing, everyone else is available. This is the live rule.
* **expected** (idea 46): each rotation player counts at P(plays) for his designation, fitted on
  the report seasons before the test season.

Swapped inputs: available and missing strength, missing minutes, and the RAPM sums. They were
recomputed with p = appeared first, and they reproduce platinum's inputs to 6e-14 (the identity
gate). Scored games: those where both teams had submitted a report by the cut (96-98% a season).
Data: the slim copy, games through 2026-12-02.

**Designations an hour before tip** (rotation player-games, 2021-2025):

| Designation | Player-games | Appeared |
|---|---|---|
| Out | 18,407 | 0.005% |
| Doubtful | 549 | 1.6% |
| Questionable | 4,611 | 59.1% |
| Not listed | 102,443 | 94.2% |
| Probable | 1,717 | 95.8% |
| Available | 4,649 | 95.8% |

The report's best guess misses 5.2-7.6% of rotation player-games a season, mostly unlisted
players who do not play (below).

**Brier change from who appeared** (covered games, 2021-2025; positive = the backtest
flattered; 95% intervals resample calendar days; "worse" counts seasons):

| Model | Who appeared | Binary − appeared (live rule) | Expected − appeared (46) | Expected − binary |
|---|---|---|---|---|
| `availability C=0.1` | 0.21040 | +0.00068 (−0.00018 to +0.00149; worse 3/5) | +0.00026 (−0.00053 to +0.00098; 3/5) | −0.00042 (−0.00095 to +0.00011; better 3/5) |
| `availability+rapm C=0.01` | 0.20885 | +0.00050 (−0.00034 to +0.00133; 3/5) | +0.00023 (−0.00056 to +0.00097; 4/5) | −0.00027 (−0.00079 to +0.00026; 3/5) |
| `all columns C=0.01`, 3 inputs swapped | 0.20820 | +0.00004 (−0.00026 to +0.00035; 3/5) | −0.00009 (−0.00037 to +0.00017; 2/5) | −0.00014 (−0.00033 to +0.00006; 3/5) |
| **`all columns C=0.01`, all 39** (adopted) | 0.20820 | **+0.00084 (+0.00003 to +0.00162; 4/5)** | not built | |

The last row also rebuilds the adopted model's 20 roster-detail and 16 lineup inputs from the
report, by their own builders. Each test game reads who plays as an upcoming game reads the live
report. A second identity gate first checks that the rebuild from who appeared matches platinum
exactly. By season: +0.00173, +0.00014, +0.00126, +0.00146, −0.00041.

By season, binary, availability: +0.00121, −0.00054, +0.00108, +0.00167, −0.00004. In 2025,
expected is worse than binary (+0.00088 against −0.00004).

**Unlisted players who did not appear** (5,990 rotation player-games): where they played next.

| Next appearance | Share |
|---|---|
| Same team | 71% |
| Another team | 17% |
| None since | 12% |

The other-team share is roster moves the rotation pool still counts (traded, waived, or signed
elsewhere). The same-team share fits coach's decisions and late scratches, but that was not
checked further.

**Reading.**

* **For the two availability models, the flattery cannot be told from 0.** Under the live rule
  they lose +0.0005 to +0.0007, and every interval crosses 0. The report an hour before tip
  carries nearly all of who appears, and Out is all but certain.
* **The adopted model is flattered more: +0.00084**, worse in 4 of 5 seasons, and the interval
  just excludes 0. That is about a sixth of the 0.005 gap to the close. Its roster and lineup
  inputs (star missing, starters' strength, the lineup's last-14 efficiency) lean on who
  appeared more than the three availability sums do. The live edge over the simpler models also
  shrinks:
  * over `availability+rapm`, from −0.00065 to −0.00031;
  * over `availability C=0.1`, from −0.00220 to −0.00204.
* **Live, the adopted model is expected to score about 0.0008 worse than its backtest** on 2021-2025
  at an hour before tip. Earlier predictions, with less of the report known, would be worse
  still (idea 50, not scored).
* **Expected availability (46) is not clearly better than the in/out rule.** −0.00042, interval
  −0.00095 to +0.00011, better in 3 of 5 seasons and worse in 2025.
* **Not tested here.** The close comparison on 2023-2025: the slim copy has no odds.

**The prediction ladder** (idea 50, a backtest version on 2021-2025;
`injury_rescoring --ladder`, rungs registered before scoring). The live rule applies to every
input that reads who plays, from the report as it stood at each lead before tip-off. There is one
fit per season, and the games are those covered at the 1 h cut (6,392), paired with who appeared.
The **no-report** floor counts every rotation player as available. The 1 h rung reproduces the
rescoring above to 1e-16.

| Lead before tip | Teams reported (both) | Listings | `all columns C=0.01` (adopted) | `availability+rapm C=0.01` | `availability C=0.1` |
|---|---|---|---|---|---|
| No report (floor) | — | 0 | +0.00602 (+0.0039 to +0.0081; 5/5 worse) | +0.00689 | +0.00606 |
| 24 h | 59-63% | 54,651 | **+0.00402** (+0.0023 to +0.0057; 5/5) | +0.00430 | +0.00400 |
| 6 h | 79-87% | 70,372 | **+0.00220** (+0.0009 to +0.0035; 5/5) | +0.00218 | +0.00217 |
| 3 h | 96-98% | 77,371 | **+0.00154** (+0.0005 to +0.0026; 5/5) | +0.00130 | +0.00143 |
| 1 h | 96-98% | 78,598 | **+0.00084** (+0.0000 to +0.0016; 4/5) | +0.00050 | +0.00068 |
| 30 min | 96-98% | 79,214 | +0.00031 (−0.0002 to +0.0007; 3/5) | +0.00021 | +0.00015 |

**Reading.**

* **The report is worth about 0.006 Brier, more than the whole gap to the close.** Without it
  the models lose 0.006-0.007. Thirty minutes before tip it carries nearly all of who appears.
* **Timing matters about as much as the model.** The adopted model a day ahead loses 0.0040;
  3 hours ahead it loses 0.0015. The edge of the adopted model over `availability C=0.1` in the
  backtest is 0.0022, about the cost of predicting 6 hours rather than 30 minutes out.
* **What this means for the bets.** The comparison with the close (0.2045 vs 0.1993, README §7)
  uses who appeared; a bet placed hours before tip carries this extra loss. The closing line
  already knows the late news.
* **This is the NBA report only.** ESPN, which live use reads, lists long-term absences days
  ahead, so the 24 h and 6 h rungs overstate the live loss somewhat. The 2026-27 logged
  predictions (the original idea 50) will measure it with ESPN once the season has enough games.

### M15. The availability batch (ideas 34, 35; 2026-12-04)

`gold.team_availability_variants` rates who takes a missing player's minutes. It reads the whole
player pool, with no 15-minute floor (`rotation_ctes(min_minutes=0)`). Two families, each added to
`availability` at C 0.01, 0.1 and 1, were registered before scoring:

* `replacement_missing` (34): Σ over missing rotation players of expected minutes / 48 ×
  (his rating − the minutes-weighted rating of the available bench).
* `projected_minutes` (35): the available players' expected minutes scaled up to 240 (none above
  42), × (rating − replacement).

Also registered: a family meeting the rule would count only after a rescoring with the report's
live rule (§M14), because both read who appeared. Neither met it. Data: the slim copy, games
through 2026-12-02.

| Family | vs `availability C=0.1` (2012-2018 / 2019-2025) | vs `availability C=0.01` | Rule |
|---|---|---|---|
| `replacement_missing` (34) | −0.00001 (3/7) / −0.00020 (6/7) | +0.00000 (3/7) / −0.00004 (5/7) | no |
| `projected_minutes` (35) | +0.00006 (4/7) / −0.00026 (6/7) | +0.00007 (4/7) / −0.00011 (6/7, −0.0003 to +0.0000) | no |

**Reading.**

* **Both are close to what the model already has.** Net missing strength correlates 0.94 with
  `missing_strength_diff`. Projected strength correlates 0.98 with `available_strength_diff` and
  0.92 with `starters_strength_diff`.
* **Who takes the minutes adds nothing.** The bench behind a missing player is near replacement
  level, so netting it out changes little.
* **Projected minutes' 2019-2025 gain was partly the bench's appearance.** As first scored (every
  pool player's appearance read) it was −0.00027 against the same C; with the bench counted as
  available, as live does (§M17), it is −0.00011 and its interval reaches 0. The selection seasons
  never showed a gain.
* **Leakage check.** `truncation_check --tables gold.team_availability_variants` on the slim copy: PASS at 8 cutoffs (2012-02-01 to 2026-02-10), 0 differing cells.

### M16. The structure batch (ideas 75, 93; 2026-12-04)

The adopted model's inputs, fitted two other ways (`src.analysis.structure_batch`). Registered
2026-12-04 in the module's docstring before either was scored. Both were refit here, and nothing
was saved to the warehouse. Data: the slim copy, games through 2026-12-02.

* **75, one component per family.** The availability inputs enter raw. Each of the 13 families
  of the all-columns model enters as its first principal component (PCA only; PLS, also named
  in the idea, is not tried), fitted on each fold's training rows. Then comes a standardised L2
  logistic with C from (0.01, 0.1, 1) chosen on 2012-2018: C=0.01 (selection Brier 0.20520,
  0.20584, 0.20610). It is judged against the adopted model only, because the family baseline
  has no families.
* **93, an elastic net chosen inside each fold.** For each test season, (C, L1 ratio) is chosen
  from C ∈ {0.003, 0.01, 0.03, 0.1} × L1 ∈ {0, 0.5, 1}. The choice predicts each of the last
  two training seasons from the seasons before it, by log loss, then refits on every training
  row. The 2012-13 fold trains on 2011-12 alone, so it has nothing to choose on and uses its
  base's C with no L1. That rule was set after the first run stopped on this fold, before any
  idea-93 result (idea 75's had printed). There is no fit/calibration split. It was tried on the adopted model's inputs and on
  the family baseline's, each judged against its base.

| Candidate | Against | 2012-2018 | 2019-2025 | Rule |
|---|---|---|---|---|
| `all columns family-pc C=0.01` (75) | the adopted model | **−0.00250 (5/7, −0.0038 to −0.0012)** | +0.00002 (3/7, −0.0009 to +0.0010) | no |
| `all columns C=0.01 inner elastic net` (93) | the adopted model | **−0.00181 (5/7, −0.0027 to −0.0009)** | −0.00042 (5/7, −0.0010 to +0.0002) | no |
| `availability C=0.1 inner elastic net` (93) | `availability C=0.1` | +0.00014 (3/7) | −0.00004 (4/7) | no |

Pairs chosen per fold on the adopted model's inputs (C/L1 ratio):
- 2012-2018: 0.01/0, 0.03/0.5, 0.03/1, 0.01/0.5, 0.03/1, 0.03/1, 0.01/1.
- 2019-2025: 0.03/1, 0.003/0, 0.01/0.5, 0.01/0.5, 0.01/0.5, 0.01/0.5, 0.03/1.

On the family baseline's inputs the choice wanders the whole grid (C 0.003-0.1, L1 0-1).

**Reading.**

* **Both fix the adopted model where it is weak and nowhere else.** The adopted model misses the
  adoption rule on 2012-2018 because 135 columns overfit the small early training sets. Fewer
  effective inputs, whether 13 components or an L1 penalty, recover 0.0018-0.0025 there. The
  gain sits in the earliest folds:
  - 75 by season: 2012-2015 −0.0044, −0.0065, −0.0062, −0.0023; 2016-2018 +0.0013, −0.0007,
    +0.0012.
  - 93 by season: 2013-2015 −0.0028, −0.0061, −0.0026.
  On 2019-2025, with more training seasons, 75 helps only in 2019-2020 (−0.0025, −0.0023) and
  costs +0.0010 to +0.0021 in 2023-2025. 93 stays within ±0.0011 in every season.
* **The inner walk-forward prefers some L1 on 135 columns** (L1 ratio 0.5-1 in 12 of the 13 folds that chose; the 2012-13 fold took the fallback),
  so a sparser adopted model is plausible. Its confirmation, −0.00042 in 5 of 7 seasons, is not
  significant. A fixed elastic net registered from these choices would be a new candidate and
  would need its own confirmation, which this split cannot give (2019-2025 has now been seen).
* **On the 15 availability inputs nothing changes:** the L2 fit is already right.

### M17. Fixes after the code and data audits (2026-12-06)

Two read-only audits of everything above (code line by line; data re-derived from the raw files)
found no data defect and no failed leak check, and these defects, fixed here:

1. **Bench appearance leaked the result into `availability_variants`** (measured: the share of
   the bench that appeared correlated 0.43 with |margin|; training saw it, live cannot).
   `rotation_ctes(bench_appearance=False)` now counts every player under 15 expected minutes as
   available in a played game, as in an upcoming one; only a rotation player's appearance is read.
   Rebuilt and rescored (§M15): `projected_minutes`' 2019-2025 gain against the same C fell from
   −0.00027 to −0.00011 (its interval now reaches 0), `replacement_missing` is unchanged within
   0.00003. Neither meets the rule, as before.
2. **Luck-adjusted RAPM (27) now follows the idea**: free throws at the league rate on both
   sides, the opponent's threes at the league rate for the defence only (two fits per date,
   offence from the first, defence from the second). It had neutralised every side's own threes
   too. Rescored: −0.00185 / −0.00135 against `availability C=0.1` (6/7, 7/7), +0.00013 /
   −0.00006 against plain RAPM: it no longer hurts, and adds nothing.
3. **Box-prior RAPM**: a player first seen after the season starts now gets the league-average
   prior, not 0 (`rapm(default_prior=)`). Rescored: −0.00214 / −0.00125 (7/7, 7/7), against
   plain RAPM −0.00015 (6/7) / +0.00004 (4/7). Still not confirmed beyond RAPM.
4. `gold.team_availability_variants` has an optional contract (it is built on the research copy
   only), so `warehouse --validate` no longer reports it missing on the live warehouse.
5. The three stint-batch builders are **not** in the daily update (they were added there on
   2026-12-06 and removed the same day): nothing consumes them live, `team_rapm_variants` takes
   about 25 minutes, the update stops at its first failure, and their inputs (`silver.stints`,
   `bronze.nba_pbp`) are loaded by hand, so new games would get empty values. Rebuild them after a
   `load_game_detail`.
6. Smaller: a shot with x, y and distance all 0 (no recorded location: 38,988 twos from 2020 on,
   241 before, no threes; a corner three with distance 0 keeps its x of about ±229) has no zone,
   instead of a rim shot (`xefg` −0.00021 / +0.00005 against C=0.01); a partly known game counts
   for no official; `structure_batch` logs instead of printing; `SOURCES` lists name the modules
   they import (`team_rapm`, `warehouse`); `team_games_sql` is one shared function; tests for the
   inner walk-forward's first-season rule, in-season stints and the box prior, the bench rule,
   the next-day parts of every table and a builder for every feature table. Corrected in the
   docs: the stints cover 20,732 games (not 20,551); all but one reconcile to the final score;
   offensive rebounds match the box score in 96-99% (not 99.5-100%); idea 34's effect (it read
   +0.00000 / −0.00016); each effect column says its baseline.

7. **Found by the validation audit and fixed:** `gold.team_rapm_variants`, `team_pbp_strength` and
   `team_availability_variants` are inner-joined into `platinum.game_features` but not rebuilt
   daily, so a game scheduled after their last build (a play-in, playoff or Cup game) would have
   dropped out of platinum and failed the `every_played_game` gate, stopping the daily update.
   `warehouse.NOT_IN_DAILY_UPDATE` tables are now LEFT JOINed (empty values for such a game). My
   first unlocated-shot rule (distance 0 and y 0) also dropped 6,006 real corner threes and about
   9,300 real pre-2020 rim shots (and 2,200 real twos from 2020 on); the rule above replaced it. New tests: the luck variant's offence
   and defence fits, the box variant's default prior, the LEFT JOIN, the contracts and the
   daily-update steps.

Not changed: the candidates for ideas 75 and 93 stay out of `win_model.CANDIDATES` (the inner
elastic net is not a fixed estimator; both were registered in `structure_batch`'s docstring, and
the fallback rule for 93 was set after a first run, as §M16 says). The live warehouse's `gold.team_rapm_variants`, `gold.team_pbp_strength`
and `gold.game_officials` were rebuilt with these fixes on the night of 2026-12-06 (43,454,
43,454 and 21,727 rows; platinum 21,727 games; `warehouse --validate` passed); the adopted model
reads none of them. Left for a deliberate pull (network): 28 matchups, 1 tracking and 1 hustle file are empty
or partial, and three 2026 games have tracking, hustle and matchups but no first-pass files.

**Leakage check.** `truncation_check` on the rebuilt research copy: PASS on the rebuilt research copy (2026-12-06), 0 differing cells: `gold.team_availability_variants`, `gold.team_pbp_strength` and `gold.game_officials` at all eight default cutoffs (2012-02-01 to 2026-02-10), `gold.team_rapm_variants` at 2016-12-20 and 2024-05-01 (each build takes about 25 minutes, so the other six were not rerun). It ran before the final edits to the unlocated-shot rule (per shot, no time dependence), the LEFT JOIN and the docstrings; the rebuilt `team_pbp_strength` was rescored afterwards but its truncation check was not rerun.

### M18. The RAPM variants on the adopted model (ideas 27, 28; 2026-12-07)

`all columns+rapm_box C=0.01` and `all columns+rapm_luck C=0.01`, registered in
`win_model.CANDIDATES` before scoring: each variant's two columns added to the adopted model's
135 inputs at its C. Scored on a copy of the live warehouse taken 2026-12-07 11:04 (with the §M17
rebuilds). `win_model --compare NAME --against NAME`.

| Candidate | Against | 2012-2018 | 2019-2025 | Rule |
|---|---|---|---|---|
| `all columns+rapm_box` | `all columns C=0.01` (adopted) | **−0.00099 (−0.0014 to −0.0006), 7/7** | −0.00042 (−0.0009 to +0.0001), 3/7 | no |
| `all columns+rapm_luck` | adopted | −0.00071 (−0.0011 to −0.0003), 6/7 | −0.00036 (−0.0008 to +0.0002), 4/7 | no |
| `all columns+rapm` (§M12, rerun) | adopted | −0.00086 (−0.0013 to −0.0005), 6/7 | −0.00036 (−0.0008 to +0.0001), 4/7 | no |
| `all columns+rapm_box` | `all columns+rapm` | −0.00013 (−0.0002 to −0.0000), 6/7 | −0.00006 (−0.0002 to +0.0001), 5/7 | no |
| `all columns+rapm_luck` | `all columns+rapm` | +0.00015 (2/7) | −0.00000 (5/7) | no |

**Reading.** Neither variant is adoptable. Each repeats plain RAPM's pattern on the adopted
model: better on 2012-2018, not confirmed on 2019-2025. The box prior is the best of the three
on 2012-2018, by 0.00013 over plain RAPM, which 2019-2025 does not confirm. These backtests also
read who appeared (§M14), and the variants' tables are not in the daily update, so adopting one
would have needed both an injury-report rescoring and a daily build.

## Rules every test keeps

Candidates registered before scoring (`win_model.CANDIDATES`, `prop_model.*_CANDIDATES`); chosen
on 2012-2018, confirmed on 2019-2025; new gold tables get a `TableBuild`, a contract and a
`truncation_check` builder; game-day fetches are stamped and registered in
`as_of.GAME_DAY_SOURCES`; prices stay benchmarks (15 and 190 need your decision).

### M19. The tracking batch (ideas 5, 138, 139; 2026-12-07)

**Data.** `src.nba.load_tracking` rebuilds `bronze.nba_player_tracking` from the saved tracking box
scores: 363,957 player-games, 2013-14 on, no duplicates, every played box-score line to 2025-26
covered with the same assists (98.5% of 2026-27). The box score has no potential assists, drives or
contested rebounds, so idea 138 is tested with passing numbers and 139 without the contested share.
Two source problems: about 60 games (2013-14 to 2023-24) are recorded as all zeros, and rebound
chances per 36 move from 13.6 (2013-14) to 9.8 (2025-26), where 755 games from mid-November to late
March sit far below the rest. `gold.player_tracking_features` therefore measures each player against
that game's own total. That removes the level change but not all of the fault: in the affected months
bigs' rebound-chance index averaged 1.56 against 1.63 in 2024-25 and 2026-27, and guards' 0.70 against
0.65. 2025-26 is a confirmation season and carries that distortion. It passes `truncation_check` at the eight default cutoffs, and every column
that does not use who appeared is also unchanged on the first game day after each.

**Candidates** (`prop_model --tracking-batch`, `TRACKING_BATCH_CANDIDATES`, 6, registered before
scoring): the group on each market's adopted model, dispersion unchanged. CRPS difference of the best
challenger against the adopted model (negative is better; 95% interval; seasons improved):

| Market | Best challenger | 2012-2018 | 2019-2025 | Rule |
|---|---|---|---|---|
| Points | `tracking` | +0.00000 (−0.00090 to +0.00084; 3/7) | −0.00051 (−0.00114 to +0.00008; 4/7) | no |
| Rebounds | `tracking` | +0.00014 (−0.00023 to +0.00051; 4/7) | −0.00050 (−0.00079 to −0.00021; 7/7) | no |
| Assists | `trk_playmaking` | −0.00021 (−0.00052 to +0.00013; 5/7) | −0.00043 (−0.00070 to −0.00017; 7/7) | no |
| PRA | `tracking` | +0.00075 (−0.00035 to +0.00192; 2/7) | +0.00166 (+0.00072 to +0.00258; 1/7) | no, worse |

Rebounds' own group (`trk_rebounding`) was also no better than the adopted model on 2012-2018.
**Nothing meets the rule; nothing adopted.** Rebounds and assists improve in every season of
2019-2025, but by 0.03-0.05% of CRPS. The choice seasons have little to work with: tracking starts in
2013-14, so 2012 and 2013 train on no tracking values (their differences come from the two columns
that need none, `trk_mates_efg` and `trk_exp_game_reb`), and 2014 trains on one tracked season. The
protocol was fixed before scoring and is not changed after it.
