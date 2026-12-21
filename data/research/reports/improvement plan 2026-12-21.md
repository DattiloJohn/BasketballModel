# Improvement plan: database, data sources, models (2026-12-21)

**Written before the 2026-12-21 switch to `all columns C=0.001`:** "the adopted model" below means
`all columns C=0.01` unless stated, and its figures have not been re-measured for `C=0.001`.

Written as a plan only: writing it changed no code, model or warehouse table and spent no credits
(P1 was done afterwards). `§M`
references are sections of the 200-ideas report.

## Bottom line

1. **Start capturing what cannot be recreated later:** projected lineups, the official injury report
   each game day, and shadow predictions from the challenger models.
2. **The warehouse is sound; its automation has gaps.** `--validate` passes. Play-by-play, stints and
   the official injury reports are loaded by hand and have fallen behind.
3. **The adopted model is under-regularised.** `all columns C=0.001` meets the adoption rule against
   it on both season sets, and ties the "adoptable" margin model, so the margin target adds little.
4. **The likely gains are in game-day information** (who starts, who plays, how long), not in more
   box-score columns or new model families.

## Where things stand (measured)

| Fact | Figure | Source |
|---|---|---|
| Live 2026-27, adopted model, last pre-tip prediction | Brier 0.22175 vs Elo 0.23125, 339 games | `meta.game_predictions`, 12-21 |
| Live vs close | only 68 paired games (odds end 11-09): too few to conclude | same |
| Gap to the close, 2020-2025 | +0.0033 Brier (only +0.0002 in 2025-26); 39% from each team's first 20 games, 20% from games 73-82 | 200-ideas report §M2 |
| Most that perfect team strength could add | 0.0027 Brier | §M5 |
| Adoption rule's chance of detecting a true −0.0005 gain | about 9% (roster-sized change) | §M1 |
| Backtest flattery from using who appeared | +0.0008 Brier for the adopted model; with the report 24 h early, +0.0040 | §M14 |
| Live Brier by how early the prediction was made (same 336 games, lead times within 5 minutes) | 0.22165 at 15 min, 0.22184 at 1 h, 0.22054 at 3 h, 0.22104 at 6 h: flat. Too few games to overturn the backtest, but no support for it yet | `meta.game_predictions`, 12-21 |
| Prop minutes, if known in advance | CRPS about 12% lower for points, 10% rebounds, 6% assists | README §7 |
| `silver.stints` | through 12-08; 85 games of 2026-27 missing | 12-21 query |
| Official injury reports | through 12-03 (18 days behind) | 12-21 query |
| Stale tables | 9, all traced to hand-loaded inputs | `warehouse --check` |

`platinum.game_features` and `platinum.player_game_features` are among the nine. They are flagged
because of RAPM, play-by-play, officials and tracking columns that the adopted models do not use, so
today's live predictions are not affected.

**Run today** (`win_model --compare`, on a copy of the warehouse; difference is first minus second,
negative is better for the first):

| Comparison | 2012-2018 | 2019-2025 |
|---|---|---|
| `all columns C=0.001` − `all columns C=0.01` (adopted) | −0.00256 (−0.00349 to −0.00165), 7/7 | −0.00083 (−0.00122 to −0.00041), 6/7 |
| `all columns C=0.01 margin ridge alpha=1000` − `all columns C=0.001` | +0.00023 (−0.00048 to +0.00091) | −0.00004 (−0.00077 to +0.00069) |
| `availability+rapm C=0.01` − `all columns C=0.001` | −0.00173 (−0.00270 to −0.00073), 7/7 | +0.00105 (−0.00001 to +0.00213), 2/7 |

## The constraint: late-starting sources

Injury reports start in 2020-21, odds in 2020, props in May 2023 and the lineup files in October
2023. The current protocol chooses on 2012-2018, so **it cannot adopt anything built on them.**

Proposed rules (your decision, to be fixed before any such candidate is scored):

- **Official injury report:** fit walk-forward as now and put the report's availability in at
  prediction time, as `analysis.injury_rescoring` does. Choose on 2021-22 to 2023-24. Adopt only if
  2024-25 and 2025-26 on their own improve with a day-bootstrap interval that excludes 0.
- **Projected lineups:** no history of projections exists, so judge them only going forward, from the
  first stamped snapshot.
- **Anything built on prop lines:** they start in May 2023, too late for either rule above; fix a
  shorter one before use.
- Limit: scaling §M1, the standard error over two confirmation seasons is about 0.0008 for a
  roster-sized change, so only gains near 0.0016 or more will show (estimate). Those seasons have
  also been examined before.

**Starters are the exception.** `bronze.nba_rotation` gives who was in at tip-off back to 2010-11,
so a starter input can be tested under the normal protocol, on the same "known at tip-off" footing
as who appeared (and flattered in the same way against a live `Expected` lineup).

## Do first (each day of delay loses data)

| # | Action | Files | Size | Done when |
|---|---|---|---|---|
| 1 | Fetch NBA.com's daily lineups with `fetched_at`; register in `as_of.GAME_DAY_SOURCES` | new `src/nba/fetch_lineups.py`, `as_of.py`, `daily_update.py`, `game_day_jobs.py`, tests | M | every game has an Expected snapshot before tip-off |
| 2 | Fetch, parse and load today's official injury report incrementally | `fetch_injury_reports.py`, `load_injury_reports.py`, `game_day_jobs.py` | M | latest report in bronze is under an hour old at each logged prediction |
| 3 | Shadow-log the margin model (idea 111); `C=0.001` is now adopted | `game_day_jobs.py` (`LOGGED_MODELS`) | S | it appears in `meta.game_predictions` for every game |

Sizes: S is one module, M a few modules with tests, L a new source from end to end.

The lineup file was checked today: it responds, marks each lineup `Expected` or `Confirmed`, and
gives NBA player ids, roster status and a timestamp. Past files keep only the final state, so
projection history exists only from the day we start saving it.

The shadow log is a sanity check, not a verdict: 806 games remain, and the standard error of a
paired difference on that many is about 0.0013 (estimate).

## 1. Database

| # | Change | Why | Files | Size | Done when | Stop if |
|---|---|---|---|---|---|---|
| D1 | A separate morning job for incremental `fetch_game_detail`, `load_game_detail` (the README keeps it outside the game-day window) and `team_rapm` | stints and RAPM freeze; needed before any RAPM model goes live | `game_day_jobs.py`, tests | M | each morning `silver.stints` and `gold.team_rapm` reach yesterday | it cannot finish before the 14:30 update |
| D2 | Make `--check` separate "hand-built, nothing live reads it" from real staleness, or build those tables daily | permanent STALE flags on `platinum.game_features` hide real ones | `warehouse_meta.py` or `warehouse.py` (an edit to the latter marks every gold table stale) | S | a healthy day reports 0 unexplained stale tables | |
| D3 | `bronze.nba_injury_reports.game_date`: VARCHAR `MM/DD/YYYY` to DATE | `max()` returns 12/31/2025 for an archive that runs to 2026-12-03 | `load_injury_reports.py`, `research/injury_features.py` | S | typed column, rescoring output unchanged | |
| D4 | Correct README §3: `bronze.nba_team_rosters` is loaded | documentation drift | `README.md` | S | | |
| D5 | Pull the live season's moneylines on a fixed day each week (spends credits) | the close benchmark stops at 11-09 | none (run by hand) | S | close coverage within a week of today; about 9,400 credits for the 39 game days since, then about 1,700 a week at the current hourly pull (240 a game day) | |

Low priority: logged-prediction runs have failed on the DuckDB file lock. Not worth doing: indexes,
key constraints (contracts already check the keys), or splitting the database (3.5 GB used).

## 2. Data sources

### Already held, not used

| Source | History | Serves | Judgement |
|---|---|---|---|
| Official injury reports | 2020-21 on; every 15 minutes since 2025-12-22 | moneyline, props | **Highest.** The backtest ladder puts no report at +0.0060 Brier against who appeared, and a report 24 h early at +0.0040 |
| Starters from the rotation data | 2010-11 on | props minutes, moneyline | **High.** Testable now |
| Team rosters | 2010-11 on | players out since opening night (README §9.1) | **Medium.** A known blind spot |
| Basketball-Reference, college, combine | 2010 on | rookie priors | Low until the items above are done |
| Hustle and matchup box scores (pulled, not loaded) | 2016/2017 on | props | Do not load until a candidate needs them |

**Official report against ESPN (run this first, it needs nothing new).** The model uses ESPN's feed
live. ESPN snapshots start 10-26 and official reports are held to 12-03. For each player-game in
that overlap, score both sources' "will he play" against who appeared, at the same hour. Player
level gives far more sample than game results. Switch, or merge the two, only if the official
report is better.

### Found, not built

| Source | History | Cost | Judgement |
|---|---|---|---|
| NBA.com daily lineups | final state from Oct 2023; projections from now | free | **Build now** (action 1) |
| Referee assignments, posted about 9 am ET | none on the page | free | Skip: the crew features did not help in the backtest (§M13) |
| ESPN depth charts | none | free | Skip: the lineup file covers most of it |

### New

| Source | What it gives | Cost and caveats | Judgement |
|---|---|---|---|
| Historical lines scraped from sportsbookreview.com, 2011-2021 ([repository](https://github.com/flancast90/sportsbookreview-scraper)) | a market benchmark on the choice seasons, which have none | free; the code is MIT-licensed, the data's source terms were not checked, and the data folder was not opened | **Worth a look.** Check terms, then verify against Odds API closes on the overlap. A benchmark, so no direct Brier gain |
| Spreads and totals, [The Odds API](https://the-odds-api.com/historical-odds-data/) | benchmarks for a margin model; the books' game script | paid; one snapshot per tip-off slot: 51,260 credits for 2023-25, 48,800 for 2020-22, 5,320 for 2026-27 so far | Defer unless you allow prices as inputs |
| [DARKO](https://www.darko.app/about) ratings, 1996-97 on | a yardstick for our player ratings | some CSV downloads; no terms stated; the page does not say past values use only earlier data | Yardstick only, never an input until that is confirmed |
| Preseason win totals ([Basketball-Reference](https://www.basketball-reference.com/leagues/NBA_2026_preseason_odds.html)) | a team prior for early games | older seasons' pages not confirmed; it is a price | Your decision (rule: prices are never inputs) |
| Live prop lines | edges on upcoming games | credits; current-odds cost not checked | Only with the under test (P5) |
| Kalshi, Polymarket | another market benchmark | NBA game coverage not verified | Skip |

[NBA.com's terms](https://www.nba.com/terms) limit the use of its statistics to private,
non-commercial or news purposes. Keep that in mind before sharing anything built on them.

## 3. Models

Register every candidate in `win_model.CANDIDATES` or `prop_model` before scoring it (README §4).

| # | Change | Evidence | Done when | Stop if |
|---|---|---|---|---|
| P1 | **Done 2026-12-21:** `all columns C=0.001` adopted; `C=0.01` stays logged as its shadow | meets the adoption rule against the adopted model on both sets (table above); ties the margin model; same model type. Caveats: the adopted model itself failed the rule; against `availability C=0.1` this one is only −0.00025 on 2012-2018 (not significant), though −0.00234 on 2019-2025 (7/7); it is the best of a widened grid of `C` values; its 2019-2025 result was already seen on 11-04, when you adopted and then reverted it, so today's run is not fresh confirmation | `ADOPTED_MODEL` set, run recorded | shadow log clearly worse |
| P2 | Register RAPM on the better-shrunk forms: `all columns+rapm C=0.001`, and margin ridge on `availability+rapm` (live use needs D1) | plain and box-prior RAPM met the family rule on both sets against `availability C=0.1`. On the adopted model, `all columns+rapm C=0.01` was not confirmed (−0.00086 / −0.00036, the second interval crossing 0). These two combinations are unscored | scored under the normal protocol | neither beats P1's choice on both sets |
| P3 | Starter flag and a starter-aware minutes forecast for props (ideas 122, 135) | minutes are the largest prop error | meets the rule on a registered market | under 0.1% CRPS on 2012-2018 |
| P4 | Re-test rebounds bagging (173) against **today's** rebounds model | it was adoptable (−0.00057 / −0.00033) before the minutes spread and zero-inflation were adopted | meets the rule again | it does not |
| P5 | Pre-register the **under** test: edge 0.10, median price; rebounds with `lightgbm poisson all+pos+engineered binned minutes-spread zero-inflated`, assists with `lightgbm poisson all+pos+engineered binned`; only games after the registration date (not those already pulled, to 11-10) | a lead only: the best row of many read after the fact, and found with earlier models. About 26,000 credits for both closes (estimate). One season probably cannot settle an edge of this size | one scored season | do not change the setting mid-season |
| P6 | Early season: roster-adjusted Elo carry-over (77) and a current-roster preseason prior (85) | the first 20 games hold 39% of the gap | meets the rule | no gain on 2012-2018 |
| P7 | Late season and absences: shutdown and seed-locked rest (58, 59), players out since opening night (33) | games 73-82 hold 20% of the gap | meets the rule | no gain on 2012-2018 |
| P8 | Better use of the official report (historical split), then projected lineups (forward only) | §M14: timing matters about as much as model choice | the rules above | it fails them |

P6 and P7 use functions already written in `src/research/` and add few inputs, which the adoption
rule detects far better than a wide family (§M1).

**Not proposed:** scoring the rest of the 100-odd built ideas (too many tests for this much power),
new model families (ten tied), another PyMC round, or more box-score roll-ups.

## Order

1. Actions 1-3 and the official-against-ESPN check.
2. D1-D4 (P1 is done).
3. P3, P4, P6 (no new data).
4. P2, P7, P5.
5. P8 and the paid or external sources, once the late-source protocol is fixed.

## Your decisions

1. ~~Which model to adopt (P1).~~ Decided 2026-12-21: `C=0.001`.
2. The late-source protocol.
3. Odds API credits (D5, P5, spreads and totals).
4. Whether any price may be an input (preseason totals, spreads).
