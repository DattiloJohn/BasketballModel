# Data Quality Scorecard: NBA warehouse (`data/warehouse.duckdb`)

> **Status, 2026-11-03 evening:** findings #1-#4, #7 and #11 are fixed and the warehouse rebuilt
> (README §7, "Data-quality audit"). #8 and #9 needed no change: the matchers already handle the
> name variants, and the close rules drop the extreme prices. #5, #6 and #10 can't be fixed in the
> data: missed predictions can't be made after the fact, the rebound percentages are missing at
> the source, and 2026-27 odds need a paid pull. They are listed in README §9.

**Assessed by:** Claude (data-quality-audit skill), for John
**Date:** 2026-11-03 (warehouse as of the 22:45 UTC daily update)
**Table / dataset:** all 56 tables and 4 views in bronze, silver, gold, platinum and meta
**Pipeline / source:** stats.nba.com (`nba_api`), ESPN injury feed, The Odds API; daily update + hourly predictions (launchd)
**Assessment scope:** full tables, read-only. Nothing was changed.

---

## Quality Dimension Scores

| Dimension | Weight | Score (0–10) | Weighted | Key Issues |
|---|---|---|---|---|
| Completeness | 20% | 7.0 | 1.40 | 3 finished games missing from `silver.games`; `experience_years` null for every undrafted player (14%) |
| Accuracy | 20% | 7.5 | 1.50 | Box scores captured mid-game stored as final in bronze; Booker's 34-minute game recorded as 0 minutes in the advanced log |
| Consistency | 20% | 8.0 | 1.60 | Box-score and advanced-log minutes disagree on 53 player-games; prop tables built against an older player spine |
| Timeliness | 15% | 6.0 | 0.90 | 5 stale tables (prop/player chain); the 3 missing games have been stuck since Oct 31 / Nov 1 |
| Uniqueness | 15% | 9.5 | 1.43 | Every contract key unique with no NULL parts; only same-name players |
| Validity | 10% | 8.5 | 0.85 | `draft_number` 0 vs NULL for undrafted players; name spelling variants |
| **Overall** | **100%** | | **7.7 /10** | |

**Overall verdict:** CONDITIONAL. The score is above the 7.0 pass line, but finding #1 is critical: Elo and the
rolling features for six teams are missing a game, so tonight's predictions for those teams use stale
state.

---

## Critical Findings (must fix before production use)

| # | Dimension | Finding | Rows affected | Impact |
|---|---|---|---|---|
| 1 | Completeness / Accuracy | Three finished games are in no game table: CHA–PHI 2026-10-31 (`0022600148`), ORL–BOS 2026-11-01 (`0022600154`), IND–BKN 2026-11-01 (`0022600155`). Bronze holds box scores fetched **mid-game** (120 minutes, `wl` NULL, scores 49–49, 60–50, 40–43; fetched 1–2 h after tip). The fetch is insert-only by key, so the final box score never replaced them. `silver.games` keeps only `wl IS NOT NULL` rows and `silver.upcoming_games` drops schedule-final games, so they fall into neither. The advanced logs for the same games are final (e.g. Maxey 37.9 min advanced vs 17 box). The `no_ties` and minutes gates failed for this on 2026-10-26 but pass now, because they only look at rows with a result. | 3 games, 6 team rows, 59 player rows | Elo, form, availability, standings and player features for PHI, CHA, BOS, ORL, IND, BKN miss one game; the games will never be scored. No gate reports it. |

## High Severity (fix within 5 business days)

| # | Dimension | Finding | Rows affected | Impact |
|---|---|---|---|---|
| 2 | Accuracy / Consistency | Devin Booker, PHX at OKC 2026-10-26 (`0022600124`): box score 34 min, 3 pts; advanced log 0.0 min, 1 possession. `player_game_features` uses `coalesce(advanced.min, box.min) > 0`, so the appearance is dropped. The box score is the right one (PHX minutes sum to 242 with him, 208 without). The "every appearance present" gate uses the same rule, so it cannot catch this. | 1 player-game | Booker's rolling minutes and stats, his prop features and PHX's availability for that game are wrong. |
| 3 | Timeliness | `--check` reports 5 stale tables: `silver.odds_api_player_prop_players`, `silver.odds_api_player_prop_book_lines`, `platinum.player_prop_lines` (built 2026-11-02, before today's `silver.games`), `gold.player_bayes_rates` (built 14:34, before `gold.player_game_features` at 17:47) and `platinum.player_game_features` (joined the stale Bayes rates). `gold.player_bayes_rates` has 6 rows for 2026 games that the current player spine no longer has. | 5 tables | Prop notebooks and prop predictions read Bayes rates from an older spine. |

## Medium / Low (document and monitor)

| # | Severity | Dimension | Finding | Notes |
|---|---|---|---|---|
| 4 | MEDIUM | Completeness | `experience_years` is NULL in 14.4% of `player_game_features` rows (11% in 2010, 18% since 2019): exactly the rows where `draft_year` is NULL, i.e. every undrafted player, however long their career. | README §9.7 mentions only nine player-seasons with no bio row. A model input with a systematic, non-random gap. |
| 5 | LOW | Completeness | 75 of the 2026-27 played games (Oct 20–31) have no saved prediction in `meta.game_predictions`; Oct 31 has 2 of 7. | Logging began around Oct 31 (launchd); known startup gap. |
| 6 | LOW | Completeness | `bronze.nba_team_advanced` `oreb_pct` / `dreb_pct` / `reb_pct` NULL in 15–28% of rows for 2010–2016, 0% from 2017. | No downstream reader; source gap. |
| 7 | LOW | Validity | `bronze.nba_player_bio.draft_number` is 0 for 19 undrafted rows but NULL for 1,929 others. Walker Russell (2011) has draft 1982 #78, apparently his father's record. | Encoding inconsistency. |
| 8 | LOW | Consistency | Four names belong to two players each (Chris Johnson, Chris Wright, Mike James, Tony Mitchell); four players have two spellings (Bogdanović, Vukčević, Terrence Shannon Jr., Brandon Boston Jr.). | Risk for name-matched sources (ESPN injuries, prop players). No mismatch found in the current injury report. |
| 9 | LOW | Accuracy | 454 moneyline prices beyond ±20,000 (up to 10,000,000 at Caesars), 452 of them in-play and 2 pre-tip (Caesars, 25,000). | In-play rows are kept by design; the close rules drop outliers. No closing price is outside 1.00–1.12 overround. |
| 10 | LOW | Timeliness | Moneyline and prop odds end 2026-06-13: no 2026-27 odds. | Known (README §9.5). |
| 11 | LOW | Documentation | README §3 lists `meta.prop_model_runs`, `meta.prop_model_run_predictions`, `meta.player_prop_predictions`, which are not in the warehouse; `meta.*` tables have no contracts, so `--validate` does not cover them. | Documentation drift. |

**Checked and expected (not findings):** 322 zero-minute appearances are excluded from player features (an
appearance needs minutes); `min_rank_on_team` / `usage_rank_on_team` are NULL outside the available
rotation by definition; 3,847 prop lines (1.6%) are for players who did not appear, and `actual` is NULL for
exactly those rows; 12.6% of (season, player, team) have no bio row for that team (bio has one team per
season; only 9 player-seasons have none); rolling features are NULL at season start; 180 games dated
outside Jul–Jun of their season are the 2020 bubble and the July 2021 Finals; `fetched_at` is NULL on the
rows from before stamping began; 7 unmatched injury-report players (README §9.1); the 3 NBA Cup finals
have no close (README §9.6).

---

## Checks Performed

| Check | Method | Result | Details |
|---|---|---|---|
| Built-in contracts | `warehouse --validate` | PASS | Every documented table exists, binds and has a unique grain |
| Built-in freshness | `warehouse --check` | FAIL | 5 stale tables (finding #3) |
| Null audit | SQL version of `null_counter.py`, every column of 56 tables | FAIL | Finding #1 (missing rows), #4; the rest expected |
| Duplicate detection | NULLs in contract keys, full-row duplicates in `meta.*`, natural keys, team twice on a date, same matchup twice | PASS | 0 key nulls, 0 duplicates; same-name players only |
| Referential integrity | 64 child→parent anti-joins across all layers, both directions for the game spine | FAIL | 7 relationships with orphans (#1, #2, #3, the bio and prop rows above) |
| Value ranges / cross-field | 49 rules: scores, box-score arithmetic, Elo, probabilities, odds, timing of saved predictions | FAIL | 6 rules fail; 3 are real findings (#7, #9), 3 were rule artifacts or expected |
| Cross-table reconciliation | team points = sum of player points, scores = team rows, mirrored opponent stats, saved labels = results | PASS | 0 mismatches on 20,601 games |
| Leakage guards | allowlists vs labels, prediction timestamps vs tip-off and inputs | PASS | No label in either allowlist; no prediction at or after tip-off; no input stamped after its prediction |
| Freshness | latest record per source vs today | FAIL | Game data current through 2026-11-02 except the 3 stuck games; injuries and predictions from today |

---

## Sign-off

**Approved for use in:** historical modeling and backtests (2011-2025 are clean). Game-day predictions only
after #1 is fixed; prop work after #3 is rebuilt.

**Approver:** John
**Review date:** after the next daily update that fetches during live games

**Action items:**

| Action | Owner | Due date | Status |
|---|---|---|---|
| Replace bronze game-log rows whose game is final on the schedule but has no result (#1), and add a gate: every schedule-final game is in `silver.games` or reported | John | | Open |
| Decide which minutes win when the box score and advanced log disagree (#2) | John | | Open |
| Rebuild the stale player/prop chain (#3) | John | | Open |
| Decide how undrafted players' experience should be filled (#4) | John | | Open |
