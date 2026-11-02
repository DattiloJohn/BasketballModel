# NBA — Architecture

Predicts **NBA home-team win probability** before tip-off (2011-12 onward, about 20,500 games).
Models are judged by **Brier score** under season-by-season walk-forward validation, and chosen
on early seasons then confirmed on later ones, the protocol of BaseballModel.

It is built on BaseballModel's structure: a layered DuckDB warehouse that is the single source of
truth, thin loaders that bring external data into `bronze` once, and every later step derived
inside the database. This document is the only documentation; each module is described by its
row in §2 and its tables in §3.

**Status (2026-10-26):** every layer is built. The adopted model (`availability C=0.1`, an
Elo-anchored logistic regression with tonight's player availability) beat Elo alone and the
earlier compact model in 7/7 selection seasons and 7/7 confirmation seasons (§7), and predicts
upcoming games with `python -m src.modeling.predict`, using ESPN's injury report for who is out.
It does not beat the closing line (§7, the betting backtest).

## 1. Data flow

```
stats.nba.com (via nba_api)
  leaguegamelog ──── src/nba/fetch_game_logs.py ──► bronze.nba_team_game_log, bronze.nba_player_game_log
  scheduleleaguev2 ─ src/nba/fetch_schedule.py ───► bronze.nba_schedule
        │  src/warehouse/warehouse.py --layers silver
        ▼
silver.games            one row per played game: home and away side by side
silver.team_game        one row per team per played game: own and opponent box score
silver.upcoming_games   the schedule's games not played yet
        │  src/features/team_strength.py, src/features/team_form.py
        ▼
gold.team_strength      Elo before each game (played and upcoming)
gold.team_form          each team's form entering each game (played and upcoming)
gold.team_availability  the strength of each team's available and missing rotation players
                        (src/features/player_availability.py); for upcoming games, who is out comes
                        from the injury report:
ESPN injuries feed ── src/espn/fetch_injuries.py ──► bronze.espn_injury_reports (snapshots)
                   └─ src/espn/injury_report.py  ──► silver.injury_report, silver.injury_absences
gold.team_schedule, gold.team_strength_variants, gold.team_standings, gold.team_style,
gold.team_roster_detail, gold.game_context
                        the research report's 12 feature families (tested; none adopted, §7);
                        team_style and team_roster_detail read the season-wide advanced logs:
TeamGameLogs / PlayerGameLogs / LeagueDashPlayerBioStats ── src/nba/fetch_advanced_logs.py ──►
                        bronze.nba_team_advanced, _misc, _scoring, bronze.nba_player_advanced,
                        bronze.nba_player_bio
        │  src/warehouse/warehouse.py --layers platinum
        ▼
platinum.game_features  one row per game: identifiers, Elo, home/away form and differences
platinum.training_set   played games with the label (view)
platinum.inference_set  upcoming games (view)
        │  src/modeling/win_model.py (choose, confirm, record), src/modeling/predict.py
        ▼
meta.model_runs …       saved walk-forward runs;  meta.game_predictions  saved predictions

The Odds API (historical moneylines, 2023-24 to 2025-26)
  src/odds/odds_api_pull.py  ──► data/raw/odds_api/nba_h2h_moneyline_2023_2025.jsonl (spends credits)
  src/odds/odds_api_load.py  ──► bronze.odds_api_snapshots, silver.odds_api_events,
                                 silver.odds_api_h2h_prices
  src/odds/odds_api_match.py ──► silver.odds_api_event_games   (event -> game_id, by bronze.nba_schedule)
  src/odds/odds_api_close.py ──► silver.odds_api_close_h2h → gold.odds_api_close_by_game
                                 → platinum.game_odds   (benchmarks only, never model inputs)
```

### Build order (runbook)

| Step | Command | Builds |
|---|---|---|
| 1 | `$PY -m src.nba.fetch_game_logs --seasons 2010 … 2026` | bronze game logs (idempotent) |
| 2 | `$PY -m src.nba.fetch_schedule --seasons 2026` | `bronze.nba_schedule` (replaces that season) |
| 3 | `$PY -m src.warehouse.warehouse --layers silver` | `silver.games`, `silver.team_game`, `silver.upcoming_games` |
| 4 | `$PY -m src.features.team_strength` | `gold.team_strength` |
| 5 | `$PY -m src.features.team_form` | `gold.team_form` |
| 5a | `$PY -m src.espn.fetch_injuries`, then `$PY -m src.espn.injury_report` | `bronze.espn_injury_reports` (a new snapshot), `silver.injury_report`, `silver.injury_absences` |
| 5b | `$PY -m src.features.player_availability` | `gold.team_availability` |
| 6 | `$PY -m src.warehouse.warehouse --layers platinum` | `platinum.game_features`, the allowlist and the views |
| 5c | `$PY -m src.features.schedule_context`, `strength_variants`, `standings`, `team_style`, `roster_detail`, then `game_context` | the family tables (after `fetch_advanced_logs` for style and roster) |
| 7 | `$PY -m src.warehouse.warehouse --check` and `--validate` | read-only checks |

The odds, after a pull (and after step 2 for every season the pull covers, since matching reads
the schedule): `$PY -m src.nba.fetch_schedule --seasons 2023 2024 2025 2026`, then
`$PY -m src.odds.odds_api_load`, `$PY -m src.odds.odds_api_match` and
`$PY -m src.odds.odds_api_close`. None spends credits; the load rebuilds its tables from the file
(about 15 seconds).

Each build takes about a second; quality gates run on every build and a failure stops it. Build
into a copy first when changing a builder: `NBA_WAREHOUSE=/path/copy.duckdb`.

### Daily update

Steps 1 (`--seasons 2026`), 2, 3, 4, 5, 5a, 5b and 6 in order, then
`$PY -m src.modeling.predict`. The game logs only add new games; the schedule is replaced, so
results, postponements and playoff games appear as they happen. `--check` names anything stale
with the command that rebuilds it, and lists each game-day source's latest update time (UTC).

### Update times (2026-10-31, `as_of.py`)

Every fetch that can run on a game day stamps the rows it writes with `fetched_at` (UTC): the
game logs, the advanced logs, the player bio, the schedule and (as before) the ESPN injury
report; the odds snapshots carry `snapshot_ts`. Rows fetched before 2026-10-31 have no stamp and
are counted as legacy. `meta.ingest_log.loaded_at` and `meta.build_state.built_at` are now UTC
(the older local times were converted). Each saved prediction records when it was made, the
game's tip-off, the injury snapshot it used and the latest input time it could have read, so the
betting dashboard can bet, at X hours before tip-off, the latest prediction logged that early.
Run `$PY -m src.modeling.predict --refresh-injuries` at the hours you want logged; every run is
kept. `$PY -m src.warehouse.game_day_jobs --install` schedules it on this Mac (launchd, local
time) for the 3 PM to 11 PM game window: `caffeinate` from 14:25 (a laptop on power does not
sleep; a closed lid still sleeps it), the daily update at 14:30, then every half hour (:15 and
:45) from 15:15 to 22:45 a new injury report and the adopted, lineup-14 and every-column predictions for the next two dates with
games (about two minutes a run). Tip-offs fall on :00 and :30, so each hour from 6 to 1 before
tip-off has a prediction made before it, and the last one is 13-15 minutes before tip-off;
games that tip off before 3 PM (weekend afternoons) get their last prediction the evening
before. To wake a sleeping laptop for the window: `sudo pmset repeat wakeorpoweron MTWRFSU
14:20:00` (one repeating wake time is allowed; `sudo pmset repeat cancel` removes it). A sleeping Mac runs a missed job on waking; logs are in `data/logs/`.

### Freshness semantics (`warehouse_meta.py`)

Copied unchanged from BaseballModel. Every table a builder writes is recorded in
`meta.build_state` with its source files' fingerprint, its upstream tables and its rebuild
command. A table is **stale** when its code changed since it was built or an upstream was
rebuilt later. Bronze tables are raw data, so editing a loader does not make them stale.
The game-log loader records a build only when it inserted rows, so a no-op top-up keeps
downstream fresh.

## 2. Modules

### Foundations (`src/core/`)

| Module | Role |
|---|---|
| `config.py` | Paths (from the repo root) and runtime limits from `NBA_N_JOBS`, `NBA_DUCKDB_THREADS`, `NBA_WAREHOUSE`; `get_logger`. |
| `sql_helpers.py` | `SqlText`, `QualifiedTableName`, quoting, `table_exists`, `fetch_count`, `count_rows`. |
| `duckdb_queries.py` | `query_row`, `qualified_table_exists`. |
| `http_client.py` | `RetryPolicy` and `with_retries`, used by every downloader. |
| `arenas.py` | Hand-built arena table: each team's arena by season (Golden State 2019, the Clippers 2024, Detroit 2017, the Nets 2012), coordinates, time zone, altitude; the neutral venues; conferences and divisions; `miles_between`. |
| `frames.py` | `records`: DataFrame rows as typed dicts for the builders that walk games one by one. |

### Warehouse (`src/warehouse/`)

| Module | Role |
|---|---|
| `warehouse.py` | `connect`, `bootstrap` (schemas, macros `safe_div`, `american_to_prob`, `american_to_decimal`, `possessions`); the silver builds (`silver_games_select`, `silver_team_game_select`, `silver_upcoming_games_select` and their gates); the game spine shared by the gold builders (`game_spine_sql`, `load_game_spine`: played games then upcoming ones); the platinum build (`game_features_select`, `feature_columns` — the allowlist by provenance — and `create_serving_views`); table contracts and the CLI (`--layers`, `--auto`, `--list`, `--check`, `--validate`). |
| `game_day_jobs.py` | Schedules the game day on this Mac with launchd (`--install`, `--status`, `--remove`): `com.nba.stay-awake` (`caffeinate -i -s` from 14:25 to 23:15), `com.nba.daily-update` at 14:30 and `com.nba.log-predictions` every half hour (:15, :45) from 15:15 to 22:45 (`predict --refresh-injuries --days 2 --model` the three logged models, `LOGGED_MODELS`); output to `data/logs/<label>.log`. |
| `daily_update.py` | The README §1 daily update as one call (`run_daily_update`, CLI `python -m src.warehouse.daily_update [--skip-fetch]`): the game-log, schedule, advanced-log and ESPN injury fetches, then silver, every gold builder in order, platinum, the odds match and close (they read the refreshed schedule; no credits) and `--check`, each an existing module's `main`; stops at the first failing step and reports a table of step, status and seconds. Each fetch step declares the bronze tables it writes (`fetched_tables`), which must be timed sources in `as_of`. |
| `warehouse_meta.py` | `meta` schema: build provenance (`TableBuild`, `record_build`, `materialize_table`), freshness, ingest log, data-quality rules; the fetch stamp (`FETCHED_AT`, `add_fetched_at`, `utc_now`) and `to_utc_column` (a naive local time column to UTC in place). |
| `as_of.py` | When each game-day input was updated. `GAME_DAY_SOURCES` registers every table that can change on a game day with its time column (`fetched_at`, `snapshot_ts`, `predicted_at`, `loaded_at`); `timing_issues` (part of `--validate`) flags a missing or non-`TIMESTAMPTZ` time column, rows without a time that are not legacy (dated before `STAMPED_SINCE`, 2026-10-31), times in the future, predictions made at or after tip-off or before their inputs; `coverage_issues` flags a daily-update fetch that writes an unregistered table; `timing_report` (in `--check`); `latest_input_time`; `prediction_at_lead` (each game's latest prediction made at least N minutes before tip-off). |

### NBA stats API (`src/nba/`)

| Module | Role |
|---|---|
| `stats_api.py` | Fixed facts: season labels (`2024` → `"2024-25"`), season types (the play-in from 2020-21 and once in the 2019-20 bubble; the NBA Cup final, `IST`, from 2023-24), the game-id digit of each type (a log keeps only its own type's games), game-id format. |
| `fetch_game_logs.py` | Loads `leaguegamelog` (one request per season, season type and kind) into the two bronze game-log tables. Payloads are validated by Pydantic; columns are cast to declared types; extra API columns are dropped and logged; a missing one fails the load. |
| `fetch_advanced_logs.py` | Season-wide `TeamGameLogs` (Advanced, Misc, Scoring) and `PlayerGameLogs` (Advanced): one request per season, season type and measure (about 175 for 2010-2026), into `bronze.nba_team_advanced`, `_misc`, `_scoring` and `bronze.nba_player_advanced`; `LeagueDashPlayerBioStats` into `bronze.nba_player_bio` keeping only age, height, weight and draft (its season stats sum the whole season and would leak). Declared columns, keyed idempotent loads. |
| `fetch_schedule.py` | Loads `scheduleleaguev2` into `bronze.nba_schedule`: every game of a season with its status, tip-off time (UTC), teams, arena and `isNeutral`. A snapshot: loading a season replaces its rows in one transaction. |

### Odds (`src/odds/`)

| Module | Role |
|---|---|
| `odds_api_pull.py` | Pulls historical moneyline odds from The Odds API (`basketball_nba`, market `h2h`) at seven US books (DraftKings, FanDuel, BetMGM, Caesars, BetRivers, Fanatics, Hard Rock: one region, 10 credits a request), one snapshot every hour of the New York day on every game day in `silver.games` for `--seasons` (default 2023-24 to 2025-26: 631 game days, 15,144 requests, 151,440 credits; the NBA Cup finals and All-Star games are not in `silver.games`, so their days are skipped). Writes `data/raw/odds_api/nba_h2h_moneyline_2023_2025.jsonl`, one `{requested, remaining, snapshot}` record per hour. Spends credits and is run by hand with `ODDS_API_KEY` set in the terminal; `--dry-run` prints the cost. Resumable, with a credit reserve (`--reserve`, default 1,000) and a bounded number of requests in flight. Moved from BaseballModel on 2026-10-26. |
| `odds_api_load.py` | Loads the pull file into `bronze.odds_api_snapshots` (one row per instant, snapshot JSON as text), `silver.odds_api_events` (one row per event listing) and `silver.odds_api_h2h_prices` (one row per instant, listing, book and outcome; `outcome_side` home/away by the feed's names). A listing repeated in one snapshot is kept, numbered by `copy_no`. Rebuilt from the file on every run. Staging checks refuse a duplicate key, a missing or non-American price, an outcome naming neither team, a book without one home and one away outcome, or listing counts that disagree with the snapshots; nothing is published then. |
| `odds_api_match.py` | Matches each event to a `game_id` against `bronze.nba_schedule` (regular season, play-in, playoffs and the NBA Cup final): teams mapped to ids by name (`TEAM_NAME_ALIASES`: the Odds API's "Los Angeles Clippers" is the NBA's "LA Clippers") and compared as an unordered pair, the event's New York date first and one day either side second, one event per game (closest start, then the agreeing orientation, then the most listings). Roles: primary, secondary (a further event of a taken game), unplayed, unmatched (with a reason). Writes `silver.odds_api_event_games`. |
| `odds_api_close.py` | Closing moneylines (BaseballModel's rule on an hourly grid): cutoff = the scheduled tip-off; the primary event's latest snapshot before it, another event's if that is more than 90 minutes early; each book's latest row, or its last valid row within 90 minutes (`fallback`); valid = both prices American and implied probabilities summing to 1.00–1.10; usable = valid, at the game's close snapshot, within 90 minutes, and within 0.05 of the median no-vig probability of the game's books (with at least three books). Home and away by team identity, following `silver.games` for a played game (§5). `build_book_closes(connection, lead_minutes)` moves the cutoff earlier, giving each book's last price at an hour before tip-off by the same rules (the dashboard); lead 0 is the stored close. Consensus = median across usable books of the no-vig home probability and of each side's decimal odds. Writes `silver.odds_api_close_h2h`, `gold.odds_api_close_by_game` and `platinum.game_odds`. Gates: at least 99% of the covered seasons' played games have a close, one row per game and book, probabilities inside (0, 1), every usable close before the cutoff. |

### ESPN (`src/espn/`)

| Module | Role |
|---|---|
| `fetch_injuries.py` | Fetches ESPN's public NBA injuries feed (the NBA's official report refuses plain requests) into `bronze.espn_injury_reports`, one snapshot per fetch (`fetched_at`; a snapshot is stored once). Per player: ESPN's status (`Out` or `Day-To-Day`), note date, expected return date, the comment, and the designation parsed from the comment for a named game (`designation_for`: out / doubtful / questionable / probable, the one nearest a weekday mention; "did not return" and "will not return", about a game already played, give none). |
| `injury_report.py` | Matches the latest snapshot to NBA players (`normalize_name`: no accents, punctuation or suffixes; first among players whose latest appearance was for that team, then a unique name league-wide) and decides the upcoming games each entry rules a player out of: `Out` — every game before the return date (all if none); out or doubtful for a named weekday — the team's game on that weekday's occurrence nearest the note's New York date (3 days either side: the note date is ESPN's last update, so a Monday update saying "out for Sunday's game" means yesterday), if not yet played; out or doubtful with no weekday — the next game if within a day. Questionable and probable count as playing. Writes `silver.injury_report` and `silver.injury_absences`. |

### Features (`src/features/`)

| Module | Role |
|---|---|
| `team_strength.py` | `gold.team_strength`: FiveThirtyEight-style NBA Elo (K 20, home advantage 80, none at a neutral site, margin-of-victory multiplier, one-quarter reversion to 1500 between seasons). One pass in game order: values are read before each game and updated after a played one; upcoming games update nothing. `--tune` sweeps the settings on 2011-2018 only. Gates: one row per game, probabilities inside (0, 1), mean rating near 1500. |
| `team_form.py` | `gold.team_form`: SQL windows over each team's games (frames end at `1 PRECEDING`; season windows reset each season). Season-to-date games, win %, net/offensive/defensive rating, a shrunk net rating (1,000 league-average possessions added), last-10 net rating, the four factors on offence and defence, pace, last season's net rating, rest days (capped at 7), back-to-back and games in the six days before. Rates come from summed counts; possessions are the average of both teams' estimates. Gates: two rows per game, rest in range, rates inside [0, 1], season openers have no history. |
| `player_availability.py` | `gold.team_availability`: one row per team-game (played and upcoming). Who plays is the players who appeared in the game (known at tip-off, as BaseballModel's posted lineups); how good and how much come only from earlier appearances: expected minutes (previous 10 appearances) and rating (Hollinger Game Score per 36 over the previous 82 appearances, any team, shrunk toward replacement 8.0 with 500 minutes). The pool is players whose latest appearance was for this team, this season, within 30 days; the rotation is pool players expected to play 15+ minutes, and only they count as missing (a deep-bench appearance depends on garbage time, hence on the score). Columns `rotation_size`, `available_strength` and `missing_strength` (Σ expected minutes / 48 × (rating − 8.0)), `missing_minutes`, `missing_players`. For an upcoming game, the players in `silver.injury_absences` count as not appearing (everyone, if there is no report). All settings fixed in advance, not tuned. Gates: two rows per game, a rotation for 98% of played team-games (all but season openers), no upcoming team-game missing more players than the injury report names. |
| `schedule_context.py` | `gold.team_schedule` (report rows 1-19): schedule fatigue (3-in-4, 4-in-6, road-trip and home-stand game, long breaks, back-to-back with travel, overtime minutes, season end) and travel (miles, time zones, body-clock tip hour, altitude, trip cities, the team's own home edge over two earlier seasons). |
| `strength_variants.py` | `gold.team_strength_variants` (rows 22-36, 95-97, 100): Elo momentum, Marcel prior (3 seasons, 5/4/3) and blend, opponent-adjusted (SRS-style) ratings from every opponent's rating *as of that date*, strength of schedule, form and luck, home/road splits, last margin. |
| `standings.py` | `gold.team_standings` (rows 87-92): the regular-season table as of the morning of each game: conference rank, games back of 6th, games remaining, clinched, eliminated, tank mode, play-in race. |
| `team_style.py` | `gold.team_style` (rows 37-57): season-to-date advanced box (PIE, TS%, paint, fast-break, second-chance and off-turnover points, shot and assist mix) and shooting luck against the league's rates as of that date. |
| `roster_detail.py` | `gold.team_roster_detail` (rows 58-76, 99): on the availability module's rotation rows (`rotation_ctes`): star missing, top-2/top-3/starters/bench strength, on-court-net-rating strength, usage-weighted ORtg, continuity, new and rookie minutes, age, height, returning players, starters' recent minutes and back-to-back load, experience. |
| `game_context.py` | `gold.game_context` (game grain; rows 20-21, 77-86, 93-94, 98): the league's home-win rate over two earlier seasons and an Elo pass with a season-varying home advantage, pace and rebound/turnover/3-point/paint matchups, head-to-head, division/conference, both on a back-to-back, playoff series state, league scoring over 30 days. |
| `feature_sets.py` | Named input sets (`elo_only`, `compact`, `four_factors`, `availability`, `missing_only`, `full`; `base+family+…` adds families), `FAMILY_COLUMNS` (the 12 research families and `lineup14`), `RESEARCH_FAMILIES`, `ALL_COLUMNS_SET` (every column in the plan, 135 inputs), `INPUT_GROUPS` (those inputs in 18 groups), `COLUMN_DESCRIPTIONS` (meaning and source of each) and `require_pre_game_features`, which refuses any column outside `meta.feature_columns` or any identifier. `full` is every allowlisted column, so it grows as gold tables are added (the `lightgbm full` candidate was registered when the allowlist held 75 columns, about 67 of them inputs; on today's 404 inputs it scores 0.20883 on 2012-2018, ahead of Elo's 0.20942). |

### Modeling (`src/modeling/`)

| Module | Role |
|---|---|
| `run_models.py` | `walk_forward_predictions` (each test season fit on every earlier season; the last 20% of training rows is the calibration slice; gaps filled with the fit slice's medians), `logistic_builder` (standardised L2 logistic regression; calibration slice folded back in), `lightgbm_builder` (shallow, regularised LightGBM, Platt-calibrated on the slice), `score`. |
| `calibration_metrics.py` | Copied from BaseballModel: reliability tables with counts and binomial SEs, Brier decomposition, ECE/MCE, calibration slope and intercept, and `paired_brier_difference` (game-by-game comparison on identical games, bootstrap by calendar date, with the pre-registered adoption rule). |
| `win_model.py` | The pre-registered `CANDIDATES`, `ADOPTED_MODEL`, and the CLI: `--choose` (every candidate on 2012-2018), `--confirm` (the adopted model against Elo alone on 2019-2025, plus the season in progress), `--record` (saves the adopted model's full walk-forward run). |
| `model_runs.py` | Saved runs: `meta.model_runs` (code version with a digest of uncommitted changes, `input_hash`, data builds, config, environment, pooled metrics), `meta.model_run_seasons` and `meta.model_run_predictions` (every out-of-sample probability by `game_id`). `--history`. |
| `backtest.py` | BaseballModel's value-bet backtest. `out_of_sample_predictions` (each season by the adopted model fit on earlier seasons), `bettable_games` (joined to `platinum.game_odds`), `value_bets` / `bet_profits` (bet the side whose probability beats the vig-included implied probability by more than `min_edge`, flat stake, settled at the consensus decimal odds; `roi_se_pct` is the ROI's standard error), `value_bet_table` (every edge, in the band and over the full range), `bet_all_home_roi_pct`, `brier_versus_market`, and the honest test `choose_then_bet`: the band and edge chosen on season N−1 from `setting_grid` (BaseballModel's bands 0.40–0.60, 0.35–0.65, 0.30–0.70 and none × edges 0–0.10; at least 100 bets; nothing carried forward if no setting made money), applied untouched to season N. `search_winner_predictions` gives the same out-of-sample predictions for the model search's winner (`model_search.winner_builder`, refit per season on earlier seasons), and `load_bettable(..., predictions=)` bets them. `python -m src.modeling.backtest [--search-winner | --candidate NAME]`. |
| `reporting.py` | Tables and plots for the notebook: `feature_table` (each model input with its meaning and source from `feature_sets.COLUMN_DESCRIPTIONS`, and its mean, spread, range and missing share), `candidate_table` / `plot_candidates`, `plot_season_briers`, `plot_reliability`, `model_weights` / `plot_weights` (standardised coefficients), `home_advantage_table` / `plot_home_advantage`, `picks_table`; for the model search (BaseballModel's): `model_leaderboard` (test and train Brier, log loss, accuracy, AUC and the overfitting gaps), `search_summary`, `searched_models`, `plot_roc_curves` (AUC per model), `plot_calibration_curves`. |
| `model_search.py` | BaseballModel's `run_all_models` on the adopted model's 12 inputs: LDA, Logistic, XGBoost, LightGBM, CatBoost, Random Forest, Gradient Boosting, HistGradientBoosting, AdaBoost and an MLP with BaseballModel's search spaces and budgets (time-series CV on Brier), the better of sigmoid and isotonic calibration, base-rate shrinkage and the Brier-weighted XGBoost + LightGBM + CatBoost ensemble; the winner is picked on the selection slice. Trains on 2011-2018, tests on 2019-2025 (`season_split`). `reference_models` adds the adopted model fit on the same rows and Elo alone. A comparison of model families, not the model choice. Saved searches (`data/models/searches/`, by the hash of the data) let the notebook skip the search. `python -m src.modeling.model_search`. |
| `lineup_metrics.py` | `gold.team_lineup_metrics`: tonight's projected lineup (the availability rotation: who plays, with expected minutes) rated over each player's last 14 appearances before tonight, from his box scores and his teams' and opponents' totals in those games — PER (uPER, pace adjustment, league average 15), TS%, eFG%, USG%, WS/48 (Oliver's points produced, possessions and defensive rating; marginal offence/defence over marginal points per win), the NBA's net rating and PIE, AST/TO, ORB%, DRB% and the offensive four factors (projected box score or minutes-weighted) — plus the team's defensive four factors over its last 14 games. Basketball-Reference's formulas on 14-game sums; league constants from the previous season (none for 2010-11, so no PER or WS/48 there). Season-level PER, WS, WS/48, TS%, USG%, ORB% and DRB% from these formulas match Basketball-Reference to its rounding (Jokić 2016-17 to 2024-25, Draymond Green 2015-16 to 2024-25). PIE uses the NBA's published formula over whole-game totals; the NBA's per-game advanced log uses on-court totals instead (it matches ours exactly for the 76 player-games played start to finish). BPM and VORP are left out: BPM 2.0's team shooting-context baseline is not published. Family `lineup14`. Built for two window lengths (`WINDOWS`, `TABLES`): 14 games (`gold.team_lineup_metrics`) and 10 games (`gold.team_lineup10_metrics`, columns renamed by `named_for_window`), for the comparison of the two; `lineup_metrics_sql(…, window=)`, `build_lineup_metrics(connection, window)`. |
| `input_groups.py` | "Which inputs help", BaseballModel's strikeout group ablation: the model on every column (`feature_sets.ALL_COLUMNS_SET`, C = 0.01) refitted walk-forward without each of the 18 groups of `feature_sets.INPUT_GROUPS` (the adopted inputs split into Elo, team form, rest, game type and availability, then the 13 families) and grown group by group from Elo. Each set's mean season Brier on 2012-2018 and 2019-2025 and its change against the full set (positive = the group helps); `helping_groups` ranks the groups. Sets run in parallel. `python -m src.modeling.input_groups [--c C]`. |
| `model_experiments.py` | The feature-family suites: each family's 3 registered candidates (adopted inputs + family, C 0.01/0.1/1) scored on 2012-2018, the best compared with the adopted model on both season sets, verdicts in `meta.model_experiments`. `--suite FAMILY…|all [--base SET] [--record]` (`--base compact` adds the family to `compact` instead), `--all-columns` (the model on every column in the plan), `--history`. |
| `predict.py` | Fits a registered candidate (default the adopted model; `--model NAME`, `fit_candidate`) on every played game and predicts `platinum.inference_set` for the next date with games (`--date`, `--days`); saves to `meta.game_predictions` (with the model's name) unless `--no-save`, with `predicted_at` (UTC), `tipoff_utc`, `lead_minutes`, `injury_snapshot_at` and `inputs_as_of` (`save_predictions` refuses inputs newer than the prediction and skips games that have tipped off; `ensure_predictions_table` brings an older table up to these columns). `--model` takes several names (each fitted, printed and saved). `--refresh-injuries` first runs the daily update's injury steps (fetch, report, availability, roster detail, lineup metrics, platinum). `input_table` gives every game's value for every input and its contribution to the home-win log-odds (coefficient × standardised value; with the intercept they sum to the model's log-odds), for a standardised logistic regression. |

### Analysis (`src/analysis/`)

| Module | Role |
|---|---|
| `truncation_check.py` | The leakage check as a tool: for each cutoff, an in-memory warehouse in which every later game is unplayed (scores, box scores, player and advanced rows removed); every gold table rebuilt with its own builder and compared cell by cell with the live table through the day after the cutoff (through the cutoff for the two tables that use who appeared). Exit 1 on any difference. `check` returns the per-table counts. |
| `leakage_report.py` | The prediction notebook's leakage confirmation, five checks that each return a pass/fail table: `allowlist_check` (every input is on `meta.feature_columns`, none an id), `walk_forward_folds` (each tested season trained on earlier seasons only), `final_fit_check` (today's fit ends before the games it predicts, no overlap, no result on upcoming rows), `single_input_auc` (no input alone above AUC 0.75; Elo ≈ 0.69) and `truncation` (wraps `truncation_check.check`), plus `summary`. |

### Dashboard (`dashboards/`)

BaseballModel's betting dashboard, on NBA moneylines. Three files per page next to its builder:
`betting_roi_template.html` (the page, with `__DATA__` where the data goes),
`betting_roi_data.json` (the last computed data) and `betting_roi_dashboard.html` (the template
with the data embedded: one self-contained page, about 2 MB, that loads Chart.js and the fonts
from CDNs).

| Module | What it does |
|---|---|
| `page_builder.py` | Shared plumbing (BaseballModel's): the three file locations, JSON cleaning, the page write with the refresh time in US Eastern, and `--reuse`. |
| `build_betting_roi_dashboard.py` | Computes the page's data and re-implements its betting rule in Python. Data: every game of the odds seasons with each book's moneyline at 6, 5, 4, 3, 2 and 1 hours before tip-off and at the close (`lead_prices`, by the closing-line rules), the consensus at each hour, the stored close, and the out-of-sample home-win chance of five models: the adopted model, adopted + lineup-14, every column, the model search's winner (refit by season) and Elo alone. At each hour, the adopted, lineup-14 and every-column models use the latest prediction logged at least that long before tip-off (`logged_predictions`, `chances_at`) instead of the final one; the bet list counts how many did. The page picks the bets in the browser: for the books you select it takes the best price on each side, bets the side whose model chance most exceeds the price's implied chance (above the minimum edge, not above the maximum, inside the chosen model-chance band and side, for the chosen games and seasons), and settles it; it shows the return by hour with a game-day bootstrap interval, bets, closing-line value, the model's expected and calibrated expected return (`calibration_weights`, fitted on earlier seasons), return by minimum edge, units over time, a table of every model and hour and the bet list. `Filters`, `moneyline_bets`, `no_skill_bets`, `consensus_bets`, `calibrated_returns`, `summarize` and `default_report` are the Python rule. `python -m dashboards.build_betting_roi_dashboard [--reuse] [--report]`. |

Checked against the page: 150 random settings (model, hour, minimum and maximum edge, band, side,
games, books, seasons) give the same bet count, wins and profit (to 2e-12), closing-line value,
expected return and calibrated return (to 2e-16) in the page's JavaScript and in Python; every
cell of the page's price grid at three hours equals the warehouse's. `--report` prints the
returns at the page's defaults (every book and season, edge above 0).

### Notebooks (`src/notebooks/`)

Thin, like BaseballModel's: all logic lives in `src/`. `NBAModel.ipynb` runs in four parts.
**Part A — data and features** (sections 1-3): the adopted model's 12 inputs (`feature_table`),
every column in the research plan (135 columns in 18 groups, with meaning, source and statistics)
and home-court advantage by season. **Part B — models and AUC curves** (sections 4-10): the
candidates on the selection seasons (table and chart), the feature families and the model on
every column (latest verdicts), which inputs help (`input_groups.group_ablation`), confirmation
against Elo, calibration, what the model weighs, and the model search with its ROC and
calibration curves. **Part C — backtests** (section 11): the adopted model against the closing
line, then for comparison the lineup-14 model, the model on every column and the search winner.
**Part D — predictions** (sections 12-14): the season in progress, the upcoming games' picks and
recording the run. Parameters at the top: `RUN_CANDIDATE_SEARCH` (on), `RUN_INPUT_ABLATION` (on;
a few minutes), `USE_SAVED_SEARCH` (on), `PREDICTION_DAYS` (1), `SAVE_PREDICTIONS` and
`RECORD_RUN` (off).

`TodaysPredictions.ipynb` is the game-day notebook: it runs the daily update, predicts the next
day with games with the model on every column (`MODEL`, 135 inputs; the adopted model and Elo
beside it, and a warning for teams under 5 games played), lists per team the American odds
needed to bet it at an edge of 0 to 0.10 (`reporting.team_odds_table`), lists every input by
group with its meaning and source, shows each game's inputs and what each added to its log-odds,
then confirms there was no leakage with the five `leakage_report` checks and saves the predictions. Parameters:
`MODEL`, `PREDICT_DATE`, `REFRESH` (on), `RUN_TRUNCATION` (on, one cutoff, about 5 minutes),
`FULL_LEAKAGE_CHECK` (off: all 8 cutoffs, about 40 minutes) and `SAVE_PREDICTIONS` (on).

### Tests (`tests/`, 259 tests)

Synthetic payloads and in-memory DuckDB only: no network, no warehouse. `test_fetch_game_logs.py`
covers payload validation, request planning, retries and idempotent loading;
`test_warehouse_meta.py` freshness; `test_warehouse.py` bootstrap and contracts; `test_silver.py`
home/away, neutral sites, overtimes, the opponent mirror and the gates; `test_team_strength.py`
the Elo updates (zero-sum, no self-sight, neutral sites, reversion, unplayed games);
`test_team_form.py` the lag-1 windows, season resets, rest, upcoming games and that hiding a
result changes no earlier row; `test_modeling.py` the feature-set guard, walk-forward folds,
median fills, the candidates, the platinum allowlist and views, saved runs and the picks;
`test_prediction_notebook.py` a non-adopted candidate fit, the input contributions adding up to the model's log-odds (with a missing input filled), the leakage checks failing on an overlapping split, a trained-on predicted game, a copy of the label and an off-allowlist input, and the daily update stopping at its first failing step; `test_reporting.py` the notebook's tables and plots; `test_as_of.py` the update-time checks (legacy rows counted, a new row without a time, a missing or naive time column and a future time flagged; an unregistered fetched table flagged; every daily-update fetch registered), the timed predictions (times saved, a game that has tipped off skipped, inputs newer than the prediction refused, the latest prediction in time at each lead, an older table converted to UTC with its tip-offs), the fetch stamps (schedule in UTC, old game-log rows left unstamped) and the dashboard's logged chances; `test_game_day_jobs.py` the schedule (wake, then update, then predictions, inside 3-11 PM; half-hourly runs, one 10-20 minutes before every tip-off, for the dashboard's models, a valid property list run from the repository); `test_lineup_metrics.py` the projected lineup (the opener has no history, later games read earlier ones, tonight's box score never enters, a missing player leaves the lineup, only each player's last 14 games count, no PER or WS/48 without a previous season), the team's last-14 defence and the possession and PIE formulas; `test_betting_dashboard.py` the dashboard's betting rule on hand-made games (best price and the first book on a tie, the side with the larger edge and a home win of equal edges, the strict minimum edge, the maximum edge, band, side, games, seasons and book filters, no-skill baseline, closing-line value, settlement), the calibration (the fit recovers its weight and stops at 0 and 1; a season's weight uses earlier seasons only) and that the template holds one data placeholder; `test_input_groups.py` the input sets (full, without each group, grown) and that a useful group shows a positive change and ranks first; `test_model_search.py` the ten families, the season split (training medians, 2010-11 left out), the selection slices, shrinkage, ensemble weights, a small search end to end (calibration, ensemble, winner on the selection slice, leaderboard, ROC and calibration plots) the search winner refit (an ensemble refits its three tuned boosters; a single winner keeps its parameters and calibration) and that a saved search is found only for the same data; `test_odds_api_pull.py` the odds pull's game days, hourly grid (23 and 25 instants on clock-change days), cost, request parameters, retries, resume, credit reserve and that a dry run or a missing key makes no odds request; `test_odds_api.py` the load (counts, duplicate listings, refusals that publish nothing), the matcher (roles, tiers, swapped orientation, aliases, unmapped names) and the close (last snapshot before tip-off, in-play prices never a close, outliers, home and away by the schedule, coverage gate); `test_backtest.py` the betting rule (side, edge, band, settlement, ROI and its error), the bet-every-home baseline, the dropped games without a close, and choose-then-bet (a losing setting is not carried forward; the bet season never informs its setting); `test_player_availability.py` the pool, the rotation (season openers have none; the deep bench never counts as missing), a missing star at his expected minutes, a traded player leaving the old pool, a newcomer near replacement, upcoming games assuming full health without a report and counting a reported absence as not appearing, and that tonight's minutes and box score never change the features; `test_injuries.py` the designation parser (weekdays, nearest designation, past-game notes), snapshot loading, name matching (accents, suffixes, team then league, unmatched) and the games each entry covers (return dates, the named day only, notes about games already played, questionable and probable playing).

## 3. Warehouse inventory

| Table | Grain | Built by | Notes |
|---|---|---|---|
| `bronze.nba_team_game_log` | `game_id, team_id` | `fetch_game_logs --kinds team` | 41,074 rows, 2010-11 on. API columns lower-cased (`pts`, `fg3a`, `plus_minus`, …) plus `season` (start year) and `season_type`. `matchup` holds `vs.` for home, `@` for away. |
| `bronze.nba_player_game_log` | `game_id, player_id` | `fetch_game_logs --kinds player` | 434,563 rows. Same box score per player, plus `fantasy_pts`. Only players who appeared. Not yet used by the model. |
| `bronze.nba_schedule` | `game_id` | `fetch_schedule` | 2010-11 to 2026-27 (23,096 games, pre-season, All-Star and the NBA Cup finals included). Gives every game its arena city (neutral sites, travel) and tip-off time. `game_status` 1 scheduled, 2 live, 3 final; `tipoff_utc`; `is_neutral`; team id 0 while a knockout opponent is unknown. |
| `silver.games` | `game_id` | `warehouse --layers silver` | 20,540 played games (the regular season, the NBA Cup finals as `IST`, the play-in and the playoffs). `game_date`, `season`, `season_type`, `home_/away_team_id`, `home_/away_team`, `home_/away_team_name`, `home_/away_score`, `home_win`, `overtimes`, `neutral_site`. Gates: every bronze game with a result once; one home and one away team or a neutral site; minutes are 240 + 25 per overtime; no ties. |
| `silver.team_game` | `game_id, team_id` | `warehouse --layers silver` | 41,080 rows. Team and opponent ids and names; `venue` (`home`, `away`, `neutral`), `is_home`, `won`, `overtimes`, `points_scored`, `points_allowed`; the team's counting stats (`fgm` … `pf`) and the opponent's (`opp_fgm` … `opp_pf`). Gate: two rows per game. |
| `silver.upcoming_games` | `game_id` | `warehouse --layers silver` | Games (regular season, Cup final, play-in, playoffs) on the schedule that are not final, with both teams set and not already in `silver.games`. `neutral_site` is the schedule's `is_neutral` or a neutral city (§5). |
| `gold.team_strength` | `game_id` | `team_strength` | 21,697 games (played and upcoming). `home_elo_pre`, `away_elo_pre`, `elo_prob_home`. |
| `gold.team_form` | `game_id, team_id` | `team_form` | 43,394 team-games (played and upcoming); the columns in §2. |
| `bronze.espn_injury_reports` | `fetched_at, espn_team, player_name` | `fetch_injuries` | One snapshot per fetch (89 players on 2026-10-26: 62 `Out`, 27 `Day-To-Day`). |
| `silver.injury_report` | `espn_team, player_name` | `injury_report` | The latest snapshot with `team_id`, `player_id` and `match_method` (2026-10-26: 66 team, 11 league, 12 unmatched — rookies and two-way players with no NBA appearance, who cannot be in a pool). |
| `silver.injury_absences` | `game_id, team_id, player_id` | `injury_report` | One row per upcoming game a reported player is expected to miss, with the `reason` (`out until return`, `doubtful for monday`, …). |
| `gold.team_availability` | `game_id, team_id` | `player_availability` | 43,394 team-games. Played games average 9.6 rotation players and 1.6 missing; the largest `missing_strength` values are end-of-season rest days and injury runs. |
| `platinum.game_features` | `game_id` | `warehouse --layers platinum` | Identifiers, `played` (bookkeeping), `neutral_site`, `is_playoffs`, `home_/away_elo_pre`, `elo_diff`, `elo_prob_home`, `elo_logit`, and for each `gold.team_form` column `home_*`, `away_*` and `*_diff`. Gates: every played game once, Elo present. |
| `platinum.training_set` (view) | `game_id` | same | Allowlisted columns of played games, plus `home_win`, `home_score`, `away_score`. |
| `platinum.inference_set` (view) | `game_id` | same | Allowlisted columns of upcoming games. |
| `meta.feature_columns` | `column_name` | same | The pre-tip-off allowlist (412 columns): identifiers plus every column the gold builders create; never `played`, scores or results. |
| `meta.model_runs`, `meta.model_run_seasons`, `meta.model_run_predictions` | run; run, season; run, game | `win_model --record` | Saved walk-forward runs. |
| `bronze.odds_api_snapshots` | `requested_ts` | `odds_api_load` | 15,144 hourly instants, 2023-10-24 to 2026-06-14; snapshot JSON as text. |
| `silver.odds_api_events` | `requested_ts, event_id, copy_no` | `odds_api_load` | 155,772 listings of 4,025 events. |
| `silver.odds_api_h2h_prices` | `requested_ts, event_id, copy_no, bookmaker_key, outcome_side` | `odds_api_load` | 1,576,556 prices from DraftKings, FanDuel, BetMGM, Caesars (`williamhill_us`), BetRivers, Fanatics and Hard Rock; in-play snapshots kept. |
| `silver.odds_api_event_games` | `event_id` | `odds_api_match` | 3,962 primary (every played game of 2023-24 to 2025-26 and the three NBA Cup finals), 51 secondary, 12 unmatched (postponed to a much later date, such as the January 2025 Los Angeles fire games, and a speculative 2026 Finals listing). No swapped orientation. |
| `silver.odds_api_close_h2h` | `game_id, bookmaker_key` | `odds_api_close` | 25,723 book closes with `lead_minutes`, prices, `overround`, `home_prob_novig` and the flags `invalid`, `fallback`, `at_game_close`, `outlier` (2), `usable` (25,507). |
| `gold.odds_api_close_by_game` | `game_id` | `odds_api_close` | 3,959 games: `n_books` (4–7), `home_prob_novig`, `away_prob_novig`, decimal and American consensus odds, `overround` (mean 1.043), `home_prob_spread` across books, `lead_minutes` (about 4 for games tipping on the hour, 34 on the half hour). The NBA Cup finals have no close: the pull skipped their days. |
| `platinum.game_odds` | `game_id` | `odds_api_close` | Every played game of the covered seasons (3,959) with `has_close` and the consensus (`close_home_prob_novig`, `close_home_american`, …). A benchmark: no feature reads it. |
| `bronze.nba_team_advanced`, `_misc`, `_scoring` | `game_id, team_id` | `fetch_advanced_logs` | 41,080 rows each (every played team-game, 2010-2026). Advanced POSS correlates 0.94 with the box-score possession estimate. |
| `bronze.nba_player_advanced` | `game_id, player_id` | `fetch_advanced_logs` | 434,561 rows: on-court off/def/net rating, usage, PIE, possessions per player-game. |
| `bronze.nba_player_bio` | `season, player_id, team_id` | `fetch_advanced_logs` | 8,741 player-seasons: age, height, weight, draft year and number only. |
| `gold.team_schedule`, `gold.team_strength_variants`, `gold.team_standings`, `gold.team_style`, `gold.team_roster_detail` | `game_id, team_id` | their modules (§2) | 43,394 team-games each (played and upcoming); the research report's families. |
| `gold.team_lineup10_metrics` | `game_id, team_id` | `lineup_metrics` | The same 16 columns over 10 games, named `lineup10_*` and `team10_*` (43,390 team-games); in `platinum.game_features` and the allowlist, used only by the `lineup10` variant family (`all columns lineup10` candidates). |
| `gold.team_lineup_metrics` | `game_id, team_id` | `lineup_metrics` | 43,394 team-games: `lineup14_efg_pct`, `lineup14_ts_pct`, `lineup14_tov_pct`, `lineup14_ft_rate`, `lineup14_ast_to`, `lineup14_orb_pct`, `lineup14_drb_pct`, `lineup14_usg_pct`, `lineup14_per`, `lineup14_ws48`, `lineup14_net_rating`, `lineup14_pie`; `team14_opp_efg_pct`, `team14_opp_tov_pct`, `team14_drb_pct`, `team14_opp_ft_rate`. Rotation-weighted PER averages 15.5 and WS/48 0.106. Gates: two rows per game, plausible ranges (the highest lineup eFG%, 0.78, is Brooklyn resting 8 of 9 rotation players on 2022-12-10). |
| `gold.game_context` | `game_id` | `game_context` | 21,697 games; game-level family columns. |
| `meta.model_experiments` | run, family | `model_experiments --record` | One row per family suite: the best candidate, both paired comparisons and whether it is adoptable. |
| `meta.game_predictions` | prediction | `predict` | Every saved prediction with the model, `fitted_through` date and Elo's probability; `predicted_at` (UTC), `tipoff_utc`, `lead_minutes`, `injury_snapshot_at`, `inputs_as_of` (the last two `NULL` before 2026-10-31). |
| `meta.build_state`, `meta.ingest_log`, `meta.dq_results`, `meta.pipeline_run` | | `warehouse_meta.py` | Provenance and history (`built_at`, `loaded_at` in UTC). |

Checked on load (2026-10-26): every game has exactly two team rows; each team's points equal the
sum of its players' points in every game; the third digit of `game_id` matches `season_type`
(2 regular, 4 playoffs, 5 play-in, 6 NBA Cup final). Every game the schedule lists as final is in
`silver.games` except the cancelled one (§5).

| Season | Regular-season games | Play-in | Playoffs |
|---|---|---|---|
| 2010-11 | 1,230 | — | 81 |
| 2011-12 | 990 (lockout, 66 games) | — | 84 |
| 2012-13 | 1,229 (one cancelled, §5) | — | 85 |
| 2013-14 – 2018-19 | 1,230 each | — | 79–89 |
| 2019-20 | 1,059 (COVID suspension, bubble seeding games) | 1 (bubble) | 83 |
| 2020-21 | 1,080 (72-game season) | 6 | 85 |
| 2021-22 – 2025-26 | 1,230 each | 6 | 82–87 |
| NBA Cup final | 2023-24, 2024-25, 2025-26: one game each (`season_type` `IST`; not in the standings) | | |
| 2026-27 | in progress | | |

## 4. Leakage rules

- Every rolling or cumulative feature excludes the current game: SQL frames end at
  `1 PRECEDING`; Elo is read before a game and updated after it.
- A team never plays twice in a day, so a team's games ordered by date, then `game_id`, are in
  the order played, and every team-level history is leak-free without tip-off times. Elo runs in
  date order: games on one date involve different teams, so their order within the date cannot
  matter.
- Upcoming games are part of the same pass: their features come from every result known today,
  and they update nothing. `gold.team_form` reads a box score only for a game marked played.
- `meta.feature_columns` is derived by provenance: identifiers known before tip-off plus every
  column the gold builders create. Scores and results never enter `platinum.game_features`.
  `win_model` and `predict` check every input with `require_pre_game_features`.
- Walk-forward trains on earlier seasons only; medians for missing values come from the fit
  slice; LightGBM's calibration uses the time-ordered tail of the training data.
- Model choices (the Elo settings and the candidate) are made on 2011-2018 only and confirmed
  on 2019-2025; a confirmation season informed no choice.
- **Truncation check (2026-10-26).** Rebuilding Elo and team form with every result after a
  cutoff hidden left every value on or before the day after the cutoff unchanged, at 12 cutoffs
  from 2012-01-15 to 2026-10-22 (0 differences across about 300,000 team-game rows).
  `test_team_form.py` repeats the check on synthetic data.
- **Player availability uses one same-game fact: who appeared.** That is known at tip-off (the
  injury report, then the starting lineups) and is in the closing line; it is the NBA's version
  of BaseballModel's posted lineups. Only rotation players count, so a garbage-time appearance
  (which depends on the score) never enters. Ratings and expected minutes come from earlier
  appearances only; tonight's minutes and box score never enter (tested). **Truncation check
  (2026-10-26):** rebuilding `gold.team_availability` with every player row after a cutoff
  deleted left every value through the cutoff unchanged, at 8 cutoffs from 2012-02-01 to
  2026-03-01 (0 differences).
- **The injury report touches only games not played yet.** A played game's availability is
  always who appeared; the report stands in for that list before tip-off, with the same meaning
  (a reported absence counts as not appearing). Nothing trained or scored reads it.
- **Feature families (2026-10-26).** Every family table is lagged by construction (results on
  earlier dates; standings as of the morning; opponents rated as of the game's date; shooting
  luck against the league as of that date) or known before tip-off (schedule, venue, altitude,
  conferences, series state). Player bios keep no season stats (they sum the whole season).
  `python -m src.analysis.truncation_check` rebuilt all nine gold tables with every later result
  hidden at 8 cutoffs (2012-02-01 to 2026-02-10): 0 differing cells (after a tie-break fix in
  `roster_detail`, whose starters/bench split had depended on row order; not a leak).
- Closing lines are benchmarks and backtest prices, never model inputs: the odds tables feed
  neither `platinum.game_features` nor `meta.feature_columns`.
- **A prediction never uses an input stamped after it (2026-10-31).** Every game-day fetch stamps
  its rows (`fetched_at`, UTC); a saved prediction records `inputs_as_of`, the latest time over
  the sources the model reads, and is refused if that is after `predicted_at`; a game that has
  tipped off is not saved. `warehouse --validate` checks the stamps and the predictions' order
  (`as_of`). The hour-by-hour return bets only predictions logged before that hour; games with
  none use the final pre-game prediction (§9).

## 5. Definitions that are intentionally different

- **Neutral sites.** `silver.games.neutral_site` is true for games with no home team listed
  (both matchups read `@`: international games, NBA Cup semifinals and finals since 2024-25),
  for every game in the 2020 Orlando bubble (2020-07-30 to 2020-10-11, 172 games), and for
  every game the schedule places in a neutral city (`arenas.NEUTRAL_VENUES`: London, Mexico
  City, Paris, Berlin, Las Vegas; Indianapolis except for Indiana): before 2024-25 the API names a
  designated home team for these (26 games, 2010-11 to 2023-24). 39 neutral-site games outside
  the bubble in all. The Spurs' Austin games are designated home games and stay home games. In
  the first group the lower `team_id` is filed as
  `home_team_id` only so the row has two sides; in `silver.team_game` every neutral-site row has
  `venue = 'neutral'` and `is_home = false`. Elo gives no home advantage at a neutral site.
- **Closing prices follow `silver.games`' sides (2026-10-27).** For a neutral-site game the
  schedule names a designated home team while `silver.games` files the lower team id as home. The
  model's home-win chance and every result use `silver.games`, so `odds_api_close` now assigns a
  played game's home and away prices by `silver.games`. Before the fix 8 of the 14 neutral-site
  games with prices had their two sides reversed in `platinum.game_odds`; the market's Brier on
  the 3,959 games improved from 0.19956 to 0.19926 and the backtest tables moved slightly.
- **Cancelled games are not games.** Indiana at Boston on 2013-04-16 (cancelled after the Boston
  Marathon bombing, never played) is in bronze with no result and zero minutes; silver leaves
  out every game without a result.
- **Silver keeps counts, not rates.** Shooting percentages and plus-minus are derivable from the
  counts and points, so silver leaves them out.
- **The close is cut at the scheduled tip-off.** BaseballModel cuts at the actual first pitch;
  the NBA schedule has no actual tip-off, and games tip a few minutes after the scheduled time,
  so the scheduled time keeps every close before the game.
- **Moneyline outliers are judged against the median of all the game's books** (and only with at
  least three), not the other books' median as in BaseballModel: with three books and one bad
  price, the others' median would flag the good books too.
- **Doubtful counts as out; questionable and probable as playing.** The model knows only appeared
  or not, so the injury report is reduced to the same yes/no: doubtful players usually sit,
  questionable ones usually play.
- **Every game of a test season is scored**, play-in and playoffs included (BaseballModel scores
  June–September only). Early-season games are kept: Elo carries each team across seasons.

## 6. Conventions

Same as BaseballModel: strict mypy with the Pydantic plugin; frozen, strict Pydantic models;
pure SQL generators, thin executors that record their build, loaders that do the I/O; library
code logs and only CLI `main()`s print; ruff at 100 columns with google docstrings and complexity
≤ 10; tests use synthetic fixtures only.

### Documentation

All documentation lives in this README. A new module gets a row in §2, its tables in §3 and its
commands in §8.

### Reproducible builds (2026-10-27)

Two rebuilds of every gold table are bit-for-bit identical. DuckDB adds a `GROUP BY` sum in parallel, so floating-point totals used to differ in
the last digit between builds (`team_form`, `team_availability`, `team_roster_detail`,
`team_lineup_metrics`; below 1e-13). That changed the data's hash, so a saved model search no
longer matched, and could flip a tie in a tree model. Float group sums now take an `ORDER BY`
and the roster roll-up reads its rows in a fixed order.

## 7. Design decisions

- **nba_api over raw HTTP.** stats.nba.com and cdn.nba.com refuse plain requests; `nba_api`
  sends the headers they expect and is the standard client.
- **`leaguegamelog` first.** One request returns a whole season of team or player box scores,
  so 17 seasons load in about 90 requests. Per-game box scores and play-by-play can follow.
- **Fixed bronze schema.** Columns are declared and cast on load, so an API change fails loudly
  instead of shifting a table's shape.
- **`game_id` as text.** It has leading zeros and encodes the season type.
- **2010-11 is Elo's burn-in.** Every team starts it at the mean, so it is never trained on or
  scored; training starts in 2011-12.
- **Elo settings** (`team_strength --tune`, Brier on 2011-2018): home advantage 80 beat 100
  (0.20922 vs 0.21023) and 60 (0.20941); the K surface is flat (15: 0.20921, 20: 0.20922,
  25: 0.20972), so FiveThirtyEight's 20 was kept; reversion 1/4 beat 0.4.
- **The adopted model: `availability C=0.1`** (since 2026-10-26; before it `compact C=0.1`,
  below). Four availability candidates were registered before they were scored: `availability`
  (compact + `available_strength_diff`, `missing_strength_diff`, `missing_minutes_diff`) at
  C 0.01 / 0.1 / 1 and `missing_only` (compact + `missing_strength_diff`) at C 0.1. On 2012-2018:
  availability C=0.1 0.20534, C=0.01 0.20534, C=1 0.20545, missing_only 0.20697, against 0.20864
  for compact C=0.1 and 0.20942 for Elo. `win_model --compare` (game by game against the adopted
  compact model; the adoption rule on both season sets): −0.00330 on 2012-2018 (95% interval
  −0.00445 to −0.00209, 7/7 seasons) and −0.00511 on 2019-2025 (−0.00685 to −0.00341, 7/7).
  Adopted. Against Elo alone on 2019-2025: 0.21196 vs 0.22020, paired −0.00825 (−0.01012 to
  −0.00636), 7/7 seasons; accuracy 66.5% vs 64.6%. The standardised weights: Elo's log-odds
  0.50, available strength 0.29, shrunk net rating 0.20, missing strength −0.12, the back-to-backs
  ±0.06–0.09. **Re-scored after the data fixes** (2026-10-26: 26 neutral-site games flagged, the
  bubble play-in and the three NBA Cup finals added): 0.20539 on 2012-2018 (C=0.01 0.20538, a
  difference the adoption rule cannot separate, so C=0.1 stays); against Elo on 2019-2025 0.21200
  vs 0.22022, paired −0.00822 (−0.00999 to −0.00639), 7/7 seasons; accuracy 66.4% vs 64.5%.
- **The compact model: `compact C=0.1`** (adopted before availability). Nine candidates were registered before any was
  scored (`win_model.CANDIDATES`): Elo alone, a recalibrated Elo, the compact set and the
  four-factors set at C 0.01 / 0.1 / 1, and LightGBM on every column. On the selection seasons
  2012-2018 (9,193 games):

  | Candidate | Brier | vs Elo | Seasons better |
  |---|---|---|---|
  | **compact C=0.1** | **0.20864** | **−0.00079** | **7/7** |
  | compact C=1 | 0.20874 | −0.00068 | 7/7 |
  | compact C=0.01 | 0.20882 | −0.00060 | 5/7 |
  | four_factors C=0.01 / 0.1 / 1 | 0.20900–0.20905 | −0.00043 to −0.00037 | 5/7 |
  | Elo alone | 0.20942 | — | — |
  | recalibrated Elo | 0.20945 | +0.00003 | 4/7 |
  | LightGBM, every column | 0.21199 | +0.00256 | 1/7 |

  As in BaseballModel, adding columns dilutes the strongest signal: the four factors add nothing
  the net ratings do not carry, and the booster loses to Elo alone.

  **Confirmation, 2019-2025** (8,915 games, no choice made on them): Brier 0.21706 against
  0.22020 for Elo alone, better in 7/7 seasons; paired difference −0.00314 (95% interval −0.00396
  to −0.00225, bootstrap by date); accuracy 65.3% against 64.6%. The adoption rule is met.

  The gain is larger after 2018 because home advantage fell: home teams won about 59% of
  non-neutral games through 2018-19 and about 55% since, while Elo's fixed 80 points assume about
  60% every season. The compact model's intercept is refit on every fold, so it follows the
  decline a season behind (§9).
- **The market benchmark.** On the 3,959 games of 2023-24 to 2025-26, the consensus closing line
  scores Brier 0.19926 (0.19956 before the neutral-site price fix, §5), the availability
  model's walk-forward predictions 0.20453, the compact model's 0.20903 and Elo 0.21288. Player
  availability closed about half of the gap to the market (0.0098 → 0.0053).
- **The 100-datapoint research round: nothing adopted** (2026-10-26; report
  `data/research/reports/100 potential datapoints 2026-10-26.md`). 100 datapoints in 12 families
  (107 model columns) were built and each family tested on top of the adopted model as 3
  pre-registered candidates. No family met the adoption rule on 2012-2018, so the adopted model
  is unchanged. Re-scored after the data fixes: best on 2012-2018 roster −0.00053 (CI −0.00134
  to +0.00024, 4/7); worst matchup +0.00108 and travel +0.00093 (intervals above zero). Every
  family helped a little on 2019-2025, and eight met the rule there alone (roster −0.00111, 6/7;
  style −0.00062; matchup −0.00054; environment −0.00044, 7/7; fatigue −0.00034; standings
  −0.00033; luck −0.00030; splits −0.00030, 7/7) — gains that appear only on the confirmation
  seasons, which the protocol refuses; with 12 families tested, some are expected by chance.
  LightGBM on everything: +0.00337 on 2012-2018 (+0.00195 to +0.00473, 2/7). Removing each season's mean home bias leaves the
  roster and style gains intact, so the home-advantage drift does not explain them.
- **The projected lineup's last 14 games: not adopted** (2026-10-26, family `lineup14`,
  16 columns: PER, TS%, eFG%, USG%, WS/48, net rating, AST/TO, PIE, the offensive four factors
  and the team's last-14 defensive four factors), registered as 3 candidates before scoring.
  Best `availability+lineup14 C=0.01`: −0.00017 on 2012-2018 (−0.00086 to +0.00048, 4/7 seasons;
  the rule is not met) and −0.00091 on 2019-2025 (−0.00144 to −0.00041, 7/7). Like the research
  families it helps only on the confirmation seasons, so the adopted model is unchanged.
  **In place of the availability inputs** (`compact+lineup14` at C 0.01 / 0.1 / 1, registered
  before scoring; `model_experiments --suite lineup14 --base compact`): best C=0.1, 0.20665 on
  2012-2018 against 0.20539 for the adopted model and 0.20871 for compact alone; paired +0.00126
  (+0.00020 to +0.00232, 0/7 seasons better) and +0.00141 on 2019-2025 (+0.00016 to +0.00269,
  0/7). Worse in every season: the lineup's last-14 efficiency recovers about 60% of what the
  availability inputs (82-game ratings of who is missing) add to compact, so it complements them
  at best and cannot replace them.
  **In the betting backtest** (comparison only: notebook section 11, `backtest --candidate
  "availability+lineup14 C=0.01"`; each season fit on earlier seasons only): Brier 0.20325 on the
  3,959 bettable games against 0.20453 for the adopted model and 0.19926 for the market, a quarter
  of the gap closed. Pooled value bets in the band at edge 0: +1.04% on 1,306 bets (standard error
  3.22); the honest test placed no bets on 2024-25 and returned −1.99% on 263 bets of 2025-26
  (band 0.30–0.70, edge 0.04). These odds seasons lie inside the confirmation seasons, so none of
  this is a reason to adopt it.
- **The every-column model with 10-game lineup inputs instead of 14: no better** (2026-11-01;
  `gold.team_lineup10_metrics`, the same 16 lineup inputs over each player's and team's last 10
  games, as the variant family `lineup10`; `all columns lineup10 C=0.01 / 0.1 / 1` registered
  before scoring; every other input is unchanged). Best C = 0.01, as for 14 games: 0.20778 on
  2012-2018 against 0.20770 (the 14-game model reproduces its recorded score) and 0.21037 on
  2019-2025 against 0.21048. Paired, 10 − 14: +0.00008 on 2012-2018 (−0.00025 to +0.00040, 4/7
  seasons better) and −0.00011 on 2019-2025 (−0.00033 to +0.00013, 3/7); the rule is met on
  neither, so the window length does not matter at this size, and the 14-game model stays. Against
  the adopted model the 10-game one is +0.00238 on 2012-2018 and −0.00163 on 2019-2025 (5/7),
  the same story as the 14-game model (not adopted either).
- **The model on every column: not adopted** (2026-10-26; the adopted 12 inputs and all 13
  families, 135 inputs; `all columns C=0.01 / 0.1 / 1` registered before scoring). Best C = 0.01:
  0.20770 on 2012-2018 against 0.20539 for the adopted model; paired +0.00230 (+0.00084 to
  +0.00372, 2/7 seasons better) and −0.00152 on 2019-2025 (−0.00288 to −0.00021, 5/7). **Which
  inputs help** (`input_groups`): grown from Elo, the adopted 12 inputs reach 0.20538 on
  2012-2018 (C = 0.01, mean of season Briers) and schedule 0.20534; every larger set is worse on
  2012-2018 than the 12 inputs. Inside the full model roster (+0.00012 / +0.00043), splits and Elo
  help on both season sets, while matchup (−0.00099) and travel (−0.00081) hurt most. In the betting backtest (comparison only) it scores
  Brier 0.20178 on the 3,959 bettable games (adopted 0.20453, market 0.19926), −0.08% pooled at
  edge 0 in the band, and +6.38% (133 bets) and +9.03% (186 bets) in the honest test — each under
  one standard error, on seasons inside 2019-2025. The research report's section 15 has the tables.
- **BaseballModel's model search: the adopted logistic model still wins** (2026-10-26,
  `python -m src.modeling.model_search`, notebook section 10). The ten BaseballModel families and
  their ensemble, on the adopted model's 12 inputs, trained on 2011-2018 and scored on the 8,919
  games of 2019-2025: the adopted model fit once on 2011-2018 scores Brier 0.2125 (AUC 0.718),
  then LDA 0.2131, the XGBoost + LightGBM + CatBoost ensemble 0.2132 (the search's pick on its
  selection slice), MLP 0.2133, Logistic 0.2134, CatBoost 0.2136, Gradient Boosting 0.2137, Random
  Forest 0.2140, LightGBM 0.2142, XGBoost 0.2144, HistGradientBoosting 0.2150, AdaBoost 0.2155 and
  Elo alone 0.2202 (AUC 0.696). Every family's AUC is 0.709-0.716: as in BaseballModel, the signal
  is near-linear, and searched boosters fit the training seasons harder (larger train/test gaps)
  without scoring better on new ones. Nothing changes the adopted model.

  **Its winner in the betting backtest** (notebook section 11, `backtest --search-winner`): the
  ensemble refit for each odds season on the earlier seasons only scores Brier 0.20544 on the
  3,959 bettable games (adopted model 0.20453, market 0.19926). Pooled, every edge loses inside
  the band up to edge 0.06 (−6.5% to −7.7%) and over the full range (−10.0% to −16.5%). The honest
  test placed no bets on 2024-25 and, on 2025-26, chose band 0.30–0.70, edge 0.08 (+7.67% on 162
  bets of 2024-25) and returned +25.07% on 121 bets (49-72; standard error 15.5): 1.6 standard
  errors from zero, one season, so not evidence of an edge. The adopted model's 2025-26 test with
  its own choice lost −18.23%; with two bet seasons neither result can be told from noise.
- **The betting backtest, availability model** (2026-10-26, after adoption). The honest test
  still loses: 2024-25 placed no bets (no setting made money on 2023-24, so none was carried
  forward); 2025-26 chose band 0.40–0.60, edge 0.06 (+7.81% on 105 bets of 2024-25) and returned
  −18.23% on 86 bets (29-57; standard error 12.6; re-run after the price fix). Pooled, every row
  loses, and losses grow with the edge (band 0.35–0.65: −4.96% at edge 0 to −22.63% at 0.10; full
  range −6.92% to −23.26%):
  where the model disagrees most with the close, the close is right. The model is now better
  calibrated around its bets (win rate 43–45% at small edges, up from about 38%), but the
  market's remaining information — who is *likely* to play and how much, late news, matchups —
  is worth more than the vig.
- **The betting backtest, compact model** (`python -m src.modeling.backtest`, 2026-10-26, before the
  price fix of §5, which moves these figures slightly). The honest test,
  choosing the band and edge on the season before and betting the next untouched, lost both
  seasons it could bet: 2024-25 chose band 0.35–0.65, edge 0.10 (+1.28% on 2023-24) and returned
  −6.09% on 167 bets (51-116; standard error 11.7); 2025-26 chose band 0.30–0.70, edge 0
  (+0.17% on 2024-25) and returned −4.68% on 646 bets (253-393; standard error 5.1). Pooled over
  the three seasons, every full-range edge loses 6.6–10.0%, and inside the 0.35–0.65 band every
  edge up to 0.08 loses; the one positive row (+3.69% at edge 0.10, 458 bets, standard error 7.0)
  is the best of twelve rows read after the fact, not evidence. Betting every home team returned
  −7.06% (home teams won 54.9% against the market's 55.5%; with the 4.4% margin a fair market
  gives about −4.2%). The model's bets are mostly underdogs (win rate about 38%): it shrinks
  favourites toward 50% (the notebook's calibration section), and the market's favourites are
  right. Conclusion: as BaseballModel found, the model does not beat the closing line; it needs
  information the market has (player availability, §9 item 1) before betting is worth testing
  again.

## 8. Common commands

```bash
PY=/Library/Frameworks/Python.framework/Versions/3.12/bin/python3
$PY -m src.nba.fetch_game_logs --seasons 2026            # daily top-up (idempotent)
$PY -m src.nba.fetch_schedule --seasons 2026             # refresh the schedule
$PY -m src.warehouse.warehouse --layers silver
$PY -m src.features.team_strength
$PY -m src.features.team_form
$PY -m src.espn.fetch_injuries                           # injury report snapshot (before predicting)
$PY -m src.espn.injury_report                            # who misses which upcoming game
$PY -m src.features.player_availability
$PY -m src.warehouse.warehouse --layers platinum
$PY -m src.modeling.predict                              # the next day with games
$PY -m src.modeling.predict --days 3 --no-save
$PY -m src.modeling.predict --refresh-injuries           # new injury report, then predict and log (run at each hour wanted)
$PY -m src.warehouse.game_day_jobs --install             # schedule it: stay awake 14:25, daily update 14:30, logged predictions every half hour 15:15-22:45
$PY -m src.warehouse.game_day_jobs --status              # loaded? last exit code; --remove unschedules
$PY -m src.modeling.win_model --choose                   # candidates on 2012-2018
$PY -m src.modeling.win_model --confirm                  # adopted model vs Elo, 2019-2025
$PY -m src.modeling.win_model --record                   # save the walk-forward run
$PY -m src.modeling.win_model --compare "availability C=0.1"   # a candidate vs the adopted model
$PY -m src.modeling.model_runs --history
$PY -m src.features.team_strength --tune                 # Elo sweep, 2011-2018
$PY -m jupyter nbconvert --to notebook --execute --inplace src/notebooks/NBAModel.ipynb
$PY -m src.warehouse.daily_update                        # the whole daily update; --skip-fetch rebuilds only
$PY -m src.modeling.predict --model "all columns C=0.01" --no-save   # any registered candidate
$PY -m jupyter nbconvert --to notebook --execute --inplace src/notebooks/TodaysPredictions.ipynb
$PY -m src.odds.odds_api_pull --dry-run                  # NBA moneyline pull: plan and credits
$PY -m src.odds.odds_api_pull                            # the pull itself (spends credits)
$PY -m src.odds.odds_api_load                            # pull file -> bronze and silver
$PY -m src.odds.odds_api_match                           # events -> game_id
$PY -m src.odds.odds_api_close                           # closing lines -> platinum.game_odds
$PY -m src.modeling.backtest                             # value-bet backtest vs the closing line
$PY -m src.modeling.backtest --search-winner             # the same, betting the model search's winner
$PY -m src.modeling.backtest --candidate "availability+lineup14 C=0.01"   # a registered candidate
$PY -m src.nba.fetch_advanced_logs --seasons 2026        # advanced logs and bios (season-wide)
$PY -m src.features.lineup_metrics                       # gold.team_lineup_metrics and ...lineup10_metrics (after player_availability)
$PY -m src.modeling.win_model --choose --only "all columns"       # just the matching candidates
$PY -m src.modeling.win_model --compare "all columns lineup10 C=0.01" --against "all columns C=0.01"
$PY -m src.modeling.model_experiments --suite all        # every feature family vs the adopted model
$PY -m src.modeling.model_experiments --history
$PY -m src.modeling.model_search                         # BaseballModel's model search (saved for the notebook)
$PY -m src.modeling.model_experiments --all-columns --record   # the model on every column vs the adopted model
$PY -m src.modeling.input_groups                         # which inputs help (group ablation)
$PY -m dashboards.build_betting_roi_dashboard            # the betting dashboard (after model_search and odds_api_close)
$PY -m src.analysis.truncation_check                     # leakage check of every gold table
$PY -m src.warehouse.warehouse --list
$PY -m src.warehouse.warehouse --check                   # freshness and each game-day source's latest update time
$PY -m src.warehouse.warehouse --validate                # contracts, update times, prediction order
$PY -m pytest -q
$PY -m mypy
$PY -m ruff check src tests dashboards && $PY -m ruff format --check src tests dashboards
```

## 9. Known gaps and technical debt

1. **The injury report is good, not perfect.** It is ESPN's feed, not the NBA's official report;
   designations for Day-To-Day players are read from free-text comments; its snapshots start on
   2026-10-26, so the odds seasons before it cannot be backtested as of an hour: the dashboard's
   hours before tip-off use the final prediction for them, whose availability inputs are who
   actually appeared. Predictions logged from 2026-10-31 on (`predict`, with their times) are
   time-safe. The schedule and the player bio are rewritten by each fetch (stamped, but without
   history), so a tip-off moved later in the day is seen only as its latest value. A player out since opening night has not played this season, so he is in
   no pool and his absence is not counted (Elo carries last season's strength). Fetch it close
   to tip-off: lineups and late scratches change after it. The availability rating itself is
   simple (Game Score, no defence or on/off), with settings fixed in advance, not tuned.
2. **Home advantage drifts.** Elo's home bonus is fixed (80 points, tuned on 2011-2018) while
   the home-win rate fell from about 59% to about 55% after 2018. A season-varying home
   advantage (`elo_logit_hfa`, `league_home_rate_prior`) was tested in the `strength` and
   `travel` families and not adopted. The families' post-2019 gains survive removing each
   season's mean home bias (the research report), so the drift is not what they pick up.
3. Short seasons (2019-20 bubble, 2020-21 72 games with few fans) are kept in training and
   scoring; BaseballModel isolates its 2020. A pre-registered candidate that drops them from
   training would settle it.
4. Team identity changes over the period are not mapped (IDs are stable; names and
   abbreviations can change).
5. Odds cover 2023-24 to 2025-26 only, moneylines only, with no opening line; 2026-27 needs a
   new pull. With three odds seasons, choose-then-bet has only two bet seasons, too few to
   tell a small edge from noise either way.
6. The three NBA Cup finals are in `silver.games` but have no close (`has_close` false): the
   odds pull was made before they were loaded, so it skipped their days. Three game days would
   fill them (a new pull, which spends credits).
7. The base game logs give player minutes as whole numbers, so a team's player minutes can sum
   to 240 ± 4; the advanced log's fractional minutes are not used for expected minutes. Nine
   fringe player-seasons (1-7 games each) have no bio row, so their age, height and experience
   are missing from the roster columns.
