# NBA — Architecture

Predicts **NBA home-team win probability** before tip-off (2011-12 onward, about 20,500 games).
Models are judged by **Brier score** under season-by-season walk-forward validation, and chosen
on early seasons then confirmed on later ones, the protocol of BaseballModel.

It is built on BaseballModel's structure: a layered DuckDB warehouse that is the single source of
truth, thin loaders that bring external data into `bronze` once, and every later step derived
inside the database. This document is the only documentation; each module is described by its
row in §2 and its tables in §3.

**Status (2026-12-21):** every layer is built. The adopted model (`all columns C=0.001`, an
Elo-anchored logistic regression on all 135 planned columns, adopted by the owner's decision; §7)
beats Elo alone in 7/7 selection seasons and 7/7 confirmation seasons. From 2026-11-04 it was
`all columns C=0.01`, and before that `availability C=0.1` (12 inputs), which remains `win_model.FAMILY_BASELINE`: the base of the feature-family experiments and the
"earlier model" on the betting dashboard. Older §7 entries that say "the adopted model" mean
the model adopted at the time. The model predicts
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

The Odds API (historical moneylines, 2020 bubble to 2026-27 so far)
  src/odds/odds_api_pull.py  ──► data/raw/odds_api/nba_h2h_moneyline_2023_2025.jsonl (spends credits)
  src/odds/odds_api_load.py  ──► bronze.odds_api_snapshots, silver.odds_api_events,
                                 silver.odds_api_h2h_prices
  src/odds/odds_api_match.py ──► silver.odds_api_event_games   (event -> game_id, by bronze.nba_schedule)
  src/odds/odds_api_close.py ──► silver.odds_api_close_h2h → gold.odds_api_close_by_game
                                 → platinum.game_odds   (benchmarks only, never model inputs)

The Odds API (historical player props: points, rebounds, assists, PRA; 2023-05-03 on)
  src/odds/odds_api_props_pull.py    ──► data/raw/odds_api/nba_player_props_2023_2025.jsonl (spends credits)
  src/odds/odds_api_props_load.py    ──► bronze.odds_api_player_prop_snapshots,
                                         silver.odds_api_player_prop_prices
  src/odds/odds_api_props_players.py ──► silver.odds_api_player_prop_players   (name -> NBA player_id)
  src/odds/odds_api_props_close.py   ──► silver.odds_api_player_prop_book_lines (each book's main line)
                                         → platinum.player_prop_lines (consensus close + settlement;
                                           a benchmark, never a model input)

Player props (points, rebounds, assists, PRA; a player's stat as a negative binomial)
  bronze.nba_player_game_log / _advanced / _bio, silver.injury_absences, gold.team_* tables
        │  src/features/team_allowed.py, src/features/player_game_features.py
        ▼
gold.team_allowed           what each defence allows per 100 possessions (rebounds, assists, ...)
gold.player_game_features   one row per (game, player): his state from earlier appearances only
        │  src/warehouse/player_platinum.py
        ▼
platinum.player_game_features   the gold rows + the moneyline model's team columns (Elo, pace,
                                rest, availability) from the player's side
platinum.player_training_set    played rows with the labels (view);  platinum.player_inference_set
meta.player_feature_columns     the pre-tip-off allowlist for player inputs
        │  src/modeling/prop_model.py (choose, confirm, book), prop_predict.py, prop_backtest.py
        ▼
data/models/props/<market>/     saved walk-forward runs;  meta.prop_model_runs …;  meta.player_prop_predictions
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
| 4a | `$PY -m src.features.team_bayes` | `gold.game_kalman` (after step 4; `--tune` sweeps its variances) |
| 5b | `$PY -m src.features.player_availability` | `gold.team_availability` |
| 6 | `$PY -m src.warehouse.warehouse --layers platinum` | `platinum.game_features`, the allowlist and the views |
| 5c | `$PY -m src.features.schedule_context`, `strength_variants`, `standings`, `team_style`, `roster_detail`, then `game_context`, then `league_trends` | the family tables (after `fetch_advanced_logs` for style and roster); `gold.league_trends` reads `gold.game_context` |
| 6a | `$PY -m src.features.team_allowed`, then `$PY -m src.features.player_game_features` (after 5b and 5c), then `$PY -m src.features.position_allowed`, then `$PY -m src.features.player_bayes`, then `$PY -m src.features.player_extra`, then (after step 6) `$PY -m src.warehouse.player_platinum` (after 6) | `gold.team_allowed`, `gold.player_game_features`, `gold.player_extra_features`, `platinum.player_game_features`, `meta.player_feature_columns` and the two player views |
| 7 | `$PY -m src.warehouse.warehouse --check` and `--validate` | read-only checks |

The odds, after a pull (and after step 2 for every season the pull covers, since matching reads
the schedule): `$PY -m src.nba.fetch_schedule --seasons 2023 2024 2025 2026`, then
`$PY -m src.odds.odds_api_load`, `$PY -m src.odds.odds_api_match` and
`$PY -m src.odds.odds_api_close`. None spends credits; the load rebuilds its tables from the file
(about 15 seconds). The player props, after their pull and after the closing lines (the load reads
`gold.odds_api_close_by_game`; the matcher reads `silver.games` and the player game logs):
`$PY -m src.odds.odds_api_props_load`, then `$PY -m src.odds.odds_api_props_players`, then
`$PY -m src.odds.odds_api_props_close` (the closing lines; it also reads the player game logs).

Each build takes seconds; quality gates run on every build and a failure stops it. A builder runs
in one transaction (`warehouse_meta.atomic_build`): a failed gate or error rolls its tables back,
so the last good tables stay in place for the next reader, and the failed outcomes are still
written to `meta.dq_results`. Build into a copy first when changing a builder:
`NBA_WAREHOUSE=/path/copy.duckdb`.

### Daily update

Steps 1 (`--seasons 2026`), 2, 3, 4, 5, 5a, 5b, 6 and 6a in order, with the game-detail,
tracking and injury-archive downloads and the research tables built on them (§2,
`daily_update.py`), then `$PY -m src.modeling.predict`. The game logs only add new games, except a game stored mid-game
(no result), whose rows are replaced by its final box score, and the advanced logs leave a game out
until it has a result; the schedule is replaced, so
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
:45) from 15:15 to 22:45 a new injury report and predictions from the four logged models (adopted, lineup-14, availability and
every column at C=0.01) for the next two dates with
games (about two minutes a run). Tip-offs fall on :00 and :30, so each hour from 6 to 1 before
tip-off has a prediction made before it, and the last one is 13-15 minutes before tip-off;
games that tip off before 3 PM (weekend afternoons) get their last prediction the evening
before. To wake a sleeping laptop for the window: `sudo pmset repeat wakeorpoweron MTWRFSU
14:20:00` (one repeating wake time is allowed; `sudo pmset repeat cancel` removes it). A sleeping Mac runs a missed job on waking; logs are in `data/logs/`.
At 23:00 `com.nba.backup` copies the warehouse and `data/raw/` to R2 (`src.core.data_sync push`).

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
| `duckdb_queries.py` | `query_row`, `qualified_table_exists`, from the shared package `sports_core` (`~/sports-core`, used by BaseballModel, NBA and NFL since 2026-12-23). After a change there: `/Library/Frameworks/Python.framework/Versions/3.12/bin/python3 -m pip install --no-deps ~/sports-core`, and the same with `.venv/bin/python`. `config.py`, `modeling/calibration_metrics.py` and `modeling/model_runs.py` use it too. |
| `http_client.py` | `RetryPolicy` and `with_retries` from `sports_core`, used by every downloader. |
| `arenas.py` | Hand-built arena table: each team's arena by season (Golden State 2019, the Clippers 2024, Detroit 2017, the Nets 2012, Toronto in Tampa for 2020-21), coordinates, time zone, altitude; the neutral venues; conferences and divisions; `miles_between`. |
| `frames.py` | `records`: DataFrame rows as typed dicts for the builders that walk games one by one. |
| `data_sync.py` | Backs up to and restores from the R2 bucket with `rclone` and `zstd` (both installed outside pip): the warehouse as dated compressed snapshots (3 kept), `data/raw/` and, with `--include-models`, `data/models/` as files. `NBA_DATA_REMOTE` (default `R2:nba-data`). Never syncs or removes backed-up raw or model files; only snapshots past the newest 3 are pruned. |

### Warehouse (`src/warehouse/`)

| Module | Role |
|---|---|
| `warehouse.py` | `connect`, `bootstrap` (schemas, macros `safe_div`, `american_to_prob`, `american_to_decimal`, `possessions`); the silver builds (`silver_games_select`, `silver_team_game_select`, `silver_upcoming_games_select` and their gates); the game spine shared by the gold builders (`game_spine_sql`, `load_game_spine`: played games then upcoming ones); the platinum build (`game_features_select`, `feature_columns` — the allowlist by provenance — and `create_serving_views`); table contracts and the CLI (`--layers`, `--auto`, `--list`, `--check`, `--validate`). `connect` waits out a file lock held by another process (the scheduled jobs and a notebook share the file): `LOCK_RETRY`, 10 tries over about 3 minutes, then `WarehouseLockedError`. |
| `game_day_jobs.py` | Schedules the game day on this Mac with launchd (`--install`, `--status`, `--remove`): `com.nba.stay-awake` (`caffeinate -i -s` from 14:25 to 23:15), `com.nba.daily-update` at 14:30 and `com.nba.log-predictions` every half hour (:15, :45) from 15:15 to 22:45 (`predict --refresh-injuries --days 2 --model` the four logged models, `LOGGED_MODELS`) and `com.nba.backup` at 23:00 (`data_sync push`); output to `data/logs/<label>.log`. |
| `daily_update.py` | The README §1 daily update as one call (`run_daily_update`, CLI `python -m src.warehouse.daily_update [--skip-fetch]`): the game-log, schedule, advanced-log and ESPN injury fetches, then silver, every gold builder in order, platinum, the odds match and close and the prop players and closing prop lines (they read the refreshed schedule and box scores; no credits) and a final check (`check_update_tables`), each step an existing module's `main`; stops at the first failing required step and reports a table of step, status and seconds. The research tables' steps are optional (`Step.required=False`: the detail downloads, `game detail`, `tracking box scores`, `parse injury archive`, `injury archive`, `game_officials`, `team_rapm_variants`, `team_pbp_strength`, `player_tracking`): one that fails is logged, reported as `incomplete` and stops nothing, since no adopted model reads its table. Each fetch step declares the bronze tables it writes (`fetched_tables`), which must be timed sources in `as_of`. A step that raises (a failed gate, a locked warehouse) is logged with its traceback and reported as `failed`, like a non-zero exit. The final check prints `warehouse --check` but fails only for a stale table built by a required step (`warehouse_meta.stale_among_builders`). `game detail` reloads only the current season (`load_game_detail --seasons`): older seasons do not change, and a change to the loader's code needs a full `load_game_detail` by hand. Two optional downloads feed these tables: `fetch game detail` (play-by-play, rotation, summary and tracking of every played game not saved yet; it runs after silver, which says which games were played) and `fetch injury archive` (the official reports up to now), followed by `parse injury archive` (only the new PDFs) and `tracking box scores` (`load_tracking`). Each download stops after `MAX_MINUTES` and resumes the next day, so a blocked site cannot run into the 15:15 predictions. `--skip-fetch` leaves both out. `refresh(mode)` is the prediction notebook's choice: `"full"` the whole update, `"none"` nothing, and `"injuries"` the `INJURY_REFRESH_STEPS` (as the half-hourly predictions run; they include every table whose inputs they rebuild, so none reads as stale between updates; the fit caches make `team_rapm` and `team_rapm_variants` a matter of seconds) when `full_update_ran_on` holds, else the whole update. That needs the latest whole update to have finished today (US Eastern) and every game scheduled yesterday (not `PPD` or `CNCL`) to have its result. The whole update records `started` in `meta.ingest_log` (source `daily_update`) and `finished` only if it fetched and every step succeeded, so a failed, interrupted or `--skip-fetch` run does not count. |
| `warehouse_meta.py` | `meta` schema: build provenance (`TableBuild`, `record_build`, `materialize_table`), freshness, ingest log, data-quality rules; the fetch stamp (`FETCHED_AT`, `add_fetched_at`, `utc_now`) and `to_utc_column` (a naive local time column to UTC in place). `atomic_build` (decorator on every `build_*`: one transaction per build, rolled back on a failed gate or error; a nested build joins the outer transaction) and `materialize_frame` (`materialize_table` from a DataFrame). |
| `as_of.py` | When each game-day input was updated. `GAME_DAY_SOURCES` registers every table that can change on a game day with its time column (`fetched_at`, `snapshot_ts`, `predicted_at`, `loaded_at`); `timing_issues` (part of `--validate`) flags a missing or non-`TIMESTAMPTZ` time column, rows without a time that are not legacy (dated before `STAMPED_SINCE`, 2026-10-31), times in the future, predictions made at or after tip-off or before their inputs; `coverage_issues` flags a daily-update fetch that writes an unregistered table; `timing_report` (in `--check`); `latest_input_time`; `prediction_at_lead` (each game's latest prediction made at least N minutes before tip-off). |

| `player_platinum.py` | The player prop platinum layer, kept out of `warehouse.py` (an edit there makes every gold table stale): `platinum.player_game_features` (the gold player rows joined to the moneyline model's team columns from the player's side: `team_*`, `opp_*`, `allowed_*`, Elo win probability and gap, pace, rest, availability, standings; the moneyline close is never joined), the allowlist `meta.player_feature_columns` (`player_feature_columns`: identifiers plus every builder column, never `played`) and the views `platinum.player_training_set` (played rows plus the labels `pts`, `reb`, `ast`, `pra`, `min_actual`, `overtimes`, read from the box score inside the view) and `platinum.player_inference_set`. CLI `python -m src.warehouse.player_platinum`. |

### NBA stats API (`src/nba/`)

| Module | Role |
|---|---|
| `stats_api.py` | Fixed facts: season labels (`2024` → `"2024-25"`), season types (the play-in from 2020-21 and once in the 2019-20 bubble; the NBA Cup final, `IST`, from 2023-24), the game-id digit of each type (a log keeps only its own type's games), game-id format. `season_on(day)`: the season in progress on a date (October starts a season), which sets `CURRENT_SEASON`. |
| `fetch_game_logs.py` | Loads `leaguegamelog` (one request per season, season type and kind) into the two bronze game-log tables. Payloads are validated by Pydantic; columns are cast to declared types; extra API columns are dropped and logged; a missing one fails the load. Loads are keyed and idempotent, except that a game stored without a result (fetched while it was being played: the box score so far, no `wl`) has all its rows replaced once a fetch has the result (`unfinished_games_sql`; 2026-11-03). |
| `fetch_advanced_logs.py` | Season-wide `TeamGameLogs` (Advanced, Misc, Scoring) and `PlayerGameLogs` (Advanced): one request per season, season type and measure (about 175 for 2010-2026), into `bronze.nba_team_advanced`, `_misc`, `_scoring` and `bronze.nba_player_advanced`; `LeagueDashPlayerBioStats` into `bronze.nba_player_bio` keeping only age, height, weight and draft (its season stats sum the whole season and would leak). Declared columns, keyed idempotent loads. |
| `fetch_schedule.py` | Loads `scheduleleaguev2` into `bronze.nba_schedule`: every game of a season with its status, tip-off time (UTC), teams, arena and `isNeutral`. A snapshot: loading a season replaces its rows in one transaction. |
| `fetch_game_detail.py` | Per-game `PlayByPlayV3`, `GameRotation` and `BoxScoreSummaryV3` for every played game (ideas 1, 2, 4, 6, 20, 21; about 62,000 requests, about 20 hours at one a second), and on request `tracking`, `hustle` and `matchups` (ideas 5, 7, 8). Each response is saved as sent (without `nba_api`'s parser, which fails on a summary with no arena) as gzipped JSON under `data/raw/game_detail/<season>/` and never fetched again, so a rerun resumes; the game ids are read once, read-only, so the pull never holds the warehouse. A response with no data is not saved, so the next run asks again. Stops after 10 failed requests in a row or `--max-minutes`. Started 2026-12-02; the daily update runs it for the three first-pass endpoints and `tracking` (`hustle` and `matchups` stay by hand: no table is built from them). |
| `game_detail_parse.py` | Pure frames from the saved responses: plays (elapsed tenths since tip-off, scores filled forward, including the 0-0 that older seasons put on plays without a score; shot x, y and distance), rotation stints (zero-length repeats dropped; the player's first and last name), and the summary's attendance, arena, national TV, officials and period scores. Feed quirks handled: team turnovers (shot clock, 8 seconds) carry the team's id as the player and get their team; a blank `Free Throw 2 of 2` that repeats the next row is dropped; plays keep the surname (`player_name`) and the initialed name descriptions use when a surname is shared (`player_name_i`, `S. O'Neal`). |
| `load_game_detail.py` | Loads the saved files into `bronze.nba_pbp`, `nba_rotation`, `nba_game_summary`, `nba_officials`, `nba_period_scores` and `silver.stints`, one season per transaction (`atomic_build`), replacing the season's games. A load of some seasons renews the build record of `silver.stints` only if the other stored seasons were loaded by the same code; the bronze records are always renewed. Gate: at least 98% of a season's games have stints with five a side whose points add up to the final score in `silver.games`. Run outside the game-day window. Its six tables have `WAREHOUSE_CONTRACTS` entries (added with the first load, 2026-12-04). Every season 2010-11 to 2026-27 loaded (20,551 games). Scores are matched by team, since at a neutral site the rotation's home team can be `silver.games`' away team (ten games, 2024-25 on); five saved responses are empty at the source (rotations of 0021000384 and 0021400968, summaries of 0022500259-61). |
| `load_tracking.py` | Rebuilds `bronze.nba_player_tracking` from the saved tracking box scores (`fetch_game_detail --endpoints tracking`, 2013-14 on): one row per game and player with minutes, rebound chances, touches, passes, secondary and free-throw assists, contested and uncontested shots, rim defence, distance and speed. The box score has **no potential assists, drives or contested rebounds**. Gates: 99.5% of rows have a box-score line and 98% of those agree on assists. Checked 2026-12-07: no duplicate rows; every played box-score line 2013-14 to 2025-26 covered with the same assists (98.5% of 2026-27, whose later games are not pulled yet). About 60 games from 2013-14 to 2023-24 are recorded as all zeros. Levels move: rebound chances per 36 go from 13.6 (2013-14) to 9.8 (2025-26), where 755 games from mid-November to late March sit far below the rest, so compare players within a game (`features.player_tracking`). Not in the daily update. `python -m src.nba.load_tracking`. |
| `fetch_season_detail.py` | Season dashboards saved as raw JSON (ideas 9, 10, 13, 22, 24, 25): rim protection under 6 feet, five- and two-man lineups, each team's roster and coaches, the G League's player logs, combine measurements and Synergy play types (2015-16 on); 1,123 requests for 2010-2026. Season totals, so features read an earlier season. `--only roster` fetches only the rosters (30 a season), `--refetch` fetches saved files again (the current season's rosters change). Run after `fetch_game_detail`, never beside it. Pulled 2026-12-04 (0 failed). Checked against the box scores: the team play types sum to 99.5-99.8% of each team's points (the player rows to 92-98%: low-volume players are left out). Empty by design: rim protection before 2013-14 (tracking), the player rows of four defensive play types (Cut, Misc, OffRebound, Transition), the G League before its regular season. The lineup dashboards stop at 2,000 rows (the most-used units: 33-70% of a team's minutes), so they are partial; nothing reads them, and `silver.stints` gives every lineup, game by game. |
| `load_team_rosters.py` | The saved `CommonTeamRoster` responses into `bronze.nba_team_rosters` (`atomic_build`): every team's players by season, the season's last roster (the current season's as saved, `saved_at`). It names players no box score has yet, a rookie hurt all season (Chet Holmgren in 2022-23) or this season's players before their first game, for `load_injury_reports`' matching; never a feature. Gate: all 30 rosters of every season saved, every player with an id. |
| `fetch_injury_reports.py` | The league's official injury-report archive (ideas 3 and 51). Until 21 December 2025 the league published hourly (`Injury-Report_<date>_<HH>PM.pdf`), and this saves each hour from 10 AM to 9 PM Eastern, 2020-21 on; from 22 December 2025 it publishes every 15 minutes (`..._<HH>_<MM>PM.pdf`), and on those days this saves every quarter-hour from 10 AM to 11:45 PM, so the report 15 minutes before each tip-off is there (idea 51, late scratches). Saved under `data/raw/injury_reports/<season>/<date>_<HH>.pdf` on the hour and `<date>_<HH>_<MM>.pdf` otherwise. A missing file (403) leaves a `.missing` marker (never for today or later) and never counts as a failure; a day with no 5 PM or 1 PM report is marked `.noreport`. A CDN, so it may run beside the stats.nba.com pulls. Started 2026-12-02. |
| `injury_report_parse.py` | Pure rows from a report's text lines: date, time, matchup and team carried forward across lines and pages, `Last, First` + status as a player row, `NOT YET SUBMITTED` as a team row, anything else the wrapped end of a reason. The report's time as of comes from its header (the `_05PM` file is stamped 05:30 PM), never the file name. `extract_lines` reads a PDF with `pdfplumber`, splitting words at 1.5-point gaps; `layout_lines` rebuilds each table row from word positions (a wrapped cell is centred on its row, so its first line sits above the player's name: each word goes to the row whose status is nearest), using the first page's columns on later pages, which print no headings. On all 15,036 reports it gives PDFKit's 1,197,436 rows (PDFKit is wrong on 20 `NOT YET SUBMITTED` rows; 1,023 reasons differ by a space). |
| `load_injury_reports.py` | Two steps. `--parse` reads every PDF into `<season>/parsed.parquet` with the warehouse closed (about 35 minutes), naming each file that fails (no header, or a header dated unlike the file) in `failures.txt`. `--new-only` keeps the rows already parsed and reads only new and failed files (the daily update's way); after a change to the parser, parse everything. The load then rebuilds `bronze.nba_injury_reports` (`atomic_build`) in seconds: NBA player ids by name (as the ESPN report is matched, against players of the season and the two before it, since a player hurt all season is in none of its box scores, then against those seasons' rosters (`bronze.nba_team_rosters`) for players with no game in them: on the hourly reports 97.6% of the 1.07 million listings match on box scores alone; with the rosters, 99.26% of the 1.82 million listings loaded (quarter-hour reports included, 2026-12-04) match, 99.0% in the worst season; the rest are mostly two-way players gone before the season's last roster), and each game's tip-off from `bronze.nba_schedule`, since the report prints times without a.m./p.m. (the printed one is kept as `report_tipoff_utc`). Gate: at most 0.5% of a season's files failed. Needs `pdfplumber`; load outside the game-day window. Its `WAREHOUSE_CONTRACTS` entry was added with the first load (2026-12-04). |

### Basketball-Reference (`src/bbref/`)

| Module | Role |
|---|---|
| `fetch_bbref.py` | Pages saved as gzipped HTML under `data/raw/bbref/<season>/` (ideas 11, 12, 14, 54): each season's transactions, each team-season page (its salaries table) and the draft that followed. One request every 4 s (the site's crawl delay is 3 s and it blocks faster clients), stopping at the first 429; a 404 leaves a `.missing` marker, except in the current season, whose pages still change: `--refresh-current` fetches them again. 544 pages for 2010-2026. The sites send no character set; pages saved before 2026-12-03 were decoded as ISO-8859-1 (`GinÃ³bili`), and `read_page` undoes that exactly (866 of 1,178 pages). |
| `parse_bbref.py` | Frames from the pages: transactions (kind, including G League assignments and recalls; contract type; teams from and to as NBA abbreviations; Basketball-Reference player id; suspension games), with trades read clause by clause (`The A traded X to the B for Y`: X from A to B, Y from B to A, one clause per team in a multi-team trade; players named only for the pick they became are left out: 98.9% of traded players next play for the receiving team when nothing else moved them first). The site lists suspensions for 2013-14 and 2018-19 on only. Also salaries (the `salaries2` table, served inside an HTML comment) and draft picks (slot, team, player, college). |
| `fetch_college.py` | For every drafted college player, his Basketball-Reference page and the Sports-Reference college page it links to (ideas 23, 44; the college address cannot be guessed from the name), and `college_seasons` for its per-game table. Run after `fetch_bbref`. |

### Odds (`src/odds/`)

| Module | Role |
|---|---|
| `odds_api_pull.py` | Pulls historical moneyline odds from The Odds API (`basketball_nba`, market `h2h`) at seven US books (DraftKings, FanDuel, BetMGM, Caesars, BetRivers, Fanatics, Hard Rock: one region, 10 credits a request), one snapshot every hour of the New York day on every game day in `silver.games` for `--seasons` (default 2023-24 to 2025-26: 631 game days, 15,144 requests, 151,440 credits; the NBA Cup finals and All-Star games are not in `silver.games`, so their days are skipped). Writes `data/raw/odds_api/nba_h2h_moneyline_2023_2025.jsonl`, one `{requested, remaining, snapshot}` record per hour. Spends credits and is run by hand with `ODDS_API_KEY` set in the terminal; `--dry-run` prints the cost. Resumable, with a credit reserve (`--reserve`, default 1,000) and a bounded number of requests in flight. `--since` (default 2020-06-06, when the provider's history starts) skips earlier game days, so `--seasons 2019,2020,2021,2022` pulls the 2020 bubble to the 2022-23 Finals (675 game days, 16,199 requests, 161,990 credits). Moved from BaseballModel on 2026-10-26. |
| `odds_api_props_pull.py` | Pulls historical player prop odds (BaseballModel's pitcher-prop spec): one request per game to the event-odds endpoint, for every game in `gold.odds_api_close_by_game` (2023-24 to 2025-26: 3,959 games), from the event its closing moneyline came from, at 0 (the close: one second before the scheduled tip-off), 30, 60, 90, 120, 150 and 180 minutes before tip-off; all closes are fetched first, then each earlier offset. `--markets` (required) takes keys from `STANDARD_MARKETS` (the 23 standard player markets; no alternates, no DFS-only fantasy points) or `standard`. Same seven books; at most 10 credits per market per request (27,713 requests: 277,130 credits per market for all offsets, 39,590 at the close only); each record keeps the billed credits (`x-requests-last`) and the markets it asked for, so a later run with other markets adds to the file without refetching. `--probe N` asks for the close of N games spread over the seasons into `nba_player_props_probe.jsonl` and logs, per market, how many games and book listings came back. `--since` (default 2023-05-03, when the provider's player-prop history starts) skips earlier games by New York tip-off date. Writes `data/raw/odds_api/nba_player_props_2023_2025.jsonl`; a 404 is recorded and not retried; resumable, with a credit reserve. Loaded by `odds_api_props_load.py`. |
| `odds_api_load.py` | Loads the pull file into `bronze.odds_api_snapshots` (one row per instant, snapshot JSON as text), `silver.odds_api_events` (one row per event listing) and `silver.odds_api_h2h_prices` (one row per instant, listing, book and outcome; `outcome_side` home/away by the feed's names). A listing repeated in one snapshot is kept, numbered by `copy_no`. Rebuilt from the file on every run. Staging checks refuse a duplicate key, a missing or non-American price, an outcome naming neither team, a book without one home and one away outcome, or listing counts that disagree with the snapshots; nothing is published then. |
| `odds_api_match.py` | Matches each event to a `game_id` against `bronze.nba_schedule` (regular season, play-in, playoffs and the NBA Cup final): teams mapped to ids by name (`TEAM_NAME_ALIASES`: the Odds API's "Los Angeles Clippers" is the NBA's "LA Clippers") and compared as an unordered pair, the event's New York date first and one day either side second, one event per game (closest start, then the agreeing orientation, then the most listings). Roles: primary, secondary (a further event of a taken game), unplayed, unmatched (with a reason). Writes `silver.odds_api_event_games`. |
| `odds_api_close.py` | Closing moneylines (BaseballModel's rule on an hourly grid): cutoff = the scheduled tip-off; the primary event's latest snapshot before it, another event's if that is more than 90 minutes early; each book's latest row, or its last valid row within 90 minutes (`fallback`); valid = both prices American and implied probabilities summing to 1.00–1.10; usable = valid, at the game's close snapshot, within 90 minutes, and within 0.05 of the median no-vig probability of the game's books (with at least three books). Home and away by team identity, following `silver.games` for a played game (§5). `build_book_closes(connection, lead_minutes)` moves the cutoff earlier, giving each book's last price at an hour before tip-off by the same rules (the dashboard); lead 0 is the stored close. Consensus = median across usable books of the no-vig home probability and of each side's decimal odds. Writes `silver.odds_api_close_h2h`, `gold.odds_api_close_by_game` and `platinum.game_odds`. `platinum.game_odds` starts at the first day with a close, so a covered season that began before the odds did (2019-20, whose history starts at the bubble) does not count its earlier games as missing closes, and it ends at the last pulled snapshot (the pull is run by hand), so games tipping off after it are left out until the pull reaches them rather than failing the coverage gate. Gates: at least 99% of those played games have a close, one row per game and book, probabilities inside (0, 1), every usable close before the cutoff. |
| `odds_api_props_load.py` | Loads the props pull file into `bronze.odds_api_player_prop_snapshots` (one row per request: game, event, offset, the markets asked for, cutoff, status, snapshot times, credits, snapshot JSON as text; a 404 keeps its row with empty snapshot columns) and `silver.odds_api_player_prop_prices` (one row per request, book, market and outcome: `player_name`, `outcome_name` Over/Under, `point`, `price`, `outcome_index`, `line_copy` numbering a line a book lists twice, `paired` when both sides of the player, line and copy are listed). Only the 18 Over/Under markets load; a Yes/No market (first basket, double double), a market that was not asked for, an outcome without a player or a line, or another event's snapshot stops the load. Games come from the records (`game_id`), so no matching step. Rebuilt from the file on every run, in one transaction after staging checks: a duplicate request or price key, a status other than 200/404, a snapshot at or after the cutoff or after the requested time, a non-American price, prices without a 200 request, a game with two events or with no closing moneyline. |
| `odds_api_props_players.py` | Matches each (game, book name) in the prop prices to an NBA `player_id` within the game: the box score's players (`played_in_game`, including those who never left the bench), then players of either team that season (`team_season`), then the same two pools by last name and first initial or swapped names (`_loose`), then any player that season (`league_season`). Names lose accents, punctuation, suffixes and middle initials; `FEED_ALIASES` holds feed spellings none of that reaches. A name two players fit is left `ambiguous`, one no pool fits `unmatched`; neither gets an id. Writes `silver.odds_api_player_prop_players` with `team_id` (when in the game's box score) and `played_in_game` (minutes above zero). |

| `odds_api_props_close.py` | The closing prop line of each (game, player, market), a benchmark: each book's offset-0 snapshot if at most 30 minutes old (else its offset-30 or 60 snapshot if at most 90, flagged `fallback`); only matched players on the game's teams; paired prices of at most ±1000 with an overround of 1.00 to 1.20 (a line listed twice keeps the lowest overround); each book's main line is the one nearest a coin flip (resolves BetRivers' ladders); the consensus is the line most books call main (ties: nearest the median, then the lower), with the median no-vig P(over) of the books at it and any book over 0.15 away flagged `outlier`. `silver.odds_api_player_prop_book_lines` and `platinum.player_prop_lines` (median and best prices, `played`, `actual`, `outcome` over / under / push / void). Gates: unique grains, P(over) inside (0, 1), every snapshot before its cutoff, 97% of priced and played player-markets covered. `rule_report` counts what each rule removed. |

### ESPN (`src/espn/`)

| Module | Role |
|---|---|
| `fetch_injuries.py` | Fetches ESPN's public NBA injuries feed (the NBA's official report refuses plain requests) into `bronze.espn_injury_reports`, one snapshot per fetch (`fetched_at`; a snapshot is stored once). Per player: ESPN's status (`Out` or `Day-To-Day`), note date, expected return date, the comment, and the designation parsed from the comment for a named game (`designation_for`: out / doubtful / questionable / probable, with the weekday it is about: same sentence first, then a weekday after it, then the nearest; "did not return" and "will not return", about a game already played, give none). |
| `injury_report.py` | Matches the latest snapshot to NBA players (`normalize_name`: no accents, punctuation or suffixes; first among players whose latest appearance was for that team, then a unique name league-wide) and decides the upcoming games each entry rules a player out of: `Out` — every game before the return date (all if none); out or doubtful for a named weekday — the team's game on that weekday's occurrence nearest the note's New York date (3 days either side: the note date is ESPN's last update, so a Monday update saying "out for Sunday's game" means yesterday), if not yet played; out or doubtful with no weekday — the next game if within a day. Questionable and probable count as playing. Writes `silver.injury_report` and `silver.injury_absences`. |

### Features (`src/features/`)

| Module | Role |
|---|---|
| `team_strength.py` | `gold.team_strength`: FiveThirtyEight-style NBA Elo (K 20, home advantage 80, none at a neutral site, margin-of-victory multiplier, one-quarter reversion to 1500 between seasons). One pass in game order: values are read before each game and updated after a played one; upcoming games update nothing. `--tune` sweeps the settings on 2011-2018 only. Gates: one row per game, probabilities inside (0, 1), mean rating near 1500. |
| `stints.py` | `silver.stints` (via `load_game_detail`): stretches with the same ten players, a new stint at every substitution and period start, with each side's points, FGA, threes, free throws, offensive rebounds, turnovers and possessions (FGA + 0.44 FTA − OREB + TOV). Points come from each play (`play_points`: a made shot's value, one for a made free throw), not from the rise in the running score: from 2016-17 the feed can list a free-throw pair's scores swapped or carry a stray score onto a row, and score differences then count points twice (14% of 2017-18 games missed the final score that way; the play rule misses none of 6,574 games in five seasons, 2026-12-04). A play logged at a substitution's instant counts for the lineup before it (as the NBA's plus-minus does: the free throws of a foul, technicals included), and a play after a period's `Start of` line for the new period's lineup. A game with any stint not five a side is skipped with a warning (87 games, 0.42%, whose rotation feed is broken at the source: other than five players on court for 20-48 sub-intervals, most from 2013 on, or an empty or one-team rotation). Also `starters` (in at tip-off; idea 2) and `label_events`. Tied to the box scores on every saved game, 2010-11 to 2026-27 (2026-12-04; 87 games give no stints): stints add up to the final score in every game but one (0022600265, the only unreconciled game: 20,731 of 20,732); team FGA, threes, free throws, turnovers and points match in 99.99-100% of cells per season, offensive rebounds in 96.1% (2018), 97.4% (2017) and 98.7-99.4% (2019-25), the stint count above the box score (+88 in 2017, +104 in 2018), so possessions run slightly low in 2017-18; player points, rebounds, turnovers, FGA and FTA in 99.8-100%, assists in 99.4-99.9%; player plus-minus matches exactly for 99.37% of player-games pooled (99.3-99.96% per season) except 2017-18 (97.1%) and 2024-25 to 2026-27 (98.2-98.3%). In 2017-18, 64 of the 145 games with a miss are the box score's own: the stints equal the rotation feed's point differential for every player. From 2024-25 the NBA's box credits a play logged after a substitution at the same instant (a free throw: when its foul was) to the incoming lineup; the play log's ordering did not change (a foul after the substitution at 0.4-0.7% of substitution instants, a free throw at 35-43%, every season). That rule would match 99.1-99.2% from 2024-25 but lose 0.9-1.4 points in each of the 14 earlier seasons (98.50% pooled), so stints keep one rule for every season (2026-12-04); player minutes are within 0.5; on-court points scored match the NBA's rating × possessions within a point for 99.7%; possessions run 1.6 a team-game above the NBA's count (a formula, not a play-by-play count). |
| `team_form.py` | `gold.team_form`: SQL windows over each team's games (frames end at `1 PRECEDING`; season windows reset each season). Season-to-date games, win %, net/offensive/defensive rating, a shrunk net rating (1,000 league-average possessions added), last-10 net rating, the four factors on offence and defence, pace, last season's net rating, rest days (capped at 7), back-to-back and games in the six days before. Rates come from summed counts; possessions are the average of both teams' estimates. Gates: two rows per game, rest in range, rates inside [0, 1], season openers have no history. |
| `player_availability.py` | `gold.team_availability`: one row per team-game (played and upcoming). Who plays is the players who appeared in the game (known at tip-off, as BaseballModel's posted lineups); how good and how much come only from earlier appearances: expected minutes (previous 10 appearances) and rating (Hollinger Game Score per 36 over the previous 82 appearances, any team, shrunk toward replacement 8.0 with 500 minutes). The pool is players whose latest appearance was for this team, this season, within 30 days; the rotation is pool players expected to play 15+ minutes, and only they count as missing (a deep-bench appearance depends on garbage time, hence on the score). Columns `rotation_size`, `available_strength` and `missing_strength` (Σ expected minutes / 48 × (rating − 8.0)), `missing_minutes`, `missing_players`. For an upcoming game, the players in `silver.injury_absences` count as not appearing (everyone, if there is no report). All settings fixed in advance, not tuned. Gates: two rows per game, a rotation for 98% of played team-games (all but season openers), no upcoming team-game missing more players than the injury report names. |
| `schedule_context.py` | `gold.team_schedule` (report rows 1-19): schedule fatigue (3-in-4, 4-in-6, road-trip and home-stand game, long breaks, back-to-back with travel, overtime minutes, season end) and travel (miles, time zones, body-clock tip hour, altitude, trip cities, the team's own home edge over two earlier seasons). |
| `strength_variants.py` | `gold.team_strength_variants` (rows 22-36, 95-97, 100): Elo momentum, Marcel prior (3 seasons, 5/4/3) and blend, opponent-adjusted (SRS-style) ratings from every opponent's rating *as of that date*, strength of schedule, form and luck, home/road splits, last margin. |
| `standings.py` | `gold.team_standings` (rows 87-92): the regular-season table as of the morning of each game: conference rank, games back of 6th, games remaining, clinched, eliminated, tank mode, play-in race. The table is carried forward a day at a time as arrays (`table_from_counts`, `table_values`); tied teams keep table order when the 6th and 10th places are read. |
| `team_style.py` | `gold.team_style` (rows 37-57): season-to-date advanced box (PIE, TS%, paint, fast-break, second-chance and off-turnover points, shot and assist mix) and shooting luck against the league's rates as of that date. |
| `roster_detail.py` | `gold.team_roster_detail` (rows 58-76, 99): on the availability module's rotation rows (`rotation_ctes`): star missing, top-2/top-3/starters/bench strength, on-court-net-rating strength, usage-weighted ORtg, continuity, new and rookie minutes, age, height, returning players, starters' recent minutes and back-to-back load, experience. The roll-up runs on arrays (`rotation_arrays`, `rotation_values`), summing in the same row order as before, so the table is unchanged bit for bit. |
| `game_context.py` | `gold.game_context` (game grain; rows 20-21, 77-86, 93-94, 98): the league's home-win rate over two earlier seasons and an Elo pass with a season-varying home advantage, pace and rebound/turnover/3-point/paint matchups, head-to-head, division/conference, both on a back-to-back, playoff series state, league scoring over 30 days. Each pair's meetings are grouped once (`meetings_by_pair`) and read as arrays. |
| `team_allowed.py` | `gold.team_allowed`: the opponent's rebounds, offensive rebounds, assists, three-point and free-throw attempts per 100 possessions, the assisted share of its field goals and the rebound chances (misses by both teams) per 100, each season to date and over the last 15 games (`_r15`). Frames end at `1 PRECEDING`; seasons reset. |
| `player_game_features.py` | `gold.player_game_features`: one row per (game, player), played and upcoming. Played games hold every appearance with minutes (the one same-game fact, as in `team_availability`); upcoming games hold the team's pool (latest appearance for the team this season within 30 days) minus `silver.injury_absences` and minus players whose current-season bio team is another team. Every value is read by an ASOF join from the player's latest appearance *before* the date: minutes (`exp_min` over 10 appearances, 3/5/20, spread, trend), per-game means over 5/10/20, per-36 rates (season shrunk to career by 250 minutes, career shrunk to the league's running rate by 500), spread over 20, usage / rebound / assist percentages over 20, Game Score rating, rest and games missed, tenure, projected starter and ranks among the rotation, the minutes, usage and production vacated by rotation teammates who are out, bio (`experience_years` counts from the draft year, or from the first season played for an undrafted player). Minutes and the bio are read through `player_sources`. Prop prices never decide who is a row. |
| `player_sources.py` | How the player builders read two bronze sources: `played_minutes_sql` (the advanced log's fractional minutes, or the box score's when the advanced row is missing or more than 5 minutes off, as in Devin Booker's 0.0-minute advanced row on 2026-10-26) and `player_bio_sql` (the bio with a draft number of 0 and a draft year before age 17 set to `NULL`). Used by `player_game_features`, `roster_detail`, `odds_api_props_close` and `player_platinum`. |
| `position_allowed.py` | `gold.team_allowed_by_position`: one row per team-game and position bucket (guard ≤ 6'5", wing 6'6"-6'9", big ≥ 6'10", by height): the season-to-date mean of what players of that bucket scored, rebounded and assisted above their own 20-game form against this defence, in earlier games only, shrunk toward 0 by 50 player-games (`pos_pts_allowed`, `pos_reb_allowed`, `pos_ast_allowed`, `pos_player_games`). Joined into the player rows as `opp_pos_pts`, `_reb`, `_ast`, `_pra`. |
| `league_trends.py` | `gold.league_trends` (game grain; the 200-ideas report's ideas 100 and 118, 2026-11-16): the league's home margin and home-win rate over the last 500 and 1,230 played home-venue games (`league_home_margin_g500`, `_g1230`, `league_home_win_g500`, `_g1230`), and `gold.game_context`'s seven era-drifting level inputs (`ERA_COLUMNS`: pace product, the five style matchups, league offensive rating) as z-scores against the 1,230 played games before (`<column>_era_z`). Every window ends on the day before the game. Joined into `platinum.game_features` as it is. `python -m src.features.league_trends` (after `game_context`). |
| `team_bayes.py` | `gold.game_kalman`: team strength as a **Kalman filter on the scoring margin** (one row per game, played and upcoming). The state is every team's strength in points above average plus the home advantage, with their joint covariance; a played game is one noisy observation of `home advantage + strength(home) − strength(away)`; strengths drift per game (`process_variance`), shrink toward 0 and widen between seasons (`season_carry`, `season_variance`), and the home advantage is a state of its own. Read before each game, updated after it, an upcoming game updates nothing (as for Elo). All of a day's games are read from the state at the start of the day and then updated in order: the games share the home advantage and, through the covariance, the strengths, so a game read after another one's update would see that game's result (the truncation check found it; 2026-11-03). Columns `kalman_strength_diff`, `kalman_sd_diff`, `kalman_home_adv`, `kalman_margin`, `kalman_margin_sd`, `kalman_logit`, `kalman_prob_home`. `--tune` sweeps the variances on 2011-2018 (Brier). `python -m src.features.team_bayes`. |
| `player_bayes.py` | `gold.player_bayes_rates`: one row per `gold.player_game_features` row. **Gamma-Poisson belief per player and stat** (points, rebounds, assists per minute; `a` counts over `b` minutes of evidence, posterior mean `a / b`, standard deviation `sqrt(a) / b`), updated after each appearance with forgetting (`retention`) toward a prior worth `prior_minutes` minutes at the league rate of his height bucket in the previous season, and moved toward the new season's prior by `1 − season_carry` between seasons; vectorised over players by appearance rank. Columns `bayes_{pts,reb,ast,pra}_rate` and `_sd`, `bayes_evidence_min`; also `ewm_min_{3,7,15}` (exponentially weighted minutes, half-lives in appearances) and `h2h_*` (his counts and minutes against this opponent in earlier games, shrunk to his own rate by 150 minutes). `--tune` sweeps the three settings on 2011-2018. `python -m src.features.player_bayes`. |
| `player_extra.py` | `gold.player_extra_features` (the 200-ideas report's prop features, 2026-11-16): one row per `gold.player_game_features` row. **Who is out**: a rotation player of the team's pool (latest appearance for this team, this season, within 30 days, `exp_min` 15+) with no row for the game, the availability rule's one same-game fact. `vac_min_same_bucket` (idea 123: the absentees' expected minutes in his height bucket); `ww_min`, `ww_pts`, `ww_reb`, `ww_ast`, `ww_games` (124: his earlier games this season for this team split by whether each of tonight's absentees missed them, the difference of his means shrunk by `n / (n + 5)` and summed over the absentees; integer sums so the 20-million-row grouping is exact without an `ORDER BY`); `role_shift`, `role_run` (132: last 3 appearances' minutes minus the 10 before, and how many recent appearances in a row sit 5+ minutes from that level); `fg2_pct_stab`, `fg3_pct_stab`, `ft_pct_stab`, `pts_comp_per36`, `pts_comp_proj` (153/154: career percentages shrunk to the league's running rates with 300 / 750 / 100 attempts, and points rebuilt from last-20 attempt volumes). `games_since_return`, `last_absence_games` (128/47, added 2026-11-17: his appearances this season since the last one that followed 3+ missed team games, capped at 10, and that absence's length; group `return_ramp`). The context batch (added 2026-11-17): `mates_{pts,reb,ast}_proj` and `{pts,reb,ast}_share_proj` (141: his rotation teammates' projections in the game, last-10 per 36 else season else career times `exp_min`, and his share; group `competition`); `poss_per_min20`, `{pts,reb,ast}_per100_20`, `{pts,reb,ast}_poss_proj` (148: last-20 possessions per minute and rates per 100 possessions from `bronze.nba_player_advanced.poss`, and rate × possessions per minute × `exp_min`; group `per_possession`); `blowout_p`, `min_close`, `min_blowout`, `blowout_gap`, `script_min_adj` (125/133: P(\|margin\| > 20) from `gold.game_kalman` when built, his minutes over his last 82 appearances in games decided by 10 or fewer and by more than 20, each shrunk to his mean with 5 games, their difference, and P × difference; group `game_script`). DuckDB memory capped at 6 GB for the build. The truncation check matches it at all 8 default cutoffs (0 differing cells, horizon 0 days, as for the other tables that use who appeared). Left-joined into `platinum.player_game_features` (`OPTIONAL_JOINS`); feature groups `position_out`, `with_without`, `role_shift`, `shooting` (`EXTRA_GROUPS`). `python -m src.features.player_extra` (after `player_game_features`). |
| `player_tracking.py` | `gold.player_tracking_features` (200-ideas 138, 139, 2026-12-07): one row per `gold.player_game_features` row. Every rate is **his share against that game's total** (`sum(x) / sum(minutes × game_x / game_minutes)` over his last 20 tracked appearances, 1.0 = the average player on the floor), so a game whose counts are all scaled alike is unaffected; all-zero games are left out. The 2025-26 fault is not quite uniform: in the affected months bigs' rebound-chance index averaged 1.56 against 1.63 in 2024-25 and 2026-27, and guards' 0.70 against 0.65. Rebounding (139): `trk_{reb,oreb,dreb}_chance_idx`, `trk_reb_conv_idx` (rebounds per chance), `trk_exp_game_reb` (both teams' game rebounds over their last 15), `trk_reb_proj`. Playmaking (138, passing as the stand-in for potential assists): `trk_touch_idx`, `trk_pass_idx`, `trk_ast_per_pass_idx`, `trk_hockey_ast_idx`, `trk_mates_efg` (rotation teammates in this game, from earlier shooting), `trk_ast_proj`. Also `trk_open_shot_idx`. Earlier dates only (plus who appears, for `trk_mates_efg`); passes `truncation_check` at the 8 default cutoffs, and on the first game day after each, every column but `trk_mates_efg` is unchanged (2026-12-07). Left-joined into `platinum.player_game_features`; groups `trk_rebounding`, `trk_playmaking`, `tracking`. Rebuilt by the daily update (no adopted model uses these inputs). `python -m src.features.player_tracking` (after `load_tracking` and `player_extra`). |
| `player_feature_sets.py` | The player prop input sets: `PLAYER_INPUT_GROUPS` (13 groups, 113 inputs), `PROP_CORE_COLUMNS` (the starting set per stat), `PLAYER_COLUMN_DESCRIPTIONS`, `build_player_feature_set` (`prop_all`, `prop_core_<stat>`, `prop_pruned_<stat>`; refuses a column off `meta.player_feature_columns` or an identifier, via `require_pre_game_features(..., identifiers=PLAYER_IDENTIFIER_COLUMNS)`). |
| `feature_sets.py` | Named input sets (`elo_only`, `compact`, `four_factors`, `availability`, `missing_only`, `full`; `base+family+…` adds families), `FAMILY_COLUMNS` (the 12 research families and `lineup14`), `RESEARCH_FAMILIES`, `ALL_COLUMNS_SET` (every column in the plan, 135 inputs), `INPUT_GROUPS` (those inputs in 18 groups), `COLUMN_DESCRIPTIONS` (meaning and source of each) and `require_pre_game_features`, which refuses any column outside `meta.feature_columns` or any identifier. `full` is every allowlisted column, so it grows as gold tables are added (the `lightgbm full` candidate was registered when the allowlist held 75 columns, about 67 of them inputs; on today's 404 inputs it scores 0.20883 on 2012-2018, ahead of Elo's 0.20942). |

### Modeling (`src/modeling/`)

| Module | Role |
|---|---|
| `run_models.py` | `walk_forward_predictions` (each test season fit on every earlier season; the last 20% of training rows is the calibration slice; gaps filled with the fit slice's medians), `logistic_builder` (standardised L2 logistic regression; calibration slice folded back in), `lightgbm_builder` (shallow, regularised LightGBM, Platt-calibrated on the slice), `score`. `training_medians` is the one definition of the fill values (walk-forward and `predict.fit_candidate`). Since 2026-11-16: `TrainingPolicy` (a candidate's `policy`: train on the last N seasons, never on some seasons, or weight rows by a half-life in seasons; `predict.fit_candidate` applies it as walk-forward would for the next season), `WeightedLogisticBuilder` (the logistic regression with row weights; equal weights match `logistic_builder`) and `margin_ridge_builder` (a ridge on the home margin, read as `Φ(μ/σ)` with σ from the calibration slice; a `margin_ridge` candidate is fit on `home_score − away_score`, `Candidate.fit_labels`). |
| `calibration_metrics.py` | Copied from BaseballModel: reliability tables with counts and binomial SEs, Brier decomposition, ECE/MCE, calibration slope and intercept, and `paired_brier_difference` (game-by-game comparison on identical games, bootstrap by calendar date, with the pre-registered adoption rule). |
| `win_model.py` | The pre-registered `CANDIDATES`, `ADOPTED_MODEL`, and the CLI: `--choose` (every candidate on 2012-2018), `--confirm` (the adopted model against Elo alone on 2019-2025, plus the season in progress), `--record` (saves the adopted model's full walk-forward run). Saved walk-forward runs: the CLI (and `backtest`, `model_experiments`) read a run back from `data/models/win/` when the candidate, test seasons, fitting code (`CACHE_SOURCES`) and every value of the rows it reads are unchanged (`cache_path`; `--no-cache` refits; library calls default to `use_cache=False`). `choose(n_jobs=…)` scores the logistic candidates in parallel processes (same scores as serial). `CURRENT_SEASON` follows today's date (`stats_api.season_on`); `REPORTED_SEASONS` are the seasons after the confirmation set up to it. `allowed_columns_of(connection)` is the allowlisted columns in table order (formerly `_allowed`). |
| `model_runs.py` | Saved runs: `meta.model_runs` (code version with a digest of uncommitted changes, `input_hash`, data builds, config, environment, pooled metrics), `meta.model_run_seasons` and `meta.model_run_predictions` (every out-of-sample probability by `game_id`). `--history`. |
| `backtest.py` | BaseballModel's value-bet backtest. `out_of_sample_predictions` (each season by the adopted model fit on earlier seasons), `bettable_games` (joined to `platinum.game_odds`), `value_bets` / `bet_profits` (bet the side whose probability beats the vig-included implied probability by more than `min_edge`, flat stake, settled at the consensus decimal odds; `roi_se_pct` is the ROI's standard error), `value_bet_table` (every edge, in the band and over the full range), `bet_all_home_roi_pct`, `brier_versus_market`, and the honest test `choose_then_bet`: the band and edge chosen on season N−1 from `setting_grid` (BaseballModel's bands 0.40–0.60, 0.35–0.65, 0.30–0.70 and none × edges 0–0.10; at least 100 bets; nothing carried forward if no setting made money), applied untouched to season N. `search_winner_predictions` gives the same out-of-sample predictions for the model search's winner (`model_search.winner_builder`, refit per season on earlier seasons), and `load_bettable(..., predictions=)` bets them. `python -m src.modeling.backtest [--search-winner | --candidate NAME]`. |
| `reporting.py` | Tables and plots for the notebook: `feature_table` (each model input with its meaning and source from `feature_sets.COLUMN_DESCRIPTIONS`, and its mean, spread, range and missing share), `candidate_table` / `plot_candidates`, `plot_season_briers`, `plot_reliability`, `model_weights` / `plot_weights` (standardised coefficients), `home_advantage_table` / `plot_home_advantage`, `picks_table`; for the model search (BaseballModel's): `model_leaderboard` (test and train Brier, log loss, accuracy, AUC and the overfitting gaps), `search_summary`, `searched_models`, `plot_roc_curves` (AUC per model), `plot_calibration_curves`. |
| `model_search.py` | BaseballModel's `run_all_models` on the 12 inputs of `FAMILY_BASELINE` (`availability C=0.1`, the model adopted until 2026-11-04; the search was not rerun on the 135-input adopted model): LDA, Logistic, XGBoost, LightGBM, CatBoost, Random Forest, Gradient Boosting, HistGradientBoosting, AdaBoost and an MLP with BaseballModel's search spaces and budgets (time-series CV on Brier), the better of sigmoid and isotonic calibration, base-rate shrinkage and the Brier-weighted XGBoost + LightGBM + CatBoost ensemble; the winner is picked on the selection slice. The list of models and the search are shared code (`sports_core.model_lists`, `sports_core.model_search`) since 2026-12-23. Trains on 2011-2018, tests on 2019-2025 (`season_split`). `reference_models` adds the adopted model fit on the same rows and Elo alone. A comparison of model families, not the model choice. Saved searches (`data/models/searches/`, by the hash of the data) let the notebook skip the search. `python -m src.modeling.model_search`. |
| `searches.py` | The five searches `python -m sports_core.run_models NBA` can run (`SEARCHES`: `win`, `points`, `rebounds`, `assists`, `pra`): the same games, inputs and files as `model_search.py` and `prop_search.py`. A saved search of the same data is shown instead of run again. A test compares every model, setting and seed with `agreed_models.json`; after a change made on purpose, `python -m sports_core.run_models NBA --accept` updates it. |
| `lineup_metrics.py` | `gold.team_lineup_metrics`: tonight's projected lineup (the availability rotation: who plays, with expected minutes) rated over each player's last 14 appearances before tonight, from his box scores and his teams' and opponents' totals in those games — PER (uPER, pace adjustment, league average 15), TS%, eFG%, USG%, WS/48 (Oliver's points produced, possessions and defensive rating; marginal offence/defence over marginal points per win), the NBA's net rating and PIE, AST/TO, ORB%, DRB% and the offensive four factors (projected box score or minutes-weighted) — plus the team's defensive four factors over its last 14 games. Basketball-Reference's formulas on 14-game sums; league constants from the previous season (none for 2010-11, so no PER or WS/48 there). Season-level PER, WS, WS/48, TS%, USG%, ORB% and DRB% from these formulas match Basketball-Reference to its rounding (Jokić 2016-17 to 2024-25, Draymond Green 2015-16 to 2024-25). PIE uses the NBA's published formula over whole-game totals; the NBA's per-game advanced log uses on-court totals instead (it matches ours exactly for the 76 player-games played start to finish). BPM and VORP are left out: BPM 2.0's team shooting-context baseline is not published. Family `lineup14`. Built for two window lengths (`WINDOWS`, `TABLES`): 14 games (`gold.team_lineup_metrics`) and 10 games (`gold.team_lineup10_metrics`, columns renamed by `named_for_window`), for the comparison of the two; `lineup_metrics_sql(…, window=)`, `build_lineup_metrics(connection, window)`. |
| `team_rapm.py` | `gold.team_rapm` (the 200-ideas report's ideas 26, 29, 45 and 80, 2026-12-04): the availability rotation (`player_availability.rotation_rows_sql`: who plays, expected minutes from earlier appearances) rated by **stint RAPM** instead of Game Score. On every game date RAPM (`research.stint_ratings.rapm`: ridge toward 0, penalty 3000, per 100 possessions, offence and defence) is refit on the reconciled `silver.stints` of the 1,095 days before that date (about 2,900 fits, threads, about 6 minutes before 2026-12-09, when a lookup table replaced three `np.searchsorted` calls over a million ids in `stint_ratings.rapm`: 17-35% faster fits, results identical cell for cell); each team sums expected minutes / 48 × rating over its available and its missing rotation players (`split_strength`): `rapm_available`, `rapm_missing` and their offensive and defensive parts (`_o`, `_d`). A player with no stint in the window counts 0. Every team-game has a row (empty without a rotation). **Fit cache** (2026-12-09): each date's fit is kept in `meta.team_rapm_fits` and `meta.team_rapm_fit_keys` under a key made of a checksum of the window's stints (summed row hashes), their count and the fitting code, settings and library versions (`fit_environment`); a build reuses a date whose key and row count still match, refits the others (the dates after a reloaded or changed stint, each new upcoming date) and refits the oldest, middle and newest cached dates to compare bit for bit (else every date is refit). It is written in the build's own transaction and equals a build without it cell for cell: cold, warm and after one changed stint, on a copy of the warehouse (cold about 7 minutes under load; warm 9 seconds; 131 of 3,435 dates refit in 28 seconds after a change). `team_rapm_variants` does not use it. In `TEAM_FEATURE_TABLES`, so it is rebuilt in the daily update; its ratings stop at the last `load_game_detail`. Variant families `rapm` and `rapm_split` (kept out of the 135). Passes `truncation_check` (0 differing cells at the eight default cutoffs and six more, 2026-12-04); its coverage gate counts played team-games only, since upcoming games have a rotation only a few weeks ahead. `python -m src.features.team_rapm` (after `player_availability`). |
| `team_rapm_variants.py` | `gold.team_rapm_variants` (200-ideas 27, 28, 2026-12-04): two variants of `team_rapm`, fitted the same way per date and summed over the same rotation. **Box prior** (28): at each season's first game, plain RAPM is regressed on per-36 box rates (`BOX_STATS`, each player's window rates with 500 minutes at league rates added; `stint_ratings.fit_box_prior`), and during the season the ridge shrinks every player toward that prior (a player absent from the window, or first seen after the season starts, gets a league-average player's: `rapm`'s `default_prior`). **Luck-adjusted** (27): free throws at the window's league FT% on both sides, and the opponent's threes at the league 3P% for the defence only (`luck_adjusted_points`): two fits per date, the offensive ratings from the one with free-throw luck removed, the defensive ratings from the one with three-point luck removed too (`combine_luck_fits`). Settings come only from the window before the season. Columns `rapm_box_available/missing`, `rapm_luck_available/missing`; variant families `rapm_box`, `rapm_luck`. Each variant has its own fit cache (`cached_variant_ratings`, on `team_rapm.cached_ratings`; the key also holds the code and the stints and box scores behind the season's settings): 13 minutes without it, seconds with it. Like `gold.team_pbp_strength` and `gold.team_availability_variants` it is LEFT JOINed into `platinum.game_features` (`warehouse.OPTIONAL_FEATURE_TABLES`), so a game scheduled after its last build gets empty values instead of failing the `every_played_game` gate. `python -m src.features.team_rapm_variants`. |
| `availability_variants.py` | `gold.team_availability_variants` (200-ideas 34, 35, 2026-12-04), from the whole player pool of `rotation_ctes` (no minutes floor, `min_minutes=0`): (a played game reads only a rotation player's appearance: every bench player under 15 expected minutes counts as available, as in an upcoming game, because his appearance depends on garbage time and so on the result, §M17): `net_missing_strength` (missing rotation players' strength above the available bench that takes their minutes) and `projected_strength` (the available players' expected minutes scaled up to 240, none above 42, × rating above replacement). Families `replacement_missing` and `projected_minutes`; not adopted (§M15). Built on the slim research copy only, not in the daily update; its contract is optional. |
| `pbp_strength.py` | `gold.team_pbp_strength` (200-ideas 61, 63, 65, 2026-12-04), from `silver.stints` and the shots of `bronze.nba_pbp`. **Garbage-time-filtered net rating** (61): `team_form`'s shrunk season and last-10 net rating without the stints played once the game was decided (`stint_ratings.garbage_time`): `garbage_net_shrunk`, `garbage_net_r10`. **Expected eFG%** (63; a shot with x, y and distance all 0 has no recorded location and no zone): the season's shot profile taken (`xefg_off`) and allowed (`xefg_def`) priced at league eFG% per zone, league values and shares from the 3 years before the season, 300 attempts at league shares added. **Lineups tonight** (65): net rating over the last 365 days' stints that used none of tonight's missing rotation players, shrunk toward the team's overall with 2,000 possessions (`lineup_avail_net`) and its gap to the overall (`lineup_avail_gap`). Variant families `garbage_net`, `xefg`, `lineup_avail`. Not in the daily update, like `team_rapm_variants`. `python -m src.features.pbp_strength`. |
| `officials.py` | `gold.game_officials` (200-ideas 69, 2026-12-04, game grain): each official's earlier games give home wins above Elo, fouls and possessions per game above the league's last 365 days, each shrunk with 100 games at 0; a game's crew columns are its officials' means (`crew_home_edge`, `crew_fouls_above`, `crew_pace_above`; variant family `officials`). **Backtest only**: crews come from played games' box-score summaries, so upcoming games have none until the 9 am assignment is fetched (idea 4's live half, not built). A game's partly known deviations (a missing fouls or pace deviation) count for none. Not in the daily update. `python -m src.features.officials`. |
| `input_groups.py` | "Which inputs help", BaseballModel's strikeout group ablation: the model on every column (`feature_sets.ALL_COLUMNS_SET`, C = 0.01) refitted walk-forward without each of the 18 groups of `feature_sets.INPUT_GROUPS` (the adopted inputs split into Elo, team form, rest, game type and availability, then the 13 families) and grown group by group from Elo. Each set's mean season Brier on 2012-2018 and 2019-2025 and its change against the full set (positive = the group helps); `helping_groups` ranks the groups. Sets run in parallel. `python -m src.modeling.input_groups [--c C]`. |
| `model_experiments.py` | The feature-family suites: each family's 3 registered candidates (`FAMILY_BASELINE` inputs + family, C 0.01/0.1/1) scored on 2012-2018, the best compared with the adopted model on both season sets, verdicts in `meta.model_experiments`. `--suite FAMILY…|all [--base SET] [--record]` (`--base compact` adds the family to `compact` instead), `--all-columns` (the model on every column in the plan), `--first-batch` (the 200-ideas report's first batch, each idea's best judged against its own base, `FIRST_BATCH_IDEAS`), `--history`. (The comparison is against `FAMILY_BASELINE`; until 2026-11-09 the code passed the adopted model to `compare` while labelling the row `FAMILY_BASELINE`. No experiment was recorded in that state.) |
| `predict.py` | Fits a registered candidate (default the adopted model; `--model NAME`, `fit_candidate`) on every played game and predicts `platinum.inference_set` for the next date with games (`--date`, `--days`); saves to `meta.game_predictions` (with the model's name) unless `--no-save`, with `predicted_at` (UTC), `tipoff_utc`, `lead_minutes`, `injury_snapshot_at` and `inputs_as_of` (`save_predictions` refuses inputs newer than the prediction and skips games that have tipped off; `ensure_predictions_table` brings an older table up to these columns). `--model` takes several names (each fitted, printed and saved). `--refresh-injuries` first runs the daily update's injury steps (fetch, report, availability, roster detail, lineup metrics, player features, position allowed, player Bayes rates, platinum, player platinum). `input_table` gives every game's value for every input and its contribution to the home-win log-odds (coefficient × standardised value; with the intercept they sum to the model's log-odds), for a standardised logistic regression. |

| `prop_distributions.py` | The negative binomial for a counting stat (mean, dispersion `alpha`: variance = mean + alpha × mean²) and its scores: `p_over` / `p_under` / `p_over_no_push`, `median`, `fair_line`, `fit_dispersion` (global and by expected-minutes decile), the discrete CRPS `rps` (the Brier score summed over every line), `log_score`, `poisson_deviance`, `pit`, `interval_coverage`. The zero-inflated form (idea 161, 2026-11-17): `zero_inflated_cdf` and `zero_inflated_log_likelihood` (a share `zero` of extra zeros, at most `MAX_ZERO` = 0.5, with the negative binomial part's mean raised to `mean / (1 - zero)` so the overall mean is kept); `rps`, `quantile`, `median`, `log_score` and `interval_coverage` take an optional `zero`. |
| `prop_model.py` | The player prop models: `PropMarket` (points, rebounds, assists, PRA), the pre-registered `PROP_CANDIDATES` (season and last-10 averages, minutes × rate, a Poisson GLM, LightGBM Poisson on the core or all inputs, LightGBM with the dispersion binned by minutes, Tweedie, and for PRA the sum of the three components; then `IMPROVEMENT_CANDIDATES`: the mean recalibrated on the calibration slice, the dispersion binned by the predicted mean, and the opponent-vs-position inputs `prop_all_pos`), `ADOPTED_PROP_MODELS` (since 2026-11-17: points the first prop batch's combination with the minutes spread and return ramp, rebounds the minutes spread, PRA the first batch's new inputs with the minutes spread and return ramp (`PRA_COMBINATION_CANDIDATES`); points and rebounds zero-inflated since 2026-11-24; `ADOPTED_BEFORE_FIRST_BATCH`, `ADOPTED_BEFORE_MINUTES_BATCH`, `ADOPTED_BEFORE_PRA_COMBINATION` and `ADOPTED_BEFORE_ZERO_INFLATION` keep the earlier models), `COMBINATION_CANDIDATES`, `MINUTES_BATCH_CANDIDATES` and `MinutesSpread` (two quantile boosters on minutes whose 10th-90th range scales the dispersion, `*_minutes`), the dispersion layers (`DISPERSION_LAYERS`, fitted on the calibration slice on top of the base dispersion: `*_minutes`; `*_joint`, `JointAlpha`, PRA's variance from the three component models in `JOINT_COMPONENT_MODELS` and their residual correlations by expected-minutes quintile, idea 165; `*_zero`, `ZeroInflatedAlpha`, a share of extra zeros and a dispersion factor per expected-minutes decile fitted by likelihood, carried in the predictions as `zero` and read by `row_crps` and `score_predictions`, idea 161), `CONTEXT_BATCH_CANDIDATES`, `DISTRIBUTION_BATCH_CANDIDATES`, the walk-forward (`fold_predictions`: the first 80% of earlier rows fit the mean, the last 20% set the dispersion), `choose` (2012-2018), `confirm` / `compare` (2019-2025, paired CRPS difference by calendar day, the adoption rule), saved runs in `data/models/props/`, and the book comparison on the closing lines (`with_book`, `book_comparison`). The same candidates for players averaging 20+ minutes (`MIN20_CANDIDATES`, `--min20`: trained and scored only on players with `exp_min` of 20 or more, each judged against its own `20+ season average`; `versus_general` / `--vs-general` compares one with the all-players model on the same rows). CLI `--market --choose / --confirm / --compare / --book` (`--min20`, `--vs-general`). `frame_fingerprint` digests every input column from `MODEL_VERSION` 2 on (`FULL_FINGERPRINT_VERSION`); version 1 keeps the short form so its saved runs stay valid. |
| `prop_backtest.py` | Flat bets on the over or under against the close: `value_bets` (edge over the no-vig price at the median or best price; a push refunds), `value_bet_table` (every side and edge, ROI interval resampling calendar days), `choose_then_bet` (choose on season N-1, bet N). |
| `prop_predict.py` | Fits a prop candidate on every played player-game and projects `platinum.player_inference_set`: mean, dispersion, median, fair line and P(over) with fair odds at the lines around it; `save_prop_predictions` writes `meta.player_prop_predictions` with `predicted_at`, `tipoff_utc`, `lead_minutes`, `injury_snapshot_at`, `inputs_as_of`. CLI `--market`. A zero-inflated model's share of extra zeros (`FittedProp.predict_zero`) prices every line and is saved as `zero` (added 2026-11-24 with `ADD COLUMN IF NOT EXISTS`; NULL in earlier rows, 0 for a plain negative binomial). |
| `prop_search.py` | BaseballModel's strikeout model search on each prop market, with the same list of models (`sports_core.model_lists.count_models`, shared by both since 2026-12-23): Ridge, a Poisson GLM, XGBoost and LightGBM with Poisson objectives, CatBoost, Random Forest, histogram boosting with a Poisson loss and an MLP, searched by five-fold time-series CV on squared error on the fit slice; each kept as is or corrected by a straight line on the calibration slice, the boosters blended with weights fitted on the calibration slice, each shrunk toward the training mean when that helps, a negative binomial dispersion fitted on the held-out rows, the winner picked on the selection slice (60 / 20 / 20). Trains on 2011-2018 on the adopted model's inputs (`adopted_feature_set`), scores 2019-2025 as a holdout with the adopted model's fixed booster as a reference. Saved as JSON (`data/models/searches/prop_search_<market>_<feature set>.json`, no fitted models). `SearchedPredictor` refits the winner on new rows as the search built it: the walk-forward candidates `prop_model.SEARCH_CANDIDATES` (`search_candidate(market)`, judged against the adopted model with `prop_model --search`). `python -m src.modeling.prop_search --market points [rebounds ...]`. |
| `win_bayes.py` | A **hierarchical Bayesian logistic regression** for the home win (PyMC, NUTS via nutpie): standardised inputs, each coefficient `tau_group × z` with `z ~ N(0, 1)` (non-centred) and a half-normal `tau` per input group (Elo or Kalman, form, rest, availability and each research family), so the shrinkage is learned per group; the prediction is the posterior-mean win probability. Divergences and the largest R-hat of each fit are logged. Candidates `bayes availability`, `bayes availability+kalman`, `bayes all columns` (`win_model.Candidate` kind `bayes_logistic`). |
| `prop_bayes.py` | A **hierarchical Bayesian negative-binomial model** for a player's points, rebounds or assists (PyMC, mean-field ADVI on minibatches): `log mu = log(minutes) + b0 + x·b + u[player] + w[opponent]`, with player and opponent effects partially pooled (`sd_player`, `sd_opponent` learned) and unseen players or opponents given no effect. Used as a mean model (`HierarchicalPredictor`, the posterior-mean stat); the walk-forward sets the dispersion on the calibration slice like every other candidate. Candidates `prop_model.PYMC_CANDIDATES`; `prop_model --pymc`. |
| `prop_reporting.py`, `prop_input_groups.py`, `prop_runs.py` | Tables and plots for the prop notebooks (data checks, stat profile, candidates, CRPS by season, PIT and coverage, reliability, importances, model against the book); the Poisson-GLM group ablation (idea 199; `python -m src.modeling.prop_input_groups`); and `meta.prop_model_runs` / `meta.prop_model_run_predictions`. |
| `prop_notebooks.py` | Generates the four prop notebooks from one template (`--check` fails if a committed notebook is stale; regenerating keeps the outputs of unchanged cells). |

### Analysis (`src/analysis/`)

| Module | Role |
|---|---|
| `truncation_check.py` | The leakage check as a tool: for each cutoff, an in-memory warehouse in which every later game is unplayed (scores, box scores, player and advanced rows removed); every gold table rebuilt with its own builder and compared cell by cell with the live table through the day after the cutoff (through the cutoff for the tables that use who appeared). Those tables' games on the cutoff date stay played in the copy, so a comparison through the cutoff cannot see an input read from the game's own date: for tables in `NEXT_DAY_TOTALS` (`gold.team_rapm`: available + missing, in total and by offence and defence) the sums that do not use who appeared are also compared through the first game day after the cutoff (a row `<table> totals`; added 2026-12-04 after the RAPM audit). Only the tables asked for and those they are built from are rebuilt (`build_plan`, from `meta.build_state`); a table the warehouse does not hold is skipped with a warning and named in the summary line, and nothing left to compare is an error. Exit 1 on any difference, or when a table named with `--tables` was skipped. `check` returns the per-table counts. |
| `leakage_report.py` | The prediction notebook's leakage confirmation, five checks that each return a pass/fail table: `allowlist_check` (every input is on `meta.feature_columns`, none an id), `walk_forward_folds` (each tested season trained on earlier seasons only), `final_fit_check` (today's fit ends before the games it predicts, no overlap, no result on upcoming rows), `single_input_auc` (no input alone above AUC 0.75; Elo ≈ 0.69) and `truncation` (`truncation_check.check` on the gold tables the model's inputs come from: `model_tables`, traced by `column_tables` from the way platinum joins them; the CLI still checks every table), plus `summary`. |
| `diagnostic_predictions.py` | The walk-forward table the 200-ideas diagnostics read: every diagnostic model's 2012-2025 probability (adopted, family baseline, +roster, +schedule, `compact`) from `win_model.predictions_for` and its cache, with the outcome, Elo and the segment columns. |
| `adoption_power.py` | Idea 109 (report §M1): the adoption rule's power at a known true gain, for three real model pairs, by day-bootstrap within season (`power_curve`, `power_table`, `rule_passes`). |
| `model_vs_close.py` | Ideas 113 and 114 (§M2): the model-minus-close Brier by segment and its share of the gap (`segment_gaps`); each input's correlation with the market's disagreement (`disagreement_inputs`); the out-of-season R² of that disagreement and the outcome logistic (`disagreement_fit`). The close is a benchmark only. |
| `odds_diagnostics.py` | Ideas 184, 187, 188, 189 (§M3, §M4): four de-vig methods (`devig`: multiplicative, additive, power, Shin) scored on moneyline closes and prop lines; the favourite-longshot table; betting a book whose prop line or price is off the consensus (`off_consensus_lines`, `off_consensus_prices`, `roi`); and whether the line moves toward a model by hour (`line_value_by_hour`). |
| `oracles.py` | Idea 196 (§M5): deliberately leaky upper bounds (perfect season and local team strength, the close) added to a model's logit, fit leave one season out. Never inputs. |
| `injury_rescoring.py` | Ideas 3, 46, 50 and 60 (§M14): how much who appeared flatters the backtest. Each season of 2021-2025 is predicted by its usual fit again, with the availability and RAPM sums rebuilt from the official injury report an hour before tip-off (Out and Doubtful missing, the live rule; or P(plays) by designation); for the adopted model the roster-detail and lineup tables are rebuilt too, through `rotation_ctes`'s `absences` (the relation of ruled-out players, `silver.injury_absences` by default). Scored on games where both teams had reported, with paired intervals; two identity gates first check that p = appeared reproduces platinum's inputs. `--out` saves the per-game predictions. `--ladder` (idea 50) repeats the live rule at 24 h, 6 h, 3 h, 1 h and 30 min before tip, between who appeared and no report. Read-only. |
| `structure_batch.py` | Ideas 75 and 93 (§M16): the same inputs fitted another way. 75: the availability inputs raw and one principal component per feature family, fitted in each fold (`FamilyPcLogistic`), C chosen on 2012-2018, against the adopted model. 93: an elastic net whose (C, L1 ratio) is chosen in each fold by predicting the last two training seasons (`research.model_structure.inner_walk_forward_elastic_net`), on the adopted model's and the family baseline's inputs, each against its base; logs the pair chosen per season. Read-only, nothing saved. |

### Research functions (`src/research/`, 200-ideas report, built 2026-12-02)

The report's ideas that need no new data, as pure tested functions on frames named by their
warehouse source. None is a candidate, an input or a gold table: a batch that picks one registers
it first (§4), then scores it. No module the model caches fingerprint (`win_model.CACHE_SOURCES`)
was edited. The report's rows give each idea's function; its progress table counts them.

| Module | Ideas | Role |
|---|---|---|
| `ratings.py` | 31, 32, 38, 43, 45 | Player ratings behind availability: per-stat Kalman rates (DARKO's recipe; the starting rates are required and must come from earlier seasons), the aging curve and age-adjusted priors, star-weighted strength Σ sign(v)·\|v\|^p, the rating's posterior variance summed over the available rotation, and the shrunk rolling rating on any per-game metric (PIE, on-court net rating). |
| `availability.py` | 33-37, 42, 49, 52, 53, 58, 59 | Players out since opening night (last season's rotation, reported out, not yet seen); replacement-aware missing strength; minutes redistributed to 240 under a cap and the projected strength; missing strength by position bucket; lineup-fit flags of the projected five; playoff strength over the top eight; the rest model; games missed to date; the projected five's games together and days since the star returned; veterans' minutes trend on eliminated teams; seeds that can no longer move. |
| `team_ratings.py` | 62, 73-75, 77-79, 82-84, 120 | Moneyline features: luck-adjusted points (opponent threes and free throws at expected rates) and a pre-game rolling mean; one schedule-spot and one circadian index; one principal component per family fitted on training rows; Elo variants (roster-aware carry-over, a K that decays with games played; the default equals the adopted Elo); points-based offensive and defensive ratings; Glicko-2 with its rating deviation; playoff leverage by season simulation; the playoff series state; a low-rank team × team factorisation of residuals. |
| `model_structure.py` | 87-89, 92-99, 101-104, 119 | Moneyline model structure, as `run_models` estimators (`predict_proba`) or frame helpers: a heteroscedastic margin model (σ from pace, with the total), a heteroscedastic logit, ordinal margin bins, a dynamic logistic (coefficients as a random walk, each game predicted before it is learned), the elastic net chosen by an inner walk-forward, a group lasso by family, a shallow monotone booster started from Elo's logit, a spline logistic (GAM), a non-negative stack, Bayesian model-averaging weights, beta calibration by season phase, monthly refits within a season, playoff interactions, symmetrised training, shrunk team home effects and early-season shrinkage toward a prior. |
| `protocol.py` | 50, 110, 112, 115-117, 197, 200 | Protocol and tooling: Brier by lead time from the logged predictions; a one-sided p-value per paired comparison and Benjamini-Hochberg over every test; calibration and log loss by favourite size; choosing on odd seasons and confirming on even; placebo columns (noise and season-shuffled); adversarial validation of 2012-2018 against 2019-2025; the gap to the close closed one information class at a time (leave one season out); and an experiment queue that counts every test, placebos included. |
| `props.py` | 131, 149-151, 155, 163, 164, 166, 170, 172, 174, 175 | Player props: the overtime probability from the projected margin and the extra minutes it gives; k-means archetypes of per-36 profiles and what each defence allowed each archetype in earlier games, shrunk; player × opponent residual embeddings (the `StyleClash` factorisation); a player's own shrunk back-to-back or home effect from earlier games; the within-season slope of a young player's rate; a multiclass booster over counts (a direct CDF) with its ranked probability score; a Conway-Maxwell-Poisson with the predicted mean and ν by likelihood; a possession-level game simulation giving every player's points, rebounds and assists jointly; a limited / normal / extended minutes mixture that keeps the mean; the CRPS weighted around the line; a Poisson booster with a log expected-minutes offset and monotone constraints; and a per-minute-rate booster weighted by minutes. Idea 134 was already in (README §9.7). |
| `betting.py` | 180, 186, 191, 195 | Betting: the prop model priced against every alternate line (push-aware expected value per side) and the best rung per player-game; what predicts the open→close move, fit leaving one season out (a diagnostic, never an input); fractional Kelly stakes, an edge threshold that grows with the prediction's uncertainty, the bankroll day by day and under simulation; stakes capped per game and the variance of correlated same-game bets, with stakes scaled to the variance independent bets would give. |
| `stint_ratings.py` | 26-30, 39-41, 61, 65, 66, 68, 80, 85, 136, 152, 156, 157 | From stints and plays, each reading games before a date: RAPM (offence and defence, per 100, possession-weighted ridge with an optional prior), luck-adjusted stint points, a box-score prior (our BPM) fit on RAPM, offensive and defensive available and missing strength, on/off, pairs and a five's history, garbage time (Cleaning the Glass's margins) and the net rating without it, the net rating of lineups made only of tonight's players, in-game win probability (a margin walk with full-game SD 17, fitted to in-game results: the final-margin SD of 13.6 is overconfident in-game) and its game mean, starters' and bench units, Elo blended with a player-based rating, a preseason prior from the current roster, player events (points from the shooter's running `(N PTS)` tally, since the score can move a row late; every per-player count but assists matches the box score exactly) with the assister matched by name: the feed's names, then the rotation's (`Ja. Crawford` beside `Jo. Crawford`), then the words his own plays open with (`Kanter`, whom the feed now calls Freedom), each filling only names still open (99.4-100% of player-games per season), with/without-teammate rates and the assist network. |
| `game_detail_features.py` | 20, 21, 63, 64, 67, 69, 70, 122, 126, 140, 142, 146, 147 | Shot zones (rim, short and long mid, corner and above-the-break threes) taken and allowed, the league's eFG% by zone and expected eFG%; long-miss rate; a player's zones against the defence; officials' shrunk home-win, foul and pace records and the crew's mean; foul-trouble, free-throw and possession scalings; attendance as a share of the arena's earlier peak; arena home edge; national TV; half-by-half margins; and the share of recent games a player started. |
| `season_detail_features.py` | 9/158, 13/71/72/127, 22, 24, 25/144 | From the season dashboards: rim-protector scores and whether a team's best is out, head coaches, tenure and new-coach flags, a coach's wins above expectation (and on back-to-backs), rotation depth and starters' share, G League per-36 rates and their NBA translation, combine wingspan and reach, and the play-type matchup. |
| `injury_features.py` | 46, 48, 55, 60, 130 | From the injury-report archive, reading only reports published by tip-off − 1 h: the latest report covering each game (a team missing from it has nobody listed; one not yet submitted keeps its last submitted list), P(plays) by designation from earlier games (shrunk), each rotation player's expected availability for played and upcoming games, how often the report and who appeared disagree (for rescoring the backtest with the report), injury classes from the reason text, absence spells and the rating change on return by class, and illness clusters. |
| `raptor.py` | 16 | FiveThirtyEight's RAPTOR (2010-11 to 2021-22, `data/raw/raptor/`, the published CSVs) as a yardstick: seasons as start years, NBA ids by name, and the per-season agreement (Pearson, Spearman, minutes-weighted) of one of our ratings with RAPTOR the same or the next season. A whole-season number, so never an input. |
| `bbref_features.py` | 11/56, 12/160, 14/81, 23/44, 54, 57 | From Basketball-Reference and college pages: players traded away or received in the days before a game (same-day trades not counted), each player's contract type over time and the share of expected minutes on two-way or 10-day deals, the games a suspension covers, salary rank and payroll share, facing a former team, the lottery's expected pick by rank (exact draw probabilities, 2019 reform and before) and the picks a loss gains, whether a lottery team made a lottery pick (a draft-outcome proxy, research label only), final-season college rates per 40 and a ridge rookie prior from draft slot and college rates. |

### Dashboard (`dashboards/`)

BaseballModel's betting dashboard, on NBA moneylines. Three files per page next to its builder:
`betting_roi_template.html` (the page, with `__DATA__` where the data goes),
`betting_roi_data.json` (the last computed data) and `betting_roi_dashboard.html` (the template
with the data embedded: one self-contained page, about 2 MB, that loads Chart.js and the fonts
from CDNs).

| Module | What it does |
|---|---|
| `page_builder.py` | Shared plumbing (BaseballModel's): the three file locations, the page write with the refresh time in US Eastern, and `--reuse`. |
| `build_betting_roi_dashboard.py` | Computes the page's data and re-implements its betting rule in Python. Data: every game of the odds seasons with each book's moneyline at 6, 5, 4, 3, 2 and 1 hours before tip-off and at the close (`lead_prices`, by the closing-line rules), the consensus at each hour, the stored close, and the out-of-sample home-win chance of nine models: the adopted model (`all columns C=0.001`), the previous model (`all columns C=0.01`, adopted 2026-11-04 to 2026-12-21), availability + lineup-14, the earlier model (`availability C=0.1`), every column with the 10-game lineup (`all columns lineup10 C=0.01`), the model search's winner (refit by season), Elo alone, and the stint RAPM models, availability + RAPM (`availability+rapm C=0.01`) and every column + RAPM (`all columns+rapm C=0.01`, both not adopted, added 2026-12-04). The out-of-sample predictions cover `backtest.ODDS_SEASONS` (2023-24 to 2025-26) only, so in 2026-27 only logged models can place bets: previous, lineup-14 and earlier, and the adopted model once odds from 2026-12-21 on are pulled. The other models have no 2026-27 chance. Logged predictions are read by candidate name, so the adopted model's 2026-27 history starts with its adoption on 2026-12-21. At each hour, the adopted, previous, lineup-14 and earlier models use the latest prediction logged at least that long before tip-off (`logged_predictions`, `chances_at`) instead of the final one; the bet list counts how many did. The page picks the bets in the browser: for the books you select it takes the best price on each side, bets the side whose model chance most exceeds the price's implied chance (above the minimum edge, not above the maximum, inside the chosen model-chance band and side, for the chosen games and seasons), and settles it; it shows the return by hour with a game-day bootstrap interval, bets, closing-line value, the model's expected and calibrated expected return (`calibration_weights`, fitted on earlier seasons), return by minimum edge, units over time, a table of every model and hour and the bet list. `Filters`, `moneyline_bets`, `no_skill_bets`, `consensus_bets`, `summarize` and `default_report` are the Python rule. `python -m dashboards.build_betting_roi_dashboard [--reuse] [--report]`. |

Checked against the page: 150 random settings (model, hour, minimum and maximum edge, band, side,
games, books, seasons) give the same bet count, wins and profit (to 2e-12), closing-line value,
expected return and calibrated return (to 2e-16) in the page's JavaScript and in Python; every
cell of the page's price grid at three hours equals the warehouse's. `--report` prints the
returns at the page's defaults (every book and season, edge above 0).

### Notebooks (`src/notebooks/`)

Thin, like BaseballModel's: all logic lives in `src/`. `NBAModel.ipynb` runs in four parts.
**Part A — data and features** (sections 1-3): the adopted model's 135 inputs (`feature_table`),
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

`Props_Points.ipynb`, `Props_Rebounds.ipynb`, `Props_Assists.ipynb` and `Props_PRA.ipynb` have the
same four parts for a player prop (generated from one template, `prop_notebooks.py`). **Part A**:
the inputs, every column in 13 groups, and the stat's shape with the data checks. **Part B**:
the candidates on 2012-2018, the spread (Poisson or negative binomial), which inputs help (off by
default), the confirmation against the season average on 2019-2025, calibration (interval
coverage, PIT, P(over) reliability), what the model weighs, and the model against the books'
closing lines with ROC and calibration curves. **Part C**: the backtest against the close and the
honest choose-on-N−1 test. **Part D**: the season in progress, the upcoming projections with fair
lines, and recording the run. Parameters: `MARKET`, `RUN_CANDIDATE_SEARCH`, `USE_SAVED_RUNS`,
`RUN_INPUT_ABLATION` (off), `PREDICTION_DAYS`, `MIN_EXP_MIN`, `SAVE_PREDICTIONS` and
`RECORD_RUN` (off).

`TodaysPredictions.ipynb` is the game-day notebook: it refreshes the data, predicts the next
day with games with the adopted model (`MODEL`, `all columns C=0.001`, 135 inputs; the earlier model and Elo
beside it, and a warning for teams under 5 games played), lists per team the American odds
needed to bet it at an edge of 0 to 0.10 (`reporting.team_odds_table`), lists every input by
group with its meaning and source, shows each game's inputs and what each added to its log-odds,
then confirms there was no leakage with the five `leakage_report` checks and saves the predictions. Parameters:
`MODEL`, `PREDICT_DATE`, `REFRESH` (`"injuries"`; `"full"` or `"none"`), `RUN_TRUNCATION` (on, one
cutoff, the tables `MODEL` reads), `FULL_LEAKAGE_CHECK` (off: all 8 cutoffs) and
`SAVE_PREDICTIONS` (on). With the defaults the notebook ran in 117 seconds (2026-12-08, about 70 of
them the injury refresh and 44 the truncation check); a run that needs the full update takes about
8 minutes longer.

### Tests (`tests/`, 920 tests)

Synthetic payloads and in-memory DuckDB only: no network, no warehouse. `test_fetch_game_logs.py`
covers payload validation, request planning, retries, idempotent loading and replacing games
stored mid-game; `test_player_sources.py` the minutes and bio rules;
`test_warehouse_meta.py` freshness; `test_warehouse.py` bootstrap and contracts; `test_silver.py`
home/away, neutral sites, overtimes, the opponent mirror and the gates; `test_team_strength.py`
the Elo updates (zero-sum, no self-sight, neutral sites, reversion, unplayed games);
`test_team_form.py` the lag-1 windows, season resets, rest, upcoming games and that hiding a
result changes no earlier row; `test_injury_rescoring.py` the injury-report rescoring (in/out and P(plays) sums, home minus away, coverage needs both teams' reports before the cut, the same inputs give the same probabilities, a swap changes only the test season, the fit never reads it, paired differences, unlisted misses counted by the next team, Out and Doubtful mapped to their game, the absences relation a parameter with the live default); `test_stint_batch.py` the stint batch's tables (box rates, season settings unchanged by later stints and box scores, garbage time left out, same-season windows, zone values from before the season, lineups without a missing player, referees' earlier dates only, the bench taking a missing player's minutes, minutes scaled to 240 under the cap, the pool without a minutes floor and a bench player's appearance never read, the box prior ignoring in-season stints, a player new to the prior getting the default rather than 0, the luck fits taking offence and defence from different points, a partly known game counting for no official); `test_research_game_detail.py` also a shot without a location getting no zone; `test_research_model_structure.py` the inner walk-forward never scoring the first training season; `test_truncation_check.py` every next-day part being a real column and every feature table having a builder; `test_warehouse.py` the LEFT JOIN of the tables the daily update skips, their contracts and the daily-update steps; `test_stint_batch.py` also the luck variant's offence and defence fits and the box variant's default prior; `test_structure_batch.py` the structure batch (one component per family beside the raw inputs, the inner elastic net never reads its test season, one training season falls back to the base's C, runs over different games refused); `test_truncation_check.py` the next-day totals (the next game day, sums of parts, a new split passes, a moved total is caught only past the cutoff); `test_team_rapm.py` the RAPM fits (only the window before each date, unchanged by later games, the same on threads), the availability sums and the played-games coverage gate; `test_modeling.py` the feature-set guard, walk-forward folds,
median fills, the candidates, the platinum allowlist and views, saved runs and the picks;
`test_prediction_notebook.py` a non-adopted candidate fit, the input contributions adding up to the model's log-odds (with a missing input filled), the leakage checks failing on an overlapping split, a trained-on predicted game, a copy of the label and an off-allowlist input, and the daily update stopping at its first failing required step and passing over an optional one; `test_reporting.py` the notebook's tables and plots; `test_as_of.py` the update-time checks (legacy rows counted, a new row without a time, a missing or naive time column and a future time flagged; an unregistered fetched table flagged; every daily-update fetch registered), the timed predictions (times saved, a game that has tipped off skipped, inputs newer than the prediction refused, the latest prediction in time at each lead, an older table converted to UTC with its tip-offs), the fetch stamps (schedule in UTC, old game-log rows left unstamped) and the dashboard's logged chances; `test_game_day_jobs.py` the schedule (wake, then update, then predictions, inside 3-11 PM; half-hourly runs, one 10-20 minutes before every tip-off, for the dashboard's models, a valid property list run from the repository); `test_lineup_metrics.py` the projected lineup (the opener has no history, later games read earlier ones, tonight's box score never enters, a missing player leaves the lineup, only each player's last 14 games count, no PER or WS/48 without a previous season), the team's last-14 defence and the possession and PIE formulas; `test_betting_dashboard.py` the dashboard's betting rule on hand-made games (best price and the first book on a tie, the side with the larger edge and a home win of equal edges, the strict minimum edge, the maximum edge, band, side, games, seasons and book filters, no-skill baseline, closing-line value, settlement), the calibration (the fit recovers its weight and stops at 0 and 1; a season's weight uses earlier seasons only) and that the template holds one data placeholder; `test_input_groups.py` the input sets (full, without each group, grown) and that a useful group shows a positive change and ranks first; `test_model_search.py` the ten families, the season split (training medians, 2010-11 left out), the selection slices, shrinkage, ensemble weights, a small search end to end (calibration, ensemble, winner on the selection slice, leaderboard, ROC and calibration plots) the search winner refit (an ensemble refits its three tuned boosters; a single winner keeps its parameters and calibration) and that a saved search is found only for the same data; `test_odds_api_pull.py` the odds pull's game days, hourly grid (23 and 25 instants on clock-change days), cost, request parameters, retries, resume, credit reserve and that a dry run or a missing key makes no odds request; `test_odds_api_props_pull.py` the props plan (closes first, the close one second before tip-off), the closing event per game, the probe's spread of games and its per-market summary, market parsing, cost, request parameters, 404s recorded, retries, resume (other markets still fetched), the credit reserve and a fatal error; `test_odds_api_props_load.py` the props load (counts, repeated lines and pairing, a 404 kept with no prices, refusals of a Yes/No market, an unrequested or unknown market, another event's snapshot, a missing line or side, and of repeated requests, late snapshots, non-American prices, two events for a game and a game without a close, none of which publishes anything); `test_odds_api_props_players.py` the player matcher (accents and suffixes, a rostered player who did not play, a team-season match, loose and swapped names, middle initials, aliases, the league fallback, two players of one name left ambiguous); `test_odds_api.py` the load (counts, duplicate listings, refusals that publish nothing), the matcher (roles, tiers, swapped orientation, aliases, unmapped names) and the close (last snapshot before tip-off, in-play prices never a close, outliers, home and away by the schedule, coverage gate); `test_backtest.py` the betting rule (side, edge, band, settlement, ROI and its error), the bet-every-home baseline, the dropped games without a close, and choose-then-bet (a losing setting is not carried forward; the bet season never informs its setting); `test_player_availability.py` the pool, the rotation (season openers have none; the deep bench never counts as missing), a missing star at his expected minutes, a traded player leaving the old pool, a newcomer near replacement, upcoming games assuming full health without a report and counting a reported absence as not appearing, and that tonight's minutes and box score never change the features; `test_player_tracking.py` the tracking load (minutes, players who never played, assists that disagree with the box score rolling the load back), the within-game indexes (unchanged when a game is recorded at another level), that a game never reads its own date, teammates' shooting and the tracking batch's registration; `test_game_detail.py` the per-game pull (saved files skipped, a stop after failures, the spread sample), the clock, the scores filled forward, the summary, the stints (lineups, plays at a substitution's time credited to the lineup before it and plays after a period's start to the new one, a game short of five a side skipped, counts, possessions, starters, seconds), the feed's quirks (team turnovers, a blank free throw as a miss or as a repeat, offensive rebounds by the player's counter, a one-team rotation) and the loader (a rerun replaces; a season that does not reconcile changes nothing); `test_fetch_injury_reports.py` the archive pull (both file-name forms, quarter-hour names, a day's form remembered on resume, every quarter-hour of a new-form day fetched on top of the hourly files already saved, off days marked, misses never stopping it, errors stopping it); `test_injury_report_parse.py` the report parser on real report lines (cells carried across lines and pages, wrapped reasons, rows rebuilt from word positions with a wrapped reason above its player, a three-line reason, a page number near a row and a page without headings, teams not yet submitted, the header's time, noon tip-offs) and the loader (parse with the warehouse closed, a file dated unlike its header listed as failed and failing the gate, players matched by team then league among the season's and the two before's, a rookie with no game from the rosters, tip-offs from the schedule); `test_load_team_rosters.py` the roster loader (a season short of 30 rosters or a player without an id fails and keeps the last table); today's injury reports get no markers; `test_fetch_bbref.py` the Basketball-Reference pull (team codes by era, a 404 marked except in the current season, a stop at 429, the current season refreshed, a page saved with the wrong character set repaired); `test_research_stint_ratings.py`, `test_research_game_detail.py`, `test_research_season_detail.py`, `test_research_injury.py`, `test_research_raptor.py`, `test_research_bbref.py`, `test_research_availability.py`, `test_research_team_ratings.py`, `test_research_model_structure.py`, `test_research_protocol.py`, `test_research_props.py` and `test_research_betting.py` the research functions (by hand or on synthetic data; every feature-like function unchanged when tonight's or a later game's values change); `test_research_diagnostics.py` the 200-ideas diagnostics (each de-vig method sums to 1 and returns the prices without an overround; favourite bands; off-consensus lines and prices bet the right side and settle; a model that knows the close has line-value slope 1; the adoption rule's power is low at no gain and near 1 at a large one; each segmentation shares out the whole gap; leave-one-out strength oracles; a season is never fit on itself); `test_injuries.py` the designation parser (weekdays, nearest designation, past-game notes), snapshot loading, name matching (accents, suffixes, team then league, unmatched) and the games each entry covers (return dates, the named day only, notes about games already played, questionable and probable playing).

The player prop tests (same rules: synthetic data, in-memory DuckDB) cover:
`test_player_game_features.py` (one row per appearance with minutes, a zero-minute row is not a
player-game, a debutant has no history, tonight's box score never enters, `exp_min` is the mean
of earlier appearances, season-to-date resets while the career carries, vacated minutes and the
star-missing flag, projected starters, a traded player's rates follow him, the upcoming pool
minus the injury report and the bio-team filter, two identical builds); `test_team_allowed.py`
(lagged allowed rates, season resets); `test_odds_api_props_close.py` (ladders, the consensus and
its tie-breaks, the median no-vig probability, outliers, stale, extreme, unpaired and overpriced
rows, fallbacks, bad name matches, settlement by market, push and void, the gates);
`test_prop_distributions.py` (negative binomial moments, the dispersion recovered from simulated
counts, over/under/push sum to one, the fair line, the CRPS against brute force and the Brier
score, PIT and coverage); `test_prop_model.py` (the registry, the player identifier guard, a
fold trains on earlier seasons only and ignores the test labels, the paired loss equals the Brier
version, the book comparison); `test_prop_backtest.py` (sides, edges, prices, pushes and the
honest test never seeing the bet season); `test_prop_predict.py` (the fair line and ladder, timed
saves, inputs newer than the prediction refused, games that have tipped off skipped, the timing
check); `test_player_platinum.py` (the allowlist and views, no odds table joined, truncation
keys); `test_position_allowed.py` (height buckets, surprises charged to the defence in later games only, shrinkage, season openers); `test_prop_search.py` (the strikeout registry's families and budgets, a small search end to end with the winner lowest on the selection slice, the straight-line correction, a saved search refused for other inputs, the fingerprint, the winner refit for a single model and the booster blend, the search candidates matching each adopted model and an unchanged cache key for every other candidate); `test_prop_notebooks.py` (the committed notebooks match the template).

## 3. Warehouse inventory

| Table | Grain | Built by | Notes |
|---|---|---|---|
| `bronze.nba_team_game_log` | `game_id, team_id` | `fetch_game_logs --kinds team` | 41,074 rows, 2010-11 on. API columns lower-cased (`pts`, `fg3a`, `plus_minus`, …) plus `season` (start year) and `season_type`. `matchup` holds `vs.` for home, `@` for away. |
| `bronze.nba_player_game_log` | `game_id, player_id` | `fetch_game_logs --kinds player` | 434,563 rows. Same box score per player, plus `fantasy_pts`. Only players who appeared. Not yet used by the model. |
| `bronze.nba_schedule` | `game_id` | `fetch_schedule` | 2010-11 to 2026-27 (23,096 games, pre-season, All-Star and the NBA Cup finals included). Gives every game its arena city (neutral sites, travel) and tip-off time. `game_status` 1 scheduled, 2 live, 3 final; `tipoff_utc`; `is_neutral`; team id 0 while a knockout opponent is unknown. |
| `silver.games` | `game_id` | `warehouse --layers silver` | 20,540 played games (the regular season, the NBA Cup finals as `IST`, the play-in and the playoffs). `game_date`, `season`, `season_type`, `home_/away_team_id`, `home_/away_team`, `home_/away_team_name`, `home_/away_score`, `home_win`, `overtimes`, `neutral_site`. Gates: every bronze game with a result once; every game final on the schedule for 6 hours is here (`every_schedule_final_game`, which catches a box score stored mid-game); one home and one away team or a neutral site; minutes are 240 + 25 per overtime; no ties. |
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
| `bronze.odds_api_snapshots` | `requested_ts` | `odds_api_load` | 31,824 hourly instants, 2020-07-30 to 2026-11-10 (the bubble to the 2023 Finals, then 2023-24 on); snapshot JSON as text. |
| `silver.odds_api_events` | `requested_ts, event_id, copy_no` | `odds_api_load` | 293,989 listings of 8,273 events. |
| `silver.odds_api_h2h_prices` | `requested_ts, event_id, copy_no, bookmaker_key, outcome_side` | `odds_api_load` | 2,705,850 prices from DraftKings, FanDuel, Caesars (`williamhill_us`) and BetRivers throughout, BetMGM from 2020-21, Fanatics and Hard Rock later; in-play snapshots kept. |
| `silver.odds_api_event_games` | `event_id` | `odds_api_match` | 8,102 primary (every played game from the 2020 bubble on, and the three NBA Cup finals), 117 secondary, 40 unmatched (games postponed to a much later date: the August 2020 boycott, 2020-21 and December 2021 COVID postponements, the January 2025 Los Angeles fire games; one listing with an epoch start time), 21 unplayed (upcoming). |
| `silver.odds_api_close_h2h` | `game_id, bookmaker_key` | `odds_api_close` | 46,495 book closes with `lead_minutes`, prices, `overround`, `home_prob_novig` and the flags `invalid`, `fallback`, `at_game_close`, `outlier`, `usable`. |
| `gold.odds_api_close_by_game` | `game_id` | `odds_api_close` | 8,098 games: `n_books` (2–6 in the first two seasons, 4–7 later; average 3.95 in the bubble, 4.9 in 2020-21, 6.98 in 2026-27), `home_prob_novig`, `away_prob_novig`, decimal and American consensus odds, `overround`, `home_prob_spread` across books, `lead_minutes` (about 14 on average on the hourly grid). The NBA Cup finals and one bubble game (OKC at LAC, 2020-08-14) have no close. |
| `platinum.game_odds` | `game_id` | `odds_api_close` | Every played game from 2020-07-30 to the last pulled snapshot (8,102 through 2026-11-09) with `has_close` (8,098) and the consensus (`close_home_prob_novig`, `close_home_american`, …). A benchmark: no feature reads it. |
| `bronze.odds_api_player_prop_snapshots` | `event_id, offset_minutes, request_markets` | `odds_api_props_load` | 27,713 requests (3,959 games × offsets 0–180 in 30-minute steps; no 404s; 14 returned no books, 7 of them the whole of ATL–ORL on 2025-04-13); snapshot JSON as text; 1,106,940 credits billed. Not in `WAREHOUSE_CONTRACTS` yet (§9 item 8). |
| `silver.odds_api_player_prop_prices` | `event_id, offset_minutes, request_markets, bookmaker_key, market_key, player_name, outcome_name, point, line_copy` | `odds_api_props_load` | 16,596,763 Over/Under outcomes for points, rebounds, assists and PRA from DraftKings, FanDuel, BetMGM, Caesars (`williamhill_us`), BetRivers, Fanatics (from 2024-12-22) and Hard Rock (from 2023-11-29): 719 spellings of 598 players. 810 rows repeat a line (768 at Caesars), 483 are `paired` false (ladders and one-sided lines). Market `last_update` is up to seconds after the snapshot in 28% of rows and never at or after tip-off. |
| `silver.odds_api_player_prop_players` | `game_id, player_name` | `odds_api_props_players` | 64,635 (game, book name) pairs: 61,228 `played_in_game`, 2,077 `team_season` (priced, then did not appear), 1,235 `played_in_game_loose`, 28 `league_season`, 27 `team_season_loose`, 33 `ambiguous` (initial-only names such as "J. Green" that fit two players), 7 `unmatched` (college players in one FanDuel snapshot of game 0022300285). 930 price rows (0.006%) have no player id. |
| `silver.odds_api_player_prop_book_lines` | `game_id, player_id, market_key, bookmaker_key` | `odds_api_props_close` | 1,095,402 book main lines at the close (offset 0, or an offset-30/60 fallback), with prices, decimals, overround, no-vig P(over), `n_lines_offered` (a ladder shows more than one) and the snapshot and cutoff times. |
| `platinum.player_prop_lines` | `game_id, player_id, market_key` | `odds_api_props_close` | 241,466 consensus closes (points 61,516, rebounds 61,035, assists 58,323, PRA 60,592): `consensus_line`, `p_over_novig`, `n_books`, `n_books_at_line`, `line_spread`, `n_outliers`, `n_fallback`, median and best prices with their books, `played`, `actual`, `outcome` (over, under, push, void). Mean P(over)'s Brier against the outcome is 0.247-0.250. A benchmark: no feature reads it. |
| `gold.team_allowed` | `game_id, team_id` | `team_allowed` | 43,390 team-games: what the opponent takes against the team per 100 possessions (rebounds, offensive rebounds, assists, threes, free throws, assist rate, rebound chances), season to date and last 15 games. |
| `gold.player_game_features` | `game_id, player_id` | `player_game_features` | 441,172 player-games: 435,328 played (every appearance with minutes above 0) and 5,844 upcoming (the pool minus the injury report), 75 columns (README §2). |
| `gold.team_allowed_by_position` | `game_id, team_id, bucket` | `position_allowed` | 130,164 rows (three buckets per team-game, played and upcoming): what each defence allowed each position above its players' form, earlier games only. |
| `gold.game_kalman` | `game_id` | `team_bayes` | 21,694 games (played and upcoming): the Kalman filter's pre-game strengths, home advantage, predicted margin and home-win probability (README §2). Joined into `platinum.game_features` as it is (`GAME_FEATURE_TABLES`). |
| `gold.player_bayes_rates` | `game_id, player_id` | `player_bayes` | 441,172 player-games: the Gamma-Poisson rates and their uncertainty, exponentially weighted minutes and head-to-head rates, read before each game (README §2). Left-joined into `platinum.player_game_features` when it exists (`player_platinum.OPTIONAL_JOINS`), together with the Kalman margin from the player's side (`team_kalman_margin`, `abs_kalman_margin`, `kalman_margin_sd`) and the engineered projections and shares (`eng_*`, `player_platinum.engineered_sql`). |
| `gold.player_extra_features` | `game_id, player_id` | `player_extra` | One row per `gold.player_game_features` row (442,107 when built): vacated minutes in his height bucket, with/without differences, role shift and stabilised shooting (README §2). Left-joined into `platinum.player_game_features` when it exists. |
| `gold.player_tracking_features` | `game_id, player_id` | `player_tracking` | Within-game tracking indexes, expected game rebounds and teammates' shooting, 445,732 rows (2026-12-07); empty before 2013-14. Left-joined into `platinum.player_game_features`. |
| `platinum.player_game_features` | `game_id, player_id` | `player_platinum` | The same rows with 47 team columns from the player's side and the 4 opponent-vs-position columns (126 columns). |
| `platinum.player_training_set` (view), `platinum.player_inference_set` (view) | `game_id, player_id` | same | Allowlisted columns of played rows with the labels `pts`, `reb`, `ast`, `pra`, `min_actual`, `overtimes`; and of upcoming rows. |
| `meta.player_feature_columns` | `column_name` | same | The pre-tip-off allowlist for player inputs (125 columns): identifiers plus every column the builders create; never `played` or a label. |
| `meta.prop_model_runs`, `meta.prop_model_run_predictions`, `meta.player_prop_predictions` | run; run, game, player; prediction | `prop_runs`, `prop_predict` | Saved prop walk-forward runs, and saved projections with their times. Created by the first saved run or projection. |
| `bronze.nba_team_advanced`, `_misc`, `_scoring` | `game_id, team_id` | `fetch_advanced_logs` | 41,080 rows each (every played team-game, 2010-2026). Advanced POSS correlates 0.94 with the box-score possession estimate. |
| `bronze.nba_player_advanced` | `game_id, player_id` | `fetch_advanced_logs` | 434,561 rows: on-court off/def/net rating, usage, PIE, possessions per player-game. |
| `bronze.nba_player_bio` | `season, player_id, team_id` | `fetch_advanced_logs` | 8,741 player-seasons: age, height, weight, draft year and number only. |
| `bronze.nba_pbp`, `bronze.nba_rotation` | `game_id, seq`; `game_id, player_id, in_time` | `load_game_detail` | Every play and every player stint on the floor (from 2010-11): 10,135,025 plays, 1,312,819 stints (loaded 2026-12-04). |
| `bronze.nba_player_tracking` | `game_id, player_id` | `load_tracking` | Tracking box score, 363,957 player-games, 2013-14 on (loaded 2026-12-07). |
| `bronze.nba_game_summary`, `bronze.nba_officials`, `bronze.nba_period_scores` | `game_id`; `game_id, official_id`; `game_id, team_id, period` | `load_game_detail` | Attendance, arena and national TV; the officials; points by period. |
| `bronze.nba_team_rosters` | `season, team_id, player_id` | `load_team_rosters` | Not loaded yet (pulled 12-03: 8,274 rows, 30 teams a season, 2010-11 to 2026-27). `CommonTeamRoster` per team-season: `player_name`, `position`, `experience` (`R` for a rookie), `school`, `saved_at`. Identifies players; never a feature. |
| `bronze.nba_injury_reports` | `file, game_date, matchup, team_id, player` | `load_injury_reports` | Loaded 2026-12-04: 24,235 reports, 2,014,938 rows, 99.0-99.97% of player listings matched per season (the matchup is in the key because 2020-21 reports list a postponed game and its replacement on one date). Every row of every archived official injury report, 2020-21 on: `as_of_utc` (from the header), `tipoff_utc`, matchup, team, side, player and its NBA id, status, reason. Time-stamped: a feature reads only rows published before its cut-off. |
| `silver.stints` | `game_id, stint` | `load_game_detail` (`features.stints`) | Ten-player stints with each side's counts and possessions: 627,309 stints in 20,732 games (2026-12-04). Post-game facts: features read earlier games only. |
| `gold.team_schedule`, `gold.team_strength_variants`, `gold.team_standings`, `gold.team_style`, `gold.team_roster_detail` | `game_id, team_id` | their modules (§2) | 43,394 team-games each (played and upcoming); the research report's families. |
| `gold.team_lineup10_metrics` | `game_id, team_id` | `lineup_metrics` | The same 16 columns over 10 games, named `lineup10_*` and `team10_*` (43,390 team-games); in `platinum.game_features` and the allowlist, used only by the `lineup10` variant family (`all columns lineup10` candidates). |
| `gold.team_rapm` | `game_id, team_id` | `team_rapm` | The rotation's summed stint RAPM, available and missing, in total and by offence and defence (6 columns); ratings refit every game date on the 3 years of stints before it. |
| `gold.team_rapm_variants` | `game_id, team_id` | `team_rapm_variants` | Box-prior and luck-adjusted stint RAPM of the rotation, available and missing (4 columns). |
| `gold.team_availability_variants` | `game_id, team_id` | `availability_variants` | Missing strength net of the bench that takes the minutes, and strength with minutes scaled to 240 (2 columns; research copy only). |
| `gold.team_pbp_strength` | `game_id, team_id` | `pbp_strength` | Garbage-time-filtered net rating, expected eFG% taken and allowed, and lineups-without-tonight's-missing net rating (6 columns). |
| `gold.game_officials` | `game_id` | `officials` | The referee crew's shrunk home edge, fouls and pace from earlier games (3 columns; empty for upcoming games). |
| `gold.team_lineup_metrics` | `game_id, team_id` | `lineup_metrics` | 43,394 team-games: `lineup14_efg_pct`, `lineup14_ts_pct`, `lineup14_tov_pct`, `lineup14_ft_rate`, `lineup14_ast_to`, `lineup14_orb_pct`, `lineup14_drb_pct`, `lineup14_usg_pct`, `lineup14_per`, `lineup14_ws48`, `lineup14_net_rating`, `lineup14_pie`; `team14_opp_efg_pct`, `team14_opp_tov_pct`, `team14_drb_pct`, `team14_opp_ft_rate`. Rotation-weighted PER averages 15.5 and WS/48 0.106. Gates: two rows per game, plausible ranges (the highest lineup eFG%, 0.78, is Brooklyn resting 8 of 9 rotation players on 2022-12-10). |
| `gold.game_context` | `game_id` | `game_context` | 21,697 games; game-level family columns. |
| `gold.league_trends` | `game_id` | `league_trends` | 21,697 games (played and upcoming): the league's recent home margin and home-win rate (500 and 1,230 games) and seven era z-scores (README §2). The league home margin over a season fell from 3.1 points (2011-12) to 1.7-1.9 (2024-25 on). Joined into `platinum.game_features` as it is (`GAME_FEATURE_TABLES`); variant families `home_trend`, `matchup_era`, `environment_era` (`ALL_COLUMNS_ERA_SET`). |
| `meta.model_experiments` | run, family | `model_experiments --record` | One row per family suite: the best candidate, both paired comparisons and whether it is adoptable. |
| `meta.game_predictions` | prediction | `predict` | Every saved prediction with the model, `fitted_through` date and Elo's probability; `predicted_at` (UTC), `tipoff_utc`, `lead_minutes`, `injury_snapshot_at`, `inputs_as_of` (the last two `NULL` before 2026-10-31). |
| `meta.build_state`, `meta.ingest_log`, `meta.dq_results`, `meta.pipeline_run` | | `warehouse_meta.py` | Provenance and history (`built_at`, `loaded_at` in UTC). |
| `meta.team_rapm_fits`, `meta.team_rapm_fit_keys`, and the same with `_box` and `_luck` | `game_date, player_id`; `game_date` | `team_rapm`, `team_rapm_variants` | The RAPM fit of each game date and its cache key (see `team_rapm.py`, §2); no contract or build record, since a key mismatch or a failed self-check makes the build ignore a row. |

The `meta` tables with a known key have optional contracts (`WAREHOUSE_CONTRACTS`): `--validate`
checks their grain when they exist and does not report them missing, since most are created on
first use.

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
- **Player features read earlier appearances only.** `gold.player_game_features` is an ASOF join
  from each row to the player's latest appearance strictly before its date; tonight's minutes and
  box score never enter (tested with a quiet and a loud night). The row's *existence* is the one
  same-game fact (he appeared, minutes above 0), as for `team_availability`; rank and
  teammates-out columns use rotation players only (expected minutes of 15 or more), so a
  garbage-time appearance never moves them. Prop prices never decide who is a row.
  `meta.player_feature_columns` is derived by provenance like `meta.feature_columns`; the labels
  (`pts`, `reb`, `ast`, `pra`, `min_actual`, `overtimes`) are read from the box score inside
  `platinum.player_training_set` and are never in the allowlist; `build_player_feature_set` calls
  `require_pre_game_features` with the player identifiers. **Truncation check (2026-11-02):**
  rebuilding `gold.player_game_features` and `gold.team_allowed` with every later result hidden
  left every value through the cutoff unchanged at the 8 default cutoffs, 2012-02-01 to
  2026-02-10 (0 differing cells, matched by game, team and player).
- **The Bayesian tables read earlier games only (2026-11-02).** `gold.game_kalman` and
  `gold.player_bayes_rates` record each state *before* the game and update it after (an upcoming
  game updates nothing); the tests change a game's result and check that its own row and every
  earlier row are unchanged while the next row moves. The league prior of a player's belief is the
  previous season's rate for his height bucket; the first season (2010-11) has no previous season
  and uses its own league rate, which only touches that burn-in season (never trained on or
  scored). Settings were tuned on 2011-2018 only. The engineered columns (`eng_*`) are functions
  of columns of the same game and of the other *rotation* players in the table (expected
  minutes of 15 or more among those who appeared, or the projected pool), the one same-game fact
  the table already uses; a deep-bench appearance, which depends on garbage time and so on the
  score, never enters a total or a share (a first version summed every appearance and was
  discarded before adoption: its 0.6-1.0% CRPS gains could not be told from the game script). Both tables are in
  `truncation_check.BUILDERS` (horizon 1 and 0).
- **The prop models' scoring population and metric were fixed before any score was seen**
  (15+ expected minutes and 5+ earlier appearances; CRPS). The dispersion is estimated on the
  last 20% of the earlier rows, never on the test season. The closing prop lines are benchmarks
  and backtest prices only: `platinum.player_prop_lines` feeds no feature and no allowlist
  (`platinum.player_game_features` joins no odds table, tested), and they are bet at the close
  only, since the historical availability (who appeared) is known by then but not hours earlier.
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

The 2026-11-09 rewrites of `team_roster_detail`, `team_standings` and `game_context` (per-row
pandas replaced by arrays: 140 s → 4 s, 55 s → 2 s, 32 s → 1 s) were checked cell for cell
against the old builders' output on the full warehouse: identical.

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
- **Adopted 2026-12-21: `all columns C=0.001`** (the same 135 inputs, shrunk ten times harder), by
  the owner's decision. Against `all columns C=0.01`: −0.00256 on 2012-2018 (95% interval −0.00349
  to −0.00165, 7/7 seasons) and −0.00083 on 2019-2025 (−0.00122 to −0.00041, 6/7): the adoption rule
  holds on both. Against Elo alone: −0.00428 and −0.01056 (7/7 and 7/7; 2019-2025 Brier 0.20966 vs
  0.22022, accuracy 66.8% vs 64.5%). Against `availability C=0.1`: −0.00025 on 2012-2018 (not
  significant) and −0.00234 on 2019-2025 (7/7). Caveats: it is the best of a widened `C` grid, so
  2012-2018 flatters it, and its 2019-2025 score had been seen on 2026-11-04. It ties the margin
  model (`all columns C=0.01 margin ridge alpha=1000`: margin model minus `C=0.001`: +0.00023 / −0.00004).
  `all columns C=0.01` is still logged by the game-day job as a shadow of it.
- **Previously adopted: `all columns C=0.01`** (2026-11-04 to 2026-12-21), by the owner's decision,
  overriding the adoption rule. Against `availability C=0.1`: +0.00231 on 2012-2018 (95% interval +0.00084 to
  +0.00373, 2/7 seasons; rule NOT met) and −0.00152 on 2019-2025 (5/7). Fit once on 2011-2021 and
  tested on 2022-2025: 0.20687 against 0.20908. A widened `C` grid
  (0.0001 to 1.0, `EXTRA_INVERSE_REGULARIZATION`) found `all columns C=0.001` better (Brier 0.20514
  on 2012-2018; 0.20650 on 2022-2025 when fit once on 2011-2021); it was adopted for a few hours
  the same day, then the owner went back to `C=0.01`. The feature-family experiments still build
  on `win_model.FAMILY_BASELINE` (`availability C=0.1`), not on the adopted model.
- **Previously adopted: `availability C=0.1`** (since 2026-10-26; before it `compact C=0.1`,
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

### Player prop models (2026-11-02)

- **Design.** Four markets (`player_points`, `player_rebounds`, `player_assists`,
  `player_points_rebounds_assists`), one notebook each (`Props_*.ipynb`). A player's stat in one
  game is a count, so each candidate predicts a **mean** and a **dispersion** (a negative
  binomial: variance = mean + alpha × mean²) from `platinum.player_game_features`; P(over any
  line) and a fair line follow. Training uses every player-game since 2011-12 (about 330,000),
  not only the 2023-2025 rows that have lines; the lines are used to benchmark and backtest. The
  protocol is the moneyline's: candidates registered in `prop_model.PROP_CANDIDATES` before
  scoring, chosen on 2012-2018, confirmed on 2019-2025, walk-forward by season (the first 80% of
  the earlier rows fit the mean, the last 20% set the dispersion). **Fixed before any score was
  seen:** the scoring population (15+ expected minutes and 5+ earlier appearances, roughly who
  the books price; every appearance is also kept in the saved runs) and the metric (the discrete
  CRPS, the Brier score summed over every line, so it measures every P(over) at once). The
  adoption rule is the moneyline's on the paired CRPS difference (bootstrap by calendar day; the
  interval excludes 0, or at least 6 of 7 seasons improve by 0.5% of the baseline's CRPS), on both
  season sets. The baseline is the `season average` (the shrunk season per-game mean).
- **Choice seasons, 2012-2018 (CRPS; lower is better).** The same candidate won every market (since replaced for each market by a later candidate, see "Prop model improvements" below):
  LightGBM with a Poisson objective on all 113 inputs and the dispersion set per expected-minutes
  decile. More inputs and a minute-aware spread both help; the one-line `minutes x rate` already
  beats the season average everywhere, and the last-10 average is no better than the season
  average (worse for three of four stats).

| Candidate | Points | Rebounds | Assists | PRA |
|---|---|---|---|---|
| **lightgbm poisson all binned** | **3.2386** | **1.3807** | **0.9003** | **4.2167** |
| sum of components (PRA only) | | | | 4.2679 |
| lightgbm poisson all | 3.2757 | 1.3829 | 0.9011 | 4.2702 |
| lightgbm tweedie all | 3.2816 | 1.3844 | 0.9021 | 4.2748 |
| lightgbm poisson core | 3.3126 | 1.3940 | 0.9069 | 4.3404 |
| glm core | 3.3146 | 1.3956 | 0.9088 | 4.3501 |
| minutes x rate | 3.3629 | 1.4084 | 0.9218 | 4.4364 |
| season average (baseline) | 3.3972 | 1.4198 | 0.9296 | 4.5108 |
| last10 average | 3.4052 | 1.4347 | 0.9406 | 4.4680 |

- **Confirmation, 2019-2025.** The adopted model beats the season average in 7 of 7 seasons in
  every market, with intervals far from zero, so the adoption rule holds on both season sets:

| | CRPS baseline → model | Paired difference (95% CI) | MAE of the median | RMSE | 80% interval covers (model expects) | Mean bias |
|---|---|---|---|---|---|---|
| Points | 3.6523 → 3.4316 | −0.2207 (−0.2291 to −0.2126) | 5.113 → 4.839 | 6.491 → 6.242 | 83.5% (83.4%) | +0.23 |
| Rebounds | 1.4168 → 1.3723 | −0.0445 (−0.0474 to −0.0417) | 1.996 → 1.941 | 2.641 → 2.567 | 87.3% (87.1%) | +0.10 |
| Assists | 1.0053 → 0.9698 | −0.0355 (−0.0382 to −0.0331) | 1.421 → 1.377 | 1.949 → 1.888 | 90.9% (90.4%) | +0.11 |
| PRA | 4.7815 → 4.4066 | −0.3749 (−0.3895 to −0.3610) | 6.659 → 6.201 | 8.366 → 7.917 | 83.2% (82.4%) | +0.43 |

  The spread is calibrated (the intervals cover what the model expects), but the mean runs
  slightly high in the scoring population (+0.1 to +0.4): selecting players on expected minutes of
  15 or more picks some whose recent minutes were above their norm. It is not corrected here.
- **Against the books' closing lines, 2023-24 to 2025-26.** The books win on Brier in every
  market, with intervals that exclude zero in the books' favour, as the closing moneyline did.
  They know the starters, the minutes limits and the game total, which the model cannot see. The
  model comes closest on rebounds and assists, and its median is a better predictor of the
  result than the line itself for those two.

| | Lines | Brier model | Brier book | Difference (95% CI) | AUC model / book | MAE model median / line |
|---|---|---|---|---|---|---|
| Points | 60,440 | 0.25625 | 0.24929 | +0.00695 (+0.00626 to +0.00771) | 0.516 / 0.531 | 4.950 / 4.824 |
| Rebounds | 60,019 | 0.25156 | 0.24707 | +0.00449 (+0.00377 to +0.00524) | 0.548 / 0.561 | 1.974 / 1.986 |
| Assists | 57,434 | 0.24982 | 0.24514 | +0.00468 (+0.00388 to +0.00547) | 0.567 / 0.580 | 1.469 / 1.499 |
| PRA | 59,639 | 0.25840 | 0.24960 | +0.00880 (+0.00791 to +0.00967) | 0.511 / 0.523 | 6.339 / 6.113 |

- **The betting backtest** (`prop_backtest`, flat one unit at the close, side with the larger
  edge; the primary price is the median across the books at the line, the best price is
  secondary because shopping seven books overstates what one account earns). Points and PRA lose
  at every edge and price. Rebounds and assists are the exceptions on the **under**: at the median
  price an under at an edge of 0.10 or more returned +3.78% on 5,581 rebound bets (interval +1.6%
  to +6.1%) and +0.59% on 4,116 assist bets (−2.3% to +3.5%); at the best price +7.05% (+4.9% to
  +9.0%) and +3.48% (+0.9% to +6.2%). That is the best of three sides and eleven edges in each of
  four markets, read after the fact, so it is a lead, not evidence. The honest test (choose the
  side and edge on season N-1, bet N) says the same: points chose an under at 0.10 for 2024 and
  returned −4.05% on 2,422 bets, then found nothing to carry into 2025; PRA lost −3.82% on 3,450
  bets in 2024 and carried nothing; assists returned −2.54% (1,514 bets) in 2024 and +1.24%
  (2,158) in 2025; rebounds returned +4.87% on 1,780 bets in 2024 and −0.20% on 1,492 in 2025
  (chosen again at the same setting). With two bet seasons, a small edge cannot be told from
  noise either way; a 2026-27 pull would settle it.
- **Closing-line data checks** (`odds_api_props_close.rule_report`). 241,466 consensus lines from
  1,095,402 book lines; 74 unpaired and 0 over-±1000 price rows at offset 0; no offset-0 snapshot
  older than 30 minutes; 278 price rows for names that did not match a player; 21,711 lines
  (9%) use at least one book's earlier snapshot; 9 lines have a flagged outlier book; 3,858
  (1.6%) are for a player who did not play (void). The market's P(over) has a Brier of 0.245-0.250
  against the outcome, and the over rate is 47.7-49.0%: books shade the lines slightly high.
- **The spread was the next thing to improve** (done for points and PRA, see "Prop model improvements" below). 5.4% of scoring-population player-games score 0
  points (14% of players expected to play 15-20 minutes) against 1.8% under the model, and at
  the fair line the over happens 51.9% of the time against the 50.0% predicted (points,
  2019-2025). The dispersion is shared within an expected-minutes decile, but a bench scorer and a
  big man with the same minutes have very different means, and a negative binomial with one
  dispersion misses the small counts. Candidates not yet registered: a dispersion binned by the
  predicted mean (or by minutes and mean), a zero-inflated negative binomial, and a minutes
  mixture (minutes uncertainty × rate). A candidate must be registered before it is scored.
- **Not done.** No prop-specific minutes-distribution model (see above). No live props pull, so upcoming
  projections show fair lines and P(over) at nearby lines, not edges against posted prices. The
  input-group ablation (`prop_input_groups`) is implemented but was not run for this report.

### Players who average 20+ minutes (2026-11-02)

- **What it is.** The same candidates, registered up front (`prop_model.MIN20_CANDIDATES`, named
  `20+ <candidate>`), but trained only on player-games whose `exp_min` (the mean of the last 10
  appearances) is 20 or more, and scored only on them (5+ earlier appearances), each family
  against its own `20+ season average`. Chosen on 2012-2018, confirmed on 2019-2025, same
  protocol and adoption rule. The same candidate won every market again (LightGBM Poisson, all
  inputs, dispersion per minutes decile; PRA's sum of components was second). Section 15 of each
  prop notebook shows it; `prop_predict --min20` projects with it.
- **Against its own baseline** (confirmation seasons, CRPS season average → model, 7 of 7
  seasons in every market): points 3.7994 → 3.6076 (−0.1917, CI −0.2005 to −0.1836), rebounds
  1.4432 → 1.4081 (−0.0350), assists 1.0664 → 1.0320 (−0.0344), PRA 4.8850 → 4.5621 (−0.3229).
  The gains are a little smaller than for all players because these players' stats are already
  well predicted by their minutes.
- **Against the all-players model on the same players** (the question that matters): training on
  20+ minute players alone does **not** help. The difference in CRPS is under 0.2% of the score and
  changes sign between the season sets:

| | Choice seasons 2012-2018 | Confirmation seasons 2019-2025 |
|---|---|---|
| Points | +0.0050 (+0.0035 to +0.0065), 2/7 seasons better | −0.0032 (−0.0044 to −0.0019), 7/7 |
| Rebounds | +0.0001 (−0.0007 to +0.0009), 4/7 | −0.0013 (−0.0020 to −0.0007), 6/7 |
| Assists | +0.0002 (−0.0004 to +0.0008), 5/7 | −0.0006 (−0.0011 to −0.0002), 7/7 |
| PRA | +0.0048 (+0.0026 to +0.0072), 3/7 | −0.0069 (−0.0088 to −0.0050), 7/7 |

  (dedicated minus all-players CRPS; negative favours the 20+ model). It does not clear the
  adoption rule's 0.5% minimum gain on both sets, so the all-players model stays the main model
  and the 20+ model is the alternative for the players the books price most.
- **Against the books** (priced players averaging 20+ minutes, 2023-24 to 2025-26): the books
  still win, a little less clearly than for all players. Brier model minus book: points +0.0058
  (+0.0051 to +0.0066; the all-players model on the same lines +0.0061), rebounds +0.0031 (+0.0023
  to +0.0038; +0.0035), assists +0.0042 (+0.0033 to +0.0050; +0.0043), PRA +0.0075 (+0.0065 to
  +0.0083; +0.0079).
- **The betting backtest** repeats the pattern. Points, PRA and assists at the median price have
  no edge. Rebounds under at an edge of 0.10 returned +4.26% on 3,377 bets at the median price
  (+1.4% to +7.3%) and +8.83% on 5,017 at the best price (+6.2% to +11.4%); the honest test chose
  that under both years and returned +5.19% on 1,020 bets in 2024 and +0.62% on 1,281 in 2025.
  As for all players, it is the best of many settings read after the fact, over two bet seasons.

### Prop model improvements from the warehouse's own data (2026-11-02)

- **Where the error is.** Re-scoring the adopted models' 2019-2025 predictions: the player's
  minutes are the largest source of error (knowing them in advance would cut CRPS by about 12% for
  points, 10% for rebounds, 6% for assists), but no data in the warehouse predicts them better than
  the models already do. A player's earlier misses do not predict his next one (correlation about
  0.01). Columns tested on one split and not worth adding (each 0.06% or less): the opponent's
  style allowed (paint, threes, fast breaks, true shooting), travel and schedule, the opponent's
  last-14-game defence, the player's official usage, PIE and possessions, and a "minutes, then
  rate" mixture for the spread.
- **Registered and scored** (`prop_model.IMPROVEMENT_CANDIDATES`, before any was scored):
  `lightgbm poisson all binned recalibrated` (the mean rescaled so it sums to the actual total on
  the calibration slice), `lightgbm poisson all mean-binned` (the dispersion per predicted-mean
  decile instead of per expected-minutes decile), `lightgbm poisson all+pos binned` (adds the
  opponent-vs-position columns, `gold.team_allowed_by_position`), and all three together. The
  best on the choice seasons was compared with the adopted model on both season sets.

| Market | Best new candidate | CRPS 2012-2018, adopted → new | Paired difference, choice seasons | Confirmation seasons | Brier vs the close, old → new |
|---|---|---|---|---|---|
| Points | mean-binned dispersion | 3.2385 → 3.2264 | −0.0121 (−0.0132 to −0.0111), 7/7 | −0.0170 (−0.0182 to −0.0157), 7/7 | 0.25625 → 0.25623 |
| Rebounds | + opponent vs position | 1.3806 → 1.3798 | −0.0008 (−0.0013 to −0.0004), 6/7 | −0.0008 (−0.0012 to −0.0004), 6/7 | 0.25159 → 0.25156 |
| Assists | + opponent vs position | 0.9004 → 0.9000 | −0.0004 (−0.0008 to −0.0001), 5/7 | −0.0012 (−0.0015 to −0.0009), 7/7 | 0.24983 → 0.24958 |
| PRA | mean-binned dispersion | 4.2165 → 4.2027 | −0.0138 (−0.0151 to −0.0125), 7/7 | −0.0214 (−0.0229 to −0.0200), 7/7 | 0.25841 → 0.25873 |

- **Adopted.** Every interval excludes zero on both season sets, so the adoption rule holds and
  `ADOPTED_PROP_MODELS` now names the new candidate for each market. The gains are small: about
  0.4-0.5% of CRPS for points and PRA, where the spread was wrong for low-scoring players, and
  under 0.15% for rebounds and assists. Against the books nothing changes: the close still wins in
  every market, and for PRA the new model's Brier at the posted line is slightly worse even though
  its CRPS over every line is better.
- **Not adopted.** The mean correction removes the bias (+0.10 to +0.17 for points and PRA falls
  to about 0) but does not lower the CRPS, so the over-prediction was costing almost nothing. The
  combination of all three is as good as the best single idea, not better.
- **Leakage.** `gold.team_allowed_by_position` reads earlier games only; the truncation check
  matched it cell by cell at the default cutoffs (0 differing cells, matched by game, team and
  bucket).

### Model search, feature engineering and Bayesian models (2026-11-03)

Three rounds, each judged by the adoption rule on both season sets (choose on 2012-2018, confirm
on 2019-2025; the paired interval excludes 0, or at least 6 of 7 seasons improve by 0.5%).

**1. BaseballModel's strikeout search** (`prop_search.py`, `prop_model --market <m> --search`; 4.6
to 4.9 hours per market). The ten families are tuned by cross-validation on the earlier seasons
and the winner is chosen on a selection slice, then scored on a holdout. None was adopted: the
search winner beats the adopted model's settings on the holdout slice in three markets, yet loses
to it in the walk-forward, which refits every season.

| Market | Search winner (selection slice) | Holdout CRPS, winner vs adopted settings | Walk-forward vs adopted, 2012-2018 | 2019-2025 |
|---|---|---|---|---|
| Points | MLP | 3.5376 vs 3.5334 | +0.0205 (+0.0169 to +0.0242), 0/7 | +0.0054 (+0.0028 to +0.0084), 1/7 |
| Rebounds | Ensemble (XGBoost + LightGBM + CatBoost) | 1.3753 vs 1.3790 | +0.0028 (+0.0020 to +0.0036), 1/7 | +0.0006 (−0.0002 to +0.0013), 4/7 |
| Assists | Ensemble | 0.9738 vs 0.9798 | +0.0009 (+0.0003 to +0.0015), 1/7 | +0.0031 (+0.0025 to +0.0037), 0/7 |
| PRA | Ensemble | 4.5430 vs 4.5680 | +0.0106 (+0.0078 to +0.0134), 1/7 | +0.0104 (+0.0074 to +0.0136), 2/7 |

(A positive difference is worse.) The holdout is one split with its own recalibration; the
walk-forward is the project's yardstick, so it decides.

**2. Feature engineering and the exact Bayesian models** (`prop_model --market <m> --fe`; the
candidates were registered in `prop_model.FE_CANDIDATES` before any was scored). Each group is
added to the adopted inputs:

* `bayes`: `gold.player_bayes_rates`, a Gamma-Poisson belief per player and stat (points,
  rebounds, assists per minute; posterior mean, sd and shape, updated after every appearance, with
  forgetting 0.97, prior strength 25 minutes and the league rate of his height bucket as the
  prior; settings tuned on 2011-2018);
* `ewm`: exponentially weighted minutes (half-lives 3, 7, 15 appearances);
* `h2h`: his earlier rate against this opponent, shrunk to his own with 150 minutes;
* `kalman`: the game's Kalman margin (`gold.game_kalman`), for the game script;
* `engineered`: expected minutes times the Bayesian rate, his share of the team's projected
  total, the team's and the opponent's projected totals, the two teams' mean pace and the minutes
  at risk in a blowout (16 `eng_*` columns). **Only rotation players** (expected minutes of 15 or
  more) enter a total or a share: a first version summed every appearance, gained 0.6-1.0% and was
  discarded when it was seen that a deep-bench appearance depends on garbage time and so on the
  score. Its saved runs were also stale, because the cache key did not include column values; it
  now does for the columns added since 2026-11-02.

| Market | CRPS 2012-2018, previous model → engineered | Paired difference, choice seasons | Confirmation seasons |
|---|---|---|---|
| Points | 3.2264 → 3.2161 | −0.0103 (−0.0123 to −0.0082), 7/7 | −0.0180 (−0.0203 to −0.0158), 7/7 |
| Rebounds | 1.3798 → 1.3746 | −0.0051 (−0.0061 to −0.0042), 7/7 | −0.0085 (−0.0095 to −0.0076), 7/7 |
| Assists | 0.9000 → 0.8952 | −0.0048 (−0.0055 to −0.0040), 7/7 | −0.0076 (−0.0084 to −0.0068), 7/7 |
| PRA | 4.2027 → 4.1835 | −0.0192 (−0.0221 to −0.0162), 7/7 | −0.0330 (−0.0364 to −0.0298), 7/7 |

* **Adopted: the engineered columns, every market** (0.3% of CRPS for points, 0.4% rebounds, 0.5%
  assists and PRA). `ADOPTED_PROP_MODELS` names them; `ADOPTED_BEFORE_ENGINEERED` keeps the
  previous models, which the search and feature-engineering challengers are judged against.
* **Not adopted, alone** (2012-2018 CRPS against the previous model, which is points 3.2264,
  rebounds 1.3798, assists 0.9000, PRA 4.2027): the Bayesian rates (3.2256, 1.3798, 0.9002, 4.2042),
  the weighted minutes (3.2267, 1.3803, 0.9002, 4.2038), the head-to-head rates (3.2271, 1.3799,
  0.9003, 4.2045) and the Kalman margin (3.2273, 1.3799, 0.8999, 4.2031): every change is under
  0.1%. The Bayesian rate times expected minutes **on its own** (no model) is 2-4% worse than the
  adopted model (3.2975, 1.4032, 0.9180, 4.3451) though far better than a season average.
* **Stacking.** Every group on top of the engineered columns (`all+bayes+ewm+h2h+kalman+engineered`)
  is no better than the engineered columns alone: the choice-season intervals span 0 in all four
  markets (points −0.0003, rebounds +0.0001, assists +0.0003, PRA +0.0007), so nothing is stacked.

**3. The hierarchical PyMC models** (`prop_bayes.py`, `win_bayes.py`).

* **Props** (`prop_model --market <m> --pymc`): `log mu = log(minutes) + x·b + u[player] +
  w[opponent]`, mean-field ADVI on minibatches. The `core` inputs lose to the adopted model in
  every market (CRPS 3.3474, 1.4193, 0.9387, 4.4382 against 3.2161, 1.3746, 0.8952, 4.1835 on
  2012-2018; paired differences +0.131, +0.045, +0.043, +0.255 on the choice seasons and +0.206,
  +0.057, +0.060, +0.341 on the confirmation seasons, 0/7 seasons better in all eight). The
  variant on every column is unstable (RMSE 9-41: ADVI does not converge on the collinear inputs).
  Not adopted.
* **Moneyline** (`win_model --choose --only "bayes "`, `model_experiments --bayes`): a logistic
  regression whose coefficient scale is learned per input group (non-centred, NUTS via nutpie, 2
  chains; 3-17 divergences per fit, R-hat 1.02 or less on the shown fits, up to 1.06 on others).
  It learns that Elo matters most (group scale 0.63; availability 0.26-0.28, form 0.15,
  rest 0.10-0.12). The best, `bayes availability`, differs from the adopted model by −0.00010 Brier
  on 2012-2018 (−0.00029 to +0.00008, 4/7 seasons) and −0.00002 on 2019-2025 (−0.00012 to
  +0.00007, 4/7). Not adopted: a tie.
* **Kalman strengths** (`team_bayes.py`, `gold.game_kalman`): Brier 0.20883 on 2011-2018 against
  Elo's 0.20920 at its best, a plateau across carry 0.9-1.0 and observation variance 121-144;
  as a model of its own (`kalman recalibrated`) it beats Elo alone by −0.00048 Brier on 2012-2018
  (−0.00113 to +0.00020, 6/7 seasons) and −0.00173 on 2019-2025 (−0.00264 to −0.00087, 7/7), a
  better strength estimate but not the adopted model. Inside the adopted model it adds nothing:
  swapped for Elo (`availability kalman-for-elo C=0.1`) it changes Brier by −0.00006 and −0.00004
  (3/7 and 4/7 seasons), and added on top (`kalman` suite, best `availability+kalman C=0.01`) by
  −0.00007 on 2012-2018 and −0.00018 on 2019-2025 (intervals span 0, 5/7 and 4/7 seasons). Not
  adopted. The filter's own **home advantage**, learned with
  no tuning: 3.1 points in 2011-12 falling to 2.53 in 2024-25, 2.49 in 2025-26 and 2.46 so far in 2026-27, while the
  home-win rate went from about 59% to about 55% (README §9, item 2).
* **Leakage.** The truncation check found that the first Kalman build read a game after earlier
  games of the same day had updated the shared home advantage and covariance (4 to 75 differing
  cells at a cutoff). The filter now reads all of a day's games from the state at the start of the
  day and updates afterwards; `gold.game_kalman` matches the truncated rebuild at all 8 cutoffs
  (0 differing cells), the settings were re-tuned (unchanged) and every Kalman result above was
  re-run on the corrected table. `gold.player_bayes_rates` matched at all cutoffs.

### Data-quality audit (2026-11-03)

A full audit of the warehouse (`data/research/reports/data quality audit 2026-11-03.md` and
`.html`) found every key unique and every played game reconciling (team points equal the players',
scores, mirrored opponent lines, saved labels), and these problems, now fixed:

* **Box scores stored mid-game.** CHA–PHI (2026-10-31), ORL–BOS and IND–BKN (2026-11-01) were
  fetched while being played (120 minutes, no result) and never replaced, since the load skipped
  stored keys; silver keeps only games with a result and `upcoming_games` drops final games, so
  the three were in no game table, and Elo and every rolling feature of six teams missed a game.
  The load now replaces a game stored without a result once the fetch has it, and the
  `every_schedule_final_game` gate fails the build if a game final for 6 hours is missing.
* **A player's minutes from a wrong advanced row.** Booker's 34-minute game (2026-10-26) had 0.0
  minutes in the advanced log, so it was not an appearance; the box score now wins when the two
  disagree by more than 5 minutes (`player_sources.played_minutes_sql`).
* **Stale player and prop tables.** The half-hourly injury refresh rebuilt player features but not
  `gold.player_bayes_rates`, and nothing rebuilt the prop tables after silver; the refresh now
  includes `player_bayes` and the daily update the prop players and closing lines.
* **Experience of undrafted players** was `NULL` (14% of player-games); it now counts from the
  first season played, as `team_roster_detail` already did. The prop models' saved results were
  computed before this change.
* **Bio values**: draft number 0 and impossible draft years are read as `NULL`; the `meta` tables
  have optional contracts; the three `meta.prop_*` tables are documented as created on first use.

The truncation check passes for `gold.player_game_features`, `gold.team_roster_detail` and
`gold.player_bayes_rates` after the changes.

### 200 research ideas (2026-11-16)

`data/research/reports/200 research ideas 2026-11-16.md` lists 200 untested ideas for the
moneyline, prop and betting models, none repeating the 100-datapoint report or the tested prop
groups: new data (play-by-play stints, starters, the official injury archive, referees, tracking),
player ratings behind availability (RAPM, DARKO-style), availability information, moneyline
features and model structure, protocol checks, props minutes, rates and distributions, new markets,
betting analysis and research tooling. Each row has a model, a cost, a priority and Effect/Status
columns to fill in as it is tested; a recommended first batch closes the report. Every test keeps
the rules of §4 (registered before scoring, chosen on 2012-2018, confirmed on 2019-2025).

**Validated against the raw data** (2026-12-03,
`data/research/reports/validation of the 200-ideas build 2026-12-03.md`): stints and player
events tie to the box scores (team counts exact but one cell in 25,000; player plus-minus 99.9%;
on-court points within a point of the NBA's for 99.7%), every dated research function is unchanged
by later games on real data, injury designations order as they should (Out → appeared 0.08%,
Questionable 52%) on all 15,036 reports, parsed with pdfplumber and matched row for row to a PDFKit read, and
Basketball-Reference trades, suspensions, salaries, drafts and RAPTOR names tie to who played.
Nine fixes came of it (the substitution rule, feed quirks, assister names, the win-probability
spread, page character sets, trade directions, injury-report player matching, Kalman priors
required). Shot zones, officials and period scores tie to the box scores too, and the dated
functions of `availability`, `ratings`, `team_ratings` and `props` are unchanged by later games
on real warehouse tables.

**The diagnostics batch** (section M of the report, read-only): the adoption rule detects a true
gain of −0.0005 on both season sets only about 9% of the time for a roster-sized change; the
close's lead over the model is information outside the warehouse (the model's inputs explain a
third of where the market disagrees, and that part carries no signal); perfect team-strength
knowledge would gain at most 0.0027 Brier, less than the gap to the close; models without the
availability inputs show no closing-line value.

**The first moneyline batch** (2026-11-16; `model_experiments --first-batch --record`; 21
candidates in `win_model.FIRST_BATCH_CANDIDATES`, registered before any was scored, each idea on
the adopted model and on `FAMILY_BASELINE`, its best on 2012-2018 judged against that base):

| Idea | On the adopted model (2012-2018 / 2019-2025, seasons better) | On `availability C=0.1` | Adoptable |
|---|---|---|---|
| 86 margin ridge (best alpha=1000 / alpha=1) | **−0.00234 (CI −0.00334 to −0.00130, 7/7) / −0.00087 (−0.00165 to −0.00004, 7/7)** | −0.00010 (4/7) / −0.00038 (5/7) | **yes, on the adopted model** |
| 90 half-life weights (best 8 seasons) | +0.00012 (0/7) / +0.00026 (2/7) | −0.00000 (2/7) / −0.00006 (5/7) | no |
| 91 rolling window (best 5 seasons) | +0.00019 (1/7) / +0.00166 (0/7) | +0.00001 (1/7) / +0.00008 (4/7) | no |
| 106 no training on 2019-20, 2020-21 | 0 by construction / +0.00058 (1/7) | 0 / +0.00021 (0/7) | no |
| 100 league home trend | +0.00115 (4/7) / +0.00011 (1/7) | +0.00068 (4/7) / −0.00013 (5/7) | no |
| 118 era z-scores | −0.00014 (2/7) / −0.00001 (4/7) | (no era inputs) | no |

* **The margin model** (`all columns C=0.01 margin ridge alpha=1000`: a ridge on the home margin
  over the adopted model's 135 inputs, read as `Φ(μ/σ)`) scores 0.20536 on 2012-2018 and 0.20962 on
  2019-2025, against 0.20770 and 0.21049 for the adopted model, better in all 14 seasons. Against
  `FAMILY_BASELINE` it ties on 2012-2018 (−0.00003, interval −0.00121 to +0.00115) and wins on
  2019-2025 (−0.00238, −0.00371 to −0.00119, 7/7): the first model at least as good as the family
  baseline where choices are made and better than both after. On the 7,944 games with a close
  it narrows the gap to the market from +0.00330 to +0.00247 (every season narrower). Its
  calibration slope is 1.11-1.13 (slightly timid), and alpha=1000 is the largest alpha registered,
  so a wider grid was not tried. **Not adopted yet**: `ADOPTED_MODEL` is the owner's decision.
* **Nothing else helps.** Discounting or dropping old seasons loses (the extra data is worth more
  than the drift costs); dropping the short seasons hurts the confirmation seasons; the league's
  recent home edge hurts on 2012-2018 (the adopted inputs already carry it through Elo and the
  schedule); the era z-scores change nothing, because almost every input is a home − away
  difference, in which the league level cancels.
* **Already in, so not built**: idea 76 (Elo already has FiveThirtyEight's margin multiplier with
  the autocorrelation term) and 107 (all 172 bubble games are already neutral).
* **Leakage**: `gold.league_trends` matches its truncated rebuild at all 8 default cutoffs (0
  differing cells; `truncation_check --tables gold.game_context gold.league_trends`).

**The first prop batch** (2026-11-17; `prop_model --market <m> --first-batch` and
`--new-features`; every candidate registered before it was scored, on each market's adopted
configuration; report §M8). CRPS differences against the adopted model, 2012-2018 / 2019-2025:

| Market | Model change (162 modeled dispersion, 171 per-player dispersion, 173 bagging, pruned inputs) | New inputs (`gold.player_extra_features`: 123, 124, 132, 153/154) |
|---|---|---|
| Points | **171: −0.00271 (7/7) / −0.00345 (7/7), adoptable** | **all four groups: −0.00218 (6/7) / −0.00135 (5/7), adoptable** |
| Rebounds | **173: −0.00057 (7/7) / −0.00033 (7/7), adoptable** | all four: −0.00101 (6/7) / −0.00014 (4/7), no |
| Assists | 173: −0.00008 (5/7) / −0.00021 (6/7), no | none beat the adopted model on 2012-2018 |
| PRA | 173: −0.00185 (7/7) / −0.00024 (4/7), no | **all four: −0.00243 (6/7) / −0.00259 (7/7), adoptable** |

* The modeled dispersion (162) and the pruned inputs are worse in every market. What hurts the GLM
  in §M7 does not hurt the booster.
* The gains are 0.02-0.11% of the CRPS: real (the intervals exclude 0) but small against what the
  minutes leave. The two points gains are on different axes (dispersion, mean), so their
  combination was scored next (below). The single candidates were not adopted: the owner's
  decision.
* **The points combination** (`prop_model.COMBINATION_CANDIDATES`, registered 2026-11-17 before it
  was scored: the four new groups with per-player dispersion) beats the earlier points model by
  −0.00497 (7/7) on 2012-2018 and −0.00477 (7/7) on 2019-2025, with both intervals below 0. It
  also beats each part on both sets: the two gains add up. **Adopted for points on 2026-11-17**
  by the owner's decision: `ADOPTED_PROP_MODELS["points"]` names it, and
  `ADOPTED_BEFORE_FIRST_BATCH` keeps the models the batch was built on and judged against
  (`--first-batch` and `--new-features` still compare with those). Rebounds, assists and PRA
  are unchanged. The `Props_Points` notebook and `prop_predict --market points` read the new
  model; its inputs come from `gold.player_extra_features`, built daily.
* **The minutes batch** (2026-11-17, report §M9; `prop_model --minutes-batch`,
  `MINUTES_BATCH_CANDIDATES`, registered before scoring and judged against the adopted models).
  The **minutes spread** (121/129: two quantile boosters on minutes in each fold, with the
  dispersion scaled per quintile of their 10th-90th percentile range) and the **return ramp**
  (128/47: `games_since_return`, `last_absence_games`) meet the rule for points (spread + ramp,
  −0.00177 7/7 / −0.00079 6/7), rebounds (spread, −0.00013 / −0.00016) and PRA (spread + ramp,
  −0.00398 7/7 / −0.00219 7/7), but not for assists. **Adopted for points, rebounds and PRA on
  2026-11-17** by the owner's decision: `ADOPTED_PROP_MODELS` names the three winners, and
  `ADOPTED_BEFORE_MINUTES_BATCH` keeps the models the batch was judged against. Assists is
  unchanged. The notebooks and `prop_predict` read the new models; the minutes spread is refit
  in each fit, so it needs no new table.
* **The PRA combination** (2026-11-17, report §M9; `prop_model --market pra --pra-combination`,
  `PRA_COMBINATION_CANDIDATES`, registered before scoring): the first batch's new inputs with the
  minutes spread and return ramp meet the rule against the adopted PRA model (−0.00296 6/7 /
  −0.00377 7/7). **Adopted for PRA on 2026-11-17** by the owner's decision;
  `ADOPTED_BEFORE_PRA_COMBINATION` keeps the model it was judged against.
* **The context batch** (2026-11-17, report §M10; `prop_model --context-batch`,
  `CONTEXT_BATCH_CANDIDATES`, registered before scoring and judged against the adopted models):
  the competition for each stat (141), per-possession rates (148) and the game script (125/133)
  in `gold.player_extra_features`, alone and together. **None meets the rule**: every 2012-2018
  interval crosses 0 (best: PRA game script −0.00083, points all three −0.00037, rebounds
  −0.00010; assists worse). Nothing adopted.
* **The distribution batch** (2026-11-17, report §M11; `prop_model --distribution-batch`,
  `DISTRIBUTION_BATCH_CANDIDATES`, registered before scoring and judged against the adopted
  models). **Zero-inflation** (161, `*_zero`) meets the rule for points (−0.00313 7/7 / −0.00371
  7/7) and rebounds (−0.00015 / −0.00016), not assists or PRA. The **joint PRA dispersion** (165,
  `*_joint`) meets it on 2012-2018 (−0.00111 6/7) but not on 2019-2025 (−0.00031, interval
  crosses 0). **Zero-inflation adopted for points and rebounds on 2026-11-24** by the owner's
  decision (`ADOPTED_BEFORE_ZERO_INFLATION` keeps the earlier models). The share of extra zeros
  runs through the pricing functions, `prop_predict`, the book comparison, the reports and the
  notebooks. `paired_crps` scores each side's own `zero`.
* **The tracking batch** (2026-12-07, report §M19; `prop_model --tracking-batch`,
  `TRACKING_BATCH_CANDIDATES`, registered before scoring): `gold.player_tracking_features` on each
  adopted model (ideas 138, 139). **None meets the rule.** Rebounds (+0.00014 / −0.00050, 4/7 and
  7/7) and assists (−0.00021 / −0.00043, 5/7 and 7/7) improve on 2019-2025 only, by under 0.05% of
  CRPS; points is flat and PRA worse (+0.00075 / +0.00166). Tracking starts in 2013-14, which leaves
  the 2012-2018 seasons little to learn from. Nothing adopted.
* 167/168 (PIT recalibration, fair-line bias) are deferred: they change
  the distribution's form, not its inputs.
* `gold.player_extra_features` is built daily (`daily_update` step `player_extra`, also in the
  hourly injury refresh) and matches its truncated rebuild at all 8 cutoffs.

**Stint player ratings** (2026-12-04, report §M12; ideas 26, 29, 45, 80; `model_experiments
--suite rapm rapm_split --record`; candidates registered in `win_model.CANDIDATES` before
scoring). `gold.team_rapm` rates the availability rotation with stint RAPM. On
`FAMILY_BASELINE`, family `rapm` meets the rule in both season sets: **−0.00198 (7/7) on 2012-2018
and −0.00129 (7/7) on 2019-2025** (the same against `availability C=0.01`, so the gain is the
rating, not the penalty). It is the first input of either research round to help where choices
are made. Offence and defence apart (`rapm_split`) add nothing; on the compact base it is not
confirmed. Added to the adopted model (`all columns+rapm C=0.01`): −0.00086 (6/7) on 2012-2018,
−0.00036 (4/7, interval crosses 0) on 2019-2025, not confirmed. `availability+rapm C=0.01`
(14 inputs) ties the adopted model on 2019-2025 (+0.00022, 4/7) and beats it on 2012-2018
(−0.00429, 7/7). Nothing adopted; the choice is the owner's. **No leakage** (independent audit,
2026-12-04, report §M12): each date's ratings read only stints from earlier dates (identical
when every stint from that date on is removed or scrambled), stored values recompute exactly,
the rotation's only same-game fact is who appeared, `truncation_check` passes at 14 cutoffs
and one day past four more, each season is predicted from earlier seasons only (identical with
later labels flipped), C was chosen on 2012-2018, and no RAPM input alone reaches AUC 0.72.

**The stint and play-by-play batch** (2026-12-04, report §M13; ideas 27, 28, 61, 63, 65, 69;
`model_experiments --suite rapm_box rapm_luck garbage_net xefg lineup_avail officials`; 18
candidates registered before scoring, `win_model.STINT_BATCH_FAMILIES`). Box-prior RAPM meets the
rule against the family baseline (−0.00214 7/7 / −0.00125 7/7) but against plain RAPM only on
2012-2018 (−0.00015 6/7; +0.00004 4/7 on 2019-2025, not confirmed). Luck-adjusted RAPM (rebuilt to
the idea's specification, §M17) adds nothing to plain RAPM (+0.00013 / −0.00006). Garbage-time-filtered net rating, expected eFG%, lineups without tonight's
missing players and the referee crew do not meet the rule (each within ±0.0002 of
`availability C=0.01` on 2019-2025). Nothing adopted. The three tables pass `truncation_check`
at all eight cutoffs, with the next day's totals (0 differing cells).

**The RAPM variants on the adopted model** (2026-12-07, report §M18; `all columns+rapm_box` and
`all columns+rapm_luck` at C=0.01, registered before scoring). Neither is adoptable: −0.00099 (7/7)
/ −0.00042 (3/7) for the box prior and −0.00071 (6/7) / −0.00036 (4/7) for the luck adjustment
against `all columns C=0.01`, better on 2012-2018 and not confirmed on 2019-2025, as plain RAPM was.

**The availability batch** (2026-12-04, report §M15; ideas 34, 35; `model_experiments --suite
replacement_missing projected_minutes`; 6 candidates registered before scoring,
`win_model.AVAILABILITY_BATCH_FAMILIES`). Missing strength net of the bench that takes the
minutes adds nothing (+0.00000 / −0.00004 against `availability C=0.01`). Strength with the
available players' minutes scaled to 240 helps on 2019-2025 only (−0.00011, 6/7, interval reaches
0; +0.00007 on 2012-2018): its first −0.00027 included the bench's appearance, a same-game fact
that depends on the result, removed in §M17. Both correlate 0.94-0.98 with the availability
inputs. Nothing adopted. The new
table passes `truncation_check` (8 cutoffs, 0 differing cells).

**The structure batch** (2026-12-04, report §M16; ideas 75, 93; `src.analysis.structure_batch`,
registered before scoring in the module's docstring, not `win_model.CANDIDATES`). One principal component per feature family in place of the 135 raw
columns: −0.00250 on 2012-2018 against the adopted model, +0.00002 on 2019-2025. An elastic net
whose C and L1 ratio are chosen inside each fold: −0.00181 / −0.00042 (5/7, interval crosses 0) on
the adopted model's inputs, nothing on the family baseline's. Both mend the adopted model's
overfitting of the early, small training sets and are not confirmed. Nothing adopted.

**How much who appeared flatters the backtest** (2026-12-04, report §M14; ideas 3, 46, 60;
`src.analysis.injury_rescoring`). Each season of 2021-2025 was predicted by its usual fit again,
with the availability inputs taken from the official injury report an hour before tip-off.
Under the live rule (Out and Doubtful missing), Brier rises +0.00068 for `availability C=0.1`
and +0.00050 for `availability+rapm C=0.01`, worse in 3 of 5 seasons each. Both intervals cross 0.
For **the adopted model**, all 39 of its inputs that read who appeared were rebuilt from the report
(its roster-detail and lineup tables by their own builders), and Brier rises **+0.00084** (+0.00003
to +0.00162, worse in 4/5 seasons). That is about a sixth of the gap to the close: live, expect
it to score about 0.0008 worse than its backtest. **The ladder** (idea 50, `--ladder`):
the same rescoring at other leads before tip-off costs the adopted model +0.0040 at 24 h, +0.0022
at 6 h, +0.0015 at 3 h and +0.0003 at 30 minutes; with no report at all, +0.0060. The report is
worth more than the whole gap to the close, and how early a prediction is made matters about as
much as which model makes it (NBA report only; ESPN lists long-term absences earlier). Counting each player at P(plays) for his designation (Questionable 59%,
Doubtful 1.6%, Out 0.005%) is not clearly better than the in/out rule (−0.00042, interval
−0.00095 to +0.00011).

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
$PY -m src.modeling.win_model --compare "availability C=0.1"   # a candidate vs the adopted model (all columns C=0.001)
$PY -m src.modeling.model_runs --history
$PY -m src.features.team_strength --tune                 # Elo sweep, 2011-2018
$PY -m jupyter nbconvert --to notebook --execute --inplace src/notebooks/NBAModel.ipynb
$PY -m src.warehouse.daily_update                        # the whole daily update; --skip-fetch rebuilds only
$PY -m src.modeling.predict --model "all columns C=0.01" --no-save   # any registered candidate
$PY -m jupyter nbconvert --to notebook --execute --inplace src/notebooks/TodaysPredictions.ipynb
$PY -m src.odds.odds_api_pull --dry-run                  # NBA moneyline pull: plan and credits
$PY -m src.odds.odds_api_props_pull --markets standard --probe 12   # which prop markets exist (≤2,760 credits)
$PY -m src.odds.odds_api_props_pull --markets player_points --dry-run   # props plan and credits
$PY -m src.odds.odds_api_pull                            # the pull itself (spends credits)
$PY -m src.odds.odds_api_load                            # pull file -> bronze and silver
$PY -m src.odds.odds_api_match                           # events -> game_id
$PY -m src.odds.odds_api_close                           # closing lines -> platinum.game_odds
$PY -m src.odds.odds_api_props_load                      # props pull file -> bronze and silver
$PY -m src.odds.odds_api_props_players                   # prop player names -> NBA player_id
$PY -m src.odds.odds_api_props_close                     # closing prop lines -> platinum.player_prop_lines
$PY -m src.features.team_allowed                         # gold.team_allowed
$PY -m src.features.player_game_features                 # gold.player_game_features (after player_availability and the injury report)
$PY -m src.features.position_allowed                     # gold.team_allowed_by_position (after player_game_features)
$PY -m src.features.team_bayes                           # gold.game_kalman (after silver; --tune sweeps its variances on 2011-2018)
$PY -m src.features.player_bayes                         # gold.player_bayes_rates (after player_game_features; --tune)
$PY -m src.features.player_extra                         # gold.player_extra_features (after player_game_features)
$PY -m src.modeling.prop_model --market points --first-batch    # 200-ideas report: dispersion, bagging, pruned inputs
$PY -m src.modeling.prop_model --market points --new-features   # 200-ideas report: the gold.player_extra_features groups
$PY -m src.modeling.prop_model --market points --minutes-batch  # 200-ideas report: minutes-spread dispersion (121, 129), return ramp (128, 47)
$PY -m src.modeling.prop_model --market pra --pra-combination  # PRA's new inputs with the minutes spread, against the adopted PRA model
$PY -m src.modeling.prop_model --market rebounds --context-batch  # 200-ideas report: competition (141), per possession (148), game script (125, 133)
$PY -m src.modeling.prop_model --market pra --distribution-batch  # 200-ideas report: zero-inflation (161), joint PRA dispersion (165)
$PY -m src.modeling.prop_model --market rebounds --tracking-batch  # 200-ideas report: tracking (139 rebounds, 138 assists)
$PY -m src.warehouse.player_platinum                     # platinum.player_game_features, the allowlist and the player views
$PY -m src.modeling.prop_model --market points --choose  # prop candidates on 2012-2018 (also rebounds, assists, pra; --only NAME ...)
$PY -m src.modeling.prop_model --market points --confirm --compare "lightgbm poisson all binned" --book
$PY -m src.modeling.prop_model --market points --min20 --choose --confirm --vs-general --book   # the 20+ minute model
$PY -m src.modeling.prop_predict --market points --no-save   # project the next day's player props (fair lines)
$PY -m src.modeling.prop_predict --market points --min20 --no-save   # the 20+ minute model's projections
$PY -m src.modeling.prop_notebooks                       # regenerate Props_Points/Rebounds/Assists/PRA.ipynb (--check: fail if stale)
$PY -m jupyter nbconvert --to notebook --execute --inplace src/notebooks/Props_Points.ipynb
$PY -m src.analysis.truncation_check --tables gold.player_game_features gold.team_allowed gold.team_allowed_by_position
$PY -m src.modeling.prop_model --market points --compare "lightgbm poisson all mean-binned" --against "lightgbm poisson all binned"
$PY -m src.modeling.backtest                             # value-bet backtest vs the closing line
$PY -m src.modeling.backtest --search-winner             # the same, betting the model search's winner
$PY -m src.modeling.backtest --candidate "availability+lineup14 C=0.01"   # a registered candidate
$PY -m src.nba.fetch_advanced_logs --seasons 2026        # advanced logs and bios (season-wide)
$PY -m src.nba.fetch_game_detail                         # per-game plays, rotations, summaries (resumes; ~20 h)
$PY -m src.nba.fetch_game_detail --seasons 2012 --sample 15   # a spread sample of a season
$PY -m src.nba.fetch_game_detail --endpoints tracking hustle matchups   # the second pass (props)
$PY -m src.nba.load_game_detail                          # saved files into bronze and silver.stints
$PY -m src.nba.load_tracking                             # saved tracking box scores into bronze
$PY -m src.features.player_tracking                      # gold.player_tracking_features (then player_platinum)
$PY -m src.nba.fetch_season_detail                       # season dashboards (after fetch_game_detail)
$PY -m src.nba.fetch_season_detail --only roster         # the rosters only (add --seasons 2026 --refetch to refresh)
$PY -m src.nba.load_team_rosters                         # then bronze.nba_team_rosters (before load_injury_reports)
$PY -m src.nba.fetch_injury_reports                      # official injury-report PDFs, 2020-21 on (quarter-hours from 2025-12-22; resumes; hours)
$PY -m src.nba.load_injury_reports --parse               # the PDFs into parquet, warehouse closed (about 35 minutes; --new-only --seasons 2026: seconds)
$PY -m src.nba.load_injury_reports                       # then bronze.nba_injury_reports (outside 3-11 PM)
$PY -m src.bbref.fetch_bbref                             # transactions, team pages, drafts (resumes; ~40 min)
$PY -m src.bbref.fetch_bbref --seasons 2026 --refresh-current   # this season's pages again
$PY -m src.bbref.fetch_college                           # drafted players' college pages (after fetch_bbref)
$PY -m src.features.lineup_metrics                       # gold.team_lineup_metrics and ...lineup10_metrics (after player_availability)
$PY -m src.features.team_rapm                            # gold.team_rapm: stint RAPM behind the rotation (after player_availability)
$PY -m src.features.team_rapm_variants                   # gold.team_rapm_variants: box-prior and luck-adjusted RAPM
$PY -m src.features.pbp_strength                         # gold.team_pbp_strength: garbage time, shot quality, lineups tonight
$PY -m src.features.availability_variants                # gold.team_availability_variants: ideas 34, 35 (research copy)
$PY -m src.features.officials                            # gold.game_officials: referee crews (backtest only)
$PY -m src.modeling.win_model --choose --only "all columns"       # just the matching candidates
$PY -m src.modeling.win_model --choose --no-cache        # refit every run (default: reuse data/models/win/)
$PY -m src.modeling.win_model --compare "all columns lineup10 C=0.01" --against "all columns C=0.01"
$PY -m src.modeling.model_experiments --suite all        # every feature family vs the adopted model
$PY -m src.modeling.model_experiments --history
$PY -m sports_core.run_models --list                     # every model search of all three projects; NBA:points runs one, --check tries it
$PY -m src.modeling.model_search                         # BaseballModel's model search (saved for the notebook)
$PY -m src.modeling.prop_search --market points pra       # BaseballModel's strikeout search on a prop market (hours; saved)
$PY -m src.modeling.prop_model --market points --search  # its winner against the model adopted before the engineered columns, both season sets
$PY -m src.modeling.prop_model --market points --fe      # feature engineering and the Bayesian rate model vs the adopted model
$PY -m src.modeling.prop_model --market points --pymc    # the hierarchical PyMC model vs the adopted model (hours)
$PY -m src.modeling.model_experiments --suite kalman     # the Kalman family on top of the adopted moneyline model
$PY -m src.modeling.win_model --choose --only bayes      # the hierarchical Bayesian logistic regressions (PyMC)
$PY -m src.modeling.model_experiments --all-columns --record   # the model on every column vs the adopted model
$PY -m src.modeling.model_experiments --first-batch --record   # 200-ideas report, first batch (ideas 86, 90, 91, 100, 106, 118)
$PY -m src.features.league_trends                        # gold.league_trends (after game_context)
$PY -m src.modeling.input_groups                         # which inputs help (group ablation)
$PY -m dashboards.build_betting_roi_dashboard            # the betting dashboard (after model_search and odds_api_close)
$PY -m src.analysis.truncation_check                     # leakage check of every gold table
$PY -m src.analysis.adoption_power --out DIR           # 200-ideas diagnostics (read-only): 109, the adoption rule's power
$PY -m src.analysis.model_vs_close --out DIR           # 113/114, where the model loses to the close
$PY -m src.analysis.odds_diagnostics --out DIR         # 184, 187, 188, 189 (--no-hourly: the odds tables only)
$PY -m src.analysis.oracles --out DIR                  # 196, oracle upper bounds
$PY -m src.analysis.injury_rescoring --out F.parquet   # 3/46/60, the backtest rescored with the injury report (~5 min)
$PY -m src.analysis.injury_rescoring --ladder          # 50, the same at 24 h, 6 h, 3 h, 1 h and 30 min before tip
$PY -m src.analysis.structure_batch                     # 75, 93: one component per family, inner elastic net
$PY -m src.modeling.prop_input_groups --market points  # 199, which input groups help a prop model
$PY -m src.warehouse.warehouse --list
$PY -m src.warehouse.warehouse --check                   # freshness and each game-day source's latest update time
$PY -m src.warehouse.warehouse --validate                # contracts, update times, prediction order
$PY -m src.core.data_sync push                            # back up warehouse and raw/ to R2
$PY -m src.core.data_sync pull                            # restore (--force overwrites local files)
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
   The Kalman filter (`gold.game_kalman`) learns its own home advantage from the scores: 3.1 points
   in 2011-12 falling to 2.5 by 2024-25, tracking the drift, but putting it in the model changed
   nothing (§7, 2026-11-03).
3. Short seasons (2019-20 bubble, 2020-21 72 games with few fans) are kept in training and
   scoring; BaseballModel isolates its 2020. A pre-registered candidate that drops them from
   training would settle it.
4. Team identity changes over the period are not mapped (IDs are stable; names and
   abbreviations can change).
5. Odds cover the 2019-20 bubble (from 2020-07-30) to 2026-27 so far for moneylines, but player props only from 2023-05-03 (the provider's start) and with no opening line; the season in progress needs a new pull as it goes. With three odds seasons, choose-then-bet has only two bet seasons, too few to
   tell a small edge from noise either way.
6. The three NBA Cup finals are in `silver.games` but have no close (`has_close` false): the
   odds pull was made before they were loaded, so it skipped their days. Three game days would
   fill them (a new pull, which spends credits).
7. The base game logs give player minutes as whole numbers, so a team's player minutes can sum
   to 240 ± 4; the prop features read the advanced log's fractional minutes (`player_sources.played_minutes_sql`), but the moneyline availability rating's expected minutes still use the base log's whole minutes. Nine
   fringe player-seasons (1-7 games each) have no bio row, so their age and height are missing
   from the roster columns. An undrafted player's experience counts from his first season in the
   data, so for one who began before 2010-11 it starts at 2010-11.
8. **Player-prop data quirks, kept as delivered** (the tables have contracts since 2026-11-02;
   their keys are also enforced when they are built). A FanDuel snapshot in five games carries
   another same-day game's players (they match as `league_season` or stay `unmatched`, and the
   closing-line rules drop both); Mark Williams is priced as a Laker in LAL–IND on 2025-02-08
   after his voided trade (`league_season`); nine snapshots on 2024-02-25 and 2025-04-15 are 20
   minutes to 4 hours old (a book falls back to an earlier fresh snapshot or is dropped); FanDuel quotes Khris Middleton
   at −100000 on three rows and Hard Rock a whole-number 21.0 line for LaMelo Ball; BetRivers and
   Fanatics list about 10 players a game against about 14 at the others. The injury report starts in 2026, so priced-but-absent players
   (`team_season`) cannot be checked against it.
9. **Stats-feed quirks, kept as delivered in bronze** (2026-11-03 audit). The team advanced log
   has no `oreb_pct`, `dreb_pct` or `reb_pct` on 15-28% of 2010-2016 rows (nothing reads them);
   the bio has a draft number of 0 on 19 undrafted rows and two parents' draft years (Walker
   Russell and Jerry Smith, 2011), cleared where they are read (`player_sources`); one advanced row
   has 0.0 minutes for a 34-minute game (Booker, 2026-10-26), where the box score is used. Saved
   predictions start on 2026-10-26 and cover every game only from 2026-11-01 (75 earlier
   2026-27 games have none); they cannot be made after the fact without breaking the time rule.
