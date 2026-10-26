# NBA — Architecture

Predicts **NBA home-team win probability** before tip-off (2011-12 onward, about 20,500 games).
Models are judged by **Brier score** under season-by-season walk-forward validation, and chosen
on early seasons then confirmed on later ones, the protocol of BaseballModel.

It is built on BaseballModel's structure: a layered DuckDB warehouse that is the single source of
truth, thin loaders that bring external data into `bronze` once, and every later step derived
inside the database. This document is the only documentation; each module is described by its
row in §2 and its tables in §3.

**Status (2026-10-26):** every layer is built. The adopted model (`compact C=0.1`, an
Elo-anchored logistic regression) beat Elo alone in 7/7 selection seasons and 7/7 confirmation
seasons (§7), and predicts upcoming games with `python -m src.modeling.predict`.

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
        │  src/warehouse/warehouse.py --layers platinum
        ▼
platinum.game_features  one row per game: identifiers, Elo, home/away form and differences
platinum.training_set   played games with the label (view)
platinum.inference_set  upcoming games (view)
        │  src/modeling/win_model.py (choose, confirm, record), src/modeling/predict.py
        ▼
meta.model_runs …       saved walk-forward runs;  meta.game_predictions  saved predictions

The Odds API (historical, credits)
  src/odds/odds_api_pull.py ──► data/raw/odds_api/nba_h2h_moneyline_2023_2025.jsonl (raw file only;
                                hourly moneyline snapshots on silver.games' game days)
```

### Build order (runbook)

| Step | Command | Builds |
|---|---|---|
| 1 | `$PY -m src.nba.fetch_game_logs --seasons 2010 … 2026` | bronze game logs (idempotent) |
| 2 | `$PY -m src.nba.fetch_schedule --seasons 2026` | `bronze.nba_schedule` (replaces that season) |
| 3 | `$PY -m src.warehouse.warehouse --layers silver` | `silver.games`, `silver.team_game`, `silver.upcoming_games` |
| 4 | `$PY -m src.features.team_strength` | `gold.team_strength` |
| 5 | `$PY -m src.features.team_form` | `gold.team_form` |
| 6 | `$PY -m src.warehouse.warehouse --layers platinum` | `platinum.game_features`, the allowlist and the views |
| 7 | `$PY -m src.warehouse.warehouse --check` and `--validate` | read-only checks |

Each build takes about a second; quality gates run on every build and a failure stops it. Build
into a copy first when changing a builder: `NBA_WAREHOUSE=/path/copy.duckdb`.

### Daily update

Steps 1 (`--seasons 2026`), 2, 3, 4, 5 and 6 in order, then
`$PY -m src.modeling.predict`. The game logs only add new games; the schedule is replaced, so
results, postponements and playoff games appear as they happen. `--check` names anything stale
with the command that rebuilds it.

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

### Warehouse (`src/warehouse/`)

| Module | Role |
|---|---|
| `warehouse.py` | `connect`, `bootstrap` (schemas, macros `safe_div`, `american_to_prob`, `american_to_decimal`, `possessions`); the silver builds (`silver_games_select`, `silver_team_game_select`, `silver_upcoming_games_select` and their gates); the game spine shared by the gold builders (`game_spine_sql`, `load_game_spine`: played games then upcoming ones); the platinum build (`game_features_select`, `feature_columns` — the allowlist by provenance — and `create_serving_views`); table contracts and the CLI (`--layers`, `--auto`, `--list`, `--check`, `--validate`). |
| `warehouse_meta.py` | `meta` schema: build provenance (`TableBuild`, `record_build`, `materialize_table`), freshness, ingest log, data-quality rules. |

### NBA stats API (`src/nba/`)

| Module | Role |
|---|---|
| `stats_api.py` | Fixed facts: season labels (`2024` → `"2024-25"`), season types, play-in from 2020-21, game-id format. |
| `fetch_game_logs.py` | Loads `leaguegamelog` (one request per season, season type and kind) into the two bronze game-log tables. Payloads are validated by Pydantic; columns are cast to declared types; extra API columns are dropped and logged; a missing one fails the load. |
| `fetch_schedule.py` | Loads `scheduleleaguev2` into `bronze.nba_schedule`: every game of a season with its status, tip-off time (UTC), teams, arena and `isNeutral`. A snapshot: loading a season replaces its rows in one transaction. |

### Odds (`src/odds/`)

| Module | Role |
|---|---|
| `odds_api_pull.py` | Pulls historical moneyline odds from The Odds API (`basketball_nba`, market `h2h`) at seven US books (DraftKings, FanDuel, BetMGM, Caesars, BetRivers, Fanatics, Hard Rock: one region, 10 credits a request), one snapshot every hour of the New York day on every game day in `silver.games` for `--seasons` (default 2023-24 to 2025-26: 631 game days, 15,144 requests, 151,440 credits; the NBA Cup finals and All-Star games are not in `silver.games`, so their days are skipped). Writes `data/raw/odds_api/nba_h2h_moneyline_2023_2025.jsonl`, one `{requested, remaining, snapshot}` record per hour. Spends credits and is run by hand with `ODDS_API_KEY` set in the terminal; `--dry-run` prints the cost. Resumable, with a credit reserve (`--reserve`, default 1,000) and a bounded number of requests in flight. Not loaded into the warehouse yet. Moved from BaseballModel on 2026-10-26. |

### Features (`src/features/`)

| Module | Role |
|---|---|
| `team_strength.py` | `gold.team_strength`: FiveThirtyEight-style NBA Elo (K 20, home advantage 80, none at a neutral site, margin-of-victory multiplier, one-quarter reversion to 1500 between seasons). One pass in game order: values are read before each game and updated after a played one; upcoming games update nothing. `--tune` sweeps the settings on 2011-2018 only. Gates: one row per game, probabilities inside (0, 1), mean rating near 1500. |
| `team_form.py` | `gold.team_form`: SQL windows over each team's games (frames end at `1 PRECEDING`; season windows reset each season). Season-to-date games, win %, net/offensive/defensive rating, a shrunk net rating (1,000 league-average possessions added), last-10 net rating, the four factors on offence and defence, pace, last season's net rating, rest days (capped at 7), back-to-back and games in the six days before. Rates come from summed counts; possessions are the average of both teams' estimates. Gates: two rows per game, rest in range, rates inside [0, 1], season openers have no history. |
| `feature_sets.py` | Named input sets (`elo_only`, `compact`, `four_factors`, `full`) and `require_pre_game_features`, which refuses any column outside `meta.feature_columns` or any identifier. |

### Modeling (`src/modeling/`)

| Module | Role |
|---|---|
| `run_models.py` | `walk_forward_predictions` (each test season fit on every earlier season; the last 20% of training rows is the calibration slice; gaps filled with the fit slice's medians), `logistic_builder` (standardised L2 logistic regression; calibration slice folded back in), `lightgbm_builder` (shallow, regularised LightGBM, Platt-calibrated on the slice), `score`. |
| `calibration_metrics.py` | Copied from BaseballModel: reliability tables with counts and binomial SEs, Brier decomposition, ECE/MCE, calibration slope and intercept, and `paired_brier_difference` (game-by-game comparison on identical games, bootstrap by calendar date, with the pre-registered adoption rule). |
| `win_model.py` | The pre-registered `CANDIDATES`, `ADOPTED_MODEL`, and the CLI: `--choose` (every candidate on 2012-2018), `--confirm` (the adopted model against Elo alone on 2019-2025, plus the season in progress), `--record` (saves the adopted model's full walk-forward run). |
| `model_runs.py` | Saved runs: `meta.model_runs` (code version with a digest of uncommitted changes, `input_hash`, data builds, config, environment, pooled metrics), `meta.model_run_seasons` and `meta.model_run_predictions` (every out-of-sample probability by `game_id`). `--history`. |
| `reporting.py` | Tables and plots for the notebook: `candidate_table` / `plot_candidates`, `plot_season_briers`, `plot_reliability`, `model_weights` / `plot_weights` (standardised coefficients), `home_advantage_table` / `plot_home_advantage`, `picks_table`. |
| `predict.py` | Fits the adopted model on every played game and predicts `platinum.inference_set` for the next date with games (`--date`, `--days`); saves to `meta.game_predictions` unless `--no-save`. |

### Notebooks (`src/notebooks/`)

Thin, like BaseballModel's: all logic lives in `src/`. `NBAModel.ipynb` walks the model in
nine sections — the data and feature set, the candidates on the selection seasons (table and
chart), confirmation against Elo (per-season table, paired comparison, chart), calibration
(summary, reliability table and curve), what the model weighs, home-court advantage by season,
the season in progress, the upcoming games' picks, and recording the run. Parameters at the top:
`RUN_CANDIDATE_SEARCH` (on; about a minute), `PREDICTION_DAYS` (1), `SAVE_PREDICTIONS` and
`RECORD_RUN` (off). It is saved with its outputs; re-run it after the daily update.

### Tests (`tests/`, 113 tests)

Synthetic payloads and in-memory DuckDB only: no network, no warehouse. `test_fetch_game_logs.py`
covers payload validation, request planning, retries and idempotent loading;
`test_warehouse_meta.py` freshness; `test_warehouse.py` bootstrap and contracts; `test_silver.py`
home/away, neutral sites, overtimes, the opponent mirror and the gates; `test_team_strength.py`
the Elo updates (zero-sum, no self-sight, neutral sites, reversion, unplayed games);
`test_team_form.py` the lag-1 windows, season resets, rest, upcoming games and that hiding a
result changes no earlier row; `test_modeling.py` the feature-set guard, walk-forward folds,
median fills, the candidates, the platinum allowlist and views, saved runs and the picks;
`test_reporting.py` the notebook's tables and plots; `test_odds_api_pull.py` the odds pull's game days, hourly grid (23 and 25 instants on clock-change days), cost, request parameters, retries, resume, credit reserve and that a dry run or a missing key makes no odds request.

## 3. Warehouse inventory

| Table | Grain | Built by | Notes |
|---|---|---|---|
| `bronze.nba_team_game_log` | `game_id, team_id` | `fetch_game_logs --kinds team` | 41,074 rows, 2010-11 on. API columns lower-cased (`pts`, `fg3a`, `plus_minus`, …) plus `season` (start year) and `season_type`. `matchup` holds `vs.` for home, `@` for away. |
| `bronze.nba_player_game_log` | `game_id, player_id` | `fetch_game_logs --kinds player` | 434,563 rows. Same box score per player, plus `fantasy_pts`. Only players who appeared. Not yet used by the model. |
| `bronze.nba_schedule` | `game_id` | `fetch_schedule` | 2026-27 only (1,274 games, pre-season and the NBA Cup final included). `game_status` 1 scheduled, 2 live, 3 final; `tipoff_utc`; `is_neutral`; team id 0 while a knockout opponent is unknown. |
| `silver.games` | `game_id` | `warehouse --layers silver` | 20,536 played games. `game_date`, `season`, `season_type`, `home_/away_team_id`, `home_/away_team`, `home_/away_team_name`, `home_/away_score`, `home_win`, `overtimes`, `neutral_site`. Gates: every bronze game with a result once; one home and one away team or a neutral site; minutes are 240 + 25 per overtime; no ties. |
| `silver.team_game` | `game_id, team_id` | `warehouse --layers silver` | 41,072 rows. Team and opponent ids and names; `venue` (`home`, `away`, `neutral`), `is_home`, `won`, `overtimes`, `points_scored`, `points_allowed`; the team's counting stats (`fgm` … `pf`) and the opponent's (`opp_fgm` … `opp_pf`). Gate: two rows per game. |
| `silver.upcoming_games` | `game_id` | `warehouse --layers silver` | Counted games (regular season, play-in, playoffs) on the schedule that are not final, with both teams set and not already in `silver.games`. `neutral_site` is the schedule's `is_neutral`. |
| `gold.team_strength` | `game_id` | `team_strength` | 21,693 games (played and upcoming). `home_elo_pre`, `away_elo_pre`, `elo_prob_home`. |
| `gold.team_form` | `game_id, team_id` | `team_form` | 43,386 team-games (played and upcoming); the columns in §2. |
| `platinum.game_features` | `game_id` | `warehouse --layers platinum` | Identifiers, `played` (bookkeeping), `neutral_site`, `is_playoffs`, `home_/away_elo_pre`, `elo_diff`, `elo_prob_home`, `elo_logit`, and for each `gold.team_form` column `home_*`, `away_*` and `*_diff`. Gates: every played game once, Elo present. |
| `platinum.training_set` (view) | `game_id` | same | Allowlisted columns of played games, plus `home_win`, `home_score`, `away_score`. |
| `platinum.inference_set` (view) | `game_id` | same | Allowlisted columns of upcoming games. |
| `meta.feature_columns` | `column_name` | same | The pre-tip-off allowlist (75 columns): identifiers plus every column the gold builders create; never `played`, scores or results. |
| `meta.model_runs`, `meta.model_run_seasons`, `meta.model_run_predictions` | run; run, season; run, game | `win_model --record` | Saved walk-forward runs. |
| `meta.game_predictions` | prediction | `predict` | Every saved prediction with the model, `fitted_through` date and Elo's probability. |
| `meta.build_state`, `meta.ingest_log`, `meta.dq_results`, `meta.pipeline_run` | | `warehouse_meta.py` | Provenance and history. |

Checked on load (2026-10-26): every game has exactly two team rows; each team's points equal the
sum of its players' points in every game; the third digit of `game_id` matches `season_type`
(2 regular, 4 playoffs, 5 play-in).

| Season | Regular-season games | Play-in | Playoffs |
|---|---|---|---|
| 2010-11 | 1,230 | — | 81 |
| 2011-12 | 990 (lockout, 66 games) | — | 84 |
| 2012-13 | 1,229 (one cancelled, §5) | — | 85 |
| 2013-14 – 2018-19 | 1,230 each | — | 79–89 |
| 2019-20 | 1,059 (COVID suspension, bubble seeding games) | — | 83 |
| 2020-21 | 1,080 (72-game season) | 6 | 85 |
| 2021-22 – 2025-26 | 1,230 each | 6 | 82–87 |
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
- Closing lines, when added, are benchmarks and backtest prices, never model inputs.

## 5. Definitions that are intentionally different

- **Neutral sites.** `silver.games.neutral_site` is true for games with no home team listed
  (both matchups read `@`: international games and NBA Cup semifinals, 10 games since 2024-25)
  and for every game in the 2020 Orlando bubble (2020-07-30 to 2020-10-11, 171 games), where the
  API still names a designated home team. In the first group the lower `team_id` is filed as
  `home_team_id` only so the row has two sides; in `silver.team_game` every neutral-site row has
  `venue = 'neutral'` and `is_home = false`. Elo gives no home advantage at a neutral site.
- **Cancelled games are not games.** Indiana at Boston on 2013-04-16 (cancelled after the Boston
  Marathon bombing, never played) is in bronze with no result and zero minutes; silver leaves
  out every game without a result.
- **Silver keeps counts, not rates.** Shooting percentages and plus-minus are derivable from the
  counts and points, so silver leaves them out.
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
- **The adopted model: `compact C=0.1`.** Nine candidates were registered before any was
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

## 8. Common commands

```bash
PY=/Library/Frameworks/Python.framework/Versions/3.12/bin/python3
$PY -m src.nba.fetch_game_logs --seasons 2026            # daily top-up (idempotent)
$PY -m src.nba.fetch_schedule --seasons 2026             # refresh the schedule
$PY -m src.warehouse.warehouse --layers silver
$PY -m src.features.team_strength
$PY -m src.features.team_form
$PY -m src.warehouse.warehouse --layers platinum
$PY -m src.modeling.predict                              # the next day with games
$PY -m src.modeling.predict --days 3 --no-save
$PY -m src.modeling.win_model --choose                   # candidates on 2012-2018
$PY -m src.modeling.win_model --confirm                  # adopted model vs Elo, 2019-2025
$PY -m src.modeling.win_model --record                   # save the walk-forward run
$PY -m src.modeling.model_runs --history
$PY -m src.features.team_strength --tune                 # Elo sweep, 2011-2018
$PY -m jupyter nbconvert --to notebook --execute --inplace src/notebooks/NBAModel.ipynb
$PY -m src.odds.odds_api_pull --dry-run                  # NBA moneyline pull: plan and credits
$PY -m src.odds.odds_api_pull                            # the pull itself (spends credits)
$PY -m src.warehouse.warehouse --list
$PY -m src.warehouse.warehouse --check
$PY -m src.warehouse.warehouse --validate
$PY -m pytest -q
$PY -m mypy
$PY -m ruff check src tests && $PY -m ruff format --check src tests
```

## 9. Known gaps and technical debt

1. **No player availability.** The model sees team results only, not who plays tonight. A star
   resting or injured is the largest signal it misses; the player game logs are loaded and are
   the starting point (minutes-weighted lineup strength from earlier games).
2. **Home advantage drifts.** Elo's home bonus is fixed (80 points, tuned on 2011-2018) while
   the home-win rate fell from about 59% to about 55% after 2018. A season-varying home
   advantage, estimated from earlier seasons only, is the natural next candidate.
3. Short seasons (2019-20 bubble, 2020-21 72 games with few fans) are kept in training and
   scoring; BaseballModel isolates its 2020. A pre-registered candidate that drops them from
   training would settle it.
4. Neutral-site games before 2024-25 (Mexico City, Paris, London, the 2023 NBA Cup semifinals)
   are listed with a designated home team, so `neutral_site` misses them, and past schedules do
   not set `isNeutral`. Flagging them needs a list of venues.
5. The 2020 bubble play-in game (Portland vs Memphis, 2020-08-15) is not in bronze: the loader
   requests no play-in before 2020-21, and the regular-season and playoff logs leave it out.
6. Team identity changes over the period are not mapped (IDs are stable; names and
   abbreviations can change).
7. No betting lines yet, so no market benchmark or backtest as in BaseballModel.
