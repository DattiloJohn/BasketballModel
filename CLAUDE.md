# NBA

Predicts **NBA home-team win probability** before tip-off (2011-12 onward, about 20,500 games),
on BaseballModel's structure. Models are judged by **Brier score** under season-by-season
walk-forward validation: chosen on 2012-2018, confirmed on 2019-2025. The adopted model
(`win_model.ADOPTED_MODEL` = `all columns C=0.001`, an Elo-anchored logistic regression on all
135 planned columns, adopted 2026-12-21 by the owner's decision; it meets the adoption rule against
`all columns C=0.01`, adopted before it, but not against `availability C=0.1` on 2012-2018;
`availability C=0.1` is `win_model.FAMILY_BASELINE`, the base of the feature-family experiments) beats Elo alone in 7/7 seasons of each;
`python -m src.modeling.predict` predicts
the upcoming games, with ESPN's injury report standing in for who appears (run
`src.espn.fetch_injuries` and `src.espn.injury_report` before predicting).

**Full documentation is in `docs/markdown/README.md`** (210 KB: never open it whole). Read the
relevant part before working on a module, with the `project-ops` skill's `docs NBA show 4` (or
`9.8`), `toc` and `find`; without that skill, use `rg` and read line ranges. §1 data flow and
build order, §2 modules, §3 warehouse inventory, §4 leakage rules,
§6 conventions, §8 commands, §9 known gaps.

## Environment

- Always use the framework Python 3.12 (shared with BaseballModel), which has duckdb, nba_api
  and the pinned stack: `PY=/Library/Frameworks/Python.framework/Versions/3.12/bin/python3`
- Dependencies are pinned in `requirements.txt`; `pyproject.toml` holds only tool configuration.
- PyCharm and its notebooks use the project's own `.venv` ("Python 3.12 (NBA)", gitignored). When
  a package is added to `requirements.txt`, install it in both:
  `.venv/bin/python -m pip install -r requirements.txt` as well as the framework Python.
- Settings come from environment variables: `NBA_N_JOBS` (default 4, the CPU cap),
  `NBA_DUCKDB_THREADS`, and `NBA_WAREHOUSE` (build into a copy).

## Architecture

- **DuckDB is the single source of truth.** `data/warehouse.duckdb` is built in layers:
  bronze → silver → gold → platinum, plus `meta`. External data enters bronze once, and
  everything downstream is derived inside the database.
- `src/` is organised in folders by purpose: `core/`, `warehouse/`, `nba/`, `features/`,
  `modeling/`. Imports are absolute (`from src.core.config import …`), and commands run as
  modules (`$PY -m src.nba.fetch_game_logs`).
- Notebooks are thin: all logic lives in `src/`. `src/notebooks/NBAModel.ipynb` runs in order:
  data and features (the inputs, every column in the plan), then models and AUC curves
  (candidates, families, which inputs help, confirmation, calibration, the model search), then
  the backtests, then the predictions.
- `src/notebooks/TodaysPredictions.ipynb` is the game-day notebook: daily update
  (`warehouse.daily_update`), the model on every column's picks, every input and its contribution,
  and the five leakage checks (`analysis.leakage_report`); README §2.
- `dashboards/` builds the betting dashboard (`$PY -m dashboards.build_betting_roi_dashboard`): the
  NBA models' moneyline returns at the best line by hour before tip-off, BaseballModel's page; it
  needs the saved model search and the odds tables (README §2).
- **Player props** (points, rebounds, assists, PRA): four notebooks, `src/notebooks/Props_Points.ipynb`,
  `Props_Rebounds.ipynb`, `Props_Assists.ipynb` and `Props_PRA.ipynb`, generated from one template
  (`$PY -m src.modeling.prop_notebooks`; edit the template, not the notebooks). Each models the
  stat as a negative binomial (mean + dispersion; points and rebounds add a share of extra zeros,
  `zero`) from `platinum.player_game_features`
  (`gold.player_game_features`, `gold.team_allowed`, the moneyline model's team columns), judged by
  CRPS under the same walk-forward protocol (`src.modeling.prop_model`, chosen on 2012-2018,
  confirmed on 2019-2025). The closing prop lines (`platinum.player_prop_lines`,
  `src.odds.odds_api_props_close`) are a benchmark and a backtest price, never an input. README
  §2, §7 (results) and §8.
- Gold builders compute played and upcoming games in one pass over the game spine
  (`warehouse.game_spine_sql`), so an upcoming game gets the features a played one did.
- 2010-11 is Elo's burn-in: never trained on or scored.
- The 100-datapoint research round (2026-10-26, report in `data/research/reports/`): 12 feature
  families in `gold.team_schedule`, `team_strength_variants`, `team_standings`, `team_style`,
  `team_roster_detail` and `game_context`, tested by `src.modeling.model_experiments`; none was
  adopted. `gold.team_lineup_metrics` (family `lineup14`: the projected lineup's last-14-game PER,
  TS%, eFG%, USG%, WS/48, net rating, AST/TO, PIE and four factors) was added later; not adopted.
  `gold.team_lineup10_metrics` is the same family over 10 games (variant family `lineup10`, kept
  out of `FAMILY_COLUMNS`): `all columns lineup10` is no better than `all columns` (2026-11-01).
  The model on every column (135 inputs, `all columns` candidates) was adopted later by the owner's
  decision (C=0.01 on 2026-11-04, C=0.001 on 2026-12-21);
  `src.modeling.input_groups` measures which input groups help. New gold tables must pass
  `python -m src.analysis.truncation_check` (add the builder to its `BUILDERS`).
- `src/odds/`: the Odds API moneyline pull (spends credits; run by hand with `ODDS_API_KEY`),
  then load → match → close into `platinum.game_odds` (2023-24 to 2025-26). The closing line is a
  benchmark only: it beats the model (Brier 0.1993 vs 0.2015). The NBA Cup finals (2023-24 on)
  are in `silver.games` with no close. `python -m src.modeling.backtest`
  bets the model against it; choosing on season N−1 and betting N placed no bets on 2024-25 and
  lost on 2025-26.
- Data comes from stats.nba.com through the `nba_api` package. Seasons are named by their start
  year (`2024` = 2024-25). `game_id` is text (ten digits with leading zeros).
- 2019-20 (COVID suspension and bubble) and 2020-21 (72 games) are short seasons; decide how to
  treat them before modeling (README §9).
- `neutral_site` games have no home team: in `silver.team_game` their `venue` is `neutral`.
  Before 2024-25 they are found by the schedule's arena city (`arenas.NEUTRAL_VENUES`), so
  `bronze.nba_schedule` is loaded for every season, not only the current one
  (README §5).

## Leakage rules (README §4)

- Every rolling or cumulative feature excludes the current game: SQL frames end at
  `1 PRECEDING`, and pandas uses `shift(1)` or `closed='left'`. Elo is read before a game and
  updated after it; an upcoming game updates nothing.
- A team never plays twice in a day, so ordering a team's games by date, then `game_id`, is the
  order played.
- Player availability uses one same-game fact, who appeared (known at tip-off), and only for
  rotation players; ratings and expected minutes come from earlier appearances only.
- Player prop features come from the player's earlier appearances only (an ASOF join before the
  game's date); the box-score labels are read inside `platinum.player_training_set` and are never
  in `meta.player_feature_columns`; prop prices are benchmarks and never inputs.
- `meta.feature_columns` is an allowlist built from provenance. Call
  `feature_sets.require_pre_game_features` (via `build_feature_set`) before training.
- Walk-forward trains on earlier seasons only. Choices are made on 2012-2018 (Elo's settings on
  2011-2018) and confirmed on
  2019-2025; a confirmation season never informs a choice. New candidates are registered in
  `win_model.CANDIDATES` before they are scored.
- Closing lines are benchmarks and backtest prices, never model inputs.
- Every game-day fetch stamps its rows with `fetched_at` (UTC), registered in
  `as_of.GAME_DAY_SOURCES`; a saved prediction records `predicted_at`, `tipoff_utc` and
  `inputs_as_of`, and never uses an input stamped after it (`warehouse --validate` checks both).

## Common commands

Prefer the `project-ops` skill where it has a command, since it prints only what matters:
`check NBA` for the tests, types and lint, `warehouse NBA stale` for freshness, and
`warehouse NBA clone`, `verify` and `swap` to rebuild in a copy and replace the live file.

```bash
$PY -m src.nba.fetch_game_logs --seasons 2026   # top up the current season (idempotent)
$PY -m src.nba.fetch_schedule --seasons 2026    # refresh the schedule (upcoming games)
$PY -m src.warehouse.warehouse --layers silver  # then team_strength, team_form, --layers platinum
$PY -m src.modeling.predict                     # predict the next day with games
$PY -m src.modeling.win_model --confirm         # adopted model vs Elo on 2019-2025
$PY -m src.warehouse.warehouse --check          # freshness per table, with rebuild commands
$PY -m src.warehouse.warehouse --validate       # table contracts
$PY -m pytest -q                                # tests: synthetic fixtures, no warehouse, no network
$PY -m mypy                                     # strict mode, must report 0 errors
$PY -m ruff check src tests dashboards && $PY -m ruff format --check src tests dashboards
```

## Sharing the computer

- **Tests:** while editing, run only the test files your change affects. Run the full suite once on the
  final state, before a commit or PR, and again if the code changes after that.
- **Heavy jobs:** `NBA_N_JOBS` caps one process, not the Mac (8 cores, 16 GB). Run one model search,
  notebook run or warehouse rebuild at a time across all sessions and projects; check with `uptime` and
  `ps` first. If two must overlap, give each `NBA_N_JOBS=2`.

## Conventions

- Annotate every function. mypy runs strict with the Pydantic plugin. Pydantic models use
  `ConfigDict(strict=True, frozen=True, extra="forbid")`.
- Builds are bit-for-bit reproducible: a floating-point `sum` in a `GROUP BY` takes an
  `ORDER BY` (DuckDB adds in parallel otherwise), and SQL rows feeding pandas roll-ups are
  ordered. Two rebuilds of every gold table match exactly.
- SQL generators are pure (`*_sql() -> SqlText`), executors are thin and record their build,
  and loaders do the I/O. Library code logs; only CLI `main()`s and notebooks print.
- Ruff runs at 100 columns, with google docstrings and complexity ≤ 10.
- **All documentation lives in the README.** Document a new module by its row in §2 and by its
  entries in §3 and §8. Do not create separate per-file docs.
- Every new table gets a `TableBuild` (recorded with `record_build`) and a contract in
  `WAREHOUSE_CONTRACTS`; `--validate` reports any table without one.
- Decorate a table builder with `warehouse_meta.atomic_build`: it runs in one transaction, so a
  failed quality gate rolls the table back to the last good build. A frame is written with
  `materialize_frame`.
