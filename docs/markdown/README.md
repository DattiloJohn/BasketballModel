# NBA — Architecture

An NBA game model built on the same structure as BaseballModel: a layered DuckDB warehouse that
is the single source of truth, thin loaders that bring external data into `bronze` once, and
every later step derived inside the database. This document is the only documentation; each
module is described by its row in §2 and its tables in §3.

**Status (2026-10-26):** bronze (team and player game logs, 2015-16 through the 2026-27 season
in progress) and silver (`silver.games`, `silver.team_game`) are built. Gold and platinum are not
built yet.

## 1. Data flow

```
stats.nba.com (leaguegamelog, via nba_api)
        │  src/nba/fetch_game_logs.py
        ▼
bronze.nba_team_game_log      one row per team per game
bronze.nba_player_game_log    one row per player per game
        │  src/warehouse/warehouse.py --layers silver
        ▼
silver.games                  one row per game: home and away side by side
silver.team_game              one row per team per game: own and opponent box score
        │  (next: gold team ratings, rest days, …)
        ▼
gold → platinum
```

### Build order (runbook)

1. `$PY -m src.warehouse.warehouse` — create the file, schemas, macros and `meta` tables
   (the loader also does this, so it is optional).
2. `$PY -m src.nba.fetch_game_logs --seasons 2015 2016 … 2026` — load the game logs.
3. `$PY -m src.warehouse.warehouse --layers silver` — rebuild `silver.games` and
   `silver.team_game` (about a second; quality gates run on every build).
4. `$PY -m src.warehouse.warehouse --validate` and `--check`. `--auto` rebuilds any stale layer
   that `warehouse.py` owns.

Build into a copy first when changing a loader: `NBA_WAREHOUSE=/path/copy.duckdb`.

### Adding a season / topping up the current one

`$PY -m src.nba.fetch_game_logs --seasons 2026` re-fetches the season and inserts only rows
whose key is new, so it is safe to run daily. A season type with no games yet (the playoffs of a
season in progress) returns no rows. Use `--kinds team` or `--season-types "Regular Season"` to
make fewer requests. Then rebuild silver (`--layers silver`, or `--auto`).

### Freshness semantics (`warehouse_meta.py`)

Copied unchanged from BaseballModel. Every table a builder writes is recorded in
`meta.build_state` with its source files' fingerprint, its upstream tables and its rebuild
command. A table is **stale** when its code changed since it was built or an upstream was
rebuilt later. Bronze tables are raw data, so editing a loader does not make them stale.
A loader records a build only when it inserted rows, so a no-op top-up keeps downstream fresh.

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
| `warehouse.py` | `connect`, `bootstrap` (schemas, macros `safe_div`, `american_to_prob`, `american_to_decimal`, `possessions`), the silver builds (`silver_games_select`, `silver_team_game_select` and their quality gates), table contracts and the CLI (`--layers`, `--auto`, `--list`, `--check`, `--validate`). |
| `warehouse_meta.py` | `meta` schema: build provenance (`TableBuild`, `record_build`, `materialize_table`), freshness, ingest log, data-quality rules. |

### NBA stats API (`src/nba/`)

| Module | Role |
|---|---|
| `stats_api.py` | Fixed facts: season labels (`2024` → `"2024-25"`), season types, play-in from 2020-21, game-id format. |
| `fetch_game_logs.py` | Loads `leaguegamelog` (one request per season, season type and kind) into the two bronze game-log tables. Payloads are validated by Pydantic; columns are cast to declared types; extra API columns are dropped and logged; a missing one fails the load. |

### Tests (`tests/`)

Synthetic payloads and in-memory DuckDB only: no network, no warehouse. `test_fetch_game_logs.py`
covers payload validation, request planning, retries and idempotent loading;
`test_warehouse_meta.py` covers freshness; `test_warehouse.py` covers bootstrap and contracts;
`test_silver.py` covers home/away, neutral sites, overtimes, the opponent mirror and the quality
gates.

## 3. Warehouse inventory

| Table | Grain | Built by | Notes |
|---|---|---|---|
| `bronze.nba_team_game_log` | `game_id, team_id` | `fetch_game_logs --kinds team` | API columns lower-cased (`pts`, `fg3a`, `plus_minus`, …) plus `season` (start year) and `season_type`. `matchup` holds `vs.` for home, `@` for away. |
| `bronze.nba_player_game_log` | `game_id, player_id` | `fetch_game_logs --kinds player` | Same box score per player, plus `fantasy_pts`. Only players who appeared. |
| `silver.games` | `game_id` | `warehouse --layers silver` | 14,207 games. `game_date`, `season`, `season_type`, `home_/away_team_id`, `home_/away_team` (abbreviation), `home_/away_team_name`, `home_/away_score`, `home_win`, `overtimes`, `neutral_site`. Gates: every bronze game once; one home and one away team or a neutral site; minutes are 240 + 25 per overtime; no ties. |
| `silver.team_game` | `game_id, team_id` | `warehouse --layers silver` | 28,414 rows. Team and opponent ids, abbreviations and names; `venue` (`home`, `away`, `neutral`), `is_home`, `won`, `overtimes`, `points_scored`, `points_allowed`; the team's counting stats (`fgm` … `pf`) and the opponent's (`opp_fgm` … `opp_pf`). A team plays at most one game a day, so `(team_id, game_date)` orders its games. Gate: two rows per game. |
| `meta.build_state`, `meta.ingest_log`, `meta.dq_results`, `meta.pipeline_run` | | `warehouse_meta.py` | Provenance and history. |

Checked on load (2026-10-26): every game has exactly two team rows; each team's points equal the
sum of its players' points in every game; the third digit of `game_id` matches `season_type`
(2 regular, 4 playoffs, 5 play-in).

| Season | Regular-season games | Play-in | Playoffs |
|---|---|---|---|
| 2015-16 – 2018-19 | 1,230 each | — | 79–86 |
| 2019-20 | 1,059 (COVID suspension, bubble seeding games) | — | 83 |
| 2020-21 | 1,080 (72-game season) | 6 | 85 |
| 2021-22 – 2025-26 | 1,230 each | 6 | 82–87 |
| 2026-27 | in progress | | |

## 4. Leakage rules

- Every rolling or cumulative feature excludes the current game (`1 PRECEDING`, `shift(1)`).
- Order games by tip-off time, then `game_id`, not by date alone. The game logs carry only a
  date, so a tip-off time source is needed before same-day ordering matters (§9).
- Walk-forward trains on earlier seasons only; model choices are made on early seasons and
  confirmed on later ones.
- Closing lines are benchmarks and backtest prices, never model inputs.

## 5. Definitions that are intentionally different

- **Neutral sites.** `silver.games.neutral_site` is true for games with no home team listed
  (both matchups read `@`: international games and NBA Cup semifinals, 10 games since 2024-25)
  and for every game in the 2020 Orlando bubble (2020-07-30 to 2020-10-11, 171 games), where the
  API still names a designated home team. In the first group the lower `team_id` is filed as
  `home_team_id` only so the row has two sides; in `silver.team_game` every neutral-site row has
  `venue = 'neutral'` and `is_home = false`.
- **Silver keeps counts, not rates.** Shooting percentages and plus-minus are derivable from the
  counts and points, so silver leaves them out.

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
  so 12 seasons load in about 66 requests. Per-game box scores and play-by-play can follow.
- **Fixed bronze schema.** Columns are declared and cast on load, so an API change fails loudly
  instead of shifting a table's shape.
- **`game_id` as text.** It has leading zeros and encodes the season type.

## 8. Common commands

```bash
PY=/Library/Frameworks/Python.framework/Versions/3.12/bin/python3
$PY -m src.nba.fetch_game_logs --seasons 2015 2016 2017 2018 2019 2020 2021 2022 2023 2024 2025 2026
$PY -m src.nba.fetch_game_logs --seasons 2026            # daily top-up
$PY -m src.warehouse.warehouse --layers silver
$PY -m src.warehouse.warehouse --auto                    # rebuild stale layers owned here
$PY -m src.warehouse.warehouse --list
$PY -m src.warehouse.warehouse --check
$PY -m src.warehouse.warehouse --validate
$PY -m pytest -q
$PY -m mypy
$PY -m ruff check src tests && $PY -m ruff format --check src tests
```

## 9. Known gaps and technical debt

1. No tip-off times yet. Each team's games are ordered by date (a team never plays twice in a
   day), but league-wide same-day ordering needs a schedule source.
2. Short seasons (2019-20, 2020-21) need a decision before modeling, like BaseballModel's
   isolated 2020.
3. Neutral-site games before 2024-25 (Mexico City, Paris, London, the 2023 NBA Cup semifinals)
   are listed with a designated home team, so `neutral_site` misses them. Flagging them needs a
   list of venues.
4. The 2020 bubble play-in game (Portland vs Memphis, 2020-08-15) is not in bronze: the loader
   requests no play-in before 2020-21, and the regular-season and playoff logs leave it out.
5. Team identity changes over the period are not mapped (IDs are stable; names and
   abbreviations can change).
