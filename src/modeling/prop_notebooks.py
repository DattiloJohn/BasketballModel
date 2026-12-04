"""Generate the four player prop notebooks from one template, so they cannot drift apart.

``src/notebooks/Props_Points.ipynb``, ``Props_Rebounds.ipynb``, ``Props_Assists.ipynb`` and
``Props_PRA.ipynb`` share one structure (the moneyline notebook's: Part A data and features,
Part B models and curves, Part C backtests, Part D predictions) and differ only in their
``MARKET`` parameter and the wording about the stat. All logic lives in ``src/modeling``; a cell
only calls it and shows the result.

    python -m src.modeling.prop_notebooks            # write the four notebooks
    python -m src.modeling.prop_notebooks --check    # fail if a committed notebook is stale

Writing keeps the outputs of a cell whose source did not change, so regenerating never discards a
run. A test compares the committed sources with the generated ones.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Final, NamedTuple

import nbformat
from nbformat import NotebookNode
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

NOTEBOOK_DIR: Final[Path] = Path("src/notebooks")


class Flavor(NamedTuple):
    """What differs between the notebooks."""

    market: str
    file: str
    title: str
    stat_text: str
    drivers: str


FLAVORS: Final[tuple[Flavor, ...]] = (
    Flavor(
        "points",
        "Props_Points.ipynb",
        "Player points",
        "points scored",
        "minutes, usage and shot volume (field-goal and free-throw attempts), shooting efficiency, "
        "who else is out (vacated usage and points), the opponent's pace and defence, and the "
        "game script (a lopsided game cuts the starters' minutes)",
    ),
    Flavor(
        "rebounds",
        "Props_Rebounds.ipynb",
        "Player rebounds",
        "rebounds",
        "minutes, the player's offensive and defensive rebound percentages, height, the number of "
        "rebound chances (misses by both teams, pace), who else is out (vacated rebounds and "
        "minutes), and the game script",
    ),
    Flavor(
        "assists",
        "Props_Assists.ipynb",
        "Player assists",
        "assists",
        "minutes, the player's assist percentage and usage, who else is out (vacated assists and "
        "usage), the opponent's assist rate allowed, pace, and the game script",
    ),
    Flavor(
        "pra",
        "Props_PRA.ipynb",
        "Player points + rebounds + assists (PRA)",
        "points + rebounds + assists",
        "minutes above all (PRA is the sum of three counts that all scale with minutes), usage, "
        "who else is out, the opponent's pace and defence, and the game script",
    ),
)


def _markdown(text: str) -> NotebookNode:
    cell: NotebookNode = new_markdown_cell(text.strip("\n"))  # type: ignore[no-untyped-call]
    return cell


def _code(text: str) -> NotebookNode:
    cell: NotebookNode = new_code_cell(text.strip("\n"))  # type: ignore[no-untyped-call]
    return cell


SETUP: Final[str] = """
# Make the repo root importable regardless of where Jupyter set the working
# directory (this notebook lives in src/notebooks/, two levels below the root).
import sys
from pathlib import Path

_repo_root = Path.cwd()
while not (_repo_root / "src").is_dir() and _repo_root != _repo_root.parent:
    _repo_root = _repo_root.parent
if str(_repo_root) not in sys.path:
    sys.path.insert(0, str(_repo_root))

# Reload src modules when they change, so an open kernel always runs the current code
# (a kernel started before an edit would otherwise keep the old modules in memory).
%load_ext autoreload
%autoreload 2
"""

IMPORTS: Final[str] = """
import warnings

import numpy as np
import pandas as pd
from IPython.display import display

from src.features import player_feature_sets as pfs
from src.modeling import (
    prop_backtest,
    prop_input_groups,
    prop_model,
    prop_predict,
    prop_reporting,
    prop_runs,
    prop_search,
)
from src.modeling import prop_distributions as dist
from src.modeling.reporting import feature_table
from src.odds import odds_api_props_close
from src.warehouse.warehouse import connect

warnings.filterwarnings("ignore", category=DeprecationWarning)
pd.set_option("display.width", 160)
pd.set_option("display.max_columns", 40)
"""

PARAMETERS: Final[str] = """
# Parameters.
# The prop market: "points", "rebounds", "assists" or "pra".
MARKET = "__MARKET__"
# Score every registered candidate on the choice seasons (section 4). Walk-forward runs are saved
# in data/models/props, so only the first run takes a while.
RUN_CANDIDATE_SEARCH = True
# Reuse a saved walk-forward run for the same candidate, seasons, inputs and data. False refits.
USE_SAVED_RUNS = True
# Section 6: refit the Poisson GLM without each input group (several minutes).
RUN_INPUT_ABLATION = False
# Upcoming dates to project in section 13: the next N dates with games.
PREDICTION_DAYS = 1
# Smallest expected minutes shown in section 13 (the scoring population uses 15).
MIN_EXP_MIN = 15.0
# Section 15: the model for players averaging 20+ minutes (scores its own candidates).
RUN_MIN20_MODEL = True
# Section 16: the model search's winner against the adopted model (the search itself is run by
# python -m src.modeling.prop_search; this refits its winner each season unless the run is saved).
RUN_MODEL_SEARCH = True
# Section 17: feature engineering and the Bayesian models against the adopted model. Scores every
# candidate on 2012-2018 (cached runs are reused; a fresh run takes hours) and compares the best.
RUN_FEATURE_ENGINEERING = False
# Section 17: the hierarchical PyMC model too (another run per season, several hours in all).
RUN_HIERARCHICAL = False
# Save the section 13 projections to meta.player_prop_predictions.
SAVE_PREDICTIONS = False
# Save the adopted model's walk-forward run to meta.prop_model_runs (section 14).
RECORD_RUN = False
"""

SECTION_1: Final[str] = """
market = prop_model.MARKETS[MARKET]
with connect(read_only=True) as connection:
    frame = prop_model.load_prop_frame(connection)
    allowed = prop_model.load_allowed(connection)
    lines = prop_model.load_lines(connection, market)

adopted_name = prop_model.ADOPTED_PROP_MODELS[MARKET]
adopted = prop_model.candidate(adopted_name)
set_name = adopted.feature_set_name(market)
columns = list(pfs.build_player_feature_set(set_name, allowed).columns) if set_name else []
scope = prop_model.in_scope(frame)

print(
    f"{market.market_key}: {len(frame):,} player-games, seasons "
    f"{frame['season'].min()}-{frame['season'].max()}"
)
print(f"scoring population (15+ expected minutes, 5+ earlier appearances): {scope.sum():,}")
print(f"adopted model: {adopted_name}  ({len(columns)} inputs, all on the allowlist)")
print(f"closing lines, 2023-2025: {len(lines):,} priced and played player-games")
print("\\nThe model's input columns (statistics over every player-game):")
with pd.option_context("display.max_colwidth", None):
    display(feature_table(frame, columns, pfs.PLAYER_COLUMN_DESCRIPTIONS).round(3))
display(
    frame.assign(scoring_population=scope)
    .groupby("season")
    .agg(
        player_games=("game_id", "size"),
        scoring_population=("scoring_population", "sum"),
        mean_stat=(market.stat, "mean"),
    )
    .round(2)
    .T
)
"""

SECTION_2: Final[str] = """
group_of = {c: g for g, cols in pfs.PLAYER_INPUT_GROUPS.items() for c in cols}
print(
    f"{len(pfs.PLAYER_ALL_COLUMNS)} inputs in {len(pfs.PLAYER_INPUT_GROUPS)} groups; "
    f"the starting set for {market.stat} (prop_core_{market.stat}) has "
    f"{len(pfs.core_columns(market.stat))}"
)
display(
    pd.Series({g: len(c) for g, c in pfs.PLAYER_INPUT_GROUPS.items()}, name="inputs").to_frame().T
)
every_column = feature_table(frame, list(pfs.PLAYER_ALL_COLUMNS), pfs.PLAYER_COLUMN_DESCRIPTIONS)
every_column.insert(1, "group", every_column["column"].map(group_of))
with pd.option_context("display.max_colwidth", None, "display.max_rows", None):
    display(every_column.round(3))
"""

SECTION_3: Final[str] = """
display(prop_reporting.stat_profile(frame, market).round(3))
frame.loc[scope, market.stat].plot.hist(
    bins=range(0, int(frame.loc[scope, market.stat].quantile(0.999)) + 2),
    title=f"{market.stat} per player-game, scoring population",
    figsize=(8, 3.5),
)
with connect(read_only=True) as connection:
    quality = prop_reporting.data_quality_table(connection, frame, market)
    prop_rules = odds_api_props_close.rule_report(connection)
    matches = connection.execute(
        "SELECT match_method, count(*) AS names FROM silver.odds_api_player_prop_players "
        "GROUP BY 1 ORDER BY 2 DESC"
    ).df()
print("Data checks (rows and share of the denominator):")
display(quality.round(2))
print("Starters' minutes and production by blowout risk:")
display(prop_reporting.blowout_profile(frame, market).round(2))
print("What the closing-line rules removed (offset-0 price rows), and how names were matched:")
display(prop_rules)
display(matches)
"""

SECTION_4: Final[str] = """
if RUN_CANDIDATE_SEARCH:
    scores = prop_model.choose(frame, market, allowed, use_cache=USE_SAVED_RUNS)
    candidates = prop_reporting.candidate_table(scores, adopted_name)
    display(candidates.round(4))
    prop_reporting.plot_candidates(candidates)
else:
    print("skipped (RUN_CANDIDATE_SEARCH = False)")
"""

SECTION_5: Final[str] = """
selection = prop_model.predictions_for(
    frame, market, adopted, prop_model.SELECTION_SEASONS, allowed, USE_SAVED_RUNS
)
print(f"the adopted model's means ({adopted_name}) under three spreads, choice seasons:")
display(prop_reporting.distribution_choice(selection, market).round(4))
if market.components:
    direct_or_sum = prop_model.choose(
        frame,
        market,
        allowed,
        [prop_model.candidate("lightgbm poisson all"), prop_model.candidate("sum of components")],
        use_cache=USE_SAVED_RUNS,
    )
    print("PRA fitted directly vs the sum of the points, rebounds and assists models:")
    display(prop_reporting.candidate_table(direct_or_sum, adopted_name).round(4))
"""

SECTION_6: Final[str] = """
if RUN_INPUT_ABLATION:
    ablation = prop_input_groups.group_ablation(frame, market, allowed)
    display(ablation.round(4))
    print(
        "groups that help (removing one raises the CRPS on both season sets):",
        prop_input_groups.helping_groups(ablation),
    )
else:
    print("skipped (RUN_INPUT_ABLATION = False)")
"""

SECTION_7: Final[str] = """
challenger, versus_baseline = prop_model.confirm(frame, market, allowed, adopted_name)
verdict = prop_model.compare(frame, market, allowed, adopted_name)
baseline_run = prop_model.predictions_for(
    frame,
    market,
    prop_model.candidate(prop_model.BASELINE),
    prop_model.CONFIRMATION_SEASONS,
    allowed,
)
confirmation_report = prop_model.season_report(challenger, market)
display(confirmation_report.round(4))
display(prop_reporting.verdict_table(verdict).round(4))
print(
    f"adoption rule on both season sets: {'met' if verdict.adopt() else 'NOT met'} "
    f"({adopted_name} against the {prop_model.BASELINE})"
)
prop_reporting.plot_season_losses(
    {
        prop_model.BASELINE: prop_model.season_report(baseline_run, market),
        adopted_name: confirmation_report,
    },
    "Confirmation seasons: CRPS by season",
);
"""

SECTION_8: Final[str] = """
display(prop_reporting.coverage_table(challenger).round(3))
prop_reporting.plot_pit(challenger)

# P(over) at a pseudo-line: the baseline's mean rounded down to a half point. A book's line is
# not available before 2023, so this checks the distribution's tails on the confirmation seasons.
pseudo = challenger.merge(
    baseline_run[["game_id", "player_id", "mean"]].rename(columns={"mean": "baseline_mean"}),
    on=["game_id", "player_id"],
)
pseudo = pseudo[pseudo["in_scope"]]
pseudo_line = np.floor(pseudo["baseline_mean"]) + 0.5
reliability = prop_reporting.reliability_table(
    pd.Series(
        dist.p_over_no_push(
            pseudo["mean"], pseudo["alpha"], pseudo_line, prop_model.zero_share(pseudo)
        )
    ),
    pd.Series((pseudo["actual"] > pseudo_line).astype(int)),
)
display(reliability.round(3))
prop_reporting.plot_reliability({"model at the season-average line": reliability});
"""

SECTION_9: Final[str] = """
fitted = prop_predict.fit_prop_candidate(frame, market, adopted_name, allowed)
importance = getattr(fitted.predict_mean, "importance", None)
if importance is None:
    print(f"{adopted_name} is an average: it has no input weights")
else:
    weights = importance()
    display(prop_reporting.importance_table(weights).round(4))
    prop_reporting.plot_importance(weights)
"""

SECTION_10: Final[str] = """
book_predictions = prop_model.predictions_for(
    frame, market, adopted, prop_model.ODDS_SEASONS, allowed, USE_SAVED_RUNS
)
joined = prop_model.with_book(book_predictions, lines)
comparison = prop_model.book_comparison(joined)
display(prop_reporting.book_table(joined, comparison).round(4))
difference = comparison.comparison
print(
    f"model minus book Brier {difference.mean_difference:+.5f} "
    f"(95% CI {difference.ci_low:+.5f} to {difference.ci_high:+.5f}); "
    f"AUC model {comparison.auc_model:.4f}, book {comparison.auc_book:.4f}"
)
model_median = dist.median(joined["mean"], joined["alpha"], prop_model.zero_share(joined))
print(
    f"mean absolute error: model median {np.abs(joined['actual'] - model_median).mean():.3f}, "
    f"closing line {np.abs(joined['actual'] - joined['consensus_line']).mean():.3f}"
)
prop_reporting.plot_book_curves(joined);
"""

SECTION_11: Final[str] = """
for price in ("median", "best"):
    print(f"all three odds seasons, flat one-unit bets at the {price} price across books:")
    display(prop_backtest.value_bet_table(joined, price=price).round(2))

bettable = {season: joined[joined["season"] == season] for season in prop_model.ODDS_SEASONS}
honest = prop_backtest.choose_then_bet(bettable)
display(
    pd.DataFrame(
        [
            {
                "season": row.season,
                "chosen_on_previous_season": f"{row.chosen_side} @ {row.chosen_edge}",
                "roi_when_chosen_pct": row.chosen_roi_pct,
                "bets": row.result.bets if row.result else 0,
                "roi_pct": row.result.roi_pct if row.result else None,
                "ci_low": row.result.roi_low if row.result else None,
                "ci_high": row.result.roi_high if row.result else None,
            }
            for row in honest
        ]
    ).round(2)
)
"""

SECTION_12: Final[str] = """
current = prop_model.predictions_for(
    frame, market, adopted, (prop_model.CURRENT_SEASON,), allowed, USE_SAVED_RUNS
)
display(prop_model.season_report(current, market).round(4))
"""

SECTION_13: Final[str] = """
with connect(read_only=not SAVE_PREDICTIONS) as connection:
    upcoming = prop_predict.load_upcoming_players(connection, None, PREDICTION_DAYS)
    if upcoming.empty:
        projections = None
        print("no upcoming players found: top up the schedule and rebuild (README section 1)")
    else:
        projections = prop_predict.project(fitted, upcoming, MIN_EXP_MIN)
        if SAVE_PREDICTIONS:
            prop_predict.save_prop_predictions(
                connection, projections, market, adopted_name, fitted.fitted_through
            )
        print(f"fitted on games through {fitted.fitted_through}; {len(projections)} players")
        with pd.option_context("display.max_rows", 200):
            display(prop_reporting.projection_table(projections, market))
"""

SECTION_15: Final[str] = """
min20_name = prop_model.ADOPTED_MIN20_MODELS[MARKET]
if RUN_MIN20_MODEL:
    min20_scores = prop_model.choose(
        frame,
        market,
        allowed,
        list(prop_model.candidates_for(market, minutes=True)),
        use_cache=USE_SAVED_RUNS,
    )
    display(prop_reporting.candidate_table(min20_scores, min20_name).round(4))
    print(f"{min20_name} against its own 20+ season average:")
    display(
        prop_reporting.verdict_table(prop_model.compare(frame, market, allowed, min20_name)).round(
            4
        )
    )
    print(f"{min20_name} against the all-players model ({adopted_name}) on the same players:")
    display(
        prop_reporting.versus_general_table(frame, market, allowed, min20_name, adopted_name).round(
            4
        )
    )
    print("and against the books' closing lines, priced players averaging 20+ minutes:")
    display(
        prop_reporting.population_book_table(
            frame, market, allowed, lines, min20_name, adopted_name
        ).round(5)
    )
else:
    print("skipped (RUN_MIN20_MODEL = False)")
"""

SECTION_16: Final[str] = """
search_set = prop_search.adopted_feature_set(market)
search_columns = pfs.build_player_feature_set(search_set, allowed).columns
try:
    search = prop_search.load_prop_search(MARKET, search_set, search_columns)
except prop_search.ModelLoadError as error:
    search = None
    print(f"no saved search: {error}")
if search is not None:
    print(
        f"searched on {search.training_rows:,} player-games of {prop_search.SEARCH_SEASONS}, "
        f"holdout {search.test_scope_rows:,} scoring rows of {prop_search.TEST_SEASONS}; "
        f"winner on the selection slice: {search.best_model_name}"
    )
    display(prop_search.summary_table(search).round(4))
    display(prop_search.family_table(search))
if search is not None and RUN_MODEL_SEARCH:
    search_name = prop_model.search_candidate(market).name
    print(f"{search_name} against the adopted model ({adopted_name}), walk-forward:")
    display(
        prop_reporting.verdict_table(
            prop_model.compare(frame, market, allowed, search_name, adopted_name)
        ).round(4)
    )
"""

SECTION_17: Final[str] = """
if RUN_FEATURE_ENGINEERING:
    fe_challengers = list(prop_model.fe_candidates(market))
    if RUN_HIERARCHICAL:
        fe_challengers += list(prop_model.PYMC_CANDIDATES)
    fe_scores = prop_model.choose(
        frame, market, allowed, [adopted, *fe_challengers], use_cache=USE_SAVED_RUNS
    )
    display(prop_reporting.candidate_table(fe_scores, adopted_name).round(4))
    fe_best = next(score.name for score in fe_scores if score.name != adopted_name)
    print(f"best challenger {fe_best} against the adopted model ({adopted_name}), walk-forward:")
    display(
        prop_reporting.verdict_table(
            prop_model.compare(frame, market, allowed, fe_best, adopted_name)
        ).round(4)
    )
else:
    print("skipped (RUN_FEATURE_ENGINEERING = False)")
"""

SECTION_14: Final[str] = """
if RECORD_RUN:
    run_seasons = (
        *prop_model.SELECTION_SEASONS,
        *prop_model.CONFIRMATION_SEASONS,
        prop_model.CURRENT_SEASON,
    )
    run_predictions = prop_model.predictions_for(
        frame, market, adopted, run_seasons, allowed, USE_SAVED_RUNS
    )
    with connect() as connection:
        run_id = prop_runs.record_prop_run(
            connection, market, adopted_name, run_predictions, run_seasons, {"market": MARKET}
        )
    print(f"recorded run {run_id}")
else:
    print("skipped (RECORD_RUN = False)")
"""


def intro(flavor: Flavor) -> str:
    """The title cell: what is predicted and how the notebook is organised."""
    return f"""
# NBA {flavor.title.lower()} prop model

Predicts a player's **{flavor.stat_text}** in one game before tip-off, as a distribution: a mean and
a dispersion (a negative binomial), from which the chance of going over any line follows. Every
candidate is judged by **CRPS** (the ranked probability score: the Brier score summed over every
line, lower is better) under season-by-season walk-forward validation: each season is predicted by
a model fit on every earlier season only.

Written from two seats. As an **NBA analyst**: a player's {flavor.stat_text} follow from
{flavor.drivers}. As a **data quality specialist**: every table is checked for grain, coverage,
leakage and outliers, and each check is shown with its counts (section 3).

The notebook runs in four parts, as the moneyline notebook (`NBAModel.ipynb`) does:

- **Part A — data and features** (sections 1-3): the adopted model's inputs, every column, the
  stat's shape and the data checks.
- **Part B — models and curves** (sections 4-10): the candidates **chosen** on 2012-13 to
  2018-19, the distribution's spread, which inputs help, the **confirmation** against the season
  average on 2019-20 to 2025-26 (seasons that informed no choice), calibration, the model's
  weights, and the model against the books' closing lines with ROC and calibration curves.
- **Part C — backtests** (section 11): flat bets against the close, with the honest test (choose
  on season N-1, bet season N).
- **Part D — predictions** (sections 12-14): the season in progress, the upcoming games'
  projections with fair lines, and recording the run. **Section 15** adds the model for players
  who average 20+ minutes.

The protocol is the moneyline's: candidates (`prop_model.PROP_CANDIDATES`) are registered before
any is scored, chosen on 2012-2018 and confirmed on 2019-2025. The scoring population (players with
15+ expected minutes and 5+ earlier appearances, roughly who the books price) and the metric were
fixed before any score was seen. The closing line is a benchmark and a price, never a model input.
All logic lives in `src/`; this notebook only calls it. Run `python -m src.modeling.prop_notebooks`
to regenerate the four prop notebooks from their template.
"""


MARKDOWN: Final[dict[str, str]] = {
    "a": "# Part A — data and features",
    "1": """
## 1. Data and feature set

`platinum.player_training_set` holds every played player-game from 2011-12 on (2010-11 is the
feature burn-in) with the box-score labels (`pts`, `reb`, `ast`, `pra`), read inside the view so
they never enter the allowlist. Every input is the player's state from his *earlier* appearances
(`gold.player_game_features`: minutes, rates over 5/10/20 games, usage, who else is out), the
opponent's defence (`gold.team_allowed`, `gold.team_form`) and the moneyline model's game script
(Elo win probability, pace, rest). The input set is checked against the warehouse's pre-tip-off
allowlist (`meta.player_feature_columns`) before anything is fit. `missing_pct` is the share of
rows with no value yet (season openers have no pool; debutants have no history).
""",
    "2": """
## 2. Every column

All inputs the prop models can use, in groups (`player_feature_sets.PLAYER_INPUT_GROUPS`), each
with its meaning, source table and statistics. `prop_core_<stat>` is the starting set for one
stat; `prop_all` is every column. The groups reuse the moneyline model's columns (Elo, pace, rest,
standings, availability) and add the player-level ones.
""",
    "3": """
## 3. The stat's shape and the data checks

A count's variance relative to its mean decides the distribution: `alpha` near 0 is Poisson, a
larger value needs the negative binomial. It grows with minutes. The table below the histogram
lists the checks a data quality specialist runs first: box-score rows with no minutes (not
player-games, and a void prop), playoffs and play-in games, overtime (it inflates counts, and
books settle with it), debutants, missing inputs, new-team veterans, and blowout risk. Then what
the closing-line rules removed and how the books' player names were matched.
""",
    "b": "# Part B — models and curves",
    "4": """
## 4. Choosing the model — choice seasons 2012-13 to 2018-19

Each candidate is scored walk-forward on the same player-games. `crps_vs_baseline` is its CRPS
minus the season average's (negative = better); `seasons_better` counts the seasons it won. The
lowest CRPS is the starting point; a candidate is adopted only if it also meets the adoption rule
on both season sets (section 7).
""",
    "5": """
## 5. The spread: Poisson or negative binomial

The same means scored under a Poisson (variance equal to the mean), a negative binomial with one
dispersion and one with a dispersion per expected-minutes decile. A player's minutes vary, so the
counts are more spread than a Poisson; the shape that scores best is the one the adopted model
uses.
""",
    "6": """
## 6. Which inputs help

The Poisson GLM refit without each input group, and the groups grown one at a time from minutes
(`prop_input_groups`). A group helps if removing it raises the CRPS on both season sets. Off by
default (`RUN_INPUT_ABLATION`): it refits the GLM for every set.
""",
    "7": """
## 7. Confirmation against the season average — 2019-20 to 2025-26

The adopted model's out-of-sample distributions on seasons that informed no choice, next to the
baseline's. The paired comparison bootstraps whole calendar days. The adoption rule holds when
the interval of the CRPS difference excludes zero, or nearly every season improves by at least
half a percent of the baseline's CRPS; it must hold on both season sets.
""",
    "8": """
## 8. Calibration

Interval coverage (the observed share of results inside the central 50/80/90% intervals against
what the model expects), the PIT histogram (flat when the distribution is right) and the
reliability of P(over) at a pseudo-line, the season average rounded to a half point.
""",
    "9": """
## 9. What the model weighs

The Poisson GLM's standardised coefficients (log-mean per standard deviation) or the booster's
share of split gain, fit on every played player-game.
""",
    "10": """
## 10. Against the books' closing lines — 2023-24 to 2025-26

`platinum.player_prop_lines` is the consensus close of up to seven books (main line per book, the
line most books agree on, the median no-vig P(over)). The model's P(over that line) is scored
against it on the same priced, played player-games. The books know starting lineups, minutes
limits and the game total, which the model cannot see, so expect the book to win on Brier. The
curves show where.
""",
    "c": "# Part C — backtests",
    "11": """
## 11. Betting against the close

Flat one-unit bets on the side with the larger edge over the book's no-vig price, at the median
price across books (primary) and the best price (secondary: shopping seven books overstates what
one account earns). Intervals resample calendar days. The honest test chooses the side and edge on
season N-1 and bets season N; nothing is tuned on the season it is judged on.
""",
    "d": "# Part D — predictions",
    "12": """
## 12. The season in progress

The adopted model on 2026-27 so far, fit on every earlier season.
""",
    "13": """
## 13. Upcoming games

Every upcoming player in `platinum.player_inference_set` with 15+ expected minutes: his projected
mean, the median, the **fair line** (the half-point line with P(over) closest to one half) and
P(over) at the lines around it, with the American odds that probability is worth. Who plays is
not known yet, so it comes from ESPN's injury report (`silver.injury_absences`): questionable and
probable players count as playing. There is no live props pull: read a posted line against these
numbers (`prop_distributions.p_over`). Set `SAVE_PREDICTIONS = True` to append the projections to
`meta.player_prop_predictions` with their times.
""",
    "15": """
## 15. Players who average 20+ minutes

The same candidates, registered up front (`prop_model.MIN20_CANDIDATES`), trained only on
players expected to play at least 20 minutes (`exp_min`, the mean of the last 10 appearances) and
scored only on them, each family judged against its own `20+ season average`. Then the question
that matters: does a model trained on those players alone beat the all-players model on the same
players? And how does it do against the books on the lines they price for those players? Off with
`RUN_MIN20_MODEL = False`.
""",
    "16": """
## 16. The model search (BaseballModel's strikeout search)

BaseballModel's strikeout search, unchanged (`src.modeling.prop_search`): eight families (Ridge,
a Poisson GLM, XGBoost, LightGBM, CatBoost, Random Forest, histogram boosting and an MLP), each
searched by five-fold time-series cross-validation on squared error, kept as is or corrected by a
straight line, the three boosters blended, each shrunk toward the training mean when that helps,
and the winner picked on a selection slice. It is trained on 2011-2018 on the adopted model's
inputs; the 2019-2025 columns are a holdout that chose nothing. Then its winner, refit each season
as the search built it, against the adopted model by the paired CRPS on both season sets (its
settings were tuned on 2011-2018, so only the confirmation seasons test them honestly). Off with
`RUN_MODEL_SEARCH = False`.
""",
    "17": """
## 17. Feature engineering and the Bayesian models

Ideas tried on top of the adopted model, each registered before it was scored
(`prop_model.FE_CANDIDATES`, `PYMC_CANDIDATES`). **Inputs added to the adopted LightGBM:** the
Gamma-Poisson rate of each stat per minute with its uncertainty (`gold.player_bayes_rates`, an exact
Bayesian update after every appearance), exponentially weighted minutes (half-lives of 3, 7 and 15
appearances), the player's rate against this opponent, the Kalman filter's predicted margin as the
game script, and engineered projections (minutes times the Bayesian rate, a player's share of the
team's projected total, the team's and the opponent's totals, the minutes at risk in a blowout).
**Bayesian models:** the Gamma-Poisson rate times expected minutes on its own, and a hierarchical
negative binomial (`src.modeling.prop_bayes`, PyMC) with player and opponent effects partially
pooled. Judged by the paired CRPS against the adopted model on both season sets. Off with
`RUN_FEATURE_ENGINEERING = False`; the hierarchical model with `RUN_HIERARCHICAL = False`.
""",
    "14": """
## 14. Recording the run

Set `RECORD_RUN = True` to save the adopted model's full walk-forward run (every player-game's mean
and dispersion, the scores and the code version) to `meta.prop_model_runs`.
""",
}


def cells(flavor: Flavor) -> list[NotebookNode]:
    """The notebook's cells, in order."""
    md = MARKDOWN
    sources: list[tuple[str, str]] = [
        ("code", SETUP),
        ("md", intro(flavor)),
        ("code", IMPORTS),
        ("code", PARAMETERS.replace("__MARKET__", flavor.market)),
        ("md", md["a"]),
        ("md", md["1"]),
        ("code", SECTION_1),
        ("md", md["2"]),
        ("code", SECTION_2),
        ("md", md["3"]),
        ("code", SECTION_3),
        ("md", md["b"]),
        ("md", md["4"]),
        ("code", SECTION_4),
        ("md", md["5"]),
        ("code", SECTION_5),
        ("md", md["6"]),
        ("code", SECTION_6),
        ("md", md["7"]),
        ("code", SECTION_7),
        ("md", md["8"]),
        ("code", SECTION_8),
        ("md", md["9"]),
        ("code", SECTION_9),
        ("md", md["10"]),
        ("code", SECTION_10),
        ("md", md["c"]),
        ("md", md["11"]),
        ("code", SECTION_11),
        ("md", md["d"]),
        ("md", md["12"]),
        ("code", SECTION_12),
        ("md", md["13"]),
        ("code", SECTION_13),
        ("md", md["14"]),
        ("code", SECTION_14),
        ("md", md["15"]),
        ("code", SECTION_15),
        ("md", md["16"]),
        ("code", SECTION_16),
        ("md", md["17"]),
        ("code", SECTION_17),
    ]
    built = [(_code if kind == "code" else _markdown)(text) for kind, text in sources]
    for position, cell in enumerate(built):
        cell["id"] = f"{flavor.market}-{position:02d}"
    return built


def notebook(flavor: Flavor) -> NotebookNode:
    """The notebook for one market."""
    result: NotebookNode = new_notebook(cells=cells(flavor))  # type: ignore[no-untyped-call]
    result.metadata = {
        "kernelspec": {
            "display_name": "Python 3.12 (NBA)",
            "language": "python",
            "name": "nba",
        },
        "language_info": {"name": "python", "version": "3.12.0"},
    }
    return result


def keep_outputs(new: NotebookNode, old: NotebookNode) -> NotebookNode:
    """Copy the outputs of every old cell whose id and source are unchanged into ``new``."""
    previous = {cell.get("id"): cell for cell in old.cells if cell.cell_type == "code"}
    for cell in new.cells:
        before = previous.get(cell.get("id"))
        if cell.cell_type == "code" and before is not None and before.source == cell.source:
            cell.outputs = before.outputs
            cell.execution_count = before.execution_count
    return new


def sources(book: NotebookNode) -> list[tuple[str, str]]:
    """A notebook's (cell type, source) pairs, ignoring outputs and ids."""
    return [(cell.cell_type, cell.source) for cell in book.cells]


def _read(path: Path) -> NotebookNode:
    book: NotebookNode = nbformat.read(path, as_version=4)  # type: ignore[no-untyped-call]
    return book


def _write(book: NotebookNode, path: Path) -> None:
    nbformat.write(book, path)  # type: ignore[no-untyped-call]


def stale(directory: Path = NOTEBOOK_DIR) -> list[str]:
    """The notebook files whose sources differ from the template (or that do not exist)."""
    problems = []
    for flavor in FLAVORS:
        path = directory / flavor.file
        if not path.exists() or sources(_read(path)) != sources(notebook(flavor)):
            problems.append(flavor.file)
    return problems


def write_all(directory: Path = NOTEBOOK_DIR) -> list[Path]:
    """Write the four notebooks, keeping the outputs of unchanged cells."""
    written = []
    for flavor in FLAVORS:
        path = directory / flavor.file
        book = notebook(flavor)
        if path.exists():
            book = keep_outputs(book, _read(path))
        _write(book, path)
        written.append(path)
    return written


def main(argv: Sequence[str] | None = None) -> int:
    """Write the notebooks, or with ``--check`` report the ones that are stale."""
    parser = argparse.ArgumentParser(description="Generate the player prop notebooks")
    parser.add_argument("--check", action="store_true", help="fail if a notebook is stale")
    arguments = parser.parse_args(argv)
    if arguments.check:
        problems = stale()
        for name in problems:
            print(f"stale: {name}")
        return 1 if problems else 0
    for path in write_all():
        print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
