"""Compute the NBA models' moneyline returns at the best price by hour and build ``betting_roi_dashboard.html``.

BaseballModel's betting dashboard, on NBA games. For every game of the odds seasons (2023-24 on),
the page holds each book's moneyline at 6, 5, 4, 3, 2 and 1 hours before tip-off and at the close,
the out-of-sample prediction of each model, and the result. The page itself picks the bets: for
the books the viewer selects, it takes the best price on each side at the chosen hour, bets the
side whose model chance most exceeds that price's implied chance (the rule of
``src.modeling.backtest.value_bets``), and settles it.

Predictions, all out of sample (each season predicted by models fitted on earlier seasons):

* **Adopted model** (``all columns C=0.001``, 135 inputs): ``src.modeling.backtest.out_of_sample_predictions``.
* **Previous model** (``all columns C=0.01``, adopted 2026-11-04 to 2026-12-21),
  **availability + lineup-14**, **earlier model** (``availability C=0.1``, adopted until
  2026-11-04) and **every column, 10-game lineup** (the lineup inputs over 10 games instead of
  14, at ``C=0.01``), **availability + RAPM** (``availability+rapm C=0.01``) and **every column +
  RAPM** (``all columns+rapm C=0.01``, the rotation's stint RAPM added): the comparison candidates
  of ``src.modeling.backtest``.
* **Search winner**: the saved model search's winner refit season by season
  (``src.modeling.backtest.search_winner_predictions``); run ``python -m src.modeling.model_search``
  first.
* **Elo alone**: ``gold.team_strength`` before each game.

**Logged predictions.** ``python -m src.modeling.predict`` logs each prediction with its time
(``meta.game_predictions``). At each hour, a game of the adopted, previous, lineup-14 or earlier
model uses the latest prediction logged at least that long before tip-off
(:func:`src.warehouse.as_of.prediction_at_lead`) instead of the final one, so the hour sees only
what was known then. The log starts in 2026-27, so the odds seasons before it use the final
prediction, whose availability inputs know who played; the page counts the bets of each kind.

Prices. A book's price at an hour is its last snapshot before (tip-off minus the hour), by the
rule of the closing line (``src.odds.odds_api_close``: valid margin, the game's latest event,
within 90 minutes of the moved cutoff, not an outlier from the other books). The snapshots are
hourly, so a price at an hour is 0-60 minutes before it.

The functions below the data section re-implement the page's betting rule in Python. The build
prints their returns at the page's default settings so the two can be checked against each other.

**Calibrated expected return.** A model's own expected return (its chance times the price, minus
1) is far above what its bets return, because picking the games with the largest edge picks the
games where the model is most wrong. The page also scores each bet with a calibrated chance,
``sigmoid(L(market) + c * (L(model) - L(market)))`` on the log-odds scale, where the market chance
is the books' median no-vig price at that hour and ``c`` (the weight on the model's disagreement
with it, kept between 0 and 1) is fitted on the seasons before the bet's season only
(:func:`calibration_weights`).

    python -m dashboards.build_betting_roi_dashboard            # compute and build
    python -m dashboards.build_betting_roi_dashboard --reuse    # rebuild the page from the data
    python -m dashboards.build_betting_roi_dashboard --report   # print the defaults' returns
"""

from __future__ import annotations

import warnings
from collections.abc import Sequence
from typing import Any, Final, Literal, NamedTuple

import duckdb
import numpy as np
import pandas as pd
from numpy.typing import ArrayLike, NDArray

from dashboards.page_builder import (
    DashboardData,
    compute_or_reuse,
    dashboard_files,
    refresh_time,
    reuse_argument_parser,
    write_page,
)
from src.modeling import backtest, model_search, win_model
from src.odds import odds_api_close
from src.warehouse import as_of
from src.warehouse.warehouse import connect

FILES = dashboard_files("betting_roi")
FIRST_SEASON: Final[int] = backtest.ODDS_SEASONS[0]
"""The first season with Odds API prices (2023-24)."""
LEADS: Final[tuple[int, ...]] = (360, 300, 240, 180, 120, 60, 0)
"""Minutes before tip-off, earliest first. 0 is the close."""
BOOK_NAMES: Final[dict[str, str]] = {  # Odds API bookmaker key -> the name the page shows
    "betmgm": "BetMGM",
    "betrivers": "BetRivers",
    "draftkings": "DraftKings",
    "fanatics": "Fanatics",
    "fanduel": "FanDuel",
    "hardrockbet": "Hard Rock",
    "williamhill_us": "Caesars",
}
NO_SKILL: Final[str] = "No skill: every side at the best price"
"""The page's baseline: one unit on both sides of every game at the best price."""
MARKET: Final[str] = "Market consensus (no model)"
MIN_CONSENSUS_BOOKS: Final[int] = 3
"""Books needed for the market-consensus reference at an hour."""
PROBABILITY_SCALE: Final[int] = 10_000
"""Probabilities are stored as whole ten-thousandths; 0 means missing."""
MIN_CALIBRATION_GAMES: Final[int] = 500
"""Settled games with a market chance needed to fit a model's weight for a season."""
MAX_WEIGHT_ITERATIONS: Final[int] = 50
"""Newton steps the market-weight fit takes at most."""
WEIGHT_CONVERGENCE: Final[float] = 1e-10
"""The market-weight fit stops once a Newton step is smaller than this."""
GAME_TYPES: Final[dict[str, int]] = {"Regular Season": 0, "PlayIn": 1, "Playoffs": 2, "IST": 3}
"""``silver.games.season_type`` -> the page's game type (regular season, play-in, playoffs, Cup final)."""
BAND_LOW: Final[dict[str, float]] = {"all": 0.0, "wide": 0.35, "mid": 0.4}
"""The page's model-chance bands: any, 35%-65% and 40%-60% (a band is symmetric about 50%)."""

# the models the page shows: (key, name, where the predictions come from)
MODEL_NAMES: Final[dict[str, str]] = {
    "adopted": "Adopted model",
    "lineup14": "Availability + lineup-14",
    "previous": "Earlier model (availability)",
    "all_columns10": "Every column, 10-game lineup (135)",
    "winner": "Search winner",
    "elo": "Elo alone",
    "rapm": "Availability + RAPM",
    "all_columns_rapm": "Every column + RAPM (137)",
    "all_columns": "Previous model (every column, C=0.01)",
}

LOGGED_MODELS: Final[dict[str, str]] = {
    "adopted": win_model.ADOPTED_MODEL,
    "lineup14": backtest.LINEUP_COMPARISON,
    "previous": backtest.PREVIOUS_COMPARISON,
    "all_columns": backtest.ALL_COLUMNS_COMPARISON,
}
"""Page model key -> the candidate name its logged predictions are saved under."""

PriceGrid = list[list[list[int]]]
"""Prices as the page stores them: ``[lead][book][game]``, American odds, 0 where missing."""


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
def lead_prices(
    connection: duckdb.DuckDBPyConnection, leads: Sequence[int] = LEADS
) -> pd.DataFrame:
    """Each book's usable moneyline for each game at each lead.

    A lead's price is the book's last snapshot before (tip-off minus the lead), with the same
    validity and outlier rules as the warehouse's close (:func:`odds_api_close.build_book_closes`
    on cutoffs moved earlier by the lead; lead 0 is the stored close).

    Raises:
        ValueError: If a (game, lead, book) has more than one usable price.
    """
    columns = ["game_id", "lead", "bookmaker_key", "home_price", "away_price", "home_prob_novig"]
    prices_by_lead = []
    for lead in leads:
        closes = odds_api_close.build_book_closes(connection, lead)
        prices_by_lead.append(closes[closes["usable"]].assign(lead=lead)[columns])
    prices = pd.concat(prices_by_lead, ignore_index=True)
    duplicated = prices.duplicated(["game_id", "lead", "bookmaker_key"])
    if duplicated.any():
        raise ValueError(f"{int(duplicated.sum())} (game, lead, book) prices are duplicated")
    return prices


def load_games(connection: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    """Played games from ``FIRST_SEASON`` on, with the result, neutral flag and the stored close."""
    games: pd.DataFrame = connection.execute(
        f"""SELECT g.game_id, CAST(g.season AS INTEGER) AS season,
                   strftime(g.game_date, '%Y-%m-%d') AS date, g.season_type,
                   g.away_team AS away, g.home_team AS home, g.home_score, g.away_score,
                   g.neutral_site,
                   CASE WHEN o.has_close THEN o.close_home_prob_novig END AS close_home_prob
            FROM silver.games g
            LEFT JOIN platinum.game_odds o ON o.game_id = g.game_id
            WHERE g.season >= {FIRST_SEASON}
            ORDER BY g.game_date, g.game_id"""
    ).df()
    return games


def model_predictions(
    connection: duckdb.DuckDBPyConnection, search: model_search.ModelSearchResult
) -> pd.DataFrame:
    """``game_id`` and one out-of-sample home-win chance column per model of :data:`MODEL_NAMES`."""
    adopted = backtest.out_of_sample_predictions(connection)
    merged = adopted[["game_id", "p_home"]].rename(columns={"p_home": "adopted"})
    others = {
        "lineup14": backtest.out_of_sample_predictions(
            connection, candidate=backtest.LINEUP_COMPARISON
        ),
        "previous": backtest.out_of_sample_predictions(
            connection, candidate=backtest.PREVIOUS_COMPARISON
        ),
        "all_columns10": backtest.out_of_sample_predictions(
            connection, candidate=backtest.ALL_COLUMNS_LINEUP10_COMPARISON
        ),
        "rapm": backtest.out_of_sample_predictions(connection, candidate=backtest.RAPM_COMPARISON),
        "all_columns_rapm": backtest.out_of_sample_predictions(
            connection, candidate=backtest.ALL_COLUMNS_RAPM_COMPARISON
        ),
        "winner": backtest.search_winner_predictions(connection, search),
        "all_columns": backtest.out_of_sample_predictions(
            connection, candidate=backtest.ALL_COLUMNS_COMPARISON
        ),
    }
    for key, predictions in others.items():
        merged = merged.merge(
            predictions[["game_id", "p_home"]].rename(columns={"p_home": key}),
            on="game_id",
            how="outer",
            validate="one_to_one",
        )
    elo = connection.execute("SELECT game_id, elo_prob_home AS elo FROM gold.team_strength").df()
    return merged.merge(elo, on="game_id", how="left", validate="one_to_one")


def logged_predictions(
    connection: duckdb.DuckDBPyConnection, order: pd.Series[str], leads: Sequence[int] = LEADS
) -> dict[str, list[list[list[int]]]]:
    """Each logged model's predictions made before each lead: ``[lead][[game position, chance]]``.

    Chances are in ten-thousandths, as the page stores them; a game without a logged prediction
    that early is left out (the page then uses the final prediction).
    """
    game_position = pd.Series(np.arange(len(order)), index=order.to_numpy())
    logged: dict[str, list[list[list[int]]]] = {}
    for key, name in LOGGED_MODELS.items():
        per_lead = []
        for lead in leads:
            made = as_of.prediction_at_lead(connection, lead, model=name)
            made = made[made["game_id"].isin(game_position.index)]
            positions = game_position[made["game_id"]].to_numpy()
            chances = scaled(made["home_win_probability"], PROBABILITY_SCALE)
            per_lead.append(
                [
                    [int(position), chance]
                    for position, chance in zip(positions, chances, strict=True)
                ]
            )
        logged[key] = per_lead
    return logged


def chances_at(model: dict[str, Any], lead_index: int) -> list[int]:
    """A page model's chance per game at a lead: the logged prediction where there is one."""
    chances = list(model["p"])
    logged = model.get("logged") or []
    for position, chance in logged[lead_index] if lead_index < len(logged) else []:
        chances[position] = chance
    return chances


def lead_consensus(prices: pd.DataFrame, minimum_books: int = MIN_CONSENSUS_BOOKS) -> pd.DataFrame:
    """``game_id, lead, home_prob``: the median no-vig home chance over all books at each lead."""
    consensus = (
        prices.groupby(["game_id", "lead"])["home_prob_novig"].agg(["median", "size"]).reset_index()
    )
    consensus = consensus[consensus["size"] >= minimum_books]
    return consensus.rename(columns={"median": "home_prob"})[["game_id", "lead", "home_prob"]]


def scaled(values: ArrayLike, scale: int) -> list[int]:
    """Whole multiples of ``1 / scale``, with missing values as 0."""
    multiples = np.asarray(values, dtype=np.float64) * scale
    return [int(value) for value in np.where(np.isfinite(multiples), np.round(multiples), 0)]


def grid(
    prices: pd.DataFrame,
    order: pd.Series[str],
    books: Sequence[str],
    column: str,
    leads: Sequence[int] = LEADS,
) -> PriceGrid:
    """``[lead][book]`` arrays of ``column`` aligned to the games in ``order`` (0 where missing)."""
    game_position = pd.Series(np.arange(len(order)), index=order.to_numpy())
    page_prices = prices[prices["game_id"].isin(game_position.index)]
    price_grid: PriceGrid = []
    for lead in leads:
        at_lead = page_prices[page_prices["lead"] == lead]
        per_book: list[list[int]] = []
        for book in books:
            values = np.zeros(len(order))
            book_prices = at_lead[at_lead["bookmaker_key"] == book]
            positions = game_position[book_prices["game_id"]].to_numpy()
            values[positions] = book_prices[column].to_numpy(dtype=np.float64)
            per_book.append([int(value) for value in values])
        price_grid.append(per_book)
    return price_grid


def compute() -> DashboardData:
    """Every number the page needs, from the warehouse (read-only)."""
    warnings.filterwarnings("ignore")
    inputs = model_search.load_search_inputs()
    search = model_search.load_search(inputs.features, inputs.labels)
    with connect(read_only=True) as connection:
        moneyline = lead_prices(connection)
        games = load_games(connection)
        models = model_predictions(connection, search)
        priced = set(moneyline["game_id"])
        games = games[games["game_id"].isin(priced)].reset_index(drop=True)
        games = games.merge(models, on="game_id", how="left", validate="one_to_one")
        order = games["game_id"]
        logged = logged_predictions(connection, order)
    books = sorted(set(moneyline["bookmaker_key"]))
    consensus = lead_consensus(moneyline)
    consensus_grid = []
    for lead in LEADS:
        at_lead = consensus[consensus["lead"] == lead].set_index("game_id")["home_prob"]
        consensus_grid.append(scaled(order.map(at_lead), PROBABILITY_SCALE))
    print(
        f"{len(games):,} games {games.groupby('season').size().to_dict()}; books {books}; "
        f"moneyline rows {len(moneyline):,}",
        flush=True,
    )
    return {
        "built": refresh_time(),
        "winner": search.best_model_name,
        "adopted": win_model.ADOPTED_MODEL,
        "leads": list(LEADS),
        "books": [{"key": book, "name": BOOK_NAMES.get(book, book)} for book in books],
        "games": {
            "id": games["game_id"].tolist(),
            "date": games["date"].tolist(),
            "season": [int(season) for season in games["season"]],
            "type": [GAME_TYPES[str(kind)] for kind in games["season_type"]],
            "away": games["away"].tolist(),
            "home": games["home"].tolist(),
            "away_score": [int(score) for score in games["away_score"]],
            "home_score": [int(score) for score in games["home_score"]],
            "neutral": [int(bool(neutral)) for neutral in games["neutral_site"]],
        },
        "models": {
            "moneyline": [
                {
                    "key": key,
                    "name": name,
                    "p": scaled(games[key], PROBABILITY_SCALE),
                    "logged": logged.get(key, []),
                }
                for key, name in MODEL_NAMES.items()
            ],
        },
        "market": {
            "consensus": consensus_grid,
            "close_home": scaled(games["close_home_prob"], PROBABILITY_SCALE),
        },
        "prices": {
            "moneyline": {
                "home": grid(moneyline, order, books, "home_price"),
                "away": grid(moneyline, order, books, "away_price"),
            },
        },
    }


# ---------------------------------------------------------------------------
# The page's betting rule, in Python
# ---------------------------------------------------------------------------
Side = Literal["both", "home", "away", "fav", "dog"]
Kind = Literal["all", "regular", "playoffs"]


class Filters(NamedTuple):
    """The page's settings that decide which bets are placed."""

    lead_index: int
    """Position of the hour in ``page_data["leads"]``."""
    min_edge: float = 0.0
    """A side is bet only when its edge is above this."""
    max_edge: float = 1.0
    """A side is skipped when its edge is above this."""
    band: str = "all"
    """``all``, ``wide`` (35%-65%), ``mid`` (40%-60%) or ``custom`` (``chance_min`` to
    ``chance_max``): the model's home chance must lie inside."""
    chance_min: float = 0.0
    """Lowest home chance of the ``custom`` band."""
    chance_max: float = 1.0
    """Highest home chance of the ``custom`` band."""
    side: Side = "both"
    """``home``, ``away``, ``fav`` (the shorter best price) or ``dog``."""
    books: tuple[int, ...] | None = None
    """Book positions in ``page_data["books"]``; ``None`` means every book."""
    seasons: tuple[int, ...] | None = None
    """Seasons to bet; ``None`` means every season."""
    kind: Kind = "all"
    """``regular`` season only, ``playoffs`` (play-in included), or ``all`` games."""


class Bet(NamedTuple):
    """One settled bet of one unit."""

    game: int
    """Position of the game in ``page_data["games"]``."""
    side: str
    """``home`` or ``away``."""
    book: int
    """Position of the book in ``page_data["books"]`` the price came from."""
    decimal: float
    """Decimal odds taken."""
    edge: float
    """Model chance minus the price's implied chance (NaN for the no-skill baseline)."""
    expected: float
    """The model's own expected return on the bet: its chance times the price, minus 1."""
    profit: float
    """Units won (negative when lost)."""
    clv: float
    """Decimal odds times the closing no-vig chance of the side, minus 1 (NaN without a close)."""


def american_to_decimal(price: ArrayLike) -> NDArray[np.float64]:
    """Decimal odds of American prices (0, meaning missing, becomes NaN)."""
    american = np.asarray(price, dtype=np.float64)
    with np.errstate(divide="ignore"):
        decimal = np.where(american > 0, 1 + american / 100, 1 + 100 / -american)
    decimal_odds: NDArray[np.float64] = np.where(american == 0, np.nan, decimal)
    return decimal_odds


def _eligible(page_data: DashboardData, filters: Filters) -> NDArray[np.bool_]:
    """Games in the seasons and of the kind ``filters`` allows."""
    games = page_data["games"]
    keep = np.ones(len(games["season"]), dtype=bool)
    if filters.seasons is not None:
        keep &= np.isin(np.asarray(games["season"]), filters.seasons)
    kind = np.asarray(games["type"])
    if filters.kind == "regular":
        keep &= kind == GAME_TYPES["Regular Season"]
    elif filters.kind == "playoffs":
        keep &= (kind == GAME_TYPES["PlayIn"]) | (kind == GAME_TYPES["Playoffs"])
    return keep


def _books(page_data: DashboardData, filters: Filters) -> tuple[int, ...]:
    """Positions of the books ``filters`` selects (every book when it names none)."""
    if filters.books is None:
        return tuple(range(len(page_data["books"])))
    return filters.books


def best_prices(
    prices: PriceGrid, lead_index: int, books: Sequence[int]
) -> tuple[NDArray[np.float64], NDArray[np.int64]]:
    """Best decimal price per game over ``books`` at a lead, and the book it came from (-1 if none).

    A tie goes to the first book in ``books``.
    """
    if not books:
        game_count = len(prices[lead_index][0]) if prices[lead_index] else 0
        return np.full(game_count, np.nan), np.full(game_count, -1, dtype=np.int64)
    decimal_by_book = np.column_stack(
        [american_to_decimal(prices[lead_index][book]) for book in books]
    )
    comparable = np.where(np.isnan(decimal_by_book), -np.inf, decimal_by_book)
    best_column = np.argmax(comparable, axis=1)
    best = comparable[np.arange(len(comparable)), best_column]
    has_price = np.isfinite(best)
    best_book = np.where(has_price, np.asarray(books)[best_column], -1)
    return np.where(has_price, best, np.nan), best_book


def _settle(
    page_data: DashboardData,
    game: int,
    side: str,
    book: int,
    decimal: float,
    edge: float,
    expected: float,
) -> Bet:
    """A one-unit moneyline bet on ``side`` of ``game``, settled (an NBA game has no tie)."""
    games = page_data["games"]
    home_won = games["home_score"][game] > games["away_score"][game]
    won = home_won if side == "home" else not home_won
    close = page_data["market"]["close_home"][game] / PROBABILITY_SCALE
    clv = float("nan")
    if close > 0:
        clv = decimal * (close if side == "home" else 1 - close) - 1
    return Bet(game, side, book, decimal, edge, expected, decimal - 1 if won else -1.0, clv)


def _side_allowed(side: Side, is_home: bool, decimal: float, other: float) -> bool:
    """Whether the page's Side setting keeps a bet on this side at this price."""
    if side == "home":
        return is_home
    if side == "away":
        return not is_home
    if side == "fav":
        return decimal < other
    if side == "dog":
        return decimal >= other
    return True


def moneyline_bets(
    page_data: DashboardData, probability: Sequence[int], filters: Filters
) -> list[Bet]:
    """Bets on the side whose chance most exceeds the best price's implied chance.

    ``probability`` is a model's home-win chance in ten-thousandths (0 = no prediction). A side
    is bet when its edge is above ``min_edge`` and not above ``max_edge``; the home side wins a
    tie of edges.
    """
    books = _books(page_data, filters)
    moneyline_prices = page_data["prices"]["moneyline"]
    home, home_book = best_prices(moneyline_prices["home"], filters.lead_index, books)
    away, away_book = best_prices(moneyline_prices["away"], filters.lead_index, books)
    home_chance = np.asarray(probability, dtype=np.float64) / PROBABILITY_SCALE
    if filters.band == "custom":
        low, high = filters.chance_min, filters.chance_max
    else:
        low = BAND_LOW[filters.band]
        high = 1 - low
    eligible = (
        _eligible(page_data, filters) & (home_chance > 0) & np.isfinite(home) & np.isfinite(away)
    )
    bets: list[Bet] = []
    for game in np.flatnonzero(eligible):
        chance = home_chance[game]
        if filters.band != "all" and not low <= chance <= high:
            continue
        home_edge = chance - 1 / home[game]
        away_edge = (1 - chance) - 1 / away[game]
        is_home = home_edge >= away_edge
        edge = max(home_edge, away_edge)
        if not edge > filters.min_edge or edge > filters.max_edge:
            continue
        decimal = float(home[game] if is_home else away[game])
        other = float(away[game] if is_home else home[game])
        if not _side_allowed(filters.side, bool(is_home), decimal, other):
            continue
        book = int(home_book[game] if is_home else away_book[game])
        side_chance = chance if is_home else 1 - chance
        bets.append(
            _settle(
                page_data, int(game), "home" if is_home else "away", book, decimal,
                float(edge), float(side_chance * decimal - 1),
            )
        )  # fmt: skip
    return bets


def consensus_bets(page_data: DashboardData, filters: Filters) -> list[Bet]:
    """The market-consensus reference: bets where one book's price beats the books' median chance."""
    consensus = page_data["market"]["consensus"][filters.lead_index]
    return moneyline_bets(page_data, consensus, filters)


def no_skill_bets(page_data: DashboardData, filters: Filters) -> list[Bet]:
    """One unit on both sides of every game at the best price: the page's no-skill baseline.

    It needs no model, so the edge settings do not apply (the side and game filters do).
    """
    books = _books(page_data, filters)
    moneyline_prices = page_data["prices"]["moneyline"]
    home, home_book = best_prices(moneyline_prices["home"], filters.lead_index, books)
    away, away_book = best_prices(moneyline_prices["away"], filters.lead_index, books)
    eligible = _eligible(page_data, filters) & np.isfinite(home) & np.isfinite(away)
    bets: list[Bet] = []
    for game in np.flatnonzero(eligible):
        for is_home in (True, False):
            decimal = float(home[game] if is_home else away[game])
            other = float(away[game] if is_home else home[game])
            if not _side_allowed(filters.side, is_home, decimal, other):
                continue
            book = int(home_book[game] if is_home else away_book[game])
            bets.append(
                _settle(
                    page_data, int(game), "home" if is_home else "away", book, decimal,
                    float("nan"), float("nan"),
                )
            )  # fmt: skip
    return bets


# ---------------------------------------------------------------------------
# Calibrated expected return
# ---------------------------------------------------------------------------
def _logit(probability: ArrayLike) -> NDArray[np.float64]:
    """Log-odds of ``probability``."""
    chance = np.asarray(probability, dtype=np.float64)
    log_odds: NDArray[np.float64] = np.log(chance / (1 - chance))
    return log_odds


def calibrated_chance(market: ArrayLike, model: ArrayLike, weight: float) -> NDArray[np.float64]:
    """``sigmoid(L(market) + weight * (L(model) - L(market)))``: the model pulled toward the market."""
    market_logit = _logit(market)
    shifted = market_logit + weight * (_logit(model) - market_logit)
    chance: NDArray[np.float64] = 1 / (1 + np.exp(-shifted))
    return chance


def fit_market_weight(market: ArrayLike, model: ArrayLike, outcome: ArrayLike) -> float:
    """Weight ``c`` in ``logit P(outcome) = L(market) + c * (L(model) - L(market))``, kept in [0, 1].

    One-parameter logistic regression with the market's log-odds as a fixed offset (Newton's
    method). Below 0 the model's disagreement points the wrong way, which is not used as a
    signal here, so the weight stops at 0: the market.
    """
    offset = _logit(market)
    gap = _logit(model) - offset
    observed = np.asarray(outcome, dtype=np.float64)
    weight = 0.0
    for _ in range(MAX_WEIGHT_ITERATIONS):
        chance = 1 / (1 + np.exp(-(offset + weight * gap)))
        curvature = float(np.sum(gap * gap * chance * (1 - chance)))
        if curvature <= 0:
            break
        step = float(np.sum(gap * (observed - chance))) / curvature
        weight += step
        if abs(step) < WEIGHT_CONVERGENCE:
            break
    return float(min(max(weight, 0.0), 1.0))


def _training(
    page_data: DashboardData, probability: Sequence[int], lead_index: int
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """``market, model, home_won`` for the games with both chances."""
    games = page_data["games"]
    market = np.asarray(page_data["market"]["consensus"][lead_index], dtype=np.float64)
    model = np.asarray(probability, dtype=np.float64)
    keep = (market > 0) & (model > 0)
    home_won = np.asarray(games["home_score"]) > np.asarray(games["away_score"])
    return (
        np.where(keep, market / PROBABILITY_SCALE, np.nan),
        np.where(keep, model / PROBABILITY_SCALE, np.nan),
        home_won.astype(np.float64),
    )


def _season_weights(
    training: tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]],
    game_season: NDArray[np.int64],
    seasons: Sequence[int],
) -> list[float | None]:
    """The market weight for each season, fitted on every earlier season's usable games.

    ``None`` where fewer than :data:`MIN_CALIBRATION_GAMES` earlier games qualify.
    """
    market, model, outcome = training
    usable = np.isfinite(market) & np.isfinite(model)
    weights: list[float | None] = []
    for target_season in seasons:
        earlier = usable & (game_season < target_season)
        if earlier.sum() < MIN_CALIBRATION_GAMES:
            weights.append(None)
            continue
        weight = fit_market_weight(market[earlier], model[earlier], outcome[earlier])
        weights.append(round(weight, 4))
    return weights


def calibration_weights(page_data: DashboardData) -> dict[str, Any]:
    """Each model's walk-forward weight ``c`` by lead and season (None: too few earlier games).

    ``{"seasons": [...], "moneyline": {key: [[c per season] per lead]}}``. The weight for a season
    is fitted on every earlier season's games.
    """
    game_season = np.asarray(page_data["games"]["season"])
    seasons = sorted({int(season) for season in game_season})
    lead_indexes = range(len(page_data["leads"]))
    weights: dict[str, Any] = {"seasons": seasons, "moneyline": {}}
    for model in page_data["models"]["moneyline"]:
        weights["moneyline"][model["key"]] = [
            _season_weights(_training(page_data, model["p"], lead_index), game_season, seasons)
            for lead_index in lead_indexes
        ]
    return weights


def calibrated_returns(
    page_data: DashboardData,
    bets: Sequence[Bet],
    probability: Sequence[int] | None,
    key: str | None,
    lead_index: int,
) -> NDArray[np.float64]:
    """Calibrated expected return of each bet (NaN without a market chance or a fitted weight).

    ``key`` is the model's key in ``page_data["calibration"]``; ``None`` (with ``probability`` None
    for the no-skill baseline) scores the bet at the market chance itself.
    """
    consensus = page_data["market"]["consensus"][lead_index]
    market = np.asarray(consensus, dtype=np.float64) / PROBABILITY_SCALE
    calibration = page_data["calibration"]
    returns = np.full(len(bets), np.nan)
    for number, bet in enumerate(bets):
        weight: float | None = 0.0
        if key is not None:
            season = int(page_data["games"]["season"][bet.game])
            weight = calibration["moneyline"][key][lead_index][calibration["seasons"].index(season)]
        if weight is None or not market[bet.game] > 0:
            continue
        model = (
            market[bet.game] if probability is None else probability[bet.game] / PROBABILITY_SCALE
        )
        home_chance = float(calibrated_chance(market[bet.game], model, weight))
        side_chance = home_chance if bet.side == "home" else 1 - home_chance
        returns[number] = side_chance * bet.decimal - 1
    return returns


# ---------------------------------------------------------------------------
# Summaries
# ---------------------------------------------------------------------------
class Summary(NamedTuple):
    """Totals over a set of bets."""

    bets: int
    wins: int
    losses: int
    staked: float
    """Units staked."""
    profit: float
    """Units won, net of the stakes lost."""
    clv: float
    """Mean closing-line value over the bets that have a close (NaN without any)."""
    expected: float
    """Mean of the model's own expected return (NaN for the no-skill baseline)."""

    @property
    def roi(self) -> float:
        """Profit per unit staked (NaN with nothing staked)."""
        return self.profit / self.staked if self.staked else float("nan")


def summarize(bets: Sequence[Bet]) -> Summary:
    """Record, stake and profit of the bets (every bet is one unit)."""
    wins = sum(bet.profit > 0 for bet in bets)
    clv = [bet.clv for bet in bets if np.isfinite(bet.clv)]
    expected = [bet.expected for bet in bets if np.isfinite(bet.expected)]
    return Summary(
        bets=len(bets),
        wins=wins,
        losses=len(bets) - wins,
        staked=float(len(bets)),
        profit=float(sum(bet.profit for bet in bets)),
        clv=float(np.mean(clv)) if clv else float("nan"),
        expected=float(np.mean(expected)) if expected else float("nan"),
    )


def default_report(page_data: DashboardData) -> pd.DataFrame:
    """Returns at the page's default settings: every book, every season, every game, edge above 0."""
    rows = []
    for lead_index, lead in enumerate(page_data["leads"]):
        filters = Filters(lead_index=lead_index)
        candidates: list[tuple[str, list[Bet]]] = [
            (model["name"], moneyline_bets(page_data, chances_at(model, lead_index), filters))
            for model in page_data["models"]["moneyline"]
        ]
        candidates.append((MARKET, consensus_bets(page_data, filters)))
        candidates.append((NO_SKILL, no_skill_bets(page_data, filters)))
        for name, bets in candidates:
            rows.append({"model": name, "lead": lead, **summarize(bets)._asdict()})
    report = pd.DataFrame(rows)
    report["roi"] = report["profit"] / report["staked"]
    return report


def compute_with_calibration() -> DashboardData:
    """The page's data from the warehouse, with each model's calibration weights."""
    page_data = compute()
    page_data["calibration"] = calibration_weights(page_data)
    return page_data


def main() -> None:
    """Command-line entry point: compute (or reuse) the data, optionally report, write the page."""
    parser = reuse_argument_parser(__doc__)
    parser.add_argument(
        "--report", action="store_true", help="print the returns at the page's defaults"
    )
    arguments = parser.parse_args()
    page_data = compute_or_reuse(FILES, arguments.reuse, compute_with_calibration)
    if arguments.reuse:
        page_data["calibration"] = calibration_weights(page_data)
    if arguments.report:
        report = default_report(page_data)
        print(report.to_string(index=False, float_format=lambda value: f"{value:.4f}"))
    write_page(FILES, page_data)


if __name__ == "__main__":
    main()
