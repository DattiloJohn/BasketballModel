"""Closing moneylines from The Odds API, matched to NBA games: per book, per game, and platinum.

A closing line is the last price a book showed before the game started. The rule is
BaseballModel's ``odds_api.close`` for the moneyline, on an hourly grid:

1. Cutoff. The game's scheduled tip-off (``bronze.nba_schedule.tipoff_utc``). The schedule has no
   actual tip-off; NBA games tip a few minutes after the scheduled time, so the scheduled time is
   the safe side: every close is taken before the game could have started.
2. Candidates. Every price row of the game's matched events taken strictly before the cutoff. A
   snapshot can list an event twice; one copy per (event, snapshot, book) is kept, the one whose
   market moved last, then the first listed.
3. Event. The primary event's latest snapshot. If that is more than
   :data:`MAX_CLOSE_LEAD_MINUTES` before the cutoff, any other event of the game with a later
   snapshot is used.
4. Book close. A book's latest row of that event, if it is a valid price; otherwise its last
   valid row within the lead limit (``fallback``). Valid: both prices American (at least 100 in
   size) and the implied probabilities summing to :data:`VALID_OVERROUND`.
5. Usable. Valid, taken at the game's close snapshot, within the lead limit, and not an outlier
   (no-vig home probability more than :data:`MONEYLINE_OUTLIER` from the median of the game's
   books; BaseballModel compares with the other books' median, which three books cannot do).
   Only usable rows enter the consensus, so it is priced at one moment.

Home and away are assigned by team identity, not by the feed's labels, and follow
``silver.games`` for a played game (the schedule's designated home team differs from it in 8 of
the 14 neutral-site games with prices). The consensus is the
median across usable books of the no-vig home probability and of each side's decimal odds.

The snapshots are hourly, so a close is 0-60 minutes before tip-off (the 15-minute baseball grid
gave 0-15).

Tables written:

    silver.odds_api_close_h2h     one row per (game, book): the book's closing moneyline
    gold.odds_api_close_by_game   one row per game with a usable close: the consensus
    platinum.game_odds            every played game of the covered seasons, consensus or empty

Closing lines are benchmarks and backtest prices, never model inputs: none of these tables feeds
``platinum.game_features`` or its allowlist.

    python -m src.odds.odds_api_close
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from typing import Final

import duckdb
import numpy as np
import pandas as pd

from src.core.config import get_logger
from src.core.sql_helpers import count_rows, fetch_count, table_exists
from src.warehouse.warehouse import connect
from src.warehouse.warehouse_meta import (
    QualityRule,
    TableBuild,
    atomic_build,
    enforce_quality_rules,
    materialize_frame,
    materialize_table,
)

logger = get_logger(__name__, timestamped=True)

MAX_CLOSE_LEAD_MINUTES: Final[float] = 90.0
"""Longest gap between a snapshot and the cutoff for the snapshot to count as a close.

The pull samples hourly, so a real close is at most an hour early; 90 minutes allows for a
tip-off moved half an hour after the last snapshot."""
VALID_OVERROUND: Final[tuple[float, float]] = (1.00, 1.10)
"""Range a book's two implied probabilities must sum to for the pair to be a real price
(BaseballModel's rule; real NBA moneylines sum to about 1.03-1.06)."""
MIN_AMERICAN_ODDS: Final[int] = 100
MONEYLINE_OUTLIER: Final[float] = 0.05
"""A book's no-vig home probability this far from the books' median is not a real price."""
MIN_BOOKS_FOR_OUTLIER: Final[int] = 3
"""Fewer books cannot say which price is wrong, so none is flagged."""
MIN_CLOSE_COVERAGE: Final[float] = 0.99
"""Share of the covered seasons' played games that must have a consensus close."""

SOURCES: Final[tuple[str, ...]] = ("src/odds/odds_api_close.py",)
BUILDER_COMMAND: Final[str] = "python -m src.odds.odds_api_close"
EVENT_GAMES_TABLE: Final[str] = "silver.odds_api_event_games"
PRICES_TABLE: Final[str] = "silver.odds_api_h2h_prices"
BOOK_TABLE: Final[str] = "silver.odds_api_close_h2h"
GOLD_TABLE: Final[str] = "gold.odds_api_close_by_game"
GAME_ODDS_TABLE: Final[str] = "platinum.game_odds"
ROLE_PRIMARY: Final[str] = "primary"

ROW_KEYS: Final[list[str]] = ["game_id", "event_id", "snapshot_ts", "bookmaker_key"]
BOOK_KEYS: Final[list[str]] = ["game_id", "bookmaker_key"]


def _build(table: str, layer: str, depends_on: tuple[str, ...]) -> TableBuild:
    return TableBuild(
        table=table,
        layer=layer,  # type: ignore[arg-type]  # a Layer literal, checked by the model
        sources=SOURCES,
        depends_on=depends_on,
        builder=BUILDER_COMMAND,
    )


BOOK_BUILD: Final[TableBuild] = _build(
    BOOK_TABLE, "silver", (PRICES_TABLE, EVENT_GAMES_TABLE, "bronze.nba_schedule", "silver.games")
)
GOLD_BUILD: Final[TableBuild] = _build(GOLD_TABLE, "gold", (BOOK_TABLE,))
GAME_ODDS_BUILD: Final[TableBuild] = _build(
    GAME_ODDS_TABLE, "platinum", (GOLD_TABLE, PRICES_TABLE, "silver.games", "bronze.nba_schedule")
)


# ---------------------------------------------------------------------------
# Prices
# ---------------------------------------------------------------------------
def american_to_probability(price: pd.Series[float]) -> pd.Series[float]:
    """Implied probability of American odds (vig included)."""
    return pd.Series(
        np.where(price > 0, 100.0 / (price + 100.0), -price / (-price + 100.0)), index=price.index
    )


def american_to_decimal(price: pd.Series[float]) -> pd.Series[float]:
    """Decimal odds of American odds."""
    return pd.Series(np.where(price > 0, 1 + price / 100.0, 1 + 100.0 / -price), index=price.index)


def decimal_to_american(decimal: pd.Series[float]) -> pd.Series[float]:
    """American odds of decimal odds (rounded to whole numbers)."""
    return pd.Series(
        np.where(decimal >= 2, (decimal - 1) * 100, -100 / (decimal - 1)), index=decimal.index
    ).round()


# ---------------------------------------------------------------------------
# Candidates and book rows
# ---------------------------------------------------------------------------
def candidates_sql(has_games: bool, lead_minutes: int = 0) -> str:
    """:data:`CANDIDATES_SQL` with sides taken from ``silver.games`` where the game was played.

    The schedule names a designated home team for a neutral-site game, while ``silver.games``
    files the lower team id as home (README §5); the model's home-win chance and every result
    use ``silver.games``, so a played game's prices follow it. Without ``silver.games`` (or for a
    game not played yet) the schedule decides.

    ``lead_minutes`` moves every cutoff that many minutes before tip-off, so the rule below gives
    each book's last price at that hour instead of at the close (the betting dashboard).
    """
    games_join = "LEFT JOIN silver.games g ON g.game_id = e.game_id" if has_games else ""
    home = "coalesce(g.home_team_id, s.home_team_id)" if has_games else "s.home_team_id"
    away = "coalesce(g.away_team_id, s.away_team_id)" if has_games else "s.away_team_id"
    return CANDIDATES_SQL.format(
        games_join=games_join,
        home=home,
        away=away,
        EVENT_GAMES_TABLE=EVENT_GAMES_TABLE,
        PRICES_TABLE=PRICES_TABLE,
        cutoff=f"tipoff_utc - to_minutes({int(lead_minutes)})",
    )


CANDIDATES_SQL: Final[str] = """
    WITH events AS (
        SELECT event_id, game_id, role, {cutoff} AS cutoff_ts
        FROM {EVENT_GAMES_TABLE}
        WHERE game_id IS NOT NULL AND role IN ('primary', 'secondary')
    ), cutoffs AS (
        SELECT game_id, any_value(cutoff_ts) AS cutoff_ts FROM events GROUP BY game_id
    ), candidates AS (
        SELECT e.game_id, e.role, p.event_id, p.snapshot_ts, p.copy_no, p.bookmaker_key,
               p.market_last_update, p.outcome_name, p.price, c.cutoff_ts,
               CASE WHEN n.team_id = {home} THEN 'home'
                    WHEN n.team_id = {away} THEN 'away' END AS side
        FROM {PRICES_TABLE} p
        JOIN events e USING (event_id)
        JOIN cutoffs c ON c.game_id = e.game_id
        JOIN bronze.nba_schedule s ON s.game_id = e.game_id
        {games_join}
        LEFT JOIN team_names n ON n.team_name = p.outcome_name
        WHERE p.snapshot_ts < c.cutoff_ts
    )
    SELECT * FROM candidates
    QUALIFY row_number() OVER (
        PARTITION BY event_id, snapshot_ts, bookmaker_key, outcome_name
        ORDER BY market_last_update DESC NULLS LAST, copy_no
    ) = 1
"""
"""Price rows before each game's cutoff, one per (event, snapshot, book, outcome), with the
outcome assigned to home or away by team identity: the outcome's name is mapped to a team id
(``team_names``) and compared with the game's home and away ids (:func:`candidates_sql`)."""


def team_names_sql() -> str:
    """Odds API team name -> NBA team id, one row per name.

    Built from the game logs' names and the aliases; a team's older names (New Jersey Nets) map
    to the same id.
    """
    from src.odds.odds_api_match import TEAM_NAME_ALIASES  # one alias table for both steps

    aliases = " UNION ALL ".join(
        f"SELECT '{odds_name}' AS team_name, '{nba_name}' AS nba_name"
        for odds_name, nba_name in TEAM_NAME_ALIASES.items()
    )
    return f"""
        WITH nba AS (
            SELECT team_name, arg_max(team_id, game_date) AS team_id
            FROM bronze.nba_team_game_log GROUP BY team_name
        )
        SELECT team_name, team_id FROM nba
        UNION
        SELECT a.team_name, n.team_id FROM ({aliases}) a JOIN nba n ON n.team_name = a.nba_name
        WHERE a.team_name NOT IN (SELECT team_name FROM nba)
    """


def candidate_outcomes(
    connection: duckdb.DuckDBPyConnection, lead_minutes: int = 0
) -> pd.DataFrame:
    """:func:`candidates_sql` as a frame."""
    connection.execute(f"CREATE OR REPLACE TEMP VIEW team_names AS {team_names_sql()}")
    has_games = table_exists(connection, "silver", "games")
    return connection.execute(candidates_sql(has_games, lead_minutes)).df()


def pair_outcomes(outcomes: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, int]]:
    """One book row per (game, event, snapshot, book) with both prices; and the pairing problems.

    The problems are counted separately, so one cannot hide another: outcomes that name neither
    team, and book rows with only one side. Each must be zero for the build to go on.
    """
    carried = ["role", "cutoff_ts", "market_last_update"]
    home = outcomes.loc[outcomes["side"] == "home", [*ROW_KEYS, *carried, "price"]]
    away = outcomes.loc[outcomes["side"] == "away", [*ROW_KEYS, "price"]]
    paired = home.merge(away, on=ROW_KEYS, suffixes=("", "_away")).rename(
        columns={"price": "home_price", "price_away": "away_price"}
    )
    keys = home[ROW_KEYS].merge(away[ROW_KEYS], on=ROW_KEYS, how="outer", indicator=True)
    problems = {
        "outcomes_naming_neither_team": int(outcomes["side"].isna().sum()),
        "book_rows_missing_a_side": int((keys["_merge"] != "both").sum()),
    }
    return paired, problems


def add_prices_and_validity(book_rows: pd.DataFrame) -> pd.DataFrame:
    """Add implied and no-vig probabilities, decimal odds and ``invalid`` to the book rows."""
    rows = book_rows.copy()
    home_price, away_price = rows["home_price"].astype(float), rows["away_price"].astype(float)
    home_prob, away_prob = american_to_probability(home_price), american_to_probability(away_price)
    rows["overround"] = home_prob + away_prob
    rows["home_prob_novig"] = home_prob / rows["overround"]
    rows["home_dec"] = american_to_decimal(home_price)
    rows["away_dec"] = american_to_decimal(away_price)
    low, high = VALID_OVERROUND
    rows["invalid"] = (
        (home_price.abs() < MIN_AMERICAN_ODDS)
        | (away_price.abs() < MIN_AMERICAN_ODDS)
        | ~rows["overround"].between(low, high)
    )
    return rows


# ---------------------------------------------------------------------------
# Closing rule
# ---------------------------------------------------------------------------
def choose_events(book_rows: pd.DataFrame) -> pd.DataFrame:
    """The event that supplies each game's close: ``game_id``, ``event_id``, ``game_close_ts``.

    The primary event with the latest snapshot wins when that snapshot is within the lead limit;
    otherwise the game's event with the latest snapshot wins, whatever its role.
    """
    events = book_rows.groupby(["game_id", "event_id", "role", "cutoff_ts"], as_index=False).agg(
        game_close_ts=("snapshot_ts", "max")
    )
    events["lead"] = (events["cutoff_ts"] - events["game_close_ts"]).dt.total_seconds() / 60
    events["is_primary"] = events["role"] == ROLE_PRIMARY
    primaries = (
        events[events["is_primary"]]
        .sort_values(["game_id", "game_close_ts", "event_id"], ascending=[True, False, True])
        .drop_duplicates("game_id")
    )
    in_time = primaries[primaries["lead"] <= MAX_CLOSE_LEAD_MINUTES]
    others = (
        events[~events["game_id"].isin(in_time["game_id"])]
        .sort_values(
            ["game_id", "game_close_ts", "is_primary", "event_id"],
            ascending=[True, False, False, True],
        )
        .drop_duplicates("game_id")
    )
    chosen = pd.concat([in_time, others], ignore_index=True)
    return chosen[["game_id", "event_id", "game_close_ts"]].sort_values("game_id")


def book_closes(book_rows: pd.DataFrame, chosen: pd.DataFrame) -> pd.DataFrame:
    """Each book's close within the chosen event: its latest row, or a valid fallback."""
    rows = book_rows.merge(chosen, on=["game_id", "event_id"])
    rows["lead_minutes"] = (rows["cutoff_ts"] - rows["snapshot_ts"]).dt.total_seconds() / 60
    rows = rows.sort_values([*BOOK_KEYS, "snapshot_ts"], ascending=[True, True, False])
    latest = rows.drop_duplicates(BOOK_KEYS)
    recent_valid = rows[~rows["invalid"] & (rows["lead_minutes"] <= MAX_CLOSE_LEAD_MINUTES)]
    fallback = recent_valid.drop_duplicates(BOOK_KEYS).merge(
        latest.loc[latest["invalid"], BOOK_KEYS], on=BOOK_KEYS
    )
    replaced = latest.merge(fallback[BOOK_KEYS], on=BOOK_KEYS, how="left", indicator=True)
    kept = replaced[replaced["_merge"] == "left_only"].drop(columns="_merge")
    closes = pd.concat(
        [kept.assign(fallback=False), fallback.assign(fallback=True)], ignore_index=True
    )
    closes = closes.rename(columns={"snapshot_ts": "close_ts", "role": "event_role"})
    closes["at_game_close"] = closes["close_ts"] == closes["game_close_ts"]
    return closes.sort_values(BOOK_KEYS).reset_index(drop=True)


def _gap_from_median(values: pd.Series[float]) -> pd.Series[float]:
    """Each value's distance from the group's median; NaN with fewer than three books.

    The median of every book, not of the others: with three books and one bad price, the
    others' median of a good book is the mean of a good and a bad price, which would flag the
    good books too. Two books cannot tell which one is wrong, so neither is flagged.
    """
    if len(values) < MIN_BOOKS_FOR_OUTLIER:
        return pd.Series(np.nan, index=values.index, dtype=float)
    return (values - float(values.median())).abs()


def flag_usable(closes: pd.DataFrame) -> pd.DataFrame:
    """Add ``outlier`` and ``usable`` to the per-book closes."""
    closes = closes.copy()
    eligible = (
        closes["at_game_close"]
        & ~closes["invalid"]
        & (closes["lead_minutes"] <= MAX_CLOSE_LEAD_MINUTES)
    )
    closes["outlier"] = False
    if eligible.any():
        gaps = (
            closes.loc[eligible].groupby("game_id")["home_prob_novig"].transform(_gap_from_median)
        )
        closes.loc[eligible, "outlier"] = (gaps > MONEYLINE_OUTLIER).to_numpy()
    closes["usable"] = eligible & ~closes["outlier"]
    return closes


def consensus(closes: pd.DataFrame) -> pd.DataFrame:
    """Median consensus over the usable closes, one row per game with a usable book."""
    usable = closes[closes["usable"]]
    games = usable.groupby("game_id", as_index=False).agg(
        n_books=("bookmaker_key", "count"),
        close_ts=("close_ts", "max"),
        cutoff_ts=("cutoff_ts", "max"),
        lead_minutes=("lead_minutes", "max"),
        home_prob_novig=("home_prob_novig", "median"),
        home_dec=("home_dec", "median"),
        away_dec=("away_dec", "median"),
        overround=("overround", "median"),
        home_prob_spread=("home_prob_novig", lambda values: float(values.max() - values.min())),
    )
    games["away_prob_novig"] = 1 - games["home_prob_novig"]
    games["home_american"] = decimal_to_american(games["home_dec"])
    games["away_american"] = decimal_to_american(games["away_dec"])
    return games


def build_book_closes(connection: duckdb.DuckDBPyConnection, lead_minutes: int = 0) -> pd.DataFrame:
    """Every (game, book) close with its flags; ``lead_minutes`` moves the cutoff earlier.

    With ``lead_minutes`` > 0 this is each book's last price that long before tip-off, by the
    same rules (the lead limit, validity and outliers are measured from the moved cutoff).

    Raises:
        RuntimeError: If an outcome names neither team or a book row is missing a side.
    """
    paired, problems = pair_outcomes(candidate_outcomes(connection, lead_minutes))
    failed = {name: count for name, count in problems.items() if count}
    if failed:
        raise RuntimeError(f"moneyline pairing problems: {failed}")
    book_rows = add_prices_and_validity(paired)
    return flag_usable(book_closes(book_rows, choose_events(book_rows)))


# ---------------------------------------------------------------------------
# Tables and gates
# ---------------------------------------------------------------------------
BOOK_COLUMNS: Final[tuple[str, ...]] = (
    "game_id", "bookmaker_key", "event_id", "event_role", "close_ts", "cutoff_ts", "lead_minutes",
    "home_price", "away_price", "home_dec", "away_dec", "overround", "home_prob_novig",
    "invalid", "fallback", "at_game_close", "outlier", "usable",
)  # fmt: skip

GAME_ODDS_SQL: Final[str] = f"""
    WITH covered AS (
        SELECT DISTINCT s.season FROM {GOLD_TABLE} c JOIN bronze.nba_schedule s USING (game_id)
    ), first_day AS (
        SELECT min(g.game_date) AS day FROM {GOLD_TABLE} c JOIN silver.games g USING (game_id)
    ), last_pull AS (
        SELECT max(snapshot_ts) AS ts FROM {PRICES_TABLE}
    )
    SELECT g.game_id, g.game_date, g.season, g.season_type, g.home_team, g.away_team,
           c.game_id IS NOT NULL                    AS has_close,
           c.home_prob_novig                        AS close_home_prob_novig,
           c.away_prob_novig                        AS close_away_prob_novig,
           c.home_dec                               AS close_home_dec,
           c.away_dec                               AS close_away_dec,
           CAST(c.home_american AS INTEGER)         AS close_home_american,
           CAST(c.away_american AS INTEGER)         AS close_away_american,
           c.overround                              AS close_overround,
           c.n_books                                AS close_n_books,
           c.close_ts, c.lead_minutes               AS close_lead_minutes
    FROM silver.games g
    LEFT JOIN {GOLD_TABLE} c USING (game_id)
    LEFT JOIN bronze.nba_schedule s USING (game_id)
    WHERE g.season IN (SELECT season FROM covered)
      AND g.game_date >= (SELECT day FROM first_day)
      AND (s.tipoff_utc IS NULL OR epoch(s.tipoff_utc) <= (SELECT epoch(ts) FROM last_pull))
    ORDER BY g.game_date, g.game_id
"""
"""Every played (counted) game of the seasons the odds cover, from the first day with a close,
with its consensus close or empty. The first covered season may start before the odds do (the
2019-20 season, whose bubble is the only part with history), so its earlier games are left out
rather than counted as missing closes. Likewise a game that tips off after the last pulled
snapshot cannot have a close yet (the pull is run by hand), so it is left out until the pull
reaches it. The schedule's ``tipoff_utc`` is a naive UTC timestamp, so the comparison is
in epoch seconds (UTC for a naive timestamp)."""


def quality_rules(connection: duckdb.DuckDBPyConnection) -> list[QualityRule]:
    """Coverage, one row per game and book, probabilities inside (0, 1), closes before tip-off."""
    games = count_rows(connection, GAME_ODDS_TABLE)
    with_close = fetch_count(connection, f"SELECT count(*) FROM {GAME_ODDS_TABLE} WHERE has_close")
    coverage = with_close / games if games else 0.0
    duplicate_books = fetch_count(
        connection,
        f"SELECT count(*) - count(DISTINCT (game_id, bookmaker_key)) FROM {BOOK_TABLE}",
    )
    bad_probabilities = fetch_count(
        connection,
        f"SELECT count(*) FROM {GOLD_TABLE} WHERE NOT home_prob_novig > 0 OR NOT home_prob_novig < 1",
    )
    late = fetch_count(
        connection,
        f"SELECT count(*) FROM {BOOK_TABLE} WHERE usable AND (close_ts >= cutoff_ts "
        f"OR lead_minutes > {MAX_CLOSE_LEAD_MINUTES})",
    )
    return [
        QualityRule(
            check_name="close_coverage",
            passed=coverage >= MIN_CLOSE_COVERAGE,
            detail=f"{with_close}/{games} played games have a close ({coverage:.4f})",
        ),
        QualityRule(
            check_name="one_row_per_game_and_book",
            passed=duplicate_books == 0,
            detail=f"{duplicate_books} duplicate (game, book) rows",
        ),
        QualityRule(
            check_name="probabilities_inside_0_1",
            passed=bad_probabilities == 0,
            detail=f"{bad_probabilities} consensus probabilities outside (0, 1)",
        ),
        QualityRule(
            check_name="closes_before_tipoff",
            passed=late == 0,
            detail=f"{late} usable closes at or after the cutoff or beyond the lead limit",
        ),
    ]


@atomic_build
def build_closes(connection: duckdb.DuckDBPyConnection) -> dict[str, int]:
    """Write the three tables and run the gates; returns their row counts."""
    closes = build_book_closes(connection)
    games = consensus(closes)
    books = materialize_frame(connection, BOOK_BUILD, closes[list(BOOK_COLUMNS)])
    gold = materialize_frame(connection, GOLD_BUILD, games)
    platinum = materialize_table(connection, GAME_ODDS_BUILD, GAME_ODDS_SQL)
    enforce_quality_rules(connection, GAME_ODDS_TABLE, quality_rules(connection))
    return {BOOK_TABLE: books, GOLD_TABLE: gold, GAME_ODDS_TABLE: platinum}


def main(argv: Sequence[str] | None = None) -> int:
    """Build the closing-line tables."""
    argparse.ArgumentParser(description="Build NBA closing moneylines").parse_args(argv)
    with connect() as connection:
        counts = build_closes(connection)
    for table, rows in counts.items():
        print(f"{table}: {rows:,} rows")
    return 0


if __name__ == "__main__":
    sys.exit(main())
