"""The closing prop line of each player and market: a benchmark, never a model input.

``silver.odds_api_player_prop_prices`` holds every book's prices at seven offsets before tip-off
(offset 0 is the close). This module turns them into one closing line per (game, player, market)
in two tables, and refuses what is not trustworthy. The rules, in order:

1. **Snapshot** - a book's close is its offset-0 snapshot if it was taken at most
   :data:`MAX_CLOSE_AGE_MINUTES` before the cutoff (the scheduled tip-off). Otherwise the book
   falls back to its offset-30 or offset-60 snapshot if that was taken at most
   :data:`MAX_FALLBACK_AGE_MINUTES` before; the row is flagged ``fallback``.
2. **Player** - only names matched to a player (``played_in_game``, ``played_in_game_loose``,
   ``team_season`` and ``team_season_loose``); ambiguous, unmatched and ``league_season`` names are
   dropped, and a matched player must belong to one of the game's two teams.
3. **Price** - both sides listed (``paired``), each American price at most
   :data:`MAX_ABS_PRICE` in size (a -100000 quote is an error), and an overround from
   :data:`MIN_OVERROUND` to :data:`MAX_OVERROUND`. A line listed twice keeps the copy with the
   lowest overround.
4. **A book's main line** - the paired line whose no-vig P(over) is closest to 0.5, ties to the
   lower point. This resolves the ladders some books post (several lines per player).
5. **Consensus** - the line most books call their main line (ties: nearest the median of the
   books' lines, then the lower line). ``p_over_novig`` is the median no-vig P(over) of the books
   at that line; with at least three books, a book more than :data:`OUTLIER_P_OVER` from that
   median is flagged and left out.
6. **Settlement** - a player who did not play voids the bet (``outcome = 'void'``); a stat equal
   to the line is a ``push`` (every line seen so far is a half point); overtime counts.

    silver.odds_api_player_prop_book_lines   one row per (game, player, market, book)
    platinum.player_prop_lines               one row per (game, player, market)

    python -m src.odds.odds_api_props_close
"""

from __future__ import annotations

import argparse
import sys
from typing import Final

import duckdb
import pandas as pd

from src.core.config import get_logger
from src.core.sql_helpers import SqlText, count_rows, fetch_count
from src.features.player_sources import played_minutes_sql
from src.warehouse.warehouse import connect
from src.warehouse.warehouse_meta import (
    QualityRule,
    TableBuild,
    atomic_build,
    enforce_quality_rules,
    materialize_table,
)

logger = get_logger(__name__, timestamped=True)

PRICES_TABLE: Final[str] = "silver.odds_api_player_prop_prices"
PLAYERS_TABLE: Final[str] = "silver.odds_api_player_prop_players"
BOOK_LINES_TABLE: Final[str] = "silver.odds_api_player_prop_book_lines"
LINES_TABLE: Final[str] = "platinum.player_prop_lines"
BUILDER: Final[str] = "python -m src.odds.odds_api_props_close"
SOURCES: Final[tuple[str, ...]] = (
    "src/odds/odds_api_props_close.py",
    "src/features/player_sources.py",
)

MAX_CLOSE_AGE_MINUTES: Final[int] = 30
MAX_FALLBACK_AGE_MINUTES: Final[int] = 90
FALLBACK_OFFSETS: Final[tuple[int, ...]] = (30, 60)
MAX_ABS_PRICE: Final[int] = 1000
MIN_OVERROUND: Final[float] = 0.999
MAX_OVERROUND: Final[float] = 1.20
OUTLIER_P_OVER: Final[float] = 0.15
MIN_BOOKS_FOR_OUTLIERS: Final[int] = 3
MIN_COVERAGE: Final[float] = 0.97
"""Share of priced, played player-markets that must get a closing line."""
MATCH_METHODS: Final[tuple[str, ...]] = (
    "played_in_game",
    "played_in_game_loose",
    "team_season",
    "team_season_loose",
)
MARKET_STATS: Final[dict[str, str]] = {
    "player_points": "pts",
    "player_rebounds": "reb",
    "player_assists": "ast",
    "player_points_rebounds_assists": "pra",
}
"""Market key -> the stat that settles it."""

BOOK_LINES_BUILD: Final[TableBuild] = TableBuild(
    table=BOOK_LINES_TABLE,
    layer="silver",
    sources=SOURCES,
    depends_on=(PRICES_TABLE, PLAYERS_TABLE, "silver.games"),
    builder=BUILDER,
)
LINES_BUILD: Final[TableBuild] = TableBuild(
    table=LINES_TABLE,
    layer="platinum",
    sources=SOURCES,
    depends_on=(
        BOOK_LINES_TABLE,
        "silver.games",
        "bronze.nba_player_game_log",
        "bronze.nba_player_advanced",
    ),
    builder=BUILDER,
)


def _decimal(price: str) -> SqlText:
    """American price -> decimal odds."""
    return f"CASE WHEN {price} > 0 THEN 1 + {price} / 100.0 ELSE 1 + 100.0 / abs({price}) END"


def _in_list(values: tuple[str, ...]) -> SqlText:
    return ", ".join(f"'{value}'" for value in values)


def book_lines_sql() -> SqlText:
    """``silver.odds_api_player_prop_book_lines``: each book's main line at its close."""
    fallback = ", ".join(str(offset) for offset in FALLBACK_OFFSETS)
    return f"""
        WITH usable AS (
            SELECT game_id, market_key, player_name, bookmaker_key, offset_minutes, point,
                   line_copy, outcome_name, price, snapshot_ts, cutoff_ts
            FROM {PRICES_TABLE}
            WHERE paired AND outcome_name IN ('Over', 'Under')
              AND abs(price) <= {MAX_ABS_PRICE} AND abs(price) >= 100
              AND ((offset_minutes = 0
                    AND date_diff('second', snapshot_ts, cutoff_ts)
                        BETWEEN 0 AND {60 * MAX_CLOSE_AGE_MINUTES})
                OR (offset_minutes IN ({fallback})
                    AND date_diff('second', snapshot_ts, cutoff_ts)
                        BETWEEN 0 AND {60 * MAX_FALLBACK_AGE_MINUTES}))
        ),
        pairs AS (
            SELECT game_id, market_key, player_name, bookmaker_key, offset_minutes, point,
                   line_copy, min(snapshot_ts) AS snapshot_ts, min(cutoff_ts) AS cutoff_ts,
                   min(price) FILTER (WHERE outcome_name = 'Over')  AS over_price,
                   min(price) FILTER (WHERE outcome_name = 'Under') AS under_price
            FROM usable
            GROUP BY ALL
            HAVING count(*) FILTER (WHERE outcome_name = 'Over') = 1
               AND count(*) FILTER (WHERE outcome_name = 'Under') = 1
        ),
        priced AS (
            SELECT *, {_decimal("over_price")} AS over_decimal,
                   {_decimal("under_price")} AS under_decimal
            FROM pairs
        ),
        margins AS (
            SELECT *, 1.0 / over_decimal + 1.0 / under_decimal AS overround,
                   (1.0 / over_decimal) / (1.0 / over_decimal + 1.0 / under_decimal)
                       AS p_over_novig
            FROM priced
        ),
        valid AS (
            SELECT * FROM margins WHERE overround BETWEEN {MIN_OVERROUND} AND {MAX_OVERROUND}
        ),
        one_copy AS (
            SELECT * EXCLUDE (n) FROM (
                SELECT *, row_number() OVER (
                    PARTITION BY game_id, market_key, player_name, bookmaker_key, offset_minutes,
                                 point
                    ORDER BY overround, line_copy) AS n
                FROM valid
            ) WHERE n = 1
        ),
        closest AS (
            SELECT * FROM one_copy
            QUALIFY offset_minutes = min(offset_minutes) OVER (
                        PARTITION BY game_id, market_key, player_name, bookmaker_key)
        ),
        ladders AS (
            SELECT *, count(*) OVER (PARTITION BY game_id, market_key, player_name, bookmaker_key)
                          AS n_lines_offered,
                   row_number() OVER (
                       PARTITION BY game_id, market_key, player_name, bookmaker_key
                       ORDER BY abs(p_over_novig - 0.5), point) AS main_rank
            FROM closest
        ),
        matched AS (
            SELECT l.game_id, pl.player_id, l.player_name, l.market_key, l.bookmaker_key,
                   l.point, l.over_price, l.under_price, l.over_decimal, l.under_decimal,
                   l.overround, l.p_over_novig, l.offset_minutes,
                   l.offset_minutes > 0 AS fallback, l.n_lines_offered, l.snapshot_ts,
                   l.cutoff_ts, pl.match_method
            FROM ladders AS l
            JOIN {PLAYERS_TABLE} AS pl ON pl.game_id = l.game_id AND pl.player_name = l.player_name
            JOIN silver.games AS g ON g.game_id = l.game_id
            WHERE l.main_rank = 1 AND pl.player_id IS NOT NULL
              AND pl.match_method IN ({_in_list(MATCH_METHODS)})
              AND (pl.team_id IS NULL OR pl.team_id IN (g.home_team_id, g.away_team_id))
        )
        SELECT * EXCLUDE (n) FROM (
            SELECT *, row_number() OVER (
                PARTITION BY game_id, player_id, market_key, bookmaker_key
                ORDER BY offset_minutes, player_name) AS n
            FROM matched
        ) WHERE n = 1
        ORDER BY game_id, player_id, market_key, bookmaker_key
    """


def _stat_case() -> SqlText:
    cases = " ".join(
        f"WHEN '{market}' THEN "
        + {
            "pts": "lg.pts",
            "reb": "lg.reb",
            "ast": "lg.ast",
            "pra": "lg.pts + lg.reb + lg.ast",
        }[stat]
        for market, stat in MARKET_STATS.items()
    )
    return f"CASE c.market_key {cases} END"


def prop_lines_sql() -> SqlText:
    """``platinum.player_prop_lines``: the consensus close and its settlement."""
    return f"""
        WITH per_point AS (
            SELECT game_id, player_id, market_key, point, count(*) AS n_at_point
            FROM {BOOK_LINES_TABLE} GROUP BY ALL
        ),
        spread AS (
            SELECT game_id, player_id, market_key, median(point) AS median_point,
                   min(point) AS lowest, max(point) AS highest, count(*) AS n_books,
                   count(*) FILTER (WHERE fallback) AS n_fallback,
                   min(player_name) AS player_name
            FROM {BOOK_LINES_TABLE} GROUP BY ALL
        ),
        consensus AS (
            SELECT * EXCLUDE (n) FROM (
                SELECT p.game_id, p.player_id, p.market_key, p.point AS consensus_line,
                       p.n_at_point, s.median_point, s.lowest, s.highest, s.n_books,
                       s.n_fallback, s.player_name,
                       row_number() OVER (
                           PARTITION BY p.game_id, p.player_id, p.market_key
                           ORDER BY p.n_at_point DESC, abs(p.point - s.median_point), p.point
                       ) AS n
                FROM per_point AS p
                JOIN spread AS s USING (game_id, player_id, market_key)
            ) WHERE n = 1
        ),
        at_line AS (
            SELECT b.*, c.n_at_point,
                   median(b.p_over_novig) OVER (
                       PARTITION BY b.game_id, b.player_id, b.market_key) AS median_p
            FROM {BOOK_LINES_TABLE} AS b
            JOIN consensus AS c ON c.game_id = b.game_id AND c.player_id = b.player_id
                               AND c.market_key = b.market_key AND c.consensus_line = b.point
        ),
        kept AS (
            SELECT *, (n_at_point >= {MIN_BOOKS_FOR_OUTLIERS}
                       AND abs(p_over_novig - median_p) > {OUTLIER_P_OVER}) AS outlier
            FROM at_line
        ),
        priced AS (
            SELECT game_id, player_id, market_key,
                   median(p_over_novig) FILTER (WHERE NOT outlier)    AS p_over_novig,
                   median(over_decimal) FILTER (WHERE NOT outlier)    AS median_over_decimal,
                   median(under_decimal) FILTER (WHERE NOT outlier)   AS median_under_decimal,
                   max(over_decimal) FILTER (WHERE NOT outlier)       AS best_over_decimal,
                   max(under_decimal) FILTER (WHERE NOT outlier)      AS best_under_decimal,
                   count(*) FILTER (WHERE NOT outlier)                AS n_books_at_line,
                   count(*) FILTER (WHERE outlier)                    AS n_outliers
            FROM kept GROUP BY ALL
        ),
        best AS (
            SELECT k.game_id, k.player_id, k.market_key,
                   min(k.over_price) FILTER (WHERE k.over_decimal = p.best_over_decimal)
                       AS best_over_american,
                   min(k.bookmaker_key) FILTER (WHERE k.over_decimal = p.best_over_decimal)
                       AS best_over_book,
                   min(k.under_price) FILTER (WHERE k.under_decimal = p.best_under_decimal)
                       AS best_under_american,
                   min(k.bookmaker_key) FILTER (WHERE k.under_decimal = p.best_under_decimal)
                       AS best_under_book
            FROM kept AS k
            JOIN priced AS p USING (game_id, player_id, market_key)
            WHERE NOT k.outlier
            GROUP BY ALL
        ),
        labels AS (
            SELECT l.game_id, l.player_id, {played_minutes_sql("a", "l")} AS minutes, l.team_id,
                   l.pts, l.reb, l.ast
            FROM bronze.nba_player_game_log AS l
            LEFT JOIN bronze.nba_player_advanced AS a
                   ON a.game_id = l.game_id AND a.player_id = l.player_id
        ),
        logged AS (SELECT DISTINCT game_id FROM bronze.nba_player_game_log),
        joined AS (
            SELECT c.game_id, g.game_date, g.season, c.player_id, c.player_name, c.market_key,
                   c.consensus_line, p.p_over_novig, c.n_books, p.n_books_at_line,
                   c.highest - c.lowest AS line_spread, p.n_outliers, c.n_fallback,
                   p.median_over_decimal, p.median_under_decimal, b.best_over_american,
                   b.best_over_book, b.best_under_american, b.best_under_book,
                   lg.team_id,
                   CASE WHEN lg.minutes > 0 THEN TRUE
                        WHEN lo.game_id IS NOT NULL THEN FALSE END AS played,
                   CASE WHEN lg.minutes > 0 THEN {_stat_case()} END AS actual
            FROM consensus AS c
            JOIN priced AS p USING (game_id, player_id, market_key)
            JOIN best AS b USING (game_id, player_id, market_key)
            JOIN silver.games AS g ON g.game_id = c.game_id
            LEFT JOIN labels AS lg ON lg.game_id = c.game_id AND lg.player_id = c.player_id
            LEFT JOIN logged AS lo ON lo.game_id = c.game_id
        )
        SELECT *,
               CASE WHEN played IS NULL THEN NULL
                    WHEN NOT played THEN 'void'
                    WHEN actual > consensus_line THEN 'over'
                    WHEN actual < consensus_line THEN 'under'
                    ELSE 'push' END AS outcome
        FROM joined
        ORDER BY game_id, player_id, market_key
    """


@atomic_build
def build_prop_lines(connection: duckdb.DuckDBPyConnection) -> tuple[int, int]:
    """Create both tables, record them and run the quality gates; return their row counts."""
    book_rows = materialize_table(connection, BOOK_LINES_BUILD, book_lines_sql())
    line_rows = materialize_table(connection, LINES_BUILD, prop_lines_sql())
    enforce_quality_rules(connection, LINES_TABLE, quality_rules(connection))
    return book_rows, line_rows


def quality_rules(connection: duckdb.DuckDBPyConnection) -> list[QualityRule]:
    """Unique grains, probabilities inside (0, 1), snapshots before the cutoff, and coverage."""
    book_rows = count_rows(connection, BOOK_LINES_TABLE)
    book_distinct = fetch_count(
        connection,
        "SELECT count(*) FROM (SELECT DISTINCT game_id, player_id, market_key, bookmaker_key "
        f"FROM {BOOK_LINES_TABLE})",
    )
    rows = count_rows(connection, LINES_TABLE)
    distinct = fetch_count(
        connection,
        f"SELECT count(*) FROM (SELECT DISTINCT game_id, player_id, market_key FROM {LINES_TABLE})",
    )
    bad_probability = fetch_count(
        connection,
        f"SELECT count(*) FROM {LINES_TABLE} WHERE NOT (p_over_novig > 0 AND p_over_novig < 1)",
    )
    after_cutoff = fetch_count(
        connection, f"SELECT count(*) FROM {BOOK_LINES_TABLE} WHERE snapshot_ts > cutoff_ts"
    )
    priced = fetch_count(
        connection,
        f"""SELECT count(*) FROM (
                SELECT DISTINCT p.game_id, pl.player_id, p.market_key
                FROM {PRICES_TABLE} AS p
                JOIN {PLAYERS_TABLE} AS pl
                  ON pl.game_id = p.game_id AND pl.player_name = p.player_name
                JOIN bronze.nba_player_game_log AS l
                  ON l.game_id = p.game_id AND l.player_id = pl.player_id AND l.min > 0
                WHERE p.offset_minutes = 0 AND p.paired AND pl.player_id IS NOT NULL
                  AND pl.match_method IN ({_in_list(MATCH_METHODS)}))""",
    )
    covered = fetch_count(connection, f"SELECT count(*) FROM {LINES_TABLE} WHERE played")
    share = covered / priced if priced else 0.0
    return [
        QualityRule(
            check_name="one_row_per_game_player_market_book",
            passed=book_rows == book_distinct,
            detail=f"{book_rows} book lines, {book_distinct} distinct keys",
        ),
        QualityRule(
            check_name="one_row_per_game_player_market",
            passed=rows == distinct,
            detail=f"{rows} lines, {distinct} distinct keys",
        ),
        QualityRule(
            check_name="probabilities_inside_0_1",
            passed=bad_probability == 0,
            detail=f"{bad_probability} lines with P(over) outside (0, 1)",
        ),
        QualityRule(
            check_name="every_snapshot_before_the_cutoff",
            passed=after_cutoff == 0,
            detail=f"{after_cutoff} book lines taken after the cutoff",
        ),
        QualityRule(
            check_name="priced_played_player_markets_have_a_line",
            passed=share >= MIN_COVERAGE,
            detail=f"{covered} of {priced} priced, played player-markets ({share:.3f})",
        ),
    ]


def rule_report(connection: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    """How many offset-0 price rows each rule removes, for the data-quality section."""
    checks = {
        "paired offset-0 prices": f"SELECT count(*) FROM {PRICES_TABLE} "
        "WHERE offset_minutes = 0 AND paired",
        "unpaired (one side listed)": f"SELECT count(*) FROM {PRICES_TABLE} "
        "WHERE offset_minutes = 0 AND NOT paired",
        f"|price| over {MAX_ABS_PRICE}": f"SELECT count(*) FROM {PRICES_TABLE} "
        f"WHERE offset_minutes = 0 AND paired AND abs(price) > {MAX_ABS_PRICE}",
        f"snapshot over {MAX_CLOSE_AGE_MINUTES} minutes old": f"SELECT count(*) FROM {PRICES_TABLE} "
        "WHERE offset_minutes = 0 AND paired AND "
        f"date_diff('second', snapshot_ts, cutoff_ts) > {60 * MAX_CLOSE_AGE_MINUTES}",
        "name not matched to a player": f"SELECT count(*) FROM {PRICES_TABLE} AS p "
        f"JOIN {PLAYERS_TABLE} AS pl USING (game_id, player_name) "
        "WHERE p.offset_minutes = 0 AND p.paired "
        f"AND (pl.player_id IS NULL OR pl.match_method NOT IN ({_in_list(MATCH_METHODS)}))",
        "book main lines kept": f"SELECT count(*) FROM {BOOK_LINES_TABLE}",
        "consensus lines": f"SELECT count(*) FROM {LINES_TABLE}",
        "consensus lines from a fallback snapshot": f"SELECT count(*) FROM {LINES_TABLE} "
        "WHERE n_fallback > 0",
        "consensus lines with a flagged outlier book": f"SELECT count(*) FROM {LINES_TABLE} "
        "WHERE n_outliers > 0",
        "consensus lines for a player who did not play": f"SELECT count(*) FROM {LINES_TABLE} "
        "WHERE outcome = 'void'",
    }
    rows = [{"check": name, "rows": fetch_count(connection, sql)} for name, sql in checks.items()]
    return pd.DataFrame(rows)


def main(argv: list[str] | None = None) -> int:
    """Rebuild the closing prop line tables."""
    argparse.ArgumentParser(description="Build the closing prop lines").parse_args(argv)
    with connect() as connection:
        book_rows, line_rows = build_prop_lines(connection)
    logger.info("%s: %s rows; %s: %s rows", BOOK_LINES_TABLE, book_rows, LINES_TABLE, line_rows)
    return 0


if __name__ == "__main__":
    sys.exit(main())
