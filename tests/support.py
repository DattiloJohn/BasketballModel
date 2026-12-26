"""Shared helpers for the test suite: typed scalar queries and a small synthetic league."""

from __future__ import annotations

import duckdb
import pandas as pd

from src.nba import fetch_game_logs as fgl
from src.warehouse import warehouse


def query_value(connection: duckdb.DuckDBPyConnection, sql: str) -> object:
    """First column of the first row (``None`` for SQL NULL)."""
    row = connection.execute(sql).fetchone()
    assert row is not None, f"query returned no rows: {sql}"
    value: object = row[0]
    return value


def query_int(connection: duckdb.DuckDBPyConnection, sql: str) -> int:
    """First column of the first row as an integer; fails the test if it is NULL."""
    value = query_value(connection, sql)
    assert isinstance(value, int), f"expected an integer, got {value!r}"
    return value


def team_log_row(
    game_id: str,
    team_id: int,
    opponent_id: int,
    separator: str,
    points: int,
    *,
    game_date: str,
    season: int,
    minutes: float = 240.0,
    fga: int = 85,
) -> dict[str, object]:
    """One bronze team-log row; ``separator`` is ``"vs."`` (home) or ``"@"`` (away)."""
    row: dict[str, object] = {column: 10 for column in fgl.stored_columns("team")}
    team, opponent = f"T{team_id % 100}", f"T{opponent_id % 100}"
    row.update(
        season_id=f"2{season}",
        team_id=team_id,
        team_abbreviation=team,
        team_name=f"Team {team}",
        game_id=game_id,
        game_date=game_date,
        matchup=f"{team} {separator} {opponent}",
        wl=None,
        min=minutes,
        pts=points,
        fgm=35,
        fga=fga,
        fg3m=12,
        fg3a=30,
        fta=20,
        ftm=15,
        oreb=10,
        dreb=33,
        tov=13,
        season=season,
        season_type="Regular Season",
    )
    return row


def game_rows(
    game_id: str,
    home: int,
    away: int,
    home_points: int,
    away_points: int,
    *,
    game_date: str,
    season: int = 2024,
) -> list[dict[str, object]]:
    """Both bronze team-log rows of one game, with ``wl`` set from the score."""
    home_row = team_log_row(
        game_id, home, away, "vs.", home_points, game_date=game_date, season=season
    )
    away_row = team_log_row(
        game_id, away, home, "@", away_points, game_date=game_date, season=season, fga=90
    )
    home_row["wl"] = "W" if home_points > away_points else "L"
    away_row["wl"] = "L" if home_points > away_points else "W"
    return [home_row, away_row]


def load_league(
    connection: duckdb.DuckDBPyConnection, games: list[list[dict[str, object]]]
) -> None:
    """Bootstrap ``connection``, load the games into bronze and build silver."""
    warehouse.bootstrap(connection)
    fgl.load_into(connection, "team", pd.DataFrame([row for game in games for row in game]))
    warehouse.build_silver(connection, run_id=1)


def spine_rows(*rows: tuple[int, int, int, float | None, float | None, bool, bool]) -> pd.DataFrame:
    """Rows of (season, home, away, home score, away score, neutral, played)."""
    return pd.DataFrame(
        rows,
        columns=[
            "season", "home_team_id", "away_team_id", "home_score", "away_score",
            "neutral_site", "played",
        ],
    )  # fmt: skip
