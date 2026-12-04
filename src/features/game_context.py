"""Game-level context: home advantage by era, head-to-head, matchups and playoff series state.

Research report rows 20-21, 77-86, 93-94 and 98.

One row per game (played and upcoming); the columns describe the game, not one side, so they enter
``platinum.game_features`` as they are. Every value is known before tip-off: schedule facts
(division, conference, back-to-backs), results on earlier dates (head-to-head, series state, the
league's recent scoring) and earlier seasons (the league's home edge), or products of two lagged
team values (``gold.team_form``, and ``gold.team_style`` when it is built).

``gold.game_context`` columns:

* ``league_home_rate_prior``: home teams' win rate in non-neutral games of the two previous seasons
* ``elo_logit_hfa``: Elo's home log-odds with each season's home advantage set from that rate
  (:func:`home_advantage_points`) instead of the fixed 80 points
* ``league_ortg_30d``: league points per 100 possessions over the previous 30 days
* ``pace_product``, ``oreb_matchup``, ``tov_matchup`` (home minus away product of each side's edge)
* ``h2h_margin_season``, ``h2h_margin_prior``: the home team's mean margin in earlier meetings
  this season / last season, shrunk with :data:`H2H_SHRINK_GAMES` games of 0
* ``revenge_home``, ``revenge_away``: the team lost the previous meeting (this or last season)
* ``division_game``, ``conference_game``, ``both_b2b``
* ``series_game``, ``series_lead`` (home wins minus away wins so far), ``elimination_game``
  (playoffs only; 0 otherwise)

CLI
---
    python -m src.features.game_context    # build gold.game_context
"""

from __future__ import annotations

import argparse
import math
import sys
from typing import Any, Final, NamedTuple

import duckdb
import numpy as np
import pandas as pd
from numpy.typing import NDArray

from src.core.arenas import TEAM_GROUPS
from src.core.config import get_logger
from src.core.frames import records
from src.core.sql_helpers import table_exists
from src.features.team_strength import ELO, elo_ratings
from src.warehouse.warehouse import connect, load_game_spine
from src.warehouse.warehouse_meta import (
    QualityRule,
    TableBuild,
    atomic_build,
    enforce_quality_rules,
    materialize_frame,
)

logger = get_logger(__name__)

SOURCES: Final[tuple[str, ...]] = (
    "src/features/game_context.py",
    "src/features/team_strength.py",
    "src/core/arenas.py",
    "src/warehouse/warehouse.py",
)
BUILDER_COMMAND: Final[str] = "python -m src.features.game_context"
TABLE: Final[str] = "gold.game_context"
H2H_SHRINK_GAMES: Final[float] = 2.0
LEAGUE_WINDOW_DAYS: Final[int] = 30
PRIOR_SEASONS: Final[int] = 2
WINS_TO_ADVANCE: Final[int] = 4
COLUMNS: Final[tuple[str, ...]] = (
    "league_home_rate_prior", "elo_logit_hfa", "league_ortg_30d", "pace_product", "oreb_matchup",
    "tov_matchup", "h2h_margin_season", "h2h_margin_prior", "revenge_home", "revenge_away",
    "division_game", "conference_game", "both_b2b", "series_game", "series_lead",
    "elimination_game", "home_3pt_matchup", "away_3pt_matchup", "paint_matchup",
)  # fmt: skip


def home_advantage_points(home_rate: float) -> float:
    """Elo points that give an even matchup ``home_rate``: ``400 · log10(p / (1 − p))``."""
    return 400.0 * math.log10(home_rate / (1.0 - home_rate))


def league_home_rates(spine: pd.DataFrame) -> dict[int, float]:
    """Each season's prior home-win rate (non-neutral played games of the two previous seasons)."""
    played = spine[spine["played"] & ~spine["neutral_site"].astype(bool)]
    by_season = (
        played.assign(home_win=played["home_score"] > played["away_score"])
        .groupby("season")["home_win"]
        .agg(["sum", "count"])
    )
    rates = {}
    for season in sorted(spine["season"].unique()):
        earlier = by_season.loc[
            [s for s in by_season.index if season - PRIOR_SEASONS <= s < season]
        ]
        rates[int(season)] = (
            float(earlier["sum"].sum() / earlier["count"].sum()) if len(earlier) else np.nan
        )
    return rates


def _meetings(spine: pd.DataFrame) -> pd.DataFrame:
    played = spine[spine["played"]].copy()
    played["pair"] = [
        frozenset(pair) for pair in zip(played["home_team_id"], played["away_team_id"], strict=True)
    ]
    return played


class PairMeetings(NamedTuple):
    """Two teams' played meetings in spine order, as arrays."""

    dates: NDArray[np.datetime64]
    seasons: NDArray[np.int64]
    home_team_ids: NDArray[np.int64]
    home_margins: NDArray[np.float64]
    """Home score minus away score."""
    playoffs: NDArray[np.bool_]


NO_MEETINGS: Final[PairMeetings] = PairMeetings(
    np.array([], dtype="datetime64[ns]"),
    np.array([], dtype=np.int64),
    np.array([], dtype=np.int64),
    np.array([], dtype=np.float64),
    np.array([], dtype=np.bool_),
)


def _pair_arrays(meetings: pd.DataFrame) -> PairMeetings:
    """One pair's rows of :func:`_meetings` as arrays."""
    if "season_type" in meetings:
        playoffs = (meetings["season_type"] == "Playoffs").to_numpy(dtype=np.bool_)
    else:
        playoffs = np.zeros(len(meetings), dtype=np.bool_)
    return PairMeetings(
        pd.to_datetime(meetings["game_date"]).to_numpy(dtype="datetime64[ns]"),
        meetings["season"].to_numpy(dtype=np.int64),
        meetings["home_team_id"].to_numpy(dtype=np.int64),
        (meetings["home_score"].astype(float) - meetings["away_score"].astype(float)).to_numpy(),
        playoffs,
    )


def meetings_by_pair(meetings: pd.DataFrame) -> dict[frozenset[int], PairMeetings]:
    """Every pair's meetings, grouped once (each game then reads only its own pair's)."""
    return {
        pair: _pair_arrays(group)  # type: ignore[misc]  # the group key is the pair
        for pair, group in meetings.groupby("pair", sort=False)
    }


def _of_pair(meetings: pd.DataFrame, home: int, away: int) -> PairMeetings:
    return _pair_arrays(meetings[meetings["pair"] == frozenset((home, away))])


def _before(game: dict[str, Any], pair: PairMeetings) -> NDArray[np.bool_]:
    day = pd.Timestamp(game["game_date"]).to_datetime64()
    earlier: NDArray[np.bool_] = pair.dates < day
    return earlier


def head_to_head(game: dict[str, Any], meetings: pd.DataFrame) -> dict[str, float]:
    """Head-to-head columns for one game from earlier meetings of the two teams."""
    home, away = int(game["home_team_id"]), int(game["away_team_id"])
    return pair_head_to_head(game, _of_pair(meetings, home, away))


def pair_head_to_head(game: dict[str, Any], pair: PairMeetings) -> dict[str, float]:
    """:func:`head_to_head` from the two teams' meetings."""
    home, season = int(game["home_team_id"]), int(game["season"])
    earlier = _before(game, pair)
    seasons = pair.seasons[earlier]
    margin = np.where(pair.home_team_ids[earlier] == home, 1, -1) * pair.home_margins[earlier]
    this_season = margin[seasons == season]
    last_season = margin[seasons == season - 1]
    recent = margin[seasons >= season - 1]
    return {
        "h2h_margin_season": float(this_season.sum() / (len(this_season) + H2H_SHRINK_GAMES)),
        "h2h_margin_prior": float(last_season.sum() / (len(last_season) + H2H_SHRINK_GAMES)),
        "revenge_home": float(len(recent) > 0 and recent[-1] < 0),
        "revenge_away": float(len(recent) > 0 and recent[-1] > 0),
    }


def series_state(game: dict[str, Any], meetings: pd.DataFrame) -> dict[str, float]:
    """Playoff series columns (0 outside the playoffs)."""
    home, away = int(game["home_team_id"]), int(game["away_team_id"])
    if game["season_type"] != "Playoffs":
        return pair_series_state(game, NO_MEETINGS)
    return pair_series_state(game, _of_pair(meetings, home, away))


def pair_series_state(game: dict[str, Any], pair: PairMeetings) -> dict[str, float]:
    """:func:`series_state` from the two teams' meetings."""
    if game["season_type"] != "Playoffs":
        return {"series_game": 0.0, "series_lead": 0.0, "elimination_game": 0.0}
    home = int(game["home_team_id"])
    earlier = _before(game, pair) & pair.playoffs & (pair.seasons == int(game["season"]))
    hosted = pair.home_team_ids[earlier] == home
    margins = pair.home_margins[earlier]
    home_wins = int((hosted & (margins > 0)).sum() + (~hosted & (margins < 0)).sum())
    games = int(earlier.sum())
    away_wins = games - home_wins
    return {
        "series_game": float(games + 1),
        "series_lead": float(home_wins - away_wins),
        "elimination_game": float(max(home_wins, away_wins) == WINS_TO_ADVANCE - 1),
    }


def league_scoring(spine: pd.DataFrame, form: pd.DataFrame) -> pd.Series[float]:
    """League points per 100 possessions over each game's previous 30 days."""
    daily = form.groupby("game_date").agg(points=("pts", "sum"), poss=("poss", "sum")).sort_index()
    dates = pd.to_datetime(daily.index).to_numpy(dtype="datetime64[ns]")
    cum_points = np.concatenate([[0.0], np.cumsum(daily["points"].to_numpy())])
    cum_poss = np.concatenate([[0.0], np.cumsum(daily["poss"].to_numpy())])
    values = []
    window = np.timedelta64(LEAGUE_WINDOW_DAYS, "D")
    for day in pd.to_datetime(spine["game_date"]).to_numpy(dtype="datetime64[ns]"):
        end = int(np.searchsorted(dates, day, side="left"))
        start = int(np.searchsorted(dates, day - window, side="left"))
        poss = cum_poss[end] - cum_poss[start]
        values.append(100 * (cum_points[end] - cum_points[start]) / poss if poss else np.nan)
    return pd.Series(values, index=spine.index)


FORM_SQL: Final[str] = """
    SELECT f.game_id, f.team_id, f.pace, f.orb_pct, f.drb_pct, f.tov_pct, f.opp_tov_pct,
           f.back_to_back
    FROM gold.team_form AS f
"""
STYLE_SQL: Final[str] = """
    SELECT f.*, st.pct_fga_3pt, st.opp_fg3_pct, st.pct_pts_paint, st.opp_pts_paint
    FROM ({form}) AS f
    LEFT JOIN gold.team_style AS st USING (game_id, team_id)
"""
"""The form columns plus ``gold.team_style``'s, when that table is built."""
POSSESSIONS_SQL: Final[str] = """
    SELECT game_date, CAST(points_scored AS DOUBLE) AS pts,
           (fga - oreb + tov + 0.44 * fta + opp_fga - opp_oreb + opp_tov + 0.44 * opp_fta) / 2.0 AS poss
    FROM silver.team_game
"""


def style_matchups(game: dict[str, Any]) -> dict[str, float]:
    """Three-point and paint matchups from ``gold.team_style`` (NaN when it is not built).

    ``home_3pt_matchup``: the home team's three-point attempt rate times the three-point
    percentage the away team allows (``away_3pt_matchup`` the reverse); ``paint_matchup``: home
    paint share × away paint points allowed, minus the reverse.
    """

    def get(key: str) -> float:
        value = game.get(key)
        return float(value) if value is not None and not pd.isna(value) else np.nan

    return {
        "home_3pt_matchup": get("h_pct_fga_3pt") * get("a_opp_fg3_pct"),
        "away_3pt_matchup": get("a_pct_fga_3pt") * get("h_opp_fg3_pct"),
        "paint_matchup": get("h_pct_pts_paint") * get("a_opp_pts_paint")
        - get("a_pct_pts_paint") * get("h_opp_pts_paint"),
    }


def game_context_frame(
    spine: pd.DataFrame, form: pd.DataFrame, possessions: pd.DataFrame
) -> pd.DataFrame:
    """``gold.game_context`` rows for every game of the spine (in spine order)."""
    rates = league_home_rates(spine)
    advantage = {
        season: home_advantage_points(rate) for season, rate in rates.items() if not np.isnan(rate)
    }
    elo = elo_ratings(spine, ELO, advantage)
    form = form.assign(back_to_back=form["back_to_back"].fillna(0))  # a team's first game: no b2b
    home = form.add_prefix("h_").rename(
        columns={"h_game_id": "game_id", "h_team_id": "home_team_id"}
    )
    away = form.add_prefix("a_").rename(
        columns={"a_game_id": "game_id", "a_team_id": "away_team_id"}
    )
    games = spine.merge(home, on=["game_id", "home_team_id"], how="left").merge(
        away, on=["game_id", "away_team_id"], how="left"
    )
    by_pair = meetings_by_pair(_meetings(spine))
    rows: list[dict[str, Any]] = []
    for game in records(games):
        pair = by_pair.get(
            frozenset((int(game["home_team_id"]), int(game["away_team_id"]))), NO_MEETINGS
        )
        home_group, away_group = (
            TEAM_GROUPS[int(game["home_team_id"])],
            TEAM_GROUPS[int(game["away_team_id"])],
        )
        rows.append(
            {
                "game_id": game["game_id"],
                "league_home_rate_prior": rates[int(game["season"])],
                "pace_product": game["h_pace"] * game["a_pace"] / 100.0,
                "oreb_matchup": game["h_orb_pct"] * (1 - game["a_drb_pct"])
                - game["a_orb_pct"] * (1 - game["h_drb_pct"]),
                "tov_matchup": game["h_opp_tov_pct"] * game["a_tov_pct"]
                - game["a_opp_tov_pct"] * game["h_tov_pct"],
                "division_game": float(home_group.division == away_group.division),
                "conference_game": float(home_group.conference == away_group.conference),
                "both_b2b": float(game["h_back_to_back"] == 1 and game["a_back_to_back"] == 1),
                **pair_head_to_head(game, pair),
                **pair_series_state(game, pair),
                **style_matchups(game),
            }
        )
    frame = pd.DataFrame(rows)
    probability = elo["elo_prob_home"].to_numpy()
    frame["elo_logit_hfa"] = np.log(probability / (1 - probability))
    frame["league_ortg_30d"] = league_scoring(spine, possessions).to_numpy()
    return frame[["game_id", *COLUMNS]]


@atomic_build
def build_game_context(connection: duckdb.DuckDBPyConnection) -> int:
    """Create ``gold.game_context``, record it and run its quality gates."""
    spine = load_game_spine(connection)
    has_style = table_exists(connection, "gold", "team_style")
    form_sql = STYLE_SQL.format(form=FORM_SQL) if has_style else FORM_SQL
    frame = game_context_frame(
        spine, connection.execute(form_sql).df(), connection.execute(POSSESSIONS_SQL).df()
    )
    has_upcoming = bool((~spine["played"]).any())
    build = TableBuild(
        table=TABLE,
        layer="gold",
        sources=SOURCES,
        depends_on=(
            "silver.games",
            "gold.team_form",
            *(("gold.team_style",) if has_style else ()),
            *(("silver.upcoming_games",) if has_upcoming else ()),
        ),
        builder=BUILDER_COMMAND,
    )
    rows = materialize_frame(connection, build, frame)
    enforce_quality_rules(connection, TABLE, quality_rules(frame, len(spine)))
    return rows


def quality_rules(frame: pd.DataFrame, games: int) -> list[QualityRule]:
    """One row per game, Elo present, series state only in the playoffs and within bounds."""
    return [
        QualityRule(
            check_name="one_row_per_game",
            passed=len(frame) == games and frame["game_id"].is_unique,
            detail=f"{len(frame)} rows for {games} games",
        ),
        QualityRule(
            check_name="elo_present",
            passed=bool(frame["elo_logit_hfa"].notna().all()),
            detail=f"{int(frame['elo_logit_hfa'].isna().sum())} missing",
        ),
        QualityRule(
            check_name="series_in_bounds",
            passed=bool(
                frame["series_game"].between(0, 7).all() and frame["series_lead"].abs().le(3).all()
            ),
            detail=f"series_game ≤ {frame['series_game'].max()}, |lead| ≤ {frame['series_lead'].abs().max()}",
        ),
    ]


def main(argv: list[str] | None = None) -> int:
    """Build ``gold.game_context``."""
    argparse.ArgumentParser(description="Build gold.game_context").parse_args(argv)
    with connect() as connection:
        rows = build_game_context(connection)
    print(f"{TABLE}: {rows:,} games")
    return 0


if __name__ == "__main__":
    sys.exit(main())
