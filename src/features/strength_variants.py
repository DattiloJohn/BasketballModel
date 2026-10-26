"""Strength variants, form, luck and home/road splits entering each game.

Research report rows 22-36, 95-97 and 100.

One row per team per game (played and upcoming). Every value comes from the team's played games
on earlier dates (a team plays at most once a day), so a row never sees its own game. Season
values reset each season; the Marcel prior looks at the three previous seasons.

Ratings are per 100 possessions (the possessions of ``gold.team_form``: the average of both teams'
estimates). Opponent adjustments use every opponent's rating *as of this game's date*, not its
final rating, so no later result enters.

``gold.team_strength_variants`` columns:

* strength: ``elo_change_10`` (pre-game Elo minus pre-game Elo 10 games earlier this season),
  ``marcel_net_rating`` (previous three seasons' net ratings weighted 5/4/3 by games, regressed
  with :data:`MARCEL_REGRESSION_GAMES`), ``blended_net_rating`` (season net rating and the Marcel
  prior, the prior worth :data:`BLEND_GAMES` games), ``srs`` / ``srs_off`` / ``srs_def``
  (net, offensive and defensive rating adjusted by the opponents faced so far), ``sos_elo``
  (mean pre-game Elo of the opponents faced so far)
* form and luck: ``net_rating_r5``, ``net_rating_r20``, ``streak`` (signed), ``margin_sd``,
  ``close_game_win_pct`` (games decided by 5 or fewer), ``pythag_luck`` (win % minus the
  Pythagorean win % with exponent 14), ``net_rating_trend`` (last 5 minus season),
  ``blowout_win_share`` (wins by 15+ over games)
* splits: ``venue_split_net_rating`` (the season's home-only net rating for a home game, road-only
  for a road game), ``home_road_gap`` (home-only minus road-only), ``last_margin``

CLI
---
    python -m src.features.strength_variants    # build gold.team_strength_variants
"""

from __future__ import annotations

import argparse
import sys
from typing import Final

import duckdb
import numpy as np
import pandas as pd
from numpy.typing import NDArray

from src.core.config import get_logger
from src.core.frames import records
from src.warehouse.warehouse import connect, load_game_spine
from src.warehouse.warehouse_meta import (
    QualityRule,
    TableBuild,
    enforce_quality_rules,
    materialize_table,
)

logger = get_logger(__name__)

SOURCES: Final[tuple[str, ...]] = (
    "src/features/strength_variants.py",
    "src/warehouse/warehouse.py",
)
BUILDER_COMMAND: Final[str] = "python -m src.features.strength_variants"
TABLE: Final[str] = "gold.team_strength_variants"

MARCEL_WEIGHTS: Final[tuple[float, ...]] = (5.0, 4.0, 3.0)
MARCEL_REGRESSION_GAMES: Final[float] = 150.0
"""Weighted games of 0 net rating added to the Marcel prior (about 30 games at weight 5)."""
BLEND_GAMES: Final[float] = 20.0
"""Games the Marcel prior counts for in ``blended_net_rating``."""
CLOSE_GAME_MARGIN: Final[int] = 5
BLOWOUT_MARGIN: Final[int] = 15
PYTHAGOREAN_EXPONENT: Final[float] = 14.0
ELO_LOOKBACK_GAMES: Final[int] = 10
"""All of these are fixed in advance (common published values), not tuned."""

COLUMNS: Final[tuple[str, ...]] = (
    "elo_change_10", "marcel_net_rating", "blended_net_rating", "srs", "srs_off", "srs_def",
    "sos_elo", "net_rating_r5", "net_rating_r20", "streak", "margin_sd", "close_game_win_pct",
    "pythag_luck", "net_rating_trend", "blowout_win_share", "venue_split_net_rating",
    "home_road_gap", "last_margin",
)  # fmt: skip

TEAM_GAMES_SQL: Final[str] = """
    SELECT tg.game_id, tg.team_id, tg.opponent_id, tg.game_date, tg.season, tg.venue,
           CAST(tg.points_scored AS DOUBLE) AS pts, CAST(tg.points_allowed AS DOUBLE) AS opp_pts,
           (tg.fga - tg.oreb + tg.tov + 0.44 * tg.fta
            + tg.opp_fga - tg.opp_oreb + tg.opp_tov + 0.44 * tg.opp_fta) / 2.0 AS poss
    FROM silver.team_game AS tg
"""


def _rating(points: float, possessions: float) -> float:
    return 100.0 * points / possessions if possessions else float("nan")


class TeamHistory:
    """One team's played games of one season, in date order, for as-of lookups."""

    def __init__(self, played: pd.DataFrame) -> None:
        """Store the cumulative sums of the team's played games."""
        self.dates: NDArray[np.datetime64] = played["game_date"].to_numpy(dtype="datetime64[D]")
        self.pts = played["pts"].to_numpy(dtype=float)
        self.opp = played["opp_pts"].to_numpy(dtype=float)
        self.poss = played["poss"].to_numpy(dtype=float)
        self.venue = played["venue"].to_numpy()
        self.opponents = played["opponent_id"].to_numpy()
        self.opponent_elo = played["opponent_elo"].to_numpy(dtype=float)
        self.cum_pts = np.concatenate([[0.0], np.cumsum(self.pts)])
        self.cum_opp = np.concatenate([[0.0], np.cumsum(self.opp)])
        self.cum_poss = np.concatenate([[0.0], np.cumsum(self.poss)])

    def before(self, day: np.datetime64) -> int:
        """How many played games came on earlier dates."""
        return int(np.searchsorted(self.dates, day, side="left"))

    def ratings(self, count: int) -> tuple[float, float, float]:
        """Offensive, defensive and net rating over the first ``count`` games."""
        off = _rating(self.cum_pts[count], self.cum_poss[count])
        de = _rating(self.cum_opp[count], self.cum_poss[count])
        return off, de, off - de


def _window_net(history: TeamHistory, count: int, games: int) -> float:
    start = max(0, count - games)
    possessions = history.cum_poss[count] - history.cum_poss[start]
    margin = (history.cum_pts[count] - history.cum_pts[start]) - (
        history.cum_opp[count] - history.cum_opp[start]
    )
    return _rating(margin, possessions) if count else float("nan")


def _streak(margins: NDArray[np.float64]) -> float:
    if not len(margins):
        return 0.0
    sign = np.sign(margins[-1])
    run = 0
    for margin in margins[::-1]:
        if np.sign(margin) != sign:
            break
        run += 1
    return float(sign * run)


def form_values(history: TeamHistory, count: int, venue: str) -> dict[str, float]:
    """Form, luck and split columns from the first ``count`` played games of the season."""
    margins = history.pts[:count] - history.opp[:count]
    season_net = history.ratings(count)[2] if count else float("nan")
    pts, opp = history.cum_pts[count], history.cum_opp[count]
    pythag = (
        pts**PYTHAGOREAN_EXPONENT / (pts**PYTHAGOREAN_EXPONENT + opp**PYTHAGOREAN_EXPONENT)
        if count
        else float("nan")
    )
    close = np.abs(margins) <= CLOSE_GAME_MARGIN
    home = history.venue[:count] == "home"
    road = history.venue[:count] == "away"

    def split_net(mask: NDArray[np.bool_]) -> float:
        possessions = history.poss[:count][mask].sum()
        return _rating(margins[mask].sum(), possessions) if mask.any() else float("nan")

    home_net, road_net = split_net(home), split_net(road)
    return {
        "net_rating_r5": _window_net(history, count, 5),
        "net_rating_r20": _window_net(history, count, 20),
        "streak": _streak(margins),
        "margin_sd": float(np.std(margins, ddof=1)) if count > 1 else float("nan"),
        "close_game_win_pct": float((margins[close] > 0).mean()) if close.any() else float("nan"),
        "pythag_luck": float((margins > 0).mean() - pythag) if count else float("nan"),
        "net_rating_trend": _window_net(history, count, 5) - season_net,
        "blowout_win_share": float((margins >= BLOWOUT_MARGIN).mean()) if count else float("nan"),
        "venue_split_net_rating": home_net
        if venue == "home"
        else road_net
        if venue == "away"
        else float("nan"),
        "home_road_gap": home_net - road_net,
        "last_margin": float(margins[-1]) if count else float("nan"),
    }


def marcel_priors(team_games: pd.DataFrame, pairs: pd.DataFrame) -> dict[tuple[int, int], float]:
    """Each (team, season) of ``pairs``'s Marcel prior net rating from the three seasons before it.

    ``pairs`` lists every team-season to rate, so a season with no game played yet (its schedule
    loaded before opening night) still gets its prior.
    """
    played = team_games.dropna(subset=["pts"])
    totals = played.groupby(["team_id", "season"]).agg(
        margin=("pts", "sum"),
        allowed=("opp_pts", "sum"),
        poss=("poss", "sum"),
        games=("pts", "size"),
    )
    totals["net"] = 100 * (totals["margin"] - totals["allowed"]) / totals["poss"]
    seasons = {
        (int(row["team_id"]), int(row["season"])): (float(row["games"]), float(row["net"]))
        for row in records(totals.reset_index())
    }
    priors: dict[tuple[int, int], float] = {}
    for pair in records(pairs[["team_id", "season"]].drop_duplicates()):
        team, season = int(pair["team_id"]), int(pair["season"])
        weighted, weights = 0.0, MARCEL_REGRESSION_GAMES
        for back, weight in enumerate(MARCEL_WEIGHTS, start=1):
            earlier = seasons.get((team, season - back))
            if earlier is not None:
                games, net = earlier
                weighted += weight * games * net
                weights += weight * games
        priors[(team, season)] = weighted / weights
    return priors


def _league_as_of(
    played: pd.DataFrame,
) -> dict[int, tuple[NDArray[np.datetime64], NDArray[np.float64]]]:
    """Per season: game dates and the league offensive rating over all games before each date."""
    out = {}
    for season in sorted(played["season"].unique()):
        group = played[played["season"] == season]
        daily = group.groupby("game_date")[["pts", "poss"]].sum().sort_index()
        dates = daily.index.to_numpy(dtype="datetime64[D]")
        cum_pts = np.concatenate([[0.0], np.cumsum(daily["pts"].to_numpy())])
        cum_poss = np.concatenate([[0.0], np.cumsum(daily["poss"].to_numpy())])
        with np.errstate(invalid="ignore", divide="ignore"):
            ortg = 100 * cum_pts / cum_poss
        out[int(season)] = (dates, ortg)
    return out


def strength_variants_frame(
    team_games: pd.DataFrame, elo: pd.DataFrame, spine: pd.DataFrame
) -> pd.DataFrame:
    """``gold.team_strength_variants`` rows.

    Args:
        team_games: :data:`TEAM_GAMES_SQL` (played team-games).
        elo: ``gold.team_strength`` (pre-game Elo per game).
        spine: The game spine (played and upcoming), from :func:`load_game_spine`.
    """
    elo_long = pd.concat(
        [
            elo.merge(spine[["game_id", "home_team_id"]], on="game_id").rename(
                columns={"home_team_id": "team_id", "home_elo_pre": "elo"}
            )[["game_id", "team_id", "elo"]],
            elo.merge(spine[["game_id", "away_team_id"]], on="game_id").rename(
                columns={"away_team_id": "team_id", "away_elo_pre": "elo"}
            )[["game_id", "team_id", "elo"]],
        ]
    )
    played = team_games.copy()
    played["game_date"] = pd.to_datetime(played["game_date"])
    played = played.merge(
        elo_long.rename(columns={"team_id": "opponent_id", "elo": "opponent_elo"}),
        on=["game_id", "opponent_id"],
        how="left",
    ).sort_values(["team_id", "game_date"])
    histories = {
        (int(team), int(season)): TeamHistory(group)
        for (team, season), group in played.groupby(["team_id", "season"])
    }
    league = _league_as_of(played)

    targets = pd.concat(
        [
            spine.assign(
                team_id=spine["home_team_id"],
                venue=np.where(spine["neutral_site"], "neutral", "home"),
            ),
            spine.assign(
                team_id=spine["away_team_id"],
                venue=np.where(spine["neutral_site"], "neutral", "away"),
            ),
        ],
        ignore_index=True,
    )[["game_id", "team_id", "game_date", "season", "venue"]]
    targets["game_date"] = pd.to_datetime(targets["game_date"])
    targets = targets.merge(elo_long, on=["game_id", "team_id"], how="left")
    priors = marcel_priors(team_games, targets)
    empty = TeamHistory(played.iloc[0:0])

    rows: list[dict[str, object]] = []
    elo_by_team: dict[tuple[int, int], list[float]] = {}
    for row in records(targets.sort_values(["team_id", "game_date", "game_id"])):
        team, season = int(row["team_id"]), int(row["season"])
        day = np.datetime64(row["game_date"].date(), "D")
        history = histories.get((team, season), empty)
        count = history.before(day)
        off, de, net = history.ratings(count) if count else (np.nan, np.nan, np.nan)
        prior = priors[(team, season)]

        # opponents faced so far, rated as of today
        opponent_net, opponent_off, opponent_def = [], [], []
        for opponent in history.opponents[:count]:
            other = histories.get((int(opponent), season), empty)
            seen = other.before(day)
            if seen:
                o_off, o_def, o_net = other.ratings(seen)
                opponent_net.append(o_net)
                opponent_off.append(o_off)
                opponent_def.append(o_def)
        dates, ortg = league.get(season, (np.array([], dtype="datetime64[D]"), np.array([np.nan])))
        league_ortg = float(ortg[int(np.searchsorted(dates, day, side="left"))])

        team_elos = elo_by_team.setdefault((team, season), [])
        team_elos.append(float(row["elo"]))
        lookback = team_elos[max(0, len(team_elos) - 1 - ELO_LOOKBACK_GAMES)]
        record = {
            "game_id": row["game_id"],
            "team_id": team,
            "game_date": row["game_date"].date(),
            "season": season,
            "elo_change_10": float(row["elo"]) - lookback,
            "marcel_net_rating": prior,
            "blended_net_rating": (count * net + BLEND_GAMES * prior) / (count + BLEND_GAMES)
            if count
            else prior,
            "srs": net + float(np.mean(opponent_net)) if opponent_net else np.nan,
            "srs_off": off - (float(np.mean(opponent_def)) - league_ortg)
            if opponent_def
            else np.nan,
            "srs_def": de - (float(np.mean(opponent_off)) - league_ortg)
            if opponent_off
            else np.nan,
            "sos_elo": float(np.nanmean(history.opponent_elo[:count])) if count else np.nan,
        }
        record.update(form_values(history, count, str(row["venue"])))
        rows.append(record)
    frame = pd.DataFrame(rows)
    return frame[["game_id", "team_id", "game_date", "season", *COLUMNS]]


def build_strength_variants(connection: duckdb.DuckDBPyConnection) -> int:
    """Create ``gold.team_strength_variants``, record it and run its quality gates."""
    spine = load_game_spine(connection)
    frame = strength_variants_frame(
        connection.execute(TEAM_GAMES_SQL).df(),
        connection.execute("SELECT * FROM gold.team_strength").df(),
        spine,
    )
    has_upcoming = bool((~spine["played"]).any())
    build = TableBuild(
        table=TABLE,
        layer="gold",
        sources=SOURCES,
        depends_on=(
            "silver.team_game",
            "gold.team_strength",
            *(("silver.upcoming_games",) if has_upcoming else ()),
        ),
        builder=BUILDER_COMMAND,
    )
    connection.register("_strength_variants", frame)
    try:
        rows = materialize_table(connection, build, "SELECT * FROM _strength_variants")
    finally:
        connection.unregister("_strength_variants")
    enforce_quality_rules(connection, TABLE, quality_rules(frame, len(spine)))
    return rows


def quality_rules(frame: pd.DataFrame, games: int) -> list[QualityRule]:
    """Two rows per game, Marcel always present, ratings in a plausible range."""
    srs = frame["srs"].dropna()
    return [
        QualityRule(
            check_name="two_rows_per_game",
            passed=len(frame) == 2 * games,
            detail=f"{len(frame)} rows for {games} games",
        ),
        QualityRule(
            check_name="marcel_always_present",
            passed=bool(frame["marcel_net_rating"].notna().all()),
            detail=f"{int(frame['marcel_net_rating'].isna().sum())} missing",
        ),
        QualityRule(
            check_name="srs_in_range",
            passed=bool(srs.between(-60, 60).all()),
            detail=f"srs in [{srs.min():.1f}, {srs.max():.1f}]",
        ),
    ]


def main(argv: list[str] | None = None) -> int:
    """Build ``gold.team_strength_variants``."""
    argparse.ArgumentParser(description="Build gold.team_strength_variants").parse_args(argv)
    with connect() as connection:
        rows = build_strength_variants(connection)
    print(f"{TABLE}: {rows:,} team-games")
    return 0


if __name__ == "__main__":
    sys.exit(main())
