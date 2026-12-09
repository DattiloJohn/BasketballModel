"""Team strength from the play-by-play: garbage time, shot quality and tonight's lineups.

Three families from ``silver.stints`` and the shots of ``bronze.nba_pbp`` (200-ideas 61, 63,
65), settings registered 2026-12-04 before any was scored. Every column of a game reads only
earlier games:

* **Garbage-time-filtered net rating** (idea 61): ``team_form``'s ``net_rating_shrunk`` and
  ``net_rating_r10`` (same season, :data:`~src.features.team_form.SHRINK_POSSESSIONS` of
  league-average possessions, the last 10 games) without the stints played once the game was
  decided (:func:`~src.research.stint_ratings.garbage_time`): ``garbage_net_shrunk``,
  ``garbage_net_r10``.
* **Expected eFG%** (idea 63): the shot profile a team takes (``xefg_off``) and allows
  (``xefg_def``) this season, priced at the league's eFG% per zone. Zones as in
  :func:`~src.research.game_detail_features.shot_zone`; the league's zone values and shares come
  from the :data:`LEAGUE_WINDOW_DAYS` days before the season's first game, and
  :data:`PRIOR_ATTEMPTS` attempts at the league's shares are added to each team's season.
* **Lineups tonight** (idea 65): net rating per 100 over the team's stints of the
  :data:`LINEUP_WINDOW_DAYS` days before the game that used none of tonight's missing rotation
  players (the availability table's rotation: who appeared, for played games), shrunk toward the
  team's net rating over all those stints with
  :data:`~src.research.stint_ratings.ON_OFF_SHRINK` possessions: ``lineup_avail_net``, and its
  gap to that overall net rating, ``lineup_avail_gap`` (0 when nobody is missing).

``gold.team_pbp_strength``: one row per team-game, played and upcoming.

CLI
---
    python -m src.features.pbp_strength    # build gold.team_pbp_strength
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
from src.core.sql_helpers import table_exists
from src.features import team_rapm
from src.features.player_availability import rotation_rows_sql
from src.features.team_form import RECENT_GAMES, SHRINK_POSSESSIONS
from src.research.game_detail_features import ZONES, shot_zone
from src.research.stint_ratings import ON_OFF_SHRINK, SLOTS, garbage_time, team_view
from src.warehouse.warehouse import connect, game_spine_sql
from src.warehouse.warehouse_meta import (
    QualityRule,
    TableBuild,
    atomic_build,
    enforce_quality_rules,
    materialize_frame,
)

logger = get_logger(__name__)

TABLE: Final[str] = "gold.team_pbp_strength"
SOURCES: Final[tuple[str, ...]] = (
    "src/features/pbp_strength.py",
    "src/research/stint_ratings.py",
    "src/research/game_detail_features.py",
    "src/features/player_availability.py",
    "src/features/team_rapm.py",
    "src/features/team_form.py",
    "src/warehouse/warehouse.py",
)
BUILDER_COMMAND: Final[str] = "python -m src.features.pbp_strength"
COLUMNS: Final[tuple[str, ...]] = (
    "garbage_net_shrunk", "garbage_net_r10", "xefg_off", "xefg_def", "lineup_avail_net",
    "lineup_avail_gap",
)  # fmt: skip
LEAGUE_WINDOW_DAYS: Final[int] = 1095
"""Days before a season's first game that set the league's zone values and shares."""
PRIOR_ATTEMPTS: Final[float] = 300.0
"""League-share attempts added to each team's season shot profile (about three games)."""
LINEUP_WINDOW_DAYS: Final[int] = 365
"""Days of a team's stints behind the lineups-tonight rating."""
SHOTS_SQL: Final[str] = """
    SELECT p.game_id, g.game_date, g.season, p.team_id,
           CASE WHEN p.team_id = g.home_team_id THEN g.away_team_id ELSE g.home_team_id END
               AS defence_id,
           p.shot_value, p.shot_made, p.shot_distance, p.x, p.y
    FROM bronze.nba_pbp AS p JOIN silver.games AS g USING (game_id)
    WHERE p.is_field_goal = 1 AND p.team_id IN (g.home_team_id, g.away_team_id)
    ORDER BY g.game_date, p.game_id, p.seq
"""
KEYS: Final[list[str]] = ["game_id", "team_id"]


# ---------------------------------------------------------------- 61: garbage time
def game_totals(stints: pd.DataFrame) -> pd.DataFrame:
    """Per team-game: points for and against and possessions outside garbage time."""
    flagged = stints.assign(garbage=garbage_time(stints).to_numpy())
    view = team_view(flagged).merge(
        flagged[["game_id", "stint", "garbage"]], on=["game_id", "stint"], how="left"
    )
    kept = view[~view["garbage"].astype(bool)].assign(
        diff=lambda v: v["pts_for"] - v["pts_against"],
        poss=lambda v: (v["poss_for"] + v["poss_against"]) / 2,
    )
    totals: pd.DataFrame = kept.groupby(KEYS, as_index=False)[["diff", "poss"]].sum()
    return totals


def garbage_net(team_games: pd.DataFrame, totals: pd.DataFrame) -> pd.DataFrame:
    """``garbage_net_shrunk`` and ``garbage_net_r10`` from earlier games of the same season."""
    rows = team_games.merge(totals, on=KEYS, how="left").fillna({"diff": 0.0, "poss": 0.0})
    rows = rows.sort_values(["team_id", "game_date", "game_id"], kind="stable")
    grouped = rows.groupby(["team_id", "season"])
    before = {c: grouped[c].cumsum() - rows[c] for c in ("diff", "poss")}
    recent = {
        c: grouped[c].transform(lambda s: s.shift(1).rolling(RECENT_GAMES, min_periods=1).sum())
        for c in ("diff", "poss")
    }
    rows["garbage_net_shrunk"] = 100.0 * before["diff"] / (before["poss"] + SHRINK_POSSESSIONS)
    rows["garbage_net_r10"] = 100.0 * recent["diff"] / recent["poss"].replace(0.0, np.nan)
    return rows[[*KEYS, "garbage_net_shrunk", "garbage_net_r10"]]


# ---------------------------------------------------------------- 63: shot quality
def zone_counts(shots: pd.DataFrame, side: str) -> pd.DataFrame:
    """Attempts and makes per zone per game for ``side`` (``team_id`` or ``defence_id``)."""
    zoned = shots.assign(zone=shot_zone(shots).to_numpy())
    attempts = zoned.pivot_table(index=["game_id", side], columns="zone", values="shot_made",
                                 aggfunc="size", fill_value=0)  # fmt: skip
    makes = zoned.pivot_table(index=["game_id", side], columns="zone", values="shot_made",
                              aggfunc="sum", fill_value=0)  # fmt: skip
    out = pd.concat(
        [attempts.reindex(columns=list(ZONES), fill_value=0).add_suffix("_fga"),
         makes.reindex(columns=list(ZONES), fill_value=0).add_suffix("_fgm")], axis=1,
    )  # fmt: skip
    return out.reset_index().rename(columns={side: "team_id"})


def league_zones(counts: pd.DataFrame) -> tuple[pd.Series[float], pd.Series[float]]:
    """The league's eFG% per zone and share of attempts per zone in ``counts``."""
    attempts = pd.Series({z: float(counts[f"{z}_fga"].sum()) for z in ZONES})
    makes = pd.Series({z: float(counts[f"{z}_fgm"].sum()) for z in ZONES})
    weight = pd.Series({z: 1.5 if z.endswith("three") else 1.0 for z in ZONES})
    values: pd.Series[float] = weight * makes / attempts.clip(lower=1.0)
    shares: pd.Series[float] = attempts / attempts.sum()
    return values, shares


def expected_efg(
    team_games: pd.DataFrame, counts: pd.DataFrame, dates: pd.Series[pd.Timestamp], name: str
) -> pd.DataFrame:
    """``name``: each team-game's season-to-date expected eFG% (earlier games only)."""
    fga = [f"{z}_fga" for z in ZONES]
    rows = team_games.merge(counts[[*KEYS, *fga]], on=KEYS, how="left").fillna(
        dict.fromkeys(fga, 0)
    )
    rows = rows.sort_values(["team_id", "game_date", "game_id"], kind="stable")
    before = rows.groupby(["team_id", "season"])[fga].cumsum() - rows[fga]
    dated = counts.assign(game_date=counts["game_id"].map(dates))
    starts = pd.to_datetime(team_games["game_date"]).groupby(team_games["season"]).min()
    values_by_season, shares_by_season = {}, {}
    for season, start in starts.items():
        window = dated[(dated["game_date"] >= start - pd.Timedelta(days=LEAGUE_WINDOW_DAYS))
                       & (dated["game_date"] < start)]  # fmt: skip
        if len(window):
            values_by_season[season], shares_by_season[season] = league_zones(window)
    values = pd.DataFrame(values_by_season).T.reindex(rows["season"]).to_numpy()
    shares = pd.DataFrame(shares_by_season).T.reindex(rows["season"]).to_numpy()
    profile = (before.to_numpy() + PRIOR_ATTEMPTS * shares) / (
        before.to_numpy().sum(axis=1, keepdims=True) + PRIOR_ATTEMPTS
    )
    rows[name] = np.where(np.isnan(values).any(axis=1), np.nan, np.nansum(profile * values, axis=1))
    return rows[[*KEYS, name]]


# ---------------------------------------------------------------- 65: lineups tonight
def _net(diff: NDArray[np.float64], poss: NDArray[np.float64]) -> tuple[float, float]:
    total = float(poss.sum())
    return (100.0 * float(diff.sum()) / total if total > 0 else 0.0), total


def lineup_ratings(
    team_games: pd.DataFrame, view: pd.DataFrame, missing: pd.DataFrame
) -> pd.DataFrame:
    """``lineup_avail_net`` and ``lineup_avail_gap`` per team-game (earlier stints only).

    ``view``: :func:`team_view` of reconciled stints with ``game_date``; ``missing``: the
    rotation rows of players not available tonight (``game_id``, ``team_id``, ``player_id``).
    """
    absent = missing.groupby(KEYS)["player_id"].apply(lambda s: s.to_numpy()).to_dict()
    out = []
    for team, games in team_games.groupby("team_id"):
        part = view[view["team_id"] == team].sort_values("game_date", kind="stable")
        dates = pd.to_datetime(part["game_date"]).to_numpy()
        fives = part[[f"p{s}" for s in SLOTS]].to_numpy()
        diff = (part["pts_for"] - part["pts_against"]).to_numpy(dtype=float)
        poss = ((part["poss_for"] + part["poss_against"]) / 2).to_numpy(dtype=float)
        for game_id, date in zip(games["game_id"], pd.to_datetime(games["game_date"]), strict=True):
            start = np.searchsorted(
                dates, (date - pd.Timedelta(days=LINEUP_WINDOW_DAYS)).to_datetime64()
            )
            end = np.searchsorted(dates, date.to_datetime64())
            if end <= start:
                out.append((game_id, team, np.nan, np.nan))
                continue
            overall, _ = _net(diff[start:end], poss[start:end])
            gone = absent.get((game_id, team))
            if gone is None or len(gone) == 0:
                out.append((game_id, team, overall, 0.0))
                continue
            ok = ~np.isin(fives[start:end], gone).any(axis=1)
            net, used = _net(diff[start:end][ok], poss[start:end][ok])
            shrunk = (net * used + overall * ON_OFF_SHRINK) / (used + ON_OFF_SHRINK)
            out.append((game_id, team, shrunk, shrunk - overall))
    return pd.DataFrame(out, columns=[*KEYS, "lineup_avail_net", "lineup_avail_gap"])


def pbp_strength_frame(
    team_games: pd.DataFrame,
    stints: pd.DataFrame,
    shots: pd.DataFrame,
    rotation: pd.DataFrame,
) -> pd.DataFrame:
    """One row per team-game with :data:`COLUMNS`."""
    shot_dates = pd.to_datetime(shots.drop_duplicates("game_id").set_index("game_id")["game_date"])
    view = team_view(stints)
    missing = rotation.loc[~rotation["available"].astype(bool), [*KEYS, "player_id"]]
    parts = [
        garbage_net(team_games, game_totals(stints)),
        expected_efg(team_games, zone_counts(shots, "team_id"), shot_dates, "xefg_off"),
        expected_efg(team_games, zone_counts(shots, "defence_id"), shot_dates, "xefg_def"),
        lineup_ratings(team_games, view, missing),
    ]
    out = team_games[[*KEYS, "game_date", "season"]]
    for part in parts:
        out = out.merge(part, on=KEYS, how="left", validate="one_to_one")
    return out.sort_values(["team_id", "game_date", "game_id"]).reset_index(drop=True)


def quality_rules(frame: pd.DataFrame, team_games: pd.DataFrame) -> list[QualityRule]:
    """One row per team-game; most later played games filled; plausible ranges."""
    played = team_games.loc[team_games["played"] & (team_games["season"] >= 2011), KEYS]
    later = frame.merge(played, on=KEYS)
    filled = later[list(COLUMNS)].notna().mean()
    xefg = frame[["xefg_off", "xefg_def"]]
    net = frame[["garbage_net_shrunk", "lineup_avail_net"]].abs()
    return [
        QualityRule(
            check_name="one_row_per_team_game",
            passed=len(frame) == len(team_games) and not frame.duplicated(KEYS).any(),
            detail=f"{len(frame)} rows for {len(team_games)} team-games",
        ),
        QualityRule(
            check_name="filled_from_2011",
            passed=bool((filled.drop("garbage_net_r10") >= 0.95).all()),
            detail=", ".join(f"{c} {v:.3f}" for c, v in filled.items()),
        ),
        QualityRule(
            check_name="plausible_values",
            passed=bool(((xefg > 0.4) & (xefg < 0.65) | xefg.isna()).all(axis=None))
            and float(net.max().max()) < 60,
            detail=f"xefg {xefg.min().min():.3f}-{xefg.max().max():.3f}, "
            f"largest |net| {net.max().max():.1f}",
        ),
    ]


@atomic_build
def build_pbp_strength(connection: duckdb.DuckDBPyConnection) -> int:
    """Create ``gold.team_pbp_strength``, record it and run its quality gates."""
    has_upcoming = table_exists(connection, "silver", "upcoming_games")
    spine = game_spine_sql()
    if not has_upcoming:
        spine = spine.split("UNION ALL")[0]
    with_injuries = has_upcoming and table_exists(connection, "silver", "injury_absences")
    team_games = connection.execute(team_rapm.team_games_sql(spine)).df()
    rotation = connection.execute(rotation_rows_sql(spine, with_injuries)).df()
    stints = connection.execute(team_rapm.STINTS_SQL).df()
    shots = connection.execute(SHOTS_SQL).df()
    frame = pbp_strength_frame(team_games.drop(columns="played"), stints, shots, rotation)
    build = TableBuild(
        table=TABLE,
        layer="gold",
        sources=SOURCES,
        depends_on=(
            "silver.games",
            "silver.stints",
            "bronze.nba_pbp",
            "bronze.nba_player_game_log",
            *(("silver.upcoming_games",) if has_upcoming else ()),
            *(("silver.injury_absences",) if with_injuries else ()),
        ),
        builder=BUILDER_COMMAND,
    )
    rows = materialize_frame(connection, build, frame)
    enforce_quality_rules(connection, TABLE, quality_rules(frame, team_games))
    return rows


def main(argv: list[str] | None = None) -> int:
    """Build ``gold.team_pbp_strength``."""
    argparse.ArgumentParser(description="Build gold.team_pbp_strength").parse_args(argv)
    with connect() as connection:
        rows = build_pbp_strength(connection)
    print(f"{TABLE}: {rows:,} team-games")
    return 0


if __name__ == "__main__":
    sys.exit(main())
