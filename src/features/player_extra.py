"""More pre-game player state for the props (the 200-ideas report's first batch).

Who is out at his position, how he played without them before, a changed role, and stabilised
shooting.

One row per row of ``gold.player_game_features`` (played and upcoming), keyed by game and player:

* **Idea 123, vacated minutes at his position.** ``vac_min_same_bucket``: the expected minutes of
  the absent rotation teammates in his height bucket (``position_allowed.bucket_sql``: guard,
  wing, big).
* **Idea 124, with and without.** For each absent rotation teammate, his earlier games this season
  for this team are split into those the teammate missed and those the teammate played; the
  difference of his means (minutes, points, rebounds, assists) is shrunk by
  ``n_missed / (n_missed + WITH_WITHOUT_SHRINK)`` and summed over tonight's absentees
  (``ww_min``, ``ww_pts``, ``ww_reb``, ``ww_ast``); ``ww_games`` is the evidence (games missed).
* **Idea 132, a changed role.** ``role_shift``: his mean minutes over the last 3 appearances minus
  the 10 before them; ``role_run``: how many of his latest appearances in a row sit at least
  :data:`ROLE_GAP_MINUTES` from that older mean on the side of the shift (signed).
* **Ideas 153 and 154, stabilised shooting and points from components.** Career 2-point,
  3-point and free-throw percentages shrunk toward the league's running rates with
  :data:`SHOT_PRIORS` attempts (``fg2_pct_stab``, ``fg3_pct_stab``, ``ft_pct_stab``); points per
  36 rebuilt from his last-20 attempt volumes at those percentages (``pts_comp_per36``) and times
  his expected minutes (``pts_comp_proj``).
* **Ideas 128 and 47, the ramp after an absence.** ``games_since_return``: his appearances this
  season since the last one that followed :data:`RAMP_MIN_ABSENCE`+ missed team games (0 on that
  game, capped at :data:`RAMP_CAP`, the cap when there was none); ``last_absence_games``: how many
  games that absence lasted while the ramp lasts (0 after it).
* **Idea 141, the competition for each stat.** ``mates_{pts,reb,ast}_proj``: the projections (last-10
  per 36, else season, else career, times expected minutes) summed over his rotation teammates in
  the game; ``{pts,reb,ast}_share_proj``: his own projection's share of the team's.
* **Idea 148, per possession.** Over his last :data:`POSSESSION_WINDOW` appearances:
  ``poss_per_min20`` (possessions per minute on the floor, his teams' pace) and
  ``{pts,reb,ast}_per100_20``; ``{pts,reb,ast}_poss_proj`` is the rate times possessions per minute
  times his expected minutes.
* **Ideas 125 and 133, the game script.** ``blowout_p``: P(|margin| > :data:`BLOWOUT_MARGIN`) from
  ``gold.game_kalman``'s predicted margin and its spread (when built); ``min_close`` and
  ``min_blowout``: his mean minutes over his last :data:`SCRIPT_WINDOW` appearances in games
  decided by :data:`CLOSE_MARGIN` or fewer and by more than :data:`BLOWOUT_MARGIN`, each shrunk
  toward his overall mean with :data:`SCRIPT_SHRINK` games; ``blowout_gap`` is their difference
  and ``script_min_adj`` = ``blowout_p`` × ``blowout_gap``.

Who is absent uses one same-game fact, as the availability inputs do (README §4): a rotation
player of the team's pool (latest appearance for this team, this season, within ``POOL_DAYS``
days, ``exp_min`` 15+) with no row in ``gold.player_game_features`` for the game, so absent from
a played game or ruled out of an upcoming one. Everything else comes from earlier dates.

CLI
---
    python -m src.features.player_extra    # build gold.player_extra_features
"""

from __future__ import annotations

import sys
from typing import Final, cast

import duckdb
import numpy as np
import numpy.typing as npt
import pandas as pd
from scipy import stats

from src.core.config import get_logger
from src.core.sql_helpers import SqlText, count_rows, table_exists
from src.features.player_availability import POOL_DAYS, ROTATION_MINUTES
from src.features.player_sources import played_minutes_sql
from src.features.position_allowed import bucket_sql
from src.warehouse.warehouse import connect
from src.warehouse.warehouse_meta import (
    QualityRule,
    TableBuild,
    atomic_build,
    enforce_quality_rules,
    materialize_frame,
    range_rule,
)

logger = get_logger(__name__)

FloatArray = npt.NDArray[np.float64]

SOURCES: Final[tuple[str, ...]] = (
    "src/features/player_extra.py",
    "src/features/player_sources.py",
    "src/features/position_allowed.py",
)
BUILDER_COMMAND: Final[str] = "python -m src.features.player_extra"
TABLE: Final[str] = "gold.player_extra_features"
SOURCE_TABLE: Final[str] = "gold.player_game_features"

WITH_WITHOUT_SHRINK: Final[float] = 5.0
"""Games without the teammate that weigh as much as the prior of no difference."""
ROLE_RECENT: Final[int] = 3
ROLE_OLDER: Final[int] = 10
ROLE_GAP_MINUTES: Final[float] = 5.0
SHOT_PRIORS: Final[dict[str, float]] = {"fg2": 300.0, "fg3": 750.0, "ft": 100.0}
"""League-average attempts added to a player's career makes and attempts (about where each
percentage is half signal, half noise; fixed in advance, not tuned)."""
VOLUME_WINDOW: Final[int] = 20
MEMORY_LIMIT: Final[str] = "6GB"
RAMP_MIN_ABSENCE: Final[int] = 3
"""Team games missed before a return counts as an absence (ideas 128, 47)."""
RAMP_CAP: Final[int] = 10
"""Appearances after a return that the ramp counts; later ones (and no absence) get the cap."""
"""The with/without join is the largest in the warehouse (about 20 million rows before it is
grouped); a cap keeps it from starving whatever else runs (DuckDB spills to disk beyond it)."""
EXTRA_COLUMNS: Final[tuple[str, ...]] = (
    "vac_min_same_bucket",
    "ww_min",
    "ww_pts",
    "ww_reb",
    "ww_ast",
    "ww_games",
    "role_shift",
    "role_run",
    "fg2_pct_stab",
    "fg3_pct_stab",
    "ft_pct_stab",
    "pts_comp_per36",
    "pts_comp_proj",
    "games_since_return",
    "last_absence_games",
    "mates_pts_proj",
    "mates_reb_proj",
    "mates_ast_proj",
    "pts_share_proj",
    "reb_share_proj",
    "ast_share_proj",
    "poss_per_min20",
    "pts_per100_20",
    "reb_per100_20",
    "ast_per100_20",
    "pts_poss_proj",
    "reb_poss_proj",
    "ast_poss_proj",
    "blowout_p",
    "min_close",
    "min_blowout",
    "blowout_gap",
    "script_min_adj",
)
COMPETITION_STATS: Final[tuple[str, ...]] = ("pts", "reb", "ast")
POSSESSION_WINDOW: Final[int] = 20
SCRIPT_WINDOW: Final[int] = 82
CLOSE_MARGIN: Final[int] = 10
BLOWOUT_MARGIN: Final[int] = 20
SCRIPT_SHRINK: Final[float] = 5.0
"""Games in a script (close or blowout) that weigh as much as his overall mean (fixed in advance)."""
KALMAN_TABLE: Final[str] = "gold.game_kalman"


def appearances_sql() -> SqlText:
    """Every appearance (minutes above zero) with the box score the features read."""
    return f"""
        SELECT p.player_id, p.team_id, p.game_id, g.game_date, g.season,
               {played_minutes_sql()} AS minutes,
               p.pts, p.reb, p.ast, p.fgm - p.fg3m AS fg2m, p.fga - p.fg3a AS fg2a,
               p.fg3m, p.fg3a, p.ftm, p.fta
        FROM bronze.nba_player_game_log AS p
        JOIN silver.games AS g USING (game_id)
        LEFT JOIN bronze.nba_player_advanced AS a
               ON a.game_id = p.game_id AND a.player_id = p.player_id
        WHERE {played_minutes_sql()} > 0
    """


def absences_sql() -> SqlText:
    """One row per (game, team, absent rotation player), for every game the source table covers.

    Reads the views ``app`` (:func:`appearances_sql`) and ``targets`` (the source table's rows).
    """
    return f"""
        app_state AS (
            SELECT player_id, team_id, game_date,
                   avg(minutes) OVER (PARTITION BY player_id ORDER BY game_date, game_id
                                      ROWS BETWEEN 9 PRECEDING AND CURRENT ROW) AS exp10
            FROM app
        ),
        team_games AS (SELECT DISTINCT game_id, team_id, game_date, season FROM targets),
        candidates AS (
            SELECT DISTINCT tg.game_id, tg.team_id, tg.game_date, tg.season, a.player_id
            FROM team_games AS tg
            JOIN app AS a
              ON a.team_id = tg.team_id AND a.season = tg.season
             AND a.game_date < tg.game_date
             AND a.game_date >= tg.game_date - INTERVAL {POOL_DAYS} DAY
        ),
        pool AS (
            SELECT c.*, s.exp10
            FROM candidates AS c
            ASOF JOIN app_state AS s ON s.player_id = c.player_id AND c.game_date > s.game_date
            WHERE s.team_id = c.team_id
        ),
        absent AS (
            SELECT p.game_id, p.team_id, p.game_date, p.season, p.player_id AS absent_id, p.exp10
            FROM pool AS p
            LEFT JOIN targets AS t
                   ON t.game_id = p.game_id AND t.team_id = p.team_id AND t.player_id = p.player_id
            WHERE p.exp10 >= {ROTATION_MINUTES} AND t.player_id IS NULL
        )
    """


def team_absence_sql() -> SqlText:
    """Ideas 123 and 124: one row per source row with the vacated and with/without columns."""
    stats = ("minutes", "pts", "reb", "ast")
    # integer sums (minutes in hundredths) are exact in any order, so the 20-million-row
    # grouping needs no ORDER BY to be reproducible
    scale = {"minutes": 100.0, "pts": 1.0, "reb": 1.0, "ast": 1.0}
    means = ",\n".join(
        f"sum(CASE WHEN out THEN h.{s}_i END) / {scale[s]} / nullif(sum(out::INT), 0) "
        f"AS out_{s}, sum(CASE WHEN ins THEN h.{s}_i END) / {scale[s]} "
        f"/ nullif(sum(ins::INT), 0) AS in_{s}"
        for s in stats
    )
    shrink = f"n_out / (n_out + {WITH_WITHOUT_SHRINK})"
    deltas = ",\n".join(
        f"sum(CASE WHEN n_out > 0 AND n_in > 0 THEN {shrink} * (out_{s} - in_{s}) ELSE 0 END "
        f"ORDER BY absent_id) AS ww_{'min' if s == 'minutes' else s}"
        for s in stats
    )
    return f"""
        WITH app AS ({appearances_sql()}),
        targets AS (
            SELECT game_id, player_id, team_id, game_date, season, height_inches
            FROM {SOURCE_TABLE}
        ),
        heights AS (
            SELECT player_id, min(height_inches) AS height_inches
            FROM bronze.nba_player_bio GROUP BY player_id
        ),
        {absences_sql()},
        vacated AS (
            SELECT ab.game_id, ab.team_id, {bucket_sql("h.height_inches")} AS bucket,
                   sum(ab.exp10 ORDER BY ab.absent_id) AS vac
            FROM absent AS ab LEFT JOIN heights AS h ON h.player_id = ab.absent_id
            GROUP BY ALL
        ),
        pairs AS (
            SELECT t.game_id, t.player_id, t.team_id, t.game_date, t.season, ab.absent_id
            FROM targets AS t
            JOIN absent AS ab ON ab.game_id = t.game_id AND ab.team_id = t.team_id
        ),
        history AS (
            SELECT pr.game_id AS target_game, pr.player_id, pr.absent_id, h.game_id,
                   CAST(round(h.minutes * 100) AS BIGINT) AS minutes_i,
                   h.pts AS pts_i, h.reb AS reb_i, h.ast AS ast_i,
                   x.absent_id IS NOT NULL AS out, y.player_id IS NOT NULL AS ins
            FROM pairs AS pr
            JOIN app AS h
              ON h.player_id = pr.player_id AND h.team_id = pr.team_id
             AND h.season = pr.season AND h.game_date < pr.game_date
            LEFT JOIN absent AS x
                   ON x.game_id = h.game_id AND x.team_id = pr.team_id
                  AND x.absent_id = pr.absent_id
            LEFT JOIN app AS y ON y.game_id = h.game_id AND y.player_id = pr.absent_id
        ),
        split AS (
            SELECT target_game, player_id, absent_id,
                   sum(out::INT) AS n_out, sum(ins::INT) AS n_in,
                   {means}
            FROM history AS h GROUP BY ALL
        ),
        with_without AS (
            SELECT target_game AS game_id, player_id,
                   {deltas},
                   sum(n_out) AS ww_games
            FROM split GROUP BY ALL
        )
        SELECT t.game_id, t.player_id,
               coalesce(v.vac, 0) AS vac_min_same_bucket,
               coalesce(w.ww_min, 0) AS ww_min, coalesce(w.ww_pts, 0) AS ww_pts,
               coalesce(w.ww_reb, 0) AS ww_reb, coalesce(w.ww_ast, 0) AS ww_ast,
               coalesce(w.ww_games, 0) AS ww_games
        FROM targets AS t
        LEFT JOIN vacated AS v
               ON v.game_id = t.game_id AND v.team_id = t.team_id
              AND v.bucket = {bucket_sql("t.height_inches")}
        LEFT JOIN with_without AS w ON w.game_id = t.game_id AND w.player_id = t.player_id
        ORDER BY t.game_id, t.player_id
    """


def role_state(minutes: FloatArray) -> tuple[FloatArray, FloatArray]:
    """Idea 132 after each appearance of one player: ``role_shift`` and ``role_run``."""
    n = len(minutes)
    shift = np.full(n, np.nan)
    run = np.zeros(n)
    for i in range(ROLE_RECENT + ROLE_OLDER - 1, n):
        recent = minutes[i - ROLE_RECENT + 1 : i + 1]
        older = minutes[i - ROLE_RECENT - ROLE_OLDER + 1 : i - ROLE_RECENT + 1]
        level = float(older.mean())
        shift[i] = float(recent.mean()) - level
        side = np.sign(shift[i])
        count = 0
        for j in range(i, i - ROLE_RECENT - ROLE_OLDER, -1):
            gap = minutes[j] - level
            if side == 0 or np.sign(gap) != side or abs(gap) < ROLE_GAP_MINUTES:
                break
            count += 1
        run[i] = side * count
    return shift, run


def shooting_state(app: pd.DataFrame) -> pd.DataFrame:
    """Ideas 132 and 153/154 after each appearance (``app`` in player, date order).

    Returns per appearance: ``role_shift``, ``role_run``, career makes and attempts, and the
    last-20 attempts per 36 minutes.
    """
    out = app[["player_id", "game_date"]].copy()
    group = app.groupby("player_id", sort=False)
    shifts, runs = [], []
    for _, rows in group:
        shift, run = role_state(rows["minutes"].to_numpy(dtype=float))
        shifts.append(shift)
        runs.append(run)
    out["role_shift"] = np.concatenate(shifts) if shifts else []
    out["role_run"] = np.concatenate(runs) if runs else []
    for kind in ("fg2", "fg3", "ft"):
        out[f"c_{kind}m"] = group[f"{kind}m"].cumsum()
        out[f"c_{kind}a"] = group[f"{kind}a"].cumsum()
    minutes = group["minutes"].transform(lambda m: m.rolling(VOLUME_WINDOW, min_periods=1).sum())
    for kind in ("fg2", "fg3", "ft"):
        attempts = group[f"{kind}a"].transform(
            lambda a: a.rolling(VOLUME_WINDOW, min_periods=1).sum()
        )
        out[f"{kind}a36"] = 36.0 * attempts / minutes.where(minutes > 0)
    return out


def league_shooting(app: pd.DataFrame) -> pd.DataFrame:
    """The league's running makes over attempts by kind, through each day."""
    daily = app.groupby("game_date")[["fg2m", "fg2a", "fg3m", "fg3a", "ftm", "fta"]].sum()
    running = daily.sort_index().cumsum()
    league = pd.DataFrame(index=running.index)
    for kind in ("fg2", "fg3", "ft"):
        league[f"lg_{kind}"] = running[f"{kind}m"] / running[f"{kind}a"]
    return league.reset_index()


def player_state_frame(targets: pd.DataFrame, app: pd.DataFrame) -> pd.DataFrame:
    """Ideas 132 and 153/154 for every target row, from appearances on earlier dates only."""
    app = app.sort_values(["player_id", "game_date", "game_id"], ignore_index=True)
    state = shooting_state(app).sort_values("game_date", kind="stable")
    league = league_shooting(app)
    rows = targets.sort_values("game_date", kind="stable")
    joined = pd.merge_asof(rows, state, on="game_date", by="player_id", allow_exact_matches=False)
    joined = pd.merge_asof(
        joined.sort_values("game_date", kind="stable"),
        league.sort_values("game_date"),
        on="game_date",
        allow_exact_matches=False,
    )
    for kind, prior in SHOT_PRIORS.items():
        made = joined[f"c_{kind}m"].fillna(0.0) + prior * joined[f"lg_{kind}"]
        joined[f"{kind}_pct_stab"] = made / (joined[f"c_{kind}a"].fillna(0.0) + prior)
    joined["pts_comp_per36"] = (
        2 * joined["fg2a36"] * joined["fg2_pct_stab"]
        + 3 * joined["fg3a36"] * joined["fg3_pct_stab"]
        + joined["fta36"] * joined["ft_pct_stab"]
    )
    joined["pts_comp_proj"] = joined["pts_comp_per36"] * joined["exp_min"] / 36.0
    columns = ["game_id", "player_id", "role_shift", "role_run"]
    columns += ["fg2_pct_stab", "fg3_pct_stab", "ft_pct_stab", "pts_comp_per36", "pts_comp_proj"]
    return joined[columns]


def return_ramp(rows: pd.DataFrame) -> pd.DataFrame:
    """Ideas 128 and 47: appearances since his latest return from an absence, and its length.

    ``rows`` holds ``game_id``, ``player_id``, ``season``, ``game_date`` and
    ``games_missed_before`` (pre-game: the team games missed since his previous appearance).
    """
    ordered = rows.sort_values(["player_id", "season", "game_date", "game_id"], ignore_index=True)
    returned = ordered["games_missed_before"].fillna(0).to_numpy() >= RAMP_MIN_ABSENCE
    keys = [ordered["player_id"], ordered["season"]]
    spell = pd.Series(returned.astype(int)).groupby(keys).cumsum()
    since = ordered.groupby([*keys, spell]).cumcount().to_numpy()
    length = (
        ordered["games_missed_before"].where(returned).groupby([*keys, spell]).transform("first")
    )
    active = (spell.to_numpy() > 0) & (since < RAMP_CAP)
    return pd.DataFrame(
        {
            "game_id": ordered["game_id"],
            "player_id": ordered["player_id"],
            "games_since_return": np.where(active, since, RAMP_CAP),
            "last_absence_games": np.where(active, length.fillna(0).to_numpy(), 0),
        }
    )


def competition_frame(targets: pd.DataFrame) -> pd.DataFrame:
    """Idea 141 for every target row: his rotation teammates' projections in the same game.

    ``targets`` holds ``game_id``, ``team_id``, ``player_id``, ``exp_min`` and each stat's
    ``*_per36_10``, ``*_per36_season`` and ``*_per36_career``. Teammates count when their expected
    minutes reach the rotation threshold (the same-game fact the availability inputs use).
    """
    rows = targets.sort_values(["game_id", "team_id", "player_id"], ignore_index=True)
    out = rows[["game_id", "player_id"]].copy()
    rotation = rows["exp_min"].fillna(0) >= ROTATION_MINUTES
    keys = [rows["game_id"], rows["team_id"]]
    for stat in COMPETITION_STATS:
        rate = (
            rows[f"{stat}_per36_10"]
            .fillna(rows[f"{stat}_per36_season"])
            .fillna(rows[f"{stat}_per36_career"])
            .fillna(0.0)
        )
        own = rate * rows["exp_min"].fillna(0.0) / 36.0
        counted = own.where(rotation, 0.0)
        mates = counted.groupby(keys).transform("sum") - counted
        out[f"mates_{stat}_proj"] = mates
        total = own + mates
        out[f"{stat}_share_proj"] = own / total.where(total > 0)
    return out


def _rolling_sum(frame: pd.DataFrame, column: str, window: int) -> pd.Series[float]:
    """``column``'s sum over each player's last ``window`` appearances, this one included."""
    summed = frame.groupby("player_id", sort=False)[column].transform(
        lambda values: values.rolling(window, min_periods=1).sum()
    )
    return cast("pd.Series[float]", summed)


def context_state(app: pd.DataFrame) -> pd.DataFrame:
    """Ideas 148, 125 and 133 after each appearance (``app`` in player, date order).

    ``app`` holds ``player_id``, ``game_date``, ``minutes``, ``poss``, ``margin`` (his team's
    final margin) and each stat in :data:`COMPETITION_STATS`.
    """
    out = app[["player_id", "game_date"]].copy()
    poss = _rolling_sum(app, "poss", POSSESSION_WINDOW)
    minutes = _rolling_sum(app, "minutes", POSSESSION_WINDOW)
    out["poss_per_min20"] = poss / minutes.where(minutes > 0)
    for stat in COMPETITION_STATS:
        out[f"{stat}_per100_20"] = (
            100.0 * _rolling_sum(app, stat, POSSESSION_WINDOW) / poss.where(poss > 0)
        )
    margin = app["margin"].abs()
    script = app[["player_id"]].copy()
    script["one"] = 1.0
    script["minutes"] = app["minutes"]
    script["close"] = (margin <= CLOSE_MARGIN).astype(float)
    script["blow"] = (margin > BLOWOUT_MARGIN).astype(float)
    script["close_min"] = script["close"] * app["minutes"]
    script["blow_min"] = script["blow"] * app["minutes"]
    sums = {c: _rolling_sum(script, c, SCRIPT_WINDOW) for c in script.columns if c != "player_id"}
    overall = sums["minutes"] / sums["one"]
    for kind, label in (("close", "min_close"), ("blow", "min_blowout")):
        out[label] = (sums[f"{kind}_min"] + SCRIPT_SHRINK * overall) / (sums[kind] + SCRIPT_SHRINK)
    return out


def blowout_probability(margin: pd.Series[float], spread: pd.Series[float]) -> pd.Series[float]:
    """P(|M| > :data:`BLOWOUT_MARGIN`) for M ~ Normal(``margin``, ``spread``) (symmetric in sign)."""
    centre = margin.abs().to_numpy(dtype=float)
    sd = spread.to_numpy(dtype=float)
    upper = stats.norm.sf((BLOWOUT_MARGIN - centre) / sd)
    lower = stats.norm.cdf((-BLOWOUT_MARGIN - centre) / sd)
    return pd.Series(np.asarray(upper + lower, dtype=float), index=margin.index, dtype=float)


def context_appearances_sql() -> SqlText:
    """Every appearance with possessions and his team's final margin (ideas 148, 125, 133)."""
    return f"""
        SELECT p.player_id, p.game_id, g.game_date, {played_minutes_sql()} AS minutes,
               coalesce(a.poss, 0) AS poss, p.pts, p.reb, p.ast,
               tg.points_scored - tg.points_allowed AS margin
        FROM bronze.nba_player_game_log AS p
        JOIN silver.games AS g USING (game_id)
        JOIN silver.team_game AS tg ON tg.game_id = p.game_id AND tg.team_id = p.team_id
        LEFT JOIN bronze.nba_player_advanced AS a
               ON a.game_id = p.game_id AND a.player_id = p.player_id
        WHERE {played_minutes_sql()} > 0
        ORDER BY p.player_id, g.game_date, p.game_id
    """


def context_frame(connection: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    """Ideas 141, 148, 125 and 133 for every source row, from earlier dates (and who appeared)."""
    rates = ", ".join(
        f"{stat}_per36_{window}"
        for stat in COMPETITION_STATS
        for window in ("10", "season", "career")
    )
    targets = connection.execute(
        f"SELECT game_id, team_id, player_id, game_date, exp_min, {rates} FROM {SOURCE_TABLE} "
        "ORDER BY game_id, player_id"
    ).df()
    competition = competition_frame(targets)
    app = connection.execute(context_appearances_sql()).df()
    state = context_state(app).sort_values("game_date", kind="stable")
    joined = pd.merge_asof(
        targets[["game_id", "player_id", "game_date", "exp_min"]].sort_values(
            "game_date", kind="stable"
        ),
        state,
        on="game_date",
        by="player_id",
        allow_exact_matches=False,
    )
    for stat in COMPETITION_STATS:
        joined[f"{stat}_poss_proj"] = (
            joined[f"{stat}_per100_20"] / 100.0 * joined["poss_per_min20"] * joined["exp_min"]
        )
    if table_exists(connection, "gold", KALMAN_TABLE.split(".")[1]):
        kalman = connection.execute(
            f"SELECT game_id, kalman_margin, kalman_margin_sd FROM {KALMAN_TABLE}"
        ).df()
        joined = joined.merge(kalman, on="game_id", how="left", validate="m:1")
        joined["blowout_p"] = blowout_probability(
            joined["kalman_margin"], joined["kalman_margin_sd"]
        )
    else:
        joined["blowout_p"] = np.nan
    joined["blowout_gap"] = joined["min_blowout"] - joined["min_close"]
    joined["script_min_adj"] = joined["blowout_p"] * joined["blowout_gap"]
    joined = joined.drop(columns=["game_date", "exp_min"])
    return competition.merge(joined, on=["game_id", "player_id"], how="left", validate="1:1")


def player_extra_frame(connection: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    """Every column of ``gold.player_extra_features``, one row per source row."""
    connection.execute(f"SET memory_limit = '{MEMORY_LIMIT}'")
    connection.execute("SET preserve_insertion_order = false")
    absences = connection.execute(team_absence_sql()).df()
    targets = connection.execute(
        f"SELECT game_id, player_id, game_date, exp_min FROM {SOURCE_TABLE} "
        "ORDER BY game_id, player_id"
    ).df()
    app = connection.execute(appearances_sql()).df()
    state = player_state_frame(targets, app)
    ramp = return_ramp(
        connection.execute(
            f"SELECT game_id, player_id, season, game_date, games_missed_before FROM {SOURCE_TABLE}"
        ).df()
    )
    frame = absences.merge(state, on=["game_id", "player_id"], how="left", validate="1:1")
    frame = frame.merge(ramp, on=["game_id", "player_id"], how="left", validate="1:1")
    frame = frame.merge(
        context_frame(connection), on=["game_id", "player_id"], how="left", validate="1:1"
    )
    return frame[["game_id", "player_id", *EXTRA_COLUMNS]].sort_values(
        ["game_id", "player_id"], ignore_index=True
    )


def quality_rules(frame: pd.DataFrame, source_rows: int) -> list[QualityRule]:
    """One row per source row; plausible shooting and vacated-minute levels."""
    return [
        QualityRule(
            check_name="one_row_per_player_game",
            passed=len(frame) == source_rows
            and not frame.duplicated(["game_id", "player_id"]).any(),
            detail=f"{len(frame)} rows for {source_rows} player-games",
        ),
        range_rule("mean_fg3_pct_stab", float(frame["fg3_pct_stab"].mean()), 0.30, 0.40),
        range_rule("mean_ft_pct_stab", float(frame["ft_pct_stab"].mean()), 0.70, 0.82),
        range_rule("mean_vac_min_same_bucket", float(frame["vac_min_same_bucket"].mean()), 0, 15),
        # several absentees' effects add up, so only the extreme tail is bounded by a game
        range_rule("p999_abs_ww_min", float(frame["ww_min"].abs().quantile(0.999)), 0, 48),
        range_rule("max_abs_ww_min", float(frame["ww_min"].abs().max()), 0, 100),
        range_rule(
            "share_in_ramp", float((frame["games_since_return"] < RAMP_CAP).mean()), 0.01, 0.5
        ),
        range_rule("mean_poss_per_min20", float(frame["poss_per_min20"].mean()), 1.8, 2.4),
        range_rule("mean_reb_share_proj", float(frame["reb_share_proj"].mean()), 0.05, 0.35),
        range_rule("max_blowout_p", float(frame["blowout_p"].fillna(0).max()), 0, 1),
    ]


@atomic_build
def build_player_extra(connection: duckdb.DuckDBPyConnection) -> int:
    """Create ``gold.player_extra_features``, record it and run its quality gates."""
    frame = player_extra_frame(connection)
    source_rows = count_rows(connection, SOURCE_TABLE)
    build = TableBuild(
        table=TABLE,
        layer="gold",
        sources=SOURCES,
        depends_on=(
            SOURCE_TABLE,
            "silver.games",
            "bronze.nba_player_game_log",
            "bronze.nba_player_advanced",
            "bronze.nba_player_bio",
            "silver.team_game",
            *((KALMAN_TABLE,) if table_exists(connection, *KALMAN_TABLE.split(".")) else ()),
        ),
        builder=BUILDER_COMMAND,
    )
    written = materialize_frame(connection, build, frame)
    enforce_quality_rules(connection, TABLE, quality_rules(frame, source_rows))
    return written


def main(argv: list[str] | None = None) -> int:
    """Build ``gold.player_extra_features``."""
    del argv
    with connect() as connection:
        rows = build_player_extra(connection)
    print(f"{TABLE}: {rows:,} player-games")
    return 0


if __name__ == "__main__":
    sys.exit(main())
