"""Load the saved injury-report PDFs (:mod:`src.nba.fetch_injury_reports`) into bronze.

``bronze.nba_injury_reports``: one row per listed player (or team not yet submitted) per report,
with the report's ``as_of_utc`` from its own header, the game's ``tipoff_utc``, the NBA
``team_id`` and ``player_id`` (matched by name as :func:`src.espn.injury_report.match_players`
does, among the players of the same team that season, then league-wide), and the file it came
from. The table is rebuilt from every saved file (``atomic_build``).

Two steps. ``--parse`` reads every PDF into ``<season>/parsed.parquet`` with the warehouse closed
(hours of PDF reading), naming the files that fail in ``failures.txt``; a file fails when its
header is missing or dated unlike its name. The load then opens the warehouse only to match
players, take each game's tip-off from ``bronze.nba_schedule`` (the report prints no a.m./p.m.)
and write the table. Quality gate: at most :data:`MAX_FAILED_SHARE` of a season's files failed.
Unmatched players are counted in the ingest log, not dropped. These rows are time-stamped facts: a feature for a game
may read only reports with ``as_of_utc`` before its own cut-off (README §4). Needs ``pdfplumber``.

    python -m src.nba.load_injury_reports --parse   # then, outside the game-day window:
    python -m src.nba.load_injury_reports
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Final

import duckdb
import pandas as pd

from src.core.config import get_logger
from src.espn.injury_report import match_players
from src.nba.fetch_injury_reports import RAW_ROOT
from src.nba.injury_report_parse import EASTERN, TEAMS, extract_lines, parse_lines, report_time
from src.warehouse.warehouse import connect
from src.warehouse.warehouse_meta import TableBuild, atomic_build, materialize_frame, record_ingest

logger = get_logger(__name__)

TABLE: Final[str] = "bronze.nba_injury_reports"
BUILD: Final[TableBuild] = TableBuild(
    table=TABLE, layer="bronze",
    sources=("src/nba/load_injury_reports.py", "src/nba/injury_report_parse.py",
             "src/espn/injury_report.py"),
    depends_on=("bronze.nba_player_game_log", "bronze.nba_team_rosters", "bronze.nba_schedule"),
    builder="python -m src.nba.load_injury_reports",
)  # fmt: skip
PLAYERS_SQL: Final[str] = """
    WITH played AS (
        SELECT player_id, arg_max(player_name, game_date) AS player_name,
               arg_max(team_id, game_date) AS last_team_id
        FROM bronze.nba_player_game_log WHERE season BETWEEN $1 - 2 AND $1
        GROUP BY player_id
    ), rostered AS (
        SELECT player_id, player_name, team_id AS last_team_id
        FROM bronze.nba_team_rosters WHERE season BETWEEN $1 - 2 AND $1
        QUALIFY row_number() OVER (PARTITION BY player_id ORDER BY season DESC, team_id) = 1
    )
    SELECT * FROM played
    UNION ALL
    SELECT * FROM rostered WHERE player_id NOT IN (SELECT player_id FROM played)
    ORDER BY player_id
"""
"""Players of the season and the two before it: one injured all season (Klay Thompson in
2020-21) appears in no box score of it, and is exactly the player the report matters for. A
player with no game in those seasons (a rookie hurt all season, Chet Holmgren in 2022-23) is
taken from the team rosters (:mod:`src.nba.load_team_rosters`), his latest team first."""


class ReportFileError(ValueError):
    """A saved file is not a report of its own date."""


PARSED: Final[str] = "parsed.parquet"
FAILURES: Final[str] = "failures.txt"
MAX_FAILED_SHARE: Final[float] = 0.005
TIPOFF_TOLERANCE: Final[pd.Timedelta] = pd.Timedelta(minutes=15)
SCHEDULE_SQL: Final[str] = """
    SELECT game_date_est, away_team || '@' || home_team AS matchup,
           tipoff_utc AS schedule_tipoff_utc
    FROM bronze.nba_schedule WHERE tipoff_utc IS NOT NULL ORDER BY game_date_est, matchup
"""


def parse_file(path: Path, reader: Callable[[Path], list[str]] = extract_lines) -> pd.DataFrame:
    """One file's rows, checked against the date in its name (``YYYY-MM-DD_HH[_MM].pdf``).

    Raises:
        ReportFileError: If the header's Eastern date is not the file's date.
    """
    lines = reader(path)
    stamped = report_time(lines).astimezone(EASTERN).date().isoformat()
    if stamped != path.name[:10]:
        raise ReportFileError(f"{path.name}: header dated {stamped}")
    return parse_lines(lines).assign(file=path.name)


def parse_season(
    folder: Path,
    reader: Callable[[Path], list[str]] = extract_lines,
    new_only: bool = False,
) -> int:
    """Parse a season's PDFs into ``parsed.parquet`` and list failures; return files parsed.

    ``new_only`` keeps the rows already parsed and reads only the files that have none (new ones,
    and those that failed); after a change to the parser, parse everything.

    Runs with the warehouse closed (it reads every PDF); a file that fails is named, with its
    error, in ``failures.txt`` for a look before loading.
    """
    parsed = folder / PARSED
    kept = [pd.read_parquet(parsed)] if new_only and parsed.exists() else []
    done = {name for frame in kept for name in frame["file"].unique()}
    frames, failures = [], []
    for path in sorted(p for p in folder.glob("*.pdf") if p.name not in done):
        try:
            frames.append(parse_file(path, reader))
        except (ValueError, OSError) as error:
            failures.append(f"{path.name}\t{error}")
    if frames:
        partial = parsed.with_suffix(".part")
        pd.concat([*kept, *frames], ignore_index=True).to_parquet(partial, index=False)
        partial.replace(parsed)
    (folder / FAILURES).write_text("".join(f"{line}\n" for line in failures))
    return len(frames)


def with_player_ids(rows: pd.DataFrame, players: pd.DataFrame) -> pd.DataFrame:
    """Add ``player_id`` and ``match_method`` to one season's rows (teams already have ids)."""
    listed = rows[rows["player"].notna()]
    named = listed.rename(columns={"team": "espn_team", "player": "player_name"})
    teams = {name: team_id for name, (team_id, _) in TEAMS.items()}
    matched = match_players(named.drop(columns="team_id"), players, teams)
    out = rows.assign(player_id=pd.array([None] * len(rows), dtype="Int64"), match_method="none")
    out.loc[listed.index, "player_id"] = matched["player_id"].to_numpy()
    out.loc[listed.index, "match_method"] = matched["match_method"].to_numpy()
    return out


def with_schedule_tipoff(rows: pd.DataFrame, schedule: pd.DataFrame) -> pd.DataFrame:
    """Take each game's tip-off from the schedule; keep the report's as ``report_tipoff_utc``.

    The report prints times without a.m./p.m. (read as p.m.), so the schedule decides; a game
    the schedule does not have keeps the report's time.
    """
    dates = pd.to_datetime(rows["game_date"], format="%m/%d/%Y")
    keyed = schedule.assign(game_date=pd.to_datetime(schedule["game_date_est"]),
                            schedule_tipoff_utc=pd.to_datetime(schedule["schedule_tipoff_utc"],
                                                               utc=True))  # fmt: skip
    joined = rows.assign(game_date_key=dates).merge(
        keyed[["game_date", "matchup", "schedule_tipoff_utc"]].drop_duplicates(["game_date", "matchup"]),
        left_on=["game_date_key", "matchup"], right_on=["game_date", "matchup"], how="left",
        suffixes=("", "_schedule"),
    )  # fmt: skip
    report = joined["tipoff_utc"]
    return joined.assign(
        report_tipoff_utc=report,
        tipoff_utc=joined["schedule_tipoff_utc"].fillna(report),
    ).drop(columns=["game_date_key", "game_date_schedule", "schedule_tipoff_utc"])


@atomic_build
def load(connection: duckdb.DuckDBPyConnection, root: Path) -> int:
    """Rebuild the table from every season's ``parsed.parquet``; return the rows written.

    Raises:
        ReportFileError: If more than :data:`MAX_FAILED_SHARE` of a season's files failed to
            parse (the table is left as it was).
    """
    seasons, unmatched, moved = [], 0, 0
    schedule = connection.execute(SCHEDULE_SQL).df()
    for folder in sorted(p for p in root.iterdir() if p.is_dir() and p.name.isdigit()):
        if not (folder / PARSED).exists():
            continue
        rows = pd.read_parquet(folder / PARSED)
        failed = len((folder / FAILURES).read_text().splitlines())
        if failed > MAX_FAILED_SHARE * (rows["file"].nunique() + failed):
            raise ReportFileError(f"{folder.name}: {failed} files failed to parse")
        players = connection.execute(PLAYERS_SQL, [int(folder.name)]).df()
        rows = with_player_ids(with_schedule_tipoff(rows, schedule), players)
        unmatched += int((rows["match_method"] == "unmatched").sum())
        moved += int(
            ((rows["tipoff_utc"] - rows["report_tipoff_utc"]).abs() > TIPOFF_TOLERANCE).sum()
        )
        seasons.append(rows.assign(season=int(folder.name)))
    frame = pd.concat(seasons, ignore_index=True).sort_values(["as_of_utc", "file"], kind="stable")
    written = materialize_frame(connection, BUILD, frame.reset_index(drop=True))
    record_ingest(connection, "nba_injury_report_archive",
                  f"{frame['file'].nunique()} reports, {unmatched} unmatched player rows, "
                  f"{moved} rows whose printed tip-off differs from the schedule", written)  # fmt: skip
    return written


def main(
    argv: list[str] | None = None, opener: Callable[[], duckdb.DuckDBPyConnection] = connect
) -> int:
    """Load the archive (run outside the game-day window)."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", type=Path, default=RAW_ROOT)
    parser.add_argument("--parse", action="store_true", help="parse the PDFs (warehouse closed)")
    parser.add_argument("--seasons", type=int, nargs="+", help="seasons to parse (default: all)")
    parser.add_argument("--new-only", action="store_true", help="parse only files not parsed yet")
    args = parser.parse_args(argv)
    if args.parse:
        for folder in sorted(p for p in args.root.iterdir() if p.is_dir() and p.name.isdigit()):
            if args.seasons is None or int(folder.name) in args.seasons:
                parsed = parse_season(folder, new_only=args.new_only)
                print(f"{folder.name}: {parsed} reports parsed")
        return 0
    connection = opener()
    try:
        print(f"{TABLE}: {load(connection, args.root)} rows")
    finally:
        connection.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
