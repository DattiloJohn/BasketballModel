"""Read saved Basketball-Reference pages (:mod:`src.bbref.fetch_bbref`) into frames.

* :func:`transactions`: one row per (transaction, player named in it): date, kind (``signed``,
  ``waived``, ``traded``, ``converted``, ``claimed``, ``released``, ``suspended``, ``assigned``
  and ``recalled`` (to and from the G League), ``other``),
  contract (``two_way``, ``ten_day``, ``regular`` or empty), the teams it moved from and to (NBA
  abbreviations), the player's Basketball-Reference id and, for a suspension, its games.
* :func:`salaries`: the team page's ``salaries2`` table (inside an HTML comment).
* :func:`draft`: slot, team, player, Basketball-Reference id and college of every pick.

The site lists no suspensions for 2010-11 to 2012-13 or 2014-15 to 2017-18 (checked
2026-12-02), so suspensions cover 2013-14 and 2018-19 on. Players carry Basketball-Reference
ids; :func:`src.research.raptor.match_nba_ids` gives NBA ids by name.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import datetime
from typing import Final

import pandas as pd
from bs4 import BeautifulSoup, Comment, Tag
from bs4.element import NavigableString

from src.bbref.fetch_bbref import NBA_CODES

KINDS: Final[tuple[str, ...]] = (
    "traded", "signed", "waived", "released", "converted", "claimed", "suspended", "assigned",
    "recalled",
)  # fmt: skip
_PLAYER_HREF = re.compile(r"/players/[a-z]/([a-z0-9.']+)\.html")
_SUSPENSION = re.compile(r"\((\d+)-game suspension\)")
TRANSACTION_COLUMNS: Final[tuple[str, ...]] = (
    "date", "kind", "contract", "from_team", "to_team", "bbref_id", "player", "games", "text",
)  # fmt: skip


def _kind(text: str) -> str:
    found = re.search(r"\b(" + "|".join(KINDS) + r")\b", text)
    return found.group(1) if found else "other"


def _contract(text: str, kind: str) -> str:
    lowered = text.lower()
    if kind == "converted":
        return "regular"
    if "two-way" in lowered:
        return "two_way"
    if "10-day" in lowered:
        return "ten_day"
    return "regular" if kind == "signed" else ""


def _team(paragraph: Tag, attribute: str) -> str | None:
    link = paragraph.find("a", attrs={attribute: True})
    if not isinstance(link, Tag):
        return None
    return NBA_CODES.get(str(link[attribute]))


def transactions(html: str) -> pd.DataFrame:
    """Every transaction on a season's transactions page, one row per player named."""
    soup = BeautifulSoup(html, "html.parser")
    rows: list[dict[str, object]] = []
    for item in soup.select("ul.page_index > li"):
        when = item.find("span")
        if not isinstance(when, Tag):
            continue
        try:
            day = datetime.strptime(when.get_text(strip=True), "%B %d, %Y").date()
        except ValueError:
            continue
        for paragraph in item.find_all("p"):
            if isinstance(paragraph, Tag):
                rows.extend(_paragraph_rows(paragraph, day))
    return pd.DataFrame(rows, columns=list(TRANSACTION_COLUMNS))


def _paragraph_rows(paragraph: Tag, day: object) -> list[dict[str, object]]:
    text = paragraph.get_text(" ", strip=True)
    kind = _kind(text)
    games = _SUSPENSION.search(text)
    base = {
        "date": day, "kind": kind, "contract": _contract(text, kind),
        "from_team": _team(paragraph, "data-attr-from"), "to_team": _team(paragraph, "data-attr-to"),
        "games": int(games.group(1)) if games else None, "text": text,
    }  # fmt: skip
    if kind == "traded":
        return [
            {**base, "from_team": source, "to_team": target, "bbref_id": pid, "player": name}
            for pid, name, source, target in _trade_moves(paragraph)
        ] or [{**base, "bbref_id": None, "player": None}]
    players = [
        (found.group(1), link.get_text(strip=True))
        for link in paragraph.find_all("a", href=True)
        if isinstance(link, Tag) and (found := _PLAYER_HREF.search(str(link["href"])))
    ]
    return [{**base, "bbref_id": pid, "player": name} for pid, name in players] or [
        {**base, "bbref_id": None, "player": None}
    ]


def _later_selected(link: Tag) -> bool:
    """A player named for the draft pick he became: ``a 2011 2nd round pick (X was later ...``."""
    after = link.next_sibling
    return isinstance(after, NavigableString) and str(after).lstrip().startswith("was later")


Move = tuple[str, str, str | None, str | None]


@dataclass
class _Clause:
    """One ``The A traded X to the B for Y`` clause read so far."""

    source: str | None
    target: str | None = None
    after_for: bool = False
    players: list[tuple[str, str, bool]] = field(default_factory=list)

    def moves(self) -> list[Move]:
        """(id, name, from, to): before ``for`` from A to B, after it from B to A."""
        return [(pid, name, *((self.target, self.source) if back else (self.source, self.target)))
                for pid, name, back in self.players]  # fmt: skip


def _trade_moves(paragraph: Tag) -> list[Move]:
    """Each traded player's (id, name, from, to), clause by clause.

    ``The A traded X to the B for Y`` sends X from A to B and Y from B to A; a multi-team trade
    is one such clause per team (``...; the C traded Z to the D``). Players named for the draft
    pick they later became did not move.
    """
    clauses: list[_Clause] = []
    for node in paragraph.descendants:
        if isinstance(node, Tag) and node.name == "a":
            if node.has_attr("data-attr-from"):
                clauses.append(_Clause(NBA_CODES.get(str(node["data-attr-from"]))))
            elif clauses and node.has_attr("data-attr-to"):
                clauses[-1].target = NBA_CODES.get(str(node["data-attr-to"]))
            elif (
                clauses
                and (found := _PLAYER_HREF.search(str(node.get("href", ""))))
                and not _later_selected(node)
            ):
                clause = clauses[-1]
                clause.players.append(
                    (found.group(1), " ".join(node.get_text().split()), clause.after_for)
                )
        elif (clauses and isinstance(node, NavigableString) and node.parent is not None
              and node.parent.name != "a" and re.search(r"\bfor\b", str(node))):  # fmt: skip
            clauses[-1].after_for = True
    return [move for clause in clauses for move in clause.moves()]


def _commented_table(soup: BeautifulSoup, table_id: str) -> Tag | None:
    """A table by id, visible or inside an HTML comment (as the site serves most of them)."""
    table = soup.find("table", id=table_id)
    if isinstance(table, Tag):
        return table
    for comment in soup.find_all(string=lambda s: isinstance(s, Comment)):
        if f'id="{table_id}"' in str(comment):
            found = BeautifulSoup(str(comment), "html.parser").find("table", id=table_id)
            if isinstance(found, Tag):
                return found
    return None


def _cells(row: Tag) -> dict[str, Tag]:
    return {str(c.get("data-stat")): c for c in row.find_all(["td", "th"]) if isinstance(c, Tag)}


def salaries(html: str) -> pd.DataFrame:
    """A team-season page's salaries: ``bbref_id``, ``player``, ``salary`` (dollars)."""
    table = _commented_table(BeautifulSoup(html, "html.parser"), "salaries2")
    rows = []
    body = table.find("tbody") if table is not None else None
    for row in body.find_all("tr") if isinstance(body, Tag) else []:
        cells = _cells(row) if isinstance(row, Tag) else {}
        player, salary = cells.get("player"), cells.get("salary")
        if player is None or salary is None:
            continue
        amount = re.sub(r"[^0-9]", "", salary.get_text())
        rows.append({"bbref_id": player.get("data-append-csv"),
                     "player": player.get_text(strip=True),
                     "salary": int(amount) if amount else None})  # fmt: skip
    return pd.DataFrame(rows, columns=["bbref_id", "player", "salary"])


def draft(html: str) -> pd.DataFrame:
    """A draft page's picks: ``pick``, ``team``, ``player``, ``bbref_id``, ``college``."""
    table = _commented_table(BeautifulSoup(html, "html.parser"), "stats")
    rows = []
    body = table.find("tbody") if table is not None else None
    for row in body.find_all("tr") if isinstance(body, Tag) else []:
        cells = _cells(row) if isinstance(row, Tag) else {}
        if "pick_overall" not in cells or not cells["pick_overall"].get_text(strip=True).isdigit():
            continue
        link = cells["player"].find("a", href=True)
        found = _PLAYER_HREF.search(str(link["href"])) if isinstance(link, Tag) else None
        team = cells["team_id"].get_text(strip=True)
        rows.append({"pick": int(cells["pick_overall"].get_text(strip=True)),
                     "team": NBA_CODES.get(team, team), "player": cells["player"].get_text(strip=True),
                     "bbref_id": found.group(1) if found else None,
                     "college": cells["college_name"].get_text(strip=True) or None})  # fmt: skip
    return pd.DataFrame(rows, columns=["pick", "team", "player", "bbref_id", "college"])
