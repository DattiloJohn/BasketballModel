"""Tests for src.modeling.prop_notebooks: the four notebooks match their template."""

from __future__ import annotations

import ast
import re
import unittest
from pathlib import Path

import nbformat

from src.modeling import prop_notebooks as pn

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOKS = ROOT / "src" / "notebooks"


def _code(flavor: pn.Flavor) -> list[str]:
    return [cell.source for cell in pn.notebook(flavor).cells if cell.cell_type == "code"]


class TestTemplate(unittest.TestCase):
    def test_the_committed_notebooks_match_the_template(self) -> None:
        self.assertEqual(pn.stale(NOTEBOOKS), [])

    def test_there_is_one_notebook_per_prop_market(self) -> None:
        from src.modeling.prop_model import MARKETS

        self.assertEqual({flavor.market for flavor in pn.FLAVORS}, set(MARKETS))
        self.assertEqual(len({flavor.file for flavor in pn.FLAVORS}), len(pn.FLAVORS))

    def test_each_notebook_sets_its_own_market(self) -> None:
        for flavor in pn.FLAVORS:
            parameters = next(c for c in _code(flavor) if c.startswith("# Parameters"))
            self.assertIn(f'MARKET = "{flavor.market}"', parameters)
            self.assertNotIn("__MARKET__", "".join(_code(flavor)))

    def test_every_notebook_has_the_moneyline_structure(self) -> None:
        for flavor in pn.FLAVORS:
            text = "\n".join(
                c.source for c in pn.notebook(flavor).cells if c.cell_type == "markdown"
            )
            for part in ("Part A", "Part B", "Part C", "Part D"):
                self.assertIn(part, text)
            numbers = sorted(int(n) for n in re.findall(r"^## (\d+)\. ", text, re.M))
            self.assertEqual(numbers, list(range(1, 18)))

    def test_every_code_cell_is_valid_python(self) -> None:
        for flavor in pn.FLAVORS:
            for source in _code(flavor):
                clean = "\n".join(line for line in source.splitlines() if not line.startswith("%"))
                ast.parse(clean)

    def test_the_notebooks_stay_thin(self) -> None:
        for flavor in pn.FLAVORS:
            for source in _code(flavor):
                self.assertLess(len(source.splitlines()), 70)
                self.assertNotIn("def ", source)
                self.assertNotIn("class ", source)

    def test_cell_ids_are_stable_and_unique(self) -> None:
        for flavor in pn.FLAVORS:
            ids = [cell["id"] for cell in pn.notebook(flavor).cells]
            self.assertEqual(len(ids), len(set(ids)))
            self.assertEqual(ids, [cell["id"] for cell in pn.notebook(flavor).cells])

    def test_regenerating_keeps_the_outputs_of_unchanged_cells(self) -> None:
        flavor = pn.FLAVORS[0]
        old = pn.notebook(flavor)
        old.cells[6].outputs = [nbformat.v4.new_output("stream", name="stdout", text="kept")]  # type: ignore[no-untyped-call]
        kept = pn.keep_outputs(pn.notebook(flavor), old)
        self.assertEqual(kept.cells[6].outputs[0]["text"], "kept")


if __name__ == "__main__":
    unittest.main()
