"""The code map's reachability and graph output on a small synthetic project."""

from __future__ import annotations

import io
import json
from contextlib import redirect_stdout
from pathlib import Path
import sys
import tempfile
import textwrap
import unittest

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT))
from scripts import code_map


FILES = {
    "src/abacus_core/__init__.py": "",
    "src/abacus_core/core.py": """
        __all__ = ["used", "exported_only"]
        def used():
            return _helper()
        def _helper():
            return 1
        def test_only():
            return 2
        def dead():
            return 3
        def exported_only():
            return 4
    """,
    "src/abacus_core/other.py": """
        from .core import used
        def unrelated():
            return used()
    """,
    "notebook/Abacus_Unified_STGNN_FINAL.py": """
        from abacus_core.core import used
        used()
    """,
    "docs/module-reference.md": """
        # Module reference
        ## src/abacus\\_core/\\_\\_init\\_\\_.py
        ## src/abacus\\_core/core.py
        `used()` returns one.
    """,
    # Tests here often run code built as a string, which no AST walk sees.
    "tests/shared/test_core.py": 'CODE = "core.test_only()"\n',
}


class CodeMapTests(unittest.TestCase):
    def setUp(self) -> None:
        temporary = tempfile.TemporaryDirectory(prefix="abacus-code-map-")
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        for path, text in FILES.items():
            (self.root / path).parent.mkdir(parents=True, exist_ok=True)
            (self.root / path).write_text(textwrap.dedent(text), encoding="utf-8")

    def run_map(self, *args: str) -> str:
        out = io.StringIO()
        with redirect_stdout(out):
            self.assertEqual(code_map.main(["--root", str(self.root), *args]), 0)
        return out.getvalue()

    def test_unused_classifies_by_reachability_and_where_named(self) -> None:
        report = json.loads(self.run_map("unused", "--json"))
        dead = {e["name"]: e["used_in"] for e in report["dead"]}
        unreached = {e["name"]: e["used_in"] for e in report["not_reached_from_notebook"]}
        self.assertEqual(dead, {"dead": [], "exported_only": ["__all__"], "unrelated": []})
        self.assertEqual(unreached, {"test_only": ["tests"]})
        self.assertNotIn("_helper", dead | unreached)  # reached through used()
        self.assertEqual(report["coverage"][0], {"path": "src/abacus_core/core.py", "reached": 2, "total": 5})

    def test_docs_reports_missing_sections_and_public_names(self) -> None:
        out = self.run_map("docs")
        self.assertIn("## modules_without_section: 1\nsrc/abacus_core/other.py\n", out)
        # core.py has __all__, so only its listed names count as public.
        self.assertIn("## undocumented_names: 1\nsrc/abacus_core/core.py:11  exported_only\n", out)

    def test_graph_is_deterministic_mermaid(self) -> None:
        first = self.run_map("graph")
        self.assertEqual(first, self.run_map("graph"))
        self.assertTrue(first.startswith("flowchart LR\n"))
        self.assertIn("abacus_core_other --> abacus_core_core", first)
        self.assertIn("notebook --> abacus_core_core", first)


if __name__ == "__main__":
    unittest.main()
