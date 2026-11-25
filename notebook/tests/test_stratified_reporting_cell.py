"""The Task 6b.2.5 notebook cell: off by default, synthetic when switched on."""

import json
import os
from pathlib import Path
import subprocess
import sys
import unittest


ROOT = Path(__file__).resolve().parents[2]
NOTEBOOK = ROOT / "notebook/Abacus_Unified_STGNN_FINAL.ipynb"
CELL_ID = "t6b25-smoke"
FLAG = "ABACUS_6B_STRATIFIED"


def cell_source():
    cells = json.loads(NOTEBOOK.read_text())["cells"]
    (cell,) = [cell for cell in cells if cell.get("id") == CELL_ID]
    return "".join(cell["source"])


def run_cell(flag):
    env = {name: value for name, value in os.environ.items() if name != FLAG}
    if flag is not None:
        env[FLAG] = flag
    return subprocess.run(
        [sys.executable, "-B", "-c", cell_source()], capture_output=True, text=True, env=env, cwd=ROOT,
    )


class StratifiedReportingCellTests(unittest.TestCase):
    def test_the_cell_is_skipped_unless_the_flag_is_exactly_one(self):
        for flag in (None, "", "0", "true"):
            with self.subTest(flag=flag):
                result = run_cell(flag)
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertEqual(
                    result.stdout.strip(),
                    "6b.2.5: skipped; set ABACUS_6B_STRATIFIED=1 to run the synthetic "
                    "stratified-reporting smoke call",
                )

    def test_the_flagged_cell_runs_the_synthetic_smoke_call(self):
        result = run_cell("1")
        self.assertEqual(result.returncode, 0, result.stderr)
        lines = result.stdout.splitlines()
        self.assertIn("6b.2.5 smoke: synthetic stratified report; not an empirical result", lines)
        # The trimmed arm runs under the ruled defaults (D-102) and reports DM+HLN as not estimable.
        self.assertTrue(any(
            line.endswith("on the whole-sample trimmed arm, each not_estimable (irregular_hln_sample)")
            for line in lines
        ))
        self.assertFalse(any("ruling pending" in line for line in lines))
        self.assertTrue(any("gating_verdict requires a BatteryReport" in line for line in lines))

    def test_the_cell_reads_no_file_and_names_no_panel(self):
        source = cell_source()
        self.assertTrue(source.isascii())
        # The cell names no ruling: it runs on the module's defaults.
        self.assertNotIn("Rulings(", source)
        for forbidden in ("read_panel", "read_csv", "open(", "ABACUS_6A_ROOT", "Path(", 'period="test"'):
            with self.subTest(forbidden=forbidden):
                self.assertNotIn(forbidden, source)
        self.assertIn('period="synthetic"', source)


if __name__ == "__main__":
    unittest.main()
