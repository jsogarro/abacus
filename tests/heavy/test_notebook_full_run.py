"""Execute the whole notebook once, end to end, as the exported script.

This is the heavy tier: one execution takes tens of minutes because it runs
the real Phase 3 computation. It runs nightly, on a manual dispatch, and on a
pull request labelled run-heavy that changes the notebook or anything it reads. The fast checks
on the notebook's loading cells live in notebook/tests/test_starter_notebook.py.
"""

from pathlib import Path
import os
import subprocess
import sys
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[2]
NOTEBOOK = ROOT / "notebook/Abacus_Unified_STGNN_FINAL.ipynb"

sys.path.insert(0, str(ROOT / "notebook/tests"))
from test_starter_notebook import IMPORT_GUARD  # noqa: E402

RUN_EXPORT = IMPORT_GUARD + r'''
import runpy
import sys
runpy.run_path(sys.argv[1], run_name="__main__")
'''


class NotebookFullRunTest(unittest.TestCase):
    def test_export_runs_end_to_end_outside_checkout_reading_only_its_csv(self):
        # Every cell runs, so every assertion the notebook makes about its own
        # results is checked, with the forbidden-import guard active throughout.
        script = NOTEBOOK.with_suffix(".py")
        # Two workers, so every run forks the graph build and checks it against the pinned
        # EDGES_DIGEST; a 2-vCPU runner would otherwise resolve to one worker and stay in-process.
        environment = {**os.environ, "ABACUS_GRAPH_WORKERS": "2"}
        with tempfile.TemporaryDirectory() as directory:
            result = subprocess.run(
                [sys.executable, "-I", "-B", "-c", RUN_EXPORT, str(script)],
                cwd=directory,
                env=environment,
                capture_output=True,
                text=True,
            )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("Rows: 432", result.stdout)
        self.assertIn("Columns: 464", result.stdout)
        self.assertIn("Source level channels: 33", result.stdout)
        self.assertIn("master_features_source-preview-v5-monthly-native-level-v1.csv", result.stdout)


if __name__ == "__main__":
    unittest.main()
