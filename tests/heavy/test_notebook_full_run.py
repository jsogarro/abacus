"""Execute the whole notebook once, end to end, as the exported script.

This is the heavy tier: one execution takes tens of minutes because it runs
the real Phase 3 computation. It runs nightly, on a manual dispatch, and on a
pull request labelled run-heavy that changes the notebook or anything it reads. The fast checks
on the notebook's loading cells live in notebook/tests/test_starter_notebook.py.
"""

from pathlib import Path
import hashlib
import os
import subprocess
import sys
import tempfile
import unittest

import pandas as pd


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
        # Every usable CPU, never fewer than two: the graph build, fixed-b references and bundle build all fan out
        # over these workers (about 2x faster at 4 than at 2), and two or more forks the build so it is checked
        # against the pinned EDGES_DIGEST; a 1-vCPU runner would otherwise stay in-process. The digest does not
        # depend on the count, and graph_workers still caps the number by available RAM.
        workers = max(2, len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count() or 1)
        # A root, so the benchmark freeze, panels and tables are written and read back; the image has no git.
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "run"
            bundle = Path(directory) / "bundle"
            environment = {"ABACUS_CODE_COMMIT": "0" * 40, **os.environ, "ABACUS_GRAPH_WORKERS": str(workers),
                           "ABACUS_6A_ROOT": str(root), "ABACUS_6A_BUNDLE": str(bundle),
                           "ABACUS_6A_COMMIT": "0" * 40}
            result = subprocess.run(
                [sys.executable, "-I", "-B", "-c", RUN_EXPORT, str(script)],
                cwd=directory,
                env=environment,
                capture_output=True,
                text=True,
            )
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertIn("parity against FINAL_EDGES holds", result.stdout)
            # No ABACUS_6A_FULL and no freeze: the run builds the bundle and scores validation only (Heera, #232).
            self.assertIn("6a.2.4 test: not scored", result.stdout)
            self.assertNotIn("6a.2.4 test headline", result.stdout)
            self.check_bundle_is_one_run_validation_accepts(bundle)
            self.check_benchmark_record(root)
        self.assertIn("Rows: 432", result.stdout)
        self.assertIn("Columns: 464", result.stdout)
        self.assertIn("Source level channels: 33", result.stdout)
        self.assertIn("master_features_source-preview-v5-monthly-native-level-v1.csv", result.stdout)

    def check_bundle_is_one_run_validation_accepts(self, bundle):
        # The cell already asserts the bundle's folds, floors and read-back; what it cannot see
        # is run-validation's own refusals: a bundle from another tree, or one a provider refuses.
        from abacus_core.tuning.bundle import code_digest, load_bundle
        from abacus_core.tuning.providers import provider_readiness

        loaded = load_bundle(bundle)
        self.assertEqual(loaded.manifest.code_digest, code_digest(ROOT))
        readiness = provider_readiness(loaded.inputs)
        self.assertEqual(readiness.state, "ready", readiness.reasons)
        self.assertEqual(loaded.manifest.code_commit, "0" * 40)

    def check_benchmark_record(self, root):
        from abacus_core.model.artefacts import BENCHMARK_FREEZE, read_benchmark_freeze, read_panel

        freeze = read_benchmark_freeze(root)
        self.assertEqual(freeze.digest, hashlib.sha256((root / BENCHMARK_FREEZE).read_bytes()).hexdigest())
        self.assertEqual({family for family, _ in freeze.configs}, {"bridge", "sarima", "xgboost"})
        stored = read_panel(root / "panels" / "benchmarks-validation", freeze_digest=None)
        self.assertEqual(stored.panel["model_id"].nunique(), 6)
        self.assertFalse((root / "panels" / "benchmarks-test").exists())       # no test fit without a verified freeze
        for name in ("a14-validation", "a14-headline-validation", "a14-coverage-validation",
                     "paired-loss-validation", "sarima-fallbacks"):
            self.assertTrue((root / "benchmarks" / f"{name}.csv").is_file(), name)
        self.assertEqual(sorted(p.name for p in (root / "benchmarks").glob("*-test.csv")), [])
        fallbacks = pd.read_csv(root / "benchmarks" / "sarima-fallbacks.csv")
        self.assertEqual(list(fallbacks.columns), ["period", "h", "candidate_id", "fold_id"])
        self.assertLessEqual(set(fallbacks["period"]), {"validation"})
        self.assertFalse(fallbacks.duplicated().any())


if __name__ == "__main__":
    unittest.main()
