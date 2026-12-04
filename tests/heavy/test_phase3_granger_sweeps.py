"""Task 3.4.1 (D-035): the 1,000-seed sweeps of the Arm 1 Granger-BH estimator.

Heavy tier: about twenty minutes. Runs nightly, on a manual dispatch, and on a
pull request labelled run-heavy that changes the notebook, the harness or anything they read. The quick protocol and
Invariant 5 checks stay in tests/shared/test_phase3_granger_harness.py, whose
helpers these tests reuse. The test bodies are unchanged from that file.
"""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "shared"))
import _synthetic_validation as sv  # noqa: E402
import test_phase3_granger_harness as harness  # noqa: E402

GATED_SEEDS = harness.GATED_SEEDS
_finite_unit = harness._finite_unit
_fdp_se = harness._fdp_se
_rate_se = harness._rate_se


class GrangerSweepTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ns = harness.load_notebook_defs()
        cls.ref_cache = {}

    def factory(self, h):
        return lambda: self.ns["GrangerArm1Estimator"](h, ref_cache=self.ref_cache)

    def test_fdr_controlled_h1(self):
        report = sv.assert_fdr_controlled(self.factory(1), seeds=GATED_SEEDS, fdr=self.ns["BH_Q"])
        mean = _finite_unit(report.mean_fdp, "h=1 mean FDP")
        print(f"D-035 gated: h=1 mean_fdp {mean:.4f} gate 0.10 se {_fdp_se(report):.4f}", flush=True)

    def test_fdr_controlled_h6(self):
        report = sv.assert_fdr_controlled(self.factory(6), seeds=GATED_SEEDS, fdr=self.ns["BH_Q"])
        mean = _finite_unit(report.mean_fdp, "h=6 mean FDP")
        print(f"D-035 gated: h=6 mean_fdp {mean:.4f} gate 0.10 se {_fdp_se(report):.4f}", flush=True)

    def test_global_null_controlled_h1(self):
        rate = sv.assert_global_null_controlled(self.factory(1), seeds=GATED_SEEDS, fdr=self.ns["BH_Q"])
        rate = _finite_unit(rate, "h=1 global_null")
        print(f"D-035 gated: h=1 global_null {rate:.4f} gate 0.075 se {_rate_se(rate):.4f}", flush=True)

    def test_report_ungated_rates(self):
        rate6 = _finite_unit(
            sv.global_null_rejection_rate(self.factory(6), seeds=GATED_SEEDS),
            "h=6 global_null",
        )
        print(f"D-035 reported: h=6 global_null {rate6:.4f} gate 0.075 se {_rate_se(rate6):.4f}", flush=True)
        for horizon in (3, 12):
            report = sv.estimate_fdr(self.factory(horizon), seeds=GATED_SEEDS)
            mean = _finite_unit(report.mean_fdp, f"h={horizon} mean FDP")
            rate = _finite_unit(
                sv.global_null_rejection_rate(self.factory(horizon), seeds=GATED_SEEDS),
                f"h={horizon} global_null",
            )
            print(
                f"D-035 reported: h={horizon} mean_fdp {mean:.4f} gate 0.10 se {_fdp_se(report):.4f}",
                flush=True,
            )
            print(
                f"D-035 reported: h={horizon} global_null {rate:.4f} gate 0.075 se {_rate_se(rate):.4f}",
                flush=True,
            )
        trials = sv.estimate_fdr(self.factory(6), seeds=GATED_SEEDS).trials
        passed = _finite_unit(
            float(np.mean([trial.passes() for trial in trials])),
            "h=6 pass_rate",
        )
        print(f"D-035 reported: h=6 pass_rate {passed:.4f} gate none se {_rate_se(passed):.4f}", flush=True)


class FullBuildTests(unittest.TestCase):
    """Full 104-fold Phase 3 build: pinned EDGES_DIGEST, recomputed table digest, and workers=1 vs workers=2 parity."""

    PINNED_EDGES_DIGEST = "ad3da7a483c2738af48bbbed962195c94a774434db8116bbf19ac43c7013c353"

    @classmethod
    def setUpClass(cls):
        import tempfile

        from abacus_core.phase3_build import build_phase3, write_phase3

        cls.root = Path(__file__).resolve().parents[2]
        cls._tmp = tempfile.TemporaryDirectory()
        try:
            cls.build = build_phase3(cls.root, workers=2)
            cls.store = write_phase3(cls.build, Path(cls._tmp.name) / "store")
        except Exception:
            cls._tmp.cleanup()
            raise

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    def test_the_build_and_its_stored_copy_reproduce_the_pinned_edges_digest(self):
        from abacus_core import arm1_graph
        from abacus_core.model.graph_parallel import fixedb_digest, tables_digest
        from abacus_core.phase3_build import load_phase3

        self.assertEqual(self.build.edges_digest, self.PINNED_EDGES_DIGEST)
        loaded = load_phase3(self.store, self.root)
        loaded_tables_digest = tables_digest(loaded.tables)
        self.assertEqual(loaded_tables_digest, tables_digest(self.build.tables))
        self.assertEqual(loaded_tables_digest, self.build.tables_digest)
        self.assertEqual(loaded.tables_digest, loaded_tables_digest)
        if loaded.fixedb:
            self.assertEqual(fixedb_digest(loaded.fixedb), self.build.fixedb_digest)
        self.assertEqual(arm1_graph.edges_digest(loaded.final_edges()), self.PINNED_EDGES_DIGEST)

    def test_serial_check_matches_parallel_store_byte_for_byte(self):
        import json

        from abacus_core.phase3_build import MANIFEST, check_phase3

        checked = check_phase3(self.store, self.root, workers=1)
        self.assertTrue(checked["ok"])
        manifest = json.loads((self.store / MANIFEST).read_text(encoding="utf-8"))
        self.assertEqual(checked["content_digest"], manifest["content_digest"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
