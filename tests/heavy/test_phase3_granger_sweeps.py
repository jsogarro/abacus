"""Task 3.4.1 (D-035): the 1,000-seed sweeps of the Arm 1 Granger-BH estimator.

Heavy tier. The seeds of each sweep run across processes (ABACUS_SWEEP_WORKERS) and the
h=6 sweep runs once. Runs nightly, on a manual dispatch, and on a
pull request labelled run-heavy that changes the notebook, the harness or anything they read. The quick protocol and
Invariant 5 checks stay in tests/shared/test_phase3_granger_harness.py, whose
helpers these tests reuse. The sweeps' trial loops are the same as that file's; only how many processes run them differs.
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
        cls._h6_fdr = None

    def h6_fdr_report(self):
        """The h=6 FDR sweep, run on first use and shared by the gated and the reporting test."""
        if self._h6_fdr is None:
            type(self)._h6_fdr = sv.assert_fdr_controlled(
                self.factory(6), seeds=GATED_SEEDS, fdr=self.ns["BH_Q"])
        self.assertEqual(len(self._h6_fdr.trials), len(GATED_SEEDS))
        return self._h6_fdr

    def factory(self, h):
        return lambda: self.ns["GrangerArm1Estimator"](h, ref_cache=self.ref_cache)

    def test_fdr_controlled_h1(self):
        report = sv.assert_fdr_controlled(self.factory(1), seeds=GATED_SEEDS, fdr=self.ns["BH_Q"])
        mean = _finite_unit(report.mean_fdp, "h=1 mean FDP")
        print(f"D-035 gated: h=1 mean_fdp {mean:.4f} gate 0.10 se {_fdp_se(report):.4f}", flush=True)

    def test_fdr_controlled_h6(self):
        report = self.h6_fdr_report()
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
        trials = self.h6_fdr_report().trials
        passed = _finite_unit(
            float(np.mean([trial.passes() for trial in trials])),
            "h=6 pass_rate",
        )
        print(f"D-035 reported: h=6 pass_rate {passed:.4f} gate none se {_rate_se(passed):.4f}", flush=True)


if __name__ == "__main__":
    unittest.main(verbosity=2)
