"""Task 3.4.1: the Arm 1 Granger-BH estimator against the 2.2.4 synthetic-validation harness (D-035).

The 1,000-seed sweeps live in tests/heavy/test_phase3_granger_sweeps.py, which
reuses the helpers defined here.
"""
import hashlib
import json
import math
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

import _synthetic_validation as sv
from _mocks import SyntheticEconomy

ROOT = Path(__file__).resolve().parents[2]
NOTEBOOK = ROOT / "notebook" / "Abacus_Unified_STGNN_FINAL.ipynb"
DEFS_MARKERS = (
    "# 1.3.0-defs monthly aggregation",
    "# 3.1.1-1 frozen flags and the Arm 1 applicator",
    "# 3.1.2-defs rolling folds and Granger HAC-Wald",
    "# 3.1.3-defs BH, BY, raw EdgeSets and the Arm 1 estimator",
)
GATED_SEEDS = range(1000)


def load_notebook_defs(extra_markers: tuple[str, ...] = ()) -> dict:
    document = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    namespace = {"pd": pd, "np": np, "json": json, "hashlib": hashlib, "Path": Path}
    for marker in (*DEFS_MARKERS, *extra_markers):
        matches = []
        for cell in document["cells"]:
            if cell.get("cell_type") != "code":
                continue
            source = "".join(cell.get("source", []))
            if source.startswith(marker):
                matches.append(source)
        if len(matches) != 1:
            raise AssertionError(f"{marker} matched {len(matches)} cells")
        exec(compile(matches[0], marker, "exec"), namespace)
    return namespace


def _finite_unit(value: float, label: str) -> float:
    number = float(value)
    if not math.isfinite(number) or not 0.0 <= number <= 1.0:
        raise AssertionError(f"{label} is not a finite number in [0, 1]: {number}")
    return number


def _fdp_se(report) -> float:
    values = np.array([trial.false_discovery_proportion for trial in report.trials], dtype=float)
    return float(values.std(ddof=0) / math.sqrt(values.size))


def _rate_se(rate: float, count: int = 1000) -> float:
    return float(math.sqrt(rate * (1.0 - rate) / count))


class GrangerHarnessTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ns = load_notebook_defs()
        cls.ref_cache = {}

    def factory(self, h):
        return lambda: self.ns["GrangerArm1Estimator"](h, ref_cache=self.ref_cache)

    def test_protocol_shape(self):
        estimator = self.factory(1)()
        self.assertIsInstance(estimator.name, str)
        self.assertEqual(estimator.arm, "arm1")
        self.assertEqual(estimator.horizon, 1)
        self.assertTrue(callable(estimator.estimate))
        self.assertEqual(self.ns["primary_reference"](1), "ols")
        self.assertEqual(self.ns["primary_reference"](6), "fixedb")
        self.assertEqual(self.ns["ORIGIN_STEP_MONTHS"], 1)

    def test_invariant_5_h1(self):
        sv.assert_invariant_5(self.factory(1)(), SyntheticEconomy())
        print("D-035 gated: h=1 invariant_5 pass", flush=True)


if __name__ == "__main__":
    unittest.main(verbosity=2)
