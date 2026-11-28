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
from abacus_core import arm1_graph, asof_history

ROOT = Path(__file__).resolve().parents[2]
FROZEN_CONFIG = ROOT / "config" / "frozen_series_config_v1.json"
NOTEBOOK = ROOT / "notebook" / "Abacus_Unified_STGNN_FINAL.ipynb"
# The notebook keeps the t312_* helpers, which close over notebook globals; everything else lives in the modules.
DEFS_MARKERS = ("# 3.1.2-defs rolling folds and Granger HAC-Wald",)
MODULES = (asof_history, arm1_graph)
GATED_SEEDS = range(1000)


def _exec_modules(namespace: dict) -> None:
    # Executed into the caller's namespace, not imported, so tests that rebind a constant or stub a
    # function in the namespace change what the definitions see, as they did when the notebook defined them.
    for module in MODULES:
        path = Path(str(module.__file__))
        exec(compile(path.read_text(encoding="utf-8"), str(path), "exec"), namespace)


def load_notebook_defs(extra_markers: tuple[str, ...] = ()) -> dict:
    document = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    namespace = {"pd": pd, "np": np, "json": json, "hashlib": hashlib, "Path": Path}
    _exec_modules(namespace)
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
    # Until the notebook stops defining its own copies, run the modules last so they are what the tests exercise.
    _exec_modules(namespace)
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
        self.assertEqual(self.ns["primary_reference"](1), "wild_hc3")
        self.assertEqual(self.ns["primary_reference"](6), "fixedb")
        self.assertEqual(self.ns["ORIGIN_STEP_MONTHS"], 1)

    def test_invariant_5_h1(self):
        sv.assert_invariant_5(self.factory(1)(), SyntheticEconomy())
        print("D-035 gated: h=1 invariant_5 pass", flush=True)

    def test_primary_reference_is_fixedb_above_h1(self):
        for h in (3, 12):
            self.assertEqual(self.ns["primary_reference"](h), "fixedb", h)

    def test_registry_names_the_reference_the_notebook_runs(self):
        # The registry once said fixed_b_hac at h = 1 while the notebook ran OLS F; pin the two together.
        from abacus_core.tuning import registry

        labels = {"wild_hc3": "wild_bootstrap_hc3", "fixedb": "fixed_b_hac"}
        self.assertEqual(labels[self.ns["primary_reference"](1)], registry.PRIMARY_REFERENCE_SHORT_HORIZON)
        for h in (3, 6, 12):
            self.assertEqual(labels[self.ns["primary_reference"](h)], registry.PRIMARY_REFERENCE_LONG_HORIZON, h)

    def test_h1_primary_p_value_is_the_keyed_wild_bootstrap(self):
        # N2: h = 1 takes its primary statistic and p-value from the HC3 wild bootstrap,
        # seeded by (fold, h, cause, effect) as in the #224 D-035 runs.
        from abacus_core.model.wild_bootstrap import wild_hc3_pvalue

        ns = self.ns
        ends = pd.date_range("1990-01-31", periods=240, freq="ME")
        fold = ns["rolling_folds_for_horizon"](ends, 1)[0]
        values = np.random.default_rng(0).normal(size=(240, 2))
        frame = pd.DataFrame(values, columns=["x", "y"], index=pd.PeriodIndex(ends, freq="M"))
        table = ns["run_granger_family"](frame, frame, fold, 1, ["x", "y"], [], self.ref_cache, cpi_id=None)
        self.assertEqual(list(table["status"]), ["tested", "tested"])
        for row in table.itertuples(index=False):
            y, design, _kept = ns["pair_design"](
                frame[row.effect], frame[row.cause], 1, ns["granger_rows"](fold, 1), 1.0,
            )
            expected = wild_hc3_pvalue(y, design, ns["_CAUSE_COLS"], f"{fold.fold_id}|1|{row.cause}|{row.effect}")
            self.assertEqual(row.reference, "wild_hc3")
            self.assertEqual((row.stat_primary, row.p_raw), expected)
            self.assertNotEqual(row.p_raw, row.p_ols)

    def test_nw_bandwidth_values(self):
        got = {h: self.ns["nw_bandwidth"](h) for h in (1, 3, 6, 12)}
        self.assertEqual(got, {1: 4, 3: 4, 6: 5, 12: 11})

    def test_candidate_pairs_exclude_overlap_and_give_860(self):
        frozen = json.loads(FROZEN_CONFIG.read_text(encoding="utf-8"))
        nodes = [frozen["node_set"]["target"], *frozen["node_set"]["predictors"]]
        overlap = [tuple(pair) for pair in frozen["construction_overlap_pairs"]]
        self.assertEqual(len(nodes), 30)
        self.assertEqual(len(overlap), 5)
        admissible, excluded = self.ns["candidate_pairs"](nodes, overlap)
        self.assertEqual(len(admissible), 860)
        self.assertEqual(len(excluded), 10)
        blocked = {frozenset(pair) for pair in overlap}
        self.assertFalse([pair for pair in admissible if frozenset(pair) in blocked])
        self.assertEqual({frozenset(pair) for pair in excluded}, blocked)


if __name__ == "__main__":
    unittest.main(verbosity=2)
