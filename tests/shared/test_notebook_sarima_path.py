"""Tests for change a: the notebook's SARIMA path uses the registered C.5 policy.

They drive the notebook cell's own `t511_fit_one`, so they pin the cell's behaviour
rather than re-testing `sarima_adapter`.  Both branches are mocked at the boundary,
so a stand-in fold carrying only `fold_id` is enough.
"""
import json
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np
import pandas as pd

from abacus_core.benchmarks.sarima_baseline import SARIMABenchmark
from abacus_core.benchmarks.tuning import SARIMA_ORDER_RULES
from abacus_core.tuning.protocol import FIRST_TEST_FOLD_ID

ROOT = Path(__file__).resolve().parents[2]
NOTEBOOK = ROOT / "notebook/Abacus_Unified_STGNN_FINAL.ipynb"
CELL_ID = "03d17010"


def cell_source() -> str:
    cells = json.loads(NOTEBOOK.read_text(encoding="utf-8"))["cells"]
    return "".join(next(c["source"] for c in cells if c.get("id") == CELL_ID))


def fit_one_source() -> str:
    source = cell_source()
    return source[source.index("def t511_fit_one("):source.index("\ndef t511_fit_candidate_on_folds(")]


def load_fit_one(search=None, adapter=None):
    """The cell's `t511_fit_one`, bound to the names it reads.

    The cell binds `sarima_adapter` at exec time, so a test must supply the stand-in
    here rather than patching the module afterwards.
    """
    search = search or mock.Mock(name="select_order_by_aicc")
    adapter = adapter or mock.Mock(name="sarima_adapter")
    namespace = {
        "np": np,
        "pd": pd,
        "SARIMABenchmark": SARIMABenchmark,
        "select_order_by_aicc": search,
        "sarima_adapter": adapter,
        "FIRST_TEST_FOLD_ID": FIRST_TEST_FOLD_ID,
        "t511_cpi_level": pd.Series([1.0]),
        "t511_cpi_known_at": pd.Series([pd.Timestamp("2000-01-31")]),
    }
    exec(compile(fit_one_source(), CELL_ID, "exec"), namespace)
    return namespace["t511_fit_one"], search, adapter


def candidate(rule_id):
    return next(c for c in SARIMA_ORDER_RULES if c.candidate_id == rule_id)


class FitOneTests(unittest.TestCase):
    def test_a_validation_fold_goes_through_the_registered_adapter(self):
        """The registered path is the one that runs the ladder and the fallback."""
        sentinel = object()
        adapter = mock.Mock(
            name="sarima_adapter",
            return_value=SimpleNamespace(
                benchmark=sentinel, selection=SimpleNamespace(fallback=False)
            ),
        )
        fit_one, _, _ = load_fit_one(adapter=adapter)
        fold = SimpleNamespace(fold_id=FIRST_TEST_FOLD_ID - 1)

        result, fell_back = fit_one(candidate("S2"), fold, 1)

        self.assertIs(result, sentinel)
        self.assertFalse(fell_back)
        adapter.assert_called_once()
        self.assertEqual(adapter.call_args.kwargs["s_id"], "S2")

    def test_a_validation_fold_reports_the_labelled_airline_fallback(self):
        """Amendment 4 registers the substitution as labelled, so the cell must carry it."""
        adapter = mock.Mock(
            name="sarima_adapter",
            return_value=SimpleNamespace(
                benchmark=object(), selection=SimpleNamespace(fallback=True)
            ),
        )
        fit_one, _, _ = load_fit_one(adapter=adapter)

        _result, fell_back = fit_one(candidate("S2"), SimpleNamespace(fold_id=0), 1)

        self.assertTrue(fell_back)

    def test_a_validation_fold_of_every_fixed_rule_uses_the_adapter(self):
        """S1-S3 all get the registered policy, not only S4."""
        for rule_id in ("S1", "S2", "S3"):
            with self.subTest(rule_id=rule_id):
                adapter = mock.Mock(
                    name="sarima_adapter",
                    return_value=SimpleNamespace(
                        benchmark="x", selection=SimpleNamespace(fallback=False)
                    ),
                )
                fit_one, _, _ = load_fit_one(adapter=adapter)
                fit_one(candidate(rule_id), SimpleNamespace(fold_id=0), 1)
                adapter.assert_called_once()

    def test_a_test_fold_fits_the_frozen_order_without_the_adapter(self):
        """A fallback on a test fold would score a model other than the frozen one."""
        adapter = mock.Mock(name="sarima_adapter")
        fit_one, _, _ = load_fit_one(adapter=adapter)
        fold = SimpleNamespace(fold_id=FIRST_TEST_FOLD_ID)

        with mock.patch.object(SARIMABenchmark, "fit", return_value="direct"):
            result, fell_back = fit_one(candidate("S2"), fold, 1)

        self.assertEqual(result, "direct")
        self.assertFalse(fell_back)
        adapter.assert_not_called()

    def test_a_s4_test_fold_still_searches_its_own_order(self):
        """S4 has no frozen order, so the test-fold branch must still search."""
        search = mock.Mock(name="select_order_by_aicc")
        search.return_value = ("searched", (1, 1, 1), (0, 1, 1, 12), 1.0, ())
        adapter = mock.Mock(name="sarima_adapter")
        fit_one, _, _ = load_fit_one(search=search, adapter=adapter)

        result, fell_back = fit_one(candidate("S4"), SimpleNamespace(fold_id=FIRST_TEST_FOLD_ID), 1)

        self.assertEqual(result, "searched")
        self.assertFalse(fell_back)
        search.assert_called_once()
        adapter.assert_not_called()


class CatchTests(unittest.TestCase):
    """The cell must survive the three statsmodels failures, not abort on them."""

    def test_the_catch_names_the_four_registered_types(self):
        source = cell_source()
        self.assertIn(
            "except (ContractViolation, ValueError, RuntimeError, np.linalg.LinAlgError) as t511_error:",
            source,
        )
        self.assertNotIn("except ContractViolation as t511_error:", source)


if __name__ == "__main__":
    unittest.main()
