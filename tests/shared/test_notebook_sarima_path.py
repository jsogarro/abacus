"""The notebook's SARIMA path applies the registered C.5 policy at both stages.

They drive the notebook cell's own `t511_fit_one`, so they pin the cell's behaviour
rather than re-testing `sarima_adapter` or `fit_with_ladder`.  Every branch is mocked at
the boundary, so a stand-in fold carrying only `fold_id` is enough.

C.5 calls the ladder and the airline fallback "fixed numerical policy, not a tuning axis",
so a validation fold and a test fold run the same ladder and the same labelled fallback.
The fallback order is the registry's `SARIMA_FALLBACK_RULE` (S1), never a local default:
a local default is how the S4 search came to substitute S2's order while its log said
"airline" (review of #222).
"""
import json
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np
import pandas as pd

from abacus_core.benchmarks.sarima_baseline import SARIMABenchmark, AicSearchAttempt
from abacus_core.benchmarks.tuning import SARIMA_ORDER_RULES
from abacus_core.tuning.protocol import FIRST_TEST_FOLD_ID
from abacus_core.tuning.registry import SARIMA_FALLBACK_RULE

AIRLINE = next(c for c in SARIMA_ORDER_RULES if c.candidate_id == SARIMA_FALLBACK_RULE)

ROOT = Path(__file__).resolve().parents[2]
NOTEBOOK = ROOT / "notebook/Abacus_Unified_STGNN_FINAL.ipynb"
CELL_ID = "03d17010"


def cell_source() -> str:
    cells = json.loads(NOTEBOOK.read_text(encoding="utf-8"))["cells"]
    return "".join(next(c["source"] for c in cells if c.get("id") == CELL_ID))


def fit_one_source() -> str:
    source = cell_source()
    return source[source.index("def t511_fit_one("):source.index("\ndef t511_fit_candidate_on_folds(")]


def load_fit_one(search=None, adapter=None, ladder=None):
    """The cell's `t511_fit_one`, bound to the names it reads.

    The cell binds `sarima_adapter` at exec time, so a test must supply the stand-in
    here rather than patching the module afterwards.
    """
    search = search or mock.Mock(name="select_order_by_aicc")
    adapter = adapter or mock.Mock(name="sarima_adapter")
    ladder = ladder or mock.Mock(name="fit_with_ladder")
    namespace = {
        "np": np,
        "pd": pd,
        "SARIMABenchmark": SARIMABenchmark,
        "select_order_by_aicc": search,
        "fit_with_ladder": ladder,
        "sarima_adapter": adapter,
        "SARIMA_ORDER_RULES": SARIMA_ORDER_RULES,
        "SARIMA_FALLBACK_RULE": SARIMA_FALLBACK_RULE,
        "T511_AIRLINE": AIRLINE,
        "FIRST_TEST_FOLD_ID": FIRST_TEST_FOLD_ID,
        "t511_cpi_level": pd.Series([1.0]),
        "t511_cpi_known_at": pd.Series([pd.Timestamp("2000-01-31")]),
    }
    exec(compile(fit_one_source(), CELL_ID, "exec"), namespace)
    return namespace["t511_fit_one"], search, adapter, ladder


def candidate(rule_id):
    return next(c for c in SARIMA_ORDER_RULES if c.candidate_id == rule_id)


class AirlineRuleTests(unittest.TestCase):
    def test_the_fallback_order_is_the_registry_s1_rule(self):
        """C.5 registers S1 as the airline fallback; the cell reads it, it does not assume it."""
        self.assertEqual(SARIMA_FALLBACK_RULE, "S1")
        self.assertEqual(AIRLINE.order, (0, 1, 1))
        self.assertEqual(AIRLINE.seasonal_order, (0, 1, 1, 12))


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
        fit_one, _, _, _ = load_fit_one(adapter=adapter)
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
        fit_one, _, _, _ = load_fit_one(adapter=adapter)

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
                fit_one, _, _, _ = load_fit_one(adapter=adapter)
                fit_one(candidate(rule_id), SimpleNamespace(fold_id=0), 1)
                adapter.assert_called_once()

    def test_a_test_fold_of_a_fixed_rule_runs_the_ladder(self):
        """C.5 makes the ladder fixed numerical policy, so the test stage runs it too."""
        ladder = mock.Mock(name="fit_with_ladder", return_value=("laddered", False, ()))
        adapter = mock.Mock(name="sarima_adapter")
        fit_one, _, _, _ = load_fit_one(adapter=adapter, ladder=ladder)

        result, fell_back = fit_one(
            candidate("S2"), SimpleNamespace(fold_id=FIRST_TEST_FOLD_ID), 1
        )

        self.assertEqual(result, "laddered")
        self.assertFalse(fell_back)
        adapter.assert_not_called()
        self.assertEqual(ladder.call_args.kwargs["order"], (1, 1, 1))
        self.assertEqual(ladder.call_args.kwargs["fallback_order"], AIRLINE.order)
        self.assertEqual(
            ladder.call_args.kwargs["fallback_seasonal_order"], AIRLINE.seasonal_order
        )

    def test_a_test_fold_reports_the_labelled_airline_fallback(self):
        """Amendment 4: the substitution is labelled on the test stage too."""
        ladder = mock.Mock(name="fit_with_ladder", return_value=("laddered", True, ()))
        fit_one, _, _, _ = load_fit_one(ladder=ladder)

        _result, fell_back = fit_one(
            candidate("S2"), SimpleNamespace(fold_id=FIRST_TEST_FOLD_ID), 1
        )

        self.assertTrue(fell_back)

    def test_a_s4_test_fold_searches_with_the_registered_fallback(self):
        """S4 has no frozen order, so its test fold searches and labels its own fallback."""
        search = mock.Mock(name="select_order_by_aicc")
        search.return_value = SimpleNamespace(
            benchmark="searched",
            attempts=(AicSearchAttempt((0, 1, 1), (0, 1, 1, 12), "fallback", True, "airline fallback"),),
        )
        adapter = mock.Mock(name="sarima_adapter")
        fit_one, _, _, _ = load_fit_one(search=search, adapter=adapter)

        result, fell_back = fit_one(
            candidate("S4"), SimpleNamespace(fold_id=FIRST_TEST_FOLD_ID), 1
        )

        self.assertEqual(result, "searched")
        self.assertTrue(fell_back)
        self.assertEqual(search.call_args.kwargs["fallback_order"], AIRLINE.order)
        self.assertEqual(
            search.call_args.kwargs["fallback_seasonal_order"], AIRLINE.seasonal_order
        )
        adapter.assert_not_called()

    def test_a_s4_test_fold_that_fitted_its_own_order_is_not_labelled(self):
        search = mock.Mock(name="select_order_by_aicc")
        search.return_value = SimpleNamespace(
            benchmark="searched",
            attempts=(AicSearchAttempt((1, 1, 1), (0, 1, 1, 12), "lbfgs", True, ""),),
        )
        fit_one, _, _, _ = load_fit_one(search=search)

        _result, fell_back = fit_one(
            candidate("S4"), SimpleNamespace(fold_id=FIRST_TEST_FOLD_ID), 1
        )

        self.assertFalse(fell_back)


class CatchTests(unittest.TestCase):
    """The cell must survive the three statsmodels failures, not abort on them."""

    def test_the_fallback_label_is_filtered_to_the_horizon_being_selected(self):
        """The label is per (family, h): a four-horizon total on every row is wrong by
        construction, so the join must filter on the horizon it is selecting for."""
        source = cell_source()
        self.assertIn(
            "fallback_ids_at_horizon(SARIMA_CANDIDATE_VALIDATION_FALLBACKS, t511_h)",
            source,
        )
        self.assertNotIn("t511_candidate_id: len(t511_folds)", source)

    def test_the_catch_names_the_four_registered_types(self):
        source = cell_source()
        self.assertIn(
            "except (ContractViolation, ValueError, RuntimeError, np.linalg.LinAlgError) as t511_error:",
            source,
        )
        self.assertNotIn("except ContractViolation as t511_error:", source)


if __name__ == "__main__":
    unittest.main()
