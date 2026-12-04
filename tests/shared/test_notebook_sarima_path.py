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
import contextlib
import io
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

ASOF_LEVEL = pd.Series([2.0])
ASOF_KNOWN_AT = pd.Series([pd.Timestamp("2000-02-29")])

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


def load_fit_one(search=None, adapter=None, ladder=None, asof_inputs=None):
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
        "t511_asof_inputs": asof_inputs or mock.Mock(
            name="t511_asof_inputs", return_value=(ASOF_LEVEL, ASOF_KNOWN_AT)
        ),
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
    def test_every_path_fits_on_the_as_of_levels_not_first_release(self):
        """DU-011: SARIMA reads the same as-of CPI levels as the other benchmarks."""
        for fold_id in (0, FIRST_TEST_FOLD_ID):
            for rule_id in ("S2", "S4"):
                with self.subTest(fold_id=fold_id, rule_id=rule_id):
                    search = mock.Mock(
                        name="select_order_by_aicc",
                        return_value=SimpleNamespace(benchmark="b", attempts=()),
                    )
                    adapter = mock.Mock(
                        name="sarima_adapter",
                        return_value=SimpleNamespace(
                            benchmark="b", selection=SimpleNamespace(fallback=False)
                        ),
                    )
                    ladder = mock.Mock(name="fit_with_ladder", return_value=("b", False, ()))
                    fit_one, *_ = load_fit_one(search=search, adapter=adapter, ladder=ladder)
                    fold = SimpleNamespace(fold_id=fold_id)

                    fit_one(candidate(rule_id), fold, 1)

                    fitted = next(m for m in (search, adapter, ladder) if m.called)
                    self.assertIs(fitted.call_args.args[2], ASOF_LEVEL)
                    self.assertIs(fitted.call_args.args[3], ASOF_KNOWN_AT)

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


class FallbackRecordingTests(unittest.TestCase):
    """The whole cell, run with stub fits: a fallback reaches select_candidate at its own
    horizon and fold, and a test-fold fallback reaches SARIMA_TEST_FALLBACKS."""

    PLANTED_H = 3
    VALIDATION_FALLBACK = ("S2", 7)        # a losing candidate's validation fold
    TEST_FALLBACK = 50                     # a test fold of the winner, S1

    @staticmethod
    def dated_history(month_ends):
        """A CPI history whose every level is the ordinal of the date it was read as of."""
        def history(_events, asof, *_args, **_kwargs):
            return pd.DataFrame({"CPIAUCNS": float(asof.toordinal())},
                                index=pd.PeriodIndex(month_ends, freq="M")), None
        return history

    def run_cell(self, test_period=True):
        from abacus_core.benchmarks import sarima_baseline, tuning
        from abacus_core.timing import TimingPolicy, build_monthly_folds, scoreable_validation_origins
        from abacus_core.tuning import benchmarks

        month_ends = pd.date_range("1990-01-31", "2025-12-31", freq="ME")
        horizons = (1, 3, 6, 12)
        folds = {
            h: build_monthly_folds(month_ends, TimingPolicy(
                mode="rolling", rolling_window_years=10, validation_months=0, test_months=3,
                embargo_months=max(3, h - 1), purge_months=h, rolling_status="verified",
            ), n_folds=None, min_train_months=1)
            for h in horizons
        }
        targets = {}
        for h in horizons:
            values = np.linspace(1.0, 2.0, len(month_ends))
            values[-h:] = np.nan
            targets[h] = pd.DataFrame({"origin": month_ends, "target_value": values,
                                       "target_available": ~np.isnan(values)})
        offset = {"S1": 0.0, "S2": 0.1, "S3": 0.2, "S4": 0.3}          # S1 wins at every horizon
        by_order = {c.order: c.candidate_id for c in SARIMA_ORDER_RULES}

        def model(candidate_id, fold, h):
            values = targets[h]["target_value"].fillna(0.0)
            return SimpleNamespace(predict=lambda: tuple(
                SimpleNamespace(origin=fold.month_ends[p], value=float(values.iloc[p]) + offset[candidate_id])
                for p in fold.test_positions))

        self.fit_levels = {}

        def adapter(fold, h, *_args, s_id, **_kwargs):
            self.fit_levels[(fold.fold_id, h)] = _args[0]
            planted = (s_id, fold.fold_id) == self.VALIDATION_FALLBACK and h == self.PLANTED_H
            return SimpleNamespace(benchmark=model(s_id, fold, h), selection=SimpleNamespace(fallback=planted))

        def ladder(fold, h, *_args, order, **_kwargs):
            self.fit_levels[(fold.fold_id, h)] = _args[0]
            planted = fold.fold_id == self.TEST_FALLBACK and h == self.PLANTED_H
            return model(by_order[order], fold, h), planted, ()

        namespace = {
            "pd": pd, "np": np, "HORIZONS": horizons, "month_ends": month_ends, "T6A_ROOT": None,
            "T6A_TEST_PERIOD": test_period, "T5_RECORDED": None,
            "FOLD_ASOF": [None] * len(folds[1]), "t312_folds": folds,
            "t312_trim": {h: scoreable_validation_origins(f, h) for h, f in folds.items()},
            "t312_fd_level": pd.Series(1.0, index=pd.PeriodIndex(month_ends, freq="M")),
            "t312_fd_cpi": pd.DataFrame({"known_at": month_ends}, index=pd.PeriodIndex(month_ends, freq="M")),
            "cpi_pi_target_frames": targets,
            "monthly_history_asof": self.dated_history(month_ends),
            "t311_events_by_series": None, "t311_policies": None, "t311_first_vintages": None,
        }
        with mock.patch.object(benchmarks, "sarima_adapter", adapter), \
                mock.patch.object(sarima_baseline, "fit_with_ladder", ladder), \
                mock.patch.object(sarima_baseline, "select_order_by_aicc", side_effect=AssertionError("S4 lost")), \
                mock.patch.object(tuning, "select_candidate", wraps=tuning.select_candidate) as spy, \
                contextlib.redirect_stdout(io.StringIO()):
            exec(compile(cell_source(), CELL_ID, "exec"), namespace)
        return namespace, spy

    def test_a_fallback_reaches_selection_and_the_record_at_its_own_horizon(self):
        from abacus_core.benchmarks.tuning import sarima_fallback_frame

        namespace, spy = self.run_cell()
        candidate_id, fold_id = self.VALIDATION_FALLBACK
        seen = {}
        for call in spy.call_args_list:
            seen[call.args[1]] = call.kwargs["fallbacks"]
        for h in (1, 3, 6, 12):
            expected = {c.candidate_id: () for c in SARIMA_ORDER_RULES}
            if h == self.PLANTED_H:
                expected[candidate_id] = (fold_id,)
            with self.subTest(h=h):
                self.assertEqual(seen[h], expected)
        self.assertEqual({h: dict(v) for h, v in namespace["SARIMA_TEST_FALLBACKS"].items()},
                         {1: {}, 3: {(self.TEST_FALLBACK, 3): True}, 6: {}, 12: {}})
        winners = {h: r.selected_candidate_id for h, r in namespace["SARIMA_SELECTIONS"].items()}
        self.assertEqual(set(winners.values()), {"S1"})
        rows = sarima_fallback_frame(namespace["SARIMA_CANDIDATE_VALIDATION_FALLBACKS"],
                                     namespace["SARIMA_TEST_FALLBACKS"], winners)
        self.assertEqual(rows.values.tolist(), [["validation", 3, "S2", 7], ["test", 3, "S1", self.TEST_FALLBACK]])

    def test_without_the_test_authority_no_test_fold_is_fit(self):
        # D-103 (Heera, #232): a bundle or validation run fits the validation folds only, and the
        # cell's own count check still holds when the test folds are left out.
        namespace, _spy = self.run_cell(test_period=False)
        test_keys = {(w.fold_id, h) for h, ws in namespace["T511_TEST_FOLDS"].items() for w in ws}
        validation_keys = {(w.fold_id, h) for h, ws in namespace["T511_VALIDATION_FOLDS"].items() for w in ws}
        self.assertTrue(test_keys)
        self.assertEqual(set(self.fit_levels) & test_keys, set())
        self.assertEqual(set(namespace["SARIMA_FORECASTS"]) | set(namespace["SARIMA_FIT_FAILURES"]), validation_keys)
        self.assertEqual(namespace["SARIMA_TEST_FALLBACKS"], {})

    def test_every_fit_reads_the_snapshots_at_the_dates_asof_cpi_inputs_names(self):
        # DU-011 (L15): the cell must hand each fit the as-of series, read at test_start for the
        # estimation rows and at the folding origin for each walked row. An empty snapshot or
        # one read at a later date changes these levels.
        from abacus_core.benchmarks.sarima_baseline import asof_cpi_inputs

        namespace, _spy = self.run_cell()
        history = self.dated_history(namespace["month_ends"])

        def snapshot(date):
            return history(None, date)[0].loc[:date.to_period("M"), "CPIAUCNS"]

        folds = {(w.fold_id, h): w for h, ws in namespace["t312_folds"].items() for w in ws}
        self.assertEqual(set(self.fit_levels) - set(folds), set())
        self.assertGreater(len(self.fit_levels), 100)
        for key, level in self.fit_levels.items():
            expected = asof_cpi_inputs(
                folds[key], namespace["t511_cpi_level"], namespace["t511_cpi_known_at"], snapshot,
            )[0]
            with self.subTest(key=key):
                self.assertEqual(level.tolist(), expected.tolist())
                self.assertNotEqual(level.tolist(), namespace["t511_cpi_level"].tolist())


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
