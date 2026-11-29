"""The notebook reads a recorded benchmark panel when ``ABACUS_BENCH_ROOT`` is set, and fits the benchmarks otherwise.

With the switch set, SARIMA, full-pool XGBoost and the gasoline-oil bridge come from the verified panel and none of
their fit functions is reached; the cheap benchmarks are still computed and must equal the panel's rows. A root that
does not verify raises and nothing falls back to fitting.
"""

import ast
import contextlib
import io
import json
import os
import shutil
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np
import pandas as pd

from abacus_core.recorded_benchmarks import RecordedBenchmarkError, RecordedBenchmarks

ROOT = Path(__file__).resolve().parents[2]
NOTEBOOK = ROOT / "notebook/Abacus_Unified_STGNN_FINAL.ipynb"
RECORDED_ROOT = ROOT / "verification/6a-arm1-oos/root"
SWITCH = "ABACUS_BENCH_ROOT"
LOAD, BRIDGE, SARIMA, XGBOOST, SUMMARY, ADAPT, PERSIST = (
    "t5bench-load", "44052a88", "03d17010", "c4b90ef3", "133b0394", "872e19a7", "t6a24-persist")
SARIMA_ID, XGBOOST_ID = "sarima_univariate", "xgboost_full_pool"


class Reached(BaseException):
    """A fit function ran; a BaseException so no handler in a cell can swallow it."""


def reached(*_args, **_kwargs):
    raise Reached


def cells():
    return {c.get("id"): "".join(c["source"]) for c in json.loads(NOTEBOOK.read_text())["cells"]
            if c["cell_type"] == "code"}


def run(cell_id, namespace):
    with contextlib.redirect_stdout(io.StringIO()) as printed:
        exec(compile(cells()[cell_id], cell_id, "exec"), namespace)
    return printed.getvalue()


class StaticTests(unittest.TestCase):
    def test_the_switch_is_read_once_and_the_loader_called_once_outside_any_handler(self):
        named = [k for k, s in cells().items() for n in ast.walk(ast.parse(s))
                 if isinstance(n, ast.Constant) and n.value == SWITCH]
        self.assertEqual(named, [LOAD])
        calls = [n for s in cells().values() for n in ast.walk(ast.parse(s))
                 if isinstance(n, ast.Call) and getattr(n.func, "id", "") == "load_recorded_benchmarks"]
        self.assertEqual(len(calls), 1)
        for source in cells().values():
            for node in ast.walk(ast.parse(source)):
                if isinstance(node, ast.Try):
                    self.assertNotIn("load_recorded_benchmarks", ast.unparse(node))

    def test_every_fit_is_behind_the_switch(self):
        """No benchmark fit call sits outside an ``if T5_RECORDED ...`` branch."""
        for cell_id, fits in ((BRIDGE, {"bridge_benchmark"}), (SARIMA, {"sarima_adapter", "fit_with_ladder",
                              "select_order_by_aicc", "t511_fit_candidate_on_folds"}),
                              (XGBOOST, {"FullPoolXGBoostBenchmark", "t522_fit_candidate_on_folds",
                                         "t521_build_features"})):
            tree = ast.parse(cells()[cell_id])
            guarded = {id(n) for g in tree.body if isinstance(g, ast.If) and "T5_RECORDED" in ast.unparse(g.test)
                       for n in ast.walk(g)}
            for node in ast.walk(tree):
                if isinstance(node, ast.Call) and fits & {getattr(node.func, "id", None),
                                                           getattr(node.func, "attr", None)}:
                    inside_def = any(isinstance(d, ast.FunctionDef) and any(node is m for m in ast.walk(d))
                                     for d in tree.body)
                    with self.subTest(cell=cell_id, line=node.lineno):
                        self.assertTrue(id(node) in guarded or inside_def)


def folds(count=2):
    months = list(pd.date_range("2000-01-31", periods=6, freq="ME"))
    return tuple(SimpleNamespace(fold_id=i, test_positions=(2 * i, 2 * i + 1), month_ends=months)
                 for i in range(count))


def fit_namespace(recorded, **extra):
    months = list(pd.date_range("2000-01-31", periods=6, freq="ME"))
    frame = pd.DataFrame({"origin": months, "target_value": np.arange(6.0), "target_known_at": months,
                          "target_available": True})
    return {
        "pd": pd, "np": np, "os": os, "Path": Path, "HORIZONS": (1,), "month_ends": months,
        "T5_RECORDED": recorded, "T5_BENCH_ROOT": "/recorded/root", "T6A_ROOT": None, "T6A_TEST_PERIOD": False,
        "t312_trim": {1: SimpleNamespace(fold_ids=[0], positions=[0, 1], origins=months[:2])},
        "t312_folds": {1: folds()}, "cpi_pi_target_frames": {1: frame},
        "t311_events_by_series": {}, "t311_policies": {}, "t311_first_vintages": {},
        "monthly_history_asof": reached, **extra,
    }


class FitCellTests(unittest.TestCase):
    """5.1.3, 5.1.1-run and 5.2.1-run: the fit functions run when the switch is unset and never when it is set."""

    def test_bridge(self):
        with mock.patch("abacus_core.benchmarks.bridge_baseline.bridge_benchmark", reached):
            with self.assertRaises(Reached):
                run(BRIDGE, fit_namespace(None))
            namespace = fit_namespace(object())
            printed = run(BRIDGE, namespace)
        self.assertIn("recorded panel at /recorded/root", printed)
        self.assertNotIn("bridge_frames", namespace)

    def test_sarima(self):
        months = list(pd.date_range("2000-01-31", periods=6, freq="ME"))
        namespace = fit_namespace(None, t312_fd_level=pd.Series(1.0, index=pd.PeriodIndex(months, freq="M")),
                                  t312_fd_cpi=pd.DataFrame({"known_at": months}, index=pd.PeriodIndex(months, freq="M")))
        with (mock.patch("abacus_core.benchmarks.sarima_baseline.asof_cpi_inputs", lambda *a: (None, None)),
              mock.patch("abacus_core.tuning.benchmarks.sarima_adapter", reached),
              mock.patch("abacus_core.benchmarks.sarima_baseline.fit_with_ladder", reached),
              mock.patch("abacus_core.benchmarks.sarima_baseline.select_order_by_aicc", reached)):
            with self.assertRaises(Reached):
                run(SARIMA, namespace)
            namespace = {**namespace, "T5_RECORDED": object()}
            printed = run(SARIMA, namespace)
        self.assertIn("recorded panel at /recorded/root", printed)
        for name in ("SARIMA_FORECASTS", "SARIMA_SUMMARY", "SARIMA_SELECTIONS", "SARIMA_FIT_FAILURES"):
            self.assertNotIn(name, namespace)

    def test_xgboost(self):
        features = pd.DataFrame({"x": np.zeros(6)})
        stub = SimpleNamespace(fit=reached, MODEL_ID=XGBOOST_ID)
        coverage = pd.DataFrame({"node": [], "live": []}).astype({"live": bool})
        with mock.patch("abacus_core.benchmarks.features.lag_coverage", lambda *a, **k: coverage):
            namespace = fit_namespace(None, t521_build_features=lambda lags: features, FullPoolXGBoostBenchmark=stub)
            with self.assertRaises(Reached):
                run(XGBOOST, namespace)
            namespace = fit_namespace(object(), t521_build_features=reached, FullPoolXGBoostBenchmark=stub)
            printed = run(XGBOOST, namespace)
        self.assertIn("recorded panel at /recorded/root", printed)
        for name in ("XGBOOST_FORECASTS", "XGBOOST_SUMMARY", "XGBOOST_SELECTIONS", "XGBOOST_FEATURE_TABLES"):
            self.assertNotIn(name, namespace)

    def test_summary_is_skipped_when_recorded_and_runs_otherwise(self):
        rows = pd.DataFrame({"fold_id": [0], "h": [1], "n_scored": [1], "mae": [0.5]})
        namespace = {"T5_RECORDED": None, "SARIMA_SUMMARY": rows, "XGBOOST_SUMMARY": rows, "pd": pd,
                     "SARIMABenchmark": SimpleNamespace(MODEL_ID="s"), "FullPoolXGBoostBenchmark": SimpleNamespace(MODEL_ID="x")}
        self.assertIn("t5_comparison complete", run(SUMMARY, namespace))
        printed = run(SUMMARY, {"T5_RECORDED": object(), "T5_BENCH_ROOT": "/recorded/root"})
        self.assertIn("recorded panel at /recorded/root", printed)


def forecast(origin, value):
    return SimpleNamespace(origin=origin, value=value)


def adapt_namespace(recorded, *, inline=False):
    months = list(pd.date_range("2000-01-31", periods=6, freq="ME"))
    target = pd.DataFrame({"origin": months, "target_value": np.arange(6.0)})
    cheap = {name: target.assign(**{column: np.arange(6.0) + shift}) for name, column, shift in
             (("rw", "rw_forecast", 0.5), ("ao", "ao_forecast", 0.25), ("seasonal", "seasonal_forecast", 0.75))}
    namespace = {
        "pd": pd, "np": np, "T5_RECORDED": recorded, "t312_folds": {1: folds(3)},
        "cpi_pi_target_frames": {1: target}, "rw_frames": {1: cheap["rw"]}, "ao_frames": {1: cheap["ao"]},
        "seasonal_frames": {1: cheap["seasonal"]},
        "SARIMABenchmark": SimpleNamespace(MODEL_ID=SARIMA_ID),
        "FullPoolXGBoostBenchmark": SimpleNamespace(MODEL_ID=XGBOOST_ID),
    }
    if inline:
        allowed = {(i, 1): tuple(forecast(months[p], 9.0) for p in (2 * i, 2 * i + 1)) for i in range(3)}
        namespace |= {"SARIMA_FORECASTS": allowed, "XGBOOST_FORECASTS": allowed, "bridge_frames": {1: target.assign(
            fold_id=[0, 0, 1, 1, 2, 2], horizon_m=1, bridge_forecast=9.0)}}
    return namespace


def recorded_panel(*, bump=0.0):
    """The rows a recorded run would hold: what the inline benchmarks give on the same folds."""
    probe = adapt_namespace(None, inline=True)
    run(ADAPT, probe)
    panel = pd.concat([f.assign(model_id=m, scored=True) for m, f in probe["t6a24_frames"].items()], ignore_index=True)
    panel.loc[panel["model_id"] == "matched_rw", "forecast"] += bump
    return RecordedBenchmarks(panel, {})


class AdaptCellTests(unittest.TestCase):
    def test_unset_the_six_frames_come_from_the_fitted_benchmarks(self):
        namespace = adapt_namespace(None, inline=True)
        run(ADAPT, namespace)
        self.assertEqual(list(namespace["t6a24_frames"]),
                         ["matched_rw", "atkeson_ohanian", "seasonal_naive", "bridge_regression", SARIMA_ID, XGBOOST_ID])
        self.assertEqual(namespace["t6a24_frames"][SARIMA_ID]["forecast"].tolist(), [9.0] * 6)

    def test_set_the_fitted_frames_are_the_recorded_rows_and_the_fitted_names_are_not_read(self):
        recorded = recorded_panel()
        namespace = adapt_namespace(recorded)
        printed = run(ADAPT, namespace)
        frames = namespace["t6a24_frames"]
        self.assertEqual(list(frames), ["matched_rw", "atkeson_ohanian", "seasonal_naive", "bridge_regression",
                                        SARIMA_ID, XGBOOST_ID])
        pd.testing.assert_frame_equal(frames[SARIMA_ID], recorded.frame(SARIMA_ID))
        self.assertIn("equal the recorded panel", printed)
        for name in ("bridge_frames", "SARIMA_FORECASTS", "XGBOOST_FORECASTS"):
            self.assertNotIn(name, namespace)

    def test_set_a_perturbed_cheap_benchmark_row_stops_the_run(self):
        recorded = recorded_panel(bump=1e-9)
        with self.assertRaisesRegex(RecordedBenchmarkError, "matched_rw.*forecast"):
            run(ADAPT, adapt_namespace(recorded))

    def test_set_a_recorded_panel_of_other_folds_stops_the_run(self):
        recorded = recorded_panel()
        panel = recorded.panel[~((recorded.panel["model_id"] == "seasonal_naive") & (recorded.panel["fold_id"] == 2))]
        with self.assertRaisesRegex(RecordedBenchmarkError, "seasonal_naive.*rows"):
            run(ADAPT, adapt_namespace(RecordedBenchmarks(panel, {})))


class PersistCellTests(unittest.TestCase):
    def test_recorded_the_run_writes_nothing_and_says_why(self):
        with tempfile.TemporaryDirectory() as directory:
            printed = run(PERSIST, {"T5_RECORDED": object(), "T5_BENCH_ROOT": "/recorded/root",
                                    "T6A_ROOT": Path(directory) / "new", "HORIZONS": (1,)})
            self.assertEqual(os.listdir(directory), [])
        self.assertIn("skipped", printed)

    def test_unset_with_a_root_the_cell_reads_that_roots_benchmark_freeze(self):
        with tempfile.TemporaryDirectory() as directory, self.assertRaises(FileNotFoundError):
            run(PERSIST, {"T5_RECORDED": None, "T6A_ROOT": Path(directory), "HORIZONS": (1,)})


def load_namespace(test_period):
    return {"os": os, "Path": Path, "T6A_TEST_PERIOD": test_period}


class LoadCellTests(unittest.TestCase):
    def run_load(self, environment, test_period=True):
        namespace = load_namespace(test_period)
        with mock.patch.dict(os.environ, {k: v for k, v in os.environ.items() if k != SWITCH} | environment, clear=True):
            printed = run(LOAD, namespace)
        return namespace, printed

    def test_unset_nothing_is_read(self):
        with mock.patch("abacus_core.recorded_benchmarks.load_recorded_benchmarks", reached):
            namespace, printed = self.run_load({})
        self.assertIsNone(namespace["T5_RECORDED"])
        self.assertEqual(printed, "")

    def test_set_the_loader_gets_the_roots_freeze_digest_and_the_periods_the_run_scores(self):
        for test_period, periods in ((True, ("validation", "test")), (False, ("validation",))):
            with self.subTest(test_period=test_period), \
                    mock.patch("abacus_core.model.artefacts.read_benchmark_freeze", return_value=SimpleNamespace(digest="d" * 64)), \
                    mock.patch("abacus_core.recorded_benchmarks.load_recorded_benchmarks",
                               return_value=SimpleNamespace(digests={})) as loader:
                namespace, printed = self.run_load({SWITCH: "/root"}, test_period)
            loader.assert_called_once_with(Path("/root"), freeze_digest="d" * 64, periods=periods)
            self.assertIs(namespace["T5_RECORDED"], loader.return_value)
            self.assertIn("/root", printed)

    def test_a_loader_failure_propagates_and_nothing_is_fitted(self):
        with mock.patch("abacus_core.model.artefacts.read_benchmark_freeze", return_value=SimpleNamespace(digest="d" * 64)), \
                mock.patch("abacus_core.recorded_benchmarks.load_recorded_benchmarks",
                           side_effect=RecordedBenchmarkError("altered")):
            with self.assertRaisesRegex(RecordedBenchmarkError, "altered"):
                self.run_load({SWITCH: "/root"})

    def test_the_real_recorded_root_verifies_for_both_periods_and_for_validation_alone(self):
        for test_period, rows in ((True, 4608 + 2736), (False, 2736)):
            with self.subTest(test_period=test_period):
                namespace, _ = self.run_load({SWITCH: str(RECORDED_ROOT)}, test_period)
                self.assertEqual(len(namespace["T5_RECORDED"].frame(SARIMA_ID)), rows // 6)

    def test_a_root_with_a_changed_panel_byte_raises(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            shutil.copytree(RECORDED_ROOT / "panels", root / "panels", ignore=shutil.ignore_patterns("stgnn"))
            shutil.copytree(RECORDED_ROOT / "benchmarks", root / "benchmarks")
            panel = root / "panels/benchmarks-test/panel.csv"
            panel.write_text(panel.read_text().replace("0.", "1.", 1))
            with self.assertRaises(RecordedBenchmarkError):
                self.run_load({SWITCH: str(root)})

    def test_a_root_whose_freeze_differs_from_the_panels_raises(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            shutil.copytree(RECORDED_ROOT / "panels", root / "panels", ignore=shutil.ignore_patterns("stgnn"))
            shutil.copytree(RECORDED_ROOT / "benchmarks", root / "benchmarks")
            freeze = root / "benchmarks/freeze.json"
            records = json.loads(freeze.read_text())
            records[0]["pooled_mse"] += 1.0
            freeze.write_text(json.dumps(records, sort_keys=True) + "\n")
            with self.assertRaisesRegex(RecordedBenchmarkError, "freeze_digest"):
                self.run_load({SWITCH: str(root)})


if __name__ == "__main__":
    unittest.main()
