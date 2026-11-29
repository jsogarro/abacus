"""The notebook reads a recorded benchmark panel when ``ABACUS_BENCH_ROOT`` is set, and fits the benchmarks otherwise.

With the switch set, SARIMA, full-pool XGBoost and the gasoline-oil bridge come from the verified panel and none of
their fit functions is reached; the cheap benchmarks are still computed and must equal the panel's rows. A root that
does not verify raises and nothing falls back to fitting.
"""

import ast
import contextlib
import hashlib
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
RECORDED_TUNING_FREEZE = ROOT / "verification/6a-freeze/freeze.json"
SWITCH = "ABACUS_BENCH_ROOT"
T6A_ROOT_CELL = "t6a-root"
LOAD, BRIDGE, SARIMA, XGBOOST, SUMMARY, ADAPT, RUN, PAIRED, PERSIST, FREEZE_INPUTS, INFERENCE = (
    "t5bench-load", "44052a88", "03d17010", "c4b90ef3", "133b0394",
    "872e19a7", "ed8081e9", "t6a24paired01", "t6a24-persist", "t6a-freeze-inputs", "t6b21-run",
)
SARIMA_ID, XGBOOST_ID = "sarima_univariate", "xgboost_full_pool"
ALL_MODELS = ("matched_rw", "atkeson_ohanian", "seasonal_naive", "bridge_regression", SARIMA_ID, XGBOOST_ID)


def tuning_freeze_for_root(root, *, freeze_digest="f" * 64):
    from abacus_core.model.artefacts import read_benchmark_freeze
    from abacus_core.tuning.freeze import BenchmarkFreeze
    from abacus_core.tuning.freeze_build import benchmark_status_from_harness

    configs = read_benchmark_freeze(root).configs
    benchmarks = tuple(BenchmarkFreeze.from_dict(row) for row in benchmark_status_from_harness(configs))
    return SimpleNamespace(freeze_digest=freeze_digest, benchmarks=benchmarks)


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

    def test_mase_audit_delegates_to_recorded_benchmarks_and_load_does_not_reread_panel(self):
        run_tree = ast.parse(cells()[RUN])
        run_calls = {
            getattr(n.func, "attr", getattr(n.func, "id", None))
            for n in ast.walk(run_tree) if isinstance(n, ast.Call)
        }
        self.assertIn("check_mase_denominators", run_calls)
        self.assertNotIn("isclose", run_calls)

        load_tree = ast.parse(cells()[LOAD])
        load_calls = {
            getattr(n.func, "attr", getattr(n.func, "id", None))
            for n in ast.walk(load_tree) if isinstance(n, ast.Call)
        }
        self.assertNotIn("read_panel", load_calls)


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


def adapt_namespace(recorded, *, inline=False, test_period=False):
    # Three folds spanning the real split boundaries:
    # - fold 0 (2009-09, 2009-10): trimmed validation origins (in t312_trim)
    # - fold 1 (2009-11, 2009-12): untrimmed validation-border origins (dropped by split_validation_test)
    # - fold 2 (2010-01, 2010-02): test-period origins (> 2009-12-31)
    months = list(pd.date_range("2009-09-30", periods=6, freq="ME"))
    all_folds = tuple(SimpleNamespace(fold_id=i, test_positions=(2 * i, 2 * i + 1), month_ends=months)
                      for i in range(3))
    target = pd.DataFrame({"origin": months, "target_value": np.arange(6.0)})
    cheap = {name: target.assign(**{column: np.arange(6.0) + shift}) for name, column, shift in
             (("rw", "rw_forecast", 0.5), ("ao", "ao_forecast", 0.25), ("seasonal", "seasonal_forecast", 0.75))}
    namespace = {
        "pd": pd, "np": np, "HORIZONS": (1,), "T5_RECORDED": recorded, "T6A_TEST_PERIOD": test_period,
        "t312_folds": {1: all_folds},
        "t312_trim": {1: SimpleNamespace(fold_ids=[0], positions=[0, 1], origins=months[:2])},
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


def recorded_panel(*, bump=0.0, bump_fold=0, test_period=False):
    """The rows a recorded run holds: trimmed validation rows, plus test rows when ``test_period`` is set."""
    from abacus_core.benchmarks.harness import split_validation_test

    probe = adapt_namespace(None, inline=True, test_period=test_period)
    run(ADAPT, probe)
    scoreable = {1: set(probe["t312_trim"][1].origins)}
    parts = []
    for model_id, frame in probe["t6a24_frames"].items():
        val_rows, test_rows = split_validation_test(frame, validation_scoreable_origins=scoreable)
        selected = pd.concat([val_rows, test_rows], ignore_index=True) if test_period else val_rows
        parts.append(selected.assign(model_id=model_id, scored=True))
    panel = pd.concat(parts, ignore_index=True)
    panel.loc[(panel["model_id"] == "matched_rw") & (panel["fold_id"] == bump_fold), "forecast"] += bump
    return RecordedBenchmarks(panel, {})


class AdaptCellTests(unittest.TestCase):
    def test_unset_the_six_frames_come_from_the_fitted_benchmarks(self):
        namespace = adapt_namespace(None, inline=True)
        run(ADAPT, namespace)
        self.assertEqual(list(namespace["t6a24_frames"]),
                         ["matched_rw", "atkeson_ohanian", "seasonal_naive", "bridge_regression", SARIMA_ID, XGBOOST_ID])
        self.assertEqual(namespace["t6a24_frames"][SARIMA_ID]["forecast"].tolist(), [9.0] * 6)

    def test_set_validation_only_audits_trimmed_validation_rows_and_excludes_border_and_test(self):
        recorded = recorded_panel(test_period=False)
        namespace = adapt_namespace(recorded, test_period=False)
        printed = run(ADAPT, namespace)
        frames = namespace["t6a24_frames"]
        self.assertEqual(list(frames), ["matched_rw", "atkeson_ohanian", "seasonal_naive", "bridge_regression",
                                        SARIMA_ID, XGBOOST_ID])
        for model_id in frames:
            self.assertEqual(frames[model_id]["fold_id"].tolist(), [0, 0], model_id)
        pd.testing.assert_frame_equal(frames[SARIMA_ID], recorded.frame(SARIMA_ID))
        self.assertIn("equal the recorded panel", printed)
        for name in ("bridge_frames", "SARIMA_FORECASTS", "XGBOOST_FORECASTS"):
            self.assertNotIn(name, namespace)

    def test_set_test_period_audits_trimmed_validation_and_test_rows_excluding_border(self):
        recorded = recorded_panel(test_period=True)
        namespace = adapt_namespace(recorded, test_period=True)
        printed = run(ADAPT, namespace)
        frames = namespace["t6a24_frames"]
        for model_id in frames:
            self.assertEqual(frames[model_id]["fold_id"].tolist(), [0, 0, 2, 2], model_id)
        pd.testing.assert_frame_equal(frames[SARIMA_ID], recorded.frame(SARIMA_ID))
        self.assertIn("equal the recorded panel", printed)

    def test_set_a_perturbed_cheap_benchmark_row_stops_the_run_in_either_mode(self):
        for test_period, bump_fold in ((False, 0), (True, 0), (True, 2)):
            with self.subTest(test_period=test_period, bump_fold=bump_fold):
                recorded = recorded_panel(bump=1e-9, bump_fold=bump_fold, test_period=test_period)
                with self.assertRaisesRegex(RecordedBenchmarkError, "matched_rw.*forecast"):
                    run(ADAPT, adapt_namespace(recorded, test_period=test_period))

    def test_set_a_recorded_panel_of_other_folds_stops_the_run(self):
        for test_period, drop_fold in ((False, 0), (True, 2)):
            with self.subTest(test_period=test_period, drop_fold=drop_fold):
                recorded = recorded_panel(test_period=test_period)
                match = (recorded.panel["model_id"] == "seasonal_naive") & (recorded.panel["fold_id"] == drop_fold)
                drop_index = recorded.panel.index[match][0]
                panel = recorded.panel.drop(index=drop_index)
                with self.assertRaisesRegex(RecordedBenchmarkError, "seasonal_naive.*rows"):
                    run(ADAPT, adapt_namespace(RecordedBenchmarks(panel, {}), test_period=test_period))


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


def load_namespace(test_period, *, tuning_freeze=None):
    return {"os": os, "Path": Path, "T6A_TEST_PERIOD": test_period, "T6A_FREEZE_RECORD": tuning_freeze}


class LoadCellTests(unittest.TestCase):
    def run_load(self, environment, test_period=True, *, tuning_freeze=None):
        namespace = load_namespace(test_period, tuning_freeze=tuning_freeze)
        with mock.patch.dict(os.environ, {k: v for k, v in os.environ.items() if k != SWITCH} | environment, clear=True):
            printed = run(LOAD, namespace)
        return namespace, printed

    def test_unset_nothing_is_read(self):
        with mock.patch("abacus_core.recorded_benchmarks.load_recorded_benchmarks", reached):
            namespace, printed = self.run_load({})
        self.assertIsNone(namespace["T5_RECORDED"])
        self.assertEqual(printed, "")

    def test_set_the_loader_gets_the_roots_freeze_digest_and_the_periods_the_run_scores(self):
        sentinel_freeze = object()
        for test_period, periods, expected_freeze in (
            (True, ("validation", "test"), sentinel_freeze),
            (False, ("validation",), None),
        ):
            with self.subTest(test_period=test_period), \
                    mock.patch("abacus_core.model.artefacts.read_benchmark_freeze", return_value=SimpleNamespace(digest="d" * 64)), \
                    mock.patch("abacus_core.recorded_benchmarks.load_recorded_benchmarks",
                               return_value=SimpleNamespace(digests={})) as loader:
                namespace, printed = self.run_load({SWITCH: "/root"}, test_period, tuning_freeze=expected_freeze)
            loader.assert_called_once_with(
                Path("/root"), freeze_digest="d" * 64, periods=periods, tuning_freeze=expected_freeze,
            )
            self.assertIs(namespace["T5_RECORDED"], loader.return_value)
            self.assertIn("/root", printed)

    def test_test_period_without_verified_tuning_freeze_record_fails_closed(self):
        with (
            mock.patch("abacus_core.recorded_benchmarks.load_recorded_benchmarks", reached),
            self.assertRaisesRegex(RecordedBenchmarkError, "T6A_FREEZE_RECORD|tuning freeze"),
        ):
            self.run_load({SWITCH: "/root"}, test_period=True, tuning_freeze=None)

    def test_a_loader_failure_propagates_and_nothing_is_fitted(self):
        with mock.patch("abacus_core.model.artefacts.read_benchmark_freeze", return_value=SimpleNamespace(digest="d" * 64)), \
                mock.patch("abacus_core.recorded_benchmarks.load_recorded_benchmarks",
                           side_effect=RecordedBenchmarkError("altered")):
            with self.assertRaisesRegex(RecordedBenchmarkError, "altered"):
                self.run_load({SWITCH: "/root"}, tuning_freeze=object())

    def test_the_real_recorded_root_verifies_for_both_periods_and_for_validation_alone(self):
        from abacus_core.tuning.freeze import load_frozen

        real_tuning_freeze = load_frozen(RECORDED_TUNING_FREEZE)
        for test_period, rows, mase_counts in (
            (True, 4608 + 2736, {"validation": 152, "test": 256}),
            (False, 2736, {"validation": 152}),
        ):
            with self.subTest(test_period=test_period):
                namespace, _ = self.run_load(
                    {SWITCH: str(RECORDED_ROOT)},
                    test_period,
                    tuning_freeze=real_tuning_freeze if test_period else None,
                )
                self.assertEqual(len(namespace["T5_RECORDED"].frame(SARIMA_ID)), rows // 6)
                self.assertEqual(
                    {period: len(ref) for period, ref in namespace["T5_RECORDED"].mase_references.items()},
                    mase_counts,
                )

    def test_load_reads_each_panel_once_for_both_panel_and_mase_reference(self):
        from abacus_core.model.artefacts import read_panel as real_read_panel
        from abacus_core.tuning.freeze import load_frozen

        real_tuning_freeze = load_frozen(RECORDED_TUNING_FREEZE)
        calls = []

        def spy_read_panel(path, *, freeze_digest):
            calls.append((path, freeze_digest))
            return real_read_panel(path, freeze_digest=freeze_digest)

        with mock.patch("abacus_core.recorded_benchmarks.read_panel", side_effect=spy_read_panel):
            namespace, _ = self.run_load(
                {SWITCH: str(RECORDED_ROOT)}, test_period=True, tuning_freeze=real_tuning_freeze,
            )
        self.assertEqual(len(calls), 2)
        self.assertEqual(set(namespace["T5_RECORDED"].mase_references), {"validation", "test"})

    def test_test_period_refuses_internally_valid_root_with_different_benchmark_winner(self):
        from abacus_core.benchmarks.tuning import FrozenConfig
        from abacus_core.model.artefacts import PANEL_COLUMNS, read_benchmark_freeze, write_benchmark_freeze, write_panel
        from abacus_core.tuning.freeze import BENCHMARK_IDS
        from abacus_core.tuning.protocol import HORIZONS

        def make_root(directory, *, override=None):
            configs = []
            for idx, family in enumerate(BENCHMARK_IDS):
                for h in HORIZONS:
                    cid, cfg_hash = (override or {}).get((family, h), (f"{family[0].upper()}{h}", f"{idx + 1:x}" * 64))
                    configs.append(FrozenConfig(family, h, cid, cfg_hash, 0.5))
            write_benchmark_freeze(directory, configs)
            freeze = read_benchmark_freeze(directory)
            val_panel = pd.DataFrame([{
                "model_id": "matched_rw", "case": "cpi_only", "arm": "arm1", "config_id": "matched_rw",
                "fold_id": 0, "h": 6, "origin": pd.Timestamp("2005-01-31"),
                "target_value": 1.0, "forecast": 1.2, "scored": True,
            }], columns=PANEL_COLUMNS)
            test_panel = pd.DataFrame([{
                "model_id": "matched_rw", "case": "cpi_only", "arm": "arm1", "config_id": "matched_rw",
                "fold_id": 1, "h": 6, "origin": pd.Timestamp("2012-01-31"),
                "target_value": 2.0, "forecast": 2.2, "scored": True,
            }], columns=PANEL_COLUMNS)
            write_panel(val_panel, pd.DataFrame({"fold_id": [0], "h": [6], "scale": [1.0]}), directory,
                        name="benchmarks-validation", period="validation", code_commit="a" * 40, freeze_digest=None)
            write_panel(test_panel, pd.DataFrame({"fold_id": [1], "h": [6], "scale": [1.0]}), directory,
                        name="benchmarks-test", period="test", code_commit="a" * 40, freeze_digest=freeze.digest)
            return directory

        with tempfile.TemporaryDirectory() as dir_a, tempfile.TemporaryDirectory() as dir_b:
            root_a = make_root(Path(dir_a))
            root_b = make_root(Path(dir_b), override={("sarima", 6): ("S99", "e" * 64)})
            authority = (tuning_freeze_for_root(root_a), SimpleNamespace())

            # Exercise the real t6a-root -> t5bench-load handoff for both roots.
            for label, bench_root, should_pass in (("matching", root_a, True), ("mismatched", root_b, False)):
                with self.subTest(root=label):
                    ns = {"os": os, "Path": Path, "PROJECT_ROOT": ROOT}
                    env = {
                        "ABACUS_6A_FULL": "1",
                        "ABACUS_6A_FREEZE": "/fake/freeze.json",
                        "ABACUS_6A_EXPECT": "/fake/expect.json",
                        SWITCH: str(bench_root),
                    }
                    with mock.patch.dict(os.environ, env, clear=True), \
                            mock.patch("abacus_core.tuning.oos.load_authority", return_value=authority):
                        run(T6A_ROOT_CELL, ns)
                        self.assertIs(ns["T6A_FREEZE_RECORD"], authority[0])
                        if should_pass:
                            run(LOAD, ns)
                            self.assertEqual(len(ns["T5_RECORDED"].frame("matched_rw")), 2)
                        else:
                            with self.assertRaisesRegex(RecordedBenchmarkError, r"sarima.*6.*S99"):
                                run(LOAD, ns)

    def test_a_root_with_a_changed_mase_reference_byte_raises(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            shutil.copytree(RECORDED_ROOT / "panels", root / "panels", ignore=shutil.ignore_patterns("stgnn"))
            shutil.copytree(RECORDED_ROOT / "benchmarks", root / "benchmarks")
            mase_ref = root / "panels/benchmarks-validation/mase_reference.csv"
            mase_ref.write_text(mase_ref.read_text().replace("2.494", "3.494", 1))
            with self.assertRaises(RecordedBenchmarkError):
                self.run_load({SWITCH: str(root)}, test_period=False)

    def test_a_root_with_a_changed_panel_byte_raises(self):
        from abacus_core.tuning.freeze import load_frozen

        real_tuning_freeze = load_frozen(RECORDED_TUNING_FREEZE)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            shutil.copytree(RECORDED_ROOT / "panels", root / "panels", ignore=shutil.ignore_patterns("stgnn"))
            shutil.copytree(RECORDED_ROOT / "benchmarks", root / "benchmarks")
            panel = root / "panels/benchmarks-test/panel.csv"
            panel.write_text(panel.read_text().replace("0.", "1.", 1))
            with self.assertRaises(RecordedBenchmarkError):
                self.run_load({SWITCH: str(root)}, tuning_freeze=real_tuning_freeze)

    def test_a_root_whose_freeze_differs_from_the_panels_raises(self):
        from abacus_core.tuning.freeze import load_frozen

        real_tuning_freeze = load_frozen(RECORDED_TUNING_FREEZE)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            shutil.copytree(RECORDED_ROOT / "panels", root / "panels", ignore=shutil.ignore_patterns("stgnn"))
            shutil.copytree(RECORDED_ROOT / "benchmarks", root / "benchmarks")
            freeze = root / "benchmarks/freeze.json"
            records = json.loads(freeze.read_text())
            records[0]["pooled_mse"] += 1.0
            freeze.write_text(json.dumps(records, sort_keys=True) + "\n")
            with self.assertRaisesRegex(RecordedBenchmarkError, "freeze_digest"):
                self.run_load({SWITCH: str(root)}, tuning_freeze=real_tuning_freeze)

    def test_test_period_refuses_agreeing_not_evaluated_freeze_when_test_panel_has_scored_sarima_row(self):
        from abacus_core.benchmarks.tuning import FrozenConfig
        from abacus_core.model.artefacts import PANEL_COLUMNS, read_benchmark_freeze, write_benchmark_freeze, write_panel
        from abacus_core.tuning.freeze import BENCHMARK_IDS
        from abacus_core.tuning.protocol import HORIZONS

        def make_not_evaluated_root(directory, *, sarima_test_scored):
            configs = [
                FrozenConfig(family, h, f"{family[0].upper()}{h}", f"{idx + 1:x}" * 64, 0.5)
                for idx, family in enumerate(BENCHMARK_IDS)
                for h in HORIZONS
                if (family, h) != ("sarima", 6)
            ]
            write_benchmark_freeze(directory, configs)
            freeze = read_benchmark_freeze(directory)
            val_panel = pd.DataFrame([
                {
                    "model_id": model_id, "case": "cpi_only", "arm": "arm1", "config_id": model_id,
                    "fold_id": 0, "h": 6, "origin": pd.Timestamp("2005-01-31"),
                    "target_value": 1.0, "forecast": 1.2, "scored": True,
                }
                for model_id in ("matched_rw", SARIMA_ID)
            ], columns=PANEL_COLUMNS)
            test_panel = pd.DataFrame([
                {
                    "model_id": "matched_rw", "case": "cpi_only", "arm": "arm1", "config_id": "matched_rw",
                    "fold_id": 1, "h": 6, "origin": pd.Timestamp("2012-01-31"),
                    "target_value": 2.0, "forecast": 2.2, "scored": True,
                },
                {
                    "model_id": SARIMA_ID, "case": "cpi_only", "arm": "arm1", "config_id": SARIMA_ID,
                    "fold_id": 1, "h": 6, "origin": pd.Timestamp("2012-01-31"),
                    "target_value": 2.0, "forecast": 2.3, "scored": sarima_test_scored,
                },
            ], columns=PANEL_COLUMNS)
            write_panel(val_panel, pd.DataFrame({"fold_id": [0], "h": [6], "scale": [1.0]}), directory,
                        name="benchmarks-validation", period="validation", code_commit="a" * 40, freeze_digest=None)
            write_panel(test_panel, pd.DataFrame({"fold_id": [1], "h": [6], "scale": [1.0]}), directory,
                        name="benchmarks-test", period="test", code_commit="a" * 40, freeze_digest=freeze.digest)
            return directory

        with tempfile.TemporaryDirectory() as scored_dir, tempfile.TemporaryDirectory() as unscored_dir:
            scored_root = make_not_evaluated_root(Path(scored_dir), sarima_test_scored=True)
            unscored_root = make_not_evaluated_root(Path(unscored_dir), sarima_test_scored=False)

            with self.assertRaisesRegex(RecordedBenchmarkError, r"sarima_univariate.*sarima.*6.*not_evaluated"):
                self.run_load(
                    {SWITCH: str(scored_root)},
                    test_period=True,
                    tuning_freeze=tuning_freeze_for_root(scored_root),
                )

            # Validation-only replay still accepts the scored validation row.
            val_ns, _ = self.run_load({SWITCH: str(scored_root)}, test_period=False, tuning_freeze=None)
            self.assertEqual(len(val_ns["T5_RECORDED"].frame(SARIMA_ID)), 1)

            # Test replay allows unscored sarima_univariate rows at h=6 when ("sarima", 6) is not_evaluated.
            ok_ns, _ = self.run_load(
                {SWITCH: str(unscored_root)},
                test_period=True,
                tuning_freeze=tuning_freeze_for_root(unscored_root),
            )
            self.assertEqual(list(ok_ns["T5_RECORDED"].scored(SARIMA_ID)), [True, False])


class RecordedMaskScoringTests(unittest.TestCase):
    """Recorded ``scored=False`` masks (including finite values) must be honored across all six benchmarks."""

    BASE_ERRORS = {
        "matched_rw": 1.0,
        "atkeson_ohanian": 2.0,
        "seasonal_naive": 3.0,
        "bridge_regression": 4.0,
        SARIMA_ID: 5.0,
        XGBOOST_ID: 6.0,
    }
    CHEAP_COLUMNS = {
        "matched_rw": ("rw_frames", "rw_forecast"),
        "atkeson_ohanian": ("ao_frames", "ao_forecast"),
        "seasonal_naive": ("seasonal_frames", "seasonal_forecast"),
    }
    MASKED_ERROR = 100.0
    MASE_SCALE = 2.0

    def _fixture(self, *, unscored=(), test_period=False):
        """Build independent fold/target/inline/recorded fixtures with known per-model errors.

        ``unscored`` is a sequence of ``(model_id, pos)`` pairs whose recorded row carries
        ``scored=False`` while keeping finite ``target_value`` and a large finite ``forecast``
        (error = ``MASKED_ERROR``). For cheap models the same finite forecast is placed in the
        inline frame so ``check_against_inline`` passes and only the recorded mask excludes it.
        """
        months = list(pd.date_range("2009-07-31", periods=8, freq="ME"))
        # Folds 0, 1: trimmed validation (4 rows); fold 2: untrimmed border (dropped); fold 3: test (2 rows).
        all_folds = tuple(
            SimpleNamespace(fold_id=i, test_positions=(2 * i, 2 * i + 1), month_ends=months)
            for i in range(4)
        )
        targets = np.array([1.0, 2.0, 4.0, 5.0, 6.0, 7.0, 8.0, 10.0])
        target_frame = pd.DataFrame({"origin": months, "target_value": targets})
        unscored_set = set(unscored)

        inline_cheap = {}
        for model_id, (ns_key, col) in self.CHEAP_COLUMNS.items():
            values = targets + self.BASE_ERRORS[model_id]
            for pos in range(len(months)):
                if (model_id, pos) in unscored_set:
                    values[pos] = targets[pos] + self.MASKED_ERROR
            inline_cheap[ns_key] = {1: target_frame.assign(**{col: values})}

        active_folds = (0, 1, 3) if test_period else (0, 1)
        panel_rows = []
        for model_id in ALL_MODELS:
            for fold_id in active_folds:
                for pos in (2 * fold_id, 2 * fold_id + 1):
                    is_unscored = (model_id, pos) in unscored_set
                    err = self.MASKED_ERROR if is_unscored else self.BASE_ERRORS[model_id]
                    panel_rows.append({
                        "model_id": model_id,
                        "case": "cpi_only",
                        "arm": "arm1",
                        "config_id": model_id,
                        "fold_id": fold_id,
                        "h": 1,
                        "origin": months[pos],
                        "target_value": float(targets[pos]),
                        "forecast": float(targets[pos] + err),
                        "scored": not is_unscored,
                    })
        panel = pd.DataFrame(panel_rows)
        mase = pd.DataFrame({
            "fold_id": [0, 1, 2, 3],
            "horizon_m": [1, 1, 1, 1],
            "mase_denominator": [self.MASE_SCALE] * 4,
        })
        recorded_mase = {
            "validation": pd.DataFrame({"fold_id": [0, 1], "h": [1, 1], "scale": [self.MASE_SCALE, self.MASE_SCALE]}),
        }
        if test_period:
            recorded_mase["test"] = pd.DataFrame({"fold_id": [3], "h": [1], "scale": [self.MASE_SCALE]})
        namespace = {
            "pd": pd,
            "np": np,
            "HORIZONS": (1,),
            "T5_RECORDED": RecordedBenchmarks(panel, {}, recorded_mase),
            "T6A_TEST_PERIOD": test_period,
            "t312_folds": {1: all_folds},
            "t312_trim": {1: SimpleNamespace(horizon=1, fold_ids=[0, 1], positions=[0, 1, 2, 3], origins=months[:4])},
            "cpi_pi_target_frames": {1: target_frame},
            "mase_denominators": mase,
            "SARIMABenchmark": SimpleNamespace(MODEL_ID=SARIMA_ID),
            "FullPoolXGBoostBenchmark": SimpleNamespace(MODEL_ID=XGBOOST_ID),
            **inline_cheap,
        }
        return namespace, panel, months

    def test_finite_unscored_rows_are_honored_for_every_benchmark_with_independent_metrics(self):
        for masked_model in ALL_MODELS:
            with self.subTest(masked_model=masked_model):
                namespace, _, months = self._fixture(unscored=((masked_model, 0),), test_period=False)
                adapt_out = run(ADAPT, namespace)
                run(RUN, namespace)
                run(PAIRED, namespace)

                self.assertIn(f"{masked_model} rows: 4 scored: 3", adapt_out)
                masked_frame = namespace["t6a24_frames"][masked_model]
                masked_row = masked_frame.loc[masked_frame["origin"] == months[0]].iloc[0]
                self.assertTrue(np.isnan(masked_row["forecast"]))
                self.assertEqual(masked_row["target_value"], 1.0)

                coverage = namespace["t6a24_validation_coverage"].set_index("model_id")
                headline = namespace["t6a24_validation_headline"].set_index("model_id")
                table = namespace["t6a24_validation_table"].set_index("model_id")
                common = namespace["t6a24_validation_common"]
                missing = namespace["t6a24_validation_missing"]
                paired_loss = namespace["t6a24_validation_paired_loss"]

                excluded_key = (0, 1, months[0])
                self.assertEqual(len(common), 3)
                self.assertNotIn(excluded_key, common)
                self.assertEqual(missing[masked_model], {excluded_key})
                self.assertEqual(paired_loss.shape, (3, 9))
                self.assertNotIn(months[0], set(paired_loss["origin"]))

                ao_err = self.BASE_ERRORS["atkeson_ohanian"]
                for model_id in ALL_MODELS:
                    err = self.BASE_ERRORS[model_id]
                    expected_own_scored = 3 if model_id == masked_model else 4
                    expected_missing = 1 if model_id == masked_model else 0
                    expected_missing_folds = "0" if model_id == masked_model else ""
                    expected_paired = 3 if masked_model in ("atkeson_ohanian", model_id) else 4

                    self.assertEqual(int(coverage.loc[model_id, "n_required"]), 4)
                    self.assertEqual(int(coverage.loc[model_id, "n_scored"]), expected_own_scored)
                    self.assertEqual(int(coverage.loc[model_id, "n_missing"]), expected_missing)
                    self.assertEqual(coverage.loc[model_id, "missing_folds"], expected_missing_folds)
                    if model_id != masked_model:
                        self.assertEqual(missing[model_id], set())

                    # Independent headline metrics (each model over its own scored rows).
                    self.assertEqual(int(headline.loc[model_id, "n_scored"]), expected_own_scored)
                    self.assertAlmostEqual(float(headline.loc[model_id, "mae"]), err)
                    self.assertAlmostEqual(float(headline.loc[model_id, "rmse"]), err)
                    self.assertAlmostEqual(float(headline.loc[model_id, "mase_mean"]), err / self.MASE_SCALE)
                    self.assertAlmostEqual(float(headline.loc[model_id, "mase_median"]), err / self.MASE_SCALE)
                    self.assertAlmostEqual(float(headline.loc[model_id, "ratio_vs_ao"]), err / ao_err)
                    self.assertAlmostEqual(float(headline.loc[model_id, "n_eff"]), float(expected_own_scored))

                    # Independent like-for-like metrics (common 3 rows, pairwise ratio_vs_ao).
                    self.assertEqual(int(table.loc[model_id, "n_scored"]), 3)
                    self.assertAlmostEqual(float(table.loc[model_id, "mae"]), err)
                    self.assertAlmostEqual(float(table.loc[model_id, "rmse"]), err)
                    self.assertAlmostEqual(float(table.loc[model_id, "mase_mean"]), err / self.MASE_SCALE)
                    self.assertAlmostEqual(float(table.loc[model_id, "mase_median"]), err / self.MASE_SCALE)
                    self.assertAlmostEqual(float(table.loc[model_id, "ratio_vs_ao"]), err / ao_err)
                    self.assertEqual(int(table.loc[model_id, "n_paired"]), expected_paired)
                    self.assertAlmostEqual(float(table.loc[model_id, "n_eff"]), 3.0)
                    self.assertEqual(paired_loss[model_id].tolist(), [err, err, err])

    def test_finite_unscored_row_in_test_period_honored_through_disk_round_trip(self):
        from abacus_core.benchmarks.tuning import FrozenConfig
        from abacus_core.model.artefacts import read_benchmark_freeze, write_benchmark_freeze, write_panel

        namespace, panel, months = self._fixture(
            unscored=(("matched_rw", 6), (SARIMA_ID, 6)), test_period=True,
        )
        val_panel = panel.loc[panel["origin"] <= pd.Timestamp("2009-12-31")].reset_index(drop=True)
        test_panel = panel.loc[panel["origin"] > pd.Timestamp("2009-12-31")].reset_index(drop=True)
        val_ref = pd.DataFrame({"fold_id": [0, 1], "h": [1, 1], "scale": [self.MASE_SCALE, self.MASE_SCALE]})
        test_ref = pd.DataFrame({"fold_id": [3], "h": [1], "scale": [self.MASE_SCALE]})

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            write_benchmark_freeze(root, [FrozenConfig(f, 1, "C1", "a" * 64, 0.5) for f in ("bridge", "sarima", "xgboost")])
            freeze_digest = read_benchmark_freeze(root).digest
            write_panel(val_panel, val_ref, root, name="benchmarks-validation", period="validation",
                        code_commit="b" * 40, freeze_digest=None)
            write_panel(test_panel, test_ref, root, name="benchmarks-test", period="test",
                        code_commit="b" * 40, freeze_digest=freeze_digest)

            load_ns = {
                "os": os,
                "Path": Path,
                "T6A_TEST_PERIOD": True,
                "T6A_FREEZE_RECORD": tuning_freeze_for_root(root),
            }
            with mock.patch.dict(os.environ, {SWITCH: str(root)}, clear=True):
                run(LOAD, load_ns)
            namespace["T5_RECORDED"] = load_ns["T5_RECORDED"]
            run(ADAPT, namespace)
            run(RUN, namespace)
            run(PAIRED, namespace)

        test_cov = namespace["t6a24_test_coverage"].set_index("model_id")
        test_table = namespace["t6a24_test_table"].set_index("model_id")
        test_headline = namespace["t6a24_test_headline"].set_index("model_id")
        for model_id in ALL_MODELS:
            err = self.BASE_ERRORS[model_id]
            masked = model_id in ("matched_rw", SARIMA_ID)
            self.assertEqual(int(test_cov.loc[model_id, "n_required"]), 2)
            self.assertEqual(int(test_cov.loc[model_id, "n_scored"]), 1 if masked else 2)
            self.assertEqual(int(test_cov.loc[model_id, "n_missing"]), 1 if masked else 0)
            self.assertEqual(test_cov.loc[model_id, "missing_folds"], "3" if masked else "")
            self.assertAlmostEqual(float(test_headline.loc[model_id, "mae"]), err)
            self.assertAlmostEqual(float(test_table.loc[model_id, "mae"]), err)
            self.assertEqual(int(test_table.loc[model_id, "n_scored"]), 1)
        self.assertEqual(namespace["t6a24_test_paired_loss"]["origin"].tolist(), [months[7]])

    def test_unrepresentable_scored_mask_cases_raise_recorded_benchmark_error(self):
        cases = (
            ("fitted_scored_nan_forecast", SARIMA_ID, "forecast", np.nan, False),
            ("fitted_scored_inf_forecast", XGBOOST_ID, "forecast", np.inf, False),
            ("fitted_scored_nan_target", "bridge_regression", "target_value", np.nan, False),
            ("cheap_scored_nan_forecast", "matched_rw", "forecast", np.nan, True),
            ("cheap_scored_nan_target", "atkeson_ohanian", "target_value", np.nan, True),
        )
        for label, model_id, column, bad_value, mirror_inline in cases:
            with self.subTest(case=label):
                namespace, panel, _ = self._fixture(test_period=False)
                row_idx = panel.index[(panel["model_id"] == model_id) & (panel["fold_id"] == 0)][0]
                panel.loc[row_idx, column] = bad_value
                panel.loc[row_idx, "scored"] = True
                if mirror_inline:
                    ns_key, col = self.CHEAP_COLUMNS[model_id]
                    inline_col = col if column == "forecast" else "target_value"
                    namespace[ns_key][1].loc[0, inline_col] = bad_value
                namespace["T5_RECORDED"] = RecordedBenchmarks(panel, {})
                with self.assertRaisesRegex(RecordedBenchmarkError, f"{model_id}.*non-finite"):
                    run(ADAPT, namespace)

        namespace, panel, _ = self._fixture(test_period=False)
        panel["scored"] = panel["scored"].astype(int)
        namespace["T5_RECORDED"] = RecordedBenchmarks(panel, {})
        with self.subTest(case="int_mask"), self.assertRaisesRegex(RecordedBenchmarkError, "matched_rw.*boolean"):
            run(ADAPT, namespace)

        namespace, panel, _ = self._fixture(test_period=False)
        panel["scored"] = panel["scored"].astype("boolean")
        row_idx = panel.index[(panel["model_id"] == SARIMA_ID) & (panel["fold_id"] == 0)][0]
        panel.loc[row_idx, "scored"] = pd.NA
        namespace["T5_RECORDED"] = RecordedBenchmarks(panel, {})
        with self.subTest(case="nullable_na_mask"), self.assertRaisesRegex(RecordedBenchmarkError, f"{SARIMA_ID}.*boolean"):
            run(ADAPT, namespace)


class RecordedMaseScaleAuditTests(unittest.TestCase):
    """Replay must verify active ``(fold_id, h)`` MASE scales against recorded ``mase_reference.csv`` before scoring."""

    MASE_SCALE = RecordedMaskScoringTests.MASE_SCALE

    def _loaded_disk_namespace(self, *, test_period=False, mase_overrides=None):
        from abacus_core.benchmarks.tuning import FrozenConfig
        from abacus_core.model.artefacts import (
            read_benchmark_freeze,
            write_benchmark_freeze,
            write_panel,
        )

        namespace, panel, _ = RecordedMaskScoringTests()._fixture(test_period=test_period)
        val_panel = panel.loc[panel["origin"] <= pd.Timestamp("2009-12-31")].reset_index(drop=True)
        val_ref = pd.DataFrame({"fold_id": [0, 1], "h": [1, 1], "scale": [self.MASE_SCALE, self.MASE_SCALE]})

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            write_benchmark_freeze(root, [FrozenConfig(f, 1, "C1", "a" * 64, 0.5) for f in ("bridge", "sarima", "xgboost")])
            freeze_digest = read_benchmark_freeze(root).digest
            write_panel(val_panel, val_ref, root, name="benchmarks-validation", period="validation",
                        code_commit="b" * 40, freeze_digest=None)
            if test_period:
                test_panel = panel.loc[panel["origin"] > pd.Timestamp("2009-12-31")].reset_index(drop=True)
                test_ref = pd.DataFrame({"fold_id": [3], "h": [1], "scale": [self.MASE_SCALE]})
                write_panel(test_panel, test_ref, root, name="benchmarks-test", period="test",
                            code_commit="b" * 40, freeze_digest=freeze_digest)

            load_ns = {
                "os": os,
                "Path": Path,
                "T6A_TEST_PERIOD": test_period,
                "T6A_FREEZE_RECORD": tuning_freeze_for_root(root) if test_period else None,
            }
            with mock.patch.dict(os.environ, {SWITCH: str(root)}, clear=True):
                run(LOAD, load_ns)
            namespace["T5_RECORDED"] = load_ns["T5_RECORDED"]
            if mase_overrides:
                mase = namespace["mase_denominators"].copy()
                for (fold_id, horizon_m), value in mase_overrides.items():
                    mase.loc[(mase["fold_id"] == fold_id) & (mase["horizon_m"] == horizon_m), "mase_denominator"] = value
                namespace["mase_denominators"] = mase
            run(ADAPT, namespace)
            return namespace

    def test_one_active_scale_change_fails_before_scoring_with_forecasts_unchanged(self):
        # Inactive folds (border fold 2, and test fold 3 during validation-only replay) do not trigger failure.
        val_ok = self._loaded_disk_namespace(test_period=False, mase_overrides={(2, 1): 99.0, (3, 1): 99.0})
        run(RUN, val_ok)
        self.assertIsNotNone(val_ok["t6a24_validation_table"])

        test_ok = self._loaded_disk_namespace(test_period=True, mase_overrides={(2, 1): 99.0})
        run(RUN, test_ok)
        self.assertIsNotNone(test_ok["t6a24_test_table"])

        # Changing one active validation scale with all forecasts unchanged must fail before scoring.
        val_drift = self._loaded_disk_namespace(test_period=False, mase_overrides={(1, 1): self.MASE_SCALE + 1e-6})
        val_drift["headline_table"] = reached
        val_drift["comparison_table"] = reached
        with self.assertRaisesRegex(RecordedBenchmarkError, r"validation.*mase_denominators.*\(1, 1\)"):
            run(RUN, val_drift)

        # Changing one active test scale with validation scales and all forecasts unchanged must fail before test scoring.
        test_drift = self._loaded_disk_namespace(test_period=True, mase_overrides={(3, 1): self.MASE_SCALE + 1e-6})
        real_headline = test_drift["headline_table"]
        seen_periods = []

        def guard_headline(frames, **kwargs):
            seen_periods.append(sorted(set(frames["matched_rw"]["fold_id"])))
            if 3 in seen_periods[-1]:
                raise Reached
            return real_headline(frames, **kwargs)

        test_drift["headline_table"] = guard_headline
        with self.assertRaisesRegex(RecordedBenchmarkError, r"test.*mase_denominators.*\(3, 1\)"):
            run(RUN, test_drift)
        self.assertEqual(seen_periods, [[0, 1]])

    def test_missing_recorded_mase_or_key_mismatch_fails_closed_before_scoring(self):
        cases = (
            ("missing_recorded_map", lambda ns: ns.__setitem__(
                "T5_RECORDED", ns["T5_RECORDED"]._replace(mase_references={}),
            ), r"validation.*mase_reference.*missing"),
            ("missing_local_scale", lambda ns: ns.__setitem__(
                "mase_denominators", ns["mase_denominators"].loc[ns["mase_denominators"]["fold_id"] != 1].copy(),
            ), r"validation.*missing active"),
            ("extra_recorded_key", lambda ns: ns.__setitem__(
                "T5_RECORDED", ns["T5_RECORDED"]._replace(mase_references={
                    "validation": pd.DataFrame({"fold_id": [0, 1, 2], "h": [1, 1, 1], "scale": [self.MASE_SCALE] * 3}),
                }),
            ), r"validation.*do not match recorded mase_reference"),
            ("non_positive_local_scale", lambda ns: ns["mase_denominators"].__setitem__(
                "mase_denominator", [self.MASE_SCALE, 0.0, self.MASE_SCALE, self.MASE_SCALE],
            ), r"validation.*finite and positive"),
            ("nan_local_scale", lambda ns: ns["mase_denominators"].__setitem__(
                "mase_denominator", [self.MASE_SCALE, np.nan, self.MASE_SCALE, self.MASE_SCALE],
            ), r"validation.*missing active|finite and positive"),
        )
        for label, mutate, pattern in cases:
            with self.subTest(case=label):
                ns = self._loaded_disk_namespace(test_period=False)
                mutate(ns)
                ns["headline_table"] = reached
                ns["comparison_table"] = reached
                with self.assertRaisesRegex(RecordedBenchmarkError, pattern):
                    run(RUN, ns)


class InferenceRootRoutingCellTests(unittest.TestCase):
    """6b.2.1-run reads benchmark panel and freeze from ``T5_BENCH_ROOT`` while keeping ``panels/stgnn`` in ``ABACUS_6A_ROOT``."""

    COMMIT = "a" * 40
    MODEL_FREEZE = "b" * 64

    def _write_period_panels(
        self,
        *,
        model_root,
        bench_root,
        period,
        model_offset=0.35,
        bench_offset=0.90,
        bench_mse=0.5,
        bench_winner_overrides=None,
        bench_families=("bridge", "sarima", "xgboost"),
        bench_model_ids=None,
        unscored_bench_models=(),
        write_model=True,
        write_bench=True,
        write_bench_freeze=True,
        bench_freeze_digest=None,
        bench_manifest_period=None,
    ):
        from abacus_core import inference as inf
        from abacus_core.benchmarks.tuning import FrozenConfig
        from abacus_core.model.artefacts import (
            PANEL_COLUMNS, read_benchmark_freeze, write_benchmark_freeze, write_panel,
        )

        start = "2010-01-31" if period == "test" else "2005-01-31"
        origins = list(pd.date_range(start, periods=48, freq="ME"))
        pos = np.arange(len(origins), dtype=np.float64)
        target = 2.0 + np.sin(pos / 3.0) + 0.05 * pos
        fold_ids = np.repeat(np.array([0, 1], dtype=np.int64), 24)
        reference = pd.DataFrame({"fold_id": [0, 1], "h": [6, 6], "scale": [1.0, 1.5]})

        model_freeze = self.MODEL_FREEZE if period == "test" else None
        written_bench_freeze = None
        if write_bench_freeze:
            overrides = bench_winner_overrides or {}
            configs = [
                FrozenConfig(family, 6, *overrides.get(family, ("C1", "d" * 64)), bench_mse)
                for family in bench_families
            ]
            write_benchmark_freeze(bench_root, configs)
            written_bench_freeze = read_benchmark_freeze(bench_root).digest
        if bench_freeze_digest == "from_file":
            bench_freeze = written_bench_freeze
        elif bench_freeze_digest is not None:
            bench_freeze = bench_freeze_digest
        else:
            bench_freeze = written_bench_freeze if period == "test" else None

        digests = {}
        if write_model:
            model_panel = pd.DataFrame({
                "model_id": "stgnn",
                "case": "cpi_only",
                "arm": "arm1",
                "config_id": "cfg1",
                "fold_id": fold_ids,
                "h": 6,
                "origin": origins,
                "target_value": target,
                "forecast": target + model_offset * np.sin(pos / 8.0),
                "scored": True,
            }, columns=PANEL_COLUMNS)
            path = write_panel(model_panel, reference, model_root, name="stgnn", period=period,
                               code_commit=self.COMMIT, freeze_digest=model_freeze)
            digests["model_panel_digest"] = json.loads((path / "panel_manifest.json").read_text())["panel_digest"]

        if write_bench:
            benchmarks = inf.mandatory_benchmarks() if bench_model_ids is None else bench_model_ids
            unscored = set(unscored_bench_models)
            rows = []
            for idx, bench_id in enumerate(benchmarks):
                fc = target + (bench_offset + 0.2 * idx) * np.sin(pos / 8.0 + 1.1 + 0.2 * idx)
                for fold_id, origin, y, yhat in zip(fold_ids, origins, target, fc, strict=True):
                    rows.append({
                        "model_id": bench_id,
                        "case": "cpi_only",
                        "arm": "arm1",
                        "config_id": bench_id,
                        "fold_id": int(fold_id),
                        "h": 6,
                        "origin": origin,
                        "target_value": float(y),
                        "forecast": float(yhat),
                        "scored": bench_id not in unscored,
                    })
            bench_panel = pd.DataFrame(rows, columns=PANEL_COLUMNS)
            manifest_period = period if bench_manifest_period is None else bench_manifest_period
            path = write_panel(bench_panel, reference, bench_root, name=f"benchmarks-{period}", period=manifest_period,
                               code_commit=self.COMMIT, freeze_digest=bench_freeze)
            digests["benchmark_panel_digest"] = json.loads((path / "panel_manifest.json").read_text())["panel_digest"]
            digests["benchmark_freeze_digest"] = bench_freeze

        folds = (
            SimpleNamespace(fold_id=0, test_positions=tuple(range(24)), test_origins=tuple(origins[:24])),
            SimpleNamespace(fold_id=1, test_positions=tuple(range(24, 48)), test_origins=tuple(origins[24:])),
        )
        trim = SimpleNamespace(positions=list(range(len(origins))), origins=origins)
        return digests, folds, trim

    def _run_inference(self, *, run_root, bench_root, period, folds, trim, env_extra=None, tuning_benchmarks=None):
        from abacus_core.benchmarks.tuning import FrozenConfig
        from abacus_core.tuning.freeze import BenchmarkFreeze
        from abacus_core.tuning.freeze_build import benchmark_status_from_harness

        namespace = {
            "HORIZONS": (6,),
            "t312_folds": {6: folds},
            "t6a_test_ids": {6: [0, 1]},
            "t312_trim": {6: trim},
            "T5_BENCH_ROOT": None if bench_root is None else str(bench_root),
        }
        env = {
            "ABACUS_6B_INFERENCE": "1",
            "ABACUS_6A_ROOT": str(run_root),
            "ABACUS_6B_CASE": "cpi_only",
            "ABACUS_6B_ARM": "arm1",
            "ABACUS_6B_PERIOD": period,
        }
        if period == "test":
            env |= {"ABACUS_6A_FREEZE": "/fake/freeze.json", "ABACUS_6A_EXPECT": "/fake/expect.json"}
        if env_extra:
            env |= env_extra
        if tuning_benchmarks is None:
            configs = {(family, 6): FrozenConfig(family, 6, "C1", "d" * 64, 0.5)
                       for family in ("bridge", "sarima", "xgboost")}
            tuning_benchmarks = tuple(
                BenchmarkFreeze.from_dict(row) for row in benchmark_status_from_harness(configs)
            )
        authority = (
            SimpleNamespace(freeze_digest=self.MODEL_FREEZE, benchmarks=tuning_benchmarks),
            SimpleNamespace(),
        )
        with mock.patch.dict(os.environ, env, clear=True), \
                mock.patch("abacus_core.tuning.oos.load_authority", return_value=authority):
            printed = run(INFERENCE, namespace)
        return namespace, printed

    def test_test_period_routes_benchmark_panel_and_freeze_to_recorded_root_while_model_stays_in_run_root(self):
        with tempfile.TemporaryDirectory() as run_dir, tempfile.TemporaryDirectory() as bench_dir:
            run_root, bench_root = Path(run_dir), Path(bench_dir)
            # Disjoint roots: run_root has only panels/stgnn; bench_root has only benchmark panels + freeze.
            self._write_period_panels(
                model_root=run_root, bench_root=bench_root, period="validation",
                write_model=False, write_bench=True, write_bench_freeze=False,
            )
            digests, folds, trim = self._write_period_panels(
                model_root=run_root, bench_root=bench_root, period="test",
                write_model=True, write_bench=True, write_bench_freeze=True,
            )
            self.assertFalse((run_root / "panels" / "benchmarks-test").exists())
            self.assertFalse((run_root / "benchmarks" / "freeze.json").exists())
            self.assertFalse((bench_root / "panels" / "stgnn").exists())

            # Exercise the real t5bench-load -> t6b21-run handoff via T5_BENCH_ROOT.
            load_ns = {
                "os": os,
                "Path": Path,
                "T6A_TEST_PERIOD": True,
                "T6A_FREEZE_RECORD": tuning_freeze_for_root(bench_root, freeze_digest=self.MODEL_FREEZE),
            }
            with mock.patch.dict(os.environ, {SWITCH: str(bench_root)}, clear=True):
                run(LOAD, load_ns)
            self.assertEqual(load_ns["T5_BENCH_ROOT"], str(bench_root))

            namespace, printed = self._run_inference(
                run_root=run_root, bench_root=load_ns["T5_BENCH_ROOT"], period="test", folds=folds, trim=trim,
            )
            provenance = dict(namespace["t6b21_reports"][6].provenance)
            self.assertEqual(provenance["model_panel_digest"], digests["model_panel_digest"])
            self.assertEqual(provenance["benchmark_panel_digest"], digests["benchmark_panel_digest"])
            self.assertEqual(len(namespace["t6b21_reports"][6].pairs), 6)
            self.assertIn("6b.2.1 test: h=6 gate =", printed)

    def test_test_period_refuses_internally_valid_benchmark_root_with_different_winner(self):
        with tempfile.TemporaryDirectory() as run_dir, tempfile.TemporaryDirectory() as bench_dir:
            run_root, bench_root = Path(run_dir), Path(bench_dir)
            _, folds, trim = self._write_period_panels(
                model_root=run_root, bench_root=run_root, period="test",
                write_model=True, write_bench=False, write_bench_freeze=False,
            )
            self._write_period_panels(
                model_root=bench_root, bench_root=bench_root, period="test",
                write_model=False, write_bench=True, write_bench_freeze=True,
                bench_winner_overrides={"sarima": ("S99", "e" * 64)},
            )
            with (
                mock.patch("abacus_core.model.artefacts.read_panel", side_effect=AssertionError("must not read panels")),
                self.assertRaisesRegex(RecordedBenchmarkError, r"sarima.*6.*S99"),
            ):
                self._run_inference(run_root=run_root, bench_root=bench_root, period="test", folds=folds, trim=trim)

    def test_test_period_refuses_agreeing_not_evaluated_freeze_when_test_panel_has_scored_sarima_row(self):
        for label, model_ids, pattern in (
            ("harness_sarima_univariate", ("matched_rw", SARIMA_ID), r"sarima_univariate.*sarima.*6.*not_evaluated"),
            ("catalogue_sarima", None, r"sarima.*6.*not_evaluated"),
        ):
            with self.subTest(case=label), tempfile.TemporaryDirectory() as run_dir, tempfile.TemporaryDirectory() as bench_dir:
                run_root, bench_root = Path(run_dir), Path(bench_dir)
                _, folds, trim = self._write_period_panels(
                    model_root=run_root, bench_root=run_root, period="test",
                    write_model=True, write_bench=False, write_bench_freeze=False,
                )
                self._write_period_panels(
                    model_root=bench_root, bench_root=bench_root, period="test",
                    bench_families=("bridge", "xgboost"),
                    bench_model_ids=model_ids,
                    write_model=False, write_bench=True, write_bench_freeze=True,
                )
                agreeing_benchmarks = tuning_freeze_for_root(bench_root, freeze_digest=self.MODEL_FREEZE).benchmarks
                with (
                    mock.patch("abacus_core.inference.compare_panels", reached),
                    self.assertRaisesRegex(RecordedBenchmarkError, pattern),
                ):
                    self._run_inference(
                        run_root=run_root,
                        bench_root=bench_root,
                        period="test",
                        folds=folds,
                        trim=trim,
                        tuning_benchmarks=agreeing_benchmarks,
                    )

    def test_agreeing_not_evaluated_freeze_allows_unscored_test_rows_and_validation_in_inference(self):
        with tempfile.TemporaryDirectory() as run_dir, tempfile.TemporaryDirectory() as bench_dir:
            run_root, bench_root = Path(run_dir), Path(bench_dir)
            _, folds, trim = self._write_period_panels(
                model_root=run_root, bench_root=run_root, period="test",
                write_model=True, write_bench=False, write_bench_freeze=False,
            )
            digests, _, _ = self._write_period_panels(
                model_root=bench_root, bench_root=bench_root, period="test",
                bench_families=("bridge", "xgboost"),
                unscored_bench_models=("sarima",),
                write_model=False, write_bench=True, write_bench_freeze=True,
            )
            agreeing_benchmarks = tuning_freeze_for_root(bench_root, freeze_digest=self.MODEL_FREEZE).benchmarks
            namespace, _ = self._run_inference(
                run_root=run_root,
                bench_root=bench_root,
                period="test",
                folds=folds,
                trim=trim,
                tuning_benchmarks=agreeing_benchmarks,
            )
            self.assertEqual(
                dict(namespace["t6b21_reports"][6].provenance)["benchmark_panel_digest"],
                digests["benchmark_panel_digest"],
            )

        with tempfile.TemporaryDirectory() as run_dir, tempfile.TemporaryDirectory() as bench_dir:
            run_root, bench_root = Path(run_dir), Path(bench_dir)
            digests, folds, trim = self._write_period_panels(
                model_root=run_root, bench_root=bench_root, period="validation",
                write_model=True, write_bench=True, write_bench_freeze=False,
            )
            namespace, printed = self._run_inference(
                run_root=run_root, bench_root=bench_root, period="validation", folds=folds, trim=trim,
            )
            self.assertEqual(
                dict(namespace["t6b21_reports"][6].provenance)["benchmark_panel_digest"],
                digests["benchmark_panel_digest"],
            )
            self.assertIn("the h=6 gate is not evaluated on validation rows", printed)

    def test_distinct_populated_roots_pick_model_from_run_root_and_benchmarks_from_selected_root(self):
        with tempfile.TemporaryDirectory() as run_dir, tempfile.TemporaryDirectory() as bench_dir:
            run_root, bench_root = Path(run_dir), Path(bench_dir)
            run_digests, folds, trim = self._write_period_panels(
                model_root=run_root, bench_root=run_root, period="test",
                model_offset=0.30, bench_offset=0.80, bench_mse=0.4,
            )
            bench_digests, _, _ = self._write_period_panels(
                model_root=bench_root, bench_root=bench_root, period="test",
                model_offset=0.55, bench_offset=1.25, bench_mse=0.9,
            )
            self.assertNotEqual(run_digests["model_panel_digest"], bench_digests["model_panel_digest"])
            self.assertNotEqual(run_digests["benchmark_panel_digest"], bench_digests["benchmark_panel_digest"])

            recorded_ns, _ = self._run_inference(
                run_root=run_root, bench_root=bench_root, period="test", folds=folds, trim=trim,
            )
            recorded_prov = dict(recorded_ns["t6b21_reports"][6].provenance)
            self.assertEqual(recorded_prov["model_panel_digest"], run_digests["model_panel_digest"])
            self.assertEqual(recorded_prov["benchmark_panel_digest"], bench_digests["benchmark_panel_digest"])

            default_ns, _ = self._run_inference(
                run_root=run_root, bench_root=None, period="test", folds=folds, trim=trim,
            )
            default_prov = dict(default_ns["t6b21_reports"][6].provenance)
            self.assertEqual(default_prov["model_panel_digest"], run_digests["model_panel_digest"])
            self.assertEqual(default_prov["benchmark_panel_digest"], run_digests["benchmark_panel_digest"])

    def test_validation_period_routes_benchmark_panel_to_recorded_root_while_model_stays_in_run_root(self):
        with tempfile.TemporaryDirectory() as run_dir, tempfile.TemporaryDirectory() as bench_dir:
            run_root, bench_root = Path(run_dir), Path(bench_dir)
            digests, folds, trim = self._write_period_panels(
                model_root=run_root, bench_root=bench_root, period="validation",
                write_model=True, write_bench=True, write_bench_freeze=False,
            )
            self.assertFalse((run_root / "panels" / "benchmarks-validation").exists())
            namespace, printed = self._run_inference(
                run_root=run_root, bench_root=bench_root, period="validation", folds=folds, trim=trim,
            )
            provenance = dict(namespace["t6b21_reports"][6].provenance)
            self.assertEqual(provenance["model_panel_digest"], digests["model_panel_digest"])
            self.assertEqual(provenance["benchmark_panel_digest"], digests["benchmark_panel_digest"])
            self.assertIn("the h=6 gate is not evaluated on validation rows", printed)

    def test_validation_period_accepts_unstamped_and_matching_stamped_panels_and_refuses_foreign_stamped(self):
        from abacus_core.model.artefacts import read_benchmark_freeze
        from abacus_core.recorded_benchmarks import load_recorded_benchmarks

        for label, write_freeze, stamp in (
            ("unstamped_without_freeze", False, None),
            ("unstamped_with_freeze", True, None),
            ("matching_stamped", True, "from_file"),
        ):
            with self.subTest(case=label), tempfile.TemporaryDirectory() as run_dir, tempfile.TemporaryDirectory() as bench_dir:
                run_root, bench_root = Path(run_dir), Path(bench_dir)
                digests, folds, trim = self._write_period_panels(
                    model_root=run_root,
                    bench_root=bench_root,
                    period="validation",
                    bench_model_ids=ALL_MODELS,
                    write_model=True,
                    write_bench=True,
                    write_bench_freeze=write_freeze,
                    bench_freeze_digest=stamp,
                )
                if write_freeze:
                    expected_freeze = read_benchmark_freeze(bench_root).digest
                    recorded = load_recorded_benchmarks(
                        bench_root, freeze_digest=expected_freeze, periods=("validation",),
                    )
                    self.assertEqual(recorded.digests["validation"]["panel_digest"], digests["benchmark_panel_digest"])

                namespace, printed = self._run_inference(
                    run_root=run_root, bench_root=bench_root, period="validation", folds=folds, trim=trim,
                )
                report = namespace["t6b21_reports"][6]
                provenance = dict(report.provenance)
                self.assertEqual(len(report.pairs), 6)
                self.assertEqual(provenance["model_panel_digest"], digests["model_panel_digest"])
                self.assertEqual(provenance["benchmark_panel_digest"], digests["benchmark_panel_digest"])
                self.assertEqual(namespace["t6b21_benchmark"].manifest["freeze_digest"], digests["benchmark_freeze_digest"])
                self.assertIn("the h=6 gate is not evaluated on validation rows", printed)

        foreign_digest = "e" * 64
        for label, write_freeze, pattern in (
            ("foreign_stamped_with_freeze", True, r"freeze_digest.*ran under freeze"),
            ("foreign_stamped_without_freeze", False, r"freeze_digest.*no benchmark freeze"),
        ):
            with self.subTest(case=label), tempfile.TemporaryDirectory() as run_dir, tempfile.TemporaryDirectory() as bench_dir:
                run_root, bench_root = Path(run_dir), Path(bench_dir)
                _, folds, trim = self._write_period_panels(
                    model_root=run_root,
                    bench_root=bench_root,
                    period="validation",
                    bench_model_ids=ALL_MODELS,
                    write_model=True,
                    write_bench=True,
                    write_bench_freeze=write_freeze,
                    bench_freeze_digest=foreign_digest,
                )
                if write_freeze:
                    expected_freeze = read_benchmark_freeze(bench_root).digest
                    self.assertNotEqual(expected_freeze, foreign_digest)
                    with self.assertRaisesRegex(RecordedBenchmarkError, "freeze_digest"):
                        load_recorded_benchmarks(
                            bench_root, freeze_digest=expected_freeze, periods=("validation",),
                        )
                with (
                    mock.patch("abacus_core.inference.compare_panels", reached),
                    self.assertRaisesRegex(RecordedBenchmarkError, pattern),
                ):
                    self._run_inference(
                        run_root=run_root, bench_root=bench_root, period="validation", folds=folds, trim=trim,
                    )

    def test_inference_refuses_benchmark_panel_with_mismatched_manifest_period(self):
        cases = (
            ("validation_dir_with_test_manifest", "validation", "test", "from_file", r"period is 'test', not 'validation'"),
            ("test_dir_with_validation_manifest", "test", "validation", "from_file", r"period is 'validation', not 'test'"),
        )
        for label, period, manifest_period, stamp, pattern in cases:
            with self.subTest(case=label), tempfile.TemporaryDirectory() as run_dir, tempfile.TemporaryDirectory() as bench_dir:
                run_root, bench_root = Path(run_dir), Path(bench_dir)
                _, folds, trim = self._write_period_panels(
                    model_root=run_root,
                    bench_root=bench_root,
                    period=period,
                    write_model=True,
                    write_bench=True,
                    write_bench_freeze=True,
                    bench_freeze_digest=stamp,
                    bench_manifest_period=manifest_period,
                )
                with (
                    mock.patch("abacus_core.inference.compare_panels", reached),
                    self.assertRaisesRegex(RecordedBenchmarkError, pattern),
                ):
                    self._run_inference(
                        run_root=run_root, bench_root=bench_root, period=period, folds=folds, trim=trim,
                    )

    def test_missing_or_mismatched_recorded_benchmark_artefacts_fail_without_falling_back_to_run_root(self):
        with tempfile.TemporaryDirectory() as run_dir, tempfile.TemporaryDirectory() as bench_dir:
            run_root, bench_root = Path(run_dir), Path(bench_dir)
            _, folds, trim = self._write_period_panels(
                model_root=run_root, bench_root=run_root, period="test",
                model_offset=0.30, bench_offset=0.80, bench_mse=0.4,
            )
            # 1. Missing panels/benchmarks-test in bench_root (even though run_root has one).
            with self.assertRaisesRegex(RuntimeError, f"STOP-6B21-INPUT.*no verified panel.*{bench_root}"):
                self._run_inference(run_root=run_root, bench_root=bench_root, period="test", folds=folds, trim=trim)

            # 2. Panel exists in bench_root, but benchmarks/freeze.json is missing there.
            self._write_period_panels(
                model_root=bench_root, bench_root=bench_root, period="test",
                write_model=False, write_bench=True, write_bench_freeze=True,
                bench_offset=1.10, bench_mse=0.7,
            )
            freeze_file = bench_root / "benchmarks" / "freeze.json"
            original_freeze = freeze_file.read_text()
            freeze_file.unlink()
            with self.assertRaisesRegex(RuntimeError, f"STOP-6B21-INPUT.*no benchmark freeze.*{bench_root}"):
                self._run_inference(run_root=run_root, bench_root=bench_root, period="test", folds=folds, trim=trim)

            # 3. Altered freeze.json in bench_root fails digest verification instead of using run_root's freeze.
            records = json.loads(original_freeze)
            records[0]["pooled_mse"] += 1.0
            freeze_file.write_text(json.dumps(records, sort_keys=True) + "\n")
            with self.assertRaisesRegex(ValueError, "ran under freeze"):
                self._run_inference(run_root=run_root, bench_root=bench_root, period="test", folds=folds, trim=trim)

    def test_persisted_benchmark_model_ids_normalize_copy_for_comparison_without_mutating_stored_panel(self):
        from abacus_core import inference as inf
        from abacus_core.model.artefacts import read_benchmark_freeze, read_panel

        expected_config_by_canonical = {
            "matched_random_walk": "matched_rw",
            "atkeson_ohanian": "atkeson_ohanian",
            "seasonal_naive": "seasonal_naive",
            "bridge": "bridge_regression",
            "sarima": SARIMA_ID,
            "xgboost": XGBOOST_ID,
        }
        for period in ("validation", "test"):
            recorded_ids = set(
                pd.read_csv(RECORDED_ROOT / "panels" / f"benchmarks-{period}" / "panel.csv", usecols=["model_id"])[
                    "model_id"
                ]
            )
            self.assertEqual(recorded_ids, set(ALL_MODELS), period)

        real_compare_panels = inf.compare_panels
        captured = {}

        def spy_compare_panels(model_panel, benchmark_panel, **kwargs):
            captured["benchmark_panel"] = benchmark_panel
            captured["benchmark_manifest"] = kwargs["benchmark_manifest"]
            return real_compare_panels(model_panel, benchmark_panel, **kwargs)

        for period in ("test", "validation"):
            with self.subTest(period=period), tempfile.TemporaryDirectory() as run_dir, tempfile.TemporaryDirectory() as bench_dir:
                run_root, bench_root = Path(run_dir), Path(bench_dir)
                digests, folds, trim = self._write_period_panels(
                    model_root=run_root,
                    bench_root=bench_root,
                    period=period,
                    bench_model_ids=ALL_MODELS,
                    write_model=True,
                    write_bench=True,
                    write_bench_freeze=(period == "test"),
                )
                freeze_digest = read_benchmark_freeze(bench_root).digest if period == "test" else None
                fresh_stored = read_panel(bench_root / "panels" / f"benchmarks-{period}", freeze_digest=freeze_digest)
                self.assertEqual(set(fresh_stored.panel["model_id"]), set(ALL_MODELS))
                captured.clear()

                with mock.patch("abacus_core.inference.compare_panels", side_effect=spy_compare_panels):
                    namespace, printed = self._run_inference(
                        run_root=run_root,
                        bench_root=bench_root,
                        period=period,
                        folds=folds,
                        trim=trim,
                    )

                report = namespace["t6b21_reports"][6]
                provenance = dict(report.provenance)
                self.assertEqual([pair.benchmark_id for pair in report.pairs], list(inf.mandatory_benchmarks()))
                self.assertEqual(provenance["model_panel_digest"], digests["model_panel_digest"])
                self.assertEqual(provenance["benchmark_panel_digest"], digests["benchmark_panel_digest"])
                self.assertEqual(captured["benchmark_manifest"], fresh_stored.manifest)

                stored_panel = namespace["t6b21_benchmark"].panel
                self.assertIsNot(captured["benchmark_panel"], stored_panel)
                pd.testing.assert_frame_equal(stored_panel, fresh_stored.panel)
                self.assertEqual(set(stored_panel["model_id"]), set(ALL_MODELS))
                self.assertEqual(namespace["t6b21_benchmark"].manifest, fresh_stored.manifest)

                passed_pairs = set(
                    zip(captured["benchmark_panel"]["model_id"], captured["benchmark_panel"]["config_id"], strict=True)
                )
                self.assertEqual(passed_pairs, set(expected_config_by_canonical.items()))
                if period == "test":
                    self.assertIn("6b.2.1 test: h=6 gate =", printed)
                else:
                    self.assertIn("the h=6 gate is not evaluated on validation rows", printed)

    def test_committed_stgnn_and_benchmark_panels_forecast_all_all_horizons_preserve_source_integrity(self):
        from abacus_core import inference as inf
        from abacus_core.arm1_graph import rolling_folds_for_horizon
        from abacus_core.model.artefacts import (
            BENCHMARK_FREEZE,
            MASE_REFERENCE,
            PANEL,
            PANEL_MANIFEST,
            read_benchmark_freeze,
            read_panel,
        )
        from abacus_core.model.run_specs import test_fold_ids
        from abacus_core.tuning.freeze import load_frozen
        from abacus_core.tuning.protocol import HORIZONS

        expected_config_by_canonical = {
            "matched_random_walk": "matched_rw",
            "atkeson_ohanian": "atkeson_ohanian",
            "seasonal_naive": "seasonal_naive",
            "bridge": "bridge_regression",
            "sarima": SARIMA_ID,
            "xgboost": XGBOOST_ID,
        }
        source_files = (
            RECORDED_ROOT / BENCHMARK_FREEZE,
            *(
                RECORDED_ROOT / "panels" / panel_name / file_name
                for panel_name in ("stgnn", "benchmarks-test")
                for file_name in (PANEL, PANEL_MANIFEST, MASE_REFERENCE)
            ),
        )
        before_hashes = {path: hashlib.sha256(path.read_bytes()).hexdigest() for path in source_files}

        real_tuning_freeze = load_frozen(RECORDED_TUNING_FREEZE)
        bench_freeze = read_benchmark_freeze(RECORDED_ROOT)
        fresh_model = read_panel(RECORDED_ROOT / "panels" / "stgnn", freeze_digest=real_tuning_freeze.freeze_digest)
        fresh_bench = read_panel(RECORDED_ROOT / "panels" / "benchmarks-test", freeze_digest=bench_freeze.digest)
        self.assertEqual(set(fresh_bench.panel["model_id"]), set(ALL_MODELS))
        self.assertEqual(set(fresh_bench.panel["case"]), {"cpi_only"})
        self.assertEqual(set(fresh_model.panel["case"]), {"cpi_only", "forecast_all"})
        self.assertEqual(set(fresh_model.panel["h"]), set(HORIZONS))

        month_ends = list(pd.date_range("1990-01-31", "2025-12-31", freq="ME"))
        t312_folds = {h: rolling_folds_for_horizon(month_ends, h) for h in HORIZONS}
        t6a_test_ids = {h: test_fold_ids(t312_folds[h]) for h in HORIZONS}

        real_compare_panels = inf.compare_panels
        captured = {}

        def spy_compare_panels(model_panel, benchmark_panel, **kwargs):
            captured[kwargs["horizon"]] = {
                "model_panel": model_panel,
                "benchmark_panel": benchmark_panel,
                "model_manifest": kwargs["model_manifest"],
                "benchmark_manifest": kwargs["benchmark_manifest"],
            }
            return real_compare_panels(model_panel, benchmark_panel, **kwargs)

        def verified_authority(freeze_path, _expect_path):
            self.assertEqual(Path(freeze_path), RECORDED_TUNING_FREEZE)
            return load_frozen(freeze_path), SimpleNamespace()

        namespace = {
            "HORIZONS": HORIZONS,
            "t312_folds": t312_folds,
            "t6a_test_ids": t6a_test_ids,
            "t312_trim": {},
            "T5_BENCH_ROOT": str(RECORDED_ROOT),
        }
        env = {
            "ABACUS_6B_INFERENCE": "1",
            "ABACUS_6A_ROOT": str(RECORDED_ROOT),
            "ABACUS_6B_CASE": "forecast_all",
            "ABACUS_6B_ARM": "arm1",
            "ABACUS_6B_PERIOD": "test",
            "ABACUS_6A_FREEZE": str(RECORDED_TUNING_FREEZE),
            "ABACUS_6A_EXPECT": "/unused/expect.json",
        }
        with (
            mock.patch.dict(os.environ, env, clear=True),
            mock.patch("abacus_core.tuning.oos.load_authority", side_effect=verified_authority),
            mock.patch("abacus_core.inference.compare_panels", side_effect=spy_compare_panels),
        ):
            printed = run(INFERENCE, namespace)

        self.assertEqual(set(namespace["t6b21_reports"]), set(HORIZONS))
        self.assertEqual(set(captured), set(HORIZONS))
        for h in HORIZONS:
            with self.subTest(horizon=h):
                report = namespace["t6b21_reports"][h]
                self.assertEqual(report.scope, f"panel/test/forecast_all/arm1/h={h}")
                self.assertEqual(report.case, "forecast_all")
                self.assertEqual(report.arm, "arm1")
                self.assertEqual(report.period, "test")
                self.assertEqual(report.horizon, h)
                self.assertEqual(len(report.pairs), 6)
                self.assertEqual([pair.benchmark_id for pair in report.pairs], list(inf.mandatory_benchmarks()))

                provenance = dict(report.provenance)
                self.assertEqual(provenance["model_panel_digest"], fresh_model.manifest["panel_digest"])
                self.assertEqual(provenance["benchmark_panel_digest"], fresh_bench.manifest["panel_digest"])

                required_keys = {
                    (fold.fold_id, h, origin)
                    for fold in t312_folds[h]
                    if fold.fold_id in set(t6a_test_ids[h])
                    for origin in fold.test_origins
                }
                model_scored = fresh_model.panel.loc[
                    (fresh_model.panel["case"] == "forecast_all")
                    & (fresh_model.panel["arm"] == "arm1")
                    & (fresh_model.panel["h"] == h)
                    & fresh_model.panel["scored"]
                ]
                model_keys = set(zip(model_scored["fold_id"], model_scored["h"], model_scored["origin"], strict=True))
                for pair in report.pairs:
                    persisted_id = expected_config_by_canonical[pair.benchmark_id]
                    bench_scored = fresh_bench.panel.loc[
                        (fresh_bench.panel["model_id"] == persisted_id)
                        & (fresh_bench.panel["h"] == h)
                        & fresh_bench.panel["scored"]
                    ]
                    bench_keys = set(zip(bench_scored["fold_id"], bench_scored["h"], bench_scored["origin"], strict=True))
                    expected_paired = len(required_keys & model_keys & bench_keys)
                    self.assertGreater(expected_paired, 0)
                    self.assertEqual(pair.paired_observations, expected_paired, (h, pair.benchmark_id))

                self.assertEqual(captured[h]["model_panel"]["case"].unique().tolist(), ["forecast_all"])
                passed_pairs = set(
                    zip(captured[h]["benchmark_panel"]["model_id"], captured[h]["benchmark_panel"]["config_id"], strict=True)
                )
                self.assertEqual(passed_pairs, set(expected_config_by_canonical.items()))
                self.assertEqual(captured[h]["model_manifest"], fresh_model.manifest)
                self.assertEqual(captured[h]["benchmark_manifest"], fresh_bench.manifest)
                self.assertIn(f"6b.2.1 test: h={h} 6 pairs,", printed)

        self.assertIn("6b.2.1 test: h=6 gate =", printed)

        stored_benchmark = namespace["t6b21_benchmark"]
        self.assertIsNot(namespace["t6b21_benchmark_panel"], stored_benchmark.panel)
        pd.testing.assert_frame_equal(stored_benchmark.panel, fresh_bench.panel)
        self.assertEqual(set(stored_benchmark.panel["model_id"]), set(ALL_MODELS))
        self.assertEqual(stored_benchmark.manifest, fresh_bench.manifest)
        pd.testing.assert_frame_equal(stored_benchmark.mase_reference, fresh_bench.mase_reference)

        stored_model = namespace["t6b21_model"]
        pd.testing.assert_frame_equal(stored_model.panel, fresh_model.panel)
        self.assertEqual(stored_model.manifest, fresh_model.manifest)
        pd.testing.assert_frame_equal(stored_model.mase_reference, fresh_model.mase_reference)

        after_hashes = {path: hashlib.sha256(path.read_bytes()).hexdigest() for path in source_files}
        self.assertEqual(after_hashes, before_hashes)

    def test_persisted_model_id_normalization_rejects_alias_collisions_and_extra_ids(self):
        from abacus_core import inference as inf
        from abacus_core.model.artefacts import read_benchmark_freeze, read_panel, write_panel

        cases = (
            ("collision_matched_rw", (*ALL_MODELS, "matched_random_walk"), "test", r"collid.*matched_rw.*matched_random_walk"),
            ("collision_bridge", (*ALL_MODELS, "bridge"), "test", r"collid.*bridge_regression.*bridge"),
            ("collision_sarima", (*ALL_MODELS, "sarima"), "test", r"collid.*sarima_univariate.*sarima"),
            ("collision_xgboost", (*ALL_MODELS, "xgboost"), "validation", r"collid.*xgboost_full_pool.*xgboost"),
            ("extra_dispatch_id", (*ALL_MODELS, "uc_sv"), "test", r"unexpected model_id.*uc_sv"),
            ("extra_unknown_persisted", (*ALL_MODELS, "custom_bench"), "validation", r"unexpected model_id.*custom_bench"),
            ("extra_unknown_catalogue", (*inf.mandatory_benchmarks(), "custom_bench"), "test", r"unexpected model_id.*custom_bench"),
        )
        for label, model_ids, period, pattern in cases:
            with self.subTest(case=label), tempfile.TemporaryDirectory() as run_dir, tempfile.TemporaryDirectory() as bench_dir:
                run_root, bench_root = Path(run_dir), Path(bench_dir)
                _, folds, trim = self._write_period_panels(
                    model_root=run_root,
                    bench_root=bench_root,
                    period=period,
                    bench_model_ids=model_ids,
                    write_model=True,
                    write_bench=True,
                    write_bench_freeze=(period == "test"),
                )
                with (
                    mock.patch("abacus_core.inference.compare_panels", reached),
                    self.assertRaisesRegex(ValueError, pattern),
                ):
                    self._run_inference(run_root=run_root, bench_root=bench_root, period=period, folds=folds, trim=trim)

        # Cross-horizon collision: h=1 carries catalogue "sarima" while h=6 carries persisted "sarima_univariate".
        with self.subTest(case="cross_horizon_collision"), tempfile.TemporaryDirectory() as run_dir, tempfile.TemporaryDirectory() as bench_dir:
            run_root, bench_root = Path(run_dir), Path(bench_dir)
            _, folds, trim = self._write_period_panels(
                model_root=run_root,
                bench_root=bench_root,
                period="test",
                bench_model_ids=ALL_MODELS,
                write_model=True,
                write_bench=True,
                write_bench_freeze=True,
            )
            freeze_digest = read_benchmark_freeze(bench_root).digest
            stored = read_panel(bench_root / "panels" / "benchmarks-test", freeze_digest=freeze_digest)
            extra_row = stored.panel.loc[stored.panel["model_id"] == SARIMA_ID].iloc[[0]].copy()
            extra_row["model_id"] = "sarima"
            extra_row["config_id"] = "sarima"
            extra_row["h"] = 1
            extra_row["scored"] = False
            combined = pd.concat([stored.panel, extra_row], ignore_index=True)
            ref = pd.concat([stored.mase_reference, pd.DataFrame({"fold_id": [0], "h": [1], "scale": [1.0]})], ignore_index=True)
            shutil.rmtree(bench_root / "panels" / "benchmarks-test")
            write_panel(
                combined, ref, bench_root, name="benchmarks-test", period="test",
                code_commit=self.COMMIT, freeze_digest=freeze_digest,
            )
            with (
                mock.patch("abacus_core.inference.compare_panels", reached),
                self.assertRaisesRegex(ValueError, r"collid.*sarima_univariate.*sarima"),
            ):
                self._run_inference(run_root=run_root, bench_root=bench_root, period="test", folds=folds, trim=trim)

    def test_persisted_model_ids_preserve_selected_winner_guard_for_scored_and_unscored_rows(self):
        from abacus_core import inference as inf

        # Scored sarima_univariate at h=6 with ("sarima", 6) not_evaluated is refused before comparison.
        with self.subTest(scored=True), tempfile.TemporaryDirectory() as run_dir, tempfile.TemporaryDirectory() as bench_dir:
            run_root, bench_root = Path(run_dir), Path(bench_dir)
            _, folds, trim = self._write_period_panels(
                model_root=run_root, bench_root=run_root, period="test",
                write_model=True, write_bench=False, write_bench_freeze=False,
            )
            self._write_period_panels(
                model_root=bench_root, bench_root=bench_root, period="test",
                bench_families=("bridge", "xgboost"),
                bench_model_ids=ALL_MODELS,
                write_model=False, write_bench=True, write_bench_freeze=True,
            )
            agreeing_benchmarks = tuning_freeze_for_root(bench_root, freeze_digest=self.MODEL_FREEZE).benchmarks
            with (
                mock.patch("abacus_core.inference.compare_panels", reached),
                self.assertRaisesRegex(RecordedBenchmarkError, r"sarima_univariate.*sarima.*6.*not_evaluated"),
            ):
                self._run_inference(
                    run_root=run_root, bench_root=bench_root, period="test",
                    folds=folds, trim=trim, tuning_benchmarks=agreeing_benchmarks,
                )

        # Unscored sarima_univariate at h=6 with ("sarima", 6) not_evaluated passes guard and normalizes for comparison.
        with self.subTest(scored=False), tempfile.TemporaryDirectory() as run_dir, tempfile.TemporaryDirectory() as bench_dir:
            run_root, bench_root = Path(run_dir), Path(bench_dir)
            _, folds, trim = self._write_period_panels(
                model_root=run_root, bench_root=run_root, period="test",
                write_model=True, write_bench=False, write_bench_freeze=False,
            )
            digests, _, _ = self._write_period_panels(
                model_root=bench_root, bench_root=bench_root, period="test",
                bench_families=("bridge", "xgboost"),
                bench_model_ids=ALL_MODELS,
                unscored_bench_models=(SARIMA_ID,),
                write_model=False, write_bench=True, write_bench_freeze=True,
            )
            agreeing_benchmarks = tuning_freeze_for_root(bench_root, freeze_digest=self.MODEL_FREEZE).benchmarks
            namespace, _ = self._run_inference(
                run_root=run_root, bench_root=bench_root, period="test",
                folds=folds, trim=trim, tuning_benchmarks=agreeing_benchmarks,
            )
            report = namespace["t6b21_reports"][6]
            self.assertEqual([pair.benchmark_id for pair in report.pairs], list(inf.mandatory_benchmarks()))
            self.assertEqual(dict(report.provenance)["benchmark_panel_digest"], digests["benchmark_panel_digest"])
            self.assertEqual(set(namespace["t6b21_benchmark"].panel["model_id"]), set(ALL_MODELS))


class FreezeInputsRootRoutingCellTests(unittest.TestCase):
    """6a.EXE-freeze-inputs reads ``benchmarks/freeze.json`` from ``T5_BENCH_ROOT`` and writes outputs under ``ABACUS_6A_ROOT``."""

    MASE_DIGEST = "e" * 64

    def _write_freeze(self, root, *, candidate_id, config_hash, pooled_mse=0.5):
        from abacus_core.benchmarks.tuning import FrozenConfig
        from abacus_core.model.artefacts import write_benchmark_freeze

        write_benchmark_freeze(
            root,
            [FrozenConfig(family, h, candidate_id, config_hash, pooled_mse)
             for family in ("bridge", "sarima", "xgboost") for h in (1, 3, 6, 12)],
        )

    def _run_freeze_inputs(self, *, run_root, bench_root):
        namespace = {"T5_BENCH_ROOT": None if bench_root is None else str(bench_root)}
        env = {
            "ABACUS_6A_WRITE_FREEZE_INPUTS": "1",
            "ABACUS_6A_ROOT": str(run_root),
            "ABACUS_6A_MASE_DIGEST": self.MASE_DIGEST,
        }
        with mock.patch.dict(os.environ, env, clear=True):
            return run(FREEZE_INPUTS, namespace)

    def test_distinct_roots_reads_benchmark_freeze_from_recorded_root_and_writes_inputs_under_run_root(self):
        with tempfile.TemporaryDirectory() as run_dir, tempfile.TemporaryDirectory() as bench_dir:
            run_root, bench_root = Path(run_dir), Path(bench_dir)
            self._write_freeze(bench_root, candidate_id="B_REC", config_hash="1" * 64)
            self.assertFalse((run_root / "benchmarks" / "freeze.json").exists())

            printed = self._run_freeze_inputs(run_root=run_root, bench_root=bench_root)

            self.assertIn(str(run_root / "freeze-inputs"), printed)
            self.assertFalse((bench_root / "freeze-inputs").exists())
            mase = json.loads((run_root / "freeze-inputs" / "mase-reference.json").read_text())
            self.assertEqual(mase["digest"], self.MASE_DIGEST)
            status = json.loads((run_root / "freeze-inputs" / "benchmark-status.json").read_text())
            self.assertEqual(len(status), 12)
            self.assertTrue(all(row["candidate_id"] == "B_REC" for row in status))
            self.assertTrue(all(row["results_digest"] == "1" * 64 for row in status))

    def test_both_roots_populated_picks_recorded_freeze_when_set_and_run_root_when_unset(self):
        with tempfile.TemporaryDirectory() as run_dir, tempfile.TemporaryDirectory() as bench_dir:
            run_root, bench_root = Path(run_dir), Path(bench_dir)
            self._write_freeze(run_root, candidate_id="B_RUN", config_hash="2" * 64, pooled_mse=0.4)
            self._write_freeze(bench_root, candidate_id="B_REC", config_hash="1" * 64, pooled_mse=0.8)

            self._run_freeze_inputs(run_root=run_root, bench_root=bench_root)
            self.assertFalse((bench_root / "freeze-inputs").exists())
            recorded_status = json.loads((run_root / "freeze-inputs" / "benchmark-status.json").read_text())
            self.assertTrue(all(row["candidate_id"] == "B_REC" for row in recorded_status))
            self.assertTrue(all(row["results_digest"] == "1" * 64 for row in recorded_status))

            self._run_freeze_inputs(run_root=run_root, bench_root=None)
            default_status = json.loads((run_root / "freeze-inputs" / "benchmark-status.json").read_text())
            self.assertTrue(all(row["candidate_id"] == "B_RUN" for row in default_status))
            self.assertTrue(all(row["results_digest"] == "2" * 64 for row in default_status))

    def test_missing_recorded_benchmark_freeze_fails_without_falling_back_to_run_root(self):
        with tempfile.TemporaryDirectory() as run_dir, tempfile.TemporaryDirectory() as bench_dir:
            run_root, bench_root = Path(run_dir), Path(bench_dir)
            self._write_freeze(run_root, candidate_id="B_RUN", config_hash="2" * 64)
            with self.assertRaises(FileNotFoundError) as raised:
                self._run_freeze_inputs(run_root=run_root, bench_root=bench_root)
            self.assertIn(str(bench_root), str(raised.exception))


if __name__ == "__main__":
    unittest.main()
