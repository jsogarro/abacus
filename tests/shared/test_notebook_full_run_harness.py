"""Fast unit tests for the heavy full-notebook harness, guards, and provenance checks."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import tempfile
import textwrap
from types import ModuleType
import unittest
from pathlib import Path
from unittest import mock

import pandas as pd

from abacus_core.model.artefacts import BENCHMARK_FREEZE, PANEL, PANEL_COLUMNS, PANEL_MANIFEST, read_panel, write_panel
from abacus_core.recorded_benchmarks import RecordedBenchmarkError, load_recorded_benchmarks

ROOT = Path(__file__).resolve().parents[2]


def _load_heavy_notebook_module() -> ModuleType:
    module_path = ROOT / "tests" / "heavy" / "test_notebook_full_run.py"
    spec = importlib.util.spec_from_file_location("_abacus_heavy_notebook_full_run", module_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load spec for {module_path}")
    module = importlib.util.module_from_spec(spec)
    saved_sys_path = sys.path[:]
    had_starter = "test_starter_notebook" in sys.modules
    try:
        spec.loader.exec_module(module)
    finally:
        sys.path[:] = saved_sys_path
        if not had_starter:
            sys.modules.pop("test_starter_notebook", None)
    return module


heavy_notebook = _load_heavy_notebook_module()


def _write_minimal_fresh_root(root: Path, *, include_test_panel: bool = False,
                              bad_fallback_period: bool = False, duplicate_fallback: bool = False) -> None:
    benchmarks = root / "benchmarks"
    benchmarks.mkdir(parents=True)
    freeze_records = [
        {"candidate_id": "B1", "config_hash": "a" * 64, "family": family, "h": h, "pooled_mse": 1.0}
        for family in ("bridge", "sarima", "xgboost")
        for h in (1, 3, 6, 12)
    ]
    (root / BENCHMARK_FREEZE).write_text(json.dumps(freeze_records, sort_keys=True) + "\n", encoding="utf-8")
    models = sorted(heavy_notebook.EXPECTED_BENCHMARK_MODELS)
    rows = [
        {"model_id": model, "case": "cpi_only", "arm": "arm1", "config_id": model, "fold_id": 0, "h": 1,
         "origin": pd.Timestamp("2005-01-31"), "target_value": 1.5, "forecast": 1.25, "scored": True}
        for model in models
    ]
    panel = pd.DataFrame(rows, columns=PANEL_COLUMNS)
    mase = pd.DataFrame({"fold_id": [0], "h": [1], "scale": [0.8]})
    write_panel(panel, mase, root, name="benchmarks-validation", period="validation",
                code_commit="0" * 40, freeze_digest=None)
    if include_test_panel:
        write_panel(panel, mase, root, name="benchmarks-test", period="test",
                    code_commit="0" * 40, freeze_digest=heavy_notebook.RECORDED_FREEZE_DIGEST)
    for name in ("a14-validation", "a14-headline-validation", "a14-coverage-validation", "paired-loss-validation"):
        (benchmarks / f"{name}.csv").write_text("fold_id,h\n0,1\n", encoding="utf-8")
    fallback_rows = [{"period": "test" if bad_fallback_period else "validation", "h": 1, "candidate_id": "S1", "fold_id": 0}]
    if duplicate_fallback:
        fallback_rows.append(dict(fallback_rows[0]))
    pd.DataFrame(fallback_rows, columns=["period", "h", "candidate_id", "fold_id"]).to_csv(
        benchmarks / "sarima-fallbacks.csv", index=False
    )


def _recorded_stdout(recorded_root: Path, *, phase3_bundle: Path | None = None) -> str:
    panel_digest = heavy_notebook.RECORDED_VALIDATION_DIGESTS["panel_digest"]
    phase3_lines = (
        [
            f"phase3_bundle_edges_digest {heavy_notebook.PINNED_EDGES_DIGEST}",
            "t341_determinism_skipped: the build was loaded; `python -m abacus_core.phase3_build check`",
        ]
        if phase3_bundle is not None
        else ["t341_determinism_ok"]
    )
    return "\n".join([
        "Rows: 432",
        "Columns: 464",
        "Source level channels: 33",
        "master_features_source-preview-v5-monthly-native-level-v1.csv",
        *phase3_lines,
        "parity against FINAL_EDGES holds",
        f"5-bench: benchmark panels read from {recorded_root}",
        f"  validation: panel_digest {panel_digest} freeze_digest None",
        f"5.1.3 gasoline-oil bridge: not fitted; the recorded panel at {recorded_root} is read in 6a.2.4",
        f"5.1.1-run SARIMA: not fitted; the recorded panel at {recorded_root} is read in 6a.2.4",
        f"5.2.1-run XGBoost: not fitted; the recorded panel at {recorded_root} is read in 6a.2.4",
        f"5-summary: skipped; the recorded panel at {recorded_root} holds no per-fold fit summaries, and 6a.2.4 compares the models from its rows",
        "6a.2.4: matched_rw, atkeson_ohanian and seasonal_naive equal the recorded panel's rows within 1e-12",
        "6a.2.4 validation headline (each model on the origins it scored):",
        "6a.2.4 validation coverage per model (no model drops a fold for another):",
        "6a.2.4 validation like-for-like: common scoreable (fold_id, h, origin) rows: 456",
        "6a.2.4 test: not scored; the test period needs ABACUS_6A_FULL=1 and a verified freeze",
        "6a.2.4 paired-loss panel (validation): (456, 9)",
        f"6a.2.4-persist: skipped; the benchmark panels, tables and selection trace are the recorded run's, at {recorded_root}",
        "6b.2.1 smoke: synthetic battery over all four horizons; not an empirical result",
    ]) + "\n"


class FullRunEnvironmentAndRootTests(unittest.TestCase):
    def test_resolve_recorded_bench_root_defaults_and_rejects_blank(self):
        self.assertEqual(heavy_notebook.resolve_recorded_bench_root({}), heavy_notebook.RECORDED_BENCH_ROOT)
        custom = Path("/work/verification/6a-arm1-oos/root")
        self.assertEqual(heavy_notebook.resolve_recorded_bench_root({"ABACUS_BENCH_ROOT": str(custom)}), custom)
        for bad in ("", "   "):
            with self.subTest(bad=bad), self.assertRaises(AssertionError):
                heavy_notebook.resolve_recorded_bench_root({"ABACUS_BENCH_ROOT": bad})

    def test_resolve_phase3_bundle_optional_and_rejects_blank(self):
        self.assertIsNone(heavy_notebook.resolve_phase3_bundle({}))
        store = Path("/work/scratch/abacus-phase3-store")
        self.assertEqual(heavy_notebook.resolve_phase3_bundle({"ABACUS_PHASE3_BUNDLE": str(store)}), store)
        for bad in ("", "   "):
            with self.subTest(bad=bad), self.assertRaises(AssertionError):
                heavy_notebook.resolve_phase3_bundle({"ABACUS_PHASE3_BUNDLE": bad})

    def test_build_notebook_environment_sets_or_strips_replay_switches(self):
        root = Path("/work/scratch/run")
        bundle = Path("/work/scratch/bundle")
        phase3 = Path("/work/scratch/phase3")
        recorded = heavy_notebook.build_notebook_environment(
            root, bundle, bench_root=heavy_notebook.RECORDED_BENCH_ROOT, phase3_bundle=phase3,
            base_env={"PATH": "/usr/bin"},
        )
        self.assertEqual(recorded["ABACUS_BENCH_ROOT"], str(heavy_notebook.RECORDED_BENCH_ROOT))
        self.assertEqual(recorded["ABACUS_PHASE3_BUNDLE"], str(phase3))
        self.assertEqual(recorded["ABACUS_GRAPH_WORKERS"], "2")
        self.assertEqual(recorded["ABACUS_6A_ROOT"], str(root))
        self.assertEqual(recorded["ABACUS_6A_BUNDLE"], str(bundle))
        self.assertEqual(recorded["ABACUS_6A_COMMIT"], "0" * 40)
        self.assertEqual(recorded["ABACUS_CODE_COMMIT"], "0" * 40)

        fresh = heavy_notebook.build_notebook_environment(
            root, bundle, bench_root=None, phase3_bundle=None,
            base_env={"PATH": "/usr/bin", "ABACUS_BENCH_ROOT": "/old/bench", "ABACUS_PHASE3_BUNDLE": "/old/p3"},
        )
        self.assertNotIn("ABACUS_BENCH_ROOT", fresh)
        self.assertNotIn("ABACUS_PHASE3_BUNDLE", fresh)
        self.assertEqual(fresh["ABACUS_GRAPH_WORKERS"], "2")

    def test_resolve_and_env_normalize_relative_replay_overrides_to_absolute(self):
        original_cwd = Path.cwd()
        self.addCleanup(os.chdir, original_cwd)
        os.chdir(ROOT)
        rel_bench = "verification/6a-arm1-oos/root"
        rel_phase3 = "scratch/../scratch/abacus-phase3-store"

        resolved_bench = heavy_notebook.resolve_recorded_bench_root({"ABACUS_BENCH_ROOT": rel_bench})
        resolved_phase3 = heavy_notebook.resolve_phase3_bundle({"ABACUS_PHASE3_BUNDLE": rel_phase3})
        self.assertTrue(resolved_bench.is_absolute())
        self.assertEqual(resolved_bench, heavy_notebook.RECORDED_BENCH_ROOT)
        assert resolved_phase3 is not None
        self.assertTrue(resolved_phase3.is_absolute())
        self.assertEqual(resolved_phase3, (ROOT / "scratch/abacus-phase3-store").resolve())

        env = heavy_notebook.build_notebook_environment(
            Path("/work/scratch/run"),
            Path("/work/scratch/bundle"),
            bench_root=Path(rel_bench),
            phase3_bundle=Path(rel_phase3),
            base_env={"PATH": "/usr/bin"},
        )
        self.assertTrue(Path(env["ABACUS_BENCH_ROOT"]).is_absolute())
        self.assertEqual(Path(env["ABACUS_BENCH_ROOT"]), heavy_notebook.RECORDED_BENCH_ROOT)
        self.assertTrue(Path(env["ABACUS_PHASE3_BUNDLE"]).is_absolute())
        self.assertEqual(Path(env["ABACUS_PHASE3_BUNDLE"]), (ROOT / "scratch/abacus-phase3-store").resolve())

    def test_relative_overrides_remain_readable_from_different_child_cwd(self):
        original_cwd = Path.cwd()
        self.addCleanup(os.chdir, original_cwd)
        with tempfile.TemporaryDirectory() as parent_tmp, tempfile.TemporaryDirectory() as child_tmp:
            parent_dir = Path(parent_tmp)
            bench_copy = parent_dir / "rel" / "bench"
            shutil.copytree(heavy_notebook.RECORDED_BENCH_ROOT / "benchmarks", bench_copy / "benchmarks")
            shutil.copytree(
                heavy_notebook.RECORDED_BENCH_ROOT / "panels" / "benchmarks-validation",
                bench_copy / "panels" / "benchmarks-validation",
            )
            phase3_dir = parent_dir / "rel" / "phase3"
            phase3_dir.mkdir(parents=True)
            (phase3_dir / "sentinel.txt").write_text("ok\n", encoding="utf-8")

            os.chdir(parent_dir)
            bench_root = heavy_notebook.resolve_recorded_bench_root({"ABACUS_BENCH_ROOT": "rel/bench"})
            phase3_bundle = heavy_notebook.resolve_phase3_bundle({"ABACUS_PHASE3_BUNDLE": "rel/phase3"})
            heavy_notebook.NotebookFullRunTest().check_recorded_benchmark_provenance(bench_root)

            env = heavy_notebook.build_notebook_environment(
                Path(child_tmp) / "run",
                Path(child_tmp) / "bundle",
                bench_root=bench_root,
                phase3_bundle=phase3_bundle,
            )
            probe = textwrap.dedent("""\
                import os
                from pathlib import Path
                from abacus_core.model.artefacts import read_benchmark_freeze
                from abacus_core.recorded_benchmarks import load_recorded_benchmarks

                bench = Path(os.environ["ABACUS_BENCH_ROOT"])
                phase3 = Path(os.environ["ABACUS_PHASE3_BUNDLE"])
                assert bench.is_absolute(), f"not absolute: {bench}"
                assert phase3.is_absolute(), f"not absolute: {phase3}"
                assert (phase3 / "sentinel.txt").read_text(encoding="utf-8") == "ok\\n"
                freeze = read_benchmark_freeze(bench)
                recorded = load_recorded_benchmarks(bench, freeze_digest=freeze.digest, periods=("validation",))
                assert len(recorded.panel) == 2736
            """)
            result = subprocess.run(
                [sys.executable, "-I", "-B", "-c", probe],
                check=False,
                cwd=child_tmp,
                env=env,
                capture_output=True,
                text=True,
            )
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_run_notebook_export_resolves_relative_paths_before_subprocess_and_output_checks(self):
        original_cwd = Path.cwd()
        self.addCleanup(os.chdir, original_cwd)
        os.chdir(ROOT)
        rel_bench = Path("verification/6a-arm1-oos/root")
        rel_phase3 = Path("scratch/phase3-store")
        expected_bench = rel_bench.resolve()
        expected_phase3 = rel_phase3.resolve()
        harness = heavy_notebook.NotebookFullRunTest()

        def fake_run(cmd, *, check, cwd, env, capture_output, text):
            self.assertFalse(check)
            self.assertTrue(capture_output)
            self.assertTrue(text)
            self.assertEqual(Path(env["ABACUS_BENCH_ROOT"]), expected_bench)
            self.assertEqual(Path(env["ABACUS_PHASE3_BUNDLE"]), expected_phase3)
            self.assertTrue(Path(env["ABACUS_BENCH_ROOT"]).is_absolute())
            self.assertTrue(Path(env["ABACUS_PHASE3_BUNDLE"]).is_absolute())
            self.assertNotEqual(Path(cwd).resolve(), ROOT)
            Path(env["ABACUS_6A_ROOT"]).mkdir(parents=True, exist_ok=True)
            stdout = _recorded_stdout(Path(env["ABACUS_BENCH_ROOT"]), phase3_bundle=Path(env["ABACUS_PHASE3_BUNDLE"]))
            return subprocess.CompletedProcess(cmd, 0, stdout=stdout, stderr="")

        with (
            mock.patch.object(harness, "check_phase3_bundle_provenance") as check_p3,
            mock.patch.object(harness, "check_bundle_is_one_run_validation_accepts"),
            mock.patch.object(heavy_notebook.subprocess, "run", side_effect=fake_run) as run_mock,
        ):
            harness._run_notebook_export(
                bench_root=rel_bench,
                phase3_bundle=rel_phase3,
                forbid_benchmark_fits=True,
            )
        check_p3.assert_called_once_with(expected_phase3)
        run_mock.assert_called_once()


class FitGuardTests(unittest.TestCase):
    def _run_guarded(self, body: str, *, forbid_benchmark_fits: bool = True) -> subprocess.CompletedProcess[str]:
        with tempfile.TemporaryDirectory() as directory:
            script = Path(directory) / "probe.py"
            script.write_text(textwrap.dedent(body), encoding="utf-8")
            runner = heavy_notebook.build_runner_script(forbid_benchmark_fits=forbid_benchmark_fits)
            return subprocess.run(
                [sys.executable, "-I", "-B", "-c", runner, str(script)],
                check=False, cwd=directory, capture_output=True, text=True,
            )

    def test_fit_guard_does_not_eagerly_import_benchmarks_and_allows_model_ids(self):
        result = self._run_guarded("""\
            import sys
            assert "xgboost" not in sys.modules
            assert "abacus_core.benchmarks.xgboost_baseline" not in sys.modules
            from abacus_core.benchmarks.sarima_baseline import SARIMABenchmark
            from abacus_core.benchmarks.xgboost_baseline import FullPoolXGBoostBenchmark
            from abacus_core.model.artefacts import read_benchmark_freeze, read_panel
            assert SARIMABenchmark.MODEL_ID == "sarima_univariate"
            assert FullPoolXGBoostBenchmark.MODEL_ID == "xgboost_full_pool"
            assert callable(read_benchmark_freeze) and callable(read_panel)
        """)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_fit_guard_blocks_every_benchmark_fit_and_persist_even_inside_except_exception(self):
        cases = (
            ("bridge_benchmark", "from abacus_core.benchmarks.bridge_baseline import bridge_benchmark; bridge_benchmark()"),
            ("sarima_adapter", "from abacus_core.tuning.benchmarks import sarima_adapter; sarima_adapter()"),
            ("fit_with_ladder", "from abacus_core.benchmarks.sarima_baseline import fit_with_ladder; fit_with_ladder()"),
            ("select_order_by_aicc", "from abacus_core.benchmarks.sarima_baseline import select_order_by_aicc; select_order_by_aicc()"),
            ("SARIMABenchmark.fit", "from abacus_core.benchmarks.sarima_baseline import SARIMABenchmark; SARIMABenchmark.fit()"),
            ("FullPoolXGBoostBenchmark.fit", "from abacus_core.benchmarks.xgboost_baseline import FullPoolXGBoostBenchmark; FullPoolXGBoostBenchmark.fit()"),
            ("select_candidate", "from abacus_core.benchmarks.tuning import select_candidate; select_candidate()"),
            ("persist_benchmark_freeze", "from abacus_core.model.artefacts import persist_benchmark_freeze; persist_benchmark_freeze()"),
            ("write_benchmark_panel", "from abacus_core.model.artefacts import write_benchmark_panel; write_benchmark_panel()"),
        )
        for label, call in cases:
            with self.subTest(call=label):
                result = self._run_guarded(f"""\
                    try:
                        {call}
                    except Exception:
                        pass
                """)
                self.assertNotEqual(result.returncode, 0, f"{label} was not blocked")
                self.assertIn("_ForbiddenBenchmarkFit", result.stderr)

    def test_import_guard_remains_active_with_fit_guard(self):
        result = self._run_guarded("import abacus_core.materialize\n")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("must only read its materialized CSV", result.stderr)


class ProvenanceAndOutputCheckTests(unittest.TestCase):
    def setUp(self):
        self.harness = heavy_notebook.NotebookFullRunTest()

    def test_committed_recorded_root_passes_provenance_check(self):
        self.harness.check_recorded_benchmark_provenance(heavy_notebook.RECORDED_BENCH_ROOT)

    def test_tampered_freeze_or_panel_fails_provenance_check(self):
        with tempfile.TemporaryDirectory() as tmp:
            copy = Path(tmp) / "root"
            shutil.copytree(heavy_notebook.RECORDED_BENCH_ROOT / "benchmarks", copy / "benchmarks")
            shutil.copytree(heavy_notebook.RECORDED_BENCH_ROOT / "panels" / "benchmarks-validation",
                            copy / "panels" / "benchmarks-validation")
            self.harness.check_recorded_benchmark_provenance(copy)

            # Mutating panel.csv must fail.
            panel_path = copy / "panels" / "benchmarks-validation" / PANEL
            original_panel = panel_path.read_bytes()
            panel_path.write_bytes(original_panel.replace(b"0.", b"1.", 1))
            with self.assertRaises((AssertionError, RecordedBenchmarkError)):
                self.harness.check_recorded_benchmark_provenance(copy)
            panel_path.write_bytes(original_panel)

            # Mutating panel_manifest.json bytes (even formatting) must fail independent manifest SHA pin.
            manifest_path = copy / "panels" / "benchmarks-validation" / PANEL_MANIFEST
            original_manifest = manifest_path.read_bytes()
            manifest_path.write_bytes(original_manifest + b"\n")
            with self.assertRaises(AssertionError):
                self.harness.check_recorded_benchmark_provenance(copy)
            manifest_path.write_bytes(original_manifest)

            # Mutating freeze.json must fail.
            freeze_path = copy / BENCHMARK_FREEZE
            records = json.loads(freeze_path.read_text(encoding="utf-8"))
            records[0]["pooled_mse"] += 1.0
            freeze_path.write_text(json.dumps(records, sort_keys=True) + "\n", encoding="utf-8")
            with self.assertRaises(AssertionError):
                self.harness.check_recorded_benchmark_provenance(copy)

    def test_re_sealed_panel_with_wrong_digest_fails_provenance_check(self):
        with tempfile.TemporaryDirectory() as tmp:
            copy = Path(tmp) / "root"
            shutil.copytree(heavy_notebook.RECORDED_BENCH_ROOT / "benchmarks", copy / "benchmarks")
            panel_dir = copy / "panels" / "benchmarks-validation"
            shutil.copytree(
                heavy_notebook.RECORDED_BENCH_ROOT / "panels" / "benchmarks-validation",
                panel_dir,
            )

            # Preserve the committed benchmarks/freeze.json bytes so the freeze check passes.
            self.assertEqual(
                hashlib.sha256((copy / BENCHMARK_FREEZE).read_bytes()).hexdigest(),
                heavy_notebook.RECORDED_FREEZE_DIGEST,
            )

            original = read_panel(panel_dir, freeze_digest=None)
            mutated_panel = original.panel.copy()
            mutated_panel.loc[0, "forecast"] = float(mutated_panel.loc[0, "forecast"]) + 1.0
            shutil.rmtree(panel_dir)
            write_panel(
                mutated_panel,
                original.mase_reference,
                copy,
                name="benchmarks-validation",
                period="validation",
                code_commit=str(original.manifest["code_commit"]),
                freeze_digest=None,
            )

            # Ordinary readers accept the re-sealed panel because freeze, targets, mask, and MASE match.
            re_sealed = read_panel(panel_dir, freeze_digest=None)
            self.assertNotEqual(float(re_sealed.panel.loc[0, "forecast"]), float(original.panel.loc[0, "forecast"]))
            self.assertNotEqual(
                re_sealed.manifest["panel_digest"], heavy_notebook.RECORDED_VALIDATION_PANEL_SHA256
            )
            for key in ("code_commit", "freeze_digest", "mase_reference_digest", "mask_digest", "target_digest"):
                self.assertEqual(re_sealed.manifest[key], heavy_notebook.RECORDED_VALIDATION_DIGESTS[key], key)

            recorded = load_recorded_benchmarks(
                copy,
                freeze_digest=heavy_notebook.RECORDED_FREEZE_DIGEST,
                periods=("validation",),
                target_digest=heavy_notebook.RECORDED_VALIDATION_DIGESTS["target_digest"],
            )
            self.assertEqual(len(recorded.panel), heavy_notebook.RECORDED_VALIDATION_ROWS)
            self.assertEqual(recorded.digests["validation"]["panel_digest"], re_sealed.manifest["panel_digest"])

            # Independent provenance check rejects the re-sealed panel after the freeze check passes.
            re_sealed_manifest_sha = hashlib.sha256((panel_dir / PANEL_MANIFEST).read_bytes()).hexdigest()
            with self.assertRaises(AssertionError) as manifest_err:
                self.harness.check_recorded_benchmark_provenance(copy)
            self.assertNotIn(heavy_notebook.RECORDED_FREEZE_DIGEST, str(manifest_err.exception))
            self.assertIn(re_sealed_manifest_sha, str(manifest_err.exception))
            self.assertIn(heavy_notebook.RECORDED_VALIDATION_MANIFEST_SHA256, str(manifest_err.exception))

            # Even if the manifest byte pin matched, the independent panel_digest pin still rejects it.
            with (
                mock.patch.object(heavy_notebook, "RECORDED_VALIDATION_MANIFEST_SHA256", re_sealed_manifest_sha),
                self.assertRaises(AssertionError) as panel_err,
            ):
                self.harness.check_recorded_benchmark_provenance(copy)
            self.assertIn(str(re_sealed.manifest["panel_digest"]), str(panel_err.exception))
            self.assertIn(heavy_notebook.RECORDED_VALIDATION_PANEL_SHA256, str(panel_err.exception))

    def test_recorded_outputs_accept_valid_run_and_reject_fresh_fits_or_root_writes(self):
        recorded_root = heavy_notebook.RECORDED_BENCH_ROOT
        good_stdout = _recorded_stdout(recorded_root)
        with tempfile.TemporaryDirectory() as tmp:
            empty_root = Path(tmp) / "run"
            empty_root.mkdir()
            self.harness.check_recorded_run_outputs(good_stdout, empty_root, recorded_root)

            phase3_path = Path(tmp) / "phase3"
            good_phase3_stdout = _recorded_stdout(recorded_root, phase3_bundle=phase3_path)
            self.harness.check_recorded_run_outputs(
                good_phase3_stdout, empty_root, recorded_root, phase3_bundle=phase3_path
            )
            with self.assertRaises(AssertionError):
                self.harness.check_recorded_run_outputs(
                    good_stdout, empty_root, recorded_root, phase3_bundle=phase3_path
                )

            # Any fresh-fit marker in stdout must fail.
            for forbidden in (
                "Gasoline-oil bridge: per-horizon tuned selection",
                "sarima candidate S1 (validation):",
                "xgb lag coverage, 1 lags per node:",
                "t5_comparison complete: 152",
                "6a.2.4: benchmark panels, A-14 tables",
            ):
                with self.subTest(forbidden=forbidden), self.assertRaises(AssertionError):
                    self.harness.check_recorded_run_outputs(good_stdout + forbidden + "\n", empty_root, recorded_root)

            # Missing any required recorded marker must fail.
            without_audit = good_stdout.replace(
                "6a.2.4: matched_rw, atkeson_ohanian and seasonal_naive equal the recorded panel's rows within 1e-12\n", ""
            )
            with self.assertRaises(AssertionError):
                self.harness.check_recorded_run_outputs(without_audit, empty_root, recorded_root)

            # Writing anything under the fresh 6a root must fail.
            (empty_root / "benchmarks").mkdir()
            with self.assertRaises(AssertionError):
                self.harness.check_recorded_run_outputs(good_stdout, empty_root, recorded_root)

    def test_fresh_benchmark_record_check_still_enforces_fresh_root_invariants(self):
        with tempfile.TemporaryDirectory() as tmp:
            valid = Path(tmp) / "valid"
            _write_minimal_fresh_root(valid)
            self.harness.check_benchmark_record(valid)

            with_test = Path(tmp) / "with_test"
            _write_minimal_fresh_root(with_test, include_test_panel=True)
            with self.assertRaises(AssertionError):
                self.harness.check_benchmark_record(with_test)

            bad_period = Path(tmp) / "bad_period"
            _write_minimal_fresh_root(bad_period, bad_fallback_period=True)
            with self.assertRaises(AssertionError):
                self.harness.check_benchmark_record(bad_period)

            dup_fb = Path(tmp) / "dup_fb"
            _write_minimal_fresh_root(dup_fb, duplicate_fallback=True)
            with self.assertRaises(AssertionError):
                self.harness.check_benchmark_record(dup_fb)


class ImportHygieneTests(unittest.TestCase):
    def test_importing_harness_preserves_sys_path_and_shared_module_discovery(self):
        shared_dir = ROOT / "tests" / "shared"
        heavy_dir = ROOT / "tests" / "heavy"
        notebook_tests_dir = ROOT / "notebook" / "tests"
        expected_temporal = (shared_dir / "test_temporal.py").resolve()
        probe = textwrap.dedent(f"""\
            from pathlib import Path
            import sys
            import unittest

            shared_dir = Path({str(shared_dir)!r})
            heavy_dir = Path({str(heavy_dir)!r}).resolve()
            notebook_tests_dir = Path({str(notebook_tests_dir)!r}).resolve()
            expected_temporal = Path({str(expected_temporal)!r})

            sys.path.insert(0, str(shared_dir))
            before_path = sys.path[:]

            import test_notebook_full_run_harness  # noqa: F401

            assert sys.path == before_path, f"sys.path mutated: {{sys.path[:4]!r}} vs {{before_path[:4]!r}}"
            resolved_entries = {{Path(entry).resolve() for entry in sys.path if entry}}
            assert heavy_dir not in resolved_entries, f"leaked {{heavy_dir}} into sys.path"
            assert notebook_tests_dir not in resolved_entries, f"leaked {{notebook_tests_dir}} into sys.path"
            assert "test_notebook_full_run" not in sys.modules, "leaked test_notebook_full_run into sys.modules"
            assert "test_starter_notebook" not in sys.modules, "leaked test_starter_notebook into sys.modules"

            loader = unittest.TestLoader()
            suite = loader.discover(str(shared_dir), pattern="test_temporal.py", top_level_dir=str(shared_dir))
            assert not loader.errors, f"discovery errors: {{loader.errors!r}}"
            assert suite.countTestCases() > 0

            actual_temporal = Path(sys.modules["test_temporal"].__file__).resolve()
            assert actual_temporal == expected_temporal, f"imported {{actual_temporal}} instead of {{expected_temporal}}"
        """)
        result = subprocess.run(
            [sys.executable, "-I", "-B", "-c", probe],
            check=False,
            cwd=str(ROOT),
            capture_output=True,
            text=True,
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_loader_restores_sys_path_and_starter_module_on_exec_error(self):
        before_path = sys.path[:]
        had_starter = "test_starter_notebook" in sys.modules
        sentinel_path = "/nonexistent/leaked-path-entry"

        def failing_exec(_module):
            sys.path.insert(0, sentinel_path)
            if not had_starter:
                sys.modules["test_starter_notebook"] = ModuleType("test_starter_notebook")
            raise RuntimeError("boom")

        fake_spec = mock.Mock()
        fake_spec.loader = mock.Mock()
        fake_spec.loader.exec_module.side_effect = failing_exec

        with (
            mock.patch.object(importlib.util, "spec_from_file_location", return_value=fake_spec),
            mock.patch.object(importlib.util, "module_from_spec", return_value=ModuleType("_fake")),
            self.assertRaisesRegex(RuntimeError, "boom"),
        ):
            _load_heavy_notebook_module()

        self.assertEqual(sys.path, before_path)
        self.assertNotIn(sentinel_path, sys.path)
        self.assertEqual("test_starter_notebook" in sys.modules, had_starter)


if __name__ == "__main__":
    unittest.main()
