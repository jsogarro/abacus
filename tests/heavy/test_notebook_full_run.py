"""Execute the whole notebook once, end to end, as the exported script.

This is the heavy tier: it runs nightly, on a manual dispatch, and on a pull request labelled
run-heavy that changes the notebook or anything it reads. The fast checks on the notebook's
loading cells live in notebook/tests/test_starter_notebook.py.

By default this suite runs with the committed, manifest-verified recorded validation benchmark
panel (verification/6a-arm1-oos/root) so expensive SARIMA/XGBoost/bridge refits do not exceed
GitHub Actions' fixed 360-minute job limit, while enforcing independent SHA-256 provenance pins,
inline cheap-benchmark parity, full Phase 3 + PREGATE2 bundle verification, and a runtime guard
that forbids any benchmark fit or persistence call. Pass ``--fresh-benchmarks`` when invoking
this file directly to run the separate fresh-fitting verification path with both replay switches
cleared.
"""

from __future__ import annotations

from collections.abc import Mapping
import hashlib
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
NOTEBOOK = ROOT / "notebook/Abacus_Unified_STGNN_FINAL.ipynb"
RECORDED_BENCH_ROOT = ROOT / "verification" / "6a-arm1-oos" / "root"

# Independent provenance pins for the committed validation benchmark panel (6a Arm 1 OOS run).
# Never derived from the target root at test time, so a tampered or substituted root cannot
# authenticate itself.
RECORDED_FREEZE_DIGEST = "04d35221aac91f2c7295c53b78af24917a3580a56dcbfdb2f43450931f2864fe"
RECORDED_VALIDATION_MANIFEST_SHA256 = "d1d511ee0c6c8a8c013c09fb925089ab88c95a4e534021a1f969b8ae405eeeb4"
RECORDED_VALIDATION_PANEL_SHA256 = "4d5735fdbe92274cd7389ec02f06a1587b11e85d77d365bdac1c5988a3935d9a"
RECORDED_VALIDATION_DIGESTS: dict[str, str | None] = {
    "code_commit": "755d99a55568d2341ec603f2639733807430ec48",
    "freeze_digest": None,
    "mase_reference_digest": "8ecfc4654255e382c19eb9e32970a22894fe84c99c5837a59b757c512413cfdc",
    "mask_digest": "48bbfbaaf6078dcdc923a587944a819267317cd77db28f2b0f08c24d20d801f6",
    "panel_digest": RECORDED_VALIDATION_PANEL_SHA256,
    "target_digest": "a2e3df61dded2485eef2669bbe8929b71ad0d7ec902cb0b03f71f0489fe8bd27",
}
RECORDED_VALIDATION_ROWS = 2736
RECORDED_VALIDATION_ROWS_PER_MODEL = 456
EXPECTED_BENCHMARK_MODELS = frozenset({
    "atkeson_ohanian",
    "bridge_regression",
    "matched_rw",
    "sarima_univariate",
    "seasonal_naive",
    "xgboost_full_pool",
})
PINNED_EDGES_DIGEST = "ad3da7a483c2738af48bbbed962195c94a774434db8116bbf19ac43c7013c353"

sys.path.insert(0, str(ROOT / "notebook/tests"))
from test_starter_notebook import IMPORT_GUARD  # noqa: E402

# Lazy import-hook guard installed only for recorded-panel runs. Patching on first import avoids
# eagerly loading xgboost/OpenMP before Phase 3's single-thread assertion and multiprocessing fork,
# while raising a BaseException subclass so no ``except Exception`` in any cell can swallow a fit.
NO_BENCHMARK_FIT_GUARD = r'''
import builtins as _fit_builtins
import sys as _fit_sys


class _ForbiddenBenchmarkFit(BaseException):
    """Raised when a recorded-panel run tries to fit or persist a benchmark."""


def _forbid_fit(*_args, **_kwargs):
    raise _ForbiddenBenchmarkFit("benchmark fit or persistence reached during recorded-panel run")


_GUARDED_FIT_MODULES = {
    "abacus_core.benchmarks.bridge_baseline": (("bridge_benchmark", None),),
    "abacus_core.benchmarks.sarima_baseline": (
        ("fit_with_ladder", None),
        ("select_order_by_aicc", None),
        ("SARIMABenchmark", "fit"),
    ),
    "abacus_core.benchmarks.xgboost_baseline": (("FullPoolXGBoostBenchmark", "fit"),),
    "abacus_core.benchmarks.tuning": (("select_candidate", None),),
    "abacus_core.tuning.benchmarks": (("sarima_adapter", None),),
    "abacus_core.model.artefacts": (
        ("persist_benchmark_freeze", None),
        ("write_benchmark_panel", None),
    ),
}
_UNPATCHED_FIT_MODULES = set(_GUARDED_FIT_MODULES)
_PREV_IMPORT = _fit_builtins.__import__


def _patch_loaded_fit_modules():
    for _mod_name in list(_UNPATCHED_FIT_MODULES):
        _mod = _fit_sys.modules.get(_mod_name)
        if _mod is None or getattr(getattr(_mod, "__spec__", None), "_initializing", False):
            continue
        _targets = _GUARDED_FIT_MODULES[_mod_name]
        if not all(hasattr(_mod, _owner) for _owner, _ in _targets):
            continue
        _UNPATCHED_FIT_MODULES.discard(_mod_name)
        for _owner, _attr in _targets:
            if _attr is None:
                setattr(_mod, _owner, _forbid_fit)
            else:
                setattr(getattr(_mod, _owner), _attr, classmethod(_forbid_fit))


def _guarded_fit_import(name, globals=None, locals=None, fromlist=(), level=0):
    _result = _PREV_IMPORT(name, globals, locals, fromlist, level)
    if _UNPATCHED_FIT_MODULES:
        _patch_loaded_fit_modules()
    return _result


_fit_builtins.__import__ = _guarded_fit_import
_patch_loaded_fit_modules()
'''

_RUN_PATH = r'''
import runpy
import sys
runpy.run_path(sys.argv[1], run_name="__main__")
'''

RUN_EXPORT = IMPORT_GUARD + _RUN_PATH


def build_runner_script(*, forbid_benchmark_fits: bool) -> str:
    """Return the subprocess launcher with IMPORT_GUARD and optional benchmark-fit trap."""
    if forbid_benchmark_fits:
        return IMPORT_GUARD + NO_BENCHMARK_FIT_GUARD + _RUN_PATH
    return RUN_EXPORT


def resolve_recorded_bench_root(environ: Mapping[str, str]) -> Path:
    """Resolve ``ABACUS_BENCH_ROOT`` (defaulting to the committed root) to an absolute path."""
    raw = environ.get("ABACUS_BENCH_ROOT")
    if raw is None:
        return RECORDED_BENCH_ROOT
    if not raw.strip():
        raise AssertionError("ABACUS_BENCH_ROOT is set but empty")
    return Path(raw).resolve()


def resolve_phase3_bundle(environ: Mapping[str, str]) -> Path | None:
    """Resolve optional ``ABACUS_PHASE3_BUNDLE`` to an absolute path and refuse blank values."""
    raw = environ.get("ABACUS_PHASE3_BUNDLE")
    if raw is None:
        return None
    if not raw.strip():
        raise AssertionError("ABACUS_PHASE3_BUNDLE is set but empty")
    return Path(raw).resolve()


def build_notebook_environment(
    root: Path,
    bundle: Path,
    *,
    bench_root: Path | None,
    phase3_bundle: Path | None = None,
    base_env: Mapping[str, str] | None = None,
) -> dict[str, str]:
    """Build the subprocess environment for either recorded-replay or fresh-fitting execution."""
    inherited = dict(os.environ if base_env is None else base_env)
    inherited.pop("ABACUS_BENCH_ROOT", None)
    inherited.pop("ABACUS_PHASE3_BUNDLE", None)
    # Two workers, so every run forks the graph build and checks it against the pinned
    # EDGES_DIGEST; a 2-vCPU runner would otherwise resolve to one worker and stay in-process.
    # A root, so the 6a-root cell claims it and validates the commit; the image has no git.
    environment = {
        "ABACUS_CODE_COMMIT": "0" * 40,
        **inherited,
        "ABACUS_GRAPH_WORKERS": "2",
        "ABACUS_6A_ROOT": str(root),
        "ABACUS_6A_BUNDLE": str(bundle),
        "ABACUS_6A_COMMIT": "0" * 40,
    }
    if bench_root is not None:
        environment["ABACUS_BENCH_ROOT"] = str(bench_root.resolve())
    if phase3_bundle is not None:
        environment["ABACUS_PHASE3_BUNDLE"] = str(phase3_bundle.resolve())
    return environment


class NotebookFullRunTest(unittest.TestCase):
    def _run_notebook_export(
        self,
        *,
        bench_root: Path | None,
        phase3_bundle: Path | None,
        forbid_benchmark_fits: bool,
    ) -> None:
        script = NOTEBOOK.with_suffix(".py")
        if bench_root is not None:
            bench_root = bench_root.resolve()
            self.check_recorded_benchmark_provenance(bench_root)
        if phase3_bundle is not None:
            phase3_bundle = phase3_bundle.resolve()
            self.check_phase3_bundle_provenance(phase3_bundle)

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "run"
            bundle = Path(directory) / "bundle"
            environment = build_notebook_environment(
                root, bundle, bench_root=bench_root, phase3_bundle=phase3_bundle,
            )
            result = subprocess.run(
                [sys.executable, "-I", "-B", "-c",
                 build_runner_script(forbid_benchmark_fits=forbid_benchmark_fits), str(script)],
                check=False,
                cwd=directory,
                env=environment,
                capture_output=True,
                text=True,
            )
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertIn("parity against FINAL_EDGES holds", result.stdout)
            # No ABACUS_6A_FULL and no freeze: the run builds the bundle and scores validation only (Heera, #232).
            self.assertIn("6a.2.4 test: not scored", result.stdout)
            self.assertNotIn("6a.2.4 test headline", result.stdout)
            self.check_bundle_is_one_run_validation_accepts(bundle)
            if bench_root is not None:
                self.check_recorded_run_outputs(
                    result.stdout, root, bench_root, phase3_bundle=phase3_bundle,
                )
            else:
                self.check_benchmark_record(root)
        self.assertIn("Rows: 432", result.stdout)
        self.assertIn("Columns: 464", result.stdout)
        self.assertIn("Source level channels: 33", result.stdout)
        self.assertIn("master_features_source-preview-v5-monthly-native-level-v1.csv", result.stdout)

    def test_export_runs_end_to_end_outside_checkout_reading_only_its_csv(self):
        # Every cell runs with the forbidden-import guard and no-benchmark-fit guard active,
        # using the committed, independently pinned validation benchmark panel (and optional
        # provisioned Phase 3 store when ABACUS_PHASE3_BUNDLE is set).
        self._run_notebook_export(
            bench_root=resolve_recorded_bench_root(os.environ),
            phase3_bundle=resolve_phase3_bundle(os.environ),
            forbid_benchmark_fits=True,
        )

    def check_recorded_benchmark_provenance(self, recorded_root: Path) -> None:
        from abacus_core.model.artefacts import (
            BENCHMARK_FREEZE, PANEL, PANEL_MANIFEST, read_benchmark_freeze, read_panel,
        )
        from abacus_core.recorded_benchmarks import load_recorded_benchmarks

        self.assertTrue(recorded_root.is_dir(), f"recorded benchmark root missing: {recorded_root}")
        freeze_path = recorded_root / BENCHMARK_FREEZE
        panel_dir = recorded_root / "panels" / "benchmarks-validation"
        self.assertEqual(hashlib.sha256(freeze_path.read_bytes()).hexdigest(), RECORDED_FREEZE_DIGEST)
        self.assertEqual(
            hashlib.sha256((panel_dir / PANEL_MANIFEST).read_bytes()).hexdigest(),
            RECORDED_VALIDATION_MANIFEST_SHA256,
        )
        self.assertEqual(
            hashlib.sha256((panel_dir / PANEL).read_bytes()).hexdigest(),
            RECORDED_VALIDATION_PANEL_SHA256,
        )

        freeze = read_benchmark_freeze(recorded_root)
        self.assertEqual(freeze.digest, RECORDED_FREEZE_DIGEST)
        self.assertEqual({family for family, _ in freeze.configs}, {"bridge", "sarima", "xgboost"})
        self.assertEqual(len(freeze.configs), 12)

        stored = read_panel(panel_dir, freeze_digest=None)
        self.assertEqual(stored.manifest["period"], "validation")
        self.assertEqual(stored.manifest["panel_digest"], RECORDED_VALIDATION_PANEL_SHA256)

        recorded = load_recorded_benchmarks(
            recorded_root,
            freeze_digest=RECORDED_FREEZE_DIGEST,
            periods=("validation",),
            target_digest=RECORDED_VALIDATION_DIGESTS["target_digest"],
        )
        self.assertEqual(recorded.digests["validation"], RECORDED_VALIDATION_DIGESTS)
        self.assertEqual(len(recorded.panel), RECORDED_VALIDATION_ROWS)
        self.assertEqual(set(recorded.panel["model_id"].unique()), EXPECTED_BENCHMARK_MODELS)
        for model_id in EXPECTED_BENCHMARK_MODELS:
            self.assertEqual(len(recorded.frame(model_id)), RECORDED_VALIDATION_ROWS_PER_MODEL, model_id)

    def check_phase3_bundle_provenance(self, phase3_bundle: Path) -> None:
        from abacus_core import arm1_graph
        from abacus_core.phase3_build import load_phase3
        from abacus_core.tuning.bundle import code_digest

        loaded = load_phase3(phase3_bundle, ROOT)
        self.assertEqual(loaded.code_digest, code_digest(ROOT))
        self.assertEqual(loaded.edges_digest, PINNED_EDGES_DIGEST)
        self.assertEqual(arm1_graph.edges_digest(loaded.final_edges()), PINNED_EDGES_DIGEST)

    def check_recorded_run_outputs(
        self,
        stdout: str,
        root: Path,
        recorded_root: Path,
        *,
        phase3_bundle: Path | None = None,
    ) -> None:
        required_lines = [
            f"5-bench: benchmark panels read from {recorded_root}",
            f"validation: panel_digest {RECORDED_VALIDATION_PANEL_SHA256} freeze_digest None",
            f"5.1.3 gasoline-oil bridge: not fitted; the recorded panel at {recorded_root} is read in 6a.2.4",
            f"5.1.1-run SARIMA: not fitted; the recorded panel at {recorded_root} is read in 6a.2.4",
            f"5.2.1-run XGBoost: not fitted; the recorded panel at {recorded_root} is read in 6a.2.4",
            f"5-summary: skipped; the recorded panel at {recorded_root}",
            "6a.2.4: matched_rw, atkeson_ohanian and seasonal_naive equal the recorded panel's rows within 1e-12",
            "6a.2.4 validation headline",
            "6a.2.4 validation coverage per model",
            "6a.2.4 validation like-for-like: common scoreable",
            "6a.2.4 paired-loss panel (validation):",
            f"6a.2.4-persist: skipped; the benchmark panels, tables and selection trace are the recorded run's, at {recorded_root}",
            "6b.2.1 smoke: synthetic battery over all four horizons",
        ]
        if phase3_bundle is not None:
            required_lines.extend([
                f"phase3_bundle_edges_digest {PINNED_EDGES_DIGEST}",
                "t341_determinism_skipped",
            ])
        else:
            required_lines.append("t341_determinism_ok")
        for needle in required_lines:
            self.assertIn(needle, stdout)

        for forbidden in (
            "Gasoline-oil bridge: per-horizon tuned selection",
            "sarima candidate ",
            "xgb lag coverage",
            "t5_comparison complete",
            "6a.2.4: benchmark panels, A-14 tables",
        ):
            self.assertNotIn(forbidden, stdout)

        # 6a-root still claimed the fresh directory, and recorded replay wrote no benchmark files into it.
        self.assertTrue(root.is_dir())
        self.assertFalse((root / "benchmarks").exists())
        self.assertFalse((root / "panels").exists())
        self.assertEqual(list(root.iterdir()), [])

    def check_bundle_is_one_run_validation_accepts(self, bundle):
        # The cell already asserts the bundle's folds, floors and read-back; what it cannot see
        # is run-validation's own refusals: a bundle from another tree, or one a provider refuses.
        from abacus_core.tuning.bundle import code_digest, load_bundle
        from abacus_core.tuning.providers import provider_readiness

        loaded = load_bundle(bundle)
        self.assertEqual(loaded.manifest.code_digest, code_digest(ROOT))
        readiness = provider_readiness(loaded.inputs)
        self.assertEqual(readiness.state, "ready", readiness.reasons)
        self.assertEqual(loaded.manifest.code_commit, "0" * 40)

    def check_benchmark_record(self, root):
        from abacus_core.model.artefacts import BENCHMARK_FREEZE, read_benchmark_freeze, read_panel

        freeze = read_benchmark_freeze(root)
        self.assertEqual(freeze.digest, hashlib.sha256((root / BENCHMARK_FREEZE).read_bytes()).hexdigest())
        self.assertEqual({family for family, _ in freeze.configs}, {"bridge", "sarima", "xgboost"})
        stored = read_panel(root / "panels" / "benchmarks-validation", freeze_digest=None)
        self.assertEqual(stored.panel["model_id"].nunique(), 6)
        self.assertFalse((root / "panels" / "benchmarks-test").exists())       # no test fit without a verified freeze
        for name in ("a14-validation", "a14-headline-validation", "a14-coverage-validation",
                     "paired-loss-validation", "sarima-fallbacks"):
            self.assertTrue((root / "benchmarks" / f"{name}.csv").is_file(), name)
        self.assertEqual(sorted(p.name for p in (root / "benchmarks").glob("*-test.csv")), [])
        fallbacks = pd.read_csv(root / "benchmarks" / "sarima-fallbacks.csv")
        self.assertEqual(list(fallbacks.columns), ["period", "h", "candidate_id", "fold_id"])
        self.assertLessEqual(set(fallbacks["period"]), {"validation"})
        self.assertFalse(fallbacks.duplicated().any())


def run_fresh_benchmark_full_run() -> None:
    """Explicit opt-in path that clears both replay switches and verifies fresh benchmark fitting."""
    NotebookFullRunTest()._run_notebook_export(
        bench_root=None,
        phase3_bundle=None,
        forbid_benchmark_fits=False,
    )


if __name__ == "__main__":
    if "--fresh-benchmarks" in sys.argv[1:]:
        run_fresh_benchmark_full_run()
    else:
        unittest.main()
