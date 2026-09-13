"""Exercise actual notebook cell definitions without executing assembler/data writes."""
import ast
import atexit
from collections import defaultdict
from contextlib import redirect_stdout
import copy
import importlib.util
import io
import json
import re
import runpy
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Optional, Sequence
import unittest
from unittest.mock import patch

from test_delivery_integration import prefix_namespace, source

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / "Abacus_Unified_STGNN_FINAL.ipynb"


_VERIFIED_NAMESPACE = None
_VERIFIED_TEMPORARY = None


def verified_namespace():
    global _VERIFIED_NAMESPACE, _VERIFIED_TEMPORARY
    if _VERIFIED_NAMESPACE is None:
        _VERIFIED_TEMPORARY = tempfile.TemporaryDirectory(prefix="abacus-canonical-promotion-science-", dir="/tmp")
        atexit.register(_VERIFIED_TEMPORARY.cleanup)
        root = Path(_VERIFIED_TEMPORARY.name).resolve()
        ns = prefix_namespace(NOTEBOOK)
        ns["abacus_start"](notebook_path=NOTEBOOK, code_root=root / "recovered",
                           data_root=root / "data", output_root=root / "outputs")
        _VERIFIED_NAMESPACE = ns
    _VERIFIED_NAMESPACE["abacus_guard"]()
    return _VERIFIED_NAMESPACE


def cell_namespace():
    cfg = SimpleNamespace(LOOKBACK=4, ANCHOR_K=12, N_TARGET_LAGS=4, SEED=42,
                          GRAPH_MODE="fixed", GRANGER_MAXLAG=2, ADF_ALPHA=.05,
                          FDR_Q=.05, SPEARMAN_Q=.9, QUICK_CHECK=True)
    ns = dict(verified_namespace())
    ns.update(np=np, pd=pd, torch=torch, Dataset=Dataset, CFG=cfg, Path=Path,
              Optional=Optional, Sequence=Sequence, EXT_RESULTS=[], json=json,
              defaultdict=defaultdict, UNSUPPORTED_BASELINES={})
    notebook = json.loads(NOTEBOOK.read_bytes())
    for cell in notebook["cells"]:
        if cell["id"] in {"cd006", "cd007", "cd008", "cd009", "cd010"}:
            exec(compile(source(cell), "<canonical helper imports>", "exec"), ns)
    names = {"make_synthetic_cache", "make_fold_datasets", "WindowDataset",
             "_fit_apply_scaler", "effective_h_lag", "run_baselines", "shift_target",
             "_finite_test_ts", "bl_random_walk", "bl_rw_ao", "build_macro_frame",
             "macro_node_features", "_cyclic_month", "make_walkforward_folds",
             "fetch_revenue_sec", "fetch_cik_map", "build_real_cache", "build_revenue_frame",
             "revenue_node_features", "compute_mase", "attach_fold_vintages", "run_experiment",
             "cache_load", "cache_save", "fred_get_json", "run_multihorizon"}
    for cell in notebook["cells"]:
        if cell["cell_type"] != "code" or "abacus-delivery-file-v1" in cell["metadata"].get("tags", []):
            continue
        for statement in ast.parse(source(cell)).body:
            if isinstance(statement, (ast.FunctionDef, ast.ClassDef)) and statement.name in names:
                exec(compile(ast.Module(body=[statement], type_ignores=[]), "<notebook cell>", "exec"), ns)
    # Preserve the old tests' injected-key convention while calling the real adapter.
    # The temporary module binding is restored before the next load-record check.
    actual_build_macro_frame = ns["build_macro_frame"]
    def injected_build_macro_frame(*args, **kwargs):
        with patch.object(ns["_abacus_alfred"], "_read_fred_key", lambda: ns["_read_fred_key"]()):
            return actual_build_macro_frame(*args, **kwargs)
    ns["build_macro_frame"] = injected_build_macro_frame
    return ns


class GeneratedNotebookIntegrationTests(unittest.TestCase):
    def test_adapter_source_is_exact_and_canonical_notebook_is_output_free(self):
        notebook = json.loads(NOTEBOOK.read_text())
        sources = ["".join(cell["source"]) for cell in notebook["cells"]
                   if cell["cell_type"] == "code"]
        api = prefix_namespace(NOTEBOOK)["_ABACUS_BOOTSTRAP"]
        delivery = api.parse_notebook(NOTEBOOK.read_bytes())
        self.assertEqual(delivery.file_table()["notebook/abacus_alfred.py"], (ROOT / "abacus_alfred.py").read_bytes())
        ordinary = [source(c) for c in notebook["cells"] if c["cell_type"] == "code"
                    and api.FILE_TAG not in c["metadata"].get("tags", [])]
        self.assertFalse(any("def normalize_alfred_observations(" in text for text in ordinary))
        for cell in notebook["cells"]:
            if cell["cell_type"] == "code":
                self.assertEqual(cell["outputs"], [])
                self.assertIsNone(cell["execution_count"])

    def test_builder_freshness_and_v1_v5_normalization_without_file_writes(self):
        builder = runpy.run_path(str(ROOT / "_build_final.py"))
        notebooks = []
        for version in (None, "V1", "V2", "V3", "V4", "V5", None):
            notebooks.append(builder["render"](version))
        rendered = io.StringIO()
        builder["nbformat"].write(notebooks[0], rendered)
        self.assertEqual(rendered.getvalue(), NOTEBOOK.read_text())
        self.assertEqual(notebooks[0], notebooks[-1])
        normalized = []
        for version, notebook in zip(("V5", "V1", "V2", "V3", "V4", "V5", "V5"), notebooks):
            source = "\n".join("".join(cell["source"]) for cell in notebook.cells if cell.cell_type == "code")
            self.assertEqual(re.findall(r'VERSION = "(V[1-5])"', source), [version])
            self.assertEqual(len(re.findall(r'BUILD_ID = "[0-9a-f]{12}"', source)), 1)
            normalized.append(re.sub(r'VERSION = "V[1-5]"', 'VERSION = "VX"', source))
        self.assertTrue(all(source == normalized[0] for source in normalized))

    def test_standalone_normalization_and_configured_facade_use_named_modules(self):
        notebook = json.loads(NOTEBOOK.read_text())
        sources = []
        prefix = True
        for cell in notebook["cells"]:
            if cell["cell_type"] == "code" and (prefix or cell["id"] in {"cd006", "cd007", "cd008", "cd010"}):
                sources.append(source(cell))
            if cell["id"] == "abacus-start-v1":
                prefix = False
        self.assertGreater(len(sources), 26)
        fixtures = []
        for sid, cadence, frequency, policy, date, release, value in (
                ("CPIAUCSL", "M", "Monthly", "calendar_month", "2020-01-01", "2020-02-10", "100"),
                ("DCOILWTICO", "D", "Daily", "observation_day", "2020-01-02", "2020-01-03", "-37"),
                ("ICSA", "W", "Weekly, Ending Saturday", "week_ending_saturday", "2020-01-04", "2020-01-09", "200"),
                ("GDPC1", "Q", "Quarterly", "calendar_quarter", "2020-01-01", "2020-04-30", "300")):
            observations = [dict(date=date, realtime_start=release, realtime_end="9999-12-31", value=value)]
            fixtures.append(dict(series_id=sid, observations=observations, native_cadence=cadence,
                                 provider_frequency=frequency, period_policy=policy))
        fixtures[0]["observations"][0]["realtime_end"] = "2020-05-09"
        fixtures[0]["observations"].append(dict(date="2020-01-01", realtime_start="2020-05-10",
                                                 realtime_end="9999-12-31", value="120"))
        fixtures[1]["observations"].insert(0, dict(date="2020-01-01", realtime_start="2020-01-02",
                                                   realtime_end="9999-12-31", value="."))
        origins = ["2020-02-10", "2020-02-11", "2020-06-01"]
        expected = []
        with patch.dict(sys.modules):
            for name in ("abacus_temporal", "abacus_series", "abacus_alfred"):
                spec = importlib.util.spec_from_file_location(name, ROOT / f"{name}.py")
                module = importlib.util.module_from_spec(spec)
                sys.modules[name] = module
                spec.loader.exec_module(module)
            for fixture in fixtures:
                frame = module.normalize_alfred_observations(**fixture)
                expected.append(dict(frame=frame.to_json(date_format="iso"), attrs=frame.attrs,
                                     dtypes=frame.dtypes.astype(str).to_dict(), snapshots=[
                                         module.events_asof(frame, origin).to_json(date_format="iso")
                                         for origin in origins]))
        script = r'''
import builtins
import json
import os
from pathlib import Path
import socket
import sys
from unittest.mock import patch
import pandas as pd
import numpy as np

payload = json.load(sys.stdin)
attempts = []
blocked = {"requests", "google", "torch", "torch_geometric", "xgboost", "statsmodels",
           "streamlit", "plotly", "abacus_baselines", "notebook", "_build_final"}
original_import = builtins.__import__
original_getitem = os._Environ.__getitem__

class NoProjectFallback:
    def find_spec(self, fullname, path=None, target=None):
        if fullname.startswith("abacus_") or fullname in ("notebook", "_build_final"):
            from importlib.machinery import PathFinder
            spec = PathFinder.find_spec(fullname, path)
            if spec is None or not Path(spec.origin).is_relative_to(Path.cwd() / "recovered"):
                attempts.append("fallback:" + fullname)
                raise AssertionError("Project imports must resolve to verified recovered modules")
            return spec

def checked_import(name, *args, **kwargs):
    if name.split(".")[0] in blocked:
        attempts.append("import:" + name)
        raise AssertionError("Unexpected model, UI or provider import")
    return original_import(name, *args, **kwargs)

def checked_environment(self, key):
    if key == "FRED_API_KEY":
        attempts.append("credential")
        raise AssertionError("Unexpected credential read")
    return original_getitem(self, key)

def blocked_network(*args, **kwargs):
    attempts.append("network")
    raise AssertionError("Unexpected network call")

assert not any(name.startswith("abacus_") for name in sys.modules)
sys.meta_path.insert(0, NoProjectFallback())
ns = {"__name__": "standalone_notebook", "np": np,
      "ABACUS_NOTEBOOK_PATH": Path.cwd() / "Abacus_Unified_STGNN_FINAL.ipynb",
      "ABACUS_CODE_ROOT": Path.cwd() / "recovered", "ABACUS_DATA_ROOT": Path.cwd() / "data",
      "ABACUS_OUTPUT_ROOT": Path.cwd() / "outputs"}
with patch("builtins.__import__", checked_import), \
        patch.object(os._Environ, "__getitem__", checked_environment), \
        patch("socket.socket.connect", blocked_network), \
        patch("socket.create_connection", blocked_network):
    for source in payload["sources"]:
        exec(compile(source, "<delivered notebook cell>", "exec"), ns)
    temporal = sys.modules["abacus_temporal"]
    series = sys.modules["abacus_series"]
    assert Path(temporal.__file__).is_relative_to(Path.cwd() / "recovered")
    assert Path(series.__file__).is_relative_to(Path.cwd() / "recovered")
    assert ns["validate_events"] is temporal.validate_events
    assert temporal.validate_events.__globals__ is vars(sys.modules["abacus_core.temporal"])
    assert series.load_series_config.__globals__ is vars(series)
    ns["abacus_guard"]()
    actual = []
    for fixture in payload["fixtures"]:
        frame = ns["normalize_alfred_observations"](**fixture)
        actual.append(dict(frame=frame.to_json(date_format="iso"), attrs=frame.attrs,
                           dtypes=frame.dtypes.astype(str).to_dict(), snapshots=[
                               ns["events_asof"](frame, origin).to_json(date_format="iso")
                               for origin in payload["origins"]]))
    resource_root = Path.cwd() / "recovered"
    registry, contract = ns["load_series_config"](resource_root)
    declarations = {row["id"]: row for row in ns["selected_series"](registry, contract)}
    calls = []

    class Response:
        def __init__(self, value): self.value = value
        def raise_for_status(self): pass
        def json(self): return self.value

    def transport(url, params, timeout):
        sid = params["series_id"]
        calls.append(sid)
        declaration = declarations[sid]
        if url.endswith("/series"):
            return Response({"seriess": [{"frequency_short": declaration["native_cadence"],
                                           "frequency": declaration["provider_frequency"]}]})
        return Response({"count": 2, "observations": payload["fixtures"][0]["observations"]})

    configured = ns["build_macro_frame_from_config"](
        resource_root, "2020-01-01", "2020-12-31", transport=transport, key_provider=lambda: "fixture")
    assert configured.series.tolist() == ["CPIAUCSL", "CPIAUCSL", "UNRATE", "UNRATE"]
    assert calls == ["CPIAUCSL", "CPIAUCSL", "UNRATE", "UNRATE"]
    assert configured.attrs["frequencies"] == {"CPIAUCSL": "M", "UNRATE": "M"}
    assert "fixture" not in json.dumps(configured.attrs)
    with patch.dict(sys.modules, {"abacus_temporal": None}):
        try:
            ns["abacus_guard"]()
        except ValueError as error:
            assert error.code == "RESTART_REQUIRED"
        else:
            raise AssertionError("Ambient bindings hid a missing temporal module")
    with patch.dict(sys.modules, {"abacus_series": None}):
        try:
            ns["load_series_config"](resource_root)
        except ValueError as error:
            assert error.code == "RESTART_REQUIRED"
        else:
            raise AssertionError("Missing configuration module was hidden")
assert not attempts, attempts
assert not blocked.intersection(sys.modules), blocked.intersection(sys.modules)
print(json.dumps(actual))
'''
        with tempfile.TemporaryDirectory(prefix="abacus-canonical-promotion-standalone-", dir="/tmp") as directory:
            shutil.copyfile(NOTEBOOK, Path(directory) / NOTEBOOK.name)
            shutil.copyfile(NOTEBOOK.with_suffix(".py"), Path(directory) / NOTEBOOK.with_suffix(".py").name)
            completed = subprocess.run([sys.executable, "-I", "-B", "-c", script], cwd=directory,
                                       env={"OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1",
                                            "MKL_NUM_THREADS": "1", "KMP_DUPLICATE_LIB_OK": "TRUE"},
                                       input=json.dumps(dict(sources=sources, fixtures=fixtures, origins=origins)),
                                       capture_output=True, text=True, timeout=30)
        self.assertEqual(completed.returncode, 0, completed.stderr)
        self.assertEqual(json.loads(completed.stdout), expected)


class NotebookTemporalIntegrationTests(unittest.TestCase):
    def setUp(self):
        self.ns = cell_namespace()

    def test_synthetic_uses_full_temporal_contract_and_sparse_quarters(self):
        data = self.ns["make_synthetic_cache"]()
        self.assertIn("temporal_schema", data)
        self.ns["validate_temporal_cache"](data)
        spec = data["target_specs"]["revenue_0"]
        ends = spec["period_end"][np.isfinite(spec["y"])]
        self.assertEqual(len(ends), len(set(ends)))
        self.assertLess(len(ends), len(spec["y"]) // 2)

    def test_horizon_preserves_release_metadata_and_nominal_lead(self):
        data = self.ns["make_synthetic_cache"]()
        spec = data["target_specs"]["revenue_0"]
        shifted = self.ns["shift_target"](spec, 4)
        self.assertEqual(shifted["lead"], 6)
        np.testing.assert_array_equal(shifted["y"][:-3], spec["y"][3:])
        np.testing.assert_array_equal(shifted["known_at"][:-3], spec["known_at"][3:])

    def test_train_and_validation_exclude_late_labels(self):
        data = self.ns["make_synthetic_cache"]()
        self.assertIn("known_at", data["target_specs"]["cpi"])
        spec = data["target_specs"]["cpi"]
        fold = data["folds"][0]
        spec["known_at"][[20, 35]] = np.datetime64("2099-01-01")
        fds = self.ns["make_fold_datasets"](data, fold, 4)
        self.assertNotIn(20, fds["cpi"]["train"].ts)
        self.assertNotIn(35, fds["cpi"]["val"].ts)

    def test_aux_and_baselines_ignore_future_restatement(self):
        data = self.ns["make_synthetic_cache"]()
        self.assertIn("history_events", data["target_specs"]["cpi"])
        fold = data["folds"][0]
        ds = self.ns["make_fold_datasets"](data, fold, 4)["cpi"]["test"]
        before = ds._aux(ds.ts[0])
        self.ns["run_baselines"](data, fold, "cpi")
        initial = copy.deepcopy(self.ns["EXT_RESULTS"])
        changed = copy.deepcopy(data)
        history = changed["target_specs"]["cpi"]["history_events"]
        late = history.iloc[[0]].copy()
        late["known_at"] = pd.Timestamp("2099-01-01")
        late["value"] = 10000.
        late["version"] = "future restatement"
        changed["target_specs"]["cpi"]["history_events"] = pd.concat([history, late])
        ds2 = self.ns["make_fold_datasets"](changed, fold, 4)["cpi"]["test"]
        np.testing.assert_array_equal(before, ds2._aux(ds2.ts[0]))
        self.ns["EXT_RESULTS"].clear()
        self.ns["run_baselines"](changed, fold, "cpi")
        for a, b in zip(initial, self.ns["EXT_RESULTS"]):
            np.testing.assert_array_equal(a["y_pred"], b["y_pred"])
        anchor = next(r for r in initial if r["model"] == "rw_ao")
        self.assertAlmostEqual(float(before[0]), anchor["y_pred"][0], places=6)

    def test_walkforward_tests_never_overlap(self):
        folds = self.ns["make_walkforward_folds"](70, n_folds=4, val=8, test=12,
                                                       embargo=1, lookback=4, min_train=30)
        positions = [t for f in folds for t in range(*f["test"])]
        self.assertEqual(len(positions), len(set(positions)))

    def test_experiment_rejects_overlapping_test_folds(self):
        data = self.ns["make_synthetic_cache"]()
        fold = data["folds"][0]
        with self.assertRaisesRegex(ValueError, "overlap"):
            self.ns["run_experiment"](data, [fold, fold], ["cpi"],
                                      do_ablation=False, do_h4=False)

    def test_horizon_without_available_validation_is_reported(self):
        data = self.ns["make_synthetic_cache"]()
        grid = self.ns["run_multihorizon"](data, data["folds"], "cpi", horizons=[12], epochs=1)
        self.assertEqual(len(grid), 1, "Unavailable horizons must not disappear")
        self.assertEqual(grid.iloc[0]["horizon"], 12)
        self.assertEqual(grid.iloc[0]["status"], "unavailable")
        self.assertEqual(grid.iloc[0]["n"], 0)

    def test_mase_does_not_bridge_missing_months(self):
        result = self.ns["compute_mase"]([2.], [1.], [0., np.nan, 10., 11.])
        self.assertEqual(result, 1.)

    def test_mase_uses_training_only_one_period_naive_scale(self):
        # Jan/Feb/Mar training changes are 2 and 4: scale = 3.
        # Apr/May errors are 3 and 9: MAE = 6, hence MASE = 2 (not 1).
        truth = [20., 50.]
        prediction = [17., 41.]
        self.assertEqual(self.ns["compute_mase"](truth, prediction, [1., 3., 7.]), 2.)
        self.assertEqual(self.ns["compute_mase"](truth, prediction, [1., 3., 7., 20., 50.], train_end=3), 2.)

    def test_mase_pairs_finite_test_errors_without_reordering(self):
        # Only the first two forecast identities have finite truth AND prediction.
        result = self.ns["compute_mase"]([20., 50., np.nan, 80.],
                                         [17., 41., 2., np.nan], [1., 3., 7.])
        self.assertEqual(result, 2.)

    def test_mase_zero_or_unavailable_scale_is_missing(self):
        for training in ([5., 5., 5.], [], [1.], [1., np.nan, 3.]):
            with self.subTest(training=training):
                self.assertTrue(np.isnan(self.ns["compute_mase"]([2.], [1.], training)))
        self.assertTrue(np.isnan(self.ns["compute_mase"]([np.nan], [1.], [1., 3.])))

    def test_fiscal_mase_sorts_exact_training_intervals(self):
        scale = dict(values=[16., 10., 12.], frequency="fiscal_quarter",
                     period_start=pd.to_datetime(["2020-07-01", "2020-01-01", "2020-04-01"]),
                     period_end=pd.to_datetime(["2020-09-30", "2020-03-31", "2020-06-30"]))
        # Chronological adjacent-quarter differences 2 and 4 give scale 3.
        self.assertEqual(self.ns["compute_mase"]([20., 50.], [17., 41.], scale), 2.)

    def test_fred_transport_preserves_releases_and_paginates(self):
        class Response:
            def __init__(self, payload):
                self.payload = payload
            def raise_for_status(self):
                pass
            def json(self):
                return self.payload
        offsets = []
        def transport(url, params, timeout):
            if url.endswith("/series"):
                return Response({"seriess": [{"frequency_short": "M"}]})
            offsets.append(params["offset"])
            row = {"date": "2020-01-01", "realtime_start": "2020-02-10",
                   "realtime_end": "2020-05-09", "value": "100"}
            if params["offset"]:
                row.update(realtime_start="2020-05-10", realtime_end="9999-12-31", value="120")
            return Response({"count": 2, "observations": [row]})
        self.ns["_read_fred_key"] = lambda: "fixture"
        with patch("requests.get", side_effect=transport):
            events = self.ns["build_macro_frame"](["CPIAUCSL"], "2020-01-01", "2020-06-30")
        self.assertEqual(offsets, [0, 1])
        self.assertEqual(events.value.tolist(), [100., 120.])
        self.assertEqual(events.known_at.iloc[0], pd.Timestamp("2020-02-11"))
        self.assertEqual(events.period_end.iloc[0], pd.Timestamp("2020-01-31"))

    def test_fred_missing_timing_fails_without_latest_fallback(self):
        self.ns["_read_fred_key"] = lambda: "fixture"
        with patch("requests.get", side_effect=RuntimeError("release archive unavailable")) as transport:
            with self.assertRaises(RuntimeError):
                self.ns["build_macro_frame"](["CPIAUCSL"], "2020-01-01", "2020-06-30")
        self.assertEqual(transport.call_count, 1)

    def test_fred_error_redacts_key_urls(self):
        self.ns["_read_fred_key"] = lambda: "secretfixture"
        with patch("requests.get", side_effect=RuntimeError("https://fred?api_key=secretfixture")):
            try:
                self.ns["build_macro_frame"](["CPIAUCSL"], "2020-01-01", "2020-06-30")
            except RuntimeError as error:
                self.assertNotIn("secretfixture", str(error))
            else:
                self.fail("Transport failure was swallowed")

    def test_withdrawn_fred_value_fails_closed(self):
        class Response:
            def __init__(self, payload): self.payload = payload
            def raise_for_status(self): pass
            def json(self): return self.payload
        def transport(url, params, timeout):
            if url.endswith("/series"):
                return Response({"seriess": [{"frequency_short": "M"}]})
            return Response({"count": 2, "observations": [
                {"date": "2020-01-01", "realtime_start": "2020-02-10",
                 "realtime_end": "2020-05-09", "value": "100"},
                {"date": "2020-01-01", "realtime_start": "2020-05-10",
                 "realtime_end": "9999-12-31", "value": "."}]})
        self.ns["_read_fred_key"] = lambda: "fixture"
        with patch("requests.get", side_effect=transport):
            frame = self.ns["build_macro_frame"](["CPIAUCSL"], "2020-01-01", "2020-06-30")
        self.assertEqual(frame.value.tolist(), [100.])
        self.assertEqual(frame.attrs["raw_missing_observations"], [{
            "series": "CPIAUCSL",
            "date": "2020-01-01",
            "realtime_start": "2020-05-10",
            "realtime_end": "9999-12-31",
            "value": ".",
        }])
        self.assertTrue(self.ns["events_asof"](frame, "2020-05-11").empty)
        self.assertEqual(self.ns["first_disclosed"](frame).value.tolist(), [100.])

    def test_legacy_cache_rejected_and_temporal_cache_roundtrips(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            torch.save({"X": np.ones((2, 1, 1))}, path / "legacy.pt")
            self.assertIsNone(self.ns["cache_load"]("legacy", cache_dir=path))
            data = self.ns["make_synthetic_cache"]()
            self.ns["cache_save"]("new", data, cache_dir=path)
            restored = self.ns["cache_load"]("new", cache_dir=path)
            np.testing.assert_array_equal(restored["X"], data["X"])

    def test_cache_rejects_origin_alias_mismatch_and_incomplete_shape(self):
        original = self.ns["make_synthetic_cache"]()
        for mutation in ("time_index", "rank", "node_idx", "series"):
            data = copy.deepcopy(original)
            if mutation == "time_index":
                data["time_index"] += pd.DateOffset(years=20)
            elif mutation == "rank":
                data["X"] = data["X"][:, 0, 0]
            else:
                del data["target_specs"]["cpi"][mutation]
            with self.subTest(mutation=mutation):
                with self.assertRaises(ValueError):
                    self.ns["validate_temporal_cache"](data)

    def test_fiscal_mase_excludes_missing_quarter_bridge(self):
        scale = dict(values=[0., 10., 11.], frequency="fiscal_quarter",
                     period_start=pd.to_datetime(["2020-01-01", "2020-07-01", "2020-10-01"]),
                     period_end=pd.to_datetime(["2020-03-31", "2020-09-30", "2020-12-31"]))
        self.assertEqual(self.ns["compute_mase"]([2.], [1.], scale), 1.)

    def test_unemployment_target_is_point_change_and_oil_can_be_negative(self):
        dates = pd.date_range("2020-01-31", periods=14, freq="ME")
        rows = [dict(series="UNRATE", period_start=end.to_period("M").start_time,
                     period_end=end, known_at=end + pd.Timedelta(days=10), value=float(i),
                     version=str(i)) for i, end in enumerate(dates)]
        spec = self.ns["monthly_targets"](pd.DataFrame(rows), dates, "UNRATE", "rate")
        self.assertEqual(spec["units"], "percentage_points")
        np.testing.assert_array_equal(spec["y"][np.isfinite(spec["y"])], [12., 12.])
        oil = self.ns["typed_change"]([10., -37., 0.], "signed_price")
        np.testing.assert_array_equal(oil.iloc[1:], [-47., 37.])

    def test_macro_revision_changes_only_later_origins(self):
        ns = self.ns
        rows = [dict(series="UNRATE", period_start="2020-01-01", period_end="2020-01-31",
                     known_at="2020-02-11", value=0., version="original"),
                dict(series="UNRATE", period_start="2020-01-01", period_end="2020-01-31",
                     known_at="2020-05-11", value=-1., version="revision")]
        events = pd.DataFrame(rows)
        origins = pd.to_datetime(["2020-03-31", "2020-05-31"])
        self.assertIn("temporal_schema", ns["make_synthetic_cache"]())
        x = ns["causal_node_features"](events, origins, ["UNRATE"], {"UNRATE": "rate"}, {"UNRATE": "M"})
        self.assertEqual(x[:, 0, 0].tolist(), [0., -1.])

    def test_sec_transport_retains_original_exact_intervals(self):
        class Response:
            def __init__(self, payload):
                self.payload = payload
            def raise_for_status(self):
                pass
            def json(self):
                return self.payload
        facts = [{"start": "2020-02-02", "end": "2020-05-02", "filed": "2020-06-01",
                  "val": 100, "accn": "original", "form": "10-Q"},
                 {"start": "2020-02-02", "end": "2020-05-02", "filed": "2021-06-01",
                  "val": 120, "accn": "revision", "form": "10-Q"},
                 {"start": "2020-02-02", "end": "2021-01-30", "filed": "2021-03-01",
                  "val": 500, "accn": "annual", "form": "10-K"}]
        responses = [Response({"0": {"ticker": "TEST", "cik_str": 1}}),
                     Response({"facts": {"us-gaap": {"Revenues": {"units": {"USD": facts}}}}})]
        self.ns.update(SEC_USER_AGENT="Test test@example.org", SEC_RATE_LIMIT=0., REVENUE_TAGS=["Revenues"])
        with patch("requests.get", side_effect=responses):
            events = self.ns["fetch_revenue_sec"](["TEST"], "2020-01-01", "2021-12-31")
        self.assertIsInstance(events, pd.DataFrame)
        self.assertEqual(events.value.tolist(), [100., 120.])
        self.assertEqual(events.period_end.iloc[0], pd.Timestamp("2020-05-02"))
        self.assertEqual(events.known_at.iloc[0], pd.Timestamp("2020-06-02"))


if __name__ == "__main__":
    unittest.main()
