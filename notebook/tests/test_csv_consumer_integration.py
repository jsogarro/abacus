"""Offline integration checks for the canonical CSV-first consumer seam."""
from __future__ import annotations

import ast
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

from test_delivery_integration import NOTEBOOK, SCRIPT, prefix_namespace


ROOT = NOTEBOOK.parents[1]


CHILD_PREFIX = r'''
import json, os, sys
from pathlib import Path

notebook = Path(sys.argv[1]).resolve()
root = Path(sys.argv[2]).resolve()
project = Path(sys.argv[3]).resolve()
document = json.loads(notebook.read_bytes())
ns = {"__name__": "abacus_csv_consumer_child"}
for cell in document["cells"]:
    if cell["id"] == "abacus-start-v1":
        break
    if cell["cell_type"] == "code":
        exec(compile("".join(cell["source"]), "<canonical prefix>", "exec", dont_inherit=True), ns)
ns["abacus_start"](notebook_path=notebook, code_root=root / "code",
                   data_root=root / "data", output_root=root / "output")
cells = {cell["id"]: cell for cell in document["cells"]}


def run_cell(cell_id):
    cell = cells[cell_id]
    return exec(compile("".join(cell["source"]), "<" + cell_id + ">", "exec", dont_inherit=True), ns)


def write_current_fixture(data_root, *, acquisition=False):
    """Adapt the independent shared fixture to the delivered current request."""
    import copy
    sys.path.insert(0, str(project / "tests" / "shared"))
    from test_csv_snapshots import Fixture

    fixture = Fixture(options={"timeout": 30.0, "retries": 2, "page_limit": 100000} if acquisition else None)
    fixture.request["observation_start"] = "1990-01-01"
    fixture.request["observation_end"] = "2024-12-31"
    fixture.request["options"] = {"timeout": 30.0, "retries": 2, "page_limit": 100000}
    for receipt in fixture.receipts:
        if receipt["role"] != "observations":
            continue
        request = receipt["request_json"]
        request["observation_start"] = "1990-01-01"
        request["observation_end"] = "2024-12-31"
        request["limit"] = 100000
        payload = receipt["payload_json"]
        payload["observation_start"] = "1990-01-01"
        payload["observation_end"] = "2024-12-31"
        payload["limit"] = 100000
    expected = ns["_abacus_source_expectations"]()
    fixture.manifest["archive"]["request"] = copy.deepcopy(fixture.request)
    fixture.manifest["config_sha256"] = expected.config_sha256
    fixture.manifest["resource_sha256"] = expected.resource_sha256
    fixture.manifest["acquisition_artifact_sha256"] = fixture.acquisition_digest()
    fixture.write(data_root)
    return fixture
'''


class CsvConsumerIntegrationTests(unittest.TestCase):
    def run_child(self, body: str, *, expected: int = 0) -> subprocess.CompletedProcess[str]:
        with tempfile.TemporaryDirectory(prefix="abacus-csv-consumer-", dir="/tmp") as directory:
            root = Path(directory).resolve()
            result = subprocess.run(
                [sys.executable, "-I", "-B", "-c", CHILD_PREFIX + "\n" + body,
                 str(NOTEBOOK), str(root), str(ROOT)],
                cwd=root,
                env={"OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"},
                capture_output=True,
                text=True,
                timeout=60,
                check=False,
            )
            self.assertEqual(result.returncode, expected, result.stdout + result.stderr)
            return result

    def test_csv_first_hit_returns_snapshot_and_diagnostics_without_model_state(self):
        result = self.run_child(r'''
run_cell("abacus-csv-source-v1")
fixture = write_current_fixture(root / "data")
before = {path: path.read_bytes() for path in (root / "data").rglob("*") if path.is_file()}
run_cell("abacus-csv-review-v1")
assert isinstance(ns["CSV_SOURCE"], ns["Snapshot"])
assert ns["CSV_SOURCE"].snapshot_id == fixture.manifest["acquisition_artifact_sha256"]
status = ns["CSV_SOURCE_STATUS"]
assert status["status"] == "hit"
assert status["series"] == ["CPIAUCSL", "UNRATE"]
assert status["requested_observation"] == ["1990-01-01", "2024-12-31"]
assert status["validation"] == {"snapshot": "passed", "events": "central validate_events"}
assert [row["label"] for row in status["declared_outputs"]] == ["monthly level", "MoM", "YoY"]
assert [row["output_id"] for row in status["declared_outputs"]] == [
    "CPIAUCSL_level", "CPIAUCSL_mom_fraction", "CPIAUCSL_yoy_fraction"]
assert status["development_default"] == "monthly YoY CPI, horizon 1 (legacy_experiment only)"
assert status["receipt_count"] == 6
assert status["provenance"]["resource_sha256"] == ns["_ABACUS_MANIFEST"]["resource_sha256"]
assert status["provenance"]["config_sha256"] == ns["_abacus_source_expectations"]().config_sha256
assert ns["CSV_SOURCE_STATUS"]["model_fit"] == "not_run"
assert "DATA" not in ns and "RESULTS" not in ns
assert before == {path: path.read_bytes() for path in before}
assert not (root / "output").exists()
print("CSV_HIT_OK")
''')
        self.assertIn("CSV_HIT_OK", result.stdout)

    def test_hit_has_no_network_credential_provider_writer_or_model_side_effect(self):
        result = self.run_child(r'''
run_cell("abacus-csv-source-v1")
write_current_fixture(root / "data")
sys.path.insert(0, str(project / "notebook" / "tests"))
from test_csv_source import AttemptGuard
guard = AttemptGuard()
original_profile = guard.profile
def profile(frame, event, argument):
    if (event == "call" and frame.f_globals.get("__name__") == "abacus_alfred"
            and frame.f_code.co_name == "acquire_csv_if_absent"):
        guard.deny("provider_acquisition")
    return original_profile(frame, event, argument)
guard.profile = profile
with guard.watching():
    run_cell("abacus-csv-review-v1")
assert guard.attempts == [], guard.attempts
assert not {"torch", "tensorflow", "sklearn", "xgboost", "lightgbm", "statsmodels"}.intersection(sys.modules)
assert ns["CSV_SOURCE_STATUS"]["status"] == "hit"
print("SIDE_EFFECT_GUARD_OK")
''')
        self.assertIn("SIDE_EFFECT_GUARD_OK", result.stdout)

    def test_missing_and_malformed_sources_are_actionable_without_fallback_or_acquisition(self):
        result = self.run_child(r'''
run_cell("abacus-csv-source-v1")
sys.path.insert(0, str(project / "notebook" / "tests"))
from test_csv_source import AttemptGuard
guard = AttemptGuard()
original_profile = guard.profile
def profile(frame, event, argument):
    if (event == "call" and frame.f_globals.get("__name__") == "abacus_alfred"
            and frame.f_code.co_name == "acquire_csv_if_absent"):
        guard.deny("provider_acquisition")
    return original_profile(frame, event, argument)
guard.profile = profile
with guard.watching():
    try:
        run_cell("abacus-csv-review-v1")
    except RuntimeError as error:
        assert str(error).startswith("CSV_SOURCE_MISSING:")
    else:
        raise AssertionError("missing source did not stop")
assert ns["CSV_SOURCE_STATUS"]["status"] == "missing"
assert ns["CSV_SOURCE_STATUS"]["acquisition_attempted"] is False
assert guard.attempts == []
assert not (root / "data").exists()

fixture = write_current_fixture(root / "data")
snapshot = next((root / "data" / "alfred" / "model_v1" / "snapshots").iterdir())
(snapshot / "observations.csv").write_bytes(b"malformed\n")
guard = AttemptGuard()
original_profile = guard.profile
def profile(frame, event, argument):
    if (event == "call" and frame.f_globals.get("__name__") == "abacus_alfred"
            and frame.f_code.co_name == "acquire_csv_if_absent"):
        guard.deny("provider_acquisition")
    return original_profile(frame, event, argument)
guard.profile = profile
with guard.watching():
    try:
        run_cell("abacus-csv-review-v1")
    except ns["SnapshotError"] as error:
        assert error.code == "FILE_COMMITMENT_MISMATCH"
    else:
        raise AssertionError("malformed source did not stop")
assert ns["CSV_SOURCE_STATUS"]["status"] == "invalid"
assert ns["CSV_SOURCE_STATUS"]["code"] == "FILE_COMMITMENT_MISMATCH"
assert ns["CSV_SOURCE_STATUS"]["role"] == "observations"
assert ns["CSV_SOURCE_STATUS"]["acquisition_attempted"] is False
assert guard.attempts == []
assert fixture.manifest["acquisition_artifact_sha256"] == snapshot.name
print("MISSING_INVALID_OK")
''')
        self.assertIn("MISSING_INVALID_OK", result.stdout)

    def test_explicit_acquisition_is_the_only_provider_boundary_and_is_one_shot(self):
        result = self.run_child(r'''
run_cell("abacus-csv-source-v1")
published_fixture = write_current_fixture(root / "published", acquisition=True)
valid = ns["SnapshotStore"](root / "published").read(
    "model_v1", expectations=ns["_abacus_source_expectations"]())
sys.path.insert(0, str(project / "notebook" / "tests"))
from test_csv_source import AttemptGuard, fixture_client
acquisition_calls = []
transport_calls = []
def factory():
    pending = root / "data" / "alfred" / ".writer" / "model_v1.pending"
    assert pending.is_dir(), "provider factory ran before the writer absence recheck"
    acquisition_calls.append("factory")
    return fixture_client(published_fixture, transport_calls)
original_factory = ns["_abacus_csv_client_factory"]
ns["_abacus_csv_client_factory"] = factory
try:
    try:
        run_cell("abacus-csv-review-v1")
    except RuntimeError as error:
        assert str(error).startswith("CSV_SOURCE_MISSING:")
    else:
        raise AssertionError("review unexpectedly acquired")
    assert acquisition_calls == []
    with AttemptGuard(acquisition=True).watching():
        source = ns["abacus_acquire_csv_source"]()
    assert source.manifest.request.to_json() == valid.manifest.request.to_json()
    assert source.economic_content_sha256 == valid.economic_content_sha256
    assert len(acquisition_calls) == 1, acquisition_calls
    assert len(transport_calls) == 5, transport_calls
    assert ns["CSV_SOURCE_STATUS"]["acquisition_attempted"] is True
    try:
        ns["abacus_acquire_csv_source"]()
    except RuntimeError as error:
        assert "one-shot" in str(error)
    else:
        raise AssertionError("second acquisition was accepted")
    assert len(acquisition_calls) == 1
finally:
    ns["_abacus_csv_client_factory"] = original_factory
print("ACQUISITION_BOUNDARY_OK")
''')
        self.assertIn("ACQUISITION_BOUNDARY_OK", result.stdout)

    def test_workflow_routing_rejects_unknown_and_skips_source_for_explicit_legacy(self):
        result = self.run_child(r'''
os.environ["ABACUS_WORKFLOW"] = "unknown"
try:
    run_cell("abacus-csv-source-v1")
except ValueError as error:
    assert str(error) == "ABACUS_WORKFLOW must be csv_source_review or legacy_experiment"
else:
    raise AssertionError("unknown workflow accepted")

os.environ["ABACUS_WORKFLOW"] = "legacy_experiment"
cache = ns["_ABACUS_BOOTSTRAP"]
core_cache = sys.modules["abacus_core.cache"]
old_read = core_cache.SnapshotStore.read
core_cache.SnapshotStore.read = lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("source read"))
try:
    run_cell("abacus-csv-source-v1")
    run_cell("abacus-csv-review-v1")
finally:
    core_cache.SnapshotStore.read = old_read
assert ns["ABACUS_WORKFLOW"] == "legacy_experiment"
assert ns["CSV_SOURCE_STATUS"]["status"] == "skipped"
assert ns["CSV_SOURCE_STATUS"]["acquisition_attempted"] is False
assert "DATA" not in ns and "RESULTS" not in ns
print("WORKFLOW_ROUTING_OK")
''')
        self.assertIn("WORKFLOW_ROUTING_OK", result.stdout)

    def test_source_route_stops_before_model_install_and_experiment_dispatch(self):
        result = self.run_child(r'''
run_cell("abacus-csv-source-v1")
try:
    run_cell("abacus-csv-review-v1")
except RuntimeError as error:
    assert str(error).startswith("CSV_SOURCE_MISSING:")
else:
    raise AssertionError("missing source did not stop")
for cell_id in ("cd004", "cd062", "cd065"):
    try:
        run_cell(cell_id)
    except RuntimeError as error:
        assert "CSV_SOURCE_REVIEW_BOUNDARY" in str(error)
    else:
        raise AssertionError(cell_id + " was not gated")
assert not {"torch", "tensorflow", "sklearn", "xgboost", "lightgbm", "statsmodels"}.intersection(sys.modules)
print("EARLY_BOUNDARY_OK")
''')
        self.assertIn("EARLY_BOUNDARY_OK", result.stdout)

    def test_cd032_and_real_cache_recheck_source_before_old_tensor_or_legacy_provider(self):
        result = self.run_child(r'''
import ast

run_cell("abacus-csv-source-v1")
ns["DATA"] = "stale tensor placeholder"
calls = []
ns["cache_is_fresh"] = lambda *args, **kwargs: calls.append("fresh")
ns["cache_load"] = lambda *args, **kwargs: calls.append("load")
try:
    run_cell("cd032")
except RuntimeError as error:
    assert str(error).startswith("CSV_SOURCE_MISSING:")
else:
    raise AssertionError("cd032 did not report missing source")
assert calls == []

fixture = write_current_fixture(root / "data")
run_cell("abacus-csv-review-v1")
try:
    run_cell("cd032")
except RuntimeError as error:
    assert str(error).startswith("CSV_DERIVATION_PENDING:")
else:
    raise AssertionError("cd032 accepted source as old tensor")
assert calls == []

cd030 = next(cell for cell in document["cells"] if cell["id"] == "cd030")
function = next(node for node in ast.parse("".join(cd030["source"])).body
                if isinstance(node, ast.FunctionDef) and node.name == "build_real_cache")
exec(compile(ast.Module(body=[function], type_ignores=[]), "<build_real_cache>", "exec"), ns)
try:
    ns["build_real_cache"]()
except RuntimeError as error:
    assert str(error).startswith("CSV_DERIVATION_PENDING:")
else:
    raise AssertionError("build_real_cache entered legacy assembly")
assert calls == []
assert fixture.manifest["acquisition_artifact_sha256"]
print("SOURCE_RECHECK_OK")
''')
        self.assertIn("SOURCE_RECHECK_OK", result.stdout)

    def test_early_script_cli_reports_missing_and_delivery_parity_is_exact(self):
        with tempfile.TemporaryDirectory(prefix="abacus-csv-cli-", dir="/tmp") as directory:
            root = Path(directory).resolve()
            clone = root / "clone"
            (clone / "notebook").mkdir(parents=True)
            data = root / "data"
            data.mkdir()
            notebook = clone / "notebook" / NOTEBOOK.name
            script = clone / "notebook" / SCRIPT.name
            shutil.copyfile(NOTEBOOK, notebook)
            shutil.copyfile(SCRIPT, script)
            result = subprocess.run(
                [sys.executable, "-I", "-B", str(script), "--abacus-source-review", str(data),
                 "--abacus-notebook", str(notebook)],
                cwd=root,
                env={"OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"},
                capture_output=True,
                text=True,
                timeout=60,
                check=False,
            )
            self.assertEqual(result.returncode, 2, result.stdout + result.stderr)
            self.assertIn('"status": "missing"', result.stderr)
            self.assertIn("No compatible local CSV snapshot", result.stderr)
            self.assertEqual(result.stdout, "")
            self.assertFalse((clone / "notebook" / ".abacus-csv-source-output").exists())

        document = json.loads(NOTEBOOK.read_bytes())
        ids = [cell["id"] for cell in document["cells"]]
        self.assertLess(ids.index("abacus-csv-source-v1"), ids.index("cd004"))
        self.assertLess(ids.index("abacus-csv-review-v1"), ids.index("cd004"))
        namespace = prefix_namespace(NOTEBOOK)
        api = namespace["_ABACUS_BOOTSTRAP"]
        identity = api.parse_notebook(NOTEBOOK.read_bytes())
        self.assertEqual(namespace["abacus_check_export"](NOTEBOOK, SCRIPT)["execution_sha256"],
                         identity.manifest.execution_sha256)
        self.assertIn("--abacus-source-review", SCRIPT.read_text())
        compile(SCRIPT.read_bytes(), str(SCRIPT), "exec")


if __name__ == "__main__":
    unittest.main()
