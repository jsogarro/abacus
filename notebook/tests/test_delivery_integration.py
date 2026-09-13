"""Real readable delivery checks, isolated from model execution and local sources."""
import ast
import copy
from contextlib import chdir
import difflib
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import nbformat

NOTEBOOK = Path(__file__).resolve().parents[1] / "Abacus_Unified_STGNN_FINAL.ipynb"
SCRIPT = NOTEBOOK.with_suffix(".py")


def source(cell):
    value = cell["source"]
    return value if isinstance(value, str) else "".join(value)


def prefix_namespace(notebook=NOTEBOOK, *, namespace=None):
    """Execute only literal delivery cells and the designated early helper cell."""
    namespace = {"__name__": "abacus_test_helper"} if namespace is None else namespace
    document = json.loads(Path(notebook).read_bytes())
    for cell in document["cells"]:
        if cell["id"] == "abacus-start-v1":
            break
        if cell["cell_type"] == "code":
            exec(compile(source(cell), "<canonical helper prefix>", "exec", dont_inherit=True), namespace)
    return namespace


CHILD_PREFIX = '''
import ast, json, sys
from pathlib import Path
notebook = Path(sys.argv[1])
root = Path(sys.argv[2])
ns = {"__name__": "isolated_notebook"}
document = json.loads(notebook.read_bytes())
for cell in document["cells"]:
    if cell["id"] == "abacus-start-v1":
        break
    if cell["cell_type"] == "code":
        exec(compile("".join(cell["source"]), "<canonical prefix>", "exec", dont_inherit=True), ns)
'''


class DeliveryIntegrationTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix="abacus-canonical-promotion-test-", dir="/tmp")
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name).resolve()
        self.clone = self.root / "clone"
        (self.clone / "notebook").mkdir(parents=True)
        (self.clone / "data").mkdir()
        self.notebook = self.clone / "notebook" / NOTEBOOK.name
        self.script = self.notebook.with_suffix(".py")
        self.notebook.write_bytes(NOTEBOOK.read_bytes())
        self.script.write_bytes(SCRIPT.read_bytes())
        for name in ("README.md", "data/README.md"):
            shutil.copyfile(NOTEBOOK.parent.parent / name, self.clone / name)
        self.recovered = self.root / "recovered"
        self.ns = prefix_namespace(self.notebook)
        self.api = self.ns["_ABACUS_BOOTSTRAP"]
        self.delivery = self.api.parse_notebook(self.notebook.read_bytes())

    def command(self, args, *, expected=0, stdlib=False, cwd=None):
        result = subprocess.run([sys.executable, "-I", "-B", *(["-S"] if stdlib else []),
                                 str(self.script), *map(str, args)],
                                cwd=cwd or self.root, env={"OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"},
                                capture_output=True, text=True, timeout=30)
        self.assertEqual(result.returncode, expected, result.stderr)
        return result

    def child(self, code):
        result = subprocess.run([sys.executable, "-I", "-B", "-c", CHILD_PREFIX + code,
                                 str(self.notebook), str(self.recovered)],
                                cwd=self.root, env={"OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"},
                                capture_output=True, text=True, timeout=45)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        return result

    def test_real_closed_inventory_and_output_free_python(self):
        self.assertEqual(len(self.delivery.files), len(self.api.INVENTORY))
        for file in self.delivery.files:
            self.assertEqual(file.content, (NOTEBOOK.parent.parent / file.path).read_bytes(), file.path)
            self.assertNotIn("research/", file.path)
        self.ns["abacus_validate_order"](self.notebook.read_bytes())
        notebook = nbformat.read(self.notebook, as_version=4)
        nbformat.validate(notebook)
        self.assertEqual(notebook.metadata.language_info.nbconvert_exporter, "python")
        self.assertTrue(all(not cell.get("outputs") and cell.get("execution_count") is None for cell in notebook.cells))
        self.assertEqual(len({cell.id for cell in notebook.cells}), len(notebook.cells))
        compile(self.script.read_bytes(), str(self.script), "exec")

    def test_stdlib_allowlist_clone_external_recovery_and_equal_reuse(self):
        self.assertEqual(sorted(str(p.relative_to(self.clone)) for p in self.clone.rglob("*") if p.is_file()),
                         ["README.md", "data/README.md", "notebook/" + NOTEBOOK.name, "notebook/" + SCRIPT.name])
        first = json.loads(self.command(["--abacus-materialize", self.recovered], stdlib=True).stdout)
        self.assertEqual(first["source_sha256"], self.delivery.manifest.source_sha256)
        self.assertEqual(first["root"], str(self.recovered))
        before = {p: (p.stat().st_ino, p.stat().st_mtime_ns, p.read_bytes())
                  for p in self.recovered.rglob("*") if p.is_file()}
        self.command(["--abacus-materialize", self.recovered], stdlib=True)
        self.assertEqual(before, {p: (p.stat().st_ino, p.stat().st_mtime_ns, p.read_bytes()) for p in before})
        self.api.verify_materialization(self.delivery, self.recovered)

    def test_conflicting_root_is_untouched(self):
        self.recovered.mkdir()
        sentinel = self.recovered / "user.txt"
        sentinel.write_text("preserve me")
        result = self.command(["--abacus-materialize", self.recovered], expected=2, stdlib=True)
        self.assertIn("ROOT_CONFLICT", result.stderr)
        self.assertEqual(sentinel.read_text(), "preserve me")
        self.assertEqual(list(self.recovered.iterdir()), [sentinel])

    def test_data_only_self_test(self):
        result = json.loads(self.command(["--abacus-self-test", self.recovered]).stdout)
        self.assertEqual(result["self_test"], "passed")
        self.assertEqual(result["registry_count"], 38)
        self.assertEqual(result["model_v1"], ["CPIAUCSL", "UNRATE"])

    def test_roots_reject_data_output_nesting_in_both_directions(self):
        for data, output in ((self.root / "data", self.root / "data/out"),
                             (self.root / "outputs/data", self.root / "outputs")):
            with self.assertRaisesRegex(ValueError, "roots must be separate"):
                self.ns["abacus_start"](notebook_path=self.notebook, code_root=self.recovered,
                                          data_root=data, output_root=output)
        self.assertIsNone(self.ns["_ABACUS_SESSION"].record)

    def test_helper_input_paths_are_absolute_nonsymlink_and_bounded(self):
        link = self.root / "linked.ipynb"
        link.symlink_to(self.notebook)
        huge = self.root / "huge.ipynb"
        with huge.open("wb") as stream:
            stream.truncate(8 * 1024 * 1024 + 1)
        for path in (Path("relative.ipynb"), link, huge):
            for action in (lambda: self.ns["abacus_materialize"](self.recovered, notebook_path=path),
                           lambda: self.ns["abacus_check_export"](path, self.script),
                           lambda: self.ns["abacus_refresh_identities"](path, expected_sha256="0"*64)):
                with self.assertRaises((ValueError, RuntimeError)):
                    action()
        for path in (Path("relative.py"), link, huge):
            with self.assertRaises((ValueError, RuntimeError)):
                self.ns["abacus_check_export"](self.notebook, path)
        self.assertFalse(self.recovered.exists())

    def test_loaded_origins_resources_and_equal_session_are_real(self):
        self.child('''
ns["abacus_start"](notebook_path=notebook, code_root=root, data_root=root.parent/"data",
                   output_root=root.parent/"outputs")
session, bootstrap, record = ns["_ABACUS_SESSION"], ns["_ABACUS_BOOTSTRAP"], ns["_ABACUS_LOAD_RECORD"]
assert len(record.modules) == len(tuple(path for path in bootstrap.SOURCE_PATHS if path.endswith(".py")))
for binding in record.modules:
    assert Path(binding.module.__file__).is_relative_to(root)
    assert binding.module.__spec__.origin == binding.origin
assert ns["abacus_load_config"]()[1]["selection"]["model_v1"] == ["CPIAUCSL", "UNRATE"]
for cell in document["cells"]:
    if cell["id"] == "abacus-start-v1": break
    if cell["cell_type"] == "code": exec(compile("".join(cell["source"]), "<rerun>", "exec"), ns)
ns["abacus_start"](notebook_path=notebook, code_root=root, data_root=root.parent/"data", output_root=root.parent/"outputs")
assert ns["_ABACUS_SESSION"] is session and ns["_ABACUS_BOOTSTRAP"] is bootstrap
assert ns["_ABACUS_LOAD_RECORD"] is record
assert not {"torch", "requests", "google.colab", "xgboost", "statsmodels", "_build_final"}.intersection(sys.modules)
''')

    def test_resource_only_edit_separates_default_roots_in_fresh_processes(self):
        default_start = '''
ns["__name__"], ns["__file__"] = "__main__", str(notebook.with_suffix(".py"))
cell = next(c for c in document["cells"] if c["id"] == "abacus-start-v1")
exec(compile("".join(cell["source"]), "<default roots>", "exec"), ns)
print(json.dumps({"root": str(ns["ABACUS_CODE_ROOT"]), "data": str(ns["ABACUS_DATA_ROOT"]),
                  "source": ns["_ABACUS_LOAD_RECORD"].source_sha256,
                  "resource": ns["_ABACUS_LOAD_RECORD"].resource_sha256}))
'''
        first = json.loads(self.child(default_start).stdout)
        doc = json.loads(self.notebook.read_bytes())
        path = "resources/evidence/snapshot.json"
        cell = next(c for c in doc["cells"] if c["id"] == self.api.file_cell_id(path))
        payload = self.api.parse_file_cell(source(cell))
        cell["source"] = self.api.render_file_cell(self.api.FilePayload(path, payload.content + b"\n"))
        self.notebook.write_text(json.dumps(doc))
        self.api.refresh_notebook_identities(self.notebook, expected_sha256=hashlib.sha256(self.notebook.read_bytes()).hexdigest())
        self.script.write_bytes(self.ns["abacus_export_bytes"](self.notebook.read_bytes()))
        second = json.loads(self.child(default_start).stdout)
        self.assertEqual(first["source"], second["source"])
        self.assertNotEqual(first["resource"], second["resource"])
        self.assertNotEqual(first["root"], second["root"])
        self.assertEqual(first["data"], second["data"])
        self.assertTrue(Path(first["root"]).is_dir() and Path(second["root"]).is_dir())

    def test_unknown_preload_is_not_purged_or_relabelled(self):
        self.child('''
from types import ModuleType
unknown = ModuleType("abacus_core")
sys.modules["abacus_core"] = unknown
try:
    ns["abacus_start"](notebook_path=notebook, code_root=root, data_root=root.parent/"data", output_root=root.parent/"outputs")
except ValueError as error:
    assert error.code == "RESTART_REQUIRED"
else: raise AssertionError("Unknown preload accepted")
assert sys.modules["abacus_core"] is unknown
assert ns["_ABACUS_SESSION"].record is None
''')

    def test_loaded_a_current_notebook_and_disk_b_reject_before_callbacks(self):
        self.child('''
import hashlib, os
ns["abacus_start"](notebook_path=notebook, code_root=root, data_root=root.parent/"data", output_root=root.parent/"outputs")
api, session = ns["_ABACUS_BOOTSTRAP"], ns["_ABACUS_SESSION"]
old_record, old_guard = ns["_ABACUS_LOAD_RECORD"], ns["abacus_guard"]
path = "src/abacus_core/provenance.py"
cell = next(c for c in document["cells"] if c["id"] == api.file_cell_id(path))
file = api.parse_file_cell("".join(cell["source"]))
changed = file.content + b"\\n# notebook and current disk B\\n"
cell["source"] = api.render_file_cell(api.FilePayload(path, changed)).splitlines(keepends=True)
notebook.write_text(json.dumps(document))
api.refresh_notebook_identities(notebook, expected_sha256=hashlib.sha256(notebook.read_bytes()).hexdigest())
current = api.parse_notebook(notebook.read_bytes())
os.chmod(root/path, 0o644)
(root/path).write_bytes(changed)
os.chmod(root/path, 0o444)
api.verify_materialization(current, root)
calls = []
for label in ("definitions", "child_fit"):
    try: session.checked_call(current, lambda: calls.append(label))
    except ValueError as error: assert error.code == "RESTART_REQUIRED"
    else: raise AssertionError("Loaded A was relabelled as B")
assert calls == [] and session.record is old_record
try:
    for c in json.loads(notebook.read_bytes())["cells"]:
        if c["id"] == "abacus-start-v1": break
        if c["cell_type"] == "code": exec(compile("".join(c["source"]), "<changed rerun>", "exec"), ns)
except (ValueError, RuntimeError) as error: assert "RESTART_REQUIRED" in str(error)
else: raise AssertionError("Changed bootstrap rerun accepted")
assert ns["abacus_guard"] is old_guard and session.record is old_record
''')

    def test_module_and_notebook_import_binding_mutations_reject(self):
        self.child('''
ns["abacus_start"](notebook_path=notebook, code_root=root, data_root=root.parent/"data", output_root=root.parent/"outputs")
import abacus_core.temporal as temporal
original = temporal.events_asof
temporal.events_asof = lambda *a: None
try: ns["abacus_guard"]()
except ValueError as error: assert error.code == "RESTART_REQUIRED"
else: raise AssertionError("Mutated module binding accepted")
temporal.events_asof = original
ns["abacus_guard"]()
ns["events_asof"] = original
ns["_ABACUS_IMPORT_BINDINGS"] = (("events_asof", original),)
ns["events_asof"] = lambda *a: None
try: ns["abacus_guard"]()
except RuntimeError as error: assert "RESTART_REQUIRED" in str(error)
else: raise AssertionError("Mutated notebook binding accepted")
''')

    def test_bootstrap_order_negative_even_with_equal_delivery_identity(self):
        doc = json.loads(self.notebook.read_bytes())
        index = next(i for i,c in enumerate(doc["cells"]) if c["id"] == self.api.file_cell_id("src/abacus_core/types.py"))
        cell = doc["cells"].pop(index)
        bootstrap = next(i for i,c in enumerate(doc["cells"]) if c["id"] == "abacus-bootstrap-v1")
        doc["cells"].insert(bootstrap + 1, cell)
        raw = json.dumps(doc).encode()
        self.assertEqual(self.api.parse_notebook(raw).manifest, self.delivery.manifest)
        with self.assertRaisesRegex(RuntimeError, "BOOTSTRAP_ORDER"):
            self.ns["abacus_validate_order"](raw)
        self.notebook.write_bytes(raw)
        self.assertIn("BOOTSTRAP_ORDER", self.command(["--abacus-materialize", self.recovered], expected=2).stderr)

    def test_kernel_argv_is_not_consumed(self):
        argv = ["ipykernel_launcher", "-f", "/kernel/connection.json", "--abacus-materialize", "decoy"]
        with patch.object(sys, "argv", list(argv)):
            prefix_namespace(self.notebook, namespace={"__name__": "__main__"})
            self.assertEqual(sys.argv, argv)
        self.assertFalse((self.root / "decoy").exists())

    def test_script_only_edit_fails_genuine_checker(self):
        self.script.write_bytes(self.script.read_bytes() + b"\n# export-only edit\n")
        self.assertIn("EXPORT_MISMATCH", self.command(["--abacus-check-export"], expected=2).stderr)

    def test_builder_free_helper_and_ordinary_edits_refresh_export_recover(self):
        for label in ("helper", "ordinary"):
            with self.subTest(label=label):
                before = self.notebook.read_bytes()
                doc = json.loads(before)
                if label == "helper":
                    cell = next(c for c in doc["cells"] if c["id"] == self.api.file_cell_id(self.api.HELPER_PATH))
                    file = self.api.parse_file_cell(source(cell))
                    cell["source"] = self.api.render_file_cell(self.api.FilePayload(file.path, file.content + b"\n# readable helper edit\n"))
                else:
                    cell = next(c for c in doc["cells"] if c["id"] == "cd019")
                    cell["source"] = source(cell) + "\n# ordinary code edit\n"
                raw_cell = {"cell_type": "raw", "id": "unowned-" + label,
                            "metadata": {"unowned": "preserve \\ and Unicode é"}, "source": ["RAW\n", "bytes"]}
                doc["cells"].append(raw_cell)
                edited = json.dumps(doc, ensure_ascii=False, indent=3).encode()
                self.notebook.write_bytes(edited)
                expected = hashlib.sha256(edited).hexdigest()
                self.command(["--abacus-refresh-identities", self.notebook, "--abacus-expected-sha256", expected])
                refreshed = self.notebook.read_bytes()
                changed_cells = {i for i,c in enumerate(doc["cells"])
                                 if c["id"] == self.api.MANIFEST_TAG or self.api.CFG_TAG in c["metadata"].get("tags", [])}
                def mask(raw):
                    text = raw.decode()
                    for i,(start,end) in sorted(self.api._source_spans(text).items(), reverse=True):
                        if i in changed_cells: text = text[:start] + '"DERIVED"' + text[end:]
                    return text
                self.assertEqual(mask(edited), mask(refreshed))
                self.assertEqual(json.loads(refreshed)["cells"][-1], raw_cell)
                prior_export = self.script.read_bytes()
                self.script.write_bytes(self.ns["abacus_export_bytes"](refreshed))
                if label == "helper":
                    diff = list(difflib.unified_diff(prior_export.decode().splitlines(),
                                                   self.script.read_text().splitlines()))
                    self.assertIn("+# readable helper edit", diff)
                    self.assertLess(len(diff), 100, "A helper line edit must remain an intelligible line diff")
                self.command(["--abacus-check-export"])
                recovered = self.root / ("recovered-" + label)
                self.command(["--abacus-materialize", recovered], stdlib=True)
                current = self.api.parse_notebook(refreshed)
                for file in current.files:
                    self.assertEqual((recovered / file.path).read_bytes(), file.content)

    def test_refresh_rejects_stale_expected_digest_without_writes(self):
        before = self.notebook.read_bytes()
        self.command(["--abacus-refresh-identities", self.notebook, "--abacus-expected-sha256", "0" * 64], expected=2)
        self.assertEqual(self.notebook.read_bytes(), before)

    def test_prior_export_refresh_does_not_execute_edited_helper(self):
        doc = json.loads(self.notebook.read_bytes())
        cell = next(c for c in doc["cells"] if c["id"] == self.api.file_cell_id(self.api.HELPER_PATH))
        payload = self.api.parse_file_cell(source(cell))
        changed = payload.content + b'\nraise AssertionError("edited helper executed")\n'
        cell["source"] = self.api.render_file_cell(self.api.FilePayload(payload.path, changed))
        self.notebook.write_text(json.dumps(doc))
        self.command(["--abacus-refresh-identities", self.notebook, "--abacus-expected-sha256",
                      hashlib.sha256(self.notebook.read_bytes()).hexdigest()], stdlib=True)
        self.assertEqual(self.api.parse_notebook(self.notebook.read_bytes()).file_table()[self.api.HELPER_PATH], changed)

    def test_helpers_make_no_key_network_install_or_model_attempts(self):
        self.child('''
import builtins, os, socket, subprocess
from unittest.mock import patch
attempts = []
original_import = builtins.__import__
original_environment = os._Environ.__getitem__
blocked = {"torch", "torch_geometric", "requests", "google", "xgboost", "statsmodels", "streamlit", "_build_final"}
def checked_import(name, *args, **kwargs):
    if name.split(".")[0] in blocked:
        attempts.append("import:" + name)
        raise AssertionError("Unexpected model/provider import")
    return original_import(name, *args, **kwargs)
def checked_environment(self, key):
    if key in {"FRED_API_KEY", "SEC_USER_AGENT", "OPENAI_API_KEY", "ANTHROPIC_API_KEY"}:
        attempts.append("key")
        raise AssertionError("Unexpected credential access")
    return original_environment(self, key)
def forbidden(*args, **kwargs):
    attempts.append("network_or_process")
    raise AssertionError("Unexpected network or subprocess")
with patch("builtins.__import__", checked_import), patch.object(os._Environ, "__getitem__", checked_environment), \\
     patch("socket.create_connection", forbidden), patch("socket.socket.connect", forbidden), \\
     patch("subprocess.Popen", forbidden):
    ns["abacus_materialize"](root, notebook_path=notebook)
    ns["abacus_self_test"](root, notebook_path=notebook)
    ns["abacus_check_export"](notebook, notebook.with_suffix(".py"))
assert attempts == []
assert not blocked.intersection(sys.modules)
''')

    def test_genuine_api_cli_repeat_equality_in_two_unrelated_cwds(self):
        raw = self.notebook.read_bytes()
        for number in (1, 2):
            cwd = self.root / f"cwd-{number}"
            cwd.mkdir()
            config = cwd / "empty.py"
            config.write_text("")
            (cwd / "jupyter_nbconvert_config.py").write_text('raise AssertionError("ambient configuration executed")\n')
            for repeat in (1, 2):
                with chdir(cwd):
                    self.assertEqual(self.ns["abacus_export_bytes"](raw), self.script.read_bytes())
                result = subprocess.run([sys.executable, "-I", "-B", "-m", "nbconvert", "--to", "script",
                                         "--stdout", "--config", str(config), str(self.notebook)],
                                        cwd=cwd, env={"JUPYTER_NO_CONFIG": "1", "JUPYTER_CONFIG_DIR": str(cwd / "config"),
                                                      "JUPYTER_DATA_DIR": str(cwd / "jupyter"), "IPYTHONDIR": str(cwd / "ipython")},
                                        capture_output=True, timeout=30)
                self.assertEqual(result.returncode, 0, result.stderr.decode())
                self.assertEqual(result.stdout, self.script.read_bytes(), (number, repeat))
        self.assertEqual(self.notebook.read_bytes(), raw)


class SynchronizerIntegrationTests(unittest.TestCase):
    setUp = DeliveryIntegrationTests.setUp

    def builder(self):
        path = NOTEBOOK.parent / "_build_final.py"
        spec = importlib.util.spec_from_file_location("_synchronizer_test", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module

    def authoring(self):
        root = self.root / "authoring"
        for file in self.delivery.files:
            path = root / file.path
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(file.content)
        snapshot = json.loads(self.delivery.file_table()["resources/evidence/snapshot.json"])
        for document in snapshot["documents"]:
            original = document["original"]
            data = (NOTEBOOK.parent.parent / original["path"]).read_bytes()
            self.assertEqual(hashlib.sha256(data).hexdigest(), original["sha256"])
            path = root / original["path"]
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
        shutil.copyfile(NOTEBOOK.parent / "_snapshot_evidence.py", root / "notebook/_snapshot_evidence.py")
        return root

    def arguments(self, root, selected="src/abacus_core/provenance.py"):
        return dict(notebook=self.notebook, source_root=root,
                    expected_notebook_sha256=hashlib.sha256(self.notebook.read_bytes()).hexdigest(),
                    expected_files={selected: hashlib.sha256(self.delivery.file_table()[selected]).hexdigest()})

    def test_canonical_version_rendering_and_cli_all_output_check(self):
        builder = self.builder()
        original = self.notebook.read_bytes()
        builder.build(notebook=self.notebook, check=True)
        for version in (None, "V1", "V2", "V3", "V4", "V5", None):
            rendered = builder.render(version, notebook=self.notebook)
            parsed = self.api.parse_notebook(nbformat.writes(rendered).encode())
            self.assertEqual(parsed.manifest, self.delivery.manifest)
            cfg = parsed.code[parsed.cfg_index]
            self.assertIn('VERSION = "' + (version or "V5") + '"', cfg)
        builder.main(["--notebook", str(self.notebook), "--all"])
        builder.main(["--notebook", str(self.notebook), "--all", "--check"])
        target = self.root / "explicit.ipynb"
        builder.main(["--notebook", str(self.notebook), "--version", "V2", "--output", str(target)])
        self.assertIn('VERSION = "V2"', self.api.parse_notebook(target.read_bytes()).code[self.delivery.cfg_index])
        self.assertEqual(self.notebook.read_bytes(), original)
        self.assertNotIn("CELLS", builder.__dict__)

    def test_selected_source_promotion_rechecks_and_preserves_other_cells(self):
        root = self.authoring()
        name = "src/abacus_core/provenance.py"
        before = self.notebook.read_bytes()
        local = root / name
        local.write_bytes(local.read_bytes() + b"\n# intentionally selected source edit\n")
        ambient = root / "src/abacus_core/temporal.py"
        ambient.write_bytes(ambient.read_bytes() + b"\n# unselected authoring edit\n")
        builder = self.builder()
        with patch.object(builder, "_recheck_snapshot", wraps=builder._recheck_snapshot) as check:
            builder.promote([name], **self.arguments(root))
        self.assertEqual(check.call_count, 2)
        current = self.api.parse_notebook(self.notebook.read_bytes())
        self.assertEqual(current.file_table()[name], local.read_bytes())
        self.assertEqual(current.file_table()["src/abacus_core/temporal.py"], self.delivery.file_table()["src/abacus_core/temporal.py"])
        self.assertEqual(current.manifest.resource_sha256, self.delivery.manifest.resource_sha256)
        changed = {self.api.file_cell_id(name), self.api.MANIFEST_TAG, "cd012"}
        self.assertEqual([c for c in json.loads(before)["cells"] if c["id"] not in changed],
                         [c for c in json.loads(self.notebook.read_bytes())["cells"] if c["id"] not in changed])

    def test_local_helper_edit_is_never_executed_by_promotion_or_evidence_recheck(self):
        root = self.authoring()
        name = self.api.HELPER_PATH
        local = root / name
        local.write_bytes(local.read_bytes() + b'\nraise AssertionError("edited helper executed")\n')
        self.builder().promote([name], **self.arguments(root, name))
        self.assertEqual(self.api.parse_notebook(self.notebook.read_bytes()).file_table()[name], local.read_bytes())

    def test_source_promotion_rejects_research_and_config_drift_preserving_edits(self):
        root = self.authoring()
        selected = "src/abacus_core/provenance.py"
        local = root / selected
        local.write_bytes(local.read_bytes() + b"\n# preserve selected local edit\n")
        before, local_before = self.notebook.read_bytes(), local.read_bytes()
        for name in ("research/exogenous_predictors_COMBINED_verified_2026-09-07.md",
                     "config/alfred_series.json", "resources/evidence/combined.excerpt.md"):
            path = root / name
            original = path.read_bytes()
            path.write_bytes(original + b"\n ")
            with self.assertRaisesRegex(ValueError, "snapshot recheck failed"):
                self.builder().promote([selected], **self.arguments(root))
            self.assertEqual(self.notebook.read_bytes(), before)
            self.assertEqual(local.read_bytes(), local_before)
            self.assertEqual(path.read_bytes(), original + b"\n ")
            path.write_bytes(original)  # This test owns its separate authoring fixture.

    def test_drift_between_rechecks_rejects_before_publication(self):
        root = self.authoring()
        selected = "src/abacus_core/provenance.py"
        local = root / selected
        local.write_bytes(local.read_bytes() + b"\n# retain local edit\n")
        before, local_before = self.notebook.read_bytes(), local.read_bytes()
        research = root / "research/exogenous_predictors_COMBINED_verified_2026-09-07.md"
        builder = self.builder()
        actual_check = builder._recheck_snapshot
        calls = []
        def drifting_check(*args):
            actual_check(*args)
            calls.append(1)
            if len(calls) == 1:
                research.write_bytes(research.read_bytes() + b"\n# concurrent fixture edit\n")
        with patch.object(builder, "_recheck_snapshot", drifting_check):
            with self.assertRaisesRegex(ValueError, "snapshot recheck failed"):
                builder.promote([selected], **self.arguments(root))
        self.assertEqual(self.notebook.read_bytes(), before)
        self.assertEqual(local.read_bytes(), local_before)
        self.assertTrue(research.read_bytes().endswith(b"# concurrent fixture edit\n"))

    def test_notebook_digest_and_base_conflicts_reject_without_replacing_edits(self):
        root = self.authoring()
        selected = "src/abacus_core/provenance.py"
        local = root / selected
        local.write_bytes(local.read_bytes() + b"\n# local edit\n")
        before = self.notebook.read_bytes()
        for arguments in (dict(self.arguments(root), expected_notebook_sha256="0"*64),
                          dict(self.arguments(root), expected_files={selected: "0"*64})):
            with self.assertRaises(ValueError):
                self.builder().promote([selected], **arguments)
            self.assertEqual(self.notebook.read_bytes(), before)
            self.assertTrue(local.read_bytes().endswith(b"# local edit\n"))

    def test_local_source_change_during_final_recheck_is_not_overwritten(self):
        root = self.authoring()
        name = "src/abacus_core/provenance.py"
        local = root / name
        local.write_bytes(local.read_bytes() + b"\n# first local edit\n")
        before = self.notebook.read_bytes()
        builder = self.builder()
        real_check = builder._recheck_snapshot
        calls = []
        def change_local(*args):
            real_check(*args)
            calls.append(1)
            if len(calls) == 2:
                local.write_bytes(local.read_bytes() + b"# concurrent local edit\n")
        with patch.object(builder, "_recheck_snapshot", change_local):
            with self.assertRaisesRegex(ValueError, "Concurrent local source change"):
                builder.promote([name], **self.arguments(root))
        self.assertEqual(self.notebook.read_bytes(), before)
        self.assertTrue(local.read_bytes().endswith(b"# concurrent local edit\n"))


if __name__ == "__main__":
    unittest.main()
