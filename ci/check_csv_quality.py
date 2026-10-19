"""Offline CSV gate. Provision requirements-csv-quality.lock before running.

The public CLI requires absolute --notebook, --script, --data-root and
--scratch-root. Scratch must be new; validation never writes into the checkout.
Exit 0 means every entry passed, 1 means invalid/unsupported data, and 2 means
setup/export failure. Consistency does not establish provider qualification or
verify undistributed research originals. Acquisition code hashes are archival.
"""
from __future__ import annotations

import argparse
import base64
from collections.abc import Iterator, Mapping
from contextlib import contextmanager, redirect_stderr, redirect_stdout
from dataclasses import dataclass
import hashlib
import importlib
import importlib.metadata
import importlib.util
import io
import json
import os
from pathlib import Path
import re
import stat
import subprocess
import sys
from types import CodeType
from typing import TYPE_CHECKING, cast

if TYPE_CHECKING:
    from abacus_core.cache import Snapshot
    from abacus_core.series import SeriesContract, SeriesRegistry
    from abacus_core.types import SelectionPurpose

type JSON = None | bool | int | float | str | list[JSON] | dict[str, JSON]
PURPOSES = ("model_v1", "cadence_probes")
HEX = re.compile(r"[0-9a-f]{64}")
NOTEBOOK_LIMIT = 8 * 1024 * 1024
LEGACY_DERIVED_FILES = frozenset({
    "derived/master_events.csv",
    "derived/master_events.manifest.json",
    "derived/master_features_model-v1-monthly-provisional-v1.csv",
    "derived/master_features_model-v1-monthly-provisional-v1.manifest.json",
})
ACTIVE_DERIVED_FILES = frozenset({
    "derived-v5/master_events.csv",
    "derived-v5/master_events.manifest.json",
    "derived-v5/master_features_source-preview-v5-monthly-native-level-v1.csv",
    "derived-v5/master_features_source-preview-v5-monthly-native-level-v1.manifest.json",
})
DERIVED_FILES = LEGACY_DERIVED_FILES | ACTIVE_DERIVED_FILES
# Restated here, not imported: this gate holds its expectations independently of
# the code it audits. V4 is V3's source-preview mode plus the V2 lag declarations.
SOURCE_PREVIEW_SCHEMAS = frozenset({
    "abacus-macro-data-contract-v3", "abacus-macro-data-contract-v4",
})
HISTORICAL_RESOURCE_ROOT = "resources/history/dm1-v1"
LEGACY_REQUEST = {"observation_start": "1990-01-01", "observation_end": "2024-12-31"}
_SELF = Path(__file__).resolve()


class GateError(ValueError):
    def __init__(self, code: str, role: str = "setup") -> None:
        self.code, self.role = code, role
        super().__init__(code)


def require(condition: bool, code: str, role: str = "setup") -> None:
    if not condition:
        raise GateError(code, role)


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def obj(value: object) -> dict[str, JSON]:
    require(type(value) is dict, "INVALID_RESOURCES", "resources")
    return cast(dict[str, JSON], value)


def array(value: object) -> list[JSON]:
    require(type(value) is list, "INVALID_RESOURCES", "resources")
    return cast(list[JSON], value)


def absolute(value: str) -> Path:
    path = Path(value)
    require(path.is_absolute() and ".." not in path.parts and "\x00" not in value,
            "UNSAFE_PATH")
    # Reject symlink aliases instead of silently resolving user input to a new root.
    for parent in (path, *path.parents):
        require(not parent.is_symlink(), "UNSAFE_PATH")
    return path


def read_file(path: Path, limit: int = NOTEBOOK_LIMIT) -> bytes:
    absolute(str(path))
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    try:
        before = os.fstat(fd)
        require(stat.S_ISREG(before.st_mode) and before.st_size <= limit, "UNSAFE_PATH")
        with os.fdopen(os.dup(fd), "rb") as stream:
            data = stream.read(limit + 1)
        after = os.fstat(fd)
        require(len(data) == before.st_size and len(data) <= limit and
                (before.st_size, before.st_mtime_ns, before.st_ctime_ns) ==
                (after.st_size, after.st_mtime_ns, after.st_ctime_ns), "INPUT_CHANGED")
        return data
    finally:
        os.close(fd)


class OfflineGuard:
    """Focused attempt guard, not a sandbox for hostile Python code.

    Audit observations survive caught exceptions. A sys.monitoring callback
    observes the canonical provider/key seams before they can run, in every
    thread; network and subprocess audit hooks are independent of it.
    """

    def __init__(self) -> None:
        self.attempts: set[str] = set()
        self.active = False

    def deny(self, code: str) -> None:
        self.attempts.add(code)
        raise GateError(code)

    def audit(self, event: str, args: tuple[object, ...]) -> None:
        # id() raises an audit event, and the replay calls it ~180 million times
        # (cycle checks, deepcopy memo). No branch below matches it, so leaving
        # first changes nothing except the cost of those calls.
        if event == "builtins.id" or not self.active:
            return
        if event in {"socket.connect", "socket.connect_ex", "socket.getaddrinfo",
                     "socket.gethostbyname", "socket.gethostbyaddr", "socket.sendto",
                     "socket.bind", "http.client.connect", "http.client.send"}:
            self.deny("FORBIDDEN_NETWORK_ATTEMPT")
        if event.startswith(("subprocess.", "os.exec", "os.posix_spawn")) or event == "os.system":
            self.deny("FORBIDDEN_PROCESS_ATTEMPT")
        if event == "open" and args and isinstance(args[0], (str, bytes)):
            name = os.fsdecode(args[0]).replace("\\", "/")
            parts = name.split("/")
            if any(p == ".env" or p.startswith(".env.") or p in
                   {".netrc", ".aws", ".ssh", "credentials", "application_default_credentials.json"}
                   for p in parts):
                self.deny("FORBIDDEN_CREDENTIAL_ATTEMPT")
        if event == "import" and args and isinstance(args[0], str):
            module = args[0].split(".")[0]
            if module in {"torch", "tensorflow", "sklearn", "xgboost", "lightgbm", "statsmodels"}:
                self.deny("FORBIDDEN_MODEL_ATTEMPT")
            if module in {"requests", "httpx", "fredapi", "openai", "anthropic", "keyring", "dotenv"}:
                self.deny("FORBIDDEN_PROVIDER_ATTEMPT")

    _PROVIDER_NAMES = frozenset({
        "_read_fred_key", "_key_from", "_fetch_json", "_requests_get", "fred_get_json",
        "fetch_alfred_events", "fetch_alfred_panel", "acquire", "fetch", "fetch_panel",
    })
    _MODEL_NAMES = frozenset({"fit", "fit_transform", "partial_fit"})

    def seam(self, module: str, code: CodeType) -> str | None:
        """The denial code for a call into a provider/key/model seam, else None."""
        name = code.co_name
        if module == "abacus_core.alfred" and (
                name in self._PROVIDER_NAMES or code.co_qualname.startswith("AlfredClient.")):
            return "FORBIDDEN_PROVIDER_ATTEMPT"
        if module == "abacus_core.transport" and code.co_qualname == "RequestsTransport.get":
            return "FORBIDDEN_PROVIDER_ATTEMPT"
        if name in self._MODEL_NAMES:
            return "FORBIDDEN_MODEL_ATTEMPT"
        return None

    def _could_be_seam(self, code: CodeType) -> bool:
        # Whether any module name could make this code object a seam. The answer
        # depends on the code object alone, so a False here is permanent.
        return (code.co_name in self._PROVIDER_NAMES or code.co_name in self._MODEL_NAMES
                or code.co_qualname.startswith("AlfredClient.")
                or code.co_qualname == "RequestsTransport.get")

    def started(self, code: CodeType, offset: int) -> object:
        """sys.monitoring PY_START callback: runs before the function body.

        A per-call Python profile hook made every one of the replay's ~2 billion
        calls pay for this check. Monitoring lets a code object that can never be
        a seam switch its own event off after the first call, so only candidate
        names keep reporting, and those are still checked on every call.
        """
        if not self._could_be_seam(code):
            return sys.monitoring.DISABLE
        module = sys._getframe(1).f_globals.get("__name__", "")
        denial = self.seam(module, code)
        if denial is not None:
            self.deny(denial)
        return None

    @contextmanager
    def watching(self) -> Iterator[OfflineGuard]:
        environment_type = type(os.environ)
        previous_get = environment_type.__getitem__
        monitoring = sys.monitoring
        tool = next(i for i in range(6) if monitoring.get_tool(i) is None)

        def guarded_get(environment: os._Environ[str], key: str) -> str:
            if re.search(r"(?:API.?KEY|FRED|TOKEN|SECRET|PASSWORD|CREDENTIAL)", key, re.I):
                self.deny("FORBIDDEN_CREDENTIAL_ATTEMPT")
            return previous_get(environment, key)

        sys.addaudithook(self.audit)
        self.active = True
        setattr(environment_type, "__getitem__", guarded_get)
        monitoring.use_tool_id(tool, "abacus-offline-guard")
        monitoring.register_callback(tool, monitoring.events.PY_START, self.started)
        # Forget switch-offs left by an earlier guard before this one starts.
        monitoring.restart_events()
        monitoring.set_events(tool, monitoring.events.PY_START)
        try:
            yield self
        finally:
            monitoring.set_events(tool, 0)
            monitoring.register_callback(tool, monitoring.events.PY_START, None)
            monitoring.free_tool_id(tool)
            setattr(environment_type, "__getitem__", previous_get)
            self.active = False
            if self.attempts:
                raise GateError(sorted(self.attempts)[0]) from None


def isolated_environment(root: Path) -> dict[str, str]:
    return {
        "PATH": os.defpath, "PYTHONDONTWRITEBYTECODE": "1",
        "JUPYTER_NO_CONFIG": "1", "JUPYTER_CONFIG_DIR": str(root / "config"),
        "JUPYTER_CONFIG_PATH": str(root / "config"),
        "JUPYTER_DATA_DIR": str(root / "jupyter"), "JUPYTER_PATH": str(root / "jupyter"),
        "JUPYTER_RUNTIME_DIR": str(root / "runtime"), "JUPYTER_PREFER_ENV_PATH": "1",
        "XDG_CONFIG_HOME": str(root / "config"), "XDG_DATA_HOME": str(root / "data"),
        "XDG_CACHE_HOME": str(root / "cache"), "IPYTHONDIR": str(root / "ipython"),
        "TMPDIR": str(root), "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1",
    }


def genuine_export(notebook: Path, script: Path) -> dict[str, JSON]:
    """Use the provisioned exporter, pinned versions and wheel-record templates."""
    for package, version in (("nbconvert", "7.17.1"), ("nbformat", "5.10.4")):
        require(importlib.metadata.version(package) == version, "EXPORTER_VERSION_MISMATCH")
    distribution = importlib.metadata.distribution("nbconvert")
    records = {Path(str(distribution.locate_file(f))).resolve(): f for f in distribution.files or ()}

    def verify_record(path: Path) -> None:
        require(path in records, "NONSTOCK_EXPORTER")
        digest = records[path].hash
        require(digest is not None and digest.mode == "sha256", "NONSTOCK_EXPORTER")
        assert digest is not None
        actual = base64.urlsafe_b64encode(hashlib.sha256(read_file(path)).digest()).decode().rstrip("=")
        require(actual == digest.value, "NONSTOCK_EXPORTER")

    code_records = [p for p, record in records.items() if str(record).startswith(("nbconvert/exporters/", "nbconvert/filters/"))
                    and str(record).endswith(".py")]
    require(bool(code_records), "NONSTOCK_EXPORTER")
    for path in code_records:
        verify_record(path)
    nbformat = importlib.import_module("nbformat")
    exporter_module = importlib.import_module("nbconvert.exporters")
    traitlets = importlib.import_module("traitlets.config")
    original = read_file(notebook)
    node = nbformat.reads(original.decode("utf-8"), as_version=4)
    nbformat.validate(node)
    require(all(c.get("execution_count") is None and not c.get("outputs") for c in node.cells),
            "NOTEBOOK_OUTPUTS_PRESENT")
    require(len({c.id for c in node.cells}) == len(node.cells), "INVALID_NOTEBOOK")
    before = json.dumps(node, sort_keys=True)
    stock = (Path(sys.prefix) / "share/jupyter/nbconvert/templates").resolve()
    exporter = exporter_module.PythonExporter(config=traitlets.Config(),
        template_paths=[str(stock / "python"), str(stock / "base"), str(stock)],
        extra_template_basedirs=[], extra_template_paths=[])
    require(exporter.template_name == "python" and exporter.template_file == "index.py.j2" and
            not any(type(p).__name__ == "ExecutePreprocessor" and p.enabled for p in exporter._preprocessors),
            "UNSAFE_EXPORTER")
    body, resources = exporter.from_notebook_node(node)
    require(resources["output_extension"] == ".py" and json.dumps(node, sort_keys=True) == before,
            "UNSAFE_EXPORTER")
    templates = list(exporter.environment.cache.values())
    require(bool(templates), "UNSAFE_EXPORTER")
    for template in templates:
        path = Path(template.filename).resolve()
        require(path.is_relative_to(stock) and path in records, "NONSTOCK_TEMPLATE")
        verify_record(path)
    encoded = body.encode("utf-8")
    require(read_file(notebook) == original, "INPUT_CHANGED")
    require(encoded == read_file(script), "EXPORT_MISMATCH")
    compile(encoded, "<verified-export>", "exec")
    return {"notebook_sha256": sha(original), "script_sha256": sha(encoded)}


def child(phase: str, args: list[str], scratch: Path) -> dict[str, JSON]:
    result = subprocess.run([sys.executable, "-I", "-B", str(_SELF), "--_phase", phase, *args],
        cwd=scratch, env=isolated_environment(scratch), capture_output=True, timeout=3300, check=False)
    require(result.returncode in (0, 1, 2), "CHILD_FAILED")
    try:
        report = obj(json.loads(result.stdout))
    except (ValueError, UnicodeError):
        raise GateError("CHILD_FAILED") from None
    require(report.get("exit") == result.returncode, "CHILD_FAILED")
    if result.returncode == 2:
        code = report.get("code")
        require(isinstance(code, str) and re.fullmatch(r"[A-Z_]{1,64}", code) is not None, "CHILD_FAILED")
        raise GateError(str(code))
    return report


@dataclass(frozen=True)
class Prepared:
    notebook: Path
    script: Path
    scratch: Path
    project_root: Path
    notebook_sha256: str
    script_sha256: str

    def arguments(self) -> list[str]:
        return [str(self.notebook), str(self.script), str(self.project_root),
                self.notebook_sha256, self.script_sha256]


def prepare_delivery(notebook: Path, script: Path, scratch: Path) -> Prepared:
    for path in (notebook, script, scratch):
        absolute(str(path))
    require(script == notebook.with_suffix(".py"), "NOTEBOOK_SCRIPT_SIBLINGS_REQUIRED")
    require(not any(p.is_relative_to(scratch) for p in (notebook, script, _SELF)), "OVERLAPPING_ROOTS")
    require(not scratch.exists() and scratch.parent.is_dir(), "SCRATCH_MUST_BE_NEW")
    scratch.mkdir(mode=0o700)
    report = child("export", [str(notebook), str(script)], scratch)
    prepared = Prepared(notebook, script, scratch, _SELF.parent.parent,
                        str(report["notebook_sha256"]), str(report["script_sha256"]))
    return prepared


@dataclass(frozen=True)
class Resources:
    registry: SeriesRegistry
    contract: SeriesContract
    documents: Mapping[str, str]
    resource_sha256: str
    config_sha256: str
    root: Path

    @property
    def schema(self) -> str:
        return cast(str, self.contract["schema"])

    @property
    def selected_ids(self) -> tuple[str, ...]:
        return tuple(self.contract["selection"]["model_v1"])


def _resource_files(root: Path) -> tuple[object, ...]:
    from abacus_core.delivery import FilePayload
    from abacus_core.source_resources import SOURCE_RESOURCE_PATHS

    return tuple(FilePayload(path, read_file(root / path)) for path in SOURCE_RESOURCE_PATHS)


def resource_set(root: Path):
    from abacus_core.source_resources import SourceResourceSet, SourceResourceError

    try:
        return SourceResourceSet.from_files(_resource_files(root))
    except SourceResourceError:
        raise GateError("INVALID_RESOURCES", "resources") from None


def load_resources(
    root: Path, resource_sha256: str, *, resource_root: Path | None = None,
    validate_full: bool = False,
) -> Resources:
    from abacus_core.series import canonical_config_digest, load_series_config
    from abacus_core.types import decode_json

    root = root if resource_root is None else resource_root
    require(resource_set(root).resource_sha256 == resource_sha256,
            "RESOURCE_COMMITMENT_MISMATCH", "resources")
    snapshot = obj(decode_json(read_file(root / "resources/evidence/snapshot.json")))
    require(snapshot.get("schema") == "abacus-evidence-snapshot-v1" and
            snapshot.get("kind") == "labeled_excerpts_not_full_documents", "INVALID_RESOURCES", "resources")

    def committed(record: dict[str, JSON], expected: str) -> bytes:
        require(record.get("path") == expected, "INVALID_RESOURCES", "resources")
        data = read_file(root / expected)
        require(len(data) == record.get("byte_length") and sha(data) == record.get("sha256"),
                "RESOURCE_COMMITMENT_MISMATCH", "resources")
        return data

    configs = array(snapshot["config_files"])
    require(len(configs) == 2, "INVALID_RESOURCES", "resources")
    for record, path in zip(configs, ("config/alfred_series.json", "config/macro_data_contract.json"), strict=True):
        committed(obj(record), path)
    documents: dict[str, str] = {}
    for item in array(snapshot["documents"]):
        document = obj(item)
        name = document.get("name")
        require(name in ("combined", "companion") and name not in documents, "INVALID_RESOURCES", "resources")
        name = str(name)
        data = committed(obj(document["excerpt"]), f"resources/evidence/{name}.excerpt.md")
        original = obj(document["original"])
        require(isinstance(original.get("sha256"), str) and HEX.fullmatch(str(original["sha256"])) is not None,
                "INVALID_RESOURCES", "resources")
        # Only the distributed excerpt slices can be checked here; never read the original path.
        spans: list[bytes] = []
        previous_source = previous_excerpt = 0
        for entry in array(document["spans"]):
            span = obj(entry)
            values = [span.get(k) for k in ("excerpt_byte_start", "excerpt_byte_end", "source_byte_start", "source_byte_end")]
            require(all(type(v) is int for v in values), "INVALID_RESOURCES", "resources")
            begin, end, source_begin, source_end = cast(list[int], values)
            require(previous_excerpt <= begin < end <= len(data) and previous_source <= source_begin < source_end and
                    source_end <= cast(int, original["byte_length"]) and end - begin == source_end - source_begin and
                    sha(data[begin:end]) == span.get("sha256"), "RESOURCE_COMMITMENT_MISMATCH", "resources")
            previous_source, previous_excerpt = source_end, end
            spans.append(data[begin:end])
        for locator, indexes in obj(document["locators"]).items():
            expected: list[JSON] = [i for i, span in enumerate(spans) if locator in span.decode("utf-8")]
            require(bool(expected) and indexes == expected, "RESOURCE_COMMITMENT_MISMATCH", "resources")
        documents[name] = data.decode("utf-8")
    require(set(documents) == {"combined", "companion"}, "INVALID_RESOURCES", "resources")
    registry, contract = load_series_config(root, evidence_documents=documents)
    if validate_full:
        for item in array(snapshot["documents"]):
            document = obj(item)
            original = obj(document["original"])
            original_path = original.get("path")
            require(type(original_path) is str and str(original_path).startswith("research/"),
                    "INVALID_RESOURCES", "resources")
            original_bytes = read_file(root / str(original_path))
            require(len(original_bytes) == original.get("byte_length") and
                    sha(original_bytes) == original.get("sha256"),
                    "RESOURCE_COMMITMENT_MISMATCH", "resources")
            for entry in array(document["spans"]):
                span = obj(entry)
                begin, end = span.get("source_byte_start"), span.get("source_byte_end")
                require(type(begin) is int and type(end) is int and begin < end and
                        sha(original_bytes[begin:end]) == span.get("sha256"),
                        "RESOURCE_COMMITMENT_MISMATCH", "resources")
        full_registry, full_contract = load_series_config(root)
        require(canonical_config_digest(full_registry, full_contract) ==
                canonical_config_digest(registry, contract), "RESOURCE_COMMITMENT_MISMATCH", "resources")
    digest = canonical_config_digest(registry, contract)
    selected = tuple(contract["selection"]["model_v1"])
    require(digest == snapshot.get("canonical_config_sha256") and len(registry["series"]) == snapshot.get("registry_count") and
            len(contract["excluded_inputs"]) == snapshot.get("exclusion_count"), "INVALID_RESOURCES", "resources")
    if contract["schema"] in SOURCE_PREVIEW_SCHEMAS:
        require(len(registry["series"]) == 33 and selected == tuple(row["id"] for row in registry["series"]),
                "INVALID_RESOURCES", "resources")
        require(tuple(contract["selection"]["cadence_probes"]) == (), "INVALID_RESOURCES", "resources")
    else:
        require(selected == ("CPIAUCSL", "UNRATE"), "INVALID_RESOURCES", "resources")
    return Resources(registry, contract, documents, resource_sha256, digest, root)


@dataclass(frozen=True)
class Runtime:
    resources: Resources
    historical_resources: Resources | None
    commitments: Mapping[Path, str]
    project_root: Path
    historical_error: str | None = None

    def validate(self, root: Path, *, require_derived: bool = False) -> dict[str, JSON]:
        self.verify_inputs()
        result = validate_catalog(
            root, self.resources, self.project_root,
            historical_resources=self.historical_resources,
            historical_error=self.historical_error,
            require_derived=require_derived,
        )
        self.verify_inputs()
        return result

    def verify_inputs(self) -> None:
        require(all(sha(read_file(path)) == digest for path, digest in self.commitments.items()),
                "INPUT_CHANGED")


def load_runtime(prepared: Prepared) -> Runtime:
    notebook_bytes = read_file(prepared.notebook)
    require(sha(notebook_bytes) == prepared.notebook_sha256 and
            sha(read_file(prepared.script)) == prepared.script_sha256, "INPUT_CHANGED")
    require(not any(n == "abacus_core" or n.startswith("abacus_core.") or n.startswith("abacus_")
                    for n in sys.modules), "PRELOADED_CORE")
    # Import the checkout's shared reader, never execute notebook/script cells.
    root = absolute(str(prepared.project_root))
    require(root == _SELF.parent.parent, "WRONG_PROJECT_ROOT")
    package = root / "src/abacus_core"
    sources = tuple(sorted(package.glob("*.py")))
    require(bool(sources), "MISSING_CORE")
    commitments = {path: sha(read_file(path)) for path in sources}
    for relative in ("model/__init__.py", "model/cpi_history.py"):
        path = package / relative
        if path.exists():
            commitments[path] = sha(read_file(path))
    sys.path.insert(0, str(root / "src"))
    from abacus_core import cache

    require(Path(cast(str, cache.__file__)).parent == package, "WRONG_CORE_ORIGIN")
    active_set = resource_set(root)
    commitments.update({root / item.path: sha(item.content) for item in active_set.files})
    policy = root / "config/feature_policy.json"
    if policy.exists():
        commitments[policy] = sha(read_file(policy))
    commitments.update({prepared.notebook: prepared.notebook_sha256,
                        prepared.script: prepared.script_sha256})
    resources = load_resources(root, active_set.resource_sha256)
    history_root = root / HISTORICAL_RESOURCE_ROOT
    historical_resources: Resources | None = None
    historical_error: str | None = None
    if history_root.exists():
        try:
            history_set = resource_set(history_root)
            historical_resources = load_resources(
                root, history_set.resource_sha256, resource_root=history_root, validate_full=True
            )
            commitments.update({history_root / item.path: sha(item.content) for item in history_set.files})
            for relative in ("config/feature_policy.json",
                             "research/exogenous_predictors_COMBINED_verified_2026-09-07.md",
                             "research/predictor_curation_companion_2026-09-08.md"):
                path = history_root / relative
                require(path.is_file() and not path.is_symlink(), "INVALID_RESOURCES", "resources")
                commitments[path] = sha(read_file(path))
            from abacus_core import materialize
            materialize._strict_policy(
                history_root, historical_resources.registry, historical_resources.contract,
                historical_resources.config_sha256,
            )
        except Exception:
            historical_error = "UNRESOLVED_RESOURCES"
    elif resources.schema not in SOURCE_PREVIEW_SCHEMAS:
        # Before the v3 promotion, the checked-in source set is also the
        # historical source set.  Once v3 is active, old bytes must be pinned
        # under the explicit history root and are never inferred from current.
        historical_resources = resources
    runtime = Runtime(resources, historical_resources, commitments, root, historical_error)
    runtime.verify_inputs()
    return runtime


def outcome(dataset: str, entry: str, role: str, code: str) -> dict[str, JSON]:
    return {"dataset": dataset, "entry": entry, "role": role, "code": code}


def inventory(root: Path) -> tuple[set[str], list[dict[str, JSON]]]:
    """Bounded no-follow filesystem inventory; CSV decoding belongs to SnapshotStore."""
    entries: set[str] = set()
    issues: list[dict[str, JSON]] = []
    absolute(str(root))
    if not root.exists():
        return entries, issues

    def walk(directory: int, prefix: str, depth: int) -> None:
        require(depth <= 8, "LIMIT_EXCEEDED", "root")
        with os.scandir(directory) as scan:
            names: list[str] = []
            for item in scan:
                require(len(names) < 4096 and len(entries) + len(names) < 20000, "LIMIT_EXCEEDED", "root")
                names.append(item.name)
        for name in sorted(names):
            relative = prefix + name
            entries.add(relative)
            try:
                info = os.stat(name, dir_fd=directory, follow_symlinks=False)
            except OSError:
                issues.append(outcome("inventory", "entry", "root", "UNREADABLE"))
                continue
            if stat.S_ISLNK(info.st_mode) or not (stat.S_ISDIR(info.st_mode) or stat.S_ISREG(info.st_mode)):
                issues.append(outcome("inventory", "entry", "root", "UNSAFE_PATH"))
                continue
            known_directory = relative in {"alfred", "_raw", "_raw/alfred", "alfred/.writer", "derived", "derived-v5"} or any(
                relative in {f"alfred/{p}", f"alfred/{p}/snapshots"} or
                re.fullmatch(rf"alfred/{p}/snapshots/[0-9a-f]{{64}}", relative) for p in PURPOSES)
            known_file = relative in {"README.md", "cpi-lookback.json"} or relative in DERIVED_FILES or re.fullmatch(r"_raw/alfred/[0-9a-f]{64}\.body", relative) or any(
                relative in {f"alfred/{p}/selection.csv", f"alfred/.writer/{p}.lock"} or
                re.fullmatch(rf"alfred/{p}/snapshots/[0-9a-f]{{64}}/(manifest|observations|receipts)\.csv", relative)
                for p in PURPOSES)
            is_dir = stat.S_ISDIR(info.st_mode)
            if not (known_directory if is_dir else known_file):
                code = "UNKNOWN_CSV" if name.lower().endswith(".csv") else "ORPHANED_STORE"
                issues.append(outcome("inventory", "entry", "root", code))
            if is_dir:
                try:
                    child_fd = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_DIRECTORY, dir_fd=directory)
                    try:
                        walk(child_fd, relative + "/", depth + 1)
                    finally:
                        os.close(child_fd)
                except OSError:
                    issues.append(outcome("inventory", "entry", "root", "UNREADABLE"))

    fd = os.open(root, os.O_RDONLY | os.O_NOFOLLOW | os.O_DIRECTORY)
    try:
        walk(fd, "", 0)
    finally:
        os.close(fd)
    return entries, issues


def _historical_derived_pair(
    root: Path, resources: Resources, snapshot_resources: Mapping[str, tuple[str, str]]
) -> None:
    """Read retained masters against their own manifest identity only.

    Historical bytes are an archival record.  The current source, policy, and
    code are deliberately not used to reconstruct them.
    """
    from abacus_core import derived, materialize

    directory = root / "derived"
    event_csv = directory / "master_events.csv"
    event_manifest_path = directory / "master_events.manifest.json"
    feature_csv = directory / "master_features_model-v1-monthly-provisional-v1.csv"
    feature_manifest_path = directory / "master_features_model-v1-monthly-provisional-v1.manifest.json"
    try:
        event_manifest = derived._read_manifest(read_file(event_manifest_path))
        feature_manifest = derived._read_manifest(read_file(feature_manifest_path))
        if event_manifest.dataset != "master_events" or feature_manifest.dataset != "master_features":
            raise derived.DerivedIntegrityError("Historical master dataset is invalid.")
        if event_manifest.derivation_identity.source_snapshots != feature_manifest.derivation_identity.source_snapshots:
            raise derived.DerivedIntegrityError("Historical master source provenance differs.")
        if any(item.source != "ALFRED" for item in event_manifest.derivation_identity.source_snapshots):
            raise derived.DerivedIdentityMismatch("Historical master source provider is not retained.")
        historical_key = (resources.config_sha256, resources.resource_sha256)
        if any(snapshot_resources.get(item.snapshot_id) != historical_key
               for item in event_manifest.derivation_identity.source_snapshots):
            raise derived.DerivedIdentityMismatch("Historical master source snapshot is not retained.")
        if any(
            manifest.fixture
            or manifest.development_status != "provisional_development"
            or manifest.training_approved
            for manifest in (event_manifest, feature_manifest)
        ):
            raise derived.DerivedContractError("Historical master publication status is invalid.")
        policy_payload, policy, _ = materialize._strict_policy(
            resources.root, resources.registry, resources.contract, resources.config_sha256
        )
        binding_config_sha256 = materialize._framed_digest(
            materialize._BINDING_DIGEST_DOMAIN,
            [resources.config_sha256.encode("ascii"), materialize._canonical(policy_payload)],
        )
        if (
            event_manifest.derivation_identity.config_sha256 != binding_config_sha256
            or event_manifest.derivation_identity.policy_sha256 != derived._events_policy_hash(
                event_manifest.derivation_identity.policy_id
            )
        ):
            raise derived.DerivedIdentityMismatch("Historical event identity is not retained.")
        if (
            feature_manifest.policy_id != policy.policy_id
            or feature_manifest.derivation_identity.config_sha256 != binding_config_sha256
            or feature_manifest.derivation_identity.policy_sha256 != derived._policy_hash(policy)
        ):
            raise derived.DerivedIdentityMismatch("Historical feature policy identity is stale.")
        derived.load_master_events(event_csv, event_manifest_path,
                                   expected_identity=event_manifest.derivation_identity)
        derived.load_master_features(feature_csv, feature_manifest_path, policy=policy,
                                      expected_identity=feature_manifest.derivation_identity)
    except (KeyError, TypeError, ValueError, derived.DerivedError):
        raise


def _validate_derived_pair(
    project_root: Path, root: Path, *, active: bool, resources: Resources | None,
    snapshot_resources: Mapping[str, tuple[str, str]], snapshot: Snapshot | None = None,
) -> str:
    from abacus_core import derived, materialize
    from abacus_core.cache import SnapshotError

    if not active:
        if resources is None:
            return "DERIVED_HISTORICAL_RESOURCES"
        try:
            _historical_derived_pair(root, resources, snapshot_resources)
        except derived.DerivedIdentityMismatch:
            return "DERIVED_STALE"
        except (derived.DerivedIntegrityError, derived.DerivedContractError, SnapshotError, KeyError, TypeError, ValueError):
            return "DERIVED_INVALID"
        return "ACCEPTED"
    try:
        # This path checks both manifests, all CSV bytes, and exact direct
        # reconstruction through the current materializer.
        materialize.load_published_features(
            project_root, data_root=root, output_root=root / "derived-v5", snapshot=snapshot
        )
    except derived.DerivedIdentityMismatch:
        return "DERIVED_STALE"
    except derived.PipelineEqualityError:
        return "DERIVED_PIPELINE_MISMATCH"
    except (derived.DerivedIntegrityError, derived.DerivedContractError, SnapshotError):
        return "DERIVED_INVALID"
    except materialize.MaterializationError:
        return "DERIVED_INVALID"
    return "ACCEPTED"


def validate_derived(
    project_root: Path, root: Path, entries: set[str], resources: Resources,
    historical_resources: Resources | None, historical_error: str | None,
    snapshot_resources: Mapping[str, tuple[str, str]], *, require_derived: bool = False,
    selected_snapshot: Snapshot | None = None,
) -> list[dict[str, JSON]]:
    """Validate the active pair and any retained legacy pair independently."""
    results: list[dict[str, JSON]] = []
    legacy_present = entries & LEGACY_DERIVED_FILES
    active_present = entries & ACTIVE_DERIVED_FILES
    if legacy_present and legacy_present != LEGACY_DERIVED_FILES:
        results.append(outcome("derived", "historical", "masters", "DERIVED_INCOMPLETE"))
    elif legacy_present == LEGACY_DERIVED_FILES:
        legacy_resources = historical_resources
        if historical_error is not None:
            results.append(outcome("derived", "historical", "resources", historical_error))
        else:
            results.append(outcome(
                "derived", "historical", "masters",
                _validate_derived_pair(project_root, root, active=False,
                                        resources=legacy_resources, snapshot_resources=snapshot_resources),
            ))
    if active_present and active_present != ACTIVE_DERIVED_FILES:
        results.append(outcome("derived", "active", "masters", "DERIVED_INCOMPLETE"))
    elif active_present == ACTIVE_DERIVED_FILES:
        results.append(outcome(
            "derived", "active", "masters",
            _validate_derived_pair(project_root, root, active=True,
                                    resources=resources, snapshot_resources=snapshot_resources,
                                    snapshot=selected_snapshot),
        ))
    required = ACTIVE_DERIVED_FILES if resources.schema in SOURCE_PREVIEW_SCHEMAS else LEGACY_DERIVED_FILES
    if require_derived and not (required <= entries) and not (
        (required == ACTIVE_DERIVED_FILES and active_present)
        or (required == LEGACY_DERIVED_FILES and legacy_present)
    ):
        results.append(outcome(
            "derived", "active" if required == ACTIVE_DERIVED_FILES else "historical",
            "masters", "DERIVED_MISSING",
        ))
    if not legacy_present and not active_present and require_derived is False:
        if "derived" in entries or "derived-v5" in entries:
            results.append(outcome("derived", "published", "masters", "DERIVED_INCOMPLETE"))
    return results


def snapshot_counts(snapshot: Snapshot) -> dict[str, JSON]:
    counts: dict[str, JSON] = {}
    rows = snapshot.economic_content.observations
    for sid in snapshot.manifest.request.series_ids:
        own = [r for r in rows if r.source.series == sid]
        finite = sum(r.native_value is not None for r in own)
        counts[sid] = {"raw": len(own), "missing": len(own) - finite, "finite": finite}
    states: dict[str, dict[str, int]] = {
        sid: {"finite": cast(int, obj(counts[sid])["finite"]), "missing": 0, "withdrawn": 0}
        for sid in snapshot.manifest.request.series_ids
    }
    events = snapshot.events
    sidecar = events.attrs.get("temporal_sidecar")
    payload = getattr(sidecar, "payload", None)
    supplied = payload.get("tombstone_observations") if isinstance(payload, Mapping) else None
    require(type(supplied) is list, "INVALID_OBSERVATIONS", "observations")
    for item in cast(list[object], supplied):
        require(type(item) is dict, "INVALID_OBSERVATIONS", "observations")
        row = cast(dict[str, object], item)
        sid, state = row.get("series"), row.get("state")
        require(type(sid) is str and sid in states and type(state) is str and
                state in {"missing", "withdrawn"}, "INVALID_OBSERVATIONS", "observations")
        states[sid][state] += 1
    for sid in snapshot.manifest.request.series_ids:
        raw = cast(int, obj(counts[sid])["raw"])
        require(sum(states[sid].values()) == raw, "STATE_MISMATCH", "observations")
    bodies: dict[str, JSON] = {}
    for receipt in snapshot.receipts:
        key = receipt.local_body_availability
        bodies[key] = cast(int, bodies.get(key, 0)) + 1
    return {"series": counts, "states": cast(dict[str, JSON], states), "bodies": bodies}


def _snapshot_request(resources: Resources, purpose: str, manifest: object, *, selected: bool) -> dict[str, JSON]:
    request = cast(object, getattr(manifest, "request")).to_dict()
    if resources.schema in SOURCE_PREVIEW_SCHEMAS:
        source_request = resources.contract.get("source_request")
        require(purpose == "model_v1" and isinstance(source_request, dict), "INCOMPATIBLE_SCOPE", "manifest")
        request.update(
            series_ids=list(resources.selected_ids),
            observation_start=source_request["observation_start"],
            observation_end=source_request["observation_end"],
            realtime_start=source_request["realtime_start"],
            realtime_end=source_request["realtime_end"],
        )
    elif purpose == "model_v1" and selected:
        request.update(
            series_ids=list(resources.selected_ids),
            **LEGACY_REQUEST,
            realtime_start="1776-07-04",
            realtime_end="9999-12-31",
        )
    return request


def validate_catalog(root: Path, resources: Resources, project_root: Path | None = None, *,
                     historical_resources: Resources | None = None,
                     historical_error: str | None = None,
                     require_derived: bool = False) -> dict[str, JSON]:
    from abacus_core.cache import SnapshotAbsent, SnapshotError, SnapshotExpectations, SnapshotStore
    from abacus_core.contracts import AcquisitionRequestV1

    results: list[dict[str, JSON]] = []
    try:
        entries, issues = inventory(root)
        results.extend(issues)
    except (GateError, OSError) as error:
        code = error.code if isinstance(error, GateError) else "UNREADABLE"
        return {"exit": 1, "entries": [outcome("inventory", "entry", "root", code)]}
    if project_root is None:
        project_root = _SELF.parent.parent
    if "cpi-lookback.json" in entries:
        from abacus_core.model.cpi_history import verify_cpi_lookback_source
        try:
            verify_cpi_lookback_source(root / "cpi-lookback.json")
        except (ValueError, OSError, AssertionError, KeyError, TypeError):
            results.append(outcome("cpi-lookback", "entry", "root", "INVALID_LOOKBACK"))
        else:
            results.append(outcome("cpi-lookback", "entry", "root", "ACCEPTED"))
    store = SnapshotStore(root)
    referenced_bodies: set[str] = set()
    snapshot_resources: dict[str, tuple[str, str]] = {}
    selected_snapshot: Snapshot | None = None
    current_key = (resources.config_sha256, resources.resource_sha256)
    historical_key = (
        None if historical_resources is None else
        (historical_resources.config_sha256, historical_resources.resource_sha256)
    )
    for purpose_name in PURPOSES:
        purpose = cast("SelectionPurpose", purpose_name)
        if purpose == "cadence_probes" and f"alfred/{purpose}" not in entries:
            continue
        retained = sorted(e.rsplit("/", 1)[1] for e in entries
                          if re.fullmatch(rf"alfred/{purpose}/snapshots/[0-9a-f]{{64}}", e))
        selected_id: str | None = None
        for index, snapshot_id in enumerate([None, *retained]):
            if snapshot_id is not None and snapshot_id == selected_id:
                continue
            entry = "selected" if snapshot_id is None else f"retained:{index:04d}"
            try:
                manifest = store.inspect_manifest(purpose, snapshot_id=snapshot_id)
                if isinstance(manifest, SnapshotAbsent):
                    results.append(outcome(purpose, entry, "selection", "DATASET_MISSING"))
                    continue
                if snapshot_id is None:
                    selected_id = manifest.acquisition_artifact_sha256
                key = (manifest.config_sha256, manifest.resource_sha256)
                if snapshot_id is None and resources.schema in SOURCE_PREVIEW_SCHEMAS and key != current_key:
                    code = "INCOMPATIBLE_RESOURCES" if historical_key is not None and key == historical_key else (
                        historical_error or "UNRESOLVED_RESOURCES"
                    )
                    results.append(outcome(purpose, entry, "resources", code))
                    continue
                if key == current_key:
                    bundle = resources
                elif historical_resources is not None and key == historical_key:
                    bundle = historical_resources
                else:
                    unresolved = (
                        "UNRESOLVED_RESOURCES"
                        if resources.schema in SOURCE_PREVIEW_SCHEMAS
                        else "UNSUPPORTED_HISTORICAL_RESOURCES"
                    )
                    results.append(outcome(purpose, entry, "resources", historical_error or unresolved))
                    continue
                request = _snapshot_request(bundle, purpose, manifest, selected=snapshot_id is None)
                expected = SnapshotExpectations(
                    request=AcquisitionRequestV1(request), registry=bundle.registry,
                    contract=bundle.contract, evidence_documents=bundle.documents,
                    resource_sha256=bundle.resource_sha256,
                )
                snapshot = store.read(purpose, expectations=expected, snapshot_id=snapshot_id)
                if isinstance(snapshot, SnapshotAbsent):
                    results.append(outcome(purpose, entry, "selection", "DATASET_MISSING"))
                    continue
                counts = snapshot_counts(snapshot)
                if purpose == "model_v1" and snapshot_id is None:
                    # Hand the verified selection to the active-pair check so it is
                    # not replayed a second time.
                    selected_snapshot = snapshot
                snapshot_resources[manifest.acquisition_artifact_sha256] = key
                empty = purpose == "model_v1" and snapshot_id is None and any(
                    obj(obj(counts["series"])[sid])["finite"] == 0 for sid in bundle.selected_ids)
                result = outcome(purpose, entry, "observations" if empty else "snapshot",
                                 "ALL_VALUES_MISSING" if empty else "ACCEPTED")
                result.update(counts)
                results.append(result)
                referenced_bodies.update(r.entity_sha256 for r in snapshot.receipts if r.entity_sha256 is not None)
            except SnapshotError as error:
                results.append(outcome(purpose, entry, error.role, error.code))
    # Every present body must have a successfully validated payload linkage.
    for path in sorted(entries):
        match = re.fullmatch(r"_raw/alfred/([0-9a-f]{64})\.body", path)
        if match and match[1] not in referenced_bodies:
            results.append(outcome("inventory", "entry", "raw_body", "UNVERIFIED_OR_ORPHAN_BODY"))
    results.extend(validate_derived(
        project_root, root, entries, resources, historical_resources, historical_error,
        snapshot_resources, require_derived=require_derived, selected_snapshot=selected_snapshot,
    ))
    results.sort(key=lambda r: (str(r["dataset"]), str(r["entry"]), str(r["role"]), str(r["code"])))
    accepted = sum(r["code"] == "ACCEPTED" for r in results)
    return {"exit": int(accepted != len(results)), "accepted": accepted,
            "failed": len(results) - accepted, "entries": cast(list[JSON], results)}


def phase_main(phase: str, arguments: list[str]) -> dict[str, JSON]:
    if phase == "export":
        return {"exit": 0, **genuine_export(Path(arguments[0]), Path(arguments[1]))}
    notebook, script, project_root = map(Path, arguments[:3])
    prepared = Prepared(notebook, script, Path.cwd(), project_root, arguments[3], arguments[4])
    require(sha(read_file(notebook)) == prepared.notebook_sha256 and
            sha(read_file(script)) == prepared.script_sha256, "INPUT_CHANGED")
    require(phase == "validate", "INVALID_ARGUMENTS")
    require(len(arguments) in (6, 7), "INVALID_ARGUMENTS")
    require(not len(arguments) == 7 or arguments[6] in {"0", "1"}, "INVALID_ARGUMENTS")
    require_derived = len(arguments) == 7 and arguments[6] == "1"
    return load_runtime(prepared).validate(Path(arguments[5]), require_derived=require_derived)


def main(argv: list[str] | None = None) -> int:
    arguments = sys.argv[1:] if argv is None else argv
    try:
        if arguments[:1] == ["--_phase"]:
            # Discard helper/library output, including parser exception text.
            with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()), OfflineGuard().watching():
                report = phase_main(arguments[1], arguments[2:])
        else:
            parser = argparse.ArgumentParser(description=__doc__)
            for name in ("notebook", "script", "data-root", "scratch-root"):
                parser.add_argument("--" + name, required=True)
            parser.add_argument("--require-derived", action="store_true")
            # CI passes this when no inventory input changed (see gate-scope.sh):
            # the notebook/export parity check still runs, the data replay does not.
            parser.add_argument("--parity-only", action="store_true")
            args = parser.parse_args(arguments)
            notebook, script = absolute(args.notebook), absolute(args.script)
            data_root, scratch = absolute(args.data_root), absolute(args.scratch_root)
            require(not data_root.is_relative_to(scratch) and not scratch.is_relative_to(data_root) and
                    not any(p.is_relative_to(data_root) for p in (notebook, script)), "OVERLAPPING_ROOTS")
            prepared = prepare_delivery(notebook, script, scratch)
            if args.parity_only:
                report = {"exit": 0, "mode": "parity-only", "notebook_sha256": prepared.notebook_sha256,
                          "script_sha256": prepared.script_sha256}
            else:
                report = child("validate", [*prepared.arguments(), str(data_root), "1" if args.require_derived else "0"], prepared.scratch)
    except GateError as error:
        report = {"exit": 2, "code": error.code, "role": error.role}
    except (Exception, KeyboardInterrupt):
        report = {"exit": 2, "code": "SETUP_FAILED", "role": "setup"}
    print(json.dumps(report, sort_keys=True, separators=(",", ":")))
    return cast(int, report["exit"])


if __name__ == "__main__":
    raise SystemExit(main())
