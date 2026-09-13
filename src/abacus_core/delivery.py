"""Readable notebook delivery v1; this module bootstraps with stdlib alone.

The v1 inventory below is closed. Files occupy sorted, stable-ID code cells
tagged FILE_TAG and PATH_TAG + path; their sole statement assigns a canonical
multiline UTF-8 literal to _ABACUS_FILES[path]. MANIFEST_TAG identifies one
literal _ABACUS_MANIFEST assignment. CFG_TAG identifies the ordinary cell with
the existing class CFG defaults. Other cells retain their IDs, order and text.

SHA-256 projections are domain-separated, length-framed UTF-8 bytes (8-byte
unsigned big-endian lengths). Source and resource projections frame each sorted
path and its EXACT bytes. Execution frames their full hex identities followed
by each ordinary code cell, in order. Only the tagged class CFG's VERSION value
(V1--V5 -> "VX") and BUILD_ID value (-> "<derived-build-id>") are normalized.
The manifest is wholly derived from the fixed inventory and these projections;
it and payload cells contribute no second code input. IDs, metadata, narrative,
outputs and execution counts are excluded. No notebook/export self-hash enters
any projection. BUILD_ID is the execution digest's first 12 characters, for
display only. Consistency is not authentication of arbitrary notebook code.

Extraction preserves ordinary code order, but does not bind payload positions
relative to ordinary cells. Integration MUST enforce a canonical executable
prefix: file-table initialization, sorted payload block, manifest, then bootstrap
and early helper dispatch, all before scientific definitions. Moving a payload
past bootstrap must fail that integration check even if data identities match.

Resource bytes are explicit, opaque inputs. Excerpt provenance/locator parity
and configuration semantics belong to the promotion worker and central series
validator. No filesystem search, acquisition, optional dependency or exporter
is involved here. The future exporter must use genuine pinned PythonExporter.

DeliverySession is retained across reruns. Declare every required module on its
first import; later unknown imports require restart. Each checked callback
compares the immutable load record, current delivery, disk bytes, module objects,
origins, package paths, and callable/module attributes. It does not attest
arbitrary mutations inside Python objects. Use checked_call at BOTH definition
and child-fit boundaries, with a freshly parsed delivery on every reuse.
"""

import ast
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
import fcntl
import hashlib
import importlib
import json
import math
import os
from pathlib import Path
import re
import secrets
import stat
import sys
from threading import RLock
from types import ModuleType
from typing import Literal, Protocol, cast

__all__ = [
    "SOURCE_PATHS", "RESOURCE_PATHS", "INVENTORY", "HELPER_PATH", "FILE_TAG",
    "PATH_TAG", "MANIFEST_TAG", "CFG_TAG", "DeliveryError", "DeliveryLimits",
    "FilePayload", "FileDigest", "DeliveryManifest", "Delivery", "LoadRecord",
    "DeliverySession", "CheckedOperation", "create_delivery", "verify_delivery",
    "resource_sha256",
    "render_file_cell", "parse_file_cell", "file_cell_id", "render_manifest",
    "parse_notebook", "refresh_notebook_identities", "materialize",
    "verify_materialization", "bootstrap_module",
]

SOURCE_PATHS = tuple(sorted((
    "src/abacus_core/__init__.py", "src/abacus_core/alignment.py",
    "src/abacus_core/alfred.py",
    "src/abacus_core/alfred_types.py", "src/abacus_core/cache.py",
    "src/abacus_core/cache_writer.py", "src/abacus_core/contracts.py",
    "src/abacus_core/delivery.py", "src/abacus_core/diagnostics.py",
    "src/abacus_core/provenance.py", "src/abacus_core/scaling.py",
    "src/abacus_core/py.typed", "src/abacus_core/series.py",
    "src/abacus_core/temporal.py", "src/abacus_core/timing.py",
    "src/abacus_core/transformations.py",
    "src/abacus_core/transport.py", "src/abacus_core/types.py",
    "notebook/abacus_alignment.py", "notebook/abacus_alfred.py",
    "notebook/abacus_diagnostics.py", "notebook/abacus_scaling.py",
    "notebook/abacus_temporal.py", "notebook/abacus_series.py",
    "notebook/abacus_timing.py", "notebook/abacus_transformations.py",
    "notebook/abacus_provenance.py", "pyproject.toml", "requirements-ci.txt",
    "requirements-typing.in", "requirements-typing.lock",
)))
RESOURCE_PATHS = (
    "config/alfred_series.json", "config/macro_data_contract.json",
    "resources/evidence/combined.excerpt.md",
    "resources/evidence/companion.excerpt.md", "resources/evidence/snapshot.json",
)
INVENTORY = tuple(sorted(SOURCE_PATHS + RESOURCE_PATHS))
HELPER_PATH = "src/abacus_core/delivery.py"
FILE_TAG = "abacus-delivery-file-v1"
PATH_TAG = "abacus-delivery-path:"
MANIFEST_TAG = "abacus-delivery-manifest-v1"
CFG_TAG = "abacus-delivery-cfg-v1"
_FORMAT = "abacus-readable-delivery-v1"
_LOCK = RLock()
type _JSON = None | bool | int | float | str | list[_JSON] | dict[str, _JSON]
type ErrorCode = Literal[
    "INVALID_NOTEBOOK", "INVALID_DELIVERY", "INVALID_PATH", "LIMIT_EXCEEDED",
    "IDENTITY_MISMATCH", "ROOT_CONFLICT", "RESTART_REQUIRED",
    "CONCURRENT_CHANGE", "IO_ERROR", "REFRESH_DURABILITY_UNCERTAIN",
]


class DeliveryError(ValueError):
    """Fixed safe diagnostics; never include payloads, paths or exception text."""

    def __init__(self, code: ErrorCode) -> None:
        self.code = code
        super().__init__("Abacus delivery: " + code)


@dataclass(frozen=True, slots=True)
class DeliveryLimits:
    notebook_bytes: int = 8 * 1024 * 1024
    file_bytes: int = 1024 * 1024
    total_file_bytes: int = 4 * 1024 * 1024
    cells: int = 512
    json_depth: int = 64

    def __post_init__(self) -> None:
        for value, ceiling in (
            (self.notebook_bytes, 8 * 1024 * 1024),
            (self.file_bytes, 1024 * 1024),
            (self.total_file_bytes, 4 * 1024 * 1024),
            (self.cells, 512), (self.json_depth, 64),
        ):
            if type(value) is not int or not 0 < value <= ceiling:
                raise DeliveryError("LIMIT_EXCEEDED")


@dataclass(frozen=True, slots=True)
class FilePayload:
    path: str
    content: bytes


@dataclass(frozen=True, slots=True)
class FileDigest:
    path: str
    kind: Literal["source", "resource"]
    size: int
    sha256: str


@dataclass(frozen=True, slots=True)
class DeliveryManifest:
    format: str
    files: tuple[FileDigest, ...]
    source_sha256: str
    resource_sha256: str
    execution_sha256: str

    @property
    def build_id(self) -> str:
        return self.execution_sha256[:12]


@dataclass(frozen=True, slots=True)
class Delivery:
    manifest: DeliveryManifest
    files: tuple[FilePayload, ...]
    code: tuple[str, ...]
    cfg_index: int

    def file_table(self) -> dict[str, bytes]:
        """Return a caller-owned table; no mutable state escapes the delivery."""
        return {file.path: file.content for file in self.files}


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _hex(value: object) -> str:
    if type(value) is not str or re.fullmatch(r"[0-9a-f]{64}", value) is None:
        raise DeliveryError("INVALID_DELIVERY")
    return value


def _path(value: str) -> None:
    if type(value) is not str or re.fullmatch(r"[a-zA-Z0-9_./-]{1,240}", value) is None:
        raise DeliveryError("INVALID_PATH")
    if value.startswith("/") or any(part in ("", ".", "..") for part in value.split("/")):
        raise DeliveryError("INVALID_PATH")


def _utf8(data: bytes) -> str:
    try:
        return data.decode("utf-8", errors="strict")
    except UnicodeError:
        pass
    raise DeliveryError("INVALID_DELIVERY")


def _encoded(text: str) -> bytes:
    try:
        return text.encode("utf-8", errors="strict")
    except UnicodeError:
        pass
    raise DeliveryError("INVALID_DELIVERY")


def _files(files: Sequence[FilePayload], limits: DeliveryLimits) -> tuple[FilePayload, ...]:
    if len(files) != len(INVENTORY):
        raise DeliveryError("INVALID_DELIVERY")
    result = tuple(files)
    total = 0
    for item in result:
        if type(item) is not FilePayload or type(item.content) is not bytes:
            raise DeliveryError("INVALID_DELIVERY")
        _path(item.path)
        if len(item.content) > limits.file_bytes:
            raise DeliveryError("LIMIT_EXCEEDED")
        _utf8(item.content)
        total += len(item.content)
    if total > limits.total_file_bytes:
        raise DeliveryError("LIMIT_EXCEEDED")
    if tuple(item.path for item in result) != INVENTORY:
        raise DeliveryError("INVALID_DELIVERY")
    return result


def _framed_hash(domain: str, parts: Sequence[bytes]) -> str:
    digest = hashlib.sha256(("abacus-delivery/" + domain + "/v1\0").encode("ascii"))
    for part in parts:
        digest.update(len(part).to_bytes(8, "big"))
        digest.update(part)
    return digest.hexdigest()


def resource_sha256(files: Sequence[FilePayload], *, limits: DeliveryLimits = DeliveryLimits()) -> str:
    """Return the existing v1 identity for the explicit resource file table."""
    try:
        entries = tuple(files)
    except (TypeError, ValueError):
        raise DeliveryError("INVALID_DELIVERY") from None
    if len(entries) != len(RESOURCE_PATHS) or any(type(file) is not FilePayload for file in entries):
        raise DeliveryError("INVALID_DELIVERY")
    if any(type(file.path) is not str or type(file.content) is not bytes for file in entries):
        raise DeliveryError("INVALID_DELIVERY")
    if tuple(file.path for file in entries) != RESOURCE_PATHS:
        raise DeliveryError("INVALID_DELIVERY")
    total = 0
    for file in entries:
        _path(file.path)
        if len(file.content) > limits.file_bytes:
            raise DeliveryError("LIMIT_EXCEEDED")
        total += len(file.content)
        _utf8(file.content)
    if total > limits.total_file_bytes:
        raise DeliveryError("LIMIT_EXCEEDED")
    return _framed_hash("resource", [part for file in entries for part in (_encoded(file.path), file.content)])


def _tree(source: str) -> ast.Module:
    try:
        return ast.parse(source)
    except (SyntaxError, ValueError, RecursionError):
        pass
    raise DeliveryError("INVALID_NOTEBOOK")


def _cfg_fields(source: str) -> tuple[ast.Constant, ast.Constant]:
    classes = [node for node in _tree(source).body if isinstance(node, ast.ClassDef) and node.name == "CFG"]
    if len(classes) != 1:
        raise DeliveryError("INVALID_NOTEBOOK")
    fields: dict[str, ast.Constant] = {}
    for node in classes[0].body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id in ("VERSION", "BUILD_ID"):
                    if len(node.targets) != 1 or target.id in fields or not isinstance(node.value, ast.Constant):
                        raise DeliveryError("INVALID_NOTEBOOK")
                    fields[target.id] = node.value
    if set(fields) != {"VERSION", "BUILD_ID"}:
        raise DeliveryError("INVALID_NOTEBOOK")
    version, build = fields["VERSION"], fields["BUILD_ID"]
    if version.value not in ("V1", "V2", "V3", "V4", "V5") or type(build.value) is not str:
        raise DeliveryError("INVALID_NOTEBOOK")
    if re.fullmatch(r"[0-9a-f]{12}|__BUILD_ID__", build.value) is None:
        raise DeliveryError("INVALID_NOTEBOOK")
    return version, build


def _replace_nodes(source: str, changes: Sequence[tuple[ast.Constant, str]]) -> str:
    lines = _encoded(source).splitlines(keepends=True)
    offsets = [0]
    for line in lines:
        offsets.append(offsets[-1] + len(line))
    edits = []
    for node, replacement in changes:
        if node.end_lineno is None or node.end_col_offset is None:
            raise DeliveryError("INVALID_NOTEBOOK")
        edits.append((offsets[node.lineno - 1] + node.col_offset,
                      offsets[node.end_lineno - 1] + node.end_col_offset, _encoded(replacement)))
    data = _encoded(source)
    for start, end, replacement_bytes in sorted(edits, reverse=True):
        data = data[:start] + replacement_bytes + data[end:]
    return _utf8(data)


def _manifest(files: tuple[FilePayload, ...], code: tuple[str, ...], cfg_index: int,
              limits: DeliveryLimits) -> DeliveryManifest:
    _files(files, limits)
    if type(cfg_index) is not int or not 0 <= cfg_index < len(code) or len(code) > limits.cells:
        raise DeliveryError("INVALID_DELIVERY")
    if any(type(cell) is not str for cell in code):
        raise DeliveryError("INVALID_DELIVERY")
    if sum(len(_encoded(cell)) for cell in code) > limits.notebook_bytes:
        raise DeliveryError("LIMIT_EXCEEDED")
    version, build = _cfg_fields(code[cfg_index])
    normalized = list(code)
    normalized[cfg_index] = _replace_nodes(code[cfg_index], (
        (version, '"VX"'), (build, '"<derived-build-id>"'),
    ))
    source_parts: list[bytes] = []
    for file in files:
        if file.path in SOURCE_PATHS:
            source_parts.extend((_encoded(file.path), file.content))
    source = _framed_hash("source", source_parts)
    resource = resource_sha256(tuple(file for file in files if file.path in RESOURCE_PATHS), limits=limits)
    execution = _framed_hash("execution", [source.encode("ascii"), resource.encode("ascii")]
                             + [_encoded(cell) for cell in normalized])
    return DeliveryManifest(_FORMAT, tuple(FileDigest(
        file.path, "source" if file.path in SOURCE_PATHS else "resource",
        len(file.content), _sha(file.content),
    ) for file in files), source, resource, execution)


def create_delivery(files: Sequence[FilePayload], code: Sequence[str], *, cfg_index: int,
                    limits: DeliveryLimits = DeliveryLimits()) -> Delivery:
    """Explicit authoring API. Sort files by INVENTORY; code excludes payload/manifest cells.

    Computes only derived fields. The returned code has CFG.BUILD_ID filled in;
    consumers must render that code, not the stale input CFG cell.
    """
    owned_files, owned_code = _files(files, limits), tuple(code)
    manifest = _manifest(owned_files, owned_code, cfg_index, limits)
    updated = list(owned_code)
    _, build = _cfg_fields(updated[cfg_index])
    updated[cfg_index] = _replace_nodes(updated[cfg_index], ((build, json.dumps(manifest.build_id)),))
    return Delivery(manifest, owned_files, tuple(updated), cfg_index)


def verify_delivery(delivery: Delivery, *, limits: DeliveryLimits = DeliveryLimits()) -> None:
    """Repeat actual byte/identity checks; a public dataclass is not an attestation."""
    if (type(delivery) is not Delivery or type(delivery.files) is not tuple
            or type(delivery.code) is not tuple):
        raise DeliveryError("INVALID_DELIVERY")
    expected = _manifest(delivery.files, delivery.code, delivery.cfg_index, limits)
    if delivery.manifest != expected:
        raise DeliveryError("IDENTITY_MISMATCH")
    if _cfg_fields(delivery.code[delivery.cfg_index])[1].value != expected.build_id:
        raise DeliveryError("IDENTITY_MISMATCH")


def file_cell_id(path: str) -> str:
    _path(path)
    return "abacus-file-" + _sha(_encoded(path))[:32]


def render_file_cell(file: FilePayload, *, limits: DeliveryLimits = DeliveryLimits()) -> str:
    """Canonical multiline spelling, including empty/no-final-newline files.

    Backslashes, triple quotes and control bytes escape; ordinary newlines and
    Unicode remain readable. Escaped framing newlines add no payload bytes.
    """
    _path(file.path)
    if type(file.content) is not bytes or len(file.content) > limits.file_bytes:
        raise DeliveryError("LIMIT_EXCEEDED")
    text = _utf8(file.content).replace("\\", "\\\\").replace('"""', '\\"\\"\\"')
    text = "".join(f"\\x{ord(char):02x}" if ord(char) < 32 and char not in "\n\t" else char for char in text)
    return "_ABACUS_FILES[" + json.dumps(file.path) + '] = """\\\n' + text + '\\\n"""\n'


def parse_file_cell(source: str, *, limits: DeliveryLimits = DeliveryLimits()) -> FilePayload:
    if len(_encoded(source)) > 4 * limits.file_bytes + 512:
        raise DeliveryError("LIMIT_EXCEEDED")
    body = _tree(source).body
    if len(body) != 1 or not isinstance(body[0], ast.Assign) or len(body[0].targets) != 1:
        raise DeliveryError("INVALID_NOTEBOOK")
    target = body[0].targets[0]
    if (not isinstance(target, ast.Subscript) or not isinstance(target.value, ast.Name)
            or target.value.id != "_ABACUS_FILES" or not isinstance(target.slice, ast.Constant)
            or type(target.slice.value) is not str or not isinstance(body[0].value, ast.Constant)
            or type(body[0].value.value) is not str):
        raise DeliveryError("INVALID_NOTEBOOK")
    # literal_eval, never eval/exec: the edited helper is also only data here.
    payload: object = ast.literal_eval(body[0].value)
    file = FilePayload(target.slice.value, _encoded(cast(str, payload)))
    if render_file_cell(file, limits=limits) != source:
        raise DeliveryError("INVALID_NOTEBOOK")
    return file


def render_manifest(manifest: DeliveryManifest) -> str:
    value = {
        "format": manifest.format,
        "files": [{"path": file.path, "kind": file.kind, "size": file.size, "sha256": file.sha256}
                  for file in manifest.files],
        "source_sha256": manifest.source_sha256, "resource_sha256": manifest.resource_sha256,
        "execution_sha256": manifest.execution_sha256,
    }
    return "_ABACUS_MANIFEST = " + json.dumps(value, ensure_ascii=True, sort_keys=True, indent=2) + "\n"


def _object(value: object) -> dict[str, _JSON]:
    if type(value) is not dict:
        raise DeliveryError("INVALID_NOTEBOOK")
    return cast(dict[str, _JSON], value)


def _array(value: object) -> list[_JSON]:
    if type(value) is not list:
        raise DeliveryError("INVALID_NOTEBOOK")
    return cast(list[_JSON], value)


def _string(value: object) -> str:
    if type(value) is not str:
        raise DeliveryError("INVALID_NOTEBOOK")
    return value


def _keys(value: dict[str, _JSON], keys: set[str]) -> None:
    if set(value) != keys:
        raise DeliveryError("INVALID_NOTEBOOK")


def _unique(pairs: list[tuple[str, _JSON]]) -> dict[str, _JSON]:
    result = dict(pairs)
    if len(result) != len(pairs):
        raise DeliveryError("INVALID_NOTEBOOK")
    return result


def _check_json(value: object, depth: int) -> None:
    if depth < 0:
        raise DeliveryError("LIMIT_EXCEEDED")
    if isinstance(value, dict):
        for key, child in value.items():
            _encoded(_string(key))
            _check_json(child, depth - 1)
    elif isinstance(value, list):
        for child in value:
            _check_json(child, depth - 1)
    elif isinstance(value, str):
        _encoded(value)
    elif isinstance(value, float) and not math.isfinite(value):
        raise DeliveryError("INVALID_NOTEBOOK")


def _parse_manifest(source: str) -> DeliveryManifest:
    # Rendering uses JSON-compatible Python literals only. JSON decoding also
    # rejects duplicate keys which ast.literal_eval would silently collapse.
    prefix = "_ABACUS_MANIFEST = "
    if not source.startswith(prefix):
        raise DeliveryError("INVALID_NOTEBOOK")
    value = None
    try:
        value = _object(json.loads(source[len(prefix):], object_pairs_hook=_unique))
    except (ValueError, RecursionError):
        pass
    if value is None:
        raise DeliveryError("INVALID_NOTEBOOK")
    _keys(value, {"format", "files", "source_sha256", "resource_sha256", "execution_sha256"})
    if value["format"] != _FORMAT:
        raise DeliveryError("INVALID_DELIVERY")
    files = []
    for raw in _array(value["files"]):
        item = _object(raw)
        _keys(item, {"path", "kind", "size", "sha256"})
        path, kind, size = _string(item["path"]), item["kind"], item["size"]
        _path(path)
        if kind not in ("source", "resource") or type(size) is not int or size < 0:
            raise DeliveryError("INVALID_DELIVERY")
        files.append(FileDigest(path, cast(Literal["source", "resource"], kind), size, _hex(item["sha256"])))
    manifest = DeliveryManifest(_FORMAT, tuple(files), _hex(value["source_sha256"]),
                                _hex(value["resource_sha256"]), _hex(value["execution_sha256"]))
    if render_manifest(manifest) != source:
        raise DeliveryError("INVALID_NOTEBOOK")
    return manifest


@dataclass(frozen=True, slots=True)
class _Notebook:
    document: dict[str, _JSON]
    delivery: Delivery
    manifest_index: int
    cfg_cell_index: int


def _source(cell: dict[str, _JSON]) -> str:
    source = cell["source"]
    return source if isinstance(source, str) else "".join(_string(part) for part in _array(source))


def _notebook(data: bytes, limits: DeliveryLimits, *, stale: bool) -> _Notebook:
    if type(data) is not bytes or len(data) > limits.notebook_bytes:
        raise DeliveryError("LIMIT_EXCEEDED")
    doc = None
    try:
        doc = _object(json.loads(_utf8(data), object_pairs_hook=_unique))
    except (ValueError, RecursionError):
        pass
    if doc is None:
        raise DeliveryError("INVALID_NOTEBOOK")
    _check_json(doc, limits.json_depth)
    _keys(doc, {"nbformat", "nbformat_minor", "metadata", "cells"})
    if type(doc["nbformat"]) is not int or doc["nbformat"] != 4 or type(doc["nbformat_minor"]) is not int or doc["nbformat_minor"] != 5:
        raise DeliveryError("INVALID_NOTEBOOK")
    _object(doc["metadata"])
    cells = _array(doc["cells"])
    if len(cells) > limits.cells:
        raise DeliveryError("LIMIT_EXCEEDED")
    ids: set[str] = set()
    files: list[FilePayload] = []
    code: list[str] = []
    manifest: DeliveryManifest | None = None
    manifest_index = cfg_index = cfg_cell_index = -1
    for index, raw_cell in enumerate(cells):
        cell = _object(raw_cell)
        required = {"id", "cell_type", "metadata", "source"}
        if cell.get("cell_type") == "code":
            required |= {"execution_count", "outputs"}
        elif cell.get("cell_type") not in ("markdown", "raw"):
            raise DeliveryError("INVALID_NOTEBOOK")
        if set(cell) not in (required, required | {"attachments"}) or not required <= set(cell):
            raise DeliveryError("INVALID_NOTEBOOK")
        cell_id = _string(cell["id"])
        if re.fullmatch(r"[A-Za-z0-9_-]{1,64}", cell_id) is None or cell_id in ids:
            raise DeliveryError("INVALID_NOTEBOOK")
        ids.add(cell_id)
        tags = [_string(tag) for tag in _array(_object(cell["metadata"]).get("tags", []))]
        if len(tags) != len(set(tags)):
            raise DeliveryError("INVALID_NOTEBOOK")
        reserved = [tag for tag in tags if tag.startswith("abacus-delivery-")]
        source = _source(cell)
        if cell["cell_type"] != "code":
            if reserved:
                raise DeliveryError("INVALID_NOTEBOOK")
            continue
        count = cell["execution_count"]
        if count is not None and (type(count) is not int or count < 0):
            raise DeliveryError("INVALID_NOTEBOOK")
        for output in _array(cell["outputs"]):
            if _object(output).get("output_type") not in ("stream", "display_data", "execute_result", "error"):
                raise DeliveryError("INVALID_NOTEBOOK")
        if FILE_TAG in tags:
            file = parse_file_cell(source, limits=limits)
            if set(reserved) != {FILE_TAG, PATH_TAG + file.path} or cell_id != file_cell_id(file.path):
                raise DeliveryError("INVALID_NOTEBOOK")
            files.append(file)
        elif MANIFEST_TAG in tags:
            if reserved != [MANIFEST_TAG] or cell_id != MANIFEST_TAG or manifest is not None:
                raise DeliveryError("INVALID_NOTEBOOK")
            manifest, manifest_index = _parse_manifest(source), index
        else:
            if reserved:
                if reserved != [CFG_TAG] or cfg_index != -1:
                    raise DeliveryError("INVALID_NOTEBOOK")
                cfg_index, cfg_cell_index = len(code), index
            code.append(source)
    if manifest is None or cfg_index < 0:
        raise DeliveryError("INVALID_NOTEBOOK")
    delivery = Delivery(manifest, _files(files, limits), tuple(code), cfg_index)
    if stale:
        # Refresh can replace only known derived fields, never inventory edits.
        expected = _manifest(delivery.files, delivery.code, cfg_index, limits)
        if tuple((file.path, file.kind) for file in manifest.files) != tuple((file.path, file.kind) for file in expected.files):
            raise DeliveryError("INVALID_DELIVERY")
    else:
        verify_delivery(delivery, limits=limits)
    return _Notebook(doc, delivery, manifest_index, cfg_cell_index)


def parse_notebook(data: bytes, *, limits: DeliveryLimits = DeliveryLimits()) -> Delivery:
    """Parse bounded nbformat 4.5 JSON as data; stale identities fail closed."""
    return _notebook(data, limits, stale=False).delivery


def _source_spans(text: str) -> dict[int, tuple[int, int]]:
    """Locate source JSON values without reserializing unrelated notebook bytes.

    Called only after full bounded JSON/schema validation. raw_decode consumes
    strings/scalars; the walk retains JSON offsets rather than editing by regex.
    """
    decoder = json.JSONDecoder()
    spans: dict[int, tuple[int, int]] = {}

    def space(index: int) -> int:
        while index < len(text) and text[index] in " \n\r\t":
            index += 1
        return index

    def walk(index: int, path: tuple[str | int, ...]) -> int:
        index = space(index)
        if len(path) == 3 and path[0] == "cells" and path[2] == "source":
            _, end = decoder.raw_decode(text, index)
            spans[cast(int, path[1])] = (index, end)
            return end
        opening = text[index]
        if opening not in "[{":
            return decoder.raw_decode(text, index)[1]
        closing = "]" if opening == "[" else "}"
        index, number = space(index + 1), 0
        while text[index] != closing:
            key: str | int = number
            if opening == "{":
                key_value, index = decoder.raw_decode(text, index)
                key, index = cast(str, key_value), space(index)
                index = space(index + 1)
            index = space(walk(index, path + (key,)))
            number += 1
            if text[index] == ",":
                index = space(index + 1)
        return index + 1

    walk(0, ())
    return spans


def _refreshed_bytes(data: bytes, notebook: _Notebook, limits: DeliveryLimits) -> bytes:
    delivery = create_delivery(notebook.delivery.files, notebook.delivery.code,
                               cfg_index=notebook.delivery.cfg_index, limits=limits)
    text = _utf8(data)
    spans = _source_spans(text)
    cells = _array(notebook.document["cells"])
    edits = []
    for index, source in ((notebook.manifest_index, render_manifest(delivery.manifest)),
                          (notebook.cfg_cell_index, delivery.code[delivery.cfg_index])):
        old = _object(cells[index])["source"]
        if _source(_object(cells[index])) == source:
            continue
        value: str | list[str] = source if isinstance(old, str) else source.splitlines(keepends=True)
        start, end = spans[index]
        edits.append((start, end, json.dumps(value, ensure_ascii=False)))
    for start, end, replacement in sorted(edits, reverse=True):
        text = text[:start] + replacement + text[end:]
    result = _encoded(text)
    parse_notebook(result, limits=limits)
    return result


@contextmanager
def _directory(path: Path) -> Iterator[int]:
    """Open each explicit absolute component without following symlinks."""
    if not path.is_absolute() or ".." in path.parts or str(path) != os.path.normpath(str(path)):
        raise DeliveryError("INVALID_PATH")
    fd = -1
    failed = False
    try:
        fd = os.open(path.anchor, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
        for part in path.parts[1:]:
            new_fd = os.open(part, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=fd)
            os.close(fd)
            fd = new_fd
        yield fd
    except OSError:
        failed = True
    finally:
        if fd >= 0:
            os.close(fd)
    if failed:
        raise DeliveryError("IO_ERROR")


def _read_at(fd: int, name: str, limit: int) -> tuple[bytes, os.stat_result]:
    child = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=fd)
    try:
        before = os.fstat(child)
        if not stat.S_ISREG(before.st_mode) or before.st_nlink != 1:
            raise DeliveryError("INVALID_PATH")
        if before.st_size > limit:
            raise DeliveryError("LIMIT_EXCEEDED")
        with os.fdopen(os.dup(child), "rb") as stream:
            data = stream.read(limit + 1)
        if len(data) > limit:
            raise DeliveryError("LIMIT_EXCEEDED")
        after = os.fstat(child)
        if (before.st_size, before.st_mtime_ns, before.st_ctime_ns) != (after.st_size, after.st_mtime_ns, after.st_ctime_ns):
            raise DeliveryError("CONCURRENT_CHANGE")
        return data, before
    finally:
        os.close(child)


def refresh_notebook_identities(notebook_path: Path, *, expected_sha256: str,
                                limits: DeliveryLimits = DeliveryLimits()) -> Delivery:
    """Explicit stale-identity refresh using this previously verified helper.

    No current export equality or edited-code execution. Only manifest/CFG
    source values are patched; all other raw JSON bytes are retained. Writers
    must coordinate: advisory flock plus an immediate byte/inode recheck guards
    atomic replace, but POSIX has no compare-and-swap against an uncooperative
    editor racing between that final check and rename. An expected digest never
    authorizes mixing in selected local source files; no such inputs exist here.
    REFRESH_DURABILITY_UNCERTAIN means replacement already occurred but directory
    fsync failed: reread the changed notebook; do not assume the original remains.
    """
    _hex(expected_sha256)
    with _directory(notebook_path.parent) as parent:
        temporary = ".abacus-delivery-refresh-" + secrets.token_hex(12)
        created = False
        published = False
        failure: ErrorCode = "IO_ERROR"
        lock_fd = -1
        try:
            lock_fd = os.open(notebook_path.name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=parent)
            fcntl.flock(lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            data, original = _read_at(parent, notebook_path.name, limits.notebook_bytes)
            if _sha(data) != expected_sha256 or os.fstat(lock_fd).st_ino != original.st_ino:
                raise DeliveryError("CONCURRENT_CHANGE")
            parsed = _notebook(data, limits, stale=True)
            updated = _refreshed_bytes(data, parsed, limits)
            target = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW,
                             stat.S_IMODE(original.st_mode), dir_fd=parent)
            created = True
            with os.fdopen(target, "wb") as stream:
                stream.write(updated)
                stream.flush()
                os.fsync(stream.fileno())
            current, current_stat = _read_at(parent, notebook_path.name, limits.notebook_bytes)
            if current != data or (original.st_dev, original.st_ino) != (current_stat.st_dev, current_stat.st_ino):
                raise DeliveryError("CONCURRENT_CHANGE")
            os.replace(temporary, notebook_path.name, src_dir_fd=parent, dst_dir_fd=parent)
            created = False
            published = True
            os.fsync(parent)
            return parse_notebook(updated, limits=limits)
        except OSError:
            failure = "REFRESH_DURABILITY_UNCERTAIN" if published else "IO_ERROR"
        finally:
            if lock_fd >= 0:
                os.close(lock_fd)
            if created:
                os.unlink(temporary, dir_fd=parent)
        raise DeliveryError(failure)


def _directories() -> set[str]:
    return {str(parent) for path in INVENTORY for parent in Path(path).parents if str(parent) != "."}


def _verify_tree(fd: int, files: Mapping[str, bytes], *, prefix: str = "") -> None:
    if stat.S_IMODE(os.fstat(fd).st_mode) & 0o222:
        raise DeliveryError("ROOT_CONFLICT")
    expected = {path[len(prefix):].split("/")[0] for path in files if path.startswith(prefix)}
    names = []
    with os.scandir(fd) as entries:
        for entry in entries:
            names.append(entry.name)
            if len(names) > len(expected):
                raise DeliveryError("ROOT_CONFLICT")
    if set(names) != expected:
        raise DeliveryError("ROOT_CONFLICT")
    for name in sorted(names):
        path = prefix + name
        info = os.stat(name, dir_fd=fd, follow_symlinks=False)
        if stat.S_ISDIR(info.st_mode):
            child = os.open(name, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=fd)
            try:
                _verify_tree(child, files, prefix=path + "/")
            finally:
                os.close(child)
        elif path in files and stat.S_ISREG(info.st_mode) and not info.st_mode & 0o222:
            if info.st_size != len(files[path]):
                raise DeliveryError("ROOT_CONFLICT")
            data, _ = _read_at(fd, name, len(files[path]))
            if data != files[path]:
                raise DeliveryError("ROOT_CONFLICT")
        else:
            raise DeliveryError("ROOT_CONFLICT")


def verify_materialization(delivery: Delivery, root: Path, *, limits: DeliveryLimits = DeliveryLimits()) -> None:
    """Exact inventory, immutable modes, no links, and actual bytes on EVERY call."""
    verify_delivery(delivery, limits=limits)
    with _directory(root) as fd:
        _verify_tree(fd, delivery.file_table())


def materialize(delivery: Delivery, root: Path, *, limits: DeliveryLimits = DeliveryLimits()) -> Path:
    """Create a new explicit root, or reuse a byte-identical immutable root.

    Parent must exist. Never chmod/overwrite an existing tree. Failed new writes
    leave a conflicting incomplete root, never a valid delivery or silent repair.
    """
    verify_delivery(delivery, limits=limits)
    with _directory(root.parent) as parent:
        exists = False
        try:
            os.mkdir(root.name, 0o700, dir_fd=parent)
        except FileExistsError:
            exists = True
        if exists:
            verify_materialization(delivery, root, limits=limits)
            return root
        with _directory(root) as fd:
            for directory in sorted(_directories(), key=lambda item: (item.count("/"), item)):
                os.mkdir(directory, 0o700, dir_fd=fd)
            for file in delivery.files:
                target = os.open(file.path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o400, dir_fd=fd)
                with os.fdopen(target, "wb") as stream:
                    stream.write(file.content)
                    stream.flush()
                    os.fsync(stream.fileno())
            for directory in sorted(_directories(), reverse=True):
                os.chmod(directory, 0o500, dir_fd=fd, follow_symlinks=False)
            os.fchmod(fd, 0o500)
            _verify_tree(fd, delivery.file_table())
    return root


def bootstrap_module(delivery: Delivery) -> ModuleType:
    """Execute ONLY the verified helper in a new private namespace, not sys.modules.

    No authenticity claim: the consumer must trust the notebook's source. This
    helper deliberately avoids postponed dataclass annotations, so its private
    bootstrap needs neither sys.modules registration nor a custom importer.
    """
    verify_delivery(delivery)
    namespace = ModuleType("_abacus_delivery_bootstrap")
    source = delivery.file_table()[HELPER_PATH]
    try:
        exec(compile(source, "<abacus-delivery-bootstrap>", "exec"), namespace.__dict__)
        return namespace
    except Exception:
        pass
    raise DeliveryError("INVALID_DELIVERY")


@dataclass(frozen=True, slots=True)
class _ModuleBinding:
    name: str
    module: ModuleType
    origin: str
    package_path: tuple[str, ...] | None
    attributes: tuple[tuple[str, object], ...]


@dataclass(frozen=True, slots=True)
class LoadRecord:
    """Immutable observation returned only by a session's verified import.

    Constructing a lookalike cannot install a record into a fresh session.
    Module references intentionally preserve object identity, not deep copies.
    """
    source_sha256: str
    resource_sha256: str
    execution_sha256: str
    root: Path
    modules: tuple[_ModuleBinding, ...]


class CheckedOperation[T_co](Protocol):
    def __call__(self) -> T_co:
        pass


def _module_paths(root: Path) -> dict[str, str]:
    result = {}
    for path in SOURCE_PATHS:
        if path.startswith("src/") and path.endswith(".py"):
            name = path[4:-3].replace("/", ".").removesuffix(".__init__")
            result[name] = str(root / path)
        elif path.startswith("notebook/"):
            result[Path(path).stem] = str(root / path)
    return result


def _loaded_names() -> set[str]:
    wrappers = {Path(path).stem for path in SOURCE_PATHS if path.startswith("notebook/")}
    return {name for name in sys.modules if name == "abacus_core" or name.startswith("abacus_core.") or name in wrappers}


def _binding(name: str, expected_origin: str) -> _ModuleBinding:
    module = sys.modules.get(name)
    if not isinstance(module, ModuleType):
        raise DeliveryError("RESTART_REQUIRED")
    origin = module.__dict__.get("__file__")
    spec = module.__dict__.get("__spec__")
    if origin != expected_origin or not isinstance(spec, importlib.machinery.ModuleSpec) or spec.origin != expected_origin:
        raise DeliveryError("RESTART_REQUIRED")
    package_path: tuple[str, ...] | None = None
    if "__path__" in module.__dict__:
        raw_path = module.__dict__["__path__"]
        if type(raw_path) is not list or raw_path != [str(Path(expected_origin).parent)]:
            raise DeliveryError("RESTART_REQUIRED")
        package_path = (str(Path(expected_origin).parent),)
    attributes = tuple(sorted((key, value) for key, value in module.__dict__.items()
                              if callable(value) or isinstance(value, ModuleType)))
    return _ModuleBinding(name, module, expected_origin, package_path, attributes)


class DeliverySession:
    """One process/kernel load lifetime. Keep this exact object across reruns."""

    def __init__(self) -> None:
        self._record: LoadRecord | None = None

    @property
    def record(self) -> LoadRecord | None:
        return self._record

    def import_verified(self, delivery: Delivery, root: Path, *,
                        modules: Sequence[str] = ("abacus_core.delivery",)) -> LoadRecord:
        """Ordinary qualified imports from verified files; never replace modules."""
        with _LOCK:
            if self._record is not None:
                self.verify_current(delivery)
                if root != self._record.root or not set(modules) <= {item.name for item in self._record.modules}:
                    raise DeliveryError("RESTART_REQUIRED")
                return self._record
            if _loaded_names():
                raise DeliveryError("RESTART_REQUIRED")
            verify_materialization(delivery, root)
            paths = _module_paths(root)
            if not modules or len(set(modules)) != len(modules) or any(name not in paths for name in modules):
                raise DeliveryError("INVALID_DELIVERY")
            old_path, old_bytecode = list(sys.path), sys.dont_write_bytecode
            failed = False
            try:
                sys.path[:0] = [str(root / "src"), str(root / "notebook")]
                sys.dont_write_bytecode = True
                importlib.invalidate_caches()
                for name in modules:
                    importlib.import_module(name)
                names = _loaded_names()
                if not names <= paths.keys():
                    raise DeliveryError("RESTART_REQUIRED")
                bindings = tuple(_binding(name, paths[name]) for name in sorted(names))
                verify_materialization(delivery, root)
            except Exception:
                # A partial import is unknown loaded state. Never purge/swizzle it.
                failed = True
            finally:
                sys.path[:] = old_path
                sys.dont_write_bytecode = old_bytecode
            if failed:
                raise DeliveryError("RESTART_REQUIRED")
            self._record = LoadRecord(delivery.manifest.source_sha256, delivery.manifest.resource_sha256,
                                      delivery.manifest.execution_sha256, root, bindings)
            return self._record

    def verify_current(self, delivery: Delivery) -> LoadRecord:
        """Fail before executable definitions or fit, including loaded-A/current-B."""
        record = self._record
        if record is None:
            raise DeliveryError("RESTART_REQUIRED")
        failed = False
        try:
            verify_delivery(delivery)
            if (record.source_sha256, record.resource_sha256, record.execution_sha256) != (
                delivery.manifest.source_sha256, delivery.manifest.resource_sha256, delivery.manifest.execution_sha256,
            ):
                raise DeliveryError("RESTART_REQUIRED")
            verify_materialization(delivery, record.root)
            if _loaded_names() != {binding.name for binding in record.modules}:
                raise DeliveryError("RESTART_REQUIRED")
            for binding in record.modules:
                current = _binding(binding.name, binding.origin)
                if (current.module is not binding.module or current.package_path != binding.package_path
                        or len(current.attributes) != len(binding.attributes)
                        or any(a != b or first is not second for (a, first), (b, second)
                               in zip(current.attributes, binding.attributes, strict=True))):
                    raise DeliveryError("RESTART_REQUIRED")
        except (DeliveryError, OSError):
            failed = True
        if failed:
            raise DeliveryError("RESTART_REQUIRED")
        return record

    def checked_call[T](self, delivery: Delivery, operation: CheckedOperation[T]) -> T:
        with _LOCK:
            self.verify_current(delivery)
            return operation()
