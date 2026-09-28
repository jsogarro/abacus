"""Optional local authoring helper for the bounded, labeled research excerpts.

Only ``abacus_core.series`` decides declaration/evidence validity. These spans
prove consistency with a captured source, not provider qualification or complete
research context. A clone cannot verify hashes of originals it does not have.

Use explicit, resolved absolute roots. ``recheck_snapshot`` rereads live originals,
configs and resources on every call; promotion consumes its returned bytes and
``evidence_documents()``. Never use an earlier success to approve later edits.
Publication is exclusive, with snapshot.json last; partial/conflicting resources
require an explicit author decision and are never repaired or overwritten here.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import stat
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import NoReturn, TypedDict, cast

from abacus_core.series import (
    SeriesConfigError,
    SeriesContract,
    SeriesRegistry,
    canonical_config_digest,
    is_source_preview_schema,
    validate_series_config,
)

CONFIG_PATHS = ("config/alfred_series.json", "config/macro_data_contract.json")
RESOURCE_PATHS = (
    "resources/evidence/combined.excerpt.md",
    "resources/evidence/companion.excerpt.md",
    "resources/evidence/snapshot.json",
)
_NAMES = ("combined", "companion")
_MAX_BYTES = 4 * 1024 * 1024
_HEADING = re.compile(r"^(#{1,6})\s")
_BULLET = re.compile(r"^\s*(?:[-*+] |\d+[.)] )")
# Deliberate document-specific context, in addition to enclosing section prose
# and table headings. Missing/renamed anchors require an authoring review.
_CONTEXT = {
    "combined": (
        "### 1.1 Targets and evidence rules",
        "## Appendix E. Coverage reconciliation and limits",
        "## Appendix F. Data feasibility and release contract",
    ),
    "companion": ("## How to use this document",),
}


class SnapshotError(ValueError):
    """An input changed, or a resource cannot be safely verified/published."""


class Commitment(TypedDict):
    path: str
    sha256: str
    byte_length: int


class Span(TypedDict):
    source_line: int
    source_byte_start: int
    source_byte_end: int
    excerpt_byte_start: int
    excerpt_byte_end: int
    sha256: str


class Document(TypedDict):
    name: str
    original: Commitment
    excerpt: Commitment
    spans: list[Span]
    locators: dict[str, list[int]]


@dataclass(frozen=True)
class FileBytes:
    path: str
    data: bytes

    def commitment(self) -> Commitment:
        return {"path": self.path, "sha256": _sha(self.data), "byte_length": len(self.data)}


@dataclass(frozen=True)
class EvidenceSnapshot:
    inputs: tuple[FileBytes, ...]
    resources: tuple[FileBytes, ...]

    def evidence_documents(self) -> dict[str, str]:
        """Return supplied-text arguments for the central series validator."""
        return {name: resource.data.decode("utf-8")
                for name, resource in zip(_NAMES, self.resources[:2], strict=True)}


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _root(root: Path) -> Path:
    if not root.is_absolute() or root.resolve(strict=True) != root or not root.is_dir():
        raise SnapshotError("An explicit resolved absolute directory root is required")
    return root


def _path(root: Path, relative: str) -> Path:
    parts = PurePosixPath(relative)
    if (parts.is_absolute() or not parts.parts or ".." in parts.parts
            or str(parts) != relative or "\\" in relative):
        raise SnapshotError("Unsafe relative resource path")
    path = root / relative
    if path.resolve() != path:
        raise SnapshotError(f"Symlink resource path: {relative}")
    return path


def _identity(info: os.stat_result) -> tuple[int, int, int, int, int]:
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns


def _read(root: Path, relative: str) -> FileBytes:
    try:
        path = _path(root, relative)
        descriptor = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
        with os.fdopen(descriptor, "rb") as stream:
            before = os.fstat(stream.fileno())
            if not stat.S_ISREG(before.st_mode) or before.st_size > _MAX_BYTES:
                raise SnapshotError(f"Not a bounded regular file: {relative}")
            data = stream.read(_MAX_BYTES + 1)
            after = os.fstat(stream.fileno())
        if (len(data) > _MAX_BYTES or len(data) != before.st_size
                or _identity(before) != _identity(after)
                or _identity(after) != _identity(path.lstat())):
            raise SnapshotError(f"Input drift while reading: {relative}")
        return FileBytes(relative, data)
    except OSError as exc:
        raise SnapshotError(f"Cannot read resource: {relative}") from exc


def _recheck_inputs(root: Path, inputs: tuple[FileBytes, ...]) -> None:
    _root(root)
    for original in inputs:
        if _read(root, original.path) != original:
            raise SnapshotError(f"Input drift: {original.path}")


def _json(data: bytes) -> object:
    def pairs(items: list[tuple[str, object]]) -> dict[str, object]:
        result: dict[str, object] = {}
        for key, value in items:
            if key in result:
                raise SnapshotError("Duplicate configuration JSON key")
            result[key] = value
        return result

    def constant(value: str) -> NoReturn:
        raise SnapshotError("Nonfinite configuration JSON constant")

    try:
        result: object = json.loads(data.decode("utf-8"), object_pairs_hook=pairs,
                                    parse_constant=constant)
        return result
    except (UnicodeError, ValueError) as exc:
        raise SnapshotError("Invalid configuration JSON") from exc


def _source_paths(registry: object) -> dict[str, str]:
    paths: object = registry.get("evidence_documents") if isinstance(registry, dict) else None
    if not isinstance(paths, dict) or set(paths) != set(_NAMES):
        raise SnapshotError("Expected combined and companion research paths")
    result: dict[str, str] = {}
    for name in _NAMES:
        path: object = paths[name]
        if not isinstance(path, str) or not path.startswith("research/"):
            raise SnapshotError("Expected explicit research-relative source paths")
        result[name] = path
    return result


def _select(lines: list[str], locators: tuple[str, ...], name: str) -> set[int]:
    """Keep every hit, enclosing prose/table headings, and named caveat sections."""
    selected = {i for i, line in enumerate(lines) if any(loc in line for loc in locators)}
    headings = [(i, len(match[1])) for i, line in enumerate(lines)
                if (match := _HEADING.match(line))]
    for anchor in _CONTEXT[name]:
        starts = [i for i, line in enumerate(lines) if line == anchor]
        if not starts:
            raise SnapshotError(f"Missing required context heading: {name}: {anchor}")
        for start in starts:
            level = len(anchor.split(" ", 1)[0])
            end = next((i for i, depth in headings if i > start and depth <= level), len(lines))
            selected.update(range(start, end))
    enclosing: set[int] = set()
    stack: list[tuple[int, int]] = []
    for i, line in enumerate(lines):
        if match := _HEADING.match(line):
            level = len(match[1])
            while stack and stack[-1][1] >= level:
                stack.pop()
            stack.append((i, level))
        if i in selected:
            enclosing.update(start for start, _ in stack)
    # Direct section prose carries the local qualifications. Omit unrelated
    # table rows and list items; retain their matching items' continuation lines.
    for start in sorted(enclosing):
        end = next((i for i, _ in headings if i > start), len(lines))
        i = start
        while i < end:
            if lines[i].lstrip().startswith("|"):
                stop = i + 1
                while stop < end and lines[stop].lstrip().startswith("|"):
                    stop += 1
                if any(j in selected for j in range(i, stop)):
                    selected.update(range(i, min(i + 2, stop)))
                i = stop
            elif _BULLET.match(lines[i]):
                stop = i + 1
                while (stop < end and lines[stop].strip() and not _BULLET.match(lines[stop])
                       and not lines[stop].lstrip().startswith("|")):
                    stop += 1
                if any(j in selected for j in range(i, stop)):
                    selected.update(range(i, stop))
                i = stop
            else:
                selected.add(i)
                i += 1
    return selected


def _excerpt(source: FileBytes, name: str, locators: tuple[str, ...]) -> tuple[FileBytes, Document]:
    text = source.data.decode("utf-8")
    lines = text.splitlines()
    original_lines = [line.encode("utf-8") for line in text.splitlines(keepends=True)]
    selected = _select(lines, locators, name)
    output = bytearray((f"<!-- ABACUS EVIDENCE EXCERPT: {name}; NOT THE FULL DOCUMENT.\n"
                        f"Original relative path: {source.path}\n"
                        "Source gaps are labeled; provenance is in snapshot.json. -->\n\n").encode("utf-8"))
    spans: list[Span] = []
    mapping: dict[str, list[int]] = {loc: [] for loc in locators}
    offset = 0
    for i, raw in enumerate(original_lines):
        if i in selected:
            if i - 1 not in selected:
                output.extend(f"<!-- Original source resumes at line {i + 1}. -->\n".encode("ascii"))
            span: Span = {"source_line": i + 1, "source_byte_start": offset,
                          "source_byte_end": offset + len(raw), "excerpt_byte_start": len(output),
                          "excerpt_byte_end": len(output) + len(raw), "sha256": _sha(raw)}
            for locator in locators:
                if locator in lines[i]:
                    mapping[locator].append(len(spans))
            spans.append(span)
            output.extend(raw)
        offset += len(raw)
    resource = FileBytes(f"resources/evidence/{name}.excerpt.md", bytes(output))
    for locator in locators:
        full = [line for line in lines if locator in line]
        excerpt = [line for line in resource.data.decode("utf-8").splitlines() if locator in line]
        if not full or full != excerpt:
            raise SnapshotError(f"Locator parity failed: {name}: {locator}")
    return resource, {"name": name, "original": source.commitment(), "excerpt": resource.commitment(),
                      "spans": spans, "locators": mapping}


def capture_snapshot(*, source_root: Path) -> EvidenceSnapshot:
    """Capture coherent current bytes, preserving every central-validator locator hit."""
    root = _root(source_root)
    configs = tuple(_read(root, path) for path in CONFIG_PATHS)
    raw_registry, raw_contract = (_json(config.data) for config in configs)
    paths = _source_paths(raw_registry)
    sources = tuple(_read(root, paths[name]) for name in _NAMES)
    inputs = configs + sources
    _recheck_inputs(root, inputs)
    try:
        documents = {name: source.data.decode("utf-8") for name, source in zip(_NAMES, sources, strict=True)}
        validate_series_config(raw_registry, raw_contract, evidence_documents=documents)
        # The central validator has checked every shape and semantic field.
        registry = cast(SeriesRegistry, raw_registry)
        contract = cast(SeriesContract, raw_contract)
        selected_ids = tuple(contract["selection"]["model_v1"])
        if is_source_preview_schema(contract["schema"]):
            if len(registry["series"]) != 33 or tuple(row["id"] for row in registry["series"]) != selected_ids:
                raise SnapshotError("The source-preview snapshot requires its ordered 33-source selection")
        elif len(registry["series"]) != 38:
            raise SnapshotError("The bounded snapshot requires the complete 38-candidate registry")
        references = [ref for row in registry["series"] for ref in row["evidence"]]
        references.extend(item["evidence"] for item in contract["excluded_inputs"])
        resources: list[FileBytes] = []
        records: list[Document] = []
        for name, source in zip(_NAMES, sources, strict=True):
            locators = tuple(sorted({ref["locator"] for ref in references if ref["document"] == name}))
            resource, record = _excerpt(source, name, locators)
            resources.append(resource)
            records.append(record)
        validate_series_config(registry, contract, evidence_documents={
            name: resource.data.decode("utf-8") for name, resource in zip(_NAMES, resources, strict=True)
        })
    except UnicodeError as exc:
        raise SnapshotError("Research source is not UTF-8") from exc
    manifest = {
        "schema": "abacus-evidence-snapshot-v1", "kind": "labeled_excerpts_not_full_documents",
        "byte_offsets": "zero_based_half_open", "source_lines": "one_based_str_splitlines",
        "locator_spans": "zero_based_indices_into_document_spans",
        "context_policy": "enclosing_prose_table_headers_and_named_caveats_v1",
        "config_files": [config.commitment() for config in configs],
        "canonical_config_sha256": canonical_config_digest(registry, contract),
        "registry_count": len(registry["series"]), "exclusion_count": len(contract["excluded_inputs"]),
        "documents": records,
    }
    resources.append(FileBytes(RESOURCE_PATHS[-1], (json.dumps(
        manifest, sort_keys=True, indent=2, ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8")))
    _recheck_inputs(root, inputs)
    return EvidenceSnapshot(inputs, tuple(resources))


def _check_resources(root: Path, snapshot: EvidenceSnapshot) -> None:
    for resource in snapshot.resources:
        if _read(root, resource.path) != resource:
            raise SnapshotError(f"Resource conflicts with live snapshot: {resource.path}")


def recheck_snapshot(*, source_root: Path, resource_root: Path) -> EvidenceSnapshot:
    """Fresh promotion check; reject stale commitments or any missing/different bytes."""
    root = _root(resource_root)
    snapshot = capture_snapshot(source_root=source_root)
    _check_resources(root, snapshot)
    _recheck_inputs(source_root, snapshot.inputs)
    return snapshot


def publish_snapshot(snapshot: EvidenceSnapshot, *, source_root: Path, resource_root: Path) -> None:
    """Write only absent resources; reuse a complete identical snapshot without writes."""
    root = _root(resource_root)
    _recheck_inputs(source_root, snapshot.inputs)
    if capture_snapshot(source_root=source_root) != snapshot:
        raise SnapshotError("Candidate does not match freshly captured inputs/resources")
    paths = [_path(root, resource.path) for resource in snapshot.resources]
    if any(path.exists() for path in paths):
        _check_resources(root, snapshot)
        _recheck_inputs(source_root, snapshot.inputs)
        return
    paths[0].parent.mkdir(parents=True, exist_ok=True)
    # A complete manifest is published last. Failed writes clean up only files
    # created by this attempt, with unchanged inode/metadata and intended bytes.
    created: list[tuple[Path, FileBytes, os.stat_result]] = []
    try:
        for path, resource in zip(paths, snapshot.resources, strict=True):
            _recheck_inputs(source_root, snapshot.inputs)
            _path(root, resource.path)
            with path.open("xb") as stream:
                try:
                    stream.write(resource.data)
                    stream.flush()
                    os.fsync(stream.fileno())
                finally:
                    created.append((path, resource, os.fstat(stream.fileno())))
        _check_resources(root, snapshot)
        _recheck_inputs(source_root, snapshot.inputs)
    except (OSError, SnapshotError):
        for path, resource, owned in reversed(created):
            try:
                if (_identity(path.lstat()) == _identity(owned)
                        and resource.data.startswith(_read(root, resource.path).data)):
                    path.unlink()
            except (OSError, SnapshotError):
                pass  # Preserve any competing replacement/edit or inaccessible file.
        raise


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("write", "check"))
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--resource-root", type=Path, required=True)
    args = parser.parse_args()
    try:
        if args.mode == "write":
            candidate = capture_snapshot(source_root=args.source_root)
            publish_snapshot(candidate, source_root=args.source_root, resource_root=args.resource_root)
        else:
            candidate = recheck_snapshot(source_root=args.source_root, resource_root=args.resource_root)
    except (OSError, SnapshotError, SeriesConfigError) as exc:
        parser.exit(1, f"Evidence snapshot rejected: {exc}\n")
    print(f"Evidence snapshot {args.mode}: {_sha(candidate.resources[-1].data)}")


if __name__ == "__main__":
    main()
