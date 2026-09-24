"""Bounded, read-only CSV source replay from an explicit absolute data root.

Call SnapshotStore.read BEFORE deriving identities or consulting any tensor or
derived cache. Only SnapshotAbsent permits a later, separately authorized source
acquisition. This module has no client, key, clock, transport, writer or fallback.

Supply SnapshotExpectations from the explicitly chosen registry/contract/evidence
and resource fingerprint. Historical reads use snapshot_id and the historical
expectations, independently of selection.csv or the current panel. None means
resources are unavailable, never permission to substitute current resources.
inspect_manifest exposes bounded envelope metadata for resource resolution; it
is NOT a compatible hit or full integrity validation. CI can enumerate retained
directory names and call read for each, continuing after independent failures.

Source code hashes record acquisition provenance; supported wire/normalizer
versions and explicit scope/resources determine compatibility. CSV consistency
and even locally verified bodies do not establish authenticity or qualification.
"""
from __future__ import annotations

import hashlib
import math
import os
import re
import stat
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Literal, TypedDict, cast

import pandas as pd

from .alfred import (attach_alfred_temporal_sidecar, normalize_alfred_source,
                     validate_alfred_metadata, validate_alfred_page)
from .alfred_types import RawMissingObservation, RawObservation
from .contracts import (
    AcquisitionRequestV1, CsvObservationV1, CsvReceiptV1, CsvSnapshotManifestV1,
    CSV_SELECTION_COLUMNS_V1, CSV_MANIFEST_COLUMNS_V1, CSV_OBSERVATION_COLUMNS_V1,
    CSV_RECEIPT_COLUMNS_V1, CsvFileCommitmentV1,
)
from .provenance import (
    AcquisitionArtifactV1, EconomicContentV1, EconomicObservationV1, ReceiptReferenceV1,
    SourceMetadataV1, SourceObservationV1, acquisition_artifact_sha256_v1,
    declaration_sha256_v1, economic_content_sha256_v1, identity_bytes_v1,
)
from .series import (
    SeriesContract, SeriesDeclaration, SeriesRegistry, canonical_config_digest,
    selected_series, validate_series_config,
)
from . import temporal as _temporal
from .temporal import EVENT_COLUMNS, DateLike, validate_events
from .types import AcquisitionPurpose, JSONValue, SelectionPurpose, decode_json

__all__ = ["SnapshotStore", "SnapshotExpectations", "Snapshot", "SnapshotAbsent",
           "SnapshotError", "SnapshotIssue", "SnapshotIssueCode", "SnapshotRole", "ReadLimits"]

# The CSV manifest and selector remain V1-only. A successor companion scope
# may use the same coordination directory, but it cannot be read or written by
# this V1 storage contract until its own manifest contract is delivered.
V1_PURPOSES: tuple[SelectionPurpose, ...] = ("model_v1", "cadence_probes")
COORDINATION_PURPOSES: tuple[AcquisitionPurpose, ...] = (
    "model_v1", "cadence_probes", "qualification_companions")

type SnapshotRole = Literal["root", "purpose", "selection", "snapshot", "manifest",
                            "observations", "receipts", "raw_body", "resources"]
type SnapshotIssueCode = Literal[
    "UNSAFE_PATH", "UNREADABLE", "LIMIT_EXCEEDED", "INCOMPLETE", "ORPHANED_STORE",
    "PINNED_SNAPSHOT_MISSING", "UNSUPPORTED_SCHEMA", "INVALID_CSV", "INVALID_JSON",
    "INVALID_CONTRACT", "FILE_COMMITMENT_MISMATCH", "IDENTITY_MISMATCH",
    "INCOMPATIBLE_SCOPE", "INCOMPATIBLE_RESOURCES", "UNSUPPORTED_HISTORICAL_RESOURCES",
    "INVALID_OBSERVATIONS", "DUPLICATE_OBSERVATION", "INVALID_METADATA", "INVALID_PAGES",
    "PAYLOAD_MISMATCH", "RETRIEVAL_MISMATCH", "BODY_DIGEST_MISMATCH",
]


class SnapshotIssue(TypedDict):
    code: SnapshotIssueCode
    role: SnapshotRole


class SnapshotError(ValueError):
    """Stable, input-independent diagnostics; no cells, paths or parser chains."""

    def __init__(self, code: SnapshotIssueCode, role: SnapshotRole) -> None:
        self.code = code
        self.role = role
        super().__init__(f"CSV snapshot: {code} ({role}).")

    def errors(self) -> list[SnapshotIssue]:
        return [{"code": self.code, "role": self.role}]


def _require(condition: bool, code: SnapshotIssueCode, role: SnapshotRole) -> None:
    if not condition:
        raise SnapshotError(code, role)


def _checked[T](code: SnapshotIssueCode, role: SnapshotRole, action: Callable[[], T]) -> T:
    try:
        return action()
    except SnapshotError:
        raise
    except (ValueError, TypeError, KeyError, OSError, OverflowError, RecursionError):
        pass
    # Deliberately outside the handler: even suppressed __context__ may hold data.
    raise SnapshotError(code, role) from None


def _digest(value: str, role: SnapshotRole) -> str:
    _require(type(value) is str and re.fullmatch(r"[0-9a-f]{64}", value) is not None,
             "INVALID_CONTRACT", role)
    return value


@dataclass(frozen=True, slots=True)
class ReadLimits:
    """Per-call ceilings, including optional bodies; no global CSV parser changes."""

    file_bytes: int = 128 * 1024 * 1024
    total_bytes: int = 256 * 1024 * 1024
    rows: int = 1_000_000
    directory_entries: int = 4096

    def __post_init__(self) -> None:
        for value, ceiling in ((self.file_bytes, 1 << 30), (self.total_bytes, 4 << 30),
                               (self.rows, 5_000_000), (self.directory_entries, 100_000)):
            _require(type(value) is int and 0 < value <= ceiling, "LIMIT_EXCEEDED", "root")


@dataclass(frozen=True, slots=True, init=False)
class SnapshotExpectations:
    """Detached, centrally validated request/declarations and explicit resources.

    resource_sha256 is the caller's verified resource-table fingerprint, not an
    inferred hash of ambient research. Configuration identity is recomputed using
    canonical_config_digest. Supply the matching historical configuration for a
    pinned read. No current source-code digest or runtime/fit identity is needed.
    """

    request: AcquisitionRequestV1
    config_sha256: str
    resource_sha256: str
    _declarations: tuple[SeriesDeclaration, ...] = field(repr=False)

    def __init__(self, *, request: AcquisitionRequestV1, registry: SeriesRegistry,
                 contract: SeriesContract, evidence_documents: Mapping[str, str], resource_sha256: str) -> None:
        registry, contract = deepcopy(registry), deepcopy(contract)
        def validate() -> tuple[SeriesDeclaration, ...]:
            validate_series_config(registry, contract, evidence_documents=evidence_documents)
            declarations = tuple(selected_series(registry, contract, request.purpose))
            _require(tuple(row["id"] for row in declarations) == request.series_ids,
                     "INCOMPATIBLE_SCOPE", "resources")
            _require((request.realtime_start, request.realtime_end) == ("1776-07-04", "9999-12-31"),
                     "INCOMPATIBLE_SCOPE", "resources")
            return deepcopy(declarations)
        # The nonoptional supplied-text mapping prevents central resource fallback.
        _require(isinstance(evidence_documents, Mapping), "INCOMPATIBLE_RESOURCES", "resources")
        declarations = _checked("INCOMPATIBLE_RESOURCES", "resources", validate)
        object.__setattr__(self, "request", AcquisitionRequestV1(request.to_dict()))
        object.__setattr__(self, "config_sha256", canonical_config_digest(registry, contract))
        object.__setattr__(self, "resource_sha256", _digest(resource_sha256, "resources"))
        object.__setattr__(self, "_declarations", declarations)

    @property
    def declarations(self) -> tuple[SeriesDeclaration, ...]:
        return deepcopy(self._declarations)


@dataclass(frozen=True, slots=True)
class SnapshotAbsent:
    """Only an absent or literally empty purpose directory, never a pinned read."""

    purpose: SelectionPurpose
    state: Literal["absent"] = field(default="absent", init=False)


@dataclass(frozen=True, slots=True, init=False)
class Snapshot:
    """Complete compatible replay, with detached data and truthful evidence refs."""

    state: Literal["complete_compatible"] = field(default="complete_compatible", init=False)
    _manifest: CsvSnapshotManifestV1 = field(repr=False)
    _events: pd.DataFrame = field(repr=False, compare=False)
    _economic: EconomicContentV1 = field(repr=False)
    _receipts: tuple[ReceiptReferenceV1, ...] = field(repr=False)
    _state_history: pd.DataFrame | None = field(default=None, repr=False, compare=False)

    def __init__(self, manifest: CsvSnapshotManifestV1, events: pd.DataFrame, economic: EconomicContentV1,
                 receipts: tuple[ReceiptReferenceV1, ...]) -> None:
        object.__setattr__(self, "state", "complete_compatible")
        object.__setattr__(self, "_manifest", CsvSnapshotManifestV1(manifest.to_dict()))
        object.__setattr__(self, "_events", deepcopy(events))
        # EconomicContentV1 is a frozen tree of frozen dataclasses and tuples, so
        # sharing it is safe; deep-copying 689k observations cost tens of seconds
        # on construction and again on every access.
        object.__setattr__(self, "_economic", economic)
        object.__setattr__(self, "_receipts", deepcopy(receipts))
        object.__setattr__(self, "_state_history", None)

    @property
    def manifest(self) -> CsvSnapshotManifestV1:
        return CsvSnapshotManifestV1(self._manifest.to_dict())

    @property
    def snapshot_id(self) -> str:
        return self._manifest.acquisition_artifact_sha256

    @property
    def economic_content_sha256(self) -> str:
        return self._manifest.economic_content_sha256

    @property
    def events(self) -> pd.DataFrame:
        return deepcopy(self._events)

    def events_asof(self, origin: DateLike) -> pd.DataFrame:
        return _checked("INVALID_OBSERVATIONS", "observations",
                        lambda: _temporal.events_asof(self.events, origin))

    def events_asof_state(self, origin: DateLike, first: bool = False) -> pd.DataFrame:
        """Return the explicit finite/missing/withdrawn view for an origin."""
        return _checked("INVALID_OBSERVATIONS", "observations",
                        lambda: _temporal.events_asof_state(self.events, origin, first))

    def events_with_state(self) -> pd.DataFrame:
        """Return the complete explicit state history for the cached events.

        Built once per snapshot (it is a pure function of the cached events) and
        handed out as a detached copy on every call.
        """
        history = self._state_history
        if history is None:
            history = _checked("INVALID_OBSERVATIONS", "observations",
                               lambda: _temporal.events_with_state(self.events))
            object.__setattr__(self, "_state_history", history)
        return deepcopy(history)

    @property
    def economic_content(self) -> EconomicContentV1:
        return self._economic

    @property
    def raw_observations(self) -> tuple[RawObservation, ...]:
        return tuple(row.source.to_raw_observation() for row in self._economic.observations)

    @property
    def raw_missing_observations(self) -> tuple[RawObservation, ...]:
        return tuple(row.source.to_raw_observation() for row in self._economic.observations if row.native_value is None)

    @property
    def receipts(self) -> tuple[ReceiptReferenceV1, ...]:
        return deepcopy(self._receipts)

    @property
    def provenance(self) -> dict[str, JSONValue]:
        # This is the committed envelope, not an invented run or release record.
        return self._manifest.to_dict()


class _Reader:
    def __init__(self, root: Path, limits: ReadLimits) -> None:
        self.root = root
        self.limits = limits
        self.bytes_read = 0

    @contextmanager
    def directory(self, parts: tuple[str, ...], role: SnapshotRole) -> Iterator[int | None]:
        """Walk descriptor-relative directories; never follow a symlink, even an ancestor."""
        descriptor: int | None = None
        try:
            flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
            descriptor = _checked("UNREADABLE", role, lambda: os.open(self.root.anchor, flags))
            for component in (*self.root.parts[1:], *parts):
                parent = descriptor
                try:
                    child = os.open(component, flags, dir_fd=parent)
                except FileNotFoundError:
                    os.close(descriptor)
                    descriptor = None
                    break
                except OSError:
                    failed = True
                else:
                    failed = False
                    os.close(descriptor)
                    descriptor = child
                _require(not failed, "UNSAFE_PATH", role)
            yield descriptor
        finally:
            if descriptor is not None:
                os.close(descriptor)

    def entries(self, parts: tuple[str, ...], role: SnapshotRole) -> tuple[str, ...] | None:
        with self.directory(parts, role) as descriptor:
            if descriptor is None:
                return None
            def scan() -> tuple[str, ...]:
                entries: list[str] = []
                with os.scandir(descriptor) as iterator:
                    for item in iterator:
                        _require(len(entries) < self.limits.directory_entries, "LIMIT_EXCEEDED", role)
                        entries.append(item.name)
                return tuple(sorted(entries))
            return _checked("UNREADABLE", role, scan)

    def file(self, parts: tuple[str, ...], role: SnapshotRole) -> bytes | None:
        with self.directory(parts[:-1], role) as directory:
            if directory is None:
                return None
            descriptor: int | None = None
            try:
                descriptor = os.open(parts[-1], os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=directory)
            except FileNotFoundError:
                return None
            except OSError:
                pass
            _require(descriptor is not None, "UNREADABLE", role)
            assert descriptor is not None
            try:
                def read() -> bytes:
                    before = os.fstat(descriptor)
                    _require(stat.S_ISREG(before.st_mode), "UNSAFE_PATH", role)
                    remaining = min(self.limits.file_bytes, self.limits.total_bytes - self.bytes_read)
                    _require(0 <= before.st_size <= remaining, "LIMIT_EXCEEDED", role)
                    chunks: list[bytes] = []
                    size = 0
                    while True:
                        chunk = os.read(descriptor, min(64 * 1024, remaining + 1 - size))
                        if not chunk:
                            break
                        chunks.append(chunk)
                        size += len(chunk)
                        _require(size <= remaining, "LIMIT_EXCEEDED", role)
                    after = os.fstat(descriptor)
                    _require((before.st_size, before.st_mtime_ns, before.st_ctime_ns) ==
                             (after.st_size, after.st_mtime_ns, after.st_ctime_ns) and size == before.st_size,
                             "FILE_COMMITMENT_MISMATCH", role)
                    self.bytes_read += size
                    return b"".join(chunks)
                return _checked("UNREADABLE", role, read)
            finally:
                os.close(descriptor)

    def required_file(self, parts: tuple[str, ...], role: SnapshotRole) -> bytes:
        data = self.file(parts, role)
        _require(data is not None, "INCOMPLETE", role)
        assert data is not None
        return data


def _csv(data: bytes, columns: tuple[str, ...], limit: int, role: SnapshotRole) -> list[list[str]]:
    """Linear strict QUOTE_ALL decoder, including embedded LF and doubled quotes.

    csv.reader's field ceiling is process-global and too small for archive pages.
    This fixed-dialect decoder instead shares the per-read byte/row bounds, never
    changing global state or allowing implicit NA, date or number conversion.
    """
    text = _checked("INVALID_CSV", role, lambda: data.decode("utf-8", errors="strict"))
    _require(bool(text) and not text.startswith("\ufeff"), "INVALID_CSV", role)
    rows: list[list[str]] = []
    row: list[str] = []
    position = 0
    while position < len(text):
        _require(text[position] == '"', "INVALID_CSV", role)
        position += 1
        pieces: list[str] = []
        while True:
            end = text.find('"', position)
            _require(end >= 0, "INVALID_CSV", role)
            pieces.append(text[position:end])
            position = end + 1
            if position < len(text) and text[position] == '"':
                pieces.append('"')
                position += 1
            else:
                break
        row.append("".join(pieces))
        _require(len(row) <= len(columns) and position < len(text), "INVALID_CSV", role)
        delimiter = text[position]
        position += 1
        _require(delimiter in (",", "\n"), "INVALID_CSV", role)
        if delimiter == "\n":
            _require(len(row) == len(columns), "INVALID_CSV", role)
            _require(len(rows) <= limit, "LIMIT_EXCEEDED", role)
            rows.append(row)
            row = []
        else:
            _require(position < len(text), "INVALID_CSV", role)
    _require(not row and bool(rows) and tuple(rows[0]) == columns, "INVALID_CSV", role)
    return rows[1:]


def _json(text: str, role: SnapshotRole) -> dict[str, JSONValue]:
    value = _checked("INVALID_JSON", role, lambda: decode_json(text))
    _require(isinstance(value, dict), "INVALID_JSON", role)
    assert isinstance(value, dict)
    _require(identity_bytes_v1(value).decode("utf-8") == text, "INVALID_JSON", role)
    return value


def _integer(text: str, role: SnapshotRole) -> int:
    value = _checked("INVALID_CONTRACT", role, lambda: int(text))
    _require(str(value) == text, "INVALID_CONTRACT", role)
    return value


def _observation(cells: list[str]) -> SourceObservationV1:
    payload: dict[str, JSONValue] = dict(zip(CSV_OBSERVATION_COLUMNS_V1, cells, strict=True))
    kind, text = cells[4:]
    if kind == "null":
        _require(text == "", "INVALID_CONTRACT", "observations")
        payload["raw_value"] = None
    elif kind == "int":
        payload["raw_value"] = _integer(text, "observations")
    elif kind == "float":
        value = _checked("INVALID_CONTRACT", "observations", lambda: float(text))
        _require(math.isfinite(value) and repr(value) == text, "INVALID_CONTRACT", "observations")
        payload["raw_value"] = value
    return _checked("INVALID_CONTRACT", "observations", lambda: CsvObservationV1(payload).to_source())


def _receipt(cells: list[str]) -> CsvReceiptV1:
    payload: dict[str, JSONValue] = dict(zip(CSV_RECEIPT_COLUMNS_V1, cells, strict=True))
    payload["page_index"] = _integer(cells[3], "receipts")
    payload["request_json"] = _json(cells[5], "receipts")
    payload["status_code"] = None if cells[7] == "" else _integer(cells[7], "receipts")
    payload["entity_sha256"] = cells[9] or None
    payload["payload_json"] = _json(cells[10], "receipts")
    receipt = _checked("INVALID_CONTRACT", "receipts", lambda: CsvReceiptV1(payload))
    _require(receipt.to_dict()["retrieved_at_utc"] == cells[6], "INVALID_CONTRACT", "receipts")
    return receipt


def _same(left: dict[str, JSONValue], right: dict[str, JSONValue]) -> bool:
    # Python's == conflates True/1 and 1/1.0, including inside nested JSON.
    return identity_bytes_v1(left) == identity_bytes_v1(right)


def _observation_key(row: SourceObservationV1) -> tuple[str, str, str]:
    return row.series, row.date, row.realtime_start


def _source_json(row: SourceObservationV1) -> dict[str, JSONValue]:
    return {"series": row.series, "date": row.date, "realtime_start": row.realtime_start,
            "realtime_end": row.realtime_end, "value": row.raw_value}


def _ordered_rows(rows: list[SourceObservationV1], request: AcquisitionRequestV1,
                  *, require_order: bool) -> list[SourceObservationV1]:
    keys = [_observation_key(row) for row in rows]
    _require(len(keys) == len(set(keys)), "DUPLICATE_OBSERVATION", "observations")
    for row in rows:
        _require(row.series in request.series_ids and request.observation_start <= row.date <= request.observation_end,
                 "INCOMPATIBLE_SCOPE", "observations")
    order = {sid: index for index, sid in enumerate(request.series_ids)}
    result = sorted(rows, key=lambda row: (order[row.series], row.date, row.realtime_start, row.realtime_end))
    _require(not require_order or rows == result, "INVALID_OBSERVATIONS", "observations")
    return result


def _committed(data: bytes, commitment: CsvFileCommitmentV1, role: SnapshotRole) -> None:
    _require(len(data) == commitment.byte_count and hashlib.sha256(data).hexdigest() == commitment.sha256,
             "FILE_COMMITMENT_MISMATCH", role)


class SnapshotStore:
    """Read-only storage with absolute, non-symlink roots and no implicit discovery.

    All root ancestors must also be non-symlinks (use an explicitly resolved /tmp
    root on systems where /tmp is an alias). Bounds apply separately to each call.
    Reads never create files or rewrite a selector. Recheck absence under writer
    coordination before any future key access; SnapshotAbsent is not a lock.
    """

    def __init__(self, root: str | os.PathLike[str], *, limits: ReadLimits = ReadLimits()) -> None:
        path = _checked("UNSAFE_PATH", "root", lambda: Path(root))
        _require(path.is_absolute() and ".." not in path.parts and "\x00" not in str(path), "UNSAFE_PATH", "root")
        _checked("UNSAFE_PATH", "root", lambda: str(path).encode("utf-8"))
        self.root = path
        self.limits = limits

    def _manifest(self, reader: _Reader, purpose: SelectionPurpose, snapshot_id: str | None,
                  ) -> tuple[tuple[str, ...], CsvSnapshotManifestV1] | SnapshotAbsent:
        _require(purpose in V1_PURPOSES, "INCOMPATIBLE_SCOPE", "purpose")
        directory: tuple[str, ...] = ("alfred", purpose)
        expected_digest = None
        if snapshot_id is None:
            # Stable locks live outside the strict purpose inventory. A pending
            # acquisition survives process death and must never become absence.
            coordination = reader.entries(("alfred", ".writer"), "purpose")
            if coordination is not None:
                allowed = {f"{name}.{suffix}" for name in COORDINATION_PURPOSES
                           for suffix in ("lock", "pending")}
                _require(set(coordination) <= allowed and f"{purpose}.pending" not in coordination,
                         "ORPHANED_STORE", "purpose")
            entries = reader.entries(directory, "purpose")
            if not entries:
                return SnapshotAbsent(purpose)
            _require(set(entries) == {"selection.csv", "snapshots"}, "ORPHANED_STORE", "purpose")
            selection = _csv(reader.required_file((*directory, "selection.csv"), "selection"),
                             CSV_SELECTION_COLUMNS_V1, 1, "selection")
            _require(len(selection) == 1, "INVALID_CSV", "selection")
            schema, snapshot_id, expected_digest = selection[0]
            _require(schema == "abacus-csv-selection-v1", "UNSUPPORTED_SCHEMA", "selection")
            _digest(snapshot_id, "selection")
            _digest(expected_digest, "selection")
            retained = reader.entries((*directory, "snapshots"), "snapshot")
            _require(retained is not None, "INCOMPLETE", "snapshot")
            assert retained is not None
            _require(all(re.fullmatch(r"[0-9a-f]{64}", name) is not None for name in retained),
                     "ORPHANED_STORE", "snapshot")
        else:
            _digest(snapshot_id, "snapshot")
        directory = (*directory, "snapshots", snapshot_id)
        entries = reader.entries(directory, "snapshot")
        _require(entries is not None, "PINNED_SNAPSHOT_MISSING" if expected_digest is None else "INCOMPLETE", "snapshot")
        _require(set(entries or ()) == {"manifest.csv", "observations.csv", "receipts.csv"}, "INCOMPLETE", "snapshot")
        data = reader.required_file((*directory, "manifest.csv"), "manifest")
        if expected_digest is not None:
            _require(hashlib.sha256(data).hexdigest() == expected_digest, "FILE_COMMITMENT_MISMATCH", "manifest")
        rows = _csv(data, CSV_MANIFEST_COLUMNS_V1, 1, "manifest")
        _require(len(rows) == 1, "INVALID_CSV", "manifest")
        _require(rows[0][0] == "abacus-csv-snapshot-manifest-v1", "UNSUPPORTED_SCHEMA", "manifest")
        payload = _json(rows[0][1], "manifest")
        versions = payload.get("versions")
        _require(isinstance(versions, dict) and versions == {
            "serializer": "abacus-csv-utf8-lf-v1", "normalizer": "abacus-alfred-normalizer-v1",
            "observations": "abacus-csv-observations-v1", "receipts": "abacus-csv-receipts-v1",
            "selection": "abacus-csv-selection-v1"}, "UNSUPPORTED_SCHEMA", "manifest")
        manifest = _checked("INVALID_CONTRACT", "manifest", lambda: CsvSnapshotManifestV1(payload))
        _require(manifest.to_json() == rows[0][1], "INVALID_CONTRACT", "manifest")
        _require(manifest.request.purpose == purpose, "INCOMPATIBLE_SCOPE", "manifest")
        _require(manifest.acquisition_artifact_sha256 == snapshot_id, "IDENTITY_MISMATCH", "snapshot")
        return directory, manifest

    def inspect_manifest(self, purpose: SelectionPurpose, *, snapshot_id: str | None = None,
                         ) -> CsvSnapshotManifestV1 | SnapshotAbsent:
        """Read an envelope for resource resolution; never treat it as validated data."""
        result = self._manifest(_Reader(self.root, self.limits), purpose, snapshot_id)
        return result if isinstance(result, SnapshotAbsent) else result[1]

    def verify_bytes(self, purpose: SelectionPurpose, *, snapshot_id: str | None = None,
                     ) -> CsvSnapshotManifestV1 | SnapshotAbsent:
        """Confirm the snapshot's bytes still match their commitments, without parsing rows.

        The manifest is bound to selection.csv (or addressed by id) and the two
        data files to the manifest's file commitments, as ``read`` checks them.
        Unlike ``read`` it does not recompute the identity digests from the rows,
        does not validate receipts, and does not touch raw bodies: those values
        are taken from the manifest as stated.  A caller that already replayed
        this snapshot must therefore also compare the returned manifest to the
        one it replayed; together that proves the bytes on disk are the bytes
        that were replayed, in the time it takes to hash three files.
        """
        reader = _Reader(self.root, self.limits)
        located = self._manifest(reader, purpose, snapshot_id)
        if isinstance(located, SnapshotAbsent):
            return located
        directory, manifest = located
        _committed(reader.required_file((*directory, "observations.csv"), "observations"),
                   manifest.observations_file, "observations")
        _committed(reader.required_file((*directory, "receipts.csv"), "receipts"),
                   manifest.receipts_file, "receipts")
        return manifest

    def read(self, purpose: SelectionPurpose, *, expectations: SnapshotExpectations | None,
             snapshot_id: str | None = None) -> Snapshot | SnapshotAbsent:
        """Verify bytes, scope, receipts and history before returning compatible data.

        Pinned reads address an immutable entry directly; they neither require nor
        change the current selector. Missing historical resources are explicitly
        incompatible. Every other invalid state raises SnapshotError, never absence.
        """
        reader = _Reader(self.root, self.limits)
        located = self._manifest(reader, purpose, snapshot_id)
        if isinstance(located, SnapshotAbsent):
            return located
        directory, manifest = located
        resource_error: SnapshotIssueCode = ("UNSUPPORTED_HISTORICAL_RESOURCES" if snapshot_id is not None
                                            else "INCOMPATIBLE_RESOURCES")
        _require(expectations is not None, resource_error, "resources")
        assert expectations is not None
        _require(manifest.request.to_json() == expectations.request.to_json(), "INCOMPATIBLE_SCOPE", "manifest")
        _require((manifest.config_sha256, manifest.resource_sha256) ==
                 (expectations.config_sha256, expectations.resource_sha256), resource_error, "resources")
        declarations = expectations.declarations
        declaration_digests = _checked(resource_error, "resources", lambda: [
            (row["id"], declaration_sha256_v1(row)) for row in declarations])
        _require([(row.series, row.declaration_sha256) for row in manifest.declarations] == declaration_digests,
                 resource_error, "resources")
        data = reader.required_file((*directory, "observations.csv"), "observations")
        _committed(data, manifest.observations_file, "observations")
        rows = [_observation(row) for row in _csv(data, CSV_OBSERVATION_COLUMNS_V1, self.limits.rows, "observations")]
        _require(len(rows) == manifest.observations_file.row_count, "FILE_COMMITMENT_MISMATCH", "observations")
        rows = _ordered_rows(rows, manifest.request, require_order=True)
        data = reader.required_file((*directory, "receipts.csv"), "receipts")
        _committed(data, manifest.receipts_file, "receipts")
        receipts = [_receipt(row) for row in _csv(data, CSV_RECEIPT_COLUMNS_V1, self.limits.rows, "receipts")]
        _require(len(receipts) == manifest.receipts_file.row_count, "FILE_COMMITMENT_MISMATCH", "receipts")
        refs = tuple(self._body_reference(reader, receipt) for receipt in receipts)
        self._validate_receipts(manifest, refs, rows, declarations)
        frames: list[pd.DataFrame] = []
        economic_rows: list[EconomicObservationV1] = []
        tombstone_observations: list[RawMissingObservation] = []
        for declaration in declarations:
            sid = declaration["id"]
            source_rows = [row.to_raw_observation() for row in rows if row.series == sid]
            frame, normalized = _checked("INVALID_OBSERVATIONS", "observations", lambda: normalize_alfred_source(
                sid, source_rows, native_cadence=declaration["native_cadence"],
                provider_frequency=declaration["provider_frequency"], period_policy=declaration["period_policy"]))
            economic_rows.extend(normalized)
            supplied_tombstones = frame.attrs.get("tombstone_observations", [])
            _require(isinstance(supplied_tombstones, list), "INVALID_OBSERVATIONS", "observations")
            tombstone_observations.extend(cast(list[RawMissingObservation], supplied_tombstones))
            if not frame.empty:
                frames.append(frame)
        combined = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=EVENT_COLUMNS)
        events = _checked("INVALID_OBSERVATIONS", "observations", lambda: validate_events(combined))
        _require(len(events) == sum(row.native_value is not None for row in economic_rows),
                 "DUPLICATE_OBSERVATION", "observations")
        content = EconomicContentV1(tuple(SourceMetadataV1.from_declaration(row) for row in declarations), tuple(economic_rows))
        economic_digest = _checked("INVALID_OBSERVATIONS", "observations", lambda: economic_content_sha256_v1(content))
        acquisition_digest = _checked("INVALID_CONTRACT", "receipts", lambda: acquisition_artifact_sha256_v1(
            AcquisitionArtifactV1(manifest.request, manifest.source, refs)))
        _require(economic_digest == manifest.economic_content_sha256, "IDENTITY_MISMATCH", "observations")
        _require(acquisition_digest == manifest.acquisition_artifact_sha256, "IDENTITY_MISMATCH", "receipts")
        events.attrs["date_provenance"] = manifest.date_provenance
        events.attrs["raw_observations"] = [row.to_raw_observation() for row in rows]
        raw_missing = [row.source.to_raw_observation() for row in economic_rows if row.native_value is None]
        events.attrs["raw_missing_observations"] = raw_missing
        events.attrs["frequencies"] = {row["id"]: row["native_cadence"] for row in declarations}
        period_policies = {row["id"]: row["period_policy"] for row in declarations}
        events.attrs["period_policies"] = period_policies
        events.attrs["provider_frequencies"] = {row["id"]: row["provider_frequency"] for row in declarations}
        events = _checked("INVALID_OBSERVATIONS", "observations", lambda: attach_alfred_temporal_sidecar(
            events, raw_missing, period_policies, tombstone_observations=tombstone_observations))
        return Snapshot(manifest, events, content, refs)

    @staticmethod
    def _body_reference(reader: _Reader, receipt: CsvReceiptV1) -> ReceiptReferenceV1:
        row = receipt.to_dict()
        if row["body_kind"] != "http_entity_bytes":
            return receipt.to_reference(local_body_availability="not_applicable")
        reference = receipt.to_reference()
        digest = reference.entity_sha256
        assert digest is not None
        body = reader.file(("_raw", "alfred", digest + ".body"), "raw_body")
        if body is None:
            return receipt.to_reference(local_body_availability="raw_bytes_not_distributed")
        _require(hashlib.sha256(body).hexdigest() == digest, "BODY_DIGEST_MISMATCH", "raw_body")
        payload = _checked("INVALID_JSON", "raw_body", lambda: decode_json(body))
        _require(isinstance(payload, dict), "PAYLOAD_MISMATCH", "raw_body")
        assert isinstance(payload, dict)
        _require(_same(payload, reference.payload), "PAYLOAD_MISMATCH", "raw_body")
        return receipt.to_reference(local_body_availability="verified")

    @staticmethod
    def _validate_receipts(manifest: CsvSnapshotManifestV1, refs: tuple[ReceiptReferenceV1, ...],
                           rows: list[SourceObservationV1], declarations: tuple[SeriesDeclaration, ...]) -> None:
        expected_ids = [name for count in manifest.series_counts for name in (
            f"{count.series}:metadata:0", *(f"{count.series}:observations:{page.page_index}" for page in count.pages))]
        _require([ref.receipt_id for ref in refs] == expected_ids, "INVALID_PAGES", "receipts")
        _require(max(datetime.fromisoformat(ref.retrieved_at_utc) for ref in refs) == manifest.archive.retrieved_at_utc,
                 "RETRIEVAL_MISMATCH", "receipts")
        by_id = {ref.receipt_id: ref for ref in refs}
        flattened: list[SourceObservationV1] = []
        request = manifest.request
        for count, declaration in zip(manifest.series_counts, declarations, strict=True):
            metadata = by_id[f"{count.series}:metadata:0"]
            _checked("INVALID_METADATA", "receipts", lambda: validate_alfred_metadata(
                count.series, metadata.payload, declaration=declaration))
            for page in count.pages:
                receipt = by_id[f"{count.series}:observations:{page.page_index}"]
                expected: dict[str, JSONValue] = {
                    "series_id": count.series, "file_type": "json", "observation_start": request.observation_start,
                    "observation_end": request.observation_end, "realtime_start": request.realtime_start,
                    "realtime_end": request.realtime_end, "output_type": 1, "limit": request.options.page_limit,
                    "offset": page.offset, "sort_order": "asc"}
                _require(_same(receipt.request, expected), "INCOMPATIBLE_SCOPE", "receipts")
                payload = receipt.payload
                for key in ("observation_start", "observation_end", "realtime_start", "realtime_end", "output_type", "sort_order", "units"):
                    if key in payload:
                        _require(_same({"value": payload[key]}, {"value": "lin" if key == "units" else expected[key]}),
                                 "INCOMPATIBLE_SCOPE", "receipts")
                total, raw = _checked("INVALID_PAGES", "receipts", lambda: validate_alfred_page(
                    payload, offset=page.offset, page_limit=request.options.page_limit, expected_count=count.observation_count))
                _require((total, len(raw)) == (page.total_count, page.row_count) and
                         (bool(raw) or len(count.pages) == 1), "INVALID_PAGES", "receipts")
                for item in raw:
                    _require("series" not in item or item["series"] == count.series, "INCOMPATIBLE_SCOPE", "receipts")
                    value = item["value"]
                    scalar = {"series": count.series, "date": item.get("date"), "realtime_start": item.get("realtime_start"),
                              "realtime_end": item.get("realtime_end"), "raw_value_type": "null" if value is None else type(value).__name__,
                              "raw_value": value}
                    flattened.append(_checked("INVALID_CONTRACT", "receipts", lambda: CsvObservationV1(scalar).to_source()))
        flattened = _ordered_rows(flattened, request, require_order=False)
        _require(len(rows) == len(flattened) and all(
            _same(_source_json(left), _source_json(right))
            for left, right in zip(rows, flattened, strict=True)), "PAYLOAD_MISMATCH", "receipts")
