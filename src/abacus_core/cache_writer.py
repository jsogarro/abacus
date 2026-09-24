"""Offline CSV serialization and cooperative immutable publication on Mac/Linux.

Storage never receives an acquisition/key callback. The explicit caller uses::

    with SnapshotWriter(data_root).lease("model_v1") as lease:
        source = lease.prepare(expectations=expected)
        if isinstance(source, SnapshotAbsent):
            acquired = explicitly_authorized_acquisition()  # caller code only
            source = lease.publish(acquired, expectations=expected,
                                   source_code_sha256=origin_code_hash)

prepare rechecks the complete source under an exclusive flock, then durably
creates an attempt marker BEFORE returning absence. Plain read never starts an
attempt. Exceptions/process death leave an explicit pending acquisition, which
blocks unpinned reads and further acquisition; historical pinned reads still work.
There is no implicit retry, recovery, purge, source refresh or REBUILD behavior.

Stable locks and data-shaped staging roots are alfred/.writer/PURPOSE.lock and
PURPOSE.pending, outside the reader's strict alfred/PURPOSE inventory. Successful
publication removes its own staging/marker; failed publication retains the marker
and only removes known owned temporary files. Never delete/recreate a lock inode.

This requires a local POSIX filesystem with flock, descriptor-relative no-follow
I/O, directory fsync and atomic exclusive directory rename (macOS renameatx_np or
Linux renameat2). Unsupported systems fail explicitly. All writers must cooperate;
this is not protection against hostile mutation of open directories or hardware
that lies about fsync. A power loss can leave an orphan, never a legitimate new
absence. Rollback after a reported selector error is attempted; a second I/O
failure leaves the marker for inspection, not an assertion of successful repair.
"""
from __future__ import annotations

import ctypes
import errno
import hashlib
import io
import csv
import math
import os
import re
import stat
import sys
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import timedelta
from pathlib import Path
from typing import BinaryIO, Literal

from .alfred import normalize_alfred_source, validate_alfred_page
from .alfred_types import AcquisitionResult, ResponseReceipt
from .cache import (
    V1_PURPOSES, ReadLimits, Snapshot, SnapshotAbsent, SnapshotError,
    SnapshotExpectations,
    SnapshotStore, _Reader, _checked, _digest, _ordered_rows, _require,
)
from .contracts import (
    CSV_MANIFEST_COLUMNS_V1, CSV_OBSERVATION_COLUMNS_V1, CSV_RECEIPT_COLUMNS_V1,
    CSV_SELECTION_COLUMNS_V1, CsvObservationV1, CsvReceiptV1, CsvSnapshotManifestV1,
)
from .provenance import (
    AcquisitionArtifactV1, EconomicContentV1, EconomicObservationV1, ReceiptRole,
    SourceIdentityV1, SourceMetadataV1, acquisition_artifact_sha256_v1,
    declaration_sha256_v1, economic_content_sha256_v1, identity_bytes_v1,
)
from .types import JSONValue, SelectionPurpose, decode_json

__all__ = ["serialize_acquisition", "SerializedSnapshot", "SnapshotWriter", "WriterLease",
           "SnapshotWriteError", "WriteIssueCode"]

type WriteIssueCode = Literal["LEASE_BUSY", "LEASE_CLOSED", "IMMUTABLE_CONFLICT",
                              "SELECTION_CONFLICT", "UNSUPPORTED_PLATFORM", "WRITE_FAILED"]


class SnapshotWriteError(ValueError):
    """Fixed diagnostics: never include paths, arbitrary inputs or exception chains."""

    def __init__(self, code: WriteIssueCode) -> None:
        self.code = code
        super().__init__(f"CSV publication: {code}.")


def _writing[T](action: Callable[[], T]) -> T:
    try:
        return action()
    except SnapshotError as error:
        failure: SnapshotError | SnapshotWriteError = SnapshotError(error.code, error.role)
    except SnapshotWriteError as error:
        failure = SnapshotWriteError(error.code)
    except (ValueError, TypeError, KeyError, OSError, OverflowError, RecursionError):
        failure = SnapshotWriteError("WRITE_FAILED")
    raise failure from None


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _wire(columns: tuple[str, ...], rows: list[list[str]], limits: ReadLimits) -> bytes:
    _require(len(rows) <= limits.rows, "LIMIT_EXCEEDED", "root")
    output = io.StringIO(newline="")
    writer = csv.writer(output, quoting=csv.QUOTE_ALL, lineterminator="\n")
    writer.writerow(columns)
    for row in rows:
        writer.writerow(row)
        _require(output.tell() <= limits.file_bytes, "LIMIT_EXCEEDED", "root")
    data = output.getvalue().encode("utf-8")
    _require(len(data) <= limits.file_bytes, "LIMIT_EXCEEDED", "root")
    return data


@dataclass(frozen=True, slots=True)
class SerializedSnapshot:
    """Deterministic detached bytes, without local paths or replay/write clocks.

    Publication accepts AcquisitionResult, never an unverified serialized carrier.
    Bodies are the supplied originals, even when publication chooses not to retain
    them. This carrier contains no normalized feature frame or executed-run claim.
    """

    manifest: CsvSnapshotManifestV1 = field(repr=False)
    files: tuple[tuple[str, bytes], ...] = field(repr=False)
    selection: bytes = field(repr=False)
    bodies: tuple[tuple[str, bytes], ...] = field(repr=False)

    @property
    def snapshot_id(self) -> str:
        return self.manifest.acquisition_artifact_sha256


def _receipt(receipt: ResponseReceipt, series: str, role: ReceiptRole, index: int,
             limits: ReadLimits) -> tuple[CsvReceiptV1, tuple[str, bytes] | None]:
    # The typed legacy carrier also accepts naive/non-UTC datetimes at runtime.
    # Do not relabel them UTC or infer unsupported request parameters.
    _require(receipt.retrieved_at_utc.utcoffset() == timedelta(0), "INVALID_CONTRACT", "receipts")
    body = receipt.entity_bytes
    _require(body is None or type(body) is bytes, "INVALID_CONTRACT", "raw_body")
    _require(body is None or len(body) <= limits.file_bytes, "LIMIT_EXCEEDED", "raw_body")
    digest = None if body is None else _sha(body)
    row = CsvReceiptV1({
        "receipt_id": f"{series}:{role}:{index}", "series": series, "role": role,
        "page_index": index, "endpoint": receipt.scope.endpoint, "request_json": receipt.scope.params,
        "retrieved_at_utc": receipt.retrieved_at_utc.isoformat(), "status_code": receipt.status_code,
        "body_kind": receipt.body_kind, "entity_sha256": digest, "payload_json": receipt.payload,
    })
    _no_local_paths(row.to_dict())
    if body is not None:
        payload = _checked("INVALID_JSON", "raw_body", lambda: decode_json(body))
        _require(isinstance(payload, dict), "PAYLOAD_MISMATCH", "raw_body")
        assert isinstance(payload, dict)
        _require(identity_bytes_v1(payload) == identity_bytes_v1(receipt.payload), "PAYLOAD_MISMATCH", "raw_body")
        assert digest is not None
        return row, (digest, body)
    return row, None


def _no_local_paths(value: JSONValue) -> None:
    """Reject local-path-shaped evidence; never redact/re-encode original bodies.

    The frozen envelopes already reject credential/authentication shapes. This
    additional writer boundary prevents local paths in arbitrary metadata notes.
    Neither check can recognize an unknown secret hidden in ordinary prose.
    """
    if isinstance(value, str):
        _require(re.search(r"(?:^/|file://|[A-Za-z]:\\|/(?:Users|home|private|tmp)/)", value) is None,
                 "INVALID_CONTRACT", "receipts")
    elif isinstance(value, list):
        for item in value:
            _no_local_paths(item)
    elif isinstance(value, dict):
        for key, item in value.items():
            _no_local_paths(key)
            _no_local_paths(item)


def serialize_acquisition(acquisition: AcquisitionResult, *, expectations: SnapshotExpectations,
                          source_code_sha256: str, limits: ReadLimits = ReadLimits()) -> SerializedSnapshot:
    """Validate raw evidence and serialize native full history, without storage I/O.

    Recompute economic identity from the central raw-source normalizer. Caller
    events, missing-row views, attrs and legacy provenance are not source authority.
    Strict contracts reject unsupported legacy scalar/request/datetime shapes.
    The supplied code hash records origin; it is not a checker compatibility rule.
    """
    return _checked("INVALID_CONTRACT", "receipts", lambda: _serialize(
        acquisition, expectations, source_code_sha256, limits))


def _serialize(acquisition: AcquisitionResult, expected: SnapshotExpectations,
               code: str, limits: ReadLimits) -> SerializedSnapshot:
    _digest(code, "resources")
    request = expected.request
    declarations = expected.declarations
    raw = acquisition.raw_observations
    _require(len(raw) <= limits.rows, "LIMIT_EXCEEDED", "observations")
    rows = _ordered_rows([CsvObservationV1({
        "series": item["series"], "date": item["date"], "realtime_start": item["realtime_start"],
        "realtime_end": item["realtime_end"], "raw_value_type": "null" if item["value"] is None else type(item["value"]).__name__,
        "raw_value": item["value"],
    }).to_source() for item in raw], request, require_order=False)
    _require(tuple(item.series_id for item in acquisition.acquisitions) == request.series_ids,
             "INCOMPATIBLE_SCOPE", "receipts")
    receipts: list[CsvReceiptV1] = []
    bodies: dict[str, bytes] = {}
    counts: list[JSONValue] = []
    total_input = 0
    for item in acquisition.acquisitions:
        pages: list[JSONValue] = []
        total: int | None = None
        offset = 0
        for i, receipt in enumerate((item.metadata, *item.observation_pages)):
            _require(len(receipts) < limits.rows, "LIMIT_EXCEEDED", "receipts")
            row, body = _receipt(receipt, item.series_id, "metadata" if i == 0 else "observations", max(0, i - 1), limits)
            total_input += len(row.to_json().encode("utf-8")) + (0 if body is None else len(body[1]))
            _require(total_input <= limits.total_bytes, "LIMIT_EXCEEDED", "receipts")
            receipts.append(row)
            if body is not None:
                bodies[body[0]] = body[1]
            if i:
                total, page = validate_alfred_page(receipt.payload, offset=offset,
                    page_limit=request.options.page_limit, expected_count=total)
                pages.append({"page_index": i - 1, "offset": offset, "row_count": len(page), "total_count": total})
                offset += len(page)
        counts.append({"series": item.series_id, "metadata_receipt_count": 1, "observation_count": offset, "pages": pages})
    economic_rows: list[EconomicObservationV1] = []
    for declaration in declarations:
        _, normalized = normalize_alfred_source(declaration["id"],
            [row.to_raw_observation() for row in rows if row.series == declaration["id"]],
            native_cadence=declaration["native_cadence"], provider_frequency=declaration["provider_frequency"],
            period_policy=declaration["period_policy"])
        economic_rows.extend(normalized)
    content = EconomicContentV1(tuple(SourceMetadataV1.from_declaration(d) for d in declarations), tuple(economic_rows))
    refs = tuple(row.to_reference(local_body_availability=("not_checked" if row.to_dict()["body_kind"] ==
                 "http_entity_bytes" else "not_applicable")) for row in receipts)
    observations = _wire(CSV_OBSERVATION_COLUMNS_V1, [[row.series, row.date, row.realtime_start, row.realtime_end,
        "null" if row.raw_value is None else type(row.raw_value).__name__,
        "" if row.raw_value is None else repr(row.raw_value) if type(row.raw_value) is float else str(row.raw_value)]
        for row in rows], limits)
    receipt_cells: list[list[str]] = []
    for receipt_row in receipts:
        cells: list[str] = []
        payload = receipt_row.to_dict()
        for key in CSV_RECEIPT_COLUMNS_V1:
            value = payload[key]
            if key in ("request_json", "payload_json"):
                assert isinstance(value, dict)
                cells.append(identity_bytes_v1(value).decode("utf-8"))
            else:
                cells.append("" if value is None else str(value))
        receipt_cells.append(cells)
    receipt_bytes = _wire(CSV_RECEIPT_COLUMNS_V1, receipt_cells, limits)
    manifest = CsvSnapshotManifestV1({
        "archive": {"request": request.to_dict(),
                    "retrieved_at_utc": max(r.retrieved_at_utc for r in acquisition.receipts).isoformat(),
                    "raw_observation_count": len(rows)},
        "declarations": [{"series": d["id"], "declaration_sha256": declaration_sha256_v1(d)} for d in declarations],
        "config_sha256": expected.config_sha256, "resource_sha256": expected.resource_sha256, "source_code_sha256": code,
        "date_provenance": acquisition.date_provenance.to_dict(), "series_counts": counts,
        "files": {name: {"sha256": _sha(data), "byte_count": len(data), "row_count": count}
                  for name, data, count in (("observations.csv", observations, len(rows)),
                                             ("receipts.csv", receipt_bytes, len(receipts)))},
        "economic_content_sha256": economic_content_sha256_v1(content),
        "acquisition_artifact_sha256": acquisition_artifact_sha256_v1(AcquisitionArtifactV1(request, SourceIdentityV1(), refs)),
    })
    # The accepted reader remains the complete page/metadata/payload authority.
    SnapshotStore._validate_receipts(manifest, refs, rows, declarations)
    manifest_bytes = _wire(CSV_MANIFEST_COLUMNS_V1, [[manifest.schema_id, manifest.to_json()]], limits)
    selection = _wire(CSV_SELECTION_COLUMNS_V1,
                      [["abacus-csv-selection-v1", manifest.acquisition_artifact_sha256, _sha(manifest_bytes)]], limits)
    files = (("observations.csv", observations), ("receipts.csv", receipt_bytes), ("manifest.csv", manifest_bytes))
    _require(sum(len(data) for _, data in (*files, *bodies.items())) + len(selection) <= limits.total_bytes,
             "LIMIT_EXCEEDED", "root")
    return SerializedSnapshot(manifest, files, selection, tuple(sorted(bodies.items())))


def _sync_directory(descriptor: int) -> None:
    os.fsync(descriptor)


def _flush_file(output: BinaryIO) -> None:
    output.flush()
    os.fsync(output.fileno())


def _write_file(directory: int, name: str, data: bytes, created: Callable[[os.stat_result], None]) -> None:
    descriptor = os.open(name, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW,
                         0o600, dir_fd=directory)
    with os.fdopen(descriptor, "wb") as output:
        created(os.fstat(descriptor))
        output.write(data)
        _flush_file(output)


def _install_directory(source: int, name: str, destination: int, target: str) -> None:
    # POSIX rename alone may overwrite an existing EMPTY directory. Never emulate
    # no-replace by checking existence followed by rename. There is no safe fallback.
    symbol, flag = ("renameatx_np", 4) if sys.platform == "darwin" else ("renameat2", 1)
    library = ctypes.CDLL(None, use_errno=True)
    operation = getattr(library, symbol, None)
    if sys.platform not in ("darwin", "linux") or operation is None:
        raise SnapshotWriteError("UNSUPPORTED_PLATFORM")
    operation.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_uint]
    operation.restype = ctypes.c_int
    if operation(source, name.encode("ascii"), destination, target.encode("ascii"), flag):
        error = ctypes.get_errno()
        if error == errno.EEXIST:
            raise FileExistsError()
        if error in (errno.ENOSYS, errno.ENOTSUP, errno.EINVAL):
            raise SnapshotWriteError("UNSUPPORTED_PLATFORM")
        raise OSError(error, "Directory publication failed.")


class _Disk:
    def __init__(self, store: SnapshotStore) -> None:
        self.store = store
        self.owned: list[tuple[tuple[str, ...], bool, tuple[int, int]]] = []

    @contextmanager
    def directory(self, parts: tuple[str, ...], *, create: bool = False,
                  track: bool = False) -> Iterator[int]:
        flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
        descriptor = os.open(self.store.root.anchor, flags)
        path: tuple[str, ...] = ()
        try:
            for i, component in enumerate((*self.store.root.parts[1:], *parts)):
                if create:
                    try:
                        os.mkdir(component, 0o700, dir_fd=descriptor)
                    except FileExistsError:
                        pass
                    else:
                        if track and i >= len(self.store.root.parts) - 1:
                            info = os.stat(component, dir_fd=descriptor, follow_symlinks=False)
                            self.owned.append(((*path, component), True, (info.st_dev, info.st_ino)))
                        _sync_directory(descriptor)
                child = os.open(component, flags, dir_fd=descriptor)
                os.close(descriptor)
                descriptor = child
                if i >= len(self.store.root.parts) - 1:
                    path = (*path, component)
            yield descriptor
        finally:
            os.close(descriptor)

    def write(self, parts: tuple[str, ...], name: str, data: bytes) -> None:
        # Record only after O_EXCL succeeds, including partially written files.
        with self.directory(parts) as directory:
            _write_file(directory, name, data, lambda info: self.owned.append(
                ((*parts, name), False, (info.st_dev, info.st_ino))))
            _sync_directory(directory)

    def cleanup(self) -> None:
        # No recursive deletion: only exact entries created by this attempt.
        for parts, is_directory, identity in reversed(self.owned):
            with _Reader(self.store.root, self.store.limits).directory(parts[:-1], "snapshot") as parent:
                if parent is None:
                    continue
                try:
                    info = os.stat(parts[-1], dir_fd=parent, follow_symlinks=False)
                    _require((info.st_dev, info.st_ino) == identity, "UNSAFE_PATH", "snapshot")
                    if is_directory:
                        os.rmdir(parts[-1], dir_fd=parent)
                    else:
                        os.unlink(parts[-1], dir_fd=parent)
                except FileNotFoundError:
                    pass
                _sync_directory(parent)
        self.owned.clear()


class SnapshotWriter:
    """Explicit-root storage; separate from the permanently read-only SnapshotStore."""

    def __init__(self, root: str | os.PathLike[str], *, limits: ReadLimits = ReadLimits()) -> None:
        self.store = SnapshotStore(root, limits=limits)
        _require(len(self.store.root.parts) <= 64 and len(str(self.store.root)) <= 4096,
                 "LIMIT_EXCEEDED", "root")

    @contextmanager
    def lease(self, purpose: SelectionPurpose, *, wait_seconds: float = 10.0) -> Iterator[WriterLease]:
        """Bounded exclusive flock. Hold through prepare, caller acquisition and publish.

        No callback is accepted here. Exiting after prepare without publication
        retains the pending marker, even when the external acquisition raises.
        """
        # Companion coordination is reserved by the source-scope plan, but
        # this writer deliberately remains a V1-only serializer.
        _require(purpose in V1_PURPOSES, "INCOMPATIBLE_SCOPE", "purpose")
        _require(type(wait_seconds) in (int, float) and math.isfinite(wait_seconds) and 0 <= wait_seconds <= 60,
                 "LIMIT_EXCEEDED", "root")
        if os.name != "posix" or sys.platform not in ("darwin", "linux"):
            raise SnapshotWriteError("UNSUPPORTED_PLATFORM")
        import fcntl

        disk = _Disk(self.store)
        descriptor = _writing(lambda: self._open_lock(disk, purpose))
        lease: WriterLease | None = None
        try:
            deadline = time.monotonic() + wait_seconds
            def try_lock() -> bool:
                try:
                    fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    return False
                return True
            while not _writing(try_lock):
                if time.monotonic() >= deadline:
                    raise SnapshotWriteError("LEASE_BUSY")
                time.sleep(min(0.01, wait_seconds))
            lease = WriterLease(self.store, purpose, disk, descriptor)
            lease._check()
            yield lease
        finally:
            if lease is not None:
                lease._active = False
            os.close(descriptor)

    @staticmethod
    def _open_lock(disk: _Disk, purpose: SelectionPurpose) -> int:
        with disk.directory(("alfred", ".writer"), create=True) as directory:
            descriptor = os.open(f"{purpose}.lock", os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW | os.O_NONBLOCK,
                                 0o600, dir_fd=directory)
            try:
                info = os.fstat(descriptor)
                _require(stat.S_ISREG(info.st_mode) and info.st_nlink == 1 and info.st_size == 0,
                         "UNSAFE_PATH", "purpose")
                os.fsync(descriptor)
                _sync_directory(directory)
            except BaseException:
                os.close(descriptor)
                raise
            return descriptor


class WriterLease:
    """Obtain only from SnapshotWriter.lease; all operations require its live context."""

    def __init__(self, store: SnapshotStore, purpose: SelectionPurpose, disk: _Disk, descriptor: int) -> None:
        self._store = store
        self._purpose = purpose
        self._disk = disk
        self._active = True
        self._pending = False
        self._expected: SnapshotExpectations | None = None
        self._descriptor = descriptor

    def _check(self) -> None:
        if not self._active:
            raise SnapshotWriteError("LEASE_CLOSED")
        def same_lock() -> None:
            with self._disk.directory(("alfred", ".writer")) as directory:
                actual = os.stat(f"{self._purpose}.lock", dir_fd=directory, follow_symlinks=False)
                locked = os.fstat(self._descriptor)
                _require((actual.st_dev, actual.st_ino, actual.st_nlink) == (locked.st_dev, locked.st_ino, 1),
                         "UNSAFE_PATH", "purpose")
        _writing(same_lock)

    def read(self, *, expectations: SnapshotExpectations, snapshot_id: str | None = None) -> Snapshot | SnapshotAbsent:
        """Recheck source under this lease. This alone never starts an acquisition."""
        self._check()
        _require(expectations.request.purpose == self._purpose, "INCOMPATIBLE_SCOPE", "purpose")
        return self._store.read(self._purpose, expectations=expectations, snapshot_id=snapshot_id)

    def prepare(self, *, expectations: SnapshotExpectations, snapshot_id: str | None = None) -> Snapshot | SnapshotAbsent:
        """Recheck, then durably mark only legitimate absence before caller acquisition."""
        result = self.read(expectations=expectations, snapshot_id=snapshot_id)
        if isinstance(result, SnapshotAbsent):
            _writing(lambda: self._begin(expectations))
        return result

    @property
    def _stage(self) -> tuple[str, ...]:
        return "alfred", ".writer", f"{self._purpose}.pending"

    def _begin(self, expected: SnapshotExpectations) -> None:
        with self._disk.directory(self._stage[:-1]) as directory:
            os.mkdir(self._stage[-1], 0o700, dir_fd=directory)
            _sync_directory(directory)
        with self._disk.directory(self._stage) as directory:
            _sync_directory(directory)
        self._pending = True
        self._expected = expected

    def publish(self, acquisition: AcquisitionResult, *, expectations: SnapshotExpectations,
                source_code_sha256: str, preserve_bodies: bool = True) -> Snapshot:
        """Publish initial data or verify equal reuse. A different hit is a conflict.

        Equal hits retain their selector, origin hash, clocks and byte availability;
        this operation never adds optional bodies to an existing compatible hit.
        """
        return _writing(lambda: self._publish(acquisition, expectations, source_code_sha256, preserve_bodies, None))

    def publish_new_selection(self, acquisition: AcquisitionResult, *, expectations: SnapshotExpectations,
                              source_code_sha256: str, previous_expectations: SnapshotExpectations,
                              expected_snapshot_id: str, preserve_bodies: bool = True) -> Snapshot:
        """Deliberate new selection using supplied evidence, never mismatch-triggered fetch.

        Verify the prior selection with its historical resources and compare the
        caller's captured full ID. Retain every old snapshot. No source is obtained
        here, and this method cannot turn a missing/invalid store into a refresh.
        """
        self._check()
        previous = self.read(expectations=previous_expectations)
        if not isinstance(previous, Snapshot) or previous.snapshot_id != expected_snapshot_id:
            raise SnapshotWriteError("SELECTION_CONFLICT")
        return _writing(lambda: self._publish(acquisition, expectations, source_code_sha256, preserve_bodies, previous))

    def _publish(self, acquisition: AcquisitionResult, expected: SnapshotExpectations, code: str,
                 preserve_bodies: bool, previous: Snapshot | None) -> Snapshot:
        self._check()
        _require(type(preserve_bodies) is bool, "INVALID_CONTRACT", "raw_body")
        _require(expected.request.purpose == self._purpose, "INCOMPATIBLE_SCOPE", "purpose")
        candidate = serialize_acquisition(acquisition, expectations=expected, source_code_sha256=code, limits=self._store.limits)
        if self._pending:
            prior = self._expected
            _require(prior is not None and (prior.request.to_json(), prior.config_sha256, prior.resource_sha256) ==
                     (expected.request.to_json(), expected.config_sha256, expected.resource_sha256),
                     "INCOMPATIBLE_SCOPE", "purpose")
            entries = _Reader(self._store.root, self._store.limits).entries(("alfred", self._purpose), "purpose")
            _require(not entries, "ORPHANED_STORE", "purpose")
        elif previous is not None and previous.snapshot_id == candidate.snapshot_id:
            return self._equal(candidate, expected)
        elif previous is None:
            current = self.read(expectations=expected)
            if isinstance(current, Snapshot):
                if current.snapshot_id != candidate.snapshot_id:
                    raise SnapshotWriteError("IMMUTABLE_CONFLICT")
                return self._equal(candidate, expected)
        old_selection = _Reader(self._store.root, self._store.limits).file(
            ("alfred", self._purpose, "selection.csv"), "selection")
        if not self._pending:
            self._begin(expected)
        try:
            return self._publish_staged(candidate, expected, preserve_bodies, old_selection)
        except BaseException:
            # The marker is deliberately NOT owned by cleanup. Published immutable
            # destinations and optional originals are never rolled back/deleted.
            try:
                self._disk.cleanup()
            except (OSError, SnapshotError):
                pass
            raise

    def _equal(self, candidate: SerializedSnapshot, expected: SnapshotExpectations) -> Snapshot:
        result = self._store.read(self._purpose, expectations=expected, snapshot_id=candidate.snapshot_id)
        assert isinstance(result, Snapshot)
        reader = _Reader(self._store.root, self._store.limits)
        for name, data in candidate.files:
            if reader.required_file(("alfred", self._purpose, "snapshots", candidate.snapshot_id, name), "snapshot") != data:
                raise SnapshotWriteError("IMMUTABLE_CONFLICT")
        return result

    def _publish_staged(self, candidate: SerializedSnapshot, expected: SnapshotExpectations,
                        preserve_bodies: bool, old_selection: bytes | None) -> Snapshot:
        stage_path = self._store.root.joinpath(*self._stage)
        relative = ("alfred", self._purpose, "snapshots", candidate.snapshot_id)
        staged = (*self._stage, *relative)
        with self._disk.directory(staged, create=True, track=True):
            pass
        for name, data in candidate.files:
            self._disk.write(staged, name, data)
        if candidate.bodies:
            with self._disk.directory((*self._stage, "_raw", "alfred"), create=True, track=True):
                pass
            for digest, body in candidate.bodies:
                self._disk.write((*self._stage, "_raw", "alfred"), digest + ".body", body)
        verified = SnapshotStore(stage_path, limits=self._store.limits).read(
            self._purpose, expectations=expected, snapshot_id=candidate.snapshot_id)
        assert isinstance(verified, Snapshot)
        del verified
        destination = _Reader(self._store.root, self._store.limits).entries(relative, "snapshot")
        if destination is not None:
            result = self._equal(candidate, expected)
        else:
            self._bodies(candidate, preserve_bodies)
            with self._disk.directory(relative[:-1], create=True) as target:
                with self._disk.directory(staged[:-1]) as source:
                    try:
                        _install_directory(source, candidate.snapshot_id, target, candidate.snapshot_id)
                    except FileExistsError:
                        self._equal(candidate, expected)
                    else:
                        # These paths were moved. Cleanup must not enter/delete them.
                        self._disk.owned = [(p, d, identity) for p, d, identity in self._disk.owned if p[:len(staged)] != staged]
                    _sync_directory(source)
                _sync_directory(target)
            result = self._equal(candidate, expected)
        self._disk.write(self._stage, "selection.csv", candidate.selection)
        selection_parts = ("alfred", self._purpose, "selection.csv")
        if _Reader(self._store.root, self._store.limits).file(selection_parts, "selection") != old_selection:
            raise SnapshotWriteError("SELECTION_CONFLICT")
        # Roll back a reported replace/fsync/cleanup failure to the old exact bytes.
        try:
            with self._disk.directory(self._stage) as source, self._disk.directory(selection_parts[:-1]) as target:
                os.replace("selection.csv", "selection.csv", src_dir_fd=source, dst_dir_fd=target)
                _sync_directory(target)
            self._disk.cleanup()
            with self._disk.directory(self._stage[:-1]) as parent:
                os.rmdir(self._stage[-1], dir_fd=parent)
                _sync_directory(parent)
        except BaseException:
            self._rollback_selection(old_selection, candidate.selection)
            raise
        self._pending = False
        self._expected = None
        return result

    def _rollback_selection(self, previous: bytes | None, candidate: bytes) -> None:
        def restore() -> None:
            parts = ("alfred", self._purpose)
            current = _Reader(self._store.root, self._store.limits).file((*parts, "selection.csv"), "selection")
            if current == previous:
                return
            if current != candidate:
                raise SnapshotWriteError("SELECTION_CONFLICT")
            with self._disk.directory(self._stage, create=True):
                pass
            with self._disk.directory(parts) as target:
                if previous is None:
                    os.unlink("selection.csv", dir_fd=target)
                else:
                    self._disk.write(self._stage, "rollback.csv", previous)
                    with self._disk.directory(self._stage) as source:
                        os.replace("rollback.csv", "selection.csv", src_dir_fd=source, dst_dir_fd=target)
                _sync_directory(target)
        _writing(restore)

    def _bodies(self, candidate: SerializedSnapshot, preserve: bool) -> None:
        reader = _Reader(self._store.root, self._store.limits)
        for digest, body in candidate.bodies:
            # The stage has already established strict typed payload linkage. An
            # existing digest path must contain those exact original bytes even
            # when this publication elects not to retain missing optional bodies.
            parts = ("_raw", "alfred")
            name = digest + ".body"
            existing = reader.file((*parts, name), "raw_body")
            if existing is not None:
                _require(_sha(existing) == digest, "BODY_DIGEST_MISMATCH", "raw_body")
                if existing != body:
                    raise SnapshotWriteError("IMMUTABLE_CONFLICT")
            elif preserve:
                with self._disk.directory(parts, create=True) as target:
                    with self._disk.directory((*self._stage, *parts)) as source:
                        try:
                            os.link(name, name, src_dir_fd=source, dst_dir_fd=target, follow_symlinks=False)
                        except FileExistsError:
                            _require(reader.file((*parts, name), "raw_body") == body, "BODY_DIGEST_MISMATCH", "raw_body")
                    _sync_directory(target)
