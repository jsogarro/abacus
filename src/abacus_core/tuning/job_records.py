"""Durable per-job validation records, resume verification, and parent heartbeat.

Each non-pilot v2 / v2.1 validation job writes one immutable file
``<record_dir>/<key>.pkl`` in the parent process as soon as the job finishes.
``key`` is the SHA-256 of the canonical JSON of the job's full identity
(including resolved locked neural hyperparameters, bundle content digest,
``code_digest``, and device class). Each file wraps its payload with an
embedded SHA-256 and is published via temp file + fsync + ``os.replace`` +
directory fsync (reusing :mod:`abacus_core.model.artefacts`).

On resume:
- A missing key is fitted.
- A torn, unreadable, or hash-mismatched file is deleted and refitted.
- A file whose verified payload carries an embedded identity disagreeing with
  its filename or expected key raises :class:`ContractViolation`.
- A second write to an existing key is a no-op when the existing file verifies
  with the same identity, and raises on a different identity or a corrupt file.

Per-epoch training losses (``train_loss``) live only in these job files and
never enter ``ResultRecord``, ``selection_fingerprint``, the selection, its
receipt, or the freeze.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import os
import pickle
import subprocess
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Final

import numpy as np
from numpy.typing import NDArray

from ..experiment_contracts import ContractViolation
from ..model.artefacts import _fsync_dir, _write_durable
from ..model.fold_fit import HeadSpec, NeuralSpec
from .protocol import Cell
from .search import ResultRecord

__all__: tuple[str, ...] = (
    "JOB_RECORD_SCHEMA",
    "HEARTBEAT_FILENAME",
    "HEARTBEAT_INTERVAL_SECONDS",
    "CorruptJobRecordError",
    "JobRecord",
    "RecordComparison",
    "HeartbeatWriter",
    "JobRecordStore",
    "device_class_string",
    "job_identity",
    "job_key",
    "write_job_record",
    "read_job_record",
    "compare_record_dirs",
    "main",
)

JOB_RECORD_SCHEMA: Final[str] = "abacus-v2-job-record-v1"
HEARTBEAT_FILENAME: Final[str] = "heartbeat.json"
HEARTBEAT_INTERVAL_SECONDS: Final[float] = 30.0


class CorruptJobRecordError(ValueError):
    """Raised when a job record file is torn, unreadable, or fails its SHA-256 check."""


@dataclass(frozen=True, slots=True)
class JobRecord:
    """One verified durable per-job record loaded from disk."""

    key: str
    identity: dict[str, object]
    result: object
    train_loss: NDArray[np.float64]
    payload_sha256: str


def _utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).strftime("%Y-%m-%dT%H:%M:%SZ")


def _nvml_gpu_name() -> str | None:
    """Read the visible GPU name via NVML or nvidia-smi without initialising CUDA."""
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
    first_token = visible.split(",")[0].strip() if visible else ""
    try:
        nvml = importlib.import_module("pynvml")
        nvml.nvmlInit()
        try:
            if first_token and first_token.isdigit():
                handle = nvml.nvmlDeviceGetHandleByIndex(int(first_token))
            elif first_token:
                handle = nvml.nvmlDeviceGetHandleByUUID(first_token)
            else:
                handle = nvml.nvmlDeviceGetHandleByIndex(0)
            name = nvml.nvmlDeviceGetName(handle)
        finally:
            nvml.nvmlShutdown()
        return name.decode() if isinstance(name, bytes) else str(name)
    except Exception:
        pass
    try:
        done = subprocess.run(
            ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
            capture_output=True, text=True, check=True, timeout=30,
        )
        lines = [line.strip() for line in done.stdout.strip().splitlines() if line.strip()]
        if not lines:
            return None
        if first_token and first_token.isdigit():
            index = int(first_token)
            return lines[index] if 0 <= index < len(lines) else lines[0]
        return lines[0]
    except Exception:
        return None


def device_class_string(device: str) -> str:
    """Canonical JSON string describing ``device``'s hardware/software class.

    Prefers NVML / ``nvidia-smi`` on CUDA so the parent process never creates a
    CUDA context before spawning workers.
    """
    import torch

    from ..model.device import _driver_version, check_device, device_class

    check_device(device)
    if device == "cpu":
        info: Mapping[str, str | None] = device_class("cpu")
    else:
        gpu_name = _nvml_gpu_name()
        if gpu_name is not None:
            info = {
                "device": "cuda",
                "gpu_name": gpu_name,
                "cuda": torch.version.cuda,
                "torch": torch.__version__,
                "driver": _driver_version(),
            }
        else:
            info = device_class("cuda")
    return json.dumps(info, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def _require_nonempty(value: object, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ContractViolation(f"{name} must be a nonempty string")
    return value


def job_identity(
    job: Sequence[object],
    *,
    bundle_digest: str,
    code_digest: str,
    device_class: str,
) -> dict[str, object]:
    """Build the canonical identity mapping for one non-pilot v2 / v2.1 job tuple."""
    _require_nonempty(bundle_digest, "bundle_digest")
    _require_nonempty(code_digest, "code_digest")
    _require_nonempty(device_class, "device_class")
    if not job:
        raise ContractViolation("job tuple is empty")
    kind = job[0]
    checkpoints_list: list[int] | None
    if kind == "checkpoints":
        kind_str = "checkpoints"
        if len(job) != 12:
            raise ContractViolation(f"checkpoints job must have 12 fields, got {len(job)}")
        cell, config_id, seed, fold_id, head, neural, lam, floor, checkpoints_raw = job[3:12]
        if not isinstance(checkpoints_raw, Sequence) or isinstance(checkpoints_raw, (str, bytes)):
            raise ContractViolation("checkpoints must be a sequence of integers")
        checkpoints_list = []
        for entry in checkpoints_raw:
            if not isinstance(entry, int) or isinstance(entry, bool):
                raise ContractViolation(f"checkpoint must be an int, got {entry!r}")
            checkpoints_list.append(entry)
    elif kind == "fit":
        kind_str = "fit"
        if len(job) != 11:
            raise ContractViolation(f"fit job must have 11 fields, got {len(job)}")
        cell, config_id, seed, fold_id, head, neural, lam, floor = job[3:11]
        checkpoints_list = None
    else:
        raise ContractViolation(f"unsupported job kind for durable record key: {kind!r}")

    if not isinstance(cell, Cell):
        raise ContractViolation(f"job cell must be a Cell, got {type(cell).__name__}")
    if not isinstance(config_id, str) or not config_id.strip():
        raise ContractViolation("job config/base id must be a nonempty string")
    if (
        not isinstance(seed, int) or isinstance(seed, bool)
        or not isinstance(fold_id, int) or isinstance(fold_id, bool)
        or not isinstance(floor, int) or isinstance(floor, bool)
    ):
        raise ContractViolation("job seed, fold_id and floor must be exact integers")
    if not isinstance(head, HeadSpec):
        raise ContractViolation(f"job head must be a HeadSpec, got {type(head).__name__}")
    if not isinstance(neural, NeuralSpec):
        raise ContractViolation(f"job neural must be a NeuralSpec, got {type(neural).__name__}")
    if not isinstance(lam, (int, float)) or isinstance(lam, bool):
        raise ContractViolation(f"job lam must be a number, got {lam!r}")

    # Include all resolved NeuralSpec fields explicitly so locked lr/wd/epochs are always bound.
    neural_dict: dict[str, object] = {
        "network": str(neural.network),
        "learning_rate": float(neural.learning_rate),
        "weight_decay": float(neural.weight_decay),
        "epochs": int(neural.epochs),
        "width": int(neural.width),
        "shared_dropout": float(neural.shared_dropout),
        "lags": None if neural.lags is None else int(neural.lags),
        "rgat_layers": int(neural.rgat_layers),
    }
    return {
        "schema": JOB_RECORD_SCHEMA,
        "kind": kind_str,
        "cell": {"horizon": int(cell.horizon), "supervision": str(cell.supervision)},
        "config_id": config_id,
        "seed": seed,
        "fold_id": fold_id,
        "head": dict(head.to_dict()),
        "neural": neural_dict,
        "lam": float(lam),
        "floor": floor,
        "checkpoints": checkpoints_list,
        "bundle_digest": bundle_digest,
        "code_digest": code_digest,
        "device_class": device_class,
    }


def job_key(identity: Mapping[str, object]) -> str:
    """SHA-256 hex key over the canonical JSON serialization of ``identity``."""
    try:
        canonical = json.dumps(
            identity, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False,
        ).encode("utf-8")
    except (TypeError, ValueError) as error:
        raise ContractViolation(f"job identity is not canonical JSON: {error}") from error
    return hashlib.sha256(canonical).hexdigest()


def _validate_result_shape(identity: Mapping[str, object], result: object) -> None:
    kind = identity.get("kind")
    if kind == "checkpoints":
        checkpoints = identity.get("checkpoints")
        if not isinstance(checkpoints, list):
            raise ContractViolation("checkpoints identity must carry a checkpoints list")
        if (
            not isinstance(result, tuple)
            or len(result) != len(checkpoints)
            or not all(isinstance(item, ResultRecord) for item in result)
        ):
            raise ContractViolation(
                "checkpoints job record payload does not match its checkpoint ResultRecord tuple"
            )
        return
    if kind == "fit":
        if not isinstance(result, ResultRecord):
            raise ContractViolation("fit job record payload must be a ResultRecord")
        return
    raise ContractViolation(f"unknown job record kind {kind!r}")


def write_job_record(
    record_dir: Path,
    key: str,
    identity: Mapping[str, object],
    result: object,
    train_loss: NDArray[np.float64],
) -> Path:
    """Atomically write one immutable job record with embedded payload SHA-256.

    If ``<key>.pkl`` already exists and verifies with the same identity, returns
    its path as a no-op without overwriting; otherwise raises
    :class:`ContractViolation` (identity mismatch) or
    :class:`CorruptJobRecordError` (corrupt/torn file). Uses temp file + fsync +
    ``os.replace`` + directory fsync from :mod:`abacus_core.model.artefacts`.
    """
    actual_key = job_key(identity)
    if actual_key != key:
        raise ContractViolation(f"job record key {key} disagrees with identity key {actual_key}")
    _validate_result_shape(identity, result)
    loss_array = np.asarray(train_loss, dtype=np.float64)
    if loss_array.ndim != 1:
        raise ContractViolation(f"train_loss must be 1-D, got shape {loss_array.shape}")

    record_dir.mkdir(parents=True, exist_ok=True)
    target = record_dir / f"{key}.pkl"
    if target.exists() or target.is_symlink():
        read_job_record(target, expected_key=key, expected_identity=identity)
        return target

    payload_bytes = pickle.dumps(
        {
            "schema": JOB_RECORD_SCHEMA,
            "identity": dict(identity),
            "result": result,
            "train_loss": loss_array,
        },
        protocol=pickle.HIGHEST_PROTOCOL,
    )
    payload_sha256 = hashlib.sha256(payload_bytes).hexdigest()
    envelope_bytes = pickle.dumps(
        {
            "schema": JOB_RECORD_SCHEMA,
            "sha256": payload_sha256,
            "payload": payload_bytes,
        },
        protocol=pickle.HIGHEST_PROTOCOL,
    )
    _write_durable(target, envelope_bytes)
    _fsync_dir(record_dir)
    return target


def read_job_record(
    path: Path,
    *,
    expected_key: str | None = None,
    expected_identity: Mapping[str, object] | None = None,
) -> JobRecord:
    """Read and verify one job record file.

    Raises :class:`CorruptJobRecordError` for unreadable/torn files or a
    payload SHA-256 mismatch. Raises :class:`ContractViolation` when a
    hash-verified file's embedded identity disagrees with its filename or caller
    expectations.
    """
    try:
        raw = path.read_bytes()
    except OSError as error:
        raise CorruptJobRecordError(f"{path}: unreadable job record: {error}") from error
    try:
        envelope_obj: object = pickle.loads(raw)
    except Exception as error:
        raise CorruptJobRecordError(f"{path}: torn or unpicklable job record: {error}") from error

    if not isinstance(envelope_obj, dict) or set(envelope_obj.keys()) != {"schema", "sha256", "payload"}:
        raise CorruptJobRecordError(f"{path}: malformed job record envelope")
    env_schema: object = envelope_obj["schema"]
    recorded_sha: object = envelope_obj["sha256"]
    payload_obj: object = envelope_obj["payload"]
    if (
        env_schema != JOB_RECORD_SCHEMA
        or not isinstance(recorded_sha, str)
        or not isinstance(payload_obj, bytes)
    ):
        raise CorruptJobRecordError(f"{path}: invalid job record envelope types")

    actual_sha = hashlib.sha256(payload_obj).hexdigest()
    if actual_sha != recorded_sha:
        raise CorruptJobRecordError(
            f"{path}: payload SHA-256 mismatch (recorded {recorded_sha}, actual {actual_sha})"
        )

    try:
        body_obj: object = pickle.loads(payload_obj)
    except Exception as error:
        raise CorruptJobRecordError(f"{path}: unpicklable job record payload: {error}") from error
    if not isinstance(body_obj, dict) or set(body_obj.keys()) != {"schema", "identity", "result", "train_loss"}:
        raise CorruptJobRecordError(f"{path}: malformed job record body")
    if body_obj["schema"] != JOB_RECORD_SCHEMA:
        raise CorruptJobRecordError(f"{path}: unexpected job record body schema {body_obj['schema']!r}")

    identity_obj: object = body_obj["identity"]
    if not isinstance(identity_obj, dict) or not all(isinstance(k, str) for k in identity_obj):
        raise ContractViolation(f"{path}: embedded job identity must be a string-keyed dict")
    identity: dict[str, object] = {str(k): v for k, v in identity_obj.items()}

    loss_obj: object = body_obj["train_loss"]
    if not isinstance(loss_obj, np.ndarray) or loss_obj.ndim != 1 or loss_obj.dtype != np.float64:
        raise CorruptJobRecordError(f"{path}: train_loss must be a 1-D float64 numpy array")
    train_loss: NDArray[np.float64] = np.asarray(loss_obj, dtype=np.float64)

    result: object = body_obj["result"]
    actual_key = job_key(identity)
    if actual_key != path.stem:
        raise ContractViolation(
            f"{path}: embedded identity key {actual_key} disagrees with filename key {path.stem}"
        )
    if expected_key is not None and actual_key != expected_key:
        raise ContractViolation(
            f"{path}: embedded identity key {actual_key} disagrees with expected key {expected_key}"
        )
    if expected_identity is not None and identity != dict(expected_identity):
        raise ContractViolation(f"{path}: embedded identity disagrees with expected job identity")
    _validate_result_shape(identity, result)

    return JobRecord(
        key=actual_key,
        identity=identity,
        result=result,
        train_loss=train_loss,
        payload_sha256=actual_sha,
    )


class HeartbeatWriter:
    """Atomic parent heartbeat writer for ``<record_dir>/heartbeat.json``.

    Rewrites atomically on every cell start/end and at most once per
    ``interval_seconds`` (default 30 s) during a cell.
    """

    def __init__(
        self,
        record_dir: Path,
        *,
        interval_seconds: float = HEARTBEAT_INTERVAL_SECONDS,
        monotonic: Callable[[], float] = time.monotonic,
        utc_now: Callable[[], str] = _utc_now,
    ) -> None:
        self._path = record_dir / HEARTBEAT_FILENAME
        self._interval = float(interval_seconds)
        self._monotonic = monotonic
        self._utc_now = utc_now
        self._last_written: float | None = None
        self.cumulative_done: int = 0

    def _write(self, *, cell: str, done: int, total: int) -> None:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "utc_time": self._utc_now(),
            "pid": os.getpid(),
            "cell": cell,
            "done": int(done),
            "total": int(total),
            "cumulative_done": int(self.cumulative_done),
        }
        encoded = (json.dumps(payload, sort_keys=True) + "\n").encode("utf-8")
        _write_durable(self._path, encoded)
        _fsync_dir(self._path.parent)
        self._last_written = self._monotonic()

    def cell_start(self, *, cell: str, done: int, total: int) -> None:
        self.cumulative_done += int(done)
        self._write(cell=cell, done=done, total=total)

    def job_done(self, *, cell: str, done: int, total: int) -> None:
        self.cumulative_done += 1
        now = self._monotonic()
        if self._last_written is None or (now - self._last_written) >= self._interval:
            self._write(cell=cell, done=done, total=total)

    def cell_end(self, *, cell: str, done: int, total: int) -> None:
        self._write(cell=cell, done=done, total=total)


class JobRecordStore:
    """Context-bound durable per-job record store and heartbeat owner."""

    def __init__(
        self,
        record_dir: str | Path,
        *,
        bundle_digest: str,
        code_digest: str,
        device_class: str,
        heartbeat_interval: float = HEARTBEAT_INTERVAL_SECONDS,
    ) -> None:
        self.record_dir = Path(record_dir)
        self.bundle_digest = _require_nonempty(bundle_digest, "bundle_digest")
        self.code_digest = _require_nonempty(code_digest, "code_digest")
        self.device_class = _require_nonempty(device_class, "device_class")
        self.heartbeat = HeartbeatWriter(self.record_dir, interval_seconds=heartbeat_interval)

    def identity_for(self, job: Sequence[object]) -> dict[str, object]:
        return job_identity(
            job,
            bundle_digest=self.bundle_digest,
            code_digest=self.code_digest,
            device_class=self.device_class,
        )

    def record_path(self, key: str) -> Path:
        return self.record_dir / f"{key}.pkl"

    def load_or_prune(self, key: str, identity: Mapping[str, object]) -> JobRecord | None:
        """Load a verified record, delete & return ``None`` if torn/hash-bad, raise on identity mismatch."""
        target = self.record_path(key)
        if not (target.exists() or target.is_symlink()):
            return None
        try:
            return read_job_record(target, expected_key=key, expected_identity=identity)
        except CorruptJobRecordError:
            target.unlink(missing_ok=True)
            _fsync_dir(self.record_dir)
            return None

    def save(
        self,
        key: str,
        identity: Mapping[str, object],
        result: object,
        train_loss: NDArray[np.float64],
    ) -> Path:
        return write_job_record(self.record_dir, key, identity, result, train_loss)


@dataclass(frozen=True, slots=True)
class RecordComparison:
    """Comparison outcome across two durable job-record directories."""

    ok: bool
    checked: int
    only_in_a: tuple[str, ...]
    only_in_b: tuple[str, ...]
    mismatches: tuple[tuple[str, str], ...]


def _array_signature(array: NDArray[np.float64] | NDArray[np.bool_]) -> tuple[tuple[int, ...], str, bytes]:
    arr = np.asarray(array)
    return arr.shape, str(arr.dtype), arr.tobytes()


def _record_signature(record: ResultRecord) -> tuple[object, ...]:
    return (
        record.cell.horizon,
        record.cell.supervision,
        record.config_id,
        record.seed,
        record.folds,
        bool(record.complete),
        _array_signature(record.predictions),
        _array_signature(record.labels),
        _array_signature(record.mask),
    )


def _result_bytes_signature(result: object) -> tuple[str, tuple[tuple[object, ...], ...]]:
    if isinstance(result, ResultRecord):
        return "fit", (_record_signature(result),)
    if isinstance(result, tuple) and all(isinstance(item, ResultRecord) for item in result):
        return "checkpoints", tuple(_record_signature(item) for item in result)
    raise ContractViolation(f"unsupported job record result type {type(result).__name__}")


def compare_record_dirs(dir_a: str | Path, dir_b: str | Path) -> RecordComparison:
    """Compare two job-record directories by key set, result payload bytes, and train_loss bytes.

    Ignores non-scientific metadata (such as ``mps`` flags, ``heartbeat.json`` timestamps,
    and outer pickle ``payload_sha256``).
    """
    path_a, path_b = Path(dir_a), Path(dir_b)
    if not path_a.is_dir() or not path_b.is_dir():
        missing = [str(p) for p in (path_a, path_b) if not p.is_dir()]
        return RecordComparison(
            ok=False,
            checked=0,
            only_in_a=(),
            only_in_b=(),
            mismatches=(("<dir>", f"directory does not exist: {', '.join(missing)}"),),
        )
    keys_a = {p.stem for p in path_a.glob("*.pkl")}
    keys_b = {p.stem for p in path_b.glob("*.pkl")}
    if not keys_a and not keys_b:
        return RecordComparison(
            ok=False,
            checked=0,
            only_in_a=(),
            only_in_b=(),
            mismatches=(("<empty>", "no job records found in either directory"),),
        )
    only_in_a = tuple(sorted(keys_a - keys_b))
    only_in_b = tuple(sorted(keys_b - keys_a))
    common = sorted(keys_a & keys_b)
    mismatches: list[tuple[str, str]] = []

    for key in common:
        try:
            rec_a = read_job_record(path_a / f"{key}.pkl", expected_key=key)
        except (CorruptJobRecordError, ContractViolation) as error:
            mismatches.append((key, f"dir_a invalid: {error}"))
            continue
        try:
            rec_b = read_job_record(path_b / f"{key}.pkl", expected_key=key)
        except (CorruptJobRecordError, ContractViolation) as error:
            mismatches.append((key, f"dir_b invalid: {error}"))
            continue
        if _result_bytes_signature(rec_a.result) != _result_bytes_signature(rec_b.result):
            mismatches.append((key, "result payload bytes differ"))
        elif _array_signature(rec_a.train_loss) != _array_signature(rec_b.train_loss):
            mismatches.append((key, "train_loss bytes differ"))

    ok = not only_in_a and not only_in_b and not mismatches
    return RecordComparison(
        ok=ok,
        checked=len(common),
        only_in_a=only_in_a,
        only_in_b=only_in_b,
        mismatches=tuple(mismatches),
    )


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point: ``python -m abacus_core.tuning.job_records compare DIR_A DIR_B``."""
    parser = argparse.ArgumentParser(
        prog="python -m abacus_core.tuning.job_records",
        allow_abbrev=False,
    )
    subparsers = parser.add_subparsers(dest="command", required=True)
    cmp_parser = subparsers.add_parser(
        "compare",
        help="Compare two job-record directories by key set, result payload bytes, and train_loss bytes.",
    )
    cmp_parser.add_argument("dir_a", type=Path)
    cmp_parser.add_argument("dir_b", type=Path)
    args = parser.parse_args(list(argv) if argv is not None else None)
    if args.command != "compare":
        parser.error(f"unsupported command {args.command!r}")
    report = compare_record_dirs(args.dir_a, args.dir_b)
    if report.ok:
        print(f"OK: {report.checked} job records match bit-for-bit ({args.dir_a} vs {args.dir_b})")
        return 0
    print(
        f"DIFF: checked={report.checked} only_in_a={len(report.only_in_a)} "
        f"only_in_b={len(report.only_in_b)} mismatches={len(report.mismatches)}",
        file=sys.stderr,
    )
    for key in report.only_in_a:
        print(f"  only in A: {key}", file=sys.stderr)
    for key in report.only_in_b:
        print(f"  only in B: {key}", file=sys.stderr)
    for key, reason in report.mismatches:
        print(f"  mismatch {key}: {reason}", file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
