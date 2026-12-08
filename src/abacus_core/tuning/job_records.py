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
- A torn, malformed, or hash-mismatched file is deleted and refitted; I/O
  errors (``OSError``) propagate without unlinking the file.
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
    "HEARTBEAT_FILENAME",
    "HEARTBEAT_INTERVAL_SECONDS",
    "JOB_RECORD_SCHEMA",
    "SENTINEL_MANIFEST_FILENAME",
    "SENTINEL_MANIFEST_SCHEMA",
    "CorruptJobRecordError",
    "RecordComparison",
    "HeartbeatWriter",
    "JobRecord",
    "JobRecordStore",
    "device_class_string",
    "job_identity",
    "job_key",
    "read_job_record",
    "write_job_record",
    "write_sentinel_manifest",
    "compare_record_dirs",
    "main",
)

JOB_RECORD_SCHEMA: Final[str] = "abacus-v2-job-record-v1"
SENTINEL_MANIFEST_SCHEMA: Final[str] = "abacus-sentinel-manifest-v1"
SENTINEL_MANIFEST_FILENAME: Final[str] = "sentinel-manifest.json"
HEARTBEAT_FILENAME: Final[str] = "heartbeat.json"
HEARTBEAT_INTERVAL_SECONDS: Final[float] = 30.0


class CorruptJobRecordError(ValueError):
    """Raised when bytes read from a job record are torn, malformed, or fail their SHA-256 check."""


@dataclass(frozen=True, slots=True)
class JobRecord:
    """One verified durable per-job record loaded from disk."""

    key: str
    identity: dict[str, object]
    result: object
    train_loss: NDArray[np.float64]
    payload_sha256: str
    mps: bool = False
    gpu_index: int | None = None
    gpu_uuid: str | None = None
    worker_pid: int | None = None
    mps_pipe: str | None = None
    mps_pipe_live: bool = False


def _utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).strftime("%Y-%m-%dT%H:%M:%SZ")


def _mps_active() -> bool:
    """Whether fit workers run with ``CUDA_MPS_PIPE_DIRECTORY`` set (D-111)."""
    if os.environ.get("CUDA_MPS_PIPE_DIRECTORY", "").strip():
        return True
    return bool(
        os.environ.get("ABACUS_MPS_PIPE_PREFIX", "").strip()
        and os.environ.get("ABACUS_WORKER_GPUS", "").strip()
    )


def _target_gpu_tokens() -> tuple[str, ...]:
    """GPU ids (NVML/nvidia-smi indices or UUIDs) whose model must match this run."""
    worker_gpus = os.environ.get("ABACUS_WORKER_GPUS", "").strip()
    if worker_gpus:
        tokens: list[str] = []
        for part in worker_gpus.split(","):
            token = part.strip()
            if not token or not (token.isascii() and token.isdigit()):
                raise ContractViolation(
                    f"ABACUS_WORKER_GPUS entry {part!r} must be a non-negative integer GPU id"
                )
            tokens.append(token)
        return tuple(tokens)
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
    if not visible:
        return ("0",)
    first_token = visible.split(",")[0].strip()
    if not first_token:
        raise ContractViolation(f"CUDA_VISIBLE_DEVICES has an empty leading GPU token: {visible!r}")
    return (first_token,)


def _query_gpu_names_nvml(tokens: Sequence[str]) -> list[str] | None:
    try:
        nvml = importlib.import_module("pynvml")
    except ImportError:
        return None
    nvml_error_cls: object = getattr(nvml, "NVMLError", None)
    nvml_errors: tuple[type[BaseException], ...] = (
        (OSError, nvml_error_cls)
        if isinstance(nvml_error_cls, type) and issubclass(nvml_error_cls, BaseException)
        else (OSError,)
    )
    try:
        nvml.nvmlInit()
        try:
            names: list[str] = []
            for token in tokens:
                if token.isascii() and token.isdigit():
                    handle = nvml.nvmlDeviceGetHandleByIndex(int(token))
                else:
                    handle = nvml.nvmlDeviceGetHandleByUUID(token)
                raw_name = nvml.nvmlDeviceGetName(handle)
                name = (raw_name.decode() if isinstance(raw_name, bytes) else str(raw_name)).strip()
                if not name:
                    raise ContractViolation(f"NVML returned an empty GPU name for {token!r}")
                names.append(name)
            return names
        finally:
            nvml.nvmlShutdown()
    except nvml_errors:
        return None


def _query_gpu_names_nvidia_smi(tokens: Sequence[str]) -> list[str] | None:
    try:
        done = subprocess.run(
            ["nvidia-smi", "--query-gpu=index,uuid,name", "--format=csv,noheader"],
            capture_output=True, text=True, check=True, timeout=30,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    by_index: dict[str, str] = {}
    by_uuid: dict[str, str] = {}
    for raw_line in done.stdout.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        parts = [part.strip() for part in line.split(",", maxsplit=2)]
        if len(parts) != 3 or not parts[2]:
            raise ContractViolation(f"malformed nvidia-smi GPU row: {raw_line!r}")
        gpu_index, gpu_uuid, gpu_name = parts
        by_index[gpu_index] = gpu_name
        if gpu_uuid:
            by_uuid[gpu_uuid] = gpu_name
    if not by_index:
        return None
    names: list[str] = []
    for token in tokens:
        if token.isascii() and token.isdigit():
            resolved = by_index.get(str(int(token)))
        else:
            resolved = by_uuid.get(token)
        if resolved is None:
            raise ContractViolation(f"GPU id {token!r} not found in nvidia-smi output")
        names.append(resolved)
    return names


def _nvml_gpu_name() -> str:
    """Name the target GPU(s) via NVML or nvidia-smi without initialising CUDA."""
    tokens = _target_gpu_tokens()
    names = _query_gpu_names_nvml(tokens)
    if names is None:
        names = _query_gpu_names_nvidia_smi(tokens)
    if not names:
        raise ContractViolation(
            f"could not name CUDA GPU(s) {list(tokens)} via NVML or nvidia-smi"
        )
    unique = sorted(set(names))
    if len(unique) != 1:
        raise ContractViolation(
            f"ABACUS_WORKER_GPUS {list(tokens)} spans mixed GPU models: {unique}"
        )
    return unique[0]


def device_class_string(device: str) -> str:
    """Canonical JSON string describing ``device``'s hardware/software class.

    Uses NVML / ``nvidia-smi`` on CUDA so the parent process never creates a
    CUDA context before spawning workers; raises :class:`ContractViolation` if
    the target GPU(s) cannot be named or span mixed models.
    """
    from ..model.device import check_device, cuda_device_class, device_class

    check_device(device)
    if device == "cpu":
        info: Mapping[str, str | None] = device_class("cpu")
    else:
        info = cuda_device_class(_nvml_gpu_name())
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
    *,
    mps: bool = False,
    gpu_index: int | None = None,
    gpu_uuid: str | None = None,
    worker_pid: int | None = None,
    mps_pipe: str | None = None,
    mps_pipe_live: bool = False,
) -> Path:
    """Atomically write one immutable job record with embedded payload SHA-256.

    If ``<key>.pkl`` already exists and verifies with the same identity, returns
    its path as a no-op without overwriting; otherwise raises
    :class:`ContractViolation` (identity mismatch) or
    :class:`CorruptJobRecordError` (corrupt/torn file). Uses temp file + fsync +
    ``os.replace`` + directory fsync from :mod:`abacus_core.model.artefacts`.
    ``mps``, ``gpu_index``, ``gpu_uuid``, ``worker_pid``, ``mps_pipe``, and
    ``mps_pipe_live`` record run metadata (D-111) in payload metadata outside
    ``identity`` and ``key``.
    """
    actual_key = job_key(identity)
    if actual_key != key:
        raise ContractViolation(f"job record key {key} disagrees with identity key {actual_key}")
    _validate_result_shape(identity, result)
    loss_array = np.asarray(train_loss, dtype=np.float64)
    if loss_array.ndim != 1:
        raise ContractViolation(f"train_loss must be 1-D, got shape {loss_array.shape}")
    if type(mps) is not bool:
        raise ContractViolation(f"mps must be a bool, got {mps!r}")
    if gpu_index is not None and (type(gpu_index) is not int or gpu_index < 0):
        raise ContractViolation(f"gpu_index must be None or a non-negative int, got {gpu_index!r}")
    if gpu_uuid is not None and (not isinstance(gpu_uuid, str) or not gpu_uuid.strip()):
        raise ContractViolation(f"gpu_uuid must be None or a non-empty string, got {gpu_uuid!r}")
    if worker_pid is not None and (type(worker_pid) is not int or worker_pid <= 0):
        raise ContractViolation(f"worker_pid must be None or a positive int, got {worker_pid!r}")
    if mps_pipe is not None and (not isinstance(mps_pipe, str) or not mps_pipe.strip()):
        raise ContractViolation(f"mps_pipe must be None or a non-empty string, got {mps_pipe!r}")
    if type(mps_pipe_live) is not bool:
        raise ContractViolation(f"mps_pipe_live must be a bool, got {mps_pipe_live!r}")
    clean_pipe = mps_pipe.strip() if mps_pipe is not None else None
    if mps_pipe_live and clean_pipe is None:
        raise ContractViolation("mps_pipe_live cannot be True when mps_pipe is None")
    clean_uuid = gpu_uuid.strip() if gpu_uuid is not None else None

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
            "mps": mps,
            "gpu_index": gpu_index,
            "gpu_uuid": clean_uuid,
            "worker_pid": worker_pid,
            "mps_pipe": clean_pipe,
            "mps_pipe_live": mps_pipe_live,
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


_BODY_REQUIRED_KEYS: Final[frozenset[str]] = frozenset({"schema", "identity", "result", "train_loss", "mps"})
_BODY_ALLOWED_KEYS: Final[frozenset[str]] = _BODY_REQUIRED_KEYS | frozenset(
    {"gpu_index", "gpu_uuid", "worker_pid", "mps_pipe", "mps_pipe_live"}
)


def read_job_record(
    path: Path,
    *,
    expected_key: str | None = None,
    expected_identity: Mapping[str, object] | None = None,
) -> JobRecord:
    """Read and verify one job record file.

    Raises :class:`CorruptJobRecordError` when the bytes read are torn,
    malformed, or fail their payload SHA-256 check. I/O errors
    (:class:`OSError`) propagate directly so transient read failures are not
    mistaken for corruption. Raises :class:`ContractViolation` when a
    hash-verified file's embedded identity disagrees with its filename or caller
    expectations.
    """
    raw = path.read_bytes()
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
    if (
        not isinstance(body_obj, dict)
        or not _BODY_REQUIRED_KEYS.issubset(body_obj.keys())
        or not set(body_obj.keys()).issubset(_BODY_ALLOWED_KEYS)
    ):
        raise CorruptJobRecordError(f"{path}: malformed job record body")
    if body_obj["schema"] != JOB_RECORD_SCHEMA:
        raise CorruptJobRecordError(f"{path}: unexpected job record body schema {body_obj['schema']!r}")
    mps_obj: object = body_obj["mps"]
    if type(mps_obj) is not bool:
        raise CorruptJobRecordError(f"{path}: job record mps flag must be a bool")

    gpu_index_obj: object = body_obj.get("gpu_index")
    if gpu_index_obj is not None and (type(gpu_index_obj) is not int or gpu_index_obj < 0):
        raise CorruptJobRecordError(f"{path}: job record gpu_index must be None or a non-negative int")
    gpu_index: int | None = gpu_index_obj

    gpu_uuid_obj: object = body_obj.get("gpu_uuid")
    if gpu_uuid_obj is not None and (not isinstance(gpu_uuid_obj, str) or not gpu_uuid_obj.strip()):
        raise CorruptJobRecordError(f"{path}: job record gpu_uuid must be None or a non-empty string")
    gpu_uuid: str | None = gpu_uuid_obj.strip() if isinstance(gpu_uuid_obj, str) else None

    worker_pid_obj: object = body_obj.get("worker_pid")
    if worker_pid_obj is not None and (type(worker_pid_obj) is not int or worker_pid_obj <= 0):
        raise CorruptJobRecordError(f"{path}: job record worker_pid must be None or a positive int")
    worker_pid: int | None = worker_pid_obj

    mps_pipe_obj: object = body_obj.get("mps_pipe")
    if mps_pipe_obj is not None and (not isinstance(mps_pipe_obj, str) or not mps_pipe_obj.strip()):
        raise CorruptJobRecordError(f"{path}: job record mps_pipe must be None or a non-empty string")
    mps_pipe: str | None = mps_pipe_obj.strip() if isinstance(mps_pipe_obj, str) else None

    mps_pipe_live_obj: object = body_obj.get("mps_pipe_live", False)
    if type(mps_pipe_live_obj) is not bool:
        raise CorruptJobRecordError(f"{path}: job record mps_pipe_live must be a bool")
    if mps_pipe_live_obj and mps_pipe is None:
        raise CorruptJobRecordError(f"{path}: job record mps_pipe_live is True without mps_pipe")
    mps_pipe_live: bool = mps_pipe_live_obj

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
        mps=mps_obj,
        gpu_index=gpu_index,
        gpu_uuid=gpu_uuid,
        worker_pid=worker_pid,
        mps_pipe=mps_pipe,
        mps_pipe_live=mps_pipe_live,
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
        mps: bool | None = None,
    ) -> None:
        self.record_dir = Path(record_dir)
        self.bundle_digest = _require_nonempty(bundle_digest, "bundle_digest")
        self.code_digest = _require_nonempty(code_digest, "code_digest")
        self.device_class = _require_nonempty(device_class, "device_class")
        self.mps = _mps_active() if mps is None else bool(mps)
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
        *,
        gpu_index: int | None = None,
        gpu_uuid: str | None = None,
        worker_pid: int | None = None,
        mps_pipe: str | None = None,
        mps_pipe_live: bool = False,
    ) -> Path:
        return write_job_record(
            self.record_dir,
            key,
            identity,
            result,
            train_loss,
            mps=self.mps,
            gpu_index=gpu_index,
            gpu_uuid=gpu_uuid,
            worker_pid=worker_pid,
            mps_pipe=mps_pipe,
            mps_pipe_live=mps_pipe_live,
        )


def write_sentinel_manifest(
    record_dir: Path,
    expected_keys: Sequence[str],
    *,
    bundle_digest: str,
    code_digest: str,
    device_class: str,
) -> Path:
    """Atomically write ``sentinel-manifest.json`` listing the expected job keys."""
    keys = [str(k) for k in expected_keys]
    if not keys or len(set(keys)) != len(keys) or any(not k.strip() for k in keys):
        raise ContractViolation("sentinel manifest requires non-empty unique expected job keys")
    record_dir.mkdir(parents=True, exist_ok=True)
    target = record_dir / SENTINEL_MANIFEST_FILENAME
    payload = {
        "schema": SENTINEL_MANIFEST_SCHEMA,
        "bundle_digest": _require_nonempty(bundle_digest, "bundle_digest"),
        "code_digest": _require_nonempty(code_digest, "code_digest"),
        "device_class": _require_nonempty(device_class, "device_class"),
        "expected_keys": keys,
    }
    _write_durable(target, (json.dumps(payload, indent=2, sort_keys=True) + "\n").encode("utf-8"))
    _fsync_dir(record_dir)
    return target


@dataclass(frozen=True, slots=True)
class RecordComparison:
    """Comparison outcome across two durable job-record directories."""

    ok: bool
    checked: int
    only_in_a: tuple[str, ...]
    only_in_b: tuple[str, ...]
    mismatches: tuple[tuple[str, str], ...]
    mps_a: tuple[bool, ...] = ()
    mps_b: tuple[bool, ...] = ()
    gpu_uuids_a: tuple[str, ...] = ()
    gpu_uuids_b: tuple[str, ...] = ()
    mps_pipes_a: tuple[str, ...] = ()
    mps_pipes_b: tuple[str, ...] = ()
    mps_live_a: bool = False
    mps_live_b: bool = False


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


def _load_expected_keys(manifest_path: Path) -> tuple[str, ...]:
    raw = json.loads(manifest_path.read_text(encoding="utf-8"))
    if isinstance(raw, dict):
        keys_obj = raw.get("expected_keys")
    elif isinstance(raw, list):
        keys_obj = raw
    else:
        raise ValueError(f"{manifest_path}: expected JSON object with 'expected_keys' or JSON list")
    if not isinstance(keys_obj, list) or not keys_obj or not all(
        isinstance(item, str) and item.strip() for item in keys_obj
    ):
        raise ValueError(f"{manifest_path}: expected_keys must be a non-empty list of strings")
    return tuple(item.strip() for item in keys_obj)


def _check_record_complete(record: JobRecord) -> str | None:
    rows: tuple[ResultRecord, ...]
    if isinstance(record.result, ResultRecord):
        rows = (record.result,)
    elif isinstance(record.result, tuple) and all(isinstance(item, ResultRecord) for item in record.result):
        rows = record.result
    else:
        return f"unsupported job record result type {type(record.result).__name__}"
    if any(not row.complete for row in rows):
        return "record is incomplete (complete=False)"
    neural_obj = record.identity.get("neural")
    if isinstance(neural_obj, Mapping):
        epochs_obj = neural_obj.get("epochs")
        if type(epochs_obj) is int and epochs_obj > 0:
            if len(record.train_loss) != epochs_obj:
                return f"incomplete train_loss length {len(record.train_loss)} != expected epochs {epochs_obj}"
    if not bool(np.isfinite(record.train_loss).all()):
        return "train_loss contains non-finite values"
    return None


def _record_metadata(
    record: JobRecord,
    mps_set: set[bool],
    uuid_set: set[str],
    pipe_set: set[str],
    live_flags: list[bool],
) -> None:
    mps_set.add(bool(record.mps))
    if isinstance(record.gpu_uuid, str) and record.gpu_uuid.strip():
        uuid_set.add(record.gpu_uuid.strip())
    pipe_obj = getattr(record, "mps_pipe", None)
    live_obj = bool(getattr(record, "mps_pipe_live", False))
    if isinstance(pipe_obj, str) and pipe_obj.strip():
        pipe_set.add(pipe_obj.strip())
    live_flags.append(bool(isinstance(pipe_obj, str) and pipe_obj.strip() and live_obj))


def compare_record_dirs(
    dir_a: str | Path,
    dir_b: str | Path,
    *,
    require_mps_differ: bool = False,
    require_gpus: int | None = None,
    expect_jobs: str | Path | Sequence[str] | None = None,
) -> RecordComparison:
    """Compare two job-record directories by key set, result payload bytes, and train_loss bytes.

    Ignores non-scientific metadata (such as ``mps`` flags, ``gpu_index``, ``gpu_uuid``,
    ``worker_pid``, ``mps_pipe``, ``mps_pipe_live``, ``heartbeat.json`` timestamps, and
    outer pickle ``payload_sha256``) when comparing payload bytes, while verifying every
    record is complete (``complete=True`` with full-epoch finite ``train_loss``),
    verifying against ``expect_jobs`` or ``sentinel-manifest.json`` when present, and
    optionally enforcing ``require_mps_differ`` (side A all ``mps=False`` with no live
    MPS pipe; side B all ``mps=True`` with a worker-reported live MPS control pipe) and
    ``require_gpus``. Refuses comparing a directory with itself (same resolved path).
    """
    if require_gpus is not None and (type(require_gpus) is not int or require_gpus < 1):
        raise ContractViolation(f"require_gpus must be None or a positive int, got {require_gpus!r}")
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
    if path_a.resolve() == path_b.resolve():
        return RecordComparison(
            ok=False,
            checked=0,
            only_in_a=(),
            only_in_b=(),
            mismatches=(("<dir>", f"dir_a and dir_b resolve to the same directory: {path_a.resolve()}"),),
        )
    mismatches: list[tuple[str, str]] = []
    expected_set: set[str] | None = None
    if expect_jobs is not None:
        if isinstance(expect_jobs, (str, Path)):
            try:
                expected_set = set(_load_expected_keys(Path(expect_jobs)))
            except (OSError, ValueError, json.JSONDecodeError) as error:
                return RecordComparison(
                    ok=False,
                    checked=0,
                    only_in_a=(),
                    only_in_b=(),
                    mismatches=(("<expect>", f"invalid --expect-jobs manifest: {error}"),),
                )
        else:
            expected_list = [str(k).strip() for k in expect_jobs]
            if not expected_list or any(not k for k in expected_list):
                raise ContractViolation("expect_jobs sequence must contain non-empty key strings")
            expected_set = set(expected_list)
    else:
        manifest_a = path_a / SENTINEL_MANIFEST_FILENAME
        manifest_b = path_b / SENTINEL_MANIFEST_FILENAME
        has_a, has_b = manifest_a.is_file(), manifest_b.is_file()
        if has_a or has_b:
            keys_from_a: set[str] | None = None
            keys_from_b: set[str] | None = None
            if has_a:
                try:
                    keys_from_a = set(_load_expected_keys(manifest_a))
                except (OSError, ValueError, json.JSONDecodeError) as error:
                    mismatches.append(("<expect>", f"dir_a {SENTINEL_MANIFEST_FILENAME} invalid: {error}"))
            if has_b:
                try:
                    keys_from_b = set(_load_expected_keys(manifest_b))
                except (OSError, ValueError, json.JSONDecodeError) as error:
                    mismatches.append(("<expect>", f"dir_b {SENTINEL_MANIFEST_FILENAME} invalid: {error}"))
            if has_a != has_b:
                mismatches.append((
                    "<expect>",
                    f"{SENTINEL_MANIFEST_FILENAME} present on only one side (A={has_a}, B={has_b})",
                ))
            if keys_from_a is not None and keys_from_b is not None and keys_from_a != keys_from_b:
                mismatches.append((
                    "<expect>",
                    f"{SENTINEL_MANIFEST_FILENAME} expected_keys differ between A ({len(keys_from_a)}) "
                    f"and B ({len(keys_from_b)})",
                ))
            expected_set = keys_from_a if keys_from_a is not None else keys_from_b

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
    if expected_set is not None:
        missing_expected = sorted(expected_set - set(common))
        unexpected_keys = sorted((keys_a | keys_b) - expected_set)
        if missing_expected:
            mismatches.append(("<expect>", f"missing expected job key(s): {', '.join(missing_expected)}"))
        if unexpected_keys:
            mismatches.append(("<expect>", f"unexpected job key(s): {', '.join(unexpected_keys)}"))

    mps_seen_a: set[bool] = set()
    mps_seen_b: set[bool] = set()
    uuids_seen_a: set[str] = set()
    uuids_seen_b: set[str] = set()
    pipes_seen_a: set[str] = set()
    pipes_seen_b: set[str] = set()
    live_flags_a: list[bool] = []
    live_flags_b: list[bool] = []

    for key in common:
        try:
            rec_a = read_job_record(path_a / f"{key}.pkl", expected_key=key)
        except (CorruptJobRecordError, ContractViolation) as error:
            mismatches.append((key, f"dir_a invalid: {error}"))
            continue
        _record_metadata(rec_a, mps_seen_a, uuids_seen_a, pipes_seen_a, live_flags_a)
        try:
            rec_b = read_job_record(path_b / f"{key}.pkl", expected_key=key)
        except (CorruptJobRecordError, ContractViolation) as error:
            mismatches.append((key, f"dir_b invalid: {error}"))
            continue
        _record_metadata(rec_b, mps_seen_b, uuids_seen_b, pipes_seen_b, live_flags_b)
        incomplete_a = _check_record_complete(rec_a)
        incomplete_b = _check_record_complete(rec_b)
        if incomplete_a is not None:
            mismatches.append((key, f"dir_a {incomplete_a}"))
        elif incomplete_b is not None:
            mismatches.append((key, f"dir_b {incomplete_b}"))
        elif _result_bytes_signature(rec_a.result) != _result_bytes_signature(rec_b.result):
            mismatches.append((key, "result payload bytes differ"))
        elif _array_signature(rec_a.train_loss) != _array_signature(rec_b.train_loss):
            mismatches.append((key, "train_loss bytes differ"))

    for key in only_in_a:
        try:
            _record_metadata(
                read_job_record(path_a / f"{key}.pkl", expected_key=key),
                mps_seen_a, uuids_seen_a, pipes_seen_a, live_flags_a,
            )
        except (CorruptJobRecordError, ContractViolation):
            pass
    for key in only_in_b:
        try:
            _record_metadata(
                read_job_record(path_b / f"{key}.pkl", expected_key=key),
                mps_seen_b, uuids_seen_b, pipes_seen_b, live_flags_b,
            )
        except (CorruptJobRecordError, ContractViolation):
            pass

    mps_a = tuple(sorted(mps_seen_a))
    mps_b = tuple(sorted(mps_seen_b))
    gpu_uuids_a = tuple(sorted(uuids_seen_a))
    gpu_uuids_b = tuple(sorted(uuids_seen_b))
    mps_pipes_a = tuple(sorted(pipes_seen_a))
    mps_pipes_b = tuple(sorted(pipes_seen_b))
    mps_any_live_a = any(live_flags_a)
    mps_all_live_b = bool(live_flags_b) and all(live_flags_b)

    if require_mps_differ:
        if not (mps_a == (False,) and mps_b == (True,)):
            mismatches.append((
                "<mps>",
                f"require-mps-differ failed: side A mps={list(mps_a)}, side B mps={list(mps_b)} "
                "(expected A=[False] and B=[True])",
            ))
        elif mps_any_live_a:
            mismatches.append((
                "<mps>",
                f"require-mps-differ failed: side A workers reported live MPS pipe(s) {list(mps_pipes_a)}",
            ))
        elif not mps_all_live_b:
            mismatches.append((
                "<mps>",
                f"require-mps-differ failed: side B workers did not all report a live MPS control pipe "
                f"(pipes={list(mps_pipes_b)}, live={sum(live_flags_b)}/{len(live_flags_b)})",
            ))
    if require_gpus is not None and len(gpu_uuids_b) < require_gpus:
        mismatches.append((
            "<gpus>",
            f"require-gpus failed: side B covered {len(gpu_uuids_b)} distinct GPU UUID(s) "
            f"{list(gpu_uuids_b)}, required >= {require_gpus}",
        ))

    ok = not only_in_a and not only_in_b and not mismatches
    return RecordComparison(
        ok=ok,
        checked=len(common),
        only_in_a=only_in_a,
        only_in_b=only_in_b,
        mismatches=tuple(mismatches),
        mps_a=mps_a,
        mps_b=mps_b,
        gpu_uuids_a=gpu_uuids_a,
        gpu_uuids_b=gpu_uuids_b,
        mps_pipes_a=mps_pipes_a,
        mps_pipes_b=mps_pipes_b,
        mps_live_a=mps_any_live_a,
        mps_live_b=mps_all_live_b,
    )


def _format_side_metadata(
    label: str,
    mps: tuple[bool, ...],
    gpu_uuids: tuple[str, ...],
    mps_pipes: tuple[str, ...],
    mps_live: bool,
) -> str:
    mps_text = ",".join("true" if flag else "false" for flag in mps) if mps else "none"
    gpu_text = ",".join(gpu_uuids) if gpu_uuids else "none"
    pipe_text = ",".join(mps_pipes) if mps_pipes else "none"
    return (
        f"  side {label}: mps=[{mps_text}] mps_live={str(mps_live).lower()} "
        f"mps_pipes=[{pipe_text}] gpus={len(gpu_uuids)} [{gpu_text}]"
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
    cmp_parser.add_argument(
        "--require-mps-differ",
        action="store_true",
        help="Fail unless side A records are all mps=false (no live pipe) and side B records are all mps=true with a live MPS control pipe.",
    )
    cmp_parser.add_argument(
        "--require-gpus",
        type=int,
        default=None,
        metavar="N",
        help="Fail unless side B covers at least N distinct GPU UUIDs.",
    )
    cmp_parser.add_argument(
        "--expect-jobs",
        type=Path,
        default=None,
        metavar="MANIFEST",
        help="Fail unless both sides contain exactly the expected job keys listed in MANIFEST (JSON).",
    )
    args = parser.parse_args(list(argv) if argv is not None else None)
    if args.command != "compare":
        parser.error(f"unsupported command {args.command!r}")
    if args.require_gpus is not None and args.require_gpus < 1:
        parser.error("--require-gpus must be >= 1")
    report = compare_record_dirs(
        args.dir_a,
        args.dir_b,
        require_mps_differ=bool(args.require_mps_differ),
        require_gpus=args.require_gpus,
        expect_jobs=args.expect_jobs,
    )
    if report.ok:
        print(f"OK: {report.checked} job records match bit-for-bit ({args.dir_a} vs {args.dir_b})")
        print(_format_side_metadata("A", report.mps_a, report.gpu_uuids_a, report.mps_pipes_a, report.mps_live_a))
        print(_format_side_metadata("B", report.mps_b, report.gpu_uuids_b, report.mps_pipes_b, report.mps_live_b))
        return 0
    print(
        f"DIFF: checked={report.checked} only_in_a={len(report.only_in_a)} "
        f"only_in_b={len(report.only_in_b)} mismatches={len(report.mismatches)}",
        file=sys.stderr,
    )
    print(
        _format_side_metadata("A", report.mps_a, report.gpu_uuids_a, report.mps_pipes_a, report.mps_live_a),
        file=sys.stderr,
    )
    print(
        _format_side_metadata("B", report.mps_b, report.gpu_uuids_b, report.mps_pipes_b, report.mps_live_b),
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
