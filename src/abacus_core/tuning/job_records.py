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
import contextlib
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
    "MPS_TOLERANCE_FACTOR",
    "SENTINEL_MANIFEST_FILENAME",
    "SENTINEL_MANIFEST_SCHEMA",
    "ControlPairSummary",
    "CorruptJobRecordError",
    "FieldToleranceReport",
    "HeartbeatWriter",
    "JobRecord",
    "JobRecordStore",
    "RecordComparison",
    "compare_record_dirs",
    "device_class_string",
    "job_identity",
    "job_key",
    "main",
    "read_job_record",
    "write_job_record",
    "write_sentinel_manifest",
)

JOB_RECORD_SCHEMA: Final[str] = "abacus-v2-job-record-v1"
SENTINEL_MANIFEST_SCHEMA: Final[str] = "abacus-sentinel-manifest-v1"
SENTINEL_MANIFEST_FILENAME: Final[str] = "sentinel-manifest.json"
HEARTBEAT_FILENAME: Final[str] = "heartbeat.json"
HEARTBEAT_INTERVAL_SECONDS: Final[float] = 30.0
MPS_TOLERANCE_FACTOR: Final[int] = 2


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


def _require_exact_int(value: object, message: str, *, append_value: bool = False) -> int:
    if not isinstance(value, int) or isinstance(value, bool):
        raise ContractViolation(f"{message}, got {value!r}" if append_value else message)
    return value


def _unpack_job_tuple(
    job: Sequence[object],
) -> tuple[str, tuple[object, ...], list[int] | None]:
    if not job:
        raise ContractViolation("job tuple is empty")
    kind = job[0]
    if kind == "checkpoints":
        if len(job) != 12:
            raise ContractViolation(f"checkpoints job must have 12 fields, got {len(job)}")
        checkpoints_raw = job[11]
        if not isinstance(checkpoints_raw, Sequence) or isinstance(checkpoints_raw, (str, bytes)):
            raise ContractViolation("checkpoints must be a sequence of integers")
        checkpoints_list = [
            _require_exact_int(entry, "checkpoint must be an int", append_value=True)
            for entry in checkpoints_raw
        ]
        return "checkpoints", tuple(job[3:11]), checkpoints_list
    if kind == "fit":
        if len(job) != 11:
            raise ContractViolation(f"fit job must have 11 fields, got {len(job)}")
        return "fit", tuple(job[3:11]), None
    raise ContractViolation(f"unsupported job kind for durable record key: {kind!r}")


def _validate_job_fields(
    fields: tuple[object, ...],
) -> tuple[Cell, str, int, int, HeadSpec, NeuralSpec, float, int]:
    cell, config_id, seed, fold_id, head, neural, lam, floor = fields
    if not isinstance(cell, Cell):
        raise ContractViolation(f"job cell must be a Cell, got {type(cell).__name__}")
    if not isinstance(config_id, str) or not config_id.strip():
        raise ContractViolation("job config/base id must be a nonempty string")
    int_err = "job seed, fold_id and floor must be exact integers"
    seed_int = _require_exact_int(seed, int_err)
    fold_int = _require_exact_int(fold_id, int_err)
    floor_int = _require_exact_int(floor, int_err)
    if not isinstance(head, HeadSpec):
        raise ContractViolation(f"job head must be a HeadSpec, got {type(head).__name__}")
    if not isinstance(neural, NeuralSpec):
        raise ContractViolation(f"job neural must be a NeuralSpec, got {type(neural).__name__}")
    if not isinstance(lam, (int, float)) or isinstance(lam, bool):
        raise ContractViolation(f"job lam must be a number, got {lam!r}")
    return cell, config_id, seed_int, fold_int, head, neural, float(lam), floor_int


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
    kind_str, raw_fields, checkpoints_list = _unpack_job_tuple(job)
    cell, config_id, seed, fold_id, head, neural, lam, floor = _validate_job_fields(raw_fields)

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
        "lam": lam,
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


def _validate_optional_int(
    value: object,
    min_value: int,
    message: str,
    exc_type: type[Exception],
    *,
    append_value: bool = False,
) -> int | None:
    if value is None:
        return None
    if type(value) is not int or value < min_value:
        raise exc_type(f"{message}, got {value!r}" if append_value else message)
    return value


def _clean_optional_str(
    value: object,
    message: str,
    exc_type: type[Exception],
    *,
    append_value: bool = False,
) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str) or not value.strip():
        raise exc_type(f"{message}, got {value!r}" if append_value else message)
    return value.strip()


def write_job_record(  # noqa: PLR0913  # public durable-record writer API with keyword-only D-111 audit metadata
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
    gpu_index = _validate_optional_int(
        gpu_index, 0, "gpu_index must be None or a non-negative int", ContractViolation, append_value=True,
    )
    clean_uuid = _clean_optional_str(
        gpu_uuid, "gpu_uuid must be None or a non-empty string", ContractViolation, append_value=True,
    )
    worker_pid = _validate_optional_int(
        worker_pid, 1, "worker_pid must be None or a positive int", ContractViolation, append_value=True,
    )
    clean_pipe = _clean_optional_str(
        mps_pipe, "mps_pipe must be None or a non-empty string", ContractViolation, append_value=True,
    )
    if type(mps_pipe_live) is not bool:
        raise ContractViolation(f"mps_pipe_live must be a bool, got {mps_pipe_live!r}")
    if mps_pipe_live and clean_pipe is None:
        raise ContractViolation("mps_pipe_live cannot be True when mps_pipe is None")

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


def _load_verified_record_body(path: Path) -> tuple[dict[object, object], str]:
    raw = path.read_bytes()
    try:
        envelope_obj: object = pickle.loads(raw)  # noqa: S301  # internal durable job record with embedded SHA-256 verification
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
        body_obj: object = pickle.loads(payload_obj)  # noqa: S301  # SHA-256-verified internal durable job record payload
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
    return body_obj, actual_sha


def _parse_record_metadata(
    body_obj: Mapping[object, object],
    path: Path,
) -> tuple[bool, int | None, str | None, int | None, str | None, bool]:
    mps_obj: object = body_obj["mps"]
    if type(mps_obj) is not bool:
        raise CorruptJobRecordError(f"{path}: job record mps flag must be a bool")
    gpu_index = _validate_optional_int(
        body_obj.get("gpu_index"), 0, f"{path}: job record gpu_index must be None or a non-negative int", CorruptJobRecordError,
    )
    gpu_uuid = _clean_optional_str(
        body_obj.get("gpu_uuid"), f"{path}: job record gpu_uuid must be None or a non-empty string", CorruptJobRecordError,
    )
    worker_pid = _validate_optional_int(
        body_obj.get("worker_pid"), 1, f"{path}: job record worker_pid must be None or a positive int", CorruptJobRecordError,
    )
    mps_pipe = _clean_optional_str(
        body_obj.get("mps_pipe"), f"{path}: job record mps_pipe must be None or a non-empty string", CorruptJobRecordError,
    )
    mps_pipe_live_obj: object = body_obj.get("mps_pipe_live", False)
    if type(mps_pipe_live_obj) is not bool:
        raise CorruptJobRecordError(f"{path}: job record mps_pipe_live must be a bool")
    if mps_pipe_live_obj and mps_pipe is None:
        raise CorruptJobRecordError(f"{path}: job record mps_pipe_live is True without mps_pipe")
    return mps_obj, gpu_index, gpu_uuid, worker_pid, mps_pipe, mps_pipe_live_obj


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
    body_obj, actual_sha = _load_verified_record_body(path)
    mps, gpu_index, gpu_uuid, worker_pid, mps_pipe, mps_pipe_live = _parse_record_metadata(body_obj, path)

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
        mps=mps,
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

    def __init__(  # noqa: PLR0913  # public store constructor with keyword-only provenance and D-111 audit flags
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

    def save(  # noqa: PLR0913  # public record-store save API forwarding keyword-only D-111 worker metadata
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
class ControlPairSummary:
    """Per-field max abs diffs measured across one no-MPS control pair."""

    dir_a: str
    dir_b: str
    field_maxes: tuple[tuple[str, float, str | None], ...]


@dataclass(frozen=True, slots=True)
class FieldToleranceReport:
    """Measured raw control max, factor-scaled bound, and A-vs-B diff for one toleranced field."""

    field_path: str
    control_max: float | None
    control_bound: float | None
    control_key: str | None
    control_source: str | None
    measured_diff: float | None
    measured_key: str | None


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
    tolerance_mode: bool = False
    control_pairs: tuple[ControlPairSummary, ...] = ()
    field_tolerances: tuple[FieldToleranceReport, ...] = ()


_TOLERANCED_FIELDS: Final[tuple[str, str]] = ("predictions", "train_loss")
_TOLERANCED_SCALARS: Final[tuple[type[np.float32], type[np.float64]]] = (np.float32, np.float64)


def _array_signature(array: NDArray[np.float64] | NDArray[np.bool_]) -> tuple[tuple[int, ...], str, bytes]:
    arr = np.asarray(array)
    return arr.shape, str(arr.dtype), arr.tobytes()


def _record_exact_signature(record: ResultRecord) -> tuple[object, ...]:
    return (
        record.cell.horizon,
        record.cell.supervision,
        record.config_id,
        record.seed,
        record.folds,
        bool(record.complete),
        _array_signature(record.labels),
        _array_signature(record.mask),
    )


def _record_signature(record: ResultRecord) -> tuple[object, ...]:
    return (*_record_exact_signature(record), _array_signature(record.predictions))


def _result_rows(result: object) -> tuple[str, tuple[ResultRecord, ...]]:
    if isinstance(result, ResultRecord):
        return "fit", (result,)
    if isinstance(result, tuple) and all(isinstance(item, ResultRecord) for item in result):
        return "checkpoints", result
    raise ContractViolation(f"unsupported job record result type {type(result).__name__}")


def _result_bytes_signature(result: object) -> tuple[str, tuple[tuple[object, ...], ...]]:
    kind, rows = _result_rows(result)
    return kind, tuple(_record_signature(item) for item in rows)


def _float_array_max_diff(
    arr_a: np.ndarray[tuple[int, ...], np.dtype[np.generic]],
    arr_b: np.ndarray[tuple[int, ...], np.dtype[np.generic]],
    *,
    field: str,
    compute_diff: bool = True,
) -> float | str:
    if arr_a.shape != arr_b.shape:
        return f"{field}: shape mismatch {arr_a.shape} != {arr_b.shape}"
    if arr_a.dtype != arr_b.dtype:
        return f"{field}: dtype mismatch {arr_a.dtype} != {arr_b.dtype}"
    if arr_a.dtype.type not in _TOLERANCED_SCALARS:
        return f"{field}: unsupported dtype {arr_a.dtype} (expected float32 or float64)"
    fa: NDArray[np.float64] = arr_a.astype(np.float64, copy=False)
    fb: NDArray[np.float64] = arr_b.astype(np.float64, copy=False)
    finite = np.isfinite(fa)
    err: str | None = None
    if not bool(np.array_equal(np.isnan(fa), np.isnan(fb))):
        err = f"{field}: NaN positions differ"
    elif not (
        bool(np.array_equal(np.isposinf(fa), np.isposinf(fb)))
        and bool(np.array_equal(np.isneginf(fa), np.isneginf(fb)))
    ):
        err = f"{field}: Inf positions differ"
    elif not bool(finite.any()):
        err = f"{field}: no finite elements"
    if err is not None:
        return err
    if not compute_diff:
        return 0.0
    with np.errstate(over="ignore", invalid="ignore"):
        abs_diff = np.abs(fa[finite] - fb[finite])
    return float(np.max(abs_diff)) if bool(np.isfinite(abs_diff).all()) else f"{field}: finite difference overflowed float64"


def _compare_record_pair_tolerance(
    rec_a: JobRecord,
    rec_b: JobRecord,
    *,
    compute_diff: bool = True,
) -> tuple[dict[str, float], str | None]:
    if rec_a.identity != rec_b.identity:
        return {}, "identity differs"
    kind_a, rows_a = _result_rows(rec_a.result)
    kind_b, rows_b = _result_rows(rec_b.result)
    if kind_a != kind_b or len(rows_a) != len(rows_b) or not rows_a:
        reason = "empty checkpoints tuple" if not rows_a and kind_a == kind_b and len(rows_a) == len(rows_b) else (
            f"result structure differs ({kind_a}[{len(rows_a)}] != {kind_b}[{len(rows_b)}])"
        )
        return {}, reason
    pred_max = 0.0
    for idx, (row_a, row_b) in enumerate(zip(rows_a, rows_b, strict=True)):
        if _record_exact_signature(row_a) != _record_exact_signature(row_b):
            return {}, f"exact payload fields differ (item {idx})"
        res = _float_array_max_diff(
            row_a.predictions, row_b.predictions, field="predictions", compute_diff=compute_diff,
        )
        if isinstance(res, str):
            return {}, f"{res} (item {idx})"
        pred_max = max(pred_max, res)
    loss_res = _float_array_max_diff(
        rec_a.train_loss, rec_b.train_loss, field="train_loss", compute_diff=compute_diff,
    )
    if isinstance(loss_res, str):
        return {}, loss_res
    return {"predictions": pred_max, "train_loss": loss_res}, None


def _exceeds_tolerance(diff_val: float, raw_max: float) -> bool:
    return diff_val > MPS_TOLERANCE_FACTOR * raw_max


def _load_expected_keys(manifest_path: Path) -> tuple[str, ...]:
    raw = json.loads(manifest_path.read_text(encoding="utf-8"))
    if isinstance(raw, dict):
        keys_obj = raw.get("expected_keys")
    elif isinstance(raw, list):
        keys_obj = raw
    else:
        raise TypeError(f"{manifest_path}: expected JSON object with 'expected_keys' or JSON list")
    if not isinstance(keys_obj, list) or not keys_obj or not all(
        isinstance(item, str) and item.strip() for item in keys_obj
    ):
        raise ValueError(f"{manifest_path}: expected_keys must be a non-empty list of strings")
    return tuple(item.strip() for item in keys_obj)


def _check_record_complete(record: JobRecord) -> str | None:
    try:
        _, rows = _result_rows(record.result)
    except ContractViolation as error:
        return str(error)
    if any(not row.complete for row in rows):
        return "record is incomplete (complete=False)"
    neural_obj = record.identity.get("neural")
    if isinstance(neural_obj, Mapping):
        epochs_obj = neural_obj.get("epochs")
        if type(epochs_obj) is int and epochs_obj > 0 and len(record.train_loss) != epochs_obj:
            return f"incomplete train_loss length {len(record.train_loss)} != expected epochs {epochs_obj}"
    if not bool(np.isfinite(record.train_loss).all()):
        return "train_loss contains non-finite values"
    return None


class _SideMeta:
    __slots__ = ("live_flags", "missing_uuid", "mps", "pipes", "uuids")

    def __init__(self) -> None:
        self.mps: set[bool] = set()
        self.uuids: set[str] = set()
        self.pipes: set[str] = set()
        self.live_flags: list[bool] = []
        self.missing_uuid: bool = False

    def add(self, record: JobRecord) -> None:
        self.mps.add(bool(record.mps))
        if isinstance(record.gpu_uuid, str) and record.gpu_uuid.strip():
            self.uuids.add(record.gpu_uuid.strip())
        else:
            self.missing_uuid = True
        pipe_obj = record.mps_pipe
        if isinstance(pipe_obj, str) and pipe_obj.strip():
            self.pipes.add(pipe_obj.strip())
            self.live_flags.append(bool(record.mps_pipe_live))
        else:
            self.live_flags.append(False)


def _normalize_control_pairs(
    tolerance_from: Sequence[Sequence[str | Path]],
) -> tuple[tuple[Path, Path], ...]:
    if isinstance(tolerance_from, (str, bytes, Path)) or not isinstance(tolerance_from, Sequence):
        raise ContractViolation("tolerance_from must be a non-empty sequence of (dir_a, dir_b) pairs")
    pairs: list[tuple[Path, Path]] = []
    for item in tolerance_from:
        if (
            isinstance(item, (str, bytes, Path))
            or not isinstance(item, Sequence)
            or len(item) != 2
            or not isinstance(item[0], (str, Path))
            or not isinstance(item[1], (str, Path))
        ):
            raise ContractViolation("tolerance_from must be a non-empty sequence of (dir_a, dir_b) pairs")
        pairs.append((Path(item[0]), Path(item[1])))
    if not pairs:
        raise ContractViolation("tolerance_from must name at least one control pair")
    return tuple(pairs)


def _dir_id(path: Path) -> tuple[int, int]:
    st = path.stat()
    return (st.st_dev, st.st_ino)


def _validate_control_dirs(
    normalized_controls: tuple[tuple[Path, Path], ...],
    dir_a_id: tuple[int, int],
    dir_b_id: tuple[int, int],
    *,
    require_mps_differ: bool,
) -> str | None:
    seen_pairs: dict[frozenset[tuple[int, int]], int] = {}
    endpoints: set[tuple[int, int]] = set()
    for idx_ctrl, (ctrl_path_a, ctrl_path_b) in enumerate(normalized_controls, start=1):
        if not ctrl_path_a.is_dir() or not ctrl_path_b.is_dir():
            missing = [str(p) for p in (ctrl_path_a, ctrl_path_b) if not p.is_dir()]
            return f"control[{idx_ctrl}] directory does not exist: {', '.join(missing)}"
        id_a, id_b = _dir_id(ctrl_path_a), _dir_id(ctrl_path_b)
        if id_a == id_b:
            return f"control[{idx_ctrl}] dirs refer to the same directory: {ctrl_path_a}"
        if dir_b_id in (id_a, id_b):
            return f"control[{idx_ctrl}] directory refers to dir_b: {ctrl_path_a} vs {ctrl_path_b}"
        pair_key = frozenset((id_a, id_b))
        if pair_key in seen_pairs:
            return f"control[{idx_ctrl}] duplicates control[{seen_pairs[pair_key]}]: {ctrl_path_a} vs {ctrl_path_b}"
        seen_pairs[pair_key] = idx_ctrl
        endpoints.update((id_a, id_b))
    if (
        require_mps_differ
        and normalized_controls
        and (len(seen_pairs) != 3 or len(endpoints) != 3 or dir_a_id not in endpoints)
    ):
        return (
            "D-111 --require-mps-differ requires 3 control pairs forming the triangle (AB, AC, BC) "
            f"over 3 distinct no-MPS dirs including dir_a (got {len(seen_pairs)} pair(s), "
            f"{len(endpoints)} distinct dir(s), dir_a_in_controls={dir_a_id in endpoints})"
        )
    return None


def _load_side_manifest(
    manifest_path: Path,
    side_label: str,
    present: bool,
    mismatches: list[tuple[str, str]],
) -> set[str] | None:
    if not present:
        return None
    try:
        return set(_load_expected_keys(manifest_path))
    except (OSError, ValueError, TypeError, json.JSONDecodeError) as error:
        mismatches.append(("<expect>", f"{side_label} {SENTINEL_MANIFEST_FILENAME} invalid: {error}"))
        return None


def _resolve_expected_keys(
    path_a: Path,
    path_b: Path,
    expect_jobs: str | Path | Sequence[str] | None,
) -> tuple[set[str] | None, list[tuple[str, str]], str | None]:
    if expect_jobs is not None:
        if isinstance(expect_jobs, (str, Path)):
            try:
                return set(_load_expected_keys(Path(expect_jobs))), [], None
            except (OSError, ValueError, TypeError, json.JSONDecodeError) as error:
                return None, [], f"invalid --expect-jobs manifest: {error}"
        expected_list = [str(k).strip() for k in expect_jobs]
        if not expected_list or any(not k for k in expected_list):
            raise ContractViolation("expect_jobs sequence must contain non-empty key strings")
        return set(expected_list), [], None

    manifest_a, manifest_b = path_a / SENTINEL_MANIFEST_FILENAME, path_b / SENTINEL_MANIFEST_FILENAME
    has_a, has_b = manifest_a.is_file(), manifest_b.is_file()
    if not (has_a or has_b):
        return None, [], None

    mismatches: list[tuple[str, str]] = []
    keys_from_a = _load_side_manifest(manifest_a, "dir_a", has_a, mismatches)
    keys_from_b = _load_side_manifest(manifest_b, "dir_b", has_b, mismatches)
    if has_a != has_b:
        mismatches.append(("<expect>", f"{SENTINEL_MANIFEST_FILENAME} present on only one side (A={has_a}, B={has_b})"))
    if keys_from_a is not None and keys_from_b is not None and keys_from_a != keys_from_b:
        mismatches.append((
            "<expect>",
            f"{SENTINEL_MANIFEST_FILENAME} expected_keys differ between A ({len(keys_from_a)}) and B ({len(keys_from_b)})",
        ))
    return (keys_from_a if keys_from_a is not None else keys_from_b), mismatches, None


def _check_control_key_set(
    idx_ctrl: int,
    pair_label: str,
    keys_ctrl_a: set[str],
    keys_ctrl_b: set[str],
    target_keys: set[str],
) -> tuple[str, str] | None:
    key_problems: list[str] = []
    for side_label, ctrl_keys in (("control_a", keys_ctrl_a), ("control_b", keys_ctrl_b)):
        missing_k, extra_k = sorted(target_keys - ctrl_keys), sorted(ctrl_keys - target_keys)
        if missing_k:
            key_problems.append(f"{side_label} missing: {', '.join(missing_k)}")
        if extra_k:
            key_problems.append(f"{side_label} extra: {', '.join(extra_k)}")
    if not key_problems:
        return None
    return (
        "<control>",
        f"control[{idx_ctrl}] ({pair_label}) key set differs from DIR_A/DIR_B ({'; '.join(key_problems)})",
    )


def _load_control_key_diffs(
    ctrl_paths: tuple[Path, Path],
    key: str,
    ref_a: JobRecord | None,
    metas: tuple[_SideMeta, _SideMeta],
) -> tuple[dict[str, float] | None, str | None]:
    ctrl_path_a, ctrl_path_b = ctrl_paths
    meta_a, meta_b = metas
    pair_label = f"{ctrl_path_a} vs {ctrl_path_b}"
    try:
        c_rec_a = read_job_record(ctrl_path_a / f"{key}.pkl", expected_key=key)
    except (CorruptJobRecordError, ContractViolation) as error:
        return None, f"control_a {key} invalid: {error}"
    meta_a.add(c_rec_a)
    try:
        c_rec_b = read_job_record(ctrl_path_b / f"{key}.pkl", expected_key=key)
    except (CorruptJobRecordError, ContractViolation) as error:
        return None, f"control_b {key} invalid: {error}"
    meta_b.add(c_rec_b)
    c_inc_a, c_inc_b = _check_record_complete(c_rec_a), _check_record_complete(c_rec_b)
    if c_inc_a is not None or c_inc_b is not None:
        detail = f"control_a {key} {c_inc_a}" if c_inc_a is not None else f"control_b {key} {c_inc_b}"
        return None, detail
    if ref_a is not None:
        _, compat_err = _compare_record_pair_tolerance(ref_a, c_rec_a, compute_diff=False)
        if compat_err is not None:
            return None, f"({pair_label}) on {key}: control_a differs from dir_a ({compat_err})"
    c_diffs, c_err = _compare_record_pair_tolerance(c_rec_a, c_rec_b)
    if c_err is not None:
        return None, f"({pair_label}) mismatch on {key}: {c_err}"
    return c_diffs, None


def _check_control_meta(
    idx_ctrl: int,
    pair_label: str,
    meta_a: _SideMeta,
    meta_b: _SideMeta,
    allowed_uuids: set[str],
) -> list[tuple[str, str]]:
    mismatches: list[tuple[str, str]] = []
    if meta_a.mps != {False} or meta_b.mps != {False} or any(meta_a.live_flags) or any(meta_b.live_flags):
        mismatches.append((
            "<control>",
            (
                f"control[{idx_ctrl}] ({pair_label}) dirs must be no-MPS with no live MPS pipe "
                f"(control_a mps={sorted(meta_a.mps)} live={any(meta_a.live_flags)}, "
                f"control_b mps={sorted(meta_b.mps)} live={any(meta_b.live_flags)})"
            ),
        ))
    if meta_a.missing_uuid or meta_b.missing_uuid:
        mismatches.append(("<control>", f"control[{idx_ctrl}] ({pair_label}) has record(s) missing gpu_uuid"))
    foreign_uuids = sorted((meta_a.uuids | meta_b.uuids) - allowed_uuids)
    if foreign_uuids:
        mismatches.append((
            "<control>",
            (
                f"control[{idx_ctrl}] ({pair_label}) contains foreign GPU UUID(s) not seen on "
                f"dir_b: {', '.join(foreign_uuids)}"
            ),
        ))
    return mismatches


def _evaluate_one_control_pair(
    idx_ctrl: int,
    ctrl_paths: tuple[Path, Path],
    target_keys: set[str],
    records_a: Mapping[str, JobRecord],
    allowed_uuids: set[str],
) -> tuple[ControlPairSummary, list[tuple[str, str]]]:
    ctrl_path_a, ctrl_path_b = ctrl_paths
    pair_label = f"{ctrl_path_a} vs {ctrl_path_b}"
    keys_ctrl_a = {p.stem for p in ctrl_path_a.glob("*.pkl")}
    keys_ctrl_b = {p.stem for p in ctrl_path_b.glob("*.pkl")}
    mismatches: list[tuple[str, str]] = []
    key_mismatch = _check_control_key_set(idx_ctrl, pair_label, keys_ctrl_a, keys_ctrl_b, target_keys)
    if key_mismatch is not None:
        mismatches.append(key_mismatch)

    meta_a, meta_b = _SideMeta(), _SideMeta()
    pair_bounds: dict[str, float] = {}
    pair_max_keys: dict[str, str] = {}
    for key in sorted(keys_ctrl_a & keys_ctrl_b):
        c_diffs, c_err = _load_control_key_diffs(ctrl_paths, key, records_a.get(key), (meta_a, meta_b))
        if c_err is not None:
            mismatches.append(("<control>", f"control[{idx_ctrl}] {c_err}"))
            continue
        if c_diffs is None:
            continue
        for field_path, diff_val in c_diffs.items():
            if field_path not in pair_bounds or diff_val > pair_bounds[field_path]:
                pair_bounds[field_path] = diff_val
                pair_max_keys[field_path] = key

    summary = ControlPairSummary(
        dir_a=str(ctrl_path_a),
        dir_b=str(ctrl_path_b),
        field_maxes=tuple(
            (fp, pair_bounds[fp], pair_max_keys.get(fp))
            for fp in _TOLERANCED_FIELDS
            if fp in pair_bounds
        ),
    )
    mismatches.extend(_check_control_meta(idx_ctrl, pair_label, meta_a, meta_b, allowed_uuids))
    return summary, mismatches


def _evaluate_control_pairs(
    normalized_controls: tuple[tuple[Path, Path], ...],
    *,
    target_keys: set[str],
    records_a: Mapping[str, JobRecord],
    allowed_uuids: set[str],
) -> tuple[list[ControlPairSummary], list[tuple[str, str]]]:
    summaries: list[ControlPairSummary] = []
    mismatches: list[tuple[str, str]] = []
    for idx_ctrl, ctrl_paths in enumerate(normalized_controls, start=1):
        summary, pair_mismatches = _evaluate_one_control_pair(
            idx_ctrl, ctrl_paths, target_keys, records_a, allowed_uuids,
        )
        summaries.append(summary)
        mismatches.extend(pair_mismatches)
    return summaries, mismatches


def _failed_comparison(tag: str, message: str, *, tolerance_mode: bool) -> RecordComparison:
    return RecordComparison(
        ok=False,
        checked=0,
        only_in_a=(),
        only_in_b=(),
        mismatches=((tag, message),),
        tolerance_mode=tolerance_mode,
    )


def _preflight_record_dirs(
    path_a: Path,
    path_b: Path,
    normalized_controls: tuple[tuple[Path, Path], ...],
    *,
    require_mps_differ: bool,
) -> RecordComparison | None:
    tolerance_mode = bool(normalized_controls)
    if not path_a.is_dir() or not path_b.is_dir():
        missing = [str(p) for p in (path_a, path_b) if not p.is_dir()]
        return _failed_comparison(
            "<dir>", f"directory does not exist: {', '.join(missing)}", tolerance_mode=tolerance_mode,
        )
    dir_a_id, dir_b_id = _dir_id(path_a), _dir_id(path_b)
    if dir_a_id == dir_b_id:
        return _failed_comparison(
            "<dir>", f"dir_a and dir_b refer to the same directory: {path_a}", tolerance_mode=tolerance_mode,
        )
    ctrl_dir_err = _validate_control_dirs(
        normalized_controls, dir_a_id, dir_b_id, require_mps_differ=require_mps_differ,
    )
    if ctrl_dir_err is not None:
        return _failed_comparison("<control>", ctrl_dir_err, tolerance_mode=True)
    return None


def _check_expected_key_set(
    expected_set: set[str] | None,
    common: Sequence[str],
    all_keys: set[str],
) -> list[tuple[str, str]]:
    if expected_set is None:
        return []
    mismatches: list[tuple[str, str]] = []
    missing_expected = sorted(expected_set - set(common))
    unexpected_keys = sorted(all_keys - expected_set)
    if missing_expected:
        mismatches.append(("<expect>", f"missing expected job key(s): {', '.join(missing_expected)}"))
    if unexpected_keys:
        mismatches.append(("<expect>", f"unexpected job key(s): {', '.join(unexpected_keys)}"))
    return mismatches


def _scan_common_records(
    path_a: Path,
    path_b: Path,
    common: Sequence[str],
    *,
    tolerance_mode: bool,
) -> tuple[_SideMeta, _SideMeta, dict[str, JobRecord], list[tuple[str, JobRecord, JobRecord]], list[tuple[str, str]]]:
    meta_a, meta_b = _SideMeta(), _SideMeta()
    records_a: dict[str, JobRecord] = {}
    loaded_common: list[tuple[str, JobRecord, JobRecord]] = []
    mismatches: list[tuple[str, str]] = []

    for key in common:
        try:
            rec_a = read_job_record(path_a / f"{key}.pkl", expected_key=key)
        except (CorruptJobRecordError, ContractViolation) as error:
            mismatches.append((key, f"dir_a invalid: {error}"))
            continue
        meta_a.add(rec_a)
        try:
            rec_b = read_job_record(path_b / f"{key}.pkl", expected_key=key)
        except (CorruptJobRecordError, ContractViolation) as error:
            mismatches.append((key, f"dir_b invalid: {error}"))
            continue
        meta_b.add(rec_b)
        incomplete_a, incomplete_b = _check_record_complete(rec_a), _check_record_complete(rec_b)
        if incomplete_a is not None:
            mismatches.append((key, f"dir_a {incomplete_a}"))
        elif incomplete_b is not None:
            mismatches.append((key, f"dir_b {incomplete_b}"))
        elif tolerance_mode:
            records_a[key] = rec_a
            loaded_common.append((key, rec_a, rec_b))
        elif _result_bytes_signature(rec_a.result) != _result_bytes_signature(rec_b.result):
            mismatches.append((key, "result payload bytes differ"))
        elif _array_signature(rec_a.train_loss) != _array_signature(rec_b.train_loss):
            mismatches.append((key, "train_loss bytes differ"))
    return meta_a, meta_b, records_a, loaded_common, mismatches


def _scan_one_side_only(
    path: Path,
    keys: Sequence[str],
    meta: _SideMeta,
    records: dict[str, JobRecord] | None = None,
) -> None:
    for key in keys:
        with contextlib.suppress(CorruptJobRecordError, ContractViolation):
            rec = read_job_record(path / f"{key}.pkl", expected_key=key)
            meta.add(rec)
            if records is not None:
                records[key] = rec


def _check_common_against_bounds(
    loaded_common: Sequence[tuple[str, JobRecord, JobRecord]],
    overall_control: Mapping[str, tuple[float, str | None, str]],
) -> tuple[dict[str, float], dict[str, str], list[tuple[str, str]]]:
    measured_diffs: dict[str, float] = {}
    measured_max_keys: dict[str, str] = {}
    mismatches: list[tuple[str, str]] = []
    for key, rec_a, rec_b in loaded_common:
        ab_diffs, ab_err = _compare_record_pair_tolerance(rec_a, rec_b)
        if ab_err is not None:
            mismatches.append((key, ab_err))
            continue
        for field_path, diff_val in ab_diffs.items():
            if field_path not in measured_diffs or diff_val > measured_diffs[field_path]:
                measured_diffs[field_path] = diff_val
                measured_max_keys[field_path] = key
            if field_path not in overall_control:
                mismatches.append((key, f"{field_path} missing from control pair"))
            elif _exceeds_tolerance(diff_val, overall_control[field_path][0]):
                raw_max = overall_control[field_path][0]
                mismatches.append((
                    key,
                    (
                        f"{field_path} max_abs_diff={diff_val!r} exceeds "
                        f"{MPS_TOLERANCE_FACTOR}x control_max={raw_max!r}"
                    ),
                ))
    return measured_diffs, measured_max_keys, mismatches


def _build_field_tolerance_reports(
    overall_control: Mapping[str, tuple[float, str | None, str]],
    measured_diffs: Mapping[str, float],
    measured_max_keys: Mapping[str, str],
) -> tuple[FieldToleranceReport, ...]:
    reports: list[FieldToleranceReport] = []
    for fp in _TOLERANCED_FIELDS:
        ctrl_entry = overall_control.get(fp)
        ctrl_max: float | None = ctrl_entry[0] if ctrl_entry is not None else None
        bound_val = float(MPS_TOLERANCE_FACTOR * ctrl_max) if ctrl_max is not None else None
        reports.append(
            FieldToleranceReport(
                field_path=fp,
                control_max=ctrl_max,
                control_bound=bound_val,
                control_key=ctrl_entry[1] if ctrl_entry is not None else None,
                control_source=ctrl_entry[2] if ctrl_entry is not None else None,
                measured_diff=measured_diffs.get(fp),
                measured_key=measured_max_keys.get(fp),
            )
        )
    return tuple(reports)


def _run_tolerance_checks(
    normalized_controls: tuple[tuple[Path, Path], ...],
    *,
    target_keys: set[str],
    records_a: Mapping[str, JobRecord],
    loaded_common: Sequence[tuple[str, JobRecord, JobRecord]],
    metas: tuple[_SideMeta, _SideMeta],
) -> tuple[list[ControlPairSummary], tuple[FieldToleranceReport, ...], list[tuple[str, str]]]:
    meta_a, meta_b = metas
    mismatches: list[tuple[str, str]] = []
    if meta_a.missing_uuid:
        mismatches.append(("<gpus>", "dir_a has record(s) missing gpu_uuid in tolerance mode"))
    if meta_b.missing_uuid or not meta_b.uuids:
        mismatches.append(("<gpus>", "dir_b has record(s) missing gpu_uuid in tolerance mode"))
    foreign_a = sorted(meta_a.uuids - meta_b.uuids)
    if foreign_a:
        mismatches.append(("<gpus>", f"dir_a contains foreign GPU UUID(s) not seen on dir_b: {', '.join(foreign_a)}"))

    control_pair_summaries, ctrl_mismatches = _evaluate_control_pairs(
        normalized_controls,
        target_keys=target_keys,
        records_a=records_a,
        allowed_uuids=meta_b.uuids,
    )
    mismatches.extend(ctrl_mismatches)
    overall_control: dict[str, tuple[float, str | None, str]] = {}
    for pair in control_pair_summaries:
        pair_label = f"{pair.dir_a} vs {pair.dir_b}"
        for fp, val, c_key in pair.field_maxes:
            if fp not in overall_control or val > overall_control[fp][0]:
                overall_control[fp] = (val, c_key, pair_label)

    measured_diffs, measured_max_keys, bound_mismatches = _check_common_against_bounds(
        loaded_common, overall_control,
    )
    mismatches.extend(bound_mismatches)
    field_tolerances = _build_field_tolerance_reports(overall_control, measured_diffs, measured_max_keys)
    return control_pair_summaries, field_tolerances, mismatches


def _check_mps_and_gpu_gates(
    meta_a: _SideMeta,
    meta_b: _SideMeta,
    *,
    require_mps_differ: bool,
    require_gpus: int | None,
) -> list[tuple[str, str]]:
    mismatches: list[tuple[str, str]] = []
    mps_a, mps_b = tuple(sorted(meta_a.mps)), tuple(sorted(meta_b.mps))
    gpu_uuids_b = tuple(sorted(meta_b.uuids))
    mps_pipes_a, mps_pipes_b = tuple(sorted(meta_a.pipes)), tuple(sorted(meta_b.pipes))
    mps_any_live_a = any(meta_a.live_flags)
    mps_all_live_b = bool(meta_b.live_flags) and all(meta_b.live_flags)

    if require_mps_differ:
        if not (mps_a == (False,) and mps_b == (True,)):
            mismatches.append((
                "<mps>",
                (
                    f"require-mps-differ failed: side A mps={list(mps_a)}, side B mps={list(mps_b)} "
                    "(expected A=[False] and B=[True])"
                ),
            ))
        elif mps_any_live_a:
            mismatches.append(("<mps>", f"require-mps-differ failed: side A workers reported live MPS pipe(s) {list(mps_pipes_a)}"))
        elif not mps_all_live_b:
            mismatches.append((
                "<mps>",
                (
                    f"require-mps-differ failed: side B workers did not all report a live MPS control pipe "
                    f"(pipes={list(mps_pipes_b)}, live={sum(meta_b.live_flags)}/{len(meta_b.live_flags)})"
                ),
            ))
    if require_gpus is not None and len(gpu_uuids_b) < require_gpus:
        mismatches.append((
            "<gpus>",
            (
                f"require-gpus failed: side B covered {len(gpu_uuids_b)} distinct GPU UUID(s) "
                f"{list(gpu_uuids_b)}, required >= {require_gpus}"
            ),
        ))
    return mismatches


def compare_record_dirs(  # noqa: PLR0913  # public comparison API with keyword-only D-111 proof gates
    dir_a: str | Path,
    dir_b: str | Path,
    *,
    require_mps_differ: bool = False,
    require_gpus: int | None = None,
    expect_jobs: str | Path | Sequence[str] | None = None,
    tolerance_from: Sequence[Sequence[str | Path]] | None = None,
) -> RecordComparison:
    """Compare two job-record directories by key set, result payload, and train_loss.

    In default mode (``tolerance_from=None``), requires exact bit-for-bit equality on
    ``ResultRecord`` payloads and ``train_loss`` in a streaming per-key pass. When
    ``tolerance_from`` supplies a non-empty sequence of ``(ctrl_a, ctrl_b)`` no-MPS
    control pairs (forming the 3-dir triangle ``AB, AC, BC`` containing ``dir_a`` when
    ``require_mps_differ=True``), computes two pooled float64 bounds — ``predictions``
    and ``train_loss`` — scaled by ``MPS_TOLERANCE_FACTOR`` (``2``), requiring non-empty
    finite ``float32``/``float64`` evidence, matching shapes/dtypes/NaN/Inf positions,
    same-box GPU UUIDs against ``dir_b``, and byte-exact equality on every other field.
    """
    if require_gpus is not None and (type(require_gpus) is not int or require_gpus < 1):
        raise ContractViolation(f"require_gpus must be None or a positive int, got {require_gpus!r}")
    normalized_controls = _normalize_control_pairs(tolerance_from) if tolerance_from is not None else ()
    tolerance_mode = bool(normalized_controls)
    path_a, path_b = Path(dir_a), Path(dir_b)

    preflight_err = _preflight_record_dirs(
        path_a, path_b, normalized_controls, require_mps_differ=require_mps_differ,
    )
    if preflight_err is not None:
        return preflight_err
    expected_set, mismatches, fatal_expect_err = _resolve_expected_keys(path_a, path_b, expect_jobs)
    if fatal_expect_err is not None:
        return _failed_comparison("<expect>", fatal_expect_err, tolerance_mode=tolerance_mode)

    keys_a = {p.stem for p in path_a.glob("*.pkl")}
    keys_b = {p.stem for p in path_b.glob("*.pkl")}
    if not keys_a and not keys_b:
        return _failed_comparison("<empty>", "no job records found in either directory", tolerance_mode=tolerance_mode)
    only_in_a = tuple(sorted(keys_a - keys_b))
    only_in_b = tuple(sorted(keys_b - keys_a))
    common = sorted(keys_a & keys_b)
    mismatches.extend(_check_expected_key_set(expected_set, common, keys_a | keys_b))

    meta_a, meta_b, records_a, loaded_common, scan_mismatches = _scan_common_records(
        path_a, path_b, common, tolerance_mode=tolerance_mode,
    )
    mismatches.extend(scan_mismatches)
    _scan_one_side_only(path_a, only_in_a, meta_a, records_a if tolerance_mode else None)
    _scan_one_side_only(path_b, only_in_b, meta_b)

    control_pair_summaries: list[ControlPairSummary] = []
    field_tolerances: tuple[FieldToleranceReport, ...] = ()
    if tolerance_mode:
        control_pair_summaries, field_tolerances, tol_mismatches = _run_tolerance_checks(
            normalized_controls,
            target_keys=keys_a | keys_b,
            records_a=records_a,
            loaded_common=loaded_common,
            metas=(meta_a, meta_b),
        )
        mismatches.extend(tol_mismatches)

    mismatches.extend(
        _check_mps_and_gpu_gates(
            meta_a, meta_b, require_mps_differ=require_mps_differ, require_gpus=require_gpus,
        )
    )
    return RecordComparison(
        ok=not only_in_a and not only_in_b and not mismatches,
        checked=len(common),
        only_in_a=only_in_a,
        only_in_b=only_in_b,
        mismatches=tuple(mismatches),
        mps_a=tuple(sorted(meta_a.mps)),
        mps_b=tuple(sorted(meta_b.mps)),
        gpu_uuids_a=tuple(sorted(meta_a.uuids)),
        gpu_uuids_b=tuple(sorted(meta_b.uuids)),
        mps_pipes_a=tuple(sorted(meta_a.pipes)),
        mps_pipes_b=tuple(sorted(meta_b.pipes)),
        mps_live_a=any(meta_a.live_flags),
        mps_live_b=bool(meta_b.live_flags) and all(meta_b.live_flags),
        tolerance_mode=tolerance_mode,
        control_pairs=tuple(control_pair_summaries),
        field_tolerances=field_tolerances,
    )


def _format_control_pair(index: int, pair: ControlPairSummary) -> str:
    details = (
        ", ".join(f"{fp}={val!r} (key={key})" for fp, val, key in pair.field_maxes)
        if pair.field_maxes
        else "missing control"
    )
    return f"  control[{index}] ({pair.dir_a} vs {pair.dir_b}): {details}"


def _format_field_tolerance(entry: FieldToleranceReport, *, ok: bool) -> str:
    measured_text = (
        "unmeasured"
        if entry.measured_diff is None
        else f"max_abs_diff={entry.measured_diff!r} (key={entry.measured_key})"
    )
    control_text = (
        "missing control"
        if entry.control_max is None or entry.control_bound is None
        else (
            f"control_bound={entry.control_bound!r} "
            f"({MPS_TOLERANCE_FACTOR}x control_max={entry.control_max!r}, "
            f"source={entry.control_source}, key={entry.control_key})"
        )
    )
    if entry.measured_diff is None or entry.control_max is None:
        return f"  field {entry.field_path}: {measured_text} | {control_text} [FAIL]"
    cmp_op = "<=" if not _exceeds_tolerance(entry.measured_diff, entry.control_max) else ">"
    status = "PASS" if ok else "FAIL"
    return f"  field {entry.field_path}: {measured_text} {cmp_op} {control_text} [{status}]"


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


def _build_cli_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m abacus_core.tuning.job_records",
        allow_abbrev=False,
    )
    subparsers = parser.add_subparsers(dest="command", required=True)
    cmp_parser = subparsers.add_parser(
        "compare",
        help=(
            "Compare two job-record directories by key set, result payload, and train_loss "
            "(exact by default, or within --tolerance-from control bounds)."
        ),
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
    cmp_parser.add_argument(
        "--tolerance-from",
        action="append",
        nargs=2,
        type=Path,
        default=None,
        metavar=("CONTROL_A", "CONTROL_B"),
        help=(
            "Repeatable. Measure pooled per-field bounds across one or more no-MPS control pairs "
            f"(bound = {MPS_TOLERANCE_FACTOR}x max |a - b| over predictions and train_loss across all given pairs)."
        ),
    )
    return parser


def _format_ok_lines(report: RecordComparison, dir_a: Path, dir_b: Path) -> list[str]:
    lines: list[str] = []
    if report.tolerance_mode:
        lines.append(
            f"OK: {report.checked} job records match within {MPS_TOLERANCE_FACTOR}x control tolerance "
            f"({dir_a} vs {dir_b}; {len(report.control_pairs)} control pair(s))"
        )
        lines.extend(_format_control_pair(idx, pair) for idx, pair in enumerate(report.control_pairs, start=1))
        lines.extend(_format_field_tolerance(entry, ok=True) for entry in report.field_tolerances)
    else:
        lines.append(f"OK: {report.checked} job records match bit-for-bit ({dir_a} vs {dir_b})")
    lines.append(_format_side_metadata("A", report.mps_a, report.gpu_uuids_a, report.mps_pipes_a, report.mps_live_a))
    lines.append(_format_side_metadata("B", report.mps_b, report.gpu_uuids_b, report.mps_pipes_b, report.mps_live_b))
    return lines


def _format_diff_lines(report: RecordComparison) -> list[str]:
    return [
        (
            f"DIFF: checked={report.checked} only_in_a={len(report.only_in_a)} "
            f"only_in_b={len(report.only_in_b)} mismatches={len(report.mismatches)}"
        ),
        *(_format_control_pair(idx, pair) for idx, pair in enumerate(report.control_pairs, start=1)),
        *(_format_field_tolerance(entry, ok=False) for entry in report.field_tolerances),
        _format_side_metadata("A", report.mps_a, report.gpu_uuids_a, report.mps_pipes_a, report.mps_live_a),
        _format_side_metadata("B", report.mps_b, report.gpu_uuids_b, report.mps_pipes_b, report.mps_live_b),
        *(f"  only in A: {key}" for key in report.only_in_a),
        *(f"  only in B: {key}" for key in report.only_in_b),
        *(f"  mismatch {key}: {reason}" for key, reason in report.mismatches),
    ]


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point: ``python -m abacus_core.tuning.job_records compare DIR_A DIR_B``."""
    parser = _build_cli_parser()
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
        tolerance_from=args.tolerance_from,
    )
    if report.ok:
        sys.stdout.write("\n".join(_format_ok_lines(report, args.dir_a, args.dir_b)) + "\n")
        return 0
    sys.stderr.write("\n".join(_format_diff_lines(report)) + "\n")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
