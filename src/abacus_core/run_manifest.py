"""Integrity-checked persistence for reproducible experiment runs.

Two digests, because they answer different questions. ``manifest_hash`` is the
run's identity and changes only when an input changed (PR-19.7).
``document_hash`` covers every stored field, so editing the recorded NumPy
version or the timestamp is detected without either becoming part of identity.
"""
from __future__ import annotations

from collections.abc import Mapping
from datetime import datetime
import json
import math
from numbers import Real
import os
from pathlib import Path
import subprocess
import tempfile
from typing import NoReturn

from .experiment_contracts import (
    ContractViolation,
    ExperimentRun,
    _DIGEST_RE,
    _GIT_COMMIT_RE,
    _json_value,
)
from .seeding import SeedRecord
from .timing import _digest as _canonical_digest

__all__ = (
    "RunManifestError",
    "config_digest",
    "resolve_code_commit",
    "write_manifest",
    "read_manifest",
)

_MANIFEST_SCHEMA = "abacus-run-manifest-v1"
_MAX_SEED = 2**32 - 1
_TOP_FIELDS = ("schema", "run", "manifest_hash", "seed_record", "document_hash")
_RUN_FIELDS = (
    "run_id",
    "code_commit",
    "config_hash",
    "prereg_hash",
    "seed",
    "arm",
    "hyperparameters",
    "timestamp",
    "gpu_hours",
)
_SEED_RECORD_FIELDS = ("seed", "python_hash_seed", "python_version", "numpy_version")


class RunManifestError(ValueError):
    """Raised when a manifest cannot safely be written or read."""


def _document_digest(document: Mapping[str, object]) -> str:
    """Digest every stored field, including the ones run identity excludes.

    ``manifest_hash`` is deliberately insensitive to ``run_id``, ``timestamp``,
    ``gpu_hours`` and ``seed_record``: none of them is an input, and PR-19.7 binds
    the hash to inputs only. That leaves those fields, the recorded NumPy and
    Python versions among them, editable on disk with nothing to notice. This
    digest covers the whole document so the file is tamper-evident without
    widening run identity.
    """
    return _canonical_digest(
        {name: document[name] for name in _TOP_FIELDS if name != "document_hash"}
    )


def config_digest(config: Mapping[str, object]) -> str:
    """Hash normalized JSON configuration using the package canonical digest."""
    try:
        normalized = _json_value(dict(config), "config")
    except RecursionError as exc:
        raise ContractViolation("config must not contain recursive values") from exc
    if not isinstance(normalized, dict):
        raise ContractViolation("config must be a mapping")
    return _canonical_digest(normalized)


def resolve_code_commit(
    *, env: Mapping[str, str] | None = None, cwd: Path | None = None
) -> str:
    """Resolve a full commit from explicit environment metadata or local Git."""
    selected_env = os.environ if env is None else env
    if "ABACUS_CODE_COMMIT" in selected_env:
        commit = selected_env["ABACUS_CODE_COMMIT"]
    elif "GITHUB_SHA" in selected_env:
        commit = selected_env["GITHUB_SHA"]
    else:
        try:
            result = subprocess.run(
                ["git", "rev-parse", "HEAD"],
                cwd=cwd,
                env=dict(selected_env),
                capture_output=True,
                text=True,
                check=True,
                timeout=10,
            )
        except (OSError, subprocess.SubprocessError) as exc:
            raise RunManifestError(
                "Could not resolve the Git commit; set ABACUS_CODE_COMMIT explicitly."
            ) from exc
        if result.stdout is None:
            raise ContractViolation("git rev-parse HEAD returned no commit")
        commit = result.stdout.strip()

    if type(commit) is not str or _GIT_COMMIT_RE.fullmatch(commit) is None:
        raise ContractViolation(
            "code commit must be a full 40-character lowercase git hash"
        )
    return commit


def _fields(value: object, expected: tuple[str, ...], label: str) -> dict[str, object]:
    if not isinstance(value, dict):
        raise RunManifestError(f"{label} must be a JSON object")
    result: dict[str, object] = {}
    for key, item in value.items():
        if type(key) is not str:
            raise RunManifestError(f"{label} keys must be strings")
        result[key] = item
    if set(result) != set(expected):
        raise RunManifestError(f"{label} must contain exactly {expected}")
    return result


def _string(value: object, label: str) -> str:
    if type(value) is not str:
        raise RunManifestError(f"{label} must be a string")
    return value


def _seed(value: object, label: str) -> int:
    if type(value) is not int or not 0 <= value <= _MAX_SEED:
        raise RunManifestError(f"{label} must be an exact int in range 0..{_MAX_SEED}")
    return value


def _gpu_hours(value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise RunManifestError("gpu_hours must be a finite nonnegative number")
    try:
        hours = float(value)
    except (OverflowError, ValueError) as exc:
        raise RunManifestError("gpu_hours must be a finite nonnegative number") from exc
    if not math.isfinite(hours) or hours < 0:
        raise RunManifestError("gpu_hours must be a finite nonnegative number")
    return hours


def _seed_record(value: object, expected_seed: int) -> dict[str, object] | None:
    if value is None:
        return None
    record: object = value.to_dict() if isinstance(value, SeedRecord) else value
    fields = _fields(record, _SEED_RECORD_FIELDS, "seed_record")
    seed = _seed(fields["seed"], "seed_record.seed")
    if seed != expected_seed:
        raise RunManifestError("seed_record.seed must match run.seed")
    hash_seed = fields["python_hash_seed"]
    if hash_seed is not None and type(hash_seed) is not str:
        raise RunManifestError("seed_record.python_hash_seed must be a string or null")
    return {
        "seed": seed,
        "python_hash_seed": hash_seed,
        "python_version": _string(fields["python_version"], "seed_record.python_version"),
        "numpy_version": _string(fields["numpy_version"], "seed_record.numpy_version"),
    }


def _manifest_run(run: ExperimentRun) -> tuple[dict[str, object], str]:
    if type(run.run_id) is not str or type(run.arm) is not str:
        raise RunManifestError("run_id and arm must be strings")
    if type(run.code_commit) is not str or _GIT_COMMIT_RE.fullmatch(run.code_commit) is None:
        raise RunManifestError("code_commit must be a full lowercase git hash")
    for name, value in (("config_hash", run.config_hash), ("prereg_hash", run.prereg_hash)):
        if type(value) is not str or _DIGEST_RE.fullmatch(value) is None:
            raise RunManifestError(f"{name} must be a lowercase SHA-256 digest")
    seed = _seed(run.seed, "seed")
    if not isinstance(run.timestamp, datetime):
        raise RunManifestError("timestamp must be a datetime")
    gpu_hours = _gpu_hours(run.gpu_hours)
    try:
        normalized = _json_value(dict(run.hyperparameters), "hyperparameters")
        if not isinstance(normalized, dict):
            raise RunManifestError("hyperparameters must be an object")
        normalized_run = ExperimentRun(
            run_id=run.run_id,
            code_commit=run.code_commit,
            config_hash=run.config_hash,
            prereg_hash=run.prereg_hash,
            seed=seed,
            hyperparameters=normalized,
            arm=run.arm,
            timestamp=run.timestamp,
            gpu_hours=gpu_hours,
        )
        digest = normalized_run.manifest_hash
        timestamp = run.timestamp.isoformat()
    except (ContractViolation, TypeError, ValueError, OverflowError, RecursionError) as exc:
        raise RunManifestError(f"Invalid run values: {exc}") from exc
    return (
        {
            "run_id": run.run_id,
            "code_commit": run.code_commit,
            "config_hash": run.config_hash,
            "prereg_hash": run.prereg_hash,
            "seed": seed,
            "arm": run.arm,
            "hyperparameters": normalized,
            "timestamp": timestamp,
            "gpu_hours": gpu_hours,
        },
        digest,
    )


def write_manifest(
    run: ExperimentRun, path: Path, *, seed_record: SeedRecord | None = None
) -> str:
    """Write a versioned manifest by durable atomic replacement; return its identity digest.

    The payload is flushed and fsynced before ``os.replace``, so a reader sees
    either the previous file or this complete one, never a truncated write.
    """
    if not isinstance(run, ExperimentRun):
        raise RunManifestError("run must be an ExperimentRun")
    if seed_record is not None and not isinstance(seed_record, SeedRecord):
        raise RunManifestError("seed_record must be a SeedRecord or None")
    run_fields, digest = _manifest_run(run)
    record = _seed_record(seed_record, run.seed)
    document: dict[str, object] = {
        "schema": _MANIFEST_SCHEMA,
        "run": run_fields,
        "manifest_hash": digest,
        "seed_record": record,
    }
    try:
        document["document_hash"] = _document_digest(document)
        contents = (
            json.dumps(
                document,
                sort_keys=True,
                separators=(",", ":"),
                ensure_ascii=True,
                allow_nan=False,
            )
            + "\n"
        ).encode("utf-8")
    except (TypeError, ValueError, OverflowError) as exc:
        raise RunManifestError(f"Could not serialize manifest for {path}: {exc}") from exc

    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            prefix=f".{path.name}.",
            suffix=".tmp",
            dir=path.parent,
            delete=False,
        ) as temporary:
            temporary_path = Path(temporary.name)
            temporary.write(contents)
            temporary.flush()
            os.fsync(temporary.fileno())
        os.replace(temporary_path, path)
    except OSError as exc:
        if temporary_path is not None:
            try:
                temporary_path.unlink(missing_ok=True)
            except OSError:
                pass
        raise RunManifestError(f"Could not write manifest {path}: {exc}") from exc
    return digest


def _reject_constant(value: str) -> NoReturn:
    raise ValueError(f"non-standard JSON number {value}")


def _unique_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key {key!r}")
        result[key] = value
    return result


def _decode_manifest(value: object) -> ExperimentRun:
    document = _fields(value, _TOP_FIELDS, "manifest")
    if document["schema"] != _MANIFEST_SCHEMA:
        raise RunManifestError("unsupported manifest schema")
    stored_document_hash = _string(document["document_hash"], "document_hash")
    try:
        recomputed = _document_digest(document)
    except (TypeError, ValueError, OverflowError) as exc:
        raise RunManifestError(f"document hash could not be recomputed: {exc}") from exc
    if _DIGEST_RE.fullmatch(stored_document_hash) is None or stored_document_hash != recomputed:
        raise RunManifestError("stored document hash does not match the stored fields")
    run_fields = _fields(document["run"], _RUN_FIELDS, "run")
    run_id = _string(run_fields["run_id"], "run.run_id")
    code_commit = _string(run_fields["code_commit"], "run.code_commit")
    config_hash = _string(run_fields["config_hash"], "run.config_hash")
    prereg_hash = _string(run_fields["prereg_hash"], "run.prereg_hash")
    arm = _string(run_fields["arm"], "run.arm")
    seed = _seed(run_fields["seed"], "run.seed")
    timestamp_text = _string(run_fields["timestamp"], "run.timestamp")
    try:
        timestamp = datetime.fromisoformat(timestamp_text)
    except (TypeError, ValueError, OverflowError) as exc:
        raise RunManifestError("run.timestamp must be an ISO datetime") from exc
    gpu_hours = _gpu_hours(run_fields["gpu_hours"])
    hyperparameters = _json_value(run_fields["hyperparameters"], "hyperparameters")
    if not isinstance(hyperparameters, dict):
        raise RunManifestError("run.hyperparameters must be an object")
    try:
        run = ExperimentRun(
            run_id=run_id,
            code_commit=code_commit,
            config_hash=config_hash,
            prereg_hash=prereg_hash,
            seed=seed,
            hyperparameters=hyperparameters,
            arm=arm,
            timestamp=timestamp,
            gpu_hours=gpu_hours,
        )
    except (TypeError, ValueError, OverflowError) as exc:
        raise RunManifestError(f"Invalid run values: {exc}") from exc

    stored_hash = _string(document["manifest_hash"], "manifest_hash")
    if _DIGEST_RE.fullmatch(stored_hash) is None or stored_hash != run.manifest_hash:
        raise RunManifestError("stored manifest hash does not match run identity")
    _seed_record(document["seed_record"], run.seed)
    return run


def read_manifest(path: Path) -> ExperimentRun:
    """Read a manifest, verifying both its document digest and its run identity."""
    try:
        contents = path.read_bytes()
    except OSError as exc:
        raise RunManifestError(f"Could not read manifest {path}: {exc}") from exc
    try:
        text = contents.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise RunManifestError(f"Manifest {path} is not UTF-8: {exc}") from exc
    try:
        document: object = json.loads(
            text,
            object_pairs_hook=_unique_object,
            parse_constant=_reject_constant,
        )
    except (TypeError, ValueError, RecursionError) as exc:
        raise RunManifestError(f"Invalid JSON in manifest {path}: {exc}") from exc
    try:
        return _decode_manifest(document)
    except RunManifestError as exc:
        raise RunManifestError(f"Invalid manifest {path}: {exc}") from exc
    except (TypeError, ValueError, OverflowError, RecursionError) as exc:
        raise RunManifestError(f"Invalid manifest {path}: {exc}") from exc
