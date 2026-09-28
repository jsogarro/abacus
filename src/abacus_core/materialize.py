"""Offline publication and verification of the provisional DM1 masters."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
from typing import Final, cast

import numpy as np
import pandas as pd
import pydantic

from . import derived
from .cache import Snapshot, SnapshotAbsent, SnapshotError, SnapshotExpectations, SnapshotStore
from .contracts import AcquisitionRequestV1
from .delivery import FilePayload, RESOURCE_PATHS
from .series import (
    SeriesContract, SeriesRegistry, canonical_config_digest, is_source_preview_schema,
    load_series_config, selected_series,
)
from .source_resources import SourceResourceSet
from .types import JSONValue, decode_json

__all__ = [
    "MaterializationError",
    "MaterializationResult",
    "materialize",
    "load_published_features",
    "materialization_report",
]

_POLICY_PATH = Path("config/feature_policy.json")
_POLICY_KEYS: Final[frozenset[str]] = frozenset({
    "schema_id", "status", "training_approved", "purpose", "requested_start",
    "requested_end", "origin_start", "origin_end", "origin_cadence",
    "origin_timezone", "feature_policy",
})
_FEATURE_KEYS: Final[frozenset[str]] = frozenset({"schema_id", "policy_id", "series"})
_FEATURE_SERIES_KEYS: Final[frozenset[str]] = frozenset({
    "series", "units", "adjustment", "native_cadence", "period_policy",
    "period_selection", "aggregation_mode", "include_level", "include_mom",
    "include_yoy",
})
_SOURCE_PREVIEW_FEATURE_SERIES_KEYS: Final[frozenset[str]] = _FEATURE_SERIES_KEYS | {
    "cross_month_week",
}
_EXPECTED_POLICY = {
    "schema_id": "abacus-dm1-policy-v1",
    "status": "provisional",
    "training_approved": False,
    "purpose": "model_v1",
    "requested_start": "1990-01-01",
    "requested_end": "2024-12-31",
    "origin_start": "1990-01-31T00:00:00Z",
    "origin_end": "2024-12-31T00:00:00Z",
    "origin_cadence": "ME",
    "origin_timezone": "UTC",
}
_EXPECTED_CHANNELS = {
    "CPIAUCSL": (True, True, True),
    "UNRATE": (True, False, False),
}
_SOURCE_PREVIEW_SCHEMA = "abacus-source-preview-policy-v1"
_SOURCE_PREVIEW_POLICY_ID = "source-preview-v5-monthly-native-level-v1"
_SOURCE_PREVIEW_POLICY_KEYS: Final[frozenset[str]] = frozenset({
    "schema_id", "status", "training_approved", "inference_approved", "purpose",
    "requested_start", "requested_end", "grid_start", "grid_end", "grid_cadence",
    "grid_timezone", "feature_policy",
})
_EXPECTED_SOURCE_PREVIEW_POLICY = {
    "schema_id": _SOURCE_PREVIEW_SCHEMA,
    "status": "provisional",
    "training_approved": False,
    "inference_approved": False,
    "purpose": "source_preview",
    "requested_start": "1990-01-01",
    "requested_end": "2025-12-31",
    "grid_start": "1990-01-31T00:00:00Z",
    "grid_end": "2025-12-31T00:00:00Z",
    "grid_cadence": "ME",
    "grid_timezone": "UTC",
}
_REQUEST_REALTIME = ("1776-07-04", "9999-12-31")
_SOURCE_DIGEST_DOMAIN = b"abacus-core/source-v1\0"
_BINDING_DIGEST_DOMAIN = b"abacus-dm1/identity-v1\0"


class MaterializationError(ValueError):
    """The explicit offline publication contract was not satisfied."""


def _read_json(path: Path) -> dict[str, JSONValue]:
    if path.is_symlink() or not path.is_file():
        raise MaterializationError("JSON policy is not a regular file.")
    try:
        value = decode_json(path.read_bytes())
    except (OSError, ValueError):
        raise MaterializationError("JSON policy is unreadable or invalid.") from None
    if not isinstance(value, dict):
        raise MaterializationError("JSON policy must be an object.")
    return value


def _canonical(value: object) -> bytes:
    try:
        return json.dumps(
            value, ensure_ascii=True, sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode("utf-8")
    except (TypeError, ValueError, OverflowError):
        raise MaterializationError("Identity input is not finite JSON.") from None


def _sha256(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _framed_digest(domain: bytes, parts: list[bytes]) -> str:
    digest = hashlib.sha256(domain)
    for part in parts:
        digest.update(len(part).to_bytes(8, "big"))
        digest.update(part)
    return digest.hexdigest()


def _safe_path(value: str | os.PathLike[str], label: str, *, existing: bool) -> Path:
    path = Path(value)
    if not path.is_absolute() or ".." in path.parts or "\x00" in str(path):
        raise MaterializationError(f"{label} must be an absolute, safe path.")
    current = Path(path.anchor)
    for component in path.parts[1:]:
        current /= component
        if current.is_symlink():
            raise MaterializationError(f"{label} cannot contain symlinks.")
    if existing and (not path.exists() or not path.is_dir()):
        raise MaterializationError(f"{label} must be an existing directory.")
    if not existing and path.exists() and not path.is_dir():
        raise MaterializationError(f"{label} must be a directory.")
    parent = path if path.exists() else path.parent
    if not parent.exists() or not parent.is_dir():
        raise MaterializationError(f"{label} parent is unavailable.")
    return path


def _inside(path: Path, parent: Path) -> bool:
    return path == parent or parent in path.parents


def _validate_roots(project_root: str | os.PathLike[str], data_root: str | os.PathLike[str] | None,
                    output_root: str | os.PathLike[str] | None) -> tuple[Path, Path, Path]:
    project = _safe_path(project_root, "project_root", existing=True)
    data = _safe_path(
        project / "data" if data_root is None else data_root, "data_root", existing=True
    )
    output = _safe_path(
        data / "derived" if output_root is None else output_root, "output_root", existing=False
    )
    source_dirs = tuple(project / name for name in ("src", "config", "resources", "research", "notebook", "tests"))
    if any(_inside(data, source) for source in source_dirs):
        raise MaterializationError("data_root overlaps project source files.")
    if any(_inside(output, source) for source in source_dirs):
        raise MaterializationError("output_root overlaps project source files.")
    if output == data:
        raise MaterializationError("output_root cannot replace data_root.")
    if _inside(output, data / "alfred") or _inside(output, data / "_raw"):
        raise MaterializationError("output_root overlaps source snapshot files.")
    if output == project or _inside(project, output):
        raise MaterializationError("output_root overlaps project_root.")
    return project, data, output


def _regular_bytes(path: Path, label: str) -> bytes:
    if path.is_symlink() or not path.is_file():
        raise MaterializationError(f"{label} is not a regular file.")
    try:
        return path.read_bytes()
    except OSError:
        raise MaterializationError(f"{label} is unreadable.") from None


def _package_root(project_root: Path) -> Path:
    package_file = Path(derived.__file__)
    if package_file.is_symlink():
        raise MaterializationError("Loaded Abacus package uses a symlinked module.")
    package = package_file.parent
    expected = project_root / "src" / "abacus_core"
    if package != expected or not package_file.is_file():
        raise MaterializationError("Loaded Abacus package does not match project_root.")
    return package


def _source_digest(package: Path) -> str:
    files = sorted(package.glob("*.py"), key=lambda path: path.name)
    if not files or any(path.is_symlink() or not path.is_file() for path in files):
        raise MaterializationError("Abacus source files are incomplete or unsafe.")
    parts: list[bytes] = []
    for path in files:
        parts.extend((path.name.encode("utf-8"), _regular_bytes(path, "Abacus source")))
    return _framed_digest(_SOURCE_DIGEST_DOMAIN, parts)


def _environment_digest() -> str:
    runtime = {
        "python": ".".join(str(item) for item in sys.version_info[:3]),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "pydantic": pydantic.__version__,
    }
    return _sha256(_canonical(runtime))


def _timestamp(value: str | None) -> str:
    if value is None:
        return datetime.now(timezone.utc).isoformat(timespec="microseconds").replace("+00:00", "Z")
    if type(value) is not str:
        raise MaterializationError("generated_at_utc must be a UTC timestamp.")
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        raise MaterializationError("generated_at_utc must be a UTC timestamp.") from None
    if parsed.tzinfo is None or parsed.utcoffset() != timezone.utc.utcoffset(parsed):
        raise MaterializationError("generated_at_utc must be a UTC timestamp.")
    return parsed.isoformat(timespec="microseconds").replace("+00:00", "Z")


def _source_preview_policy(
    payload: dict[str, JSONValue], registry: SeriesRegistry, contract: SeriesContract,
    config_digest: str,
) -> tuple[dict[str, JSONValue], derived.FeaturePolicyV1, tuple[str, ...]]:
    if set(payload) != _SOURCE_PREVIEW_POLICY_KEYS:
        raise MaterializationError("Source preview policy envelope has unknown or missing keys.")
    for key, expected in _EXPECTED_SOURCE_PREVIEW_POLICY.items():
        if type(payload.get(key)) is not type(expected) or payload.get(key) != expected:
            raise MaterializationError("Source preview policy envelope has an unsupported value.")
    source_request = contract.get("source_request")
    if not is_source_preview_schema(contract.get("schema")) or not isinstance(source_request, dict):
        raise MaterializationError("Source preview policy requires the source-preview request.")
    if (
        source_request.get("purpose") != "model_v1"
        or source_request.get("observation_start") != payload["requested_start"]
        or source_request.get("observation_end") != payload["requested_end"]
        or source_request.get("realtime_start") != _REQUEST_REALTIME[0]
        or source_request.get("realtime_end") != _REQUEST_REALTIME[1]
    ):
        raise MaterializationError("Source preview request does not match the source contract.")
    feature_payload = payload.get("feature_policy")
    if not isinstance(feature_payload, dict) or set(feature_payload) != _FEATURE_KEYS:
        raise MaterializationError("Source preview feature policy is incomplete.")
    if feature_payload.get("policy_id") != _SOURCE_PREVIEW_POLICY_ID:
        raise MaterializationError("Source preview feature policy identity is unsupported.")
    series_payload = feature_payload.get("series")
    if type(series_payload) is not list or not series_payload:
        raise MaterializationError("Source preview feature policy series must be a nonempty list.")
    for raw_item in series_payload:
        if not isinstance(raw_item, dict) or set(raw_item) != _SOURCE_PREVIEW_FEATURE_SERIES_KEYS:
            raise MaterializationError("Source preview series metadata is not explicit.")
    try:
        validated_feature: dict[str, object] = dict(feature_payload)
        validated_feature["series"] = tuple(series_payload)
        policy = derived.FeaturePolicyV1.model_validate(validated_feature)
    except (TypeError, ValueError):
        raise MaterializationError("Source preview feature policy is invalid.") from None
    selected = selected_series(registry, contract, "model_v1")
    if tuple(item.series for item in policy.series) != tuple(row["id"] for row in selected):
        raise MaterializationError("Source preview channels do not match selection order.")
    for item, declaration in zip(policy.series, selected, strict=True):
        aggregation = declaration["aggregation"]
        if (
            item.units != declaration["units"]
            or item.adjustment != declaration["seasonal_adjustment"]
            or item.native_cadence != declaration["native_cadence"]
            or item.period_policy != declaration["period_policy"]
            or item.aggregation_mode != aggregation["mode"]
            or item.cross_month_week != aggregation["cross_month_week"]
            or item.period_selection not in ("origin_month", "latest_available")
            or (item.include_level, item.include_mom, item.include_yoy) != (True, False, False)
        ):
            raise MaterializationError("Source preview policy must use registry-matched native levels only.")
    if config_digest != canonical_config_digest(registry, contract):
        raise MaterializationError("Configuration changed while loading source preview policy.")
    try:
        start = pd.Timestamp(cast(str, payload["grid_start"]))
        end = pd.Timestamp(cast(str, payload["grid_end"]))
        origins = tuple(item.strftime("%Y-%m-%d") for item in pd.date_range(start=start, end=end, freq="ME"))
    except (TypeError, ValueError, OverflowError):
        raise MaterializationError("Source preview monthly grid is invalid.") from None
    if len(origins) != 432 or origins[0] != "1990-01-31" or origins[-1] != "2025-12-31":
        raise MaterializationError("Source preview grid is not the explicit 432-month grid.")
    if payload["grid_start"] != origins[0] + "T00:00:00Z" or payload["grid_end"] != origins[-1] + "T00:00:00Z":
        raise MaterializationError("Source preview grid bounds do not match its grid.")
    return payload, policy, origins


def _strict_policy(project_root: Path, registry: SeriesRegistry, contract: SeriesContract,
                   config_digest: str) -> tuple[dict[str, JSONValue], derived.FeaturePolicyV1, tuple[str, ...]]:
    payload = _read_json(project_root / _POLICY_PATH)
    if payload.get("schema_id") == _SOURCE_PREVIEW_SCHEMA:
        return _source_preview_policy(payload, registry, contract, config_digest)
    if set(payload) != _POLICY_KEYS:
        raise MaterializationError("Feature policy envelope has unknown or missing keys.")
    for key, expected in _EXPECTED_POLICY.items():
        if type(payload.get(key)) is not type(expected) or payload.get(key) != expected:
            raise MaterializationError("Feature policy envelope has an unsupported value.")
    feature_payload = payload.get("feature_policy")
    if not isinstance(feature_payload, dict) or set(feature_payload) != _FEATURE_KEYS:
        raise MaterializationError("Feature policy is incomplete.")
    series_payload = feature_payload.get("series")
    if type(series_payload) is not list or not series_payload:
        raise MaterializationError("Feature policy series must be a nonempty list.")
    for raw_item in series_payload:
        if not isinstance(raw_item, dict) or set(raw_item) != _FEATURE_SERIES_KEYS:
            raise MaterializationError("Feature policy series metadata is not explicit.")
    try:
        validated_feature: dict[str, object] = dict(feature_payload)
        validated_feature["series"] = tuple(series_payload)
        policy = derived.FeaturePolicyV1.model_validate(validated_feature)
    except (TypeError, ValueError):
        raise MaterializationError("Feature policy does not satisfy the feature contract.") from None
    selected = selected_series(registry, contract, "model_v1")
    if tuple(item.series for item in policy.series) != tuple(row["id"] for row in selected):
        raise MaterializationError("Feature policy does not match model_v1 selection order.")
    for item, declaration in zip(policy.series, selected, strict=True):
        aggregation = declaration["aggregation"]
        if (
            item.units != declaration["units"]
            or item.adjustment != declaration["seasonal_adjustment"]
            or item.native_cadence != declaration["native_cadence"]
            or item.period_policy != declaration["period_policy"]
            or item.aggregation_mode != aggregation["mode"]
            or item.cross_month_week != "not_applicable"
            or item.period_selection != "latest_available"
        ):
            raise MaterializationError("Feature policy metadata disagrees with the selected registry.")
        channels = (item.include_level, item.include_mom, item.include_yoy)
        if channels != _EXPECTED_CHANNELS.get(item.series):
            raise MaterializationError("Feature policy channels are not the model_v1 envelope.")
    if config_digest != canonical_config_digest(registry, contract):
        raise MaterializationError("Configuration changed while loading policy.")
    try:
        start = pd.Timestamp(cast(str, payload["requested_start"]))
        end = pd.Timestamp(cast(str, payload["requested_end"]))
        origins = tuple(
            item.strftime("%Y-%m-%d")
            for item in pd.date_range(start=start, end=end, freq="ME")
        )
    except (TypeError, ValueError, OverflowError):
        raise MaterializationError("Feature policy origin grid is invalid.") from None
    if len(origins) != 420 or origins[0] != "1990-01-31" or origins[-1] != "2024-12-31":
        raise MaterializationError("Feature policy origin grid is not the explicit 420-month grid.")
    expected_start = origins[0] + "T00:00:00Z"
    expected_end = origins[-1] + "T00:00:00Z"
    if payload["origin_start"] != expected_start or payload["origin_end"] != expected_end:
        raise MaterializationError("Feature policy origin bounds do not match its grid.")
    return payload, policy, origins


def _resources(project_root: Path) -> tuple[SourceResourceSet, dict[str, str], dict[str, JSONValue], dict[str, JSONValue]]:
    files = tuple(
        FilePayload(path, _regular_bytes(project_root / path, "Source resource"))
        for path in RESOURCE_PATHS
    )
    resources = SourceResourceSet.from_files(files)
    table = resources.file_table()
    try:
        evidence = {
            "combined": table["resources/evidence/combined.excerpt.md"].decode("utf-8"),
            "companion": table["resources/evidence/companion.excerpt.md"].decode("utf-8"),
        }
    except (KeyError, UnicodeError):
        raise MaterializationError("Source evidence resources are invalid.") from None
    registry_resource = cast(dict[str, JSONValue], decode_json(table["config/alfred_series.json"]))
    contract_resource = cast(dict[str, JSONValue], decode_json(table["config/macro_data_contract.json"]))
    return resources, evidence, registry_resource, contract_resource


def _source_snapshot(project_root: Path, data_root: Path, observation_start: str,
                     observation_end: str, *, replay: Snapshot | None = None,
                     ) -> tuple[SnapshotExpectations, Snapshot, derived.SourceSnapshotV1, str]:
    resources, evidence, registry_resource, contract_resource = _resources(project_root)
    try:
        registry, contract = load_series_config(project_root, evidence_documents=evidence)
    except (TypeError, ValueError):
        raise MaterializationError("Series configuration is invalid.") from None
    config_digest = canonical_config_digest(registry, contract)
    if config_digest != canonical_config_digest(registry_resource, contract_resource):
        raise MaterializationError("Configuration resource bytes changed while loading.")
    request = AcquisitionRequestV1({
        "purpose": "model_v1",
        "series_ids": contract["selection"]["model_v1"],
        "observation_start": observation_start,
        "observation_end": observation_end,
        "realtime_start": _REQUEST_REALTIME[0],
        "realtime_end": _REQUEST_REALTIME[1],
    })
    expectations = SnapshotExpectations(
        request=request,
        registry=registry,
        contract=contract,
        evidence_documents=evidence,
        resource_sha256=resources.resource_sha256,
    )
    if replay is None:
        located = SnapshotStore(data_root).read("model_v1", expectations=expectations)
        if isinstance(located, SnapshotAbsent):
            raise MaterializationError("Selected model_v1 source snapshot is absent.")
        replay = located
    else:
        # A caller-supplied snapshot was already replayed and verified by the
        # store; only its binding to this configuration and request is rechecked.
        manifest = replay.manifest
        if manifest.request.to_json() != request.to_json() or (
            manifest.config_sha256, manifest.resource_sha256
        ) != (expectations.config_sha256, expectations.resource_sha256):
            raise MaterializationError("Supplied snapshot does not match the configured request.")
    declarations = expectations.declarations
    metadata = tuple(
        derived.SourceSeriesV1(
            series=row["id"], units=row["units"], adjustment=row["seasonal_adjustment"]
        )
        for row in declarations
    )
    events = replay.events_with_state()
    events.attrs.clear()
    source = derived.SourceSnapshotV1(
        source="ALFRED",
        snapshot_id=replay.snapshot_id,
        series=metadata,
        # Materialize the state sidecar once.  The explicit state column keeps
        # every withdrawal while avoiding a repeated deep-copy of the sidecar
        # during per-origin feature selection.
        events=events,
    )
    return expectations, replay, source, config_digest


@dataclass(frozen=True, slots=True)
class _Context:
    project_root: Path
    data_root: Path
    output_root: Path
    policy_envelope: dict[str, JSONValue]
    policy: derived.FeaturePolicyV1
    origins: tuple[str, ...]
    registry: SeriesRegistry
    contract: SeriesContract
    expectations: SnapshotExpectations
    replay: Snapshot
    source: derived.SourceSnapshotV1
    config_digest: str
    binding_config_digest: str
    code_digest: str
    environment_digest: str


@dataclass(frozen=True, slots=True)
class _Inputs:
    """Everything a materialization depends on except the replayed snapshot."""

    project: Path
    data: Path
    output: Path
    code_digest: str
    resources: SourceResourceSet
    evidence: dict[str, str]
    registry: SeriesRegistry
    contract: SeriesContract
    config_digest: str
    envelope: dict[str, JSONValue]
    policy: derived.FeaturePolicyV1
    origins: tuple[str, ...]
    binding: str


def _inputs(project_root: str | os.PathLike[str], data_root: str | os.PathLike[str] | None,
            output_root: str | os.PathLike[str] | None) -> _Inputs:
    project, data, output = _validate_roots(project_root, data_root, output_root)
    package = _package_root(project)
    code_digest = _source_digest(package)
    if _IMPORTED_CODE_DIGEST is not None and code_digest != _IMPORTED_CODE_DIGEST:
        raise MaterializationError("Loaded Abacus source changed; restart before materializing.")
    resources, evidence, registry_resource, contract_resource = _resources(project)
    try:
        registry, contract = load_series_config(project, evidence_documents=evidence)
    except (TypeError, ValueError):
        raise MaterializationError("Series configuration is invalid.") from None
    config_digest = canonical_config_digest(registry, contract)
    if config_digest != canonical_config_digest(registry_resource, contract_resource):
        raise MaterializationError("Configuration resource bytes changed while loading.")
    envelope, policy, origins = _strict_policy(project, registry, contract, config_digest)
    if output_root is None and envelope.get("schema_id") == _SOURCE_PREVIEW_SCHEMA:
        output = _safe_path(data / "derived-v5", "output_root", existing=False)
    if envelope.get("schema_id") == _SOURCE_PREVIEW_SCHEMA and output == data / "derived":
        raise MaterializationError("Source preview publication cannot replace legacy derived artifacts.")
    binding = _framed_digest(
        _BINDING_DIGEST_DOMAIN,
        [config_digest.encode("ascii"), _canonical(envelope)],
    )
    return _Inputs(project, data, output, code_digest, resources, evidence, registry, contract,
                   config_digest, envelope, policy, origins, binding)


def _context(project_root: str | os.PathLike[str], data_root: str | os.PathLike[str] | None,
             output_root: str | os.PathLike[str] | None, *, replay: Snapshot | None = None) -> _Context:
    inputs = _inputs(project_root, data_root, output_root)
    expectations, verified_replay, source, verified_config_digest = _source_snapshot(
        inputs.project, inputs.data, cast(str, inputs.envelope["requested_start"]),
        cast(str, inputs.envelope["requested_end"]), replay=replay,
    )
    if verified_config_digest != inputs.config_digest or expectations.resource_sha256 != inputs.resources.resource_sha256:
        raise MaterializationError("Source inputs changed while loading.")
    return _Context(
        inputs.project, inputs.data, inputs.output, inputs.envelope, inputs.policy, inputs.origins,
        inputs.registry, inputs.contract, expectations, verified_replay, source, inputs.config_digest,
        inputs.binding, inputs.code_digest, _environment_digest(),
    )


def _recheck(context: _Context) -> None:
    """Confirm nothing the context depends on changed, without replaying the snapshot.

    Code, configuration, policy and environment are re-digested; the selected
    snapshot's bytes are re-verified against the commitments the original
    replay already validated, so its identities cannot have changed unless the
    bytes did.
    """
    inputs = _inputs(context.project_root, context.data_root, context.output_root)
    try:
        verified = SnapshotStore(inputs.data).verify_bytes("model_v1")
    except SnapshotError:
        raise MaterializationError("Source, policy, code, or runtime inputs changed; retry.") from None
    if isinstance(verified, SnapshotAbsent):
        raise MaterializationError("Selected model_v1 source snapshot is absent.")
    # verify_bytes proves the data files match the on-disk manifest's commitments;
    # requiring that manifest to equal the replayed one proves the bytes are the
    # bytes that were replayed, so the identity digests it states cannot be new
    # claims about different content.
    if (
        verified.to_dict() != context.replay.manifest.to_dict()
        or verified.acquisition_artifact_sha256 != context.replay.snapshot_id
        or verified.economic_content_sha256 != context.replay.economic_content_sha256
        or (verified.config_sha256, verified.resource_sha256)
        != (context.expectations.config_sha256, context.expectations.resource_sha256)
        or inputs.resources.resource_sha256 != context.expectations.resource_sha256
        or inputs.config_digest != context.config_digest
        or inputs.binding != context.binding_config_digest
        or inputs.code_digest != context.code_digest
        or _environment_digest() != context.environment_digest
        or inputs.policy.model_dump(mode="json") != context.policy.model_dump(mode="json")
        or inputs.origins != context.origins
    ):
        raise MaterializationError("Source, policy, code, or runtime inputs changed; retry.")


def _identities(context: _Context) -> tuple[derived.MasterDerivationIdentityV1, derived.MasterDerivationIdentityV1]:
    event_identity = derived.make_derivation_identity(
        (context.source,), config_sha256=context.binding_config_digest,
        code_sha256=context.code_digest, environment_sha256=context.environment_digest,
        dataset="master_events",
    )
    feature_identity = derived.make_derivation_identity(
        (context.source,), context.policy, config_sha256=context.binding_config_digest,
        code_sha256=context.code_digest, environment_sha256=context.environment_digest,
        dataset="master_features",
    )
    return event_identity, feature_identity


def _paths(root: Path, policy: derived.FeaturePolicyV1) -> tuple[Path, Path, Path, Path]:
    return (
        root / "master_events.csv",
        root / "master_events.manifest.json",
        root / derived.feature_csv_name(policy),
        root / derived.feature_manifest_name(policy),
    )


def _existing(root: Path, policy: derived.FeaturePolicyV1) -> str:
    if root.is_symlink():
        raise MaterializationError("Existing output root is unsafe.")
    if not root.exists():
        return "absent"
    if not root.is_dir():
        raise MaterializationError("Existing output root is unsafe.")
    targets = _paths(root, policy)
    target_set = set(targets)
    try:
        entries = tuple(root.iterdir())
    except OSError:
        raise MaterializationError("Existing output root is unreadable.") from None
    if any(entry not in target_set for entry in entries):
        raise MaterializationError("Existing output root is partial or conflicting.")
    present = []
    for path in targets:
        if path.is_symlink():
            raise MaterializationError("Existing output artifact is a symlink.")
        present.append(path.exists())
    if all(present):
        return "complete"
    if any(present) or entries:
        raise MaterializationError("Existing output root is partial or conflicting.")
    raise MaterializationError("Existing output root is empty; refusing partial publication.")


@dataclass(frozen=True, slots=True)
class MaterializationResult:
    """Detached artifacts and their publication location for preview/reporting."""

    output_root: Path
    events: derived.MasterArtifact
    features: derived.MasterArtifact
    reused: bool = False

    @property
    def event_paths(self) -> tuple[Path, Path]:
        return (self.output_root / self.events.csv_name, self.output_root / self.events.manifest_name)

    @property
    def feature_paths(self) -> tuple[Path, Path]:
        return (self.output_root / self.features.csv_name, self.output_root / self.features.manifest_name)


def _assert_pipeline(
    context: _Context, events_frame: pd.DataFrame, loaded: derived.VerifiedMasterFeatures
) -> None:
    try:
        pd.testing.assert_frame_equal(
            events_frame, derived.derive_master_events((context.source,)),
            check_exact=True, check_dtype=True,
        )
    except (AssertionError, TypeError, ValueError):
        raise derived.PipelineEqualityError("Master events differ from direct pipeline derivation.") from None
    derived.assert_features_pipeline_equal(loaded, (context.source,), context.origins, context.policy)


def _require_real_publication(*manifests: derived.MasterManifestV1) -> None:
    if any(
        manifest.fixture
        or manifest.development_status != "provisional_development"
        or manifest.training_approved
        for manifest in manifests
    ):
        raise MaterializationError(
            "Published masters must be nonfixture provisional development artifacts "
            "with training approval disabled."
        )


def _load_pair(
    context: _Context, *, verify_pipeline: bool = False
) -> tuple[derived.MasterArtifact, derived.MasterArtifact]:
    event_identity, feature_identity = _identities(context)
    event_csv, event_manifest, feature_csv, feature_manifest = _paths(context.output_root, context.policy)
    events = derived.load_master_events(event_csv, event_manifest, expected_identity=event_identity)
    features = derived.load_master_features(
        feature_csv, feature_manifest, policy=context.policy, expected_identity=feature_identity,
    )
    _require_real_publication(events.manifest, features.manifest)
    if verify_pipeline:
        _assert_pipeline(context, events.frame, features)
    event_artifact = derived.MasterArtifact(
        dataset="master_events", csv_name=events.csv_name, manifest_name=events.manifest_name,
        csv_bytes=events.csv_bytes, manifest_bytes=events.manifest_bytes, manifest=events.manifest,
        _frame=events.frame,
    )
    feature_csv_bytes = _regular_bytes(feature_csv, "Published master CSV")
    feature_manifest_bytes = _regular_bytes(feature_manifest, "Published master manifest")
    feature_artifact = derived.MasterArtifact(
        dataset="master_features", csv_name=feature_csv.name, manifest_name=feature_manifest.name,
        csv_bytes=feature_csv_bytes, manifest_bytes=feature_manifest_bytes,
        manifest=features.manifest, _frame=features.frame,
    )
    return event_artifact, feature_artifact


def _write_stage(stage: Path, events: derived.MasterArtifact, features: derived.MasterArtifact) -> None:
    for artifact in (events, features):
        (stage / artifact.csv_name).write_bytes(artifact.csv_bytes)
        (stage / artifact.manifest_name).write_bytes(artifact.manifest_bytes)


def materialize(project_root: str | os.PathLike[str], data_root: str | os.PathLike[str] | None = None,
                output_root: str | os.PathLike[str] | None = None,
                generated_at_utc: str | None = None) -> MaterializationResult:
    """Build and publish both provisional masters without acquisition."""
    context = _context(project_root, data_root, output_root)
    state = _existing(context.output_root, context.policy)
    if state == "complete":
        try:
            events, features = _load_pair(context, verify_pipeline=True)
        except derived.DerivedIdentityMismatch:
            raise MaterializationError(
                "Existing master artifacts are stale; choose a new output_root to regenerate."
            ) from None
        _recheck(context)
        return MaterializationResult(context.output_root, events, features, reused=True)

    timestamp = _timestamp(generated_at_utc)
    try:
        events = derived.build_master_events(
            (context.source,), config_sha256=context.binding_config_digest,
            code_sha256=context.code_digest, environment_sha256=context.environment_digest,
            generated_at_utc=timestamp, fixture=False,
        )
        features = derived.build_master_features(
            (context.source,), context.origins, context.policy,
            config_sha256=context.binding_config_digest,
            code_sha256=context.code_digest, environment_sha256=context.environment_digest,
            generated_at_utc=timestamp, fixture=False,
        )
    except (TypeError, ValueError):
        raise MaterializationError("Master derivation failed.") from None
    _recheck(context)
    parent = context.output_root.parent
    stage_name = tempfile.mkdtemp(prefix=f".{context.output_root.name}.staging-", dir=parent)
    stage = Path(stage_name)
    try:
        _write_stage(stage, events, features)
        stage_context = _Context(
            context.project_root, context.data_root, stage, context.policy_envelope,
            context.policy, context.origins, context.registry, context.contract,
            context.expectations, context.replay, context.source, context.config_digest,
            context.binding_config_digest, context.code_digest, context.environment_digest,
        )
        staged_events, staged_features = _load_pair(stage_context)
        if staged_events.manifest != events.manifest or staged_features.manifest != features.manifest:
            raise MaterializationError("Staged master artifacts changed before publication.")
        _recheck(context)
        if context.output_root.exists() or context.output_root.is_symlink():
            raise MaterializationError("Output root appeared during publication; retry.")
        os.replace(stage, context.output_root)
        stage = Path()
    except (OSError, derived.DerivedError):
        raise MaterializationError("Master publication failed; existing files were preserved.") from None
    finally:
        if stage.name:
            shutil.rmtree(stage, ignore_errors=True)
    return MaterializationResult(context.output_root, events, features, reused=False)


def load_published_features(project_root: str | os.PathLike[str], data_root: str | os.PathLike[str] | None = None,
                            output_root: str | os.PathLike[str] | None = None, *,
                            snapshot: Snapshot | None = None) -> derived.VerifiedMasterFeatures:
    """Load both masters, compare events/features to direct derivation, then return features.

    ``snapshot`` lets a caller that already replayed and verified the selected
    source snapshot (the CSV gate does) skip a second replay.
    """
    context = _context(project_root, data_root, output_root, replay=snapshot)
    if _existing(context.output_root, context.policy) != "complete":
        raise MaterializationError("Published master artifacts are incomplete.")
    event_identity, feature_identity = _identities(context)
    event_csv, event_manifest, feature_csv, feature_manifest = _paths(context.output_root, context.policy)
    try:
        events = derived.load_master_events(event_csv, event_manifest, expected_identity=event_identity)
        loaded = derived.load_master_features(
            feature_csv, feature_manifest, policy=context.policy, expected_identity=feature_identity,
        )
    except derived.DerivedIdentityMismatch:
        raise MaterializationError(
            "Existing master artifacts are stale; choose a new output_root to regenerate."
        ) from None
    _require_real_publication(events.manifest, loaded.manifest)
    _assert_pipeline(context, events.frame, loaded)
    _recheck(context)
    return loaded


def materialization_report(result: MaterializationResult) -> dict[str, JSONValue]:
    """Return stable manifest/hash metadata suitable for a CLI preview."""
    return {
        "output_root": str(result.output_root),
        "reused": result.reused,
        "events": {
            "csv": result.events.csv_name,
            "manifest": result.events.manifest_name,
            "sha256": result.events.manifest.file_sha256,
            "rows": result.events.manifest.row_count,
            "manifest_sha256": _sha256(result.events.manifest_bytes),
        },
        "features": {
            "csv": result.features.csv_name,
            "manifest": result.features.manifest_name,
            "sha256": result.features.manifest.file_sha256,
            "rows": result.features.manifest.row_count,
            "manifest_sha256": _sha256(result.features.manifest_bytes),
        },
    }


def _main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Materialize or check Abacus provisional masters offline.")
    parser.add_argument("--project-root", required=True, type=Path)
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--output-root", type=Path)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args(argv)
    if args.check:
        loaded = load_published_features(args.project_root, args.data_root, args.output_root)
        print(json.dumps({
            "csv": loaded.csv_name,
            "sha256": loaded.file_sha256,
            "rows": loaded.manifest.row_count,
            "pipeline_equal": loaded.pipeline_equal,
        }, sort_keys=True))
    else:
        print(json.dumps(materialization_report(materialize(
            args.project_root, args.data_root, args.output_root,
        )), sort_keys=True))
    return 0


def _imported_digest() -> str | None:
    try:
        return _source_digest(Path(derived.__file__).parent)
    except (OSError, MaterializationError):
        return None


_IMPORTED_CODE_DIGEST = _imported_digest()


if __name__ == "__main__":
    raise SystemExit(_main())
