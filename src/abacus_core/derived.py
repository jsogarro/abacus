"""Offline, origin-safe master event and feature materialization.

The module consumes explicitly supplied, already validated source snapshots.  It
does not acquire data, write a cache, fit a model, scale a fold, decide label
eligibility, or join ``master_events`` to ``master_features``.  The two master
shapes are derived independently from source event frames:

* ``master_events`` is a long union of release events with ``known_at`` carried
  on every row;
* ``master_features_{policy}`` is a wide origin table rebuilt with
  ``events_asof`` and the shared alignment/transformation functions.

CSV and JSON are serialized from strict typed contracts.  A features file is
usable only after its sidecar identity and exact file bytes match the current
source, policy, configuration, code, and environment identities.  A mismatch
raises ``DerivedRecomputeRequired`` unless the caller supplies an explicit
offline recomputation callback.  The callback result is checked again before
it is returned to a consumer.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import math
import re
from collections.abc import Callable, Sequence
from copy import deepcopy
from dataclasses import dataclass, field
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Annotated, Final, Literal, Self, cast

import numpy as np
import pandas as pd

try:
    from pydantic import (
        BaseModel,
        BeforeValidator,
        ConfigDict,
        Field,
        StrictBool,
        StrictFloat,
        StrictInt,
        model_validator,
    )
except ModuleNotFoundError as error:
    if error.name != "pydantic":
        raise
    raise ImportError(
        "Abacus derived contracts require validation support; install "
        "'abacus-core[validation]'."
    ) from None

from .alignment import AlignmentPolicy, align_monthly
from .temporal import DateLike, EVENT_COLUMNS, validate_events
from .transformations import TransformationPolicy, transform_monthly
from .types import JSONValue, SeriesId, as_json_value, as_series_id, canonical_date, decode_json

__all__ = [
    "MASTER_EVENT_COLUMNS_V1",
    "MASTER_EVENTS_POLICY_ID",
    "DerivedError",
    "DerivedContractError",
    "DerivedIntegrityError",
    "DerivedIdentityMismatch",
    "DerivedRecomputeRequired",
    "PipelineEqualityError",
    "SourceSeriesV1",
    "SourceSnapshotV1",
    "SourceSnapshot",
    "FeatureSeriesPolicyV1",
    "FeatureSeriesPolicy",
    "FeaturePolicyV1",
    "FeaturePolicy",
    "SourceSnapshotIdentityV1",
    "MasterDerivationIdentityV1",
    "ColumnSpecV1",
    "CoverageRecordV1",
    "MasterEventV1",
    "MasterManifestV1",
    "MasterArtifact",
    "VerifiedMasterFeatures",
    "RunRecordV1",
    "RunRecord",
    "feature_csv_name",
    "feature_manifest_name",
    "make_derivation_identity",
    "derive_master_events",
    "derive_master_features",
    "build_master_events",
    "build_master_features",
    "write_master_artifact",
    "load_master_events",
    "load_master_features",
    "assert_features_pipeline_equal",
    "record_feature_consumption",
]


type DatasetKind = Literal["master_events", "master_features"]
type ColumnKind = Literal[
    "date",
    "utc",
    "text",
    "float",
    "int",
    "bool",
    "nullable_date",
    "nullable_utc",
    "nullable_text",
    "nullable_float",
    "nullable_int",
]
type FeatureMetric = Literal["events", "level", "mom", "yoy"]
type AlignmentCadence = Literal["M", "D", "W", "Q"]
type AlignmentMode = Literal["passthrough", "last_released", "last", "mean", "sum"]
type CrossMonthWeek = Literal["not_applicable", "point_date", "exclude", "end_date"]

MASTER_EVENT_COLUMNS_V1: Final[tuple[str, ...]] = (
    "series",
    "period_start",
    "period_end",
    "known_at",
    "value",
    "version",
    "source",
    "units",
    "adjustment",
)
MASTER_EVENTS_POLICY_ID: Final[str] = "master-events-v1"
_MASTER_EVENTS_IDENTITY_SCHEMA: Final[str] = "abacus-master-events-policy-v1"
_DERIVATION_SCHEMA: Final[Literal["abacus-master-derivation-identity-v1"]] = (
    "abacus-master-derivation-identity-v1"
)
_MANIFEST_SCHEMA: Final[Literal["abacus-master-manifest-v1"]] = "abacus-master-manifest-v1"
_FEATURE_POLICY_SCHEMA: Final[Literal["abacus-feature-policy-v1"]] = "abacus-feature-policy-v1"
_RUN_SCHEMA: Final[Literal["abacus-feature-consumption-run-v1"]] = (
    "abacus-feature-consumption-run-v1"
)
_DIGEST_RE = re.compile(r"[0-9a-f]{64}\Z")
_POLICY_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,63}\Z")
_SOURCE_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.:-]{0,127}\Z")
_VERSION_RE = re.compile(r"[^\x00-\x1f\r\n]+\Z")
_VERIFIED_FEATURE_TOKEN: Final = object()


class DerivedError(ValueError):
    """Base class for fixed, data-independent derivation diagnostics."""


class DerivedContractError(DerivedError):
    """A source, policy, typed row, or manifest contract is invalid."""


class DerivedIntegrityError(DerivedError):
    """Serialized bytes or their structural commitments are invalid."""


class DerivedIdentityMismatch(DerivedError):
    """A materialized artifact does not bind to the requested current identity."""


class DerivedRecomputeRequired(DerivedIdentityMismatch):
    """A stale but otherwise readable artifact requires explicit recomputation."""

    def __init__(self) -> None:
        super().__init__(
            "Master features identity is stale; explicit offline recomputation is required."
        )


class PipelineEqualityError(DerivedError):
    """A verified materialization differs from direct shared-package derivation."""


def _text(value: object, label: str, *, allow_empty: bool = False) -> str:
    if type(value) is not str or not isinstance(value, str):
        raise ValueError(f"{label} must be text")
    if not allow_empty and not value:
        raise ValueError(f"{label} must be nonempty")
    if value != value.strip() or _VERSION_RE.fullmatch(value) is None:
        raise ValueError(f"{label} has invalid text")
    return value


def _source_id(value: object) -> str:
    text = _text(value, "source")
    if _SOURCE_RE.fullmatch(text) is None:
        raise ValueError("source has invalid text")
    return text


def _required_text(value: object) -> str:
    return _text(value, "text")


def _policy_id(value: object) -> str:
    text = _text(value, "policy_id")
    if _POLICY_RE.fullmatch(text) is None:
        raise ValueError("policy_id has invalid text")
    return text


def _digest(value: object) -> str:
    if type(value) is not str or not isinstance(value, str) or _DIGEST_RE.fullmatch(value) is None:
        raise ValueError("Expected a lowercase SHA-256 digest")
    return value


def _series(value: object) -> str:
    try:
        return str(as_series_id(value))
    except ValueError:
        raise ValueError("Expected a valid series identifier") from None


def _date(value: object) -> str:
    try:
        return canonical_date(value)
    except ValueError:
        raise ValueError("Expected a canonical calendar date") from None


def _utc(value: object) -> str:
    if type(value) is not str or not isinstance(value, str):
        raise ValueError("Expected a UTC timestamp")
    if re.fullmatch(
        r"[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}"
        r"(?:\.[0-9]{1,6})?(?:Z|\+00:00)",
        value,
    ) is None:
        raise ValueError("Expected a UTC timestamp")
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
        if parsed.tzinfo is None or parsed.utcoffset() != timezone.utc.utcoffset(parsed):
            raise ValueError
    except ValueError:
        raise ValueError("Expected a UTC timestamp") from None
    return parsed.isoformat(timespec="microseconds").replace("+00:00", "Z")


def _optional_text(value: object) -> str | None:
    if value is None:
        return None
    return _text(value, "optional text", allow_empty=True)


def _optional_date(value: object) -> str | None:
    if value is None:
        return None
    return _date(value)


def _optional_utc(value: object) -> str | None:
    if value is None:
        return None
    return _utc(value)


def _canonical_json(value: object) -> bytes:
    try:
        normalized = as_json_value(value)
        return json.dumps(
            normalized,
            ensure_ascii=True,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        ).encode("utf-8")
    except (TypeError, ValueError, OverflowError, RecursionError):
        raise DerivedContractError("Invalid JSON identity input.") from None


class _StrictModel(BaseModel):
    model_config = ConfigDict(
        strict=True,
        extra="forbid",
        allow_inf_nan=False,
        validate_default=True,
        frozen=True,
        hide_input_in_errors=True,
        revalidate_instances="always",
    )


type _Series = Annotated[str, BeforeValidator(_series)]
type _Text = Annotated[str, BeforeValidator(_required_text)]
type _Source = Annotated[str, BeforeValidator(_source_id)]
type _Policy = Annotated[str, BeforeValidator(_policy_id)]
type _Digest = Annotated[str, BeforeValidator(_digest)]
type _Date = Annotated[str, BeforeValidator(_date)]
type _Utc = Annotated[str, BeforeValidator(_utc)]
type _OptionalText = Annotated[str | None, BeforeValidator(_optional_text)]
type _OptionalDate = Annotated[str | None, BeforeValidator(_optional_date)]
type _OptionalUtc = Annotated[str | None, BeforeValidator(_optional_utc)]


class SourceSeriesV1(_StrictModel):
    """Economic metadata carried from one validated source declaration."""

    series: _Series
    units: _Text
    adjustment: _Text


@dataclass(frozen=True, slots=True, init=False)
class SourceSnapshotV1:
    """Explicit finite event frame and its acquisition snapshot identity.

    The frame is validated through the existing central ``validate_events``
    function.  This carrier performs no source discovery and no network I/O.
    """

    source: str
    snapshot_id: str
    series: tuple[SourceSeriesV1, ...]
    _events: pd.DataFrame = field(repr=False, compare=False)

    def __init__(
        self,
        *,
        source: str,
        snapshot_id: str,
        series: Sequence[SourceSeriesV1],
        events: pd.DataFrame,
    ) -> None:
        try:
            source_value = _source_id(source)
            snapshot_value = _digest(snapshot_id)
            metadata = tuple(series)
        except (TypeError, ValueError):
            raise DerivedContractError("Invalid source snapshot contract.") from None
        if not metadata or any(not isinstance(item, SourceSeriesV1) for item in metadata):
            raise DerivedContractError("Invalid source snapshot contract.")
        if len({item.series for item in metadata}) != len(metadata):
            raise DerivedContractError("Invalid source snapshot contract.")
        try:
            normalized = validate_events(events)
        except (TypeError, ValueError):
            raise DerivedContractError("Invalid source snapshot events.") from None
        declared = {item.series for item in metadata}
        observed = {str(value) for value in normalized["series"].tolist()}
        if observed - declared:
            raise DerivedContractError("Source snapshot series metadata is incomplete.")
        object.__setattr__(self, "source", source_value)
        object.__setattr__(self, "snapshot_id", snapshot_value)
        object.__setattr__(self, "series", metadata)
        object.__setattr__(self, "_events", normalized.copy(deep=True))

    @property
    def events(self) -> pd.DataFrame:
        return deepcopy(self._events)

    @property
    def metadata(self) -> dict[str, SourceSeriesV1]:
        return {item.series: item for item in self.series}


SourceSnapshot = SourceSnapshotV1


class FeatureSeriesPolicyV1(_StrictModel):
    """One source's origin-safe level and optional monthly change channels."""

    series: _Series
    units: _Text
    adjustment: _Text
    native_cadence: AlignmentCadence
    period_policy: _Text
    aggregation_mode: AlignmentMode
    cross_month_week: CrossMonthWeek = "not_applicable"
    include_level: StrictBool = True
    include_mom: StrictBool = False
    include_yoy: StrictBool = False

    @model_validator(mode="after")
    def _compatible(self) -> Self:
        try:
            AlignmentPolicy(
                series=self.series,
                native_cadence=self.native_cadence,
                mode=self.aggregation_mode,
                period_policy=self.period_policy,
                cross_month_week=self.cross_month_week,
            )
        except (TypeError, ValueError):
            raise ValueError("Feature alignment policy is invalid") from None
        if not (self.include_level or self.include_mom or self.include_yoy):
            raise ValueError("At least one feature channel is required")
        if (self.include_mom or self.include_yoy) and (
            self.native_cadence != "M" or self.period_policy != "calendar_month"
        ):
            raise ValueError("Monthly changes require calendar-month source events")
        return self

    def alignment(self) -> AlignmentPolicy:
        return AlignmentPolicy(
            series=self.series,
            native_cadence=self.native_cadence,
            mode=self.aggregation_mode,
            period_policy=self.period_policy,
            cross_month_week=self.cross_month_week,
        )


class FeaturePolicyV1(_StrictModel):
    """Versioned wide-matrix policy; series order is part of the identity."""

    schema_id: Literal["abacus-feature-policy-v1"] = _FEATURE_POLICY_SCHEMA
    policy_id: _Policy
    series: tuple[FeatureSeriesPolicyV1, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def _unique_series(self) -> Self:
        names = tuple(item.series for item in self.series)
        if len(set(names)) != len(names):
            raise ValueError("Feature policy series must be unique")
        return self

    def to_dict(self) -> dict[str, JSONValue]:
        value = as_json_value(self.model_dump(mode="json"))
        if not isinstance(value, dict):
            raise DerivedContractError("Invalid feature policy contract.")
        return value


FeatureSeriesPolicy = FeatureSeriesPolicyV1
FeaturePolicy = FeaturePolicyV1


class SourceSnapshotIdentityV1(_StrictModel):
    """Typed source identity consumed by a master artifact."""

    source: _Source
    snapshot_id: _Digest


class MasterDerivationIdentityV1(_StrictModel):
    """Identity of inputs and executable policy for one master materialization."""

    schema_id: Literal["abacus-master-derivation-identity-v1"] = _DERIVATION_SCHEMA
    dataset: DatasetKind
    source_snapshots: tuple[SourceSnapshotIdentityV1, ...] = Field(min_length=1)
    policy_id: _Policy
    policy_sha256: _Digest
    config_sha256: _Digest
    code_sha256: _Digest
    environment_sha256: _Digest

    @model_validator(mode="after")
    def _unique_sources(self) -> Self:
        identities = tuple((item.source, item.snapshot_id) for item in self.source_snapshots)
        if len(set(identities)) != len(identities):
            raise ValueError("Source snapshot identities must be unique")
        return self

    def to_dict(self) -> dict[str, JSONValue]:
        value = as_json_value(self.model_dump(mode="json"))
        if not isinstance(value, dict):
            raise DerivedContractError("Invalid derivation identity contract.")
        return value


class ColumnSpecV1(_StrictModel):
    """Strict scalar type for one serialized master column."""

    name: _Text
    kind: ColumnKind


class CoverageRecordV1(_StrictModel):
    """Per-series attrition summary carried by a master sidecar."""

    series: _Series
    metric: FeatureMetric
    total_rows: StrictInt = Field(ge=0)
    available_rows: StrictInt = Field(ge=0)
    missing_rows: StrictInt = Field(ge=0)

    @model_validator(mode="after")
    def _counts(self) -> Self:
        if self.available_rows + self.missing_rows != self.total_rows:
            raise ValueError("Coverage counts do not add up")
        return self


class MasterEventV1(_StrictModel):
    """One finite, release-aware long-format master event."""

    series: _Series
    period_start: _Date
    period_end: _Date
    known_at: _Utc
    value: StrictFloat
    version: Annotated[str, BeforeValidator(lambda value: _text(value, "version"))]
    source: _Source
    units: _Text
    adjustment: _Text

    @model_validator(mode="after")
    def _interval(self) -> Self:
        if self.period_start > self.period_end:
            raise ValueError("Event period is not ordered")
        return self


class MasterManifestV1(_StrictModel):
    """Sidecar contract binding one exact CSV to derivation inputs."""

    schema_id: Literal["abacus-master-manifest-v1"] = _MANIFEST_SCHEMA
    dataset: DatasetKind
    policy_id: _Policy
    derivation_identity: MasterDerivationIdentityV1
    generated_at_utc: _Utc
    fixture: StrictBool
    row_count: StrictInt = Field(ge=0)
    column_count: StrictInt = Field(ge=1)
    columns: tuple[_Text, ...] = Field(min_length=1)
    column_specs: tuple[ColumnSpecV1, ...] = Field(min_length=1)
    file_sha256: _Digest
    coverage: tuple[CoverageRecordV1, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def _shape(self) -> Self:
        spec_names = tuple(item.name for item in self.column_specs)
        if self.columns != spec_names or self.column_count != len(self.columns):
            raise ValueError("Manifest columns do not match their typed specifications")
        if self.derivation_identity.dataset != self.dataset:
            raise ValueError("Manifest dataset identity mismatch")
        if self.derivation_identity.policy_id != self.policy_id:
            raise ValueError("Manifest policy identity mismatch")
        keys = tuple((item.series, item.metric) for item in self.coverage)
        if len(set(keys)) != len(keys):
            raise ValueError("Manifest coverage contains duplicates")
        if self.dataset == "master_events" and self.policy_id != MASTER_EVENTS_POLICY_ID:
            raise ValueError("Master events policy identity is invalid")
        return self

    def to_dict(self) -> dict[str, JSONValue]:
        value = as_json_value(self.model_dump(mode="json"))
        if not isinstance(value, dict):
            raise DerivedContractError("Invalid master manifest contract.")
        return value

    def to_json(self) -> str:
        return _canonical_json(self.to_dict()).decode("utf-8")


class RunRecordV1(_StrictModel):
    """Run provenance for exact verified feature bytes.

    Fold scaling and label eligibility intentionally have no fields here.  They
    remain downstream, fold-dependent consumers of the verified feature table.
    """

    schema_id: Literal["abacus-feature-consumption-run-v1"] = _RUN_SCHEMA
    run_id: _Text
    feature_file: _Text
    feature_file_sha256: _Digest
    derivation_identity: MasterDerivationIdentityV1
    materialization: Literal["verified_file", "recomputed"]

    @model_validator(mode="after")
    def _features_only(self) -> Self:
        if self.derivation_identity.dataset != "master_features":
            raise ValueError("Run records require a master features identity")
        return self

    def to_dict(self) -> dict[str, JSONValue]:
        value = as_json_value(self.model_dump(mode="json"))
        if not isinstance(value, dict):
            raise DerivedContractError("Invalid run record contract.")
        return value

    def to_json(self) -> str:
        return _canonical_json(self.to_dict()).decode("utf-8")


RunRecord = RunRecordV1


@dataclass(frozen=True, slots=True)
class MasterArtifact:
    """Detached CSV and sidecar bytes produced without touching project data."""

    dataset: DatasetKind
    csv_name: str
    manifest_name: str
    csv_bytes: bytes = field(repr=False)
    manifest_bytes: bytes = field(repr=False)
    manifest: MasterManifestV1 = field(repr=False)
    _frame: pd.DataFrame = field(repr=False, compare=False)

    def __post_init__(self) -> None:
        if self.manifest.dataset != self.dataset:
            raise DerivedContractError("Artifact dataset identity mismatch.")
        if hashlib.sha256(self.csv_bytes).hexdigest() != self.manifest.file_sha256:
            raise DerivedIntegrityError("Artifact CSV commitment is invalid.")
        if self.manifest.to_json().encode("utf-8") != self.manifest_bytes:
            raise DerivedIntegrityError("Artifact manifest bytes are not canonical.")

    @property
    def identity(self) -> MasterDerivationIdentityV1:
        return self.manifest.derivation_identity

    @property
    def fixture(self) -> bool:
        return self.manifest.fixture

    @property
    def frame(self) -> pd.DataFrame:
        return deepcopy(self._frame)


@dataclass(frozen=True, slots=True, init=False)
class VerifiedMasterFeatures:
    """Features whose exact bytes and current derivation identity were checked."""

    csv_name: str
    file_sha256: str
    manifest: MasterManifestV1 = field(repr=False)
    _frame: pd.DataFrame = field(repr=False, compare=False)
    recomputed: bool
    _pipeline_equal: bool = field(repr=False, compare=False)

    def __init__(
        self,
        *,
        csv_name: str,
        file_sha256: str,
        manifest: MasterManifestV1,
        frame: pd.DataFrame,
        recomputed: bool,
        _token: object,
    ) -> None:
        if _token is not _VERIFIED_FEATURE_TOKEN:
            raise DerivedIntegrityError("Verified features must come from the strict loader.")
        if manifest.dataset != "master_features":
            raise DerivedIntegrityError("Verified features require a features manifest.")
        if csv_name != f"master_features_{manifest.policy_id}.csv":
            raise DerivedIntegrityError("Verified features filename is invalid.")
        if _digest(file_sha256) != manifest.file_sha256:
            raise DerivedIntegrityError("Verified features file commitment is invalid.")
        if tuple(frame.columns) != manifest.columns or len(frame) != manifest.row_count:
            raise DerivedIntegrityError("Verified features frame does not match its manifest.")
        object.__setattr__(self, "csv_name", csv_name)
        object.__setattr__(self, "file_sha256", file_sha256)
        object.__setattr__(self, "manifest", manifest)
        object.__setattr__(self, "_frame", frame.copy(deep=True))
        object.__setattr__(self, "recomputed", recomputed)
        object.__setattr__(self, "_pipeline_equal", False)

    @property
    def verified(self) -> bool:
        return True

    @property
    def pipeline_equal(self) -> bool:
        """Whether the standing direct-reconstruction check has passed."""
        return self._pipeline_equal

    @property
    def frame(self) -> pd.DataFrame:
        return deepcopy(self._frame)


def _policy_hash(policy: FeaturePolicyV1) -> str:
    return hashlib.sha256(_canonical_json(policy.to_dict())).hexdigest()


def _events_policy_hash() -> str:
    return hashlib.sha256(
        _canonical_json({"schema_id": _MASTER_EVENTS_IDENTITY_SCHEMA, "policy_id": MASTER_EVENTS_POLICY_ID})
    ).hexdigest()


def _validated_sources(sources: Sequence[SourceSnapshotV1]) -> tuple[SourceSnapshotV1, ...]:
    if isinstance(sources, (str, bytes)):
        raise DerivedContractError("Source snapshots must be an explicit sequence.")
    try:
        result = tuple(sources)
    except TypeError:
        raise DerivedContractError("Source snapshots must be an explicit sequence.") from None
    if not result or any(not isinstance(item, SourceSnapshotV1) for item in result):
        raise DerivedContractError("Source snapshots must contain typed snapshots.")
    identities = {(item.source, item.snapshot_id) for item in result}
    if len(identities) != len(result):
        raise DerivedContractError("Source snapshot identities must be unique.")
    return result


def _sources_for_policy(
    sources: Sequence[SourceSnapshotV1], policy: FeaturePolicyV1
) -> tuple[SourceSnapshotV1, ...]:
    available: dict[str, list[SourceSnapshotV1]] = {item.series: [] for item in policy.series}
    for source in _validated_sources(sources):
        for series in source.series:
            if series.series in available:
                available[series.series].append(source)
    selected: list[SourceSnapshotV1] = []
    for item in policy.series:
        candidates = available[item.series]
        if len(candidates) != 1:
            raise DerivedContractError("Feature policy series has no unique source snapshot.")
        source = candidates[0]
        declared = source.metadata[item.series]
        if (declared.units, declared.adjustment) != (item.units, item.adjustment):
            raise DerivedContractError("Feature policy metadata disagrees with source metadata.")
        selected.append(source)
    unique = {(item.source, item.snapshot_id): item for item in selected}
    return tuple(unique[key] for key in sorted(unique))


def make_derivation_identity(
    sources: Sequence[SourceSnapshotV1],
    policy: FeaturePolicyV1 | None = None,
    *,
    config_sha256: str,
    code_sha256: str,
    environment_sha256: str,
    dataset: DatasetKind | None = None,
) -> MasterDerivationIdentityV1:
    """Build the current identity used for sidecar verification.

    Feature identities include only source snapshots supplying policy channels;
    event identities include every explicitly supplied source snapshot.  The
    policy's full canonical content is hashed alongside its public identifier.
    """

    if dataset is None:
        dataset = "master_features" if policy is not None else "master_events"
    if dataset == "master_features" and policy is None:
        raise DerivedContractError("Master features identity requires a feature policy.")
    if dataset == "master_events" and policy is not None:
        raise DerivedContractError("Master events identity cannot carry a feature policy.")
    checked = _validated_sources(sources)
    selected = _sources_for_policy(checked, policy) if policy is not None else checked
    refs = tuple(
        SourceSnapshotIdentityV1(source=item.source, snapshot_id=item.snapshot_id)
        for item in sorted(selected, key=lambda value: (value.source, value.snapshot_id))
    )
    policy_id = policy.policy_id if policy is not None else MASTER_EVENTS_POLICY_ID
    policy_sha256 = _policy_hash(policy) if policy is not None else _events_policy_hash()
    try:
        return MasterDerivationIdentityV1(
            dataset=dataset,
            source_snapshots=refs,
            policy_id=policy_id,
            policy_sha256=policy_sha256,
            config_sha256=config_sha256,
            code_sha256=code_sha256,
            environment_sha256=environment_sha256,
        )
    except (TypeError, ValueError):
        raise DerivedContractError("Invalid derivation identity contract.") from None


def _timestamp(value: object, label: str) -> pd.Timestamp:
    if isinstance(value, pd.Timestamp):
        result = value
    elif isinstance(value, (str, date, datetime, int, float, np.datetime64)):
        try:
            result = pd.Timestamp(value)
        except (TypeError, ValueError):
            raise DerivedContractError(f"Invalid {label}.") from None
    else:
        raise DerivedContractError(f"Invalid {label}.") from None
    if pd.isna(result):
        raise DerivedContractError(f"Invalid {label}.")
    if result.tzinfo is not None:
        result = result.tz_convert("UTC").tz_localize(None)
    return result


def _period_date(value: object, label: str) -> str:
    result = _timestamp(value, label)
    if result != result.normalize():
        raise DerivedContractError(f"{label} must be a calendar date.")
    return result.date().isoformat()


def _utc_text(value: object, label: str) -> str:
    result = _timestamp(value, label)
    aware = result.tz_localize("UTC")
    return _utc(aware.isoformat(timespec="microseconds").replace("+00:00", "Z"))


def _finite_float(value: object, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (float, int, np.floating, np.integer)):
        raise DerivedContractError(f"{label} must be finite.")
    result = float(value)
    if not math.isfinite(result):
        raise DerivedContractError(f"{label} must be finite.")
    return result


def _is_missing(value: object) -> bool:
    if value is None:
        return True
    if value is pd.NA or value is pd.NaT:
        return True
    if isinstance(value, (float, np.floating)):
        return math.isnan(float(value))
    if isinstance(value, (date, datetime, pd.Timestamp, np.datetime64)):
        return bool(pd.isna(value))
    return False


def _optional_number(value: object) -> float | None:
    if _is_missing(value):
        return None
    return _finite_float(value, "feature value")


def _optional_int(value: object) -> int | None:
    if _is_missing(value):
        return None
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise DerivedContractError("Feature age must be an integer.")
    return int(value)


def _optional_period(value: object, label: str) -> str | None:
    if _is_missing(value):
        return None
    return _period_date(value, label)


def _optional_timestamp(value: object, label: str) -> str | None:
    if _is_missing(value):
        return None
    return _utc_text(value, label)


def _optional_version(value: object) -> str | None:
    if _is_missing(value):
        return None
    if type(value) is not str or not isinstance(value, str):
        raise DerivedContractError("Feature version must be text.")
    return None if value == "" else _text(value, "version")


def _normal_value(value: object) -> object:
    if _is_missing(value):
        return None
    if isinstance(value, np.generic):
        return value.item()
    return value


def _level_column_names(series: str) -> tuple[str, ...]:
    return tuple(
        f"{series}__level__{field_name}"
        for field_name in (
            "source",
            "units",
            "adjustment",
            "value",
            "period_start",
            "period_end",
            "known_at",
            "version",
            "economic_age_days",
            "release_age_days",
            "missing",
            "observed_count",
            "observed_span_days",
            "coverage",
        )
    )


def _change_column_names(series: str, kind: Literal["mom", "yoy"]) -> tuple[str, ...]:
    return tuple(
        f"{series}__{kind}__{field_name}"
        for field_name in (
            "source",
            "units",
            "adjustment",
            "value",
            "period_start",
            "period_end",
            "known_at",
            "version",
            "numerator_period_start",
            "numerator_period_end",
            "numerator_known_at",
            "numerator_version",
            "numerator_value",
            "denominator_period_start",
            "denominator_period_end",
            "denominator_known_at",
            "denominator_version",
            "denominator_value",
            "economic_age_days",
            "release_age_days",
            "missing",
            "missing_reason",
            "coverage",
        )
    )


def _feature_column_specs(policy: FeaturePolicyV1) -> tuple[ColumnSpecV1, ...]:
    specs: list[ColumnSpecV1] = [
        ColumnSpecV1(name="origin", kind="date"),
        ColumnSpecV1(name="policy_id", kind="text"),
    ]
    kinds: dict[str, ColumnKind] = {
        "source": "text",
        "units": "text",
        "adjustment": "text",
        "value": "nullable_float",
        "period_start": "nullable_date",
        "period_end": "nullable_date",
        "known_at": "nullable_utc",
        "version": "nullable_text",
        "economic_age_days": "nullable_int",
        "release_age_days": "nullable_int",
        "missing": "bool",
        "observed_count": "int",
        "observed_span_days": "int",
        "coverage": "text",
    }
    for item in policy.series:
        if item.include_level:
            for name in _level_column_names(item.series):
                field_name = name.rsplit("__", 1)[1]
                kind = kinds[field_name]
                specs.append(ColumnSpecV1(name=name, kind=kind))
        for kind_name, included in (("mom", item.include_mom), ("yoy", item.include_yoy)):
            if not included:
                continue
            for name in _change_column_names(item.series, cast(Literal["mom", "yoy"], kind_name)):
                field_name = name.rsplit("__", 1)[1]
                field_kinds: dict[str, ColumnKind] = {
                    "source": "text",
                    "units": "text",
                    "adjustment": "text",
                    "value": "nullable_float",
                    "period_start": "nullable_date",
                    "period_end": "nullable_date",
                    "known_at": "nullable_utc",
                    "version": "nullable_text",
                    "numerator_period_start": "nullable_date",
                    "numerator_period_end": "nullable_date",
                    "numerator_known_at": "nullable_utc",
                    "numerator_version": "nullable_text",
                    "numerator_value": "nullable_float",
                    "denominator_period_start": "nullable_date",
                    "denominator_period_end": "nullable_date",
                    "denominator_known_at": "nullable_utc",
                    "denominator_version": "nullable_text",
                    "denominator_value": "nullable_float",
                    "economic_age_days": "nullable_int",
                    "release_age_days": "nullable_int",
                    "missing": "bool",
                    "missing_reason": "nullable_text",
                    "coverage": "text",
                }
                specs.append(ColumnSpecV1(name=name, kind=field_kinds[field_name]))
    names = tuple(item.name for item in specs)
    if len(set(names)) != len(names):
        raise DerivedContractError("Feature policy produced duplicate columns.")
    return tuple(specs)


def _origins(values: Sequence[DateLike]) -> tuple[pd.Timestamp, ...]:
    if isinstance(values, (str, bytes)):
        raise DerivedContractError("Forecast origins must be an explicit sequence.")
    result: list[pd.Timestamp] = []
    try:
        raw_values = tuple(values)
    except TypeError:
        raise DerivedContractError("Forecast origins must be an explicit sequence.") from None
    for value in raw_values:
        timestamp = _timestamp(value, "forecast origin")
        if timestamp != timestamp.normalize() or timestamp.day != timestamp.days_in_month:
            raise DerivedContractError("Forecast origins must be midnight month ends.")
        result.append(timestamp)
    if not result or len(set(result)) != len(result) or result != sorted(result):
        raise DerivedContractError("Forecast origins must be unique and increasing.")
    return tuple(result)


def _source_frame(source: SourceSnapshotV1, series: str) -> pd.DataFrame:
    frame = source.events
    return frame.loc[frame["series"].astype(str) == series].reset_index(drop=True)


def _event_records(sources: Sequence[SourceSnapshotV1]) -> list[MasterEventV1]:
    records: list[MasterEventV1] = []
    for source in _validated_sources(sources):
        metadata = source.metadata
        for row in source.events.itertuples(index=False):
            series = str(getattr(row, "series"))
            metadata_item = metadata.get(series)
            if metadata_item is None:
                raise DerivedContractError("Source event has no economic metadata.")
            try:
                records.append(
                    MasterEventV1(
                        series=series,
                        period_start=_period_date(getattr(row, "period_start"), "period start"),
                        period_end=_period_date(getattr(row, "period_end"), "period end"),
                        known_at=_utc_text(getattr(row, "known_at"), "known_at"),
                        value=_finite_float(getattr(row, "value"), "event value"),
                        version=str(getattr(row, "version")),
                        source=source.source,
                        units=metadata_item.units,
                        adjustment=metadata_item.adjustment,
                    )
                )
            except (TypeError, ValueError):
                raise DerivedContractError("Invalid master event contract.") from None
    records.sort(
        key=lambda item: (
            item.series,
            item.period_end,
            item.period_start,
            item.known_at,
            item.version,
            item.source,
        )
    )
    seen: dict[tuple[str, str, str, str, str], MasterEventV1] = {}
    result: list[MasterEventV1] = []
    for record in records:
        key = (
            record.series,
            record.period_start,
            record.period_end,
            record.known_at,
            record.version,
        )
        previous = seen.get(key)
        if previous is not None:
            if previous == record:
                continue
            raise DerivedContractError("Duplicate master event identity.")
        seen[key] = record
        result.append(record)
    return result


def _events_frame(records: Sequence[MasterEventV1]) -> pd.DataFrame:
    rows = [
        {
            "series": item.series,
            "period_start": item.period_start,
            "period_end": item.period_end,
            "known_at": item.known_at,
            "value": item.value,
            "version": item.version,
            "source": item.source,
            "units": item.units,
            "adjustment": item.adjustment,
        }
        for item in records
    ]
    return pd.DataFrame(rows, columns=list(MASTER_EVENT_COLUMNS_V1), dtype=object)


def derive_master_events(sources: Sequence[SourceSnapshotV1]) -> pd.DataFrame:
    """Return the deterministic long union of validated finite source events."""

    return _events_frame(_event_records(sources))


def _level_record(
    source: SourceSnapshotV1,
    item: FeatureSeriesPolicyV1,
    origin: pd.Timestamp,
) -> dict[str, object]:
    frame = _source_frame(source, item.series)
    try:
        aligned = align_monthly(frame, [origin], {item.series: item.alignment()})
    except (TypeError, ValueError):
        raise DerivedContractError("Feature alignment failed.") from None
    if len(aligned) != 1:
        raise DerivedContractError("Feature alignment returned an invalid row count.")
    row = aligned.iloc[0]
    return dict(
        source=source.source,
        units=item.units,
        adjustment=item.adjustment,
        value=_optional_number(row["value"]),
        period_start=_optional_period(row["period_start"], "feature period start"),
        period_end=_optional_period(row["period_end"], "feature period end"),
        known_at=_optional_timestamp(row["known_at"], "feature known_at"),
        version=_optional_version(row["version"]),
        economic_age_days=_optional_int(row["economic_period_age_days"]),
        release_age_days=_optional_int(row["release_age_days"]),
        missing=bool(row["missing"]),
        observed_count=int(row["observed_count"]),
        observed_span_days=int(row["observed_span_days"]),
        coverage=str(row["coverage"]),
    )


def _missing_change_record(
    source: SourceSnapshotV1,
    item: FeatureSeriesPolicyV1,
    origin: pd.Timestamp,
    kind: Literal["mom", "yoy"],
) -> dict[str, object]:
    lag = 1 if kind == "mom" else 12
    period = origin.to_period("M")
    numerator_start = period.start_time
    denominator = period - lag
    return dict(
        source=source.source,
        units="fraction",
        adjustment=item.adjustment,
        value=None,
        period_start=numerator_start.date().isoformat(),
        period_end=origin.date().isoformat(),
        known_at=None,
        version=None,
        numerator_period_start=None,
        numerator_period_end=None,
        numerator_known_at=None,
        numerator_version=None,
        numerator_value=None,
        denominator_period_start=denominator.start_time.date().isoformat(),
        denominator_period_end=denominator.end_time.normalize().date().isoformat(),
        denominator_known_at=None,
        denominator_version=None,
        denominator_value=None,
        economic_age_days=None,
        release_age_days=None,
        missing=True,
        missing_reason="missing_numerator",
        coverage="missing_numerator",
    )


def _change_record(
    source: SourceSnapshotV1,
    item: FeatureSeriesPolicyV1,
    origin: pd.Timestamp,
    kind: Literal["mom", "yoy"],
) -> dict[str, object]:
    frame = _source_frame(source, item.series)
    transform_policy = TransformationPolicy(
        series=item.series,
        monthly_level=f"{item.series}__level",
        mom_fraction=f"{item.series}__mom",
        yoy_fraction=f"{item.series}__yoy",
        native_units=item.units,
        seasonal_adjustment=item.adjustment,
    )
    output = "mom_fraction" if kind == "mom" else "yoy_fraction"
    try:
        transformed = transform_monthly(
            frame,
            transform_policy,
            output=cast(Literal["mom_fraction", "yoy_fraction"], output),
            selection="latest_asof",
            origin=origin,
        )
    except (TypeError, ValueError):
        raise DerivedContractError("Feature transformation failed.") from None
    matches = transformed.loc[transformed["period_end"] == origin]
    if matches.empty:
        return _missing_change_record(source, item, origin, kind)
    if len(matches) != 1:
        raise DerivedContractError("Feature transformation returned duplicate origins.")
    row = matches.iloc[0]
    value = _optional_number(row["value"])
    reason = _normal_value(row["missing_reason"])
    if reason is not None and type(reason) is not str:
        raise DerivedContractError("Feature missing reason is invalid.")
    missing = bool(row["missing"]) or value is None
    missing_reason = reason if missing else None
    known_at = _optional_timestamp(row["known_at"], "derived known_at") if not missing else None
    period_end = _optional_period(row["period_end"], "derived period end")
    economic_age = None if period_end is None else (origin.date() - date_from_iso(period_end)).days
    release_age = None if known_at is None else (origin - _timestamp(known_at, "derived known_at")).days
    return dict(
        source=source.source,
        units="fraction",
        adjustment=item.adjustment,
        value=value,
        period_start=_optional_period(row["period_start"], "derived period start"),
        period_end=period_end,
        known_at=known_at,
        version=_optional_version(row["version"]),
        numerator_period_start=_optional_period(row["numerator_period_start"], "numerator period start"),
        numerator_period_end=_optional_period(row["numerator_period_end"], "numerator period end"),
        numerator_known_at=_optional_timestamp(row["numerator_known_at"], "numerator known_at"),
        numerator_version=_optional_version(row["numerator_version"]),
        numerator_value=_optional_number(row["numerator_value"]),
        denominator_period_start=_optional_period(row["denominator_period_start"], "denominator period start"),
        denominator_period_end=_optional_period(row["denominator_period_end"], "denominator period end"),
        denominator_known_at=_optional_timestamp(row["denominator_known_at"], "denominator known_at"),
        denominator_version=_optional_version(row["denominator_version"]),
        denominator_value=_optional_number(row["denominator_value"]),
        economic_age_days=economic_age,
        release_age_days=release_age,
        missing=missing,
        missing_reason=missing_reason,
        coverage=("missing_" + missing_reason) if missing and missing_reason else "numerator_and_denominator_available",
    )


def date_from_iso(value: str) -> date:
    try:
        return datetime.fromisoformat(value).date()
    except ValueError:
        raise DerivedContractError("Invalid derived period date.") from None


def _feature_row(
    sources: Sequence[SourceSnapshotV1],
    policy: FeaturePolicyV1,
    origin: pd.Timestamp,
) -> dict[str, object]:
    # The lookup below is by declared series metadata, so no event table is
    # joined to another master table during reconstruction.
    selected: dict[str, SourceSnapshotV1] = {}
    for item in policy.series:
        matches = [source for source in _validated_sources(sources) if item.series in source.metadata]
        if len(matches) != 1:
            raise DerivedContractError("Feature policy series has no unique source snapshot.")
        selected[item.series] = matches[0]
    row: dict[str, object] = {"origin": origin.date().isoformat(), "policy_id": policy.policy_id}
    for item in policy.series:
        source = selected[item.series]
        if item.include_level:
            values = _level_record(source, item, origin)
            for name, value in zip(_level_column_names(item.series), values.values(), strict=True):
                row[name] = value
        for kind, included in (("mom", item.include_mom), ("yoy", item.include_yoy)):
            if included:
                kind_value = cast(Literal["mom", "yoy"], kind)
                values = _change_record(source, item, origin, kind_value)
                for name, value in zip(_change_column_names(item.series, kind_value), values.values(), strict=True):
                    row[name] = value
    return row


def derive_master_features(
    sources: Sequence[SourceSnapshotV1],
    origins: Sequence[DateLike],
    policy: FeaturePolicyV1,
) -> pd.DataFrame:
    """Reconstruct a wide matrix independently for every forecast origin."""

    if not isinstance(policy, FeaturePolicyV1):
        raise DerivedContractError("Feature policy must be a typed policy.")
    origin_values = _origins(origins)
    rows = [_feature_row(sources, policy, origin) for origin in origin_values]
    columns = tuple(item.name for item in _feature_column_specs(policy))
    if any(tuple(row) != columns for row in rows):
        raise DerivedContractError("Feature row columns do not match policy.")
    return pd.DataFrame(rows, columns=list(columns), dtype=object)


_EVENT_COLUMN_SPECS: Final[tuple[ColumnSpecV1, ...]] = (
    ColumnSpecV1(name="series", kind="text"),
    ColumnSpecV1(name="period_start", kind="date"),
    ColumnSpecV1(name="period_end", kind="date"),
    ColumnSpecV1(name="known_at", kind="utc"),
    ColumnSpecV1(name="value", kind="float"),
    ColumnSpecV1(name="version", kind="text"),
    ColumnSpecV1(name="source", kind="text"),
    ColumnSpecV1(name="units", kind="text"),
    ColumnSpecV1(name="adjustment", kind="text"),
)


def _wire_value(kind: ColumnKind, value: object) -> str:
    value = _normal_value(value)
    nullable = kind.startswith("nullable_")
    if value is None:
        if nullable:
            return ""
        raise DerivedContractError("A nonnullable master field is missing.")
    base = kind.removeprefix("nullable_")
    if base == "date":
        if type(value) is not str:
            raise DerivedContractError("A date field is not typed text.")
        return _date(value)
    if base == "utc":
        if type(value) is not str:
            raise DerivedContractError("A UTC field is not typed text.")
        return _utc(value)
    if base == "text":
        return _text(value, "master text", allow_empty=nullable)
    if base == "float":
        if type(value) is not float or not math.isfinite(value):
            raise DerivedContractError("A master float is not finite.")
        spelling = repr(value)
        if float(spelling) != value:
            raise DerivedContractError("A master float is not canonical.")
        return spelling
    if base == "int":
        if type(value) is not int or isinstance(value, bool) or value < 0:
            raise DerivedContractError("A master integer is invalid.")
        return str(value)
    if base == "bool":
        if type(value) is not bool:
            raise DerivedContractError("A master boolean is invalid.")
        return "1" if value else "0"
    raise DerivedContractError("Unknown master column type.")


def _csv_bytes(columns: Sequence[ColumnSpecV1], rows: Sequence[dict[str, object]]) -> bytes:
    output = io.StringIO(newline="")
    writer = csv.writer(output, quoting=csv.QUOTE_ALL, lineterminator="\n")
    names = [item.name for item in columns]
    writer.writerow(names)
    for row in rows:
        writer.writerow([_wire_value(item.kind, row.get(item.name)) for item in columns])
    return output.getvalue().encode("utf-8")


def _row_from_event(item: MasterEventV1) -> dict[str, object]:
    return {
        "series": item.series,
        "period_start": item.period_start,
        "period_end": item.period_end,
        "known_at": item.known_at,
        "value": item.value,
        "version": item.version,
        "source": item.source,
        "units": item.units,
        "adjustment": item.adjustment,
    }


def _feature_rows(frame: pd.DataFrame, columns: Sequence[str]) -> list[dict[str, object]]:
    return [
        {name: _normal_value(row[name]) for name in columns}
        for _, row in frame.iterrows()
    ]


def _validate_feature_row(row: dict[str, object], specs: Sequence[ColumnSpecV1]) -> None:
    for spec in specs:
        value = row.get(spec.name)
        if value is None:
            if not spec.kind.startswith("nullable_"):
                raise DerivedContractError("A nonnullable feature field is missing.")
            continue
        base = spec.kind.removeprefix("nullable_")
        if base == "date":
            if type(value) is not str:
                raise DerivedContractError("Feature date type is invalid.")
            _date(value)
        elif base == "utc":
            if type(value) is not str:
                raise DerivedContractError("Feature UTC type is invalid.")
            _utc(value)
        elif base == "text":
            if type(value) is not str:
                raise DerivedContractError("Feature text type is invalid.")
            _text(value, "feature text", allow_empty=spec.kind.startswith("nullable_"))
        elif base == "float":
            if type(value) is not float or not math.isfinite(value):
                raise DerivedContractError("Feature float type is invalid.")
        elif base == "int":
            if type(value) is not int or isinstance(value, bool) or value < 0:
                raise DerivedContractError("Feature integer type is invalid.")
        elif base == "bool":
            if type(value) is not bool:
                raise DerivedContractError("Feature boolean type is invalid.")
        else:
            raise DerivedContractError("Unknown feature column type.")


def _coverage_for_events(sources: Sequence[SourceSnapshotV1]) -> tuple[CoverageRecordV1, ...]:
    counts: dict[str, int] = {}
    for source in _validated_sources(sources):
        for value in source.events["series"].astype(str).tolist():
            counts[value] = counts.get(value, 0) + 1
        for item in source.series:
            counts.setdefault(item.series, 0)
    return tuple(
        CoverageRecordV1(
            series=series,
            metric="events",
            total_rows=count,
            available_rows=count,
            missing_rows=0,
        )
        for series, count in sorted(counts.items())
    )


def _coverage_for_features(frame: pd.DataFrame, policy: FeaturePolicyV1) -> tuple[CoverageRecordV1, ...]:
    result: list[CoverageRecordV1] = []
    total = len(frame)
    for item in policy.series:
        for metric, included in (
            ("level", item.include_level),
            ("mom", item.include_mom),
            ("yoy", item.include_yoy),
        ):
            if not included:
                continue
            missing_column = f"{item.series}__{metric}__missing"
            missing = sum(bool(value) for value in frame[missing_column].tolist())
            result.append(
                CoverageRecordV1(
                    series=item.series,
                    metric=cast(FeatureMetric, metric),
                    total_rows=total,
                    available_rows=total - missing,
                    missing_rows=missing,
                )
            )
    return tuple(result)


def _artifact(
    *,
    dataset: DatasetKind,
    frame: pd.DataFrame,
    columns: tuple[ColumnSpecV1, ...],
    identity: MasterDerivationIdentityV1,
    generated_at_utc: str,
    fixture: bool,
    coverage: tuple[CoverageRecordV1, ...],
    csv_name: str,
    manifest_name: str,
) -> MasterArtifact:
    rows = (
        [_row_from_event(item) for item in _event_records_from_frame(frame)]
        if dataset == "master_events"
        else _feature_rows(frame, [item.name for item in columns])
    )
    if dataset == "master_features":
        for row in rows:
            _validate_feature_row(row, columns)
    csv_bytes = _csv_bytes(columns, rows)
    try:
        manifest = MasterManifestV1(
            dataset=dataset,
            policy_id=identity.policy_id,
            derivation_identity=identity,
            generated_at_utc=generated_at_utc,
            fixture=fixture,
            row_count=len(rows),
            column_count=len(columns),
            columns=tuple(item.name for item in columns),
            column_specs=columns,
            file_sha256=hashlib.sha256(csv_bytes).hexdigest(),
            coverage=coverage,
        )
    except (TypeError, ValueError):
        raise DerivedContractError("Invalid master manifest contract.") from None
    manifest_bytes = manifest.to_json().encode("utf-8")
    canonical_frame = pd.DataFrame(rows, columns=[item.name for item in columns], dtype=object)
    return MasterArtifact(
        dataset=dataset,
        csv_name=csv_name,
        manifest_name=manifest_name,
        csv_bytes=csv_bytes,
        manifest_bytes=manifest_bytes,
        manifest=manifest,
        _frame=canonical_frame,
    )


def _event_records_from_frame(frame: pd.DataFrame) -> list[MasterEventV1]:
    if tuple(frame.columns) != MASTER_EVENT_COLUMNS_V1:
        raise DerivedContractError("Master event columns are invalid.")
    result: list[MasterEventV1] = []
    for row in frame.to_dict(orient="records"):
        try:
            result.append(MasterEventV1.model_validate(row))
        except (TypeError, ValueError):
            raise DerivedContractError("Master event row is invalid.") from None
    return result


def _generated_at(value: str) -> str:
    try:
        return _utc(value)
    except ValueError:
        raise DerivedContractError("Generation timestamp must be explicit UTC.") from None


def feature_csv_name(policy: FeaturePolicyV1) -> str:
    if not isinstance(policy, FeaturePolicyV1):
        raise DerivedContractError("Feature policy must be typed.")
    return f"master_features_{policy.policy_id}.csv"


def feature_manifest_name(policy: FeaturePolicyV1) -> str:
    return feature_csv_name(policy).removesuffix(".csv") + ".manifest.json"


def build_master_events(
    sources: Sequence[SourceSnapshotV1],
    *,
    config_sha256: str,
    code_sha256: str,
    environment_sha256: str,
    generated_at_utc: str,
    fixture: bool = True,
) -> MasterArtifact:
    """Build detached fixture or caller-approved master-event bytes."""

    checked = _validated_sources(sources)
    identity = make_derivation_identity(
        checked,
        config_sha256=config_sha256,
        code_sha256=code_sha256,
        environment_sha256=environment_sha256,
        dataset="master_events",
    )
    frame = derive_master_events(checked)
    return _artifact(
        dataset="master_events",
        frame=frame,
        columns=_EVENT_COLUMN_SPECS,
        identity=identity,
        generated_at_utc=_generated_at(generated_at_utc),
        fixture=fixture,
        coverage=_coverage_for_events(checked),
        csv_name="master_events.csv",
        manifest_name="master_events.manifest.json",
    )


def build_master_features(
    sources: Sequence[SourceSnapshotV1],
    origins: Sequence[DateLike],
    policy: FeaturePolicyV1,
    *,
    config_sha256: str,
    code_sha256: str,
    environment_sha256: str,
    generated_at_utc: str,
    fixture: bool = True,
) -> MasterArtifact:
    """Build detached, per-origin feature bytes from source snapshots."""

    if not isinstance(policy, FeaturePolicyV1):
        raise DerivedContractError("Feature policy must be typed.")
    checked = _validated_sources(sources)
    identity = make_derivation_identity(
        checked,
        policy,
        config_sha256=config_sha256,
        code_sha256=code_sha256,
        environment_sha256=environment_sha256,
        dataset="master_features",
    )
    frame = derive_master_features(checked, origins, policy)
    columns = _feature_column_specs(policy)
    return _artifact(
        dataset="master_features",
        frame=frame,
        columns=columns,
        identity=identity,
        generated_at_utc=_generated_at(generated_at_utc),
        fixture=fixture,
        coverage=_coverage_for_features(frame, policy),
        csv_name=feature_csv_name(policy),
        manifest_name=feature_manifest_name(policy),
    )


def write_master_artifact(root: str | Path, artifact: MasterArtifact) -> tuple[Path, Path]:
    """Write equal detached bytes under an explicit directory, refusing conflicts."""

    directory = Path(root)
    if not directory.is_absolute() or ".." in directory.parts:
        raise DerivedIntegrityError("Master output root must be an explicit absolute directory.")
    try:
        directory.mkdir(parents=True, exist_ok=True)
    except OSError:
        raise DerivedIntegrityError("Master output root is unavailable.") from None
    paths = (directory / artifact.csv_name, directory / artifact.manifest_name)
    for path, data in zip(paths, (artifact.csv_bytes, artifact.manifest_bytes), strict=True):
        try:
            if path.exists() and path.read_bytes() != data:
                raise DerivedIntegrityError("Existing master artifact conflicts with new bytes.")
            if not path.exists():
                path.write_bytes(data)
        except OSError:
            raise DerivedIntegrityError("Master artifact could not be written.") from None
    return paths


def _read_csv_rows(data: bytes, columns: Sequence[ColumnSpecV1]) -> list[list[str]]:
    if data.startswith(b"\xef\xbb\xbf"):
        raise DerivedIntegrityError("Master CSV encoding is invalid.")
    try:
        text = data.decode("utf-8")
        if "\r" in text:
            raise ValueError
        reader = csv.reader(io.StringIO(text, newline=""), strict=True)
        rows = list(reader)
    except (UnicodeDecodeError, csv.Error, ValueError):
        raise DerivedIntegrityError("Master CSV encoding or structure is invalid.") from None
    if not rows or tuple(rows[0]) != tuple(item.name for item in columns):
        raise DerivedIntegrityError("Master CSV header is invalid.")
    data_rows = rows[1:]
    output = io.StringIO(newline="")
    writer = csv.writer(output, quoting=csv.QUOTE_ALL, lineterminator="\n")
    writer.writerows(rows)
    if output.getvalue().encode("utf-8") != data:
        raise DerivedIntegrityError("Master CSV is not canonical.")
    width = len(columns)
    if any(len(row) != width for row in data_rows):
        raise DerivedIntegrityError("Master CSV row width is invalid.")
    return data_rows


def _parse_wire(kind: ColumnKind, cell: str) -> object:
    nullable = kind.startswith("nullable_")
    if cell == "":
        if nullable:
            return None
        raise DerivedIntegrityError("A required master CSV cell is empty.")
    base = kind.removeprefix("nullable_")
    try:
        if base == "date":
            return _date(cell)
        if base == "utc":
            return _utc(cell)
        if base == "text":
            return _text(cell, "master CSV text", allow_empty=nullable)
        if base == "float":
            value = float(cell)
            if not math.isfinite(value) or repr(value) != cell:
                raise ValueError
            return value
        if base == "int":
            if re.fullmatch(r"0|[1-9][0-9]*", cell) is None:
                raise ValueError
            return int(cell)
        if base == "bool":
            if cell not in ("0", "1"):
                raise ValueError
            return cell == "1"
    except (TypeError, ValueError, OverflowError):
        raise DerivedIntegrityError("Master CSV cell type is invalid.") from None
    raise DerivedIntegrityError("Unknown master CSV column type.")


def _parse_event_bytes(data: bytes, manifest: MasterManifestV1) -> pd.DataFrame:
    if tuple(manifest.columns) != MASTER_EVENT_COLUMNS_V1 or tuple(manifest.column_specs) != _EVENT_COLUMN_SPECS:
        raise DerivedIntegrityError("Master event schema is invalid.")
    rows = _read_csv_rows(data, manifest.column_specs)
    records: list[MasterEventV1] = []
    for row in rows:
        values = {
            spec.name: _parse_wire(spec.kind, cell)
            for spec, cell in zip(manifest.column_specs, row, strict=True)
        }
        try:
            records.append(MasterEventV1.model_validate(values))
        except (TypeError, ValueError):
            raise DerivedIntegrityError("Master event row is invalid.") from None
    frame = _events_frame(records)
    if frame.to_dict(orient="records") != [
        {spec.name: _normal_value(_parse_wire(spec.kind, cell)) for spec, cell in zip(manifest.column_specs, row, strict=True)}
        for row in rows
    ]:
        raise DerivedIntegrityError("Master event rows are not canonical.")
    return frame


def _parse_feature_bytes(
    data: bytes,
    manifest: MasterManifestV1,
    policy: FeaturePolicyV1,
) -> pd.DataFrame:
    expected = _feature_column_specs(policy)
    if manifest.policy_id != policy.policy_id or tuple(manifest.column_specs) != expected:
        raise DerivedIdentityMismatch("Master features policy or schema identity differs.")
    rows = _read_csv_rows(data, manifest.column_specs)
    parsed: list[dict[str, object]] = []
    for row in rows:
        values = {
            spec.name: _parse_wire(spec.kind, cell)
            for spec, cell in zip(manifest.column_specs, row, strict=True)
        }
        _validate_feature_row(values, manifest.column_specs)
        if values["policy_id"] != policy.policy_id:
            raise DerivedIntegrityError("Feature row policy identity is invalid.")
        parsed.append(values)
    origins = [cast(str, row["origin"]) for row in parsed]
    if origins != sorted(origins) or len(set(origins)) != len(origins):
        raise DerivedIntegrityError("Feature origins are not unique and increasing.")
    return pd.DataFrame(parsed, columns=list(manifest.columns), dtype=object)


def _read_manifest(data: bytes) -> MasterManifestV1:
    try:
        payload = decode_json(data)
        if not isinstance(payload, dict):
            raise ValueError
        normalized: dict[str, object] = dict(payload)
        identity = payload.get("derivation_identity")
        if isinstance(identity, dict):
            identity_copy: dict[str, object] = dict(identity)
            sources = identity.get("source_snapshots")
            if isinstance(sources, list):
                identity_copy["source_snapshots"] = tuple(sources)
            normalized["derivation_identity"] = identity_copy
        for field_name in ("columns", "column_specs", "coverage"):
            value = payload.get(field_name)
            if isinstance(value, list):
                normalized[field_name] = tuple(value)
        manifest = MasterManifestV1.model_validate(normalized)
    except (TypeError, ValueError):
        raise DerivedIntegrityError("Master manifest is invalid.") from None
    if manifest.to_json().encode("utf-8") != data:
        raise DerivedIntegrityError("Master manifest is not canonical.")
    return manifest


def _load_paths(csv_path: str | Path, manifest_path: str | Path) -> tuple[bytes, MasterManifestV1]:
    try:
        csv_bytes = Path(csv_path).read_bytes()
        manifest = _read_manifest(Path(manifest_path).read_bytes())
    except (OSError, DerivedError):
        raise
    except (TypeError, ValueError):
        raise DerivedIntegrityError("Master artifact could not be read.") from None
    if hashlib.sha256(csv_bytes).hexdigest() != manifest.file_sha256:
        raise DerivedIntegrityError("Master CSV commitment does not match its sidecar.")
    if manifest.row_count < 0:
        raise DerivedIntegrityError("Master row count is invalid.")
    return csv_bytes, manifest


def _verified_from_artifact(
    artifact: MasterArtifact,
    expected: MasterDerivationIdentityV1,
    policy: FeaturePolicyV1,
) -> VerifiedMasterFeatures:
    if artifact.dataset != "master_features" or artifact.identity != expected:
        raise DerivedIdentityMismatch("Recomputed master features identity is not current.")
    if artifact.csv_name != feature_csv_name(policy) or artifact.manifest_name != feature_manifest_name(policy):
        raise DerivedIntegrityError("Recomputed master features filename is invalid.")
    frame = _parse_feature_bytes(artifact.csv_bytes, artifact.manifest, policy)
    if artifact.manifest.row_count != len(frame):
        raise DerivedIntegrityError("Recomputed master features row count is invalid.")
    return VerifiedMasterFeatures(
        csv_name=artifact.csv_name,
        file_sha256=hashlib.sha256(artifact.csv_bytes).hexdigest(),
        manifest=artifact.manifest,
        frame=frame,
        recomputed=True,
        _token=_VERIFIED_FEATURE_TOKEN,
    )


def load_master_features(
    csv_path: str | Path,
    manifest_path: str | Path,
    *,
    policy: FeaturePolicyV1,
    expected_identity: MasterDerivationIdentityV1,
    recompute: Callable[[], MasterArtifact] | None = None,
) -> VerifiedMasterFeatures:
    """Strictly load features or explicitly recompute on a stale identity."""

    if (
        not isinstance(policy, FeaturePolicyV1)
        or expected_identity.dataset != "master_features"
        or expected_identity.policy_id != policy.policy_id
    ):
        raise DerivedContractError("Master features loading requires a current feature identity.")
    csv_bytes, manifest = _load_paths(csv_path, manifest_path)
    expected_csv_name = f"master_features_{manifest.policy_id}.csv"
    expected_manifest_name = f"master_features_{manifest.policy_id}.manifest.json"
    if Path(csv_path).name != expected_csv_name or Path(manifest_path).name != expected_manifest_name:
        raise DerivedIntegrityError("Master features filenames must contain their manifest policy identity.")
    if manifest.dataset != "master_features" or manifest.policy_id != policy.policy_id:
        if recompute is None:
            raise DerivedRecomputeRequired()
        return _verified_from_artifact(recompute(), expected_identity, policy)
    if manifest.derivation_identity != expected_identity:
        if recompute is None:
            raise DerivedRecomputeRequired()
        return _verified_from_artifact(recompute(), expected_identity, policy)
    frame = _parse_feature_bytes(csv_bytes, manifest, policy)
    if manifest.row_count != len(frame) or manifest.column_count != len(frame.columns):
        raise DerivedIntegrityError("Master features manifest counts are invalid.")
    return VerifiedMasterFeatures(
        csv_name=Path(csv_path).name,
        file_sha256=hashlib.sha256(csv_bytes).hexdigest(),
        manifest=manifest,
        frame=frame,
        recomputed=False,
        _token=_VERIFIED_FEATURE_TOKEN,
    )


def load_master_events(
    csv_path: str | Path,
    manifest_path: str | Path,
    *,
    expected_identity: MasterDerivationIdentityV1,
    recompute: Callable[[], MasterArtifact] | None = None,
) -> MasterArtifact:
    """Strictly load the long master shape with the same sidecar checks."""

    if expected_identity.dataset != "master_events":
        raise DerivedContractError("Master events loading requires an events identity.")
    if Path(csv_path).name != "master_events.csv" or Path(manifest_path).name != "master_events.manifest.json":
        raise DerivedIntegrityError("Master events filenames are invalid.")
    csv_bytes, manifest = _load_paths(csv_path, manifest_path)
    if manifest.dataset != "master_events" or manifest.derivation_identity != expected_identity:
        if recompute is None:
            raise DerivedRecomputeRequired()
        artifact = recompute()
        if artifact.dataset != "master_events" or artifact.identity != expected_identity:
            raise DerivedIdentityMismatch("Recomputed master events identity is not current.")
        return artifact
    frame = _parse_event_bytes(csv_bytes, manifest)
    if manifest.row_count != len(frame):
        raise DerivedIntegrityError("Master events manifest counts are invalid.")
    return MasterArtifact(
        dataset="master_events",
        csv_name=Path(csv_path).name,
        manifest_name=Path(manifest_path).name,
        csv_bytes=csv_bytes,
        manifest_bytes=manifest.to_json().encode("utf-8"),
        manifest=manifest,
        _frame=frame,
    )


def assert_features_pipeline_equal(
    loaded: VerifiedMasterFeatures,
    sources: Sequence[SourceSnapshotV1],
    origins: Sequence[DateLike],
    policy: FeaturePolicyV1,
) -> None:
    """Check exact equality with direct reconstruction through shared code."""

    object.__setattr__(loaded, "_pipeline_equal", False)
    try:
        expected = make_derivation_identity(
            sources,
            policy,
            config_sha256=loaded.manifest.derivation_identity.config_sha256,
            code_sha256=loaded.manifest.derivation_identity.code_sha256,
            environment_sha256=loaded.manifest.derivation_identity.environment_sha256,
            dataset="master_features",
        )
        if expected != loaded.manifest.derivation_identity:
            raise DerivedIdentityMismatch("Pipeline inputs do not match the loaded identity.")
        actual = derive_master_features(sources, origins, policy)
        pd.testing.assert_frame_equal(loaded.frame, actual, check_exact=True, check_dtype=True)
        object.__setattr__(loaded, "_pipeline_equal", True)
    except DerivedError:
        raise
    except (AssertionError, TypeError, ValueError):
        raise PipelineEqualityError("Master features differ from direct pipeline derivation.") from None


def record_feature_consumption(run_id: str, loaded: VerifiedMasterFeatures) -> RunRecordV1:
    """Record the exact verified feature-file digest consumed by a run."""

    if not loaded.verified or not loaded.pipeline_equal:
        raise DerivedIntegrityError(
            "Only features that passed the direct pipeline-equality check may enter a run record."
        )
    try:
        return RunRecordV1(
            run_id=run_id,
            feature_file=loaded.csv_name,
            feature_file_sha256=loaded.file_sha256,
            derivation_identity=loaded.manifest.derivation_identity,
            materialization="recomputed" if loaded.recomputed else "verified_file",
        )
    except (TypeError, ValueError):
        raise DerivedContractError("Invalid feature consumption run record.") from None
