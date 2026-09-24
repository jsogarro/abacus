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
from collections.abc import Callable, Mapping, Sequence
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
from .temporal import (
    DateLike,
    EVENT_COLUMNS,
    events_asof_state,
    select_state_asof,
    events_with_state,
    get_temporal_sidecar,
    validate_events,
    validate_tombstone_events,
)
from .transformations import TransformationPolicy, transform_monthly
from .types import JSONValue, SeriesId, as_json_value, as_series_id, canonical_date, decode_json

__all__ = [
    "MASTER_EVENT_COLUMNS_V1",
    "MASTER_EVENT_COLUMNS_V2",
    "MASTER_EVENTS_POLICY_ID",
    "MASTER_EVENTS_POLICY_ID_V2",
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
    "MasterEventV2",
    "MasterManifestV1",
    "MasterManifestV2",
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
type PeriodSelection = Literal["origin_month", "latest_available"]
type EventState = Literal["finite", "missing", "withdrawn"]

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
MASTER_EVENT_COLUMNS_V2: Final[tuple[str, ...]] = (*MASTER_EVENT_COLUMNS_V1, "state")
MASTER_EVENTS_POLICY_ID_V2: Final[str] = "master-events-v2"
_MASTER_EVENTS_IDENTITY_SCHEMA: Final[str] = "abacus-master-events-policy-v1"
_MASTER_EVENTS_IDENTITY_SCHEMA_V2: Final[str] = "abacus-master-events-policy-v2"
_DERIVATION_SCHEMA: Final[Literal["abacus-master-derivation-identity-v1"]] = (
    "abacus-master-derivation-identity-v1"
)
_MANIFEST_SCHEMA: Final[Literal["abacus-master-manifest-v1"]] = "abacus-master-manifest-v1"
_MANIFEST_SCHEMA_V2: Final[Literal["abacus-master-manifest-v2"]] = "abacus-master-manifest-v2"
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


def _event_value(value: object) -> float | None:
    if value is None or value is pd.NA or value is pd.NaT:
        return None
    if isinstance(value, (float, np.floating)) and math.isnan(float(value)):
        return None
    if isinstance(value, (bool, np.bool_)) or not isinstance(
        value, (float, int, np.floating, np.integer)
    ):
        raise ValueError("Event value must be finite or masked")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError("Event value must be finite or masked")
    return result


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
            normalized = (
                validate_tombstone_events(events)
                if "state" in events.columns
                else validate_events(events)
            )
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
    period_selection: PeriodSelection = "origin_month"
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
        if self.period_selection == "latest_available" and (
            self.native_cadence != "M"
            or self.period_policy not in ("calendar_month", "month_end_sample")
        ):
            raise ValueError("Latest-available selection requires monthly source events")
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


class MasterEventV2(_StrictModel):
    """One release event, including an explicit finite or masked state."""

    series: _Series
    period_start: _Date
    period_end: _Date
    known_at: _Utc
    value: Annotated[float | None, BeforeValidator(_event_value)]
    version: Annotated[str, BeforeValidator(lambda value: _text(value, "version"))]
    source: _Source
    units: _Text
    adjustment: _Text
    state: EventState

    @model_validator(mode="after")
    def _state_and_interval(self) -> Self:
        if self.period_start > self.period_end:
            raise ValueError("Event period is not ordered")
        if self.state == "finite" and self.value is None:
            raise ValueError("Finite state requires a value")
        if self.state != "finite" and self.value is not None:
            raise ValueError("Missing or withdrawn state requires a masked value")
        return self


class MasterManifestV1(_StrictModel):
    """Sidecar contract binding one exact CSV to derivation inputs."""

    schema_id: Literal["abacus-master-manifest-v1", "abacus-master-manifest-v2"] = _MANIFEST_SCHEMA
    dataset: DatasetKind
    policy_id: _Policy
    derivation_identity: MasterDerivationIdentityV1
    generated_at_utc: _Utc
    fixture: StrictBool
    development_status: Literal["fixture", "provisional_development"] = "fixture"
    training_approved: StrictBool = False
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
        if self.fixture and self.development_status != "fixture":
            raise ValueError("Fixture artifacts require fixture development status")
        if not self.fixture and self.development_status == "fixture":
            raise ValueError("Non-fixture artifacts require a publication status")
        if self.training_approved:
            raise ValueError("DM1 artifacts cannot authorize model training")
        if self.dataset == "master_events" and self.schema_id == _MANIFEST_SCHEMA \
                and self.policy_id != MASTER_EVENTS_POLICY_ID:
            raise ValueError("Master events policy identity is invalid")
        return self

    def to_dict(self) -> dict[str, JSONValue]:
        value = as_json_value(self.model_dump(mode="json"))
        if not isinstance(value, dict):
            raise DerivedContractError("Invalid master manifest contract.")
        return value

    def to_json(self) -> str:
        return _canonical_json(self.to_dict()).decode("utf-8")


class MasterManifestV2(MasterManifestV1):
    """Manifest schema for stateful event rows and provisional publications."""

    schema_id: Literal["abacus-master-manifest-v2"] = _MANIFEST_SCHEMA_V2

    @model_validator(mode="after")
    def _v2_shape(self) -> Self:
        if self.dataset == "master_events" and self.policy_id != MASTER_EVENTS_POLICY_ID_V2:
            raise ValueError("Stateful master events require the v2 policy identity")
        return self


def _manifest_bytes_match(manifest: MasterManifestV1, data: bytes) -> bool:
    if manifest.to_json().encode("utf-8") == data:
        return True
    legacy = manifest.to_dict()
    legacy.pop("development_status", None)
    legacy.pop("training_approved", None)
    return _canonical_json(legacy) == data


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
        if not _manifest_bytes_match(self.manifest, self.manifest_bytes):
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


def _events_policy_hash(policy_id: str = MASTER_EVENTS_POLICY_ID) -> str:
    schema = (
        _MASTER_EVENTS_IDENTITY_SCHEMA_V2
        if policy_id == MASTER_EVENTS_POLICY_ID_V2
        else _MASTER_EVENTS_IDENTITY_SCHEMA
    )
    return hashlib.sha256(
        _canonical_json({"schema_id": schema, "policy_id": policy_id})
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
    policy_id = (
        policy.policy_id
        if policy is not None
        else (MASTER_EVENTS_POLICY_ID_V2 if _sources_have_state(checked) else MASTER_EVENTS_POLICY_ID)
    )
    policy_sha256 = _policy_hash(policy) if policy is not None else _events_policy_hash(policy_id)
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


def _source_frame(
    source: SourceSnapshotV1,
    series: str,
    *,
    origin: pd.Timestamp,
    selected_frame: pd.DataFrame | None = None,
) -> pd.DataFrame:
    if selected_frame is not None:
        return selected_frame.loc[
            selected_frame["series"].astype(str) == series, list(EVENT_COLUMNS)
        ].reset_index(drop=True)
    frame = source.events
    if "state" in frame.columns:
        try:
            frame = events_asof_state(frame, origin)
        except (TypeError, ValueError):
            raise DerivedContractError("Feature temporal selection failed.") from None
        frame = frame.loc[frame["state"] == "finite", list(EVENT_COLUMNS)].copy(deep=True)
    return frame.loc[frame["series"].astype(str) == series].reset_index(drop=True)


def _source_state_frame(source: SourceSnapshotV1) -> pd.DataFrame:
    """Return the complete finite/masked state history for one source."""

    events = source.events
    try:
        selected = events_with_state(events)
    except (TypeError, ValueError):
        raise DerivedContractError("Source temporal state is invalid.") from None
    columns = [*EVENT_COLUMNS, "state"]
    result = selected.loc[:, columns].copy(deep=True)

    # A missing-only ALFRED series has no finite frame for the shared selector
    # to anchor.  Keep those explicit tombstones in the stateful master too.
    sidecar = get_temporal_sidecar(events)
    payload = sidecar.payload if sidecar is not None else None
    tombstones = payload.get("tombstone_observations") if isinstance(payload, Mapping) else None
    if isinstance(tombstones, Sequence) and not isinstance(tombstones, (str, bytes)):
        known = {
            (
                str(row["series"]),
                pd.Timestamp(row["period_start"]),
                pd.Timestamp(row["period_end"]),
                pd.Timestamp(row["known_at"]),
                str(row["version"]),
            )
            for row in result.to_dict(orient="records")
        }
        extra: list[dict[str, object]] = []
        for raw in tombstones:
            if not isinstance(raw, Mapping):
                raise DerivedContractError("Source temporal state is invalid.")
            try:
                row = {
                    "series": raw["series"],
                    "period_start": raw["period_start"],
                    "period_end": raw["period_end"],
                    "known_at": raw["known_at"],
                    "value": None,
                    "version": raw["version"],
                    "state": raw["state"],
                }
                key = (
                    str(row["series"]),
                    pd.Timestamp(row["period_start"]),
                    pd.Timestamp(row["period_end"]),
                    pd.Timestamp(row["known_at"]),
                    str(row["version"]),
                )
            except (KeyError, TypeError, ValueError):
                raise DerivedContractError("Source temporal state is invalid.") from None
            if key not in known:
                extra.append(row)
                known.add(key)
        if extra:
            result = pd.DataFrame(
                [*result.to_dict(orient="records"), *extra], columns=columns
            )
    try:
        return validate_tombstone_events(result)
    except (TypeError, ValueError):
        raise DerivedContractError("Source temporal state is invalid.") from None


def _source_has_state(source: SourceSnapshotV1) -> bool:
    events = source.events
    if "state" in events.columns:
        return True
    try:
        sidecar = get_temporal_sidecar(events)
    except (TypeError, ValueError):
        raise DerivedContractError("Source temporal state is invalid.") from None
    if sidecar is None:
        return False
    payload = sidecar.payload
    if not isinstance(payload, Mapping):
        return False
    tombstones = payload.get("tombstone_observations")
    return isinstance(tombstones, Sequence) and not isinstance(tombstones, (str, bytes)) and bool(tombstones)


def _sources_have_state(sources: Sequence[SourceSnapshotV1]) -> bool:
    return any(_source_has_state(source) for source in _validated_sources(sources))


def _event_records(sources: Sequence[SourceSnapshotV1], *, stateful: bool = False) -> list[MasterEventV1 | MasterEventV2]:
    records: list[MasterEventV1 | MasterEventV2] = []
    for source in _validated_sources(sources):
        metadata = source.metadata
        rows = _source_state_frame(source).itertuples(index=False) if stateful else source.events.itertuples(index=False)
        for row in rows:
            series = str(getattr(row, "series"))
            metadata_item = metadata.get(series)
            if metadata_item is None:
                raise DerivedContractError("Source event has no economic metadata.")
            try:
                common = dict(
                    series=series,
                    period_start=_period_date(getattr(row, "period_start"), "period start"),
                    period_end=_period_date(getattr(row, "period_end"), "period end"),
                    known_at=_utc_text(getattr(row, "known_at"), "known_at"),
                    version=str(getattr(row, "version")),
                    source=source.source,
                    units=metadata_item.units,
                    adjustment=metadata_item.adjustment,
                )
                if stateful:
                    records.append(MasterEventV2(
                        **common,
                        value=_event_value(getattr(row, "value")),
                        state=cast(EventState, getattr(row, "state")),
                    ))
                else:
                    records.append(MasterEventV1(
                        **common,
                        value=_finite_float(getattr(row, "value"), "event value"),
                    ))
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
    seen: dict[tuple[str, str, str, str, str], MasterEventV1 | MasterEventV2] = {}
    result: list[MasterEventV1 | MasterEventV2] = []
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


def _events_frame(
    records: Sequence[MasterEventV1 | MasterEventV2], *, stateful: bool | None = None
) -> pd.DataFrame:
    stateful = any(isinstance(item, MasterEventV2) for item in records) if stateful is None else stateful
    if stateful and any(not isinstance(item, MasterEventV2) for item in records):
        raise DerivedContractError("Master event rows mix finite-only and stateful schemas.")
    columns = MASTER_EVENT_COLUMNS_V2 if stateful else MASTER_EVENT_COLUMNS_V1
    rows = []
    for item in records:
        row = {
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
        if stateful:
            row["state"] = cast(MasterEventV2, item).state
        rows.append(row)
    return pd.DataFrame(rows, columns=list(columns), dtype=object)


def derive_master_events(sources: Sequence[SourceSnapshotV1]) -> pd.DataFrame:
    """Return deterministic finite v1 or explicit-state v2 source events."""

    checked = _validated_sources(sources)
    stateful = _sources_have_state(checked)
    return _events_frame(_event_records(checked, stateful=stateful), stateful=stateful)


def _latest_completed_state(
    source: SourceSnapshotV1,
    series: str,
    origin: pd.Timestamp,
    *,
    selected_state: pd.DataFrame | None = None,
) -> pd.Series[float] | None:
    if selected_state is None:
        try:
            snapshot = events_asof_state(source.events, origin)
        except (TypeError, ValueError):
            raise DerivedContractError("Feature temporal selection failed.") from None
    else:
        snapshot = selected_state
    candidates = snapshot.loc[
        (snapshot["series"].astype(str) == series)
        & (snapshot["period_end"] <= origin)
    ].sort_values(["period_end", "period_start", "known_at", "version"])
    if candidates.empty:
        return None
    return candidates.iloc[-1]


def _missing_level_record(
    source: SourceSnapshotV1,
    item: FeatureSeriesPolicyV1,
    origin: pd.Timestamp,
    row: pd.Series[float] | None,
) -> dict[str, object]:
    if row is None:
        period_start: object = origin.replace(day=1)
        period_end: object = origin
        known_at: object = None
        version: object = None
        observed_span = 0
        coverage = "observed_count_and_span_not_assumed_completeness"
    else:
        period_start = row["period_start"]
        period_end = row["period_end"]
        known_at = row["known_at"]
        version = row["version"]
        observed_span = max(
            0,
            (
                _timestamp(period_end, "feature period end")
                - _timestamp(period_start, "feature period start")
            ).days
            + 1,
        )
        state = str(row["state"])
        coverage = f"missing_state_{state}"
    return dict(
        source=source.source,
        units=item.units,
        adjustment=item.adjustment,
        value=None,
        period_start=_optional_period(period_start, "feature period start"),
        period_end=_optional_period(period_end, "feature period end"),
        known_at=_optional_timestamp(known_at, "feature known_at"),
        version=_optional_version(version),
        economic_age_days=(
            None if period_end is None else (origin.date() - date_from_iso(_period_date(period_end, "feature period end"))).days
        ),
        release_age_days=(
            None if known_at is None else (origin - _timestamp(known_at, "feature known_at")).days
        ),
        missing=True,
        observed_count=0,
        observed_span_days=observed_span,
        coverage=coverage,
    )


def _level_record(
    source: SourceSnapshotV1,
    item: FeatureSeriesPolicyV1,
    origin: pd.Timestamp,
    *,
    selected_frame: pd.DataFrame | None = None,
    selected_state: pd.DataFrame | None = None,
) -> dict[str, object]:
    if item.period_selection == "latest_available" and item.native_cadence == "M":
        latest = _latest_completed_state(
            source, item.series, origin, selected_state=selected_state
        )
        if latest is None or str(latest["state"]) != "finite":
            return _missing_level_record(source, item, origin, latest)
        period_start = _period_date(latest["period_start"], "feature period start")
        period_end = _period_date(latest["period_end"], "feature period end")
        known_at = _utc_text(latest["known_at"], "feature known_at")
        return dict(
            source=source.source,
            units=item.units,
            adjustment=item.adjustment,
            value=_optional_number(latest["value"]),
            period_start=period_start,
            period_end=period_end,
            known_at=known_at,
            version=_optional_version(latest["version"]),
            economic_age_days=(origin.date() - date_from_iso(period_end)).days,
            release_age_days=(origin - _timestamp(known_at, "feature known_at")).days,
            missing=False,
            observed_count=1,
            observed_span_days=(pd.Timestamp(period_end) - pd.Timestamp(period_start)).days + 1,
            coverage="observed_count_and_span_not_assumed_completeness",
        )
    frame = _source_frame(
        source, item.series, origin=origin, selected_frame=selected_frame
    )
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
    *,
    numerator: pd.Series[float] | None = None,
    missing_reason: str = "missing_numerator",
) -> dict[str, object]:
    lag = 1 if kind == "mom" else 12
    if numerator is None:
        period = origin.to_period("M")
        numerator_start: object = period.start_time
        numerator_end: object = origin
        numerator_known_at: object = None
        numerator_version: object = None
        numerator_value: object = None
    else:
        numerator_start = numerator["period_start"]
        numerator_end = numerator["period_end"]
        numerator_known_at = numerator["known_at"]
        numerator_version = numerator["version"]
        numerator_value = None
    denominator = _timestamp(numerator_start, "numerator period start").to_period("M") - lag
    return dict(
        source=source.source,
        units="fraction",
        adjustment=item.adjustment,
        value=None,
        period_start=_optional_period(numerator_start, "derived period start"),
        period_end=_optional_period(numerator_end, "derived period end"),
        known_at=None,
        version=_optional_version(numerator_version),
        numerator_period_start=_optional_period(numerator_start, "numerator period start"),
        numerator_period_end=_optional_period(numerator_end, "numerator period end"),
        numerator_known_at=_optional_timestamp(numerator_known_at, "numerator known_at"),
        numerator_version=_optional_version(numerator_version),
        numerator_value=_optional_number(numerator_value),
        denominator_period_start=denominator.start_time.date().isoformat(),
        denominator_period_end=denominator.end_time.normalize().date().isoformat(),
        denominator_known_at=None,
        denominator_version=None,
        denominator_value=None,
        economic_age_days=None,
        release_age_days=None,
        missing=True,
        missing_reason=missing_reason,
        coverage=missing_reason,
    )


def _change_record(
    source: SourceSnapshotV1,
    item: FeatureSeriesPolicyV1,
    origin: pd.Timestamp,
    kind: Literal["mom", "yoy"],
    *,
    selected_frame: pd.DataFrame | None = None,
    selected_state: pd.DataFrame | None = None,
) -> dict[str, object]:
    frame = _source_frame(
        source, item.series, origin=origin, selected_frame=selected_frame
    )
    transform_policy = TransformationPolicy(
        series=item.series,
        monthly_level=f"{item.series}__level",
        mom_fraction=f"{item.series}__mom",
        yoy_fraction=f"{item.series}__yoy",
        native_units=item.units,
        seasonal_adjustment=item.adjustment,
    )
    output = "mom_fraction" if kind == "mom" else "yoy_fraction"
    latest_state: pd.Series[float] | None = None
    target_period_end = origin
    if item.period_selection == "latest_available":
        latest_state = _latest_completed_state(
            source, item.series, origin, selected_state=selected_state
        )
        if latest_state is None:
            return _missing_change_record(source, item, origin, kind)
        if str(latest_state["state"]) != "finite":
            return _missing_change_record(
                source,
                item,
                origin,
                kind,
                numerator=latest_state,
                missing_reason=f"missing_{latest_state['state']}_numerator",
            )
        target_period_end = _timestamp(latest_state["period_end"], "latest period end")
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
    matches = transformed.loc[transformed["period_end"] == target_period_end]
    if matches.empty:
        return _missing_change_record(
            source, item, origin, kind, numerator=latest_state if latest_state is not None else None
        )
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
    *,
    selected_sources: Mapping[str, SourceSnapshotV1] | None = None,
    prepared_states: Mapping[tuple[str, str], pd.DataFrame] | None = None,
) -> dict[str, object]:
    # The lookup below is by declared series metadata, so no event table is
    # joined to another master table during reconstruction.  ``prepared_states``
    # holds each source's stateful history validated once by the caller; per
    # origin selection then runs the shared selector without re-validation.
    selected = selected_sources
    if selected is None:
        selected = {}
        for item in policy.series:
            matches = [
                source
                for source in _validated_sources(sources)
                if item.series in source.metadata
            ]
            if len(matches) != 1:
                raise DerivedContractError("Feature policy series has no unique source snapshot.")
            selected[item.series] = matches[0]
    source_items: dict[tuple[str, str], list[FeatureSeriesPolicyV1]] = {}
    for item in policy.series:
        source = selected[item.series]
        source_items.setdefault((source.source, source.snapshot_id), []).append(item)
    source_views: dict[
        tuple[str, str], tuple[pd.DataFrame, pd.DataFrame | None]
    ] = {}
    for key, items in source_items.items():
        source = selected[items[0].series]
        try:
            prepared = prepared_states.get(key) if prepared_states is not None else None
            state: pd.DataFrame | None
            if prepared is not None:
                events = prepared
                state = select_state_asof(prepared, origin)
            else:
                events = source.events
                needs_state = "state" in events.columns or any(
                    item.period_selection == "latest_available" for item in items
                )
                state = events_asof_state(events, origin) if needs_state else None
        except (TypeError, ValueError):
            raise DerivedContractError("Feature temporal selection failed.") from None
        if state is None:
            selected_frame = events
        else:
            selected_frame = state.loc[
                state["state"].eq("finite"), list(EVENT_COLUMNS)
            ].copy(deep=True)
        source_views[key] = (selected_frame, state)
    row: dict[str, object] = {"origin": origin.date().isoformat(), "policy_id": policy.policy_id}
    for item in policy.series:
        source = selected[item.series]
        selected_frame, selected_state = source_views[(source.source, source.snapshot_id)]
        if item.include_level:
            values = _level_record(
                source,
                item,
                origin,
                selected_frame=selected_frame,
                selected_state=selected_state,
            )
            for name, value in zip(_level_column_names(item.series), values.values(), strict=True):
                row[name] = value
        for kind, included in (("mom", item.include_mom), ("yoy", item.include_yoy)):
            if included:
                kind_value = cast(Literal["mom", "yoy"], kind)
                values = _change_record(
                    source,
                    item,
                    origin,
                    kind_value,
                    selected_frame=selected_frame,
                    selected_state=selected_state,
                )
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
    checked = _validated_sources(sources)
    selected = _sources_for_policy(checked, policy)
    selected_sources = {
        item.series: next(source for source in selected if item.series in source.metadata)
        for item in policy.series
    }
    origin_values = _origins(origins)
    # Validate each stateful source history once; the snapshot carrier already
    # normalized it, and ``events`` hands back one defensive copy per source.
    prepared_states: dict[tuple[str, str], pd.DataFrame] = {}
    for source in selected:
        events = source.events
        if "state" in events.columns:
            prepared_states[(source.source, source.snapshot_id)] = events
    rows = [
        _feature_row(
            checked,
            policy,
            origin,
            selected_sources=selected_sources,
            prepared_states=prepared_states,
        )
        for origin in origin_values
    ]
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
_EVENT_COLUMN_SPECS_V2: Final[tuple[ColumnSpecV1, ...]] = (
    *(
        ColumnSpecV1(name=item.name, kind="nullable_float")
        if item.name == "value"
        else item
        for item in _EVENT_COLUMN_SPECS
    ),
    ColumnSpecV1(name="state", kind="text"),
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


def _row_from_event(item: MasterEventV1 | MasterEventV2) -> dict[str, object]:
    row: dict[str, object] = {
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
    if isinstance(item, MasterEventV2):
        row["state"] = item.state
    return row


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


def _coverage_for_event_frames(
    frames: Sequence[pd.DataFrame], *, declared_series: Sequence[str] = ()
) -> tuple[CoverageRecordV1, ...]:
    counts: dict[str, list[int]] = {}
    for series in declared_series:
        counts.setdefault(series, [0, 0])
    for frame in frames:
        for row in frame.itertuples(index=False):
            series = str(getattr(row, "series"))
            state = getattr(row, "state", "finite")
            entry = counts.setdefault(series, [0, 0])
            entry[0] += 1
            if state == "finite":
                entry[1] += 1
    return tuple(
        CoverageRecordV1(
            series=series,
            metric="events",
            total_rows=total,
            available_rows=available,
            missing_rows=total - available,
        )
        for series, (total, available) in sorted(counts.items())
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


def _verify_manifest_coverage(
    manifest: MasterManifestV1,
    frame: pd.DataFrame,
    policy: FeaturePolicyV1 | None = None,
) -> None:
    if manifest.dataset == "master_events":
        expected = _coverage_for_event_frames(
            (frame,),
            declared_series=tuple(
                item.series for item in manifest.coverage if item.metric == "events"
            ),
        )
    elif policy is not None:
        expected = _coverage_for_features(frame, policy)
    else:
        raise DerivedContractError("Feature coverage verification requires a policy.")
    if manifest.coverage != expected:
        raise DerivedIntegrityError("Master manifest coverage does not match loaded rows.")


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
    manifest_v2: bool = False,
    development_status: Literal["fixture", "provisional_development"] = "fixture",
    training_approved: bool = False,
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
        manifest_model = MasterManifestV2 if manifest_v2 else MasterManifestV1
        manifest = manifest_model(
            dataset=dataset,
            policy_id=identity.policy_id,
            derivation_identity=identity,
            generated_at_utc=generated_at_utc,
            fixture=fixture,
            development_status=development_status,
            training_approved=training_approved,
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


def _event_records_from_frame(frame: pd.DataFrame) -> list[MasterEventV1 | MasterEventV2]:
    stateful = tuple(frame.columns) == MASTER_EVENT_COLUMNS_V2
    if not stateful and tuple(frame.columns) != MASTER_EVENT_COLUMNS_V1:
        raise DerivedContractError("Master event columns are invalid.")
    result: list[MasterEventV1 | MasterEventV2] = []
    for row in frame.to_dict(orient="records"):
        try:
            result.append((MasterEventV2 if stateful else MasterEventV1).model_validate(row))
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
    """Build detached finite v1 or state-preserving v2 master-event bytes."""

    checked = _validated_sources(sources)
    stateful = _sources_have_state(checked)
    identity = make_derivation_identity(
        checked,
        config_sha256=config_sha256,
        code_sha256=code_sha256,
        environment_sha256=environment_sha256,
        dataset="master_events",
    )
    frame = derive_master_events(checked)
    declared_series = tuple(item.series for source in checked for item in source.series)
    return _artifact(
        dataset="master_events",
        frame=frame,
        columns=_EVENT_COLUMN_SPECS_V2 if stateful else _EVENT_COLUMN_SPECS,
        identity=identity,
        generated_at_utc=_generated_at(generated_at_utc),
        fixture=fixture,
        coverage=_coverage_for_event_frames((frame,), declared_series=declared_series),
        csv_name="master_events.csv",
        manifest_name="master_events.manifest.json",
        manifest_v2=stateful,
        development_status="fixture" if fixture else "provisional_development",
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
        manifest_v2=not fixture,
        development_status="fixture" if fixture else "provisional_development",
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
    if manifest.schema_id == _MANIFEST_SCHEMA_V2:
        expected_columns = MASTER_EVENT_COLUMNS_V2
        expected_specs = _EVENT_COLUMN_SPECS_V2
        expected_policy = MASTER_EVENTS_POLICY_ID_V2
        stateful = True
    else:
        expected_columns = MASTER_EVENT_COLUMNS_V1
        expected_specs = _EVENT_COLUMN_SPECS
        expected_policy = MASTER_EVENTS_POLICY_ID
        stateful = False
    if (
        tuple(manifest.columns) != expected_columns
        or tuple(manifest.column_specs) != expected_specs
        or manifest.policy_id != expected_policy
    ):
        raise DerivedIntegrityError("Master event schema is invalid.")
    rows = _read_csv_rows(data, manifest.column_specs)
    records: list[MasterEventV1 | MasterEventV2] = []
    for row in rows:
        values = {
            spec.name: _parse_wire(spec.kind, cell)
            for spec, cell in zip(manifest.column_specs, row, strict=True)
        }
        try:
            records.append((MasterEventV2 if stateful else MasterEventV1).model_validate(values))
        except (TypeError, ValueError):
            raise DerivedIntegrityError("Master event row is invalid.") from None
    frame = _events_frame(records, stateful=stateful)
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
        if "development_status" not in normalized:
            normalized["development_status"] = (
                "fixture" if normalized.get("fixture") is True else "provisional_development"
            )
        normalized.setdefault("training_approved", False)
        schema_id = payload.get("schema_id")
        manifest_model = MasterManifestV2 if schema_id == _MANIFEST_SCHEMA_V2 else MasterManifestV1
        manifest = manifest_model.model_validate(normalized)
    except (TypeError, ValueError):
        raise DerivedIntegrityError("Master manifest is invalid.") from None
    if not _manifest_bytes_match(manifest, data):
        raise DerivedIntegrityError("Master manifest is not canonical.")
    return manifest


def _load_paths(
    csv_path: str | Path, manifest_path: str | Path
) -> tuple[bytes, MasterManifestV1, bytes]:
    try:
        csv_bytes = Path(csv_path).read_bytes()
        manifest_bytes = Path(manifest_path).read_bytes()
        manifest = _read_manifest(manifest_bytes)
    except (OSError, DerivedError):
        raise
    except (TypeError, ValueError):
        raise DerivedIntegrityError("Master artifact could not be read.") from None
    if hashlib.sha256(csv_bytes).hexdigest() != manifest.file_sha256:
        raise DerivedIntegrityError("Master CSV commitment does not match its sidecar.")
    if manifest.row_count < 0:
        raise DerivedIntegrityError("Master row count is invalid.")
    return csv_bytes, manifest, manifest_bytes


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
    _verify_manifest_coverage(artifact.manifest, frame, policy)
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
    csv_bytes, manifest, manifest_bytes = _load_paths(csv_path, manifest_path)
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
    _verify_manifest_coverage(manifest, frame, policy)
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
    csv_bytes, manifest, manifest_bytes = _load_paths(csv_path, manifest_path)
    if manifest.dataset != "master_events" or manifest.derivation_identity != expected_identity:
        if recompute is None:
            raise DerivedRecomputeRequired()
        artifact = recompute()
        if artifact.dataset != "master_events" or artifact.identity != expected_identity:
            raise DerivedIdentityMismatch("Recomputed master events identity is not current.")
        frame = _parse_event_bytes(artifact.csv_bytes, artifact.manifest)
        if artifact.manifest.row_count != len(frame):
            raise DerivedIntegrityError("Recomputed master events row count is invalid.")
        _verify_manifest_coverage(artifact.manifest, frame)
        return artifact
    frame = _parse_event_bytes(csv_bytes, manifest)
    if manifest.row_count != len(frame):
        raise DerivedIntegrityError("Master events manifest counts are invalid.")
    _verify_manifest_coverage(manifest, frame)
    return MasterArtifact(
        dataset="master_events",
        csv_name=Path(csv_path).name,
        manifest_name=Path(manifest_path).name,
        csv_bytes=csv_bytes,
        manifest_bytes=manifest_bytes,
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
