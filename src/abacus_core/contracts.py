"""Strict acquisition/archive and additive CSV envelopes; abacus-core[validation].

Public API: construct AcquisitionRequestV1(payload), AcquisitionRequestV2(payload),
ArchiveManifestV1(payload),
CsvSnapshotManifestV1(payload), CsvObservationV1(payload) or CsvReceiptV1(payload)
from JSON-shaped Python data, or use from_json(text_or_utf8_bytes). Read typed
properties and export detached data with to_dict()/to_json(). Raw dates remain canonical strings;
retrieved_at_utc is supplied as ISO text with Z/+00:00 and read as aware datetime.

Pydantic models stay private: their unchecked construction/copy APIs and raw
ValidationError.errors() can expose rejected credentials. Every public validation
failure instead raises ContractValidationError (legacy envelopes) or
CsvContractValidationError (CSV envelopes) with a fixed structured diagnostic
and no parser/validator exception context. This deliberately omits input-derived
locations, messages and counts, including arbitrary unknown field names.

CSV row envelopes consume decoded scalar/JSON cells, not CSV text. The column
constants and wire comment below specify the reader/writer contract. The reader
must resolve centrally validated declarations, invoke ALFRED normalization and
validate_events, and check normalized semantic linkage, complete pages,
payload-to-row equality, retrieval maxima, file bytes and present raw-body links.
These envelopes do not perform those checks or certify source qualification,
release truth, storage integrity, target approval or legacy result compatibility.
"""

from __future__ import annotations

import json
import re
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime
from typing import Annotated, Final, Literal, Self, TypedDict

__all__ = [
    "AcquisitionRequestV1", "AcquisitionRequestV2", "ArchiveManifestV1",
    "ContractValidationError", "ContractIssue",
]

try:
    from pydantic import (
        BaseModel,
        BeforeValidator,
        ConfigDict,
        Field,
        ValidationError,
        model_validator,
    )
except ModuleNotFoundError as error:
    if error.name != "pydantic":
        raise
    _validation_missing = True
else:
    _validation_missing = False

if _validation_missing:
    raise ImportError("Abacus contracts require validation support; install 'abacus-core[validation]'.")

from abacus_core.types import (
    AcquisitionPurpose,
    AvailabilityConvention,
    FetchOptions,
    JSONValue,
    JSONValueError,
    SelectionPurpose,
    SeriesId,
    as_json_value,
    as_series_id,
    canonical_date,
    checked_page_limit,
    checked_retries,
    checked_timeout,
    decode_json,
)
from abacus_core.provenance import (
    LocalBodyAvailability, ReceiptBodyKind, ReceiptEndpoint, ReceiptReferenceV1, ReceiptRole,
    SourceIdentityV1, SourceObservationV1, _identity_digest, _identity_text, _identity_utc, _safe_json,
)


class ContractIssue(TypedDict):
    type: Literal["invalid_contract"]
    loc: tuple[()]
    msg: str


class ContractValidationError(ValueError):
    """Input-independent public error, including the errors() representation."""

    def __init__(self) -> None:
        super().__init__("Invalid acquisition or archive contract.")

    def errors(self) -> list[ContractIssue]:
        return [{"type": "invalid_contract", "loc": (), "msg": str(self)}]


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


class _FetchOptions(_StrictModel):
    timeout: Annotated[float, BeforeValidator(checked_timeout)] = 30.0
    retries: Annotated[int, BeforeValidator(checked_retries)] = 2
    page_limit: Annotated[int, BeforeValidator(checked_page_limit)] = 100000


def _series_ids(value: object) -> tuple[SeriesId, ...]:
    narrowed = as_json_value(value)
    if not isinstance(narrowed, list) or not narrowed:
        raise ValueError("Expected a nonempty list of series identifiers.")
    ids = tuple(as_series_id(item) for item in narrowed)
    if len(set(ids)) != len(ids):
        raise ValueError("Series identifiers must be unique.")
    return ids


def _utc_timestamp(value: object) -> datetime:
    if isinstance(value, str) and re.fullmatch(
        r"[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}(?:\.[0-9]{1,6})?(?:Z|\+00:00)",
        value,
    ):
        try:
            return datetime.fromisoformat(value)
        except ValueError:
            pass
    raise ValueError("Expected an aware UTC retrieval timestamp.")


class _AcquisitionRequest(_StrictModel):
    schema_id: Literal["abacus-acquisition-request-v1"] = "abacus-acquisition-request-v1"
    provider: Literal["ALFRED"] = "ALFRED"
    purpose: SelectionPurpose = "model_v1"
    series_ids: Annotated[tuple[SeriesId, ...], BeforeValidator(_series_ids)]
    observation_start: Annotated[str, BeforeValidator(canonical_date)]
    observation_end: Annotated[str, BeforeValidator(canonical_date)]
    realtime_start: Annotated[str, BeforeValidator(canonical_date)] = "1776-07-04"
    realtime_end: Annotated[str, BeforeValidator(canonical_date)] = "9999-12-31"
    options: _FetchOptions = Field(default_factory=_FetchOptions)

    @model_validator(mode="after")
    def _ordered_bounds(self) -> Self:
        if self.observation_start > self.observation_end or self.realtime_start > self.realtime_end:
            raise ValueError("Date bounds must be ordered.")
        return self


class _AcquisitionRequestV2(_StrictModel):
    schema_id: Literal["abacus-acquisition-request-v2"] = "abacus-acquisition-request-v2"
    provider: Literal["ALFRED"] = "ALFRED"
    purpose: AcquisitionPurpose = "qualification_companions"
    series_ids: Annotated[tuple[SeriesId, ...], BeforeValidator(_series_ids)]
    observation_start: Annotated[str, BeforeValidator(canonical_date)]
    observation_end: Annotated[str, BeforeValidator(canonical_date)]
    realtime_start: Annotated[str, BeforeValidator(canonical_date)] = "1776-07-04"
    realtime_end: Annotated[str, BeforeValidator(canonical_date)] = "9999-12-31"
    options: _FetchOptions = Field(default_factory=_FetchOptions)

    @model_validator(mode="after")
    def _scope(self) -> Self:
        if self.purpose != "qualification_companions":
            raise ValueError("Acquisition request purpose is out of scope.")
        if (self.realtime_start, self.realtime_end) != ("1776-07-04", "9999-12-31"):
            raise ValueError("Qualification companions require the full realtime archive.")
        if self.observation_start > self.observation_end:
            raise ValueError("Date bounds must be ordered.")
        return self


class _ArchiveManifest(_StrictModel):
    schema_id: Literal["abacus-archive-manifest-v1"] = "abacus-archive-manifest-v1"
    request: _AcquisitionRequest
    retrieved_at_utc: Annotated[datetime, BeforeValidator(_utc_timestamp)]
    raw_observation_count: int = Field(ge=0)
    availability_convention: AvailabilityConvention = "alfred_realtime_start_next_day_utc"


def _validate[ModelT: BaseModel](model: type[ModelT], payload: object) -> ModelT:
    try:
        return model.model_validate(as_json_value(payload))
    except (ValidationError, JSONValueError):
        pass
    raise ContractValidationError() from None


@dataclass(frozen=True, init=False)
class _Envelope[ModelT: BaseModel](ABC):
    _model: ModelT = field(repr=False)

    @classmethod
    def from_json(cls, data: str | bytes) -> Self:
        try:
            payload = decode_json(data)
        except JSONValueError:
            pass
        else:
            return cls(payload)
        raise ContractValidationError() from None

    @abstractmethod
    def __init__(self, payload: object) -> None: ...

    def to_dict(self) -> dict[str, JSONValue]:
        return {key: as_json_value(value) for key, value in self._model.model_dump(mode="json").items()}

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), allow_nan=False, sort_keys=True, separators=(",", ":"))


@dataclass(frozen=True, init=False)
class AcquisitionRequestV1(_Envelope[_AcquisitionRequest]):
    """Credential-free acquisition scope; series semantics stay in the registry."""

    def __init__(self, payload: object) -> None:
        object.__setattr__(self, "_model", _validate(_AcquisitionRequest, payload))

    @property
    def schema_id(self) -> Literal["abacus-acquisition-request-v1"]:
        return self._model.schema_id

    @property
    def provider(self) -> Literal["ALFRED"]:
        return self._model.provider

    @property
    def purpose(self) -> SelectionPurpose:
        return self._model.purpose

    @property
    def series_ids(self) -> tuple[SeriesId, ...]:
        return self._model.series_ids

    @property
    def observation_start(self) -> str:
        return self._model.observation_start

    @property
    def observation_end(self) -> str:
        return self._model.observation_end

    @property
    def realtime_start(self) -> str:
        return self._model.realtime_start

    @property
    def realtime_end(self) -> str:
        return self._model.realtime_end

    @property
    def options(self) -> FetchOptions:
        value = self._model.options
        return FetchOptions(timeout=value.timeout, retries=value.retries, page_limit=value.page_limit)


@dataclass(frozen=True, init=False)
class AcquisitionRequestV2(_Envelope[_AcquisitionRequestV2]):
    """Credential-free qualification-companion acquisition scope."""

    def __init__(self, payload: object) -> None:
        object.__setattr__(self, "_model", _validate(_AcquisitionRequestV2, payload))

    @property
    def schema_id(self) -> Literal["abacus-acquisition-request-v2"]:
        return self._model.schema_id

    @property
    def provider(self) -> Literal["ALFRED"]:
        return self._model.provider

    @property
    def purpose(self) -> AcquisitionPurpose:
        return self._model.purpose

    @property
    def series_ids(self) -> tuple[SeriesId, ...]:
        return self._model.series_ids

    @property
    def observation_start(self) -> str:
        return self._model.observation_start

    @property
    def observation_end(self) -> str:
        return self._model.observation_end

    @property
    def realtime_start(self) -> str:
        return self._model.realtime_start

    @property
    def realtime_end(self) -> str:
        return self._model.realtime_end

    @property
    def options(self) -> FetchOptions:
        value = self._model.options
        return FetchOptions(timeout=value.timeout, retries=value.retries, page_limit=value.page_limit)


@dataclass(frozen=True, init=False)
class ArchiveManifestV1(_Envelope[_ArchiveManifest]):
    """Snapshot description, without a claim of integrity or scientific approval."""

    def __init__(self, payload: object) -> None:
        object.__setattr__(self, "_model", _validate(_ArchiveManifest, payload))

    @property
    def schema_id(self) -> Literal["abacus-archive-manifest-v1"]:
        return self._model.schema_id

    @property
    def request(self) -> AcquisitionRequestV1:
        return AcquisitionRequestV1(self._model.request.model_dump(mode="json"))

    @property
    def retrieved_at_utc(self) -> datetime:
        return self._model.retrieved_at_utc

    @property
    def raw_observation_count(self) -> int:
        return self._model.raw_observation_count

    @property
    def availability_convention(self) -> AvailabilityConvention:
        return self._model.availability_convention


__all__ += [
    "CsvSnapshotManifestV1", "CsvObservationV1", "CsvReceiptV1", "CsvContractValidationError",
    "CsvContractIssue", "CsvDeclarationReferenceV1", "CsvFileCommitmentV1", "CsvPageCountV1",
    "CsvSeriesCountV1", "CsvDateProvenanceV1", "CsvVersionsV1", "CSV_SELECTION_COLUMNS_V1",
    "CSV_MANIFEST_COLUMNS_V1", "CSV_OBSERVATION_COLUMNS_V1", "CSV_RECEIPT_COLUMNS_V1",
]

# Wire contract, prior to any reader/writer implementation:
# data/alfred/<purpose>/selection.csv -> snapshots/<acquisition_sha256>/manifest.csv
# Each snapshot also contains observations.csv and receipts.csv. Optional originals
# are data/_raw/alfred/<entity_sha256>.body, never serialized as a path in evidence.
# All CSV is UTF-8 (no BOM), LF, comma separated, QUOTE_ALL with doubled quotes and
# exactly these columns. Integers use decimal; floats use finite Python repr;
# null uses an empty cell plus raw_value_type=null. Strings (including '.') retain
# exact bytes. Observation order is requested series, date, realtime_start/end;
# receipts are requested series, metadata:0, then ascending observations page.
# JSON cells use to_json()/identity_bytes_v1; receipt timestamps use six-digit UTC Z
# text. Embedded archive time retains ArchiveManifestV1 serialization. Nullable
# receipt status/digest use empty cells. Counts exclude headers. selection schema_id
# is abacus-csv-selection-v1; snapshot_id is the full acquisition_artifact_sha256.
# Both manifest.csv schema_id and its envelope schema_id are abacus-csv-snapshot-manifest-v1.
# Reader/writer own CSV parsing, bounds, ordering, completeness and byte checks.
# Compute observations/receipts commitments AFTER those CSV bytes; finish/hash
# manifest.csv next; selection.csv binds those finished bytes. No hash cycle.
CSV_SELECTION_COLUMNS_V1: Final = ("schema_id", "snapshot_id", "manifest_sha256")
CSV_MANIFEST_COLUMNS_V1: Final = ("schema_id", "manifest_json")
CSV_OBSERVATION_COLUMNS_V1: Final = ("series", "date", "realtime_start", "realtime_end", "raw_value_type", "raw_value")
CSV_RECEIPT_COLUMNS_V1: Final = (
    "receipt_id", "series", "role", "page_index", "endpoint", "request_json", "retrieved_at_utc",
    "status_code", "body_kind", "entity_sha256", "payload_json",
)


class CsvContractIssue(TypedDict):
    type: Literal["invalid_csv_contract"]
    loc: tuple[()]
    msg: str


class CsvContractValidationError(ValueError):
    """A fixed diagnostic with no rejected inputs or underlying error context."""

    def __init__(self) -> None:
        super().__init__("Invalid CSV snapshot contract.")

    def errors(self) -> list[CsvContractIssue]:
        return [{"type": "invalid_csv_contract", "loc": (), "msg": str(self)}]


def _validate_csv[ModelT: BaseModel](model: type[ModelT], payload: object) -> ModelT:
    try:
        return model.model_validate(_safe_json(payload))
    except (ValidationError, ValueError):
        pass
    raise CsvContractValidationError() from None


@dataclass(frozen=True, init=False)
class _CsvEnvelope[ModelT: BaseModel](_Envelope[ModelT]):
    @classmethod
    def from_json(cls, data: str | bytes) -> Self:
        try:
            payload = decode_json(data)
        except JSONValueError:
            pass
        else:
            return cls(payload)
        raise CsvContractValidationError() from None


type _Digest = Annotated[str, BeforeValidator(_identity_digest)]
type _Text = Annotated[str, BeforeValidator(_identity_text)]
type _Date = Annotated[str, BeforeValidator(canonical_date)]
type _Utc = Annotated[str, BeforeValidator(_identity_utc)]
type _Id = Annotated[SeriesId, BeforeValidator(as_series_id)]


def _one(value: object) -> Literal[1]:
    if type(value) is not int or value != 1:
        raise ValueError("Expected integer one.")
    return 1


def _raw_scalar(value: object) -> str | int | float | None:
    checked = as_json_value(value)
    if checked is None or (type(checked) in (str, int, float) and isinstance(checked, (str, int, float))):
        return checked
    raise ValueError("Expected a lossless raw scalar.")


class _CsvObservation(_StrictModel):
    series: _Id
    date: _Date
    realtime_start: _Date
    realtime_end: _Date
    raw_value_type: Literal["str", "int", "float", "null"]
    raw_value: Annotated[str | int | float | None, BeforeValidator(_raw_scalar)]

    @model_validator(mode="after")
    def _scalar_tag(self) -> Self:
        expected = "null" if self.raw_value is None else type(self.raw_value).__name__
        if self.raw_value_type != expected or self.realtime_start > self.realtime_end:
            raise ValueError("Invalid raw observation shape.")
        return self


@dataclass(frozen=True, init=False)
class CsvObservationV1(_CsvEnvelope[_CsvObservation]):
    """Typed *decoded* CSV row, before central ALFRED semantic normalization.

    The future reader decodes raw_value_type without inference before this call.
    Numeric strings remain strings; this boundary does not parse provider numbers.
    """

    def __init__(self, payload: object) -> None:
        object.__setattr__(self, "_model", _validate_csv(_CsvObservation, payload))

    def to_source(self) -> SourceObservationV1:
        row = self._model
        return SourceObservationV1(row.series, row.date, row.realtime_start, row.realtime_end, row.raw_value)


class _MetadataParameters(_StrictModel):
    series_id: _Id
    file_type: Literal["json"]


class _ObservationParameters(_MetadataParameters):
    observation_start: _Date
    observation_end: _Date
    realtime_start: Literal["1776-07-04"]
    realtime_end: Literal["9999-12-31"]
    output_type: Annotated[Literal[1], BeforeValidator(_one)]
    limit: int = Field(ge=1, le=100000)
    offset: int = Field(ge=0)
    sort_order: Literal["asc"]

    @model_validator(mode="after")
    def _bounds(self) -> Self:
        if self.observation_start > self.observation_end:
            raise ValueError("Unordered observation bounds.")
        return self


class _CsvReceipt(_StrictModel):
    receipt_id: _Text
    series: _Id
    role: ReceiptRole
    page_index: int = Field(ge=0)
    endpoint: ReceiptEndpoint
    request_json: dict[str, JSONValue]
    retrieved_at_utc: _Utc
    status_code: int | None = Field(ge=200, le=299)
    body_kind: ReceiptBodyKind
    entity_sha256: _Digest | None
    payload_json: dict[str, JSONValue]

    @model_validator(mode="after")
    def _scope(self) -> Self:
        if self.receipt_id != f"{self.series}:{self.role}:{self.page_index}":
            raise ValueError("Invalid receipt identity.")
        if self.role == "metadata":
            if self.page_index != 0 or self.endpoint != "series":
                raise ValueError("Invalid metadata receipt.")
            request = _MetadataParameters.model_validate(self.request_json)
        else:
            if self.endpoint != "series/observations":
                raise ValueError("Invalid observation receipt.")
            request = _ObservationParameters.model_validate(self.request_json)
        if request.series_id != self.series:
            raise ValueError("Receipt scope mismatch.")
        if (self.body_kind == "http_entity_bytes") != (self.entity_sha256 is not None):
            raise ValueError("Receipt body commitment mismatch.")
        return self


@dataclass(frozen=True, init=False)
class CsvReceiptV1(_CsvEnvelope[_CsvReceipt]):
    """Decoded receipt columns. Local byte state is deliberately not a CSV field.

    request_json/payload_json are decoded JSON objects here, not encoded strings.
    Scope values are sanitized and never contain api_key, even a redacted one.
    A valid envelope cannot prove its payload matches unavailable provider bytes.
    """

    def __init__(self, payload: object) -> None:
        object.__setattr__(self, "_model", _validate_csv(_CsvReceipt, payload))

    def to_reference(self, *, local_body_availability: LocalBodyAvailability = "not_checked") -> ReceiptReferenceV1:
        row = self._model
        if row.body_kind == "http_entity_bytes":
            valid = local_body_availability in ("not_checked", "raw_bytes_not_distributed", "available_unverified", "verified")
        else:
            valid = local_body_availability == "not_applicable"
        if not valid:
            raise CsvContractValidationError()
        return ReceiptReferenceV1(
            receipt_id=row.receipt_id, series=row.series, role=row.role, page_index=row.page_index,
            endpoint=row.endpoint, request=row.request_json, retrieved_at_utc=row.retrieved_at_utc,
            status_code=row.status_code, body_kind=row.body_kind, entity_sha256=row.entity_sha256,
            payload=row.payload_json, local_body_availability=local_body_availability,
        )


class _CsvSource(_StrictModel):
    provider: Literal["ALFRED"] = "ALFRED"
    api_origin: Literal["https://api.stlouisfed.org/fred"] = "https://api.stlouisfed.org/fred"
    metadata_endpoint: Literal["series"] = "series"
    observations_endpoint: Literal["series/observations"] = "series/observations"
    output_type: Annotated[Literal[1], BeforeValidator(_one)] = 1
    units: Literal["lin"] = "lin"
    archive_mode: Literal["full_vintage"] = "full_vintage"
    value_semantics: Literal["native_untransformed"] = "native_untransformed"


class _DeclarationReference(_StrictModel):
    series: _Id
    declaration_sha256: _Digest


@dataclass(frozen=True, slots=True)
class CsvDeclarationReferenceV1:
    """Digest from declaration_sha256_v1 of the unchanged central declaration.

    The reader resolves this ordered reference against its validated registry and
    verifies the digest. The manifest never revalidates that declaration itself.
    """
    series: SeriesId
    declaration_sha256: str


class _FileCommitment(_StrictModel):
    sha256: _Digest
    byte_count: int = Field(ge=1)
    row_count: int = Field(ge=0)


@dataclass(frozen=True, slots=True)
class CsvFileCommitmentV1:
    sha256: str
    byte_count: int
    row_count: int


class _SnapshotFiles(_StrictModel):
    observations: _FileCommitment = Field(alias="observations.csv")
    receipts: _FileCommitment = Field(alias="receipts.csv")


class _PageCount(_StrictModel):
    page_index: int = Field(ge=0)
    offset: int = Field(ge=0)
    row_count: int = Field(ge=0)
    total_count: int = Field(ge=0)


@dataclass(frozen=True, slots=True)
class CsvPageCountV1:
    page_index: int
    offset: int
    row_count: int
    total_count: int


class _SeriesCount(_StrictModel):
    series: _Id
    metadata_receipt_count: Annotated[Literal[1], BeforeValidator(_one)] = 1
    observation_count: int = Field(ge=0)
    pages: list[_PageCount] = Field(min_length=1)


@dataclass(frozen=True, slots=True)
class CsvSeriesCountV1:
    series: SeriesId
    metadata_receipt_count: Literal[1]
    observation_count: int
    pages: tuple[CsvPageCountV1, ...]


class _CsvDateProvenance(_StrictModel):
    # This is the existing DateProvenance record, with no stronger release claim.
    raw_realtime_start_source: Literal["ALFRED date-only realtime_start"] = "ALFRED date-only realtime_start"
    precision: Literal["day"] = "day"
    known_at_policy: Literal["realtime_start + 1 calendar day at 00:00 UTC"] = "realtime_start + 1 calendar day at 00:00 UTC"
    verified_source_release_timestamp: None = None
    verified_source_release_timestamp_status: Literal["absent_unverified"] = "absent_unverified"
    scoring_truth_policy: Literal["earliest supplied archive, not certified original release"] = "earliest supplied archive, not certified original release"


class CsvDateProvenanceV1(TypedDict):
    raw_realtime_start_source: Literal["ALFRED date-only realtime_start"]
    precision: Literal["day"]
    known_at_policy: Literal["realtime_start + 1 calendar day at 00:00 UTC"]
    verified_source_release_timestamp: None
    verified_source_release_timestamp_status: Literal["absent_unverified"]
    scoring_truth_policy: Literal["earliest supplied archive, not certified original release"]


class _CsvVersions(_StrictModel):
    serializer: Literal["abacus-csv-utf8-lf-v1"] = "abacus-csv-utf8-lf-v1"
    normalizer: Literal["abacus-alfred-normalizer-v1"] = "abacus-alfred-normalizer-v1"
    observations: Literal["abacus-csv-observations-v1"] = "abacus-csv-observations-v1"
    receipts: Literal["abacus-csv-receipts-v1"] = "abacus-csv-receipts-v1"
    selection: Literal["abacus-csv-selection-v1"] = "abacus-csv-selection-v1"


class CsvVersionsV1(TypedDict):
    serializer: Literal["abacus-csv-utf8-lf-v1"]
    normalizer: Literal["abacus-alfred-normalizer-v1"]
    observations: Literal["abacus-csv-observations-v1"]
    receipts: Literal["abacus-csv-receipts-v1"]
    selection: Literal["abacus-csv-selection-v1"]


class _CsvSnapshotManifest(_StrictModel):
    schema_id: Literal["abacus-csv-snapshot-manifest-v1"] = "abacus-csv-snapshot-manifest-v1"
    archive: _ArchiveManifest
    source: _CsvSource = Field(default_factory=_CsvSource)
    declarations: list[_DeclarationReference] = Field(min_length=1)
    config_sha256: _Digest
    resource_sha256: _Digest
    source_code_sha256: _Digest
    versions: _CsvVersions = Field(default_factory=_CsvVersions)
    date_provenance: _CsvDateProvenance = Field(default_factory=_CsvDateProvenance)
    series_counts: list[_SeriesCount] = Field(min_length=1)
    files: _SnapshotFiles
    economic_content_sha256: _Digest
    acquisition_artifact_sha256: _Digest

    @model_validator(mode="after")
    def _scope(self) -> Self:
        request = self.archive.request
        if (request.realtime_start, request.realtime_end) != ("1776-07-04", "9999-12-31"):
            raise ValueError("CSV requires the native full archive.")
        ids = list(request.series_ids)
        if [row.series for row in self.declarations] != ids or [row.series for row in self.series_counts] != ids:
            raise ValueError("Ordered declaration/count scope mismatch.")
        observations = sum(row.observation_count for row in self.series_counts)
        receipts = sum(row.metadata_receipt_count + len(row.pages) for row in self.series_counts)
        if observations != self.archive.raw_observation_count or observations != self.files.observations.row_count:
            raise ValueError("Observation count mismatch.")
        if receipts != self.files.receipts.row_count:
            raise ValueError("Receipt count mismatch.")
        for series in self.series_counts:
            offset = 0
            for index, page in enumerate(series.pages):
                if (page.page_index, page.offset, page.total_count) != (index, offset, series.observation_count):
                    raise ValueError("Page count mismatch.")
                offset += page.row_count
            if offset != series.observation_count:
                raise ValueError("Page row count mismatch.")
        return self


@dataclass(frozen=True, init=False)
class CsvSnapshotManifestV1(_CsvEnvelope[_CsvSnapshotManifest]):
    """Frozen CSV envelope; acceptance is not integrity or provider proof.

    archive embeds the unchanged ArchiveManifestV1 including its request. Retrieval
    must be the maximum successful receipt UTC timestamp; the reader cross-checks
    that value and all declared counts/digests against the actual source files.
    Declaration digests reference validated central declarations; resource/source
    fingerprints bind supplied bytes, without claiming original-source access.
    Economic and acquisition identities exclude file commitments and this envelope.
    """

    def __init__(self, payload: object) -> None:
        object.__setattr__(self, "_model", _validate_csv(_CsvSnapshotManifest, payload))

    def to_dict(self) -> dict[str, JSONValue]:
        return {key: as_json_value(value) for key, value in self._model.model_dump(mode="json", by_alias=True).items()}

    @property
    def archive(self) -> ArchiveManifestV1:
        return ArchiveManifestV1(self._model.archive.model_dump(mode="json"))

    @property
    def request(self) -> AcquisitionRequestV1:
        return self.archive.request

    @property
    def schema_id(self) -> Literal["abacus-csv-snapshot-manifest-v1"]:
        return self._model.schema_id

    @property
    def source(self) -> SourceIdentityV1:
        return SourceIdentityV1()

    @property
    def declarations(self) -> tuple[CsvDeclarationReferenceV1, ...]:
        return tuple(CsvDeclarationReferenceV1(row.series, row.declaration_sha256) for row in self._model.declarations)

    @property
    def series_counts(self) -> tuple[CsvSeriesCountV1, ...]:
        return tuple(CsvSeriesCountV1(row.series, row.metadata_receipt_count, row.observation_count,
                                     tuple(CsvPageCountV1(p.page_index, p.offset, p.row_count, p.total_count) for p in row.pages))
                     for row in self._model.series_counts)

    @property
    def observations_file(self) -> CsvFileCommitmentV1:
        value = self._model.files.observations
        return CsvFileCommitmentV1(value.sha256, value.byte_count, value.row_count)

    @property
    def receipts_file(self) -> CsvFileCommitmentV1:
        value = self._model.files.receipts
        return CsvFileCommitmentV1(value.sha256, value.byte_count, value.row_count)

    @property
    def versions(self) -> CsvVersionsV1:
        value = self._model.versions
        return {"serializer": value.serializer, "normalizer": value.normalizer, "observations": value.observations,
                "receipts": value.receipts, "selection": value.selection}

    @property
    def date_provenance(self) -> CsvDateProvenanceV1:
        value = self._model.date_provenance
        return {"raw_realtime_start_source": value.raw_realtime_start_source, "precision": value.precision,
                "known_at_policy": value.known_at_policy, "verified_source_release_timestamp": value.verified_source_release_timestamp,
                "verified_source_release_timestamp_status": value.verified_source_release_timestamp_status,
                "scoring_truth_policy": value.scoring_truth_policy}

    @property
    def config_sha256(self) -> str:
        return self._model.config_sha256

    @property
    def resource_sha256(self) -> str:
        return self._model.resource_sha256

    @property
    def source_code_sha256(self) -> str:
        return self._model.source_code_sha256

    @property
    def economic_content_sha256(self) -> str:
        return self._model.economic_content_sha256

    @property
    def acquisition_artifact_sha256(self) -> str:
        return self._model.acquisition_artifact_sha256
