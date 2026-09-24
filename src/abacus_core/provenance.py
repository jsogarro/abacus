"""Legacy fingerprints plus pure versioned CSV identity projections.

These captures retain the legacy normalization rules, including missing/raw world
records. They neither validate finite events nor certify a provenance policy.

EconomicContentV1, AcquisitionArtifactV1 and DerivationIdentityV1 define distinct
acyclic identities. Their projections consume validated semantic records. Carrier
scalar checks do not independently establish normalized raw/event linkage, page
completeness, payload-to-row equality, raw-body/payload linkage, qualification or
a fit. The reader owns those checks using the existing central validators.
Imports remain stdlib-only; Pydantic and scientific types are type-checking only.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from datetime import datetime
from typing import TYPE_CHECKING, Literal, NotRequired, Protocol, SupportsIndex, SupportsInt, TypedDict, TypeGuard

from .types import AvailabilityConvention, Cadence, JSONValue, SeriesId, as_json_value, as_series_id, canonical_date

if TYPE_CHECKING:
    from .alfred_types import RawObservation
    from .contracts import AcquisitionRequestV1
    from .series import SeriesDeclaration

__all__ = [
    "canonical_hash", "capture_panel", "capture_edges", "PanelData", "PanelCapture",
    "RecordRows", "RecordSource", "ListConvertible", "EdgeIndex", "EdgeCapture", "EdgeInteger",
    "SourceObservationV1", "SourceMetadataV1", "SourceIdentityV1", "ReceiptReferenceV1",
    "ReceiptBodyKind", "LocalBodyAvailability", "ReceiptRole", "ReceiptEndpoint",
    "EconomicObservationV1", "EconomicContentV1", "AcquisitionArtifactV1", "DerivationIdentityV1",
    "IdentityValidationError", "identity_bytes_v1", "economic_content_projection_v1",
    "acquisition_artifact_projection_v1", "derivation_identity_projection_v1",
    "economic_content_sha256_v1", "acquisition_artifact_sha256_v1", "derivation_identity_sha256_v1",
    "declaration_sha256_v1",
]


class RecordRows(Protocol):
    """The sortable row collection returned by a dataframe-like record source."""

    def sort(self, *, key: Callable[[object], str]) -> None: ...


class RecordSource(Protocol):
    """A dataframe-like source retaining its complete, possibly missing records."""

    def to_dict(self, orient: Literal["records"], /) -> RecordRows: ...


class PanelData(TypedDict):
    time_index: Iterable[object]
    node_names: Iterable[object]
    node_class: Iterable[object]
    X: object
    feature_policy: NotRequired[object]
    source_events: NotRequired[RecordSource | None]
    world_events: NotRequired[RecordSource | None]


class _PanelMetadata(TypedDict):
    node_names: list[object]
    node_class: list[object]
    feature_policy: object
    origins: list[str]


class PanelCapture(_PanelMetadata):
    input_hash: str
    world_hash: str


class ListConvertible[T](Protocol):
    """The shared numpy/tensor duck interface; no tensor engine is imported."""

    def tolist(self) -> T: ...


type EdgeInteger = str | bytes | bytearray | SupportsInt | SupportsIndex


class EdgeIndex(Protocol):
    @property
    def T(self) -> ListConvertible[Iterable[Iterable[EdgeInteger]]]: ...


class EdgeCapture[Fold, Mode](TypedDict):
    fold: Fold
    graph_mode: Mode
    edges: list[list[int]]
    relation_counts: dict[str, int]
    topology_hash: str
    topology_scope: str


def _is_dict(value: object) -> TypeGuard[dict[object, object]]:
    return isinstance(value, dict)


def _is_sequence(value: object) -> TypeGuard[list[object] | tuple[object, ...]]:
    return isinstance(value, (list, tuple))


def _tolist(value: object) -> object:
    method: object = getattr(value, "tolist")
    if not callable(method):
        raise TypeError(f"'{type(method).__name__}' object is not callable")
    result: object = method()
    return result


def _normalize(item: object) -> JSONValue:
    if _is_dict(item):
        return {str(key): _normalize(value) for key, value in item.items()}
    if _is_sequence(item):
        return [_normalize(value) for value in item]
    if hasattr(item, "tolist"):
        return _normalize(_tolist(item))
    if isinstance(item, float) and not math.isfinite(item):
        return {"nonfinite": str(item)}
    if item is None or isinstance(item, (str, int, float, bool)):
        return item
    return str(item)


def canonical_hash(value: object) -> str:
    """Hash the legacy normalized JSON, preserving its coercions and ordering."""
    payload = json.dumps(_normalize(value), sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(payload.encode()).hexdigest()


def capture_panel(data: PanelData) -> PanelCapture:
    """Capture model inputs separately from the order-independent native world."""
    origins = [str(value) for value in data["time_index"]]
    panel: _PanelMetadata = dict(
        node_names=list(data["node_names"]), node_class=list(data["node_class"]),
        feature_policy=data.get("feature_policy", "unspecified"), origins=origins,
    )
    world = data.get("world_events", data.get("source_events"))
    if world is None:
        raise ValueError("Source events are required for world provenance")
    rows = world.to_dict("records")
    rows.sort(key=canonical_hash)
    return {
        **panel,
        "input_hash": canonical_hash(dict(**panel, X=data["X"])),
        "world_hash": canonical_hash(rows),
    }


def capture_edges[Fold, Mode](
    edges: tuple[EdgeIndex, ListConvertible[Iterable[EdgeInteger]]],
    fold: Fold,
    graph_mode: Mode,
    node_names: object,
) -> EdgeCapture[Fold, Mode]:
    """Capture the supplied graph, retaining legacy integer conversion and zip."""
    ei, et = edges
    triples = sorted([int(s), int(t), int(r)] for (s, t), r in zip(ei.T.tolist(), et.tolist()))
    counts: dict[str, int] = {}
    for _, _, relation in triples:
        counts[str(relation)] = counts.get(str(relation), 0) + 1
    return dict(
        fold=fold, graph_mode=graph_mode, edges=triples, relation_counts=counts,
        topology_hash=canonical_hash(dict(node_names=node_names, edges=triples)),
        topology_scope="supplied relation graph; learned adjacency varies by forward pass" if graph_mode == "learned"
        else "graph supplied to training; layer self-loops are implicit",
    )


# The v1 projections below are independent of the three legacy algorithms above.
# They consume centrally validated source/event/policy records, not raw provider
# claims. Scalar checks here establish a wire representation, not event semantics,
# release truth, archive completeness, storage integrity or an executed fit.
type ReceiptBodyKind = Literal["http_entity_bytes", "unavailable_legacy_json", "withheld_sensitive_entity"]
type LocalBodyAvailability = Literal[
    "not_checked", "raw_bytes_not_distributed", "available_unverified", "verified", "not_applicable"
]
type ReceiptRole = Literal["metadata", "observations"]
type ReceiptEndpoint = Literal["series", "series/observations"]


class IdentityValidationError(ValueError):
    def __init__(self) -> None:
        super().__init__("Invalid CSV identity input.")


def _identity_text(value: str) -> str:
    if type(value) is not str or not value or any(ord(char) < 32 for char in value):
        raise IdentityValidationError()
    return value


def _identity_date(value: str) -> str:
    try:
        return canonical_date(value)
    except ValueError:
        pass
    raise IdentityValidationError() from None


def _identity_utc(value: str) -> str:
    """UTC text at microsecond precision; Z and +00:00 have identical identity."""
    if type(value) is str and re.fullmatch(
        r"[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}(?:\.[0-9]{1,6})?(?:Z|\+00:00)", value
    ):
        try:
            return datetime.fromisoformat(value).isoformat(timespec="microseconds").replace("+00:00", "Z")
        except ValueError:
            pass
    raise IdentityValidationError() from None


def _identity_digest(value: str) -> str:
    if type(value) is not str or re.fullmatch(r"[0-9a-f]{64}", value) is None:
        raise IdentityValidationError()
    return value


def _identity_integer(value: int) -> int:
    if type(value) is not int or value < 0:
        raise IdentityValidationError()
    return value


def _identity_series(value: str) -> SeriesId:
    try:
        return as_series_id(value)
    except ValueError:
        pass
    raise IdentityValidationError() from None


def _safe_json(value: object) -> JSONValue:
    """Reject credential-shaped evidence; never redact/relabel original bytes.

    Inputs must already be the client's sanitized evidence. No credential is read
    here, so this cannot detect an arbitrary unknown secret embedded in prose.
    """
    result = as_json_value(value)

    def visit(item: JSONValue) -> None:
        if isinstance(item, str):
            if re.search(r"(?:api[_-]?key|(?:access[_-]?)?token|authorization|password|secret)\s*[:=]"
                         r"|https?://[^/\s]*@", item, re.IGNORECASE):
                raise IdentityValidationError()
        elif isinstance(item, list):
            for child in item:
                visit(child)
        elif isinstance(item, dict):
            for key, child in item.items():
                if re.sub(r"[^a-z]", "", key.lower()) in {
                    "apikey", "authorization", "proxyauthorization", "token", "accesstoken",
                    "password", "secret", "cookie", "setcookie", "headers", "requestheaders",
                }:
                    raise IdentityValidationError()
                visit(key)
                visit(child)

    visit(result)
    return result


def _safe_object(value: object) -> dict[str, JSONValue]:
    result = _safe_json(value)
    if not isinstance(result, dict):
        raise IdentityValidationError()
    return result


@dataclass(frozen=True, slots=True)
class SourceObservationV1:
    """Lossless raw scalar carrier; ALFRED normalization still validates history."""

    series: SeriesId
    date: str
    realtime_start: str
    realtime_end: str
    raw_value: str | int | float | None

    def to_raw_observation(self) -> RawObservation:
        return {"series": self.series, "date": self.date, "realtime_start": self.realtime_start,
                "realtime_end": self.realtime_end, "value": self.raw_value}


@dataclass(frozen=True, slots=True)
class SourceMetadataV1:
    """Economic subset of a centrally validated declaration/metadata match.

    Excludes qualification/status/notes and configuration policy. The reader must
    validate provider metadata against the declaration before constructing this.
    """

    series: SeriesId
    native_cadence: Cadence
    units: str
    seasonal_adjustment: str
    period_policy: str
    availability_convention: AvailabilityConvention

    @classmethod
    def from_declaration(cls, declaration: SeriesDeclaration) -> SourceMetadataV1:
        return cls(as_series_id(declaration["id"]), declaration["native_cadence"], declaration["units"],
                   declaration["seasonal_adjustment"], declaration["period_policy"],
                   declaration["availability_convention"])


@dataclass(frozen=True, slots=True)
class SourceIdentityV1:
    provider: Literal["ALFRED"] = "ALFRED"
    api_origin: Literal["https://api.stlouisfed.org/fred"] = "https://api.stlouisfed.org/fred"
    metadata_endpoint: Literal["series"] = "series"
    observations_endpoint: Literal["series/observations"] = "series/observations"
    output_type: Literal[1] = 1
    units: Literal["lin"] = "lin"
    archive_mode: Literal["full_vintage"] = "full_vintage"
    value_semantics: Literal["native_untransformed"] = "native_untransformed"

    def to_dict(self) -> dict[str, JSONValue]:
        return {"provider": self.provider, "api_origin": self.api_origin,
                "metadata_endpoint": self.metadata_endpoint, "observations_endpoint": self.observations_endpoint,
                "output_type": self.output_type, "units": self.units, "archive_mode": self.archive_mode,
                "value_semantics": self.value_semantics}


@dataclass(frozen=True, slots=True, init=False)
class ReceiptReferenceV1:
    """Historical evidence commitment, with separate *local* verification state.

    There are no response bytes or credential fields. ``verified`` is set only by
    a reader after digest AND strict typed decoded-payload equality checks. Missing
    original bytes retain http_entity_bytes plus their recorded digest. Legacy and
    withheld references have no digest and use not_applicable, never an upgrade.
    """

    receipt_id: str
    series: SeriesId
    role: ReceiptRole
    page_index: int
    endpoint: ReceiptEndpoint
    retrieved_at_utc: str
    status_code: int | None
    body_kind: ReceiptBodyKind
    entity_sha256: str | None
    local_body_availability: LocalBodyAvailability
    _request: dict[str, JSONValue] = field(repr=False)
    _payload: dict[str, JSONValue] = field(repr=False)

    def __init__(self, *, receipt_id: str, series: SeriesId, role: ReceiptRole, page_index: int,
                 endpoint: ReceiptEndpoint, request: dict[str, JSONValue], retrieved_at_utc: str,
                 status_code: int | None, body_kind: ReceiptBodyKind, entity_sha256: str | None,
                 payload: dict[str, JSONValue], local_body_availability: LocalBodyAvailability = "not_checked") -> None:
        object.__setattr__(self, "receipt_id", receipt_id)
        object.__setattr__(self, "series", series)
        object.__setattr__(self, "role", role)
        object.__setattr__(self, "page_index", page_index)
        object.__setattr__(self, "endpoint", endpoint)
        object.__setattr__(self, "retrieved_at_utc", retrieved_at_utc)
        object.__setattr__(self, "status_code", status_code)
        object.__setattr__(self, "body_kind", body_kind)
        object.__setattr__(self, "entity_sha256", entity_sha256)
        object.__setattr__(self, "local_body_availability", local_body_availability)
        object.__setattr__(self, "_request", _safe_object(request))
        object.__setattr__(self, "_payload", _safe_object(payload))

    @property
    def request(self) -> dict[str, JSONValue]:
        return _safe_object(self._request)

    @property
    def payload(self) -> dict[str, JSONValue]:
        return _safe_object(self._payload)


@dataclass(frozen=True, slots=True)
class EconomicObservationV1:
    """Projection of validated events, or centrally normalized ordinary missing.

    Inclusive economic dates and UTC effective availability are explicit inputs;
    this class does not calculate intervals or invent a release timestamp.
    native_value is the normalizer's finite binary64 value, or None for missing.
    """

    source: SourceObservationV1
    period_start: str
    period_end: str
    version: str
    effective_available_at_utc: str
    native_value: float | None


@dataclass(frozen=True, slots=True)
class EconomicContentV1:
    series: tuple[SourceMetadataV1, ...]
    observations: tuple[EconomicObservationV1, ...]


@dataclass(frozen=True, slots=True)
class AcquisitionArtifactV1:
    request: AcquisitionRequestV1
    source: SourceIdentityV1
    receipts: tuple[ReceiptReferenceV1, ...]


@dataclass(frozen=True, slots=True)
class DerivationIdentityV1:
    """References actual validated policy/code/environment content, never a fit.

    Policy digests refer to the caller's existing canonical policy records. There
    are no defaults, approval flags, new transform definitions or policy validator.
    Ordered panel and actual UTC origins remain order-sensitive.
    """

    economic_content_sha256: str
    transform_sha256: str
    target_sha256: str
    timing_sha256: str
    source_policy_sha256: str
    ordered_panel: tuple[SeriesId, ...]
    origins_utc: tuple[str, ...]
    config_sha256: str
    resource_sha256: str
    code_sha256: str
    environment_sha256: str


def identity_bytes_v1(projection: dict[str, JSONValue]) -> bytes:
    """UTF-8 JSON, sorted keys, ASCII escapes, compact separators, no NaN/Inf.

    JSON scalars retain their exact type (notably bool versus number). Economic
    numbers alone use normalized binary64 hex strings; -0 and +0 coincide. No CSV,
    manifest, selector, path or local-body state is supplied to these projections.
    """
    return json.dumps(as_json_value(projection), sort_keys=True, ensure_ascii=True,
                      separators=(",", ":"), allow_nan=False).encode("utf-8")


def declaration_sha256_v1(declaration: SeriesDeclaration) -> str:
    """Bind one existing validated declaration without duplicating its validator."""
    projection: dict[str, JSONValue] = {"schema_id": "abacus-declaration-reference-v1",
                                        "declaration": _safe_object(declaration)}
    return hashlib.sha256(identity_bytes_v1(projection)).hexdigest()


def economic_content_projection_v1(content: EconomicContentV1) -> dict[str, JSONValue]:
    series: list[JSONValue] = []
    for item in sorted(content.series, key=lambda item: item.series):
        if item.native_cadence not in ("M", "D", "W", "Q") or item.availability_convention != "alfred_realtime_start_next_day_utc":
            raise IdentityValidationError()
        series.append({"series": _identity_series(item.series), "native_cadence": item.native_cadence,
                       "units": _identity_text(item.units), "seasonal_adjustment": _identity_text(item.seasonal_adjustment),
                       "period_policy": _identity_text(item.period_policy),
                       "availability_convention": item.availability_convention})
    ids = [item.series for item in content.series]
    if not ids or len(set(ids)) != len(ids):
        raise IdentityValidationError()
    rows: list[JSONValue] = []
    identities: set[tuple[str, str, str]] = set()
    for row in content.observations:
        raw = row.source
        if raw.raw_value is not None and type(raw.raw_value) not in (str, int, float):
            raise IdentityValidationError()
        if type(raw.raw_value) is float and isinstance(raw.raw_value, float) and not math.isfinite(raw.raw_value):
            raise IdentityValidationError()
        key = (raw.series, _identity_date(raw.date), _identity_date(raw.realtime_start))
        if raw.series not in ids or key in identities:
            raise IdentityValidationError()
        identities.add(key)
        missing = raw.raw_value is None or (type(raw.raw_value) is str and raw.raw_value == ".")
        value = row.native_value
        if missing != (value is None):
            raise IdentityValidationError()
        number: str | None = None
        if value is not None:
            if type(value) not in (int, float):
                raise IdentityValidationError()
            try:
                finite = math.isfinite(value)
            except OverflowError:
                finite = False
            if not finite:
                raise IdentityValidationError()
            number = (float(value) if value else 0.0).hex()
        rows.append({"series": _identity_series(raw.series), "raw_date": raw.date,
                     "realtime_start": raw.realtime_start, "realtime_end": _identity_date(raw.realtime_end),
                     "period_start": _identity_date(row.period_start), "period_end": _identity_date(row.period_end),
                     "version": _identity_text(row.version), "effective_available_at_utc": _identity_utc(row.effective_available_at_utc),
                     "missing": missing, "native_value_binary64": number})
    # Sorting by full canonical row bytes is specified, including missing rows;
    # input/page order and raw value spellings do not participate.
    rows.sort(key=lambda row: json.dumps(row, sort_keys=True, separators=(",", ":"), ensure_ascii=True))
    return {"schema_id": "abacus-economic-content-v1", "provider": "ALFRED",
            "interval_bounds": "inclusive_dates", "time_scale": "UTC", "series": series, "observations": rows}


def acquisition_artifact_projection_v1(artifact: AcquisitionArtifactV1) -> dict[str, JSONValue]:
    """Requested-series order, then metadata, then ascending zero-based page.

    A receipt ID is ``SERIES:ROLE:PAGE``. This binds roles/pages, not CSV row order.
    Exact entity digests survive absence of optional local bytes. File digests,
    manifest/selector identities and replay timestamps never enter this identity.
    """
    ids = artifact.request.series_ids
    if artifact.source != SourceIdentityV1() or type(artifact.source.output_type) is not int:
        raise IdentityValidationError()
    receipts: list[JSONValue] = []
    seen: set[str] = set()
    for receipt in artifact.receipts:
        if receipt.series not in ids or receipt.role not in ("metadata", "observations"):
            raise IdentityValidationError()
        page = _identity_integer(receipt.page_index)
        expected = f"{receipt.series}:{receipt.role}:{page}"
        endpoint = "series" if receipt.role == "metadata" else "series/observations"
        if receipt.receipt_id != expected or expected in seen or receipt.endpoint != endpoint:
            raise IdentityValidationError()
        if receipt.role == "metadata" and page != 0:
            raise IdentityValidationError()
        seen.add(expected)
        if receipt.body_kind == "http_entity_bytes":
            if receipt.entity_sha256 is None or receipt.local_body_availability not in (
                "not_checked", "raw_bytes_not_distributed", "available_unverified", "verified"
            ):
                raise IdentityValidationError()
            _identity_digest(receipt.entity_sha256)
        elif receipt.body_kind not in ("unavailable_legacy_json", "withheld_sensitive_entity") or (
            receipt.entity_sha256 is not None or receipt.local_body_availability != "not_applicable"
        ):
            raise IdentityValidationError()
        status = receipt.status_code
        if status is not None and (type(status) is not int or not 200 <= status < 300):
            raise IdentityValidationError()
        receipts.append({"receipt_id": receipt.receipt_id, "series": receipt.series, "role": receipt.role,
                         "page_index": page, "endpoint": receipt.endpoint, "request": receipt.request,
                         "retrieved_at_utc": _identity_utc(receipt.retrieved_at_utc), "status_code": status,
                         "body_kind": receipt.body_kind, "entity_sha256": receipt.entity_sha256, "payload": receipt.payload})
    ordering = {f"{r.series}:{r.role}:{r.page_index}": (ids.index(r.series), r.role != "metadata", r.page_index)
                for r in artifact.receipts}
    def order(row: JSONValue) -> tuple[int, bool, int]:
        if isinstance(row, dict) and isinstance(row["receipt_id"], str):
            return ordering[row["receipt_id"]]
        raise IdentityValidationError()
    receipts.sort(key=order)
    return {"schema_id": "abacus-acquisition-artifact-v1", "request": artifact.request.to_dict(),
            "source": artifact.source.to_dict(), "receipts": receipts}


def derivation_identity_projection_v1(identity: DerivationIdentityV1) -> dict[str, JSONValue]:
    ids = [_identity_series(item) for item in identity.ordered_panel]
    origins = [_identity_utc(item) for item in identity.origins_utc]
    if not ids or len(set(ids)) != len(ids) or len(set(origins)) != len(origins):
        raise IdentityValidationError()
    return {"schema_id": "abacus-derivation-identity-v1", "economic_content_sha256": _identity_digest(identity.economic_content_sha256),
            "transform_sha256": _identity_digest(identity.transform_sha256), "target_sha256": _identity_digest(identity.target_sha256),
            "timing_sha256": _identity_digest(identity.timing_sha256), "source_policy_sha256": _identity_digest(identity.source_policy_sha256),
            "ordered_panel": list(ids), "origins_utc": list(origins), "config_sha256": _identity_digest(identity.config_sha256),
            "resource_sha256": _identity_digest(identity.resource_sha256), "code_sha256": _identity_digest(identity.code_sha256),
            "environment_sha256": _identity_digest(identity.environment_sha256)}


def economic_content_sha256_v1(content: EconomicContentV1) -> str:
    return hashlib.sha256(identity_bytes_v1(economic_content_projection_v1(content))).hexdigest()


def acquisition_artifact_sha256_v1(artifact: AcquisitionArtifactV1) -> str:
    return hashlib.sha256(identity_bytes_v1(acquisition_artifact_projection_v1(artifact))).hexdigest()


def derivation_identity_sha256_v1(identity: DerivationIdentityV1) -> str:
    return hashlib.sha256(identity_bytes_v1(derivation_identity_projection_v1(identity))).hexdigest()
