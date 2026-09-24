"""Typed, bounded SEC EDGAR companyfacts acquisition for fiscal revenue data.

The adapter accepts caller-supplied CIK/concept declarations, retains the raw
USD facts and delegates quarterly selection to
``abacus_core.temporal.fiscal_revenue_events``.  It has no retailer universe,
credential, model or fallback policy.  HTTP, the SEC User-Agent, the clock and
the sleeper are all injectable; the default Requests transport is imported
only when acquisition is requested.

Companyfacts is a finite JSON document per declared CIK rather than a
provider-paginated endpoint.  Each declared document is treated as one bounded
logical page so a caller can cap page count, response bytes, total bytes and
fact count.  Receipt evidence never contains request headers or authenticated
URLs.
"""
from __future__ import annotations

import csv
import hashlib
import io
import math
import os
import re
import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Literal, Protocol, TypeGuard, cast

import pandas as pd

from .alfred_types import RequestScope, ResponseReceipt
from .provenance import identity_bytes_v1
from .temporal import EVENT_COLUMNS, fiscal_revenue_events, validate_events
from .transport import HTTPResponse, ResponseData, TransportError
from .types import FetchOptions, JSONValue, as_json_value, decode_json

__all__ = [
    "EDGAR_API_ORIGIN",
    "EDGAR_COMPANYFACTS_ENDPOINT",
    "EDGAR_USER_AGENT_ENV",
    "EDGAR_DEFAULT_CONCEPTS",
    "EdgarError",
    "EdgarErrorCode",
    "EdgarQualificationStatus",
    "EdgarSourceDeclaration",
    "EdgarConceptDeclaration",
    "EdgarPolicy",
    "EdgarRegistry",
    "EdgarFetchOptions",
    "EdgarFact",
    "EdgarTransport",
    "RequestsEdgarTransport",
    "EdgarAcquisition",
    "EdgarCsvSnapshot",
    "load_edgar_registry",
    "load_edgar_sources",
    "parse_edgar_declaration",
    "normalize_companyfacts",
    "parse_companyfacts",
    "companyfacts_to_events",
    "serialize_csv_snapshot",
    "EdgarClient",
    "CompanyFactsClient",
]

EDGAR_API_ORIGIN = "https://data.sec.gov"
EDGAR_COMPANYFACTS_ENDPOINT = "/api/xbrl/companyfacts/CIK{cik}.json"
EDGAR_USER_AGENT_ENV = "SEC_USER_AGENT"
EDGAR_DEFAULT_CONCEPTS = (
    "Revenues",
    "RevenueFromContractWithCustomerExcludingAssessedTax",
    "RevenueFromContractWithCustomerIncludingAssessedTax",
    "SalesRevenueNet",
    "SalesRevenueGoodsNet",
)
EDGAR_FORMS = ("10-Q", "10-Q/A", "10-K", "10-K/A")
EDGAR_RETRYABLE_STATUSES = frozenset({408, 429, 500, 502, 503, 504})
EDGAR_DEFAULT_PAGE_LIMIT = 100
EDGAR_DEFAULT_MAX_RESPONSE_BYTES = 16 * 1024 * 1024
EDGAR_DEFAULT_MAX_TOTAL_BYTES = 64 * 1024 * 1024
EDGAR_DEFAULT_MAX_FACTS = 250_000
EDGAR_DEFAULT_MIN_REQUEST_INTERVAL_SECONDS = 0.11
EDGAR_MAX_TIMEOUT_SECONDS = 120.0
EDGAR_MAX_RETRIES = 5
EDGAR_MAX_PAGE_LIMIT = 100_000
EDGAR_MAX_RESPONSE_BYTES = 1 << 30
EDGAR_MAX_TOTAL_BYTES = 4 << 30
EDGAR_MAX_FACTS = 5_000_000

type EdgarQualificationStatus = Literal[
    "declared", "not_acquired", "pending_qualification", "qualified", "excluded"
]
type EdgarTeamApprovalStatus = Literal["pending", "approved", "rejected"]
type EdgarSelectionStatus = Literal["pending_team_approval", "approved"]
type EdgarErrorCode = Literal[
    "configuration",
    "user_agent_required",
    "budget_exceeded",
    "transport_error",
    "rate_limited",
    "http_error",
    "retry_exhausted",
    "response_too_large",
    "malformed_response",
    "malformed_facts",
    "duplicate_fact",
    "no_usable_facts",
    "clock_error",
]

_CIK = re.compile(r"[0-9]{10}\Z")
_TAXONOMY = re.compile(r"[A-Za-z][A-Za-z0-9_-]{0,31}\Z")
_CONCEPT = re.compile(r"[A-Za-z][A-Za-z0-9_]{0,127}\Z")
_SERIES = re.compile(r"[A-Z][A-Z0-9_]{0,63}\Z")
_ACCESSION = re.compile(r"[A-Za-z0-9._-]{1,64}\Z")
_SENSITIVE_FIELDS = {
    "apikey", "authorization", "proxyauthorization", "token", "accesstoken",
    "password", "secret", "credential", "cookie", "setcookie", "headers",
    "requestheaders", "useragent",
}
_SENSITIVE_TEXT = re.compile(
    r"(?:api[_-]?key|(?:access[_-]?)?token|authorization|password|secret|credential)\s*[:=]"
    r"|https?://[^/\s]*@",
    re.IGNORECASE,
)
_CSV_FACT_COLUMNS: tuple[str, ...] = (
    "cik", "series", "taxonomy", "concept", "unit", "start", "end", "filed",
    "accn", "form", "fy", "fp", "frame", "raw_fact_json",
)
_CSV_EVENT_COLUMNS: tuple[str, ...] = (
    "series", "cik", "taxonomy", "concept", "unit", "period_start", "period_end",
    "known_at", "value", "version", "tag", "form",
)
_CSV_RECEIPT_COLUMNS: tuple[str, ...] = (
    "receipt_id", "cik", "page_index", "endpoint", "request_json", "retrieved_at_utc",
    "status_code", "body_kind", "entity_sha256", "payload_json",
)


class EdgarError(ValueError):
    """Fixed, source-independent EDGAR diagnostics."""

    def __init__(self, code: EdgarErrorCode) -> None:
        self.code = code
        super().__init__(f"SEC EDGAR: {code}.")

    def errors(self) -> list[dict[str, str]]:
        return [{"code": self.code}]


class _Invalid(ValueError):
    """Internal validation marker; caller-facing code is always fixed."""


def _dictionary(value: object) -> TypeGuard[dict[str, JSONValue]]:
    return isinstance(value, dict) and all(isinstance(key, str) for key in value)


def _list(value: object) -> TypeGuard[list[JSONValue]]:
    return isinstance(value, list)


def _text(value: object) -> str:
    if type(value) is not str or not isinstance(value, str) or not value.strip():
        raise _Invalid()
    if value != value.strip() or any(ord(char) < 32 for char in value):
        raise _Invalid()
    return value


def _canonical_date(value: object) -> str:
    text = _text(value)
    try:
        parsed = date.fromisoformat(text)
    except ValueError:
        raise _Invalid() from None
    if parsed.isoformat() != text:
        raise _Invalid()
    return text


def _cik(value: object) -> str:
    text = _text(value)
    if _CIK.fullmatch(text) is None or int(text) == 0:
        raise _Invalid()
    return text


def _taxonomy(value: object) -> str:
    text = _text(value)
    if _TAXONOMY.fullmatch(text) is None:
        raise _Invalid()
    return text


def _concept(value: object) -> str:
    text = _text(value)
    if _CONCEPT.fullmatch(text) is None:
        raise _Invalid()
    return text


def _series_id(value: object) -> str:
    text = _text(value)
    if _SERIES.fullmatch(text) is None:
        raise _Invalid()
    return text


def _accession(value: object) -> str:
    text = _text(value)
    if _ACCESSION.fullmatch(text) is None:
        raise _Invalid()
    return text


def _number(value: object) -> int | float:
    if type(value) not in (int, float) or not isinstance(value, (int, float)):
        raise _Invalid()
    try:
        finite = math.isfinite(float(value))
    except (OverflowError, ValueError):
        finite = False
    if not finite:
        raise _Invalid()
    return value


def _optional_int(value: object) -> int | None:
    if value is None:
        return None
    if type(value) is not int or not isinstance(value, int):
        raise _Invalid()
    return value


def _optional_text(value: object) -> str | None:
    if value is None:
        return None
    return _text(value)


def _sensitive_key(value: str) -> bool:
    normalized = re.sub(r"[^a-z]", "", value.lower())
    return normalized in _SENSITIVE_FIELDS or bool(
        re.search(r"(?:api[_-]?key|token|authorization|password|secret|credential)", value, re.IGNORECASE)
    )


def _sensitive_string(value: str, forbidden: Sequence[str]) -> bool:
    return bool(_SENSITIVE_TEXT.search(value)) or any(item and item in value for item in forbidden)


def _safe_json(value: JSONValue, forbidden: Sequence[str] = ()) -> JSONValue:
    """Copy evidence while dropping credential-shaped fields and URL text."""
    if isinstance(value, dict):
        result: dict[str, JSONValue] = {}
        for key, item in value.items():
            if _sensitive_key(key):
                continue
            result[key] = _safe_json(item, forbidden)
        return result
    if isinstance(value, list):
        return [_safe_json(item, forbidden) for item in value]
    if isinstance(value, str) and _sensitive_string(value, forbidden):
        return "[redacted]"
    if type(value) is float and not math.isfinite(value):
        raise _Invalid()
    return value


def _safe_object(value: object, forbidden: Sequence[str] = ()) -> dict[str, JSONValue]:
    try:
        normalized = as_json_value(value)
    except Exception:
        raise _Invalid() from None
    if not isinstance(normalized, dict):
        raise _Invalid()
    copied = _safe_json(normalized, forbidden)
    if not isinstance(copied, dict):
        raise _Invalid()
    return copied


def _digest(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _identity_json(value: JSONValue) -> str:
    return identity_bytes_v1({"value": value}).decode("utf-8")[9:-1]


def _timestamp(clock: Callable[[], datetime]) -> datetime:
    value: object = None
    try:
        value = clock()
    except Exception:
        value = None
    valid = False
    if isinstance(value, datetime) and value.tzinfo is not None:
        try:
            valid = value.utcoffset() == timedelta(0)
        except Exception:
            valid = False
    if not valid:
        raise EdgarError("clock_error") from None
    assert isinstance(value, datetime)
    return value


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


@dataclass(frozen=True, slots=True)
class EdgarSourceDeclaration:
    """One caller-selected CIK and its ordered revenue concept priority."""

    cik: str
    concepts: tuple[str, ...]
    taxonomy: str = "us-gaap"
    source_id: str | None = None
    qualification_status: EdgarQualificationStatus = "not_acquired"
    team_approval_status: EdgarTeamApprovalStatus = "pending"
    notes: str = ""

    def __post_init__(self) -> None:
        cik = _cik(self.cik)
        taxonomy = _taxonomy(self.taxonomy)
        if type(self.concepts) is not tuple or not self.concepts:
            raise ValueError("EDGAR concepts must be a nonempty tuple.")
        concepts = tuple(_concept(item) for item in self.concepts)
        if len(set(concepts)) != len(concepts):
            raise ValueError("EDGAR concepts must be unique.")
        source_id = self.source_id
        if source_id is None:
            source_id = f"EDGAR_CIK_{cik}"
        _series_id(source_id)
        if type(self.notes) is not str:
            raise ValueError("EDGAR notes must be text.")
        if self.qualification_status not in (
            "declared", "not_acquired", "pending_qualification", "qualified", "excluded"
        ):
            raise ValueError("EDGAR qualification status is invalid.")
        if self.team_approval_status not in ("pending", "approved", "rejected"):
            raise ValueError("EDGAR team approval status is invalid.")
        notes = _text(self.notes) if self.notes else ""
        object.__setattr__(self, "cik", cik)
        object.__setattr__(self, "taxonomy", taxonomy)
        object.__setattr__(self, "concepts", concepts)
        object.__setattr__(self, "source_id", source_id)
        object.__setattr__(self, "notes", notes)

    @property
    def series_id(self) -> str:
        assert self.source_id is not None
        return self.source_id

    def to_dict(self) -> dict[str, JSONValue]:
        return {
            "id": self.series_id,
            "cik": self.cik,
            "taxonomy": self.taxonomy,
            "concepts": list(self.concepts),
            "qualification_status": self.qualification_status,
            "team_approval_status": self.team_approval_status,
            "notes": self.notes,
        }


@dataclass(frozen=True, slots=True)
class EdgarConceptDeclaration:
    """Registry qualification state for one taxonomy/concept pair."""

    taxonomy: str
    concept: str
    qualification_status: EdgarQualificationStatus = "not_acquired"
    notes: str = ""

    def __post_init__(self) -> None:
        object.__setattr__(self, "taxonomy", _taxonomy(self.taxonomy))
        object.__setattr__(self, "concept", _concept(self.concept))
        if self.qualification_status not in (
            "declared", "not_acquired", "pending_qualification", "qualified", "excluded"
        ):
            raise ValueError("EDGAR qualification status is invalid.")
        if type(self.notes) is not str:
            raise ValueError("EDGAR notes must be text.")
        object.__setattr__(self, "notes", _text(self.notes) if self.notes else "")

    def to_dict(self) -> dict[str, JSONValue]:
        return {
            "taxonomy": self.taxonomy,
            "concept": self.concept,
            "qualification_status": self.qualification_status,
            "notes": self.notes,
        }


@dataclass(frozen=True, slots=True)
class EdgarPolicy:
    """Declared wire and acquisition limits for the EDGAR registry."""

    unit: Literal["USD"] = "USD"
    forms: tuple[str, ...] = EDGAR_FORMS
    duration_min_days: int = 70
    duration_max_days: int = 110
    availability_convention: Literal["filed_plus_1_day_utc"] = "filed_plus_1_day_utc"
    page_limit: int = EDGAR_DEFAULT_PAGE_LIMIT
    max_response_bytes: int = EDGAR_DEFAULT_MAX_RESPONSE_BYTES
    max_total_bytes: int = EDGAR_DEFAULT_MAX_TOTAL_BYTES
    max_facts: int = EDGAR_DEFAULT_MAX_FACTS
    min_request_interval_seconds: float = EDGAR_DEFAULT_MIN_REQUEST_INTERVAL_SECONDS

    def __post_init__(self) -> None:
        if self.unit != "USD" or tuple(self.forms) != EDGAR_FORMS:
            raise ValueError("EDGAR policy must retain USD fiscal forms.")
        if (type(self.duration_min_days) is not int or type(self.duration_max_days) is not int
                or not 1 <= self.duration_min_days <= self.duration_max_days <= 366):
            raise ValueError("EDGAR duration bounds are invalid.")
        if self.availability_convention != "filed_plus_1_day_utc":
            raise ValueError("EDGAR availability convention is invalid.")
        EdgarFetchOptions(
            page_limit=self.page_limit,
            max_response_bytes=self.max_response_bytes,
            max_total_bytes=self.max_total_bytes,
            max_facts=self.max_facts,
            min_request_interval_seconds=self.min_request_interval_seconds,
        )
        object.__setattr__(self, "min_request_interval_seconds", float(self.min_request_interval_seconds))

    def to_dict(self) -> dict[str, JSONValue]:
        return {
            "unit": self.unit,
            "forms": list(self.forms),
            "duration_days": {"min": self.duration_min_days, "max": self.duration_max_days},
            "availability_convention": self.availability_convention,
            "page_limit": self.page_limit,
            "max_response_bytes": self.max_response_bytes,
            "max_total_bytes": self.max_total_bytes,
            "max_facts": self.max_facts,
            "min_request_interval_seconds": self.min_request_interval_seconds,
        }


@dataclass(frozen=True, slots=True)
class EdgarRegistry:
    """Detached EDGAR registry; an entry does not certify source qualification."""

    concepts: tuple[EdgarConceptDeclaration, ...]
    sources: tuple[EdgarSourceDeclaration, ...]
    selection_status: EdgarSelectionStatus = "pending_team_approval"
    selected_ciks: tuple[str, ...] = ()
    selection_notes: str = ""
    policy: EdgarPolicy = field(default_factory=EdgarPolicy)

    def __post_init__(self) -> None:
        if type(self.concepts) is not tuple or not self.concepts:
            raise ValueError("EDGAR registry needs concept declarations.")
        if type(self.sources) is not tuple:
            raise ValueError("EDGAR registry sources must be a tuple.")
        if not all(isinstance(item, EdgarConceptDeclaration) for item in self.concepts):
            raise ValueError("EDGAR registry concepts are malformed.")
        if not all(isinstance(item, EdgarSourceDeclaration) for item in self.sources):
            raise ValueError("EDGAR registry sources are malformed.")
        pairs = [(item.taxonomy, item.concept) for item in self.concepts]
        if len(set(pairs)) != len(pairs):
            raise ValueError("EDGAR registry concepts must be unique.")
        ciks = tuple(_cik(item) for item in self.selected_ciks)
        if len(set(ciks)) != len(ciks):
            raise ValueError("EDGAR selected CIKs must be unique.")
        source_ciks = tuple(item.cik for item in self.sources)
        if len(set(source_ciks)) != len(source_ciks):
            raise ValueError("EDGAR source CIKs must be unique.")
        if self.selection_status not in ("pending_team_approval", "approved"):
            raise ValueError("EDGAR selection status is invalid.")
        if self.selection_status == "approved" and set(ciks) != set(source_ciks):
            raise ValueError("Approved EDGAR selection must match source declarations.")
        if type(self.selection_notes) is not str:
            raise ValueError("EDGAR selection notes must be text.")
        if self.selection_notes:
            _text(self.selection_notes)
        concept_pairs = set(pairs)
        if any((source.taxonomy, concept) not in concept_pairs
               for source in self.sources for concept in source.concepts):
            raise ValueError("EDGAR source concepts must be declared.")
        object.__setattr__(self, "selected_ciks", ciks)

    @property
    def declarations(self) -> tuple[EdgarSourceDeclaration, ...]:
        return self.sources

    def to_dict(self) -> dict[str, JSONValue]:
        return {
            "schema": "abacus-edgar-sources-v1",
            "provider": "SEC_EDGAR",
            "api_origin": EDGAR_API_ORIGIN,
            "companyfacts_endpoint": EDGAR_COMPANYFACTS_ENDPOINT,
            "user_agent_env": EDGAR_USER_AGENT_ENV,
            "selection": {
                "status": self.selection_status,
                "ciks": list(self.selected_ciks),
                "notes": self.selection_notes,
            },
            "concepts": [item.to_dict() for item in self.concepts],
            "sources": [item.to_dict() for item in self.sources],
            "policy": self.policy.to_dict(),
        }


@dataclass(frozen=True, slots=True)
class EdgarFetchOptions:
    """Finite acquisition bounds; page_limit counts CIK JSON documents."""

    timeout: float = 30.0
    retries: int = 2
    page_limit: int = EDGAR_DEFAULT_PAGE_LIMIT
    max_response_bytes: int = EDGAR_DEFAULT_MAX_RESPONSE_BYTES
    max_total_bytes: int = EDGAR_DEFAULT_MAX_TOTAL_BYTES
    max_facts: int = EDGAR_DEFAULT_MAX_FACTS
    min_request_interval_seconds: float = EDGAR_DEFAULT_MIN_REQUEST_INTERVAL_SECONDS

    def __post_init__(self) -> None:
        if (type(self.timeout) not in (int, float) or not isinstance(self.timeout, (int, float))
                or not math.isfinite(float(self.timeout)) or not 0 < self.timeout <= EDGAR_MAX_TIMEOUT_SECONDS):
            raise ValueError("EDGAR timeout is outside its bounded range.")
        if type(self.retries) is not int or not 0 <= self.retries <= EDGAR_MAX_RETRIES:
            raise ValueError("EDGAR retries are outside their bounded range.")
        if type(self.page_limit) is not int or not 1 <= self.page_limit <= EDGAR_MAX_PAGE_LIMIT:
            raise ValueError("EDGAR page limit is outside its bounded range.")
        if (type(self.max_response_bytes) is not int or not 1 <= self.max_response_bytes <= EDGAR_MAX_RESPONSE_BYTES
                or type(self.max_total_bytes) is not int or not 1 <= self.max_total_bytes <= EDGAR_MAX_TOTAL_BYTES):
            raise ValueError("EDGAR byte limits are outside their bounded range.")
        if type(self.max_facts) is not int or not 0 <= self.max_facts <= EDGAR_MAX_FACTS:
            raise ValueError("EDGAR fact limit is outside its bounded range.")
        if (type(self.min_request_interval_seconds) not in (int, float)
                or not isinstance(self.min_request_interval_seconds, (int, float))
                or not math.isfinite(float(self.min_request_interval_seconds))
                or not 0 <= self.min_request_interval_seconds <= 60):
            raise ValueError("EDGAR request interval is outside its bounded range.")
        object.__setattr__(self, "timeout", float(self.timeout))
        object.__setattr__(self, "min_request_interval_seconds", float(self.min_request_interval_seconds))

    @property
    def max_pages(self) -> int:
        return self.page_limit


@dataclass(frozen=True, slots=True, init=False)
class EdgarFact:
    """A detached companyfacts fact, including its original JSON object."""

    cik: str
    series: str
    taxonomy: str
    concept: str
    unit: Literal["USD"]
    start: str | None
    end: str | None
    filed: str
    accn: str
    form: str
    val: int | float
    fy: int | None
    fp: str | None
    frame: str | None
    _raw: dict[str, JSONValue] = field(repr=False)

    def __init__(
        self,
        *,
        cik: str,
        series: str,
        taxonomy: str,
        concept: str,
        start: str | None,
        end: str | None,
        filed: str,
        accn: str,
        form: str,
        val: int | float,
        fy: int | None = None,
        fp: str | None = None,
        frame: str | None = None,
        raw: dict[str, JSONValue],
    ) -> None:
        object.__setattr__(self, "cik", _cik(cik))
        object.__setattr__(self, "series", _series_id(series))
        object.__setattr__(self, "taxonomy", _taxonomy(taxonomy))
        object.__setattr__(self, "concept", _concept(concept))
        object.__setattr__(self, "unit", "USD")
        if (start is None) != (end is None):
            raise ValueError("EDGAR fact interval is incomplete.")
        if start is not None:
            start = _canonical_date(start)
            end = _canonical_date(end)
        object.__setattr__(self, "start", start)
        object.__setattr__(self, "end", end)
        object.__setattr__(self, "filed", _canonical_date(filed))
        object.__setattr__(self, "accn", _accession(accn))
        object.__setattr__(self, "form", _text(form))
        object.__setattr__(self, "val", _number(val))
        object.__setattr__(self, "fy", _optional_int(fy))
        object.__setattr__(self, "fp", _optional_text(fp))
        object.__setattr__(self, "frame", _optional_text(frame))
        object.__setattr__(self, "_raw", deepcopy(_safe_object(raw)))

    @property
    def raw(self) -> dict[str, JSONValue]:
        return deepcopy(self._raw)

    def to_dict(self) -> dict[str, JSONValue]:
        return {
            "cik": self.cik,
            "series": self.series,
            "taxonomy": self.taxonomy,
            "concept": self.concept,
            "unit": self.unit,
            "start": self.start,
            "end": self.end,
            "filed": self.filed,
            "accn": self.accn,
            "form": self.form,
            "val": self.val,
            "fy": self.fy,
            "fp": self.fp,
            "frame": self.frame,
            "raw": self.raw,
        }


class EdgarTransport(Protocol):
    """One query-free companyfacts request with headers supplied separately."""

    def get(self, url: str, *, headers: Mapping[str, str], timeout: float) -> HTTPResponse: ...


class RequestsEdgarTransport:
    """Lazy Requests transport; injected transports keep tests offline."""

    def get(self, url: str, *, headers: Mapping[str, str], timeout: float) -> HTTPResponse:
        if type(timeout) not in (int, float) or not math.isfinite(float(timeout)) or not 0 < timeout <= EDGAR_MAX_TIMEOUT_SECONDS:
            raise TransportError(retryable=False)
        retryable = False
        try:
            import requests
        except ModuleNotFoundError as error:
            if error.name != "requests":
                raise
        else:
            try:
                response = requests.get(url, headers=dict(headers), timeout=float(timeout))
                return ResponseData(response.status_code, response.content)
            except (requests.exceptions.Timeout, requests.exceptions.ConnectionError):
                retryable = True
            except Exception:
                retryable = False
        raise TransportError(retryable=retryable) from None


def _is_retryable_transport_exception(error: BaseException) -> bool:
    """Recognize common injected/Requests timeout failures without retaining them."""
    if isinstance(error, (TimeoutError, ConnectionError)):
        return True
    try:
        import requests
    except Exception:
        return False
    return isinstance(error, (requests.exceptions.Timeout, requests.exceptions.ConnectionError))


def _parse_declaration(value: object, *, default_taxonomy: str = "us-gaap") -> EdgarSourceDeclaration:
    if isinstance(value, EdgarSourceDeclaration):
        return value
    if not _dictionary(value):
        raise _Invalid()
    required = {"id", "cik", "concepts", "qualification_status", "team_approval_status", "notes"}
    allowed = required | {"taxonomy"}
    if set(value) not in (required, allowed):
        raise _Invalid()
    concepts = value["concepts"]
    if not _list(concepts) or not concepts or not all(type(item) is str for item in concepts):
        raise _Invalid()
    source_id = value["id"]
    taxonomy = value.get("taxonomy", default_taxonomy)
    qualification = value["qualification_status"]
    team_status = value["team_approval_status"]
    notes = value["notes"]
    if (type(source_id) is not str or type(taxonomy) is not str or type(qualification) is not str
            or type(team_status) is not str or type(notes) is not str):
        raise _Invalid()
    return EdgarSourceDeclaration(
        cik=cast(str, value["cik"]), concepts=tuple(cast(str, item) for item in concepts),
        taxonomy=taxonomy, source_id=source_id,
        qualification_status=cast(EdgarQualificationStatus, qualification),
        team_approval_status=cast(EdgarTeamApprovalStatus, team_status), notes=notes,
    )


def parse_edgar_declaration(value: Mapping[str, object]) -> EdgarSourceDeclaration:
    """Validate one explicit CIK/concept declaration without source I/O."""
    failure: EdgarErrorCode | None = None
    result: EdgarSourceDeclaration | None = None
    try:
        result = _parse_declaration(value)
    except EdgarError as error:
        failure = error.code
    except Exception:
        failure = "configuration"
    if failure is not None:
        raise EdgarError(failure) from None
    assert result is not None
    return result


def _parse_concept(value: object) -> EdgarConceptDeclaration:
    if not _dictionary(value) or set(value) != {"taxonomy", "concept", "qualification_status", "notes"}:
        raise _Invalid()
    taxonomy, concept, status, notes = (value[key] for key in ("taxonomy", "concept", "qualification_status", "notes"))
    if not all(type(item) is str for item in (taxonomy, concept, status, notes)):
        raise _Invalid()
    return EdgarConceptDeclaration(
        cast(str, taxonomy), cast(str, concept), cast(EdgarQualificationStatus, status), cast(str, notes)
    )


def _parse_policy(value: object) -> EdgarPolicy:
    if not _dictionary(value) or set(value) != {
        "unit", "forms", "duration_days", "availability_convention", "page_limit",
        "max_response_bytes", "max_total_bytes", "max_facts", "min_request_interval_seconds",
    }:
        raise _Invalid()
    duration = value["duration_days"]
    if not _dictionary(duration) or set(duration) != {"min", "max"}:
        raise _Invalid()
    forms = value["forms"]
    if not _list(forms) or not all(type(item) is str for item in forms):
        raise _Invalid()
    return EdgarPolicy(
        unit=cast(Literal["USD"], value["unit"]),
        forms=tuple(cast(str, item) for item in forms),
        duration_min_days=cast(int, duration["min"]), duration_max_days=cast(int, duration["max"]),
        availability_convention=cast(Literal["filed_plus_1_day_utc"], value["availability_convention"]),
        page_limit=cast(int, value["page_limit"]), max_response_bytes=cast(int, value["max_response_bytes"]),
        max_total_bytes=cast(int, value["max_total_bytes"]), max_facts=cast(int, value["max_facts"]),
        min_request_interval_seconds=cast(float, value["min_request_interval_seconds"]),
    )


def _load_registry(path: str | os.PathLike[str]) -> EdgarRegistry:
    payload: JSONValue | None = None
    read_failed = False
    try:
        payload = decode_json(Path(path).read_bytes())
    except Exception:
        read_failed = True
    if read_failed or payload is None:
        raise EdgarError("configuration")
    if not _dictionary(payload) or set(payload) != {
        "schema", "provider", "api_origin", "companyfacts_endpoint", "user_agent_env",
        "selection", "concepts", "sources", "policy",
    }:
        raise EdgarError("configuration")
    if (payload["schema"], payload["provider"], payload["api_origin"], payload["companyfacts_endpoint"],
            payload["user_agent_env"]) != (
                "abacus-edgar-sources-v1", "SEC_EDGAR", EDGAR_API_ORIGIN,
                EDGAR_COMPANYFACTS_ENDPOINT, EDGAR_USER_AGENT_ENV):
        raise EdgarError("configuration")
    selection = payload["selection"]
    if not _dictionary(selection) or set(selection) != {"status", "ciks", "notes"}:
        raise EdgarError("configuration")
    status, ciks, selection_notes = selection["status"], selection["ciks"], selection["notes"]
    if type(status) is not str or type(selection_notes) is not str or not _list(ciks):
        raise EdgarError("configuration")
    concepts = payload["concepts"]
    sources = payload["sources"]
    if not _list(concepts) or not _list(sources):
        raise EdgarError("configuration")
    failure: EdgarErrorCode | None = None
    registry: EdgarRegistry | None = None
    try:
        parsed_concepts = tuple(_parse_concept(item) for item in concepts)
        default_taxonomy = parsed_concepts[0].taxonomy if parsed_concepts else "us-gaap"
        parsed_sources = tuple(_parse_declaration(item, default_taxonomy=default_taxonomy) for item in sources)
        registry = EdgarRegistry(
            concepts=parsed_concepts, sources=parsed_sources,
            selection_status=cast(EdgarSelectionStatus, status),
            selected_ciks=tuple(cast(str, item) for item in ciks),
            selection_notes=selection_notes, policy=_parse_policy(payload["policy"]),
        )
    except EdgarError as error:
        failure = error.code
    except Exception:
        failure = "configuration"
    if failure is not None:
        raise EdgarError(failure) from None
    assert registry is not None
    concept_pairs = {(item.taxonomy, item.concept) for item in registry.concepts}
    for source in registry.sources:
        if any((source.taxonomy, concept) not in concept_pairs for concept in source.concepts):
            raise EdgarError("configuration")
    if registry.selection_status == "pending_team_approval" and registry.selected_ciks:
        if set(registry.selected_ciks) != {item.cik for item in registry.sources}:
            raise EdgarError("configuration")
    return registry


def load_edgar_registry(path: str | os.PathLike[str]) -> EdgarRegistry:
    """Load and validate the explicit EDGAR source registry."""
    return _load_registry(path)


def load_edgar_sources(path: str | os.PathLike[str]) -> tuple[EdgarSourceDeclaration, ...]:
    """Return source declarations from a validated EDGAR registry."""
    return _load_registry(path).sources


def _parse_fact(
    value: dict[str, JSONValue], declaration: EdgarSourceDeclaration, *, raw: dict[str, JSONValue]
) -> EdgarFact:
    required = ("filed", "accn", "form", "val")
    if any(key not in value for key in required):
        raise _Invalid()
    has_start, has_end = "start" in value, "end" in value
    if has_start != has_end:
        raise _Invalid()
    start = _canonical_date(value["start"]) if has_start else None
    end = _canonical_date(value["end"]) if has_end else None
    if start is not None and end is not None and start > end:
        raise _Invalid()
    filed = _canonical_date(value["filed"])
    accn = _accession(value["accn"])
    form = _text(value["form"])
    val = _number(value["val"])
    fy = _optional_int(value.get("fy"))
    fp = _optional_text(value.get("fp"))
    frame = _optional_text(value.get("frame"))
    return EdgarFact(
        cik=declaration.cik, series=declaration.series_id, taxonomy=declaration.taxonomy,
        concept=_concept(value.get("_concept", "")), start=start, end=end, filed=filed,
        accn=accn, form=form, val=val, fy=fy, fp=fp, frame=frame, raw=raw,
    )


def _fact_key(fact: EdgarFact) -> tuple[str, str, str, str | None, str | None, str]:
    """Identity for one configured concept's as-filed interval/version row."""
    return fact.series, fact.taxonomy, fact.concept, fact.start, fact.end, fact.accn


def _companyfacts(
    payload: Mapping[str, JSONValue], declaration: EdgarSourceDeclaration,
    observation_start: str, observation_end: str, *, max_facts: int,
) -> tuple[tuple[EdgarFact, ...], pd.DataFrame]:
    if type(max_facts) is not int or max_facts < 0:
        raise _Invalid()
    if not _dictionary(payload) or not _dictionary(payload.get("facts")):
        raise _Invalid()
    facts_root = payload["facts"]
    assert isinstance(facts_root, dict)
    if "cik" in payload:
        supplied_cik = payload["cik"]
        if type(supplied_cik) is int:
            if supplied_cik != int(declaration.cik):
                raise _Invalid()
        elif type(supplied_cik) is str:
            if supplied_cik not in (declaration.cik, str(int(declaration.cik))):
                raise _Invalid()
        else:
            raise _Invalid()
    taxonomy_payload = facts_root.get(declaration.taxonomy)
    if taxonomy_payload is None:
        raise _Invalid()
    if not _dictionary(taxonomy_payload):
        raise _Invalid()
    facts: list[EdgarFact] = []
    rows: list[dict[str, object]] = []
    seen: set[tuple[str, str, str, str | None, str | None, str]] = set()
    start_date = date.fromisoformat(observation_start)
    end_date = date.fromisoformat(observation_end)
    for concept in declaration.concepts:
        concept_payload = taxonomy_payload.get(concept)
        if concept_payload is None:
            continue
        if not _dictionary(concept_payload) or not _dictionary(concept_payload.get("units")):
            raise _Invalid()
        units = concept_payload["units"]
        assert isinstance(units, dict)
        usd = units.get("USD")
        if usd is None:
            continue
        if not _list(usd):
            raise _Invalid()
        for item in usd:
            if len(facts) >= max_facts:
                raise EdgarError("budget_exceeded")
            if not _dictionary(item):
                raise _Invalid()
            safe_item = _safe_object(item)
            tagged = dict(safe_item)
            tagged["_concept"] = concept
            fact = _parse_fact(tagged, declaration, raw=safe_item)
            key = _fact_key(fact)
            if key in seen:
                raise EdgarError("duplicate_fact")
            seen.add(key)
            facts.append(fact)
            if fact.start is None or fact.end is None:
                continue
            if not start_date <= date.fromisoformat(fact.end) <= end_date:
                continue
            rows.append({
                "series": fact.series, "start": fact.start, "end": fact.end, "filed": fact.filed,
                "val": fact.val, "accn": fact.accn, "tag": fact.concept, "form": fact.form,
                "cik": fact.cik, "taxonomy": fact.taxonomy, "concept": fact.concept, "unit": fact.unit,
                "fy": fact.fy, "fp": fact.fp, "frame": fact.frame,
            })
    raw_frame = pd.DataFrame(rows, columns=[
        "series", "start", "end", "filed", "val", "accn", "tag", "form", "cik", "taxonomy",
        "concept", "unit", "fy", "fp", "frame",
    ])
    # This is the only quarterly parser. It owns the duration rule, tag priority,
    # filed+one-day availability and accession-as-version contract.
    events = fiscal_revenue_events(raw_frame, declaration.concepts)
    return tuple(facts), events


def normalize_companyfacts(
    payload: Mapping[str, JSONValue], declaration: EdgarSourceDeclaration,
    observation_start: str, observation_end: str, *, max_facts: int = EDGAR_DEFAULT_MAX_FACTS,
) -> tuple[tuple[EdgarFact, ...], pd.DataFrame]:
    """Extract configured USD facts and delegate derived events to fiscal rules."""
    failure: EdgarErrorCode | None = None
    result: tuple[tuple[EdgarFact, ...], pd.DataFrame] | None = None
    try:
        if not isinstance(declaration, EdgarSourceDeclaration):
            raise _Invalid()
        start = _canonical_date(observation_start)
        end = _canonical_date(observation_end)
        if date.fromisoformat(start) > date.fromisoformat(end):
            raise _Invalid()
        bounds = EdgarFetchOptions(max_facts=max_facts)
        normalized = as_json_value(payload)
        if not isinstance(normalized, dict):
            raise _Invalid()
        safe_payload = _safe_object(normalized)
        result = _companyfacts(safe_payload, declaration, start, end, max_facts=bounds.max_facts)
    except EdgarError as error:
        failure = error.code
    except Exception:
        failure = "malformed_facts"
    if failure is not None:
        raise EdgarError(failure) from None
    assert result is not None
    return result


parse_companyfacts = normalize_companyfacts
companyfacts_to_events = normalize_companyfacts


@dataclass(frozen=True, slots=True, init=False)
class EdgarAcquisition:
    """Detached raw facts, derived events and sanitized retrieval evidence."""

    _events: pd.DataFrame = field(repr=False)
    _raw_facts: tuple[EdgarFact, ...] = field(repr=False)
    declarations: tuple[EdgarSourceDeclaration, ...]
    receipts: tuple[ResponseReceipt, ...]
    _provenance: dict[str, JSONValue] = field(repr=False)

    def __init__(
        self, events: pd.DataFrame, raw_facts: tuple[EdgarFact, ...] | Iterable[EdgarFact],
        declarations: tuple[EdgarSourceDeclaration, ...] | Iterable[EdgarSourceDeclaration],
        receipts: tuple[ResponseReceipt, ...] | Iterable[ResponseReceipt],
        provenance: Mapping[str, JSONValue],
    ) -> None:
        failure: EdgarErrorCode | None = None
        frame: pd.DataFrame | None = None
        safe_provenance: dict[str, JSONValue] | None = None
        safe_attrs: JSONValue = None
        facts: tuple[EdgarFact, ...] = ()
        declared: tuple[EdgarSourceDeclaration, ...] = ()
        evidence: tuple[ResponseReceipt, ...] = ()
        try:
            if not isinstance(events, pd.DataFrame):
                raise _Invalid()
            frame = validate_events(events)
            facts = tuple(raw_facts)
            declared = tuple(declarations)
            evidence = tuple(receipts)
            if not all(isinstance(item, EdgarFact) for item in facts):
                raise _Invalid()
            if not all(isinstance(item, EdgarSourceDeclaration) for item in declared):
                raise _Invalid()
            if not all(isinstance(item, ResponseReceipt) for item in evidence):
                raise _Invalid()
            if len({item.cik for item in declared}) != len(declared):
                raise _Invalid()
            if len({_fact_key(item) for item in facts}) != len(facts):
                raise _Invalid()
            known_series = {item.series_id for item in declared}
            if any(item.series not in known_series for item in facts):
                raise _Invalid()
            for receipt in evidence:
                if receipt.retrieved_at_utc.tzinfo is None or receipt.retrieved_at_utc.utcoffset() != timedelta(0):
                    raise _Invalid()
            safe_provenance = _safe_object(dict(provenance))
            safe_attrs = _safe_json(as_json_value(events.attrs))
        except EdgarError as error:
            failure = error.code
        except Exception:
            failure = "malformed_facts"
        if failure is not None or frame is None or safe_provenance is None or not isinstance(safe_attrs, dict):
            raise EdgarError(failure or "malformed_facts") from None
        frame.attrs.clear()
        for key, value in safe_attrs.items():
            frame.attrs[key] = deepcopy(value)
        object.__setattr__(self, "_events", frame)
        object.__setattr__(self, "_raw_facts", tuple(deepcopy(facts)))
        object.__setattr__(self, "declarations", tuple(deepcopy(declared)))
        object.__setattr__(self, "receipts", tuple(deepcopy(evidence)))
        object.__setattr__(self, "_provenance", deepcopy(safe_provenance))

    @property
    def events(self) -> pd.DataFrame:
        frame = self._events.copy(deep=True)
        frame.attrs = deepcopy(self._events.attrs)
        return frame

    @property
    def raw_facts(self) -> tuple[EdgarFact, ...]:
        return deepcopy(self._raw_facts)

    @property
    def provenance(self) -> dict[str, JSONValue]:
        return deepcopy(self._provenance)

    @property
    def acquisition_artifact_sha256(self) -> str:
        receipts: list[JSONValue] = []
        for index, receipt in enumerate(self.receipts):
            params = receipt.scope.params
            cik = params.get("cik")
            if not isinstance(cik, str):
                raise EdgarError("malformed_response")
            receipts.append({
                "receipt_id": f"{cik}:companyfacts:{index}",
                "request": _safe_object(receipt.scope.to_dict()),
                "retrieved_at_utc": receipt.retrieved_at_utc.isoformat(),
                "status_code": receipt.status_code,
                "body_kind": receipt.body_kind,
                "entity_sha256": _digest(receipt.entity_bytes) if receipt.entity_bytes is not None else None,
                "payload": _safe_object(receipt.payload),
            })
        projection: dict[str, JSONValue] = {
            "schema_id": "abacus-edgar-acquisition-v1",
            "declarations": [item.to_dict() for item in self.declarations],
            "receipts": receipts,
        }
        return _digest(identity_bytes_v1(projection))

    @property
    def economic_content_sha256(self) -> str:
        raw_facts: list[JSONValue] = sorted(
            (item.to_dict() for item in self.raw_facts),
            key=lambda item: _identity_json(item),
        )
        projection: dict[str, JSONValue] = {
            "schema_id": "abacus-edgar-economic-content-v1",
            "raw_facts": raw_facts,
            "events": _event_records(self.events),
        }
        return _digest(identity_bytes_v1(projection))

    def raw_fact_rows(self) -> tuple[dict[str, JSONValue], ...]:
        return tuple(item.to_dict() for item in self.raw_facts)


def _event_records(events: pd.DataFrame) -> list[JSONValue]:
    records: list[JSONValue] = []
    for row in events.to_dict(orient="records"):
        if not isinstance(row, dict):
            raise EdgarError("malformed_facts")
        record: dict[str, JSONValue] = {}
        for raw_key, value in row.items():
            key = str(raw_key)
            if isinstance(value, pd.Timestamp):
                record[key] = value.date().isoformat() if key in ("period_start", "period_end") else value.isoformat()
            elif value is None or type(value) in (str, int, float, bool):
                if type(value) is float and not math.isfinite(value):
                    raise EdgarError("malformed_facts")
                record[key] = value
            else:
                raise EdgarError("malformed_facts")
        records.append(record)
    records.sort(key=_identity_json)
    return records


def _csv_wire(columns: tuple[str, ...], rows: Iterable[Iterable[str]]) -> bytes:
    output = io.StringIO(newline="")
    writer = csv.writer(output, quoting=csv.QUOTE_ALL, lineterminator="\n")
    writer.writerow(columns)
    for row in rows:
        writer.writerow(tuple(row))
    return output.getvalue().encode("utf-8")


def _csv_cell(value: object) -> str:
    if value is None:
        return ""
    if type(value) is float:
        if not math.isfinite(value):
            raise EdgarError("malformed_facts")
        return repr(value)
    if type(value) in (str, int, bool):
        return str(value)
    raise EdgarError("malformed_response")


def _json_text(value: JSONValue) -> str:
    return identity_bytes_v1(value if isinstance(value, dict) else {"value": value}).decode("utf-8")


@dataclass(frozen=True, slots=True)
class EdgarCsvSnapshot:
    """Deterministic detached fixture bytes for the EDGAR source boundary.

    The five files use an EDGAR-specific, versioned schema.  They retain the
    same separate economic and acquisition identities as the shared source
    contracts while keeping provider-specific raw facts out of ALFRED rows.
    """

    manifest: bytes
    facts: bytes
    events: bytes
    receipts: bytes
    selection: bytes
    snapshot_id: str
    economic_content_sha256: str

    @property
    def files(self) -> tuple[tuple[str, bytes], ...]:
        return (("manifest.csv", self.manifest), ("facts.csv", self.facts),
                ("events.csv", self.events), ("receipts.csv", self.receipts),
                ("selection.csv", self.selection))


def serialize_csv_snapshot(acquisition: EdgarAcquisition) -> EdgarCsvSnapshot:
    """Serialize raw facts/events/receipts without paths, headers or live claims."""
    facts_rows: list[tuple[str, ...]] = []
    facts = sorted(acquisition.raw_facts, key=lambda fact: _identity_json(fact.to_dict()))
    for fact in facts:
        facts_rows.append(tuple(
            _csv_cell(value)
            for value in (
                fact.cik, fact.series, fact.taxonomy, fact.concept, fact.unit, fact.start, fact.end,
                fact.filed, fact.accn, fact.form, fact.fy, fact.fp, fact.frame,
                _json_text(fact.raw),
            )
        ))
    facts_bytes = _csv_wire(_CSV_FACT_COLUMNS, facts_rows)

    event_rows: list[tuple[str, ...]] = []
    for record in _event_records(acquisition.events):
        assert isinstance(record, dict)
        event_rows.append(tuple(
            _csv_cell(record.get(column))
            for column in _CSV_EVENT_COLUMNS
        ))
    events_bytes = _csv_wire(_CSV_EVENT_COLUMNS, event_rows)

    receipt_rows: list[tuple[str, ...]] = []
    for index, receipt in enumerate(acquisition.receipts):
        params = receipt.scope.params
        cik = params.get("cik")
        if not isinstance(cik, str):
            raise EdgarError("malformed_response")
        scope = _safe_object(receipt.scope.to_dict())
        payload = _safe_object(receipt.payload)
        retrieved = _timestamp(lambda: receipt.retrieved_at_utc).isoformat()
        receipt_rows.append((
            f"{cik}:companyfacts:{index}", cik, str(index), receipt.scope.endpoint,
            _json_text(scope), retrieved,
            "" if receipt.status_code is None else str(receipt.status_code), receipt.body_kind,
            "" if receipt.entity_bytes is None else _digest(receipt.entity_bytes),
            _json_text(payload),
        ))
    receipts_bytes = _csv_wire(_CSV_RECEIPT_COLUMNS, receipt_rows)

    snapshot_id = acquisition.acquisition_artifact_sha256
    content_id = acquisition.economic_content_sha256
    file_commitments: dict[str, JSONValue] = {}
    for name, data, count in (
        ("facts.csv", facts_bytes, len(facts_rows)),
        ("events.csv", events_bytes, len(event_rows)),
        ("receipts.csv", receipts_bytes, len(receipt_rows)),
    ):
        file_commitments[name] = {"sha256": _digest(data), "byte_count": len(data), "row_count": count}
    provenance = acquisition.provenance
    manifest_payload: dict[str, JSONValue] = {
        "schema_id": "abacus-edgar-csv-snapshot-v1",
        "source": {
            "provider": "SEC_EDGAR", "api_origin": EDGAR_API_ORIGIN,
            "companyfacts_endpoint": EDGAR_COMPANYFACTS_ENDPOINT, "unit": "USD",
            "archive_mode": "full_companyfacts", "value_semantics": "native_untransformed",
        },
        "declarations": [item.to_dict() for item in acquisition.declarations],
        "counts": {"raw_facts": len(acquisition.raw_facts), "events": len(acquisition.events),
                   "receipts": len(acquisition.receipts), "pages": len(acquisition.receipts)},
        "availability_convention": "filed + 1 calendar day at 00:00 UTC",
        "provenance": provenance,
        "economic_content_sha256": content_id,
        "acquisition_artifact_sha256": snapshot_id,
        "files": file_commitments,
        "qualification_status": "pending_qualification",
    }
    manifest_bytes = _csv_wire(("schema_id", "manifest_json"), [
        ("abacus-edgar-csv-snapshot-v1", _json_text(manifest_payload)),
    ])
    selection_bytes = _csv_wire(("schema_id", "snapshot_id", "manifest_sha256"), [
        ("abacus-edgar-selection-v1", snapshot_id, _digest(manifest_bytes)),
    ])
    return EdgarCsvSnapshot(
        manifest=manifest_bytes, facts=facts_bytes, events=events_bytes, receipts=receipts_bytes,
        selection=selection_bytes, snapshot_id=snapshot_id, economic_content_sha256=content_id,
    )


class EdgarClient:
    """Acquire declared companyfacts documents through a bounded injected seam."""

    def __init__(
        self,
        transport: EdgarTransport | None = None,
        user_agent: str | None = None,
        clock: Callable[[], datetime] | None = None,
        sleeper: Callable[[float], None] | None = None,
        monotonic: Callable[[], float] | None = None,
    ) -> None:
        self._transport = transport
        self._user_agent = user_agent
        self._clock = clock if clock is not None else utc_now
        self._sleeper = sleeper if sleeper is not None else time.sleep
        self._monotonic = monotonic if monotonic is not None else time.monotonic
        self._last_request_at: float | None = None

    def _resolve_user_agent(self) -> str:
        value = self._user_agent if self._user_agent is not None else os.environ.get(EDGAR_USER_AGENT_ENV, "")
        if (type(value) is not str or not value.strip() or value != value.strip()
                or "@" not in value or any(ord(char) < 32 for char in value)):
            raise EdgarError("user_agent_required")
        return value

    def _rate_limit(self, interval: float) -> None:
        failure = False
        try:
            now = float(self._monotonic())
        except Exception:
            failure = True
            now = 0.0
        if not math.isfinite(now):
            failure = True
        if not failure:
            previous = self._last_request_at
            if previous is not None:
                wait = interval - max(0.0, now - previous)
                if wait > 0:
                    try:
                        self._sleeper(wait)
                    except Exception:
                        failure = True
            self._last_request_at = now
        if failure:
            raise EdgarError("transport_error") from None

    def _request(
        self,
        declaration: EdgarSourceDeclaration,
        options: EdgarFetchOptions,
        user_agent: str,
        total_bytes: int,
    ) -> tuple[dict[str, JSONValue], bytes, int, int]:
        transport = self._transport if self._transport is not None else RequestsEdgarTransport()
        url = EDGAR_API_ORIGIN + EDGAR_COMPANYFACTS_ENDPOINT.format(cik=declaration.cik)
        headers = {"User-Agent": user_agent, "Accept-Encoding": "gzip, deflate"}
        retry_code: EdgarErrorCode = "transport_error"
        consumed_bytes = 0
        for attempt in range(options.retries + 1):
            self._rate_limit(float(options.min_request_interval_seconds))
            try:
                response = transport.get(url, headers=headers, timeout=float(options.timeout))
                status = response.status_code
                content = response.content
            except TransportError as error:
                retry = error.retryable
                status = None
                content = b""
                if retry:
                    retry_code = "retry_exhausted"
            except Exception as error:
                retry = _is_retryable_transport_exception(error)
                status = None
                content = b""
                if retry:
                    retry_code = "retry_exhausted"
            else:
                if type(status) is not int or not 100 <= status <= 599 or type(content) is not bytes:
                    raise EdgarError("malformed_response")
                if len(content) > options.max_response_bytes:
                    raise EdgarError("response_too_large")
                consumed_bytes += len(content)
                if total_bytes + consumed_bytes > options.max_total_bytes:
                    raise EdgarError("budget_exceeded")
                retry = status in EDGAR_RETRYABLE_STATUSES
                if 200 <= status < 300 and not retry:
                    payload: JSONValue | None = None
                    malformed = False
                    try:
                        payload = decode_json(content)
                    except Exception:
                        malformed = True
                    if malformed or not isinstance(payload, dict):
                        raise EdgarError("malformed_response")
                    return payload, content, status, consumed_bytes
                if status >= 400 and not retry:
                    raise EdgarError("http_error")
                if status < 200:
                    raise EdgarError("http_error")
                if not retry and not 200 <= status < 300:
                    raise EdgarError("http_error")
                retry_code = "rate_limited" if status == 429 else "retry_exhausted"
            if not retry:
                raise EdgarError("transport_error")
            if attempt == options.retries:
                raise EdgarError(retry_code)
        raise EdgarError("retry_exhausted")

    def _acquire(
        self,
        declarations: Iterable[EdgarSourceDeclaration | Mapping[str, object]],
        observation_start: str,
        observation_end: str,
        options: EdgarFetchOptions,
    ) -> EdgarAcquisition:
        failure: EdgarErrorCode | None = None
        items: tuple[EdgarSourceDeclaration, ...] = ()
        try:
            start = _canonical_date(observation_start)
            end = _canonical_date(observation_end)
            if date.fromisoformat(start) > date.fromisoformat(end):
                raise _Invalid()
            parsed_items: list[EdgarSourceDeclaration] = []
            for item in declarations:
                if len(parsed_items) >= options.page_limit:
                    raise EdgarError("budget_exceeded")
                parsed_items.append(_parse_declaration(item))
            items = tuple(parsed_items)
        except EdgarError as error:
            failure = error.code
        except Exception:
            failure = "configuration"
        if failure is not None:
            raise EdgarError(failure) from None
        if len({item.cik for item in items}) != len(items):
            raise EdgarError("configuration")
        if len({item.series_id for item in items}) != len(items):
            raise EdgarError("configuration")
        if not items:
            empty = validate_events(pd.DataFrame(columns=EVENT_COLUMNS))
            return EdgarAcquisition(
                empty,
                (),
                (),
                (),
                {
                    "provider": "SEC_EDGAR",
                    "endpoint": "companyfacts",
                    "page_count": 0,
                    "response_bytes": 0,
                    "qualification_status": "pending_qualification",
                },
            )
        user_agent = self._resolve_user_agent()
        raw_facts: list[EdgarFact] = []
        frames: list[pd.DataFrame] = []
        receipts: list[ResponseReceipt] = []
        total_bytes = 0
        for declaration in items:
            payload, body, status, request_bytes = self._request(
                declaration, options, user_agent, total_bytes
            )
            total_bytes += request_bytes
            retrieved_at = _timestamp(self._clock)
            safe_payload = _safe_object(payload, (user_agent,))
            try:
                facts, events = _companyfacts(
                    safe_payload, declaration, start, end,
                    max_facts=options.max_facts - len(raw_facts),
                )
            except EdgarError as error:
                failure = error.code
            except Exception:
                failure = "malformed_facts"
            if failure is not None:
                raise EdgarError(failure) from None
            raw_facts.extend(facts)
            if not events.empty:
                frames.append(events)
            receipt_payload = safe_payload
            if safe_payload != payload or _sensitive_string(body.decode("utf-8", errors="replace"), (user_agent,)):
                body_kind: Literal["http_entity_bytes", "withheld_sensitive_entity"] = "withheld_sensitive_entity"
                entity_bytes: bytes | None = None
            else:
                body_kind = "http_entity_bytes"
                entity_bytes = body
            receipts.append(ResponseReceipt(
                RequestScope("companyfacts", {
                    "cik": declaration.cik, "taxonomy": declaration.taxonomy,
                    "concepts": list(declaration.concepts),
                }),
                retrieved_at, status, body_kind, entity_bytes, receipt_payload,
            ))
        if not frames:
            raise EdgarError("no_usable_facts")
        events = validate_events(pd.concat(frames, ignore_index=True, sort=False))
        provenance: dict[str, JSONValue] = {
            "provider": "SEC_EDGAR",
            "api_origin": EDGAR_API_ORIGIN,
            "endpoint": "companyfacts",
            "unit": "USD",
            "raw_fields": ["start", "end", "filed", "accn", "form", "val", "fy", "fp", "frame"],
            "effective_known_at": "filed + 1 calendar day at 00:00 UTC",
            "duration_filter": "delegated to fiscal_revenue_events (70-110 days)",
            "page_count": len(receipts),
            "response_bytes": total_bytes,
            "qualification_status": "pending_qualification",
        }
        events.attrs["raw_facts"] = [fact.to_dict() for fact in raw_facts]
        events.attrs["edgar_receipts"] = [receipt.legacy_evidence() for receipt in receipts]
        events.attrs["edgar_provenance"] = deepcopy(provenance)
        events.attrs["source_declarations"] = [item.to_dict() for item in items]
        return EdgarAcquisition(events, tuple(raw_facts), items, tuple(receipts), provenance)

    def acquire(
        self,
        declarations: Iterable[EdgarSourceDeclaration | Mapping[str, object]],
        observation_start: str,
        observation_end: str,
        *,
        options: EdgarFetchOptions | FetchOptions | None = None,
    ) -> EdgarAcquisition:
        """Acquire declared CIKs and return raw facts plus fiscal events."""
        failure: EdgarErrorCode | None = None
        bounds: EdgarFetchOptions | None = None
        if options is None:
            bounds = EdgarFetchOptions()
        elif isinstance(options, EdgarFetchOptions):
            bounds = options
        elif isinstance(options, FetchOptions):
            try:
                bounds = EdgarFetchOptions(timeout=options.timeout, retries=options.retries,
                                           page_limit=options.page_limit)
            except Exception:
                failure = "configuration"
        else:
            failure = "configuration"
        if failure is not None or bounds is None:
            raise EdgarError(failure or "configuration") from None
        result: EdgarAcquisition | None = None
        try:
            result = self._acquire(declarations, observation_start, observation_end, bounds)
        except EdgarError as error:
            failure = error.code
        except Exception:
            failure = "malformed_facts"
        if failure is not None:
            raise EdgarError(failure) from None
        assert result is not None
        return result


CompanyFactsClient = EdgarClient
