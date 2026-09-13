"""Detached ALFRED acquisition snapshots, without credentials or cache identities.

Containers and frames are copied on entry and on public access. Frozen records
alone do not make pandas/JSON immutable: private storage is owned by the record,
and each public mutable view belongs to its caller. Event object cells contain
validated scalar dates/strings/numbers; frame attrs are explicitly deep-copied.
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field
from datetime import datetime
from typing import Literal, TypedDict

import pandas as pd

from abacus_core.types import JSONValue

__all__ = ["RequestScope", "ResponseReceipt", "SeriesAcquisition", "DateProvenance",
           "RawObservation", "RawMissingObservation", "AcquisitionResult"]


class RawObservation(TypedDict):
    series: str
    date: str
    realtime_start: str
    realtime_end: str
    value: str | int | float | None


class RawMissingObservation(TypedDict):
    """A raw ALFRED missing row plus its explicit temporal interpretation.

    The provider fields remain byte-for-byte date/value text.  The additional
    fields are derived by the normalizer and make a missing row a first-class
    version record without changing the finite six-column event frame.
    """

    series: str
    date: str
    realtime_start: str
    realtime_end: str
    value: str | int | float | None
    period_start: str
    period_end: str
    known_at: str
    version: str
    state: Literal["missing", "withdrawn"]


@dataclass(frozen=True, slots=True)
class DateProvenance:
    raw_realtime_start_source: str = "ALFRED date-only realtime_start"
    precision: Literal["day"] = "day"
    known_at_policy: str = "realtime_start + 1 calendar day at 00:00 UTC"
    verified_source_release_timestamp: None = None
    verified_source_release_timestamp_status: Literal["absent_unverified"] = "absent_unverified"
    scoring_truth_policy: str = "earliest supplied archive, not certified original release"

    def to_dict(self) -> dict[str, JSONValue]:
        return {"raw_realtime_start_source": self.raw_realtime_start_source,
                "precision": self.precision, "known_at_policy": self.known_at_policy,
                "verified_source_release_timestamp": self.verified_source_release_timestamp,
                "verified_source_release_timestamp_status": self.verified_source_release_timestamp_status,
                "scoring_truth_policy": self.scoring_truth_policy}


@dataclass(frozen=True, slots=True, init=False)
class RequestScope:
    endpoint: str
    _params: dict[str, JSONValue] = field(repr=False)

    def __init__(self, endpoint: str, params: dict[str, JSONValue]) -> None:
        object.__setattr__(self, "endpoint", endpoint)
        object.__setattr__(self, "_params", deepcopy(params))

    @property
    def params(self) -> dict[str, JSONValue]:
        return deepcopy(self._params)

    def to_dict(self) -> dict[str, JSONValue]:
        return {"endpoint": self.endpoint, "params": self.params}


@dataclass(frozen=True, slots=True, init=False)
class ResponseReceipt:
    """A successful response, with source-byte availability explicitly recorded.

    entity_bytes are decoded HTTP entity bytes, not compressed wire bytes. They
    are retained exactly only if safe to carry. Sensitive bodies are withheld,
    never redacted/re-encoded and labeled original. JSON-only legacy responses
    have no entity bytes. payload is always the detached, sanitized JSON view.
    This is evidence of retrieval, not an atomic-source or release certificate.
    """

    scope: RequestScope
    retrieved_at_utc: datetime
    status_code: int | None
    body_kind: Literal["http_entity_bytes", "unavailable_legacy_json", "withheld_sensitive_entity"]
    entity_bytes: bytes | None = field(repr=False)
    _payload: dict[str, JSONValue] = field(repr=False)

    def __init__(
        self, scope: RequestScope, retrieved_at_utc: datetime, status_code: int | None,
        body_kind: Literal["http_entity_bytes", "unavailable_legacy_json", "withheld_sensitive_entity"],
        entity_bytes: bytes | None, payload: dict[str, JSONValue],
    ) -> None:
        if (body_kind == "http_entity_bytes") != (entity_bytes is not None):
            raise ValueError("Receipt byte availability contradicts body kind")
        object.__setattr__(self, "scope", deepcopy(scope))
        object.__setattr__(self, "retrieved_at_utc", retrieved_at_utc)
        object.__setattr__(self, "status_code", status_code)
        object.__setattr__(self, "body_kind", body_kind)
        object.__setattr__(self, "entity_bytes", entity_bytes)
        object.__setattr__(self, "_payload", deepcopy(payload))

    @property
    def payload(self) -> dict[str, JSONValue]:
        return deepcopy(self._payload)

    def legacy_evidence(self) -> dict[str, JSONValue]:
        """The original attrs JSON schema, with no byte objects added to it."""
        return {"retrieved_at_utc": self.retrieved_at_utc.isoformat(),
                "request_scope": self.scope.to_dict(), "response": self.payload}


@dataclass(frozen=True, slots=True)
class SeriesAcquisition:
    series_id: str
    metadata: ResponseReceipt
    observation_pages: tuple[ResponseReceipt, ...]


@dataclass(frozen=True, slots=True, init=False)
class AcquisitionResult:
    """Finite events and durable source evidence with caller-owned copy views.

    Created by AlfredClient after the canonical event validator. Editing a
    returned frame, attrs, raw row, tombstone row, metadata payload or scope
    never edits this snapshot or another view. ``raw_missing_observations``
    preserves the raw five-field provider evidence; ``tombstone_events`` adds
    derived period timing, known-at, version and state fields. No credential,
    transport or client is retained.
    """

    _events: pd.DataFrame = field(repr=False, compare=False)
    _raw_observations: tuple[RawObservation, ...] = field(repr=False)
    _raw_missing: tuple[RawObservation, ...] = field(repr=False)
    _tombstones: tuple[RawMissingObservation, ...] = field(repr=False)
    acquisitions: tuple[SeriesAcquisition, ...]
    date_provenance: DateProvenance
    _provenance: dict[str, JSONValue] = field(repr=False)

    def __init__(
        self, events: pd.DataFrame, raw_observations: list[RawObservation],
        raw_missing_observations: list[RawObservation],
        acquisitions: tuple[SeriesAcquisition, ...], provenance: dict[str, JSONValue],
        *, tombstone_observations: list[RawMissingObservation] | None = None,
    ) -> None:
        frame = events.copy(deep=True)
        frame.attrs = deepcopy(events.attrs)
        object.__setattr__(self, "_events", frame)
        object.__setattr__(self, "_raw_observations", tuple(deepcopy(raw_observations)))
        object.__setattr__(self, "_raw_missing", tuple(deepcopy(raw_missing_observations)))
        object.__setattr__(self, "_tombstones", tuple(deepcopy(tombstone_observations or [])))
        object.__setattr__(self, "acquisitions", deepcopy(acquisitions))
        object.__setattr__(self, "date_provenance", DateProvenance())
        object.__setattr__(self, "_provenance", deepcopy(provenance))

    @property
    def events(self) -> pd.DataFrame:
        frame = self._events.copy(deep=True)
        frame.attrs = deepcopy(self._events.attrs)
        return frame

    @property
    def raw_observations(self) -> tuple[RawObservation, ...]:
        return deepcopy(self._raw_observations)

    @property
    def raw_missing_observations(self) -> tuple[RawObservation, ...]:
        return deepcopy(self._raw_missing)

    @property
    def tombstone_events(self) -> tuple[RawMissingObservation, ...]:
        """Detached missing/withdrawn version records with derived timing."""
        return deepcopy(self._tombstones)

    @property
    def provenance(self) -> dict[str, JSONValue]:
        return deepcopy(self._provenance)

    @property
    def receipts(self) -> tuple[ResponseReceipt, ...]:
        return tuple(receipt for item in self.acquisitions
                     for receipt in (item.metadata, *item.observation_pages))
