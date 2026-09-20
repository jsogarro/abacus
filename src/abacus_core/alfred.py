"""Canonical typed ALFRED normalization and explicitly injected acquisition.

The adapter preserves raw date-only vintage fields and converts observations to
the shared Abacus event contract. It never fetches a latest fallback, invents a
release timestamp, or substitutes stale values for missing/withdrawn versions.

Pure imports/normalization require only pandas/NumPy and stdlib. Credentials,
HTTP, clock and configuration resources are used only on acquisition paths.
Legacy call shapes forward to the same client and retain their attrs schema.
"""
from __future__ import annotations

import math
import os
import re
from collections.abc import Callable, Iterable, Mapping
from copy import deepcopy
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from typing import TYPE_CHECKING, Literal, Protocol, TypeGuard, TypedDict, Unpack, cast

import pandas as pd

from abacus_core.temporal import (
    _detach_attrs,
    CallableTemporalSidecar as CallableTemporalSidecar,
    DateLike as DateLike, EVENT_COLUMNS as EVENT_COLUMNS,
    TOMBSTONE_COLUMNS as TOMBSTONE_COLUMNS,
    events_asof_state as events_asof_state,
    events_asof_with_state as events_asof_with_state,
    events_with_state as events_with_state,
    TemporalSidecar as TemporalSidecar, attach_temporal_sidecar as attach_temporal_sidecar,
    events_asof as events_asof, first_disclosed as first_disclosed,
    validate_events as validate_events,
    validate_tombstone_events as validate_tombstone_events,
)
from abacus_core.alfred_types import (
    AcquisitionResult as AcquisitionResult, DateProvenance, RawObservation,
    RawMissingObservation, RequestScope, ResponseReceipt as ResponseReceipt, SeriesAcquisition,
)
from abacus_core.transport import HTTPTransport, KeyProvider, QueryParams, TransportError, UTCClock
from abacus_core.types import FetchOptions, JSONValue, SelectionPurpose, decode_json

if TYPE_CHECKING:
    from abacus_core.contracts import AcquisitionRequestV1
    from abacus_core.provenance import EconomicObservationV1
    from abacus_core.series import ResourceRoot, SeriesContract, SeriesDeclaration, SeriesRegistry


class LegacyResponse(Protocol):
    """Compatibility response; status/content may be absent on JSON-only fakes."""

    def raise_for_status(self) -> None: ...
    def json(self) -> object: ...


type LegacyTransport = Callable[[str, QueryParams, float], LegacyResponse]


class LegacyFetchKwargs(TypedDict, total=False):
    as_of: object
    transport: LegacyTransport | None
    timeout: float
    retries: int
    page_limit: int


def _dictionary(value: object) -> TypeGuard[dict[object, object]]:
    # Unvalidated legacy dictionaries can contain arbitrary extra keys.
    # Only evidence copying narrows those keys to strings.
    return type(value) is dict


def _list(value: object) -> TypeGuard[list[object]]:
    return type(value) is list


FRED_BASE_URL = "https://api.stlouisfed.org/fred/"
FRED_REALTIME_START = "1776-07-04"
FRED_REALTIME_END = "9999-12-31"
FRED_OUTPUT_TYPE_ALL_VINTAGES = 1
FRED_PAGE_LIMIT = 100000
FRED_TIMEOUT_SECONDS = 30
FRED_MAX_TIMEOUT_SECONDS = 120
FRED_RETRIES = 2
FRED_MAX_RETRIES = 5
RETRYABLE_HTTP_STATUSES = {408, 429, 500, 502, 503, 504}
SUPPORTED_CADENCES = {"M", "D", "W", "Q"}
OPEN_REALTIME_END = date.fromisoformat(FRED_REALTIME_END)

_POLICY_CADENCE = {
    "calendar_month": "M",
    "month_end_sample": "M",
    "calendar_quarter": "Q",
    "observation_day": "D",
    "week_ending_saturday": "W",
    "week_ending_friday": "W",
    "monday_point": "W",
}
_ALLOWED_ENDPOINT_LABELS = {
    "series": "series",
    "series/observations": "series/observations",
}
_FREQUENCY_TO_POLICY = {
    "Monthly": "calendar_month",
    "Monthly, End of Period": "month_end_sample",
    "Quarterly": "calendar_quarter",
    "Daily": "observation_day",
    "Daily, 7-Day": "observation_day",
    "Weekly, Ending Saturday": "week_ending_saturday",
    "Weekly, Ending Friday": "week_ending_friday",
    "Weekly, Ending Monday": "monday_point",
}


class _RetryableHTTPStatus(RuntimeError):
    def __init__(self, status: int) -> None:
        self.status = int(status)


class _NonRetryableHTTPStatus(RuntimeError):
    def __init__(self, status: int) -> None:
        self.status = int(status)


def _read_fred_key() -> str:
    """Explicit environment provider; the notebook adapter adds Colab support."""
    key = os.environ.get("FRED_API_KEY")
    if not key:
        raise RuntimeError("FRED_API_KEY not found (Colab Secrets or env var).")
    return str(key)


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _retrieval_time(clock: UTCClock) -> datetime:
    try:
        value = clock()
        if isinstance(value, datetime) and value.tzinfo is not None and value.utcoffset() == timedelta(0):
            return value
    except Exception:
        pass
    raise RuntimeError("FRED retrieval clock must return an aware UTC datetime") from None


def _key_from(provider: KeyProvider) -> str:
    message = "FRED key provider failed"
    try:
        key = provider()
        if type(key) is str and key:
            return key
        message = "FRED_API_KEY not found (Colab Secrets or env var)."
    except Exception as error:
        if error.args == ("FRED_API_KEY not found (Colab Secrets or env var).",):
            message = "FRED_API_KEY not found (Colab Secrets or env var)."
    raise RuntimeError(message) from None


def _configuration_call[T](action: Callable[[], T]) -> T:
    """Reuse registry validation while detaching parser/path exception state.

    The authority's primary diagnostics use fixed schema labels. Its exception
    causes can retain a supplied date, JSON document or local path, so those
    causes must not escape through an acquisition entry point.
    """
    from abacus_core.series import SeriesConfigError
    try:
        return action()
    except SeriesConfigError as error:
        message = str(error)
    except Exception:
        message = "ALFRED configuration could not be loaded or validated"
    raise SeriesConfigError(message) from None


def _safe_endpoint(endpoint: str) -> str:
    if type(endpoint) is not str:
        raise ValueError("FRED endpoint must be a string")
    text = endpoint.split("?", 1)[0].strip("/")
    return _ALLOWED_ENDPOINT_LABELS.get(text, "endpoint")


def _validate_fetch_options(*, timeout: int | float, retries: int,
                            page_limit: int = FRED_PAGE_LIMIT) -> None:
    if type(timeout) not in (int, float) or not 0 < timeout <= FRED_MAX_TIMEOUT_SECONDS:
        raise ValueError("FRED timeout must be finite and between 0 and 120 seconds")
    if type(retries) is not int or retries < 0 or retries > FRED_MAX_RETRIES:
        raise ValueError("FRED retry count must be an integer between 0 and 5")
    if type(page_limit) is not int or not 1 <= page_limit <= FRED_PAGE_LIMIT:
        raise ValueError("FRED page limit must be an integer from 1 to 100000")


def _response_status(response: object) -> int | None:
    status: object = getattr(response, "status_code", None)
    if status is None:
        return None
    if type(status) is not int or not isinstance(status, int) or not 100 <= status <= 599:
        raise ValueError("FRED response status is malformed")
    return status


def _http_error_status(error: BaseException) -> int | None:
    response: object = getattr(error, "response", None)
    return _response_status(response) if response is not None else None


def _is_retryable_transport_error(error: BaseException) -> bool:
    if isinstance(error, TransportError):
        return error.retryable
    try:
        import requests
        retryable = (requests.exceptions.Timeout, requests.exceptions.ConnectionError)
        if isinstance(error, retryable):
            return True
        if isinstance(error, requests.exceptions.HTTPError):
            status = _http_error_status(error)
            return status in RETRYABLE_HTTP_STATUSES
    except Exception:
        return False
    return False


@dataclass(frozen=True)
class _FetchedJSON:
    payload: dict[object, object]
    entity_bytes: bytes | None
    status_code: int | None


def _requests_get(url: str, params: QueryParams, timeout: float) -> LegacyResponse:
    import requests
    return requests.get(url, params=params, timeout=timeout)


def _fetch_json(endpoint: str, params: QueryParams, *, timeout: float,
                retries: int, http: HTTPTransport | None = None,
                legacy: LegacyTransport | None = None) -> _FetchedJSON:
    _validate_fetch_options(timeout=timeout, retries=retries)
    safe = _safe_endpoint(endpoint)
    url = FRED_BASE_URL + endpoint.lstrip("/")
    attempts = retries + 1
    for attempt in range(attempts):
        retryable = False
        message = f"FRED {safe} request failed; check source access and retry"
        try:
            if http is not None:
                response = http.get(url, params=params, timeout=timeout)
                status = _response_status(response)
                if status is None:
                    raise ValueError("FRED response status is malformed")
            else:
                legacy_response = (legacy if legacy is not None else _requests_get)(url, params, timeout)
                status = _response_status(legacy_response)
            if status in RETRYABLE_HTTP_STATUSES:
                raise _RetryableHTTPStatus(status)
            if status is not None and status >= 400:
                raise _NonRetryableHTTPStatus(status)
            content: bytes | None
            if http is not None:
                content = response.content
                if type(content) is not bytes:
                    raise ValueError("FRED response content is malformed")
                payload: object = decode_json(content)
            else:
                legacy_response.raise_for_status()
                raw: object = getattr(legacy_response, "content", None)
                content = raw if isinstance(raw, bytes) else None
                payload = decode_json(content) if content is not None else legacy_response.json()
            if not _dictionary(payload):
                raise ValueError("JSON root must be an object")
            return _FetchedJSON(payload, content, status)
        except _RetryableHTTPStatus:
            retryable = True
        except _NonRetryableHTTPStatus as error:
            message = f"FRED {safe} request failed with HTTP status {error.status}"
        except TransportError as error:
            retryable = error.retryable
        except RuntimeError:
            pass
        except ValueError:
            message = f"FRED {safe} returned malformed JSON"
        except Exception as error:
            retryable = _is_retryable_transport_error(error) if http is None else False
        if retryable:
            if attempt < retries:
                continue
            message = (f"FRED {safe} request failed after {attempts} attempts; "
                       "retryable source access error")
        # Raise outside exception handlers: SDK/parser exception state may hold
        # authenticated URLs or input documents, even with 'from None'.
        raise RuntimeError(message) from None
    raise RuntimeError(f"FRED {safe} request failed; check source access and retry")


def fred_get_json(endpoint: str, params: QueryParams, *, timeout: float = FRED_TIMEOUT_SECONDS,
                  retries: int = FRED_RETRIES, transport: LegacyTransport | None = None) -> dict[object, object]:
    """Legacy one-page API; optional callable responses may expose only json()."""
    return _fetch_json(endpoint, params, timeout=timeout, retries=retries, legacy=transport).payload


def _date_string(value: object, field: str) -> str:
    if type(value) is not str or not isinstance(value, str) or len(value) != 10:
        raise ValueError(f"ALFRED {field} is missing or not an ISO date")
    try:
        parsed = date.fromisoformat(value)
    except ValueError:
        pass
    else:
        if parsed.isoformat() == value:
            return value
    raise ValueError(f"ALFRED {field} is missing or not an ISO date") from None


def _pd_date(value: str, field: str) -> pd.Timestamp:
    try:
        return pd.Timestamp(date.fromisoformat(value)).as_unit("ns")
    except Exception:
        raise ValueError(f"ALFRED {field} is outside the supported timestamp range") from None


type _ObservationKey = tuple[str, pd.Timestamp, pd.Timestamp]
type _MissingState = Literal["missing", "withdrawn"]


class AlfredTemporalPayload(TypedDict):
    """Lossless ALFRED metadata needed by the shared temporal selector."""

    raw_missing_observations: list[RawObservation]
    tombstone_observations: list[RawMissingObservation]
    period_policies: dict[str, str]
    state_explicit: bool


def _known_at_text(value: pd.Timestamp) -> str:
    return value.isoformat(timespec="microseconds") + "Z"


def _known_at_for(raw_start: str) -> pd.Timestamp:
    try:
        return _pd_date(raw_start, "realtime_start") + pd.Timedelta(days=1)
    except (ValueError, OverflowError):
        raise ValueError("ALFRED realtime_start is outside the supported timestamp range") from None


def _validated_missing_observations(
    supplied: object, period_policies: Mapping[str, str]
) -> tuple[list[RawObservation], list[RawMissingObservation]]:
    if supplied is None:
        return [], []
    if type(supplied) is not list:
        raise ValueError("ALFRED missing observation sidecar is malformed")
    fields = {"series", "date", "realtime_start", "realtime_end", "value"}
    state_fields = {"period_start", "period_end", "known_at", "version", "state"}
    raw_result: list[RawObservation] = []
    event_result: list[RawMissingObservation] = []
    seen: set[tuple[str, str, str, str]] = set()
    intervals: dict[tuple[str, str], list[tuple[date, date]]] = {}
    for item in supplied:
        if not _dictionary(item) or set(item) not in (fields, fields | state_fields):
            raise ValueError("ALFRED missing observation sidecar is malformed")
        series_id = _series_id(item["series"])
        raw_date = _date_string(item["date"], "date")
        raw_start = _date_string(item["realtime_start"], "realtime_start")
        raw_end = _date_string(item["realtime_end"], "realtime_end")
        if date.fromisoformat(raw_start) > date.fromisoformat(raw_end):
            raise ValueError("ALFRED realtime validity interval is invalid")
        value = item["value"]
        if value is not None and (type(value) is not str or value != "."):
            raise ValueError("ALFRED missing observation sidecar value is malformed")
        identity = (series_id, raw_date, raw_start, raw_end)
        if identity in seen:
            raise ValueError("Duplicate ALFRED raw observation version")
        seen.add(identity)
        intervals.setdefault((series_id, raw_date), []).append(
            (date.fromisoformat(raw_start), date.fromisoformat(raw_end)))
        raw_result.append({"series": series_id, "date": raw_date,
                           "realtime_start": raw_start, "realtime_end": raw_end,
                           "value": value})
        policy = period_policies.get(series_id)
        if policy is None:
            raise ValueError("ALFRED missing observation requires a period policy")
        period_start, period_end = alfred_interval(raw_date, policy)
        expected_known_at = _known_at_for(raw_start)
        expected_period_start = period_start.date().isoformat()
        expected_period_end = period_end.date().isoformat()
        if set(item) == fields:
            supplied_period_start = expected_period_start
            supplied_period_end = expected_period_end
            supplied_known_at = _known_at_text(expected_known_at)
            supplied_version = raw_start
            state: _MissingState = "missing"
        else:
            provided_period_start = item["period_start"]
            provided_period_end = item["period_end"]
            provided_known_at = item["known_at"]
            provided_version = item["version"]
            provided_state = item["state"]
            if type(provided_period_start) is not str or type(provided_period_end) is not str:
                raise ValueError("ALFRED missing observation sidecar is malformed")
            supplied_period_start = provided_period_start
            supplied_period_end = provided_period_end
            if _date_string(supplied_period_start, "period_start") != expected_period_start or \
                    _date_string(supplied_period_end, "period_end") != expected_period_end:
                raise ValueError("ALFRED missing observation interval contradicts period policy")
            if type(provided_known_at) is not str:
                raise ValueError("ALFRED missing observation known_at is malformed")
            supplied_known_at = provided_known_at
            if supplied_known_at != _known_at_text(expected_known_at):
                try:
                    parsed_known_at = pd.Timestamp(supplied_known_at)
                except (TypeError, ValueError):
                    parsed_known_at = None
                if parsed_known_at is None or pd.isna(parsed_known_at):
                    raise ValueError("ALFRED missing observation known_at is malformed")
                if parsed_known_at.tzinfo is not None:
                    parsed_known_at = parsed_known_at.tz_convert("UTC").tz_localize(None)
                if parsed_known_at != expected_known_at:
                    raise ValueError("ALFRED missing observation known_at contradicts realtime_start")
                supplied_known_at = _known_at_text(expected_known_at)
            if type(provided_version) is not str or provided_version != raw_start:
                raise ValueError("ALFRED missing observation version contradicts realtime_start")
            supplied_version = provided_version
            if type(provided_state) is not str or provided_state not in ("missing", "withdrawn"):
                raise ValueError("ALFRED missing observation state is malformed")
            state = cast(_MissingState, provided_state)
        event_result.append({
            "series": series_id, "date": raw_date, "realtime_start": raw_start,
            "realtime_end": raw_end, "value": value,
            "period_start": expected_period_start, "period_end": expected_period_end,
            "known_at": supplied_known_at, "version": supplied_version, "state": state,
        })
    for versions in intervals.values():
        ordered = sorted(versions)
        if any(start <= previous_end for (start, _), (_, previous_end) in zip(ordered[1:], ordered)):
            raise ValueError("ALFRED missing observation validity intervals overlap")
    return raw_result, event_result


def _validated_period_policies(supplied: object) -> dict[str, str]:
    if supplied is None:
        return {}
    if not isinstance(supplied, Mapping):
        raise ValueError("ALFRED period policy sidecar is malformed")
    result: dict[str, str] = {}
    for series_id, policy in supplied.items():
        valid_series = _series_id(series_id)
        if type(policy) is not str or policy not in _POLICY_CADENCE:
            raise ValueError("ALFRED period policy sidecar is malformed")
        result[valid_series] = policy
    return result


def _validated_temporal_payload(raw_missing: object, period_policies: object,
                                tombstone_observations: object = None) -> AlfredTemporalPayload:
    policies = _validated_period_policies(period_policies)
    raw_result, derived_events = _validated_missing_observations(raw_missing, policies)
    if tombstone_observations is None:
        events = derived_events
    else:
        _, events = _validated_missing_observations(tombstone_observations, policies)
        if len(raw_result) != len(events) or any(
                _raw_missing_as_raw(event) != raw for raw, event in zip(raw_result, events)):
            raise ValueError("ALFRED missing observation sidecar is malformed")
    return {
        "raw_missing_observations": raw_result,
        "tombstone_observations": events,
        "period_policies": policies,
        "state_explicit": tombstone_observations is not None,
    }


def make_alfred_temporal_sidecar(
    raw_missing: object, period_policies: object, *, tombstone_observations: object = None
) -> TemporalSidecar[AlfredTemporalPayload]:
    """Build the shared selector metadata from detached ALFRED raw evidence."""
    payload = _validated_temporal_payload(raw_missing, period_policies, tombstone_observations)
    return CallableTemporalSidecar(
        payload, _select_alfred_tombstones, state_selector=_select_alfred_state,
        state_history_selector=_select_alfred_state_history,
    )


def attach_alfred_temporal_sidecar(events: pd.DataFrame, raw_missing: object,
                                   period_policies: object, *,
                                   tombstone_observations: object = None) -> pd.DataFrame:
    """Attach validated ALFRED metadata without changing the finite event columns."""
    return attach_temporal_sidecar(
        events, make_alfred_temporal_sidecar(
            raw_missing, period_policies, tombstone_observations=tombstone_observations))


def _period_policy(period_policies: Mapping[str, str], series_id: str) -> str | None:
    return period_policies.get(series_id)


def _raw_missing_as_raw(row: RawMissingObservation) -> RawObservation:
    return {
        "series": row["series"], "date": row["date"],
        "realtime_start": row["realtime_start"], "realtime_end": row["realtime_end"],
        "value": row["value"],
    }


def _event_key(series: object, period_start: object, period_end: object) -> _ObservationKey:
    series_id = _series_id(series)
    if not isinstance(period_start, pd.Timestamp) or not isinstance(period_end, pd.Timestamp):
        raise ValueError("ALFRED normalized event interval is malformed")
    return series_id, period_start, period_end


def _finite_event_index(events: pd.DataFrame) -> tuple[
        dict[tuple[str, str], set[_ObservationKey]], set[str]]:
    finite_by_date: dict[tuple[str, str], set[_ObservationKey]] = {}
    finite_series: set[str] = set()
    for row in events.to_dict(orient="records"):
        event_key = _event_key(row.get("series"), row.get("period_start"), row.get("period_end"))
        finite_series.add(event_key[0])
        raw_date = row.get("raw_date")
        if raw_date is not None:
            if type(raw_date) is not str:
                raise ValueError("ALFRED raw observation date is malformed")
            finite_by_date.setdefault((event_key[0], raw_date), set()).add(event_key)
    return finite_by_date, finite_series


def _missing_event_key(events: pd.DataFrame, row: RawObservation,
                       period_policies: Mapping[str, str],
                       finite_by_date: dict[tuple[str, str], set[_ObservationKey]],
                       finite_series: set[str]) -> _ObservationKey | None:
    series_id = row["series"]
    candidates = finite_by_date.get((series_id, row["date"]), set())
    policy = _period_policy(period_policies, series_id)
    derived: _ObservationKey | None = None
    if policy is not None:
        start, end = alfred_interval(row["date"], policy)
        derived = (series_id, start, end)
        if candidates and derived not in candidates:
            raise ValueError("ALFRED missing observation interval contradicts events")
    if len(candidates) > 1:
        raise ValueError("ALFRED missing observation matches multiple event intervals")
    selected_key: _ObservationKey | None = next(iter(candidates)) if candidates else derived
    if selected_key is None and series_id in finite_series and policy is None:
        raise ValueError("ALFRED missing observation cannot be aligned to events")
    return selected_key


def _missing_known_at(row: RawMissingObservation) -> pd.Timestamp:
    expected = _known_at_for(row["realtime_start"])
    if row["known_at"] != _known_at_text(expected):
        raise ValueError("ALFRED missing observation known_at is malformed")
    return expected


def _withdrawal_times(events: pd.DataFrame, missing: list[RawMissingObservation],
                      period_policies: Mapping[str, str],
                      cutoff: pd.Timestamp) -> dict[_ObservationKey, pd.Timestamp]:
    """Return the latest known tombstone for each finite event interval.

    The finite snapshot supplied here has already been filtered by the legacy
    selector. A missing row can therefore suppress only a finite row for the
    same exact economic interval, and only after its conservative
    ``realtime_start + 1 day`` availability. A later finite version wins once
    its own availability is reached, even if the withdrawal's raw validity end
    has already passed.
    """
    finite_by_date, finite_series = _finite_event_index(events)

    latest: dict[_ObservationKey, pd.Timestamp] = {}
    for missing_row in missing:
        raw_row = _raw_missing_as_raw(missing_row)
        selected_key = _missing_event_key(events, raw_row, period_policies,
                                          finite_by_date, finite_series)
        if selected_key is None:
            # A missing-before-first-finite row has no finite value to suppress.
            # Retaining it in the raw sidecar is sufficient until a later finite
            # version appears in the archive.
            continue
        known_at = _missing_known_at(missing_row)
        if known_at > cutoff:
            continue
        previous = latest.get(selected_key)
        if previous is not None and previous == known_at:
            raise ValueError("Conflicting ALFRED withdrawal versions")
        if previous is None or known_at > previous:
            latest[selected_key] = known_at
    return latest


def _select_alfred_tombstones(snapshot: pd.DataFrame, payload: AlfredTemporalPayload,
                              cutoff: pd.Timestamp, first: bool) -> pd.DataFrame:
    """Apply ALFRED missing versions to an already selected finite snapshot."""
    snapshot, _ = _detach_attrs(snapshot)
    validated = _validated_temporal_payload(
        payload.get("raw_missing_observations"), payload.get("period_policies"),
        payload.get("tombstone_observations"))
    if first or not validated["tombstone_observations"] or snapshot.empty:
        return snapshot
    withdrawal_at = _withdrawal_times(
        snapshot, validated["tombstone_observations"], validated["period_policies"], cutoff)
    if not withdrawal_at:
        return snapshot
    keep: list[bool] = []
    for _, row in snapshot.iterrows():
        key = _event_key(row.get("series"), row.get("period_start"), row.get("period_end"))
        known_at = row.get("known_at")
        if not isinstance(known_at, pd.Timestamp):
            raise ValueError("ALFRED normalized event availability is malformed")
        keep.append(withdrawal_at.get(key, pd.Timestamp.min) < known_at)
    filtered = snapshot.loc[keep].reset_index(drop=True)
    filtered.attrs = deepcopy(snapshot.attrs)
    return filtered


def _missing_state(events: pd.DataFrame, row: RawMissingObservation,
                   period_policies: Mapping[str, str], *, state_explicit: bool) -> _MissingState:
    """Classify legacy rows while preserving an explicitly supplied state."""
    if state_explicit:
        return row["state"]
    finite_by_date, finite_series = _finite_event_index(events)
    raw_row = _raw_missing_as_raw(row)
    selected_key = _missing_event_key(events, raw_row, period_policies,
                                      finite_by_date, finite_series)
    if selected_key is None:
        return "missing"
    known_at = _missing_known_at(row)
    for _, finite_row in events.iterrows():
        finite_known_at = finite_row.get("known_at")
        if not isinstance(finite_known_at, pd.Timestamp):
            raise ValueError("ALFRED normalized event availability is malformed")
        if _event_key(finite_row.get("series"), finite_row.get("period_start"),
                      finite_row.get("period_end")) == selected_key and finite_known_at < known_at:
            return "withdrawn"
    return "missing"


def _state_row(events: pd.DataFrame, row: RawMissingObservation,
               state: _MissingState, *,
               templates: Mapping[_ObservationKey, Mapping[str, object]],
               ) -> dict[str, object]:
    period_start = _pd_date(row["period_start"], "period_start")
    period_end = _pd_date(row["period_end"], "period_end")
    known_at = _missing_known_at(row)
    # The tombstone inherits the non-overridden columns of the first finite
    # row for its interval, indexed once by the caller.
    template_row = templates.get((row["series"], period_start, period_end))
    data: dict[str, object] = {
        column: template_row[column] if template_row is not None else None
        for column in events.columns if column != "state"
    }
    data.update({
        "series": row["series"], "period_start": period_start, "period_end": period_end,
        "known_at": known_at, "value": math.nan, "version": row["version"],
        "raw_date": row["date"], "raw_realtime_start": row["realtime_start"],
        "raw_realtime_end": row["realtime_end"], "raw_value": row["value"],
        "date": row["date"], "realtime_start": row["realtime_start"],
        "realtime_end": row["realtime_end"], "state": state,
    })
    return data


def _template_index(frame: pd.DataFrame) -> dict[_ObservationKey, dict[str, object]]:
    """First finite row per interval, in frame order, for tombstone templates."""
    templates: dict[_ObservationKey, dict[str, object]] = {}
    for row in frame.to_dict(orient="records"):
        record = cast(dict[str, object], row)
        templates.setdefault(
            _event_key(record.get("series"), record.get("period_start"), record.get("period_end")),
            record)
    return templates


def _state_frame(events: pd.DataFrame, rows: list[dict[str, object]]) -> pd.DataFrame:
    columns = [column for column in events.columns if column != "state"]
    columns.append("state")
    return pd.DataFrame(rows, columns=columns)


def _select_alfred_state(frame: pd.DataFrame, payload: AlfredTemporalPayload,
                         cutoff: pd.Timestamp, first: bool) -> pd.DataFrame:
    """Materialize the latest ALFRED finite or masked state at ``cutoff``."""
    frame, _ = _detach_attrs(frame)
    validated = _validated_temporal_payload(
        payload.get("raw_missing_observations"), payload.get("period_policies"),
        payload.get("tombstone_observations"))
    available = frame.loc[frame.known_at <= cutoff]
    snapshot = available.drop_duplicates(["series", "period_start", "period_end"],
                                         keep="first" if first else "last")
    rows: list[dict[str, object]] = []
    for _, finite_row in snapshot.iterrows():
        data = {column: finite_row[column] for column in frame.columns if column != "state"}
        data["state"] = "finite"
        rows.append(data)
    if first:
        return _state_frame(frame, rows)

    finite_by_date, finite_series = _finite_event_index(frame)
    templates = _template_index(frame)
    candidates: dict[_ObservationKey, tuple[pd.Timestamp, dict[str, object]]] = {}
    for data in rows:
        key = _event_key(data.get("series"), data.get("period_start"), data.get("period_end"))
        known_at = data.get("known_at")
        if not isinstance(known_at, pd.Timestamp):
            raise ValueError("ALFRED normalized event availability is malformed")
        candidates[key] = (known_at, data)
    for missing_row in validated["tombstone_observations"]:
        if missing_row["series"] not in finite_series:
            continue
        raw_row = _raw_missing_as_raw(missing_row)
        missing_key = _missing_event_key(frame, raw_row, validated["period_policies"],
                                         finite_by_date, finite_series)
        if missing_key is None:
            continue
        known_at = _missing_known_at(missing_row)
        if known_at > cutoff:
            continue
        state = _missing_state(
            frame, missing_row, validated["period_policies"],
            state_explicit=validated["state_explicit"])
        data = _state_row(frame, missing_row, state, templates=templates)
        previous = candidates.get(missing_key)
        if previous is not None and previous[0] == known_at:
            raise ValueError("Conflicting ALFRED state versions")
        if previous is None or known_at > previous[0]:
            candidates[missing_key] = (known_at, data)
    return _state_frame(frame, [data for _, data in candidates.values()])


def _select_alfred_state_history(frame: pd.DataFrame,
                                 payload: AlfredTemporalPayload) -> pd.DataFrame:
    """Materialize every finite and missing ALFRED version in archive order."""
    # Work attrs-free: pandas would otherwise deep-copy the raw-observation
    # payload on every operation below.
    frame, _ = _detach_attrs(frame)
    validated = _validated_temporal_payload(
        payload.get("raw_missing_observations"), payload.get("period_policies"),
        payload.get("tombstone_observations"))
    columns = [column for column in frame.columns if column != "state"]
    rows = [{**{column: record[column] for column in columns}, "state": "finite"}
            for record in frame.to_dict(orient="records")]
    finite_by_date, finite_series = _finite_event_index(frame)
    # Index the first finite row per interval once instead of scanning the
    # whole frame per tombstone (3,579 scans over 689k rows on the v5 snapshot).
    templates = _template_index(frame)
    for missing_row in validated["tombstone_observations"]:
        raw_row = _raw_missing_as_raw(missing_row)
        if _missing_event_key(frame, raw_row, validated["period_policies"],
                              finite_by_date, finite_series) is None:
            continue
        rows.append(_state_row(
            frame, missing_row,
            _missing_state(frame, missing_row, validated["period_policies"],
                           state_explicit=validated["state_explicit"]),
            templates=templates))
    return _state_frame(frame, rows)


def _series_id(value: object) -> str:
    if type(value) is not str or not isinstance(value, str) or re.fullmatch(r"[A-Z][A-Z0-9_]{0,63}", value) is None:
        raise ValueError("ALFRED series id must be a nonempty provider identifier string")
    return value


def _metadata_text(value: object) -> str:
    if type(value) is not str or not isinstance(value, str) or not value.strip():
        raise ValueError("ALFRED metadata fields must be nonempty strings")
    return value


def _declared_map(declarations: Iterable[Mapping[str, object]] | None) -> dict[str, dict[object, object]]:
    result: dict[str, dict[object, object]] = {}
    if isinstance(declarations, (str, bytes, dict, bool)):
        raise ValueError("ALFRED declarations must be a collection of rows")
    for row in () if declarations is None else declarations:
        if not _dictionary(row):
            raise ValueError("ALFRED declaration rows must include an id")
        sid = _series_id(row.get("id"))
        if sid in result:
            raise ValueError("Duplicate ALFRED declaration id")
        _validate_cadence_policy(row.get("native_cadence"), row.get("provider_frequency"),
                                 row.get("period_policy"))
        for key in ("provider_frequency", "units", "seasonal_adjustment"):
            if key in row:
                _metadata_text(row[key])
        result[sid] = row
    return result


def _metadata_frequency(metadata: Mapping[str, object]) -> tuple[str | None, str | None]:
    if type(metadata) is not dict:
        raise ValueError("FRED series metadata is malformed")
    for key in ("id", "frequency_short", "frequency", "units", "seasonal_adjustment"):
        if key in metadata:
            _metadata_text(metadata[key])
    if "id" in metadata:
        _series_id(metadata["id"])
    short = _metadata_text(metadata["frequency_short"]) if "frequency_short" in metadata else None
    label = _metadata_text(metadata["frequency"]) if "frequency" in metadata else None
    if short is not None and short not in SUPPORTED_CADENCES:
        raise ValueError("Unsupported ALFRED source cadence")
    if label is not None and label not in _FREQUENCY_TO_POLICY:
        raise ValueError("Unsupported ALFRED provider frequency")
    return short, label


def _metadata_matches(metadata: Mapping[str, object], key: str, expected: object, message: str) -> None:
    if expected is None:
        return
    actual = metadata.get(key)
    if actual is not None and actual != expected:
        raise ValueError(message)


def _validate_cadence_policy(native_cadence: object, provider_frequency: object,
                             period_policy: object) -> None:
    cadence = _metadata_text(native_cadence)
    policy = _metadata_text(period_policy)
    if cadence not in SUPPORTED_CADENCES or policy not in _POLICY_CADENCE:
        raise ValueError("Unsupported ALFRED source cadence")
    if _POLICY_CADENCE[policy] != cadence:
        raise ValueError("ALFRED declaration cadence contradicts period policy")
    if provider_frequency is not None:
        label = _metadata_text(provider_frequency)
        if label not in _FREQUENCY_TO_POLICY:
            raise ValueError("Unsupported ALFRED provider frequency")
        if _FREQUENCY_TO_POLICY[label] != policy:
            raise ValueError("FRED metadata frequency contradicts ALFRED declaration")


def _policy_from_metadata(metadata: Mapping[str, object]) -> tuple[str, str, str]:
    short, label = _metadata_frequency(metadata)
    if label is not None and label in _FREQUENCY_TO_POLICY:
        policy = _FREQUENCY_TO_POLICY[label]
        cadence = _POLICY_CADENCE[policy]
        if short and short != cadence:
            raise ValueError("FRED metadata cadence contradicts frequency label")
        return _POLICY_CADENCE[policy], label, policy
    if short == "M":
        return "M", label or "Monthly", "calendar_month"
    if short == "D":
        return "D", label or "Daily", "observation_day"
    if short == "Q":
        return "Q", label or "Quarterly", "calendar_quarter"
    raise ValueError("Unsupported ALFRED source cadence")


def _policy_from_declaration(series_id: str, declaration: dict[object, object] | None,
                             metadata: Mapping[str, object]) -> tuple[str, str, str]:
    short, label = _metadata_frequency(metadata)
    _metadata_matches(metadata, "id", series_id, "FRED metadata id contradicts request")
    if declaration is None:
        return _policy_from_metadata(metadata)
    if declaration.get("id") != series_id:
        raise ValueError("ALFRED declaration id does not match request")
    cadence = declaration.get("native_cadence")
    policy = declaration.get("period_policy")
    provider_frequency = declaration.get("provider_frequency")
    _validate_cadence_policy(cadence, provider_frequency, policy)
    cadence = _metadata_text(cadence)
    policy = _metadata_text(policy)
    provider_frequency = _metadata_text(provider_frequency) if provider_frequency is not None else None
    _metadata_matches(metadata, "units", declaration.get("units"),
                      "FRED metadata units contradict ALFRED declaration")
    _metadata_matches(metadata, "seasonal_adjustment", declaration.get("seasonal_adjustment"),
                      "FRED metadata adjustment contradicts ALFRED declaration")
    if short and short != cadence:
        raise ValueError("FRED metadata cadence contradicts ALFRED declaration")
    if label and provider_frequency and label != provider_frequency:
        raise ValueError("FRED metadata frequency contradicts ALFRED declaration")
    if label is not None and label in _FREQUENCY_TO_POLICY and _FREQUENCY_TO_POLICY[label] != policy:
        raise ValueError("FRED metadata frequency contradicts ALFRED declaration")
    frequency = provider_frequency or label or next(
        name for name, declared_policy in _FREQUENCY_TO_POLICY.items() if declared_policy == policy)
    return cadence, frequency, policy


def _require_weekday(obs: pd.Timestamp, weekday: int, policy: str) -> None:
    if obs.weekday() != weekday:
        raise ValueError(f"ALFRED observation date does not match {policy}")


def alfred_interval(raw_date: str, period_policy: str) -> tuple[pd.Timestamp, pd.Timestamp]:
    """Return the declared inclusive economic interval for one raw ALFRED date."""
    if type(period_policy) is not str or period_policy not in _POLICY_CADENCE:
        raise ValueError("Unsupported ALFRED period policy")
    raw = _date_string(raw_date, "date")
    obs = _pd_date(raw, "date")
    if period_policy == "calendar_month":
        if obs.day != 1:
            raise ValueError("ALFRED monthly observation date must be month start")
        return obs.to_period("M").start_time, obs + pd.offsets.MonthEnd(0)
    if period_policy == "month_end_sample":
        if obs.day != 1:
            raise ValueError("ALFRED monthly observation date must be month start")
        end = obs + pd.offsets.MonthEnd(0)
        return end, end
    if period_policy == "calendar_quarter":
        start = obs.to_period("Q").start_time
        if obs != start:
            raise ValueError("ALFRED quarterly observation date must be quarter start")
        return start, obs + pd.offsets.QuarterEnd(0)
    if period_policy == "observation_day":
        return obs, obs
    if period_policy == "week_ending_saturday":
        _require_weekday(obs, 5, period_policy)
        return obs - pd.Timedelta(days=6), obs
    if period_policy == "week_ending_friday":
        _require_weekday(obs, 4, period_policy)
        return obs - pd.Timedelta(days=6), obs
    if period_policy == "monday_point":
        _require_weekday(obs, 0, period_policy)
        return obs, obs
    raise ValueError("Unsupported ALFRED period policy")


def _clean_value(value: object) -> float:
    if type(value) not in (str, int, float) or not isinstance(value, (str, int, float)):
        raise ValueError("ALFRED observation value must be a numeric string or number")
    if value == "." or value is None:
        raise ValueError("ALFRED missing or withdrawn observation version is unsupported")
    try:
        numeric = float(value)
    except (TypeError, ValueError, OverflowError):
        pass
    else:
        if not math.isfinite(numeric):
            raise ValueError("ALFRED observation value is not finite")
        return numeric
    raise ValueError("ALFRED observation value is not numeric") from None


class _NormalizedRow(TypedDict):
    raw_date: str
    raw_realtime_start: str
    raw_realtime_end: str
    raw_start_date: date
    raw_end_date: date
    value: float | None
    missing: bool
    state: Literal["finite", "missing", "withdrawn"]
    period_start: pd.Timestamp
    period_end: pd.Timestamp
    known_at: pd.Timestamp
    date: str
    realtime_start: str
    realtime_end: str
    raw_value: str | int | float | None


def _raw_evidence(row: _NormalizedRow, *, series_id: str) -> RawObservation:
    return {
        "series": series_id,
        "date": row["raw_date"],
        "realtime_start": row["raw_realtime_start"],
        "realtime_end": row["raw_realtime_end"],
        "value": row["raw_value"],
    }


def _date_provenance() -> dict[str, JSONValue]:
    return DateProvenance().to_dict()


def _empty_event_frame(series_id: str, raw_observations: list[RawObservation],
                       raw_missing: list[RawObservation],
                       tombstone_observations: list[RawMissingObservation], *,
                       native_cadence: str, provider_frequency: str,
                       period_policy: str) -> pd.DataFrame:
    frame = validate_events(pd.DataFrame(columns=list(EVENT_COLUMNS) + [
        "raw_date", "raw_realtime_start", "raw_realtime_end", "raw_value",
        "date", "realtime_start", "realtime_end",
        "native_cadence", "provider_frequency", "period_policy", "availability_convention",
    ]))
    frame.attrs["raw_observations"] = raw_observations
    frame.attrs["raw_missing_observations"] = raw_missing
    frame.attrs["tombstone_observations"] = tombstone_observations
    frame.attrs["date_provenance"] = _date_provenance()
    frame.attrs["frequencies"] = {series_id: native_cadence}
    frame.attrs["period_policies"] = {series_id: period_policy}
    frame.attrs["provider_frequencies"] = {series_id: provider_frequency}
    return attach_alfred_temporal_sidecar(
        frame, raw_missing, {series_id: period_policy},
        tombstone_observations=tombstone_observations)


def _normalized_observation_rows(series_id: str, observations: Iterable[Mapping[str, object]],
                                 *, native_cadence: str, provider_frequency: str,
                                 period_policy: str) -> list[_NormalizedRow]:
    _series_id(series_id)
    _metadata_text(provider_frequency)
    _validate_cadence_policy(native_cadence, provider_frequency, period_policy)
    raw_records: list[_NormalizedRow] = []
    raw_seen: dict[tuple[str, str, str], str | int | float | None] = {}
    for row in observations:
        if not _dictionary(row) or "value" not in row:
            raise ValueError("ALFRED observation row is malformed")
        raw_date = _date_string(row.get("date"), "date")
        raw_start = _date_string(row.get("realtime_start"), "realtime_start")
        raw_end = _date_string(row.get("realtime_end"), "realtime_end")
        raw_start_date = date.fromisoformat(raw_start)
        raw_end_date = date.fromisoformat(raw_end)
        if raw_start_date > raw_end_date:
            raise ValueError("ALFRED realtime validity interval is invalid")
        value = row.get("value")
        if value is not None and not isinstance(value, (str, int, float)):
            raise ValueError("ALFRED observation value must be a numeric string or number")
        raw_value = value
        missing = value is None or (type(value) is str and value == ".")
        numeric = None if missing else _clean_value(value)
        raw_key = (raw_date, raw_start, raw_end)
        if raw_key in raw_seen:
            if raw_seen[raw_key] != raw_value:
                raise ValueError("Conflicting ALFRED raw observation versions")
            raise ValueError("Duplicate ALFRED raw observation version")
        raw_seen[raw_key] = raw_value
        period_start, period_end = alfred_interval(raw_date, period_policy)
        try:
            known_at = _pd_date(raw_start, "realtime_start") + pd.Timedelta(days=1)
        except (ValueError, OverflowError):
            raise ValueError("ALFRED realtime_start is outside the supported timestamp range") from None
        raw_records.append({
            "raw_date": raw_date,
            "raw_realtime_start": raw_start,
            "raw_realtime_end": raw_end,
            "raw_start_date": raw_start_date,
            "raw_end_date": raw_end_date,
            "value": numeric,
            "missing": missing,
            "state": "missing" if missing else "finite",
            "period_start": period_start,
            "period_end": period_end,
            "known_at": known_at,
            "date": raw_date,
            "realtime_start": raw_start,
            "realtime_end": raw_end,
            "raw_value": raw_value,
        })
    return raw_records


def normalize_alfred_observations(series_id: str, observations: Iterable[Mapping[str, object]],
                                  *, native_cadence: str, provider_frequency: str,
                                  period_policy: str) -> pd.DataFrame:
    """Convert ALFRED rows to finite events plus lossless raw evidence.

    Missing or withdrawn rows are retained in ``raw_missing_observations`` and
    participate in latest-as-of selection as tombstones. They never enter the
    finite six-column event contract.
    """
    raw_records = _normalized_observation_rows(
        series_id, observations, native_cadence=native_cadence,
        provider_frequency=provider_frequency, period_policy=period_policy)
    return _events_from_normalized_rows(series_id, raw_records, native_cadence=native_cadence,
                                        provider_frequency=provider_frequency, period_policy=period_policy)


def _events_from_normalized_rows(series_id: str, raw_records: list[_NormalizedRow], *,
                                 native_cadence: str, provider_frequency: str,
                                 period_policy: str) -> pd.DataFrame:
    """Build finite events while validating the complete version timeline.

    Every version, including a missing/withdrawn one, must form one contiguous
    non-overlapping validity sequence. A closed withdrawal must be followed by
    a later finite version; an open terminal withdrawal is retained as a
    permanent tombstone. Missing rows before the first finite version remain
    ordinary unavailable history.
    """
    raw_observations = [_raw_evidence(row, series_id=series_id) for row in raw_records]
    raw_missing: list[RawObservation] = [
        _raw_evidence(row, series_id=series_id) for row in raw_records if row["missing"]
    ]
    if not raw_records:
        return _empty_event_frame(series_id, raw_observations, raw_missing, [],
                                  native_cadence=native_cadence,
                                  provider_frequency=provider_frequency,
                                  period_policy=period_policy)

    records: list[dict[str, object]] = []
    groups: dict[tuple[pd.Timestamp, pd.Timestamp], list[_NormalizedRow]] = {}
    for row in raw_records:
        groups.setdefault((row["period_start"], row["period_end"]), []).append(row)
    for (_period_start, _period_end), group in groups.items():
        ordered = sorted(group, key=lambda item: (item["raw_start_date"], item["raw_end_date"]))
        last_raw_end: date | None = None
        saw_valid = False
        last_valid_end: date | None = None
        last_row_missing = False
        for row in ordered:
            if last_raw_end is not None:
                if row["raw_start_date"] <= last_raw_end:
                    raise ValueError("ALFRED realtime validity intervals overlap")
                if row["raw_start_date"] != last_raw_end + timedelta(days=1):
                    raise ValueError("ALFRED realtime validity intervals must be contiguous")
            if row["missing"]:
                row["state"] = "withdrawn" if saw_valid else "missing"
                last_raw_end = row["raw_end_date"]
                last_row_missing = True
                continue
            saw_valid = True
            last_valid_end = row["raw_end_date"]
            last_raw_end = row["raw_end_date"]
            last_row_missing = False
            records.append({
                "series": series_id,
                "period_start": row["period_start"],
                "period_end": row["period_end"],
                "known_at": row["known_at"],
                "value": row["value"],
                "version": row["raw_realtime_start"],
                "raw_date": row["raw_date"],
                "raw_realtime_start": row["raw_realtime_start"],
                "raw_realtime_end": row["raw_realtime_end"],
                "date": row["date"],
                "realtime_start": row["realtime_start"],
                "realtime_end": row["realtime_end"],
                "raw_value": row["raw_value"],
                "native_cadence": native_cadence,
                "provider_frequency": provider_frequency,
                "period_policy": period_policy,
                "availability_convention": "alfred_realtime_start_next_day_utc",
            })
        if saw_valid:
            if last_row_missing:
                if last_raw_end != OPEN_REALTIME_END:
                    raise ValueError("ALFRED terminal withdrawal interval must be open")
            elif last_valid_end != OPEN_REALTIME_END:
                raise ValueError("ALFRED terminal finite realtime validity interval is unsupported")
    tombstone_observations: list[RawMissingObservation] = [
        {
            **_raw_evidence(row, series_id=series_id),
            "period_start": row["period_start"].date().isoformat(),
            "period_end": row["period_end"].date().isoformat(),
            "known_at": _known_at_text(row["known_at"]),
            "version": row["raw_realtime_start"],
            "state": cast(_MissingState, row["state"]),
        }
        for row in raw_records if row["missing"]
    ]
    if not records:
        return _empty_event_frame(series_id, raw_observations, raw_missing, tombstone_observations,
                                  native_cadence=native_cadence,
                                  provider_frequency=provider_frequency,
                                  period_policy=period_policy)
    frame = validate_events(pd.DataFrame(records))
    frame.attrs["raw_observations"] = raw_observations
    frame.attrs["raw_missing_observations"] = raw_missing
    frame.attrs["tombstone_observations"] = tombstone_observations
    frame.attrs["date_provenance"] = _date_provenance()
    frame.attrs["frequencies"] = {series_id: native_cadence}
    frame.attrs["period_policies"] = {series_id: period_policy}
    frame.attrs["provider_frequencies"] = {series_id: provider_frequency}
    return attach_alfred_temporal_sidecar(
        frame, raw_missing, {series_id: period_policy},
        tombstone_observations=tombstone_observations)


def normalize_alfred_source(series_id: str, observations: Iterable[Mapping[str, object]], *,
                            native_cadence: str, provider_frequency: str, period_policy: str,
                            ) -> tuple[pd.DataFrame, tuple[EconomicObservationV1, ...]]:
    """Pure full-history normalization, including ordinary missing economic rows.

    Both views use the acquisition normalizer's row/interval/availability logic
    and history validation. Missing rows remain in the economic history and raw
    sidecar; post-finite missing rows become tombstones for latest-as-of views.
    Missing-only series have zero finite events. This does not assert usable
    coverage, provider authenticity or qualification.
    """
    from abacus_core.provenance import EconomicObservationV1, SourceObservationV1
    from abacus_core.types import as_series_id
    rows = _normalized_observation_rows(series_id, observations, native_cadence=native_cadence,
                                        provider_frequency=provider_frequency, period_policy=period_policy)
    events = _events_from_normalized_rows(series_id, rows, native_cadence=native_cadence,
                                          provider_frequency=provider_frequency, period_policy=period_policy)
    sid = as_series_id(series_id)
    economic = tuple(EconomicObservationV1(
        SourceObservationV1(sid, row["raw_date"], row["raw_realtime_start"], row["raw_realtime_end"], row["raw_value"]),
        row["period_start"].date().isoformat(), row["period_end"].date().isoformat(), row["raw_realtime_start"],
        row["known_at"].isoformat(timespec="microseconds") + "Z", row["value"],
    ) for row in rows)
    return events, economic


def _metadata_row(payload: Mapping[str, JSONValue]) -> dict[str, JSONValue]:
    rows = payload.get("seriess")
    if type(rows) is not list or not isinstance(rows, list) or len(rows) != 1:
        raise ValueError("FRED series metadata is malformed")
    row = rows[0]
    if type(row) is not dict or not isinstance(row, dict):
        raise ValueError("FRED series metadata is malformed")
    return row


def validate_alfred_metadata(series_id: str, payload: Mapping[str, JSONValue], *,
                             declaration: SeriesDeclaration) -> tuple[str, str, str]:
    """Pure acquisition metadata/cadence checks against an explicit declaration."""
    declarations = _declared_map([declaration])
    return _policy_from_declaration(_series_id(series_id), next(iter(declarations.values())), _metadata_row(payload))


def _fetch_series_metadata(client: AlfredClient, series_id: str, api_key: str,
                           options: FetchOptions) -> tuple[dict[str, JSONValue], ResponseReceipt]:
    params = dict(series_id=series_id, api_key=api_key, file_type="json")
    receipt = client._receipt("series", params, api_key, options)
    return _metadata_row(receipt.payload), receipt


_SECRET_FIELDS = {
    "apikey", "authorization", "proxyauthorization", "token", "accesstoken",
    "password", "secret", "cookie", "setcookie", "headers", "requestheaders",
}
_AUTH_TEXT = re.compile(
    r"(?:api[_-]?key|(?:access[_-]?)?token|authorization|password|secret)\s*[:=]"
    r"|https?://[^/\s]*@", re.IGNORECASE)


def _sensitive_text(value: str, api_key: str) -> bool:
    return bool((api_key and api_key in value) or _AUTH_TEXT.search(value))


def _evidence_copy(value: object, api_key: str, *,
                   _ancestors: frozenset[int] = frozenset()) -> JSONValue:
    """Detach JSON evidence, omitting credentials and authenticated URL text."""
    if id(value) in _ancestors:
        raise ValueError("FRED evidence must be finite JSON data")
    if _dictionary(value):
        result: dict[str, JSONValue] = {}
        for key, item in value.items():
            if type(key) is not str or not isinstance(key, str):
                raise ValueError("FRED evidence must have string field names")
            field = re.sub(r"[^a-z]", "", key.lower())
            if field not in _SECRET_FIELDS and not _sensitive_text(key, api_key):
                result[key] = _evidence_copy(item, api_key, _ancestors=_ancestors | {id(value)})
        return result
    if _list(value):
        return [_evidence_copy(item, api_key, _ancestors=_ancestors | {id(value)}) for item in value]
    if type(value) is str and isinstance(value, str):
        return "[redacted]" if _sensitive_text(value, api_key) else value
    if value is None or (type(value) in (bool, int) and isinstance(value, (bool, int))):
        return value
    if type(value) is float and isinstance(value, float) and math.isfinite(value):
        return value
    raise ValueError("FRED evidence must be finite JSON data")


def _evidence_object(value: object, api_key: str) -> dict[str, JSONValue]:
    copied = _evidence_copy(value, api_key)
    if not isinstance(copied, dict):
        raise ValueError("FRED evidence must be an object")
    return copied


def _page_integer(value: object, field: str) -> int:
    if type(value) is int and isinstance(value, int) and value >= 0:
        return value
    if type(value) is str and isinstance(value, str) and re.fullmatch(r"0|[1-9][0-9]*", value.strip()):
        try:
            return int(value)
        except ValueError:
            pass
    raise ValueError(f"FRED observations page {field} is malformed") from None


def _page_count(payload: Mapping[str, object]) -> int:
    if "count" not in payload:
        raise ValueError("FRED observations page is missing count")
    return _page_integer(payload["count"], "count")


def _page_rows(payload: Mapping[str, JSONValue]) -> list[dict[str, JSONValue]]:
    rows = payload.get("observations")
    if type(rows) is not list or not isinstance(rows, list):
        raise ValueError("FRED observations page is malformed")
    result = []
    for row in rows:
        if type(row) is not dict or not isinstance(row, dict) or "value" not in row:
            raise ValueError("FRED observations page is malformed")
        result.append(row)
    return result


def validate_alfred_page(payload: Mapping[str, JSONValue], *, offset: int, page_limit: int,
                         expected_count: int | None = None) -> tuple[int, list[dict[str, JSONValue]]]:
    """Pure acquisition page checks; caller checks interpage duplicates and scope.

    Returned rows are detached. Missing optional response offsets/limits keep
    the client's existing semantics; request scope and total counts remain bound.
    """
    if (type(offset) is not int or offset < 0 or type(page_limit) is not int or not 1 <= page_limit <= FRED_PAGE_LIMIT
            or (expected_count is not None and (type(expected_count) is not int or expected_count < 0))):
        raise ValueError("ALFRED page bounds must be nonnegative integer counts and a supported page limit")
    count = _page_count(payload)
    if expected_count is not None and count != expected_count:
        raise ValueError("FRED archive changed during pagination; retry whole fetch")
    page = _page_rows(payload)
    if "offset" in payload and _page_integer(payload["offset"], "offset") != offset:
        raise ValueError("FRED observations page offset contradicts request")
    limit = _page_integer(payload["limit"], "limit") if "limit" in payload else page_limit
    if not 1 <= limit <= page_limit or len(page) > limit:
        raise ValueError("FRED observations page exceeds requested page limit")
    if not page and offset < count:
        raise ValueError("Incomplete FRED release pagination")
    if offset + len(page) > count:
        raise ValueError("FRED response count mismatch")
    from copy import deepcopy
    return count, deepcopy(page)


def _fetch_observations(client: AlfredClient, series_id: str, api_key: str,
                        start: str, end: str, options: FetchOptions,
                        ) -> tuple[list[dict[str, JSONValue]], list[ResponseReceipt]]:
    """Check complete counts and raw identities; no atomic-source guarantee.

    Distinct rows mutating between pages without changing the total count cannot
    be detected by count/offset checks. Later qualification must cross-check them.
    """
    offset = 0
    expected = None
    rows: list[dict[str, JSONValue]] = []
    pages: list[ResponseReceipt] = []
    seen: set[tuple[str, ...]] = set()
    page_limit = options.page_limit
    while True:
        params: dict[str, str | int] = dict(series_id=series_id, api_key=api_key, file_type="json",
                      observation_start=start, observation_end=end,
                      realtime_start=FRED_REALTIME_START, realtime_end=FRED_REALTIME_END,
                      output_type=FRED_OUTPUT_TYPE_ALL_VINTAGES, limit=page_limit,
                      offset=offset, sort_order="asc")
        receipt = client._receipt("series/observations", params, api_key, options)
        payload = receipt.payload
        count, page = validate_alfred_page(payload, offset=offset, page_limit=page_limit, expected_count=expected)
        expected = count
        for row in page:
            identity = tuple(_date_string(row.get(key), key) for key in ("date", "realtime_start"))
            if identity in seen:
                raise ValueError("Duplicate or conflicting ALFRED raw observation version during pagination")
            seen.add(identity)
        rows.extend(page)
        pages.append(receipt)
        offset += len(page)
        if offset == count:
            break
    return rows, pages


def _acquire(client: AlfredClient, series_ids: Iterable[str], start: str, end: str,
             as_of: object, declarations: Iterable[Mapping[str, object]] | None,
             options: FetchOptions) -> AcquisitionResult:
    """Fetch ALFRED vintages for series and return validated event rows.

    ``as_of`` snapshots remain intentionally unsupported here; callers should
    load the full archive once and use ``events_asof`` for origin snapshots.

    ``attrs['alfred_acquisition']`` stores per-series metadata and successful
    observation pages, each with a sanitized request scope and actual UTC
    retrieval time. Responses are detached JSON copies with credential fields
    and authenticated URL text redacted. Raw missing rows remain in attrs even
    though only finite values enter the event frame. Retrieval is not release.
    """
    if as_of is not None:
        raise ValueError("Fold snapshots are unsupported; load all actual release records")
    start = _date_string(start, "observation_start")
    end = _date_string(end, "observation_end")
    if date.fromisoformat(start) > date.fromisoformat(end):
        raise ValueError("Observation start must not exceed end")
    _validate_fetch_options(timeout=options.timeout, retries=options.retries, page_limit=options.page_limit)
    if isinstance(series_ids, (str, bytes)):
        raise ValueError("ALFRED series ids must be a collection of identifiers")
    ids = [_series_id(item) for item in series_ids]
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate ALFRED requested series id")
    declaration_by_id = _declared_map(declarations)
    if declarations is not None and any(sid not in declaration_by_id for sid in ids):
        raise ValueError("ALFRED declaration is missing a requested series id")
    api_key = _key_from(client._key_provider) if ids else ""
    records: list[pd.DataFrame] = []
    acquisitions: list[SeriesAcquisition] = []
    acquisition: dict[str, JSONValue] = {}
    raw_observations: list[RawObservation] = []
    raw_missing: list[RawObservation] = []
    tombstone_observations: list[RawMissingObservation] = []
    frequencies: dict[str, str] = {}
    period_policies: dict[str, str] = {}
    provider_frequencies: dict[str, str] = {}
    for sid in ids:
        metadata, metadata_evidence = _fetch_series_metadata(
            client, sid, api_key, options)
        cadence, provider_frequency, period_policy = _policy_from_declaration(
            sid, declaration_by_id.get(sid), metadata)
        observations, pages = _fetch_observations(
            client, sid, api_key, start, end, options)
        events = normalize_alfred_observations(
            sid, observations, native_cadence=cadence,
            provider_frequency=provider_frequency, period_policy=period_policy)
        if events.empty:
            raise ValueError("ALFRED release archive has no usable observations")
        records.append(events)
        acquisitions.append(SeriesAcquisition(sid, metadata_evidence, tuple(pages)))
        acquisition[sid] = {"metadata": metadata_evidence.legacy_evidence(),
                            "observation_pages": [page.legacy_evidence() for page in pages]}
        raw_observations.extend(events.attrs["raw_observations"])
        raw_missing.extend(events.attrs["raw_missing_observations"])
        tombstone_observations.extend(events.attrs["tombstone_observations"])
        frequencies[sid] = cadence
        period_policies[sid] = period_policy
        provider_frequencies[sid] = provider_frequency
    if not records:
        result = validate_events(pd.DataFrame(columns=EVENT_COLUMNS))
    else:
        result = validate_events(pd.concat(records, ignore_index=True, sort=False))
    result.attrs["frequencies"] = frequencies
    result.attrs["period_policies"] = period_policies
    result.attrs["provider_frequencies"] = provider_frequencies
    result.attrs["alfred_acquisition"] = acquisition
    result.attrs["raw_observations"] = raw_observations
    result.attrs["raw_missing_observations"] = raw_missing
    result.attrs["tombstone_observations"] = tombstone_observations
    result.attrs["date_provenance"] = _date_provenance()
    result = attach_alfred_temporal_sidecar(
        result, raw_missing, period_policies,
        tombstone_observations=tombstone_observations)
    provenance: dict[str, JSONValue] = {
        "provider": "ALFRED/FRED",
        "observation_start": start,
        "observation_end": end,
        "realtime_start": FRED_REALTIME_START,
        "realtime_end": FRED_REALTIME_END,
        "output_type": FRED_OUTPUT_TYPE_ALL_VINTAGES,
        "raw_fields": ["date", "realtime_start", "realtime_end"],
        "effective_known_at": "realtime_start + 1 calendar day at 00:00 UTC",
        "pagination_limitation": "same-count distinct-row mutations between pages are not detectable",
    }
    result.attrs["alfred_provenance"] = provenance
    return AcquisitionResult(
        result, raw_observations, raw_missing, tuple(acquisitions), provenance,
        tombstone_observations=tombstone_observations)


def load_series_config(project_root: ResourceRoot | None = None) -> tuple[SeriesRegistry, SeriesContract]:
    """Lazily load the central configuration authority; never load it at import."""
    from abacus_core.series import load_series_config as load
    return load(project_root)


def selected_series(registry: SeriesRegistry, contract: SeriesContract,
                    purpose: SelectionPurpose = "model_v1") -> list[SeriesDeclaration]:
    """Use the central selection authority for an already validated configuration."""
    from abacus_core.series import selected_series as select
    return select(registry, contract, purpose)


def build_macro_frame_from_config(project_root: ResourceRoot, start: str, end: str,
                                  purpose: SelectionPurpose = "model_v1",
                                  **kwargs: Unpack[LegacyFetchKwargs]) -> pd.DataFrame:
    """Load validated Wave-A declarations and fetch their ALFRED event histories."""
    registry, contract = _configuration_call(lambda: load_series_config(project_root))
    declarations = _configuration_call(lambda: selected_series(registry, contract, purpose))
    return build_macro_frame([row["id"] for row in declarations], start, end,
                             declarations=declarations, **kwargs)


class AlfredClient:
    """Acquire archives using injected HTTP/key/UTC time, with no constructor I/O.

    The optional legacy callable preserves JSON-only responses and positional
    transport calls. Ordinary clients use HTTPTransport and strict entity-byte
    decoding. Same-count distinct-row page mutations remain undetectable.
    """

    def __init__(self, transport: HTTPTransport | None = None,
                 key_provider: KeyProvider | None = None, clock: UTCClock | None = None,
                 *, legacy_transport: LegacyTransport | None = None) -> None:
        if transport is not None and legacy_transport is not None:
            raise ValueError("Supply either HTTPTransport or legacy transport")
        self._transport = transport
        self._legacy_transport = legacy_transport
        self._key_provider = key_provider if key_provider is not None else _read_fred_key
        self._clock = clock if clock is not None else utc_now

    def _receipt(self, endpoint: str, params: QueryParams, api_key: str,
                 options: FetchOptions) -> ResponseReceipt:
        http = self._transport
        if http is None and self._legacy_transport is None:
            from abacus_core.transport import RequestsTransport
            http = RequestsTransport()
        fetched = _fetch_json(endpoint, params, timeout=options.timeout, retries=options.retries,
                              http=http, legacy=self._legacy_transport)
        retrieved = _retrieval_time(self._clock)
        scope = RequestScope(_safe_endpoint(endpoint), _evidence_object(dict(params), api_key))
        payload = _evidence_object(fetched.payload, api_key)
        raw = fetched.entity_bytes
        if raw is None:
            return ResponseReceipt(scope, retrieved, fetched.status_code,
                                   "unavailable_legacy_json", None, payload)
        if payload != fetched.payload or _sensitive_text(raw.decode("utf-8"), api_key):
            return ResponseReceipt(scope, retrieved, fetched.status_code,
                                   "withheld_sensitive_entity", None, payload)
        return ResponseReceipt(scope, retrieved, fetched.status_code, "http_entity_bytes", raw, payload)

    def acquire(self, series_ids: Iterable[str], start: str, end: str, *,
                declarations: Iterable[Mapping[str, object]] | None = None,
                as_of: object = None, options: FetchOptions | None = None) -> AcquisitionResult:
        """Return finite events and detached evidence; no partial/fallback result."""
        bounds = options if options is not None else FetchOptions(
            timeout=FRED_TIMEOUT_SECONDS, retries=FRED_RETRIES, page_limit=FRED_PAGE_LIMIT)
        return _acquire(self, series_ids, start, end, as_of, declarations, bounds)

    def acquire_from_config(self, project_root: ResourceRoot, start: str, end: str,
                            purpose: SelectionPurpose = "model_v1", *,
                            options: FetchOptions | None = None,
                            evidence_documents: Mapping[str, str] | None = None) -> AcquisitionResult:
        """Load typed declarations through the single configuration authority."""
        from abacus_core.series import load_series_config, selected_series
        registry, contract = _configuration_call(
            lambda: load_series_config(project_root, evidence_documents=evidence_documents))
        declarations = _configuration_call(lambda: selected_series(registry, contract, purpose))
        return self.acquire([row["id"] for row in declarations], start, end,
                            declarations=declarations, options=options)

    def acquire_configured(self, registry: SeriesRegistry, contract: SeriesContract,
                           start: str, end: str, purpose: SelectionPurpose = "model_v1", *,
                           project_root: ResourceRoot | None = None,
                           evidence_documents: Mapping[str, str] | None = None,
                           options: FetchOptions | None = None) -> AcquisitionResult:
        """Validate supplied config/evidence without discovering a checkout."""
        from abacus_core.series import selected_series, validate_series_config
        _configuration_call(lambda: validate_series_config(
            registry, contract, project_root=project_root, evidence_documents=evidence_documents))
        declarations = _configuration_call(lambda: selected_series(registry, contract, purpose))
        return self.acquire([row["id"] for row in declarations], start, end,
                            declarations=declarations, options=options)

    def acquire_request(self, request: AcquisitionRequestV1, *,
                        declarations: Iterable[SeriesDeclaration]) -> AcquisitionResult:
        """Accept an explicitly validated optional envelope; no contract import."""
        if request.realtime_start != FRED_REALTIME_START or request.realtime_end != FRED_REALTIME_END:
            raise ValueError("ALFRED acquisition requires the full realtime archive bounds")
        return self.acquire(request.series_ids, request.observation_start, request.observation_end,
                            declarations=declarations, options=request.options)


def build_macro_frame(series_ids: Iterable[str], start: str, end: str, as_of: object = None, *,
                      declarations: Iterable[Mapping[str, object]] | None = None,
                      transport: LegacyTransport | None = None,
                      timeout: float = FRED_TIMEOUT_SECONDS, retries: int = FRED_RETRIES,
                      page_limit: int = FRED_PAGE_LIMIT,
                      key_provider: KeyProvider | None = None, clock: UTCClock | None = None) -> pd.DataFrame:
    """Legacy frame API; explicit providers are additive keyword-only seams.

    Defaults are forwarded from the legacy constants, independently of the
    foundation FetchOptions defaults. The client exposes receipts outside attrs.
    """
    # Preserve the original validation order and error text before dependencies.
    if as_of is not None:
        raise ValueError("Fold snapshots are unsupported; load all actual release records")
    start = _date_string(start, "observation_start")
    end = _date_string(end, "observation_end")
    if date.fromisoformat(start) > date.fromisoformat(end):
        raise ValueError("Observation start must not exceed end")
    _validate_fetch_options(timeout=timeout, retries=retries, page_limit=page_limit)
    request = transport if transport is not None else _requests_get

    def legacy_request(url: str, params: QueryParams, _timeout: float) -> LegacyResponse:
        # FetchOptions normalizes seconds to float. Legacy callables received
        # the caller's original numeric value, including the integer default.
        return request(url, params, timeout)

    client = AlfredClient(key_provider=key_provider, clock=clock,
                           legacy_transport=legacy_request)
    return client.acquire(series_ids, start, end, declarations=declarations,
                           options=FetchOptions(timeout, retries, page_limit)).events
