"""Shared temporal rules for event frames, sparse targets and causal features.

All timestamps are UTC represented without a timezone. ``known_at`` is availability,
never economic period end. Date-only provider releases become usable the following
day at 00:00 UTC, a conservative daily-data convention, not a claimed release time.
No helper fetches data, imputes releases, interpolates targets, or restores old caches.
"""
from __future__ import annotations

from collections.abc import Callable, Hashable, Mapping, Sequence
from copy import deepcopy
from datetime import date, datetime
from operator import itemgetter
from typing import (TYPE_CHECKING, Final, Literal, NotRequired, Protocol,
                    Generic, TypeGuard, TypedDict, TypeVar, runtime_checkable)

import numpy as np
from numpy.typing import ArrayLike, NDArray
import pandas as pd

__all__ = [
    "TEMPORAL_SCHEMA",
    "EVENT_COLUMNS",
    "TOMBSTONE_COLUMNS",
    "LABEL_COLUMNS",
    "TEMPORAL_SIDECAR_ATTR",
    "validate_events",
    "validate_tombstone_events",
    "events_asof",
    "events_asof_state",
    "events_asof_with_state",
    "events_with_state",
    "TemporalSelector",
    "TemporalSidecar",
    "TemporalStateSidecar",
    "CallableTemporalSidecar",
    "attach_temporal_sidecar",
    "get_temporal_sidecar",
    "first_disclosed",
    "history_asof",
    "fiscal_revenue_events",
    "revenue_targets",
    "shift_target",
    "available_labels",
    "typed_change",
    "validate_temporal_cache",
    "monthly_targets",
    "target_from_history",
    "disclosed_history",
    "target_aux",
    "fit_positions",
    "forecast_ids",
    "fit_mase_history",
    "causal_node_features",
    "FloatArray",
    "FeatureArray",
    "DateArray",
    "VersionArray",
    "PositionArray",
    "Integer",
    "DateLike",
    "Dates",
    "PeriodDates",
    "Positions",
    "Split",
    "ForecastId",
    "ChangeValues",
    "EventState",
    "EventRecord",
    "StatefulEventRecord",
    "TargetSpec",
    "OriginData",
    "TemporalCache",
    "Fold",
    "MaseHistory",
]


# The pinned pandas-stubs protocol accepts typed lists without treating a scalar
# string as a date collection. It has no pandas runtime counterpart; retain an
# ordinary Sequence alias for runtime annotation inspection.
if TYPE_CHECKING:
    from pandas._typing import SequenceNotStr as _ValueSequence
else:
    _ValueSequence = Sequence


type FloatArray = NDArray[np.float64]
type FeatureArray = NDArray[np.float32]
type DateArray = NDArray[np.datetime64]
type VersionArray = NDArray[np.object_]
type PositionArray = NDArray[np.int_]
type Integer = (
    int | np.int8 | np.int16 | np.int32 | np.int64
    | np.uint8 | np.uint16 | np.uint32 | np.uint64
)
type DateLike = str | date | datetime | np.datetime64 | int | float
type Dates = (
    pd.DatetimeIndex | pd.Series[pd.Timestamp] | pd.Series[str]
    | _ValueSequence[DateLike] | NDArray[np.generic]
)
type PeriodDates = Dates | pd.DataFrame | Mapping[str, object]
type Positions = list[int] | tuple[int, ...] | PositionArray
type Split = Literal["train", "val", "test"]
type ForecastId = tuple[str, str, str]
type ChangeValues = (
    pd.Series[float] | pd.Series[str] | NDArray[np.generic] | _ValueSequence[object]
    | Mapping[Hashable, object] | float | str | None
)


SidecarT = TypeVar("SidecarT")
SidecarT_co = TypeVar("SidecarT_co", covariant=True)
type TemporalSelector[SidecarT] = Callable[
    [pd.DataFrame, SidecarT, pd.Timestamp, bool], pd.DataFrame
]
type TemporalHistorySelector[SidecarT] = Callable[[pd.DataFrame, SidecarT], pd.DataFrame]


@runtime_checkable
class TemporalSidecar(Protocol[SidecarT_co]):
    """Typed metadata and selector behavior carried with an event frame."""

    @property
    def payload(self) -> SidecarT_co: ...

    def select(self, events: pd.DataFrame, origin: pd.Timestamp, *, first: bool = False) -> pd.DataFrame: ...


@runtime_checkable
class TemporalStateSidecar(Protocol[SidecarT_co]):
    """Sidecar that can materialize explicit finite and masked states."""

    @property
    def payload(self) -> SidecarT_co: ...

    @property
    def state_aware(self) -> bool: ...

    def select_state(self, events: pd.DataFrame, origin: pd.Timestamp, *, first: bool = False) -> pd.DataFrame: ...

    def select_state_history(self, events: pd.DataFrame) -> pd.DataFrame: ...


class CallableTemporalSidecar(dict[str, object], Generic[SidecarT]):
    """A JSON-safe metadata carrier with an explicitly supplied selector."""

    def __init__(self, payload: SidecarT, selector: TemporalSelector[SidecarT], *,
                 state_selector: TemporalSelector[SidecarT] | None = None,
                 state_history_selector: TemporalHistorySelector[SidecarT] | None = None) -> None:
        dict.__init__(self, {"payload": payload})
        self._payload = payload
        self._selector = selector
        self._state_selector = state_selector
        self._state_history_selector = state_history_selector

    @property
    def payload(self) -> SidecarT:
        return self._payload

    def select(self, events: pd.DataFrame, origin: pd.Timestamp, *, first: bool = False) -> pd.DataFrame:
        return self._selector(events, deepcopy(self.payload), origin, first)

    @property
    def state_aware(self) -> bool:
        return self._state_selector is not None and self._state_history_selector is not None

    def select_state(self, events: pd.DataFrame, origin: pd.Timestamp, *, first: bool = False) -> pd.DataFrame:
        selector = self._state_selector
        if selector is None:
            raise ValueError("Temporal sidecar has no state-aware selector")
        return selector(events, deepcopy(self.payload), origin, first)

    def select_state_history(self, events: pd.DataFrame) -> pd.DataFrame:
        selector = self._state_history_selector
        if selector is None:
            raise ValueError("Temporal sidecar has no state-aware history selector")
        return selector(events, deepcopy(self.payload))


TEMPORAL_SIDECAR_ATTR: Final = "temporal_sidecar"


def _is_temporal_sidecar(value: object) -> TypeGuard[TemporalSidecar[object]]:
    return isinstance(value, TemporalSidecar)


def attach_temporal_sidecar(events: pd.DataFrame, sidecar: TemporalSidecar[SidecarT]) -> pd.DataFrame:
    """Return a detached event frame carrying a typed temporal selector."""
    if not _is_temporal_sidecar(sidecar):
        raise TypeError("Temporal sidecar must provide payload and select")
    frame = events.copy(deep=True)
    frame.attrs[TEMPORAL_SIDECAR_ATTR] = deepcopy(sidecar)
    return frame


def get_temporal_sidecar(events: pd.DataFrame) -> TemporalSidecar[object] | None:
    """Return detached sidecar metadata, rejecting malformed carriers."""
    supplied = events.attrs.get(TEMPORAL_SIDECAR_ATTR)
    if supplied is None:
        return None
    if not _is_temporal_sidecar(supplied):
        raise ValueError("Temporal sidecar is malformed")
    return deepcopy(supplied)


class EventRecord(TypedDict):
    """Rows constructed by target transforms after central event validation."""

    series: str
    period_start: pd.Timestamp
    period_end: pd.Timestamp
    known_at: pd.Timestamp
    value: float | complex
    version: str


type EventState = Literal["finite", "missing", "withdrawn"]


class StatefulEventRecord(EventRecord):
    """One event row whose value may be explicitly masked by ``state``."""

    state: EventState


class TargetSpec(TypedDict):
    """Target arrays indexed by forecast origin; history keeps economic intervals.

    Arrays and the history frame are mutable. Shifting detaches label arrays but
    intentionally retains the original history and any caller metadata.
    """

    y: FloatArray
    period_start: DateArray
    period_end: DateArray
    known_at: DateArray
    version: VersionArray
    lead: Integer
    series: str
    target_mode: Literal["forecast"]
    scoring_policy: Literal["first_disclosed"]
    history_events: pd.DataFrame
    frequency: NotRequired[str]
    units: NotRequired[str]
    node_idx: NotRequired[Integer]


class OriginData(TypedDict):
    time_index: Dates


class TemporalCache(OriginData):
    """Data fields consumed by the temporal validator; model fields stay external."""

    temporal_schema: str
    feature_policy: str
    monthly_index: Dates
    X: FloatArray | FeatureArray
    node_names: Sequence[str]
    node_class: Sequence[str]
    target_specs: Mapping[str, TargetSpec]


class Fold(TypedDict):
    train: Sequence[int]
    val: Sequence[int]
    test: Sequence[int]


class MaseHistory(TypedDict):
    values: FloatArray
    period_start: DateArray
    period_end: DateArray
    frequency: str


TEMPORAL_SCHEMA: Final = "abacus-events-v1"
EVENT_COLUMNS: Final = ("series", "period_start", "period_end", "known_at", "value", "version")
TOMBSTONE_COLUMNS: Final = (*EVENT_COLUMNS, "state")
LABEL_COLUMNS: Final = ("y", "period_start", "period_end", "known_at", "version")
_EVENT_STATES: Final = frozenset(("finite", "missing", "withdrawn"))
_DATE_COLUMNS: Final = ("period_start", "period_end", "known_at")
_LABEL_METADATA: Final[tuple[Literal["period_start", "period_end", "known_at", "version"], ...]] = (
    "period_start", "period_end", "known_at", "version")


def _timestamp(value: object) -> pd.Timestamp:
    """Narrow a scalar from a date column normalized by validate_events."""
    if not isinstance(value, pd.Timestamp):
        raise TypeError("Expected a normalized event timestamp")
    return value


def _float_series(value: object) -> TypeGuard[pd.Series[float]]:
    """Pandas stubs do not account for dtype=float overriding string inputs."""
    return isinstance(value, pd.Series) and value.dtype == np.dtype(float)


def _utc_index(values: PeriodDates) -> pd.DatetimeIndex:
    """Keep pandas' component-date assembly as well as its scalar-array parser.

    Index supplies the array overload missing from the pinned parser stubs for
    mixed/object date sequences. Component mappings use pandas' own DataFrame
    assembly path; no second date validation or coercion policy is introduced.
    """
    if isinstance(values, (pd.DataFrame, Mapping)):
        parsed = pd.to_datetime(pd.DataFrame(values), utc=True)
        return pd.DatetimeIndex(parsed).tz_localize(None)
    return pd.DatetimeIndex(pd.to_datetime(pd.Index(values), utc=True)).tz_localize(None)


def _detach_attrs(events: pd.DataFrame) -> tuple[pd.DataFrame, dict[Hashable | None, object]]:
    """Deep-copy the data while leaving ``attrs`` behind.

    pandas deep-copies ``attrs`` inside ``__finalize__`` on almost every
    operation, so a frame carrying a large metadata payload (one dict per raw
    observation on a full snapshot) pays that copy at every step of a validator.
    Validators work on an attrs-free copy and reattach the metadata once, on
    the frame they return.  The caller's frame is restored before returning.
    """
    attrs = events.attrs
    if not attrs:
        return events.copy(), {}
    events.attrs = {}
    try:
        frame = events.copy()
    finally:
        events.attrs = attrs
    return frame, attrs


def _reattach_attrs(frame: pd.DataFrame, attrs: Mapping[Hashable | None, object]) -> pd.DataFrame:
    """Give ``frame`` an independent copy of ``attrs`` (one deep copy, not one per step)."""
    if attrs:
        frame.attrs = deepcopy(dict(attrs))
    return frame


def validate_events(events: pd.DataFrame) -> pd.DataFrame:
    """Normalize version records; release time is independent of period end."""
    missing = set(EVENT_COLUMNS) - set(events.columns)
    if missing:
        raise ValueError(f"Missing event fields: {sorted(missing)}")
    frame, attrs = _detach_attrs(events)
    for key in ("period_start", "period_end", "known_at"):
        frame[key] = pd.to_datetime(frame[key], utc=True, errors="raise").dt.tz_localize(None)
    if frame[list(EVENT_COLUMNS)].isna().any().any():
        raise ValueError("Event values, dates, series and versions must be present")
    frame["value"] = pd.to_numeric(frame["value"], errors="raise")
    if not np.isfinite(frame["value"]).all():
        raise ValueError("Event values must be finite")
    if (frame.period_start > frame.period_end).any():
        raise ValueError("Observation period start must not follow period end")
    for key in ("series", "version"):
        if frame[key].astype(str).str.strip().eq("").any():
            raise ValueError(f"Empty {key}")
        frame[key] = frame[key].astype(str)
    identity = ["series", "period_start", "period_end", "known_at"]
    if (frame.groupby(identity).value.nunique() > 1).any():
        raise ValueError("Conflicting values at the same availability time")
    version_key = ["series", "period_start", "period_end", "version"]
    if frame.groupby(version_key)[["value", "known_at"]].nunique().gt(1).any().any():
        raise ValueError("A version cannot change its value or availability")
    return _reattach_attrs(frame.drop_duplicates(list(EVENT_COLUMNS)).sort_values(
        ["series", "period_end", "period_start", "known_at", "version"]
    ).reset_index(drop=True), attrs)


def validate_tombstone_events(events: pd.DataFrame) -> pd.DataFrame:
    """Validate an explicit state-aware view of finite and masked events.

    ``validate_events`` intentionally remains finite-only.  This additive
    validator requires a state column and permits a missing value only when
    that state is ``missing`` or ``withdrawn``.  It is suitable for views that
    expose an ALFRED withdrawal; ordinary six-column inputs still go through
    the finite validator above.  Release time remains independent of period
    completion; consumers that need completed periods filter by ``period_end``.
    """
    missing = set(TOMBSTONE_COLUMNS) - set(events.columns)
    if missing:
        raise ValueError(f"Missing tombstone event fields: {sorted(missing)}")
    frame, attrs = _detach_attrs(events)
    for key in ("period_start", "period_end", "known_at"):
        frame[key] = pd.to_datetime(frame[key], utc=True, errors="raise").dt.tz_localize(None)
    identifiers = ["series", "period_start", "period_end", "known_at", "version"]
    if frame[identifiers].isna().any().any():
        raise ValueError("Tombstone event identifiers and dates must be present")
    if any(type(value) is not str or value not in _EVENT_STATES for value in frame["state"].tolist()):
        raise ValueError("Tombstone event state must be finite, missing or withdrawn")
    frame["state"] = frame["state"].astype(str)
    if any(type(value) is str and not value.strip() for value in frame["value"].tolist()):
        raise ValueError("Tombstone event values must be numeric or masked")
    frame["value"] = pd.to_numeric(frame["value"], errors="raise")
    missing_value = frame["value"].isna()
    finite_state = frame["state"].eq("finite")
    if (finite_state & missing_value).any():
        raise ValueError("Finite tombstone events require finite values")
    if ((~finite_state) & ~missing_value).any():
        raise ValueError("Missing or withdrawn events require a masked value")
    if not np.isfinite(frame.loc[finite_state, "value"]).all():
        raise ValueError("Finite tombstone event values must be finite")
    if (frame.period_start > frame.period_end).any():
        raise ValueError("Tombstone period start must not follow period end")
    for key in ("series", "version"):
        if frame[key].astype(str).str.strip().eq("").any():
            raise ValueError(f"Empty {key}")
        frame[key] = frame[key].astype(str)
    identity = ["series", "period_start", "period_end", "known_at"]
    if frame.groupby(identity, dropna=False).state.nunique().gt(1).any():
        raise ValueError("Conflicting tombstone states at the same availability time")
    finite_by_identity = frame.loc[finite_state].groupby(identity, dropna=False).value.nunique()
    if finite_by_identity.gt(1).any():
        raise ValueError("Conflicting finite values at the same availability time")
    version_key = ["series", "period_start", "period_end", "version"]
    grouped = frame.groupby(version_key, dropna=False)
    if grouped.state.nunique().gt(1).any() or grouped.known_at.nunique().gt(1).any():
        raise ValueError("A tombstone version cannot change its state or availability")
    finite_by_version = frame.loc[finite_state].groupby(version_key, dropna=False).value.nunique()
    if finite_by_version.gt(1).any():
        raise ValueError("A tombstone version cannot change its value")
    return _reattach_attrs(_normalize_tombstone_frame(frame), attrs)


def _normalize_tombstone_frame(frame: pd.DataFrame) -> pd.DataFrame:
    """Canonical row order and duplicate policy shared by every validated view."""
    return frame.drop_duplicates(list(TOMBSTONE_COLUMNS)).sort_values(
        ["series", "period_end", "period_start", "known_at", "version", "state"]
    ).reset_index(drop=True)


def _naive_cutoff(origin: DateLike) -> pd.Timestamp:
    cutoff = pd.Timestamp(origin)
    if cutoff.tzinfo is not None:
        cutoff = cutoff.tz_convert("UTC").tz_localize(None)
    return cutoff


def select_state_asof(prepared: pd.DataFrame, origin: DateLike, first: bool = False) -> pd.DataFrame:
    """Per-origin selection over a frame already validated by ``validate_tombstone_events``.

    Identical result to :func:`events_asof_state` on a stateful frame, without
    re-validating the whole history at every origin.  Every subset of a
    validated frame satisfies the validator's uniqueness and value rules, so
    only the canonical normalization is reapplied.  Callers that hold raw or
    untrusted input must keep using :func:`events_asof_state`.
    """
    cutoff = _naive_cutoff(origin)
    available = prepared.loc[prepared.known_at <= cutoff]
    if first:
        available = available.loc[available["state"].eq("finite")]
    return _normalize_tombstone_frame(
        available.drop_duplicates(["series", "period_start", "period_end"],
                                  keep="first" if first else "last").reset_index(drop=True))


def events_asof(events: pd.DataFrame, origin: DateLike, first: bool = False, *,
                sidecar: TemporalSidecar[object] | None = None,
                include_tombstones: bool = False) -> pd.DataFrame:
    """One available version per exact observation interval at this origin.

    Availability is selected by ``known_at``; a released row may still belong
    to an in-progress economic interval.  Completed-period consumers apply
    their own ``period_end <= origin`` filter.

    A sidecar can refine the finite snapshot after the shared availability
    selector has run. Frames without a sidecar retain the legacy finite-only
    behavior. Pass ``include_tombstones=True`` for the additive state-aware
    result; finite consumers should continue using the default view.
    """
    if include_tombstones:
        return events_asof_state(events, origin, first, sidecar=sidecar)
    selected_sidecar = get_temporal_sidecar(events) if sidecar is None else sidecar
    if selected_sidecar is not None and not _is_temporal_sidecar(selected_sidecar):
        raise ValueError("Temporal sidecar is malformed")
    frame = validate_events(events)
    cutoff = pd.Timestamp(origin)
    if cutoff.tzinfo is not None:
        cutoff = cutoff.tz_convert("UTC").tz_localize(None)
    frame = frame.loc[frame.known_at <= cutoff]
    snapshot = frame.drop_duplicates(["series", "period_start", "period_end"],
                                     keep="first" if first else "last").reset_index(drop=True)
    if selected_sidecar is None:
        return snapshot
    snapshot.attrs[TEMPORAL_SIDECAR_ATTR] = deepcopy(selected_sidecar)
    if first:
        return snapshot
    selected = selected_sidecar.select(snapshot, cutoff, first=False)
    if not isinstance(selected, pd.DataFrame):
        raise TypeError("Temporal sidecar selector must return a DataFrame")
    selected = validate_events(selected)
    selected.attrs = deepcopy(snapshot.attrs)
    return selected.reset_index(drop=True)


def _state_sidecar(value: object) -> TemporalStateSidecar[object]:
    if not isinstance(value, TemporalStateSidecar) or not value.state_aware:
        raise ValueError("Temporal sidecar has no state-aware selector")
    return value


def events_asof_state(events: pd.DataFrame, origin: DateLike, first: bool = False, *,
                      sidecar: TemporalSidecar[object] | None = None) -> pd.DataFrame:
    """Return one explicit finite/missing/withdrawn event per interval.

    A withdrawn row has ``state='withdrawn'`` and a masked ``value``.  The
    cutoff is inclusive at ``known_at``.  ``first=True`` retains the existing
    finite first-disclosure behavior and therefore does not reinterpret a
    withdrawal as scoring truth; use :func:`events_with_state` to inspect the
    complete state history.
    """
    if "state" in events.columns:
        return select_state_asof(validate_tombstone_events(events), origin, first)
    selected_sidecar = get_temporal_sidecar(events) if sidecar is None else sidecar
    frame = validate_events(events)
    cutoff = pd.Timestamp(origin)
    if cutoff.tzinfo is not None:
        cutoff = cutoff.tz_convert("UTC").tz_localize(None)
    if selected_sidecar is None:
        available = frame.loc[frame.known_at <= cutoff]
        snapshot = available.drop_duplicates(["series", "period_start", "period_end"],
                                              keep="first" if first else "last").reset_index(drop=True)
        snapshot["state"] = "finite"
        return validate_tombstone_events(snapshot)
    state_sidecar = _state_sidecar(selected_sidecar)
    selected = state_sidecar.select_state(frame, cutoff, first=first)
    if not isinstance(selected, pd.DataFrame):
        raise TypeError("Temporal state selector must return a DataFrame")
    result = validate_tombstone_events(selected)
    result.attrs = deepcopy(frame.attrs)
    result.attrs[TEMPORAL_SIDECAR_ATTR] = deepcopy(selected_sidecar)
    return result.reset_index(drop=True)


def events_with_state(events: pd.DataFrame, *,
                      sidecar: TemporalSidecar[object] | None = None) -> pd.DataFrame:
    """Return the complete explicit state history for an event frame.

    Finite rows receive ``state='finite'``.  An ALFRED sidecar adds every raw
    missing version as ``missing`` or ``withdrawn`` and retains its version,
    interval, availability and raw evidence columns where available.
    """
    if "state" in events.columns:
        return validate_tombstone_events(events)
    selected_sidecar = get_temporal_sidecar(events) if sidecar is None else sidecar
    frame = validate_events(events)
    if selected_sidecar is None:
        result = frame.copy()
        result["state"] = "finite"
        return validate_tombstone_events(result)
    state_sidecar = _state_sidecar(selected_sidecar)
    selected = state_sidecar.select_state_history(frame)
    if not isinstance(selected, pd.DataFrame):
        raise TypeError("Temporal state history selector must return a DataFrame")
    result = validate_tombstone_events(selected)
    result.attrs = deepcopy(frame.attrs)
    result.attrs[TEMPORAL_SIDECAR_ATTR] = deepcopy(selected_sidecar)
    return result.reset_index(drop=True)


# Descriptive aliases keep the additive view discoverable without changing the
# established finite ``events_asof``/``validate_events`` entry points.
events_asof_with_state = events_asof_state


def first_disclosed(events: pd.DataFrame) -> pd.DataFrame:
    """Fixed scoring truth: earliest supplied disclosure per exact interval."""
    return validate_events(events).drop_duplicates(
        ["series", "period_start", "period_end"], keep="first").reset_index(drop=True)


def history_asof(events: pd.DataFrame, origins: Dates, periods: PeriodDates, series: str, *,
                 sidecar: TemporalSidecar[object] | None = None) -> FloatArray:
    """[origin, completed observation-period] values using versions available then.

    For target histories pass target_spec['history_events'], whose observation periods
    are economic periods, not forecast origins. Missing periods stay NaN.
    """
    selected_sidecar = get_temporal_sidecar(events) if sidecar is None else sidecar
    frame = validate_events(events)
    frame = frame.loc[frame.series == series]
    result = np.full((len(origins), len(periods)), np.nan)
    periods = _utc_index(periods)
    for row, origin in enumerate(origins):
        snapshot = events_asof(frame, origin, sidecar=selected_sidecar)
        cutoff = pd.Timestamp(origin)
        if cutoff.tzinfo is not None:
            cutoff = cutoff.tz_convert("UTC").tz_localize(None)
        snapshot = snapshot.loc[snapshot.period_end <= cutoff]
        if snapshot.period_end.duplicated().any():
            raise ValueError("Ambiguous intervals share a period end")
        result[row] = snapshot.set_index("period_end").value.reindex(periods).to_numpy()
    return result


def fiscal_revenue_events(raw: pd.DataFrame, tag_priority: Sequence[str]) -> pd.DataFrame:
    """Select direct quarterly SEC facts, retaining accession versions and exact dates.

    Input columns: series,start,end,filed,val,accn,tag,form. Units must already be USD.
    The explicit 70–110 day duration filter accepts 13/14-week fiscal quarters. Annual
    and year-to-date facts are excluded; Q4 without a direct quarterly fact is absent.
    Tag priority applies within an accession/interval, never across release versions.
    """
    required = {"series", "start", "end", "filed", "val", "accn", "tag", "form"}
    if not required.issubset(raw.columns):
        raise ValueError(f"Missing SEC fields: {sorted(required - set(raw.columns))}")
    frame = raw.copy()
    for column in ("start", "end", "filed"):
        frame[column] = pd.to_datetime(frame[column], utc=True).dt.tz_localize(None)
    frame = frame.loc[frame.form.isin(["10-Q", "10-K", "10-Q/A", "10-K/A"])
                      & frame.tag.isin(tag_priority)].copy()
    if frame[["start", "end", "filed", "accn", "val"]].isna().any().any():
        raise ValueError("SEC facts require actual filing dates, intervals and accessions")
    days = (frame.end - frame.start).dt.days
    frame = frame.loc[days.between(70, 110)].copy()
    frame["_tag_rank"] = frame.tag.map({tag: n for n, tag in enumerate(tag_priority)})
    key = ["series", "start", "end", "accn", "filed"]
    chosen_rank = frame.groupby(key)["_tag_rank"].transform("min")
    frame = frame.loc[frame._tag_rank == chosen_rank].copy()
    frame = frame.rename(columns={"start": "period_start", "end": "period_end",
                                  "val": "value", "accn": "version"})
    frame["known_at"] = frame.filed.dt.normalize() + pd.Timedelta(days=1)
    return validate_events(frame.drop(columns="_tag_rank"))


def revenue_targets(events: pd.DataFrame, monthly_index: Dates, series: str, lead: Integer = 3) -> TargetSpec:
    """Sparse F task: last monthly origin strictly before each actual fiscal interval.

    Truth is first-disclosed numerator / first-disclosed year-ago denominator - 1;
    known_at is the later disclosure. Match 350–380-day separation for both interval
    endpoints, permitting 52/53-week calendars, and reject ambiguous matches. No
    extrapolation, missing-quarter filling or annual-minus-YTD derivation is performed.
    ``lead`` is nominal display metadata; dates determine safety and label placement.
    """
    index = pd.DatetimeIndex(monthly_index)
    if not index.is_monotonic_increasing or not index.is_unique:
        raise ValueError("Origins must be unique and increasing")
    truth = first_disclosed(events)
    truth = truth.loc[truth.series == series]
    growth: list[EventRecord] = []
    for row in truth.itertuples(index=False):
        end_days = (_timestamp(row.period_end) - truth.period_end).dt.days
        start_days = (_timestamp(row.period_start) - truth.period_start).dt.days
        prior = truth.loc[end_days.between(350, 380) & start_days.between(350, 380)]
        if len(prior) > 1:
            raise ValueError("Ambiguous fiscal year-ago interval")
        if prior.empty or prior.iloc[0].value <= 0:
            continue
        base = prior.iloc[0]
        growth.append({"series": series, "period_start": _timestamp(row.period_start),
                       "period_end": _timestamp(row.period_end),
                       "known_at": max(_timestamp(row.known_at), _timestamp(base.known_at)),
                       "value": row.value / base.value - 1,
                       "version": f"{row.version}|{base.version}"})
    history = validate_events(pd.DataFrame(growth, columns=EVENT_COLUMNS))
    spec: TargetSpec = {"y": np.full(len(index), np.nan), "lead": int(lead),
            "target_mode": "forecast",
            "scoring_policy": "first_disclosed", "history_events": history,
            "series": series, "version": np.full(len(index), None, dtype=object),
            "period_start": np.full(len(index), np.datetime64("NaT", "ns"), dtype="datetime64[ns]"),
            "period_end": np.full(len(index), np.datetime64("NaT", "ns"), dtype="datetime64[ns]"),
            "known_at": np.full(len(index), np.datetime64("NaT", "ns"), dtype="datetime64[ns]")}
    for row in history.itertuples(index=False):
        pos = index.searchsorted(row.period_start, side="left") - 1
        if pos < 0:
            continue
        # Periods beyond the supplied calendar are outside the requested task range.
        if _timestamp(row.period_end) > index[-1]:
            continue
        if np.isfinite(spec["y"][pos]):
            raise ValueError("Multiple fiscal targets map to one origin")
        spec["y"][pos] = row.value
        spec["version"][pos] = row.version
        for key in _DATE_COLUMNS:
            spec[key][pos] = _timestamp(getattr(row, key)).to_datetime64()
    return spec


def shift_target(spec: TargetSpec, horizon: Integer) -> TargetSpec:
    """Direct horizon h shifts labels h-1 origins earlier, with all label metadata."""
    if not isinstance(horizon, (int, np.integer)) or horizon < 1:
        raise ValueError("Horizon must be a positive integer")
    out: TargetSpec = {**spec}
    offset = int(horizon) - 1
    for key in LABEL_COLUMNS:
        if key not in spec:
            raise ValueError(f"Missing label metadata: {key}")
        values = np.asarray(spec[key])
        fill = np.datetime64("NaT", "ns") if values.dtype.kind == "M" else (np.nan if key == "y" else None)
        shifted = np.full(values.shape, fill, dtype=values.dtype if key != "version" else object)
        if offset < len(values):
            shifted[:len(values) - offset] = values[offset:]
        out[key] = shifted
    out["lead"] = int(spec["lead"]) + offset
    return out


def available_labels(spec: TargetSpec, indices: ArrayLike, cutoff: DateLike) -> PositionArray:
    """Retain only finite labels whose complete scoring truth is available by cutoff.

    Use validation start for fitting labels and test start for validation labels.
    Same cutoff policy applies to baselines and graph/model fitting targets.
    """
    positions: PositionArray = np.asarray(indices, dtype=int)
    if "known_at" not in spec:
        raise ValueError("Target availability metadata is required")
    known = pd.to_datetime(np.asarray(spec["known_at"])[positions], utc=True)
    release_cutoff = pd.to_datetime(cutoff, utc=True)
    eligible = known.notna() & (known <= release_cutoff)
    if "period_end" in spec:
        period_end = pd.to_datetime(np.asarray(spec["period_end"])[positions], utc=True)
        eligible &= period_end.notna() & (period_end <= release_cutoff)
    selected: PositionArray = positions[np.isfinite(np.asarray(spec["y"])[positions]) & eligible]
    return selected


def typed_change(values: ChangeValues, kind: str, periods: int = 1) -> pd.Series[float]:
    """Percentage-point/level differences for rates, spreads and signed oil prices.

    Strictly positive levels use fractional change, without filling missing months.
    Signed prices use native-unit differences; calling code should label units clearly.
    """
    series = pd.Series(values, copy=True, dtype=float)
    if not _float_series(series):
        raise TypeError("Expected the requested float64 series")
    if periods < 1:
        raise ValueError("Change periods must be positive")
    if np.isinf(series).any():
        raise ValueError("Transforms require finite or missing input values")
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        if kind in ("rate", "spread", "signed_price"):
            result = series.diff(periods)
        elif kind == "positive_level":
            if (series.dropna() <= 0).any():
                raise ValueError("Positive-level transform received a nonpositive value")
            result = series / series.shift(periods) - 1
        else:
            raise ValueError(f"Unknown transform kind: {kind}")
    if np.isinf(result).any():
        raise ValueError("Transform overflow produced a nonfinite result")
    return result


def validate_temporal_cache(data: TemporalCache) -> None:
    """Reject legacy caches and incomplete timing; validation never upgrades a cache."""
    if data.get("temporal_schema") != TEMPORAL_SCHEMA:
        raise ValueError("Incompatible temporal cache schema; rebuild from source events")
    if data.get("feature_policy") != "per_origin_asof":
        raise ValueError("Cache must reconstruct features separately at each origin")
    if "monthly_index" not in data or "time_index" not in data or "X" not in data or not data.get("target_specs"):
        raise ValueError("Cache requires origin index, features and targets")
    index = _utc_index(data["monthly_index"])
    alias = _utc_index(data["time_index"])
    if not index.equals(alias):
        raise ValueError("time_index must equal canonical monthly_index forecast origins")
    if pd.DatetimeIndex(data["time_index"]).tz is not None or pd.DatetimeIndex(data["monthly_index"]).tz is not None:
        raise ValueError("Cache origins must use UTC represented without timezone")
    if not index.is_unique or not index.is_monotonic_increasing or index.hasnans:
        raise ValueError("Invalid origin index")
    features = np.asarray(data["X"])
    if features.ndim != 3 or min(features.shape) < 1 or not np.isfinite(features).all():
        raise ValueError("Features require finite nonempty (time, node, feature) shape")
    if len(features) != len(index):
        raise ValueError("Features and origins have different lengths")
    names, classes = data.get("node_names", []), data.get("node_class", [])
    if len(names) != features.shape[1] or len(set(names)) != len(names) or len(classes) != len(names):
        raise ValueError("Node metadata must match feature tensor")
    if not set(classes).issubset({"macro", "corp"}):
        raise ValueError("Unknown node class")
    for name, spec in data["target_specs"].items():
        node = spec.get("node_idx")
        if not isinstance(node, (int, np.integer)) or not 0 <= node < len(names):
            raise ValueError(f"{name}: explicit valid node_idx required")
        # Preserve native dispatch: Boolean indexing can return an array rather
        # than a name. This boundary must not coerce the index or lookup result.
        node_name: object = itemgetter(node)(names)
        if spec.get("series") != node_name:
            raise ValueError(f"{name}: explicit series must match target node")
        if spec.get("target_mode") != "forecast":
            raise ValueError(f"{name}: explicit forecast target_mode required; nowcast is unsupported")
        if not isinstance(spec.get("lead"), (int, np.integer)) or spec["lead"] < 1:
            raise ValueError(f"{name}: explicit positive nominal lead required")
        if spec.get("scoring_policy") != "first_disclosed" or "history_events" not in spec:
            raise ValueError(f"{name}: explicit scoring policy and version history required")
        validate_events(spec["history_events"])
        for key in LABEL_COLUMNS:
            if key not in spec or len(spec[key]) != len(index):
                raise ValueError(f"{name}: missing or misaligned {key}")
        if np.isinf(spec["y"]).any():
            raise ValueError(f"{name}: labels may be finite or missing, never infinite")
        finite = np.isfinite(spec["y"])
        for key in _LABEL_METADATA:
            if pd.isna(np.asarray(spec[key])[finite]).any():
                raise ValueError(f"{name}: finite labels require {key}")
        starts = pd.to_datetime(np.asarray(spec["period_start"])[finite])
        ends = pd.to_datetime(np.asarray(spec["period_end"])[finite])
        if (starts > ends).any():
            raise ValueError(f"{name}: invalid label interval")
        if (index[finite] >= starts).any():
            raise ValueError(f"{name}: forecast origins must precede actual observation intervals")
        if pd.MultiIndex.from_arrays([starts, ends]).has_duplicates:
            raise ValueError(f"{name}: a scoring interval may occur only once per horizon")


def monthly_targets(events: pd.DataFrame, origins: Dates, series: str, kind: str = "positive_level") -> TargetSpec:
    """First-disclosed year-over-year change; unemployment uses percentage points."""
    truth = first_disclosed(events)
    truth = truth.loc[truth.series == series].set_index("period_end")
    rows: list[EventRecord] = []
    for index_end, row in truth.iterrows():
        end = _timestamp(index_end)
        prior_end = end - pd.offsets.MonthEnd(12)
        if prior_end not in truth.index:
            continue
        prior = truth.loc[prior_end]
        operands: list[object] = [prior.value, row.value]
        value = typed_change(operands, kind).iloc[-1]
        rows.append(dict(series=series, period_start=_timestamp(row.period_start), period_end=end,
                         known_at=max(_timestamp(row.known_at), _timestamp(prior.known_at)), value=value,
                         version=f"{row.version}|{prior.version}"))
    history = validate_events(pd.DataFrame(rows, columns=EVENT_COLUMNS))
    return target_from_history(history, origins, series, lead=1, frequency="monthly",
                               units="percentage_points" if kind == "rate" else "fraction")


def target_from_history(history: pd.DataFrame, origins: Dates, series: str, lead: Integer,
                        frequency: str, units: str = "fraction") -> TargetSpec:
    origins = pd.DatetimeIndex(origins)
    spec: TargetSpec = dict(y=np.full(len(origins), np.nan), lead=lead, series=series,
                frequency=frequency, units=units, target_mode="forecast",
                scoring_policy="first_disclosed", history_events=validate_events(history),
                version=np.full(len(origins), None, dtype=object),
                period_start=np.full(len(origins), np.datetime64("NaT", "ns")),
                period_end=np.full(len(origins), np.datetime64("NaT", "ns")),
                known_at=np.full(len(origins), np.datetime64("NaT", "ns")))
    for row in first_disclosed(history).itertuples(index=False):
        pos = origins.searchsorted(row.period_start) - 1
        if pos < 0 or _timestamp(row.period_end) > origins[-1]:
            continue
        if np.isfinite(spec["y"][pos]):
            raise ValueError("Multiple targets at one forecast origin")
        spec["y"][pos] = row.value
        spec["version"][pos] = row.version
        for key in _DATE_COLUMNS:
            spec[key][pos] = _timestamp(getattr(row, key)).to_datetime64()
    return spec


def disclosed_history(spec: TargetSpec, origin: DateLike) -> pd.DataFrame:
    """First-disclosed target values usable for conditioning at this origin."""
    frame = events_asof(spec["history_events"], origin, first=True)
    cutoff = pd.Timestamp(origin)
    if cutoff.tzinfo is not None:
        cutoff = cutoff.tz_convert("UTC").tz_localize(None)
    return frame.loc[
        (frame.series == spec["series"]) & (frame.period_end <= cutoff)
    ].sort_values("period_end")


def target_aux(spec: TargetSpec, origin: DateLike, anchor_k: int, n_lags: int) -> FeatureArray:
    values = disclosed_history(spec, origin).value.to_numpy()
    if not len(values):
        raise ValueError("No disclosed target history at forecast origin")
    if len(values) < n_lags:
        raise ValueError("Insufficient disclosed target lags; target padding is unsupported")
    result: FeatureArray = np.r_[np.mean(values[-anchor_k:]), values[-n_lags:][::-1]].astype(np.float32)
    return result


def fit_positions(data: OriginData, fold: Fold, spec: TargetSpec, split: Split, lookback: int) -> PositionArray:
    positions: PositionArray = np.arange(max(fold[split][0], lookback), fold[split][1])
    cutoff = data["time_index"][fold["val" if split == "train" else "test"][0]]
    if split == "test":
        selected: PositionArray = positions[np.isfinite(spec["y"][positions])]
        return selected
    return available_labels(spec, positions, cutoff)


def forecast_ids(data: OriginData, spec: TargetSpec, positions: Positions) -> list[ForecastId]:
    return [(str(data["time_index"][t]), str(spec["period_start"][t]),
             str(spec["period_end"][t])) for t in positions]


def fit_mase_history(data: OriginData, fold: Fold, spec: TargetSpec, lookback: int,
                     positions: Positions | None = None) -> MaseHistory:
    """Finite training labels only, with exact period identities for gap-safe MASE."""
    if positions is None:
        positions = fit_positions(data, fold, spec, "train", lookback)
    return dict(values=np.asarray(spec["y"])[positions],
                period_start=np.asarray(spec["period_start"])[positions],
                period_end=np.asarray(spec["period_end"])[positions],
                frequency=spec.get("frequency", "fiscal_quarter"))


def causal_node_features(events: pd.DataFrame, origins: Dates, names: Sequence[str],
                         kinds: Mapping[str, str], frequencies: Mapping[str, str], *,
                         sidecar: TemporalSidecar[object] | None = None) -> FeatureArray:
    """Seven features: last level/change/6-month change, age, missing flag, calendar.

    Each historical origin reconstructs its own vintage. Daily predictors use monthly
    means of available daily observations in completed months (not assumed complete
    business-day coverage); monthly observations and fiscal intervals stay unfilled.
    Zero is a feature placeholder accompanied by an explicit missing indicator.
    """
    selected_sidecar = get_temporal_sidecar(events) if sidecar is None else sidecar
    events = validate_events(events)
    origins = pd.DatetimeIndex(origins)
    result = np.zeros((len(origins), len(names), 7), dtype=np.float32)
    state_aware = selected_sidecar is None or (
        isinstance(selected_sidecar, TemporalStateSidecar) and selected_sidecar.state_aware)
    for j, name in enumerate(names):
        source = events.loc[events.series == name]
        for i, origin in enumerate(origins):
            cutoff = pd.Timestamp(origin)
            if cutoff.tzinfo is not None:
                cutoff = cutoff.tz_convert("UTC").tz_localize(None)
            if state_aware:
                snap = events_asof_state(source, origin, sidecar=selected_sidecar)
                snap = snap.sort_values("period_end")
                snap = snap.loc[snap.period_end <= cutoff]
                if snap.empty or snap.state.iloc[-1] != "finite":
                    result[i, j, 4] = 1.
                    continue
                snap = snap.loc[snap.state == "finite"]
            else:
                snap = events_asof(source, origin, sidecar=selected_sidecar)
                snap = snap.loc[snap.period_end <= cutoff]
                if snap.empty:
                    result[i, j, 4] = 1.
                    continue
                snap = snap.sort_values("period_end")
            cyc = [np.sin(2 * np.pi * origin.month / 12), np.cos(2 * np.pi * origin.month / 12)]
            result[i, j, 5:] = cyc
            last = snap.iloc[-1]
            if frequencies[name] == "fiscal_quarter":
                values = snap.set_index("period_end").value
                # Only exact year-ago fiscal matching supplies a growth feature.
                matches = snap.loc[(last.period_end - snap.period_end).dt.days.between(350, 380)
                                   & (last.period_start - snap.period_start).dt.days.between(350, 380)]
                change = last.value / matches.iloc[0].value - 1 if len(matches) == 1 and matches.iloc[0].value > 0 else np.nan
                change6 = np.nan
            else:
                values = snap.set_index("period_end").value
                if frequencies[name] == "D":
                    values = values.resample("ME").mean()
                    values = values.loc[values.index <= origin]
                elif frequencies[name] != "M":
                    raise ValueError("Unsupported source frequency")
                if values.empty:
                    result[i, j, 4] = 1.
                    continue
                values = values.reindex(pd.date_range(values.index[0], values.index[-1], freq="ME"))
                change = typed_change(values, kinds[name], 1).iloc[-1]
                change6 = typed_change(values, kinds[name], 6).iloc[-1]
                last = snap.loc[snap.period_end <= values.index[-1]].iloc[-1]
            block = [float(values.iloc[-1]), change, change6,
                     (origin - last.period_end).days / 30.4375,
                     float(not np.isfinite(change) or not np.isfinite(change6))]
            result[i, j, :5] = np.nan_to_num(block, nan=0.)
    return result
