"""Release-aware alignment of validated event records onto a monthly grid.

The module is deliberately data-only.  It consumes the shared event contract,
selects versions with :func:`abacus_core.temporal.events_asof`, and then applies
the declared economic-period aggregation.  It never fetches, fills, imputes, or
uses a later release to repair an earlier origin.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass
from typing import Literal, cast

import numpy as np
import pandas as pd

from .temporal import DateLike, events_asof, validate_events

__all__ = ["AlignmentError", "AlignmentPolicy", "ALIGNMENT_COLUMNS", "align_monthly", "align_monthly_asof"]

Cadence = Literal["M", "D", "W", "Q"]
Mode = Literal["passthrough", "last_released", "last", "mean", "sum"]
CrossMonthWeek = Literal["not_applicable", "point_date", "exclude", "end_date"]

ALIGNMENT_COLUMNS: tuple[str, ...] = (
    "origin", "series", "period_start", "period_end", "known_at", "version", "value",
    "missing", "economic_period_age_days", "release_age_days", "observed_count",
    "observed_span_days", "aggregation_mode", "coverage",
)
_COVERAGE = "observed_count_and_span_not_assumed_completeness"
_PERIODS_BY_CADENCE: dict[Cadence, frozenset[str]] = {
    "M": frozenset({"calendar_month", "month_end_sample"}),
    "D": frozenset({"observation_day"}),
    "W": frozenset({"week_ending_saturday", "week_ending_friday", "monday_point"}),
    "Q": frozenset({"calendar_quarter"}),
}


class AlignmentError(ValueError):
    """A source, policy, or monthly-origin contract cannot be satisfied."""


@dataclass(frozen=True, slots=True)
class AlignmentPolicy:
    """One validated source declaration for monthly alignment.

    The registry validator is the normal boundary for production declarations;
    this small immutable value object gives notebook and app callers a typed
    composable contract without making pandas rows or JSON mutable policy.
    """

    series: str
    native_cadence: Cadence
    mode: Mode
    period_policy: str
    partial_month_policy: Literal["completed_months_only"] = "completed_months_only"
    cross_month_week: CrossMonthWeek = "not_applicable"

    def __post_init__(self) -> None:
        if type(self.series) is not str or not self.series:
            raise AlignmentError("Alignment series must be a nonempty identifier")
        if self.native_cadence not in _PERIODS_BY_CADENCE:
            raise AlignmentError("Unsupported alignment cadence")
        if self.period_policy not in _PERIODS_BY_CADENCE[self.native_cadence]:
            raise AlignmentError("Alignment period policy contradicts cadence")
        if self.partial_month_policy != "completed_months_only":
            raise AlignmentError("Only completed economic months are supported")
        allowed: dict[Cadence, frozenset[Mode]] = {
            "M": frozenset({"passthrough"}),
            "Q": frozenset({"last_released"}),
            "D": frozenset({"last", "mean", "sum"}),
            "W": frozenset({"last", "mean", "sum"}),
        }
        if self.mode not in allowed[self.native_cadence]:
            raise AlignmentError("Alignment mode contradicts cadence")
        if self.native_cadence != "W" and self.cross_month_week != "not_applicable":
            raise AlignmentError("Cross-month week policy applies only to weekly sources")
        if self.native_cadence == "W" and self.cross_month_week == "not_applicable":
            raise AlignmentError("Weekly alignment requires a cross-month policy")
        if self.native_cadence == "W" and self.period_policy == "monday_point" \
                and self.cross_month_week != "point_date":
            raise AlignmentError("Point weekly samples require point_date assignment")


def _timestamp(value: object, label: str) -> pd.Timestamp:
    try:
        result = pd.Timestamp(cast(DateLike, value))
    except (TypeError, ValueError) as error:
        raise AlignmentError(f"Invalid {label}") from error
    if pd.isna(result):
        raise AlignmentError(f"Invalid {label}")
    if result.tzinfo is not None:
        result = result.tz_convert("UTC").tz_localize(None)
    return result


def _origins(values: Sequence[DateLike]) -> list[pd.Timestamp]:
    result = [_timestamp(value, "monthly origin") for value in values]
    if not result:
        raise AlignmentError("At least one monthly origin is required")
    if any(value != value.normalize() or value.day != value.days_in_month for value in result):
        raise AlignmentError("Origins must be midnight month-end dates")
    if len(set(result)) != len(result) or result != sorted(result):
        raise AlignmentError("Origins must be unique and increasing")
    return result


def _month_bounds(origin: pd.Timestamp) -> tuple[pd.Timestamp, pd.Timestamp]:
    start = origin.replace(day=1)
    return start, origin


def _empty_row(origin: pd.Timestamp, policy: AlignmentPolicy) -> dict[str, object]:
    month_start, month_end = _month_bounds(origin)
    period_start: object = month_start
    period_end: object = month_end
    if policy.native_cadence == "Q":
        period_start = pd.NaT
        period_end = pd.NaT
    return {
        "origin": origin, "series": policy.series, "period_start": period_start,
        "period_end": period_end, "known_at": pd.NaT, "version": "", "value": np.nan,
        "missing": True, "economic_period_age_days": np.nan, "release_age_days": np.nan,
        "observed_count": 0, "observed_span_days": 0, "aggregation_mode": policy.mode,
        "coverage": _COVERAGE,
    }


def _age(origin: pd.Timestamp, period_end: pd.Timestamp, known_at: pd.Timestamp) -> tuple[int, int]:
    return (origin - period_end).days, (origin - known_at).days


def _single_row(origin: pd.Timestamp, policy: AlignmentPolicy, row: pd.Series[float], *,
                count: int = 1, span: int | None = None) -> dict[str, object]:
    period_start = _timestamp(cast(DateLike, row["period_start"]), "event period start")
    period_end = _timestamp(cast(DateLike, row["period_end"]), "event period end")
    known_at = _timestamp(cast(DateLike, row["known_at"]), "event availability")
    economic_age, release_age = _age(origin, period_end, known_at)
    observed_span = (period_end - period_start).days + 1 if span is None else span
    return {
        "origin": origin, "series": policy.series, "period_start": period_start,
        "period_end": period_end, "known_at": known_at, "version": str(row["version"]),
        "value": float(row["value"]), "missing": False,
        "economic_period_age_days": economic_age, "release_age_days": release_age,
        "observed_count": count, "observed_span_days": observed_span,
        "aggregation_mode": policy.mode, "coverage": _COVERAGE,
    }


def _monthly(snapshot: pd.DataFrame, origin: pd.Timestamp, policy: AlignmentPolicy) -> dict[str, object]:
    start, end = _month_bounds(origin)
    if policy.period_policy == "month_end_sample":
        start = end
    candidates = snapshot.loc[
        (snapshot["series"] == policy.series)
        & (snapshot["period_start"] == start)
        & (snapshot["period_end"] == end)
    ]
    if len(candidates) > 1:
        raise AlignmentError("Multiple monthly events match one origin")
    if candidates.empty:
        return _empty_row(origin, policy)
    return _single_row(origin, policy, candidates.iloc[0])


def _quarterly(snapshot: pd.DataFrame, origin: pd.Timestamp,
               policy: AlignmentPolicy) -> dict[str, object]:
    candidates = snapshot.loc[
        (snapshot["series"] == policy.series) & (snapshot["period_end"] <= origin)
    ].sort_values(["period_end", "period_start", "known_at", "version"])
    if candidates.empty:
        return _empty_row(origin, policy)
    return _single_row(origin, policy, candidates.iloc[-1])


def _weekly_or_daily(snapshot: pd.DataFrame, origin: pd.Timestamp,
                     policy: AlignmentPolicy) -> dict[str, object]:
    month_start, month_end = _month_bounds(origin)
    source = snapshot.loc[
        (snapshot["series"] == policy.series)
        & (snapshot["period_end"] <= origin)
    ]
    if policy.native_cadence == "D":
        source = source.loc[
            (source["period_start"] >= month_start) & (source["period_end"] <= month_end)
        ]
    elif policy.cross_month_week == "exclude":
        source = source.loc[
            (source["period_start"] >= month_start) & (source["period_end"] <= month_end)
        ]
    elif policy.cross_month_week == "point_date":
        source = source.loc[
            (source["period_start"] == source["period_end"])
            & source["period_end"].between(month_start, month_end)
        ]
    elif policy.cross_month_week == "end_date":
        source = source.loc[source["period_end"].between(month_start, month_end)]
    if source.empty:
        return _empty_row(origin, policy)
    source = source.sort_values(["period_end", "period_start", "known_at", "version"])
    if policy.mode == "last":
        return _single_row(origin, policy, source.iloc[-1])
    values = pd.to_numeric(source["value"], errors="raise").astype(float)
    value = float(values.mean() if policy.mode == "mean" else values.sum())
    starts = pd.to_datetime(source["period_start"], errors="raise")
    ends = pd.to_datetime(source["period_end"], errors="raise")
    known = pd.to_datetime(source["known_at"], errors="raise")
    period_start = starts.min()
    period_end = ends.max()
    known_at = known.max()
    versions = "|".join(sorted(str(item) for item in source["version"].tolist()))
    observed_span = (period_end - period_start).days + 1
    economic_age, release_age = _age(origin, period_end, known_at)
    return {
        "origin": origin, "series": policy.series, "period_start": period_start,
        "period_end": period_end, "known_at": known_at, "version": versions,
        "value": value, "missing": False, "economic_period_age_days": economic_age,
        "release_age_days": release_age, "observed_count": len(source),
        "observed_span_days": observed_span, "aggregation_mode": policy.mode,
        "coverage": _COVERAGE,
    }


def _row_for(snapshot: pd.DataFrame, origin: pd.Timestamp,
             policy: AlignmentPolicy) -> dict[str, object]:
    if policy.native_cadence == "M":
        return _monthly(snapshot, origin, policy)
    if policy.native_cadence == "Q":
        return _quarterly(snapshot, origin, policy)
    return _weekly_or_daily(snapshot, origin, policy)


def align_monthly(events: pd.DataFrame, origins: Sequence[DateLike],
                  policies: Mapping[str, AlignmentPolicy]) -> pd.DataFrame:
    """Align validated source events to each completed monthly origin.

    Versions are selected before high-frequency aggregation.  Consequently a
    correction released after an origin cannot change that origin's aggregate.
    The returned table has one row per origin and policy, including explicit
    missing rows, and never claims that observed spans are complete coverage.
    """
    if not isinstance(policies, Mapping) or not policies:
        raise AlignmentError("At least one alignment policy is required")
    normalized: dict[str, AlignmentPolicy] = {}
    for key, policy in policies.items():
        if type(key) is not str or not isinstance(policy, AlignmentPolicy):
            raise AlignmentError("Policies must map identifiers to AlignmentPolicy values")
        if key != policy.series or key in normalized:
            raise AlignmentError("Policy keys must match unique series identifiers")
        normalized[key] = policy
    grid = _origins(origins)
    frame = validate_events(events)
    rows: list[dict[str, object]] = []
    for origin in grid:
        snapshot = events_asof(frame, origin)
        for policy in normalized.values():
            rows.append(_row_for(snapshot, origin, policy))
    result = pd.DataFrame.from_records(rows, columns=list(ALIGNMENT_COLUMNS))
    result.attrs = {
        key: deepcopy(events.attrs[key])
        for key in ("date_provenance", "raw_observations", "raw_missing_observations",
                    "frequencies", "period_policies", "provider_frequencies")
        if key in events.attrs
    }
    result.attrs["alignment_coverage"] = _COVERAGE
    result.attrs["alignment_policy_series"] = list(normalized)
    return result


def align_monthly_asof(events: pd.DataFrame, asof: DateLike, periods: Sequence[DateLike],
                       policies: Mapping[str, AlignmentPolicy]) -> pd.DataFrame:
    """Align several economic periods to one shared event-availability cutoff.

    ``align_monthly`` uses each of its origins for two things at once: which
    economic period to aggregate, and the event-availability cutoff for
    selecting a version. That conflation is wrong for a lagged-feature table
    read from a single forecast origin: period *P* (a past month) needs
    "as known at *asof*" (the forecast origin), not "as known at *P*'s own
    end" — the latter would freeze *P* to its first release forever, even at
    a later *asof* that has already seen *P*'s own revision or first
    disclosure. Here every period shares the one ``events_asof(events, asof)``
    snapshot, so a value unavailable at its own period's end can still
    appear once ``asof`` reaches its actual release date, while a correction
    released after ``asof`` still cannot appear for any period.
    """
    if not isinstance(policies, Mapping) or not policies:
        raise AlignmentError("At least one alignment policy is required")
    normalized: dict[str, AlignmentPolicy] = {}
    for key, policy in policies.items():
        if type(key) is not str or not isinstance(policy, AlignmentPolicy):
            raise AlignmentError("Policies must map identifiers to AlignmentPolicy values")
        if key != policy.series or key in normalized:
            raise AlignmentError("Policy keys must match unique series identifiers")
        normalized[key] = policy
    period_grid = _origins(periods)
    cutoff = _origins([asof])[0]
    frame = validate_events(events)
    snapshot = events_asof(frame, cutoff)
    rows: list[dict[str, object]] = []
    for period in period_grid:
        for policy in normalized.values():
            rows.append(_row_for(snapshot, period, policy))
    result = pd.DataFrame.from_records(rows, columns=list(ALIGNMENT_COLUMNS))
    result.attrs = {
        key: deepcopy(events.attrs[key])
        for key in ("date_provenance", "raw_observations", "raw_missing_observations",
                    "frequencies", "period_policies", "provider_frequencies")
        if key in events.attrs
    }
    result.attrs["alignment_coverage"] = _COVERAGE
    result.attrs["alignment_policy_series"] = list(normalized)
    return result
