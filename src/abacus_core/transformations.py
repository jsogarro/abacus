"""Release-aware monthly transformations over validated event frames.

The module keeps the economic period and availability clocks visible in every
output row.  It selects a finite event snapshot first, then joins exact
calendar-month operands.  No operation fills, interpolates, prorates, or
replaces an unavailable or nonpositive denominator.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Literal, SupportsFloat, TypedDict, cast

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike

from .temporal import DateLike, events_asof, first_disclosed, validate_events

__all__ = [
    "CPIOutputs",
    "DEFAULT_TRANSFORMATION_POLICY",
    "OutputDefinition",
    "SelectionMode",
    "TransformationError",
    "TransformationPolicy",
    "TransformationRecord",
    "TRANSFORMATION_COLUMNS",
    "cpi_outputs",
    "transform_cpi",
    "transform_monthly",
]

type SelectionMode = Literal["first_disclosed", "latest_asof"]
type OutputKind = Literal["monthly_level", "mom_fraction", "yoy_fraction"]
type LagMonths = Literal[0, 1, 12]
type TransformationKind = Literal["identity", "fractional_change"]
type MissingReason = Literal[
    "missing_denominator", "nonpositive_denominator", "nonpositive_numerator"
]


TRANSFORMATION_COLUMNS: tuple[str, ...] = (
    "selection_mode",
    "origin",
    "series",
    "output_id",
    "transformation",
    "lag_months",
    "period_start",
    "period_end",
    "known_at",
    "value",
    "version",
    "units",
    "seasonal_adjustment",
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
    "missing",
    "missing_reason",
)


class TransformationRecord(TypedDict):
    """One auditable monthly output row."""

    selection_mode: SelectionMode
    origin: pd.Timestamp | None
    series: str
    output_id: str
    transformation: TransformationKind
    lag_months: LagMonths
    period_start: pd.Timestamp
    period_end: pd.Timestamp
    known_at: pd.Timestamp | None
    value: float
    version: str
    units: str
    seasonal_adjustment: str
    numerator_period_start: pd.Timestamp
    numerator_period_end: pd.Timestamp
    numerator_known_at: pd.Timestamp
    numerator_version: str
    numerator_value: float
    denominator_period_start: pd.Timestamp | None
    denominator_period_end: pd.Timestamp | None
    denominator_known_at: pd.Timestamp | None
    denominator_version: str
    denominator_value: float
    missing: bool
    missing_reason: MissingReason | None


class TransformationError(ValueError):
    """A transformation policy or monthly event contract cannot be satisfied."""


@dataclass(frozen=True, slots=True)
class OutputDefinition:
    """The stable identity and lag for one monthly output."""

    name: str
    lag_months: LagMonths
    units: str

    def __post_init__(self) -> None:
        if type(self.name) is not str or not self.name.strip():
            raise TransformationError("Output name must be a nonempty identifier")
        if type(self.units) is not str or not self.units.strip():
            raise TransformationError("Output units must be a nonempty label")
        if self.lag_months not in (0, 1, 12):
            raise TransformationError("Output lag must be 0, 1, or 12 months")


@dataclass(frozen=True, slots=True)
class TransformationPolicy:
    """Immutable CPI identity, metadata, and fixed monthly change horizons."""

    series: str = "CPIAUCSL"
    monthly_level: str = "CPIAUCSL_level"
    mom_fraction: str = "CPIAUCSL_mom_fraction"
    yoy_fraction: str = "CPIAUCSL_yoy_fraction"
    native_units: str = "Index 1982-1984=100"
    seasonal_adjustment: str = "Seasonally Adjusted"
    mom_lag: Literal[1] = 1
    yoy_lag: Literal[12] = 12

    def __post_init__(self) -> None:
        for label, value in (
            ("series", self.series),
            ("monthly level output", self.monthly_level),
            ("MoM output", self.mom_fraction),
            ("YoY output", self.yoy_fraction),
            ("native units", self.native_units),
            ("seasonal adjustment", self.seasonal_adjustment),
        ):
            if type(value) is not str or not value.strip():
                raise TransformationError(f"{label} must be a nonempty label")
        if len({self.monthly_level, self.mom_fraction, self.yoy_fraction}) != 3:
            raise TransformationError("Monthly outputs must have distinct identities")
        if self.mom_lag != 1 or self.yoy_lag != 12:
            raise TransformationError("CPI MoM and YoY lags are fixed at 1 and 12 months")

    @property
    def source_series(self) -> str:
        """Config-compatible spelling for the source identifier."""
        return self.series

    @property
    def units(self) -> str:
        """The source level's native units."""
        return self.native_units

    @property
    def outputs(self) -> tuple[OutputDefinition, OutputDefinition, OutputDefinition]:
        """Return the three output definitions in level/MoM/YoY order."""
        return (
            OutputDefinition(self.monthly_level, 0, self.native_units),
            OutputDefinition(self.mom_fraction, self.mom_lag, "fraction"),
            OutputDefinition(self.yoy_fraction, self.yoy_lag, "fraction"),
        )


DEFAULT_TRANSFORMATION_POLICY = TransformationPolicy()


@dataclass(frozen=True, slots=True)
class CPIOutputs:
    """The three separately identified monthly CPI result frames."""

    monthly_level: pd.DataFrame
    mom_fraction: pd.DataFrame
    yoy_fraction: pd.DataFrame

    @property
    def level(self) -> pd.DataFrame:
        """Short alias for the monthly level frame."""
        return self.monthly_level

    def __getitem__(self, key: OutputKind) -> pd.DataFrame:
        if key == "monthly_level":
            return self.monthly_level
        if key == "mom_fraction":
            return self.mom_fraction
        if key == "yoy_fraction":
            return self.yoy_fraction
        raise KeyError(key)


@dataclass(frozen=True, slots=True)
class _MonthlyEvent:
    period_start: pd.Timestamp
    period_end: pd.Timestamp
    known_at: pd.Timestamp
    value: float
    version: str


def _timestamp(value: object, label: str) -> pd.Timestamp:
    try:
        result = pd.Timestamp(cast(DateLike, value))
    except (TypeError, ValueError) as error:
        raise TransformationError(f"Invalid {label}") from error
    if pd.isna(result):
        raise TransformationError(f"Invalid {label}")
    if result.tzinfo is not None:
        result = result.tz_convert("UTC").tz_localize(None)
    return result


def _real_value(value: object) -> float:
    if isinstance(value, complex) or np.iscomplexobj(cast(ArrayLike, value)):
        raise TransformationError("Monthly transformations require real numeric values")
    try:
        result = float(cast(SupportsFloat, value))
    except (TypeError, ValueError, OverflowError) as error:
        raise TransformationError("Monthly transformations require real numeric values") from error
    if not np.isfinite(result):
        raise TransformationError("Monthly transformations require finite numeric values")
    return result


def _monthly_events(selected: pd.DataFrame, series: str) -> dict[tuple[pd.Timestamp, pd.Timestamp], _MonthlyEvent]:
    source = selected.loc[selected["series"] == series]
    result: dict[tuple[pd.Timestamp, pd.Timestamp], _MonthlyEvent] = {}
    months: set[tuple[int, int]] = set()
    for row in source.itertuples(index=False):
        period_start = _timestamp(getattr(row, "period_start"), "period start")
        period_end = _timestamp(getattr(row, "period_end"), "period end")
        expected_start = period_start.to_period("M").start_time
        expected_end = period_start.to_period("M").end_time.normalize()
        if period_start != expected_start or period_end != expected_end:
            raise TransformationError("Monthly events must use exact calendar-month intervals")
        month = (period_start.year, period_start.month)
        if month in months:
            raise TransformationError("Multiple event intervals match one calendar month")
        months.add(month)
        key = (period_start, period_end)
        if key in result:
            raise TransformationError("Duplicate monthly event identity")
        result[key] = _MonthlyEvent(
            period_start=period_start,
            period_end=period_end,
            known_at=_timestamp(getattr(row, "known_at"), "event availability"),
            value=_real_value(getattr(row, "value")),
            version=str(getattr(row, "version")),
        )
    return result


def _origin(value: DateLike) -> pd.Timestamp:
    return _timestamp(value, "latest-as-of origin")


def _select_events(
    events: pd.DataFrame,
    policy: TransformationPolicy,
    selection: SelectionMode,
    origin: DateLike | None,
) -> tuple[pd.DataFrame, pd.Timestamp | None]:
    validated = validate_events(events)
    if selection == "first_disclosed":
        selected = first_disclosed(validated)
        selected_origin: pd.Timestamp | None = None
    elif selection == "latest_asof":
        if origin is None:
            raise TransformationError("latest_asof selection requires an explicit origin")
        selected_origin = _origin(origin)
        selected = events_asof(validated, selected_origin)
    else:
        raise TransformationError(f"Unknown selection mode: {selection}")
    source = selected.loc[selected["series"] == policy.series].copy(deep=True)
    return source, selected_origin


def _denominator_key(numerator: _MonthlyEvent, lag: LagMonths) -> tuple[pd.Timestamp, pd.Timestamp]:
    period = numerator.period_start.to_period("M") - lag
    return period.start_time, period.end_time.normalize()


def _record(
    policy: TransformationPolicy,
    definition: OutputDefinition,
    output_kind: OutputKind,
    selection: SelectionMode,
    origin: pd.Timestamp | None,
    numerator: _MonthlyEvent,
    denominator: _MonthlyEvent | None,
    value: float,
    missing_reason: MissingReason | None,
    denominator_key: tuple[pd.Timestamp, pd.Timestamp] | None,
) -> TransformationRecord:
    if denominator is None:
        denominator_start = denominator_key[0] if denominator_key is not None else None
        denominator_end = denominator_key[1] if denominator_key is not None else None
        denominator_known_at = None
        denominator_version = ""
        denominator_value = np.nan
        derived_known_at = None
        version = ""
    else:
        denominator_start = denominator.period_start
        denominator_end = denominator.period_end
        denominator_known_at = denominator.known_at
        denominator_version = denominator.version
        denominator_value = denominator.value
        derived_known_at = max(numerator.known_at, denominator.known_at)
        version = f"{numerator.version}|{denominator.version}"
    return {
        "selection_mode": selection,
        "origin": origin,
        "series": policy.series,
        "output_id": definition.name,
        "transformation": "identity" if definition.lag_months == 0 else "fractional_change",
        "lag_months": definition.lag_months,
        "period_start": numerator.period_start,
        "period_end": numerator.period_end,
        "known_at": numerator.known_at if definition.lag_months == 0 else derived_known_at,
        "value": value,
        "version": numerator.version if definition.lag_months == 0 else version,
        "units": definition.units,
        "seasonal_adjustment": policy.seasonal_adjustment,
        "numerator_period_start": numerator.period_start,
        "numerator_period_end": numerator.period_end,
        "numerator_known_at": numerator.known_at,
        "numerator_version": numerator.version,
        "numerator_value": numerator.value,
        "denominator_period_start": denominator_start,
        "denominator_period_end": denominator_end,
        "denominator_known_at": denominator_known_at,
        "denominator_version": denominator_version,
        "denominator_value": denominator_value,
        "missing": missing_reason is not None,
        "missing_reason": missing_reason,
    }


def _build_output(
    selected: pd.DataFrame,
    policy: TransformationPolicy,
    definition: OutputDefinition,
    output_kind: OutputKind,
    selection: SelectionMode,
    origin: pd.Timestamp | None,
) -> pd.DataFrame:
    monthly = _monthly_events(selected, policy.series)
    rows: list[TransformationRecord] = []
    for numerator in sorted(monthly.values(), key=lambda item: (item.period_end, item.period_start)):
        if definition.lag_months == 0:
            rows.append(_record(policy, definition, output_kind, selection, origin,
                                numerator, None, numerator.value, None, None))
            continue
        denominator_key = _denominator_key(numerator, definition.lag_months)
        denominator = monthly.get(denominator_key)
        if denominator is None:
            rows.append(_record(policy, definition, output_kind, selection, origin,
                                numerator, None, np.nan, "missing_denominator", denominator_key))
            continue
        if denominator.value <= 0:
            rows.append(_record(policy, definition, output_kind, selection, origin,
                                numerator, denominator, np.nan, "nonpositive_denominator", denominator_key))
            continue
        if numerator.value <= 0:
            rows.append(_record(policy, definition, output_kind, selection, origin,
                                numerator, denominator, np.nan, "nonpositive_numerator", denominator_key))
            continue
        with np.errstate(divide="raise", invalid="raise", over="raise"):
            changed = numerator.value / denominator.value - 1.0
        if not np.isfinite(changed):
            raise TransformationError("Fractional change produced a nonfinite value")
        rows.append(_record(policy, definition, output_kind, selection, origin,
                            numerator, denominator, float(changed), None, denominator_key))
    result = pd.DataFrame.from_records(rows, columns=list(TRANSFORMATION_COLUMNS))
    result.attrs["transformation_policy"] = policy
    result.attrs["selection_mode"] = selection
    if origin is not None:
        result.attrs["origin"] = origin
    return result


def transform_monthly(
    events: pd.DataFrame,
    policy: TransformationPolicy = DEFAULT_TRANSFORMATION_POLICY,
    *,
    output: OutputKind = "monthly_level",
    selection: SelectionMode = "first_disclosed",
    origin: DateLike | None = None,
) -> pd.DataFrame:
    """Return one selected monthly CPI output with explicit operand metadata.

    ``first_disclosed`` selects the fixed earliest-disclosure truth.  The
    ``latest_asof`` mode requires ``origin`` and delegates version/tombstone
    selection to :func:`abacus_core.temporal.events_asof`.
    """
    selected, selected_origin = _select_events(events, policy, selection, origin)
    definitions: Mapping[OutputKind, OutputDefinition] = {
        "monthly_level": policy.outputs[0],
        "mom_fraction": policy.outputs[1],
        "yoy_fraction": policy.outputs[2],
    }
    if output not in definitions:
        raise TransformationError(f"Unknown monthly output: {output}")
    return _build_output(selected, policy, definitions[output], output,
                         selection, selected_origin)


def cpi_outputs(
    events: pd.DataFrame,
    policy: TransformationPolicy = DEFAULT_TRANSFORMATION_POLICY,
    *,
    selection: SelectionMode = "first_disclosed",
    origin: DateLike | None = None,
) -> CPIOutputs:
    """Return monthly level, MoM, and YoY frames from one selected snapshot."""
    selected, selected_origin = _select_events(events, policy, selection, origin)
    level, mom, yoy = policy.outputs
    return CPIOutputs(
        monthly_level=_build_output(selected, policy, level, "monthly_level",
                                    selection, selected_origin),
        mom_fraction=_build_output(selected, policy, mom, "mom_fraction",
                                    selection, selected_origin),
        yoy_fraction=_build_output(selected, policy, yoy, "yoy_fraction",
                                    selection, selected_origin),
    )


def transform_cpi(
    events: pd.DataFrame,
    policy: TransformationPolicy = DEFAULT_TRANSFORMATION_POLICY,
    *,
    selection: SelectionMode = "first_disclosed",
    origin: DateLike | None = None,
) -> CPIOutputs:
    """Named alias for :func:`cpi_outputs` used by callers describing a transform."""
    return cpi_outputs(events, policy, selection=selection, origin=origin)
