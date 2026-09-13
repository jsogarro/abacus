"""Pure, release-agnostic diagnostics for a monthly value frame.

The diagnostic contract consumes the already selected monthly transformation
output.  It does not acquire data, select vintages, fit a model, or choose a
transformation.  A stationarity implementation is deliberately injected by
the caller so importing this module remains data-only.
"""
from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
import math
from numbers import Real
import re
from typing import Literal, cast

import pandas as pd

__all__ = ["DiagnosticReport", "StationarityStatus", "diagnose_monthly"]

type StationarityStatus = Literal["passed", "insufficient_sample", "failed", "unavailable"]

_STATUSES: tuple[StationarityStatus, ...] = (
    "passed", "insufficient_sample", "failed", "unavailable",
)
_DIGEST_PATTERN = re.compile(r"[0-9a-f]{64}")
_DATE_COLUMNS: tuple[str, ...] = ("period_end", "date", "month")
_VALUE_COLUMNS: tuple[str, ...] = ("value", "y")
_METADATA_ID_KEYS: tuple[str, ...] = (
    "transformation_ids", "transformations", "transformation_id", "transformation",
)


def _text(value: object, label: str) -> str:
    if type(value) is not str or not isinstance(value, str) or not value.strip():
        raise ValueError(f"{label} must be a nonempty string")
    return value


def _digest(value: object, label: str) -> str:
    text = _text(value, label)
    if _DIGEST_PATTERN.fullmatch(text) is None:
        raise ValueError(f"{label} must be a lowercase SHA-256 digest")
    return text


def _column(frame: pd.DataFrame, candidates: tuple[str, ...], label: str) -> str:
    present = tuple(name for name in candidates if name in frame.columns)
    if len(present) != 1:
        if not present:
            raise ValueError(f"Monthly frame requires one {label} column")
        raise ValueError(f"Monthly frame has multiple {label} columns")
    return present[0]


def _timestamp(value: object) -> pd.Timestamp:
    try:
        parsed = pd.Timestamp(cast(str | int | float, value))
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError("Monthly dates must be valid timestamps") from error
    if pd.isna(parsed):
        raise ValueError("Monthly dates must be present")
    if parsed.tzinfo is not None:
        parsed = parsed.tz_convert("UTC").tz_localize(None)
    if parsed != parsed.normalize() or parsed.day != parsed.days_in_month:
        raise ValueError("Monthly dates must be midnight month-end timestamps")
    return parsed


def _optional_float(value: object) -> float | None:
    if value is None or value is pd.NA or value is pd.NaT:
        return None
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError("Monthly values must be scalar real numbers or missing")
    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError("Monthly values must be scalar real numbers or missing") from error
    if math.isnan(result):
        return None
    if not math.isfinite(result):
        raise ValueError("Monthly values must be finite when present")
    return result


def _missing_flag(value: object) -> bool:
    if type(value) is not bool or not isinstance(value, bool):
        raise ValueError("Monthly missing flags must be boolean")
    return value


def _transformation_ids(
    supplied: Sequence[str] | None,
    metadata: Mapping[str, object] | None,
) -> tuple[str, ...]:
    if supplied is not None and metadata is not None:
        raise ValueError("Provide transformation_ids or metadata, not both")
    raw: object
    scalar_allowed = False
    if supplied is not None:
        raw = supplied
    elif metadata is not None:
        if not isinstance(metadata, Mapping):
            raise TypeError("metadata must be a mapping")
        keys = tuple(key for key in _METADATA_ID_KEYS if key in metadata)
        if len(keys) != 1:
            raise ValueError("metadata must declare one transformation id field")
        raw = metadata[keys[0]]
        scalar_allowed = keys[0] in ("transformation_id", "transformation")
    else:
        raise ValueError("Transformation ids or metadata are required")

    if scalar_allowed and type(raw) is str and isinstance(raw, str):
        items: tuple[object, ...] = (raw,)
    elif isinstance(raw, Sequence) and not isinstance(raw, (str, bytes, bytearray)):
        items = tuple(cast(Sequence[object], raw))
    else:
        raise ValueError("Transformation ids must be a sequence of strings")
    if not items:
        raise ValueError("At least one transformation id is required")

    result: list[str] = []
    for item in items:
        value = _text(item, "Transformation id")
        if value != value.strip():
            raise ValueError("Transformation ids must not have surrounding whitespace")
        if value in result:
            raise ValueError("Transformation ids must be unique")
        result.append(value)
    return tuple(result)


@dataclass(frozen=True, slots=True)
class DiagnosticReport:
    """Immutable, identity-bound summary of one monthly diagnostic input."""

    snapshot_id: str
    config_sha256: str
    transform_sha256: str
    date_start: pd.Timestamp | None
    date_end: pd.Timestamp | None
    total_rows: int
    usable_rows: int
    missing_rows: int
    missing_fraction: float
    transformation_ids: tuple[str, ...]
    stationarity_status: StationarityStatus
    stationarity_pvalue: float | None = None
    stationarity_statistic: float | None = None
    failure: str | None = None

    def __post_init__(self) -> None:
        _digest(self.snapshot_id, "snapshot_id")
        _digest(self.config_sha256, "config_sha256")
        _digest(self.transform_sha256, "transform_sha256")
        if (self.date_start is None) != (self.date_end is None):
            raise ValueError("Diagnostic date bounds must be both present or both absent")
        if self.date_start is not None and self.date_end is not None:
            if not isinstance(self.date_start, pd.Timestamp) or not isinstance(self.date_end, pd.Timestamp):
                raise TypeError("Diagnostic date bounds must be timestamps")
            if self.date_start > self.date_end:
                raise ValueError("Diagnostic date bounds must be ordered")
        for label, value in (
            ("total_rows", self.total_rows),
            ("usable_rows", self.usable_rows),
            ("missing_rows", self.missing_rows),
        ):
            if type(value) is not int or not isinstance(value, int) or value < 0:
                raise ValueError(f"{label} must be a nonnegative integer")
        if self.usable_rows + self.missing_rows != self.total_rows:
            raise ValueError("Diagnostic row counts must add up")
        if type(self.missing_fraction) is not float or not math.isfinite(self.missing_fraction):
            raise ValueError("missing_fraction must be a finite float")
        expected_fraction = self.missing_rows / self.total_rows if self.total_rows else 0.0
        if self.missing_fraction != expected_fraction:
            raise ValueError("missing_fraction does not match missing_rows")
        if type(self.transformation_ids) is not tuple:
            raise TypeError("transformation_ids must be an immutable tuple")
        _transformation_ids(self.transformation_ids, None)
        if self.stationarity_status not in _STATUSES:
            raise ValueError("Unknown stationarity status")
        for label, optional_value in (
            ("stationarity_pvalue", self.stationarity_pvalue),
            ("stationarity_statistic", self.stationarity_statistic),
        ):
            if optional_value is not None and (
                type(optional_value) is not float or not math.isfinite(optional_value)
            ):
                raise ValueError(f"{label} must be a finite float when present")
        if self.stationarity_pvalue is not None and not 0.0 <= self.stationarity_pvalue <= 1.0:
            raise ValueError("stationarity_pvalue must be between zero and one")
        if self.failure is not None:
            _text(self.failure, "failure")


def _base_report(
    snapshot_id: str,
    config_sha256: str,
    transform_sha256: str,
    dates: tuple[pd.Timestamp, ...],
    usable_rows: int,
    missing_rows: int,
    transformation_ids: tuple[str, ...],
    status: StationarityStatus,
    pvalue: float | None = None,
    statistic: float | None = None,
    failure: str | None = None,
) -> DiagnosticReport:
    total_rows = usable_rows + missing_rows
    return DiagnosticReport(
        snapshot_id=snapshot_id,
        config_sha256=config_sha256,
        transform_sha256=transform_sha256,
        date_start=dates[0] if dates else None,
        date_end=dates[-1] if dates else None,
        total_rows=total_rows,
        usable_rows=usable_rows,
        missing_rows=missing_rows,
        missing_fraction=missing_rows / total_rows if total_rows else 0.0,
        transformation_ids=transformation_ids,
        stationarity_status=status,
        stationarity_pvalue=pvalue,
        stationarity_statistic=statistic,
        failure=failure,
    )


def diagnose_monthly(
    frame: pd.DataFrame,
    snapshot_id: str,
    config_sha256: str,
    transform_sha256: str,
    transformation_ids: Sequence[str] | None = None,
    *,
    metadata: Mapping[str, object] | None = None,
    checker: Callable[[pd.Series[float]], float] | None = None,
    min_sample: int = 12,
    criterion: Callable[[float], bool] | None = None,
    pvalue_threshold: float | None = None,
) -> DiagnosticReport:
    """Summarize a selected monthly transformation and an optional check.

    The frame must contain one of ``period_end``/``date``/``month`` and one
    of ``value``/``y``.  Dates must be unique, midnight month ends.  Missing
    values are represented by null numeric values; an optional ``missing``
    column must agree with those nulls.  ``metadata`` may declare ids under
    ``transformation_ids`` or ``transformations`` (sequences), or under the
    singular ``transformation_id``/``transformation`` keys.

    A checker is called only for at least ``min_sample`` finite values.  Its
    finite p-value is recorded.  ``passed`` requires ``criterion`` or the
    declared inclusive ``pvalue_threshold``; a checker result alone never
    establishes stationarity.  Checker and criterion exceptions are converted
    into fixed failure text so external exception contents cannot enter the
    report.
    """
    if not isinstance(frame, pd.DataFrame):
        raise TypeError("frame must be a pandas DataFrame")
    snapshot = _digest(snapshot_id, "snapshot_id")
    config = _digest(config_sha256, "config_sha256")
    transform = _digest(transform_sha256, "transform_sha256")
    ids = _transformation_ids(transformation_ids, metadata)
    if type(min_sample) is not int or not isinstance(min_sample, int) or min_sample <= 0:
        raise ValueError("min_sample must be a positive integer")
    if checker is not None and not callable(checker):
        raise TypeError("checker must be callable")
    if criterion is not None and not callable(criterion):
        raise TypeError("criterion must be callable")
    if criterion is not None and pvalue_threshold is not None:
        raise ValueError("Provide criterion or pvalue_threshold, not both")
    threshold: float | None
    if pvalue_threshold is not None:
        if (isinstance(pvalue_threshold, bool) or not isinstance(pvalue_threshold, Real)
                or not math.isfinite(float(pvalue_threshold))
                or not 0.0 <= float(pvalue_threshold) <= 1.0):
            raise ValueError("pvalue_threshold must be a finite number between zero and one")
        threshold = float(pvalue_threshold)
    else:
        threshold = None

    date_column = _column(frame, _DATE_COLUMNS, "date")
    value_column = _column(frame, _VALUE_COLUMNS, "value")
    raw_dates = cast(list[object], frame[date_column].tolist())
    raw_values = cast(list[object], frame[value_column].tolist())
    raw_missing = (
        cast(list[object], frame["missing"].tolist()) if "missing" in frame.columns else None
    )
    rows: list[tuple[pd.Timestamp, float | None]] = []
    for position, (raw_date, raw_value) in enumerate(zip(raw_dates, raw_values, strict=True)):
        date = _timestamp(raw_date)
        value = _optional_float(raw_value)
        if raw_missing is not None:
            declared_missing = _missing_flag(raw_missing[position])
            if declared_missing != (value is None):
                raise ValueError("Monthly missing flags must agree with null values")
        rows.append((date, value))
    rows.sort(key=lambda row: row[0])
    dates = tuple(row[0] for row in rows)
    if len(set(dates)) != len(dates):
        raise ValueError("Monthly dates must be unique")
    usable_values = tuple(value for _, value in rows if value is not None)
    usable_rows = len(usable_values)
    missing_rows = len(rows) - usable_rows

    if checker is None:
        return _base_report(
            snapshot, config, transform, dates, usable_rows, missing_rows, ids,
            "unavailable", failure="stationarity checker unavailable",
        )
    if usable_rows < min_sample:
        return _base_report(
            snapshot, config, transform, dates, usable_rows, missing_rows, ids,
            "insufficient_sample", failure="finite sample is below min_sample",
        )

    sample = pd.Series(usable_values, dtype="float64")
    try:
        raw_pvalue = checker(sample.copy(deep=True))
    except Exception:
        return _base_report(
            snapshot, config, transform, dates, usable_rows, missing_rows, ids,
            "failed", failure="stationarity checker raised an exception",
        )
    if isinstance(raw_pvalue, bool) or not isinstance(raw_pvalue, Real):
        return _base_report(
            snapshot, config, transform, dates, usable_rows, missing_rows, ids,
            "failed", failure="stationarity checker returned an invalid result",
        )
    pvalue = float(raw_pvalue)
    if not math.isfinite(pvalue) or not 0.0 <= pvalue <= 1.0:
        return _base_report(
            snapshot, config, transform, dates, usable_rows, missing_rows, ids,
            "failed", failure="stationarity checker returned an invalid result",
        )
    if threshold is not None:
        passed = pvalue <= threshold
    elif criterion is None:
        return _base_report(
            snapshot, config, transform, dates, usable_rows, missing_rows, ids,
            "failed", pvalue=pvalue, failure="stationarity criterion was not declared",
        )
    else:
        try:
            decision = criterion(pvalue)
        except Exception:
            return _base_report(
                snapshot, config, transform, dates, usable_rows, missing_rows, ids,
                "failed", pvalue=pvalue, failure="stationarity criterion raised an exception",
            )
        if type(decision) is not bool or not isinstance(decision, bool):
            return _base_report(
                snapshot, config, transform, dates, usable_rows, missing_rows, ids,
                "failed", pvalue=pvalue, failure="stationarity criterion returned an invalid result",
            )
        passed = decision
    return _base_report(
        snapshot, config, transform, dates, usable_rows, missing_rows, ids,
        "passed" if passed else "failed", pvalue=pvalue,
        failure=None if passed else "stationarity criterion was not met",
    )
