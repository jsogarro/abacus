"""Task 4.2.4a: the CPI own-history AR head and the encoder skip path.

Option C writes one forecast as an explicit AR term plus a network residual:

    y_hat_t^(h) = a_h(x_AR,t) + g([h0_CPI,t || h2_CPI,t])

This module owns the Task 4.2.4a half of that expression — the feature builder
over an origin's own raw CPI history, the fold-local OLS initialisation, the
trainable linear head whose intercept is the layer bias (EX-04), the skip
concatenation and additive composition, and the parameter-group contract that
decays the AR weight at 0.1x the residual branch (EX-05). The MLP ``g``
(Task 4.2.5), the Core/Food/Energy head (Task 4.2.5a) and the production
training/loss/optimiser loop (Task 4.3.x) are later tasks, not built here.

UNITS AND COLUMN ORDER ARE FIXED
    Every inflation and volatility column is an annualised log percent,
    ``1200 * (log P_a - log P_b)``. Volatility is the sample SD (``ddof=1``) of
    the twelve most recent monthly log changes, with no ``sqrt(12)``
    rescaling. Fourier-2 terms are evaluated at the FORECAST ORIGIN's calendar
    month — never the anchor's — in the existing
    ``sin_1, cos_1, sin_2, cos_2`` order (PR-6.3, D-042). h = 12 carries
    ``c6`` and ``c12`` exactly as h = 6 does (A-4), not two copies of ``c12``.
    The intercept is the layer's bias, so it is never an input column.

THE ANCHOR IS THE LATEST ADMISSIBLE PUBLISHED REFERENCE MONTH (EX-02)
    With the frozen publication lag ``L_s`` the admissible cutoff is
    ``origin_month - L_s``; the anchor is the latest reference month at or
    before that cutoff whose level the caller's history actually carries. A
    late release therefore moves the anchor back rather than being assumed
    away, and a gap inside the required window is never healed by taking an
    older anchor or by reading a level from beyond the cutoff.

THE MODULE IS PURE
    It reads no file, cannot materialize and calls no network. Selecting the
    vintage-aware history stays the caller's job, and so does proving that the
    history is the one known at the origin (``last_known_at <= origin``); a
    numerical helper cannot infer that from values. A missing required month
    raises rather than becoming a filled value, a substituted zero
    contribution or a silently dropped origin (EX-03, EX-06).
"""
from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import date, datetime
import re
from types import MappingProxyType
from typing import NamedTuple, cast

import numpy as np
from numpy.typing import NDArray
import pandas as pd
import torch
from torch import Tensor, nn

from abacus_core.experiment_contracts import last_label_eligible_origin
from abacus_core.model.tensors import fourier2
from abacus_core.timing import FoldWindow

__all__ = (
    "AR_HORIZONS",
    "ANNUALISATION",
    "LEVELS_REQUIRED",
    "AR_WEIGHT_DECAY_SCALE",
    "N_SHORT_LAGS",
    "SD_WINDOW",
    "MIN_SHORT_LAGS",
    "MAX_SHORT_LAGS",
    "MIN_SD_WINDOW",
    "MAX_SD_WINDOW",
    "CPI_NODE",
    "FEATURE_NAMES_BY_HORIZON",
    "EXCLUSION_AFTER_LABEL_ELIGIBLE_ORIGIN",
    "EXCLUSION_INCOMPLETE_HISTORY",
    "EXCLUSION_LABEL_UNAVAILABLE",
    "EXCLUSION_LABEL_UNPUBLISHED",
    "EXCLUSION_NO_HISTORY",
    "ArSkipError",
    "ArFeatureVector",
    "ArFeatureMatrix",
    "ArOrigin",
    "ArExclusion",
    "ArDesignRow",
    "ArDesign",
    "ArFitReport",
    "ArParameterGroup",
    "ArHead",
    "ar_feature_names",
    "parse_ar_feature_names",
    "build_ar_features",
    "build_ar_matrix",
    "build_ar_design",
    "fit_ar_head",
    "cpi_position",
    "skip_concat",
    "skip_features",
    "compose_prediction",
    "ar_parameter_groups",
)

type DateLike = date | datetime | pd.Timestamp

#: The four pre-registered forecast horizons, on the 1/3/6/12 ladder.
AR_HORIZONS: tuple[int, ...] = (1, 3, 6, 12)
#: The annualisation factor that turns a monthly log change into an annual rate.
ANNUALISATION = 1200.0
#: c12 needs thirteen consecutive levels; sd12 needs the twelve changes they make.
#: Both tunable parameters below are bounded so this stays the longest window any
#: setting can require (DU-005).
LEVELS_REQUIRED = 13
#: Starting value for the AR weight-decay multiplier, eligible for tuning (DU-005).
AR_WEIGHT_DECAY_SCALE = 0.1
#: Starting value for the short-lag count, eligible for tuning (DU-005).
N_SHORT_LAGS = 3
#: Starting value for the volatility window in monthly changes, eligible for tuning
#: (DU-005). Bounded so required history never exceeds ``LEVELS_REQUIRED``.
SD_WINDOW = 12
#: DU-005's declared bounds, enforced by the argument checks below.
MIN_SHORT_LAGS, MAX_SHORT_LAGS = 1, 12
MIN_SD_WINDOW, MAX_SD_WINDOW = 2, 12
#: The frozen node order puts the target first (node_set.target = CPIAUCNS).
CPI_NODE = "CPIAUCNS"

_LONG_LAGS_BY_HORIZON: Mapping[int, tuple[int, ...]] = MappingProxyType({
    1: (12,),
    3: (3, 12),
    6: (6, 12),
    12: (6, 12),   # A-4: c6 plus c12, exactly as at h = 6
})
#: 1200 / k for each cumulative-change column, so every column is annualised.
_LONG_SCALES: Mapping[int, float] = MappingProxyType({3: 400.0, 6: 200.0, 12: 100.0})

EXCLUSION_NO_HISTORY = "no_history_for_origin"
EXCLUSION_INCOMPLETE_HISTORY = "incomplete_cpi_history"
EXCLUSION_LABEL_UNAVAILABLE = "label_unavailable"
EXCLUSION_LABEL_UNPUBLISHED = "label_published_after_fold_start"
EXCLUSION_AFTER_LABEL_ELIGIBLE_ORIGIN = "after_last_label_eligible_origin"


class ArSkipError(ValueError):
    """Raised when an AR feature row, design or skip tensor cannot be built."""


class _IncompleteArHistory(ArSkipError):
    """Required monthly observations are absent from an otherwise usable history."""


def _check_horizon(horizon: object) -> int:
    if type(horizon) is not int or horizon not in AR_HORIZONS:
        raise ArSkipError(f"horizon {horizon!r} is not one of {AR_HORIZONS}")
    return horizon


def _check_lag(lag_months: object) -> int:
    if type(lag_months) is not int or lag_months < 0:
        raise ArSkipError(f"lag_months {lag_months!r} must be a nonnegative integer")
    return lag_months


def _check_short_lags(n_short_lags: object) -> int:
    """DU-005's bound: at least one lag, at most twelve."""
    if type(n_short_lags) is not int or not MIN_SHORT_LAGS <= n_short_lags <= MAX_SHORT_LAGS:
        raise ArSkipError(
            f"n_short_lags {n_short_lags!r} must be an integer in "
            f"[{MIN_SHORT_LAGS}, {MAX_SHORT_LAGS}] (DU-005)"
        )
    return n_short_lags


def _check_sd_window(sd_window: object) -> int:
    """DU-005's bound: at least two changes, at most twelve."""
    if type(sd_window) is not int or not MIN_SD_WINDOW <= sd_window <= MAX_SD_WINDOW:
        raise ArSkipError(
            f"sd_window {sd_window!r} must be an integer in "
            f"[{MIN_SD_WINDOW}, {MAX_SD_WINDOW}] (DU-005)"
        )
    return sd_window


def _check_positive_scale(ar_decay_scale: object) -> float:
    if not isinstance(ar_decay_scale, (int, float)) or isinstance(ar_decay_scale, bool):
        raise ArSkipError(f"ar_decay_scale {ar_decay_scale!r} must be a number")
    scale = float(ar_decay_scale)
    if not np.isfinite(scale) or scale < 0.0:
        raise ArSkipError(f"ar_decay_scale {ar_decay_scale!r} must be finite and nonnegative")
    return scale


def _month_end(origin: DateLike) -> pd.Timestamp:
    stamp = pd.Timestamp(origin)
    if stamp.tzinfo is not None:
        stamp = stamp.tz_convert("UTC").tz_localize(None)
    return stamp


def ar_feature_names(
    horizon: int,
    *,
    n_short_lags: int = N_SHORT_LAGS,
    sd_window: int = SD_WINDOW,
) -> tuple[str, ...]:
    """The column order for one horizon (plan §2.1, A-4; the two tunable terms per DU-005).

    Short-lag names follow the count — ``d0`` … ``d{n-1}`` — and the volatility
    column is named for its window, ``sd{w}``. With the starting values this is
    exactly the order A-4 registers: ``d0, d1, d2``, the horizon's cumulative
    terms, ``sd12``, then Fourier-2.
    """
    steps = _check_horizon(horizon)
    lags = _check_short_lags(n_short_lags)
    window = _check_sd_window(sd_window)
    long_terms = tuple(f"c{lag}" for lag in _LONG_LAGS_BY_HORIZON[steps])
    short_terms = tuple(f"d{index}" for index in range(lags))
    return (*short_terms, *long_terms, f"sd{window}", "sin_1", "cos_1", "sin_2", "cos_2")


FEATURE_NAMES_BY_HORIZON: Mapping[int, tuple[str, ...]] = MappingProxyType(
    {horizon: ar_feature_names(horizon) for horizon in AR_HORIZONS}
)
"""The documented default column order per horizon, at the starting values.

Not the only admissible order any more (DU-005): the short-lag count and the
volatility window move, so every object that carries feature names is validated
by parsing the names against the horizon's registered terms rather than by
comparing with this map. With the starting values the two agree exactly.
"""

_SHORT_RE = re.compile(r"d(\d+)\Z")
_SD_RE = re.compile(r"sd(\d+)\Z")
_CALENDAR_TERMS = ("sin_1", "cos_1", "sin_2", "cos_2")


def parse_ar_feature_names(names: Sequence[str], horizon: int) -> tuple[int, int]:
    """``(n_short_lags, sd_window)`` for a names tuple, or raise.

    Accepts exactly the orders :func:`ar_feature_names` can produce for this
    horizon: contiguous short lags from ``d0``, the horizon's registered
    cumulative terms in their registered order, one ``sd{w}`` with ``w`` inside
    DU-005's bounds, then the four Fourier terms. A tuple that is not such an
    order — including one produced for another horizon — is refused.
    """
    steps = _check_horizon(horizon)
    order = tuple(names)
    expected_tail = _LONG_LAGS_BY_HORIZON[steps]
    if len(order) < len(_CALENDAR_TERMS) + 1 + len(expected_tail) + MIN_SHORT_LAGS:
        raise ArSkipError(f"horizon {steps}: {order} is too short to be a feature order")
    if order[-len(_CALENDAR_TERMS):] != _CALENDAR_TERMS:
        raise ArSkipError(f"horizon {steps}: {order} must end with the four calendar terms")
    window_match = _SD_RE.match(order[-len(_CALENDAR_TERMS) - 1])
    if window_match is None:
        raise ArSkipError(f"horizon {steps}: {order} must carry one volatility column before the calendar terms")
    window = _check_sd_window(int(window_match.group(1)))
    middle = order[-len(_CALENDAR_TERMS) - 1 - len(expected_tail):-len(_CALENDAR_TERMS) - 1]
    if middle != tuple(f"c{lag}" for lag in expected_tail):
        raise ArSkipError(
            f"horizon {steps}: {order} must carry the registered cumulative terms "
            f"{tuple(f'c{lag}' for lag in expected_tail)} in that order, not {middle}"
        )
    short = order[:len(order) - len(_CALENDAR_TERMS) - 1 - len(expected_tail)]
    parsed = tuple(_SHORT_RE.match(name) for name in short)
    if any(match is None for match in parsed) or [
        int(match.group(1)) for match in parsed if match is not None
    ] != list(range(len(short))):
        raise ArSkipError(
            f"horizon {steps}: {order} must start with contiguous short lags d0..d{{n-1}}"
        )
    return _check_short_lags(len(short)), window


def _checked_history(history: pd.Series[float]) -> pd.Series[float]:
    """Validate the monthly level history: monthly, ordered, unique, finite."""
    if not isinstance(history, pd.Series):
        raise ArSkipError("history must be a pandas Series of raw monthly levels")
    index = history.index
    if not isinstance(index, pd.PeriodIndex) or index.freqstr != "M":
        raise ArSkipError("history index must be a monthly PeriodIndex")
    if len(index) == 0:
        raise ArSkipError("history has no months")
    if index.has_duplicates:
        raise ArSkipError("history index must be unique")
    if not index.is_monotonic_increasing:
        raise ArSkipError("history index must be ordered oldest first")
    if bool(np.isinf(history.to_numpy(dtype=np.float64)).any()):
        raise ArSkipError("history carries an infinite level")
    return history


@dataclass(frozen=True)
class ArFeatureVector:
    """One origin's AR row, with the anchor and the levels it was built from."""

    origin: pd.Timestamp
    horizon: int
    cutoff: pd.Period
    anchor: pd.Period
    months: tuple[pd.Period, ...]
    names: tuple[str, ...]
    values: NDArray[np.float64]

    def __post_init__(self) -> None:
        if len(self.months) != LEVELS_REQUIRED:
            raise ArSkipError(f"a row must name {LEVELS_REQUIRED} reference months")
        parse_ar_feature_names(self.names, self.horizon)   # validate the order, store nothing
        if self.values.shape != (len(self.names),):
            raise ArSkipError(f"values has shape {self.values.shape}, expected {(len(self.names),)}")
        if not bool(np.isfinite(self.values).all()):
            raise ArSkipError("feature values must be finite")


def build_ar_features(
    history: pd.Series[float],
    *,
    origin: DateLike,
    horizon: int,
    lag_months: int,
    n_short_lags: int = N_SHORT_LAGS,
    sd_window: int = SD_WINDOW,
) -> ArFeatureVector:
    """One AR row from ``history``, the raw levels already known at ``origin``.

    ``history`` is a Series of positive raw CPI levels on a monthly, ordered,
    unique PeriodIndex. Only reference months at or before
    ``origin_month - lag_months`` are read, so a history that also carries
    later months cannot leak one into the row. The thirteen levels ending at
    the latest admissible published month must all be present and positive;
    otherwise this raises, naming the origin and the missing months.

    ``n_short_lags`` and ``sd_window`` are the two tunable terms (DU-005). Their
    starting values, three and twelve, reproduce the registered order exactly;
    both are bounded so the required window never exceeds the thirteen levels
    ``c12`` already needs, so the complete-history training set does not change
    with them.
    """
    steps = _check_horizon(horizon)
    lag = _check_lag(lag_months)
    lags = _check_short_lags(n_short_lags)
    window = _check_sd_window(sd_window)
    asof = _month_end(origin)
    checked = _checked_history(history)
    index = pd.PeriodIndex(checked.index)
    levels_by_month = checked.to_numpy(dtype=np.float64)

    cutoff = asof.to_period("M") - lag
    admissible = index[~np.isnan(levels_by_month) & (index <= cutoff)]
    if len(admissible) == 0:
        raise _IncompleteArHistory(
            f"origin {asof.date()}: no admissible published reference month at or before {cutoff}"
        )
    anchor = admissible[-1]
    months = tuple(pd.period_range(anchor - (LEVELS_REQUIRED - 1), anchor, freq="M"))
    levels = checked.reindex(pd.PeriodIndex(months, freq="M")).to_numpy(dtype=np.float64)
    missing = [str(month) for month, value in zip(months, levels.tolist()) if pd.isna(value)]
    if missing:
        raise _IncompleteArHistory(
            f"origin {asof.date()}: required CPI history for anchor {anchor} is missing {missing}"
        )
    if not bool(np.isfinite(levels).all()) or bool((levels <= 0.0).any()):
        raise ArSkipError(
            f"origin {asof.date()}: the {LEVELS_REQUIRED} required levels at anchor {anchor} "
            "must be finite and positive"
        )

    log_levels = np.log(levels)
    changes = ANNUALISATION * np.diff(log_levels)          # twelve monthly log changes available
    latest = float(log_levels[-1])
    calendar = fourier2(pd.PeriodIndex([asof.to_period("M")], freq="M"))[0]
    row = np.concatenate([
        np.array([changes[-1 - offset] for offset in range(lags)], dtype=np.float64),
        np.array([_LONG_SCALES[lag_] * (latest - float(log_levels[-1 - lag_]))
                  for lag_ in _LONG_LAGS_BY_HORIZON[steps]], dtype=np.float64),
        np.array([float(changes[-window:].std(ddof=1))], dtype=np.float64),
        calendar,
    ])
    names = ar_feature_names(steps, n_short_lags=lags, sd_window=window)
    if row.shape != (len(names),):
        raise ArSkipError(f"built {row.shape[0]} columns for horizon {steps}, expected {len(names)}")
    return ArFeatureVector(
        origin=asof,
        horizon=steps,
        cutoff=cutoff,
        anchor=anchor,
        months=months,
        names=names,
        values=row,
    )


@dataclass(frozen=True)
class ArOrigin:
    """One forecast origin: its grid position, its month end and its own CPI history."""

    position: int
    origin: pd.Timestamp
    history: pd.Series[float]

    def __post_init__(self) -> None:
        if type(self.position) is not int or self.position < 0:
            raise ArSkipError(f"position {self.position!r} must be a nonnegative integer")
        if not isinstance(self.history, pd.Series):
            raise ArSkipError("history must be a pandas Series of raw monthly levels")


@dataclass(frozen=True)
class ArFeatureMatrix:
    """Several origins' AR rows, in the order given, with their anchors."""

    horizon: int
    names: tuple[str, ...]
    positions: tuple[int, ...]
    origins: tuple[pd.Timestamp, ...]
    anchors: tuple[pd.Period, ...]
    values: NDArray[np.float64]

    def __post_init__(self) -> None:
        count = len(self.positions)
        if not (len(self.origins) == len(self.anchors) == count):
            raise ArSkipError("positions, origins and anchors must have one entry per row")
        if self.values.shape != (count, len(self.names)):
            raise ArSkipError(f"values has shape {self.values.shape}, expected {(count, len(self.names))}")
        if not bool(np.isfinite(self.values).all()):
            raise ArSkipError("feature values must be finite")


def build_ar_matrix(
    origins: Sequence[ArOrigin],
    *,
    horizon: int,
    lag_months: int,
    n_short_lags: int = N_SHORT_LAGS,
    sd_window: int = SD_WINDOW,
) -> ArFeatureMatrix:
    """The forecast-facing matrix: every requested origin, or an error.

    Unlike the fit interface this has no exclusion path. The fold's test
    origins are the ones a forecast cannot replace, so an incomplete window
    raises (EX-03) instead of producing a short row, a zero AR contribution or
    a silently smaller evaluation set.
    """
    steps = _check_horizon(horizon)
    lags = _check_short_lags(n_short_lags)
    window = _check_sd_window(sd_window)
    names = ar_feature_names(steps, n_short_lags=lags, sd_window=window)
    rows: list[NDArray[np.float64]] = []
    positions: list[int] = []
    stamps: list[pd.Timestamp] = []
    anchors: list[pd.Period] = []
    for entry in origins:
        vector = build_ar_features(
            entry.history, origin=entry.origin, horizon=steps, lag_months=lag_months,
            n_short_lags=lags, sd_window=window,
        )
        positions.append(entry.position)
        stamps.append(vector.origin)
        anchors.append(vector.anchor)
        rows.append(vector.values)
    stacked = np.vstack(rows) if rows else np.empty((0, len(names)), dtype=np.float64)
    return ArFeatureMatrix(
        horizon=steps,
        names=names,
        positions=tuple(positions),
        origins=tuple(stamps),
        anchors=tuple(anchors),
        values=stacked.astype(np.float64, copy=False),
    )


@dataclass(frozen=True)
class ArExclusion:
    """One training origin the AR fit may not use, and why."""

    position: int
    month: pd.Period
    reason: str
    detail: str = ""


@dataclass(frozen=True)
class ArDesignRow:
    """One eligible training origin: its features, its label and its own anchor."""

    position: int
    origin: pd.Timestamp
    anchor: pd.Period
    features: NDArray[np.float64]
    label: float


@dataclass(frozen=True)
class ArDesign:
    """A fold's AR design: eligible rows in origin order, plus every exclusion."""

    horizon: int
    names: tuple[str, ...]
    rows: tuple[ArDesignRow, ...]
    exclusions: tuple[ArExclusion, ...]
    lag_months: int

    @property
    def positions(self) -> tuple[int, ...]:
        return tuple(row.position for row in self.rows)

    @property
    def matrix(self) -> NDArray[np.float64]:
        """``[rows, features]``, in the order of :attr:`rows`."""
        if not self.rows:
            return np.empty((0, len(self.names)), dtype=np.float64)
        return np.vstack([row.features for row in self.rows])

    @property
    def labels(self) -> NDArray[np.float64]:
        """``[rows]`` labels, aligned with :attr:`matrix`."""
        return np.array([row.label for row in self.rows], dtype=np.float64)

    def exclusion_reasons(self) -> dict[str, int]:
        """Exclusion counts by reason, for the audit printout."""
        counts: dict[str, int] = {}
        for exclusion in self.exclusions:
            counts[exclusion.reason] = counts.get(exclusion.reason, 0) + 1
        return counts

    def summary(self) -> str:
        """One line naming the fit rows and every exclusion reason."""
        reasons = ", ".join(f"{reason}={value}" for reason, value in sorted(self.exclusion_reasons().items()))
        total = len(self.rows) + len(self.exclusions)
        return (f"AR design h={self.horizon}: rows={len(self.rows)} of {total} training positions; "
                f"excluded: {reasons or 'none'}")


def build_ar_design(
    histories: Mapping[int, pd.Series[float]],
    *,
    fold: FoldWindow,
    horizon: int,
    labels: Sequence[float],
    label_known_at: Sequence[pd.Timestamp],
    lag_months: int,
    n_short_lags: int = N_SHORT_LAGS,
    sd_window: int = SD_WINDOW,
) -> ArDesign:
    """The fold-local fit rows: complete history, eligible origin, published label.

    Rows are the fold's training positions that are also at or before
    ``last_label_eligible_origin`` (one purge, never two), intersect the
    origins whose own CPI history yields a complete window, whose label is
    finite, and whose label was published no later than the fold's first test
    origin. Every dropped position is reported with its reason. Test, purge
    and embargo positions are never read, and the fold itself is not modified.

    Each row is built from that origin's own history, so a training row sees
    exactly what a test row at the same origin would see.
    """
    steps = _check_horizon(horizon)
    lags = _check_short_lags(n_short_lags)
    window = _check_sd_window(sd_window)
    lag = _check_lag(lag_months)
    months = pd.PeriodIndex(fold.month_ends, freq="M")
    if len(labels) != len(months) or len(label_known_at) != len(months):
        raise ArSkipError("labels and label_known_at must have one entry per month end")

    forbidden = set(fold.purge_positions) | set(fold.embargo_positions) | set(fold.test_positions)
    overlap = sorted(set(fold.train_positions) & forbidden)
    if overlap:
        raise ArSkipError(
            f"fold {fold.fold_id}: training positions overlap the gap or test block: {overlap}"
        )

    last_eligible = last_label_eligible_origin(fold, steps)
    rows: list[ArDesignRow] = []
    exclusions: list[ArExclusion] = []
    for position in fold.train_positions:
        month = months[position]
        if fold.month_ends[position] > last_eligible:
            exclusions.append(ArExclusion(
                position, month, EXCLUSION_AFTER_LABEL_ELIGIBLE_ORIGIN, f"after {last_eligible.date()}",
            ))
            continue
        history = histories.get(position)
        if history is None:
            exclusions.append(ArExclusion(position, month, EXCLUSION_NO_HISTORY))
            continue
        try:
            vector = build_ar_features(
                history, origin=fold.month_ends[position], horizon=steps, lag_months=lag_months,
                n_short_lags=lags, sd_window=window,
            )
        except ArSkipError as error:
            exclusions.append(ArExclusion(position, month, EXCLUSION_INCOMPLETE_HISTORY, str(error)))
            continue
        label = float(labels[position])
        if not np.isfinite(label):
            exclusions.append(ArExclusion(position, month, EXCLUSION_LABEL_UNAVAILABLE))
            continue
        known_at = pd.Timestamp(label_known_at[position])
        if pd.isna(known_at):
            # NaT fails closed: `NaT > fold.test_start` is False, so without this the row
            # would enter the fit with no evidence its label was out before the fold.
            exclusions.append(ArExclusion(
                position, month, EXCLUSION_LABEL_UNAVAILABLE,
                "label has no publication date",
            ))
            continue
        if known_at > fold.test_start:
            exclusions.append(ArExclusion(
                position, month, EXCLUSION_LABEL_UNPUBLISHED,
                f"label known {known_at.date()}, fold starts {fold.test_start.date()}",
            ))
            continue
        rows.append(ArDesignRow(position, vector.origin, vector.anchor, vector.values, label))

    return ArDesign(
        horizon=steps,
        names=ar_feature_names(steps, n_short_lags=lags, sd_window=window),
        rows=tuple(rows),
        exclusions=tuple(exclusions),
        lag_months=lag,
    )


@dataclass(frozen=True)
class ArFitReport:
    """What the OLS initialisation saw and produced, for the execution log."""

    horizon: int
    names: tuple[str, ...]
    positions: tuple[int, ...]
    origins: tuple[pd.Timestamp, ...]
    n_rows: int
    n_parameters: int
    rank: int
    intercept: float
    coefficients: tuple[float, ...]
    residual_sum_of_squares: float

    @property
    def rank_deficient(self) -> bool:
        """True when the least-squares solution is the minimum-norm one."""
        return self.rank < self.n_parameters

    def summary(self) -> str:
        """One line for the notebook and the execution log."""
        span = f"{self.origins[0].date()}..{self.origins[-1].date()}" if self.origins else "none"
        return (
            f"AR fit h={self.horizon}: rows={self.n_rows} columns={len(self.names)} "
            f"parameters={self.n_parameters} rank={self.rank}"
            f"{' (rank deficient, minimum-norm solution)' if self.rank_deficient else ''} "
            f"origins={span} intercept={self.intercept:.6f} rss={self.residual_sum_of_squares:.6f}"
        )


class ArHead(nn.Module):
    """The trainable linear AR head: one weight per column plus an intercept bias.

    Initialisation is :func:`fit_ar_head` (unregularised least squares in
    float64). The copied parameters keep ``requires_grad=True`` so the fold can
    train them, and a head for a new fold is built from that fold's design
    rather than reusing the previous fold's coefficients. One CPI label per
    origin (D-049): the output is ``[B]``, not ``[B, targets]``.
    """

    def __init__(
        self,
        horizon: int,
        *,
        n_short_lags: int = N_SHORT_LAGS,
        sd_window: int = SD_WINDOW,
    ) -> None:
        super().__init__()
        steps = _check_horizon(horizon)
        lags = _check_short_lags(n_short_lags)
        window = _check_sd_window(sd_window)
        names = ar_feature_names(steps, n_short_lags=lags, sd_window=window)
        self.horizon = steps
        self.n_short_lags = lags
        self.sd_window = window
        self.names = names
        self.linear = nn.Linear(len(names), 1)      # width follows the feature names
        self.reset_parameters()

    @property
    def weight(self) -> nn.Parameter:
        """The AR weight as the optimiser parameter it is."""
        return cast(nn.Parameter, self.linear.weight)

    @property
    def bias(self) -> nn.Parameter:
        """The AR intercept as the optimiser parameter it is."""
        return self.linear.bias

    def reset_parameters(self) -> None:
        """Zero weights and bias, so an unfit head predicts exactly zero."""
        nn.init.zeros_(self.linear.weight)
        nn.init.zeros_(self.linear.bias)

    def forward(self, features: Tensor) -> Tensor:
        """``[B, columns]`` features to ``[B]`` predictions."""
        if not isinstance(features, Tensor):
            raise ArSkipError("features must be a torch tensor")
        if features.dim() != 2:
            raise ArSkipError("features must have shape [batch, columns]")
        if features.shape[1] != len(self.names):
            raise ArSkipError(
                f"horizon {self.horizon} takes {len(self.names)} columns in the order "
                f"{self.names}, but the batch has {features.shape[1]}"
            )
        if not features.dtype.is_floating_point:
            raise ArSkipError(f"features must be a floating point tensor, not {features.dtype}")
        prediction: Tensor = self.linear(features)
        return prediction.squeeze(-1)


def fit_ar_head(
    design: ArDesign, *, device: torch.device | str | None = None
) -> tuple[ArHead, ArFitReport]:
    """Initialise the head on ``design`` with unregularised least squares.

    The design is augmented with an explicit intercept column and solved in
    float64 with ``numpy.linalg.lstsq(..., rcond=None)``; a rank-deficient
    design takes NumPy's documented minimum-norm solution and is reported as
    rank deficient rather than quietly regularised. No usable row, a
    non-finite input or a non-finite fitted value raises instead of returning
    a head.
    """
    steps = _check_horizon(design.horizon)
    lags, window = parse_ar_feature_names(design.names, steps)
    matrix = design.matrix
    labels = design.labels
    if matrix.shape[0] == 0:
        raise ArSkipError(f"horizon {steps}: no usable training row to fit the AR head")
    if matrix.shape[1] != len(design.names):
        # A hand-built design can carry the right names and the wrong row width; the copy
        # below would then broadcast one coefficient across every weight without error.
        raise ArSkipError(
            f"horizon {steps}: design has {matrix.shape[1]} feature(s) per row but "
            f"{len(design.names)} column names {design.names}"
        )
    if not bool(np.isfinite(matrix).all()):
        raise ArSkipError("design has a non-finite feature")
    if not bool(np.isfinite(labels).all()):
        raise ArSkipError("design has a non-finite label")

    augmented = np.column_stack([np.ones(matrix.shape[0], dtype=np.float64), matrix])
    solution, _residuals, rank, _singular = np.linalg.lstsq(augmented, labels, rcond=None)
    if not bool(np.isfinite(solution).all()):
        raise ArSkipError("the least-squares solution is not finite")
    fitted = augmented @ solution
    if not bool(np.isfinite(fitted).all()):
        raise ArSkipError("the least-squares fitted values are not finite")

    head = ArHead(steps, n_short_lags=lags, sd_window=window)
    if device is not None:
        head = head.to(device)
    target = head.linear.weight
    with torch.no_grad():
        head.linear.weight.copy_(
            torch.from_numpy(np.ascontiguousarray(solution[1:]))
            .reshape(1, -1)
            .to(dtype=target.dtype, device=target.device)
        )
        head.linear.bias.copy_(
            torch.tensor([float(solution[0])], dtype=target.dtype, device=target.device)
        )
    if not head.linear.weight.requires_grad or not head.linear.bias.requires_grad:
        raise ArSkipError("the copied AR parameters must stay trainable")

    return head, ArFitReport(
        horizon=steps,
        names=design.names,
        positions=design.positions,
        origins=tuple(row.origin for row in design.rows),
        n_rows=matrix.shape[0],
        n_parameters=matrix.shape[1] + 1,
        rank=int(rank),
        intercept=float(solution[0]),
        coefficients=tuple(float(value) for value in solution[1:]),
        residual_sum_of_squares=float(((fitted - labels) ** 2).sum()),
    )


def cpi_position(node_ids: Sequence[str], cpi_node: str = CPI_NODE) -> int:
    """The CPI node's position in the frozen node order."""
    nodes = tuple(node_ids)
    if not nodes:
        raise ArSkipError("node_ids must be nonempty")
    if len(set(nodes)) != len(nodes):
        raise ArSkipError("node_ids must be unique")
    if cpi_node not in nodes:
        raise ArSkipError(f"node_ids does not contain the CPI node {cpi_node!r}")
    return nodes.index(cpi_node)


def skip_concat(h0: Tensor, h2: Tensor, origin: int | None = None) -> Tensor:
    """``[h0_j || h2_j]`` for every node j, from two ``[B, T, N, H]`` encoder outputs.

    This is the one concatenation: ``STGNN`` consumes the origin step for its shared
    g (D-061) and :func:`skip_features` slices the CPI node out of it (D-059). ``h0``
    comes first, and neither input is detached, pooled across nodes or dropped from
    the graph. Returns ``[B, T, N, 2H]``, or ``[B, N, 2H]`` with ``origin`` set.
    """
    for name, tensor in (("h0", h0), ("h2", h2)):
        if not isinstance(tensor, Tensor):
            raise ArSkipError(f"{name} must be a torch tensor")
        if tensor.dim() != 4:
            raise ArSkipError(f"{name} must have shape [batch, time, nodes, hidden]")
    if tuple(h0.shape) != tuple(h2.shape):
        raise ArSkipError(f"h0 {tuple(h0.shape)} and h2 {tuple(h2.shape)} must have the same shape")
    if h0.device != h2.device:
        raise ArSkipError(f"h0 is on {h0.device} and h2 on {h2.device}")
    if h0.dtype != h2.dtype:
        raise ArSkipError(f"h0 is {h0.dtype} and h2 is {h2.dtype}")
    if origin is None:
        return torch.cat([h0, h2], dim=-1)
    if type(origin) is not int or not 0 <= origin < h0.shape[1]:
        raise ArSkipError(f"origin {origin!r} is outside the {h0.shape[1]} time steps")
    return torch.cat([h0[:, origin], h2[:, origin]], dim=-1)


def skip_features(
    h0: Tensor,
    h2: Tensor,
    *,
    node_ids: Sequence[str],
    origin: int | None = None,
    cpi_node: str = CPI_NODE,
) -> Tensor:
    """``[h0_CPI || h2_CPI]``, the CPI slice of :func:`skip_concat`.

    With ``origin`` set, only that step is returned as ``[B, 2H]`` — the forecast
    the AR term is added to reads the origin step.
    """
    nodes = tuple(node_ids)
    index = cpi_position(nodes, cpi_node)
    joined = skip_concat(h0, h2, origin)
    if joined.shape[-2] != len(nodes):
        raise ArSkipError(f"the skip has {joined.shape[-2]} nodes, but {len(nodes)} were named")
    return joined[..., index, :]


def compose_prediction(residual: Tensor, ar: Tensor) -> Tensor:
    """``residual + ar``, refusing any pair whose shapes could broadcast.

    Both sides must be ``[B]`` and identical in shape, dtype and device, so
    ``[B] + [B, 1]`` cannot quietly become a ``[B, B]`` outer sum. A zero
    residual therefore reproduces the AR prediction exactly.
    """
    for name, tensor in (("residual", residual), ("ar", ar)):
        if not isinstance(tensor, Tensor):
            raise ArSkipError(f"{name} must be a torch tensor")
        if tensor.dim() != 1:
            raise ArSkipError(f"{name} must have shape [batch], not {tuple(tensor.shape)}")
    if tuple(residual.shape) != tuple(ar.shape):
        raise ArSkipError(f"residual {tuple(residual.shape)} and ar {tuple(ar.shape)} must match exactly")
    if residual.device != ar.device:
        raise ArSkipError(f"residual is on {residual.device} and ar on {ar.device}")
    if residual.dtype != ar.dtype:
        raise ArSkipError(f"residual is {residual.dtype} and ar is {ar.dtype}")
    return residual + ar


class ArParameterGroup(NamedTuple):
    """One optimiser group: a name, its parameters and its weight decay."""

    name: str
    parameters: tuple[nn.Parameter, ...]
    weight_decay: float

    def as_kwargs(self) -> dict[str, object]:
        """The ``{"params": ..., "weight_decay": ...}`` dict an optimiser takes."""
        return {"params": list(self.parameters), "weight_decay": self.weight_decay}


def ar_parameter_groups(
    ar_head: ArHead,
    residual_parameters: Iterable[nn.Parameter] = (),
    *,
    residual_weight_decay: float,
    ar_decay_scale: float = AR_WEIGHT_DECAY_SCALE,
) -> tuple[ArParameterGroup, ...]:
    """Decay the AR weight at ``ar_decay_scale * residual_weight_decay``, the AR bias at 0.

    ``ar_decay_scale`` defaults to the documented starting value, ``0.1``, which
    is eligible for tuning on the development sample (DU-005, and included only
    if the Phase 6a plan says so); the intercept is exempt from weight decay by
    the standard ridge convention, so penalising it cannot pull the forecast
    level toward zero against the OLS initialisation. The residual (and every
    other supplied) parameter keeps the explicitly passed decay. Every trainable
    parameter appears exactly once: a parameter supplied twice, or supplied
    alongside the AR head, raises rather than being decayed twice or silently
    dropped. No optimiser, learning rate or schedule is chosen here — Task 4.3.x
    owns those, and ``residual_weight_decay = 0`` is a valid input.
    """
    decay = float(residual_weight_decay)
    if not np.isfinite(decay) or decay < 0.0:
        raise ArSkipError(
            f"residual_weight_decay {residual_weight_decay!r} must be finite and nonnegative"
        )
    scale = _check_positive_scale(ar_decay_scale)

    seen: dict[int, str] = {id(ar_head.weight): "ar_head", id(ar_head.bias): "ar_head"}
    residual: list[nn.Parameter] = []
    for parameter in residual_parameters:
        if not isinstance(parameter, nn.Parameter):
            raise ArSkipError("residual_parameters must contain nn.Parameter instances")
        if not parameter.requires_grad:
            raise ArSkipError("only trainable parameters belong in a parameter group")
        if id(parameter) in seen:
            raise ArSkipError(
                "parameter appears in both the AR head and another group; "
                "every trainable parameter must appear exactly once"
            )
        seen[id(parameter)] = "residual"
        residual.append(parameter)

    return (
        ArParameterGroup("ar_weight", (ar_head.weight,), scale * decay),
        ArParameterGroup("ar_bias", (ar_head.bias,), 0.0),
        ArParameterGroup("residual", tuple(residual), decay),
    )
