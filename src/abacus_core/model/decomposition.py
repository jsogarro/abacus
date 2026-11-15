"""Task 4.2.5a: the CPI decomposition head, as Food and Energy spreads on Core.

Option C's linear part is the AR head plus this one. Together they are the
whole explicit term in

    y_hat_t^(h) = a_h(x_AR,t) + d_h(x_spread,t) + g([h0_CPI,t || h2_CPI,t])

This module owns the Task 4.2.5a half: the two spread columns, the joint OLS
initialisation of both linear heads, and the trainable head that carries the
spread weights, plus the per-fold wiring: :func:`fit_fold_heads` and
:func:`build_joint_test_rows`. The AR columns, their feature builder and their
head come from ``model.ar_skip`` unchanged. The skip concatenation lives in
``model.ar_skip`` and the optimizer groups in ``model.training``.

TWO COLUMNS, NOT THREE (DU-006)
    The literal three-component design is near-collinear with the AR head's
    own headline term, because headline is approximately a blend of Core, Food
    and Energy. The registered reparameterisation drops the redundancy: the
    columns are Energy minus Core and Food minus Core over the same window the
    matching AR term already uses. The three recombination weights stay
    recoverable, and :func:`recombination_diagnostic` reports them.

UNITS AND COLUMN ORDER ARE FIXED
    A spread column is a difference of two annualised log percents over the
    same window, ``(1200 / W) * (log P_a - log P_b)`` each, so it is in the AR
    head's units. ``W`` is h at every horizon, 1, 3, 6 and 12, matching ``d0``,
    ``c3``, ``c6`` and ``c12``, each the cumulative h-month term the AR head
    already carries. Order is Energy first, then Food. There is no volatility
    term, so a spread row needs ``W + 1`` levels: thirteen at h = 12, the same
    reach as the AR head's own ``c12``.

THE INTERCEPT BELONGS TO THE AR HEAD (D-061, the linear-head seam)
    :class:`DecompHead` has no bias. One intercept is fitted, in the joint
    least squares, and copied into ``ArHead.bias``. ``model.training``
    classifies a parameter as a bias by its name, so a head with no ``bias``
    parameter lands wholly in the decaying linear-head group, which is correct.

THE ANCHOR IS COMMON TO THE THREE COMPONENTS (EX-02, D-055, the AR anchor rule)
    With the publication lag ``L_s`` the admissible cutoff is
    ``origin_month - L_s``; the anchor is the latest reference month at or
    before that cutoff carried by all three component histories. A late
    release in one component therefore moves the anchor back for all three
    rather than mixing months across a spread. :func:`build_joint_design`
    additionally requires the anchor to equal the AR row's own anchor, so the
    two halves of a design row always describe the same months.

THE MODULE IS PURE
    It reads no file, cannot materialize and calls no network. Selecting the
    vintage-aware history is the caller's job, including DU-001's
    oldest-vintage proxy for origins before a component's first vintage, and
    so is proving that the history is the one known at the origin. A missing
    required month raises, or becomes a logged exclusion on the fit path, and
    never a filled value (EX-03, EX-06).
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date, datetime
import re
from types import MappingProxyType
from typing import cast

import numpy as np
from numpy.typing import NDArray
import pandas as pd
import torch
from torch import Tensor, nn

from abacus_core.model.ar_skip import (
    ANNUALISATION, AR_HORIZONS, EXCLUSION_INCOMPLETE_HISTORY, ArDesign, ArHead,
    _IncompleteArHistory, build_ar_features, parse_ar_feature_names,
)
from abacus_core.model.loss import TargetScale, fit_target_scale
from abacus_core.timing import FoldWindow

__all__ = (
    "CORE_NODE",
    "FOOD_NODE",
    "ENERGY_NODE",
    "COMPONENT_NODES",
    "SPREAD_WINDOW_BY_HORIZON",
    "MATCHING_AR_TERM_BY_HORIZON",
    "SPREAD_NAMES_BY_HORIZON",
    "EXCLUSION_NO_COMPONENT_HISTORY",
    "EXCLUSION_INCOMPLETE_COMPONENT_HISTORY",
    "EXCLUSION_ANCHOR_MISMATCH",
    "DecompositionError",
    "SpreadFeatureVector",
    "SpreadOrigin",
    "SpreadFeatureMatrix",
    "SpreadExclusion",
    "JointDesignRow",
    "JointDesign",
    "JointFitReport",
    "JointTestRows",
    "RecombinationDiagnostic",
    "DecompHead",
    "spread_window",
    "spread_feature_names",
    "parse_spread_feature_names",
    "levels_required",
    "matching_ar_term",
    "build_spread_features",
    "build_spread_matrix",
    "build_joint_design",
    "build_joint_test_rows",
    "fit_joint_heads",
    "fit_fold_heads",
    "linear_terms",
    "recombination_diagnostic",
)

type DateLike = date | datetime | pd.Timestamp

#: Core, Food and Energy. Route A inputs (A-4), never candidate nodes and never
#: fractionally differenced (PR-5.5).
CORE_NODE = "CPILFENS"
FOOD_NODE = "CPIUFDNS"
ENERGY_NODE = "CPIENGNS"
#: The order a caller's history mapping is read in, and the diagnostic's column order.
COMPONENT_NODES: tuple[str, str, str] = (CORE_NODE, FOOD_NODE, ENERGY_NODE)

#: The trailing window per horizon, chosen to match a term the AR head carries.
SPREAD_WINDOW_BY_HORIZON: Mapping[int, int] = MappingProxyType({1: 1, 3: 3, 6: 6, 12: 12})
#: The AR column each horizon's window matches. At h = 1 that is the short lag
#: ``d0``; there is no ``c1`` column in the AR head.
MATCHING_AR_TERM_BY_HORIZON: Mapping[int, str] = MappingProxyType(
    {1: "d0", 3: "c3", 6: "c6", 12: "c12"}
)

EXCLUSION_NO_COMPONENT_HISTORY = "no_component_history_for_origin"
EXCLUSION_INCOMPLETE_COMPONENT_HISTORY = "incomplete_component_history"
EXCLUSION_ANCHOR_MISMATCH = "component_anchor_differs_from_ar_anchor"

_SPREAD_RE = re.compile(r"spread_(energy|food)_w(\d+)\Z")


class DecompositionError(ValueError):
    """Raised when a spread row, joint design or joint fit cannot be built."""


class _IncompleteComponentHistory(DecompositionError):
    """Required monthly observations are absent from otherwise usable component histories."""


def _check_horizon(horizon: object) -> int:
    if type(horizon) is not int or horizon not in AR_HORIZONS:
        raise DecompositionError(f"horizon {horizon!r} is not one of {AR_HORIZONS}")
    return horizon


def _check_lag(lag_months: object) -> int:
    if type(lag_months) is not int or lag_months < 0:
        raise DecompositionError(f"lag_months {lag_months!r} must be a nonnegative integer")
    return lag_months


def _local_origin(origin: DateLike) -> pd.Timestamp:
    """Keep the origin's local calendar fields; monthly features do not use UTC."""
    stamp = pd.Timestamp(origin)
    if pd.isna(stamp):
        raise DecompositionError("origin must be a valid timestamp")
    return stamp.tz_localize(None) if stamp.tzinfo is not None else stamp


def spread_window(horizon: int) -> int:
    """The trailing window in months for one horizon."""
    return SPREAD_WINDOW_BY_HORIZON[_check_horizon(horizon)]


def matching_ar_term(horizon: int) -> str:
    """The AR column whose window the spread columns match."""
    return MATCHING_AR_TERM_BY_HORIZON[_check_horizon(horizon)]


def levels_required(horizon: int) -> int:
    """Levels per component for one row: the window's two endpoints and what lies between."""
    return spread_window(horizon) + 1


def spread_feature_names(horizon: int) -> tuple[str, str]:
    """The column order for one horizon: Energy spread, then Food spread."""
    window = spread_window(horizon)
    return (f"spread_energy_w{window}", f"spread_food_w{window}")


SPREAD_NAMES_BY_HORIZON: Mapping[int, tuple[str, str]] = MappingProxyType(
    {horizon: spread_feature_names(horizon) for horizon in AR_HORIZONS}
)
"""The registered column order per horizon. Validated by parsing, not by identity."""


def parse_spread_feature_names(names: Sequence[str], horizon: int) -> int:
    """Validate the pair against the horizon and return the window it declares."""
    steps = _check_horizon(horizon)
    window = spread_window(steps)
    if len(names) != 2:
        raise DecompositionError(f"horizon {steps} takes two spread columns, got {len(names)}")
    parsed = [_SPREAD_RE.fullmatch(name) for name in names]
    if any(match is None for match in parsed):
        raise DecompositionError(f"{tuple(names)} are not spread column names")
    kinds = tuple(match.group(1) for match in parsed if match is not None)
    windows = {int(match.group(2)) for match in parsed if match is not None}
    if kinds != ("energy", "food"):
        raise DecompositionError(f"spread columns must be energy then food, got {kinds}")
    if windows != {window}:
        raise DecompositionError(
            f"horizon {steps} uses window {window}, but the names declare {sorted(windows)}"
        )
    return window


def _checked_history(history: pd.Series[float], series: str) -> pd.Series[float]:
    """Validate one component's monthly level history: monthly, ordered, unique, finite."""
    if not isinstance(history, pd.Series):
        raise DecompositionError(f"{series}: history must be a pandas Series of raw monthly levels")
    index = history.index
    if not isinstance(index, pd.PeriodIndex) or index.freqstr != "M":
        raise DecompositionError(f"{series}: history index must be a monthly PeriodIndex")
    if len(index) == 0:
        raise DecompositionError(f"{series}: history has no months")
    if index.has_duplicates:
        raise DecompositionError(f"{series}: history index must be unique")
    if not index.is_monotonic_increasing:
        raise DecompositionError(f"{series}: history index must be ordered oldest first")
    if bool(np.isinf(history.to_numpy(dtype=np.float64)).any()):
        raise DecompositionError(f"{series}: history carries an infinite level")
    return history


def _checked_histories(
    histories: Mapping[str, pd.Series[float]],
) -> dict[str, pd.Series[float]]:
    missing = [series for series in COMPONENT_NODES if series not in histories]
    if missing:
        raise DecompositionError(f"histories is missing {missing}; it must carry {list(COMPONENT_NODES)}")
    return {series: _checked_history(histories[series], series) for series in COMPONENT_NODES}


@dataclass(frozen=True)
class SpreadFeatureVector:
    """One origin's spread row, with the anchor and the months it was built from."""

    origin: pd.Timestamp
    horizon: int
    window: int
    cutoff: pd.Period
    anchor: pd.Period
    months: tuple[pd.Period, ...]
    names: tuple[str, ...]
    values: NDArray[np.float64]

    def __post_init__(self) -> None:
        expected = levels_required(self.horizon)
        if len(self.months) != expected:
            raise DecompositionError(f"a row must name {expected} reference months")
        if parse_spread_feature_names(self.names, self.horizon) != self.window:
            raise DecompositionError("window does not match the column names")
        if self.values.shape != (len(self.names),):
            raise DecompositionError(
                f"values has shape {self.values.shape}, expected {(len(self.names),)}"
            )
        if not bool(np.isfinite(self.values).all()):
            raise DecompositionError("feature values must be finite")


def _annualised_change(levels: NDArray[np.float64], window: int) -> float:
    """``(1200 / W) * (log P_anchor - log P_{anchor-W})``, the AR head's unit."""
    logs = np.log(levels)
    return float((ANNUALISATION / window) * (float(logs[-1]) - float(logs[0])))


def build_spread_features(
    histories: Mapping[str, pd.Series[float]],
    *,
    origin: DateLike,
    horizon: int,
    lag_months: int,
) -> SpreadFeatureVector:
    """One spread row from the three component histories known at ``origin``.

    Each history is a Series of positive raw index levels on a monthly,
    ordered, unique PeriodIndex. Only reference months at or before
    ``origin_month - lag_months`` are read, so a history that also carries
    later months cannot leak one into the row. The anchor is the latest such
    month all three components carry, and the ``W + 1`` levels ending at it
    must be present and positive in all three; otherwise this raises, naming
    the origin and what is missing.

    Timezone-aware origins retain their local calendar month and clock time;
    timezone information is removed without converting to UTC.
    """
    steps = _check_horizon(horizon)
    lag = _check_lag(lag_months)
    window = spread_window(steps)
    asof = _local_origin(origin)
    checked = _checked_histories(histories)

    cutoff = asof.to_period("M") - lag
    admissible: pd.PeriodIndex | None = None
    for series, history in checked.items():
        index = pd.PeriodIndex(history.index)
        values = history.to_numpy(dtype=np.float64)
        present = index[~np.isnan(values) & (index <= cutoff)]
        admissible = present if admissible is None else admissible.intersection(present)
    if admissible is None or len(admissible) == 0:
        raise _IncompleteComponentHistory(
            f"origin {asof.date()}: no reference month at or before {cutoff} is published "
            f"for all of {list(COMPONENT_NODES)}"
        )
    anchor = pd.PeriodIndex(admissible)[-1]
    months = tuple(pd.period_range(anchor - window, anchor, freq="M"))

    levels_by_series: dict[str, NDArray[np.float64]] = {}
    for series, history in checked.items():
        levels = history.reindex(pd.PeriodIndex(months, freq="M")).to_numpy(dtype=np.float64)
        gaps = [str(month) for month, value in zip(months, levels.tolist()) if pd.isna(value)]
        if gaps:
            raise _IncompleteComponentHistory(
                f"origin {asof.date()}: {series} history for anchor {anchor} is missing {gaps}"
            )
        if not bool(np.isfinite(levels).all()) or bool((levels <= 0.0).any()):
            raise DecompositionError(
                f"origin {asof.date()}: {series}'s {len(months)} required levels at anchor "
                f"{anchor} must be finite and positive"
            )
        levels_by_series[series] = levels

    core = _annualised_change(levels_by_series[CORE_NODE], window)
    food = _annualised_change(levels_by_series[FOOD_NODE], window)
    energy = _annualised_change(levels_by_series[ENERGY_NODE], window)
    names = spread_feature_names(steps)
    row = np.array([energy - core, food - core], dtype=np.float64)
    return SpreadFeatureVector(
        origin=asof,
        horizon=steps,
        window=window,
        cutoff=cutoff,
        anchor=anchor,
        months=months,
        names=names,
        values=row,
    )


@dataclass(frozen=True)
class SpreadOrigin:
    """One forecast origin: its grid position, its month end and its component histories."""

    position: int
    origin: pd.Timestamp
    histories: Mapping[str, pd.Series[float]]

    def __post_init__(self) -> None:
        if type(self.position) is not int or self.position < 0:
            raise DecompositionError(f"position {self.position!r} must be a nonnegative integer")
        _checked_histories(self.histories)


@dataclass(frozen=True)
class SpreadFeatureMatrix:
    """Several origins' spread rows, in the order given, with their anchors."""

    horizon: int
    window: int
    names: tuple[str, ...]
    positions: tuple[int, ...]
    origins: tuple[pd.Timestamp, ...]
    anchors: tuple[pd.Period, ...]
    values: NDArray[np.float64]

    def __post_init__(self) -> None:
        count = len(self.positions)
        if not (len(self.origins) == len(self.anchors) == count):
            raise DecompositionError("positions, origins and anchors must have one entry per row")
        if self.values.shape != (count, len(self.names)):
            raise DecompositionError(
                f"values has shape {self.values.shape}, expected {(count, len(self.names))}"
            )
        if not bool(np.isfinite(self.values).all()):
            raise DecompositionError("feature values must be finite")


def build_spread_matrix(
    origins: Sequence[SpreadOrigin], *, horizon: int, lag_months: int
) -> SpreadFeatureMatrix:
    """The forecast-facing matrix: every requested origin, or an error.

    Like :func:`~abacus_core.model.ar_skip.build_ar_matrix` this has no
    exclusion path. A test origin cannot be replaced, so an incomplete window
    raises instead of producing a zero spread contribution or a silently
    smaller evaluation set.
    """
    steps = _check_horizon(horizon)
    window = spread_window(steps)
    names = spread_feature_names(steps)
    rows: list[NDArray[np.float64]] = []
    positions: list[int] = []
    stamps: list[pd.Timestamp] = []
    anchors: list[pd.Period] = []
    for entry in origins:
        vector = build_spread_features(
            entry.histories, origin=entry.origin, horizon=steps, lag_months=lag_months
        )
        positions.append(entry.position)
        stamps.append(vector.origin)
        anchors.append(vector.anchor)
        rows.append(vector.values)
    stacked = np.vstack(rows) if rows else np.empty((0, len(names)), dtype=np.float64)
    return SpreadFeatureMatrix(
        horizon=steps,
        window=window,
        names=names,
        positions=tuple(positions),
        origins=tuple(stamps),
        anchors=tuple(anchors),
        values=stacked.astype(np.float64, copy=False),
    )


@dataclass(frozen=True)
class SpreadExclusion:
    """One origin left out of a fold's rows, and why: training or test."""

    position: int
    month: pd.Period
    reason: str
    detail: str = ""


@dataclass(frozen=True)
class JointDesignRow:
    """One origin eligible for both halves: AR columns, spread columns, label."""

    position: int
    origin: pd.Timestamp
    anchor: pd.Period
    ar_features: NDArray[np.float64]
    spread_features: NDArray[np.float64]
    label: float


@dataclass(frozen=True)
class JointDesign:
    """A fold's joint design: rows complete on both halves, plus every spread-side drop.

    ``exclusions`` holds only the origins the AR design kept and this one
    dropped. The AR design's own exclusions are unchanged and stay on it;
    :attr:`ar_rows` records how many rows were available to intersect, so
    ``ar_rows - len(rows)`` is what the decomposition head costs the fit.
    ``lag_months`` is the lag both history builders used; test rows are built with
    the same value.
    """

    horizon: int
    window: int
    ar_names: tuple[str, ...]
    spread_names: tuple[str, ...]
    rows: tuple[JointDesignRow, ...]
    exclusions: tuple[SpreadExclusion, ...]
    ar_rows: int
    lag_months: int

    @property
    def names(self) -> tuple[str, ...]:
        """The joint column order, AR columns then spread columns. The intercept is not a column."""
        return (*self.ar_names, *self.spread_names)

    @property
    def positions(self) -> tuple[int, ...]:
        return tuple(row.position for row in self.rows)

    @property
    def ar_matrix(self) -> NDArray[np.float64]:
        """``[rows, ar_columns]``, in the order of :attr:`rows`."""
        if not self.rows:
            return np.empty((0, len(self.ar_names)), dtype=np.float64)
        return np.vstack([row.ar_features for row in self.rows])

    @property
    def spread_matrix(self) -> NDArray[np.float64]:
        """``[rows, 2]``, in the order of :attr:`rows`."""
        if not self.rows:
            return np.empty((0, len(self.spread_names)), dtype=np.float64)
        return np.vstack([row.spread_features for row in self.rows])

    @property
    def matrix(self) -> NDArray[np.float64]:
        """``[rows, ar_columns + 2]``: the concatenated design, without the intercept."""
        return np.column_stack([self.ar_matrix, self.spread_matrix])

    @property
    def labels(self) -> NDArray[np.float64]:
        """``[rows]`` labels, aligned with :attr:`matrix`."""
        return np.array([row.label for row in self.rows], dtype=np.float64)

    @property
    def ar_rows_dropped(self) -> int:
        """AR-eligible rows the spread half could not supply."""
        return self.ar_rows - len(self.rows)

    def exclusion_reasons(self) -> dict[str, int]:
        """Spread-side exclusion counts by reason, for the audit printout."""
        counts: dict[str, int] = {}
        for exclusion in self.exclusions:
            counts[exclusion.reason] = counts.get(exclusion.reason, 0) + 1
        return counts

    def summary(self) -> str:
        """One line naming the fit rows, what the spread half cost, and every reason."""
        reasons = ", ".join(
            f"{reason}={value}" for reason, value in sorted(self.exclusion_reasons().items())
        )
        return (
            f"joint design h={self.horizon} W={self.window}: rows={len(self.rows)} of "
            f"{self.ar_rows} AR rows (lost {self.ar_rows_dropped}); "
            f"excluded: {reasons or 'none'}"
        )


def build_joint_design(
    ar_design: ArDesign,
    component_histories: Mapping[int, Mapping[str, pd.Series[float]]],
    *,
    lag_months: int,
) -> JointDesign:
    """Intersect an AR design with the spread rows the same origins can supply.

    Every row the AR design kept is attempted. A position with no component
    history, an incomplete window, or a component anchor that differs from
    that row's AR anchor is dropped and reported; nothing is filled. The AR
    design's rows, labels and exclusions are read, never modified.

    The horizon, the column names and the labels all come from ``ar_design``,
    so the two halves cannot disagree about which fold they describe. ``lag_months`` must
    equal the lag ``ar_design`` was built with, so both halves use the same lag.
    """
    steps = _check_horizon(ar_design.horizon)
    lag = _check_lag(lag_months)
    if ar_design.lag_months != lag:
        raise DecompositionError(
            f"lag_months {lag} differs from the AR design's lag_months {ar_design.lag_months}"
        )
    window = spread_window(steps)
    rows: list[JointDesignRow] = []
    exclusions: list[SpreadExclusion] = []
    for ar_row in ar_design.rows:
        month = ar_row.origin.to_period("M")
        histories = component_histories.get(ar_row.position)
        if histories is None:
            exclusions.append(
                SpreadExclusion(ar_row.position, month, EXCLUSION_NO_COMPONENT_HISTORY)
            )
            continue
        try:
            vector = build_spread_features(
                histories, origin=ar_row.origin, horizon=steps, lag_months=lag
            )
        except DecompositionError as error:
            exclusions.append(
                SpreadExclusion(
                    ar_row.position, month, EXCLUSION_INCOMPLETE_COMPONENT_HISTORY, str(error)
                )
            )
            continue
        if vector.anchor != ar_row.anchor:
            exclusions.append(
                SpreadExclusion(
                    ar_row.position,
                    month,
                    EXCLUSION_ANCHOR_MISMATCH,
                    f"components anchor {vector.anchor}, AR anchor {ar_row.anchor}",
                )
            )
            continue
        rows.append(
            JointDesignRow(
                position=ar_row.position,
                origin=ar_row.origin,
                anchor=ar_row.anchor,
                ar_features=ar_row.features,
                spread_features=vector.values,
                label=ar_row.label,
            )
        )
    return JointDesign(
        horizon=steps,
        window=window,
        ar_names=tuple(ar_design.names),
        spread_names=spread_feature_names(steps),
        rows=tuple(rows),
        exclusions=tuple(exclusions),
        ar_rows=len(ar_design.rows),
        lag_months=lag,
    )


@dataclass(frozen=True)
class JointFitReport:
    """What the joint OLS initialisation saw and produced, for the execution log."""

    horizon: int
    window: int
    ar_names: tuple[str, ...]
    spread_names: tuple[str, ...]
    positions: tuple[int, ...]
    origins: tuple[pd.Timestamp, ...]
    n_rows: int
    n_parameters: int
    rank: int
    intercept: float
    ar_coefficients: tuple[float, ...]
    spread_coefficients: tuple[float, ...]
    residual_sum_of_squares: float
    exclusion_counts: Mapping[str, int]
    ar_rows_dropped: int

    @property
    def rank_deficient(self) -> bool:
        """True when the least-squares solution is the minimum-norm one."""
        return self.rank < self.n_parameters

    @property
    def coefficients(self) -> tuple[float, ...]:
        """AR coefficients then spread coefficients, matching the joint column order."""
        return (*self.ar_coefficients, *self.spread_coefficients)

    def summary(self) -> str:
        """One line for the notebook and the execution log."""
        span = f"{self.origins[0].date()}..{self.origins[-1].date()}" if self.origins else "none"
        reasons = ", ".join(f"{k}={v}" for k, v in sorted(self.exclusion_counts.items()))
        spreads = ", ".join(
            f"{name}={value:.6f}"
            for name, value in zip(self.spread_names, self.spread_coefficients)
        )
        return (
            f"joint fit h={self.horizon}: rows={self.n_rows} columns={len(self.coefficients)} "
            f"parameters={self.n_parameters} rank={self.rank}"
            f"{' (rank deficient, minimum-norm solution)' if self.rank_deficient else ''} "
            f"origins={span} intercept={self.intercept:.6f} {spreads} "
            f"rss={self.residual_sum_of_squares:.6f} ar_rows_lost={self.ar_rows_dropped} "
            f"excluded: {reasons or 'none'}"
        )


class DecompHead(nn.Module):
    """The trainable linear decomposition head: one weight per spread column, no bias.

    The AR head owns the single intercept (D-061, the linear-head seam), so this
    layer is built with
    ``bias=False``. Initialisation is :func:`fit_joint_heads`, which fits both
    heads in one unregularised least squares in float64. The copied parameters
    keep ``requires_grad=True``, and a head for a new fold is built from that
    fold's design rather than reusing the previous fold's coefficients.
    """

    def __init__(self, horizon: int) -> None:
        super().__init__()
        steps = _check_horizon(horizon)
        self.horizon = steps
        self.window = spread_window(steps)
        self.names = spread_feature_names(steps)
        self.linear = nn.Linear(len(self.names), 1, bias=False)
        self.reset_parameters()

    @property
    def weight(self) -> nn.Parameter:
        """The spread weights as the optimiser parameter they are."""
        return cast(nn.Parameter, self.linear.weight)

    def reset_parameters(self) -> None:
        """Zero weights, so an unfit head contributes exactly zero."""
        nn.init.zeros_(self.linear.weight)

    def forward(self, features: Tensor) -> Tensor:
        """``[B, 2]`` features to ``[B]`` contributions."""
        if not isinstance(features, Tensor):
            raise DecompositionError("features must be a torch tensor")
        if features.dim() != 2:
            raise DecompositionError("features must have shape [batch, columns]")
        if features.shape[1] != len(self.names):
            raise DecompositionError(
                f"horizon {self.horizon} takes {len(self.names)} columns in the order "
                f"{self.names}, but the batch has {features.shape[1]}"
            )
        if not features.dtype.is_floating_point:
            raise DecompositionError(
                f"features must be a floating point tensor, not {features.dtype}"
            )
        if features.dtype != self.weight.dtype or features.device != self.weight.device:
            raise DecompositionError("features must match the head dtype and device")
        contribution: Tensor = self.linear(features)
        squeezed: Tensor = contribution.squeeze(-1)
        return squeezed


def fit_joint_heads(
    design: JointDesign,
    *,
    target_mean: float,
    device: torch.device | str | None = None,
) -> tuple[ArHead, DecompHead, JointFitReport]:
    """Fit ``design.labels - target_mean`` on ``[1 | AR columns | spread columns]``.

    This is D-061's contract (the linear-head seam): one unregularised least
    squares, with one intercept, over the rows where both halves are complete,
    so that at step 0 the sum of the two heads is exactly the joint OLS fit and
    g = 0 nests the linear benchmark.

    ``target_mean`` is required and has no default. It moves the intercept
    alone: every slope is identical either way, because shifting the labels by
    a constant shifts only the coefficient on the constant column. The caller
    must pass the fold's ``TargetScale`` mean, because
    :meth:`~abacus_core.model.decoder.STGNN.forward` adds that mean back to
    every prediction, so a head fitted on raw labels would carry the level
    twice and shift the CPI forecast by the training-window mean (D-061, the
    linear-head seam). Passing 0.0 reproduces
    :func:`~abacus_core.model.ar_skip.fit_ar_head`'s raw-label convention and
    is correct only for a fit that never reaches the decoder, such as a
    standalone diagnostic. There is deliberately no default: the wrong one is
    silent, and a mismatched pair is pinned by
    ``test_a_raw_label_fit_against_a_nonzero_decoder_mean_is_wrong``.

    The solution is split by column: the intercept and the AR block go into a
    fresh :class:`~abacus_core.model.ar_skip.ArHead`, the two spread weights
    into a fresh :class:`DecompHead`. A rank-deficient design takes NumPy's
    documented minimum-norm solution and is reported as rank deficient rather
    than quietly regularised. No usable row, a non-finite input or a
    non-finite fitted value raises instead of returning heads.
    """
    steps = _check_horizon(design.horizon)
    if parse_spread_feature_names(design.spread_names, steps) != design.window:
        raise DecompositionError("the design's window and column names disagree")
    ar_matrix = design.ar_matrix
    spread_matrix = design.spread_matrix
    if ar_matrix.shape[1] != len(design.ar_names) or spread_matrix.shape[1] != len(design.spread_names):
        raise DecompositionError(
            f"horizon {steps} declares {len(design.ar_names)} AR and "
            f"{len(design.spread_names)} spread columns, but the design holds "
            f"{ar_matrix.shape[1]} and {spread_matrix.shape[1]}"
        )
    if not bool(np.isfinite(target_mean)):
        raise DecompositionError("target_mean must be finite")
    labels = design.labels - target_mean
    if ar_matrix.shape[0] == 0:
        raise DecompositionError(f"horizon {steps}: no usable training row to fit the linear heads")
    joint = np.column_stack([ar_matrix, spread_matrix])
    if not bool(np.isfinite(joint).all()):
        raise DecompositionError("design has a non-finite feature")
    if not bool(np.isfinite(labels).all()):
        raise DecompositionError("design has a non-finite label")

    augmented = np.column_stack([np.ones(joint.shape[0], dtype=np.float64), joint])
    solution, _residuals, rank, _singular = np.linalg.lstsq(augmented, labels, rcond=None)
    if not bool(np.isfinite(solution).all()):
        raise DecompositionError("the least-squares solution is not finite")
    fitted = augmented @ solution
    if not bool(np.isfinite(fitted).all()):
        raise DecompositionError("the least-squares fitted values are not finite")

    split = 1 + ar_matrix.shape[1]
    # The AR half keeps ar_skip's optional lag and SD settings: recover them from the
    # design's own column names rather than assuming the V1 defaults, as fit_ar_head does.
    short_lags, sd_window = parse_ar_feature_names(design.ar_names, steps)
    ar_head = ArHead(steps, n_short_lags=short_lags, sd_window=sd_window)
    decomp_head = DecompHead(steps)
    if tuple(ar_head.names) != tuple(design.ar_names):
        raise DecompositionError(
            f"the design's AR columns {tuple(design.ar_names)} are not the head's "
            f"{tuple(ar_head.names)}"
        )
    if device is not None:
        ar_head = ar_head.to(device)
        decomp_head = decomp_head.to(device)
    _copy_row(ar_head.weight, solution[1:split])
    _copy_row(ar_head.bias, solution[:1])
    _copy_row(decomp_head.weight, solution[split:])
    for parameter in (ar_head.weight, ar_head.bias, decomp_head.weight):
        if not parameter.requires_grad:
            raise DecompositionError("the copied linear-head parameters must stay trainable")

    report = JointFitReport(
        horizon=steps,
        window=design.window,
        ar_names=tuple(design.ar_names),
        spread_names=tuple(design.spread_names),
        positions=design.positions,
        origins=tuple(row.origin for row in design.rows),
        n_rows=joint.shape[0],
        n_parameters=joint.shape[1] + 1,
        rank=int(rank),
        intercept=float(solution[0]),
        ar_coefficients=tuple(float(value) for value in solution[1:split]),
        spread_coefficients=tuple(float(value) for value in solution[split:]),
        residual_sum_of_squares=float(((fitted - labels) ** 2).sum()),
        exclusion_counts=MappingProxyType(design.exclusion_reasons()),
        ar_rows_dropped=design.ar_rows_dropped,
    )
    return ar_head, decomp_head, report


def fit_fold_heads(
    design: JointDesign, targets: Tensor, fit_mask: Tensor
) -> tuple[ArHead, DecompHead, JointFitReport, TargetScale]:
    """The fold's fit membership: the target scale and both heads on ``design.positions``.

    D-061 puts the joint OLS on the same rows and mask as the target scale, and D-060
    takes EX-09's excluded origins out of the whole model, so the caller trains on these
    rows too. ``targets`` is ``[months]`` or ``[months, K]`` on the month grid, CPI first;
    ``fit_mask`` is D-052's mask, shaped like it. The scale is fitted first because its
    mean is the ``target_mean`` the decoder adds back. Raises if the design's labels are
    not target column 0, or if D-052's mask would drop a row the OLS uses, since the two
    fits would then differ.
    """
    rows = list(design.positions)
    scale = fit_target_scale(targets, rows, fit_mask)
    column = targets.reshape(targets.shape[0], -1)[rows, 0]
    if not torch.equal(column, torch.from_numpy(design.labels).to(column)):
        raise DecompositionError("the design's labels are not target column 0 at its own rows")
    admitted = fit_mask.reshape(targets.shape[0], -1)[rows, 0].tolist()
    masked = [row for row, kept in zip(rows, admitted) if not kept]
    if masked:
        raise DecompositionError(
            f"positions {masked} are in the joint fit but masked for the target scale"
        )
    ar_head, decomp_head, report = fit_joint_heads(design, target_mean=float(scale.mean[0]))
    return ar_head, decomp_head, report, scale


@dataclass(frozen=True)
class JointTestRows:
    """A fold's forecast-facing rows, and the test origins recorded instead of forecast."""

    positions: tuple[int, ...]
    ar_matrix: NDArray[np.float64]
    spread_matrix: NDArray[np.float64]
    exclusions: tuple[SpreadExclusion, ...]


def build_joint_test_rows(
    design: JointDesign,
    cpi_histories: Mapping[int, pd.Series[float]],
    component_histories: Mapping[int, Mapping[str, pd.Series[float]]],
    *,
    fold: FoldWindow,
    labels: Sequence[float],
    lag_months: int | None = None,
) -> JointTestRows:
    """Both heads' rows for every test origin, with the AR terms and lag of ``design``.

    ``lag_months`` is optional and only checked: the rows always use ``design.lag_months``,
    and a stated value that differs from it raises. Raises if a design position is outside
    the fold's training rows.

    A missing required month raises at a test origin with a finite label (D-056). Where
    there is no label either, nothing can be scored at that horizon (DU-004), so the
    origin is recorded and not forecast. ``labels`` is read for finiteness only, here,
    and no value reaches a row. Only missing-observation errors are excluded; errors
    reporting malformed histories or invalid levels propagate, from the CPI and the
    component builder alike, though each builder stops at its own first error. Differing
    anchors raise when both feature builders succeed; no history supplied at all always raises.
    """
    steps = _check_horizon(design.horizon)
    lag = _check_lag(design.lag_months)
    if lag_months is not None and lag_months != lag:
        raise DecompositionError(
            f"lag_months {lag_months} differs from the design's lag_months {lag}"
        )
    short_lags, sd_window = parse_ar_feature_names(design.ar_names, steps)
    if len(labels) != len(fold.month_ends):
        raise DecompositionError("labels must have one entry per month end")
    outside_training = sorted(set(design.positions) - set(fold.train_positions))
    if outside_training:
        raise DecompositionError(
            f"design positions {outside_training} are not in fold.train_positions"
        )
    absent = [
        p for p in fold.test_positions
        if p not in cpi_histories or p not in component_histories
        or any(node not in component_histories[p] for node in COMPONENT_NODES)
    ]
    if absent:
        raise DecompositionError(f"test positions {absent} have no history")
    months = pd.PeriodIndex(fold.month_ends, freq="M")
    positions: list[int] = []
    ar_rows: list[NDArray[np.float64]] = []
    spread_rows: list[NDArray[np.float64]] = []
    exclusions: list[SpreadExclusion] = []
    for position in fold.test_positions:
        origin = fold.month_ends[position]
        ar_vector = spread_vector = None
        missing: list[tuple[str, Exception]] = []
        try:
            ar_vector = build_ar_features(
                cpi_histories[position], origin=origin, horizon=steps, lag_months=lag,
                n_short_lags=short_lags, sd_window=sd_window,
            )
        except _IncompleteArHistory as error:
            missing.append((EXCLUSION_INCOMPLETE_HISTORY, error))
        try:
            spread_vector = build_spread_features(
                component_histories[position], origin=origin, horizon=steps, lag_months=lag
            )
        except _IncompleteComponentHistory as error:
            missing.append((EXCLUSION_INCOMPLETE_COMPONENT_HISTORY, error))
        if ar_vector is None or spread_vector is None:
            reason, first = missing[0]
            if np.isfinite(float(labels[position])):
                raise first
            exclusions.append(SpreadExclusion(position, months[position], reason, str(first)))
            continue
        if spread_vector.anchor != ar_vector.anchor:
            raise DecompositionError(
                f"origin {origin.date()}: components anchor {spread_vector.anchor}, "
                f"AR anchor {ar_vector.anchor}"
            )
        positions.append(position)
        ar_rows.append(ar_vector.values)
        spread_rows.append(spread_vector.values)
    return JointTestRows(
        positions=tuple(positions),
        ar_matrix=np.array(ar_rows, dtype=np.float64).reshape(-1, len(design.ar_names)),
        spread_matrix=np.array(spread_rows, dtype=np.float64).reshape(-1, len(design.spread_names)),
        exclusions=tuple(exclusions),
    )


def _copy_row(parameter: nn.Parameter, values: NDArray[np.float64]) -> None:
    """Copy a float64 solution slice into a parameter, keeping its dtype and device."""
    with torch.no_grad():
        parameter.copy_(
            torch.from_numpy(np.ascontiguousarray(values))
            .reshape(parameter.shape)
            .to(dtype=parameter.dtype, device=parameter.device)
        )


def linear_terms(
    ar_head: ArHead, decomp_head: DecompHead, ar_features: Tensor, spread_features: Tensor
) -> Tensor:
    """``[B]`` linear part of the forecast: the AR head plus the decomposition head.

    This is what STGNN takes as ``linear_terms`` for target 0 (D-061, the
    linear-head seam). Both
    heads belong in ``model.training.param_groups``' ``linear_heads``.
    """
    combined: Tensor = ar_head(ar_features) + decomp_head(spread_features)
    return combined


@dataclass(frozen=True)
class RecombinationDiagnostic:
    """Report-only: the in-sample blend of headline on its components, and what it implies.

    ``alpha``, ``beta`` and ``gamma`` are the no-intercept OLS coefficients of
    headline's W-month change on Core's, Food's and Energy's. The implied
    recombination weights invert DU-006's reparameterisation, with ``a`` the AR
    head's coefficient on the matching term and ``b_F``, ``b_E`` the two spread
    coefficients:

        Core   = a*alpha - b_F - b_E
        Food   = a*beta  + b_F
        Energy = a*gamma + b_E

    The equivalence is approximate, because headline's log change is only
    approximately the blend of its components' log changes. Nothing asserts
    these numbers and nothing downstream reads them.
    """

    horizon: int
    window: int
    n_rows: int
    rank: int
    alpha: float
    beta: float
    gamma: float
    headline_coefficient: float
    food_coefficient: float
    energy_coefficient: float
    core_weight: float
    food_weight: float
    energy_weight: float
    residual_sum_of_squares: float

    @property
    def rank_deficient(self) -> bool:
        return self.rank < 3

    def summary(self) -> str:
        """One line for the fit report."""
        return (
            f"recombination h={self.horizon} W={self.window}: rows={self.n_rows} "
            f"rank={self.rank}{' (rank deficient)' if self.rank_deficient else ''} "
            f"alpha={self.alpha:.4f} beta={self.beta:.4f} gamma={self.gamma:.4f} "
            f"implied core={self.core_weight:.4f} food={self.food_weight:.4f} "
            f"energy={self.energy_weight:.4f} rss={self.residual_sum_of_squares:.6f}"
        )


def recombination_diagnostic(
    component_changes: NDArray[np.float64],
    headline_changes: NDArray[np.float64],
    *,
    horizon: int,
    headline_coefficient: float,
    food_coefficient: float,
    energy_coefficient: float,
) -> RecombinationDiagnostic:
    """Report-only per-fold alpha, beta, gamma and the implied recombination weights.

    ``component_changes`` is ``[rows, 3]`` of W-month annualised log changes in
    :data:`COMPONENT_NODES` order, Core then Food then Energy;
    ``headline_changes`` is ``[rows]`` of the same change for CPIAUCNS, over
    the same rows. ``headline_coefficient`` is the fitted AR coefficient on
    :func:`matching_ar_term`; the other two are the fitted spread
    coefficients.

    This runs no model and selects nothing. It is registered under PR-3.12 as
    a report-only diagnostic, so its value cannot change a locked parameter.
    """
    steps = _check_horizon(horizon)
    window = spread_window(steps)
    changes = np.asarray(component_changes, dtype=np.float64)
    headline = np.asarray(headline_changes, dtype=np.float64)
    if changes.ndim != 2 or changes.shape[1] != 3:
        raise DecompositionError(
            f"component_changes must be [rows, 3] in {list(COMPONENT_NODES)} order, "
            f"got shape {changes.shape}"
        )
    if headline.shape != (changes.shape[0],):
        raise DecompositionError(
            f"headline_changes has shape {headline.shape}, expected {(changes.shape[0],)}"
        )
    if changes.shape[0] == 0:
        raise DecompositionError("the diagnostic needs at least one row")
    if not bool(np.isfinite(changes).all()) or not bool(np.isfinite(headline).all()):
        raise DecompositionError("the diagnostic inputs must be finite")
    for name, value in (
        ("headline_coefficient", headline_coefficient),
        ("food_coefficient", food_coefficient),
        ("energy_coefficient", energy_coefficient),
    ):
        if not np.isfinite(value):
            raise DecompositionError(f"{name} must be finite")

    solution, _residuals, rank, _singular = np.linalg.lstsq(changes, headline, rcond=None)
    if not bool(np.isfinite(solution).all()):
        raise DecompositionError("the diagnostic least-squares solution is not finite")
    alpha, beta, gamma = (float(value) for value in solution)
    fitted = changes @ solution
    return RecombinationDiagnostic(
        horizon=steps,
        window=window,
        n_rows=int(changes.shape[0]),
        rank=int(rank),
        alpha=alpha,
        beta=beta,
        gamma=gamma,
        headline_coefficient=float(headline_coefficient),
        food_coefficient=float(food_coefficient),
        energy_coefficient=float(energy_coefficient),
        core_weight=float(headline_coefficient) * alpha
        - float(food_coefficient)
        - float(energy_coefficient),
        food_weight=float(headline_coefficient) * beta + float(food_coefficient),
        energy_weight=float(headline_coefficient) * gamma + float(energy_coefficient),
        residual_sum_of_squares=float(((fitted - headline) ** 2).sum()),
    )
