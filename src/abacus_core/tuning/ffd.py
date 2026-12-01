"""Arm 2 of the graph ablation: MLDP fractional differencing of represented levels.

Arm 2 keeps Arm 1's folds, horizons, floors, candidate family and Granger and
neural machinery, and changes the transform: eligible series enter as fractional
differences of their **represented level** rather than Arm 1's first difference.
DU-020 (superseding D-110's class filter and percentile cap): every node except
the headline price index is eligible, ``L_max`` is the 1990+ADF ceiling 92, and
the training label stays Arm 1's inflation, pi^h.  Headline CPI
(:data:`ARM1_INFLATION_SERIES`) is already that inflation: its node is the
one-month log change and it is not searched.  The one-time determination is
still A-6.3 steps
1-3, recorded before any freeze number is seen:

1. measure each searched series' natural ``d*`` and ``l*`` unconstrained — the
   smallest ``d`` on the frozen grid whose ADF rejects at 5%;
2. search the same grid and take ``d* = min{d : ADF rejects at d and
   l*(d) <= L_max}`` with :data:`L_MAX` = 92;
3. fall back to ``d = 1`` when no ``d`` qualifies.

The operator is Lopez de Prado's: ``w_0 = 1``, ``w_k = -w_{k-1} * (d - k + 1) /
k``, summed ``k = 0..l*`` with ``l*`` the smallest ``k >= 1`` whose weight is
below ``tau``.  So ``d = 1`` is the first difference, ``d = 0`` is the identity,
and every ``d`` in between is a new column with a burn-in of ``l*`` rows.

It deliberately does not:

* take a second logarithm — the caller hands in the already-represented panel
  (``represent_levels``);
* fractionally difference headline CPI or pi^h — the index is already Arm 1's
  inflation, and the label stays pi^h;
* FFD a series that is already a log change — the input is the represented level;
* impute, interpolate, look ahead, or invert with a lag — a NaN inside a row's
  window makes that row NaN; :func:`invert_ffd_step` undoes one month exactly;
* read a file, materialize data, fit anything or import notebook state.

The public surface is the operator (:func:`ffd_weights`, :func:`ffd_series`), the
ADF decision (:func:`adf_rejects`), the two determination passes
(:func:`natural_determination`, :func:`arm2_determination`), the application
(:func:`apply_arm2`), the A-5/PR-4.5 absence trigger (:func:`absent_series`),
and the label-path helpers (:func:`invert_ffd_step`, :func:`pi_h_from_log`,
:func:`extend_walk_panel`, :func:`walk_arm2_h1`).
"""
from __future__ import annotations

import math
import warnings
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Final, cast

import numpy as np
import pandas as pd
from statsmodels.tools.sm_exceptions import InterpolationWarning
from statsmodels.tsa.stattools import adfuller

__all__ = (
    "TAU",
    "D_GRID",
    "MIN_HISTORY_MONTHS",
    "L_MAX",
    "ARM1_INFLATION_SERIES",
    "ADF_MAXLAG",
    "ADF_ALPHA",
    "ADF_MIN_OBSERVATIONS",
    "FREEZE_WINDOW_MONTHS",
    "FREEZE_SCHEMA",
    "ffd_weights",
    "ffd_series",
    "adf_rejects",
    "natural_determination",
    "arm2_determination",
    "apply_arm2",
    "absent_series",
    "invert_ffd_step",
    "pi_h_from_log",
    "extend_walk_panel",
    "walk_arm2_h1",
)

#: The MLDP truncation threshold: the first weight below it ends the expansion.
TAU: Final[float] = 1e-4

#: The frozen search grid ``0.00, 0.05, ..., 1.00``, built as ``i / 20``.
D_GRID: Final[tuple[float, ...]] = tuple(round(index / 20, 2) for index in range(21))

#: D-110's history floor: 84 months of a series' own observed history.
MIN_HISTORY_MONTHS: Final[int] = 84

#: ``arm1_determination``'s ADF lag ceiling.
ADF_MAXLAG: Final[int] = 12

#: ``arm1_determination``'s ADF decision rule: reject iff ``p < 0.05``.
ADF_ALPHA: Final[float] = 0.05

#: D-110's usable-observation floor for an ADF call on an FFD series.
ADF_MIN_OBSERVATIONS: Final[int] = 28

#: V-7 freeze window length in months (1990-01 through 1999-12).
FREEZE_WINDOW_MONTHS: Final[int] = 120

#: DU-020's lookback cap: freeze window minus the ADF observation floor.
L_MAX: Final[int] = FREEZE_WINDOW_MONTHS - ADF_MIN_OBSERVATIONS

#: Headline CPI. Arm 1 already stores its inflation representation, so the FFD
#: search does not run and :func:`apply_arm2` leaves that column unchanged.
ARM1_INFLATION_SERIES: Final[tuple[str, ...]] = ("CPIAUCNS",)

#: Schema tag of the freeze document :func:`arm2_determination` returns.
FREEZE_SCHEMA: Final[str] = "abacus-arm2-ffd-freeze-v1"

#: A hard stop for the weight recursion.  ``0 <= d <= 1`` always decays, so this
#: can only fire on a non-positive ``tau``, and it never fires on the grid.
_MAX_WEIGHT_TERMS: Final[int] = 100_000

#: The freeze document's one-sentence statement of the rule it implements.
_RULE: Final[str] = (
    "A-6.3 steps 1-3 as recorded in DU-020: CPIAUCNS is held at Arm 1's log change "
    "and is not searched; step 1 measures each other series' natural d* and l* as the "
    "smallest grid d whose ADF p < 0.05; L_max is 92 (120 freeze months minus "
    "ADF_MIN_OBSERVATIONS); step 2 takes d* = min{d : ADF rejects at d and "
    "l*(d) <= L_max}; step 3 falls back to d = 1 where no d qualifies. The training "
    "label remains pi^h."
)


@dataclass(frozen=True, slots=True)
class _Natural:
    """One series' unconstrained (step 1) measurement, typed for the second pass."""

    history_months: int
    natural_d: float
    natural_l: int
    feasible: tuple[float, ...]
    infeasible: tuple[float, ...]
    adf_p: dict[float, float]


def ffd_weights(d: float, tau: float = TAU) -> tuple[float, ...]:
    """``w_0 .. w_l*`` for the MLDP expansion at ``d``, truncating below ``tau``.

    ``l*`` is the smallest ``k >= 1`` with ``|w_k| < tau``, so the returned tuple
    always carries the terminating weight and its length is ``l* + 1``: ``d = 1``
    gives ``(1.0, -1.0, 0.0)`` with ``l* = 2``, and ``d = 0`` gives ``(1.0, -0.0)``
    with ``l* = 1``.  ``d`` is the grid's ``[0, 1]``; anything else is refused
    rather than silently extrapolated.
    """
    if not math.isfinite(d) or d < 0.0 or d > 1.0:
        raise ValueError(f"d must be a finite number on the frozen grid [0, 1], got {d!r}")
    weights = [1.0]
    for k in range(1, _MAX_WEIGHT_TERMS + 1):
        weight = -weights[-1] * (d - k + 1) / k
        weights.append(weight)
        if abs(weight) < tau:
            return tuple(weights)
    raise ValueError(
        f"d = {d!r} did not reach |w_k| < {tau!r} within {_MAX_WEIGHT_TERMS} terms; "
        "tau must be positive"
    )


def ffd_series(values: pd.Series[float], d: float, tau: float = TAU) -> pd.Series[float]:
    """The FFD series of ``values`` at ``d``, with no look-ahead.

    ``sum_{k=0..l*} w_k * values[t-k]``, built from ``values.shift(k)`` so a value
    at ``t`` cannot depend on data after ``t``.  The first ``l*`` rows are NaN by
    construction and set explicitly, and a NaN anywhere inside a row's window
    makes that row NaN — nothing is imputed.  The index and the name are the
    caller's, unchanged.
    """
    weights = ffd_weights(d, tau)
    series = values.astype(float)
    total = weights[0] * series
    for lag in range(1, len(weights)):
        total = total + weights[lag] * series.shift(lag)
    total.iloc[: len(weights) - 1] = np.nan
    return total


def _adf_pvalue(values: pd.Series[float]) -> float | None:
    """The ADF p-value, ``None`` where D-110 says the test is infeasible.

    The call and the guards are ``arm1_determination``'s ADF half exactly: NaN
    dropped, fewer than :data:`ADF_MIN_OBSERVATIONS` usable observations treated
    as infeasible, an interior gap refused, ``InterpolationWarning`` tolerated
    and every other warning raised.  A ``ValueError`` that says the sample or the
    lag ceiling is too short is the other infeasible reading D-110 fixes; every
    other exception propagates as a tripwire.
    """
    series = values.astype(float)
    label = "series" if series.name is None else str(series.name)
    valid = series.notna()
    if bool(valid.any()):
        first = valid.idxmax()
        last = valid[::-1].idxmax()
        if bool(series.loc[first:last].isna().any()):
            raise ValueError(f"{label}: interior gap in the series handed to the ADF")
    clean = series.dropna()
    if int(len(clean)) < ADF_MIN_OBSERVATIONS:
        return None
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            _stat, p_value, _lag, _nobs, *_ = adfuller(
                clean, regression="c", maxlag=ADF_MAXLAG, autolag="AIC"
            )
    except ValueError as error:
        message = str(error)
        if message.startswith(("maxlag must be less than", "sample size is too short")):
            return None
        raise
    for item in caught:
        if issubclass(item.category, InterpolationWarning):
            continue
        raise RuntimeError(f"{label}: {item.category.__name__}: {item.message}")
    p = float(p_value)
    if not math.isfinite(p):
        raise RuntimeError(f"{label}: the ADF returned a non-finite p-value")
    return p


def adf_rejects(values: pd.Series[float]) -> bool | None:
    """``p < 0.05`` for the ADF on ``values``; ``None`` where the test cannot run."""
    p_value = _adf_pvalue(values)
    if p_value is None:
        return None
    return bool(p_value < ADF_ALPHA)


def _natural(values: pd.Series[float], tau: float) -> _Natural:
    """Step 1 for one series: the natural ``d*``, ``l*`` and the per-``d`` record."""
    history_months = int(values.notna().sum())
    feasible: list[float] = []
    infeasible: list[float] = []
    p_values: dict[float, float] = {}
    for d in D_GRID:
        p_value = _adf_pvalue(ffd_series(values, d, tau))
        if p_value is None:
            infeasible.append(d)
            continue
        feasible.append(d)
        p_values[d] = p_value
    rejecting = [d for d, p in p_values.items() if p < ADF_ALPHA]
    natural_d = min(rejecting) if rejecting else 1.0
    return _Natural(
        history_months=history_months,
        natural_d=natural_d,
        natural_l=len(ffd_weights(natural_d, tau)) - 1,
        feasible=tuple(feasible),
        infeasible=tuple(infeasible),
        adf_p=p_values,
    )


def natural_determination(values: pd.Series[float]) -> dict[str, object]:
    """The unconstrained step: ``d*`` per series, with every ``d``'s verdict recorded.

    ``values`` is the series as handed in — the caller cuts it to the pre-2000
    history — so ``history_months`` is its non-NaN count.  ``natural_d`` is the
    smallest grid ``d`` that rejects and ``1.0`` when none does; ``feasible`` and
    ``infeasible`` partition the grid, and ``adf_p`` carries every ``d`` the ADF
    could be run on.
    """
    result = _natural(values, TAU)
    return {
        "history_months": result.history_months,
        "natural_d": result.natural_d,
        "natural_l": result.natural_l,
        "feasible": result.feasible,
        "infeasible": result.infeasible,
        "adf_p": dict(result.adf_p),
    }


def _series_of(config: Mapping[str, object]) -> Mapping[str, object]:
    """``config["series"]``, or a ``ValueError`` naming what is wrong with it."""
    series = config.get("series")
    if not isinstance(series, Mapping):
        raise ValueError("config['series'] must be a mapping of series name to its freeze entry")
    return cast("Mapping[str, object]", series)


def _entry_of(series: Mapping[str, object], name: str) -> Mapping[str, object]:
    """One series' freeze entry, or a ``ValueError`` when it is absent."""
    entry = series.get(name)
    if not isinstance(entry, Mapping):
        raise ValueError(f"{name}: no freeze entry under config['series']")
    return cast("Mapping[str, object]", entry)


def _flag(entry: Mapping[str, object], key: str) -> bool:
    """A boolean freeze field, refused rather than coerced when it is not one."""
    value = entry.get(key)
    if not isinstance(value, bool):
        raise ValueError(f"config field {key!r} must be a bool, got {value!r}")
    return value


def _number(entry: Mapping[str, object], key: str) -> float:
    """A numeric freeze field, refused rather than coerced when it is not one."""
    value = entry.get(key)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"config field {key!r} must be a number, got {value!r}")
    return float(value)


def _count(entry: Mapping[str, object], key: str) -> int:
    """An integer freeze field, refused rather than coerced when it is not one."""
    value = entry.get(key)
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"config field {key!r} must be an integer, got {value!r}")
    return int(value)


def _range_of(feasible: tuple[float, ...]) -> list[float | None]:
    """``[min, max]`` of the feasible grid, or ``[None, None]`` when there is none."""
    if not feasible:
        return [None, None]
    return [min(feasible), max(feasible)]


def arm2_determination(
    levels: pd.DataFrame, *, eligible: Mapping[str, bool], tau: float = TAU
) -> dict[str, object]:
    """The two-pass determination, as a freeze document.

    Pass 1 measures every eligible series with at least :data:`MIN_HISTORY_MONTHS`
    observed months, except :data:`ARM1_INFLATION_SERIES`, which stays at Arm 1's
    inflation representation and is recorded at ``d = 1, l = 2`` with reason
    ``inflation_representation``.  Every other unsearched column is recorded at
    ``d = 1, l = 2`` with the reason it was not searched.  Pass 2 takes ``l_max``
    as :data:`L_MAX` (92)
    and then, per series, the smallest rejecting ``d`` whose ``l*(d)`` clears
    that cap, else ``d = 1``.  ``cap_binding`` marks a series whose chosen
    ``d`` is above its natural one, i.e. a ``d`` the cap rejected that the ADF
    would have accepted.

    ``eligible`` must name exactly the columns of ``levels``: a missing or an
    extra name is a ``ValueError``, never a silently dropped column.
    """
    columns = tuple(str(column) for column in levels.columns)
    if set(eligible) != set(columns) or len(eligible) != len(columns):
        missing = sorted(set(columns) - set(eligible))
        extra = sorted(set(eligible) - set(columns))
        raise ValueError(
            "eligible must cover exactly the columns of levels; "
            f"missing={missing}, extra={extra}"
        )

    history: dict[str, int] = {}
    reason: dict[str, str] = {}
    natural: dict[str, _Natural] = {}
    searched: list[str] = []
    for name in columns:
        values = levels[name].astype(float)
        history[name] = int(values.notna().sum())
        if name in ARM1_INFLATION_SERIES:
            reason[name] = "inflation_representation"
        elif not bool(eligible[name]):
            reason[name] = "ineligible"
        elif history[name] < MIN_HISTORY_MONTHS:
            reason[name] = "below_floor"
        else:
            reason[name] = "ok"
            searched.append(name)
            natural[name] = _natural(values, tau)

    # No searched series leaves every column on the d = 1 fallback; the cap is
    # still the DU-020 constant so a later freeze cannot silently change it.
    l_max = float(L_MAX) if searched else math.nan

    series: dict[str, dict[str, object]] = {}
    ranges: dict[str, list[float | None]] = {}
    below_one = 0
    cap_rejected_every_d = 0
    for name in columns:
        if name not in natural:
            series[name] = {
                "eligible": bool(eligible[name]),
                "reason": reason[name],
                "history_months": history[name],
                "d": 1.0,
                "l": 2,
                "natural_d": 1.0,
                "natural_l": 2,
                "cap_binding": False,
                "infeasible": [],
                "feasible": [],
                "adf_p": {},
                "feasible_range": [None, None],
            }
            continue
        result = natural[name]
        chosen = 1.0
        for d in D_GRID:
            p_value = result.adf_p.get(d)
            if p_value is None or not p_value < ADF_ALPHA:
                continue
            if len(ffd_weights(d, tau)) - 1 <= l_max:
                chosen = d
                break
        cap_binding = chosen > result.natural_d
        if cap_binding and chosen == 1.0:
            cap_rejected_every_d += 1
        if chosen < 1.0:
            below_one += 1
        feasible_range = _range_of(result.feasible)
        ranges[name] = feasible_range
        series[name] = {
            "eligible": True,
            "reason": "ok",
            "history_months": result.history_months,
            "d": chosen,
            "l": len(ffd_weights(chosen, tau)) - 1,
            "natural_d": result.natural_d,
            "natural_l": result.natural_l,
            "cap_binding": cap_binding,
            "infeasible": list(result.infeasible),
            "feasible": list(result.feasible),
            "adf_p": {str(d): p for d, p in result.adf_p.items()},
            "feasible_range": feasible_range,
        }

    headline: dict[str, object] = {
        "eligible": sum(1 for name in columns if bool(eligible[name])),
        "below_one": below_one,
        "predictors": sum(1 for name in columns if bool(eligible[name])),
        "cap_rejected_every_d": cap_rejected_every_d,
        "feasible_range": ranges,
    }
    return {
        "schema": FREEZE_SCHEMA,
        "tau": tau,
        "grid": list(D_GRID),
        "l_max": l_max,
        "rule": _RULE,
        "series": series,
        "headline": headline,
    }


def apply_arm2(
    levels: pd.DataFrame, arm1_applied: pd.DataFrame, config: Mapping[str, object]
) -> pd.DataFrame:
    """Arm 1's panel with the FFD-eligible ``d < 1`` columns replaced.

    ``levels`` is the already-represented panel (the log level for a ``dlog``
    series, the raw level for a ``diff`` series), ``arm1_applied`` is Arm 1's
    output for the same index and columns, and ``config`` is the freeze
    document.  Only a series that is both eligible and at ``d < 1`` is
    transformed, including ``d = 0`` which replaces Arm 1's difference with
    the represented level (Invariant 13 identity).  A name in
    :data:`ARM1_INFLATION_SERIES` is never replaced.  Every other column is Arm
    1's, bit for bit, because a ``d == 1`` series must not pick up an FFD
    burn-in.  Neither input is mutated — the result is a fresh frame.
    """
    if not levels.index.equals(arm1_applied.index):
        raise ValueError("levels and arm1_applied must share one index")
    if tuple(map(str, levels.columns)) != tuple(map(str, arm1_applied.columns)):
        raise ValueError("levels and arm1_applied must share the same columns")
    series = _series_of(config)
    labels = list(levels.columns)
    arm1_labels = list(arm1_applied.columns)
    transformed: list[tuple[object, pd.Series[float]]] = []
    for position, label in enumerate(labels):
        name = str(label)
        if name in ARM1_INFLATION_SERIES:
            continue
        entry = _entry_of(series, name)
        if _flag(entry, "eligible") and _number(entry, "d") < 1.0:
            transformed.append(
                (arm1_labels[position], ffd_series(levels[label].astype(float), _number(entry, "d")))
            )
    result = arm1_applied.copy()
    for column_label, column in transformed:
        result[column_label] = column
    return result


def absent_series(
    config: Mapping[str, object],
    observation_starts: Mapping[str, pd.Period],
    window_start: pd.Period,
) -> tuple[str, ...]:
    """The A-5/PR-4.5 trigger: series with no full FFD window at ``window_start``.

    A series is absent from a fold when the fold's first training month is before
    its observation start plus its own ``l`` **and** it is actually transformed
    (``eligible`` and ``d < 1``).  A series at ``d == 1``, ineligible or below the
    floor uses Arm 1's column, has no FFD lookback and is never absent.  The
    boundary is closed: ``window_start == start + l`` has a full window and is not
    absent.  Names come back sorted so a report cannot depend on config order.
    """
    series = _series_of(config)
    absent: list[str] = []
    for name in series:
        entry = _entry_of(series, name)
        if not _flag(entry, "eligible") or not _number(entry, "d") < 1.0:
            continue
        start = observation_starts.get(name)
        if start is None:
            raise ValueError(f"{name}: no observation start was supplied for a transformed series")
        if window_start < start + _count(entry, "l"):
            absent.append(name)
    return tuple(sorted(absent))


def invert_ffd_step(
    z_hat: float, lags: Sequence[float], weights: Sequence[float]
) -> float:
    """Undo one FFD observation: ``L_t = z_t - sum_{k>=1} w_k L_{t-k}``.

    ``weights[0]`` must be 1.  ``lags[0]`` is ``L_{t-1}``, ``lags[1]`` is
    ``L_{t-2}``, and so on; at least ``len(weights) - 1`` lags are required.
    No padding and no last-observation carry-forward.
    """
    if len(weights) < 1:
        raise ValueError("weights must include w_0")
    if abs(float(weights[0]) - 1.0) > 1e-12:
        raise ValueError("w_0 must be 1")
    need = len(weights) - 1
    if len(lags) < need:
        raise ValueError(f"invert needs {need} lags, got {len(lags)}")
    total = float(z_hat)
    for k in range(1, len(weights)):
        total -= float(weights[k]) * float(lags[k - 1])
    return total


def pi_h_from_log(level_hat: float, level_origin: float, horizon: int) -> float:
    """Registered π^h from two log-CPI levels: ``(1200/h)(L_{t+h} - L_t)``."""
    if isinstance(horizon, bool) or not isinstance(horizon, int) or horizon < 1:
        raise ValueError("horizon must be a positive integer")
    return (1200.0 / horizon) * (float(level_hat) - float(level_origin))


def extend_walk_panel(
    panel: pd.DataFrame,
    *,
    cpi: str,
    origin: pd.Period,
    extra_log_cpi: Mapping[pd.Period, float],
    d: float,
    tau: float = TAU,
) -> pd.DataFrame:
    """One walk step's feature frame: only CPI is extended; later predictor months are absent.

    Rows at or before ``origin`` are copied.  After ``origin``, every non-CPI
    column is NaN (no LOCF, no post-origin vintages).  CPI is the FFD at ``d``
    of the log-CPI path that is real through ``origin`` and inverted afterwards
    (``extra_log_cpi``).  ``panel[cpi]`` is the represented log CPI, not FFD.
    """
    if cpi not in panel.columns:
        raise ValueError(f"{cpi}: not a column of the walk panel")
    result = panel.copy()
    after = result.index > origin
    for column in result.columns:
        if str(column) != cpi:
            result.loc[after, column] = np.nan
    log_cpi = panel[cpi].astype(float).copy()
    for month, value in extra_log_cpi.items():
        if month <= origin:
            raise ValueError(f"{month}: extra log CPI must be strictly after the origin {origin}")
        log_cpi.loc[month] = float(value)  # type: ignore[call-overload]  # PeriodIndex label
    result[cpi] = ffd_series(log_cpi, d, tau)
    return result


def walk_arm2_h1(
    log_cpi_through_t: pd.Series[float],
    *,
    horizon: int,
    d: float,
    one_step: Callable[[pd.Series[float]], float],
    tau: float = TAU,
) -> tuple[float, float]:
    """Walk ``horizon`` one-step FFD forecasts from a single origin.

    ``log_cpi_through_t`` is origin-known log CPI, last index ``t``.  ``one_step``
    is given that series extended with inverted months and returns FFD at the
    next month.  Returns ``(L_{t+h}, π^h)``.  Does not see other nodes.
    """
    if isinstance(horizon, bool) or not isinstance(horizon, int) or horizon < 1:
        raise ValueError("horizon must be a positive integer")
    series = log_cpi_through_t.astype(float)
    if series.empty or bool(series.isna().iloc[-1]):
        raise ValueError("log CPI through the origin must end on a finite value")
    weights = ffd_weights(d, tau)
    origin = series.index[-1]
    path = {
        period: float(series.loc[period])
        for period in series.index
        if pd.notna(series.loc[period])
    }
    current = series.copy()
    for step in range(horizon):
        z_hat = float(one_step(current))
        next_month = origin + (step + 1)
        lags = []
        for lag in range(1, len(weights)):
            lag_month = next_month - lag
            if lag_month not in path:
                raise ValueError(f"invert at {next_month} is missing lag {lag_month}")
            lags.append(path[lag_month])
        level = invert_ffd_step(z_hat, lags, weights)
        path[next_month] = level
        current.loc[next_month] = level
    final_month = origin + horizon
    return path[final_month], pi_h_from_log(path[final_month], path[origin], horizon)
