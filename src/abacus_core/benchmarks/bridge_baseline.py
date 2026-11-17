"""Gasoline-oil bridge regression benchmark - Task 5.1.3 (PR-14.1, A-13).

Modularized from the notebook's own Phase-5 cell (which called this
``bridge_benchmark``/``bridge_origin_design`` inline) so Task 6a.2.4's tuning
registry (B1-B6, ``abacus_core.benchmarks.tuning.BRIDGE_CANDIDATES``) can fit
the same logic under different ``(ar_lags, market_lag_count)`` configurations,
not just the one the notebook originally hardcoded (``(0, 1, 2)``, one market
lag). The fitting rule itself is unchanged: training-only OLS per fold and
horizon, on origins up to ``last_label_eligible_origin``, with a missing or
rank-deficient design reported as a status rather than an invented forecast.

DEPENDENCY INJECTION, NOT A CLOSURE OVER NOTEBOOK GLOBALS
    ``monthly_history_asof`` and the series policy/vintage tables are explicit
    parameters, not notebook-module globals this function closes over (the
    notebook's own ``monthly_history_asof`` is itself a notebook-local
    helper, used unchanged here as an injected callable, so this module reads
    no file and is importable and testable independent of any notebook cell).

MARKET-LAG COUNT IS ONE NEW AXIS, NOT A REDESIGN
    The original design read each market series (``GASREGW``, ``DCOILWTICO``)
    at exactly one permitted lag. ``market_lag_count`` widens that to the
    first ``market_lag_count`` permitted monthly lags per market series,
    exactly as Section C.4's B2/B4/B6 register ("market-lag count 1/3 must
    mean one/three admissible monthly lag values consistently"); at
    ``market_lag_count=1`` this reproduces the original single-lag design
    bit for bit.
"""
from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import Protocol, cast

import numpy as np
import pandas as pd

from ..experiment_contracts import last_label_eligible_origin
from ..timing import FoldWindow

__all__ = ("DEFAULT_AR_LAGS", "DEFAULT_MARKET_LAG_COUNT", "MARKET_SERIES", "bridge_origin_design", "bridge_benchmark")

#: The original single-configuration design's own defaults, preserved as this
#: module's defaults so an unparameterized call reproduces it bit for bit.
DEFAULT_AR_LAGS: tuple[int, ...] = (0, 1, 2)
DEFAULT_MARKET_LAG_COUNT = 1

#: The two market series the bridge regresses on, in their fixed column order.
MARKET_SERIES: tuple[str, ...] = ("GASREGW", "DCOILWTICO")


class SeriesPolicy(Protocol):
    """Just the one field this module reads from a series' alignment policy."""

    def __getitem__(self, key: str) -> object: ...


#: ``(events_by_series, asof, policies, first_vintages, fallback) -> (wide_history, flags)``,
#: the notebook's own real-time history reader (D-044/D-001), injected rather than imported,
#: since it is itself a notebook-local helper this module must not duplicate or assume exists.
MonthlyHistoryAsOf = Callable[
    [Mapping[str, pd.DataFrame], pd.Timestamp, Mapping[str, SeriesPolicy], Mapping[str, pd.Timestamp], bool],
    tuple[pd.DataFrame, pd.DataFrame],
]


def bridge_origin_design(
    origin: pd.Timestamp,
    ar_lags: Sequence[int],
    *,
    events_by_series: Mapping[str, pd.DataFrame],
    policies: Mapping[str, SeriesPolicy],
    first_vintages: Mapping[str, pd.Timestamp],
    monthly_history_asof: MonthlyHistoryAsOf,
    market_lag_count: int = DEFAULT_MARKET_LAG_COUNT,
) -> tuple[dict[str, float], bool]:
    """Build one origin's predictor row from the history available at that origin.

    ``row`` always carries ``constant``, one ``cpi_change_lag_{lag}`` per ``ar_lags`` entry, and
    ``market_lag_count`` columns per :data:`MARKET_SERIES` member (``{series}_lag{k}``,
    ``k = 0 .. market_lag_count - 1``), each read at that series' own permitted reference month
    (``origin_month - L_s - k``) under its own publication lag, never filled when absent.
    """
    if (
        not ar_lags or len(set(ar_lags)) != len(ar_lags)
        or any(type(lag) is not int or lag < 0 for lag in ar_lags)
    ):
        raise ValueError("AR lags must be distinct nonnegative integers")
    if type(market_lag_count) is not int or market_lag_count < 1:
        raise ValueError("market_lag_count must be a positive integer")

    origin = pd.Timestamp(origin)
    origin_month = origin.to_period("M")
    series_ids = ("CPIAUCNS", *MARKET_SERIES)

    history, flags = monthly_history_asof(
        {sid: events_by_series[sid] for sid in series_ids}, origin, policies, first_vintages, True,
    )

    proxy_used = (
        bool(flags["vintage_proxy"].astype("boolean").fillna(False).any()) if len(flags) else False
    )

    history = history.loc[:origin_month]
    row: dict[str, float] = {"constant": 1.0}

    if history.empty:
        for lag in ar_lags:
            row[f"cpi_change_lag_{lag}"] = np.nan
        for series in MARKET_SERIES:
            for k in range(market_lag_count):
                row[f"{series}_lag{k}"] = np.nan
        return row, proxy_used

    monthly_grid = pd.period_range(history.index.min(), origin_month, freq="M")
    history = history.reindex(monthly_grid)

    cpi = history["CPIAUCNS"].astype(float)
    if (cpi.dropna() <= 0).any():
        raise ValueError("CPI levels must be positive")

    monthly_inflation = 1200.0 * cast("pd.Series[float]", np.log(cpi)).diff()
    available_cpi = cpi.dropna()

    if available_cpi.empty:
        for lag in ar_lags:
            row[f"cpi_change_lag_{lag}"] = np.nan
    else:
        latest_reference_month = available_cpi.index[-1]
        for lag in ar_lags:
            row[f"cpi_change_lag_{lag}"] = monthly_inflation.get(latest_reference_month - lag, np.nan)

    # The history helper already applies each series' publication lag; read the permitted
    # reference month, and market_lag_count - 1 months before it, without filling any gap.
    for series in MARKET_SERIES:
        permitted_month = origin_month - cast(int, policies[series]["L_s"])
        for k in range(market_lag_count):
            row[f"{series}_lag{k}"] = float(history[series].get(permitted_month - k, np.nan))

    return row, proxy_used


def bridge_benchmark(
    target_frames: Mapping[int, pd.DataFrame],
    folds_by_horizon: Mapping[int, Sequence[FoldWindow]],
    *,
    events_by_series: Mapping[str, pd.DataFrame],
    policies: Mapping[str, SeriesPolicy],
    first_vintages: Mapping[str, pd.Timestamp],
    monthly_history_asof: MonthlyHistoryAsOf,
    ar_lags: Sequence[int] = DEFAULT_AR_LAGS,
    market_lag_count: int = DEFAULT_MARKET_LAG_COUNT,
) -> dict[int, pd.DataFrame]:
    """Fit training-only OLS models per fold and horizon, and predict every held-out origin.

    One row per ``(fold_id, origin)`` per horizon, with columns ``fold_id``, ``horizon_m``,
    ``origin``, ``target_value``, ``bridge_forecast``, ``training_rows``, ``training_proxy_rows``,
    ``predictor_proxy_used`` and ``status`` (``"predicted"``, ``"missing_predictors"``,
    ``"rank_deficient_training"`` or ``"insufficient_training"``), unchanged from the original
    single-configuration design: the only new behavior is what :func:`bridge_origin_design`
    reads when ``ar_lags``/``market_lag_count`` differ from this module's own defaults.
    """
    output: dict[int, pd.DataFrame] = {}
    design_cache: dict[pd.Timestamp, dict[str, float]] = {}
    proxy_cache: dict[pd.Timestamp, bool] = {}

    for horizon_m, folds in folds_by_horizon.items():
        target = target_frames[horizon_m].copy()
        target["origin"] = pd.to_datetime(target["origin"])
        if target["origin"].duplicated().any():
            raise ValueError("Duplicate target origins")
        target = target.set_index("origin")
        records = []

        for fold in folds:
            grid = pd.DatetimeIndex(fold.month_ends)
            train_origins = grid[list(fold.train_positions)]
            test_origins = grid[list(fold.test_positions)]

            bound = last_label_eligible_origin(fold, horizon_m)
            train_origins = train_origins[train_origins <= bound]
            assert train_origins.intersection(test_origins).empty

            for origin in train_origins.union(test_origins):
                if origin not in design_cache:
                    predictors, proxy_used = bridge_origin_design(
                        origin, ar_lags,
                        events_by_series=events_by_series, policies=policies,
                        first_vintages=first_vintages, monthly_history_asof=monthly_history_asof,
                        market_lag_count=market_lag_count,
                    )
                    design_cache[origin] = predictors
                    proxy_cache[origin] = proxy_used

            train_x = pd.DataFrame([design_cache[origin] for origin in train_origins], index=train_origins)
            train_y = target.reindex(train_origins)

            eligible = (
                np.isfinite(train_x.to_numpy(dtype=float)).all(axis=1)
                & np.isfinite(train_y["target_value"].to_numpy(dtype=float))
                & (pd.to_datetime(train_y["target_known_at"]) <= fold.test_start).to_numpy()
            )

            fitted_origins = train_x.index[eligible]
            assert fitted_origins.isin(train_origins).all()
            assert (fitted_origins <= bound).all()
            assert (pd.to_datetime(train_y.loc[eligible, "target_known_at"]) <= fold.test_start).all()

            x = train_x.loc[eligible].to_numpy(dtype=float)
            y = train_y.loc[eligible, "target_value"].to_numpy(dtype=float)

            enough_rows = len(y) > train_x.shape[1]
            full_rank = enough_rows and np.linalg.matrix_rank(x) == train_x.shape[1]
            coefficients = np.linalg.lstsq(x, y, rcond=None)[0] if full_rank else None
            training_proxy_rows = sum(proxy_cache[origin] for origin in fitted_origins)

            for origin in test_origins:
                predictor_vector = np.array(
                    [design_cache[origin][column] for column in train_x.columns], dtype=float,
                )
                forecast = np.nan
                status = "insufficient_training"
                if enough_rows and not full_rank:
                    status = "rank_deficient_training"
                elif full_rank:
                    status = "missing_predictors"
                    if np.isfinite(predictor_vector).all():
                        assert coefficients is not None
                        forecast = float(predictor_vector @ coefficients)
                        status = "predicted"

                records.append({
                    "fold_id": fold.fold_id, "horizon_m": horizon_m, "origin": origin,
                    "target_value": target.loc[origin, "target_value"],
                    "bridge_forecast": forecast, "training_rows": len(y),
                    "training_proxy_rows": training_proxy_rows,
                    "predictor_proxy_used": proxy_cache[origin], "status": status,
                })

        output[horizon_m] = pd.DataFrame(records)

    return output
