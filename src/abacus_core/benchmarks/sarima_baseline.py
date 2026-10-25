"""Univariate SARIMA CPI benchmark — Task 5.1.1 (PR-14.1, A-13).

"SARIMA | Univariate, no exogenous regressors | The proposal's original
classical baseline." Mandatory at every horizon, on the same OOS folds,
vintages and target object as every other benchmark (A-13). Unlike the
matched-RW/AO/seasonal-naive rules in the same benchmark table, this one is
a genuine multi-step-ahead forecast: the model is fit once per fold, on the
log CPI level up to the fold's training cutoff, and the whole test block is
read off one forecast path — there is no per-origin refit and no real CPI
value injected partway through, which is what makes "beating SARIMA"
mean something (PR-1.5's benchmark-panel rationale).

TARGET FORMULA MATCHES PR-2.1 EXACTLY
    pi^h_t = (1200/h)[ln P_hat_(t+h) - ln P_hat_t], both terms read from the
    same forecast path. This is the identical transform Task 3.1.2's Granger
    target and every other benchmark in A-13's table use; a different
    formula here would make MASE comparisons across the benchmark panel
    invalid.

ORDER IS AN ORDINARY DEFAULT, NOT A LOCKED VALUE
    PR-14.1 fixes which benchmarks exist and their evaluation protocol, not
    a specific (p, d, q)(P, D, Q, s). The (1, 1, 1)(0, 1, 1, 12) default
    here is the conventional "airline model" starting point for monthly,
    NSA (seasonal) price data; callers may pass another order.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np
from numpy.typing import NDArray
import pandas as pd
# statsmodels ships no py.typed marker or stubs; scoped to this one import.
from statsmodels.tsa.statespace.sarimax import SARIMAX  # type: ignore[import-untyped]

from ..experiment_contracts import ContractViolation, Forecast
from ..timing import FoldWindow

__all__ = ("DEFAULT_ORDER", "DEFAULT_SEASONAL_ORDER", "SARIMABenchmark")

#: The "airline model" starting point for monthly NSA price data. Not a
#: locked value; PR-14.1 fixes the benchmark's existence and protocol only.
DEFAULT_ORDER: tuple[int, int, int] = (1, 1, 1)
DEFAULT_SEASONAL_ORDER: tuple[int, int, int, int] = (0, 1, 1, 12)


class _FittedSARIMAX(Protocol):
    """Just the one call this module makes, so a dataclass field needs no
    annotation reaching into statsmodels' own (unstubbed) result classes.
    """

    def get_forecast(self, steps: int) -> "_ForecastResults": ...


class _ForecastResults(Protocol):
    predicted_mean: NDArray[np.float64]


@dataclass(frozen=True)
class SARIMABenchmark:
    """One fitted model for one ``(fold, horizon)``. ``model_id`` is ``"sarima_univariate"``."""

    fold: FoldWindow
    horizon: int
    model: _FittedSARIMAX
    seed: int

    MODEL_ID = "sarima_univariate"
    ARM = "benchmark"

    @classmethod
    def fit(
        cls,
        fold: FoldWindow,
        horizon: int,
        cpi_level: pd.Series[float],
        *,
        seed: int = 0,
        order: tuple[int, int, int] = DEFAULT_ORDER,
        seasonal_order: tuple[int, int, int, int] = DEFAULT_SEASONAL_ORDER,
    ) -> "SARIMABenchmark":
        """Fit on the fold's training rows only: the log CPI level up to ``train_end``.

        No ``last_label_eligible_origin`` bound is needed here, unlike the
        cross-sectional Granger/XGBoost benchmarks: this is a single
        univariate series fit once on positions already bounded by the
        fold's purge/embargo gap, not a per-row forward-label regression.
        Forecasting then starts strictly after ``train_end``, so nothing
        in the gap or the test block ever reaches the fit.
        """
        if len(cpi_level) != len(fold.month_ends):
            raise ContractViolation("cpi_level must have one row per fold.month_ends position")

        train_positions = np.asarray(fold.train_positions, dtype=np.intp)
        values = cpi_level.iloc[train_positions].to_numpy(dtype=float)
        if not np.isfinite(values).all() or (values <= 0.0).any():
            raise ContractViolation(
                f"fold {fold.fold_id} h={horizon}: cpi_level training rows must be "
                f"finite and strictly positive to take logs"
            )

        model = SARIMAX(
            np.log(values),
            order=order,
            seasonal_order=seasonal_order,
            enforce_stationarity=False,
            enforce_invertibility=False,
        )
        fitted = model.fit(disp=False)
        return cls(fold=fold, horizon=horizon, model=fitted, seed=seed)

    def predict(self) -> list[Forecast]:
        """One ``Forecast`` per the fold's test origins, read off one forecast path.

        Both ``ln P_hat_t`` and ``ln P_hat_(t+h)`` come from the same
        ``get_forecast`` call made here — never a mix of a forecast value
        and an actual one, which would silently leak real data into what is
        supposed to be a pure multi-step-ahead test.
        """
        train_end_position = self.fold.train_positions[-1]
        last_needed_position = self.fold.test_positions[-1] + self.horizon
        steps = last_needed_position - train_end_position
        if steps < 1:
            raise ContractViolation(
                f"fold {self.fold.fold_id} h={self.horizon}: nothing to forecast"
            )
        path = np.asarray(self.model.get_forecast(steps=steps).predicted_mean, dtype=float)

        def log_level_at(position: int) -> float:
            offset = position - train_end_position - 1
            if not 0 <= offset < len(path):
                raise ContractViolation(
                    f"fold {self.fold.fold_id} h={self.horizon}: position {position} "
                    f"is outside the forecast path"
                )
            return float(path[offset])

        forecasts = []
        for origin, position in zip(self.fold.test_origins, self.fold.test_positions):
            start = log_level_at(position)
            end = log_level_at(position + self.horizon)
            value = (1200.0 / self.horizon) * (end - start)
            forecasts.append(Forecast(
                fold=self.fold,
                origin=origin,
                horizon=self.horizon,
                target_date=origin + pd.offsets.MonthEnd(self.horizon),
                model_id=self.MODEL_ID,
                arm=self.ARM,
                seed=self.seed,
                value=value,
                target_object=Forecast.FROZEN_TARGET_OBJECT,
            ))
        return forecasts
