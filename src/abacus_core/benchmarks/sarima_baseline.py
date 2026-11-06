"""Univariate SARIMA CPI benchmark — Task 5.1.1 (PR-14.1, A-13).

"SARIMA | Univariate, no exogenous regressors | The proposal's original
classical baseline." Mandatory at every horizon, on the same OOS folds,
vintages and target object as every other benchmark (A-13). The model's
PARAMETERS are fit once per fold, on the log CPI level up to the fold's
training cutoff, and never re-estimated inside the test block (PR-3.3's
re-estimation cadence, which Amendment 3 item 6 moved from annual to
quarterly; "annual parameter re-estimation" is no longer PR-3.3's wording and
the row now reads "Quarterly re-estimation, monthly origins, monthly vintage
slicing"). Fitting once per fold and holding the parameters across the fold's
test block is what the row requires at either cadence, so nothing here moves.
Its STATE is a different matter: at each
test origin, ``predict`` first folds in whatever released CPI history has
accumulated since the last origin — real values, not forecasts — before
reading that origin's own pair of forecast points off the model's current
state (PR-3.3's "monthly information updates", PR-14.5's common-information
requirement). The origin's own month and everything after it are always
forecast, never an actual value, no matter how long ago it was released:
mixing a real value into one endpoint and a forecast into the other would
silently leak information into "beating SARIMA" and make the comparison
meaningless (PR-1.5's benchmark-panel rationale).

TARGET FORMULA MATCHES PR-2.1 EXACTLY
    pi^h_t = (1200/h)[ln P_hat_(t+h) - ln P_hat_t], both terms read from the
    same ``get_forecast`` call made at that origin's walk step. This is the
    identical transform Task 3.1.2's Granger target and every other
    benchmark in A-13's table use; a different formula here would make MASE
    comparisons across the benchmark panel invalid.

ORDER IS AN ORDINARY DEFAULT, NOT A LOCKED VALUE
    PR-14.1 fixes which benchmarks exist and their evaluation protocol, not
    a specific (p, d, q)(P, D, Q, s). The (1, 1, 1)(0, 1, 1, 12) default
    here is the conventional "airline model" starting point for monthly,
    NSA (seasonal) price data; callers may pass another order.

A NON-CONVERGED OR EXPLOSIVE FIT RAISES, IT DOES NOT SCORE SILENTLY
    ``fit`` enforces stationarity and invertibility (statsmodels' own
    defaults) and additionally checks the optimizer's own convergence flag
    and the fitted AR/MA roots directly, rather than only checking that the
    resulting forecasts are finite. A retry or fallback policy for a fold
    that fails this check is an open, explicit team decision (which order
    to retry with, whether to drop or flag the fold); this module does not
    guess one, so a failing fold is surfaced as a raised ``ContractViolation``
    for the caller to record, not a silently accepted explosive forecast.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np
from numpy.typing import NDArray
import pandas as pd
from statsmodels.tsa.statespace.sarimax import SARIMAX

from ..experiment_contracts import ContractViolation, Forecast
from ..timing import FoldWindow

__all__ = ("DEFAULT_ORDER", "DEFAULT_SEASONAL_ORDER", "SARIMABenchmark")

#: The "airline model" starting point for monthly NSA price data. Not a
#: locked value; PR-14.1 fixes the benchmark's existence and protocol only.
DEFAULT_ORDER: tuple[int, int, int] = (1, 1, 1)
DEFAULT_SEASONAL_ORDER: tuple[int, int, int, int] = (0, 1, 1, 12)


class _FittedSARIMAX(Protocol):
    """Just the calls and fields this module reads, so a dataclass field
    needs no annotation reaching into statsmodels' own (unstubbed) result
    classes.
    """

    mle_retvals: dict[str, object]
    arroots: NDArray[np.complex128]
    maroots: NDArray[np.complex128]

    def get_forecast(self, steps: int) -> "_ForecastResults": ...

    def append(self, endog: NDArray[np.float64], *, refit: bool) -> "_FittedSARIMAX": ...


class _ForecastResults(Protocol):
    predicted_mean: NDArray[np.float64]


def _assert_fit_is_stable(fitted: _FittedSARIMAX, fold: FoldWindow, horizon: int) -> None:
    """Fail loudly rather than silently score a non-converged or explosive fit.

    Warning suppression and a finite-forecast check are not a validity
    check: an explosive, non-converged fit still produces finite numbers.
    """
    converged = bool(fitted.mle_retvals.get("converged", False))
    if not converged:
        raise ContractViolation(
            f"fold {fold.fold_id} h={horizon}: SARIMA optimizer did not converge "
            f"(mle_retvals={fitted.mle_retvals})"
        )
    for label, raw_roots in (("AR", fitted.arroots), ("MA", fitted.maroots)):
        roots = np.asarray(raw_roots)
        if roots.size and not bool(np.all(np.abs(roots) > 1.0)):
            raise ContractViolation(
                f"fold {fold.fold_id} h={horizon}: fitted {label} root(s) inside or on "
                f"the unit circle ({label.lower()}roots={roots.tolist()}); the fitted "
                f"process is not stationary/invertible"
            )


@dataclass(frozen=True)
class SARIMABenchmark:
    """One fitted model for one ``(fold, horizon)``. ``model_id`` is ``"sarima_univariate"``."""

    fold: FoldWindow
    horizon: int
    model: _FittedSARIMAX
    cpi_level: NDArray[np.float64]
    cpi_known_at: tuple[pd.Timestamp, ...]
    seed: int

    MODEL_ID = "sarima_univariate"
    ARM = "benchmark"

    @classmethod
    def fit(
        cls,
        fold: FoldWindow,
        horizon: int,
        cpi_level: pd.Series[float],
        cpi_known_at: pd.Series[pd.Timestamp],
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
        ``cpi_known_at`` is each position's own release timestamp, read by
        ``predict`` to decide which already-disclosed months to fold into
        the model's state at each test origin; parameter estimation here
        still reads nothing past ``train_end``.
        """
        if len(cpi_level) != len(fold.month_ends) or len(cpi_known_at) != len(fold.month_ends):
            raise ContractViolation(
                "cpi_level and cpi_known_at must have one row per fold.month_ends position"
            )

        train_positions = np.asarray(fold.train_positions, dtype=np.intp)
        train_values = cpi_level.iloc[train_positions].to_numpy(dtype=float)
        if not np.isfinite(train_values).all() or (train_values <= 0.0).any():
            raise ContractViolation(
                f"fold {fold.fold_id} h={horizon}: cpi_level training rows must be "
                f"finite and strictly positive to take logs"
            )

        model = SARIMAX(
            np.log(train_values),
            order=order,
            seasonal_order=seasonal_order,
            enforce_stationarity=True,
            enforce_invertibility=True,
        )
        fitted = model.fit(disp=False)
        _assert_fit_is_stable(fitted, fold, horizon)
        return cls(
            fold=fold,
            horizon=horizon,
            model=fitted,
            cpi_level=cpi_level.to_numpy(dtype=float),
            cpi_known_at=tuple(pd.Timestamp(value) for value in cpi_known_at),
            seed=seed,
        )

    def predict(self) -> list[Forecast]:
        """One ``Forecast`` per the fold's test origins, walking the state forward origin by origin.

        At each origin, every position strictly between the last update and
        this origin whose ``cpi_known_at`` is at or before this origin gets
        folded into the state via ``append(..., refit=False)`` — the actual
        released level, with the same fixed parameters from ``fit``. Both
        ``ln P_hat_t`` and ``ln P_hat_(t+h)`` then come from the one
        ``get_forecast`` call made from that updated state — never a mix of
        an actual value and a forecast at the two endpoints, and the
        origin's own month is never one of the appended positions, however
        long ago it was released.
        """
        train_end_position = self.fold.train_positions[-1]
        current_model = self.model
        last_appended_position = train_end_position
        forecasts = []
        for origin, origin_position in zip(self.fold.test_origins, self.fold.test_positions):
            new_positions = [
                position for position in range(last_appended_position + 1, origin_position)
                if self.cpi_known_at[position] <= origin
            ]
            if new_positions:
                new_values = self.cpi_level[new_positions]
                if not np.isfinite(new_values).all() or (new_values <= 0.0).any():
                    raise ContractViolation(
                        f"fold {self.fold.fold_id} h={self.horizon}: a released cpi_level "
                        f"value at position(s) {new_positions} is not finite and strictly "
                        f"positive"
                    )
                current_model = current_model.append(np.log(new_values), refit=False)
                last_appended_position = new_positions[-1]

            steps = origin_position + self.horizon - last_appended_position
            if steps < 1:
                raise ContractViolation(
                    f"fold {self.fold.fold_id} h={self.horizon}: nothing to forecast at "
                    f"origin {origin.date()}"
                )
            path = np.asarray(current_model.get_forecast(steps=steps).predicted_mean, dtype=float)
            start = float(path[origin_position - last_appended_position - 1])
            end = float(path[origin_position + self.horizon - last_appended_position - 1])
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
