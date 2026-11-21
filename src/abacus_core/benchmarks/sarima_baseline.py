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
    here is S2, the project's existing default; the airline rule is S1
    ``(0, 1, 1)(0, 1, 1, 12)``. Callers may pass another order.

A NON-CONVERGED, EXPLOSIVE OR NON-FINITE FIT RAISES, IT DOES NOT SCORE SILENTLY
    ``fit`` enforces stationarity and invertibility (statsmodels' own
    defaults) and accepts only what C.5 (DU-009) lists: the optimizer's own
    convergence flag, fitted AR/MA roots outside the unit circle, checked
    directly, and a finite horizon-step forecast. A finite forecast alone is
    not enough, since an explosive, non-converged fit still produces finite
    numbers. ``fit`` itself raises a ``ContractViolation``; the C.5 ladder
    and its labelled airline fallback (``fit_with_ladder``,
    ``select_order_by_aicc``) record that as a failed rung.
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
import math
from typing import Protocol

import numpy as np
from numpy.typing import NDArray
import pandas as pd
from statsmodels.tsa.statespace.sarimax import SARIMAX

from ..experiment_contracts import ContractViolation, Forecast
from ..timing import FoldWindow

__all__ = (
    "DEFAULT_ORDER", "DEFAULT_SEASONAL_ORDER", "SARIMABenchmark",
    "AICC_METHOD_LADDER", "AICC_METHOD_MAXITER", "LADDER_START", "AicSearchAttempt",
    "AicOrderRecord", "SarimaOrderSearchResult",
    "iter_aicc_candidate_orders", "select_order_by_aicc", "fit_with_ladder", "asof_cpi_inputs",
)

#: S2 ``(1, 1, 1)(0, 1, 1, 12)``, the project's existing default. Not the
#: airline rule (that is S1) and not a locked value; PR-14.1 fixes the
#: benchmark's existence and protocol only.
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
    aicc: float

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


def _assert_forecast_is_finite(fitted: _FittedSARIMAX, fold: FoldWindow, horizon: int) -> None:
    """A stable fit that cannot forecast a finite horizon-step path is still a failure (C.5)."""
    path = np.asarray(fitted.get_forecast(steps=horizon).predicted_mean, dtype=float)
    if path.size < horizon or not bool(np.isfinite(path).all()):
        raise ContractViolation(
            f"fold {fold.fold_id} h={horizon}: the fitted model's forecast is not finite"
        )


def asof_cpi_inputs(
    fold: FoldWindow,
    cpi_level: pd.Series[float],
    cpi_known_at: pd.Series[pd.Timestamp],
    asof_levels: Callable[[pd.Timestamp], pd.Series[float]],
) -> tuple[pd.Series[float], pd.Series[pd.Timestamp]]:
    """Re-read ``cpi_level`` as the other benchmarks see it: as-of levels, not first release (DU-011).

    ``asof_levels(date)`` returns the CPI level per reference month (a monthly
    ``PeriodIndex``) as known on ``date``. Estimation positions take the
    snapshot at ``fold.test_start``, the information set the fold's other
    as-of panels use. Each position ``predict`` later folds into the state is
    taken from the snapshot at the origin that folds it in, with the same
    release gate and walk as ``SARIMABenchmark.predict``, so a revision known
    by then is used and a later one is not. A month a snapshot lacks keeps its
    ``cpi_level`` value. ``cpi_known_at`` is returned unchanged.
    """
    periods = pd.PeriodIndex(fold.month_ends, freq="M")
    level = cpi_level.to_numpy(dtype=float).copy()

    def overlay(snapshot: pd.Series[float], positions: list[int] | tuple[int, ...]) -> None:
        for position in positions:
            value = snapshot.get(periods[position], np.nan)
            if np.isfinite(value):
                level[position] = value

    overlay(asof_levels(fold.test_start), fold.train_positions)
    last_appended = fold.train_positions[-1]
    for origin, origin_position in zip(fold.test_origins, fold.test_positions):
        released = [
            position for position in range(last_appended + 1, origin_position)
            if cpi_known_at.iloc[position] <= origin
        ]
        if released:
            overlay(asof_levels(origin), released)
            last_appended = released[-1]
    return pd.Series(level, index=cpi_level.index), cpi_known_at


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
        method: str | None = None,
        maxiter: int | None = None,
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
        if method is None:
            fitted = model.fit(disp=False)
        elif maxiter is None:
            fitted = model.fit(disp=False, method=method)
        else:
            fitted = model.fit(disp=False, method=method, maxiter=maxiter)
        _assert_fit_is_stable(fitted, fold, horizon)
        _assert_forecast_is_finite(fitted, fold, horizon)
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


#: L-BFGS, then Nelder-Mead, then Powell (Section C.5's fit ladder). A later method in the
#: ladder is tried only when an earlier one fails to produce a stable, converged fit.
AICC_METHOD_LADDER: tuple[str, ...] = ("lbfgs", "nm", "powell")

#: C.5's "controlled starting conventions": every rung starts cold, from statsmodels' own
#: deterministic default parameters, at both stages. ``_walk_ladder`` is the only rung loop,
#: so a warm start (each rung from the previous rung's estimates) would change it alone.
LADDER_START = "model default"

#: Section C.5's fixed numerical policy: L-BFGS with 200 iterations, then Nelder-Mead with
#: 1000, then Powell with 1000. Shared with ``abacus_core.tuning.benchmarks.NUMERICAL_POLICY``
#: (the 6a.EXE path), which imports this mapping rather than redeclaring it, so the two SARIMA
#: S4 implementations cannot silently drift onto different optimizer iteration caps (C2, HTM3
#: review of PR #217).
AICC_METHOD_MAXITER: dict[str, int] = {"lbfgs": 200, "nm": 1000, "powell": 1000}

#: Section C.5's 72-order AICc search grid: p, q in {0,1,2}; P, Q in {0,1}; d = 1; D in {0,1};
#: seasonal period 12. 3 * 3 * 2 * 2 * 2 = 72 orders.
_AICC_PQ_RANGE: tuple[int, ...] = (0, 1, 2)
_AICC_SEASONAL_RANGE: tuple[int, ...] = (0, 1)
_AICC_D = 1
_AICC_SEASONAL_PERIOD = 12


def iter_aicc_candidate_orders() -> tuple[tuple[tuple[int, int, int], tuple[int, int, int, int]], ...]:
    """The 72 ``(order, seasonal_order)`` pairs Section C.5's S4 search tries, in a fixed order.

    The fixed order is itself the tie-break: :func:`select_order_by_aicc` keeps the first
    minimum-AICc order it sees, so ties resolve to the lexicographically earliest
    ``(p, d, q, P, D, Q, s)`` tuple this function yields -- the same key
    ``abacus_core.tuning.benchmarks.order_key`` computes for the registered family, so an exact
    tie picks the same order on either path (HTM3 review of PR #217, M4: the nesting here
    previously compared Q before D, disagreeing with the registered P, D, Q priority).
    """
    orders = []
    for p in _AICC_PQ_RANGE:
        for q in _AICC_PQ_RANGE:
            for seasonal_p in _AICC_SEASONAL_RANGE:
                for seasonal_d in _AICC_SEASONAL_RANGE:
                    for seasonal_q in _AICC_SEASONAL_RANGE:
                        orders.append((
                            (p, _AICC_D, q),
                            (seasonal_p, seasonal_d, seasonal_q, _AICC_SEASONAL_PERIOD),
                        ))
    return tuple(orders)


@dataclass(frozen=True)
class AicSearchAttempt:
    """One ``(order, seasonal_order, method)`` attempt in the AICc search, successful or not."""

    order: tuple[int, int, int]
    seasonal_order: tuple[int, int, int, int]
    method: str
    converged: bool
    detail: str


@dataclass(frozen=True)
class AicOrderRecord:
    """One searched order: the ladder rungs tried, its AICc, and whether it is admissible.

    A searched order is admissible when a rung fitted and its AICc is finite, so it can be
    ranked. The airline fallback is not ranked, so it is admissible once a rung fits.
    """

    order: tuple[int, int, int]
    seasonal_order: tuple[int, int, int, int]
    aicc: float | None
    admissible: bool
    detail: str
    attempts: tuple[AicSearchAttempt, ...]


@dataclass(frozen=True)
class SarimaOrderSearchResult:
    """The winning S4 fit, the flat attempt log, and one record per order that was tried."""

    benchmark: SARIMABenchmark
    order: tuple[int, int, int]
    seasonal_order: tuple[int, int, int, int]
    aicc: float
    attempts: tuple[AicSearchAttempt, ...]
    candidates: tuple[AicOrderRecord, ...]


def select_order_by_aicc(
    fold: FoldWindow,
    horizon: int,
    cpi_level: pd.Series[float],
    cpi_known_at: pd.Series[pd.Timestamp],
    *,
    fallback_order: tuple[int, int, int],
    fallback_seasonal_order: tuple[int, int, int, int],
    seed: int = 0,
    candidate_orders: tuple[tuple[tuple[int, int, int], tuple[int, int, int, int]], ...] | None = None,
    method_ladder: tuple[str, ...] = AICC_METHOD_LADDER,
    method_maxiter: dict[str, int] = AICC_METHOD_MAXITER,
) -> SarimaOrderSearchResult:
    """Section C.5's S4: per-fold, training-only AICc search over the 72-order grid.

    For each candidate order, walks the one C.5 ladder (``_walk_ladder``) and keeps the first
    method ``SARIMABenchmark.fit`` accepts (convergence, stable roots, a finite forecast). An
    order where every method fails is excluded, not retried further, and so is an order that
    fits with a non-finite AICc, which cannot be ranked. Among the rest, the lowest AICc
    wins; an exact AICc tie keeps whichever order :func:`iter_aicc_candidate_orders` yields first (a fixed lexicographic
    tie-break, the same order ``tuning.benchmarks.rank_aicc`` uses). If every searched order
    fails, the named fallback is itself walked through the same ladder and the substitution
    is labelled in the attempt log; a failure of that ladder still raises. The fallback is a
    fixed order, not a ranked one, so its own AICc need not be finite.

    ``fallback_order`` and ``fallback_seasonal_order`` are required and have no default.
    C.5 registers the fallback as the S1 airline rule (``SARIMA_FALLBACK_RULE``). A local
    default here is how this function came to substitute S2's order while its log said
    "airline" (review of #222).

    This is the one S4 implementation. ``tuning.benchmarks.sarima_order_selection`` calls it
    and maps :attr:`SarimaOrderSearchResult.candidates` into its own trace.
    """
    orders = candidate_orders if candidate_orders is not None else iter_aicc_candidate_orders()
    attempts: list[AicSearchAttempt] = []
    candidates: list[AicOrderRecord] = []
    best: tuple[float, tuple[int, int, int], tuple[int, int, int, int], SARIMABenchmark] | None = None
    for order, seasonal_order in orders:
        fitted, order_attempts, failure = _walk_ladder(
            fold, horizon, cpi_level, cpi_known_at, order=order, seasonal_order=seasonal_order,
            seed=seed, method_ladder=method_ladder, method_maxiter=method_maxiter,
        )
        attempts.extend(order_attempts)
        if fitted is None:
            candidates.append(AicOrderRecord(
                order, seasonal_order, None, False,
                "every ladder rung failed: " + failure, tuple(order_attempts),
            ))
            continue
        aicc = float(fitted.model.aicc)
        if not math.isfinite(aicc):
            # Unrankable, so excluded: `aicc < nan` is never true, so a NaN `best` would win.
            candidates.append(AicOrderRecord(
                order, seasonal_order, aicc, False, f"AICc is not finite ({aicc!r})",
                tuple(order_attempts),
            ))
            continue
        candidates.append(AicOrderRecord(
            order, seasonal_order, aicc, True, "", tuple(order_attempts),
        ))
        if best is None or aicc < best[0]:
            best = (aicc, order, seasonal_order, fitted)
    if best is None:
        fallback, fallback_attempts, failure = _walk_ladder(
            fold, horizon, cpi_level, cpi_known_at,
            order=fallback_order, seasonal_order=fallback_seasonal_order,
            seed=seed, method_ladder=method_ladder, method_maxiter=method_maxiter,
        )
        if fallback is None:
            raise ContractViolation(
                "airline fallback failed under every method in the ladder: " + failure
            )
        marker = AicSearchAttempt(
            fallback_order, fallback_seasonal_order, "fallback", True,
            "airline fallback: no searched order fitted with a finite AICc",
        )
        fallback_attempts.append(marker)
        attempts.extend(fallback_attempts)
        aicc = float(fallback.model.aicc)
        candidates.append(AicOrderRecord(
            fallback_order, fallback_seasonal_order, aicc, True, marker.detail,
            tuple(fallback_attempts),
        ))
        return SarimaOrderSearchResult(
            fallback, fallback_order, fallback_seasonal_order, aicc,
            tuple(attempts), tuple(candidates),
        )
    aicc, order, seasonal_order, benchmark = best
    return SarimaOrderSearchResult(
        benchmark, order, seasonal_order, aicc, tuple(attempts), tuple(candidates),
    )


def _walk_ladder(
    fold: FoldWindow,
    horizon: int,
    cpi_level: pd.Series[float],
    cpi_known_at: pd.Series[pd.Timestamp],
    *,
    order: tuple[int, int, int],
    seasonal_order: tuple[int, int, int, int],
    seed: int,
    method_ladder: tuple[str, ...],
    method_maxiter: dict[str, int],
) -> tuple[SARIMABenchmark | None, list[AicSearchAttempt], str]:
    """C.5's ladder, the one rung loop at every stage: the first accepted rung, or every
    failed rung and the last error.

    Each rung starts from ``LADDER_START`` and is accepted by ``SARIMABenchmark.fit``'s own
    checks (convergence, stable roots, a finite forecast). A failed rung is recorded, never
    raised; ``ContractViolation`` is a ``ValueError``, so ``fit``'s refusals land here with
    statsmodels' own errors.
    """
    attempts: list[AicSearchAttempt] = []
    failure = ""
    for method in method_ladder:
        try:
            benchmark = SARIMABenchmark.fit(
                fold, horizon, cpi_level, cpi_known_at, seed=seed,
                order=order, seasonal_order=seasonal_order, method=method,
                maxiter=method_maxiter.get(method),
            )
        except (ValueError, ArithmeticError, RuntimeError, np.linalg.LinAlgError) as exc:
            failure = str(exc)
            attempts.append(AicSearchAttempt(order, seasonal_order, method, False, failure))
            continue
        attempts.append(AicSearchAttempt(order, seasonal_order, method, True, ""))
        return benchmark, attempts, ""
    return None, attempts, failure


def fit_with_ladder(
    fold: FoldWindow,
    horizon: int,
    cpi_level: pd.Series[float],
    cpi_known_at: pd.Series[pd.Timestamp],
    *,
    order: tuple[int, int, int],
    seasonal_order: tuple[int, int, int, int],
    fallback_order: tuple[int, int, int],
    fallback_seasonal_order: tuple[int, int, int, int],
    seed: int = 0,
    method_ladder: tuple[str, ...] = AICC_METHOD_LADDER,
    method_maxiter: dict[str, int] = AICC_METHOD_MAXITER,
) -> tuple["SARIMABenchmark", bool, tuple[AicSearchAttempt, ...]]:
    """C.5's fixed numerical policy for **one** requested order, at any stage.

    Try ``method_ladder`` in order and keep the first method that fits stably. If every method
    fails, walk the same ladder on ``fallback_order`` -- the registered airline rule the caller
    names -- and return ``True`` so the substitution is labelled. If the requested order is
    already that fallback, a failed ladder raises: there is no second fallback. A failure of
    the fallback ladder raises too.

    The policy is a function rather than a stage: C.5 calls it "fixed numerical policy, not a
    tuning axis", so the validation folds and the test folds run the same ladder and the same
    labelled fallback. `select_order_by_aicc` applies it per order while searching S4's grid;
    this applies it to one order the caller has already chosen. S1-S3 reach it at both stages:
    ``tuning.benchmarks.sarima_order_selection`` calls it for a fixed rule on a validation fold.
    """
    benchmark, attempts, failure = _walk_ladder(
        fold, horizon, cpi_level, cpi_known_at, order=order, seasonal_order=seasonal_order,
        seed=seed, method_ladder=method_ladder, method_maxiter=method_maxiter,
    )
    if benchmark is not None:
        return benchmark, False, tuple(attempts)
    if (order, seasonal_order) == (fallback_order, fallback_seasonal_order):
        raise ContractViolation(
            "the requested order is the fallback and every ladder rung failed: " + failure
        )
    fallback, fallback_attempts, failure = _walk_ladder(
        fold, horizon, cpi_level, cpi_known_at,
        order=fallback_order, seasonal_order=fallback_seasonal_order,
        seed=seed, method_ladder=method_ladder, method_maxiter=method_maxiter,
    )
    attempts.extend(fallback_attempts)
    if fallback is None:
        raise ContractViolation(
            "airline fallback failed under every method in the ladder: " + failure
        )
    attempts.append(AicSearchAttempt(
        fallback_order, fallback_seasonal_order, "fallback", True,
        "airline fallback: every method in the ladder failed for the requested order",
    ))
    return fallback, True, tuple(attempts)
