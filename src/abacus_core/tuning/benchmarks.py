"""Task 6a.1.2 (build plan 4.2): the six benchmark identities and their adapters.

Section C of the approved specification names six benchmarks, and they are not
the same kind of thing.  Three are fixed rules with nothing to tune
(C.1 matched random walk under D-043, C.2 Atkeson-Ohanian's 12-month trailing
published average, C.3 seasonal naive); three are tuned families with literal
approved rows (C.4's six bridge configurations, C.5's four SARIMA order rules,
C.6's thirteen XGBoost profiles).  This module is the typed seam between the
registry rows and the estimators that already exist, and nothing more.

What is implemented here, and what is not
----------------------------------------
* **SARIMA** — :func:`sarima_adapter` runs the C.5 fixed numerical ladder and
  reuses :class:`~abacus_core.benchmarks.sarima_baseline.SARIMABenchmark` for
  the state-update/forecast contract.  S1-S3 are the printed orders; S4 is the
  72-order training-only AICc search.
* **XGBoost** — :func:`xgboost_adapter` maps an X1-X13 row onto the pinned
  CPU parameter set and reuses
  :class:`~abacus_core.benchmarks.xgboost_baseline.FullPoolXGBoostBenchmark`.
* **Bridge** — :func:`bridge_adapter` is a typed injected seam only.
  ``abacus_core.benchmarks.bridge_baseline`` now exists (Task 5.1.3), but its
  own ``bridge_benchmark`` is batched over every fold and horizon at once and
  returns a ``dict[int, pd.DataFrame]`` -- a different shape from the
  per-fold :class:`BridgeEstimator` Protocol this seam expects (HTM3 review of
  PR #217, C2: nothing adapts one shape to the other, so no estimator is
  wired in and the adapter still raises :class:`BridgeUnavailable`). A
  replacement bridge estimator is deliberately *not* written here: wrapping
  ``bridge_benchmark`` to fit this seam, or widening the seam to its own
  batched shape, is a decision for whoever wires the 6a.EXE path to the bridge
  benchmark, not one this module should make silently.
* **Matched random walk, Atkeson-Ohanian, seasonal naive** — fixed rules, so
  there is no adapter and no fitting to do; they appear in the catalogue as
  ``fixed`` so "all six identities" is a checkable list rather than a claim.

Why the ladder lives here rather than in the benchmark module
------------------------------------------------------------
``SARIMABenchmark.fit`` calls ``model.fit(disp=False)`` with statsmodels' own
single default optimiser.  C.5 fixes a three-rung policy (L-BFGS with 200
iterations, then Nelder-Mead with 1000, then Powell with 1000) and requires the
attempt record, so the ladder has to be driven from here.  The accepted fit is
then wrapped in the canonical :class:`SARIMABenchmark` dataclass, which is what
keeps ``predict``'s real-time state update and the ``(1200/h)(ln P_hat_(t+h) -
ln P_hat_t)`` target identical to every other arm.  Refitting through
``SARIMABenchmark.fit`` after a Powell acceptance would re-run only the default
optimiser and could fail an order the policy already accepted, which is why the
accepted result is wrapped instead.

A failed order is a recorded failure, never a quietly better-looking number
----------------------------------------------------------------------------
Every rung of every attempted order is recorded.  An order that does not
converge, whose AR/MA roots sit inside the unit circle, whose forecast is not
finite or whose AICc is undefined is *excluded* from the IC ranking and stays
excluded; S4 does not retry it with a friendlier order.  When every attempt of
a fixed rule or of the whole S4 family fails, the S1 airline ladder is tried
once and the substitution is labelled (``fallback=True``); if that fails too the
failure is raised, because an airline failure is not a guarantee that some
other forecast exists.

No I/O, and CPU only
--------------------
Nothing here reads a file, acquires data or writes a derived artefact, so this
module cannot stale a ``data/derived-v5`` manifest.  Both upstream benchmarks
are CPU-only by A-13; :func:`require_cpu_only` re-checks every parameter set
this module can emit against the canonical allow-list, and no adapter accepts a
device argument.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import inspect
import math
import re
from typing import Final, Literal, Protocol, cast

import numpy as np
from numpy.typing import NDArray
import pandas as pd
from statsmodels.tsa.statespace.sarimax import SARIMAX

from ..benchmarks.sarima_baseline import (
    AICC_METHOD_LADDER,
    AICC_METHOD_MAXITER,
    DEFAULT_ORDER,
    DEFAULT_SEASONAL_ORDER,
    AicOrderRecord,
    SARIMABenchmark,
    SarimaOrderSearchResult,
    _assert_fit_is_stable,
    select_order_by_aicc,
)
from ..benchmarks.xgboost_baseline import FullPoolXGBoostBenchmark, _require_cpu
from ..experiment_contracts import ContractViolation, Forecast
from ..timing import FoldWindow
from .protocol import Readiness, ensure_validation_boundary
from .providers import ReadinessError
from .registry import (
    BRIDGE_PROFILES,
    SARIMA_FALLBACK_RULE,
    SARIMA_RULES,
    XGBOOST_PROFILES,
    BridgeProfile,
    XGBoostProfile,
)

__all__: tuple[str, ...] = (
    "NUMERICAL_POLICY",
    "SARIMA_ORDER_RULES",
    "S4_SEARCH",
    "XGBOOST_FIXED_PARAMS",
    "BRIDGE_BLOCKER",
    "SarimaOrderSearch",
    "SarimaOrderRule",
    "SarimaForecastPath",
    "SarimaFit",
    "SarimaAttempt",
    "SarimaCandidate",
    "SarimaSelection",
    "SarimaAdapterResult",
    "XGBoostAdapterResult",
    "BridgeModel",
    "BridgeEstimator",
    "BridgeAdapterResult",
    "BridgeUnavailable",
    "BenchmarkStatus",
    "BenchmarkCoverage",
    "BenchmarkEntry",
    "order_key",
    "sarima_orders",
    "sarima_order_selection",
    "rank_aicc",
    "sarima_adapter",
    "xgboost_profile",
    "xgboost_params",
    "xgboost_feature_depths",
    "xgboost_feature_matches_profile",
    "xgboost_adapter",
    "bridge_readiness",
    "bridge_adapter",
    "benchmark_catalogue",
    "benchmark_registry",
    "require_cpu_only",
)

#: Spec C.5: the fixed numerical policy, in the order the specification prints it, read from
#: ``benchmarks.sarima_baseline`` rather than redeclared, so this module and
#: ``select_order_by_aicc`` (the 6a.2.4 notebook path) cannot drift onto different iteration
#: caps for the same registered method (C2, HTM3 review of PR #217).
NUMERICAL_POLICY: Final[tuple[tuple[str, int], ...]] = tuple(
    (method, AICC_METHOD_MAXITER[method]) for method in AICC_METHOD_LADDER
)

_LADDER_LABELS: Final[dict[str, str]] = {
    "lbfgs": "L-BFGS",
    "nm": "Nelder-Mead",
    "powell": "Powell",
}

#: Spec C.5: an S4 failure falls back to this rule, and the substitution is
#: labelled rather than presented as an S4 result.
_AIRLINE_RULE_ID: Final = SARIMA_FALLBACK_RULE


# --------------------------------------------------------------------------
# S1-S4 as data
# --------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class SarimaOrderSearch:
    """Spec C.5's S4 family: the training-only AICc space, printed as data.

    The default is the approved 72-order family (p, q in {0,1,2}; P, Q in
    {0,1}; d = 1; D in {0,1}; s = 12).  The parameters exist so the selection
    rule can be exercised on a bounded synthetic space; :func:`sarima_adapter`
    always passes :data:`S4_SEARCH`, so no caller can widen the approved family.
    """

    p_values: tuple[int, ...] = (0, 1, 2)
    q_values: tuple[int, ...] = (0, 1, 2)
    d: int = 1
    P_values: tuple[int, ...] = (0, 1)
    Q_values: tuple[int, ...] = (0, 1)
    D_values: tuple[int, ...] = (0, 1)
    seasonal_period: int = 12

    def __post_init__(self) -> None:
        for name in ("p_values", "q_values", "P_values", "Q_values", "D_values"):
            values = getattr(self, name)
            if not isinstance(values, tuple) or not values:
                raise ContractViolation(f"S4 search {name} must be a nonempty tuple")
            for value in values:
                if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                    raise ContractViolation(
                        f"S4 search {name} must hold non-negative integers; got {value!r}"
                    )
        for name in ("d", "seasonal_period"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ContractViolation(f"S4 search {name} must be a non-negative integer")
        if self.seasonal_period < 1:
            raise ContractViolation("S4 search seasonal_period must be positive")

    def orders(self) -> tuple[tuple[tuple[int, int, int], tuple[int, int, int, int]], ...]:
        """Every order in the family, sorted by the preassigned tie-break key."""
        family = [
            ((p, self.d, q), (P, D, Q, self.seasonal_period))
            for p in self.p_values
            for q in self.q_values
            for P in self.P_values
            for Q in self.Q_values
            for D in self.D_values
        ]
        return tuple(sorted(family, key=lambda pair: order_key(*pair)))


@dataclass(frozen=True, slots=True)
class SarimaOrderRule:
    """One C.5 order rule: a fixed order pair, or the S4 search descriptor."""

    rule_id: str
    order: tuple[int, int, int] | None = None
    seasonal_order: tuple[int, int, int, int] | None = None
    search: SarimaOrderSearch | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.rule_id, str) or not self.rule_id.strip():
            raise ContractViolation("sarima rule_id must be a nonempty string")
        fixed = self.order is not None or self.seasonal_order is not None
        if fixed and self.search is not None:
            raise ContractViolation(f"sarima rule {self.rule_id} cannot be fixed and a search")
        if not fixed and self.search is None:
            raise ContractViolation(f"sarima rule {self.rule_id} needs an order or a search")
        if fixed and (self.order is None or self.seasonal_order is None):
            raise ContractViolation(
                f"sarima rule {self.rule_id} must name both order and seasonal_order"
            )


#: Spec C.5: the approved 72-order S4 family.
S4_SEARCH: Final = SarimaOrderSearch()

#: Spec C.5, row by row.  S2 is the benchmark module's own default, read from it
#: so the two cannot drift apart.
SARIMA_ORDER_RULES: Final[tuple[SarimaOrderRule, ...]] = (
    SarimaOrderRule("S1", (0, 1, 1), (0, 1, 1, 12)),
    SarimaOrderRule("S2", DEFAULT_ORDER, DEFAULT_SEASONAL_ORDER),
    SarimaOrderRule("S3", (2, 1, 0), (0, 1, 1, 12)),
    SarimaOrderRule("S4", search=S4_SEARCH),
)


def order_key(
    order: tuple[int, int, int],
    seasonal_order: tuple[int, int, int, int],
) -> tuple[int, int, int, int, int, int, int]:
    """The preassigned lexicographic tie-break key: ``(p, d, q, P, D, Q, s)``.

    Spec C.5 resolves exact information-criterion ties by a fixed tuple rather
    than by discovery order, so the same inputs pick the same order on any
    machine and any run.
    """
    return (
        order[0],
        order[1],
        order[2],
        seasonal_order[0],
        seasonal_order[1],
        seasonal_order[2],
        seasonal_order[3],
    )


def sarima_orders() -> dict[str, SarimaOrderRule]:
    """S1-S4 keyed by rule id: three printed orders and the S4 search descriptor."""
    return {rule.rule_id: rule for rule in SARIMA_ORDER_RULES}


# --------------------------------------------------------------------------
# SARIMA fitting: the fixed numerical ladder
# --------------------------------------------------------------------------


class SarimaForecastPath(Protocol):
    """The one attribute this module reads off a statsmodels forecast object."""

    predicted_mean: NDArray[np.float64]


class SarimaFit(Protocol):
    """Just the members the ladder, the AICc and the benchmark wrapper read.

    Narrow on purpose: it is the whole contract a fitted statsmodels result has
    to satisfy for the C.5 policy to be checkable, and it lets the accepted fit
    be wrapped in :class:`SARIMABenchmark` without reaching into statsmodels'
    own unstubbed result classes.
    """

    params: NDArray[np.float64]
    llf: float
    nobs: int
    mle_retvals: dict[str, object]
    arroots: NDArray[np.complex128]
    maroots: NDArray[np.complex128]
    aicc: float

    def get_forecast(self, steps: int) -> SarimaForecastPath: ...

    def append(self, endog: NDArray[np.float64], *, refit: bool) -> SarimaFit: ...


@dataclass(frozen=True, slots=True)
class SarimaAttempt:
    """One rung of the fixed ladder: what was tried, from where, and what happened."""

    method: str
    maxiter: int
    start: str
    outcome: str
    detail: str

    def __post_init__(self) -> None:
        if self.method not in _LADDER_LABELS:
            raise ContractViolation(f"unknown ladder method {self.method!r}")
        if self.outcome not in ("accepted", "failed"):
            raise ContractViolation(f"attempt outcome must be 'accepted' or 'failed'")

    def describe(self) -> str:
        return f"{_LADDER_LABELS[self.method]}(maxiter={self.maxiter}) {self.outcome}: {self.detail}"


@dataclass(frozen=True, slots=True)
class SarimaCandidate:
    """One fitted training order: its AICc, or why it was excluded from the ranking."""

    order: tuple[int, int, int]
    seasonal_order: tuple[int, int, int, int]
    aicc: float | None
    attempts: tuple[SarimaAttempt, ...]
    detail: str = ""

    @property
    def key(self) -> tuple[int, int, int, int, int, int, int]:
        return order_key(self.order, self.seasonal_order)

    @property
    def admissible(self) -> bool:
        """Only a finite AICc from an accepted fit may enter the IC ranking."""
        return self.aicc is not None and math.isfinite(self.aicc)

    def label(self) -> str:
        return f"({self.order[0]},{self.order[1]},{self.order[2]})" + (
            f"({self.seasonal_order[0]},{self.seasonal_order[1]},"
            f"{self.seasonal_order[2]},{self.seasonal_order[3]})"
        )


def _training_log_levels(
    fold: FoldWindow,
    horizon: int,
    cpi_level: pd.Series[float],
    cpi_known_at: pd.Series[pd.Timestamp],
) -> NDArray[np.float64]:
    """The log training level, with the same two input checks ``SARIMABenchmark.fit`` makes."""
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
    return cast(NDArray[np.float64], np.log(train_values))


def _finite_aicc(fitted: SarimaFit) -> float:
    """The accepted fit's own AICc. S4 does not recompute it; see D-093."""
    value = float(fitted.aicc)
    if not math.isfinite(value):
        raise ContractViolation(f"AICc is not finite ({value!r})")
    return value


def _assert_forecast_is_finite(
    fitted: SarimaFit, horizon: int, fold: FoldWindow
) -> None:
    """A stable fit that cannot produce a finite horizon-step path is still a failure."""
    path = np.asarray(fitted.get_forecast(steps=horizon).predicted_mean, dtype=float)
    if path.size < horizon or not bool(np.isfinite(path).all()):
        raise ContractViolation(
            f"fold {fold.fold_id} h={horizon}: the fitted model's forecast is not finite"
        )


def _fit_with_policy(
    log_levels: NDArray[np.float64],
    order: tuple[int, int, int],
    seasonal_order: tuple[int, int, int, int],
    *,
    fold: FoldWindow,
    horizon: int,
) -> tuple[SarimaFit | None, tuple[SarimaAttempt, ...], float | None]:
    """Run L-BFGS(200) then Nelder-Mead(1000) then Powell(1000); record every rung.

    Rung one starts from statsmodels' own deterministic default parameters; each
    later rung starts from the previous rung's estimates when that rung returned
    any, which is the controlled starting convention C.5 asks for.  An accepted
    fit is converged, has AR/MA roots outside the unit circle, forecasts
    finitely and carries a finite AICc — nothing weaker is accepted.
    """
    attempts: list[SarimaAttempt] = []
    start: NDArray[np.float64] | None = None
    for method, maxiter in NUMERICAL_POLICY:
        start_label = "model default" if start is None else "previous rung"
        fitted: SarimaFit | None = None
        try:
            model = SARIMAX(
                log_levels,
                order=order,
                seasonal_order=seasonal_order,
                enforce_stationarity=True,
                enforce_invertibility=True,
            )
            start_params = start if start is not None and start.size == model.k_params else None
            fitted = cast(
                SarimaFit,
                model.fit(method=method, maxiter=maxiter, disp=False, start_params=start_params),
            )
            _assert_fit_is_stable(fitted, fold, horizon)
            _assert_forecast_is_finite(fitted, horizon, fold)
            aicc = _finite_aicc(fitted)
        # A failed rung is recorded, never raised: ContractViolation is a ValueError,
        # so the stability contract's own refusals land here alongside statsmodels'.
        except (ValueError, ArithmeticError, np.linalg.LinAlgError) as error:
            attempts.append(
                SarimaAttempt(
                    method=method,
                    maxiter=maxiter,
                    start=start_label,
                    outcome="failed",
                    detail=f"{type(error).__name__}: {error}",
                )
            )
            if fitted is not None:
                start = np.asarray(fitted.params, dtype=float)
            continue
        attempts.append(
            SarimaAttempt(
                method=method,
                maxiter=maxiter,
                start=start_label,
                outcome="accepted",
                detail=f"AICc={aicc:.6f}",
            )
        )
        return fitted, tuple(attempts), aicc
    return None, tuple(attempts), None


def _fit_candidate(
    log_levels: NDArray[np.float64],
    order: tuple[int, int, int],
    seasonal_order: tuple[int, int, int, int],
    *,
    fold: FoldWindow,
    horizon: int,
) -> tuple[SarimaCandidate, SarimaFit | None]:
    """Fit one training order under the ladder and keep the failure detail if it fails."""
    fitted, attempts, aicc = _fit_with_policy(
        log_levels, order, seasonal_order, fold=fold, horizon=horizon
    )
    detail = "" if fitted is not None else "every ladder rung failed: " + "; ".join(
        attempt.describe() for attempt in attempts
    )
    return SarimaCandidate(order, seasonal_order, aicc, attempts, detail), fitted


def rank_aicc(candidates: Sequence[SarimaCandidate]) -> SarimaCandidate | None:
    """Lowest finite AICc; exact ties by the preassigned lexicographic order tuple.

    A candidate whose ladder failed, whose AICc is undefined or whose AICc is
    not finite is not ranked at all — it is excluded, not patched.
    """
    best: SarimaCandidate | None = None
    best_key: tuple[float, tuple[int, int, int, int, int, int, int]] | None = None
    for candidate in candidates:
        aicc = candidate.aicc
        if aicc is None or not math.isfinite(aicc):
            continue
        key = (aicc, candidate.key)
        if best_key is None or key < best_key:
            best_key = key
            best = candidate
    return best


@dataclass(frozen=True, slots=True)
class SarimaSelection:
    """Which order ran, on what evidence, and whether it is an airline substitution."""

    rule_id: str
    order: tuple[int, int, int]
    seasonal_order: tuple[int, int, int, int]
    fallback: bool
    aicc: float | None
    attempts: tuple[SarimaAttempt, ...]
    candidates: tuple[SarimaCandidate, ...]

    @property
    def candidates_evaluated(self) -> int:
        return len(self.candidates)

    @property
    def candidates_admissible(self) -> int:
        return sum(1 for candidate in self.candidates if candidate.admissible)

    @property
    def attempts_total(self) -> int:
        """Every optimiser run this selection charged, so the CPU cost is not hidden."""
        return sum(len(candidate.attempts) for candidate in self.candidates)

    @property
    def excluded(self) -> tuple[str, ...]:
        return tuple(
            f"{candidate.label()}: {candidate.detail}"
            for candidate in self.candidates
            if not candidate.admissible
        )


@dataclass(frozen=True, slots=True)
class SarimaAdapterResult:
    """The fitted benchmark plus the selection trace that produced it."""

    benchmark: SARIMABenchmark
    selection: SarimaSelection

    def predict(self) -> list[Forecast]:
        return self.benchmark.predict()


def _selection_for_fixed_rule(
    log_levels: NDArray[np.float64],
    rule: SarimaOrderRule,
    *,
    fold: FoldWindow,
    horizon: int,
) -> tuple[SarimaSelection, SarimaFit | None]:
    assert rule.order is not None and rule.seasonal_order is not None
    candidate, fitted = _fit_candidate(
        log_levels, rule.order, rule.seasonal_order, fold=fold, horizon=horizon
    )
    selection = SarimaSelection(
        rule_id=rule.rule_id,
        order=rule.order,
        seasonal_order=rule.seasonal_order,
        fallback=False,
        aicc=candidate.aicc,
        attempts=candidate.attempts,
        candidates=(candidate,),
    )
    return selection, fitted


def _candidate_from_record(record: AicOrderRecord) -> SarimaCandidate:
    """One ``select_order_by_aicc`` order record, in this module's trace type."""
    attempts = tuple(
        SarimaAttempt(
            item.method,
            int(AICC_METHOD_MAXITER[item.method]),
            "model default",
            "accepted" if item.converged else "failed",
            item.detail or ("accepted" if item.converged else "failed"),
        )
        for item in record.attempts
        if item.method in _LADDER_LABELS
    )
    return SarimaCandidate(
        record.order, record.seasonal_order, record.aicc, attempts, record.detail,
    )


def _selection_from_search(
    rule_id: str, result: SarimaOrderSearchResult,
) -> tuple[SarimaSelection, SarimaFit]:
    """Map the one S4 search onto this module's selection trace. D-093."""
    candidates = tuple(_candidate_from_record(record) for record in result.candidates)
    # By the record's own admissibility, not the trace's finite-AICc one: the airline
    # fallback is not ranked, so a NaN AICc does not disqualify it.
    winner = next(
        (
            candidate for candidate, record in zip(reversed(candidates), reversed(result.candidates))
            if record.admissible
            and candidate.order == result.order
            and candidate.seasonal_order == result.seasonal_order
        ),
        None,
    )
    if winner is None:
        raise ContractViolation(
            f"S4 search returned {result.order}{result.seasonal_order} with no admissible candidate"
        )
    fell_back = any(item.method == "fallback" and item.converged for item in result.attempts)
    selection = SarimaSelection(
        rule_id=rule_id,
        order=result.order,
        seasonal_order=result.seasonal_order,
        fallback=fell_back,
        aicc=result.aicc,
        attempts=winner.attempts,
        candidates=candidates,
    )
    return selection, cast(SarimaFit, result.benchmark.model)


def _airline_fallback(
    log_levels: NDArray[np.float64],
    requested_rule_id: str,
    *,
    fold: FoldWindow,
    horizon: int,
    candidates: tuple[SarimaCandidate, ...] = (),
) -> tuple[SarimaSelection, SarimaFit]:
    """Fit S1's airline ladder once and label the substitution; a failure here raises."""
    airline = sarima_orders()[_AIRLINE_RULE_ID]
    assert airline.order is not None and airline.seasonal_order is not None
    candidate, fitted = _fit_candidate(
        log_levels, airline.order, airline.seasonal_order, fold=fold, horizon=horizon
    )
    if fitted is None:
        raise ContractViolation(
            f"fold {fold.fold_id} h={horizon}: {requested_rule_id} failed and so did the "
            f"{_AIRLINE_RULE_ID} airline fallback ({candidate.detail}); an airline failure is "
            f"a failure, not a guarantee that another forecast exists"
        )
    selection = SarimaSelection(
        rule_id=requested_rule_id,
        order=airline.order,
        seasonal_order=airline.seasonal_order,
        fallback=True,
        aicc=candidate.aicc,
        attempts=candidate.attempts,
        candidates=candidates + (candidate,),
    )
    return selection, fitted


def sarima_order_selection(
    fold: FoldWindow,
    horizon: int,
    cpi_level: pd.Series[float],
    cpi_known_at: pd.Series[pd.Timestamp],
    *,
    rule_id: str = "S4",
    space: SarimaOrderSearch = S4_SEARCH,
) -> tuple[SarimaSelection, SarimaFit]:
    """Run one C.5 rule and return the selection trace with the accepted fit.

    ``space`` is only consulted for S4 and defaults to the approved family; it
    exists so the selection rule itself can be tested on a bounded synthetic
    space without touching the approved one.
    """
    ensure_validation_boundary([fold.fold_id])
    rules = sarima_orders()
    if rule_id not in rules:
        raise ContractViolation(
            f"unknown SARIMA rule {rule_id!r}; approved rules are {sorted(rules)}"
        )
    rule = rules[rule_id]
    if rule.search is not None and space is not S4_SEARCH:
        rule = SarimaOrderRule(rule.rule_id, search=space)
    log_levels = _training_log_levels(fold, horizon, cpi_level, cpi_known_at)

    if rule.search is not None:
        airline = sarima_orders()[_AIRLINE_RULE_ID]
        assert airline.order is not None and airline.seasonal_order is not None
        found = select_order_by_aicc(
            fold,
            horizon,
            cpi_level,
            cpi_known_at,
            seed=0,
            fallback_order=airline.order,
            fallback_seasonal_order=airline.seasonal_order,
            candidate_orders=rule.search.orders(),
        )
        return _selection_from_search(rule.rule_id, found)

    selection, fitted = _selection_for_fixed_rule(
        log_levels, rule, fold=fold, horizon=horizon
    )
    if fitted is not None:
        return selection, fitted
    if rule.rule_id == _AIRLINE_RULE_ID:
        raise ContractViolation(
            f"fold {fold.fold_id} h={horizon}: the {_AIRLINE_RULE_ID} airline rule failed "
            f"({selection.attempts[-1].detail if selection.attempts else 'no attempt ran'}); "
            f"there is no fallback for the fallback"
        )
    return _airline_fallback(
        log_levels,
        rule.rule_id,
        fold=fold,
        horizon=horizon,
        candidates=selection.candidates,
    )


def sarima_adapter(
    fold: FoldWindow,
    horizon: int,
    cpi_level: pd.Series[float],
    cpi_known_at: pd.Series[pd.Timestamp],
    seed: int,
    s_id: str,
) -> SarimaAdapterResult:
    """Fit one C.5 order rule and return the canonical benchmark with its trace.

    The returned :class:`SarimaAdapterResult` wraps the same
    :class:`~abacus_core.benchmarks.sarima_baseline.SARIMABenchmark` every other
    arm sees, so ``predict`` walks released CPI into the state origin by origin
    and scores the frozen target formula unchanged.
    """
    require_cpu_only()
    selection, fitted = sarima_order_selection(
        fold, horizon, cpi_level, cpi_known_at, rule_id=s_id
    )
    benchmark = SARIMABenchmark(
        fold=fold,
        horizon=horizon,
        model=fitted,
        cpi_level=cpi_level.to_numpy(dtype=float),
        cpi_known_at=tuple(pd.Timestamp(value) for value in cpi_known_at),
        seed=seed,
    )
    return SarimaAdapterResult(benchmark=benchmark, selection=selection)


# --------------------------------------------------------------------------
# XGBoost: X1-X13 as pinned CPU parameter sets
# --------------------------------------------------------------------------

#: Spec C.6's pinned implementation defaults, written out rather than inherited
#: from a library version.  ``subsample``/``colsample_bytree`` = 1 and
#: ``reg_lambda`` = 1 are the specification's own values, not tuning axes.
XGBOOST_FIXED_PARAMS: Final[dict[str, object]] = {
    "tree_method": "hist",
    "device": "cpu",
    "objective": "reg:squarederror",
    "subsample": 1.0,
    "colsample_bytree": 1.0,
    "reg_lambda": 1.0,
    "reg_alpha": 0.0,
    "gamma": 0.0,
}

_LAG_COLUMN: Final = re.compile(r"\A(?P<node>.+)__lag(?P<lag>[0-9]+)\Z")


def xgboost_profile(x_id: str) -> XGBoostProfile:
    """The approved C.6 row with this id, or a raised refusal."""
    for profile in XGBOOST_PROFILES:
        if profile.candidate_id == x_id:
            return profile
    raise ContractViolation(
        f"unknown XGBoost profile {x_id!r}; approved profiles are "
        f"{[profile.candidate_id for profile in XGBOOST_PROFILES]}"
    )


def xgboost_params(profile: XGBoostProfile) -> dict[str, object]:
    """One X row as the complete parameter dictionary the canonical fit receives."""
    params = dict(XGBOOST_FIXED_PARAMS)
    params.update(
        {
            "eta": profile.learning_rate,
            "n_estimators": profile.trees,
            "max_depth": profile.depth,
            "min_child_weight": profile.min_child_weight,
        }
    )
    return params


def xgboost_feature_depths(columns: Sequence[str]) -> dict[str, int]:
    """How many own-history lags each node contributes to a pool feature table."""
    lags: dict[str, set[int]] = {}
    for column in columns:
        match = _LAG_COLUMN.match(column)
        if match is None:
            continue
        lags.setdefault(match["node"], set()).add(int(match["lag"]))
    depths: dict[str, int] = {}
    for node, values in lags.items():
        if values != set(range(len(values))):
            raise ContractViolation(
                f"node {node!r} lags are not contiguous from 0: {sorted(values)}"
            )
        depths[node] = len(values)
    return depths


def xgboost_feature_matches_profile(
    features: pd.DataFrame, profile: XGBoostProfile
) -> bool:
    """Whether every node's history in ``features`` is exactly ``profile``'s lag depth."""
    depths = xgboost_feature_depths(tuple(features.columns))
    return bool(depths) and set(depths.values()) == {profile.lags_per_node}


@dataclass(frozen=True, slots=True)
class XGBoostAdapterResult:
    """The fitted benchmark, the row it came from and the exact parameters used."""

    benchmark: FullPoolXGBoostBenchmark
    profile: XGBoostProfile
    params: dict[str, object]

    def predict(self, features: pd.DataFrame) -> list[Forecast]:
        return self.benchmark.predict(features)


def xgboost_adapter(
    fold: FoldWindow,
    horizon: int,
    features: pd.DataFrame,
    target: pd.Series[float],
    target_known_at: pd.Series[pd.Timestamp],
    seed: int,
    x_id: str,
) -> XGBoostAdapterResult:
    """Fit one C.6 profile through the canonical full-pool benchmark.

    Lags per node is the row's only feature-list variation, so a feature table
    whose own-history depth disagrees with the row is refused rather than fit:
    otherwise X1 and X3 would silently become the same model.
    """
    require_cpu_only()
    ensure_validation_boundary([fold.fold_id])
    profile = xgboost_profile(x_id)
    if not xgboost_feature_matches_profile(features, profile):
        depths = xgboost_feature_depths(tuple(features.columns))
        raise ContractViolation(
            f"XGBoost profile {profile.candidate_id} needs {profile.lags_per_node} lags per "
            f"node; the feature table carries {sorted(set(depths.values())) or 'no lag columns'}"
        )
    params = xgboost_params(profile)
    benchmark = FullPoolXGBoostBenchmark.fit(
        fold, horizon, features, target, target_known_at, seed=seed, xgb_params=params
    )
    return XGBoostAdapterResult(benchmark=benchmark, profile=profile, params=params)


# --------------------------------------------------------------------------
# Bridge: a typed seam, fail-closed until an estimator matching this shape is wired in
# --------------------------------------------------------------------------

#: The exact reason the six C.4 configurations cannot be fitted through this seam yet.
#: Named here so a readiness report, an error message and a test all quote one string.
BRIDGE_BLOCKER: Final = (
    "abacus_core.benchmarks.bridge_baseline.bridge_benchmark exists but is batched over every "
    "fold and horizon at once, not the per-fold BridgeEstimator shape this seam expects; no "
    "adapter wraps it, so B1-B6 cannot be fitted here, and this package will not implement a "
    "replacement estimator to hide the gap"
)


class BridgeUnavailable(ReadinessError):
    """No estimator matching this seam's per-fold :class:`BridgeEstimator` Protocol is wired in."""


class BridgeModel(Protocol):
    """What an adopted bridge fit must be able to do: one forecast per test origin."""

    def predict(self) -> list[Forecast]: ...


class BridgeEstimator(Protocol):
    """The typed seam a bridge adapter must satisfy: one deterministic OLS fit per fold/configuration."""

    def fit(
        self,
        fold: FoldWindow,
        horizon: int,
        profile: BridgeProfile,
        *,
        seed: int = 0,
    ) -> BridgeModel: ...


@dataclass(frozen=True, slots=True)
class BridgeAdapterResult:
    """A bridge fit supplied through the seam, with the row it was fitted for."""

    model: BridgeModel
    profile: BridgeProfile
    seed: int

    def predict(self) -> list[Forecast]:
        return self.model.predict()


def bridge_readiness(estimator: BridgeEstimator | None = None) -> Readiness:
    """Whether a real bridge configuration can be fitted now, and if not, why."""
    if estimator is not None:
        return Readiness(state="ready")
    return Readiness(state="blocked", reasons=(BRIDGE_BLOCKER,))


def bridge_adapter(
    fold: FoldWindow,
    horizon: int,
    profile_id: str,
    seed: int = 0,
    estimator: BridgeEstimator | None = None,
) -> BridgeAdapterResult:
    """Fit one C.4 configuration through the injected seam, or refuse.

    Without an estimator this raises :class:`BridgeUnavailable` naming
    :data:`BRIDGE_BLOCKER`. It never returns a stand-in, a zero, or a home-made OLS bridge
    dressed as the adopted benchmark: a fabricated bridge forecast would silently enter the
    benchmark panel and the MASE comparison.
    """
    ensure_validation_boundary([fold.fold_id])
    profile = next(
        (row for row in BRIDGE_PROFILES if row.candidate_id == profile_id), None
    )
    if profile is None:
        raise ContractViolation(
            f"unknown bridge configuration {profile_id!r}; approved rows are "
            f"{[row.candidate_id for row in BRIDGE_PROFILES]}"
        )
    if estimator is None:
        raise BridgeUnavailable(
            f"bridge configuration {profile_id} at h={horizon} cannot be fitted: {BRIDGE_BLOCKER}"
        )
    model = estimator.fit(fold, horizon, profile, seed=seed)
    if not callable(getattr(model, "predict", None)):
        raise ContractViolation(
            f"the injected bridge estimator returned {type(model).__name__}, which has no "
            f"predict(); the seam requires one forecast per test origin"
        )
    return BridgeAdapterResult(model=model, profile=profile, seed=seed)


# --------------------------------------------------------------------------
# The six benchmark identities
# --------------------------------------------------------------------------

type BenchmarkStatus = Literal["fixed", "tuned"]
type BenchmarkCoverage = Literal["implemented", "injected", "fixed_rule"]


@dataclass(frozen=True, slots=True)
class BenchmarkEntry:
    """One of the six C.1-C.6 identities: what it is, whether it is tuned, and how."""

    benchmark_id: str
    label: str
    spec_section: str
    status: BenchmarkStatus
    coverage: BenchmarkCoverage
    candidate_ids: tuple[str, ...]
    adapter: str
    readiness: Readiness
    note: str

    def __post_init__(self) -> None:
        if self.status not in ("fixed", "tuned"):
            raise ContractViolation(f"benchmark status must be 'fixed' or 'tuned'")
        if self.coverage not in ("implemented", "injected", "fixed_rule"):
            raise ContractViolation(
                "benchmark coverage must be 'implemented', 'injected' or 'fixed_rule'"
            )
        if self.status == "fixed" and self.candidate_ids:
            raise ContractViolation(
                f"{self.benchmark_id} is fixed and cannot carry tunable candidate ids"
            )
        if self.status == "tuned" and not self.candidate_ids:
            raise ContractViolation(
                f"{self.benchmark_id} is tuned and must name its approved rows"
            )

    def to_dict(self) -> dict[str, object]:
        return {
            "benchmark_id": self.benchmark_id,
            "label": self.label,
            "spec_section": self.spec_section,
            "status": self.status,
            "coverage": self.coverage,
            "candidate_ids": list(self.candidate_ids),
            "adapter": self.adapter,
            "readiness": self.readiness.to_dict(),
        }


#: Spec C.1-C.6 in the order the specification lists them.  Candidate ids are
#: read from the registry tables rather than retyped, so a row added there
#: cannot leave the catalogue claiming a shorter family.
_CATALOGUE: Final[tuple[BenchmarkEntry, ...]] = (
    BenchmarkEntry(
        benchmark_id="matched_random_walk",
        label="Matched random walk",
        spec_section="C.1",
        status="fixed",
        coverage="fixed_rule",
        candidate_ids=(),
        adapter="fixed_rule:matched_random_walk",
        readiness=Readiness(state="ready"),
        note=(
            "D-043's publication-aware latest-known matched-horizon rule. No tuning, no "
            "adapter in this package: the rule is fixed, so a search here would be a "
            "different benchmark."
        ),
    ),
    BenchmarkEntry(
        benchmark_id="atkeson_ohanian",
        label="Atkeson-Ohanian",
        spec_section="C.2",
        status="fixed",
        coverage="fixed_rule",
        candidate_ids=(),
        adapter="fixed_rule:atkeson_ohanian",
        readiness=Readiness(state="ready"),
        note=(
            "The adopted 12-month trailing published average. No window search: another "
            "window would be another model, not this named reference."
        ),
    ),
    BenchmarkEntry(
        benchmark_id="seasonal_naive",
        label="Seasonal naive",
        spec_section="C.3",
        status="fixed",
        coverage="fixed_rule",
        candidate_ids=(),
        adapter="fixed_rule:seasonal_naive",
        readiness=Readiness(state="ready"),
        note=(
            "The corresponding calendar window one year earlier. Its coincidence with "
            "Atkeson-Ohanian at h = 12 is disclosed, not presented as independent evidence."
        ),
    ),
    BenchmarkEntry(
        benchmark_id="bridge",
        label="Bridge",
        spec_section="C.4",
        status="tuned",
        coverage="injected",
        candidate_ids=tuple(profile.candidate_id for profile in BRIDGE_PROFILES),
        adapter="bridge_adapter",
        readiness=bridge_readiness(),
        note=BRIDGE_BLOCKER,
    ),
    BenchmarkEntry(
        benchmark_id="sarima",
        label="SARIMA",
        spec_section="C.5",
        status="tuned",
        coverage="implemented",
        candidate_ids=tuple(rule.candidate_id for rule in SARIMA_RULES),
        adapter="sarima_adapter",
        readiness=Readiness(state="ready"),
        note=(
            "Four order rules: three fixed orders plus the training-only AICc search over "
            "the 72-order family, under the fixed L-BFGS/Nelder-Mead/Powell ladder."
        ),
    ),
    BenchmarkEntry(
        benchmark_id="xgboost",
        label="XGBoost",
        spec_section="C.6",
        status="tuned",
        coverage="implemented",
        candidate_ids=tuple(profile.candidate_id for profile in XGBOOST_PROFILES),
        adapter="xgboost_adapter",
        readiness=Readiness(state="ready"),
        note=(
            "Thirteen joint profiles over the full adopted node pool; lags per node is the "
            "only feature-list variation and CPU hist is pinned."
        ),
    ),
)


def benchmark_catalogue() -> tuple[BenchmarkEntry, ...]:
    """All six C.1-C.6 identities, in specification order."""
    return _CATALOGUE


def benchmark_registry() -> dict[str, BenchmarkEntry]:
    """The same catalogue keyed by benchmark id."""
    return {entry.benchmark_id: entry for entry in benchmark_catalogue()}


# --------------------------------------------------------------------------
# CPU enforcement
# --------------------------------------------------------------------------

#: A device could only enter through an adapter argument; none may name one.
_DEVICE_ARGUMENTS: Final[frozenset[str]] = frozenset({"device", "gpu", "cuda"})


def require_cpu_only() -> None:
    """Fail unless every benchmark adapter this module builds is CPU-only (A-13).

    The adapters are pure calls into CPU statsmodels and CPU sklearn-API
    XGBoost.  Two things are therefore checked: every parameter set this module
    can emit passes the canonical allow-list (``device`` is literally ``cpu``
    and the tree method is a CPU one), and no adapter accepts an accelerator
    argument that could override it.
    """
    for profile in XGBOOST_PROFILES:
        _require_cpu(xgboost_params(profile))
    for name, function in (
        ("sarima_adapter", sarima_adapter),
        ("xgboost_adapter", xgboost_adapter),
        ("bridge_adapter", bridge_adapter),
    ):
        offending = sorted(_DEVICE_ARGUMENTS & set(inspect.signature(function).parameters))
        if offending:
            raise ContractViolation(
                f"{name} accepts accelerator argument(s) {offending}; the benchmark panel "
                f"is CPU only (A-13)"
            )
