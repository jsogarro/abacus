"""Task 6b.2.1: the A-15 forecast-comparison significance battery.

WHY THIS MODULE EXISTS
    MASE answers "is the median fold's absolute error smaller". It does not say
    whether a difference in mean squared loss survives the sampling variation of
    the paired origins a run actually reached. A comparison that reports only a
    ratio cannot tell an improvement from the overlap of a dozen noisy folds, and
    a ratio computed on a handful of common origins cannot tell a real edge from
    a coverage artefact. A-15 therefore asks for a registered battery of pairwise
    tests beside the metric, each on that pair's own overlap (PR-14.3, D-094's
    2026-11-19 pairwise correction), each with its own sample identity, its HAC
    metadata and an unambiguous inferential-or-descriptive status.

THE THREE TESTS AND THEIR ROLES
    * Giacomini-White (GW) is the primary test for every benchmark comparison.
      It regresses the loss differential on a constant, so it tests equality of
      the unconditional mean squared loss of two forecasting procedures whose
      parameters are re-estimated over a rolling window. The constant-instrument
      Wald is reported as its signed square root z; the p-value is the textbook
      Kiefer-Vogelsang (fixed-b) Monte Carlo of that scalar Wald under the same
      HAC kernel as Omega, Gaussian white noise, not a two-sided normal tail.
      Never an unsigned Wald
      with a guessed direction. The fixed rolling window preserves
      parameter-estimation uncertainty asymptotically; it does not make that
      error vanish, and constant-only instruments test unconditional mean loss,
      not state-dependent superiority.
    * Clark-West (CW) is supplementary and registered for the AR/SARIMA
      comparison only (PR-16.1/16.2). It adds the forecast-difference adjustment
      that makes the MSPE comparison usable when the benchmark is a restricted
      version of the model, and it is read one-sided: an upper-tail rejection is
      evidence for the *adjusted* alternative. There is deliberately no
      significant-loss branch, because the lower tail is not tested here; a large
      negative CW statistic has an upper-tail p near one and is inconclusive.
      An upper-tail rejection does not prove lower realised raw MSE or lower
      median MASE, so the raw effect is reported beside it.
    * Diebold-Mariano with the Harvey-Leybourne-Newbold correction (DM+HLN) is
      supplementary and registered only where genuine non-nesting is established
      (PR-16.3: the full-pool XGBoost comparison, and UC-SV if supplied). HLN
      rescales the statistic for the h-step overlap and refers it to Student t on
      T-1 degrees of freedom. It is a small-sample approximation, not an exact
      size guarantee under arbitrary dependence, and it is never applied to the
      registered SARIMA comparison or to GW/CW.

    The dispatch is a fixed table (``DISPATCH``), not a caller option: there is
    no ``nested=`` flag, no caller-supplied statistic list, and no fallback from
    CW to DM. A caller cannot reach DM+HLN for SARIMA or CW for XGBoost. An
    unknown benchmark id raises rather than guessing.

WHY SQUARED LOSS
    Squared error is retained for all three tests as a pre-result implementation
    decision (plan D-6B.4). CW's adjustment is MSPE-specific, and holding the
    loss fixed keeps the raw-loss comparison across the three statistics
    interpretable while making large misses visible. The authorities do not force
    GW or DM to squared error, and this choice does not turn any of them into a
    test of MASE: GW tests mean squared loss, MASE is a median-of-folds
    absolute-error ratio, and the two estimands can disagree in sign. MASE stays
    a separate gate requirement with its own denominator.

THE CALENDAR-GAP RULE
    The HAC variance is a Newey-West scalar long-run variance in which a
    lag of ``j`` means ``j`` calendar months, not ``j`` surviving rows. Lags
    ``1 .. h-1`` enter at weight 1 (the known MA overlap of h-step losses);
    lags beyond that, up to ``L``, keep the Bartlett taper. Every
    autocovariance keeps the ``1/T`` denominator over the pair's observed count
    (never ``1/(T-j)`` and never the grid length), and the covariance sum runs
    over observed month pairs only. That observed-pair sum is implemented by
    placing the centred residuals on the dense monthly grid and zeroing the
    unobserved slots: an algebraic rearrangement, not imputation. It adds no
    zero-loss observations, does not change ``T`` and does not move the sample
    mean. GW and CW remain available across gaps subject to their own
    assumptions. HLN's correction assumes an evenly spaced h-step sample, so a
    pair with an internal missing month reports ``not_estimable`` with reason
    ``irregular_hln_sample`` rather than compressing time. Leading and trailing
    design trimming is fine while the retained months are consecutive.

STATUS
    h=1 and h=3 are inferential but never gate; h=12 is descriptive only
    (PR-15.5), so its numerical statistic and diagnostic p-value are reported
    with ``significant=None`` and no win/loss label; h=6 alone is eligible for
    the operational gate, and that gate is a conjunction of a strict
    median-of-folds MASE improvement and a directionally favourable GW rejection
    at alpha 0.10 against all six mandatory benchmarks. Individual p-values are
    unadjusted for multiplicity (PR-16.7 puts Holm and the model confidence set
    in V5) and must be read as such.

    ARM-PAIR CONTRASTS (Task 6b.2.4 / #87)
    :func:`compare_arm_pair` reports the same GW record for one graph arm
    against another (Arm 1 vs Arm 4, Arm 1 vs Arm 5). It is a *GW-only*
    contrast: an arm pair has no ``DISPATCH`` row, no registered CW or DM+HLN
    role, and no benchmark id, so it reuses :func:`_pair_report` with an
    explicit statistics override rather than adding a dispatch entry or
    copying the statistic. The model/benchmark argument order is unchanged --
    the model is Arm 1 and the comparator is the control -- so the loss
    differential stays ``err_model**2 - err_benchmark**2`` and a negative
    signed statistic favours Arm 1. Nothing here evaluates an arm-pair gate;
    the registered h=6 conjunction for benchmarks is still ``gating_verdict``
    over exactly the six mandatory benchmarks.

    Nothing here fits, forecasts, reads or writes files. Compare is a pure
    function of the frames it is given. The one exception is Giacomini-White's
    p-value: a deterministic Kiefer-Vogelsang (fixed-b) Monte Carlo of the
    scalar Wald under the same HAC kernel as Omega, Gaussian white noise,
    keyed by ``(T, L, overlap)`` and a pinned seed -- not a caller RNG and not
    D-024's six-restriction Granger tables. It reports what the supplied sample
    supports and refuses, with a named reason, what it does not.
"""
from __future__ import annotations

import dataclasses
import hashlib
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from functools import lru_cache
from typing import Final, Literal

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from scipy import stats

from .evaluation import MaseResult, mase_score, n_eff

__all__ = (
    "ALPHA", "SUPPORTED_HORIZONS", "GATING_HORIZON", "INFERENTIAL_HORIZONS",
    "DESCRIPTIVE_HORIZONS", "FRAME_COLUMNS", "OPTIONAL_FRAME_COLUMNS", "DISPATCH",
    "FIXED_B_DRAWS", "FIXED_B_CHUNK", "FIXED_B_SEED_BASE",
    "LossLabel", "InferenceRole", "StatisticName", "ReferenceDistribution",
    "EstimabilityStatus", "Verdict", "GateStatus", "Period",
    "mandatory_benchmarks", "TestStatistic", "PairReport", "BatteryReport",
    "PairGateReason", "GatingVerdict", "compare", "gating_verdict", "compare_panels",
    "compare_arm_pair",
)

# --------------------------------------------------------------------------- #
# Type aliases
# --------------------------------------------------------------------------- #

LossLabel = Literal["squared_error"]
InferenceRole = Literal["primary", "supplementary"]
StatisticName = Literal["giacomini_white", "clark_west", "diebold_mariano_hln"]
ReferenceDistribution = Literal[
    "fixed_b_two_sided", "normal_two_sided", "normal_upper_tail", "student_t_two_sided",
]
EstimabilityStatus = Literal["estimable", "not_estimable"]
Verdict = Literal["win", "loss", "inconclusive", "not_estimable", "descriptive"]
GateStatus = Literal["pass", "fail", "not_established"]
Period = Literal["synthetic", "validation", "test"]

# ``(fold_id, h, origin)``; the origin is the canonical month key, the first day
# of its month, whatever month-boundary spelling the input frame used.
_PairKey = tuple[int, int, pd.Timestamp]

# --------------------------------------------------------------------------- #
# Public constants
# --------------------------------------------------------------------------- #

ALPHA: Final[float] = 0.10
SUPPORTED_HORIZONS: Final[tuple[int, ...]] = (1, 3, 6, 12)
GATING_HORIZON: Final[int] = 6
INFERENTIAL_HORIZONS: Final[tuple[int, ...]] = (1, 3, 6)
DESCRIPTIVE_HORIZONS: Final[tuple[int, ...]] = (12,)
FRAME_COLUMNS: Final[tuple[str, ...]] = ("fold_id", "h", "origin", "target_value", "forecast")
OPTIONAL_FRAME_COLUMNS: Final[tuple[str, ...]] = ("scored",)

DISPATCH: Final[Mapping[str, tuple[str, ...]]] = {
    "sarima": ("giacomini_white", "clark_west"),
    "xgboost": ("giacomini_white", "diebold_mariano_hln"),
    "uc_sv": ("giacomini_white", "diebold_mariano_hln"),
    "matched_random_walk": ("giacomini_white",),
    "atkeson_ohanian": ("giacomini_white",),
    "seasonal_naive": ("giacomini_white",),
    "bridge": ("giacomini_white",),
}

# --------------------------------------------------------------------------- #
# Private constants
# --------------------------------------------------------------------------- #

_PERIODS: Final[tuple[str, ...]] = ("synthetic", "validation", "test")
#: The one key that identifies a paired observation, in both the required design
#: frame and every selected member frame.
_KEY_COLUMNS: Final[tuple[str, ...]] = ("fold_id", "h", "origin")

#: Mirrors ``model.artefacts.PANEL_COLUMNS``, ``MASE_REFERENCE_COLUMNS`` and
#: ``PANEL_PERIODS``. They are re-declared rather than imported because
#: ``artefacts`` owns the filesystem readers and this module must stay a pure
#: function of the frames it is given.
_PANEL_COLUMNS: Final[tuple[str, ...]] = (
    "model_id", "case", "arm", "config_id", "fold_id", "h", "origin",
    "target_value", "forecast", "scored",
)
_PANEL_MASE_REFERENCE_COLUMNS: Final[tuple[str, ...]] = ("fold_id", "h", "scale")
_PANEL_PERIODS: Final[tuple[str, ...]] = ("smoke", "validation", "test")

_REFERENCES: Final[Mapping[StatisticName, ReferenceDistribution]] = {
    "giacomini_white": "fixed_b_two_sided",
    "clark_west": "normal_upper_tail",
    "diebold_mariano_hln": "student_t_two_sided",
}

#: Textbook Kiefer-Vogelsang Monte Carlo of the scalar Wald under the production HAC (P = 1).
#: Draw count and chunk match D-024's Granger tables; the seed base is distinct
#: so these draws are not D-024's six-restriction quantiles.
FIXED_B_DRAWS: Final[int] = 200_000
FIXED_B_CHUNK: Final[int] = 10_000
FIXED_B_SEED_BASE: Final[int] = 20261120

#: Fixed in advance: the two finite targets must agree to this absolute tolerance
#: (``rtol=0``) at every shared key. Contradictory targets are never averaged.
_TARGET_ATOL: Final[float] = 1e-12

#: An LRV at or below this fraction of ``mean(x**2)`` is numerically
#: indistinguishable from zero at the sample's own scale.
_DEGENERATE_VARIANCE: Final[float] = 1e-12

#: Pair-level reasons that make the operational gate ``fail`` rather than
#: ``not_established`` (plan 3.6 precedence).
_FAILING_PAIR_REASONS: Final[frozenset[str]] = frozenset({"no_mase_improvement", "gw_loss"})

#: The qualification every synthetic gate result carries (plan 3.6).
_SYNTHETIC_REASON: Final[str] = "synthetic - not an empirical result"

# --------------------------------------------------------------------------- #
# Private value types
# --------------------------------------------------------------------------- #


@dataclass(frozen=True, slots=True)
class _Refusal:
    """A private refusal: the reason a statistic could not be estimated."""

    reason: str


@dataclass(frozen=True, slots=True)
class _Lrv:
    """A computed Bartlett long-run variance and the integer lag it used."""

    long_run_variance: float
    lags: int


@dataclass(frozen=True, slots=True)
class _Estimate:
    """The numeric half of one statistic; ``_record`` turns it into a record."""

    status: EstimabilityStatus
    reason: str | None
    signed_statistic: float | None
    p_value: float | None
    degrees_of_freedom: float | None
    mean_differential: float | None
    mean_squared_loss_difference: float | None
    hac_lags: int | None
    long_run_variance: float | None


@dataclass(frozen=True, slots=True)
class _Member:
    """One validated frame: its keys, scoreability mask and numeric columns."""

    frame: pd.DataFrame
    keys: tuple[_PairKey, ...]
    scoreable: NDArray[np.bool_]
    targets: NDArray[np.float64]
    forecasts: NDArray[np.float64]


def _not_estimable(reason: str) -> _Estimate:
    """A refusal record: no numeric claim at all, never ``nan``/``inf``/``0.0``."""
    return _Estimate(
        status="not_estimable",
        reason=reason,
        signed_statistic=None,
        p_value=None,
        degrees_of_freedom=None,
        mean_differential=None,
        mean_squared_loss_difference=None,
        hac_lags=None,
        long_run_variance=None,
    )


# --------------------------------------------------------------------------- #
# Public records
# --------------------------------------------------------------------------- #


@dataclass(frozen=True, slots=True)
class TestStatistic:
    """One pairwise test at one horizon, with its own paired sample metadata.

    The p-value is a first-generation approximation under the test's own
    assumptions: for GW, the textbook Kiefer-Vogelsang (fixed-b) Monte Carlo of
    the scalar Wald under the production HAC kernel and Gaussian white noise; for DM+HLN, Student-t
    with T-1 df after the HLN factor; for CW, a one-sided normal. It is not
    exact under arbitrary serial dependence,
    refit-induced parameter uncertainty, structural breaks or model selection,
    and it is not adjusted for the multiplicity of six mandatory comparisons.
    ``status="not_estimable"`` means the sample cannot support the statistic at
    all; it is not evidence of no difference, and every optional numeric field is
    then ``None`` rather than a made-up number.

    ``mean_differential`` is the mean of the test's *own* differential (the
    squared-loss difference for GW and DM+HLN, CW's adjusted difference for CW);
    ``mean_squared_loss_difference`` is always ``mean(e_A**2 - e_B**2)``, where a
    negative value favours the model. ``verdict="descriptive"`` at h=12 carries a
    diagnostic p-value that must never be called significant (PR-15.5).
    """

    statistic: StatisticName
    role: InferenceRole
    model_id: str
    benchmark_id: str
    horizon: int
    signed_statistic: float | None
    p_value: float | None
    reference: ReferenceDistribution
    degrees_of_freedom: float | None
    mean_differential: float | None
    mean_squared_loss_difference: float | None
    n_obs: int
    n_eff: float | None
    hac_lags: int | None
    long_run_variance: float | None
    alpha: float
    loss: LossLabel
    status: EstimabilityStatus
    reason: str | None
    significant: bool | None
    verdict: Verdict


@dataclass(frozen=True, slots=True)
class PairReport:
    """One model-benchmark pair at one horizon: coverage, MASE and statistics.

    ``sample_id`` hashes the sorted paired ``(fold_id, h, origin)`` keys, so the
    metric and the statistics in this record provably refer to the same rows.
    Two MASE families are reported and must never be mixed: ``*_mase_*`` is
    ``evaluation.mase_score`` on the *pair-restricted* frame with the same
    denominator mapping for both members (the gate's comparison), while
    ``*_own_*`` is the same scorer on each member's own finite scored rows (a
    coverage-conditional description that is not comparable across pairs).
    Missing forecast rows stay visible in ``missing_model_keys``,
    ``missing_benchmark_keys`` and ``missing_fold_ids`` even when no statistic
    can be estimated: a pair with no overlap reports ``None`` MASE, never zero.

    ``missing_fold_ids`` lists the folds in which at least one required origin is
    absent from the model, the benchmark or both, so the pair loses an origin
    there. ``calendar_span_months`` and ``calendar_gap_count`` describe the
    paired calendar, not the required one. ``notes`` carries machine-readable
    tokens for serialisers -- ``zero_overlap``, ``calendar_gaps:N``,
    ``incomplete_folds:N`` -- and never changes an arithmetic result.
    """

    model_id: str
    benchmark_id: str
    horizon: int
    sample_id: str
    required_origins: int
    model_covered: int
    benchmark_covered: int
    paired_observations: int
    missing_model_keys: int
    missing_benchmark_keys: int
    missing_fold_ids: tuple[int, ...]
    calendar_span_months: int
    calendar_gap_count: int
    model_mase_mean: float | None
    model_mase_median: float | None
    benchmark_mase_mean: float | None
    benchmark_mase_median: float | None
    model_mase_per_fold: tuple[tuple[int, float], ...]
    benchmark_mase_per_fold: tuple[tuple[int, float], ...]
    model_own_mase_mean: float | None
    model_own_mase_median: float | None
    benchmark_own_mase_mean: float | None
    benchmark_own_mase_median: float | None
    model_own_coverage: int
    benchmark_own_coverage: int
    statistics: tuple[TestStatistic, ...]
    notes: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class BatteryReport:
    """The whole battery for one selected model/case/arm at one horizon.

    A report is a record of what was computed, not a success declaration: the
    registered h=6 conjunction is applied separately by ``gating_verdict``.
    ``provenance`` is a tuple of pairs rather than a mapping so the record stays
    hashable and immutable. ``synthetic`` marks a report built from synthetic
    inputs; such a report may exercise the gate, but its verdict is never an
    empirical result.
    """

    model_id: str
    case: str
    arm: str
    period: Period
    horizon: int
    mandatory_benchmarks: tuple[str, ...]
    pairs: tuple[PairReport, ...]
    synthetic: bool
    scope: str
    provenance: tuple[tuple[str, str], ...]
    alpha: float


@dataclass(frozen=True, slots=True)
class PairGateReason:
    """Why one mandatory pair did or did not satisfy the h=6 gate.

    ``mase_improvement`` is ``None`` when the pair's MASE is unavailable, and a
    tie is ``False``: the gate needs a strict improvement, so equal medians do
    not pass. ``gw_estimable``/``gw_verdict`` describe the primary test only;
    supplementary statistics never substitute for it. ``paired_observations``
    and ``required_origins`` are the pair's overlap and design counts: the gate
    currently has no coverage floor (a floor would be registered text), so a
    sparse mandatory pair can still pass when MASE and GW both hold.
    """

    benchmark_id: str
    paired_observations: int
    required_origins: int
    mase_available: bool
    mase_improvement: bool | None
    gw_estimable: bool
    gw_verdict: Verdict
    reasons: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class GatingVerdict:
    """The registered h=6 operational gate over the six mandatory benchmarks.

    ``pass`` means the conjunction was met on the supplied report; it is not a
    claim that the model is better on every estimand, because GW tests mean
    squared loss while the MASE half tests a median-of-folds absolute-error
    ratio. ``fail`` means the conjunction was not met and does not by itself
    establish statistical inferiority. ``not_established`` is not "equivalent".
    """

    status: GateStatus
    horizon: int
    alpha: float
    pairs: tuple[PairGateReason, ...]
    scope: str
    synthetic: bool
    reasons: tuple[str, ...]


@lru_cache(maxsize=1)
def mandatory_benchmarks() -> tuple[str, ...]:
    """The six mandatory benchmark ids, in registry order, never re-typed here.

    Derived from ``tuning.benchmarks.benchmark_catalogue`` so the panel identity
    cannot drift from the registry. The import is deferred because the registry
    pulls the benchmark adapters (and their fitting dependencies), which this
    pure module must stay importable without. The order is the registry's own and
    a unit test pins it; nothing is asserted at import time.
    """
    from .tuning.benchmarks import benchmark_catalogue

    return tuple(entry.benchmark_id for entry in benchmark_catalogue())


# --------------------------------------------------------------------------- #
# Private numeric core
# --------------------------------------------------------------------------- #


def _lag_weight(lag: int, *, lags: int, overlap_lags: int) -> float:
    """HAC weight for lag ``j``: 1 on the h-step overlap, Bartlett beyond it.

    Lags ``1 .. overlap_lags`` (``h-1`` on the production path) are the known
    MA structure of overlapping h-step losses and enter at weight 1. Lags
    beyond that, up to ``lags``, keep the Bartlett taper ``1 - j/(L+1)``.
    When ``L = h-1`` every included lag is untapered.
    """
    if lag < 1:
        raise ValueError(f"_lag_weight requires lag >= 1; got {lag}")
    if lag <= overlap_lags:
        return 1.0
    return 1.0 - lag / (lags + 1.0)


def _bartlett_lrv(
    values: NDArray[np.float64],
    lags: int,
    *,
    calendar_positions: NDArray[np.int64] | None = None,
    overlap_lags: int = 0,
) -> float:
    """Scalar long-run variance of ``values`` with ``lags`` months.

    ``gamma_j = (1/T) * sum_s grid[s] * grid[s-j]`` for ``j = 0..lags``, where
    ``grid`` holds the mean-centred values on the dense monthly grid from the
    smallest to the largest ``calendar_positions`` (``0..T-1`` when none are
    given) and ``0.0`` in unobserved slots. The denominator is always the
    observed count ``T``: never the grid length and never ``T-j``. Weights are
    1 on lags ``1 .. overlap_lags`` and Bartlett ``1 - j/(L+1)`` after that.
    ``overlap_lags=0`` recovers the fully tapered Bartlett estimator used by the
    finite-reference tests.

    The dense-grid placement is an algebraic rearrangement of the observed-pair
    sum, not imputation: unobserved slots contribute no product, no observation
    and no weight. The returned ``Omega`` is unscaled and undecided -- whether it
    is usable is the caller's estimability decision. A negative sample
    autocovariance at full weight can make Omega non-positive; that is refused
    upstream rather than being floored.
    """
    n_obs = int(values.size)
    if n_obs == 0:
        raise ValueError("_bartlett_lrv requires at least one observation")
    if lags < 0:
        raise ValueError(f"_bartlett_lrv requires lags >= 0; got {lags}")
    if calendar_positions is None:
        positions = np.arange(n_obs, dtype=np.int64)
    else:
        positions = np.asarray(calendar_positions, dtype=np.int64)
        if positions.size != n_obs:
            raise ValueError(
                f"_bartlett_lrv needs one calendar position per observation; "
                f"got {positions.size} positions for {n_obs} values"
            )
        if n_obs > 1 and bool(np.any(np.diff(positions) <= 0)):
            raise ValueError("_bartlett_lrv requires strictly ascending calendar positions")

    centred = values - float(values.mean())
    first = int(positions[0])
    grid = np.zeros(int(positions[-1]) - first + 1, dtype=np.float64)
    grid[positions - first] = centred

    if overlap_lags < 0:
        raise ValueError(f"_bartlett_lrv requires overlap_lags >= 0; got {overlap_lags}")
    omega = float(np.dot(grid, grid)) / n_obs
    for lag in range(1, lags + 1):
        autocovariance = float(np.dot(grid[lag:], grid[:-lag])) / n_obs
        omega += 2.0 * _lag_weight(lag, lags=lags, overlap_lags=overlap_lags) * autocovariance
    return omega


def _bandwidth(n_obs: int, horizon: int) -> int:
    """The prespecified Bartlett bandwidth ``max(h-1, floor(4*(T/100)^(2/9)))``.

    A deterministic sample-size-growing rule of thumb with the registered
    overlap floor (PR-16.4), not an empirically optimised bandwidth: ``L/T``
    shrinks as ``T`` grows, and the floor is never capped below ``horizon - 1``.
    It is a computational admissibility choice, not evidence that a small sample
    has adequate size or power.
    """
    if n_obs < 0:
        raise ValueError(f"_bandwidth requires n_obs >= 0; got {n_obs}")
    growth = math.floor(4.0 * math.pow(n_obs / 100.0, 2.0 / 9.0))
    return max(horizon - 1, growth)


def _hac(
    values: NDArray[np.float64], *, horizon: int, calendar_positions: NDArray[np.int64] | None,
) -> _Lrv | _Refusal:
    """The shared estimability gate plus the production HAC LRV of ``values``.

    Refuses, in order: fewer than three observations; ``T <= L+1``; a calendar
    span shorter than ``L+1`` months; a long-run variance that is non-finite or
    non-positive; and one that is numerically indistinguishable from zero at the
    sample's own scale. No epsilon is added, no absolute value is taken, and no
    degenerate sample is reported as a significant result. The calendar span is
    derived from ``calendar_positions`` so a gappy pair cannot pass a span check
    that only counted its surviving rows.
    """
    n_obs = int(values.size)
    if n_obs < 3:
        return _Refusal("too_few_observations")
    lags = _bandwidth(n_obs, horizon)
    if n_obs <= lags + 1:
        return _Refusal("too_few_observations")
    positions = (
        np.arange(n_obs, dtype=np.int64) if calendar_positions is None
        else np.asarray(calendar_positions, dtype=np.int64)
    )
    span = int(positions[-1]) - int(positions[0]) + 1
    if span < lags + 1:
        return _Refusal("insufficient_calendar_span")

    omega = _bartlett_lrv(
        values, lags, calendar_positions=positions, overlap_lags=max(horizon - 1, 0),
    )
    if not math.isfinite(omega) or omega <= 0.0:
        return _Refusal("nonpositive_long_run_variance")
    mean_square = float(np.mean(values * values))
    if math.isfinite(mean_square) and mean_square > 0.0 and omega <= _DEGENERATE_VARIANCE * mean_square:
        return _Refusal("degenerate_variance")
    return _Lrv(long_run_variance=omega, lags=lags)


def _standardised(
    values: NDArray[np.float64], lrv: _Lrv,
) -> float:
    """``mean(values) / sqrt(Omega/T)``, the signed z shared by GW and DM."""
    return float(values.mean()) / math.sqrt(lrv.long_run_variance / float(values.size))


@lru_cache(maxsize=None)
def _fixed_b_wald_draws(n_obs: int, lags: int, overlap_lags: int) -> tuple[float, ...]:
    """Sorted scalar Wald draws under Gaussian white noise (P = 1).

    Same meat construction as the notebook's ``fixedb_reference`` (D-024), with
    one restriction instead of six, and the production HAC weights: 1 on lags
    ``1 .. overlap_lags``, Bartlett after that. ``Omega = meat / T``,
    ``W = T * mean^2 / Omega``. The seed is
    ``FIXED_B_SEED_BASE + 1_000_000*overlap + 1000*L + T`` so a given
    ``(T, L, overlap)`` is deterministic and is not D-024's Granger table.
    """
    if n_obs < 1:
        raise ValueError(f"_fixed_b_wald_draws requires n_obs >= 1; got {n_obs}")
    if lags < 0:
        raise ValueError(f"_fixed_b_wald_draws requires lags >= 0; got {lags}")
    if overlap_lags < 0:
        raise ValueError(f"_fixed_b_wald_draws requires overlap_lags >= 0; got {overlap_lags}")
    rng = np.random.default_rng(FIXED_B_SEED_BASE + 1_000_000 * overlap_lags + 1000 * lags + n_obs)
    chunks: list[NDArray[np.float64]] = []
    n_chunks = FIXED_B_DRAWS // FIXED_B_CHUNK
    for _ in range(n_chunks):
        draws = rng.standard_normal((FIXED_B_CHUNK, n_obs))
        centered = draws - draws.mean(axis=1, keepdims=True)
        meat = np.einsum("rt,rt->r", centered, centered)
        for lag in range(1, lags + 1):
            gamma = np.einsum("rt,rt->r", centered[:, lag:], centered[:, :-lag])
            meat = meat + 2.0 * _lag_weight(lag, lags=lags, overlap_lags=overlap_lags) * gamma
        omega = meat / float(n_obs)
        z = np.sqrt(n_obs) * draws.mean(axis=1)
        chunks.append((z * z) / omega)
    return tuple(np.sort(np.concatenate(chunks)).tolist())


def _fixed_b_pvalue(z: float, *, n_obs: int, lags: int, overlap_lags: int) -> float:
    """Two-sided fixed-b p-value of signed z via its Wald ``z^2``.

    ``(#{W* >= z^2} + 1) / (N + 1)``, the same conservative count D-024 uses.
    """
    reference = np.asarray(_fixed_b_wald_draws(n_obs, lags, overlap_lags), dtype=np.float64)
    wald = float(z) * float(z)
    n_ge = int(reference.size) - int(np.searchsorted(reference, wald, side="left"))
    return (n_ge + 1) / (int(reference.size) + 1)


def _giacomini_white(
    differential: NDArray[np.float64], *, horizon: int, calendar_positions: NDArray[np.int64] | None = None,
) -> _Estimate:
    """GW on the squared-loss differential: two-sided fixed-b, no HLN factor.

    ``z = mean(d) / sqrt(Omega_d/T)``. ``Omega_d`` uses weight 1 on lags
    ``1 .. h-1`` and Bartlett beyond that. The p-value is the Kiefer-Vogelsang
    Monte Carlo of that same-kernel scalar Wald under Gaussian white noise, not
    ``2 * sf(|z|)``. DM+HLN and CW keep their own tail references but share this
    HAC. ``T`` is the paired observation count. The constant-instrument test speaks to unconditional mean
    loss under the procedure's own dependence and moment conditions; it is not
    a conditional or state-dependent comparison, and a small p does not make
    the point estimate large.
    """
    lrv = _hac(differential, horizon=horizon, calendar_positions=calendar_positions)
    if isinstance(lrv, _Refusal):
        return _not_estimable(lrv.reason)
    mean_differential = float(differential.mean())
    z = _standardised(differential, lrv)
    return _Estimate(
        status="estimable",
        reason=None,
        signed_statistic=z,
        p_value=_fixed_b_pvalue(
            z, n_obs=int(differential.size), lags=lrv.lags, overlap_lags=max(horizon - 1, 0),
        ),
        degrees_of_freedom=None,
        mean_differential=mean_differential,
        mean_squared_loss_difference=mean_differential,
        hac_lags=lrv.lags,
        long_run_variance=lrv.long_run_variance,
    )


def _clark_west(
    target: NDArray[np.float64],
    model_forecast: NDArray[np.float64],
    benchmark_forecast: NDArray[np.float64],
    *,
    horizon: int,
    calendar_positions: NDArray[np.int64] | None = None,
) -> _Estimate:
    """CW on the adjusted MSPE differential: upper-tail normal only.

    ``f = e_B**2 - e_A**2 + (f_A - f_B)**2``, ``z = mean(f)/sqrt(Omega_f/T)`` and
    ``p = sf(z)``. The forecast-difference adjustment is preserved; dropping it
    would make the statistic a re-signed raw loss test rather than the registered
    adjusted-MSPE one. The upper tail is the only tail tested, so a large
    negative statistic is inconclusive rather than a significant loss, and an
    upper-tail rejection is evidence for the adjusted alternative, not proof of
    lower realised raw MSE or lower median MASE.
    """
    error_model = target - model_forecast
    error_benchmark = target - benchmark_forecast
    loss_difference = error_model ** 2 - error_benchmark ** 2
    adjustment = (model_forecast - benchmark_forecast) ** 2
    # Clark-West's f puts the *benchmark* first: a positive f is evidence for the
    # model's adjusted MSPE, which is what the upper tail tests.
    adjusted = adjustment - loss_difference
    if not bool(np.isfinite(adjusted).all()):
        raise ValueError(
            "Clark-West adjusted differential is not finite; the supplied forecasts or "
            "targets overflow float64 when squared"
        )

    lrv = _hac(adjusted, horizon=horizon, calendar_positions=calendar_positions)
    if isinstance(lrv, _Refusal):
        return _not_estimable(lrv.reason)
    mean_adjusted = float(adjusted.mean())
    z = _standardised(adjusted, lrv)
    return _Estimate(
        status="estimable",
        reason=None,
        signed_statistic=z,
        p_value=float(stats.norm.sf(z)),
        degrees_of_freedom=None,
        mean_differential=mean_adjusted,
        mean_squared_loss_difference=float(loss_difference.mean()),
        hac_lags=lrv.lags,
        long_run_variance=lrv.long_run_variance,
    )


def _diebold_mariano_hln(
    differential: NDArray[np.float64], *, horizon: int, calendar_positions: NDArray[np.int64] | None = None,
) -> _Estimate:
    """DM with the HLN correction: Student-t(T-1), two-sided.

    ``c = sqrt((T + 1 - 2h + h(h-1)/T) / T)``, ``DM_HLN = c * z`` with
    ``z = mean(d)/sqrt(Omega_d/T)``, and ``p = 2 * sf_t(|DM_HLN|, T-1)``. Refuses
    ``T <= h`` and any pair with an internal missing month, because the original
    correction assumes a regularly spaced h-step sample and this module will not
    compress time to fake one. It is a small-sample approximation referred to
    ``T-1`` degrees of freedom -- not ``n_eff-1`` -- and never an exact size
    guarantee under arbitrary dependence.
    """
    n_obs = int(differential.size)
    # HLN's own count and gap refusals come first: ``T <= h`` always implies
    # ``T <= L+1`` because ``L >= h-1``, so the shared gate below would otherwise
    # mask both dedicated reason tokens.
    if n_obs <= horizon:
        return _not_estimable("too_few_observations_for_hln")
    if calendar_positions is not None:
        positions = np.asarray(calendar_positions, dtype=np.int64)
        if n_obs > 1 and bool(np.any(np.diff(positions) != 1)):
            return _not_estimable("irregular_hln_sample")

    lrv = _hac(differential, horizon=horizon, calendar_positions=calendar_positions)
    if isinstance(lrv, _Refusal):
        return _not_estimable(lrv.reason)

    correction_squared = (n_obs + 1 - 2 * horizon + horizon * (horizon - 1) / n_obs) / n_obs
    if not math.isfinite(correction_squared) or correction_squared <= 0.0:
        return _not_estimable("degenerate_variance")
    statistic = math.sqrt(correction_squared) * _standardised(differential, lrv)
    mean_differential = float(differential.mean())
    return _Estimate(
        status="estimable",
        reason=None,
        signed_statistic=statistic,
        p_value=2.0 * float(stats.t.sf(abs(statistic), df=n_obs - 1)),
        degrees_of_freedom=float(n_obs - 1),
        mean_differential=mean_differential,
        mean_squared_loss_difference=mean_differential,
        hac_lags=lrv.lags,
        long_run_variance=lrv.long_run_variance,
    )


def _verdict(
    statistic: StatisticName,
    *,
    horizon: int,
    status: EstimabilityStatus,
    p_value: float | None,
    signed_statistic: float | None,
) -> tuple[Verdict, bool | None]:
    """The one tail-aware direction guard, shared by every statistic.

    GW and DM+HLN are two-sided, so their sign carries the direction: a rejection
    with a negative signed statistic is a ``win`` and a positive one a ``loss``.
    CW is upper-tail only, so a rejection is a ``win`` on adjusted MSPE and the
    lower tail is never turned into a manufactured loss. h=12 is descriptive
    regardless of its diagnostic p-value (PR-15.5), and a non-estimable record
    makes no claim at all. An estimable record always carries both a p-value and
    a signed statistic; if one were ever missing, no rejection is claimed.
    """
    if status != "estimable":
        return "not_estimable", None
    if horizon in DESCRIPTIVE_HORIZONS:
        return "descriptive", None
    if p_value is None or signed_statistic is None:
        return "inconclusive", False
    if statistic == "clark_west":
        if p_value <= ALPHA:
            return "win", True
        return "inconclusive", False
    if p_value <= ALPHA:
        if signed_statistic < 0.0:
            return "win", True
        if signed_statistic > 0.0:
            return "loss", True
    return "inconclusive", False


# --------------------------------------------------------------------------- #
# Public entry points
# --------------------------------------------------------------------------- #


def compare(
    frames: Mapping[str, pd.DataFrame],
    *,
    model_id: str,
    benchmarks: Sequence[str],
    horizon: int,
    mase_denominators: Mapping[tuple[int, int], float],
    required_origins: pd.DataFrame,
    period: Period,
    case: str,
    arm: str,
) -> BatteryReport:
    """Build the A-15 battery for one model against each selected benchmark.

    Each pair is intersected separately -- model scoreable, benchmark scoreable
    and the design's required origins -- so an unrelated poorly covered benchmark
    cannot shrink another pair, and every pair keeps its own coverage and sample
    identity. Inputs are validated before any arithmetic; a malformed frame,
    horizon, key, duplicate origin, contradictory target or non-positive MASE
    denominator raises ``ValueError`` with the model, horizon and key named. An
    origin may be written on either month boundary -- the 1st or the last day of
    its month -- and is normalised to the month's first day before pairing, so
    both conventions give the identical report; a mid-month date is refused. A
    *valid* pair with no overlap, too few observations, a degenerate variance or
    an unsupported HLN gap pattern instead yields a typed ``not_estimable``
    statistic with its reason and its coverage intact, never a made-up p-value.

    The result is a record, not a verdict: apply ``gating_verdict`` for the h=6
    conjunction. ``synthetic`` is set from ``period`` alone, so a synthetic
    report cannot masquerade as an empirical one.
    """
    horizon = _require_horizon(horizon, model_id=model_id)
    _require_period(period, model_id=model_id, horizon=horizon)
    model_id = _require_text(model_id, label="model_id", model_id=model_id, horizon=horizon)
    case = _require_text(case, label="case", model_id=model_id, horizon=horizon)
    arm = _require_text(arm, label="arm", model_id=model_id, horizon=horizon)
    selected = _require_benchmarks(benchmarks, model_id=model_id, horizon=horizon)

    if model_id not in frames:
        raise ValueError(f"model {model_id!r} h={horizon}: frames has no entry for the model id")
    required = _require_required_origins(required_origins, model_id=model_id, horizon=horizon)
    required_set = frozenset(required)

    model_member = _member(
        frames[model_id], label="model frame", model_id=model_id, horizon=horizon, required=required_set,
    )
    pairs: list[PairReport] = []
    for benchmark_id in selected:
        if benchmark_id not in frames:
            raise ValueError(
                f"model {model_id!r} h={horizon}: frames has no entry for benchmark {benchmark_id!r}"
            )
        benchmark_member = _member(
            frames[benchmark_id],
            label=f"benchmark frame {benchmark_id!r}",
            model_id=model_id,
            horizon=horizon,
            required=required_set,
        )
        pairs.append(
            _pair_report(
                model_id=model_id,
                benchmark_id=benchmark_id,
                horizon=horizon,
                model=model_member,
                benchmark=benchmark_member,
                required=required,
                mase_denominators=mase_denominators,
            )
        )

    return BatteryReport(
        model_id=model_id,
        case=case,
        arm=arm,
        period=period,
        horizon=horizon,
        mandatory_benchmarks=mandatory_benchmarks(),
        pairs=tuple(pairs),
        synthetic=period == "synthetic",
        scope=f"{period}/{case}/{arm}/h={horizon}",
        provenance=(
            ("source", "abacus_core.inference.compare"),
            ("model_id", model_id),
            ("case", case),
            ("arm", arm),
            ("period", period),
            ("horizon", str(horizon)),
        ),
        alpha=ALPHA,
    )


def gating_verdict(report: BatteryReport) -> GatingVerdict:
    """The registered h=6 operational gate: MASE **and** GW, all six benchmarks.

    Consumes the MASE and GW already bound inside the report; it implements no
    scorer and accepts no detached caller boolean. Each mandatory pair must show
    a strict median-of-folds MASE improvement (a tie is not a beat) on that
    pair's own origins and scales, and an estimable GW whose verdict is ``win``
    at alpha 0.10. Any evaluable pair without the strict improvement, or with a
    significant GW loss, makes the whole conjunction ``fail``; otherwise any
    unavailable MASE, unestimable or inconclusive GW, or zero-overlap pair leaves
    it ``not_established``; only a complete six-way conjunction is ``pass``.
    Supplementary CW/DM records never substitute for GW, and optional ``uc_sv``
    results are reported but never enter the gate.

    Refuses a horizon other than 6, a validation-period report, a duplicate or
    missing mandatory benchmark, a report whose mandatory panel disagrees with
    the registry, an alpha other than 0.10, a pair whose sample id is not a
    SHA-256 of its own paired keys, and a pair missing its GW record. Mandatory
    pairs are *not* required to share one sample id: PR-14.3/D-094 intersect
    each pair separately, so unequal benchmark coverage is the designed case.
    A synthetic report may exercise the rule but carries the explicit "not an
    empirical result" qualification.
    """
    if not isinstance(report, BatteryReport):
        raise ValueError("gating_verdict requires a BatteryReport")
    if report.horizon != GATING_HORIZON:
        raise ValueError(
            f"gating_verdict applies to h={GATING_HORIZON} only; report horizon is {report.horizon}"
        )
    if report.period not in _PERIODS:
        raise ValueError(f"report period {report.period!r} is not one of {_PERIODS}")
    if report.period == "validation":
        raise ValueError(
            "gating_verdict refuses a validation-period report; the operational gate is not "
            "evaluated on validation rows"
        )
    if report.alpha != ALPHA:
        raise ValueError(f"report alpha {report.alpha!r} is not the registered {ALPHA!r}")

    registered = mandatory_benchmarks()
    if tuple(report.mandatory_benchmarks) != registered:
        raise ValueError(
            f"report mandatory_benchmarks {report.mandatory_benchmarks!r} do not match the "
            f"benchmark registry {registered!r}"
        )

    by_id: dict[str, PairReport] = {}
    for pair in report.pairs:
        if pair.benchmark_id in by_id:
            raise ValueError(f"report repeats benchmark {pair.benchmark_id!r}")
        if pair.horizon != report.horizon:
            raise ValueError(
                f"pair {pair.benchmark_id!r} carries horizon {pair.horizon} but the report "
                f"carries horizon {report.horizon}"
            )
        by_id[pair.benchmark_id] = pair

    missing = [benchmark_id for benchmark_id in registered if benchmark_id not in by_id]
    if missing:
        raise ValueError(f"report is missing mandatory benchmark(s) {missing}")

    # Every pair carries its OWN sample identity: PR-14.3/D-094 intersect each
    # pair separately, so two benchmarks that reached different origins must
    # have different ids, and the gate combines them anyway -- it combines
    # per-pair verdicts, not one pooled sample. Requiring the six ids to agree
    # would make the gate unusable on any real panel, where coverage differs.
    # What must agree is the required-origin *design*, which is identical by
    # construction, so it is not policed here.
    for benchmark_id in registered:
        sample_id = by_id[benchmark_id].sample_id
        if by_id[benchmark_id].paired_observations > 0 and not _is_sha256_hex(sample_id):
            raise ValueError(
                f"pair {benchmark_id!r} carries a malformed sample id {sample_id!r}; "
                "a pair's identity must be the SHA-256 of its own paired keys"
            )

    pair_reasons: list[PairGateReason] = []
    for benchmark_id in registered:
        pair = by_id[benchmark_id]
        reasons: list[str] = []

        model_median = pair.model_mase_median
        benchmark_median = pair.benchmark_mase_median
        mase_available = model_median is not None and benchmark_median is not None
        mase_improvement: bool | None = None
        if model_median is None or benchmark_median is None:
            reasons.append("mase_unavailable")
        else:
            mase_improvement = model_median < benchmark_median
            if not mase_improvement:
                reasons.append("no_mase_improvement")

        gw = next(
            (record for record in pair.statistics if record.statistic == "giacomini_white"), None,
        )
        if gw is None:
            raise ValueError(
                f"pair {benchmark_id!r} carries no Giacomini-White record; the primary test "
                "cannot be skipped or replaced by a supplementary one"
            )
        gw_estimable = gw.status == "estimable"
        gw_verdict: Verdict = gw.verdict
        if not gw_estimable:
            reasons.append("gw_not_estimable")
        elif gw_verdict == "loss":
            reasons.append("gw_loss")
        elif gw_verdict != "win":
            reasons.append("gw_inconclusive")

        if pair.paired_observations == 0:
            reasons.append("zero_overlap")

        pair_reasons.append(
            PairGateReason(
                benchmark_id=benchmark_id,
                paired_observations=pair.paired_observations,
                required_origins=pair.required_origins,
                mase_available=mase_available,
                mase_improvement=mase_improvement,
                gw_estimable=gw_estimable,
                gw_verdict=gw_verdict,
                reasons=tuple(reasons),
            )
        )

    failing = any(
        reason in _FAILING_PAIR_REASONS
        for pair_reason in pair_reasons
        for reason in pair_reason.reasons
    )
    blocked = any(pair_reason.reasons for pair_reason in pair_reasons)
    status: GateStatus = "fail" if failing else ("not_established" if blocked else "pass")

    report_reasons: list[str] = []
    if report.synthetic:
        report_reasons.append(_SYNTHETIC_REASON)

    return GatingVerdict(
        status=status,
        horizon=report.horizon,
        alpha=ALPHA,
        pairs=tuple(pair_reasons),
        scope=report.scope,
        synthetic=report.synthetic,
        reasons=tuple(report_reasons),
    )


def compare_panels(
    model_panel: pd.DataFrame,
    benchmark_panel: pd.DataFrame,
    *,
    model_mase_reference: pd.DataFrame,
    benchmark_mase_reference: pd.DataFrame,
    model_manifest: Mapping[str, object],
    benchmark_manifest: Mapping[str, object],
    model_id: str,
    benchmarks: Sequence[str],
    horizon: int,
    required_origins: pd.DataFrame,
    period: Period,
    case: str,
    arm: str,
) -> BatteryReport:
    """Panel adapter over :func:`compare` for persisted ST-GNN and benchmark panels.

    The caller has already read both panels with the verified readers in
    ``model.artefacts``: ``read_panel`` recomputes the SHA-256 digests of the
    panel, its scoring mask, its targets and its MASE reference and refuses a
    panel from another freeze. This function therefore performs **no file I/O and
    no fresh cryptographic verification of the panels** -- it trusts those
    readers, projects the five battery columns plus ``scored``, checks that the
    rows are the scope the caller asked for, and delegates every number to
    :func:`compare`. It never re-implements a statistic, and the manifest it is
    handed is a description, not a proof.

    A panel checksum proves that the bytes on disk are the bytes the writer
    recorded: consistency, not provenance, and not completeness. It cannot show
    that a forecast was the mean of a complete five-seed ensemble, so a panel
    digest is never evidence that a fit finished every seed. The two freezes are
    legitimately different digests -- the ST-GNN panel's ``freeze_digest`` names
    the tuning freeze, the benchmark panel's names the benchmark freeze -- so the
    adapter never compares them to each other; each is validated against its own
    expectation by the caller's reader.

    The column names mirror ``model.artefacts``, whose ``PANEL_COLUMNS``,
    ``MASE_REFERENCE_COLUMNS`` and ``PANEL_PERIODS`` this module re-declares
    beside ``_PANEL_COLUMNS`` rather than importing: ``artefacts`` pulls the
    filesystem code and this module must stay importable as a pure function.
    ``scored`` is optional here and passed through unchanged when the panel
    carries it, because a frame without it lets :func:`compare` infer
    scoreability from finiteness alone.

    Scope is checked in two different ways. The model panel must hold exactly one
    ``model_id`` -- the argument -- and every row's ``case`` and ``arm`` must be
    the requested ones. The benchmark panel's rows are written with
    ``case="cpi_only"`` and ``arm="arm1"`` because that is how the common
    baselines are persisted, and that writer convention is not a scope mismatch;
    the adapter therefore **ignores ``case`` and ``arm`` on benchmark rows** and
    checks only that the panel's ``model_id`` values are exactly ``benchmarks``.

    The report period comes from the manifests, never from a caller's guess. Both
    must record one and they must agree. ``"smoke"`` -- the fixture period -- maps
    to the report period ``"synthetic"`` and to nothing else: a smoke panel is
    never reported as ``"test"``. A ``"validation"`` or ``"test"`` manifest must
    equal the requested period, and a requested ``"synthetic"`` period with a
    non-smoke manifest is refused, because a smoke fixture is the only synthetic
    panel source.

    MASE scales are merged over the *union* of the two references' ``(fold_id,
    h)`` keys; the two sides need not cover the same folds, because each panel
    only scores the folds it reached. Where both tables hold a key the scales
    must be exactly equal -- they were parsed from CSV, so the comparison is
    ``float(a) == float(b)`` -- and a disagreement raises naming the key and both
    values. Every supplied scale must be finite and strictly positive. A smoke
    panel's placeholder scale of ``1.0`` is *not* rejected here: this function
    cannot tell a placeholder from a real scale, so that judgement belongs to the
    caller, and a placeholder is not a real MASE reference.

    :func:`compare` synthesises ``scope`` and ``provenance`` for a frame-based
    call, so the returned record is stamped with the panel identity instead:
    ``scope`` becomes ``panel/<period>/<case>/<arm>/h=<horizon>`` and
    ``provenance`` gains both panel digests and both row counts, sorted by key so
    the record stays deterministic. The digests are recorded, never compared.
    """
    horizon = _require_horizon(horizon, model_id=model_id)
    _require_period(period, model_id=model_id, horizon=horizon)
    model_id = _require_text(model_id, label="model_id", model_id=model_id, horizon=horizon)
    case = _require_text(case, label="case", model_id=model_id, horizon=horizon)
    arm = _require_text(arm, label="arm", model_id=model_id, horizon=horizon)
    selected = _require_benchmarks(benchmarks, model_id=model_id, horizon=horizon)
    resolved = _resolve_panel_period(
        model_manifest, benchmark_manifest, requested=period, model_id=model_id, horizon=horizon,
    )

    _require_model_panel_scope(
        model_panel, model_id=model_id, case=case, arm=arm, horizon=horizon,
    )
    _require_benchmark_panel_ids(
        benchmark_panel, selected, model_id=model_id, horizon=horizon,
    )

    frames: dict[str, pd.DataFrame] = {
        model_id: _panel_frame(
            model_panel, label="model panel", model_id=model_id, horizon=horizon,
        )
    }
    for benchmark_id in selected:
        frames[benchmark_id] = _panel_frame(
            benchmark_panel.loc[benchmark_panel["model_id"] == benchmark_id],
            label=f"benchmark panel rows {benchmark_id!r}",
            model_id=model_id,
            horizon=horizon,
        )

    model_scales = _panel_scales(
        model_mase_reference, label="model MASE reference", model_id=model_id, horizon=horizon,
    )
    benchmark_scales = _panel_scales(
        benchmark_mase_reference, label="benchmark MASE reference", model_id=model_id, horizon=horizon,
    )
    denominators = _merge_panel_scales(
        model_scales, benchmark_scales, model_id=model_id, horizon=horizon,
    )

    report = compare(
        frames,
        model_id=model_id,
        benchmarks=selected,
        horizon=horizon,
        mase_denominators=denominators,
        required_origins=required_origins,
        period=resolved,
        case=case,
        arm=arm,
    )
    provenance = tuple(
        sorted(
            report.provenance
            + (
                ("model_panel_digest", str(model_manifest.get("panel_digest", ""))),
                ("benchmark_panel_digest", str(benchmark_manifest.get("panel_digest", ""))),
                ("model_panel_rows", str(len(model_panel))),
                ("benchmark_panel_rows", str(len(benchmark_panel))),
            )
        )
    )
    return dataclasses.replace(
        report,
        scope=f"panel/{resolved}/{case}/{arm}/h={horizon}",
        provenance=provenance,
    )


def compare_arm_pair(
    model_frame: pd.DataFrame,
    control_frame: pd.DataFrame,
    *,
    model_id: str,
    control_id: str,
    horizon: int,
    mase_denominators: Mapping[tuple[int, int], float],
    required_origins: pd.DataFrame,
) -> PairReport:
    """One GW-only contrast between two graph arms, on their own paired origins.

    This is the inference half of the PR-8.3 attribution verdict (Task 6b.2.4 /
    #87). ``model_frame`` is Arm 1 and ``control_frame`` is Arm 4 or Arm 5, in
    that order, so the loss differential is ``err_model**2 - err_benchmark**2``
    exactly as for a benchmark pair and a negative signed statistic favours
    Arm 1. The two arms are intersected with each other *and* with the design's
    required origins -- never with a third arm -- so unequal coverage between
    the two contrasts cannot shrink either sample.

    The arm pair is not a benchmark: it has no ``DISPATCH`` row, so CW and
    DM+HLN are deliberately not dispatched and the six-benchmark
    :func:`gating_verdict` is untouched. Everything numeric (coverage, the
    pair-bound MASE, the HAC/GEV p-value, the direction guard and the record
    types) is :func:`_pair_report`'s, with ``statistics`` overridden to GW
    alone; no statistical code is repeated here.

    The result is a record, not a verdict. ``benchmark_id`` names the control
    arm: the field keeps its pair-report name, and the caller must read it as
    "comparator". Inputs are validated exactly as for :func:`compare`; a
    malformed frame, key, duplicate origin, contradictory target or non-positive
    MASE denominator raises, while a valid pair with no overlap, too few
    observations or a degenerate variance yields a typed ``not_estimable`` GW.
    """
    horizon = _require_horizon(horizon, model_id=model_id)
    model_id = _require_text(model_id, label="model_id", model_id=model_id, horizon=horizon)
    control_id = _require_text(control_id, label="control_id", model_id=model_id, horizon=horizon)
    if control_id == model_id:
        raise ValueError(
            f"model {model_id!r} h={horizon}: the control id must differ from the model id; "
            "an arm pair contrasts two distinct panels"
        )
    required = _require_required_origins(required_origins, model_id=model_id, horizon=horizon)
    required_set = frozenset(required)

    model_member = _member(
        model_frame, label="model frame", model_id=model_id, horizon=horizon, required=required_set,
    )
    control_member = _member(
        control_frame,
        label=f"control frame {control_id!r}",
        model_id=model_id,
        horizon=horizon,
        required=required_set,
    )
    return _pair_report(
        model_id=model_id,
        benchmark_id=control_id,
        horizon=horizon,
        model=model_member,
        benchmark=control_member,
        required=required,
        mase_denominators=mase_denominators,
        statistics=("giacomini_white",),
    )


# --------------------------------------------------------------------------- #
# Private validation
# --------------------------------------------------------------------------- #


def _require_horizon(horizon: int, *, model_id: str) -> int:
    """Refuse a horizon that is not an exact supported integer (never a bool)."""
    if isinstance(horizon, bool) or not isinstance(horizon, int):
        raise ValueError(f"model {model_id!r}: horizon must be an exact int; got {horizon!r}")
    if horizon not in SUPPORTED_HORIZONS:
        raise ValueError(
            f"model {model_id!r}: horizon {horizon} is not one of the supported {SUPPORTED_HORIZONS}"
        )
    return int(horizon)


def _require_period(period: Period, *, model_id: str, horizon: int) -> None:
    """Refuse a period outside the three registered literals."""
    if not isinstance(period, str) or period not in _PERIODS:
        raise ValueError(
            f"model {model_id!r} h={horizon}: period must be one of {_PERIODS}; got {period!r}"
        )


def _require_text(value: str, *, label: str, model_id: str, horizon: int) -> str:
    """Refuse an empty or whitespace-only label, returning it unchanged."""
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"model {model_id!r} h={horizon}: {label} must be a non-empty str; got {value!r}")
    return value


def _require_benchmarks(
    benchmarks: Sequence[str], *, model_id: str, horizon: int,
) -> tuple[str, ...]:
    """Refuse an empty, duplicated, self-referential or undispatched panel."""
    if isinstance(benchmarks, (str, bytes, bytearray)):
        raise ValueError(
            f"model {model_id!r} h={horizon}: benchmarks must be a sequence of ids, not a string"
        )
    selected = tuple(benchmarks)
    if not selected:
        raise ValueError(f"model {model_id!r} h={horizon}: benchmarks must name at least one benchmark")
    for benchmark_id in selected:
        _require_text(benchmark_id, label="benchmark id", model_id=model_id, horizon=horizon)
    duplicates = sorted({benchmark_id for benchmark_id in selected if selected.count(benchmark_id) > 1})
    if duplicates:
        raise ValueError(f"model {model_id!r} h={horizon}: duplicate benchmark id(s) {duplicates}")
    if model_id in selected:
        raise ValueError(f"model {model_id!r} h={horizon}: benchmarks must not contain the model id")
    unknown = [benchmark_id for benchmark_id in selected if benchmark_id not in DISPATCH]
    if unknown:
        raise ValueError(
            f"model {model_id!r} h={horizon}: no dispatch entry for benchmark id(s) {unknown}"
        )
    return selected


def _require_panel_columns(
    frame: pd.DataFrame, columns: Sequence[str], *, label: str, model_id: str, horizon: int,
) -> None:
    """Refuse a panel or MASE reference missing a column the adapter reads."""
    if not isinstance(frame, pd.DataFrame):
        raise ValueError(
            f"{label} for model {model_id!r} h={horizon}: must be a DataFrame; "
            f"got {type(frame).__name__}"
        )
    missing = [column for column in columns if column not in frame.columns]
    if missing:
        raise ValueError(
            f"{label} for model {model_id!r} h={horizon}: missing column(s) {missing}; "
            f"a stored panel carries {_PANEL_COLUMNS}"
        )


def _panel_frame(
    panel: pd.DataFrame, *, label: str, model_id: str, horizon: int,
) -> pd.DataFrame:
    """The five battery columns plus ``scored`` when the panel carries it.

    ``scored`` is passed through unchanged, never recomputed: an unscored row is
    a declared exclusion even when its target and forecast happen to be finite.
    A panel without the column yields a frame without it, which lets ``compare``
    infer scoreability from finiteness.
    """
    _require_panel_columns(panel, FRAME_COLUMNS, label=label, model_id=model_id, horizon=horizon)
    columns = list(FRAME_COLUMNS)
    if "scored" in panel.columns:
        columns.append("scored")
    return panel.loc[:, columns].reset_index(drop=True)


def _require_model_panel_scope(
    panel: pd.DataFrame, *, model_id: str, case: str, arm: str, horizon: int,
) -> None:
    """Refuse a model panel that is not exactly the requested model, case and arm."""
    _require_panel_columns(
        panel, ("model_id", "case", "arm"), label="model panel", model_id=model_id, horizon=horizon,
    )
    present = sorted(set(panel["model_id"].tolist()))
    if present != [model_id]:
        raise ValueError(
            f"the model panel for model {model_id!r} h={horizon} carries model_id value(s) "
            f"{present}; one comparison takes exactly one selected model"
        )
    for column, expected in (("case", case), ("arm", arm)):
        values = sorted(set(panel[column].tolist()))
        if values != [expected]:
            raise ValueError(
                f"the model panel for model {model_id!r} h={horizon} carries {column} value(s) "
                f"{values}; the selected scope is {expected!r}"
            )


def _require_benchmark_panel_ids(
    panel: pd.DataFrame, selected: Sequence[str], *, model_id: str, horizon: int,
) -> None:
    """Refuse a benchmark panel whose ids are not exactly the requested set.

    ``case`` and ``arm`` are deliberately not checked: the common baselines are
    persisted with ``case="cpi_only"`` and ``arm="arm1"``, a writer convention
    rather than a scope mismatch.
    """
    _require_panel_columns(
        panel, ("model_id",), label="benchmark panel", model_id=model_id, horizon=horizon,
    )
    present = sorted(set(panel["model_id"].tolist()))
    expected = sorted(selected)
    if present != expected:
        raise ValueError(
            f"the benchmark panel for model {model_id!r} h={horizon} carries model_id value(s) "
            f"{present}; expected exactly {expected} "
            f"(missing {sorted(set(expected) - set(present))}, "
            f"extra {sorted(set(present) - set(expected))})"
        )


def _panel_scales(
    reference: pd.DataFrame, *, label: str, model_id: str, horizon: int,
) -> dict[tuple[int, int], float]:
    """``(fold_id, h) -> scale`` from one MASE reference, refusing a bad scale."""
    _require_panel_columns(
        reference, _PANEL_MASE_REFERENCE_COLUMNS, label=label, model_id=model_id, horizon=horizon,
    )
    folds = _require_integer_column(reference, "fold_id", label=label, model_id=model_id, horizon=horizon)
    horizons = _require_integer_column(reference, "h", label=label, model_id=model_id, horizon=horizon)
    scales = _require_numeric_column(reference, "scale", label=label, model_id=model_id, horizon=horizon)
    result: dict[tuple[int, int], float] = {}
    for fold, h, raw in zip(folds, horizons, scales):
        key = (int(fold), int(h))
        value = float(raw)
        if not math.isfinite(value) or value <= 0.0:
            raise ValueError(
                f"{label} for model {model_id!r} h={horizon}: the MASE scale for "
                f"(fold_id, h) = {key} must be finite and strictly positive; got {value!r}"
            )
        if key in result:
            raise ValueError(
                f"{label} for model {model_id!r} h={horizon}: repeats the (fold_id, h) key {key}"
            )
        result[key] = value
    return result


def _merge_panel_scales(
    model_scales: Mapping[tuple[int, int], float],
    benchmark_scales: Mapping[tuple[int, int], float],
    *, model_id: str, horizon: int,
) -> dict[tuple[int, int], float]:
    """The union of both references, refusing a shared key whose scales differ.

    The two key sets are never required to be equal: each panel scores only the
    folds it reached. A shared key, though, names one fold's denominator, so both
    tables must carry the same value for it.
    """
    merged = dict(model_scales)
    for key in sorted(set(model_scales) & set(benchmark_scales)):
        model_scale = float(model_scales[key])
        benchmark_scale = float(benchmark_scales[key])
        if model_scale != benchmark_scale:
            raise ValueError(
                f"model {model_id!r} h={horizon}: the MASE scale for (fold_id, h) = {key} "
                f"differs between the panels: the model panel says {model_scale!r}, the "
                f"benchmark panel says {benchmark_scale!r}; one shared key carries one scale"
            )
    merged.update(benchmark_scales)
    return merged


def _resolve_panel_period(
    model_manifest: Mapping[str, object],
    benchmark_manifest: Mapping[str, object],
    *, requested: Period, model_id: str, horizon: int,
) -> Period:
    """The report period for one comparison, or ``ValueError`` naming the mismatch.

    A ``smoke`` fixture manifest maps to ``synthetic`` and to nothing else -- a
    smoke panel is never reported as ``test`` -- while a ``validation`` or
    ``test`` manifest must equal the requested period.
    """
    model_period = model_manifest.get("period")
    benchmark_period = benchmark_manifest.get("period")
    for label, value in (
        ("model panel manifest", model_period),
        ("benchmark panel manifest", benchmark_period),
    ):
        if value not in _PANEL_PERIODS:
            raise ValueError(
                f"model {model_id!r} h={horizon}: the {label} must carry a panel period, "
                f"one of {_PANEL_PERIODS}; got {value!r}"
            )
    if model_period != benchmark_period:
        raise ValueError(
            f"model {model_id!r} h={horizon}: the model panel manifest says period "
            f"{model_period!r} but the benchmark panel manifest says {benchmark_period!r}; "
            "one comparison needs one period"
        )
    if model_period == "smoke":
        if requested != "synthetic":
            raise ValueError(
                f"model {model_id!r} h={horizon}: a smoke panel is a synthetic fixture and "
                f"maps to period 'synthetic' only; the requested period is {requested!r}"
            )
        return "synthetic"
    if requested != model_period:
        raise ValueError(
            f"model {model_id!r} h={horizon}: the panel manifests record period "
            f"{model_period!r} but the requested period is {requested!r}; they must agree"
        )
    return requested


def _require_integer_column(
    frame: pd.DataFrame, column: str, *, label: str, model_id: str, horizon: int,
) -> NDArray[np.int64]:
    """Refuse a key column that is not integral, non-null and finite."""
    series = frame[column]
    dtype = series.dtype
    integral_dtype = pd.api.types.is_integer_dtype(dtype) or pd.api.types.is_float_dtype(dtype)
    if pd.api.types.is_bool_dtype(dtype) or not integral_dtype:
        raise ValueError(
            f"{label} for model {model_id!r} h={horizon}: column {column!r} must hold integers; "
            f"got dtype {dtype}"
        )
    if bool(series.isna().any()):
        raise ValueError(
            f"{label} for model {model_id!r} h={horizon}: column {column!r} has null value(s)"
        )
    values = series.to_numpy(dtype=np.float64)
    if not bool(np.isfinite(values).all()):
        raise ValueError(
            f"{label} for model {model_id!r} h={horizon}: column {column!r} has non-finite value(s)"
        )
    rounded = np.rint(values)
    if not bool(np.array_equal(values, rounded)):
        raise ValueError(
            f"{label} for model {model_id!r} h={horizon}: column {column!r} has non-integral value(s)"
        )
    # numpy's stubs type ``astype`` as ``Any``; the declared intermediate keeps
    # the strict ``warn_return_any`` check honest instead of returning ``Any``.
    integral: NDArray[np.int64] = rounded.astype(np.int64)
    return integral


def _require_origin_column(
    frame: pd.DataFrame, *, label: str, model_id: str, horizon: int,
) -> pd.DatetimeIndex:
    """Validate ``origin`` and return its canonical month key.

    An origin must be timezone-naive and sit exactly on a month boundary: the
    first day of its month (the frame convention) or its last day (the notebook's
    ``timing`` grid). Both spellings name the same month, so every origin is
    returned as the month's first day -- before any duplicate check, pairing,
    coverage count or ``sample_id`` sees it -- and a month-end frame and a
    month-start frame over the same months produce the identical report. A
    mid-month date is refused, naming the value.
    """
    series = frame["origin"]
    if not pd.api.types.is_datetime64_any_dtype(series.dtype):
        raise ValueError(
            f"{label} for model {model_id!r} h={horizon}: column 'origin' must be datetime; "
            f"got dtype {series.dtype}"
        )
    if series.dt.tz is not None:
        raise ValueError(
            f"{label} for model {model_id!r} h={horizon}: column 'origin' must be timezone-naive"
        )
    if bool(series.isna().any()):
        raise ValueError(
            f"{label} for model {model_id!r} h={horizon}: column 'origin' has null value(s)"
        )
    origins = pd.DatetimeIndex(series)
    months = origins.to_period("M")
    month_start = months.to_timestamp()
    month_end = months.to_timestamp(how="end").normalize()
    on_boundary = (origins == month_start) | (origins == month_end)
    if not bool(on_boundary.all()):
        position = int(np.flatnonzero(~on_boundary)[0])
        raise ValueError(
            f"{label} for model {model_id!r} h={horizon}: origin "
            f"{origins[position].isoformat()} is not a month boundary; an origin must be the "
            "first or the last day of its month"
        )
    return month_start


def _require_numeric_column(
    frame: pd.DataFrame, column: str, *, label: str, model_id: str, horizon: int,
) -> NDArray[np.float64]:
    """Refuse a target/forecast column that is not real-numeric, or holds infinity.

    A NaN is the declared "not scored" convention and stays visible in the
    coverage counts. An **infinite** value is not: plan §3.1 separates a declared
    missing forecast from a numerical failure, and a forecast that overflowed
    must not be absorbed into the missingness mask where it would silently shrink
    the pair sample. Text, objects and booleans are malformed input either way.
    """
    series = frame[column]
    dtype = series.dtype
    real_dtype = pd.api.types.is_float_dtype(dtype) or pd.api.types.is_integer_dtype(dtype)
    if pd.api.types.is_bool_dtype(dtype) or not real_dtype:
        raise ValueError(
            f"{label} for model {model_id!r} h={horizon}: column {column!r} must be numeric; "
            f"got dtype {dtype}"
        )
    values = series.to_numpy(dtype=np.float64)
    infinite = np.isinf(values)
    if bool(infinite.any()):
        position = int(np.flatnonzero(infinite)[0])
        raise ValueError(
            f"{label} for model {model_id!r} h={horizon}: column {column!r} holds an infinite "
            f"value at row {position}; an overflowed target or forecast is an error, not a "
            "declared missing forecast (a NaN or an unscored row is)"
        )
    return values


def _require_required_origins(
    required_origins: pd.DataFrame, *, model_id: str, horizon: int,
) -> tuple[_PairKey, ...]:
    """Validate the design's expected keys and return them in frame order.

    Origins accept either month boundary and are returned as the month's first
    day, so the required design and a month-end member frame share one key.
    """
    label = "required_origins"
    if not isinstance(required_origins, pd.DataFrame):
        raise ValueError(
            f"model {model_id!r} h={horizon}: required_origins must be a DataFrame; "
            f"got {type(required_origins).__name__}"
        )
    missing_columns = [column for column in _KEY_COLUMNS if column not in required_origins.columns]
    extra_columns = [column for column in required_origins.columns if column not in _KEY_COLUMNS]
    if missing_columns or extra_columns:
        raise ValueError(
            f"{label} for model {model_id!r} h={horizon}: must carry exactly "
            f"{_KEY_COLUMNS}; missing {missing_columns}, unexpected {extra_columns}"
        )
    folds = _require_integer_column(required_origins, "fold_id", label=label, model_id=model_id, horizon=horizon)
    horizons = _require_integer_column(required_origins, "h", label=label, model_id=model_id, horizon=horizon)
    origins = _require_origin_column(required_origins, label=label, model_id=model_id, horizon=horizon)

    wrong = sorted({int(value) for value in np.unique(horizons) if int(value) != horizon})
    if wrong:
        raise ValueError(
            f"{label} for model {model_id!r} h={horizon}: carries h value(s) {wrong}; the driver "
            "must filter required_origins to the requested horizon"
        )
    keys = tuple(
        (int(fold), int(h), pd.Timestamp(origin))
        for fold, h, origin in zip(folds, horizons, origins)
    )
    if len(set(keys)) != len(keys):
        raise ValueError(f"{label} for model {model_id!r} h={horizon}: repeats a (fold_id, h, origin) key")
    return keys


def _member(
    frame: pd.DataFrame,
    *,
    label: str,
    model_id: str,
    horizon: int,
    required: frozenset[_PairKey],
) -> _Member:
    """Validate one selected frame and return its keys, mask and numeric columns.

    The returned frame carries the canonical month key in ``origin``, so nothing
    downstream can observe which month boundary the caller wrote.
    """
    if not isinstance(frame, pd.DataFrame):
        raise ValueError(
            f"{label} for model {model_id!r} h={horizon}: must be a DataFrame; "
            f"got {type(frame).__name__}"
        )
    missing_columns = [column for column in FRAME_COLUMNS if column not in frame.columns]
    if missing_columns:
        raise ValueError(
            f"{label} for model {model_id!r} h={horizon}: missing column(s) {missing_columns}"
        )

    folds = _require_integer_column(frame, "fold_id", label=label, model_id=model_id, horizon=horizon)
    horizons = _require_integer_column(frame, "h", label=label, model_id=model_id, horizon=horizon)
    origins = _require_origin_column(frame, label=label, model_id=model_id, horizon=horizon)
    targets = _require_numeric_column(frame, "target_value", label=label, model_id=model_id, horizon=horizon)
    forecasts = _require_numeric_column(frame, "forecast", label=label, model_id=model_id, horizon=horizon)

    wrong = sorted({int(value) for value in np.unique(horizons) if int(value) != horizon})
    if wrong:
        raise ValueError(
            f"{label} for model {model_id!r} h={horizon}: carries h value(s) {wrong}; every row "
            "must sit at the requested horizon"
        )
    keys = tuple(
        (int(fold), int(h), pd.Timestamp(origin))
        for fold, h, origin in zip(folds, horizons, origins)
    )
    if len(set(keys)) != len(keys):
        raise ValueError(f"{label} for model {model_id!r} h={horizon}: repeats a (fold_id, h, origin) key")
    if bool(pd.Index(origins).duplicated().any()):
        raise ValueError(
            f"{label} for model {model_id!r} h={horizon}: repeats a monthly origin under two fold "
            "ids; one origin cannot be scored twice at the same horizon"
        )

    outside = [key for key in keys if key not in required]
    if outside:
        raise ValueError(
            f"{label} for model {model_id!r} h={horizon}: {len(outside)} row(s) fall outside "
            f"required_origins, e.g. fold {outside[0][0]}, origin {outside[0][2].date()}"
        )

    if "scored" in frame.columns:
        scored = frame["scored"]
        if not pd.api.types.is_bool_dtype(scored.dtype):
            raise ValueError(
                f"{label} for model {model_id!r} h={horizon}: column 'scored' must be boolean; "
                f"got dtype {scored.dtype}"
            )
        if bool(scored.isna().any()):
            raise ValueError(
                f"{label} for model {model_id!r} h={horizon}: column 'scored' has null value(s)"
            )
        scoreable = scored.to_numpy(dtype=np.bool_)
        finite = np.isfinite(targets) & np.isfinite(forecasts)
        flagged = scoreable & ~finite
        if bool(flagged.any()):
            position = int(np.flatnonzero(flagged)[0])
            raise ValueError(
                f"{label} for model {model_id!r} h={horizon}: row for fold {keys[position][0]}, "
                f"origin {keys[position][2].date()} is marked scored=True but its target or "
                "forecast is not finite"
            )
    else:
        scoreable = np.isfinite(targets) & np.isfinite(forecasts)

    return _Member(
        frame=frame.assign(origin=origins.to_numpy()),
        keys=keys,
        scoreable=scoreable,
        targets=targets,
        forecasts=forecasts,
    )


def _require_denominators(
    denominators: Mapping[tuple[int, int], float],
    folds: set[int],
    *,
    model_id: str,
    benchmark_id: str,
    horizon: int,
) -> None:
    """Refuse a used MASE denominator that is not finite and strictly positive.

    A *missing* denominator is left to ``evaluation.mase_score``, which raises
    with its own ``(fold_id, h)`` message; nothing is ever substituted here.
    """
    for fold in sorted(folds):
        key = (fold, horizon)
        if key not in denominators:
            continue
        value = float(denominators[key])
        if not math.isfinite(value) or value <= 0.0:
            raise ValueError(
                f"model {model_id!r} vs benchmark {benchmark_id!r} at h={horizon}: MASE "
                f"denominator for (fold_id, h)={key} must be finite and strictly positive; "
                f"got {value!r}"
            )


def _per_fold(series: "pd.Series[float]") -> tuple[tuple[int, float], ...]:
    """A ``MaseResult.per_fold`` series as sorted ``(fold_id, value)`` pairs."""
    values = series.to_numpy(dtype=np.float64)
    return tuple(sorted((int(fold), float(value)) for fold, value in zip(series.index, values)))


def _mase(
    frame: pd.DataFrame,
    denominators: Mapping[tuple[int, int], float],
    *,
    model_id: str,
    benchmark_id: str,
    horizon: int,
) -> MaseResult:
    """``evaluation.mase_score`` with the pair's own used denominators checked."""
    folds = {int(fold) for fold in frame["fold_id"]}
    _require_denominators(
        denominators, folds, model_id=model_id, benchmark_id=benchmark_id, horizon=horizon,
    )
    return mase_score(frame, denominators, forecast_column="forecast")


def _month_ordinal(origin: pd.Timestamp) -> int:
    """The integer month ordinal of a canonical month key."""
    return int(origin.year) * 12 + int(origin.month) - 1


def _is_sha256_hex(value: str) -> bool:
    """True for a lowercase 64-character hexadecimal SHA-256 digest."""
    return len(value) == 64 and all(character in "0123456789abcdef" for character in value)


def _sample_id(keys: tuple[_PairKey, ...]) -> str:
    """Stable SHA-256 hex over the sorted paired keys; binds metric and statistic."""
    payload = "\n".join(f"{fold}|{h}|{origin.isoformat()}" for fold, h, origin in keys)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _statistic_name(raw: str, *, benchmark_id: str, horizon: int) -> StatisticName:
    """Narrow a dispatched name to the registered literal, refusing anything else."""
    if raw == "giacomini_white":
        return "giacomini_white"
    if raw == "clark_west":
        return "clark_west"
    if raw == "diebold_mariano_hln":
        return "diebold_mariano_hln"
    raise ValueError(
        f"benchmark {benchmark_id!r} at h={horizon}: dispatch names unknown statistic {raw!r}"
    )


def _record(
    *,
    name: StatisticName,
    model_id: str,
    benchmark_id: str,
    horizon: int,
    estimate: _Estimate,
    n_obs: int,
    paired_frame: pd.DataFrame | None,
) -> TestStatistic:
    """Turn one estimate into the public record, including its verdict."""
    effective = (
        float(n_eff(paired_frame, horizon))
        if estimate.status == "estimable" and paired_frame is not None
        else None
    )
    verdict, significant = _verdict(
        name,
        horizon=horizon,
        status=estimate.status,
        p_value=estimate.p_value,
        signed_statistic=estimate.signed_statistic,
    )
    return TestStatistic(
        statistic=name,
        role="primary" if name == "giacomini_white" else "supplementary",
        model_id=model_id,
        benchmark_id=benchmark_id,
        horizon=horizon,
        signed_statistic=estimate.signed_statistic,
        p_value=estimate.p_value,
        reference=_REFERENCES[name],
        degrees_of_freedom=estimate.degrees_of_freedom,
        mean_differential=estimate.mean_differential,
        mean_squared_loss_difference=estimate.mean_squared_loss_difference,
        n_obs=n_obs,
        n_eff=effective,
        hac_lags=estimate.hac_lags,
        long_run_variance=estimate.long_run_variance,
        alpha=ALPHA,
        loss="squared_error",
        status=estimate.status,
        reason=estimate.reason,
        significant=significant,
        verdict=verdict,
    )


def _pair_report(
    *,
    model_id: str,
    benchmark_id: str,
    horizon: int,
    model: _Member,
    benchmark: _Member,
    required: tuple[_PairKey, ...],
    mase_denominators: Mapping[tuple[int, int], float],
    statistics: Sequence[str] | None = None,
) -> PairReport:
    """Build one pair: coverage, pair-bound MASE, then the dispatched statistics.

    ``statistics`` overrides the benchmark's ``DISPATCH`` row only for the
    arm-pair contrast (:func:`compare_arm_pair`), which registers GW and
    nothing else. It is not a caller-facing dispatch option: the public
    benchmark entries never pass it, so a benchmark still cannot reach DM+HLN
    or CW outside its own registered row.
    """
    required_set = frozenset(required)
    selected: tuple[str, ...] = DISPATCH[benchmark_id] if statistics is None else tuple(statistics)
    model_index = {key: position for position, key in enumerate(model.keys)}
    benchmark_index = {key: position for position, key in enumerate(benchmark.keys)}

    model_scoreable_positions = [
        position for position in range(len(model.keys)) if bool(model.scoreable[position])
    ]
    benchmark_scoreable_positions = [
        position for position in range(len(benchmark.keys)) if bool(benchmark.scoreable[position])
    ]
    model_scoreable = {model.keys[position] for position in model_scoreable_positions}
    benchmark_scoreable = {benchmark.keys[position] for position in benchmark_scoreable_positions}
    paired = tuple(
        sorted(
            model_scoreable & benchmark_scoreable & required_set,
            key=lambda key: (key[2], key[0], key[1]),
        )
    )
    paired_set = frozenset(paired)

    model_covered = len(model_scoreable & required_set)
    benchmark_covered = len(benchmark_scoreable & required_set)
    missing_fold_ids = tuple(
        sorted({fold for fold, h, origin in required if (fold, h, origin) not in paired_set})
    )

    if not paired:
        return _empty_pair_report(
            model_id=model_id,
            benchmark_id=benchmark_id,
            horizon=horizon,
            required_count=len(required),
            model_covered=model_covered,
            benchmark_covered=benchmark_covered,
            missing_model_keys=len(required_set - model_scoreable),
            missing_benchmark_keys=len(required_set - benchmark_scoreable),
            missing_fold_ids=missing_fold_ids,
            statistics=selected,
        )

    model_positions = np.asarray([model_index[key] for key in paired], dtype=np.intp)
    benchmark_positions = np.asarray([benchmark_index[key] for key in paired], dtype=np.intp)
    model_target = np.take(model.targets, model_positions)
    benchmark_target = np.take(benchmark.targets, benchmark_positions)
    if not bool(np.allclose(model_target, benchmark_target, rtol=0.0, atol=_TARGET_ATOL)):
        for position in range(len(paired)):
            if not math.isclose(
                float(model_target[position]), float(benchmark_target[position]),
                rel_tol=0.0, abs_tol=_TARGET_ATOL,
            ):
                raise ValueError(
                    f"model {model_id!r} and benchmark {benchmark_id!r} disagree on target_value "
                    f"at h={horizon}, fold {paired[position][0]}, "
                    f"origin {paired[position][2].date()}"
                )

    model_forecast = np.take(model.forecasts, model_positions)
    benchmark_forecast = np.take(benchmark.forecasts, benchmark_positions)
    error_model = model_target - model_forecast
    error_benchmark = benchmark_target - benchmark_forecast
    differential = error_model ** 2 - error_benchmark ** 2
    if not bool(np.isfinite(differential).all()):
        raise ValueError(
            f"model {model_id!r} vs benchmark {benchmark_id!r} at h={horizon}: the squared loss "
            "difference is not finite; the supplied forecasts or targets overflow float64 when "
            "squared"
        )

    ordinals = np.asarray([_month_ordinal(key[2]) for key in paired], dtype=np.int64)
    span = int(ordinals[-1] - ordinals[0]) + 1
    gaps = span - len(paired)

    paired_model_frame = model.frame.iloc[model_positions.tolist()]
    paired_benchmark_frame = benchmark.frame.iloc[benchmark_positions.tolist()]
    own_model_frame = model.frame.iloc[model_scoreable_positions]
    own_benchmark_frame = benchmark.frame.iloc[benchmark_scoreable_positions]

    model_mase = _mase(
        paired_model_frame, mase_denominators,
        model_id=model_id, benchmark_id=benchmark_id, horizon=horizon,
    )
    benchmark_mase = _mase(
        paired_benchmark_frame, mase_denominators,
        model_id=model_id, benchmark_id=benchmark_id, horizon=horizon,
    )
    model_own_mase = _mase(
        own_model_frame, mase_denominators,
        model_id=model_id, benchmark_id=benchmark_id, horizon=horizon,
    )
    benchmark_own_mase = _mase(
        own_benchmark_frame, mase_denominators,
        model_id=model_id, benchmark_id=benchmark_id, horizon=horizon,
    )

    statistics_records: list[TestStatistic] = []
    for raw_name in selected:
        name = _statistic_name(raw_name, benchmark_id=benchmark_id, horizon=horizon)
        if name == "giacomini_white":
            estimate = _giacomini_white(differential, horizon=horizon, calendar_positions=ordinals)
        elif name == "clark_west":
            estimate = _clark_west(
                model_target, model_forecast, benchmark_forecast,
                horizon=horizon, calendar_positions=ordinals,
            )
        else:
            estimate = _diebold_mariano_hln(differential, horizon=horizon, calendar_positions=ordinals)
        statistics_records.append(
            _record(
                name=name,
                model_id=model_id,
                benchmark_id=benchmark_id,
                horizon=horizon,
                estimate=estimate,
                n_obs=len(paired),
                paired_frame=paired_model_frame,
            )
        )

    notes: list[str] = []
    if gaps > 0:
        notes.append(f"calendar_gaps:{gaps}")
    if missing_fold_ids:
        notes.append(f"incomplete_folds:{len(missing_fold_ids)}")

    return PairReport(
        model_id=model_id,
        benchmark_id=benchmark_id,
        horizon=horizon,
        sample_id=_sample_id(paired),
        required_origins=len(required),
        model_covered=model_covered,
        benchmark_covered=benchmark_covered,
        paired_observations=len(paired),
        missing_model_keys=len(required_set - model_scoreable),
        missing_benchmark_keys=len(required_set - benchmark_scoreable),
        missing_fold_ids=missing_fold_ids,
        calendar_span_months=span,
        calendar_gap_count=gaps,
        model_mase_mean=float(model_mase.mean),
        model_mase_median=float(model_mase.median),
        benchmark_mase_mean=float(benchmark_mase.mean),
        benchmark_mase_median=float(benchmark_mase.median),
        model_mase_per_fold=_per_fold(model_mase.per_fold),
        benchmark_mase_per_fold=_per_fold(benchmark_mase.per_fold),
        model_own_mase_mean=float(model_own_mase.mean),
        model_own_mase_median=float(model_own_mase.median),
        benchmark_own_mase_mean=float(benchmark_own_mase.mean),
        benchmark_own_mase_median=float(benchmark_own_mase.median),
        model_own_coverage=model_covered,
        benchmark_own_coverage=benchmark_covered,
        statistics=tuple(statistics_records),
        notes=tuple(notes),
    )


def _empty_pair_report(
    *,
    model_id: str,
    benchmark_id: str,
    horizon: int,
    required_count: int,
    model_covered: int,
    benchmark_covered: int,
    missing_model_keys: int,
    missing_benchmark_keys: int,
    missing_fold_ids: tuple[int, ...],
    statistics: Sequence[str] | None = None,
) -> PairReport:
    """A valid pair with no shared scoreable origin: coverage intact, no MASE."""
    selected: tuple[str, ...] = DISPATCH[benchmark_id] if statistics is None else tuple(statistics)
    statistics_records: list[TestStatistic] = []
    for raw_name in selected:
        name = _statistic_name(raw_name, benchmark_id=benchmark_id, horizon=horizon)
        statistics_records.append(
            _record(
                name=name,
                model_id=model_id,
                benchmark_id=benchmark_id,
                horizon=horizon,
                estimate=_not_estimable("zero_overlap"),
                n_obs=0,
                paired_frame=None,
            )
        )
    notes = ["zero_overlap"]
    if missing_fold_ids:
        notes.append(f"incomplete_folds:{len(missing_fold_ids)}")
    return PairReport(
        model_id=model_id,
        benchmark_id=benchmark_id,
        horizon=horizon,
        sample_id=_sample_id(()),
        required_origins=required_count,
        model_covered=model_covered,
        benchmark_covered=benchmark_covered,
        paired_observations=0,
        missing_model_keys=missing_model_keys,
        missing_benchmark_keys=missing_benchmark_keys,
        missing_fold_ids=missing_fold_ids,
        calendar_span_months=0,
        calendar_gap_count=0,
        model_mase_mean=None,
        model_mase_median=None,
        benchmark_mase_mean=None,
        benchmark_mase_median=None,
        model_mase_per_fold=(),
        benchmark_mase_per_fold=(),
        model_own_mase_mean=None,
        model_own_mase_median=None,
        benchmark_own_mase_mean=None,
        benchmark_own_mase_median=None,
        model_own_coverage=model_covered,
        benchmark_own_coverage=benchmark_covered,
        statistics=tuple(statistics_records),
        notes=tuple(notes),
    )
