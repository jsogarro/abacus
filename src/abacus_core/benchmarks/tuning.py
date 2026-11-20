"""Tasks 6a.1.1-6a.1.3 companion: dev-sample tuning for 6a.2.4's three tunable benchmarks (DU-009).

Three benchmark families get a bounded, pre-registered candidate registry (bridge
B1-B6, XGBoost X1-X13, SARIMA S1-S4); matched-RW, Atkeson-Ohanian and seasonal
naive stay fixed by definition and are never tuned. This module is the family-
agnostic half: the registries themselves, the validation selector (minimum
pooled MSE on a fixed PR-3.14-trimmed validation mask, deterministic ties,
incomplete candidates ineligible, a full trace) and the freeze/guard that pins
one winner per family per horizon before any OOS evaluation. It fits nothing;
each family's own fit function (``bridge_baseline``, ``sarima_baseline``,
``xgboost_baseline``) produces the per-candidate validation forecast frame this
module selects over, in the harness's own ``BENCHMARK_FRAME_COLUMNS`` shape.

REQUIRED IS FIXED, NOT CANDIDATE-DEPENDENT
    ``required`` is the validation period's own PR-3.14-trimmed scoreable
    origin universe for a horizon (``abacus_core.timing.scoreable_validation_origins``),
    not the union of whichever candidates happen to produce a row. A candidate
    is eligible only if its own scored rows cover ``required`` completely; one
    weak candidate can never shrink the mask every other candidate is judged
    against, and an incomplete candidate is recorded, never silently excused.

SELECTION IS DETERMINISTIC AND ONE-SHOT
    The minimum pooled MSE among eligible candidates wins; an exact tie breaks
    on the lowest ``candidate_id``. There is no near-tie tolerance, one-SE rule
    or default preference. Once ``freeze`` records a winner, ``verify_freeze``
    refuses any OOS run whose candidate or input digest disagrees with it.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import math

import numpy as np
import pandas as pd

from collections.abc import Sequence

from ..run_manifest import config_digest
from ..timing import FoldWindow, ValidationTrim
from ..tuning.benchmarks import SARIMA_ORDER_RULES as _REGISTERED_SARIMA_RULES
from ..tuning.registry import BRIDGE_PROFILES, XGBOOST_PROFILES
from .harness import _is_scored, validate_benchmark_frame

__all__ = (
    "BridgeCandidate", "BRIDGE_CANDIDATES",
    "XGBoostCandidate", "XGBOOST_CANDIDATES",
    "SarimaCandidate", "SARIMA_ORDER_RULES",
    "validation_required_mask", "test_required_mask", "EXCLUDE_UNREALISED_TEST_ORIGINS",
    "CandidateTraceRow", "SelectionResult", "fallback_ids_at_horizon", "sarima_fallback_frame",
    "select_candidate",
    "selection_trace_frame",
    "FrozenConfig", "freeze_selection", "verify_freeze",
)


@dataclass(frozen=True)
class BridgeCandidate:
    """One bridge regression configuration: CPI AR lag set x market-lag count (Section C.4)."""

    candidate_id: str
    ar_lags: tuple[int, ...]
    market_lag_count: int


#: B1-B6, derived from ``tuning.registry.BRIDGE_PROFILES`` (the DU-007-pinned registry) rather
#: than re-declared here, so a changed value moves the pinned digest and this table together
#: (HTM3 review of PR #217, C1: the two tables had drifted silently apart).
BRIDGE_CANDIDATES: tuple[BridgeCandidate, ...] = tuple(
    BridgeCandidate(row.candidate_id, row.cpi_ar_lags, row.market_lag_count) for row in BRIDGE_PROFILES
)


@dataclass(frozen=True)
class XGBoostCandidate:
    """One full-pool XGBoost configuration (Section C.6); X13 is the library default, kept for coverage."""

    candidate_id: str
    learning_rate: float
    n_estimators: int
    max_depth: int
    min_child_weight: int
    lags_per_node: int


#: X1-X13, derived from ``tuning.registry.XGBOOST_PROFILES`` for the same reason as the bridge
#: table above.
XGBOOST_CANDIDATES: tuple[XGBoostCandidate, ...] = tuple(
    XGBoostCandidate(
        row.candidate_id, row.learning_rate, row.trees, row.depth, row.min_child_weight, row.lags_per_node,
    )
    for row in XGBOOST_PROFILES
)


@dataclass(frozen=True)
class SarimaCandidate:
    """One SARIMA order rule (Section C.5). ``order is None`` marks S4: chosen per fold by training AICc.

    ``seasonal_order`` is likewise ``None`` for S4: its seasonal order is itself searched
    (P, Q, D over {0,1}), so there is no single fixed value to carry -- freezing one here
    previously recorded a model that was never actually fitted (HTM3 review of PR #217, C1).
    """

    candidate_id: str
    order: tuple[int, int, int] | None
    seasonal_order: tuple[int, int, int, int] | None


#: S1-S4, derived from ``tuning.benchmarks.SARIMA_ORDER_RULES`` (the same table the 6a.EXE path
#: reads) rather than re-declared here, so both paths name the same four rules and S4's lack of
#: a fixed seasonal order is represented identically in both places.
SARIMA_ORDER_RULES: tuple[SarimaCandidate, ...] = tuple(
    SarimaCandidate(rule.rule_id, rule.order, rule.seasonal_order) for rule in _REGISTERED_SARIMA_RULES
)


def validation_required_mask(
    folds: Sequence[FoldWindow], horizon: int, trim: ValidationTrim,
) -> set[tuple[int, int, pd.Timestamp]]:
    """Rebuild select_candidate's `required` as (fold_id, h, origin) keys from a trim.

    ValidationTrim.fold_ids is the deduplicated set of folds the trim touches, not one
    entry per scored origin, so it cannot be zipped against trim.origins directly. This
    looks each scored position back up in `folds` instead, which does carry a fold per
    position, and pairs every scored origin with the fold it actually came from.
    """
    if trim.horizon != horizon:
        raise ValueError(f"trim is for horizon {trim.horizon}, not {horizon}")
    position_to_fold_id = {position: window.fold_id for window in folds for position in window.test_positions}
    return {
        (position_to_fold_id[position], horizon, origin)
        for position, origin in zip(trim.positions, trim.origins)
    }


#: Team decision (plan 5.3): a test origin whose h-ahead label is not yet realised cannot be
#: scored by any model, so it is left out of the required set. Flip to ``False`` to count it
#: missing for every model instead; this is the one switch.
EXCLUDE_UNREALISED_TEST_ORIGINS = True


def test_required_mask(
    folds: Sequence[FoldWindow],
    horizon: int,
    target_frame: pd.DataFrame,
    *,
    exclude_unrealised: bool = EXCLUDE_UNREALISED_TEST_ORIGINS,
    validation_through: pd.Timestamp = pd.Timestamp("2009-12-31"),
) -> set[tuple[int, int, pd.Timestamp]]:
    """The registered test-period ``(fold_id, h, origin)`` keys at ``horizon``.

    A test origin is any fold test position after ``validation_through`` (the same boundary
    ``split_validation_test`` uses). ``target_frame`` has ``origin`` and ``target_value``
    columns (the horizon's CPI target frame); with ``exclude_unrealised`` an origin whose
    label is missing, NaN or absent from it is dropped, because no model can score it.
    """
    realised: set[pd.Timestamp] = set()
    if exclude_unrealised:
        known = target_frame.loc[target_frame["target_value"].notna(), "origin"]
        realised = set(pd.to_datetime(known))
    boundary = pd.Timestamp(validation_through)
    return {
        (window.fold_id, horizon, window.month_ends[position])
        for window in folds for position in window.test_positions
        if window.month_ends[position] > boundary
        and (not exclude_unrealised or window.month_ends[position] in realised)
    }


@dataclass(frozen=True)
class CandidateTraceRow:
    """One candidate's outcome at one horizon: whether it is eligible to win, and why not if it is not."""

    candidate_id: str
    eligible: bool
    reason: str
    n_required: int
    n_scored: int
    pooled_mse: float
    #: The folds whose fit took C.5's labelled airline substitution at **this** horizon.
    #: Amendment 4 registers the substitution as labelled, so the fold ids travel with the
    #: trace: a count alone tells a reader the model changed but not where, which is not
    #: enough to audit or to exclude those origins.
    fallback_folds: tuple[int, ...] = ()

    @property
    def n_fallback(self) -> int:
        return len(self.fallback_folds)


@dataclass(frozen=True)
class SelectionResult:
    """The winner at one (family, horizon), plus every candidate's recorded outcome."""

    family: str
    h: int
    selected_candidate_id: str
    pooled_mse: float
    trace: tuple[CandidateTraceRow, ...]


def _pooled_mse(frame: pd.DataFrame, required: set[tuple[int, int, pd.Timestamp]]) -> tuple[int, float]:
    """``(n_scored, pooled MSE)`` over ``frame``'s rows that are both scored and in ``required``."""
    if frame.empty:
        return 0, float("nan")
    scored = _is_scored(frame)
    keys = pd.MultiIndex.from_arrays([frame["fold_id"], frame["h"], frame["origin"]])
    wanted = pd.MultiIndex.from_tuples(required, names=["fold_id", "h", "origin"]) if required else keys[:0]
    kept = frame.loc[scored.to_numpy() & keys.isin(wanted)]
    if kept.empty:
        return 0, float("nan")
    error = (kept["forecast"] - kept["target_value"]).to_numpy(dtype=float)
    return int(len(kept)), float(np.mean(error ** 2))


def fallback_ids_at_horizon(
    recorded: Mapping[str, Mapping[tuple[int, int], object]],
    horizon: int,
) -> dict[str, tuple[int, ...]]:
    """The fold ids that fell back at ``horizon``, and no other horizon's.

    ``recorded`` maps a candidate id to ``{(fold_id, horizon): marker}``, the
    shape the validation fit writes. Each horizon is handed only its own ids,
    sorted, so a later horizon cannot inherit an earlier one's count.
    """
    if type(horizon) is not int:
        raise ValueError(f"horizon must be an int, got {horizon!r}")
    chosen: dict[str, tuple[int, ...]] = {}
    for candidate_id, folds in recorded.items():
        ids = tuple(sorted(fold_id for fold_id, key_horizon in folds if key_horizon == horizon))
        if any(type(fold_id) is not int for fold_id in ids):
            raise ValueError(f"{candidate_id!r} records a fallback fold id that is not an int")
        chosen[str(candidate_id)] = ids
    return chosen


def sarima_fallback_frame(
    validation: Mapping[str, Mapping[tuple[int, int], object]],
    test: Mapping[int, Mapping[tuple[int, int], object]],
    winners: Mapping[int, str],
) -> pd.DataFrame:
    """One row per (period, h, candidate, fold) that took C.5's airline substitution.

    ``validation`` maps a candidate id to ``{(fold_id, h): marker}`` (every candidate, every
    horizon); ``test`` maps a horizon to ``{(fold_id, h): marker}`` for the frozen winner only;
    ``winners`` maps a horizon to the winning candidate id, which labels that horizon's test rows.
    Each horizon reads only its own keys, so an h=1 fold never appears at h=6.
    """
    rows: list[tuple[str, int, str, int]] = []
    for h, winner_id in winners.items():
        for candidate_id, fold_ids in fallback_ids_at_horizon(validation, h).items():
            rows.extend(("validation", h, candidate_id, fold_id) for fold_id in fold_ids)
        rows.extend(
            ("test", h, winner_id, fold_id)
            for fold_id, key_h in sorted(test.get(h, {})) if key_h == h
        )
    return pd.DataFrame(rows, columns=["period", "h", "candidate_id", "fold_id"])


def select_candidate(
    family: str,
    h: int,
    required: set[tuple[int, int, pd.Timestamp]],
    evaluations: Mapping[str, pd.DataFrame],
    fallbacks: Mapping[str, Sequence[int]] | None = None,
) -> SelectionResult:
    """Pick the candidate with minimum pooled MSE on the fixed validation mask ``required``.

    Each candidate's frame is the family's own fit function's validation-period output in the
    harness's ``(fold_id, h, origin, target_value, forecast)`` shape, already restricted to one
    horizon. A candidate is eligible only when its own scored rows cover ``required`` completely
    (``n_scored == len(required)``); an incomplete candidate is recorded in the trace with its
    partial pooled MSE for visibility, but it cannot win. Ties among eligible candidates with
    exactly equal pooled MSE break on the lowest ``candidate_id`` in ordinary string order --
    not registry order, which would put ``X2`` before ``X10``. Raises if no candidate is
    eligible, rather than silently reporting a partial winner.

    ``fallbacks`` maps a candidate id to the fold ids whose fit took the C.5 airline
    substitution **at this horizon**. It is recorded, never used to score: a fallback changes
    which model produced a forecast, not which candidate is on trial, and dropping it is what
    made an S2 winner indistinguishable from one fitted under S2's own order. A caller that
    passes a whole-ladder count instead of this horizon's ids would label every horizon with
    the same number, so the ids are required rather than a count.
    """
    if not required:
        raise ValueError(f"{family} h={h}: required validation mask is empty")
    if not evaluations:
        raise ValueError(f"{family} h={h}: no candidates were evaluated")
    substituted: dict[str, tuple[int, ...]] = {}
    for candidate_id, folds in (fallbacks or {}).items():
        resolved = tuple(folds)
        if any(type(fold_id) is not int for fold_id in resolved):
            raise ValueError(
                f"{family} h={h}: fallback folds for {candidate_id!r} must be fold ids"
            )
        if len(set(resolved)) != len(resolved):
            raise ValueError(
                f"{family} h={h}: fallback folds for {candidate_id!r} repeat a fold id"
            )
        substituted[candidate_id] = resolved
    unknown = sorted(set(substituted) - set(evaluations))
    if unknown:
        raise ValueError(
            f"{family} h={h}: fallback folds name candidates that were not evaluated: {unknown}"
        )

    trace: list[CandidateTraceRow] = []
    for candidate_id in sorted(evaluations):
        frame = evaluations[candidate_id]
        validate_benchmark_frame(frame, model_id=f"{family}:{candidate_id}")
        n_scored, pooled_mse = _pooled_mse(frame, required)
        eligible = n_scored == len(required)
        reason = "" if eligible else f"scored {n_scored}/{len(required)} required rows"
        trace.append(CandidateTraceRow(
            candidate_id=candidate_id, eligible=eligible, reason=reason,
            n_required=len(required), n_scored=n_scored, pooled_mse=pooled_mse,
            fallback_folds=substituted.get(candidate_id, ()),
        ))

    eligible_rows = [row for row in trace if row.eligible]
    if not eligible_rows:
        raise ValueError(
            f"{family} h={h}: no candidate scored every required validation row; "
            f"trace: {[(row.candidate_id, row.reason) for row in trace]}"
        )
    winner = min(eligible_rows, key=lambda row: (row.pooled_mse, row.candidate_id))
    return SelectionResult(
        family=family, h=h, selected_candidate_id=winner.candidate_id,
        pooled_mse=winner.pooled_mse, trace=tuple(trace),
    )


TRACE_COLUMNS: tuple[str, ...] = (
    "family", "h", "candidate_id", "eligible", "reason",
    "n_required", "n_scored", "n_fallback", "fallback_folds", "pooled_mse", "selected",
)


def selection_trace_frame(results: Mapping[tuple[str, int], SelectionResult]) -> pd.DataFrame:
    """Every candidate's eligibility, coverage and pooled MSE, one row per candidate.

    ``SelectionResult.trace`` is the only record of why a candidate won: it carries the
    eligibility, the coverage shortfall and the pooled MSE of every candidate the family
    evaluated, winner and losers alike. Without this frame that evidence is printed and
    discarded, so a benchmark freeze cannot be explained from disk afterwards.

    One ``selected=True`` per ``(family, h)``. Row order is ``family``, then ``h``, then
    ``candidate_id``, so the file is stable across runs.
    """
    if not results:
        raise ValueError("no selection results to write")

    rows: list[dict[str, object]] = []
    for key in sorted(results):
        result = results[key]
        if not isinstance(result, SelectionResult):
            raise ValueError(f"{key!r}: expected a SelectionResult, got {type(result).__name__}")
        chosen = 0
        for row in sorted(result.trace, key=lambda item: item.candidate_id):
            selected = row.candidate_id == result.selected_candidate_id
            if selected:
                chosen += 1
            if selected and not row.eligible:
                raise ValueError(
                    f"{result.family} h={result.h}: the selected candidate "
                    f"{row.candidate_id!r} is not eligible"
                )
            if row.eligible and not math.isfinite(row.pooled_mse):
                raise ValueError(
                    f"{result.family} h={result.h}: eligible candidate "
                    f"{row.candidate_id!r} has a non-finite pooled MSE"
                )
            rows.append({
                "family": result.family,
                "h": result.h,
                "candidate_id": row.candidate_id,
                "eligible": row.eligible,
                "reason": row.reason,
                "n_required": row.n_required,
                "n_scored": row.n_scored,
                "n_fallback": row.n_fallback,
                "fallback_folds": ";".join(str(fold_id) for fold_id in row.fallback_folds),
                "pooled_mse": row.pooled_mse,
                "selected": selected,
            })
        if chosen != 1:
            raise ValueError(
                f"{result.family} h={result.h}: expected exactly one selected row, "
                f"found {chosen}"
            )

    return pd.DataFrame(rows, columns=list(TRACE_COLUMNS))

@dataclass(frozen=True)
class FrozenConfig:
    """One family's selected candidate at one horizon, pinned before any OOS evaluation."""

    family: str
    h: int
    candidate_id: str
    config_hash: str
    pooled_mse: float


def freeze_selection(result: SelectionResult, *, candidate_params: Mapping[str, object]) -> FrozenConfig:
    """Pin ``result``'s winner; ``candidate_params`` is the selected candidate's own hyperparameters.

    ``config_hash`` covers the family, horizon, candidate id and its parameters, so a later run
    that reuses the same winner but silently changes its parameters is detectable by
    :func:`verify_freeze` rather than reported as the same frozen configuration.
    """
    config_hash = config_digest({
        "family": result.family, "h": result.h, "candidate_id": result.selected_candidate_id,
        "candidate_params": dict(candidate_params),
    })
    return FrozenConfig(
        family=result.family, h=result.h, candidate_id=result.selected_candidate_id,
        config_hash=config_hash, pooled_mse=result.pooled_mse,
    )


def verify_freeze(frozen: FrozenConfig, *, candidate_id: str, candidate_params: Mapping[str, object]) -> None:
    """Raise unless an OOS run's candidate and parameters match exactly what was frozen.

    This is the guard: a run must reproduce the frozen identity bit for bit, not merely use a
    candidate with the same name. Reopening the search from an OOS outcome, or silently
    swapping in a different parameterization under the same candidate id, both raise here.
    """
    if candidate_id != frozen.candidate_id:
        raise ValueError(
            f"{frozen.family} h={frozen.h}: frozen candidate is {frozen.candidate_id!r}, "
            f"OOS run supplied {candidate_id!r}"
        )
    recomputed = config_digest({
        "family": frozen.family, "h": frozen.h, "candidate_id": candidate_id,
        "candidate_params": dict(candidate_params),
    })
    if recomputed != frozen.config_hash:
        raise ValueError(
            f"{frozen.family} h={frozen.h}: candidate {candidate_id!r} parameters do not match "
            f"the frozen configuration (frozen {frozen.config_hash}, got {recomputed})"
        )
