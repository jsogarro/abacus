"""Master data contracts for Project Abacus — Task 1.1.5.

Objects that move between phases, each validating at construction so an invalid one
cannot exist rather than failing silently three phases downstream. Most look-ahead bugs
are not wrong formulas; they are correct formulas applied to an object assembled from
the wrong window. This is where that gets caught.

Owner: Bonnie Ng · Reviewer: Heera Mathew
Specification: Master Blueprint v5 (LOCKED). Invariant numbering follows PR-19.x.

SCOPE
    Panel is deliberately absent. temporal.events_asof and temporal.validate_events
    already implement it, and a competing definition is worse than none.

INVARIANT COVERAGE MAP — where each of the thirteen lives
     1  naive RW scores MASE 1.000 ............ Phase 6b, not a contract
     2  no future input changes a past output .. Phase 4, CI check
     3  embargo separates train from test ...... Fold, HERE
     4  masked target contributes no gradient .. Phase 4, CI check
     5  synthetic edge recovery ................ Phase 3, harness 2.2.4
     6  determinism on a fresh machine ......... Phase 2, task 2.3.3
     7  manifest hash changes iff input changed  RunRecord, HERE
     8  significance code validated ............ Phase 6b, harness
     9  last visible month == frozen lag ....... BLOCKED — needs publication_lag_months
                                                 (see the 1.1.4 schema delta, §2)
    10  one frozen transform config per fold ... Phase 3, config artefact
    11  no overlap pair in the test family ..... EdgeSet, HERE — but the pair list
                                                 itself is BLOCKED (schema delta, §3)
    12  no feature from a later vintage ........ COVERED by temporal.events_asof:418
    13  FFD weights correct at d=0 and d=1 ..... Phase 3, edge engineering

STYLE NOTE
    The config layer uses TypedDict. These use frozen dataclasses because a TypedDict
    cannot validate at construction, which is the entire point. Confirm with the repo
    owner before merging.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from datetime import date, datetime
from typing import Mapping, Sequence


class ContractViolation(ValueError):
    """Raised when an object would be constructed in an invalid state."""


def _months_between(start: date, end: date) -> int:
    return (end.year - start.year) * 12 + (end.month - start.month)


def _add_months(d: date, n: int) -> date:
    total = d.month - 1 + n
    return date(d.year + total // 12, total % 12 + 1, 1)


# ---------------------------------------------------------------------------- Fold
@dataclass(frozen=True)
class Fold:
    """One train / purge / embargo / forecast split."""

    fold_id: str
    train_start: date
    train_end: date
    purge_months: int
    embargo_months: int
    origin: date
    horizon: int
    target_date: date

    def __post_init__(self) -> None:
        if self.train_start >= self.train_end:
            raise ContractViolation(f"{self.fold_id}: train_start must precede train_end.")
        if self.horizon < 1:
            raise ContractViolation(f"{self.fold_id}: horizon must be at least 1.")

        # PR-3.5: the embargo is not a free parameter — it scales with the horizon
        # because the target is MA(h-1) overlapping by construction.
        required_embargo = max(3, self.horizon - 1)
        if self.embargo_months != required_embargo:
            raise ContractViolation(
                f"{self.fold_id}: embargo is {self.embargo_months}m but PR-3.5 requires "
                f"max(3, h-1) = {required_embargo}m at h={self.horizon}."
            )

        # INVARIANT 3: purge and embargo fully separate training from the origin.
        gap = _months_between(self.train_end, self.origin)
        required = self.purge_months + self.embargo_months
        if gap < required:
            raise ContractViolation(
                f"{self.fold_id}: only {gap}m between train_end and origin, but purge "
                f"({self.purge_months}m) + embargo ({self.embargo_months}m) requires {required}m."
            )

        # INVARIANT: the target is exactly h months past the origin.
        expected = _add_months(self.origin, self.horizon)
        if self.target_date != expected:
            raise ContractViolation(
                f"{self.fold_id}: target_date {self.target_date} is not origin + "
                f"{self.horizon}m ({expected})."
            )

    @property
    def last_valid_training_origin(self) -> date:
        """Training origins stop h months short of train_end, or the label peeks ahead."""
        return _add_months(self.train_end, -self.horizon)

    def contains_training_window(self, start: date, end: date) -> bool:
        return self.train_start <= start and end <= self.train_end


# -------------------------------------------------------------------------- EdgeSet
@dataclass(frozen=True)
class EdgeSet:
    """The graph estimated for one fold. The most leak-prone object in the project."""

    fold_id: str
    fold: Fold
    edges: Sequence[tuple[str, str]]          # directed (source, target)
    estimator: str                            # granger | correlation | rewired | none
    arm: str                                  # which ablation arm produced it
    lag_order: int
    estimation_start: date
    estimation_end: date
    statistic: Mapping[tuple[str, str], float] = field(default_factory=dict)
    p_value: Mapping[tuple[str, str], float] = field(default_factory=dict)
    excluded_pairs: frozenset[tuple[str, str]] = field(default_factory=frozenset)

    VALID_ESTIMATORS = ("granger", "correlation", "rewired", "none")

    def __post_init__(self) -> None:
        if self.estimator not in self.VALID_ESTIMATORS:
            raise ContractViolation(
                f"Unknown estimator {self.estimator!r}. Expected one of {self.VALID_ESTIMATORS}."
            )
        if self.fold.fold_id != self.fold_id:
            raise ContractViolation(
                f"EdgeSet fold_id {self.fold_id!r} does not match the Fold it carries "
                f"({self.fold.fold_id!r})."
            )

        # INVARIANT: edges were estimated inside this fold's training window. Nothing else.
        if not self.fold.contains_training_window(self.estimation_start, self.estimation_end):
            raise ContractViolation(
                f"{self.fold_id}: edges estimated over {self.estimation_start} to "
                f"{self.estimation_end}, which is not inside the training window "
                f"{self.fold.train_start} to {self.fold.train_end}. This is leakage."
            )

        # INVARIANT: no construction-overlap pair survives into the graph.
        for src, dst in self.edges:
            if (src, dst) in self.excluded_pairs:
                raise ContractViolation(
                    f"{self.fold_id}: edge {src}->{dst} is a construction-overlap pair and "
                    f"must be excluded from the test family."
                )
            if src == dst:
                raise ContractViolation(f"{self.fold_id}: self-edge on {src!r}.")


# ------------------------------------------------------------------------- Forecast
@dataclass(frozen=True)
class Forecast:
    """A single prediction, tagged with everything needed to compare it fairly."""

    fold_id: str
    origin: date
    horizon: int
    target_date: date
    model_id: str
    arm: str
    seed: int
    value: float
    target_object: str                        # must match the frozen definition exactly

    # PR-2.1 / PR-2.2. pi_h = (1200/h)[ln P_(t+h) - ln P_t], P = CPIAUCNS, NSA, direct.
    FROZEN_TARGET_OBJECT = "annualized_forward_cumulative_h_month_dlog_CPIAUCNS_NSA"

    def __post_init__(self) -> None:
        expected = _add_months(self.origin, self.horizon)
        if self.target_date != expected:
            raise ContractViolation(
                f"target_date {self.target_date} is not origin + {self.horizon}m ({expected})."
            )
        # INVARIANT: stops a YoY figure being scored against a cumulative dlog forecast.
        if self.target_object != self.FROZEN_TARGET_OBJECT:
            raise ContractViolation(
                f"target_object {self.target_object!r} does not match the pre-registered "
                f"definition {self.FROZEN_TARGET_OBJECT!r}."
            )
        if self.seed is None:
            raise ContractViolation("An unseeded forecast is not reproducible.")


# ------------------------------------------------------------------------ RunRecord
@dataclass(frozen=True)
class RunRecord:
    """The manifest for one execution. Changes if and only if an input changed."""

    run_id: str
    code_commit: str
    config_hash: str
    prereg_hash: str
    seed: int
    hyperparameters: Mapping[str, object]
    arm: str
    timestamp: datetime
    gpu_hours: float = 0.0

    FROZEN_PREREG_HASH: str | None = None      # set once 1.1.6 is frozen

    def __post_init__(self) -> None:
        if len(self.code_commit) < 7:
            raise ContractViolation("code_commit must be a full or abbreviated git hash.")
        # INVARIANT: a run is only admissible against the frozen pre-registration.
        if self.FROZEN_PREREG_HASH and self.prereg_hash != self.FROZEN_PREREG_HASH:
            raise ContractViolation(
                "prereg_hash does not match the frozen pre-registration. This run is not "
                "admissible as a result."
            )

    @property
    def manifest_hash(self) -> str:
        payload = "|".join([
            self.code_commit,
            self.config_hash,
            self.prereg_hash,
            str(self.seed),
            self.arm,
            repr(sorted(self.hyperparameters.items())),
        ])
        return hashlib.sha256(payload.encode()).hexdigest()
