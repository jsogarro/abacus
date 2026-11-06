"""Experiment-phase contracts for Project Abacus — Task 1.1.5.

Objects that move between phases, each validating at construction so an invalid one
cannot exist rather than failing silently three phases downstream. Most look-ahead bugs
are not wrong formulas; they are correct formulas applied to an object assembled from
the wrong window. This is where that gets caught.

Owner: Bonnie Ng · Reviewer: Heera Mathew
Specification: Master Blueprint v5 (LOCKED). Invariant numbering follows PR-19.x.

SCOPE
    Panel is deliberately absent. temporal.events_asof and temporal.validate_events
    already implement it, and a competing definition is worse than none.

    Folds are also absent. timing.FoldWindow and timing.TimingPolicy own fold
    membership, calendar boundaries and gap coverage. The objects here carry a
    FoldWindow rather than redefining one. The horizon-aware embargo rule PR-3.5
    requires is expressed as an assertion over a FoldWindow, because timing.py
    deliberately derives no gap from a nominal forecast horizon (see its module
    docstring) and a contract module has no business overriding that decision.

    Wire and CSV formats are absent: contracts.py owns those.

INVARIANT COVERAGE MAP — where each of the thirteen lives
     1  naive RW scores MASE 1.000 ............ Phase 6b, not a contract
     2  no future input changes a past output .. Phase 4, CI check
     3  embargo separates train from test ...... assert_embargo_sufficient and
                                                 assert_purge_matches_horizon, HERE,
                                                 with EdgeSet's label-eligible bound
     4  masked target contributes no gradient .. Phase 4, CI check
     5  synthetic edge recovery ................ Phase 3, harness 2.2.4
     6  determinism on a fresh machine ......... Phase 2, task 2.3.3
     7  manifest hash changes iff input changed  ExperimentRun, HERE
     8  significance code validated ............ Phase 6b, harness
     9  last visible month == frozen lag ....... BLOCKED — needs publication_lag_months
                                                 (see the 1.1.4 schema delta, §2)
    10  one frozen transform config per fold ... Phase 3, config artefact
    11  no overlap pair in the test family ..... EdgeSet, HERE — but the pair list
                                                 itself is BLOCKED (schema delta, §3)
    12  no feature from a later vintage ........ COVERED by temporal.events_asof
    13  FFD weights correct at d=0 and d=1 ..... Phase 3, edge engineering

CALENDAR NOTE
    FoldWindow places folds on a month-end grid, so origins and target dates here
    are month ends and a horizon advances by whole month ends. The earlier
    month-start convention of the standalone Fold class is gone with it.

    ``FoldWindow.train_end`` is ``month_ends[train_positions[-1]]``: the last month
    that is actually in the training set. Purge and embargo occupy positions after
    it and are never part of ``train_positions``, so bounding an estimation window
    at ``train_end - h`` does not double-count the purge; the two spans are disjoint.
"""
from __future__ import annotations

import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import date, datetime
from numbers import Integral, Real
from types import MappingProxyType
from typing import ClassVar

import pandas as pd

from .timing import FoldWindow, _digest as _canonical_digest

__all__ = (
    "ContractViolation",
    "required_embargo_months",
    "assert_embargo_sufficient",
    "assert_purge_matches_horizon",
    "last_label_eligible_origin",
    "FORWARD_LABEL_ESTIMATORS",
    "EdgeSet",
    "Forecast",
    "ExperimentRun",
)

type DateLike = date | datetime | pd.Timestamp
type JSONValue = None | bool | int | float | str | list[JSONValue] | dict[str, JSONValue]

#: Estimators whose dependent variable is the forward h-month change. An EdgeSet
#: built with one of these must declare the horizon its labels were formed at.
FORWARD_LABEL_ESTIMATORS: tuple[str, ...] = ("granger", "correlation")

#: Identifies what manifest_hash covers, so a later change to the payload shape
#: is a visible schema change rather than a silent shift in every run's identity.
RUN_IDENTITY_SCHEMA = "abacus-experiment-run-identity-v1"

#: A full git object name. Pinned to one length because the same commit
#: abbreviated to seven and to twelve characters would otherwise be two runs.
_GIT_COMMIT_RE = re.compile(r"[0-9a-f]{40}\Z")
#: The shape derived.py already requires of every stored digest.
_DIGEST_RE = re.compile(r"[0-9a-f]{64}\Z")


class ContractViolation(ValueError):
    """Raised when an object would be constructed in an invalid state."""


def _json_value(value: object, where: str) -> JSONValue:
    """Normalize to canonical JSON values, rejecting anything that is not one.

    Numeric normalization is the point: a ``np.int64`` out of pandas, a Python
    ``int`` and a ``float`` that happens to be integral all describe the same
    hyperparameter and must digest identically. Non-finite values and objects
    with no JSON form fail loudly here rather than digesting to whatever their
    ``repr`` happened to be.
    """
    if value is None or isinstance(value, str):
        return value
    if isinstance(value, bool):
        return value
    if isinstance(value, Integral):
        return int(value)
    if isinstance(value, Real):
        number = float(value)
        if not math.isfinite(number):
            raise ContractViolation(f"{where} must be a finite number")
        return int(number) if number.is_integer() else number
    if isinstance(value, Mapping):
        result: dict[str, JSONValue] = {}
        for key, item in value.items():
            if type(key) is not str:
                raise ContractViolation(f"{where} keys must be strings")
            result[key] = _json_value(item, f"{where}.{key}")
        return result
    if isinstance(value, Sequence) and not isinstance(value, (bytes, bytearray)):
        return [_json_value(item, f"{where}[]") for item in value]
    raise ContractViolation(f"{where} must contain only JSON values")


def _edge_pairs(value: object, where: str) -> tuple[tuple[str, str], ...]:
    """Validate a sequence of directed endpoint pairs and detach it from the caller."""
    if isinstance(value, (str, bytes, bytearray)) or not isinstance(value, Sequence):
        raise ContractViolation(f"{where} must be a sequence of (source, target) pairs")
    pairs: list[tuple[str, str]] = []
    for item in value:
        if isinstance(item, (str, bytes, bytearray)) or not isinstance(item, Sequence):
            raise ContractViolation(f"{where} entries must be (source, target) pairs")
        endpoints = tuple(item)
        if len(endpoints) != 2 or any(type(name) is not str for name in endpoints):
            raise ContractViolation(f"{where} entries must be (source, target) pairs")
        source, target = endpoints
        pairs.append((str(source), str(target)))
    return tuple(pairs)


def _undirected(pair: tuple[str, str]) -> tuple[str, str]:
    """Canonical lexical endpoint order, matching the construction-overlap list."""
    source, target = pair
    return (source, target) if source <= target else (target, source)


def _timestamp(value: DateLike, where: str) -> pd.Timestamp:
    """Normalize a supplied date onto the timezone-naive fold grid."""
    try:
        stamp = pd.Timestamp(value)
    except (TypeError, ValueError) as exc:
        raise ContractViolation(f"{where} is not a date") from exc
    if pd.isna(stamp):
        raise ContractViolation(f"{where} is not a date")
    if stamp.tzinfo is not None:
        stamp = stamp.tz_convert("UTC").tz_localize(None)
    return stamp


def _horizon(value: object) -> int:
    """Horizons are exact positive integers of monthly origin steps."""
    if type(value) is not int or value < 1:
        raise ContractViolation("horizon must be a positive integer of monthly steps")
    return value


def _fold(value: object) -> FoldWindow:
    if not isinstance(value, FoldWindow):
        raise ContractViolation("fold must be a timing.FoldWindow")
    return value


def required_embargo_months(horizon: int) -> int:
    """PR-3.5: the embargo is not a free parameter — it scales with the horizon.

    The target is MA(h-1) overlapping by construction, so a fixed three-month
    embargo leaks at h > 4.  Returns ``max(3, h - 1)``: three months at h=1
    through h=4, then h-1 — five months at h=6, eleven at h=12.
    """
    return max(3, _horizon(horizon) - 1)


def assert_embargo_sufficient(fold_window: FoldWindow, horizon: int) -> None:
    """INVARIANT 3: the fold's embargo covers the target's construction overlap.

    ``timing`` accepts any positive embargo because it declines to infer a gap
    from a nominal horizon. This assertion supplies the missing horizon-aware
    rule without changing that module: the caller states the horizon its labels
    were built at, and the fold's declared embargo must cover PR-3.5's
    ``max(3, h - 1)`` months. A longer embargo passes — it costs training rows
    but leaks nothing — while a shorter one is refused.
    """
    fold = _fold(fold_window)
    required = required_embargo_months(_horizon(horizon))
    declared = len(fold.embargo_positions)
    if declared < required:
        raise ContractViolation(
            f"fold {fold.fold_id}: embargo is {declared}m but PR-3.5 requires "
            f"max(3, h-1) = {required}m at h={horizon}."
        )


def last_label_eligible_origin(fold_window: FoldWindow, horizon: int) -> pd.Timestamp:
    """The last training origin whose forward h-month label stays out of the gap.

    Two fold geometries reach this contract, and the bound differs between them.

    ``build_monthly_folds`` carries the purge inside the window as ``h`` positions
    immediately after ``train_end`` (PR-3.4), so the training block already stops
    short of the label window and ``train_end`` is itself the last eligible origin.
    Subtracting ``h`` again would purge twice and cost ``h`` origins per fold —
    109 labels at h=6 would fall to 103, contradicting PR-3.6.

    A fold whose purge does not cover the horizon has not had that room removed,
    so the bound is ``h`` month ends before ``train_end``. Hand-built windows and
    any policy declaring a shorter purge take that branch.
    """
    fold = _fold(fold_window)
    steps = _horizon(horizon)
    if len(fold.purge_positions) >= steps:
        return fold.train_end
    return fold.train_end + pd.offsets.MonthEnd(-steps)


def assert_purge_matches_horizon(fold_window: FoldWindow, horizon: int) -> None:
    """PR-3.4: the purge is exactly the h months the forward label window needs.

    Sibling to :func:`assert_embargo_sufficient`, and the reason the geometry
    change in the fold builder did not surface here on its own. ``timing``
    accepts any nonnegative purge and ties it to no horizon, so a fold can be
    well-formed and still be purged for the wrong h. A purge shorter than h
    leaves training labels that read past ``train_end``; a longer one discards
    training rows PR-3.6's label counts assume are present. Unlike the embargo,
    where longer is merely wasteful, this one is an equality.
    """
    fold = _fold(fold_window)
    steps = _horizon(horizon)
    declared = len(fold.purge_positions)
    if declared != steps:
        raise ContractViolation(
            f"fold {fold.fold_id}: purge is {declared}m but PR-3.4 requires exactly "
            f"h = {steps}m, so the label window stops at train_end."
        )


# -------------------------------------------------------------------------- EdgeSet
@dataclass(frozen=True)
class EdgeSet:
    """The graph estimated for one fold. The most leak-prone object in the project."""

    fold: FoldWindow
    edges: Sequence[tuple[str, str]]          # directed (source, target)
    estimator: str                            # granger | correlation | rewired | none
    arm: str                                  # which ablation arm produced it
    lag_order: int
    estimation_start: DateLike
    estimation_end: DateLike
    horizon: int | None = None                # required for forward-label estimators
    statistic: Mapping[tuple[str, str], float] = field(default_factory=dict)
    p_value: Mapping[tuple[str, str], float] = field(default_factory=dict)
    excluded_pairs: frozenset[tuple[str, str]] = field(default_factory=frozenset)

    VALID_ESTIMATORS: ClassVar[tuple[str, ...]] = ("granger", "correlation", "rewired", "none")

    def __post_init__(self) -> None:
        fold = _fold(self.fold)
        if self.estimator not in self.VALID_ESTIMATORS:
            raise ContractViolation(
                f"Unknown estimator {self.estimator!r}. Expected one of {self.VALID_ESTIMATORS}."
            )

        # Store what was validated, not the caller's own containers: a frozen
        # dataclass stops rebinding a field, not mutating the list behind it.
        # Timestamps are written back for the same reason FoldWindow writes its
        # boundaries back — a tz-aware origin must not survive normalization.
        start = _timestamp(self.estimation_start, "estimation_start")
        end = _timestamp(self.estimation_end, "estimation_end")
        object.__setattr__(self, "estimation_start", start)
        object.__setattr__(self, "estimation_end", end)
        object.__setattr__(self, "edges", _edge_pairs(self.edges, "edges"))
        object.__setattr__(self, "statistic", MappingProxyType(dict(self.statistic)))
        object.__setattr__(self, "p_value", MappingProxyType(dict(self.p_value)))
        object.__setattr__(
            self,
            "excluded_pairs",
            frozenset(_undirected(pair) for pair in _edge_pairs(
                tuple(self.excluded_pairs), "excluded_pairs")),
        )

        if start > end:
            raise ContractViolation(
                f"fold {fold.fold_id}: estimation window ends before it starts."
            )

        # INVARIANT: edges were estimated inside this fold's training window. Nothing else.
        if start < fold.train_start or end > fold.train_end:
            raise ContractViolation(
                f"fold {fold.fold_id}: edges estimated over {start.date()} to "
                f"{end.date()}, which is not inside the training window "
                f"{fold.train_start.date()} to {fold.train_end.date()}. This is leakage."
            )

        # INVARIANT: a forward-label estimator declares its horizon, and its own
        # dependent variable is realized inside the training window. Fitting through
        # train_end reads prices through train_end + h, which is past it.
        if self.horizon is None:
            if self.estimator in FORWARD_LABEL_ESTIMATORS:
                raise ContractViolation(
                    f"fold {fold.fold_id}: estimator {self.estimator!r} regresses a forward "
                    f"h-month change, so horizon must be declared."
                )
        else:
            steps = _horizon(self.horizon)
            eligible = last_label_eligible_origin(fold, steps)
            if end > eligible:
                raise ContractViolation(
                    f"fold {fold.fold_id}: estimation ends {end.date()}, whose forward "
                    f"{steps}-month label reads through "
                    f"{(end + pd.offsets.MonthEnd(steps)).date()}, past train_end "
                    f"{fold.train_end.date()}. The last label-eligible origin is "
                    f"{eligible.date()}. This is leakage."
                )

        # INVARIANT: no construction-overlap pair survives into the graph, in
        # either direction. Granger runs both, and the 1.1.4 pair list is stored
        # in lexical endpoint order, so a directed match would admit the reverse.
        for src, dst in self.edges:
            if _undirected((src, dst)) in self.excluded_pairs:
                raise ContractViolation(
                    f"fold {fold.fold_id}: edge {src}->{dst} is a construction-overlap pair "
                    f"and must be excluded from the test family."
                )
            if src == dst:
                raise ContractViolation(f"fold {fold.fold_id}: self-edge on {src!r}.")

    @property
    def fold_id(self) -> int:
        """The identifier of the fold this graph belongs to."""
        return self.fold.fold_id


# ------------------------------------------------------------------------- Forecast
@dataclass(frozen=True)
class Forecast:
    """A single prediction, tagged with everything needed to compare it fairly."""

    fold: FoldWindow
    origin: DateLike
    horizon: int
    target_date: DateLike
    model_id: str
    arm: str
    seed: int
    value: float
    target_object: str                        # must match the frozen definition exactly

    # PR-2.1 / PR-2.2. pi_h = (1200/h)[ln P_(t+h) - ln P_t], P = CPIAUCNS, NSA, direct.
    FROZEN_TARGET_OBJECT: ClassVar[str] = "annualized_forward_cumulative_h_month_dlog_CPIAUCNS_NSA"

    def __post_init__(self) -> None:
        fold = _fold(self.fold)
        horizon = _horizon(self.horizon)
        origin = _timestamp(self.origin, "origin")
        target_date = _timestamp(self.target_date, "target_date")
        # Written back so the stored fields are the normalized ones: a tz-aware
        # origin that passed these checks must not stay tz-aware on the object,
        # where comparing it against the fold's own timestamps would raise.
        object.__setattr__(self, "origin", origin)
        object.__setattr__(self, "target_date", target_date)

        # INVARIANT: a scored forecast was made at one of its own fold's test origins.
        if origin not in fold.test_origins:
            raise ContractViolation(
                f"fold {fold.fold_id}: origin {origin.date()} is not one of this fold's "
                f"test origins."
            )

        # INVARIANT: the target is exactly h month ends past the origin.
        expected = origin + pd.offsets.MonthEnd(horizon)
        if target_date != expected:
            raise ContractViolation(
                f"target_date {target_date.date()} is not origin + {horizon}m "
                f"({expected.date()})."
            )

        # INVARIANT: stops a YoY figure being scored against a cumulative dlog forecast.
        if self.target_object != self.FROZEN_TARGET_OBJECT:
            raise ContractViolation(
                f"target_object {self.target_object!r} does not match the pre-registered "
                f"definition {self.FROZEN_TARGET_OBJECT!r}."
            )
        if self.seed is None:
            raise ContractViolation("An unseeded forecast is not reproducible.")

    @property
    def fold_id(self) -> int:
        """The identifier of the fold this forecast was scored in."""
        return self.fold.fold_id


# -------------------------------------------------------------------- ExperimentRun
@dataclass(frozen=True)
class ExperimentRun:
    """The manifest for one execution. Changes if and only if an input changed.

    Distinct from ``derived.RunRecord``, which records the provenance of a
    materialized feature file. This records the provenance of a fitted run.
    """

    run_id: str
    code_commit: str
    config_hash: str
    prereg_hash: str
    seed: int
    hyperparameters: Mapping[str, object]
    arm: str
    timestamp: datetime
    gpu_hours: float = 0.0

    #: Pre-registration v1.3, receipted in `docs/preregistration.FROZEN.md` on #200
    #: and citing commit 55c3313 on `main`. PR-19.7: a run that does not carry this
    #: digest is not a result.
    FROZEN_PREREG_HASH: ClassVar[str | None] = "7b09a3c5febe9344709c74d4414bb51edaa386e19473c3e3691376669ad25ead"

    def __post_init__(self) -> None:
        # Identity inputs are pinned to one exact shape each. An abbreviated git
        # hash digests differently at every length, and a field that is not a
        # digest can carry arbitrary text into the run's identity.
        if type(self.code_commit) is not str or _GIT_COMMIT_RE.fullmatch(self.code_commit) is None:
            raise ContractViolation(
                "code_commit must be the full 40-character lowercase git hash; an "
                "abbreviated git hash is a different string at every length."
            )
        for name in ("config_hash", "prereg_hash"):
            value = getattr(self, name)
            if type(value) is not str or _DIGEST_RE.fullmatch(value) is None:
                raise ContractViolation(
                    f"{name} must be a lowercase 64-character SHA-256 digest."
                )
        # Normalized and detached at construction, so mutating the dict that was
        # passed in cannot move manifest_hash afterwards, and so a nested value
        # that has no JSON form fails here rather than inside the digest.
        hyperparameters = _json_value(dict(self.hyperparameters), "hyperparameters")
        if not isinstance(hyperparameters, dict):
            raise ContractViolation("hyperparameters must be a mapping")
        object.__setattr__(self, "hyperparameters", MappingProxyType(hyperparameters))
        object.__setattr__(self, "seed", _json_value(self.seed, "seed"))
        # INVARIANT: a run is only admissible against the frozen pre-registration.
        if self.FROZEN_PREREG_HASH and self.prereg_hash != self.FROZEN_PREREG_HASH:
            raise ContractViolation(
                "prereg_hash does not match the frozen pre-registration. This run is not "
                "admissible as a result."
            )

    @property
    def manifest_hash(self) -> str:
        """INVARIANT 7: SHA-256 over the canonical JSON of the identity inputs.

        The package's own serializer, the one behind every timing and derived
        identity, rather than a delimited string. It sorts keys at every depth,
        so a nested hyperparameter dict digests the same in any order, and it
        separates fields structurally, so no value containing the delimiter can
        impersonate a different field boundary.
        """
        return _canonical_digest({
            "schema": RUN_IDENTITY_SCHEMA,
            "code_commit": self.code_commit,
            "config_hash": self.config_hash,
            "prereg_hash": self.prereg_hash,
            "seed": self.seed,
            "arm": self.arm,
            "hyperparameters": dict(self.hyperparameters),
        })
