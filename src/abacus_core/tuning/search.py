"""The one execution path for the three approved search-plan records.

Task 6a.1.1, build plan 4.1.  ``run_plan`` reads ``rounds``, the round's fold and
seed subset, ``finalists_per_cell`` and the halving rule from the active
``SearchPlan``.  It does not know which record it is running: the baseline's
single full-fidelity round and scenario 2's three-round ladder traverse the same
statements, so a de-escalation is a record swap rather than a second code path.

Two layers, one fitter
----------------------
``run_plan`` is the fold/seed fitter and nothing else: it fits whatever ids the
caller passes and selects from the last round's survivors.  The DU-007 sequence
lives *above* it in ``run_staged_search``: that orchestrator builds the head,
initial-profile and cross-block candidate sets from the registry, screens the six
heads once per horizon with the decoder held at zero, shares that screen across
both supervision arms, reuses the two initial-profile fits the cross-block
re-evaluates, and selects from the union of every complete configuration it
evaluated rather than from the last stage.  The staged path therefore changes no
plan digest and no fit-count arithmetic.

What is deliberately absent
---------------------------
No graph adapter and no fold fit.  ``plan_stage_sequence`` returns the search's
stage names and retention rules as *data*; the approved rows that populate them
come from the Stage 3a registry.  The runner is injected, so the orchestration is
exercised here with a cheap deterministic synthetic runner and later with the real
fold fit.

Resume semantics
----------------
Every fit is keyed by ``ResultKey``: policy (plan) digest, registry digest, code
digest, cell, candidate id, seed and fold id.  A repeated key is reused only when
every one of those matches, so a changed policy, registry, code version, cell,
candidate, seed or fold is a different key rather than a silently reused number.
"""
from __future__ import annotations

from collections.abc import Mapping, MutableMapping, Sequence
from dataclasses import dataclass
import hashlib
import json
import math
import re
from typing import Final, Literal, Protocol

import numpy as np
from numpy.typing import NDArray

from ..experiment_contracts import ContractViolation
from ..timing import FoldWindow, ValidationTrim
from .candidate_ids import INITIAL_PROFILE_ID, profile_lambda
from .candidate_ids import base_neural_id as base_neural_row_id
from .providers import ReadinessError
from .registry import (
    BASELINE_HEAD_ID,
    BASELINE_NEURAL_ID,
    DF_FLOORS,
    FORECAST_ALL_PROFILES,
    HEAD_PROFILES,
    INITIAL_DF_FLOOR,
    NEURAL_PROFILES,
    registry_digest,
)
from .protocol import (
    FIRST_TEST_FOLD_ID,
    VALIDATION_SEEDS,
    Cell,
    SearchPlan,
    Supervision,
    ensure_validation_boundary,
    retained_count,
    round_fold_ids,
    scoring_fold_masks,
    scoring_membership,
)
from .selection import Evaluation, pooled_ensemble_mse, select_min_mse

__all__: tuple[str, ...] = (
    "RESULT_KEY_SCHEMA",
    "UNRESOLVED_REGISTRY_DIGEST",
    "UNRESOLVED_CODE_DIGEST",
    "ResultRecord",
    "HeadScreenRecord",
    "FoldRunner",
    "HeadScreenRunner",
    "StagedRunner",
    "ResultKey",
    "ResultCache",
    "StageName",
    "RetentionKind",
    "RetentionRule",
    "StageSpec",
    "plan_stage_sequence",
    "RoundOutcome",
    "CellSelection",
    "PlanRun",
    "run_plan",
    "CandidateSettings",
    "CandidateTrace",
    "StageOutcome",
    "StagedCellSelection",
    "StagedSearchRun",
    "decode_candidate_id",
    "run_staged_search",
)

#: What a result key covers, so a change to the key shape is a visible schema
#: change rather than a silent shift in every cached fit's identity.
RESULT_KEY_SCHEMA: Final = "abacus-tuning-result-key-v1"

#: Placeholders until Task 6a.1.2 lands the literal registry and Task 6a.1.3 the
#: freeze manifest.  A real digest is supplied by the caller that has one; the
#: placeholder keeps the key shape honest in the meantime instead of pretending
#: an unresolved input is a verified one.
UNRESOLVED_REGISTRY_DIGEST: Final = "unresolved-registry-digest"
UNRESOLVED_CODE_DIGEST: Final = "unresolved-code-digest"


@dataclass(frozen=True, eq=False, slots=True)
class ResultRecord:
    """One fit: a candidate's origin-aligned forecasts for one fold and seed."""

    cell: Cell
    config_id: str
    seed: int
    folds: tuple[int, ...]
    predictions: NDArray[np.float64]
    labels: NDArray[np.float64]
    mask: NDArray[np.bool_]
    complete: bool = True

    def __post_init__(self) -> None:
        if not isinstance(self.config_id, str) or not self.config_id.strip():
            raise ContractViolation("result config_id must be a nonempty string")
        if self.seed not in VALIDATION_SEEDS:
            raise ContractViolation(f"result seed must come from {VALIDATION_SEEDS}; got {self.seed}")
        if not self.folds:
            raise ContractViolation("a result record must name the folds it covers")
        ensure_validation_boundary(self.folds)
        if not isinstance(self.complete, bool):
            raise ContractViolation("result complete flag must be a bool")
        shapes = {
            "predictions": self.predictions.shape,
            "labels": self.labels.shape,
            "mask": self.mask.shape,
        }
        if len(set(shapes.values())) != 1:
            raise ContractViolation(f"result arrays must be origin-aligned; got {shapes}")
        if self.predictions.ndim != 1:
            raise ContractViolation("result arrays must be one-dimensional")


@dataclass(frozen=True, eq=False, slots=True)
class HeadScreenRecord:
    """One head profile's deterministic screen at one horizon.

    The head screen is not a neural fit: the decoder is held at zero and the
    screen is evaluated once per horizon, never per seed, so it costs no fold
    fit and produces no ``ResultRecord``.  The arrays are per fold, in
    ``fold_ids`` order, and aligned to that fold's forecast positions — the same
    alignment ``ResultRecord`` uses — so the orchestrator can intersect them with
    the registered scoring membership instead of trusting the runner's origin set.
    """

    horizon: int
    head_id: str
    fold_ids: tuple[int, ...]
    predictions: tuple[NDArray[np.float64], ...]
    labels: tuple[NDArray[np.float64], ...]
    masks: tuple[NDArray[np.bool_], ...]
    complete: bool = True

    def __post_init__(self) -> None:
        if isinstance(self.horizon, bool) or not isinstance(self.horizon, int):
            raise ContractViolation("a head screen record must name its horizon")
        if not isinstance(self.head_id, str) or not self.head_id.strip():
            raise ContractViolation("a head screen record must name its head profile")
        if not self.fold_ids:
            raise ContractViolation("a head screen record must name the folds it covers")
        ensure_validation_boundary(self.fold_ids)
        if len(set(self.fold_ids)) != len(self.fold_ids):
            raise ContractViolation("a head screen record repeats a fold id")
        if not (len(self.fold_ids) == len(self.predictions) == len(self.labels) == len(self.masks)):
            raise ContractViolation(
                "a head screen record must carry one prediction, label and mask vector per fold"
            )
        for fold_id, prediction, label, mask in zip(
            self.fold_ids, self.predictions, self.labels, self.masks, strict=True
        ):
            if prediction.shape != label.shape or prediction.shape != mask.shape:
                raise ContractViolation(
                    f"head screen fold {fold_id} must be origin-aligned; got "
                    f"{prediction.shape}, {label.shape} and {mask.shape}"
                )
            if prediction.ndim != 1:
                raise ContractViolation("head screen arrays must be one-dimensional")
            if mask.dtype != np.bool_:
                raise ContractViolation(
                    f"head screen fold {fold_id} mask must be boolean; got dtype {mask.dtype}"
                )
        if not isinstance(self.complete, bool):
            raise ContractViolation("head screen complete flag must be a bool")


class FoldRunner(Protocol):
    """Injected fit/predict seam: one candidate, one seed, one fold subset.

    The engine calls ``run`` once per fold so a later fidelity round can reuse an
    earlier round's fit by exact key instead of recomputing it.  A runner must
    return origin-aligned predictions, the shared labels and the shared scoring
    mask; it may raise, and a raised failure stops the run rather than being
    converted into a score.

    ``fold_windows`` is the geometry the runner's arrays are aligned to.  The
    engine derives the scoring membership from it, so the origins that enter
    ``pooled_ensemble_mse`` are PR-3.14's registered whole-quarter trim and not a
    per-origin label-endpoint cutoff chosen by the runner.
    """

    def fold_windows(self, horizon: int) -> tuple[FoldWindow, ...]:
        """The validation fold geometry at ``horizon``, in fold-id order."""
        ...

    def run(
        self,
        cell: Cell,
        config_id: str,
        seed: int,
        folds: tuple[int, ...],
    ) -> ResultRecord:
        """Fit one candidate/seed/fold combination and return its forecasts."""
        ...


class HeadScreenRunner(Protocol):
    """Injected deterministic head-screen seam, once per horizon and head.

    ``run_head_screen`` evaluates one A.7.1 head profile with the decoder held at
    zero: no seed ensemble and no neural fit, so a screen is a screening
    measurement rather than a complete pipeline configuration.  It takes a
    horizon and not a cell, which is what lets one screen serve both supervision
    arms of that horizon.
    """

    def run_head_screen(self, horizon: int, head_id: str) -> HeadScreenRecord:
        """Screen one head profile at ``horizon`` with the decoder identically zero."""
        ...


class StagedRunner(FoldRunner, HeadScreenRunner, Protocol):
    """What ``run_staged_search`` needs: the fold fitter plus the head screen."""


@dataclass(frozen=True, slots=True)
class ResultKey:
    """Every fit-relevant input of one result (spec 2.5)."""

    policy_digest: str
    registry_digest: str
    code_digest: str
    cell: Cell
    config_id: str
    seed: int
    fold_id: int

    def __post_init__(self) -> None:
        for label, value in (
            ("policy_digest", self.policy_digest),
            ("registry_digest", self.registry_digest),
            ("code_digest", self.code_digest),
            ("config_id", self.config_id),
        ):
            if not isinstance(value, str) or not value.strip():
                raise ContractViolation(f"result key {label} must be a nonempty string")
        if self.seed not in VALIDATION_SEEDS:
            raise ContractViolation(f"result key seed must come from {VALIDATION_SEEDS}")
        if not 0 <= self.fold_id < FIRST_TEST_FOLD_ID:
            raise ContractViolation(f"result key fold id {self.fold_id} is not a validation fold")

    def canonical(self) -> str:
        """Lowercase SHA-256 over the canonical JSON of the key's fields."""
        payload = {
            "schema": RESULT_KEY_SCHEMA,
            "policy_digest": self.policy_digest,
            "registry_digest": self.registry_digest,
            "code_digest": self.code_digest,
            "cell": [self.cell.horizon, self.cell.supervision],
            "config_id": self.config_id,
            "seed": self.seed,
            "fold_id": self.fold_id,
        }
        encoded = json.dumps(
            payload,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=True,
            allow_nan=False,
        ).encode("utf-8")
        return hashlib.sha256(encoded).hexdigest()


class ResultCache:
    """In-memory exact-duplicate store; a disk-backed store is a later stage.

    Reuse happens only on an exact key match.  A second write under a key that is
    already present is refused: within one run that can only mean the same fit
    was computed twice, which is a bug rather than a cache hit.
    """

    def __init__(self) -> None:
        self._records: dict[str, ResultRecord] = {}

    def get(self, key: ResultKey) -> ResultRecord | None:
        return self._records.get(key.canonical())

    def put(self, key: ResultKey, record: ResultRecord) -> None:
        digest = key.canonical()
        if digest in self._records:
            raise ContractViolation("a fit was computed twice under the same result key")
        self._records[digest] = record

    def __len__(self) -> int:
        return len(self._records)


type StageName = Literal["head_screen", "initial_profiles", "cross_block"]
type RetentionKind = Literal["baseline_plus_best_other", "full_cartesian"]
#: The run's shared scoring-label table, keyed by ``(horizon, fold id)``: the one
#: label array every candidate is scored against at those origins.
type LabelReference = MutableMapping[tuple[int, int], NDArray[np.float64]]


@dataclass(frozen=True, slots=True)
class RetentionRule:
    """How a stage keeps candidates, as data rather than as code.

    ``baseline_id`` names the configuration that is always retained for coverage
    (spec A.7.1, A.11.1).  The ids are references into the Stage 3a registry; this
    module carries no parameter row for them.
    """

    kind: RetentionKind
    keep: int
    baseline_id: str | None
    reuse_existing: int
    detail: str

    def __post_init__(self) -> None:
        if self.kind not in ("baseline_plus_best_other", "full_cartesian"):
            raise ContractViolation(f"unknown retention kind {self.kind!r}")
        if isinstance(self.keep, bool) or not isinstance(self.keep, int) or self.keep < 1:
            raise ContractViolation("retention keep must be a positive integer")
        if isinstance(self.reuse_existing, bool) or not isinstance(self.reuse_existing, int):
            raise ContractViolation("retention reuse_existing must be an integer")
        if self.reuse_existing < 0:
            raise ContractViolation("retention reuse_existing must not be negative")
        if self.kind == "baseline_plus_best_other" and not self.baseline_id:
            raise ContractViolation("baseline_plus_best_other retention needs a baseline id")
        if not self.detail.strip():
            raise ContractViolation("retention detail must be a nonempty string")

    def to_dict(self) -> dict[str, object]:
        return {
            "kind": self.kind,
            "keep": self.keep,
            "baseline_id": self.baseline_id,
            "reuse_existing": self.reuse_existing,
            "detail": self.detail,
        }


@dataclass(frozen=True, slots=True)
class StageSpec:
    """One stage of the head-screen -> profile -> cross-block state machine."""

    name: StageName
    retention: RetentionRule

    def to_dict(self) -> dict[str, object]:
        return {"name": self.name, "retention": self.retention.to_dict()}


def plan_stage_sequence() -> tuple[StageSpec, ...]:
    """The ordered search stages and their retention rules, as pure data.

    Deterministic screening runs once per horizon and is shared across the two
    supervision arms; the profile screen keeps the arm's baseline lambda; the
    final comparison is one bounded Cartesian product and stops (spec A.7.1,
    A.11.1, A.13).  No candidate is enumerated here.
    """
    return (
        StageSpec(
            name="head_screen",
            retention=RetentionRule(
                kind="baseline_plus_best_other",
                keep=2,
                baseline_id="A4",
                reuse_existing=0,
                detail=(
                    "retain A4 plus the lowest-MSE other head specification, screened once per "
                    "horizon and shared across supervision arms; deterministic, not repeated by seed"
                ),
            ),
        ),
        StageSpec(
            name="initial_profiles",
            retention=RetentionRule(
                kind="baseline_plus_best_other",
                keep=2,
                baseline_id="N9",
                reuse_existing=0,
                detail=(
                    "retain baseline N9 with the arm's baseline lambda plus the lowest-MSE other "
                    "initial profile, including its lambda"
                ),
            ),
        ),
        StageSpec(
            name="cross_block",
            retention=RetentionRule(
                kind="full_cartesian",
                keep=2,
                baseline_id=None,
                reuse_existing=2,
                detail=(
                    "2 retained heads x 2 retained neural profiles x df floors 15/20/30 = 12 "
                    "combinations, two exact fits reused; select from the whole evaluated union "
                    "and stop"
                ),
            ),
        ),
    )


@dataclass(frozen=True, slots=True)
class RoundOutcome:
    """What one fidelity round actually did."""

    index: int
    folds: tuple[int, ...]
    seeds: tuple[int, ...]
    configs_per_cell: tuple[tuple[Cell, int], ...]
    new_fits: int
    reused_fits: int

    def to_dict(self) -> dict[str, object]:
        return {
            "index": self.index,
            "folds": list(self.folds),
            "seeds": list(self.seeds),
            "configs_per_cell": {cell.cell_id: count for cell, count in self.configs_per_cell},
            "new_fits": self.new_fits,
            "reused_fits": self.reused_fits,
        }


@dataclass(frozen=True, slots=True)
class CellSelection:
    """The selected configuration of one cell, with its evidence."""

    cell: Cell
    candidate_id: str
    loss: float
    finalists: tuple[str, ...]
    evaluated: tuple[str, ...]

    def to_dict(self) -> dict[str, object]:
        return {
            "cell_id": self.cell.cell_id,
            "candidate_id": self.candidate_id,
            "loss": self.loss,
            "finalists": list(self.finalists),
            "evaluated": list(self.evaluated),
        }


@dataclass(frozen=True, slots=True)
class PlanRun:
    """The whole run's outcome, small enough to print and to assert on."""

    plan_digest: str
    stages: tuple[StageSpec, ...]
    rounds: tuple[RoundOutcome, ...]
    selections: tuple[CellSelection, ...]

    def to_dict(self) -> dict[str, object]:
        return {
            "plan_digest": self.plan_digest,
            "stages": [stage.to_dict() for stage in self.stages],
            "rounds": [round_.to_dict() for round_ in self.rounds],
            "selections": [selection.to_dict() for selection in self.selections],
        }


def _initial_configs(plan: SearchPlan, configs: Mapping[Cell, Sequence[str]]) -> dict[Cell, tuple[str, ...]]:
    tuned = set(plan.cells)
    missing = [cell.cell_id for cell in plan.cells if cell not in configs]
    if missing:
        raise ContractViolation(f"configs is missing tuned cells: {missing}")
    extra = [cell.cell_id for cell in configs if cell not in tuned]
    if extra:
        raise ContractViolation(f"configs names cells this plan does not tune: {extra}")
    resolved: dict[Cell, tuple[str, ...]] = {}
    for cell in plan.cells:
        ids = tuple(configs[cell])
        if not ids:
            raise ContractViolation(f"cell {cell.cell_id} has no candidate configurations")
        if len(set(ids)) != len(ids):
            raise ContractViolation(f"cell {cell.cell_id} repeats a candidate id")
        for config_id in ids:
            if not isinstance(config_id, str) or not config_id.strip():
                raise ContractViolation("candidate ids must be nonempty strings")
        resolved[cell] = tuple(sorted(ids))
    return resolved


def _key(plan: SearchPlan, cell: Cell, config_id: str, seed: int, fold_id: int) -> ResultKey:
    return ResultKey(
        policy_digest=plan.digest,
        registry_digest=UNRESOLVED_REGISTRY_DIGEST,
        code_digest=UNRESOLVED_CODE_DIGEST,
        cell=cell,
        config_id=config_id,
        seed=seed,
        fold_id=fold_id,
    )


def _check_record(record: ResultRecord, cell: Cell, config_id: str, seed: int, fold_id: int) -> None:
    if record.cell != cell:
        raise ContractViolation(f"runner returned a result for {record.cell.cell_id}, asked for {cell.cell_id}")
    if record.config_id != config_id:
        raise ContractViolation(f"runner returned candidate {record.config_id!r}, asked for {config_id!r}")
    if record.seed != seed:
        raise ContractViolation(f"runner returned seed {record.seed}, asked for {seed}")
    if record.folds != (fold_id,):
        raise ContractViolation(f"runner returned folds {record.folds}, asked for {(fold_id,)}")


def _evaluate(
    records: Sequence[ResultRecord],
    config_id: str,
    seeds: tuple[int, ...],
    complete: bool,
    *,
    membership: Mapping[int, tuple[bool, ...]],
    horizon: int,
    label_reference: LabelReference,
) -> Evaluation:
    """Pool one candidate's records over the scoring membership only.

    ``membership`` maps a scored fold id to a mask over that fold's forecast
    positions and is the **only** source of the scored origin set: ``scored`` is
    the membership itself and never the membership intersected with a record's
    own mask.  Intersecting them would let a candidate switch off a
    membership-true origin and win on the easier remainder, so the membership is
    applied as given and a record that does not cover it is refused instead —
    see the fail-closed rule below.

    Fail closed: a record whose mask is False anywhere the membership is True
    has not scored the registered origins.  That candidate is reported
    incomplete (``loss=inf``) rather than being scored on a subset, and
    ``select_min_mse`` never selects an incomplete configuration.

    ``label_reference`` is the run's shared scoring-label table, keyed by
    ``(horizon, fold id)``.  The membership decides *which* folds and origins are
    scored; the reference decides *which labels* they are scored against, and it
    is recorded once per fold and then required of every record, so two
    candidates cannot each be internally consistent while scoring different label
    arrays for the same origins.
    """
    if not complete:
        return Evaluation(candidate_id=config_id, loss=math.inf, complete=False)
    by_seed: dict[int, list[tuple[ResultRecord, NDArray[np.bool_]]]] = {
        seed: [] for seed in seeds
    }
    covered = True
    for record in records:
        if len(record.folds) != 1:
            raise ContractViolation(
                f"result record covers folds {record.folds}; one record is one fold"
            )
        fold_id = record.folds[0]
        allowed = membership.get(fold_id)
        if allowed is None:
            continue
        if record.mask.shape[0] != len(allowed):
            raise ContractViolation(
                f"fold {fold_id} has {record.mask.shape[0]} origins but the scoring "
                f"membership names {len(allowed)}"
            )
        scored = np.asarray(allowed, dtype=np.bool_)
        _check_shared_labels(record.labels, horizon, fold_id, label_reference, config_id)
        if not bool(record.mask[scored].all()):
            covered = False
        by_seed[record.seed].append((record, scored))
    reference = by_seed[seeds[0]]
    if not reference:
        raise ContractViolation(
            f"candidate {config_id!r} has no scored fold inside the scoring membership"
        )
    if not covered:
        return Evaluation(candidate_id=config_id, loss=math.inf, complete=False)
    labels = np.concatenate([record.labels for record, _ in reference])
    mask = np.concatenate([scored for _, scored in reference])
    predictions: dict[int, NDArray[np.float64]] = {}
    for seed in seeds:
        items = by_seed[seed]
        if len(items) != len(reference):
            raise ContractViolation(
                f"candidate {config_id!r} has {len(items)} folds at seed {seed} but "
                f"{len(reference)} at seed {seeds[0]}"
            )
        for (item, _), (base, _) in zip(items, reference, strict=True):
            if not np.array_equal(item.labels, base.labels) or not np.array_equal(item.mask, base.mask):
                raise ContractViolation(
                    f"seed {seed} scores a different origin set than seed {seeds[0]}"
                )
        predictions[seed] = np.concatenate([record.predictions for record, _ in items])
    loss = pooled_ensemble_mse(predictions, labels, mask, expected_seeds=seeds)
    return Evaluation(candidate_id=config_id, loss=loss, complete=True)


def _check_shared_labels(
    labels: NDArray[np.float64],
    horizon: int,
    fold_id: int,
    reference: LabelReference,
    candidate_id: str,
) -> None:
    """Fix or verify one fold's scoring labels against the run's shared reference.

    The membership fixes *which* folds are scored; this table fixes the labels
    those folds are scored against, so the two cannot be chosen together by one
    candidate.  The first record seen for a fold writes the labels into the
    reference and every later record must reproduce them exactly, which is what
    stops two candidates from each being internally consistent while scoring
    different label arrays for the same origins.
    """
    key = (horizon, fold_id)
    known = reference.get(key)
    if known is None:
        reference[key] = np.array(labels, dtype=np.float64, copy=True)
        return
    if known.shape != labels.shape or not np.array_equal(known, labels):
        raise ContractViolation(
            f"candidate {candidate_id!r} scores h={horizon} fold {fold_id} against labels "
            "that differ from the shared scoring reference; every candidate must score the "
            "same realised labels at the same origins"
        )


def _scoring_geometry(
    plan: SearchPlan,
    runner: FoldRunner,
) -> dict[int, tuple[tuple[FoldWindow, ...], ValidationTrim]]:
    """The runner's fold geometry and the registered scoring trim, per horizon.

    Both are derived once per horizon and shared by every candidate of every
    round, so no candidate and no round can choose its own scored origins.
    """
    geometry: dict[int, tuple[tuple[FoldWindow, ...], ValidationTrim]] = {}
    for horizon in sorted({cell.horizon for cell in plan.cells}):
        windows = tuple(runner.fold_windows(horizon))
        if not windows:
            raise ContractViolation(f"the runner supplies no fold geometry at h={horizon}")
        geometry[horizon] = (windows, scoring_membership(windows, horizon))
    return geometry


def run_plan(
    plan: SearchPlan,
    runner: FoldRunner,
    configs: Mapping[Cell, Sequence[str]],
    *,
    require_active: bool = True,
    label_reference: LabelReference | None = None,
) -> PlanRun:
    """Execute one approved plan record over the supplied per-cell candidates.

    Rounds, fold subsets, seed subsets, the halving rule and the finalist count
    all come from ``plan``.  Round *n* reuses round *n-1*'s fits by exact key, so
    a nested ladder costs unique fits rather than the sum of its rounds.  The
    minimum-MSE selector runs once per cell, over that cell's finalists only.

    Scoring membership is PR-3.14's whole-quarter trim, computed once per horizon
    from the runner's own fold geometry and shared by every candidate and round.
    A fit is still computed for every fold the round names; what the trim decides
    is which origins enter ``pooled_ensemble_mse``.

    ``label_reference`` is the run's shared scoring-label table.  Passing one in
    makes several ``run_plan`` calls — the staged path's profile and cross-block
    stages, say — agree on the labels as well as on the origins; omitting it
    creates a fresh table for this call.

    ``require_active`` is True for every real entry point, so an inactive
    de-escalation record is refused until the human gate of spec Section 12
    activates it.  Setting it False still validates the record's digest and is
    for synthetic verification of the three-round path only: it authorises no
    result and no run.
    """
    if require_active:
        plan.require_active()
    else:
        plan.validate()
    active = _initial_configs(plan, configs)
    geometry = _scoring_geometry(plan, runner)
    scoring = {
        horizon: scoring_fold_masks(membership, windows)
        for horizon, (windows, membership) in geometry.items()
    }
    labels_shared: LabelReference = {} if label_reference is None else label_reference
    evaluated: dict[Cell, tuple[str, ...]] = {cell: active[cell] for cell in plan.cells}
    cache = ResultCache()
    outcomes: list[RoundOutcome] = []
    last_index = len(plan.rounds) - 1
    finalists: dict[Cell, tuple[str, ...]] = {}
    last_evaluations: dict[Cell, tuple[Evaluation, ...]] = {}

    for index, round_ in enumerate(plan.rounds):
        folds = round_fold_ids(round_)
        counts_this_round = tuple((cell, len(active[cell])) for cell in plan.cells)
        new_fits = 0
        reused_fits = 0
        for cell in plan.cells:
            windows, _ = geometry[cell.horizon]
            known = {window.fold_id for window in windows}
            unknown = [fold_id for fold_id in folds if fold_id not in known]
            if unknown:
                raise ContractViolation(
                    f"h={cell.horizon}: the runner supplies no fold geometry for ids {unknown}"
                )
            rankings: list[Evaluation] = []
            for config_id in active[cell]:
                records: list[ResultRecord] = []
                complete = True
                for seed in round_.seeds:
                    for fold_id in folds:
                        key = _key(plan, cell, config_id, seed, fold_id)
                        record = cache.get(key)
                        if record is None:
                            record = runner.run(cell, config_id, seed, (fold_id,))
                            _check_record(record, cell, config_id, seed, fold_id)
                            cache.put(key, record)
                            new_fits += 1
                        else:
                            reused_fits += 1
                        records.append(record)
                        complete = complete and record.complete
                rankings.append(
                    _evaluate(
                        records,
                        config_id,
                        round_.seeds,
                        complete,
                        membership=scoring[cell.horizon],
                        horizon=cell.horizon,
                        label_reference=labels_shared,
                    )
                )
            ordered = sorted(
                rankings,
                key=lambda item: (0 if item.complete else 1, item.loss, item.candidate_id),
            )
            keep = retained_count(plan, len(ordered), final_round=index + 1 >= last_index)
            retained = ordered[:keep]
            if index == last_index:
                finalists[cell] = tuple(item.candidate_id for item in retained)
                last_evaluations[cell] = tuple(retained)
            active[cell] = tuple(item.candidate_id for item in retained)
        outcomes.append(
            RoundOutcome(
                index=index,
                folds=folds,
                seeds=round_.seeds,
                configs_per_cell=counts_this_round,
                new_fits=new_fits,
                reused_fits=reused_fits,
            )
        )

    selections: list[CellSelection] = []
    for cell in plan.cells:
        pool = last_evaluations[cell]
        winner = select_min_mse(pool)
        loss = next(item.loss for item in pool if item.candidate_id == winner)
        selections.append(
            CellSelection(
                cell=cell,
                candidate_id=winner,
                loss=loss,
                finalists=finalists[cell],
                evaluated=evaluated[cell],
            )
        )

    return PlanRun(
        plan_digest=plan.digest,
        stages=plan_stage_sequence(),
        rounds=tuple(outcomes),
        selections=tuple(selections),
    )


# ---- The DU-007 staged search, above run_plan ------------------------------
#
# ``run_plan`` fits and pools whatever ids it is handed; it knows nothing about
# which ids belong together, which one is the baseline, or what a cross-block is.
# This section owns that: it builds the candidate sets from the registry, calls
# ``run_plan`` for every fit, and selects from the union of everything evaluated
# instead of from the last stage's survivors.

#: ``H-<head>``: one A.7.1 head screened with the decoder held at zero.
_HEAD_SCREEN_ID: Final = re.compile(r"\AH-(A[0-9]+)\Z")
#: ``C-<head>-<profile>-G<floor>``: one complete cross-block pipeline configuration.
_CROSS_BLOCK_ID: Final = re.compile(r"\AC-(A[0-9]+)-([NF][0-9]+)-G([0-9]+)\Z")

_HEAD_IDS: Final = frozenset(row.candidate_id for row in HEAD_PROFILES)


@dataclass(frozen=True, slots=True)
class CandidateSettings:
    """What one staged candidate id decodes to.

    A ``head_screen`` id names a screening measurement, so its neural profile and
    df floor are ``None`` and ``is_pipeline_configuration`` is False: the screen
    chooses which heads continue, it is not itself a tunable configuration.  An
    ``initial_profiles`` or ``cross_block`` id names the complete pipeline the
    registry defines.
    """

    candidate_id: str
    stage: StageName
    head_id: str
    neural_id: str | None
    base_neural_id: str | None
    lambda_weight: float | None
    df_floor: int | None

    def __post_init__(self) -> None:
        if self.stage not in ("head_screen", "initial_profiles", "cross_block"):
            raise ContractViolation(f"unknown stage {self.stage!r} for {self.candidate_id!r}")
        if self.head_id not in _HEAD_IDS:
            raise ContractViolation(f"{self.head_id!r} is not an approved head profile")
        if self.stage == "head_screen":
            if self.neural_id is not None or self.df_floor is not None:
                raise ContractViolation("a head screen names no neural profile and no df floor")
        elif self.neural_id is None or self.df_floor is None or self.lambda_weight is None:
            raise ContractViolation(
                f"{self.candidate_id!r} must decode to a neural profile, a lambda and a df floor"
            )
        if self.df_floor is not None and self.df_floor not in DF_FLOORS:
            raise ContractViolation(f"df floor {self.df_floor} is not one of {DF_FLOORS}")

    @property
    def is_pipeline_configuration(self) -> bool:
        """True when this id names a complete head + neural profile + df floor."""
        return self.neural_id is not None and self.df_floor is not None

    def to_dict(self) -> dict[str, object]:
        return {
            "candidate_id": self.candidate_id,
            "stage": self.stage,
            "head_id": self.head_id,
            "neural_id": self.neural_id,
            "base_neural_id": self.base_neural_id,
            "lambda": self.lambda_weight,
            "df_floor": self.df_floor,
            "pipeline_configuration": self.is_pipeline_configuration,
        }


def decode_candidate_id(candidate_id: str, supervision: Supervision) -> CandidateSettings:
    """Decode one staged candidate id into the settings it names.

    The id is the only thing a runner receives, so decoding is a pure function of
    the id plus the arm: an ``N`` row's lambda is the arm's baseline weight, an
    ``F`` row's lambda is its own.  An id that does not parse, or that names an
    unapproved row, is refused rather than guessed at.
    """
    if not isinstance(candidate_id, str) or not candidate_id.strip():
        raise ContractViolation("a staged candidate id must be a nonempty string")
    head_match = _HEAD_SCREEN_ID.fullmatch(candidate_id)
    if head_match is not None:
        head_id = head_match.group(1)
        if head_id not in _HEAD_IDS:
            raise ContractViolation(f"{head_id!r} is not an approved head profile")
        return CandidateSettings(
            candidate_id=candidate_id,
            stage="head_screen",
            head_id=head_id,
            neural_id=None,
            base_neural_id=None,
            lambda_weight=None,
            df_floor=None,
        )
    initial_match = INITIAL_PROFILE_ID.fullmatch(candidate_id)
    if initial_match is not None:
        profile_id = initial_match.group("neural")
        return CandidateSettings(
            candidate_id=candidate_id,
            stage="initial_profiles",
            head_id=BASELINE_HEAD_ID,
            neural_id=profile_id,
            base_neural_id=base_neural_row_id(profile_id),
            lambda_weight=profile_lambda(profile_id, supervision),
            df_floor=INITIAL_DF_FLOOR,
        )
    cross_match = _CROSS_BLOCK_ID.fullmatch(candidate_id)
    if cross_match is not None:
        head_id, profile_id, floor_text = cross_match.groups()
        if head_id not in _HEAD_IDS:
            raise ContractViolation(f"{head_id!r} is not an approved head profile")
        return CandidateSettings(
            candidate_id=candidate_id,
            stage="cross_block",
            head_id=head_id,
            neural_id=profile_id,
            base_neural_id=base_neural_row_id(profile_id),
            lambda_weight=profile_lambda(profile_id, supervision),
            df_floor=int(floor_text),
        )
    raise ContractViolation(
        f"{candidate_id!r} is not a staged candidate id "
        "(expected H-<head>, I-<profile> or C-<head>-<profile>-G<floor>)"
    )


@dataclass(frozen=True, slots=True)
class CandidateTrace:
    """One evaluated candidate: its loss, its completeness and where it came from."""

    candidate_id: str
    stage: StageName
    loss: float
    complete: bool
    eligible: bool

    def to_dict(self) -> dict[str, object]:
        return {
            "candidate_id": self.candidate_id,
            "stage": self.stage,
            "loss": self.loss,
            "complete": self.complete,
            "eligible": self.eligible,
        }


@dataclass(frozen=True, slots=True)
class StageOutcome:
    """What one stage did: configurations, fits and what it retained.

    ``new_fits`` and ``reused_fits`` are the fold/seed counts ``run_plan`` itself
    reported, so the head screen's zero and the cross-block's ten-per-cell are
    observable rather than asserted.
    """

    name: StageName
    new_configurations: tuple[tuple[Cell, int], ...]
    reused_configurations: tuple[tuple[Cell, int], ...]
    new_fits: int
    reused_fits: int
    retained: tuple[tuple[Cell, tuple[str, ...]], ...]

    def to_dict(self) -> dict[str, object]:
        return {
            "name": self.name,
            "new_configurations": {
                cell.cell_id: count for cell, count in self.new_configurations
            },
            "reused_configurations": {
                cell.cell_id: count for cell, count in self.reused_configurations
            },
            "new_fits": self.new_fits,
            "reused_fits": self.reused_fits,
            "retained": {cell.cell_id: list(ids) for cell, ids in self.retained},
        }


@dataclass(frozen=True, slots=True)
class StagedCellSelection:
    """One cell's staged outcome: its winner, its decoded settings and every candidate."""

    cell: Cell
    candidate_id: str
    settings: CandidateSettings
    loss: float
    retained_heads: tuple[str, ...]
    retained_profiles: tuple[str, ...]
    trace: tuple[CandidateTrace, ...]

    def to_dict(self) -> dict[str, object]:
        return {
            "cell_id": self.cell.cell_id,
            "candidate_id": self.candidate_id,
            "settings": self.settings.to_dict(),
            "loss": self.loss,
            "retained_heads": list(self.retained_heads),
            "retained_profiles": list(self.retained_profiles),
            "trace": [item.to_dict() for item in self.trace],
        }


@dataclass(frozen=True, slots=True)
class StagedSearchRun:
    """The whole staged run, small enough to print and to assert on."""

    plan_digest: str
    registry_digest: str
    stages: tuple[StageSpec, ...]
    head_screen_evaluations: int
    stage_outcomes: tuple[StageOutcome, ...]
    selections: tuple[StagedCellSelection, ...]

    def to_dict(self) -> dict[str, object]:
        return {
            "plan_digest": self.plan_digest,
            "registry_digest": self.registry_digest,
            "stages": [stage.to_dict() for stage in self.stages],
            "head_screen_evaluations": self.head_screen_evaluations,
            "stage_outcomes": [outcome.to_dict() for outcome in self.stage_outcomes],
            "selections": [selection.to_dict() for selection in self.selections],
        }


class _RecordingRunner:
    """Pass-through wrapper that keeps every ``ResultRecord`` a stage produced.

    ``run_plan`` owns the fitting and the reuse; the orchestrator needs each
    candidate's pooled loss, so it reads back the records the fitter was given
    instead of fitting anything itself.
    """

    def __init__(self, runner: FoldRunner) -> None:
        self._runner = runner
        self.records: dict[tuple[Cell, str, int, int], ResultRecord] = {}

    def fold_windows(self, horizon: int) -> tuple[FoldWindow, ...]:
        return tuple(self._runner.fold_windows(horizon))

    def run(
        self,
        cell: Cell,
        config_id: str,
        seed: int,
        folds: tuple[int, ...],
    ) -> ResultRecord:
        record = self._runner.run(cell, config_id, seed, folds)
        for fold_id in folds:
            self.records[(cell, config_id, seed, fold_id)] = record
        return record


def _retain_baseline_plus_best(
    evaluations: Mapping[str, Evaluation],
    baseline_id: str,
    keep: int,
) -> tuple[str, ...]:
    """The baseline id plus the lowest-MSE complete others, with the baseline first.

    The baseline is retained before any loss is looked at, so a cheaper competitor
    cannot displace it (spec A.7.1, A.11.1).  Ordering the rest by ``(loss, id)``
    keeps the retention deterministic.

    An incomplete candidate is ineligible and is never carried into the
    cross-block.  An incomplete baseline, or too few complete candidates to fill
    the retention, stops the run: spec 2.5 requires a report, not a substitute.
    """
    if baseline_id not in evaluations:
        raise ContractViolation(f"the retention baseline {baseline_id!r} was never evaluated")
    if not evaluations[baseline_id].complete:
        raise ReadinessError(
            f"the retention baseline {baseline_id!r} is incomplete; an incomplete candidate is "
            "ineligible, so the run stops and reports rather than retaining it"
        )
    complete = sorted(
        (item for item in evaluations.values() if item.complete),
        key=lambda item: (item.loss, item.candidate_id),
    )
    if len(complete) < keep:
        raise ReadinessError(
            f"{len(complete)} complete candidate(s) cannot supply the baseline plus {keep - 1} "
            "other(s); the run stops and reports rather than retaining an incomplete candidate"
        )
    retained: list[str] = [baseline_id]
    for item in complete:
        if len(retained) >= keep:
            break
        if item.candidate_id != baseline_id:
            retained.append(item.candidate_id)
    return tuple(retained)


def _score_head_screen(
    record: HeadScreenRecord,
    horizon: int,
    masks: Mapping[int, tuple[bool, ...]],
    label_reference: LabelReference,
) -> Evaluation:
    """Pool one head screen over the registered scoring membership at ``horizon``.

    The same ``pooled_ensemble_mse`` estimator is applied, with the screen's one
    deterministic forecast as a single-seed "ensemble": the screen is not a second
    metric, and it scores exactly the origins the pipeline candidates score.

    The scored set is the membership alone, and a screen whose mask does not
    cover it is reported incomplete rather than scored on the easier remainder —
    the same fail-closed rule :func:`_evaluate` applies.  The screen's labels are
    recorded in the run's shared reference, so a screen and a pipeline candidate
    cannot score different label arrays for the same origins.
    """
    candidate_id = f"H-{record.head_id}"
    if record.horizon != horizon:
        raise ContractViolation(
            f"the runner screened h={record.horizon}, the orchestrator asked for h={horizon}"
        )
    if not record.complete:
        return Evaluation(candidate_id=candidate_id, loss=math.inf, complete=False)
    predictions: list[NDArray[np.float64]] = []
    labels: list[NDArray[np.float64]] = []
    scored: list[NDArray[np.bool_]] = []
    covered = True
    for fold_id, prediction, label, mask in zip(
        record.fold_ids, record.predictions, record.labels, record.masks, strict=True
    ):
        allowed = masks.get(fold_id)
        if allowed is None:
            continue
        if mask.shape[0] != len(allowed):
            raise ContractViolation(
                f"head screen fold {fold_id} has {mask.shape[0]} origins but the scoring "
                f"membership names {len(allowed)}"
            )
        membership_mask = np.asarray(allowed, dtype=np.bool_)
        _check_shared_labels(label, horizon, fold_id, label_reference, candidate_id)
        if not bool(mask[membership_mask].all()):
            covered = False
        predictions.append(prediction)
        labels.append(label)
        scored.append(membership_mask)
    if not predictions:
        raise ContractViolation(f"the head screen at h={horizon} covers no scored fold")
    if not covered:
        return Evaluation(candidate_id=candidate_id, loss=math.inf, complete=False)
    loss = pooled_ensemble_mse(
        {0: np.concatenate(predictions)},
        np.concatenate(labels),
        np.concatenate(scored),
        expected_seeds=(0,),
    )
    return Evaluation(candidate_id=candidate_id, loss=loss, complete=True)


def _pool_candidate(
    records: Mapping[tuple[Cell, str, int, int], ResultRecord],
    cell: Cell,
    config_id: str,
    seeds: tuple[int, ...],
    folds: tuple[int, ...],
    membership: Mapping[int, tuple[bool, ...]],
    label_reference: LabelReference,
) -> Evaluation:
    """Pool one candidate's recorded fits for this cell and fidelity round."""
    wanted = set(folds)
    selected = [
        record
        for (record_cell, record_config, _seed, fold_id), record in records.items()
        if record_cell == cell and record_config == config_id and fold_id in wanted
    ]
    complete = bool(selected) and all(record.complete for record in selected)
    return _evaluate(
        selected,
        config_id,
        seeds,
        complete,
        membership=membership,
        horizon=cell.horizon,
        label_reference=label_reference,
    )


def _initial_profile_ids(supervision: Supervision) -> tuple[str, ...]:
    """The initial neural profiles one arm evaluates at the retained A4 and floor 30.

    Twelve ``N`` rows in both arms; forecast-all adds the six ``F`` rows at their
    own lambdas, which is the 12 + 6 = 18 of spec A.11.1.
    """
    ids = [f"I-{row.candidate_id}" for row in NEURAL_PROFILES]
    if supervision == "forecast_all":
        ids.extend(f"I-{row.candidate_id}" for row in FORECAST_ALL_PROFILES)
    return tuple(ids)


def run_staged_search(
    plan: SearchPlan,
    runner: StagedRunner,
    *,
    require_active: bool = True,
    cross_block: Sequence[Sequence[str]] | None = None,
) -> StagedSearchRun:
    """Execute the DU-007 staged search for every cell of ``plan``.

    Per cell the sequence is: screen the six A.7.1 heads once per horizon with the
    decoder at zero and share that screen across both arms; evaluate the arm's
    initial neural profiles at the retained A4 and df floor 30 and retain N9 plus
    the best other; run the 2 x 2 x 3 cross-block, reusing the two fits the
    profile stage already produced; then select the minimum pooled ensemble MSE
    over the union of every complete configuration evaluated in the cell, with
    exact ties broken by the lowest candidate id.

    The two reused cross-block combinations are the A4 / df-floor-30 points the
    profile stage already fitted, so they enter the union under their
    ``I-<profile>`` ids and the cross-block contributes its ten new ids.  One fit
    is therefore never two candidates, and the union is a union of
    *configurations* rather than of id spellings.

    ``run_plan`` does every fold/seed fit and reports every fit count, so this
    function changes no plan digest and no budget arithmetic.  ``cross_block``
    exists only to be refused: the orchestrator builds the cross-block from the
    registry and the retained sets, because a caller-supplied list could name
    initial profiles that were never evaluated at the reused combinations.

    A head-screen row is recorded in the trace and scored with the same estimator,
    but it is not a complete pipeline configuration — no neural profile and no df
    floor — so it is ineligible for selection.
    """
    if cross_block is not None:
        raise ContractViolation(
            "run_staged_search builds the cross-block itself from the registry and the "
            "retained sets; a caller-supplied cross-block list is refused"
        )
    if require_active:
        plan.require_active()
    else:
        plan.validate()
    stages = plan_stage_sequence()
    head_stage, profile_stage, _ = stages
    geometry = _scoring_geometry(plan, runner)
    scoring = {
        horizon: scoring_fold_masks(membership, windows)
        for horizon, (windows, membership) in geometry.items()
    }
    horizons = tuple(sorted({cell.horizon for cell in plan.cells}))
    seeds = plan.rounds[-1].seeds
    folds = round_fold_ids(plan.rounds[-1])
    # One shared scoring-label table for the whole run: the head screens, the
    # profile stage and the cross-block must all be scored against the same
    # realised labels, not merely against the same origins.
    label_reference: LabelReference = {}

    # ---- a. head screen: six profiles, once per horizon, shared across arms
    head_evaluations: dict[int, dict[str, Evaluation]] = {}
    for horizon in horizons:
        scored: dict[str, Evaluation] = {}
        for row in HEAD_PROFILES:
            record = runner.run_head_screen(horizon, row.candidate_id)
            evaluation = _score_head_screen(
                record, horizon, scoring[horizon], label_reference
            )
            scored[evaluation.candidate_id] = evaluation
        head_evaluations[horizon] = scored
    retained_heads = {
        horizon: _retain_baseline_plus_best(
            head_evaluations[horizon],
            f"H-{BASELINE_HEAD_ID}",
            head_stage.retention.keep,
        )
        for horizon in horizons
    }

    # ---- b. initial profiles at the retained A4 and df floor 30
    initial_ids = {cell: _initial_profile_ids(cell.supervision) for cell in plan.cells}
    profile_runner = _RecordingRunner(runner)
    profile_run = run_plan(
        plan,
        profile_runner,
        initial_ids,
        require_active=require_active,
        label_reference=label_reference,
    )
    initial_evaluations: dict[Cell, dict[str, Evaluation]] = {}
    for cell in plan.cells:
        initial_evaluations[cell] = {
            config_id: _pool_candidate(
                profile_runner.records,
                cell,
                config_id,
                seeds,
                folds,
                scoring[cell.horizon],
                label_reference,
            )
            for config_id in initial_ids[cell]
        }
    retained_profiles = {
        cell: _retain_baseline_plus_best(
            initial_evaluations[cell],
            f"I-{BASELINE_NEURAL_ID}",
            profile_stage.retention.keep,
        )
        for cell in plan.cells
    }

    # ---- c. the bounded cross-block, reusing the two profile-stage fits
    cross_new: dict[Cell, tuple[str, ...]] = {}
    cross_reused: dict[Cell, tuple[str, ...]] = {}
    for cell in plan.cells:
        heads = retained_heads[cell.horizon]
        profiles = retained_profiles[cell]
        if len(heads) != plan.cross_block.head_specs:
            raise ContractViolation(
                f"{cell.cell_id}: the record defines {plan.cross_block.head_specs} retained "
                f"heads but {len(heads)} survived the screen"
            )
        if len(profiles) != plan.cross_block.neural_profiles:
            raise ContractViolation(
                f"{cell.cell_id}: the record defines {plan.cross_block.neural_profiles} retained "
                f"neural profiles but {len(profiles)} survived the screen"
            )
        new: list[str] = []
        reused: list[str] = []
        for retained_head in heads:
            head_id = decode_candidate_id(retained_head, cell.supervision).head_id
            for profile_id in profiles:
                body = decode_candidate_id(profile_id, cell.supervision).neural_id
                for floor in plan.cross_block.df_floors:
                    candidate_id = f"C-{head_id}-{body}-G{floor}"
                    if head_id == BASELINE_HEAD_ID and floor == INITIAL_DF_FLOOR:
                        if f"I-{body}" not in initial_evaluations[cell]:
                            raise ContractViolation(
                                f"{cell.cell_id}: {candidate_id!r} would reuse the initial-profile "
                                f"fit I-{body}, which the profile stage never evaluated"
                            )
                        reused.append(candidate_id)
                    else:
                        new.append(candidate_id)
        if len(reused) != plan.cross_block.reused_combinations:
            raise ContractViolation(
                f"{cell.cell_id}: the record reuses {plan.cross_block.reused_combinations} "
                f"combinations but {len(reused)} are already evaluated"
            )
        cross_new[cell] = tuple(new)
        cross_reused[cell] = tuple(reused)
    unfilled = [cell.cell_id for cell in plan.cells if not cross_new[cell]]
    if unfilled:
        raise ContractViolation(
            f"the cross-block leaves {unfilled} with no new combination to fit"
        )

    cross_runner = _RecordingRunner(runner)
    cross_run = run_plan(
        plan,
        cross_runner,
        cross_new,
        require_active=require_active,
        label_reference=label_reference,
    )
    cross_evaluations: dict[Cell, dict[str, Evaluation]] = {}
    for cell in plan.cells:
        cross_evaluations[cell] = {
            config_id: _pool_candidate(
                cross_runner.records,
                cell,
                config_id,
                seeds,
                folds,
                scoring[cell.horizon],
                label_reference,
            )
            for config_id in cross_new[cell]
        }

    # ---- d/e. selection over the union of everything evaluated in the cell
    selections: list[StagedCellSelection] = []
    for cell in plan.cells:
        trace: list[CandidateTrace] = []
        for _, evaluation in sorted(head_evaluations[cell.horizon].items()):
            trace.append(
                CandidateTrace(
                    candidate_id=evaluation.candidate_id,
                    stage="head_screen",
                    loss=evaluation.loss,
                    complete=evaluation.complete,
                    eligible=False,
                )
            )
        stage_pools: tuple[tuple[StageName, Mapping[str, Evaluation]], ...] = (
            ("initial_profiles", initial_evaluations[cell]),
            ("cross_block", cross_evaluations[cell]),
        )
        for stage_name, pool in stage_pools:
            for candidate_id, evaluation in sorted(pool.items()):
                trace.append(
                    CandidateTrace(
                        candidate_id=candidate_id,
                        stage=stage_name,
                        loss=evaluation.loss,
                        complete=evaluation.complete,
                        eligible=evaluation.complete,
                    )
                )
        eligible = tuple(
            Evaluation(item.candidate_id, item.loss, item.complete)
            for item in trace
            if item.eligible
        )
        winner = select_min_mse(eligible)
        chosen = next(item for item in trace if item.candidate_id == winner)
        selections.append(
            StagedCellSelection(
                cell=cell,
                candidate_id=winner,
                settings=decode_candidate_id(winner, cell.supervision),
                loss=chosen.loss,
                retained_heads=retained_heads[cell.horizon],
                retained_profiles=retained_profiles[cell],
                trace=tuple(trace),
            )
        )

    head_outcome = StageOutcome(
        name="head_screen",
        new_configurations=tuple((cell, len(HEAD_PROFILES)) for cell in plan.cells),
        reused_configurations=tuple((cell, 0) for cell in plan.cells),
        new_fits=0,
        reused_fits=0,
        retained=tuple((cell, retained_heads[cell.horizon]) for cell in plan.cells),
    )
    profile_outcome = StageOutcome(
        name="initial_profiles",
        new_configurations=tuple((cell, len(initial_ids[cell])) for cell in plan.cells),
        reused_configurations=tuple((cell, 0) for cell in plan.cells),
        new_fits=sum(round_.new_fits for round_ in profile_run.rounds),
        reused_fits=sum(round_.reused_fits for round_ in profile_run.rounds),
        retained=tuple((cell, retained_profiles[cell]) for cell in plan.cells),
    )
    cross_outcome = StageOutcome(
        name="cross_block",
        new_configurations=tuple((cell, len(cross_new[cell])) for cell in plan.cells),
        reused_configurations=tuple((cell, len(cross_reused[cell])) for cell in plan.cells),
        new_fits=sum(round_.new_fits for round_ in cross_run.rounds),
        reused_fits=sum(round_.reused_fits for round_ in cross_run.rounds),
        retained=(),
    )

    return StagedSearchRun(
        plan_digest=plan.digest,
        registry_digest=registry_digest(),
        stages=stages,
        head_screen_evaluations=len(HEAD_PROFILES) * len(horizons),
        stage_outcomes=(head_outcome, profile_outcome, cross_outcome),
        selections=tuple(selections),
    )
