"""The one execution path for the three approved search-plan records.

Task 6a.1.1, build plan 4.1.  ``run_plan`` reads ``rounds``, the round's fold and
seed subset, ``finalists_per_cell`` and the halving rule from the active
``SearchPlan``.  It does not know which record it is running: the baseline's
single full-fidelity round and scenario 2's three-round ladder traverse the same
statements, so a de-escalation is a record swap rather than a second code path.

What is deliberately absent
---------------------------
No candidate table, no head screen implementation, no graph adapter and no fold
fit.  ``plan_stage_sequence`` returns the search's stage names and retention
rules as *data*; the approved rows that populate them arrive with the Stage 3a
registry.  The runner is injected, so the orchestration is exercised here with a
cheap deterministic synthetic runner and later with the real fold fit.

Resume semantics
----------------
Every fit is keyed by ``ResultKey``: policy (plan) digest, registry digest, code
digest, cell, candidate id, seed and fold id.  A repeated key is reused only when
every one of those matches, so a changed policy, registry, code version, cell,
candidate, seed or fold is a different key rather than a silently reused number.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import hashlib
import json
import math
from typing import Final, Literal, Protocol

import numpy as np
from numpy.typing import NDArray

from ..experiment_contracts import ContractViolation
from ..timing import FoldWindow, ValidationTrim
from .protocol import (
    FIRST_TEST_FOLD_ID,
    VALIDATION_SEEDS,
    Cell,
    SearchPlan,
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
    "FoldRunner",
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
) -> Evaluation:
    """Pool one candidate's records over the scoring membership only.

    ``membership`` maps a scored fold id to a mask over that fold's forecast
    positions.  A fold the registered trim leaves out has no entry, so its records
    never reach ``pooled_ensemble_mse``; a scored fold keeps only the origins the
    mask admits.  Dropping a difficult origin is therefore impossible for a
    candidate, because the membership is one object shared by every candidate.
    """
    if not complete:
        return Evaluation(candidate_id=config_id, loss=math.inf, complete=False)
    by_seed: dict[int, list[tuple[ResultRecord, NDArray[np.bool_]]]] = {
        seed: [] for seed in seeds
    }
    for record in records:
        if len(record.folds) != 1:
            raise ContractViolation(
                f"result record covers folds {record.folds}; one record is one fold"
            )
        allowed = membership.get(record.folds[0])
        if allowed is None:
            continue
        if record.mask.shape[0] != len(allowed):
            raise ContractViolation(
                f"fold {record.folds[0]} has {record.mask.shape[0]} origins but the scoring "
                f"membership names {len(allowed)}"
            )
        scored = record.mask & np.asarray(allowed, dtype=np.bool_)
        by_seed[record.seed].append((record, scored))
    reference = by_seed[seeds[0]]
    if not reference:
        raise ContractViolation(
            f"candidate {config_id!r} has no scored fold inside the scoring membership"
        )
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
