"""Immutable search-plan records and the validation-time access boundary.

Task 6a.1.1.  This module owns the *data* of the approved search: the eight
tuning cells, the three pre-approved ladder records (baseline plus the two
inactive de-escalation scenarios), and the arithmetic that turns a record into a
fit budget.  It contains no candidate table, no fold geometry and no model code.

Why the budget lives in a record
--------------------------------
The build plan is explicit that the compute budget is data, not control flow:
"Every fit count the engine reports is computed from the active record.  No
module may hardcode 24,000, 22,800, 40, 3, 22, 28 or 200 as a control value."
So ``SearchPlan`` carries ``rounds``, ``finalists_per_cell`` and ``cross_block``
and every consumer — the driver, the CLI, the tests — reads them from there.  A
later de-escalation is then a record swap behind the human gate recorded in
DU-007, not a rewrite of the engine.

The three approved records
--------------------------
``SearchPlan.baseline()``   40 folds x seeds 0-2, one round, no elimination.
``SearchPlan.scenario_1()`` 10/20/40 folds over seeds 0 / 0-1 / 0-2, six
                            finalists per cell, all eight cells.
``SearchPlan.scenario_2()`` the same ladder over the four h=3 and h=6 cells;
                            h=1 and h=12 inherit from h=3 and h=6.

Scenarios 1 and 2 are **inactive**.  ``require_active`` refuses them, and
``validate`` refuses any record whose digest is not one of the three: a tampered
field produces a new digest and therefore a refusal rather than a silent run.
"""
from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import date, datetime
import hashlib
import json
from typing import Final, Literal

import pandas as pd

from ..experiment_contracts import ContractViolation
from ..timing import (
    VALIDATION_LABEL_BOUND,
    DateLike,
    FoldWindow,
    TimingError,
    ValidationTrim,
    scoreable_validation_origins,
)

__all__: tuple[str, ...] = (
    "PLAN_SCHEMA",
    "Supervision",
    "HORIZONS",
    "SUPERVISIONS",
    "VALIDATION_SEEDS",
    "OOS_SEEDS",
    "FIRST_TEST_FOLD_ID",
    "VALIDATION_FOLD_IDS",
    "Cell",
    "Round",
    "CrossBlock",
    "Inheritance",
    "SearchPlan",
    "APPROVED_DIGESTS",
    "all_cells",
    "retained_count",
    "round_fold_ids",
    "compute_fit_count",
    "ReadinessState",
    "Readiness",
    "plan_readiness",
    "ensure_validation_boundary",
    "scoring_membership",
    "scoring_fold_masks",
)

type Supervision = Literal["cpi_only", "forecast_all"]
type ReadinessState = Literal["ready", "blocked"]

#: Identifies what a plan digest covers, so a later change to the payload shape
#: is a visible schema change rather than a silent shift in every record's name.
PLAN_SCHEMA: Final = "abacus-tuning-search-plan-v1"

#: Reference Arm 1 at N = 30: four horizons and both supervision arms.
HORIZONS: tuple[int, ...] = (1, 3, 6, 12)
SUPERVISIONS: tuple[Supervision, ...] = ("cpi_only", "forecast_all")

#: Spec 2.4: the validation selector is the three-seed ensemble mean.  The OOS
#: seeds are declared here so a later stage cannot quietly widen validation.
VALIDATION_SEEDS: tuple[int, ...] = (0, 1, 2)
OOS_SEEDS: tuple[int, ...] = (0, 1, 2, 3, 4)

#: Calendar boundary, not a search budget: validation is quarterly folds 0-39
#: (2000-2009) and the test period starts at fold 40 (2010-01).  No tuning-stage
#: code may touch a fold at or above this id.
FIRST_TEST_FOLD_ID: Final = 40
VALIDATION_FOLD_IDS: tuple[int, ...] = tuple(range(FIRST_TEST_FOLD_ID))


@dataclass(frozen=True, slots=True, order=True)
class Cell:
    """One tuning cell: ``(horizon, supervision)`` for reference Arm 1, N = 30."""

    horizon: int
    supervision: Supervision

    def __post_init__(self) -> None:
        if isinstance(self.horizon, bool) or not isinstance(self.horizon, int):
            raise ContractViolation("cell horizon must be an integer")
        if self.horizon not in HORIZONS:
            raise ContractViolation(f"cell horizon must be one of {HORIZONS}")
        if self.supervision not in SUPERVISIONS:
            raise ContractViolation(f"cell supervision must be one of {SUPERVISIONS}")

    @property
    def cell_id(self) -> str:
        """Stable identifier used in records, cache keys and report headings."""
        return f"h{self.horizon}-{self.supervision}"

    def to_dict(self) -> dict[str, object]:
        return {"cell_id": self.cell_id, "horizon": self.horizon, "supervision": self.supervision}


@dataclass(frozen=True, slots=True)
class Round:
    """One fidelity round of a plan, exactly as spec I.3.2 describes it.

    ``folds`` is the number of preassigned, evenly spaced validation folds the
    round evaluates (I.3.6.1), ``seeds`` the nested seed subset (I.3.6.2) and
    ``configs`` the ceiling on configurations evaluated in that round across
    every cell of the plan.  ``configs`` is recorded data: it is the ladder the
    owner approved, and ``compute_fit_count`` checks it against the per-cell
    inventory rather than re-deriving it from a literal.
    """

    folds: int
    seeds: tuple[int, ...]
    configs: int

    def __post_init__(self) -> None:
        if isinstance(self.folds, bool) or not isinstance(self.folds, int) or self.folds < 1:
            raise ContractViolation("round folds must be a positive integer")
        if FIRST_TEST_FOLD_ID % self.folds:
            raise ContractViolation(
                "round folds must divide the validation fold count evenly so the "
                f"subset is preassigned and nested; got {self.folds}"
            )
        if not isinstance(self.seeds, tuple) or not self.seeds:
            raise ContractViolation("round seeds must be a nonempty tuple")
        previous = -1
        for seed in self.seeds:
            if isinstance(seed, bool) or not isinstance(seed, int):
                raise ContractViolation("round seeds must be integers")
            if seed not in VALIDATION_SEEDS:
                raise ContractViolation(f"round seeds must come from {VALIDATION_SEEDS}; got {seed}")
            if seed <= previous:
                raise ContractViolation("round seeds must be strictly increasing")
            previous = seed
        if isinstance(self.configs, bool) or not isinstance(self.configs, int) or self.configs < 1:
            raise ContractViolation("round configs must be a positive integer")

    def to_dict(self) -> dict[str, object]:
        return {"folds": self.folds, "seeds": list(self.seeds), "configs": self.configs}


@dataclass(frozen=True, slots=True)
class CrossBlock:
    """The bounded final comparison of spec A.13, expressed as data."""

    head_specs: int
    neural_profiles: int
    df_floors: tuple[int, ...]
    reused_combinations: int

    def __post_init__(self) -> None:
        for label, value in (
            ("head_specs", self.head_specs),
            ("neural_profiles", self.neural_profiles),
            ("reused_combinations", self.reused_combinations),
        ):
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ContractViolation(f"cross_block {label} must be a positive integer")
        if not isinstance(self.df_floors, tuple) or not self.df_floors:
            raise ContractViolation("cross_block df_floors must be a nonempty tuple")
        if len(set(self.df_floors)) != len(self.df_floors):
            raise ContractViolation("cross_block df_floors must be distinct")
        if self.reused_combinations > self.combinations:
            raise ContractViolation("cross_block cannot reuse more combinations than it defines")

    @property
    def combinations(self) -> int:
        """Retained-value Cartesian product, i.e. 2 x 2 x 3 = 12 for the baseline."""
        return self.head_specs * self.neural_profiles * len(self.df_floors)

    @property
    def additional_combinations(self) -> int:
        """Combinations still to fit once the reused exact fits are counted."""
        return self.combinations - self.reused_combinations

    def to_dict(self) -> dict[str, object]:
        return {
            "head_specs": self.head_specs,
            "neural_profiles": self.neural_profiles,
            "df_floors": list(self.df_floors),
            "reused_combinations": self.reused_combinations,
            "combinations": self.combinations,
            "additional_combinations": self.additional_combinations,
        }


@dataclass(frozen=True, slots=True)
class Inheritance:
    """A cell that inherits its selected settings from another cell (spec I.3.4).

    The child keeps its own folds, targets, cumulative terms and dilation
    schedule; only the selected hyperparameters transfer, and the inherited
    configuration is refitted rather than reusing learned weights.
    """

    child: Cell
    source: Cell

    def __post_init__(self) -> None:
        if self.child == self.source:
            raise ContractViolation("a cell cannot inherit from itself")

    def to_dict(self) -> dict[str, object]:
        return {"child": self.child.cell_id, "source": self.source.cell_id}


@dataclass(frozen=True, slots=True)
class SearchPlan:
    """The immutable record every stage reads its budget from."""

    name: str
    active: bool
    cells: tuple[Cell, ...]
    rounds: tuple[Round, ...]
    finalists_per_cell: int | None
    inheritance_map: tuple[Inheritance, ...]
    cross_block: CrossBlock
    digest: str = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ContractViolation("search plan name must be a nonempty string")
        if not isinstance(self.active, bool):
            raise ContractViolation("search plan active flag must be a bool")
        if not self.cells:
            raise ContractViolation("search plan must declare at least one cell")
        if len(set(self.cells)) != len(self.cells):
            raise ContractViolation("search plan cells must be distinct")
        if self.cells != tuple(sorted(self.cells)):
            raise ContractViolation("search plan cells must be in canonical (sorted) order")
        if not self.rounds:
            raise ContractViolation("search plan must declare at least one round")
        previous_seeds: set[int] = set()
        previous_folds = 0
        for round_ in self.rounds:
            seeds = set(round_.seeds)
            if previous_seeds and not previous_seeds <= seeds:
                raise ContractViolation("plan rounds must nest: each round keeps every earlier seed")
            if round_.folds < previous_folds:
                raise ContractViolation("plan rounds must nest: later rounds cannot drop folds")
            previous_seeds = seeds
            previous_folds = round_.folds
        if self.finalists_per_cell is not None:
            if (
                isinstance(self.finalists_per_cell, bool)
                or not isinstance(self.finalists_per_cell, int)
                or self.finalists_per_cell < 1
            ):
                raise ContractViolation("finalists_per_cell must be a positive integer or None")
            if self.finalists_per_cell > self.rounds[0].configs:
                raise ContractViolation("finalists_per_cell cannot exceed the first round's configurations")
        tuned = set(self.cells)
        children: set[Cell] = set()
        for inheritance in self.inheritance_map:
            if inheritance.child in tuned:
                raise ContractViolation(f"{inheritance.child.cell_id} is tuned and cannot also inherit")
            if inheritance.source not in tuned:
                raise ContractViolation(f"{inheritance.source.cell_id} is not a tuned cell of this plan")
            if inheritance.child in children:
                raise ContractViolation(f"{inheritance.child.cell_id} inherits more than once")
            children.add(inheritance.child)
        object.__setattr__(self, "digest", self._compute_digest())

    def _payload(self) -> dict[str, object]:
        """Canonical, order-stable payload.  ``digest`` itself is excluded."""
        return {
            "schema": PLAN_SCHEMA,
            "name": self.name,
            "active": self.active,
            "cells": [[cell.horizon, cell.supervision] for cell in self.cells],
            "rounds": [[round_.folds, list(round_.seeds), round_.configs] for round_ in self.rounds],
            "finalists_per_cell": self.finalists_per_cell,
            "inheritance_map": [
                [
                    [item.child.horizon, item.child.supervision],
                    [item.source.horizon, item.source.supervision],
                ]
                for item in self.inheritance_map
            ],
            "cross_block": {
                "head_specs": self.cross_block.head_specs,
                "neural_profiles": self.cross_block.neural_profiles,
                "df_floors": list(self.cross_block.df_floors),
                "reused_combinations": self.cross_block.reused_combinations,
            },
        }

    def _compute_digest(self) -> str:
        encoded = json.dumps(
            self._payload(),
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=True,
            allow_nan=False,
        ).encode("utf-8")
        return hashlib.sha256(encoded).hexdigest()

    def to_dict(self) -> dict[str, object]:
        payload = self._payload()
        payload["digest"] = self.digest
        return payload

    def validate(self, extra_digests: Sequence[str] = ()) -> SearchPlan:
        """Refuse any record that is not an approved ladder.

        ``APPROVED_DIGESTS`` stays the v1 ladder. The only extra digest that
        counts is ``SearchPlan.v2_light().digest``, and only when the caller
        passes that exact digest. A caller-supplied hash of any other plan is
        ignored, so a plan cannot admit itself.
        """
        v2_digest = type(self).v2_light().digest
        admitted = tuple(digest for digest in extra_digests if digest == v2_digest)
        allowed = APPROVED_DIGESTS + admitted
        if self.digest not in allowed:
            raise ContractViolation(
                f"search plan {self.name!r} has digest {self.digest}, which is not one of the "
                f"approved records {allowed}"
            )
        return self

    def require_active(self) -> SearchPlan:
        """Validate, then refuse an inactive record.

        Activating a scenario is a prospective human decision recorded before
        comparative tuning outcomes exist (DU-007); no agent may flip
        the flag, so the guard is deliberately unconditional.
        """
        self.validate()
        if not self.active:
            raise ContractViolation(
                f"search plan {self.name!r} is inactive; activating a de-escalation scenario "
                "requires the human gate of DU-007"
            )
        return self

    @classmethod
    def baseline(cls) -> SearchPlan:
        """The approved record: one round, every configuration at full fidelity."""
        return cls(
            name="baseline",
            active=True,
            cells=all_cells(),
            rounds=(Round(folds=40, seeds=(0, 1, 2), configs=200),),
            finalists_per_cell=None,
            inheritance_map=(),
            cross_block=_FULL_CROSS_BLOCK,
        )

    @classmethod
    def v2_light(cls) -> SearchPlan:
        """Baseline shape under a distinct name, so the v2 plan digest differs."""
        base = cls.baseline()
        return cls(
            name="arm1-v2-light",
            active=True,
            cells=base.cells,
            rounds=base.rounds,
            finalists_per_cell=base.finalists_per_cell,
            inheritance_map=base.inheritance_map,
            cross_block=base.cross_block,
        )

    @classmethod
    def scenario_1(cls) -> SearchPlan:
        """Inactive: all eight cells on the three-round fidelity ladder."""
        return cls(
            name="scenario_1",
            active=False,
            cells=all_cells(),
            rounds=(
                Round(folds=10, seeds=(0,), configs=200),
                Round(folds=20, seeds=(0, 1), configs=100),
                Round(folds=40, seeds=(0, 1, 2), configs=48),
            ),
            finalists_per_cell=6,
            inheritance_map=(),
            cross_block=_FULL_CROSS_BLOCK,
        )

    @classmethod
    def scenario_2(cls) -> SearchPlan:
        """Inactive: the four h=3 and h=6 cells at full per-cell depth."""
        tuned = tuple(
            Cell(horizon=horizon, supervision=supervision)
            for horizon in (3, 6)
            for supervision in SUPERVISIONS
        )
        inheritance = tuple(
            Inheritance(
                child=Cell(horizon=child_horizon, supervision=supervision),
                source=Cell(horizon=source_horizon, supervision=supervision),
            )
            for child_horizon, source_horizon in ((1, 3), (12, 6))
            for supervision in SUPERVISIONS
        )
        return cls(
            name="scenario_2",
            active=False,
            cells=tuple(sorted(tuned)),
            rounds=(
                Round(folds=10, seeds=(0,), configs=100),
                Round(folds=20, seeds=(0, 1), configs=50),
                Round(folds=40, seeds=(0, 1, 2), configs=24),
            ),
            finalists_per_cell=6,
            inheritance_map=tuple(sorted(inheritance, key=lambda item: item.child)),
            cross_block=_FULL_CROSS_BLOCK,
        )


_FULL_CROSS_BLOCK: Final = CrossBlock(
    head_specs=2,
    neural_profiles=2,
    df_floors=(15, 20, 30),
    reused_combinations=2,
)


def all_cells() -> tuple[Cell, ...]:
    """The eight reference cells, in canonical order."""
    return tuple(
        sorted(
            Cell(horizon=horizon, supervision=supervision)
            for horizon in HORIZONS
            for supervision in SUPERVISIONS
        )
    )


def retained_count(plan: SearchPlan, previous: int, *, final_round: bool) -> int:
    """Configurations per cell that survive a round (spec I.3.2 / I.3.6.3).

    ``finalists_per_cell is None`` means no elimination, so the baseline's single
    round degenerates to evaluating everything once.  Otherwise intermediate
    rounds halve per cell and never drop below the fixed finalist count — that
    floor is what reserves slots for the df axis (spec I.3.5) — while the last
    round keeps exactly the finalists.  Nothing ever jumps to one candidate.
    """
    if isinstance(previous, bool) or not isinstance(previous, int) or previous < 1:
        raise ContractViolation("previous configuration count must be a positive integer")
    if plan.finalists_per_cell is None:
        return previous
    if final_round:
        return min(previous, plan.finalists_per_cell)
    halved = (previous + 1) // 2
    return min(previous, max(plan.finalists_per_cell, halved))


def round_fold_ids(round_: Round) -> tuple[int, ...]:
    """Preassigned, evenly spaced validation fold ids for one round.

    Derived from the round's own fold count, so 10 folds is every fourth
    validation fold, 20 is every second and 40 is all of them — nested by
    construction, and never chosen from outcomes (spec I.3.6.1).
    """
    step = FIRST_TEST_FOLD_ID // round_.folds
    ids = tuple(range(0, FIRST_TEST_FOLD_ID, step))
    if len(ids) != round_.folds:
        raise ContractViolation(
            f"round fold count {round_.folds} does not yield an evenly spaced subset"
        )
    return ids


def compute_fit_count(
    plan: SearchPlan,
    configs_per_cell: Mapping[Cell, int] | None = None,
) -> int:
    """Fits the plan's rounds require, computed from the record — never a literal.

    One fit is one configuration x one fold x one seed (spec B.5).  Each round
    contributes its configuration ceiling times its fold count times its seed
    count, matching the approved tables in spec I.3.3 and I.3.4.

    With ``configs_per_cell`` supplied the per-cell inventory drives the
    arithmetic and the recorded per-round ceiling is verified against it, which
    is what proves the numbers are data-driven rather than hardcoded.  Without
    it the recorded ceilings are used as they stand, which is what lets the CLI
    report the budget before the Stage 3a registry exists.
    """
    plan.validate()
    per_cell = _inventory(plan, configs_per_cell)
    total = 0
    last_index = len(plan.rounds) - 1
    for index, round_ in enumerate(plan.rounds):
        if per_cell is None:
            configs = round_.configs
        else:
            configs = sum(per_cell.values())
            if configs != round_.configs:
                raise ContractViolation(
                    f"plan {plan.name!r} records {round_.configs} configurations at "
                    f"{round_.folds} folds but the per-cell inventory totals {configs}"
                )
        total += configs * len(round_.seeds) * round_.folds
        if per_cell is not None:
            enters_final_round = index + 1 == last_index
            per_cell = {
                cell: retained_count(plan, count, final_round=enters_final_round)
                for cell, count in per_cell.items()
            }
    return total


def _inventory(
    plan: SearchPlan, configs_per_cell: Mapping[Cell, int] | None
) -> dict[Cell, int] | None:
    if configs_per_cell is None:
        return None
    missing = [cell.cell_id for cell in plan.cells if cell not in configs_per_cell]
    if missing:
        raise ContractViolation(f"configs_per_cell is missing tuned cells: {missing}")
    extra = [cell.cell_id for cell in configs_per_cell if cell not in set(plan.cells)]
    if extra:
        raise ContractViolation(f"configs_per_cell names cells this plan does not tune: {extra}")
    inventory: dict[Cell, int] = {}
    for cell in plan.cells:
        count = configs_per_cell[cell]
        if isinstance(count, bool) or not isinstance(count, int) or count < 1:
            raise ContractViolation(f"configs_per_cell[{cell.cell_id}] must be a positive integer")
        inventory[cell] = count
    return inventory


@dataclass(frozen=True, slots=True)
class Readiness:
    """Whether a plan record may execute, with every blocking reason stated.

    A missing prerequisite is reported, never downgraded to a fake result or an
    empty stand-in (build plan 4.1).
    """

    state: ReadinessState
    reasons: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if self.state not in ("ready", "blocked"):
            raise ContractViolation("readiness state must be 'ready' or 'blocked'")
        if self.state == "ready" and self.reasons:
            raise ContractViolation("a ready record cannot carry blocking reasons")
        if self.state == "blocked" and not self.reasons:
            raise ContractViolation("a blocked record must state at least one reason")

    def require(self) -> None:
        if self.state != "ready":
            raise ContractViolation("search plan is not ready: " + "; ".join(self.reasons))

    def to_dict(self) -> dict[str, object]:
        return {"state": self.state, "reasons": list(self.reasons)}


def plan_readiness(plan: SearchPlan) -> Readiness:
    """Report whether this record may be executed by the engine."""
    reasons: list[str] = []
    if plan.digest not in APPROVED_DIGESTS:
        reasons.append(f"digest {plan.digest} is not one of the approved records")
    if not plan.active:
        reasons.append("record is inactive; activation requires the human gate of DU-007")
    if reasons:
        return Readiness(state="blocked", reasons=tuple(reasons))
    return Readiness(state="ready")


def _month_period(value: object, label: str) -> pd.Period:
    if isinstance(value, pd.Period):
        return value.to_timestamp(how="start").to_period("M")
    if isinstance(value, (str, date, datetime, pd.Timestamp)):
        try:
            return pd.Timestamp(value).to_period("M")
        except (TypeError, ValueError, OverflowError) as error:
            raise ContractViolation(f"{label} must be a month-representable date") from error
    raise ContractViolation(f"{label} must be a month period, timestamp or 'YYYY-MM' string")


def ensure_validation_boundary(
    fold_ids: Iterable[int],
    *,
    label_endpoints: Iterable[object] = (),
) -> None:
    """Refuse test-period folds and post-validation label endpoints before use.

    This is the minimal access guard of Task 6a.1.1: fold ids must be validation
    folds (below ``FIRST_TEST_FOLD_ID``) and no label endpoint may fall after
    ``VALIDATION_LABEL_BOUND``.  Rejecting a future label before exposing it is
    the point — not computing it first and masking it later.
    """
    for fold_id in fold_ids:
        if isinstance(fold_id, bool) or not isinstance(fold_id, int):
            raise ContractViolation("fold ids must be integers")
        if fold_id < 0:
            raise ContractViolation(f"fold id {fold_id} is negative")
        if fold_id >= FIRST_TEST_FOLD_ID:
            raise ContractViolation(
                f"fold id {fold_id} is in the test period; tuning may not touch fold ids "
                f">= {FIRST_TEST_FOLD_ID}"
            )
    bound = _month_period(VALIDATION_LABEL_BOUND, "VALIDATION_LABEL_BOUND")
    for endpoint in label_endpoints:
        period = _month_period(endpoint, "label endpoint")
        if period > bound:
            raise ContractViolation(
                f"label endpoint {period} falls after the validation label bound {bound}"
            )


def scoring_membership(
    folds: Sequence[FoldWindow],
    horizon: int,
    *,
    label_bound: DateLike = VALIDATION_LABEL_BOUND,
) -> ValidationTrim:
    """The validation origins that may enter ``pooled_ensemble_mse`` at ``horizon``.

    PR-3.14's registered rule and nothing else: ``timing`` owns the arithmetic and
    this function only delegates to it and checks the answer against the geometry
    it was given.  The trim is a *whole-quarter* cut, so a horizon-1 fold whose
    last quarter is not scoreable in full contributes no origin at all rather than
    keeping the individual origins whose labels happen to fall inside the bound.
    That distinction is worth two origins at h = 1 (117 scored, not 119).

    Fold geometry is read, never altered.  The result is validated here because a
    caller downstream trusts it as the scoring membership: every scored position
    must be one of the supplied folds' validation forecast origins, every scored
    origin must be that grid month's end, and no scored fold may be a test fold.
    """
    windows = tuple(folds)
    try:
        membership = scoreable_validation_origins(windows, horizon, label_bound=label_bound)
    except TimingError as error:
        raise ContractViolation(str(error)) from error
    if membership.horizon != horizon:
        raise ContractViolation(
            f"scoring membership is at horizon {membership.horizon}, asked for {horizon}"
        )
    for fold_id in membership.fold_ids:
        if fold_id < 0 or fold_id >= FIRST_TEST_FOLD_ID:
            raise ContractViolation(
                f"fold id {fold_id} is in the test period; tuning may not score fold ids "
                f">= {FIRST_TEST_FOLD_ID}"
            )
    forecast_positions = {position for window in windows for position in window.test_positions}
    grid = windows[0].month_ends if windows else ()
    previous = -1
    for position, origin in zip(membership.positions, membership.origins, strict=True):
        if position <= previous:
            raise ContractViolation("scoring membership positions must be strictly increasing")
        previous = position
        if position not in forecast_positions:
            raise ContractViolation(
                f"scoring membership position {position} is not a validation forecast origin"
            )
        if grid[position] != origin:
            raise ContractViolation(
                f"scoring membership origin {origin} is not the grid month end at {position}"
            )
    return membership


def scoring_fold_masks(
    membership: ValidationTrim,
    folds: Sequence[FoldWindow],
) -> dict[int, tuple[bool, ...]]:
    """Per-fold boolean masks over each fold's test positions, from the membership.

    The keys are exactly ``membership.fold_ids``; a fold the trim leaves out has
    no key and is therefore never scored.  Each mask is aligned to that fold's
    ``test_positions`` order, which is the order a fold's result arrays carry, so
    a caller can intersect it with a runner's mask without re-deriving positions.
    """
    windows = tuple(folds)
    by_id = {window.fold_id: window for window in windows}
    owners: dict[int, int] = {}
    for window in windows:
        for position in window.test_positions:
            if position in owners:
                raise ContractViolation(
                    f"fold {window.fold_id} shares forecast position {position} with "
                    f"fold {owners[position]}"
                )
            owners[position] = window.fold_id
    masks: dict[int, list[bool]] = {}
    for scored_fold in membership.fold_ids:
        scored_window = by_id.get(scored_fold)
        if scored_window is None:
            raise ContractViolation(
                f"scoring membership names fold {scored_fold}, which the supplied geometry lacks"
            )
        masks[scored_fold] = [False] * len(scored_window.test_positions)
    for position in membership.positions:
        owner = owners.get(position)
        if owner is None or owner not in masks:
            raise ContractViolation(
                f"scoring membership position {position} belongs to no scored fold"
            )
        masks[owner][by_id[owner].test_positions.index(position)] = True
    return {fold_id: tuple(mask) for fold_id, mask in masks.items()}


#: Digests of the three approved records, pinned as literals so a silent edit to
#: a record's fields fails validation instead of quietly redefining the budget.
APPROVED_DIGESTS: tuple[str, ...] = (
    "dcea30990de94725990ede6f53f7158d7190caf77f7548c18ca038f226da6f81",
    "324c8b43f5bc2687b03c97fed48c7fe3d105d2320f7c5bf693a2050739275aa5",
    "08de3267eeaf6d6e6368e3f2d1b8407ecb5b01a6dfaa20de0bff2e5b6749ff27",
)
