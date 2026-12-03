"""v1.1 and v2.1 validation and test launchers. They wire the searches; they do not run them here.

v1.1 runs the existing ``ProviderStagedRunner`` → ``fit_one_fold`` path on the
composite ``C-<head>-<profile>-Gdd`` ids. v2.1 calls ``run_v2_validation`` at
floor 30, then crosses floors {15, 20} at the one Pass 2 winner. Both write a
sealed selection, a receipt, and a freeze through ``build_freeze`` when a
caller asks; this PR ships the functions and does not call them on real folds.
"""
from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Final

from ..experiment_contracts import ContractViolation
from ..model.run_specs import budget_hours
from ..model.walkforward import FitResult as WalkFit, FoldInputs, RunKey
from .freeze import load_frozen, require_frozen, require_test_graph_access
from .power_registry import (
    POWER_SCREEN,
    SCREEN_POLICY,
    V11Registry,
    cross_new_ids,
    floor_cross_ids,
    v11_baseline_id,
)
from .power_screen import (
    POWER_BH_Q_RELAXED,
    POWER_FAMILY_SIZE,
    PowerGraphRecord,
    feasibility_mde,
)
from .protocol import VALIDATION_SEEDS, Cell
from .providers import DataProvider
from .runner import ProviderStagedRunner
from .search import ResultRecord, _retain_baseline_plus_best
from .selection import Evaluation, select_min_mse
from .v2_launch import (
    V2_DEFAULT_WORKERS,
    V2Selection,
    evaluations_from_records,
    run_v2_validation,
)
from .v2_registry import V2Registry, decode_pass2_id, profile_from_pass2

__all__ = (
    "V11Selection",
    "V21Selection",
    "report_v11_budget",
    "report_v21_budget",
    "power_test_graph_manifest_row",
    "run_v11_validation",
    "run_v11_test",
    "run_v21_validation",
    "run_v21_test",
    "v21_union_winner",
)

_POWER_VARIANT_V1: Final[dict[str, object]] = {
    "network": "v1",
    "screen": POWER_SCREEN,
    "screen_policy": dict(SCREEN_POLICY),
}


@dataclass(frozen=True, slots=True)
class V11Selection:
    """Sealed-shape v1.1 selection: neural stage union the four new cross rows."""

    plan_digest: str
    registry_digest: str
    device: str
    neural_stage: Mapping[tuple[int, str], tuple[ResultRecord, ...]]
    cross_new: Mapping[tuple[int, str], tuple[ResultRecord, ...]]
    winners: Mapping[tuple[int, str], str]


@dataclass(frozen=True, slots=True)
class V21Selection:
    """v2.1 selection: Pass 1 lock, Pass 2 at floor 30, and the two-row floor cross."""

    v2: V2Selection
    floor_cross: Mapping[tuple[int, str], tuple[ResultRecord, ...]]
    winners: Mapping[tuple[int, str], str]


def report_v11_budget(*, seconds_per_fit: float, n_fits: int, workers: int = V2_DEFAULT_WORKERS) -> dict[str, float]:
    """Hours for ``n_fits`` at ``seconds_per_fit``. The launcher prints this before fitting."""
    return {"fits": float(n_fits), "hours": budget_hours(n_fits, seconds_per_fit), "workers": float(workers)}


def report_v21_budget(*, seconds_per_fit: float, workers: int = V2_DEFAULT_WORKERS) -> dict[str, float]:
    """Pass 1 + Pass 2 at floor 30, plus two floor-cross fits per cell after the winner is known."""
    from .v2_launch import report_pass1_budget

    pass1 = report_pass1_budget(seconds_per_fit=seconds_per_fit, workers=workers)
    return pass1


def power_test_graph_manifest_row(
    record: PowerGraphRecord, *, n_obs: int, mde: float,
) -> dict[str, object]:
    """One (h, fold, floor) row of the test-graph manifest the launcher writes before any OOS fit."""
    return {
        "horizon": int(record.horizon),
        "fold_id": int(record.fold_id),
        "floor": int(record.floor),
        "candidate_digest": record.candidate_digest,
        "raw_digest": record.raw_digest,
        "final_digest": record.final_digest,
        "n_relation_0": len(record.relation_0),
        "n_relation_1": len(record.relation_1),
        "fallback": bool(record.fallback),
        "n_obs": int(n_obs),
        "mde": float(mde),
        "mde_q_over_m": float(feasibility_mde(n_obs, alpha=POWER_BH_Q_RELAXED / POWER_FAMILY_SIZE)),
    }


def v21_union_winner(
    pass2: Sequence[Evaluation],
    floor_cross: Sequence[Evaluation],
) -> str:
    """Minimum complete row over Pass 2 at floor 30 union the two new floor rows. Pass 1 is not in this list."""
    return select_min_mse(tuple(pass2) + tuple(floor_cross))


def _sorted_records(records: Sequence[ResultRecord]) -> tuple[ResultRecord, ...]:
    return tuple(sorted(
        records,
        key=lambda item: (
            item.cell.horizon,
            item.cell.supervision,
            item.config_id,
            item.seed,
            item.folds,
        ),
    ))


def _dispatch_v11(
    runner: ProviderStagedRunner,
    jobs: Sequence[tuple[Cell, str, int, int]],
) -> list[ResultRecord]:
    return [runner.run(cell, config_id, seed, (fold_id,)) for cell, config_id, seed, fold_id in jobs]


def run_v11_validation(
    provider: DataProvider,
    registry: V11Registry,
    *,
    workers: int = 1,
    device: str = "cpu",
    plan_digest: str = "",
    registry_digest: str = "",
) -> V11Selection:
    """Neural stage at floor 30, retain baseline plus best other, then four new cross rows.

    ``workers`` is accepted for the same CUDA spawn seam as v2; this function runs
    serially through ``ProviderStagedRunner.run``. CUDA-only for a registered run
    is the caller's rule (DU-008). This function never writes a freeze.
    """
    del workers
    if device not in ("cpu", "cuda"):
        raise ContractViolation(f"device must be cpu or cuda, not {device!r}")
    runner = ProviderStagedRunner(provider=provider, device=device)
    neural_stage: dict[tuple[int, str], tuple[ResultRecord, ...]] = {}
    cross_new: dict[tuple[int, str], tuple[ResultRecord, ...]] = {}
    winners: dict[tuple[int, str], str] = {}

    for item in registry.cells:
        cell = item.cell
        key = (item.horizon, item.supervision)
        fold_ids = provider.fold_ids(item.horizon)
        jobs = [
            (cell, config_id, seed, fold_id)
            for config_id in item.neural_stage_ids
            for seed in VALIDATION_SEEDS
            for fold_id in fold_ids
        ]
        stage_records = tuple(_sorted_records(_dispatch_v11(runner, jobs)))
        neural_stage[key] = stage_records
        fold_windows = {fold.fold_id: fold for fold in runner.fold_windows(item.horizon)}
        stage_eval = evaluations_from_records(stage_records, fold_windows, cell)
        retained = _retain_baseline_plus_best(
            {row.candidate_id: row for row in stage_eval},
            v11_baseline_id(item.head),
            2,
        )
        new_ids = cross_new_ids(item.head, retained)
        new_jobs = [
            (cell, config_id, seed, fold_id)
            for config_id in new_ids
            for seed in VALIDATION_SEEDS
            for fold_id in fold_ids
        ]
        new_records = tuple(_sorted_records(_dispatch_v11(runner, new_jobs)))
        cross_new[key] = new_records
        new_eval = evaluations_from_records(new_records, fold_windows, cell)
        by_id = {row.candidate_id: row for row in stage_eval}
        by_id.update({row.candidate_id: row for row in new_eval})
        winners[key] = select_min_mse(tuple(by_id.values()))
    return V11Selection(
        plan_digest=plan_digest,
        registry_digest=registry_digest,
        device=device,
        neural_stage=neural_stage,
        cross_new=cross_new,
        winners=winners,
    )


def _power_test(
    freeze_path: str,
    expect_path: str,
    fold_ids: Mapping[int, Sequence[int]],
    inputs_for: Callable[[RunKey], FoldInputs],
    *,
    cases: Sequence[str],
    arms: Sequence[str],
    workers: int,
    device: str,
    v1_freeze_path: str | None,
    variant: Mapping[str, object],
) -> tuple[WalkFit, ...]:
    from .cli import expected_context
    from .oos import frozen_specs, run_frozen_matrix

    record = load_frozen(freeze_path)
    expected = expected_context(expect_path, variant=variant, v1_freeze_path=v1_freeze_path)
    require_frozen(record, expected)
    require_test_graph_access(record, expected)
    specs = frozen_specs(record, fold_ids, cases=cases, arms=arms)
    return run_frozen_matrix(
        specs, inputs_for, record, expected, workers=workers, device=device,
    )


def run_v11_test(
    freeze_path: str,
    expect_path: str,
    fold_ids: Mapping[int, Sequence[int]],
    inputs_for: Callable[[RunKey], FoldInputs],
    *,
    cases: Sequence[str],
    arms: Sequence[str] = ("arm1",),
    workers: int = V2_DEFAULT_WORKERS,
    device: str = "cuda",
    v1_freeze_path: str | None = None,
) -> tuple[WalkFit, ...]:
    """Load a v1.1 freeze, require it, and run ``run_frozen_matrix``. CUDA-only."""
    return _power_test(
        freeze_path, expect_path, fold_ids, inputs_for,
        cases=cases, arms=arms, workers=workers, device=device,
        v1_freeze_path=v1_freeze_path, variant=_POWER_VARIANT_V1,
    )


def run_v21_validation(
    provider: DataProvider,
    registry: V2Registry,
    *,
    workers: int = V2_DEFAULT_WORKERS,
    device: str = "cpu",
    plan_digest: str = "",
    registry_digest: str = "",
) -> V21Selection:
    """Pass 1 + Pass 2 at floor 30, then two new floor rows at the Pass 2 winner.

    Pass 1 is never in the final argmin. Floor-30 scores are reused, not refit.
    """
    v2 = run_v2_validation(
        provider, registry, workers=workers, device=device,
        plan_digest=plan_digest, registry_digest=registry_digest,
    )
    runner = ProviderStagedRunner(provider=provider, device=device)
    floor_cross: dict[tuple[int, str], tuple[ResultRecord, ...]] = {}
    winners: dict[tuple[int, str], str] = {}
    from .v2_launch import _dispatch, _head_spec

    for (horizon, case), winner_id in sorted(v2.winners.items()):
        cell = Cell(horizon=horizon, supervision=case)  # type: ignore[arg-type]
        head, _floor30 = _head_spec(registry, horizon, case)
        lock = v2.locks[horizon].by_depth
        g15, g20 = floor_cross_ids(winner_id)
        jobs: list[tuple[object, ...]] = []
        fold_ids = provider.fold_ids(horizon)
        for config_id in (g15, g20):
            _layers, _lags, _hidden, _dropout, lam, floor = decode_pass2_id(config_id)
            profile = profile_from_pass2(config_id, lock)
            neural = profile.neural_spec()
            for seed in VALIDATION_SEEDS:
                for fold_id in fold_ids:
                    jobs.append((
                        "fit", provider, device, cell, config_id, seed, fold_id,
                        head, neural, lam, floor,
                    ))
        collected = [result for result in _dispatch(jobs, workers=workers)]
        records = tuple(_sorted_records(collected))  # type: ignore[arg-type]
        floor_cross[(horizon, case)] = records
        fold_windows = {fold.fold_id: fold for fold in runner.fold_windows(horizon)}
        pass2_eval = evaluations_from_records(v2.pass2[(horizon, case)], fold_windows, cell)
        cross_eval = evaluations_from_records(records, fold_windows, cell)
        winners[(horizon, case)] = v21_union_winner(pass2_eval, cross_eval)
    return V21Selection(v2=v2, floor_cross=floor_cross, winners=winners)


def run_v21_test(
    freeze_path: str,
    expect_path: str,
    fold_ids: Mapping[int, Sequence[int]],
    inputs_for: Callable[[RunKey], FoldInputs],
    *,
    cases: Sequence[str],
    arms: Sequence[str] = ("arm1",),
    workers: int = V2_DEFAULT_WORKERS,
    device: str = "cuda",
    v1_freeze_path: str | None = None,
) -> tuple[WalkFit, ...]:
    """Load a v2.1 freeze, require it, and run ``run_frozen_matrix``. CUDA-only."""
    from .v2_registry import NETWORK_POLICY

    variant = {
        "network": "v2",
        "network_policy": dict(NETWORK_POLICY),
        "screen": POWER_SCREEN,
        "screen_policy": dict(SCREEN_POLICY),
    }
    return _power_test(
        freeze_path, expect_path, fold_ids, inputs_for,
        cases=cases, arms=arms, workers=workers, device=device,
        v1_freeze_path=v1_freeze_path, variant=variant,
    )


