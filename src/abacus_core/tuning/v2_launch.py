"""Arm 1 v2 validation and test launchers. They wire the search; they do not run it here.

The validation launcher builds the v2 registry and runs it through
``ProviderStagedRunner`` on CUDA with spawned workers (default 4). The test
launcher reads a v2 freeze through ``load_frozen`` / ``require_frozen`` /
``frozen_specs`` / ``run_frozen_matrix``. This PR ships both and does not call
either on real folds.
"""
from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
import hashlib
import json
import math
from typing import Final

import numpy as np

from ..experiment_contracts import ContractViolation
from ..model.fold_fit import V2_EPOCH_CHECKPOINTS, V2_MAX_EPOCHS, HeadSpec, NeuralSpec
from ..model.run_specs import budget_hours
from ..model.walkforward import FitResult as WalkFit, FoldInputs, RunKey
from ..timing import FoldWindow
from .protocol import VALIDATION_SEEDS, Cell
from .providers import DataProvider
from .runner import ProviderStagedRunner
from .search import ResultRecord
from .selection import Evaluation, pooled_ensemble_mse, select_min_mse
from .v2_registry import (
    V2_HELD_DROPOUT,
    V2_HELD_HIDDEN,
    V2_HELD_LAGS,
    V2Pass2Setting,
    V2Registry,
    decode_pass2_id,
    pass1_lock,
    profile_from_pass2,
)

__all__ = (
    "V2_DEFAULT_WORKERS",
    "V2HorizonLock",
    "V2Selection",
    "run_v2_validation",
    "run_v2_test",
    "report_pass1_budget",
    "selection_fingerprint",
)

V2_DEFAULT_WORKERS: Final = 4


@dataclass(frozen=True, slots=True)
class V2HorizonLock:
    """Pass 1 winners per depth at one horizon, chosen at λ = 0."""

    horizon: int
    by_depth: Mapping[int, tuple[float, float, int, str]]


@dataclass(frozen=True, slots=True)
class V2Selection:
    """The sealed-shape selection document the freeze writer consumes."""

    plan_digest: str
    registry_digest: str
    device: str
    pass1: Mapping[int, tuple[ResultRecord, ...]]
    locks: Mapping[int, V2HorizonLock]
    pass2: Mapping[tuple[int, str], tuple[ResultRecord, ...]]
    winners: Mapping[tuple[int, str], str]


def report_pass1_budget(*, seconds_per_fit: float, workers: int = V2_DEFAULT_WORKERS) -> dict[str, float]:
    """Pass 1 is 96 settings × 40 folds × 3 seeds = 11,520 fits at 200 epochs."""
    n_fits = 96 * 40 * 3
    hours = budget_hours(n_fits, seconds_per_fit)
    return {"fits": float(n_fits), "hours": hours, "workers": float(workers)}


def _cpi_cell(horizon: int) -> Cell:
    return Cell(horizon=horizon, supervision="cpi_only")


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


def selection_fingerprint(selection: V2Selection) -> str:
    """Canonical hash of the scored records, independent of worker count."""
    payload: list[object] = []
    for horizon, rows in sorted(selection.pass1.items()):
        for record in _sorted_records(rows):
            payload.append([
                "pass1", horizon, record.config_id, record.seed, list(record.folds),
                record.complete, record.predictions.tobytes().hex(),
            ])
    for (horizon, case), rows in sorted(selection.pass2.items()):
        for record in _sorted_records(rows):
            payload.append([
                "pass2", horizon, case, record.config_id, record.seed, list(record.folds),
                record.complete, record.predictions.tobytes().hex(),
            ])
    for horizon, lock in sorted(selection.locks.items()):
        payload.append([
            "lock", horizon,
            [[depth, list(values)] for depth, values in sorted(lock.by_depth.items())],
        ])
    payload.append(["winners", [[list(key), value] for key, value in sorted(selection.winners.items())]])
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def _records_to_evaluations(
    records: Sequence[ResultRecord],
    fold_windows: Mapping[int, FoldWindow],
    cell: Cell,
) -> tuple[Evaluation, ...]:
    del fold_windows, cell
    by_id: dict[str, list[ResultRecord]] = {}
    for record in records:
        by_id.setdefault(record.config_id, []).append(record)
    out: list[Evaluation] = []
    for config_id, group in by_id.items():
        seeds = {item.seed for item in group}
        complete = all(item.complete for item in group) and seeds == set(VALIDATION_SEEDS)
        if not complete:
            out.append(Evaluation(candidate_id=config_id, loss=float("inf"), complete=False))
            continue
        ordered = sorted(group, key=lambda item: (item.seed, item.folds))
        by_seed: dict[int, list[ResultRecord]] = {}
        for item in ordered:
            by_seed.setdefault(item.seed, []).append(item)
        reference = by_seed[VALIDATION_SEEDS[0]]
        labels = np.concatenate([item.labels for item in reference])
        mask = np.concatenate([item.mask for item in reference])
        predictions = {
            seed: np.concatenate([item.predictions for item in rows])
            for seed, rows in by_seed.items()
        }
        loss = pooled_ensemble_mse(predictions, labels, mask)
        out.append(Evaluation(candidate_id=config_id, loss=loss, complete=True))
    return tuple(out)


def _head_spec(registry: V2Registry, horizon: int, case: str) -> tuple[HeadSpec, int]:
    head, floor = registry.cell_settings[(horizon, case)]
    return HeadSpec(head.short_lag_count, head.volatility_window), floor


def _pass1_neural(
    *, layers: int, learning_rate: float, weight_decay: float, epochs: int = V2_MAX_EPOCHS,
) -> NeuralSpec:
    return NeuralSpec(
        learning_rate, V2_HELD_HIDDEN, V2_HELD_DROPOUT, epochs,
        network="v2", lags=V2_HELD_LAGS, weight_decay=weight_decay, rgat_layers=layers,
    )


def _is_held_pass2(row: V2Pass2Setting) -> bool:
    return (
        row.lags == V2_HELD_LAGS
        and row.hidden == V2_HELD_HIDDEN
        and row.dropout == V2_HELD_DROPOUT
    )


def _reuse_pass1(
    *,
    pass1: Sequence[ResultRecord],
    winner_id: str,
    cell: Cell,
    config_id: str,
) -> tuple[ResultRecord, ...]:
    reused: list[ResultRecord] = []
    for record in pass1:
        if record.config_id != winner_id:
            continue
        reused.append(
            ResultRecord(
                cell=cell,
                config_id=config_id,
                seed=record.seed,
                folds=record.folds,
                predictions=record.predictions.copy(),
                labels=record.labels.copy(),
                mask=record.mask.copy(),
                complete=record.complete,
            )
        )
    return tuple(reused)


def _run_v2_job(job: tuple[object, ...]) -> object:
    """Top-level spawn target: one Pass 1 checkpoint fit or one Pass 2 fit."""
    kind = job[0]
    provider, device = job[1], job[2]
    runner = ProviderStagedRunner(provider=provider, device=device)  # type: ignore[arg-type]
    if kind == "checkpoints":
        _, _, _, cell, base_id, seed, fold_id, head, neural, lam, floor, checkpoints = job
        return runner.run_checkpoints(
            cell, base_id, seed, (fold_id,),  # type: ignore[arg-type]
            head=head, neural=neural, lam=lam, floor=floor,  # type: ignore[arg-type]
            checkpoints=checkpoints,  # type: ignore[arg-type]
        )
    _, _, _, cell, config_id, seed, fold_id, head, neural, lam, floor = job
    return runner.run_spec(
        cell, config_id, seed, (fold_id,),  # type: ignore[arg-type]
        head=head, neural=neural, lam=lam, floor=floor,  # type: ignore[arg-type]
    )


def _dispatch(jobs: Sequence[tuple[object, ...]], *, workers: int) -> list[object]:
    if workers == 1:
        return [_run_v2_job(job) for job in jobs]
    from ..model.walkforward import _map_spawned

    return list(_map_spawned(_run_v2_job, list(jobs), workers))


def run_v2_validation(
    provider: DataProvider,
    registry: V2Registry,
    *,
    workers: int = V2_DEFAULT_WORKERS,
    device: str = "cpu",
    plan_digest: str = "",
    registry_digest: str = "",
    pass1_epochs: int = V2_MAX_EPOCHS,
    checkpoints: tuple[int, ...] = V2_EPOCH_CHECKPOINTS,
) -> V2Selection:
    """Run Pass 1 then Pass 2 on ``provider``. Serial when ``workers=1``.

    CUDA workers are spawned (D-083). Tests use ``workers=1`` on CPU. This
    function never writes a freeze file. Pass 2 jobs for a horizon are queued
    only after that horizon's Pass 1 lock exists.
    """
    if type(workers) is not int or workers < 1:
        raise ContractViolation("workers must be a positive integer")
    runner = ProviderStagedRunner(provider=provider, device=device)
    pass1_records: dict[int, list[ResultRecord]] = {}
    locks: dict[int, V2HorizonLock] = {}

    for horizon, rows in sorted(registry.pass1_by_horizon.items()):
        cell = _cpi_cell(horizon)
        head, floor = _head_spec(registry, horizon, "cpi_only")
        fold_ids = provider.fold_ids(horizon)
        jobs: list[tuple[object, ...]] = []
        seen_bases: set[str] = set()
        for pass1_row in rows:
            if pass1_row.base_id in seen_bases:
                continue
            seen_bases.add(pass1_row.base_id)
            neural = _pass1_neural(
                layers=pass1_row.rgat_layers,
                learning_rate=pass1_row.learning_rate,
                weight_decay=pass1_row.weight_decay,
                epochs=pass1_epochs,
            )
            for seed in VALIDATION_SEEDS:
                for fold_id in fold_ids:
                    jobs.append((
                        "checkpoints", provider, device, cell, pass1_row.base_id, seed, fold_id,
                        head, neural, 0.0, floor, checkpoints,
                    ))
        collected: list[ResultRecord] = []
        for result in _dispatch(jobs, workers=workers):
            collected.extend(result)  # type: ignore[arg-type]
        collected_sorted = list(_sorted_records(collected))
        pass1_records[horizon] = collected_sorted
        fold_windows = {fold.fold_id: fold for fold in runner.fold_windows(horizon)}
        evaluations = _records_to_evaluations(collected_sorted, fold_windows, cell)
        by_depth = pass1_lock(evaluations)
        if not by_depth:
            raise ContractViolation(f"horizon {horizon} has no complete Pass 1 depth")
        locks[horizon] = V2HorizonLock(horizon=horizon, by_depth=by_depth)

    pass2_records: dict[tuple[int, str], list[ResultRecord]] = {}
    winners: dict[tuple[int, str], str] = {}
    for (horizon, case), settings in sorted(registry.pass2_by_cell.items()):
        if horizon not in locks:
            raise ContractViolation(f"Pass 2 for horizon {horizon} queued before its Pass 1 lock")
        cell = Cell(horizon=horizon, supervision=case)  # type: ignore[arg-type]
        head, floor = _head_spec(registry, horizon, case)
        fold_ids = provider.fold_ids(horizon)
        horizon_lock = locks[horizon]
        jobs = []
        held: list[ResultRecord] = []
        for pass2_row in settings:
            if pass2_row.rgat_layers not in horizon_lock.by_depth:
                continue
            _lr, _wd, _epochs, winner_id = horizon_lock.by_depth[pass2_row.rgat_layers]
            if case == "cpi_only" and _is_held_pass2(pass2_row):
                held.extend(_reuse_pass1(
                    pass1=pass1_records[horizon],
                    winner_id=winner_id,
                    cell=cell,
                    config_id=pass2_row.candidate_id,
                ))
                continue
            profile = profile_from_pass2(pass2_row.candidate_id, horizon_lock.by_depth)
            neural = profile.neural_spec()
            for seed in VALIDATION_SEEDS:
                for fold_id in fold_ids:
                    jobs.append((
                        "fit", provider, device, cell, pass2_row.candidate_id, seed, fold_id,
                        head, neural, pass2_row.lam, floor,
                    ))
        collected = list(held)
        for result in _dispatch(jobs, workers=workers):
            collected.append(result)  # type: ignore[arg-type]
        collected_sorted = list(_sorted_records(collected))
        pass2_records[(horizon, case)] = collected_sorted
        fold_windows = {fold.fold_id: fold for fold in runner.fold_windows(horizon)}
        evaluations = _records_to_evaluations(collected_sorted, fold_windows, cell)
        winners[(horizon, case)] = select_min_mse(evaluations)

    return V2Selection(
        plan_digest=plan_digest,
        registry_digest=registry_digest,
        device=device,
        pass1={horizon: tuple(rows) for horizon, rows in pass1_records.items()},
        locks=locks,
        pass2={key: tuple(rows) for key, rows in pass2_records.items()},
        winners=winners,
    )


def run_v2_test(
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
    """Load a v2 freeze, require it, and run ``run_frozen_matrix``. CUDA-only."""
    from .cli import expected_context
    from .freeze import load_frozen, require_frozen
    from .oos import frozen_specs, run_frozen_matrix
    from .v2_registry import NETWORK_POLICY

    record = load_frozen(freeze_path)
    expected = expected_context(
        expect_path,
        variant={"network": "v2", "network_policy": dict(NETWORK_POLICY)},
        v1_freeze_path=v1_freeze_path,
    )
    require_frozen(record, expected)
    specs = frozen_specs(record, fold_ids, cases=cases, arms=arms)
    return run_frozen_matrix(
        specs, inputs_for, record, expected, workers=workers, device=device,
    )


def _trace_rows(evaluations: Sequence[Evaluation]) -> list[dict[str, object]]:
    return [
        {
            "candidate_id": item.candidate_id,
            "loss": None if not math.isfinite(item.loss) else float(item.loss),
            "complete": item.complete,
            "eligible": item.complete,
        }
        for item in evaluations
    ]


def evaluations_from_records(
    records: Sequence[ResultRecord],
    fold_windows: Mapping[int, FoldWindow],
    cell: Cell,
) -> tuple[Evaluation, ...]:
    """Public helper for freeze-build tests that already have scored records."""
    return _records_to_evaluations(records, fold_windows, cell)


def decode_winner_lambda(candidate_id: str) -> float:
    return decode_pass2_id(candidate_id)[4]
