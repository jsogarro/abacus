"""Arm 1 v2 validation and test launchers.

The validation launcher builds the v2 registry and runs it through
``ProviderStagedRunner`` on CUDA with spawned workers (default 4). It times
one fit per depth, writes the sealed selection and its receipt, then
``build_freeze`` / ``write_freeze``. ``python -m abacus_core.tuning
run-v2-validation`` is the headless call. The test launcher reads that freeze
through ``load_frozen`` / ``require_frozen`` / ``require_test_graph_access`` /
``frozen_specs`` / ``run_frozen_matrix``. The notebook's 6a.EXE cell calls it
when ``ABACUS_6A_NETWORK=v2``: the validation bundle has no test folds, and
Arm 4 and Arm 5 graphs are built in that cell. Importing this module fits nothing.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import time
from collections.abc import Callable, Generator, Iterable, Mapping, Sequence
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Final, cast

import pandas as pd

from ..experiment_contracts import ContractViolation, ExperimentRun
from ..model.fold_fit import V2_EPOCH_CHECKPOINTS, V2_MAX_EPOCHS, HeadSpec, NeuralSpec
from ..model.run_specs import budget_hours
from ..model.walkforward import EnsembleForecast, FoldInputs, RunKey
from ..model.walkforward import FitResult as WalkFit
from ..timing import FoldWindow
from .job_records import JobRecordStore, _utc_now, device_class_string, job_key
from .protocol import (
    VALIDATION_FOLD_IDS,
    VALIDATION_SEEDS,
    Cell,
    all_cells,
    scoring_fold_masks,
    scoring_membership,
)
from .providers import DataProvider, canonical_provider
from .runner import ProviderStagedRunner
from .search import LabelReference, ResultRecord, _evaluate
from .selection import Evaluation, select_min_mse

if TYPE_CHECKING:
    import numpy as np
    from numpy.typing import NDArray

    from ..model.run_specs import RunSpec
    from .bundle import LoadedBundle
    from .freeze import ExpectedContext, FreezeRecord

from .v2_registry import (
    V2_HELD_DROPOUT,
    V2_HELD_HIDDEN,
    V2_HELD_LAGS,
    V2Pass2Setting,
    V2Registry,
    build_v2_registry,
    decode_pass1_id,
    decode_pass2_id,
    pass1_base_id,
    pass1_lock,
    pass2_id,
    profile_from_pass2,
    v2_registry_digest,
    v2_search_plan,
)

__all__ = (
    "V2_DEFAULT_WORKERS",
    "V2_PASS1_FITS",
    "V2_PASS2_NEW_SETTINGS",
    "V2HorizonLock",
    "V2Selection",
    "authorize_v2_test",
    "report_pass1_budget",
    "report_pass2_budget",
    "run_v2_sentinel",
    "run_v2_test",
    "run_v2_validation",
    "selection_fingerprint",
    "sentinel_jobs",
    "write_v2_panels",
    "write_v2_selection",
)

#: 96 settings × 40 folds × 3 seeds, each trained to 200 epochs.
V2_PASS1_FITS: Final = 96 * 40 * 3
#: 576 Pass 2 rows minus the 8 held CPI rows that reuse a Pass 1 checkpoint.
V2_PASS2_NEW_SETTINGS: Final = 568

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
    pass1_evaluations: Mapping[int, tuple[Evaluation, ...]]
    locks: Mapping[int, V2HorizonLock]
    pass2: Mapping[tuple[int, str], tuple[ResultRecord, ...]]
    pass2_evaluations: Mapping[tuple[int, str], tuple[Evaluation, ...]]
    winners: Mapping[tuple[int, str], str]
    development_run: bool = False


def _seconds(seconds_per_fit: float | None) -> float | None:
    if seconds_per_fit is None:
        return None
    if type(seconds_per_fit) is not float or not math.isfinite(seconds_per_fit) or seconds_per_fit < 0:
        raise ContractViolation("seconds_per_fit must be a nonnegative finite float")
    return seconds_per_fit


def _workers(workers: int) -> int:
    if type(workers) is not int or workers < 1:
        raise ContractViolation("workers must be a positive integer")
    return workers


def report_pass1_budget(
    *,
    seconds_per_fit: float | None = None,
    workers: int = V2_DEFAULT_WORKERS,
    n_fits: int = V2_PASS1_FITS,
    epochs: int = V2_MAX_EPOCHS,
) -> dict[str, float | None]:
    """Pass 1 fit count and wall-clock hours.

    The default count is 96 settings × 40 folds × 3 seeds = 11,520 fits at 200
    epochs. ``seconds_per_fit`` is one fit of ``epochs`` epochs, from a pilot of
    one fit per depth; hours divide by ``workers``. Hours are omitted when no
    pilot time is supplied.
    """
    _workers(workers)
    measured = _seconds(seconds_per_fit)
    if type(n_fits) is not int or n_fits < 1 or type(epochs) is not int or epochs < 1:
        raise ContractViolation("n_fits and epochs must be positive integers")
    hours = None if measured is None else budget_hours(n_fits, measured) / workers
    return {"fits": float(n_fits), "epochs": float(epochs), "hours": hours, "workers": float(workers)}


def report_pass2_budget(
    registry: V2Registry,
    locks: Mapping[int, V2HorizonLock],
    fold_ids: Mapping[int, Sequence[int]],
    *,
    seconds_per_fit: float | None = None,
    workers: int = V2_DEFAULT_WORKERS,
    epoch_basis: int = V2_MAX_EPOCHS,
) -> dict[str, float | None]:
    """Pass 2 fit count after the Pass 1 lock, excluding reused checkpoints.

    On the production registry with 40 folds and both depths locked at 200
    epochs this is 568 settings × 120 fits. ``seconds_per_fit`` is one fit of
    ``epoch_basis`` epochs; a shorter locked count scales the hours. Refuses
    an empty lock.
    """
    _workers(workers)
    measured = _seconds(seconds_per_fit)
    if type(epoch_basis) is not int or epoch_basis < 1:
        raise ContractViolation("epoch_basis must be a positive integer")
    if not locks:
        raise ContractViolation("Pass 2 budget is reported only after a Pass 1 lock exists")
    fits = 0
    settings_new = 0
    weighted = 0.0
    for (horizon, case), settings in sorted(registry.pass2_by_cell.items()):
        try:
            lock = locks[horizon]
        except KeyError as exc:
            raise ContractViolation(
                f"Pass 2 for horizon {horizon} queued before its Pass 1 lock"
            ) from exc
        per_setting = len(VALIDATION_SEEDS) * len(tuple(fold_ids[horizon]))
        for row in settings:
            triple = lock.by_depth.get(row.rgat_layers)
            if triple is None:
                continue
            if case == "cpi_only" and _is_held_pass2(row):
                continue
            settings_new += 1
            fits += per_setting
            weighted += per_setting * (triple[2] / epoch_basis)
    hours = None if measured is None else measured * weighted / 3600.0 / workers
    return {
        "fits": float(fits),
        "settings": float(settings_new),
        "hours": hours,
        "workers": float(workers),
    }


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
    label_reference: LabelReference | None = None,
) -> tuple[Evaluation, ...]:
    windows = tuple(fold_windows.values())
    membership = scoring_fold_masks(scoring_membership(windows, cell.horizon), windows)
    labels_shared = {} if label_reference is None else label_reference
    expected_pairs = {(seed, fold_id) for seed in VALIDATION_SEEDS for fold_id in fold_windows}
    by_id: dict[str, list[ResultRecord]] = {}
    for record in records:
        if record.cell != cell or len(record.folds) != 1:
            raise ContractViolation("v2 result record disagrees with the requested cell or fold geometry")
        by_id.setdefault(record.config_id, []).append(record)
    out: list[Evaluation] = []
    for config_id, group in by_id.items():
        ordered = sorted(group, key=lambda item: (item.seed, item.folds))
        pairs = [(item.seed, item.folds[0]) for item in ordered]
        complete = (
            all(item.complete for item in ordered)
            and len(pairs) == len(expected_pairs)
            and set(pairs) == expected_pairs
        )
        out.append(_evaluate(
            ordered, config_id, VALIDATION_SEEDS, complete,
            membership=membership, horizon=cell.horizon, label_reference=labels_shared,
        ))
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


class _SharedProviderPlaceholder:
    """Slot-1 marker in a spawned v2 job: the worker reads the provider from its shared state."""


_SHARED_PROVIDER: Final = _SharedProviderPlaceholder()


def _resolve_provider(provider: object) -> object:
    if isinstance(provider, _SharedProviderPlaceholder):
        from ..model.walkforward import _spawned_shared

        return _spawned_shared()
    return provider


def _shared_provider_payload(
    jobs: Sequence[tuple[object, ...]],
) -> tuple[list[tuple[object, ...]], object | None]:
    shared_provider = (
        jobs[0][1]
        if jobs
        and jobs[0][1] is not None
        and not isinstance(jobs[0][1], _SharedProviderPlaceholder)
        and all(job[1] is jobs[0][1] for job in jobs)
        else None
    )
    if shared_provider is None:
        return list(jobs), None
    payload_jobs: list[tuple[object, ...]] = [
        (job[0], _SHARED_PROVIDER, *job[2:]) for job in jobs
    ]
    return payload_jobs, shared_provider


def _run_v2_job(job: tuple[object, ...]) -> object:
    """Top-level spawn target: one Pass 1 checkpoint fit or one Pass 2 fit."""
    kind = job[0]
    provider, device = _resolve_provider(job[1]), job[2]
    if kind == "pilot":
        return _pilot_seconds(
            cast(DataProvider, provider),
            cast(V2Registry, job[3]),
            device=cast(str, device),
            pass1_epochs=cast(int, job[4]),
        )
    runner = ProviderStagedRunner(provider=cast(DataProvider, provider), device=cast(str, device))
    if kind == "checkpoints":
        _, _, _, cell, base_id, seed, fold_id, head, neural, lam, floor, checkpoints = job
        return runner.run_checkpoints(
            cast(Cell, cell),
            cast(str, base_id),
            cast(int, seed),
            (cast(int, fold_id),),
            head=cast(HeadSpec, head),
            neural=cast(NeuralSpec, neural),
            lam=cast(float, lam),
            floor=cast(int, floor),
            checkpoints=cast(tuple[int, ...], checkpoints),
        )
    _, _, _, cell, config_id, seed, fold_id, head, neural, lam, floor = job
    return runner.run_spec(
        cast(Cell, cell),
        cast(str, config_id),
        cast(int, seed),
        (cast(int, fold_id),),
        head=cast(HeadSpec, head),
        neural=cast(NeuralSpec, neural),
        lam=cast(float, lam),
        floor=cast(int, floor),
    )


def _run_v2_job_with_losses(job: tuple[object, ...]) -> tuple[object, NDArray[np.float64]]:
    """Top-level spawn target returning ``(result, train_loss)`` for durable job records."""
    kind = job[0]
    provider, device = _resolve_provider(job[1]), job[2]
    runner = ProviderStagedRunner(provider=cast(DataProvider, provider), device=cast(str, device))
    if kind == "checkpoints":
        _, _, _, cell, base_id, seed, fold_id, head, neural, lam, floor, checkpoints = job
        return runner.run_checkpoints(
            cast(Cell, cell),
            cast(str, base_id),
            cast(int, seed),
            (cast(int, fold_id),),
            head=cast(HeadSpec, head),
            neural=cast(NeuralSpec, neural),
            lam=cast(float, lam),
            floor=cast(int, floor),
            checkpoints=cast(tuple[int, ...], checkpoints),
            with_losses=True,
        )
    if kind == "fit":
        _, _, _, cell, config_id, seed, fold_id, head, neural, lam, floor = job
        return runner.run_spec(
            cast(Cell, cell),
            cast(str, config_id),
            cast(int, seed),
            (cast(int, fold_id),),
            head=cast(HeadSpec, head),
            neural=cast(NeuralSpec, neural),
            lam=cast(float, lam),
            floor=cast(int, floor),
            with_losses=True,
        )
    raise ContractViolation(f"unsupported recorded v2 job kind {kind!r}")


def _pilot_seconds(
    provider: DataProvider,
    registry: V2Registry,
    *,
    device: str,
    pass1_epochs: int,
) -> float:
    """Mean wall-clock seconds of one ``pass1_epochs`` fit at each Pass 1 depth.

    The fits are discarded. They exist so the budget can be reported before the
    search. ``fit_one_fold`` reseeds each fit, so the discarded fits do not
    change the draws of the search that follows.
    """
    if type(pass1_epochs) is not int or pass1_epochs < 1:
        raise ContractViolation("pass1_epochs must be a positive integer")
    runner = ProviderStagedRunner(provider=provider, device=device)
    seen: set[int] = set()
    samples: list[float] = []
    for horizon, rows in sorted(registry.pass1_by_horizon.items()):
        fold_ids = tuple(provider.fold_ids(horizon))
        if not fold_ids:
            continue
        head, floor = _head_spec(registry, horizon, "cpi_only")
        cell = _cpi_cell(horizon)
        for row in rows:
            if row.rgat_layers in seen:
                continue
            seen.add(row.rgat_layers)
            neural = _pass1_neural(
                layers=row.rgat_layers,
                learning_rate=row.learning_rate,
                weight_decay=row.weight_decay,
                epochs=pass1_epochs,
            )
            started = time.perf_counter()
            runner.run_checkpoints(
                cell, row.base_id, VALIDATION_SEEDS[0], (fold_ids[0],),
                head=head, neural=neural, lam=0.0, floor=floor,
                checkpoints=(pass1_epochs,),
            )
            samples.append(time.perf_counter() - started)
    if not samples:
        raise ContractViolation("the pilot needs one Pass 1 row")
    return sum(samples) / len(samples)


_PROGRESS_STRIDE: Final = 500


def _report_fit_progress(label: str, done: int, total: int) -> None:
    """Print the first finished fit, every 500th, and the last.

    A validation search can run for about 20 hours and otherwise prints only
    its budget. These lines name the cell and how far through its fits the run
    is. ``flush`` so ``docker logs`` shows them as they happen.
    """
    if done < 1 or total < 1:
        return
    if done == 1 or done == total or done % _PROGRESS_STRIDE == 0:
        print(f"{label}: {done}/{total} fits", flush=True)


def _collect_with_progress(
    results: Iterable[object],
    *,
    label: str | None,
    total: int,
) -> list[object]:
    collected: list[object] = []
    for result in results:
        collected.append(result)
        if label is not None:
            _report_fit_progress(label, len(collected), total)
    return collected


def _run_v2_job_recorded(
    job: tuple[object, ...],
) -> tuple[object, NDArray[np.float64], int | None, str | None, int, str | None, bool]:
    """Top-level spawn target returning ``(result, train_loss, gpu_index, gpu_uuid, worker_pid, mps_pipe, mps_pipe_live)``."""
    from ..model.walkforward import _worker_gpu_metadata, _worker_mps_metadata

    result, train_loss = _run_v2_job_with_losses(job)
    gpu_index, gpu_uuid = _worker_gpu_metadata(str(job[2]))
    mps_pipe, mps_pipe_live = _worker_mps_metadata()
    return result, train_loss, gpu_index, gpu_uuid, os.getpid(), mps_pipe, mps_pipe_live


def _collect_recorded(  # noqa: PLR0913  # keyword-only recording and progress state
    results: list[object],
    pending_indices: Sequence[int],
    pending_meta: Sequence[tuple[str, dict[str, object]]],
    outcomes: Generator[
        tuple[object, NDArray[np.float64]]
        | tuple[object, NDArray[np.float64], int | None, str | None, int, str | None, bool],
        None,
        None,
    ],
    *,
    record_store: JobRecordStore,
    progress: str | None,
    label: str,
    done: int,
    total: int,
) -> int:
    with closing(outcomes):
        for idx, (key, identity), outcome in zip(
            pending_indices, pending_meta, outcomes, strict=True,
        ):
            if len(outcome) == 7:
                job_result, train_loss, gpu_index, gpu_uuid, worker_pid, mps_pipe, mps_pipe_live = outcome
            else:
                job_result, train_loss = outcome
                gpu_index, gpu_uuid, worker_pid, mps_pipe, mps_pipe_live = None, None, None, None, False
            record_store.save(
                key,
                identity,
                job_result,
                train_loss,
                gpu_index=gpu_index,
                gpu_uuid=gpu_uuid,
                worker_pid=worker_pid,
                mps_pipe=mps_pipe,
                mps_pipe_live=mps_pipe_live,
            )
            results[idx] = job_result
            done += 1
            if progress is not None:
                _report_fit_progress(progress, done, total)
            record_store.heartbeat.job_done(cell=label, done=done, total=total)
    return done


def _dispatch(
    jobs: Sequence[tuple[object, ...]],
    *,
    workers: int,
    progress: str | None = None,
    record_store: JobRecordStore | None = None,
) -> list[object]:
    from ..model.device import cuda_determinism
    from ..model.walkforward import _map_spawned

    if record_store is None or (jobs and all(job[0] == "pilot" for job in jobs)):
        if progress is not None:
            print(f"{progress}: starting {len(jobs)} fits", flush=True)  # noqa: T201  # launcher progress output
        if workers == 1 and all(job[2] == "cpu" for job in jobs):
            return _collect_with_progress(
                (_run_v2_job(job) for job in jobs), label=progress, total=len(jobs),
            )
        device = "cuda" if any(job[2] == "cuda" for job in jobs) else "cpu"
        payload_jobs, shared_provider = _shared_provider_payload(jobs)
        with cuda_determinism(device):
            mapped = (
                _map_spawned(_run_v2_job, payload_jobs, workers, shared=shared_provider)
                if shared_provider is not None
                else _map_spawned(_run_v2_job, payload_jobs, workers)
            )
            return _collect_with_progress(mapped, label=progress, total=len(jobs))

    total = len(jobs)
    label = progress or ""
    results: list[object] = [None] * total
    pending_indices: list[int] = []
    pending_jobs: list[tuple[object, ...]] = []
    pending_meta: list[tuple[str, dict[str, object]]] = []
    cached_count = 0

    for idx, job in enumerate(jobs):
        identity = record_store.identity_for(job)
        key = job_key(identity)
        loaded = record_store.load_or_prune(key, identity)
        if loaded is not None:
            results[idx] = loaded.result
            cached_count += 1
        else:
            pending_indices.append(idx)
            pending_jobs.append(job)
            pending_meta.append((key, identity))

    if progress is not None:
        if cached_count:
            print(  # noqa: T201  # launcher progress output
                f"{progress}: starting {len(pending_jobs)} fits ({cached_count}/{total} resumed)",
                flush=True,
            )
        else:
            print(f"{progress}: starting {total} fits", flush=True)  # noqa: T201  # launcher progress output

    record_store.heartbeat.cell_start(cell=label, done=cached_count, total=total)
    done = cached_count

    if pending_jobs:
        if workers == 1 and all(job[2] == "cpu" for job in pending_jobs):
            done = _collect_recorded(
                results,
                pending_indices,
                pending_meta,
                (_run_v2_job_recorded(job) for job in pending_jobs),
                record_store=record_store,
                progress=progress,
                label=label,
                done=done,
                total=total,
            )
        else:
            device = "cuda" if any(job[2] == "cuda" for job in pending_jobs) else "cpu"
            payload_jobs, shared_provider = _shared_provider_payload(pending_jobs)
            with cuda_determinism(device):
                outcomes = (
                    _map_spawned(_run_v2_job_recorded, payload_jobs, workers, shared=shared_provider)
                    if shared_provider is not None
                    else _map_spawned(_run_v2_job_recorded, payload_jobs, workers)
                )
                done = _collect_recorded(
                    results,
                    pending_indices,
                    pending_meta,
                    outcomes,
                    record_store=record_store,
                    progress=progress,
                    label=label,
                    done=done,
                    total=total,
                )

    record_store.heartbeat.cell_end(cell=label, done=done, total=total)
    return results


def _run_v2_search(
    provider: DataProvider,
    registry: V2Registry,
    *,
    plan_digest: str,
    registry_digest: str,
    workers: int = V2_DEFAULT_WORKERS,
    device: str = "cuda",
    pass1_epochs: int = V2_MAX_EPOCHS,
    checkpoints: tuple[int, ...] = V2_EPOCH_CHECKPOINTS,
    seconds_per_fit: float | None = None,
    allow_unregistered_device: bool = False,
    record_store: JobRecordStore | None = None,
) -> V2Selection:
    """Fit Pass 1 and Pass 2 and return the selection. Writes nothing.

    Prints each horizon and Pass 2 cell as its fits start, then the first fit,
    every 500 fits, and the last. A search can run for about 20 hours, and the
    budget line alone does not say which cell is in progress.
    """
    _workers(workers)
    supplied = _seconds(seconds_per_fit)
    runner = ProviderStagedRunner(provider=provider, device=device)
    measured = supplied if supplied is not None else float(_dispatch(
        [("pilot", provider, device, registry, pass1_epochs)], workers=1,
    )[0])  # type: ignore[arg-type]
    pass1_fits = 0
    for horizon, rows in registry.pass1_by_horizon.items():
        pass1_fits += len({row.base_id for row in rows}) * len(VALIDATION_SEEDS) * len(
            tuple(provider.fold_ids(horizon))
        )
    pass1_report = report_pass1_budget(
        seconds_per_fit=measured, workers=workers, n_fits=pass1_fits, epochs=pass1_epochs,
    )
    pass1_fits_reported = pass1_report["fits"]
    pass1_epochs_reported = pass1_report["epochs"]
    pass1_hours = pass1_report["hours"]
    assert pass1_fits_reported is not None and pass1_epochs_reported is not None
    print(
        f"Pass 1: {int(pass1_fits_reported)} fits at {int(pass1_epochs_reported)} epochs, "
        f"workers={workers}"
        + ("" if pass1_hours is None else f", budget_hours={pass1_hours:.4f}")
    )
    pass1_records: dict[int, list[ResultRecord]] = {}
    pass1_evaluations: dict[int, tuple[Evaluation, ...]] = {}
    label_reference: LabelReference = {}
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
        pass1_results = (
            _dispatch(jobs, workers=workers, progress=f"Pass 1 h={horizon}")
            if record_store is None
            else _dispatch(jobs, workers=workers, progress=f"Pass 1 h={horizon}", record_store=record_store)
        )
        for result in pass1_results:
            collected.extend(result)  # type: ignore[arg-type]
        collected_sorted = list(_sorted_records(collected))
        pass1_records[horizon] = collected_sorted
        fold_windows = {fold.fold_id: fold for fold in runner.fold_windows(horizon)}
        evaluations = _records_to_evaluations(collected_sorted, fold_windows, cell, label_reference)
        pass1_evaluations[horizon] = evaluations
        by_depth = pass1_lock(evaluations)
        if not by_depth:
            raise ContractViolation(f"horizon {horizon} has no complete Pass 1 depth")
        if not allow_unregistered_device:
            registered_depths = {row.rgat_layers for row in registry.pass1_by_horizon[horizon]}
            if set(by_depth) != registered_depths:
                raise ContractViolation(f"horizon {horizon} has no complete Pass 1 candidate at every depth")
        locks[horizon] = V2HorizonLock(horizon=horizon, by_depth=by_depth)

    locked_fold_ids = {horizon: tuple(provider.fold_ids(horizon)) for horizon in locks}
    pass2_report = report_pass2_budget(
        registry, locks, locked_fold_ids,
        seconds_per_fit=measured, workers=workers, epoch_basis=pass1_epochs,
    )
    pass2_settings = pass2_report["settings"]
    pass2_fits_reported = pass2_report["fits"]
    pass2_hours = pass2_report["hours"]
    assert pass2_settings is not None and pass2_fits_reported is not None
    print(
        f"Pass 2: {int(pass2_settings)} new settings, {int(pass2_fits_reported)} fits "
        f"after the Pass 1 lock, workers={workers}"
        + ("" if pass2_hours is None else f", budget_hours={pass2_hours:.4f}")
    )

    pass2_records: dict[tuple[int, str], list[ResultRecord]] = {}
    pass2_evaluations: dict[tuple[int, str], tuple[Evaluation, ...]] = {}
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
        pass2_results = (
            _dispatch(jobs, workers=workers, progress=f"Pass 2 h={horizon} {case}")
            if record_store is None
            else _dispatch(jobs, workers=workers, progress=f"Pass 2 h={horizon} {case}", record_store=record_store)
        )
        for result in pass2_results:
            collected.append(result)  # type: ignore[arg-type]
        collected_sorted = list(_sorted_records(collected))
        pass2_records[(horizon, case)] = collected_sorted
        fold_windows = {fold.fold_id: fold for fold in runner.fold_windows(horizon)}
        evaluations = _records_to_evaluations(collected_sorted, fold_windows, cell, label_reference)
        pass2_evaluations[(horizon, case)] = evaluations
        winners[(horizon, case)] = select_min_mse(evaluations)

    return V2Selection(
        plan_digest=plan_digest,
        registry_digest=registry_digest,
        device=device,
        pass1={horizon: tuple(rows) for horizon, rows in pass1_records.items()},
        pass1_evaluations=pass1_evaluations,
        locks=locks,
        pass2={key: tuple(rows) for key, rows in pass2_records.items()},
        pass2_evaluations=pass2_evaluations,
        winners=winners,
        development_run=allow_unregistered_device,
    )


def _sentinel_min_jobs() -> int:
    from ..model.walkforward import _worker_gpu_ids

    gpu_ids = _worker_gpu_ids()
    n_gpus = len(gpu_ids) if gpu_ids is not None else 0
    return max(9, 2 * n_gpus)


_SentinelSlot = tuple[str, Cell, str, NeuralSpec, float, int, tuple[int, ...] | None]


@dataclass(frozen=True)
class _SentinelContext:
    provider: DataProvider
    device: str
    head: HeadSpec
    horizon: int
    epochs: int


def _validate_sentinel_inputs(
    provider: DataProvider,
    *,
    device: str,
    horizon: int,
    fold_id: int | None,
    seeds: Sequence[int] | None,
) -> tuple[tuple[int, ...], int, tuple[int, ...]]:
    from ..model.device import check_device

    check_device(device)
    fold_ids = tuple(provider.fold_ids(horizon))
    if not fold_ids:
        raise ContractViolation(f"sentinel_jobs requires at least one fold at horizon {horizon}")
    chosen_fold = fold_ids[0] if fold_id is None else fold_id
    if chosen_fold not in fold_ids:
        raise ContractViolation(f"sentinel fold {chosen_fold} is not available at horizon {horizon}")
    if seeds is None:
        return fold_ids, chosen_fold, (0, 1)
    seed_tuple = tuple(seeds)
    if (
        not seed_tuple
        or len(set(seed_tuple)) != len(seed_tuple)
        or any(type(s) is not int or s not in VALIDATION_SEEDS for s in seed_tuple)
    ):
        raise ContractViolation(
            f"sentinel_jobs seeds must be unique entries from {VALIDATION_SEEDS}; got {seed_tuple!r}"
        )
    return fold_ids, chosen_fold, seed_tuple


def _sentinel_slot_templates(horizon: int, epochs: int) -> tuple[_SentinelSlot, ...]:
    cpi_cell = _cpi_cell(horizon)
    all_cell = Cell(horizon=horizon, supervision="forecast_all")
    return (
        (
            "checkpoints", cpi_cell,
            pass1_base_id(rgat_layers=1, learning_rate=0.003, weight_decay=0.1),
            _pass1_neural(layers=1, learning_rate=0.003, weight_decay=0.1, epochs=epochs),
            0.0, 30, (epochs,),
        ),
        (
            "fit", cpi_cell,
            pass2_id(rgat_layers=1, lags=6, hidden=8, dropout=0.1, lam=0.0, df_floor=30),
            NeuralSpec(0.003, 8, 0.1, epochs, network="v2", lags=6, weight_decay=0.1, rgat_layers=1),
            0.0, 30, None,
        ),
        (
            "fit", all_cell,
            pass2_id(rgat_layers=2, lags=6, hidden=8, dropout=0.0, lam=0.2, df_floor=30),
            NeuralSpec(0.003, 8, 0.0, epochs, network="v2", lags=6, weight_decay=0.1, rgat_layers=2),
            0.2, 30, None,
        ),
        (
            "fit", all_cell,
            pass2_id(rgat_layers=2, lags=6, hidden=8, dropout=0.1, lam=0.2, df_floor=30),
            NeuralSpec(0.003, 8, 0.1, epochs, network="v2", lags=6, weight_decay=0.1, rgat_layers=2),
            0.2, 30, None,
        ),
        (
            "fit", cpi_cell,
            pass2_id(rgat_layers=1, lags=6, hidden=8, dropout=0.0, lam=0.0, df_floor=15),
            NeuralSpec(0.003, 8, 0.0, epochs, network="v2", lags=6, weight_decay=0.1, rgat_layers=1),
            0.0, 15, None,
        ),
    )


def _build_sentinel_slot_job(
    template: _SentinelSlot,
    ctx: _SentinelContext,
    *,
    seed: int,
    fid: int,
) -> tuple[object, ...]:
    kind, cell, cfg_id, neural, lam, floor, checkpoints = template
    if checkpoints is not None:
        return (kind, ctx.provider, ctx.device, cell, cfg_id, seed, fid, ctx.head, neural, lam, floor, checkpoints)
    return (kind, ctx.provider, ctx.device, cell, cfg_id, seed, fid, ctx.head, neural, lam, floor)


def _sentinel_extra_candidates(
    slots: tuple[_SentinelSlot, ...],
    ctx: _SentinelContext,
    *,
    fold_ids: tuple[int, ...],
    chosen_fold: int,
    fold_id: int | None,
) -> list[tuple[object, ...]]:
    cpi_cell = _cpi_cell(ctx.horizon)
    all_cell = Cell(horizon=ctx.horizon, supervision="forecast_all")
    # 1. Remaining legal VALIDATION_SEEDS on the primary fold for the same 5 D-111 configs.
    extra_candidates = [
        _build_sentinel_slot_job(slots[slot], ctx, seed=2, fid=chosen_fold)
        for slot in range(4)
    ]
    extra_candidates.extend(
        _build_sentinel_slot_job(slots[4], ctx, seed=seed, fid=chosen_fold)
        for seed in (1, 2)
    )
    # 2. Additional folds of the same 5 D-111 configs across VALIDATION_SEEDS.
    other_folds = [fid for fid in fold_ids if fid != chosen_fold] if fold_id is None else []
    extra_candidates.extend(
        _build_sentinel_slot_job(slots[slot], ctx, seed=seed, fid=fid)
        for fid in other_folds
        for seed in VALIDATION_SEEDS
        for slot in range(5)
    )
    # 3. Fallback legal approved v2 configs on chosen_fold when only one fold is available.
    extra_configs = (
        (all_cell, pass2_id(rgat_layers=2, lags=6, hidden=8, dropout=0.0, lam=0.2, df_floor=15),
         NeuralSpec(0.003, 8, 0.0, ctx.epochs, network="v2", lags=6, weight_decay=0.1, rgat_layers=2), 0.2, 15),
        (cpi_cell, pass2_id(rgat_layers=1, lags=3, hidden=8, dropout=0.1, lam=0.0, df_floor=30),
         NeuralSpec(0.003, 8, 0.1, ctx.epochs, network="v2", lags=3, weight_decay=0.1, rgat_layers=1), 0.0, 30),
        (all_cell, pass2_id(rgat_layers=2, lags=3, hidden=8, dropout=0.0, lam=0.2, df_floor=30),
         NeuralSpec(0.003, 8, 0.0, ctx.epochs, network="v2", lags=3, weight_decay=0.1, rgat_layers=2), 0.2, 30),
    )
    extra_candidates.extend(
        (
            "fit", ctx.provider, ctx.device, cell_cfg, cfg_id, seed, chosen_fold,
            ctx.head, neural_cfg, lam_cfg, floor_cfg,
        )
        for cell_cfg, cfg_id, neural_cfg, lam_cfg, floor_cfg in extra_configs
        for seed in VALIDATION_SEEDS
    )
    return extra_candidates


def sentinel_jobs(  # noqa: PLR0913  # keyword-only sentinel job options
    provider: DataProvider,
    *,
    device: str = "cuda",
    horizon: int = 1,
    fold_id: int | None = None,
    seeds: Sequence[int] | None = None,
    epochs: int = 20,
    head: HeadSpec | None = None,
) -> tuple[tuple[object, ...], ...]:
    """Fixed, deterministic v2 dev subset for D-111 MPS sentinel verification.

    Covers both depths (1, 2), both supervision cases (``cpi_only``, ``forecast_all``),
    both dropouts (0.0, 0.1), both job kinds (``checkpoints``, ``fit``), and one
    floor-cross fit (``df_floor=15`` vs baseline ``30``). All seeds come strictly from
    :data:`VALIDATION_SEEDS` so every job produces a valid :class:`ResultRecord`.
    When ``seeds`` is omitted, yields at least ``max(9, 2 * len(ABACUS_WORKER_GPUS))``
    legal jobs (9 jobs for ``<=4`` GPUs; >=16 jobs for 8 GPUs using legal seeds across
    folds/configs of the same D-111 subset).
    """
    fold_ids, chosen_fold, seed_tuple = _validate_sentinel_inputs(
        provider, device=device, horizon=horizon, fold_id=fold_id, seeds=seeds,
    )
    ctx = _SentinelContext(
        provider=provider,
        device=device,
        head=HeadSpec(3, 12) if head is None else head,
        horizon=horizon,
        epochs=epochs,
    )
    slots = _sentinel_slot_templates(horizon, epochs)

    jobs = [
        _build_sentinel_slot_job(slots[slot], ctx, seed=seed, fid=chosen_fold)
        for slot in range(4)
        for seed in seed_tuple
    ]
    jobs.append(_build_sentinel_slot_job(slots[4], ctx, seed=seed_tuple[0], fid=chosen_fold))

    if seeds is None:
        min_jobs = _sentinel_min_jobs()
        if len(jobs) < min_jobs:
            extra_candidates = _sentinel_extra_candidates(
                slots, ctx, fold_ids=fold_ids, chosen_fold=chosen_fold, fold_id=fold_id,
            )
            jobs.extend(extra_candidates[: min_jobs - len(jobs)])

    return tuple(jobs)


def _resolve_sentinel_bundle(bundle: object | None, opts: Mapping[str, object]) -> LoadedBundle:
    from .bundle import LoadedBundle, code_digest, load_bundle

    loaded = bundle if bundle is not None else opts.get("bundle")
    if loaded is None:
        env_bundle = os.environ.get("ABACUS_6A_SENTINEL_BUNDLE")
        if env_bundle:
            loaded = load_bundle(env_bundle)
    if not isinstance(loaded, LoadedBundle):
        raise ContractViolation(
            "ABACUS_6A_SENTINEL=1 requires a LoadedBundle via ABACUS_6A_BUNDLE, "
            "ABACUS_6A_SENTINEL_BUNDLE, or v2_validation_options['bundle']"
        )
    project_root = Path(__file__).resolve().parents[3]
    if code_digest(project_root) != loaded.manifest.code_digest:
        raise ContractViolation("the v2 bundle was built from another source tree")
    return loaded


def _resolve_sentinel_record_dir(run_root: str | Path | None, opts: Mapping[str, object]) -> Path:
    out_root_raw: object = run_root
    if out_root_raw is None:
        env_root = os.environ.get("ABACUS_6A_ROOT")
        if env_root:
            out_root_raw = env_root
        elif opts.get("selection_path") is not None:
            out_root_raw = Path(str(opts["selection_path"])).parent
    if out_root_raw is None:
        raise ContractViolation(
            "ABACUS_6A_SENTINEL=1 requires a run output directory via ABACUS_6A_ROOT "
            "or v2_validation_options['selection_path']"
        )
    record_dir = Path(str(out_root_raw)) / "sentinel-records"
    if record_dir.is_symlink() or (
        record_dir.exists() and (not record_dir.is_dir() or any(record_dir.iterdir()))
    ):
        raise ContractViolation(
            f"{record_dir} already exists and is non-empty; sentinel requires a fresh directory"
        )
    return record_dir


def _resolve_sentinel_device(device: str | None, opts: Mapping[str, object]) -> str:
    from ..model.device import check_device

    if device is not None:
        resolved_device = device
    elif "device" in opts:
        resolved_device = str(opts["device"])
    else:
        resolved_device = os.environ.get("ABACUS_6A_DEVICE", "cuda")
    check_device(resolved_device)
    return resolved_device


def _resolve_sentinel_workers(workers: int | None, opts: Mapping[str, object]) -> int:
    from ..model.walkforward import _worker_gpu_ids

    gpu_ids = _worker_gpu_ids()
    default_workers = max(V2_DEFAULT_WORKERS, 2 * len(gpu_ids) if gpu_ids is not None else 0)
    if workers is not None:
        resolved_workers = workers
    elif "workers" in opts and isinstance(opts["workers"], int):
        resolved_workers = opts["workers"]
    elif os.environ.get("ABACUS_6A_WORKERS"):
        resolved_workers = int(os.environ["ABACUS_6A_WORKERS"])
    else:
        resolved_workers = default_workers
    _workers(resolved_workers)
    return resolved_workers


def run_v2_sentinel(
    *,
    bundle: object | None = None,
    run_root: str | Path | None = None,
    validation_options: Mapping[str, object] | None = None,
    workers: int | None = None,
    device: str | None = None,
) -> Path:
    """Run only :func:`sentinel_jobs` and write durable records to ``<run_root>/sentinel-records``.

    Used by the notebook's ``t6a-v2-run`` cell when ``ABACUS_6A_SENTINEL=1`` so the
    unattended execution path can run the D-111 MPS sentinel without running the full matrix.
    Requires a fresh (absent or empty) ``sentinel-records`` directory and a bundle whose
    ``code_digest`` matches the running source tree.
    """
    opts = validation_options or {}
    loaded = _resolve_sentinel_bundle(bundle, opts)
    record_dir = _resolve_sentinel_record_dir(run_root, opts)
    resolved_device = _resolve_sentinel_device(device, opts)
    resolved_workers = _resolve_sentinel_workers(workers, opts)

    provider = canonical_provider(loaded.inputs)
    jobs = sentinel_jobs(provider, device=resolved_device)
    dcls = device_class_string(resolved_device)
    store = JobRecordStore(
        record_dir,
        bundle_digest=loaded.manifest.content_digest,
        code_digest=loaded.manifest.code_digest,
        device_class=dcls,
    )
    from .job_records import write_sentinel_manifest

    expected_keys = [job_key(store.identity_for(job)) for job in jobs]
    write_sentinel_manifest(
        record_dir,
        expected_keys,
        bundle_digest=loaded.manifest.content_digest,
        code_digest=loaded.manifest.code_digest,
        device_class=dcls,
    )
    _dispatch(jobs, workers=resolved_workers, progress="v2.1 sentinel", record_store=store)
    print(f"v2.1 sentinel: {len(jobs)} jobs recorded in {record_dir}", flush=True)  # noqa: T201  # launcher progress output
    return record_dir


def run_v2_validation(
    registry: V2Registry,
    *,
    selection_path: str | Path,
    freeze_path: str | Path,
    freeze_id: str,
    bundle: object,
    expected: object,
    mase_reference: object,
    workers: int = V2_DEFAULT_WORKERS,
    device: str = "cuda",
    pass1_epochs: int = V2_MAX_EPOCHS,
    checkpoints: tuple[int, ...] = V2_EPOCH_CHECKPOINTS,
    seconds_per_fit: float | None = None,
    benchmarks: Sequence[object] = (),
    allow_unregistered_device: bool = False,
    started_at_utc: str | None = None,
    record_dir: str | Path | None = None,
) -> V2Selection:
    """Run Pass 1 then Pass 2, then write the sealed selection and the freeze.

    The registered run is CUDA (DU-008); pass ``device="cpu"`` only with
    ``allow_unregistered_device`` for a synthetic freeze. CUDA workers are
    spawned (D-083). When ``seconds_per_fit`` is omitted, one fit of
    ``pass1_epochs`` epochs is timed at each Pass 1 depth and the mean is the
    budget. An explicit time is that pilot result and skips the timed fits.
    Fit counts and hours are printed before Pass 1, and the Pass 2 count only
    after the lock. Pass 2 jobs for a horizon are queued only after that
    horizon's Pass 1 lock exists.

    The selection file, its receipt, and the freeze are always written. The
    plan and registry digests on the selection are ``expected``'s. Benchmark
    rows are ``benchmarks`` when that sequence is non-empty, otherwise the
    verified v1 freeze's rows kept on ``expected``. This function is not called
    on real folds by this PR.
    """
    from .bundle import LoadedBundle, code_digest
    from .freeze import BenchmarkFreeze, ExpectedContext, MaseReference, write_freeze
    from .freeze_build import build_freeze

    if not isinstance(bundle, LoadedBundle):
        raise ContractViolation("bundle must be a LoadedBundle")
    if not isinstance(expected, ExpectedContext):
        raise ContractViolation("expected must be an ExpectedContext")
    if not isinstance(mase_reference, MaseReference):
        raise ContractViolation("mase_reference must be a MaseReference")
    if not isinstance(freeze_id, str) or not freeze_id.strip():
        raise ContractViolation("freeze_id must be a nonempty string")
    if expected.variant is None:
        raise ContractViolation("a v2 validation needs a v2 expected context")
    project_root = Path(__file__).resolve().parents[3]
    if code_digest(project_root) != bundle.manifest.code_digest:
        raise ContractViolation("the v2 bundle was built from another source tree")
    if expected.manifests is None or expected.manifests.code_digest != bundle.manifest.code_digest:
        raise ContractViolation("the v2 expected context has another source digest")
    prereg_digest = hashlib.sha256((project_root / "docs" / "preregistration.md").read_bytes()).hexdigest()
    if ExperimentRun.FROZEN_PREREG_HASH is not None and prereg_digest != ExperimentRun.FROZEN_PREREG_HASH:
        raise ContractViolation("the pre-registration has changed from its frozen digest")
    provider = canonical_provider(bundle.inputs)
    for horizon in registry.pass1_by_horizon:
        fold_ids = tuple(provider.fold_ids(horizon))
        if not allow_unregistered_device and fold_ids != VALIDATION_FOLD_IDS:
            raise ContractViolation(f"horizon {horizon} must use the 40 registered validation folds")
        folds = tuple(provider.fold(horizon, fold_id) for fold_id in fold_ids)
        if not allow_unregistered_device:
            for fold in folds:
                actual_months = tuple(fold.month_ends[position].to_period("M") for position in fold.test_positions)
                registered_months = tuple(month + 3 * fold.fold_id for month in pd.period_range(
                    "2000-01", periods=3, freq="M",
                ))
                if actual_months != registered_months:
                    raise ContractViolation(f"horizon {horizon} fold {fold.fold_id} is not a registered quarter")
        scoring_membership(folds, horizon)
    if not allow_unregistered_device:
        if device != "cuda":
            raise ContractViolation("registered v2 validation requires CUDA")
        if pass1_epochs != V2_MAX_EPOCHS or checkpoints != V2_EPOCH_CHECKPOINTS:
            raise ContractViolation("registered v2 validation requires the full checkpoint schedule")
        approved_cells = {(cell.horizon, cell.supervision) for cell in all_cells()}
        if set(registry.cell_settings) != approved_cells:
            raise ContractViolation("the v2 registry is missing an approved cell")
        approved_registry = build_v2_registry(registry.cell_settings)
        if registry != approved_registry or v2_registry_digest(approved_registry) != expected.registry_digest:
            raise ContractViolation("the v2 registry differs from the approved search table")
        if expected.plan_digest != v2_search_plan().digest:
            raise ContractViolation("the v2 search plan differs from the approved plan")
    from .freeze_build import selection_receipt_path

    for destination in (Path(selection_path), selection_receipt_path(selection_path), Path(freeze_path)):
        if destination.exists() or destination.is_symlink():
            raise ContractViolation(f"{destination} already exists; use fresh selection and freeze paths")
    started = started_at_utc if started_at_utc is not None else _utc_now()
    store = (
        None
        if record_dir is None
        else JobRecordStore(
            record_dir,
            bundle_digest=bundle.manifest.content_digest,
            code_digest=bundle.manifest.code_digest,
            device_class=device_class_string(device),
        )
    )
    selection = _run_v2_search(
        provider, registry,
        plan_digest=expected.plan_digest,
        registry_digest=expected.registry_digest,
        workers=workers,
        device=device,
        pass1_epochs=pass1_epochs,
        checkpoints=checkpoints,
        seconds_per_fit=seconds_per_fit,
        allow_unregistered_device=allow_unregistered_device,
        record_store=store,
    )
    selection_file = Path(selection_path)
    selection_file.parent.mkdir(parents=True, exist_ok=True)
    write_v2_selection(
        selection, selection_file, registry=registry,
        bundle_content_digest=bundle.manifest.content_digest, started_at_utc=started,
    )
    payload = json.loads(selection_file.read_text(encoding="utf-8"))
    supplied_rows = tuple(benchmarks) if benchmarks else (
        tuple(expected.v1_benchmarks) if expected.v1_benchmarks is not None else ()
    )
    copied: list[BenchmarkFreeze] = []
    for item in supplied_rows:
        if not isinstance(item, BenchmarkFreeze):
            raise ContractViolation("benchmarks must be BenchmarkFreeze records")
        copied.append(item)
    record = build_freeze(
        bundle, payload, expected,
        freeze_id=freeze_id, mase_reference=mase_reference, benchmarks=tuple(copied),
        allow_unregistered_device=allow_unregistered_device, selection_path=selection_file,
    )
    freeze_file = Path(freeze_path)
    freeze_file.parent.mkdir(parents=True, exist_ok=True)
    write_freeze(record, freeze_file)
    return selection


def authorize_v2_test(
    freeze_path: str,
    expect_path: str,
    fold_ids: Mapping[int, Sequence[int]],
    *,
    cases: Sequence[str],
    arms: Sequence[str] = ("arm1",),
    v1_freeze_path: str | None = None,
) -> tuple[FreezeRecord, ExpectedContext, tuple[RunSpec, ...]]:
    """Load a v2 freeze, require it, and return the frozen test specs. Fits nothing.

    ``require_test_graph_access`` runs before any graph for these folds is built.
    The notebook calls this first so it can build Arm 4 and Arm 5 graphs from the
    specs, then calls ``run_v2_test`` to fit them.
    """
    from .cli import expected_context
    from .freeze import load_frozen, require_frozen, require_test_graph_access
    from .oos import frozen_specs
    from .v2_registry import NETWORK_POLICY

    record = load_frozen(freeze_path)
    expected = expected_context(
        expect_path,
        variant={"network": "v2", "network_policy": dict(NETWORK_POLICY)},
        v1_freeze_path=v1_freeze_path,
    )
    require_frozen(record, expected)
    require_test_graph_access(record, expected)
    specs = frozen_specs(record, fold_ids, cases=cases, arms=arms)
    return record, expected, specs


def run_v2_test(
    freeze_path: str,
    expect_path: str,
    fold_ids: Mapping[int, Sequence[int]],
    inputs_for: Callable[[RunKey, int, tuple[int, int]], FoldInputs],
    *,
    cases: Sequence[str],
    arms: Sequence[str] = ("arm1",),
    workers: int = V2_DEFAULT_WORKERS,
    device: str = "cuda",
    v1_freeze_path: str | None = None,
    on_result: Callable[[WalkFit], None] | None = None,
    panel_root: str | Path | None = None,
    panel_targets: Mapping[int, pd.DataFrame] | None = None,
    panel_mase: pd.DataFrame | None = None,
    panel_code_commit: str | None = None,
    panel_period: str = "test",
) -> tuple[WalkFit, ...]:
    """Authorize a v2 freeze and fit it. CUDA-only.

    ``inputs_for(key, df_floor, head)`` receives the ``(horizon, fold_id, arm)``
    key, the batch's df floor, and ``(short_lag_count, volatility_window)``.
    Specs that do not share that floor and head are separate matrix calls: one
    inputs object cannot serve two floors. When ``panel_root`` is set, each
    arm's panel is written under ``panel_model_id("v2", arm)`` after the fits.
    That writer stamps one ``config_id`` on every row. The notebook keeps its
    own per-horizon, per-case config id and uses the same panel ids.
    """
    from ..model.walkforward import batches_for_shared_inputs
    from .oos import run_frozen_matrix

    _record, _expected, specs = authorize_v2_test(
        freeze_path, expect_path, fold_ids,
        cases=cases, arms=arms, v1_freeze_path=v1_freeze_path,
    )
    by_spec: dict[RunSpec, WalkFit] = {}
    for batch in batches_for_shared_inputs(specs):
        floor = batch[0].df_floor
        head = (batch[0].short_lag_count, batch[0].volatility_window)

        def batch_inputs(
            key: RunKey, floor: int = floor, head: tuple[int, int] = head,
        ) -> FoldInputs:
            return inputs_for(key, floor, head)

        for fit in run_frozen_matrix(
            batch, batch_inputs, _record, _expected,
            on_result=on_result, workers=workers, device=device,
        ):
            by_spec[fit.spec] = fit
    missing = [spec for spec in specs if spec not in by_spec]
    if missing:
        raise ContractViolation(f"the v2 test returned no fit for {len(missing)} specs")
    fits = tuple(by_spec[spec] for spec in specs)
    if panel_root is not None:
        from ..model.walkforward import ensemble

        if panel_targets is None or panel_mase is None or panel_code_commit is None:
            raise ContractViolation(
                "panel_root needs panel_targets, panel_mase and panel_code_commit"
            )
        write_v2_panels(
            ensemble(fits, seeds=_record.policy.oos_seeds),
            panel_targets,
            panel_mase,
            Path(panel_root),
            code_commit=panel_code_commit,
            freeze_digest=_record.freeze_digest,
            period=panel_period,
            config_id=_record.freeze_digest,
        )
    return fits


def write_v2_panels(
    forecasts: Sequence[EnsembleForecast],
    target_frames: Mapping[int, pd.DataFrame],
    mase_reference: pd.DataFrame,
    root: str | Path,
    *,
    code_commit: str,
    freeze_digest: str | None,
    period: str,
    config_id: str,
) -> dict[str, Path]:
    """Write one panel per arm. The name and the ``model_id`` are ``panel_model_id``.

    ``forecasts`` are seed-ensemble rows. The caller supplies the target frames
    and the MASE reference. This does not fit a fold.
    """
    from ..model.artefacts import panel_from_ensemble, panel_model_id, write_panel

    arms = sorted({item.arm for item in forecasts})
    if not arms:
        raise ContractViolation("a v2 panel write needs at least one forecast")
    written: dict[str, Path] = {}
    for arm in arms:
        name = panel_model_id("v2", arm)
        rows = tuple(item for item in forecasts if item.arm == arm)
        panel = panel_from_ensemble(rows, target_frames, model_id=name, config_id=config_id)
        written[arm] = write_panel(
            panel, mase_reference, Path(root),
            name=name, period=period, code_commit=code_commit, freeze_digest=freeze_digest,
        )
    return written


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


def _depth_lock_document(selection: V2Selection, horizon: int) -> dict[str, object]:
    """Per-depth Pass 1 ``SelectionTrace`` documents for one horizon."""
    from .freeze import SelectionTrace

    evaluations = selection.pass1_evaluations[horizon]
    lock = selection.locks[horizon]
    document: dict[str, object] = {}
    for depth, (_lr, _wd, _epochs, winner) in sorted(lock.by_depth.items()):
        rows = tuple(
            item for item in evaluations if decode_pass1_id(item.candidate_id)[0] == depth
        )
        document[str(depth)] = SelectionTrace(evaluations=rows, winner=winner).to_dict()
    return document


def write_v2_selection(
    selection: V2Selection,
    path: str | Path,
    *,
    registry: V2Registry,
    bundle_content_digest: str,
    started_at_utc: str,
) -> str:
    """Write the sealed selection file and its receipt. Does not write a freeze.

    The document is what ``build_freeze`` reads: plan and registry digests, the
    device, the bundle content digest, a Pass 1 block per horizon, and one cell
    entry per Pass 2 block carrying that horizon's lock and the Pass 2 trace.
    Returns the file SHA-256.
    """
    from .freeze_build import (
        SELECTION_SEAL_FIELD,
        selection_seal,
        write_selection_receipt,
    )

    if not isinstance(bundle_content_digest, str) or not bundle_content_digest.strip():
        raise ContractViolation("bundle_content_digest must be a nonempty string")
    pass1: dict[str, object] = {}
    for horizon in sorted(selection.pass1):
        rows = selection.pass1_evaluations[horizon]
        pass1[str(horizon)] = {"rows": _trace_rows(rows), "lock": _depth_lock_document(selection, horizon)}
    cells: list[dict[str, object]] = []
    for (horizon, case) in sorted(selection.pass2):
        try:
            head, floor = registry.cell_settings[(horizon, case)]
        except KeyError as exc:
            raise ContractViolation(f"no v2 cell settings for {(horizon, case)}") from exc
        winner = selection.winners[(horizon, case)]
        named_floor = decode_pass2_id(winner)[5]
        lam = decode_winner_lambda(winner)
        if named_floor != floor:
            raise ContractViolation(f"{winner} names floor {named_floor}, registry has {floor}")
        cell = Cell(horizon=horizon, supervision=case)  # type: ignore[arg-type]
        cells.append({
            "cell_id": cell.cell_id,
            "horizon": horizon,
            "supervision": case,
            "candidate_id": winner,
            "head_id": head.candidate_id,
            "neural_id": winner,
            "lambda_weight": lam,
            "df_floor": floor,
            "lock": _depth_lock_document(selection, horizon),
            "trace": _trace_rows(selection.pass2_evaluations[(horizon, case)]),
        })
    document: dict[str, object] = {
        "plan_digest": selection.plan_digest,
        "registry_digest": selection.registry_digest,
        "device": selection.device,
        "registered_device": selection.device == "cuda" and not selection.development_run,
        "development_run": selection.development_run,
        "started_at_utc": started_at_utc,
        "bundle": {"content_digest": bundle_content_digest},
        "pass1": pass1,
        "selections": cells,
    }
    document[SELECTION_SEAL_FIELD] = selection_seal(document)
    target = Path(path)
    payload = (json.dumps(document, indent=2, sort_keys=True) + "\n").encode("utf-8")
    try:
        with target.open("xb") as stream:
            stream.write(payload)
    except FileExistsError as error:
        raise ContractViolation(f"selection {target} already exists") from error
    return write_selection_receipt(target, started_at_utc)
