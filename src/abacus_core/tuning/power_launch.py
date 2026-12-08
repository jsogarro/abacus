"""v1.1 and v2.1 validation and test launchers. They wire the searches; they do not run them here.

v1.1 runs the existing ``ProviderStagedRunner`` → ``fit_one_fold`` path on the
composite ``C-<head>-<profile>-Gdd`` ids. v2.1 reuses the v2 search at
floor 30, then crosses floors {15, 20} at the one Pass 2 winner. Both write the
power bundle, the sealed selection, its receipt, and the freeze. The test
launchers run the feasibility gate, build the 240-month graphs, and write the
graph manifest before any out-of-sample fit. This PR ships the functions and
does not call them on real folds.
"""
from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Final, cast

import pandas as pd

from ..experiment_contracts import ContractViolation, ExperimentRun
from ..model.fold_fit import V2_EPOCH_CHECKPOINTS, V2_MAX_EPOCHS
from ..model.run_specs import RunSpec, budget_hours
from ..model.walkforward import FitResult as WalkFit
from ..model.walkforward import FoldInputs, RunKey, batches_for_shared_inputs
from ..timing import FoldWindow
from .bundle import LoadedBundle, code_digest, fold_graph_from_record, load_bundle, write_bundle
from .candidate_ids import profile_lambda
from .freeze import (
    BenchmarkFreeze,
    ExpectedContext,
    FreezeRecord,
    MaseReference,
    load_frozen,
    require_frozen,
    require_test_graph_access,
    write_freeze,
)
from .freeze_build import (
    SELECTION_SEAL_FIELD,
    build_freeze,
    selection_receipt_path,
    selection_seal,
    write_selection_receipt,
)
from .graph import GraphRecord
from .job_records import JobRecordStore, device_class_string
from .power_registry import (
    POWER_SCREEN,
    SCREEN_POLICY,
    V11Registry,
    build_v21_registry,
    cross_new_ids,
    floor_cross_ids,
    v11_baseline_id,
    v21_registry_digest,
)
from .power_screen import (
    POWER_BH_Q_RELAXED,
    POWER_FAMILY_SIZE,
    PowerGraphRecord,
    feasibility_gate,
    feasibility_mde,
)
from .protocol import HORIZONS, VALIDATION_FOLD_IDS, VALIDATION_SEEDS, Cell, scoring_membership
from .providers import CanonicalInputs, DataProvider, RealDataProvider, canonical_provider
from .runner import ProviderStagedRunner
from .search import ResultRecord, _retain_baseline_plus_best
from .selection import Evaluation, select_min_mse
from .v2_launch import (
    V2_DEFAULT_WORKERS,
    V2Selection,
    _is_held_pass2,
    _run_v2_search,
    evaluations_from_records,
)
from .v2_registry import (
    V2Registry,
    decode_pass1_id,
    decode_pass2_id,
    profile_from_pass2,
    v2_search_plan,
)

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
    development_run: bool = False


@dataclass(frozen=True, slots=True)
class V21Selection:
    """v2.1 selection: Pass 1 lock, Pass 2 at floor 30, and the two-row floor cross."""

    v2: V2Selection
    floor_cross: Mapping[tuple[int, str], tuple[ResultRecord, ...]]
    winners: Mapping[tuple[int, str], str]


def report_v11_budget(*, seconds_per_fit: float, n_fits: int, workers: int = V2_DEFAULT_WORKERS) -> dict[str, float]:
    """Hours for ``n_fits`` at ``seconds_per_fit``. The launcher prints this before fitting."""
    return {"fits": float(n_fits), "hours": budget_hours(n_fits, seconds_per_fit), "workers": float(workers)}


def _pass2_new_fits(registry: V2Registry, n_folds: Mapping[int, int]) -> int:
    """Pass 2 fits that train. Held CPI rows reuse a Pass 1 checkpoint."""
    fits = 0
    for (horizon, case), settings in registry.pass2_by_cell.items():
        per_setting = len(VALIDATION_SEEDS) * int(n_folds[horizon])
        for row in settings:
            if case == "cpi_only" and _is_held_pass2(row):
                continue
            fits += per_setting
    return fits


def report_v21_budget(
    *,
    seconds_per_fit: float,
    n_pass2: int,
    n_floor_cross: int,
    workers: int = V2_DEFAULT_WORKERS,
) -> dict[str, float]:
    """Pass 1, Pass 2 at floor 30, and the two floor-cross fits per cell.

    ``seconds_per_fit`` applies to every fit. ``hours`` is that sum.
    ``workers`` is recorded beside the serial total.
    """
    from .v2_launch import report_pass1_budget

    if type(n_pass2) is not int or n_pass2 < 0 or type(n_floor_cross) is not int or n_floor_cross < 0:
        raise ContractViolation("Pass 2 and floor-cross fit counts must be non-negative integers")
    pass1 = report_pass1_budget(seconds_per_fit=seconds_per_fit, workers=workers)
    pass1_fits = cast(float, pass1["fits"])
    fits = int(pass1_fits) + n_pass2 + n_floor_cross
    return {
        "fits": float(fits),
        "pass1_fits": float(pass1_fits),
        "pass2_fits": float(n_pass2),
        "floor_cross_fits": float(n_floor_cross),
        "hours": budget_hours(fits, seconds_per_fit),
        "workers": float(workers),
    }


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


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def _prepare_power_bundle(
    bundle: LoadedBundle | None,
    *,
    bundle_out: str | Path | None,
    bundle_inputs: CanonicalInputs | None,
    bundle_records: Sequence[GraphRecord | PowerGraphRecord] | None,
    code_commit: str | None,
    project_root: str | Path | None,
) -> LoadedBundle:
    """Write the power bundle when the caller supplies its inputs, and return the loaded bundle."""
    if bundle_out is not None:
        if bundle_inputs is None or bundle_records is None or code_commit is None or project_root is None:
            raise ContractViolation(
                "writing the power bundle needs bundle_inputs, bundle_records, code_commit and project_root"
            )
        write_bundle(
            bundle_inputs, bundle_records, bundle_out,
            code_commit=code_commit, project_root=project_root, screen=POWER_SCREEN,
        )
        return load_bundle(bundle_out)
    if bundle is None:
        raise ContractViolation("the launcher needs a power bundle, or the inputs to write one")
    if bundle.screen != POWER_SCREEN:
        raise ContractViolation("the launcher requires a power-screen bundle")
    return bundle


def _provider_for_power_validation(
    supplied: DataProvider, bundle: LoadedBundle, *, allow_unregistered_device: bool,
) -> DataProvider:
    """Registered fits use the verified bundle's inputs and power graphs."""
    return supplied if allow_unregistered_device else canonical_provider(bundle.inputs)


def _trace_rows(evaluations: Sequence[Evaluation]) -> list[dict[str, object]]:
    return [
        {
            "candidate_id": item.candidate_id,
            "loss": None if not math.isfinite(item.loss) else float(item.loss),
            "complete": bool(item.complete),
            "eligible": bool(item.complete),
        }
        for item in sorted(evaluations, key=lambda item: item.candidate_id)
    ]


def _v11_profile(candidate_id: str, head_id: str) -> tuple[str, int]:
    prefix = f"C-{head_id}-"
    if not candidate_id.startswith(prefix) or "-G" not in candidate_id:
        raise ContractViolation(f"{candidate_id!r} is not a C-{head_id}-<profile>-Gdd id")
    body, floor_text = candidate_id.rsplit("-G", 1)
    if not floor_text.isdigit():
        raise ContractViolation(f"{candidate_id!r} is not a C-{head_id}-<profile>-Gdd id")
    return body[len(prefix):], int(floor_text)


def _prepare_output_paths(selection_path: str | Path, freeze_path: str | Path) -> tuple[Path, Path]:
    """Refuse existing selection/receipt/freeze destinations and create their parent dirs."""
    sel_path = Path(selection_path)
    frz_path = Path(freeze_path)
    for destination in (sel_path, selection_receipt_path(sel_path), frz_path):
        if destination.exists() or destination.is_symlink():
            raise ContractViolation(f"{destination} already exists; use fresh selection and freeze paths")
    sel_path.parent.mkdir(parents=True, exist_ok=True)
    frz_path.parent.mkdir(parents=True, exist_ok=True)
    return sel_path, frz_path


def _commit_recorded_selection(
    document: dict[str, object],
    *,
    selection_path: str | Path,
    freeze_path: str | Path,
    freeze_id: str,
    bundle: LoadedBundle,
    expected: ExpectedContext,
    mase_reference: MaseReference,
    benchmarks: Sequence[BenchmarkFreeze],
    allow_unregistered_device: bool,
) -> FreezeRecord:
    """Seal the selection, write its receipt, then ``build_freeze`` and ``write_freeze``."""
    path, _freeze = _prepare_output_paths(selection_path, freeze_path)
    document[SELECTION_SEAL_FIELD] = selection_seal(document)
    payload = (json.dumps(document, indent=2, sort_keys=True) + "\n").encode("utf-8")
    path.write_bytes(payload)
    started = document.get("started_at_utc")
    if not isinstance(started, str):
        raise ContractViolation("the selection document needs started_at_utc")
    write_selection_receipt(path, started)
    recorded = json.loads(payload)
    if not isinstance(recorded, dict):
        raise ContractViolation("the selection file is not a JSON object")
    record = build_freeze(
        bundle, recorded, expected,
        freeze_id=freeze_id, mase_reference=mase_reference, benchmarks=benchmarks,
        allow_unregistered_device=allow_unregistered_device, selection_path=path,
    )
    write_freeze(record, freeze_path)
    return record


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


def _run_v11_job(job: tuple[object, ...]) -> ResultRecord:
    """Top-level spawn target: one v1.1 composite-id fit."""
    provider, device, cell, config_id, seed, fold_id = job
    runner = ProviderStagedRunner(provider=provider, device=device)  # type: ignore[arg-type]
    return runner.run(cell, config_id, seed, (fold_id,))  # type: ignore[arg-type]


def _dispatch_v11(
    jobs: Sequence[tuple[object, ...]],
    *,
    workers: int,
    progress: str | None = None,
) -> list[ResultRecord]:
    """One worker runs in process. More than one uses the spawned CUDA path.

    ``progress`` names the cell in the log. The first fit, every 500 fits, and
    the last are printed, because a v1.1 search can run for about 20 hours.
    """
    if type(workers) is not int or workers < 1:
        raise ContractViolation(f"workers must be a positive integer, not {workers!r}")
    from .v2_launch import _collect_with_progress

    if progress is not None:
        print(f"{progress}: starting {len(jobs)} fits", flush=True)
    if workers == 1:
        return cast(list[ResultRecord], _collect_with_progress(
            (_run_v11_job(job) for job in jobs), label=progress, total=len(jobs),
        ))
    from ..model.walkforward import _map_spawned

    return cast(list[ResultRecord], _collect_with_progress(
        _map_spawned(_run_v11_job, list(jobs), workers), label=progress, total=len(jobs),
    ))


def _v11_document(
    selection: V11Selection,
    registry: V11Registry,
    provider: DataProvider,
    bundle: LoadedBundle,
    expected: ExpectedContext,
    *,
    device: str,
    started_at_utc: str,
) -> dict[str, object]:
    """Neural stage union the four new cross rows, each id once. Pass 1 does not exist on v1.1."""
    runner = ProviderStagedRunner(provider=provider, device=device)
    cells: list[dict[str, object]] = []
    for item in registry.cells:
        cell = item.cell
        key = (item.horizon, item.supervision)
        fold_windows = {fold.fold_id: fold for fold in runner.fold_windows(item.horizon)}
        evaluations = evaluations_from_records(
            tuple(selection.neural_stage[key]) + tuple(selection.cross_new[key]),
            fold_windows,
            cell,
        )
        winner = selection.winners[key]
        profile, floor = _v11_profile(winner, item.head.candidate_id)
        cells.append({
            "cell_id": cell.cell_id,
            "horizon": item.horizon,
            "supervision": item.supervision,
            "candidate_id": winner,
            "head_id": item.head.candidate_id,
            "neural_id": profile,
            "lambda_weight": profile_lambda(profile, cell.supervision),
            "df_floor": floor,
            "trace": _trace_rows(evaluations),
        })
    return {
        "plan_digest": expected.plan_digest,
        "registry_digest": expected.registry_digest,
        "device": device,
        "development_run": selection.development_run,
        "started_at_utc": started_at_utc,
        "bundle": {"content_digest": bundle.manifest.content_digest},
        "selections": cells,
    }


def run_v11_validation(
    provider: DataProvider,
    registry: V11Registry,
    *,
    workers: int = V2_DEFAULT_WORKERS,
    device: str = "cuda",
    plan_digest: str = "",
    registry_digest: str = "",
    seconds_per_fit: float,
    selection_path: str | Path,
    freeze_path: str | Path,
    freeze_id: str,
    expected: ExpectedContext,
    mase_reference: MaseReference,
    bundle: LoadedBundle | None = None,
    bundle_out: str | Path | None = None,
    bundle_inputs: CanonicalInputs | None = None,
    bundle_records: Sequence[GraphRecord | PowerGraphRecord] | None = None,
    code_commit: str | None = None,
    project_root: str | Path | None = None,
    benchmarks: Sequence[BenchmarkFreeze] = (),
    allow_unregistered_device: bool = False,
    started_at_utc: str | None = None,
) -> V11Selection:
    """Neural stage at floor 30, retain baseline plus best other, then four new cross rows.

    Writes the power bundle when ``bundle_out`` is set, prints the fit count and
    hours before fitting, then writes the sealed selection, its receipt, and the
    freeze. Each cell prints when its neural stage and its floor-cross start,
    then the first fit, every 500 fits, and the last. A search can run for
    about 20 hours. ``workers`` above 1 spawns processes, the same path v2
    uses. The registered device is CUDA.
    """
    loaded = _prepare_power_bundle(
        bundle, bundle_out=bundle_out, bundle_inputs=bundle_inputs, bundle_records=bundle_records,
        code_commit=code_commit, project_root=project_root,
    )
    provider = _provider_for_power_validation(
        provider, loaded, allow_unregistered_device=allow_unregistered_device,
    )
    started = started_at_utc or _utc_now()
    n_fits = 0
    for item in registry.cells:
        n_fits += (len(item.neural_stage_ids) + 4) * len(VALIDATION_SEEDS) * len(provider.fold_ids(item.horizon))
    budget = report_v11_budget(seconds_per_fit=seconds_per_fit, n_fits=n_fits, workers=workers)
    print(
        "v1.1 budget before fitting: "
        f"fits={int(budget['fits'])} hours={budget['hours']:.6g} workers={int(budget['workers'])}"
    )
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
            (provider, device, cell, config_id, seed, fold_id)
            for config_id in item.neural_stage_ids
            for seed in VALIDATION_SEEDS
            for fold_id in fold_ids
        ]
        stage_records = tuple(_sorted_records(_dispatch_v11(
            jobs, workers=workers,
            progress=f"v1.1 h={item.horizon} {item.supervision} neural-stage",
        )))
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
            (provider, device, cell, config_id, seed, fold_id)
            for config_id in new_ids
            for seed in VALIDATION_SEEDS
            for fold_id in fold_ids
        ]
        new_records = tuple(_sorted_records(_dispatch_v11(
            new_jobs, workers=workers,
            progress=f"v1.1 h={item.horizon} {item.supervision} floor-cross",
        )))
        cross_new[key] = new_records
        new_eval = evaluations_from_records(new_records, fold_windows, cell)
        by_id = {row.candidate_id: row for row in stage_eval}
        by_id.update({row.candidate_id: row for row in new_eval})
        winners[key] = select_min_mse(tuple(by_id.values()))
    selection = V11Selection(
        plan_digest=plan_digest or expected.plan_digest,
        registry_digest=registry_digest or expected.registry_digest,
        device=device,
        neural_stage=neural_stage,
        cross_new=cross_new,
        winners=winners,
        development_run=allow_unregistered_device,
    )
    _commit_recorded_selection(
        _v11_document(selection, registry, provider, loaded, expected, device=device, started_at_utc=started),
        selection_path=selection_path, freeze_path=freeze_path, freeze_id=freeze_id,
        bundle=loaded, expected=expected, mase_reference=mase_reference, benchmarks=benchmarks,
        allow_unregistered_device=allow_unregistered_device,
    )
    return selection


def _lock_document(
    records: Sequence[ResultRecord],
    fold_windows: Mapping[int, FoldWindow],
    horizon: int,
) -> dict[str, object]:
    """Per-depth Pass 1 traces. The winner of each depth is that depth's minimum."""
    cell = Cell(horizon=horizon, supervision="cpi_only")
    evaluations = evaluations_from_records(records, fold_windows, cell)
    by_depth: dict[int, list[Evaluation]] = {}
    for item in evaluations:
        layers, _lr, _wd, _epochs = decode_pass1_id(item.candidate_id)
        by_depth.setdefault(layers, []).append(item)
    document: dict[str, object] = {}
    for depth, rows in sorted(by_depth.items()):
        if not any(item.complete for item in rows):
            continue
        document[str(depth)] = {
            "evaluations": [
                {
                    "candidate_id": item.candidate_id,
                    "loss": None if not math.isfinite(item.loss) else float(item.loss),
                    "complete": item.complete,
                }
                for item in rows
            ],
            "winner": select_min_mse(rows),
        }
    return document


def _v21_document(
    selection: V21Selection,
    registry: V2Registry,
    provider: DataProvider,
    bundle: LoadedBundle,
    expected: ExpectedContext,
    *,
    device: str,
    started_at_utc: str,
) -> dict[str, object]:
    """Pass 1 lock, Pass 2 at floor 30, and the floor cross. The cell trace omits Pass 1."""
    runner = ProviderStagedRunner(provider=provider, device=device)
    pass1: dict[str, object] = {}
    pass1_locks: dict[int, dict[str, object]] = {}
    cells: list[dict[str, object]] = []
    for (horizon, case), winner in sorted(selection.winners.items()):
        cell = Cell(horizon=horizon, supervision=case)  # type: ignore[arg-type]
        fold_windows = {fold.fold_id: fold for fold in runner.fold_windows(horizon)}
        if str(horizon) not in pass1:
            pass1_rows = selection.v2.pass1[horizon]
            pass1_locks[horizon] = _lock_document(pass1_rows, fold_windows, horizon)
            pass1[str(horizon)] = {
                "rows": _trace_rows(evaluations_from_records(
                    pass1_rows, fold_windows, Cell(horizon=horizon, supervision="cpi_only"),
                )),
                "lock": pass1_locks[horizon],
            }
        evaluations = evaluations_from_records(
            tuple(selection.v2.pass2[(horizon, case)]) + tuple(selection.floor_cross[(horizon, case)]),
            fold_windows,
            cell,
        )
        _layers, _lags, _hidden, _dropout, lam, floor = decode_pass2_id(winner)
        head, _floor30 = registry.cell_settings[(horizon, case)]
        cells.append({
            "cell_id": cell.cell_id,
            "horizon": horizon,
            "supervision": case,
            "candidate_id": winner,
            "head_id": head.candidate_id,
            "neural_id": winner,
            "lambda_weight": lam,
            "df_floor": floor,
            "lock": pass1_locks[horizon],
            "trace": _trace_rows(evaluations),
        })
    return {
        "plan_digest": expected.plan_digest,
        "registry_digest": expected.registry_digest,
        "device": device,
        "development_run": selection.v2.development_run,
        "started_at_utc": started_at_utc,
        "bundle": {"content_digest": bundle.manifest.content_digest},
        "pass1": pass1,
        "selections": cells,
    }


def _write_power_test_manifest(
    record: FreezeRecord,
    fold_ids: Mapping[int, Sequence[int]],
    screen_n_obs: Mapping[tuple[int, int], int],
    build_test_graph: Callable[[int, int, int], PowerGraphRecord],
    output_root: str | Path,
    *,
    cases: Sequence[str],
) -> dict[tuple[int, int, int], PowerGraphRecord]:
    """Gate on ``n_obs`` before any p-value, then build the 240-month graphs and write the manifest."""
    missing = [
        (horizon, fold_id)
        for horizon, folds in fold_ids.items()
        for fold_id in folds
        if (horizon, fold_id) not in screen_n_obs
    ]
    if missing:
        raise ContractViolation(f"screen n_obs is missing for {missing[:5]}")
    for horizon, folds in sorted(fold_ids.items()):
        report = feasibility_gate(tuple(screen_n_obs[(horizon, fold_id)] for fold_id in folds))
        if not report.runs:
            raise ContractViolation(
                f"horizon {horizon} median MDE {report.median_mde:.4f} is not below {report.mde_ceiling}"
            )
    rows: list[dict[str, object]] = []
    graphs: dict[tuple[int, int, int], PowerGraphRecord] = {}
    for horizon, folds in sorted(fold_ids.items()):
        floors = sorted({
            item.selected.df_floor
            for item in record.cells
            if item.cell.horizon == horizon and item.cell.supervision in cases
        })
        if not floors:
            raise ContractViolation(f"horizon {horizon} has no frozen cell for {list(cases)}")
        gate = feasibility_gate(tuple(screen_n_obs[(horizon, fold_id)] for fold_id in folds))
        by_fold = dict(zip(tuple(folds), gate.mde, strict=True))
        for fold_id in folds:
            for floor in floors:
                graph = build_test_graph(horizon, fold_id, floor)
                if not isinstance(graph, PowerGraphRecord) or (
                    graph.horizon, graph.fold_id, graph.floor
                ) != (horizon, fold_id, floor):
                    raise ContractViolation("test graph identity does not match the requested horizon, fold and floor")
                graphs[(horizon, fold_id, floor)] = graph
                gated = int(screen_n_obs[(horizon, fold_id)])
                tested = tuple(int(value) for value in graph.n_obs)
                if not tested or min(tested) < gated:
                    raise ContractViolation(
                        f"horizon {horizon} fold {fold_id} graph n_obs {tested} "
                        f"does not match the gated minimum n_obs {gated}"
                    )
                rows.append(power_test_graph_manifest_row(
                    graph, n_obs=gated, mde=by_fold[fold_id],
                ))
    root = Path(output_root)
    root.mkdir(parents=True, exist_ok=True)
    path = root / "power-test-graph-manifest.json"
    if path.exists():
        raise ContractViolation(f"{path} already exists")
    path.write_text(json.dumps(rows, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return graphs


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
    output_root: str | Path,
    screen_n_obs: Mapping[tuple[int, int], int],
    build_test_graph: Callable[[int, int, int], PowerGraphRecord],
    inputs_for_spec: Callable[[RunSpec], FoldInputs] | None = None,
    on_result: Callable[[WalkFit], None] | None = None,
) -> tuple[WalkFit, ...]:
    from .cli import expected_context
    from .oos import frozen_specs, run_frozen_matrix

    record = load_frozen(freeze_path)
    expected = expected_context(expect_path, variant=variant, v1_freeze_path=v1_freeze_path)
    require_frozen(record, expected)
    require_test_graph_access(record, expected)
    specs = frozen_specs(record, fold_ids, cases=cases, arms=arms)
    batches = batches_for_shared_inputs(specs)
    if len(batches) > 1 and inputs_for_spec is None:
        raise ContractViolation("different frozen floors or heads require inputs_for_spec")
    graphs = _write_power_test_manifest(
        record, fold_ids, screen_n_obs, build_test_graph, output_root, cases=cases,
    )

    def checked_inputs(spec: RunSpec) -> FoldInputs:
        key = (spec.horizon, spec.fold_id, spec.arm)
        inputs = inputs_for(key) if inputs_for_spec is None else inputs_for_spec(spec)
        horizon, fold_id, arm = key
        graph = graphs[(horizon, fold_id, spec.df_floor)]
        expected_graph = fold_graph_from_record(graph, inputs.node_ids)
        if (inputs.horizon, inputs.fold.fold_id, inputs.arm, inputs.df_floor) != (
            horizon, fold_id, arm, graph.floor
        ):
            raise ContractViolation("fitted inputs do not match the requested horizon, fold, arm and floor")
        # Arm 1 is the screened graph. Arm 4 is its rewire and Arm 5 is the empty graph,
        # so those inputs are not the Arm 1 edge list.
        if arm == "arm1" and (
            inputs.edge_index.tolist() != expected_graph.edge_index.tolist()
            or inputs.edge_type.tolist() != expected_graph.edge_type.tolist()
        ):
            raise ContractViolation("fitted inputs do not match the power test graph manifest")
        return inputs

    results: list[WalkFit] = []
    for batch in batches:
        representatives = {(spec.horizon, spec.fold_id, spec.arm): spec for spec in batch}

        def shared_inputs(
            key: RunKey, lookup: Mapping[RunKey, RunSpec] = representatives,
        ) -> FoldInputs:
            return checked_inputs(lookup[key])

        results.extend(run_frozen_matrix(
            batch, shared_inputs, record, expected,
            workers=workers, device=device, on_result=on_result,
        ))
    return tuple(results)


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
    output_root: str | Path,
    screen_n_obs: Mapping[tuple[int, int], int],
    build_test_graph: Callable[[int, int, int], PowerGraphRecord],
    inputs_for_spec: Callable[[RunSpec], FoldInputs] | None = None,
    on_result: Callable[[WalkFit], None] | None = None,
) -> tuple[WalkFit, ...]:
    """Gate and manifest graphs before fitting.

    Supply ``inputs_for_spec`` when cases freeze different floors or heads. It
    replaces ``inputs_for`` and receives one representative frozen spec per
    (horizon, fold, arm) in each batch sharing the same floor and head settings.
    """
    return _power_test(
        freeze_path, expect_path, fold_ids, inputs_for,
        cases=cases, arms=arms, workers=workers, device=device,
        v1_freeze_path=v1_freeze_path, variant=_POWER_VARIANT_V1,
        output_root=output_root, screen_n_obs=screen_n_obs, build_test_graph=build_test_graph,
        inputs_for_spec=inputs_for_spec, on_result=on_result,
    )


def run_v21_validation(
    provider: DataProvider,
    registry: V2Registry,
    *,
    workers: int = V2_DEFAULT_WORKERS,
    device: str = "cuda",
    plan_digest: str = "",
    registry_digest: str = "",
    seconds_per_fit: float,
    selection_path: str | Path,
    freeze_path: str | Path,
    freeze_id: str,
    expected: ExpectedContext,
    mase_reference: MaseReference,
    bundle: LoadedBundle | None = None,
    bundle_out: str | Path | None = None,
    bundle_inputs: CanonicalInputs | None = None,
    bundle_records: Sequence[GraphRecord | PowerGraphRecord] | None = None,
    code_commit: str | None = None,
    project_root: str | Path | None = None,
    benchmarks: Sequence[BenchmarkFreeze] = (),
    allow_unregistered_device: bool = False,
    started_at_utc: str | None = None,
    record_dir: str | Path | None = None,
) -> V21Selection:
    """Pass 1 + Pass 2 at floor 30, then two new floor rows at the Pass 2 winner.

    Prints the fit budget before fitting. Pass 1 is never in the final argmin.
    Floor-30 scores are reused, not refit. The floor-30 search and each
    floor-cross cell print when they start and how many fits have finished,
    because a search can run for about 20 hours. Writes the sealed selection,
    its receipt, and the freeze.
    """
    loaded = _prepare_power_bundle(
        bundle, bundle_out=bundle_out, bundle_inputs=bundle_inputs, bundle_records=bundle_records,
        code_commit=code_commit, project_root=project_root,
    )
    provider = _provider_for_power_validation(
        provider, loaded, allow_unregistered_device=allow_unregistered_device,
    )
    if record_dir is not None and not (
        isinstance(provider, RealDataProvider) and provider.inputs is loaded.inputs
    ):
        raise ContractViolation(
            "record_dir requires the bundle's canonical provider so stored records match the bundle digest"
        )
    if expected.variant is None or (expected.variant.network, expected.variant.screen) != ("v2", "power"):
        raise ContractViolation("v2.1 validation requires a power-screen v2 expected context")
    if expected.manifests is None or expected.manifests.code_digest != loaded.manifest.code_digest or (
        code_digest(Path(__file__).resolve().parents[3]) != loaded.manifest.code_digest
    ):
        raise ContractViolation("v2.1 bundle and expected context must match this source tree")
    prereg_digest = hashlib.sha256(
        (Path(__file__).resolve().parents[3] / "docs" / "preregistration.md").read_bytes()
    ).hexdigest()
    if ExperimentRun.FROZEN_PREREG_HASH is not None and prereg_digest != ExperimentRun.FROZEN_PREREG_HASH:
        raise ContractViolation("the pre-registration has changed from its frozen digest")
    if not allow_unregistered_device:
        if device != "cuda":
            raise ContractViolation("registered v2.1 validation requires CUDA")
        approved_registry = build_v21_registry(registry.cell_settings)
        if registry != approved_registry or v21_registry_digest(approved_registry) != expected.registry_digest:
            raise ContractViolation("the v2.1 registry differs from the approved search table")
        if expected.plan_digest != v2_search_plan().digest:
            raise ContractViolation("the v2.1 search plan differs from the approved plan")
        for horizon in registry.pass1_by_horizon:
            fold_ids = tuple(provider.fold_ids(horizon))
            if fold_ids != VALIDATION_FOLD_IDS:
                raise ContractViolation(f"horizon {horizon} must use the 40 registered validation folds")
            folds = tuple(provider.fold(horizon, fold_id) for fold_id in fold_ids)
            for fold in folds:
                actual_months = tuple(fold.month_ends[position].to_period("M") for position in fold.test_positions)
                registered_months = tuple(month + 3 * fold.fold_id for month in pd.period_range(
                    "2000-01", periods=3, freq="M",
                ))
                if actual_months != registered_months:
                    raise ContractViolation(f"horizon {horizon} fold {fold.fold_id} is not a registered quarter")
            scoring_membership(folds, horizon)
    _prepare_output_paths(selection_path, freeze_path)
    started = started_at_utc or _utc_now()
    n_folds = {horizon: len(provider.fold_ids(horizon)) for horizon in HORIZONS}
    n_pass2 = _pass2_new_fits(registry, n_folds)
    n_cross = sum(
        2 * len(VALIDATION_SEEDS) * n_folds[horizon]
        for horizon in HORIZONS
        for _case in ("cpi_only", "forecast_all")
    )
    budget = report_v21_budget(
        seconds_per_fit=seconds_per_fit, n_pass2=n_pass2, n_floor_cross=n_cross, workers=workers,
    )
    print(
        "v2.1 budget before fitting: "
        f"fits={int(budget['fits'])} pass1_fits={int(budget['pass1_fits'])} "
        f"pass2_fits={int(budget['pass2_fits'])} floor_cross_fits={int(budget['floor_cross_fits'])} "
        f"hours={budget['hours']:.6g} workers={int(budget['workers'])}"
    )
    store = (
        None
        if record_dir is None
        else JobRecordStore(
            record_dir,
            bundle_digest=loaded.manifest.content_digest,
            code_digest=loaded.manifest.code_digest,
            device_class=device_class_string(device),
        )
    )
    if store is None:
        v2 = _run_v2_search(
            provider, registry, workers=workers, device=device,
            plan_digest=plan_digest or expected.plan_digest,
            registry_digest=registry_digest or expected.registry_digest,
            pass1_epochs=V2_MAX_EPOCHS, checkpoints=V2_EPOCH_CHECKPOINTS,
            seconds_per_fit=seconds_per_fit,
            allow_unregistered_device=allow_unregistered_device,
        )
    else:
        v2 = _run_v2_search(
            provider, registry, workers=workers, device=device,
            plan_digest=plan_digest or expected.plan_digest,
            registry_digest=registry_digest or expected.registry_digest,
            pass1_epochs=V2_MAX_EPOCHS, checkpoints=V2_EPOCH_CHECKPOINTS,
            seconds_per_fit=seconds_per_fit,
            allow_unregistered_device=allow_unregistered_device,
            record_store=store,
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
        dispatched = (
            _dispatch(jobs, workers=workers, progress=f"v2.1 floor-cross h={horizon} {case}")
            if store is None
            else _dispatch(
                jobs, workers=workers, progress=f"v2.1 floor-cross h={horizon} {case}",
                record_store=store,
            )
        )
        collected = list(dispatched)
        records = tuple(_sorted_records(collected))  # type: ignore[arg-type]
        floor_cross[(horizon, case)] = records
        fold_windows = {fold.fold_id: fold for fold in runner.fold_windows(horizon)}
        pass2_eval = evaluations_from_records(v2.pass2[(horizon, case)], fold_windows, cell)
        cross_eval = evaluations_from_records(records, fold_windows, cell)
        winners[(horizon, case)] = v21_union_winner(pass2_eval, cross_eval)
    selection = V21Selection(v2=v2, floor_cross=floor_cross, winners=winners)
    _commit_recorded_selection(
        _v21_document(
            selection, registry, provider, loaded, expected, device=device, started_at_utc=started,
        ),
        selection_path=selection_path, freeze_path=freeze_path, freeze_id=freeze_id,
        bundle=loaded, expected=expected, mase_reference=mase_reference, benchmarks=benchmarks,
        allow_unregistered_device=allow_unregistered_device,
    )
    return selection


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
    output_root: str | Path,
    screen_n_obs: Mapping[tuple[int, int], int],
    build_test_graph: Callable[[int, int, int], PowerGraphRecord],
    inputs_for_spec: Callable[[RunSpec], FoldInputs] | None = None,
    on_result: Callable[[WalkFit], None] | None = None,
) -> tuple[WalkFit, ...]:
    """Gate and manifest graphs, then fit using the callback contract of ``run_v11_test``."""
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
        output_root=output_root, screen_n_obs=screen_n_obs, build_test_graph=build_test_graph,
        inputs_for_spec=inputs_for_spec, on_result=on_result,
    )


