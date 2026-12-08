"""Tasks 6a.0.1, 6a.2.1, 6a.2.2, 6a.2.6: the run matrix, the OOS fit loop, the λ contrast and seed ensembling.

One fit per (case, arm, horizon, fold, seed). ``cpi_only`` is λ = 0 and ``forecast_all``
is λ > 0 (PR-12.1); both run on the same folds, graphs and seeds, so the H2 contrast is
paired by construction. Every fit builds fresh modules from its spec, seeds Python,
NumPy and torch with the spec's seed (one of ``SEEDS`` in every fold), trains for the
fixed epoch budget with no validation input (PR-3.8, D-066), and keeps the attention and
embeddings at the origin step only (D-061). Bit-identical refits (PR-19.6) also need
``torch.use_deterministic_algorithms(True)`` and one thread; that is process state, so
the caller sets it and ``fit_one`` refuses to run without it. The AR and decomposition heads enter through ``FoldInputs.make_head``,
a factory, so a trained head never carries into the next fit; only ``build_joint_fold_inputs``
knows the two heads, and ``fit_one`` sees one module. The 2.2.2 harness in ``tests/shared/_walkforward.py`` drives mocks per
origin; this module fits the real model per fold.
"""
from __future__ import annotations

import copy
import functools
import gc
import hashlib
import itertools
import math
import multiprocessing
import os
import pickle
import re
import subprocess
import sys
import threading
import time
import traceback
from collections import defaultdict, deque
from collections.abc import Callable, Generator, Iterable, Iterator, Mapping, Sequence
from concurrent.futures import Future, ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from contextlib import closing
from dataclasses import dataclass, replace
from multiprocessing.queues import SimpleQueue
from pathlib import Path
from typing import Final, NamedTuple, TypeVar, cast

import numpy as np
import pandas as pd
import torch
from numpy.typing import NDArray
from torch import Tensor, nn
from torch.utils.data import DataLoader

from abacus_core.experiment_contracts import Forecast, last_label_eligible_origin
from abacus_core.model.aux_labels import AuxiliaryLabels
from abacus_core.model.dataset import Sample, WindowDataset
from abacus_core.model import device as device_path   # fit_one reaches start_fit/finish_fit through it: one patchable copy
from abacus_core.model.device import (  # noqa: F401  re-exported: the notebook and tests import them from here
    CUBLAS_CONFIGS, DEVICES, check_device, cuda_determinism, device_class, require_cuda_ready,
)
from abacus_core.model.decoder import ZERO_GRAPH_ARM as ZERO_GRAPH_ARM, STGNN, build_stgnn
from abacus_core.model.ar_skip import N_SHORT_LAGS, SD_WINDOW, ArHead, build_ar_design
from abacus_core.model.decomposition import (
    DecompHead, JointDesign, JointFitReport, JointTestRows, SpreadExclusion, build_joint_design, build_joint_test_rows,
    fit_fold_heads, linear_terms as joint_linear_terms,
)
from abacus_core.model.loss import TargetScale, fit_target_scale, label_mask, supervised_loss
from abacus_core.model.run_specs import (
    ARMS as ARMS, CASES as CASES, DF_FLOOR, DF_FLOORS, LAMBDA as LAMBDA, RunSpec as RunSpec,
    budget_hours as budget_hours, enumerate_runs as enumerate_runs, forecasts_test_period,
)
from abacus_core.model.tcn import DILATIONS_BY_HORIZON, KERNEL_SIZE, receptive_field
from abacus_core.model.tensors import FEATURE_NAMES, PanelTensor
from abacus_core.model.training import fit_fixed_epochs, make_optimizer
from abacus_core.seeding import SEEDS, SeedRecord, seed_everything
from abacus_core.timing import FoldWindow

MODEL_ID = "stgnn"
def _cuda_probe(_: int) -> float:
    return float(torch.ones(2, device="cuda").sum())


def cuda_preflight(device: str) -> None:
    """Run one real CUDA kernel in two spawned workers, so an unusable GPU fails before any work (D-080, D-083).

    ``torch.cuda.is_initialized`` is true only after torch's own lazy init, so it misses a context that
    ``cuInit`` created behind it (an NVML fallback, an earlier ``device_count`` call), and ``require_cuda_ready``
    shows only that a GPU is counted: neither shows that a worker can run a kernel (a driver older than the
    wheel's CUDA, a wheel without kernels for this GPU). Call it inside ``cuda_determinism``, before any
    other stage. A no-op for ``cpu``.
    """
    check_device(device)
    if device == "cpu":
        return

    try:
        sums = list(_map_spawned(_cuda_probe, [0, 1], 2))
    except WorkerSetupError as error:
        raise RuntimeError(f"a spawned worker could not start: {error}") from error
    except Exception as error:
        raise RuntimeError(f"a spawned worker could not run a CUDA kernel: {error}") from error
    if sums != [2.0, 2.0]:
        raise RuntimeError(f"a spawned CUDA worker computed the wrong sum: {sums}")


def _positions(sample: Sample) -> list[int]:
    return [int(p) for p in sample.origin.tolist()]


def _check_test_partition(fold: FoldWindow, positions: Sequence[int], exclusions: Sequence[SpreadExclusion]) -> None:
    """Forecast positions plus declared exclusions must partition the fold's test block, in fold order."""
    block = list(fold.test_positions)
    chosen, dropped = list(positions), [e.position for e in exclusions]
    if not chosen:
        raise ValueError("every test origin is excluded; a fit with no forecasts is not supported")
    if chosen != [p for p in block if p in set(chosen)]:
        raise ValueError("test positions must be unique, inside the test block and ordered as the fold")
    if len(set(dropped)) != len(dropped) or not set(dropped) <= set(block):
        raise ValueError("test exclusions must be unique and inside the test block")
    if set(chosen) & set(dropped) or set(chosen) | set(dropped) != set(block):
        raise ValueError("test positions plus declared exclusions must partition the fold's test block")
    if dropped != sorted(dropped):
        raise ValueError("test exclusions must be ordered by position")
    for exclusion in exclusions:
        if exclusion.month != fold.month_ends[exclusion.position].to_period("M"):
            raise ValueError(f"exclusion at position {exclusion.position} names the wrong month")


@dataclass(frozen=True)
class FoldInputs:
    """Everything one (horizon, fold) fit reads: full-batch train and test samples and the fold's graph.

    ``y`` is ``[B, K]`` with CPI first. ``make_head`` returns a fresh linear head (AR,
    decomposition, or both summed) mapping ``head_train``/``head_test`` rows to ``[B]``
    centred CPI terms, trained with the model under D-064's head groups.
    """

    fold: FoldWindow
    horizon: int
    arm: str
    node_ids: tuple[str, ...]
    train: Sample
    test: Sample
    target_nodes: tuple[int, ...]
    scale: TargetScale
    edge_index: Tensor
    edge_type: Tensor
    make_head: Callable[[], nn.Module] | None = None
    head_train: Tensor | None = None
    head_test: Tensor | None = None
    test_exclusions: tuple[SpreadExclusion, ...] = ()
    head_report: JointFitReport | None = None    # the joint OLS fit's rank record (D-058); None for headless inputs
    df_floor: int = DF_FLOOR                     # the caller's statement of the graph's residual-df floor; hashed, matched to the spec

    def __post_init__(self) -> None:
        if type(self.df_floor) is not int or self.df_floor not in DF_FLOORS:
            raise ValueError(f"df_floor must be one of {DF_FLOORS}")
        train_positions = _positions(self.train)
        if not train_positions:
            raise ValueError("there are no training samples")
        if not set(train_positions) <= set(self.fold.train_positions):
            raise ValueError("a training sample is not at one of the fold's training positions")
        if train_positions != [p for p in self.fold.train_positions if p in set(train_positions)]:
            raise ValueError("training samples must be unique and ordered as the fold")
        eligible = last_label_eligible_origin(self.fold, self.horizon)
        if any(self.fold.month_ends[p] > eligible for p in _positions(self.train)):
            raise ValueError("a training label reaches into the purge gap (PR-3.4)")
        _check_test_partition(self.fold, _positions(self.test), self.test_exclusions)
        for sample in (self.train, self.test):
            if sample.y.dim() != 2 or sample.y.shape[1] != len(self.target_nodes):
                raise ValueError("labels must be [B, K] with one column per target node")
        if (self.make_head is None) != (self.head_train is None) or (self.head_train is None) != (self.head_test is None):
            raise ValueError("make_head, head_train and head_test go together")
        if self.head_train is not None and self.head_test is not None and (
                self.head_train.shape[0] != self.train.x.shape[0] or self.head_test.shape[0] != self.test.x.shape[0]):
            raise ValueError("head features need one row per sample")


def _full_batch(panels: Mapping[int, PanelTensor], positions: Sequence[int], targets: Tensor, lookback: int) -> Sample:
    dataset = WindowDataset([(panels[p], p) for p in positions], targets, lookback)
    batch: Sample = next(iter(DataLoader(dataset, batch_size=len(dataset), shuffle=False)))
    return batch


def _fit_mask(table: Tensor, rows: Sequence[int], batch: Sample, nodes: Sequence[int]) -> Tensor:
    """D-052's mask on the month grid: a label counts at the selected rows only if it exists and its node is present."""
    mask = torch.zeros(table.shape, dtype=torch.bool)
    mask[list(rows)] = label_mask(batch.y_mask, batch.node_present, nodes)
    return mask


def build_fold_inputs(
    fold: FoldWindow,
    horizon: int,
    panels: Mapping[int, PanelTensor],
    targets: Tensor,
    target_nodes: Sequence[int],
    edge_index: Tensor,
    edge_type: Tensor,
    *,
    arm: str = "arm1",
    make_head: Callable[[], nn.Module] | None = None,
    head_features: Tensor | None = None,
    train_positions: Sequence[int] | None = None,
    test_positions: Sequence[int] | None = None,
    test_exclusions: Sequence[SpreadExclusion] = (),
    scale: TargetScale | None = None,
) -> FoldInputs:
    """Full-batch samples for one fold: every label-eligible training origin and every test origin.

    ``train_positions`` selects a nonempty, ordered subset of those training origins (the
    joint design's rows). ``test_positions`` plus ``test_exclusions`` must partition the
    fold's test block; by default the test positions are the block minus the exclusions. An
    exclusion may not name an origin whose CPI label is finite. ``scale``, when given, must
    equal the scale computed from the selected rows and D-052's mask; it is never an override.

    ``panels`` maps each origin position to the panel as known at that origin (D-044);
    ``targets`` is ``[months]`` or ``[months, K]`` on the same grid, CPI first, NaN where
    there is no label. ``arm`` names the graph arm the panels and edges belong to. The target scale is fitted on the purged training labels that
    D-052's mask admits. ``head_features`` is ``[months, P]`` on the same grid.
    """
    eligible = last_label_eligible_origin(fold, horizon)
    train = [p for p in fold.train_positions if fold.month_ends[p] <= eligible]
    if train_positions is not None:
        chosen = list(train_positions)
        if not chosen or chosen != [p for p in train if p in set(chosen)]:
            raise ValueError("train positions must be nonempty, unique, ordered and label-eligible in the training block")
        if not bool(torch.isfinite(targets.reshape(targets.shape[0], -1)[chosen, 0]).all()):
            raise ValueError("a selected training row has no finite CPI label")   # D-071: joint rows carry one
        train = chosen
    exclusions = tuple(sorted(test_exclusions, key=lambda e: e.position))
    test = list(test_positions) if test_positions is not None else [
        p for p in fold.test_positions if p not in {e.position for e in exclusions}]
    _check_test_partition(fold, test, exclusions)
    table = targets.reshape(targets.shape[0], -1)
    if any(bool(torch.isfinite(table[e.position, 0])) for e in exclusions):
        raise ValueError("a declared test exclusion has a finite CPI label")
    nodes = tuple(target_nodes)
    lookback = receptive_field(KERNEL_SIZE, DILATIONS_BY_HORIZON[horizon])
    train_batch = _full_batch(panels, train, table, lookback)
    test_batch = _full_batch(panels, test, table, lookback)
    computed = fit_target_scale(table, train, _fit_mask(table, train, train_batch, nodes))
    if scale is not None and not (torch.equal(scale.mean, computed.mean) and torch.equal(scale.scale, computed.scale)):
        raise ValueError("the supplied target scale is not the selected rows' scale under D-052's mask")
    head_train = head_test = None
    if head_features is not None:
        head_train, head_test = head_features[train], head_features[test]
    return FoldInputs(
        fold=fold, horizon=horizon, arm=arm, node_ids=panels[test[0]].node_ids, train=train_batch, test=test_batch,
        target_nodes=nodes, scale=computed, edge_index=edge_index,
        edge_type=edge_type, make_head=make_head, head_train=head_train, head_test=head_test,
        test_exclusions=exclusions,
    )


class _JointLinearHead(nn.Module):
    """The AR head and the decomposition head behind one ``[B, ar + spread]`` feature matrix.

    Both heads are registered children, so ``make_optimizer(..., linear_heads=(head,))`` puts every
    parameter in the head groups; nested intercepts keep names ending in ``bias``.
    """

    def __init__(self, ar_head: ArHead, decomp_head: DecompHead) -> None:
        super().__init__()
        self.ar_head, self.decomp_head = ar_head, decomp_head

    def forward(self, features: Tensor) -> Tensor:
        split = len(self.ar_head.names)
        # Contiguous, as fold_fit passes them: some x86 runners round nn.Linear differently on a strided slice.
        return joint_linear_terms(self.ar_head, self.decomp_head, features[:, :split].contiguous(),
                                  features[:, split:].contiguous())


def build_joint_fold_inputs(
    fold: FoldWindow,
    horizon: int,
    panels: Mapping[int, PanelTensor],
    targets: Tensor,
    target_nodes: Sequence[int],
    edge_index: Tensor,
    edge_type: Tensor,
    *,
    design: JointDesign,
    test_rows: JointTestRows,
    arm: str = "arm1",
    df_floor: int = DF_FLOOR,
) -> FoldInputs:
    """Fold inputs on the joint design's rows, with fresh joint OLS heads and their target scale.

    The training set is ``design.positions`` and the forecasts are ``test_rows.positions``, with
    ``test_rows.exclusions`` recorded. The scale and both heads come from one ``fit_fold_heads`` call
    on D-052's mask over the selected batches. ``make_head`` deep-copies the untrained OLS template,
    so no fit sees another's trained weights; it is a ``functools.partial``, not a closure, so the inputs
    pickle for a spawned worker. ``head_report`` carries that fit's rank and column count
    (D-058); a rank-deficient design is reported, not refused. Histories and OLS are the caller's and
    ``decomposition``'s. The test rows carry no horizon or lag, so a matrix built for another horizon or
    lag of the same width, or with its rows shuffled, cannot be detected here; only the row count is checked.
    """
    if design.horizon != horizon:
        raise ValueError("the joint design was built for a different horizon")
    if test_rows.ar_matrix.shape[1] != len(design.ar_names) or test_rows.spread_matrix.shape[1] != len(design.spread_names):
        raise ValueError("the test rows do not have the design's columns")
    n_test = len(test_rows.positions)
    if test_rows.ar_matrix.shape[0] != n_test or test_rows.spread_matrix.shape[0] != n_test:
        raise ValueError("the test rows need exactly one feature row per forecast position")
    rows, test = list(design.positions), list(test_rows.positions)
    draft = build_fold_inputs(
        fold, horizon, panels, targets, target_nodes, edge_index, edge_type, arm=arm, train_positions=rows,
        test_positions=test, test_exclusions=test_rows.exclusions)
    table = targets.reshape(targets.shape[0], -1)
    ar_head, decomp_head, report, scale = fit_fold_heads(design, table, _fit_mask(table, rows, draft.train, draft.target_nodes))
    template = _JointLinearHead(ar_head, decomp_head)
    grid = torch.full((table.shape[0], len(design.names)), math.nan)    # NaN off the selected rows, so an unwritten row shows
    for positions, ar, spread in ((rows, design.ar_matrix, design.spread_matrix),
                                  (test, test_rows.ar_matrix, test_rows.spread_matrix)):
        grid[positions] = torch.from_numpy(np.hstack([ar, spread])).float()
    inputs = build_fold_inputs(
        fold, horizon, panels, targets, target_nodes, edge_index, edge_type, arm=arm, train_positions=rows,
        test_positions=test, test_exclusions=test_rows.exclusions,
        make_head=functools.partial(copy.deepcopy, template), head_features=grid, scale=scale,
    )
    return replace(inputs, head_report=report, df_floor=df_floor)


def _with_auxiliary(
    fold: FoldWindow, horizon: int, panels: Mapping[int, PanelTensor], cpi: NDArray[np.float64], target_nodes: Sequence[int],
    auxiliary: AuxiliaryLabels,
) -> Tensor:
    """``[months, columns]`` targets: the CPI target in column 0 and the auxiliary labels after it."""
    if auxiliary.horizon != horizon:
        raise ValueError(f"the auxiliary labels are for horizon {auxiliary.horizon}, not {horizon}")
    if auxiliary.labels.shape[0] != len(fold.month_ends):
        raise ValueError(f"the auxiliary labels have {auxiliary.labels.shape[0]} rows, the fold has {len(fold.month_ends)}")
    nodes = panels[fold.test_positions[0]].node_ids
    named = tuple(nodes[i] for i in target_nodes)
    if named != auxiliary.node_ids:
        raise ValueError(f"the target nodes {named} are not the auxiliary labels' columns {auxiliary.node_ids}")
    first = auxiliary.labels[:, 0].double().numpy()
    both = np.isfinite(first) & np.isfinite(cpi)
    off = np.flatnonzero(both & ~np.isclose(first, cpi, rtol=1e-6, atol=1e-9))
    if off.size:
        raise ValueError(f"the auxiliary labels' CPI column differs from the CPI target at month {fold.month_ends[off[0]]:%Y-%m}")
    return torch.cat([torch.tensor(cpi)[:, None], auxiliary.labels[:, 1:].double()], dim=1)


def build_joint_fold_inputs_from_histories(
    fold: FoldWindow,
    horizon: int,
    panels: Mapping[int, PanelTensor],
    target_frames: Mapping[int, pd.DataFrame],
    target_nodes: Sequence[int],
    edge_index: Tensor,
    edge_type: Tensor,
    *,
    cpi_histories: Mapping[int, pd.Series[float]],
    component_histories: Mapping[int, Mapping[str, pd.Series[float]]],
    lag_months: int,
    arm: str = "arm1",
    n_short_lags: int = N_SHORT_LAGS,
    sd_window: int = SD_WINDOW,
    df_floor: int = DF_FLOOR,
    auxiliary: AuxiliaryLabels | None = None,
) -> FoldInputs:
    """The AR design, joint design and test rows for one (fold, horizon), then ``build_joint_fold_inputs``.

    ``n_short_lags`` and ``sd_window`` set the AR head's columns; ``df_floor`` records the floor the
    caller's graph was screened at. ``fit_one`` refuses a spec whose head or floor differs.

    ``target_frames`` maps each horizon to its CPI target table (``target_value``,
    ``target_known_at``). The labels, their publication dates and the target tensor all come from
    ``target_frames[horizon]``, and the three builders take this call's one ``horizon`` and
    ``lag_months``, so the design, labels and rows cannot disagree on either. A horizon missing from
    ``target_frames`` raises. A ``FoldWindow`` carries no horizon, so the caller must pass the fold built
    for ``horizon``; a fold of another horizon is accepted and fitted with the wrong purge and embargo.

    ``auxiliary`` is the approved label table (CPI first, then the auxiliary nodes). Column 0 of the
    targets stays the CPI from ``target_frames[horizon]``, so a fit with every auxiliary column masked
    is bit-identical to one without the table (D-062); columns 1.. are ``auxiliary.labels[:, 1:]``, and
    its NaN cells are unscored. The table must be for this horizon, have one row per fold month, name
    exactly the panel nodes at ``target_nodes`` in that order, and agree with the CPI target wherever both
    are finite; any other table raises, since none of these shows up in a column count.
    """
    if horizon not in target_frames:
        raise ValueError(f"there is no target frame for horizon {horizon}")
    frame = target_frames[horizon]
    values = frame["target_value"].to_numpy(dtype=float)
    targets = torch.tensor(values)
    if auxiliary is not None:
        targets = _with_auxiliary(fold, horizon, panels, values, target_nodes, auxiliary)
    labels = values.tolist()
    ar_design = build_ar_design(
        cpi_histories, fold=fold, horizon=horizon, labels=labels,
        label_known_at=list(pd.DatetimeIndex(frame["target_known_at"])), lag_months=lag_months,
        n_short_lags=n_short_lags, sd_window=sd_window)
    design = build_joint_design(ar_design, component_histories, lag_months=lag_months)
    test_rows = build_joint_test_rows(
        design, cpi_histories, component_histories, fold=fold, labels=labels, lag_months=lag_months)
    return build_joint_fold_inputs(
        fold, horizon, panels, targets, target_nodes, edge_index, edge_type,
        design=design, test_rows=test_rows, arm=arm, df_floor=df_floor)


def inputs_digest(inputs: FoldInputs, *, initial_head_state: Mapping[str, Tensor] | None = None) -> str:
    """SHA-256 over everything a fit reads from its inputs: samples, scale, graph, targets, head and exclusions.

    ``initial_head_state`` is the head's state dict before any optimisation: headed inputs need it and
    headless inputs refuse it, so a caller cannot leave the coefficients out. Hashing never calls the head factory.
    """
    if (inputs.make_head is None) != (initial_head_state is None):
        raise ValueError("initial head state goes with a head factory, and only with one")
    digest = hashlib.sha256()
    digest.update(repr((inputs.arm, inputs.horizon, inputs.fold.fold_id, inputs.node_ids, inputs.target_nodes,
                        inputs.make_head is not None, inputs.df_floor)).encode())
    digest.update(repr([(e.position, str(e.month), e.reason, e.detail) for e in inputs.test_exclusions]).encode())
    for name, value in sorted((initial_head_state or {}).items()):
        digest.update(repr((name, value.dtype, tuple(value.shape))).encode())
        digest.update(value.detach().cpu().numpy().tobytes())
    tensors = [*inputs.train, *inputs.test, *inputs.scale, inputs.edge_index, inputs.edge_type]
    tensors += [t for t in (inputs.head_train, inputs.head_test) if t is not None]
    for tensor in tensors:
        digest.update(repr((tensor.dtype, tuple(tensor.shape))).encode())
        digest.update(tensor.detach().contiguous().numpy().tobytes())
    return digest.hexdigest()


def build_model(spec: RunSpec, inputs: FoldInputs) -> STGNN:
    """A fresh ST-GNN for ``spec``; seed torch first for a reproducible start."""
    return build_stgnn(
        network=spec.network,
        in_features=len(FEATURE_NAMES),
        horizon=spec.horizon,
        hidden=spec.hidden,
        dropout=spec.dropout,
        target_nodes=inputs.target_nodes,
        scale=inputs.scale,
        arm=spec.arm,
        lags=spec.lags,
        rgat_layers=spec.rgat_layers,
    )


class FitResult(NamedTuple):
    spec: RunSpec
    forecasts: tuple[Forecast, ...]      # one per test origin, CPI in raw units
    losses: tuple[float, ...]            # training loss per epoch
    h0: Tensor                           # [n_test, N, H] encoder output at the origin step
    attention: tuple[Tensor, ...]        # one [n_test, E] per R-GAT layer at the origin step; () under Arm 5
    embeddings: tuple[Tensor, ...]       # h¹, h² as [n_test, N, H] at the origin step; () under Arm 5
    edge_index: Tensor                   # [2, E], so attention can be read without the fold's inputs
    edge_type: Tensor                    # [E]
    node_ids: tuple[str, ...]
    inputs_digest: str                   # inputs_digest(inputs): the data, graph and head this fit read
    seed_record: SeedRecord
    wall_seconds: float
    device: str = "cpu"                                 # where the fit ran; part of the run identity
    peak_device_bytes: int = 0                          # torch.cuda.max_memory_allocated() for a cuda fit; 0 on cpu
    device_class: dict[str, str | None] | None = None   # what the fit ran on; recorded, never hashed
    test_exclusions: tuple[SpreadExclusion, ...] = ()   # declared test origins not forecast
    head_report: JointFitReport | None = None           # the joint OLS start's rank and column count; not in the digest


def _on(sample: Sample, device: torch.device) -> Sample:
    return Sample(*(t.to(device) for t in sample))


def fit_one(spec: RunSpec, inputs: FoldInputs, *, device: str = "cpu", freeze_digest: str | None = None) -> FitResult:
    """Fit one fresh model on the fold's training block, then forecast its test origins.

    The model and head are built on the CPU so every device starts from the same initial weights,
    then moved; ``inputs`` stay on the CPU (``inputs_digest`` reads them there) and the fit works on
    per-fit copies. A ``cuda`` fit refuses to run unless ``require_cuda_ready`` holds, checks that the
    parameters really sit on the GPU, and records the peak allocation, which must be positive.
    ``wall_seconds`` starts after CUDA's context is created (``reset_peak_memory_stats`` triggers it), so
    it excludes that one-off cost but includes a worker's first-fit cuBLAS and cuDNN load; a k-sweep should read
    the median fit time, not the mean. A fold that forecasts 2010-01 or later fits only when given a ``freeze_digest``; ``fit_one`` checks that one is
    present and well formed, not that it names a verified freeze. Verification is ``tuning.oos.run_frozen_matrix``'s
    (``require_frozen``), which passes the digest down; ``None`` refuses rather than skips.
    """
    check_device(device)
    if (spec.horizon, spec.fold_id, spec.arm) != (inputs.horizon, inputs.fold.fold_id, inputs.arm):
        raise ValueError("the spec's horizon, fold and arm do not match the inputs")
    if spec.df_floor != inputs.df_floor:
        raise ValueError(f"the spec's df floor {spec.df_floor} is not the floor {inputs.df_floor} the graph was screened at")
    if forecasts_test_period(inputs.fold):
        if freeze_digest is None:
            raise ValueError("a test-period fold fits only from a verified freeze (PR-3.12); use tuning.oos.run_frozen_matrix")
        if not (isinstance(freeze_digest, str) and re.fullmatch(r"[0-9a-f]{64}", freeze_digest)):
            raise ValueError(f"freeze_digest must be a lowercase SHA-256 hex digest, got {freeze_digest!r}")
    if torch.get_num_threads() != 1:
        raise RuntimeError("fit_one needs one torch thread; the thread count changes the forecasts (PR-19.6)")
    if not torch.are_deterministic_algorithms_enabled() or torch.is_deterministic_algorithms_warn_only_enabled():
        raise RuntimeError("fit_one needs torch.use_deterministic_algorithms(True) without warn_only (PR-19.6)")
    target = device_path.start_fit(device)
    started = time.perf_counter()
    _, record = seed_everything(spec.seed)
    torch.manual_seed(spec.seed)
    model = build_model(spec, inputs)
    head = inputs.make_head() if inputs.make_head is not None else None
    wanted = (spec.short_lag_count, spec.volatility_window)
    ar_heads = [m for m in head.modules() if isinstance(m, ArHead)] if head is not None else []
    if len(ar_heads) > 1:
        raise ValueError(f"the inputs' head holds {len(ar_heads)} AR heads; the spec names one")
    if ar_heads:
        ar_head = ar_heads[0]
        if ar_head.horizon != spec.horizon:
            raise ValueError(f"the inputs' AR head was built for horizon {ar_head.horizon}, not {spec.horizon}")
        if (ar_head.n_short_lags, ar_head.sd_window) != wanted:
            raise ValueError(f"the spec's AR head {wanted} is not the inputs' head "
                             f"({ar_head.n_short_lags}, {ar_head.sd_window})")
    elif wanted != (N_SHORT_LAGS, SD_WINDOW):
        holder = f"the inputs' {type(head).__name__}" if head is not None else "the headless inputs"
        raise ValueError(f"the spec asks for AR head {wanted} but {holder} has no AR head")
    heads = (head,) if head is not None else ()
    initial_head_state = {k: v.detach().clone() for k, v in head.state_dict().items()} if head is not None else None
    for module in (model, *heads):
        module.to(target)
    device_path.require_on_gpu(device, (model, *heads))
    edge_index, edge_type = inputs.edge_index.to(target), inputs.edge_type.to(target)
    scale = TargetScale(*(t.to(target) for t in inputs.scale))
    head_train = inputs.head_train.to(target) if inputs.head_train is not None else None
    head_test = inputs.head_test.to(target) if inputs.head_test is not None else None

    def linear_terms(features: Tensor | None) -> Tensor | None:
        if head is None or features is None:
            return None
        terms: Tensor = head(features)
        return terms.reshape(-1)

    train, test = _on(inputs.train, target), _on(inputs.test, target)
    mask = label_mask(train.y_mask, train.node_present, inputs.target_nodes)
    n_aux = len(inputs.target_nodes) - 1

    def step() -> Tensor:
        out = model(train.x, edge_index, edge_type, linear_terms(head_train))
        return supervised_loss(out.pred, train.y, mask, scale, lam=spec.lam, n_aux=n_aux)

    optimizer = make_optimizer(model, linear_heads=heads, lr=spec.lr, weight_decay=spec.weight_decay)
    losses = fit_fixed_epochs([model, *heads], step, optimizer, spec.epochs)
    for module in (model, *heads):
        module.eval()
    with torch.no_grad():
        out = model(test.x, edge_index, edge_type, linear_terms(head_test))
    positions = _positions(inputs.test)
    if out.pred.shape[0] != len(positions):
        raise RuntimeError("the model returned a different number of predictions than test samples")
    forecasts = tuple(
        Forecast(fold=inputs.fold, origin=origin, horizon=spec.horizon,
                 target_date=origin + pd.offsets.MonthEnd(spec.horizon),
                 model_id="stgnn-v2" if spec.network == "v2" else MODEL_ID, arm=spec.arm,
                 seed=spec.seed, value=float(value), target_object=Forecast.FROZEN_TARGET_OBJECT)
        for origin, value in ((inputs.fold.month_ends[p], v) for p, v in zip(positions, out.pred[:, 0].tolist()))
    )
    peak = device_path.finish_fit(device, (model, *heads))
    return FitResult(
        spec=spec, forecasts=forecasts, losses=tuple(losses),
        h0=out.h0[:, -1].clone().cpu(),   # a view keeps all T steps
        attention=tuple(a[:, -1].clone().cpu() for a in out.attention),
        embeddings=tuple(e[:, -1].clone().cpu() for e in out.embeddings),
        edge_index=inputs.edge_index, edge_type=inputs.edge_type, node_ids=inputs.node_ids,
        inputs_digest=inputs_digest(inputs, initial_head_state=initial_head_state), seed_record=record,
        wall_seconds=time.perf_counter() - started, device=device, peak_device_bytes=peak,
        device_class=device_class(device),
        test_exclusions=inputs.test_exclusions, head_report=inputs.head_report,
    )


RunKey = tuple[int, int, str]
_T = TypeVar("_T")
_R = TypeVar("_R")
_forked_fn: Callable[[object], object] | None = None


class WorkerError(RuntimeError):
    """A worker's exception that could not be re-raised as itself; carries its type name, message and traceback."""


class WorkerSetupError(RuntimeError):
    """A spawned worker refused to start because its settings differ from the parent's."""


def _outcome(call: Callable[[], object]) -> bytes:
    """Run ``call`` in a worker and return plain pickle bytes: its result, or the exception it raised.

    The pool's own exception pickling rebuilds ``type(error)(*error.args)``, which fails for an exception whose
    ``__init__`` takes other arguments and double-wraps one that adds a prefix. So the exception travels only if it
    round-trips to an equal one; otherwise it travels as its type name, message and traceback.
    """
    try:
        return pickle.dumps((True, call()))
    except Exception as error:  # noqa: BLE001  # slop-ok: swallowed-exception transports any worker exception back to parent via pickle
        text = traceback.format_exc()
        try:
            same = pickle.loads(pickle.dumps(error))  # noqa: S301  # round-trips exception just pickled in this process
            carried = same if type(same) is type(error) and str(same) == str(error) else None
        except Exception:  # noqa: BLE001  # slop-ok: swallowed-exception fallback to WorkerError text when custom exception reducer fails
            carried = None
        return pickle.dumps((False, carried, f"{type(error).__qualname__}: {error}", text))


def _unwrap(payload: bytes) -> object:
    ok, value, *failure = pickle.loads(payload)
    if ok:
        return value
    if value is not None:
        raise value from WorkerError(failure[1])   # the worker-side stack, which the exception itself does not carry
    raise WorkerError(f"{failure[0]}\n{failure[1]}")


def _call_forked_fn(item: object) -> bytes:
    if _forked_fn is None:
        raise RuntimeError("no function was handed to this worker")
    # A child that forks after the parent started torch's OpenMP team hangs in its first threaded op.
    torch.set_num_threads(1)
    # Plain pickle bytes: the pool's own pickler would pass tensors through /dev/shm, which
    # Docker caps at 64 MB by default and which the caller holds for as long as it keeps them.
    return _outcome(lambda: _forked_fn(item))


def _exit_with_parent(parent_pid: int) -> None:
    while True:
        time.sleep(PARENT_WATCH_SECONDS)
        if os.getppid() != parent_pid:   # the parent is gone and this process was re-parented
            os._exit(1)


def _start_forked_worker(parent_pid: int) -> None:
    threading.Thread(target=_exit_with_parent, args=(parent_pid,), daemon=True).start()


def _stop_pool(pool: ProcessPoolExecutor, *, abort: bool) -> None:
    """Shut a pool down; on ``abort`` cancel what is queued and terminate the workers that are still running."""
    if not abort:
        pool.shutdown(wait=True)
        return
    workers = list(getattr(pool, "_processes", {}).values())   # ponytail: private attribute; the public API cannot kill a running task
    pool.shutdown(wait=False, cancel_futures=True)
    for process in workers:
        process.terminate()
    for process in workers:
        process.join(timeout=30)


def map_forked(fn: Callable[[_T], _R], items: Iterable[_T], workers: int, *, device: str = "cpu") -> Generator[_R, None, None]:
    """``fn(item)`` for every item, in order; ``workers > 1`` runs them in forked processes.

    Fork, not spawn: ``fn`` reaches the workers by inheritance, never by pickling, so it may
    be a closure, and the notebook's export is not re-run in each worker. Items and results
    are pickled as plain bytes, never through shared memory. Workers inherit the caller's
    torch settings except the thread count, which is 1 (an inherited OpenMP team would hang a child
    that used torch). A worker's exception re-raises here as itself, or as a ``WorkerError`` that keeps its
    type name, message and traceback. ``device="cuda"`` with ``workers > 1`` raises: once the parent has run any CPU
    backward, the autograd engine has queried CUDA and a forked child cannot initialise it, and torch
    does not report that, so CUDA workers are spawned by ``run_matrix`` instead (D-083). Closing the iterator,
    or an error, terminates the workers, and a worker exits if the parent dies.
    """
    if type(workers) is not int or workers < 1:
        raise ValueError("workers must be a positive integer")
    check_device(device)
    if device == "cuda" and workers > 1:
        raise RuntimeError("forked workers cannot use CUDA; run_matrix starts CUDA workers with spawn (D-083)")
    if workers == 1:
        yield from map(fn, items)
        return
    global _forked_fn
    _forked_fn = cast(Callable[[object], object], fn)   # set before the workers fork, so they inherit it
    gc.freeze()   # the collector would otherwise write to, and so copy, every inherited object in every worker
    pool = ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("fork"),
                               initializer=_start_forked_worker, initargs=(os.getpid(),))
    finished = False
    try:
        for payload in pool.map(_call_forked_fn, items):
            yield cast(_R, _unwrap(payload))
        finished = True
    finally:
        _stop_pool(pool, abort=not finished)
        gc.unfreeze()
        _forked_fn = None


# PYTHONHASHSEED is compared as set-or-unset only: when the parent leaves it unset, a spawned worker draws its own
# hash secret (a forked one shares the parent's). No fit reads str-hash order (its sets hold ints), so this is
# recorded here, not enforced.
SPAWN_ENV = ("CUBLAS_WORKSPACE_CONFIG", "PYTORCH_NVML_BASED_CUDA_CHECK", "PYTHONHASHSEED")
PARENT_WATCH_SECONDS = 1.0
# One spawned task is one (horizon, fold, arm) group: up to 10 fits, about 1 s each on a GPU and 8 s on a CPU.
# An hour is over 300x a GPU group and 40x a CPU one, so only a wedged fit reaches it.
GROUP_TIMEOUT_SECONDS = 3600.0


@dataclass(frozen=True)
class _WorkerSettings:
    """The process state a fit reads, which a spawned worker does not inherit (``env`` it does, and checks)."""

    deterministic: tuple[bool, bool]            # use_deterministic_algorithms, warn_only
    threads: int
    matmul_precision: str
    matmul_tf32: bool
    cudnn: tuple[bool, bool, bool]              # allow_tf32, benchmark, deterministic
    env: dict[str, str | None]


def _worker_settings() -> _WorkerSettings:
    cudnn = torch.backends.cudnn
    return _WorkerSettings(
        deterministic=(torch.are_deterministic_algorithms_enabled(), torch.is_deterministic_algorithms_warn_only_enabled()),
        threads=torch.get_num_threads(), matmul_precision=torch.get_float32_matmul_precision(),
        matmul_tf32=torch.backends.cuda.matmul.allow_tf32, cudnn=(cudnn.allow_tf32, cudnn.benchmark, cudnn.deterministic),
        env={name: os.environ.get(name) for name in SPAWN_ENV})


def _init_spawned_worker(settings: _WorkerSettings) -> None:
    """Set every flag a fit reads to the parent's value, then refuse to run if anything still differs."""
    torch.use_deterministic_algorithms(settings.deterministic[0], warn_only=settings.deterministic[1])
    torch.set_num_threads(settings.threads)
    torch.set_float32_matmul_precision(settings.matmul_precision)
    torch.backends.cuda.matmul.allow_tf32 = settings.matmul_tf32
    cudnn = torch.backends.cudnn
    cudnn.allow_tf32, cudnn.benchmark, cudnn.deterministic = settings.cudnn
    for name in SPAWN_ENV:
        if os.environ.get(name) != settings.env[name]:
            raise RuntimeError(f"a spawned worker sees {name}={os.environ.get(name)!r}, the parent {settings.env[name]!r}")
    if _worker_settings() != settings:
        raise RuntimeError("a spawned worker's torch settings differ from the parent's")


def _spawn_reruns_main() -> bool:
    """Whether a spawned child would re-run ``__main__``, as ``multiprocessing.spawn`` decides it.

    A script run as ``python file.py`` (the notebook export under ``verify-local.sh``) is re-run in
    every worker; a kernel, ``python -c`` and ``python -m pkg`` (a ``__main__`` submodule) are not.
    """
    main = sys.modules["__main__"]
    name = getattr(getattr(main, "__spec__", None), "name", None)
    if name is not None:
        return not (name == "__main__" or name.endswith(".__main__"))
    return getattr(main, "__file__", None) is not None


_WORKER_GPUS_ENV: Final = "ABACUS_WORKER_GPUS"
_MPS_PIPE_PREFIX_ENV: Final = "ABACUS_MPS_PIPE_PREFIX"
_NO_SHARED: Final = object()
_init_error: str | None = None
_worker_shared: object = _NO_SHARED
_worker_gpu_id: str | None = None
_worker_gpu_uuid: str | None = None


def _worker_gpu_ids() -> tuple[str, ...] | None:
    raw = os.environ.get(_WORKER_GPUS_ENV)
    if raw is None or not raw.strip():
        return None
    ids: list[str] = []
    for part in raw.split(","):
        token = part.strip()
        if not token or not (token.isascii() and token.isdigit()):
            raise ValueError(f"{_WORKER_GPUS_ENV} entry {part!r} must be a non-negative integer GPU id")
        ids.append(token)
    return tuple(ids)


def _check_worker_gpus_against_visible(gpu_ids: tuple[str, ...] | None) -> None:
    if gpu_ids is None:
        return
    raw_visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if raw_visible is None:
        return
    visible = {part.strip() for part in raw_visible.split(",") if part.strip()}
    outside = tuple(gpu_id for gpu_id in gpu_ids if gpu_id not in visible)
    if outside:
        raw_worker_gpus = os.environ.get(_WORKER_GPUS_ENV, "")
        raise ValueError(
            f"{_WORKER_GPUS_ENV}={raw_worker_gpus!r} includes GPU id(s) {outside} "
            f"outside inherited CUDA_VISIBLE_DEVICES={raw_visible!r}"
        )


def _mps_pipe_prefix(*, has_worker_gpus: bool) -> str | None:
    raw = os.environ.get(_MPS_PIPE_PREFIX_ENV)
    if raw is None or not raw.strip():
        return None
    if not has_worker_gpus:
        raise ValueError(f"{_MPS_PIPE_PREFIX_ENV} requires {_WORKER_GPUS_ENV} to be set")
    return raw.strip()


def _pipe_dir_matches_gpu(pipe_dir: str, gpu_id: str) -> bool:
    match = re.search(r"([0-9]+)$", pipe_dir.rstrip("/"))
    return match is not None and match.group(1) == gpu_id


def _pin_worker_gpu(gpu_id: str, mps_pipe_prefix: str | None) -> None:
    """Bind this worker to one GPU (and optional per-GPU MPS pipe) before CUDA initialises."""
    if torch.cuda.is_initialized():  # type: ignore[no-untyped-call]
        raise RuntimeError("CUDA was already initialised before worker GPU pinning")
    raw_existing = os.environ.get("CUDA_MPS_PIPE_DIRECTORY")
    existing_pipe = raw_existing.strip() if raw_existing and raw_existing.strip() else None
    if mps_pipe_prefix is not None:
        expected_pipe = f"{mps_pipe_prefix}{gpu_id}"
        if existing_pipe is not None and existing_pipe.rstrip("/") != expected_pipe.rstrip("/"):
            raise RuntimeError(
                f"CUDA_MPS_PIPE_DIRECTORY={existing_pipe!r} does not match GPU id {gpu_id!r} "
                f"(expected {expected_pipe!r})"
            )
        if not _pipe_dir_matches_gpu(expected_pipe, gpu_id):
            raise RuntimeError(
                f"MPS pipe directory {expected_pipe!r} does not match GPU id {gpu_id!r}"
            )
        os.environ["CUDA_MPS_PIPE_DIRECTORY"] = expected_pipe
    elif existing_pipe is not None and not _pipe_dir_matches_gpu(existing_pipe, gpu_id):
        raise RuntimeError(
            f"CUDA_MPS_PIPE_DIRECTORY={existing_pipe!r} does not match GPU id {gpu_id!r}"
        )
    use_mps = mps_pipe_prefix is not None or existing_pipe is not None
    os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    # Per-GPU MPS daemons launch with CUDA_VISIBLE_DEVICES=i and remap their GPU to client ordinal 0.
    os.environ["CUDA_VISIBLE_DEVICES"] = "0" if use_mps else gpu_id


def _spawned_shared() -> object:
    """Return the one-time shared object handed to this spawned worker."""
    if _worker_shared is _NO_SHARED:
        raise RuntimeError("no shared object was handed to this spawned worker")
    return _worker_shared


def _query_gpu_uuid_nvidia_smi(gpu_ref: str) -> str | None:
    try:
        done = subprocess.run(
            ["nvidia-smi", "-i", gpu_ref, "--query-gpu=uuid", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            check=False,
            timeout=5.0,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if done.returncode != 0:
        return None
    for line in done.stdout.splitlines():
        token = line.strip().removeprefix("GPU-")
        if token:
            return token
    return None


def _normalize_gpu_uuid(raw: str) -> str:
    text = raw.strip()
    if text[:4].upper() == "GPU-":
        text = text[4:]
    return text.lower()


def _resolve_worker_gpu_uuid(gpu_ref: str, *, mps_active: bool) -> str | None:
    """Read the actual GPU UUID from torch; under MPS cross-check against ``nvidia-smi -i <gpu_ref>``."""
    actual: str | None = None
    if torch.cuda.is_available():
        try:
            raw_uuid = getattr(torch.cuda.get_device_properties(0), "uuid", None)
            if raw_uuid is not None:
                text = str(raw_uuid).strip()
                if text:
                    actual = text
        except (RuntimeError, AssertionError, AttributeError):
            actual = None
    if actual is None:
        fallback = _query_gpu_uuid_nvidia_smi(gpu_ref)
        return f"GPU-{_normalize_gpu_uuid(fallback)}" if fallback is not None else None
    actual_norm = _normalize_gpu_uuid(actual)
    if mps_active:
        expected = _query_gpu_uuid_nvidia_smi(gpu_ref)
        if expected is not None:
            expected_norm = _normalize_gpu_uuid(expected)
            if actual_norm != expected_norm:
                raise WorkerSetupError(
                    f"worker on GPU {gpu_ref} reports UUID {actual_norm}, expected {expected_norm}"
                )
            return f"GPU-{expected_norm}"
    return f"GPU-{actual_norm}"


def _worker_gpu_metadata(device: str) -> tuple[int | None, str | None]:
    """Return ``(gpu_index, gpu_uuid)`` for this worker after pinning, or ``(None, None)`` on CPU."""
    global _worker_gpu_uuid  # noqa: PLW0603  # per-process worker GPU UUID cache set once per worker
    if device != "cuda":
        return None, None
    gpu_index: int | None
    gpu_ref: str
    if _worker_gpu_id is not None:
        gpu_index = int(_worker_gpu_id)
        gpu_ref = _worker_gpu_id
    else:
        visible = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
        if not visible:
            gpu_index = 0
            gpu_ref = "0"
        else:
            first = visible.split(",")[0].strip()
            gpu_index = int(first) if (first.isascii() and first.isdigit()) else None
            gpu_ref = first or "0"
    if _worker_gpu_id is not None and _worker_gpu_uuid is not None:
        return gpu_index, _worker_gpu_uuid
    mps_active = bool(os.environ.get("CUDA_MPS_PIPE_DIRECTORY", "").strip())
    uuid_str = _resolve_worker_gpu_uuid(gpu_ref, mps_active=mps_active)
    if _worker_gpu_id is not None and uuid_str is not None:
        _worker_gpu_uuid = uuid_str
    return gpu_index, uuid_str


def _worker_mps_metadata() -> tuple[str | None, bool]:
    """Return ``(mps_pipe, mps_pipe_live)`` observed inside this worker at fit time."""
    raw_pipe = os.environ.get("CUDA_MPS_PIPE_DIRECTORY")
    if raw_pipe is None or not raw_pipe.strip():
        return None, False
    pipe_dir = raw_pipe.strip()
    control = Path(pipe_dir) / "control"
    try:
        live = control.exists() and not control.is_dir()
    except OSError:
        live = False
    return pipe_dir, live


def _start_spawned_worker(
    settings: _WorkerSettings,
    parent_pid: int,
    gpu_queue: SimpleQueue[str] | None = None,
    mps_pipe_prefix: str | None = None,
    shared_payload: bytes | None = None,
) -> None:
    """Pool initializer: die with the parent, pin GPU if requested, adopt settings, load shared state.

    A refusal is kept and raised from the first task as ``WorkerSetupError``, because an initializer that raises
    reaches the parent only as an anonymous ``BrokenProcessPool``. The watcher is a thread, so a worker stuck
    inside a call that holds the GIL for good outlives its parent; the group timeout stops those.
    """
    global _init_error, _worker_shared, _worker_gpu_id, _worker_gpu_uuid  # noqa: PLW0603  # per-process worker globals initialized once by pool initializer
    _init_error = None
    _worker_shared = _NO_SHARED
    _worker_gpu_id = None
    _worker_gpu_uuid = None
    threading.Thread(target=_exit_with_parent, args=(parent_pid,), daemon=True).start()
    try:
        gpu_id = gpu_queue.get() if gpu_queue is not None else None
        if gpu_id is not None:
            _pin_worker_gpu(gpu_id, mps_pipe_prefix)
            _worker_gpu_id = gpu_id
        _init_spawned_worker(settings)
        if gpu_id is not None and torch.cuda.is_available():
            mps_active = mps_pipe_prefix is not None or bool(os.environ.get("CUDA_MPS_PIPE_DIRECTORY", "").strip())
            uuid = _resolve_worker_gpu_uuid(gpu_id, mps_active=mps_active)
            _worker_gpu_uuid = uuid
            if uuid is not None:
                print(f"worker {os.getpid()} gpu {gpu_id} uuid {uuid}", file=sys.stderr, flush=True)  # noqa: T201  # one-line worker GPU UUID notice to stderr
        if shared_payload is not None:
            _worker_shared = pickle.loads(shared_payload)  # noqa: S301  # shared payload pickled by parent in-process for its own spawned workers
    except Exception as error:  # noqa: BLE001  # slop-ok: swallowed-exception captures any initializer failure so first task raises WorkerSetupError
        _init_error = str(error)


def _call_spawned(fn: Callable[[object], object], payload: bytes) -> bytes:
    def run() -> object:
        if _init_error is not None:
            raise WorkerSetupError(_init_error)
        return fn(pickle.loads(payload))

    return _outcome(run)


_CUDA_PROBE_TIMEOUT_SECONDS: Final[float] = 60.0
# NVML / CUDA-unavailable / MPS / BrokenProcessPool family (reference: scripts/vast/watch_run.py INFRA_PATTERNS).
_POOL_INFRA_PATTERNS: Final[tuple[str, ...]] = (
    "Can't initialize NVML",
    "CUDA driver initialization failed",
    "no CUDA-capable device",
    "CUDA unavailable",
    "CUDA is not available",
    "torch.cuda.is_available() is False",
    "BrokenProcessPool",
    "cudaErrorDevicesUnavailable",
    "nvidia-cuda-mps",
)
# Exclude identifier-prefixed names like PYTORCH_NVML_BASED_CUDA_CHECK in WorkerSetupError.
_NVML_TOKEN_RE: Final = re.compile(r"(?<![A-Za-z0-9_])NVML")


def _error_message(error: BaseException) -> str:
    text = str(error)
    if isinstance(error, WorkerError):
        return text.split("\nTraceback (most recent call last):", 1)[0]
    return f"{type(error).__qualname__}: {text}" if text else type(error).__qualname__


def _error_summary(error: BaseException) -> str:
    message = _error_message(error)
    return message.splitlines()[0] if message else type(error).__qualname__


def _is_pool_infra_error(error: BaseException) -> bool:
    if isinstance(error, BrokenProcessPool):
        return True
    message = _error_message(error)
    return any(pattern in message for pattern in _POOL_INFRA_PATTERNS) or _NVML_TOKEN_RE.search(message) is not None


_last_probe_failed_gpu: str | None = None


def _execute_cuda_probe(gpu_id: str | None, mps_pipe_prefix: str | None) -> None:
    os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    if gpu_id is not None:
        _pin_worker_gpu(gpu_id, mps_pipe_prefix)
    result = _cuda_probe(0)
    if result != 2.0:
        raise RuntimeError(f"CUDA probe returned {result!r}, expected 2.0")


def _run_cuda_probe_child(gpu_id: str | None, mps_pipe_prefix: str | None) -> None:
    target = f"GPU {gpu_id}" if gpu_id is not None else "GPU default"
    try:
        _execute_cuda_probe(gpu_id, mps_pipe_prefix)
    except Exception as error:  # noqa: BLE001  # slop-ok: swallowed-exception probe child must log and exit 1 on any failure
        print(  # noqa: T201  # pinned one-line probe failure diagnostic to stderr
            f"CUDA probe failed on {target}: {_error_summary(error)}",
            file=sys.stderr,
            flush=True,
        )
        # Avoid C exit() / C++ CUDA and MPS atexit teardown, which can hang on a wedged driver or MPS pipe.
        os._exit(1)
    os._exit(0)


def _probe_one_cuda_gpu(
    gpu_id: str | None,
    mps_pipe_prefix: str | None,
    *,
    timeout: float = _CUDA_PROBE_TIMEOUT_SECONDS,
) -> bool:
    context = multiprocessing.get_context("spawn")
    proc = context.Process(target=_run_cuda_probe_child, args=(gpu_id, mps_pipe_prefix))
    proc.start()
    proc.join(timeout=timeout)
    if proc.is_alive():
        proc.terminate()
        proc.join(timeout=10.0)
        if proc.is_alive():
            proc.kill()
            proc.join(timeout=5.0)
        return False
    return proc.exitcode == 0


def _probe_cuda_spawned(
    gpu_ids: tuple[str, ...] | None = None,
    mps_pipe_prefix: str | None = None,
    *,
    timeout: float = _CUDA_PROBE_TIMEOUT_SECONDS,
) -> bool:
    """Run one CUDA kernel per target GPU in fresh spawned processes so the parent never initialises CUDA."""
    global _last_probe_failed_gpu  # noqa: PLW0603  # records last failed GPU id for caller error reporting
    _last_probe_failed_gpu = None
    targets: tuple[str | None, ...] = tuple(dict.fromkeys(gpu_ids)) if gpu_ids else (None,)
    for gpu_id in targets:
        if not _probe_one_cuda_gpu(gpu_id, mps_pipe_prefix, timeout=timeout):
            _last_probe_failed_gpu = gpu_id if gpu_id is not None else "default"
            return False
    return True


def _map_spawned(fn: Callable[[_T], _R], items: Iterable[_T], workers: int, *,
                 group_timeout: float | None = GROUP_TIMEOUT_SECONDS,
                 describe: Callable[[_T], str] | None = None,
                 shared: object = _NO_SHARED) -> Generator[_R, None, None]:
    """``fn(item)`` for every item, in order, in ``workers`` spawned processes; ``fn`` must be top-level.

    Items are pickled as plain bytes in the parent and results as plain bytes in the worker, never
    through the pool's shared memory (D-076). When ``shared`` is supplied, it is pickled once into
    the initializer args and exposed via ``_spawned_shared()`` in each worker. When ``ABACUS_WORKER_GPUS``
    is set, workers receive GPU ids round-robin and bind ``CUDA_VISIBLE_DEVICES`` (and
    ``CUDA_MPS_PIPE_DIRECTORY`` under ``ABACUS_MPS_PIPE_PREFIX``) before CUDA initialises. At most
    ``2 * workers`` items are in flight, so a lazy ``items`` is built only as fast as the workers take
    it. Each worker starts with the caller's torch settings (``_init_spawned_worker``) and exits if the
    parent dies. On ``BrokenProcessPool`` or a CUDA/NVML-unavailable worker error, a fresh spawned
    process probes CUDA; if it succeeds, the pool is rebuilt at most once with the same initializer
    args and only unyielded items are resubmitted in order. Waiting longer than ``group_timeout``
    seconds for the next result raises ``RuntimeError``, as does an unrecoverable dead pool; both name
    the item ``describe`` gives for the one being waited on. An error, or closing this iterator,
    cancels the queued items and terminates the workers, so none outlives the call.
    """
    if _spawn_reruns_main():
        raise RuntimeError("spawned workers would re-run __main__ (a script run as `python file.py`); "
                           "run it from a notebook kernel, `python -c` or `python -m pkg` instead")
    gpu_ids = _worker_gpu_ids()
    _check_worker_gpus_against_visible(gpu_ids)
    mps_pipe_prefix = _mps_pipe_prefix(has_worker_gpus=gpu_ids is not None)
    context = multiprocessing.get_context("spawn")
    settings = _worker_settings()
    parent_pid = os.getpid()
    shared_payload = None if shared is _NO_SHARED else pickle.dumps(shared)
    pending: deque[tuple[Future[bytes], _T, bytes]] = deque()
    gpu_queue: SimpleQueue[str] | None = None
    pool: ProcessPoolExecutor | None = None
    rebuilt = False

    def open_pool() -> tuple[ProcessPoolExecutor, SimpleQueue[str] | None]:
        queue_for_pool: SimpleQueue[str] | None = None
        if gpu_ids is not None:
            queue_for_pool = context.SimpleQueue()
            for index in range(workers):
                queue_for_pool.put(gpu_ids[index % len(gpu_ids)])
        try:
            executor = ProcessPoolExecutor(
                workers,
                mp_context=context,
                initializer=_start_spawned_worker,
                initargs=(settings, parent_pid, queue_for_pool, mps_pipe_prefix, shared_payload),
            )
        except Exception:
            if queue_for_pool is not None:
                queue_for_pool.close()
            raise
        return executor, queue_for_pool

    def close_pool(*, abort: bool) -> None:
        nonlocal pool, gpu_queue
        if pool is not None:
            _stop_pool(pool, abort=abort)
            pool = None
        if gpu_queue is not None:
            gpu_queue.close()
            gpu_queue = None

    def try_rebuild(
        label: str,
        error: BaseException,
        extra: tuple[_T, bytes] | None = None,
        *,
        phase: str = "waiting for",
    ) -> tuple[bool, str | None]:
        nonlocal pool, gpu_queue, rebuilt
        global _last_probe_failed_gpu  # noqa: PLW0603  # resets last failed GPU id before rebuild probe
        if rebuilt:
            return False, None
        close_pool(abort=True)
        _last_probe_failed_gpu = None
        if not _probe_cuda_spawned(gpu_ids, mps_pipe_prefix):
            failed_gpu = _last_probe_failed_gpu if _last_probe_failed_gpu is not None else (
                gpu_ids[0] if gpu_ids else "default"
            )
            return False, failed_gpu
        rebuilt = True
        print(  # noqa: T201  # one-line pool rebuild notice to stderr
            f"rebuilding spawn pool once while {phase} {label}: {_error_summary(error)}",
            file=sys.stderr,
            flush=True,
        )
        pool, gpu_queue = open_pool()
        unfinished = [(it, raw) for _, it, raw in pending]
        if extra is not None:
            unfinished.append(extra)
        pending.clear()
        for it, raw in unfinished:
            try:
                future = pool.submit(_call_spawned, cast(Callable[[object], object], fn), raw)
            except BrokenProcessPool as submit_error:
                raise RuntimeError(
                    f"a worker died while rebuilding the pool for {label} (killed, or out of memory?)"
                ) from submit_error
            pending.append((future, it, raw))
        return True, None

    def head() -> _R:
        while True:
            future, item, _ = pending[0]
            label = describe(item) if describe is not None else "the next item"
            try:
                payload = future.result(timeout=group_timeout)
                result = cast(_R, _unwrap(payload))
            except TimeoutError as error:
                raise RuntimeError(f"{label} did not finish within {group_timeout:g} s; the workers were stopped") from error
            except BrokenProcessPool as error:
                did_rebuild, failed_gpu = try_rebuild(label, error)
                if not did_rebuild:
                    suffix = f"; probe failed on GPU {failed_gpu}" if failed_gpu is not None else ""
                    raise RuntimeError(
                        f"a worker died while the parent waited for {label} (killed, or out of memory?){suffix}"
                    ) from error
                continue
            except Exception as error:
                if not _is_pool_infra_error(error):
                    raise
                did_rebuild, failed_gpu = try_rebuild(label, error)
                if not did_rebuild:
                    if failed_gpu is not None:
                        detail = _error_summary(error) if isinstance(error, WorkerError) else str(error)
                        raise RuntimeError(f"{detail} (probe failed on GPU {failed_gpu})") from error
                    raise
                continue
            pending.popleft()
            return result

    finished = False
    try:
        pool, gpu_queue = open_pool()
        for item in items:
            raw = pickle.dumps(item)
            if pool is None:
                raise RuntimeError("spawned pool was not opened")
            try:
                future = pool.submit(_call_spawned, cast(Callable[[object], object], fn), raw)
            except BrokenProcessPool as error:   # a worker died while the parent was building this item
                oldest = describe(pending[0][1]) if pending and describe is not None else "the items in flight"
                label = (
                    describe(pending[0][1])
                    if pending and describe is not None
                    else (describe(item) if describe is not None else "the next item")
                )
                did_rebuild, failed_gpu = try_rebuild(label, error, extra=(item, raw), phase="submitting")
                if not did_rebuild:
                    suffix = f"; probe failed on GPU {failed_gpu}" if failed_gpu is not None else ""
                    raise RuntimeError(f"a worker died while the parent built the next item (killed, or out of memory?); "
                                       f"the oldest group in flight is {oldest}{suffix}") from error
            else:
                pending.append((future, item, raw))
            if len(pending) == 2 * workers:
                yield head()
        while pending:
            yield head()
        finished = True
    finally:
        close_pool(abort=not finished)


def _run_key(spec: RunSpec) -> RunKey:
    return spec.horizon, spec.fold_id, spec.arm


def batches_for_shared_inputs(specs: Sequence[RunSpec]) -> tuple[tuple[RunSpec, ...], ...]:
    """Split specs that cannot share one ``run_matrix`` inputs object.

    ``run_matrix`` builds one inputs object per consecutive ``(horizon, fold_id, arm)``,
    and ``fit_one`` requires that object's df floor and AR head to equal every spec
    in the group. Two cases at one horizon can freeze different floors or heads.
    Specs that share ``(df_floor, short_lag_count, volatility_window)`` stay together,
    in their original order. One shared floor and head comes back as one batch.
    """
    grouped: dict[tuple[int, int, int], list[RunSpec]] = {}
    for spec in specs:
        key = (spec.df_floor, spec.short_lag_count, spec.volatility_window)
        grouped.setdefault(key, []).append(spec)
    return tuple(tuple(group) for group in grouped.values())


def _fit_group_spawned(work: tuple[list[RunSpec], FoldInputs, str, str | None]) -> list[FitResult]:
    group, inputs, device, freeze_digest = work
    return [fit_one(spec, inputs, device=device, freeze_digest=freeze_digest) for spec in group]


def run_matrix(
    specs: Sequence[RunSpec],
    inputs_for: Callable[[RunKey], FoldInputs],
    *,
    on_result: Callable[[FitResult], None] | None = None,
    workers: int = 1,
    device: str = "cpu",
    freeze_digest: str | None = None,
    group_timeout: float | None = GROUP_TIMEOUT_SECONDS,
    _start_method: str | None = None,
) -> tuple[FitResult, ...]:
    """Fit every spec in order; ``inputs_for((horizon, fold_id, arm))`` runs once per consecutive run of that key.

    Each consecutive (horizon, fold, arm) group is fitted on one inputs object, so both cases
    of an H2 pair read the same inputs. ``workers > 1`` fits the groups in worker processes,
    one group per task; every fit is seeded and single-threaded, so the results are
    bit-identical to ``workers=1`` and come back in spec order. ``on_result``
    sees each result in spec order as it lands, which is where persistence (6a.2.5) hooks in.
    ``device`` and ``freeze_digest`` are passed to every fit; see ``fit_one``. CPU workers are forked (``map_forked``), and
    ``inputs_for`` runs in them. CUDA workers are spawned (D-083): ``inputs_for`` stays in the parent,
    which builds each group's inputs as the workers take them and prints the total time it spent
    there. A spawned group that runs longer than ``group_timeout`` seconds (default ``GROUP_TIMEOUT_SECONDS``,
    far above a real group) stops the run, and an error in ``on_result`` or ``inputs_for`` stops the workers
    before it propagates. ``_start_method="spawn"`` takes that path on the CPU, for tests.
    """
    check_device(device)
    if type(workers) is not int or workers < 1:
        raise ValueError("workers must be a positive integer")
    if len({spec.screen for spec in specs}) > 1:
        raise ValueError("run_matrix refuses a mix of screens")
    if len({spec.network for spec in specs}) > 1:
        raise ValueError("run_matrix refuses a mix of networks")
    groups = [list(group) for _, group in itertools.groupby(specs, key=_run_key)]
    pinning_requested = bool(
        os.environ.get(_WORKER_GPUS_ENV, "").strip()
        or os.environ.get(_MPS_PIPE_PREFIX_ENV, "").strip()
    )
    spawn = (
        (workers > 1 and (_start_method == "spawn" or device == "cuda"))
        or (device == "cuda" and pinning_requested)
    )

    def fit_group(group: list[RunSpec]) -> list[FitResult]:
        inputs = inputs_for(_run_key(group[0]))
        return [fit_one(spec, inputs, device=device, freeze_digest=freeze_digest) for spec in group]

    building = [0.0]

    def work() -> Iterator[tuple[list[RunSpec], FoldInputs, str, str | None]]:
        for group in groups:
            started = time.perf_counter()
            inputs = inputs_for(_run_key(group[0]))
            building[0] += time.perf_counter() - started
            yield group, inputs, device, freeze_digest

    def name(work_item: tuple[list[RunSpec], FoldInputs, str, str | None]) -> str:
        spec = work_item[0][0]
        return f"horizon {spec.horizon} fold {spec.fold_id} arm {spec.arm}"

    batches = _map_spawned(_fit_group_spawned, work(), workers, group_timeout=group_timeout, describe=name) if spawn \
        else map_forked(fit_group, groups, workers, device=device)
    results: list[FitResult] = []
    with closing(batches):   # an error below must stop the workers now, not when a kept traceback lets go of this frame
        for batch in batches:
            for result in batch:
                if on_result is not None:
                    on_result(result)
                results.append(result)
    if spawn:
        print(f"run_matrix inputs_for groups={len(groups)} seconds={building[0]:.1f}", flush=True)
    return tuple(results)


def device_timing(results: Sequence[FitResult], device: str, *, wall_seconds: float) -> dict[str, object]:
    """The device fields of a run's timing record; raises unless every fit ran on ``device`` in one device class.

    ``gpu_hours`` is the rented-GPU basis for PR-18.2 and PR-18.4: ``wall_seconds``, the run's own
    wall clock for the fit stage, over 3600, for one GPU, and 0 on CPU. It is not the sum of the fits'
    ``wall_seconds``, which counts k workers sharing a GPU k times. A cuda run must also have recorded
    positive peak device memory in every fit. The class comes from the fits, so the parent never initialises CUDA.
    """
    check_device(device)
    for result in results:
        if result.device != device:
            raise RuntimeError(f"a fit ran on {result.device!r}, not the requested {device!r}")
    if device == "cuda" and (not results or any(r.peak_device_bytes <= 0 for r in results)):
        raise RuntimeError("a CUDA fit recorded no peak device memory")
    classes = {tuple(sorted((r.device_class or {}).items(), key=lambda item: item[0])) for r in results}
    if len(classes) > 1:
        raise RuntimeError(f"the fits ran on {len(classes)} device classes; one registered run is one device class")
    timing: dict[str, object] = {"device": device, "device_class": dict(classes.pop()) if classes else {"device": device}}
    if device == "cuda":
        timing["peak_device_mib_max"] = round(max(r.peak_device_bytes for r in results) / 2**20, 1)
        timing["gpu_hours"] = round(wall_seconds / 3600, 2)
    else:
        timing["gpu_hours"] = 0.0
    return timing


@dataclass(frozen=True)
class EnsembleForecast:
    """The seed-ensemble forecast at one test origin (PR-15.4); ``sd`` is the population SD over seeds."""

    case: str
    arm: str
    horizon: int
    fold_id: int
    origin: pd.Timestamp
    target_date: pd.Timestamp
    seeds: tuple[int, ...]
    per_seed: tuple[float, ...]
    mean: float
    sd: float
    spread: float


def ensemble(results: Sequence[FitResult], *, seeds: Sequence[int] = SEEDS) -> tuple[EnsembleForecast, ...]:
    """Average the seeds' forecasts at each (case, arm, horizon, fold, origin); scoring is 6b's.

    Every group must hold exactly ``seeds``, each once (PR-15.6), so a half-finished run
    raises instead of becoming a smaller ensemble, and its seeds must share one set of
    hyperparameters, so a tuned head or floor is never averaged with another.
    """
    groups: dict[tuple[str, str, int, int, pd.Timestamp], dict[int, Forecast]] = defaultdict(dict)
    configs: dict[tuple[str, str, int, int, pd.Timestamp], dict[str, float | int | str]] = {}
    for result in results:
        for forecast in result.forecasts:
            key = (result.spec.case, forecast.arm, forecast.horizon, forecast.fold_id, pd.Timestamp(forecast.origin))
            if configs.setdefault(key, result.spec.hyperparameters) != result.spec.hyperparameters:
                raise ValueError(f"seeds at {key} were fit with different hyperparameters: "
                                 f"{configs[key]} and {result.spec.hyperparameters}")
            if forecast.seed in groups[key]:
                raise ValueError(f"seed {forecast.seed} appears twice at {key}")
            groups[key][forecast.seed] = forecast
    expected = sorted(seeds)
    if len(set(expected)) != len(expected):
        raise ValueError(f"seeds {tuple(seeds)} repeats a seed")
    out: list[EnsembleForecast] = []
    for key in sorted(groups):
        members = groups[key]
        if missing := sorted(set(expected) - set(members)):
            raise ValueError(f"missing seed(s) {missing} at {key}")
        if extra := sorted(set(members) - set(expected)):
            raise ValueError(f"unexpected seed(s) {extra} at {key}")
        values = np.array([members[seed].value for seed in expected], dtype=np.float64)
        case, arm, horizon, fold_id, origin = key
        out.append(EnsembleForecast(
            case=case, arm=arm, horizon=horizon, fold_id=fold_id, origin=origin,
            target_date=pd.Timestamp(members[expected[0]].target_date), seeds=tuple(expected),
            per_seed=tuple(float(v) for v in values), mean=float(np.mean(values)), sd=float(np.std(values)),
            spread=float(values.max() - values.min()),
        ))
    return tuple(out)
