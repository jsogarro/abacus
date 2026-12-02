"""Experiment runner for the light-graph synthetic study (T7, T7b, T8)."""
from __future__ import annotations

import argparse
from collections.abc import Callable, Mapping, Sequence, Set as AbstractSet
import csv
from dataclasses import asdict, dataclass, replace
import fcntl
import functools
import hashlib
import inspect
import io
import json
import math
import multiprocessing
import os
from pathlib import Path
import platform
import re
import resource
import shutil
import socket
import subprocess
import sys
import tempfile
import time
from types import MappingProxyType
from typing import TypedDict, Unpack, cast
import uuid

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional

_THIS_DIR = Path(__file__).resolve().parent
PROJECT = _THIS_DIR.parents[1]
if str(PROJECT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT / "src"))
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from abacus_core.model import training  # noqa: E402
from abacus_core.model.ar_skip import ArHead, skip_concat  # noqa: E402
from abacus_core.model.decoder import MLPDecoder, ModelOutput, STGNN  # noqa: E402
from abacus_core.model.loss import TargetScale, fit_target_scale, supervised_loss  # noqa: E402
from abacus_core.model.rgat import node_present_by_step  # noqa: E402
from abacus_core.model.tensors import OBSERVED  # noqa: E402
import d066_leakdown as leak  # noqa: E402
import d066_paired as paired  # noqa: E402
import d066_synthetic as syn  # noqa: E402
import lg_fitpin as lgfp  # noqa: E402
import lg_models as lgm  # noqa: E402
import lg_readings as lgread  # noqa: E402
import lg_registry as lgr  # noqa: E402
import lg_synthetic as lgs  # noqa: E402

__all__ = (
    "APPLICABILITY",
    "APPROVED_IMAGE_IDS",
    "CUT_MAX",
    "C_RESCALE_MAX",
    "C_SHRINK_MAX",
    "LIFT_MIN",
    "NOISE_MAX",
    "NOISE_PAIRED_TOL",
    "NO_HARM",
    "OUT_WEIGHT_DECAY",
    "PACKAGE_TIERS",
    "PARITY_ATOL",
    "PARITY_EXPECTED_KEYS",
    "PARITY_MODE_TOLERANCE_HARD",
    "PARITY_MODE_X86_REPORT_ONLY",
    "PARITY_RTOL",
    "PINNED_ARM64_IMAGE_ID",
    "PINNED_PAIRED_CSV_SHA256",
    "PINNED_PAIRED_NPZ_SHA256",
    "SEEDS_POSITIVE_MIN",
    "VERDICT_FAIL",
    "VERDICT_FAILED_FIT",
    "VERDICT_NOT_APPLICABLE",
    "VERDICT_NOT_EVALUABLE",
    "VERDICT_PASS",
    "VERDICT_UNEVALUATED_DEV",
    "VERDICT_UNEVALUATED_INCOMPLETE",
    "XFIT_FOLDS",
    "X_NOISE_MAX",
    "CellApplicability",
    "CellResult",
    "CheckpointInspection",
    "CorruptCheckpointError",
    "GateVerdict",
    "MachineClass",
    "ParityError",
    "ParityKeyCheck",
    "ParityReceipt",
    "PublishError",
    "ReadingHookContext",
    "ReadingsHook",
    "ReplicationAuth",
    "ReplicationGateError",
    "RunSummary",
    "WorkUnit",
    "applicability_sha256",
    "build_applicability",
    "build_replication_evidence",
    "checkpoint_dir",
    "cut_edges_for",
    "default_model_readings_hook",
    "default_package_readings_hook",
    "detect_box_id",
    "detect_machine_class",
    "enumerate_t1_work_units",
    "enumerate_tier_work_units",
    "evaluate_gates",
    "execution_id_digest",
    "fit_cell",
    "fit_gated",
    "fit_key_digest",
    "fit_mc1",
    "fit_pc3",
    "fit_ridge_reference",
    "fold_metadata_row",
    "inspect_checkpoints",
    "key_digest",
    "load_approved_images",
    "load_checkpoint_result",
    "lock_file_path",
    "machine_class_id",
    "main",
    "make_cell_optimizer",
    "make_fold_for",
    "make_xfit_inner_fold",
    "publish",
    "publish_package",
    "render_a1_summaries",
    "required_keys",
    "required_keys_for_cell",
    "resolve_checkpoint_for_fit_key",
    "run_parity",
    "run_work_units",
    "run_workers",
    "script_source_hashes",
    "seal_run_manifest",
    "seal_t1_a3_manifest",
    "state_sha256_with_buffers",
    "t1_fit_counts",
    "tier_key_owner",
    "validate_approved_image",
    "verify_parity_receipt",
    "verify_replication_auth",
    "verify_t1_a3_manifest",
    "work_unit_for_fit_key",
)

XFIT_FOLDS = 5
C_SHRINK_MAX = 1.0
C_RESCALE_MAX = 3.0
OUT_WEIGHT_DECAY = 1.0

NOISE_MAX = 1.02
X_NOISE_MAX = 1.035
NOISE_PAIRED_TOL = 0.01
LIFT_MIN = 0.05
NO_HARM = -0.02
SEEDS_POSITIVE_MIN = 8
CUT_MAX = 0.02

_VALID_RNG_MODES = frozenset({"paired", "reference"})
_STATUS_OK = "ok"
_STATUS_FAILED_NONFINITE = "failed_nonfinite"
_STATUS_FAILED_ERROR = "failed_error"
_VALID_STATUSES = frozenset({_STATUS_OK, _STATUS_FAILED_NONFINITE, _STATUS_FAILED_ERROR})
_REGIMES: tuple[str, ...] = ("noise", "moderate", "strong")

(
    VERDICT_PASS,
    VERDICT_FAIL,
    VERDICT_NOT_EVALUABLE,
    VERDICT_FAILED_FIT,
    VERDICT_UNEVALUATED_DEV,
    VERDICT_UNEVALUATED_INCOMPLETE,
    VERDICT_NOT_APPLICABLE,
) = (
    "pass",
    "fail",
    "not_evaluable",
    "failed_fit",
    "unevaluated_dev",
    "unevaluated_incomplete",
    "not_applicable",
)

type RowKey = tuple[str, str, str, int, str, str]


@dataclass(frozen=True)
class CellResult:
    """Immutable result of fitting or deriving one cell on one fold."""

    registry: str
    generator: str
    regime: str
    seed: int
    cell: str
    cut: str
    fold_sha256: str
    y_test_sha256: str
    init_sha: str
    trained_sha: str | None
    status: str
    y_test: np.ndarray
    pred_ols_start: np.ndarray
    pred_oracle: np.ndarray
    pred_raw: np.ndarray | None = None
    pred_calibrated: np.ndarray | None = None
    mse_raw: float | None = None
    mse_calibrated: float | None = None
    mse_ols_start: float | None = None
    mse_oracle: float | None = None
    ratio: float | None = None
    ratio_calibrated: float | None = None
    share: float | None = None
    share_calibrated: float | None = None
    linear_terms: np.ndarray | None = None
    linear_terms_train: np.ndarray | None = None
    pred_head: np.ndarray | None = None
    g_train: np.ndarray | None = None
    g_test: np.ndarray | None = None
    target_mean: float | None = None
    target_scale: float | None = None
    decoder_hidden_train: np.ndarray | None = None
    decoder_hidden_test: np.ndarray | None = None
    xfit_oof_g: np.ndarray | None = None
    xfit_oof_r: np.ndarray | None = None
    xfit_oof_s: np.ndarray | None = None
    diag_rgat_skip_ratio: float | None = None
    diag_edge_effect_ratio: float | None = None
    diag_null_attn_mass: float | None = None
    diag_c_raw: float | None = None
    diag_c: float | None = None
    diag_gamma: float | None = None
    diag_cal_alpha: float | None = None
    diag_cal_slope: float | None = None
    diag_cal_intercept: float | None = None
    error_type: str | None = None
    epoch_failed: int | None = None
    seconds: float = 0.0
    peak_rss_bytes: int = 0


def _peak_rss_bytes() -> int:
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(rss * 1024) if sys.platform.startswith("linux") else int(rss)


def state_sha256_with_buffers(*modules: nn.Module) -> str:
    """SHA-256 over every parameter and buffer across ``modules`` (Guard 1)."""
    h = hashlib.sha256()
    for module in modules:
        for kind, items in (
            ("param", module.named_parameters()),
            ("buffer", module.named_buffers()),
        ):
            for name, tensor in items:
                arr = np.ascontiguousarray(tensor.detach().cpu().numpy())
                h.update(f"{kind}:{name}:{arr.dtype.str}:{arr.shape}:".encode())
                h.update(arr.tobytes())
    return h.hexdigest()


def _is_frozen_head(spec: lgm.CellSpec) -> bool:
    opts = dict(spec.options)
    return bool(
        spec.name == "S-anchor"
        or spec.pc2_variant == "frozen_head"
        or opts.get("freeze_head")
        or opts.get("anchor_head")
    )


def make_cell_optimizer(
    spec: lgm.CellSpec,
    model: STGNN,
    head: ArHead,
    cfg: syn.FitConfig = syn.DEFAULT_FIT_CONFIG,
) -> torch.optim.AdamW:
    """Build AdamW groups matching production training plus cell-specific overrides."""
    return lgm.make_cell_optimizer(spec, model, head, cfg)


def _edge_attr_for(edges: lgs.GraphEdges) -> Tensor | None:
    if edges.edge_q is None or edges.edge_sign is None:
        return None
    return lgm.build_edge_attr(edges.edge_q, edges.edge_sign)


class _ForwardKwargs(TypedDict, total=False):
    decoder_zero: bool
    permute_last_attention: bool


def _forward_model(
    model: STGNN,
    x: Tensor,
    edges: lgs.GraphEdges,
    linear_terms: Tensor,
    **kwargs: Unpack[_ForwardKwargs],
) -> ModelOutput:
    decoder_zero = kwargs.get("decoder_zero", False)
    permute_last_attention = kwargs.get("permute_last_attention", False)
    if isinstance(model, lgm.A3STGNN):
        rgat = model.rgat
        edge_dim = int(getattr(rgat, "edge_dim", 0))
        use_ew = bool(getattr(rgat, "use_edge_weights", False))
        e_attr = _edge_attr_for(edges) if edge_dim > 0 else None
        e_weight: Tensor | None = None
        if use_ew and edges.edge_q is not None:
            e_weight, _ = lgm.build_edge_weights(edges.edge_q, edges.edge_index, int(x.shape[2]))
        return model(
            x,
            edges.edge_index,
            edges.edge_type,
            linear_terms,
            decoder_zero=decoder_zero,
            edge_attr=e_attr,
            edge_weight=e_weight,
            permute_last_attention=permute_last_attention,
        )
    params = inspect.signature(model.forward).parameters
    extra: dict[str, object] = {}
    if "edge_attr" in params:
        edge_attr = _edge_attr_for(edges)
        if edge_attr is not None:
            extra["edge_attr"] = edge_attr
    if permute_last_attention and "permute_last_attention" in params:
        extra["permute_last_attention"] = True
    return model(
        x,
        edges.edge_index,
        edges.edge_type,
        linear_terms,
        decoder_zero=decoder_zero,
        **extra,  # type: ignore[arg-type]
    )


def _extract_decoder_hidden(model: STGNN, out: ModelOutput) -> np.ndarray | None:
    if not isinstance(model.decoder, MLPDecoder) or not out.embeddings:
        return None
    z = skip_concat(out.h0, out.embeddings[-1], out.h0.shape[1] - 1)
    hidden = functional.elu(model.decoder.hidden(z))
    return hidden[:, syn.CPI, :].detach().cpu().numpy().astype(np.float32, copy=True)


def _null_attn_mass(fold: lgs.GraphFold, edges: lgs.GraphEdges, out_test: ModelOutput) -> float:
    if not out_test.attention or int(edges.edge_index.shape[1]) == 0:
        return 0.0
    truth_by_pair = {
        (int(fold.edge_index[0, i]), int(fold.edge_index[1, i])): bool(fold.edge_is_true[i])
        for i in range(int(fold.edge_index.shape[1]))
    }
    null_cpi_mask = torch.tensor(
        [
            int(edges.edge_index[1, i]) == syn.CPI
            and not truth_by_pair.get((int(edges.edge_index[0, i]), int(edges.edge_index[1, i])), False)
            for i in range(int(edges.edge_index.shape[1]))
        ],
        dtype=torch.bool,
    )
    if not bool(null_cpi_mask.any()):
        return 0.0
    last_attn = out_test.attention[-1][:, -1, :]
    return float(last_attn[:, null_cpi_mask].sum(dim=-1).mean())


def _compute_diagnostics(
    model: STGNN,
    fold: lgs.GraphFold,
    edges: lgs.GraphEdges,
    out_test: ModelOutput,
) -> tuple[float, float, float, float | None]:
    h0_cpi = out_test.h0[:, -1, syn.CPI, :]
    h0_norm = float(torch.linalg.norm(h0_cpi))
    if not out_test.embeddings or h0_norm == 0.0:
        rgat_skip = 0.0
        edge_effect = 0.0
    else:
        h2_cpi = out_test.embeddings[-1][:, -1, syn.CPI, :]
        rgat_skip = float(torch.linalg.norm(h2_cpi)) / h0_norm
        empty_ei = torch.empty((2, 0), dtype=torch.int64, device=out_test.h0.device)
        empty_et = torch.empty((0,), dtype=torch.int64, device=out_test.h0.device)
        present = node_present_by_step(fold.x_test[..., OBSERVED])
        no_edge_out = model.rgat(out_test.h0, empty_ei, empty_et, present)
        h2_no_edge = no_edge_out.h[:, -1, syn.CPI, :]
        edge_effect = float(torch.linalg.norm(h2_cpi - h2_no_edge)) / h0_norm

    null_mass = _null_attn_mass(fold, edges, out_test)
    diag_gamma = (
        float(model.decoder.gamma.detach())
        if isinstance(model.decoder, lgm.GatedLinearReadout)
        else None
    )
    return rgat_skip, edge_effect, null_mass, diag_gamma


def _calibrate_predictions(
    fold: lgs.GraphFold,
    pred_head_train: np.ndarray,
    pred_head_test: np.ndarray,
    g_train: np.ndarray,
    g_test: np.ndarray,
) -> tuple[np.ndarray, float, float, float]:
    resid_train = fold.y_train.astype(np.float64) - pred_head_train.astype(np.float64)
    ridge_fit = leak.fit_ridge_loocv(
        g_train[:, None], resid_train, g_test[:, None], alphas=leak.RIDGE_ALPHAS
    )
    pred_cal = pred_head_test.astype(np.float64) + ridge_fit.pred_test
    return (
        pred_cal.astype(np.float64, copy=False),
        float(ridge_fit.selected_alpha),
        float(ridge_fit.slopes[0]),
        float(ridge_fit.intercept),
    )


@dataclass(frozen=True)
class _ScoreInputs:
    regime: str
    y_test: np.ndarray
    pred_ols_start: np.ndarray
    pred_oracle: np.ndarray
    pred_raw: np.ndarray
    pred_calibrated: np.ndarray


@dataclass(frozen=True)
class _Metrics:
    mse_raw: float
    mse_calibrated: float
    mse_ols_start: float
    mse_oracle: float
    ratio: float
    ratio_calibrated: float
    share: float | None
    share_calibrated: float | None


def _score_metrics(inp: _ScoreInputs) -> _Metrics:
    mse_raw = syn._mse(inp.pred_raw, inp.y_test)
    mse_cal = syn._mse(inp.pred_calibrated, inp.y_test)
    mse_ols = syn._mse(inp.pred_ols_start, inp.y_test)
    mse_oracle = syn._mse(inp.pred_oracle, inp.y_test)
    ratio = mse_raw / mse_ols
    ratio_cal = mse_cal / mse_ols
    if inp.regime == "noise":
        share: float | None = None
        share_cal: float | None = None
    else:
        share = paired.recoverable_share(mse_ols, mse_raw, mse_oracle)
        share_cal = paired.recoverable_share(mse_ols, mse_cal, mse_oracle)
    return _Metrics(mse_raw, mse_cal, mse_ols, mse_oracle, ratio, ratio_cal, share, share_cal)


@dataclass(frozen=True)
class _FailedContext:
    spec: lgm.CellSpec
    fold: lgs.GraphFold
    seed: int
    cut_name: str
    init_sha: str
    pred_ols_start: np.ndarray
    pred_oracle: np.ndarray
    status: str
    error_type: str
    epoch_failed: int | None
    seconds: float


_NUMERICAL_FIT_ERRORS = (
    np.linalg.LinAlgError,
    FloatingPointError,
    ArithmeticError,
    ValueError,
    RuntimeError,
)


def _check_closed_form_finite(pred_raw: np.ndarray, pred_cal: np.ndarray, mse_raw: float) -> None:
    if not (bool(np.isfinite(pred_raw).all()) and bool(np.isfinite(pred_cal).all()) and math.isfinite(mse_raw)):
        raise FloatingPointError("non-finite closed-form prediction output")


def _control_failed_result(
    cell_seed: tuple[str, int, float],
    fold: lgs.GraphFold,
    base_arrays: tuple[str, str, np.ndarray, np.ndarray],
    exc: Exception,
) -> CellResult:
    cell, seed, seconds = cell_seed
    cut_name, init_sha, pred_ols_start, pred_oracle = base_arrays
    status = _STATUS_FAILED_NONFINITE if isinstance(exc, FloatingPointError) else _STATUS_FAILED_ERROR
    return CellResult(
        registry="control",
        generator=fold.generator,
        regime=fold.kind,
        seed=seed,
        cell=cell,
        cut=cut_name,
        fold_sha256=fold.fold_sha256,
        y_test_sha256=fold.y_test_sha256,
        init_sha=init_sha,
        trained_sha=None,
        status=status,
        y_test=fold.y_test.copy(),
        pred_ols_start=pred_ols_start.copy(),
        pred_oracle=pred_oracle.copy(),
        error_type=type(exc).__name__,
        epoch_failed=None,
        seconds=seconds,
        peak_rss_bytes=_peak_rss_bytes(),
    )


def _failed_result(ctx: _FailedContext) -> CellResult:
    return CellResult(
        registry=ctx.spec.registry,
        generator=ctx.fold.generator,
        regime=ctx.fold.kind,
        seed=ctx.seed,
        cell=ctx.spec.name,
        cut=ctx.cut_name,
        fold_sha256=ctx.fold.fold_sha256,
        y_test_sha256=ctx.fold.y_test_sha256,
        init_sha=ctx.init_sha,
        trained_sha=None,
        status=ctx.status,
        y_test=ctx.fold.y_test.copy(),
        pred_ols_start=ctx.pred_ols_start,
        pred_oracle=ctx.pred_oracle,
        error_type=ctx.error_type,
        epoch_failed=ctx.epoch_failed,
        seconds=ctx.seconds,
        peak_rss_bytes=_peak_rss_bytes(),
    )


@dataclass(frozen=True)
class _TrainSpec:
    seed: int
    spec: lgm.CellSpec
    cfg: syn.FitConfig
    decoder_zero: bool
    rng: str
    scale: TargetScale


def _train_model(
    model: STGNN,
    head: ArHead,
    fold: lgs.GraphFold,
    edges: lgs.GraphEdges,
    ts: _TrainSpec,
) -> None:
    y = torch.tensor(fold.y_train, dtype=torch.float32)[:, None]
    mask = torch.ones_like(y, dtype=torch.bool)
    ftr = torch.tensor(fold.f_train, dtype=torch.float32)
    frozen_head = _is_frozen_head(ts.spec)
    if frozen_head:
        for param in head.parameters():
            param.requires_grad_(False)
        head.eval()
        # With both the head frozen and decoder zeroed, loss has no trainable parameters.
        if ts.decoder_zero:
            return
        with torch.no_grad():
            frozen_tr: Tensor | None = head(ftr).detach()
    else:
        frozen_tr = None

    opt = make_cell_optimizer(ts.spec, model, head, ts.cfg)
    epoch_state = [0]

    def step() -> Tensor:
        epoch_idx = epoch_state[0]
        epoch_state[0] += 1
        if ts.rng == "paired":
            torch.manual_seed(lgs.stream_seed(f"train:{epoch_idx}", ts.seed))
        lin = frozen_tr if frozen_tr is not None else head(ftr)
        out = _forward_model(model, fold.x_train, edges, lin, decoder_zero=ts.decoder_zero)
        return supervised_loss(out.pred, y, mask, ts.scale, lam=0.0, n_aux=0)

    train_modules: list[nn.Module] = [model] if frozen_head else [model, head]
    try:
        training.fit_fixed_epochs(train_modules, step, opt, ts.cfg.epochs)
    except (FloatingPointError, RuntimeError, ArithmeticError, ValueError) as exc:
        exc.args = (*exc.args, epoch_state[0])
        raise


def _check_finite_eval(
    pred_raw: np.ndarray,
    pred_cal: np.ndarray,
    g_train: np.ndarray,
    g_test: np.ndarray,
    mse_raw: float,
) -> None:
    arrays_ok = (
        bool(np.isfinite(pred_raw).all())
        and bool(np.isfinite(pred_cal).all())
        and bool(np.isfinite(g_train).all())
        and bool(np.isfinite(g_test).all())
    )
    if not arrays_ok or not math.isfinite(mse_raw):
        raise FloatingPointError("non-finite evaluation output")


@dataclass(frozen=True)
class ReadingHookContext:
    """Narrow context passed to an external readings callback while the model is still in memory."""

    model: STGNN
    head: ArHead
    fold: lgs.GraphFold
    edges: lgs.GraphEdges
    spec: lgm.CellSpec
    seed: int
    result: CellResult
    decoder_zero: bool = False


ReadingsHook = Callable[[ReadingHookContext], Mapping[str, object]]


class FitCellKwargs(TypedDict, total=False):
    decoder_zero: bool
    cut: AbstractSet[tuple[int, int]]
    rng: str
    cfg: syn.FitConfig
    cut_name: str
    edges_override: lgs.GraphEdges | None
    readings_hook: ReadingsHook | None
    readings_out: dict[str, object] | None


_FIT_CELL_KWARG_NAMES = frozenset({
    "decoder_zero",
    "cut",
    "rng",
    "cfg",
    "cut_name",
    "edges_override",
    "readings_hook",
    "readings_out",
})


@dataclass(frozen=True)
class _EvalSpec:
    spec: lgm.CellSpec
    fold: lgs.GraphFold
    edges: lgs.GraphEdges
    seed: int
    cut_name: str
    init_sha: str
    decoder_zero: bool
    mean_f32: np.float32
    scale_f32: np.float32
    pred_ols_start: np.ndarray
    pred_oracle: np.ndarray
    t0: float


def _evaluate_trained_cell(model: STGNN, head: ArHead, ev: _EvalSpec) -> CellResult:
    ftr = torch.tensor(ev.fold.f_train, dtype=torch.float32)
    fte = torch.tensor(ev.fold.f_test, dtype=torch.float32)
    model.eval()
    head.eval()
    with torch.no_grad():
        lin_tr_t = head(ftr)
        lin_te_t = head(fte)
        out_tr = _forward_model(model, ev.fold.x_train, ev.edges, lin_tr_t, decoder_zero=ev.decoder_zero)
        out_te = _forward_model(model, ev.fold.x_test, ev.edges, lin_te_t, decoder_zero=ev.decoder_zero)
        dec_h_tr = _extract_decoder_hidden(model, out_tr)
        dec_h_te = _extract_decoder_hidden(model, out_te)
        rgat_skip, edge_eff, null_mass, diag_gamma = _compute_diagnostics(
            model, ev.fold, ev.edges, out_te
        )

    pred_raw = out_te.pred[:, 0].detach().cpu().numpy().astype(np.float32, copy=True)
    linear_terms = lin_te_t.detach().cpu().numpy().astype(np.float32, copy=True)
    linear_terms_train = lin_tr_t.detach().cpu().numpy().astype(np.float32, copy=True)
    pred_head = (ev.mean_f32 + linear_terms).astype(np.float32, copy=False)
    pred_head_train = (ev.mean_f32 + linear_terms_train).astype(np.float32, copy=False)
    g_train = out_tr.g[:, syn.CPI].detach().cpu().numpy().astype(np.float32, copy=True)
    g_test = out_te.g[:, syn.CPI].detach().cpu().numpy().astype(np.float32, copy=True)

    pred_cal, cal_alpha, cal_slope, cal_intercept = _calibrate_predictions(
        ev.fold, pred_head_train, pred_head, g_train, g_test
    )
    metrics = _score_metrics(
        _ScoreInputs(
            ev.fold.kind, ev.fold.y_test, ev.pred_ols_start, ev.pred_oracle, pred_raw, pred_cal
        )
    )
    _check_finite_eval(pred_raw, pred_cal, g_train, g_test, metrics.mse_raw)

    return CellResult(
        registry=ev.spec.registry,
        generator=ev.fold.generator,
        regime=ev.fold.kind,
        seed=ev.seed,
        cell=ev.spec.name,
        cut=ev.cut_name,
        fold_sha256=ev.fold.fold_sha256,
        y_test_sha256=ev.fold.y_test_sha256,
        init_sha=ev.init_sha,
        trained_sha=state_sha256_with_buffers(model, head),
        status=_STATUS_OK,
        y_test=ev.fold.y_test.copy(),
        pred_ols_start=ev.pred_ols_start,
        pred_oracle=ev.pred_oracle,
        pred_raw=pred_raw,
        pred_calibrated=pred_cal,
        mse_raw=metrics.mse_raw,
        mse_calibrated=metrics.mse_calibrated,
        mse_ols_start=metrics.mse_ols_start,
        mse_oracle=metrics.mse_oracle,
        ratio=metrics.ratio,
        ratio_calibrated=metrics.ratio_calibrated,
        share=metrics.share,
        share_calibrated=metrics.share_calibrated,
        linear_terms=linear_terms,
        linear_terms_train=linear_terms_train,
        pred_head=pred_head,
        g_train=g_train,
        g_test=g_test,
        target_mean=float(ev.mean_f32),
        target_scale=float(ev.scale_f32),
        decoder_hidden_train=dec_h_tr,
        decoder_hidden_test=dec_h_te,
        diag_rgat_skip_ratio=rgat_skip,
        diag_edge_effect_ratio=edge_eff,
        diag_null_attn_mass=null_mass,
        diag_gamma=diag_gamma,
        diag_cal_alpha=cal_alpha,
        diag_cal_slope=cal_slope,
        diag_cal_intercept=cal_intercept,
        seconds=time.monotonic() - ev.t0,
        peak_rss_bytes=_peak_rss_bytes(),
    )


def fit_cell(
    fold: lgs.GraphFold,
    seed: int,
    spec: lgm.CellSpec,
    **kwargs: Unpack[FitCellKwargs],
) -> CellResult:
    """Fit one neural cell on ``fold`` and return predictions, metrics, intermediates and diagnostics."""
    unknown = set(kwargs) - _FIT_CELL_KWARG_NAMES
    if unknown:
        raise TypeError(f"fit_cell() got unexpected keyword argument(s): {sorted(unknown)}")
    decoder_zero = kwargs.get("decoder_zero", False)
    cut: AbstractSet[tuple[int, int]] = kwargs.get("cut", frozenset())
    rng = kwargs.get("rng", "paired")
    cfg = kwargs.get("cfg", syn.DEFAULT_FIT_CONFIG)
    cut_name = kwargs.get("cut_name", "full")

    if rng not in _VALID_RNG_MODES:
        raise ValueError(f"rng must be one of {sorted(_VALID_RNG_MODES)}, got {rng!r}")
    if not spec.has_network:
        raise ValueError(f"cell {spec.name!r} has no neural network to fit via fit_cell")

    t0 = time.monotonic()
    edges_override = kwargs.get("edges_override")
    edges = lgs.edges_for(fold, spec.tiers, cut=cut) if edges_override is None else edges_override
    model, head, scale = lgm.build_cell(spec, fold, seed, cfg)
    init_sha = syn._state_sha256(model, head)

    fte = torch.tensor(fold.f_test, dtype=torch.float32)
    mean_f32 = np.float32(scale.mean[0].item())
    scale_f32 = np.float32(scale.scale[0].item())
    opts_map = dict(spec.options)
    ols_head = syn.build_head(cast(syn.Fold, fold)) if opts_map.get("anchor") in ("rfz", "rjt") else head
    with torch.no_grad():
        pred_ols_start = (mean_f32 + ols_head(fte).detach().cpu().numpy()).copy()
    pred_oracle = lgs.oracle_predict(fold)
    readings_hook = kwargs.get("readings_hook")
    readings_out = kwargs.get("readings_out")

    try:
        _train_model(
            model,
            head,
            fold,
            edges,
            _TrainSpec(
                seed=seed,
                spec=spec,
                cfg=cfg,
                decoder_zero=decoder_zero,
                rng=rng,
                scale=scale,
            ),
        )
        res = _evaluate_trained_cell(
            model,
            head,
            _EvalSpec(
                spec=spec,
                fold=fold,
                edges=edges,
                seed=seed,
                cut_name=cut_name,
                init_sha=init_sha,
                decoder_zero=decoder_zero,
                mean_f32=mean_f32,
                scale_f32=scale_f32,
                pred_ols_start=pred_ols_start,
                pred_oracle=pred_oracle,
                t0=t0,
            ),
        )
    except (FloatingPointError, RuntimeError, ArithmeticError, ValueError) as exc:
        epoch_failed = exc.args[-1] if exc.args and isinstance(exc.args[-1], int) else None
        status = (
            _STATUS_FAILED_NONFINITE
            if isinstance(exc, FloatingPointError)
            else _STATUS_FAILED_ERROR
        )
        return _failed_result(
            _FailedContext(
                spec=spec,
                fold=fold,
                seed=seed,
                cut_name=cut_name,
                init_sha=init_sha,
                pred_ols_start=pred_ols_start,
                pred_oracle=pred_oracle,
                status=status,
                error_type=type(exc).__name__,
                epoch_failed=epoch_failed,
                seconds=time.monotonic() - t0,
            )
        )
    else:
        if readings_hook is not None and res.status == _STATUS_OK:
            extra_readings = readings_hook(
                ReadingHookContext(model, head, fold, edges, spec, seed, res, decoder_zero=decoder_zero)
            )
            if readings_out is not None:
                readings_out.update(extra_readings)
        return res


def make_xfit_inner_fold(
    fold: lgs.GraphFold,
    k: int,
    n_folds: int = XFIT_FOLDS,
) -> lgs.GraphFold:
    """Build inner split ``k`` (row_index mod n_folds == k as validation), re-running label-dependent edges."""
    if not 0 <= k < n_folds:
        raise ValueError(f"split k must be in [0, {n_folds}), got {k}")
    n_train = len(fold.y_train)
    val_mask = (np.arange(n_train) % n_folds) == k
    tr_mask = ~val_mask
    tr_idx = torch.as_tensor(np.flatnonzero(tr_mask), dtype=torch.int64)
    val_idx = torch.as_tensor(np.flatnonzero(val_mask), dtype=torch.int64)

    x_tr = fold.x_train[tr_idx]
    x_val = fold.x_train[val_idx]
    f_tr = fold.f_train[tr_mask]
    f_val = fold.f_train[val_mask]
    y_tr = fold.y_train[tr_mask]
    y_val = fold.y_train[val_mask]
    o_tr = fold.oracle_train[tr_mask]
    o_val = fold.oracle_train[val_mask]
    planted_val = np.zeros(len(y_val), dtype=np.float64)

    edge_index = fold.edge_index
    edge_tier = fold.edge_tier
    edge_is_true = fold.edge_is_true
    edge_is_fallback = fold.edge_is_fallback
    edge_q = fold.edge_q
    edge_sign = fold.edge_sign
    inner_screen_stats: lgs.ScreenStats | None = None

    if fold.generator == "falseedge":
        null_tr = x_tr[:, -1, 2:, 0].detach().cpu().numpy().astype(np.float64)
        null_nodes = lgs.select_false_edge_nulls(f_tr, y_tr, null_tr)
        sources = (syn.NBR, *null_nodes)
        edge_index = torch.tensor([list(sources), [syn.CPI] * 4], dtype=torch.int64)
        edge_tier = torch.zeros(4, dtype=torch.int64)
        edge_is_true = torch.tensor([fold.kind != "noise", False, False, False], dtype=torch.bool)
        edge_is_fallback = torch.zeros(4, dtype=torch.bool)
        edge_q = None
        edge_sign = None
    elif fold.generator in {"screened", "nonlin"}:
        cand_tr = x_tr[:, -1, 1:, 0].detach().cpu().numpy().astype(np.float64)
        stats = lgs.compute_screen_stats(f_tr, y_tr, cand_tr)
        screen = lgs._tiers_from_stats(stats)
        if fold.generator == "nonlin":
            true_sources = {src for src, _ in lgs.true_edge_pairs("nonlin", fold.kind)}
            true_mask = np.array(
                [1.0 if (i + 1) in true_sources else 0.0 for i in range(syn.N - 1)], dtype=np.float64
            )
        else:
            true_mask = lgs._screened_beta(fold.kind)
        edge_index, edge_tier, edge_is_true, edge_is_fallback, edge_q, edge_sign = (
            lgs.build_screened_edges(screen, true_mask)
        )
        inner_screen_stats = stats

    return lgs._build_fold(
        lgs._FoldInputs(
            x_train=x_tr,
            x_test=x_val,
            f_train=f_tr,
            f_test=f_val,
            y_train=y_tr,
            y_test=y_val,
            oracle_train=o_tr,
            oracle_test=o_val,
            planted_test=planted_val,
            edge_index=edge_index,
            edge_tier=edge_tier,
            edge_is_true=edge_is_true,
            edge_is_fallback=edge_is_fallback,
            edge_q=edge_q,
            edge_sign=edge_sign,
            kind=fold.kind,
            generator=fold.generator,
            screen_stats=inner_screen_stats,
        )
    )


def _compute_xfit_c(
    oof_g: np.ndarray,
    oof_r: np.ndarray,
    oof_s: np.ndarray,
    c_max: float,
) -> tuple[float, float]:
    sg = oof_s.astype(np.float64) * oof_g.astype(np.float64)
    denom = float(np.dot(sg, sg))
    c_raw = 0.0 if denom == 0.0 else float(np.dot(oof_r.astype(np.float64), sg) / denom)
    return c_raw, float(np.clip(c_raw, 0.0, c_max))


@dataclass(frozen=True)
class _XFitOutcome:
    oof_g: np.ndarray | None
    oof_r: np.ndarray | None
    oof_s: np.ndarray | None
    failed_status: str | None = None
    error_type: str | None = None
    epoch_failed: int | None = None


def _run_neural_xfit(
    fold: lgs.GraphFold,
    seed: int,
    base_spec: lgm.CellSpec,
    n_folds: int,
    cfg_and_rng: tuple[syn.FitConfig, str],
) -> _XFitOutcome:
    cfg, rng = cfg_and_rng
    n_train = len(fold.y_train)
    oof_g = np.empty(n_train, dtype=np.float64)
    oof_r = np.empty(n_train, dtype=np.float64)
    oof_s = np.empty(n_train, dtype=np.float64)
    for k in range(n_folds):
        val_mask = (np.arange(n_train) % n_folds) == k
        inner = make_xfit_inner_fold(fold, k, n_folds)
        inner_res = fit_cell(inner, seed, base_spec, cfg=cfg, rng=rng)
        if inner_res.status != _STATUS_OK:
            return _XFitOutcome(
                None,
                None,
                None,
                failed_status=inner_res.status,
                error_type=inner_res.error_type,
                epoch_failed=inner_res.epoch_failed,
            )
        if (
            inner_res.g_test is None
            or inner_res.pred_head is None
            or inner_res.target_scale is None
        ):
            raise RuntimeError("ok inner fit missing required intermediates")
        oof_g[val_mask] = inner_res.g_test.astype(np.float64)
        oof_r[val_mask] = inner.y_test.astype(np.float64) - inner_res.pred_head.astype(np.float64)
        oof_s[val_mask] = float(inner_res.target_scale)
    return _XFitOutcome(oof_g, oof_r, oof_s)


class FitGatedKwargs(TypedDict, total=False):
    cfg: syn.FitConfig
    rng: str
    xfit_source: CellResult | None
    fixed_c: float | None


_FIT_GATED_KWARG_NAMES = frozenset({"cfg", "rng", "xfit_source", "fixed_c"})


def _resolve_gated_c(
    fold: lgs.GraphFold,
    seed: int,
    spec: lgm.CellSpec,
    opts_tuple: tuple[syn.FitConfig, str, CellResult | None, float | None],
) -> tuple[float, float, _XFitOutcome]:
    cfg, rng, xfit_source, fixed_c = opts_tuple
    opts = dict(spec.options)
    c_max = float(opts.get("c_max", C_SHRINK_MAX))
    n_folds = int(opts.get("xfit_folds", XFIT_FOLDS))
    if fixed_c is not None:
        return float(fixed_c), float(fixed_c), _XFitOutcome(None, None, None)
    if xfit_source is not None:
        if xfit_source.status != _STATUS_OK:
            return (
                0.0,
                0.0,
                _XFitOutcome(
                    None,
                    None,
                    None,
                    failed_status=xfit_source.status,
                    error_type=xfit_source.error_type,
                    epoch_failed=xfit_source.epoch_failed,
                ),
            )
        if (
            xfit_source.xfit_oof_g is None
            or xfit_source.xfit_oof_r is None
            or xfit_source.xfit_oof_s is None
        ):
            raise ValueError(f"xfit_source {xfit_source.cell!r} has no saved cross-fit intermediates")
        c_raw, c_val = _compute_xfit_c(
            xfit_source.xfit_oof_g, xfit_source.xfit_oof_r, xfit_source.xfit_oof_s, c_max
        )
        return (
            c_raw,
            c_val,
            _XFitOutcome(
                xfit_source.xfit_oof_g.copy(),
                xfit_source.xfit_oof_r.copy(),
                xfit_source.xfit_oof_s.copy(),
            ),
        )
    if spec.base_cell is None:
        raise ValueError(f"gated cell {spec.name!r} has no base_cell")
    outcome = _run_neural_xfit(fold, seed, lgm.cell_spec(spec.base_cell), n_folds, (cfg, rng))
    if outcome.failed_status is not None:
        return 0.0, 0.0, outcome
    if outcome.oof_g is None or outcome.oof_r is None or outcome.oof_s is None:
        raise RuntimeError("missing cross-fit intermediates")
    c_raw, c_val = _compute_xfit_c(outcome.oof_g, outcome.oof_r, outcome.oof_s, c_max)
    return c_raw, c_val, outcome


def fit_gated(
    fold: lgs.GraphFold,
    seed: int,
    base: CellResult,
    spec: lgm.CellSpec,
    **kwargs: Unpack[FitGatedKwargs],
) -> CellResult:
    """Apply cross-fitted shrinkage/rescaling scalar ``c`` to ``base``'s saved intermediates."""
    unknown = set(kwargs) - _FIT_GATED_KWARG_NAMES
    if unknown:
        raise TypeError(f"fit_gated() got unexpected keyword argument(s): {sorted(unknown)}")
    if spec.base_cell is None:
        raise ValueError(f"cell {spec.name!r} is not a gated cell (base_cell is None)")
    cfg = kwargs.get("cfg", syn.DEFAULT_FIT_CONFIG)
    rng = kwargs.get("rng", "paired")
    xfit_source = kwargs.get("xfit_source")
    fixed_c = kwargs.get("fixed_c")

    t0 = time.monotonic()
    if base.status != _STATUS_OK:
        return _failed_result(
            _FailedContext(
                spec=spec,
                fold=fold,
                seed=seed,
                cut_name=base.cut,
                init_sha=base.init_sha,
                pred_ols_start=base.pred_ols_start.copy(),
                pred_oracle=base.pred_oracle.copy(),
                status=base.status,
                error_type=base.error_type or "BaseFailed",
                epoch_failed=base.epoch_failed,
                seconds=time.monotonic() - t0,
            )
        )
    if (
        base.g_train is None
        or base.g_test is None
        or base.linear_terms is None
        or base.linear_terms_train is None
        or base.pred_head is None
        or base.target_mean is None
        or base.target_scale is None
    ):
        raise ValueError(f"base result for {base.cell!r} is missing required intermediates")

    c_raw, c_val, outcome = _resolve_gated_c(fold, seed, spec, (cfg, rng, xfit_source, fixed_c))
    if outcome.failed_status is not None:
        return _failed_result(
            _FailedContext(
                spec=spec,
                fold=fold,
                seed=seed,
                cut_name=base.cut,
                init_sha=base.init_sha,
                pred_ols_start=base.pred_ols_start.copy(),
                pred_oracle=base.pred_oracle.copy(),
                status=outcome.failed_status,
                error_type=outcome.error_type or "CrossFitFailed",
                epoch_failed=outcome.epoch_failed,
                seconds=time.monotonic() - t0,
            )
        )

    mean_f32 = np.float32(base.target_mean)
    scale_f32 = np.float32(base.target_scale)
    c_f32 = np.float32(c_val)
    if c_val == 0.0:
        g_test_scaled = np.zeros_like(base.g_test)
        g_train_scaled = np.zeros_like(base.g_train)
    else:
        g_test_scaled = (c_f32 * base.g_test).astype(np.float32, copy=False)
        g_train_scaled = (c_f32 * base.g_train).astype(np.float32, copy=False)
    try:
        # Match STGNN.forward float32 addition order so c=1 reproduces base.pred_raw bit for bit.
        pred_raw = ((mean_f32 + scale_f32 * g_test_scaled) + base.linear_terms).astype(
            np.float32, copy=False
        )
        pred_head_train = (mean_f32 + base.linear_terms_train).astype(np.float32, copy=False)
        pred_cal, cal_alpha, cal_slope, cal_intercept = _calibrate_predictions(
            fold, pred_head_train, base.pred_head, g_train_scaled, g_test_scaled
        )
        metrics = _score_metrics(
            _ScoreInputs(
                fold.kind, fold.y_test, base.pred_ols_start, base.pred_oracle, pred_raw, pred_cal
            )
        )
        _check_closed_form_finite(pred_raw, pred_cal, metrics.mse_raw)
    except _NUMERICAL_FIT_ERRORS as exc:
        return _failed_result(
            _FailedContext(
                spec=spec,
                fold=fold,
                seed=seed,
                cut_name=base.cut,
                init_sha=base.init_sha,
                pred_ols_start=base.pred_ols_start.copy(),
                pred_oracle=base.pred_oracle.copy(),
                status=(
                    _STATUS_FAILED_NONFINITE
                    if isinstance(exc, FloatingPointError)
                    else _STATUS_FAILED_ERROR
                ),
                error_type=type(exc).__name__,
                epoch_failed=None,
                seconds=time.monotonic() - t0,
            )
        )
    return CellResult(
        registry=spec.registry,
        generator=fold.generator,
        regime=fold.kind,
        seed=seed,
        cell=spec.name,
        cut=base.cut,
        fold_sha256=fold.fold_sha256,
        y_test_sha256=fold.y_test_sha256,
        init_sha=base.init_sha,
        trained_sha=base.trained_sha,
        status=_STATUS_OK,
        y_test=fold.y_test.copy(),
        pred_ols_start=base.pred_ols_start.copy(),
        pred_oracle=base.pred_oracle.copy(),
        pred_raw=pred_raw,
        pred_calibrated=pred_cal,
        mse_raw=metrics.mse_raw,
        mse_calibrated=metrics.mse_calibrated,
        mse_ols_start=metrics.mse_ols_start,
        mse_oracle=metrics.mse_oracle,
        ratio=metrics.ratio,
        ratio_calibrated=metrics.ratio_calibrated,
        share=metrics.share,
        share_calibrated=metrics.share_calibrated,
        linear_terms=base.linear_terms.copy(),
        linear_terms_train=base.linear_terms_train.copy(),
        pred_head=base.pred_head.copy(),
        g_train=g_train_scaled,
        g_test=g_test_scaled,
        target_mean=base.target_mean,
        target_scale=base.target_scale,
        xfit_oof_g=outcome.oof_g,
        xfit_oof_r=outcome.oof_r,
        xfit_oof_s=outcome.oof_s,
        diag_c_raw=c_raw,
        diag_c=c_val,
        diag_cal_alpha=cal_alpha,
        diag_cal_slope=cal_slope,
        diag_cal_intercept=cal_intercept,
        seconds=time.monotonic() - t0,
        peak_rss_bytes=_peak_rss_bytes(),
    )


def _ols_start_components(
    fold: lgs.GraphFold,
) -> tuple[np.float32, np.float32, np.ndarray, np.ndarray, np.ndarray, np.ndarray, str]:
    head = syn.build_head(cast(syn.Fold, fold))
    y_t = torch.tensor(fold.y_train, dtype=torch.float32)
    scale = fit_target_scale(y_t, list(range(len(y_t))))
    mean_f32 = np.float32(scale.mean[0].item())
    scale_f32 = np.float32(scale.scale[0].item())
    ftr = torch.tensor(fold.f_train, dtype=torch.float32)
    fte = torch.tensor(fold.f_test, dtype=torch.float32)
    with torch.no_grad():
        lin_tr = head(ftr).detach().cpu().numpy().astype(np.float32, copy=True)
        lin_te = head(fte).detach().cpu().numpy().astype(np.float32, copy=True)
    pred_tr = (mean_f32 + lin_tr).astype(np.float32, copy=False)
    pred_te = (mean_f32 + lin_te).astype(np.float32, copy=False)
    return mean_f32, scale_f32, lin_tr, lin_te, pred_tr, pred_te, syn._state_sha256(head)


def _node_value_lags(x: Tensor, nodes: tuple[int, ...]) -> np.ndarray:
    arr = x.detach().cpu().numpy().astype(np.float64)
    return np.concatenate([arr[:, :, node, 0] for node in nodes], axis=1)


def _cpi_in_neighbors(fold: lgs.GraphFold) -> tuple[int, ...]:
    edges = lgs.edges_for(fold, "single")
    return tuple(
        sorted(
            {
                int(edges.edge_index[0, i])
                for i in range(int(edges.edge_index.shape[1]))
                if int(edges.edge_index[1, i]) == syn.CPI
            }
        )
    )


def _ridge_predict_train(ridge_fit: leak.RidgeProbeFit, x_train: np.ndarray) -> np.ndarray:
    nonzero = ridge_fit.x_std > 0.0
    z_tr = np.zeros_like(x_train, dtype=np.float64)
    z_tr[:, nonzero] = (x_train[:, nonzero] - ridge_fit.x_mean[nonzero]) / ridge_fit.x_std[nonzero]
    return ridge_fit.intercept + z_tr @ ridge_fit.slopes


def _run_ridge_xfit(
    fold: lgs.GraphFold, n_folds: int = XFIT_FOLDS
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n_train = len(fold.y_train)
    oof_g = np.zeros(n_train, dtype=np.float64)
    oof_r = np.zeros(n_train, dtype=np.float64)
    oof_s = np.ones(n_train, dtype=np.float64)
    for k in range(n_folds):
        val_mask = (np.arange(n_train) % n_folds) == k
        inner = make_xfit_inner_fold(fold, k, n_folds)
        _, inner_s_f32, _, _, inner_ols_tr, inner_ols_val, _ = _ols_start_components(inner)
        inner_scale = float(inner_s_f32)
        oof_s[val_mask] = inner_scale
        oof_r[val_mask] = inner.y_test.astype(np.float64) - inner_ols_val.astype(np.float64)
        nbrs = _cpi_in_neighbors(inner)
        if not nbrs:
            oof_g[val_mask] = 0.0
            continue
        inner_resid = inner.y_train.astype(np.float64) - inner_ols_tr.astype(np.float64)
        ridge_k = leak.fit_ridge_loocv(
            _node_value_lags(inner.x_train, nbrs),
            inner_resid,
            _node_value_lags(inner.x_test, nbrs),
            alphas=leak.RIDGE_ALPHAS,
        )
        oof_g[val_mask] = ridge_k.pred_test / inner_scale
    return oof_g, oof_r, oof_s


def fit_ridge_reference(
    fold: lgs.GraphFold,
    seed: int,
    *,
    fixed_c: float | None = None,
) -> CellResult:
    """Closed-form ``R1`` reference: ridge-LOOCV on CPI in-neighbours' 31 lags times cross-fitted ``c``."""
    t0 = time.monotonic()
    spec = lgm.cell_spec("R1")
    mean_f32, scale_f32, lin_tr, lin_te, ols_tr, ols_te, head_sha = _ols_start_components(fold)
    pred_oracle = lgs.oracle_predict(fold)
    scale_f64 = float(scale_f32)
    resid_tr = fold.y_train.astype(np.float64) - ols_tr.astype(np.float64)
    nbrs = _cpi_in_neighbors(fold)

    try:
        if not nbrs:
            g_train = np.zeros(len(fold.y_train), dtype=np.float32)
            g_test = np.zeros(len(fold.y_test), dtype=np.float32)
            oof_g: np.ndarray | None = np.zeros(len(fold.y_train), dtype=np.float64)
            oof_r: np.ndarray | None = resid_tr.copy()
            oof_s: np.ndarray | None = np.full(len(fold.y_train), scale_f64, dtype=np.float64)
            c_raw, c_val = 0.0, 0.0
        else:
            feat_tr = _node_value_lags(fold.x_train, nbrs)
            feat_te = _node_value_lags(fold.x_test, nbrs)
            ridge_full = leak.fit_ridge_loocv(feat_tr, resid_tr, feat_te, alphas=leak.RIDGE_ALPHAS)
            g_train = (_ridge_predict_train(ridge_full, feat_tr) / scale_f64).astype(np.float32)
            g_test = (ridge_full.pred_test / scale_f64).astype(np.float32)
            if fixed_c is not None:
                oof_g, oof_r, oof_s = None, None, None
                c_raw, c_val = float(fixed_c), float(fixed_c)
            else:
                oof_g, oof_r, oof_s = _run_ridge_xfit(fold, XFIT_FOLDS)
                c_raw, c_val = _compute_xfit_c(oof_g, oof_r, oof_s, C_SHRINK_MAX)

        if c_val == 0.0 or not nbrs:
            g_train_scaled = np.zeros_like(g_train)
            g_test_scaled = np.zeros_like(g_test)
            pred_raw = ols_te.copy()
        else:
            c_f32 = np.float32(c_val)
            g_train_scaled = (c_f32 * g_train).astype(np.float32, copy=False)
            g_test_scaled = (c_f32 * g_test).astype(np.float32, copy=False)
            pred_raw = ((mean_f32 + scale_f32 * g_test_scaled) + lin_te).astype(np.float32, copy=False)

        pred_cal, cal_alpha, cal_slope, cal_intercept = _calibrate_predictions(
            fold, ols_tr, ols_te, g_train_scaled, g_test_scaled
        )
        metrics = _score_metrics(
            _ScoreInputs(fold.kind, fold.y_test, ols_te, pred_oracle, pred_raw, pred_cal)
        )
        _check_closed_form_finite(pred_raw, pred_cal, metrics.mse_raw)
    except _NUMERICAL_FIT_ERRORS as exc:
        return _failed_result(
            _FailedContext(
                spec=spec,
                fold=fold,
                seed=seed,
                cut_name="full",
                init_sha=head_sha,
                pred_ols_start=ols_te.copy(),
                pred_oracle=pred_oracle.copy(),
                status=(
                    _STATUS_FAILED_NONFINITE
                    if isinstance(exc, FloatingPointError)
                    else _STATUS_FAILED_ERROR
                ),
                error_type=type(exc).__name__,
                epoch_failed=None,
                seconds=time.monotonic() - t0,
            )
        )
    return CellResult(
        registry=spec.registry,
        generator=fold.generator,
        regime=fold.kind,
        seed=seed,
        cell=spec.name,
        cut="full",
        fold_sha256=fold.fold_sha256,
        y_test_sha256=fold.y_test_sha256,
        init_sha=head_sha,
        trained_sha=head_sha,
        status=_STATUS_OK,
        y_test=fold.y_test.copy(),
        pred_ols_start=ols_te,
        pred_oracle=pred_oracle,
        pred_raw=pred_raw,
        pred_calibrated=pred_cal,
        mse_raw=metrics.mse_raw,
        mse_calibrated=metrics.mse_calibrated,
        mse_ols_start=metrics.mse_ols_start,
        mse_oracle=metrics.mse_oracle,
        ratio=metrics.ratio,
        ratio_calibrated=metrics.ratio_calibrated,
        share=metrics.share,
        share_calibrated=metrics.share_calibrated,
        linear_terms=lin_te,
        linear_terms_train=lin_tr,
        pred_head=ols_te.copy(),
        g_train=g_train_scaled,
        g_test=g_test_scaled,
        target_mean=float(mean_f32),
        target_scale=float(scale_f32),
        xfit_oof_g=oof_g,
        xfit_oof_r=oof_r,
        xfit_oof_s=oof_s,
        diag_c_raw=c_raw,
        diag_c=c_val,
        diag_cal_alpha=cal_alpha,
        diag_cal_slope=cal_slope,
        diag_cal_intercept=cal_intercept,
        seconds=time.monotonic() - t0,
        peak_rss_bytes=_peak_rss_bytes(),
    )


def fit_mc1(fold: lgs.GraphFold, seed: int, base: CellResult) -> CellResult:
    """Control ``MC1``: in-sample ridge-LOOCV refit of ``A00``'s final map on saved decoder hidden layer."""
    t0 = time.monotonic()
    if base.status != _STATUS_OK:
        return CellResult(
            registry="control",
            generator=fold.generator,
            regime=fold.kind,
            seed=seed,
            cell="MC1",
            cut=base.cut,
            fold_sha256=fold.fold_sha256,
            y_test_sha256=fold.y_test_sha256,
            init_sha=base.init_sha,
            trained_sha=None,
            status=base.status,
            y_test=fold.y_test.copy(),
            pred_ols_start=base.pred_ols_start.copy(),
            pred_oracle=base.pred_oracle.copy(),
            error_type=base.error_type or "BaseFailed",
            epoch_failed=base.epoch_failed,
            seconds=time.monotonic() - t0,
            peak_rss_bytes=_peak_rss_bytes(),
        )
    if (
        base.decoder_hidden_train is None
        or base.decoder_hidden_test is None
        or base.pred_head is None
        or base.linear_terms_train is None
        or base.target_mean is None
    ):
        raise ValueError("MC1 requires A00 saved decoder hidden activations and head intermediates")

    pred_head_tr = (np.float32(base.target_mean) + base.linear_terms_train).astype(np.float64)
    resid_tr = fold.y_train.astype(np.float64) - pred_head_tr
    try:
        ridge_fit = leak.fit_ridge_loocv(
            base.decoder_hidden_train, resid_tr, base.decoder_hidden_test, alphas=leak.RIDGE_ALPHAS
        )
        pred_raw = (base.pred_head.astype(np.float64) + ridge_fit.pred_test).astype(np.float64)
        metrics = _score_metrics(
            _ScoreInputs(
                fold.kind, fold.y_test, base.pred_ols_start, base.pred_oracle, pred_raw, pred_raw
            )
        )
        _check_closed_form_finite(pred_raw, pred_raw, metrics.mse_raw)
    except _NUMERICAL_FIT_ERRORS as exc:
        return _control_failed_result(
            ("MC1", seed, time.monotonic() - t0),
            fold,
            (base.cut, base.init_sha, base.pred_ols_start, base.pred_oracle),
            exc,
        )
    return CellResult(
        registry="control",
        generator=fold.generator,
        regime=fold.kind,
        seed=seed,
        cell="MC1",
        cut=base.cut,
        fold_sha256=fold.fold_sha256,
        y_test_sha256=fold.y_test_sha256,
        init_sha=base.init_sha,
        trained_sha=base.trained_sha,
        status=_STATUS_OK,
        y_test=fold.y_test.copy(),
        pred_ols_start=base.pred_ols_start.copy(),
        pred_oracle=base.pred_oracle.copy(),
        pred_raw=pred_raw,
        pred_calibrated=pred_raw.copy(),
        mse_raw=metrics.mse_raw,
        mse_calibrated=metrics.mse_calibrated,
        mse_ols_start=metrics.mse_ols_start,
        mse_oracle=metrics.mse_oracle,
        ratio=metrics.ratio,
        ratio_calibrated=metrics.ratio_calibrated,
        share=metrics.share,
        share_calibrated=metrics.share_calibrated,
        diag_cal_alpha=float(ridge_fit.selected_alpha),
        diag_cal_intercept=float(ridge_fit.intercept),
        seconds=time.monotonic() - t0,
        peak_rss_bytes=_peak_rss_bytes(),
    )


def _true_parent_nodes(fold: lgs.GraphFold) -> tuple[int, ...]:
    if fold.kind == "noise":
        return ()
    if fold.generator in ("known1hop", "falseedge"):
        return (syn.NBR,)
    if fold.generator == "twohop":
        return (4, 5)
    if fold.generator == "screened":
        return tuple(range(1, 7)) if fold.kind == "moderate" else tuple(range(1, 8))
    raise ValueError(f"unknown generator {fold.generator!r}")


def fit_pc3(fold: lgs.GraphFold, seed: int) -> CellResult:
    """Control ``PC3``: closed-form ridge-LOOCV on the true parents' 31 raw value lags."""
    t0 = time.monotonic()
    _, _, _, _, ols_tr, ols_te, head_sha = _ols_start_components(fold)
    pred_oracle = lgs.oracle_predict(fold)
    parents = _true_parent_nodes(fold)
    try:
        if not parents:
            pred_raw: np.ndarray = ols_te.copy()
            cal_alpha: float | None = None
            cal_intercept: float | None = None
        else:
            resid_tr = fold.y_train.astype(np.float64) - ols_tr.astype(np.float64)
            ridge_fit = leak.fit_ridge_loocv(
                _node_value_lags(fold.x_train, parents),
                resid_tr,
                _node_value_lags(fold.x_test, parents),
                alphas=leak.RIDGE_ALPHAS,
            )
            pred_raw = (ols_te.astype(np.float64) + ridge_fit.pred_test).astype(np.float64)
            cal_alpha = float(ridge_fit.selected_alpha)
            cal_intercept = float(ridge_fit.intercept)

        metrics = _score_metrics(
            _ScoreInputs(fold.kind, fold.y_test, ols_te, pred_oracle, pred_raw, pred_raw)
        )
        _check_closed_form_finite(pred_raw, pred_raw, metrics.mse_raw)
    except _NUMERICAL_FIT_ERRORS as exc:
        return _control_failed_result(
            ("PC3", seed, time.monotonic() - t0),
            fold,
            ("full", head_sha, ols_te, pred_oracle),
            exc,
        )
    return CellResult(
        registry="control",
        generator=fold.generator,
        regime=fold.kind,
        seed=seed,
        cell="PC3",
        cut="full",
        fold_sha256=fold.fold_sha256,
        y_test_sha256=fold.y_test_sha256,
        init_sha=head_sha,
        trained_sha=head_sha,
        status=_STATUS_OK,
        y_test=fold.y_test.copy(),
        pred_ols_start=ols_te,
        pred_oracle=pred_oracle,
        pred_raw=pred_raw,
        pred_calibrated=pred_raw.copy(),
        mse_raw=metrics.mse_raw,
        mse_calibrated=metrics.mse_calibrated,
        mse_ols_start=metrics.mse_ols_start,
        mse_oracle=metrics.mse_oracle,
        ratio=metrics.ratio,
        ratio_calibrated=metrics.ratio_calibrated,
        share=metrics.share,
        share_calibrated=metrics.share_calibrated,
        diag_cal_alpha=cal_alpha,
        diag_cal_intercept=cal_intercept,
        seconds=time.monotonic() - t0,
        peak_rss_bytes=_peak_rss_bytes(),
    )


@dataclass(frozen=True)
class CellApplicability:
    """Frozen gate and cut applicability entry for one registry cell."""

    cell: str
    registry: str
    status: str
    generators: tuple[str, ...]
    noise_generators: tuple[str, ...]
    signal_generators: tuple[str, ...]
    path_cut: tuple[str, str] | None
    bypass_cuts: tuple[tuple[str, str], ...]
    required_cuts: tuple[tuple[str, str], ...]


def _applicability_for_spec(spec: lgm.CellSpec) -> CellApplicability:
    if spec.status == "control":
        req_cuts: tuple[tuple[str, str], ...] = (
            (("known1hop", "NC1"), ("twohop", "NC1")) if spec.name == "A00" else ()
        )
        return CellApplicability(
            spec.name, spec.registry, spec.status, spec.generators, (), (), None, (), req_cuts
        )

    path_cut: tuple[str, str] | None = None
    bypass_cuts: tuple[tuple[str, str], ...] = ()
    required_cuts: tuple[tuple[str, str], ...] = ()

    if spec.status in {"secondary", "reference"}:
        pass
    elif spec.registry == "architecture":
        path_cut = ("twohop", "NC1")
        bypass_cuts = (("known1hop", "NC1"), ("twohop", "NC1"))
        required_cuts = bypass_cuts
    elif spec.registry == "graph":
        if spec.tiers in ("merged20", "two"):
            path_cut = ("twohop", "NC2")
            required_cuts = (("twohop", "NC2"),)
    elif spec.name == "P11":
        path_cut = ("twohop", "NC2")
        bypass_cuts = (("twohop", "NC1"),)
        required_cuts = (("twohop", "NC1"), ("twohop", "NC2"))
    elif spec.name == "PL0":
        path_cut = ("twohop", "NC1")
        bypass_cuts = (("twohop", "NC1"),)
        required_cuts = (("twohop", "NC1"),)
    else:
        raise ValueError(f"no applicability rule defined for cell {spec.name!r}")

    return CellApplicability(
        spec.name,
        spec.registry,
        spec.status,
        spec.generators,
        spec.generators,
        spec.generators,
        path_cut,
        bypass_cuts,
        required_cuts,
    )


def build_applicability(
    registry: Sequence[lgm.CellSpec] = lgm.REGISTRY,
) -> MappingProxyType[str, CellApplicability]:
    """Derive the applicability table as data from whatever ``registry`` holds."""
    return MappingProxyType({spec.name: _applicability_for_spec(spec) for spec in registry})


APPLICABILITY: MappingProxyType[str, CellApplicability] = build_applicability(lgm.REGISTRY)


def applicability_sha256(
    applicability: Mapping[str, CellApplicability] = APPLICABILITY,
) -> str:
    """Stable SHA-256 digest over the applicability table's canonical JSON representation."""
    payload = [asdict(applicability[name]) for name in applicability]
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


def required_keys_for_cell(
    spec: lgm.CellSpec,
    seeds: Sequence[int],
    applicability: Mapping[str, CellApplicability] = APPLICABILITY,
) -> tuple[RowKey, ...]:
    """All required ``(registry, generator, regime, seed, cell, cut)`` keys for one cell."""
    app = applicability[spec.name]
    keys: list[RowKey] = [
        (spec.registry, gen, reg, int(seed), spec.name, "full")
        for gen in spec.generators
        for reg in _REGIMES
        for seed in seeds
    ]
    keys.extend(
        (spec.registry, gen, "strong", int(seed), spec.name, cut_name)
        for gen, cut_name in app.required_cuts
        for seed in seeds
    )
    return tuple(keys)


def required_keys(
    seeds: Sequence[int],
    registry: Sequence[lgm.CellSpec] = lgm.REGISTRY,
) -> set[RowKey]:
    """All required row keys across ``registry`` and ``seeds``."""
    app = build_applicability(registry)
    out: set[RowKey] = set()
    for spec in registry:
        out.update(required_keys_for_cell(spec, seeds, app))
    return out


@dataclass(frozen=True)
class GateVerdict:
    """Verdict record for one cell on either the legacy or exploratory track."""

    cell: str
    registry: str
    status: str
    track: str
    gates: Mapping[str, str]
    passed: bool
    criterion_changed_post_result: bool
    confirmatory: bool


@dataclass(frozen=True)
class _RowView:
    key: RowKey
    fold_sha256: str
    status: str
    ratio: float | None
    share: float | None


def _opt_float(val: object) -> float | None:
    if val is None or val == "":
        return None
    if isinstance(val, (int, float, np.floating, np.integer)):
        fval = float(val)
        return None if math.isnan(fval) else fval
    if isinstance(val, str):
        fval = float(val)
        return None if math.isnan(fval) else fval
    raise ValueError(f"expected numeric or None, got {val!r}")


def _to_row_view(row: CellResult | Mapping[str, object]) -> _RowView:
    if isinstance(row, CellResult):
        key: RowKey = (row.registry, row.generator, row.regime, int(row.seed), row.cell, row.cut)
        return _RowView(key, row.fold_sha256, row.status, row.ratio, row.share)
    key = (
        str(row["registry"]),
        str(row["generator"]),
        str(row["regime"]),
        int(cast(int | str, row["seed"])),
        str(row["cell"]),
        str(row["cut"]),
    )
    status = str(row["status"])
    return _RowView(
        key=key,
        fold_sha256=str(row["fold_sha256"]),
        status=status,
        ratio=_opt_float(row.get("ratio")),
        share=_opt_float(row.get("share")),
    )


def _validate_row_against_spec(
    rv: _RowView,
    spec_by_name: Mapping[str, lgm.CellSpec],
    app: Mapping[str, CellApplicability],
) -> None:
    if rv.status not in _VALID_STATUSES:
        raise ValueError(f"invalid status {rv.status!r} for key {rv.key}")
    reg_name, gen, regime, _seed, cell, cut = rv.key
    if cell not in spec_by_name:
        raise ValueError(f"extra key for unknown cell {cell!r}: {rv.key}")
    spec = spec_by_name[cell]
    if reg_name != spec.registry or gen not in spec.generators or regime not in _REGIMES:
        raise ValueError(f"extra key outside cell spec: {rv.key}")
    if cut != "full" and (regime != "strong" or (gen, cut) not in app[cell].required_cuts):
        raise ValueError(f"extra cut key not in applicability table: {rv.key}")


def _resolve_bundle_seeds(
    seeds_seen: set[int], *, incomplete: bool = False
) -> tuple[tuple[int, ...], str]:
    if seeds_seen == set(lgs.CONFIRM_SEEDS):
        return lgs.CONFIRM_SEEDS, "confirm"
    if seeds_seen == set(lgs.DEV_SEEDS):
        return lgs.DEV_SEEDS, "dev"
    if incomplete and seeds_seen and seeds_seen.issubset(set(lgs.CONFIRM_SEEDS)):
        return tuple(sorted(seeds_seen)), "incomplete"
    raise ValueError(
        f"unexpected seed set {sorted(seeds_seen)}; expected CONFIRM_SEEDS or DEV_SEEDS"
    )


def _check_control_keys(
    indexed: Mapping[RowKey, _RowView],
    spec: lgm.CellSpec,
    spec_by_name: Mapping[str, lgm.CellSpec],
    seeds: tuple[int, ...],
) -> None:
    if spec.status == "control":
        return
    for gen in spec.generators:
        ctrl_name = spec.control_for(gen)
        if ctrl_name is None or ctrl_name not in spec_by_name:
            raise ValueError(f"missing control spec for {spec.name!r} on {gen!r}")
        ctrl_spec = spec_by_name[ctrl_name]
        for reg in _REGIMES:
            for seed in seeds:
                ckey: RowKey = (ctrl_spec.registry, gen, reg, seed, ctrl_name, "full")
                if ckey not in indexed:
                    raise ValueError(f"missing control key {ckey} required by {spec.name!r}")


def _index_and_validate_rows(
    rows: Sequence[CellResult | Mapping[str, object]],
    spec_by_name: Mapping[str, lgm.CellSpec],
    app: Mapping[str, CellApplicability],
    *,
    incomplete: bool = False,
) -> tuple[dict[RowKey, _RowView], tuple[int, ...], str, list[str]]:
    if not rows:
        raise ValueError("rows must be non-empty")

    indexed: dict[RowKey, _RowView] = {}
    fold_hashes: dict[tuple[str, str, int], str] = {}
    seeds_seen: set[int] = set()
    cells_seen: list[str] = []
    cells_seen_set: set[str] = set()

    for raw in rows:
        rv = _to_row_view(raw)
        if rv.key in indexed:
            raise ValueError(f"duplicate row key {rv.key}")
        _validate_row_against_spec(rv, spec_by_name, app)
        _, gen, regime, seed, cell, _ = rv.key
        fold_id = (gen, regime, seed)
        prev_hash = fold_hashes.get(fold_id)
        if prev_hash is not None and prev_hash != rv.fold_sha256:
            raise ValueError(
                f"fold_sha256 mismatch for {fold_id}: {prev_hash!r} vs {rv.fold_sha256!r}"
            )
        fold_hashes[fold_id] = rv.fold_sha256
        indexed[rv.key] = rv
        seeds_seen.add(seed)
        if cell not in cells_seen_set:
            cells_seen_set.add(cell)
            cells_seen.append(cell)

    seeds, eval_mode = _resolve_bundle_seeds(seeds_seen, incomplete=incomplete)
    for cell in cells_seen:
        spec = spec_by_name[cell]
        for req_key in required_keys_for_cell(spec, seeds, app):
            if req_key not in indexed:
                raise ValueError(f"missing required key {req_key}")
        _check_control_keys(indexed, spec, spec_by_name, seeds)

    return indexed, seeds, eval_mode, cells_seen


def _exact_mean(values: Sequence[float]) -> float:
    """Compensated float64 mean so exact boundary values (e.g. nextafter(1.02, inf)) do not round down."""
    return math.fsum(values) / len(values)


def _combine_verdicts(verdicts: Sequence[str]) -> str:
    if not verdicts:
        return VERDICT_NOT_APPLICABLE
    if VERDICT_FAILED_FIT in verdicts:
        return VERDICT_FAILED_FIT
    if VERDICT_FAIL in verdicts:
        return VERDICT_FAIL
    if VERDICT_NOT_EVALUABLE in verdicts:
        return VERDICT_NOT_EVALUABLE
    return VERDICT_PASS


def _eval_paired_share_gate(
    cell_rows: Sequence[_RowView],
    ref_rows: Sequence[_RowView],
    *,
    is_lift: bool,
) -> str:
    if any(r.status != _STATUS_OK for r in cell_rows) or any(
        r.status != _STATUS_OK for r in ref_rows
    ):
        return VERDICT_FAILED_FIT
    deltas: list[float] = []
    for c_row, r_row in zip(cell_rows, ref_rows, strict=True):
        if c_row.share is not None and r_row.share is not None:
            deltas.append(float(c_row.share) - float(r_row.share))
    if len(deltas) < SEEDS_POSITIVE_MIN:
        return VERDICT_NOT_EVALUABLE
    mean_delta = _exact_mean(deltas)
    if is_lift:
        n_pos = sum(1 for d in deltas if d > 0.0)
        return (
            VERDICT_PASS
            if (mean_delta >= LIFT_MIN and n_pos >= SEEDS_POSITIVE_MIN)
            else VERDICT_FAIL
        )
    return VERDICT_PASS if mean_delta >= NO_HARM else VERDICT_FAIL


def _eval_noise_for_gen(
    cell_rows: Sequence[_RowView],
    ctrl_rows: Sequence[_RowView],
) -> tuple[str, str, str]:
    cell_failed = any(r.status != _STATUS_OK for r in cell_rows)
    ctrl_failed = any(r.status != _STATUS_OK for r in ctrl_rows)
    if cell_failed:
        return VERDICT_FAILED_FIT, VERDICT_FAILED_FIT, VERDICT_FAILED_FIT
    c_ratios = [float(cast(float, r.ratio)) for r in cell_rows]
    mean_ratio = _exact_mean(c_ratios)
    n1 = VERDICT_PASS if mean_ratio <= NOISE_MAX else VERDICT_FAIL
    if ctrl_failed:
        return n1, VERDICT_FAILED_FIT, VERDICT_FAILED_FIT
    ctrl_ratios = [float(cast(float, r.ratio)) for r in ctrl_rows]
    mean_diff = _exact_mean([c - k for c, k in zip(c_ratios, ctrl_ratios, strict=True)])
    n2 = VERDICT_PASS if mean_diff <= NOISE_PAIRED_TOL else VERDICT_FAIL
    xn = VERDICT_PASS if (mean_ratio <= X_NOISE_MAX and n2 == VERDICT_PASS) else VERDICT_FAIL
    return n1, n2, xn


def _eval_bypass_for_cut(cut_rows: Sequence[_RowView]) -> str:
    if any(r.status != _STATUS_OK for r in cut_rows):
        return VERDICT_FAILED_FIT
    valid = [float(r.share) for r in cut_rows if r.share is not None]
    if len(valid) < SEEDS_POSITIVE_MIN:
        return VERDICT_NOT_EVALUABLE
    mean_share = _exact_mean(valid)
    return VERDICT_PASS if mean_share <= CUT_MAX else VERDICT_FAIL


@dataclass(frozen=True)
class _GateEvalContext:
    indexed: Mapping[RowKey, _RowView]
    spec_by_name: Mapping[str, lgm.CellSpec]
    app: Mapping[str, CellApplicability]
    seeds: tuple[int, ...]
    eval_mode: str


def _cell_series(
    ctx: _GateEvalContext, spec: lgm.CellSpec, gen: str, reg: str, cut: str = "full"
) -> tuple[_RowView, ...]:
    return tuple(ctx.indexed[(spec.registry, gen, reg, s, spec.name, cut)] for s in ctx.seeds)


def _ctrl_series(
    ctx: _GateEvalContext, spec: lgm.CellSpec, gen: str, reg: str
) -> tuple[_RowView, ...]:
    ctrl_name = spec.control_for(gen)
    if ctrl_name is None:
        raise ValueError(f"cell {spec.name!r} has no control for {gen!r}")
    ctrl_spec = ctx.spec_by_name[ctrl_name]
    return _cell_series(ctx, ctrl_spec, gen, reg, "full")


def _evaluate_one_cell(
    ctx: _GateEvalContext, spec: lgm.CellSpec
) -> tuple[GateVerdict, GateVerdict]:
    app = ctx.app[spec.name]
    if spec.status == "control":
        leg_gates = MappingProxyType(
            dict.fromkeys(("N1", "N2", "L-strong", "H-moderate", "Path", "Bypass"), VERDICT_NOT_APPLICABLE)
        )
        exp_gates = MappingProxyType(dict.fromkeys(("X-M", "X-S", "X-N"), VERDICT_NOT_APPLICABLE))
        return (
            GateVerdict(spec.name, spec.registry, spec.status, "legacy", leg_gates, False, False, True),
            GateVerdict(spec.name, spec.registry, spec.status, "exploratory", exp_gates, False, True, False),
        )

    if ctx.eval_mode in {"dev", "incomplete"}:
        uneval = (
            VERDICT_UNEVALUATED_DEV
            if ctx.eval_mode == "dev"
            else VERDICT_UNEVALUATED_INCOMPLETE
        )
        leg_gates = MappingProxyType({
            "N1": uneval if app.noise_generators else VERDICT_NOT_APPLICABLE,
            "N2": uneval if app.noise_generators else VERDICT_NOT_APPLICABLE,
            "L-strong": uneval if app.signal_generators else VERDICT_NOT_APPLICABLE,
            "H-moderate": uneval if app.signal_generators else VERDICT_NOT_APPLICABLE,
            "Path": uneval if app.path_cut is not None else VERDICT_NOT_APPLICABLE,
            "Bypass": uneval if app.bypass_cuts else VERDICT_NOT_APPLICABLE,
        })
        exp_gates = MappingProxyType({
            "X-M": uneval if app.signal_generators else VERDICT_NOT_APPLICABLE,
            "X-S": uneval if app.signal_generators else VERDICT_NOT_APPLICABLE,
            "X-N": uneval if app.noise_generators else VERDICT_NOT_APPLICABLE,
        })
        return (
            GateVerdict(spec.name, spec.registry, spec.status, "legacy", leg_gates, False, False, True),
            GateVerdict(spec.name, spec.registry, spec.status, "exploratory", exp_gates, False, True, False),
        )

    noise_triples = [
        _eval_noise_for_gen(_cell_series(ctx, spec, gen, "noise"), _ctrl_series(ctx, spec, gen, "noise"))
        for gen in app.noise_generators
    ]
    n1 = _combine_verdicts([t[0] for t in noise_triples])
    n2 = _combine_verdicts([t[1] for t in noise_triples])
    xn = _combine_verdicts([t[2] for t in noise_triples])

    l_strong = _combine_verdicts([
        _eval_paired_share_gate(
            _cell_series(ctx, spec, gen, "strong"), _ctrl_series(ctx, spec, gen, "strong"), is_lift=True
        )
        for gen in app.signal_generators
    ])
    h_moderate = _combine_verdicts([
        _eval_paired_share_gate(
            _cell_series(ctx, spec, gen, "moderate"),
            _ctrl_series(ctx, spec, gen, "moderate"),
            is_lift=False,
        )
        for gen in app.signal_generators
    ])
    xm = _combine_verdicts([
        _eval_paired_share_gate(
            _cell_series(ctx, spec, gen, "moderate"),
            _ctrl_series(ctx, spec, gen, "moderate"),
            is_lift=True,
        )
        for gen in app.signal_generators
    ])
    xs = _combine_verdicts([
        _eval_paired_share_gate(
            _cell_series(ctx, spec, gen, "strong"),
            _ctrl_series(ctx, spec, gen, "strong"),
            is_lift=False,
        )
        for gen in app.signal_generators
    ])

    if app.path_cut is None:
        path_v = VERDICT_NOT_APPLICABLE
    else:
        p_gen, p_cut = app.path_cut
        path_v = _eval_paired_share_gate(
            _cell_series(ctx, spec, p_gen, "strong", "full"),
            _cell_series(ctx, spec, p_gen, "strong", p_cut),
            is_lift=True,
        )

    bypass_v = _combine_verdicts([
        _eval_bypass_for_cut(_cell_series(ctx, spec, b_gen, "strong", b_cut))
        for b_gen, b_cut in app.bypass_cuts
    ])

    leg_dict = {
        "N1": n1,
        "N2": n2,
        "L-strong": l_strong,
        "H-moderate": h_moderate,
        "Path": path_v,
        "Bypass": bypass_v,
    }
    exp_dict = {"X-M": xm, "X-S": xs, "X-N": xn}
    applicable_leg = [v for v in leg_dict.values() if v != VERDICT_NOT_APPLICABLE]
    leg_passed = (
        spec.status == "candidate"
        and bool(applicable_leg)
        and all(v == VERDICT_PASS for v in applicable_leg)
    )
    exp_passed = all(v == VERDICT_PASS for v in exp_dict.values())
    return (
        GateVerdict(
            spec.name, spec.registry, spec.status, "legacy", MappingProxyType(leg_dict), leg_passed, False, True
        ),
        GateVerdict(
            spec.name,
            spec.registry,
            spec.status,
            "exploratory",
            MappingProxyType(exp_dict),
            exp_passed,
            True,
            False,
        ),
    )


def evaluate_gates(
    rows: Sequence[CellResult | Mapping[str, object]],
    *,
    registry: Sequence[lgm.CellSpec] = lgm.REGISTRY,
    incomplete: bool = False,
) -> dict[str, GateVerdict]:
    """Pure gate evaluator returning separate legacy and exploratory verdicts per cell."""
    spec_by_name = {spec.name: spec for spec in registry}
    app = build_applicability(registry)
    indexed, seeds, eval_mode, cells_seen = _index_and_validate_rows(
        rows, spec_by_name, app, incomplete=incomplete
    )
    missing_cells = [spec.name for spec in registry if spec.name not in cells_seen]
    if missing_cells:
        raise ValueError(f"missing required registry cell(s): {missing_cells}")
    ctx = _GateEvalContext(indexed, spec_by_name, app, seeds, eval_mode)
    verdicts: dict[str, GateVerdict] = {}
    for spec in registry:
        leg, exp = _evaluate_one_cell(ctx, spec)
        verdicts[f"{spec.name}:legacy"] = leg
        verdicts[f"{spec.name}:exploratory"] = exp
    return verdicts


# ---------------------------------------------------------------------------
# T9-run: Machine class, A3 per-key ownership, atomic checkpoints, and CLI
# ---------------------------------------------------------------------------

_GENERATORS_ORDER: tuple[str, ...] = ("known1hop", "twohop", "falseedge", "screened")
_VALID_BATCHES = frozenset({"primary", "secondary", "all"})
_CHECKPOINT_SCHEMA_VERSION = 1

_ARRAY_FIELDS: tuple[str, ...] = (
    "y_test",
    "pred_ols_start",
    "pred_oracle",
    "pred_raw",
    "pred_calibrated",
    "linear_terms",
    "linear_terms_train",
    "pred_head",
    "g_train",
    "g_test",
    "decoder_hidden_train",
    "decoder_hidden_test",
    "xfit_oof_g",
    "xfit_oof_r",
    "xfit_oof_s",
)
_REQUIRED_FIT_INDEP_ARRAYS = frozenset({"y_test", "pred_ols_start", "pred_oracle"})
_REQUIRED_OK_PRED_ARRAYS = frozenset({"pred_raw", "pred_calibrated"})

_SCRIPT_NAMES: tuple[str, ...] = (
    "lg_experiment.py",
    "lg_models.py",
    "lg_synthetic.py",
    "d066_synthetic.py",
    "d066_paired.py",
    "d066_leakdown.py",
)


class CorruptCheckpointError(RuntimeError):
    """Raised when a committed checkpoint fails schema or digest verification."""


@dataclass(frozen=True)
class MachineClass:
    """Hardware and runtime fingerprint identifying one machine class (A3 7.9)."""

    cpu_arch: str
    cpu_model: str
    isa_flags: tuple[str, ...]
    image_id: str
    torch_version: str
    thread_count: int


def _read_linux_cpuinfo() -> tuple[str, tuple[str, ...]]:
    cpuinfo = Path("/proc/cpuinfo")
    if not cpuinfo.is_file():
        return platform.processor() or "unknown", ()
    model = ""
    flags: set[str] = set()
    for line in cpuinfo.read_text(encoding="utf-8", errors="replace").splitlines():
        if ":" not in line:
            continue
        key, val = (part.strip() for part in line.split(":", 1))
        if not model and key in {"model name", "Hardware", "CPU part"}:
            model = val
        if key in {"flags", "Features"}:
            flags.update(tok for tok in val.split() if tok)
    return model or platform.processor() or "unknown", tuple(sorted(flags))


PINNED_ARM64_IMAGE_ID = (
    "sha256:16066c728bff70057b7b046db7695e9fb72ef8d2d549ffa8442a0b5311f8b0f9"
)
APPROVED_IMAGE_IDS: Mapping[str, frozenset[str]] = MappingProxyType({
    "aarch64": frozenset({PINNED_ARM64_IMAGE_ID}),
    "arm64": frozenset({PINNED_ARM64_IMAGE_ID}),
    "x86_64": frozenset(),
})
PINNED_PAIRED_CSV_SHA256 = "1716e0f4352fc2cd97217a500024d550d8a4705552e62708ffcd50460ae69216"
PINNED_PAIRED_NPZ_SHA256 = "8f55a53ce26d4ad53e9d2882c2c407a9384c2ea7a0768771d6cc0f030f59a4a0"
_IMAGE_ID_RE = re.compile(r"^sha256:[0-9a-f]{64}$")


def load_approved_images(path: Path) -> dict[str, frozenset[str]]:
    """Load an external approved-images JSON mapping architecture -> sha256 digest(s)."""
    target = Path(path)
    _check_outside_repo(target)
    if not target.is_file():
        raise ValueError(f"approved-images file not found: {target}")
    try:
        raw = json.loads(target.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ValueError(f"invalid approved-images JSON at {target}: {exc}") from exc
    if not isinstance(raw, Mapping) or not raw:
        raise ValueError(f"approved-images file {target} must be a non-empty JSON object")
    out: dict[str, frozenset[str]] = {}
    for arch, val in raw.items():
        if not isinstance(arch, str) or not arch.strip():
            raise ValueError(f"approved-images architecture key must be a non-empty string, got {arch!r}")
        items = (val,) if isinstance(val, str) else tuple(val) if isinstance(val, list) else ()
        if not items or not all(isinstance(d, str) and _IMAGE_ID_RE.match(d.strip()) for d in items):
            raise ValueError(
                f"approved-images entry for {arch!r} must be sha256:<64 hex chars> or list thereof"
            )
        out[arch.strip()] = frozenset(d.strip() for d in items)
    return out


def validate_approved_image(
    mc: MachineClass,
    *,
    approved_images: Path | Mapping[str, frozenset[str]] | None = None,
) -> None:
    """Require an approved architecture-specific image digest (provenance guard; launcher supplies image_id)."""
    img = mc.image_id.strip()
    if not img or not _IMAGE_ID_RE.match(img):
        raise ValueError(
            f"missing or malformed image_id {mc.image_id!r}; expected sha256:<64 hex chars>"
        )
    if approved_images is None:
        table = APPROVED_IMAGE_IDS
    elif isinstance(approved_images, Mapping):
        table = approved_images
    else:
        table = load_approved_images(Path(approved_images))
    approved = table.get(mc.cpu_arch)
    if not approved or img not in approved:
        raise ValueError(
            f"image_id {img!r} is not in approved digests for architecture {mc.cpu_arch!r}"
        )


def detect_box_id() -> str:
    """Per-box SHA-256 fingerprint from Linux boot/machine IDs, stable across container runs on one box."""
    parts: list[str] = []
    for label, path in (
        ("boot_id", Path("/proc/sys/kernel/random/boot_id")),
        ("machine_id", Path("/etc/machine-id")),
    ):
        if path.is_file():
            val = path.read_text(encoding="utf-8", errors="replace").strip()
            if val:
                parts.append(f"{label}={val}")
    if not parts:
        parts.append(f"hostname={socket.gethostname()}")
    return hashlib.sha256("\n".join(parts).encode("utf-8")).hexdigest()


def detect_machine_class(*, image_id: str | None = None) -> MachineClass:
    """Detect the current machine class for checkpoint isolation and receipts."""
    model, flags = _read_linux_cpuinfo()
    raw_image = image_id if image_id is not None else os.environ.get("ABACUS_IMAGE_ID", "")
    return MachineClass(
        cpu_arch=platform.machine(),
        cpu_model=model,
        isa_flags=flags,
        image_id=raw_image.strip(),
        torch_version=str(torch.__version__),
        thread_count=int(torch.get_num_threads()),
    )


def machine_class_id(mc: MachineClass) -> str:
    """Canonical SHA-256 digest of ``MachineClass``."""
    encoded = json.dumps(asdict(mc), sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


def script_source_hashes() -> dict[str, str]:
    """SHA-256 digest of each diagnostic script and ``src/abacus_core/model`` source file."""
    hashes = {
        name: hashlib.sha256((_THIS_DIR / name).read_bytes()).hexdigest()
        for name in _SCRIPT_NAMES
    }
    hashes.update(paired._model_source_hashes())
    return hashes


def cut_edges_for(generator: str, cut_name: str) -> frozenset[tuple[int, int]]:
    """Return the edge set removed by ``cut_name`` on ``generator``."""
    if cut_name == "full":
        return frozenset()
    if cut_name == "NC1":
        if generator == "known1hop":
            return frozenset({(syn.NBR, syn.CPI)})
        if generator == "twohop":
            return frozenset({(4, 1), (5, 2), (6, 3)})
    if cut_name == "NC2" and generator == "twohop":
        return frozenset({(5, 2)})
    raise ValueError(f"unsupported cut {cut_name!r} for generator {generator!r}")


def make_fold_for(
    generator: str,
    regime: str,
    seed: int,
    *,
    n_train: int = syn.B,
    n_test: int = syn.N_TEST,
) -> lgs.GraphFold:
    """Instantiate one synthetic fold for ``(generator, regime, seed)``."""
    if generator == "known1hop":
        d066_kind = "signal" if regime == "moderate" else regime
        return lgs.from_d066(syn.make_fold(seed, d066_kind, n_train=n_train, n_test=n_test))
    if generator == "twohop":
        return lgs.make_two_hop_fold(seed, regime, n_train=n_train, n_test=n_test)
    if generator == "falseedge":
        return lgs.make_false_edge_fold(seed, regime, n_train=n_train, n_test=n_test)
    if generator == "screened":
        return lgs.make_screened_fold(seed, regime, n_train=n_train, n_test=n_test)
    if generator == "nonlin":
        return lgs.make_nonlin_fold(seed, regime, n_train=n_train, n_test=n_test)
    raise ValueError(f"unknown generator {generator!r}")


type FoldCacheKey = tuple[int, str, str, int, int]


@dataclass(frozen=True)
class WorkUnit:
    """One work unit ``(seed, fit key, repeat)`` under A3 7.2."""

    tier: str
    seed: int
    generator: str
    regime: str
    cell: str
    kind: str
    cut: str = "full"
    inner_split: int = -1
    repeat: int = 0
    n_train: int = syn.B
    canonical_cell: str = ""
    n_test: int = syn.N_TEST
    fit_config: syn.FitConfig = syn.DEFAULT_FIT_CONFIG
    draw: int = 0
    edge_token: str = ""
    registry_fit_key: str = ""
    levels_json: str = ""

    @property
    def is_sgd_fit(self) -> bool:
        return self.kind in {"head", "full", "inner", "cut"}


def _bind_unit(
    unit: WorkUnit,
    cfg: syn.FitConfig | None = None,
    n_test: int | None = None,
) -> WorkUnit:
    eff_cfg = unit.fit_config if cfg is None else cfg
    eff_nt = unit.n_test if n_test is None else n_test
    if eff_cfg == unit.fit_config and eff_nt == unit.n_test:
        return unit
    return replace(unit, n_test=eff_nt, fit_config=eff_cfg)


def _fit_key_payload(unit: WorkUnit) -> dict[str, object]:
    if unit.registry_fit_key:
        # Tier-independent effective identity so shared keys resolve to one checkpoint across tiers.
        return {
            "registry_fit_key": unit.registry_fit_key,
            "n_train": unit.n_train,
            "n_test": unit.n_test,
            "fit_config": asdict(unit.fit_config),
            "seed": unit.seed,
            "generator": unit.generator,
            "regime": unit.regime,
            "kind": unit.kind,
            "draw": unit.draw,
            "edge_token": unit.edge_token,
            "inner_split": unit.inner_split,
        }
    return {
        "tier": unit.tier,
        "n_train": unit.n_train,
        "n_test": unit.n_test,
        "fit_config": asdict(unit.fit_config),
        "seed": unit.seed,
        "generator": unit.generator,
        "regime": unit.regime,
        "kind": unit.kind,
        "cell": unit.canonical_cell or unit.cell,
        "cut": unit.cut,
        "inner_split": unit.inner_split,
    }


def _execution_id_payload(unit: WorkUnit) -> dict[str, object]:
    return {"fit_key": _fit_key_payload(unit), "repeat": unit.repeat}


def fit_key_digest(unit: WorkUnit) -> str:
    """SHA-256 of the unit's fit key (shared by deliberate repeats like T1 G20 on twohop)."""
    encoded = json.dumps(_fit_key_payload(unit), sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


def execution_id_digest(unit: WorkUnit) -> str:
    """SHA-256 of the unit's execution identity (fit key + repeat)."""
    encoded = json.dumps(_execution_id_payload(unit), sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


def key_digest(
    unit: WorkUnit,
    mc_id: str,
    *,
    cfg: syn.FitConfig | None = None,
    n_test: int | None = None,
) -> str:
    """A3 7.2 key identity: SHA-256 of execution identity plus machine-class ID."""
    eff = _bind_unit(unit, cfg, n_test)
    payload = {"execution_id": _execution_id_payload(eff), "machine_class_id": mc_id}
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


def checkpoint_dir(work_root: Path, digest: str) -> Path:
    """Sharded committed checkpoint directory ``checkpoints/<aa>/<digest>``."""
    return work_root / "checkpoints" / digest[:2] / digest


def lock_file_path(work_root: Path, digest: str) -> Path:
    """Sharded per-key flock file ``locks/<aa>/<digest>.lock``."""
    return work_root / "locks" / digest[:2] / f"{digest}.lock"


def _spec_in_batch(spec: lgm.CellSpec, batch: str) -> bool:
    if batch == "all":
        return True
    if batch == "primary":
        return spec.status != "secondary"
    if batch == "secondary":
        return spec.status == "secondary"
    raise ValueError(f"unknown batch {batch!r}")


@dataclass
class _FoldBuckets:
    head: list[WorkUnit]
    full: list[WorkUnit]
    inner: list[WorkUnit]
    cut: list[WorkUnit]
    derived: list[WorkUnit]


def _append_spec_units(
    buckets: _FoldBuckets,
    spec: lgm.CellSpec,
    fold_key: tuple[int, str, str],
    app: CellApplicability,
    dims: tuple[int, int, syn.FitConfig],
) -> None:
    seed, gen, reg = fold_key
    n_train, n_test, cfg = dims
    opts = dict(spec.options)
    if spec.has_network:
        is_g20_repeat = spec.name == "G20" and gen == "twohop"
        buckets.full.append(
            WorkUnit(
                "T1",
                seed,
                gen,
                reg,
                spec.name,
                "full",
                repeat=1 if is_g20_repeat else 0,
                n_train=n_train,
                canonical_cell="A00" if is_g20_repeat else spec.name,
                n_test=n_test,
                fit_config=cfg,
            )
        )
    else:
        if spec.base_cell is not None and "xfit_source" not in opts:
            n_folds = int(opts.get("xfit_folds", XFIT_FOLDS))
            buckets.inner.extend(
                WorkUnit(
                    "T1",
                    seed,
                    gen,
                    reg,
                    spec.name,
                    "inner",
                    inner_split=k,
                    n_train=n_train,
                    n_test=n_test,
                    fit_config=cfg,
                )
                for k in range(n_folds)
            )
        buckets.derived.append(
            WorkUnit("T1", seed, gen, reg, spec.name, "derived", n_train=n_train, n_test=n_test, fit_config=cfg)
        )

    if reg != "strong":
        return
    for cut_gen, cut_name in app.required_cuts:
        if cut_gen != gen:
            continue
        target = buckets.cut if spec.has_network else buckets.derived
        kind = "cut" if spec.has_network else "derived"
        target.append(
            WorkUnit(
                "T1",
                seed,
                gen,
                reg,
                spec.name,
                kind,
                cut=cut_name,
                n_train=n_train,
                n_test=n_test,
                fit_config=cfg,
            )
        )


def _fold_work_units(
    fold_key: tuple[int, str, str],
    registry: Sequence[lgm.CellSpec],
    app: Mapping[str, CellApplicability],
    batch_and_dims: tuple[str, int, int, syn.FitConfig],
) -> list[WorkUnit]:
    seed, gen, reg = fold_key
    batch, n_train, n_test, cfg = batch_and_dims
    dims = (n_train, n_test, cfg)
    buckets = _FoldBuckets([], [], [], [], [])

    if batch in {"all", "primary"}:
        buckets.head.append(
            WorkUnit("T1", seed, gen, reg, "head_only", "head", n_train=n_train, n_test=n_test, fit_config=cfg)
        )

    for spec in registry:
        if _spec_in_batch(spec, batch) and gen in spec.generators:
            _append_spec_units(buckets, spec, fold_key, app[spec.name], dims)

    if batch in {"all", "primary"}:
        if gen in {"known1hop", "twohop", "falseedge"} and any(s.name == "A00" for s in registry):
            buckets.derived.append(
                WorkUnit("T1", seed, gen, reg, "MC1", "derived", n_train=n_train, n_test=n_test, fit_config=cfg)
            )
        buckets.derived.append(
            WorkUnit("T1", seed, gen, reg, "PC3", "derived", n_train=n_train, n_test=n_test, fit_config=cfg)
        )

    return [*buckets.head, *buckets.full, *buckets.inner, *buckets.cut, *buckets.derived]


class EnumerateUnitsKwargs(TypedDict, total=False):
    registry: Sequence[lgm.CellSpec]
    batch: str
    n_train: int
    n_test: int
    cfg: syn.FitConfig


_ENUM_UNITS_KWARGS = frozenset({"registry", "batch", "n_train", "n_test", "cfg"})


def enumerate_t1_work_units(
    seeds: Sequence[int],
    **kwargs: Unpack[EnumerateUnitsKwargs],
) -> tuple[WorkUnit, ...]:
    """Enumerate T1 work units in A3 7.4 order: tier -> seed -> generator -> regime -> key."""
    unknown = set(kwargs) - _ENUM_UNITS_KWARGS
    if unknown:
        raise TypeError(f"enumerate_t1_work_units() got unexpected keyword argument(s): {sorted(unknown)}")
    registry = kwargs.get("registry", lgm.REGISTRY)
    batch = kwargs.get("batch", "all")
    n_train = kwargs.get("n_train", syn.B)
    n_test = kwargs.get("n_test", syn.N_TEST)
    cfg = kwargs.get("cfg", syn.DEFAULT_FIT_CONFIG)
    if batch not in _VALID_BATCHES:
        raise ValueError(f"batch must be one of {sorted(_VALID_BATCHES)}, got {batch!r}")
    app = build_applicability(registry)
    units: list[WorkUnit] = []
    for seed in seeds:
        for gen in _GENERATORS_ORDER:
            for reg in _REGIMES:
                units.extend(
                    _fold_work_units((int(seed), gen, reg), registry, app, (batch, n_train, n_test, cfg))
                )
    return tuple(units)


def t1_fit_counts(
    registry: Sequence[lgm.CellSpec] = lgm.REGISTRY,
    seeds: Sequence[int] = lgs.CONFIRM_SEEDS,
) -> dict[str, int]:
    """Derive exact T1 SGD fit counts directly from ``registry`` and ``APPLICABILITY``."""
    units = enumerate_t1_work_units(seeds, registry=registry, batch="all")
    sgd = [u for u in units if u.is_sgd_fit]
    unique_keys = {fit_key_digest(u) for u in sgd}
    repeats = sum(1 for u in sgd if u.repeat > 0)
    per_fold: dict[tuple[str, str, int], int] = {}
    for u in sgd:
        fk = (u.generator, u.regime, u.seed)
        per_fold[fk] = per_fold.get(fk, 0) + 1
    return {
        "sgd_fits": len(sgd),
        "unique_sgd_fit_keys": len(unique_keys),
        "repeat_sgd_fits": repeats,
        "max_fits_per_fold": max(per_fold.values()) if per_fold else 0,
        "derived_rows": len(units) - len(sgd),
    }


def _serialize_result(result: CellResult) -> tuple[bytes, dict[str, np.ndarray]]:
    scalar_row: dict[str, object] = {}
    arrays: dict[str, np.ndarray] = {}
    for field_name, val in result.__dict__.items():
        if field_name in _ARRAY_FIELDS:
            if val is not None:
                arrays[field_name] = np.asarray(val)
        else:
            scalar_row[field_name] = val
    row_bytes = (json.dumps(scalar_row, sort_keys=True, separators=(",", ":")) + "\n").encode("utf-8")
    return row_bytes, arrays


def _arrays_to_npz_bytes(arrays: Mapping[str, np.ndarray]) -> bytes:
    buf = io.BytesIO()
    np.savez(buf, **arrays)  # type: ignore[arg-type]
    return buf.getvalue()


def _validate_checkpoint_schema(
    row: Mapping[str, object],
    arr_names: set[str],
    npz_data: Mapping[str, np.ndarray],
) -> None:
    status = row.get("status")
    if status not in _VALID_STATUSES:
        raise CorruptCheckpointError(f"invalid status {status!r}")
    if not _REQUIRED_FIT_INDEP_ARRAYS.issubset(arr_names):
        missing = sorted(_REQUIRED_FIT_INDEP_ARRAYS - arr_names)
        raise CorruptCheckpointError(f"missing fit-independent arrays {missing}")
    if status == _STATUS_OK:
        if not _REQUIRED_OK_PRED_ARRAYS.issubset(arr_names):
            missing = sorted(_REQUIRED_OK_PRED_ARRAYS - arr_names)
            raise CorruptCheckpointError(f"ok row missing prediction arrays {missing}")
        for name in _REQUIRED_OK_PRED_ARRAYS:
            if not bool(np.isfinite(npz_data[name]).all()):
                raise CorruptCheckpointError(f"ok row has non-finite values in {name}")
    elif _REQUIRED_OK_PRED_ARRAYS & arr_names:
        raise CorruptCheckpointError("failed row must not contain pred_raw or pred_calibrated")


@dataclass(frozen=True)
class _ExpectedCheckpoint:
    digest: str
    mc_id: str
    registry_sha: str
    script_hashes: Mapping[str, str]
    fold_sha: str
    fit_config: Mapping[str, object]
    n_train: int
    n_test: int
    fit_pin: lgfp.VerifiedFitPin | None = None


def _check_meta_integrity(
    meta: Mapping[str, object],
    row: Mapping[str, object],
    row_bytes: bytes,
    arr_bytes: bytes,
    expected: _ExpectedCheckpoint,
) -> str | None:
    exec_id = meta.get("execution_id")
    if not isinstance(exec_id, Mapping):
        return "missing execution_id"
    recomp_digest = hashlib.sha256(
        json.dumps(
            {"execution_id": exec_id, "machine_class_id": expected.mc_id},
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    ).hexdigest()
    checks = (
        (meta.get("schema_version") != _CHECKPOINT_SCHEMA_VERSION, "unexpected schema_version"),
        (meta.get("key_digest") != expected.digest, "key_digest mismatch"),
        (recomp_digest != expected.digest, "execution_id digest mismatch"),
        (meta.get("machine_class_id") != expected.mc_id, "machine_class_id mismatch"),
        (hashlib.sha256(row_bytes).hexdigest() != meta.get("row_sha256"), "row.json digest mismatch"),
        (
            hashlib.sha256(arr_bytes).hexdigest() != meta.get("arrays_sha256"),
            "arrays.npz digest mismatch",
        ),
        (meta.get("fold_sha256") != expected.fold_sha, "fold_sha256 mismatch"),
        (row.get("fold_sha256") != expected.fold_sha, "row fold_sha256 mismatch"),
        (meta.get("n_train") != expected.n_train, "n_train mismatch"),
        (meta.get("n_test") != expected.n_test, "n_test mismatch"),
        (meta.get("fit_config") != dict(expected.fit_config), "fit_config mismatch"),
    )
    for failed, msg in checks:
        if failed:
            return msg
    return None


def _check_meta_provenance(
    meta: Mapping[str, object], expected: _ExpectedCheckpoint
) -> tuple[str, str | None]:
    if (
        meta.get("registry_sha256") == expected.registry_sha
        and meta.get("script_hashes") == dict(expected.script_hashes)
    ):
        return "valid", None
    if expected.fit_pin is not None and expected.fit_pin.matches_checkpoint_provenance(meta):
        return "valid", None
    if meta.get("registry_sha256") != expected.registry_sha:
        return "stale_registry", "registry_sha256 mismatch"
    return "stale_registry", "script_hashes mismatch"


def _read_and_check_dir(cdir: Path, expected: _ExpectedCheckpoint) -> tuple[str, str | None]:
    """Return ``('valid' | 'stale_registry' | 'corrupt', reason)`` for an existing directory."""
    meta_path, row_path, arr_path = cdir / "meta.json", cdir / "row.json", cdir / "arrays.npz"
    if not (meta_path.is_file() and row_path.is_file() and arr_path.is_file()):
        return "corrupt", "missing meta.json, row.json or arrays.npz"
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        row_bytes = row_path.read_bytes()
        arr_bytes = arr_path.read_bytes()
        row = json.loads(row_bytes.decode("utf-8"))
        integrity_err = _check_meta_integrity(meta, row, row_bytes, arr_bytes, expected)
        if integrity_err is not None:
            return "corrupt", integrity_err
        if "readings_sha256" in meta:
            r_path = cdir / "readings.json"
            if not r_path.is_file():
                return "corrupt", "missing readings.json"
            if hashlib.sha256(r_path.read_bytes()).hexdigest() != meta["readings_sha256"]:
                return "corrupt", "readings.json digest mismatch"
        with np.load(arr_path, allow_pickle=False) as npz:
            arr_names = set(npz.files)
            loaded = {k: npz[k] for k in arr_names}
        _validate_checkpoint_schema(row, arr_names, loaded)
    except (OSError, ValueError, UnicodeDecodeError, CorruptCheckpointError) as exc:
        return "corrupt", f"invalid checkpoint: {exc}"
    return _check_meta_provenance(meta, expected)


def _assert_staged_valid(stage_dir: Path, expected: _ExpectedCheckpoint) -> None:
    state, reason = _read_and_check_dir(stage_dir, expected)
    if state != "valid":
        raise CorruptCheckpointError(f"staged checkpoint failed validation: {reason}")


def load_checkpoint_result(cdir: Path) -> CellResult:
    """Load a committed checkpoint directory into a ``CellResult``."""
    row = json.loads((cdir / "row.json").read_text(encoding="utf-8"))
    with np.load(cdir / "arrays.npz", allow_pickle=False) as npz:
        arrs = {k: npz[k].copy() for k in npz.files}
    kwargs: dict[str, object] = dict(row)
    for name in _ARRAY_FIELDS:
        if name in arrs:
            kwargs[name] = arrs[name]
    return CellResult(**kwargs)  # type: ignore[arg-type]


def _stage_and_commit_checkpoint(
    cdir: Path,
    unit: WorkUnit,
    result: CellResult,
    mc: MachineClass,
    commit_ctx: tuple[object, ...],
) -> None:
    reg_sha = cast(str, commit_ctx[0])
    app_sha = cast(str, commit_ctx[1])
    s_hashes = cast(Mapping[str, str], commit_ctx[2])
    after_stage_hook = cast(Callable[[Path], None] | None, commit_ctx[3])
    readings_payload = (
        cast(Mapping[str, object] | None, commit_ctx[4]) if len(commit_ctx) > 4 else None
    )
    mc_id = machine_class_id(mc)
    digest = key_digest(unit, mc_id)
    fit_cfg_dict = asdict(unit.fit_config)
    cdir.parent.mkdir(parents=True, exist_ok=True)
    stage_dir = cdir.parent / f".tmp-{digest}-{os.getpid()}-{uuid.uuid4().hex[:8]}"
    stage_dir.mkdir(parents=True, exist_ok=False)
    try:
        row_bytes, arrays = _serialize_result(result)
        arr_bytes = _arrays_to_npz_bytes(arrays)
        (stage_dir / "row.json").write_bytes(row_bytes)
        (stage_dir / "arrays.npz").write_bytes(arr_bytes)
        readings_sha: str | None = None
        if readings_payload is not None:
            r_bytes = (
                json.dumps(dict(readings_payload), sort_keys=True, indent=2) + "\n"
            ).encode("utf-8")
            (stage_dir / "readings.json").write_bytes(r_bytes)
            readings_sha = hashlib.sha256(r_bytes).hexdigest()
        if after_stage_hook is not None:
            after_stage_hook(stage_dir)
        meta: dict[str, object] = {
            "schema_version": _CHECKPOINT_SCHEMA_VERSION,
            "key_digest": digest,
            "execution_id": _execution_id_payload(unit),
            "machine_class_id": mc_id,
            "machine_class": asdict(mc),
            "registry_sha256": reg_sha,
            "applicability_sha256": app_sha,
            "fold_sha256": result.fold_sha256,
            "n_train": unit.n_train,
            "n_test": unit.n_test,
            "fit_config": fit_cfg_dict,
            "script_hashes": dict(s_hashes),
            "row_sha256": hashlib.sha256(row_bytes).hexdigest(),
            "arrays_sha256": hashlib.sha256(arr_bytes).hexdigest(),
            "status": result.status,
        }
        if readings_sha is not None:
            meta["readings_sha256"] = readings_sha
        (stage_dir / "meta.json").write_text(
            json.dumps(meta, sort_keys=True, indent=2) + "\n", encoding="utf-8"
        )
        _assert_staged_valid(
            stage_dir,
            _ExpectedCheckpoint(
                digest,
                mc_id,
                reg_sha,
                s_hashes,
                result.fold_sha256,
                fit_cfg_dict,
                unit.n_train,
                unit.n_test,
            ),
        )
        if cdir.exists():
            stale_dir = cdir.parent / f".stale-{digest}-{os.getpid()}-{uuid.uuid4().hex[:8]}"
            cdir.rename(stale_dir)
            shutil.rmtree(stale_dir, ignore_errors=True)
        stage_dir.rename(cdir)
    except BaseException:
        shutil.rmtree(stage_dir, ignore_errors=True)
        raise


@dataclass(frozen=True)
class CheckpointInspection:
    """Validation summary across a list of work units (A3 7.6)."""

    total: int
    terminal_ok: int
    terminal_failed: int
    missing_keys: tuple[str, ...]
    corrupt_keys: tuple[tuple[str, str], ...]


def _unit_expected_fold_sha(
    unit: WorkUnit,
    spec_by_name: Mapping[str, lgm.CellSpec],
    fold_cache: dict[FoldCacheKey, lgs.GraphFold],
    inner_cache: dict[tuple[FoldCacheKey, int, int], lgs.GraphFold],
) -> str:
    fk: FoldCacheKey = (unit.seed, unit.generator, unit.regime, unit.n_train, unit.n_test)
    fold = fold_cache.get(fk)
    if fold is None:
        fold = make_fold_for(
            unit.generator, unit.regime, unit.seed, n_train=unit.n_train, n_test=unit.n_test
        )
        fold_cache[fk] = fold
    if unit.kind != "inner":
        return fold.fold_sha256
    n_folds = (
        XFIT_FOLDS
        if unit.registry_fit_key
        else int(dict(spec_by_name[unit.cell].options).get("xfit_folds", XFIT_FOLDS))
    )
    ik = (fk, unit.inner_split, n_folds)
    inner = inner_cache.get(ik)
    if inner is None:
        inner = make_xfit_inner_fold(fold, unit.inner_split, n_folds)
        inner_cache[ik] = inner
    return inner.fold_sha256


class _StreamingFoldDigests:
    """Compute outer/inner fold SHA-256 and fold metadata while keeping at most one outer fold live."""

    def __init__(self, external_cache: Mapping[FoldCacheKey, lgs.GraphFold] | None = None) -> None:
        self._external = external_cache
        self._active_fk: FoldCacheKey | None = None
        self._active_fold: lgs.GraphFold | None = None
        self.outer_sha: dict[FoldCacheKey, str] = {}
        self.outer_meta: dict[tuple[str, str, int], dict[str, str]] = {}
        self.inner_sha: dict[tuple[FoldCacheKey, int, int], str] = {}

    def _get_outer(self, unit: WorkUnit) -> lgs.GraphFold:
        fk: FoldCacheKey = (unit.seed, unit.generator, unit.regime, unit.n_train, unit.n_test)
        if self._external is not None and fk in self._external:
            fold = self._external[fk]
        elif self._active_fk == fk and self._active_fold is not None:
            fold = self._active_fold
        else:
            # Drop the previous fold before allocating the next to keep peak live folds <= 1.
            self._active_fold = None
            self._active_fk = None
            fold = make_fold_for(
                unit.generator, unit.regime, unit.seed, n_train=unit.n_train, n_test=unit.n_test
            )
            self._active_fk = fk
            self._active_fold = fold
        if fk not in self.outer_sha:
            self.outer_sha[fk] = fold.fold_sha256
            self.outer_meta[(unit.generator, unit.regime, unit.seed)] = fold_metadata_row(
                fold, unit.seed
            )
        return fold

    def expected_fold_sha(
        self, unit: WorkUnit, spec_by_name: Mapping[str, lgm.CellSpec]
    ) -> str:
        fk: FoldCacheKey = (unit.seed, unit.generator, unit.regime, unit.n_train, unit.n_test)
        if unit.kind != "inner":
            cached = self.outer_sha.get(fk)
            return cached if cached is not None else self._get_outer(unit).fold_sha256
        n_folds = (
            XFIT_FOLDS
            if unit.registry_fit_key
            else int(dict(spec_by_name[unit.cell].options).get("xfit_folds", XFIT_FOLDS))
        )
        ik = (fk, unit.inner_split, n_folds)
        cached_inner = self.inner_sha.get(ik)
        if cached_inner is not None:
            return cached_inner
        inner = make_xfit_inner_fold(self._get_outer(unit), unit.inner_split, n_folds)
        sha = inner.fold_sha256
        self.inner_sha[ik] = sha
        return sha

    def clear_active(self) -> None:
        self._active_fold = None
        self._active_fk = None


class InspectCheckpointsKwargs(TypedDict, total=False):
    registry: Sequence[lgm.CellSpec]
    machine_class: MachineClass | None
    cfg: syn.FitConfig | None
    n_test: int | None
    fold_cache: Mapping[FoldCacheKey, lgs.GraphFold] | None
    fit_revision_manifest: Path | None
    refit_check_receipt: Path | None
    _fit_pin: lgfp.VerifiedFitPin | None


_INSPECT_KWARGS = frozenset({
    "registry",
    "machine_class",
    "cfg",
    "n_test",
    "fold_cache",
    "fit_revision_manifest",
    "refit_check_receipt",
    "_fit_pin",
})


def inspect_checkpoints(
    units: Sequence[WorkUnit],
    work_root: Path,
    **kwargs: Unpack[InspectCheckpointsKwargs],
) -> CheckpointInspection:
    """Inspect checkpoints for ``units``, separating terminal rows, missing keys, and corrupt records."""
    unknown = set(kwargs) - _INSPECT_KWARGS
    if unknown:
        raise TypeError(f"inspect_checkpoints() got unexpected keyword argument(s): {sorted(unknown)}")
    registry = tuple(kwargs.get("registry", lgm.REGISTRY))
    mc = kwargs.get("machine_class") or detect_machine_class()
    cfg_override = kwargs.get("cfg")
    n_test_override = kwargs.get("n_test")
    digests = _StreamingFoldDigests(kwargs.get("fold_cache"))

    mc_id = machine_class_id(mc)
    reg_sha = lgm.registry_sha256(registry)
    app_sha = applicability_sha256(build_applicability(registry))
    a4_reg_sha = _a4_registry_sha256(reg_sha, app_sha)
    s_hashes = script_source_hashes()
    fit_pin = lgfp.resolve_fit_pin_for_publish(
        work_root=Path(work_root),
        machine_class_id=mc_id,
        live_script_hashes=s_hashes,
        live_t1_reg_sha=reg_sha,
        live_a4_reg_sha=a4_reg_sha,
        manifest_path=kwargs.get("fit_revision_manifest"),
        receipt_path=kwargs.get("refit_check_receipt"),
        preverified=kwargs.get("_fit_pin"),
    )
    spec_by_name = {s.name: s for s in registry}
    ok_count = 0
    failed_count = 0
    missing: list[str] = []
    corrupt: list[tuple[str, str]] = []
    try:
        for raw_unit in units:
            unit = _bind_unit(raw_unit, cfg_override, n_test_override)
            digest = key_digest(unit, mc_id)
            cdir = checkpoint_dir(work_root, digest)
            if not cdir.exists():
                missing.append(digest)
                continue
            fold_sha = digests.expected_fold_sha(unit, spec_by_name)
            expected_reg_sha = a4_reg_sha if unit.registry_fit_key else reg_sha
            expected = _ExpectedCheckpoint(
                digest,
                mc_id,
                expected_reg_sha,
                s_hashes,
                fold_sha,
                asdict(unit.fit_config),
                unit.n_train,
                unit.n_test,
                fit_pin=fit_pin,
            )
            state, reason = _read_and_check_dir(cdir, expected)
            if state != "valid":
                corrupt.append((digest, reason or state))
                continue
            row = json.loads((cdir / "row.json").read_text(encoding="utf-8"))
            if row["status"] == _STATUS_OK:
                ok_count += 1
            else:
                failed_count += 1
    finally:
        digests.clear_active()
    return CheckpointInspection(
        total=len(units),
        terminal_ok=ok_count,
        terminal_failed=failed_count,
        missing_keys=tuple(missing),
        corrupt_keys=tuple(corrupt),
    )


@dataclass(frozen=True)
class RunSummary:
    """Counts returned by ``run_work_units`` and ``run_workers``."""

    executed: int
    skipped_committed: int
    skipped_held: int
    deferred: int
    corrupt: tuple[tuple[str, str], ...]
    unresolved_keys: tuple[str, ...] = ()


_DEV_OR_CONFIRM_SEEDS: frozenset[int] = frozenset((*lgs.DEV_SEEDS, *lgs.CONFIRM_SEEDS))
FLEET_CONFIRM_SEEDS: tuple[int, ...] = tuple(range(31, 41))
_REPLICATION_SEED_SET: frozenset[int] = frozenset(lgr.REPLICATION_SEEDS)
_FLEET_REPLICATION_SEED_SET: frozenset[int] = frozenset(FLEET_CONFIRM_SEEDS)
_FLEET_CONFIRM_TIERS: frozenset[str] = frozenset({"T2a", "T2b", "T3", "T4a", "T4b", "T4c", "T4d"})
_HEX_CHARS: frozenset[str] = frozenset("0123456789abcdef")
_RUN_MANIFEST_SCHEMA_VERSION = "lg-run-manifest-v1"


class ReplicationGateError(ValueError):
    """Raised when a replication (21-30) or fleet confirmation (31-40) unit fails authorization."""


@dataclass(frozen=True)
class ReplicationAuth:
    """Committed run-manifest and discovery-bundle paths required for seeds 21-40."""

    run_manifest_path: Path
    pkgh_manifest_path: Path
    pkgj_manifest_path: Path
    lead_list_dir: Path | None = None
    fleet_lead_list_dir: Path | None = None
    t1_a3_manifest_path: Path | None = None
    work_root: Path | None = None
    allow_incomplete: bool | None = None
    fit_revision_manifest: Path | None = None
    refit_check_receipt: Path | None = None
    pkgh_fit_revision_manifest: Path | None = None
    pkgh_refit_check_receipt: Path | None = None
    pkgj_fit_revision_manifest: Path | None = None
    pkgj_refit_check_receipt: Path | None = None


class SealRunManifestKwargs(TypedDict, total=False):
    effects_sha256: str | None
    fleet_o7_approved: bool
    fleet_lead_list_dir: Path | None
    fleet_confirm_seeds: Sequence[int] | None
    a4_imports_path: Path | None
    t1_a3_manifest_path: Path | None
    work_root: Path | None
    allow_incomplete: bool
    fit_revision_manifest: Path | None
    refit_check_receipt: Path | None
    pkgh_fit_revision_manifest: Path | None
    pkgh_refit_check_receipt: Path | None
    pkgj_fit_revision_manifest: Path | None
    pkgj_refit_check_receipt: Path | None


_SEAL_RUN_MANIFEST_KWARGS = frozenset(
    {
        "effects_sha256",
        "fleet_o7_approved",
        "fleet_lead_list_dir",
        "fleet_confirm_seeds",
        "a4_imports_path",
        "t1_a3_manifest_path",
        "work_root",
        "allow_incomplete",
        "fit_revision_manifest",
        "refit_check_receipt",
        "pkgh_fit_revision_manifest",
        "pkgh_refit_check_receipt",
        "pkgj_fit_revision_manifest",
        "pkgj_refit_check_receipt",
    }
)


def _is_hex64(value: str) -> bool:
    return isinstance(value, str) and len(value) == 64 and set(value).issubset(_HEX_CHARS)


_REQUIRED_DISCOVERY_FILES: tuple[str, ...] = (
    "rows.csv",
    "folds.csv",
    "arrays.npz",
    "verdicts.json",
    "effects.json",
)


def _verify_discovery_bundle_files(mpath: Path, data: Mapping[str, object], expected_tier: str) -> None:
    bdir = mpath.parent
    file_hashes = data.get("file_sha256")
    if not isinstance(file_hashes, Mapping):
        raise ReplicationGateError(f"{expected_tier} discovery manifest missing file_sha256")
    for req_name in _REQUIRED_DISCOVERY_FILES:
        if req_name not in file_hashes:
            raise ReplicationGateError(
                f"{expected_tier} discovery manifest missing required file hash {req_name!r}"
            )
    for fname, exp_sha in file_hashes.items():
        fpath = bdir / str(fname)
        if not fpath.is_file():
            raise ReplicationGateError(f"{expected_tier} discovery bundle missing file {fname!r}")
        if hashlib.sha256(fpath.read_bytes()).hexdigest() != str(exp_sha):
            raise ReplicationGateError(f"{expected_tier} discovery bundle tampered file {fname!r}")
    expected_eff = _a4_effects_sha256()
    if str(data.get("effects_sha256", "")) != expected_eff or str(file_hashes.get("effects.json", "")) != expected_eff:
        raise ReplicationGateError(f"{expected_tier} discovery bundle effects.json disagrees with frozen A4 effects")
    reg_sha = lgm.registry_sha256(lgm.REGISTRY)
    app_sha = applicability_sha256(build_applicability(lgm.REGISTRY))
    expected_reg = _a4_registry_sha256(reg_sha, app_sha)
    if str(data.get("registry_sha256", "")) != expected_reg:
        raise ReplicationGateError(
            f"{expected_tier} discovery bundle registry_sha256 {data.get('registry_sha256')!r} "
            f"disagrees with frozen A4 registry {expected_reg!r}"
        )


def _hash_discovery_manifest(path: Path, expected_tier: str) -> str:
    mpath = Path(path)
    if not mpath.is_file():
        raise ReplicationGateError(f"missing {expected_tier} discovery manifest: {mpath}")
    raw = mpath.read_bytes()
    try:
        data = cast(Mapping[str, object], json.loads(raw.decode("utf-8")))
    except (OSError, ValueError) as exc:
        raise ReplicationGateError(f"unreadable {expected_tier} discovery manifest: {exc}") from exc
    if data.get("tier") != expected_tier:
        raise ReplicationGateError(
            f"discovery manifest {mpath} tier {data.get('tier')!r} != {expected_tier!r}"
        )
    pub_status = str(data.get("publication_status", ""))
    if not pub_status or pub_status == "TAMPERED":
        raise ReplicationGateError(f"invalid publication_status {pub_status!r} in {mpath}")
    _verify_discovery_bundle_files(mpath, data, expected_tier)
    return hashlib.sha256(raw).hexdigest()


@functools.lru_cache(maxsize=1)
def _a4_discovery_cell_set() -> frozenset[str]:
    cells: set[str] = set()
    for t in ("PkgH", "PkgH-B", "PkgJ"):
        for _, entry in lgr.iter_tier(t):
            cells.add(entry.canonical_str)
    return frozenset(cells)


def _verify_lead_list_supports(leads: Sequence[object]) -> None:
    import lg_readings as lgread

    valid_cells = _a4_discovery_cell_set()
    for item in leads:
        ld = cast(lgread.LeadSpec, item)
        if ld.kind == "cell":
            if ld.cell not in valid_cells:
                raise ReplicationGateError(f"cell lead {ld.cell!r} is not in A4 discovery packages")
            gens = tuple(g for g in ld.generator.split(",") if g)
            if not gens or not set(gens).issubset(set(lgr.A3_GENERATORS)):
                raise ReplicationGateError(f"cell lead {ld.lead_id!r} has invalid generators {ld.generator!r}")
            expected = lgread.cell_fit_key_support(ld.cell, gens, sample_size=ld.sample_size_a)
        elif ld.kind == "effect":
            expected = lgread.effect_fit_key_support(
                ld.cell,
                ld.comparator,
                ld.generator,
                ld.regime,
                sample_sizes=(ld.sample_size_a, ld.sample_size_b),
            )
        else:
            raise ReplicationGateError(f"unsupported lead kind {ld.kind!r} in sealed lead list")
        if tuple(ld.fit_key_support) != expected:
            raise ReplicationGateError(
                f"lead {ld.lead_id!r} fit_key_support disagrees with recomputed registry support"
            )


def _assert_leads_match_discovery(
    submitted: Sequence[object], expected: Sequence[object]
) -> None:
    if tuple(submitted) != tuple(expected):
        import lg_readings as lgread

        sub_ids = {cast(lgread.LeadSpec, ld).lead_id for ld in submitted}
        exp_ids = {cast(lgread.LeadSpec, ld).lead_id for ld in expected}
        raise ReplicationGateError(
            "sealed lead list disagrees with audited discovery selection "
            f"(extra={sorted(sub_ids - exp_ids)}, missing={sorted(exp_ids - sub_ids)})"
        )


def _load_and_check_sealed_lead_list(
    lead_dir: Path,
    bundle_digests: Mapping[str, str],
    eff_sha: str,
    *,
    expected_seeds: tuple[int, ...] | None = None,
    expected_leads: Sequence[object] | None = None,
) -> tuple[str, str]:
    import lg_readings as lgread

    ldir = Path(lead_dir)
    lmpath = ldir / "lead_list_manifest.json"
    if not lmpath.is_file():
        raise ReplicationGateError(f"missing lead_list_manifest.json in {ldir}")
    lm = cast(Mapping[str, object], json.loads(lmpath.read_text(encoding="utf-8")))
    lead_sha = str(lm.get("lead_list_sha256", ""))
    try:
        sealed = lgread.load_and_verify_lead_list(
            ldir,
            expected_sha256=lead_sha,
            expected_effects_sha256=eff_sha,
            expected_discovery_bundle_digests=bundle_digests,
        )
        lgread.verify_lead_list_against_frozen_effects(sealed, expected_effects_sha256=eff_sha)
    except (lgread.LeadListError, OSError, ValueError) as exc:
        raise ReplicationGateError(str(exc)) from exc
    if expected_seeds is not None and sealed.replication_seeds != expected_seeds:
        raise ReplicationGateError(
            f"fleet lead list must target seeds {expected_seeds}, got {sealed.replication_seeds}"
        )
    _verify_lead_list_supports(sealed.leads)
    if expected_leads is not None:
        _assert_leads_match_discovery(sealed.leads, expected_leads)
    return sealed.lead_list_sha256, sealed.effects_sha256


def _resolve_fleet_manifest_fields(
    kwargs: SealRunManifestKwargs,
    bundle_digests: Mapping[str, str],
    eff_sha: str | None,
) -> tuple[bool, tuple[int, ...] | None, str | None, str | None, str | None]:
    fleet_o7 = bool(kwargs.get("fleet_o7_approved", False))
    fleet_dir = kwargs.get("fleet_lead_list_dir")
    raw_fcs = kwargs.get("fleet_confirm_seeds")
    fleet_seeds: tuple[int, ...] | None = (
        tuple(int(s) for s in raw_fcs)
        if raw_fcs is not None
        else (FLEET_CONFIRM_SEEDS if fleet_o7 else None)
    )
    if fleet_seeds is not None and fleet_seeds != FLEET_CONFIRM_SEEDS:
        raise ReplicationGateError(
            f"fleet_confirm_seeds must equal {FLEET_CONFIRM_SEEDS}, got {fleet_seeds}"
        )
    fleet_sha: str | None = None
    if fleet_dir is not None:
        fleet_sha, _ = _load_and_check_sealed_lead_list(
            Path(fleet_dir), bundle_digests, eff_sha, expected_seeds=fleet_seeds or FLEET_CONFIRM_SEEDS
        )
    a4_imp_path = kwargs.get("a4_imports_path")
    a4_imp_sha: str | None = None
    if a4_imp_path is not None:
        ipath = Path(a4_imp_path)
        if not ipath.is_file():
            raise ReplicationGateError(f"missing a4_imports.json: {ipath}")
        a4_imp_sha = hashlib.sha256(ipath.read_bytes()).hexdigest()
    fleet_dir_str = None if fleet_dir is None else str(Path(fleet_dir).resolve())
    return fleet_o7, fleet_seeds, fleet_dir_str, fleet_sha, a4_imp_sha


def seal_run_manifest(
    output_path: Path,
    *,
    approved: bool,
    approval_digest: str,
    lead_list_dir: Path,
    discovery_manifests: Mapping[str, Path],
    **kwargs: Unpack[SealRunManifestKwargs],
) -> dict[str, object]:
    """Commit ``run_manifest.json`` binding user approval, discovery manifests, and sealed lead list."""
    unknown = set(kwargs) - _SEAL_RUN_MANIFEST_KWARGS
    if unknown:
        raise TypeError(f"seal_run_manifest() got unexpected keyword argument(s): {sorted(unknown)}")
    out = Path(output_path)
    _check_outside_repo(out)
    if not _is_hex64(approval_digest):
        raise ReplicationGateError(f"invalid approval_digest: {approval_digest!r}")
    if "PkgH" not in discovery_manifests or "PkgJ" not in discovery_manifests:
        raise ReplicationGateError("discovery_manifests must include both 'PkgH' and 'PkgJ'")
    allow_incomplete = bool(kwargs.get("allow_incomplete", False))
    derived_leads, bundle_digests = _derive_discovery_leads(
        discovery_manifests["PkgH"],
        discovery_manifests["PkgJ"],
        t1_a3_manifest_path=kwargs.get("t1_a3_manifest_path"),
        work_root=kwargs.get("work_root"),
        allow_incomplete=allow_incomplete,
        fit_revision_manifest=kwargs.get("fit_revision_manifest"),
        refit_check_receipt=kwargs.get("refit_check_receipt"),
        pkgh_fit_revision_manifest=kwargs.get("pkgh_fit_revision_manifest"),
        pkgh_refit_check_receipt=kwargs.get("pkgh_refit_check_receipt"),
        pkgj_fit_revision_manifest=kwargs.get("pkgj_fit_revision_manifest"),
        pkgj_refit_check_receipt=kwargs.get("pkgj_refit_check_receipt"),
    )
    frozen_eff_sha = _a4_effects_sha256()
    req_eff_sha = kwargs.get("effects_sha256")
    if req_eff_sha is not None and req_eff_sha != frozen_eff_sha:
        raise ReplicationGateError(
            f"effects_sha256 {req_eff_sha!r} disagrees with frozen A4 effects {frozen_eff_sha!r}"
        )
    ldir = Path(lead_list_dir)
    lead_sha, sealed_eff_sha = _load_and_check_sealed_lead_list(
        ldir, bundle_digests, frozen_eff_sha, expected_leads=derived_leads
    )
    fleet_o7, fleet_seeds, fleet_dir_str, fleet_sha, a4_imp_sha = _resolve_fleet_manifest_fields(
        kwargs, bundle_digests, frozen_eff_sha
    )

    payload: dict[str, object] = {
        "schema_version": _RUN_MANIFEST_SCHEMA_VERSION,
        "approved": bool(approved),
        "approval_digest": approval_digest,
        "allow_incomplete_discovery": allow_incomplete,
        "lead_list_dir": str(ldir.resolve()),
        "lead_list_sha256": lead_sha,
        "effects_sha256": sealed_eff_sha,
        "discovery_bundle_digests": bundle_digests,
        "fleet_o7_approved": fleet_o7,
        "fleet_confirm_seeds": None if fleet_seeds is None else list(fleet_seeds),
        "fleet_lead_list_dir": fleet_dir_str,
        "fleet_lead_list_sha256": fleet_sha,
        "a4_imports_sha256": a4_imp_sha,
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.parent / f".tmp-{out.name}-{os.getpid()}-{uuid.uuid4().hex[:8]}"
    tmp.write_text(json.dumps(payload, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    tmp.replace(out)
    return payload


def _parse_fit_key_canonical_str(fk_str: str) -> lgr.FitKey | None:
    try:
        raw = json.loads(fk_str)
    except ValueError:
        return None
    if not isinstance(raw, list) or len(raw) != 8:
        return None
    try:
        return lgr.FitKey(
            int(raw[0]), str(raw[1]), str(raw[2]), str(raw[3]),
            str(raw[4]), str(raw[5]), int(raw[6]), int(raw[7]), 0,
        )
    except (TypeError, ValueError):
        return None


@functools.lru_cache(maxsize=1)
def _t1_unit_to_base_fit_key() -> Mapping[tuple[str, str, str, str, str, int, int], lgr.FitKey]:
    return MappingProxyType({
        (u.generator, u.regime, u.cell, u.kind, u.cut, u.inner_split, u.n_train): fk.base_key()
        for fk, u in _t1_fit_key_to_unit_template().items()
    })


def _unit_actual_fit_key(unit: WorkUnit) -> lgr.FitKey | None:
    """Recompute the executable FitKey from ``unit``'s real execution fields, rejecting label drift."""
    if unit.levels_json:
        try:
            raw_obj = json.loads(unit.levels_json)
            if not isinstance(raw_obj, Mapping):
                raise TypeError("levels_json must be a JSON object")
            raw_lv = {str(k): str(v) for k, v in raw_obj.items()}
            lv = lgr.canonicalize(raw_lv)
        except (TypeError, ValueError) as exc:
            raise ReplicationGateError(f"invalid levels_json on unit {unit.cell!r}: {exc}") from exc
        if set(raw_lv) != set(lgr.FACTOR_ORDER) or raw_lv != lv:
            raise ReplicationGateError(
                f"unit levels_json on {unit.cell!r} is not canonical"
            )
        cut_arg = None if unit.cut == "full" else unit.cut
        tok = lgr.edge_token(unit.generator, unit.regime, lv["G"], b2=lv["B"] == "b2", cut=cut_arg)
        if tok is None or (unit.edge_token and tok != unit.edge_token):
            raise ReplicationGateError(
                f"unit edge_token {unit.edge_token!r} disagrees with executable token {tok!r}"
            )
        eff_u = lgm.fit_unit_config(lv, unit.generator, tok, i3_at_b2=lgr.A3_I3_B2)
        non_g_diffs = {
            k: (raw_lv[k], eff_u[k])
            for k in lgr.FACTOR_ORDER
            if k != "G" and raw_lv[k] != eff_u[k]
        }
        if non_g_diffs or raw_lv["G"] != _decode_g_from_edge_token(tok, unit.generator):
            raise ReplicationGateError(
                f"unit levels_json on {unit.cell!r} disagrees with effective fit config: {non_g_diffs}"
            )
        mcfg = ".".join(eff_u[k] for k in lgr.FACTOR_ORDER if k != "G")
        fk_kind = "full" if unit.kind == "cut" else unit.kind
        actual = lgr.FitKey(
            unit.n_train, unit.generator, unit.regime, fk_kind, mcfg, tok, unit.draw, unit.inner_split, 0
        )
        if unit.registry_fit_key:
            claimed = _parse_fit_key_canonical_str(unit.registry_fit_key)
            if claimed != actual:
                raise ReplicationGateError(
                    f"unit registry_fit_key {claimed} disagrees with executable config {actual}"
                )
        return actual
    if unit.registry_fit_key:
        if unit.kind == "head":
            head_cfg = "rjt" if unit.cell == "head_only_rjt" else "jnt"
            actual_h = lgr.FitKey(unit.n_train, unit.generator, unit.regime, "head", head_cfg, "-", 0, -1, 0)
            claimed_h = _parse_fit_key_canonical_str(unit.registry_fit_key)
            if claimed_h != actual_h:
                raise ReplicationGateError(
                    f"head unit registry_fit_key {claimed_h} disagrees with executable {actual_h}"
                )
            return actual_h
        raise ReplicationGateError(f"registry unit {unit.cell!r} missing executable levels_json")
    key = (unit.generator, unit.regime, unit.cell, unit.kind, unit.cut, unit.inner_split, unit.n_train)
    return _t1_unit_to_base_fit_key().get(key)


@dataclass(frozen=True)
class _VerifiedReplicationState:
    a4_approval: object | None
    a4_allowed_tokens: frozenset[str]
    fleet_approval: object | None
    fleet_allowed_tokens: frozenset[str]
    fleet_confirm_seeds: tuple[int, ...] | None = None


def read_fleet_confirm_seeds(run_manifest_path: Path) -> tuple[int, ...]:
    """Read the single recorded ``fleet_confirm_seeds`` block from ``run_manifest.json``."""
    rm = _load_run_manifest_file(run_manifest_path)
    raw = rm.get("fleet_confirm_seeds")
    if not isinstance(raw, list) or not raw:
        raise ReplicationGateError("run manifest does not record fleet_confirm_seeds")
    seeds = tuple(int(s) for s in raw)
    if seeds != FLEET_CONFIRM_SEEDS:
        raise ReplicationGateError(
            f"recorded fleet_confirm_seeds {seeds} disagrees with {FLEET_CONFIRM_SEEDS}"
        )
    return seeds


def _load_run_manifest_file(path: Path) -> Mapping[str, object]:
    mpath = Path(path)
    if not mpath.is_file():
        raise ReplicationGateError(f"missing committed run manifest: {mpath}")
    try:
        data = cast(Mapping[str, object], json.loads(mpath.read_text(encoding="utf-8")))
    except (OSError, ValueError) as exc:
        raise ReplicationGateError(f"unreadable run manifest {mpath}: {exc}") from exc
    if data.get("schema_version") != _RUN_MANIFEST_SCHEMA_VERSION:
        raise ReplicationGateError(
            f"unexpected run manifest schema_version: {data.get('schema_version')!r}"
        )
    return data


def _verify_one_lead_approval(
    lead_dir: Path,
    lead_sha: str,
    approval_digest: str,
    bundle_digests: Mapping[str, str],
    eff_sha: str | None,
    *,
    expected_leads: Sequence[object] | None = None,
) -> tuple[object, frozenset[str]]:
    import lg_readings as lgread

    try:
        sealed = lgread.load_and_verify_lead_list(
            lead_dir,
            expected_sha256=lead_sha,
            expected_effects_sha256=eff_sha,
            expected_discovery_bundle_digests=bundle_digests,
        )
        lgread.verify_lead_list_against_frozen_effects(sealed, expected_effects_sha256=eff_sha)
    except (lgread.LeadListError, OSError, ValueError) as exc:
        raise ReplicationGateError(str(exc)) from exc
    _verify_lead_list_supports(sealed.leads)
    if expected_leads is not None:
        _assert_leads_match_discovery(sealed.leads, expected_leads)
    approval = lgread.ReplicationApproval(
        approved=True,
        approval_digest=approval_digest,
        lead_list_sha256=sealed.lead_list_sha256,
        lead_list_dir=lead_dir,
        verified_discovery_bundle_digests=bundle_digests,
        expected_effects_sha256=eff_sha,
    )
    return approval, lgread.allowed_replication_fit_keys(sealed)


def verify_replication_auth(auth: ReplicationAuth) -> _VerifiedReplicationState:
    """Authenticate committed run manifest, both discovery bundles, and sealed lead list(s)."""
    rm = _load_run_manifest_file(auth.run_manifest_path)
    rm_allow_inc = bool(rm.get("allow_incomplete_discovery", False))
    if auth.allow_incomplete is True and not rm_allow_inc:
        raise ReplicationGateError(
            "ReplicationAuth allow_incomplete=True is not authorized by run manifest allow_incomplete_discovery"
        )
    if auth.allow_incomplete is False and rm_allow_inc:
        raise ReplicationGateError(
            "run manifest authorizes incomplete discovery, but ReplicationAuth set allow_incomplete=False"
        )
    derived_leads, actual_bundles = _derive_discovery_leads(
        auth.pkgh_manifest_path,
        auth.pkgj_manifest_path,
        t1_a3_manifest_path=auth.t1_a3_manifest_path,
        work_root=auth.work_root,
        allow_incomplete=rm_allow_inc,
        fit_revision_manifest=auth.fit_revision_manifest,
        refit_check_receipt=auth.refit_check_receipt,
        pkgh_fit_revision_manifest=auth.pkgh_fit_revision_manifest,
        pkgh_refit_check_receipt=auth.pkgh_refit_check_receipt,
        pkgj_fit_revision_manifest=auth.pkgj_fit_revision_manifest,
        pkgj_refit_check_receipt=auth.pkgj_refit_check_receipt,
    )
    recorded_bundles = cast(Mapping[str, str], rm.get("discovery_bundle_digests", {}))
    if dict(recorded_bundles) != actual_bundles:
        raise ReplicationGateError(
            "run manifest discovery_bundle_digests disagree with hashed PkgH/PkgJ manifest.json files"
        )
    approval_digest = str(rm.get("approval_digest", ""))
    if not _is_hex64(approval_digest):
        raise ReplicationGateError(f"invalid approval_digest in run manifest: {approval_digest!r}")
    frozen_eff_sha = _a4_effects_sha256()
    eff_raw = rm.get("effects_sha256")
    if str(eff_raw or "") != frozen_eff_sha:
        raise ReplicationGateError(
            f"run manifest effects_sha256 {eff_raw!r} disagrees with frozen A4 effects {frozen_eff_sha!r}"
        )

    a4_approval: object | None = None
    a4_tokens: frozenset[str] = frozenset()
    if bool(rm.get("approved")):
        ldir_raw = auth.lead_list_dir or rm.get("lead_list_dir")
        lead_sha = str(rm.get("lead_list_sha256", ""))
        if not ldir_raw or not _is_hex64(lead_sha):
            raise ReplicationGateError("run manifest missing lead_list_dir or lead_list_sha256")
        a4_approval, a4_tokens = _verify_one_lead_approval(
            Path(str(ldir_raw)),
            lead_sha,
            approval_digest,
            actual_bundles,
            frozen_eff_sha,
            expected_leads=derived_leads,
        )

    fleet_approval: object | None = None
    fleet_tokens: frozenset[str] = frozenset()
    fleet_seeds: tuple[int, ...] | None = None
    if bool(rm.get("fleet_o7_approved")):
        fleet_seeds = read_fleet_confirm_seeds(auth.run_manifest_path)
        fdir_raw = auth.fleet_lead_list_dir or rm.get("fleet_lead_list_dir")
        fleet_sha = str(rm.get("fleet_lead_list_sha256", ""))
        if not fdir_raw or not _is_hex64(fleet_sha):
            raise ReplicationGateError(
                "run manifest missing fleet_lead_list_dir or fleet_lead_list_sha256 for O7"
            )
        fleet_approval, fleet_tokens = _verify_one_lead_approval(
            Path(str(fdir_raw)), fleet_sha, approval_digest, actual_bundles, frozen_eff_sha
        )

    return _VerifiedReplicationState(
        a4_approval, a4_tokens, fleet_approval, fleet_tokens, fleet_seeds
    )


def _check_replication_via_readings(
    unit: WorkUnit,
    actual_fk: lgr.FitKey,
    approval: object,
    replication_seeds: tuple[int, ...],
) -> None:
    import lg_readings as lgread

    req = lgread.DispatchRequest(
        seed=int(unit.seed),
        cell=unit.cell,
        generator=unit.generator,
        regime=unit.regime,
        registry_fit_key=actual_fk,
        canonical_cell=unit.canonical_cell,
        sample_size=unit.n_train,
        unit_kind=unit.kind,
    )
    try:
        lgread.check_replication_dispatch(
            req,
            approval=cast(lgread.ReplicationApproval, approval),
            replication_seeds=replication_seeds,
        )
    except lgread.LeadListError as exc:
        raise ReplicationGateError(str(exc)) from exc


def _check_fleet_seed_guard(seed: int) -> None:
    import lg_readings as lgread

    try:
        lgread.check_fleet_confirmation_dispatch(seed)
    except lgread.LeadListError as exc:
        raise ReplicationGateError(str(exc)) from exc


def _authorize_a4_rep_unit(
    unit: WorkUnit,
    auth: ReplicationAuth | None,
    state: _VerifiedReplicationState | None,
    eff_tier: str,
) -> None:
    if eff_tier in _FLEET_CONFIRM_TIERS:
        _check_fleet_seed_guard(unit.seed)
    if auth is None:
        raise ReplicationGateError(
            f"replication seed {unit.seed} unit {unit.cell!r} refused without committed ReplicationAuth"
        )
    verified = verify_replication_auth(auth) if state is None else state
    if verified.a4_approval is None:
        raise ReplicationGateError(
            f"replication seed {unit.seed} unit {unit.cell!r} refused: run manifest not approved"
        )
    actual_fk = _unit_actual_fit_key(unit)
    if actual_fk is None:
        raise ReplicationGateError(
            f"replication seed {unit.seed} unit {unit.cell!r} has no verifiable registry FitKey"
        )
    _check_replication_via_readings(unit, actual_fk, verified.a4_approval, lgr.REPLICATION_SEEDS)


def _authorize_fleet_confirm_unit(
    unit: WorkUnit,
    auth: ReplicationAuth | None,
    state: _VerifiedReplicationState | None,
    eff_tier: str,
) -> None:
    if eff_tier not in _FLEET_CONFIRM_TIERS:
        raise ReplicationGateError(
            f"non-fleet tier {eff_tier!r} refused on fleet confirmation seed {unit.seed}"
        )
    _check_fleet_seed_guard(unit.seed)
    if auth is None:
        raise ReplicationGateError(
            f"fleet confirmation seed {unit.seed} refused without committed O7 ReplicationAuth"
        )
    verified = verify_replication_auth(auth) if state is None else state
    if verified.fleet_approval is None or verified.fleet_confirm_seeds is None:
        raise ReplicationGateError(
            f"fleet confirmation seed {unit.seed} refused: O7 not approved, fleet_confirm_seeds missing, or A3 lead list missing"
        )
    if unit.seed not in verified.fleet_confirm_seeds:
        raise ReplicationGateError(
            f"fleet confirmation seed {unit.seed} is outside recorded fleet_confirm_seeds {verified.fleet_confirm_seeds}"
        )
    actual_fk = _unit_actual_fit_key(unit)
    if actual_fk is None:
        raise ReplicationGateError(
            f"fleet confirmation seed {unit.seed} unit {unit.cell!r} has no verifiable registry FitKey"
        )
    _check_replication_via_readings(
        unit, actual_fk, verified.fleet_approval, verified.fleet_confirm_seeds
    )


def _authorize_box_ownership(
    unit: WorkUnit,
    mc_id: str | None,
    assignment_table: object | None,
    box_id: str | None,
) -> None:
    if assignment_table is None and box_id is None:
        return
    if assignment_table is None or not box_id:
        raise ValueError("fleet ownership check requires both assignment_table and box_id")
    if mc_id is None:
        raise ValueError("fleet ownership check requires resolved machine_class_id")
    import lg_fleet as lgf

    table = cast(lgf.AssignmentTable, assignment_table)
    lgf.assert_box_owns_key(table, box_id, key_digest(unit, mc_id))


def _authorize_replication_unit(
    unit: WorkUnit,
    auth: ReplicationAuth | None,
    state: _VerifiedReplicationState | None = None,
    *,
    dispatch_tier: str | None = None,
) -> None:
    if unit.registry_fit_key or unit.levels_json:
        actual_fk = _unit_actual_fit_key(unit)
        if actual_fk is None:
            raise ReplicationGateError(
                f"registry unit {unit.cell!r} (seed {unit.seed}) has no verifiable effective FitKey"
            )
    if unit.seed in _DEV_OR_CONFIRM_SEEDS:
        return
    eff_tier = dispatch_tier or unit.tier
    if unit.seed in _REPLICATION_SEED_SET:
        _authorize_a4_rep_unit(unit, auth, state, eff_tier)
        return
    if unit.seed in _FLEET_REPLICATION_SEED_SET:
        _authorize_fleet_confirm_unit(unit, auth, state, eff_tier)
        return
    raise ReplicationGateError(
        f"seed {unit.seed} is outside allowed DEV/CONFIRM/replication seed blocks"
    )


def _authorize_work_batch(
    units: Sequence[WorkUnit],
    auth: ReplicationAuth | None,
    *,
    dispatch_tier: str | None = None,
    box_scope: tuple[str, object | None, str | None] | None = None,
) -> _VerifiedReplicationState | None:
    verified = verify_replication_auth(auth) if auth is not None else None
    mc_id, assign_tbl, box_id = box_scope if box_scope is not None else (None, None, None)
    for unit in units:
        _authorize_replication_unit(unit, auth, verified, dispatch_tier=dispatch_tier)
        _authorize_box_ownership(unit, mc_id, assign_tbl, box_id)
    return verified


@dataclass(frozen=True)
class _ExecEnv:
    work_root: Path
    mc: MachineClass
    mc_id: str
    registry: tuple[lgm.CellSpec, ...]
    spec_by_name: Mapping[str, lgm.CellSpec]
    reg_sha: str
    app_sha: str
    script_hashes: Mapping[str, str]
    fold_cache: dict[FoldCacheKey, lgs.GraphFold]
    inner_fold_cache: dict[tuple[FoldCacheKey, int, int], lgs.GraphFold]
    after_stage_hook: Callable[[Path], None] | None
    a4_reg_sha: str = ""
    readings_hook: ReadingsHook | None = None
    replication_auth: ReplicationAuth | None = None
    replication_state: _VerifiedReplicationState | None = None
    dispatch_tier: str | None = None
    assignment_table: object | None = None
    box_id: str | None = None
    fit_pin: lgfp.VerifiedFitPin | None = None


def _fold_cache_key(unit: WorkUnit, n_test: int | None = None) -> FoldCacheKey:
    return (unit.seed, unit.generator, unit.regime, unit.n_train, unit.n_test if n_test is None else n_test)


def _fold_record_path(
    work_root: Path, generator: str, regime: str, seed: int, dims: tuple[int, int]
) -> Path:
    n_train, n_test = dims
    return work_root / "folds" / f"{generator}__{regime}__seed{seed}__b{n_train}__t{n_test}.json"


def _write_prefit_fold_record(
    work_root: Path,
    fold: lgs.GraphFold,
    seed: int,
    dims: tuple[int, int],
    script_hashes: Mapping[str, str] | None = None,
    *,
    fit_pin: lgfp.VerifiedFitPin | None = None,
) -> None:
    target = _fold_record_path(work_root, fold.generator, fold.kind, seed, dims)
    hashes = script_source_hashes() if script_hashes is None else dict(script_hashes)
    row = fold_metadata_row(fold, seed)
    if target.is_file():
        try:
            existing = json.loads(target.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            existing = None
        if isinstance(existing, Mapping) and (
            existing.get("script_hashes") == hashes
            or (fit_pin is not None and fit_pin.matches_script_hashes(existing.get("script_hashes")))
        ):
            if existing.get("row") == row:
                return
            raise CorruptCheckpointError(
                f"pre-fit fold record {target} disagrees with regenerated fold under current script_hashes"
            )
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target.parent / f".tmp-{target.name}-{os.getpid()}-{uuid.uuid4().hex[:8]}"
    payload = {
        "schema_version": _CHECKPOINT_SCHEMA_VERSION,
        "script_hashes": hashes,
        "row": row,
    }
    tmp_path.write_text(json.dumps(payload, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    tmp_path.replace(target)


def _get_fold(env: _ExecEnv, unit: WorkUnit) -> lgs.GraphFold:
    fk = _fold_cache_key(unit)
    fold = env.fold_cache.get(fk)
    if fold is None:
        fold = make_fold_for(
            unit.generator, unit.regime, unit.seed, n_train=unit.n_train, n_test=unit.n_test
        )
        env.fold_cache[fk] = fold
    _write_prefit_fold_record(
        env.work_root, fold, unit.seed, (unit.n_train, unit.n_test), env.script_hashes, fit_pin=env.fit_pin
    )
    return fold


def _get_inner_fold(
    env: _ExecEnv, unit: WorkUnit, fold: lgs.GraphFold, n_folds: int
) -> lgs.GraphFold:
    fk = _fold_cache_key(unit)
    ik = (fk, unit.inner_split, n_folds)
    inner = env.inner_fold_cache.get(ik)
    if inner is None:
        inner = make_xfit_inner_fold(fold, unit.inner_split, n_folds)
        env.inner_fold_cache[ik] = inner
    return inner


def _evict_fold(env: _ExecEnv, fk: FoldCacheKey) -> None:
    env.fold_cache.pop(fk, None)
    stale_inner = [ik for ik in env.inner_fold_cache if ik[0] == fk]
    for ik in stale_inner:
        env.inner_fold_cache.pop(ik, None)


def _expected_for_unit(env: _ExecEnv, eff_unit: WorkUnit, fold_sha: str) -> _ExpectedCheckpoint:
    digest = key_digest(eff_unit, env.mc_id)
    reg_sha = env.a4_reg_sha if (eff_unit.registry_fit_key and env.a4_reg_sha) else env.reg_sha
    return _ExpectedCheckpoint(
        digest=digest,
        mc_id=env.mc_id,
        registry_sha=reg_sha,
        script_hashes=env.script_hashes,
        fold_sha=fold_sha,
        fit_config=asdict(eff_unit.fit_config),
        n_train=eff_unit.n_train,
        n_test=eff_unit.n_test,
        fit_pin=env.fit_pin,
    )


def _load_prereq(env: _ExecEnv, prereq: WorkUnit, expected_fold_sha: str) -> CellResult | None:
    expected = _expected_for_unit(env, prereq, expected_fold_sha)
    cdir = checkpoint_dir(env.work_root, expected.digest)
    if not cdir.is_dir():
        return None
    state, _ = _read_and_check_dir(cdir, expected)
    if state != "valid":
        return None
    return load_checkpoint_result(cdir)


def _assemble_gated_from_inners(
    env: _ExecEnv, unit: WorkUnit, fold: lgs.GraphFold, spec: lgm.CellSpec
) -> CellResult | None:
    if spec.base_cell is None:
        raise ValueError(f"gated spec {spec.name!r} has no base_cell")
    base_unit = WorkUnit(
        unit.tier,
        unit.seed,
        unit.generator,
        unit.regime,
        spec.base_cell,
        "full",
        n_train=unit.n_train,
        n_test=unit.n_test,
        fit_config=unit.fit_config,
    )
    base_res = _load_prereq(env, base_unit, fold.fold_sha256)
    if base_res is None:
        return None

    opts = dict(spec.options)
    src_cell = str(opts.get("xfit_source", spec.name))
    n_folds = int(opts.get("xfit_folds", XFIT_FOLDS))
    n_train = len(fold.y_train)
    oof_g = np.empty(n_train, dtype=np.float64)
    oof_r = np.empty(n_train, dtype=np.float64)
    oof_s = np.empty(n_train, dtype=np.float64)

    for k in range(n_folds):
        inner_unit = WorkUnit(
            unit.tier,
            unit.seed,
            unit.generator,
            unit.regime,
            src_cell,
            "inner",
            inner_split=k,
            n_train=unit.n_train,
            n_test=unit.n_test,
            fit_config=unit.fit_config,
        )
        inner_fold = _get_inner_fold(env, inner_unit, fold, n_folds)
        inner_res = _load_prereq(env, inner_unit, inner_fold.fold_sha256)
        if inner_res is None:
            return None
        if inner_res.status != _STATUS_OK:
            return fit_gated(fold, unit.seed, base_res, spec, cfg=unit.fit_config, xfit_source=inner_res)
        if (
            inner_res.g_test is None
            or inner_res.pred_head is None
            or inner_res.target_scale is None
        ):
            raise CorruptCheckpointError(f"inner split {k} missing intermediates")
        val_mask = (np.arange(n_train) % n_folds) == k
        oof_g[val_mask] = inner_res.g_test.astype(np.float64)
        oof_r[val_mask] = fold.y_train[val_mask].astype(np.float64) - inner_res.pred_head.astype(
            np.float64
        )
        oof_s[val_mask] = float(inner_res.target_scale)

    oof_holder = replace(base_res, xfit_oof_g=oof_g, xfit_oof_r=oof_r, xfit_oof_s=oof_s)
    return fit_gated(fold, unit.seed, base_res, spec, cfg=unit.fit_config, xfit_source=oof_holder)


def _execute_gated_cut_unit(
    env: _ExecEnv, unit: WorkUnit, fold: lgs.GraphFold, spec: lgm.CellSpec
) -> CellResult | None:
    if spec.base_cell is None:
        raise ValueError(f"derived cut cell {unit.cell!r} has no base_cell")
    base_cut = _load_prereq(
        env,
        WorkUnit(
            unit.tier,
            unit.seed,
            unit.generator,
            unit.regime,
            spec.base_cell,
            "cut",
            cut=unit.cut,
            n_train=unit.n_train,
            n_test=unit.n_test,
            fit_config=unit.fit_config,
        ),
        fold.fold_sha256,
    )
    full_gated = _load_prereq(
        env,
        WorkUnit(
            unit.tier,
            unit.seed,
            unit.generator,
            unit.regime,
            unit.cell,
            "derived",
            n_train=unit.n_train,
            n_test=unit.n_test,
            fit_config=unit.fit_config,
        ),
        fold.fold_sha256,
    )
    if base_cut is None or full_gated is None:
        return None
    if full_gated.status != _STATUS_OK:
        return fit_gated(fold, unit.seed, base_cut, spec, cfg=unit.fit_config, xfit_source=full_gated)
    return fit_gated(fold, unit.seed, base_cut, spec, cfg=unit.fit_config, fixed_c=full_gated.diag_c)


def _execute_derived_unit(env: _ExecEnv, unit: WorkUnit, fold: lgs.GraphFold) -> CellResult | None:
    if unit.cell == "R1":
        return fit_ridge_reference(fold, unit.seed)
    if unit.cell == "PC3":
        return fit_pc3(fold, unit.seed)
    if unit.cell == "MC1":
        a00_res = _load_prereq(
            env,
            WorkUnit(
                unit.tier,
                unit.seed,
                unit.generator,
                unit.regime,
                "A00",
                "full",
                n_train=unit.n_train,
                n_test=unit.n_test,
                fit_config=unit.fit_config,
            ),
            fold.fold_sha256,
        )
        return None if a00_res is None else fit_mc1(fold, unit.seed, a00_res)

    spec = env.spec_by_name[unit.cell]
    if unit.cut == "full":
        return _assemble_gated_from_inners(env, unit, fold, spec)
    return _execute_gated_cut_unit(env, unit, fold, spec)


def _compute_unit_result(
    env: _ExecEnv,
    unit: WorkUnit,
    fold: lgs.GraphFold,
    readings_out: dict[str, object] | None = None,
) -> CellResult | None:
    if unit.registry_fit_key:
        return _compute_registry_unit_result(env, unit, fold, readings_out)
    if unit.kind == "head":
        head_spec = env.spec_by_name["A00"] if "A00" in env.spec_by_name else env.spec_by_name["G00"]
        res = fit_cell(
            fold,
            unit.seed,
            head_spec,
            cfg=unit.fit_config,
            decoder_zero=True,
            readings_hook=env.readings_hook,
            readings_out=readings_out,
        )
        return replace(res, registry="control", cell="head_only")
    if unit.kind == "full":
        return fit_cell(
            fold,
            unit.seed,
            env.spec_by_name[unit.cell],
            cfg=unit.fit_config,
            readings_hook=env.readings_hook,
            readings_out=readings_out,
        )
    if unit.kind == "cut":
        edges_cut = cut_edges_for(unit.generator, unit.cut)
        return fit_cell(
            fold,
            unit.seed,
            env.spec_by_name[unit.cell],
            cfg=unit.fit_config,
            cut=edges_cut,
            cut_name=unit.cut,
            readings_hook=env.readings_hook,
            readings_out=readings_out,
        )
    if unit.kind == "inner":
        spec = env.spec_by_name[unit.cell]
        if spec.base_cell is None:
            raise ValueError(f"inner unit cell {unit.cell!r} has no base_cell")
        n_folds = int(dict(spec.options).get("xfit_folds", XFIT_FOLDS))
        inner_fold = _get_inner_fold(env, unit, fold, n_folds)
        return fit_cell(inner_fold, unit.seed, env.spec_by_name[spec.base_cell], cfg=unit.fit_config)
    if unit.kind == "derived":
        return _execute_derived_unit(env, unit, fold)
    raise ValueError(f"unknown work unit kind {unit.kind!r}")


def _probe_existing_checkpoint(
    cdir: Path, expected: _ExpectedCheckpoint
) -> tuple[str, str | None] | None:
    if not cdir.is_dir():
        return None
    state, reason = _read_and_check_dir(cdir, expected)
    if state == "valid":
        return "skipped_committed", None
    if state == "corrupt" or (expected.fit_pin is not None and state == "stale_registry"):
        return "corrupt", f"{expected.digest}:{reason}"
    return None


def _run_one_unit(env: _ExecEnv, unit: WorkUnit) -> tuple[str, str | None]:
    _authorize_replication_unit(
        unit, env.replication_auth, env.replication_state, dispatch_tier=env.dispatch_tier
    )
    _authorize_box_ownership(unit, env.mc_id, env.assignment_table, env.box_id)
    fold = _get_fold(env, unit)
    if unit.kind == "inner":
        n_folds = (
            XFIT_FOLDS
            if unit.registry_fit_key
            else int(dict(env.spec_by_name[unit.cell].options).get("xfit_folds", XFIT_FOLDS))
        )
        fold_sha = _get_inner_fold(env, unit, fold, n_folds).fold_sha256
    else:
        fold_sha = fold.fold_sha256
    expected = _expected_for_unit(env, unit, fold_sha)
    digest = expected.digest
    cdir = checkpoint_dir(env.work_root, digest)

    pre = _probe_existing_checkpoint(cdir, expected)
    if pre is not None:
        return pre

    lpath = lock_file_path(env.work_root, digest)
    lpath.parent.mkdir(parents=True, exist_ok=True)
    with lpath.open("a+b") as lock_fh:
        try:
            fcntl.flock(lock_fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return "skipped_held", None
        try:
            recheck = _probe_existing_checkpoint(cdir, expected)
            if recheck is not None:
                return recheck
            readings_out: dict[str, object] = {}
            result = _compute_unit_result(env, unit, fold, readings_out)
            if result is None:
                return "deferred", None
            commit_reg_sha = expected.registry_sha
            _stage_and_commit_checkpoint(
                cdir,
                unit,
                result,
                env.mc,
                (
                    commit_reg_sha,
                    env.app_sha,
                    env.script_hashes,
                    env.after_stage_hook,
                    readings_out if readings_out else None,
                ),
            )
            return "executed", None
        finally:
            fcntl.flock(lock_fh.fileno(), fcntl.LOCK_UN)


class RunWorkUnitsKwargs(TypedDict, total=False):
    registry: Sequence[lgm.CellSpec]
    cfg: syn.FitConfig | None
    n_test: int | None
    machine_class: MachineClass | None
    fold_cache: dict[FoldCacheKey, lgs.GraphFold] | None
    _after_stage_hook: Callable[[Path], None] | None
    readings_hook: ReadingsHook | None
    replication_auth: ReplicationAuth | None
    dispatch_tier: str | None
    assignment_table: object | None
    box_id: str | None
    fit_revision_manifest: Path | None
    refit_check_receipt: Path | None
    _fit_pin: lgfp.VerifiedFitPin | None


_RUN_WORK_KWARGS = frozenset({
    "registry",
    "cfg",
    "n_test",
    "machine_class",
    "fold_cache",
    "_after_stage_hook",
    "readings_hook",
    "replication_auth",
    "dispatch_tier",
    "assignment_table",
    "box_id",
    "fit_revision_manifest",
    "refit_check_receipt",
    "_fit_pin",
})


def _run_work_pass(
    env: _ExecEnv,
    pending: Sequence[WorkUnit],
    remaining_per_fold: dict[FoldCacheKey, int],
) -> tuple[list[WorkUnit], tuple[int, int, int], list[tuple[str, str]], bool]:
    next_pending: list[WorkUnit] = []
    executed = skipped_committed = skipped_held = 0
    corrupt: list[tuple[str, str]] = []
    made_progress = False
    for unit in pending:
        fk = _fold_cache_key(unit)
        action, detail = _run_one_unit(env, unit)
        if action in {"skipped_held", "deferred"}:
            if action == "skipped_held":
                skipped_held += 1
            next_pending.append(unit)
            continue
        if action == "executed":
            executed += 1
            made_progress = True
        elif action == "skipped_committed":
            skipped_committed += 1
            made_progress = True
        elif action == "corrupt":
            key_part, _, msg = (detail or "").partition(":")
            corrupt.append((key_part, msg))
        remaining_per_fold[fk] -= 1
        if remaining_per_fold[fk] <= 0:
            _evict_fold(env, fk)
    return next_pending, (executed, skipped_committed, skipped_held), corrupt, made_progress


def run_work_units(
    units: Sequence[WorkUnit],
    work_root: Path,
    **kwargs: Unpack[RunWorkUnitsKwargs],
) -> RunSummary:
    """Execute ``units`` in order with A3 per-key flock ownership and atomic checkpoint commits."""
    unknown = set(kwargs) - _RUN_WORK_KWARGS
    if unknown:
        raise TypeError(f"run_work_units() got unexpected keyword argument(s): {sorted(unknown)}")
    registry = tuple(kwargs.get("registry", lgm.REGISTRY))
    cfg_override = kwargs.get("cfg")
    n_test_override = kwargs.get("n_test")
    mc = kwargs.get("machine_class") or detect_machine_class()
    fold_cache = kwargs.get("fold_cache")
    after_stage_hook = kwargs.get("_after_stage_hook")
    readings_hook = kwargs.get("readings_hook", default_model_readings_hook)
    replication_auth = kwargs.get("replication_auth")
    dispatch_tier = kwargs.get("dispatch_tier")
    assignment_table = kwargs.get("assignment_table")
    box_id = kwargs.get("box_id")
    mc_id = machine_class_id(mc)

    pending: list[WorkUnit] = [_bind_unit(u, cfg_override, n_test_override) for u in units]
    rep_state = _authorize_work_batch(
        pending,
        replication_auth,
        dispatch_tier=dispatch_tier,
        box_scope=(mc_id, assignment_table, box_id),
    )

    app = build_applicability(registry)
    reg_sha = lgm.registry_sha256(registry)
    app_sha = applicability_sha256(app)
    a4_reg_sha = _a4_registry_sha256(reg_sha, app_sha)
    s_hashes = script_source_hashes()
    fit_pin = lgfp.resolve_fit_pin_for_worker(
        work_root=Path(work_root),
        machine_class_id=mc_id,
        live_script_hashes=s_hashes,
        live_t1_reg_sha=reg_sha,
        live_a4_reg_sha=a4_reg_sha,
        manifest_path=kwargs.get("fit_revision_manifest"),
        receipt_path=kwargs.get("refit_check_receipt"),
        preverified=kwargs.get("_fit_pin"),
    )
    env = _ExecEnv(
        work_root=Path(work_root),
        mc=mc,
        mc_id=mc_id,
        registry=registry,
        spec_by_name={s.name: s for s in registry},
        reg_sha=reg_sha,
        app_sha=app_sha,
        script_hashes=s_hashes,
        fold_cache={} if fold_cache is None else fold_cache,
        inner_fold_cache={},
        after_stage_hook=after_stage_hook,
        a4_reg_sha=a4_reg_sha,
        readings_hook=readings_hook,
        replication_auth=replication_auth,
        replication_state=rep_state,
        dispatch_tier=dispatch_tier,
        assignment_table=assignment_table,
        box_id=box_id,
        fit_pin=fit_pin,
    )

    executed = skipped_committed = skipped_held = 0
    corrupt: list[tuple[str, str]] = []
    remaining_per_fold: dict[FoldCacheKey, int] = {}
    for u in pending:
        fk = _fold_cache_key(u)
        remaining_per_fold[fk] = remaining_per_fold.get(fk, 0) + 1

    while pending:
        pending, (ex, sc, sh), pass_corrupt, made_progress = _run_work_pass(
            env, pending, remaining_per_fold
        )
        executed += ex
        skipped_committed += sc
        skipped_held += sh
        corrupt.extend(pass_corrupt)
        if not pending or not made_progress:
            break
    unresolved = tuple(key_digest(u, env.mc_id) for u in pending)
    return RunSummary(
        executed,
        skipped_committed,
        skipped_held,
        len(unresolved),
        tuple(corrupt),
        unresolved,
    )


type _WorkerPayload = tuple[
    tuple[WorkUnit, ...],
    Path,
    tuple[lgm.CellSpec, ...],
    syn.FitConfig | None,
    int | None,
    MachineClass,
    ReplicationAuth | None,
    str | None,
    object | None,
    str | None,
    lgfp.VerifiedFitPin | None,
]


def _worker_proc(summary_path: Path, payload: _WorkerPayload) -> None:
    units, work_root, registry, cfg, n_test, mc, rep_auth, dispatch_tier, assign_tbl, box_id, fit_pin = payload
    syn.configure_cpu()
    summary = run_work_units(
        units,
        work_root,
        registry=registry,
        cfg=cfg,
        n_test=n_test,
        machine_class=mc,
        replication_auth=rep_auth,
        dispatch_tier=dispatch_tier,
        assignment_table=assign_tbl,
        box_id=box_id,
        _fit_pin=fit_pin,
    )
    tmp_path = summary_path.with_suffix(f".tmp-{os.getpid()}")
    tmp_path.write_text(
        json.dumps({
            "executed": summary.executed,
            "skipped_committed": summary.skipped_committed,
            "skipped_held": summary.skipped_held,
            "corrupt": [list(pair) for pair in summary.corrupt],
        }),
        encoding="utf-8",
    )
    tmp_path.replace(summary_path)


def _spawn_workers(workers: int, payload: _WorkerPayload) -> list[RunSummary]:
    ctx = multiprocessing.get_context("spawn")
    summaries: list[RunSummary] = []
    with tempfile.TemporaryDirectory(prefix="abacus-workers-") as tmp_dir:
        tmp_root = Path(tmp_dir)
        entries = [
            (
                tmp_root / f"worker_{idx}.json",
                ctx.Process(target=_worker_proc, args=(tmp_root / f"worker_{idx}.json", payload)),
            )
            for idx in range(workers)
        ]
        try:
            for _, proc in entries:
                proc.start()
            for _, proc in entries:
                proc.join()
        finally:
            for _, proc in entries:
                if proc.is_alive():
                    proc.terminate()
                    proc.join(timeout=5.0)
        for spath, proc in entries:
            # A killed worker (non-zero exitcode) leaves any unfinished keys for checkpoint re-inspection.
            if proc.exitcode != 0 or not spath.is_file():
                continue
            data = json.loads(spath.read_text(encoding="utf-8"))
            summaries.append(
                RunSummary(
                    executed=int(data["executed"]),
                    skipped_committed=int(data["skipped_committed"]),
                    skipped_held=int(data["skipped_held"]),
                    deferred=0,
                    corrupt=tuple((str(a), str(b)) for a, b in data["corrupt"]),
                )
            )
    return summaries


class RunWorkersKwargs(TypedDict, total=False):
    workers: int
    registry: Sequence[lgm.CellSpec]
    cfg: syn.FitConfig | None
    n_test: int | None
    machine_class: MachineClass | None
    replication_auth: ReplicationAuth | None
    dispatch_tier: str | None
    assignment_table: object | None
    box_id: str | None
    fit_revision_manifest: Path | None
    refit_check_receipt: Path | None


_RUN_WORKERS_KWARGS = frozenset({
    "workers",
    "registry",
    "cfg",
    "n_test",
    "machine_class",
    "replication_auth",
    "dispatch_tier",
    "assignment_table",
    "box_id",
    "fit_revision_manifest",
    "refit_check_receipt",
})


def _dedupe_corrupt(items: Sequence[tuple[str, str]]) -> tuple[tuple[str, str], ...]:
    seen: set[tuple[str, str]] = set()
    out: list[tuple[str, str]] = []
    for pair in items:
        if pair not in seen:
            seen.add(pair)
            out.append(pair)
    return tuple(out)


def run_workers(
    units: Sequence[WorkUnit],
    work_root: Path,
    **kwargs: Unpack[RunWorkersKwargs],
) -> RunSummary:
    """Run ``units`` across ``workers`` processes, then re-inspect and retry recoverable keys."""
    unknown = set(kwargs) - _RUN_WORKERS_KWARGS
    if unknown:
        raise TypeError(f"run_workers() got unexpected keyword argument(s): {sorted(unknown)}")
    workers = kwargs.get("workers", 1)
    registry = tuple(kwargs.get("registry", lgm.REGISTRY))
    cfg = kwargs.get("cfg")
    n_test = kwargs.get("n_test")
    mc = kwargs.get("machine_class") or detect_machine_class()
    rep_auth = kwargs.get("replication_auth")
    dispatch_tier = kwargs.get("dispatch_tier")
    assign_tbl = kwargs.get("assignment_table")
    box_id = kwargs.get("box_id")
    if type(workers) is not int or workers < 1:
        raise ValueError(f"workers must be a positive integer, got {workers!r}")

    wpath = Path(work_root)
    mc_id = machine_class_id(mc)
    reg_sha = lgm.registry_sha256(registry)
    app_sha = applicability_sha256(build_applicability(registry))
    fit_pin = lgfp.resolve_fit_pin_for_worker(
        work_root=wpath,
        machine_class_id=mc_id,
        live_script_hashes=script_source_hashes(),
        live_t1_reg_sha=reg_sha,
        live_a4_reg_sha=_a4_registry_sha256(reg_sha, app_sha),
        manifest_path=kwargs.get("fit_revision_manifest"),
        receipt_path=kwargs.get("refit_check_receipt"),
    )
    unit_tuple = tuple(_bind_unit(u, cfg, n_test) for u in units)
    _authorize_work_batch(
        unit_tuple,
        rep_auth,
        dispatch_tier=dispatch_tier,
        box_scope=(mc_id, assign_tbl, box_id),
    )
    if workers == 1:
        summaries = [
            run_work_units(
                unit_tuple,
                wpath,
                registry=registry,
                cfg=cfg,
                n_test=n_test,
                machine_class=mc,
                replication_auth=rep_auth,
                dispatch_tier=dispatch_tier,
                assignment_table=assign_tbl,
                box_id=box_id,
                _fit_pin=fit_pin,
            )
        ]
    else:
        summaries = _spawn_workers(
            workers,
            (
                unit_tuple,
                wpath,
                registry,
                cfg,
                n_test,
                mc,
                rep_auth,
                dispatch_tier,
                assign_tbl,
                box_id,
                fit_pin,
            ),
        )

    executed = sum(s.executed for s in summaries)
    skipped_committed = sum(s.skipped_committed for s in summaries)
    skipped_held = sum(s.skipped_held for s in summaries)
    corrupt_items: list[tuple[str, str]] = [item for s in summaries for item in s.corrupt]

    inspection = inspect_checkpoints(
        unit_tuple, wpath, registry=registry, machine_class=mc, cfg=cfg, n_test=n_test, _fit_pin=fit_pin
    )
    while inspection.missing_keys:
        missing_set = set(inspection.missing_keys)
        retry_units = [u for u in unit_tuple if key_digest(u, mc_id, cfg=cfg, n_test=n_test) in missing_set]
        retry_summary = run_work_units(
            retry_units,
            wpath,
            registry=registry,
            cfg=cfg,
            n_test=n_test,
            machine_class=mc,
            replication_auth=rep_auth,
            dispatch_tier=dispatch_tier,
            assignment_table=assign_tbl,
            box_id=box_id,
            _fit_pin=fit_pin,
        )
        executed += retry_summary.executed
        skipped_committed += retry_summary.skipped_committed
        skipped_held += retry_summary.skipped_held
        corrupt_items.extend(retry_summary.corrupt)
        inspection = inspect_checkpoints(
            unit_tuple, wpath, registry=registry, machine_class=mc, cfg=cfg, n_test=n_test, _fit_pin=fit_pin
        )
        if retry_summary.executed == 0 and retry_summary.skipped_committed == 0:
            break

    corrupt_items.extend(inspection.corrupt_keys)
    corrupt_deduped = _dedupe_corrupt(corrupt_items)
    unresolved = inspection.missing_keys
    return RunSummary(
        executed=executed,
        skipped_committed=skipped_committed,
        skipped_held=skipped_held,
        deferred=len(unresolved),
        corrupt=corrupt_deduped,
        unresolved_keys=unresolved,
    )


def _check_outside_repo(out_dir: Path) -> None:
    repo_root = PROJECT.resolve()
    resolved = out_dir.resolve()
    if resolved == repo_root or repo_root in resolved.parents:
        raise ValueError(f"refusing to write run output inside the git work tree: {out_dir}")


def _build_cli_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Light-graph synthetic experiment runner (T1 and A4 package execution, parity and publish)",
        allow_abbrev=False,
    )
    parser.add_argument(
        "--experiment", choices=("parity", "matrix", "run", "publish", "refit-check"), required=True
    )
    parser.add_argument("--tier", type=str, default="T1")
    parser.add_argument("--batch", choices=("primary", "secondary", "all"), default="all")
    parser.add_argument("--seeds", choices=("dev", "confirm"), default="dev")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--work", type=Path, default=None)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--parity-receipt", type=Path, default=None)
    parser.add_argument("--image-id", type=str, default=None)
    parser.add_argument("--approved-images", type=Path, default=None)
    parser.add_argument("--allow-incomplete", action="store_true")
    parser.add_argument("--t1-a3-manifest", type=Path, default=None)
    parser.add_argument("--prior-manifest", action="append", default=[])
    parser.add_argument("--incremental-only", action="store_true")
    parser.add_argument("--box-id", type=str, default=None)
    parser.add_argument("--assignment-table", type=Path, default=None)
    parser.add_argument("--fit-revision-manifest", type=Path, default=None)
    parser.add_argument("--refit-check-receipt", type=Path, default=None)
    parser.add_argument("--sample-size", type=int, default=lgfp.MIN_REFIT_CHECK_KEYS)
    parser.add_argument("--rng-seed", type=int, default=0)
    return parser


def _require_approved_images_path(cli_path: Path | None) -> Path:
    if cli_path is not None:
        return cli_path
    env_path = os.environ.get("ABACUS_APPROVED_IMAGES", "").strip()
    if env_path:
        return Path(env_path)
    raise ValueError("parity and confirm runs require --approved-images PATH (or ABACUS_APPROVED_IMAGES)")


def _parse_prior_manifests(items: Sequence[str]) -> dict[str, Path]:
    priors: dict[str, Path] = {}
    for raw in items:
        if "=" not in raw:
            raise ValueError(f"--prior-manifest must be TIER=PATH, got {raw!r}")
        tier_name, path_str = raw.split("=", 1)
        if not tier_name.strip() or not path_str.strip():
            raise ValueError(f"--prior-manifest must be TIER=PATH, got {raw!r}")
        priors[tier_name.strip()] = Path(path_str.strip())
    return priors


def _run_publish_cli(args: argparse.Namespace, mc: MachineClass) -> int:
    if args.work is None:
        raise ValueError("publish requires --work DIR")
    if args.tier not in lgr.EXECUTABLE_TIERS:
        raise ValueError(f"tier {args.tier!r} is not executable; allowed: {lgr.EXECUTABLE_TIERS}")
    if args.seeds == "confirm":
        approved_path = _require_approved_images_path(args.approved_images)
        validate_approved_image(mc, approved_images=approved_path)
        pub_seeds: tuple[int, ...] = lgs.CONFIRM_SEEDS
    else:
        pub_seeds = lgs.DEV_SEEDS
    if args.tier == "T1":
        publish(
            args.work,
            args.out,
            seeds=pub_seeds,
            machine_class=mc,
            allow_incomplete=args.allow_incomplete,
            fit_revision_manifest=args.fit_revision_manifest,
            refit_check_receipt=args.refit_check_receipt,
        )
        return 0
    if args.t1_a3_manifest is None:
        raise ValueError(f"package publish for {args.tier!r} requires --t1-a3-manifest PATH")
    prior_map = _parse_prior_manifests(args.prior_manifest)
    publish_package(
        args.tier,
        args.work,
        args.out,
        seeds=pub_seeds,
        t1_a3_manifest=args.t1_a3_manifest,
        prior_manifests=prior_map,
        machine_class=mc,
        allow_incomplete=args.allow_incomplete,
        fit_revision_manifest=args.fit_revision_manifest,
        refit_check_receipt=args.refit_check_receipt,
    )
    return 0


def _resolve_fleet_cli_units(
    args: argparse.Namespace,
    seeds: Sequence[int],
    mc: MachineClass,
) -> tuple[tuple[WorkUnit, ...], object | None, str | None]:
    if args.assignment_table is None and args.box_id is None:
        if args.tier not in lgr.EXECUTABLE_TIERS:
            raise ValueError(f"tier {args.tier!r} is not executable; allowed: {lgr.EXECUTABLE_TIERS}")
        inc_only = bool(args.incremental_only)
        if args.tier == "PkgJ":
            priors = _parse_prior_manifests(args.prior_manifest)
            if "PkgH" not in priors:
                raise ValueError(
                    "PkgJ dispatch requires --prior-manifest PkgH=PATH pointing to sealed PkgH manifest.json"
                )
            _, prior_bundles = _verify_prior_package_manifests("PkgJ", priors, machine_class_id(mc))
            if not prior_bundles["PkgH"].has_b_block:
                raise ValueError("PkgJ dispatch requires sealed PkgH bundle to include B-block cells")
            inc_only = True
        units = enumerate_tier_work_units(
            args.tier, seeds, batch=args.batch, incremental_only=inc_only
        )
        return units, None, None
    if args.assignment_table is None or not args.box_id:
        raise ValueError("fleet box execution requires both --assignment-table PATH and --box-id ID")
    if args.tier not in ("T1", "T2a", "T2b", "T3", "T4a"):
        raise ValueError(f"tier {args.tier!r} is not a valid fleet execution tier")
    import lg_fleet as lgf

    table = lgf.load_assignment_table(args.assignment_table)
    mc_id = machine_class_id(mc)
    expected_cls = table.placement.box_class(args.box_id)
    if expected_cls != mc_id:
        raise ValueError(
            f"box {args.box_id!r} assigned machine_class {expected_cls!r} != host class {mc_id!r}"
        )
    seed_set = {int(s) for s in seeds}
    box_units = tuple(
        work_unit_for_fit_key(entry.fit_key, entry.seed, tier=entry.tier)
        for entry in table.entries
        if entry.box_id == args.box_id and entry.tier == args.tier and entry.seed in seed_set
    )
    return box_units, table, str(args.box_id)


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point for parity, T1/A4 tier execution, fleet box execution, and publication."""
    args = _build_cli_parser().parse_args(argv)
    syn.configure_cpu()
    mc = detect_machine_class(image_id=args.image_id)
    _check_outside_repo(args.out)

    if args.experiment == "parity":
        approved_path = _require_approved_images_path(args.approved_images)
        validate_approved_image(mc, approved_images=approved_path)
        run_parity(args.out, machine_class=mc, approved_images=approved_path)
        return 0

    if args.experiment == "publish":
        return _run_publish_cli(args, mc)

    if args.experiment == "refit-check":
        if args.work is None:
            raise ValueError("refit-check requires --work DIR")
        receipt, _ = lgfp.run_refit_check(
            args.work,
            args.out,
            manifest_path=args.fit_revision_manifest,
            sample_size=args.sample_size,
            rng_seed=args.rng_seed,
            workers=args.workers,
            machine_class=mc,
        )
        return 0 if receipt["passed"] else 1

    if args.seeds == "confirm":
        approved_path = _require_approved_images_path(args.approved_images)
        validate_approved_image(mc, approved_images=approved_path)
        if args.parity_receipt is None:
            raise ValueError("confirm run requires --parity-receipt")
        verify_parity_receipt(args.parity_receipt, machine_class=mc, approved_images=approved_path)
        seeds: tuple[int, ...] = lgs.CONFIRM_SEEDS
    else:
        seeds = lgs.DEV_SEEDS

    units, assign_tbl, box_id = _resolve_fleet_cli_units(args, seeds, mc)
    summary = run_workers(
        units,
        args.out,
        workers=args.workers,
        machine_class=mc,
        dispatch_tier=args.tier,
        assignment_table=assign_tbl,
        box_id=box_id,
        fit_revision_manifest=args.fit_revision_manifest,
        refit_check_receipt=args.refit_check_receipt,
    )
    if summary.corrupt:
        sys.stderr.write(f"corrupt keys ({len(summary.corrupt)}): {summary.corrupt}\n")
    if summary.unresolved_keys:
        sys.stderr.write(
            f"unresolved keys ({len(summary.unresolved_keys)}): {summary.unresolved_keys}\n"
        )
    return 1 if (summary.corrupt or summary.unresolved_keys) else 0


# ---------------------------------------------------------------------------
# T10: Parity gate and receipt verification
# ---------------------------------------------------------------------------

PARITY_RTOL = 1e-6
PARITY_ATOL = 1e-7
PARITY_MODE_TOLERANCE_HARD = "tolerance_hard"
PARITY_MODE_X86_REPORT_ONLY = "x86_cross_arch_report_only"
PARITY_EXPECTED_KEYS: tuple[tuple[str, int], ...] = tuple(
    (kind, seed) for kind in paired.PAIRED_KINDS for seed in lgs.PARITY_SEEDS
)


def _parity_mode_for_arch(cpu_arch: str) -> str:
    if cpu_arch == "x86_64":
        return PARITY_MODE_X86_REPORT_ONLY
    if cpu_arch in {"aarch64", "arm64"}:
        return PARITY_MODE_TOLERANCE_HARD
    raise ValueError(f"unsupported cpu_arch for parity mode: {cpu_arch!r}")


class ParityError(RuntimeError):
    """Hard stop raised when any parity key deviates beyond the frozen tolerance."""


@dataclass(frozen=True)
class ParityKeyCheck:
    """Parity verification outcome for one ``(fold, seed)`` key."""

    fold: str
    seed: int
    passed: bool
    bit_exact: bool
    repeat_bit_exact: bool
    max_abs_err: float
    max_rel_err: float
    within_tolerance: bool = True
    init_sha_matches_fixture: bool = True


@dataclass(frozen=True)
class ParityReceipt:
    """Provenance receipt emitted by ``run_parity`` and checked before confirm runs."""

    passed: bool
    parity_mode: str
    all_within_tolerance: bool
    all_bit_exact: bool
    same_box_repeat_bit_exact: bool
    rtol: float
    atol: float
    base_commit: str
    image_id: str
    box_id: str
    machine_class: MachineClass
    machine_class_id: str
    script_hashes: Mapping[str, str]
    registry_sha256: str
    paired_csv_sha256: str
    paired_npz_sha256: str
    fit_config: Mapping[str, object]
    n_train: int
    n_test: int
    keys: tuple[ParityKeyCheck, ...]


def _bytes_equal_canonical(actual: np.ndarray, expected: np.ndarray) -> bool:
    """Compare raw bytes in ``expected.dtype`` so signed zeros (+0.0 vs -0.0) are distinct."""
    exp_c = np.ascontiguousarray(expected)
    act_c = np.ascontiguousarray(actual, dtype=exp_c.dtype)
    return act_c.shape == exp_c.shape and act_c.tobytes() == exp_c.tobytes()


def _measure_array_parity(
    label: str,
    actual: np.ndarray,
    expected: np.ndarray,
    tols: tuple[float, float],
    *,
    enforce_tolerance: bool = True,
) -> tuple[bool, float, float, bool]:
    rtol, atol = tols
    a = np.asarray(actual, dtype=np.float64)
    b = np.asarray(expected, dtype=np.float64)
    if a.shape != b.shape:
        raise ParityError(f"{label}: shape mismatch actual={a.shape} != expected={b.shape}")
    if not (bool(np.isfinite(a).all()) and bool(np.isfinite(b).all())):
        raise ParityError(f"{label}: non-finite values detected")
    diff = np.abs(a - b)
    bound = atol + rtol * np.abs(b)
    exceeded = bool(np.any(diff > bound))
    if exceeded and enforce_tolerance:
        worst = int(np.argmax(diff - bound))
        raise ParityError(
            f"{label}: exceeded tolerance at index {worst}: "
            f"|{a.flat[worst]!r} - {b.flat[worst]!r}| = {diff.flat[worst]!r} > {bound.flat[worst]!r}"
        )
    bit_exact = _bytes_equal_canonical(actual, expected)
    max_abs = float(diff.max()) if diff.size else 0.0
    nonzero = np.abs(b) > 0.0
    max_rel = float((diff[nonzero] / np.abs(b[nonzero])).max()) if bool(nonzero.any()) else 0.0
    return bit_exact, max_abs, max_rel, not exceeded


def _compare_array_parity(
    label: str,
    actual: np.ndarray,
    expected: np.ndarray,
    tols: tuple[float, float],
) -> tuple[bool, float, float]:
    bit_exact, max_abs, max_rel, _within = _measure_array_parity(
        label, actual, expected, tols, enforce_tolerance=True
    )
    return bit_exact, max_abs, max_rel


def _assert_same_box_repeat(
    prefix: str,
    first: tuple[CellResult, CellResult],
    repeat: tuple[CellResult, CellResult],
) -> None:
    for arm_label, r1, r2 in (("full", first[0], repeat[0]), ("head_only", first[1], repeat[1])):
        if r1.status != _STATUS_OK or r2.status != _STATUS_OK:
            raise ParityError(f"{prefix}.{arm_label}: same-box repeat failed ({r1.status}, {r2.status})")
        if r1.init_sha != r2.init_sha or r1.trained_sha != r2.trained_sha:
            raise ParityError(f"{prefix}.{arm_label}: same-box repeat state SHA mismatch")
        for arr_name in ("y_test", "pred_ols_start", "pred_oracle", "pred_raw", "pred_calibrated"):
            a1 = cast(np.ndarray, getattr(r1, arr_name))
            a2 = cast(np.ndarray, getattr(r2, arr_name))
            if a1.dtype != a2.dtype or not _bytes_equal_canonical(a1, a2):
                raise ParityError(f"{prefix}.{arm_label}.{arr_name}: same-box repeat is not bit-exact")


def _verify_one_parity_key(
    row: Mapping[str, str],
    npz_arrays: Mapping[str, np.ndarray],
    cfg_dims: tuple[syn.FitConfig, int, int],
    *,
    enforce_tolerance: bool = True,
) -> ParityKeyCheck:
    cfg, n_train, n_test = cfg_dims
    kind = row["fold"]
    seed = int(row["seed"])
    raw_fold = syn.make_fold(seed, kind, n_train=n_train, n_test=n_test)
    actual_fold_sha = syn.fold_fingerprint(raw_fold)["combined"]
    if actual_fold_sha != row["fold_combined_sha256"]:
        raise ParityError(
            f"{kind}_seed{seed}: fold_combined_sha256 mismatch "
            f"{actual_fold_sha} != {row['fold_combined_sha256']}"
        )

    gfold = lgs.from_d066(raw_fold)
    a00 = lgm.cell_spec("A00")
    full_res = fit_cell(gfold, seed, a00, cfg=cfg, decoder_zero=False, rng="reference")
    head_res = fit_cell(gfold, seed, a00, cfg=cfg, decoder_zero=True, rng="reference")
    if full_res.status != _STATUS_OK or head_res.status != _STATUS_OK:
        raise ParityError(f"{kind}_seed{seed}: parity fit failed ({full_res.status}, {head_res.status})")
    init_sha_matches = (
        full_res.init_sha == row["init_state_sha256"]
        and head_res.init_sha == row["init_state_sha256"]
    )
    if enforce_tolerance and not init_sha_matches:
        raise ParityError(f"{kind}_seed{seed}: init_state_sha256 mismatch")

    prefix = f"{kind}_seed{seed}"
    tols = (PARITY_RTOL, PARITY_ATOL)
    comparisons = (
        ("mse_ols_start", np.asarray([full_res.mse_ols_start]), np.asarray([float(row["mse_ols_start"])])),
        ("mse_head_only", np.asarray([head_res.mse_raw]), np.asarray([float(row["mse_head_only"])])),
        ("mse_full", np.asarray([full_res.mse_raw]), np.asarray([float(row["mse_full"])])),
        ("mse_oracle", np.asarray([full_res.mse_oracle]), np.asarray([float(row["mse_oracle"])])),
        ("y_test", full_res.y_test, npz_arrays[f"{prefix}_y_test"]),
        ("pred_ols_start", full_res.pred_ols_start, npz_arrays[f"{prefix}_pred_ols_start"]),
        ("pred_head_only", cast(np.ndarray, head_res.pred_raw), npz_arrays[f"{prefix}_pred_head_only"]),
        ("pred_full", cast(np.ndarray, full_res.pred_raw), npz_arrays[f"{prefix}_pred_full"]),
        ("pred_oracle", full_res.pred_oracle, npz_arrays[f"{prefix}_pred_oracle"]),
    )
    all_exact = True
    all_within = True
    max_abs = 0.0
    max_rel = 0.0
    for name, act, exp in comparisons:
        exact, a_err, r_err, within = _measure_array_parity(
            f"{prefix}.{name}", act, exp, tols, enforce_tolerance=enforce_tolerance
        )
        all_exact = all_exact and exact
        all_within = all_within and within
        max_abs = max(max_abs, a_err)
        max_rel = max(max_rel, r_err)

    full_rep = fit_cell(gfold, seed, a00, cfg=cfg, decoder_zero=False, rng="reference")
    head_rep = fit_cell(gfold, seed, a00, cfg=cfg, decoder_zero=True, rng="reference")
    _assert_same_box_repeat(prefix, (full_res, head_res), (full_rep, head_rep))
    return ParityKeyCheck(
        fold=kind,
        seed=seed,
        passed=True,
        bit_exact=all_exact,
        repeat_bit_exact=True,
        max_abs_err=max_abs,
        max_rel_err=max_rel,
        within_tolerance=all_within,
        init_sha_matches_fixture=init_sha_matches,
    )


def _resolve_base_commit(explicit: str | None) -> str:
    if explicit is not None:
        return explicit.strip()
    env_commit = os.environ.get("ABACUS_BASE_COMMIT", "").strip()
    if env_commit:
        return env_commit
    try:
        proc = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=PROJECT,
            capture_output=True,
            text=True,
            check=True,
        )
    except (OSError, subprocess.SubprocessError):
        return ""
    return proc.stdout.strip()


class RunParityKwargs(TypedDict, total=False):
    paired_csv: Path
    paired_npz: Path
    expected_keys: Sequence[tuple[str, int]]
    cfg: syn.FitConfig
    n_train: int
    n_test: int
    machine_class: MachineClass | None
    base_commit: str | None
    box_id: str | None
    approved_images: Path | Mapping[str, frozenset[str]] | None


_RUN_PARITY_KWARGS = frozenset({
    "paired_csv",
    "paired_npz",
    "expected_keys",
    "cfg",
    "n_train",
    "n_test",
    "machine_class",
    "base_commit",
    "box_id",
    "approved_images",
})


def _write_receipt_atomic(out_dir: Path, receipt: ParityReceipt) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    target = out_dir / "receipt.json"
    tmp_path = out_dir / f".tmp-receipt-{os.getpid()}-{uuid.uuid4().hex[:8]}.json"
    payload = {
        "passed": receipt.passed,
        "parity_mode": receipt.parity_mode,
        "all_within_tolerance": receipt.all_within_tolerance,
        "all_bit_exact": receipt.all_bit_exact,
        "same_box_repeat_bit_exact": receipt.same_box_repeat_bit_exact,
        "rtol": receipt.rtol,
        "atol": receipt.atol,
        "base_commit": receipt.base_commit,
        "image_id": receipt.image_id,
        "box_id": receipt.box_id,
        "machine_class": asdict(receipt.machine_class),
        "machine_class_id": receipt.machine_class_id,
        "script_hashes": dict(receipt.script_hashes),
        "registry_sha256": receipt.registry_sha256,
        "paired_csv_sha256": receipt.paired_csv_sha256,
        "paired_npz_sha256": receipt.paired_npz_sha256,
        "fit_config": dict(receipt.fit_config),
        "n_train": receipt.n_train,
        "n_test": receipt.n_test,
        "keys": [asdict(k) for k in receipt.keys],
    }
    tmp_path.write_text(json.dumps(payload, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    tmp_path.replace(target)


def run_parity(out_dir: Path, **kwargs: Unpack[RunParityKwargs]) -> ParityReceipt:
    """Refit every parity key through ``build_cell(A00)`` + ``fit_cell(..., rng='reference')``."""
    unknown = set(kwargs) - _RUN_PARITY_KWARGS
    if unknown:
        raise TypeError(f"run_parity() got unexpected keyword argument(s): {sorted(unknown)}")
    paired_csv = Path(kwargs.get("paired_csv", paired.DEFAULT_PAIRED_CSV))
    paired_npz = Path(kwargs.get("paired_npz", paired.DEFAULT_PAIRED_PREDICTIONS))
    expected_keys = tuple(kwargs.get("expected_keys", PARITY_EXPECTED_KEYS))
    cfg = kwargs.get("cfg", syn.DEFAULT_FIT_CONFIG)
    n_train = kwargs.get("n_train", syn.B)
    n_test = kwargs.get("n_test", syn.N_TEST)
    mc = kwargs.get("machine_class") or detect_machine_class()
    validate_approved_image(mc, approved_images=kwargs.get("approved_images"))
    base_commit = _resolve_base_commit(kwargs.get("base_commit"))
    raw_box = kwargs.get("box_id")
    resolved_box = detect_box_id() if raw_box is None else raw_box.strip()
    if not resolved_box:
        raise ValueError("box_id must be a non-empty string")

    csv_bytes = paired_csv.read_bytes()
    npz_bytes = paired_npz.read_bytes()
    csv_sha = hashlib.sha256(csv_bytes).hexdigest()
    npz_sha = hashlib.sha256(npz_bytes).hexdigest()

    rows = list(csv.DictReader(io.StringIO(csv_bytes.decode("utf-8"))))
    actual_keys = tuple((r["fold"], int(r["seed"])) for r in rows)
    if actual_keys != expected_keys:
        raise ParityError(f"parity key order mismatch: actual={actual_keys} != expected={expected_keys}")

    with np.load(io.BytesIO(npz_bytes), allow_pickle=False) as npz:
        npz_arrays = {k: npz[k].copy() for k in npz.files}

    parity_mode = _parity_mode_for_arch(mc.cpu_arch)
    enforce_tolerance = parity_mode == PARITY_MODE_TOLERANCE_HARD
    checks = tuple(
        _verify_one_parity_key(
            row, npz_arrays, (cfg, n_train, n_test), enforce_tolerance=enforce_tolerance
        )
        for row in rows
    )
    receipt = ParityReceipt(
        passed=True,
        parity_mode=parity_mode,
        all_within_tolerance=all(c.within_tolerance for c in checks),
        all_bit_exact=all(c.bit_exact for c in checks),
        same_box_repeat_bit_exact=all(c.repeat_bit_exact for c in checks),
        rtol=PARITY_RTOL,
        atol=PARITY_ATOL,
        base_commit=base_commit,
        image_id=mc.image_id,
        box_id=resolved_box,
        machine_class=mc,
        machine_class_id=machine_class_id(mc),
        script_hashes=script_source_hashes(),
        registry_sha256=lgm.registry_sha256(),
        paired_csv_sha256=csv_sha,
        paired_npz_sha256=npz_sha,
        fit_config=asdict(cfg),
        n_train=n_train,
        n_test=n_test,
        keys=checks,
    )
    _write_receipt_atomic(Path(out_dir), receipt)
    return receipt


def _check_receipt_provenance(
    data: Mapping[str, object],
    mc: MachineClass,
    expected_box_id: str,
    approved_images: Path | Mapping[str, frozenset[str]] | None = None,
) -> MachineClass:
    expected_mc_id = machine_class_id(mc)
    if data.get("machine_class_id") != expected_mc_id:
        raise ValueError(
            f"parity receipt machine_class_id {data.get('machine_class_id')!r} "
            f"does not match current machine class {expected_mc_id!r}"
        )
    if data.get("box_id") != expected_box_id:
        raise ValueError(
            f"parity receipt box_id {data.get('box_id')!r} does not match current box "
            f"{expected_box_id!r}; every box requires its own parity receipt"
        )
    mc_dict = cast(Mapping[str, object], data.get("machine_class"))
    if not isinstance(mc_dict, Mapping):
        raise TypeError("parity receipt missing machine_class mapping")
    rec_mc = MachineClass(
        cpu_arch=str(mc_dict["cpu_arch"]),
        cpu_model=str(mc_dict["cpu_model"]),
        isa_flags=tuple(str(f) for f in cast(Sequence[object], mc_dict["isa_flags"])),
        image_id=str(mc_dict["image_id"]),
        torch_version=str(mc_dict["torch_version"]),
        thread_count=int(cast(int, mc_dict["thread_count"])),
    )
    if machine_class_id(rec_mc) != expected_mc_id or data.get("image_id") != mc.image_id:
        raise ValueError("parity receipt machine_class or image_id disagrees with machine_class_id")
    validate_approved_image(rec_mc, approved_images=approved_images)

    provenance_checks = (
        (data.get("script_hashes") != script_source_hashes(), "script_hashes do not match live sources"),
        (data.get("registry_sha256") != lgm.registry_sha256(), "registry_sha256 does not match live T1 registry"),
        (data.get("paired_csv_sha256") != PINNED_PAIRED_CSV_SHA256, "paired_csv_sha256 does not match pinned fixture"),
        (data.get("paired_npz_sha256") != PINNED_PAIRED_NPZ_SHA256, "paired_npz_sha256 does not match pinned fixture"),
        (data.get("fit_config") != asdict(syn.DEFAULT_FIT_CONFIG), "fit_config does not match DEFAULT_FIT_CONFIG"),
        (data.get("n_train") != syn.B or data.get("n_test") != syn.N_TEST, "dimensions do not match production (B, N_TEST)"),
    )
    for failed, msg in provenance_checks:
        if failed:
            raise ValueError(f"parity receipt {msg}")
    return rec_mc


def _parse_and_check_receipt_keys(
    data: Mapping[str, object],
    *,
    parity_mode: str,
) -> tuple[ParityKeyCheck, ...]:
    raw_keys = data.get("keys")
    if not isinstance(raw_keys, list):
        raise TypeError("parity receipt missing keys list")
    parsed: list[ParityKeyCheck] = []
    for k in raw_keys:
        if not isinstance(k, Mapping):
            raise TypeError("parity receipt key entry must be a mapping")
        within_tol = k.get("within_tolerance")
        if not isinstance(within_tol, bool):
            raise ValueError("parity receipt key missing boolean within_tolerance")
        init_matches = k.get("init_sha_matches_fixture")
        if not isinstance(init_matches, bool):
            raise ValueError("parity receipt key missing boolean init_sha_matches_fixture")
        parsed.append(
            ParityKeyCheck(
                fold=str(k["fold"]),
                seed=int(k["seed"]),
                passed=k.get("passed") is True,
                bit_exact=bool(k["bit_exact"]),
                repeat_bit_exact=k.get("repeat_bit_exact") is True,
                max_abs_err=float(k["max_abs_err"]),
                max_rel_err=float(k["max_rel_err"]),
                within_tolerance=within_tol,
                init_sha_matches_fixture=init_matches,
            )
        )
    keys = tuple(parsed)
    actual_order = tuple((k.fold, k.seed) for k in keys)
    if actual_order != PARITY_EXPECTED_KEYS:
        raise ValueError(
            f"parity receipt keys ({len(actual_order)}) do not match exact ordered 15 historical keys"
        )
    if not all(k.passed for k in keys):
        raise ValueError("parity receipt contains a non-passing key")
    if not all(k.repeat_bit_exact for k in keys):
        raise ValueError("parity receipt contains a key without bit-exact same-box repeat")
    if parity_mode == PARITY_MODE_TOLERANCE_HARD:
        if not all(k.within_tolerance for k in keys):
            raise ValueError("tolerance_hard parity receipt contains a key outside tolerance")
        if not all(k.init_sha_matches_fixture for k in keys):
            raise ValueError(
                "tolerance_hard parity receipt contains a key with init_state_sha256 mismatch"
            )
    return keys


def verify_parity_receipt(
    receipt_path: Path,
    *,
    machine_class: MachineClass | None = None,
    box_id: str | None = None,
    approved_images: Path | Mapping[str, frozenset[str]] | None = None,
) -> ParityReceipt:
    """Validate that ``receipt_path`` is a production passing parity receipt for this box and class."""
    path = Path(receipt_path)
    if not path.is_file():
        raise ValueError(f"parity receipt not found: {path}")
    mc = machine_class or detect_machine_class()
    validate_approved_image(mc, approved_images=approved_images)
    expected_box_id = detect_box_id() if box_id is None else box_id.strip()
    if not expected_box_id:
        raise ValueError("box_id must be a non-empty string")

    data = json.loads(path.read_text(encoding="utf-8"))
    if data.get("passed") is not True:
        raise ValueError(f"parity receipt is not passing: {path}")
    expected_mode = _parity_mode_for_arch(mc.cpu_arch)
    receipt_mode = data.get("parity_mode")
    if not isinstance(receipt_mode, str) or receipt_mode != expected_mode:
        raise ValueError(
            f"parity receipt parity_mode {receipt_mode!r} does not match "
            f"expected mode {expected_mode!r} for cpu_arch {mc.cpu_arch!r}"
        )
    all_within = data.get("all_within_tolerance")
    if not isinstance(all_within, bool):
        raise ValueError("parity receipt missing boolean all_within_tolerance")
    if data.get("same_box_repeat_bit_exact") is not True:
        raise ValueError("parity receipt missing passing A3 same-box bit-exact repeat")
    if data.get("rtol") != PARITY_RTOL or data.get("atol") != PARITY_ATOL:
        raise ValueError("parity receipt tolerance does not match frozen PARITY_RTOL/PARITY_ATOL")

    rec_mc = _check_receipt_provenance(data, mc, expected_box_id, approved_images)
    keys = _parse_and_check_receipt_keys(data, parity_mode=receipt_mode)
    if all_within != all(k.within_tolerance for k in keys):
        raise ValueError("parity receipt all_within_tolerance disagrees with per-key within_tolerance")
    if receipt_mode == PARITY_MODE_TOLERANCE_HARD and not all_within:
        raise ValueError("tolerance_hard parity receipt requires all_within_tolerance=True")
    return ParityReceipt(
        passed=True,
        parity_mode=receipt_mode,
        all_within_tolerance=all_within,
        all_bit_exact=bool(data["all_bit_exact"]),
        same_box_repeat_bit_exact=True,
        rtol=float(data["rtol"]),
        atol=float(data["atol"]),
        base_commit=str(data.get("base_commit", "")),
        image_id=str(data["image_id"]),
        box_id=str(data["box_id"]),
        machine_class=rec_mc,
        machine_class_id=str(data["machine_class_id"]),
        script_hashes=dict(data["script_hashes"]),
        registry_sha256=str(data["registry_sha256"]),
        paired_csv_sha256=str(data["paired_csv_sha256"]),
        paired_npz_sha256=str(data["paired_npz_sha256"]),
        fit_config=dict(data["fit_config"]),
        n_train=int(data["n_train"]),
        n_test=int(data["n_test"]),
        keys=keys,
    )


# ---------------------------------------------------------------------------
# T9-publish & Amendment A1: Bundle publication and deterministic summaries
# ---------------------------------------------------------------------------

_PUBLISHED_ROW_COLS: tuple[str, ...] = (
    "registry",
    "generator",
    "regime",
    "seed",
    "cell",
    "cut",
    "fold_sha256",
    "y_test_sha256",
    "init_sha",
    "trained_sha",
    "status",
    "error_type",
    "epoch_failed",
    "mse_raw",
    "mse_calibrated",
    "mse_ols_start",
    "mse_oracle",
    "ratio",
    "ratio_calibrated",
    "share",
    "share_calibrated",
    "diag_rgat_skip_ratio",
    "diag_edge_effect_ratio",
    "diag_null_attn_mass",
    "diag_c_raw",
    "diag_c",
    "diag_gamma",
    "diag_cal_alpha",
    "diag_cal_slope",
    "diag_cal_intercept",
)

_FOLD_CSV_COLS: tuple[str, ...] = (
    "generator",
    "regime",
    "seed",
    "fold_sha256",
    "y_test_sha256",
    "core_source",
    "n_edges_total",
    "edge_is_fallback_count",
    "n_edges_q05",
    "n_true_q05",
    "n_edges_q10",
    "n_true_q10",
    "n_edges_q20",
    "n_true_q20",
    "fallback_q",
)

_SUMMARY_TABLE1_COLS: tuple[str, ...] = (
    "cell",
    "registry",
    "status",
    "control",
    "generator",
    "regime",
    "applicability",
    "seeds_total",
    "seeds_ok",
    "seeds_failed",
    "mean_ratio",
    "mean_share",
    "share_valid_seeds",
    "mean_delta_ratio",
    "mean_delta_share",
    "delta_share_seeds_pos",
    "gate_N1",
    "gate_N2",
    "gate_L_strong",
    "gate_H_moderate",
    "gate_Path",
    "gate_Bypass",
    "legacy_candidate",
    "gate_X_M",
    "gate_X_S",
    "gate_X_N",
    "exploratory_supported",
    "criterion_changed_post_result",
    "confirmatory",
)

_SUMMARY_TABLE2_COLS: tuple[str, ...] = (
    "contrast_id",
    "claim",
    "generator",
    "regime",
    "mode",
    "pairs",
    "verdict",
)

_PUBLISHED_OK_ARRAYS: tuple[str, ...] = (
    "y_test",
    "pred_ols_start",
    "pred_oracle",
    "pred_raw",
    "pred_calibrated",
)
_PUBLISHED_FAILED_ARRAYS: tuple[str, ...] = ("y_test", "pred_ols_start", "pred_oracle")


class PublishError(RuntimeError):
    """Raised when a checkpoint store fails pre-publication or reload verification."""


def _fmt_float(val: float | None) -> str:
    if val is None:
        return ""
    fval = float(val)
    return repr(0.0 if fval == 0.0 else fval)


def _fmt_bool(val: bool) -> str:
    return "true" if val else "false"


def _fmt_opt_int(val: int | None) -> str:
    return "" if val is None else str(int(val))


def _array_bundle_key(key: RowKey, arr_name: str) -> str:
    reg_name, gen, regime, seed, cell, cut = key
    return f"{reg_name}__{gen}__{regime}__seed{seed}__{cell}__{cut}__{arr_name}"


def fold_metadata_row(fold: lgs.GraphFold, seed: int) -> dict[str, str]:
    """Build one deterministic ``folds.csv`` row from a pre-fit ``GraphFold``."""
    fb_count = int(fold.edge_is_fallback.sum())
    n_total = int(fold.edge_index.shape[1])
    if fold.generator in {"known1hop", "falseedge"}:
        core_source = "single"
    elif fold.generator == "twohop":
        core_source = "planted"
    elif fold.generator in {"screened", "nonlin"}:
        core_source = "fallback" if fb_count > 0 else "discovery"
    else:
        raise ValueError(f"unknown generator {fold.generator!r}")

    q_fields = {
        "n_edges_q05": "",
        "n_true_q05": "",
        "n_edges_q10": "",
        "n_true_q10": "",
        "n_edges_q20": "",
        "n_true_q20": "",
        "fallback_q": "",
    }
    if fold.edge_q is not None:
        q_np = fold.edge_q.detach().cpu().numpy().astype(np.float64)
        t_np = fold.edge_is_true.detach().cpu().numpy().astype(bool)
        for tag, thr in (("q05", 0.05), ("q10", 0.10), ("q20", 0.20)):
            mask = q_np <= thr
            q_fields[f"n_edges_{tag}"] = str(int(mask.sum()))
            q_fields[f"n_true_{tag}"] = str(int((mask & t_np).sum()))
        if fb_count > 0:
            fb_idx = int(np.flatnonzero(fold.edge_is_fallback.detach().cpu().numpy())[0])
            q_fields["fallback_q"] = _fmt_float(float(q_np[fb_idx]))

    return {
        "generator": fold.generator,
        "regime": fold.kind,
        "seed": str(int(seed)),
        "fold_sha256": fold.fold_sha256,
        "y_test_sha256": fold.y_test_sha256,
        "core_source": core_source,
        "n_edges_total": str(n_total),
        "edge_is_fallback_count": str(fb_count),
        **q_fields,
    }


def _factor_contrast_specs(
    registry: Sequence[lgm.CellSpec],
) -> tuple[tuple[str, str, str, str, str, tuple[tuple[str, str, str, str], ...]], ...]:
    base: list[tuple[str, str, str, str, str, tuple[tuple[str, str, str, str], ...]]] = [
        ("H-A1", "Encoder effect", "known1hop", "strong", "lift", (("A10", "full", "A00", "full"), ("A11", "full", "A01", "full"))),
        ("H-A2", "Readout effect", "known1hop", "strong", "lift", (("A01", "full", "A00", "full"), ("A11", "full", "A10", "full"))),
        ("H-B1", "Tier effect at fixed attention", "screened", "moderate", "lift", (("G11", "full", "G01", "full"), ("G10", "full", "G00", "full"))),
        ("H-B1s", "Tiers do no harm", "screened", "strong", "no_harm", (("G11", "full", "G01", "full"), ("G10", "full", "G00", "full"))),
        ("H-B2", "More edges versus tier labels", "screened", "moderate", "lift", (("G20", "full", "G00", "full"), ("G10", "full", "G20", "full"))),
        ("H-B3", "Candidate hop restores a path", "twohop", "strong", "lift", (("G11", "full", "G01", "full"), ("G10", "full", "G00", "full"), ("G11", "full", "G11", "NC2"), ("G10", "full", "G10", "NC2"))),
        ("H-B4", "Normalisation and abstention", "screened", "moderate", "lift", (("G1X", "full", "G10", "full"), ("G11", "full", "G1X", "full"), ("G01", "full", "G00", "full"))),
        ("H-B4", "Normalisation and abstention", "twohop", "moderate", "lift", (("G1X", "full", "G10", "full"), ("G11", "full", "G1X", "full"), ("G01", "full", "G00", "full"))),
        ("H-B5", "Two tiers versus single q<=.10", "screened", "moderate", "lift", (("G10", "full", "Gq10", "full"), ("G11", "full", "Gq10", "full"), ("Gq10", "full", "G00", "full"))),
        ("H-B5", "Two tiers versus single q<=.10", "screened", "strong", "no_harm", (("G10", "full", "Gq10", "full"), ("G11", "full", "Gq10", "full"), ("Gq10", "full", "G00", "full"))),
        ("H-B5", "Two tiers versus single q<=.10", "screened", "noise", "noise_paired", (("G10", "full", "Gq10", "full"), ("G11", "full", "Gq10", "full"), ("Gq10", "full", "G00", "full"))),
        ("H-P1", "Package 2-edge versus 1-edge light", "screened", "moderate", "lift", (("P11", "full", "PL0", "full"),)),
        ("H-P1", "Package 2-edge versus 1-edge light", "twohop", "strong", "lift", (("P11", "full", "PL0", "full"),)),
    ]
    for spec in registry:
        if spec.status != "secondary":
            continue
        for gen in spec.generators:
            for reg, mode in (("moderate", "lift"), ("strong", "no_harm"), ("noise", "noise_paired")):
                base.append(
                    (f"H-P2:{spec.name}", f"Secondary option {spec.name} vs P11", gen, reg, mode, ((spec.name, "full", "P11", "full"),))
                )
    return tuple(base)


def _eval_factor_contrast(
    indexed: Mapping[RowKey, _RowView],
    spec_by_name: Mapping[str, lgm.CellSpec],
    seeds: tuple[int, ...],
    pub_status: str,
    contrast: tuple[str, str, str, str, str, tuple[tuple[str, str, str, str], ...]],
) -> dict[str, str]:
    cid, claim, gen, reg, mode, pairs = contrast
    pair_desc = "; ".join(
        f"{a}{'' if ca == 'full' else f'[{ca}]'}-{b}{'' if cb == 'full' else f'[{cb}]'}"
        for a, ca, b, cb in pairs
    )
    needed_cells = {c for a, _, b, _ in pairs for c in (a, b)}
    if not needed_cells.issubset(spec_by_name):
        verdict = VERDICT_NOT_APPLICABLE
    elif pub_status in {"DEV_COMPLETE", "FIXTURE_DEV_COMPLETE"}:
        verdict = VERDICT_UNEVALUATED_DEV
    elif pub_status.startswith(("INCOMPLETE ", "FIXTURE_INCOMPLETE ")):
        verdict = VERDICT_UNEVALUATED_INCOMPLETE
    else:
        sub_verdicts: list[str] = []
        for a, ca, b, cb in pairs:
            sa, sb = spec_by_name[a], spec_by_name[b]
            ka = [(sa.registry, gen, reg, s, a, ca) for s in seeds]
            kb = [(sb.registry, gen, reg, s, b, cb) for s in seeds]
            if not all(k in indexed for k in (*ka, *kb)):
                sub_verdicts.append(VERDICT_NOT_APPLICABLE)
                continue
            ra = [indexed[k] for k in ka]
            rb = [indexed[k] for k in kb]
            if mode == "noise_paired":
                _, n2, _ = _eval_noise_for_gen(ra, rb)
                sub_verdicts.append(n2)
            else:
                sub_verdicts.append(_eval_paired_share_gate(ra, rb, is_lift=(mode == "lift")))
        verdict = _combine_verdicts(sub_verdicts)
    return {
        "contrast_id": cid,
        "claim": claim,
        "generator": gen,
        "regime": reg,
        "mode": mode,
        "pairs": pair_desc,
        "verdict": verdict,
    }


def _summary_row_for_panel(
    indexed: Mapping[RowKey, _RowView],
    spec_by_name: Mapping[str, lgm.CellSpec],
    verdicts: Mapping[str, GateVerdict],
    seeds: tuple[int, ...],
    panel: tuple[lgm.CellSpec, str, str],
) -> dict[str, str]:
    spec, gen, reg = panel
    leg = verdicts[f"{spec.name}:legacy"]
    exp = verdicts[f"{spec.name}:exploratory"]
    gate_cols = {
        "gate_N1": leg.gates["N1"],
        "gate_N2": leg.gates["N2"],
        "gate_L_strong": leg.gates["L-strong"],
        "gate_H_moderate": leg.gates["H-moderate"],
        "gate_Path": leg.gates["Path"],
        "gate_Bypass": leg.gates["Bypass"],
        "legacy_candidate": _fmt_bool(leg.passed),
        "gate_X_M": exp.gates["X-M"],
        "gate_X_S": exp.gates["X-S"],
        "gate_X_N": exp.gates["X-N"],
        "exploratory_supported": _fmt_bool(exp.passed),
        "criterion_changed_post_result": _fmt_bool(exp.criterion_changed_post_result),
        "confirmatory": _fmt_bool(exp.confirmatory),
    }
    if gen not in spec.generators:
        return {
            "cell": spec.name,
            "registry": spec.registry,
            "status": spec.status,
            "control": "",
            "generator": gen,
            "regime": reg,
            "applicability": VERDICT_NOT_APPLICABLE,
            "seeds_total": "0",
            "seeds_ok": "0",
            "seeds_failed": "0",
            "mean_ratio": "",
            "mean_share": "",
            "share_valid_seeds": "0",
            "mean_delta_ratio": "",
            "mean_delta_share": "",
            "delta_share_seeds_pos": "",
            **gate_cols,
        }

    ctrl_name = spec.control_for(gen) or ""
    c_rows = [indexed[(spec.registry, gen, reg, s, spec.name, "full")] for s in seeds]
    ok_rows = [r for r in c_rows if r.status == _STATUS_OK]
    mean_ratio = _exact_mean([float(cast(float, r.ratio)) for r in ok_rows]) if ok_rows else None
    valid_shares = [float(r.share) for r in ok_rows if r.share is not None]
    mean_share = _exact_mean(valid_shares) if valid_shares else None

    mean_dr: float | None = None
    mean_ds: float | None = None
    n_pos_ds: int | None = None
    if ctrl_name:
        ctrl_spec = spec_by_name[ctrl_name]
        k_rows = [indexed[(ctrl_spec.registry, gen, reg, s, ctrl_name, "full")] for s in seeds]
        r_diffs = [
            float(cast(float, c.ratio)) - float(cast(float, k.ratio))
            for c, k in zip(c_rows, k_rows, strict=True)
            if c.status == _STATUS_OK and k.status == _STATUS_OK
        ]
        if r_diffs:
            mean_dr = _exact_mean(r_diffs)
        s_diffs = [
            float(c.share) - float(k.share)
            for c, k in zip(c_rows, k_rows, strict=True)
            if c.status == _STATUS_OK
            and k.status == _STATUS_OK
            and c.share is not None
            and k.share is not None
        ]
        if s_diffs:
            mean_ds = _exact_mean(s_diffs)
            n_pos_ds = sum(1 for d in s_diffs if d > 0.0)

    return {
        "cell": spec.name,
        "registry": spec.registry,
        "status": spec.status,
        "control": ctrl_name,
        "generator": gen,
        "regime": reg,
        "applicability": "applicable",
        "seeds_total": str(len(c_rows)),
        "seeds_ok": str(len(ok_rows)),
        "seeds_failed": str(len(c_rows) - len(ok_rows)),
        "mean_ratio": _fmt_float(mean_ratio),
        "mean_share": _fmt_float(mean_share),
        "share_valid_seeds": str(len(valid_shares)),
        "mean_delta_ratio": _fmt_float(mean_dr),
        "mean_delta_share": _fmt_float(mean_ds),
        "delta_share_seeds_pos": _fmt_opt_int(n_pos_ds),
        **gate_cols,
    }


def _md_pipe_table(cols: Sequence[str], rows: Sequence[Mapping[str, str]]) -> str:
    lines = [
        "| " + " | ".join(cols) + " |",
        "| " + " | ".join("---" for _ in cols) + " |",
    ]
    lines.extend("| " + " | ".join(str(r[c]) for c in cols) + " |" for r in rows)
    return "\n".join(lines) + "\n"


def render_a1_summaries(
    rows: Sequence[CellResult | Mapping[str, object]],
    *,
    registry: Sequence[lgm.CellSpec] = lgm.REGISTRY,
    verdicts: Mapping[str, GateVerdict],
    publication_status: str,
    seeds: Sequence[int],
) -> tuple[str, str]:
    """Deterministically render ``(summary.csv, summary.md)`` from published rows and verdicts (A1)."""
    sorted_seeds = tuple(sorted(int(s) for s in seeds))
    spec_by_name = {s.name: s for s in registry}
    indexed: dict[RowKey, _RowView] = {}
    for raw in rows:
        rv = _to_row_view(raw)
        if rv.key[0] != "control":
            indexed[rv.key] = rv

    n_total = len(registry)
    n_candidates = sum(1 for s in registry if s.status == "candidate")
    n_reference = sum(1 for s in registry if s.status == "reference")
    n_secondary = sum(1 for s in registry if s.status == "secondary")
    n_compared = n_candidates + n_reference + n_secondary

    t1_rows = [
        _summary_row_for_panel(indexed, spec_by_name, verdicts, sorted_seeds, (spec, gen, reg))
        for spec in registry
        for gen in _GENERATORS_ORDER
        for reg in _REGIMES
    ]
    t2_rows = [
        _eval_factor_contrast(indexed, spec_by_name, sorted_seeds, publication_status, c)
        for c in _factor_contrast_specs(registry)
    ]

    csv_buf = io.StringIO()
    csv_buf.write(
        f"# status={publication_status}; cells_tested={n_compared}; "
        f"candidates={n_candidates}; reference={n_reference}; "
        f"secondary={n_secondary}; registry_ids={n_total}\n"
    )
    w1 = csv.DictWriter(csv_buf, fieldnames=_SUMMARY_TABLE1_COLS, lineterminator="\n")
    w1.writeheader()
    w1.writerows(t1_rows)
    csv_buf.write("\n# factor_contrasts\n")
    w2 = csv.DictWriter(csv_buf, fieldnames=_SUMMARY_TABLE2_COLS, lineterminator="\n")
    w2.writeheader()
    w2.writerows(t2_rows)

    md_parts = [
        f"# Light-Graph Results Summary ({publication_status})\n\n",
        (
            f"Cells tested: {n_compared} ({n_candidates} candidates, {n_reference} reference, "
            f"{n_secondary} secondary; {n_total} registry IDs)\n\n"
        ),
        "## Matrix Summary\n\n",
        _md_pipe_table(_SUMMARY_TABLE1_COLS, t1_rows),
        "\n## Factor Contrasts\n\n",
        _md_pipe_table(_SUMMARY_TABLE2_COLS, t2_rows),
    ]
    return csv_buf.getvalue(), "".join(md_parts)


_HEX2_RE = re.compile(r"^[0-9a-f]{2}$")
_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")


def _scan_work_machine_classes(work_root: Path) -> set[str]:
    ck_root = work_root / "checkpoints"
    if not ck_root.is_dir():
        return set()
    classes: set[str] = set()
    for shard_dir in sorted(ck_root.iterdir()):
        if shard_dir.name.startswith(".") or not shard_dir.is_dir() or not _HEX2_RE.match(shard_dir.name):
            continue
        for key_dir in sorted(shard_dir.iterdir()):
            if key_dir.name.startswith(".") or not key_dir.is_dir() or not _HEX64_RE.match(key_dir.name):
                continue
            meta_path = key_dir / "meta.json"
            if not meta_path.is_file():
                raise PublishError(f"missing meta.json in committed checkpoint {key_dir}")
            try:
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
            except (OSError, ValueError) as exc:
                raise PublishError(f"corrupt meta.json at {meta_path}: {exc}") from exc
            mc_val = meta.get("machine_class_id")
            if not isinstance(mc_val, str) or len(mc_val) != 64:
                raise PublishError(f"invalid machine_class_id in {meta_path}")
            classes.add(mc_val)
    return classes


@dataclass(frozen=True)
class _SeedBlockScan:
    complete_seeds: tuple[int, ...]
    results_by_seed: Mapping[int, list[tuple[WorkUnit, CellResult]]]
    missing_by_seed: Mapping[int, list[str]]
    corrupt: tuple[tuple[str, str], ...]
    fold_meta_by_id: Mapping[tuple[str, str, int], dict[str, str]]


@dataclass(frozen=True)
class _ScanContext:
    work_root: Path
    registry: tuple[lgm.CellSpec, ...]
    mc_id: str
    n_train: int
    n_test: int
    cfg: syn.FitConfig
    reg_sha: str
    s_hashes: Mapping[str, str]
    fold_cache: Mapping[FoldCacheKey, lgs.GraphFold] | None
    fit_pin: lgfp.VerifiedFitPin | None = None


def _scan_seed_blocks(ctx: _ScanContext, seeds: tuple[int, ...]) -> _SeedBlockScan:
    complete: list[int] = []
    results_by_seed: dict[int, list[tuple[WorkUnit, CellResult]]] = {}
    missing_by_seed: dict[int, list[str]] = {}
    corrupt: list[tuple[str, str]] = []
    spec_by_name = {s.name: s for s in ctx.registry}
    digests = _StreamingFoldDigests(ctx.fold_cache)

    try:
        for seed in seeds:
            all_units = enumerate_t1_work_units(
                (seed,),
                registry=ctx.registry,
                batch="all",
                n_train=ctx.n_train,
                n_test=ctx.n_test,
                cfg=ctx.cfg,
            )
            seed_res: list[tuple[WorkUnit, CellResult]] = []
            seed_missing: list[str] = []
            seed_corrupt = False
            for unit in all_units:
                digest = key_digest(unit, ctx.mc_id)
                cdir = checkpoint_dir(ctx.work_root, digest)
                if not cdir.is_dir():
                    label = (
                        f"{unit.generator}/{unit.regime}/seed{seed}/{unit.cell}/inner{unit.inner_split}"
                        if unit.kind == "inner"
                        else f"{unit.generator}/{unit.regime}/seed{seed}/{unit.cell}/{unit.cut}"
                    )
                    seed_missing.append(label)
                    continue
                fold_sha = digests.expected_fold_sha(unit, spec_by_name)
                expected = _ExpectedCheckpoint(
                    digest,
                    ctx.mc_id,
                    ctx.reg_sha,
                    ctx.s_hashes,
                    fold_sha,
                    asdict(ctx.cfg),
                    ctx.n_train,
                    ctx.n_test,
                    fit_pin=ctx.fit_pin,
                )
                state, reason = _read_and_check_dir(cdir, expected)
                if state != "valid":
                    corrupt.append((digest, reason or state))
                    seed_corrupt = True
                    continue
                if unit.kind != "inner":
                    seed_res.append((unit, load_checkpoint_result(cdir)))
            if seed_missing:
                missing_by_seed[seed] = seed_missing
            elif not seed_corrupt:
                complete.append(seed)
                results_by_seed[seed] = seed_res
    finally:
        digests.clear_active()

    return _SeedBlockScan(
        tuple(complete), results_by_seed, missing_by_seed, tuple(corrupt), digests.outer_meta
    )


def _is_full_t1_registry(registry: Sequence[lgm.CellSpec]) -> bool:
    return (
        tuple(s.name for s in registry) == tuple(s.name for s in lgm.REGISTRY)
        and lgm.registry_sha256(registry) == lgm.registry_sha256(lgm.REGISTRY)
    )


def _is_official_t1_config(
    registry: Sequence[lgm.CellSpec],
    n_train: int,
    n_test: int,
    cfg: syn.FitConfig,
) -> bool:
    return (
        _is_full_t1_registry(registry)
        and n_train == syn.B
        and n_test == syn.N_TEST
        and cfg == syn.DEFAULT_FIT_CONFIG
    )


def _resolve_publication_status(
    scan: _SeedBlockScan,
    expected_seeds: tuple[int, ...],
    *,
    is_official: bool,
    allow_incomplete: bool,
) -> tuple[str, tuple[int, ...], bool]:
    if expected_seeds not in (lgs.CONFIRM_SEEDS, lgs.DEV_SEEDS):
        raise PublishError(
            f"expected_seeds {expected_seeds} must be canonical CONFIRM_SEEDS or DEV_SEEDS"
        )
    if scan.corrupt:
        listed = ", ".join(f"{k} ({r})" for k, r in scan.corrupt[:5])
        raise PublishError(f"corrupt checkpoint record(s) refused: {listed}")
    k = len(scan.complete_seeds)
    total = len(expected_seeds)
    if k == total:
        if expected_seeds == lgs.DEV_SEEDS:
            status = "DEV_COMPLETE" if is_official else "FIXTURE_DEV_COMPLETE"
        else:
            status = "COMPLETE" if is_official else "FIXTURE_COMPLETE"
        return status, scan.complete_seeds, False
    if not allow_incomplete:
        missing_flat = [m for ms in scan.missing_by_seed.values() for m in ms]
        sample = ", ".join(missing_flat[:5])
        raise PublishError(f"missing {len(missing_flat)} required key(s): {sample}")
    if expected_seeds != lgs.CONFIRM_SEEDS:
        raise PublishError("incomplete publication is only allowed for CONFIRM_SEEDS")
    if k == 0:
        raise PublishError("not_started / insufficient: 0 complete seed blocks")
    if k < 2:
        raise PublishError(f"insufficient complete seed blocks: {k}/{total} (need >= 2)")
    prefix = "INCOMPLETE" if is_official else "FIXTURE_INCOMPLETE"
    return f"{prefix} {k}/{total}", scan.complete_seeds, True


def _result_to_csv_row(res: CellResult) -> dict[str, str]:
    return {
        "registry": res.registry,
        "generator": res.generator,
        "regime": res.regime,
        "seed": str(int(res.seed)),
        "cell": res.cell,
        "cut": res.cut,
        "fold_sha256": res.fold_sha256,
        "y_test_sha256": res.y_test_sha256,
        "init_sha": res.init_sha,
        "trained_sha": "" if res.trained_sha is None else res.trained_sha,
        "status": res.status,
        "error_type": "" if res.error_type is None else res.error_type,
        "epoch_failed": _fmt_opt_int(res.epoch_failed),
        "mse_raw": _fmt_float(res.mse_raw),
        "mse_calibrated": _fmt_float(res.mse_calibrated),
        "mse_ols_start": _fmt_float(res.mse_ols_start),
        "mse_oracle": _fmt_float(res.mse_oracle),
        "ratio": _fmt_float(res.ratio),
        "ratio_calibrated": _fmt_float(res.ratio_calibrated),
        "share": _fmt_float(res.share),
        "share_calibrated": _fmt_float(res.share_calibrated),
        "diag_rgat_skip_ratio": _fmt_float(res.diag_rgat_skip_ratio),
        "diag_edge_effect_ratio": _fmt_float(res.diag_edge_effect_ratio),
        "diag_null_attn_mass": _fmt_float(res.diag_null_attn_mass),
        "diag_c_raw": _fmt_float(res.diag_c_raw),
        "diag_c": _fmt_float(res.diag_c),
        "diag_gamma": _fmt_float(res.diag_gamma),
        "diag_cal_alpha": _fmt_float(res.diag_cal_alpha),
        "diag_cal_slope": _fmt_float(res.diag_cal_slope),
        "diag_cal_intercept": _fmt_float(res.diag_cal_intercept),
    }


def _verify_staged_row_arrays(
    row: Mapping[str, str],
    key: RowKey,
    npz: Mapping[str, np.ndarray],
    arr_names: set[str],
    fold_meta: Mapping[str, str],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if (
        row["fold_sha256"] != fold_meta["fold_sha256"]
        or row["y_test_sha256"] != fold_meta["y_test_sha256"]
    ):
        raise PublishError(f"fold_sha256 or y_test_sha256 mismatch against folds.csv for {key}")
    want = _PUBLISHED_OK_ARRAYS if row["status"] == _STATUS_OK else _PUBLISHED_FAILED_ARRAYS
    for name in want:
        if _array_bundle_key(key, name) not in arr_names:
            raise PublishError(f"missing staged array {name} for {key}")
    if row["status"] != _STATUS_OK:
        for forbidden in ("pred_raw", "pred_calibrated"):
            if _array_bundle_key(key, forbidden) in arr_names:
                raise PublishError(f"failed row must not carry {forbidden}: {key}")
    y_arr = np.ascontiguousarray(npz[_array_bundle_key(key, "y_test")], dtype=np.float64)
    if hashlib.sha256(y_arr.tobytes()).hexdigest() != fold_meta["y_test_sha256"]:
        raise PublishError(f"pre-fit y_test_sha256 mismatch for {key}")
    return (
        y_arr,
        npz[_array_bundle_key(key, "pred_ols_start")],
        npz[_array_bundle_key(key, "pred_oracle")],
    )


def _candidate_tier_empty(fold_meta: Mapping[str, str]) -> bool:
    if fold_meta["generator"] != "screened":
        return False
    fb_count = int(fold_meta["edge_is_fallback_count"])
    core_count = fb_count if fb_count > 0 else int(fold_meta["n_edges_q05"])
    return int(fold_meta["n_edges_total"]) - core_count == 0


def _verify_staged_identity_pairs(
    status_by_key: Mapping[RowKey, str],
    npz: Mapping[str, np.ndarray],
    expected_folds: Mapping[tuple[str, str, int], Mapping[str, str]],
) -> None:
    for (gen, reg, seed), fmeta in expected_folds.items():
        pairs: list[tuple[RowKey, RowKey]] = []
        if gen == "twohop":
            pairs.append((
                ("graph", gen, reg, seed, "G20", "full"),
                ("architecture", gen, reg, seed, "A00", "full"),
            ))
        elif _candidate_tier_empty(fmeta):
            pairs.extend((
                (("graph", gen, reg, seed, "G10", "full"), ("graph", gen, reg, seed, "G00", "full")),
                (("graph", gen, reg, seed, "G11", "full"), ("graph", gen, reg, seed, "G01", "full")),
            ))
        for k_a, k_b in pairs:
            sa, sb = status_by_key.get(k_a), status_by_key.get(k_b)
            if sa is None or sb is None:
                continue
            if sa != sb:
                raise PublishError(
                    f"identity pair {k_a[4]} vs {k_b[4]} status mismatch on {(gen, reg, seed)}: {sa} vs {sb}"
                )
            if sa != _STATUS_OK:
                continue
            for arr_name in ("pred_raw", "pred_calibrated"):
                a = npz[_array_bundle_key(k_a, arr_name)]
                b = npz[_array_bundle_key(k_b, arr_name)]
                if a.dtype != b.dtype or not _bytes_equal_canonical(a, b):
                    raise PublishError(
                        f"identity pair {k_a[4]} vs {k_b[4]} diverged on {(gen, reg, seed)} ({arr_name})"
                    )


def _verify_staged_ok_metrics(
    row: Mapping[str, str],
    key: RowKey,
    y_ols_ora: tuple[np.ndarray, np.ndarray, np.ndarray],
    npz: Mapping[str, np.ndarray],
) -> None:
    y_arr, ols_arr, ora_arr = y_ols_ora
    raw_arr = npz[_array_bundle_key(key, "pred_raw")]
    cal_arr = npz[_array_bundle_key(key, "pred_calibrated")]
    re = _score_metrics(_ScoreInputs(row["regime"], y_arr, ols_arr, ora_arr, raw_arr, cal_arr))
    checks = (
        ("mse_raw", re.mse_raw),
        ("mse_calibrated", re.mse_calibrated),
        ("mse_ols_start", re.mse_ols_start),
        ("mse_oracle", re.mse_oracle),
        ("ratio", re.ratio),
        ("ratio_calibrated", re.ratio_calibrated),
        ("share", re.share),
        ("share_calibrated", re.share_calibrated),
    )
    for col, exp_val in checks:
        if row[col] != _fmt_float(exp_val):
            raise PublishError(f"recomputed {col} mismatch for {key}")


_DIAG_COLS: tuple[str, ...] = (
    "diag_rgat_skip_ratio",
    "diag_edge_effect_ratio",
    "diag_null_attn_mass",
    "diag_c_raw",
    "diag_c",
    "diag_gamma",
    "diag_cal_alpha",
    "diag_cal_slope",
    "diag_cal_intercept",
)
_NEURAL_DIAG_COLS = frozenset({
    "diag_rgat_skip_ratio",
    "diag_edge_effect_ratio",
    "diag_null_attn_mass",
    "diag_cal_alpha",
    "diag_cal_slope",
    "diag_cal_intercept",
})
_GATED_DIAG_COLS = frozenset({
    "diag_c_raw",
    "diag_c",
    "diag_cal_alpha",
    "diag_cal_slope",
    "diag_cal_intercept",
})
_CAL_DIAG_COLS = frozenset({"diag_cal_alpha", "diag_cal_intercept"})


def _required_diag_cols(
    key: RowKey, spec_by_name: Mapping[str, lgm.CellSpec]
) -> frozenset[str]:
    reg_name, _gen, regime, _seed, cell, _cut = key
    if reg_name == "control":
        control_map = {
            "head_only": _NEURAL_DIAG_COLS,
            "MC1": _CAL_DIAG_COLS,
            "PC3": frozenset() if regime == "noise" else _CAL_DIAG_COLS,
        }
        return control_map.get(cell, frozenset())
    spec = spec_by_name[cell]
    if spec.has_network:
        return _NEURAL_DIAG_COLS | {"diag_gamma"} if spec.readout == "gated_linear" else _NEURAL_DIAG_COLS
    return _GATED_DIAG_COLS


def _verify_staged_ok_diags(
    row: Mapping[str, str],
    key: RowKey,
    spec_by_name: Mapping[str, lgm.CellSpec],
) -> None:
    required = _required_diag_cols(key, spec_by_name)
    for col in _DIAG_COLS:
        raw = row.get(col, "")
        if raw == "":
            if col in required:
                raise PublishError(f"missing required diagnostic {col} on {key}")
            continue
        try:
            fval = float(raw)
        except ValueError as exc:
            raise PublishError(f"non-numeric {col}={raw!r} on {key}") from exc
        if not math.isfinite(fval):
            raise PublishError(f"non-finite {col}={raw!r} on {key}")


def _reload_and_verify_staged(
    stage_dir: Path,
    expected_folds: Mapping[tuple[str, str, int], dict[str, str]],
    spec_by_name: Mapping[str, lgm.CellSpec] | None = None,
) -> list[dict[str, str]]:
    specs = {s.name: s for s in lgm.REGISTRY} if spec_by_name is None else spec_by_name
    with (stage_dir / "rows.csv").open("r", encoding="utf-8", newline="") as fh:
        reloaded_rows = list(csv.DictReader(fh))
    with np.load(stage_dir / "arrays.npz", allow_pickle=False) as npz:
        arr_names = set(npz.files)
        ref_ols: dict[tuple[str, str, int], np.ndarray] = {}
        ref_oracle: dict[tuple[str, str, int], np.ndarray] = {}
        status_by_key: dict[RowKey, str] = {}
        for row in reloaded_rows:
            key: RowKey = (
                row["registry"],
                row["generator"],
                row["regime"],
                int(row["seed"]),
                row["cell"],
                row["cut"],
            )
            fid = (row["generator"], row["regime"], int(row["seed"]))
            y_arr, ols_arr, ora_arr = _verify_staged_row_arrays(
                row, key, npz, arr_names, expected_folds[fid]
            )
            if fid in ref_ols:
                if not np.array_equal(ols_arr, ref_ols[fid]):
                    raise PublishError(f"pred_ols_start mismatch across cells on fold {fid}")
                if not np.array_equal(ora_arr, ref_oracle[fid]):
                    raise PublishError(f"pred_oracle mismatch across cells on fold {fid}")
            else:
                ref_ols[fid] = ols_arr.copy()
                ref_oracle[fid] = ora_arr.copy()
            status_by_key[key] = row["status"]
            if row["status"] == _STATUS_OK:
                _verify_staged_ok_metrics(row, key, (y_arr, ols_arr, ora_arr), npz)
                _verify_staged_ok_diags(row, key, specs)
        _verify_staged_identity_pairs(status_by_key, npz, expected_folds)
    return reloaded_rows


def _write_csv_file(path: Path, fieldnames: Sequence[str], rows: Sequence[Mapping[str, str]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


class PublishKwargs(TypedDict, total=False):
    seeds: Sequence[int]
    registry: Sequence[lgm.CellSpec]
    machine_class: MachineClass | None
    fold_cache: Mapping[FoldCacheKey, lgs.GraphFold] | None
    n_train: int
    n_test: int
    cfg: syn.FitConfig
    allow_incomplete: bool
    fit_revision_manifest: Path | None
    refit_check_receipt: Path | None


_PUBLISH_KWARGS = frozenset({
    "seeds",
    "registry",
    "machine_class",
    "fold_cache",
    "n_train",
    "n_test",
    "cfg",
    "allow_incomplete",
    "fit_revision_manifest",
    "refit_check_receipt",
})


def _write_staged_tables(
    stage_dir: Path,
    pub_results: Sequence[CellResult],
    fold_rows: Sequence[dict[str, str]],
) -> None:
    _write_csv_file(stage_dir / "folds.csv", _FOLD_CSV_COLS, fold_rows)
    row_dicts = [_result_to_csv_row(res) for res in pub_results]
    _write_csv_file(stage_dir / "rows.csv", _PUBLISHED_ROW_COLS, row_dicts)

    npz_dict: dict[str, np.ndarray] = {}
    for res in pub_results:
        key: RowKey = (res.registry, res.generator, res.regime, int(res.seed), res.cell, res.cut)
        names = _PUBLISHED_OK_ARRAYS if res.status == _STATUS_OK else _PUBLISHED_FAILED_ARRAYS
        for name in names:
            val = getattr(res, name)
            if val is None:
                raise PublishError(f"missing array {name} on {key}")
            npz_dict[_array_bundle_key(key, name)] = np.asarray(val)
    (stage_dir / "arrays.npz").write_bytes(_arrays_to_npz_bytes(npz_dict))


@dataclass(frozen=True)
class _ManifestInputs:
    pub_status: str
    expected_seeds: tuple[int, ...]
    pub_seeds: tuple[int, ...]
    n_train: int
    n_test: int
    fit_config: Mapping[str, object]
    registry: tuple[lgm.CellSpec, ...]
    reg_sha: str
    app: Mapping[str, CellApplicability]
    app_sha: str
    mc: MachineClass
    mc_id: str
    s_hashes: Mapping[str, str]
    fold_rows: Sequence[dict[str, str]]
    file_hashes: Mapping[str, str]
    verdicts: Mapping[str, GateVerdict]
    fit_pin: lgfp.VerifiedFitPin | None = None


def _build_manifest_dict(mi: _ManifestInputs) -> dict[str, object]:
    out: dict[str, object] = {
        "schema_version": _CHECKPOINT_SCHEMA_VERSION,
        "tier": "T1",
        "publication_status": mi.pub_status,
        "seed_kind": "dev" if mi.expected_seeds == lgs.DEV_SEEDS else "confirm",
        "expected_seeds": list(mi.expected_seeds),
        "published_seeds": list(mi.pub_seeds),
        "n_train": mi.n_train,
        "n_test": mi.n_test,
        "fit_config": dict(mi.fit_config),
        "registry": [asdict(spec) for spec in mi.registry],
        "registry_sha256": mi.reg_sha,
        "applicability": [asdict(mi.app[spec.name]) for spec in mi.registry],
        "applicability_sha256": mi.app_sha,
        "machine_class": asdict(mi.mc),
        "machine_class_id": mi.mc_id,
        "image_id": mi.mc.image_id,
        "script_hashes": dict(mi.s_hashes),
        "thresholds": {
            "NOISE_MAX": NOISE_MAX,
            "X_NOISE_MAX": X_NOISE_MAX,
            "NOISE_PAIRED_TOL": NOISE_PAIRED_TOL,
            "LIFT_MIN": LIFT_MIN,
            "NO_HARM": NO_HARM,
            "SEEDS_POSITIVE_MIN": SEEDS_POSITIVE_MIN,
            "CUT_MAX": CUT_MAX,
        },
        "folds": [
            {
                "generator": fr["generator"],
                "regime": fr["regime"],
                "seed": int(fr["seed"]),
                "fold_sha256": fr["fold_sha256"],
                "y_test_sha256": fr["y_test_sha256"],
            }
            for fr in mi.fold_rows
        ],
        "file_sha256": dict(mi.file_hashes),
        "verdicts": {
            k: {
                "cell": v.cell,
                "registry": v.registry,
                "status": v.status,
                "track": v.track,
                "gates": dict(v.gates),
                "passed": v.passed,
                "criterion_changed_post_result": v.criterion_changed_post_result,
                "confirmatory": v.confirmatory,
            }
            for k, v in mi.verdicts.items()
        },
    }
    if mi.fit_pin is not None:
        out["fit_revision_pin"] = mi.fit_pin.manifest_record()
        out["refit_check_receipt_sha256"] = mi.fit_pin.receipt_sha256
    return out


def _verify_prefit_fold_record(
    rec_path: Path,
    computed: Mapping[str, str],
    expected_hashes: Mapping[str, str],
    *,
    fit_pin: lgfp.VerifiedFitPin | None = None,
) -> dict[str, str]:
    if not rec_path.is_file():
        raise PublishError(f"missing pre-fit fold record {rec_path}")
    try:
        recorded = json.loads(rec_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise PublishError(f"corrupt pre-fit fold record {rec_path}: {exc}") from exc
    if not isinstance(recorded, Mapping):
        raise PublishError(f"malformed pre-fit fold record {rec_path}")
    rec_hashes = recorded.get("script_hashes")
    if rec_hashes != dict(expected_hashes) and not (
        fit_pin is not None and fit_pin.matches_script_hashes(rec_hashes)
    ):
        raise PublishError(f"stale pre-fit fold record {rec_path}: script_hashes mismatch")
    rec_row = recorded.get("row")
    if rec_row != computed:
        raise PublishError(
            f"pre-fit fold record {rec_path} disagrees with regenerated fold metadata"
        )
    return cast(dict[str, str], rec_row)


def _collect_fold_rows(
    work_root: Path,
    pub_seeds: Sequence[int],
    fold_meta_by_id: Mapping[tuple[str, str, int], dict[str, str]],
    dims_and_hashes: tuple[tuple[int, int], Mapping[str, str]],
    fold_cache: Mapping[FoldCacheKey, lgs.GraphFold] | None = None,
    *,
    fit_pin: lgfp.VerifiedFitPin | None = None,
) -> tuple[list[dict[str, str]], dict[tuple[str, str, int], dict[str, str]]]:
    dims, expected_hashes = dims_and_hashes
    n_train, n_test = dims
    fold_rows: list[dict[str, str]] = []
    fold_by_id: dict[tuple[str, str, int], dict[str, str]] = {}
    for seed in pub_seeds:
        for gen in _GENERATORS_ORDER:
            for reg in _REGIMES:
                fid = (gen, reg, seed)
                computed = fold_meta_by_id.get(fid)
                if computed is None:
                    fold = (
                        fold_cache[(seed, gen, reg, n_train, n_test)]
                        if fold_cache is not None and (seed, gen, reg, n_train, n_test) in fold_cache
                        else make_fold_for(gen, reg, seed, n_train=n_train, n_test=n_test)
                    )
                    computed = fold_metadata_row(fold, seed)
                rec_path = _fold_record_path(work_root, gen, reg, seed, dims)
                f_row = _verify_prefit_fold_record(rec_path, computed, expected_hashes, fit_pin=fit_pin)
                fold_rows.append(f_row)
                fold_by_id[fid] = f_row
    return fold_rows, fold_by_id


def _finalize_staged_bundle(
    stage_dir: Path,
    mi: _ManifestInputs,
    *,
    is_incomplete: bool,
    is_official: bool,
) -> dict[str, object]:
    manifest = _build_manifest_dict(mi)
    (stage_dir / "manifest.json").write_text(
        json.dumps(manifest, sort_keys=True, indent=2) + "\n", encoding="utf-8"
    )
    if is_incomplete:
        marker_name = "INCOMPLETE"
    elif is_official:
        marker_name = "COMPLETE"
    else:
        marker_name = "FIXTURE_COMPLETE"
    (stage_dir / marker_name).write_text(f"{mi.pub_status}\n", encoding="utf-8")
    return manifest


def publish(
    work_root: Path,
    out_dir: Path,
    **kwargs: Unpack[PublishKwargs],
) -> dict[str, object]:
    """Atomically publish a verified bundle with A1 deterministic summaries outside the repo."""
    unknown = set(kwargs) - _PUBLISH_KWARGS
    if unknown:
        raise TypeError(f"publish() got unexpected keyword argument(s): {sorted(unknown)}")
    out_path = Path(out_dir)
    _check_outside_repo(out_path)
    if out_path.exists():
        raise FileExistsError(f"refusing to overwrite existing output directory: {out_path}")

    work_path = Path(work_root)
    expected_seeds = tuple(int(s) for s in kwargs.get("seeds", lgs.CONFIRM_SEEDS))
    registry = tuple(kwargs.get("registry", lgm.REGISTRY))
    mc = kwargs.get("machine_class") or detect_machine_class()
    mc_id = machine_class_id(mc)
    n_train, n_test = kwargs.get("n_train", syn.B), kwargs.get("n_test", syn.N_TEST)
    cfg = kwargs.get("cfg", syn.DEFAULT_FIT_CONFIG)
    fold_cache = kwargs.get("fold_cache")

    seen_classes = _scan_work_machine_classes(work_path)
    if len(seen_classes) > 1 or (seen_classes and seen_classes != {mc_id}):
        raise PublishError(
            f"mixed or mismatched machine classes in {work_path}: {sorted(seen_classes)} vs {mc_id}"
        )

    reg_sha = lgm.registry_sha256(registry)
    app = build_applicability(registry)
    app_sha, s_hashes = applicability_sha256(app), script_source_hashes()
    a4_reg_sha = _a4_registry_sha256(reg_sha, app_sha)
    try:
        fit_pin = lgfp.resolve_fit_pin_for_publish(
            work_root=work_path,
            machine_class_id=mc_id,
            live_script_hashes=s_hashes,
            live_t1_reg_sha=reg_sha,
            live_a4_reg_sha=a4_reg_sha,
            manifest_path=kwargs.get("fit_revision_manifest"),
            receipt_path=kwargs.get("refit_check_receipt"),
        )
    except lgfp.FitPinError as exc:
        raise PublishError(str(exc)) from exc
    is_official = _is_official_t1_config(registry, n_train, n_test, cfg)

    scan = _scan_seed_blocks(
        _ScanContext(
            work_path, registry, mc_id, n_train, n_test, cfg, reg_sha, s_hashes, fold_cache, fit_pin=fit_pin
        ),
        expected_seeds,
    )
    pub_status, pub_seeds, is_incomplete = _resolve_publication_status(
        scan, expected_seeds, is_official=is_official, allow_incomplete=kwargs.get("allow_incomplete", False)
    )

    reg_order = {spec.name: idx for idx, spec in enumerate(registry)}
    gen_order = {g: idx for idx, g in enumerate(_GENERATORS_ORDER)}
    regi_order = {r: idx for idx, r in enumerate(_REGIMES)}
    pub_results = sorted(
        (res for s in pub_seeds for _, res in scan.results_by_seed[s]),
        key=lambda r: (
            reg_order.get(r.cell, len(registry)),
            r.cell,
            gen_order[r.generator],
            regi_order[r.regime],
            int(r.seed),
            r.cut,
        ),
    )
    fold_rows, fold_by_id = _collect_fold_rows(
        work_path, pub_seeds, scan.fold_meta_by_id, ((n_train, n_test), s_hashes), fold_cache, fit_pin=fit_pin
    )
    spec_by_name = {spec.name: spec for spec in registry}

    out_path.parent.mkdir(parents=True, exist_ok=True)
    stage_dir = out_path.parent / f".tmp-publish-{out_path.name}-{os.getpid()}-{uuid.uuid4().hex[:8]}"
    stage_dir.mkdir(parents=True, exist_ok=False)
    try:
        _write_staged_tables(stage_dir, pub_results, fold_rows)
        reloaded_rows = _reload_and_verify_staged(stage_dir, fold_by_id, spec_by_name)
        verdicts = evaluate_gates(
            [r for r in reloaded_rows if r["registry"] != "control"],
            registry=registry,
            incomplete=is_incomplete,
        )
        sum_csv, sum_md = render_a1_summaries(
            reloaded_rows,
            registry=registry,
            verdicts=verdicts,
            publication_status=pub_status,
            seeds=pub_seeds,
        )
        (stage_dir / "summary.csv").write_text(sum_csv, encoding="utf-8")
        (stage_dir / "summary.md").write_text(sum_md, encoding="utf-8")
        file_hashes = {
            fname: hashlib.sha256((stage_dir / fname).read_bytes()).hexdigest()
            for fname in ("rows.csv", "folds.csv", "arrays.npz", "summary.csv", "summary.md")
        }
        manifest = _finalize_staged_bundle(
            stage_dir,
            _ManifestInputs(
                pub_status,
                expected_seeds,
                pub_seeds,
                n_train,
                n_test,
                asdict(cfg),
                registry,
                reg_sha,
                app,
                app_sha,
                mc,
                mc_id,
                s_hashes,
                fold_rows,
                file_hashes,
                verdicts,
                fit_pin=fit_pin,
            ),
            is_incomplete=is_incomplete,
            is_official=is_official,
        )
        stage_dir.rename(out_path)
    except BaseException:
        shutil.rmtree(stage_dir, ignore_errors=True)
        raise
    return manifest


# ---------------------------------------------------------------------------
# A4 Wiring: Registry-driven work units, cross-tier key reuse, A3 cell execution
# ---------------------------------------------------------------------------


@functools.lru_cache(maxsize=1)
def _a4_effects_sha256() -> str:
    import lg_readings as lgread

    return lgread.effects_sha256(lgread.build_a4_effect_list())


def _a4_registry_sha256(reg_sha: str, app_sha: str) -> str:
    return lgr.registry_sha256(
        t1_registry_sha=reg_sha,
        t1_applicability_sha=app_sha,
        effects_sha=_a4_effects_sha256(),
    )


def _fit_key_canonical_str(fk: lgr.FitKey) -> str:
    return lgr.fit_key_canonical_str(fk)


def _decode_g_from_edge_token(edge_token: str, generator: str) -> str:
    tok_base = edge_token.split("|", 1)[0]
    if tok_base == "fold":
        return "m" if generator in ("known1hop", "falseedge") else "c"
    if tok_base == "fold:2rel":
        return "t"
    if tok_base == "nbr_only":
        return "true"
    return tok_base


def _levels_from_fit_key(fk: lgr.FitKey, explicit: Mapping[str, str] | None = None) -> dict[str, str]:
    """Decode the collapsed effective 18-factor levels directly from ``fk`` (never uncollapsed overrides)."""
    parts = fk.model_cfg.split(".")
    non_g = [k for k in lgr.FACTOR_ORDER if k != "G"]
    if len(parts) != len(non_g):
        raise ValueError(f"cannot decode model_cfg {fk.model_cfg!r}")
    lv = dict(zip(non_g, parts, strict=True))
    lv["G"] = _decode_g_from_edge_token(fk.edge_token, fk.generator)
    if explicit is not None:
        exp_u = lgm.fit_unit_config(explicit, fk.generator, fk.edge_token, i3_at_b2=lgr.A3_I3_B2)
        exp_cfg = ".".join(exp_u[k] for k in non_g)
        if exp_cfg != fk.model_cfg:
            raise ValueError(
                f"explicit levels collapse to {exp_cfg!r}, disagreeing with FitKey.model_cfg {fk.model_cfg!r}"
            )
    return lv


def _add_t1_entry_templates(entry: lgr.CellEntry, mapping: dict[lgr.FitKey, WorkUnit]) -> None:
    spec = lgm.cell_spec(entry.name)
    for gen in entry.generators:
        exp = lgr.expand_cell_keys(entry, generators=(gen,), include_controls=False)
        for fk in (*exp.own, *exp.required):
            base_k = fk.base_key()
            if fk.repeat != 0 or base_k in mapping:
                continue
            cut_name = fk.edge_token.split("|", 1)[1] if "|" in fk.edge_token else "full"
            if gen == "known1hop" and fk.edge_token in {"none"} and "NC1" in entry.t1_cuts:
                cut_name = "NC1"
            kind = "cut" if cut_name != "full" else fk.kind
            cell_name = spec.base_cell if (kind == "full" and spec.base_cell is not None) else spec.name
            mapping[base_k] = WorkUnit(
                tier="T1",
                seed=0,
                generator=gen,
                regime=fk.regime,
                cell=cell_name,
                kind=kind,
                cut=cut_name,
                inner_split=fk.inner_split,
                repeat=0,
                n_train=fk.sample_size,
                canonical_cell=cell_name,
            )


@functools.lru_cache(maxsize=1)
def _t1_fit_key_to_unit_template() -> Mapping[lgr.FitKey, WorkUnit]:
    """Map every T1 base FitKey (repeat=0) to its exact T1 WorkUnit template (seed=0)."""
    mapping: dict[lgr.FitKey, WorkUnit] = {}
    for _, entry in lgr.iter_tier("T1"):
        if entry.kind != "reference_r1":
            _add_t1_entry_templates(entry, mapping)
    for gen in lgr.T1_GENERATORS:
        for reg in lgr.REGIMES:
            hk = lgr.FitKey(syn.B, gen, reg, "head", "jnt", "-", 0, -1, 0)
            mapping[hk] = WorkUnit("T1", 0, gen, reg, "head_only", "head", n_train=syn.B)
    return MappingProxyType(mapping)


@functools.lru_cache(maxsize=1)
def _t1_repeat_fit_key_to_unit_template() -> Mapping[lgr.FitKey, WorkUnit]:
    """Map T1 deliberate repeat keys (G20 on twohop, repeat=1) to their exact T1 WorkUnit."""
    mapping: dict[lgr.FitKey, WorkUnit] = {}
    for _, entry in lgr.iter_tier("T1"):
        if entry.name != "G20":
            continue
        exp = lgr.expand_cell_keys(entry, generators=("twohop",), include_controls=False)
        for fk in (*exp.own, *exp.required):
            if fk.repeat == 0:
                continue
            mapping[fk] = WorkUnit(
                tier="T1",
                seed=0,
                generator="twohop",
                regime=fk.regime,
                cell="G20",
                kind="full",
                cut="full",
                inner_split=-1,
                repeat=fk.repeat,
                n_train=fk.sample_size,
                canonical_cell="A00",
            )
    return MappingProxyType(mapping)


def work_unit_for_fit_key(
    fit_key: lgr.FitKey,
    seed: int,
    *,
    levels: Mapping[str, str] | None = None,
    tier: str = "registry",
) -> WorkUnit:
    """Resolve a registry ``FitKey`` to its producing ``WorkUnit`` (T1 exact or tier-independent)."""
    t1_map = _t1_fit_key_to_unit_template()
    base_k = fit_key.base_key()
    if fit_key.repeat == 0 and base_k in t1_map:
        return replace(t1_map[base_k], seed=int(seed))
    t1_rep = _t1_repeat_fit_key_to_unit_template()
    if fit_key.repeat > 0 and fit_key in t1_rep:
        return replace(t1_rep[fit_key], seed=int(seed))

    fk_str = _fit_key_canonical_str(base_k)
    if fit_key.kind == "head":
        cell_name = "head_only_rjt" if fit_key.model_cfg == "rjt" else "head_only"
        return WorkUnit(
            tier=tier,
            seed=int(seed),
            generator=fit_key.generator,
            regime=fit_key.regime,
            cell=cell_name,
            kind="head",
            cut="full",
            inner_split=-1,
            repeat=fit_key.repeat,
            n_train=fit_key.sample_size,
            canonical_cell=cell_name,
            draw=fit_key.draw,
            edge_token=fit_key.edge_token,
            registry_fit_key=fk_str,
        )

    lv = _levels_from_fit_key(fit_key, levels)
    base_cstr = lgr.canonical_string(lv, sample_size=syn.B)
    cstr = base_cstr if fit_key.sample_size == syn.B else f"{base_cstr}@b{fit_key.sample_size}"
    cut_name = fit_key.edge_token.split("|", 1)[1] if "|" in fit_key.edge_token else "full"
    kind = "cut" if cut_name != "full" else fit_key.kind
    return WorkUnit(
        tier=tier,
        seed=int(seed),
        generator=fit_key.generator,
        regime=fit_key.regime,
        cell=cstr,
        kind=kind,
        cut=cut_name,
        inner_split=fit_key.inner_split,
        repeat=fit_key.repeat,
        n_train=fit_key.sample_size,
        canonical_cell=fit_key.model_cfg,
        draw=fit_key.draw,
        edge_token=fit_key.edge_token,
        registry_fit_key=fk_str,
        levels_json=json.dumps(lv, sort_keys=True, separators=(",", ":")),
    )


def _tier_comparator_fit_keys(tier: str) -> list[tuple[lgr.FitKey, Mapping[str, str] | None]]:
    out: list[tuple[lgr.FitKey, Mapping[str, str] | None]] = []
    if tier in {"PkgH", "PkgJ"}:
        gens = lgr.A3_GENERATORS
        bsizes: tuple[int, ...] = (syn.B,)
    elif tier == "PkgH-B":
        gens = lgr.A3_GENERATORS
        bsizes = (218, 436)
    else:
        return out

    for bsize in bsizes:
        for gen in gens:
            prim = lgr.make_levels(G="m") if gen in ("known1hop", "falseedge") else lgr.make_levels(G="c")
            for reg in lgr.REGIMES:
                for lv in (prim, dict(lgr.P11)):
                    pair = lgr.cell_fit_keys(lv, gen, reg, sample_size=bsize)
                    if pair is not None:
                        out.extend((fk, lv) for fk in (*pair[0], *pair[1]))
                out.append((lgr.FitKey(bsize, gen, reg, "head", "jnt", "-", 0, -1, 0), None))
    return out


def _add_cell_twin_fit_keys(
    cell: lgr.CellEntry, ordered: dict[lgr.FitKey, Mapping[str, str] | None]
) -> None:
    if not cell.levels or cell.levels["G"] == "zero":
        return
    twin_lv = lgr.canonicalize({**cell.levels, "G": "zero"})
    for gen in cell.generators:
        for reg in lgr.REGIMES:
            pair = lgr.cell_fit_keys(twin_lv, gen, reg, sample_size=cell.sample_size)
            if pair is not None:
                for fk in (*pair[0], *pair[1]):
                    ordered.setdefault(fk.base_key(), twin_lv)


def _collect_tier_fit_keys(tier: str) -> list[tuple[lgr.FitKey, Mapping[str, str] | None]]:
    ordered: dict[lgr.FitKey, Mapping[str, str] | None] = {}
    for _, cell in lgr.iter_tier(tier):
        exp = lgr.expand_cell_keys(cell, include_controls=True)
        for fk in (*exp.own, *exp.required):
            ordered.setdefault(fk.base_key(), cell.levels)
        mv = lgr.matched_v1(cell.levels) if cell.levels else None
        for fk in exp.controls:
            ordered.setdefault(fk.base_key(), None if fk.kind == "head" else mv)
        _add_cell_twin_fit_keys(cell, ordered)
    for fk, lv in _tier_comparator_fit_keys(tier):
        ordered.setdefault(fk.base_key(), lv)
    return list(ordered.items())


def enumerate_tier_work_units(
    tier: str,
    seeds: Sequence[int],
    *,
    batch: str = "all",
    n_train: int = syn.B,
    incremental_only: bool = False,
) -> tuple[WorkUnit, ...]:
    """Enumerate work units for any executable tier from ``lg_registry``."""
    if tier not in lgr.EXECUTABLE_TIERS:
        raise ValueError(f"tier {tier!r} is not executable; allowed: {lgr.EXECUTABLE_TIERS}")
    if tier == "T1":
        t1_specs = tuple(lgm.cell_spec(cell.name) for _, cell in lgr.iter_tier("T1"))
        return enumerate_t1_work_units(seeds, registry=t1_specs, batch=batch, n_train=n_train)

    prior_keys: set[lgr.FitKey] = set()
    if incremental_only:
        prior_keys = _owned_fit_keys_before(tier)

    key_items = _collect_tier_fit_keys(tier)
    if incremental_only:
        key_items = [(fk, lv) for fk, lv in key_items if fk not in prior_keys]

    units: list[WorkUnit] = []
    for seed in seeds:
        for gen in lgr.A3_GENERATORS:
            for reg in lgr.REGIMES:
                for fk, lv in key_items:
                    if fk.generator == gen and fk.regime == reg:
                        units.append(work_unit_for_fit_key(fk, int(seed), levels=lv, tier=tier))
    return tuple(units)


def _owned_fit_keys_before(tier: str) -> set[lgr.FitKey]:
    owned: set[lgr.FitKey] = set(_t1_fit_key_to_unit_template())
    for prev in lgr.EXECUTABLE_TIERS:
        if prev == tier:
            break
        if prev == "T1":
            continue
        owned.update(fk for fk, _ in _collect_tier_fit_keys(prev))
    return owned


@functools.lru_cache(maxsize=1)
def _executable_tier_key_owners() -> Mapping[lgr.FitKey, str]:
    owners: dict[lgr.FitKey, str] = {}
    for fk in _t1_fit_key_to_unit_template():
        owners.setdefault(fk, "T1")
    for tier in lgr.EXECUTABLE_TIERS:
        if tier == "T1":
            continue
        for fk, _ in _collect_tier_fit_keys(tier):
            owners.setdefault(fk, tier)
    return MappingProxyType(owners)


def tier_key_owner(fit_key: lgr.FitKey) -> str:
    """Return the first executable tier that owns ``fit_key``."""
    owner = _executable_tier_key_owners().get(fit_key.base_key())
    if owner is None:
        raise ValueError(f"fit key is not owned by any executable tier: {fit_key}")
    return owner


class ResolveCheckpointKwargs(TypedDict, total=False):
    levels: Mapping[str, str] | None
    cfg: syn.FitConfig
    n_test: int
    registry: Sequence[lgm.CellSpec]
    fold_cache: dict[FoldCacheKey, lgs.GraphFold] | None
    inner_cache: dict[tuple[FoldCacheKey, int, int], lgs.GraphFold] | None
    t1_a3_manifest: Mapping[str, object] | None
    _provenance: tuple[str, str, Mapping[str, str]] | None
    fit_revision_manifest: Path | None
    refit_check_receipt: Path | None
    _fit_pin: lgfp.VerifiedFitPin | None


_RESOLVE_CKPT_KWARGS = frozenset({
    "levels",
    "cfg",
    "n_test",
    "registry",
    "fold_cache",
    "inner_cache",
    "t1_a3_manifest",
    "_provenance",
    "fit_revision_manifest",
    "refit_check_receipt",
    "_fit_pin",
})


def _t1_map_key(fk: lgr.FitKey, seed: int) -> str:
    fk_str = _fit_key_canonical_str(fk.base_key())
    return f"{fk_str}@s{seed}" if fk.repeat == 0 else f"{fk_str}|r{fk.repeat}@s{seed}"


def _verify_t1_a3_entry(
    cdir: Path,
    fit_key: lgr.FitKey,
    seed: int,
    digest_and_mc: tuple[str, str],
    t1_a3_manifest: Mapping[str, object],
) -> None:
    digest, mc_id = digest_and_mc
    if t1_a3_manifest.get("machine_class_id") != mc_id:
        raise CorruptCheckpointError(
            f"t1_a3_manifest machine_class_id mismatch: {t1_a3_manifest.get('machine_class_id')} != {mc_id}"
        )
    key_map = cast(Mapping[str, Mapping[str, object]], t1_a3_manifest.get("t1_key_map", {}))
    mkey = _t1_map_key(fit_key, seed)
    entry = key_map.get(mkey)
    if entry is None:
        raise CorruptCheckpointError(f"T1 key {mkey} absent from sealed t1_a3_manifest t1_key_map")
    if entry.get("key_digest") != digest:
        raise CorruptCheckpointError(
            f"T1 key {mkey} digest {digest} disagrees with sealed t1_key_map {entry.get('key_digest')!r}"
        )
    pinned_init = entry.get("init_sha")
    if isinstance(pinned_init, str) and pinned_init:
        row_obj = cast(Mapping[str, object], json.loads((cdir / "row.json").read_text(encoding="utf-8")))
        if row_obj.get("init_sha") != pinned_init:
            raise CorruptCheckpointError(
                f"T1 key {mkey} init_sha {row_obj.get('init_sha')!r} != sealed {pinned_init!r}"
            )
    reading_hashes = cast(Mapping[str, str], t1_a3_manifest.get("reading_record_sha256", {}))
    if digest in reading_hashes:
        r_path = cdir / "readings.json"
        if not r_path.is_file():
            raise CorruptCheckpointError(f"missing T1 readings.json authenticated by t1_a3_manifest: {digest}")
        actual_sha = hashlib.sha256(r_path.read_bytes()).hexdigest()
        if actual_sha != reading_hashes[digest]:
            raise CorruptCheckpointError(f"T1 readings.json digest mismatch against t1_a3_manifest: {digest}")


def resolve_checkpoint_for_fit_key(
    work_root: Path,
    fit_key: lgr.FitKey,
    seed: int,
    mc: MachineClass,
    **kwargs: Unpack[ResolveCheckpointKwargs],
) -> tuple[WorkUnit, Path]:
    """Resolve and authenticate the producing checkpoint directory for ``fit_key`` on ``mc``."""
    unknown = set(kwargs) - _RESOLVE_CKPT_KWARGS
    if unknown:
        raise TypeError(
            f"resolve_checkpoint_for_fit_key() got unexpected keyword argument(s): {sorted(unknown)}"
        )
    levels = kwargs.get("levels")
    cfg = kwargs.get("cfg", syn.DEFAULT_FIT_CONFIG)
    n_test = kwargs.get("n_test", syn.N_TEST)
    registry = tuple(kwargs.get("registry", lgm.REGISTRY))
    fold_cache: dict[FoldCacheKey, lgs.GraphFold] = (
        {} if kwargs.get("fold_cache") is None else cast(dict[FoldCacheKey, lgs.GraphFold], kwargs["fold_cache"])
    )
    inner_cache: dict[tuple[FoldCacheKey, int, int], lgs.GraphFold] = (
        {}
        if kwargs.get("inner_cache") is None
        else cast(dict[tuple[FoldCacheKey, int, int], lgs.GraphFold], kwargs["inner_cache"])
    )
    t1_a3_manifest = kwargs.get("t1_a3_manifest")

    eff_unit = _bind_unit(work_unit_for_fit_key(fit_key, seed, levels=levels), cfg, n_test)
    mc_id = machine_class_id(mc)
    digest = key_digest(eff_unit, mc_id)
    cdir = checkpoint_dir(Path(work_root), digest)
    if not cdir.exists():
        raise FileNotFoundError(f"missing checkpoint for {fit_key} seed={seed}: {cdir}")

    spec_by_name = {s.name: s for s in registry}
    fold_sha = _unit_expected_fold_sha(eff_unit, spec_by_name, fold_cache, inner_cache)
    prov = kwargs.get("_provenance")
    if prov is None:
        reg_sha = lgm.registry_sha256(registry)
        app_sha = applicability_sha256(build_applicability(registry))
        a4_reg_sha = _a4_registry_sha256(reg_sha, app_sha)
        s_hashes: Mapping[str, str] = script_source_hashes()
    else:
        reg_sha, a4_reg_sha, s_hashes = prov
    fit_pin = lgfp.resolve_fit_pin_for_publish(
        work_root=Path(work_root),
        machine_class_id=mc_id,
        live_script_hashes=s_hashes,
        live_t1_reg_sha=reg_sha,
        live_a4_reg_sha=a4_reg_sha,
        manifest_path=kwargs.get("fit_revision_manifest"),
        receipt_path=kwargs.get("refit_check_receipt"),
        preverified=kwargs.get("_fit_pin"),
    )
    expected_reg_sha = a4_reg_sha if eff_unit.registry_fit_key else reg_sha
    expected = _ExpectedCheckpoint(
        digest,
        mc_id,
        expected_reg_sha,
        s_hashes,
        fold_sha,
        asdict(eff_unit.fit_config),
        eff_unit.n_train,
        eff_unit.n_test,
        fit_pin=fit_pin,
    )
    state, reason = _read_and_check_dir(cdir, expected)
    if state != "valid":
        raise CorruptCheckpointError(f"checkpoint {digest} invalid ({state}): {reason}")
    if t1_a3_manifest is not None and not eff_unit.registry_fit_key:
        _verify_t1_a3_entry(cdir, fit_key, seed, (digest, mc_id), t1_a3_manifest)
    return eff_unit, cdir


def _compute_registry_unit_result(
    env: _ExecEnv,
    unit: WorkUnit,
    fold: lgs.GraphFold,
    readings_out: dict[str, object] | None,
) -> CellResult:
    if unit.kind == "head":
        anchor = "rjt" if unit.cell == "head_only_rjt" else "jnt"
        head_spec = lgm.cell_spec_from_factors(
            lgr.make_levels(AN=anchor), name=unit.cell, status="exploratory"
        )
        res = fit_cell(
            fold,
            unit.seed,
            head_spec,
            cfg=unit.fit_config,
            decoder_zero=True,
            readings_hook=env.readings_hook,
            readings_out=readings_out,
        )
        return replace(res, registry="control", cell=unit.cell)

    levels = cast(dict[str, str], json.loads(unit.levels_json))
    spec = lgm.cell_spec_from_factors(levels, name=unit.cell, status="exploratory")
    target_fold = fold
    if unit.kind == "inner":
        target_fold = _get_inner_fold(env, unit, fold, XFIT_FOLDS)
    cut_edges = cut_edges_for(unit.generator, unit.cut) if unit.cut != "full" else frozenset()
    edges = lgs.edges_for_a3(
        target_fold,
        levels["G"],
        seed=unit.seed,
        draw=unit.draw,
        cut=cut_edges,
    )
    return fit_cell(
        target_fold,
        unit.seed,
        spec,
        cfg=unit.fit_config,
        cut=cut_edges,
        cut_name=unit.cut,
        edges_override=edges,
        readings_hook=env.readings_hook,
        readings_out=readings_out,
    )


# ---------------------------------------------------------------------------
# A4 4c: T1 A3 manifest and per-package exploratory publication
# ---------------------------------------------------------------------------

PACKAGE_TIERS: tuple[str, ...] = ("PkgH", "PkgH-B", "PkgJ")
_T1_A3_MANIFEST_VERSION = "lg-t1-a3-manifest-v1"
_PACKAGE_BUNDLE_SCHEMA_VERSION = "lg-package-bundle-v1"
_PACKAGE_FOLD_COLS: tuple[str, ...] = ("n_train", "heldout_sha256", *_FOLD_CSV_COLS)
_PACKAGE_ROW_COLS: tuple[str, ...] = (
    "role",
    "cell",
    "canonical_str",
    "generator",
    "regime",
    "seed",
    "sample_size",
    "draw",
    "cut",
    "owner_tier",
    "key_digest",
    "fold_sha256",
    "y_test_sha256",
    "heldout_sha256",
    "status",
    "mse_raw",
    "mse_calibrated",
    "mse_ols_start",
    "mse_oracle",
    "ratio",
    "ratio_calibrated",
    "share",
    "share_calibrated",
    "error_type",
    "epoch_failed",
)


def _pkg_array_key(row: Mapping[str, str], arr_name: str) -> str:
    return (
        f"{row['role']}__{row['generator']}__{row['regime']}__seed{row['seed']}"
        f"__b{row['sample_size']}__d{row['draw']}__{row['key_digest']}__{arr_name}"
    )


def _t1_tuple_map_rows() -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    for _, entry in lgr.iter_tier("T1"):
        if entry.kind == "reference_r1":
            continue
        rows.append({
            "t1_id": entry.name,
            "tuple_id": entry.tuple_id,
            "canonical_str": entry.canonical_str,
        })
    return rows


class SealT1A3Kwargs(TypedDict, total=False):
    work_root: Path | None
    seeds: Sequence[int] | None
    cfg: syn.FitConfig
    n_test: int


_SEAL_T1_A3_KWARGS = frozenset({"work_root", "seeds", "cfg", "n_test"})


def _read_t1_checkpoint_init_and_reading(work_root: Path, digest: str) -> tuple[str | None, str | None]:
    cdir = checkpoint_dir(work_root, digest)
    m_path = cdir / "meta.json"
    row_path = cdir / "row.json"
    init_sha: str | None = None
    if m_path.is_file() and row_path.is_file():
        meta_obj = cast(Mapping[str, object], json.loads(m_path.read_text(encoding="utf-8")))
        row_bytes = row_path.read_bytes()
        if hashlib.sha256(row_bytes).hexdigest() != str(meta_obj.get("row_sha256", "")):
            raise PublishError(f"T1 checkpoint row_sha256 mismatch at {digest}")
        row_obj = cast(Mapping[str, object], json.loads(row_bytes.decode("utf-8")))
        init_val = row_obj.get("init_sha")
        if isinstance(init_val, str) and init_val:
            init_sha = init_val
    r_path = cdir / "readings.json"
    reading_sha = hashlib.sha256(r_path.read_bytes()).hexdigest() if r_path.is_file() else None
    return init_sha, reading_sha


def _build_t1_a3_key_map(
    pub_seeds: tuple[int, ...],
    mc_id: str,
    cfg: syn.FitConfig,
    n_test: int,
    work_root: Path | None,
) -> tuple[dict[str, dict[str, object]], dict[str, str]]:
    t1_key_map: dict[str, dict[str, object]] = {}
    reading_hashes: dict[str, str] = {}
    all_t1_fks = (*_t1_fit_key_to_unit_template(), *_t1_repeat_fit_key_to_unit_template())
    for fk in all_t1_fks:
        for s in pub_seeds:
            unit = _bind_unit(work_unit_for_fit_key(fk, s), cfg, n_test)
            digest = key_digest(unit, mc_id)
            rec: dict[str, object] = {
                "key_digest": digest,
                "cell": unit.cell,
                "kind": unit.kind,
                "cut": unit.cut,
                "repeat": unit.repeat,
                "generator": unit.generator,
                "regime": unit.regime,
                "seed": s,
            }
            if work_root is not None:
                init_sha, reading_sha = _read_t1_checkpoint_init_and_reading(Path(work_root), digest)
                if init_sha is not None:
                    rec["init_sha"] = init_sha
                if reading_sha is not None:
                    reading_hashes[digest] = reading_sha
            t1_key_map[_t1_map_key(fk, s)] = rec
    return t1_key_map, reading_hashes


def seal_t1_a3_manifest(
    t1_bundle_dir: Path,
    output_dir: Path,
    **kwargs: Unpack[SealT1A3Kwargs],
) -> dict[str, object]:
    """Seal ``t1_tuple_map.csv`` and ``t1_a3_manifest.json`` outside the untouched T1 bundle."""
    unknown = set(kwargs) - _SEAL_T1_A3_KWARGS
    if unknown:
        raise TypeError(f"seal_t1_a3_manifest() got unexpected keyword argument(s): {sorted(unknown)}")
    t1_path = Path(t1_bundle_dir).resolve()
    out_path = Path(output_dir)
    _check_outside_repo(out_path)
    out_resolved = out_path.resolve()
    if out_resolved == t1_path or t1_path in out_resolved.parents:
        raise ValueError(f"t1_a3_manifest must sit outside the T1 bundle: {out_path}")

    t1_mpath = t1_path / "manifest.json"
    if not t1_mpath.is_file():
        raise PublishError(f"missing T1 manifest.json at {t1_mpath}")
    t1_mbytes = t1_mpath.read_bytes()
    t1_manifest = cast(dict[str, object], json.loads(t1_mbytes.decode("utf-8")))
    t1_msha = hashlib.sha256(t1_mbytes).hexdigest()
    mc_id = str(t1_manifest["machine_class_id"])
    raw_seeds = kwargs.get("seeds")
    pub_seeds = tuple(
        int(s)
        for s in (
            cast(Sequence[int], t1_manifest["published_seeds"]) if raw_seeds is None else raw_seeds
        )
    )
    cfg = kwargs.get("cfg", syn.DEFAULT_FIT_CONFIG)
    n_test = kwargs.get("n_test", syn.N_TEST)
    t1_key_map, reading_hashes = _build_t1_a3_key_map(
        pub_seeds, mc_id, cfg, n_test, kwargs.get("work_root")
    )

    out_path.mkdir(parents=True, exist_ok=True)
    map_rows = _t1_tuple_map_rows()
    map_tmp = out_path / f".tmp-t1_tuple_map-{os.getpid()}-{uuid.uuid4().hex[:8]}.csv"
    _write_csv_file(map_tmp, ("t1_id", "tuple_id", "canonical_str"), map_rows)
    map_sha = hashlib.sha256(map_tmp.read_bytes()).hexdigest()
    map_tmp.replace(out_path / "t1_tuple_map.csv")

    manifest: dict[str, object] = {
        "schema_version": _T1_A3_MANIFEST_VERSION,
        "t1_manifest_sha256": t1_msha,
        "t1_registry_sha256": str(t1_manifest["registry_sha256"]),
        "t1_applicability_sha256": str(t1_manifest["applicability_sha256"]),
        "machine_class": t1_manifest["machine_class"],
        "machine_class_id": mc_id,
        "published_seeds": list(pub_seeds),
        "t1_tuple_map_sha256": map_sha,
        "t1_key_map": t1_key_map,
        "reading_record_sha256": reading_hashes,
    }
    man_tmp = out_path / f".tmp-t1_a3_manifest-{os.getpid()}-{uuid.uuid4().hex[:8]}.json"
    man_tmp.write_text(json.dumps(manifest, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    man_tmp.replace(out_path / "t1_a3_manifest.json")
    return manifest


def _verify_t1_a3_external(
    manifest: Mapping[str, object],
    t1_bundle_dir: Path | None,
    work_root: Path | None,
) -> None:
    if t1_bundle_dir is not None:
        t1_mpath = Path(t1_bundle_dir) / "manifest.json"
        if not t1_mpath.is_file():
            raise PublishError(f"missing T1 bundle manifest.json: {t1_mpath}")
        t1_bytes = t1_mpath.read_bytes()
        if hashlib.sha256(t1_bytes).hexdigest() != manifest.get("t1_manifest_sha256"):
            raise PublishError("T1 bundle manifest.json digest disagrees with t1_a3_manifest.json")
        t1_m = cast(dict[str, object], json.loads(t1_bytes.decode("utf-8")))
        if t1_m.get("machine_class_id") != manifest.get("machine_class_id"):
            raise PublishError("T1 bundle machine_class_id disagrees with t1_a3_manifest.json")
    if work_root is not None:
        wpath = Path(work_root)
        for digest, expected_sha in cast(
            Mapping[str, str], manifest.get("reading_record_sha256", {})
        ).items():
            r_path = checkpoint_dir(wpath, digest) / "readings.json"
            if not r_path.is_file():
                raise PublishError(f"missing authenticated T1 reading record for {digest}")
            if hashlib.sha256(r_path.read_bytes()).hexdigest() != expected_sha:
                raise PublishError(f"T1 reading record digest mismatch for {digest}")


def verify_t1_a3_manifest(
    manifest_path: Path,
    *,
    t1_bundle_dir: Path | None = None,
    work_root: Path | None = None,
) -> tuple[dict[str, object], str]:
    """Verify ``t1_a3_manifest.json``, its tuple map, T1 bundle digest, and T1 reading records."""
    mpath = Path(manifest_path)
    if not mpath.is_file():
        raise PublishError(f"missing t1_a3_manifest.json: {mpath}")
    mbytes = mpath.read_bytes()
    msha = hashlib.sha256(mbytes).hexdigest()
    manifest = cast(dict[str, object], json.loads(mbytes.decode("utf-8")))
    if manifest.get("schema_version") != _T1_A3_MANIFEST_VERSION:
        raise PublishError(f"unexpected t1_a3_manifest schema_version: {manifest.get('schema_version')!r}")
    mc_sha = hashlib.sha256(
        json.dumps(manifest["machine_class"], sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    if mc_sha != manifest.get("machine_class_id"):
        raise PublishError("t1_a3_manifest machine_class_id does not match machine_class")
    map_path = mpath.parent / "t1_tuple_map.csv"
    if not map_path.is_file():
        raise PublishError(f"missing t1_tuple_map.csv alongside {mpath}")
    if hashlib.sha256(map_path.read_bytes()).hexdigest() != manifest.get("t1_tuple_map_sha256"):
        raise PublishError("t1_tuple_map.csv digest mismatch against t1_a3_manifest.json")
    _verify_t1_a3_external(manifest, t1_bundle_dir, work_root)
    return manifest, msha


def _manifest_authenticated_digests(mdata: Mapping[str, object]) -> set[str]:
    deps = cast(Mapping[str, object], mdata.get("dependencies", {}))
    digests: set[str] = set()
    for bucket in ("own_keys", "control_keys", "comparator_keys", "twin_keys", "inner_keys"):
        for rec in cast(Sequence[Mapping[str, object]], deps.get(bucket, ())):
            d = rec.get("key_digest")
            if isinstance(d, str) and d:
                digests.add(d)
    for d in cast(Sequence[str], deps.get("t1_keys_read", ())):
        digests.add(str(d))
    for ds in cast(Mapping[str, Sequence[str]], deps.get("prior_tier_keys_read", {})).values():
        digests.update(str(d) for d in ds)
    return digests


@dataclass(frozen=True)
class _AuthenticatedPriorBundle:
    tier: str
    bundle_dir: Path
    manifest_sha256: str
    manifest: Mapping[str, object]
    rows: tuple[dict[str, str], ...]
    arrays: Mapping[str, np.ndarray]
    authenticated_digests: frozenset[str]
    published_seeds: tuple[int, ...]
    skipped_seeds: tuple[int, ...]
    has_b_block: bool


def _verify_prior_bundle_files(ptier: str, bdir: Path, mdata: Mapping[str, object]) -> None:
    file_hashes = mdata.get("file_sha256")
    if not isinstance(file_hashes, Mapping):
        raise PublishError(f"prior bundle {ptier} manifest missing file_sha256")
    for req_file in _REQUIRED_DISCOVERY_FILES:
        if req_file not in file_hashes:
            raise PublishError(f"prior bundle {ptier} missing required file hash {req_file!r}")
    for fname, exp_sha in file_hashes.items():
        fpath = bdir / str(fname)
        if not fpath.is_file():
            raise PublishError(f"prior bundle {ptier} missing file {fname!r}")
        if hashlib.sha256(fpath.read_bytes()).hexdigest() != str(exp_sha):
            raise PublishError(f"prior bundle {ptier} file SHA-256 mismatch for {fname!r}")
    if str(file_hashes.get("effects.json", "")) != _a4_effects_sha256():
        raise PublishError(f"prior bundle {ptier} effects.json disagrees with frozen A4 effects")


def _load_authenticated_prior_bundle(
    ptier: str, mp: Path, mc_id: str
) -> tuple[dict[str, str], _AuthenticatedPriorBundle]:
    if not mp.is_file():
        raise PublishError(f"missing prior bundle manifest for {ptier}: {mp}")
    mbytes = mp.read_bytes()
    mdata = cast(dict[str, object], json.loads(mbytes.decode("utf-8")))
    if mdata.get("tier") != ptier:
        raise PublishError(f"prior manifest tier mismatch: expected {ptier!r}, got {mdata.get('tier')!r}")
    if mdata.get("machine_class_id") != mc_id:
        raise PublishError(
            f"prior bundle {ptier} machine_class_id {mdata.get('machine_class_id')!r} != {mc_id!r}"
        )
    bdir = mp.parent
    _verify_prior_bundle_files(ptier, bdir, mdata)

    with (bdir / "rows.csv").open("r", encoding="utf-8", newline="") as fh:
        prior_rows = tuple(dict(r) for r in csv.DictReader(fh))
    with np.load(bdir / "arrays.npz", allow_pickle=False) as npz:
        prior_arrays = {k: np.asarray(npz[k]) for k in npz.files}
    pub_seeds = tuple(int(s) for s in cast(Sequence[int], mdata.get("published_seeds", ())))
    skipped = tuple(int(s) for s in cast(Sequence[int], mdata.get("skipped_incomplete_seeds", ())))
    has_b = any(int(r["sample_size"]) > syn.B for r in prior_rows)
    msha = hashlib.sha256(mbytes).hexdigest()
    meta = {"manifest_sha256": msha, "machine_class_id": mc_id}
    bundle = _AuthenticatedPriorBundle(
        tier=ptier,
        bundle_dir=bdir,
        manifest_sha256=msha,
        manifest=mdata,
        rows=prior_rows,
        arrays=prior_arrays,
        authenticated_digests=frozenset(_manifest_authenticated_digests(mdata)),
        published_seeds=pub_seeds,
        skipped_seeds=skipped,
        has_b_block=has_b,
    )
    return meta, bundle


def _verify_prior_package_manifests(
    tier: str,
    prior_manifests: Mapping[str, Path] | None,
    mc_id: str,
) -> tuple[dict[str, dict[str, str]], dict[str, _AuthenticatedPriorBundle]]:
    priors = dict(prior_manifests or {})
    if tier == "PkgJ" and "PkgH" not in priors:
        raise PublishError("PkgJ publication requires prior_manifests['PkgH'] pointing to PkgH manifest.json")
    verified: dict[str, dict[str, str]] = {}
    bundles: dict[str, _AuthenticatedPriorBundle] = {}
    for ptier, ppath in sorted(priors.items()):
        meta, bundle = _load_authenticated_prior_bundle(ptier, Path(ppath), mc_id)
        verified[ptier] = meta
        bundles[ptier] = bundle
    return verified, bundles


def _head_only_label_for_an(an_level: str) -> str:
    rule = lgr.head_only_control(an_level)
    return {
        "t1_head_fit": "head_only",
        "rjt_head_fit": "head_only_rjt",
        "closed_form_ols": "head_only_frz",
        "closed_form_ridge": "head_only_rfz",
    }[rule]


def _primary_control_levels(gen: str) -> dict[str, str]:
    return lgr.make_levels(G="m") if gen in {"known1hop", "falseedge"} else lgr.make_levels(G="c")


def _cell_applicable_generators(cell: lgr.CellEntry) -> tuple[str, ...]:
    b2 = cell.levels["B"] == "b2"
    return tuple(
        gen for gen in cell.generators if lgr.edge_token(gen, "strong", cell.levels["G"], b2=b2) is not None
    )


def _pkg_cell_spec_dict(cell: lgr.CellEntry) -> dict[str, object]:
    app_gens = _cell_applicable_generators(cell)
    prim_by_gen = {
        g: lgr.canonical_string(_primary_control_levels(g), sample_size=cell.sample_size)
        for g in app_gens
    }
    mv_cstr = lgr.canonical_string(lgr.matched_v1(cell.levels), sample_size=cell.sample_size)
    twin_cstr = (
        None
        if cell.levels["G"] == "zero"
        else lgr.canonical_string(
            lgr.canonicalize({**cell.levels, "G": "zero"}), sample_size=cell.sample_size
        )
    )
    return {
        "name": cell.name,
        "canonical_str": cell.canonical_str,
        "tuple_id": cell.tuple_id,
        "sample_size": cell.sample_size,
        "levels": dict(cell.levels),
        "status": "exploratory",
        "legacy_candidate": False,
        "applicable_generators": list(app_gens),
        "primary_control_by_gen": prim_by_gen,
        "matched_v1_canonical_str": mv_cstr,
        "head_only_cell": _head_only_label_for_an(cell.levels["AN"]),
        "twin_canonical_str": twin_cstr,
    }


@dataclass(frozen=True)
class _PkgSpecRequest:
    role: str
    cell_label: str
    canonical_str: str
    fit_key: lgr.FitKey
    levels: Mapping[str, str] | None
    inner_fit_keys: tuple[lgr.FitKey, ...] = ()
    s_level: str = "s0"
    closed_form_head: str | None = None


def _requests_for_levels(
    role_and_label: tuple[str, str],
    lv: Mapping[str, str],
    gen: str,
    reg: str,
    sample_size: int,
) -> list[_PkgSpecRequest]:
    role, cstr = role_and_label
    pair = lgr.cell_fit_keys(lv, gen, reg, sample_size=sample_size)
    if pair is None:
        return []
    own, req = pair
    s_level = lv["S"]
    if s_level in ("xs", "xr"):
        out: list[_PkgSpecRequest] = []
        for base_fk in req:
            if base_fk.kind != "full":
                continue
            inners = tuple(
                sorted(
                    (fk for fk in own if fk.kind == "inner" and fk.draw == base_fk.draw),
                    key=lambda x: x.inner_split,
                )
            )
            out.append(
                _PkgSpecRequest(role, cstr, cstr, base_fk, lv, inner_fit_keys=inners, s_level=s_level)
            )
        return out
    return [_PkgSpecRequest(role, cstr, cstr, fk, lv) for fk in own if fk.kind == "full"]


def _requests_for_package_cell(cell: lgr.CellEntry) -> list[_PkgSpecRequest]:
    reqs: list[_PkgSpecRequest] = []
    app_gens = _cell_applicable_generators(cell)
    mv_lv = lgr.matched_v1(cell.levels)
    mv_cstr = lgr.canonical_string(mv_lv, sample_size=cell.sample_size)
    p11_lv = dict(lgr.P11)
    p11_cstr = lgr.canonical_string(p11_lv, sample_size=cell.sample_size)
    twin_lv = (
        None if cell.levels["G"] == "zero" else lgr.canonicalize({**cell.levels, "G": "zero"})
    )
    twin_cstr = (
        None if twin_lv is None else lgr.canonical_string(twin_lv, sample_size=cell.sample_size)
    )
    an_level = cell.levels["AN"]
    head_label = _head_only_label_for_an(an_level)
    is_cf_head = an_level in ("frz", "rfz")

    for gen in app_gens:
        prim_lv = _primary_control_levels(gen)
        prim_cstr = lgr.canonical_string(prim_lv, sample_size=cell.sample_size)
        for reg in lgr.REGIMES:
            reqs.extend(_requests_for_levels(("cell", cell.canonical_str), cell.levels, gen, reg, cell.sample_size))
            for role, cstr, lv in (
                ("primary_control", prim_cstr, prim_lv),
                ("matched_v1", mv_cstr, mv_lv),
                ("p11", p11_cstr, p11_lv),
            ):
                reqs.extend(_requests_for_levels((role, cstr), lv, gen, reg, cell.sample_size))
            if twin_lv is not None and twin_cstr is not None:
                reqs.extend(_requests_for_levels(("twin", twin_cstr), twin_lv, gen, reg, cell.sample_size))
            reqs.append(
                _PkgSpecRequest(
                    "head_only",
                    head_label,
                    head_label,
                    lgr.FitKey(cell.sample_size, gen, reg, "head", an_level, "-", 0, -1, 0),
                    None,
                    closed_form_head=an_level if is_cf_head else None,
                )
            )
    return reqs


def _pkg_result_to_row(
    req: _PkgSpecRequest,
    owner_digest: tuple[str, str],
    res: CellResult,
    seed: int,
    *,
    heldout_sha256: str = "",
) -> dict[str, str]:
    owner_tier, digest = owner_digest
    is_ok = res.status == _STATUS_OK
    return {
        "role": req.role,
        "cell": req.cell_label,
        "canonical_str": req.canonical_str,
        "generator": req.fit_key.generator,
        "regime": req.fit_key.regime,
        "seed": str(seed),
        "sample_size": str(req.fit_key.sample_size),
        "draw": str(req.fit_key.draw),
        "cut": res.cut,
        "owner_tier": owner_tier,
        "key_digest": digest,
        "fold_sha256": res.fold_sha256,
        "y_test_sha256": res.y_test_sha256,
        "heldout_sha256": heldout_sha256,
        "status": res.status,
        "mse_raw": _fmt_float(res.mse_raw) if is_ok else "",
        "mse_calibrated": _fmt_float(res.mse_calibrated) if is_ok else "",
        "mse_ols_start": _fmt_float(res.mse_ols_start) if is_ok else "",
        "mse_oracle": _fmt_float(res.mse_oracle) if is_ok else "",
        "ratio": _fmt_float(res.ratio) if is_ok else "",
        "ratio_calibrated": _fmt_float(res.ratio_calibrated) if is_ok else "",
        "share": _fmt_float(res.share) if is_ok else "",
        "share_calibrated": _fmt_float(res.share_calibrated) if is_ok else "",
        "error_type": "" if res.error_type is None else res.error_type,
        "epoch_failed": "" if res.epoch_failed is None else str(int(res.epoch_failed)),
    }


def _aggregate_pkg_seed_draws(
    rows: Sequence[Mapping[str, str]],
) -> tuple[str, float | None, float | None]:
    if not rows:
        return "missing", None, None
    if any(r["status"] != _STATUS_OK for r in rows):
        return VERDICT_FAILED_FIT, None, None
    ratios = [float(r["ratio"]) for r in rows]
    shares = [float(r["share"]) for r in rows if r["share"] != ""]
    mean_ratio = _exact_mean(ratios)
    mean_share = _exact_mean(shares) if len(shares) == len(rows) else None
    return _STATUS_OK, mean_ratio, mean_share


def _eval_pkg_share_gate(
    cell_series: Sequence[tuple[str, float | None, float | None]],
    ctrl_series: Sequence[tuple[str, float | None, float | None]],
    *,
    is_lift: bool,
) -> str:
    if any(st == "missing" for st, _, _ in (*cell_series, *ctrl_series)):
        return "incomplete"
    if any(st != _STATUS_OK for st, _, _ in (*cell_series, *ctrl_series)):
        return VERDICT_FAILED_FIT
    deltas = [
        float(cs) - float(ks)
        for (_, _, cs), (_, _, ks) in zip(cell_series, ctrl_series, strict=True)
        if cs is not None and ks is not None
    ]
    if len(deltas) < SEEDS_POSITIVE_MIN:
        return VERDICT_NOT_EVALUABLE
    mean_d = _exact_mean(deltas)
    if is_lift:
        n_pos = sum(1 for d in deltas if d > 0.0)
        return VERDICT_PASS if (mean_d >= LIFT_MIN and n_pos >= SEEDS_POSITIVE_MIN) else VERDICT_FAIL
    return VERDICT_PASS if mean_d >= NO_HARM else VERDICT_FAIL


def _eval_pkg_noise_gate(
    cell_series: Sequence[tuple[str, float | None, float | None]],
    ctrl_series: Sequence[tuple[str, float | None, float | None]],
) -> tuple[str, bool]:
    if any(st == "missing" for st, _, _ in (*cell_series, *ctrl_series)):
        return "incomplete", False
    if any(st != _STATUS_OK for st, _, _ in (*cell_series, *ctrl_series)):
        return VERDICT_FAILED_FIT, False
    c_rat = [float(cast(float, r)) for _, r, _ in cell_series]
    k_rat = [float(cast(float, r)) for _, r, _ in ctrl_series]
    mean_rat = _exact_mean(c_rat)
    mean_diff = _exact_mean([c - k for c, k in zip(c_rat, k_rat, strict=True)])
    n_102 = mean_rat <= NOISE_MAX
    xn = VERDICT_PASS if (mean_rat <= X_NOISE_MAX and mean_diff <= NOISE_PAIRED_TOL) else VERDICT_FAIL
    return xn, n_102


def _combine_pkg_gate(values: Sequence[str]) -> str:
    if not values:
        return VERDICT_NOT_APPLICABLE
    if "incomplete" in values:
        return "incomplete"
    return _combine_verdicts(values)


def _evaluate_package_verdicts(
    cells_meta: Sequence[Mapping[str, object]],
    rows: Sequence[Mapping[str, str]],
    pub_seeds: tuple[int, ...],
    pub_status: str,
    pending_shrunk_cells: Mapping[str, object] | None = None,
) -> dict[str, dict[str, object]]:
    by_key: dict[tuple[str, str, str, str, int, int], list[Mapping[str, str]]] = {}
    for r in rows:
        k = (r["role"], r["cell"], r["generator"], r["regime"], int(r["seed"]), int(r["sample_size"]))
        by_key.setdefault(k, []).append(r)

    is_dev = pub_status in {"DEV_COMPLETE", "FIXTURE_DEV_COMPLETE"}
    is_inc = pub_status.startswith(("INCOMPLETE ", "FIXTURE_INCOMPLETE "))
    pending_map = pending_shrunk_cells or {}
    verdicts: dict[str, dict[str, object]] = {}

    for cspec in cells_meta:
        cstr = str(cspec["canonical_str"])
        bsize = int(cast(int, cspec["sample_size"]))
        app_gens = tuple(str(g) for g in cast(Sequence[str], cspec["applicable_generators"]))
        prim_by_gen = cast(Mapping[str, str], cspec["primary_control_by_gen"])
        if cstr in pending_map:
            verdicts[cstr] = {
                "cell": cstr,
                "status": "exploratory",
                "legacy_candidate": False,
                "criterion_changed_post_result": True,
                "confirmatory": False,
                "verdict_status": "pending",
                "gates": {"X-M": "pending", "X-S": "pending", "X-N": "pending"},
                "per_generator": {
                    g: {"X-M": "pending", "X-S": "pending", "X-N": "pending", "noise_102_pass": False}
                    for g in app_gens
                },
                "exploratory_supported": False,
            }
            continue
        if is_dev or is_inc:
            uv = VERDICT_UNEVALUATED_DEV if is_dev else VERDICT_UNEVALUATED_INCOMPLETE
            verdicts[cstr] = {
                "cell": cstr,
                "status": "exploratory",
                "legacy_candidate": False,
                "criterion_changed_post_result": True,
                "confirmatory": False,
                "verdict_status": "unevaluated_dev" if is_dev else "incomplete",
                "gates": {"X-M": uv, "X-S": uv, "X-N": uv},
                "per_generator": {
                    g: {"X-M": uv, "X-S": uv, "X-N": uv, "noise_102_pass": False} for g in app_gens
                },
                "exploratory_supported": False,
            }
            continue

        mv_cstr = str(cspec["matched_v1_canonical_str"])
        head_c = str(cspec["head_only_cell"])
        twin_c = cast(str | None, cspec["twin_canonical_str"])
        p11_cstr = lgr.canonical_string(dict(lgr.P11), sample_size=bsize)

        def _has_complete_cell_support(gen: str, reg: str, seed: int) -> bool:
            req_roles = [
                ("cell", cstr),
                ("primary_control", prim_by_gen[gen]),
                ("matched_v1", mv_cstr),
                ("p11", p11_cstr),
                ("head_only", head_c),
            ]
            if twin_c is not None and twin_c not in pending_map:
                req_roles.append(("twin", twin_c))
            return all((role, cname, gen, reg, seed, bsize) in by_key for role, cname in req_roles)

        per_gen: dict[str, dict[str, object]] = {}
        xm_list: list[str] = []
        xs_list: list[str] = []
        xn_list: list[str] = []
        for g in app_gens:
            ctrl_cstr = prim_by_gen[g]
            c_mod = [
                _aggregate_pkg_seed_draws(by_key.get(("cell", cstr, g, "moderate", s, bsize), ()))
                if _has_complete_cell_support(g, "moderate", s)
                else ("missing", None, None)
                for s in pub_seeds
            ]
            k_mod = [
                _aggregate_pkg_seed_draws(by_key.get(("primary_control", ctrl_cstr, g, "moderate", s, bsize), ()))
                for s in pub_seeds
            ]
            c_str = [
                _aggregate_pkg_seed_draws(by_key.get(("cell", cstr, g, "strong", s, bsize), ()))
                if _has_complete_cell_support(g, "strong", s)
                else ("missing", None, None)
                for s in pub_seeds
            ]
            k_str = [
                _aggregate_pkg_seed_draws(by_key.get(("primary_control", ctrl_cstr, g, "strong", s, bsize), ()))
                for s in pub_seeds
            ]
            c_noi = [
                _aggregate_pkg_seed_draws(by_key.get(("cell", cstr, g, "noise", s, bsize), ()))
                if _has_complete_cell_support(g, "noise", s)
                else ("missing", None, None)
                for s in pub_seeds
            ]
            k_noi = [
                _aggregate_pkg_seed_draws(by_key.get(("primary_control", ctrl_cstr, g, "noise", s, bsize), ()))
                for s in pub_seeds
            ]
            xm = _eval_pkg_share_gate(c_mod, k_mod, is_lift=True)
            xs = _eval_pkg_share_gate(c_str, k_str, is_lift=False)
            xn, n102 = _eval_pkg_noise_gate(c_noi, k_noi)
            per_gen[g] = {"X-M": xm, "X-S": xs, "X-N": xn, "noise_102_pass": n102}
            xm_list.append(xm)
            xs_list.append(xs)
            xn_list.append(xn)

        gates = {
            "X-M": _combine_pkg_gate(xm_list),
            "X-S": _combine_pkg_gate(xs_list),
            "X-N": _combine_pkg_gate(xn_list),
        }
        any_inc = any(v in {"incomplete", VERDICT_NOT_EVALUABLE} for v in gates.values())
        v_status = "incomplete" if any_inc else "complete"
        supported = v_status == "complete" and all(gates[k] == VERDICT_PASS for k in ("X-M", "X-S", "X-N"))
        verdicts[cstr] = {
            "cell": cstr,
            "status": "exploratory",
            "legacy_candidate": False,
            "criterion_changed_post_result": True,
            "confirmatory": False,
            "verdict_status": v_status,
            "gates": gates,
            "per_generator": per_gen,
            "exploratory_supported": supported,
        }
    return verdicts


class PublishPackageKwargs(TypedDict, total=False):
    seeds: Sequence[int]
    cells: Sequence[lgr.CellEntry] | None
    t1_a3_manifest: Path
    t1_bundle_dir: Path | None
    prior_manifests: Mapping[str, Path] | None
    machine_class: MachineClass | None
    cfg: syn.FitConfig
    n_test: int
    allow_incomplete: bool
    fold_cache: Mapping[FoldCacheKey, lgs.GraphFold] | None
    readings_hook: Callable[[Mapping[str, object]], Mapping[str, object]] | None
    effects_path: Path | None
    include_b_block: bool
    fit_revision_manifest: Path | None
    refit_check_receipt: Path | None


_PUBLISH_PKG_KWARGS = frozenset({
    "seeds",
    "cells",
    "t1_a3_manifest",
    "t1_bundle_dir",
    "prior_manifests",
    "machine_class",
    "cfg",
    "n_test",
    "allow_incomplete",
    "fold_cache",
    "readings_hook",
    "effects_path",
    "include_b_block",
    "fit_revision_manifest",
    "refit_check_receipt",
})


@dataclass
class _PkgCollectedData:
    rows: list[dict[str, str]]
    arrays: dict[str, np.ndarray]
    deps: dict[str, object]
    fold_keys: set[tuple[str, str, int, int]]
    published_seeds: tuple[int, ...]
    skipped_incomplete_seeds: tuple[int, ...]
    pending_shrunk_cells: dict[str, list[str]]


class _MissingInnerCheckpointError(FileNotFoundError):
    """Raised when an xs/xr inner fit checkpoint is missing so publisher marks it pending (never s0)."""

    def __init__(self, cell_label: str, digest: str) -> None:
        super().__init__(f"missing inner checkpoint {digest} for shrunk cell {cell_label}")
        self.cell_label = cell_label
        self.digest = digest


def _record_pkg_dep(
    role: str,
    dep_rec: dict[str, object],
    buckets: dict[str, dict[str, dict[str, object]]],
    cross: tuple[str, str, set[str], dict[str, set[str]]],
) -> None:
    role_bucket = {
        "cell": "own_keys",
        "matched_v1": "control_keys",
        "head_only": "control_keys",
        "primary_control": "comparator_keys",
        "p11": "comparator_keys",
        "twin": "twin_keys",
        "inner": "inner_keys",
    }
    digest = str(dep_rec["key_digest"])
    if role in role_bucket:
        buckets[role_bucket[role]][digest] = dep_rec
    owner, tier, t1_read, prior_read = cross
    if owner == "T1":
        t1_read.add(digest)
    elif owner not in {tier, "closed_form"}:
        prior_read.setdefault(owner, set()).add(digest)


def _compute_closed_form_head_result(
    fold: lgs.GraphFold, seed: int, anchor: str
) -> tuple[CellResult, str]:
    ols_head = syn.build_head(cast(syn.Fold, fold))
    head = syn.build_head(cast(syn.Fold, fold))
    if anchor == "rfz":
        lgm._apply_ridge_anchor(head, fold)
    target_mean = float(np.mean(fold.y_train))
    fte = torch.tensor(fold.f_test, dtype=torch.float32)
    with torch.no_grad():
        ols_pred = (target_mean + ols_head(fte).detach().cpu().numpy()).astype(np.float64)
        pred = (target_mean + head(fte).detach().cpu().numpy()).astype(np.float64)
    pred_oracle = lgs.oracle_predict(fold)
    metrics = _score_metrics(
        _ScoreInputs(fold.kind, fold.y_test, ols_pred, pred_oracle, pred, pred)
    )
    label = _head_only_label_for_an(anchor)
    digest = hashlib.sha256(
        json.dumps(
            [
                "closed_form_head",
                anchor,
                fold.generator,
                fold.kind,
                seed,
                len(fold.y_train),
                len(fold.y_test),
                fold.fold_sha256,
            ],
            separators=(",", ":"),
        ).encode("utf-8")
    ).hexdigest()
    res = CellResult(
        registry="control",
        generator=fold.generator,
        regime=fold.kind,
        seed=seed,
        cell=label,
        cut="full",
        fold_sha256=fold.fold_sha256,
        y_test_sha256=fold.y_test_sha256,
        init_sha=digest,
        trained_sha=digest,
        status=_STATUS_OK,
        y_test=fold.y_test.astype(np.float64),
        pred_ols_start=ols_pred,
        pred_oracle=pred_oracle.astype(np.float64),
        pred_raw=pred,
        pred_calibrated=pred.copy(),
        mse_raw=metrics.mse_raw,
        mse_calibrated=metrics.mse_calibrated,
        mse_ols_start=metrics.mse_ols_start,
        mse_oracle=metrics.mse_oracle,
        ratio=metrics.ratio,
        ratio_calibrated=metrics.ratio_calibrated,
        share=metrics.share,
        share_calibrated=metrics.share_calibrated,
    )
    return res, digest


def _assemble_pkg_shrunk_result(
    fold: lgs.GraphFold,
    base_res: CellResult,
    inner_results: Sequence[CellResult],
    s_level: str,
    cell_label: str,
) -> CellResult:
    if base_res.status != _STATUS_OK:
        return replace(base_res, cell=cell_label)
    for ires in inner_results:
        if ires.status != _STATUS_OK:
            return replace(
                base_res,
                cell=cell_label,
                status=ires.status,
                error_type=ires.error_type or "CrossFitFailed",
                epoch_failed=ires.epoch_failed,
                pred_raw=None,
                pred_calibrated=None,
                mse_raw=None,
                mse_calibrated=None,
                mse_ols_start=None,
                mse_oracle=None,
                ratio=None,
                ratio_calibrated=None,
                share=None,
                share_calibrated=None,
            )
    if (
        base_res.g_train is None
        or base_res.g_test is None
        or base_res.linear_terms is None
        or base_res.linear_terms_train is None
        or base_res.pred_head is None
        or base_res.target_mean is None
        or base_res.target_scale is None
    ):
        raise PublishError(f"base checkpoint for {cell_label} missing required shrinkage intermediates")
    n_train = len(fold.y_train)
    oof_g = np.empty(n_train, dtype=np.float64)
    oof_r = np.empty(n_train, dtype=np.float64)
    oof_s = np.empty(n_train, dtype=np.float64)
    for k, ires in enumerate(inner_results):
        if ires.g_test is None or ires.pred_head is None or ires.target_scale is None:
            raise PublishError(f"inner split {k} missing intermediates for {cell_label}")
        val_mask = (np.arange(n_train) % XFIT_FOLDS) == k
        oof_g[val_mask] = ires.g_test.astype(np.float64)
        oof_r[val_mask] = fold.y_train[val_mask].astype(np.float64) - ires.pred_head.astype(np.float64)
        oof_s[val_mask] = float(ires.target_scale)

    c_max = C_SHRINK_MAX if s_level == "xs" else C_RESCALE_MAX
    c_raw, c_val = _compute_xfit_c(oof_g, oof_r, oof_s, c_max)
    mean_f32 = np.float32(base_res.target_mean)
    scale_f32 = np.float32(base_res.target_scale)
    c_f32 = np.float32(c_val)
    g_test_s = np.zeros_like(base_res.g_test) if c_val == 0.0 else (c_f32 * base_res.g_test).astype(np.float32, copy=False)
    g_train_s = np.zeros_like(base_res.g_train) if c_val == 0.0 else (c_f32 * base_res.g_train).astype(np.float32, copy=False)
    pred_raw = ((mean_f32 + scale_f32 * g_test_s) + base_res.linear_terms).astype(np.float32, copy=False)
    pred_head_tr = (mean_f32 + base_res.linear_terms_train).astype(np.float32, copy=False)
    pred_cal, cal_alpha, cal_slope, cal_intercept = _calibrate_predictions(
        fold, pred_head_tr, base_res.pred_head, g_train_s, g_test_s
    )
    metrics = _score_metrics(
        _ScoreInputs(fold.kind, fold.y_test, base_res.pred_ols_start, base_res.pred_oracle, pred_raw, pred_cal)
    )
    return replace(
        base_res,
        cell=cell_label,
        pred_raw=pred_raw,
        pred_calibrated=pred_cal,
        mse_raw=metrics.mse_raw,
        mse_calibrated=metrics.mse_calibrated,
        mse_ols_start=metrics.mse_ols_start,
        mse_oracle=metrics.mse_oracle,
        ratio=metrics.ratio,
        ratio_calibrated=metrics.ratio_calibrated,
        share=metrics.share,
        share_calibrated=metrics.share_calibrated,
        diag_c=c_val,
        diag_c_raw=c_raw,
        diag_cal_alpha=cal_alpha,
        diag_cal_slope=cal_slope,
        diag_cal_intercept=cal_intercept,
    )


def _resolve_one_pkg_request(
    work_path: Path,
    req: _PkgSpecRequest,
    seed: int,
    ctx: tuple[
        MachineClass,
        str,
        syn.FitConfig,
        int,
        dict[FoldCacheKey, lgs.GraphFold],
        dict[tuple[FoldCacheKey, int, int], lgs.GraphFold],
        Mapping[str, object],
        tuple[str, str, Mapping[str, str]],
    ],
    *,
    fit_pin: lgfp.VerifiedFitPin | None = None,
) -> tuple[CellResult, str, str, list[tuple[str, dict[str, object], str]]]:
    mc, mc_id, cfg, n_test, fold_cache, inner_cache, t1_a3, prov = ctx
    if req.closed_form_head is not None:
        fk_fold: FoldCacheKey = (seed, req.fit_key.generator, req.fit_key.regime, req.fit_key.sample_size, n_test)
        fold = fold_cache.get(fk_fold)
        if fold is None:
            fold = make_fold_for(
                req.fit_key.generator, req.fit_key.regime, seed, n_train=req.fit_key.sample_size, n_test=n_test
            )
            fold_cache[fk_fold] = fold
        res, digest = _compute_closed_form_head_result(fold, seed, req.closed_form_head)
        dep = {
            "fit_key": _fit_key_canonical_str(req.fit_key.base_key()),
            "key_digest": digest,
            "owner_tier": "closed_form",
            "seed": seed,
        }
        return res, digest, "closed_form", [(req.role, dep, "closed_form")]

    eff_unit, cdir = resolve_checkpoint_for_fit_key(
        work_path, req.fit_key, seed, mc,
        levels=req.levels, cfg=cfg, n_test=n_test,
        fold_cache=fold_cache, inner_cache=inner_cache, t1_a3_manifest=t1_a3,
        _provenance=prov, _fit_pin=fit_pin,
    )
    digest = key_digest(eff_unit, mc_id)
    owner = tier_key_owner(req.fit_key)
    res = load_checkpoint_result(cdir)
    dep_records: list[tuple[str, dict[str, object], str]] = [
        (
            req.role,
            {
                "fit_key": _fit_key_canonical_str(req.fit_key.base_key()),
                "key_digest": digest,
                "owner_tier": owner,
                "seed": seed,
            },
            owner,
        )
    ]
    if req.inner_fit_keys:
        if len(req.inner_fit_keys) != XFIT_FOLDS:
            raise PublishError(
                f"expected {XFIT_FOLDS} inner fit keys for {req.cell_label}, got {len(req.inner_fit_keys)}"
            )
        inner_res: list[CellResult] = []
        for ifk in req.inner_fit_keys:
            iu_pre = _bind_unit(work_unit_for_fit_key(ifk, seed, levels=req.levels), cfg, n_test)
            idigest_pre = key_digest(iu_pre, mc_id)
            try:
                iu, idir = resolve_checkpoint_for_fit_key(
                    work_path, ifk, seed, mc,
                    levels=req.levels, cfg=cfg, n_test=n_test,
                    fold_cache=fold_cache, inner_cache=inner_cache, t1_a3_manifest=t1_a3,
                    _provenance=prov, _fit_pin=fit_pin,
                )
            except FileNotFoundError as exc:
                raise _MissingInnerCheckpointError(req.cell_label, idigest_pre) from exc
            idigest = key_digest(iu, mc_id)
            iowner = tier_key_owner(ifk)
            inner_res.append(load_checkpoint_result(idir))
            dep_records.append(
                (
                    "inner",
                    {
                        "fit_key": _fit_key_canonical_str(ifk.base_key()),
                        "key_digest": idigest,
                        "owner_tier": iowner,
                        "seed": seed,
                    },
                    iowner,
                )
            )
        fk_fold = (seed, req.fit_key.generator, req.fit_key.regime, req.fit_key.sample_size, n_test)
        fold = fold_cache[fk_fold]
        res = _assemble_pkg_shrunk_result(fold, res, inner_res, req.s_level, req.cell_label)
        base_digest = digest
        inner_digests = [str(d["key_digest"]) for r, d, _ in dep_records if r == "inner"]
        digest = hashlib.sha256(
            json.dumps(
                ["shrunk_derived", req.s_level, base_digest, inner_digests],
                separators=(",", ":"),
            ).encode("utf-8")
        ).hexdigest()
        dep_records.append(
            (
                req.role,
                {
                    "fit_key": _fit_key_canonical_str(req.fit_key.base_key()),
                    "key_digest": digest,
                    "base_key_digest": base_digest,
                    "owner_tier": owner,
                    "seed": seed,
                    "s_level": req.s_level,
                    "inner_key_digests": inner_digests,
                },
                owner,
            )
        )
    return res, digest, owner, dep_records


def _request_uses_pkgh(req: _PkgSpecRequest) -> bool:
    if req.closed_form_head is not None:
        return False
    if tier_key_owner(req.fit_key) in {"PkgH", "PkgH-B"}:
        return True
    return any(tier_key_owner(ifk) in {"PkgH", "PkgH-B"} for ifk in req.inner_fit_keys)


def _collect_one_pkg_seed(
    work_path: Path,
    requests: Sequence[_PkgSpecRequest],
    seed: int,
    req_ctx: tuple[
        MachineClass,
        str,
        syn.FitConfig,
        int,
        dict[FoldCacheKey, lgs.GraphFold],
        dict[tuple[FoldCacheKey, int, int], lgs.GraphFold],
        Mapping[str, object],
        tuple[str, str, dict[str, str]],
    ],
    pending_shrunk: dict[str, set[str]],
    *,
    pkgh_sealed_seeds: frozenset[int] | None = None,
    fit_pin: lgfp.VerifiedFitPin | None = None,
) -> tuple[
    list[dict[str, str]],
    dict[str, np.ndarray],
    set[tuple[str, str, int, int]],
    list[tuple[str, dict[str, object], str]],
]:
    _, _, _, n_test, fold_cache, _, _, _ = req_ctx
    seed_rows: list[dict[str, str]] = []
    seed_arrays: dict[str, np.ndarray] = {}
    seed_fks: set[tuple[str, str, int, int]] = set()
    seed_deps: list[tuple[str, dict[str, object], str]] = []
    seen_seed: set[tuple[str, str, str, str, int, int, int, str]] = set()
    for req in requests:
        rkey = (
            req.role, req.cell_label, req.fit_key.generator, req.fit_key.regime,
            seed, req.fit_key.sample_size, req.fit_key.draw, req.fit_key.edge_token,
        )
        if rkey in seen_seed:
            continue
        seen_seed.add(rkey)
        if (
            pkgh_sealed_seeds is not None
            and seed not in pkgh_sealed_seeds
            and _request_uses_pkgh(req)
        ):
            # Never load unsealed PkgH/PkgH-B checkpoints (whether absent or restored on disk).
            continue
        try:
            res, digest, owner, dep_recs = _resolve_one_pkg_request(
                work_path, req, seed, req_ctx, fit_pin=fit_pin
            )
        except _MissingInnerCheckpointError as miss:
            # A4 rev 4 4.2: missing xs/xr inner checkpoint -> pending, never fall back to s0.
            pending_shrunk.setdefault(miss.cell_label, set()).add(miss.digest)
            continue
        fk_fold: FoldCacheKey = (
            seed, req.fit_key.generator, req.fit_key.regime, req.fit_key.sample_size, n_test
        )
        fold = fold_cache.get(fk_fold)
        if fold is None:
            fold = make_fold_for(
                req.fit_key.generator,
                req.fit_key.regime,
                seed,
                n_train=req.fit_key.sample_size,
                n_test=n_test,
            )
            fold_cache[fk_fold] = fold
        import lg_readings as lgread

        row = _pkg_result_to_row(
            req,
            (owner, digest),
            res,
            seed,
            heldout_sha256=lgread.heldout_digest(fold.x_test, fold.y_test),
        )
        seed_rows.append(row)
        seed_fks.add((req.fit_key.generator, req.fit_key.regime, seed, req.fit_key.sample_size))
        if req.closed_form_head is not None:
            fpref = f"fold_head__{req.fit_key.generator}__{req.fit_key.regime}__seed{seed}__b{req.fit_key.sample_size}"
            seed_arrays[f"{fpref}__f_train"] = np.asarray(fold.f_train, dtype=np.float32)
            seed_arrays[f"{fpref}__y_train"] = np.asarray(fold.y_train, dtype=np.float32)
            seed_arrays[f"{fpref}__f_test"] = np.asarray(fold.f_test, dtype=np.float32)
        for aname in (_PUBLISHED_OK_ARRAYS if res.status == _STATUS_OK else _PUBLISHED_FAILED_ARRAYS):
            val = getattr(res, aname)
            if val is None:
                raise PublishError(f"missing array {aname} in checkpoint {digest}")
            seed_arrays[_pkg_array_key(row, aname)] = np.asarray(val)
        seed_deps.extend(dep_recs)
    return seed_rows, seed_arrays, seed_fks, seed_deps


def _resolve_pkg_seed_data(
    work_path: Path,
    requests: Sequence[_PkgSpecRequest],
    pub_seeds: tuple[int, ...],
    ctx: tuple[
        MachineClass,
        syn.FitConfig,
        int,
        dict[FoldCacheKey, lgs.GraphFold],
        dict[tuple[FoldCacheKey, int, int], lgs.GraphFold],
        Mapping[str, object],
        str,
    ],
    *,
    allow_incomplete: bool = False,
    pkgh_sealed_seeds: frozenset[int] | None = None,
    fit_pin: lgfp.VerifiedFitPin | None = None,
) -> _PkgCollectedData:
    mc, cfg, n_test, fold_cache, inner_cache, t1_a3, tier = ctx
    mc_id = machine_class_id(mc)
    reg_sha = lgm.registry_sha256(lgm.REGISTRY)
    app_sha = applicability_sha256(build_applicability(lgm.REGISTRY))
    prov = (reg_sha, _a4_registry_sha256(reg_sha, app_sha), script_source_hashes())
    req_ctx = (mc, mc_id, cfg, n_test, fold_cache, inner_cache, t1_a3, prov)

    rows: list[dict[str, str]] = []
    arrays: dict[str, np.ndarray] = {}
    fold_keys: set[tuple[str, str, int, int]] = set()
    buckets: dict[str, dict[str, dict[str, object]]] = {
        "own_keys": {},
        "control_keys": {},
        "comparator_keys": {},
        "twin_keys": {},
        "inner_keys": {},
    }
    t1_read: set[str] = set()
    prior_read: dict[str, set[str]] = {}
    kept_seeds: list[int] = []
    skipped_seeds: list[int] = []
    pending_shrunk: dict[str, set[str]] = {}

    for seed in pub_seeds:
        try:
            seed_rows, seed_arrays, seed_fks, seed_deps = _collect_one_pkg_seed(
                work_path,
                requests,
                seed,
                req_ctx,
                pending_shrunk,
                pkgh_sealed_seeds=pkgh_sealed_seeds,
                fit_pin=fit_pin,
            )
        except FileNotFoundError:
            if not allow_incomplete:
                raise
            skipped_seeds.append(seed)
            continue
        kept_seeds.append(seed)
        rows.extend(seed_rows)
        arrays.update(seed_arrays)
        fold_keys.update(seed_fks)
        for dep_role, dep_rec, dep_owner in seed_deps:
            _record_pkg_dep(dep_role, dep_rec, buckets, (dep_owner, tier, t1_read, prior_read))

    deps: dict[str, object] = {
        **{k: [v[d] for d in sorted(v)] for k, v in buckets.items()},
        "t1_keys_read": sorted(t1_read),
        "prior_tier_keys_read": {pt: sorted(ks) for pt, ks in sorted(prior_read.items())},
    }
    return _PkgCollectedData(
        rows,
        arrays,
        deps,
        fold_keys,
        tuple(kept_seeds),
        tuple(skipped_seeds),
        {k: sorted(v) for k, v in sorted(pending_shrunk.items())},
    )


def _collect_pkg_fold_rows(
    fold_keys: set[tuple[str, str, int, int]],
    fold_cache: Mapping[FoldCacheKey, lgs.GraphFold],
    n_test: int,
) -> list[dict[str, str]]:
    import lg_readings as lgread

    gen_ord = {g: i for i, g in enumerate(lgr.A3_GENERATORS)}
    reg_ord = {r: i for i, r in enumerate(_REGIMES)}
    ordered_keys = sorted(fold_keys, key=lambda x: (x[3], x[2], gen_ord[x[0]], reg_ord[x[1]]))
    out: list[dict[str, str]] = []
    for gen, reg, seed, n_train in ordered_keys:
        fold = fold_cache.get((seed, gen, reg, n_train, n_test))
        if fold is None:
            fold = make_fold_for(gen, reg, seed, n_train=n_train, n_test=n_test)
        out.append(
            {
                "n_train": str(n_train),
                "heldout_sha256": lgread.heldout_digest(fold.x_test, fold.y_test),
                **fold_metadata_row(fold, seed),
            }
        )
    return out


def _build_effect_outcome_maps(
    rows: Sequence[Mapping[str, str]],
    arrays: Mapping[str, np.ndarray],
) -> tuple[
    list[object],
    set[tuple[str, int]],
    dict[tuple[str, str, int, int], np.ndarray],
    dict[tuple[str, str, str, int, int], np.ndarray],
    dict[tuple[str, str, str, int, int, int], np.ndarray],
]:
    import lg_readings as lgread

    grouped: dict[tuple[str, str, str, int, int], list[Mapping[str, str]]] = {}
    y_by_fold: dict[tuple[str, str, int, int], np.ndarray] = {}
    seen_row_keys: set[tuple[str, str, str, int, int, int, str]] = set()
    for r in rows:
        if r["role"] not in {"cell", "primary_control", "matched_v1", "p11", "twin"}:
            continue
        bsize, seed, draw = int(r["sample_size"]), int(r["seed"]), int(r["draw"])
        base_cstr = r["canonical_str"].split("@", 1)[0]
        rkey = (base_cstr, r["generator"], r["regime"], seed, bsize, draw, r["key_digest"])
        if rkey in seen_row_keys:
            continue
        seen_row_keys.add(rkey)
        gk = (base_cstr, r["generator"], r["regime"], seed, bsize)
        grouped.setdefault(gk, []).append(r)
        fk = (r["generator"], r["regime"], seed, bsize)
        if fk not in y_by_fold:
            y_by_fold[fk] = np.asarray(arrays[_pkg_array_key(r, "y_test")], dtype=np.float64)

    outcomes: list[object] = []
    present: set[tuple[str, int]] = set()
    pred_map: dict[tuple[str, str, str, int, int], np.ndarray] = {}
    pred_by_draw: dict[tuple[str, str, str, int, int, int], np.ndarray] = {}
    for (cstr, gen, reg, seed, bsize), drows in sorted(grouped.items()):
        present.add((cstr, bsize))
        n_obs = len(drows)
        ok_preds: list[np.ndarray] = []
        for r in sorted(drows, key=lambda item: int(item["draw"])):
            draw = int(r["draw"])
            h_sha = r.get("heldout_sha256", "")
            if not h_sha:
                raise PublishError(f"row for {cstr} seed {seed} missing heldout_sha256")
            is_ok = r["status"] == _STATUS_OK
            if is_ok:
                arr = np.asarray(arrays[_pkg_array_key(r, "pred_raw")], dtype=np.float64)
                pred_by_draw[(cstr, gen, reg, seed, bsize, draw)] = arr
                ok_preds.append(arr)
            outcomes.append(
                lgread.SeedOutcome(
                    cell=cstr,
                    generator=gen,
                    regime=reg,
                    seed=seed,
                    fold_sha256=r["fold_sha256"],
                    status=_STATUS_OK if is_ok else VERDICT_FAILED_FIT,
                    mse=float(r["mse_raw"]) if is_ok else None,
                    ratio=float(r["ratio"]) if is_ok else None,
                    share=float(r["share"]) if (is_ok and r["share"] != "") else None,
                    heldout_sha256=h_sha,
                    sample_size=bsize,
                    draw=draw,
                    n_draws_observed=n_obs,
                )
            )
        if len(ok_preds) == n_obs:
            pred_map[(cstr, gen, reg, seed, bsize)] = (
                ok_preds[0] if n_obs == 1 else np.mean(ok_preds, axis=0)
            )
    return outcomes, present, y_by_fold, pred_map, pred_by_draw


def _serialize_joint_criteria(decisions: Sequence[object]) -> list[dict[str, object]]:
    import lg_readings as lgread

    out: list[dict[str, object]] = []
    for item in decisions:
        dec = cast(lgread.JointCriterionDecision, item)
        out.append(
            {
                "criterion_id": dec.spec.criterion_id,
                "family": dec.spec.family,
                "arch": dec.spec.arch,
                "generator": dec.spec.generator,
                "variant": dec.spec.variant,
                "changed_settings": list(dec.spec.changed_settings),
                "scorer_specific": bool(dec.spec.scorer_specific),
                "stage": dec.stage,
                "supported": bool(dec.supported),
                "satisfied_effects": list(dec.satisfied_effect_ids),
                "missing_effects": list(dec.missing_effect_ids),
            }
        )
    return out


def _effect_depends_on_pkgh(eff: object) -> bool:
    """True iff any FitKey in endpoint A or B's complete support is owned by PkgH or PkgH-B."""
    import lg_readings as lgread

    spec = cast(lgread.EffectSpec, eff)
    for cstr, bsize in (
        (spec.cell_a_canonical, spec.cell_a_sample_size),
        (spec.cell_b_canonical, spec.cell_b_sample_size),
    ):
        lv = lgread._levels_from_canonical(cstr)
        support_levels = [
            lv,
            _primary_control_levels(spec.generator),
            lgr.matched_v1(lv),
            dict(lgr.P11),
        ]
        if lv["G"] != "zero":
            support_levels.append(lgr.canonicalize({**lv, "G": "zero"}))
        for slv in support_levels:
            pair = lgr.cell_fit_keys(slv, spec.generator, spec.regime, sample_size=bsize)
            if pair is not None:
                for fk in (*pair[0], *pair[1]):
                    if tier_key_owner(fk) in {"PkgH", "PkgH-B"}:
                        return True
        an_level = lv["AN"]
        if an_level not in ("frz", "rfz"):
            hk = lgr.FitKey(bsize, spec.generator, spec.regime, "head", an_level, "-", 0, -1, 0)
            if tier_key_owner(hk) in {"PkgH", "PkgH-B"}:
                return True
    return False


def _eval_effects_with_pkgh_mask(
    applicable: Sequence[object],
    outcomes: Sequence[object],
    y_by_fold: Mapping[tuple[str, str, int, int], np.ndarray],
    pred_map: Mapping[tuple[str, str, str, int, int], np.ndarray],
    pred_by_draw: Mapping[tuple[str, str, str, int, int, int], np.ndarray],
    pkgh_sealed_seeds: frozenset[int] | None,
) -> tuple[object, ...]:
    import lg_readings as lgread

    if not applicable:
        return ()
    if pkgh_sealed_seeds is None:
        return lgread.evaluate_frozen_effects(
            cast(Sequence[lgread.EffectSpec], applicable),
            cast(Sequence[lgread.SeedOutcome], outcomes),
            y_test_by_fold=y_by_fold,
            pred_by_outcome=pred_map,
            pred_by_draw=pred_by_draw,
        )
    dep_effs = [e for e in applicable if _effect_depends_on_pkgh(e)]
    indep_effs = [e for e in applicable if not _effect_depends_on_pkgh(e)]
    by_id: dict[str, lgread.EffectResult] = {}
    if indep_effs:
        for res in lgread.evaluate_frozen_effects(
            cast(Sequence[lgread.EffectSpec], indep_effs),
            cast(Sequence[lgread.SeedOutcome], outcomes),
            y_test_by_fold=y_by_fold,
            pred_by_outcome=pred_map,
            pred_by_draw=pred_by_draw,
        ):
            by_id[res.spec.effect_id] = res
    if dep_effs:
        masked_outcomes = [
            o for o in cast(Sequence[lgread.SeedOutcome], outcomes) if o.seed in pkgh_sealed_seeds
        ]
        for res in lgread.evaluate_frozen_effects(
            cast(Sequence[lgread.EffectSpec], dep_effs),
            masked_outcomes,
            y_test_by_fold=y_by_fold,
            pred_by_outcome=pred_map,
            pred_by_draw=pred_by_draw,
        ):
            by_id[res.spec.effect_id] = res
    return tuple(by_id[cast(lgread.EffectSpec, e).effect_id] for e in applicable)


def _evaluate_pkg_frozen_effects(
    tier: str,
    rows: Sequence[Mapping[str, str]],
    arrays: Mapping[str, np.ndarray],
    pub_seeds: tuple[int, ...],
    *,
    full_and_verdicts: tuple[bool, Mapping[str, Mapping[str, object]] | None] = (False, None),
    pkgh_sealed_seeds: frozenset[int] | None = None,
) -> tuple[bytes, str, dict[str, object]]:
    import lg_readings as lgread

    is_full_pkg, verdicts = full_and_verdicts

    all_effects = lgread.build_a4_effect_list()
    eff_bytes = lgread.effects_json_bytes(all_effects)
    eff_sha = lgread.effects_sha256(all_effects)
    pkg_effects = [e for e in all_effects if e.package == tier]
    outcomes, present, y_by_fold, pred_map, pred_by_draw = _build_effect_outcome_maps(rows, arrays)
    applicable = [
        e
        for e in pkg_effects
        if (e.cell_a_canonical, e.cell_a_sample_size) in present
        and (e.cell_b_canonical, e.cell_b_sample_size) in present
    ]
    if is_full_pkg and len(applicable) != len(pkg_effects):
        missing = next(
            e.effect_id
            for e in pkg_effects
            if (e.cell_a_canonical, e.cell_a_sample_size) not in present
            or (e.cell_b_canonical, e.cell_b_sample_size) not in present
        )
        raise PublishError(f"full {tier} bundle missing endpoint(s) for frozen effect {missing!r}")
    eff_mask = (
        pkgh_sealed_seeds
        if (tier == "PkgJ" and pkgh_sealed_seeds is not None and not set(pub_seeds).issubset(pkgh_sealed_seeds))
        else None
    )
    evals = cast(
        tuple[lgread.EffectResult, ...],
        _eval_effects_with_pkgh_mask(
            applicable, outcomes, y_by_fold, pred_map, pred_by_draw, eff_mask
        ),
    )
    disc_leads: tuple[lgread.LeadSpec, ...] = ()
    if verdicts is not None and pub_seeds == lgs.CONFIRM_SEEDS:
        rd_verdicts = _bundle_verdicts_to_readings({"published_seeds": pub_seeds, "verdicts": verdicts})
        disc_leads = lgread.select_discovery_leads(
            cast(Mapping[str, lgread.ExploratoryCellVerdict], rd_verdicts),
            effect_results=evals,
        )
    jc_decisions = lgread.evaluate_joint_criteria_discovery(disc_leads)
    summary: dict[str, object] = {
        "package": tier,
        "n_frozen_effects": len(all_effects),
        "n_package_effects": len(pkg_effects),
        "n_evaluated": len(evals),
        "evaluated": {
            ev.spec.effect_id: {
                "family": ev.spec.family,
                "status": ev.summary.status,
                "mean": ev.summary.mean,
                "sd": ev.summary.sd,
                "se": ev.summary.se,
                "ci_low": ev.summary.ci_low,
                "ci_high": ev.summary.ci_high,
                "n_positive": ev.summary.n_positive,
                "n_failed_seeds": ev.n_failed_seeds,
                "seeds_observed": list(ev.seeds_observed),
                "tie_status": ev.tie_status,
                "tie_readings": [asdict(tr) for tr in ev.tie_readings],
                "pairing": ev.pairing_label,
                "n_seeds": ev.summary.k,
            }
            for ev in evals
        },
        "joint_criteria": _serialize_joint_criteria(jc_decisions),
    }
    return eff_bytes, eff_sha, summary


def _assert_one_local_pkgh_row(
    r: Mapping[str, str],
    sr: Mapping[str, str] | None,
    collected_arrays: Mapping[str, np.ndarray],
    sealed_arrays: Mapping[str, np.ndarray],
) -> None:
    if sr is None:
        raise PublishError(f"PkgJ reads PkgH key {r['key_digest']} absent from cited PkgH bundle")
    if r["status"] != sr["status"]:
        raise PublishError(
            f"PkgJ live checkpoint {r['key_digest']} status {r['status']!r} != sealed PkgH {sr['status']!r}"
        )
    if r["status"] == _STATUS_OK:
        local_pred = collected_arrays[_pkg_array_key(r, "pred_raw")]
        sealed_pred = sealed_arrays.get(_pkg_array_key(sr, "pred_raw"))
        if sealed_pred is None or not np.array_equal(local_pred, sealed_pred):
            raise PublishError(
                f"PkgJ live checkpoint {r['key_digest']} pred_raw disagrees with sealed PkgH bundle"
            )


def _verify_local_pkgh_rows_match_sealed(
    collected: _PkgCollectedData, pkgh_bundle: _AuthenticatedPriorBundle
) -> list[dict[str, str]]:
    sealed_seed_set = set(pkgh_bundle.published_seeds)
    sealed_by_key = {
        (sr["generator"], sr["regime"], sr["seed"], sr["sample_size"], sr["draw"], sr["key_digest"]): sr
        for sr in pkgh_bundle.rows
    }
    eval_local_rows: list[dict[str, str]] = []
    unsealed_digests: set[str] = set()
    for r in collected.rows:
        if r["owner_tier"] not in {"PkgH", "PkgH-B"}:
            eval_local_rows.append(r)
            continue
        if int(r["seed"]) not in sealed_seed_set:
            unsealed_digests.add(r["key_digest"])
            continue
        sk = (r["generator"], r["regime"], r["seed"], r["sample_size"], r["draw"], r["key_digest"])
        _assert_one_local_pkgh_row(r, sealed_by_key.get(sk), collected.arrays, pkgh_bundle.arrays)
        eval_local_rows.append(r)
    if unsealed_digests:
        prior_map = cast(dict[str, list[str]], collected.deps["prior_tier_keys_read"])
        for pt in ("PkgH", "PkgH-B"):
            if pt in prior_map:
                prior_map[pt] = [d for d in prior_map[pt] if d not in unsealed_digests]
    return eval_local_rows


def _copy_sealed_row_arrays(
    row: Mapping[str, str],
    src_arrays: Mapping[str, np.ndarray],
    dst_arrays: dict[str, np.ndarray],
) -> None:
    needed = _PUBLISHED_OK_ARRAYS if row["status"] == _STATUS_OK else _PUBLISHED_FAILED_ARRAYS
    for aname in needed:
        akey = _pkg_array_key(row, aname)
        if akey not in src_arrays:
            raise PublishError(f"sealed PkgH bundle missing array {akey} for key {row['key_digest']}")
        dst_arrays[akey] = np.asarray(src_arrays[akey])


def _pkgj_effect_endpoint_specs() -> tuple[set[tuple[str, int]], dict[str, dict[int, str]]]:
    import lg_readings as lgread

    endpoints: set[tuple[str, int]] = set()
    size_pairs: dict[str, dict[int, str]] = {}
    for eff in lgread.build_a4_effect_list():
        if eff.package != "PkgJ":
            continue
        endpoints.add((eff.cell_a_canonical, eff.cell_a_sample_size))
        endpoints.add((eff.cell_b_canonical, eff.cell_b_sample_size))
        if eff.family == "size":
            size_pairs.setdefault(eff.cell_b_canonical, {})[eff.cell_a_sample_size] = eff.cell_a_canonical
    return endpoints, size_pairs


def _summarize_pkgj_size_effects(
    size_pairs: Mapping[str, Mapping[int, str]],
    b_rows_by_cell_size: Mapping[tuple[str, int], Sequence[Mapping[str, str]]],
    missing_pre_seal: Sequence[int],
) -> dict[str, dict[str, object]]:
    size_effects: dict[str, dict[str, object]] = {}
    for base_cstr, size_map in sorted(size_pairs.items()):
        by_size: dict[str, dict[str, object]] = {}
        for bsize, b_cstr in sorted(size_map.items()):
            matched = b_rows_by_cell_size.get((b_cstr, bsize), ())
            if not matched:
                continue
            by_size[str(bsize)] = {
                "b_cell": b_cstr,
                "status": "ok" if not missing_pre_seal else "pending",
                "sealed_seeds": sorted({int(r["seed"]) for r in matched}),
                "missing_pre_seal_seeds": list(missing_pre_seal),
                "resolved_key_digests": sorted({r["key_digest"] for r in matched}),
            }
        if by_size:
            all_ok = all(rec["status"] == "ok" for rec in by_size.values())
            size_effects[base_cstr] = {
                "base_cell": base_cstr,
                "status": "ok" if all_ok else "pending",
                "by_sample_size": by_size,
            }
    return size_effects


def _merge_prior_tier_digests(
    deps: Mapping[str, object], b109_digests: set[str], bblock_digests: set[str]
) -> None:
    prior_map = cast(dict[str, list[str]], deps["prior_tier_keys_read"])
    if b109_digests:
        prior_map["PkgH"] = sorted(set(prior_map.get("PkgH", ())) | b109_digests)
    if bblock_digests:
        prior_map["PkgH-B"] = sorted(set(prior_map.get("PkgH-B", ())) | bblock_digests)


@functools.lru_cache(maxsize=1)
def _pkgj_effect_dependency_targets() -> frozenset[tuple[str, int]]:
    """Return every ``(canonical_or_head_label, sample_size)`` in the complete support of PkgJ effects."""
    import lg_readings as lgread

    endpoints, _ = _pkgj_effect_endpoint_specs()
    targets: set[tuple[str, int]] = set()
    for ep_cstr, ep_bsize in endpoints:
        targets.add((ep_cstr, ep_bsize))
        lv = lgread._levels_from_canonical(ep_cstr)
        targets.add((lgr.canonical_string(lgr.matched_v1(lv)), ep_bsize))
        targets.add((lgr.canonical_string(dict(lgr.P11)), ep_bsize))
        for gen in lgr.A3_GENERATORS:
            targets.add((lgr.canonical_string(_primary_control_levels(gen)), ep_bsize))
        if lv["G"] != "zero":
            targets.add((lgr.canonical_string(lgr.canonicalize({**lv, "G": "zero"})), ep_bsize))
        targets.add((_head_only_label_for_an(lv["AN"]), ep_bsize))
    return frozenset(targets)


def _collect_pkgj_sealed_pkgh_refs(
    pkgh_bundle: _AuthenticatedPriorBundle,
    collected: _PkgCollectedData,
    pub_seeds: tuple[int, ...],
) -> tuple[list[dict[str, str]], list[dict[str, str]], dict[str, np.ndarray], dict[str, dict[str, object]]]:
    eval_local_rows = _verify_local_pkgh_rows_match_sealed(collected, pkgh_bundle)
    endpoints, size_pairs = _pkgj_effect_endpoint_specs()
    dep_targets = _pkgj_effect_dependency_targets()
    allowed_seeds = set(pub_seeds) & set(pkgh_bundle.published_seeds)
    ref_rows: list[dict[str, str]] = []
    ref_arrays: dict[str, np.ndarray] = {}
    b109_digests: set[str] = set()
    bblock_digests: set[str] = set()
    seen_ref: set[tuple[str, str, str, str, str, str, str]] = set()
    b_rows_by_cell_size: dict[tuple[str, int], list[dict[str, str]]] = {}

    for sr in pkgh_bundle.rows:
        if int(sr["seed"]) not in allowed_seeds:
            continue
        bsize = int(sr["sample_size"])
        cstr = sr["canonical_str"].split("@", 1)[0]
        is_bblock = bsize > syn.B
        is_ref_ep = (cstr, bsize) in endpoints
        is_ref_dep = (cstr, bsize) in dep_targets or (
            sr["role"] == "head_only" and (sr["cell"], bsize) in dep_targets
        )
        rk = (sr["role"], sr["cell"], sr["generator"], sr["regime"], sr["seed"], sr["sample_size"], sr["key_digest"])
        if not (is_bblock or is_ref_dep) or rk in seen_ref:
            continue
        seen_ref.add(rk)
        if is_bblock:
            if sr["owner_tier"] != "closed_form":
                bblock_digests.add(sr["key_digest"])
            if sr["role"] == "cell":
                b_rows_by_cell_size.setdefault((cstr, bsize), []).append(sr)
        elif sr["owner_tier"] == "PkgH":
            b109_digests.add(sr["key_digest"])
        if sr["role"] in {"cell", "primary_control", "matched_v1", "p11", "twin"} and is_ref_ep:
            ref_rows.append(dict(sr))
            _copy_sealed_row_arrays(sr, pkgh_bundle.arrays, ref_arrays)

    _merge_prior_tier_digests(collected.deps, b109_digests, bblock_digests)
    missing_pre_seal = sorted(s for s in pub_seeds if s not in set(pkgh_bundle.published_seeds))
    size_effects = _summarize_pkgj_size_effects(size_pairs, b_rows_by_cell_size, missing_pre_seal)
    return eval_local_rows, ref_rows, ref_arrays, size_effects


def _verify_prior_reads_authenticated(
    tier: str,
    deps: Mapping[str, object],
    prior_bundles: Mapping[str, _AuthenticatedPriorBundle],
) -> None:
    if tier != "PkgJ":
        return
    prior_map = cast(Mapping[str, Sequence[str]], deps.get("prior_tier_keys_read", {}))
    pkgh_auth = prior_bundles["PkgH"].authenticated_digests if "PkgH" in prior_bundles else frozenset()
    pkghb_auth = pkgh_auth | (
        prior_bundles["PkgH-B"].authenticated_digests if "PkgH-B" in prior_bundles else frozenset()
    )
    missing_h = sorted(set(prior_map.get("PkgH", ())) - pkgh_auth)
    if missing_h:
        raise PublishError(
            f"PkgJ reads {len(missing_h)} PkgH key(s) absent from cited PkgH bundle: {missing_h[0]}"
        )
    missing_b = sorted(set(prior_map.get("PkgH-B", ())) - pkghb_auth)
    if missing_b:
        raise PublishError(
            f"PkgJ reads {len(missing_b)} B-block key(s) absent from cited PkgH/PkgH-B bundle: {missing_b[0]}"
        )


def _resolve_pkg_pub_status(
    pub_seeds: tuple[int, ...],
    expected_seeds: tuple[int, ...],
    *,
    is_full_pkg: bool,
    allow_incomplete: bool,
) -> tuple[str, str]:
    if len(pub_seeds) < 2:
        raise PublishError(
            f"insufficient complete seed blocks ({len(pub_seeds)}/{len(expected_seeds)}, need k >= 2)"
        )
    if pub_seeds == lgs.DEV_SEEDS and expected_seeds == lgs.DEV_SEEDS:
        return ("DEV_COMPLETE" if is_full_pkg else "FIXTURE_DEV_COMPLETE"), (
            "COMPLETE" if is_full_pkg else "FIXTURE_COMPLETE"
        )
    if pub_seeds == lgs.CONFIRM_SEEDS and expected_seeds == lgs.CONFIRM_SEEDS:
        return ("COMPLETE" if is_full_pkg else "FIXTURE_COMPLETE"), (
            "COMPLETE" if is_full_pkg else "FIXTURE_COMPLETE"
        )
    if (
        not is_full_pkg
        and pub_seeds == expected_seeds
        and set(expected_seeds).issubset(set(lgs.CONFIRM_SEEDS))
    ):
        return "FIXTURE_COMPLETE", "FIXTURE_COMPLETE"
    if (
        allow_incomplete
        and 2 <= len(pub_seeds) < len(expected_seeds)
        and set(expected_seeds).issubset(set(lgs.CONFIRM_SEEDS))
    ):
        prefix = "INCOMPLETE" if is_full_pkg else "FIXTURE_INCOMPLETE"
        return f"{prefix} {len(pub_seeds)}/{len(expected_seeds)}", "INCOMPLETE"
    raise PublishError(f"unsupported package seed set {pub_seeds} (expected {expected_seeds})")


def _stage_and_commit_pkg_bundle(
    out_path: Path,
    tier: str,
    collected: _PkgCollectedData,
    fold_rows: Sequence[dict[str, str]],
    meta_bundle: tuple[dict[str, object], Mapping[str, dict[str, object]], str, str, bytes],
) -> dict[str, object]:
    manifest_base, verdicts, pub_status, marker_name, effects_bytes = meta_bundle
    out_path.parent.mkdir(parents=True, exist_ok=True)
    stage_dir = out_path.parent / f".tmp-pkg-{tier}-{out_path.name}-{os.getpid()}-{uuid.uuid4().hex[:8]}"
    stage_dir.mkdir(parents=True, exist_ok=False)
    try:
        _write_csv_file(stage_dir / "folds.csv", _PACKAGE_FOLD_COLS, fold_rows)
        _write_csv_file(stage_dir / "rows.csv", _PACKAGE_ROW_COLS, collected.rows)
        (stage_dir / "arrays.npz").write_bytes(_arrays_to_npz_bytes(collected.arrays))
        (stage_dir / "verdicts.json").write_text(
            json.dumps(verdicts, sort_keys=True, indent=2) + "\n", encoding="utf-8"
        )
        (stage_dir / "effects.json").write_bytes(effects_bytes)
        hashed_names = ["rows.csv", "folds.csv", "arrays.npz", "verdicts.json", "effects.json"]
        if "readings_summary" in manifest_base:
            (stage_dir / "readings.json").write_text(
                json.dumps(manifest_base["readings_summary"], sort_keys=True, indent=2) + "\n",
                encoding="utf-8",
            )
            hashed_names.append("readings.json")
        file_hashes = {
            fname: hashlib.sha256((stage_dir / fname).read_bytes()).hexdigest()
            for fname in hashed_names
        }
        manifest = {**manifest_base, "file_sha256": file_hashes, "verdicts": verdicts}
        (stage_dir / "manifest.json").write_text(
            json.dumps(manifest, sort_keys=True, indent=2) + "\n", encoding="utf-8"
        )
        (stage_dir / marker_name).write_text(f"{pub_status}\n", encoding="utf-8")
        stage_dir.rename(out_path)
    except BaseException:
        shutil.rmtree(stage_dir, ignore_errors=True)
        raise
    return manifest


def _verify_optional_effects_file(effects_path: Path | None, expected_sha: str) -> None:
    if effects_path is None:
        return
    import lg_readings as lgread

    try:
        lgread.load_and_verify_effects_artifact(effects_path, expected_sha256=expected_sha)
    except (lgread.LeadListError, OSError, ValueError) as exc:
        raise PublishError(f"effects.json verification failed: {exc}") from exc


def _resolve_publish_cells(
    tier: str,
    explicit_cells: Sequence[lgr.CellEntry] | None,
    *,
    include_b_block: bool,
) -> tuple[tuple[lgr.CellEntry, ...], bool]:
    base_tier_cells = tuple(c for _, c in lgr.iter_tier(tier))
    if explicit_cells is None:
        if tier == "PkgH" and include_b_block:
            b_cells = tuple(c for _, c in lgr.iter_tier("PkgH-B"))
            return (*base_tier_cells, *b_cells), True
        return base_tier_cells, True
    cells = tuple(explicit_cells)
    is_full = tuple(c.canonical_str for c in cells) == tuple(c.canonical_str for c in base_tier_cells)
    return cells, is_full


def _validate_publish_package_inputs(
    tier: str, work_root: Path, out_dir: Path, kwargs: PublishPackageKwargs
) -> tuple[
    Path, Path, MachineClass, str, dict[str, object], str,
    dict[str, dict[str, str]], dict[str, _AuthenticatedPriorBundle],
]:
    unknown = set(kwargs) - _PUBLISH_PKG_KWARGS
    if unknown:
        raise TypeError(f"publish_package() got unexpected keyword argument(s): {sorted(unknown)}")
    if tier not in PACKAGE_TIERS:
        raise ValueError(f"tier {tier!r} is not a publishable package tier; allowed: {PACKAGE_TIERS}")
    out_path = Path(out_dir)
    _check_outside_repo(out_path)
    if out_path.exists():
        raise FileExistsError(f"refusing to overwrite existing output directory: {out_path}")
    if "t1_a3_manifest" not in kwargs:
        raise PublishError("publish_package requires t1_a3_manifest pointing to t1_a3_manifest.json")
    work_path = Path(work_root)
    mc = kwargs.get("machine_class") or detect_machine_class()
    mc_id = machine_class_id(mc)
    seen_classes = _scan_work_machine_classes(work_path)
    if len(seen_classes) > 1 or (seen_classes and seen_classes != {mc_id}):
        raise PublishError(
            f"mixed or mismatched machine classes in {work_path}: {sorted(seen_classes)} vs {mc_id}"
        )
    t1_a3, t1_a3_sha = verify_t1_a3_manifest(
        kwargs["t1_a3_manifest"], t1_bundle_dir=kwargs.get("t1_bundle_dir"), work_root=work_path
    )
    if t1_a3.get("machine_class_id") != mc_id:
        raise PublishError(
            f"t1_a3_manifest machine_class_id {t1_a3.get('machine_class_id')!r} != {mc_id!r}"
        )
    prior_verified, prior_bundles = _verify_prior_package_manifests(
        tier, kwargs.get("prior_manifests"), mc_id
    )
    _verify_optional_effects_file(kwargs.get("effects_path"), _a4_effects_sha256())
    return work_path, out_path, mc, mc_id, t1_a3, t1_a3_sha, prior_verified, prior_bundles


def publish_package(
    tier: str,
    work_root: Path,
    out_dir: Path,
    **kwargs: Unpack[PublishPackageKwargs],
) -> dict[str, object]:
    """Atomically publish a verified A4 exploratory package bundle (``PkgH``, ``PkgH-B``, ``PkgJ``)."""
    (
        work_path, out_path, mc, mc_id, t1_a3, t1_a3_sha, prior_verified, prior_bundles
    ) = _validate_publish_package_inputs(tier, work_root, out_dir, kwargs)

    cells, is_full_pkg = _resolve_publish_cells(
        tier,
        kwargs.get("cells"),
        include_b_block=bool(kwargs.get("include_b_block", True)),
    )
    expected_seeds = tuple(int(s) for s in kwargs.get("seeds", lgs.CONFIRM_SEEDS))
    allow_incomplete = bool(kwargs.get("allow_incomplete", False))
    cfg, n_test = kwargs.get("cfg", syn.DEFAULT_FIT_CONFIG), kwargs.get("n_test", syn.N_TEST)
    fold_cache: dict[FoldCacheKey, lgs.GraphFold] = dict(kwargs.get("fold_cache") or {})
    reg_sha = lgm.registry_sha256(lgm.REGISTRY)
    app_sha = applicability_sha256(build_applicability(lgm.REGISTRY))
    a4_reg_sha = _a4_registry_sha256(reg_sha, app_sha)
    s_hashes = script_source_hashes()
    try:
        fit_pin = lgfp.resolve_fit_pin_for_publish(
            work_root=work_path,
            machine_class_id=mc_id,
            live_script_hashes=s_hashes,
            live_t1_reg_sha=reg_sha,
            live_a4_reg_sha=a4_reg_sha,
            manifest_path=kwargs.get("fit_revision_manifest"),
            receipt_path=kwargs.get("refit_check_receipt"),
        )
    except lgfp.FitPinError as exc:
        raise PublishError(str(exc)) from exc

    requests = [req for cell in cells for req in _requests_for_package_cell(cell)]
    pkgh_sealed_seeds: frozenset[int] | None = (
        frozenset(prior_bundles["PkgH"].published_seeds)
        if tier == "PkgJ" and "PkgH" in prior_bundles
        else None
    )
    try:
        collected = _resolve_pkg_seed_data(
            work_path,
            requests,
            expected_seeds,
            (mc, cfg, n_test, fold_cache, {}, t1_a3, tier),
            allow_incomplete=allow_incomplete,
            pkgh_sealed_seeds=pkgh_sealed_seeds,
            fit_pin=fit_pin,
        )
    except (FileNotFoundError, CorruptCheckpointError, lgfp.FitPinError) as exc:
        raise PublishError(str(exc)) from exc

    pub_seeds = collected.published_seeds
    pub_status, marker_name = _resolve_pkg_pub_status(
        pub_seeds, expected_seeds, is_full_pkg=is_full_pkg, allow_incomplete=allow_incomplete
    )
    eval_rows: Sequence[Mapping[str, str]] = collected.rows
    eval_arrays: Mapping[str, np.ndarray] = collected.arrays
    size_effect_fields: dict[str, object] = {}
    if tier == "PkgJ" and "PkgH" in prior_bundles:
        eval_local, ref_rows, ref_arrays, size_effects = _collect_pkgj_sealed_pkgh_refs(
            prior_bundles["PkgH"], collected, pub_seeds
        )
        eval_rows = [*eval_local, *ref_rows]
        eval_arrays = {**collected.arrays, **ref_arrays}
        size_effect_fields = {"size_effects": size_effects}
    _verify_prior_reads_authenticated(tier, collected.deps, prior_bundles)

    cells_meta = [_pkg_cell_spec_dict(c) for c in cells]
    verdicts = _evaluate_package_verdicts(
        cells_meta, collected.rows, pub_seeds, pub_status, collected.pending_shrunk_cells
    )
    fold_rows = _collect_pkg_fold_rows(collected.fold_keys, fold_cache, n_test)
    effects_bytes, effects_sha, effects_summary = _evaluate_pkg_frozen_effects(
        tier,
        eval_rows,
        eval_arrays,
        pub_seeds,
        full_and_verdicts=(is_full_pkg and not allow_incomplete, verdicts),
        pkgh_sealed_seeds=pkgh_sealed_seeds,
    )
    readings_hook = kwargs.get("readings_hook", default_package_readings_hook)
    manifest_base: dict[str, object] = {
        "schema_version": _PACKAGE_BUNDLE_SCHEMA_VERSION,
        "tier": tier,
        "publication_status": pub_status,
        "expected_seeds": list(expected_seeds),
        "published_seeds": list(pub_seeds),
        **(
            {"skipped_incomplete_seeds": list(collected.skipped_incomplete_seeds)}
            if collected.skipped_incomplete_seeds
            else {}
        ),
        **(
            {"pending_shrunk_cells": collected.pending_shrunk_cells}
            if collected.pending_shrunk_cells
            else {}
        ),
        "registry_sha256": a4_reg_sha,
        "effects_sha256": effects_sha,
        "effects_summary": effects_summary,
        "machine_class": asdict(mc),
        "machine_class_id": mc_id,
        "image_id": mc.image_id,
        "script_hashes": s_hashes,
        **(
            {
                "fit_revision_pin": fit_pin.manifest_record(),
                "refit_check_receipt_sha256": fit_pin.receipt_sha256,
            }
            if fit_pin is not None
            else {}
        ),
        "t1_a3_manifest_sha256": t1_a3_sha,
        "prior_bundle_manifests": prior_verified,
        "cells": cells_meta,
        "dependencies": collected.deps,
        **size_effect_fields,
        "thresholds": {
            "NOISE_MAX": NOISE_MAX,
            "X_NOISE_MAX": X_NOISE_MAX,
            "NOISE_PAIRED_TOL": NOISE_PAIRED_TOL,
            "LIFT_MIN": LIFT_MIN,
            "NO_HARM": NO_HARM,
            "SEEDS_POSITIVE_MIN": SEEDS_POSITIVE_MIN,
            "CUT_MAX": CUT_MAX,
        },
        "folds": [
            {
                "n_train": int(fr["n_train"]),
                "generator": fr["generator"],
                "regime": fr["regime"],
                "seed": int(fr["seed"]),
                "fold_sha256": fr["fold_sha256"],
                "y_test_sha256": fr["y_test_sha256"],
                "heldout_sha256": fr["heldout_sha256"],
            }
            for fr in fold_rows
        ],
    }
    if readings_hook is not None:
        manifest_base["readings_summary"] = dict(
            readings_hook({
                "tier": tier,
                "cells": cells_meta,
                "rows": collected.rows,
                "arrays": collected.arrays,
                "seeds": pub_seeds,
                "work_root": work_path,
                "deps": collected.deps,
                "folds": fold_cache,
                "fold_keys": collected.fold_keys,
                "n_test": n_test,
            })
        )
    return _stage_and_commit_pkg_bundle(
        out_path, tier, collected, fold_rows, (manifest_base, verdicts, pub_status, marker_name, effects_bytes)
    )


def _bundle_verdicts_to_readings(
    manifest: Mapping[str, object],
) -> dict[str, object]:
    import lg_readings as lgread

    seeds = tuple(int(s) for s in cast(Sequence[int], manifest.get("published_seeds", ())))
    raw_v = cast(Mapping[str, Mapping[str, object]], manifest.get("verdicts", {}))
    out: dict[str, object] = {}
    for cstr, v in raw_v.items():
        if v.get("verdict_status") in ("pending", VERDICT_UNEVALUATED_INCOMPLETE) or seeds != lgs.CONFIRM_SEEDS:
            continue
        gates = cast(Mapping[str, str], v.get("gates", {}))
        raw_pg = cast(
            Mapping[str, Mapping[str, object]],
            v.get("per_generator") or v.get("per_generator_gates") or {},
        )
        per_gen = {
            g: {gk: str(gv) for gk, gv in gmap.items() if gk in ("X-M", "X-S", "X-N")}
            for g, gmap in raw_pg.items()
        }
        exp_gates = {g: str(gates.get(g, VERDICT_NOT_EVALUABLE)) for g in ("X-M", "X-S", "X-N")}
        leg_gates = {
            g: str(gates.get(g, VERDICT_NOT_EVALUABLE))
            for g in ("N1", "N2", "L-strong", "H-moderate", "Path", "Bypass")
        }
        out[cstr] = lgread.ExploratoryCellVerdict(
            cell=cstr,
            status=str(v.get("verdict_status", "")),
            seeds=seeds,
            exploratory_gates=exp_gates,
            legacy_gates=leg_gates,
            per_generator_gates=per_gen,
            exploratory_supported=bool(v.get("exploratory_supported", False)),
            legacy_candidate=False,
        )
    return out


class BuildLeadListKwargs(TypedDict, total=False):
    t1_a3_manifest_path: Path | None
    work_root: Path | None
    seed_blocks: tuple[tuple[int, ...], tuple[int, ...]] | None
    allow_incomplete: bool
    fit_revision_manifest: Path | None
    refit_check_receipt: Path | None
    pkgh_fit_revision_manifest: Path | None
    pkgh_refit_check_receipt: Path | None
    pkgj_fit_revision_manifest: Path | None
    pkgj_refit_check_receipt: Path | None


def _resolve_discovery_bundle_pins(
    h_man: Mapping[str, object],
    j_man: Mapping[str, object],
    *,
    shared: tuple[Path | None, Path | None],
    pkgh: tuple[Path | None, Path | None],
    pkgj: tuple[Path | None, Path | None],
) -> tuple[tuple[Path | None, Path | None], tuple[Path | None, Path | None]]:
    h_pinned = "fit_revision_pin" in h_man
    j_pinned = "fit_revision_pin" in j_man
    shared_m, shared_r = shared
    has_shared = shared_m is not None or shared_r is not None
    h_out = (
        pkgh
        if (pkgh[0] is not None or pkgh[1] is not None)
        else (shared if (has_shared and (h_pinned or not j_pinned)) else (None, None))
    )
    j_out = (
        pkgj
        if (pkgj[0] is not None or pkgj[1] is not None)
        else (shared if (has_shared and (j_pinned or not h_pinned)) else (None, None))
    )
    return h_out, j_out


def _derive_discovery_leads(
    pkgh_manifest_path: Path,
    pkgj_manifest_path: Path,
    *,
    t1_a3_manifest_path: Path | None = None,
    work_root: Path | None = None,
    allow_incomplete: bool = False,
    fit_revision_manifest: Path | None = None,
    refit_check_receipt: Path | None = None,
    pkgh_fit_revision_manifest: Path | None = None,
    pkgh_refit_check_receipt: Path | None = None,
    pkgj_fit_revision_manifest: Path | None = None,
    pkgj_refit_check_receipt: Path | None = None,
) -> tuple[tuple[object, ...], dict[str, str]]:
    """Audit both sealed discovery bundles and derive the exact pre-registered lead list."""
    import lg_audit as lga
    import lg_readings as lgread

    h_mpath = Path(pkgh_manifest_path)
    j_mpath = Path(pkgj_manifest_path)
    h_sha = _hash_discovery_manifest(h_mpath, "PkgH")
    j_sha = _hash_discovery_manifest(j_mpath, "PkgJ")
    h_dir, j_dir = h_mpath.parent, j_mpath.parent
    h_man = cast(Mapping[str, object], json.loads(h_mpath.read_text(encoding="utf-8")))
    j_man = cast(Mapping[str, object], json.loads(j_mpath.read_text(encoding="utf-8")))
    (h_pin_m, h_pin_r), (j_pin_m, j_pin_r) = _resolve_discovery_bundle_pins(
        h_man,
        j_man,
        shared=(fit_revision_manifest, refit_check_receipt),
        pkgh=(pkgh_fit_revision_manifest, pkgh_refit_check_receipt),
        pkgj=(pkgj_fit_revision_manifest, pkgj_refit_check_receipt),
    )
    try:
        lga.audit_package_bundle(
            h_dir,
            t1_a3_manifest_path=t1_a3_manifest_path,
            work_root=work_root,
            allow_incomplete=allow_incomplete,
            fit_revision_manifest=h_pin_m,
            refit_check_receipt=h_pin_r,
        )
        lga.audit_package_bundle(
            j_dir,
            t1_a3_manifest_path=t1_a3_manifest_path,
            prior_bundle_dirs={"PkgH": h_dir},
            work_root=work_root,
            allow_incomplete=allow_incomplete,
            fit_revision_manifest=j_pin_m,
            refit_check_receipt=j_pin_r,
        )
    except lga.AuditError as exc:
        raise ReplicationGateError(f"discovery bundle audit failed: {exc}") from exc

    mc_id = str(h_man["machine_class_id"])
    try:
        _, h_bundle = _load_authenticated_prior_bundle("PkgH", h_mpath, mc_id)
        _, j_bundle = _load_authenticated_prior_bundle("PkgJ", j_mpath, mc_id)
    except PublishError as exc:
        raise ReplicationGateError(str(exc)) from exc

    verdicts = {
        **_bundle_verdicts_to_readings(h_man),
        **_bundle_verdicts_to_readings(j_man),
    }
    all_rows = [*h_bundle.rows, *j_bundle.rows]
    all_arrays = {**h_bundle.arrays, **j_bundle.arrays}
    outcomes, present, y_by_fold, pred_map, pred_by_draw = _build_effect_outcome_maps(
        all_rows, all_arrays
    )
    all_effects = lgread.build_a4_effect_list()
    applicable = [
        e
        for e in all_effects
        if (e.cell_a_canonical, e.cell_a_sample_size) in present
        and (e.cell_b_canonical, e.cell_b_sample_size) in present
    ]
    both_full_complete = (
        str(h_man.get("publication_status", "")) == "COMPLETE"
        and str(j_man.get("publication_status", "")) == "COMPLETE"
    )
    if both_full_complete and len(applicable) != len(all_effects):
        missing = next(
            e.effect_id
            for e in all_effects
            if (e.cell_a_canonical, e.cell_a_sample_size) not in present
            or (e.cell_b_canonical, e.cell_b_sample_size) not in present
        )
        raise ReplicationGateError(
            f"COMPLETE discovery bundles missing endpoint(s) for frozen effect {missing!r}"
        )
    h_sealed_set = frozenset(h_bundle.published_seeds)
    j_sealed_set = frozenset(j_bundle.published_seeds)
    eff_mask = h_sealed_set if not j_sealed_set.issubset(h_sealed_set) else None
    effect_results = cast(
        tuple[lgread.EffectResult, ...],
        _eval_effects_with_pkgh_mask(
            applicable, outcomes, y_by_fold, pred_map, pred_by_draw, eff_mask
        ),
    )
    leads = lgread.select_discovery_leads(
        cast(Mapping[str, lgread.ExploratoryCellVerdict], verdicts),
        effect_results=effect_results,
    )
    return tuple(leads), {"PkgH": h_sha, "PkgJ": j_sha}


def build_lead_list(
    pkgh_bundle_dir: Path,
    pkgj_bundle_dir: Path,
    output_dir: Path,
    **kwargs: Unpack[BuildLeadListKwargs],
) -> object:
    """Audit sealed PkgH & PkgJ bundles, derive leads via ``select_discovery_leads``, and seal."""
    import lg_readings as lgread

    h_dir, j_dir = Path(pkgh_bundle_dir), Path(pkgj_bundle_dir)
    leads, bundle_digests = _derive_discovery_leads(
        h_dir / "manifest.json",
        j_dir / "manifest.json",
        t1_a3_manifest_path=kwargs.get("t1_a3_manifest_path"),
        work_root=kwargs.get("work_root"),
        allow_incomplete=bool(kwargs.get("allow_incomplete", False)),
        fit_revision_manifest=kwargs.get("fit_revision_manifest"),
        refit_check_receipt=kwargs.get("refit_check_receipt"),
        pkgh_fit_revision_manifest=kwargs.get("pkgh_fit_revision_manifest"),
        pkgh_refit_check_receipt=kwargs.get("pkgh_refit_check_receipt"),
        pkgj_fit_revision_manifest=kwargs.get("pkgj_fit_revision_manifest"),
        pkgj_refit_check_receipt=kwargs.get("pkgj_refit_check_receipt"),
    )
    seed_blocks = kwargs.get("seed_blocks")
    seal_kw: dict[str, object] = {
        "effects_sha256": _a4_effects_sha256(),
        "discovery_bundle_digests": bundle_digests,
    }
    if seed_blocks is not None:
        seal_kw["seed_blocks"] = seed_blocks
    out_dir = Path(output_dir)
    sealed = lgread.seal_lead_list(out_dir, leads, **seal_kw)  # type: ignore[arg-type]
    jc_disc = _serialize_joint_criteria(
        lgread.evaluate_joint_criteria_discovery(cast(Sequence[lgread.LeadSpec], leads))
    )
    (out_dir / "joint_criteria_discovery.json").write_text(
        json.dumps(jc_disc, sort_keys=True, indent=2) + "\n", encoding="utf-8"
    )
    return sealed


def _load_rep_outcomes_for_endpoint(
    work_path: Path,
    cstr: str,
    gen_reg_b: tuple[str, str, int],
    seeds: tuple[int, ...],
    ctx: tuple[
        MachineClass,
        syn.FitConfig,
        int,
        dict[FoldCacheKey, lgs.GraphFold],
        dict[tuple[FoldCacheKey, int, int], lgs.GraphFold],
        tuple[str, str, Mapping[str, str]],
        lgfp.VerifiedFitPin | None,
    ],
) -> list[object]:
    import lg_readings as lgread

    gen, reg, bsize = gen_reg_b
    mc, cfg, n_test, fold_cache, inner_cache, prov, fit_pin = ctx
    base_cstr = cstr.split("@", 1)[0]
    lv = lgread._levels_from_canonical(base_cstr)
    reqs = _requests_for_levels(("cell", base_cstr), lv, gen, reg, bsize)
    out: list[object] = []
    for seed in seeds:
        fk_fold: FoldCacheKey = (seed, gen, reg, bsize, n_test)
        fold = fold_cache.get(fk_fold)
        if fold is None:
            fold = make_fold_for(gen, reg, seed, n_train=bsize, n_test=n_test)
            fold_cache[fk_fold] = fold
        h_sha = lgread.heldout_digest(fold.x_test, fold.y_test)
        for req in reqs:
            try:
                _, cdir = resolve_checkpoint_for_fit_key(
                    work_path,
                    req.fit_key,
                    seed,
                    mc,
                    levels=req.levels,
                    cfg=cfg,
                    n_test=n_test,
                    fold_cache=fold_cache,
                    inner_cache=inner_cache,
                    _provenance=prov,
                    _fit_pin=fit_pin,
                )
                res = load_checkpoint_result(cdir)
                if req.inner_fit_keys:
                    inners = []
                    for ifk in req.inner_fit_keys:
                        _, idir = resolve_checkpoint_for_fit_key(
                            work_path,
                            ifk,
                            seed,
                            mc,
                            levels=req.levels,
                            cfg=cfg,
                            n_test=n_test,
                            fold_cache=fold_cache,
                            inner_cache=inner_cache,
                            _provenance=prov,
                            _fit_pin=fit_pin,
                        )
                        inners.append(load_checkpoint_result(idir))
                    res = _assemble_pkg_shrunk_result(fold, res, inners, req.s_level, base_cstr)
            except FileNotFoundError:
                continue
            is_ok = res.status == _STATUS_OK
            out.append(
                lgread.SeedOutcome(
                    cell=base_cstr,
                    generator=gen,
                    regime=reg,
                    seed=seed,
                    fold_sha256=res.fold_sha256,
                    status=_STATUS_OK if is_ok else VERDICT_FAILED_FIT,
                    mse=res.mse_raw if is_ok else None,
                    ratio=res.ratio if is_ok else None,
                    share=res.share if is_ok else None,
                    heldout_sha256=h_sha,
                    sample_size=bsize,
                    draw=req.fit_key.draw,
                )
            )
    return out


def build_replication_evidence(
    lead_list_dir: Path,
    work_root: Path,
    *,
    expected_sha256: str,
    machine_class: MachineClass | None = None,
    cfg: syn.FitConfig = syn.DEFAULT_FIT_CONFIG,
    n_test: int = syn.N_TEST,
    fold_cache: dict[FoldCacheKey, lgs.GraphFold] | None = None,
    fit_revision_manifest: Path | None = None,
    refit_check_receipt: Path | None = None,
) -> object:
    """Build ``lg_readings.ReplicationEvidence`` directly from committed replication checkpoints."""
    import lg_readings as lgread

    sealed = lgread.load_and_verify_lead_list(Path(lead_list_dir), expected_sha256=expected_sha256)
    mc = machine_class or detect_machine_class()
    reg_sha = lgm.registry_sha256(lgm.REGISTRY)
    app_sha = applicability_sha256(build_applicability(lgm.REGISTRY))
    a4_reg_sha = _a4_registry_sha256(reg_sha, app_sha)
    s_hashes = script_source_hashes()
    wpath = Path(work_root)
    fit_pin = lgfp.resolve_fit_pin_for_publish(
        work_root=wpath,
        machine_class_id=machine_class_id(mc),
        live_script_hashes=s_hashes,
        live_t1_reg_sha=reg_sha,
        live_a4_reg_sha=a4_reg_sha,
        manifest_path=fit_revision_manifest,
        receipt_path=refit_check_receipt,
    )
    prov = (reg_sha, a4_reg_sha, s_hashes)
    fcache: dict[FoldCacheKey, lgs.GraphFold] = {} if fold_cache is None else fold_cache
    ctx = (mc, cfg, n_test, fcache, {}, prov, fit_pin)

    eff_specs: set[tuple[str, str, str, int]] = set()
    for ld in sealed.leads:
        if ld.kind != "effect":
            continue
        eff_specs.add((ld.cell.split("@", 1)[0], ld.generator, ld.regime, ld.sample_size_a))
        eff_specs.add((ld.comparator.split("@", 1)[0], ld.generator, ld.regime, ld.sample_size_b))
    eff_outcomes: list[object] = []
    for cstr, gen, reg, bsize in sorted(eff_specs):
        eff_outcomes.extend(
            _load_rep_outcomes_for_endpoint(wpath, cstr, (gen, reg, bsize), sealed.replication_seeds, ctx)
        )

    cell_specs: set[tuple[str, str, str, int]] = set()
    ctrl_for_gen: dict[str, str] = {}
    for ld in sealed.leads:
        if ld.kind != "cell":
            continue
        base_cstr = ld.cell.split("@", 1)[0]
        for gen in (g.strip() for g in ld.generator.split(",") if g.strip()):
            ctrl_cstr = lgr.canonical_string(_primary_control_levels(gen))
            ctrl_for_gen[gen] = ctrl_cstr
            for reg in lgr.REGIMES:
                cell_specs.add((base_cstr, gen, reg, ld.sample_size_a))
                cell_specs.add((ctrl_cstr, gen, reg, ld.sample_size_a))
    cell_outcomes: list[object] = []
    for cstr, gen, reg, bsize in sorted(cell_specs):
        cell_outcomes.extend(
            _load_rep_outcomes_for_endpoint(wpath, cstr, (gen, reg, bsize), sealed.replication_seeds, ctx)
        )

    return lgread.ReplicationEvidence(
        effect_outcomes=cast(Sequence[lgread.SeedOutcome], eff_outcomes) if eff_specs else None,
        cell_outcomes=cast(Sequence[lgread.SeedOutcome], cell_outcomes) if cell_specs else None,
        control_for_generator=ctrl_for_gen or None,
    )


def _serialize_cell_rep_result(res: object) -> dict[str, object]:
    import lg_readings as lgread

    r = cast(lgread.CellReplicationResult, res)
    v = r.verdict
    verdict_dict: dict[str, object] | None = None
    if v is not None:
        verdict_dict = {
            "cell": v.cell,
            "status": v.status,
            "seeds": list(v.seeds),
            "exploratory_gates": dict(v.exploratory_gates),
            "legacy_gates": dict(v.legacy_gates),
            "per_generator_gates": {g: dict(gm) for g, gm in v.per_generator_gates.items()},
            "exploratory_supported": bool(v.exploratory_supported),
            "legacy_candidate": bool(v.legacy_candidate),
        }
    return {
        "lead_id": r.lead_id,
        "cell": r.cell,
        "status": r.status,
        "verdict": verdict_dict,
    }


def evaluate_replication_report(
    lead_list_dir: Path,
    *,
    expected_sha256: str,
    evidence: object | None = None,
    work_root: Path | None = None,
    machine_class: MachineClass | None = None,
    cfg: syn.FitConfig = syn.DEFAULT_FIT_CONFIG,
    n_test: int = syn.N_TEST,
    fold_cache: dict[FoldCacheKey, lgs.GraphFold] | None = None,
    alpha: float | None = None,
) -> dict[str, object]:
    """Run Holm replication + cell gates + A4 rev 5 joint criteria (topk_supported, gatv2_supported)."""
    import lg_readings as lgread

    resolved_ev = evidence
    if resolved_ev is None:
        if work_root is None:
            raise ValueError("evaluate_replication_report requires either evidence or work_root")
        resolved_ev = build_replication_evidence(
            lead_list_dir,
            work_root,
            expected_sha256=expected_sha256,
            machine_class=machine_class,
            cfg=cfg,
            n_test=n_test,
            fold_cache=fold_cache,
        )
    use_alpha = lgread.HOLM_ALPHA if alpha is None else float(alpha)
    report = lgread.evaluate_replication(
        Path(lead_list_dir),
        expected_sha256=expected_sha256,
        evidence=cast(lgread.ReplicationEvidence, resolved_ev),
        alpha=use_alpha,
    )
    jc = lgread.evaluate_joint_criteria_replication(report.effect_results)
    return {
        "lead_list_sha256": report.lead_list_sha256,
        "alpha": report.alpha,
        "n_dispatched_fit_keys": report.n_dispatched_fit_keys,
        "n_effect_leads": report.n_effect_leads,
        "n_effects_replicated": report.n_effects_replicated,
        "n_effects_not_replicated": report.n_effects_not_replicated,
        "effect_results": [asdict(r) for r in report.effect_results],
        "n_cell_leads": report.n_cell_leads,
        "n_cells_replicated": report.n_cells_replicated,
        "n_cells_not_replicated": report.n_cells_not_replicated,
        "cell_results": [_serialize_cell_rep_result(r) for r in report.cell_results],
        "joint_criteria": _serialize_joint_criteria(jc),
        "topk_supported": [
            d.spec.criterion_id for d in jc if d.spec.family == "topk" and d.supported
        ],
        "gatv2_supported": [
            d.spec.criterion_id
            for d in jc
            if d.spec.family == "gatv2" and d.spec.scorer_specific and d.supported
        ],
        "gatv2_joint_supported": [
            d.spec.criterion_id for d in jc if d.spec.family == "gatv2_joint" and d.supported
        ],
    }


# ---------------------------------------------------------------------------
# A4 Readings hook integration (lg_readings.py + live diag_attn_perm)
# ---------------------------------------------------------------------------


def _extract_cpi_stages(
    model: STGNN,
    out_tr: ModelOutput,
    out_te: ModelOutput,
    res: CellResult,
) -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray], dict[str, np.ndarray]]:
    h0_tr = out_tr.h0[:, -1, syn.CPI, :].detach().cpu().numpy().astype(np.float64)
    h0_te = out_te.h0[:, -1, syn.CPI, :].detach().cpu().numpy().astype(np.float64)
    stages_tr: dict[str, np.ndarray] = {"h0": h0_tr}
    stages_te: dict[str, np.ndarray] = {"h0": h0_te}
    if out_tr.embeddings and out_te.embeddings:
        h1_tr = out_tr.embeddings[0][:, -1, syn.CPI, :].detach().cpu().numpy().astype(np.float64)
        h1_te = out_te.embeddings[0][:, -1, syn.CPI, :].detach().cpu().numpy().astype(np.float64)
        h2_tr = out_tr.embeddings[-1][:, -1, syn.CPI, :].detach().cpu().numpy().astype(np.float64)
        h2_te = out_te.embeddings[-1][:, -1, syn.CPI, :].detach().cpu().numpy().astype(np.float64)
        stages_tr["h1"] = h1_tr
        stages_te["h1"] = h1_te
    else:
        width = int(getattr(model, "hidden_dim", h0_tr.shape[-1]))
        h2_tr = np.zeros((h0_tr.shape[0], width), dtype=np.float64)
        h2_te = np.zeros((h0_te.shape[0], width), dtype=np.float64)
    z_tr = np.concatenate([h0_tr, h2_tr], axis=-1)
    z_te = np.concatenate([h0_te, h2_te], axis=-1)
    stages_tr["h2"] = h2_tr
    stages_te["h2"] = h2_te
    stages_tr["h0_h2"] = z_tr
    stages_te["h0_h2"] = z_te
    if res.decoder_hidden_train is not None and res.decoder_hidden_test is not None:
        stages_tr["decoder_hidden"] = res.decoder_hidden_train.astype(np.float64)
        stages_te["decoder_hidden"] = res.decoder_hidden_test.astype(np.float64)
    if res.g_train is not None and res.g_test is not None:
        stages_tr["g"] = res.g_train.astype(np.float64)[:, None]
        stages_te["g"] = res.g_test.astype(np.float64)[:, None]
    return z_tr, z_te, stages_tr, stages_te


def _attn_perm_levels_for_spec(
    spec: lgm.CellSpec, edges: lgs.GraphEdges
) -> tuple[str, str, str]:
    opts = dict(spec.options)
    sc_level = str(opts.get("scoring", "gat"))
    norm_mode = "x" if bool(opts.get("cross_relation", False)) else "pr"
    if bool(opts.get("skip_rgat", False)):
        g_level = "zero"
    elif int(edges.edge_index.shape[1]) == 0:
        g_level = "none"
    else:
        g_level = "t" if spec.tiers == "two" else "c"
    return sc_level, g_level, norm_mode


def _compute_live_attn_perm_record(
    ctx: ReadingHookContext,
    lin_te_t: Tensor,
    out_te: ModelOutput,
) -> dict[str, object]:
    sc_level, g_level, norm_mode = _attn_perm_levels_for_spec(ctx.spec, ctx.edges)
    ei_np = ctx.edges.edge_index.detach().cpu().numpy().astype(np.int64)
    et_np = ctx.edges.edge_type.detach().cpu().numpy().astype(np.int64)
    with torch.no_grad():
        out_perm = _forward_model(
            ctx.model,
            ctx.fold.x_test,
            ctx.edges,
            lin_te_t,
            decoder_zero=False,
            permute_last_attention=True,
        )
    pred_perm = out_perm.pred[:, 0].detach().cpu().numpy().astype(np.float64)
    g_base = out_te.g[:, syn.CPI].detach().cpu().numpy().astype(np.float64)
    g_perm = out_perm.g[:, syn.CPI].detach().cpu().numpy().astype(np.float64)
    attn_w = (
        out_te.attention[-1][:, -1, :].detach().cpu().numpy().astype(np.float64)
        if out_te.attention
        else None
    )
    ap = lgread.compute_diag_attn_perm(
        lgread.AttnPermInputs(
            y_test=ctx.fold.y_test,
            edge_index=ei_np,
            edge_type=et_np,
            sc_level=sc_level,
            g_level=g_level,
            norm_mode=norm_mode,
            attn_weights=attn_w,
            pred_base=ctx.result.pred_raw,
            pred_perm=pred_perm,
            c=1.0,
        )
    )
    return {
        "status": ap.status,
        "mse_base": ap.mse_base,
        "mse_perm": ap.mse_perm,
        "mse_change": ap.mse_change,
        "n_eligible_groups": ap.n_eligible_groups,
        "n_eligible_edges": ap.n_eligible_edges,
        "c": ap.c,
        "sc_level": sc_level,
        "g_level": g_level,
        "norm_mode": norm_mode,
        "edge_index": ei_np.tolist(),
        "edge_type": et_np.tolist(),
        "g_base": g_base.tolist(),
        "g_perm": g_perm.tolist(),
    }


def default_model_readings_hook(ctx: ReadingHookContext) -> dict[str, object]:
    """Compute A3 in-memory model readings (``cf.*``, ``probe.*``, live ``diag_attn_perm``)."""
    res = ctx.result
    if (
        ctx.decoder_zero
        or res.pred_raw is None
        or res.pred_head is None
        or res.target_scale is None
        or res.target_mean is None
    ):
        return {"decoder_zero": True}

    ctx.model.eval()
    ctx.head.eval()
    ftr = torch.tensor(ctx.fold.f_train, dtype=torch.float32)
    fte = torch.tensor(ctx.fold.f_test, dtype=torch.float32)
    ols_head = syn.build_head(cast(syn.Fold, ctx.fold))
    with torch.no_grad():
        lin_tr_t = ctx.head(ftr)
        lin_te_t = ctx.head(fte)
        out_tr = _forward_model(ctx.model, ctx.fold.x_train, ctx.edges, lin_tr_t, decoder_zero=False)
        out_te = _forward_model(ctx.model, ctx.fold.x_test, ctx.edges, lin_te_t, decoder_zero=False)
        pred_ols_tr = (float(res.target_mean) + ols_head(ftr).detach().cpu().numpy()).astype(np.float64)

    z_tr, z_te, stages_tr, stages_te = _extract_cpi_stages(ctx.model, out_tr, out_te, res)
    head_tr = lin_tr_t.detach().cpu().numpy().astype(np.float64)
    head_te = lin_te_t.detach().cpu().numpy().astype(np.float64)
    target_mean = float(res.target_mean)
    target_scale = float(res.target_scale)

    cf_raw = lgread.compute_cf_readings(
        lgread.CfInputs(
            z_train=z_tr,
            z_test=z_te,
            y_train=ctx.fold.y_train,
            y_test=ctx.fold.y_test,
            head_train=head_tr,
            head_test=head_te,
            target_mean=target_mean,
            target_scale=target_scale,
            mse_ols_start=res.mse_ols_start,
            mse_oracle=res.mse_oracle,
            mse_model=res.mse_raw,
            regime=ctx.fold.kind,
        )
    )
    probe_raw = lgread.compute_probe_readings(
        lgread.ProbeInputs(
            stages_train=stages_tr,
            stages_test=stages_te,
            y_train=ctx.fold.y_train,
            y_test=ctx.fold.y_test,
            pred_ols_start_train=pred_ols_tr,
            pred_ols_start_test=res.pred_ols_start.astype(np.float64),
            head_train=head_tr,
            head_test=head_te,
            pred_model_test=res.pred_raw.astype(np.float64),
            target_mean=target_mean,
            target_scale=target_scale,
            mse_oracle=res.mse_oracle,
            regime=ctx.fold.kind,
        )
    )
    return {
        "cf": {
            k: {
                "selected_alpha": v.selected_alpha,
                "train_loo_mse": v.train_loo_mse,
                "mse": v.mse,
                "ratio_vs_ols": v.ratio_vs_ols,
                "share": v.share,
                "ratio_vs_model": v.ratio_vs_model,
            }
            for k, v in cf_raw.items()
        },
        "probe": {
            k: {
                "estimand": v.estimand,
                "stage": v.stage,
                "selected_alpha": v.selected_alpha,
                "train_loo_mse": v.train_loo_mse,
                "mse": v.mse,
                "ratio_vs_ols_start": v.ratio_vs_ols_start,
                "share": v.share,
                "ratio_vs_model": v.ratio_vs_model,
            }
            for k, v in probe_raw.items()
        },
        "diag_attn_perm": _compute_live_attn_perm_record(ctx, lin_te_t, out_te),
    }


def _pair_reading_for_cell_fold(
    cell_spec: Mapping[str, object],
    cell_rows: Sequence[Mapping[str, str]],
    ctrl_row: Mapping[str, str],
    twin_row: Mapping[str, str] | None,
    arrays: Mapping[str, np.ndarray],
) -> dict[str, object]:
    if not cell_rows or ctrl_row["status"] != _STATUS_OK or any(r["status"] != _STATUS_OK for r in cell_rows):
        return {"status": VERDICT_FAILED_FIT}
    levels = cast(Mapping[str, str], cell_spec["levels"])
    bsize = int(cast(int, cell_spec["sample_size"]))
    y_test = arrays[_pkg_array_key(ctrl_row, "y_test")]
    pred_ctrl = arrays[_pkg_array_key(ctrl_row, "pred_raw")]
    arm5_twin: lgread.Arm5TwinInput | None = None
    if twin_row is not None and twin_row["status"] == _STATUS_OK:
        pred_twin = arrays[_pkg_array_key(twin_row, "pred_raw")]
        arm5_twin = lgread.Arm5TwinInput(
            canonical=twin_row["canonical_str"],
            pred=pred_twin,
            sample_size=int(twin_row["sample_size"]),
            fold_sha256=twin_row["fold_sha256"],
            heldout_sha256=twin_row["heldout_sha256"],
            pred_sha256=lgread.array_sha256(pred_twin),
        )
    ties: list[lgread.TieReading] = []
    combs: list[lgread.Comb50Reading] = []
    encs: list[lgread.EncReading] = []
    twin_encs: list[lgread.EncReading] = []
    for r in cell_rows:
        pred_c = arrays[_pkg_array_key(r, "pred_raw")]
        cand = lgread.CandidateForecastInput(
            levels=levels,
            y_test=y_test,
            pred_cell=pred_c,
            pred_control=pred_ctrl,
            sample_size=bsize,
            fold_sha256=r["fold_sha256"],
            heldout_sha256=r["heldout_sha256"],
        )
        ties.append(lgread.compute_tie_reading(y_test, pred_c, pred_ctrl))
        combs.append(lgread.compute_comb50_for_cell(cand, arm5_twin=arm5_twin))
        encs.append(lgread.compute_enc_reading(y_test, pred_c, pred_ctrl))
        if arm5_twin is not None:
            twin_encs.append(lgread.compute_twin_enc_for_cell(cand, arm5_twin))
    if len(cell_rows) == 1:
        out: dict[str, object] = {
            "tie": asdict(ties[0]),
            "comb50": asdict(combs[0]),
            "enc": asdict(encs[0]),
        }
        if twin_encs:
            out["twin_enc"] = asdict(twin_encs[0])
        return out
    out = {
        "tie": asdict(lgread.aggregate_tie_draws(ties)),
        "comb50": asdict(lgread.aggregate_comb50_draws(combs)),
        "enc": asdict(lgread.aggregate_enc_draws(encs)),
    }
    if twin_encs:
        out["twin_enc"] = asdict(lgread.aggregate_enc_draws(twin_encs))
    return out


def _collect_pkg_attn_perm_readings(
    rows: Sequence[Mapping[str, str]], work_root: Path | None
) -> dict[str, dict[str, object]]:
    if work_root is None:
        return {}
    out: dict[str, dict[str, object]] = {}
    wpath = Path(work_root)
    for r in rows:
        if r["role"] != "cell":
            continue
        digest = r["key_digest"]
        if digest in out:
            continue
        rpath = checkpoint_dir(wpath, digest) / "readings.json"
        if not rpath.is_file():
            continue
        rec = cast(Mapping[str, object], json.loads(rpath.read_text(encoding="utf-8")))
        ap = rec.get("diag_attn_perm")
        if isinstance(ap, Mapping):
            out[digest] = {
                "cell": r["cell"],
                "generator": r["generator"],
                "regime": r["regime"],
                "seed": int(r["seed"]),
                "status": ap.get("status"),
                "mse_change": ap.get("mse_change"),
                "n_eligible_groups": ap.get("n_eligible_groups"),
                "n_eligible_edges": ap.get("n_eligible_edges"),
            }
    return out


def _collect_pkg_cf_readings(
    rows: Sequence[Mapping[str, str]],
    deps: Mapping[str, object] | None,
    work_root: Path | None,
) -> dict[str, dict[str, object]]:
    if work_root is None:
        return {}
    wpath = Path(work_root)
    shrunk_base: dict[str, str] = {}
    if deps is not None:
        for bname in ("own_keys", "twin_keys"):
            for rec in cast(Sequence[Mapping[str, object]], deps.get(bname, ())):
                if rec.get("s_level") in {"xs", "xr"} and rec.get("base_key_digest"):
                    shrunk_base[str(rec["key_digest"])] = str(rec["base_key_digest"])
    out: dict[str, dict[str, object]] = {}
    for r in rows:
        if r["role"] != "cell":
            continue
        digest = shrunk_base.get(r["key_digest"], r["key_digest"])
        if digest in out:
            continue
        rpath = checkpoint_dir(wpath, digest) / "readings.json"
        if not rpath.is_file():
            continue
        rec = cast(Mapping[str, object], json.loads(rpath.read_text(encoding="utf-8")))
        cf_map = rec.get("cf")
        if isinstance(cf_map, Mapping) and cf_map:
            out[digest] = {
                "cell": r["cell"],
                "generator": r["generator"],
                "regime": r["regime"],
                "seed": int(r["seed"]),
                "cf": dict(cf_map),
            }
    return out


def _collect_pkg_xr_readings(
    rows: Sequence[Mapping[str, str]],
    deps: Mapping[str, object] | None,
    work_root: Path | None,
    folds: Mapping[FoldCacheKey, lgs.GraphFold] | None,
    n_test: int,
) -> dict[str, dict[str, object]]:
    if work_root is None or deps is None:
        return {}
    wpath = Path(work_root)
    row_by_digest = {r["key_digest"]: r for r in rows}
    out: dict[str, dict[str, object]] = {}
    for bname in ("own_keys", "twin_keys"):
        for rec in cast(Sequence[Mapping[str, object]], deps.get(bname, ())):
            if rec.get("s_level") != "xs":
                continue
            digest = str(rec["key_digest"])
            base_d = str(rec.get("base_key_digest", ""))
            inners = tuple(str(d) for d in cast(Sequence[str], rec.get("inner_key_digests", ())))
            r = row_by_digest.get(digest)
            if r is None or not base_d or len(inners) != XFIT_FOLDS:
                continue
            fk_fold: FoldCacheKey = (
                int(r["seed"]), r["generator"], r["regime"], int(r["sample_size"]), n_test
            )
            fold = folds.get(fk_fold) if folds is not None else None
            if fold is None:
                fold = make_fold_for(
                    r["generator"], r["regime"], int(r["seed"]),
                    n_train=int(r["sample_size"]), n_test=n_test,
                )
            base_res = load_checkpoint_result(checkpoint_dir(wpath, base_d))
            inner_res = [load_checkpoint_result(checkpoint_dir(wpath, d)) for d in inners]
            xr_res = _assemble_pkg_shrunk_result(fold, base_res, inner_res, "xr", r["cell"])
            out[digest] = {
                "cell": r["cell"],
                "role": r["role"],
                "generator": r["generator"],
                "regime": r["regime"],
                "seed": int(r["seed"]),
                "sample_size": int(r["sample_size"]),
                "status": xr_res.status,
                "diag_c_raw": xr_res.diag_c_raw,
                "diag_c": xr_res.diag_c,
                "mse_raw": xr_res.mse_raw,
                "ratio": xr_res.ratio,
                "share": xr_res.share,
                "base_key_digest": base_d,
                "inner_key_digests": list(inners),
            }
    return out


def _cpi_neighbors_from_edges(edges: lgs.GraphEdges) -> tuple[int, ...]:
    ei = edges.edge_index.detach().cpu().numpy()
    return tuple(sorted({int(u) for u, v in zip(ei[0], ei[1], strict=True) if int(v) == 0 and int(u) != 0}))


def _collect_pkg_linear_readings(
    fold_keys: Sequence[tuple[str, str, int, int]] | set[tuple[str, str, int, int]] | None,
    folds: Mapping[FoldCacheKey, lgs.GraphFold] | None,
    n_test: int,
    *,
    arrays_out: dict[str, np.ndarray] | None = None,
) -> dict[str, dict[str, object]]:
    if not fold_keys:
        return {}
    import lg_readings as lgread

    b109_keys = sorted(fk for fk in fold_keys if fk[3] == syn.B)
    if not b109_keys:
        return {}
    r1_out: dict[str, dict[str, object]] = {}
    lpar_out: dict[str, dict[str, object]] = {}
    lrand_out: dict[str, dict[str, object]] = {}
    lall_out: dict[str, dict[str, object]] = {}
    lin_inputs: dict[str, dict[str, object]] = {}
    for gen, reg, seed, bsize in b109_keys:
        fk_fold: FoldCacheKey = (seed, gen, reg, bsize, n_test)
        fold = folds.get(fk_fold) if folds is not None else None
        if fold is None:
            fold = make_fold_for(gen, reg, seed, n_train=bsize, n_test=n_test)
        ora = lgs.oracle_predict(fold)
        lfa = lgread.LinearFoldArrays(
            x_train=fold.x_train,
            x_test=fold.x_test,
            f_train=fold.f_train,
            f_test=fold.f_test,
            y_train=fold.y_train,
            y_test=fold.y_test,
            pred_oracle=ora,
            regime=reg,
        )
        fkey = f"{gen}__{reg}__seed{seed}__b{bsize}"
        if arrays_out is not None:
            arrays_out[f"fold_lin__{fkey}__x_train"] = np.asarray(fold.x_train, dtype=np.float32)
            arrays_out[f"fold_lin__{fkey}__x_test"] = np.asarray(fold.x_test, dtype=np.float32)
            arrays_out[f"fold_lin__{fkey}__f_train"] = np.asarray(fold.f_train, dtype=np.float32)
            arrays_out[f"fold_lin__{fkey}__f_test"] = np.asarray(fold.f_test, dtype=np.float32)
            arrays_out[f"fold_lin__{fkey}__y_train"] = np.asarray(fold.y_train, dtype=np.float64)
        r1 = fit_ridge_reference(fold, seed)
        r1_out[fkey] = {
            "status": r1.status,
            "mse_raw": r1.mse_raw,
            "ratio": r1.ratio,
            "share": r1.share,
            "diag_c": r1.diag_c,
        }
        all_row = lgread.fit_linear_all_row(lfa)
        lall_out[fkey] = {
            "mse": all_row.mse,
            "ratio_vs_ols": all_row.ratio_vs_ols,
            "share": all_row.share,
            "c": all_row.c,
        }
        draw_sets = [
            _cpi_neighbors_from_edges(lgs.edges_for_a3(fold, "rand", seed=seed, draw=d))
            for d in range(lgr.DRAWS)
        ]
        rand_row = lgread.fit_linear_rand_row(lfa, draw_sets, row_name="L.rand")
        lrand_out[fkey] = {
            "mse": rand_row.mse,
            "ratio_vs_ols": rand_row.ratio_vs_ols,
            "share": rand_row.share,
        }
        inners = [make_xfit_inner_fold(fold, k, XFIT_FOLDS) for k in range(XFIT_FOLDS)]
        per_g: dict[str, dict[str, object]] = {}
        lpar_nbrs: dict[str, list[int]] = {}
        lpar_in_nbrs: dict[str, list[list[int]]] = {}
        for g_val in ("c", "q", "m", "true", "k2", "k3"):
            if lgr.edge_token(gen, reg, g_val, b2=False) is None:
                continue
            nbrs = _cpi_neighbors_from_edges(lgs.edges_for_a3(fold, g_val, seed=seed, draw=0))
            lpar_nbrs[g_val] = list(nbrs)
            if g_val == "true":
                prow = lgread.fit_linear_par_row(lfa, nbrs, row_name="L.par.true")
            else:
                in_nbrs = [
                    _cpi_neighbors_from_edges(lgs.edges_for_a3(inf, g_val, seed=seed, draw=0))
                    for inf in inners
                ]
                lpar_in_nbrs[g_val] = [list(ns) for ns in in_nbrs]
                prow = lgread.fit_linear_par_row(
                    lfa, nbrs, row_name=f"L.par.{g_val}", inner_neighbors=in_nbrs
                )
            per_g[g_val] = {
                "mse": prow.mse,
                "ratio_vs_ols": prow.ratio_vs_ols,
                "share": prow.share,
                "c": prow.c,
            }
        lpar_out[fkey] = per_g
        lin_inputs[fkey] = {
            "r1_neighbors": list(_cpi_in_neighbors(fold)),
            "r1_inner_neighbors": [list(_cpi_in_neighbors(inf)) for inf in inners],
            "lrand_draw_sets": [list(ds) for ds in draw_sets],
            "lpar_neighbors": lpar_nbrs,
            "lpar_inner_neighbors": lpar_in_nbrs,
        }
    return {
        "R1": r1_out,
        "L.par": lpar_out,
        "L.rand": lrand_out,
        "L.all": lall_out,
        "linear_audit_inputs": lin_inputs,
    }


def default_package_readings_hook(ctx: Mapping[str, object]) -> dict[str, object]:
    """Compute A3/A4 pair readings (``tie``, ``comb50``, ``comb50.arm5``, ``enc``), model readings, and linear rows."""
    cells_meta = cast(Sequence[Mapping[str, object]], ctx["cells"])
    rows = cast(Sequence[Mapping[str, str]], ctx["rows"])
    arrays = cast(Mapping[str, np.ndarray], ctx["arrays"])
    seeds = tuple(int(s) for s in cast(Sequence[int], ctx["seeds"]))
    work_root = cast(Path | None, ctx.get("work_root"))
    deps = cast(Mapping[str, object] | None, ctx.get("deps"))
    folds = cast(Mapping[FoldCacheKey, lgs.GraphFold] | None, ctx.get("folds"))
    fold_keys = cast(set[tuple[str, str, int, int]] | None, ctx.get("fold_keys"))
    n_test = int(cast(int, ctx.get("n_test", syn.N_TEST)))
    tier = str(ctx.get("tier", ""))

    by_key: dict[tuple[str, str, str, str, int, int], list[Mapping[str, str]]] = {}
    for r in rows:
        k = (r["role"], r["cell"], r["generator"], r["regime"], int(r["seed"]), int(r["sample_size"]))
        by_key.setdefault(k, []).append(r)

    pair_readings: dict[str, dict[str, dict[str, dict[str, object]]]] = {}
    for cspec in cells_meta:
        cstr = str(cspec["canonical_str"])
        bsize = int(cast(int, cspec["sample_size"]))
        prim_by_gen = cast(Mapping[str, str], cspec["primary_control_by_gen"])
        twin_cstr = cast(str | None, cspec["twin_canonical_str"])
        gen_out: dict[str, dict[str, dict[str, object]]] = {}
        for gen in cast(Sequence[str], cspec["applicable_generators"]):
            ctrl_cstr = prim_by_gen[gen]
            reg_out: dict[str, dict[str, object]] = {}
            for reg in _REGIMES:
                seed_out: dict[str, object] = {}
                for s in seeds:
                    c_rows = by_key.get(("cell", cstr, gen, reg, s, bsize), ())
                    k_rows = by_key.get(("primary_control", ctrl_cstr, gen, reg, s, bsize), ())
                    t_rows = (
                        by_key.get(("twin", twin_cstr, gen, reg, s, bsize), ())
                        if twin_cstr is not None
                        else ()
                    )
                    if c_rows and k_rows:
                        seed_out[str(s)] = _pair_reading_for_cell_fold(
                            cspec, c_rows, k_rows[0], t_rows[0] if t_rows else None, arrays
                        )
                reg_out[reg] = seed_out
            gen_out[gen] = reg_out
        pair_readings[cstr] = gen_out
    out: dict[str, object] = {"pair_readings": pair_readings}
    attn_perm = _collect_pkg_attn_perm_readings(rows, work_root)
    if attn_perm:
        out["diag_attn_perm"] = attn_perm
    cf_ridge = _collect_pkg_cf_readings(rows, deps, work_root)
    if cf_ridge:
        out["cf.ridge"] = cf_ridge
    xr_rows = _collect_pkg_xr_readings(rows, deps, work_root, folds, n_test)
    if xr_rows:
        out["H24.xr"] = xr_rows
    if tier == "PkgJ":
        arr_dict = arrays if isinstance(arrays, dict) else None
        lin_rows = _collect_pkg_linear_readings(fold_keys, folds, n_test, arrays_out=arr_dict)
        for lk, lv in lin_rows.items():
            if lv:
                out[lk] = lv
    return out


if __name__ == "__main__":
    raise SystemExit(main())
