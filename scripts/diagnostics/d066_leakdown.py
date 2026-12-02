"""Amendment A Wave B+C: stage leak-down probes, per-epoch dynamics, and head-vs-g decomposition.

Uses the frozen ``d066_synthetic`` generator and production ``abacus_core.model`` components on one
shared ``Fold`` per ``(fold, seed)``. Fits train-only ridge LOOCV probes on matched trained and
untrained representations, logs per-epoch training dynamics, evaluates C0-C5 decomposition arms,
and verifies every persisted CSV metric against saved ordered forecasts. Never touches historical
or Wave A-prime artifacts and reads no empirical files.
"""
from __future__ import annotations

import argparse
from collections.abc import Callable, Mapping, Sequence
import csv
from dataclasses import dataclass
from datetime import UTC, datetime
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
import sys
import tempfile
import time
from types import MappingProxyType

import numpy as np
import pandas as pd
import torch
from torch.nn import functional

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

import d066_paired as paired  # noqa: E402
import d066_synthetic as syn  # noqa: E402

from abacus_core.model import training  # noqa: E402
from abacus_core.model.ar_skip import (  # noqa: E402
    ArDesign,
    ArDesignRow,
    ArHead,
    ar_feature_names,
    fit_ar_head,
    skip_concat,
)
from abacus_core.model.decoder import MLPDecoder, STGNN  # noqa: E402
from abacus_core.model.loss import TargetScale, fit_target_scale, supervised_loss  # noqa: E402
from abacus_core.model.rgat import RGATStack  # noqa: E402
from abacus_core.model.tcn import CausalTCN  # noqa: E402

RIDGE_ALPHAS: tuple[float, ...] = (0.0001, 0.001, 0.01, 0.1, 1.0, 10.0, 100.0)
PHASE_B_KINDS: tuple[str, ...] = ("noise", "strong")
PHASE_C_KINDS: tuple[str, ...] = ("noise", "signal", "strong")
DYNAMICS_VARIANTS: tuple[str, ...] = ("C2_full", "C4_frozen_head")
DECOMPOSITION_PRED_KEYS: tuple[str, ...] = (
    "C0_ols_start",
    "C1_head_only",
    "C2_full",
    "C3_g_only",
    "C4_frozen_head",
    "C5_oracle_head",
    "oracle_exact",
)

PRIMARY_STAGE_PATH: tuple[str, ...] = (
    "B1_input",
    "B2_tcn_h0_nbr",
    "B4_rgat_h2_cpi",
    "B5_skip_concat_cpi",
    "B6_decoder_hidden_cpi",
    "B7_g_cpi_raw",
    "B8_forecast",
)
CONTROL_STAGES: frozenset[str] = frozenset({"B0_oracle_residual_control", "B3_tcn_h0_cpi_control"})
RAW_STAGES: frozenset[str] = frozenset({"B0_oracle_residual_control", "B7_g_cpi_raw", "B8_forecast"})
ALL_STAGES: tuple[str, ...] = (
    "B0_oracle_residual_control",
    "B1_input",
    "B2_tcn_h0_nbr",
    "B3_tcn_h0_cpi_control",
    "B4_rgat_h2_cpi",
    "B5_skip_concat_cpi",
    "B6_decoder_hidden_cpi",
    "B7_g_cpi_calibrated",
    "B7_g_cpi_raw",
    "B8_forecast",
)
HEERA_PRIOR_ORDER: tuple[str, ...] = ("decoder/g", "TCN", "R-GAT")

STAGE_DROP_THRESHOLD = 0.05
STAGE_TIE_TOLERANCE = 0.01
UNTRAINED_DELTA_THRESHOLD = 0.05
NOISE_PARITY_MAX_RATIO = 1.02
C_INERT_LOW = 0.99
C_INERT_HIGH = 1.01
C5_ORACLE_RTOL = 1e-4
C5_ORACLE_ATOL = 1e-4
PINNED_PAIRED_MANIFEST_SHA256 = "d742c6f4e409043171d1e237468372e73fd2d0d106d7ce250a0cd11903235e1f"
_MIN_VALID_SEEDS = 5

_VER_DIR = syn.PROJECT / "verification" / "d066-leakdown"
DEFAULT_STAGES_CSV = _VER_DIR / "stages.csv"
DEFAULT_DECOMPOSITION_CSV = _VER_DIR / "decomposition.csv"
DEFAULT_DYNAMICS_CSV = _VER_DIR / "dynamics.csv"
DEFAULT_BC_MANIFEST = _VER_DIR / "bc-manifest.json"
DEFAULT_BC_PREDICTIONS = _VER_DIR / "bc-predictions.npz"
DEFAULT_BC_TEST_PATH = syn.PROJECT / "tests" / "tooling" / "test_d066_leakdown_bc.py"

_PROTECTED_OUTPUTS = frozenset({
    (_VER_DIR / "reproduction.csv").resolve(),
    (_VER_DIR / "manifest.json").resolve(),
    (_VER_DIR / "paired.csv").resolve(),
    (_VER_DIR / "paired-manifest.json").resolve(),
    (_VER_DIR / "paired-predictions.npz").resolve(),
})

_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")
_COMMIT_RE = re.compile(r"^[0-9a-f]{7,40}$")
_IMAGE_ID_RE = re.compile(r"^sha256:[0-9a-f]{64}$")
_PLACEHOLDERS = frozenset({"", "tbd", "todo", "unknown", "none", "n/a", "na", "placeholder", "dummy"})


def _check_non_placeholder(name: str, value: str) -> str:
    cleaned = value.strip()
    if cleaned.lower() in _PLACEHOLDERS:
        raise ValueError(f"{name} must be a verified non-empty, non-placeholder value")
    return cleaned


def _check_hex64(name: str, value: str) -> str:
    cleaned = _check_non_placeholder(name, value)
    if not _HEX64_RE.match(cleaned):
        raise ValueError(f"{name} must be a 64-char lowercase hex SHA-256, got {value!r}")
    return cleaned


def _file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _model_source_hashes() -> dict[str, str]:
    model_dir = syn.PROJECT / "src" / "abacus_core" / "model"
    return {
        str(p.relative_to(syn.PROJECT).as_posix()): _file_sha256(p)
        for p in sorted(model_dir.rglob("*.py"))
    }


def _graph_tensors() -> tuple[torch.Tensor, torch.Tensor]:
    return torch.tensor([[syn.NBR], [syn.CPI]], dtype=torch.int64), torch.zeros(1, dtype=torch.int64)


def _mse(pred: np.ndarray, y: np.ndarray) -> float:
    return float(np.mean((pred - y) ** 2))


@dataclass(frozen=True)
class RidgeProbeFit:
    selected_alpha: float
    train_loo_mse: float
    loo_mse_by_alpha: dict[float, float]
    intercept: float
    slopes: np.ndarray
    x_mean: np.ndarray
    x_std: np.ndarray
    pred_test: np.ndarray


def fit_ridge_loocv(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_test: np.ndarray,
    alphas: Sequence[float] = RIDGE_ALPHAS,
) -> RidgeProbeFit:
    """Closed-form ridge with unpenalized intercept, train-only standardization, and analytic LOOCV.

    Zero-SD training columns map to 0 in both train and test. Penalties apply to slopes only, and
    exact LOO ties pick the smallest alpha. Analytic LOOCV squared error is conditional on the
    fixed training representation and fixed train-only standardization (mean/SD computed once across
    all training rows, not re-estimated per leave-one-out fold); held-out test rows evaluate the
    complete pipeline.
    """
    x_tr = np.asarray(x_train, dtype=np.float64)
    x_te = np.asarray(x_test, dtype=np.float64)
    y_tr = np.asarray(y_train, dtype=np.float64)
    if x_tr.ndim == 1:
        x_tr = x_tr[:, None]
    if x_te.ndim == 1:
        x_te = x_te[:, None]
    if x_tr.ndim != 2 or x_te.ndim != 2 or y_tr.ndim != 1:
        raise ValueError("ridge inputs must be 2D feature matrices and 1D target")
    n, p = x_tr.shape
    if n < 2:
        raise ValueError(f"ridge LOOCV requires at least 2 training rows, got {n}")
    if y_tr.shape[0] != n or x_te.shape[1] != p:
        raise ValueError(f"shape mismatch: x_train={x_tr.shape}, y_train={y_tr.shape}, x_test={x_te.shape}")
    if not (np.isfinite(x_tr).all() and np.isfinite(y_tr).all() and np.isfinite(x_te).all()):
        raise ValueError("ridge inputs must be finite")
    alpha_grid = tuple(sorted(float(a) for a in alphas))
    if not alpha_grid or any(not math.isfinite(a) or a <= 0.0 for a in alpha_grid):
        raise ValueError("ridge alphas must be finite positive numbers")

    x_mean = x_tr.mean(axis=0)
    x_std = x_tr.std(axis=0, ddof=0)
    nonzero = x_std > 0.0
    z_tr = np.zeros_like(x_tr, dtype=np.float64)
    z_te = np.zeros_like(x_te, dtype=np.float64)
    z_tr[:, nonzero] = (x_tr[:, nonzero] - x_mean[nonzero]) / x_std[nonzero]
    z_te[:, nonzero] = (x_te[:, nonzero] - x_mean[nonzero]) / x_std[nonzero]

    u, s, vt = np.linalg.svd(z_tr, full_matrices=False)
    y_mean = float(y_tr.mean())
    y_centered = y_tr - y_mean
    ut_y = u.T @ y_centered
    u_sq = u * u
    s_sq = s * s
    pos_s = s > 0.0

    loo_by_alpha: dict[float, float] = {}
    best_alpha = alpha_grid[0]
    best_loo = math.inf
    for alpha in alpha_grid:
        shrink = np.where(pos_s, s_sq / (s_sq + alpha), 0.0)
        y_hat = y_mean + u @ (shrink * ut_y)
        h_diag = (1.0 / n) + u_sq @ shrink
        loo_err = (y_tr - y_hat) / (1.0 - h_diag)
        loo_mse = float(np.mean(loo_err * loo_err))
        loo_by_alpha[alpha] = loo_mse
        if loo_mse < best_loo:
            best_loo = loo_mse
            best_alpha = alpha

    slopes = vt.T @ (np.where(pos_s, s / (s_sq + best_alpha), 0.0) * ut_y)
    slopes = np.where(nonzero, slopes, 0.0)
    pred_test = y_mean + z_te @ slopes
    return RidgeProbeFit(
        selected_alpha=best_alpha,
        train_loo_mse=best_loo,
        loo_mse_by_alpha=loo_by_alpha,
        intercept=y_mean,
        slopes=slopes,
        x_mean=x_mean,
        x_std=x_std,
        pred_test=pred_test.astype(np.float64),
    )


def fit_residual_oracle_control(fold: syn.Fold) -> np.ndarray:
    """Exact residual-form oracle control via train-only float64 Frisch-Waugh-Lovell projection."""
    f_tr = np.column_stack([np.ones(len(fold.y_train), dtype=np.float64), fold.f_train])
    f_te = np.column_stack([np.ones(len(fold.y_test), dtype=np.float64), fold.f_test])
    head_coef = np.linalg.lstsq(f_tr, fold.y_train, rcond=None)[0]
    ols_tr = f_tr @ head_coef
    ols_te = f_te @ head_coef
    proj_coef = np.linalg.lstsq(f_tr, fold.nbr_train, rcond=None)[0]
    u_tr = fold.nbr_train - f_tr @ proj_coef
    u_te = fold.nbr_test - f_te @ proj_coef
    slope = float(np.linalg.lstsq(u_tr[:, None], fold.y_train - ols_tr, rcond=None)[0][0])
    return np.asarray(ols_te + u_te * slope, dtype=np.float64)


def _build_initial_components(
    fold: syn.Fold,
    seed: int,
    cfg: syn.FitConfig,
) -> tuple[STGNN, ArHead, TargetScale]:
    """Build identical seeded initial STGNN, OLS-initialised ArHead, and train TargetScale."""
    torch.manual_seed(seed)
    head = syn.build_head(fold)
    y = torch.tensor(fold.y_train, dtype=torch.float32)[:, None]
    scale = fit_target_scale(y[:, 0], list(range(len(y))))
    model = STGNN(
        CausalTCN(syn.FEATURES, syn.HORIZON, cfg.hidden),
        RGATStack(cfg.hidden, dropout=cfg.dropout),
        MLPDecoder(cfg.hidden, dropout=cfg.dropout),
        [syn.CPI],
        scale,
    )
    return model, head, scale


def _ols_start_predictions(
    fold: syn.Fold,
    head: ArHead,
    scale: TargetScale,
) -> tuple[np.ndarray, np.ndarray]:
    head.eval()
    mu = float(scale.mean[0])
    ftr = torch.tensor(fold.f_train, dtype=torch.float32)
    fte = torch.tensor(fold.f_test, dtype=torch.float32)
    with torch.no_grad():
        pred_tr = (mu + head(ftr).detach().cpu().numpy()).astype(np.float64)
        pred_te = (mu + head(fte).detach().cpu().numpy()).astype(np.float64)
    return pred_tr, pred_te


def _extract_representations(
    model: STGNN,
    head: ArHead,
    x: torch.Tensor,
    f: np.ndarray,
) -> dict[str, np.ndarray]:
    """Extract stage representations in eval mode with dropout disabled."""
    model.eval()
    head.eval()
    edge_index, edge_type = _graph_tensors()
    ft = torch.tensor(f, dtype=torch.float32)
    with torch.no_grad():
        out = model(x, edge_index, edge_type, head(ft), decoder_zero=False)
        z = skip_concat(out.h0, out.embeddings[1], out.h0.shape[1] - 1)
        dec_hidden = functional.elu(model.decoder.hidden(z))
    return {
        "B2_tcn_h0_nbr": out.h0[:, -1, syn.NBR, :].detach().cpu().numpy().astype(np.float64),
        "B3_tcn_h0_cpi_control": out.h0[:, -1, syn.CPI, :].detach().cpu().numpy().astype(np.float64),
        "B4_rgat_h2_cpi": out.embeddings[1][:, -1, syn.CPI, :].detach().cpu().numpy().astype(np.float64),
        "B5_skip_concat_cpi": z[:, syn.CPI, :].detach().cpu().numpy().astype(np.float64),
        "B6_decoder_hidden_cpi": dec_hidden[:, syn.CPI, :].detach().cpu().numpy().astype(np.float64),
        "B7_g_cpi_calibrated": out.g[:, syn.CPI : syn.CPI + 1].detach().cpu().numpy().astype(np.float64),
        "g_cpi_raw_vec": out.g[:, syn.CPI].detach().cpu().numpy().astype(np.float64),
        "B8_forecast": out.pred[:, 0].detach().cpu().numpy().astype(np.float64),
    }


def _group_grad_norm(params: Sequence[torch.nn.Parameter]) -> float:
    total_sq = 0.0
    for p in params:
        if p.grad is not None:
            g = p.grad.detach()
            total_sq += float(torch.sum(g * g))
    return math.sqrt(total_sq)


def _group_displacement(
    params: Sequence[torch.nn.Parameter],
    initial: Sequence[torch.Tensor],
) -> float:
    total_sq = 0.0
    for p, p0 in zip(params, initial, strict=True):
        diff = p.detach() - p0
        total_sq += float(torch.sum(diff * diff))
    return math.sqrt(total_sq)


@dataclass(frozen=True)
class EpochDynamicsRecord:
    fold: str
    seed: int
    variant: str
    epoch: int
    train_loss: float
    g_train_l2: float
    g_train_rms: float
    g_train_abs_mean: float
    g_test_l2: float
    g_test_rms: float
    g_test_abs_mean: float
    grad_norm_model_decay: float
    grad_norm_model_no_decay: float
    grad_norm_head_decay: float
    grad_norm_head_no_decay: float
    disp_model_decay: float
    disp_model_no_decay: float
    disp_head_decay: float
    disp_head_no_decay: float
    decoder_out_weight_norm: float
    decoder_out_bias_abs: float
    attn_layer1_true_edge_train_mean: float
    attn_layer2_true_edge_train_mean: float
    attn_layer1_true_edge_test_mean: float
    attn_layer2_true_edge_test_mean: float


@dataclass(frozen=True)
class _VariantFit:
    fold_combined_sha256: str
    init_model_sha256: str
    trained_model_sha256: str
    trained_state_sha256: str
    pred_ols_start: np.ndarray
    pred_test: np.ndarray
    g_test_max_abs: float
    head_weight_start: tuple[float, ...]
    head_weight_end: tuple[float, ...]
    model: STGNN
    head: ArHead | None
    dynamics: tuple[EpochDynamicsRecord, ...] = ()


def _assert_head_frozen(before_sha: str, after_sha: str) -> None:
    if before_sha != after_sha:
        raise RuntimeError(f"C4 frozen head parameters changed during training: {before_sha} != {after_sha}")


@dataclass(frozen=True)
class _DynamicsContext:
    fold: syn.Fold
    seed: int
    variant: str
    model: STGNN
    groups: Sequence[dict[str, object]]
    init_params: Sequence[list[torch.Tensor]]


def _log_epoch_dynamics(
    ctx: _DynamicsContext,
    epoch: int,
    train_loss: float,
    linear_tr: torch.Tensor | None,
    linear_te: torch.Tensor | None,
) -> EpochDynamicsRecord:
    # Preserve torch RNG state around read-only eval logging so training stays bit-identical to fit_fixed_epochs.
    rng_state = torch.get_rng_state()
    ctx.model.eval()
    edge_index, edge_type = _graph_tensors()
    with torch.no_grad():
        out_tr = ctx.model(ctx.fold.x_train, edge_index, edge_type, linear_tr, decoder_zero=False)
        out_te = ctx.model(ctx.fold.x_test, edge_index, edge_type, linear_te, decoder_zero=False)
    torch.set_rng_state(rng_state)

    g_tr = out_tr.g[:, syn.CPI]
    g_te = out_te.g[:, syn.CPI]
    g_norms = [_group_grad_norm(grp["params"]) for grp in ctx.groups]  # type: ignore[arg-type]
    disps = [_group_displacement(grp["params"], p0) for grp, p0 in zip(ctx.groups, ctx.init_params, strict=True)]  # type: ignore[arg-type]
    while len(g_norms) < 4:
        g_norms.append(0.0)
        disps.append(0.0)

    return EpochDynamicsRecord(
        fold=ctx.fold.kind,
        seed=ctx.seed,
        variant=ctx.variant,
        epoch=epoch,
        train_loss=train_loss,
        g_train_l2=float(torch.linalg.vector_norm(g_tr)),
        g_train_rms=float(torch.sqrt(torch.mean(g_tr * g_tr))),
        g_train_abs_mean=float(g_tr.abs().mean()),
        g_test_l2=float(torch.linalg.vector_norm(g_te)),
        g_test_rms=float(torch.sqrt(torch.mean(g_te * g_te))),
        g_test_abs_mean=float(g_te.abs().mean()),
        grad_norm_model_decay=g_norms[0],
        grad_norm_model_no_decay=g_norms[1],
        grad_norm_head_decay=g_norms[2],
        grad_norm_head_no_decay=g_norms[3],
        disp_model_decay=disps[0],
        disp_model_no_decay=disps[1],
        disp_head_decay=disps[2],
        disp_head_no_decay=disps[3],
        decoder_out_weight_norm=float(torch.linalg.vector_norm(ctx.model.decoder.out.weight.detach())),
        decoder_out_bias_abs=float(ctx.model.decoder.out.bias.detach().abs().item()),
        attn_layer1_true_edge_train_mean=float(out_tr.attention[0][:, -1, 0].mean()),
        attn_layer2_true_edge_train_mean=float(out_tr.attention[1][:, -1, 0].mean()),
        attn_layer1_true_edge_test_mean=float(out_te.attention[0][:, -1, 0].mean()),
        attn_layer2_true_edge_test_mean=float(out_te.attention[1][:, -1, 0].mean()),
    )


def _fit_c1_head_only(fold: syn.Fold, seed: int, cfg: syn.FitConfig) -> _VariantFit:
    model, head, scale = _build_initial_components(fold, seed, cfg)
    init_model_sha = syn._state_sha256(model)
    head_start = tuple(head.linear.weight.detach().flatten().tolist())
    _ols_tr, ols_te = _ols_start_predictions(fold, head, scale)
    y = torch.tensor(fold.y_train, dtype=torch.float32)[:, None]
    mask = torch.ones_like(y, dtype=torch.bool)
    ftr = torch.tensor(fold.f_train, dtype=torch.float32)
    fte = torch.tensor(fold.f_test, dtype=torch.float32)
    edge_index, edge_type = _graph_tensors()

    def step() -> torch.Tensor:
        out = model(fold.x_train, edge_index, edge_type, head(ftr), decoder_zero=True)
        return supervised_loss(out.pred, y, mask, scale, lam=0.0, n_aux=0)

    opt = training.make_optimizer(model, linear_heads=[head], lr=cfg.lr, weight_decay=cfg.weight_decay)
    training.fit_fixed_epochs([model, head], step, opt, cfg.epochs)
    model.eval()
    head.eval()
    with torch.no_grad():
        out = model(fold.x_test, edge_index, edge_type, head(fte), decoder_zero=True)
    g_max = float(out.g.abs().max())
    if g_max != 0.0:
        raise RuntimeError(f"C1 decoder_zero=True produced non-zero g: {g_max}")
    return _VariantFit(
        fold_combined_sha256=syn.fold_fingerprint(fold)["combined"],
        init_model_sha256=init_model_sha,
        trained_model_sha256=syn._state_sha256(model),
        trained_state_sha256=syn._state_sha256(model, head),
        pred_ols_start=ols_te,
        pred_test=out.pred[:, 0].detach().cpu().numpy().astype(np.float64),
        g_test_max_abs=g_max,
        head_weight_start=head_start,
        head_weight_end=tuple(head.linear.weight.detach().flatten().tolist()),
        model=model,
        head=head,
    )


def _fit_c2_full(fold: syn.Fold, seed: int, cfg: syn.FitConfig) -> _VariantFit:
    model, head, scale = _build_initial_components(fold, seed, cfg)
    init_model_sha = syn._state_sha256(model)
    head_start = tuple(head.linear.weight.detach().flatten().tolist())
    _ols_tr, ols_te = _ols_start_predictions(fold, head, scale)
    y = torch.tensor(fold.y_train, dtype=torch.float32)[:, None]
    mask = torch.ones_like(y, dtype=torch.bool)
    ftr = torch.tensor(fold.f_train, dtype=torch.float32)
    fte = torch.tensor(fold.f_test, dtype=torch.float32)
    edge_index, edge_type = _graph_tensors()

    def step() -> torch.Tensor:
        out = model(fold.x_train, edge_index, edge_type, head(ftr), decoder_zero=False)
        return supervised_loss(out.pred, y, mask, scale, lam=0.0, n_aux=0)

    opt = training.make_optimizer(model, linear_heads=[head], lr=cfg.lr, weight_decay=cfg.weight_decay)
    init_params = [[p.detach().clone() for p in grp["params"]] for grp in opt.param_groups]
    dyn_ctx = _DynamicsContext(fold, seed, "C2_full", model, opt.param_groups, init_params)
    dynamics: list[EpochDynamicsRecord] = []
    for epoch in range(1, cfg.epochs + 1):
        loss = training.fit_fixed_epochs([model, head], step, opt, epochs=1)[0]
        head.eval()
        with torch.no_grad():
            lin_tr = head(ftr)
            lin_te = head(fte)
        dynamics.append(_log_epoch_dynamics(dyn_ctx, epoch, loss, lin_tr, lin_te))
    model.eval()
    head.eval()
    with torch.no_grad():
        out = model(fold.x_test, edge_index, edge_type, head(fte), decoder_zero=False)
    return _VariantFit(
        fold_combined_sha256=syn.fold_fingerprint(fold)["combined"],
        init_model_sha256=init_model_sha,
        trained_model_sha256=syn._state_sha256(model),
        trained_state_sha256=syn._state_sha256(model, head),
        pred_ols_start=ols_te,
        pred_test=out.pred[:, 0].detach().cpu().numpy().astype(np.float64),
        g_test_max_abs=float(out.g.abs().max()),
        head_weight_start=head_start,
        head_weight_end=tuple(head.linear.weight.detach().flatten().tolist()),
        model=model,
        head=head,
        dynamics=tuple(dynamics),
    )


def _fit_c3_g_only(fold: syn.Fold, seed: int, cfg: syn.FitConfig) -> _VariantFit:
    model, head, scale = _build_initial_components(fold, seed, cfg)
    init_model_sha = syn._state_sha256(model)
    head_start = tuple(head.linear.weight.detach().flatten().tolist())
    _ols_tr, ols_te = _ols_start_predictions(fold, head, scale)
    y = torch.tensor(fold.y_train, dtype=torch.float32)[:, None]
    mask = torch.ones_like(y, dtype=torch.bool)
    edge_index, edge_type = _graph_tensors()

    def step() -> torch.Tensor:
        out = model(fold.x_train, edge_index, edge_type, linear_terms=None, decoder_zero=False)
        return supervised_loss(out.pred, y, mask, scale, lam=0.0, n_aux=0)

    opt = training.make_optimizer(model, linear_heads=(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    training.fit_fixed_epochs([model], step, opt, cfg.epochs)
    model.eval()
    with torch.no_grad():
        out = model(fold.x_test, edge_index, edge_type, linear_terms=None, decoder_zero=False)
    return _VariantFit(
        fold_combined_sha256=syn.fold_fingerprint(fold)["combined"],
        init_model_sha256=init_model_sha,
        trained_model_sha256=syn._state_sha256(model),
        trained_state_sha256=syn._state_sha256(model),
        pred_ols_start=ols_te,
        pred_test=out.pred[:, 0].detach().cpu().numpy().astype(np.float64),
        g_test_max_abs=float(out.g.abs().max()),
        head_weight_start=head_start,
        head_weight_end=head_start,
        model=model,
        head=None,
    )


def _fit_c4_frozen_head(fold: syn.Fold, seed: int, cfg: syn.FitConfig) -> _VariantFit:
    model, head, scale = _build_initial_components(fold, seed, cfg)
    init_model_sha = syn._state_sha256(model)
    head_sha_before = syn._state_sha256(head)
    head_start = tuple(head.linear.weight.detach().flatten().tolist())
    _ols_tr, ols_te = _ols_start_predictions(fold, head, scale)
    for param in head.parameters():
        param.requires_grad_(False)
    head.eval()

    y = torch.tensor(fold.y_train, dtype=torch.float32)[:, None]
    mask = torch.ones_like(y, dtype=torch.bool)
    ftr = torch.tensor(fold.f_train, dtype=torch.float32)
    fte = torch.tensor(fold.f_test, dtype=torch.float32)
    with torch.no_grad():
        frozen_tr = head(ftr).detach()
        frozen_te = head(fte).detach()
    edge_index, edge_type = _graph_tensors()

    def step() -> torch.Tensor:
        out = model(fold.x_train, edge_index, edge_type, frozen_tr, decoder_zero=False)
        return supervised_loss(out.pred, y, mask, scale, lam=0.0, n_aux=0)

    opt = training.make_optimizer(model, linear_heads=(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    init_params = [[p.detach().clone() for p in grp["params"]] for grp in opt.param_groups]
    dyn_ctx = _DynamicsContext(fold, seed, "C4_frozen_head", model, opt.param_groups, init_params)
    dynamics: list[EpochDynamicsRecord] = []
    for epoch in range(1, cfg.epochs + 1):
        loss = training.fit_fixed_epochs([model], step, opt, epochs=1)[0]
        dynamics.append(_log_epoch_dynamics(dyn_ctx, epoch, loss, frozen_tr, frozen_te))
    _assert_head_frozen(head_sha_before, syn._state_sha256(head))
    model.eval()
    with torch.no_grad():
        out = model(fold.x_test, edge_index, edge_type, frozen_te, decoder_zero=False)
    return _VariantFit(
        fold_combined_sha256=syn.fold_fingerprint(fold)["combined"],
        init_model_sha256=init_model_sha,
        trained_model_sha256=syn._state_sha256(model),
        trained_state_sha256=syn._state_sha256(model, head),
        pred_ols_start=ols_te,
        pred_test=out.pred[:, 0].detach().cpu().numpy().astype(np.float64),
        g_test_max_abs=float(out.g.abs().max()),
        head_weight_start=head_start,
        head_weight_end=tuple(head.linear.weight.detach().flatten().tolist()),
        model=model,
        head=head,
        dynamics=tuple(dynamics),
    )


def _fit_c5_oracle_head(fold: syn.Fold, seed: int, cfg: syn.FitConfig) -> np.ndarray:
    """Fit head columns + planted neighbour through production ArHead/fit_ar_head + STGNN(decoder_zero=True)."""
    names = ar_feature_names(syn.HORIZON, n_short_lags=4)
    mu = float(fold.y_train.mean())
    f_tr_ext = np.column_stack([fold.f_train[:, :3], fold.nbr_train[:, None], fold.f_train[:, 3:]])
    f_te_ext = np.column_stack([fold.f_test[:, :3], fold.nbr_test[:, None], fold.f_test[:, 3:]])
    rows = tuple(
        ArDesignRow(i, pd.Timestamp("2000-01-31"), pd.Period("2000-01"), row, float(y - mu))
        for i, (row, y) in enumerate(zip(f_tr_ext, fold.y_train, strict=True))
    )
    oracle_head, _ = fit_ar_head(ArDesign(syn.HORIZON, names, rows, (), 0))
    model, _head, _scale = _build_initial_components(fold, seed, cfg)
    model.eval()
    oracle_head.eval()
    edge_index, edge_type = _graph_tensors()
    fte = torch.tensor(f_te_ext, dtype=torch.float32)
    with torch.no_grad():
        out = model(fold.x_test, edge_index, edge_type, oracle_head(fte), decoder_zero=True)
    return out.pred[:, 0].detach().cpu().numpy().astype(np.float64)


@dataclass(frozen=True)
class StageProbeRecord:
    fold: str
    seed: int
    model_state: str
    stage: str
    is_control: bool
    mse_stage: float
    mse_ols_start: float
    mse_oracle: float
    ratio_vs_ols_start: float
    delta_vs_ols_start: float
    recoverable_share: float | None
    recoverable_status: str
    selected_alpha: float | None
    train_loo_mse: float | None
    pred_test: np.ndarray


@dataclass(frozen=True)
class DecompositionRecord:
    fold: str
    seed: int
    mses: dict[str, float]
    recoverable: dict[str, float | None]
    recoverable_status: str
    g_test_max_abs: dict[str, float]
    init_model_sha256: str
    trained_model_sha256: dict[str, str]
    trained_state_sha256: dict[str, str]
    head_weight_start: tuple[float, ...]
    head_weight_by_variant: dict[str, tuple[float, ...]]
    fold_fingerprint: dict[str, str]
    y_test: np.ndarray
    predictions: dict[str, np.ndarray]


@dataclass(frozen=True)
class BCFoldResult:
    decomposition: DecompositionRecord
    stage_records: tuple[StageProbeRecord, ...]
    dynamics: tuple[EpochDynamicsRecord, ...]
    untrained_model_sha256: str


@dataclass(frozen=True)
class _ProbeContext:
    fold: syn.Fold
    seed: int
    ols_start_train: np.ndarray
    ols_start_test: np.ndarray
    mse_ols: float
    mse_oracle: float


def _make_stage_record(
    ctx: _ProbeContext,
    model_state: str,
    stage: str,
    pred_test: np.ndarray,
    ridge_fit: RidgeProbeFit | None = None,
) -> StageProbeRecord:
    mse_stage = _mse(pred_test, ctx.fold.y_test)
    if not math.isfinite(mse_stage) or mse_stage < 0.0:
        raise RuntimeError(f"non-finite or negative stage MSE for {ctx.fold.kind} seed {ctx.seed} {model_state}/{stage}")
    if ctx.fold.kind == "noise":
        share, status = None, "not_applicable_noise"
    else:
        share = paired.recoverable_share(ctx.mse_ols, mse_stage, ctx.mse_oracle)
        status = "defined" if share is not None else "undefined_nonpositive_gap"
    return StageProbeRecord(
        fold=ctx.fold.kind,
        seed=ctx.seed,
        model_state=model_state,
        stage=stage,
        is_control=stage in CONTROL_STAGES,
        mse_stage=mse_stage,
        mse_ols_start=ctx.mse_ols,
        mse_oracle=ctx.mse_oracle,
        ratio_vs_ols_start=mse_stage / ctx.mse_ols,
        delta_vs_ols_start=mse_stage - ctx.mse_ols,
        recoverable_share=share,
        recoverable_status=status,
        selected_alpha=None if ridge_fit is None else ridge_fit.selected_alpha,
        train_loo_mse=None if ridge_fit is None else ridge_fit.train_loo_mse,
        pred_test=pred_test.copy(),
    )


def _probe_model_stages(
    ctx: _ProbeContext,
    model: STGNN,
    active_head: ArHead,
    model_state: str,
) -> list[StageProbeRecord]:
    r_train = ctx.fold.y_train - ctx.ols_start_train
    rep_tr = _extract_representations(model, active_head, ctx.fold.x_train, ctx.fold.f_train)
    rep_te = _extract_representations(model, active_head, ctx.fold.x_test, ctx.fold.f_test)
    # B1 is NBR channel 0 only (the neighbour series, all 31 steps). B2's TCN sees
    # all six NBR channels: 0 is that series, 1 is the present flag, and 2–5 are
    # the generator's N(0, 1) draws. The B1→B2 drop mixes those extra inputs in.
    rep_tr["B1_input"] = ctx.fold.x_train[:, :, syn.NBR, 0].detach().cpu().numpy().astype(np.float64)
    rep_te["B1_input"] = ctx.fold.x_test[:, :, syn.NBR, 0].detach().cpu().numpy().astype(np.float64)
    target_scale = float(model.target_scale[0])

    records: list[StageProbeRecord] = []
    for stage in ALL_STAGES:
        ridge_fit: RidgeProbeFit | None = None
        if stage == "B0_oracle_residual_control":
            pred = fit_residual_oracle_control(ctx.fold)
        elif stage == "B7_g_cpi_raw":
            pred = ctx.ols_start_test + target_scale * rep_te["g_cpi_raw_vec"]
        elif stage == "B8_forecast":
            pred = rep_te["B8_forecast"]
        else:
            ridge_fit = fit_ridge_loocv(rep_tr[stage], r_train, rep_te[stage])
            pred = ctx.ols_start_test + ridge_fit.pred_test
        records.append(_make_stage_record(ctx, model_state, stage, pred, ridge_fit))
    return records


def fit_bc_fold(
    fold: syn.Fold,
    seed: int,
    cfg: syn.FitConfig = syn.DEFAULT_FIT_CONFIG,
    *,
    run_phase_b: bool = True,
) -> BCFoldResult:
    """Run matched C0-C5 variants, per-epoch dynamics, and optional trained/untrained Phase B probes."""
    fp = syn.fold_fingerprint(fold)
    untrained_model, ols_head, ols_scale = _build_initial_components(fold, seed, cfg)
    untrained_model_sha = syn._state_sha256(untrained_model)
    ols_tr, ols_te = _ols_start_predictions(fold, ols_head, ols_scale)

    c1 = _fit_c1_head_only(fold, seed, cfg)
    c2 = _fit_c2_full(fold, seed, cfg)
    c3 = _fit_c3_g_only(fold, seed, cfg)
    c4 = _fit_c4_frozen_head(fold, seed, cfg)
    pred_c5 = _fit_c5_oracle_head(fold, seed, cfg)
    pred_oracle = syn._oracle_predict(fold)

    for label, arm in (("C1", c1), ("C2", c2), ("C3", c3), ("C4", c4)):
        if arm.fold_combined_sha256 != fp["combined"]:
            raise RuntimeError(f"{label} did not operate on the exact shared Fold arrays")
        if arm.init_model_sha256 != untrained_model_sha:
            raise RuntimeError(f"{label} did not share identical initial STGNN weights")
        if not np.array_equal(arm.pred_ols_start, ols_te):
            raise RuntimeError(f"{label} disagreed on OLS-start predictions on the shared Fold")

    preds = {
        "C0_ols_start": ols_te,
        "C1_head_only": c1.pred_test,
        "C2_full": c2.pred_test,
        "C3_g_only": c3.pred_test,
        "C4_frozen_head": c4.pred_test,
        "C5_oracle_head": pred_c5,
        "oracle_exact": pred_oracle,
    }
    mses = {name: _mse(pred, fold.y_test) for name, pred in preds.items()}
    if not all(math.isfinite(v) and v >= 0.0 for v in mses.values()):
        raise RuntimeError("non-finite or negative held-out MSE in Wave B+C fit")
    if mses["C0_ols_start"] <= 0.0 or mses["C1_head_only"] <= 0.0:
        raise RuntimeError("non-positive baseline MSE denominator in Wave B+C fit")

    ols_mse, oracle_mse = mses["C0_ols_start"], mses["oracle_exact"]
    rec_variants = ("C1_head_only", "C2_full", "C3_g_only", "C4_frozen_head", "C5_oracle_head")
    if fold.kind == "noise":
        rec: dict[str, float | None] = dict.fromkeys(rec_variants, None)
        rec_status = "not_applicable_noise"
    else:
        rec = {k: paired.recoverable_share(ols_mse, mses[k], oracle_mse) for k in rec_variants}
        rec_status = "defined" if all(v is not None for v in rec.values()) else "undefined_nonpositive_gap"

    decomp = DecompositionRecord(
        fold=fold.kind,
        seed=seed,
        mses=mses,
        recoverable=rec,
        recoverable_status=rec_status,
        g_test_max_abs={
            "C1_head_only": c1.g_test_max_abs,
            "C2_full": c2.g_test_max_abs,
            "C3_g_only": c3.g_test_max_abs,
            "C4_frozen_head": c4.g_test_max_abs,
        },
        init_model_sha256=untrained_model_sha,
        trained_model_sha256={
            "C1_head_only": c1.trained_model_sha256,
            "C2_full": c2.trained_model_sha256,
            "C3_g_only": c3.trained_model_sha256,
            "C4_frozen_head": c4.trained_model_sha256,
        },
        trained_state_sha256={
            "C1_head_only": c1.trained_state_sha256,
            "C2_full": c2.trained_state_sha256,
            "C3_g_only": c3.trained_state_sha256,
            "C4_frozen_head": c4.trained_state_sha256,
        },
        head_weight_start=c2.head_weight_start,
        head_weight_by_variant={
            "C1_head_only": c1.head_weight_end,
            "C2_full": c2.head_weight_end,
            "C4_frozen_head": c4.head_weight_end,
        },
        fold_fingerprint=fp,
        y_test=fold.y_test.copy(),
        predictions=preds,
    )

    stage_records: list[StageProbeRecord] = []
    if run_phase_b:
        if c2.head is None:
            raise RuntimeError("C2_full missing trained ArHead")
        probe_ctx = _ProbeContext(fold, seed, ols_tr, ols_te, ols_mse, oracle_mse)
        stage_records.extend(_probe_model_stages(probe_ctx, c2.model, c2.head, "trained"))
        stage_records.extend(_probe_model_stages(probe_ctx, untrained_model, ols_head, "untrained"))

    return BCFoldResult(
        decomposition=decomp,
        stage_records=tuple(stage_records),
        dynamics=(*c2.dynamics, *c4.dynamics),
        untrained_model_sha256=untrained_model_sha,
    )


def classify_strong_c(
    seedwise_full_vs_head_ratios: Sequence[float],
    *,
    min_seeds: int = _MIN_VALID_SEEDS,
) -> dict[str, object]:
    """Classify strong fold using the arithmetic mean of unrounded seedwise MSE_full/MSE_head_only ratios."""
    ratios = [float(r) for r in seedwise_full_vs_head_ratios]
    if any(not math.isfinite(r) or r <= 0.0 for r in ratios):
        raise ValueError("seedwise full/head ratios must be finite positive numbers")
    if len(ratios) < min_seeds:
        return {
            "label": "insufficient_seeds",
            "n_seeds": len(ratios),
            "min_seeds_required": min_seeds,
            "mean_ratio": None,
            "min_ratio": min(ratios) if ratios else None,
            "max_ratio": max(ratios) if ratios else None,
        }
    mean_ratio = float(np.mean(np.asarray(ratios, dtype=np.float64)))
    if mean_ratio < C_INERT_LOW:
        label = "lift"
    elif mean_ratio > C_INERT_HIGH:
        label = "diluting"
    else:
        label = "inert"
    return {
        "label": label,
        "n_seeds": len(ratios),
        "min_seeds_required": min_seeds,
        "mean_ratio": mean_ratio,
        "min_ratio": min(ratios),
        "max_ratio": max(ratios),
        "band": [C_INERT_LOW, C_INERT_HIGH],
    }


def _stats(values: Sequence[float]) -> dict[str, float]:
    return {"mean": float(np.mean(values)), "min": float(min(values)), "max": float(max(values))}


def _compute_stage_controls(
    by_mode_stage: Mapping[tuple[str, str], Sequence[StageProbeRecord]],
    n_seeds: int,
) -> tuple[dict[str, float], dict[str, dict[str, object]]]:
    mean_trained: dict[str, float] = {}
    stage_controls: dict[str, dict[str, object]] = {}
    for stage in ALL_STAGES:
        tr_group = by_mode_stage.get(("trained", stage), ())
        un_group = by_mode_stage.get(("untrained", stage), ())
        if len(tr_group) != n_seeds or len(un_group) != n_seeds:
            continue
        tr_vals = [float(r.recoverable_share) for r in tr_group if r.recoverable_share is not None]
        un_vals = [float(r.recoverable_share) for r in un_group if r.recoverable_share is not None]
        if len(tr_vals) != n_seeds or len(un_vals) != n_seeds:
            continue
        tr_mean, un_mean = float(np.mean(tr_vals)), float(np.mean(un_vals))
        mean_trained[stage] = tr_mean
        diff = tr_mean - un_mean
        stage_controls[stage] = {
            "trained_mean_share": tr_mean,
            "untrained_mean_share": un_mean,
            "trained_minus_untrained": diff,
            "label": (
                "present_without_demonstrated_learned_encoding"
                if diff <= UNTRAINED_DELTA_THRESHOLD
                else "learned_gain_over_untrained"
            ),
        }
    return mean_trained, stage_controls


def rank_stage_drops(
    stage_records: Sequence[StageProbeRecord],
    *,
    noise_mean_full_vs_head_ratio: float | None,
    min_seeds: int = _MIN_VALID_SEEDS,
) -> dict[str, object]:
    """Rank consecutive trained readout recovery drops along PRIMARY_STAGE_PATH per Amendment A item 5."""
    strong = [r for r in stage_records if r.fold == "strong"]
    noise_parity_failure = (
        None if noise_mean_full_vs_head_ratio is None else bool(noise_mean_full_vs_head_ratio > NOISE_PARITY_MAX_RATIO)
    )
    by_mode_stage: dict[tuple[str, str], list[StageProbeRecord]] = {}
    for rec in strong:
        by_mode_stage.setdefault((rec.model_state, rec.stage), []).append(rec)

    all_seeds = sorted({r.seed for r in strong})
    valid_seed_sets = [
        {r.seed for r in by_mode_stage.get((mode, stage), ()) if r.recoverable_share is not None}
        for mode in ("trained", "untrained")
        for stage in PRIMARY_STAGE_PATH
    ]
    valid_seeds = sorted(set.intersection(*valid_seed_sets)) if valid_seed_sets else []

    if len(all_seeds) < min_seeds or len(valid_seeds) != len(all_seeds):
        return {
            "status": "no stage identified",
            "reason": "fewer_than_five_valid_oracle_gap_seeds" if len(valid_seeds) < min_seeds else "seed_missing_positive_oracle_gap",
            "n_seeds": len(all_seeds),
            "n_valid_seeds": len(valid_seeds),
            "bottleneck_stages": [],
            "stage_mean_shares": None,
            "ordered_drops": [],
            "stage_controls": {},
            "calibrated_g_diagnostic": None,
            "prior_ranking": list(HEERA_PRIOR_ORDER),
            "noise_mean_full_vs_head_ratio": noise_mean_full_vs_head_ratio,
            "noise_parity_failure": noise_parity_failure,
        }

    mean_trained, stage_controls = _compute_stage_controls(by_mode_stage, len(all_seeds))
    drops = [
        {
            "path_index": idx,
            "from_stage": PRIMARY_STAGE_PATH[idx],
            "to_stage": PRIMARY_STAGE_PATH[idx + 1],
            "from_mean_share": mean_trained[PRIMARY_STAGE_PATH[idx]],
            "to_mean_share": mean_trained[PRIMARY_STAGE_PATH[idx + 1]],
            "drop": mean_trained[PRIMARY_STAGE_PATH[idx]] - mean_trained[PRIMARY_STAGE_PATH[idx + 1]],
            "exceeds_threshold": (mean_trained[PRIMARY_STAGE_PATH[idx]] - mean_trained[PRIMARY_STAGE_PATH[idx + 1]]) > STAGE_DROP_THRESHOLD,
        }
        for idx in range(len(PRIMARY_STAGE_PATH) - 1)
    ]
    ordered_drops = sorted(drops, key=lambda d: (-float(d["drop"]), int(d["path_index"])))  # type: ignore[arg-type]
    eligible = [d for d in ordered_drops if bool(d["exceeds_threshold"])]

    if not eligible:
        status, bottleneck_stages, reason = "no stage identified", [], "no_consecutive_drop_exceeds_0.05"
    else:
        max_drop = float(eligible[0]["drop"])  # type: ignore[arg-type]
        top = [d for d in eligible if max_drop - float(d["drop"]) <= STAGE_TIE_TOLERANCE]  # type: ignore[arg-type]
        bottleneck_stages = [str(d["to_stage"]) for d in top]
        status = "single_stage_readout_recovery_drop" if len(top) == 1 else "joint_readout_recovery_drop"
        reason = None

    cal_diag: dict[str, object] | None = None
    if "B7_g_cpi_calibrated" in mean_trained and "B6_decoder_hidden_cpi" in mean_trained:
        cal_diag = {
            "decoder_hidden_mean_share": mean_trained["B6_decoder_hidden_cpi"],
            "g_cpi_calibrated_mean_share": mean_trained["B7_g_cpi_calibrated"],
            "g_cpi_raw_mean_share": mean_trained["B7_g_cpi_raw"],
            "drop_hidden_to_calibrated_g": mean_trained["B6_decoder_hidden_cpi"] - mean_trained["B7_g_cpi_calibrated"],
            "drop_calibrated_g_to_raw_g": mean_trained["B7_g_cpi_calibrated"] - mean_trained["B7_g_cpi_raw"],
        }

    return {
        "status": status,
        "reason": reason,
        "n_seeds": len(all_seeds),
        "n_valid_seeds": len(valid_seeds),
        "bottleneck_stages": bottleneck_stages,
        "stage_mean_shares": {s: mean_trained[s] for s in PRIMARY_STAGE_PATH},
        "ordered_drops": ordered_drops,
        "stage_controls": stage_controls,
        "calibrated_g_diagnostic": cal_diag,
        "prior_ranking": list(HEERA_PRIOR_ORDER),
        "noise_mean_full_vs_head_ratio": noise_mean_full_vs_head_ratio,
        "noise_parity_failure": noise_parity_failure,
    }


def summarize_bc(
    decompositions: Sequence[DecompositionRecord],
    stage_records: Sequence[StageProbeRecord],
) -> dict[str, object]:
    """Summarize Phase C decomposition (no additivity classification) and Phase B stage ranking."""
    by_fold: dict[str, list[DecompositionRecord]] = {}
    for rec in decompositions:
        by_fold.setdefault(rec.fold, []).append(rec)

    c_summary: dict[str, dict[str, object]] = {}
    noise_full_vs_head_mean: float | None = None
    for fold, group in by_fold.items():
        ratios_full_head = [r.mses["C2_full"] / r.mses["C1_head_only"] for r in group]
        ratios_full_ols = [r.mses["C2_full"] / r.mses["C0_ols_start"] for r in group]
        ratios_g_only_ols = [r.mses["C3_g_only"] / r.mses["C0_ols_start"] for r in group]
        ratios_frozen_ols = [r.mses["C4_frozen_head"] / r.mses["C0_ols_start"] for r in group]
        ratios_full_frozen = [r.mses["C2_full"] / r.mses["C4_frozen_head"] for r in group]
        if fold == "noise":
            noise_full_vs_head_mean = float(np.mean(ratios_full_head))

        valid_rec = [r for r in group if r.recoverable_status == "defined"]
        rec_summary: dict[str, object] | None
        if fold != "noise" and len(valid_rec) == len(group) and len(valid_rec) >= _MIN_VALID_SEEDS:
            rec_summary = {
                v: _stats([float(r.recoverable[v]) for r in valid_rec if r.recoverable[v] is not None])
                for v in ("C1_head_only", "C2_full", "C3_g_only", "C4_frozen_head", "C5_oracle_head")
            }
        else:
            rec_summary = None

        c_summary[fold] = {
            "n_seeds": len(group),
            "n_valid_recoverable_seeds": len(valid_rec),
            "mses": {k: _stats([r.mses[k] for r in group]) for k in DECOMPOSITION_PRED_KEYS},
            "ratio_full_vs_head_only": _stats(ratios_full_head),
            "ratio_full_vs_ols_start": _stats(ratios_full_ols),
            "ratio_g_only_vs_ols_start": _stats(ratios_g_only_ols),
            "ratio_frozen_head_vs_ols_start": _stats(ratios_frozen_ols),
            "ratio_full_vs_frozen_head": _stats(ratios_full_frozen),
            "delta_full_minus_frozen_head": _stats([r.mses["C2_full"] - r.mses["C4_frozen_head"] for r in group]),
            "gain_vs_ols_start": {
                v: _stats([r.mses["C0_ols_start"] - r.mses[v] for r in group])
                for v in ("C1_head_only", "C2_full", "C3_g_only", "C4_frozen_head", "C5_oracle_head")
            },
            "recoverable": rec_summary,
        }

    strong_ratios = [r.mses["C2_full"] / r.mses["C1_head_only"] for r in by_fold.get("strong", [])]
    return {
        "phase_b_stage_ranking": rank_stage_drops(
            stage_records,
            noise_mean_full_vs_head_ratio=noise_full_vs_head_mean,
        ),
        "phase_c_strong_classification": classify_strong_c(strong_ratios),
        "phase_c_by_fold": c_summary,
    }


@dataclass(frozen=True)
class PairedReference:
    manifest_file: Path
    csv_file: Path
    predictions_file: Path
    expected_manifest_sha256: str
    expected_csv_sha256: str
    expected_predictions_sha256: str
    expected_paired_helper_sha256: str
    pinned_manifest_sha256: str = PINNED_PAIRED_MANIFEST_SHA256

    def __post_init__(self) -> None:
        _check_hex64("expected_manifest_sha256", self.expected_manifest_sha256)
        _check_hex64("expected_csv_sha256", self.expected_csv_sha256)
        _check_hex64("expected_predictions_sha256", self.expected_predictions_sha256)
        _check_hex64("expected_paired_helper_sha256", self.expected_paired_helper_sha256)
        _check_hex64("pinned_manifest_sha256", self.pinned_manifest_sha256)


@dataclass(frozen=True)
class LeakdownProvenance:
    base_commit: str
    head_commit: str
    code_commit: str
    image_id: str
    plan_file: Path
    plan_sha256: str
    expected_generator_sha256: str
    expected_runner_sha256: str
    expected_test_sha256: str
    paired_ref: PairedReference
    image: str = "abacus-v5-contract-check"

    def __post_init__(self) -> None:
        base = _check_non_placeholder("base_commit", self.base_commit)
        if not _COMMIT_RE.match(base):
            raise ValueError(f"base_commit must be a 7-40 char lowercase hex git SHA, got {self.base_commit!r}")
        head = _check_non_placeholder("head_commit", self.head_commit)
        if not _COMMIT_RE.match(head):
            raise ValueError(f"head_commit must be a 7-40 char lowercase hex git SHA, got {self.head_commit!r}")
        _check_non_placeholder("code_commit", self.code_commit)
        _check_non_placeholder("image", self.image)
        img_id = _check_non_placeholder("image_id", self.image_id)
        if not _IMAGE_ID_RE.match(img_id):
            raise ValueError(f"image_id must match sha256:<64 hex chars>, got {self.image_id!r}")
        _check_hex64("plan_sha256", self.plan_sha256)
        _check_hex64("expected_generator_sha256", self.expected_generator_sha256)
        _check_hex64("expected_runner_sha256", self.expected_runner_sha256)
        _check_hex64("expected_test_sha256", self.expected_test_sha256)


@dataclass(frozen=True)
class LeakdownOutputs:
    stages_csv: Path = DEFAULT_STAGES_CSV
    decomposition_csv: Path = DEFAULT_DECOMPOSITION_CSV
    dynamics_csv: Path = DEFAULT_DYNAMICS_CSV
    manifest: Path = DEFAULT_BC_MANIFEST
    predictions: Path = DEFAULT_BC_PREDICTIONS

    def __post_init__(self) -> None:
        resolved = (
            self.stages_csv.resolve(),
            self.decomposition_csv.resolve(),
            self.dynamics_csv.resolve(),
            self.manifest.resolve(),
            self.predictions.resolve(),
        )
        for path in resolved:
            if path in _PROTECTED_OUTPUTS:
                raise ValueError(f"refusing to overwrite protected existing artifact: {path}")
        if len(set(resolved)) != len(resolved):
            raise ValueError("Wave B+C output paths must all be distinct")
        if self.predictions.suffix != ".npz":
            raise ValueError(f"predictions path must end with .npz, got {self.predictions}")


@dataclass(frozen=True)
class BCRunSpec:
    provenance: LeakdownProvenance
    kinds: tuple[str, ...] = PHASE_C_KINDS
    phase_b_kinds: tuple[str, ...] = PHASE_B_KINDS
    seeds: tuple[int, ...] = syn.SEEDS
    cfg: syn.FitConfig = syn.DEFAULT_FIT_CONFIG

    def __post_init__(self) -> None:
        for label, ks in (("kinds", self.kinds), ("phase_b_kinds", self.phase_b_kinds)):
            if not ks:
                raise ValueError(f"{label} must be non-empty")
            if len(set(ks)) != len(ks):
                raise ValueError(f"duplicate {label} are forbidden: {ks!r}")
            for kind in ks:
                if kind not in syn.COEF:
                    raise ValueError(f"unknown fold kind {kind!r}")
        if not set(self.phase_b_kinds).issubset(set(self.kinds)):
            raise ValueError("phase_b_kinds must be a subset of kinds")
        if not self.seeds or any(type(s) is not int for s in self.seeds) or len(set(self.seeds)) != len(self.seeds):
            raise ValueError(f"seeds must be non-empty unique exact integers: {self.seeds!r}")


@dataclass(frozen=True)
class BCVerificationContract:
    expected_decomp_pairs: tuple[tuple[str, int], ...]
    expected_stage_pairs: tuple[tuple[str, int], ...]
    expected_epochs: int = syn.training.EPOCHS
    expected_n_test: int = syn.N_TEST
    expected_y_test_sha256: Mapping[tuple[str, int], str] = MappingProxyType({})
    expected_fold_combined_sha256: Mapping[tuple[str, int], str] = MappingProxyType({})
    paired_predictions_file: Path | None = None
    expected_paired_predictions_sha256: str | None = None


def _check_paired_manifest_fields(
    p_manifest: Mapping[str, object],
    ref_hashes: Mapping[str, str],
    actual_hashes: Mapping[str, str],
    image_id: str,
) -> None:
    if p_manifest.get("status") != "complete":
        raise ValueError(f"A-prime paired manifest must be complete, got {p_manifest.get('status')!r}")
    p_out = p_manifest.get("output_sha256", {})
    if not isinstance(p_out, Mapping) or p_out.get("paired_csv") != ref_hashes["paired_csv_sha256"]:
        raise ValueError("A-prime paired manifest paired_csv hash disagrees with paired.csv")
    if p_out.get("paired_predictions_npz") != ref_hashes["paired_predictions_sha256"]:
        raise ValueError("A-prime paired manifest paired_predictions_npz hash disagrees with archive")
    checks = (
        ("generator_script_sha256", actual_hashes["generator_script_sha256"]),
        ("runner_script_sha256", ref_hashes["paired_helper_sha256"]),
        ("model_source_sha256", _model_source_hashes()),
        ("image_id", image_id),
    )
    for field, expected in checks:
        if p_manifest.get(field) != expected:
            raise ValueError(f"A-prime {field} mismatch: paired={p_manifest.get(field)!r} != current={expected!r}")


def _verify_paired_reference(
    spec: BCRunSpec,
    actual_hashes: Mapping[str, str],
) -> tuple[dict[str, str], dict[tuple[str, int], syn.Fold], dict[str, dict[str, str]]]:
    """Verify A-prime paired manifest/CSV/NPZ hashes, model/image/helper hashes, and all fold fingerprints pre-fit."""
    ref = spec.provenance.paired_ref
    if ref.expected_manifest_sha256 != ref.pinned_manifest_sha256:
        raise ValueError(
            f"A-prime expected_manifest_sha256 does not match pinned manifest: "
            f"{ref.expected_manifest_sha256} != {ref.pinned_manifest_sha256}",
        )
    paired_helper_path = Path(paired.__file__).resolve()
    ref_checks = (
        ("paired_manifest_sha256", ref.manifest_file, ref.pinned_manifest_sha256),
        ("paired_csv_sha256", ref.csv_file, ref.expected_csv_sha256),
        ("paired_predictions_sha256", ref.predictions_file, ref.expected_predictions_sha256),
        ("paired_helper_sha256", paired_helper_path, ref.expected_paired_helper_sha256),
    )
    ref_hashes: dict[str, str] = {}
    for label, path, expected in ref_checks:
        if not path.is_file():
            raise FileNotFoundError(f"A-prime reference file missing: {path}")
        digest = _file_sha256(path)
        if digest != expected:
            raise ValueError(f"A-prime provenance mismatch for {label} ({path}): actual={digest} != expected={expected}")
        ref_hashes[label] = digest

    p_manifest = json.loads(ref.manifest_file.read_text())
    _check_paired_manifest_fields(p_manifest, ref_hashes, actual_hashes, spec.provenance.image_id)

    p_fps = p_manifest.get("fold_fingerprints", {})
    folds: dict[tuple[str, int], syn.Fold] = {}
    fingerprints: dict[str, dict[str, str]] = {}
    with np.load(ref.predictions_file, allow_pickle=False) as p_npz:
        p_keys = set(p_npz.files)
        for kind in spec.kinds:
            for seed in spec.seeds:
                run_key = f"{kind}_seed{seed}"
                fold = syn.make_fold(seed, kind)
                fp = syn.fold_fingerprint(fold)
                if p_fps.get(run_key) != fp:
                    raise ValueError(f"A-prime fold fingerprint mismatch for {run_key}")
                req_keys = {f"{run_key}_{name}" for name in ("y_test", "pred_ols_start", "pred_head_only", "pred_full", "pred_oracle")}
                if not req_keys.issubset(p_keys):
                    raise ValueError(f"A-prime predictions archive missing keys for {run_key}: {sorted(req_keys - p_keys)}")
                folds[(kind, seed)] = fold
                fingerprints[run_key] = fp
    return ref_hashes, folds, fingerprints


def _verify_live_provenance(
    prov: LeakdownProvenance,
    *,
    generator_path: Path,
    runner_path: Path,
    test_path: Path,
) -> tuple[dict[str, str], dict[str, object]]:
    if not prov.plan_file.is_file():
        raise FileNotFoundError(f"plan file missing or unreadable in runner: {prov.plan_file}")
    if not test_path.is_file():
        raise FileNotFoundError(f"required test file missing for provenance hash: {test_path}")

    checks = (
        ("plan_sha256", prov.plan_file, prov.plan_sha256),
        ("generator_script_sha256", generator_path, prov.expected_generator_sha256),
        ("runner_script_sha256", runner_path, prov.expected_runner_sha256),
        ("test_sha256", test_path, prov.expected_test_sha256),
    )
    actual: dict[str, str] = {}
    for label, path, expected in checks:
        digest = _file_sha256(path)
        if digest != expected:
            raise ValueError(f"provenance mismatch for {label} ({path}): actual={digest} != expected={expected}")
        actual[label] = digest

    git_verified = False
    if shutil.which("git") is not None:
        head_proc = subprocess.run(["git", "rev-parse", "HEAD"], cwd=syn.PROJECT, capture_output=True, text=True, check=False)
        base_proc = subprocess.run(["git", "rev-parse", "origin/main"], cwd=syn.PROJECT, capture_output=True, text=True, check=False)
        if head_proc.returncode == 0 and base_proc.returncode == 0:
            if not head_proc.stdout.strip().startswith(prov.head_commit):
                raise ValueError(f"git HEAD mismatch: live={head_proc.stdout.strip()} != expected={prov.head_commit}")
            if not base_proc.stdout.strip().startswith(prov.base_commit):
                raise ValueError(f"git origin/main mismatch: live={base_proc.stdout.strip()} != expected={prov.base_commit}")
            git_verified = True

    return actual, {
        "plan_bytes_verified_in_runner": True,
        "code_and_test_hashes_verified_in_runner": True,
        "git_verified_in_runner": git_verified,
    }


def _reserve_fresh_outputs(outputs: LeakdownOutputs) -> None:
    created: list[Path] = []
    targets = (outputs.manifest, outputs.stages_csv, outputs.decomposition_csv, outputs.dynamics_csv, outputs.predictions)
    try:
        for target in targets:
            target.parent.mkdir(parents=True, exist_ok=True)
            fd = os.open(target, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
            os.close(fd)
            created.append(target)
    except BaseException:
        for target in created:
            target.unlink(missing_ok=True)
        raise


def _atomic_write(target: Path, write_fn: Callable[[object], None], *, mode: str) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode=mode, dir=target.parent, prefix=f".{target.name}.", suffix=".tmp",
            delete=False, newline="" if "b" not in mode else None,
        ) as fh:
            tmp_path = Path(fh.name)
            write_fn(fh)
            fh.flush()
            os.fsync(fh.fileno())
        tmp_path.replace(target)
    except BaseException:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)
        raise


def _atomic_copy(src: Path, dest: Path) -> None:
    _atomic_write(dest, lambda fh: fh.write(src.read_bytes()), mode="wb")  # type: ignore[attr-defined]


def _write_csv(path: Path, rows: Sequence[Mapping[str, object]]) -> None:
    def _dump(fh: object) -> None:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))  # type: ignore[arg-type]
        writer.writeheader()
        writer.writerows(rows)

    _atomic_write(path, _dump, mode="w")


def _write_predictions(path: Path, arrays: Mapping[str, np.ndarray]) -> None:
    _atomic_write(path, lambda fh: np.savez(fh, **arrays), mode="wb")  # type: ignore[arg-type]


def _write_manifest(path: Path, payload: Mapping[str, object]) -> None:
    _atomic_write(path, lambda fh: fh.write(json.dumps(payload, indent=2) + "\n"), mode="w")  # type: ignore[attr-defined]


def _stage_csv_row(rec: StageProbeRecord) -> dict[str, object]:
    return {
        "fold": rec.fold,
        "seed": rec.seed,
        "model_state": rec.model_state,
        "stage": rec.stage,
        "is_control": rec.is_control,
        "mse_stage": rec.mse_stage,
        "mse_ols_start": rec.mse_ols_start,
        "mse_oracle": rec.mse_oracle,
        "ratio_vs_ols_start": rec.ratio_vs_ols_start,
        "delta_vs_ols_start": rec.delta_vs_ols_start,
        "recoverable_share": "" if rec.recoverable_share is None else rec.recoverable_share,
        "recoverable_status": rec.recoverable_status,
        "selected_alpha": "" if rec.selected_alpha is None else rec.selected_alpha,
        "train_loo_mse": "" if rec.train_loo_mse is None else rec.train_loo_mse,
    }


def _decomp_csv_row(rec: DecompositionRecord, seconds: float) -> dict[str, object]:
    m = rec.mses
    return {
        "fold": rec.fold,
        "seed": rec.seed,
        "mse_ols_start": m["C0_ols_start"],
        "mse_head_only": m["C1_head_only"],
        "mse_full": m["C2_full"],
        "mse_g_only": m["C3_g_only"],
        "mse_frozen_head": m["C4_frozen_head"],
        "mse_oracle_head": m["C5_oracle_head"],
        "mse_oracle": m["oracle_exact"],
        "ratio_full_vs_head_only": m["C2_full"] / m["C1_head_only"],
        "ratio_full_vs_ols_start": m["C2_full"] / m["C0_ols_start"],
        "ratio_g_only_vs_ols_start": m["C3_g_only"] / m["C0_ols_start"],
        "ratio_frozen_head_vs_ols_start": m["C4_frozen_head"] / m["C0_ols_start"],
        "ratio_full_vs_frozen_head": m["C2_full"] / m["C4_frozen_head"],
        "ratio_oracle_head_vs_ols_start": m["C5_oracle_head"] / m["C0_ols_start"],
        "ratio_oracle_vs_ols_start": m["oracle_exact"] / m["C0_ols_start"],
        "delta_full_minus_head_only": m["C2_full"] - m["C1_head_only"],
        "delta_full_minus_ols_start": m["C2_full"] - m["C0_ols_start"],
        "delta_full_minus_frozen_head": m["C2_full"] - m["C4_frozen_head"],
        "recoverable_head_only": "" if rec.recoverable["C1_head_only"] is None else rec.recoverable["C1_head_only"],
        "recoverable_full": "" if rec.recoverable["C2_full"] is None else rec.recoverable["C2_full"],
        "recoverable_g_only": "" if rec.recoverable["C3_g_only"] is None else rec.recoverable["C3_g_only"],
        "recoverable_frozen_head": "" if rec.recoverable["C4_frozen_head"] is None else rec.recoverable["C4_frozen_head"],
        "recoverable_oracle_head": "" if rec.recoverable["C5_oracle_head"] is None else rec.recoverable["C5_oracle_head"],
        "recoverable_status": rec.recoverable_status,
        "g_max_head_only": rec.g_test_max_abs["C1_head_only"],
        "g_max_full": rec.g_test_max_abs["C2_full"],
        "g_max_g_only": rec.g_test_max_abs["C3_g_only"],
        "g_max_frozen_head": rec.g_test_max_abs["C4_frozen_head"],
        "init_model_sha256": rec.init_model_sha256,
        "fold_combined_sha256": rec.fold_fingerprint["combined"],
        "seconds": round(seconds, 2),
    }


def _dynamics_csv_row(rec: EpochDynamicsRecord) -> dict[str, object]:
    return {
        "fold": rec.fold,
        "seed": rec.seed,
        "variant": rec.variant,
        "epoch": rec.epoch,
        "train_loss": rec.train_loss,
        "g_train_l2": rec.g_train_l2,
        "g_train_rms": rec.g_train_rms,
        "g_train_abs_mean": rec.g_train_abs_mean,
        "g_test_l2": rec.g_test_l2,
        "g_test_rms": rec.g_test_rms,
        "g_test_abs_mean": rec.g_test_abs_mean,
        "grad_norm_model_decay": rec.grad_norm_model_decay,
        "grad_norm_model_no_decay": rec.grad_norm_model_no_decay,
        "grad_norm_head_decay": rec.grad_norm_head_decay,
        "grad_norm_head_no_decay": rec.grad_norm_head_no_decay,
        "disp_model_decay": rec.disp_model_decay,
        "disp_model_no_decay": rec.disp_model_no_decay,
        "disp_head_decay": rec.disp_head_decay,
        "disp_head_no_decay": rec.disp_head_no_decay,
        "decoder_out_weight_norm": rec.decoder_out_weight_norm,
        "decoder_out_bias_abs": rec.decoder_out_bias_abs,
        "attn_layer1_true_edge_train_mean": rec.attn_layer1_true_edge_train_mean,
        "attn_layer2_true_edge_train_mean": rec.attn_layer2_true_edge_train_mean,
        "attn_layer1_true_edge_test_mean": rec.attn_layer1_true_edge_test_mean,
        "attn_layer2_true_edge_test_mean": rec.attn_layer2_true_edge_test_mean,
    }


def _record_predictions(arrays: dict[str, np.ndarray], res: BCFoldResult) -> None:
    dec = res.decomposition
    prefix = f"{dec.fold}_seed{dec.seed}"
    arrays[f"{prefix}_y_test"] = np.asarray(dec.y_test, dtype=np.float64)
    for key in DECOMPOSITION_PRED_KEYS:
        arrays[f"{prefix}_decomp_{key}"] = np.asarray(dec.predictions[key], dtype=np.float64)
    for st in res.stage_records:
        arrays[f"{prefix}_stage_{st.model_state}_{st.stage}"] = np.asarray(st.pred_test, dtype=np.float64)


def _assert_close(label: str, actual: float, expected: float) -> None:
    if not math.isclose(actual, expected, rel_tol=1e-12, abs_tol=1e-12):
        raise RuntimeError(f"output verification mismatch for {label}: csv={actual!r} vs recomputed={expected!r}")


def _verify_y_test_contract(
    pair: tuple[str, int],
    prefix: str,
    y: np.ndarray,
    contract: BCVerificationContract | None,
) -> None:
    if contract is None:
        return
    if y.shape != (contract.expected_n_test,):
        raise RuntimeError(f"held-out row count mismatch for {prefix}: {y.shape} != ({contract.expected_n_test},)")
    expected_hash = contract.expected_y_test_sha256.get(pair)
    if expected_hash is None:
        raise RuntimeError(f"missing pre-fit y_test hash for {prefix}")
    actual_hash = hashlib.sha256(np.ascontiguousarray(y, dtype=np.float64).tobytes()).hexdigest()
    if actual_hash != expected_hash:
        raise RuntimeError(f"ordered y_test hash mismatch for {prefix}: actual={actual_hash} != prefit={expected_hash}")


def _check_decomp_recoverable(row: Mapping[str, str], pair: tuple[str, int], mses: Mapping[str, float]) -> None:
    prefix = f"{pair[0]}_seed{pair[1]}"
    rec_cols = (
        ("recoverable_head_only", "C1_head_only"),
        ("recoverable_full", "C2_full"),
        ("recoverable_g_only", "C3_g_only"),
        ("recoverable_frozen_head", "C4_frozen_head"),
        ("recoverable_oracle_head", "C5_oracle_head"),
    )
    if pair[0] == "noise":
        if row["recoverable_status"] != "not_applicable_noise" or any(row[col] != "" for col, _ in rec_cols):
            raise RuntimeError(f"noise decomposition row {prefix} must mark recoverable status not_applicable_noise and leave shares blank")
        return
    ols, oracle = mses["C0_ols_start"], mses["oracle_exact"]
    computed = {col: paired.recoverable_share(ols, mses[key], oracle) for col, key in rec_cols}
    if any(v is None for v in computed.values()):
        if row["recoverable_status"] != "undefined_nonpositive_gap" or any(row[col] != "" for col, _ in rec_cols):
            raise RuntimeError(f"non-positive gap decomposition row {prefix} must mark recoverable status undefined")
        return
    if row["recoverable_status"] != "defined":
        raise RuntimeError(f"decomposition recoverable status mismatch for {prefix}: got {row['recoverable_status']!r}")
    for col, expected in computed.items():
        if expected is None:
            raise RuntimeError(f"unexpected undefined recoverable share for {prefix}.{col}")
        _assert_close(f"{prefix}.{col}", float(row[col]), expected)


def _verify_decomp_recoverable_and_meta(
    row: Mapping[str, str],
    pair: tuple[str, int],
    mses: Mapping[str, float],
    contract: BCVerificationContract | None,
) -> None:
    prefix = f"{pair[0]}_seed{pair[1]}"
    if float(row["g_max_head_only"]) != 0.0:
        raise RuntimeError(f"non-zero g_max_head_only for {prefix}: {row['g_max_head_only']}")
    if contract is not None:
        exp_fp = contract.expected_fold_combined_sha256.get(pair)
        if exp_fp is None or row["fold_combined_sha256"] != exp_fp:
            raise RuntimeError(f"fold_combined_sha256 mismatch for {prefix}: csv={row['fold_combined_sha256']!r} != {exp_fp!r}")
    _check_decomp_recoverable(row, pair, mses)


def _verify_single_decomp_row(
    row: Mapping[str, str],
    npz: np.lib.npyio.NpzFile,
    contract: BCVerificationContract | None,
) -> tuple[tuple[str, int], set[str]]:
    pair = (row["fold"], int(row["seed"]))
    prefix = f"{pair[0]}_seed{pair[1]}"
    y_key = f"{prefix}_y_test"
    if y_key not in npz.files:
        raise RuntimeError(f"missing {y_key} in predictions archive")
    used_keys = {y_key}
    y = np.asarray(npz[y_key], dtype=np.float64)
    _verify_y_test_contract(pair, prefix, y, contract)

    mses: dict[str, float] = {}
    preds_by_key: dict[str, np.ndarray] = {}
    for key in DECOMPOSITION_PRED_KEYS:
        arr_key = f"{prefix}_decomp_{key}"
        if arr_key not in npz.files:
            raise RuntimeError(f"missing {arr_key} in predictions archive")
        used_keys.add(arr_key)
        pred = np.asarray(npz[arr_key], dtype=np.float64)
        if pred.shape != y.shape:
            raise RuntimeError(f"forecast shape mismatch for {arr_key}")
        preds_by_key[key] = pred
        mses[key] = _mse(pred, y)

    if not np.allclose(preds_by_key["C5_oracle_head"], preds_by_key["oracle_exact"], rtol=C5_ORACLE_RTOL, atol=C5_ORACLE_ATOL):
        max_abs = float(np.max(np.abs(preds_by_key["C5_oracle_head"] - preds_by_key["oracle_exact"])))
        raise RuntimeError(f"ordered C5_oracle_head vs oracle_exact mismatch for {prefix}: max_abs={max_abs:.6g}")

    checks = {
        "mse_ols_start": mses["C0_ols_start"],
        "mse_head_only": mses["C1_head_only"],
        "mse_full": mses["C2_full"],
        "mse_g_only": mses["C3_g_only"],
        "mse_frozen_head": mses["C4_frozen_head"],
        "mse_oracle_head": mses["C5_oracle_head"],
        "mse_oracle": mses["oracle_exact"],
        "ratio_full_vs_head_only": mses["C2_full"] / mses["C1_head_only"],
        "ratio_full_vs_ols_start": mses["C2_full"] / mses["C0_ols_start"],
        "ratio_g_only_vs_ols_start": mses["C3_g_only"] / mses["C0_ols_start"],
        "ratio_frozen_head_vs_ols_start": mses["C4_frozen_head"] / mses["C0_ols_start"],
        "ratio_full_vs_frozen_head": mses["C2_full"] / mses["C4_frozen_head"],
        "ratio_oracle_head_vs_ols_start": mses["C5_oracle_head"] / mses["C0_ols_start"],
        "ratio_oracle_vs_ols_start": mses["oracle_exact"] / mses["C0_ols_start"],
        "delta_full_minus_head_only": mses["C2_full"] - mses["C1_head_only"],
        "delta_full_minus_ols_start": mses["C2_full"] - mses["C0_ols_start"],
        "delta_full_minus_frozen_head": mses["C2_full"] - mses["C4_frozen_head"],
    }
    for col, expected in checks.items():
        _assert_close(f"{prefix}.{col}", float(row[col]), expected)
    _verify_decomp_recoverable_and_meta(row, pair, mses, contract)
    return pair, used_keys


def _verify_decomp_rows(
    rows: Sequence[dict[str, str]],
    npz: np.lib.npyio.NpzFile,
    contract: BCVerificationContract | None,
) -> tuple[set[tuple[str, int]], set[str]]:
    seen: set[tuple[str, int]] = set()
    used_keys: set[str] = set()
    for row in rows:
        pair, row_keys = _verify_single_decomp_row(row, npz, contract)
        if pair in seen:
            raise RuntimeError(f"duplicate (fold, seed) row in decomposition.csv: {pair!r}")
        seen.add(pair)
        used_keys.update(row_keys)
    return seen, used_keys


def _verify_stage_recoverable_and_meta(
    row: Mapping[str, str],
    st_key: str,
    mses: tuple[float, float, float],
) -> None:
    m_st, m_ols, m_or = mses
    stage = row["stage"]
    if row["is_control"] != str(stage in CONTROL_STAGES):
        raise RuntimeError(f"is_control mismatch for {st_key}: {row['is_control']!r}")
    if stage in RAW_STAGES:
        if row["selected_alpha"] != "" or row["train_loo_mse"] != "":
            raise RuntimeError(f"raw stage {st_key} must leave selected_alpha/train_loo_mse blank")
    elif float(row["selected_alpha"]) not in RIDGE_ALPHAS or not math.isfinite(float(row["train_loo_mse"])):
        raise RuntimeError(f"invalid ridge metadata for {st_key}")
    if row["fold"] == "noise":
        if row["recoverable_share"] != "" or row["recoverable_status"] != "not_applicable_noise":
            raise RuntimeError(f"noise stage row {st_key} must leave recoverable_share blank")
        return
    share = paired.recoverable_share(m_ols, m_st, m_or)
    if share is None:
        if row["recoverable_share"] != "" or row["recoverable_status"] != "undefined_nonpositive_gap":
            raise RuntimeError(f"non-positive gap stage row {st_key} must mark share undefined")
        return
    if row["recoverable_status"] != "defined":
        raise RuntimeError(f"stage recoverable status mismatch for {st_key}: got {row['recoverable_status']!r}")
    _assert_close(f"{st_key}.recoverable_share", float(row["recoverable_share"]), share)


def _verify_stage_rows(
    rows: Sequence[dict[str, str]],
    npz: np.lib.npyio.NpzFile,
) -> tuple[set[tuple[str, int, str, str]], set[tuple[str, int]], set[str]]:
    seen_entries: set[tuple[str, int, str, str]] = set()
    seen_pairs: set[tuple[str, int]] = set()
    used_keys: set[str] = set()
    for row in rows:
        pair = (row["fold"], int(row["seed"]))
        entry = (pair[0], pair[1], row["model_state"], row["stage"])
        if entry in seen_entries:
            raise RuntimeError(f"duplicate stage row: {entry!r}")
        seen_entries.add(entry)
        seen_pairs.add(pair)
        prefix = f"{pair[0]}_seed{pair[1]}"
        y = np.asarray(npz[f"{prefix}_y_test"], dtype=np.float64)
        p_ols = np.asarray(npz[f"{prefix}_decomp_C0_ols_start"], dtype=np.float64)
        p_oracle = np.asarray(npz[f"{prefix}_decomp_oracle_exact"], dtype=np.float64)
        st_key = f"{prefix}_stage_{row['model_state']}_{row['stage']}"
        if st_key not in npz.files:
            raise RuntimeError(f"missing {st_key} in predictions archive")
        used_keys.add(st_key)
        p_st = np.asarray(npz[st_key], dtype=np.float64)
        if p_st.shape != y.shape:
            raise RuntimeError(f"stage forecast shape mismatch for {st_key}")
        m_st, m_ols, m_or = _mse(p_st, y), _mse(p_ols, y), _mse(p_oracle, y)
        _assert_close(f"{st_key}.mse_stage", float(row["mse_stage"]), m_st)
        _assert_close(f"{st_key}.mse_ols_start", float(row["mse_ols_start"]), m_ols)
        _assert_close(f"{st_key}.mse_oracle", float(row["mse_oracle"]), m_or)
        _assert_close(f"{st_key}.ratio_vs_ols_start", float(row["ratio_vs_ols_start"]), m_st / m_ols)
        _assert_close(f"{st_key}.delta_vs_ols_start", float(row["delta_vs_ols_start"]), m_st - m_ols)
        _verify_stage_recoverable_and_meta(row, st_key, (m_st, m_ols, m_or))
    return seen_entries, seen_pairs, used_keys


def _verify_stage_forecast_identities(
    stage_pairs: set[tuple[str, int]],
    npz: np.lib.npyio.NpzFile,
) -> None:
    """Enforce ordered forecast identities: B8_trained=C2, B8_untrained=C0, B7_untrained_raw=C0, B0=oracle."""
    for fold, seed in sorted(stage_pairs):
        prefix = f"{fold}_seed{seed}"
        c0 = np.asarray(npz[f"{prefix}_decomp_C0_ols_start"], dtype=np.float64)
        c2 = np.asarray(npz[f"{prefix}_decomp_C2_full"], dtype=np.float64)
        oracle = np.asarray(npz[f"{prefix}_decomp_oracle_exact"], dtype=np.float64)
        b8_tr = np.asarray(npz[f"{prefix}_stage_trained_B8_forecast"], dtype=np.float64)
        b8_un = np.asarray(npz[f"{prefix}_stage_untrained_B8_forecast"], dtype=np.float64)
        b7_un = np.asarray(npz[f"{prefix}_stage_untrained_B7_g_cpi_raw"], dtype=np.float64)
        b0_tr = np.asarray(npz[f"{prefix}_stage_trained_B0_oracle_residual_control"], dtype=np.float64)
        b0_un = np.asarray(npz[f"{prefix}_stage_untrained_B0_oracle_residual_control"], dtype=np.float64)
        b1_tr = np.asarray(npz[f"{prefix}_stage_trained_B1_input"], dtype=np.float64)
        b1_un = np.asarray(npz[f"{prefix}_stage_untrained_B1_input"], dtype=np.float64)
        if not np.array_equal(b8_tr, c2):
            raise RuntimeError(f"ordered forecast identity failed: {prefix} trained B8_forecast != C2_full")
        if not np.array_equal(b8_un, c0):
            raise RuntimeError(f"ordered forecast identity failed: {prefix} untrained B8_forecast != C0_ols_start")
        if not np.array_equal(b7_un, c0):
            raise RuntimeError(f"ordered forecast identity failed: {prefix} untrained B7_g_cpi_raw != C0_ols_start")
        if not np.allclose(b0_tr, oracle, rtol=1e-10, atol=1e-10) or not np.array_equal(b0_tr, b0_un):
            raise RuntimeError(f"ordered forecast identity failed: {prefix} B0_oracle_residual_control != oracle_exact")
        if not np.array_equal(b1_tr, b1_un):
            raise RuntimeError(f"ordered forecast identity failed: {prefix} trained B1_input != untrained B1_input")


def _verify_paired_forecast_parity(
    decomp_pairs: set[tuple[str, int]],
    npz: np.lib.npyio.NpzFile,
    contract: BCVerificationContract,
) -> None:
    """Verify ordered C0, C1, C2, oracle_exact, and y_test vectors match A-prime paired-predictions.npz."""
    if contract.paired_predictions_file is None or contract.expected_paired_predictions_sha256 is None:
        return
    actual_sha = _file_sha256(contract.paired_predictions_file)
    if actual_sha != contract.expected_paired_predictions_sha256:
        raise RuntimeError(f"A-prime paired-predictions.npz hash changed before completion: {actual_sha}")
    vector_map = (
        ("y_test", "y_test"),
        ("decomp_C0_ols_start", "pred_ols_start"),
        ("decomp_C1_head_only", "pred_head_only"),
        ("decomp_C2_full", "pred_full"),
        ("decomp_oracle_exact", "pred_oracle"),
    )
    with np.load(contract.paired_predictions_file, allow_pickle=False) as p_npz:
        for fold, seed in sorted(decomp_pairs):
            prefix = f"{fold}_seed{seed}"
            for bc_suffix, p_suffix in vector_map:
                bc_vec = np.asarray(npz[f"{prefix}_{bc_suffix}"], dtype=np.float64)
                p_vec = np.asarray(p_npz[f"{prefix}_{p_suffix}"], dtype=np.float64)
                if not np.array_equal(bc_vec, p_vec):
                    raise RuntimeError(f"A-prime ordered forecast mismatch for {prefix}_{bc_suffix} vs {p_suffix}")


def _verify_dynamics_rows(
    rows: Sequence[dict[str, str]],
    contract: BCVerificationContract | None,
) -> set[tuple[str, int, str, int]]:
    seen_entries: set[tuple[str, int, str, int]] = set()
    for row in rows:
        entry = (row["fold"], int(row["seed"]), row["variant"], int(row["epoch"]))
        if entry in seen_entries:
            raise RuntimeError(f"duplicate dynamics row: {entry!r}")
        seen_entries.add(entry)
        for col, val in row.items():
            if col in ("fold", "seed", "variant", "epoch"):
                continue
            if not math.isfinite(float(val)):
                raise RuntimeError(f"non-finite dynamics metric {col} for {entry}")
    if contract is not None:
        expected_dyn = {
            (fold, seed, variant, ep)
            for fold, seed in contract.expected_decomp_pairs
            for variant in DYNAMICS_VARIANTS
            for ep in range(1, contract.expected_epochs + 1)
        }
        if seen_entries != expected_dyn:
            missing = sorted(expected_dyn - seen_entries)[:5]
            extra = sorted(seen_entries - expected_dyn)[:5]
            raise RuntimeError(f"dynamics identity set mismatch: missing={missing}, extra={extra}")
    return seen_entries


def verify_bc_outputs(
    outputs: LeakdownOutputs,
    contract: BCVerificationContract | None = None,
) -> dict[str, int]:
    """Reload CSVs/NPZ and audit all MSEs, exact identity sets, forecast identities, and A-prime parity."""
    with outputs.decomposition_csv.open(newline="") as fh:
        decomp_rows = list(csv.DictReader(fh))
    with outputs.stages_csv.open(newline="") as fh:
        stage_rows = list(csv.DictReader(fh))
    with outputs.dynamics_csv.open(newline="") as fh:
        dyn_rows = list(csv.DictReader(fh))
    if not decomp_rows or not stage_rows or not dyn_rows:
        raise RuntimeError("Wave B+C CSV outputs must be non-empty")

    with np.load(outputs.predictions, allow_pickle=False) as npz:
        decomp_pairs, used_decomp = _verify_decomp_rows(decomp_rows, npz, contract)
        stage_entries, stage_pairs, used_stage = _verify_stage_rows(stage_rows, npz)
        used = used_decomp | used_stage
        if set(npz.files) != used:
            extra = sorted(set(npz.files) - used)
            raise RuntimeError(f"unexpected keys in bc-predictions archive: {extra}")
        if contract is not None:
            req_decomp = set(contract.expected_decomp_pairs)
            req_stage_entries = {
                (fold, seed, mode, stage)
                for fold, seed in contract.expected_stage_pairs
                for mode in ("trained", "untrained")
                for stage in ALL_STAGES
            }
            if decomp_pairs != req_decomp:
                raise RuntimeError(f"decomposition (fold, seed) set mismatch: {sorted(decomp_pairs)} != {sorted(req_decomp)}")
            if stage_entries != req_stage_entries:
                missing = sorted(req_stage_entries - stage_entries)[:5]
                extra = sorted(stage_entries - req_stage_entries)[:5]
                raise RuntimeError(f"stage identity set mismatch: missing={missing}, extra={extra}")
        _verify_stage_forecast_identities(stage_pairs, npz)
        if contract is not None:
            _verify_paired_forecast_parity(decomp_pairs, npz, contract)

    _verify_dynamics_rows(dyn_rows, contract)
    return {"decomposition": len(decomp_rows), "stages": len(stage_rows), "dynamics": len(dyn_rows)}


def _generation_paths(outputs: LeakdownOutputs, generation: int) -> tuple[Path, Path, Path, Path]:
    return (
        outputs.stages_csv.parent / f".{outputs.stages_csv.name}.gen{generation:03d}.csv",
        outputs.decomposition_csv.parent / f".{outputs.decomposition_csv.name}.gen{generation:03d}.csv",
        outputs.dynamics_csv.parent / f".{outputs.dynamics_csv.name}.gen{generation:03d}.csv",
        outputs.predictions.parent / f".{outputs.predictions.name}.gen{generation:03d}.npz",
    )


@dataclass(frozen=True)
class _CheckpointState:
    stage_rows: Sequence[Mapping[str, object]]
    decomp_rows: Sequence[Mapping[str, object]]
    dyn_rows: Sequence[Mapping[str, object]]
    pred_arrays: Mapping[str, np.ndarray]


def _commit_generation(
    outputs: LeakdownOutputs,
    manifest: dict[str, object],
    state: _CheckpointState,
    prev_gen: tuple[Path, Path, Path, Path] | None,
) -> tuple[Path, Path, Path, Path]:
    generation = len(state.decomp_rows)
    gen_paths = _generation_paths(outputs, generation)
    gen_stages, gen_decomp, gen_dyn, gen_npz = gen_paths
    try:
        if state.stage_rows:
            _write_csv(gen_stages, state.stage_rows)
        else:
            _atomic_write(gen_stages, lambda fh: fh.write(""), mode="w")  # type: ignore[attr-defined]
        _write_csv(gen_decomp, state.decomp_rows)
        _write_csv(gen_dyn, state.dyn_rows)
        _write_predictions(gen_npz, state.pred_arrays)
        gen_hashes = {
            "stages_csv": _file_sha256(gen_stages),
            "decomposition_csv": _file_sha256(gen_decomp),
            "dynamics_csv": _file_sha256(gen_dyn),
            "bc_predictions_npz": _file_sha256(gen_npz),
        }
        candidate = {
            **manifest,
            "completed_runs": generation,
            "checkpoint_generation": generation,
            "checkpoint_files": {
                "stages_csv": gen_stages.name,
                "decomposition_csv": gen_decomp.name,
                "dynamics_csv": gen_dyn.name,
                "bc_predictions_npz": gen_npz.name,
            },
            "output_sha256": gen_hashes,
        }
        _write_manifest(outputs.manifest, candidate)
        manifest.update(candidate)
    except BaseException:
        for path in gen_paths:
            path.unlink(missing_ok=True)
        raise
    if prev_gen is not None:
        for path in prev_gen:
            path.unlink(missing_ok=True)
    return gen_paths


def _promote_generation(
    outputs: LeakdownOutputs,
    committed: tuple[Path, Path, Path, Path] | None,
) -> tuple[Path, Path, Path, Path]:
    if committed is None:
        raise RuntimeError("no Wave B+C generation committed")
    _atomic_copy(committed[0], outputs.stages_csv)
    _atomic_copy(committed[1], outputs.decomposition_csv)
    _atomic_copy(committed[2], outputs.dynamics_csv)
    _atomic_copy(committed[3], outputs.predictions)
    return committed


def _initial_manifest(
    spec: BCRunSpec,
    hashes: Mapping[str, str],
    verification: Mapping[str, object],
    fingerprints: dict[str, dict[str, str]],
) -> dict[str, object]:
    cfg, prov = spec.cfg, spec.provenance
    return {
        "experiment": "Amendment A Wave B+C: stage leak-down probes, dynamics, and head-vs-g decomposition",
        "status": "running",
        "started_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "finished_utc": None,
        "interrupted_utc": None,
        "error": None,
        "elapsed_seconds_total": None,
        "completed_runs": 0,
        "expected_runs": len(spec.kinds) * len(spec.seeds),
        "checkpoint_generation": 0,
        "checkpoint_files": {},
        "current_run": None,
        "branch": "diag/d066-leakdown",
        "base_commit": prov.base_commit,
        "head_commit": prov.head_commit,
        "code_commit": prov.code_commit,
        "plan_file": str(prov.plan_file),
        "plan_sha256": hashes["plan_sha256"],
        "baseline_generator_sha256": paired.BASELINE_GENERATOR_SHA256,
        "generator_script_sha256": hashes["generator_script_sha256"],
        "paired_helper_sha256": hashes["paired_helper_sha256"],
        "runner_script_sha256": hashes["runner_script_sha256"],
        "test_sha256": hashes["test_sha256"],
        "paired_reference_sha256": {
            "pinned_manifest_sha256": prov.paired_ref.pinned_manifest_sha256,
            "paired_manifest_json": hashes["paired_manifest_sha256"],
            "paired_csv": hashes["paired_csv_sha256"],
            "paired_predictions_npz": hashes["paired_predictions_sha256"],
        },
        "paired_parity_verified": False,
        "audit_row_counts": {},
        "model_source_sha256": _model_source_hashes(),
        "provenance_verification": dict(verification),
        "image": prov.image,
        "image_id": prov.image_id,
        "torch": torch.__version__,
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "python": platform.python_version(),
        "device": "cpu",
        "threads": torch.get_num_threads(),
        "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
        "config": {
            "B": syn.B, "T": syn.T, "N": syn.N, "H": syn.H, "N_TEST": syn.N_TEST,
            "FEATURES": syn.FEATURES, "HORIZON": syn.HORIZON,
            "epochs": cfg.epochs, "lr": cfg.lr, "weight_decay": cfg.weight_decay,
            "linear_head_lr_ratio": training.LINEAR_HEAD_LR_RATIO,
            "linear_head_weight_decay": training.LINEAR_HEAD_WEIGHT_DECAY,
            "dropout": cfg.dropout, "hidden": cfg.hidden,
            "ridge_alphas": list(RIDGE_ALPHAS),
            "primary_stage_path": list(PRIMARY_STAGE_PATH),
            "c5_oracle_rtol": C5_ORACLE_RTOL,
            "c5_oracle_atol": C5_ORACLE_ATOL,
            "loocv_note": (
                "Analytic LOOCV squared error is conditional on the fixed training-set representation "
                "and fixed train-only standardization; held-out test rows evaluate the complete pipeline."
            ),
        },
        "folds": list(spec.kinds),
        "phase_b_folds": list(spec.phase_b_kinds),
        "seeds": list(spec.seeds),
        "fold_fingerprints": fingerprints,
        "output_sha256": {},
        "summary": {},
        "real_data_read": False,
        "historical_d066_match_claimed": False,
    }


def run_bc(
    outputs: LeakdownOutputs,
    log: Callable[[str], None],
    spec: BCRunSpec,
    *,
    test_path: Path | None = None,
) -> list[BCFoldResult]:
    """Run Wave B+C grid with live provenance and A-prime parity checks, atomic checkpoints, and full audit."""
    hashes, verification = _verify_live_provenance(
        spec.provenance,
        generator_path=Path(syn.__file__).resolve(),
        runner_path=Path(__file__).resolve(),
        test_path=DEFAULT_BC_TEST_PATH if test_path is None else test_path,
    )
    paired_hashes, prebuilt_folds, fingerprints = _verify_paired_reference(spec, hashes)
    all_hashes = {**hashes, **paired_hashes}
    verification["paired_reference_verified_prefit"] = True
    _reserve_fresh_outputs(outputs)

    prefit_y_hashes = {pair: fingerprints[f"{pair[0]}_seed{pair[1]}"]["y_test"] for pair in prebuilt_folds}
    prefit_combined_hashes = {pair: fingerprints[f"{pair[0]}_seed{pair[1]}"]["combined"] for pair in prebuilt_folds}
    manifest = _initial_manifest(spec, all_hashes, verification, fingerprints)
    _write_manifest(outputs.manifest, manifest)

    t0 = time.monotonic()
    results: list[BCFoldResult] = []
    stage_rows: list[dict[str, object]] = []
    decomp_rows: list[dict[str, object]] = []
    dyn_rows: list[dict[str, object]] = []
    pred_arrays: dict[str, np.ndarray] = {}
    committed: tuple[Path, Path, Path, Path] | None = None
    phase_b_set = set(spec.phase_b_kinds)
    try:
        for kind in spec.kinds:
            for seed in spec.seeds:
                fold = prebuilt_folds[(kind, seed)]
                run_key = f"{kind}_seed{seed}"
                manifest["current_run"] = run_key
                _write_manifest(outputs.manifest, manifest)

                t_seed = time.monotonic()
                res = fit_bc_fold(fold, seed, spec.cfg, run_phase_b=kind in phase_b_set)
                dt = time.monotonic() - t_seed
                results.append(res)
                _record_predictions(pred_arrays, res)
                decomp_rows.append(_decomp_csv_row(res.decomposition, dt))
                stage_rows.extend(_stage_csv_row(r) for r in res.stage_records)
                dyn_rows.extend(_dynamics_csv_row(d) for d in res.dynamics)
                committed = _commit_generation(
                    outputs,
                    manifest,
                    _CheckpointState(stage_rows, decomp_rows, dyn_rows, pred_arrays),
                    committed,
                )
                ratio = res.decomposition.mses["C2_full"] / res.decomposition.mses["C1_head_only"]
                log(f"bc {kind} seed {seed} full/head={ratio:.4f} stages={len(res.stage_records)} elapsed={dt:.1f}s")

        promoted = _promote_generation(outputs, committed)
        contract = BCVerificationContract(
            expected_decomp_pairs=tuple((k, s) for k in spec.kinds for s in spec.seeds),
            expected_stage_pairs=tuple((k, s) for k in spec.phase_b_kinds for s in spec.seeds),
            expected_epochs=spec.cfg.epochs,
            expected_n_test=syn.N_TEST,
            expected_y_test_sha256=prefit_y_hashes,
            expected_fold_combined_sha256=prefit_combined_hashes,
            paired_predictions_file=spec.provenance.paired_ref.predictions_file,
            expected_paired_predictions_sha256=spec.provenance.paired_ref.expected_predictions_sha256,
        )
        row_counts = verify_bc_outputs(outputs, contract)
        all_stage_records = [r for res in results for r in res.stage_records]
        final_manifest = {
            **manifest,
            "current_run": None,
            "paired_parity_verified": True,
            "audit_row_counts": row_counts,
            "checkpoint_files": {
                "stages_csv": outputs.stages_csv.name,
                "decomposition_csv": outputs.decomposition_csv.name,
                "dynamics_csv": outputs.dynamics_csv.name,
                "bc_predictions_npz": outputs.predictions.name,
            },
            "output_sha256": {
                "stages_csv": _file_sha256(outputs.stages_csv),
                "decomposition_csv": _file_sha256(outputs.decomposition_csv),
                "dynamics_csv": _file_sha256(outputs.dynamics_csv),
                "bc_predictions_npz": _file_sha256(outputs.predictions),
            },
            "status": "complete",
            "finished_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "elapsed_seconds_total": round(time.monotonic() - t0, 2),
            "summary": summarize_bc([r.decomposition for r in results], all_stage_records),
        }
        _write_manifest(outputs.manifest, final_manifest)
        manifest.update(final_manifest)
        for path in promoted:
            path.unlink(missing_ok=True)
    except BaseException as exc:
        manifest["status"] = "interrupted"
        manifest["interrupted_utc"] = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
        manifest["elapsed_seconds_total"] = round(time.monotonic() - t0, 2)
        manifest["error"] = f"{type(exc).__name__}: {exc}"
        _write_manifest(outputs.manifest, manifest)
        raise
    return results


def _log(message: str) -> None:
    sys.stdout.write(message + "\n")
    sys.stdout.flush()


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Amendment A Wave B+C leak-down probe and decomposition runner",
        allow_abbrev=False,
    )
    parser.add_argument("--out-stages", type=Path, default=DEFAULT_STAGES_CSV)
    parser.add_argument("--out-decomposition", type=Path, default=DEFAULT_DECOMPOSITION_CSV)
    parser.add_argument("--out-dynamics", type=Path, default=DEFAULT_DYNAMICS_CSV)
    parser.add_argument("--out-manifest", type=Path, default=DEFAULT_BC_MANIFEST)
    parser.add_argument("--out-predictions", type=Path, default=DEFAULT_BC_PREDICTIONS)
    parser.add_argument("--kinds", nargs="+", default=list(PHASE_C_KINDS))
    parser.add_argument("--phase-b-kinds", nargs="+", default=list(PHASE_B_KINDS))
    parser.add_argument("--seeds", nargs="+", type=int, default=list(syn.SEEDS))
    parser.add_argument("--base-commit", required=True)
    parser.add_argument("--head-commit", required=True)
    parser.add_argument("--code-commit", required=True)
    parser.add_argument("--image", default="abacus-v5-contract-check")
    parser.add_argument("--image-id", required=True)
    parser.add_argument("--plan-file", type=Path, required=True)
    parser.add_argument("--plan-sha256", required=True)
    parser.add_argument("--expected-generator-sha256", required=True)
    parser.add_argument("--expected-runner-sha256", required=True)
    parser.add_argument("--expected-test-sha256", required=True)
    parser.add_argument("--paired-manifest", type=Path, required=True)
    parser.add_argument("--paired-csv", type=Path, required=True)
    parser.add_argument("--paired-predictions", type=Path, required=True)
    parser.add_argument("--expected-paired-manifest-sha256", required=True)
    parser.add_argument("--expected-paired-csv-sha256", required=True)
    parser.add_argument("--expected-paired-predictions-sha256", required=True)
    parser.add_argument("--expected-paired-helper-sha256", required=True)
    args = parser.parse_args(argv)

    outputs = LeakdownOutputs(
        stages_csv=args.out_stages,
        decomposition_csv=args.out_decomposition,
        dynamics_csv=args.out_dynamics,
        manifest=args.out_manifest,
        predictions=args.out_predictions,
    )
    spec = BCRunSpec(
        provenance=LeakdownProvenance(
            base_commit=args.base_commit,
            head_commit=args.head_commit,
            code_commit=args.code_commit,
            image=args.image,
            image_id=args.image_id,
            plan_file=args.plan_file,
            plan_sha256=args.plan_sha256,
            expected_generator_sha256=args.expected_generator_sha256,
            expected_runner_sha256=args.expected_runner_sha256,
            expected_test_sha256=args.expected_test_sha256,
            paired_ref=PairedReference(
                manifest_file=args.paired_manifest,
                csv_file=args.paired_csv,
                predictions_file=args.paired_predictions,
                expected_manifest_sha256=args.expected_paired_manifest_sha256,
                expected_csv_sha256=args.expected_paired_csv_sha256,
                expected_predictions_sha256=args.expected_paired_predictions_sha256,
                expected_paired_helper_sha256=args.expected_paired_helper_sha256,
            ),
        ),
        kinds=tuple(args.kinds),
        phase_b_kinds=tuple(args.phase_b_kinds),
        seeds=tuple(args.seeds),
    )
    syn.configure_cpu()
    run_bc(outputs, _log, spec)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
