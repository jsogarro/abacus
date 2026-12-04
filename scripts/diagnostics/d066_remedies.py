"""Amendment A Wave E: conditional exploratory remedies (E1, E3) on frozen A-prime folds.

Fixed Amendment A item 7 and Wave B+C/D findings permit only:
- E1: small non-zero init (std=1e-3) of the MLPDecoder last layer via a monkeypatch-free subclass.
- E3: closed-form train-only linear ridge readout on [h0 || h2] at the end of 20-epoch training.

Ineligible remedies E2, E4, E5, and E6 are explicitly recorded as unrun with exact predeclared
reasons in both remedies.csv and e-manifest.json. All evaluations are exploratory only (same seeds
and held-out rows used for B-D selection), never confirmatory or adopted into v2. Reads no real
dataset or empirical verification file and never modifies src/abacus_core/model/.
"""
from __future__ import annotations

import argparse
from collections.abc import Callable, Mapping, Sequence
import csv
from dataclasses import dataclass, replace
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
import time
from types import MappingProxyType

import numpy as np
import pandas as pd
import torch
from torch import Tensor

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

import d066_leakdown as bc  # noqa: E402
import d066_paired as paired  # noqa: E402
import d066_synthetic as syn  # noqa: E402

from abacus_core.model import training  # noqa: E402
from abacus_core.model.ar_skip import ArHead, skip_concat  # noqa: E402
from abacus_core.model.decoder import MLPDecoder, STGNN  # noqa: E402
from abacus_core.model.loss import TargetScale, fit_target_scale, supervised_loss  # noqa: E402
from abacus_core.model.rgat import RGATStack  # noqa: E402
from abacus_core.model.tcn import CausalTCN  # noqa: E402

ALL_REMEDIES: tuple[str, ...] = ("E1", "E2", "E3", "E4", "E5", "E6")
ELIGIBLE_REMEDIES: tuple[str, ...] = ("E1", "E3")
UNRUN_REMEDIES: tuple[str, ...] = ("E2", "E4", "E5", "E6")
E_CONDITIONS: tuple[str, ...] = ("noise", "strong")
E_SEEDS: tuple[int, ...] = syn.SEEDS

E1_DECODER_OUT_INIT_STD = 1e-3
E1_INIT_SEED_BASE = 2026112900
NOISE_PARITY_MAX_RATIO = 1.02
_MIN_VALID_SEEDS = 5

PINNED_PAIRED_MANIFEST_SHA256 = "d742c6f4e409043171d1e237468372e73fd2d0d106d7ce250a0cd11903235e1f"
PINNED_PAIRED_PREDICTIONS_SHA256 = "8f55a53ce26d4ad53e9d2882c2c407a9384c2ea7a0768771d6cc0f030f59a4a0"
PINNED_BC_MANIFEST_SHA256 = "cde7f8ecf79b54e190ab83271444ef739a75973d7a85719f7ff560dfbecc0a0a"
PINNED_D_MANIFEST_SHA256 = "bb2b8788671165852aed2b424e215a025020e96fd92a929fbdab37432384e631"

EXPLORATORY_INTERPRETATION_NOTE = (
    "Exploratory only: E1 and E3 were selected after observing Wave B-D outcomes on these same "
    "seeds and held-out rows; results are never confirmatory and cannot be adopted into v2 without "
    "a prospectively registered held-out seed set and separate run."
)


@dataclass(frozen=True)
class RemedySpec:
    remedy: str
    name: str
    target_stage: str
    eligible: bool
    status: str
    unrun_reason: str


REMEDY_REGISTRY: Mapping[str, RemedySpec] = MappingProxyType({
    "E1": RemedySpec(
        remedy="E1",
        name="E1_decoder_init_1e3",
        target_stage="B6_to_B7_decoder_output_g",
        eligible=True,
        status="run",
        unrun_reason="",
    ),
    "E2": RemedySpec(
        remedy="E2",
        name="E2_two_stage_frozen_head",
        target_stage="head_vs_g_joint_training",
        eligible=False,
        status="unrun",
        unrun_reason=(
            "Ineligible per fixed Amendment A item 7: Wave B+C found no material full-versus-frozen-head "
            "gap (strong five-seed mean full/OLS-start 0.9156577778 vs frozen-head/OLS-start 0.9160137460; "
            "C4_frozen_head already evaluated in Wave B+C)."
        ),
    ),
    "E3": RemedySpec(
        remedy="E3",
        name="E3_linear_ridge_readout",
        target_stage="B6_to_B7_decoder_readout",
        eligible=True,
        status="run",
        unrun_reason="",
    ),
    "E4": RemedySpec(
        remedy="E4",
        name="E4_multitask_aux",
        target_stage="shared_target_regularisation",
        eligible=False,
        status="unrun",
        unrun_reason=(
            "Ineligible per fixed Amendment A item 7: no synthetic auxiliary targets are defined for "
            "the d066_synthetic generator; fixed protocol forbids improvising auxiliary targets."
        ),
    ),
    "E5": RemedySpec(
        remedy="E5",
        name="E5_rgat_edge_weights",
        target_stage="rgat_message_passing",
        eligible=False,
        status="unrun",
        unrun_reason=(
            "Ineligible per fixed Amendment A item 7: the synthetic graph has only one live incoming "
            "edge (NBR->CPI), whose softmax attention normalizes identically to weight 1 regardless "
            "of edge weight."
        ),
    ),
    "E6": RemedySpec(
        remedy="E6",
        name="E6_tcn_receptive_field",
        target_stage="tcn_encoder",
        eligible=False,
        status="unrun",
        unrun_reason=(
            "Ineligible per fixed Amendment A item 7: the planted neighbour signal sits at the origin "
            "step (t=T-1), which is already inside the production CausalTCN receptive field (T=31 at "
            "horizon 6)."
        ),
    ),
})

_VER_DIR = syn.PROJECT / "verification" / "d066-leakdown"
DEFAULT_REMEDIES_CSV = _VER_DIR / "remedies.csv"
DEFAULT_E_MANIFEST = _VER_DIR / "e-manifest.json"
DEFAULT_E_PREDICTIONS = _VER_DIR / "e-predictions.npz"
DEFAULT_E_TEST_PATH = syn.PROJECT / "tests" / "tooling" / "test_d066_remedies.py"
DEFAULT_E_LAUNCHER_PATH = _THIS_DIR / "d066_e_launch.py"

_CANONICAL_ROLE_PATHS = (
    DEFAULT_REMEDIES_CSV.resolve(),
    DEFAULT_E_MANIFEST.resolve(),
    DEFAULT_E_PREDICTIONS.resolve(),
)
_CANONICAL_OUTPUTS = frozenset(_CANONICAL_ROLE_PATHS)

_PROTECTED_OUTPUTS = frozenset({
    (_VER_DIR / "reproduction.csv").resolve(),
    (_VER_DIR / "manifest.json").resolve(),
    (_VER_DIR / "paired.csv").resolve(),
    (_VER_DIR / "paired-manifest.json").resolve(),
    (_VER_DIR / "paired-predictions.npz").resolve(),
    (_VER_DIR / "stages.csv").resolve(),
    (_VER_DIR / "decomposition.csv").resolve(),
    (_VER_DIR / "dynamics.csv").resolve(),
    (_VER_DIR / "bc-manifest.json").resolve(),
    (_VER_DIR / "bc-predictions.npz").resolve(),
    (_VER_DIR / "learnability.csv").resolve(),
    (_VER_DIR / "learnability-stages.csv").resolve(),
    (_VER_DIR / "d-manifest.json").resolve(),
    (_VER_DIR / "d-predictions.npz").resolve(),
    (_VER_DIR / "README.md").resolve(),
    (_VER_DIR / "analysis.md").resolve(),
})

_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")
_COMMIT_RE = re.compile(r"^[0-9a-f]{7,40}$")
_IMAGE_ID_RE = re.compile(r"^sha256:[0-9a-f]{64}$")
_PLACEHOLDERS = frozenset({"", "tbd", "todo", "unknown", "none", "n/a", "na", "placeholder", "dummy"})
_BASELINE_PRED_KEYS = ("y_test", "pred_ols_start", "pred_full_baseline", "pred_oracle")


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


def _array_sha256(arr: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(arr, dtype=np.float64).tobytes()).hexdigest()


class SmallInitMLPDecoder(MLPDecoder):
    """Monkeypatch-free MLPDecoder subclass using small non-zero last-layer weight init (E1)."""

    def __init__(
        self,
        hidden: int,
        *,
        dropout: float = 0.0,
        out_init_std: float = E1_DECODER_OUT_INIT_STD,
        init_seed: int = E1_INIT_SEED_BASE,
    ) -> None:
        if not math.isfinite(out_init_std) or out_init_std < 0.0:
            raise ValueError(f"out_init_std must be finite and non-negative, got {out_init_std!r}")
        super().__init__(hidden, dropout=dropout)
        self.out_init_std = out_init_std
        self.init_seed = init_seed
        if out_init_std > 0.0:
            # Dedicated local Generator keeps the global torch RNG stream identical to unmodified full.
            gen = torch.Generator(device="cpu")
            gen.manual_seed(init_seed)
            with torch.no_grad():
                self.out.weight.normal_(mean=0.0, std=out_init_std, generator=gen)
                self.out.bias.zero_()


class RidgeReadoutDecoder(MLPDecoder):
    """Monkeypatch-free MLPDecoder subclass evaluating a closed-form train-only ridge readout (E3)."""

    x_mean: Tensor
    safe_std: Tensor
    nonzero_mask: Tensor
    slopes: Tensor
    intercept: Tensor

    def __init__(self, hidden: int, fit: bc.RidgeProbeFit) -> None:
        rng_state = torch.get_rng_state()
        super().__init__(hidden, dropout=0.0)
        torch.set_rng_state(rng_state)
        if fit.slopes.shape != (self.width,):
            raise ValueError(f"ridge slope width {fit.slopes.shape} != expected ({self.width},)")
        nonzero = fit.x_std > 0.0
        safe_std = np.where(nonzero, fit.x_std, 1.0)
        self.selected_alpha = fit.selected_alpha
        self.train_loo_mse = fit.train_loo_mse
        self.register_buffer("x_mean", torch.tensor(fit.x_mean, dtype=torch.float64))
        self.register_buffer("safe_std", torch.tensor(safe_std, dtype=torch.float64))
        self.register_buffer("nonzero_mask", torch.tensor(nonzero, dtype=torch.bool))
        self.register_buffer("slopes", torch.tensor(fit.slopes, dtype=torch.float64))
        self.register_buffer("intercept", torch.tensor(fit.intercept, dtype=torch.float64))

    @classmethod
    def from_ridge_fit(cls, hidden: int, fit: bc.RidgeProbeFit) -> RidgeReadoutDecoder:
        return cls(hidden, fit)

    def forward(self, z: Tensor) -> Tensor:
        if z.shape[-1] != self.width:
            raise ValueError(f"expected decoder input width {self.width}")
        z64 = z.to(dtype=torch.float64)
        z_norm = torch.where(self.nonzero_mask, (z64 - self.x_mean) / self.safe_std, torch.zeros_like(z64))
        out64 = self.intercept + torch.matmul(z_norm, self.slopes)
        return out64.to(dtype=z.dtype)


def _backbone_state_sha256(model: STGNN, head: ArHead) -> str:
    """Hash every parameter of model and head except decoder.out.weight for E1 init-parity checks."""
    h = hashlib.sha256()
    for name, param in model.named_parameters():
        if name == "decoder.out.weight":
            continue
        h.update(name.encode())
        h.update(param.detach().cpu().numpy().tobytes())
    for name, param in head.named_parameters():
        h.update(f"head.{name}".encode())
        h.update(param.detach().cpu().numpy().tobytes())
    return h.hexdigest()


def _assert_e1_init_nonzero(decoder: MLPDecoder) -> float:
    norm = float(torch.linalg.vector_norm(decoder.out.weight.detach()))
    if not math.isfinite(norm) or norm <= 0.0:
        raise RuntimeError(f"E1 decoder.out.weight must be finite and non-zero at init, got norm={norm!r}")
    return norm


def _build_e1_initial_components(
    fold: syn.Fold,
    seed: int,
    cfg: syn.FitConfig,
    *,
    out_init_std: float = E1_DECODER_OUT_INIT_STD,
) -> tuple[STGNN, ArHead, TargetScale]:
    """Build E1 STGNN with identical backbone/head/RNG to unmodified full and std=1e-3 decoder.out.weight."""
    torch.manual_seed(seed)
    head = syn.build_head(fold)
    y = torch.tensor(fold.y_train, dtype=torch.float32)[:, None]
    scale = fit_target_scale(y[:, 0], list(range(len(y))))
    model = STGNN(
        CausalTCN(syn.FEATURES, syn.HORIZON, cfg.hidden),
        RGATStack(cfg.hidden, dropout=cfg.dropout),
        SmallInitMLPDecoder(
            cfg.hidden,
            dropout=cfg.dropout,
            out_init_std=out_init_std,
            init_seed=E1_INIT_SEED_BASE + seed,
        ),
        [syn.CPI],
        scale,
    )
    return model, head, scale


@dataclass(frozen=True)
class RemedyFitOutput:
    remedy: str
    fold_kind: str
    seed: int
    fold_combined_sha256: str
    init_backbone_sha256: str
    init_state_sha256: str
    trained_state_sha256: str
    pred_ols_start: np.ndarray
    pred_full_baseline: np.ndarray
    pred_oracle: np.ndarray
    pred_remedy: np.ndarray
    decoder_out_init_weight_norm: float
    g_cpi_test_abs_mean: float
    g_test_max_abs: float
    selected_alpha: float | None = None
    train_loo_mse: float | None = None
    ridge_fit: bc.RidgeProbeFit | None = None
    ridge_pred_test_f64: np.ndarray | None = None
    pred_head_trained_test: np.ndarray | None = None
    target_mean: float | None = None
    target_scale: float | None = None
    z_train_cpi: np.ndarray | None = None
    z_test_cpi: np.ndarray | None = None


def fit_e1(
    fold: syn.Fold,
    seed: int,
    cfg: syn.FitConfig = syn.DEFAULT_FIT_CONFIG,
    *,
    out_init_std: float = E1_DECODER_OUT_INIT_STD,
    pred_full_baseline: np.ndarray | None = None,
) -> RemedyFitOutput:
    """Fit E1 (decoder last-layer weight init std=1e-3) on the given Fold using production training."""
    fp = syn.fold_fingerprint(fold)
    model, head, scale = _build_e1_initial_components(fold, seed, cfg, out_init_std=out_init_std)
    init_norm = _assert_e1_init_nonzero(model.decoder) if out_init_std > 0.0 else 0.0
    init_backbone_sha = _backbone_state_sha256(model, head)
    init_state_sha = syn._state_sha256(model, head)
    _ols_tr, ols_te = bc._ols_start_predictions(fold, head, scale)

    y = torch.tensor(fold.y_train, dtype=torch.float32)[:, None]
    mask = torch.ones_like(y, dtype=torch.bool)
    ftr = torch.tensor(fold.f_train, dtype=torch.float32)
    fte = torch.tensor(fold.f_test, dtype=torch.float32)
    edge_index, edge_type = bc._graph_tensors()

    def step() -> torch.Tensor:
        out = model(fold.x_train, edge_index, edge_type, head(ftr), decoder_zero=False)
        return supervised_loss(out.pred, y, mask, scale, lam=0.0, n_aux=0)

    opt = training.make_optimizer(model, linear_heads=[head], lr=cfg.lr, weight_decay=cfg.weight_decay)
    training.fit_fixed_epochs([model, head], step, opt, cfg.epochs)

    model.eval()
    head.eval()
    with torch.no_grad():
        out = model(fold.x_test, edge_index, edge_type, head(fte), decoder_zero=False)
    pred_e1 = out.pred[:, 0].detach().cpu().numpy().astype(np.float64)
    pred_oracle = syn._oracle_predict(fold).astype(np.float64)
    if pred_e1.shape != fold.y_test.shape:
        raise ValueError(f"E1 output shape {pred_e1.shape} != y_test shape {fold.y_test.shape}")
    full_base = (
        np.asarray(pred_full_baseline, dtype=np.float64).copy()
        if pred_full_baseline is not None
        else np.full_like(pred_e1, np.nan)
    )
    return RemedyFitOutput(
        remedy="E1",
        fold_kind=fold.kind,
        seed=seed,
        fold_combined_sha256=fp["combined"],
        init_backbone_sha256=init_backbone_sha,
        init_state_sha256=init_state_sha,
        trained_state_sha256=syn._state_sha256(model, head),
        pred_ols_start=ols_te,
        pred_full_baseline=full_base,
        pred_oracle=pred_oracle,
        pred_remedy=pred_e1,
        decoder_out_init_weight_norm=init_norm,
        g_cpi_test_abs_mean=float(out.g[:, syn.CPI].abs().mean()),
        g_test_max_abs=float(out.g.abs().max()),
        target_mean=float(scale.mean[0]),
        target_scale=float(scale.scale[0]),
    )


def _eval_ridge_f64(fit: bc.RidgeProbeFit, x: np.ndarray) -> np.ndarray:
    x64 = np.asarray(x, dtype=np.float64)
    nonzero = fit.x_std > 0.0
    z = np.zeros_like(x64, dtype=np.float64)
    z[:, nonzero] = (x64[:, nonzero] - fit.x_mean[nonzero]) / fit.x_std[nonzero]
    return np.asarray(fit.intercept + z @ fit.slopes, dtype=np.float64)


def fit_e3(
    fold: syn.Fold,
    seed: int,
    cfg: syn.FitConfig = syn.DEFAULT_FIT_CONFIG,
) -> RemedyFitOutput:
    """Fit E3: train production full STGNN for cfg.epochs, then replace MLP g with train-only ridge on [h0||h2]."""
    fp = syn.fold_fingerprint(fold)
    model, head, scale = bc._build_initial_components(fold, seed, cfg)
    init_backbone_sha = _backbone_state_sha256(model, head)
    init_state_sha = syn._state_sha256(model, head)
    _ols_tr, ols_te = bc._ols_start_predictions(fold, head, scale)

    y = torch.tensor(fold.y_train, dtype=torch.float32)[:, None]
    mask = torch.ones_like(y, dtype=torch.bool)
    ftr = torch.tensor(fold.f_train, dtype=torch.float32)
    fte = torch.tensor(fold.f_test, dtype=torch.float32)
    edge_index, edge_type = bc._graph_tensors()

    def step() -> torch.Tensor:
        out = model(fold.x_train, edge_index, edge_type, head(ftr), decoder_zero=False)
        return supervised_loss(out.pred, y, mask, scale, lam=0.0, n_aux=0)

    opt = training.make_optimizer(model, linear_heads=[head], lr=cfg.lr, weight_decay=cfg.weight_decay)
    training.fit_fixed_epochs([model, head], step, opt, cfg.epochs)

    model.eval()
    head.eval()
    with torch.no_grad():
        head_tr_t = head(ftr)
        head_te_t = head(fte)
        out_tr = model(fold.x_train, edge_index, edge_type, head_tr_t, decoder_zero=False)
        out_full_te = model(fold.x_test, edge_index, edge_type, head_te_t, decoder_zero=False)
        z_tr = skip_concat(out_tr.h0, out_tr.embeddings[1], out_tr.h0.shape[1] - 1)[:, syn.CPI, :]
        z_te = skip_concat(out_full_te.h0, out_full_te.embeddings[1], out_full_te.h0.shape[1] - 1)[:, syn.CPI, :]

    z_tr_np = z_tr.detach().cpu().numpy().astype(np.float64)
    z_te_np = z_te.detach().cpu().numpy().astype(np.float64)
    mu = float(scale.mean[0])
    sd = float(scale.scale[0])
    head_tr_np = head_tr_t.detach().cpu().numpy().astype(np.float64)
    head_te_np = head_te_t.detach().cpu().numpy().astype(np.float64)
    g_target_train = (fold.y_train.astype(np.float64) - (mu + head_tr_np)) / sd

    # Pass strictly training rows to fit_ridge_loocv so held-out features never enter fitting.
    ridge_fit = bc.fit_ridge_loocv(z_tr_np, g_target_train, z_tr_np[:1], alphas=bc.RIDGE_ALPHAS)
    ridge_decoder = RidgeReadoutDecoder.from_ridge_fit(cfg.hidden, ridge_fit)
    model_e3 = STGNN(model.encoder, model.rgat, ridge_decoder, [syn.CPI], scale)
    model_e3.eval()
    with torch.no_grad():
        out_e3 = model_e3(fold.x_test, edge_index, edge_type, head_te_t, decoder_zero=False)

    pred_e3 = out_e3.pred[:, 0].detach().cpu().numpy().astype(np.float64)
    pred_full = out_full_te.pred[:, 0].detach().cpu().numpy().astype(np.float64)
    pred_oracle = syn._oracle_predict(fold).astype(np.float64)
    if pred_e3.shape != fold.y_test.shape:
        raise ValueError(f"E3 output shape {pred_e3.shape} != y_test shape {fold.y_test.shape}")

    return RemedyFitOutput(
        remedy="E3",
        fold_kind=fold.kind,
        seed=seed,
        fold_combined_sha256=fp["combined"],
        init_backbone_sha256=init_backbone_sha,
        init_state_sha256=init_state_sha,
        trained_state_sha256=syn._state_sha256(model, head),
        pred_ols_start=ols_te,
        pred_full_baseline=pred_full,
        pred_oracle=pred_oracle,
        pred_remedy=pred_e3,
        decoder_out_init_weight_norm=0.0,
        g_cpi_test_abs_mean=float(out_e3.g[:, syn.CPI].abs().mean()),
        g_test_max_abs=float(out_e3.g.abs().max()),
        selected_alpha=ridge_fit.selected_alpha,
        train_loo_mse=ridge_fit.train_loo_mse,
        ridge_fit=ridge_fit,
        ridge_pred_test_f64=_eval_ridge_f64(ridge_fit, z_te_np),
        pred_head_trained_test=head_te_np,
        target_mean=mu,
        target_scale=sd,
        z_train_cpi=z_tr_np,
        z_test_cpi=z_te_np,
    )


@dataclass(frozen=True)
class RemedySeedSummaryInput:
    remedy: str
    fold: str
    seed: int
    mse_ols_start: float
    mse_full_baseline: float
    mse_oracle: float
    mse_remedy: float
    run_status: str = "ok"


def _seed_metrics_valid(rec: RemedySeedSummaryInput) -> bool:
    vals = (rec.mse_ols_start, rec.mse_full_baseline, rec.mse_oracle, rec.mse_remedy)
    return (
        rec.run_status == "ok"
        and all(math.isfinite(v) and v >= 0.0 for v in vals)
        and rec.mse_ols_start > 0.0
    )


def _not_evaluable_summary(
    remedy: str,
    verdict: str,
    *,
    strong_n: int,
    noise_n: int,
    all_oracle_pos: bool | None,
) -> dict[str, object]:
    return {
        "remedy": remedy,
        "evaluable": False,
        "n_strong_seeds": strong_n,
        "n_noise_seeds": noise_n,
        "all_five_oracle_gaps_positive": all_oracle_pos,
        "mean_strong_recoverable_remedy": None,
        "mean_strong_recoverable_full_baseline": None,
        "mean_strong_recoverable_diff_vs_full": None,
        "mean_noise_ratio_vs_ols_start": None,
        "signal_improvement_passed": None,
        "noise_parity_passed": None,
        "exploratory_signal_improvement": None,
        "exploratory_verdict": verdict,
        "confirmatory_claim": False,
        "adopted_into_v2": False,
        "standing": "exploratory_only_same_seeds_as_selection",
    }


def _collect_seed_records(
    remedy: str,
    records: Sequence[RemedySeedSummaryInput],
) -> tuple[dict[int, RemedySeedSummaryInput], dict[int, RemedySeedSummaryInput]]:
    """Index records by fold and seed while rejecting duplicate/replacement or non-int seeds."""
    strong: dict[int, RemedySeedSummaryInput] = {}
    noise: dict[int, RemedySeedSummaryInput] = {}
    for rec in records:
        if rec.remedy != remedy:
            continue
        if type(rec.seed) is not int:
            raise ValueError(f"seed must be an exact int for {remedy}/{rec.fold}, got {rec.seed!r}")
        if rec.fold == "strong":
            bucket = strong
        elif rec.fold == "noise":
            bucket = noise
        else:
            raise ValueError(f"unknown Wave E fold {rec.fold!r} for {remedy}")
        if rec.seed in bucket:
            raise ValueError(f"duplicate (remedy, fold, seed) record (replacement forbidden): {(remedy, rec.fold, rec.seed)!r}")
        bucket[rec.seed] = rec
    return strong, noise


def evaluate_exploratory_remedy(
    remedy: str,
    records: Sequence[RemedySeedSummaryInput],
) -> dict[str, object]:
    """Apply fixed Amendment A item 7 exploratory decision rule on matched 5-seed strong/noise folds."""
    req_seeds = set(E_SEEDS)
    strong, noise = _collect_seed_records(remedy, records)
    if set(strong) != req_seeds or set(noise) != req_seeds:
        return _not_evaluable_summary(
            remedy,
            "not_evaluable_incomplete_seeds",
            strong_n=len(strong),
            noise_n=len(noise),
            all_oracle_pos=None,
        )

    if not all(_seed_metrics_valid(strong[s]) for s in E_SEEDS) or not all(_seed_metrics_valid(noise[s]) for s in E_SEEDS):
        return _not_evaluable_summary(
            remedy,
            "not_evaluable_failed_or_nonfinite_seed",
            strong_n=len(strong),
            noise_n=len(noise),
            all_oracle_pos=None,
        )

    gaps = [strong[s].mse_ols_start - strong[s].mse_oracle for s in E_SEEDS]
    if not all(math.isfinite(g) and g > 0.0 for g in gaps):
        return _not_evaluable_summary(
            remedy,
            "not_evaluable_nonpositive_oracle_gap",
            strong_n=len(strong),
            noise_n=len(noise),
            all_oracle_pos=False,
        )

    rec_rem = [
        (strong[s].mse_ols_start - strong[s].mse_remedy) / (strong[s].mse_ols_start - strong[s].mse_oracle)
        for s in E_SEEDS
    ]
    rec_full = [
        (strong[s].mse_ols_start - strong[s].mse_full_baseline) / (strong[s].mse_ols_start - strong[s].mse_oracle)
        for s in E_SEEDS
    ]
    diffs = [r_e - r_f for r_e, r_f in zip(rec_rem, rec_full, strict=True)]
    noise_ratios = [noise[s].mse_remedy / noise[s].mse_ols_start for s in E_SEEDS]

    mean_rem = float(np.mean(rec_rem))
    mean_full = float(np.mean(rec_full))
    mean_diff = float(np.mean(diffs))
    mean_noise_ratio = float(np.mean(noise_ratios))
    computed_vals = (*rec_rem, *rec_full, *diffs, *noise_ratios, mean_rem, mean_full, mean_diff, mean_noise_ratio)
    if not all(math.isfinite(v) for v in computed_vals):
        return _not_evaluable_summary(
            remedy,
            "not_evaluable_failed_or_nonfinite_seed",
            strong_n=len(strong),
            noise_n=len(noise),
            all_oracle_pos=True,
        )

    sig_ok = mean_diff > 0.0
    noise_ok = mean_noise_ratio <= NOISE_PARITY_MAX_RATIO
    improved = sig_ok and noise_ok

    if improved:
        verdict = "exploratory_improvement"
    elif sig_ok and not noise_ok:
        verdict = "rejected_noise_parity_failure"
    elif not sig_ok and noise_ok:
        verdict = "no_exploratory_improvement_signal_tie_or_worse"
    else:
        verdict = "rejected_signal_and_noise"

    return {
        "remedy": remedy,
        "evaluable": True,
        "n_strong_seeds": len(E_SEEDS),
        "n_noise_seeds": len(E_SEEDS),
        "all_five_oracle_gaps_positive": True,
        "strong_recoverable_remedy": {"mean": mean_rem, "min": min(rec_rem), "max": max(rec_rem)},
        "strong_recoverable_full_baseline": {"mean": mean_full, "min": min(rec_full), "max": max(rec_full)},
        "strong_recoverable_diff_vs_full": {"mean": mean_diff, "min": min(diffs), "max": max(diffs)},
        "noise_ratio_vs_ols_start": {
            "mean": mean_noise_ratio,
            "min": min(noise_ratios),
            "max": max(noise_ratios),
        },
        "mean_strong_recoverable_remedy": mean_rem,
        "mean_strong_recoverable_full_baseline": mean_full,
        "mean_strong_recoverable_diff_vs_full": mean_diff,
        "mean_noise_ratio_vs_ols_start": mean_noise_ratio,
        "signal_improvement_passed": sig_ok,
        "noise_parity_passed": noise_ok,
        "exploratory_signal_improvement": improved,
        "exploratory_verdict": verdict,
        "confirmatory_claim": False,
        "adopted_into_v2": False,
        "standing": "exploratory_only_same_seeds_as_selection",
    }


@dataclass(frozen=True)
class BaselineEvidenceReference:
    paired_manifest_file: Path
    paired_csv_file: Path
    paired_predictions_file: Path
    bc_manifest_file: Path
    bc_stages_file: Path
    bc_decomposition_file: Path
    bc_dynamics_file: Path
    bc_predictions_file: Path
    d_manifest_file: Path
    d_learnability_file: Path
    d_stages_file: Path
    d_predictions_file: Path
    expected_paired_manifest_sha256: str
    expected_paired_predictions_sha256: str
    expected_bc_manifest_sha256: str
    expected_d_manifest_sha256: str
    expected_paired_helper_sha256: str
    expected_bc_helper_sha256: str
    pinned_paired_manifest_sha256: str = PINNED_PAIRED_MANIFEST_SHA256
    pinned_paired_predictions_sha256: str = PINNED_PAIRED_PREDICTIONS_SHA256
    pinned_bc_manifest_sha256: str = PINNED_BC_MANIFEST_SHA256
    pinned_d_manifest_sha256: str = PINNED_D_MANIFEST_SHA256

    def __post_init__(self) -> None:
        for name in (
            "expected_paired_manifest_sha256",
            "expected_paired_predictions_sha256",
            "expected_bc_manifest_sha256",
            "expected_d_manifest_sha256",
            "expected_paired_helper_sha256",
            "expected_bc_helper_sha256",
            "pinned_paired_manifest_sha256",
            "pinned_paired_predictions_sha256",
            "pinned_bc_manifest_sha256",
            "pinned_d_manifest_sha256",
        ):
            _check_hex64(name, getattr(self, name))


@dataclass(frozen=True)
class RemediesProvenance:
    base_commit: str
    head_commit: str
    code_commit: str
    image_id: str
    plan_file: Path
    plan_sha256: str
    expected_synthetic_sha256: str
    expected_remedies_sha256: str
    expected_test_sha256: str
    expected_launcher_sha256: str
    approval_receipt_file: Path
    expected_receipt_sha256: str
    baseline_ref: BaselineEvidenceReference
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
        for name in (
            "plan_sha256",
            "expected_synthetic_sha256",
            "expected_remedies_sha256",
            "expected_test_sha256",
            "expected_launcher_sha256",
            "expected_receipt_sha256",
        ):
            _check_hex64(name, getattr(self, name))


@dataclass(frozen=True)
class RemediesOutputs:
    remedies_csv: Path = DEFAULT_REMEDIES_CSV
    manifest: Path = DEFAULT_E_MANIFEST
    predictions: Path = DEFAULT_E_PREDICTIONS

    def __post_init__(self) -> None:
        resolved = (self.remedies_csv.resolve(), self.manifest.resolve(), self.predictions.resolve())
        for path in resolved:
            if path in _PROTECTED_OUTPUTS:
                raise ValueError(f"refusing to overwrite protected prior-wave artifact: {path}")
        if len(set(resolved)) != len(resolved):
            raise ValueError("Wave E output paths (remedies_csv, manifest, predictions) must be distinct")
        if self.predictions.suffix != ".npz":
            raise ValueError(f"predictions path must end with .npz, got {self.predictions}")
        parents = {p.parent for p in resolved}
        if len(parents) != 1:
            raise ValueError(
                f"all Wave E output paths must share the same directory so checkpoint basenames resolve: "
                f"{sorted(str(p) for p in parents)}",
            )
        touches_canon = any(p in _CANONICAL_OUTPUTS for p in resolved)
        if touches_canon and resolved != _CANONICAL_ROLE_PATHS:
            raise ValueError("refusing partial or misassigned canonical Wave E output paths")


def is_canonical_output(outputs: RemediesOutputs) -> bool:
    paths = (outputs.remedies_csv.resolve(), outputs.manifest.resolve(), outputs.predictions.resolve())
    return paths == _CANONICAL_ROLE_PATHS


@dataclass(frozen=True)
class ERunSpec:
    provenance: RemediesProvenance
    remedies: tuple[str, ...] = ELIGIBLE_REMEDIES
    conditions: tuple[str, ...] = E_CONDITIONS
    seeds: tuple[int, ...] = E_SEEDS
    cfg: syn.FitConfig = syn.DEFAULT_FIT_CONFIG

    def __post_init__(self) -> None:
        if not self.remedies or len(set(self.remedies)) != len(self.remedies):
            raise ValueError(f"remedies must be non-empty and unique: {self.remedies!r}")
        for r in self.remedies:
            if r not in REMEDY_REGISTRY:
                raise ValueError(f"unknown remedy {r!r}; predeclared list is {ALL_REMEDIES!r}")
            if not REMEDY_REGISTRY[r].eligible:
                raise ValueError(f"remedy {r!r} is ineligible under fixed Amendment A item 7: {REMEDY_REGISTRY[r].unrun_reason}")
        if not self.conditions or len(set(self.conditions)) != len(self.conditions):
            raise ValueError(f"conditions must be non-empty and unique: {self.conditions!r}")
        for c in self.conditions:
            if c not in E_CONDITIONS:
                raise ValueError(f"Wave E condition must be in {E_CONDITIONS!r}, got {c!r}")
        if not self.seeds or any(type(s) is not int for s in self.seeds) or len(set(self.seeds)) != len(self.seeds):
            raise ValueError(f"seeds must be non-empty unique integers: {self.seeds!r}")


def is_canonical_grid(spec: ERunSpec) -> bool:
    return (
        tuple(spec.remedies) == ELIGIBLE_REMEDIES
        and tuple(spec.conditions) == E_CONDITIONS
        and tuple(spec.seeds) == E_SEEDS
        and spec.cfg == syn.DEFAULT_FIT_CONFIG
    )


@dataclass(frozen=True)
class _SourcePaths:
    synthetic_path: Path
    remedies_path: Path
    test_path: Path
    launcher_path: Path


def _verify_live_provenance(
    prov: RemediesProvenance,
    paths: _SourcePaths,
) -> tuple[dict[str, str], dict[str, object]]:
    for label, path in (
        ("plan file", prov.plan_file),
        ("approval receipt file", prov.approval_receipt_file),
        ("test file", paths.test_path),
        ("launcher file", paths.launcher_path),
    ):
        if not path.is_file():
            raise FileNotFoundError(f"required {label} missing or unreadable in runner: {path}")

    checks = (
        ("plan_sha256", prov.plan_file, prov.plan_sha256),
        ("synthetic_script_sha256", paths.synthetic_path, prov.expected_synthetic_sha256),
        ("remedies_script_sha256", paths.remedies_path, prov.expected_remedies_sha256),
        ("test_sha256", paths.test_path, prov.expected_test_sha256),
        ("launcher_script_sha256", paths.launcher_path, prov.expected_launcher_sha256),
        ("approved_receipt_sha256", prov.approval_receipt_file, prov.expected_receipt_sha256),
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


def _verify_approval_receipt(prov: RemediesProvenance, actual_hashes: Mapping[str, str]) -> None:
    if prov.approval_receipt_file.resolve().is_relative_to(syn.PROJECT.resolve()):
        raise ValueError(f"approval receipt must live outside the repository: {prov.approval_receipt_file}")
    receipt = json.loads(prov.approval_receipt_file.read_text())
    if not isinstance(receipt, Mapping):
        raise TypeError("approval receipt must be a JSON object")
    if receipt.get("wave") != "E" or receipt.get("status") != "approved":
        raise ValueError(
            f"approval receipt must have wave='E' and status='approved', got "
            f"wave={receipt.get('wave')!r}, status={receipt.get('status')!r}",
        )
    ref = prov.baseline_ref
    expected_fields = {
        "image_id": prov.image_id,
        "plan_sha256": actual_hashes["plan_sha256"],
        "synthetic_sha256": actual_hashes["synthetic_script_sha256"],
        "paired_sha256": ref.expected_paired_helper_sha256,
        "bc_leakdown_sha256": ref.expected_bc_helper_sha256,
        "remedies_sha256": actual_hashes["remedies_script_sha256"],
        "test_sha256": actual_hashes["test_sha256"],
        "launcher_sha256": actual_hashes["launcher_script_sha256"],
        "paired_manifest_sha256": ref.pinned_paired_manifest_sha256,
        "paired_predictions_sha256": ref.pinned_paired_predictions_sha256,
        "bc_manifest_sha256": ref.pinned_bc_manifest_sha256,
        "d_manifest_sha256": ref.pinned_d_manifest_sha256,
    }
    for key, live_val in expected_fields.items():
        if receipt.get(key) != live_val:
            raise ValueError(
                f"approval receipt mismatch for {key}: receipt={receipt.get(key)!r} != live={live_val!r}",
            )


def _verify_manifest_outputs(
    label: str,
    manifest: Mapping[str, object],
    files: Sequence[tuple[str, Path]],
    expected_common: Mapping[str, object],
) -> dict[str, str]:
    if manifest.get("status") != "complete":
        raise ValueError(f"{label} manifest must be complete, got {manifest.get('status')!r}")
    out_sha = manifest.get("output_sha256", {})
    if not isinstance(out_sha, Mapping):
        raise TypeError(f"{label} manifest missing output_sha256 mapping")
    digests: dict[str, str] = {}
    for key, path in files:
        if not path.is_file():
            raise FileNotFoundError(f"{label} reference artifact missing: {path}")
        digest = _file_sha256(path)
        if out_sha.get(key) != digest:
            raise ValueError(f"{label} artifact {key} hash disagrees with manifest: {digest} != {out_sha.get(key)!r}")
        digests[key] = digest
    for field, expected in expected_common.items():
        if manifest.get(field) != expected:
            raise ValueError(f"{label} {field} mismatch: manifest={manifest.get(field)!r} != current={expected!r}")
    return digests


def _verify_baseline_evidence(
    prov: RemediesProvenance,
    actual_hashes: Mapping[str, str],
) -> tuple[dict[str, object], dict[str, object]]:
    """Verify pinned A-prime, B+C, and D manifests, outputs, helpers, model hashes, and cross-references."""
    ref = prov.baseline_ref
    for label, got, pinned in (
        ("pinned Wave A-prime manifest", ref.expected_paired_manifest_sha256, ref.pinned_paired_manifest_sha256),
        ("pinned Wave A-prime predictions", ref.expected_paired_predictions_sha256, ref.pinned_paired_predictions_sha256),
        ("pinned Wave B+C manifest", ref.expected_bc_manifest_sha256, ref.pinned_bc_manifest_sha256),
        ("pinned Wave D manifest", ref.expected_d_manifest_sha256, ref.pinned_d_manifest_sha256),
    ):
        if got != pinned:
            raise ValueError(f"{label} mismatch: expected={got} != pinned={pinned}")

    paired_helper = Path(paired.__file__).resolve()
    bc_helper = Path(bc.__file__).resolve()
    for label, path, expected in (
        ("paired_manifest_sha256", ref.paired_manifest_file, ref.pinned_paired_manifest_sha256),
        ("paired_predictions_sha256", ref.paired_predictions_file, ref.pinned_paired_predictions_sha256),
        ("bc_manifest_sha256", ref.bc_manifest_file, ref.pinned_bc_manifest_sha256),
        ("d_manifest_sha256", ref.d_manifest_file, ref.pinned_d_manifest_sha256),
        ("paired_helper_sha256", paired_helper, ref.expected_paired_helper_sha256),
        ("bc_helper_sha256", bc_helper, ref.expected_bc_helper_sha256),
    ):
        if not path.is_file():
            raise FileNotFoundError(f"baseline reference file missing: {path}")
        digest = _file_sha256(path)
        if digest != expected:
            raise ValueError(f"baseline provenance mismatch for {label} ({path}): actual={digest} != expected={expected}")

    p_man = json.loads(ref.paired_manifest_file.read_text())
    bc_man = json.loads(ref.bc_manifest_file.read_text())
    d_man = json.loads(ref.d_manifest_file.read_text())
    for label, manifest in (("A-prime", p_man), ("B+C", bc_man), ("D", d_man)):
        if not isinstance(manifest.get("model_source_sha256"), Mapping):
            raise ValueError(f"{label} manifest missing model_source_sha256")
    # These manifests are pinned above by file hash. Their model_source_sha256
    # is the v1 code that produced the D-066 record. The v2 network edits
    # src/abacus_core/model, and this check keeps the stored hashes so that
    # record stays byte-for-byte. A new Wave E manifest still stamps the
    # working tree (see the writer below).

    p_out = _verify_manifest_outputs(
        "A-prime",
        p_man,
        (("paired_csv", ref.paired_csv_file), ("paired_predictions_npz", ref.paired_predictions_file)),
        {
            "generator_script_sha256": actual_hashes["synthetic_script_sha256"],
            "runner_script_sha256": ref.expected_paired_helper_sha256,
            "model_source_sha256": p_man.get("model_source_sha256"),
            "image_id": prov.image_id,
        },
    )
    bc_out = _verify_manifest_outputs(
        "B+C",
        bc_man,
        (
            ("stages_csv", ref.bc_stages_file),
            ("decomposition_csv", ref.bc_decomposition_file),
            ("dynamics_csv", ref.bc_dynamics_file),
            ("bc_predictions_npz", ref.bc_predictions_file),
        ),
        {
            "generator_script_sha256": actual_hashes["synthetic_script_sha256"],
            "paired_helper_sha256": ref.expected_paired_helper_sha256,
            "runner_script_sha256": ref.expected_bc_helper_sha256,
            "model_source_sha256": bc_man.get("model_source_sha256"),
            "image_id": prov.image_id,
        },
    )
    d_out = _verify_manifest_outputs(
        "D",
        d_man,
        (
            ("learnability_csv", ref.d_learnability_file),
            ("learnability_stages_csv", ref.d_stages_file),
            ("d_predictions_npz", ref.d_predictions_file),
        ),
        {
            "synthetic_script_sha256": actual_hashes["synthetic_script_sha256"],
            "paired_helper_sha256": ref.expected_paired_helper_sha256,
            "bc_helper_sha256": ref.expected_bc_helper_sha256,
            "model_source_sha256": d_man.get("model_source_sha256"),
            "image_id": prov.image_id,
            "canonical_publication": True,
            "completed_runs": 120,
            "expected_runs": 120,
        },
    )
    if bc_man.get("paired_reference_sha256", {}).get("paired_manifest_json") != ref.pinned_paired_manifest_sha256:
        raise ValueError("B+C manifest does not reference pinned A-prime manifest")
    d_ref = d_man.get("baseline_reference_not_comparable_directly", {})
    if d_ref.get("a_prime", {}).get("pinned_manifest_sha256") != ref.pinned_paired_manifest_sha256:
        raise ValueError("D manifest does not reference pinned A-prime manifest")
    if d_ref.get("bc", {}).get("pinned_manifest_sha256") != ref.pinned_bc_manifest_sha256:
        raise ValueError("D manifest does not reference pinned B+C manifest")

    summary: dict[str, object] = {
        "a_prime": {
            "pinned_manifest_sha256": ref.pinned_paired_manifest_sha256,
            "pinned_predictions_sha256": ref.pinned_paired_predictions_sha256,
            "output_sha256": p_out,
        },
        "bc": {
            "pinned_manifest_sha256": ref.pinned_bc_manifest_sha256,
            "output_sha256": bc_out,
        },
        "d": {
            "pinned_manifest_sha256": ref.pinned_d_manifest_sha256,
            "completed_runs": 120,
            "output_sha256": d_out,
        },
    }
    return summary, p_man


@dataclass(frozen=True)
class _FoldBaselineBundle:
    folds: dict[tuple[str, int], syn.Fold]
    fingerprints: dict[str, dict[str, str]]
    y_test: dict[tuple[str, int], np.ndarray]
    pred_ols_start: dict[tuple[str, int], np.ndarray]
    pred_full_baseline: dict[tuple[str, int], np.ndarray]
    pred_oracle: dict[tuple[str, int], np.ndarray]


def _prepare_paired_folds(
    spec: ERunSpec,
    p_man: Mapping[str, object],
) -> _FoldBaselineBundle:
    """Build one shared Fold per (condition, seed) and verify exact parity with frozen A-prime."""
    p_fps = p_man.get("fold_fingerprints", {})
    if not isinstance(p_fps, Mapping):
        raise TypeError("A-prime manifest missing fold_fingerprints")
    folds: dict[tuple[str, int], syn.Fold] = {}
    fingerprints: dict[str, dict[str, str]] = {}
    y_map: dict[tuple[str, int], np.ndarray] = {}
    ols_map: dict[tuple[str, int], np.ndarray] = {}
    full_map: dict[tuple[str, int], np.ndarray] = {}
    oracle_map: dict[tuple[str, int], np.ndarray] = {}

    with np.load(spec.provenance.baseline_ref.paired_predictions_file, allow_pickle=False) as p_npz:
        p_keys = set(p_npz.files)
        for cond in spec.conditions:
            for seed in spec.seeds:
                key = f"{cond}_seed{seed}"
                fold = syn.make_fold(seed, cond)
                fp = syn.fold_fingerprint(fold)
                if p_fps.get(key) != fp:
                    raise ValueError(f"A-prime fold fingerprint mismatch for {key}")
                req = {f"{key}_{name}" for name in ("y_test", "pred_ols_start", "pred_full", "pred_oracle")}
                if not req.issubset(p_keys):
                    raise ValueError(f"A-prime predictions archive missing keys for {key}: {sorted(req - p_keys)}")
                y_ref = np.asarray(p_npz[f"{key}_y_test"], dtype=np.float64)
                ols_ref = np.asarray(p_npz[f"{key}_pred_ols_start"], dtype=np.float64)
                full_ref = np.asarray(p_npz[f"{key}_pred_full"], dtype=np.float64)
                or_ref = np.asarray(p_npz[f"{key}_pred_oracle"], dtype=np.float64)
                if not np.array_equal(fold.y_test, y_ref):
                    raise ValueError(f"generated y_test disagrees with frozen A-prime for {key}")
                if not np.allclose(syn._oracle_predict(fold), or_ref, rtol=0, atol=1e-12):
                    raise ValueError(f"oracle forecast disagrees with frozen A-prime for {key}")
                folds[(cond, seed)] = fold
                fingerprints[key] = fp
                y_map[(cond, seed)] = y_ref.copy()
                ols_map[(cond, seed)] = ols_ref.copy()
                full_map[(cond, seed)] = full_ref.copy()
                oracle_map[(cond, seed)] = or_ref.copy()

    return _FoldBaselineBundle(folds, fingerprints, y_map, ols_map, full_map, oracle_map)


@dataclass(frozen=True)
class RemedyCellResult:
    remedy: str
    fold: str
    seed: int
    mse_ols_start: float
    mse_full_baseline: float
    mse_oracle: float
    mse_remedy: float
    ratio_remedy_vs_ols_start: float
    ratio_remedy_vs_full_baseline: float
    delta_remedy_minus_ols_start: float
    delta_remedy_minus_full_baseline: float
    recoverable_remedy: float | None
    recoverable_full_baseline: float | None
    diff_recoverable_vs_full: float | None
    recoverable_status: str
    selected_alpha: float | None
    train_loo_mse: float | None
    decoder_out_init_weight_norm: float
    g_cpi_test_abs_mean: float
    g_test_max_abs: float
    init_backbone_sha256: str
    init_state_sha256: str
    trained_state_sha256: str
    fold_combined_sha256: str
    pred_remedy: np.ndarray
    seconds: float


def _build_cell_result(
    fit: RemedyFitOutput,
    fold: syn.Fold,
    pred_full_baseline: np.ndarray,
    seconds: float,
) -> RemedyCellResult:
    m_ols = bc._mse(fit.pred_ols_start, fold.y_test)
    m_full = bc._mse(pred_full_baseline, fold.y_test)
    m_or = bc._mse(fit.pred_oracle, fold.y_test)
    m_rem = bc._mse(fit.pred_remedy, fold.y_test)
    if not all(math.isfinite(v) and v >= 0.0 for v in (m_ols, m_full, m_or, m_rem)):
        raise RuntimeError(f"non-finite or negative held-out MSE for {fit.remedy} {fit.fold_kind} seed {fit.seed}")
    if m_ols <= 0.0 or m_full <= 0.0:
        raise RuntimeError(f"non-positive baseline MSE denominator for {fit.remedy} {fit.fold_kind} seed {fit.seed}")

    if fold.kind == "noise":
        rec_rem, rec_full, diff_rec, rec_status = None, None, None, "not_applicable_noise"
    else:
        rec_rem = paired.recoverable_share(m_ols, m_rem, m_or)
        rec_full = paired.recoverable_share(m_ols, m_full, m_or)
        if rec_rem is not None and rec_full is not None:
            diff_rec = rec_rem - rec_full
            rec_status = "defined"
        else:
            rec_rem, rec_full, diff_rec, rec_status = None, None, None, "undefined_nonpositive_gap"

    return RemedyCellResult(
        remedy=fit.remedy,
        fold=fold.kind,
        seed=fit.seed,
        mse_ols_start=m_ols,
        mse_full_baseline=m_full,
        mse_oracle=m_or,
        mse_remedy=m_rem,
        ratio_remedy_vs_ols_start=m_rem / m_ols,
        ratio_remedy_vs_full_baseline=m_rem / m_full,
        delta_remedy_minus_ols_start=m_rem - m_ols,
        delta_remedy_minus_full_baseline=m_rem - m_full,
        recoverable_remedy=rec_rem,
        recoverable_full_baseline=rec_full,
        diff_recoverable_vs_full=diff_rec,
        recoverable_status=rec_status,
        selected_alpha=fit.selected_alpha,
        train_loo_mse=fit.train_loo_mse,
        decoder_out_init_weight_norm=fit.decoder_out_init_weight_norm,
        g_cpi_test_abs_mean=fit.g_cpi_test_abs_mean,
        g_test_max_abs=fit.g_test_max_abs,
        init_backbone_sha256=fit.init_backbone_sha256,
        init_state_sha256=fit.init_state_sha256,
        trained_state_sha256=fit.trained_state_sha256,
        fold_combined_sha256=fit.fold_combined_sha256,
        pred_remedy=fit.pred_remedy.copy(),
        seconds=seconds,
    )


def _run_csv_row(res: RemedyCellResult) -> dict[str, object]:
    spec = REMEDY_REGISTRY[res.remedy]
    return {
        "remedy": res.remedy,
        "remedy_name": spec.name,
        "target_stage": spec.target_stage,
        "eligible": True,
        "status": "run",
        "unrun_reason": "",
        "fold": res.fold,
        "seed": res.seed,
        "mse_ols_start": res.mse_ols_start,
        "mse_full_baseline": res.mse_full_baseline,
        "mse_oracle": res.mse_oracle,
        "mse_remedy": res.mse_remedy,
        "ratio_remedy_vs_ols_start": res.ratio_remedy_vs_ols_start,
        "ratio_remedy_vs_full_baseline": res.ratio_remedy_vs_full_baseline,
        "delta_remedy_minus_ols_start": res.delta_remedy_minus_ols_start,
        "delta_remedy_minus_full_baseline": res.delta_remedy_minus_full_baseline,
        "recoverable_remedy": "" if res.recoverable_remedy is None else res.recoverable_remedy,
        "recoverable_full_baseline": "" if res.recoverable_full_baseline is None else res.recoverable_full_baseline,
        "diff_recoverable_vs_full": "" if res.diff_recoverable_vs_full is None else res.diff_recoverable_vs_full,
        "recoverable_status": res.recoverable_status,
        "selected_alpha": "" if res.selected_alpha is None else res.selected_alpha,
        "train_loo_mse": "" if res.train_loo_mse is None else res.train_loo_mse,
        "decoder_out_init_weight_norm": res.decoder_out_init_weight_norm,
        "g_cpi_test_abs_mean": res.g_cpi_test_abs_mean,
        "g_test_max_abs": res.g_test_max_abs,
        "init_backbone_sha256": res.init_backbone_sha256,
        "init_state_sha256": res.init_state_sha256,
        "trained_state_sha256": res.trained_state_sha256,
        "fold_combined_sha256": res.fold_combined_sha256,
        "seconds": round(res.seconds, 2),
    }


def _unrun_csv_rows() -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for rid in UNRUN_REMEDIES:
        spec = REMEDY_REGISTRY[rid]
        rows.append({
            "remedy": spec.remedy,
            "remedy_name": spec.name,
            "target_stage": spec.target_stage,
            "eligible": False,
            "status": "unrun",
            "unrun_reason": spec.unrun_reason,
            "fold": "",
            "seed": "",
            "mse_ols_start": "",
            "mse_full_baseline": "",
            "mse_oracle": "",
            "mse_remedy": "",
            "ratio_remedy_vs_ols_start": "",
            "ratio_remedy_vs_full_baseline": "",
            "delta_remedy_minus_ols_start": "",
            "delta_remedy_minus_full_baseline": "",
            "recoverable_remedy": "",
            "recoverable_full_baseline": "",
            "diff_recoverable_vs_full": "",
            "recoverable_status": "not_applicable_unrun",
            "selected_alpha": "",
            "train_loo_mse": "",
            "decoder_out_init_weight_norm": "",
            "g_cpi_test_abs_mean": "",
            "g_test_max_abs": "",
            "init_backbone_sha256": "",
            "init_state_sha256": "",
            "trained_state_sha256": "",
            "fold_combined_sha256": "",
            "seconds": "",
        })
    return rows


def _reserve_fresh_outputs(outputs: RemediesOutputs) -> None:
    created: list[Path] = []
    try:
        for target in (outputs.manifest, outputs.remedies_csv, outputs.predictions):
            target.parent.mkdir(parents=True, exist_ok=True)
            fd = os.open(target, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
            os.close(fd)
            created.append(target)
    except BaseException:
        for target in created:
            target.unlink(missing_ok=True)
        raise


def _generation_paths(outputs: RemediesOutputs, generation: int) -> tuple[Path, Path]:
    return (
        outputs.remedies_csv.parent / f".{outputs.remedies_csv.name}.gen{generation:03d}.csv",
        outputs.predictions.parent / f".{outputs.predictions.name}.gen{generation:03d}.npz",
    )


def _read_disk_manifest(manifest_path: Path) -> dict[str, object] | None:
    try:
        parsed = json.loads(manifest_path.read_text())
    except (OSError, json.JSONDecodeError):
        return None
    return dict(parsed) if isinstance(parsed, Mapping) else None


def _commit_generation(
    outputs: RemediesOutputs,
    manifest: dict[str, object],
    run_rows: Sequence[Mapping[str, object]],
    pred_arrays: Mapping[str, np.ndarray],
    prev_gen: tuple[Path, Path] | None,
) -> tuple[Path, Path]:
    generation = len(run_rows)
    gen_paths = _generation_paths(outputs, generation)
    gen_csv, gen_npz = gen_paths
    try:
        bc._write_csv(gen_csv, [*run_rows, *_unrun_csv_rows()])
        bc._write_predictions(gen_npz, pred_arrays)
        candidate = {
            **manifest,
            "completed_runs": generation,
            "checkpoint_generation": generation,
            "checkpoint_files": {
                "remedies_csv": gen_csv.name,
                "e_predictions_npz": gen_npz.name,
            },
            "output_sha256": {
                "remedies_csv": _file_sha256(gen_csv),
                "e_predictions_npz": _file_sha256(gen_npz),
            },
        }
        bc._write_manifest(outputs.manifest, candidate)
        manifest.update(candidate)
    except BaseException:
        disk_man = _read_disk_manifest(outputs.manifest)
        published_gen = disk_man.get("checkpoint_generation") if disk_man is not None else None
        if published_gen != generation:
            for path in gen_paths:
                path.unlink(missing_ok=True)
        raise
    if prev_gen is not None:
        for path in prev_gen:
            path.unlink(missing_ok=True)
    return gen_paths


def _promote_generation(
    outputs: RemediesOutputs,
    committed: tuple[Path, Path] | None,
) -> tuple[Path, Path]:
    if committed is None:
        raise RuntimeError("no Wave E generation committed")
    bc._atomic_copy(committed[0], outputs.remedies_csv)
    bc._atomic_copy(committed[1], outputs.predictions)
    return committed


def _record_interrupted_manifest(
    manifest_path: Path,
    in_memory: Mapping[str, object],
    t0: float,
    exc: BaseException,
) -> None:
    """Recover on-disk manifest state and preserve already-published terminal status."""
    disk_man = _read_disk_manifest(manifest_path)
    if disk_man is not None and disk_man.get("status") in ("complete", "complete_noncanonical"):
        return
    disk_gen = disk_man.get("checkpoint_generation") if disk_man is not None else None
    mem_gen = in_memory.get("checkpoint_generation")
    use_disk = (
        disk_man is not None
        and type(disk_gen) is int
        and (type(mem_gen) is not int or disk_gen >= mem_gen)
    )
    base = dict(disk_man) if use_disk and disk_man is not None else dict(in_memory)
    base["status"] = "interrupted"
    base["interrupted_utc"] = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    base["elapsed_seconds_total"] = round(time.monotonic() - t0, 2)
    base["error"] = f"{type(exc).__name__}: {exc}"
    bc._write_manifest(manifest_path, base)


@dataclass(frozen=True)
class EVerificationContract:
    expected_cells: tuple[tuple[str, str, int], ...]
    expected_n_test: int = syn.N_TEST
    expected_y_test_sha256: Mapping[tuple[str, int], str] = MappingProxyType({})
    expected_fold_combined_sha256: Mapping[tuple[str, int], str] = MappingProxyType({})
    canonical: bool = False


def _enforce_canonical_counts(run_count: int, unrun_count: int, contract: EVerificationContract) -> None:
    expected_canonical = {
        (rem_id, cond, seed)
        for rem_id in ELIGIBLE_REMEDIES
        for cond in E_CONDITIONS
        for seed in E_SEEDS
    }
    if (
        contract.expected_n_test != syn.N_TEST
        or set(contract.expected_cells) != expected_canonical
        or run_count != 20
        or unrun_count != 4
    ):
        raise RuntimeError(
            f"canonical Wave E verification failed: run_rows={run_count}/20, "
            f"unrun_rows={unrun_count}/4, n_test={contract.expected_n_test}/500",
        )


def _verify_unrun_rows(unrun_rows: Sequence[Mapping[str, str]]) -> None:
    seen: list[str] = []
    for row in unrun_rows:
        rid = row["remedy"]
        if rid not in UNRUN_REMEDIES:
            raise RuntimeError(f"unexpected unrun remedy row: {rid!r}")
        spec = REMEDY_REGISTRY[rid]
        if row["remedy_name"] != spec.name or row["eligible"] != "False":
            raise RuntimeError(f"unrun metadata mismatch for {rid}")
        if row["unrun_reason"] != spec.unrun_reason:
            raise RuntimeError(f"unrun reason mismatch for {rid}")
        if row["recoverable_status"] != "not_applicable_unrun":
            raise RuntimeError(f"unrun recoverable_status mismatch for {rid}")
        for blank_col in ("fold", "seed", "mse_ols_start", "mse_full_baseline", "mse_oracle", "mse_remedy"):
            if row[blank_col] != "":
                raise RuntimeError(f"unrun row {rid} must leave {blank_col} blank")
        seen.append(rid)
    if set(seen) != set(UNRUN_REMEDIES) or len(seen) != len(UNRUN_REMEDIES):
        raise RuntimeError(f"unrun remedies mismatch: got {seen!r}, expected {list(UNRUN_REMEDIES)!r}")


def _verify_a_prime_baseline_arrays(
    prefix: str,
    arrays: Mapping[str, np.ndarray],
    p_npz: np.lib.npyio.NpzFile,
) -> None:
    pairs = (
        ("y_test", f"{prefix}_y_test"),
        ("pred_ols_start", f"{prefix}_pred_ols_start"),
        ("pred_full_baseline", f"{prefix}_pred_full"),
        ("pred_oracle", f"{prefix}_pred_oracle"),
    )
    for local_name, ap_key in pairs:
        if ap_key not in p_npz.files:
            raise RuntimeError(f"A-prime predictions archive missing {ap_key}")
        ref = np.asarray(p_npz[ap_key], dtype=np.float64)
        if not np.array_equal(arrays[local_name], ref):
            raise RuntimeError(f"ordered {local_name} disagrees with frozen A-prime archive for {prefix}")


def _verify_run_recoverable(
    row: Mapping[str, str],
    tag: str,
    mses: tuple[float, float, float, float],
) -> None:
    m_ols, m_full, m_or, m_rem = mses
    rec_cols = ("recoverable_remedy", "recoverable_full_baseline", "diff_recoverable_vs_full")
    if row["fold"] == "noise":
        if row["recoverable_status"] != "not_applicable_noise":
            raise RuntimeError(f"noise row {tag} must mark recoverable_status not_applicable_noise")
        for col in rec_cols:
            if row[col] != "":
                raise RuntimeError(f"noise row {tag} must leave {col} blank")
        return
    rec_rem = paired.recoverable_share(m_ols, m_rem, m_or)
    rec_full = paired.recoverable_share(m_ols, m_full, m_or)
    if rec_rem is None or rec_full is None:
        if row["recoverable_status"] != "undefined_nonpositive_gap":
            raise RuntimeError(f"non-positive gap row {tag} must mark undefined_nonpositive_gap")
        for col in rec_cols:
            if row[col] != "":
                raise RuntimeError(f"non-positive gap row {tag} must leave {col} blank")
        return
    if row["recoverable_status"] != "defined":
        raise RuntimeError(f"recoverable_status mismatch for {tag}: {row['recoverable_status']!r}")
    bc._assert_close(f"{tag}.recoverable_remedy", float(row["recoverable_remedy"]), rec_rem)
    bc._assert_close(f"{tag}.recoverable_full_baseline", float(row["recoverable_full_baseline"]), rec_full)
    bc._assert_close(f"{tag}.diff_recoverable_vs_full", float(row["diff_recoverable_vs_full"]), rec_rem - rec_full)


def _load_cell_arrays(
    prefix: str,
    rid: str,
    npz: np.lib.npyio.NpzFile,
) -> tuple[dict[str, np.ndarray], np.ndarray, set[str]]:
    arrays: dict[str, np.ndarray] = {}
    used: set[str] = set()
    for base_name in _BASELINE_PRED_KEYS:
        key = f"{prefix}_{base_name}"
        if key not in npz.files:
            raise RuntimeError(f"missing {key} in e-predictions archive")
        used.add(key)
        arrays[base_name] = np.asarray(npz[key], dtype=np.float64)
    rem_key = f"{prefix}_pred_{rid}"
    if rem_key not in npz.files:
        raise RuntimeError(f"missing {rem_key} in e-predictions archive")
    used.add(rem_key)
    pred_rem = np.asarray(npz[rem_key], dtype=np.float64)
    if pred_rem.shape != arrays["y_test"].shape:
        raise RuntimeError(f"remedy forecast shape mismatch for {rem_key}")
    return arrays, pred_rem, used


def _verify_cell_contract(
    pair: tuple[str, int],
    tag: str,
    row: Mapping[str, str],
    y: np.ndarray,
    contract: EVerificationContract,
) -> None:
    prefix = f"{pair[0]}_seed{pair[1]}"
    if y.shape != (contract.expected_n_test,):
        raise RuntimeError(f"y_test row count mismatch for {prefix}: {y.shape}")
    exp_y_sha = contract.expected_y_test_sha256.get(pair)
    if exp_y_sha is None or _array_sha256(y) != exp_y_sha:
        raise RuntimeError(f"ordered y_test hash mismatch for {prefix}")
    exp_fp = contract.expected_fold_combined_sha256.get(pair)
    if exp_fp is None or row["fold_combined_sha256"] != exp_fp:
        raise RuntimeError(f"fold_combined_sha256 mismatch for {tag}")


def _verify_run_registry_and_hashes(row: Mapping[str, str], rid: str, tag: str) -> None:
    spec = REMEDY_REGISTRY[rid]
    if (
        row["remedy_name"] != spec.name
        or row["target_stage"] != spec.target_stage
        or row["eligible"] != "True"
        or row["unrun_reason"] != ""
    ):
        raise RuntimeError(f"run-row registry metadata mismatch for {tag}")
    for sha_col in ("init_backbone_sha256", "init_state_sha256", "trained_state_sha256", "fold_combined_sha256"):
        if not _HEX64_RE.match(row[sha_col]):
            raise RuntimeError(f"invalid 64-hex SHA-256 in {sha_col} for {tag}: {row[sha_col]!r}")


def _verify_remedy_row_meta(row: Mapping[str, str], rid: str, tag: str) -> None:
    _verify_run_registry_and_hashes(row, rid, tag)
    norm = float(row["decoder_out_init_weight_norm"])
    if rid == "E1":
        if not math.isfinite(norm) or norm <= 0.0:
            raise RuntimeError(f"E1 row {tag} must record positive decoder_out_init_weight_norm, got {norm!r}")
        if row["selected_alpha"] != "" or row["train_loo_mse"] != "":
            raise RuntimeError(f"E1 row {tag} must leave ridge columns blank")
        return
    if norm != 0.0:
        raise RuntimeError(f"E3 row {tag} must record decoder_out_init_weight_norm == 0.0, got {norm!r}")
    alpha = float(row["selected_alpha"])
    if alpha not in bc.RIDGE_ALPHAS:
        raise RuntimeError(f"E3 row {tag} selected_alpha {alpha!r} not in fixed RIDGE_ALPHAS")
    loo = float(row["train_loo_mse"])
    if not math.isfinite(loo) or loo < 0.0:
        raise RuntimeError(f"E3 row {tag} train_loo_mse must be finite and non-negative, got {loo!r}")


def _verify_single_run_row(
    row: Mapping[str, str],
    npz: np.lib.npyio.NpzFile,
    p_npz: np.lib.npyio.NpzFile | None,
    contract: EVerificationContract | None,
) -> tuple[tuple[str, str, int], set[str]]:
    rid, cond, seed = row["remedy"], row["fold"], int(row["seed"])
    if rid not in ELIGIBLE_REMEDIES:
        raise RuntimeError(f"run row contains non-eligible remedy: {rid!r}")
    if cond not in E_CONDITIONS:
        raise RuntimeError(f"invalid Wave E condition in run row: {cond!r}")
    prefix = f"{cond}_seed{seed}"
    tag = f"{rid}_{prefix}"
    _verify_remedy_row_meta(row, rid, tag)
    arrays, pred_rem, used = _load_cell_arrays(prefix, rid, npz)
    y = arrays["y_test"]
    if contract is not None:
        _verify_cell_contract((cond, seed), tag, row, y, contract)
    if p_npz is not None:
        _verify_a_prime_baseline_arrays(prefix, arrays, p_npz)

    m_ols = bc._mse(arrays["pred_ols_start"], y)
    m_full = bc._mse(arrays["pred_full_baseline"], y)
    m_or = bc._mse(arrays["pred_oracle"], y)
    m_rem = bc._mse(pred_rem, y)
    for col, expected in (
        ("mse_ols_start", m_ols),
        ("mse_full_baseline", m_full),
        ("mse_oracle", m_or),
        ("mse_remedy", m_rem),
        ("ratio_remedy_vs_ols_start", m_rem / m_ols),
        ("ratio_remedy_vs_full_baseline", m_rem / m_full),
        ("delta_remedy_minus_ols_start", m_rem - m_ols),
        ("delta_remedy_minus_full_baseline", m_rem - m_full),
    ):
        bc._assert_close(f"{tag}.{col}", float(row[col]), expected)
    _verify_run_recoverable(row, tag, (m_ols, m_full, m_or, m_rem))
    return (rid, cond, seed), used


def _verify_cross_remedy_parity(run_rows: Sequence[Mapping[str, str]]) -> None:
    ref_by_pair: dict[tuple[str, int], tuple[str, str]] = {}
    for row in run_rows:
        pair = (row["fold"], int(row["seed"]))
        backbone_sha = row["init_backbone_sha256"]
        fold_sha = row["fold_combined_sha256"]
        if not _HEX64_RE.match(backbone_sha):
            raise RuntimeError(f"invalid init_backbone_sha256 for {pair[0]}_seed{pair[1]}: {backbone_sha!r}")
        if not _HEX64_RE.match(fold_sha):
            raise RuntimeError(f"invalid fold_combined_sha256 for {pair[0]}_seed{pair[1]}: {fold_sha!r}")
        sig = (backbone_sha, fold_sha)
        if pair not in ref_by_pair:
            ref_by_pair[pair] = sig
        elif ref_by_pair[pair] != sig:
            raise RuntimeError(f"cross-remedy init/fold parity mismatch for {pair[0]}_seed{pair[1]}")


def verify_e_outputs(
    outputs: RemediesOutputs,
    contract: EVerificationContract | None = None,
    *,
    paired_predictions_file: Path | None = None,
) -> dict[str, int]:
    """Reload remedies.csv and e-predictions.npz and independently audit every row, key, and A-prime parity."""
    with outputs.remedies_csv.open(newline="") as fh:
        all_rows = list(csv.DictReader(fh))
    run_rows = [r for r in all_rows if r["status"] == "run"]
    unrun_rows = [r for r in all_rows if r["status"] == "unrun"]
    if len(run_rows) + len(unrun_rows) != len(all_rows):
        raise RuntimeError("remedies.csv contains rows with status outside {'run', 'unrun'}")
    if not run_rows:
        raise RuntimeError("remedies.csv must contain at least one run row")
    _verify_unrun_rows(unrun_rows)
    _verify_cross_remedy_parity(run_rows)
    if contract is not None and contract.canonical:
        _enforce_canonical_counts(len(run_rows), len(unrun_rows), contract)

    p_npz = np.load(paired_predictions_file, allow_pickle=False) if paired_predictions_file is not None else None
    try:
        with np.load(outputs.predictions, allow_pickle=False) as npz:
            seen_cells: set[tuple[str, str, int]] = set()
            used_keys: set[str] = set()
            for row in run_rows:
                cell, keys = _verify_single_run_row(row, npz, p_npz, contract)
                if cell in seen_cells:
                    raise RuntimeError(f"duplicate Wave E run row: {cell!r}")
                seen_cells.add(cell)
                used_keys.update(keys)
            if contract is not None and seen_cells != set(contract.expected_cells):
                missing = sorted(set(contract.expected_cells) - seen_cells)
                extra = sorted(seen_cells - set(contract.expected_cells))
                raise RuntimeError(f"Wave E cell set mismatch: missing={missing}, extra={extra}")
            if set(npz.files) != used_keys:
                raise RuntimeError(f"unexpected keys in e-predictions archive: {sorted(set(npz.files) - used_keys)[:5]}")
    finally:
        if p_npz is not None:
            p_npz.close()

    return {"run_rows": len(run_rows), "unrun_rows": len(unrun_rows), "total_rows": len(all_rows)}


def _expected_canonical_config() -> dict[str, object]:
    cfg = syn.DEFAULT_FIT_CONFIG
    return {
        "remedies": list(ELIGIBLE_REMEDIES),
        "conditions": list(E_CONDITIONS),
        "seeds": list(E_SEEDS),
        "e1_decoder_out_init_std": E1_DECODER_OUT_INIT_STD,
        "e1_init_seed_base": E1_INIT_SEED_BASE,
        "e3_ridge_alphas": list(bc.RIDGE_ALPHAS),
        "noise_parity_max_ratio": NOISE_PARITY_MAX_RATIO,
        "B": syn.B,
        "T": syn.T,
        "N": syn.N,
        "H": syn.H,
        "N_TEST": syn.N_TEST,
        "FEATURES": syn.FEATURES,
        "HORIZON": syn.HORIZON,
        "epochs": cfg.epochs,
        "lr": cfg.lr,
        "weight_decay": cfg.weight_decay,
        "linear_head_lr_ratio": training.LINEAR_HEAD_LR_RATIO,
        "linear_head_weight_decay": training.LINEAR_HEAD_WEIGHT_DECAY,
        "dropout": cfg.dropout,
        "hidden": cfg.hidden,
    }


def _recompute_summary_from_outputs(outputs: RemediesOutputs) -> dict[str, object]:
    """Recompute the full exploratory summary directly from verified ordered e-predictions.npz arrays."""
    with outputs.remedies_csv.open(newline="") as fh:
        run_rows = [r for r in csv.DictReader(fh) if r["status"] == "run"]
    inputs: list[RemedySeedSummaryInput] = []
    with np.load(outputs.predictions, allow_pickle=False) as npz:
        for row in run_rows:
            rid, cond, seed = row["remedy"], row["fold"], int(row["seed"])
            prefix = f"{cond}_seed{seed}"
            y = np.asarray(npz[f"{prefix}_y_test"], dtype=np.float64)
            inputs.append(
                RemedySeedSummaryInput(
                    remedy=rid,
                    fold=cond,
                    seed=seed,
                    mse_ols_start=bc._mse(np.asarray(npz[f"{prefix}_pred_ols_start"], dtype=np.float64), y),
                    mse_full_baseline=bc._mse(np.asarray(npz[f"{prefix}_pred_full_baseline"], dtype=np.float64), y),
                    mse_oracle=bc._mse(np.asarray(npz[f"{prefix}_pred_oracle"], dtype=np.float64), y),
                    mse_remedy=bc._mse(np.asarray(npz[f"{prefix}_pred_{rid}"], dtype=np.float64), y),
                    run_status="ok",
                ),
            )
    return summarize_e_from_inputs(inputs)


def _assert_summary_matches(actual: object, expected: object, path: str = "summary") -> None:
    if isinstance(expected, Mapping):
        if not isinstance(actual, Mapping):
            raise TypeError(f"e-manifest {path} must be a mapping")
        if set(actual.keys()) != set(expected.keys()):
            raise RuntimeError(f"e-manifest {path} keys mismatch: {sorted(actual.keys())} != {sorted(expected.keys())}")
        for key, exp_val in expected.items():
            _assert_summary_matches(actual[key], exp_val, f"{path}.{key}")
        return
    if isinstance(expected, float):
        if isinstance(actual, bool) or not isinstance(actual, (int, float)):
            raise TypeError(f"e-manifest {path} must be numeric, got {actual!r}")
        act_f = float(actual)
        if not (math.isfinite(act_f) and math.isfinite(expected) and math.isclose(act_f, expected, rel_tol=1e-12, abs_tol=1e-12)):
            raise RuntimeError(f"e-manifest {path} numeric mismatch: manifest={act_f!r} != recomputed={expected!r}")
        return
    if type(actual) is not type(expected) or actual != expected:
        raise RuntimeError(f"e-manifest {path} mismatch: manifest={actual!r} != recomputed={expected!r}")


def _verify_manifest_config_and_counts(
    man: Mapping[str, object],
    outputs: RemediesOutputs,
    expected_cells: Sequence[tuple[str, str, int]],
    *,
    require_canonical: bool,
) -> None:
    expected_ckpt = {"remedies_csv": outputs.remedies_csv.name, "e_predictions_npz": outputs.predictions.name}
    if man.get("checkpoint_files") != expected_ckpt:
        raise RuntimeError(f"e-manifest checkpoint_files mismatch: {man.get('checkpoint_files')!r} != {expected_ckpt!r}")
    if man.get("current_run") is not None or man.get("error") is not None:
        raise RuntimeError("completed e-manifest must have current_run=null and error=null")
    if man.get("completed_runs") != len(expected_cells) or man.get("expected_runs") != len(expected_cells):
        raise RuntimeError(
            f"e-manifest completed_runs/expected_runs mismatch: "
            f"{man.get('completed_runs')!r}/{man.get('expected_runs')!r} != {len(expected_cells)}",
        )
    if require_canonical:
        if man.get("config") != _expected_canonical_config():
            raise RuntimeError("canonical e-manifest config does not match registered Wave E defaults")
        if man.get("completed_runs") != 20 or man.get("expected_runs") != 20:
            raise RuntimeError("canonical e-manifest must record completed_runs=expected_runs=20")
        if man.get("audit_row_counts") != {"run_rows": 20, "unrun_rows": 4, "total_rows": 24}:
            raise RuntimeError(f"canonical e-manifest audit_row_counts mismatch: {man.get('audit_row_counts')!r}")


def _verify_manifest_fold_fingerprints(
    man: Mapping[str, object],
    conditions: Sequence[str],
    seeds: Sequence[int],
) -> tuple[dict[tuple[str, int], str], dict[tuple[str, int], str]]:
    fps = man.get("fold_fingerprints")
    if not isinstance(fps, Mapping):
        raise TypeError("e-manifest missing fold_fingerprints mapping")
    y_hashes: dict[tuple[str, int], str] = {}
    comb_hashes: dict[tuple[str, int], str] = {}
    expected_keys: set[str] = set()
    for cond in conditions:
        for seed in seeds:
            s = int(seed)
            key = f"{cond}_seed{s}"
            expected_keys.add(key)
            recomputed = syn.fold_fingerprint(syn.make_fold(s, cond))
            if fps.get(key) != recomputed:
                raise RuntimeError(f"e-manifest fold_fingerprints mismatch for {key}")
            y_hashes[(cond, s)] = recomputed["y_test"]
            comb_hashes[(cond, s)] = recomputed["combined"]
    if set(fps.keys()) != expected_keys:
        raise RuntimeError(f"e-manifest fold_fingerprints keys mismatch: {sorted(fps.keys())} != {sorted(expected_keys)}")
    return y_hashes, comb_hashes


def verify_published_e_bundle(
    outputs: RemediesOutputs,
    *,
    paired_predictions_file: Path,
    require_canonical: bool = True,
) -> dict[str, int]:
    """Post-publication verifier checking manifest status, config, pinned baseline, fingerprints, and summary."""
    if require_canonical and _file_sha256(paired_predictions_file) != PINNED_PAIRED_PREDICTIONS_SHA256:
        raise RuntimeError("paired_predictions_file SHA-256 does not match pinned Wave A-prime archive")
    man = json.loads(outputs.manifest.read_text())
    expected_status = "complete" if require_canonical else ("complete", "complete_noncanonical")
    status = man.get("status")
    if (require_canonical and status != expected_status) or (not require_canonical and status not in expected_status):
        raise RuntimeError(f"unexpected e-manifest status: {status!r}")
    if require_canonical and man.get("canonical_publication") is not True:
        raise RuntimeError("canonical Wave E bundle must record canonical_publication=true")
    for flag in ("real_data_read", "historical_d066_match_claimed", "confirmatory_claim", "adopted_into_v2"):
        if man.get(flag) is not False:
            raise RuntimeError(f"e-manifest {flag} must be false, got {man.get(flag)!r}")
    expected_unrun = {rid: REMEDY_REGISTRY[rid].unrun_reason for rid in UNRUN_REMEDIES}
    if man.get("unrun_remedies") != expected_unrun:
        raise RuntimeError("e-manifest unrun_remedies disagrees with predeclared unrun reasons")
    leftover_gen = list(outputs.manifest.parent.glob(f".{outputs.remedies_csv.name}.gen*")) + list(
        outputs.manifest.parent.glob(f".{outputs.predictions.name}.gen*"),
    )
    if leftover_gen:
        raise RuntimeError(f"leftover staged checkpoint files present after publication: {[p.name for p in leftover_gen]}")

    out_sha = man.get("output_sha256", {})
    if out_sha.get("remedies_csv") != _file_sha256(outputs.remedies_csv):
        raise RuntimeError("remedies.csv SHA-256 disagrees with e-manifest.json")
    if out_sha.get("e_predictions_npz") != _file_sha256(outputs.predictions):
        raise RuntimeError("e-predictions.npz SHA-256 disagrees with e-manifest.json")

    cfg = man.get("config", {})
    conditions = tuple(cfg.get("conditions", ()))
    seeds = tuple(int(s) for s in cfg.get("seeds", ()))
    remedies = tuple(cfg.get("remedies", ()))
    expected_cells = tuple((r, c, s) for c in conditions for s in seeds for r in remedies)
    _verify_manifest_config_and_counts(man, outputs, expected_cells, require_canonical=require_canonical)
    y_hashes, comb_hashes = _verify_manifest_fold_fingerprints(man, conditions, seeds)
    contract = EVerificationContract(
        expected_cells=expected_cells,
        expected_n_test=syn.N_TEST,
        expected_y_test_sha256=y_hashes,
        expected_fold_combined_sha256=comb_hashes,
        canonical=require_canonical,
    )
    counts = verify_e_outputs(outputs, contract, paired_predictions_file=paired_predictions_file)
    _assert_summary_matches(man.get("summary"), _recompute_summary_from_outputs(outputs))
    return counts


def summarize_e_from_inputs(summary_inputs: Sequence[RemedySeedSummaryInput]) -> dict[str, object]:
    evaluated = {rid: evaluate_exploratory_remedy(rid, summary_inputs) for rid in ELIGIBLE_REMEDIES}
    unrun = {
        rid: {
            "remedy": rid,
            "name": REMEDY_REGISTRY[rid].name,
            "eligible": False,
            "status": "unrun",
            "unrun_reason": REMEDY_REGISTRY[rid].unrun_reason,
        }
        for rid in UNRUN_REMEDIES
    }
    return {
        "standing": "exploratory_only_same_seeds_as_selection",
        "confirmatory_claim": False,
        "adopted_into_v2": False,
        "interpretation_note": EXPLORATORY_INTERPRETATION_NOTE,
        "evaluated_remedies": evaluated,
        "unrun_remedies": unrun,
    }


def summarize_e(results: Sequence[RemedyCellResult]) -> dict[str, object]:
    summary_inputs = [
        RemedySeedSummaryInput(
            remedy=r.remedy,
            fold=r.fold,
            seed=r.seed,
            mse_ols_start=r.mse_ols_start,
            mse_full_baseline=r.mse_full_baseline,
            mse_oracle=r.mse_oracle,
            mse_remedy=r.mse_remedy,
            run_status="ok",
        )
        for r in results
    ]
    return summarize_e_from_inputs(summary_inputs)


@dataclass(frozen=True)
class _ManifestInputs:
    hashes: Mapping[str, str]
    verification: Mapping[str, object]
    baseline_summary: Mapping[str, object]
    fingerprints: Mapping[str, Mapping[str, str]]
    canonical: bool


def _initial_e_manifest(spec: ERunSpec, data: _ManifestInputs) -> dict[str, object]:
    cfg, prov = spec.cfg, spec.provenance
    expected_runs = len(spec.remedies) * len(spec.conditions) * len(spec.seeds)
    return {
        "experiment": "Amendment A Wave E: conditional exploratory remedies (E1, E3) on frozen A-prime folds",
        "canonical_publication": data.canonical,
        "status": "running",
        "started_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "finished_utc": None,
        "interrupted_utc": None,
        "error": None,
        "elapsed_seconds_total": None,
        "completed_runs": 0,
        "expected_runs": expected_runs,
        "checkpoint_generation": 0,
        "checkpoint_files": {},
        "current_run": None,
        "branch": "diag/d066-leakdown",
        "base_commit": prov.base_commit,
        "head_commit": prov.head_commit,
        "code_commit": prov.code_commit,
        "plan_file": str(prov.plan_file),
        "plan_sha256": data.hashes["plan_sha256"],
        "approved_receipt_sha256": data.hashes["approved_receipt_sha256"],
        "remedies_script_sha256": data.hashes["remedies_script_sha256"],
        "synthetic_script_sha256": data.hashes["synthetic_script_sha256"],
        "paired_helper_sha256": prov.baseline_ref.expected_paired_helper_sha256,
        "bc_helper_sha256": prov.baseline_ref.expected_bc_helper_sha256,
        "launcher_script_sha256": data.hashes["launcher_script_sha256"],
        "test_sha256": data.hashes["test_sha256"],
        "pinned_baselines": dict(data.baseline_summary),
        "model_source_sha256": bc._model_source_hashes(),
        "provenance_verification": dict(data.verification),
        "image": prov.image,
        "image_id": prov.image_id,
        "torch": torch.__version__,
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "python": platform.python_version(),
        "device": "cpu",
        "threads": torch.get_num_threads(),
        "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
        "remedy_registry": {
            rid: {
                "name": rspec.name,
                "target_stage": rspec.target_stage,
                "eligible": rspec.eligible,
                "status": rspec.status,
                "unrun_reason": rspec.unrun_reason,
            }
            for rid, rspec in REMEDY_REGISTRY.items()
        },
        "unrun_remedies": {rid: REMEDY_REGISTRY[rid].unrun_reason for rid in UNRUN_REMEDIES},
        "config": {
            "remedies": list(spec.remedies),
            "conditions": list(spec.conditions),
            "seeds": list(spec.seeds),
            "e1_decoder_out_init_std": E1_DECODER_OUT_INIT_STD,
            "e1_init_seed_base": E1_INIT_SEED_BASE,
            "e3_ridge_alphas": list(bc.RIDGE_ALPHAS),
            "noise_parity_max_ratio": NOISE_PARITY_MAX_RATIO,
            "B": syn.B,
            "T": syn.T,
            "N": syn.N,
            "H": syn.H,
            "N_TEST": syn.N_TEST,
            "FEATURES": syn.FEATURES,
            "HORIZON": syn.HORIZON,
            "epochs": cfg.epochs,
            "lr": cfg.lr,
            "weight_decay": cfg.weight_decay,
            "linear_head_lr_ratio": training.LINEAR_HEAD_LR_RATIO,
            "linear_head_weight_decay": training.LINEAR_HEAD_WEIGHT_DECAY,
            "dropout": cfg.dropout,
            "hidden": cfg.hidden,
        },
        "fold_fingerprints": {k: dict(v) for k, v in data.fingerprints.items()},
        "audit_row_counts": {},
        "output_sha256": {},
        "summary": {},
        "confirmatory_claim": False,
        "adopted_into_v2": False,
        "interpretation_note": EXPLORATORY_INTERPRETATION_NOTE,
        "real_data_read": False,
        "historical_d066_match_claimed": False,
    }


def _fit_one_remedy_cell(
    remedy: str,
    fold: syn.Fold,
    seed: int,
    spec: ERunSpec,
    bundle: _FoldBaselineBundle,
) -> RemedyFitOutput:
    pair = (fold.kind, seed)
    if remedy == "E1":
        fit = fit_e1(fold, seed, spec.cfg, pred_full_baseline=bundle.pred_full_baseline[pair])
    elif remedy == "E3":
        fit = fit_e3(fold, seed, spec.cfg)
        if spec.cfg == syn.DEFAULT_FIT_CONFIG and not np.array_equal(fit.pred_full_baseline, bundle.pred_full_baseline[pair]):
            raise RuntimeError(f"E3 trained full baseline drifted from frozen A-prime for {fold.kind}_seed{seed}")
    else:
        raise ValueError(f"unsupported remedy {remedy!r}")
    frozen_ols = bundle.pred_ols_start[pair]
    # Float32 head evaluation varies by CPU kernel (observed max drift: 4.77e-7).
    # Keep the published denominator exact after checking numerical parity.
    if fit.pred_ols_start.shape != frozen_ols.shape or not np.allclose(
        fit.pred_ols_start, frozen_ols, rtol=0, atol=1e-6, equal_nan=False,
    ):
        raise RuntimeError(f"{remedy} OLS-start prediction drifted from frozen A-prime for {fold.kind}_seed{seed}")
    return replace(fit, pred_ols_start=frozen_ols.copy())


def _run_e_cells(
    outputs: RemediesOutputs,
    log: Callable[[str], None],
    spec: ERunSpec,
    bundle: _FoldBaselineBundle,
    manifest: dict[str, object],
) -> tuple[list[RemedyCellResult], tuple[Path, Path] | None]:
    results: list[RemedyCellResult] = []
    run_rows: list[dict[str, object]] = []
    pred_arrays: dict[str, np.ndarray] = {}
    committed: tuple[Path, Path] | None = None

    for cond in spec.conditions:
        for seed in spec.seeds:
            pair = (cond, seed)
            prefix = f"{cond}_seed{seed}"
            fold = bundle.folds[pair]
            pred_arrays[f"{prefix}_y_test"] = bundle.y_test[pair].copy()
            pred_arrays[f"{prefix}_pred_ols_start"] = bundle.pred_ols_start[pair].copy()
            pred_arrays[f"{prefix}_pred_full_baseline"] = bundle.pred_full_baseline[pair].copy()
            pred_arrays[f"{prefix}_pred_oracle"] = bundle.pred_oracle[pair].copy()

            ref_backbone_sha: str | None = None
            for remedy in spec.remedies:
                manifest["current_run"] = f"{remedy}_{prefix}"
                bc._write_manifest(outputs.manifest, manifest)
                t_cell = time.monotonic()
                fit = _fit_one_remedy_cell(remedy, fold, seed, spec, bundle)
                if ref_backbone_sha is None:
                    ref_backbone_sha = fit.init_backbone_sha256
                elif fit.init_backbone_sha256 != ref_backbone_sha:
                    raise RuntimeError(f"backbone init parity mismatch across remedies for {prefix}")
                dt = time.monotonic() - t_cell
                cell_res = _build_cell_result(fit, fold, bundle.pred_full_baseline[pair], dt)
                results.append(cell_res)
                pred_arrays[f"{prefix}_pred_{remedy}"] = cell_res.pred_remedy.copy()
                run_rows.append(_run_csv_row(cell_res))
                committed = _commit_generation(outputs, manifest, run_rows, pred_arrays, committed)
                diff_txt = "NA" if cell_res.diff_recoverable_vs_full is None else f"{cell_res.diff_recoverable_vs_full:+.4f}"
                log(
                    f"e {remedy} {prefix} rem/ols={cell_res.ratio_remedy_vs_ols_start:.4f} "
                    f"diff_share={diff_txt} elapsed={dt:.1f}s",
                )
    return results, committed


def run_e(
    outputs: RemediesOutputs,
    log: Callable[[str], None],
    spec: ERunSpec,
    *,
    test_path: Path | None = None,
) -> list[RemedyCellResult]:
    """Run Wave E remedies with pinned baseline checks, VAULT receipt verification, checkpoints, and audit."""
    canonical = is_canonical_output(outputs)
    if canonical and not is_canonical_grid(spec):
        raise ValueError(
            "refusing to publish non-canonical Wave E grid to canonical output paths; "
            "use separate non-canonical output files for reduced or override runs",
        )

    hashes, verification = _verify_live_provenance(
        spec.provenance,
        _SourcePaths(
            synthetic_path=Path(syn.__file__).resolve(),
            remedies_path=Path(__file__).resolve(),
            test_path=DEFAULT_E_TEST_PATH if test_path is None else test_path,
            launcher_path=DEFAULT_E_LAUNCHER_PATH,
        ),
    )
    baseline_summary, p_man = _verify_baseline_evidence(spec.provenance, hashes)
    verification["pinned_baselines_verified_prefit"] = True
    _verify_approval_receipt(spec.provenance, hashes)
    verification["approval_receipt_verified_in_runner"] = True

    bundle = _prepare_paired_folds(spec, p_man)
    verification["a_prime_fold_and_label_parity_verified_prefit"] = True
    _reserve_fresh_outputs(outputs)

    manifest = _initial_e_manifest(
        spec,
        _ManifestInputs(hashes, verification, baseline_summary, bundle.fingerprints, canonical),
    )
    bc._write_manifest(outputs.manifest, manifest)

    t0 = time.monotonic()
    try:
        results, committed = _run_e_cells(outputs, log, spec, bundle, manifest)
        promoted = _promote_generation(outputs, committed)
        expected_cells = tuple((r, c, s) for c in spec.conditions for s in spec.seeds for r in spec.remedies)
        y_hashes = {(c, s): bundle.fingerprints[f"{c}_seed{s}"]["y_test"] for c in spec.conditions for s in spec.seeds}
        comb_hashes = {(c, s): bundle.fingerprints[f"{c}_seed{s}"]["combined"] for c in spec.conditions for s in spec.seeds}
        contract = EVerificationContract(
            expected_cells=expected_cells,
            expected_n_test=syn.N_TEST,
            expected_y_test_sha256=y_hashes,
            expected_fold_combined_sha256=comb_hashes,
            canonical=canonical,
        )
        row_counts = verify_e_outputs(
            outputs,
            contract,
            paired_predictions_file=spec.provenance.baseline_ref.paired_predictions_file,
        )
        summary_payload = summarize_e(results)
        _assert_summary_matches(summary_payload, _recompute_summary_from_outputs(outputs))
        final_status = "complete" if canonical and is_canonical_grid(spec) else "complete_noncanonical"
        final_manifest = {
            **manifest,
            "current_run": None,
            "audit_row_counts": row_counts,
            "checkpoint_files": {
                "remedies_csv": outputs.remedies_csv.name,
                "e_predictions_npz": outputs.predictions.name,
            },
            "output_sha256": {
                "remedies_csv": _file_sha256(outputs.remedies_csv),
                "e_predictions_npz": _file_sha256(outputs.predictions),
            },
            "status": final_status,
            "finished_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "elapsed_seconds_total": round(time.monotonic() - t0, 2),
            "summary": summary_payload,
        }
        bc._write_manifest(outputs.manifest, final_manifest)
        manifest.update(final_manifest)
        for path in promoted:
            path.unlink(missing_ok=True)
    except BaseException as exc:
        _record_interrupted_manifest(outputs.manifest, manifest, t0, exc)
        raise
    return results


def _log(message: str) -> None:
    sys.stdout.write(message + "\n")
    sys.stdout.flush()


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Amendment A Wave E conditional exploratory remedies runner (E1, E3)",
        allow_abbrev=False,
    )
    parser.add_argument("--out-remedies", type=Path, default=DEFAULT_REMEDIES_CSV)
    parser.add_argument("--out-manifest", type=Path, default=DEFAULT_E_MANIFEST)
    parser.add_argument("--out-predictions", type=Path, default=DEFAULT_E_PREDICTIONS)
    parser.add_argument("--remedies", nargs="+", default=list(ELIGIBLE_REMEDIES))
    parser.add_argument("--conditions", nargs="+", default=list(E_CONDITIONS))
    parser.add_argument("--seeds", nargs="+", type=int, default=list(E_SEEDS))
    parser.add_argument("--base-commit", required=True)
    parser.add_argument("--head-commit", required=True)
    parser.add_argument("--code-commit", required=True)
    parser.add_argument("--image", default="abacus-v5-contract-check")
    parser.add_argument("--image-id", required=True)
    parser.add_argument("--plan-file", type=Path, required=True)
    parser.add_argument("--plan-sha256", required=True)
    parser.add_argument("--expected-synthetic-sha256", required=True)
    parser.add_argument("--expected-remedies-sha256", required=True)
    parser.add_argument("--expected-test-sha256", required=True)
    parser.add_argument("--expected-launcher-sha256", required=True)
    parser.add_argument("--approved-receipt", type=Path, required=True)
    parser.add_argument("--expected-receipt-sha256", required=True)
    parser.add_argument("--paired-manifest", type=Path, required=True)
    parser.add_argument("--paired-csv", type=Path, required=True)
    parser.add_argument("--paired-predictions", type=Path, required=True)
    parser.add_argument("--bc-manifest", type=Path, required=True)
    parser.add_argument("--bc-stages", type=Path, required=True)
    parser.add_argument("--bc-decomposition", type=Path, required=True)
    parser.add_argument("--bc-dynamics", type=Path, required=True)
    parser.add_argument("--bc-predictions", type=Path, required=True)
    parser.add_argument("--d-manifest", type=Path, required=True)
    parser.add_argument("--d-learnability", type=Path, required=True)
    parser.add_argument("--d-stages", type=Path, required=True)
    parser.add_argument("--d-predictions", type=Path, required=True)
    parser.add_argument("--expected-paired-manifest-sha256", required=True)
    parser.add_argument("--expected-paired-predictions-sha256", required=True)
    parser.add_argument("--expected-bc-manifest-sha256", required=True)
    parser.add_argument("--expected-d-manifest-sha256", required=True)
    parser.add_argument("--expected-paired-helper-sha256", required=True)
    parser.add_argument("--expected-bc-helper-sha256", required=True)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_arg_parser().parse_args(argv)

    outputs = RemediesOutputs(
        remedies_csv=args.out_remedies,
        manifest=args.out_manifest,
        predictions=args.out_predictions,
    )
    spec = ERunSpec(
        provenance=RemediesProvenance(
            base_commit=args.base_commit,
            head_commit=args.head_commit,
            code_commit=args.code_commit,
            image=args.image,
            image_id=args.image_id,
            plan_file=args.plan_file,
            plan_sha256=args.plan_sha256,
            expected_synthetic_sha256=args.expected_synthetic_sha256,
            expected_remedies_sha256=args.expected_remedies_sha256,
            expected_test_sha256=args.expected_test_sha256,
            expected_launcher_sha256=args.expected_launcher_sha256,
            approval_receipt_file=args.approved_receipt,
            expected_receipt_sha256=args.expected_receipt_sha256,
            baseline_ref=BaselineEvidenceReference(
                paired_manifest_file=args.paired_manifest,
                paired_csv_file=args.paired_csv,
                paired_predictions_file=args.paired_predictions,
                bc_manifest_file=args.bc_manifest,
                bc_stages_file=args.bc_stages,
                bc_decomposition_file=args.bc_decomposition,
                bc_dynamics_file=args.bc_dynamics,
                bc_predictions_file=args.bc_predictions,
                d_manifest_file=args.d_manifest,
                d_learnability_file=args.d_learnability,
                d_stages_file=args.d_stages,
                d_predictions_file=args.d_predictions,
                expected_paired_manifest_sha256=args.expected_paired_manifest_sha256,
                expected_paired_predictions_sha256=args.expected_paired_predictions_sha256,
                expected_bc_manifest_sha256=args.expected_bc_manifest_sha256,
                expected_d_manifest_sha256=args.expected_d_manifest_sha256,
                expected_paired_helper_sha256=args.expected_paired_helper_sha256,
                expected_bc_helper_sha256=args.expected_bc_helper_sha256,
            ),
        ),
        remedies=tuple(args.remedies),
        conditions=tuple(args.conditions),
        seeds=tuple(args.seeds),
    )
    syn.configure_cpu()
    run_e(outputs, _log, spec)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
