"""Experiment runner for the light-graph synthetic study (T7, T7b, T8)."""
from __future__ import annotations

from collections.abc import Mapping, Sequence, Set as AbstractSet
from dataclasses import asdict, dataclass
import hashlib
import inspect
import json
import math
from pathlib import Path
import resource
import sys
import time
from types import MappingProxyType
from typing import TypedDict, Unpack, cast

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
import lg_models as lgm  # noqa: E402
import lg_synthetic as lgs  # noqa: E402

__all__ = (
    "APPLICABILITY",
    "CUT_MAX",
    "C_RESCALE_MAX",
    "C_SHRINK_MAX",
    "LIFT_MIN",
    "NOISE_MAX",
    "NOISE_PAIRED_TOL",
    "NO_HARM",
    "OUT_WEIGHT_DECAY",
    "SEEDS_POSITIVE_MIN",
    "VERDICT_FAIL",
    "VERDICT_FAILED_FIT",
    "VERDICT_NOT_APPLICABLE",
    "VERDICT_NOT_EVALUABLE",
    "VERDICT_PASS",
    "VERDICT_UNEVALUATED_DEV",
    "XFIT_FOLDS",
    "X_NOISE_MAX",
    "CellApplicability",
    "CellResult",
    "GateVerdict",
    "applicability_sha256",
    "build_applicability",
    "evaluate_gates",
    "fit_cell",
    "fit_gated",
    "fit_mc1",
    "fit_pc3",
    "fit_ridge_reference",
    "make_cell_optimizer",
    "make_xfit_inner_fold",
    "required_keys",
    "required_keys_for_cell",
    "state_sha256_with_buffers",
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
    VERDICT_NOT_APPLICABLE,
) = (
    "pass",
    "fail",
    "not_evaluable",
    "failed_fit",
    "unevaluated_dev",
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


def _find_named_param(model: nn.Module, target_name: str) -> nn.Parameter | None:
    for name, param in model.named_parameters():
        if name == target_name:
            return param
    return None


def make_cell_optimizer(
    spec: lgm.CellSpec,
    model: STGNN,
    head: ArHead,
    cfg: syn.FitConfig = syn.DEFAULT_FIT_CONFIG,
) -> torch.optim.AdamW:
    """Build AdamW groups matching production training plus cell-specific overrides."""
    linear_heads: list[nn.Module] = [] if _is_frozen_head(spec) else [head]
    groups = training.param_groups(
        model,
        linear_heads=linear_heads,
        lr=cfg.lr,
        weight_decay=cfg.weight_decay,
    )
    opts = dict(spec.options)

    if opts.get("gamma_no_decay"):
        gamma_params = [
            p for name, p in model.named_parameters() if name == "gamma" or name.endswith(".gamma")
        ]
        gamma_ids = {id(p) for p in gamma_params}
        decay_params = cast(list[nn.Parameter], groups[0]["params"])
        no_decay_params = cast(list[nn.Parameter], groups[1]["params"])
        groups[0]["params"] = [p for p in decay_params if id(p) not in gamma_ids]
        no_decay_params.extend(gamma_params)

    if spec.name == "A0W" or "out_weight_decay" in opts:
        out_w = _find_named_param(model, "decoder.out.weight")
        if out_w is None:
            raise ValueError(f"cell {spec.name!r} requires decoder.out.weight for out_weight_decay")
        decay_params = cast(list[nn.Parameter], groups[0]["params"])
        groups[0]["params"] = [p for p in decay_params if p is not out_w]
        out_wd = float(opts.get("out_weight_decay", OUT_WEIGHT_DECAY))
        groups.append({"params": [out_w], "weight_decay": out_wd, "lr": cfg.lr})

    return torch.optim.AdamW(groups, lr=cfg.lr)


def _edge_attr_for(edges: lgs.GraphEdges) -> Tensor | None:
    if edges.edge_q is None or edges.edge_sign is None:
        return None
    neg_log_q = -torch.log10(edges.edge_q.clamp_min(1e-300))
    return torch.stack([neg_log_q, edges.edge_sign], dim=-1).to(dtype=torch.float32)


def _forward_model(
    model: STGNN,
    x: Tensor,
    edges: lgs.GraphEdges,
    linear_terms: Tensor,
    *,
    decoder_zero: bool,
) -> ModelOutput:
    if "edge_attr" in inspect.signature(model.forward).parameters:
        edge_attr = _edge_attr_for(edges)
        if edge_attr is not None:
            return model(
                x,
                edges.edge_index,
                edges.edge_type,
                linear_terms,
                decoder_zero=decoder_zero,
                edge_attr=edge_attr,  # type: ignore[call-arg]
            )
    return model(x, edges.edge_index, edges.edge_type, linear_terms, decoder_zero=decoder_zero)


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


class FitCellKwargs(TypedDict, total=False):
    decoder_zero: bool
    cut: AbstractSet[tuple[int, int]]
    rng: str
    cfg: syn.FitConfig
    cut_name: str


_FIT_CELL_KWARG_NAMES = frozenset({"decoder_zero", "cut", "rng", "cfg", "cut_name"})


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
    edges = lgs.edges_for(fold, spec.tiers, cut=cut)
    model, head, scale = lgm.build_cell(spec, fold, seed, cfg)
    init_sha = syn._state_sha256(model, head)

    fte = torch.tensor(fold.f_test, dtype=torch.float32)
    mean_f32 = np.float32(scale.mean[0].item())
    scale_f32 = np.float32(scale.scale[0].item())
    with torch.no_grad():
        pred_ols_start = (mean_f32 + head(fte).detach().cpu().numpy()).copy()
    pred_oracle = lgs.oracle_predict(fold)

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
        return _evaluate_trained_cell(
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
    elif fold.generator == "screened":
        cand_tr = x_tr[:, -1, 1:, 0].detach().cpu().numpy().astype(np.float64)
        resid_y = lgs.residualise_on_head(f_tr, y_tr)
        resid_c = lgs.residualise_on_head(f_tr, cand_tr)
        screen = lgs.screen_tiers(resid_y, resid_c)
        edge_index, edge_tier, edge_is_true, edge_is_fallback, edge_q, edge_sign = (
            lgs.build_screened_edges(screen, lgs._screened_beta(fold.kind))
        )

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
    ridge_fit = leak.fit_ridge_loocv(
        base.decoder_hidden_train, resid_tr, base.decoder_hidden_test, alphas=leak.RIDGE_ALPHAS
    )
    pred_raw = (base.pred_head.astype(np.float64) + ridge_fit.pred_test).astype(np.float64)
    metrics = _score_metrics(
        _ScoreInputs(
            fold.kind, fold.y_test, base.pred_ols_start, base.pred_oracle, pred_raw, pred_raw
        )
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


def _resolve_bundle_seeds(seeds_seen: set[int]) -> tuple[tuple[int, ...], bool]:
    if seeds_seen == set(lgs.CONFIRM_SEEDS):
        return lgs.CONFIRM_SEEDS, False
    if seeds_seen == set(lgs.DEV_SEEDS):
        return lgs.DEV_SEEDS, True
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
) -> tuple[dict[RowKey, _RowView], tuple[int, ...], bool, list[str]]:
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

    seeds, is_dev = _resolve_bundle_seeds(seeds_seen)
    for cell in cells_seen:
        spec = spec_by_name[cell]
        for req_key in required_keys_for_cell(spec, seeds, app):
            if req_key not in indexed:
                raise ValueError(f"missing required key {req_key}")
        _check_control_keys(indexed, spec, spec_by_name, seeds)

    return indexed, seeds, is_dev, cells_seen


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
    is_dev: bool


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

    if ctx.is_dev:
        leg_gates = MappingProxyType({
            "N1": VERDICT_UNEVALUATED_DEV if app.noise_generators else VERDICT_NOT_APPLICABLE,
            "N2": VERDICT_UNEVALUATED_DEV if app.noise_generators else VERDICT_NOT_APPLICABLE,
            "L-strong": VERDICT_UNEVALUATED_DEV if app.signal_generators else VERDICT_NOT_APPLICABLE,
            "H-moderate": VERDICT_UNEVALUATED_DEV if app.signal_generators else VERDICT_NOT_APPLICABLE,
            "Path": VERDICT_UNEVALUATED_DEV if app.path_cut is not None else VERDICT_NOT_APPLICABLE,
            "Bypass": VERDICT_UNEVALUATED_DEV if app.bypass_cuts else VERDICT_NOT_APPLICABLE,
        })
        exp_gates = MappingProxyType({
            "X-M": VERDICT_UNEVALUATED_DEV if app.signal_generators else VERDICT_NOT_APPLICABLE,
            "X-S": VERDICT_UNEVALUATED_DEV if app.signal_generators else VERDICT_NOT_APPLICABLE,
            "X-N": VERDICT_UNEVALUATED_DEV if app.noise_generators else VERDICT_NOT_APPLICABLE,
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
) -> dict[str, GateVerdict]:
    """Pure gate evaluator returning separate legacy and exploratory verdicts per cell."""
    spec_by_name = {spec.name: spec for spec in registry}
    app = build_applicability(registry)
    indexed, seeds, is_dev, cells_seen = _index_and_validate_rows(rows, spec_by_name, app)
    ctx = _GateEvalContext(indexed, spec_by_name, app, seeds, is_dev)
    verdicts: dict[str, GateVerdict] = {}
    for spec in registry:
        if spec.name not in cells_seen:
            continue
        leg, exp = _evaluate_one_cell(ctx, spec)
        verdicts[f"{spec.name}:legacy"] = leg
        verdicts[f"{spec.name}:exploratory"] = exp
    return verdicts
