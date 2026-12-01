"""Experiment runner for the light-graph synthetic study (T7, T7b, T8)."""
from __future__ import annotations

from collections.abc import Set as AbstractSet
from dataclasses import dataclass
import hashlib
import inspect
import math
from pathlib import Path
import resource
import sys
import time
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
from abacus_core.model.loss import TargetScale, supervised_loss  # noqa: E402
from abacus_core.model.rgat import node_present_by_step  # noqa: E402
from abacus_core.model.tensors import OBSERVED  # noqa: E402
import d066_leakdown as leak  # noqa: E402
import d066_paired as paired  # noqa: E402
import d066_synthetic as syn  # noqa: E402
import lg_models as lgm  # noqa: E402
import lg_synthetic as lgs  # noqa: E402

__all__ = (
    "CUT_MAX",
    "C_RESCALE_MAX",
    "C_SHRINK_MAX",
    "LIFT_MIN",
    "NOISE_MAX",
    "NOISE_PAIRED_TOL",
    "NO_HARM",
    "OUT_WEIGHT_DECAY",
    "SEEDS_POSITIVE_MIN",
    "XFIT_FOLDS",
    "X_NOISE_MAX",
    "CellResult",
    "fit_cell",
    "make_cell_optimizer",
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
