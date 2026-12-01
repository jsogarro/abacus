"""A3/A4 zero-fit readings, Package H/J comparisons, exploratory verdicts, and lead analysis.

Pure functions over saved prediction arrays, attention arrays, and fold metadata (no model
training, no reads under ``data/`` or ``verification/6a-*``).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import math
from pathlib import Path
import sys
from types import MappingProxyType

import numpy as np
from scipy import stats as scipy_stats

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

import d066_leakdown as leak  # noqa: E402
import d066_paired as paired  # noqa: E402
import lg_registry as lgr  # noqa: E402

STATUS_OK = "ok"
STATUS_ZERO_SE = "zero_se"
STATUS_NOT_EVALUABLE = "not_evaluable"
STATUS_ALL_TIED = "not_evaluable_all_tied"
STATUS_NOT_RUN = "not_run"
STATUS_IN_T2_JOINED = "in_t2_joined"
STATUS_IDENTITY_ZERO = "identity_zero"
STATUS_FAILED_FIT = "failed_fit"
STATUS_NOT_APPLICABLE = "not_applicable"
STATUS_NO_ELIGIBLE_EDGE = "not_applicable_no_eligible_edge"

INTERVAL_LABEL_POINTWISE_95 = "pointwise_unadjusted_95pct_t"
MIN_INTERVAL_SEEDS = 3
XFIT_FOLDS = 5
C_SHRINK_MAX = 1.0
C_RESCALE_MAX = 3.0

CF_ALPHA_SPECS: Mapping[str, tuple[float, ...]] = MappingProxyType({
    "cf.loo": leak.RIDGE_ALPHAS,
    "cf.1e-4": (1e-4,),
    "cf.1e-1": (1e-1,),
    "cf.1e2": (1e2,),
})
PROBE_STAGE_ORDER: tuple[str, ...] = ("h0", "h1", "h2", "h0_h2", "decoder_hidden", "g")


def _as_1d_f64(arr: np.ndarray | Sequence[float], name: str) -> np.ndarray:
    out = np.asarray(arr, dtype=np.float64)
    if out.ndim != 1 or out.size == 0:
        raise ValueError(f"{name} must be a non-empty 1-D array, got shape {out.shape}")
    if not np.isfinite(out).all():
        raise ValueError(f"{name} must be finite")
    return out


def _as_2d_f64(arr: np.ndarray, name: str) -> np.ndarray:
    out = np.asarray(arr, dtype=np.float64)
    if out.ndim == 1:
        out = out[:, None]
    if out.ndim != 2 or out.shape[0] == 0:
        raise ValueError(f"{name} must be a non-empty 2-D array, got shape {out.shape}")
    if not np.isfinite(out).all():
        raise ValueError(f"{name} must be finite")
    return out


def _to_numpy(arr: object) -> np.ndarray:
    if hasattr(arr, "detach"):
        return np.asarray(arr.detach().cpu().numpy(), dtype=np.float64)
    return np.asarray(arr, dtype=np.float64)


def _mse(y: np.ndarray, pred: np.ndarray) -> float:
    diff = y - pred
    return float(math.fsum(float(v) for v in (diff * diff)) / y.size)


def _exact_mean(values: Sequence[float]) -> float:
    return math.fsum(values) / len(values)


def _ols_start_predict(
    f_train: np.ndarray,
    y_train: np.ndarray,
    f_test: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    design_tr = np.column_stack([np.ones(len(y_train), dtype=np.float64), f_train])
    design_te = np.column_stack([np.ones(len(f_test), dtype=np.float64), f_test])
    coef = np.linalg.lstsq(design_tr, y_train, rcond=None)[0]
    return design_tr @ coef, design_te @ coef


def _eval_ridge_on(fit: leak.RidgeProbeFit, x: np.ndarray) -> np.ndarray:
    x64 = _as_2d_f64(x, "x")
    nonzero = fit.x_std > 0.0
    z = np.zeros_like(x64, dtype=np.float64)
    z[:, nonzero] = (x64[:, nonzero] - fit.x_mean[nonzero]) / fit.x_std[nonzero]
    return np.asarray(fit.intercept + z @ fit.slopes, dtype=np.float64)


def _compute_xfit_c(
    oof_g: np.ndarray,
    oof_r: np.ndarray,
    oof_s: np.ndarray,
    c_max: float,
) -> tuple[float, float]:
    sg = oof_s * oof_g
    denom = float(np.dot(sg, sg))
    if denom == 0.0:
        return 0.0, 0.0
    c_raw = float(np.dot(oof_r, sg) / denom)
    return c_raw, float(min(max(c_raw, 0.0), c_max))


# ---------------------------------------------------------------------------
# Rule 8.2: Per-seed paired summary with 95% pointwise t-interval
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PairedSummary:
    """Across-seed summary of paired deltas per A3 rule 8.2."""

    k: int
    mean: float | None
    sd: float | None
    se: float | None
    ci_low: float | None
    ci_high: float | None
    n_positive: int
    status: str
    interval_label: str = INTERVAL_LABEL_POINTWISE_95


def summarize_paired_deltas(deltas: Sequence[float]) -> PairedSummary:
    """Compute mean, SD, SE, 95% two-sided pointwise t-interval (k-1 df), and count positive."""
    vals = [float(v) for v in deltas]
    if any(not math.isfinite(v) for v in vals):
        raise ValueError("deltas must be finite")
    k = len(vals)
    n_pos = sum(1 for v in vals if v > 0.0)
    if k == 0:
        return PairedSummary(0, None, None, None, None, None, 0, STATUS_NOT_EVALUABLE)
    mean_v = _exact_mean(vals)
    if k == 1:
        return PairedSummary(1, mean_v, None, None, None, None, n_pos, STATUS_NOT_EVALUABLE)
    sd_v = float(np.std(np.asarray(vals, dtype=np.float64), ddof=1))
    se_v = sd_v / math.sqrt(k)
    if k < MIN_INTERVAL_SEEDS:
        return PairedSummary(k, mean_v, sd_v, se_v, None, None, n_pos, STATUS_NOT_EVALUABLE)
    if sd_v == 0.0:
        return PairedSummary(k, mean_v, 0.0, 0.0, mean_v, mean_v, n_pos, STATUS_ZERO_SE)
    t_crit = float(scipy_stats.t.ppf(0.975, df=k - 1))
    half = t_crit * se_v
    return PairedSummary(k, mean_v, sd_v, se_v, mean_v - half, mean_v + half, n_pos, STATUS_OK)


# ---------------------------------------------------------------------------
# Group 1: Pair readings (tie, comb50, comb50.arm5, enc) and draw aggregation
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TieReading:
    """Per-fold tie counts and MSE deltas over all rows and differing rows (J11)."""

    n_total: int
    n_tied: int
    n_diff: int
    mse_cell_all: float
    mse_comparator_all: float
    delta_all: float
    delta_diff: float | None
    status: str


def compute_tie_reading(
    y_test: np.ndarray,
    pred_cell: np.ndarray,
    pred_comparator: np.ndarray,
) -> TieReading:
    """Compute tie count, all-row delta, and differing-row delta for two saved forecasts."""
    y = _as_1d_f64(y_test, "y_test")
    cell = _as_1d_f64(pred_cell, "pred_cell")
    comp = _as_1d_f64(pred_comparator, "pred_comparator")
    if not (y.shape == cell.shape == comp.shape):
        raise ValueError(f"shape mismatch: y={y.shape}, cell={cell.shape}, comp={comp.shape}")

    tied = np.asarray(pred_cell) == np.asarray(pred_comparator)
    n_total = int(y.size)
    n_tied = int(np.sum(tied))
    n_diff = n_total - n_tied

    mse_cell = _mse(y, cell)
    mse_comp = _mse(y, comp)
    delta_all = mse_cell - mse_comp
    if n_diff == 0:
        return TieReading(
            n_total, n_tied, 0, mse_cell, mse_comp, delta_all, None, STATUS_ALL_TIED
        )
    diff_mask = ~tied
    delta_diff = _mse(y[diff_mask], cell[diff_mask]) - _mse(y[diff_mask], comp[diff_mask])
    return TieReading(n_total, n_tied, n_diff, mse_cell, mse_comp, delta_all, delta_diff, STATUS_OK)


@dataclass(frozen=True)
class Comb50Reading:
    """50:50 forecast combination with primary control and optional G=zero Arm 5 twin (J12)."""

    mse_cell: float
    mse_control: float
    mse_comb: float
    delta_vs_control: float
    delta_vs_cell: float
    status: str
    arm5_status: str
    mse_comb_arm5: float | None = None
    delta_vs_arm5: float | None = None
    edges_get_credit: bool | None = None


def compute_comb50_reading(
    y_test: np.ndarray,
    pred_cell: np.ndarray,
    pred_control: np.ndarray,
    *,
    pred_arm5_twin: np.ndarray | None = None,
    arm5_unavailable_status: str = STATUS_NOT_RUN,
) -> Comb50Reading:
    """Compute comb50 and, when its G=zero twin is available, comb50.arm5."""
    y = _as_1d_f64(y_test, "y_test")
    cell = _as_1d_f64(pred_cell, "pred_cell")
    ctrl = _as_1d_f64(pred_control, "pred_control")
    if not (y.shape == cell.shape == ctrl.shape):
        raise ValueError(f"shape mismatch: y={y.shape}, cell={cell.shape}, ctrl={ctrl.shape}")

    mse_cell = _mse(y, cell)
    mse_ctrl = _mse(y, ctrl)
    mse_comb = _mse(y, 0.5 * (cell + ctrl))
    if pred_arm5_twin is None:
        return Comb50Reading(
            mse_cell=mse_cell,
            mse_control=mse_ctrl,
            mse_comb=mse_comb,
            delta_vs_control=mse_comb - mse_ctrl,
            delta_vs_cell=mse_comb - mse_cell,
            status=STATUS_OK,
            arm5_status=arm5_unavailable_status,
        )
    twin = _as_1d_f64(pred_arm5_twin, "pred_arm5_twin")
    if twin.shape != y.shape:
        raise ValueError(f"pred_arm5_twin shape {twin.shape} != y_test shape {y.shape}")
    mse_comb_arm5 = _mse(y, 0.5 * (twin + ctrl))
    delta_arm5 = mse_comb - mse_comb_arm5
    return Comb50Reading(
        mse_cell=mse_cell,
        mse_control=mse_ctrl,
        mse_comb=mse_comb,
        delta_vs_control=mse_comb - mse_ctrl,
        delta_vs_cell=mse_comb - mse_cell,
        status=STATUS_OK,
        arm5_status=STATUS_OK,
        mse_comb_arm5=mse_comb_arm5,
        delta_vs_arm5=delta_arm5,
        edges_get_credit=mse_comb < mse_comb_arm5,
    )


@dataclass(frozen=True)
class EncReading:
    """No-intercept encompassing regression y - comp = lambda * (cell - comp) (J12)."""

    lambda_hat: float | None
    status: str


def compute_enc_reading(
    y_test: np.ndarray,
    pred_cell: np.ndarray,
    pred_comparator: np.ndarray | None,
    *,
    unavailable_status: str = STATUS_NOT_RUN,
) -> EncReading:
    """Estimate encompassing weight lambda on cell via no-intercept OLS."""
    if pred_comparator is None:
        return EncReading(None, unavailable_status)
    y = _as_1d_f64(y_test, "y_test")
    cell = _as_1d_f64(pred_cell, "pred_cell")
    comp = _as_1d_f64(pred_comparator, "pred_comparator")
    if not (y.shape == cell.shape == comp.shape):
        raise ValueError(f"shape mismatch: y={y.shape}, cell={cell.shape}, comp={comp.shape}")

    diff = cell - comp
    denom = float(np.dot(diff, diff))
    if denom == 0.0:
        return EncReading(None, STATUS_ALL_TIED)
    resid = y - comp
    return EncReading(float(np.dot(diff, resid) / denom), STATUS_OK)


@dataclass(frozen=True)
class AggregatedEncDraws:
    """Per-fold encompassing reading averaged over evaluable random draws."""

    n_draws: int
    n_evaluable_draws: int
    lambda_hat: float | None
    status: str


def aggregate_enc_draws(draws: Sequence[EncReading]) -> AggregatedEncDraws:
    """Average encompassing weights over evaluable draws, recording n_evaluable_draws."""
    if not draws:
        raise ValueError("draws must be non-empty")
    evaluable = [d.lambda_hat for d in draws if d.status == STATUS_OK and d.lambda_hat is not None]
    if not evaluable:
        return AggregatedEncDraws(len(draws), 0, None, STATUS_ALL_TIED)
    return AggregatedEncDraws(len(draws), len(evaluable), _exact_mean(evaluable), STATUS_OK)


@dataclass(frozen=True)
class AggregatedTieDraws:
    """Per-fold tie reading across random draws: counts/losses use all draws, diff uses evaluable."""

    n_draws: int
    n_evaluable_draws: int
    n_tied_total: int
    delta_all: float
    delta_diff: float | None
    status: str


def aggregate_tie_draws(draws: Sequence[TieReading]) -> AggregatedTieDraws:
    """Aggregate per-draw tie readings per A3 section 4 random-draw rule."""
    if not draws:
        raise ValueError("draws must be non-empty")
    n_tied_total = sum(d.n_tied for d in draws)
    delta_all = _exact_mean([d.delta_all for d in draws])
    evaluable = [d.delta_diff for d in draws if d.status == STATUS_OK and d.delta_diff is not None]
    if not evaluable:
        return AggregatedTieDraws(len(draws), 0, n_tied_total, delta_all, None, STATUS_ALL_TIED)
    return AggregatedTieDraws(
        len(draws), len(evaluable), n_tied_total, delta_all, _exact_mean(evaluable), STATUS_OK
    )


@dataclass(frozen=True)
class AggregatedComb50Draws:
    """Per-fold comb50 / comb50.arm5 reading averaged over all draws' losses."""

    n_draws: int
    mse_comb: float
    delta_vs_control: float
    delta_vs_cell: float
    arm5_status: str
    mse_comb_arm5: float | None = None
    delta_vs_arm5: float | None = None
    edges_get_credit: bool | None = None


def aggregate_comb50_draws(draws: Sequence[Comb50Reading]) -> AggregatedComb50Draws:
    """Average comb50 losses across draws (mean of draw losses, never loss of averaged forecast)."""
    if not draws:
        raise ValueError("draws must be non-empty")
    mse_comb = _exact_mean([d.mse_comb for d in draws])
    delta_ctrl = _exact_mean([d.delta_vs_control for d in draws])
    delta_cell = _exact_mean([d.delta_vs_cell for d in draws])
    arm5_ok = [d for d in draws if d.arm5_status == STATUS_OK and d.mse_comb_arm5 is not None]
    if len(arm5_ok) != len(draws):
        return AggregatedComb50Draws(
            len(draws), mse_comb, delta_ctrl, delta_cell, draws[0].arm5_status
        )
    mse_arm5 = _exact_mean([float(d.mse_comb_arm5) for d in arm5_ok if d.mse_comb_arm5 is not None])
    return AggregatedComb50Draws(
        n_draws=len(draws),
        mse_comb=mse_comb,
        delta_vs_control=delta_ctrl,
        delta_vs_cell=delta_cell,
        arm5_status=STATUS_OK,
        mse_comb_arm5=mse_arm5,
        delta_vs_arm5=mse_comb - mse_arm5,
        edges_get_credit=mse_comb < mse_arm5,
    )


# ---------------------------------------------------------------------------
# Group 1: Closed-form readout (cf.*) and stage probes (probe.pb.*, probe.e3.*)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CfInputs:
    """Saved training/held-out activations and head predictions for cf.* readings."""

    z_train: np.ndarray
    z_test: np.ndarray
    y_train: np.ndarray
    y_test: np.ndarray
    pred_head_train: np.ndarray
    pred_head_test: np.ndarray
    target_scale: float
    mse_ols_start: float | None = None
    mse_oracle: float | None = None
    mse_model: float | None = None
    regime: str = "moderate"


@dataclass(frozen=True)
class CfReading:
    """One cf.* closed-form ridge readout result (H24, D3)."""

    name: str
    selected_alpha: float
    train_loo_mse: float
    pred_test: np.ndarray
    mse: float
    ratio_vs_ols: float | None
    share: float | None
    ratio_vs_model: float | None


def compute_cf_readings(inputs: CfInputs) -> dict[str, CfReading]:
    """Compute cf.loo, cf.1e-4, cf.1e-1, cf.1e2 matching #246 E3's scaled-residual target."""
    if not math.isfinite(inputs.target_scale) or inputs.target_scale <= 0.0:
        raise ValueError(f"target_scale must be finite and positive, got {inputs.target_scale!r}")
    z_tr = _as_2d_f64(inputs.z_train, "z_train")
    z_te = _as_2d_f64(inputs.z_test, "z_test")
    y_tr = _as_1d_f64(inputs.y_train, "y_train")
    y_te = _as_1d_f64(inputs.y_test, "y_test")
    head_tr = _as_1d_f64(inputs.pred_head_train, "pred_head_train")
    head_te = _as_1d_f64(inputs.pred_head_test, "pred_head_test")

    g_target_tr = (y_tr - head_tr) / inputs.target_scale
    results: dict[str, CfReading] = {}
    for name, alphas in CF_ALPHA_SPECS.items():
        fit = leak.fit_ridge_loocv(z_tr, g_target_tr, z_te, alphas=alphas)
        pred_te = head_te + inputs.target_scale * fit.pred_test
        mse_val = _mse(y_te, pred_te)
        ratio_ols = None if inputs.mse_ols_start is None else mse_val / inputs.mse_ols_start
        share_val = (
            None
            if (inputs.regime == "noise" or inputs.mse_ols_start is None or inputs.mse_oracle is None)
            else paired.recoverable_share(inputs.mse_ols_start, mse_val, inputs.mse_oracle)
        )
        ratio_mod = None if inputs.mse_model is None else mse_val / inputs.mse_model
        results[name] = CfReading(
            name=name,
            selected_alpha=float(fit.selected_alpha),
            train_loo_mse=float(fit.train_loo_mse),
            pred_test=pred_te,
            mse=mse_val,
            ratio_vs_ols=ratio_ols,
            share=share_val,
            ratio_vs_model=ratio_mod,
        )
    return results


@dataclass(frozen=True)
class ProbeInputs:
    """Saved stage representations and fold targets for probe.pb.* and probe.e3.* readings."""

    stages_train: Mapping[str, np.ndarray]
    stages_test: Mapping[str, np.ndarray]
    y_train: np.ndarray
    y_test: np.ndarray
    pred_ols_start_train: np.ndarray
    pred_ols_start_test: np.ndarray
    pred_head_train: np.ndarray
    pred_head_test: np.ndarray
    pred_model_test: np.ndarray
    target_scale: float
    mse_oracle: float | None = None
    regime: str = "moderate"


@dataclass(frozen=True)
class ProbeReading:
    """Single stage probe reading under either probe.pb or probe.e3 estimand (D7, Q10)."""

    name: str
    estimand: str
    stage: str
    selected_alpha: float
    train_loo_mse: float
    pred_test: np.ndarray
    mse: float
    ratio_vs_ols_start: float | None
    share: float | None
    ratio_vs_model: float | None


def _ordered_probe_stages(stages_train: Mapping[str, np.ndarray]) -> tuple[str, ...]:
    known = [s for s in PROBE_STAGE_ORDER if s in stages_train]
    extra = sorted(s for s in stages_train if s not in PROBE_STAGE_ORDER)
    return tuple((*known, *extra))


def compute_probe_readings(inputs: ProbeInputs) -> dict[str, ProbeReading]:
    """Compute probe.pb.<stage> (first, per Q10) and probe.e3.<stage> over saved stage arrays."""
    if not math.isfinite(inputs.target_scale) or inputs.target_scale <= 0.0:
        raise ValueError(f"target_scale must be finite and positive, got {inputs.target_scale!r}")
    if set(inputs.stages_train) != set(inputs.stages_test):
        raise ValueError("stages_train and stages_test must have identical stage keys")

    y_tr = _as_1d_f64(inputs.y_train, "y_train")
    y_te = _as_1d_f64(inputs.y_test, "y_test")
    ols_tr = _as_1d_f64(inputs.pred_ols_start_train, "pred_ols_start_train")
    ols_te = _as_1d_f64(inputs.pred_ols_start_test, "pred_ols_start_test")
    head_tr = _as_1d_f64(inputs.pred_head_train, "pred_head_train")
    head_te = _as_1d_f64(inputs.pred_head_test, "pred_head_test")
    mod_te = _as_1d_f64(inputs.pred_model_test, "pred_model_test")

    mse_ols = _mse(y_te, ols_te)
    mse_model = _mse(y_te, mod_te)
    pb_target_tr = y_tr - ols_tr
    e3_target_tr = (y_tr - head_tr) / inputs.target_scale
    stages = _ordered_probe_stages(inputs.stages_train)

    out: dict[str, ProbeReading] = {}
    for stage in stages:
        s_tr = _as_2d_f64(inputs.stages_train[stage], f"stages_train[{stage!r}]")
        s_te = _as_2d_f64(inputs.stages_test[stage], f"stages_test[{stage!r}]")
        fit_pb = leak.fit_ridge_loocv(s_tr, pb_target_tr, s_te, alphas=leak.RIDGE_ALPHAS)
        pred_pb = ols_te + fit_pb.pred_test
        mse_pb = _mse(y_te, pred_pb)
        share_pb = (
            None
            if (inputs.regime == "noise" or inputs.mse_oracle is None)
            else paired.recoverable_share(mse_ols, mse_pb, inputs.mse_oracle)
        )
        out[f"probe.pb.{stage}"] = ProbeReading(
            name=f"probe.pb.{stage}",
            estimand="pb",
            stage=stage,
            selected_alpha=float(fit_pb.selected_alpha),
            train_loo_mse=float(fit_pb.train_loo_mse),
            pred_test=pred_pb,
            mse=mse_pb,
            ratio_vs_ols_start=mse_pb / mse_ols,
            share=share_pb,
            ratio_vs_model=None,
        )

    for stage in stages:
        s_tr = _as_2d_f64(inputs.stages_train[stage], f"stages_train[{stage!r}]")
        s_te = _as_2d_f64(inputs.stages_test[stage], f"stages_test[{stage!r}]")
        fit_e3 = leak.fit_ridge_loocv(s_tr, e3_target_tr, s_te, alphas=leak.RIDGE_ALPHAS)
        pred_e3 = head_te + inputs.target_scale * fit_e3.pred_test
        mse_e3 = _mse(y_te, pred_e3)
        out[f"probe.e3.{stage}"] = ProbeReading(
            name=f"probe.e3.{stage}",
            estimand="e3",
            stage=stage,
            selected_alpha=float(fit_e3.selected_alpha),
            train_loo_mse=float(fit_e3.train_loo_mse),
            pred_test=pred_e3,
            mse=mse_e3,
            ratio_vs_ols_start=None,
            share=None,
            ratio_vs_model=mse_e3 / mse_model,
        )
    return out


# ---------------------------------------------------------------------------
# Group 1: Closed-form L.* linear rows (L.par.<g>, L.rand, L.all, L.2stage)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class LinearFoldArrays:
    """Fold arrays consumed by closed-form L.* reference rows."""

    x_train: np.ndarray
    x_test: np.ndarray
    f_train: np.ndarray
    f_test: np.ndarray
    y_train: np.ndarray
    y_test: np.ndarray
    pred_oracle: np.ndarray | None = None
    pred_ols_start_train: np.ndarray | None = None
    pred_ols_start_test: np.ndarray | None = None
    regime: str = "moderate"


@dataclass(frozen=True)
class LinearRowReading:
    """Result of one closed-form L.* linear reference row."""

    row_name: str
    neighbor_nodes: tuple[int, ...]
    selected_alpha: float | None
    c_raw: float
    c: float
    pred_ols_start: np.ndarray
    pred_test: np.ndarray
    mse: float
    mse_ols_start: float
    ratio_vs_ols: float
    share: float | None


@dataclass(frozen=True)
class LinearRandRowReading:
    """Result of L.rand across matched rk* draws (losses averaged across draws)."""

    row_name: str
    draw_rows: tuple[LinearRowReading, ...]
    mse: float
    mse_ols_start: float
    ratio_vs_ols: float
    share: float | None


def _extract_value_lags(x: np.ndarray, nodes: tuple[int, ...]) -> np.ndarray:
    arr = _to_numpy(x)
    if arr.ndim == 4:
        return np.concatenate([arr[:, :, node, 0] for node in nodes], axis=1)
    if arr.ndim == 3:
        return np.concatenate([arr[:, :, node] for node in nodes], axis=1)
    raise ValueError(f"expected 3-D or 4-D x array, got shape {arr.shape}")


def _resolve_ols_start(fold: LinearFoldArrays) -> tuple[np.ndarray, np.ndarray]:
    if fold.pred_ols_start_train is not None and fold.pred_ols_start_test is not None:
        return (
            _as_1d_f64(fold.pred_ols_start_train, "pred_ols_start_train"),
            _as_1d_f64(fold.pred_ols_start_test, "pred_ols_start_test"),
        )
    f_tr = _as_2d_f64(fold.f_train, "f_train")
    f_te = _as_2d_f64(fold.f_test, "f_test")
    y_tr = _as_1d_f64(fold.y_train, "y_train")
    return _ols_start_predict(f_tr, y_tr, f_te)


def _linear_xfit_c(
    fold: LinearFoldArrays,
    outer_nodes: tuple[int, ...],
    inner_neighbor_nodes: Sequence[Sequence[int]] | None,
) -> tuple[float, float]:
    y_tr = _as_1d_f64(fold.y_train, "y_train")
    f_tr = _as_2d_f64(fold.f_train, "f_train")
    x_tr = _to_numpy(fold.x_train)
    n_train = len(y_tr)
    oof_g = np.zeros(n_train, dtype=np.float64)
    oof_r = np.zeros(n_train, dtype=np.float64)
    oof_s = np.ones(n_train, dtype=np.float64)
    idx = np.arange(n_train)

    for k in range(XFIT_FOLDS):
        val_mask = (idx % XFIT_FOLDS) == k
        tr_mask = ~val_mask
        in_ols_tr, in_ols_val = _ols_start_predict(f_tr[tr_mask], y_tr[tr_mask], f_tr[val_mask])
        oof_r[val_mask] = y_tr[val_mask] - in_ols_val
        nodes_k = (
            tuple(sorted(set(inner_neighbor_nodes[k])))
            if inner_neighbor_nodes is not None
            else outer_nodes
        )
        if not nodes_k:
            oof_g[val_mask] = 0.0
            continue
        in_resid = y_tr[tr_mask] - in_ols_tr
        fit_k = leak.fit_ridge_loocv(
            _extract_value_lags(x_tr[tr_mask], nodes_k),
            in_resid,
            _extract_value_lags(x_tr[val_mask], nodes_k),
            alphas=leak.RIDGE_ALPHAS,
        )
        oof_g[val_mask] = fit_k.pred_test
    return _compute_xfit_c(oof_g, oof_r, oof_s, C_SHRINK_MAX)


def fit_linear_par_row(
    fold: LinearFoldArrays,
    neighbor_nodes: Sequence[int],
    *,
    row_name: str = "L.par.c",
    inner_neighbor_nodes: Sequence[Sequence[int]] | None = None,
    fixed_c: float | None = None,
) -> LinearRowReading:
    """Plan R1 closed-form ridge-LOOCV on CPI in-neighbours' value lags times cross-fitted c."""
    y_tr = _as_1d_f64(fold.y_train, "y_train")
    y_te = _as_1d_f64(fold.y_test, "y_test")
    ols_tr, ols_te = _resolve_ols_start(fold)
    nodes = tuple(sorted(set(int(n) for n in neighbor_nodes)))
    mse_ols = _mse(y_te, ols_te)
    mse_oracle = None if fold.pred_oracle is None else _mse(y_te, _as_1d_f64(fold.pred_oracle, "pred_oracle"))

    if not nodes:
        pred_te = ols_te.copy()
        selected_alpha: float | None = None
        c_raw, c_val = 0.0, 0.0
    else:
        resid_tr = y_tr - ols_tr
        fit_full = leak.fit_ridge_loocv(
            _extract_value_lags(fold.x_train, nodes),
            resid_tr,
            _extract_value_lags(fold.x_test, nodes),
            alphas=leak.RIDGE_ALPHAS,
        )
        selected_alpha = float(fit_full.selected_alpha)
        if fixed_c is not None:
            c_raw, c_val = float(fixed_c), float(fixed_c)
        else:
            c_raw, c_val = _linear_xfit_c(fold, nodes, inner_neighbor_nodes)
        pred_te = ols_te.copy() if c_val == 0.0 else ols_te + c_val * fit_full.pred_test

    mse_val = _mse(y_te, pred_te)
    share_val = (
        None
        if (fold.regime == "noise" or mse_oracle is None)
        else paired.recoverable_share(mse_ols, mse_val, mse_oracle)
    )
    return LinearRowReading(
        row_name=row_name,
        neighbor_nodes=nodes,
        selected_alpha=selected_alpha,
        c_raw=c_raw,
        c=c_val,
        pred_ols_start=ols_te,
        pred_test=pred_te,
        mse=mse_val,
        mse_ols_start=mse_ols,
        ratio_vs_ols=mse_val / mse_ols,
        share=share_val,
    )


def fit_linear_all_row(
    fold: LinearFoldArrays,
    *,
    target_node: int = 0,
    fixed_c: float | None = None,
) -> LinearRowReading:
    """L.all: R1 on all other nodes (all 29 non-CPI nodes when N=30)."""
    x_tr = _to_numpy(fold.x_train)
    n_nodes = int(x_tr.shape[2])
    others = tuple(i for i in range(n_nodes) if i != target_node)
    return fit_linear_par_row(fold, others, row_name="L.all", fixed_c=fixed_c)


def fit_linear_rand_row(
    fold: LinearFoldArrays,
    draw_neighbor_sets: Sequence[Sequence[int]],
    *,
    row_name: str = "L.rand",
    fixed_c: float | None = None,
) -> LinearRandRowReading:
    """L.rand: R1 on each matched rk* draw, averaging the draws' losses (not averaged forecasts)."""
    if not draw_neighbor_sets:
        raise ValueError("draw_neighbor_sets must be non-empty")
    rows = tuple(
        fit_linear_par_row(fold, nodes, row_name=f"{row_name}:draw{d}", fixed_c=fixed_c)
        for d, nodes in enumerate(draw_neighbor_sets)
    )
    mse_mean = _exact_mean([r.mse for r in rows])
    mse_ols = rows[0].mse_ols_start
    ratio_mean = _exact_mean([r.ratio_vs_ols for r in rows])
    shares = [r.share for r in rows if r.share is not None]
    share_mean = _exact_mean(shares) if len(shares) == len(rows) else None
    return LinearRandRowReading(
        row_name=row_name,
        draw_rows=rows,
        mse=mse_mean,
        mse_ols_start=mse_ols,
        ratio_vs_ols=ratio_mean,
        share=share_mean,
    )


def fit_linear_two_stage_row(
    fold: LinearFoldArrays,
    parent_in_neighbors: Mapping[int, Sequence[int]],
    *,
    row_name: str = "L.2stage",
) -> LinearRowReading:
    """L.2stage (twohop, P9): ridge of each parent on its in-neighbours' lags, then CPI on predicted parents."""
    y_tr = _as_1d_f64(fold.y_train, "y_train")
    y_te = _as_1d_f64(fold.y_test, "y_test")
    ols_tr, ols_te = _resolve_ols_start(fold)
    mse_ols = _mse(y_te, ols_te)
    mse_oracle = None if fold.pred_oracle is None else _mse(y_te, _as_1d_f64(fold.pred_oracle, "pred_oracle"))

    x_tr = _to_numpy(fold.x_train)
    x_te = _to_numpy(fold.x_test)
    parents = tuple(sorted(p for p, nbrs in parent_in_neighbors.items() if nbrs))
    if not parents:
        pred_te = ols_te.copy()
        selected_alpha: float | None = None
    else:
        stage1_tr_cols: list[np.ndarray] = []
        stage1_te_cols: list[np.ndarray] = []
        for parent in parents:
            nbrs = tuple(sorted(set(int(n) for n in parent_in_neighbors[parent])))
            p_target_tr = x_tr[:, -1, parent, 0] if x_tr.ndim == 4 else x_tr[:, -1, parent]
            feat_tr = _extract_value_lags(x_tr, nbrs)
            feat_te = _extract_value_lags(x_te, nbrs)
            fit_p = leak.fit_ridge_loocv(feat_tr, p_target_tr, feat_te, alphas=leak.RIDGE_ALPHAS)
            stage1_tr_cols.append(_eval_ridge_on(fit_p, feat_tr))
            stage1_te_cols.append(fit_p.pred_test)
        z_tr = np.column_stack(stage1_tr_cols)
        z_te = np.column_stack(stage1_te_cols)
        fit_cpi = leak.fit_ridge_loocv(z_tr, y_tr - ols_tr, z_te, alphas=leak.RIDGE_ALPHAS)
        selected_alpha = float(fit_cpi.selected_alpha)
        pred_te = ols_te + fit_cpi.pred_test

    mse_val = _mse(y_te, pred_te)
    share_val = (
        None
        if (fold.regime == "noise" or mse_oracle is None)
        else paired.recoverable_share(mse_ols, mse_val, mse_oracle)
    )
    return LinearRowReading(
        row_name=row_name,
        neighbor_nodes=parents,
        selected_alpha=selected_alpha,
        c_raw=1.0,
        c=1.0,
        pred_ols_start=ols_te,
        pred_test=pred_te,
        mse=mse_val,
        mse_ols_start=mse_ols,
        ratio_vs_ols=mse_val / mse_ols,
        share=share_val,
    )


# ---------------------------------------------------------------------------
# Group 2: diag_attn_perm over saved attention arrays and permuted predictions
# ---------------------------------------------------------------------------

_ATTN_PERM_INAPPLICABLE_SC = frozenset({"mean", "sig"})
_ATTN_PERM_INAPPLICABLE_G = frozenset({"none", "zero"})


def _normalize_edges(
    edge_index: np.ndarray,
    edge_type: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray]:
    ei = np.asarray(edge_index, dtype=np.int64)
    if ei.ndim != 2 or ei.shape[0] != 2:
        raise ValueError(f"edge_index must have shape [2, E], got {ei.shape}")
    n_edges = int(ei.shape[1])
    et = (
        np.zeros(n_edges, dtype=np.int64)
        if edge_type is None
        else np.asarray(edge_type, dtype=np.int64)
    )
    if et.shape != (n_edges,):
        raise ValueError(f"edge_type shape {et.shape} does not match E={n_edges}")
    return ei, et


def eligible_attention_groups(
    edge_index: np.ndarray,
    edge_type: np.ndarray | None = None,
    *,
    norm_mode: str = "pr",
) -> tuple[tuple[int, ...], ...]:
    """Return edge-index tuples (len >= 2) per attention group in edge-index order."""
    if norm_mode not in ("pr", "x"):
        raise ValueError(f"norm_mode must be 'pr' or 'x', got {norm_mode!r}")
    ei, et = _normalize_edges(edge_index, edge_type)
    groups: dict[tuple[int, ...], list[int]] = {}
    for idx in range(int(ei.shape[1])):
        dst = int(ei[1, idx])
        key = (dst, int(et[idx])) if norm_mode == "pr" else (dst,)
        groups.setdefault(key, []).append(idx)
    return tuple(tuple(idxs) for idxs in groups.values() if len(idxs) >= 2)


def permute_attention_weights(
    attn_weights: np.ndarray,
    edge_index: np.ndarray,
    edge_type: np.ndarray | None = None,
    *,
    norm_mode: str = "pr",
    abstain_weights: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Cyclically shift real-edge attention weights by 1 within each eligible group; keep abstain."""
    ei, et = _normalize_edges(edge_index, edge_type)
    n_edges = int(ei.shape[1])
    attn = np.asarray(attn_weights, dtype=np.float64)
    if attn.ndim < 1 or attn.shape[-1] != n_edges:
        raise ValueError(f"attn_weights last axis must equal E={n_edges}, got {attn.shape}")
    if not np.isfinite(attn).all():
        raise ValueError("attn_weights must be finite")

    permuted = attn.copy()
    for group in eligible_attention_groups(ei, et, norm_mode=norm_mode):
        idx_arr = np.asarray(group, dtype=np.int64)
        # Cyclic +1 shift in edge-index order is a deterministic derangement (no RNG seed).
        permuted[..., idx_arr] = np.roll(attn[..., idx_arr], shift=1, axis=-1)

    abstain_out: np.ndarray | None = None
    if abstain_weights is not None:
        abstain_arr = np.asarray(abstain_weights, dtype=np.float64)
        if not np.isfinite(abstain_arr).all():
            raise ValueError("abstain_weights must be finite")
        abstain_out = abstain_arr.copy()
    return permuted, abstain_out


@dataclass(frozen=True)
class AttnPermInputs:
    """Saved arrays and graph metadata for diag_attn_perm (model forward hook lives in harness)."""

    y_test: np.ndarray
    edge_index: np.ndarray
    edge_type: np.ndarray | None = None
    sc_level: str = "gat"
    g_level: str = "c"
    norm_mode: str = "pr"
    attn_weights: np.ndarray | None = None
    pred_base: np.ndarray | None = None
    pred_perm: np.ndarray | None = None
    c: float = 1.0


@dataclass(frozen=True)
class ShrunkAttnPermInputs:
    """Saved base/permuted graph-term vectors for cells sharing a fit (s0, xs, xr)."""

    y_test: np.ndarray
    edge_index: np.ndarray
    edge_type: np.ndarray | None
    pred_head: np.ndarray
    target_scale: float
    g_base: np.ndarray
    g_perm: np.ndarray
    c_raw: float
    s_level: str
    sc_level: str = "gat"
    g_level: str = "c"
    norm_mode: str = "pr"
    attn_weights: np.ndarray | None = None


@dataclass(frozen=True)
class AttnPermReading:
    """Held-out MSE change under deterministic cyclic attention permutation (J14)."""

    status: str
    mse_base: float | None
    mse_perm: float | None
    mse_change: float | None
    n_eligible_groups: int
    n_eligible_edges: int
    c: float


def compute_diag_attn_perm(inputs: AttnPermInputs) -> AttnPermReading:
    """Compute diag_attn_perm MSE change from saved attention metadata and permuted predictions."""
    y = _as_1d_f64(inputs.y_test, "y_test")
    ei, et = _normalize_edges(inputs.edge_index, inputs.edge_type)
    n_edges = int(ei.shape[1])

    if (
        inputs.sc_level in _ATTN_PERM_INAPPLICABLE_SC
        or inputs.g_level in _ATTN_PERM_INAPPLICABLE_G
        or n_edges == 0
    ):
        return AttnPermReading(STATUS_NOT_APPLICABLE, None, None, None, 0, 0, float(inputs.c))

    if inputs.attn_weights is not None:
        permute_attention_weights(inputs.attn_weights, ei, et, norm_mode=inputs.norm_mode)

    groups = eligible_attention_groups(ei, et, norm_mode=inputs.norm_mode)
    if not groups:
        return AttnPermReading(STATUS_NO_ELIGIBLE_EDGE, None, None, None, 0, 0, float(inputs.c))

    if inputs.pred_base is None or inputs.pred_perm is None:
        raise ValueError("pred_base and pred_perm are required for eligible diag_attn_perm folds")
    p_base = _as_1d_f64(inputs.pred_base, "pred_base")
    p_perm = _as_1d_f64(inputs.pred_perm, "pred_perm")
    if not (y.shape == p_base.shape == p_perm.shape):
        raise ValueError(f"shape mismatch: y={y.shape}, base={p_base.shape}, perm={p_perm.shape}")

    mse_base = _mse(y, p_base)
    mse_perm = _mse(y, p_perm)
    return AttnPermReading(
        status=STATUS_OK,
        mse_base=mse_base,
        mse_perm=mse_perm,
        mse_change=mse_perm - mse_base,
        n_eligible_groups=len(groups),
        n_eligible_edges=sum(len(g) for g in groups),
        c=float(inputs.c),
    )


def _clip_c_for_s_level(c_raw: float, s_level: str) -> float:
    if not math.isfinite(c_raw):
        raise ValueError(f"c_raw must be finite, got {c_raw!r}")
    if s_level == "xs":
        return float(min(max(c_raw, 0.0), C_SHRINK_MAX))
    if s_level == "xr":
        return float(min(max(c_raw, 0.0), C_RESCALE_MAX))
    return 1.0


def diag_attn_perm_for_shrunk_cell(inputs: ShrunkAttnPermInputs) -> AttnPermReading:
    """Assemble base/permuted forecasts with a cell's own frozen c before scoring diag_attn_perm."""
    if not math.isfinite(inputs.target_scale) or inputs.target_scale <= 0.0:
        raise ValueError(f"target_scale must be finite and positive, got {inputs.target_scale!r}")
    c_val = _clip_c_for_s_level(inputs.c_raw, inputs.s_level)
    head = _as_1d_f64(inputs.pred_head, "pred_head")
    g_base = _as_1d_f64(inputs.g_base, "g_base")
    g_perm = _as_1d_f64(inputs.g_perm, "g_perm")
    if c_val == 0.0:
        pred_base = head.copy()
        pred_perm = head.copy()
    else:
        pred_base = head + inputs.target_scale * (c_val * g_base)
        pred_perm = head + inputs.target_scale * (c_val * g_perm)
    return compute_diag_attn_perm(
        AttnPermInputs(
            y_test=inputs.y_test,
            edge_index=inputs.edge_index,
            edge_type=inputs.edge_type,
            sc_level=inputs.sc_level,
            g_level=inputs.g_level,
            norm_mode=inputs.norm_mode,
            attn_weights=inputs.attn_weights,
            pred_base=pred_base,
            pred_perm=pred_perm,
            c=c_val,
        )
    )


# ---------------------------------------------------------------------------
# Group 3: Package H loo/aoi table and Package J comparisons (A4 sections 2-3)
# ---------------------------------------------------------------------------

HSTAR_LEVELS: Mapping[str, str] = MappingProxyType(
    lgr.make_levels(E="l1", R="lin", G="t", N="x", AB="a1", B="b2", EA="e1", AN="rjt")
)
H_CHOICES: tuple[str, ...] = ("E", "R", "G", "N", "AB", "B", "EA", "AN")
H_NEEDS_T: frozenset[str] = frozenset({"N", "B"})

PACKAGE_J_ARCHS: Mapping[str, tuple[str, str]] = MappingProxyType({
    "v1": ("tcn", "mlp"),
    "A10": ("l6", "mlp"),
    "A01": ("tcn", "lin"),
    "A11": ("l6", "lin"),
})
A11T_LEVELS: Mapping[str, str] = MappingProxyType(lgr.make_levels(E="l6", R="lin", G="t"))

_SCREENED_ONLY_G = frozenset({"q", "k2", "k3", "rk2", "rk3"})
_VALID_METRICS = frozenset({"mse", "ratio", "share"})
_H_VARIANTS: Mapping[str, tuple[str, ...]] = MappingProxyType({
    "E": ("dir", "l6"),
    "D": ("d24", "d32"),
    "H": ("h2c", "h2a", "h2g"),
    "W": ("p10", "p30"),
    "R": ("gam", "rml"),
    "AN": ("frz", "rfz"),
    "RN": ("r1",),
    "EW": ("u1",),
})
_IDENTITY_ZERO_SUMMARY = PairedSummary(0, 0.0, 0.0, 0.0, 0.0, 0.0, 0, STATUS_IDENTITY_ZERO)
_NOT_APPLICABLE_SUMMARY = PairedSummary(0, None, None, None, None, None, 0, STATUS_NOT_APPLICABLE)


@dataclass(frozen=True)
class SeedOutcome:
    """Saved per-seed outcome record for one cell on one (generator, regime, seed)."""

    cell: str
    generator: str
    regime: str
    seed: int
    fold_sha256: str
    status: str
    mse: float | None = None
    ratio: float | None = None
    share: float | None = None
    heldout_sha256: str | None = None


def _metric_value(row: SeedOutcome, metric: str) -> float | None:
    if metric not in _VALID_METRICS:
        raise ValueError(f"unknown metric {metric!r}; expected one of {sorted(_VALID_METRICS)}")
    val = getattr(row, metric)
    if val is None:
        return None
    fval = float(val)
    return None if math.isnan(fval) else fval


def _index_outcomes(
    outcomes: Sequence[SeedOutcome],
) -> dict[tuple[str, str, str], dict[int, SeedOutcome]]:
    indexed: dict[tuple[str, str, str], dict[int, SeedOutcome]] = {}
    for row in outcomes:
        key = (row.cell, row.generator, row.regime)
        by_seed = indexed.setdefault(key, {})
        if row.seed in by_seed:
            raise ValueError(f"duplicate SeedOutcome for {key} seed={row.seed}")
        by_seed[row.seed] = row
    return indexed


def _pair_seed_outcomes(
    rows_a: Mapping[int, SeedOutcome],
    rows_b: Mapping[int, SeedOutcome],
    *,
    metric: str = "mse",
    subtract_b_from_a: bool = True,
) -> tuple[PairedSummary, int]:
    """Compute paired summary across common seeds, requiring identical fold_sha256."""
    common_seeds = sorted(set(rows_a) & set(rows_b))
    deltas: list[float] = []
    n_failed = 0
    for seed in common_seeds:
        ra, rb = rows_a[seed], rows_b[seed]
        if ra.fold_sha256 != rb.fold_sha256:
            raise ValueError(
                f"fold_sha256 mismatch at seed {seed}: {ra.fold_sha256!r} vs {rb.fold_sha256!r}"
            )
        if ra.status != STATUS_OK or rb.status != STATUS_OK:
            n_failed += 1
            continue
        va, vb = _metric_value(ra, metric), _metric_value(rb, metric)
        if va is None or vb is None:
            continue
        deltas.append((va - vb) if subtract_b_from_a else (vb - va))

    if not deltas and n_failed > 0:
        return PairedSummary(0, None, None, None, None, None, 0, STATUS_FAILED_FIT), n_failed
    return summarize_paired_deltas(deltas), n_failed


def pair_cross_size_outcomes(
    rows_a: Mapping[int, SeedOutcome],
    rows_b: Mapping[int, SeedOutcome],
    *,
    generator: str,
    metric: str = "mse",
) -> tuple[PairedSummary, str, int]:
    """Pair outcomes across sample sizes B per A3 rule 8.2 (heldout_sha256 or known1hop rule)."""
    common_seeds = sorted(set(rows_a) & set(rows_b))
    deltas: list[float] = []
    n_failed = 0
    for seed in common_seeds:
        ra, rb = rows_a[seed], rows_b[seed]
        if generator != "known1hop":
            if not ra.heldout_sha256 or ra.heldout_sha256 != rb.heldout_sha256:
                raise ValueError(
                    f"heldout_sha256 mismatch at seed {seed}: "
                    f"{ra.heldout_sha256!r} vs {rb.heldout_sha256!r}"
                )
        if ra.status != STATUS_OK or rb.status != STATUS_OK:
            n_failed += 1
            continue
        va, vb = _metric_value(ra, metric), _metric_value(rb, metric)
        if va is None or vb is None:
            continue
        deltas.append(va - vb)

    label = "different_heldout_rows" if generator == "known1hop" else "matched_heldout_sha256"
    if not deltas and n_failed > 0:
        return PairedSummary(0, None, None, None, None, None, 0, STATUS_FAILED_FIT), label, n_failed
    return summarize_paired_deltas(deltas), label, n_failed


def cells_collapse_identical(
    levels_a: Mapping[str, str],
    levels_b: Mapping[str, str],
    generator: str,
    regime: str,
) -> bool:
    """Return True when two cells map to identical fit keys on (generator, regime)."""
    keys_a = lgr.cell_fit_keys(lgr.canonicalize(levels_a), generator, regime)
    keys_b = lgr.cell_fit_keys(lgr.canonicalize(levels_b), generator, regime)
    return keys_a is not None and keys_b is not None and keys_a == keys_b


def package_h_named_cells() -> dict[str, dict[str, str]]:
    """Return A4 section 2 Package H's 41 named cells (39 distinct canonical cells)."""
    cells: dict[str, dict[str, str]] = {"H*": dict(HSTAR_LEVELS)}
    for fac in H_CHOICES:
        cells[f"H*-{fac}"] = lgr.make_levels(HSTAR_LEVELS, **{fac: lgr.V1[fac]})
        add_overrides: dict[str, str] = {fac: HSTAR_LEVELS[fac]}
        if fac in H_NEEDS_T:
            add_overrides["G"] = "t"
        cells[f"v1+{fac}"] = lgr.make_levels(lgr.V1, **add_overrides)
    cells["v1+G=t"] = lgr.make_levels(lgr.V1, G="t")
    for fac, vals in _H_VARIANTS.items():
        for val in vals:
            cells[f"H*.{fac}={val}"] = lgr.make_levels(HSTAR_LEVELS, **{fac: val})
    for s_val in ("w1", "w10", "w100"):
        cells[f"H24.{s_val}"] = lgr.make_levels(HSTAR_LEVELS, R="mlp", S=s_val)
    for g_val in ("c", "none", "zero", "q", "m"):
        cells[f"H*.G={g_val}"] = lgr.make_levels(HSTAR_LEVELS, G=g_val)
    return cells


@dataclass(frozen=True)
class LooAoiRow:
    """One row of Package H's leave-one-out / add-one-in marginal contribution table."""

    choice: str
    generator: str
    regime: str
    hstar_cell: str
    loo_cell: str
    loo_level_not_run: tuple[str, ...]
    aoi_base_cell: str
    aoi_cell: str
    loo: PairedSummary
    aoi: PairedSummary
    interaction: bool
    helpful_sign: int = 1


def _is_evaluable_summary(summary: PairedSummary) -> bool:
    return summary.status in (STATUS_OK, STATUS_ZERO_SE) and summary.mean is not None


def _build_one_loo_aoi_row(
    choice: str,
    generator: str,
    regime: str,
    indexed: Mapping[tuple[str, str, str], dict[int, SeedOutcome]],
) -> LooAoiRow:
    hstar_can = lgr.canonical_string(HSTAR_LEVELS)
    raw_loo = lgr.make_levels(HSTAR_LEVELS, **{choice: lgr.V1[choice]})
    loo_not_run = lgr.level_not_run(raw_loo)
    loo_can = lgr.canonical_string(raw_loo)

    aoi_base_lv = lgr.make_levels(lgr.V1, G="t") if choice in H_NEEDS_T else dict(lgr.V1)
    aoi_base_can = lgr.canonical_string(aoi_base_lv)
    aoi_lv = lgr.make_levels(aoi_base_lv, **{choice: HSTAR_LEVELS[choice]})
    aoi_can = lgr.canonical_string(aoi_lv)

    # Positive means choice helps: loo = MSE(H*-f) - MSE(H*), aoi = MSE(base) - MSE(v1+f).
    if cells_collapse_identical(raw_loo, HSTAR_LEVELS, generator, regime):
        loo_sum = _IDENTITY_ZERO_SUMMARY
    else:
        loo_sum, _ = _pair_seed_outcomes(
            indexed.get((loo_can, generator, regime), {}),
            indexed.get((hstar_can, generator, regime), {}),
            metric="mse",
            subtract_b_from_a=True,
        )

    if cells_collapse_identical(aoi_base_lv, aoi_lv, generator, regime):
        aoi_sum = _IDENTITY_ZERO_SUMMARY
    else:
        aoi_sum, _ = _pair_seed_outcomes(
            indexed.get((aoi_base_can, generator, regime), {}),
            indexed.get((aoi_can, generator, regime), {}),
            metric="mse",
            subtract_b_from_a=True,
        )

    interaction = (
        _is_evaluable_summary(loo_sum)
        and _is_evaluable_summary(aoi_sum)
        and (float(loo_sum.mean or 0.0) * float(aoi_sum.mean or 0.0) < 0.0)
    )
    return LooAoiRow(
        choice=choice,
        generator=generator,
        regime=regime,
        hstar_cell=hstar_can,
        loo_cell=loo_can,
        loo_level_not_run=loo_not_run,
        aoi_base_cell=aoi_base_can,
        aoi_cell=aoi_can,
        loo=loo_sum,
        aoi=aoi_sum,
        interaction=interaction,
    )


def build_package_h_loo_aoi_table(
    outcomes: Sequence[SeedOutcome],
    *,
    generators: Sequence[str] = lgr.A3_GENERATORS,
    regimes: Sequence[str] = lgr.REGIMES,
) -> tuple[LooAoiRow, ...]:
    """Compute Package H's leave-one-out and add-one-in table with 95% intervals per A4 section 2."""
    indexed = _index_outcomes(outcomes)
    return tuple(
        _build_one_loo_aoi_row(choice, gen, reg, indexed)
        for gen in generators
        for reg in regimes
        for choice in H_CHOICES
    )


def package_j_named_cells() -> dict[str, dict[str, str]]:
    """Return A4 section 3 Package J's 124 named cells (89 distinct canonical cells)."""
    cells: dict[str, dict[str, str]] = {}
    for arch_name, (enc, rdt) in PACKAGE_J_ARCHS.items():
        for g_val in lgr.FACTORS["G"]:
            cells[f"{arch_name}.G={g_val}"] = lgr.make_levels(E=enc, R=rdt, G=g_val)
    for g_val in ("c", "t"):
        for n_val in lgr.FACTORS["N"]:
            for ab_val in lgr.FACTORS["AB"]:
                for sc_val in lgr.FACTORS["SC"]:
                    for ea_val in lgr.FACTORS["EA"]:
                        key = f"A11.G={g_val}.{n_val}.{ab_val}.{sc_val}.{ea_val}"
                        cells[key] = lgr.make_levels(
                            E="l6", R="lin", G=g_val, N=n_val, AB=ab_val, SC=sc_val, EA=ea_val
                        )
    bases = {
        "v1": dict(lgr.V1),
        "A11m": lgr.make_levels(E="l6", R="lin", G="m"),
        "A11t": dict(A11T_LEVELS),
    }
    for base_name, base_lv in bases.items():
        for fac, val in (("AN", "rfz"), ("AN", "rjt"), ("NE", "n1"), ("RN", "r1")):
            cells[f"{base_name}.{fac}={val}"] = lgr.make_levels(base_lv, **{fac: val})
    return cells


@dataclass(frozen=True)
class ComparisonSpec:
    """One named Package J comparison pair with its J5 analysis stage."""

    comparison_id: str
    group: str
    analysis_stage: int
    cell_a_name: str
    cell_a_levels: Mapping[str, str]
    cell_b_name: str
    cell_b_levels: Mapping[str, str]


@dataclass(frozen=True)
class ComparisonResult:
    """Evaluated paired contrast (cell_a - cell_b) with interval and helpful direction."""

    comparison_id: str
    group: str
    analysis_stage: int
    cell_a_name: str
    cell_a_canonical: str
    cell_b_name: str
    cell_b_canonical: str
    generator: str
    regime: str
    metric: str
    helpful_sign: int
    summary: PairedSummary
    n_failed_seeds: int


def _applicable_g_levels(generator: str) -> tuple[str, ...]:
    if generator in lgr.SCREENED_LIKE:
        return lgr.FACTORS["G"]
    return tuple(g for g in lgr.FACTORS["G"] if g not in _SCREENED_ONLY_G)


def _j_arch_and_edge_specs(generator: str) -> list[ComparisonSpec]:
    specs: list[ComparisonSpec] = []
    g_levels = _applicable_g_levels(generator)
    arch_pairs = (("A10", "v1"), ("A01", "v1"), ("A11", "v1"), ("A11", "A10"), ("A11", "A01"))
    for g_val in g_levels:
        for a_name, b_name in arch_pairs:
            ea, ra = PACKAGE_J_ARCHS[a_name]
            eb, rb = PACKAGE_J_ARCHS[b_name]
            specs.append(
                ComparisonSpec(
                    comparison_id=f"arch_effect:G={g_val}:{a_name}_vs_{b_name}",
                    group="arch_effect",
                    analysis_stage=1,
                    cell_a_name=f"{a_name}.G={g_val}",
                    cell_a_levels=lgr.make_levels(E=ea, R=ra, G=g_val),
                    cell_b_name=f"{b_name}.G={g_val}",
                    cell_b_levels=lgr.make_levels(E=eb, R=rb, G=g_val),
                )
            )

    edge_pairs: list[tuple[str, str]] = [
        ("true", "c"),
        ("true", "m"),
        ("true", "t"),
        ("t", "c"),
        ("t", "m"),
        ("c", "none"),
        ("c", "zero"),
        ("m", "none"),
        ("m", "zero"),
        ("t", "none"),
        ("t", "zero"),
        ("none", "zero"),
        ("m", "rand"),
        ("t", "rand"),
        ("c", "rand"),
    ]
    if generator in lgr.SCREENED_LIKE:
        edge_pairs.extend([("t", "q"), ("k2", "rk2"), ("k3", "rk3"), ("k2", "c"), ("k3", "c")])

    for arch_name, (enc, rdt) in PACKAGE_J_ARCHS.items():
        for ga, gb in edge_pairs:
            specs.append(
                ComparisonSpec(
                    comparison_id=f"edge_set:{arch_name}:{ga}_vs_{gb}",
                    group="edge_set",
                    analysis_stage=1,
                    cell_a_name=f"{arch_name}.G={ga}",
                    cell_a_levels=lgr.make_levels(E=enc, R=rdt, G=ga),
                    cell_b_name=f"{arch_name}.G={gb}",
                    cell_b_levels=lgr.make_levels(E=enc, R=rdt, G=gb),
                )
            )
    return specs


def _j_attention_stage1_specs() -> list[ComparisonSpec]:
    stage1: list[ComparisonSpec] = []
    seen: set[str] = set()
    for g_val in ("c", "t"):
        n_vals = lgr.FACTORS["N"] if g_val == "t" else ("pr",)
        for n_val in n_vals:
            for ab_val in lgr.FACTORS["AB"]:
                base_gat = lgr.canonicalize(
                    lgr.make_levels(E="l6", R="lin", G=g_val, N=n_val, AB=ab_val, SC="gat")
                )
                for sc_val in ("mean", "gv2", "sig"):
                    cand = lgr.canonicalize(
                        lgr.make_levels(E="l6", R="lin", G=g_val, N=n_val, AB=ab_val, SC=sc_val)
                    )
                    if cand["N"] != n_val or cand["AB"] != ab_val:
                        continue
                    cid = f"attention_stage1:A11.G={g_val}.{n_val}.{ab_val}:{sc_val}_vs_gat"
                    if cid not in seen:
                        seen.add(cid)
                        stage1.append(
                            ComparisonSpec(
                                cid,
                                "attention_stage1",
                                1,
                                f"A11.G={g_val}.{n_val}.{ab_val}.{sc_val}.e0",
                                cand,
                                f"A11.G={g_val}.{n_val}.{ab_val}.gat.e0",
                                base_gat,
                            )
                        )
            for sc_val in ("gat", "gv2"):
                a0_lv = lgr.canonicalize(
                    lgr.make_levels(E="l6", R="lin", G=g_val, N=n_val, AB="a0", SC=sc_val)
                )
                a1_lv = lgr.canonicalize(
                    lgr.make_levels(E="l6", R="lin", G=g_val, N=n_val, AB="a1", SC=sc_val)
                )
                cid = f"attention_stage1:A11.G={g_val}.{n_val}.{sc_val}:a1_vs_a0"
                if cid not in seen:
                    seen.add(cid)
                    stage1.append(
                        ComparisonSpec(
                            cid,
                            "attention_stage1",
                            1,
                            f"A11.G={g_val}.{n_val}.a1.{sc_val}.e0",
                            a1_lv,
                            f"A11.G={g_val}.{n_val}.a0.{sc_val}.e0",
                            a0_lv,
                        )
                    )
    for sc_val in ("gat", "mean", "gv2"):
        ab_vals = ("a0",) if sc_val == "mean" else lgr.FACTORS["AB"]
        for ab_val in ab_vals:
            pr_lv = lgr.canonicalize(
                lgr.make_levels(E="l6", R="lin", G="t", N="pr", AB=ab_val, SC=sc_val)
            )
            x_lv = lgr.canonicalize(
                lgr.make_levels(E="l6", R="lin", G="t", N="x", AB=ab_val, SC=sc_val)
            )
            cid = f"attention_stage1:A11.G=t.{ab_val}.{sc_val}:x_vs_pr"
            if cid not in seen:
                seen.add(cid)
                stage1.append(
                    ComparisonSpec(
                        cid,
                        "attention_stage1",
                        1,
                        f"A11.G=t.x.{ab_val}.{sc_val}.e0",
                        x_lv,
                        f"A11.G=t.pr.{ab_val}.{sc_val}.e0",
                        pr_lv,
                    )
                )
    return stage1


def _j_ea_stage2_specs() -> list[ComparisonSpec]:
    stage2: list[ComparisonSpec] = []
    seen: set[str] = set()
    for g_val in ("c", "t"):
        n_vals = lgr.FACTORS["N"] if g_val == "t" else ("pr",)
        for n_val in n_vals:
            for ab_val in lgr.FACTORS["AB"]:
                for sc_val in ("gat", "gv2", "sig"):
                    e0_lv = lgr.canonicalize(
                        lgr.make_levels(
                            E="l6", R="lin", G=g_val, N=n_val, AB=ab_val, SC=sc_val, EA="e0"
                        )
                    )
                    e1_lv = lgr.canonicalize(
                        lgr.make_levels(
                            E="l6", R="lin", G=g_val, N=n_val, AB=ab_val, SC=sc_val, EA="e1"
                        )
                    )
                    if e0_lv == e1_lv:
                        continue
                    prefix = f"A11.G={e0_lv['G']}.{e0_lv['N']}.{e0_lv['AB']}.{e0_lv['SC']}"
                    cid = f"edge_attr_stage2:{prefix}:e1_vs_e0"
                    if cid not in seen:
                        seen.add(cid)
                        stage2.append(
                            ComparisonSpec(
                                cid,
                                "edge_attr_stage2",
                                2,
                                f"{prefix}.e1",
                                e1_lv,
                                f"{prefix}.e0",
                                e0_lv,
                            )
                        )
    return stage2


def _j_anchor_and_primary_specs(generator: str) -> list[ComparisonSpec]:
    specs: list[ComparisonSpec] = []
    bases = {
        "v1": dict(lgr.V1),
        "A11m": lgr.make_levels(E="l6", R="lin", G="m"),
        "A11t": dict(A11T_LEVELS),
    }
    for base_name, base_lv in bases.items():
        for fac, val in (("AN", "rfz"), ("AN", "rjt"), ("NE", "n1"), ("RN", "r1")):
            mod_lv = lgr.make_levels(base_lv, **{fac: val})
            specs.append(
                ComparisonSpec(
                    comparison_id=f"anchor_embed_revin:{base_name}:{fac}={val}_vs_base",
                    group="anchor_embed_revin",
                    analysis_stage=1,
                    cell_a_name=f"{base_name}.{fac}={val}",
                    cell_a_levels=mod_lv,
                    cell_b_name=base_name,
                    cell_b_levels=base_lv,
                )
            )

    ctrl_name = lgr.primary_control_for(generator)
    ctrl_lv = lgr.make_levels(G="m") if ctrl_name == "A00" else lgr.make_levels(G="c")
    ctrl_can = lgr.canonical_string(ctrl_lv)
    seen_primary: set[str] = {ctrl_can}
    for name, lv in package_j_named_cells().items():
        if generator not in lgr.SCREENED_LIKE and lv["G"] in _SCREENED_ONLY_G:
            continue
        can = lgr.canonical_string(lv)
        if can in seen_primary:
            continue
        seen_primary.add(can)
        specs.append(
            ComparisonSpec(
                comparison_id=f"primary_control:{name}_vs_{ctrl_name}",
                group="primary_control",
                analysis_stage=1,
                cell_a_name=name,
                cell_a_levels=lgr.canonicalize(lv),
                cell_b_name=ctrl_name,
                cell_b_levels=ctrl_lv,
            )
        )
    return specs


def package_j_comparison_specs(generator: str) -> tuple[ComparisonSpec, ...]:
    """Return Package J comparisons ordered with Stage 1 (N/AB/SC/arch/edge) before Stage 2 (EA)."""
    if generator not in lgr.A3_GENERATORS:
        raise ValueError(f"unknown generator: {generator!r}")
    arch_edge = _j_arch_and_edge_specs(generator)
    attn_s1 = _j_attention_stage1_specs()
    ea_s2 = _j_ea_stage2_specs()
    anchor_primary = _j_anchor_and_primary_specs(generator)
    return tuple((*arch_edge, *attn_s1, *anchor_primary, *ea_s2))


def evaluate_package_j_comparisons(
    outcomes: Sequence[SeedOutcome],
    *,
    generator: str,
    regime: str,
    specs: Sequence[ComparisonSpec] | None = None,
    metric: str = "mse",
) -> tuple[ComparisonResult, ...]:
    """Evaluate Package J paired contrasts (cell_a - cell_b) with 95% intervals on saved outcomes."""
    if metric not in _VALID_METRICS:
        raise ValueError(f"unknown metric {metric!r}")
    indexed = _index_outcomes(outcomes)
    helpful_sign = 1 if metric == "share" else -1
    chosen = package_j_comparison_specs(generator) if specs is None else tuple(specs)

    results: list[ComparisonResult] = []
    for spec in chosen:
        can_a = lgr.canonical_string(spec.cell_a_levels)
        can_b = lgr.canonical_string(spec.cell_b_levels)
        keys_a = lgr.cell_fit_keys(lgr.canonicalize(spec.cell_a_levels), generator, regime)
        keys_b = lgr.cell_fit_keys(lgr.canonicalize(spec.cell_b_levels), generator, regime)
        if keys_a is None or keys_b is None:
            summary, n_failed = _NOT_APPLICABLE_SUMMARY, 0
        elif keys_a == keys_b:
            summary, n_failed = _IDENTITY_ZERO_SUMMARY, 0
        else:
            summary, n_failed = _pair_seed_outcomes(
                indexed.get((can_a, generator, regime), {}),
                indexed.get((can_b, generator, regime), {}),
                metric=metric,
                subtract_b_from_a=True,
            )
        results.append(
            ComparisonResult(
                comparison_id=spec.comparison_id,
                group=spec.group,
                analysis_stage=spec.analysis_stage,
                cell_a_name=spec.cell_a_name,
                cell_a_canonical=can_a,
                cell_b_name=spec.cell_b_name,
                cell_b_canonical=can_b,
                generator=generator,
                regime=regime,
                metric=metric,
                helpful_sign=helpful_sign,
                summary=summary,
                n_failed_seeds=n_failed,
            )
        )
    return tuple(results)
