"""A3/A4 zero-fit readings, Package H/J comparisons, exploratory verdicts, and lead analysis.

Pure functions over saved prediction arrays, attention arrays, and fold metadata (no model
training, no reads under ``data/`` or ``verification/6a-*``).
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass
import hashlib
import json
import math
from pathlib import Path
import shutil
import sys
from types import MappingProxyType
from typing import Protocol, cast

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
STATUS_DIFF_HELDOUT = "not_applicable_different_heldout"
STATUS_HELDOUT_MISMATCH = "heldout_mismatch"
STATUS_FOLD_MISMATCH = "fold_mismatch"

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
    first = float(values[0])
    if all(float(v) == first for v in values):
        return first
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
    is_constant = all(v == vals[0] for v in vals)
    mean_v = vals[0] if is_constant else _exact_mean(vals)
    if k == 1:
        return PairedSummary(1, mean_v, None, None, None, None, n_pos, STATUS_NOT_EVALUABLE)
    # Detect constant deltas before np.std so non-binary floats like [0.1, 0.1, 0.1] give exact 0 SD.
    sd_v = 0.0 if is_constant else float(np.std(np.asarray(vals, dtype=np.float64), ddof=1))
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


def _bitwise_equal_mask(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    raw_a = np.ascontiguousarray(a)
    raw_b = np.ascontiguousarray(b)
    if raw_a.dtype == raw_b.dtype and raw_a.dtype == np.float32:
        return np.asarray(raw_a.view(np.uint32) == raw_b.view(np.uint32), dtype=bool)
    f64_a = np.ascontiguousarray(raw_a, dtype=np.float64)
    f64_b = np.ascontiguousarray(raw_b, dtype=np.float64)
    return np.asarray(f64_a.view(np.uint64) == f64_b.view(np.uint64), dtype=bool)


def compute_tie_reading(
    y_test: np.ndarray,
    pred_cell: np.ndarray,
    pred_comparator: np.ndarray,
) -> TieReading:
    """Compute bitwise tie count, all-row delta, and differing-row delta for two saved forecasts."""
    y = _as_1d_f64(y_test, "y_test")
    cell = _as_1d_f64(pred_cell, "pred_cell")
    comp = _as_1d_f64(pred_comparator, "pred_comparator")
    if not (y.shape == cell.shape == comp.shape):
        raise ValueError(f"shape mismatch: y={y.shape}, cell={cell.shape}, comp={comp.shape}")

    tied = _bitwise_equal_mask(pred_cell, pred_comparator)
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


def array_sha256(arr: np.ndarray) -> str:
    """SHA-256 digest over a 1-D finite float64 forecast array (shape + raw IEEE-754 bytes)."""
    vec = np.ascontiguousarray(_as_1d_f64(arr, "arr"), dtype=np.float64)
    h = hashlib.sha256()
    h.update(f"f64:{vec.shape}:".encode())
    h.update(vec.tobytes())
    return h.hexdigest()


def arm5_twin_canonical(levels: Mapping[str, str], *, sample_size: int = 109) -> str:
    """Canonical identity of a cell's own G=zero Arm 5 twin (keeping AN, NE, RN and all else)."""
    return lgr.canonical_string(lgr.make_levels(levels, G="zero"), sample_size=sample_size)


@dataclass(frozen=True)
class CandidateForecastInput:
    """Authenticated candidate forecast context for Arm 5 twin comb50 and encompassing checks."""

    levels: Mapping[str, str]
    y_test: np.ndarray
    pred_cell: np.ndarray
    pred_control: np.ndarray
    sample_size: int = 109
    fold_sha256: str = ""
    heldout_sha256: str = ""


@dataclass(frozen=True)
class Arm5TwinInput:
    """Authenticated G=zero Arm 5 twin checkpoint payload (identity, size, fold, held-out, digest)."""

    canonical: str
    pred: np.ndarray
    sample_size: int
    fold_sha256: str
    heldout_sha256: str
    pred_sha256: str


def _authenticate_arm5_twin(
    candidate: CandidateForecastInput,
    arm5_twin: Arm5TwinInput,
) -> None:
    if arm5_twin.sample_size != candidate.sample_size:
        raise ValueError(
            f"Arm 5 twin sample_size {arm5_twin.sample_size} != candidate {candidate.sample_size}"
        )
    expected_twin = arm5_twin_canonical(candidate.levels, sample_size=candidate.sample_size)
    if arm5_twin.canonical != expected_twin:
        raise ValueError(
            f"Arm 5 twin mismatch: got {arm5_twin.canonical!r}, expected own twin {expected_twin!r}"
        )
    if not candidate.fold_sha256 or arm5_twin.fold_sha256 != candidate.fold_sha256:
        raise ValueError(
            f"Arm 5 twin fold_sha256 {arm5_twin.fold_sha256!r} != candidate {candidate.fold_sha256!r}"
        )
    if not candidate.heldout_sha256 or arm5_twin.heldout_sha256 != candidate.heldout_sha256:
        raise ValueError(
            f"Arm 5 twin heldout_sha256 {arm5_twin.heldout_sha256!r} != "
            f"candidate {candidate.heldout_sha256!r}"
        )
    actual_sha = array_sha256(arm5_twin.pred)
    if arm5_twin.pred_sha256 != actual_sha:
        raise ValueError(
            f"Arm 5 twin payload digest mismatch: expected {arm5_twin.pred_sha256!r}, got {actual_sha!r}"
        )


def compute_comb50_for_cell(
    candidate: CandidateForecastInput,
    *,
    arm5_twin: Arm5TwinInput | None = None,
) -> Comb50Reading:
    """Authenticate twin key, size, fold/held-out hashes, and payload digest before comb50.arm5."""
    if arm5_twin is not None:
        _authenticate_arm5_twin(candidate, arm5_twin)
    return compute_comb50_reading(
        candidate.y_test,
        candidate.pred_cell,
        candidate.pred_control,
        pred_arm5_twin=None if arm5_twin is None else arm5_twin.pred,
    )


def compute_twin_enc_for_cell(
    candidate: CandidateForecastInput,
    arm5_twin: Arm5TwinInput,
) -> EncReading:
    """Authenticate twin checkpoint payload before computing twin encompassing reading (J12)."""
    _authenticate_arm5_twin(candidate, arm5_twin)
    return compute_enc_reading(candidate.y_test, candidate.pred_cell, arm5_twin.pred)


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
        first_non_ok = next(
            (d.arm5_status for d in draws if d.arm5_status != STATUS_OK),
            STATUS_NOT_RUN,
        )
        return AggregatedComb50Draws(len(draws), mse_comb, delta_ctrl, delta_cell, first_non_ok)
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
    """Saved activations and raw trained-head outputs (excluding target_mean) for cf.* readings."""

    z_train: np.ndarray
    z_test: np.ndarray
    y_train: np.ndarray
    y_test: np.ndarray
    head_train: np.ndarray
    head_test: np.ndarray
    target_mean: float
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
    """Compute cf.loo, cf.1e-4, cf.1e-1, cf.1e2 matching #246 E3: (y - (mu + head)) / sd."""
    if not math.isfinite(inputs.target_mean):
        raise ValueError(f"target_mean must be finite, got {inputs.target_mean!r}")
    if not math.isfinite(inputs.target_scale) or inputs.target_scale <= 0.0:
        raise ValueError(f"target_scale must be finite and positive, got {inputs.target_scale!r}")
    z_tr = _as_2d_f64(inputs.z_train, "z_train")
    z_te = _as_2d_f64(inputs.z_test, "z_test")
    y_tr = _as_1d_f64(inputs.y_train, "y_train")
    y_te = _as_1d_f64(inputs.y_test, "y_test")
    head_tr = _as_1d_f64(inputs.head_train, "head_train")
    head_te = _as_1d_f64(inputs.head_test, "head_test")

    mu = float(inputs.target_mean)
    sd = float(inputs.target_scale)
    g_target_tr = (y_tr - (mu + head_tr)) / sd
    results: dict[str, CfReading] = {}
    for name, alphas in CF_ALPHA_SPECS.items():
        fit = leak.fit_ridge_loocv(z_tr, g_target_tr, z_te, alphas=alphas)
        pred_te = mu + sd * fit.pred_test + head_te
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
    """Saved stage representations and fold targets (raw head_train/head_test without mu)."""

    stages_train: Mapping[str, np.ndarray]
    stages_test: Mapping[str, np.ndarray]
    y_train: np.ndarray
    y_test: np.ndarray
    pred_ols_start_train: np.ndarray
    pred_ols_start_test: np.ndarray
    head_train: np.ndarray
    head_test: np.ndarray
    pred_model_test: np.ndarray
    target_mean: float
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
    return (*known, *extra)


def compute_probe_readings(inputs: ProbeInputs) -> dict[str, ProbeReading]:
    """Compute probe.pb.<stage> (first, per Q10) and probe.e3.<stage> over saved stage arrays."""
    if not math.isfinite(inputs.target_mean):
        raise ValueError(f"target_mean must be finite, got {inputs.target_mean!r}")
    if not math.isfinite(inputs.target_scale) or inputs.target_scale <= 0.0:
        raise ValueError(f"target_scale must be finite and positive, got {inputs.target_scale!r}")
    if set(inputs.stages_train) != set(inputs.stages_test):
        raise ValueError("stages_train and stages_test must have identical stage keys")

    y_tr = _as_1d_f64(inputs.y_train, "y_train")
    y_te = _as_1d_f64(inputs.y_test, "y_test")
    ols_tr = _as_1d_f64(inputs.pred_ols_start_train, "pred_ols_start_train")
    ols_te = _as_1d_f64(inputs.pred_ols_start_test, "pred_ols_start_test")
    head_tr = _as_1d_f64(inputs.head_train, "head_train")
    head_te = _as_1d_f64(inputs.head_test, "head_test")
    mod_te = _as_1d_f64(inputs.pred_model_test, "pred_model_test")

    mu = float(inputs.target_mean)
    sd = float(inputs.target_scale)
    mse_ols = _mse(y_te, ols_te)
    mse_model = _mse(y_te, mod_te)
    pb_target_tr = y_tr - ols_tr
    e3_target_tr = (y_tr - (mu + head_tr)) / sd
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
        pred_e3 = mu + sd * fit_e3.pred_test + head_te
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


_LABEL_INDEPENDENT_LINEAR_PREFIXES = ("L.par.true", "L.rand", "L.all")
type InnerNeighborFn = Callable[[np.ndarray, np.ndarray, np.ndarray], Sequence[int]]


def _resolve_split_nodes(
    k: int,
    tr_mask: np.ndarray,
    arrays: tuple[np.ndarray, np.ndarray, np.ndarray],
    outer_nodes: tuple[int, ...],
    inner_spec: tuple[Sequence[Sequence[int]] | None, InnerNeighborFn | None],
) -> tuple[int, ...]:
    inner_nodes, inner_fn = inner_spec
    if inner_fn is not None:
        x_tr, f_tr, y_tr = arrays
        return tuple(sorted({int(n) for n in inner_fn(x_tr[tr_mask], f_tr[tr_mask], y_tr[tr_mask])}))
    if inner_nodes is not None:
        return tuple(sorted({int(n) for n in inner_nodes[k]}))
    return outer_nodes


def linear_xfit_oof(
    fold: LinearFoldArrays,
    outer_nodes: tuple[int, ...],
    *,
    inner_neighbor_nodes: Sequence[Sequence[int]] | None = None,
    inner_neighbor_fn: InnerNeighborFn | None = None,
) -> tuple[np.ndarray, tuple[tuple[int, ...], ...]]:
    """Compute leak-free 5-fold out-of-fold ridge predictions and per-split selected neighbor sets."""
    if inner_neighbor_nodes is not None and len(inner_neighbor_nodes) != XFIT_FOLDS:
        raise ValueError(f"inner_neighbor_nodes must have length {XFIT_FOLDS}")
    y_tr = _as_1d_f64(fold.y_train, "y_train")
    f_tr = _as_2d_f64(fold.f_train, "f_train")
    x_tr = _to_numpy(fold.x_train)
    n_train = len(y_tr)
    oof_g = np.zeros(n_train, dtype=np.float64)
    idx = np.arange(n_train)
    split_nodes: list[tuple[int, ...]] = []

    for k in range(XFIT_FOLDS):
        val_mask = (idx % XFIT_FOLDS) == k
        tr_mask = ~val_mask
        in_ols_tr, _ = _ols_start_predict(f_tr[tr_mask], y_tr[tr_mask], f_tr[val_mask])
        nodes_k = _resolve_split_nodes(
            k, tr_mask, (x_tr, f_tr, y_tr), outer_nodes, (inner_neighbor_nodes, inner_neighbor_fn)
        )
        split_nodes.append(nodes_k)
        if not nodes_k:
            oof_g[val_mask] = 0.0
            continue
        fit_k = leak.fit_ridge_loocv(
            _extract_value_lags(x_tr[tr_mask], nodes_k),
            y_tr[tr_mask] - in_ols_tr,
            _extract_value_lags(x_tr[val_mask], nodes_k),
            alphas=leak.RIDGE_ALPHAS,
        )
        oof_g[val_mask] = fit_k.pred_test
    return oof_g, tuple(split_nodes)


def _linear_xfit_c(
    fold: LinearFoldArrays,
    outer_nodes: tuple[int, ...],
    inner_neighbor_nodes: Sequence[Sequence[int]] | None,
    inner_neighbor_fn: InnerNeighborFn | None = None,
) -> tuple[float, float]:
    y_tr = _as_1d_f64(fold.y_train, "y_train")
    f_tr = _as_2d_f64(fold.f_train, "f_train")
    n_train = len(y_tr)
    oof_r = np.zeros(n_train, dtype=np.float64)
    oof_s = np.ones(n_train, dtype=np.float64)
    idx = np.arange(n_train)
    for k in range(XFIT_FOLDS):
        val_mask = (idx % XFIT_FOLDS) == k
        _, in_ols_val = _ols_start_predict(f_tr[~val_mask], y_tr[~val_mask], f_tr[val_mask])
        oof_r[val_mask] = y_tr[val_mask] - in_ols_val
    oof_g, _ = linear_xfit_oof(
        fold,
        outer_nodes,
        inner_neighbor_nodes=inner_neighbor_nodes,
        inner_neighbor_fn=inner_neighbor_fn,
    )
    return _compute_xfit_c(oof_g, oof_r, oof_s, C_SHRINK_MAX)


def _requires_inner_neighbors(row_name: str) -> bool:
    return not any(row_name.startswith(prefix) for prefix in _LABEL_INDEPENDENT_LINEAR_PREFIXES)


def fit_linear_par_row(
    fold: LinearFoldArrays,
    neighbor_nodes: Sequence[int],
    *,
    row_name: str = "L.par.c",
    inner_neighbors: Sequence[Sequence[int]] | InnerNeighborFn | None = None,
    fixed_c: float | None = None,
) -> LinearRowReading:
    """Plan R1 closed-form ridge-LOOCV on CPI in-neighbours' value lags times cross-fitted c."""
    inner_neighbor_nodes = None if callable(inner_neighbors) else inner_neighbors
    inner_neighbor_fn = inner_neighbors if callable(inner_neighbors) else None
    if fixed_c is None and _requires_inner_neighbors(row_name) and inner_neighbors is None:
        raise ValueError(
            f"{row_name!r} uses label-dependent edges; pass inner_neighbors (5 per-split "
            "sequences or an InnerNeighborFn) so cross-fit splits never reuse outer-fold selections"
        )
    y_tr = _as_1d_f64(fold.y_train, "y_train")
    y_te = _as_1d_f64(fold.y_test, "y_test")
    ols_tr, ols_te = _resolve_ols_start(fold)
    nodes = tuple(sorted({int(n) for n in neighbor_nodes}))
    mse_ols = _mse(y_te, ols_te)
    mse_oracle = (
        None if fold.pred_oracle is None else _mse(y_te, _as_1d_f64(fold.pred_oracle, "pred_oracle"))
    )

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
            c_raw, c_val = _linear_xfit_c(fold, nodes, inner_neighbor_nodes, inner_neighbor_fn)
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
    inner_draw_neighbor_sets: Sequence[Sequence[Sequence[int]]] | None = None,
    fixed_c: float | None = None,
) -> LinearRandRowReading:
    """L.rand: R1 on each matched rk* draw, averaging the draws' losses (not averaged forecasts)."""
    if not draw_neighbor_sets:
        raise ValueError("draw_neighbor_sets must be non-empty")
    if inner_draw_neighbor_sets is not None and len(inner_draw_neighbor_sets) != len(
        draw_neighbor_sets
    ):
        raise ValueError("inner_draw_neighbor_sets must match length of draw_neighbor_sets")
    rows = tuple(
        fit_linear_par_row(
            fold,
            nodes,
            row_name=f"{row_name}:draw{d}",
            inner_neighbors=(
                None if inner_draw_neighbor_sets is None else inner_draw_neighbor_sets[d]
            ),
            fixed_c=fixed_c,
        )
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


REASON_NO_MEDIATED_PATH = "no_mediated_path"


@dataclass(frozen=True)
class TwoStageLinearReading:
    """L.2stage (P9) reading: always not_applicable (no generator has a parent depending on in-neighbours)."""

    row_name: str
    status: str
    reason: str
    generator: str | None = None
    mse: float | None = None
    ratio_vs_ols: float | None = None
    share: float | None = None


def fit_linear_two_stage_row(
    _fold: object = None,
    _parent_in_neighbors: object = None,
    *,
    generator: str | None = None,
    row_name: str = "L.2stage",
) -> TwoStageLinearReading:
    """L.2stage (P9): returns not_applicable/no_mediated_path on every generator without computing."""
    if generator is not None and generator not in lgr.A3_GENERATORS:
        raise ValueError(f"unknown generator: {generator!r}")
    return TwoStageLinearReading(
        row_name=row_name,
        status=STATUS_NOT_APPLICABLE,
        reason=REASON_NO_MEDIATED_PATH,
        generator=generator,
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
H24_XR_LEVELS: Mapping[str, str] = MappingProxyType(
    lgr.make_levels(HSTAR_LEVELS, R="mlp", S="xr")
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
B_BLOCK_CELLS: Mapping[str, Mapping[str, str]] = MappingProxyType({
    "H*": HSTAR_LEVELS,
    "v1": lgr.V1,
    "A11t": A11T_LEVELS,
})
B_BLOCK_SIZES: tuple[int, ...] = (218, 436)
EFFECTS_SCHEMA_VERSION = 1
EFFECT_DIRECTION_HELPFUL = "mse_b_minus_mse_a_gt_0"
EFFECT_RESPONSE_MSE = "held_out_mse"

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
_HELDOUT_MISMATCH_SUMMARY = PairedSummary(0, None, None, None, None, None, 0, STATUS_HELDOUT_MISMATCH)
_FOLD_MISMATCH_SUMMARY = PairedSummary(0, None, None, None, None, None, 0, STATUS_FOLD_MISMATCH)


@dataclass(frozen=True)
class SeedOutcome:
    """Saved per-seed outcome record for one cell on one (generator, regime, seed, sample_size)."""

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
    sample_size: int = 109
    draw: int | None = None
    n_draws_observed: int | None = None


def _expected_draws_for_cell(cell: str) -> int:
    if not cell.startswith("X."):
        return 1
    return lgr.DRAWS if _levels_from_canonical(cell)["G"] in lgr.RANDOM_G else 1


def _failed_draw_outcome(first: SeedOutcome) -> SeedOutcome:
    return SeedOutcome(
        cell=first.cell,
        generator=first.generator,
        regime=first.regime,
        seed=first.seed,
        fold_sha256=first.fold_sha256,
        status=STATUS_FAILED_FIT,
        heldout_sha256=first.heldout_sha256,
        sample_size=first.sample_size,
    )


def _average_seed_draws(
    rows: Sequence[SeedOutcome],
    *,
    require_explicit_draw_count: bool = False,
) -> SeedOutcome:
    first = rows[0]
    expected_draws = _expected_draws_for_cell(first.cell)
    if len(rows) == 1 and first.draw is None:
        if require_explicit_draw_count and expected_draws > 1 and first.n_draws_observed != expected_draws:
            return _failed_draw_outcome(first)
        if first.n_draws_observed is not None and first.n_draws_observed != expected_draws:
            return _failed_draw_outcome(first)
        return first
    draws = [r.draw for r in rows]
    if any(d is None for d in draws) or len(set(draws)) != len(draws):
        raise ValueError(
            f"duplicate or mixed draw records for ({first.cell!r}, {first.generator!r}, "
            f"{first.regime!r}, seed={first.seed}, B={first.sample_size})"
        )
    if any(r.fold_sha256 != first.fold_sha256 for r in rows):
        raise ValueError(f"fold_sha256 mismatch across random draws at seed={first.seed}")
    if any(r.heldout_sha256 != first.heldout_sha256 for r in rows):
        raise ValueError(f"heldout_sha256 mismatch across random draws at seed={first.seed}")
    if set(draws) != set(range(expected_draws)) or any(r.status != STATUS_OK for r in rows):
        return _failed_draw_outcome(first)
    mses = [float(r.mse) for r in rows if r.mse is not None]
    ratios = [float(r.ratio) for r in rows if r.ratio is not None]
    shares = [float(r.share) for r in rows if r.share is not None]
    return SeedOutcome(
        cell=first.cell,
        generator=first.generator,
        regime=first.regime,
        seed=first.seed,
        fold_sha256=first.fold_sha256,
        status=STATUS_OK,
        mse=_exact_mean(mses) if len(mses) == len(rows) else None,
        ratio=_exact_mean(ratios) if len(ratios) == len(rows) else None,
        share=_exact_mean(shares) if len(shares) == len(rows) else None,
        heldout_sha256=first.heldout_sha256,
        sample_size=first.sample_size,
        n_draws_observed=len(rows),
    )


def average_draw_outcomes(
    outcomes: Sequence[SeedOutcome],
    *,
    require_explicit_draw_count: bool = False,
) -> tuple[SeedOutcome, ...]:
    """Average multi-draw random-edge outcomes (rk2/rk3/rand) within each seed per A3 random-draw rule."""
    grouped: dict[tuple[str, str, str, int, int], list[SeedOutcome]] = {}
    for row in outcomes:
        base_cell, eff_size = _parse_cell_and_size(row.cell, default_size=row.sample_size)
        if base_cell != row.cell and eff_size != row.sample_size:
            raise ValueError(
                f"cell suffix sample size {eff_size} disagrees with row.sample_size {row.sample_size}"
            )
        norm_row = (
            row
            if row.cell == base_cell
            else SeedOutcome(
                cell=base_cell,
                generator=row.generator,
                regime=row.regime,
                seed=row.seed,
                fold_sha256=row.fold_sha256,
                status=row.status,
                mse=row.mse,
                ratio=row.ratio,
                share=row.share,
                heldout_sha256=row.heldout_sha256,
                sample_size=eff_size,
                draw=row.draw,
                n_draws_observed=row.n_draws_observed,
            )
        )
        key = (base_cell, row.generator, row.regime, row.seed, eff_size)
        grouped.setdefault(key, []).append(norm_row)
    return tuple(
        _average_seed_draws(rows, require_explicit_draw_count=require_explicit_draw_count)
        for rows in grouped.values()
    )


def heldout_digest(x_test: np.ndarray, y_test: np.ndarray) -> str:
    """SHA-256 digest over ordered held-out inputs and targets per A3 rule 8.2."""
    x_arr = np.ascontiguousarray(_to_numpy(x_test), dtype=np.float64)
    y_arr = np.ascontiguousarray(_as_1d_f64(y_test, "y_test"), dtype=np.float64)
    h = hashlib.sha256()
    h.update(f"x:{x_arr.shape}:".encode())
    h.update(x_arr.tobytes())
    h.update(f"y:{y_arr.shape}:".encode())
    h.update(y_arr.tobytes())
    return h.hexdigest()


def _validate_pair_record(
    row: SeedOutcome,
    expected_seed: int,
    expected_gen: str | None,
    expected_regime: str | None,
    expected_sample_size: int | None,
) -> None:
    if row.seed != expected_seed:
        raise ValueError(f"seed key {expected_seed} disagrees with record seed {row.seed}")
    if expected_gen is not None and row.generator != expected_gen:
        raise ValueError(f"record generator {row.generator!r} != expected {expected_gen!r}")
    if expected_regime is not None and row.regime != expected_regime:
        raise ValueError(f"record regime {row.regime!r} != expected {expected_regime!r}")
    if expected_sample_size is not None and row.sample_size != expected_sample_size:
        raise ValueError(
            f"record sample_size {row.sample_size} != expected {expected_sample_size}"
        )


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
    """Compute paired summary across common seeds, verifying identity and fold_sha256."""
    common_seeds = sorted(set(rows_a) & set(rows_b))
    deltas: list[float] = []
    n_failed = 0
    for seed in common_seeds:
        ra, rb = rows_a[seed], rows_b[seed]
        _validate_pair_record(ra, seed, None, None, None)
        _validate_pair_record(rb, seed, ra.generator, ra.regime, ra.sample_size)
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


@dataclass(frozen=True)
class CrossSizeSpec:
    """Identity and pairing specification for cross-sample-size comparisons (B-block)."""

    generator: str
    regime: str | None = None
    sample_size_a: int | None = None
    sample_size_b: int | None = None
    metric: str = "mse"
    subtract_b_from_a: bool = True


def pair_cross_size_outcomes(
    rows_a: Mapping[int, SeedOutcome],
    rows_b: Mapping[int, SeedOutcome],
    spec: CrossSizeSpec,
) -> tuple[PairedSummary, str, int]:
    """Pair outcomes across sample sizes B per A3 rule 8.2 with full record identity checks."""
    common_seeds = sorted(set(rows_a) & set(rows_b))
    deltas: list[float] = []
    n_failed = 0
    for seed in common_seeds:
        ra, rb = rows_a[seed], rows_b[seed]
        _validate_pair_record(ra, seed, spec.generator, spec.regime, spec.sample_size_a)
        _validate_pair_record(rb, seed, spec.generator, ra.regime, spec.sample_size_b)
        if spec.generator != "known1hop" and (
            not ra.heldout_sha256 or ra.heldout_sha256 != rb.heldout_sha256
        ):
            raise ValueError(
                f"heldout_sha256 mismatch at seed {seed}: "
                f"{ra.heldout_sha256!r} vs {rb.heldout_sha256!r}"
            )
        if ra.status != STATUS_OK or rb.status != STATUS_OK:
            n_failed += 1
            continue
        va, vb = _metric_value(ra, spec.metric), _metric_value(rb, spec.metric)
        if va is None or vb is None:
            continue
        deltas.append((va - vb) if spec.subtract_b_from_a else (vb - va))

    label = "different_heldout_rows" if spec.generator == "known1hop" else "matched_heldout_sha256"
    if not deltas and n_failed > 0:
        return PairedSummary(0, None, None, None, None, None, 0, STATUS_FAILED_FIT), label, n_failed
    return summarize_paired_deltas(deltas), label, n_failed


def cells_collapse_identical(
    levels_a: Mapping[str, str],
    levels_b: Mapping[str, str],
    generator: str,
    regime: str,
    *,
    sample_sizes: tuple[int, int] = (109, 109),
) -> bool:
    """Return True iff two cells share identical fit keys AND forecast transform (e.g. xs != xr)."""
    sample_size_a, sample_size_b = sample_sizes
    if sample_size_a != sample_size_b:
        return False
    can_a = lgr.canonicalize(levels_a)
    can_b = lgr.canonicalize(levels_b)
    # S=xs and S=xr share fit keys but apply different clipping multipliers (1.0 vs 3.0).
    if can_a["S"] != can_b["S"]:
        return False
    keys_a = lgr.cell_fit_keys(can_a, generator, regime, sample_size=sample_size_a)
    keys_b = lgr.cell_fit_keys(can_b, generator, regime, sample_size=sample_size_b)
    return keys_a is not None and keys_b is not None and keys_a == keys_b


def with_arm5_twins(cells: Mapping[str, Mapping[str, str]]) -> dict[str, dict[str, str]]:
    """Add each cell's own G=zero Arm 5 twin (keeping AN, NE, RN and all other settings)."""
    out: dict[str, dict[str, str]] = {k: dict(v) for k, v in cells.items()}
    for name, lv in cells.items():
        out.setdefault(f"{name}~zero", lgr.make_levels(lv, G="zero"))
    return out


def package_h_named_cells() -> dict[str, dict[str, str]]:
    """Return A4 rev 2 Package H base cells (42 named; 84 named / 62 distinct with Arm 5 twins)."""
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
    for s_val in ("w1", "w10", "w100", "xs"):
        cells[f"H24.{s_val}"] = lgr.make_levels(HSTAR_LEVELS, R="mlp", S=s_val)
    for g_val in ("c", "none", "zero", "q", "m"):
        cells[f"H*.G={g_val}"] = lgr.make_levels(HSTAR_LEVELS, G=g_val)
    return cells


@dataclass(frozen=True)
class LooAoiRow:
    """One row of Package H's leave-one-out / add-one-in marginal contribution table (A4 rev 2)."""

    choice: str
    loo_label: str
    generator: str
    regime: str
    hstar_cell: str
    loo_cell: str
    loo_level_not_run: tuple[str, ...]
    aoi_base_cell: str
    aoi_cell: str
    loo: PairedSummary
    aoi: PairedSummary
    loo_n_failed: int
    aoi_n_failed: int
    context_dependent: bool
    helpful_sign: int = 1


def _ci_strictly_positive(summary: PairedSummary) -> bool:
    return (
        summary.status in (STATUS_OK, STATUS_ZERO_SE)
        and summary.ci_low is not None
        and summary.ci_low > 0.0
    )


def _ci_strictly_negative(summary: PairedSummary) -> bool:
    return (
        summary.status in (STATUS_OK, STATUS_ZERO_SE)
        and summary.ci_high is not None
        and summary.ci_high < 0.0
    )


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
    loo_label = "G+N+B" if choice == "G" else choice

    aoi_base_lv = lgr.make_levels(lgr.V1, G="t") if choice in H_NEEDS_T else dict(lgr.V1)
    aoi_base_can = lgr.canonical_string(aoi_base_lv)
    aoi_lv = lgr.make_levels(aoi_base_lv, **{choice: HSTAR_LEVELS[choice]})
    aoi_can = lgr.canonical_string(aoi_lv)

    # Positive means choice helps: loo = MSE(H*-f) - MSE(H*), aoi = MSE(base) - MSE(v1+f).
    if cells_collapse_identical(raw_loo, HSTAR_LEVELS, generator, regime):
        loo_sum, loo_n_failed = _IDENTITY_ZERO_SUMMARY, 0
    else:
        loo_sum, loo_n_failed = _pair_seed_outcomes(
            indexed.get((loo_can, generator, regime), {}),
            indexed.get((hstar_can, generator, regime), {}),
            metric="mse",
            subtract_b_from_a=True,
        )

    if cells_collapse_identical(aoi_base_lv, aoi_lv, generator, regime):
        aoi_sum, aoi_n_failed = _IDENTITY_ZERO_SUMMARY, 0
    else:
        aoi_sum, aoi_n_failed = _pair_seed_outcomes(
            indexed.get((aoi_base_can, generator, regime), {}),
            indexed.get((aoi_can, generator, regime), {}),
            metric="mse",
            subtract_b_from_a=True,
        )

    # A4 rev 4 section 2: G is excluded from context_dependent (LOO changes G+N+B, AOI changes G alone).
    context_dep = (
        False
        if choice == "G"
        else (
            (_ci_strictly_positive(loo_sum) and _ci_strictly_negative(aoi_sum))
            or (_ci_strictly_negative(loo_sum) and _ci_strictly_positive(aoi_sum))
        )
    )
    return LooAoiRow(
        choice=choice,
        loo_label=loo_label,
        generator=generator,
        regime=regime,
        hstar_cell=hstar_can,
        loo_cell=loo_can,
        loo_level_not_run=loo_not_run,
        aoi_base_cell=aoi_base_can,
        aoi_cell=aoi_can,
        loo=loo_sum,
        aoi=aoi_sum,
        loo_n_failed=loo_n_failed,
        aoi_n_failed=aoi_n_failed,
        context_dependent=context_dep,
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
    """Return A4 rev 2 Package J base cells (124 named; 248 named / 97 distinct with Arm 5 twins)."""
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


H24_BASE_LEVELS: Mapping[str, str] = MappingProxyType(
    lgr.make_levels(HSTAR_LEVELS, R="mlp", S="s0")
)
EFFECT_PAIRING_SHARED = "matched_heldout_sha256"
EFFECT_PAIRING_DIFFERENT = "different_heldout_rows"


@dataclass(frozen=True)
class EffectSpec:
    """One frozen A4 rev 3 effect entry for effects.json: weights (-1 on A, +1 on B) -> MSE(B)-MSE(A)>0."""

    effect_id: str
    package: str
    family: str
    cell_a_name: str
    cell_a_canonical: str
    cell_a_sample_size: int
    cell_b_name: str
    cell_b_canonical: str
    cell_b_sample_size: int
    generator: str
    regime: str
    weight_a: float = -1.0
    weight_b: float = 1.0
    direction: str = EFFECT_DIRECTION_HELPFUL
    response: str = EFFECT_RESPONSE_MSE
    pairing: str = EFFECT_PAIRING_SHARED
    analysis_stage: int = 1
    label: str = ""

    def __post_init__(self) -> None:
        if not (math.isfinite(self.weight_a) and math.isfinite(self.weight_b)):
            raise ValueError("EffectSpec weights must be finite")
        if self.pairing not in (EFFECT_PAIRING_SHARED, EFFECT_PAIRING_DIFFERENT):
            raise ValueError(f"invalid EffectSpec pairing: {self.pairing!r}")


@dataclass(frozen=True)
class EffectResult:
    """Evaluated frozen A4 effect with exact pairing, failed count, seeds, and A-vs-B tie readings."""

    spec: EffectSpec
    summary: PairedSummary
    n_failed_seeds: int
    seeds_observed: tuple[int, ...]
    tie_status: str
    pairing_label: str
    tie_readings: tuple[TieReading, ...] = ()


def _applicable_g_levels(generator: str) -> tuple[str, ...]:
    if generator in lgr.SCREENED_LIKE:
        return lgr.FACTORS["G"]
    return tuple(g for g in lgr.FACTORS["G"] if g not in _SCREENED_ONLY_G)


def _effect_entry(
    meta: tuple[str, str, str],
    ep_a: tuple[str, Mapping[str, str], int],
    ep_b: tuple[str, Mapping[str, str], int],
    panel: tuple[str, str],
    *,
    stage_label: tuple[int, str] = (1, ""),
) -> EffectSpec:
    effect_id, package, family = meta
    name_a, lv_a, b_a = ep_a
    name_b, lv_b, b_b = ep_b
    gen, reg = panel
    analysis_stage, label = stage_label
    pairing = (
        EFFECT_PAIRING_DIFFERENT
        if (family == "size" and gen == "known1hop")
        else EFFECT_PAIRING_SHARED
    )
    return EffectSpec(
        effect_id=effect_id,
        package=package,
        family=family,
        cell_a_name=name_a,
        cell_a_canonical=lgr.canonical_string(lv_a),
        cell_a_sample_size=b_a,
        cell_b_name=name_b,
        cell_b_canonical=lgr.canonical_string(lv_b),
        cell_b_sample_size=b_b,
        generator=gen,
        regime=reg,
        pairing=pairing,
        analysis_stage=analysis_stage,
        label=label,
    )


def _a4_h_effects(gen: str, reg: str) -> list[EffectSpec]:
    out: list[EffectSpec] = []
    for fac in H_CHOICES:
        loo_label = "G+N+B" if fac == "G" else fac
        loo_lv = lgr.make_levels(HSTAR_LEVELS, **{fac: lgr.V1[fac]})
        out.append(
            _effect_entry(
                (f"PkgH:loo:{loo_label}:{gen}:{reg}", "PkgH", "loo"),
                ("H*", HSTAR_LEVELS, 109),
                (f"H*-{fac}", loo_lv, 109),
                (gen, reg),
            )
        )
        aoi_base_name = "v1+G=t" if fac in H_NEEDS_T else "v1"
        aoi_base_lv = lgr.make_levels(lgr.V1, G="t") if fac in H_NEEDS_T else dict(lgr.V1)
        aoi_lv = lgr.make_levels(aoi_base_lv, **{fac: HSTAR_LEVELS[fac]})
        out.append(
            _effect_entry(
                (f"PkgH:aoi:{fac}:{gen}:{reg}", "PkgH", "aoi"),
                (f"v1+{fac}", aoi_lv, 109),
                (aoi_base_name, aoi_base_lv, 109),
                (gen, reg),
            )
        )

    h_variants: list[tuple[str, Mapping[str, str]]] = [
        (f"H*.{fac}={val}", lgr.make_levels(HSTAR_LEVELS, **{fac: val}))
        for fac, vals in _H_VARIANTS.items()
        for val in vals
    ]
    h_variants.extend(
        (f"H*.G={g}", lgr.make_levels(HSTAR_LEVELS, G=g))
        for g in ("c", "none", "zero", "m")
        if g not in _SCREENED_ONLY_G or gen in lgr.SCREENED_LIKE
    )
    for var_name, var_lv in h_variants:
        out.append(
            _effect_entry(
                (f"PkgH:h_variant:{var_name}_vs_H*:{gen}:{reg}", "PkgH", "h_variant"),
                (var_name, var_lv, 109),
                ("H*", HSTAR_LEVELS, 109),
                (gen, reg),
            )
        )
    # A4 rev 5 4.8.2: H22 tiers (A=H* vs B=H*.G=q) and H26 relax (A=H*.G=q vs B=H*.G=c).
    if gen in lgr.SCREENED_LIKE:
        hstar_q = lgr.make_levels(HSTAR_LEVELS, G="q")
        hstar_c = lgr.make_levels(HSTAR_LEVELS, G="c")
        out.append(
            _effect_entry(
                (f"PkgH:tiers:t_vs_q_with_N_B:{gen}:{reg}", "PkgH", "tiers"),
                ("H*", HSTAR_LEVELS, 109),
                ("H*.G=q", hstar_q, 109),
                (gen, reg),
                stage_label=(1, "t vs q (with N, B)"),
            )
        )
        out.append(
            _effect_entry(
                (f"PkgH:relax:H*.G=q_vs_H*.G=c:{gen}:{reg}", "PkgH", "relax"),
                ("H*.G=q", hstar_q, 109),
                ("H*.G=c", hstar_c, 109),
                (gen, reg),
                stage_label=(1, "q vs c"),
            )
        )
    # A4 rev 3 4.8.2: decoder (H*.R=mlp.S=s0 vs H*) and shrink (H24.{w1,w10,w100,xs} vs H*.R=mlp.S=s0).
    out.append(
        _effect_entry(
            (f"PkgH:decoder:H*.R=mlp.S=s0_vs_H*:{gen}:{reg}", "PkgH", "decoder"),
            ("H*.R=mlp.S=s0", H24_BASE_LEVELS, 109),
            ("H*", HSTAR_LEVELS, 109),
            (gen, reg),
        )
    )
    out.extend(
        _effect_entry(
            (f"PkgH:shrink:H24.{s_val}_vs_H*.R=mlp.S=s0:{gen}:{reg}", "PkgH", "shrink"),
            (f"H24.{s_val}", lgr.make_levels(HSTAR_LEVELS, R="mlp", S=s_val), 109),
            ("H*.R=mlp.S=s0", H24_BASE_LEVELS, 109),
            (gen, reg),
        )
        for s_val in ("w1", "w10", "w100", "xs")
    )
    return out


def _a4_j_arch_graph_var_size_effects(gen: str, reg: str) -> list[EffectSpec]:
    out: list[EffectSpec] = []
    g_levels = _applicable_g_levels(gen)
    for g_val in g_levels:
        v1_lv = lgr.make_levels(E="tcn", R="mlp", G=g_val)
        for arch_name in ("A10", "A01", "A11"):
            enc, rdt = PACKAGE_J_ARCHS[arch_name]
            out.append(
                _effect_entry(
                    (f"PkgJ:arch:{arch_name}_vs_v1:G={g_val}:{gen}:{reg}", "PkgJ", "arch"),
                    (f"{arch_name}.G={g_val}", lgr.make_levels(E=enc, R=rdt, G=g_val), 109),
                    (f"v1.G={g_val}", v1_lv, 109),
                    (gen, reg),
                )
            )
    for arch_name, (enc, rdt) in PACKAGE_J_ARCHS.items():
        base_c = lgr.make_levels(E=enc, R=rdt, G="c")
        for g_val in g_levels:
            if g_val == "c":
                continue
            out.append(
                _effect_entry(
                    (f"PkgJ:graph:{arch_name}.G={g_val}_vs_c:{gen}:{reg}", "PkgJ", "graph"),
                    (f"{arch_name}.G={g_val}", lgr.make_levels(E=enc, R=rdt, G=g_val), 109),
                    (f"{arch_name}.G=c", base_c, 109),
                    (gen, reg),
                )
            )
    var_bases = {
        "v1": dict(lgr.V1),
        "A11m": lgr.make_levels(E="l6", R="lin", G="m"),
        "A11t": dict(A11T_LEVELS),
    }
    for base_name, base_lv in var_bases.items():
        for fac, val in (("AN", "rfz"), ("AN", "rjt"), ("NE", "n1"), ("RN", "r1")):
            out.append(
                _effect_entry(
                    (f"PkgJ:var:{base_name}.{fac}={val}_vs_{base_name}:{gen}:{reg}", "PkgJ", "var"),
                    (f"{base_name}.{fac}={val}", lgr.make_levels(base_lv, **{fac: val}), 109),
                    (base_name, base_lv, 109),
                    (gen, reg),
                )
            )
    for cell_name, cell_lv in B_BLOCK_CELLS.items():
        out.extend(
            _effect_entry(
                (f"PkgJ:size:{cell_name}@b{b_size}_vs_b109:{gen}:{reg}", "PkgJ", "size"),
                (f"{cell_name}@b{b_size}", cell_lv, b_size),
                (f"{cell_name}@b109", cell_lv, 109),
                (gen, reg),
            )
            for b_size in B_BLOCK_SIZES
        )
    return out


def _a4_j_attn_effects(gen: str, reg: str) -> list[EffectSpec]:
    """A4 rev 3 4.8.2: attn (all at EA=e0 vs A11.pr.a0.gat.e0) and ea (e1 vs identical e0 twin)."""
    attn_specs: list[EffectSpec] = []
    ea_specs: list[EffectSpec] = []
    for g_val in ("c", "t"):
        base_lv = lgr.canonicalize(
            lgr.make_levels(E="l6", R="lin", G=g_val, N="pr", AB="a0", SC="gat", EA="e0")
        )
        base_can = lgr.canonical_string(base_lv)
        base_name = f"A11.G={g_val}.pr.a0.gat.e0"
        seen_e0: set[str] = set()
        for n_val in lgr.FACTORS["N"]:
            for ab_val in lgr.FACTORS["AB"]:
                for sc_val in lgr.FACTORS["SC"]:
                    e0_lv = lgr.canonicalize(
                        lgr.make_levels(
                            E="l6", R="lin", G=g_val, N=n_val, AB=ab_val, SC=sc_val, EA="e0"
                        )
                    )
                    e0_can = lgr.canonical_string(e0_lv)
                    if e0_can in seen_e0:
                        continue
                    seen_e0.add(e0_can)
                    stem = f"A11.G={e0_lv['G']}.{e0_lv['N']}.{e0_lv['AB']}.{e0_lv['SC']}"
                    e0_name = f"{stem}.e0"
                    if e0_can != base_can:
                        attn_specs.append(
                            _effect_entry(
                                (f"PkgJ:attn:{e0_name}_vs_base:{gen}:{reg}", "PkgJ", "attn"),
                                (e0_name, e0_lv, 109),
                                (base_name, base_lv, 109),
                                (gen, reg),
                                stage_label=(1, ""),
                            )
                        )
                    e1_lv = lgr.canonicalize(lgr.make_levels(e0_lv, EA="e1"))
                    e1_name = f"{stem}.e1"
                    ea_specs.append(
                        _effect_entry(
                            (f"PkgJ:ea:{e1_name}_vs_e0:{gen}:{reg}", "PkgJ", "ea"),
                            (e1_name, e1_lv, 109),
                            (e0_name, e0_lv, 109),
                            (gen, reg),
                            stage_label=(2, ""),
                        )
                    )
    return [*attn_specs, *ea_specs]


def _a4_j_topk_effects(gen: str, reg: str) -> list[EffectSpec]:
    """A4 rev 4 4.8.2: topk family (k2 vs rk2, k3 vs rk3, k2/k3 vs none) on screened/nonlin."""
    if gen not in lgr.SCREENED_LIKE:
        return []
    out: list[EffectSpec] = []
    for arch_name, (enc, rdt) in PACKAGE_J_ARCHS.items():
        for g_a, g_b in (("k2", "rk2"), ("k3", "rk3"), ("k2", "none"), ("k3", "none")):
            out.append(
                _effect_entry(
                    (f"PkgJ:topk:{arch_name}.{g_a}_vs_{g_b}:{gen}:{reg}", "PkgJ", "topk"),
                    (f"{arch_name}.G={g_a}", lgr.make_levels(E=enc, R=rdt, G=g_a), 109),
                    (f"{arch_name}.G={g_b}", lgr.make_levels(E=enc, R=rdt, G=g_b), 109),
                    (gen, reg),
                )
            )
    return out


def _a4_j_gatv2_effects(gen: str, reg: str) -> list[EffectSpec]:
    """A4 rev 5 4.8.2: gatv2 pairs (SC=gv2 vs SC=mean and vs G=none) at same arch/G/N/AB/EA."""
    out: list[EffectSpec] = []
    ea_vals = lgr.FACTORS["EA"] if gen in lgr.SCREENED_LIKE else ("e0",)
    for g_val in ("c", "t"):
        seen_gv2: set[str] = set()
        for n_val in lgr.FACTORS["N"]:
            for ab_val in lgr.FACTORS["AB"]:
                for ea_val in ea_vals:
                    gv2_lv = lgr.canonicalize(
                        lgr.make_levels(
                            E="l6", R="lin", G=g_val, N=n_val, AB=ab_val, SC="gv2", EA=ea_val
                        )
                    )
                    gv2_can = lgr.canonical_string(gv2_lv)
                    if gv2_can in seen_gv2:
                        continue
                    seen_gv2.add(gv2_can)
                    stem = f"A11.G={gv2_lv['G']}.{gv2_lv['N']}.{gv2_lv['AB']}.{gv2_lv['EA']}"
                    mean_lv = lgr.canonicalize(lgr.make_levels(gv2_lv, SC="mean"))
                    none_lv = lgr.canonicalize(lgr.make_levels(gv2_lv, G="none"))
                    out.append(
                        _effect_entry(
                            (f"PkgJ:gatv2:{stem}.gv2_vs_mean:{gen}:{reg}", "PkgJ", "gatv2"),
                            (f"{stem}.gv2", gv2_lv, 109),
                            (f"{stem}.mean", mean_lv, 109),
                            (gen, reg),
                        )
                    )
                    out.append(
                        _effect_entry(
                            (f"PkgJ:gatv2:{stem}.gv2_vs_none:{gen}:{reg}", "PkgJ", "gatv2"),
                            (f"{stem}.gv2", gv2_lv, 109),
                            ("A11.G=none", none_lv, 109),
                            (gen, reg),
                        )
                    )
    return out


def build_a4_effect_list(
    *,
    generators: Sequence[str] = lgr.A3_GENERATORS,
    regimes: Sequence[str] = lgr.REGIMES,
) -> tuple[EffectSpec, ...]:
    """Generate the complete frozen A4 rev 5 effect list (section 4.8.1-4.8.2)."""
    all_effects: list[EffectSpec] = []
    for gen in generators:
        if gen not in lgr.A3_GENERATORS:
            raise ValueError(f"unknown generator: {gen!r}")
        for reg in regimes:
            if reg not in lgr.REGIMES:
                raise ValueError(f"unknown regime: {reg!r}")
            all_effects.extend(_a4_h_effects(gen, reg))
            all_effects.extend(_a4_j_arch_graph_var_size_effects(gen, reg))
            all_effects.extend(_a4_j_topk_effects(gen, reg))
            all_effects.extend(_a4_j_gatv2_effects(gen, reg))
            all_effects.extend(_a4_j_attn_effects(gen, reg))
    return tuple(all_effects)


def effects_json_bytes(effects: Sequence[EffectSpec]) -> bytes:
    """Canonical JSON byte representation of effects.json for registry hashing."""
    payload = {
        "schema_version": EFFECTS_SCHEMA_VERSION,
        "n_effects": len(effects),
        "effects": [asdict(e) for e in effects],
    }
    return _canonical_json_bytes(payload)


def effects_sha256(effects: Sequence[EffectSpec]) -> str:
    """SHA-256 hex digest of the canonical effects.json payload."""
    return hashlib.sha256(effects_json_bytes(effects)).hexdigest()


def write_effects_artifact(
    output_path: Path,
    effects: Sequence[EffectSpec],
) -> tuple[Path, str]:
    """Write frozen effects.json outside the git worktree, refusing overwrite."""
    out_path = Path(output_path)
    _check_outside_repo(out_path)
    if out_path.exists():
        raise LeadListError(f"refusing to overwrite existing effects artifact: {out_path}")
    raw = effects_json_bytes(effects)
    digest = hashlib.sha256(raw).hexdigest()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.parent / f".stage.{out_path.name}.{digest[:12]}"
    tmp_path.write_bytes(raw)
    tmp_path.rename(out_path)
    return out_path, digest


def _parse_effect_spec(raw: Mapping[str, object]) -> EffectSpec:
    try:
        return EffectSpec(
            effect_id=str(raw["effect_id"]),
            package=str(raw["package"]),
            family=str(raw["family"]),
            cell_a_name=str(raw["cell_a_name"]),
            cell_a_canonical=str(raw["cell_a_canonical"]),
            cell_a_sample_size=int(cast(int, raw["cell_a_sample_size"])),
            cell_b_name=str(raw["cell_b_name"]),
            cell_b_canonical=str(raw["cell_b_canonical"]),
            cell_b_sample_size=int(cast(int, raw["cell_b_sample_size"])),
            generator=str(raw["generator"]),
            regime=str(raw["regime"]),
            weight_a=float(cast(float, raw["weight_a"])),
            weight_b=float(cast(float, raw["weight_b"])),
            direction=str(raw["direction"]),
            response=str(raw["response"]),
            pairing=str(raw.get("pairing", EFFECT_PAIRING_SHARED)),
            analysis_stage=int(cast(int, raw["analysis_stage"])),
            label=str(raw.get("label", "")),
        )
    except (KeyError, TypeError, ValueError) as exc:
        raise LeadListError(f"malformed effect entry: {exc}") from exc


def load_and_verify_effects_artifact(
    effects_path: Path,
    *,
    expected_sha256: str,
) -> tuple[EffectSpec, ...]:
    """Load effects.json and verify its SHA-256 against the registry-committed digest."""
    if not _is_hex64(expected_sha256):
        raise LeadListError(f"expected_sha256 must be 64-hex, got {expected_sha256!r}")
    epath = Path(effects_path)
    if not epath.is_file():
        raise LeadListError(f"missing frozen effects artifact: {epath}")
    raw = epath.read_bytes()
    actual = hashlib.sha256(raw).hexdigest()
    if actual != expected_sha256:
        raise LeadListError(
            f"effects artifact modified: actual SHA-256 {actual!r} != expected {expected_sha256!r}"
        )
    payload = cast(dict[str, object], json.loads(raw.decode("utf-8")))
    raw_effects = cast(Sequence[Mapping[str, object]], payload.get("effects", ()))
    effects = tuple(_parse_effect_spec(e) for e in raw_effects)
    if len(effects) != int(cast(int, payload.get("n_effects", -1))):
        raise LeadListError("effects count disagrees with n_effects")
    return effects


def _parse_cell_and_size(cell: str, default_size: int = 109) -> tuple[str, int]:
    """Split optional ``@b<N>`` sample-size suffix from a cell key or canonical string."""
    if "@b" not in cell:
        return cell, int(default_size)
    base, suffix = cell.rsplit("@b", 1)
    try:
        parsed = int(suffix)
    except ValueError as exc:
        raise ValueError(f"malformed sample-size suffix on cell {cell!r}") from exc
    if parsed <= 0:
        raise ValueError(f"sample size must be positive on cell {cell!r}")
    return base, parsed


def _levels_from_canonical(canonical_str: str) -> dict[str, str]:
    base = canonical_str.split("@", 1)[0]
    parts = base.split(".")
    if len(parts) != 1 + len(lgr.FACTOR_ORDER) or parts[0] != "X":
        raise ValueError(f"malformed canonical string: {canonical_str!r}")
    return dict(zip(lgr.FACTOR_ORDER, parts[1:], strict=True))


def _index_outcomes_by_size(
    outcomes: Sequence[SeedOutcome],
    *,
    require_explicit_draw_count: bool = False,
) -> dict[tuple[str, str, str, int], dict[int, SeedOutcome]]:
    averaged = average_draw_outcomes(
        outcomes, require_explicit_draw_count=require_explicit_draw_count
    )
    indexed: dict[tuple[str, str, str, int], dict[int, SeedOutcome]] = {}
    for row in averaged:
        key = (row.cell, row.generator, row.regime, row.sample_size)
        indexed.setdefault(key, {})[row.seed] = row
    return indexed


def _is_different_heldout_effect(spec: EffectSpec) -> bool:
    """True ONLY for registered cross-size known1hop size effects (A4 rev 4 4.8.3)."""
    return (
        spec.family == "size"
        and spec.generator == "known1hop"
        and spec.cell_a_sample_size != spec.cell_b_sample_size
        and spec.pairing == EFFECT_PAIRING_DIFFERENT
    )


def _pair_mismatch_status(
    ra: SeedOutcome,
    rb: SeedOutcome,
    *,
    same_size: bool,
) -> str | None:
    """Return 'heldout_mismatch' or 'fold_mismatch' when a pair violates A4 rev 5 4.8.3 pairing."""
    if not ra.heldout_sha256 or ra.heldout_sha256 != rb.heldout_sha256:
        return STATUS_HELDOUT_MISMATCH
    if same_size and (not ra.fold_sha256 or ra.fold_sha256 != rb.fold_sha256):
        return STATUS_FOLD_MISMATCH
    return None


@dataclass(frozen=True)
class EffectForecasts:
    """Held-out targets and per-endpoint / per-draw forecast maps for A-vs-B tie readings."""

    y_test_by_fold: Mapping[tuple[str, str, int, int], np.ndarray] | None = None
    pred_by_outcome: Mapping[tuple[str, str, str, int, int], np.ndarray] | None = None
    pred_by_draw: Mapping[tuple[str, str, str, int, int, int], np.ndarray] | None = None


def _seed_draw_tie_reading(
    spec: EffectSpec,
    seed: int,
    y_vec: np.ndarray,
    forecasts: EffectForecasts,
    draw_counts: tuple[int, int],
) -> TieReading | None:
    n_a, n_b = draw_counts
    p_map, d_map = forecasts.pred_by_outcome, forecasts.pred_by_draw
    if d_map is None:
        return None
    draw_ties: list[TieReading] = []
    for d in range(max(n_a, n_b)):
        pa = (
            d_map.get((spec.cell_a_canonical, spec.generator, spec.regime, seed, spec.cell_a_sample_size, d))
            if n_a > 1
            else (
                None
                if p_map is None
                else p_map.get((spec.cell_a_canonical, spec.generator, spec.regime, seed, spec.cell_a_sample_size))
            )
        )
        pb = (
            d_map.get((spec.cell_b_canonical, spec.generator, spec.regime, seed, spec.cell_b_sample_size, d))
            if n_b > 1
            else (
                None
                if p_map is None
                else p_map.get((spec.cell_b_canonical, spec.generator, spec.regime, seed, spec.cell_b_sample_size))
            )
        )
        if pa is None or pb is None:
            return None
        draw_ties.append(compute_tie_reading(y_vec, pa, pb))
    agg = aggregate_tie_draws(draw_ties)
    return TieReading(
        n_total=sum(t.n_total for t in draw_ties),
        n_tied=agg.n_tied_total,
        n_diff=sum(t.n_diff for t in draw_ties),
        mse_cell_all=_exact_mean([t.mse_cell_all for t in draw_ties]),
        mse_comparator_all=_exact_mean([t.mse_comparator_all for t in draw_ties]),
        delta_all=agg.delta_all,
        delta_diff=agg.delta_diff,
        status=agg.status,
    )


def _seed_tie_reading_from_forecasts(
    spec: EffectSpec,
    seed: int,
    forecasts: EffectForecasts,
) -> TieReading | None:
    y_map = forecasts.y_test_by_fold
    if y_map is None:
        return None
    y_vec = y_map.get((spec.generator, spec.regime, seed, spec.cell_a_sample_size))
    if y_vec is None:
        y_vec = y_map.get((spec.generator, spec.regime, seed, spec.cell_b_sample_size))
    if y_vec is None:
        return None
    n_a = _expected_draws_for_cell(spec.cell_a_canonical)
    n_b = _expected_draws_for_cell(spec.cell_b_canonical)
    if forecasts.pred_by_draw is not None and (n_a > 1 or n_b > 1):
        return _seed_draw_tie_reading(spec, seed, y_vec, forecasts, (n_a, n_b))
    p_map = forecasts.pred_by_outcome
    if p_map is None:
        return None
    pa = p_map.get((spec.cell_a_canonical, spec.generator, spec.regime, seed, spec.cell_a_sample_size))
    pb = p_map.get((spec.cell_b_canonical, spec.generator, spec.regime, seed, spec.cell_b_sample_size))
    return None if (pa is None or pb is None) else compute_tie_reading(y_vec, pa, pb)


def _derive_effect_tie_readings(
    spec: EffectSpec,
    seeds: tuple[int, ...],
    pairing_label: str,
    forecasts: EffectForecasts,
) -> tuple[str, tuple[TieReading, ...]]:
    """Compute J11 tie reading on an effect's own A vs B forecasts (per-draw before aggregation)."""
    if pairing_label == EFFECT_PAIRING_DIFFERENT:
        return STATUS_DIFF_HELDOUT, ()
    if pairing_label in (STATUS_HELDOUT_MISMATCH, STATUS_FOLD_MISMATCH):
        return STATUS_NOT_APPLICABLE, ()
    if forecasts.y_test_by_fold is None or not seeds:
        return STATUS_NOT_EVALUABLE, ()
    readings: list[TieReading] = []
    for s in seeds:
        reading = _seed_tie_reading_from_forecasts(spec, s, forecasts)
        if reading is None:
            return STATUS_NOT_EVALUABLE, ()
        readings.append(reading)
    status = STATUS_OK if any(r.status == STATUS_OK for r in readings) else STATUS_ALL_TIED
    return status, tuple(readings)


def _evaluate_weighted_effect_pairs(
    spec: EffectSpec,
    rows_a: Mapping[int, SeedOutcome],
    rows_b: Mapping[int, SeedOutcome],
) -> tuple[PairedSummary, str, int]:
    common_seeds = sorted(set(rows_a) & set(rows_b))
    same_size = spec.cell_a_sample_size == spec.cell_b_sample_size
    diff_heldout = _is_different_heldout_effect(spec)
    deltas: list[float] = []
    n_failed = 0
    for seed in common_seeds:
        ra, rb = rows_a[seed], rows_b[seed]
        _validate_pair_record(ra, seed, spec.generator, spec.regime, spec.cell_a_sample_size)
        _validate_pair_record(rb, seed, spec.generator, spec.regime, spec.cell_b_sample_size)
        if not diff_heldout:
            mismatch = _pair_mismatch_status(ra, rb, same_size=same_size)
            if mismatch == STATUS_HELDOUT_MISMATCH:
                return _HELDOUT_MISMATCH_SUMMARY, STATUS_HELDOUT_MISMATCH, n_failed
            if mismatch == STATUS_FOLD_MISMATCH:
                return _FOLD_MISMATCH_SUMMARY, STATUS_FOLD_MISMATCH, n_failed
        if ra.status != STATUS_OK or rb.status != STATUS_OK:
            n_failed += 1
            continue
        va, vb = _metric_value(ra, "mse"), _metric_value(rb, "mse")
        if va is None or vb is None:
            continue
        deltas.append(spec.weight_a * va + spec.weight_b * vb)
    p_label = EFFECT_PAIRING_DIFFERENT if diff_heldout else EFFECT_PAIRING_SHARED
    if not deltas and n_failed > 0:
        return PairedSummary(0, None, None, None, None, None, 0, STATUS_FAILED_FIT), p_label, n_failed
    return summarize_paired_deltas(deltas), p_label, n_failed


def evaluate_frozen_effects(
    effects: Sequence[EffectSpec],
    outcomes: Sequence[SeedOutcome],
    *,
    y_test_by_fold: Mapping[tuple[str, str, int, int], np.ndarray] | None = None,
    pred_by_outcome: Mapping[tuple[str, str, str, int, int], np.ndarray] | None = None,
    pred_by_draw: Mapping[tuple[str, str, str, int, int, int], np.ndarray] | None = None,
) -> tuple[EffectResult, ...]:
    """Evaluate frozen A4 rev 4 effects: weight_a * MSE(A) + weight_b * MSE(B) = MSE(B) - MSE(A) > 0."""
    indexed = _index_outcomes_by_size(outcomes)
    forecasts = EffectForecasts(y_test_by_fold, pred_by_outcome, pred_by_draw)
    results: list[EffectResult] = []
    for spec in effects:
        lv_a = _levels_from_canonical(spec.cell_a_canonical)
        lv_b = _levels_from_canonical(spec.cell_b_canonical)
        keys_a = lgr.cell_fit_keys(
            lv_a, spec.generator, spec.regime, sample_size=spec.cell_a_sample_size
        )
        keys_b = lgr.cell_fit_keys(
            lv_b, spec.generator, spec.regime, sample_size=spec.cell_b_sample_size
        )
        if keys_a is None or keys_b is None:
            results.append(EffectResult(spec, _NOT_APPLICABLE_SUMMARY, 0, (), STATUS_NOT_APPLICABLE, "n/a"))
            continue
        if cells_collapse_identical(
            lv_a,
            lv_b,
            spec.generator,
            spec.regime,
            sample_sizes=(spec.cell_a_sample_size, spec.cell_b_sample_size),
        ):
            results.append(EffectResult(spec, _IDENTITY_ZERO_SUMMARY, 0, (), STATUS_ALL_TIED, "identity_zero"))
            continue

        rows_a = indexed.get((spec.cell_a_canonical, spec.generator, spec.regime, spec.cell_a_sample_size), {})
        rows_b = indexed.get((spec.cell_b_canonical, spec.generator, spec.regime, spec.cell_b_sample_size), {})
        common_seeds = tuple(sorted(set(rows_a) & set(rows_b)))
        summary, p_label, n_failed = _evaluate_weighted_effect_pairs(spec, rows_a, rows_b)
        tie_status, tie_readings = _derive_effect_tie_readings(spec, common_seeds, p_label, forecasts)
        results.append(
            EffectResult(spec, summary, n_failed, common_seeds, tie_status, p_label, tie_readings)
        )
    return tuple(results)


def frozen_effects_by_id(
    frozen_effects: Sequence[EffectSpec] | None = None,
    *,
    effects_path: Path | None = None,
    expected_sha256: str | None = None,
) -> Mapping[str, EffectSpec]:
    """Load and authenticate frozen A4 EffectSpecs keyed by effect_id."""
    if effects_path is not None:
        if expected_sha256 is None:
            raise LeadListError("expected_sha256 is required when loading effects_path")
        effs = load_and_verify_effects_artifact(effects_path, expected_sha256=expected_sha256)
    else:
        effs = build_a4_effect_list() if frozen_effects is None else tuple(frozen_effects)
        if expected_sha256 is not None and effects_sha256(effs) != expected_sha256:
            raise LeadListError(
                f"frozen effects digest {effects_sha256(effs)!r} != expected {expected_sha256!r}"
            )
    return MappingProxyType({e.effect_id: e for e in effs})


def _opt_float_close(a: float | None, b: float | None) -> bool:
    if a is None or b is None:
        return a is b
    return math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-12)


def audit_effect_result(
    result: EffectResult,
    outcomes: Sequence[SeedOutcome],
    *,
    forecasts: EffectForecasts | None = None,
    frozen_effects: Sequence[EffectSpec] | None = None,
) -> None:
    """Resolve effect_id against frozen effects.json, recompute interval & A-vs-B ties, reject tampering."""
    reg_map = frozen_effects_by_id(frozen_effects)
    canonical_spec = reg_map.get(result.spec.effect_id)
    if canonical_spec is None or result.spec != canonical_spec:
        raise ValueError(
            f"effect definition mismatch for {result.spec.effect_id!r}: "
            "does not match frozen registry EffectSpec"
        )
    fc = EffectForecasts() if forecasts is None else forecasts
    expected = evaluate_frozen_effects(
        (canonical_spec,),
        outcomes,
        y_test_by_fold=fc.y_test_by_fold,
        pred_by_outcome=fc.pred_by_outcome,
        pred_by_draw=fc.pred_by_draw,
    )[0]
    if (
        result.pairing_label != expected.pairing_label
        or result.summary.status != expected.summary.status
        or result.summary.k != expected.summary.k
        or not _opt_float_close(result.summary.mean, expected.summary.mean)
        or not _opt_float_close(result.summary.ci_low, expected.summary.ci_low)
        or not _opt_float_close(result.summary.ci_high, expected.summary.ci_high)
    ):
        raise ValueError(
            f"effect audit failed for {result.spec.effect_id!r}: "
            f"published summary={result.summary} != recomputed={expected.summary}"
        )
    if result.tie_status != expected.tie_status or result.tie_readings != expected.tie_readings:
        raise ValueError(
            f"effect tie audit failed for {result.spec.effect_id!r}: "
            "published tie readings disagree with A-vs-B recomputation"
        )


A4_PUBLICATION_FIELDS: frozenset[str] = frozenset(
    {
        "head_only_mse",
        "oracle_mse",
        "tie",
        "comb50",
        "comb50.arm5",
        "enc",
        "diag_attn_perm",
        "cf.ridge",
        "H24.xs",
        "H24.xr",
        "R1",
        "L.par",
        "L.rand",
        "L.all",
    }
)


@dataclass(frozen=True)
class PublicationCoverageSample:
    """Emitted cell and effect publication rows checked by verify_a4_coverage."""

    cell_rows: Sequence[Mapping[str, object]]
    effect_rows: Sequence[Mapping[str, object]]


@dataclass(frozen=True)
class EffectEndpointReq:
    """Exact frozen-endpoint coverage requirement across applicable generator panels."""

    family: str
    cell_a_canonical: str
    cell_a_sample_size: int
    cell_b_canonical: str
    cell_b_sample_size: int
    generators: tuple[str, ...] = lgr.A3_GENERATORS


@dataclass(frozen=True)
class SuggestionCoverageSpec:
    """A4 rev 4 section 2 effective coverage requirement for one H/J suggestion ID."""

    suggestion_id: str
    required_effective_cells: tuple[tuple[str, int, tuple[str, ...]], ...] = ()
    required_effects: tuple[EffectEndpointReq, ...] = ()
    required_cell_fields: tuple[str, ...] = ()
    required_effect_fields: tuple[str, ...] = ()


def _eff_cell(
    levels: Mapping[str, str],
    sample_size: int = 109,
    generators: tuple[str, ...] = lgr.A3_GENERATORS,
) -> tuple[str, int, tuple[str, ...]]:
    return (lgr.canonical_string(levels), sample_size, generators)


def _eff_req(
    family: str,
    lv_a: Mapping[str, str],
    lv_b: Mapping[str, str],
    *,
    sizes: tuple[int, int] = (109, 109),
    generators: tuple[str, ...] = lgr.A3_GENERATORS,
) -> EffectEndpointReq:
    return EffectEndpointReq(
        family=family,
        cell_a_canonical=lgr.canonical_string(lv_a),
        cell_a_sample_size=sizes[0],
        cell_b_canonical=lgr.canonical_string(lv_b),
        cell_b_sample_size=sizes[1],
        generators=generators,
    )


def build_a4_coverage_specs() -> Mapping[str, SuggestionCoverageSpec]:
    """Map every applicable H/J suggestion to per-panel effective cells, exact endpoints, and emitted fields."""
    hstar = HSTAR_LEVELS
    scr = tuple(lgr.SCREENED_LIKE)
    v1_t = lgr.make_levels(lgr.V1, G="t")
    a11_m = lgr.make_levels(E="l6", R="lin", G="m")
    a11_c = lgr.make_levels(E="l6", R="lin", G="c")
    a11_none = lgr.make_levels(E="l6", R="lin", G="none")
    a11_k2 = lgr.make_levels(E="l6", R="lin", G="k2")
    a11_rk2 = lgr.make_levels(E="l6", R="lin", G="rk2")
    a11_k3 = lgr.make_levels(E="l6", R="lin", G="k3")
    a11_rk3 = lgr.make_levels(E="l6", R="lin", G="rk3")
    specs = (
        SuggestionCoverageSpec("H1", (_eff_cell(lgr.make_levels(hstar, E="dir")),), (_eff_req("h_variant", lgr.make_levels(hstar, E="dir"), hstar),)),
        SuggestionCoverageSpec("H2", (_eff_cell(hstar), _eff_cell(lgr.make_levels(hstar, E="l6"))), (_eff_req("loo", hstar, lgr.make_levels(hstar, E=lgr.V1["E"])),)),
        SuggestionCoverageSpec("H3", (_eff_cell(hstar), _eff_cell(lgr.make_levels(hstar, RN="r1"))), (_eff_req("h_variant", lgr.make_levels(hstar, RN="r1"), hstar),)),
        SuggestionCoverageSpec("H4", (_eff_cell(hstar),), (_eff_req("loo", hstar, lgr.make_levels(hstar, R=lgr.V1["R"])),)),
        SuggestionCoverageSpec("H5", (_eff_cell(hstar),), (_eff_req("loo", hstar, lgr.make_levels(hstar, G=lgr.V1["G"])), _eff_req("aoi", v1_t, lgr.V1))),
        SuggestionCoverageSpec("H6", (_eff_cell(hstar),), (_eff_req("loo", hstar, lgr.make_levels(hstar, AB=lgr.V1["AB"])), _eff_req("aoi", lgr.make_levels(lgr.V1, AB=hstar["AB"]), lgr.V1))),
        SuggestionCoverageSpec("H7", (_eff_cell(hstar),), (_eff_req("loo", hstar, lgr.make_levels(hstar, N=lgr.V1["N"])), _eff_req("aoi", lgr.make_levels(v1_t, N=hstar["N"]), v1_t))),
        SuggestionCoverageSpec("H8", (_eff_cell(lgr.make_levels(hstar, D="d24")), _eff_cell(lgr.make_levels(hstar, D="d32")))),
        SuggestionCoverageSpec("H9", (_eff_cell(lgr.make_levels(hstar, H="h2c")), _eff_cell(lgr.make_levels(hstar, H="h2a")), _eff_cell(lgr.make_levels(hstar, H="h2g")))),
        SuggestionCoverageSpec("H10", (_eff_cell(hstar),), (_eff_req("loo", hstar, lgr.make_levels(hstar, B=lgr.V1["B"])), _eff_req("aoi", lgr.make_levels(v1_t, B=hstar["B"]), v1_t))),
        SuggestionCoverageSpec("H11", (_eff_cell(hstar),), (_eff_req("loo", hstar, lgr.make_levels(hstar, EA=lgr.V1["EA"]), generators=scr),)),
        SuggestionCoverageSpec("H12", (_eff_cell(hstar), _eff_cell(lgr.make_levels(hstar, AN="frz")), _eff_cell(lgr.make_levels(hstar, AN="rfz")))),
        SuggestionCoverageSpec("H14", (_eff_cell(lgr.make_levels(hstar, R="gam")),), (_eff_req("h_variant", lgr.make_levels(hstar, R="gam"), hstar),)),
        SuggestionCoverageSpec("H15", (_eff_cell(lgr.make_levels(hstar, W="p10")), _eff_cell(lgr.make_levels(hstar, W="p30")))),
        SuggestionCoverageSpec("H16", (), (), ("head_only_mse", "oracle_mse")),
        SuggestionCoverageSpec("H19", (_eff_cell(lgr.make_levels(hstar, G="c")), _eff_cell(hstar), _eff_cell(lgr.make_levels(hstar, G="none")))),
        SuggestionCoverageSpec("H20", (_eff_cell(lgr.make_levels(hstar, R="rml")),), (_eff_req("h_variant", lgr.make_levels(hstar, R="rml"), hstar),)),
        SuggestionCoverageSpec("H22", (_eff_cell(lgr.make_levels(hstar, G="q"), 109, scr),), (_eff_req("tiers", hstar, lgr.make_levels(hstar, G="q"), generators=scr),)),
        SuggestionCoverageSpec(
            "H24",
            tuple(_eff_cell(lgr.make_levels(hstar, R="mlp", S=s)) for s in ("w1", "w10", "w100", "xs")),
            (_eff_req("decoder", H24_BASE_LEVELS, hstar), _eff_req("shrink", lgr.make_levels(hstar, R="mlp", S="xs"), H24_BASE_LEVELS)),
            ("cf.ridge", "H24.xs", "H24.xr"),
        ),
        SuggestionCoverageSpec(
            "H26",
            (_eff_cell(lgr.make_levels(hstar, G="m")), _eff_cell(lgr.make_levels(hstar, G="q"), 109, scr)),
            (
                _eff_req("relax", lgr.make_levels(hstar, G="q"), lgr.make_levels(hstar, G="c"), generators=scr),
                _eff_req("h_variant", lgr.make_levels(hstar, G="m"), hstar),
            ),
        ),
        SuggestionCoverageSpec("H28", (_eff_cell(hstar, 218), _eff_cell(hstar, 436)), (_eff_req("size", hstar, hstar, sizes=(218, 109)), _eff_req("size", hstar, hstar, sizes=(436, 109)))),
        SuggestionCoverageSpec("H31", (_eff_cell(lgr.make_levels(hstar, EW="u1")),), (_eff_req("h_variant", lgr.make_levels(hstar, EW="u1"), hstar),)),
        SuggestionCoverageSpec("J2", (_eff_cell(a11_m),), (_eff_req("arch", a11_m, lgr.make_levels(G="m")),)),
        SuggestionCoverageSpec("J4", (_eff_cell(A11T_LEVELS),), (_eff_req("graph", A11T_LEVELS, a11_c),)),
        SuggestionCoverageSpec("J5", (_eff_cell(lgr.make_levels(a11_c, EA="e1"), 109, scr),), (_eff_req("ea", lgr.make_levels(a11_c, EA="e1"), a11_c, generators=scr),)),
        SuggestionCoverageSpec("J9", (_eff_cell(A11T_LEVELS, 218), _eff_cell(A11T_LEVELS, 436)), (_eff_req("size", A11T_LEVELS, A11T_LEVELS, sizes=(218, 109)), _eff_req("size", A11T_LEVELS, A11T_LEVELS, sizes=(436, 109)))),
        SuggestionCoverageSpec("J11", (), (), (), ("tie",)),
        SuggestionCoverageSpec("J12", (_eff_cell(lgr.make_levels(hstar, G="zero")), _eff_cell(lgr.make_levels(A11T_LEVELS, G="zero"))), (), ("comb50", "comb50.arm5", "enc")),
        SuggestionCoverageSpec("J13", (_eff_cell(a11_none), _eff_cell(lgr.make_levels(a11_c, G="zero")))),
        SuggestionCoverageSpec("J14", (), (), ("diag_attn_perm",)),
        SuggestionCoverageSpec("J15", (_eff_cell(lgr.make_levels(a11_c, G="true")), _eff_cell(lgr.make_levels(a11_c, G="rand")))),
        SuggestionCoverageSpec("J17", (), (_eff_req("graph", A11T_LEVELS, a11_c, generators=("nonlin",)),)),
        SuggestionCoverageSpec("J18", (_eff_cell(a11_k2, 109, scr), _eff_cell(a11_rk2, 109, scr)), (_eff_req("topk", a11_k2, a11_rk2, generators=scr), _eff_req("topk", a11_k2, a11_none, generators=scr))),
        SuggestionCoverageSpec("J19", (_eff_cell(a11_k3, 109, scr), _eff_cell(a11_rk3, 109, scr)), (_eff_req("topk", a11_k3, a11_rk3, generators=scr), _eff_req("topk", a11_k3, a11_none, generators=scr))),
        SuggestionCoverageSpec("J20", (_eff_cell(lgr.make_levels(a11_c, G="q"), 109, scr),), (_eff_req("graph", lgr.make_levels(a11_c, G="q"), a11_c, generators=scr),)),
        SuggestionCoverageSpec(
            "J21",
            (_eff_cell(lgr.make_levels(a11_c, SC="mean")), _eff_cell(lgr.make_levels(a11_c, SC="gv2")), _eff_cell(lgr.make_levels(a11_c, SC="sig"))),
            (
                _eff_req("gatv2", lgr.make_levels(a11_c, SC="gv2"), lgr.make_levels(a11_c, SC="mean")),
                _eff_req("gatv2", lgr.make_levels(a11_c, SC="gv2"), a11_none),
            ),
        ),
        SuggestionCoverageSpec("J22", (_eff_cell(lgr.make_levels(A11T_LEVELS, AN="rfz")), _eff_cell(lgr.make_levels(A11T_LEVELS, AN="rjt"))), (_eff_req("var", lgr.make_levels(A11T_LEVELS, AN="rjt"), A11T_LEVELS),), ("R1", "L.par", "L.rand", "L.all")),
        SuggestionCoverageSpec("J26", (_eff_cell(lgr.make_levels(A11T_LEVELS, NE="n1")),), (_eff_req("var", lgr.make_levels(A11T_LEVELS, NE="n1"), A11T_LEVELS),)),
        SuggestionCoverageSpec("J27", (_eff_cell(lgr.make_levels(A11T_LEVELS, RN="r1")),), (_eff_req("var", lgr.make_levels(A11T_LEVELS, RN="r1"), A11T_LEVELS),)),
    )
    return MappingProxyType({s.suggestion_id: s for s in specs})


def _check_spec_coverage(
    sid: str,
    spec: SuggestionCoverageSpec,
    effective_by_panel: Mapping[tuple[str, int, str], bool],
    effect_keys: frozenset[tuple[str, str, int, str, int, str]],
    emitted_fields: tuple[set[str], set[str]],
) -> list[str]:
    cell_fields, eff_fields = emitted_fields
    missing: list[str] = []
    for can, b_sz, gens in spec.required_effective_cells:
        missing.extend(
            f"{sid}: missing effective cell ({can}, B={b_sz}, gen={g})"
            for g in gens
            if not effective_by_panel.get((can, b_sz, g), False)
        )
    for req in spec.required_effects:
        missing.extend(
            f"{sid}: missing frozen effect {req.family} {req.cell_a_canonical}@B{req.cell_a_sample_size} vs "
            f"{req.cell_b_canonical}@B{req.cell_b_sample_size} on {g}"
            for g in req.generators
            if (
                req.family,
                req.cell_a_canonical,
                req.cell_a_sample_size,
                req.cell_b_canonical,
                req.cell_b_sample_size,
                g,
            )
            not in effect_keys
        )
    missing.extend(
        f"{sid}: missing emitted cell publication field {f!r}"
        for f in spec.required_cell_fields
        if f not in cell_fields
    )
    missing.extend(
        f"{sid}: missing emitted effect publication field {f!r}"
        for f in spec.required_effect_fields
        if f not in eff_fields
    )
    return missing


def verify_a4_coverage(
    package_cells: Mapping[tuple[str, int], Mapping[str, str]],
    effects: Sequence[EffectSpec],
    publication_sample: PublicationCoverageSample,
) -> None:
    """Verify A4 rev 4 coverage per applicable panel, exact frozen endpoints, and emitted rows."""
    effective_by_panel: dict[tuple[str, int, str], bool] = {}
    for (_, b_sz), lv in package_cells.items():
        can = lgr.canonical_string(lv)
        for gen in lgr.A3_GENERATORS:
            if lgr.cell_fit_keys(lv, gen, "moderate", sample_size=int(b_sz)) is not None:
                effective_by_panel[(can, int(b_sz), gen)] = True
    effect_keys = frozenset(
        (e.family, e.cell_a_canonical, e.cell_a_sample_size, e.cell_b_canonical, e.cell_b_sample_size, e.generator)
        for e in effects
    )
    cell_fields = {k for row in publication_sample.cell_rows for k, v in row.items() if v is not None}
    eff_fields = {k for row in publication_sample.effect_rows for k, v in row.items() if v is not None}
    missing: list[str] = []
    for sid, spec in build_a4_coverage_specs().items():
        missing.extend(
            _check_spec_coverage(sid, spec, effective_by_panel, effect_keys, (cell_fields, eff_fields))
        )
    if missing:
        raise ValueError("A4 effective coverage failed: " + "; ".join(missing))


# ---------------------------------------------------------------------------
# Group 4: Exploratory verdicts, pre-registered lead rule, Holm .05, sealed list
# ---------------------------------------------------------------------------

CONFIRM_SEEDS: tuple[int, ...] = tuple(range(11, 21))
REPLICATION_SEEDS: tuple[int, ...] = tuple(range(21, 31))
FLEET_REPLICATION_SEEDS: tuple[int, ...] = tuple(range(31, 41))
_ALLOWED_REPLICATION_BLOCKS = frozenset({REPLICATION_SEEDS, FLEET_REPLICATION_SEEDS})

NOISE_MAX = 1.02
X_NOISE_MAX = 1.035
NOISE_PAIRED_TOL = 0.01
LIFT_MIN = 0.05
NO_HARM = -0.02
SEEDS_POSITIVE_MIN = 8
HOLM_ALPHA = 0.05

(
    VERDICT_PASS,
    VERDICT_FAIL,
    VERDICT_NOT_EVALUABLE,
    VERDICT_FAILED_FIT,
    VERDICT_NOT_RUN,
) = ("pass", "fail", "not_evaluable", "failed_fit", "not_run")

LEAD_LIST_SCHEMA_VERSION = 1
_REPO_ROOT = Path(__file__).resolve().parents[2]
_HEX64_CHARS = frozenset("0123456789abcdef")


class LeadListError(RuntimeError):
    """Raised when a sealed lead-list artifact is missing, tampered, or mismatched."""


@dataclass(frozen=True)
class ExploratoryCellVerdict:
    """A3/A4 exploratory cell verdict with 1.02 legacy gates reported beside 1.035."""

    cell: str
    status: str
    seeds: tuple[int, ...]
    exploratory_gates: Mapping[str, str]
    legacy_gates: Mapping[str, str]
    per_generator_gates: Mapping[str, Mapping[str, str]]
    exploratory_supported: bool
    legacy_candidate: bool = False
    criterion_changed_post_result: bool = True
    confirmatory: bool = False


def _combine_gate_verdicts(verdicts: Sequence[str]) -> str:
    if not verdicts:
        return VERDICT_NOT_EVALUABLE
    if VERDICT_FAILED_FIT in verdicts:
        return VERDICT_FAILED_FIT
    if VERDICT_FAIL in verdicts:
        return VERDICT_FAIL
    if VERDICT_NOT_EVALUABLE in verdicts:
        return VERDICT_NOT_EVALUABLE
    return VERDICT_PASS


def _extract_exact_seed_series(
    indexed: Mapping[tuple[str, str, str, int], dict[int, SeedOutcome]],
    cell: str,
    generator: str,
    regime: str,
    expected_seeds: tuple[int, ...],
    *,
    sample_size: int = 109,
) -> tuple[SeedOutcome, ...]:
    by_seed = indexed.get((cell, generator, regime, sample_size))
    if by_seed is None:
        raise ValueError(
            f"missing outcomes for ({cell!r}, {generator!r}, {regime!r}, B={sample_size})"
        )
    observed = set(by_seed)
    expected_set = set(expected_seeds)
    if observed != expected_set:
        raise ValueError(
            f"seed set mismatch for ({cell!r}, {generator!r}, {regime!r}, B={sample_size}): "
            f"observed={sorted(observed)} != expected={sorted(expected_set)}"
        )
    return tuple(by_seed[s] for s in expected_seeds)


def _check_paired_hashes(
    cell_rows: Sequence[SeedOutcome],
    ctrl_rows: Sequence[SeedOutcome],
) -> None:
    for c_row, k_row in zip(cell_rows, ctrl_rows, strict=True):
        if c_row.fold_sha256 != k_row.fold_sha256:
            raise ValueError(
                f"fold_sha256 mismatch at seed {c_row.seed}: "
                f"{c_row.fold_sha256!r} vs {k_row.fold_sha256!r}"
            )


def _eval_noise_gates(
    cell_rows: Sequence[SeedOutcome],
    ctrl_rows: Sequence[SeedOutcome],
) -> tuple[str, str, str]:
    _check_paired_hashes(cell_rows, ctrl_rows)
    if any(r.status != STATUS_OK or r.ratio is None for r in cell_rows):
        return VERDICT_FAILED_FIT, VERDICT_FAILED_FIT, VERDICT_FAILED_FIT
    c_ratios = [float(r.ratio) for r in cell_rows if r.ratio is not None]
    mean_ratio = _exact_mean(c_ratios)
    n1 = VERDICT_PASS if mean_ratio <= NOISE_MAX else VERDICT_FAIL
    if any(r.status != STATUS_OK or r.ratio is None for r in ctrl_rows):
        return n1, VERDICT_FAILED_FIT, VERDICT_FAILED_FIT
    k_ratios = [float(r.ratio) for r in ctrl_rows if r.ratio is not None]
    mean_diff = _exact_mean([c - k for c, k in zip(c_ratios, k_ratios, strict=True)])
    n2 = VERDICT_PASS if mean_diff <= NOISE_PAIRED_TOL else VERDICT_FAIL
    xn = VERDICT_PASS if (mean_ratio <= X_NOISE_MAX and n2 == VERDICT_PASS) else VERDICT_FAIL
    return n1, n2, xn


def _eval_share_gate(
    cell_rows: Sequence[SeedOutcome],
    ctrl_rows: Sequence[SeedOutcome],
    *,
    is_lift: bool,
) -> str:
    _check_paired_hashes(cell_rows, ctrl_rows)
    if any(r.status != STATUS_OK for r in cell_rows) or any(
        r.status != STATUS_OK for r in ctrl_rows
    ):
        return VERDICT_FAILED_FIT
    deltas = [
        float(c.share) - float(k.share)
        for c, k in zip(cell_rows, ctrl_rows, strict=True)
        if c.share is not None and k.share is not None
    ]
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


def _default_primary_control_canonical(generator: str) -> str:
    lv = lgr.make_levels(G="m") if generator in ("known1hop", "falseedge") else lgr.V1
    return lgr.canonical_string(lv)


def evaluate_exploratory_verdicts(
    outcomes: Sequence[SeedOutcome],
    *,
    cell_generators: Mapping[str, Sequence[str]],
    control_for_generator: Mapping[str, str] | None = None,
    expected_seeds: Sequence[int] = CONFIRM_SEEDS,
    require_explicit_draw_count: bool = False,
) -> dict[str, ExploratoryCellVerdict]:
    """Evaluate A3/A4 exploratory verdicts (X-M, X-S, X-N) with 1.02 legacy N1 beside 1.035."""
    seeds_tuple = tuple(int(s) for s in expected_seeds)
    if not seeds_tuple or len(set(seeds_tuple)) != len(seeds_tuple):
        raise ValueError(f"expected_seeds must be non-empty unique ints, got {expected_seeds!r}")
    indexed = _index_outcomes_by_size(
        outcomes, require_explicit_draw_count=require_explicit_draw_count
    )

    verdicts: dict[str, ExploratoryCellVerdict] = {}
    for cell, gens in cell_generators.items():
        if not gens:
            raise ValueError(f"cell {cell!r} must have at least one applicable generator")
        base_cell, bsize = _parse_cell_and_size(cell)
        per_gen: dict[str, Mapping[str, str]] = {}
        for gen in gens:
            if control_for_generator is not None and gen in control_for_generator:
                ctrl, _ = _parse_cell_and_size(control_for_generator[gen])
            else:
                ctrl_short = lgr.primary_control_for(gen)
                ctrl = (
                    ctrl_short
                    if (ctrl_short, gen, "noise", bsize) in indexed
                    else _default_primary_control_canonical(gen)
                )
            n_cell = _extract_exact_seed_series(
                indexed, base_cell, gen, "noise", seeds_tuple, sample_size=bsize
            )
            n_ctrl = _extract_exact_seed_series(
                indexed, ctrl, gen, "noise", seeds_tuple, sample_size=bsize
            )
            m_cell = _extract_exact_seed_series(
                indexed, base_cell, gen, "moderate", seeds_tuple, sample_size=bsize
            )
            m_ctrl = _extract_exact_seed_series(
                indexed, ctrl, gen, "moderate", seeds_tuple, sample_size=bsize
            )
            s_cell = _extract_exact_seed_series(
                indexed, base_cell, gen, "strong", seeds_tuple, sample_size=bsize
            )
            s_ctrl = _extract_exact_seed_series(
                indexed, ctrl, gen, "strong", seeds_tuple, sample_size=bsize
            )

            n1, n2, xn = _eval_noise_gates(n_cell, n_ctrl)
            xm = _eval_share_gate(m_cell, m_ctrl, is_lift=True)
            xs = _eval_share_gate(s_cell, s_ctrl, is_lift=False)
            l_strong = _eval_share_gate(s_cell, s_ctrl, is_lift=True)
            h_mod = _eval_share_gate(m_cell, m_ctrl, is_lift=False)
            per_gen[gen] = MappingProxyType({
                "N1": n1,
                "N2": n2,
                "X-N": xn,
                "X-M": xm,
                "X-S": xs,
                "L-strong": l_strong,
                "H-moderate": h_mod,
            })

        exp_gates = MappingProxyType({
            gate: _combine_gate_verdicts([per_gen[g][gate] for g in gens])
            for gate in ("X-M", "X-S", "X-N")
        })
        leg_gates = MappingProxyType({
            "N1": _combine_gate_verdicts([per_gen[g]["N1"] for g in gens]),
            "N2": _combine_gate_verdicts([per_gen[g]["N2"] for g in gens]),
            "L-strong": _combine_gate_verdicts([per_gen[g]["L-strong"] for g in gens]),
            "H-moderate": _combine_gate_verdicts([per_gen[g]["H-moderate"] for g in gens]),
            "Path": VERDICT_NOT_RUN,
            "Bypass": VERDICT_NOT_RUN,
        })
        supported = all(exp_gates[g] == VERDICT_PASS for g in ("X-M", "X-S", "X-N"))
        verdicts[cell] = ExploratoryCellVerdict(
            cell=cell,
            status="exploratory",
            seeds=seeds_tuple,
            exploratory_gates=exp_gates,
            legacy_gates=leg_gates,
            per_generator_gates=MappingProxyType(per_gen),
            exploratory_supported=supported,
            legacy_candidate=False,
            criterion_changed_post_result=True,
            confirmatory=False,
        )
    return verdicts


def fit_key_token(key: lgr.FitKey) -> str:
    """Canonical seedless string token for one registry FitKey (includes B, gen, reg, kind, cfg, edges)."""
    return (
        f"B{key.sample_size}|{key.generator}|{key.regime}|{key.kind}|"
        f"{key.model_cfg}|{key.edge_token}|d{key.draw}|k{key.inner_split}|r{key.repeat}"
    )


HEAD_RULE_TO_MODEL_CFG: Mapping[str, str | None] = MappingProxyType(
    {
        "t1_head_fit": "jnt",
        "rjt_head_fit": "rjt",
        "closed_form_ols": None,
        "closed_form_ridge": None,
    }
)


def executable_head_fit_key(
    an_level: str,
    sample_size: int,
    generator: str,
    regime: str,
) -> lgr.FitKey | None:
    """Map anchor level AN to its executable head FitKey (None for closed-form frz/rfz)."""
    rule = lgr.head_only_control(an_level)
    cfg = HEAD_RULE_TO_MODEL_CFG[rule]
    if cfg is None:
        return None
    return lgr.FitKey(sample_size, generator, regime, "head", cfg, "-", 0, -1, 0)


def endpoint_dependency_fit_keys(
    levels: Mapping[str, str],
    generator: str,
    regime: str,
    *,
    sample_size: int = 109,
    i3_at_b2: bool = lgr.A3_I3_B2,
) -> tuple[lgr.FitKey, ...]:
    """Expand one endpoint's full package dependency FitKeys (own, twin, primary, matched-v1, P11, heads)."""
    keys: dict[lgr.FitKey, None] = {}
    twin_lv = lgr.make_levels(levels, G="zero")
    ctrl_name = lgr.primary_control_for(generator)
    ctrl_lv = lgr.make_levels(G="m") if ctrl_name == "A00" else lgr.make_levels(G="c")
    mv_lv = lgr.matched_v1(levels)
    p11_lv = dict(lgr.P11)
    for lv in (levels, twin_lv, ctrl_lv, mv_lv, p11_lv):
        pair = lgr.cell_fit_keys(
            lv, generator, regime, sample_size=sample_size, i3_at_b2=i3_at_b2
        )
        if pair is not None:
            for fk in (*pair[0], *pair[1]):
                keys.setdefault(fk.base_key(), None)
        head_fk = executable_head_fit_key(lv["AN"], sample_size, generator, regime)
        if head_fk is not None:
            keys.setdefault(head_fk, None)
    return tuple(keys)


def _endpoint_fit_key_tokens(
    levels: Mapping[str, str],
    generator: str,
    regime: str,
    sample_size: int,
) -> set[str]:
    return {
        fit_key_token(fk)
        for fk in endpoint_dependency_fit_keys(
            levels, generator, regime, sample_size=sample_size
        )
    }


def effect_fit_key_support(
    cell_a_canonical: str,
    cell_b_canonical: str,
    generator: str,
    regime: str,
    *,
    sample_sizes: tuple[int, int] = (109, 109),
) -> tuple[str, ...]:
    """Return every seedless registry FitKey token an effect lead's replication test reads."""
    size_a, size_b = sample_sizes
    tokens = _endpoint_fit_key_tokens(_levels_from_canonical(cell_a_canonical), generator, regime, size_a)
    tokens.update(
        _endpoint_fit_key_tokens(_levels_from_canonical(cell_b_canonical), generator, regime, size_b)
    )
    return tuple(sorted(tokens))


def cell_fit_key_support(
    cell_canonical: str,
    generators: Sequence[str],
    *,
    sample_size: int | None = None,
) -> tuple[str, ...]:
    """Return every seedless registry FitKey token a cell lead's replication gate test reads."""
    _, parsed_size = _parse_cell_and_size(cell_canonical)
    if sample_size is None:
        eff_size = parsed_size
    else:
        eff_size = int(sample_size)
        if "@b" in cell_canonical and eff_size != parsed_size:
            raise ValueError(
                f"cell {cell_canonical!r} suffix size {parsed_size} disagrees with sample_size={eff_size}"
            )
    lv = _levels_from_canonical(cell_canonical)
    tokens: set[str] = set()
    for gen in generators:
        for reg in lgr.REGIMES:
            tokens.update(_endpoint_fit_key_tokens(lv, gen, reg, eff_size))
    return tuple(sorted(tokens))


def _safe_cell_fit_key_support(
    cell: str,
    generators: Sequence[str],
    *,
    sample_size: int | None = None,
) -> tuple[str, ...]:
    if not cell.startswith("X."):
        return ()
    return cell_fit_key_support(cell, generators, sample_size=sample_size)


@dataclass(frozen=True)
class LeadSpec:
    """Frozen pre-registered lead specification with scope and seedless fit-key support (A4 4.8.5)."""

    lead_id: str
    kind: str
    family: str
    cell: str
    comparator: str
    generator: str
    regime: str
    response: str
    expected_sign: int
    discovery_estimate: float
    discovery_ci_low: float | None
    discovery_ci_high: float | None
    sample_size_a: int = 109
    sample_size_b: int = 109
    fit_key_support: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if self.kind not in ("cell", "effect"):
            raise ValueError(f"lead kind must be 'cell' or 'effect', got {self.kind!r}")
        if self.expected_sign not in (-1, 1):
            raise ValueError(f"expected_sign must be -1 or 1, got {self.expected_sign!r}")
        if not self.lead_id.strip():
            raise ValueError("lead_id must be non-empty")


def _xn_passes(
    verdicts: Mapping[str, ExploratoryCellVerdict],
    cell: str,
    generator: str,
    *,
    sample_size: int = 109,
) -> bool:
    """Require affirmative X-N pass at endpoint A's exact sample size (never borrow B=109)."""
    key = (
        lgr.canonical_string(_levels_from_canonical(cell), sample_size=sample_size)
        if sample_size != 109 and cell.startswith("X.")
        else (f"{cell}@b{sample_size}" if sample_size != 109 else cell)
    )
    verdict = verdicts.get(key)
    if verdict is None or verdict.seeds != CONFIRM_SEEDS:
        return False
    gen_gates = verdict.per_generator_gates.get(generator)
    return gen_gates is not None and gen_gates.get("X-N") == VERDICT_PASS


def _select_cell_leads(verdicts: Mapping[str, ExploratoryCellVerdict]) -> list[LeadSpec]:
    leads: list[LeadSpec] = []
    for cell, verdict in sorted(verdicts.items()):
        if not verdict.exploratory_supported:
            continue
        gens = tuple(sorted(verdict.per_generator_gates))
        _, bsize = _parse_cell_and_size(cell)
        leads.append(
            LeadSpec(
                lead_id=f"cell:{cell}",
                kind="cell",
                family="cell",
                cell=cell,
                comparator="primary_control",
                generator=",".join(gens),
                regime="all",
                response="exploratory_gates",
                expected_sign=1,
                discovery_estimate=1.0,
                discovery_ci_low=None,
                discovery_ci_high=None,
                sample_size_a=bsize,
                sample_size_b=bsize,
                fit_key_support=_safe_cell_fit_key_support(cell, gens, sample_size=bsize),
            )
        )
    return leads


def _effect_qualifies_as_lead(
    res: EffectResult,
    verdicts: Mapping[str, ExploratoryCellVerdict],
) -> bool:
    """A4 rev 4 4.8.3: strictly positive moderate CI, X-N pass on A, 10/10 ok folds, pairing check."""
    spec = res.spec
    if spec.regime != "moderate":
        return False
    if not _ci_strictly_positive(res.summary):
        return False
    if not _xn_passes(
        verdicts, spec.cell_a_canonical, spec.generator, sample_size=spec.cell_a_sample_size
    ):
        return False
    if (
        res.summary.k != len(CONFIRM_SEEDS)
        or res.n_failed_seeds != 0
        or set(res.seeds_observed) != set(CONFIRM_SEEDS)
    ):
        return False
    if res.pairing_label == EFFECT_PAIRING_SHARED:
        return True
    return res.pairing_label == EFFECT_PAIRING_DIFFERENT and _is_different_heldout_effect(spec)


def _select_frozen_effect_leads(
    verdicts: Mapping[str, ExploratoryCellVerdict],
    effect_results: Sequence[EffectResult],
) -> list[LeadSpec]:
    return [
        LeadSpec(
            lead_id=res.spec.effect_id,
            kind="effect",
            family=res.spec.family,
            cell=res.spec.cell_a_canonical,
            comparator=res.spec.cell_b_canonical,
            generator=res.spec.generator,
            regime=res.spec.regime,
            response=res.spec.response,
            expected_sign=1,
            discovery_estimate=float(res.summary.mean or 0.0),
            discovery_ci_low=res.summary.ci_low,
            discovery_ci_high=res.summary.ci_high,
            sample_size_a=res.spec.cell_a_sample_size,
            sample_size_b=res.spec.cell_b_sample_size,
            fit_key_support=effect_fit_key_support(
                res.spec.cell_a_canonical,
                res.spec.cell_b_canonical,
                res.spec.generator,
                res.spec.regime,
                sample_sizes=(res.spec.cell_a_sample_size, res.spec.cell_b_sample_size),
            ),
        )
        for res in effect_results
        if _effect_qualifies_as_lead(res, verdicts)
    ]


def select_discovery_leads(
    verdicts: Mapping[str, ExploratoryCellVerdict],
    *,
    effect_results: Sequence[EffectResult] = (),
    frozen_effects: Sequence[EffectSpec] | None = None,
    effects_path: Path | None = None,
    expected_effects_sha256: str | None = None,
) -> tuple[LeadSpec, ...]:
    """Select cell and frozen-effect leads on exact CONFIRM_SEEDS 11-20 bound to frozen effects.json."""
    for cell, verdict in verdicts.items():
        if verdict.seeds != CONFIRM_SEEDS:
            raise ValueError(
                f"discovery verdicts for {cell!r} used seeds {verdict.seeds} != CONFIRM_SEEDS"
            )
    if effect_results:
        reg_map = frozen_effects_by_id(
            frozen_effects, effects_path=effects_path, expected_sha256=expected_effects_sha256
        )
        for res in effect_results:
            canonical_spec = reg_map.get(res.spec.effect_id)
            if canonical_spec is None or res.spec != canonical_spec:
                raise LeadListError(
                    f"effect result {res.spec.effect_id!r} does not match frozen effects.json"
                )
    leads = [
        *_select_cell_leads(verdicts),
        *_select_frozen_effect_leads(verdicts, effect_results),
    ]
    return tuple(sorted(leads, key=lambda ld: ld.lead_id))


def verify_lead_list_against_frozen_effects(
    sealed: SealedLeadList,
    *,
    frozen_effects: Sequence[EffectSpec] | None = None,
    effects_path: Path | None = None,
    expected_effects_sha256: str | None = None,
) -> None:
    """Verify every effect lead in a sealed lead list matches its frozen registry EffectSpec."""
    reg_map = frozen_effects_by_id(
        frozen_effects, effects_path=effects_path, expected_sha256=expected_effects_sha256
    )
    eff_list = tuple(reg_map.values())
    if sealed.effects_sha256 != effects_sha256(eff_list):
        raise LeadListError(
            f"sealed lead list effects_sha256 {sealed.effects_sha256!r} != "
            f"frozen registry {effects_sha256(eff_list)!r}"
        )
    for ld in sealed.leads:
        if ld.expected_sign != 1:
            raise LeadListError(
                f"sealed lead {ld.lead_id!r} expected_sign {ld.expected_sign!r} disagrees with frozen A4 sign +1"
            )
        if ld.kind != "effect":
            continue
        spec = reg_map.get(ld.lead_id)
        if spec is None:
            raise LeadListError(f"sealed effect lead {ld.lead_id!r} is not in frozen effects.json")
        if (
            ld.family != spec.family
            or ld.cell != spec.cell_a_canonical
            or ld.comparator != spec.cell_b_canonical
            or ld.generator != spec.generator
            or ld.regime != spec.regime
            or ld.sample_size_a != spec.cell_a_sample_size
            or ld.sample_size_b != spec.cell_b_sample_size
        ):
            raise LeadListError(
                f"sealed effect lead {ld.lead_id!r} endpoints/scope disagree with frozen effects.json"
            )


@dataclass(frozen=True)
class ReplicationInput:
    """Replication-seed paired differences for one frozen effect lead (one delta per unique seed)."""

    lead_id: str
    seeds: tuple[int, ...]
    deltas: Sequence[float]
    expected_sign: int
    diagnostic_status: str | None = None

    def __post_init__(self) -> None:
        if self.expected_sign not in (-1, 1):
            raise ValueError(f"expected_sign must be -1 or 1, got {self.expected_sign!r}")
        if len(set(self.seeds)) != len(self.seeds):
            raise ValueError(f"duplicate seeds in ReplicationInput for {self.lead_id!r}")
        if len(self.deltas) != len(self.seeds):
            raise ValueError(
                f"ReplicationInput for {self.lead_id!r} has {len(self.deltas)} deltas "
                f"for {len(self.seeds)} seeds"
            )


@dataclass(frozen=True)
class HolmLeadResult:
    """One effect lead's one-sided replication t-test and Holm-adjusted decision."""

    lead_id: str
    k: int
    mean_oriented: float | None
    t_stat: float | None
    p_value: float
    p_adjusted: float
    status: str


@dataclass(frozen=True)
class CellReplicationResult:
    """One cell lead's A3 gate-conjunction replication outcome (outside Holm, A4 4.8.7)."""

    lead_id: str
    cell: str
    status: str
    verdict: ExploratoryCellVerdict | None


def _one_sided_t_test(
    deltas: Sequence[float],
    expected_sign: int,
) -> tuple[int, float | None, float | None, float]:
    vals = [float(expected_sign) * float(v) for v in deltas]
    if any(not math.isfinite(v) for v in vals):
        raise ValueError("replication deltas must be finite")
    k = len(vals)
    if k < 2:
        return k, (_exact_mean(vals) if k == 1 else None), None, 1.0
    is_constant = all(v == vals[0] for v in vals)
    mean_v = vals[0] if is_constant else _exact_mean(vals)
    sd_v = 0.0 if is_constant else float(np.std(np.asarray(vals, dtype=np.float64), ddof=1))
    if sd_v == 0.0:
        if mean_v > 0.0:
            return k, mean_v, math.inf, 0.0
        return k, mean_v, (-math.inf if mean_v < 0.0 else 0.0), 1.0
    t_stat = mean_v / (sd_v / math.sqrt(k))
    p_val = float(scipy_stats.t.sf(t_stat, df=k - 1))
    return k, mean_v, t_stat, p_val


def holm_adjust_pvalues(p_values: Sequence[float]) -> tuple[float, ...]:
    """Holm step-down adjusted p-values (monotonic running maximum, clipped to [0, 1])."""
    if not p_values:
        return ()
    m = len(p_values)
    order = sorted(range(m), key=lambda i: p_values[i])
    adjusted = [1.0] * m
    running_max = 0.0
    for rank, idx in enumerate(order):
        scaled = (m - rank) * float(p_values[idx])
        running_max = min(1.0, max(running_max, scaled))
        adjusted[idx] = running_max
    return tuple(adjusted)


def holm_one_sided_test(
    inputs: Sequence[ReplicationInput],
    *,
    alpha: float = HOLM_ALPHA,
    min_folds: int = 2,
) -> tuple[HolmLeadResult, ...]:
    """Holm step-down one-sided test at alpha across frozen effect leads (original sign)."""
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must be in (0, 1), got {alpha!r}")
    if not inputs:
        return ()

    raw_stats: list[tuple[str, int, float | None, float | None, float, str | None]] = []
    for inp in inputs:
        if inp.diagnostic_status is not None:
            raw_stats.append((inp.lead_id, 0, None, None, 1.0, inp.diagnostic_status))
        elif len(inp.deltas) < min_folds:
            raw_stats.append((inp.lead_id, len(inp.deltas), None, None, 1.0, None))
        else:
            raw_stats.append((inp.lead_id, *_one_sided_t_test(inp.deltas, inp.expected_sign), None))

    p_adj_all = holm_adjust_pvalues([row[4] for row in raw_stats])
    out: list[HolmLeadResult] = []
    for (lead_id, k, mean_v, t_stat, p_val, diag_status), p_adj in zip(
        raw_stats, p_adj_all, strict=True
    ):
        replicated = diag_status is None and k >= min_folds and p_adj <= alpha
        status = (
            diag_status
            if diag_status is not None
            else ("replicated" if replicated else "not_replicated")
        )
        out.append(
            HolmLeadResult(
                lead_id=lead_id,
                k=k,
                mean_oriented=mean_v,
                t_stat=t_stat,
                p_value=p_val,
                p_adjusted=p_adj,
                status=status,
            )
        )
    return tuple(out)


def _check_outside_repo(path: Path) -> None:
    resolved = path.resolve()
    try:
        resolved.relative_to(_REPO_ROOT)
    except ValueError:
        return
    raise LeadListError(f"refusing to write lead-list artifact inside git worktree: {resolved}")


def _is_hex64(value: str) -> bool:
    return len(value) == 64 and all(ch in _HEX64_CHARS for ch in value)


def _canonical_json_bytes(obj: object) -> bytes:
    return (json.dumps(obj, sort_keys=True, separators=(",", ":")) + "\n").encode("utf-8")


@dataclass(frozen=True)
class SealedLeadList:
    """Content-addressed sealed leads.json artifact bound to effects.json and discovery bundles."""

    artifact_dir: Path
    content_path: Path
    manifest_path: Path
    lead_list_sha256: str
    effects_sha256: str
    discovery_bundle_digests: Mapping[str, str]
    discovery_seeds: tuple[int, ...]
    replication_seeds: tuple[int, ...]
    leads: tuple[LeadSpec, ...]


REQUIRED_DISCOVERY_PACKAGES: tuple[str, ...] = ("PkgH", "PkgJ")


def _validate_bundle_digests(digests: Mapping[str, str]) -> dict[str, str]:
    if not digests:
        raise LeadListError("discovery_bundle_digests must be non-empty")
    out: dict[str, str] = {}
    for name, sha in sorted(digests.items()):
        if not name.strip() or not _is_hex64(str(sha)):
            raise LeadListError(f"invalid discovery bundle digest for {name!r}: {sha!r}")
        out[str(name)] = str(sha)
    missing = [pkg for pkg in REQUIRED_DISCOVERY_PACKAGES if pkg not in out]
    if missing:
        raise LeadListError(
            f"discovery_bundle_digests must include both PkgH and PkgJ; missing {missing}"
        )
    return out


def seal_lead_list(
    artifact_dir: Path,
    leads: Sequence[LeadSpec],
    *,
    effects_sha256: str,
    discovery_bundle_digests: Mapping[str, str],
    seed_blocks: tuple[Sequence[int], Sequence[int]] = (CONFIRM_SEEDS, REPLICATION_SEEDS),
) -> SealedLeadList:
    """Write a content-addressed sealed leads artifact atomically, refusing overwrite."""
    if not _is_hex64(effects_sha256):
        raise LeadListError(f"effects_sha256 must be 64-char hex, got {effects_sha256!r}")
    bundles = _validate_bundle_digests(discovery_bundle_digests)

    discovery_seeds, replication_seeds = seed_blocks
    disc_tuple = tuple(int(s) for s in discovery_seeds)
    rep_tuple = tuple(int(s) for s in replication_seeds)
    if disc_tuple != CONFIRM_SEEDS:
        raise LeadListError(f"discovery_seeds must be CONFIRM_SEEDS 11..20, got {disc_tuple}")
    if rep_tuple not in _ALLOWED_REPLICATION_BLOCKS:
        raise LeadListError(
            f"replication_seeds must be 21..30 or 31..40, got {rep_tuple}"
        )

    out_dir = Path(artifact_dir)
    _check_outside_repo(out_dir)
    if out_dir.exists():
        raise LeadListError(f"refusing to overwrite existing sealed lead list: {out_dir}")

    sorted_leads = tuple(sorted(leads, key=lambda ld: ld.lead_id))
    lead_ids = [ld.lead_id for ld in sorted_leads]
    if len(set(lead_ids)) != len(lead_ids):
        raise LeadListError("duplicate lead_id in lead list")

    payload = {
        "schema_version": LEAD_LIST_SCHEMA_VERSION,
        "effects_sha256": effects_sha256,
        "discovery_bundle_digests": bundles,
        "discovery_seeds": list(disc_tuple),
        "replication_seeds": list(rep_tuple),
        "leads": [asdict(ld) for ld in sorted_leads],
    }
    payload_bytes = _canonical_json_bytes(payload)
    digest = hashlib.sha256(payload_bytes).hexdigest()
    filename = f"leads.{digest}.json"
    manifest = {
        "schema_version": LEAD_LIST_SCHEMA_VERSION,
        "lead_list_filename": filename,
        "lead_list_sha256": digest,
        "effects_sha256": effects_sha256,
        "discovery_bundle_digests": bundles,
        "discovery_seeds": list(disc_tuple),
        "replication_seeds": list(rep_tuple),
        "n_leads": len(sorted_leads),
    }
    manifest_bytes = _canonical_json_bytes(manifest)

    out_dir.parent.mkdir(parents=True, exist_ok=True)
    stage_dir = out_dir.parent / f".stage.{out_dir.name}.{digest[:12]}"
    if stage_dir.exists():
        shutil.rmtree(stage_dir)
    stage_dir.mkdir(parents=True, exist_ok=False)
    (stage_dir / filename).write_bytes(payload_bytes)
    (stage_dir / "lead_list_manifest.json").write_bytes(manifest_bytes)
    stage_dir.rename(out_dir)
    return SealedLeadList(
        artifact_dir=out_dir,
        content_path=out_dir / filename,
        manifest_path=out_dir / "lead_list_manifest.json",
        lead_list_sha256=digest,
        effects_sha256=effects_sha256,
        discovery_bundle_digests=MappingProxyType(bundles),
        discovery_seeds=disc_tuple,
        replication_seeds=rep_tuple,
        leads=sorted_leads,
    )


def _parse_lead_spec(raw: Mapping[str, object]) -> LeadSpec:
    try:
        return LeadSpec(
            lead_id=str(raw["lead_id"]),
            kind=str(raw["kind"]),
            family=str(raw["family"]),
            cell=str(raw["cell"]),
            comparator=str(raw["comparator"]),
            generator=str(raw["generator"]),
            regime=str(raw["regime"]),
            response=str(raw["response"]),
            expected_sign=int(cast(int, raw["expected_sign"])),
            discovery_estimate=float(cast(float, raw["discovery_estimate"])),
            discovery_ci_low=(
                None if raw["discovery_ci_low"] is None else float(cast(float, raw["discovery_ci_low"]))
            ),
            discovery_ci_high=(
                None if raw["discovery_ci_high"] is None else float(cast(float, raw["discovery_ci_high"]))
            ),
            sample_size_a=int(cast(int, raw.get("sample_size_a", 109))),
            sample_size_b=int(cast(int, raw.get("sample_size_b", 109))),
            fit_key_support=tuple(str(k) for k in cast(Sequence[str], raw.get("fit_key_support", ()))),
        )
    except (KeyError, TypeError, ValueError) as exc:
        raise LeadListError(f"malformed lead entry in sealed lead list: {exc}") from exc


def _read_verified_manifest(
    bdir: Path,
    expected_sha256: str,
) -> tuple[Path, dict[str, object], str, str]:
    if not _is_hex64(expected_sha256):
        raise LeadListError(f"expected_sha256 must be 64-char hex, got {expected_sha256!r}")
    mpath = bdir / "lead_list_manifest.json"
    if not mpath.is_file():
        raise LeadListError(f"missing sealed lead-list manifest: {mpath}")
    try:
        manifest = cast(dict[str, object], json.loads(mpath.read_text(encoding="utf-8")))
    except (OSError, json.JSONDecodeError) as exc:
        raise LeadListError(f"unreadable lead-list manifest {mpath}: {exc}") from exc

    digest = str(manifest.get("lead_list_sha256", ""))
    filename = str(manifest.get("lead_list_filename", ""))
    if not _is_hex64(digest) or digest != expected_sha256:
        raise LeadListError(
            f"sealed lead-list digest {digest!r} != committed expected_sha256 {expected_sha256!r}"
        )
    if filename != f"leads.{digest}.json":
        raise LeadListError(f"content filename {filename!r} does not match digest {digest!r}")
    return mpath, manifest, digest, filename


def load_and_verify_lead_list(
    artifact_dir: Path,
    *,
    expected_sha256: str,
    expected_effects_sha256: str | None = None,
    expected_discovery_bundle_digests: Mapping[str, str] | None = None,
) -> SealedLeadList:
    """Authenticate a sealed lead-list artifact against an independently committed SHA-256."""
    bdir = Path(artifact_dir)
    mpath, manifest, digest, filename = _read_verified_manifest(bdir, expected_sha256)
    cpath = bdir / filename
    if not cpath.is_file():
        raise LeadListError(f"missing content-addressed lead list file: {cpath}")
    content_bytes = cpath.read_bytes()
    actual_digest = hashlib.sha256(content_bytes).hexdigest()
    if actual_digest != digest:
        raise LeadListError(
            f"lead list modified after sealing: actual SHA-256 {actual_digest!r} != {digest!r}"
        )

    payload = cast(dict[str, object], json.loads(content_bytes.decode("utf-8")))
    raw_leads = cast(Sequence[Mapping[str, object]], payload.get("leads", ()))
    leads = tuple(_parse_lead_spec(entry) for entry in raw_leads)
    if len(leads) != int(cast(int, manifest.get("n_leads", -1))):
        raise LeadListError("lead count disagrees with manifest n_leads")
    if len({ld.lead_id for ld in leads}) != len(leads):
        raise LeadListError("duplicate lead_id in sealed lead list")

    disc = tuple(int(s) for s in cast(Sequence[int], payload.get("discovery_seeds", ())))
    rep = tuple(int(s) for s in cast(Sequence[int], payload.get("replication_seeds", ())))
    if disc != CONFIRM_SEEDS or rep not in _ALLOWED_REPLICATION_BLOCKS:
        raise LeadListError(f"invalid seed blocks in sealed lead list: disc={disc}, rep={rep}")
    eff_sha = str(payload.get("effects_sha256", ""))
    if not _is_hex64(eff_sha) or eff_sha != str(manifest.get("effects_sha256", "")):
        raise LeadListError("effects_sha256 disagrees between manifest and payload")
    if expected_effects_sha256 is not None and eff_sha != expected_effects_sha256:
        raise LeadListError(
            f"effects_sha256 {eff_sha!r} != committed expected_effects_sha256 {expected_effects_sha256!r}"
        )
    bundles = _validate_bundle_digests(
        cast(Mapping[str, str], payload.get("discovery_bundle_digests", {}))
    )
    if bundles != manifest.get("discovery_bundle_digests"):
        raise LeadListError("discovery_bundle_digests disagree between manifest and payload")
    if expected_discovery_bundle_digests is not None and bundles != dict(
        expected_discovery_bundle_digests
    ):
        raise LeadListError("discovery_bundle_digests disagree with committed publication digests")
    return SealedLeadList(
        artifact_dir=bdir,
        content_path=cpath,
        manifest_path=mpath,
        lead_list_sha256=digest,
        effects_sha256=eff_sha,
        discovery_bundle_digests=MappingProxyType(bundles),
        discovery_seeds=disc,
        replication_seeds=rep,
        leads=leads,
    )


@dataclass(frozen=True)
class ReplicationApproval:
    """Committed user approval, lead-list digest, and both verified discovery bundle digests (A4 4.8.6)."""

    approved: bool
    approval_digest: str
    lead_list_sha256: str
    lead_list_dir: Path
    verified_discovery_bundle_digests: Mapping[str, str]
    expected_effects_sha256: str | None = None


ALL_REPLICATION_SEEDS: tuple[int, ...] = (*REPLICATION_SEEDS, *FLEET_REPLICATION_SEEDS)


def allowed_replication_fit_keys(sealed: SealedLeadList) -> frozenset[str]:
    """Union of seedless registry FitKey tokens across every listed lead's fit_key_support."""
    out: set[str] = set()
    for lead in sealed.leads:
        out.update(lead.fit_key_support)
    return frozenset(out)


@dataclass(frozen=True)
class DispatchRequest:
    """Work-unit attributes checked by the A4 rev 3 4.8.6 replication dispatch gate."""

    seed: int
    cell: str
    generator: str
    regime: str = ""
    registry_fit_key: lgr.FitKey | str | None = None
    canonical_cell: str = ""
    sample_size: int = 109
    unit_kind: str = ""


class _WorkUnitLike(Protocol):
    seed: int
    cell: str
    generator: str


def _request_fit_key_candidates(request: DispatchRequest) -> set[str]:
    if request.registry_fit_key is not None:
        tok = (
            fit_key_token(request.registry_fit_key)
            if isinstance(request.registry_fit_key, lgr.FitKey)
            else str(request.registry_fit_key)
        )
        return {tok}
    if not request.regime:
        return set()
    if request.unit_kind == "head" and request.cell in ("head_only", "jnt", "rjt"):
        cfgs = ("jnt", "rjt") if request.cell == "head_only" else (request.cell,)
        return {
            fit_key_token(
                lgr.FitKey(request.sample_size, request.generator, request.regime, "head", cfg, "-", 0, -1, 0)
            )
            for cfg in cfgs
        }
    target = request.canonical_cell or request.cell
    pair = (
        lgr.cell_fit_keys(
            _levels_from_canonical(target),
            request.generator,
            request.regime,
            sample_size=request.sample_size,
        )
        if target.startswith("X.")
        else None
    )
    return set() if pair is None else {fit_key_token(fk) for fk in (*pair[0], *pair[1])}


def check_replication_dispatch(
    request: DispatchRequest,
    *,
    approval: ReplicationApproval | None,
    replication_seeds: Sequence[int] = ALL_REPLICATION_SEEDS,
) -> SealedLeadList | None:
    """Enforce A4 rev 3 4.8.6 dispatch gate: approval, both discovery digests, and fit-key support."""
    seed = int(request.seed)
    if seed not in set(replication_seeds):
        return None
    if approval is None or not approval.approved:
        raise LeadListError(
            f"refusing replication dispatch at seed={seed}: user approval is not recorded"
        )
    if not _is_hex64(approval.approval_digest):
        raise LeadListError(f"invalid approval_digest: {approval.approval_digest!r}")
    verified_bundles = _validate_bundle_digests(approval.verified_discovery_bundle_digests)
    sealed = load_and_verify_lead_list(
        approval.lead_list_dir,
        expected_sha256=approval.lead_list_sha256,
        expected_effects_sha256=approval.expected_effects_sha256,
        expected_discovery_bundle_digests=verified_bundles,
    )
    if seed not in set(sealed.replication_seeds):
        raise LeadListError(f"seed {seed} is not in sealed replication_seeds {sealed.replication_seeds}")
    allowed_fks = allowed_replication_fit_keys(sealed)
    candidates = _request_fit_key_candidates(request)
    if not candidates or not (candidates & allowed_fks):
        raise LeadListError(
            f"refusing replication dispatch for unit cell={request.cell!r} "
            f"gen={request.generator!r} reg={request.regime!r} B={request.sample_size}: "
            "not in frozen leads' fit-key support"
        )
    return sealed


def verify_work_unit_for_replication(
    unit: _WorkUnitLike,
    *,
    approval: ReplicationApproval | None,
    replication_seeds: Sequence[int] = ALL_REPLICATION_SEEDS,
) -> SealedLeadList | None:
    """Duck-typed replication dispatch guard for lg_experiment.WorkUnit execution boundaries."""
    req = DispatchRequest(
        seed=int(unit.seed),
        cell=str(unit.cell),
        generator=str(unit.generator),
        regime=str(getattr(unit, "regime", "")),
        registry_fit_key=cast(
            lgr.FitKey | str | None, getattr(unit, "registry_fit_key", None)
        ),
        canonical_cell=str(getattr(unit, "canonical_cell", "")),
        sample_size=int(getattr(unit, "n_train", 109)),
        unit_kind=str(getattr(unit, "kind", "")),
    )
    return check_replication_dispatch(req, approval=approval, replication_seeds=replication_seeds)


def check_fleet_confirmation_dispatch(seed: int) -> None:
    """Enforce A4 rev 3 4.8.8: fleet confirmation runs only on fresh seeds 31-40 (refuses 21-30)."""
    s = int(seed)
    if s in set(REPLICATION_SEEDS) or s not in set(FLEET_REPLICATION_SEEDS):
        raise LeadListError(
            f"refusing fleet confirmation dispatch at seed={s}: "
            f"fleet confirmation requires fresh seeds {FLEET_REPLICATION_SEEDS}"
        )


def verify_fleet_confirmation_unit(unit: _WorkUnitLike) -> None:
    """Duck-typed fleet confirmation seed guard for A4 rev 3 4.8.8."""
    check_fleet_confirmation_dispatch(int(unit.seed))


@dataclass(frozen=True)
class JointCriterionSpec:
    """Frozen A4 rev 5 4.8.2 conjunction criterion (topk_supported / gatv2_supported)."""

    criterion_id: str
    family: str
    arch: str
    generator: str
    variant: str
    sub_key: str
    pair_effect_ids: tuple[str, str]
    changed_settings: tuple[str, ...] = ()
    scorer_specific: bool = True


@dataclass(frozen=True)
class JointCriterionDecision:
    """Discovery or Holm-replication decision for one frozen A4 rev 5 conjunction."""

    spec: JointCriterionSpec
    stage: str
    supported: bool
    satisfied_effect_ids: tuple[str, ...]
    missing_effect_ids: tuple[str, ...]


def _topk_joint_criteria_for_gen(gen: str) -> list[JointCriterionSpec]:
    if gen not in lgr.SCREENED_LIKE:
        return []
    return [
        JointCriterionSpec(
            criterion_id=f"topk_supported:{arch_name}:{gen}:{k_val}",
            family="topk",
            arch=arch_name,
            generator=gen,
            variant=k_val,
            sub_key="",
            pair_effect_ids=(
                f"PkgJ:topk:{arch_name}.{k_val}_vs_r{k_val}:{gen}:moderate",
                f"PkgJ:topk:{arch_name}.{k_val}_vs_none:{gen}:moderate",
            ),
        )
        for arch_name in PACKAGE_J_ARCHS
        for k_val in ("k2", "k3")
    ]


def _gatv2_joint_criteria_for_gen(gen: str) -> list[JointCriterionSpec]:
    out: list[JointCriterionSpec] = []
    ea_vals = lgr.FACTORS["EA"] if gen in lgr.SCREENED_LIKE else ("e0",)
    for g_val in ("c", "t"):
        seen: set[str] = set()
        for n_val in lgr.FACTORS["N"]:
            for ab_val in lgr.FACTORS["AB"]:
                for ea_val in ea_vals:
                    lv = lgr.canonicalize(
                        lgr.make_levels(
                            E="l6", R="lin", G=g_val, N=n_val, AB=ab_val, SC="gv2", EA=ea_val
                        )
                    )
                    can = lgr.canonical_string(lv)
                    if can in seen:
                        continue
                    seen.add(can)
                    mean_lv = lgr.canonicalize(lgr.make_levels(lv, SC="mean"))
                    changed = tuple(k for k in lgr.FACTOR_ORDER if lv[k] != mean_lv[k])
                    is_scorer_only = changed == ("SC",)
                    sub_key = f"{lv['N']}.{lv['AB']}.{lv['EA']}"
                    stem = f"A11.G={lv['G']}.{sub_key}"
                    cid = (
                        f"gatv2_supported:A11:{gen}:{lv['G']}:{sub_key}"
                        if is_scorer_only
                        else f"gatv2_joint({'+'.join(changed)}):A11:{gen}:{lv['G']}:{sub_key}"
                    )
                    out.append(
                        JointCriterionSpec(
                            criterion_id=cid,
                            family="gatv2" if is_scorer_only else "gatv2_joint",
                            arch="A11",
                            generator=gen,
                            variant=lv["G"],
                            sub_key=sub_key,
                            pair_effect_ids=(
                                f"PkgJ:gatv2:{stem}.gv2_vs_mean:{gen}:moderate",
                                f"PkgJ:gatv2:{stem}.gv2_vs_none:{gen}:moderate",
                            ),
                            changed_settings=changed,
                            scorer_specific=is_scorer_only,
                        )
                    )
    return out


def build_a4_joint_criteria(
    *,
    generators: Sequence[str] = lgr.A3_GENERATORS,
) -> tuple[JointCriterionSpec, ...]:
    """Enumerate every frozen topk_supported and gatv2_supported conjunction (A4 rev 5 4.8.2)."""
    out: list[JointCriterionSpec] = []
    for gen in generators:
        if gen not in lgr.A3_GENERATORS:
            raise ValueError(f"unknown generator: {gen!r}")
        out.extend(_topk_joint_criteria_for_gen(gen))
        out.extend(_gatv2_joint_criteria_for_gen(gen))
    return tuple(out)


def _eval_joint_specs(
    specs: Sequence[JointCriterionSpec],
    stage: str,
    active_ids: frozenset[str],
) -> tuple[JointCriterionDecision, ...]:
    decisions: list[JointCriterionDecision] = []
    for spec in specs:
        sat = tuple(eid for eid in spec.pair_effect_ids if eid in active_ids)
        miss = tuple(eid for eid in spec.pair_effect_ids if eid not in active_ids)
        decisions.append(JointCriterionDecision(spec, stage, len(miss) == 0, sat, miss))
    return tuple(decisions)


def evaluate_joint_criteria_discovery(
    leads: Sequence[LeadSpec] | SealedLeadList,
    *,
    criteria: Sequence[JointCriterionSpec] | None = None,
) -> tuple[JointCriterionDecision, ...]:
    """Evaluate frozen A4 rev 5 conjunctions on discovery leads (both pairs must be leads)."""
    lead_seq = leads.leads if isinstance(leads, SealedLeadList) else leads
    active = frozenset(ld.lead_id for ld in lead_seq if ld.kind == "effect")
    specs = build_a4_joint_criteria() if criteria is None else tuple(criteria)
    return _eval_joint_specs(specs, "discovery", active)


def evaluate_joint_criteria_replication(
    effect_results: Sequence[HolmLeadResult],
    *,
    criteria: Sequence[JointCriterionSpec] | None = None,
) -> tuple[JointCriterionDecision, ...]:
    """Evaluate frozen A4 rev 5 conjunctions on Holm replication (both pairs must replicate)."""
    active = frozenset(r.lead_id for r in effect_results if r.status == "replicated")
    specs = build_a4_joint_criteria() if criteria is None else tuple(criteria)
    return _eval_joint_specs(specs, "replication", active)


def _active_effect_ids(
    source: Sequence[LeadSpec] | SealedLeadList | ReplicationReport,
) -> frozenset[str]:
    if isinstance(source, ReplicationReport):
        return frozenset(r.lead_id for r in source.effect_results if r.status == "replicated")
    lead_seq = source.leads if isinstance(source, SealedLeadList) else source
    return frozenset(ld.lead_id for ld in lead_seq if ld.kind == "effect")


def topk_supported(
    source: Sequence[LeadSpec] | SealedLeadList | ReplicationReport,
    arch: str,
    generator: str,
    k: str,
) -> bool:
    """True iff BOTH k-vs-rk AND k-vs-none are leads (discovery) or Holm-replicated (replication)."""
    if arch not in PACKAGE_J_ARCHS:
        raise ValueError(f"unknown Package J arch: {arch!r}")
    if generator not in lgr.A3_GENERATORS:
        raise ValueError(f"unknown generator: {generator!r}")
    if k not in ("k2", "k3"):
        raise ValueError(f"k must be 'k2' or 'k3', got {k!r}")
    if generator not in lgr.SCREENED_LIKE:
        return False
    active = _active_effect_ids(source)
    return (
        f"PkgJ:topk:{arch}.{k}_vs_r{k}:{generator}:moderate" in active
        and f"PkgJ:topk:{arch}.{k}_vs_none:{generator}:moderate" in active
    )


def gatv2_supported(
    source: Sequence[LeadSpec] | SealedLeadList | ReplicationReport,
    arch: str,
    generator: str,
    g_level: str,
    *,
    sub_key: str | None = None,
) -> bool:
    """True iff BOTH gv2-vs-mean AND gv2-vs-none hold for one scorer-specific (effective a0/e0) pair."""
    if arch not in PACKAGE_J_ARCHS:
        raise ValueError(f"unknown Package J arch: {arch!r}")
    if generator not in lgr.A3_GENERATORS:
        raise ValueError(f"unknown generator: {generator!r}")
    if g_level not in lgr.FACTORS["G"]:
        raise ValueError(f"unknown G level: {g_level!r}")
    active = _active_effect_ids(source)
    for spec in build_a4_joint_criteria(generators=(generator,)):
        if (
            spec.family != "gatv2"
            or not spec.scorer_specific
            or spec.arch != arch
            or spec.variant != g_level
        ):
            continue
        if sub_key is not None and spec.sub_key != sub_key:
            continue
        if all(eid in active for eid in spec.pair_effect_ids):
            return True
    return False


@dataclass(frozen=True)
class ReplicationReport:
    """Replication report keeping effect leads (Holm) and cell leads (A3 gates) strictly apart."""

    lead_list_sha256: str
    alpha: float
    n_dispatched_fit_keys: int
    n_effect_leads: int
    n_effects_replicated: int
    n_effects_not_replicated: int
    effect_results: tuple[HolmLeadResult, ...]
    n_cell_leads: int
    n_cells_replicated: int
    n_cells_not_replicated: int
    cell_results: tuple[CellReplicationResult, ...]
    joint_criteria: tuple[JointCriterionDecision, ...] = ()


def _is_different_heldout_lead(lead: LeadSpec) -> bool:
    return (
        lead.family == "size"
        and lead.generator == "known1hop"
        and lead.sample_size_a != lead.sample_size_b
    )


def _reconstruct_effect_from_outcomes(
    lead: LeadSpec,
    rep_seeds: tuple[int, ...],
    indexed_out: Mapping[tuple[str, str, str, int], dict[int, SeedOutcome]],
) -> ReplicationInput:
    cell_a, _ = _parse_cell_and_size(lead.cell, default_size=lead.sample_size_a)
    cell_b, _ = _parse_cell_and_size(lead.comparator, default_size=lead.sample_size_b)
    rows_a = indexed_out.get((cell_a, lead.generator, lead.regime, lead.sample_size_a), {})
    rows_b = indexed_out.get((cell_b, lead.generator, lead.regime, lead.sample_size_b), {})
    deltas: list[float] = []
    valid_seeds: list[int] = []
    same_size = lead.sample_size_a == lead.sample_size_b
    diff_heldout = _is_different_heldout_lead(lead)
    for s in rep_seeds:
        ra, rb = rows_a.get(s), rows_b.get(s)
        if ra is None or rb is None:
            continue
        _validate_pair_record(ra, s, lead.generator, lead.regime, lead.sample_size_a)
        _validate_pair_record(rb, s, lead.generator, lead.regime, lead.sample_size_b)
        if not diff_heldout:
            mismatch = _pair_mismatch_status(ra, rb, same_size=same_size)
            if mismatch is not None:
                return ReplicationInput(
                    lead.lead_id, (), (), lead.expected_sign, diagnostic_status=mismatch
                )
        if ra.status != STATUS_OK or rb.status != STATUS_OK:
            continue
        va, vb = _metric_value(ra, "mse"), _metric_value(rb, "mse")
        if va is not None and vb is not None:
            deltas.append(vb - va)
            valid_seeds.append(s)
    return ReplicationInput(lead.lead_id, tuple(valid_seeds), deltas, lead.expected_sign)


def _build_effect_replication_inputs(
    effect_leads: Sequence[LeadSpec],
    rep_seeds: tuple[int, ...],
    effect_outcomes: Sequence[SeedOutcome] | None,
) -> list[ReplicationInput]:
    indexed_out = (
        None
        if effect_outcomes is None
        else _index_outcomes_by_size(effect_outcomes, require_explicit_draw_count=True)
    )
    return [
        _reconstruct_effect_from_outcomes(lead, rep_seeds, indexed_out)
        if indexed_out is not None
        else ReplicationInput(lead.lead_id, (), (), lead.expected_sign)
        for lead in effect_leads
    ]


def _evaluate_cell_lead_replications(
    cell_leads: Sequence[LeadSpec],
    rep_seeds: tuple[int, ...],
    cell_outcomes: Sequence[SeedOutcome] | None,
    control_for_generator: Mapping[str, str] | None,
) -> tuple[CellReplicationResult, ...]:
    if not cell_leads:
        return ()
    if cell_outcomes is None:
        return tuple(
            CellReplicationResult(ld.lead_id, ld.cell, "gates_not_replicated", None)
            for ld in cell_leads
        )
    rep_set = set(rep_seeds)
    foreign_seeds = sorted({r.seed for r in cell_outcomes if r.seed not in rep_set})
    if foreign_seeds:
        raise ValueError(
            f"cell replication outcomes contain out-of-block seeds {foreign_seeds} "
            f"outside sealed replication_seeds {rep_seeds}"
        )
    results: list[CellReplicationResult] = []
    for ld in cell_leads:
        gens = tuple(g.strip() for g in ld.generator.split(",") if g.strip())
        cell_key = (
            ld.cell
            if ("@b" in ld.cell or ld.sample_size_a == 109)
            else f"{ld.cell}@b{ld.sample_size_a}"
        )
        try:
            verdict = evaluate_exploratory_verdicts(
                cell_outcomes,
                cell_generators={cell_key: gens},
                control_for_generator=control_for_generator,
                expected_seeds=rep_seeds,
                require_explicit_draw_count=True,
            )[cell_key]
        except ValueError:
            # Missing fold on 21-30 counts as gates_not_replicated (A4 rev 3 4.8.7).
            results.append(CellReplicationResult(ld.lead_id, ld.cell, "gates_not_replicated", None))
            continue
        results.append(
            CellReplicationResult(
                lead_id=ld.lead_id,
                cell=ld.cell,
                status="gates_replicated" if verdict.exploratory_supported else "gates_not_replicated",
                verdict=verdict,
            )
        )
    return tuple(results)


@dataclass(frozen=True)
class ReplicationEvidence:
    """Replication-block endpoint outcomes for frozen effect leads and cell leads (no raw delta overrides)."""

    effect_outcomes: Sequence[SeedOutcome] | None = None
    cell_outcomes: Sequence[SeedOutcome] | None = None
    control_for_generator: Mapping[str, str] | None = None


def evaluate_replication(
    lead_list_dir: Path,
    *,
    expected_sha256: str,
    evidence: ReplicationEvidence,
    alpha: float = HOLM_ALPHA,
) -> ReplicationReport:
    """Authenticate sealed lead list, test effect leads via Holm .05 (10/10 folds) and cell leads via A3 gates."""
    sealed = load_and_verify_lead_list(lead_list_dir, expected_sha256=expected_sha256)
    effect_leads = tuple(ld for ld in sealed.leads if ld.kind == "effect")
    cell_leads = tuple(ld for ld in sealed.leads if ld.kind == "cell")

    eff_inputs = _build_effect_replication_inputs(
        effect_leads,
        sealed.replication_seeds,
        evidence.effect_outcomes,
    )
    # Require all 10 replication folds ok on effect leads; incomplete effects stay in Holm with p=1.0.
    effect_results = holm_one_sided_test(
        eff_inputs, alpha=alpha, min_folds=len(sealed.replication_seeds)
    )
    cell_results = _evaluate_cell_lead_replications(
        cell_leads,
        sealed.replication_seeds,
        evidence.cell_outcomes,
        evidence.control_for_generator,
    )
    n_eff_rep = sum(1 for r in effect_results if r.status == "replicated")
    n_cell_rep = sum(1 for r in cell_results if r.status == "gates_replicated")
    return ReplicationReport(
        lead_list_sha256=sealed.lead_list_sha256,
        alpha=alpha,
        n_dispatched_fit_keys=len(allowed_replication_fit_keys(sealed)),
        n_effect_leads=len(effect_results),
        n_effects_replicated=n_eff_rep,
        n_effects_not_replicated=len(effect_results) - n_eff_rep,
        effect_results=effect_results,
        n_cell_leads=len(cell_results),
        n_cells_replicated=n_cell_rep,
        n_cells_not_replicated=len(cell_results) - n_cell_rep,
        cell_results=cell_results,
        joint_criteria=evaluate_joint_criteria_replication(effect_results),
    )
