"""Phase 6b Task 6b.1.1/6b.1.2: evaluation metrics for the ST-GNN's own forecasts (A-14).

6b.1.1 (primary metric). The MASE scorer: PR-15.1's matched-horizon random-walk
denominator, computed in-sample per fold; MASE reported as both the mean and the
median across folds (A-14: "median-of-folds reported alongside mean", never a
single pooled ratio); a separate ratio against a reference benchmark (e.g.
Atkeson-Ohanian); and A-14's seed-aggregation rule -- the ensemble-mean forecast
is the primary, "honest deployment" object (average the seeds' predictions
first, then score once), with per-seed dispersion reported alongside as a
diagnostic, never the other way around.

6b.1.2 (secondary metrics). RMSE and MAE on the target scale; directional
accuracy on inflation acceleration (never the degenerate YoY-level sign, which
scores ~97% on U.S. data and carries no information), reusing
``abacus_core.benchmarks.harness``'s own tested A-14 implementation rather than
a second copy of the same rule; auxiliary R^2, generic over any
``(y_true, y_pred)`` pair since the forecast-all arm's real auxiliary targets
are not yet defined (D-063: "a team decision required before any 6a
forecast-all run"). Rank IC is explicitly out of V1 scope (deferred to V2 per
the task's own title); ``rank_ic`` raises rather than silently returning a
number nothing here has validated.

WHY THIS IS A SEPARATE MODULE FROM ``benchmarks.harness``
    ``harness`` is specific to the fixed six-benchmark panel's adapter shape
    (one frame per named benchmark, scored and compared as a panel). This
    module is generic over "a model's own frame, plus its per-seed variants",
    which the six fixed benchmarks never have (each benchmark fits once, at a
    single seed) but every ST-GNN arm does (five OOS seeds, A-14).

WHY THIS IS BUILT AHEAD OF ANY REAL FIT
    The real per-seed ST-GNN OOS predictions do not exist yet -- Task 6a.EXE
    has not run. This module is built and tested against synthetic and mock
    predictions now, the same way Tasks 2.2.4 and 4.2.2 built their own
    harnesses well ahead of any real component existing to drive them.
"""
from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .benchmarks.harness import _directional_hits
from .experiment_contracts import last_label_eligible_origin
from .timing import FoldWindow

__all__ = (
    "mase_denominator", "MaseResult", "mase_score", "ratio_vs_reference",
    "rmse", "mae", "directional_accuracy", "r_squared", "n_eff",
    "ensemble_mean_forecast", "SeedDispersion", "score_with_seed_dispersion",
    "rank_ic",
)


def mase_denominator(
    frame: pd.DataFrame, fold: FoldWindow, horizon: int, *, forecast_column: str = "forecast",
) -> float:
    """PR-15.1's MASE denominator (Task 6b.1.1): the matched-horizon random walk's
    mean absolute error on this fold's own training window.

    ``frame`` must carry ``origin``, ``target_value``, ``target_known_at`` and
    ``forecast_column`` (the matched-horizon random walk's own forecast -- never
    another model's). Restricted to training origins at or before
    ``last_label_eligible_origin`` whose label was already published by the
    fold's own test start, mirroring the notebook's own ``mase_denominator_rw``
    (Task 5.1.4) as a reusable, independently tested scorer: the fold positions
    and that bound already apply the purge, so this does not purge a second time.
    """
    origins = pd.DatetimeIndex(frame["origin"])
    grid = pd.DatetimeIndex(fold.month_ends)
    train_origins = grid[list(fold.train_positions)]
    bound = last_label_eligible_origin(fold, horizon)

    target = frame["target_value"].to_numpy(dtype=float)
    forecast = frame[forecast_column].to_numpy(dtype=float)

    eligible = (
        origins.isin(train_origins)
        & (origins <= bound)
        & np.isfinite(target)
        & np.isfinite(forecast)
        & (pd.to_datetime(frame["target_known_at"]) <= fold.test_start).to_numpy()
    )

    errors = np.abs(target[eligible] - forecast[eligible])
    if len(errors) == 0:
        raise ValueError(f"no eligible matched-RW training errors: fold {fold.fold_id}, h={horizon}")
    scale = float(errors.mean())
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError(f"invalid MASE scale: fold {fold.fold_id}, h={horizon}")
    return scale


@dataclass(frozen=True)
class MaseResult:
    """One model's MASE at one horizon: both aggregates A-14 asks for, never a single pooled ratio."""

    mean: float
    median: float
    per_fold: "pd.Series[float]"


def mase_score(
    frame: pd.DataFrame, denominators: Mapping[int, float], *, forecast_column: str = "forecast",
) -> MaseResult:
    """Per-fold MASE (this model's fold MAE over ``denominators[fold_id]``), aggregated
    as both the mean and the median across folds (A-14: "median-of-folds reported
    alongside mean"). ``frame`` must carry ``fold_id``, ``target_value`` and
    ``forecast_column``, already restricted to one horizon -- this function pools
    nothing across horizons and does not know which horizon it was given.
    """
    work = frame.assign(_abs_error=(frame[forecast_column] - frame["target_value"]).abs())
    per_fold_mae = work.groupby("fold_id")["_abs_error"].mean()
    missing = [fold_id for fold_id in per_fold_mae.index if fold_id not in denominators]
    if missing:
        raise ValueError(f"no MASE denominator for fold_id(s) {sorted(missing)}")
    scale = pd.Series({fold_id: denominators[fold_id] for fold_id in per_fold_mae.index})
    per_fold_mase = per_fold_mae / scale
    if per_fold_mase.empty or not np.isfinite(per_fold_mase.to_numpy(dtype=float)).all():
        raise ValueError("no finite per-fold MASE values")
    return MaseResult(mean=float(per_fold_mase.mean()), median=float(per_fold_mase.median()), per_fold=per_fold_mase)


def ratio_vs_reference(
    frame: pd.DataFrame, reference_frame: pd.DataFrame, *, forecast_column: str = "forecast",
) -> float:
    """A-14's separate ratio against a reference model (e.g. Atkeson-Ohanian): this
    model's MAE divided by the reference's, both over whatever rows the caller has
    already restricted both frames to (their shared scoreable set).
    """
    model_mae = float((frame[forecast_column] - frame["target_value"]).abs().mean())
    reference_mae = float((reference_frame[forecast_column] - reference_frame["target_value"]).abs().mean())
    if not np.isfinite(reference_mae) or reference_mae == 0.0:
        return float("nan")
    return model_mae / reference_mae


def rmse(frame: pd.DataFrame, *, forecast_column: str = "forecast") -> float:
    """Root mean squared error on the target scale (A-14)."""
    error = (frame[forecast_column] - frame["target_value"]).to_numpy(dtype=float)
    return float(np.sqrt(np.mean(error ** 2)))


def mae(frame: pd.DataFrame, *, forecast_column: str = "forecast") -> float:
    """Mean absolute error on the target scale (A-14)."""
    error = (frame[forecast_column] - frame["target_value"]).to_numpy(dtype=float)
    return float(np.mean(np.abs(error)))


def directional_accuracy(frame: pd.DataFrame, prior_actuals: Mapping[int, "pd.Series[float]"]) -> float:
    """A-14's directional accuracy on inflation ACCELERATION, never the degenerate
    YoY-level sign; reuses ``abacus_core.benchmarks.harness``'s own tested
    implementation (same rule, same tie-exclusion) rather than a second copy,
    restricted here to whichever single frame the caller passes in.
    """
    hits = _directional_hits(frame, prior_actuals)
    if not len(hits):
        return float("nan")
    counted = hits["counted"]
    total = int(counted.sum())
    if not total:
        return float("nan")
    return float(hits.loc[counted, "hit"].sum() / total)


def r_squared(y_true: Sequence[float], y_pred: Sequence[float]) -> float:
    """1 - SS_res/SS_tot (6b.1.2's auxiliary R^2). Generic over any ``(y_true, y_pred)``
    pair: the forecast-all arm's real auxiliary targets are not yet defined (D-063),
    so this takes plain arrays rather than assuming any particular auxiliary-target
    shape. Non-finite pairs are dropped; raises if nothing is left or if ``y_true``
    has zero variance (R^2 is undefined against a constant target).
    """
    true_array = np.asarray(y_true, dtype=float)
    pred_array = np.asarray(y_pred, dtype=float)
    if true_array.shape != pred_array.shape:
        raise ValueError("y_true and y_pred must have the same shape")
    finite = np.isfinite(true_array) & np.isfinite(pred_array)
    true_array, pred_array = true_array[finite], pred_array[finite]
    if true_array.size == 0:
        raise ValueError("no finite (y_true, y_pred) pairs")
    total = float(np.sum((true_array - true_array.mean()) ** 2))
    if total == 0.0:
        raise ValueError("y_true has zero variance; R^2 is undefined")
    residual = float(np.sum((true_array - pred_array) ** 2))
    return 1.0 - residual / total


def ensemble_mean_forecast(seed_predictions: Mapping[int, "pd.Series[float]"]) -> "pd.Series[float]":
    """A-14's seed-aggregation rule, the averaging half: average the seeds'
    predictions FIRST, so the caller computes the error once against the
    ensemble-mean forecast (the primary, "honest deployment" object) rather than
    averaging five already-computed per-seed errors.
    """
    if not seed_predictions:
        raise ValueError("seed_predictions must be nonempty")
    frame = pd.DataFrame(dict(seed_predictions))
    return frame.mean(axis=1)


@dataclass(frozen=True)
class SeedDispersion:
    """One metric's ensemble-mean value (primary, A-14) plus its per-seed dispersion
    (the diagnostic A-14 asks to be "reported alongside")."""

    ensemble_value: float
    per_seed_values: Mapping[int, float]
    dispersion: float


def score_with_seed_dispersion(
    metric_fn: Callable[[pd.DataFrame], float],
    seed_predictions: Mapping[int, "pd.Series[float]"],
    frame: pd.DataFrame,
    *,
    forecast_column: str = "forecast",
) -> SeedDispersion:
    """Score ``metric_fn`` on the ensemble-mean forecast (primary, A-14) and on each
    individual seed's own forecast (the per-seed dispersion A-14 asks to be
    "reported alongside"). ``metric_fn`` must accept one frame and return one
    float, matching ``rmse``/``mae``/``ratio_vs_reference``'s own shape --
    ``mase_score`` returns a ``MaseResult``, so pass e.g.
    ``lambda f: mase_score(f, denominators).mean`` for MASE.

    Dispersion is the sample standard deviation (``ddof=1``) across the
    individual seeds' own metric values; a single seed reports dispersion 0.0
    rather than raising, since one seed is a degenerate but legal ensemble.
    """
    ensemble = ensemble_mean_forecast(seed_predictions)
    ensemble_frame = frame.assign(**{forecast_column: ensemble.reindex(frame.index).to_numpy()})
    ensemble_value = float(metric_fn(ensemble_frame))
    per_seed_values: dict[int, float] = {}
    for seed, prediction in seed_predictions.items():
        seed_frame = frame.assign(**{forecast_column: prediction.reindex(frame.index).to_numpy()})
        per_seed_values[seed] = float(metric_fn(seed_frame))
    values = list(per_seed_values.values())
    dispersion = float(np.std(values, ddof=1)) if len(values) > 1 else 0.0
    return SeedDispersion(ensemble_value=ensemble_value, per_seed_values=per_seed_values, dispersion=dispersion)


def n_eff(frame: pd.DataFrame, horizon: int) -> float:
    """A-14's n_eff ~= T_oos / h, reported alongside every significance statistic so
    a high-horizon result with few effective observations is not over-read (an h = 12
    result has only ~15 effective observations even with a full OOS span). ``frame``
    is whatever already-scored set the caller is reporting a statistic for -- this
    function does not itself restrict to a scoreable mask, matching
    ``benchmarks.harness.comparison_table``'s own ``n_eff = n_scored / h`` convention.
    """
    return float(len(frame)) / horizon


def rank_ic(*args: object, **kwargs: object) -> float:
    """Rank information coefficient -- explicitly deferred to V2 (Task 6b.1.2's own
    title: "rank IC -> V2"). Raises rather than silently returning a number nothing
    in V1 has validated or defined a sample/universe for.
    """
    raise NotImplementedError("rank IC is V2 scope (Task 6b.1.2); not implemented in V1")
