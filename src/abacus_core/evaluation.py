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

NOTHING HERE POOLS ACROSS HORIZONS (HTM3/bonniewng review of PR #221, CRITICAL
1, HIGH 1). A frame mixing h=1 and h=12 rows has error magnitudes that differ by
an order of magnitude; blending them gives a plausible-looking number between the
two true ones, not a metric. Every per-row function below (``mase_score``,
``rmse``, ``mae``, ``directional_accuracy``) therefore requires an ``h`` column
and raises if the frame it is given holds more than one distinct value, matching
``benchmarks.harness``'s own per-``(fold_id, h)`` grouping rather than trusting
the caller to have pre-filtered. ``mase_denominator`` additionally takes
``horizon`` as an explicit parameter and raises if ``frame`` carries any row at
a different horizon, so ``denominators`` built across multiple calls -- one per
horizon -- cannot collide: it is keyed by the composite ``(fold_id, h)`` pair,
never ``fold_id`` alone, matching ``harness.py``'s own ``(fold_id, horizon_m)``
key (``comparison_table``, evaluation.py's established precedent).

NOTHING HERE SCORES A PARTIAL SEED ENSEMBLE (CRITICAL 3, bonniewng must-fix 2).
Amendment 4 (#218, PR-15.6) sets 3 seeds for validation and 5 out of sample and
says no partial ensemble is scored; ``ensemble_mean_forecast`` and
``score_with_seed_dispersion`` take the expected seed set as an explicit
``expected_seeds`` argument (default ``OOS_SEEDS``; pass
``abacus_core.tuning.protocol.VALIDATION_SEEDS`` for the validation period) and
raise unless every one of those seeds is present, shares the identical origin
index, and is finite throughout -- the same validation
``tuning.selection.pooled_ensemble_mse`` and ``model.walkforward.ensemble``
(corrected 2026-11-19: this precedent is on ``main``, not only an unmerged
branch as first claimed) each already require of their own seed set. Plain
``pandas`` ``.mean(axis=1)``
silently skips a missing seed or a missing origin instead of refusing, so this
module validates completeness itself rather than trusting the caller.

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
from typing import cast

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from .experiment_contracts import last_label_eligible_origin
from .timing import FoldWindow
from .tuning.protocol import OOS_SEEDS

__all__ = (
    "mase_denominator", "mase_training_sample_size", "MaseResult", "mase_score", "ratio_vs_reference",
    "rmse", "mae", "directional_hits", "directional_accuracy", "r_squared", "n_eff",
    "ensemble_mean_forecast", "SeedDispersion", "score_with_seed_dispersion",
    "rank_ic",
)


def _require_single_horizon(frame: pd.DataFrame, *, function_name: str) -> int:
    """Raise unless ``frame`` carries an ``h`` column with exactly one distinct
    value, and return it. Every per-row metric in this module pools nothing
    across horizons (HIGH 1, HTM3 review of PR #221): the target's error scale
    differs by an order of magnitude between, say, h=1 and h=12, so a frame
    spanning more than one silently blends two different metrics into one
    plausible-looking number.
    """
    if "h" not in frame.columns:
        raise ValueError(f"{function_name} requires an 'h' column; it pools nothing across horizons")
    distinct = sorted(int(value) for value in pd.unique(frame["h"]))
    if len(distinct) != 1:
        raise ValueError(f"{function_name} pools nothing across horizons; frame holds h values {distinct}")
    return distinct[0]


def _matched_rw_training_errors(
    frame: pd.DataFrame, fold: FoldWindow, horizon: int, *, forecast_column: str,
) -> NDArray[np.float64]:
    """The per-row ``|target - forecast_column|`` errors ``mase_denominator`` averages,
    restricted to eligible training rows (PR-15.1): training origins at or before
    ``last_label_eligible_origin`` whose label was already published by the fold's own
    test start. Shared by ``mase_denominator`` and ``mase_training_sample_size`` so the
    eligibility mask is derived once (#226: the notebook's own ``mase_denominator_rw``,
    Task 5.1.4, duplicated this arithmetic a second time; both now call this).
    """
    if "h" not in frame.columns:
        raise ValueError("mase_denominator requires an 'h' column; it pools nothing across horizons")
    mismatched = sorted(int(value) for value in pd.unique(frame.loc[frame["h"] != horizon, "h"]))
    if mismatched:
        raise ValueError(
            f"mase_denominator pools nothing across horizons; frame holds h values {mismatched} "
            f"but horizon={horizon} was requested"
        )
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
    return cast(NDArray[np.float64], np.abs(target[eligible] - forecast[eligible]))


def mase_denominator(
    frame: pd.DataFrame, fold: FoldWindow, horizon: int, *, forecast_column: str = "forecast",
) -> float:
    """PR-15.1's MASE denominator (Task 6b.1.1): the matched-horizon random walk's
    mean absolute error on this fold's own training window.

    ``frame`` must carry ``h``, ``origin``, ``target_value``, ``target_known_at``
    and ``forecast_column`` (the matched-horizon random walk's own forecast --
    never another model's), and raises if any row's ``h`` differs from
    ``horizon`` (a stacked multi-horizon frame otherwise pools error scales
    across horizons silently -- bonniewng review of PR #221, "new must fix 1").
    Restricted to training origins at or before ``last_label_eligible_origin``
    whose label was already published by the fold's own test start -- the fold
    positions and that bound already apply the purge, so this does not purge a
    second time. ``mase_training_sample_size`` reports the eligible row count this
    averages over, sharing ``_matched_rw_training_errors``'s one mask (#226: this
    is now the notebook's own Task 5.1.4 computation too, not a second copy).
    """
    errors = _matched_rw_training_errors(frame, fold, horizon, forecast_column=forecast_column)
    if len(errors) == 0:
        raise ValueError(f"no eligible matched-RW training errors: fold {fold.fold_id}, h={horizon}")
    scale = float(errors.mean())
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError(f"invalid MASE scale: fold {fold.fold_id}, h={horizon}")
    return scale


def mase_training_sample_size(
    frame: pd.DataFrame, fold: FoldWindow, horizon: int, *, forecast_column: str = "forecast",
) -> int:
    """The count of eligible matched-horizon-RW training rows ``mase_denominator``
    averages over at this fold and horizon (#226). Exists for a known-answer
    regression check against a real data snapshot (e.g. the notebook's own
    "102 eligible training errors for fold 0 at h=6") without re-deriving
    ``mase_denominator``'s eligibility mask a second time to get it.
    """
    errors = _matched_rw_training_errors(frame, fold, horizon, forecast_column=forecast_column)
    return int(len(errors))


@dataclass(frozen=True)
class MaseResult:
    """One model's MASE at one horizon: both aggregates A-14 asks for, never a single pooled ratio."""

    mean: float
    median: float
    per_fold: "pd.Series[float]"


def mase_score(
    frame: pd.DataFrame, denominators: Mapping[tuple[int, int], float], *, forecast_column: str = "forecast",
) -> MaseResult:
    """Per-fold MASE (this model's fold MAE over ``denominators[(fold_id, h)]``),
    aggregated as both the mean and the median across folds (A-14: "median-of-
    folds reported alongside mean"). ``frame`` must carry ``fold_id``, ``h``,
    ``target_value`` and ``forecast_column``, restricted to one horizon -- this
    function pools nothing across horizons and raises if it is given more than
    one (CRITICAL 1, HTM3 review of PR #221).

    ``denominators`` is keyed by the composite ``(fold_id, h)`` pair, never
    ``fold_id`` alone: the same fold_id carries a different denominator at a
    different horizon, matching ``benchmarks.harness.comparison_table``'s own
    ``(fold_id, horizon_m)`` key. Raises if any row's ``fold_id`` is NaN (such a
    row would otherwise be silently dropped by ``groupby``), if a needed
    ``(fold_id, h)`` denominator is missing, or if a looked-up denominator is
    non-finite or non-positive (a negative or zero scale is not a valid MASE
    denominator, whatever its origin).
    """
    horizon = _require_single_horizon(frame, function_name="mase_score")
    if frame["fold_id"].isna().any():
        raise ValueError("mase_score: frame has row(s) with a NaN fold_id")
    work = frame.assign(_abs_error=(frame[forecast_column] - frame["target_value"]).abs())
    per_fold_mae = work.groupby("fold_id")["_abs_error"].mean()
    keys = [(int(fold_id), horizon) for fold_id in per_fold_mae.index]
    missing = sorted(key for key in keys if key not in denominators)
    if missing:
        raise ValueError(f"no MASE denominator for (fold_id, h): {missing}")
    scale_values = [float(denominators[key]) for key in keys]
    bad_scale = sorted(key for key, value in zip(keys, scale_values) if not np.isfinite(value) or value <= 0)
    if bad_scale:
        raise ValueError(f"MASE denominator must be finite and positive; got a bad value for (fold_id, h) {bad_scale}")
    scale = pd.Series(scale_values, index=per_fold_mae.index)
    per_fold_mase = per_fold_mae / scale
    if per_fold_mase.empty or not np.isfinite(per_fold_mase.to_numpy(dtype=float)).all():
        raise ValueError("no finite per-fold MASE values")
    return MaseResult(mean=float(per_fold_mase.mean()), median=float(per_fold_mase.median()), per_fold=per_fold_mase)


def ratio_vs_reference(
    frame: pd.DataFrame, reference_frame: pd.DataFrame, *, forecast_column: str = "forecast",
) -> float:
    """A-14's separate ratio against a reference model (e.g. Atkeson-Ohanian):
    this model's MAE divided by the reference's, both restricted to the
    identical shared ``(fold_id, h, origin)`` row set -- never whatever rows
    each frame happens to carry on its own (CRITICAL 2, HTM3 review of PR #221):
    a different NaN pattern between the two would otherwise give a silently
    different ratio. Matches ``benchmarks.harness.comparison_table``'s own
    restriction to a common scoreable set before any ratio is computed. Raises
    unless ``frame`` and ``reference_frame`` carry the identical key set.

    Raises on a duplicate ``(fold_id, h, origin)`` row within either frame
    (comparing key SETS would otherwise agree while MAE silently double-counts
    the duplicate -- HTM3 re-review of PR #221) and on a ``target_value`` that
    disagrees between the two frames at the same key, matching
    ``benchmarks.harness._assert_consistent_targets``'s own check that every
    model forecasts the identical target object.
    """
    required = ("fold_id", "h", "origin")
    for name, candidate in (("frame", frame), ("reference_frame", reference_frame)):
        missing_columns = [column for column in required if column not in candidate.columns]
        if missing_columns:
            raise ValueError(f"{name} must carry {required}; missing {missing_columns}")
        if candidate[list(required)].duplicated().any():
            raise ValueError(f"{name} has duplicate (fold_id, h, origin) rows")
    model_keys = set(frame[list(required)].itertuples(index=False, name=None))
    reference_keys = set(reference_frame[list(required)].itertuples(index=False, name=None))
    if model_keys != reference_keys:
        raise ValueError(
            "ratio_vs_reference requires frame and reference_frame to share the identical "
            f"(fold_id, h, origin) set; {len(model_keys - reference_keys)} row(s) only in frame, "
            f"{len(reference_keys - model_keys)} only in reference_frame"
        )
    model_sorted = frame.sort_values(list(required)).reset_index(drop=True)
    reference_sorted = reference_frame.sort_values(list(required)).reset_index(drop=True)
    model_target = model_sorted["target_value"].to_numpy(dtype=float)
    reference_target = reference_sorted["target_value"].to_numpy(dtype=float)
    finite_both = np.isfinite(model_target) & np.isfinite(reference_target)
    if finite_both.any() and not np.allclose(model_target[finite_both], reference_target[finite_both]):
        raise ValueError("frame and reference_frame disagree on target_value at a shared key")
    model_mae = mae(model_sorted, forecast_column=forecast_column)
    reference_mae = mae(reference_sorted, forecast_column=forecast_column)
    if not np.isfinite(reference_mae) or reference_mae == 0.0:
        return float("nan")
    return model_mae / reference_mae


def rmse(frame: pd.DataFrame, *, forecast_column: str = "forecast") -> float:
    """Root mean squared error on the target scale (A-14), over whichever
    single horizon's rows ``frame`` holds -- raises if it holds more than one
    (HIGH 1, HTM3 review of PR #221): pooling h=1 and h=12 error magnitudes is
    not a metric, since the target's variance differs by an order of magnitude
    across horizons.
    """
    _require_single_horizon(frame, function_name="rmse")
    error = (frame[forecast_column] - frame["target_value"]).to_numpy(dtype=float)
    return float(np.sqrt(np.mean(error ** 2)))


def mae(frame: pd.DataFrame, *, forecast_column: str = "forecast") -> float:
    """Mean absolute error on the target scale (A-14), restricted the same way as ``rmse``."""
    _require_single_horizon(frame, function_name="mae")
    error = (frame[forecast_column] - frame["target_value"]).to_numpy(dtype=float)
    return float(np.mean(np.abs(error)))


def directional_hits(frame: pd.DataFrame, prior_actuals: Mapping[int, "pd.Series[float]"]) -> pd.DataFrame:
    """One row per scoreable origin: whether the forecast's acceleration sign matches the actual's.

    Public (MEDIUM, HTM3 review of PR #221): this module's own docstring claims
    it is "deliberately separate from benchmarks.harness", yet it depended on
    harness's private ``_directional_hits`` -- a benchmark-adapter module
    depending on the generic scorer is the right direction, not the reverse.
    This is now the one definition; ``benchmarks.harness`` imports it from
    here, so the acceleration-sign rule stays singular without inverting the
    layering a private cross-module import implied.
    """
    rows = []
    for raw_h, group in frame.groupby("h"):
        h = cast(int, raw_h)
        prior = prior_actuals.get(h)
        if prior is None:
            continue
        prior_origin = pd.DatetimeIndex(group["origin"]) - pd.offsets.MonthEnd(h)
        prior_value = prior.reindex(prior_origin).to_numpy(dtype=float)
        forecast = group["forecast"].to_numpy(dtype=float)
        target = group["target_value"].to_numpy(dtype=float)
        scoreable = np.isfinite(prior_value) & np.isfinite(forecast) & np.isfinite(target)
        actual_accel = np.sign(target - prior_value)
        forecast_accel = np.sign(forecast - prior_value)
        tied = actual_accel == 0
        hit = scoreable & ~tied & (actual_accel == forecast_accel)
        counted = scoreable & ~tied
        rows.append(pd.DataFrame({"h": h, "hit": hit, "counted": counted}, index=group.index))
    if not rows:
        return pd.DataFrame(columns=["h", "hit", "counted"])
    return pd.concat(rows)


def directional_accuracy(
    frame: pd.DataFrame, prior_actuals: Mapping[int, "pd.Series[float]"], *, forecast_column: str = "forecast",
) -> float:
    """A-14's directional accuracy on inflation ACCELERATION, never the degenerate
    YoY-level sign; reuses this module's own ``directional_hits`` (same rule,
    same tie-exclusion), restricted to whichever single horizon ``frame`` holds
    -- raises if it holds more than one (HIGH 1, HTM3 review of PR #221),
    matching ``rmse``/``mae`` above.

    ``directional_hits`` reads a column literally named ``"forecast"``;
    without ``forecast_column`` this function previously ignored any renamed
    forecast column entirely, so e.g.
    ``score_with_seed_dispersion(..., forecast_column="yhat")`` would silently
    score a stale ``"forecast"`` column instead of the real ``"yhat"`` one
    (bonniewng review of PR #221, "new must fix 3"). ``forecast_column`` is
    therefore renamed onto ``"forecast"`` internally before the call.
    """
    _require_single_horizon(frame, function_name="directional_accuracy")
    work = frame if forecast_column == "forecast" else frame.assign(forecast=frame[forecast_column])
    hits = directional_hits(work, prior_actuals)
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
    has EXACTLY zero variance (R^2 is undefined against a constant target). A
    near-flat but non-zero-variance target is not guarded against and can still
    return an extreme value (LOW, HTM3/bonniewng review of PR #221: D-091
    previously overstated this as "refuses rather than scoring a near-flat
    target" -- the guard is exact-zero-variance only).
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


def ensemble_mean_forecast(
    seed_predictions: Mapping[int, "pd.Series[float]"], *, expected_seeds: tuple[int, ...] = OOS_SEEDS,
) -> "pd.Series[float]":
    """A-14's seed-aggregation rule, the averaging half: average the seeds'
    predictions FIRST, so the caller computes the error once against the
    ensemble-mean forecast (the primary, "honest deployment" object) rather than
    averaging five already-computed per-seed errors.

    Requires ``seed_predictions`` to cover exactly ``expected_seeds`` (default
    ``OOS_SEEDS``; Amendment 4/#218/PR-15.6 sets 5 seeds out of sample and 3 for
    validation -- pass ``expected_seeds=abacus_core.tuning.protocol.
    VALIDATION_SEEDS`` there), every seed sharing the identical origin index,
    and every seed finite throughout. Plain ``pandas`` ``.mean(axis=1)`` silently
    skips a missing seed or a missing origin instead of refusing; Amendment 4
    says no partial ensemble is ever scored, so this validates completeness
    itself rather than trusting the caller (CRITICAL 3, HTM3 review of PR #221).
    The precedent is ``tuning.selection.pooled_ensemble_mse`` and
    ``model.walkforward.ensemble`` (corrected 2026-11-19: both are on ``main``;
    bonniewng's original correction that the latter was unmerged no longer holds).
    """
    if not expected_seeds:
        raise ValueError("expected_seeds must be nonempty")
    provided = tuple(sorted(seed_predictions))
    if provided != tuple(sorted(expected_seeds)):
        missing = [seed for seed in expected_seeds if seed not in seed_predictions]
        extra = [seed for seed in provided if seed not in expected_seeds]
        raise ValueError(
            f"seed_predictions must cover exactly seeds {expected_seeds}; missing {missing}, unexpected {extra}"
        )
    reference_seed = expected_seeds[0]
    reference_index = seed_predictions[reference_seed].index
    for seed in expected_seeds:
        series = seed_predictions[seed]
        if not series.index.equals(reference_index):
            raise ValueError(
                f"seed {seed} covers a different set of origins than seed {reference_seed}; "
                "every seed must share one index"
            )
        if not np.isfinite(series.to_numpy(dtype=float)).all():
            raise ValueError(f"seed {seed} has a non-finite prediction; a partial ensemble is never scored")
    frame = pd.DataFrame({seed: seed_predictions[seed] for seed in expected_seeds})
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
    expected_seeds: tuple[int, ...] = OOS_SEEDS,
) -> SeedDispersion:
    """Score ``metric_fn`` on the ensemble-mean forecast (primary, A-14) and on each
    individual seed's own forecast (the per-seed dispersion A-14 asks to be
    "reported alongside"). ``metric_fn`` must accept one frame and return one
    float, matching ``rmse``/``mae``/``ratio_vs_reference``'s own shape --
    ``mase_score`` returns a ``MaseResult``, so pass e.g.
    ``lambda f: mase_score(f, denominators).mean`` for MASE.

    ``expected_seeds`` (default ``OOS_SEEDS``) is forwarded to
    ``ensemble_mean_forecast``, so a partial ensemble is refused before any
    value is reported rather than returning a finite ensemble value and a
    finite dispersion over whatever seeds happened to be present (bonniewng
    review of PR #221, "new must fix 2").

    Dispersion is the sample standard deviation (``ddof=1``) across the
    individual seeds' own metric values; a single seed reports dispersion 0.0
    rather than raising when the caller explicitly declares
    ``expected_seeds=(that one seed,)`` -- one seed is a degenerate but legal
    ensemble only when declared, never by silently falling short of the default.

    Raises unless the seeds' own shared index is identical to ``frame.index``
    (HTM3 re-review of PR #221): a seed present with the wrong index previously
    reindexed to NaN silently instead of raising, the same failure mode
    ``ensemble_mean_forecast`` already closes for a seed missing an origin, just
    through the other door.

    Raises if ``frame`` already carries a ``"forecast"`` column while
    ``forecast_column`` names something else (#226). This function writes the
    ensemble's and each seed's prediction into ``forecast_column`` and then calls
    ``metric_fn(the_resulting_frame)`` -- it cannot see what column ``metric_fn``
    itself reads, so a caller that passes an unbound metric (``mae`` rather than
    ``lambda f: mae(f, forecast_column="yhat")``) silently scores the stale
    ``"forecast"`` column every metric function defaults to, under every seed and
    the ensemble alike, rather than raising. Reported case: with a stale
    ``"forecast"`` column present, ``score_with_seed_dispersion(mae, preds, frame,
    forecast_column="yhat")`` returned 9.0 (the ensemble's and every seed's
    identical, wrong value, dispersion 0.0) where the correctly-bound call
    returns 2.0 with dispersion 1.414 -- the same silent failure mode this
    function already closes for a mismatched index, just through the metric_fn
    side instead of the seed side. Without a stale ``"forecast"`` column the
    unbound call already raises ``KeyError`` instead of silently succeeding; this
    makes the stale-column case raise too, rather than silently returning a
    plausible-looking but wrong number.
    """
    if forecast_column != "forecast" and "forecast" in frame.columns:
        raise ValueError(
            f"frame already carries a 'forecast' column while forecast_column={forecast_column!r}; "
            "an unbound metric_fn (e.g. plain `mae` rather than "
            f"`lambda f: mae(f, forecast_column={forecast_column!r})`) would silently read that "
            "stale column under every seed and the ensemble alike instead of the prediction this "
            "function just wrote. Drop the stale 'forecast' column from frame before calling, "
            "whether or not metric_fn is bound to the real forecast_column -- this function cannot "
            "tell which column metric_fn itself reads, so it refuses the ambiguous frame outright."
        )
    ensemble = ensemble_mean_forecast(seed_predictions, expected_seeds=expected_seeds)
    if not ensemble.index.equals(frame.index):
        raise ValueError(
            "seed_predictions' shared index does not match frame.index; reindexing would "
            "silently introduce NaN at any row one side has that the other does not"
        )
    ensemble_frame = frame.assign(**{forecast_column: ensemble.reindex(frame.index).to_numpy()})
    ensemble_value = float(metric_fn(ensemble_frame))
    per_seed_values: dict[int, float] = {}
    for seed in expected_seeds:
        prediction = seed_predictions[seed]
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

    Raises for a non-positive ``horizon``: zero already raises cleanly via
    ``ZeroDivisionError``, but a negative horizon previously returned a
    meaningless negative value with no validation at all (LOW, bonniewng
    correction to the HTM3 review of PR #221).
    """
    if horizon <= 0:
        raise ValueError(f"n_eff requires horizon > 0; got {horizon}")
    return float(len(frame)) / horizon


def rank_ic(*args: object, **kwargs: object) -> float:
    """Rank information coefficient -- explicitly deferred to V2 (Task 6b.1.2's own
    title: "rank IC -> V2"). Raises rather than silently returning a number nothing
    in V1 has validated or defined a sample/universe for.
    """
    raise NotImplementedError("rank IC is V2 scope (Task 6b.1.2); not implemented in V1")
