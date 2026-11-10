"""Task 6a.2.4: the baseline harness - six mandatory benchmarks on identical folds (A-13, A-14).

A-13 requires all six benchmarks (matched-horizon random walk, Atkeson-Ohanian,
seasonal naive, the gasoline-oil bridge regression, SARIMA, and full-pool XGBoost)
reported at every horizon, on identical folds, vintages and target object. Each
benchmark already builds its own forecasts in its own module or notebook cells;
this module takes the common ``BENCHMARK_FRAME_COLUMNS`` shape every benchmark's
forecasts are adapted into and does the cross-model work: which ``(fold_id, h)``
combinations every benchmark actually scored, the common subset all six share (so
one benchmark's missing fold never silently shrinks only its own average), and
the A-14 metric table (MASE against the matched-horizon RW denominator, a
separate ratio against Atkeson-Ohanian, RMSE, MAE, directional accuracy on
inflation acceleration, and n_eff) restricted to that common subset.

NOTHING HERE FITS A MODEL
    This module reads already-computed forecasts; it never calls a benchmark's
    own ``fit``/``predict``. Building each benchmark's own
    ``(fold_id, h, origin, target_value, forecast)`` frame is the caller's job
    (the notebook adapts ``SARIMA_FORECASTS``, ``XGBOOST_FORECASTS``,
    ``ao_frames``, ``seasonal_frames``, ``bridge_frames`` and ``rw_frames`` into
    this shape); this keeps the harness testable on synthetic frames and
    decoupled from any one benchmark's own internal representation.

DIRECTIONAL ACCURACY IS ACCELERATION, NEVER THE LEVEL SIGN
    A-14 defines it as ``sign(pi^h_t - pi^h_{t-h})``: whether a forecast gets the
    *change* in h-month inflation right relative to the last realized reading at
    the same horizon, not whether inflation itself is positive (that YoY-level
    sign is degenerate on U.S. data, ~97% positive by construction). A row is
    scoreable only when the prior same-horizon actual, the current actual and
    the forecast are all finite; a row whose actual acceleration is exactly zero
    is reported as neither a hit nor a miss (there is no sign to get right).
"""
from __future__ import annotations

from collections.abc import Mapping
from typing import cast

import numpy as np
import pandas as pd

BENCHMARK_FRAME_COLUMNS = ("fold_id", "h", "origin", "target_value", "forecast")


def validate_benchmark_frame(frame: pd.DataFrame, *, model_id: str) -> None:
    """Raise unless ``frame`` has every ``BENCHMARK_FRAME_COLUMNS`` column, the right dtypes, and no duplicate rows."""
    missing = [column for column in BENCHMARK_FRAME_COLUMNS if column not in frame.columns]
    if missing:
        raise ValueError(f"{model_id}: benchmark frame is missing columns {missing}")
    if not pd.api.types.is_integer_dtype(frame["fold_id"]):
        raise ValueError(f"{model_id}: fold_id must be integer")
    if not pd.api.types.is_integer_dtype(frame["h"]):
        raise ValueError(f"{model_id}: h must be integer")
    if not pd.api.types.is_datetime64_any_dtype(frame["origin"]):
        raise ValueError(f"{model_id}: origin must be a datetime column")
    if frame[["fold_id", "h", "origin"]].duplicated().any():
        raise ValueError(f"{model_id}: benchmark frame has duplicate (fold_id, h, origin) rows")


def _is_scored(frame: pd.DataFrame) -> "pd.Series[bool]":
    forecast = pd.to_numeric(frame["forecast"], errors="coerce").to_numpy(dtype=float)
    target = pd.to_numeric(frame["target_value"], errors="coerce").to_numpy(dtype=float)
    return pd.Series(np.isfinite(forecast) & np.isfinite(target), index=frame.index)


def summarize(frame: pd.DataFrame, *, model_id: str) -> pd.DataFrame:
    """Per ``(fold_id, h)``: how many origins this benchmark scored, its MAE and its RMSE.

    A row counts only when both ``forecast`` and ``target_value`` are finite; a declared
    exclusion or an unavailable label leaves it out, exactly like every other benchmark's
    own per-fold summary in this notebook. A ``(fold_id, h)`` with zero scored origins is
    a row with ``n_scored = 0`` and NaN errors, not an absent row, so every combination the
    frame was ever asked about is still visible to ``common_scoreable``.
    """
    validate_benchmark_frame(frame, model_id=model_id)
    scored = _is_scored(frame)
    error = (frame["forecast"] - frame["target_value"]).to_numpy(dtype=float)
    rows = []
    tagged = frame.assign(_scored=scored, _error=error)
    for key, group in tagged.groupby(["fold_id", "h"], sort=True):
        fold_id, h = cast(tuple[int, int], key)
        kept = group.loc[group["_scored"]]
        rows.append({
            "fold_id": int(fold_id), "h": int(h), "n_scored": int(len(kept)),
            "mae": float(kept["_error"].abs().mean()) if len(kept) else np.nan,
            "rmse": float(np.sqrt((kept["_error"] ** 2).mean())) if len(kept) else np.nan,
        })
    return pd.DataFrame(rows, columns=["fold_id", "h", "n_scored", "mae", "rmse"])


def common_scoreable(
    summaries: Mapping[str, pd.DataFrame],
) -> tuple[set[tuple[int, int]], dict[str, set[tuple[int, int]]]]:
    """The ``(fold_id, h)`` pairs every model shares, and what each model is missing from the union.

    ``required`` is the union of every model's own scoreable combinations (``n_scored > 0``);
    ``common`` is their intersection. A model missing from the common set at a combination
    another model scored is recorded under its own key in the returned mapping, the same
    "no SARIMA fit" / "no XGBoost score" accounting the two-benchmark comparison already does,
    generalised to however many benchmarks are passed in.
    """
    if not summaries:
        raise ValueError("summaries must be nonempty")
    valid: dict[str, set[tuple[int, int]]] = {}
    for model_id, summary in summaries.items():
        keys: set[tuple[int, int]] = set()
        for row in summary.itertuples():
            n_scored = cast(int, row.n_scored)
            if n_scored > 0:
                keys.add((cast(int, row.fold_id), cast(int, row.h)))
        valid[model_id] = keys
    required: set[tuple[int, int]] = set().union(*valid.values())
    common: set[tuple[int, int]] = set(required)
    for keys in valid.values():
        common &= keys
    missing = {model_id: required - keys for model_id, keys in valid.items()}
    return common, missing


def _safe_ratio(numerator: float, denominator: float) -> float:
    """numerator / denominator, or NaN if the denominator is zero or NaN, without a numpy warning."""
    if not np.isfinite(denominator) or denominator == 0.0:
        return float("nan")
    return float(numerator / denominator)


def _restrict(frame: pd.DataFrame, common: set[tuple[int, int]]) -> pd.DataFrame:
    if not common or frame.empty:
        return frame.iloc[0:0]
    keys = pd.MultiIndex.from_tuples(common, names=["fold_id", "h"])
    index = pd.MultiIndex.from_arrays([frame["fold_id"], frame["h"]])
    return frame.loc[index.isin(keys)]


def _directional_hits(frame: pd.DataFrame, prior_actuals: Mapping[int, "pd.Series[float]"]) -> pd.DataFrame:
    """One row per scoreable origin: whether the forecast's acceleration sign matches the actual's."""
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


def comparison_table(
    frames: Mapping[str, pd.DataFrame],
    *,
    mase_denominators: pd.DataFrame,
    ao_model_id: str,
    prior_actuals: Mapping[int, "pd.Series[float]"] | None = None,
) -> tuple[pd.DataFrame, set[tuple[int, int]], dict[str, set[tuple[int, int]]]]:
    """The A-14 metric table for every model in ``frames``, restricted to their common scoreable folds.

    ``mase_denominators`` is the per-``(fold_id, horizon_m)`` matched-horizon RW training-error
    scale (one row per fold and horizon; see the matched-RW benchmark). MASE is computed per
    fold as that fold's mean absolute error over its denominator, then reported as both the mean
    and the median across folds, per horizon (A-14: "median-of-folds reported alongside mean").
    The ratio against Atkeson-Ohanian is each model's mean absolute error divided by
    ``ao_model_id``'s, both restricted to the same common folds, per horizon. Directional
    accuracy (acceleration, never the level sign) is reported only when ``prior_actuals`` is
    given; a horizon or model with no scoreable row reports NaN rather than a vacuous 0 or 1.
    n_eff is the common set's scored-origin count at that horizon divided by the horizon, per
    PR-15.1's ``T_oos / h`` approximation.

    Returns the table, the common ``(fold_id, h)`` set, and the per-model missing-combination
    mapping ``common_scoreable`` reports, so a caller can print why a benchmark is absent exactly
    as the two-benchmark comparison already does, before trusting any row of the table.
    """
    if ao_model_id not in frames:
        raise ValueError(f"ao_model_id {ao_model_id!r} is not one of the benchmarks passed in")
    for model_id, frame in frames.items():
        validate_benchmark_frame(frame, model_id=model_id)
    summaries = {model_id: summarize(frame, model_id=model_id) for model_id, frame in frames.items()}
    common, missing = common_scoreable(summaries)
    columns = [
        "model_id", "h", "n_scored", "mae", "rmse", "mase_mean", "mase_median",
        "ratio_vs_ao", "directional_accuracy", "n_eff",
    ]
    if not common:
        return pd.DataFrame(columns=columns), common, missing

    denom_key = mase_denominators.set_index(["fold_id", "horizon_m"])["mase_denominator"]
    restricted = {model_id: _restrict(frame, common) for model_id, frame in frames.items()}
    ao_mae_by_h = (
        _restrict(frames[ao_model_id], common).assign(_abs_error=lambda f: (f["forecast"] - f["target_value"]).abs())
        .groupby("h")["_abs_error"].mean()
    )

    rows = []
    for model_id, frame in restricted.items():
        work = frame.assign(_abs_error=(frame["forecast"] - frame["target_value"]).abs())
        hits = _directional_hits(frame, prior_actuals or {})
        for raw_h, group in work.groupby("h"):
            h = cast(int, raw_h)
            fold_ids = group["fold_id"].unique()
            fold_scale = pd.Series([denom_key.get((fold_id, h), np.nan) for fold_id in fold_ids], index=fold_ids)
            per_fold_mae = group.groupby("fold_id")["_abs_error"].mean()
            per_fold_mase = (per_fold_mae / fold_scale.reindex(per_fold_mae.index)).dropna()
            h_hits = hits.loc[hits["h"] == h] if len(hits) else hits
            counted = int(h_hits["counted"].sum()) if len(h_hits) else 0
            rows.append({
                "model_id": model_id, "h": h, "n_scored": int(len(group)),
                "mae": float(group["_abs_error"].mean()),
                "rmse": float(np.sqrt((group["_abs_error"] ** 2).mean())),
                "mase_mean": float(per_fold_mase.mean()) if len(per_fold_mase) else np.nan,
                "mase_median": float(per_fold_mase.median()) if len(per_fold_mase) else np.nan,
                "ratio_vs_ao": _safe_ratio(float(group["_abs_error"].mean()), float(ao_mae_by_h.get(h, np.nan))),
                "directional_accuracy": (float(h_hits["hit"].sum()) / counted if counted else np.nan),
                "n_eff": float(len(group)) / h,
            })
    table = pd.DataFrame(rows, columns=columns).sort_values(["h", "model_id"]).reset_index(drop=True)
    return table, common, missing


def describe_missing(missing: Mapping[str, set[tuple[int, int]]]) -> list[str]:
    """One line per model naming the ``(fold_id, h)`` combinations it lacks, sorted for a stable report."""
    lines = []
    for model_id in sorted(missing):
        for fold_id, h in sorted(missing[model_id]):
            lines.append(f"fold {fold_id} h {h}: no {model_id} score")
    return lines
