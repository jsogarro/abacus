"""Task 6a.2.4: the baseline harness - six mandatory benchmarks on identical folds (A-13, A-14).

A-13 requires all six benchmarks (matched-horizon random walk, Atkeson-Ohanian,
seasonal naive, the gasoline-oil bridge regression, SARIMA, and full-pool XGBoost)
reported at every horizon, on identical folds, vintages and target object. Each
benchmark already builds its own forecasts in its own module or notebook cells;
this module takes the common ``BENCHMARK_FRAME_COLUMNS`` shape every benchmark's
forecasts are adapted into and does the cross-model work: which ``(fold_id, h,
origin)`` rows every benchmark actually scored, the common subset all six share
(so one benchmark's missing origin never silently shrinks only its own average,
nor leaves every other model's average computed over more origins than the one
that is actually shared), and the A-14 metric table (MASE against the
matched-horizon RW denominator, a separate ratio against Atkeson-Ohanian, RMSE,
MAE, directional accuracy on inflation acceleration, and n_eff) restricted to
that common subset.

COMMON SCOREABILITY IS PER ORIGIN, NOT PER (FOLD, H)
    A shared ``(fold_id, h)`` combination can still hold origins only some
    models scored: a quarterly fold carries several monthly test origins, and a
    model can fail on one of them without failing the whole fold. Checking only
    whether a model scored *something* in that ``(fold_id, h)`` would let one
    model's average be computed over fewer, different origins than another's,
    which silently compares two different samples under one row. ``common``
    and every metric below are therefore restricted to the exact
    ``(fold_id, h, origin)`` rows every model scored, not the coarser
    combination.

NOTHING HERE FITS A MODEL
    This module reads already-computed forecasts; it never calls a benchmark's
    own ``fit``/``predict``. Building each benchmark's own
    ``(fold_id, h, origin, target_value, forecast)`` frame is the caller's job
    (the notebook adapts ``SARIMA_FORECASTS``, ``XGBOOST_FORECASTS``,
    ``ao_frames``, ``seasonal_frames``, ``bridge_frames`` and ``rw_frames`` into
    this shape); this keeps the harness testable on synthetic frames and
    decoupled from any one benchmark's own internal representation.

VALIDATION AND TEST ARE NEVER POOLED
    A-3 and PR-3.14 require the 2000-2009 validation period and the 2010-2025
    test period reported separately; pooling them into one table misreports
    both. ``split_validation_test`` splits one benchmark's frame into its
    PR-3.14-trimmed validation rows and its test rows before this module ever
    sees them, so the caller calls ``comparison_table`` once per period.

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

from ..evaluation import directional_hits, ratio_vs_reference
from ..experiment_contracts import ContractViolation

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
    frame was ever asked about is still visible to this module's diagnostics.

    This is a coarse, fold-level diagnostic only; ``common_scoreable`` below does not use it
    to decide what is shared across models (a (fold_id, h) can carry several origins, and a
    model can score some of them without scoring all).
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


def _scored_keys(frame: pd.DataFrame, *, model_id: str) -> set[tuple[int, int, pd.Timestamp]]:
    """The ``(fold_id, h, origin)`` rows this model actually scored (finite forecast and target)."""
    validate_benchmark_frame(frame, model_id=model_id)
    scored = _is_scored(frame)
    kept = frame.loc[scored, ["fold_id", "h", "origin"]]
    return {(cast(int, row.fold_id), cast(int, row.h), cast(pd.Timestamp, row.origin)) for row in kept.itertuples()}


def _frame_keys(frame: pd.DataFrame) -> set[tuple[int, int, pd.Timestamp]]:
    """Every ``(fold_id, h, origin)`` row present in ``frame``, scored or not.

    This is the "asked" universe: a row a benchmark was asked to forecast, whether or not it
    actually produced a finite value there. Contrast :func:`_scored_keys`, which is only the
    rows it actually scored.
    """
    return {(cast(int, row.fold_id), cast(int, row.h), cast(pd.Timestamp, row.origin)) for row in frame.itertuples()}


def common_scoreable(
    frames: Mapping[str, pd.DataFrame],
) -> tuple[set[tuple[int, int, pd.Timestamp]], dict[str, set[tuple[int, int, pd.Timestamp]]]]:
    """The ``(fold_id, h, origin)`` rows every model scored, and what each model is missing from the union.

    Operates on the individual scored row, not the coarser ``(fold_id, h)`` combination: a model
    that scored every origin in a fold but one still restricts every other model's aggregate at
    that one row. ``required`` is the union of every row **present** in any model's frame, scored
    or not -- not only the rows someone scored, so a ``(fold_id, h, origin)`` nobody scored still
    shows up in every model's ``missing`` set instead of silently vanishing from both the
    returned ``common`` and ``missing`` (a benchmark that fails almost everywhere must be visibly
    missing almost everywhere, not merely absent from a universe sized by its own failure).
    ``common`` is the intersection of every model's own scored rows, restricted to ``required``.
    A model missing a required row is recorded under its own key in the returned mapping, the
    same "no SARIMA fit" / "no XGBoost score" accounting the two-benchmark comparison already
    does, generalised to however many benchmarks are passed in and down to the origin rather
    than the fold. The full "asked" universe is recoverable from the return value alone as
    ``common | set().union(*missing.values())``, since every required row is either common to
    every model or missing from at least one.
    """
    if not frames:
        raise ValueError("frames must be nonempty")
    valid = {model_id: _scored_keys(frame, model_id=model_id) for model_id, frame in frames.items()}
    required: set[tuple[int, int, pd.Timestamp]] = set().union(*(_frame_keys(frame) for frame in frames.values()))
    common: set[tuple[int, int, pd.Timestamp]] = set(required)
    for keys in valid.values():
        common &= keys
    missing = {model_id: required - keys for model_id, keys in valid.items()}
    return common, missing


def _safe_ratio(numerator: float, denominator: float) -> float:
    """numerator / denominator, or NaN if the denominator is zero or NaN, without a numpy warning."""
    if not np.isfinite(denominator) or denominator == 0.0:
        return float("nan")
    return float(numerator / denominator)


def _restrict(frame: pd.DataFrame, common: set[tuple[int, int, pd.Timestamp]]) -> pd.DataFrame:
    """``frame`` restricted to ``common``'s exact scored rows; every kept row is finite for this model."""
    if not common or frame.empty:
        return frame.iloc[0:0]
    keys = pd.MultiIndex.from_tuples(common, names=["fold_id", "h", "origin"])
    index = pd.MultiIndex.from_arrays([frame["fold_id"], frame["h"], frame["origin"]])
    return frame.loc[index.isin(keys)]


def split_validation_test(
    frame: pd.DataFrame,
    *,
    validation_scoreable_origins: Mapping[int, set[pd.Timestamp]],
    validation_through: pd.Timestamp = pd.Timestamp("2009-12-31"),
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split one benchmark's frame into its PR-3.14 validation rows and its test rows (A-3).

    A-3 and PR-3.14 require the validation and test periods reported separately and never
    pooled. A row is a **test** row when its ``origin`` is after ``validation_through``
    (2010-01 onward); a later-than-available label there is already excluded by this module's
    own finiteness check, not by this function. A row at or before ``validation_through`` is a
    **validation** row only when its ``origin`` is among ``validation_scoreable_origins[h]`` --
    the PR-3.14-trimmed set from ``abacus_core.timing.scoreable_validation_origins``, one call per
    horizon, computed by the caller so this module stays decoupled from any one benchmark's own
    fold objects. A 2000-2009 origin absent from that set (its label would realise in the test
    period; PR-3.5's embargo is not applied at this boundary) is dropped from both halves: it is
    not a test row either, since it never was a test-period forecast.
    """
    validation_through = pd.Timestamp(validation_through)
    is_test = frame["origin"] > validation_through
    test = frame.loc[is_test]
    candidate_validation = frame.loc[~is_test]
    keep = pd.Series(False, index=candidate_validation.index)
    for raw_h, group in candidate_validation.groupby("h"):
        scoreable = validation_scoreable_origins.get(cast(int, raw_h), set())
        keep.loc[group.index] = group["origin"].isin(scoreable)
    return candidate_validation.loc[keep], test


def _assert_consistent_targets(frames: Mapping[str, pd.DataFrame]) -> None:
    """A-13: every benchmark forecasts the identical target object, so two models reporting a
    different ``target_value`` at the same ``(fold_id, h, origin)`` means one adapter read the
    wrong target, not a legitimate difference between models.
    """
    seen: dict[tuple[int, int, pd.Timestamp], tuple[str, float]] = {}
    for model_id, frame in frames.items():
        for row in frame.itertuples():
            target = float(cast(float, row.target_value))
            if not np.isfinite(target):
                continue
            key = (cast(int, row.fold_id), cast(int, row.h), cast(pd.Timestamp, row.origin))
            if key not in seen:
                seen[key] = (model_id, target)
                continue
            other_model, other_target = seen[key]
            if not np.isclose(target, other_target):
                raise ValueError(
                    f"fold {key[0]} h {key[1]} origin {key[2].date()}: target_value disagrees "
                    f"between {other_model!r} ({other_target}) and {model_id!r} ({target})"
                )


_METRIC_COLUMNS = [
    "model_id", "h", "n_scored", "mae", "rmse", "mase_mean", "mase_median",
    "ratio_vs_ao", "directional_accuracy", "n_eff",
]


def _metric_rows(
    model_id: str,
    frame: pd.DataFrame,
    *,
    denom_key: pd.Series[float],
    ao_mae_by_h: pd.Series[float],
    prior_actuals: Mapping[int, "pd.Series[float]"] | None,
) -> list[dict[str, object]]:
    """One horizon's metric row for one model, on the rows ``frame`` already contains.

    ``comparison_table`` passes the common-scoreable rows. ``headline_table`` passes
    the model's own scored rows. The arithmetic is the same either way.
    """
    if frame.empty:
        return []
    work = frame.assign(_abs_error=(frame["forecast"] - frame["target_value"]).abs())
    hits = directional_hits(frame, prior_actuals or {})
    rows: list[dict[str, object]] = []
    for raw_h, group in work.groupby("h"):
        h = cast(int, raw_h)
        fold_ids = group["fold_id"].unique()
        fold_scale = pd.Series([denom_key.get((fold_id, h), np.nan) for fold_id in fold_ids], index=fold_ids)
        per_fold_mae = group.groupby("fold_id")["_abs_error"].mean()
        scale = fold_scale.reindex(per_fold_mae.index).astype(float)
        unusable = scale.index[~(np.isfinite(scale) & (scale > 0))]
        if len(unusable):
            raise ContractViolation(
                f"{model_id} h={h}: scored fold(s) {sorted(int(f) for f in unusable)} have no finite "
                "positive MASE denominator"
            )
        per_fold_mase = per_fold_mae / scale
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
    return rows


def _ao_mae_by_h(frame: pd.DataFrame) -> pd.Series[float]:
    if frame.empty:
        return pd.Series(dtype=float)
    return frame.assign(_abs_error=(frame["forecast"] - frame["target_value"]).abs()).groupby("h")["_abs_error"].mean()


def _pairwise_ratio_vs_ao(
    frame: pd.DataFrame, ao_frame: pd.DataFrame, *, model_id: str, ao_model_id: str, horizon: int,
) -> tuple[float, int]:
    """This model's MAE divided by AO's, both restricted to the ``(fold_id, origin)``
    rows this one pair actually shares at ``horizon`` -- never narrowed by a third
    model's own coverage (HTM3 review of PR #221, blocking item 2; corrects D-094's
    "origins every model reached" reading of the ratio column specifically). Reuses
    ``evaluation.ratio_vs_reference`` so the two never drift onto different rules.
    Returns ``(nan, 0)`` when the pair shares no row at this horizon.
    """
    model_keys = _scored_keys(frame, model_id=model_id)
    ao_keys = _scored_keys(ao_frame, model_id=ao_model_id)
    shared = {key for key in (model_keys & ao_keys) if key[1] == horizon}
    if not shared:
        return float("nan"), 0
    model_restricted = _restrict(frame, shared)
    ao_restricted = _restrict(ao_frame, shared)
    return ratio_vs_reference(model_restricted, ao_restricted), len(shared)


def comparison_table(
    frames: Mapping[str, pd.DataFrame],
    *,
    mase_denominators: pd.DataFrame,
    ao_model_id: str,
    prior_actuals: Mapping[int, "pd.Series[float]"] | None = None,
) -> tuple[pd.DataFrame, set[tuple[int, int, pd.Timestamp]], dict[str, set[tuple[int, int, pd.Timestamp]]]]:
    """The A-14 metric table for every model in ``frames``, restricted to their common scoreable rows.

    ``mase_denominators`` is the per-``(fold_id, horizon_m)`` matched-horizon RW training-error
    scale (one row per fold and horizon; see the matched-RW benchmark). MASE is computed per
    fold as that fold's mean absolute error over its denominator, then reported as both the mean
    and the median across folds, per horizon (A-14: "median-of-folds reported alongside mean").
    MAE, RMSE, MASE and directional accuracy are restricted to the common set every model in
    ``frames`` reached, since a paired significance test across the whole panel (Diebold-Mariano,
    Giacomini-White) cannot pair forecasts on an origin one model lacks (D-094).

    The ratio against Atkeson-Ohanian is **pairwise** (HTM3 review of PR #221, blocking item 2):
    each model's MAE divided by AO's, both restricted only to the origins that model and AO
    share at that horizon, reusing ``evaluation.ratio_vs_reference`` -- never narrowed by some
    third model's own poor coverage, which would otherwise degrade an unrelated two-model ratio
    every time a weaker benchmark joined the comparison. ``n_paired`` reports that pairwise
    count; ``n_scored`` still reports the panel-wide common count the other columns use, so the
    two are not conflated. Directional accuracy is reported only when ``prior_actuals`` is given;
    a horizon or model with no scoreable row reports NaN rather than a vacuous 0 or 1. n_eff is
    the common set's scored-origin count at that horizon divided by the horizon, per PR-15.1's
    ``T_oos / h`` approximation.

    ``frames`` must already be restricted to one period (validation or test;
    ``split_validation_test``); this function does not pool them and does not know which period
    it was given.

    Returns the table, the common ``(fold_id, h, origin)`` set, and the per-model
    missing-row mapping ``common_scoreable`` reports, so a caller can print why a benchmark is
    absent exactly as the two-benchmark comparison already does, before trusting any row of the
    table.
    """
    if ao_model_id not in frames:
        raise ValueError(f"ao_model_id {ao_model_id!r} is not one of the benchmarks passed in")
    for model_id, frame in frames.items():
        validate_benchmark_frame(frame, model_id=model_id)
    _assert_consistent_targets(frames)
    common, missing = common_scoreable(frames)
    columns = _METRIC_COLUMNS + ["n_paired"]
    if not common:
        return pd.DataFrame(columns=columns), common, missing

    denom_key = mase_denominators.set_index(["fold_id", "horizon_m"])["mase_denominator"]
    restricted = {model_id: _restrict(frame, common) for model_id, frame in frames.items()}
    ao_mae = _ao_mae_by_h(restricted[ao_model_id])
    rows: list[dict[str, object]] = []
    for model_id, frame in restricted.items():
        rows.extend(_metric_rows(
            model_id, frame, denom_key=denom_key, ao_mae_by_h=ao_mae, prior_actuals=prior_actuals,
        ))
    table = pd.DataFrame(rows, columns=_METRIC_COLUMNS).sort_values(["h", "model_id"]).reset_index(drop=True)
    paired_ratio: list[float] = []
    paired_count: list[int] = []
    for row in table.itertuples():
        row_model_id = cast(str, row.model_id)
        ratio, count = _pairwise_ratio_vs_ao(
            frames[row_model_id], frames[ao_model_id],
            model_id=row_model_id, ao_model_id=ao_model_id, horizon=cast(int, row.h),
        )
        paired_ratio.append(ratio)
        paired_count.append(count)
    table["ratio_vs_ao"] = paired_ratio
    table["n_paired"] = paired_count
    return table[columns], common, missing


def headline_table(
    frames: Mapping[str, pd.DataFrame],
    *,
    mase_denominators: pd.DataFrame,
    ao_model_id: str,
    required: set[tuple[int, int, pd.Timestamp]],
    prior_actuals: Mapping[int, "pd.Series[float]"] | None = None,
) -> pd.DataFrame:
    """Each model's metrics on the origins it scored, plus that model's coverage.

    Same metric columns as ``comparison_table``. No intersection: a model that missed
    a fold is still scored on the folds it reached. ``n_required``, ``n_missing`` and
    ``missing_folds`` come from ``coverage_table`` over ``required``. Paired-loss columns are not here;
    those stay on the like-for-like table because two forecasts cannot be paired on
    an origin one model lacks (D-094).

    The ratio against ``ao_model_id`` is pairwise, through ``_pairwise_ratio_vs_ao``:
    this model's MAE over the reference's, both on the origins the two share at that
    horizon. It is the same number ``comparison_table`` reports as ``ratio_vs_ao``.
    """
    if ao_model_id not in frames:
        raise ValueError(f"ao_model_id {ao_model_id!r} is not one of the benchmarks passed in")
    coverage = coverage_table(frames, required=required)
    denom_key = mase_denominators.set_index(["fold_id", "horizon_m"])["mase_denominator"]
    ao_keys = _scored_keys(frames[ao_model_id], model_id=ao_model_id)
    rows: list[dict[str, object]] = []
    for model_id, frame in frames.items():
        own = _scored_keys(frame, model_id=model_id)
        model_frame = _restrict(frame, own)
        shared = own & ao_keys
        ao_mae = _ao_mae_by_h(_restrict(frames[ao_model_id], shared))
        rows.extend(_metric_rows(
            model_id, model_frame, denom_key=denom_key, ao_mae_by_h=ao_mae,
            prior_actuals=prior_actuals,
        ))
    metrics = pd.DataFrame(rows, columns=_METRIC_COLUMNS)
    metrics["ratio_vs_ao"] = [
        _pairwise_ratio_vs_ao(
            frames[cast(str, row.model_id)], frames[ao_model_id],
            model_id=cast(str, row.model_id), ao_model_id=ao_model_id, horizon=cast(int, row.h),
        )[0]
        for row in metrics.itertuples()
    ]
    extra = coverage[["model_id", "h", "n_required", "n_missing", "missing_folds"]]
    table = extra.merge(metrics, on=["model_id", "h"], how="left")
    columns = _METRIC_COLUMNS + ["n_required", "n_missing", "missing_folds"]
    return table[columns].sort_values(["h", "model_id"]).reset_index(drop=True)


def coverage_table(
    frames: Mapping[str, pd.DataFrame],
    *,
    required: set[tuple[int, int, pd.Timestamp]],
) -> pd.DataFrame:
    """Per model and horizon: how many required origins it scored, and which folds it missed.

    ``comparison_table`` answers "how good, on the origins every model reached".  This answers
    the question that has to be read beside it: *did they all reach the same origins?*  D-092's
    parity decision (Heera, 2026-11-18) is that no model is forced to drop a fold because
    another could not forecast there, so a headline metric is computed on each model's own
    coverage and this table is what tells a reader when two numbers are not like for like.

    ``required`` is the registered ``(fold_id, h, origin)`` set the caller derived from the
    folds (``validation_required_mask`` / ``test_required_mask``), never from the frames, so a
    row every model missed still counts as missing for all of them.  A scored row outside it is
    refused: it means the registered set and the frames disagree.  ``missing_folds`` names the folds this model did not
    score at that horizon, which is the evidence a reader needs to exclude those origins from
    a like-for-like comparison; ``comparison_table`` is the like-for-like table itself.
    """
    if not frames:
        raise ValueError("frames must be nonempty")
    for model_id, frame in frames.items():
        validate_benchmark_frame(frame, model_id=model_id)
    _assert_consistent_targets(frames)
    scored = {model_id: _scored_keys(frame, model_id=model_id) for model_id, frame in frames.items()}
    for model_id in sorted(scored):
        stray = scored[model_id] - required
        if stray:
            raise ValueError(
                f"{model_id} scored {len(stray)} row(s) outside required, e.g. {min(stray)}"
            )
    rows = []
    for model_id in sorted(scored):
        keys = scored[model_id]
        for horizon in sorted({h for _, h, _ in required}):
            wanted = {key for key in required if key[1] == horizon}
            reached = {key for key in keys if key[1] == horizon}
            missed = sorted({fold_id for fold_id, _, _ in wanted - reached})
            rows.append({
                "model_id": model_id,
                "h": horizon,
                "n_required": len(wanted),
                "n_scored": len(reached & wanted),
                "n_missing": len(wanted - reached),
                "missing_folds": ";".join(str(fold_id) for fold_id in missed),
            })
    columns = ["model_id", "h", "n_required", "n_scored", "n_missing", "missing_folds"]
    return pd.DataFrame(rows, columns=columns).sort_values(["h", "model_id"]).reset_index(drop=True)


def describe_missing(missing: Mapping[str, set[tuple[int, int, pd.Timestamp]]]) -> list[str]:
    """One line per model naming the ``(fold_id, h, origin)`` rows it lacks, sorted for a stable report."""
    lines = []
    for model_id in sorted(missing):
        for fold_id, h, origin in sorted(missing[model_id]):
            lines.append(f"fold {fold_id} h {h} origin {origin.date()}: no {model_id} score")
    return lines
