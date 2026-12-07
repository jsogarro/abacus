"""Read a recorded benchmark panel instead of refitting SARIMA, XGBoost and the bridge.

A recorded run holds ``panels/benchmarks-<period>/``; every panel is re-verified by ``read_panel`` and then checked
against the freeze, period and target it is meant to be scored under.
"""
from __future__ import annotations

import hashlib
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from types import MappingProxyType
from typing import TYPE_CHECKING, NamedTuple, Protocol

import numpy as np
import pandas as pd

from .model.ar_skip import ANNUALISATION
from .model.artefacts import (
    StoredFreeze,
    StoredPanel,
    _canonical_csv,
    read_benchmark_freeze,
    read_panel,
)
from .timing import scoreable_validation_origins
from .tuning.freeze import BenchmarkFreeze, FreezeViolation
from .tuning.freeze_build import FreezeBuildError, benchmark_status_from_harness
from .types import as_json_value

if TYPE_CHECKING:
    from .tuning.bundle import LoadedBundle

_FRAME_COLUMNS = ["fold_id", "h", "origin", "target_value", "forecast"]
_DIGEST_KEYS = ("panel_digest", "mask_digest", "target_digest", "mase_reference_digest", "freeze_digest",
                "code_commit")
_TUNED_MODEL_FAMILIES: Mapping[str, str] = MappingProxyType({
    "bridge": "bridge",
    "bridge_regression": "bridge",
    "sarima": "sarima",
    "sarima_univariate": "sarima",
    "xgboost": "xgboost",
    "xgboost_full_pool": "xgboost",
})


class _TuningFreeze(Protocol):
    @property
    def benchmarks(self) -> Sequence[BenchmarkFreeze]: ...


class RecordedBenchmarkError(ValueError):
    """A recorded panel is absent, altered, or recorded under another freeze, period or target."""


def _normalized_mase_reference(mase_references: Mapping[str, pd.DataFrame], period: str) -> pd.DataFrame:
    if not isinstance(mase_references, Mapping) or period not in mase_references:
        raise RecordedBenchmarkError(
            f"{period}: verified recorded mase_reference is missing for recorded benchmark replay"
        )
    raw_ref = mase_references[period]
    if not isinstance(raw_ref, pd.DataFrame) or set(raw_ref.columns) != {"fold_id", "h", "scale"}:
        raise RecordedBenchmarkError(
            f"{period}: recorded mase_reference must have columns ('fold_id', 'h', 'scale')"
        )
    ref = raw_ref.loc[:, ["fold_id", "h", "scale"]].copy()
    ref["fold_id"] = ref["fold_id"].astype("int64")
    ref["h"] = ref["h"].astype("int64")
    if ref.duplicated(["fold_id", "h"]).any():
        raise RecordedBenchmarkError(f"{period}: recorded mase_reference repeats a (fold_id, h)")
    return ref.sort_values(["fold_id", "h"], kind="mergesort").reset_index(drop=True)


def _active_mase_keys(
    period_frames: Mapping[str, pd.DataFrame],
    required: Iterable[tuple[int, int, object]],
) -> pd.DataFrame:
    active_parts = [frame[["fold_id", "h"]] for frame in period_frames.values()]
    required_pairs = [(fid, hh) for fid, hh, _ in required]
    if required_pairs:
        active_parts.append(pd.DataFrame(required_pairs, columns=["fold_id", "h"]))
    if not active_parts:
        return pd.DataFrame(columns=["fold_id", "h"]).astype({"fold_id": "int64", "h": "int64"})
    return (
        pd.concat(active_parts, ignore_index=True)
        .drop_duplicates()
        .astype({"fold_id": "int64", "h": "int64"})
        .sort_values(["fold_id", "h"], kind="mergesort")
        .reset_index(drop=True)
    )


def _normalized_local_mase(mase_denominators: pd.DataFrame, period: str) -> pd.DataFrame:
    if not isinstance(mase_denominators, pd.DataFrame) or not {
        "fold_id", "horizon_m", "mase_denominator",
    } <= set(mase_denominators.columns):
        raise RecordedBenchmarkError(f"{period}: local mase_denominators missing required columns")
    local_mase = (
        mase_denominators.loc[:, ["fold_id", "horizon_m", "mase_denominator"]]
        .rename(columns={"horizon_m": "h", "mase_denominator": "scale"})
        .copy()
    )
    local_mase["fold_id"] = local_mase["fold_id"].astype("int64")
    local_mase["h"] = local_mase["h"].astype("int64")
    if local_mase.duplicated(["fold_id", "h"]).any():
        raise RecordedBenchmarkError(f"{period}: local mase_denominators repeats a (fold_id, h)")
    return local_mase


def _harness_benchmark_map(
    configs: Mapping[tuple[str, int], object],
) -> dict[tuple[str, int], tuple[str, str | None, str | None]]:
    try:
        harness_rows = benchmark_status_from_harness(configs)
    except (FreezeBuildError, FreezeViolation, ValueError, TypeError, AttributeError) as error:
        raise RecordedBenchmarkError(f"benchmark freeze does not verify against harness schema: {error}") from error

    harness_map: dict[tuple[str, int], tuple[str, str | None, str | None]] = {}
    for row in harness_rows:
        benchmark_id = row["benchmark_id"]
        horizon = row["horizon"]
        status = row["status"]
        candidate_id = row["candidate_id"]
        results_digest = row["results_digest"]
        if not isinstance(benchmark_id, str) or type(horizon) is not int or not isinstance(status, str):
            raise RecordedBenchmarkError(f"unexpected benchmark status row from harness: {row!r}")
        harness_map[(benchmark_id, horizon)] = (
            status,
            None if candidate_id is None else str(candidate_id),
            None if results_digest is None else str(results_digest),
        )

    unexpected = sorted(set(configs) - set(harness_map))
    if unexpected:
        raise RecordedBenchmarkError(f"benchmark freeze has unexpected (family, h) entries: {unexpected}")
    return harness_map


def _tuning_benchmark_map(
    tuning_freeze: _TuningFreeze,
) -> dict[tuple[str, int], tuple[str, str | None, str | None]]:
    benchmarks = getattr(tuning_freeze, "benchmarks", None)
    if not isinstance(benchmarks, Sequence) or isinstance(benchmarks, (str, bytes)) or not benchmarks:
        raise RecordedBenchmarkError("verified tuning freeze must carry non-empty benchmarks")

    frozen_map: dict[tuple[str, int], tuple[str, str | None, str | None]] = {}
    for entry in benchmarks:
        if not isinstance(entry, BenchmarkFreeze):
            raise RecordedBenchmarkError(
                f"tuning freeze benchmark entry must be BenchmarkFreeze, got {type(entry).__name__}"
            )
        key = (entry.benchmark_id, entry.horizon)
        if key in frozen_map:
            raise RecordedBenchmarkError(f"tuning freeze repeats benchmark row {key}")
        frozen_map[key] = (entry.status, entry.candidate_id, entry.results_digest)
    return frozen_map


class RecordedBenchmarks(NamedTuple):
    panel: pd.DataFrame
    digests: dict[str, dict[str, str | None]]
    mase_references: Mapping[str, pd.DataFrame] = MappingProxyType({})

    def _model(self, model_id: str) -> pd.DataFrame:
        rows = self.panel[self.panel["model_id"] == model_id]
        if rows.empty:
            raise RecordedBenchmarkError(f"model_id {model_id!r} is not in the recorded panel")
        return rows

    def frame(self, model_id: str) -> pd.DataFrame:
        """The model's rows, validation then test, in the harness's ``(fold_id, h, origin, target_value, forecast)`` shape."""
        return self._model(model_id).loc[:, _FRAME_COLUMNS].reset_index(drop=True)

    def scored(self, model_id: str) -> pd.Series[bool]:
        """Whether each row of ``frame(model_id)`` was scored when the panel was recorded."""
        return self._model(model_id)["scored"].reset_index(drop=True)

    def check_against_inline(self, frames: Mapping[str, pd.DataFrame], *, atol: float = 1e-12) -> None:
        """Require each inline frame to equal the recorded rows of its model, up to row order and ``atol``.

        The cheap benchmarks are recomputed from this tree's folds and targets, so equality is what shows the
        recorded run belongs to them.
        """
        keys = ["fold_id", "h", "origin"]
        for model_id, inline in frames.items():
            recorded = self.frame(model_id).sort_values(keys).reset_index(drop=True)
            inline = inline.loc[:, _FRAME_COLUMNS].sort_values(keys).reset_index(drop=True)
            if len(recorded) != len(inline) or not recorded[keys].equals(inline[keys]):
                raise RecordedBenchmarkError(
                    f"{model_id}: the inline rows ({len(inline)}) are not the recorded rows ({len(recorded)})")
            for column in ("target_value", "forecast"):
                if not np.allclose(recorded[column].to_numpy(float), inline[column].to_numpy(float),
                                   rtol=0.0, atol=atol, equal_nan=True):
                    raise RecordedBenchmarkError(f"{model_id}: {column} differs from the recorded panel by more than {atol}")

    def check_mase_denominators(
        self,
        period: str,
        period_frames: Mapping[str, pd.DataFrame],
        required: Iterable[tuple[int, int, object]],
        mase_denominators: pd.DataFrame,
        *,
        atol: float = 1e-12,
    ) -> None:
        """Require active ``(fold_id, h)`` MASE scales to match the verified recorded ``mase_reference.csv``."""
        ref = _normalized_mase_reference(self.mase_references, period)
        active_keys = _active_mase_keys(period_frames, required)
        local_mase = _normalized_local_mase(mase_denominators, period)

        active_mase = (
            active_keys.merge(local_mase, on=["fold_id", "h"], how="left", validate="one_to_one")
            .sort_values(["fold_id", "h"], kind="mergesort")
            .reset_index(drop=True)
        )
        if active_mase["scale"].isna().any():
            missing_scales = [
                (int(fid), int(hh))
                for fid, hh in zip(
                    active_mase.loc[active_mase["scale"].isna(), "fold_id"],
                    active_mase.loc[active_mase["scale"].isna(), "h"],
                    strict=True,
                )
            ]
            raise RecordedBenchmarkError(
                f"{period}: local mase_denominators missing active (fold_id, h) scales {missing_scales}"
            )
        if len(active_mase) != len(ref) or not active_mase[["fold_id", "h"]].equals(ref[["fold_id", "h"]]):
            raise RecordedBenchmarkError(
                f"{period}: active (fold_id, h) MASE keys ({len(active_mase)}) "
                f"do not match recorded mase_reference ({len(ref)})"
            )
        local_scales = active_mase["scale"].to_numpy(dtype=float)
        ref_scales = ref["scale"].to_numpy(dtype=float)
        if not (
            np.isfinite(local_scales).all()
            and (local_scales > 0).all()
            and np.isfinite(ref_scales).all()
            and (ref_scales > 0).all()
        ):
            raise RecordedBenchmarkError(f"{period}: MASE scales must be finite and positive")
        scale_diff = ~np.isclose(local_scales, ref_scales, rtol=0.0, atol=atol)
        if bool(scale_diff.any()):
            bad_pairs = [
                (int(fid), int(hh))
                for fid, hh in zip(
                    active_mase.loc[scale_diff, "fold_id"],
                    active_mase.loc[scale_diff, "h"],
                    strict=True,
                )
            ]
            raise RecordedBenchmarkError(
                f"{period}: mase_denominators differs from recorded mase_reference.csv by more than {atol:g} "
                f"at (fold_id, h)={bad_pairs}"
            )


def _check_scored_tuned_benchmarks_selected(
    panel: pd.DataFrame,
    frozen_map: Mapping[tuple[str, int], tuple[str, str | None, str | None]],
) -> None:
    if not isinstance(panel, pd.DataFrame) or not {"model_id", "h", "scored"} <= set(panel.columns):
        raise RecordedBenchmarkError("test panel must be a DataFrame with columns ('model_id', 'h', 'scored')")
    scored_col = panel["scored"]
    if not pd.api.types.is_bool_dtype(scored_col) or bool(scored_col.isna().any()):
        raise RecordedBenchmarkError("test panel 'scored' column must be boolean without missing values")
    scored_rows = panel.loc[scored_col.to_numpy(dtype=bool), ["model_id", "h"]].drop_duplicates()
    if scored_rows.empty:
        return
    if not pd.api.types.is_integer_dtype(scored_rows["h"]) or bool(scored_rows["h"].isna().any()):
        raise RecordedBenchmarkError("test panel 'h' column must contain integers for scored rows")

    unselected: list[str] = []
    pairs = sorted(
        (str(model_id), int(horizon))
        for model_id, horizon in zip(scored_rows["model_id"], scored_rows["h"], strict=True)
    )
    for model_id, horizon in pairs:
        family = _TUNED_MODEL_FAMILIES.get(model_id)
        if family is None:
            continue
        entry = frozen_map.get((family, horizon))
        if entry is None or entry[0] != "selected":
            status = "missing" if entry is None else entry[0]
            unselected.append(f"{model_id} ({family}, h={horizon}, status={status!r})")
    if unselected:
        raise RecordedBenchmarkError(
            "scored test panel rows require a selected benchmark winner: " + "; ".join(unselected)
        )


def check_benchmark_freeze_matches_tuning(
    configs: Mapping[tuple[str, int], object],
    tuning_freeze: _TuningFreeze,
    *,
    panel: pd.DataFrame | None = None,
) -> None:
    """Verify that a root's ``benchmarks/freeze.json`` matches the verified tuning freeze's benchmark selections.

    When ``panel`` is supplied (a verified test-period benchmark panel), also require every scored tuned
    benchmark/horizon in ``panel`` to have ``status == 'selected'`` in the verified freeze.
    """
    harness_map = _harness_benchmark_map(configs)
    frozen_map = _tuning_benchmark_map(tuning_freeze)

    missing = sorted(set(harness_map) - set(frozen_map))
    extra = sorted(set(frozen_map) - set(harness_map))
    if missing or extra:
        raise RecordedBenchmarkError(
            f"tuning freeze benchmarks mismatch harness keys: missing={missing}, extra={extra}"
        )

    mismatches = [
        f"{key}: recorded {harness_map[key]} != tuning freeze {frozen_map[key]}"
        for key in sorted(harness_map)
        if harness_map[key] != frozen_map[key]
    ]
    if mismatches:
        raise RecordedBenchmarkError(
            "recorded benchmark freeze does not match verified tuning freeze: " + "; ".join(mismatches)
        )
    if panel is not None:
        _check_scored_tuned_benchmarks_selected(panel, frozen_map)


def _manifest_str_or_none(manifest: Mapping[str, object], key: str) -> str | None:
    value = manifest[key]
    if value is not None and not isinstance(value, str):
        raise RecordedBenchmarkError(f"panel manifest field {key!r} must be a string or None, got {value!r}")
    return value


def _read_verified_panel(path: Path, *, period: str, freeze_digest: str) -> StoredPanel:
    if period == "validation":
        try:
            return read_panel(path, freeze_digest=None)
        except ValueError as error:
            if "ran under freeze" not in str(error):
                raise
    try:
        return read_panel(path, freeze_digest=freeze_digest)
    except ValueError as error:
        if "ran under freeze" in str(error):
            raise RecordedBenchmarkError(f"{path}: freeze_digest mismatch: {error}") from error
        raise


def _validate_stored_manifest(
    path: Path,
    manifest: Mapping[str, object],
    *,
    period: str,
    freeze_digest: str,
    target_digest: str | None,
) -> None:
    recorded_period = manifest["period"]
    if recorded_period != period:
        raise RecordedBenchmarkError(f"{path}: period is {recorded_period!r}, not {period!r}")
    recorded_freeze = manifest["freeze_digest"]
    if recorded_freeze != freeze_digest and not (period == "validation" and recorded_freeze is None):
        raise RecordedBenchmarkError(
            f"{path}: freeze_digest is {recorded_freeze}, not the {freeze_digest} this run is frozen under"
        )
    if target_digest is not None and manifest["target_digest"] != target_digest:
        raise RecordedBenchmarkError(
            f"{path}: target_digest is {manifest['target_digest']}, not {target_digest}"
        )


def load_recorded_benchmarks(
    root: Path,
    *,
    freeze_digest: str,
    periods: tuple[str, ...] = ("validation", "test"),
    target_digest: str | None = None,
    target_digests: Mapping[str, str] | None = None,
    tuning_freeze: _TuningFreeze | None = None,
) -> RecordedBenchmarks:
    """Verify and combine ``root/panels/benchmarks-<period>`` for each period.

    A validation panel is recorded before any freeze exists, so its manifest may hold none; any freeze it does
    name, and every test panel's, must be ``freeze_digest``. When ``tuning_freeze`` is supplied, the root's
    ``benchmarks/freeze.json`` is verified against ``freeze_digest`` and ``tuning_freeze.benchmarks`` before
    accepting any panel. Each period has its own targets, so ``target_digest`` pins the test period's (the last
    requested period when test is not requested), and ``target_digests`` pins named periods directly.
    """
    if not periods:
        raise RecordedBenchmarkError("periods must name at least one period")
    if target_digest is not None and target_digests is not None:
        raise RecordedBenchmarkError("pass either target_digest or target_digests, not both")
    pinned_targets: dict[str, str] = {}
    if target_digests is not None:
        if not isinstance(target_digests, Mapping) or not target_digests:
            raise RecordedBenchmarkError("target_digests must be a non-empty mapping of period to digest")
        unknown_periods = sorted(set(target_digests) - set(periods))
        if unknown_periods:
            raise RecordedBenchmarkError(f"target_digests names period(s) not in periods: {unknown_periods}")
        for period_name, digest in target_digests.items():
            if not isinstance(digest, str) or not digest.strip():
                raise RecordedBenchmarkError(f"target_digests[{period_name!r}] must be a non-empty string")
            pinned_targets[period_name] = digest
    elif target_digest is not None:
        pinned = "test" if "test" in periods else periods[-1]
        pinned_targets[pinned] = target_digest
    stored_freeze: StoredFreeze | None = None
    if tuning_freeze is not None:
        try:
            stored_freeze = read_benchmark_freeze(root)
        except (OSError, ValueError) as error:
            raise RecordedBenchmarkError(f"benchmark freeze at {root} does not verify: {error}") from error
        if stored_freeze.digest != freeze_digest:
            raise RecordedBenchmarkError(
                f"{root}: freeze_digest is {stored_freeze.digest}, not the {freeze_digest} this run is frozen under"
            )
        check_benchmark_freeze_matches_tuning(stored_freeze.configs, tuning_freeze)
    panels: list[pd.DataFrame] = []
    digests: dict[str, dict[str, str | None]] = {}
    mase_references: dict[str, pd.DataFrame] = {}
    for period in periods:
        path = root / "panels" / f"benchmarks-{period}"
        try:
            stored = _read_verified_panel(path, period=period, freeze_digest=freeze_digest)
            _validate_stored_manifest(
                path,
                stored.manifest,
                period=period,
                freeze_digest=freeze_digest,
                target_digest=pinned_targets.get(period),
            )
        except (OSError, ValueError, KeyError) as error:
            if isinstance(error, RecordedBenchmarkError):
                raise
            raise RecordedBenchmarkError(f"{period} panel at {path} does not verify: {error}") from error
        if period == "test" and stored_freeze is not None and tuning_freeze is not None:
            check_benchmark_freeze_matches_tuning(stored_freeze.configs, tuning_freeze, panel=stored.panel)
        panels.append(stored.panel)
        digests[period] = {key: _manifest_str_or_none(stored.manifest, key) for key in _DIGEST_KEYS}
        mase_references[period] = stored.mase_reference
    panel = pd.concat(panels, ignore_index=True)
    return RecordedBenchmarks(panel, digests, mase_references)


class _FrozenBenchmarks(NamedTuple):
    benchmarks: tuple[BenchmarkFreeze, ...]


def validation_target_digest(bundle: LoadedBundle) -> str:
    """Canonical SHA-256 ``target_digest`` of the bundle's PR-3.14-trimmed validation CPI targets.

    Computed directly from ``bundle.inputs.levels`` and ``bundle.inputs.folds`` in the same
    canonical CSV layout ``model.artefacts._panel_digests`` hashes, never read from recorded files.
    """
    inputs = bundle.inputs
    cpi_levels = inputs.levels[inputs.cpi_node]
    grid = inputs.levels.index
    raw_bound = inputs.label_bound
    label_bound = raw_bound.asfreq("M").to_timestamp(how="end") if isinstance(raw_bound, pd.Period) else raw_bound
    rows: list[tuple[int, pd.Timestamp, float]] = []
    for horizon in sorted(inputs.folds):
        windows = tuple(sorted(inputs.folds[horizon], key=lambda window: window.fold_id))
        trim = scoreable_validation_origins(windows, horizon, label_bound=label_bound)
        for position, origin in zip(trim.positions, trim.origins, strict=True):
            if position < 0 or position + horizon >= len(cpi_levels):
                raise RecordedBenchmarkError(
                    f"h={horizon} position {position} has no t+h endpoint on the bundle grid"
                )
            origin_ts = pd.Timestamp(origin).normalize()
            if grid[position] != pd.Period(origin_ts, freq="M"):
                raise RecordedBenchmarkError(
                    f"h={horizon} position {position} origin {origin_ts.date()} does not match grid {grid[position]}"
                )
            value = (ANNUALISATION / horizon) * (
                float(cpi_levels.iloc[position + horizon]) - float(cpi_levels.iloc[position])
            )
            rows.append((int(horizon), origin_ts, value))
    if not rows:
        raise RecordedBenchmarkError("bundle holds no scoreable validation targets")
    targets = pd.DataFrame(rows, columns=["h", "origin", "target_value"])
    targets["h"] = targets["h"].astype("int64")
    targets["origin"] = pd.to_datetime(targets["origin"])
    targets["target_value"] = targets["target_value"].astype("float64")
    targets = targets.drop_duplicates()
    return hashlib.sha256(_canonical_csv(targets, ("h", "origin", "target_value"), ("h", "origin"))).hexdigest()


def load_recorded_benchmark_freeze(
    root: Path,
    *,
    target_digest: str,
    freeze_digest: str | None = None,
    periods: tuple[str, ...] = ("validation", "test"),
    tuning_freeze: _TuningFreeze | None = None,
) -> tuple[BenchmarkFreeze, ...]:
    """Load and verify recorded benchmark freeze rows for replay, never refitting.

    Verifies ``root/benchmarks/freeze.json`` and the recorded panels via ``load_recorded_benchmarks``,
    pinning ``target_digest`` (computed from current data) on the validation period and the benchmark
    freeze digest on the test period. When ``tuning_freeze`` is supplied, requires the recorded
    benchmark freeze rows to equal ``tuning_freeze.benchmarks`` exactly before reading any panel.
    Any mismatch raises ``RecordedBenchmarkError`` with no fallback.
    """
    bench_root = Path(root)
    if not isinstance(target_digest, str) or not target_digest.strip():
        raise RecordedBenchmarkError("target_digest must be a non-empty digest computed from current data")
    if "validation" not in periods:
        raise RecordedBenchmarkError("periods must include 'validation' to pin validation target_digest")
    try:
        stored_freeze = read_benchmark_freeze(bench_root)
    except (OSError, ValueError) as error:
        raise RecordedBenchmarkError(f"benchmark freeze at {bench_root} does not verify: {error}") from error
    expected_freeze = stored_freeze.digest if freeze_digest is None else freeze_digest
    if stored_freeze.digest != expected_freeze:
        raise RecordedBenchmarkError(
            f"{bench_root}: freeze_digest is {stored_freeze.digest}, not {expected_freeze}"
        )
    try:
        raw_rows = benchmark_status_from_harness(stored_freeze.configs)
        benchmarks = tuple(BenchmarkFreeze.from_dict(as_json_value(row)) for row in raw_rows)
    except (FreezeBuildError, FreezeViolation, ValueError, TypeError, AttributeError) as error:
        raise RecordedBenchmarkError(f"benchmark freeze at {bench_root} does not verify: {error}") from error
    authority: _TuningFreeze = _FrozenBenchmarks(benchmarks) if tuning_freeze is None else tuning_freeze
    load_recorded_benchmarks(
        bench_root,
        freeze_digest=expected_freeze,
        periods=periods,
        target_digests={"validation": target_digest},
        tuning_freeze=authority,
    )
    if tuning_freeze is not None and benchmarks != tuple(tuning_freeze.benchmarks):
        raise RecordedBenchmarkError(
            f"recorded benchmark freeze at {bench_root} does not match the v1 tuning freeze's benchmark rows"
        )
    return benchmarks
