"""Task 6b.2.5: stratified reporting over the scoring code (PR-17.1, PR-15.5, PR-16.6).

WHAT THIS IS
    A reporting layer. It filters already-scored forecast frames to a date
    window, hands the filtered frames to ``inference.compare`` and to the
    ``evaluation`` metric functions, and labels what comes back. It computes no
    statistic and no metric of its own, fits nothing, and changes no model,
    metric or gate verdict: the unstratified report and ``gating_verdict`` are
    untouched by anything here.

THE REGISTERED REQUIREMENT
    PR-17.1 (A-16 b): stratify by TARGET date first and origin date second, in
    the windows 2000-07, 2008-19 and 2020-25, and also report a trimmed arm that
    excludes target months 2020M3 to 2020M8. PR-15.5 and PR-16.6: n_eff is
    reported with every significance statistic, and h = 12 is descriptive.

    The target month is the origin month plus ``h`` months.

    Inside a stratum the median-of-folds MASE gives a fold cut by the window
    edge the same weight as a whole fold, because the required design is cut
    the same way. Read a stratum's MASE as descriptive.

A STRATUM REPORT IS NOT A GATE INPUT
    ``StratumReport`` is its own type and holds no ``BatteryReport``, so
    ``inference.gating_verdict`` refuses it. The PR-1.5 gate reads the full
    h = 6 sample only.

THE FOUR RULINGS
    The methodology owner ruled on four questions on 2026-11-24 (D-102). Three
    are fields of ``Rulings``, and each field defaults to the ruled value. A
    caller can still pass another option: ``"unresolved"`` raises
    ``RulingPending`` on the code path that depends on the field, and the
    option that was not chosen behaves as described below.

    The fourth ruling is the sample the trim applies to: the whole sample, with
    the 2020-25 stratum also shown trimmed. A trimmed call on the target basis
    therefore defaults to ``TRIMMED_ARM_STRATA``: the 2000-07 and 2008-19 target
    windows hold none of the six months, so they need no trimmed table. On the
    origin basis the trim still removes rows by target month, so an origin
    window before 2020 can lose rows (an origin in 2019 has a 2020 target), and
    a trimmed call defaults to the whole sample and all three windows. The
    ruling does not speak to the origin basis; this default omits nothing.
    ``trimmed=True`` still composes with any stratum the caller names.

    ``trimmed_dm_hln`` (PR-17.1 against PR-16.3). Removing six target months
    leaves a hole in the calendar, and ``inference`` reports DM+HLN as
    ``not_estimable`` (``irregular_hln_sample``) on a sample with a hole.
        ``"not_estimable"`` (ruled): report that refusal as it stands; GW and CW
        carry the trimmed arm. It is what ``inference.compare`` already does.
        ``"contiguous_segments"``: run DM+HLN separately on the months before
        and after the hole. Not built: it needs a pre-registration amendment.
    ``validation_strata``. A scored forecast whose target is on or before
    2009-12 comes from a validation origin (PR-3.9, PR-3.14), and validation
    rows are never pooled with test rows. Each call here takes one period, so
    nothing is pooled under either option, and a test-period call reports the
    2000-07 stratum as ``zero_overlap``.
        ``"report_separately"`` (ruled): a validation-period call runs, its
        reports are labelled ``validation``, and every table row carries
        ``VALIDATION_NOTE``. A table holds one period.
        ``"drop"``: a validation-period call is refused; only test-period rows
        are stratified.
    ``stratum_refusal_owner``. Who stops a stratum report reaching the gate.
        ``"reporting_layer"`` (ruled): this module, by never producing a
        ``BatteryReport`` for a stratum.
        ``"gate"``: ``inference.gating_verdict`` refuses a scope that carries a
        stratum label, after which ``as_battery_report`` may hand one out. Not
        built: it needs a guard in ``inference``.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Final, Literal, get_args

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from .. import evaluation, inference
from ..inference import BatteryReport, PairReport, Period

__all__ = (
    "Basis", "TrimmedDmHln", "ValidationStrata", "StratumRefusalOwner",
    "Stratum", "TARGET_STRATA", "ALL_MONTHS", "TRIMMED_ARM_STRATA",
    "TRIM_FIRST_MONTH", "TRIM_LAST_MONTH", "PRIMARY_BASIS", "SECONDARY_BASIS",
    "NOT_ESTIMABLE", "NOT_APPLICABLE", "NOT_AVAILABLE", "VALIDATION_NOTE",
    "Rulings", "RulingPending", "PairMetrics", "StratumReport",
    "with_target_month", "stratum_rows", "compare_strata", "as_battery_report",
    "statistics_table", "metrics_table", "render_table", "write_table",
)

Basis = Literal["target", "origin"]
TrimmedDmHln = Literal["unresolved", "not_estimable", "contiguous_segments"]
ValidationStrata = Literal["unresolved", "report_separately", "drop"]
StratumRefusalOwner = Literal["unresolved", "reporting_layer", "gate"]

_UNRESOLVED: Final[str] = "unresolved"


def _month(text: str) -> pd.Timestamp:
    return pd.Timestamp(f"{text}-01")


@dataclass(frozen=True, slots=True)
class Stratum:
    """A named, inclusive window of calendar months. ``None`` leaves a side open."""

    name: str
    first_month: pd.Timestamp | None
    last_month: pd.Timestamp | None

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip() or "/" in self.name or "=" in self.name:
            raise ValueError(f"stratum name must be non-empty text without '/' or '='; got {self.name!r}")
        for side, value in (("first_month", self.first_month), ("last_month", self.last_month)):
            if value is None:
                continue
            if (
                not isinstance(value, pd.Timestamp)
                or value.tz is not None
                or value != value.to_period("M").to_timestamp()
            ):
                raise ValueError(
                    f"stratum {self.name!r}: {side} must be the first day of a month; got {value!r}"
                )
        if self.first_month is not None and self.last_month is not None and self.first_month > self.last_month:
            raise ValueError(f"stratum {self.name!r}: first_month is after last_month")


# --------------------------------------------------------------------------- #
# Registered constants. Each is the registered text, not a tuning choice.
# --------------------------------------------------------------------------- #

#: PR-17.1: "2000-07 / 2008-19 / 2020-25".
TARGET_STRATA: Final[tuple[Stratum, ...]] = (
    Stratum("2000-2007", _month("2000-01"), _month("2007-12")),
    Stratum("2008-2019", _month("2008-01"), _month("2019-12")),
    Stratum("2020-2025", _month("2020-01"), _month("2025-12")),
)
#: The whole sample, so the PR-17.1 trimmed arm can be reported on it.
ALL_MONTHS: Final[Stratum] = Stratum("all", None, None)
#: The strata of the trimmed arm on the target basis (D-102, ruling d): the
#: whole sample, and the 2020-25 window, the only target window that holds the
#: trim months.
TRIMMED_ARM_STRATA: Final[tuple[Stratum, ...]] = (ALL_MONTHS, TARGET_STRATA[2])
#: PR-17.1: "a trimmed arm excluding target months 2020M3-2020M8".
TRIM_FIRST_MONTH: Final[pd.Timestamp] = _month("2020-03")
TRIM_LAST_MONTH: Final[pd.Timestamp] = _month("2020-08")
#: PR-17.1: "Stratification by TARGET date primary, origin date secondary".
PRIMARY_BASIS: Final[Basis] = "target"
SECONDARY_BASIS: Final[Basis] = "origin"

#: Table cell for a statistic the sample cannot support (its ``reason`` says why).
NOT_ESTIMABLE: Final[str] = "not_estimable"
#: Table cell for a field that does not exist for an estimable row.
NOT_APPLICABLE: Final[str] = "not_applicable"
#: Table cell for a metric with no value: no rows, an undefined ratio, or
#: directional accuracy without ``prior_actuals``.
NOT_AVAILABLE: Final[str] = "not_available"

#: The ``period_note`` of every validation-period table row (D-102, ruling b;
#: PR-3.9, PR-18.5; Section 2 "Test origins" and PR-14.3 for the pooling rule).
VALIDATION_NOTE: Final[str] = (
    "validation period: these forecasts were used in tuning and exist only for the "
    "reduced validation matrix (PR-18.5); never pooled with test-period figures (Section 2; PR-14.3)"
)

_SOURCE: Final[str] = "abacus_core.reporting.stratified.compare_strata"

_STATISTIC_COLUMNS: Final[tuple[str, ...]] = (
    "period", "model_id", "case", "arm", "stratum_basis", "stratum", "sample", "horizon",
    "scope", "benchmark_id", "statistic", "role", "inference", "status", "reason",
    "signed_statistic", "p_value", "n_eff", "n_obs", "reference", "hac_lags", "verdict",
    "significant", "required_origins", "paired_observations", "sample_id", "period_note",
)
_METRIC_COLUMNS: Final[tuple[str, ...]] = (
    "period", "model_id", "case", "arm", "stratum_basis", "stratum", "sample", "horizon",
    "scope", "benchmark_id", "n_obs", "n_eff",
    "model_mase_median", "benchmark_mase_median", "model_mase_mean", "benchmark_mase_mean",
    "model_rmse", "benchmark_rmse", "model_mae", "benchmark_mae", "mae_ratio",
    "model_directional_accuracy", "benchmark_directional_accuracy", "period_note",
)


# --------------------------------------------------------------------------- #
# The three ruling switches
# --------------------------------------------------------------------------- #


class RulingPending(RuntimeError):
    """A code path was reached that depends on a field set to ``"unresolved"``."""


@dataclass(frozen=True, slots=True)
class Rulings:
    """Three switches, each defaulting to the ruling of 2026-11-24 (D-102).

    The module docstring describes the options of each. A field set to
    ``"unresolved"`` raises ``RulingPending`` where it matters.
    """

    trimmed_dm_hln: TrimmedDmHln = "not_estimable"
    validation_strata: ValidationStrata = "report_separately"
    stratum_refusal_owner: StratumRefusalOwner = "reporting_layer"

    def __post_init__(self) -> None:
        for name, alias in (
            ("trimmed_dm_hln", TrimmedDmHln),
            ("validation_strata", ValidationStrata),
            ("stratum_refusal_owner", StratumRefusalOwner),
        ):
            options: tuple[str, ...] = get_args(alias)
            value = getattr(self, name)
            if value not in options:
                raise ValueError(f"{name} must be one of {options}; got {value!r}")


def _pending(name: str, alias: object, reached_by: str) -> RulingPending:
    first, second = (option for option in get_args(alias) if option != _UNRESOLVED)
    return RulingPending(
        f"switch unresolved: Rulings.{name} is 'unresolved' and {reached_by} depends on it. "
        f"Choose {first!r} or {second!r}; the module docstring describes both."
    )


# --------------------------------------------------------------------------- #
# Records
# --------------------------------------------------------------------------- #


@dataclass(frozen=True, slots=True)
class PairMetrics:
    """The ``evaluation`` metrics for one pair, on that pair's own paired rows.

    ``n_obs`` equals the pair's ``paired_observations``. A metric with no value
    is ``None``, never zero: no paired rows, a ratio against a zero benchmark
    MAE, or directional accuracy without ``prior_actuals``.
    """

    benchmark_id: str
    n_obs: int
    n_eff: float | None
    model_rmse: float | None
    benchmark_rmse: float | None
    model_mae: float | None
    benchmark_mae: float | None
    mae_ratio: float | None
    model_directional_accuracy: float | None
    benchmark_directional_accuracy: float | None


@dataclass(frozen=True, slots=True)
class StratumReport:
    """One stratum at one horizon: the labelled output of one ``compare`` call.

    ``pairs`` are ``inference.compare``'s own records for the filtered frames.
    ``label`` names the basis, the window and the sample, and ``scope`` ends with
    it. This is not a ``BatteryReport`` and holds none, so
    ``inference.gating_verdict`` refuses it.
    """

    stratum: str
    basis: Basis
    trimmed: bool
    label: str
    model_id: str
    case: str
    arm: str
    period: Period
    horizon: int
    synthetic: bool
    alpha: float
    scope: str
    provenance: tuple[tuple[str, str], ...]
    pairs: tuple[PairReport, ...]
    metrics: tuple[PairMetrics, ...]


# --------------------------------------------------------------------------- #
# Target month and stratum membership
# --------------------------------------------------------------------------- #


def _origin_months(frame: pd.DataFrame) -> pd.PeriodIndex:
    """The origin column as calendar months; either month boundary is accepted."""
    series = frame["origin"]
    if not pd.api.types.is_datetime64_any_dtype(series.dtype) or series.dt.tz is not None:
        raise ValueError(f"column 'origin' must be timezone-naive datetime; got dtype {series.dtype}")
    if bool(series.isna().any()):
        raise ValueError("column 'origin' has null value(s)")
    origins = pd.DatetimeIndex(series)
    months = origins.to_period("M")
    on_boundary = (origins == months.to_timestamp()) | (origins == months.to_timestamp(how="end").normalize())
    if not bool(on_boundary.all()):
        position = int(np.flatnonzero(~on_boundary)[0])
        raise ValueError(
            f"origin {origins[position].isoformat()} is not a month boundary; an origin must be "
            "the first or the last day of its month"
        )
    return months


def _month_ordinals(months: pd.PeriodIndex) -> NDArray[np.int64]:
    """Each month as ``year * 12 + month - 1``, so adding ``h`` steps ``h`` months."""
    ordinals: NDArray[np.int64] = (
        months.year.to_numpy(dtype=np.int64) * 12 + months.month.to_numpy(dtype=np.int64) - 1
    )
    return ordinals


def _horizons(frame: pd.DataFrame) -> NDArray[np.int64]:
    series = frame["h"]
    dtype = series.dtype
    numeric = pd.api.types.is_integer_dtype(dtype) or pd.api.types.is_float_dtype(dtype)
    if numeric and not pd.api.types.is_bool_dtype(dtype) and not bool(series.isna().any()):
        values = series.to_numpy(dtype=np.float64)
        if bool(np.all(np.isfinite(values) & (values == np.rint(values)) & (values > 0))):
            integral: NDArray[np.int64] = values.astype(np.int64)
            return integral
    raise ValueError(f"column 'h' must hold positive integers; got dtype {dtype}")


def _target_months(frame: pd.DataFrame) -> pd.DatetimeIndex:
    missing = [column for column in ("origin", "h") if column not in frame.columns]
    if missing:
        raise ValueError(f"frame is missing column(s) {missing}; the target month needs 'origin' and 'h'")
    ordinals = _month_ordinals(_origin_months(frame)) + _horizons(frame)
    parts = pd.DataFrame({"year": ordinals // 12, "month": ordinals % 12 + 1, "day": 1})
    return pd.DatetimeIndex(pd.to_datetime(parts))


def with_target_month(frame: pd.DataFrame) -> pd.DataFrame:
    """A copy of ``frame`` with ``target_month``: the origin month plus ``h`` months.

    Works row by row, so a single-horizon forecast frame and a stacked
    multi-horizon panel are handled alike. ``target_month`` is the first day of
    the month. An origin may sit on either month boundary; a mid-month origin, a
    non-positive or non-integral ``h``, and a frame that already carries the
    column are refused.
    """
    if "target_month" in frame.columns:
        raise ValueError("frame already carries 'target_month'; it is derived here, never supplied")
    return frame.assign(target_month=_target_months(frame).to_numpy())


def stratum_rows(
    frame: pd.DataFrame, stratum: Stratum, *, basis: Basis, trimmed: bool,
) -> "pd.Series[bool]":
    """True for the rows of ``frame`` that belong to ``stratum``.

    ``basis`` picks the month the window is applied to: the target month
    (primary) or the origin month (secondary). ``trimmed`` also drops rows whose
    TARGET month lies in 2020M3 to 2020M8, on either basis, because PR-17.1
    defines the trim by target month.
    """
    if basis not in get_args(Basis):
        raise ValueError(f"basis must be 'target' or 'origin'; got {basis!r}")
    targets = _target_months(frame)
    months = targets if basis == "target" else _origin_months(frame).to_timestamp()
    keep = np.ones(len(frame), dtype=np.bool_)
    if stratum.first_month is not None:
        keep &= np.asarray(months >= stratum.first_month, dtype=np.bool_)
    if stratum.last_month is not None:
        keep &= np.asarray(months <= stratum.last_month, dtype=np.bool_)
    if trimmed:
        keep &= ~np.asarray((targets >= TRIM_FIRST_MONTH) & (targets <= TRIM_LAST_MONTH), dtype=np.bool_)
    return pd.Series(keep, index=frame.index, dtype=bool)


# --------------------------------------------------------------------------- #
# Stratified comparison
# --------------------------------------------------------------------------- #


def _label(stratum: Stratum, basis: Basis, trimmed: bool) -> str:
    return f"stratum={basis}:{stratum.name}/sample={'trimmed' if trimmed else 'full'}"


def _scoreable(frame: pd.DataFrame) -> pd.DataFrame:
    """Rows ``inference.compare`` counts as scoreable: finite, and ``scored`` if present."""
    keep = np.isfinite(frame["target_value"].to_numpy(dtype=np.float64)) & np.isfinite(
        frame["forecast"].to_numpy(dtype=np.float64)
    )
    if "scored" in frame.columns:
        keep &= frame["scored"].to_numpy(dtype=np.bool_)
    rows: pd.DataFrame = frame.loc[keep]
    return rows


def _keys(frame: pd.DataFrame) -> pd.MultiIndex:
    return pd.MultiIndex.from_arrays(
        [frame["fold_id"].to_numpy(dtype=np.int64), _month_ordinals(_origin_months(frame))]
    )


def _on_month_start(frame: pd.DataFrame) -> pd.DataFrame:
    """``frame`` with each origin moved to the first day of its month.

    ``inference.compare`` pairs a month-end origin with a month-start one;
    ``evaluation.ratio_vs_reference`` compares raw origins, so it is handed
    frames on one convention.
    """
    return frame.assign(origin=_origin_months(frame).to_timestamp().to_numpy())


def _finite_or_none(value: float) -> float | None:
    return float(value) if np.isfinite(value) else None


def _pair_metrics(
    model: pd.DataFrame,
    benchmark: pd.DataFrame,
    pair: PairReport,
    *,
    horizon: int,
    prior_actuals: Mapping[int, "pd.Series[float]"] | None,
) -> PairMetrics:
    """Call the ``evaluation`` metrics on the rows ``pair`` was computed from."""
    model_rows, benchmark_rows = _scoreable(model), _scoreable(benchmark)
    model_keys, benchmark_keys = _keys(model_rows), _keys(benchmark_rows)
    model_paired = model_rows.loc[model_keys.isin(benchmark_keys)]
    benchmark_paired = benchmark_rows.loc[benchmark_keys.isin(model_keys)]
    if not len(model_paired) == len(benchmark_paired) == pair.paired_observations:
        raise RuntimeError(
            f"benchmark {pair.benchmark_id!r} h={horizon}: the metric rows "
            f"({len(model_paired)}, {len(benchmark_paired)}) are not the "
            f"{pair.paired_observations} rows inference.compare paired"
        )
    if not len(model_paired):
        return PairMetrics(pair.benchmark_id, 0, None, None, None, None, None, None, None, None)
    model_accuracy: float | None = None
    benchmark_accuracy: float | None = None
    if prior_actuals is not None:
        model_accuracy = _finite_or_none(evaluation.directional_accuracy(model_paired, prior_actuals))
        benchmark_accuracy = _finite_or_none(evaluation.directional_accuracy(benchmark_paired, prior_actuals))
    return PairMetrics(
        benchmark_id=pair.benchmark_id,
        n_obs=len(model_paired),
        n_eff=evaluation.n_eff(model_paired, horizon),
        model_rmse=evaluation.rmse(model_paired),
        benchmark_rmse=evaluation.rmse(benchmark_paired),
        model_mae=evaluation.mae(model_paired),
        benchmark_mae=evaluation.mae(benchmark_paired),
        mae_ratio=_finite_or_none(
            evaluation.ratio_vs_reference(_on_month_start(model_paired), _on_month_start(benchmark_paired))
        ),
        model_directional_accuracy=model_accuracy,
        benchmark_directional_accuracy=benchmark_accuracy,
    )


def compare_strata(
    frames_by_horizon: Mapping[int, Mapping[str, pd.DataFrame]],
    *,
    required_origins_by_horizon: Mapping[int, pd.DataFrame],
    model_id: str,
    benchmarks: Sequence[str],
    mase_denominators: Mapping[tuple[int, int], float],
    period: Period,
    case: str,
    arm: str,
    strata: Sequence[Stratum] | None = None,
    basis: Basis = PRIMARY_BASIS,
    trimmed: bool = False,
    prior_actuals: Mapping[int, "pd.Series[float]"] | None = None,
    rulings: Rulings = Rulings(),
) -> tuple[StratumReport, ...]:
    """Run ``inference.compare`` once per horizon and stratum, and label each result.

    For every horizon (ascending) and every stratum (in the order given), the
    model frame, each benchmark frame and the required-origin design are cut to
    the stratum's rows and passed to ``inference.compare`` unchanged otherwise.
    The per-pair ``evaluation`` metrics are then computed on the same paired
    rows. A stratum with no rows is still reported: ``compare`` returns
    ``not_estimable`` records with reason ``zero_overlap``.

    Every argument other than ``strata``, ``basis``, ``trimmed``,
    ``prior_actuals`` and ``rulings`` means what it means to ``compare``, and
    ``compare`` validates it. One call covers one period; rows from two periods
    are never combined here.

    ``strata=None`` reports ``TARGET_STRATA`` on the full sample. On the trimmed
    arm it reports ``TRIMMED_ARM_STRATA`` on the target basis, and the whole
    sample with all three windows on the origin basis. Under the default ``rulings`` a
    validation-period call runs, and a trimmed call reports DM+HLN as
    ``inference.compare`` gives it, ``not_estimable`` where the trim leaves a
    hole. Raises ``RulingPending`` for a validation-period call when
    ``rulings.validation_strata`` is ``"unresolved"``, and for a trimmed call
    that includes a DM+HLN benchmark when ``rulings.trimmed_dm_hln`` is.
    """
    if strata is None:
        if not trimmed:
            strata = TARGET_STRATA
        elif basis == PRIMARY_BASIS:
            strata = TRIMMED_ARM_STRATA
        else:
            strata = (ALL_MONTHS,) + TARGET_STRATA
    selected = tuple(strata)
    if not selected:
        raise ValueError("strata must name at least one stratum")
    names = [stratum.name for stratum in selected]
    repeated = sorted({name for name in names if names.count(name) > 1})
    if repeated:
        raise ValueError(f"strata repeats the name(s) {repeated}")
    horizons = sorted(frames_by_horizon)
    if horizons != sorted(required_origins_by_horizon):
        raise ValueError(
            f"frames_by_horizon has horizons {horizons} but required_origins_by_horizon has "
            f"{sorted(required_origins_by_horizon)}"
        )

    if period == "validation":
        if rulings.validation_strata == _UNRESOLVED:
            raise _pending("validation_strata", ValidationStrata, "a validation-period stratum report")
        if rulings.validation_strata == "drop":
            raise ValueError(
                "validation_strata='drop': validation-period strata are not reported; "
                "stratify test-period rows only"
            )
    uses_dm_hln = any(
        "diebold_mariano_hln" in inference.DISPATCH.get(benchmark_id, ()) for benchmark_id in benchmarks
    )
    if trimmed and uses_dm_hln:
        if rulings.trimmed_dm_hln == _UNRESOLVED:
            raise _pending("trimmed_dm_hln", TrimmedDmHln, "the trimmed arm of a DM+HLN benchmark")
        if rulings.trimmed_dm_hln == "contiguous_segments":
            raise NotImplementedError(
                "trimmed_dm_hln='contiguous_segments' is not built; it needs a registered rule "
                "for how the two segments are reported"
            )

    reports: list[StratumReport] = []
    for horizon in horizons:
        frames = frames_by_horizon[horizon]
        required = required_origins_by_horizon[horizon]
        for stratum in selected:
            cut = {
                name: frame.loc[stratum_rows(frame, stratum, basis=basis, trimmed=trimmed)]
                for name, frame in frames.items()
            }
            battery = inference.compare(
                cut,
                model_id=model_id,
                benchmarks=benchmarks,
                horizon=horizon,
                mase_denominators=mase_denominators,
                required_origins=required.loc[stratum_rows(required, stratum, basis=basis, trimmed=trimmed)],
                period=period,
                case=case,
                arm=arm,
            )
            label = _label(stratum, basis, trimmed)
            provenance = dict(battery.provenance)
            provenance.update(
                scorer=provenance["source"],
                source=_SOURCE,
                stratum=stratum.name,
                stratum_basis=basis,
                sample="trimmed" if trimmed else "full",
            )
            reports.append(
                StratumReport(
                    stratum=stratum.name,
                    basis=basis,
                    trimmed=trimmed,
                    label=label,
                    model_id=battery.model_id,
                    case=battery.case,
                    arm=battery.arm,
                    period=battery.period,
                    horizon=battery.horizon,
                    synthetic=battery.synthetic,
                    alpha=battery.alpha,
                    scope=f"{battery.scope}/{label}",
                    provenance=tuple(sorted(provenance.items())),
                    pairs=battery.pairs,
                    metrics=tuple(
                        _pair_metrics(
                            cut[model_id], cut[pair.benchmark_id], pair,
                            horizon=horizon, prior_actuals=prior_actuals,
                        )
                        for pair in battery.pairs
                    ),
                )
            )
    return tuple(reports)


def as_battery_report(report: StratumReport, *, rulings: Rulings = Rulings()) -> BatteryReport:
    """The one place a stratum report could become a ``BatteryReport``. It never does.

    Whether this conversion may exist is the ``stratum_refusal_owner`` ruling.
    Under ``"reporting_layer"``, the ruled default, it is refused. Under
    ``"gate"`` it would be allowed once ``inference.gating_verdict`` refuses a
    stratum scope, which it does not do, so that option is not built.
    """
    if rulings.stratum_refusal_owner == _UNRESOLVED:
        raise _pending("stratum_refusal_owner", StratumRefusalOwner, "converting a stratum report")
    if rulings.stratum_refusal_owner == "reporting_layer":
        raise ValueError(
            f"a stratum report is never converted to a BatteryReport ({report.scope}); "
            "the gate reads the full sample only"
        )
    raise NotImplementedError(
        "stratum_refusal_owner='gate' is not built; inference.gating_verdict must first refuse "
        "a scope that carries a stratum label"
    )


# --------------------------------------------------------------------------- #
# Tables
# --------------------------------------------------------------------------- #


def _require_reports(reports: Sequence[StratumReport]) -> tuple[StratumReport, ...]:
    held = tuple(reports)
    if not held or not all(isinstance(report, StratumReport) for report in held):
        raise ValueError("reports must hold at least one StratumReport and nothing else")
    periods = sorted({report.period for report in held})
    if len(periods) > 1:
        raise ValueError(
            f"reports mix the periods {periods}; a table holds one period, and validation "
            "is never pooled with test (PR-14.3)"
        )
    return held


def _identity(report: StratumReport) -> dict[str, object]:
    return {
        "period": report.period,
        "model_id": report.model_id,
        "case": report.case,
        "arm": report.arm,
        "stratum_basis": report.basis,
        "stratum": report.stratum,
        "sample": "trimmed" if report.trimmed else "full",
        "horizon": report.horizon,
        "scope": report.scope,
        "period_note": VALIDATION_NOTE if report.period == "validation" else NOT_APPLICABLE,
    }


def statistics_table(reports: Sequence[StratumReport]) -> pd.DataFrame:
    """One row per significance statistic, with ``n_eff`` in the column beside ``p_value``.

    An estimable statistic without an ``n_eff`` and a not-estimable statistic
    without a ``reason`` are both refused, so every row either carries its
    effective sample size or says why there is no statistic (PR-15.5, PR-16.6).
    ``inference`` reads ``inferential`` at h = 1, 3, 6 and ``descriptive`` at
    h = 12. Missing values stay ``None`` here; ``render_table`` spells them out.

    The reports must share one period. ``period_note`` is ``VALIDATION_NOTE`` on
    a validation-period table and ``not_applicable`` otherwise.
    """
    rows: list[dict[str, object]] = []
    for report in _require_reports(reports):
        for pair in report.pairs:
            for record in pair.statistics:
                where = f"{report.scope} {pair.benchmark_id} {record.statistic}"
                if record.status == "estimable" and record.n_eff is None:
                    raise ValueError(f"{where} is estimable but carries no n_eff")
                if record.status != "estimable" and not record.reason:
                    raise ValueError(f"{where} is not estimable but carries no reason")
                rows.append(
                    _identity(report)
                    | {
                        "benchmark_id": pair.benchmark_id,
                        "statistic": record.statistic,
                        "role": record.role,
                        "inference": (
                            "descriptive" if report.horizon in inference.DESCRIPTIVE_HORIZONS
                            else "inferential"
                        ),
                        "status": record.status,
                        "reason": record.reason,
                        "signed_statistic": record.signed_statistic,
                        "p_value": record.p_value,
                        "n_eff": record.n_eff,
                        "n_obs": record.n_obs,
                        "reference": record.reference,
                        "hac_lags": record.hac_lags,
                        "verdict": record.verdict,
                        "significant": record.significant,
                        "required_origins": pair.required_origins,
                        "paired_observations": pair.paired_observations,
                        "sample_id": pair.sample_id,
                    }
                )
    return pd.DataFrame(rows, columns=list(_STATISTIC_COLUMNS), dtype=object)


def metrics_table(reports: Sequence[StratumReport]) -> pd.DataFrame:
    """One row per pair: the pair-bound MASE from ``compare`` and the ``evaluation`` metrics.

    One period per table, with ``period_note`` as in ``statistics_table``.
    """
    rows: list[dict[str, object]] = []
    for report in _require_reports(reports):
        for pair, metrics in zip(report.pairs, report.metrics, strict=True):
            rows.append(
                _identity(report)
                | {
                    "benchmark_id": pair.benchmark_id,
                    "n_obs": metrics.n_obs,
                    "n_eff": metrics.n_eff,
                    "model_mase_median": pair.model_mase_median,
                    "benchmark_mase_median": pair.benchmark_mase_median,
                    "model_mase_mean": pair.model_mase_mean,
                    "benchmark_mase_mean": pair.benchmark_mase_mean,
                    "model_rmse": metrics.model_rmse,
                    "benchmark_rmse": metrics.benchmark_rmse,
                    "model_mae": metrics.model_mae,
                    "benchmark_mae": metrics.benchmark_mae,
                    "mae_ratio": metrics.mae_ratio,
                    "model_directional_accuracy": metrics.model_directional_accuracy,
                    "benchmark_directional_accuracy": metrics.benchmark_directional_accuracy,
                }
            )
    return pd.DataFrame(rows, columns=list(_METRIC_COLUMNS), dtype=object)


def render_table(table: pd.DataFrame) -> pd.DataFrame:
    """``table`` as text with no blank cell.

    A missing value is ``None``, NaN or empty text. In a statistics table it
    reads ``not_estimable`` on a not-estimable row and ``not_applicable`` on an
    estimable one (for example the ``reason`` of an estimable statistic). In a
    metrics table it reads ``not_available``. An infinite number is refused.
    """
    has_status = "status" in table.columns
    rendered: dict[str, list[str]] = {str(column): [] for column in table.columns}
    for _, row in table.iterrows():
        if not has_status:
            missing = NOT_AVAILABLE
        else:
            missing = NOT_ESTIMABLE if row["status"] == "not_estimable" else NOT_APPLICABLE
        for column in table.columns:
            value = row[column]
            if isinstance(value, float) and np.isinf(value):
                raise ValueError(f"column {column!r} holds an infinite value; a table reports finite numbers")
            absent = value is None or (isinstance(value, str) and not value) or (isinstance(value, float) and np.isnan(value))
            rendered[str(column)].append(missing if absent else str(value))
    return pd.DataFrame(rendered, index=table.index, dtype=object)


def write_table(table: pd.DataFrame, path: str | Path) -> None:
    """Write ``render_table(table)`` to a new CSV file; an existing file is never overwritten."""
    target = Path(path)
    if target.exists():
        raise FileExistsError(f"refusing to overwrite {target}")
    render_table(table).to_csv(target, index=False, lineterminator="\n")
