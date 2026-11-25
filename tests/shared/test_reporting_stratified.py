"""Tests for src/abacus_core/reporting/stratified.py: Task 6b.2.5's reporting layer.

Synthetic frames only. Every expectation is recomputed inside the test, either
from the registered text (PR-17.1's windows, PR-15.5's n_eff) or by calling
``inference.compare`` and the ``evaluation`` metrics directly on rows filtered
by hand, so a second scorer hiding in the layer would show up as a difference.
Every refusal is checked by its message, not only by its type.
"""
from __future__ import annotations

import dataclasses
import tempfile
import unittest
from pathlib import Path
from typing import Final
from unittest import mock

import numpy as np
import pandas as pd

from abacus_core import evaluation, inference
from abacus_core.reporting import stratified

_MODEL_ID: Final[str] = "stgnn"
_FIRST_ORIGIN: Final[str] = "2005-01-01"
_ORIGIN_COUNT: Final[int] = 240  # 2005-01 .. 2024-12, twenty 12-month folds
_GW_ONLY: Final[tuple[str, ...]] = ("matched_random_walk", "atkeson_ohanian")


def _design(horizon: int, *, month_end: bool = False) -> pd.DataFrame:
    """One synthetic target per monthly origin; a fold is one calendar year."""
    origins = pd.date_range(_FIRST_ORIGIN, periods=_ORIGIN_COUNT, freq="MS")
    positions = np.arange(_ORIGIN_COUNT, dtype=np.float64)
    frame = pd.DataFrame(
        {
            "fold_id": (origins.year - origins.year[0]).astype(np.int64),
            "h": np.full(_ORIGIN_COUNT, horizon, dtype=np.int64),
            "origin": origins + pd.offsets.MonthEnd(0) if month_end else origins,
            "target_value": np.sin(positions / 5.0) + 0.01 * horizon,
        }
    )
    return frame


def _inputs(
    horizon: int, benchmarks: tuple[str, ...],
) -> tuple[dict[str, pd.DataFrame], pd.DataFrame, dict[tuple[int, int], float]]:
    """Model errors are the smaller ones; every benchmark gets its own phase."""
    base = _design(horizon)
    rng = np.random.default_rng(20261121 + horizon)
    target = base["target_value"].to_numpy(dtype=np.float64)
    frames = {_MODEL_ID: base.assign(forecast=target + 0.2 * rng.standard_normal(len(base)))}
    for benchmark_id in benchmarks:
        frames[benchmark_id] = base.assign(forecast=target + 0.6 * rng.standard_normal(len(base)))
    required = base.loc[:, ["fold_id", "h", "origin"]].copy()
    denominators = {(int(fold), horizon): 1.0 + 0.1 * int(fold) for fold in base["fold_id"].unique()}
    return frames, required, denominators


def _run(
    horizons: tuple[int, ...] = (6,),
    benchmarks: tuple[str, ...] = _GW_ONLY,
    **overrides: object,
) -> tuple[stratified.StratumReport, ...]:
    frames_by_horizon = {}
    required_by_horizon = {}
    denominators: dict[tuple[int, int], float] = {}
    for horizon in horizons:
        frames, required, scales = _inputs(horizon, benchmarks)
        frames_by_horizon[horizon] = frames
        required_by_horizon[horizon] = required
        denominators.update(scales)
    arguments: dict[str, object] = {
        "required_origins_by_horizon": required_by_horizon,
        "model_id": _MODEL_ID,
        "benchmarks": benchmarks,
        "mase_denominators": denominators,
        "period": "synthetic",
        "case": "full_pool",
        "arm": "arm1",
    }
    arguments.update(overrides)
    return stratified.compare_strata(frames_by_horizon, **arguments)  # type: ignore[arg-type]


def _hand_filter(frame: pd.DataFrame, first: str, last: str, horizon: int) -> pd.DataFrame:
    """Rows whose target month, origin plus h months, lies in [first, last]."""
    target = (pd.PeriodIndex(frame["origin"], freq="M") + horizon).to_timestamp()
    return frame.loc[(target >= pd.Timestamp(first)) & (target <= pd.Timestamp(last))]


class TargetMonthTests(unittest.TestCase):
    def test_target_month_is_origin_plus_h_months_on_a_stacked_panel(self) -> None:
        panel = pd.DataFrame(
            {
                "model_id": "stgnn",
                "h": [1, 3, 6, 12, 12],
                "origin": pd.to_datetime(
                    ["2019-12-01", "2019-12-31", "2020-02-29", "2019-03-01", "2024-12-31"]
                ),
            }
        )
        out = stratified.with_target_month(panel)
        expected = pd.to_datetime(["2020-01-01", "2020-03-01", "2020-08-01", "2020-03-01", "2025-12-01"])
        self.assertEqual(list(out["target_month"]), list(expected))
        self.assertNotIn("target_month", panel.columns)
        self.assertEqual(list(out.columns), ["model_id", "h", "origin", "target_month"])

    def test_month_start_and_month_end_origins_give_one_target_month(self) -> None:
        start = stratified.with_target_month(_design(6))["target_month"]
        end = stratified.with_target_month(_design(6, month_end=True))["target_month"]
        self.assertTrue(start.equals(end))

    def test_a_month_end_origin_lands_in_the_month_of_origin_plus_h_month_ends(self) -> None:
        origin = pd.Timestamp("2020-02-29")
        month_end_target = origin + pd.offsets.MonthEnd(6)
        frame = pd.DataFrame({"h": [6], "origin": [origin]})
        target = stratified.with_target_month(frame)["target_month"].iloc[0]
        self.assertEqual(target, month_end_target.to_period("M").to_timestamp())

    def test_refusals(self) -> None:
        good = _design(6).head(3)
        cases = {
            "missing column(s) ['h']": good.drop(columns="h"),
            "is not a month boundary": good.assign(origin=good["origin"] + pd.Timedelta(days=14)),
            "column 'h' must hold positive integers": good.assign(h=0),
            "already carries 'target_month'": good.assign(target_month=good["origin"]),
            "column 'origin' must be timezone-naive datetime": good.assign(
                origin=good["origin"].dt.tz_localize("UTC")
            ),
            "column 'origin' has null value(s)": good.assign(origin=pd.NaT),
        }
        for message, frame in cases.items():
            with self.subTest(message=message):
                with self.assertRaises(ValueError) as caught:
                    stratified.with_target_month(frame)
                self.assertIn(message, str(caught.exception))
        with self.assertRaises(ValueError) as caught:
            stratified.with_target_month(good.assign(h=1.5))
        self.assertIn("column 'h' must hold positive integers", str(caught.exception))


class ConstantTests(unittest.TestCase):
    def test_target_strata_are_the_registered_windows(self) -> None:
        got = [
            (s.name, s.first_month.strftime("%Y-%m"), s.last_month.strftime("%Y-%m"))
            for s in stratified.TARGET_STRATA
        ]
        self.assertEqual(
            got,
            [
                ("2000-2007", "2000-01", "2007-12"),
                ("2008-2019", "2008-01", "2019-12"),
                ("2020-2025", "2020-01", "2025-12"),
            ],
        )

    def test_strata_are_contiguous_and_disjoint(self) -> None:
        for earlier, later in zip(stratified.TARGET_STRATA, stratified.TARGET_STRATA[1:]):
            self.assertEqual(earlier.last_month + pd.DateOffset(months=1), later.first_month)

    def test_trim_window_is_2020m3_to_2020m8(self) -> None:
        self.assertEqual(stratified.TRIM_FIRST_MONTH, pd.Timestamp("2020-03-01"))
        self.assertEqual(stratified.TRIM_LAST_MONTH, pd.Timestamp("2020-08-01"))

    def test_primary_basis_is_the_target_date(self) -> None:
        self.assertEqual(stratified.PRIMARY_BASIS, "target")
        self.assertEqual(stratified.SECONDARY_BASIS, "origin")

    def test_a_stratum_refuses_a_reversed_or_mid_month_window(self) -> None:
        with self.assertRaises(ValueError) as caught:
            stratified.Stratum("bad", pd.Timestamp("2020-01-01"), pd.Timestamp("2019-12-01"))
        self.assertIn("first_month is after last_month", str(caught.exception))
        with self.assertRaises(ValueError) as caught:
            stratified.Stratum("bad", pd.Timestamp("2020-01-15"), pd.Timestamp("2020-12-01"))
        self.assertIn("must be the first day of a month", str(caught.exception))
        with self.assertRaises(ValueError) as caught:
            stratified.Stratum("a/b", None, None)
        self.assertIn("name must be non-empty text without '/' or '='", str(caught.exception))


class StratumRowsTests(unittest.TestCase):
    def test_target_strata_partition_the_rows(self) -> None:
        frame = _design(12)
        masks = [
            stratified.stratum_rows(frame, stratum, basis="target", trimmed=False).to_numpy()
            for stratum in stratified.TARGET_STRATA
        ]
        counts = np.sum(masks, axis=0)
        target = stratified.with_target_month(frame)["target_month"]
        inside = ((target >= "2000-01-01") & (target <= "2025-12-01")).to_numpy()
        self.assertTrue(np.array_equal(counts, inside.astype(int)))
        self.assertEqual(int(counts.max()), 1)

    def test_h12_puts_target_and_origin_strata_a_year_apart(self) -> None:
        frame = _design(12)
        stratum = stratified.TARGET_STRATA[1]
        by_target = frame.loc[stratified.stratum_rows(frame, stratum, basis="target", trimmed=False)]
        by_origin = frame.loc[stratified.stratum_rows(frame, stratum, basis="origin", trimmed=False)]
        self.assertEqual(by_target["origin"].min(), pd.Timestamp("2007-01-01"))
        self.assertEqual(by_target["origin"].max(), pd.Timestamp("2018-12-01"))
        self.assertEqual(by_origin["origin"].min(), pd.Timestamp("2008-01-01"))
        self.assertEqual(by_origin["origin"].max(), pd.Timestamp("2019-12-01"))

    def test_trim_removes_exactly_the_six_target_months_on_either_basis(self) -> None:
        frame = _design(6)
        for basis in ("target", "origin"):
            with self.subTest(basis=basis):
                full = stratified.stratum_rows(frame, stratified.ALL_MONTHS, basis=basis, trimmed=False)
                trimmed = stratified.stratum_rows(frame, stratified.ALL_MONTHS, basis=basis, trimmed=True)
                dropped = frame.loc[full & ~trimmed]
                # Target months 2020-03..2020-08 at h=6 are origins 2019-09..2020-02.
                self.assertEqual(
                    list(dropped["origin"]), list(pd.date_range("2019-09-01", periods=6, freq="MS"))
                )
                self.assertEqual(int(full.sum()), _ORIGIN_COUNT)

    def test_unknown_basis_is_refused(self) -> None:
        with self.assertRaises(ValueError) as caught:
            stratified.stratum_rows(_design(6), stratified.ALL_MONTHS, basis="release", trimmed=False)  # type: ignore[arg-type]
        self.assertIn("basis must be 'target' or 'origin'", str(caught.exception))


class CompareStrataTests(unittest.TestCase):
    def test_compare_is_called_once_per_horizon_and_stratum(self) -> None:
        with mock.patch.object(
            stratified.inference, "compare", wraps=inference.compare,
        ) as spy:
            reports = _run(horizons=(1, 6))
        self.assertEqual(spy.call_count, 2 * len(stratified.TARGET_STRATA))
        self.assertEqual(len(reports), spy.call_count)
        seen = [(call.kwargs["horizon"], len(call.kwargs["required_origins"])) for call in spy.call_args_list]
        # 2005-01..2024-12 origins: h=1 targets 2005-02..2025-01, h=6 targets 2005-07..2025-06.
        self.assertEqual(seen, [(1, 35), (1, 144), (1, 61), (6, 30), (6, 144), (6, 66)])

    def test_pairs_equal_a_direct_compare_on_hand_filtered_frames(self) -> None:
        frames, required, denominators = _inputs(6, ("sarima",) + _GW_ONLY)
        report = next(
            r for r in _run(benchmarks=("sarima",) + _GW_ONLY) if r.stratum == "2008-2019"
        )
        direct = inference.compare(
            {name: _hand_filter(frame, "2008-01-01", "2019-12-01", 6) for name, frame in frames.items()},
            model_id=_MODEL_ID,
            benchmarks=("sarima",) + _GW_ONLY,
            horizon=6,
            mase_denominators=denominators,
            required_origins=_hand_filter(required, "2008-01-01", "2019-12-01", 6),
            period="synthetic",
            case="full_pool",
            arm="arm1",
        )
        self.assertEqual(report.pairs, direct.pairs)
        self.assertEqual(report.pairs[0].paired_observations, 144)

    def test_metrics_are_the_evaluation_functions_on_the_paired_rows(self) -> None:
        frames, required, denominators = _inputs(6, _GW_ONLY)
        benchmark_id = _GW_ONLY[0]
        frames[benchmark_id].loc[frames[benchmark_id]["origin"] == "2010-06-01", "forecast"] = np.nan
        prior = {6: pd.Series(
            np.cos(np.arange(300) / 7.0), index=pd.date_range("2003-01-31", periods=300, freq="ME"),
        )}
        month_end = {
            name: frame.assign(origin=frame["origin"] + pd.offsets.MonthEnd(0))
            for name, frame in frames.items()
        }
        reports = stratified.compare_strata(
            {6: month_end},
            required_origins_by_horizon={6: required},
            model_id=_MODEL_ID,
            benchmarks=_GW_ONLY,
            mase_denominators=denominators,
            period="synthetic",
            case="full_pool",
            arm="arm1",
            prior_actuals=prior,
        )
        report = next(r for r in reports if r.stratum == "2008-2019")
        metrics = report.metrics[0]
        keep = lambda frame: _hand_filter(frame, "2008-01-01", "2019-12-01", 6).loc[  # noqa: E731
            lambda rows: rows["origin"].dt.to_period("M") != pd.Period("2010-06")
        ]
        model_rows, benchmark_rows = keep(month_end[_MODEL_ID]), keep(month_end[benchmark_id])
        self.assertEqual(metrics.benchmark_id, benchmark_id)
        self.assertEqual(metrics.n_obs, 143)
        self.assertEqual(metrics.n_obs, report.pairs[0].paired_observations)
        self.assertEqual(metrics.n_eff, 143 / 6)
        self.assertEqual(metrics.model_rmse, evaluation.rmse(model_rows))
        self.assertEqual(metrics.benchmark_rmse, evaluation.rmse(benchmark_rows))
        self.assertEqual(metrics.model_mae, evaluation.mae(model_rows))
        self.assertEqual(metrics.benchmark_mae, evaluation.mae(benchmark_rows))
        self.assertEqual(metrics.mae_ratio, evaluation.ratio_vs_reference(model_rows, benchmark_rows))
        self.assertEqual(
            metrics.model_directional_accuracy, evaluation.directional_accuracy(model_rows, prior),
        )
        self.assertEqual(
            metrics.benchmark_directional_accuracy, evaluation.directional_accuracy(benchmark_rows, prior),
        )
        self.assertGreater(metrics.benchmark_rmse, metrics.model_rmse)

    def test_directional_accuracy_is_absent_without_prior_actuals(self) -> None:
        metrics = _run()[0].metrics[0]
        self.assertIsNone(metrics.model_directional_accuracy)
        self.assertIsNone(metrics.benchmark_directional_accuracy)

    def test_every_statistic_carries_n_eff_equal_to_paired_rows_over_h(self) -> None:
        for report in _run(horizons=(1, 3, 6, 12)):
            for pair in report.pairs:
                for record in pair.statistics:
                    with self.subTest(label=report.label, h=report.horizon):
                        if record.status == "estimable":
                            self.assertEqual(record.n_eff, pair.paired_observations / report.horizon)
                        else:
                            # A short stratum can be refused by inference; it then says why.
                            self.assertIsNone(record.n_eff)
                            self.assertTrue(record.reason)
                        if report.stratum == "2008-2019":
                            self.assertEqual(record.status, "estimable")

    def test_h12_stays_descriptive_inside_a_stratum(self) -> None:
        for report in _run(horizons=(12,)):
            for pair in report.pairs:
                for record in pair.statistics:
                    self.assertIn(record.verdict, ("descriptive", "not_estimable"))
                    self.assertIsNone(record.significant)
                    if report.stratum == "2008-2019":
                        self.assertEqual(record.verdict, "descriptive")
                        self.assertIsNotNone(record.p_value)

    def test_an_empty_stratum_is_reported_not_skipped(self) -> None:
        early = stratified.Stratum("1990-1999", pd.Timestamp("1990-01-01"), pd.Timestamp("1999-12-01"))
        (report,) = _run(strata=(early,))
        self.assertEqual(len(report.pairs), len(_GW_ONLY))
        for pair, metrics in zip(report.pairs, report.metrics):
            self.assertEqual(pair.required_origins, 0)
            self.assertEqual(pair.statistics[0].status, "not_estimable")
            self.assertEqual(pair.statistics[0].reason, "zero_overlap")
            self.assertEqual(metrics.n_obs, 0)
            self.assertIsNone(metrics.model_rmse)
            self.assertIsNone(metrics.n_eff)

    def test_inputs_are_not_mutated_and_the_full_report_is_unchanged(self) -> None:
        frames, required, denominators = _inputs(6, _GW_ONLY)
        arguments = dict(
            model_id=_MODEL_ID, benchmarks=_GW_ONLY, horizon=6, mase_denominators=denominators,
            required_origins=required, period="synthetic", case="full_pool", arm="arm1",
        )
        before = inference.compare(frames, **arguments)  # type: ignore[arg-type]
        copies = {name: frame.copy() for name, frame in frames.items()}
        stratified.compare_strata(
            {6: frames}, required_origins_by_horizon={6: required}, model_id=_MODEL_ID,
            benchmarks=_GW_ONLY, mase_denominators=denominators, period="synthetic",
            case="full_pool", arm="arm1",
        )
        for name, frame in frames.items():
            pd.testing.assert_frame_equal(frame, copies[name])
        self.assertEqual(inference.compare(frames, **arguments), before)  # type: ignore[arg-type]

    def test_horizon_keys_must_match(self) -> None:
        frames, required, denominators = _inputs(6, _GW_ONLY)
        with self.assertRaises(ValueError) as caught:
            stratified.compare_strata(
                {6: frames}, required_origins_by_horizon={3: required}, model_id=_MODEL_ID,
                benchmarks=_GW_ONLY, mase_denominators=denominators, period="synthetic",
                case="full_pool", arm="arm1",
            )
        self.assertIn("frames_by_horizon has horizons [6] but required_origins_by_horizon has [3]", str(caught.exception))

    def test_an_empty_or_repeated_strata_list_is_refused(self) -> None:
        with self.assertRaises(ValueError) as caught:
            _run(strata=())
        self.assertIn("strata must name at least one stratum", str(caught.exception))
        with self.assertRaises(ValueError) as caught:
            _run(strata=(stratified.ALL_MONTHS, stratified.ALL_MONTHS))
        self.assertIn("strata repeats the name(s) ['all']", str(caught.exception))


class LabelTests(unittest.TestCase):
    def test_every_report_carries_its_label_in_scope_and_provenance(self) -> None:
        reports = _run(horizons=(1, 6))
        for report in reports:
            with self.subTest(label=report.label, h=report.horizon):
                self.assertEqual(report.label, f"stratum=target:{report.stratum}/sample=full")
                self.assertEqual(
                    report.scope, f"synthetic/full_pool/arm1/h={report.horizon}/{report.label}",
                )
                provenance = dict(report.provenance)
                self.assertEqual(provenance["stratum"], report.stratum)
                self.assertEqual(provenance["stratum_basis"], "target")
                self.assertEqual(provenance["sample"], "full")
                self.assertEqual(provenance["source"], "abacus_core.reporting.stratified.compare_strata")
        self.assertEqual(len({report.scope for report in reports}), len(reports))

    def test_basis_and_trim_change_the_label(self) -> None:
        labels = {
            _run(strata=(stratified.ALL_MONTHS,), basis=basis, trimmed=trimmed)[0].label
            for basis in ("target", "origin")
            for trimmed in (False, True)
        }
        self.assertEqual(
            labels,
            {
                "stratum=target:all/sample=full", "stratum=target:all/sample=trimmed",
                "stratum=origin:all/sample=full", "stratum=origin:all/sample=trimmed",
            },
        )


class GateRefusalTests(unittest.TestCase):
    def _six(self) -> tuple[str, ...]:
        return inference.mandatory_benchmarks()

    def test_gating_verdict_refuses_a_labelled_stratum_report(self) -> None:
        six = self._six()
        frames, required, denominators = _inputs(6, six)
        arguments = dict(
            model_id=_MODEL_ID, benchmarks=six, mase_denominators=denominators,
            period="synthetic", case="full_pool", arm="arm1",
        )
        # Control: the unlabelled full report over the same rows is a gate input.
        full = inference.compare(frames, horizon=6, required_origins=required, **arguments)  # type: ignore[arg-type]
        self.assertIn(inference.gating_verdict(full).status, ("pass", "fail", "not_established"))

        (report,) = stratified.compare_strata(
            {6: frames}, required_origins_by_horizon={6: required},
            strata=(stratified.ALL_MONTHS,), **arguments,  # type: ignore[arg-type]
        )
        # Same rows, same six benchmarks, same h: only the label differs.
        self.assertEqual(report.pairs, full.pairs)
        with self.assertRaises(ValueError) as caught:
            inference.gating_verdict(report)  # type: ignore[arg-type]
        self.assertEqual(str(caught.exception), "gating_verdict requires a BatteryReport")

    def test_a_stratum_report_holds_no_battery_report(self) -> None:
        self.assertFalse(issubclass(stratified.StratumReport, inference.BatteryReport))
        for report in _run():
            for field in dataclasses.fields(report):
                self.assertNotIsInstance(getattr(report, field.name), inference.BatteryReport)
        self.assertNotIn(
            "mandatory_benchmarks", {field.name for field in dataclasses.fields(stratified.StratumReport)},
        )


class RulingSwitchTests(unittest.TestCase):
    def test_every_ruling_defaults_to_the_value_ruled_on_2026_11_24(self) -> None:
        rulings = stratified.Rulings()
        self.assertEqual(
            (rulings.trimmed_dm_hln, rulings.validation_strata, rulings.stratum_refusal_owner),
            ("not_estimable", "report_separately", "reporting_layer"),
        )

    def test_every_field_can_still_be_set_to_any_of_its_options(self) -> None:
        for name, options in (
            ("trimmed_dm_hln", ("unresolved", "not_estimable", "contiguous_segments")),
            ("validation_strata", ("unresolved", "report_separately", "drop")),
            ("stratum_refusal_owner", ("unresolved", "reporting_layer", "gate")),
        ):
            for option in options:
                with self.subTest(field=name, option=option):
                    self.assertEqual(getattr(stratified.Rulings(**{name: option}), name), option)

    def test_an_unknown_option_is_refused(self) -> None:
        with self.assertRaises(ValueError) as caught:
            stratified.Rulings(trimmed_dm_hln="compress")  # type: ignore[arg-type]
        self.assertIn(
            "trimmed_dm_hln must be one of ('unresolved', 'not_estimable', 'contiguous_segments')",
            str(caught.exception),
        )

    def test_trimmed_arm_with_dm_hln_stops_when_set_to_unresolved(self) -> None:
        with self.assertRaises(stratified.RulingPending) as caught:
            _run(
                benchmarks=("xgboost",), trimmed=True,
                rulings=stratified.Rulings(trimmed_dm_hln="unresolved"),
            )
        message = str(caught.exception)
        self.assertIn("switch unresolved: Rulings.trimmed_dm_hln is 'unresolved'", message)
        self.assertIn("'not_estimable'", message)
        self.assertIn("'contiguous_segments'", message)

    def test_trimmed_arm_without_dm_hln_does_not_read_the_switch(self) -> None:
        reports = _run(
            benchmarks=_GW_ONLY, trimmed=True, rulings=stratified.Rulings(trimmed_dm_hln="unresolved"),
        )
        self.assertEqual({report.trimmed for report in reports}, {True})

    def test_full_arm_with_dm_hln_does_not_read_the_switch(self) -> None:
        reports = _run(benchmarks=("xgboost",), rulings=stratified.Rulings(trimmed_dm_hln="unresolved"))
        names = {record.statistic for record in reports[0].pairs[0].statistics}
        self.assertIn("diebold_mariano_hln", names)

    def test_the_default_trimmed_arm_reports_dm_hln_as_the_irregular_sample(self) -> None:
        reports = _run(benchmarks=("xgboost",), trimmed=True, strata=stratified.TARGET_STRATA)
        by_stratum = {report.stratum: report for report in reports}
        cut = {r.statistic: r for r in by_stratum["2020-2025"].pairs[0].statistics}
        self.assertEqual(cut["diebold_mariano_hln"].status, "not_estimable")
        self.assertEqual(cut["diebold_mariano_hln"].reason, "irregular_hln_sample")
        self.assertIsNone(cut["diebold_mariano_hln"].n_eff)
        self.assertEqual(cut["giacomini_white"].status, "estimable")
        self.assertEqual(by_stratum["2020-2025"].pairs[0].calendar_gap_count, 6)
        # A stratum the trim does not touch keeps a regular sample.
        whole = {r.statistic: r for r in by_stratum["2008-2019"].pairs[0].statistics}
        self.assertEqual(whole["diebold_mariano_hln"].status, "estimable")

    def test_contiguous_segments_option_is_not_built(self) -> None:
        with self.assertRaises(NotImplementedError) as caught:
            _run(
                benchmarks=("xgboost",), trimmed=True,
                rulings=stratified.Rulings(trimmed_dm_hln="contiguous_segments"),
            )
        self.assertIn("trimmed_dm_hln='contiguous_segments' is not built", str(caught.exception))

    def test_validation_period_stops_when_set_to_unresolved(self) -> None:
        with self.assertRaises(stratified.RulingPending) as caught:
            _run(period="validation", rulings=stratified.Rulings(validation_strata="unresolved"))
        message = str(caught.exception)
        self.assertIn("validation_strata", message)
        self.assertIn("'report_separately'", message)
        self.assertIn("'drop'", message)

    def test_the_default_reports_validation_strata_under_the_validation_label(self) -> None:
        reports = _run(period="validation")
        self.assertEqual({report.period for report in reports}, {"validation"})
        self.assertTrue(all(report.scope.startswith("validation/") for report in reports))

    def test_drop_refuses_a_validation_report(self) -> None:
        with self.assertRaises(ValueError) as caught:
            _run(period="validation", rulings=stratified.Rulings(validation_strata="drop"))
        self.assertIn("validation_strata='drop': validation-period strata are not reported", str(caught.exception))

    def test_test_period_does_not_read_the_validation_switch(self) -> None:
        reports = _run(period="test", rulings=stratified.Rulings(validation_strata="unresolved"))
        self.assertEqual({report.period for report in reports}, {"test"})
        self.assertEqual({report.synthetic for report in reports}, {False})

    def test_converting_to_a_battery_report_is_refused_under_every_option(self) -> None:
        report = _run()[0]
        with self.assertRaises(ValueError) as refused:
            stratified.as_battery_report(report)
        self.assertIn("a stratum report is never converted to a BatteryReport", str(refused.exception))
        with self.assertRaises(stratified.RulingPending) as caught:
            stratified.as_battery_report(
                report, rulings=stratified.Rulings(stratum_refusal_owner="unresolved"),
            )
        message = str(caught.exception)
        self.assertIn("stratum_refusal_owner", message)
        self.assertIn("'reporting_layer'", message)
        self.assertIn("'gate'", message)
        with self.assertRaises(NotImplementedError) as unbuilt:
            stratified.as_battery_report(
                report, rulings=stratified.Rulings(stratum_refusal_owner="gate"),
            )
        self.assertIn("stratum_refusal_owner='gate' is not built", str(unbuilt.exception))


class TrimmedArmDefaultTests(unittest.TestCase):
    """Ruling (d): the trim applies to the whole sample, and 2020-25 is also shown trimmed."""

    def test_trimmed_arm_strata_are_the_whole_sample_and_2020_2025(self) -> None:
        whole, late = stratified.TRIMMED_ARM_STRATA
        self.assertEqual((whole.name, whole.first_month, whole.last_month), ("all", None, None))
        self.assertEqual(
            (late.name, late.first_month, late.last_month),
            ("2020-2025", pd.Timestamp("2020-01-01"), pd.Timestamp("2025-12-01")),
        )

    def test_a_trimmed_call_defaults_to_the_trimmed_arm_strata(self) -> None:
        reports = _run(trimmed=True)
        self.assertEqual([report.stratum for report in reports], ["all", "2020-2025"])
        self.assertEqual({report.trimmed for report in reports}, {True})
        whole = reports[0].pairs[0]
        self.assertEqual(whole.required_origins, _ORIGIN_COUNT - 6)
        self.assertEqual(whole.calendar_gap_count, 6)

    def test_a_full_call_defaults_to_the_registered_windows(self) -> None:
        reports = _run()
        self.assertEqual(
            [report.stratum for report in reports], [stratum.name for stratum in stratified.TARGET_STRATA],
        )
        self.assertEqual({report.trimmed for report in reports}, {False})

    def test_the_two_earlier_windows_are_identical_trimmed_and_full(self) -> None:
        early = stratified.TARGET_STRATA[:2]
        full = _run(strata=early)
        trimmed = _run(strata=early, trimmed=True)
        self.assertEqual([report.pairs for report in trimmed], [report.pairs for report in full])
        self.assertEqual([report.metrics for report in trimmed], [report.metrics for report in full])
        late = stratified.TARGET_STRATA[2:]
        self.assertNotEqual(_run(strata=late, trimmed=True)[0].pairs, _run(strata=late)[0].pairs)

    def test_on_the_origin_basis_the_trim_reaches_the_2008_2019_window(self) -> None:
        middle = stratified.TARGET_STRATA[1:2]
        full = _run(strata=middle, basis="origin")[0].pairs[0]
        trimmed = _run(strata=middle, basis="origin", trimmed=True)[0].pairs[0]
        # Origins 2019-09 to 2019-12 have h=6 targets in 2020M3 to 2020M6.
        self.assertEqual(full.required_origins - trimmed.required_origins, 4)

    def test_a_trimmed_origin_basis_call_defaults_to_the_whole_sample_and_every_window(self) -> None:
        reports = _run(trimmed=True, basis="origin")
        self.assertEqual(
            [report.stratum for report in reports], ["all", "2000-2007", "2008-2019", "2020-2025"],
        )
        self.assertEqual({(report.basis, report.trimmed) for report in reports}, {("origin", True)})

    def test_the_caller_can_still_trim_any_stratum(self) -> None:
        reports = _run(strata=stratified.TARGET_STRATA, trimmed=True)
        self.assertEqual(
            [report.stratum for report in reports], [stratum.name for stratum in stratified.TARGET_STRATA],
        )


class ValidationNoteTests(unittest.TestCase):
    """Ruling (b): a validation table says what its forecasts are."""

    def test_the_note_says_tuning_and_the_reduced_validation_matrix(self) -> None:
        self.assertIn("used in tuning", stratified.VALIDATION_NOTE)
        self.assertIn("exist only for the reduced validation matrix", stratified.VALIDATION_NOTE)
        self.assertTrue(stratified.VALIDATION_NOTE.isascii())

    def test_every_row_of_a_validation_table_carries_the_note(self) -> None:
        reports = _run(period="validation")
        for build in (stratified.statistics_table, stratified.metrics_table):
            with self.subTest(table=build.__name__):
                table = build(reports)
                self.assertEqual(table.columns[-1], "period_note")
                self.assertEqual(set(table["period"]), {"validation"})
                self.assertEqual(set(table["period_note"]), {stratified.VALIDATION_NOTE})
                rendered = stratified.render_table(table)
                self.assertEqual(set(rendered["period_note"]), {stratified.VALIDATION_NOTE})

    def test_the_note_survives_the_written_file(self) -> None:
        table = stratified.statistics_table(_run(period="validation"))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "validation.csv"
            stratified.write_table(table, path)
            back = pd.read_csv(path, dtype=str, keep_default_na=False)
        self.assertEqual(set(back["period_note"]), {stratified.VALIDATION_NOTE})

    def test_a_test_or_synthetic_table_carries_no_validation_note(self) -> None:
        for period in ("test", "synthetic"):
            for build in (stratified.statistics_table, stratified.metrics_table):
                with self.subTest(period=period, table=build.__name__):
                    table = build(_run(period=period))
                    self.assertEqual(set(table["period_note"]), {"not_applicable"})

    def test_a_table_refuses_reports_from_two_periods(self) -> None:
        mixed = _run(period="validation") + _run(period="test")
        for build in (stratified.statistics_table, stratified.metrics_table):
            with self.subTest(table=build.__name__):
                with self.assertRaises(ValueError) as caught:
                    build(mixed)
                self.assertIn(
                    "reports mix the periods ['test', 'validation']; a table holds one period",
                    str(caught.exception),
                )


class TableTests(unittest.TestCase):
    def _reports(self) -> tuple[stratified.StratumReport, ...]:
        early = stratified.Stratum("1990-1999", pd.Timestamp("1990-01-01"), pd.Timestamp("1999-12-01"))
        return _run(
            horizons=(6, 12), benchmarks=("xgboost", "sarima"), trimmed=True,
            strata=stratified.TARGET_STRATA + (early,),
        )

    def test_one_row_per_statistic_with_n_eff_beside_it(self) -> None:
        reports = self._reports()
        table = stratified.statistics_table(reports)
        expected_rows = sum(len(pair.statistics) for report in reports for pair in report.pairs)
        self.assertEqual(len(table), expected_rows)
        self.assertEqual(expected_rows, 2 * 4 * 4)
        columns = list(table.columns)
        self.assertEqual(columns.index("n_eff"), columns.index("p_value") + 1)
        estimable = table.loc[table["status"] == "estimable"]
        self.assertTrue(np.isfinite(estimable["n_eff"].to_numpy(dtype=float)).all())
        self.assertTrue(
            np.array_equal(
                estimable["n_eff"].to_numpy(dtype=float),
                estimable["n_obs"].to_numpy(dtype=float) / estimable["horizon"].to_numpy(dtype=float),
            )
        )
        self.assertEqual(set(table.loc[table["horizon"] == 12, "inference"]), {"descriptive"})
        self.assertEqual(set(table.loc[table["horizon"] == 6, "inference"]), {"inferential"})
        self.assertEqual(set(table["sample"]), {"trimmed"})

    def test_not_estimable_rows_are_explicit(self) -> None:
        table = stratified.statistics_table(self._reports())
        missing = table.loc[table["status"] == "not_estimable"]
        self.assertLessEqual({"zero_overlap", "irregular_hln_sample"}, set(missing["reason"]))
        rendered = stratified.render_table(table)
        cells = rendered.loc[missing.index, ["signed_statistic", "p_value", "n_eff"]]
        self.assertEqual(set(cells.to_numpy().ravel()), {"not_estimable"})
        self.assertFalse((rendered == "").to_numpy().any())
        self.assertFalse(rendered.isna().to_numpy().any())
        self.assertNotIn("nan", set(rendered.to_numpy().ravel()))

    def test_an_estimable_statistic_without_n_eff_is_refused(self) -> None:
        report = _run()[0]
        pair = report.pairs[0]
        broken = dataclasses.replace(
            report,
            pairs=(dataclasses.replace(
                pair, statistics=(dataclasses.replace(pair.statistics[0], n_eff=None),),
            ),) + report.pairs[1:],
        )
        with self.assertRaises(ValueError) as caught:
            stratified.statistics_table((broken,))
        self.assertIn("is estimable but carries no n_eff", str(caught.exception))

    def test_a_not_estimable_statistic_without_a_reason_is_refused(self) -> None:
        early = stratified.Stratum("1990-1999", pd.Timestamp("1990-01-01"), pd.Timestamp("1999-12-01"))
        (report,) = _run(strata=(early,))
        pair = report.pairs[0]
        broken = dataclasses.replace(
            report,
            pairs=(dataclasses.replace(
                pair, statistics=(dataclasses.replace(pair.statistics[0], reason=None),),
            ),) + report.pairs[1:],
        )
        with self.assertRaises(ValueError) as caught:
            stratified.statistics_table((broken,))
        self.assertIn("is not estimable but carries no reason", str(caught.exception))

    def test_metrics_table_has_one_row_per_pair(self) -> None:
        reports = self._reports()
        table = stratified.metrics_table(reports)
        self.assertEqual(len(table), sum(len(report.pairs) for report in reports))
        first = table.iloc[0]
        pair = reports[0].pairs[0]
        self.assertEqual(first["model_mase_median"], pair.model_mase_median)
        self.assertEqual(first["benchmark_mase_mean"], pair.benchmark_mase_mean)
        self.assertEqual(first["model_rmse"], reports[0].metrics[0].model_rmse)
        rendered = stratified.render_table(table)
        empty = rendered.loc[rendered["stratum"] == "1990-1999"]
        self.assertEqual(set(empty["model_rmse"]), {"not_available"})
        self.assertEqual(set(empty["n_eff"]), {"not_available"})
        self.assertFalse((rendered == "").to_numpy().any())

    def test_write_table_round_trips_and_refuses_to_overwrite(self) -> None:
        table = stratified.statistics_table(self._reports())
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "strata.csv"
            stratified.write_table(table, path)
            back = pd.read_csv(path, dtype=str, keep_default_na=False)
            self.assertEqual(list(back.columns), list(table.columns))
            self.assertEqual(len(back), len(table))
            self.assertFalse((back == "").to_numpy().any())
            self.assertEqual(
                float(back.loc[0, "n_eff"]), float(table.loc[0, "n_eff"]),
            )
            with self.assertRaises(FileExistsError) as caught:
                stratified.write_table(table, path)
            self.assertIn("refusing to overwrite", str(caught.exception))

    def test_an_empty_report_list_is_refused(self) -> None:
        with self.assertRaises(ValueError) as caught:
            stratified.statistics_table(())
        self.assertIn("reports must hold at least one StratumReport", str(caught.exception))


class PairedRowTests(unittest.TestCase):
    """The cut, the required design and the metric rows, each against a hand computation."""

    def _compare(
        self, frames: dict[str, pd.DataFrame], required: pd.DataFrame,
        denominators: dict[tuple[int, int], float], horizon: int = 6,
    ) -> inference.BatteryReport:
        return inference.compare(
            frames, model_id=_MODEL_ID, benchmarks=_GW_ONLY, horizon=horizon,
            mase_denominators=denominators, required_origins=required,
            period="synthetic", case="full_pool", arm="arm1",
        )

    def _strata(
        self, frames: dict[str, pd.DataFrame], required: pd.DataFrame,
        denominators: dict[tuple[int, int], float], **overrides: object,
    ) -> tuple[stratified.StratumReport, ...]:
        arguments: dict[str, object] = {
            "required_origins_by_horizon": {6: required}, "model_id": _MODEL_ID,
            "benchmarks": _GW_ONLY, "mase_denominators": denominators,
            "period": "synthetic", "case": "full_pool", "arm": "arm1",
        }
        arguments.update(overrides)
        return stratified.compare_strata({6: frames}, **arguments)  # type: ignore[arg-type]

    def test_origin_basis_cuts_the_registered_windows_by_origin_month(self) -> None:
        frames, required, denominators = _inputs(6, _GW_ONLY)
        reports = _run(basis="origin")
        self.assertEqual([r.pairs[0].required_origins for r in reports], [36, 144, 60])
        for report, window in zip(reports, stratified.TARGET_STRATA, strict=True):
            def cut(frame: pd.DataFrame) -> pd.DataFrame:
                return frame.loc[(frame["origin"] >= window.first_month) & (frame["origin"] <= window.last_month)]
            direct = self._compare({name: cut(frame) for name, frame in frames.items()}, cut(required), denominators)
            self.assertEqual(report.pairs, direct.pairs)

    def test_the_trim_is_applied_to_the_required_design_too(self) -> None:
        frames, required, denominators = _inputs(6, _GW_ONLY)
        (report,) = _run(strata=(stratified.TARGET_STRATA[2],), trimmed=True)

        def cut(frame: pd.DataFrame) -> pd.DataFrame:
            window = _hand_filter(frame, "2020-01-01", "2025-12-01", 6)
            hole = _hand_filter(frame, "2020-03-01", "2020-08-01", 6)
            return window.loc[~window.index.isin(hole.index)]

        direct = self._compare({name: cut(frame) for name, frame in frames.items()}, cut(required), denominators)
        self.assertEqual(report.pairs, direct.pairs)
        for pair in report.pairs:
            self.assertEqual(pair.required_origins, 60)
            self.assertEqual(pair.paired_observations, 60)
            self.assertEqual(pair.missing_model_keys, 0)
            self.assertEqual(pair.missing_fold_ids, ())

    def test_an_unscored_finite_row_is_left_out_of_the_metrics(self) -> None:
        frames, required, denominators = _inputs(6, _GW_ONLY)
        scored = np.ones(len(required), dtype=np.bool_)
        dropped = 60  # origin 2010-01, target 2010-07: inside 2008-2019
        scored[dropped] = False
        frames[_MODEL_ID] = frames[_MODEL_ID].assign(scored=scored)
        report = self._strata(frames, required, denominators)[1]
        window = _hand_filter(frames[_MODEL_ID], "2008-01-01", "2019-12-01", 6)
        kept = window.loc[window["scored"]]
        self.assertEqual(len(kept), 143)
        for pair, metrics in zip(report.pairs, report.metrics, strict=True):
            self.assertEqual(pair.paired_observations, 143)
            self.assertEqual(metrics.n_obs, 143)
            self.assertEqual(metrics.model_rmse, evaluation.rmse(kept))
            benchmark = _hand_filter(frames[pair.benchmark_id], "2008-01-01", "2019-12-01", 6)
            self.assertEqual(metrics.benchmark_mae, evaluation.mae(benchmark.drop(index=dropped)))

    def test_metric_rows_that_differ_from_the_paired_rows_are_refused(self) -> None:
        frames, required, denominators = _inputs(6, _GW_ONLY)
        real = inference.compare

        def miscounting(*args: object, **kwargs: object) -> inference.BatteryReport:
            report = real(*args, **kwargs)  # type: ignore[arg-type]
            pairs = tuple(
                dataclasses.replace(pair, paired_observations=pair.paired_observations - 1)
                for pair in report.pairs
            )
            return dataclasses.replace(report, pairs=pairs)

        with mock.patch.object(inference, "compare", side_effect=miscounting):
            with self.assertRaises(RuntimeError) as caught:
                self._strata(frames, required, denominators)
        self.assertRegex(
            str(caught.exception),
            r"the metric rows \(30, 30\) are not the 29 rows inference.compare paired",
        )

    def test_model_and_benchmark_may_sit_on_different_month_boundaries(self) -> None:
        frames, required, denominators = _inputs(6, _GW_ONLY)
        month_end = frames[_MODEL_ID]["origin"] + pd.offsets.MonthEnd(0)
        mixed = dict(frames)
        mixed[_MODEL_ID] = frames[_MODEL_ID].assign(origin=month_end)
        same = self._strata(frames, required, denominators)
        moved = self._strata(mixed, required, denominators)
        self.assertEqual([r.metrics for r in moved], [r.metrics for r in same])
        self.assertEqual([r.pairs for r in moved], [r.pairs for r in same])
        self.assertIsNotNone(moved[1].metrics[0].mae_ratio)


class RenderingTests(unittest.TestCase):
    def test_significant_is_the_record_value_and_false_is_written_as_false(self) -> None:
        reports = _run(horizons=(6, 12))
        table = stratified.statistics_table(reports)
        records = [record for report in reports for pair in report.pairs for record in pair.statistics]
        self.assertEqual(list(table["significant"]), [record.significant for record in records])
        self.assertIn(True, set(table["significant"]))
        estimable = table.index[table["status"] == "estimable"][0]
        table.loc[estimable, "significant"] = False
        self.assertEqual(stratified.render_table(table).loc[estimable, "significant"], "False")

    def test_metrics_table_n_eff_is_paired_rows_over_h(self) -> None:
        table = stratified.metrics_table(_run(horizons=(6,)))
        self.assertEqual(list(table["n_eff"]), [n_obs / 6 for n_obs in table["n_obs"]])
        self.assertTrue(all(value > 0 for value in table["n_eff"]))

    def test_empty_text_is_spelled_out_and_an_infinite_number_is_refused(self) -> None:
        table = stratified.statistics_table(_run())
        table.loc[0, "reason"] = ""
        self.assertEqual(stratified.render_table(table).loc[0, "reason"], stratified.NOT_APPLICABLE)
        table.loc[0, "p_value"] = float("inf")
        with self.assertRaises(ValueError) as caught:
            stratified.render_table(table)
        self.assertEqual(
            str(caught.exception),
            "column 'p_value' holds an infinite value; a table reports finite numbers",
        )

    def test_a_stratum_bound_must_be_a_timestamp(self) -> None:
        with self.assertRaises(ValueError) as caught:
            stratified.Stratum("x", "2020-01-01", None)  # type: ignore[arg-type]
        self.assertEqual(
            str(caught.exception),
            "stratum 'x': first_month must be the first day of a month; got '2020-01-01'",
        )


if __name__ == "__main__":
    unittest.main()
