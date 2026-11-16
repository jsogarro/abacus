"""Tests for src/abacus_core/benchmarks/bridge_baseline.py (Task 5.1.3 / 6a.2.4 registry B1-B6)."""
from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from abacus_core.benchmarks.bridge_baseline import (
    DEFAULT_AR_LAGS, DEFAULT_MARKET_LAG_COUNT, MARKET_SERIES, bridge_benchmark, bridge_origin_design,
)
from abacus_core.timing import FoldWindow, TimingPolicy, build_monthly_folds

POLICIES = {"CPIAUCNS": {"L_s": 1}, "GASREGW": {"L_s": 1}, "DCOILWTICO": {"L_s": 1}}
FIRST_VINTAGES = {series: pd.Timestamp("1990-01-31") for series in POLICIES}
#: The fake monthly_history_asof below ignores this, but bridge_origin_design indexes it eagerly.
EVENTS_BY_SERIES = {series: pd.DataFrame() for series in POLICIES}


def _wide_history(n_months: int, start: str = "2000-01-31") -> pd.DataFrame:
    """A continuous monthly PeriodIndex history: CPI trends up, market series are i.i.d."""
    index = pd.period_range(pd.Timestamp(start).to_period("M"), periods=n_months, freq="M")
    rng = np.random.default_rng(0)
    cpi = 100.0 * np.exp(np.cumsum(rng.normal(scale=0.002, size=n_months)))
    gas = rng.normal(loc=3.0, scale=0.1, size=n_months)
    oil = rng.normal(loc=70.0, scale=2.0, size=n_months)
    return pd.DataFrame({"CPIAUCNS": cpi, "GASREGW": gas, "DCOILWTICO": oil}, index=index)


def _fake_monthly_history_asof(history):
    """A stand-in for the notebook's real-time reader: ignores asof/fallback, no vintage proxy flags."""
    def reader(events_by_series, asof, policies, first_vintages, fallback):
        return history, pd.DataFrame(columns=["vintage_proxy"])
    return reader


class BridgeOriginDesignTests(unittest.TestCase):
    def setUp(self):
        self.history = _wide_history(36)
        self.reader = _fake_monthly_history_asof(self.history)

    def test_default_configuration_matches_the_original_single_lag_design(self):
        origin = pd.Timestamp("2001-06-30")
        row, proxy_used = bridge_origin_design(
            origin, DEFAULT_AR_LAGS, events_by_series=EVENTS_BY_SERIES, policies=POLICIES,
            first_vintages=FIRST_VINTAGES, monthly_history_asof=self.reader,
            market_lag_count=DEFAULT_MARKET_LAG_COUNT,
        )
        self.assertFalse(proxy_used)
        self.assertEqual(set(row), {"constant", "cpi_change_lag_0", "cpi_change_lag_1",
                                     "cpi_change_lag_2", "GASREGW_lag0", "DCOILWTICO_lag0"})
        self.assertEqual(row["constant"], 1.0)

    def test_market_lag_count_three_adds_two_more_lags_per_market_series(self):
        origin = pd.Timestamp("2001-06-30")
        row, _ = bridge_origin_design(
            origin, DEFAULT_AR_LAGS, events_by_series=EVENTS_BY_SERIES, policies=POLICIES,
            first_vintages=FIRST_VINTAGES, monthly_history_asof=self.reader, market_lag_count=3,
        )
        for series in MARKET_SERIES:
            self.assertIn(f"{series}_lag0", row)
            self.assertIn(f"{series}_lag1", row)
            self.assertIn(f"{series}_lag2", row)
        # Each lag reads a distinct (earlier) reference month, so the three values differ
        # whenever the underlying series does (true here by construction - i.i.d. noise).
        gas_values = [row["GASREGW_lag0"], row["GASREGW_lag1"], row["GASREGW_lag2"]]
        self.assertEqual(len(set(gas_values)), 3)

    def test_ar_lags_controls_which_cpi_change_columns_appear(self):
        origin = pd.Timestamp("2001-06-30")
        row, _ = bridge_origin_design(
            origin, (0, 5), events_by_series=EVENTS_BY_SERIES, policies=POLICIES,
            first_vintages=FIRST_VINTAGES, monthly_history_asof=self.reader,
        )
        self.assertEqual(
            {key for key in row if key.startswith("cpi_change_lag_")},
            {"cpi_change_lag_0", "cpi_change_lag_5"},
        )

    def test_rejects_duplicate_or_negative_ar_lags(self):
        origin = pd.Timestamp("2001-06-30")
        for bad_lags in ((0, 0), (-1,), ()):
            with self.subTest(bad_lags):
                with self.assertRaises(ValueError):
                    bridge_origin_design(
                        origin, bad_lags, events_by_series=EVENTS_BY_SERIES, policies=POLICIES,
                        first_vintages=FIRST_VINTAGES, monthly_history_asof=self.reader,
                    )

    def test_rejects_non_positive_market_lag_count(self):
        origin = pd.Timestamp("2001-06-30")
        for bad_count in (0, -1):
            with self.subTest(bad_count):
                with self.assertRaises(ValueError):
                    bridge_origin_design(
                        origin, DEFAULT_AR_LAGS, events_by_series=EVENTS_BY_SERIES, policies=POLICIES,
                        first_vintages=FIRST_VINTAGES, monthly_history_asof=self.reader,
                        market_lag_count=bad_count,
                    )

    def test_empty_history_returns_an_all_nan_row(self):
        empty_reader = _fake_monthly_history_asof(pd.DataFrame(columns=["CPIAUCNS", "GASREGW", "DCOILWTICO"]))
        row, proxy_used = bridge_origin_design(
            pd.Timestamp("2001-06-30"), DEFAULT_AR_LAGS, events_by_series=EVENTS_BY_SERIES, policies=POLICIES,
            first_vintages=FIRST_VINTAGES, monthly_history_asof=empty_reader,
        )
        self.assertFalse(proxy_used)
        self.assertTrue(all(np.isnan(value) for key, value in row.items() if key != "constant"))


def _fold(n_months, *, test_months=3, purge_months=1, embargo_months=3) -> FoldWindow:
    month_ends = pd.date_range("2000-01-31", periods=n_months, freq="ME")
    policy = TimingPolicy(
        mode="expanding", validation_months=0, test_months=test_months,
        embargo_months=embargo_months, purge_months=purge_months, stage_id="test-bridge",
    )
    folds = build_monthly_folds(month_ends, policy, n_folds=1, min_train_months=24)
    return folds[0]


class BridgeBenchmarkTests(unittest.TestCase):
    def setUp(self):
        self.horizon = 1
        self.fold = _fold(40, test_months=3, purge_months=self.horizon)
        self.history = _wide_history(40)
        self.reader = _fake_monthly_history_asof(self.history)
        grid = pd.DatetimeIndex(self.fold.month_ends)
        origins = grid
        target_value = 1200.0 * np.diff(np.log(self.history["CPIAUCNS"].to_numpy()), prepend=np.nan)
        self.target_frames = {
            self.horizon: pd.DataFrame({
                "origin": origins,
                "target_value": target_value,
                "target_known_at": origins + pd.Timedelta(days=1),
            }),
        }

    def test_produces_one_row_per_test_origin_with_a_status(self):
        output = bridge_benchmark(
            self.target_frames, {self.horizon: [self.fold]},
            events_by_series=EVENTS_BY_SERIES, policies=POLICIES, first_vintages=FIRST_VINTAGES,
            monthly_history_asof=self.reader,
        )
        frame = output[self.horizon]
        self.assertEqual(len(frame), len(self.fold.test_positions))
        self.assertTrue(set(frame["status"]).issubset(
            {"predicted", "missing_predictors", "rank_deficient_training", "insufficient_training"}))
        self.assertEqual(set(frame.columns), {
            "fold_id", "horizon_m", "origin", "target_value", "bridge_forecast",
            "training_rows", "training_proxy_rows", "predictor_proxy_used", "status",
        })

    def test_market_lag_count_three_still_produces_one_row_per_origin(self):
        output = bridge_benchmark(
            self.target_frames, {self.horizon: [self.fold]},
            events_by_series=EVENTS_BY_SERIES, policies=POLICIES, first_vintages=FIRST_VINTAGES,
            monthly_history_asof=self.reader, market_lag_count=3,
        )
        self.assertEqual(len(output[self.horizon]), len(self.fold.test_positions))

    def test_duplicate_target_origins_raise(self):
        duplicated = {self.horizon: pd.concat([self.target_frames[self.horizon]] * 2, ignore_index=True)}
        with self.assertRaisesRegex(ValueError, "Duplicate target origins"):
            bridge_benchmark(
                duplicated, {self.horizon: [self.fold]},
                events_by_series=EVENTS_BY_SERIES, policies=POLICIES, first_vintages=FIRST_VINTAGES,
                monthly_history_asof=self.reader,
            )


if __name__ == "__main__":
    unittest.main()
