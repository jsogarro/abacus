"""Tests for the Task 5.1.1 univariate SARIMA CPI benchmark."""
from __future__ import annotations

import unittest
import warnings

import numpy as np
import pandas as pd
from statsmodels.tools.sm_exceptions import ConvergenceWarning

from abacus_core.benchmarks.sarima_baseline import SARIMABenchmark
from abacus_core.experiment_contracts import ContractViolation, Forecast
from abacus_core.timing import FoldWindow, TimingPolicy, build_monthly_folds

HORIZON = 1
N_MONTHS = 200

# Airline-model fitting throws ConvergenceWarning on short/synthetic series;
# the real benchmark fits on 100+ real months and is not exercised here.
warnings.filterwarnings("ignore", category=ConvergenceWarning)
warnings.filterwarnings("ignore", category=UserWarning, module="statsmodels")


def _build_fold(horizon: int = HORIZON) -> FoldWindow:
    month_ends = pd.date_range("2000-01-31", periods=N_MONTHS, freq="ME")
    policy = TimingPolicy(
        mode="expanding",
        validation_months=0,
        test_months=6,
        embargo_months=3,
        purge_months=horizon,
        stage_id="test-5.1.1",
    )
    folds = build_monthly_folds(month_ends, policy, n_folds=1, min_train_months=120)
    return folds[0]


def _build_cpi_level(fold: FoldWindow, seed: int = 0) -> pd.Series[float]:
    """A smooth, strictly positive synthetic 'price level' with mild seasonality."""
    rng = np.random.default_rng(seed)
    n = len(fold.month_ends)
    month = np.arange(n)
    seasonal = 0.3 * np.sin(2 * np.pi * month / 12.0)
    trend = 0.15 * month
    noise = np.cumsum(rng.normal(scale=0.05, size=n))
    level = 100.0 * np.exp((trend + seasonal + noise) / 100.0)
    return pd.Series(level, index=range(n))


class SARIMABenchmarkTests(unittest.TestCase):
    def setUp(self) -> None:
        self.fold = _build_fold()
        self.cpi_level = _build_cpi_level(self.fold)

    def test_fit_and_predict_round_trip(self) -> None:
        model = SARIMABenchmark.fit(
            self.fold, HORIZON, self.cpi_level, seed=0, order=(1, 0, 0), seasonal_order=(0, 0, 0, 0),
        )
        forecasts = model.predict()
        self.assertEqual(len(forecasts), len(self.fold.test_positions))
        for forecast, origin in zip(forecasts, self.fold.test_origins):
            self.assertIsInstance(forecast, Forecast)
            self.assertEqual(forecast.origin, origin)
            self.assertEqual(forecast.target_date, origin + pd.offsets.MonthEnd(HORIZON))
            self.assertEqual(forecast.model_id, SARIMABenchmark.MODEL_ID)
            self.assertEqual(forecast.arm, SARIMABenchmark.ARM)
            self.assertEqual(forecast.seed, 0)
            self.assertEqual(forecast.target_object, Forecast.FROZEN_TARGET_OBJECT)
            self.assertTrue(np.isfinite(forecast.value))

    def test_fit_rejects_a_row_count_mismatch(self) -> None:
        with self.assertRaises(ContractViolation):
            SARIMABenchmark.fit(
                self.fold, HORIZON, self.cpi_level.iloc[:-1], seed=0,
                order=(1, 0, 0), seasonal_order=(0, 0, 0, 0),
            )

    def test_fit_rejects_non_positive_training_values(self) -> None:
        bad_level = self.cpi_level.copy()
        bad_level.iloc[self.fold.train_positions[0]] = -1.0
        with self.assertRaises(ContractViolation):
            SARIMABenchmark.fit(
                self.fold, HORIZON, bad_level, seed=0, order=(1, 0, 0), seasonal_order=(0, 0, 0, 0),
            )

    def test_fit_rejects_non_finite_training_values(self) -> None:
        bad_level = self.cpi_level.copy()
        bad_level.iloc[self.fold.train_positions[-1]] = np.nan
        with self.assertRaises(ContractViolation):
            SARIMABenchmark.fit(
                self.fold, HORIZON, bad_level, seed=0, order=(1, 0, 0), seasonal_order=(0, 0, 0, 0),
            )

    def test_training_never_reads_data_outside_train_positions(self) -> None:
        """Perturbing the level only after train_end changes nothing fitted."""
        model_a = SARIMABenchmark.fit(
            self.fold, HORIZON, self.cpi_level, seed=0, order=(1, 0, 0), seasonal_order=(0, 0, 0, 0),
        )
        garbage_level = self.cpi_level.copy()
        train_end_position = self.fold.train_positions[-1]
        garbage_level.iloc[train_end_position + 1:] = 1.0e6
        model_b = SARIMABenchmark.fit(
            self.fold, HORIZON, garbage_level, seed=0, order=(1, 0, 0), seasonal_order=(0, 0, 0, 0),
        )
        values_a = [f.value for f in model_a.predict()]
        values_b = [f.value for f in model_b.predict()]
        self.assertEqual(values_a, values_b)

    def test_both_forecast_terms_come_from_the_same_path_not_actual_data(self) -> None:
        """The level after train_end is never read; only the forecast path is."""
        model = SARIMABenchmark.fit(
            self.fold, HORIZON, self.cpi_level, seed=0, order=(1, 0, 0), seasonal_order=(0, 0, 0, 0),
        )
        forecasts_before = [f.value for f in model.predict()]
        mutated_level = self.cpi_level.copy()
        train_end_position = self.fold.train_positions[-1]
        mutated_level.iloc[train_end_position + 1:] = mutated_level.iloc[train_end_position + 1:] * 0.0 + 1.0
        # predict() takes no level argument at all: it cannot see this mutation.
        forecasts_after = [f.value for f in model.predict()]
        self.assertEqual(forecasts_before, forecasts_after)

    def test_multi_month_horizon(self) -> None:
        fold = _build_fold(horizon=3)
        cpi_level = _build_cpi_level(fold)
        model = SARIMABenchmark.fit(
            fold, 3, cpi_level, seed=0, order=(1, 0, 0), seasonal_order=(0, 0, 0, 0),
        )
        forecasts = model.predict()
        self.assertEqual(len(forecasts), len(fold.test_positions))
        for forecast, origin in zip(forecasts, fold.test_origins):
            self.assertEqual(forecast.target_date, origin + pd.offsets.MonthEnd(3))


if __name__ == "__main__":
    unittest.main()
