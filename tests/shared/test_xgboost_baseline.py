"""Tests for the Task 5.2.1 full-pool XGBoost CPI benchmark."""
from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from abacus_core.benchmarks.xgboost_baseline import (
    DEFAULT_XGBOOST_PARAMS,
    FullPoolXGBoostBenchmark,
)
from abacus_core.experiment_contracts import ContractViolation, Forecast, last_label_eligible_origin
from abacus_core.timing import FoldWindow, TimingPolicy, build_monthly_folds

HORIZON = 1
N_MONTHS = 40


def _build_fold() -> FoldWindow:
    """One expanding fold, purge == horizon, so train_end is the eligible bound."""
    month_ends = pd.date_range("2000-01-31", periods=N_MONTHS, freq="ME")
    policy = TimingPolicy(
        mode="expanding",
        validation_months=0,
        test_months=4,
        embargo_months=3,
        purge_months=HORIZON,
        stage_id="test-5.2.1",
    )
    folds = build_monthly_folds(month_ends, policy, n_folds=1, min_train_months=20)
    return folds[0]


def _build_features_and_target(fold: FoldWindow, seed: int = 0) -> tuple[pd.DataFrame, pd.Series]:
    rng = np.random.default_rng(seed)
    n = len(fold.month_ends)
    features = pd.DataFrame(
        {"A__lag0": rng.normal(size=n), "B__lag0": rng.normal(size=n), "sin_1": rng.normal(size=n)},
        index=range(n),
    )
    target = pd.Series(2.0 * features["A__lag0"].to_numpy() + 0.1 * rng.normal(size=n), index=range(n))
    return features, target


def _known_at(fold: FoldWindow) -> pd.Series:
    """Every label published a day after its origin, so none postdates ``test_start``."""
    return pd.Series(pd.DatetimeIndex(fold.month_ends) + pd.Timedelta(days=1), index=range(len(fold.month_ends)))


def _build_short_purge_fold(horizon: int, purge_months: int) -> FoldWindow:
    """purge < horizon, so last_label_eligible_origin excludes train_positions' own tail."""
    month_ends = pd.date_range("2000-01-31", periods=N_MONTHS, freq="ME")
    policy = TimingPolicy(
        mode="expanding",
        validation_months=0,
        test_months=4,
        embargo_months=3,
        purge_months=purge_months,
        stage_id="test-5.2.1-short-purge",
    )
    folds = build_monthly_folds(month_ends, policy, n_folds=1, min_train_months=20)
    return folds[0]


class FullPoolXGBoostBenchmarkTests(unittest.TestCase):
    def setUp(self) -> None:
        self.fold = _build_fold()
        self.features, self.target = _build_features_and_target(self.fold)
        self.known_at = _known_at(self.fold)

    def test_fit_and_predict_round_trip(self) -> None:
        model = FullPoolXGBoostBenchmark.fit(self.fold, HORIZON, self.features, self.target, self.known_at, seed=0)
        forecasts = model.predict(self.features)
        self.assertEqual(len(forecasts), len(self.fold.test_positions))
        for forecast, origin in zip(forecasts, self.fold.test_origins):
            self.assertIsInstance(forecast, Forecast)
            self.assertEqual(forecast.origin, origin)
            self.assertEqual(forecast.target_date, origin + pd.offsets.MonthEnd(HORIZON))
            self.assertEqual(forecast.model_id, FullPoolXGBoostBenchmark.MODEL_ID)
            self.assertEqual(forecast.arm, FullPoolXGBoostBenchmark.ARM)
            self.assertEqual(forecast.seed, 0)
            self.assertEqual(forecast.target_object, Forecast.FROZEN_TARGET_OBJECT)
            self.assertTrue(np.isfinite(forecast.value))

    def test_same_seed_is_reproducible(self) -> None:
        first = FullPoolXGBoostBenchmark.fit(self.fold, HORIZON, self.features, self.target, self.known_at, seed=7)
        second = FullPoolXGBoostBenchmark.fit(self.fold, HORIZON, self.features, self.target, self.known_at, seed=7)
        first_values = [forecast.value for forecast in first.predict(self.features)]
        second_values = [forecast.value for forecast in second.predict(self.features)]
        self.assertEqual(first_values, second_values)

    def test_predict_rejects_mismatched_columns(self) -> None:
        model = FullPoolXGBoostBenchmark.fit(self.fold, HORIZON, self.features, self.target, self.known_at, seed=0)
        reordered = self.features[list(reversed(self.features.columns))]
        with self.assertRaises(ContractViolation):
            model.predict(reordered)

    def test_fit_rejects_a_row_count_mismatch(self) -> None:
        with self.assertRaises(ContractViolation):
            FullPoolXGBoostBenchmark.fit(
                self.fold, HORIZON, self.features.iloc[:-1], self.target, self.known_at, seed=0
            )
        with self.assertRaises(ContractViolation):
            FullPoolXGBoostBenchmark.fit(
                self.fold, HORIZON, self.features, self.target.iloc[:-1], self.known_at, seed=0
            )

    def test_fit_rejects_a_gpu_tree_method_or_device(self) -> None:
        with self.assertRaises(ContractViolation):
            FullPoolXGBoostBenchmark.fit(
                self.fold, HORIZON, self.features, self.target, self.known_at, seed=0,
                xgb_params={"tree_method": "gpu_hist"},
            )
        with self.assertRaises(ContractViolation):
            FullPoolXGBoostBenchmark.fit(
                self.fold, HORIZON, self.features, self.target, self.known_at, seed=0,
                xgb_params={"device": "cuda"},
            )
        # Spellings a block-list would miss: the allow-list rejects them too.
        for device in ("gpu", "gpu:0", "GPU", "cuda:0", "sycl"):
            with self.subTest(device=device), self.assertRaises(ContractViolation):
                FullPoolXGBoostBenchmark.fit(
                    self.fold, HORIZON, self.features, self.target, self.known_at, seed=0,
                    xgb_params={"device": device},
                )

    def test_fit_rejects_a_seed_override_in_xgb_params(self) -> None:
        with self.assertRaises(ContractViolation):
            FullPoolXGBoostBenchmark.fit(
                self.fold, HORIZON, self.features, self.target, self.known_at, seed=0,
                xgb_params={"random_state": 5},
            )
        with self.assertRaises(ContractViolation):
            FullPoolXGBoostBenchmark.fit(
                self.fold, HORIZON, self.features, self.target, self.known_at, seed=0,
                xgb_params={"seed": 5},
            )

    def test_fit_excludes_training_rows_whose_label_would_cross_the_purge_gap(self) -> None:
        """A short purge at a multi-month horizon: the internal `<= bound` filter must do real work."""
        horizon = 3
        fold = _build_short_purge_fold(horizon, purge_months=1)
        self.assertLess(len(fold.purge_positions), horizon)
        bound = last_label_eligible_origin(fold, horizon)
        self.assertLess(bound, fold.train_end)
        excluded_positions = [
            position for position in fold.train_positions if fold.month_ends[position] > bound
        ]
        self.assertTrue(excluded_positions, "fixture does not exercise the eligibility filter")

        features, target = _build_features_and_target(fold)
        baseline = FullPoolXGBoostBenchmark.fit(fold, horizon, features, target, _known_at(fold), seed=0)
        garbage_target = target.copy()
        garbage_target.iloc[excluded_positions] = 1.0e6
        perturbed = FullPoolXGBoostBenchmark.fit(fold, horizon, features, garbage_target, _known_at(fold), seed=0)

        baseline_values = [forecast.value for forecast in baseline.predict(features)]
        perturbed_values = [forecast.value for forecast in perturbed.predict(features)]
        self.assertEqual(baseline_values, perturbed_values)

    def test_training_never_reads_a_target_outside_the_eligible_window(self) -> None:
        """Perturbing the target only at purge/embargo/test positions changes nothing fitted."""
        bound = self.fold.train_end
        eligible_positions = {
            position for position in self.fold.train_positions
            if self.fold.month_ends[position] <= bound
        }
        untouched = FullPoolXGBoostBenchmark.fit(self.fold, HORIZON, self.features, self.target, self.known_at, seed=0)
        garbage_target = self.target.copy()
        outside_positions = [
            position for position in range(len(self.fold.month_ends))
            if position not in eligible_positions
        ]
        garbage_target.iloc[outside_positions] = 1.0e6
        perturbed = FullPoolXGBoostBenchmark.fit(
            self.fold, HORIZON, self.features, garbage_target, self.known_at, seed=0
        )
        untouched_values = [forecast.value for forecast in untouched.predict(self.features)]
        perturbed_values = [forecast.value for forecast in perturbed.predict(self.features)]
        self.assertEqual(untouched_values, perturbed_values)

    def test_a_label_published_after_test_start_is_excluded_from_the_fit(self) -> None:
        late = self.fold.train_positions[-1]
        early = self.fold.train_positions[0]
        late_known = self.known_at.copy()
        late_known.iloc[late] = self.fold.test_start + pd.Timedelta(days=1)
        boundary_known = self.known_at.copy()
        boundary_known.iloc[early] = self.fold.test_start
        garbage_target = self.target.copy()
        garbage_target.iloc[late] = 1.0e6

        def values(target: pd.Series, known_at: pd.Series) -> list[float]:
            model = FullPoolXGBoostBenchmark.fit(
                self.fold, HORIZON, self.features, target, known_at, seed=0
            )
            return [forecast.value for forecast in model.predict(self.features)]

        dropped = values(self.target.drop(index=late).reindex(self.target.index), self.known_at)
        # published after test_start: excluded, so the garbage label is never read
        self.assertEqual(values(garbage_target, late_known), dropped)
        # published at or before it: kept, so the same garbage label moves the fit
        self.assertNotEqual(values(garbage_target, self.known_at), dropped)
        # exactly at test_start counts as known
        self.assertEqual(
            values(self.target, boundary_known), values(self.target, self.known_at)
        )

    def test_fit_rejects_a_known_at_row_count_mismatch(self) -> None:
        with self.assertRaises(ContractViolation):
            FullPoolXGBoostBenchmark.fit(
                self.fold, HORIZON, self.features, self.target, self.known_at.iloc[:-1], seed=0
            )

    def test_rows_with_a_missing_training_target_are_dropped_not_invented(self) -> None:
        sparse_target = self.target.copy()
        some_train_position = self.fold.train_positions[0]
        sparse_target.iloc[some_train_position] = np.nan
        # Must not raise: at least one finite training target remains.
        FullPoolXGBoostBenchmark.fit(self.fold, HORIZON, self.features, sparse_target, self.known_at, seed=0)

    def test_fit_rejects_an_entirely_missing_training_target(self) -> None:
        empty_target = pd.Series(np.nan, index=self.target.index)
        with self.assertRaises(ContractViolation):
            FullPoolXGBoostBenchmark.fit(self.fold, HORIZON, self.features, empty_target, self.known_at, seed=0)

    def test_default_params_are_cpu(self) -> None:
        self.assertEqual(DEFAULT_XGBOOST_PARAMS["tree_method"], "hist")
        self.assertEqual(DEFAULT_XGBOOST_PARAMS["device"], "cpu")


if __name__ == "__main__":
    unittest.main()
