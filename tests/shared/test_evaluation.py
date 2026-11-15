"""Tests for src/abacus_core/evaluation.py: Tasks 6b.1.1 (MASE, seed dispersion)
and 6b.1.2 (RMSE, MAE, directional accuracy, auxiliary R^2, rank IC deferred).
"""
from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from abacus_core import timing
from test_experiment_contracts import blueprint_folds

from abacus_core.evaluation import (
    MaseResult,
    SeedDispersion,
    directional_accuracy,
    ensemble_mean_forecast,
    mae,
    mase_denominator,
    mase_score,
    n_eff,
    r_squared,
    rank_ic,
    ratio_vs_reference,
    rmse,
    score_with_seed_dispersion,
)


def _training_restricted_frame(fold: timing.FoldWindow, horizon: int, rng: np.random.Generator):
    """A frame over every ``fold.month_ends`` position, with independent finite
    ``target_value``/``rw_forecast`` draws and immediate publication, so every
    training origin at or before ``last_label_eligible_origin`` is eligible.
    """
    from abacus_core.experiment_contracts import last_label_eligible_origin

    grid = pd.DatetimeIndex(fold.month_ends)
    n = len(grid)
    frame = pd.DataFrame({
        "origin": grid,
        "target_value": rng.normal(size=n),
        "rw_forecast": rng.normal(size=n),
        "target_known_at": grid,          # published immediately: never restricts eligibility
    })
    bound = last_label_eligible_origin(fold, horizon)
    train_origins = grid[list(fold.train_positions)]
    eligible = pd.DatetimeIndex(frame["origin"]).isin(train_origins) & (frame["origin"] <= bound)
    return frame, frame.loc[eligible].assign(fold_id=fold.fold_id)


class MaseDenominatorInvariantTests(unittest.TestCase):
    """PR-19.1(a): the MASE scorer, applied to the matched-horizon random walk over
    each fold's own training window, returns 1.000 to floating-point tolerance on
    every fold and every horizon -- Task 6b.1.1's own scorer, not the Task 4.2.3
    dry run's interim fold-0-only check.
    """

    def test_scored_against_its_own_training_window_every_fold_every_horizon(self):
        for horizon in (1, 3, 6, 12):
            folds = blueprint_folds(horizon)
            self.assertEqual(len(folds), 104)
            for fold in folds:
                rng = np.random.default_rng((horizon, fold.fold_id))
                frame, train_frame = _training_restricted_frame(fold, horizon, rng)
                scale = mase_denominator(frame, fold, horizon, forecast_column="rw_forecast")
                result = mase_score(train_frame, {fold.fold_id: scale}, forecast_column="rw_forecast")
                self.assertAlmostEqual(result.mean, 1.0, places=12)
                self.assertAlmostEqual(result.median, 1.0, places=12)

    def test_raises_when_no_eligible_training_errors(self):
        fold = blueprint_folds(6)[0]
        grid = pd.DatetimeIndex(fold.month_ends)
        frame = pd.DataFrame({
            "origin": grid, "target_value": np.nan, "rw_forecast": np.nan,
            "target_known_at": grid,
        })
        with self.assertRaisesRegex(ValueError, "no eligible matched-RW training errors"):
            mase_denominator(frame, fold, 6, forecast_column="rw_forecast")

    def test_raises_on_zero_scale(self):
        fold = blueprint_folds(6)[0]
        grid = pd.DatetimeIndex(fold.month_ends)
        frame = pd.DataFrame({
            "origin": grid, "target_value": 1.0, "rw_forecast": 1.0,     # identical -> 0 error
            "target_known_at": grid,
        })
        with self.assertRaisesRegex(ValueError, "invalid MASE scale"):
            mase_denominator(frame, fold, 6, forecast_column="rw_forecast")


def _frame(rows, forecast_column="forecast"):
    frame = pd.DataFrame(rows)
    frame["fold_id"] = frame["fold_id"].astype(int)
    return frame


class MaseScoreTests(unittest.TestCase):
    def test_known_answer_mean_and_median(self):
        frame = _frame([
            {"fold_id": 0, "target_value": 10.0, "forecast": 12.0},   # |err| = 2
            {"fold_id": 1, "target_value": 10.0, "forecast": 14.0},   # |err| = 4
        ])
        result = mase_score(frame, {0: 1.0, 1: 2.0})   # MASE: 2.0, 2.0
        self.assertIsInstance(result, MaseResult)
        self.assertAlmostEqual(result.mean, 2.0)
        self.assertAlmostEqual(result.median, 2.0)

    def test_never_a_single_pooled_ratio(self):
        """Two folds with different per-fold MASE must not collapse to one pooled number."""
        frame = _frame([
            {"fold_id": 0, "target_value": 0.0, "forecast": 1.0},    # MASE 1.0 at scale 1
            {"fold_id": 1, "target_value": 0.0, "forecast": 4.0},    # MASE 4.0 at scale 1
        ])
        result = mase_score(frame, {0: 1.0, 1: 1.0})
        self.assertAlmostEqual(result.mean, 2.5)
        self.assertAlmostEqual(result.median, 2.5)
        self.assertEqual(sorted(result.per_fold.to_dict().values()), [1.0, 4.0])

    def test_missing_denominator_raises(self):
        frame = _frame([{"fold_id": 0, "target_value": 0.0, "forecast": 1.0}])
        with self.assertRaisesRegex(ValueError, "no MASE denominator"):
            mase_score(frame, {})


class RatioVsReferenceTests(unittest.TestCase):
    def test_known_answer(self):
        model = _frame([{"fold_id": 0, "target_value": 0.0, "forecast": 2.0}])
        reference = _frame([{"fold_id": 0, "target_value": 0.0, "forecast": 4.0}])
        self.assertAlmostEqual(ratio_vs_reference(model, reference), 0.5)

    def test_zero_reference_mae_is_nan(self):
        model = _frame([{"fold_id": 0, "target_value": 0.0, "forecast": 2.0}])
        reference = _frame([{"fold_id": 0, "target_value": 0.0, "forecast": 0.0}])
        self.assertTrue(np.isnan(ratio_vs_reference(model, reference)))


class RmseMaeTests(unittest.TestCase):
    def test_known_answer(self):
        frame = _frame([
            {"fold_id": 0, "target_value": 0.0, "forecast": 3.0},
            {"fold_id": 0, "target_value": 0.0, "forecast": -4.0},
        ])
        self.assertAlmostEqual(mae(frame), 3.5)
        self.assertAlmostEqual(rmse(frame), float(np.sqrt((9.0 + 16.0) / 2)))


class DirectionalAccuracyTests(unittest.TestCase):
    def test_known_answer_matches_harness_rule(self):
        origin = pd.Timestamp("2001-06-30")
        prior_origin = origin - pd.offsets.MonthEnd(6)
        frame = _frame([{"fold_id": 0, "h": 6, "origin": origin, "target_value": 2.0, "forecast": 3.0}])
        prior_actuals = {6: pd.Series([1.0], index=[prior_origin])}
        self.assertEqual(directional_accuracy(frame, prior_actuals), 1.0)

    def test_no_scoreable_row_is_nan(self):
        frame = _frame([{"fold_id": 0, "h": 1, "origin": pd.Timestamp("2001-01-31"),
                          "target_value": 2.0, "forecast": 3.0}])
        self.assertTrue(np.isnan(directional_accuracy(frame, {})))


class RSquaredTests(unittest.TestCase):
    def test_perfect_prediction_is_one(self):
        y = [1.0, 2.0, 3.0, 4.0]
        self.assertAlmostEqual(r_squared(y, y), 1.0)

    def test_predicting_the_mean_is_zero(self):
        y = [1.0, 2.0, 3.0, 4.0]
        mean_pred = [np.mean(y)] * len(y)
        self.assertAlmostEqual(r_squared(y, mean_pred), 0.0)

    def test_shape_mismatch_raises(self):
        with self.assertRaisesRegex(ValueError, "same shape"):
            r_squared([1.0, 2.0], [1.0])

    def test_zero_variance_target_raises(self):
        with self.assertRaisesRegex(ValueError, "zero variance"):
            r_squared([1.0, 1.0, 1.0], [1.0, 2.0, 3.0])

    def test_no_finite_pairs_raises(self):
        with self.assertRaisesRegex(ValueError, "no finite"):
            r_squared([np.nan, np.nan], [1.0, 2.0])


class EnsembleMeanForecastTests(unittest.TestCase):
    def test_averages_seeds(self):
        predictions = {
            0: pd.Series([1.0, 2.0], index=[0, 1]),
            1: pd.Series([3.0, 4.0], index=[0, 1]),
        }
        result = ensemble_mean_forecast(predictions)
        pd.testing.assert_series_equal(result, pd.Series([2.0, 3.0], index=[0, 1]))

    def test_empty_raises(self):
        with self.assertRaisesRegex(ValueError, "nonempty"):
            ensemble_mean_forecast({})


class ScoreWithSeedDispersionTests(unittest.TestCase):
    def test_ensemble_mean_is_primary_not_averaged_per_seed_errors(self):
        """Ensemble-mean-then-score must differ from averaging each seed's own
        error when the metric is nonlinear (RMSE), proving the primary value is
        not secretly a mean-of-errors in disguise.
        """
        frame = _frame([
            {"fold_id": 0, "target_value": 0.0},
            {"fold_id": 0, "target_value": 0.0},
        ])
        predictions = {
            0: pd.Series([10.0, -10.0], index=frame.index),
            1: pd.Series([-10.0, 10.0], index=frame.index),
        }
        # Ensemble-mean prediction is exactly 0 at both rows -> RMSE 0.
        result = score_with_seed_dispersion(rmse, predictions, frame)
        self.assertIsInstance(result, SeedDispersion)
        self.assertAlmostEqual(result.ensemble_value, 0.0)
        # Per-seed RMSE is 10 for both seeds, so naively averaging seed errors would give 10.
        self.assertAlmostEqual(result.per_seed_values[0], 10.0)
        self.assertAlmostEqual(result.per_seed_values[1], 10.0)
        self.assertNotAlmostEqual(result.ensemble_value, float(np.mean(list(result.per_seed_values.values()))))

    def test_dispersion_is_sample_std_across_seeds(self):
        frame = _frame([{"fold_id": 0, "target_value": 0.0}])
        predictions = {0: pd.Series([1.0], index=frame.index), 1: pd.Series([3.0], index=frame.index)}
        result = score_with_seed_dispersion(mae, predictions, frame)
        self.assertAlmostEqual(result.dispersion, float(np.std([1.0, 3.0], ddof=1)))

    def test_single_seed_dispersion_is_zero(self):
        frame = _frame([{"fold_id": 0, "target_value": 0.0}])
        predictions = {0: pd.Series([1.0], index=frame.index)}
        result = score_with_seed_dispersion(mae, predictions, frame)
        self.assertEqual(result.dispersion, 0.0)


class NEffTests(unittest.TestCase):
    def test_known_answer(self):
        frame = _frame([{"fold_id": 0, "target_value": 0.0, "forecast": 1.0}] * 30)
        self.assertAlmostEqual(n_eff(frame, 6), 5.0)

    def test_empty_frame_is_zero(self):
        self.assertEqual(n_eff(pd.DataFrame({"target_value": [], "forecast": []}), 12), 0.0)


class RankIcTests(unittest.TestCase):
    def test_raises_not_implemented(self):
        with self.assertRaisesRegex(NotImplementedError, "V2 scope"):
            rank_ic()


if __name__ == "__main__":
    unittest.main()
