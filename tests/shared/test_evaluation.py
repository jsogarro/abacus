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
        "h": horizon,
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
                result = mase_score(train_frame, {(fold.fold_id, horizon): scale}, forecast_column="rw_forecast")
                self.assertAlmostEqual(result.mean, 1.0, places=12)
                self.assertAlmostEqual(result.median, 1.0, places=12)

    def test_raises_when_no_eligible_training_errors(self):
        fold = blueprint_folds(6)[0]
        grid = pd.DatetimeIndex(fold.month_ends)
        frame = pd.DataFrame({
            "origin": grid, "h": 6, "target_value": np.nan, "rw_forecast": np.nan,
            "target_known_at": grid,
        })
        with self.assertRaisesRegex(ValueError, "no eligible matched-RW training errors"):
            mase_denominator(frame, fold, 6, forecast_column="rw_forecast")

    def test_raises_on_zero_scale(self):
        fold = blueprint_folds(6)[0]
        grid = pd.DatetimeIndex(fold.month_ends)
        frame = pd.DataFrame({
            "origin": grid, "h": 6, "target_value": 1.0, "rw_forecast": 1.0,     # identical -> 0 error
            "target_known_at": grid,
        })
        with self.assertRaisesRegex(ValueError, "invalid MASE scale"):
            mase_denominator(frame, fold, 6, forecast_column="rw_forecast")

    def test_missing_h_column_raises(self):
        fold = blueprint_folds(6)[0]
        grid = pd.DatetimeIndex(fold.month_ends)
        frame = pd.DataFrame({"origin": grid, "target_value": 1.0, "rw_forecast": 2.0, "target_known_at": grid})
        with self.assertRaisesRegex(ValueError, "requires an 'h' column"):
            mase_denominator(frame, fold, 6, forecast_column="rw_forecast")

    def test_mismatched_horizon_raises(self):
        """bonniewng review of PR #221, new must fix 1: a stacked multi-horizon
        frame must not silently pool into one denominator."""
        fold = blueprint_folds(6)[0]
        grid = pd.DatetimeIndex(fold.month_ends)
        n = len(grid)
        frame = pd.DataFrame({
            "origin": grid, "h": ([6] * (n - 1)) + [12], "target_value": 1.0, "rw_forecast": 2.0,
            "target_known_at": grid,
        })
        with self.assertRaisesRegex(ValueError, "pools nothing across horizons"):
            mase_denominator(frame, fold, 6, forecast_column="rw_forecast")

    def test_known_at_filter_changes_the_scale(self):
        """MEDIUM 1 (HTM3), corrected by bonniewng: only the target_known_at
        publication filter actually changes a real result; deleting it moves a
        denominator computed over a late-published label. This frame has one
        extra eligible training origin whose label was not yet published by the
        fold's test_start; including it would change the scale."""
        fold = blueprint_folds(6)[0]
        grid = pd.DatetimeIndex(fold.month_ends)
        n = len(grid)
        target_known_at = pd.Series(grid, index=range(n))
        last_train_position = fold.train_positions[-1]
        # This training origin's label is not published until after test_start:
        # the known_at filter must exclude it from the denominator.
        target_known_at.iloc[last_train_position] = fold.test_start + pd.Timedelta(days=1)
        frame = pd.DataFrame({
            "origin": grid, "h": 6, "target_value": 0.0, "rw_forecast": 1.0,
            "target_known_at": target_known_at.to_numpy(),
        })
        # A late-published label with a much larger error than the rest, were it
        # (wrongly) included, would move the scale away from 1.0.
        frame.loc[last_train_position, "rw_forecast"] = 100.0
        scale = mase_denominator(frame, fold, 6, forecast_column="rw_forecast")
        self.assertAlmostEqual(scale, 1.0)

    def test_publication_cutoff_is_inclusive(self):
        """jsogarro review of PR #221: pins target_known_at <= test_start (not
        < test_start) as the convention, matching bridge_baseline. A label
        published exactly at test_start is still eligible (error 1 -> scale
        1.0); a label published one day later never is (error 9, excluded
        either way). Flipping <= to < would make neither row eligible and
        raise "no eligible matched-RW training errors" instead."""
        fold = blueprint_folds(6)[0]
        grid = pd.DatetimeIndex(fold.month_ends)
        n = len(grid)
        boundary_position, late_position = fold.train_positions[-2], fold.train_positions[-1]
        target_value = np.full(n, np.nan)
        rw_forecast = np.full(n, np.nan)
        target_known_at = pd.Series(pd.NaT, index=range(n)).astype("datetime64[ns]")
        target_value[boundary_position] = 0.0
        rw_forecast[boundary_position] = 1.0
        target_known_at.iloc[boundary_position] = fold.test_start
        target_value[late_position] = 0.0
        rw_forecast[late_position] = 9.0
        target_known_at.iloc[late_position] = fold.test_start + pd.Timedelta(days=1)
        frame = pd.DataFrame({
            "origin": grid, "h": 6, "target_value": target_value, "rw_forecast": rw_forecast,
            "target_known_at": target_known_at.to_numpy(),
        })
        scale = mase_denominator(frame, fold, 6, forecast_column="rw_forecast")
        self.assertAlmostEqual(scale, 1.0)


def _frame(rows, forecast_column="forecast"):
    frame = pd.DataFrame(rows)
    frame["fold_id"] = frame["fold_id"].astype(int)
    if "h" not in frame.columns:
        frame["h"] = 6
    return frame


class MaseScoreTests(unittest.TestCase):
    def test_known_answer_mean_and_median(self):
        frame = _frame([
            {"fold_id": 0, "target_value": 10.0, "forecast": 12.0},   # |err| = 2
            {"fold_id": 1, "target_value": 10.0, "forecast": 14.0},   # |err| = 4
        ])
        result = mase_score(frame, {(0, 6): 1.0, (1, 6): 2.0})   # MASE: 2.0, 2.0
        self.assertIsInstance(result, MaseResult)
        self.assertAlmostEqual(result.mean, 2.0)
        self.assertAlmostEqual(result.median, 2.0)

    def test_never_a_single_pooled_ratio(self):
        """Two folds with different per-fold MASE must not collapse to one pooled number."""
        frame = _frame([
            {"fold_id": 0, "target_value": 0.0, "forecast": 1.0},    # MASE 1.0 at scale 1
            {"fold_id": 1, "target_value": 0.0, "forecast": 4.0},    # MASE 4.0 at scale 1
        ])
        result = mase_score(frame, {(0, 6): 1.0, (1, 6): 1.0})
        self.assertAlmostEqual(result.mean, 2.5)
        self.assertAlmostEqual(result.median, 2.5)
        self.assertEqual(sorted(result.per_fold.to_dict().values()), [1.0, 4.0])

    def test_unequal_denominators_mean_differs_from_pooled_ratio(self):
        """HIGH 3 (HTM3): the existing pooled-ratio mutant survived because this
        case used equal denominators, making mean-of-ratios and the pooled ratio
        the same number by construction. Unequal denominators and unequal row
        counts per fold tell the two apart."""
        frame = _frame([
            {"fold_id": 0, "target_value": 0.0, "forecast": 2.0},   # |err| = 2, scale 1 -> MASE 2.0
            {"fold_id": 1, "target_value": 0.0, "forecast": 2.0},   # |err| = 2
            {"fold_id": 1, "target_value": 0.0, "forecast": 2.0},   # |err| = 2, scale 4 -> MASE 0.5
        ])
        result = mase_score(frame, {(0, 6): 1.0, (1, 6): 4.0})
        mean_of_ratios = (2.0 + 0.5) / 2
        pooled_ratio = (2.0 + 2.0 + 2.0) / (1.0 + 4.0 + 4.0)   # a pooled-ratio mutant's answer
        self.assertAlmostEqual(result.mean, mean_of_ratios)
        self.assertNotAlmostEqual(result.mean, pooled_ratio)

    def test_mean_differs_from_median_on_a_skewed_fold_set(self):
        """HIGH 3 (HTM3): the existing median/mean mutant survived because no
        fold set had the two differ. 1, 2, 9 gives mean 4.0, median 2.0."""
        frame = _frame([
            {"fold_id": 0, "target_value": 0.0, "forecast": 1.0},
            {"fold_id": 1, "target_value": 0.0, "forecast": 2.0},
            {"fold_id": 2, "target_value": 0.0, "forecast": 9.0},
        ])
        result = mase_score(frame, {(0, 6): 1.0, (1, 6): 1.0, (2, 6): 1.0})
        self.assertAlmostEqual(result.mean, 4.0)
        self.assertAlmostEqual(result.median, 2.0)
        self.assertNotAlmostEqual(result.mean, result.median)

    def test_missing_denominator_raises(self):
        frame = _frame([{"fold_id": 0, "target_value": 0.0, "forecast": 1.0}])
        with self.assertRaisesRegex(ValueError, "no MASE denominator"):
            mase_score(frame, {})

    def test_multi_horizon_frame_raises(self):
        """CRITICAL 1 (HTM3) / bonniewng new must fix 1: a frame with h=1 (error
        1.0) and h=12 (error 10.0) must not silently return 5.5."""
        frame = pd.DataFrame([
            {"fold_id": 0, "h": 1, "target_value": 0.0, "forecast": 1.0},
            {"fold_id": 0, "h": 12, "target_value": 0.0, "forecast": 10.0},
        ])
        with self.assertRaisesRegex(ValueError, "pools nothing across horizons"):
            mase_score(frame, {(0, 1): 1.0, (0, 12): 1.0})

    def test_nan_fold_id_raises(self):
        """bonniewng should-fix 5: a NaN fold_id must not be silently dropped by groupby."""
        frame = pd.DataFrame([
            {"fold_id": 0, "h": 6, "target_value": 0.0, "forecast": 1.0},
            {"fold_id": np.nan, "h": 6, "target_value": 0.0, "forecast": 1.0},
        ])
        with self.assertRaisesRegex(ValueError, "NaN fold_id"):
            mase_score(frame, {(0, 6): 1.0})

    def test_negative_denominator_raises(self):
        """bonniewng should-fix 5: a negative denominator must not yield a negative MASE."""
        frame = _frame([{"fold_id": 0, "target_value": 0.0, "forecast": 1.0}])
        with self.assertRaisesRegex(ValueError, "finite and positive"):
            mase_score(frame, {(0, 6): -1.0})

    def test_mixed_finite_and_nonfinite_per_fold_mase_raises(self):
        """bonniewng should-fix 4: kills the `.all()` -> `.any()` mutant at the
        finite-folds check -- one non-finite fold among otherwise-finite folds
        must still raise."""
        frame = _frame([
            {"fold_id": 0, "target_value": 0.0, "forecast": 1.0},
            {"fold_id": 1, "target_value": np.nan, "forecast": np.nan},
        ])
        with self.assertRaisesRegex(ValueError, "no finite per-fold MASE"):
            mase_score(frame, {(0, 6): 1.0, (1, 6): 1.0})


class RatioVsReferenceTests(unittest.TestCase):
    def test_known_answer(self):
        model = _frame([{"fold_id": 0, "h": 6, "origin": pd.Timestamp("2001-06-30"), "target_value": 0.0, "forecast": 2.0}])
        reference = _frame([{"fold_id": 0, "h": 6, "origin": pd.Timestamp("2001-06-30"), "target_value": 0.0, "forecast": 4.0}])
        self.assertAlmostEqual(ratio_vs_reference(model, reference), 0.5)

    def test_zero_reference_mae_is_nan(self):
        model = _frame([{"fold_id": 0, "h": 6, "origin": pd.Timestamp("2001-06-30"), "target_value": 0.0, "forecast": 2.0}])
        reference = _frame([{"fold_id": 0, "h": 6, "origin": pd.Timestamp("2001-06-30"), "target_value": 0.0, "forecast": 0.0}])
        self.assertTrue(np.isnan(ratio_vs_reference(model, reference)))

    def test_mismatched_row_set_raises(self):
        """CRITICAL 2 (HTM3): different frames (different NaN patterns in
        practice) must not silently compute a ratio over whatever rows each one
        happens to have."""
        model = _frame([
            {"fold_id": 0, "h": 6, "origin": pd.Timestamp("2001-06-30"), "target_value": 0.0, "forecast": 2.0},
            {"fold_id": 0, "h": 6, "origin": pd.Timestamp("2001-07-31"), "target_value": 0.0, "forecast": 2.0},
        ])
        reference = _frame([
            {"fold_id": 0, "h": 6, "origin": pd.Timestamp("2001-06-30"), "target_value": 0.0, "forecast": 4.0},
        ])
        with self.assertRaisesRegex(ValueError, "share the identical"):
            ratio_vs_reference(model, reference)

    def test_missing_required_columns_raises(self):
        model = _frame([{"fold_id": 0, "target_value": 0.0, "forecast": 2.0}]).drop(columns=["h"])
        reference = _frame([{"fold_id": 0, "h": 6, "origin": pd.Timestamp("2001-06-30"), "target_value": 0.0, "forecast": 4.0}])
        with self.assertRaisesRegex(ValueError, "must carry"):
            ratio_vs_reference(model, reference)


class RmseMaeTests(unittest.TestCase):
    def test_known_answer(self):
        frame = _frame([
            {"fold_id": 0, "target_value": 0.0, "forecast": 3.0},
            {"fold_id": 0, "target_value": 0.0, "forecast": -4.0},
        ])
        self.assertAlmostEqual(mae(frame), 3.5)
        self.assertAlmostEqual(rmse(frame), float(np.sqrt((9.0 + 16.0) / 2)))

    def test_multi_horizon_frame_raises(self):
        """HIGH 1 (HTM3): rmse/mae must not pool across horizons."""
        frame = pd.DataFrame([
            {"fold_id": 0, "h": 1, "target_value": 0.0, "forecast": 1.0},
            {"fold_id": 0, "h": 12, "target_value": 0.0, "forecast": 10.0},
        ])
        with self.assertRaisesRegex(ValueError, "pools nothing across horizons"):
            mae(frame)
        with self.assertRaisesRegex(ValueError, "pools nothing across horizons"):
            rmse(frame)

    def test_missing_h_column_raises(self):
        frame = pd.DataFrame([{"fold_id": 0, "target_value": 0.0, "forecast": 1.0}])
        with self.assertRaisesRegex(ValueError, "requires an 'h' column"):
            mae(frame)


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

    def test_multi_horizon_frame_raises(self):
        origin = pd.Timestamp("2001-06-30")
        frame = pd.DataFrame([
            {"fold_id": 0, "h": 6, "origin": origin, "target_value": 2.0, "forecast": 3.0},
            {"fold_id": 0, "h": 12, "origin": origin, "target_value": 2.0, "forecast": 3.0},
        ])
        with self.assertRaisesRegex(ValueError, "pools nothing across horizons"):
            directional_accuracy(frame, {})

    def test_forecast_column_is_honored(self):
        """bonniewng new must fix 3: directional_accuracy previously ignored
        forecast_column entirely and always read a column literally named
        "forecast", silently scoring the wrong one when both are present."""
        origin = pd.Timestamp("2001-06-30")
        prior_origin = origin - pd.offsets.MonthEnd(6)
        frame = pd.DataFrame([{
            "fold_id": 0, "h": 6, "origin": origin, "target_value": 2.0,
            "forecast": 0.0,    # stale/wrong column: predicts a miss if read by mistake
            "yhat": 3.0,        # the real forecast column: predicts a hit
        }])
        prior_actuals = {6: pd.Series([1.0], index=[prior_origin])}
        self.assertEqual(directional_accuracy(frame, prior_actuals, forecast_column="yhat"), 1.0)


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
            0: pd.Series([1.0, 2.0, 3.0], index=[0, 1, 2]),
            1: pd.Series([3.0, 4.0, 5.0], index=[0, 1, 2]),
        }
        result = ensemble_mean_forecast(predictions, expected_seeds=(0, 1))
        pd.testing.assert_series_equal(result, pd.Series([2.0, 3.0, 4.0], index=[0, 1, 2]))

    def test_empty_raises(self):
        with self.assertRaisesRegex(ValueError, "must cover exactly seeds"):
            ensemble_mean_forecast({}, expected_seeds=(0, 1))

    def test_partial_seed_set_raises(self):
        """CRITICAL 3 (HTM3): four of five seeds must not silently average as if
        it were the full ensemble."""
        predictions = {0: pd.Series([1.0], index=[0]), 1: pd.Series([1.0], index=[0]),
                       2: pd.Series([1.0], index=[0]), 3: pd.Series([1.0], index=[0])}
        with self.assertRaisesRegex(ValueError, "must cover exactly seeds"):
            ensemble_mean_forecast(predictions)   # default OOS_SEEDS is (0,1,2,3,4)

    def test_seed_missing_one_origin_raises(self):
        """CRITICAL 3 (HTM3): a seed missing a single origin must not silently
        average the others at just that origin."""
        predictions = {
            0: pd.Series([1.0, 2.0], index=[0, 1]),
            1: pd.Series([1.0], index=[0]),   # missing origin 1
        }
        with self.assertRaisesRegex(ValueError, "different set of origins"):
            ensemble_mean_forecast(predictions, expected_seeds=(0, 1))

    def test_nonfinite_seed_value_raises(self):
        predictions = {
            0: pd.Series([1.0, np.nan], index=[0, 1]),
            1: pd.Series([1.0, 2.0], index=[0, 1]),
        }
        with self.assertRaisesRegex(ValueError, "non-finite prediction"):
            ensemble_mean_forecast(predictions, expected_seeds=(0, 1))

    def test_axis_is_across_seeds_not_across_origins(self):
        """bonniewng should-fix 4: kills an axis=1 -> axis=0 mutant on the
        underlying mean, using an origin count that differs from the seed count
        so an axis flip changes the result shape/values."""
        predictions = {
            0: pd.Series([1.0, 2.0, 3.0], index=[10, 20, 30]),
            1: pd.Series([3.0, 4.0, 5.0], index=[10, 20, 30]),
            2: pd.Series([5.0, 6.0, 7.0], index=[10, 20, 30]),
        }
        result = ensemble_mean_forecast(predictions, expected_seeds=(0, 1, 2))
        pd.testing.assert_series_equal(result, pd.Series([3.0, 4.0, 5.0], index=[10, 20, 30]))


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
        result = score_with_seed_dispersion(rmse, predictions, frame, expected_seeds=(0, 1))
        self.assertIsInstance(result, SeedDispersion)
        self.assertAlmostEqual(result.ensemble_value, 0.0)
        # Per-seed RMSE is 10 for both seeds, so naively averaging seed errors would give 10.
        self.assertAlmostEqual(result.per_seed_values[0], 10.0)
        self.assertAlmostEqual(result.per_seed_values[1], 10.0)
        self.assertNotAlmostEqual(result.ensemble_value, float(np.mean(list(result.per_seed_values.values()))))

    def test_dispersion_is_sample_std_across_seeds(self):
        frame = _frame([{"fold_id": 0, "target_value": 0.0}])
        predictions = {0: pd.Series([1.0], index=frame.index), 1: pd.Series([3.0], index=frame.index)}
        result = score_with_seed_dispersion(mae, predictions, frame, expected_seeds=(0, 1))
        self.assertAlmostEqual(result.dispersion, float(np.std([1.0, 3.0], ddof=1)))

    def test_single_seed_dispersion_is_zero_when_explicitly_declared(self):
        """A single seed is a legal, degenerate ensemble only when the caller
        explicitly declares expected_seeds=(that one seed,) -- never a silent
        shortfall of the default seed count."""
        frame = _frame([{"fold_id": 0, "target_value": 0.0}])
        predictions = {0: pd.Series([1.0], index=frame.index)}
        result = score_with_seed_dispersion(mae, predictions, frame, expected_seeds=(0,))
        self.assertEqual(result.dispersion, 0.0)

    def test_partial_seed_set_raises(self):
        """bonniewng new must fix 2: a partial seed must not return a finite
        ensemble value and a finite dispersion."""
        frame = _frame([{"fold_id": 0, "target_value": 0.0}])
        predictions = {0: pd.Series([1.0], index=frame.index)}
        with self.assertRaisesRegex(ValueError, "must cover exactly seeds"):
            score_with_seed_dispersion(mae, predictions, frame, expected_seeds=(0, 1))


class NEffTests(unittest.TestCase):
    def test_known_answer(self):
        frame = _frame([{"fold_id": 0, "target_value": 0.0, "forecast": 1.0}] * 30)
        self.assertAlmostEqual(n_eff(frame, 6), 5.0)

    def test_empty_frame_is_zero(self):
        self.assertEqual(n_eff(pd.DataFrame({"target_value": [], "forecast": []}), 12), 0.0)

    def test_zero_horizon_raises(self):
        frame = _frame([{"fold_id": 0, "target_value": 0.0, "forecast": 1.0}])
        with self.assertRaisesRegex(ValueError, "requires horizon > 0"):
            n_eff(frame, 0)

    def test_negative_horizon_raises(self):
        """bonniewng correction: the silent case was a negative horizon, which
        previously returned a meaningless negative value."""
        frame = _frame([{"fold_id": 0, "target_value": 0.0, "forecast": 1.0}])
        with self.assertRaisesRegex(ValueError, "requires horizon > 0"):
            n_eff(frame, -1)


class RankIcTests(unittest.TestCase):
    def test_raises_not_implemented(self):
        with self.assertRaisesRegex(NotImplementedError, "V2 scope"):
            rank_ic()


if __name__ == "__main__":
    unittest.main()
