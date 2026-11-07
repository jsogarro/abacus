"""Task 6a.1.1 (build plan 4.2, Stage 3c): one fold's fit over the real primitives.

The data is the synthetic provider's, and it says so in its name: nothing here
reads a canonical history or claims a forecast.  What is checked is the wiring —
the zero-decoder identity against an independently computed least squares, the
fixed 20/40 epoch budgets, the approved-configuration gate, seed handling, the
absence of carried-over state, and the time axis of the lookback window.

Expectations come from D.1/D.061 and A.11.1, not from the module under test.
"""

from __future__ import annotations

import unittest

import numpy as np
import pandas as pd
import torch

from abacus_core.model.ar_skip import build_ar_design
from abacus_core.model.decomposition import build_joint_design
from abacus_core.model.fold_fit import (
    APPROVED_DF_FLOORS,
    APPROVED_DROPOUTS,
    APPROVED_EPOCHS,
    APPROVED_HEADS,
    APPROVED_LAMBDAS,
    APPROVED_LEARNING_RATES,
    APPROVED_WIDTHS,
    FoldFitError,
    FoldGraph,
    HeadSpec,
    NeuralSpec,
    fit_one_fold,
    lookback_windows,
)
from abacus_core.model.tensors import PanelTensor
from abacus_core.tuning.providers import SyntheticProvider
from abacus_core.tuning.registry import (
    CPI_ONLY_LOSS_WEIGHT,
    DF_FLOORS,
    FORECAST_ALL_BASE_LOSS_WEIGHT,
    FORECAST_ALL_PROFILES,
    HEAD_PROFILES,
    NEURAL_PROFILES,
)

HEAD = HeadSpec(3, 12)
NEURAL = NeuralSpec(0.003, 16, 0.1, 20)


def provider() -> SyntheticProvider:
    return SyntheticProvider()


def ols_prediction(inputs, head: HeadSpec) -> np.ndarray:
    """The joint least squares on ``[1 | AR | spread]``, computed outside the model."""
    ar_design = build_ar_design(
        inputs.cpi_histories,
        fold=inputs.fold,
        horizon=inputs.horizon,
        labels=inputs.labels,
        label_known_at=inputs.label_known_at,
        lag_months=inputs.lag_months,
        n_short_lags=head.short_lag_count,
        sd_window=head.volatility_window,
    )
    design = build_joint_design(
        ar_design, inputs.component_histories, lag_months=inputs.lag_months
    )
    augmented = np.column_stack(
        [np.ones(len(design.rows)), design.ar_matrix, design.spread_matrix]
    )
    solution, _residuals, _rank, _singular = np.linalg.lstsq(
        augmented, design.labels, rcond=None
    )
    return np.asarray(augmented @ solution, dtype=np.float64)


class StepZeroIdentityTests(unittest.TestCase):
    def test_a_zeroed_decoder_returns_the_joint_ols_prediction(self):
        inputs = provider().fold_inputs(1, 0)
        result = fit_one_fold(inputs, head=HEAD, neural=NEURAL, lam=0.0, seed=0)
        expected = ols_prediction(inputs, HEAD)
        self.assertEqual(result.step_zero_predictions.shape, (len(result.positions), 6))
        np.testing.assert_allclose(
            result.step_zero_predictions[:, 0], expected, rtol=1e-5, atol=1e-5
        )

    def test_the_linear_start_is_not_the_training_end(self):
        inputs = provider().fold_inputs(1, 0)
        result = fit_one_fold(inputs, head=HEAD, neural=NEURAL, lam=0.0, seed=0)
        # Twenty epochs of AdamW must move the fit: the identity is the start, not the result.
        self.assertFalse(
            np.allclose(result.predictions[:, 0], result.step_zero_predictions[:, 0], atol=1e-9)
        )


class EpochBudgetTests(unittest.TestCase):
    def test_twenty_and_forty_epochs_both_complete(self):
        inputs = provider().fold_inputs(1, 0)
        for epochs in (20, 40):
            with self.subTest(epochs=epochs):
                neural = NeuralSpec(0.003, 16, 0.1, epochs)
                result = fit_one_fold(inputs, head=HEAD, neural=neural, lam=0.0, seed=0)
                self.assertEqual(len(result.losses), epochs)
                self.assertTrue(all(np.isfinite(result.losses)))
                self.assertEqual(result.epochs, epochs)
                self.assertTrue(np.isfinite(result.predictions).all())


class ApprovedConfigurationTests(unittest.TestCase):
    def test_unapproved_values_are_refused_before_any_fit(self):
        for width in (8, 24, 64):
            with self.subTest(width=width), self.assertRaises(FoldFitError):
                NeuralSpec(0.003, width, 0.1, 20)
        for dropout in (0.05, 0.2, 0.5):
            with self.subTest(dropout=dropout), self.assertRaises(FoldFitError):
                NeuralSpec(0.003, 16, dropout, 20)
        for rate in (0.002, 0.02, 1e-6):
            with self.subTest(rate=rate), self.assertRaises(FoldFitError):
                NeuralSpec(rate, 16, 0.1, 20)
        for epochs in (1, 10, 30, 300):
            with self.subTest(epochs=epochs), self.assertRaises(FoldFitError):
                NeuralSpec(0.003, 16, 0.1, epochs)
        for pair in ((2, 12), (3, 3), (12, 12)):
            with self.subTest(head=pair), self.assertRaises(FoldFitError):
                HeadSpec(*pair)

    def test_an_unapproved_lambda_or_floor_is_refused(self):
        inputs = provider().fold_inputs(1, 0)
        for lam in (0.05, 0.3, 1.0):
            with self.subTest(lam=lam), self.assertRaises(FoldFitError):
                fit_one_fold(inputs, head=HEAD, neural=NEURAL, lam=lam, seed=0)
        with self.assertRaises(FoldFitError):
            FoldGraph(
                edge_index=torch.tensor([[0, 1], [1, 0]], dtype=torch.int64),
                edge_type=torch.zeros(2, dtype=torch.int64),
                df_floor=25,
            )

    def test_the_approved_sets_match_the_registry(self):
        self.assertEqual(set(APPROVED_HEADS), {(h.short_lag_count, h.volatility_window) for h in HEAD_PROFILES})
        self.assertEqual(set(APPROVED_WIDTHS), {n.width for n in NEURAL_PROFILES})
        self.assertEqual(set(APPROVED_DROPOUTS), {n.shared_dropout for n in NEURAL_PROFILES})
        self.assertEqual(set(APPROVED_LEARNING_RATES), {n.learning_rate for n in NEURAL_PROFILES})
        self.assertEqual(set(APPROVED_EPOCHS), {n.epochs for n in NEURAL_PROFILES})
        self.assertEqual(
            set(APPROVED_LAMBDAS),
            {CPI_ONLY_LOSS_WEIGHT, FORECAST_ALL_BASE_LOSS_WEIGHT}
            | {p.lambda_weight for p in FORECAST_ALL_PROFILES},
        )
        self.assertEqual(set(APPROVED_DF_FLOORS), set(DF_FLOORS))


class SeedTests(unittest.TestCase):
    def test_a_different_seed_is_allowed_to_differ(self):
        inputs = provider().fold_inputs(1, 0)
        first = fit_one_fold(inputs, head=HEAD, neural=NEURAL, lam=0.0, seed=0)
        second = fit_one_fold(inputs, head=HEAD, neural=NEURAL, lam=0.0, seed=1)
        # Deliberately no assertion that the two differ: the spec allows either outcome.
        self.assertEqual(first.predictions.shape, second.predictions.shape)
        self.assertTrue(np.isfinite(first.predictions).all())
        self.assertTrue(np.isfinite(second.predictions).all())
        self.assertEqual((first.seed, second.seed), (0, 1))
        self.assertIsNot(first, second)

    def test_a_non_integer_seed_is_refused(self):
        inputs = provider().fold_inputs(1, 0)
        with self.assertRaises(FoldFitError):
            fit_one_fold(inputs, head=HEAD, neural=NEURAL, lam=0.0, seed=True)


class NoLeakedStateTests(unittest.TestCase):
    def test_two_identical_calls_are_independent_and_reproducible(self):
        inputs = provider().fold_inputs(1, 0)
        first = fit_one_fold(inputs, head=HEAD, neural=NEURAL, lam=0.0, seed=0)
        second = fit_one_fold(inputs, head=HEAD, neural=NEURAL, lam=0.0, seed=0)
        np.testing.assert_array_equal(first.predictions, second.predictions)
        self.assertFalse(np.shares_memory(first.predictions, second.predictions))
        self.assertFalse(np.shares_memory(first.step_zero_predictions, second.step_zero_predictions))
        self.assertNotEqual(
            first.target_scale.mean.data_ptr(), second.target_scale.mean.data_ptr()
        )
        # Mutating one result cannot reach the other, so nothing trained is shared.
        before = second.predictions.copy()
        first.predictions[:] = 0.0
        np.testing.assert_array_equal(second.predictions, before)

    def test_a_second_fit_starts_from_a_fresh_head(self):
        inputs = provider().fold_inputs(1, 0)
        first = fit_one_fold(inputs, head=HEAD, neural=NEURAL, lam=0.0, seed=0)
        second = fit_one_fold(inputs, head=HEAD, neural=NEURAL, lam=0.0, seed=0)
        # The step-zero state is the OLS start again, not the first fit's trained output.
        np.testing.assert_array_equal(first.step_zero_predictions, second.step_zero_predictions)
        self.assertFalse(
            np.allclose(first.step_zero_predictions, first.predictions, atol=1e-9)
        )


class LookbackWindowTests(unittest.TestCase):
    def panel(self, features: torch.Tensor) -> PanelTensor:
        return PanelTensor(
            features,
            pd.period_range("2000-01", periods=int(features.shape[0]), freq="M"),
            ("CPIAUCNS", "CPILFENS", "CPIUFDNS"),
        )

    def features(self) -> torch.Tensor:
        torch.manual_seed(0)
        values = torch.randn(10, 3, 6)
        values[..., 1] = 1.0        # observed everywhere, so presence cannot zero the node
        return values

    def test_a_window_ends_at_its_origin_and_never_reaches_past_it(self):
        features = self.features()
        window = lookback_windows({5: self.panel(features)}, [5], 4)
        self.assertEqual(tuple(window.shape), (1, 4, 3, 6))
        torch.testing.assert_close(window[0, -1], features[5])

    def test_perturbing_a_later_month_leaves_an_earlier_window_unchanged(self):
        features = self.features()
        perturbed = features.clone()
        perturbed[6:] += 100.0
        before = lookback_windows({5: self.panel(features)}, [5], 4)
        after = lookback_windows({5: self.panel(perturbed)}, [5], 4)
        torch.testing.assert_close(before, after, rtol=0, atol=0)

    def test_perturbing_an_earlier_month_does_change_the_window(self):
        # The guard against a vacuous test: the same slice read at a later origin moves.
        features = self.features()
        perturbed = features.clone()
        perturbed[6:] += 100.0
        before = lookback_windows({8: self.panel(features)}, [8], 4)
        after = lookback_windows({8: self.panel(perturbed)}, [8], 4)
        self.assertFalse(torch.equal(before, after))

    def test_a_missing_panel_is_refused(self):
        with self.assertRaises(FoldFitError):
            lookback_windows({}, [0], 4)


if __name__ == "__main__":
    unittest.main()
