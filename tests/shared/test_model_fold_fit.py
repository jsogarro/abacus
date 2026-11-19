"""Task 6a.1.1 (build plan 4.2, Stage 3c): one fold's fit over the real primitives.

The data is the synthetic provider's, and it says so in its name: nothing here
reads a canonical history or claims a forecast.  What is checked is the wiring —
the zero-decoder identity against an independently computed least squares, the
fixed 20/40 epoch budgets, the approved-configuration gate, seed handling, the
absence of carried-over state, and the time axis of the lookback window.

Expectations come from D.1/D.061 and A.11.1, not from the module under test.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import fields, replace
import unittest

import numpy as np
import pandas as pd
import torch

from abacus_core.model.ar_skip import build_ar_design
from abacus_core.model.decomposition import build_joint_design, build_joint_test_rows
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
from abacus_core.model.tensors import OBSERVED, PanelTensor
from abacus_core.tuning.providers import RealDataProvider, SyntheticProvider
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


def joint_design(inputs, head: HeadSpec):
    """The fold's training-row design, built outside the model under test."""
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
    return build_joint_design(
        ar_design, inputs.component_histories, lag_months=inputs.lag_months
    )


def _augmented(ar_matrix: np.ndarray, spread_matrix: np.ndarray) -> np.ndarray:
    return np.column_stack([np.ones(ar_matrix.shape[0]), ar_matrix, spread_matrix])


def ols_prediction(inputs, head: HeadSpec) -> np.ndarray:
    """The joint least squares on ``[1 | AR | spread]``, computed outside the model."""
    design = joint_design(inputs, head)
    augmented = _augmented(design.ar_matrix, design.spread_matrix)
    solution, _residuals, _rank, _singular = np.linalg.lstsq(
        augmented, design.labels, rcond=None
    )
    return np.asarray(augmented @ solution, dtype=np.float64)


def ols_test_prediction(inputs, head: HeadSpec) -> np.ndarray:
    """The same fitted coefficients applied to the fold's held-out rows."""
    design = joint_design(inputs, head)
    augmented = _augmented(design.ar_matrix, design.spread_matrix)
    solution, _residuals, _rank, _singular = np.linalg.lstsq(
        augmented, design.labels, rcond=None
    )
    test = build_joint_test_rows(
        design,
        inputs.cpi_histories,
        inputs.component_histories,
        fold=inputs.fold,
        labels=inputs.labels,
        lag_months=inputs.lag_months,
    )
    held_out = _augmented(test.ar_matrix, test.spread_matrix)
    return np.asarray(held_out @ solution, dtype=np.float64)


def contains_module(value: object) -> bool:
    """Whether ``value`` is, or nests, a live ``torch.nn.Module``."""
    if isinstance(value, torch.nn.Module):
        return True
    if isinstance(value, (tuple, list)):
        return any(contains_module(item) for item in value)
    if isinstance(value, Mapping):
        return any(contains_module(item) for item in value.values())
    return False


class StepZeroIdentityTests(unittest.TestCase):
    def test_a_zeroed_decoder_returns_the_joint_ols_prediction(self):
        inputs = provider().fold_inputs(1, 0)
        result = fit_one_fold(inputs, head=HEAD, neural=NEURAL, lam=0.0, seed=0)
        expected = ols_prediction(inputs, HEAD)
        self.assertEqual(result.train_step_zero_predictions.shape, (len(result.train_positions), 6))
        np.testing.assert_allclose(
            result.train_step_zero_predictions[:, 0], expected, rtol=1e-5, atol=1e-5
        )

    def test_the_zero_decoder_identity_also_holds_on_the_held_out_rows(self):
        inputs = provider().fold_inputs(1, 0)
        result = fit_one_fold(inputs, head=HEAD, neural=NEURAL, lam=0.0, seed=0)
        expected = ols_test_prediction(inputs, HEAD)
        self.assertEqual(
            result.test_step_zero_predictions.shape, (len(result.test_positions), 6)
        )
        np.testing.assert_allclose(
            result.test_step_zero_predictions[:, 0], expected, rtol=1e-5, atol=1e-5
        )

    def test_the_linear_start_is_not_the_training_end(self):
        inputs = provider().fold_inputs(1, 0)
        result = fit_one_fold(inputs, head=HEAD, neural=NEURAL, lam=0.0, seed=0)
        # Twenty epochs of AdamW must move the fit: the identity is the start, not the result.
        self.assertFalse(
            np.allclose(
                result.train_predictions[:, 0],
                result.train_step_zero_predictions[:, 0],
                atol=1e-9,
            )
        )


class HeldOutRowTests(unittest.TestCase):
    def test_the_fit_reports_the_fold_s_held_out_test_origins(self):
        inputs = provider().fold_inputs(1, 0)
        result = fit_one_fold(inputs, head=HEAD, neural=NEURAL, lam=0.0, seed=0)
        self.assertEqual(result.test_positions, inputs.fold.test_positions)
        self.assertEqual(result.test_predictions.shape, (len(result.test_positions), 6))
        self.assertEqual(result.test_step_zero_predictions.shape, result.test_predictions.shape)
        self.assertTrue(np.isfinite(result.test_predictions).all())
        self.assertEqual(
            result.test_origins,
            tuple(inputs.fold.month_ends[position] for position in result.test_positions),
        )
        np.testing.assert_array_equal(
            result.test_labels,
            np.array([inputs.labels[p] for p in result.test_positions], dtype=np.float64),
        )

    def test_the_scorable_predictions_are_not_the_training_rows(self):
        inputs = provider().fold_inputs(1, 0)
        result = fit_one_fold(inputs, head=HEAD, neural=NEURAL, lam=0.0, seed=0)
        self.assertEqual(set(result.test_positions) & set(result.train_positions), set())
        self.assertNotEqual(result.test_predictions.shape, result.train_predictions.shape)
        self.assertFalse(np.shares_memory(result.test_predictions, result.train_predictions))
        # A truncation of the training output would not be the held-out forecast.
        truncated = result.train_predictions[: len(result.test_positions)]
        self.assertFalse(
            np.allclose(truncated[:, 0], result.test_predictions[:, 0], atol=1e-9)
        )
        # Nor is the held-out forecast still the OLS start: the network moved there too.
        self.assertFalse(
            np.allclose(
                result.test_predictions[:, 0],
                result.test_step_zero_predictions[:, 0],
                atol=1e-9,
            )
        )

    def test_no_live_module_is_returned(self):
        inputs = provider().fold_inputs(1, 0)
        result = fit_one_fold(inputs, head=HEAD, neural=NEURAL, lam=0.0, seed=0)
        for field in fields(result):
            with self.subTest(field=field.name):
                self.assertFalse(contains_module(getattr(result, field.name)))
        self.assertFalse(hasattr(result, "model"))
        self.assertFalse(hasattr(result, "network"))

    def test_a_bundle_without_a_test_origin_panel_is_refused(self):
        inputs = provider().fold_inputs(1, 0)
        held_out = inputs.fold.test_positions[0]
        with self.assertRaises(FoldFitError):
            replace(
                inputs,
                panels={p: v for p, v in inputs.panels.items() if p != held_out},
            )

    def test_a_bundle_without_a_test_origin_history_is_refused(self):
        inputs = provider().fold_inputs(1, 0)
        held_out = inputs.fold.test_positions[0]
        with self.assertRaises(FoldFitError):
            replace(
                inputs,
                cpi_histories={
                    p: v for p, v in inputs.cpi_histories.items() if p != held_out
                },
            )


class NodeAbsenceTests(unittest.TestCase):
    """D-052: the loss mask is ``fit_mask & node_present``, not the label table alone.

    The defect was that ``fit_mask`` used ``np.isfinite(values)`` — the label
    levels exist — and never asked whether the node was present in the origin's
    input window.  A node absent from every panel therefore contributed all of
    its training labels and shifted the fitted target mean.
    """

    ABSENT_NODE = 1        # CPILFENS, an auxiliary target and panel node

    def bundle_without(self, node_index: int):
        """The synthetic bundle with one node unobserved in every as-of frame."""
        synthetic = provider()
        canonical = synthetic.canonical_inputs
        node = synthetic.node_ids[node_index]
        frames = {
            position: frame.assign(**{node: np.nan})
            for position, frame in canonical.asof_frames.items()
        }
        return RealDataProvider(replace(canonical, asof_frames=frames)).fold_inputs(1, 0)

    def test_an_absent_node_contributes_no_training_label(self):
        present = provider().fold_inputs(1, 0)
        absent = self.bundle_without(self.ABSENT_NODE)
        # Only presence changed: the labels and the label table are identical.
        torch.testing.assert_close(absent.targets, present.targets, rtol=0, atol=0, equal_nan=True)
        self.assertEqual(absent.fit_mask.tolist(), present.fit_mask.tolist())
        self.assertFalse(bool(absent.node_present[:, self.ABSENT_NODE].any()))
        self.assertTrue(
            bool(present.node_present[list(present.fold.train_positions), self.ABSENT_NODE].all())
        )

        absent_fit = fit_one_fold(absent, head=HEAD, neural=NEURAL, lam=0.2, seed=0)
        present_fit = fit_one_fold(present, head=HEAD, neural=NEURAL, lam=0.2, seed=0)
        self.assertEqual(int(absent_fit.train_mask[:, self.ABSENT_NODE].sum()), 0)
        self.assertGreater(int(present_fit.train_mask[:, self.ABSENT_NODE].sum()), 0)
        # The absent node's labels no longer set its target mean; the CPI mean and
        # scale, which no absence touched, are bit-identical between the two runs.
        self.assertEqual(float(absent_fit.target_scale.mean[self.ABSENT_NODE]), 0.0)
        self.assertNotEqual(float(present_fit.target_scale.mean[self.ABSENT_NODE]), 0.0)
        self.assertEqual(
            float(absent_fit.target_scale.mean[0]), float(present_fit.target_scale.mean[0])
        )
        self.assertEqual(
            float(absent_fit.target_scale.scale[0]), float(present_fit.target_scale.scale[0])
        )

    def test_presence_is_the_origin_step_of_the_lookback_window(self):
        """D-052: observed at or before the origin step, not at the origin month.

        The encoder's flag is the origin step of ``node_present_by_step``, which is
        ``observed.any()`` across the lookback window.  A node observed earlier in
        the window but missing at the origin month is still present to the model,
        so its label must stay in the loss; the origin-month-only flag would drop
        it.  The two flags differ exactly here.
        """
        inputs = provider().fold_inputs(1, 0)
        lookback = 31                                  # h = 1 receptive field
        position = inputs.fold.train_positions[-1]

        synthetic = provider()
        node = synthetic.node_ids[self.ABSENT_NODE]
        frames = dict(synthetic.canonical_inputs.asof_frames)
        frame = frames[position].copy()
        frame.loc[frame.index[position], node] = np.nan     # absent at the origin month only
        frames[position] = frame

        provider_with_frames = RealDataProvider(
            replace(synthetic.canonical_inputs, asof_frames=frames)
        )
        present = provider_with_frames.fold_inputs(1, 0)
        self.assertTrue(bool(present.node_present[position, self.ABSENT_NODE]))

        panel = present.panels[position]
        self.assertFalse(bool(panel.features[position, self.ABSENT_NODE, OBSERVED]))
        self.assertTrue(bool(panel.features[position - 1, self.ABSENT_NODE, OBSERVED]))

        result = fit_one_fold(present, head=HEAD, neural=NEURAL, lam=0.2, seed=0)
        self.assertGreater(int(result.train_mask[:, self.ABSENT_NODE].sum()), 0)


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
                self.assertTrue(np.isfinite(result.train_predictions).all())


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

    def test_a_malformed_record_digest_is_refused(self) -> None:
        with self.assertRaisesRegex(FoldFitError, "not a lowercase SHA-256"):
            FoldGraph(
                edge_index=torch.tensor([[0, 1], [1, 0]], dtype=torch.int64),
                edge_type=torch.zeros(2, dtype=torch.int64),
                df_floor=30,
                record_digest="NOT-A-DIGEST",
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
        self.assertEqual(first.train_predictions.shape, second.train_predictions.shape)
        self.assertTrue(np.isfinite(first.train_predictions).all())
        self.assertTrue(np.isfinite(second.train_predictions).all())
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
        np.testing.assert_array_equal(first.train_predictions, second.train_predictions)
        self.assertFalse(np.shares_memory(first.train_predictions, second.train_predictions))
        np.testing.assert_array_equal(first.test_predictions, second.test_predictions)
        self.assertFalse(np.shares_memory(first.test_predictions, second.test_predictions))
        self.assertFalse(np.shares_memory(first.train_step_zero_predictions, second.train_step_zero_predictions))
        self.assertNotEqual(
            first.target_scale.mean.data_ptr(), second.target_scale.mean.data_ptr()
        )
        # Mutating one result cannot reach the other, so nothing trained is shared.
        before = second.train_predictions.copy()
        first.train_predictions[:] = 0.0
        np.testing.assert_array_equal(second.train_predictions, before)

    def test_a_second_fit_starts_from_a_fresh_head(self):
        inputs = provider().fold_inputs(1, 0)
        first = fit_one_fold(inputs, head=HEAD, neural=NEURAL, lam=0.0, seed=0)
        second = fit_one_fold(inputs, head=HEAD, neural=NEURAL, lam=0.0, seed=0)
        # The step-zero state is the OLS start again, not the first fit's trained output.
        np.testing.assert_array_equal(first.train_step_zero_predictions, second.train_step_zero_predictions)
        self.assertFalse(
            np.allclose(first.train_step_zero_predictions, first.train_predictions, atol=1e-9)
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
