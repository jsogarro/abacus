"""Task 6a.1.1 (build plan 4.2): the typed data/fold/label provider boundary.

Two things are checked, and they are different.  The synthetic provider must
carry a tiny panel end to end into a fold fit — that proves the contract is
implementable and that ``RealDataProvider`` really assembles the bundle.  The
real path must *refuse*: no canonical quarterly fold path or as-of history
source exists in ``src``, so a call without inputs has to raise and name the
prerequisite rather than hand back an empty provider or empty data.
"""

from __future__ import annotations

from dataclasses import replace
import unittest

import numpy as np
import pandas as pd
import torch

from abacus_core.experiment_contracts import ContractViolation
from abacus_core.model.fold_fit import HeadSpec, NeuralSpec, fit_one_fold
from abacus_core.timing import FoldWindow
from abacus_core.tuning.providers import (
    CANONICAL_PREREQUISITES,
    ReadinessError,
    RealDataProvider,
    SyntheticProvider,
    canonical_provider,
    provider_readiness,
)

HEAD = HeadSpec(3, 12)
NEURAL = NeuralSpec(0.003, 16, 0.1, 20)


def provider() -> SyntheticProvider:
    return SyntheticProvider()


class SyntheticProviderTests(unittest.TestCase):
    def test_the_contract_carries_a_fold_into_a_fit(self):
        synthetic = provider()
        inputs = synthetic.fold_inputs(1, 0)
        self.assertEqual(inputs.targets.shape[1], len(synthetic.target_nodes))
        self.assertEqual(inputs.target_nodes[0], 0)
        self.assertEqual(synthetic.node_ids[0], "CPIAUCNS")
        result = fit_one_fold(inputs, head=HEAD, neural=NEURAL, lam=0.0, seed=0)
        self.assertTrue(np.isfinite(result.train_predictions).all())
        self.assertTrue(np.isfinite(result.test_predictions).all())
        self.assertGreater(len(result.train_positions), 0)
        self.assertEqual(result.test_positions, inputs.fold.test_positions)

    def test_the_folds_are_horizon_specific_and_validation_only(self):
        synthetic = SyntheticProvider(horizons=(1, 6))
        for horizon in synthetic.horizons:
            with self.subTest(horizon=horizon):
                fold = synthetic.fold(horizon, 0)
                self.assertEqual(len(fold.purge_positions), horizon)
                self.assertGreaterEqual(len(fold.embargo_positions), max(3, horizon - 1))
                self.assertLess(fold.fold_id, 40)

    def test_a_missing_panel_is_a_readiness_failure_not_an_empty_bundle(self):
        synthetic = provider()
        inputs = synthetic.canonical_inputs
        fold = synthetic.fold(1, 0)
        dropped = fold.train_positions[3]
        partial = replace(
            inputs, asof_frames={p: v for p, v in inputs.asof_frames.items() if p != dropped}
        )
        readiness = provider_readiness(partial)
        self.assertEqual(readiness.state, "blocked")
        self.assertTrue(any(str(dropped) in reason for reason in readiness.reasons))
        with self.assertRaises(ReadinessError):
            RealDataProvider(partial).fold_inputs(1, 0)

    def test_a_missing_graph_is_a_readiness_failure(self):
        synthetic = provider()
        partial = replace(synthetic.canonical_inputs, graphs={})
        with self.assertRaises(ReadinessError):
            RealDataProvider(partial).fold_inputs(1, 0)

    def test_a_missing_test_origin_panel_is_a_readiness_failure(self):
        synthetic = provider()
        inputs = synthetic.canonical_inputs
        held_out = synthetic.fold(1, 0).test_positions[0]
        partial = replace(
            inputs, asof_frames={p: v for p, v in inputs.asof_frames.items() if p != held_out}
        )
        readiness = provider_readiness(partial)
        self.assertEqual(readiness.state, "blocked")
        self.assertTrue(any("test positions" in reason for reason in readiness.reasons))
        with self.assertRaises(ReadinessError) as raised:
            RealDataProvider(partial).fold_inputs(1, 0)
        message = str(raised.exception)
        self.assertIn("test positions", message)
        self.assertIn(str(held_out), message)

    def test_a_missing_test_origin_history_is_a_readiness_failure(self):
        synthetic = provider()
        inputs = synthetic.canonical_inputs
        held_out = synthetic.fold(1, 0).test_positions[0]
        partial = replace(
            inputs,
            cpi_histories={
                p: v for p, v in inputs.cpi_histories.items() if p != held_out
            },
        )
        with self.assertRaises(ReadinessError) as raised:
            RealDataProvider(partial).fold_inputs(1, 0)
        message = str(raised.exception)
        self.assertIn("test positions", message)
        self.assertIn(str(held_out), message)
        self.assertEqual(provider_readiness(partial).state, "blocked")

    def test_a_partial_test_origin_component_history_is_a_readiness_failure(self):
        synthetic = provider()
        inputs = synthetic.canonical_inputs
        held_out = synthetic.fold(1, 0).test_positions[-1]
        incomplete = dict(inputs.component_histories[held_out])
        incomplete.pop(next(iter(incomplete)))
        partial = replace(
            inputs,
            component_histories={
                **inputs.component_histories,
                held_out: incomplete,
            },
        )
        with self.assertRaises(ReadinessError):
            RealDataProvider(partial).fold_inputs(1, 0)


class ScoringLabelTests(unittest.TestCase):
    """The held-out rows are scored against the realised target, not the masked table.

    ``FoldInputs.labels`` and ``targets`` are masked as of the fold's first
    forecast origin, so every held-out endpoint — every endpoint after that
    cutoff — is NaN in them.  A scoring column read from that table would leave
    ``test_labels`` entirely NaN while the fit still returned finite
    predictions, which is the defect these tests pin.
    """

    def inputs_with_publication_dates(self):
        synthetic = provider()
        canonical = synthetic.canonical_inputs
        months = canonical.levels.index
        ends = [pd.Timestamp(month.end_time) for month in months]
        # Every node is published two months after its reference month, so the
        # training cutoffs cover the training endpoints and none of the held-out ones.
        dates = pd.DataFrame(
            {node: [end + pd.offsets.MonthEnd(2) for end in ends] for node in canonical.node_ids},
            index=months,
        )
        published_inputs = replace(canonical, endpoint_known_at=dates)
        fold = synthetic.fold(1, 0)
        return synthetic, RealDataProvider(published_inputs).fold_inputs(1, 0), fold

    def test_the_training_column_stays_publication_masked(self):
        _synthetic, inputs, fold = self.inputs_with_publication_dates()
        held_out = list(fold.test_positions)
        self.assertFalse(bool(inputs.fit_mask[held_out, 0].any()))
        self.assertTrue(bool(torch.isnan(inputs.targets[held_out, 0]).all()))
        self.assertTrue(bool(torch.isnan(torch.tensor(inputs.labels)[held_out]).all()))

    def test_the_scoring_column_is_the_realised_target_at_the_held_out_origins(self):
        synthetic, inputs, fold = self.inputs_with_publication_dates()
        levels = synthetic.canonical_inputs.levels
        scoring = np.array(inputs.scoring_labels, dtype=np.float64)
        held_out = list(fold.test_positions)
        self.assertTrue(np.isfinite(scoring[held_out]).all())
        expected = [
            1200.0 * (levels["CPIAUCNS"].iloc[position + 1] - levels["CPIAUCNS"].iloc[position])
            for position in held_out
        ]
        np.testing.assert_allclose(scoring[held_out], expected, rtol=1e-5, atol=1e-4)

    def test_the_fit_reports_finite_held_out_labels_from_the_scoring_column(self):
        _synthetic, inputs, fold = self.inputs_with_publication_dates()
        result = fit_one_fold(inputs, head=HEAD, neural=NEURAL, lam=0.0, seed=0)
        self.assertEqual(len(result.test_labels), len(fold.test_positions))
        self.assertTrue(np.isfinite(result.test_labels).all())
        np.testing.assert_allclose(
            result.test_labels,
            np.array([inputs.scoring_labels[p] for p in result.test_positions]),
            rtol=0,
            atol=0,
        )

    def test_a_fold_with_no_realised_held_out_label_is_refused(self):
        synthetic = provider()
        canonical = synthetic.canonical_inputs
        months = canonical.levels.index
        ends = [pd.Timestamp(month.end_time) for month in months]
        # Published only in 2010: nothing is realised inside the label bound.
        dates = pd.DataFrame(
            {node: [pd.Timestamp("2010-01-31")] * len(months) for node in canonical.node_ids},
            index=months,
        )
        truncated = replace(
            canonical,
            endpoint_known_at=dates,
            label_bound=months[40].end_time,
        )
        with self.assertRaises(ReadinessError) as raised:
            RealDataProvider(truncated).fold_inputs(1, 0)
        self.assertIn("realised CPI label", str(raised.exception))


class RealProviderTests(unittest.TestCase):
    def test_the_real_contract_assembles_the_same_bundle_as_the_synthetic_one(self):
        synthetic = provider()
        direct = RealDataProvider(synthetic.canonical_inputs)
        expected = synthetic.fold_inputs(1, 0)
        actual = direct.fold_inputs(1, 0)
        np.testing.assert_array_equal(
            actual.targets.numpy(), expected.targets.numpy()
        )
        self.assertEqual(actual.fit_mask.tolist(), expected.fit_mask.tolist())
        np.testing.assert_array_equal(np.array(actual.labels), np.array(expected.labels))
        self.assertEqual(actual.label_known_at, expected.label_known_at)
        self.assertEqual(actual.target_nodes, expected.target_nodes)

    def test_the_label_table_is_cpi_first_and_the_cpi_column_is_finite(self):
        synthetic = provider()
        inputs = synthetic.fold_inputs(1, 0)
        admitted = inputs.fit_mask[:, 0]
        self.assertGreater(int(admitted.sum()), 0)
        self.assertTrue(torch.isfinite(inputs.targets[admitted, 0]).all())

    def test_an_unknown_fold_or_horizon_raises(self):
        direct = RealDataProvider(provider().canonical_inputs)
        with self.assertRaises(ReadinessError):
            direct.fold_inputs(1, 7)
        with self.assertRaises(ReadinessError):
            direct.fold_inputs(3, 0)
        with self.assertRaises(ReadinessError):
            direct.fold_ids(2)

    def test_a_test_period_fold_is_refused_at_the_boundary(self):
        synthetic = provider()
        fold = synthetic.fold(1, 0)
        test_fold = FoldWindow(
            train_positions=fold.train_positions,
            validation_positions=fold.validation_positions,
            test_positions=fold.test_positions,
            purge_positions=fold.purge_positions,
            embargo_positions=fold.embargo_positions,
            month_ends=fold.month_ends,
            policy_identity=fold.policy_identity,
            fold_id=40,
        )
        with self.assertRaises(ReadinessError):
            replace(synthetic.canonical_inputs, folds={1: (test_fold,)})

    def test_empty_folds_are_refused(self):
        with self.assertRaises(ReadinessError):
            replace(provider().canonical_inputs, folds={})


class CanonicalReadinessTests(unittest.TestCase):
    def test_the_real_path_refuses_and_names_the_missing_prerequisite(self):
        with self.assertRaises(ReadinessError) as raised:
            canonical_provider()
        message = str(raised.exception)
        self.assertIn("PR #201 canonical quarterly fold path", message)
        for prerequisite in CANONICAL_PREREQUISITES:
            self.assertIn(prerequisite, message)

    def test_readiness_is_blocked_with_every_reason_before_the_inputs_exist(self):
        readiness = provider_readiness(None)
        self.assertEqual(readiness.state, "blocked")
        self.assertEqual(readiness.reasons, CANONICAL_PREREQUISITES)
        with self.assertRaises(ContractViolation):
            readiness.require()

    def test_readiness_is_ready_once_the_inputs_are_supplied(self):
        self.assertEqual(provider_readiness(provider().canonical_inputs).state, "ready")

    def test_the_real_provider_is_returned_only_with_inputs(self):
        synthetic = provider()
        returned = canonical_provider(synthetic.canonical_inputs)
        self.assertIsInstance(returned, RealDataProvider)
        self.assertEqual(returned.horizons, synthetic.horizons)


if __name__ == "__main__":
    unittest.main()
