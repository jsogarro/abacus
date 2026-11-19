"""Contract tests for the pooled ensemble MSE and the minimum-MSE selector."""

from __future__ import annotations

import unittest

import numpy as np

from abacus_core.experiment_contracts import ContractViolation
from abacus_core.tuning.selection import (
    Evaluation,
    pooled_ensemble_mse,
    select_min_mse,
)


class PooledEnsembleMseTest(unittest.TestCase):
    def test_mean_then_square_on_a_hand_computed_example(self) -> None:
        predictions = {
            0: np.array([1.0, 2.0]),
            1: np.array([3.0, 4.0]),
            2: np.array([5.0, 6.0]),
        }
        labels = np.array([2.0, 2.0])
        # Ensemble mean is (3, 4); residuals (-1, -2); squares (1, 4); mean 2.5.
        self.assertAlmostEqual(pooled_ensemble_mse(predictions, labels), 2.5)

    def test_it_is_not_the_mean_of_seed_specific_mses(self) -> None:
        predictions = {
            0: np.array([1.0, 2.0]),
            1: np.array([3.0, 4.0]),
            2: np.array([5.0, 6.0]),
        }
        labels = np.array([2.0, 2.0])
        seed_mses = [
            float(np.mean((labels - forecast) ** 2)) for forecast in predictions.values()
        ]
        # Seed-specific MSEs are 0.5, 2.5 and 12.5, mean 15.5/3, versus 2.5 pooled.
        self.assertAlmostEqual(float(np.mean(seed_mses)), 15.5 / 3)
        self.assertNotAlmostEqual(pooled_ensemble_mse(predictions, labels), float(np.mean(seed_mses)))

    def test_mask_drops_origins_for_every_seed(self) -> None:
        predictions = {0: np.array([1.0, 0.0]), 1: np.array([3.0, 0.0]), 2: np.array([5.0, 0.0])}
        labels = np.array([2.0, 100.0])
        mask = np.array([True, False])
        self.assertAlmostEqual(pooled_ensemble_mse(predictions, labels, mask), 1.0)

    def test_a_nested_round_subset_uses_the_same_definition(self) -> None:
        predictions = {0: np.array([1.0, 2.0])}
        labels = np.array([2.0, 2.0])
        self.assertAlmostEqual(pooled_ensemble_mse(predictions, labels, expected_seeds=(0,)), 0.5)

    def test_per_seed_masks_must_agree(self) -> None:
        predictions = {0: np.array([1.0, 2.0]), 1: np.array([1.0, 2.0]), 2: np.array([1.0, 2.0])}
        labels = np.array([2.0, 2.0])
        shared = np.array([True, False])
        self.assertAlmostEqual(
            pooled_ensemble_mse(predictions, labels, {0: shared, 1: shared, 2: shared}), 1.0
        )
        with self.assertRaises(ContractViolation):
            pooled_ensemble_mse(
                predictions,
                labels,
                {0: shared, 1: np.array([False, True]), 2: shared},
            )
        with self.assertRaises(ContractViolation):
            pooled_ensemble_mse(predictions, labels, {0: shared, 1: shared})

    def test_missing_seed_is_refused(self) -> None:
        with self.assertRaises(ContractViolation) as caught:
            pooled_ensemble_mse(
                {0: np.array([1.0]), 1: np.array([1.0])},
                np.array([2.0]),
            )
        self.assertIn("missing", str(caught.exception))

    def test_wrong_seed_set_is_refused(self) -> None:
        with self.assertRaises(ContractViolation):
            pooled_ensemble_mse(
                {0: np.array([1.0]), 1: np.array([1.0]), 2: np.array([1.0]), 3: np.array([1.0])},
                np.array([2.0]),
            )
        with self.assertRaises(ContractViolation):
            pooled_ensemble_mse({}, np.array([2.0]))
        with self.assertRaises(ContractViolation):
            pooled_ensemble_mse(
                {0: np.array([1.0]), 1: np.array([1.0]), 2: np.array([1.0])},
                np.array([2.0]),
                expected_seeds=(),
            )

    def test_shape_mismatch_is_refused(self) -> None:
        with self.assertRaises(ContractViolation):
            pooled_ensemble_mse(
                {0: np.array([1.0, 2.0]), 1: np.array([1.0]), 2: np.array([1.0, 2.0])},
                np.array([2.0, 2.0]),
            )
        with self.assertRaises(ContractViolation):
            pooled_ensemble_mse(
                {0: np.array([1.0]), 1: np.array([1.0]), 2: np.array([1.0])},
                np.array([2.0, 2.0]),
            )
        with self.assertRaises(ContractViolation):
            pooled_ensemble_mse(
                {0: np.array([[1.0]]), 1: np.array([[1.0]]), 2: np.array([[1.0]])},
                np.array([2.0]),
            )

    def test_non_finite_predictions_are_refused(self) -> None:
        for bad in (np.nan, np.inf, -np.inf):
            with self.assertRaises(ContractViolation):
                pooled_ensemble_mse(
                    {
                        0: np.array([1.0, bad]),
                        1: np.array([1.0, 1.0]),
                        2: np.array([1.0, 1.0]),
                    },
                    np.array([2.0, 2.0]),
                )

    def test_non_finite_labels_at_a_scored_origin_are_refused(self) -> None:
        with self.assertRaises(ContractViolation):
            pooled_ensemble_mse(
                {0: np.array([1.0]), 1: np.array([1.0]), 2: np.array([1.0])},
                np.array([np.nan]),
            )

    def test_an_empty_scored_set_is_refused(self) -> None:
        with self.assertRaises(ContractViolation):
            pooled_ensemble_mse(
                {0: np.array([1.0]), 1: np.array([1.0]), 2: np.array([1.0])},
                np.array([2.0]),
                np.array([False]),
            )
        with self.assertRaises(ContractViolation):
            pooled_ensemble_mse(
                {0: np.array([1.0]), 1: np.array([1.0]), 2: np.array([1.0])},
                np.array([2.0]),
                np.array([1.0]),
            )


class SelectMinMseTest(unittest.TestCase):
    def test_the_lowest_loss_wins_even_when_it_is_not_the_default(self) -> None:
        evaluations = [
            Evaluation("C-A4-N9-G30", 0.50),
            Evaluation("C-A1-N1-G15", 0.10),
            Evaluation("C-A4-N3-G20", 0.25),
        ]
        self.assertEqual(select_min_mse(evaluations), "C-A1-N1-G15")

    def test_an_incomplete_candidate_cannot_win(self) -> None:
        evaluations = [
            Evaluation("I-broken", 0.01, complete=False),
            Evaluation("I-works", 0.90),
        ]
        self.assertEqual(select_min_mse(evaluations), "I-works")

    def test_an_incomplete_candidate_is_ignored_even_with_a_non_finite_loss(self) -> None:
        evaluations = [
            Evaluation("I-broken", float("nan"), complete=False),
            Evaluation("I-works", 0.90),
        ]
        self.assertEqual(select_min_mse(evaluations), "I-works")

    def test_exact_ties_follow_the_lexicographically_lowest_id(self) -> None:
        evaluations = [
            Evaluation("C-A4-N9-G30", 0.25),
            Evaluation("C-A1-N1-G15", 0.25),
            Evaluation("C-A4-N1-G20", 0.25),
        ]
        self.assertEqual(select_min_mse(evaluations), "C-A1-N1-G15")
        self.assertEqual(select_min_mse(list(reversed(evaluations))), "C-A1-N1-G15")

    def test_the_tie_break_is_string_order_not_natural_order(self) -> None:
        """`I-N10` sorts before `I-N2` as text; a natural-order mutant would pick `I-N2`."""
        evaluations = [Evaluation("I-N2", 0.25), Evaluation("I-N10", 0.25)]
        self.assertEqual(select_min_mse(evaluations), "I-N10")
        self.assertEqual(select_min_mse(list(reversed(evaluations))), "I-N10")

    def test_no_complete_candidate_is_refused(self) -> None:
        with self.assertRaises(ContractViolation):
            select_min_mse([Evaluation("I-broken", 0.01, complete=False)])
        with self.assertRaises(ContractViolation):
            select_min_mse([])

    def test_duplicate_ids_are_refused(self) -> None:
        with self.assertRaises(ContractViolation):
            select_min_mse([Evaluation("I-a", 0.1), Evaluation("I-a", 0.2)])

    def test_an_invalid_evaluation_is_refused(self) -> None:
        with self.assertRaises(ContractViolation):
            Evaluation("", 0.1)
        with self.assertRaises(ContractViolation):
            Evaluation(" I-a", 0.1)
        with self.assertRaises(ContractViolation):
            Evaluation("I-a", float("inf"))


if __name__ == "__main__":
    unittest.main()
