"""Task 4.3.1: masked multi-output loss and per-target SD standardisation (A-11, PR-12.2/12.3, PR-19.4, D-055)."""
import math
import unittest

import torch

from abacus_core.model.loss import TargetScale, fit_target_scale


class TargetScaleTests(unittest.TestCase):
    def test_fits_on_given_rows_only(self):
        y = torch.tensor([[1.0, 10.0], [3.0, 30.0], [100.0, 1000.0]])
        s = fit_target_scale(y, [0, 1])
        torch.testing.assert_close(s.mean, torch.tensor([2.0, 20.0]))
        torch.testing.assert_close(s.scale, torch.tensor([1.0, 10.0]))      # population SD, as fit_node_scaler

    def test_honours_mask(self):                                           # D-056: absent-node labels excluded
        y = torch.tensor([[1.0, 10.0], [3.0, 30.0], [5.0, 50.0]])
        mask = torch.tensor([[True, True], [True, False], [False, True]])
        torch.testing.assert_close(fit_target_scale(y, [0, 1, 2], mask).mean, torch.tensor([2.0, 30.0]))

    def test_ignores_non_finite(self):
        s = fit_target_scale(torch.tensor([[1.0], [math.nan], [3.0]]), [0, 1, 2])
        torch.testing.assert_close(s.mean, torch.tensor([2.0]))

    def test_no_data_or_zero_spread_passes_through(self):
        s = fit_target_scale(torch.tensor([[math.nan, 5.0], [math.nan, 5.0]]), [0, 1])
        torch.testing.assert_close(s.mean, torch.tensor([0.0, 0.0]))
        torch.testing.assert_close(s.scale, torch.tensor([1.0, 1.0]))

    def test_one_dimensional_targets(self):
        self.assertEqual(fit_target_scale(torch.tensor([1.0, 2.0]), [0, 1]).mean.shape, (1,))

    def test_rejects_bad_rows_and_mask(self):
        for rows in [[], [0, 0], [-1], [5], [0.0]]:
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                fit_target_scale(torch.ones(3, 1), rows)
        with self.assertRaises(ValueError):
            fit_target_scale(torch.ones(3, 1), [0], torch.ones(3, 2, dtype=torch.bool))
