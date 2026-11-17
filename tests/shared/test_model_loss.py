"""Task 4.3.1: masked multi-output loss and per-target SD standardisation (A-11, PR-12.2/12.3, PR-19.4, D-062)."""
import math
import unittest

import torch

from abacus_core.model.loss import TargetScale, fit_target_scale, label_mask, masked_mse, supervised_loss


class TargetScaleTests(unittest.TestCase):
    def test_fits_on_given_rows_only(self):
        y = torch.tensor([[1.0, 10.0], [3.0, 30.0], [100.0, 1000.0]])
        s = fit_target_scale(y, [0, 1])
        torch.testing.assert_close(s.mean, torch.tensor([2.0, 20.0]))
        torch.testing.assert_close(s.scale, torch.tensor([1.0, 10.0]))      # population SD, as fit_node_scaler

    def test_honours_mask(self):                                           # D-063: absent-node labels excluded
        y = torch.tensor([[1.0, 10.0], [3.0, 30.0], [5.0, 50.0]])
        mask = torch.tensor([[True, True], [True, False], [False, True]])
        torch.testing.assert_close(fit_target_scale(y, [0, 1, 2], mask).mean, torch.tensor([2.0, 30.0]))

    def test_ignores_non_finite(self):
        s = fit_target_scale(torch.tensor([[1.0], [math.nan], [3.0]]), [0, 1, 2])
        torch.testing.assert_close(s.mean, torch.tensor([2.0]))

    def test_no_data_gives_zero_mean_and_unit_scale(self):
        s = fit_target_scale(torch.tensor([[math.nan], [math.nan]]), [0, 1])
        torch.testing.assert_close(s.mean, torch.tensor([0.0]))
        torch.testing.assert_close(s.scale, torch.tensor([1.0]))

    def test_zero_spread_keeps_the_observed_mean(self):                # a target's error is measured from its level
        y = torch.tensor([[5.0, math.nan], [5.0, math.nan], [5.0, 50.0]])
        s = fit_target_scale(y, [0, 1, 2])
        torch.testing.assert_close(s.mean, torch.tensor([5.0, 50.0]))
        torch.testing.assert_close(s.scale, torch.tensor([1.0, 1.0]))

    def test_spread_too_small_for_float32_gives_unit_scale(self):
        s = fit_target_scale(torch.tensor([[1e-50], [2e-50], [3e-50]], dtype=torch.float64), [0, 1, 2])
        torch.testing.assert_close(s.scale, torch.tensor([1.0]))

    def test_one_dimensional_targets(self):
        self.assertEqual(fit_target_scale(torch.tensor([1.0, 2.0]), [0, 1]).mean.shape, (1,))

    def test_rejects_bad_rows_and_mask(self):
        for rows in [[], [0, 0], [-1], [3], [5], [0.0]]:
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                fit_target_scale(torch.ones(3, 1), rows)
        with self.assertRaises(ValueError):
            fit_target_scale(torch.ones(3, 1), [0], torch.ones(3, 2, dtype=torch.bool))
        with self.assertRaises(ValueError):
            fit_target_scale(torch.ones(3, 1), [0], torch.ones(3, 1))
        with self.assertRaises(ValueError):
            fit_target_scale(torch.ones(3, 2, 2), [0])


def batch():
    torch.manual_seed(0)
    pred = torch.randn(4, 3, requires_grad=True)
    y = torch.randn(4, 3)
    mask = torch.tensor([[1, 1, 0], [1, 0, 0], [0, 1, 1], [1, 1, 0]], dtype=torch.bool)
    return pred, y, mask


ONES = TargetScale(torch.zeros(3), torch.ones(3))


class MaskTests(unittest.TestCase):
    def test_label_mask_requires_presence(self):
        y_mask = torch.tensor([[True, True], [True, True]])
        present = torch.tensor([[True, False, True], [False, True, True]])
        expected = torch.tensor([[True, True], [False, True]])            # targets -> nodes (0, 2)
        torch.testing.assert_close(label_mask(y_mask, present, (0, 2)), expected)

    def test_label_mask_shape_errors(self):
        present = torch.ones(2, 3, dtype=torch.bool)
        y_mask = torch.ones(2, 2, dtype=torch.bool)
        bad = [(y_mask, torch.ones(3, 3, dtype=torch.bool), (0, 1)), (torch.ones(2, dtype=torch.bool), present, (0,)),
               (y_mask.float(), present, (0, 1)), (y_mask, present.float(), (0, 1)),
               (y_mask, present, (0, 3)), (y_mask, present, (0, -1)), (y_mask, present, (0, 1.0))]
        for args in bad:
            with self.subTest(args=args[2]), self.assertRaises(ValueError):
                label_mask(*args)


class LossTests(unittest.TestCase):
    def test_masked_mse_per_column(self):
        pred, y, mask = batch()
        expected = torch.stack([((pred[:, k] - y[:, k])[mask[:, k]] ** 2).mean() for k in range(3)])
        torch.testing.assert_close(masked_mse(pred, y, mask), expected)

    def test_empty_column_contributes_zero(self):
        pred, y, mask = batch()
        mask[:, 2] = False
        self.assertEqual(float(masked_mse(pred, y, mask)[2].detach()), 0.0)

    def test_invariant_4_zero_gradient_at_masked_steps(self):          # PR-19.4
        pred, y, mask = batch()
        supervised_loss(pred, y, mask, ONES, lam=0.2, n_aux=2).backward()
        self.assertTrue(bool((pred.grad[~mask] == 0).all()))
        self.assertTrue(bool((pred.grad[mask] != 0).all()))

    def test_nan_in_masked_label_leaves_gradients_finite(self):
        pred, y, mask = batch()
        y[~mask] = torch.tensor([math.nan, math.inf, -math.inf] * 5)[: int((~mask).sum())]
        loss = supervised_loss(pred, y, mask, ONES, lam=0.2, n_aux=2)
        loss.backward()
        self.assertTrue(bool(torch.isfinite(loss)))
        self.assertTrue(bool(torch.isfinite(pred.grad).all()))
        self.assertTrue(bool((pred.grad[~mask] == 0).all()))

    def test_nan_in_masked_prediction_leaves_gradients_finite(self):
        _, y, mask = batch()
        raw = torch.randn(4, 3)
        raw[~mask] = math.nan
        pred = raw.requires_grad_(True)
        loss = supervised_loss(pred, y, mask, ONES, lam=0.2, n_aux=2)
        loss.backward()
        self.assertTrue(bool(torch.isfinite(loss)))
        self.assertTrue(bool((pred.grad[~mask] == 0).all()))
        self.assertTrue(bool(torch.isfinite(pred.grad).all()))

    def test_formula(self):
        pred, y, mask = batch()
        scale = TargetScale(torch.zeros(3), torch.tensor([7.0, 2.0, 4.0]))
        per = masked_mse(pred, y, mask)
        expected = (per[0] + 0.2 * (per[1] / 4.0 + per[2] / 16.0) / 2) / 49.0   # PR-12.2 over s²_CPI; N = 2
        torch.testing.assert_close(supervised_loss(pred, y, mask, scale, lam=0.2, n_aux=2), expected)

    def test_minimiser_is_the_registered_objectives(self):            # PR-12.2: L_CPI + λ·(1/N)Σ L_j/s_j²
        # One shared prediction θ, CPI label 0 with s = 2, auxiliary label 1 with s = 1, λ = 0.2:
        # θ² + 0.2(θ − 1)² is minimised at θ = 1/6, whatever positive constant scales the loss.
        theta = torch.tensor(1 / 6, dtype=torch.float64, requires_grad=True)
        pred = torch.stack([theta, theta]).reshape(1, 2)
        y = torch.tensor([[0.0, 1.0]], dtype=torch.float64)
        scale = TargetScale(torch.zeros(2, dtype=torch.float64), torch.tensor([2.0, 1.0], dtype=torch.float64))
        supervised_loss(pred, y, torch.ones(1, 2, dtype=torch.bool), scale, lam=0.2, n_aux=1).backward()
        self.assertAlmostEqual(float(theta.grad), 0.0, places=12)

    def test_rejects_invalid_scale(self):
        pred, y, mask = batch()
        for scale in [torch.tensor([1.0, 0.0, 1.0]), torch.tensor([1.0, -1.0, 1.0]), torch.tensor([1.0, math.nan, 1.0]),
                      torch.ones(2)]:
            with self.subTest(scale=scale), self.assertRaises(ValueError):
                supervised_loss(pred, y, mask, TargetScale(torch.zeros(3), scale), lam=0.2, n_aux=2)
        with self.assertRaises(ValueError):
            supervised_loss(pred, y, mask, TargetScale(torch.tensor([0.0, math.inf, 0.0]), torch.ones(3)),
                            lam=0.2, n_aux=2)

    def test_fixed_n_denominator(self):
        pred, y, mask = batch()
        mask[:, 2] = False                                               # one aux absent: N stays 2
        per = masked_mse(pred, y, mask)
        torch.testing.assert_close(supervised_loss(pred, y, mask, ONES, lam=1.0, n_aux=2), per[0] + per[1] / 2)

    def test_lambda_zero_equals_all_aux_masked(self):                   # A-11: a mask-bit flip, D-045 bit-level
        pred_a, y, mask = batch()
        pred_b = pred_a.detach().clone().requires_grad_(True)
        loss_a = supervised_loss(pred_a, y, mask, ONES, lam=0.0, n_aux=2)
        off = mask.clone()
        off[:, 1:] = False
        loss_b = supervised_loss(pred_b, y, off, ONES, lam=0.2, n_aux=2)
        loss_a.backward()
        loss_b.backward()
        self.assertTrue(torch.equal(loss_a.detach().view(torch.int32), loss_b.detach().view(torch.int32)))
        self.assertTrue(torch.equal(pred_a.grad.view(torch.int32), pred_b.grad.view(torch.int32)))

    def test_cpi_only_single_target(self):
        pred, y, mask = batch()
        one = TargetScale(torch.zeros(1), torch.tensor([3.0]))
        torch.testing.assert_close(
            supervised_loss(pred[:, :1], y[:, :1], mask[:, :1], one, lam=0.2, n_aux=0),
            masked_mse(pred[:, :1], y[:, :1], mask[:, :1])[0] / 9.0,
        )

    def test_cpi_term_is_the_narrow_reduction_whatever_the_auxiliary_width(self):
        # float32 .sum(0) over a wide matrix may round differently, by platform; the CPI term must be the
        # explicitly computed one-column reduction in both lambda paths, value and gradient.
        g = torch.Generator().manual_seed(0)
        y = torch.randn(24, 4, generator=g)
        pred = torch.randn(24, 4, generator=g)
        mask = torch.ones(24, 4, dtype=torch.bool)
        scale = TargetScale(torch.zeros(4), torch.ones(4))
        off = mask.clone()
        off[:, 1:] = False
        narrow = pred[:, :1].clone().requires_grad_(True)
        expected = masked_mse(narrow, y[:, :1], mask[:, :1])[0]
        expected.backward()
        for lam, m in [(0.0, mask), (0.2, off)]:
            with self.subTest(lam=lam):
                p = pred.clone().requires_grad_(True)
                loss = supervised_loss(p, y, m, scale, lam=lam, n_aux=3)
                loss.backward()
                self.assertTrue(torch.equal(loss.detach().view(torch.int32), expected.detach().view(torch.int32)))
                self.assertTrue(torch.equal(p.grad[:, :1].view(torch.int32), narrow.grad.view(torch.int32)))
                self.assertTrue(bool((p.grad[:, 1:] == 0).all()))

    def test_rejects_bad_lambda_shapes_and_n_aux(self):
        pred, y, mask = batch()
        for lam in [-0.1, math.nan, math.inf]:
            with self.subTest(lam=lam), self.assertRaises(ValueError):
                supervised_loss(pred, y, mask, ONES, lam=lam, n_aux=2)
        with self.assertRaises(ValueError):
            supervised_loss(pred, y[:, :2], mask, ONES, lam=0.2, n_aux=2)
        with self.assertRaises(ValueError):
            supervised_loss(pred, y, mask.float(), ONES, lam=0.2, n_aux=2)
        with self.assertRaises(ValueError):
            masked_mse(pred, y, mask[:, :2])
        with self.assertRaises(ValueError):
            supervised_loss(pred, y, mask, ONES, lam=0.2, n_aux=29)       # K − 1 must equal N


if __name__ == "__main__":
    unittest.main()
