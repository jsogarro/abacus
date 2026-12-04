"""Task 4.2.1: the causal TCN's shape and pre-registered receptive field."""
import unittest

import torch

from abacus_core.model.tcn import (
    DILATIONS_BY_HORIZON, HIDDEN_WIDTH, KERNEL_SIZE, RECEPTIVE_FIELD_BAND, RECEPTIVE_FIELD_CAP,
    CausalTCN, LagLinearEncoder, dilations_for_horizon, receptive_field,
)


class ReceptiveFieldTests(unittest.TestCase):
    def test_pre_registered_dilations(self):
        self.assertEqual(KERNEL_SIZE, 3)
        self.assertEqual(dilations_for_horizon(1), (1, 2, 4))
        self.assertEqual(dilations_for_horizon(6), (1, 2, 4, 8))
        self.assertEqual(dilations_for_horizon(12), (1, 2, 4, 8))

    def test_receptive_field_by_horizon(self):
        fields = {h: receptive_field(KERNEL_SIZE, d) for h, d in DILATIONS_BY_HORIZON.items()}
        self.assertEqual(fields, {1: 15, 3: 23, 6: 31, 12: 31})
        for horizon, field in fields.items():
            low, high = RECEPTIVE_FIELD_BAND[horizon]
            self.assertTrue(low <= field <= high <= RECEPTIVE_FIELD_CAP)

    def test_unregistered_horizon_is_refused(self):
        for horizon in (0, 2, 24):
            with self.subTest(horizon=horizon), self.assertRaises(ValueError):
                CausalTCN(in_features=6, horizon=horizon)

    def test_measured_receptive_field_equals_the_declared_one(self):
        """An impulse at step 0 reaches exactly receptive_field output steps."""
        for horizon in DILATIONS_BY_HORIZON:
            with self.subTest(horizon=horizon):
                torch.manual_seed(0)
                model = CausalTCN(in_features=1, horizon=horizon).eval()
                for parameter in model.parameters():
                    torch.nn.init.constant_(parameter, 0.5)   # all-positive: ReLU cannot hide a path
                steps = model.receptive_field + 10
                zero = torch.zeros(1, steps, 1, 1)
                impulse = zero.clone()
                impulse[0, 0, 0, 0] = 1.0
                with torch.no_grad():
                    moved = (model(impulse) - model(zero)).abs().sum(dim=(0, 2, 3)) > 0
                self.assertEqual(int(moved.sum()), model.receptive_field)
                self.assertTrue(bool(moved[: model.receptive_field].all()))


class ShapeTests(unittest.TestCase):
    def test_output_shape_and_default_width(self):
        model = CausalTCN(in_features=6, horizon=6)
        out = model(torch.randn(4, 31, 30, 6))
        self.assertEqual(tuple(out.shape), (4, 31, 30, HIDDEN_WIDTH))
        self.assertEqual(HIDDEN_WIDTH, 16)

    def test_weights_are_shared_across_nodes(self):
        torch.manual_seed(0)
        model = CausalTCN(in_features=6, horizon=1).eval()
        x = torch.randn(2, 15, 5, 6)
        with torch.no_grad():
            out = model(x)
            swapped = model(x[:, :, [4, 3, 2, 1, 0]])
        self.assertTrue(torch.equal(out[:, :, [4, 3, 2, 1, 0]], swapped))

    def test_left_padding_is_zeros(self):
        """With every weight and bias at 0.5 and an input of ones, a padded tap adds nothing.

        Step 0 has one real tap and the last step has three, so their outputs
        differ by exactly two taps' worth. Replicate padding would make them equal.
        """
        model = CausalTCN(in_features=6, horizon=6).eval()
        for layer in model.layers:
            for parameter in layer.parameters():
                torch.nn.init.constant_(parameter, 0.5)
            channels = layer.conv.in_channels
            with self.subTest(left_pad=layer.left_pad), torch.no_grad():
                out = layer(torch.ones(3, channels, 40))
                self.assertTrue(torch.all(out[:, :, 0] == 0.5 * channels * 1 + 0.5))
                self.assertTrue(torch.all(out[:, :, -1] == 0.5 * channels * 3 + 0.5))

    def test_output_passes_through_a_relu(self):
        torch.manual_seed(0)
        model = CausalTCN(in_features=6, horizon=1).eval()
        with torch.no_grad():
            out = model(torch.randn(8, 15, 5, 6))
        self.assertGreaterEqual(float(out.min()), 0.0)
        self.assertTrue(bool((out == 0).any()))

    def test_a_kernel_that_leaves_the_band_is_refused(self):
        with self.assertRaises(ValueError):
            CausalTCN(in_features=6, horizon=1, kernel_size=5)     # receptive field 29, band 13-15

    def test_rejects_wrong_rank(self):
        with self.assertRaises(ValueError):
            CausalTCN(in_features=6, horizon=1)(torch.randn(4, 15, 6))


class LagLinearEncoderTests(unittest.TestCase):
    def test_output_shape_matches_the_tcn_layout(self):
        torch.manual_seed(0)
        x = torch.randn(2, 8, 5, 6)
        out = LagLinearEncoder(6, 4, lags=3)(x)
        self.assertEqual(tuple(out.shape), (2, 8, 5, 4))

    def test_origin_step_reads_only_the_last_lags_months(self):
        torch.manual_seed(0)
        lags, time = 3, 8
        encoder = LagLinearEncoder(2, 5, lags=lags).eval()
        x = torch.randn(1, time, 4, 2)
        with torch.no_grad():
            origin = encoder(x)[:, -1]
            earlier = x.clone()
            earlier[:, : time - lags] += 10.0
            self.assertTrue(torch.equal(encoder(earlier)[:, -1], origin))
            at_lag = x.clone()
            at_lag[:, time - lags] += 10.0
            self.assertFalse(torch.equal(encoder(at_lag)[:, -1], origin))

    def test_rejects_bad_lags(self):
        for lags in (0, -1, 1.0, True):
            with self.subTest(lags=lags), self.assertRaises(ValueError):
                LagLinearEncoder(2, 4, lags=lags)


if __name__ == "__main__":
    unittest.main()
