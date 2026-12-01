"""Unit tests for Wave 1 light-graph model components."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

import torch

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT / "src"))
sys.path.insert(0, str(PROJECT / "scripts" / "diagnostics"))

from abacus_core.model.tcn import CausalTCN  # noqa: E402
import d066_synthetic as syn  # noqa: E402
import lg_models as lgm  # noqa: E402


def _param_count(module: torch.nn.Module) -> int:
    return sum(p.numel() for p in module.parameters())


class CausalLinearLagEncoderTests(unittest.TestCase):
    def setUp(self) -> None:
        syn.configure_cpu()

    def test_shape_and_lags_at_horizon_6(self) -> None:
        torch.manual_seed(0)
        enc6 = lgm.CausalLinearLagEncoder(in_features=6, horizon=6, hidden=16)
        enc1 = lgm.CausalLinearLagEncoder(in_features=1, horizon=6, hidden=16)
        self.assertEqual(enc6.lags, 31)
        self.assertEqual(enc1.lags, 31)

        x6 = torch.randn(4, 31, 5, 6)
        x1 = x6[..., :1]
        self.assertEqual(tuple(enc6(x6).shape), (4, 31, 5, 16))
        self.assertEqual(tuple(enc1(x1).shape), (4, 31, 5, 16))
        self.assertEqual(tuple(enc1(x6).shape), (4, 31, 5, 16))

    def test_single_channel_slices_channel_zero_only(self) -> None:
        torch.manual_seed(1)
        enc1 = lgm.CausalLinearLagEncoder(in_features=1, horizon=6, hidden=16)
        x = torch.randn(3, 31, 4, 6)
        x_alt = x.clone()
        x_alt[..., 1:] = torch.randn_like(x_alt[..., 1:]) * 100.0
        self.assertTrue(torch.equal(enc1(x), enc1(x_alt)))
        self.assertTrue(torch.equal(enc1(x), enc1(x[..., :1])))

    def test_causality_guard_3(self) -> None:
        torch.manual_seed(2)
        for in_features in (6, 1):
            enc = lgm.CausalLinearLagEncoder(in_features=in_features, horizon=6, hidden=16)
            x = torch.randn(2, 31, 3, 6)
            base = enc(x)
            for t in (0, 7, 15, 29):
                perturbed = x.clone()
                perturbed[:, t + 1 :, :, :] = torch.randn_like(perturbed[:, t + 1 :, :, :]) * 50.0
                out = enc(perturbed)
                self.assertTrue(
                    torch.equal(base[:, : t + 1], out[:, : t + 1]),
                    f"future steps leaked into t <= {t} for in_features={in_features}",
                )

    def test_affine_linearity(self) -> None:
        torch.manual_seed(3)
        enc = lgm.CausalLinearLagEncoder(in_features=6, horizon=6, hidden=16)
        x = torch.randn(2, 31, 3, 6)
        zero = torch.zeros_like(x)
        fx = enc(x)
        f0 = enc(zero)
        for scale in (2.5, -1.7, 0.3):
            lhs = enc(scale * x)
            rhs = scale * fx - (scale - 1.0) * f0
            torch.testing.assert_close(lhs, rhs, atol=1e-5, rtol=1e-5)

    def test_parameter_counts(self) -> None:
        enc6 = lgm.CausalLinearLagEncoder(in_features=6, horizon=6, hidden=16)
        enc1 = lgm.CausalLinearLagEncoder(in_features=1, horizon=6, hidden=16)
        tcn = CausalTCN(in_features=6, horizon=6, hidden=16)
        self.assertEqual(_param_count(enc6), 2992)
        self.assertEqual(_param_count(enc1), 512)
        self.assertEqual(_param_count(tcn), 2656)

    def test_invalid_inputs_raise(self) -> None:
        enc6 = lgm.CausalLinearLagEncoder(in_features=6, horizon=6, hidden=16)
        with self.assertRaises(ValueError):
            enc6(torch.randn(4, 31, 6))
        with self.assertRaises(ValueError):
            enc6(torch.randn(4, 31, 5, 4))


class ReadoutTests(unittest.TestCase):
    def setUp(self) -> None:
        syn.configure_cpu()

    def _make_readouts(self, hidden: int = 16) -> list[tuple[str, torch.nn.Module, int]]:
        return [
            ("LinearReadout", lgm.LinearReadout(2 * hidden), 2 * hidden),
            ("GatedLinearReadout", lgm.GatedLinearReadout(2 * hidden), 2 * hidden),
            ("ResidualMLPReadout", lgm.ResidualMLPReadout(hidden), 2 * hidden),
            ("HopwiseMLPDecoder", lgm.HopwiseMLPDecoder(hidden), 3 * hidden),
        ]

    def test_exact_zero_at_init_and_shape(self) -> None:
        torch.manual_seed(10)
        for name, readout, width in self._make_readouts():
            z = torch.randn(4, 5, width)
            out = readout(z)
            self.assertEqual(tuple(out.shape), (4, 5), name)
            self.assertTrue(torch.equal(out, torch.zeros(4, 5)), f"{name} not exact zero at init")

    def test_nonzero_gradient_after_one_backward(self) -> None:
        torch.manual_seed(11)
        for name, readout, width in self._make_readouts():
            z = torch.randn(4, 5, width)
            target = torch.ones(4, 5) * 2.5
            loss = ((readout(z) - target) ** 2).mean()
            loss.backward()
            has_nonzero = any(
                p.grad is not None and bool((p.grad != 0).any()) for p in readout.parameters()
            )
            self.assertTrue(has_nonzero, f"{name} had no non-zero parameter gradient")
            if isinstance(readout, lgm.GatedLinearReadout):
                self.assertEqual(float(readout.gamma.detach()), 0.0)
                self.assertTrue(bool((readout.out.weight.detach() != 0).any()))
                self.assertIsNotNone(readout.gamma.grad)
                self.assertNotEqual(float(readout.gamma.grad), 0.0)

    def test_wrong_width_raises(self) -> None:
        torch.manual_seed(12)
        for name, readout, width in self._make_readouts():
            for bad_width in (width - 1, width + 1):
                with self.subTest(readout=name, bad_width=bad_width):
                    with self.assertRaises(ValueError):
                        readout(torch.randn(2, 3, bad_width))
        hopwise = lgm.HopwiseMLPDecoder(16)
        with self.assertRaises(ValueError):
            hopwise(torch.randn(2, 3, 32))

    def test_residual_mlp_sums_branches_and_gated_scales_by_gamma(self) -> None:
        torch.manual_seed(13)
        res = lgm.ResidualMLPReadout(16, dropout=0.0)
        with torch.no_grad():
            res.linear.out.weight.fill_(0.25)
            res.mlp.out.weight.fill_(0.5)
        z = torch.randn(3, 4, 32)
        torch.testing.assert_close(res(z), res.linear(z) + res.mlp(z), atol=0.0, rtol=0.0)

        gated = lgm.GatedLinearReadout(32)
        with torch.no_grad():
            gated.gamma.fill_(1.5)
        torch.testing.assert_close(gated(z), 1.5 * gated.out(z).squeeze(-1), atol=0.0, rtol=0.0)


if __name__ == "__main__":
    unittest.main()
