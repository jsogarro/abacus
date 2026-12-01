"""Unit tests for Wave 1 light-graph model components."""
from __future__ import annotations

import inspect
import sys
import unittest
from pathlib import Path

import torch

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT / "src"))
sys.path.insert(0, str(PROJECT / "scripts" / "diagnostics"))

from abacus_core.model.rgat import RGATStack, RelationalGraphAttention  # noqa: E402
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
                assert readout.gamma.grad is not None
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


class CrossRelationAttentionTests(unittest.TestCase):
    def setUp(self) -> None:
        syn.configure_cpu()

    def test_exact_one_third_case(self) -> None:
        torch.manual_seed(20)
        layer = lgm.CrossRelationAttention(4, 6, num_relations=3, dropout=0.0, abstain=True)
        with torch.no_grad():
            layer.attn_src.zero_()
            layer.attn_dst.zero_()
        assert layer.abstain_logit is not None
        self.assertEqual(float(layer.abstain_logit.detach()), 0.0)

        x = torch.randn(2, 5, 3, 4)
        # Target 0 receives two in-edges in different relations: 1->0 (rel 0) and 2->0 (rel 1).
        edge_index = torch.tensor([[1, 2], [0, 0]], dtype=torch.int64)
        edge_type = torch.tensor([0, 1], dtype=torch.int64)
        out, attn = layer(x, edge_index, edge_type)

        expected_weight = torch.full((2, 5, 2), 1.0 / 3.0)
        torch.testing.assert_close(attn, expected_weight, atol=1e-6, rtol=1e-6)
        abstain_weight = 1.0 - attn.sum(dim=-1)
        torch.testing.assert_close(abstain_weight, torch.full((2, 5), 1.0 / 3.0), atol=1e-6, rtol=1e-6)

        m1 = x[:, :, 1] @ layer.weight[0]
        m2 = x[:, :, 2] @ layer.weight[1]
        expected_target0 = layer.root(x)[:, :, 0] + (m1 + m2) / 3.0
        torch.testing.assert_close(out[:, :, 0], expected_target0, atol=1e-6, rtol=1e-6)
        # Nodes 1 and 2 have no in-edges: output equals root(x) exactly.
        self.assertTrue(torch.equal(out[:, :, 1:], layer.root(x)[:, :, 1:]))
        self.assertIsInstance(layer, RelationalGraphAttention)

        # Without abstain, the same two cross-relation edges share 1/2 each (not 1.0 per relation).
        no_abstain = lgm.CrossRelationAttention(4, 6, num_relations=3, dropout=0.0, abstain=False)
        no_abstain.load_state_dict({k: v for k, v in layer.state_dict().items() if k != "abstain_logit"})
        out_half, attn_half = no_abstain(x, edge_index, edge_type)
        torch.testing.assert_close(attn_half, torch.full((2, 5, 2), 0.5), atol=1e-6, rtol=1e-6)
        torch.testing.assert_close(out_half[:, :, 0], layer.root(x)[:, :, 0] + 0.5 * (m1 + m2), atol=1e-6, rtol=1e-6)

    def test_v1_bit_identity_with_abstain_false_on_one_relation(self) -> None:
        edge_index = torch.tensor([[1, 2, 3, 2], [0, 0, 0, 1]], dtype=torch.int64)
        edge_type = torch.zeros(4, dtype=torch.int64)
        x = torch.randn(3, 6, 4, 8)
        present = torch.ones(3, 6, 4, dtype=torch.bool)
        present[0, :2, 2] = False

        torch.manual_seed(21)
        v1_layer = RelationalGraphAttention(8, 8, num_relations=3, dropout=0.1)
        torch.manual_seed(21)
        cr_layer = lgm.CrossRelationAttention(8, 8, num_relations=3, dropout=0.1, abstain=False)
        self.assertEqual(list(cr_layer.state_dict().keys()), list(v1_layer.state_dict().keys()))
        self.assertIsNone(cr_layer.abstain_logit)

        # Eval mode bit-identity.
        v1_layer.eval()
        cr_layer.eval()
        out_v1, attn_v1 = v1_layer(x, edge_index, edge_type, present)
        out_cr, attn_cr = cr_layer(x, edge_index, edge_type, present)
        self.assertTrue(torch.equal(out_v1, out_cr))
        self.assertTrue(torch.equal(attn_v1, attn_cr))

        # Train mode with dropout under identical RNG seed.
        v1_layer.train()
        cr_layer.train()
        torch.manual_seed(99)
        out_v1_tr, attn_v1_tr = v1_layer(x, edge_index, edge_type, present)
        torch.manual_seed(99)
        out_cr_tr, attn_cr_tr = cr_layer(x, edge_index, edge_type, present)
        self.assertTrue(torch.equal(out_v1_tr, out_cr_tr))
        self.assertTrue(torch.equal(attn_v1_tr, attn_cr_tr))

        # Full 2-layer stack bit-identity.
        torch.manual_seed(22)
        v1_stack = RGATStack(8, dropout=0.1, num_relations=3)
        torch.manual_seed(22)
        cr_stack = lgm.CrossRelationStack(8, dropout=0.1, num_relations=3, abstain=False)
        v1_stack.eval()
        cr_stack.eval()
        res_v1 = v1_stack(x, edge_index, edge_type, present)
        res_cr = cr_stack(x, edge_index, edge_type, present)
        self.assertTrue(torch.equal(res_v1.h, res_cr.h))
        for a, b in zip(res_v1.attention, res_cr.attention, strict=True):
            self.assertTrue(torch.equal(a, b))
        for a, b in zip(res_v1.embeddings, res_cr.embeddings, strict=True):
            self.assertTrue(torch.equal(a, b))

    def test_zero_in_edge_target_and_empty_graph_no_nan(self) -> None:
        torch.manual_seed(23)
        x = torch.randn(2, 4, 4, 6)
        empty_index = torch.empty((2, 0), dtype=torch.int64)
        empty_type = torch.empty((0,), dtype=torch.int64)
        partial_index = torch.tensor([[2], [1]], dtype=torch.int64)  # node 0 (CPI) has 0 in-edges
        partial_type = torch.tensor([0], dtype=torch.int64)

        for abstain in (True, False):
            layer = lgm.CrossRelationAttention(6, 6, num_relations=2, dropout=0.0, abstain=abstain)
            out_empty, attn_empty = layer(x, empty_index, empty_type)
            self.assertEqual(tuple(attn_empty.shape), (2, 4, 0))
            self.assertTrue(torch.isfinite(out_empty).all())
            self.assertTrue(torch.equal(out_empty, layer.root(x)))

            out_part, attn_part = layer(x, partial_index, partial_type)
            self.assertTrue(torch.isfinite(out_part).all())
            self.assertTrue(torch.isfinite(attn_part).all())
            self.assertTrue(torch.equal(out_part[:, :, 0], layer.root(x)[:, :, 0]))

            stack = lgm.CrossRelationStack(6, dropout=0.0, num_relations=2, abstain=abstain)
            stack_out = stack(x, empty_index, empty_type)
            self.assertTrue(torch.isfinite(stack_out.h).all())

    def test_absent_source_gets_weight_zero(self) -> None:
        torch.manual_seed(24)
        x = torch.randn(2, 4, 3, 6)
        edge_index = torch.tensor([[1, 2], [0, 0]], dtype=torch.int64)
        edge_type = torch.tensor([0, 1], dtype=torch.int64)
        present = torch.ones(2, 4, 3, dtype=torch.bool)
        present[:, -1, 2] = False  # candidate source 2 absent at origin step
        present[0, 0, 1] = False
        present[0, 0, 2] = False   # both sources absent at (0, 0)

        for abstain in (True, False):
            layer = lgm.CrossRelationAttention(6, 6, num_relations=2, dropout=0.0, abstain=abstain)
            out, attn = layer(x, edge_index, edge_type, present)
            self.assertTrue(torch.isfinite(out).all())
            self.assertTrue(torch.isfinite(attn).all())
            self.assertTrue(torch.equal(attn[:, -1, 1], torch.zeros(2)))
            self.assertTrue(torch.equal(attn[0, 0], torch.zeros(2)))
            self.assertTrue(torch.equal(out[0, 0, 0], layer.root(x)[0, 0, 0]))

    def test_abstain_logit_saturation_and_gradient(self) -> None:
        torch.manual_seed(25)
        x = torch.randn(2, 4, 3, 6)
        edge_index = torch.tensor([[1, 2], [0, 0]], dtype=torch.int64)
        edge_type = torch.tensor([0, 1], dtype=torch.int64)

        layer = lgm.CrossRelationAttention(6, 6, num_relations=2, dropout=0.0, abstain=True)
        no_abstain = lgm.CrossRelationAttention(6, 6, num_relations=2, dropout=0.0, abstain=False)
        no_abstain.load_state_dict({k: v for k, v in layer.state_dict().items() if k != "abstain_logit"})

        # Gradient flows to abstain_logit at init.
        out0, _ = layer(x, edge_index, edge_type)
        (out0[:, -1, 0] ** 2).mean().backward()
        assert layer.abstain_logit is not None
        assert layer.abstain_logit.grad is not None
        self.assertNotEqual(float(layer.abstain_logit.grad), 0.0)

        # +20 saturates to full abstention (edge weights ~0, output ~root(x)).
        with torch.no_grad():
            layer.abstain_logit.fill_(20.0)
            out_pos, attn_pos = layer(x, edge_index, edge_type)
            self.assertLess(float(attn_pos.max()), 1e-5)
            torch.testing.assert_close(out_pos, layer.root(x), atol=1e-4, rtol=1e-4)

            # -20 saturates to no abstention (matches abstain=False).
            layer.abstain_logit.fill_(-20.0)
            out_neg, attn_neg = layer(x, edge_index, edge_type)
            out_ref, attn_ref = no_abstain(x, edge_index, edge_type)
            torch.testing.assert_close(attn_neg, attn_ref, atol=1e-5, rtol=1e-5)
            torch.testing.assert_close(out_neg, out_ref, atol=1e-5, rtol=1e-5)

    def test_deferred_options_not_present(self) -> None:
        for cls in (lgm.CrossRelationAttention, lgm.CrossRelationStack):
            params = inspect.signature(cls.__init__).parameters
            self.assertIn("abstain", params)
            self.assertEqual(params["abstain"].kind, inspect.Parameter.KEYWORD_ONLY)
            self.assertIs(params["abstain"].default, True)
            for deferred in ("heads", "num_bases", "edge_dim"):
                self.assertNotIn(deferred, params, f"{cls.__name__} must not include deferred option {deferred}")


class SignPreservingTCNTests(unittest.TestCase):
    def setUp(self) -> None:
        syn.configure_cpu()

    def test_state_dict_matches_causal_tcn(self) -> None:
        torch.manual_seed(30)
        base = CausalTCN(in_features=6, horizon=6, hidden=16)
        torch.manual_seed(30)
        sp = lgm.SignPreservingTCN(in_features=6, horizon=6, hidden=16)
        self.assertIsInstance(sp, CausalTCN)
        self.assertEqual(list(sp.state_dict().keys()), list(base.state_dict().keys()))
        for key in base.state_dict():
            self.assertEqual(sp.state_dict()[key].shape, base.state_dict()[key].shape)
            self.assertTrue(torch.equal(sp.state_dict()[key], base.state_dict()[key]))
        self.assertEqual(_param_count(sp), 2656)

    def test_preserves_negative_entries_and_matches_causal_tcn_where_positive(self) -> None:
        torch.manual_seed(31)
        base = CausalTCN(in_features=6, horizon=6, hidden=16)
        sp = lgm.SignPreservingTCN(in_features=6, horizon=6, hidden=16)
        sp.load_state_dict(base.state_dict())

        x = torch.randn(4, 31, 5, 6)
        out_base = base(x)
        out_sp = sp(x)
        self.assertEqual(out_sp.shape, out_base.shape)
        self.assertTrue(bool((out_sp < 0).any()), "SignPreservingTCN output had no negative entries")
        positive = out_sp > 0
        self.assertTrue(bool(positive.any()))
        self.assertTrue(torch.equal(out_sp[positive], out_base[positive]))
        self.assertTrue(torch.equal(torch.relu(out_sp), out_base))

    def test_causality_guard_3(self) -> None:
        torch.manual_seed(32)
        sp = lgm.SignPreservingTCN(in_features=6, horizon=6, hidden=16)
        x = torch.randn(2, 31, 3, 6)
        base = sp(x)
        for t in (0, 7, 15, 29):
            perturbed = x.clone()
            perturbed[:, t + 1 :, :, :] = torch.randn_like(perturbed[:, t + 1 :, :, :]) * 50.0
            out = sp(perturbed)
            self.assertTrue(torch.equal(base[:, : t + 1], out[:, : t + 1]), f"future leaked into t <= {t}")

    def test_invalid_rank_raises_and_deferred_symbols_absent(self) -> None:
        sp = lgm.SignPreservingTCN(in_features=6, horizon=6, hidden=16)
        with self.assertRaises(ValueError):
            sp(torch.randn(2, 31, 6))
        for absent in ("DirectLagStack", "CellSpec", "REGISTRY", "build_cell"):
            self.assertFalse(hasattr(lgm, absent), f"{absent} must not be implemented in Wave 1")


if __name__ == "__main__":
    unittest.main()
