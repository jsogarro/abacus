"""Unit tests for Wave 1 light-graph model components."""
from __future__ import annotations

import copy
import dataclasses
import hashlib
import inspect
import json
from pathlib import Path
import sys
from typing import cast
import unittest

import numpy as np
import torch

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT / "src"))
sys.path.insert(0, str(PROJECT / "scripts" / "diagnostics"))

from abacus_core.model import training  # noqa: E402
from abacus_core.model.decoder import MLPDecoder, STGNN  # noqa: E402
from abacus_core.model.rgat import RGATStack, RelationalGraphAttention  # noqa: E402
from abacus_core.model.tcn import CausalTCN  # noqa: E402
import d066_leakdown as leak  # noqa: E402
import d066_synthetic as syn  # noqa: E402
import lg_models as lgm  # noqa: E402
import lg_synthetic as lgs  # noqa: E402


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
                with self.subTest(readout=name, bad_width=bad_width), self.assertRaises(ValueError):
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

    def test_keyword_only_options_signature(self) -> None:
        expected = {"abstain": True, "heads": 1, "num_bases": None, "edge_dim": 0}
        for cls in (lgm.CrossRelationAttention, lgm.CrossRelationStack):
            params = inspect.signature(cls.__init__).parameters
            for name, default in expected.items():
                self.assertIn(name, params, f"{cls.__name__} missing option {name}")
                self.assertEqual(params[name].kind, inspect.Parameter.KEYWORD_ONLY)
                self.assertEqual(params[name].default, default)

    def test_heads_two_output_width_16_and_validation(self) -> None:
        torch.manual_seed(26)
        x = torch.randn(2, 4, 4, 16)
        edge_index = torch.tensor([[1, 2, 3], [0, 0, 1]], dtype=torch.int64)
        edge_type = torch.tensor([0, 1, 0], dtype=torch.int64)
        present = torch.ones(2, 4, 4, dtype=torch.bool)
        present[:, -1, 2] = False

        layer_h2 = lgm.CrossRelationAttention(16, 16, num_relations=2, dropout=0.0, abstain=True, heads=2)
        out_h2, attn_h2 = layer_h2(x, edge_index, edge_type, present)
        self.assertEqual(tuple(out_h2.shape), (2, 4, 4, 16))
        self.assertEqual(tuple(attn_h2.shape), (2, 4, 3))
        self.assertTrue(torch.isfinite(out_h2).all())
        self.assertTrue(torch.equal(attn_h2[:, -1, 1], torch.zeros(2)))

        # Two heads of width 8 produce distinct outputs from single-head attention with identical weights.
        layer_h1 = lgm.CrossRelationAttention(16, 16, num_relations=2, dropout=0.0, abstain=True, heads=1)
        layer_h1.load_state_dict(layer_h2.state_dict())
        out_h1, _ = layer_h1(x, edge_index, edge_type, present)
        self.assertFalse(torch.allclose(out_h2[:, :, 0], out_h1[:, :, 0]))

        stack_h2 = lgm.CrossRelationStack(16, dropout=0.0, num_relations=2, abstain=True, heads=2)
        res = stack_h2(x, edge_index, edge_type, present)
        self.assertEqual(tuple(res.h.shape), (2, 4, 4, 16))
        self.assertTrue(torch.isfinite(res.h).all())

        for bad_heads in (0, 3):
            with self.subTest(bad_heads=bad_heads), self.assertRaises(ValueError):
                lgm.CrossRelationAttention(16, 16, num_relations=2, heads=bad_heads)

    def test_num_bases_two_has_two_basis_tensors_shared_across_root_core_candidate(self) -> None:
        torch.manual_seed(27)
        layer = lgm.CrossRelationAttention(8, 16, num_relations=3, dropout=0.0, abstain=True, num_bases=2)
        assert layer.bases is not None
        assert layer.basis_coeff is not None
        assert layer.root_bias is not None
        self.assertEqual(tuple(layer.bases.shape), (2, 8, 16))
        self.assertEqual(len(layer.bases), 2)
        self.assertEqual(tuple(layer.basis_coeff.shape), (4, 2))  # 3 relations + 1 root
        param_names = {name for name, _ in layer.named_parameters()}
        self.assertNotIn("weight", param_names)
        self.assertNotIn("root.weight", param_names)

        # Verify exact 1/3 formula using the two shared bases for root, core (0), candidate (1).
        with torch.no_grad():
            layer.attn_src.zero_()
            layer.attn_dst.zero_()
        x = torch.randn(2, 3, 3, 8)
        edge_index = torch.tensor([[1, 2], [0, 0]], dtype=torch.int64)
        edge_type = torch.tensor([0, 1], dtype=torch.int64)
        out, attn = layer(x, edge_index, edge_type)
        torch.testing.assert_close(attn, torch.full((2, 3, 2), 1.0 / 3.0), atol=1e-6, rtol=1e-6)

        w_all = torch.einsum("kb,bfo->kfo", layer.basis_coeff, layer.bases)
        w_core, w_cand, w_root = w_all[0], w_all[1], w_all[3]
        expected_root = x @ w_root + layer.root_bias
        m_core = x[:, :, 1] @ w_core
        m_cand = x[:, :, 2] @ w_cand
        torch.testing.assert_close(out[:, :, 0], expected_root[:, :, 0] + (m_core + m_cand) / 3.0, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(out[:, :, 1:], expected_root[:, :, 1:], atol=1e-5, rtol=1e-5)

        stack = lgm.CrossRelationStack(16, dropout=0.0, num_relations=3, abstain=True, num_bases=2)
        stack_out = stack(torch.randn(2, 3, 3, 16), edge_index, edge_type)
        self.assertEqual(tuple(stack_out.h.shape), (2, 3, 3, 16))
        self.assertTrue(torch.isfinite(stack_out.h).all())

        with self.assertRaises(ValueError):
            lgm.CrossRelationAttention(8, 16, num_relations=3, num_bases=0)

    def test_edge_dim_two_matches_edge_dim_zero_at_init_and_learns(self) -> None:
        torch.manual_seed(28)
        layer_ea = lgm.CrossRelationAttention(8, 8, num_relations=2, dropout=0.0, abstain=True, edge_dim=2)
        layer_0 = lgm.CrossRelationAttention(8, 8, num_relations=2, dropout=0.0, abstain=True, edge_dim=0)
        layer_0.load_state_dict({k: v for k, v in layer_ea.state_dict().items() if k != "edge_proj.weight"})
        assert layer_ea.edge_proj is not None
        self.assertIsNone(layer_ea.edge_proj.bias)
        self.assertTrue(torch.equal(layer_ea.edge_proj.weight, torch.zeros(1, 2)))

        x = torch.randn(2, 4, 3, 8)
        edge_index = torch.tensor([[1, 2], [0, 0]], dtype=torch.int64)
        edge_type = torch.tensor([0, 1], dtype=torch.int64)
        edge_attr = lgm.build_edge_attr(
            torch.tensor([0.01, 0.15], dtype=torch.float64),
            torch.tensor([1.0, -1.0], dtype=torch.float64),
        )
        self.assertEqual(tuple(edge_attr.shape), (2, 2))
        torch.testing.assert_close(edge_attr[:, 0], torch.tensor([2.0, -torch.log10(torch.tensor(0.15))]), atol=1e-5, rtol=1e-5)

        out_ea, attn_ea = layer_ea(x, edge_index, edge_type, edge_attr=edge_attr)
        out_0, attn_0 = layer_0(x, edge_index, edge_type)
        self.assertTrue(torch.equal(out_ea, out_0))
        self.assertTrue(torch.equal(attn_ea, attn_0))

        # Gradient flows to edge_proj.weight and non-zero weight changes attention.
        (out_ea[:, -1, 0] ** 2).mean().backward()
        assert layer_ea.edge_proj.weight.grad is not None
        self.assertTrue(bool((layer_ea.edge_proj.weight.grad != 0).any()))

        with torch.no_grad():
            layer_ea.edge_proj.weight.fill_(1.5)
            out_shifted, attn_shifted = layer_ea(x, edge_index, edge_type, edge_attr=edge_attr)
            self.assertFalse(torch.allclose(attn_shifted, attn_0))
            self.assertFalse(torch.allclose(out_shifted[:, :, 0], out_0[:, :, 0]))
            # Absent source still receives exact 0 weight even with large edge_attr logits.
            present = torch.ones(2, 4, 3, dtype=torch.bool)
            present[:, -1, 1] = False
            _, attn_masked = layer_ea(x, edge_index, edge_type, present, edge_attr=edge_attr)
            self.assertTrue(torch.equal(attn_masked[:, -1, 0], torch.zeros(2)))

        # Missing or mis-shaped edge_attr raises when edge_dim > 0 and E > 0.
        with self.assertRaises(ValueError):
            layer_ea(x, edge_index, edge_type)
        with self.assertRaises(ValueError):
            layer_ea(x, edge_index, edge_type, edge_attr=torch.zeros(2, 3))

        # Stack propagates edge_attr identically to edge_dim=0 at init.
        torch.manual_seed(29)
        stack_ea = lgm.CrossRelationStack(8, dropout=0.0, num_relations=2, abstain=True, edge_dim=2)
        stack_0 = lgm.CrossRelationStack(8, dropout=0.0, num_relations=2, abstain=True, edge_dim=0)
        stack_0.load_state_dict({k: v for k, v in stack_ea.state_dict().items() if "edge_proj" not in k})
        res_ea = stack_ea(x, edge_index, edge_type, edge_attr=edge_attr)
        res_0 = stack_0(x, edge_index, edge_type)
        self.assertTrue(torch.equal(res_ea.h, res_0.h))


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

    def test_invalid_rank_raises(self) -> None:
        sp = lgm.SignPreservingTCN(in_features=6, horizon=6, hidden=16)
        with self.assertRaises(ValueError):
            sp(torch.randn(2, 31, 6))


class DirectLagStackTests(unittest.TestCase):
    def setUp(self) -> None:
        syn.configure_cpu()

    def test_output_and_skip_widths_16_and_31(self) -> None:
        torch.manual_seed(33)
        stack = lgm.DirectLagStack(lags=31, hidden=16, dropout=0.0, abstain=True)
        l0, l1 = stack.layers[0], stack.layers[1]
        assert isinstance(l0, lgm.CrossRelationAttention)
        assert isinstance(l1, lgm.CrossRelationAttention)
        self.assertEqual(tuple(l0.weight.shape), (3, 31, 16))
        self.assertEqual(tuple(l1.weight.shape), (3, 16, 16))

        edge_index = torch.tensor([[1, 2], [0, 0]], dtype=torch.int64)
        edge_type = torch.tensor([0, 1], dtype=torch.int64)

        # 3D [B, N, 31] direct value-lag input.
        lags_3d = torch.randn(3, 4, 31)
        out_3d = stack(lags_3d, edge_index, edge_type)
        self.assertEqual(tuple(out_3d.h.shape), (3, 4, 16))
        self.assertEqual(tuple(out_3d.skip.shape), (3, 4, 31))
        self.assertTrue(torch.equal(out_3d.skip, lags_3d))
        self.assertTrue(torch.isfinite(out_3d.h).all())

        # 4D raw panel [B, T, N, 6] and ValueLagExtractor produce identical outputs.
        x = torch.randn(2, 31, 4, 6)
        extractor = lgm.ValueLagExtractor(horizon=6)
        self.assertEqual(_param_count(extractor), 0)
        lags_4d = extractor(x)
        self.assertEqual(tuple(lags_4d.shape), (2, 31, 4, 31))
        # At origin step t=30, lag vector equals the 31 value lags of each node.
        self.assertTrue(torch.equal(lags_4d[:, -1], x[:, :, :, 0].permute(0, 2, 1)))

        out_panel = stack(x, edge_index, edge_type)
        out_lags = stack(lags_4d, edge_index, edge_type)
        self.assertEqual(tuple(out_panel.h.shape), (2, 31, 4, 16))
        self.assertEqual(tuple(out_panel.skip.shape), (2, 31, 4, 31))
        self.assertTrue(torch.equal(out_panel.h, out_lags.h))
        self.assertTrue(torch.equal(out_panel.skip, out_lags.skip))

    def test_causality_guard_3_and_value_channel_only(self) -> None:
        torch.manual_seed(34)
        stack = lgm.DirectLagStack(lags=31, hidden=16, dropout=0.0, abstain=True)
        x = torch.randn(2, 31, 4, 6)
        edge_index = torch.tensor([[1, 2], [0, 0]], dtype=torch.int64)
        edge_type = torch.tensor([0, 1], dtype=torch.int64)
        base = stack(x, edge_index, edge_type)

        for t in (0, 7, 15, 29):
            perturbed = x.clone()
            perturbed[:, t + 1 :, :, :] = torch.randn_like(perturbed[:, t + 1 :, :, :]) * 50.0
            out = stack(perturbed, edge_index, edge_type)
            self.assertTrue(torch.equal(base.skip[:, : t + 1], out.skip[:, : t + 1]), f"skip leaked at t <= {t}")
            self.assertTrue(torch.equal(base.h[:, : t + 1], out.h[:, : t + 1]), f"h leaked at t <= {t}")

        x_alt_ch = x.clone()
        x_alt_ch[..., 1:] = torch.randn_like(x_alt_ch[..., 1:]) * 100.0
        out_alt = stack(x_alt_ch, edge_index, edge_type)
        self.assertTrue(torch.equal(base.skip, out_alt.skip))
        self.assertTrue(torch.equal(base.h, out_alt.h))

    def test_invalid_inputs_raise(self) -> None:
        stack = lgm.DirectLagStack(lags=31, hidden=16)
        edge_index = torch.tensor([[1], [0]], dtype=torch.int64)
        edge_type = torch.tensor([0], dtype=torch.int64)
        with self.assertRaises(ValueError):
            stack(torch.randn(2, 4, 16), edge_index, edge_type)
        with self.assertRaises(ValueError):
            stack(torch.randn(4, 31), edge_index, edge_type)


def _module_sha(module: torch.nn.Module, keys: tuple[str, ...] | None = None) -> str:
    import hashlib

    h = hashlib.sha256()
    params = dict(module.named_parameters())
    names = keys if keys is not None else tuple(params.keys())
    for name in names:
        h.update(name.encode())
        h.update(params[name].detach().cpu().numpy().tobytes())
    return h.hexdigest()


class RegistryAndBuildCellTests(unittest.TestCase):
    _PLAN_29_ORDER: tuple[str, ...] = (
        "A00", "A0M", "A0R", "A0W", "A0S", "A0H", "A10", "A01", "A11", "A11v", "A11g", "A1M", "R1",
        "G00", "Gq10", "G20", "G10", "G1X", "G01", "G11",
        "P11", "PL0", "S-d32", "S-h2", "S-b2", "S-ea", "S-direct", "S-anchor", "S-mlp",
    )

    def setUp(self) -> None:
        syn.configure_cpu()

    def test_registry_names_equal_29_id_plan_table_and_eligibility_counts(self) -> None:
        self.assertIsInstance(lgm.REGISTRY, tuple)
        self.assertEqual(len(lgm.REGISTRY), 29)
        self.assertFalse(hasattr(lgm, "PENDING_CONFIRMATION"))
        self.assertFalse(hasattr(lgm, "PENDING_STATUS"))

        names = tuple(spec.name for spec in lgm.REGISTRY)
        self.assertEqual(names, self._PLAN_29_ORDER)
        self.assertEqual(len(set(names)), 29)

        # Eligibility counts over all 29: 2 control, 19 candidate, 1 reference, 7 secondary.
        statuses = [spec.status for spec in lgm.REGISTRY]
        counts = {s: statuses.count(s) for s in ("control", "candidate", "reference", "secondary")}
        self.assertEqual(counts, {"control": 2, "candidate": 19, "reference": 1, "secondary": 7})

    def test_cell_spec_metadata_pc2_generators_and_control(self) -> None:
        by_name = {spec.name: spec for spec in lgm.REGISTRY}
        for spec in lgm.REGISTRY:
            self.assertIn(spec.pc2_variant, lgm.VALID_PC2_VARIANTS)
            self.assertTrue(spec.generators)
            if spec.status == "control":
                self.assertIsNone(spec.control)
            else:
                for gen in spec.generators:
                    self.assertIn(spec.control_for(gen), ("A00", "G00"))

        self.assertEqual(by_name["A11g"].pc2_variant, "gated_gamma")
        self.assertEqual(by_name["S-mlp"].pc2_variant, "dual_output")
        self.assertEqual(by_name["S-anchor"].pc2_variant, "frozen_head")
        for gated_name, base in (("A0M", "A00"), ("A0R", "A00"), ("A1M", "A11")):
            self.assertEqual(by_name[gated_name].pc2_variant, "gated_c0")
            self.assertEqual(by_name[gated_name].base_cell, base)
            self.assertFalse(by_name[gated_name].has_network)
        self.assertEqual(by_name["R1"].pc2_variant, "zero_correction")
        self.assertIsNone(by_name["R1"].base_cell)
        self.assertFalse(by_name["R1"].has_network)

        # P11 / S-* (except S-ea) map known1hop/falseedge -> A00 and screened/twohop -> G00.
        for pkg in ("P11", "S-d32", "S-h2", "S-b2", "S-direct", "S-anchor", "S-mlp"):
            self.assertEqual(by_name[pkg].control_for("known1hop"), "A00")
            self.assertEqual(by_name[pkg].control_for("falseedge"), "A00")
            self.assertEqual(by_name[pkg].control_for("screened"), "G00")
            self.assertEqual(by_name[pkg].control_for("twohop"), "G00")
        self.assertEqual(by_name["S-ea"].generators, ("screened",))
        self.assertEqual(by_name["S-ea"].control_for("screened"), "G00")
        self.assertEqual(by_name["Gq10"].generators, ("screened",))
        self.assertEqual(by_name["PL0"].generators, ("screened", "twohop"))
        self.assertEqual(by_name["PL0"].control_for("screened"), "G00")

    def test_registry_sha256_is_stable_and_sensitive(self) -> None:
        digest1 = lgm.registry_sha256()
        digest2 = lgm.registry_sha256()
        self.assertEqual(len(digest1), 64)
        self.assertEqual(digest1, digest2)
        subset_digest = lgm.registry_sha256(lgm.REGISTRY[:-1])
        self.assertNotEqual(digest1, subset_digest)

        # Changing one cell option changes the registry hash.
        mutated = tuple(
            dataclasses.replace(s, options=(("out_weight_decay", 2.0),)) if s.name == "A0W" else s
            for s in lgm.REGISTRY
        )
        self.assertNotEqual(digest1, lgm.registry_sha256(mutated))

    def test_non_network_cells_raise_on_build_cell(self) -> None:
        fold = lgs.from_d066(syn.make_fold(5, "noise", n_train=24, n_test=12))
        cfg = syn.FitConfig(epochs=2)
        for name in ("R1", "A0M", "A0R", "A1M"):
            spec = lgm.cell_spec(name)
            with self.subTest(cell=name), self.assertRaises(ValueError):
                lgm.build_cell(spec, fold, 5, cfg)

    def test_a00_and_g00_init_sha_equal_d066_fit_arm(self) -> None:
        d066_fold = syn.make_fold(5, "strong", n_train=24, n_test=12)
        gfold = lgs.from_d066(d066_fold)
        cfg = syn.FitConfig(epochs=2)
        arm_out = syn._fit_arm(d066_fold, 5, cfg)

        for name in ("A00", "G00"):
            model, head, _ = lgm.build_cell(lgm.cell_spec(name), gfold, 5, cfg)
            self.assertEqual(syn._state_sha256(model, head), arm_out.init_state_sha256, name)

    def test_homologous_weight_sharing_and_rng_state_restoration(self) -> None:
        fold = lgs.make_two_hop_fold(5, "strong", n_train=24, n_test=12)
        cfg = syn.FitConfig(epochs=2)
        neural_specs = tuple(s for s in lgm.REGISTRY if s.has_network)
        self.assertEqual(len(neural_specs), 25)

        built: dict[str, tuple[STGNN, object, torch.Tensor]] = {}
        forward_shas: dict[str, str] = {}
        for spec in neural_specs:
            model, head, _ = lgm.build_cell(spec, fold, 5, cfg)
            rng_after = torch.get_rng_state().clone()
            built[spec.name] = (model, head, rng_after)
            forward_shas[spec.name] = syn._state_sha256(model, head)

        # Capture the expected post-construction RNG state S independently by replaying d066's exact sequence.
        torch.manual_seed(5)
        _ = syn.build_head(cast(syn.Fold, fold))
        _ = CausalTCN(syn.FEATURES, syn.HORIZON, cfg.hidden)
        _ = RGATStack(cfg.hidden, dropout=cfg.dropout)
        _ = MLPDecoder(cfg.hidden, dropout=cfg.dropout)
        ref_rng = torch.get_rng_state().clone()
        for name, (_, _, rng_after) in built.items():
            self.assertTrue(torch.equal(rng_after, ref_rng), f"RNG state diverged from d066 S for {name}")

        # R-GAT tensors hash-equal across every hidden-16 single-head free-weight 16->16 cell.
        rgat_keys = tuple(name for name, _ in built["A00"][0].rgat.named_parameters())
        ref_rgat_sha = _module_sha(built["A00"][0].rgat, rgat_keys)
        for spec in neural_specs:
            opts = dict(spec.options)
            if (
                spec.hidden == 16
                and opts.get("heads", 1) == 1
                and opts.get("num_bases") is None
                and spec.encoder != "direct_lags"
            ):
                sha = _module_sha(built[spec.name][0].rgat, rgat_keys)
                self.assertEqual(sha, ref_rgat_sha, f"R-GAT mismatch on {spec.name}")

        # MLP tensors equal across A00, A0W, A0S, A10 and all G cells (and S-mlp's parallel mlp).
        ref_mlp_sha = _module_sha(built["A00"][0].decoder)
        for name in ("A00", "A0W", "A0S", "A10", "G00", "Gq10", "G20", "G10", "G1X", "G01", "G11"):
            self.assertEqual(_module_sha(built[name][0].decoder), ref_mlp_sha, f"MLP mismatch on {name}")
        s_mlp_dec = built["S-mlp"][0].decoder
        assert isinstance(s_mlp_dec, lgm.ResidualMLPReadout)
        self.assertEqual(_module_sha(s_mlp_dec.mlp), ref_mlp_sha)

        # A0H's name/shape-matching decoder tensors equal A00's bit for bit (hidden.bias, out.weight, out.bias).
        a00_dec = built["A00"][0].decoder
        a0h_dec = built["A0H"][0].decoder
        assert isinstance(a00_dec, MLPDecoder) and isinstance(a0h_dec, lgm.HopwiseMLPDecoder)
        self.assertTrue(torch.equal(a0h_dec.hidden.bias, a00_dec.hidden.bias))
        self.assertTrue(torch.equal(a0h_dec.out.weight, a00_dec.out.weight))
        self.assertTrue(torch.equal(a0h_dec.out.bias, a00_dec.out.bias))

        # TCN tensors equal across A00, A0W, A0S, A0H, A01 and all G cells.
        ref_tcn_sha = _module_sha(built["A00"][0].encoder)
        for name in ("A00", "A0W", "A0S", "A0H", "A01", "G00", "Gq10", "G20", "G10", "G1X", "G01", "G11"):
            self.assertEqual(_module_sha(built[name][0].encoder), ref_tcn_sha, f"TCN mismatch on {name}")

        # Linear-6 encoder tensors equal across hidden-16 linear6 cells.
        ref_lin6_sha = _module_sha(built["A10"][0].encoder)
        for name in ("A10", "A11", "A11g", "P11", "PL0", "S-h2", "S-b2", "S-ea", "S-anchor", "S-mlp"):
            self.assertEqual(_module_sha(built[name][0].encoder), ref_lin6_sha, f"linear6 mismatch on {name}")

        # GatedLinearReadout (A11g) keeps non-zero default-init out.weight and out.bias with gamma=0.
        a11g_dec = built["A11g"][0].decoder
        assert isinstance(a11g_dec, lgm.GatedLinearReadout)
        self.assertEqual(float(a11g_dec.gamma.detach()), 0.0)
        self.assertTrue(bool((a11g_dec.out.weight.detach() != 0).any()))

        # Building in reverse order gives identical hashes and RNG state for every cell.
        for spec in reversed(neural_specs):
            model_rev, head_rev, _ = lgm.build_cell(spec, fold, 5, cfg)
            self.assertEqual(syn._state_sha256(model_rev, head_rev), forward_shas[spec.name], spec.name)
            self.assertTrue(torch.equal(torch.get_rng_state(), ref_rng), spec.name)

    def test_every_built_neural_cell_runs_forward_cleanly(self) -> None:
        folds = {
            "known1hop": lgs.from_d066(syn.make_fold(5, "strong", n_train=24, n_test=12)),
            "twohop": lgs.make_two_hop_fold(5, "strong", n_train=24, n_test=12),
            "screened": lgs.make_screened_fold(5, "strong", n_train=24, n_test=12),
            "falseedge": lgs.make_false_edge_fold(5, "strong", n_train=24, n_test=12),
        }
        cfg = syn.FitConfig(epochs=2)
        for spec in lgm.REGISTRY:
            if not spec.has_network:
                continue
            fold = folds[spec.generators[0]]
            edges = lgs.edges_for(fold, spec.tiers)
            model, head, _ = lgm.build_cell(spec, fold, 5, cfg)
            self.assertIsInstance(model, STGNN)
            ftr = torch.tensor(fold.f_train, dtype=torch.float32)
            lin = head(ftr)
            if isinstance(model, lgm.EdgeAttrSTGNN):
                assert edges.edge_q is not None and edges.edge_sign is not None
                edge_attr = lgm.build_edge_attr(edges.edge_q, edges.edge_sign)
                out = model(fold.x_train, edges.edge_index, edges.edge_type, lin, edge_attr=edge_attr)
                out_zero = model(
                    fold.x_train, edges.edge_index, edges.edge_type, lin, decoder_zero=True, edge_attr=edge_attr
                )
            else:
                out = model(fold.x_train, edges.edge_index, edges.edge_type, lin)
                out_zero = model(fold.x_train, edges.edge_index, edges.edge_type, lin, decoder_zero=True)
            self.assertEqual(tuple(out.pred.shape), (24, 1), spec.name)
            self.assertTrue(torch.isfinite(out.pred).all(), spec.name)
            expected_zero = model.target_mean + lin[:, None]
            self.assertTrue(torch.equal(out_zero.pred, expected_zero), spec.name)

    def test_s_direct_standardises_channel_0_from_train_rows_only(self) -> None:
        base_fold = lgs.from_d066(syn.make_fold(5, "strong", n_train=24, n_test=12))
        # Shift and scale training channel 0 per node so standardisation is measurably non-identity.
        x_tr = base_fold.x_train.clone()
        x_tr[..., 0] = x_tr[..., 0] * 3.5 + 10.0
        x_te = base_fold.x_test.clone()
        x_te_extreme = x_te.clone()
        x_te_extreme[..., 0] = x_te_extreme[..., 0] * 100.0 - 500.0
        fold_a = dataclasses.replace(base_fold, x_train=x_tr, x_test=x_te)
        fold_b = dataclasses.replace(base_fold, x_train=x_tr, x_test=x_te_extreme)
        cfg = syn.FitConfig(epochs=2)

        spec = lgm.cell_spec("S-direct")
        model_a, _, _ = lgm.build_cell(spec, fold_a, 5, cfg)
        model_b, _, _ = lgm.build_cell(spec, fold_b, 5, cfg)
        enc_a = model_a.encoder
        enc_b = model_b.encoder
        assert isinstance(enc_a, lgm.ValueLagExtractor) and isinstance(enc_b, lgm.ValueLagExtractor)
        self.assertEqual(_param_count(enc_a), 0)
        assert enc_a.mean is not None and enc_a.scale is not None
        assert enc_b.mean is not None and enc_b.scale is not None

        # Test-row values do not affect the standardisation buffers or encoded outputs on identical inputs.
        self.assertTrue(torch.equal(enc_a.mean, enc_b.mean))
        self.assertTrue(torch.equal(enc_a.scale, enc_b.scale))
        self.assertTrue(torch.equal(enc_a(x_te), enc_b(x_te)))

        # Train-only per-node standardisation gives mean ~ 0 and population SD ~ 1 on training lags at origin.
        origin_lags = enc_a(x_tr)[:, -1, :, :]  # [B, N, 31]
        torch.testing.assert_close(origin_lags.mean(dim=(0, 2)), torch.zeros(x_tr.shape[2]), atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(
            origin_lags.std(dim=(0, 2), correction=0), torch.ones(x_tr.shape[2]), atol=1e-5, rtol=1e-5
        )

        # Zero-SD channels must fall back to scale 1 so standardisation stays finite.
        x_const = x_tr.clone()
        x_const[:, :, 0, 0] = 7.0
        enc_const = lgm.ValueLagExtractor.from_train(syn.HORIZON, x_const)
        out_const = enc_const(x_const)
        self.assertTrue(torch.isfinite(out_const).all())
        self.assertTrue(torch.equal(out_const[:, :, 0, :], torch.zeros_like(out_const[:, :, 0, :])))

    def test_t1_init_digests_stable(self) -> None:
        # Pinned SHA-256 init-state and 3-epoch trained (losses + held-out pred) digests from pre-A3
        # commit 192b9ab8 for all 71 (T1 network cell, applicable generator) pairs (dev seed 5, n_train=40).
        expected_init: dict[str, str] = {
            "A00:known1hop": "549810beebd199253e53dc45a80b8e67c52ad7cfdc10899a9821ac3c58bd1982",
            "A00:twohop": "6fccd99f06503faa87ffb9786a7bccf637705efd05acb3248083c164dc40aa0e",
            "A00:falseedge": "22a5aaa5ca03feee103e957e25cd7ae61401b9a9b81f1ca8fa830f78104f4a97",
            "A0W:known1hop": "549810beebd199253e53dc45a80b8e67c52ad7cfdc10899a9821ac3c58bd1982",
            "A0W:twohop": "6fccd99f06503faa87ffb9786a7bccf637705efd05acb3248083c164dc40aa0e",
            "A0W:falseedge": "22a5aaa5ca03feee103e957e25cd7ae61401b9a9b81f1ca8fa830f78104f4a97",
            "A0S:known1hop": "549810beebd199253e53dc45a80b8e67c52ad7cfdc10899a9821ac3c58bd1982",
            "A0S:twohop": "6fccd99f06503faa87ffb9786a7bccf637705efd05acb3248083c164dc40aa0e",
            "A0S:falseedge": "22a5aaa5ca03feee103e957e25cd7ae61401b9a9b81f1ca8fa830f78104f4a97",
            "A0H:known1hop": "8a02ce8d8bb92aba040b9bbdad45533f396dfd1a021956e674ef74352e80d8b4",
            "A0H:twohop": "c158137fec82e6bf22cdac403a006724351347362e7b5c53ae74e7fe63ae0319",
            "A0H:falseedge": "54ff2d74b055bca143573489e3627a3a7e8e11e6cd52b97b93944fc6009b458b",
            "A10:known1hop": "7668e304590283f59eb6a73ad6f24d480128c37ef15278f703013a85bde020f8",
            "A10:twohop": "4fae54c09ee290fff066af4c42e6b522044a19c45168f0c11972aa6352a7f9e3",
            "A10:falseedge": "9bbbb79573ec8cbd78cb4a7a795ef939608446f58304e8f023c3b85be2a8148e",
            "A01:known1hop": "a5c0225ffffdc9089a9861dbd25932b3baef56228182ca3d032cc544d276c639",
            "A01:twohop": "a541e850a4e1fc1ce55e684f2cdb388c4d92abbafff44f6cb1866eca7d9c9325",
            "A01:falseedge": "28700669696a3cb38a5092e0799784f636f72497245eaae7fccff8dc897969ba",
            "A11:known1hop": "06b161f5b8f617b9344cd9669de14a2e640eb9c769c49ae005b825727123d5f2",
            "A11:twohop": "f85c2498b3fe6a47717ade737fa06a4546de4f357351525bcaf6b893c5bd0339",
            "A11:falseedge": "7d5b330f61c59843354d4a94596516e72fdf80f797068438479a9e59409ecd93",
            "A11v:known1hop": "380eaff46cb8bb8b56eaf32ddb6a273ea282cb85c632bf254b5388aabf461e41",
            "A11v:twohop": "5ec67c45b4fc8faa278a56c28e7407f30e181546ae5715e6c940a45d89cfaca2",
            "A11v:falseedge": "6d873e27145b7665262ead331989451272620b618c72c0b58e157318268c6d56",
            "A11g:known1hop": "2344552492db936f14835d50185ee068f983485dcaad987391be8ac0d4081863",
            "A11g:twohop": "bd16decf7904e4048b51473333ed107fe60ebe9274148fab993acbb544a4d967",
            "A11g:falseedge": "e461c179c01ac7760f5d16dfed58ada0015d7eefc75657a7de9551d8a7194403",
            "G00:screened": "21cab4173e1d1fa8927e3809a11b7ce641b08253cc6a6ce3f1e0633e287c1125",
            "G00:twohop": "6fccd99f06503faa87ffb9786a7bccf637705efd05acb3248083c164dc40aa0e",
            "Gq10:screened": "21cab4173e1d1fa8927e3809a11b7ce641b08253cc6a6ce3f1e0633e287c1125",
            "G20:screened": "21cab4173e1d1fa8927e3809a11b7ce641b08253cc6a6ce3f1e0633e287c1125",
            "G20:twohop": "6fccd99f06503faa87ffb9786a7bccf637705efd05acb3248083c164dc40aa0e",
            "G10:screened": "21cab4173e1d1fa8927e3809a11b7ce641b08253cc6a6ce3f1e0633e287c1125",
            "G10:twohop": "6fccd99f06503faa87ffb9786a7bccf637705efd05acb3248083c164dc40aa0e",
            "G1X:screened": "21cab4173e1d1fa8927e3809a11b7ce641b08253cc6a6ce3f1e0633e287c1125",
            "G1X:twohop": "6fccd99f06503faa87ffb9786a7bccf637705efd05acb3248083c164dc40aa0e",
            "G01:screened": "f5f8ce5ac870bfc3ce103e45fb66785c5c08cbf5bbb1329d869983c70236530b",
            "G01:twohop": "adb47860b2d4586b723934400be50f7d172fe0e55fd906feb2cb1cb627dd0865",
            "G11:screened": "f5f8ce5ac870bfc3ce103e45fb66785c5c08cbf5bbb1329d869983c70236530b",
            "G11:twohop": "adb47860b2d4586b723934400be50f7d172fe0e55fd906feb2cb1cb627dd0865",
            "P11:known1hop": "421a19e23984d13dd39e9e6bc016052adbced4a8eda9d3e35767f3da9ff87e46",
            "P11:twohop": "9c5ebd9e8d36994bb49c1df87607672d3a19d00f62cc7a6969a0650a6092cd0e",
            "P11:falseedge": "892c684ab7e8ff681cfed91d44834125c6de1e6d65f6c8af7bbdf0c105166a7a",
            "P11:screened": "f4c5910717980ef59e632b757085c248435a35454c349fd2cdea7b861d19a36f",
            "PL0:screened": "de041bfa268073e63df5155188f39cec1d96f4d4e96d285cd504d4a57709f179",
            "PL0:twohop": "f85c2498b3fe6a47717ade737fa06a4546de4f357351525bcaf6b893c5bd0339",
            "S-d32:known1hop": "a65ddec634ac20efca627fd533ab9f798f7c60c929df1b2ecca84afe0830d44f",
            "S-d32:twohop": "e4dc2a6655101d2effee49314505656cd1b4fd8806024b31d9af090495e6ad8d",
            "S-d32:falseedge": "eaf540f5923b5840f688556b2f093424d4de5f3045f59e4ff988d9342e6880fd",
            "S-d32:screened": "a0e339bfd8bbd1491f34db6cee8267ff7c8359a7c05721e19ec768d471267af1",
            "S-h2:known1hop": "421a19e23984d13dd39e9e6bc016052adbced4a8eda9d3e35767f3da9ff87e46",
            "S-h2:twohop": "9c5ebd9e8d36994bb49c1df87607672d3a19d00f62cc7a6969a0650a6092cd0e",
            "S-h2:falseedge": "892c684ab7e8ff681cfed91d44834125c6de1e6d65f6c8af7bbdf0c105166a7a",
            "S-h2:screened": "f4c5910717980ef59e632b757085c248435a35454c349fd2cdea7b861d19a36f",
            "S-b2:known1hop": "ec50c50aa2bb316f93cb287875902cb1b5ab39f0cfc38b8d68ef58c633e99703",
            "S-b2:twohop": "bc719dbafbc6c7ab3bdcc990d133b9988501cd379065521ad1ef953ec0541716",
            "S-b2:falseedge": "5a5c6ae6f9f4727842c855600f878c853d444eeae6cdc8c4b6a2e1334e02b36a",
            "S-b2:screened": "5b998d1cffdacf0e63bc5b15d1f88ca8b8eaa6637e91c91348e415435933a8a0",
            "S-ea:screened": "10465ecde056d86ff3c3f5498afda756dd9f83817aa2ecefc6893ac29e8d3651",
            "S-direct:known1hop": "5db3ac1ef498d312e1a33ec9610d21e500c8712264b4d775173f2de6eecea489",
            "S-direct:twohop": "ffbfe8d2de8bd6843895ef083622c7f2adbcf1afda8bda0c4ed191f35fbeff60",
            "S-direct:falseedge": "d26362edd2574be98eda8e8d7815328dfc4bb4d62e51dae31611ef1b092bf661",
            "S-direct:screened": "905d0af177366f0547d8e39e68910d60762250cecad7a417a37118c6a57fdbe3",
            "S-anchor:known1hop": "421a19e23984d13dd39e9e6bc016052adbced4a8eda9d3e35767f3da9ff87e46",
            "S-anchor:twohop": "9c5ebd9e8d36994bb49c1df87607672d3a19d00f62cc7a6969a0650a6092cd0e",
            "S-anchor:falseedge": "892c684ab7e8ff681cfed91d44834125c6de1e6d65f6c8af7bbdf0c105166a7a",
            "S-anchor:screened": "f4c5910717980ef59e632b757085c248435a35454c349fd2cdea7b861d19a36f",
            "S-mlp:known1hop": "06b3cd98d386d576a2aa882d83c9916206893bfb7a467e50da778daefe4ca84c",
            "S-mlp:twohop": "4721005b66fafc51e025ca0d916e7b3f9e0b58640f1e63cbd245e901e32977ea",
            "S-mlp:falseedge": "128072e99d77f7ee1745772d1399a6c29a8eff5b57f7e697d1325f01fd3ecdd4",
            "S-mlp:screened": "c119f1e8f9b2945bcd7bcd88d400142f243813165e76c933d90e061ccf1b8bd6",
        }
        expected_trained: dict[str, str] = {
            "A00:known1hop": "7dafda828bd803aa14d6be62189e044cf77d4bc7c1cac8f0019521cb82148fac",
            "A00:twohop": "5b60828d62165a8a961485bd5d923fe04a9abe1b39cc7b4c54ce174ed1cf5b30",
            "A00:falseedge": "0b9ebf06ea62b3cfed14013d551d6186e1f0c17bd3967518abcd1fe8ea6f4103",
            "A0W:known1hop": "aff11f0c8089995512d3db9089cb0406efdb69a4be5da18e1b9f509da954f2ec",
            "A0W:twohop": "3193a36e4b7796abe4cb8d62713a292f3ad408eb48cc11cd2e5964d54bb0422e",
            "A0W:falseedge": "e33766db558b3a9b536b55db652b4608ff58f526557c4664bbd3d823e0ea0b5e",
            "A0S:known1hop": "bd427e8b605090f23b8f8957e4b386126114bf345d88523943f2abfc42ccb0c7",
            "A0S:twohop": "5a158df949ccead1737427e04203cea1765f752b21f72585e3b41c9227d63796",
            "A0S:falseedge": "9e5a6b456e751046952128d206ffa0f3d951beeed6f59e1732db628c55f66d9a",
            "A0H:known1hop": "d370e3a815c358650d148328912be4d2c7a2623708960473ef5fddb205cd8965",
            "A0H:twohop": "940a4a39158d8d7249e4185bd5904dd076d6e5a497d98218ba610de7b2b80433",
            "A0H:falseedge": "d5e639d590bd5e5c88b93f6d161ff9147841d41e8fa08bfe5841a5f683194eca",
            "A10:known1hop": "56299c3d6d3966dcc0aee49b42a3b901ab379bba6f6a340f09bfdf4550bb9384",
            "A10:twohop": "75223d0a4d2ef0886355d2e0ecf842e62ba40dddb4833a4574362ae745447d49",
            "A10:falseedge": "fec80f35bf3278de7a6b5d31de4cdf3afe4030e1ace679fa7eeafc4f4a6b70db",
            "A01:known1hop": "66bb5050189b9ae248c2bc8416cecf3b7015f53e50513cf074ad70f66961877b",
            "A01:twohop": "7528ca430c7a8fec4a15e091138e393483b2b5c3e516b2dd74e8883e38f25381",
            "A01:falseedge": "bcfb1969632db5c9ab0087cc6073e21b4f28538a68965e9bec8fb585fe5a5412",
            "A11:known1hop": "cd50d996182b323ed9b3d90aa9f1e80a78a21fe77f061fff490136d65d7edc3c",
            "A11:twohop": "578dcefff9000fe60b5d1645ce606722bcdf4060c93de3465d3bdeb52ae04b48",
            "A11:falseedge": "c31b85b42e0c55b4a011f4176166f4cd8201e4a1e3da9a66a18f53c0954632b6",
            "A11v:known1hop": "424ea0fac92c2ab7e91a1d17861fe96d03db4f815891c6e676dec6c5e743371d",
            "A11v:twohop": "f1c0925530bd24e2b27fbd706041246ffe79d889668c9bdafe8ffc475c588c38",
            "A11v:falseedge": "c8dfcaa507064ede5dbfc12e93d48512b4cb8602b001caa0aedc097be47c6178",
            "A11g:known1hop": "03b75b3a736327a2936e5c51e0d2504d3d7f0e91842c7ee8630f96f1bbd5b504",
            "A11g:twohop": "6b9820d87a3265088a636ebcda9899966e34648a0dffc725c0a8571c135dea29",
            "A11g:falseedge": "d68ec260e98b9e608ea7af63192bb2fb00ba8930595256ed5e4f574b44aa4309",
            "G00:screened": "d12f076ed1ab8cff7365d347db55aab2491ad46394415cff2d43d23721eb6dd2",
            "G00:twohop": "7567a946812d69bd6c9217392799a57bde956f0ef2b8dc45693c6445ed0730f2",
            "Gq10:screened": "d12f076ed1ab8cff7365d347db55aab2491ad46394415cff2d43d23721eb6dd2",
            "G20:screened": "d12f076ed1ab8cff7365d347db55aab2491ad46394415cff2d43d23721eb6dd2",
            "G20:twohop": "5b60828d62165a8a961485bd5d923fe04a9abe1b39cc7b4c54ce174ed1cf5b30",
            "G10:screened": "d12f076ed1ab8cff7365d347db55aab2491ad46394415cff2d43d23721eb6dd2",
            "G10:twohop": "4de3ec177fb88f70df23a006db50fbd0c2bf723bbc35a7cbf789a9ce9c194f76",
            "G1X:screened": "d12f076ed1ab8cff7365d347db55aab2491ad46394415cff2d43d23721eb6dd2",
            "G1X:twohop": "481967d5afed410d1f9c405bcb5cde9816dc429c23d8f616c6dd315474dc40f2",
            "G01:screened": "efd158c0a1bd339b6fa8c99a471ed7b832a6adaabf7ed7c62464ba7978be26c9",
            "G01:twohop": "31e9f103117f4167cc366cd1db24635bf4632efe06ebe256da80928aa913b1b3",
            "G11:screened": "efd158c0a1bd339b6fa8c99a471ed7b832a6adaabf7ed7c62464ba7978be26c9",
            "G11:twohop": "3d25c1e480ac6b74f1e09017a122b4ec42742933795ee5dd665471f4ca70e621",
            "P11:known1hop": "cae034ac8921433f3f7772ae5869ddc15e4fa08b1894445a4bec4303a92ca7c5",
            "P11:twohop": "c7b1a996315082079b8fd06a9c6a19bb57874cf957d05a7c161c89367c525367",
            "P11:falseedge": "f6df3d01f392192fd64053a0f5dec5bff6eecb30691fa4e91c5ccfcfa34173c6",
            "P11:screened": "0c0883e49e354485865510626ec9579e82e4a2496b480e0e9d537c2f82653555",
            "PL0:screened": "4491bde063a1b755aaabeb2287f57ccb89507c67445f9e3dce89e0983d2df386",
            "PL0:twohop": "c1d688574e22a484738c92ca25925d46c76dba615c1a4faafca1b1bb59b2767b",
            "S-d32:known1hop": "d30fc4a655b0563a89c497b3a4676ff0ee6c23fb39221c908ab4328dd3fa0f83",
            "S-d32:twohop": "f1740466153d7c42ab497e67976778169ddc24a2ea72c9f7cc173e73d73802a9",
            "S-d32:falseedge": "f7b36780bfaefac9662841c0fb6423f65a50c720c080fbe4321a1b2c1092d79a",
            "S-d32:screened": "7b8ae273483d9ac0d274a1289c7ebdf4f180f6051e6b6fa6c79ab72deed3a6cb",
            "S-h2:known1hop": "d7d95bfed924edcb25264dc68164e8ffb85a3b9d0bb0881a8d8ba879709b19ce",
            "S-h2:twohop": "7e57e0cecceebe73e9e79db90ceec13198210df5500fdea1075493ddff1948a0",
            "S-h2:falseedge": "8cf6948c5e8e7588811e00cb956d1a0e59e8582fdab96df190c72f624e81615f",
            "S-h2:screened": "bbdec5fc925d815dc326c9b09990652594fcbd921f725a07726fcf6872ed30a1",
            "S-b2:known1hop": "b7f51d2804eb4a00b9780a09f7828480ae856c35e49408d9fa972f1c1365e9c8",
            "S-b2:twohop": "34cc747503a3a7b614559c391fc18274605ee89d2f48f01798b53e5aacb088ab",
            "S-b2:falseedge": "91f174b2e96ea26e415793bacf49ebc8f3d4b7902fed8f46a21a49246fd23874",
            "S-b2:screened": "4c60ca7a1bdfabd309d2ad2ff6089fb957ba25e405f241d998a5cbc4469e54ca",
            "S-ea:screened": "c3efd73dbf4b3799d7bd087f366f52e17e717b31110a9058ac46bfd2ec175162",
            "S-direct:known1hop": "8b8d8e25840984b6f438cafe6bb5ffdbbe5fead5672a8636f9f8336b77400f92",
            "S-direct:twohop": "9ef6b6ec95c10b75ae8053e2a59abb538dd05d7aca0fe131578783f5b561dfe0",
            "S-direct:falseedge": "19879c180171289121dcb16aa37041da80a934487ab48a4ffcfb9209b194587a",
            "S-direct:screened": "ae9987e0d89beade5f9066d1c1b1ab289061279dee12bbd6e83079a89d8130f4",
            "S-anchor:known1hop": "ee50e59db032570f8512f8f3b1c4c3e0a94c9d411786a0d6a4a46b9405492659",
            "S-anchor:twohop": "e55552c63233aeb901eafb1481b5d5fa22e0e9eeb7a7f8bc071528d3ce5800bd",
            "S-anchor:falseedge": "c5ab1f05049ab21b96b1b39b44b6518cf5631b8cd4e6c898efb7ca4977399f5d",
            "S-anchor:screened": "fc5d5230058e6f08349204cacbaf97140e2daa11c0c60c8a2f80196e377eb0ad",
            "S-mlp:known1hop": "bb23acf4cd6d5973fa712f6a4554253ab1fba3d012534488b220111805cd3347",
            "S-mlp:twohop": "1590e73449f0549d3f1cbf1f06b63da60fcf6febba64df4f332e8cf0557b5ed5",
            "S-mlp:falseedge": "4a1c106efc9779521e788e92b5fdd664cba2b4576468d9f81105f4b89b60bd6b",
            "S-mlp:screened": "2afffa9191d47ced59ca3df0f11ff3073e0cf3c430dd530f412025493b978af4",
        }
        folds = {
            "known1hop": lgs.from_d066(syn.make_fold(5, "strong", n_train=40, n_test=12)),
            "twohop": lgs.make_two_hop_fold(5, "strong", n_train=40, n_test=12),
            "falseedge": lgs.make_false_edge_fold(5, "strong", n_train=40, n_test=12),
            "screened": lgs.make_screened_fold(5, "strong", n_train=40, n_test=12),
        }
        cfg = syn.FitConfig(epochs=3)
        actual_init: dict[str, str] = {}
        actual_trained: dict[str, str] = {}
        non_network: list[str] = []
        for spec in lgm.REGISTRY:
            if not spec.has_network:
                non_network.append(spec.name)
                continue
            for gen in spec.generators:
                fold = folds[gen]
                edges = lgs.edges_for(fold, spec.tiers)
                ea = (
                    lgm.build_edge_attr(edges.edge_q, edges.edge_sign)
                    if int(dict(spec.options).get("edge_dim", 0)) > 0
                    else None
                )
                model, head, _ = lgm.build_cell(spec, fold, 5, cfg)
                hi = hashlib.sha256()
                for prefix, mod in (("model", model), ("head", head)):
                    for key, val in sorted(mod.state_dict().items()):
                        hi.update(f"{prefix}.{key}".encode())
                        hi.update(val.detach().cpu().numpy().tobytes())
                pair_key = f"{spec.name}:{gen}"
                actual_init[pair_key] = hi.hexdigest()

                opt = lgm.make_cell_optimizer(spec, model, head, cfg)
                ftr = torch.tensor(fold.f_train, dtype=torch.float32)
                fte = torch.tensor(fold.f_test, dtype=torch.float32)
                ytr = torch.tensor(fold.y_train, dtype=torch.float32)[:, None]

                def _call(
                    x: torch.Tensor,
                    lin: torch.Tensor,
                    m: STGNN = model,
                    e: lgs.GraphEdges = edges,
                    attr: torch.Tensor | None = ea,
                ) -> torch.Tensor:
                    if attr is not None and isinstance(m, (lgm.EdgeAttrSTGNN, lgm.A3STGNN)):
                        return m(x, e.edge_index, e.edge_type, lin, edge_attr=attr).pred
                    return m(x, e.edge_index, e.edge_type, lin).pred

                losses = training.fit_fixed_epochs(
                    [model, head],
                    lambda x=fold.x_train, h=head, f=ftr, y=ytr, c=_call: torch.nn.functional.mse_loss(c(x, h(f)), y),
                    opt,
                    epochs=cfg.epochs,
                )
                model.eval()
                head.eval()
                with torch.no_grad():
                    pred = _call(fold.x_test, head(fte))
                ht = hashlib.sha256()
                ht.update(json.dumps(losses).encode())
                ht.update(pred.detach().cpu().numpy().tobytes())
                actual_trained[pair_key] = ht.hexdigest()

        self.assertEqual(non_network, ["A0M", "A0R", "A1M", "R1"])
        self.assertEqual(len(actual_init), 71)
        self.assertEqual(actual_init, expected_init)
        self.assertEqual(actual_trained, expected_trained)


class OptimizerGroupTests(unittest.TestCase):
    def setUp(self) -> None:
        syn.configure_cpu()

    def test_a0w_out_weight_decay_group_membership_and_decay(self) -> None:
        self.assertEqual(lgm.OUT_WEIGHT_DECAY, 1.0)
        fold = lgs.from_d066(syn.make_fold(5, "noise", n_train=24, n_test=12))
        cfg = syn.FitConfig(epochs=2)
        a0w_spec = lgm.cell_spec("A0W")
        model, head, _ = lgm.build_cell(a0w_spec, fold, 5, cfg)
        opt = lgm.make_cell_optimizer(a0w_spec, model, head, cfg)

        out_weight = model.decoder.out.weight
        out_bias = model.decoder.out.bias
        matching_groups = [
            g for g in opt.param_groups if any(p is out_weight for p in g["params"])
        ]
        self.assertEqual(len(matching_groups), 1)
        self.assertEqual(len(matching_groups[0]["params"]), 1)
        self.assertEqual(matching_groups[0]["weight_decay"], 1.0)
        self.assertEqual(matching_groups[0]["lr"], cfg.lr)

        # decoder.out.bias stays in the model no-decay group; all other model weights stay at cfg.weight_decay.
        bias_groups = [g for g in opt.param_groups if any(p is out_bias for p in g["params"])]
        self.assertEqual(len(bias_groups), 1)
        self.assertEqual(bias_groups[0]["weight_decay"], 0.0)

        all_opt_ids = [id(p) for g in opt.param_groups for p in g["params"]]
        expected_ids = [id(p) for p in model.parameters()] + [id(p) for p in head.parameters()]
        self.assertEqual(len(all_opt_ids), len(set(all_opt_ids)))
        self.assertEqual(set(all_opt_ids), set(expected_ids))

    def test_a00_matches_production_param_groups_and_a11g_gamma_no_decay(self) -> None:
        fold = lgs.from_d066(syn.make_fold(5, "noise", n_train=24, n_test=12))
        cfg = syn.FitConfig(epochs=2)

        a00 = lgm.cell_spec("A00")
        m0, h0, _ = lgm.build_cell(a00, fold, 5, cfg)
        got = lgm.cell_param_groups(a00, m0, h0, cfg)
        ref = training.param_groups(m0, linear_heads=[h0], lr=cfg.lr, weight_decay=cfg.weight_decay)
        self.assertEqual(len(got), len(ref))
        for g, r in zip(got, ref, strict=True):
            self.assertEqual(g["weight_decay"], r["weight_decay"])
            self.assertEqual(g["lr"], r["lr"])
            assert isinstance(g["params"], list) and isinstance(r["params"], list)
            self.assertEqual([id(p) for p in g["params"]], [id(p) for p in r["params"]])

        a11g = lgm.cell_spec("A11g")
        mg, hg, _ = lgm.build_cell(a11g, fold, 5, cfg)
        opt_g = lgm.make_cell_optimizer(a11g, mg, hg, cfg)
        assert isinstance(mg.decoder, lgm.GatedLinearReadout)
        gamma_groups = [g for g in opt_g.param_groups if any(p is mg.decoder.gamma for p in g["params"])]
        self.assertEqual(len(gamma_groups), 1)
        self.assertEqual(gamma_groups[0]["weight_decay"], 0.0)

    def test_s_anchor_freezes_head_and_excludes_it_from_optimizer(self) -> None:
        fold = lgs.from_d066(syn.make_fold(5, "strong", n_train=24, n_test=12))
        cfg = syn.FitConfig(epochs=2)
        s_anchor = lgm.cell_spec("S-anchor")
        model, head, _ = lgm.build_cell(s_anchor, fold, 5, cfg)
        head_params = list(head.parameters())
        self.assertTrue(head_params)
        self.assertTrue(all(not p.requires_grad for p in head_params))
        self.assertTrue(all(p.requires_grad for p in model.parameters()))

        opt = lgm.make_cell_optimizer(s_anchor, model, head, cfg)
        opt_ids = {id(p) for g in opt.param_groups for p in g["params"]}
        self.assertTrue(opt_ids.isdisjoint({id(p) for p in head_params}))
        self.assertEqual(opt_ids, {id(p) for p in model.parameters()})

        # Two optimizer steps leave the frozen head state dict byte-identical.
        head_before = {k: v.detach().clone() for k, v in head.state_dict().items()}
        edges = lgs.edges_for(fold, s_anchor.tiers)
        ftr = torch.tensor(fold.f_train, dtype=torch.float32)
        ytr = torch.tensor(fold.y_train, dtype=torch.float32)[:, None]

        def step() -> torch.Tensor:
            out = model(fold.x_train, edges.edge_index, edges.edge_type, head(ftr))
            loss: torch.Tensor = ((out.pred - ytr) ** 2).mean()
            return loss

        training.fit_fixed_epochs([model, head], step, opt, epochs=2)
        for k, before in head_before.items():
            self.assertTrue(torch.equal(head.state_dict()[k], before), f"head.{k} moved despite freeze")


class HARAndInputNormTests(unittest.TestCase):
    def setUp(self) -> None:
        syn.configure_cpu()

    def test_har_encoder_shape_means_causality_and_params(self) -> None:
        torch.manual_seed(40)
        enc = lgm.HARLagEncoder(in_features=6, hidden=16)
        self.assertEqual(_param_count(enc), 4 * 6 * 16 + 16)
        x = torch.randn(3, 31, 4, 6)
        out = enc(x)
        self.assertEqual(tuple(out.shape), (3, 31, 4, 16))

        # Verify exact (1, 3, 6, 12)-step window means at the origin step with an identity linear map.
        enc_id = lgm.HARLagEncoder(in_features=2, hidden=8)
        with torch.no_grad():
            enc_id.proj.weight.copy_(torch.eye(8))
            enc_id.proj.bias.zero_()
        x2 = torch.randn(2, 31, 3, 2)
        got_origin = enc_id(x2)[:, -1]  # [2, 3, 8]
        expected_parts = [x2[:, -w:].mean(dim=1) for w in (1, 3, 6, 12)]
        torch.testing.assert_close(got_origin, torch.cat(expected_parts, dim=-1), atol=1e-6, rtol=1e-6)

        # Causality guard 3: future steps > t do not change output at <= t.
        base = enc(x)
        for t in (0, 5, 11, 29):
            pert = x.clone()
            pert[:, t + 1 :] = torch.randn_like(pert[:, t + 1 :]) * 50.0
            self.assertTrue(torch.equal(base[:, : t + 1], enc(pert)[:, : t + 1]))

    def test_revin_channel_zero_preserves_other_channels_and_handles_constant_window(self) -> None:
        torch.manual_seed(41)
        x = torch.randn(3, 31, 4, 6)
        x[:, :, :, 1] = 1.0
        x[:, :, 2, 0] = 5.0   # constant observed node
        x[:, :, 3, 1] = 0.0   # unobserved node throughout
        normed = lgm.normalize_revin_channel_zero(x)
        self.assertTrue(torch.isfinite(normed).all())
        # Channels 1..5 are untouched bit-for-bit.
        self.assertTrue(torch.equal(normed[..., 1:], x[..., 1:]))
        # Non-constant nodes have zero mean and unit population SD across each window.
        for node in (0, 1, 3):
            v = normed[:, :, node, 0]
            torch.testing.assert_close(v.mean(dim=1), torch.zeros(3), atol=1e-5, rtol=1e-5)
            torch.testing.assert_close(v.std(dim=1, correction=0), torch.ones(3), atol=1e-5, rtol=1e-5)
        # Constant window maps to exact zero while staying observed (ch 1 == 1.0).
        self.assertTrue(torch.equal(normed[:, :, 2, 0], torch.zeros(3, 31)))
        self.assertTrue(torch.equal(normed[:, :, 2, 1], torch.ones(3, 31)))
        self.assertTrue(torch.equal(normed[:, :, 3, 1], torch.zeros(3, 31)))

    def test_variable_skip_readouts_and_i3_init(self) -> None:
        torch.manual_seed(42)
        for d in (16, 24, 32):
            flex = lgm.FlexMLPDecoder(31 + d, d)
            res = lgm.ResidualMLPReadout(d, in_width=31 + d)
            hop = lgm.HopwiseMLPDecoder(d, in_width=31 + 2 * d)
            for mod, width in ((flex, 31 + d), (res, 31 + d), (hop, 31 + 2 * d)):
                z = torch.randn(2, 4, width)
                self.assertTrue(torch.equal(mod(z), torch.zeros(2, 4)))
                with self.assertRaises(ValueError):
                    mod(torch.randn(2, 4, width + 1))

        # I=i3 initialises final output weight(s) with std=1e-3 and keeps bias zero.
        res_i3 = lgm.ResidualMLPReadout(16)
        torch.manual_seed(43)
        lgm.apply_readout_init(res_i3, "i3")
        assert isinstance(res_i3.mlp, (MLPDecoder, lgm.FlexMLPDecoder))
        self.assertTrue(bool((res_i3.linear.out.weight != 0).any()))
        self.assertTrue(bool((res_i3.mlp.out.weight != 0).any()))
        self.assertLess(float(res_i3.linear.out.weight.detach().abs().max()), 0.05)
        self.assertTrue(torch.equal(res_i3.linear.out.bias, torch.zeros(1)))
        self.assertTrue(torch.equal(res_i3.mlp.out.bias, torch.zeros(1)))

        with self.assertRaises(TypeError):
            lgm.apply_readout_init(lgm.GatedLinearReadout(32), "i3")


class GeneralisedGraphLayerTests(unittest.TestCase):
    def setUp(self) -> None:
        syn.configure_cpu()

    def test_pr_normalisation_matches_v1_multi_relation_and_pr_abstain(self) -> None:
        x = torch.randn(2, 4, 4, 8)
        edge_index = torch.tensor([[1, 2, 3], [0, 0, 0]], dtype=torch.int64)
        edge_type = torch.tensor([0, 0, 1], dtype=torch.int64)

        torch.manual_seed(50)
        v1 = RelationalGraphAttention(8, 8, num_relations=3, dropout=0.0)
        torch.manual_seed(50)
        pr = lgm.CrossRelationAttention(8, 8, num_relations=3, dropout=0.0, abstain=False, normalisation="pr")
        out_v1, attn_v1 = v1(x, edge_index, edge_type)
        out_pr, attn_pr = pr(x, edge_index, edge_type)
        self.assertTrue(torch.equal(out_v1, out_pr))
        self.assertTrue(torch.equal(attn_v1, attn_pr))

        # With normalisation="pr" and abstain=True, each (target, relation) group gets its own abstain slot.
        pr_ab = lgm.CrossRelationAttention(8, 8, num_relations=3, dropout=0.0, abstain=True, normalisation="pr")
        with torch.no_grad():
            pr_ab.attn_src.zero_()
            pr_ab.attn_dst.zero_()
        _, attn_ab = pr_ab(x, edge_index, edge_type)
        # Rel 0 has 2 edges + 1 abstain -> 1/3 each; rel 1 has 1 edge + 1 abstain -> 1/2.
        torch.testing.assert_close(attn_ab[:, :, 0], torch.full((2, 4), 1.0 / 3.0), atol=1e-6, rtol=1e-6)
        torch.testing.assert_close(attn_ab[:, :, 1], torch.full((2, 4), 1.0 / 3.0), atol=1e-6, rtol=1e-6)
        torch.testing.assert_close(attn_ab[:, :, 2], torch.full((2, 4), 0.5), atol=1e-6, rtol=1e-6)

    def test_scoring_mean_gv2_sig(self) -> None:
        torch.manual_seed(51)
        x = torch.randn(2, 4, 4, 8)
        edge_index = torch.tensor([[1, 2, 3], [0, 0, 0]], dtype=torch.int64)
        edge_type = torch.tensor([0, 0, 1], dtype=torch.int64)
        present = torch.ones(2, 4, 4, dtype=torch.bool)
        present[:, -1, 2] = False

        # mean under pooled ("x"): 3 live edges at t=0 -> 1/3 each; 2 live edges at t=-1 -> 1/2 each, absent=0.
        mean_x = lgm.CrossRelationAttention(8, 8, num_relations=2, abstain=False, normalisation="x", scoring="mean")
        out_mx, attn_mx = mean_x(x, edge_index, edge_type, present)
        self.assertTrue(torch.isfinite(out_mx).all())
        torch.testing.assert_close(attn_mx[:, 0], torch.full((2, 3), 1.0 / 3.0), atol=1e-6, rtol=1e-6)
        torch.testing.assert_close(attn_mx[:, -1], torch.tensor([[0.5, 0.0, 0.5], [0.5, 0.0, 0.5]]), atol=1e-6, rtol=1e-6)

        with self.assertRaises(ValueError):
            lgm.CrossRelationAttention(8, 8, num_relations=2, abstain=True, scoring="mean")
        with self.assertRaises(ValueError):
            lgm.CrossRelationAttention(8, 8, num_relations=2, abstain=False, edge_dim=2, scoring="mean")

        # GATv2 tied-weight formula verified directly.
        gv2 = lgm.CrossRelationAttention(8, 8, num_relations=2, abstain=False, normalisation="x", scoring="gv2")
        out_gv2, attn_gv2 = gv2(x, edge_index, edge_type)
        self.assertTrue(torch.isfinite(out_gv2).all())
        proj = torch.einsum("btnf,rfo->btrno", x, gv2.weight)
        s0 = (gv2.attn_src[0] * torch.nn.functional.leaky_relu(proj[:, :, 0, 1] + proj[:, :, 0, 0], 0.2)).sum(-1)
        s1 = (gv2.attn_src[0] * torch.nn.functional.leaky_relu(proj[:, :, 0, 2] + proj[:, :, 0, 0], 0.2)).sum(-1)
        s2 = (gv2.attn_src[1] * torch.nn.functional.leaky_relu(proj[:, :, 1, 3] + proj[:, :, 1, 0], 0.2)).sum(-1)
        expected_gv2 = torch.softmax(torch.stack([s0, s1, s2], dim=-1), dim=-1)
        torch.testing.assert_close(attn_gv2, expected_gv2, atol=1e-6, rtol=1e-6)

        # Sigmoid gate: independent per-edge sigmoid, absent=0, edge_attr added pre-sigmoid.
        sig = lgm.CrossRelationAttention(8, 8, num_relations=2, abstain=False, edge_dim=2, scoring="sig")
        ea = torch.tensor([[2.0, 1.0], [1.0, -1.0], [0.5, 1.0]], dtype=torch.float32)
        with torch.no_grad():
            assert sig.edge_proj is not None
            sig.edge_proj.weight.fill_(0.5)
        out_sig, attn_sig = sig(x, edge_index, edge_type, present, edge_attr=ea)
        self.assertTrue(torch.isfinite(out_sig).all())
        self.assertTrue(torch.equal(attn_sig[:, -1, 1], torch.zeros(2)))
        # Sigmoid weights are not forced to sum to 1.
        self.assertFalse(torch.allclose(attn_sig[:, 0].sum(dim=-1), torch.ones(2)))

        with self.assertRaises(ValueError):
            lgm.CrossRelationAttention(8, 8, num_relations=2, abstain=True, scoring="sig")

    def test_head_modes_h2a_h2g_and_with_bases(self) -> None:
        torch.manual_seed(52)
        x = torch.randn(2, 4, 4, 16)
        edge_index = torch.tensor([[1, 2], [0, 0]], dtype=torch.int64)
        edge_type = torch.tensor([0, 1], dtype=torch.int64)

        for bases in (None, 2):
            for mode in ("h2a", "h2g"):
                stack = lgm.CrossRelationStack(
                    16, num_relations=2, abstain=True, head_mode=mode, num_bases=bases
                )
                out = stack(x, edge_index, edge_type)
                self.assertEqual(tuple(out.h.shape), (2, 4, 4, 16))
                self.assertTrue(torch.isfinite(out.h).all())

    def test_edge_weights_q_floor_and_all_zero_endpoint(self) -> None:
        torch.manual_seed(53)
        x = torch.randn(2, 4, 4, 8)
        edge_index = torch.tensor([[1, 2], [0, 0]], dtype=torch.int64)
        edge_type = torch.tensor([0, 1], dtype=torch.int64)

        # EA uses T1's 1e-300 floor -> -log10(q) == 300.0 at q = 0 (A3 rev 11).
        ea_inf = lgm.build_edge_attr(
            torch.tensor([0.0, 0.01], dtype=torch.float64),
            torch.tensor([1.0, -1.0], dtype=torch.float64),
        )
        torch.testing.assert_close(ea_inf[:, 0], torch.tensor([300.0, 2.0]), atol=1e-5, rtol=1e-5)

        ew, all_zero = lgm.build_edge_weights(torch.tensor([0.01, 0.1], dtype=torch.float64), edge_index, 4)
        self.assertFalse(all_zero)
        torch.testing.assert_close(ew, torch.tensor([1.0, 0.5]), atol=1e-6, rtol=1e-6)

        layer_ew = lgm.CrossRelationAttention(8, 8, num_relations=2, abstain=True, use_edge_weights=True)
        out_ew, attn_ew = layer_ew(x, edge_index, edge_type, edge_weight=ew)
        self.assertTrue(torch.isfinite(out_ew).all())
        self.assertTrue(torch.isfinite(attn_ew).all())

        # When every in-edge has q = 1.0, norm weight is 0, ew_all_zero is True, and output equals no-edge output.
        ew_zero, is_zero = lgm.build_edge_weights(torch.tensor([1.0, 1.0], dtype=torch.float64), edge_index, 4)
        self.assertTrue(is_zero)
        self.assertTrue(torch.equal(ew_zero, torch.zeros(2)))
        out_zero_ew, _ = layer_ew(x, edge_index, edge_type, edge_weight=ew_zero)
        empty_i = torch.empty((2, 0), dtype=torch.int64)
        empty_t = torch.empty((0,), dtype=torch.int64)
        out_no_edge, _ = layer_ew(x, empty_i, empty_t, edge_weight=torch.empty(0))
        self.assertTrue(torch.equal(out_zero_ew, out_no_edge))

    def test_temporal_conv_between_hops_and_causality(self) -> None:
        torch.manual_seed(54)
        x = torch.randn(2, 12, 4, 16)
        edge_index = torch.tensor([[1, 2], [0, 0]], dtype=torch.int64)
        edge_type = torch.tensor([0, 1], dtype=torch.int64)
        stack = lgm.CrossRelationStack(16, num_relations=2, abstain=True, temporal_conv=True)
        self.assertIsNotNone(stack.inter_hop_conv)
        base = stack(x, edge_index, edge_type).h
        for t in (0, 3, 7, 10):
            pert = x.clone()
            pert[:, t + 1 :] = torch.randn_like(pert[:, t + 1 :]) * 50.0
            self.assertTrue(torch.equal(base[:, : t + 1], stack(pert, edge_index, edge_type).h[:, : t + 1]))

    def test_attn_perm_two_edge(self) -> None:
        torch.manual_seed(55)
        x = torch.randn(2, 3, 3, 8)
        edge_index = torch.tensor([[1, 2], [0, 0]], dtype=torch.int64)
        edge_type = torch.tensor([0, 1], dtype=torch.int64)
        layer = lgm.CrossRelationAttention(8, 8, num_relations=2, dropout=0.0, abstain=True)
        out_base, attn_base = layer(x, edge_index, edge_type)
        out_perm, attn_perm = layer(x, edge_index, edge_type, permute_attention=True)

        # Unequal weights swapped; abstain weight (1 - sum) preserved.
        self.assertFalse(torch.allclose(attn_base[:, :, 0], attn_base[:, :, 1]))
        self.assertTrue(torch.equal(attn_perm[:, :, 0], attn_base[:, :, 1]))
        self.assertTrue(torch.equal(attn_perm[:, :, 1], attn_base[:, :, 0]))
        m0 = x[:, :, 1] @ layer.weight[0]
        m1 = x[:, :, 2] @ layer.weight[1]
        expected_delta = (attn_base[:, :, 1] - attn_base[:, :, 0]).unsqueeze(-1) * (m0 - m1)
        torch.testing.assert_close(out_perm[:, :, 0] - out_base[:, :, 0], expected_delta, atol=1e-5, rtol=1e-5)


def _hand_adamw_step1(
    w0: torch.Tensor, grad: torch.Tensor, *, lr: float, wd: float, eps: float = 1e-8
) -> torch.Tensor:
    # Step 1 of PyTorch AdamW (beta1=0.9, beta2=0.999): m_hat = grad, v_hat = grad**2.
    decayed = w0 * (1.0 - lr * wd)
    return decayed - lr * (grad / (grad.abs() + eps))


class A3BuildAndOptimizerFactorTests(unittest.TestCase):
    def setUp(self) -> None:
        syn.configure_cpu()

    def test_optimizer_factors_membership_and_exact_one_step_adamw_update(self) -> None:
        fold = lgs.from_d066(syn.make_fold(5, "strong", n_train=24, n_test=12))
        cfg = syn.FitConfig(epochs=2)

        # W in {p0, p10, p30}: graph-path weights decay at {0.1, 10, 30}; head stays at 0.01.
        for w_tok, expected_wd in (("p0", 0.1), ("p10", 10.0), ("p30", 30.0)):
            spec = lgm.cell_spec_from_factors({**lgm.A3_V1_FACTORS, "W": w_tok})
            model, head, _ = lgm.build_cell(spec, fold, 5, cfg)
            opt = lgm.make_cell_optimizer(spec, model, head, cfg)
            self.assertEqual(opt.param_groups[0]["weight_decay"], expected_wd)
            self.assertEqual(opt.param_groups[2]["weight_decay"], training.LINEAR_HEAD_WEIGHT_DECAY)
            # One-step exact AdamW check on a graph-path weight and head weight.
            first_layer = cast(RelationalGraphAttention, model.rgat.layers[0])
            p_graph = first_layer.root.weight
            p_head = head.linear.weight
            with torch.no_grad():
                p_graph.fill_(2.0)
                p_head.fill_(2.0)
            p_graph.grad = torch.full_like(p_graph, 0.5)
            p_head.grad = torch.full_like(p_head, 0.5)
            w_g_before = p_graph.detach().clone()
            w_h_before = p_head.detach().clone()
            opt.step()
            torch.testing.assert_close(
                p_graph.detach(), _hand_adamw_step1(w_g_before, p_graph.grad, lr=cfg.lr, wd=expected_wd),
                atol=1e-6, rtol=1e-6,
            )
            torch.testing.assert_close(
                p_head.detach(),
                _hand_adamw_step1(w_h_before, p_head.grad, lr=cfg.lr * training.LINEAR_HEAD_LR_RATIO, wd=0.01),
                atol=1e-6, rtol=1e-6,
            )
            # Mutant check: W=p30 must not match wd=0.1.
            if w_tok == "p30":
                wrong = _hand_adamw_step1(w_g_before, p_graph.grad, lr=cfg.lr, wd=0.1)
                self.assertFalse(torch.allclose(p_graph.detach(), wrong, atol=1e-4))

        # S in {w1, w10, w100}: own group for decoder.out.weight (and gamma under R=gam; both outputs under R=rml).
        for s_tok, expected_wd in (("w1", 1.0), ("w10", 10.0), ("w100", 100.0)):
            spec = lgm.cell_spec_from_factors({**lgm.A3_V1_FACTORS, "S": s_tok})
            model, head, _ = lgm.build_cell(spec, fold, 5, cfg)
            opt = lgm.make_cell_optimizer(spec, model, head, cfg)
            out_w = model.decoder.out.weight
            with torch.no_grad():
                out_w.fill_(2.0)
            out_w.grad = torch.full_like(out_w, 0.5)
            w_before = out_w.detach().clone()
            opt.step()
            torch.testing.assert_close(
                out_w.detach(), _hand_adamw_step1(w_before, out_w.grad, lr=cfg.lr, wd=expected_wd),
                atol=1e-6, rtol=1e-6,
            )
            if s_tok == "w100":
                wrong = _hand_adamw_step1(w_before, out_w.grad, lr=cfg.lr, wd=1.0)
                self.assertFalse(torch.allclose(out_w.detach(), wrong, atol=1e-3))

        # Under R=gam and S=w10, both out.weight and gamma sit in the wd=10 group.
        gam_w10 = lgm.cell_spec_from_factors({**lgm.A3_V1_FACTORS, "R": "gam", "S": "w10"})
        m_gw, h_gw, _ = lgm.build_cell(gam_w10, fold, 5, cfg)
        opt_gw = lgm.make_cell_optimizer(gam_w10, m_gw, h_gw, cfg)
        assert isinstance(m_gw.decoder, lgm.GatedLinearReadout)
        w10_groups = [g for g in opt_gw.param_groups if g["weight_decay"] == 10.0]
        self.assertEqual(len(w10_groups), 1)
        w10_ids = {id(p) for p in w10_groups[0]["params"]}
        self.assertEqual(w10_ids, {id(m_gw.decoder.out.weight), id(m_gw.decoder.gamma)})

        # Under R=rml and S=w10, both parallel output weights sit in the wd=10 group.
        rml_w10 = lgm.cell_spec_from_factors({**lgm.A3_V1_FACTORS, "R": "rml", "S": "w10"})
        m_rw, h_rw, _ = lgm.build_cell(rml_w10, fold, 5, cfg)
        opt_rw = lgm.make_cell_optimizer(rml_w10, m_rw, h_rw, cfg)
        assert isinstance(m_rw.decoder, lgm.ResidualMLPReadout)
        assert isinstance(m_rw.decoder.mlp, (MLPDecoder, lgm.FlexMLPDecoder))
        rml_w10_groups = [g for g in opt_rw.param_groups if g["weight_decay"] == 10.0]
        self.assertEqual(len(rml_w10_groups), 1)
        self.assertEqual(
            {id(p) for p in rml_w10_groups[0]["params"]},
            {id(m_rw.decoder.linear.out.weight), id(m_rw.decoder.mlp.out.weight)},
        )

    def test_anchor_rfz_and_rjt_match_fit_ridge_loocv_and_freeze_rules(self) -> None:
        fold = lgs.from_d066(syn.make_fold(5, "strong", n_train=24, n_test=12))
        cfg = syn.FitConfig(epochs=2)
        mu = float(fold.y_train.mean())
        ridge_ref = leak.fit_ridge_loocv(fold.f_train, fold.y_train - mu, fold.f_test)
        fte = torch.tensor(fold.f_test, dtype=torch.float32)

        for an_tok, expect_frozen in (("rfz", True), ("rjt", False)):
            spec = lgm.cell_spec_from_factors({**lgm.A3_V1_FACTORS, "AN": an_tok})
            model, head, _ = lgm.build_cell(spec, fold, 5, cfg)
            self.assertEqual(all(not p.requires_grad for p in head.parameters()), expect_frozen)
            got_pred = head(fte).detach().numpy()
            np.testing.assert_allclose(got_pred, ridge_ref.pred_test, atol=1e-5, rtol=1e-5)

            opt = lgm.make_cell_optimizer(spec, model, head, cfg)
            opt_ids = {id(p) for g in opt.param_groups for p in g["params"]}
            head_ids = {id(p) for p in head.parameters()}
            if expect_frozen:
                self.assertTrue(opt_ids.isdisjoint(head_ids))
            else:
                self.assertTrue(head_ids.issubset(opt_ids))

    def test_every_a3_factor_level_builds_and_runs_forward_cleanly(self) -> None:
        fold = lgs.make_screened_fold(5, "strong", n_train=24, n_test=12)
        cfg = syn.FitConfig(epochs=2)
        edges_t = lgs.edges_for(fold, "two")
        assert edges_t.edge_q is not None and edges_t.edge_sign is not None
        ea = lgm.build_edge_attr(edges_t.edge_q, edges_t.edge_sign)
        ew, _ = lgm.build_edge_weights(edges_t.edge_q, edges_t.edge_index, fold.x_train.shape[2])
        ftr = torch.tensor(fold.f_train, dtype=torch.float32)

        for factor, levels in lgm.A3_FACTORS.items():
            for level in levels:
                if factor == "G" and level in ("q", "m", "true", "rand", "k2", "k3", "rk2", "rk3"):
                    continue
                base = dict(lgm.A3_V1_FACTORS)
                if factor in ("N", "B"):
                    base["G"] = "t"
                base[factor] = level
                spec = lgm.cell_spec_from_factors(base)
                model, head, _ = lgm.build_cell(spec, fold, 5, cfg)
                if isinstance(model, lgm.A3STGNN):
                    out = model(
                        fold.x_train, edges_t.edge_index, edges_t.edge_type, head(ftr),
                        edge_attr=ea, edge_weight=ew,
                    )
                elif isinstance(model, lgm.EdgeAttrSTGNN):
                    out = model(fold.x_train, edges_t.edge_index, edges_t.edge_type, head(ftr), edge_attr=ea)
                else:
                    out = model(fold.x_train, edges_t.edge_index, edges_t.edge_type, head(ftr))
                self.assertEqual(tuple(out.pred.shape), (24, 1), f"{factor}={level}")
                self.assertTrue(torch.isfinite(out.pred).all(), f"{factor}={level}")


def _set_nonzero_readout_probe(decoder: torch.nn.Module) -> None:
    with torch.no_grad():
        if isinstance(decoder, lgm.ResidualMLPReadout):
            decoder.linear.out.weight.fill_(0.25)
            assert isinstance(decoder.mlp, (MLPDecoder, lgm.FlexMLPDecoder))
            decoder.mlp.out.weight.fill_(0.25)
        elif isinstance(decoder, lgm.GatedLinearReadout):
            decoder.gamma.fill_(0.25)
        elif isinstance(decoder, (MLPDecoder, lgm.FlexMLPDecoder, lgm.LinearReadout, lgm.HopwiseMLPDecoder)):
            decoder.out.weight.fill_(0.25)


def _reaching_init_digest(
    model: STGNN,
    head: torch.nn.Module,
    fold: lgs.GraphFold,
    edge_index: torch.Tensor,
    edge_type: torch.Tensor,
) -> str:
    """SHA-256 of initial bytes of every parameter whose gradient is non-zero under a fixed probe readout."""
    m_copy = copy.deepcopy(model).eval()
    h_copy = copy.deepcopy(head).eval()
    _set_nonzero_readout_probe(m_copy.decoder)
    for p in list(m_copy.parameters()) + list(h_copy.parameters()):
        p.requires_grad_(True)
    ftr = torch.tensor(fold.f_train[:4], dtype=torch.float32)
    out = m_copy(fold.x_train[:4], edge_index, edge_type, h_copy(ftr))
    out.pred.sum().backward()

    orig_params = dict(model.named_parameters())
    orig_head = dict(head.named_parameters())
    h = hashlib.sha256()
    for name, p_copy in sorted(m_copy.named_parameters()):
        if p_copy.grad is not None and bool((p_copy.grad != 0).any()):
            h.update(f"model.{name}".encode())
            h.update(orig_params[name].detach().cpu().numpy().tobytes())
    for name, p_copy in sorted(h_copy.named_parameters()):
        if p_copy.grad is not None and bool((p_copy.grad != 0).any()):
            h.update(f"head.{name}".encode())
            h.update(orig_head[name].detach().cpu().numpy().tobytes())
    return h.hexdigest()


def _train_and_predict_trace(
    spec: lgm.CellSpec,
    fold: lgs.GraphFold,
    edge_index: torch.Tensor,
    edge_type: torch.Tensor,
    *,
    seed: int = 5,
    epochs: int = 2,
    edge_attr: torch.Tensor | None = None,
    edge_weight: torch.Tensor | None = None,
) -> tuple[str, tuple[float, ...], torch.Tensor]:
    cfg = syn.FitConfig(epochs=epochs)
    model, head, _ = lgm.build_cell(spec, fold, seed, cfg)
    init_hash = _reaching_init_digest(model, head, fold, edge_index, edge_type)
    opt = lgm.make_cell_optimizer(spec, model, head, cfg)
    ftr = torch.tensor(fold.f_train, dtype=torch.float32)
    fte = torch.tensor(fold.f_test, dtype=torch.float32)
    ytr = torch.tensor(fold.y_train, dtype=torch.float32)[:, None]

    def _call(x: torch.Tensor, lin: torch.Tensor) -> torch.Tensor:
        if isinstance(model, lgm.A3STGNN):
            return model(x, edge_index, edge_type, lin, edge_attr=edge_attr, edge_weight=edge_weight).pred
        if isinstance(model, lgm.EdgeAttrSTGNN):
            return model(x, edge_index, edge_type, lin, edge_attr=edge_attr).pred
        return model(x, edge_index, edge_type, lin).pred

    losses = tuple(
        training.fit_fixed_epochs(
            [model, head],
            lambda: torch.nn.functional.mse_loss(_call(fold.x_train, head(ftr)), ytr),
            opt,
            epochs=cfg.epochs,
        )
    )
    model.eval()
    head.eval()
    with torch.no_grad():
        pred = _call(fold.x_test, head(fte))
    return init_hash, losses, pred


class CollapseRulesAndIdentityAliasTests(unittest.TestCase):
    def setUp(self) -> None:
        syn.configure_cpu()

    def test_collapse_rules_c1_through_c5_and_collapsed_factors(self) -> None:
        v1 = dict(lgm.A3_V1_FACTORS)
        # C1: G != t collapses N -> pr and B -> b0.
        c1 = lgm.canon_factors({**v1, "G": "c", "N": "x", "B": "b2"})
        self.assertEqual((c1["N"], c1["B"]), ("pr", "b0"))
        self.assertEqual(lgm.collapsed_factors({**v1, "G": "c", "N": "x", "B": "b2"}), ("N", "B"))
        # Under G=t, N=x and B=b2 survive.
        c1_t = lgm.canon_factors({**v1, "G": "t", "N": "x", "B": "b2"})
        self.assertEqual((c1_t["N"], c1_t["B"]), ("x", "b2"))

        # C2: G in {none, zero} resets N, AB, SC, H, B, EA, EW; G=zero also resets TC.
        dirty = {
            **v1, "N": "x", "AB": "a1", "SC": "gv2", "H": "h2a",
            "B": "b2", "EA": "e1", "EW": "u1", "TC": "t1",
        }
        c2_none = lgm.canon_factors({**dirty, "G": "none"})
        c2_zero = lgm.canon_factors({**dirty, "G": "zero"})
        for k, base_v in lgm.A3_GRAPH_INERT.items():
            self.assertEqual(c2_none[k], base_v)
            self.assertEqual(c2_zero[k], base_v)
        self.assertEqual(c2_none["TC"], "t1")
        self.assertEqual(c2_zero["TC"], "t0")

        # C3: SC=sig collapses N -> pr and AB -> a0.
        c3 = lgm.canon_factors({**v1, "G": "t", "N": "x", "AB": "a1", "SC": "sig"})
        self.assertEqual((c3["N"], c3["AB"]), ("pr", "a0"))
        self.assertEqual(lgm.collapsed_factors({**v1, "G": "t", "N": "x", "AB": "a1", "SC": "sig"}), ("N", "AB"))

        # C4: SC=mean collapses AB -> a0 and EA -> e0 (EW=u1 survives).
        c4 = lgm.canon_factors({**v1, "G": "t", "AB": "a1", "SC": "mean", "EA": "e1", "EW": "u1"})
        self.assertEqual((c4["AB"], c4["EA"], c4["EW"]), ("a0", "e0", "u1"))
        self.assertEqual(lgm.collapsed_factors({**v1, "G": "t", "AB": "a1", "SC": "mean", "EA": "e1"}), ("AB", "EA"))

        # C5: R=gam collapses I -> z.
        c5 = lgm.canon_factors({**v1, "R": "gam", "I": "i3"})
        self.assertEqual(c5["I"], "z")
        self.assertEqual(lgm.collapsed_factors({**v1, "R": "gam", "I": "i3"}), ("I",))

    def test_edge_token_and_unit_config_per_generator(self) -> None:
        v1 = dict(lgm.A3_V1_FACTORS)
        for gen in ("known1hop", "falseedge", "twohop"):
            for g in ("q", "k2", "k3", "rk2", "rk3"):
                self.assertIsNone(lgm.edge_token(gen, "strong", g, b2=False))
        for gen in ("screened", "nonlin"):
            for g in lgm.A3_FACTORS["G"]:
                self.assertIsNotNone(lgm.edge_token(gen, "strong", g, b2=False))
            self.assertEqual(lgm.edge_token(gen, "noise", "true", b2=False), "none")

        self.assertEqual(lgm.edge_token("known1hop", "strong", "true", b2=False), "fold")
        self.assertEqual(lgm.edge_token("falseedge", "strong", "true", b2=False), "nbr_only")
        self.assertEqual(lgm.edge_token("known1hop", "strong", "c", b2=False, cut="NC1"), "none")
        self.assertEqual(lgm.edge_token("known1hop", "strong", "t", b2=True), "fold:2rel")
        self.assertEqual(lgm.edge_token("known1hop", "strong", "t", b2=False), "fold")
        self.assertEqual(lgm.edge_token("twohop", "strong", "t", b2=False, cut="NC2"), "t|NC2")
        self.assertEqual(lgm.edge_token("twohop", "noise", "true", b2=False), "none")

        # Per-generator unit_config rules: xr -> xs, EA/EW off screened-like, I1, I3.
        u_xr = lgm.unit_config({**v1, "S": "xr", "EA": "e1", "EW": "u1"}, "twohop", "c")
        self.assertEqual((u_xr["S"], u_xr["EA"], u_xr["EW"]), ("xs", "e0", "u0"))
        u_nonlin = lgm.unit_config({**v1, "EA": "e1", "EW": "u1"}, "nonlin", "t")
        self.assertEqual((u_nonlin["EA"], u_nonlin["EW"]), ("e1", "u1"))
        u_i1 = lgm.unit_config({**v1, "G": "t", "N": "x"}, "known1hop", "fold")
        self.assertEqual(u_i1["N"], "pr")
        u_i3_b0 = lgm.unit_config({**v1, "SC": "gv2"}, "known1hop", "fold")
        self.assertEqual(u_i3_b0["SC"], "gat")
        u_i3_b2_off = lgm.unit_config({**v1, "G": "t", "B": "b2", "SC": "gv2"}, "known1hop", "fold:2rel", i3_at_b2=False)
        u_i3_b2_on = lgm.unit_config({**v1, "G": "t", "B": "b2", "SC": "gv2"}, "known1hop", "fold:2rel", i3_at_b2=True)
        self.assertEqual(u_i3_b2_off["SC"], "gv2")
        self.assertEqual(u_i3_b2_on["SC"], "gat")

    def _assert_bitwise_alias(
        self,
        trace_a: tuple[str, tuple[float, ...], torch.Tensor],
        trace_b: tuple[str, tuple[float, ...], torch.Tensor],
        label: str,
    ) -> None:
        hash_a, losses_a, pred_a = trace_a
        hash_b, losses_b, pred_b = trace_b
        self.assertEqual(hash_a, hash_b, f"{label}: init digest mismatch")
        self.assertEqual(losses_a, losses_b, f"{label}: epoch loss mismatch")
        self.assertTrue(torch.equal(pred_a, pred_b), f"{label}: held-out prediction mismatch")

    def test_identity_i1_single_nonempty_relation_n_x_vs_pr(self) -> None:
        for gen_name, fold in (
            ("known1hop", lgs.from_d066(syn.make_fold(5, "strong", n_train=24, n_test=12))),
            ("falseedge", lgs.make_false_edge_fold(5, "strong", n_train=24, n_test=12)),
        ):
            e_core = lgs.edges_for(fold, "core")
            e_two = lgs.edges_for(fold, "two")
            for ab in ("a0", "a1"):
                spec_pr = lgm.cell_spec_from_factors({**lgm.A3_V1_FACTORS, "G": "t", "N": "pr", "AB": ab})
                spec_x = lgm.cell_spec_from_factors({**lgm.A3_V1_FACTORS, "G": "t", "N": "x", "AB": ab})
                tr_pr = _train_and_predict_trace(spec_pr, fold, e_core.edge_index, e_core.edge_type)
                tr_x = _train_and_predict_trace(spec_x, fold, e_two.edge_index, e_two.edge_type)
                self._assert_bitwise_alias(tr_pr, tr_x, f"I1 {gen_name} AB={ab}")
            # With B=b2, basis composition changes the root transform so it must NOT match B=b0.
            spec_b0 = lgm.cell_spec_from_factors({**lgm.A3_V1_FACTORS, "G": "t", "B": "b0"})
            spec_b2 = lgm.cell_spec_from_factors({**lgm.A3_V1_FACTORS, "G": "t", "B": "b2"})
            tr_b0 = _train_and_predict_trace(spec_b0, fold, e_two.edge_index, e_two.edge_type)
            tr_b2 = _train_and_predict_trace(spec_b2, fold, e_two.edge_index, e_two.edge_type)
            self.assertNotEqual(tr_b0[0], tr_b2[0])

    def test_identity_i2_twohop_merged_equals_single_relation(self) -> None:
        fold = lgs.make_two_hop_fold(5, "strong", n_train=24, n_test=12)
        e_merged = lgs.edges_for(fold, "merged20")
        e_single = lgs.edges_for(fold, "single")
        spec_m = lgm.cell_spec_from_factors({**lgm.A3_V1_FACTORS, "G": "m"})
        spec_a00 = lgm.cell_spec("A00")
        tr_m = _train_and_predict_trace(spec_m, fold, e_merged.edge_index, e_merged.edge_type)
        tr_a00 = _train_and_predict_trace(spec_a00, fold, e_single.edge_index, e_single.edge_type)
        self._assert_bitwise_alias(tr_m, tr_a00, "I2 twohop G=m vs A00")

    def test_identity_i3_known1hop_one_edge_scorers(self) -> None:
        fold = lgs.from_d066(syn.make_fold(5, "strong", n_train=24, n_test=12))
        edges = lgs.edges_for(fold, "core")
        base_tr = _train_and_predict_trace(
            lgm.cell_spec_from_factors({**lgm.A3_V1_FACTORS, "G": "c", "SC": "gat"}),
            fold, edges.edge_index, edges.edge_type,
        )
        for sc in ("mean", "gv2"):
            tr = _train_and_predict_trace(
                lgm.cell_spec_from_factors({**lgm.A3_V1_FACTORS, "G": "c", "SC": sc}),
                fold, edges.edge_index, edges.edge_type,
            )
            self._assert_bitwise_alias(base_tr, tr, f"I3 B=b0 SC={sc}")

    def test_i3_b2_identity(self) -> None:
        fold = lgs.from_d066(syn.make_fold(5, "strong", n_train=24, n_test=12))
        edges = lgs.edges_for(fold, "two")
        base_tr = _train_and_predict_trace(
            lgm.cell_spec_from_factors({**lgm.A3_V1_FACTORS, "G": "t", "B": "b2", "AB": "a0", "SC": "gat"}),
            fold, edges.edge_index, edges.edge_type,
        )
        for sc in ("mean", "gv2"):
            tr = _train_and_predict_trace(
                lgm.cell_spec_from_factors({**lgm.A3_V1_FACTORS, "G": "t", "B": "b2", "AB": "a0", "SC": sc}),
                fold, edges.edge_index, edges.edge_type,
            )
            self._assert_bitwise_alias(base_tr, tr, f"I3 B=b2 SC={sc}")

    def test_identities_i4_i5_i6_edge_set_aliases(self) -> None:
        v1 = dict(lgm.A3_V1_FACTORS)
        spec_true = lgm.cell_spec_from_factors({**v1, "G": "true"})
        spec_none = lgm.cell_spec_from_factors({**v1, "G": "none"})
        spec_c = lgm.cell_spec_from_factors({**v1, "G": "c"})

        # I4: G=true on noise resolves independently through edges_for_a3 to empty edges -> G=none.
        noise_folds = (
            lgs.from_d066(syn.make_fold(5, "noise", n_train=24, n_test=12)),
            lgs.make_two_hop_fold(5, "noise", n_train=24, n_test=12),
            lgs.make_false_edge_fold(5, "noise", n_train=24, n_test=12),
            lgs.make_screened_fold(5, "noise", n_train=24, n_test=12),
            lgs.make_nonlin_fold(5, "noise", n_train=24, n_test=12),
        )
        for nf in noise_folds:
            e_true = lgs.edges_for_a3(nf, "true")
            e_none = lgs.edges_for_a3(nf, "none")
            self.assertEqual(int(e_true.edge_index.shape[1]), 0)
            self._assert_bitwise_alias(
                _train_and_predict_trace(spec_true, nf, e_true.edge_index, e_true.edge_type),
                _train_and_predict_trace(spec_none, nf, e_none.edge_index, e_none.edge_type),
                f"I4 {nf.generator} noise G=true vs G=none",
            )

        # I5: G=true on known1hop signal resolves independently to fold's edge -> G=c.
        sig_fold = lgs.from_d066(syn.make_fold(5, "strong", n_train=24, n_test=12))
        e_sig_true = lgs.edges_for_a3(sig_fold, "true")
        e_sig_c = lgs.edges_for_a3(sig_fold, "c")
        self._assert_bitwise_alias(
            _train_and_predict_trace(spec_true, sig_fold, e_sig_true.edge_index, e_sig_true.edge_type),
            _train_and_predict_trace(spec_c, sig_fold, e_sig_c.edge_index, e_sig_c.edge_type),
            "I5 G=true known1hop signal vs G=c",
        )

        # I6: NC1 cut on known1hop resolves independently via cut={(1, 0)} -> G=none (incl. E=dir AB=a1).
        e_nc1 = lgs.edges_for_a3(sig_fold, "c", cut=frozenset({(1, 0)}))
        e_sig_none = lgs.edges_for_a3(sig_fold, "none")
        self.assertEqual(int(e_nc1.edge_index.shape[1]), 0)
        self._assert_bitwise_alias(
            _train_and_predict_trace(spec_c, sig_fold, e_nc1.edge_index, e_nc1.edge_type),
            _train_and_predict_trace(spec_none, sig_fold, e_sig_none.edge_index, e_sig_none.edge_type),
            "I6 NC1 on known1hop vs G=none",
        )
        spec_dir_c_a1 = lgm.cell_spec_from_factors({**v1, "E": "dir", "G": "c", "AB": "a1"})
        spec_dir_none = lgm.cell_spec_from_factors({**v1, "E": "dir", "G": "none"})
        self._assert_bitwise_alias(
            _train_and_predict_trace(spec_dir_c_a1, sig_fold, e_nc1.edge_index, e_nc1.edge_type),
            _train_and_predict_trace(spec_dir_none, sig_fold, e_sig_none.edge_index, e_sig_none.edge_type),
            "I6 E=dir AB=a1 NC1 on known1hop vs G=none",
        )

    def test_identity_i7_zero_graph_makes_graph_factors_inert(self) -> None:
        fold = lgs.make_screened_fold(5, "strong", n_train=24, n_test=12)
        edges = lgs.edges_for(fold, "two")
        assert edges.edge_q is not None and edges.edge_sign is not None
        ea = lgm.build_edge_attr(edges.edge_q, edges.edge_sign)
        ew, _ = lgm.build_edge_weights(edges.edge_q, edges.edge_index, fold.x_train.shape[2])

        base_spec = lgm.cell_spec_from_factors({**lgm.A3_V1_FACTORS, "G": "zero"}, canonicalize=False)
        base_tr = _train_and_predict_trace(base_spec, fold, edges.edge_index, edges.edge_type)
        variants = (
            {"N": "x"}, {"AB": "a1"}, {"SC": "mean"}, {"SC": "gv2"}, {"SC": "sig"},
            {"H": "h2c"}, {"H": "h2a"}, {"H": "h2g"}, {"B": "b2"},
            {"EA": "e1"}, {"EW": "u1"}, {"TC": "t1"},
        )
        for override in variants:
            spec = lgm.cell_spec_from_factors(
                {**lgm.A3_V1_FACTORS, "G": "zero", **override}, canonicalize=False
            )
            tr = _train_and_predict_trace(
                spec, fold, edges.edge_index, edges.edge_type, edge_attr=ea, edge_weight=ew
            )
            self._assert_bitwise_alias(base_tr, tr, f"I7 G=zero {override}")

    def test_identity_i8_none_graph_makes_abstain_and_heads_inert(self) -> None:
        fold = lgs.from_d066(syn.make_fold(5, "strong", n_train=24, n_test=12))
        empty_i = torch.empty((2, 0), dtype=torch.int64)
        empty_t = torch.empty((0,), dtype=torch.int64)
        base_spec = lgm.cell_spec_from_factors({**lgm.A3_V1_FACTORS, "G": "none"}, canonicalize=False)
        base_tr = _train_and_predict_trace(base_spec, fold, empty_i, empty_t)
        for override in ({"AB": "a1"}, {"H": "h2c"}, {"H": "h2a"}, {"H": "h2g"}, {"AB": "a1", "H": "h2a"}):
            spec = lgm.cell_spec_from_factors(
                {**lgm.A3_V1_FACTORS, "G": "none", **override}, canonicalize=False
            )
            tr = _train_and_predict_trace(spec, fold, empty_i, empty_t)
            self._assert_bitwise_alias(base_tr, tr, f"I8 G=none {override}")

    def test_section3_combination_definitions(self) -> None:
        fold = lgs.make_screened_fold(5, "strong", n_train=24, n_test=12)
        cfg = syn.FitConfig(epochs=2)
        v1 = dict(lgm.A3_V1_FACTORS)

        # One-relation SC=gat builds RGATStack when AB=a0 and CrossRelationStack(abstain=True) when AB=a1.
        m_a0, _, _ = lgm.build_cell(lgm.cell_spec_from_factors({**v1, "G": "c", "AB": "a0"}), fold, 5, cfg)
        m_a1, _, _ = lgm.build_cell(lgm.cell_spec_from_factors({**v1, "G": "c", "AB": "a1"}), fold, 5, cfg)
        self.assertIs(type(m_a0.rgat), RGATStack)
        self.assertIsInstance(m_a1.rgat, lgm.CrossRelationStack)
        self.assertTrue(m_a1.rgat.abstain)

        # Root transform persists on every layer across H/SC/AB/EA/EW and is basis-composed under B=b2.
        for override in ({"H": "h2a"}, {"SC": "mean"}, {"SC": "sig"}, {"EA": "e1"}, {"EW": "u1"}):
            m, _, _ = lgm.build_cell(lgm.cell_spec_from_factors({**v1, "G": "t", **override}), fold, 5, cfg)
            for raw_layer in m.rgat.layers:
                layer = cast(lgm.CrossRelationAttention, raw_layer)
                self.assertIsInstance(layer.root, torch.nn.Linear)
        m_b2, _, _ = lgm.build_cell(lgm.cell_spec_from_factors({**v1, "G": "t", "B": "b2"}), fold, 5, cfg)
        for raw_layer in m_b2.rgat.layers:
            layer = cast(lgm.CrossRelationAttention, raw_layer)
            self.assertIsNotNone(layer.bases)
            self.assertIsNotNone(layer.basis_coeff)
            assert layer.basis_coeff is not None
            self.assertEqual(int(layer.basis_coeff.shape[0]), lgm.NUM_RELATIONS + 1)

        # E=dir with NE=n1 allocates node_embedding of width 31 (h0 width, not d).
        m_dir_ne, _, _ = lgm.build_cell(
            lgm.cell_spec_from_factors({**v1, "E": "dir", "NE": "n1", "D": "d24"}), fold, 5, cfg
        )
        assert isinstance(m_dir_ne, lgm.A3STGNN) and m_dir_ne.node_embedding is not None
        self.assertEqual(tuple(m_dir_ne.node_embedding.shape), (fold.x_train.shape[2], 31))


class Section78IdentityTests(unittest.TestCase):
    def setUp(self) -> None:
        syn.configure_cpu()

    def test_gamma_one_step_adamw_in_w_group_vs_mutant(self) -> None:
        fold = lgs.from_d066(syn.make_fold(5, "strong", n_train=24, n_test=12))
        cfg = syn.FitConfig(epochs=2)
        spec = lgm.cell_spec_from_factors({**lgm.A3_V1_FACTORS, "R": "gam", "S": "w10"})
        model, head, _ = lgm.build_cell(spec, fold, 5, cfg)
        opt = lgm.make_cell_optimizer(spec, model, head, cfg)
        assert isinstance(model.decoder, lgm.GatedLinearReadout)
        gamma = model.decoder.gamma
        with torch.no_grad():
            gamma.fill_(2.0)
        gamma.grad = torch.full_like(gamma, 0.5)
        before = gamma.detach().clone()
        opt.step()
        torch.testing.assert_close(
            gamma.detach(), _hand_adamw_step1(before, gamma.grad, lr=cfg.lr, wd=10.0), atol=1e-6, rtol=1e-6
        )
        # Mutant leaving gamma out of the w* group (wd=0.0) must disagree.
        mutant = _hand_adamw_step1(before, gamma.grad, lr=cfg.lr, wd=0.0)
        self.assertFalse(torch.allclose(gamma.detach(), mutant, atol=1e-4))

    def test_branch_live(self) -> None:
        fold = lgs.make_screened_fold(5, "strong", n_train=24, n_test=12)
        cfg = syn.FitConfig(epochs=2)
        # Explicit multi-edge fixture guarantees competing in-edges into CPI even on tiny folds.
        edge_index = torch.tensor([[1, 2, 3], [0, 0, 0]], dtype=torch.int64)
        edge_type = torch.tensor([0, 0, 1], dtype=torch.int64)
        edge_q = torch.tensor([1e-4, 0.02, 0.15], dtype=torch.float64)
        edge_sign = torch.tensor([1.0, -1.0, 1.0], dtype=torch.float64)
        ea = lgm.build_edge_attr(edge_q, edge_sign)
        ew, _ = lgm.build_edge_weights(edge_q, edge_index, fold.x_train.shape[2])
        ftr = torch.tensor(fold.f_train[:6], dtype=torch.float32)
        x = fold.x_train[:6]
        v1 = dict(lgm.A3_V1_FACTORS)

        def _eval_with_probe(
            m: lgm.A3STGNN,
            h: torch.nn.Module,
            *,
            attr: torch.Tensor | None = None,
            weight: torch.Tensor | None = None,
            apply_probe: bool = True,
        ) -> torch.Tensor:
            m.eval()
            h.eval()
            if apply_probe:
                _set_nonzero_readout_probe(m.decoder)
            torch.manual_seed(99)
            return m(x, edge_index, edge_type, h(ftr), edge_attr=attr, edge_weight=weight).pred

        # 1. R=gam: neutral gamma=0 matches zero correction bit-for-bit; non-zero gamma moves pred and gets grad.
        m_gam, h_gam, _ = lgm.build_cell(lgm.cell_spec_from_factors({**v1, "R": "gam"}), fold, 5, cfg)
        assert isinstance(m_gam, lgm.A3STGNN) and isinstance(m_gam.decoder, lgm.GatedLinearReadout)
        p_zero = _eval_with_probe(m_gam, h_gam, apply_probe=False)
        p_bypass = m_gam(x, edge_index, edge_type, h_gam(ftr), decoder_zero=True).pred
        self.assertTrue(torch.equal(p_zero, p_bypass))
        with torch.no_grad():
            m_gam.decoder.gamma.fill_(0.5)
        m_gam.zero_grad(set_to_none=True)
        p_live = _eval_with_probe(m_gam, h_gam, apply_probe=False)
        self.assertFalse(torch.equal(p_live, p_zero))
        p_live.sum().backward()
        assert m_gam.decoder.gamma.grad is not None
        self.assertGreater(float(m_gam.decoder.gamma.grad.abs().sum()), 0.0)

        # 2. R=rml: zeroed MLP branch equals R=lin bit-for-bit; non-zero MLP output moves pred and gets grad.
        m_lin, h_lin, _ = lgm.build_cell(lgm.cell_spec_from_factors({**v1, "R": "lin"}), fold, 5, cfg)
        m_rml, h_rml, _ = lgm.build_cell(lgm.cell_spec_from_factors({**v1, "R": "rml"}), fold, 5, cfg)
        assert isinstance(m_lin, lgm.A3STGNN) and isinstance(m_rml, lgm.A3STGNN)
        assert isinstance(m_lin.decoder, lgm.LinearReadout) and isinstance(m_rml.decoder, lgm.ResidualMLPReadout)
        assert isinstance(m_rml.decoder.mlp, (MLPDecoder, lgm.FlexMLPDecoder))
        with torch.no_grad():
            m_lin.decoder.out.weight.fill_(0.2)
            m_rml.decoder.linear.out.weight.fill_(0.2)
            m_rml.decoder.mlp.out.weight.zero_()
        p_lin = _eval_with_probe(m_lin, h_lin, apply_probe=False)
        p_rml_neutral = _eval_with_probe(m_rml, h_rml, apply_probe=False)
        self.assertTrue(torch.equal(p_lin, p_rml_neutral))
        with torch.no_grad():
            m_rml.decoder.mlp.out.weight.fill_(0.2)
        m_rml.zero_grad(set_to_none=True)
        p_rml_live = _eval_with_probe(m_rml, h_rml, apply_probe=False)
        self.assertFalse(torch.equal(p_rml_live, p_rml_neutral))
        p_rml_live.sum().backward()
        assert m_rml.decoder.mlp.out.weight.grad is not None
        self.assertGreater(float(m_rml.decoder.mlp.out.weight.grad.abs().sum()), 0.0)

        # 3. EA=e1: zero edge_proj equals EA=e0 bit-for-bit; non-zero edge_proj moves pred and gets grad.
        m_e0, h_e0, _ = lgm.build_cell(lgm.cell_spec_from_factors({**v1, "G": "t", "N": "x"}), fold, 5, cfg)
        m_e1, h_e1, _ = lgm.build_cell(
            lgm.cell_spec_from_factors({**v1, "G": "t", "N": "x", "EA": "e1"}), fold, 5, cfg
        )
        assert isinstance(m_e0, lgm.A3STGNN) and isinstance(m_e1, lgm.A3STGNN)
        p_e0 = _eval_with_probe(m_e0, h_e0)
        p_e1_neutral = _eval_with_probe(m_e1, h_e1, attr=ea)
        self.assertTrue(torch.equal(p_e0, p_e1_neutral))
        layer0 = cast(lgm.CrossRelationAttention, m_e1.rgat.layers[0])
        assert layer0.edge_proj is not None
        with torch.no_grad():
            layer0.edge_proj.weight.fill_(0.4)
        m_e1.zero_grad(set_to_none=True)
        p_e1_live = _eval_with_probe(m_e1, h_e1, attr=ea)
        self.assertFalse(torch.equal(p_e1_live, p_e1_neutral))
        p_e1_live.sum().backward()
        assert layer0.edge_proj.weight.grad is not None
        self.assertGreater(float(layer0.edge_proj.weight.grad.abs().sum()), 0.0)

        # 4. NE=n1: zero node_embedding equals NE=n0 bit-for-bit; non-zero NE moves pred and gets grad.
        m_n0, h_n0, _ = lgm.build_cell(lgm.cell_spec_from_factors(v1), fold, 5, cfg)
        m_n1, h_n1, _ = lgm.build_cell(lgm.cell_spec_from_factors({**v1, "NE": "n1"}), fold, 5, cfg)
        assert isinstance(m_n0, lgm.A3STGNN) and isinstance(m_n1, lgm.A3STGNN) and m_n1.node_embedding is not None
        p_n0 = _eval_with_probe(m_n0, h_n0)
        p_n1_neutral = _eval_with_probe(m_n1, h_n1)
        self.assertTrue(torch.equal(p_n0, p_n1_neutral))
        with torch.no_grad():
            m_n1.node_embedding.fill_(0.3)
        m_n1.zero_grad(set_to_none=True)
        p_n1_live = _eval_with_probe(m_n1, h_n1)
        self.assertFalse(torch.equal(p_n1_live, p_n1_neutral))
        p_n1_live.sum().backward()
        assert m_n1.node_embedding.grad is not None
        self.assertGreater(float(m_n1.node_embedding.grad.abs().sum()), 0.0)

        # 5. TC=t1: identity conv equals TC=t0 bit-for-bit; non-identity conv moves pred and gets grad.
        m_t0, h_t0, _ = lgm.build_cell(lgm.cell_spec_from_factors({**v1, "G": "t", "N": "x"}), fold, 5, cfg)
        m_t1, h_t1, _ = lgm.build_cell(
            lgm.cell_spec_from_factors({**v1, "G": "t", "N": "x", "TC": "t1"}), fold, 5, cfg
        )
        assert isinstance(m_t0, lgm.A3STGNN) and isinstance(m_t1, lgm.A3STGNN)
        assert isinstance(m_t1.rgat, lgm.CrossRelationStack) and m_t1.rgat.inter_hop_conv is not None
        conv = m_t1.rgat.inter_hop_conv.conv
        with torch.no_grad():
            conv.weight.zero_()
            conv.bias.zero_()
            for ch in range(conv.weight.shape[0]):
                conv.weight[ch, ch, -1] = 1.0
        p_t0 = _eval_with_probe(m_t0, h_t0)
        p_t1_neutral = _eval_with_probe(m_t1, h_t1)
        torch.testing.assert_close(p_t0, p_t1_neutral, atol=1e-6, rtol=1e-6)
        with torch.no_grad():
            conv.weight.add_(0.25)
        m_t1.zero_grad(set_to_none=True)
        p_t1_live = _eval_with_probe(m_t1, h_t1)
        self.assertFalse(torch.equal(p_t1_live, p_t1_neutral))
        p_t1_live.sum().backward()
        assert conv.weight.grad is not None
        self.assertGreater(float(conv.weight.grad.abs().sum()), 0.0)

        # 6. EW=u1: unit weights equal EW=u0 bit-for-bit; non-uniform weights move pred.
        m_u1, h_u1, _ = lgm.build_cell(
            lgm.cell_spec_from_factors({**v1, "G": "t", "N": "x", "EW": "u1"}), fold, 5, cfg
        )
        assert isinstance(m_u1, lgm.A3STGNN)
        ones_w = torch.ones_like(ew)
        self.assertTrue(torch.equal(p_e0, _eval_with_probe(m_u1, h_u1, weight=ones_w)))
        self.assertFalse(torch.equal(p_e0, _eval_with_probe(m_u1, h_u1, weight=ew)))

        # 7. H=h2a / h2g: perturbing head 1 changes forecast and receives non-zero gradient.
        for h_tok in ("h2a", "h2g"):
            m_h, h_h, _ = lgm.build_cell(
                lgm.cell_spec_from_factors({**v1, "G": "t", "N": "x", "H": h_tok}), fold, 5, cfg
            )
            assert isinstance(m_h, lgm.A3STGNN)
            p_before = _eval_with_probe(m_h, h_h)
            last_layer = cast(lgm.CrossRelationAttention, m_h.rgat.layers[1])
            half = last_layer.weight.shape[-1] // 2
            with torch.no_grad():
                last_layer.weight[:, :, half:].add_(0.3)
            m_h.zero_grad(set_to_none=True)
            p_after = _eval_with_probe(m_h, h_h)
            self.assertFalse(torch.equal(p_before, p_after), f"H={h_tok} head 1 perturbation inert")
            p_after.sum().backward()
            assert last_layer.weight.grad is not None
            self.assertGreater(float(last_layer.weight.grad[:, :, half:].abs().sum()), 0.0)

        # 8. I=i3: zeroing final maps equals I=z bitwise; non-zero I=i3 moves pred and gets grad.
        m_z, h_z, _ = lgm.build_cell(lgm.cell_spec_from_factors({**v1, "I": "z"}), fold, 5, cfg)
        m_i3, h_i3, _ = lgm.build_cell(lgm.cell_spec_from_factors({**v1, "I": "i3"}), fold, 5, cfg)
        assert isinstance(m_z, lgm.A3STGNN) and isinstance(m_i3, lgm.A3STGNN)
        p_z = _eval_with_probe(m_z, h_z, apply_probe=False)
        p_i3 = _eval_with_probe(m_i3, h_i3, apply_probe=False)
        self.assertFalse(torch.equal(p_z, p_i3))
        p_i3.sum().backward()
        assert m_i3.decoder.out.weight.grad is not None
        self.assertGreater(float(m_i3.decoder.out.weight.grad.abs().sum()), 0.0)
        with torch.no_grad():
            m_i3.decoder.out.weight.zero_()
        self.assertTrue(torch.equal(_eval_with_probe(m_i3, h_i3, apply_probe=False), p_z))

        # 9. Pairwise non-base combinations: perturb ONE branch at a time and assert both pred delta and nonzero grad.
        def _assert_one_branch_live(
            m: lgm.A3STGNN,
            h: torch.nn.Module,
            param: torch.nn.Parameter,
            delta: float,
            *,
            attr: torch.Tensor | None = None,
            weight: torch.Tensor | None = None,
            apply_probe: bool = True,
            label: str,
        ) -> None:
            saved = param.detach().clone()
            p0 = _eval_with_probe(m, h, attr=attr, weight=weight, apply_probe=apply_probe)
            with torch.no_grad():
                param.add_(delta)
            m.zero_grad(set_to_none=True)
            p1 = _eval_with_probe(m, h, attr=attr, weight=weight, apply_probe=apply_probe)
            self.assertFalse(torch.equal(p0, p1), f"{label}: forecast unchanged")
            p1.sum().backward()
            assert param.grad is not None, f"{label}: missing gradient"
            self.assertGreater(float(param.grad.abs().sum()), 0.0, f"{label}: zero gradient")
            with torch.no_grad():
                param.copy_(saved)

        # (a) EA=e1 + NE=n1 + TC=t1 + R=rml: test NE, EA, TC, and rml MLP output strictly one at a time.
        m_combo, h_combo, _ = lgm.build_cell(
            lgm.cell_spec_from_factors({**v1, "G": "t", "N": "x", "EA": "e1", "NE": "n1", "TC": "t1", "R": "rml"}),
            fold, 5, cfg,
        )
        assert isinstance(m_combo, lgm.A3STGNN) and m_combo.node_embedding is not None
        assert isinstance(m_combo.rgat, lgm.CrossRelationStack) and m_combo.rgat.inter_hop_conv is not None
        assert isinstance(m_combo.decoder, lgm.ResidualMLPReadout)
        assert isinstance(m_combo.decoder.mlp, (MLPDecoder, lgm.FlexMLPDecoder))
        combo_l0 = cast(lgm.CrossRelationAttention, m_combo.rgat.layers[0])
        assert combo_l0.edge_proj is not None
        _assert_one_branch_live(m_combo, h_combo, m_combo.node_embedding, 0.25, attr=ea, label="combo/NE")
        _assert_one_branch_live(m_combo, h_combo, combo_l0.edge_proj.weight, 0.4, attr=ea, label="combo/EA")
        _assert_one_branch_live(
            m_combo, h_combo, m_combo.rgat.inter_hop_conv.conv.weight, 0.25, attr=ea, label="combo/TC"
        )
        _assert_one_branch_live(
            m_combo, h_combo, m_combo.decoder.mlp.out.weight, 0.25, attr=ea, apply_probe=False, label="combo/rml_mlp"
        )

        # (b) EW x multi-head (4-D ew[None,:,None,None] path) and EA x h2a/h2g.
        for h_tok in ("h2c", "h2a", "h2g"):
            m_mh, h_mh, _ = lgm.build_cell(
                lgm.cell_spec_from_factors({**v1, "G": "t", "N": "x", "H": h_tok, "EA": "e1", "EW": "u1"}),
                fold, 5, cfg,
            )
            assert isinstance(m_mh, lgm.A3STGNN)
            p_ones = _eval_with_probe(m_mh, h_mh, attr=ea, weight=ones_w)
            p_ew = _eval_with_probe(m_mh, h_mh, attr=ea, weight=ew)
            self.assertFalse(torch.equal(p_ones, p_ew), f"EW x {h_tok} inert")
            mh_l0 = cast(lgm.CrossRelationAttention, m_mh.rgat.layers[0])
            assert mh_l0.edge_proj is not None
            _assert_one_branch_live(m_mh, h_mh, mh_l0.edge_proj.weight, 0.4, attr=ea, weight=ew, label=f"EA x {h_tok}")

        # (c) EA x SC in {gv2, sig}.
        for sc_tok in ("gv2", "sig"):
            m_sc, h_sc, _ = lgm.build_cell(
                lgm.cell_spec_from_factors({**v1, "G": "t", "SC": sc_tok, "EA": "e1"}), fold, 5, cfg
            )
            assert isinstance(m_sc, lgm.A3STGNN)
            sc_l0 = cast(lgm.CrossRelationAttention, m_sc.rgat.layers[0])
            assert sc_l0.edge_proj is not None
            _assert_one_branch_live(m_sc, h_sc, sc_l0.edge_proj.weight, 0.4, attr=ea, label=f"EA x {sc_tok}")

        # (d) NE x E=dir, R=gam x S=w10, I=i3 x R=rml, RN=r1 x E=har.
        m_dn, h_dn, _ = lgm.build_cell(
            lgm.cell_spec_from_factors({**v1, "E": "dir", "NE": "n1"}), fold, 5, cfg
        )
        assert isinstance(m_dn, lgm.A3STGNN) and m_dn.node_embedding is not None
        _assert_one_branch_live(m_dn, h_dn, m_dn.node_embedding, 0.25, label="NE x E=dir")

        m_gw, h_gw, _ = lgm.build_cell(
            lgm.cell_spec_from_factors({**v1, "R": "gam", "S": "w10"}), fold, 5, cfg
        )
        assert isinstance(m_gw, lgm.A3STGNN) and isinstance(m_gw.decoder, lgm.GatedLinearReadout)
        _assert_one_branch_live(m_gw, h_gw, m_gw.decoder.gamma, 0.5, apply_probe=False, label="R=gam x S=w10")

        m_ir, h_ir, _ = lgm.build_cell(
            lgm.cell_spec_from_factors({**v1, "R": "rml", "I": "i3"}), fold, 5, cfg
        )
        assert isinstance(m_ir, lgm.A3STGNN) and isinstance(m_ir.decoder, lgm.ResidualMLPReadout)
        assert isinstance(m_ir.decoder.mlp, (MLPDecoder, lgm.FlexMLPDecoder))
        _assert_one_branch_live(m_ir, h_ir, m_ir.decoder.linear.out.weight, 0.2, apply_probe=False, label="I=i3 x rml_lin")
        _assert_one_branch_live(m_ir, h_ir, m_ir.decoder.mlp.out.weight, 0.2, apply_probe=False, label="I=i3 x rml_mlp")

        m_rh, h_rh, _ = lgm.build_cell(
            lgm.cell_spec_from_factors({**v1, "E": "har", "RN": "r1"}), fold, 5, cfg
        )
        assert isinstance(m_rh, lgm.A3STGNN) and isinstance(m_rh.encoder, lgm.HARLagEncoder)
        _assert_one_branch_live(m_rh, h_rh, m_rh.encoder.proj.weight, 0.2, label="RN=r1 x E=har")

    def test_abstain_weight(self) -> None:
        torch.manual_seed(60)
        x = torch.randn(2, 3, 2, 8)
        edge_index = torch.tensor([[1], [0]], dtype=torch.int64)
        edge_type = torch.tensor([0], dtype=torch.int64)
        layer = lgm.CrossRelationAttention(8, 8, num_relations=2, dropout=0.0, abstain=True)
        mutant = lgm.CrossRelationAttention(8, 8, num_relations=2, dropout=0.0, abstain=False)
        with torch.no_grad():
            layer.attn_src.zero_()
            layer.attn_dst.zero_()
            assert layer.abstain_logit is not None
            layer.abstain_logit.zero_()
            mutant.weight.copy_(layer.weight)
            mutant.root.weight.copy_(layer.root.weight)
            mutant.root.bias.copy_(layer.root.bias)
            mutant.attn_src.zero_()
            mutant.attn_dst.zero_()

        out_ab, attn_ab = layer(x, edge_index, edge_type)
        out_mut, attn_mut = mutant(x, edge_index, edge_type)
        # Score 0 + abstain logit 0 -> exact weight 1/2 and message m/2.
        torch.testing.assert_close(attn_ab, torch.full_like(attn_ab, 0.5), atol=1e-7, rtol=1e-7)
        root0 = layer.root(x[:, :, 0])
        msg = x[:, :, 1] @ layer.weight[0]
        torch.testing.assert_close(out_ab[:, :, 0], root0 + 0.5 * msg, atol=1e-6, rtol=1e-6)
        # Slot-ignoring mutant gives weight 1.0 and disagrees.
        torch.testing.assert_close(attn_mut, torch.ones_like(attn_mut), atol=1e-7, rtol=1e-7)
        self.assertFalse(torch.allclose(out_ab[:, :, 0], out_mut[:, :, 0], atol=1e-4))

    def test_bypass_all_readouts(self) -> None:
        fold = lgs.from_d066(syn.make_fold(5, "strong", n_train=24, n_test=12))
        edges = lgs.edges_for(fold, "core")
        cfg = syn.FitConfig(epochs=2)
        ftr = torch.tensor(fold.f_train[:8], dtype=torch.float32)
        v1 = dict(lgm.A3_V1_FACTORS)

        for r_tok in lgm.A3_FACTORS["R"]:
            spec = lgm.cell_spec_from_factors({**v1, "R": r_tok, "I": "i3" if r_tok != "gam" else "z"})
            model, head, _ = lgm.build_cell(spec, fold, 5, cfg)
            _set_nonzero_readout_probe(model.decoder)
            model.eval()
            head.eval()
            with torch.no_grad():
                lin = head(ftr)
                expected = model.target_mean + lin[:, None]
                got = model(fold.x_train[:8], edges.edge_index, edges.edge_type, lin, decoder_zero=True).pred
            self.assertTrue(torch.equal(got, expected), f"R={r_tok} bypass mismatch")

    def test_skipped_graph_widths(self) -> None:
        fold = lgs.from_d066(syn.make_fold(5, "strong", n_train=24, n_test=12))
        cfg = syn.FitConfig(epochs=2)
        empty_i = torch.empty((2, 0), dtype=torch.int64)
        empty_t = torch.empty((0,), dtype=torch.int64)
        ftr = torch.tensor(fold.f_train[:6], dtype=torch.float32)
        v1 = dict(lgm.A3_V1_FACTORS)

        for g_tok in ("zero", "none"):
            for r_tok in lgm.A3_FACTORS["R"]:
                for d_tok in lgm.A3_FACTORS["D"]:
                    spec = lgm.cell_spec_from_factors({**v1, "E": "dir", "G": g_tok, "R": r_tok, "D": d_tok})
                    model, head, _ = lgm.build_cell(spec, fold, 5, cfg)
                    _set_nonzero_readout_probe(model.decoder)
                    out = model(fold.x_train[:6], empty_i, empty_t, head(ftr))
                    self.assertEqual(tuple(out.pred.shape), (6, 1), f"dir/{g_tok}/{r_tok}/{d_tok}")
                    self.assertTrue(torch.isfinite(out.pred).all())
                    out.pred.sum().backward()
                    with torch.no_grad():
                        lin = head(ftr)
                        bypass = model(fold.x_train[:6], empty_i, empty_t, lin, decoder_zero=True).pred
                        self.assertTrue(torch.equal(bypass, model.target_mean + lin[:, None]))

    def test_edge_endpoints_and_edge_attr_t1_encoding(self) -> None:
        fold = lgs.make_screened_fold(5, "strong", n_train=24, n_test=12)
        cfg = syn.FitConfig(epochs=2)
        ftr = torch.tensor(fold.f_train[:6], dtype=torch.float32)
        x = fold.x_train[:6]
        edge_index = torch.tensor([[1, 2], [0, 0]], dtype=torch.int64)
        edge_type = torch.tensor([0, 1], dtype=torch.int64)
        empty_i = torch.empty((2, 0), dtype=torch.int64)
        empty_t = torch.empty((0,), dtype=torch.int64)
        v1 = dict(lgm.A3_V1_FACTORS)

        # Endpoint 1: q = 0 (infinite |t|); Endpoint 2: all q = 1.
        q_zero = torch.tensor([0.0, 1e-12], dtype=torch.float64)
        q_ones = torch.tensor([1.0, 1.0], dtype=torch.float64)
        signs = torch.tensor([1.0, 1.0], dtype=torch.float64)

        ea_zero = lgm.build_edge_attr(q_zero, signs)
        self.assertEqual(float(ea_zero[0, 0]), 300.0)
        self.assertEqual(ea_zero.dtype, torch.float32)
        ea_ones = lgm.build_edge_attr(q_ones, signs)
        ew_zero, az_zero = lgm.build_edge_weights(q_zero, edge_index, x.shape[2])
        ew_ones, az_ones = lgm.build_edge_weights(q_ones, edge_index, x.shape[2])
        self.assertFalse(az_zero)
        self.assertTrue(az_ones)

        m_ea, h_ea, _ = lgm.build_cell(lgm.cell_spec_from_factors({**v1, "G": "t", "N": "x", "EA": "e1"}), fold, 5, cfg)
        m_ew, h_ew, _ = lgm.build_cell(lgm.cell_spec_from_factors({**v1, "G": "t", "N": "x", "EW": "u1"}), fold, 5, cfg)
        assert isinstance(m_ea, lgm.A3STGNN) and isinstance(m_ew, lgm.A3STGNN)
        m_ea.eval()
        m_ew.eval()
        with torch.no_grad():
            self.assertTrue(torch.isfinite(m_ea(x, edge_index, edge_type, h_ea(ftr), edge_attr=ea_zero).pred).all())
            self.assertTrue(torch.isfinite(m_ea(x, edge_index, edge_type, h_ea(ftr), edge_attr=ea_ones).pred).all())
            self.assertTrue(torch.isfinite(m_ew(x, edge_index, edge_type, h_ew(ftr), edge_weight=ew_zero).pred).all())
            # All-q=1 EW=u1 forward pass matches no-edge forward pass bit-for-bit.
            _set_nonzero_readout_probe(m_ew.decoder)
            p_all_q1 = m_ew(x, edge_index, edge_type, h_ew(ftr), edge_weight=ew_ones).pred
            p_no_edge = m_ew(x, empty_i, empty_t, h_ew(ftr), edge_weight=torch.empty(0)).pred
            self.assertTrue(torch.equal(p_all_q1, p_no_edge))

        # test_edge_attr_t1_encoding: competing edges q=0 vs q=1e-12 with non-zero edge_proj.
        layer = lgm.CrossRelationAttention(8, 8, num_relations=2, dropout=0.0, abstain=False, edge_dim=2)
        x_small = torch.randn(2, 3, 3, 8)
        with torch.no_grad():
            layer.attn_src.zero_()
            layer.attn_dst.zero_()
            assert layer.edge_proj is not None
            layer.edge_proj.weight.copy_(torch.tensor([[0.01, 0.0]]))
        _, attn_t1 = layer(x_small, edge_index, edge_type, edge_attr=ea_zero)
        ea_capped12 = torch.tensor([[12.0, 1.0], [12.0, 1.0]], dtype=torch.float32)
        _, attn_cap12 = layer(x_small, edge_index, edge_type, edge_attr=ea_capped12)
        expected_w = torch.softmax(torch.tensor([3.0, 0.12]), dim=0)
        torch.testing.assert_close(attn_t1[0, 0], expected_w, atol=1e-6, rtol=1e-6)
        self.assertFalse(torch.allclose(attn_t1, attn_cap12, atol=1e-2))

    def test_frozen_bytes(self) -> None:
        fold = lgs.from_d066(syn.make_fold(5, "strong", n_train=24, n_test=12))
        edges = lgs.edges_for(fold, "core")
        cfg = syn.FitConfig(epochs=2)
        ftr = torch.tensor(fold.f_train, dtype=torch.float32)
        ytr = torch.tensor(fold.y_train, dtype=torch.float32)[:, None]

        for an_tok, expect_unchanged in (("frz", True), ("rfz", True), ("jnt", False), ("rjt", False)):
            spec = lgm.cell_spec_from_factors({**lgm.A3_V1_FACTORS, "AN": an_tok})
            model, head, _ = lgm.build_cell(spec, fold, 5, cfg)
            before = {k: v.detach().cpu().numpy().tobytes() for k, v in head.state_dict().items()}
            opt = lgm.make_cell_optimizer(spec, model, head, cfg)
            training.fit_fixed_epochs(
                [model, head],
                lambda m=model, h=head: torch.nn.functional.mse_loss(
                    m(fold.x_train, edges.edge_index, edges.edge_type, h(ftr)).pred, ytr
                ),
                opt,
                epochs=cfg.epochs,
            )
            after = {k: v.detach().cpu().numpy().tobytes() for k, v in head.state_dict().items()}
            self.assertEqual(before == after, expect_unchanged, f"AN={an_tok}")

    def test_revin_presence_and_constant_window(self) -> None:
        fold = lgs.from_d066(syn.make_fold(5, "strong", n_train=24, n_test=12))
        cfg = syn.FitConfig(epochs=2)
        # Node 1 observed with constant value 7.0; node 2 unobserved (OBSERVED == 0 throughout).
        x = fold.x_train[:4].clone()
        x[:, :, 1, 0] = 7.0
        x[:, :, 1, 1] = 1.0
        x[:, :, 2, 0] = 3.0
        x[:, :, 2, 1] = 0.0
        edge_index = torch.tensor([[1, 2], [0, 0]], dtype=torch.int64)
        edge_type = torch.tensor([0, 0], dtype=torch.int64)
        ftr = torch.tensor(fold.f_train[:4], dtype=torch.float32)

        # Direct encoder with RN=r1 maps constant observed node 1 to 0, keeps node 1 live, and masks node 2 absent.
        for enc_tok in ("tcn", "dir"):
            spec = lgm.cell_spec_from_factors({**lgm.A3_V1_FACTORS, "E": enc_tok, "RN": "r1"})
            model, head, _ = lgm.build_cell(spec, fold, 5, cfg)
            model.eval()
            with torch.no_grad():
                out = model(x, edge_index, edge_type, head(ftr))
            self.assertTrue(torch.isfinite(out.pred).all())
            if enc_tok == "dir":
                self.assertTrue(torch.equal(out.h0[:, :, 1, :], torch.zeros_like(out.h0[:, :, 1, :])))
            # Node 1 (edge 0) stays present (weight 1.0); node 2 (edge 1) stays absent (weight 0.0).
            torch.testing.assert_close(out.attention[0][:, :, 0], torch.ones(4, x.shape[1]), atol=1e-6, rtol=1e-6)
            self.assertTrue(torch.equal(out.attention[0][:, :, 1], torch.zeros(4, x.shape[1])))


class Wave3SolReviewFixTests(unittest.TestCase):
    def setUp(self) -> None:
        syn.configure_cpu()

    def test_finding1_root_pairing_across_e_dir_and_d24_d32_aliases(self) -> None:
        v1 = dict(lgm.A3_V1_FACTORS)
        # Finding #1a: E=dir, G=true, AB=a1 on noise must match E=dir, G=none bitwise (I4).
        noise_scr = lgs.make_screened_fold(5, "noise", n_train=24, n_test=12)
        e_true = lgs.edges_for_a3(noise_scr, "true")
        e_none = lgs.edges_for_a3(noise_scr, "none")
        spec_dir_true_a1 = lgm.cell_spec_from_factors({**v1, "E": "dir", "G": "true", "AB": "a1"})
        spec_dir_none = lgm.cell_spec_from_factors({**v1, "E": "dir", "G": "none"})
        tr_a = _train_and_predict_trace(spec_dir_true_a1, noise_scr, e_true.edge_index, e_true.edge_type)
        tr_b = _train_and_predict_trace(spec_dir_none, noise_scr, e_none.edge_index, e_none.edge_type)
        self.assertEqual(tr_a[0], tr_b[0])
        self.assertEqual(tr_a[1], tr_b[1])
        self.assertTrue(torch.equal(tr_a[2], tr_b[2]))

        # Finding #1b: I8 at d24 and d32 across AB=a1 and H in {h2c, h2a, h2g} must match base G=none bitwise.
        k1 = lgs.from_d066(syn.make_fold(5, "strong", n_train=24, n_test=12))
        empty_i = torch.empty((2, 0), dtype=torch.int64)
        empty_t = torch.empty((0,), dtype=torch.int64)
        for d_tok in ("d24", "d32"):
            base_spec = lgm.cell_spec_from_factors({**v1, "G": "none", "D": d_tok}, canonicalize=False)
            base_tr = _train_and_predict_trace(base_spec, k1, empty_i, empty_t)
            for override in ({"AB": "a1"}, {"H": "h2c"}, {"H": "h2a"}, {"H": "h2g"}):
                spec = lgm.cell_spec_from_factors(
                    {**v1, "G": "none", "D": d_tok, **override}, canonicalize=False
                )
                tr = _train_and_predict_trace(spec, k1, empty_i, empty_t)
                self.assertEqual(base_tr[0], tr[0], f"I8 {d_tok} {override}: init digest mismatch")
                self.assertEqual(base_tr[1], tr[1], f"I8 {d_tok} {override}: epoch loss mismatch")
                self.assertTrue(torch.equal(base_tr[2], tr[2]), f"I8 {d_tok} {override}: pred mismatch")

    def test_finding2_fit_unit_config_and_cell_fit_keys_share_s0_base(self) -> None:
        v1 = dict(lgm.A3_V1_FACTORS)
        f_s0 = {**v1, "G": "c", "S": "s0"}
        f_xs = {**v1, "G": "c", "S": "xs"}
        f_xr = {**v1, "G": "c", "S": "xr"}

        # fit_unit_config normalises xs and xr to s0 so base full and inner fits share the s0 config.
        self.assertEqual(lgm.fit_unit_config(f_xs, "screened", "c"), lgm.fit_unit_config(f_s0, "screened", "c"))
        self.assertEqual(lgm.fit_unit_config(f_xr, "screened", "c"), lgm.fit_unit_config(f_s0, "screened", "c"))
        self.assertEqual(lgm.fit_unit_config(f_xs, "screened", "c")["S"], "s0")

        # cell_fit_keys: xs and xr require s0's exact full key and share identical inner keys with S=s0.
        keys_s0 = lgm.cell_fit_keys(f_s0, "screened", "strong")
        keys_xs = lgm.cell_fit_keys(f_xs, "screened", "strong")
        keys_xr = lgm.cell_fit_keys(f_xr, "screened", "strong")
        assert keys_s0 is not None and keys_xs is not None and keys_xr is not None
        own_s0, req_s0 = keys_s0
        own_xs, req_xs = keys_xs
        own_xr, req_xr = keys_xr
        self.assertEqual(req_s0, [])
        self.assertEqual(req_xs, own_s0)
        self.assertEqual(req_xr, own_s0)
        self.assertEqual(own_xs, own_xr)
        self.assertEqual(len(own_xs), 5)
        self.assertTrue(all(k[3] == "inner" and k[4] == own_s0[0][4] for k in own_xs))

        # Reading clipping bounds stay distinct on CellSpec (xs: 1.0, xr: 3.0).
        self.assertEqual(dict(lgm.cell_spec_from_factors(f_xs).options)["c_max"], 1.0)
        self.assertEqual(dict(lgm.cell_spec_from_factors(f_xr).options)["c_max"], 3.0)

    def test_finding4_live_t1_models_permute_last_hop_only_with_hand_computed_forecast(self) -> None:
        fold = lgs.make_screened_fold(5, "strong", n_train=24, n_test=8)
        cfg = syn.FitConfig(epochs=2)
        # Two competing in-edges in relation 0 into CPI (plus an edge into node 1 so hop-1 permutation would differ).
        edge_index = torch.tensor([[1, 2, 3], [0, 0, 1]], dtype=torch.int64)
        edge_type = torch.tensor([0, 0, 0], dtype=torch.int64)
        edge_q = torch.tensor([1e-4, 0.02, 0.01], dtype=torch.float64)
        edge_sign = torch.tensor([1.0, -1.0, 1.0], dtype=torch.float64)
        ea = lgm.build_edge_attr(edge_q, edge_sign)
        x_te = fold.x_test[:4]
        lin_te = torch.tensor(fold.f_test[:4], dtype=torch.float32)

        for cell_name in ("G00", "P11", "S-ea", "A0H", "S-direct"):
            spec = lgm.cell_spec(cell_name)
            model, head, _ = lgm.build_cell(spec, fold, 5, cfg)
            _set_nonzero_readout_probe(model.decoder)
            model.eval()
            head.eval()
            with torch.no_grad():
                lin = head(lin_te)
                if isinstance(model, lgm.EdgeAttrSTGNN):
                    base_out = model(x_te, edge_index, edge_type, lin, edge_attr=ea)
                    perm_out = model(x_te, edge_index, edge_type, lin, edge_attr=ea, permute_last_attention=True)
                else:
                    base_out = model(x_te, edge_index, edge_type, lin)
                    perm_out = model(x_te, edge_index, edge_type, lin, permute_last_attention=True)

                # Hop 1 must be strictly unchanged; hop 2 attention on edges 0 and 1 must be swapped.
                self.assertTrue(torch.equal(base_out.attention[0], perm_out.attention[0]), f"{cell_name}: hop 1 changed")
                self.assertTrue(torch.equal(base_out.embeddings[0], perm_out.embeddings[0]), f"{cell_name}: h1 changed")
                self.assertTrue(torch.equal(perm_out.attention[1][:, :, 0], base_out.attention[1][:, :, 1]), cell_name)
                self.assertTrue(torch.equal(perm_out.attention[1][:, :, 1], base_out.attention[1][:, :, 0]), cell_name)
                self.assertFalse(torch.equal(base_out.pred, perm_out.pred), f"{cell_name}: forecast unchanged")

                # Hand-compute the last-hop permuted forecast from base h1 and swapped layer-2 attention.
                h1 = base_out.embeddings[0]
                layer2 = cast(RelationalGraphAttention, model.rgat.layers[1])
                m0 = h1[:, :, 1] @ layer2.weight[0]
                m1 = h1[:, :, 2] @ layer2.weight[0]
                a0_base = base_out.attention[1][:, :, 0]
                a1_base = base_out.attention[1][:, :, 1]
                h2_expected = base_out.embeddings[1].clone()
                h2_expected[:, :, 0] = h2_expected[:, :, 0] + (a1_base - a0_base).unsqueeze(-1) * (m0 - m1)
                origin = base_out.h0.shape[1] - 1
                if cell_name == "A0H":
                    z_exp = torch.cat([base_out.h0[:, origin], h1[:, origin], h2_expected[:, origin]], dim=-1)
                else:
                    z_exp = torch.cat([base_out.h0[:, origin], h2_expected[:, origin]], dim=-1)
                g_exp = model.decoder(z_exp)
                pred_exp = model.target_mean + model.target_scale * g_exp[:, model.target_index]
                pred_exp = torch.cat([pred_exp[:, :1] + lin[:, None], pred_exp[:, 1:]], dim=1)
                torch.testing.assert_close(perm_out.pred, pred_exp, atol=1e-5, rtol=1e-5)

        # Opus MEDIUM #2 & LOW #4: with <= 1 live edge per group, v1 permuted path equals RGATStack bitwise,
        # and absent edges are never shifted into live slots.
        m_g00, h_g00, _ = lgm.build_cell(lgm.cell_spec("G00"), fold, 5, cfg)
        _set_nonzero_readout_probe(m_g00.decoder)
        m_g00.eval()
        h_g00.eval()
        e_single_i = torch.tensor([[1, 2], [0, 0]], dtype=torch.int64)
        e_single_t = torch.tensor([0, 1], dtype=torch.int64)  # 1 edge per relation -> no eligible pr group
        with torch.no_grad():
            lin = h_g00(lin_te)
            out_reg = m_g00(x_te, e_single_i, e_single_t, lin)
            out_perm = m_g00(x_te, e_single_i, e_single_t, lin, permute_last_attention=True)
            self.assertTrue(torch.equal(out_reg.pred, out_perm.pred))
            self.assertTrue(torch.equal(out_reg.attention[1], out_perm.attention[1]))

            # 2-edge same-group fixture where node 2 is absent on row 0: only 1 live edge on row 0 -> no shift.
            x_abs = x_te.clone()
            x_abs[0, :, 2, 1] = 0.0
            e_same_t = torch.tensor([0, 0], dtype=torch.int64)
            out_abs_base = m_g00(x_abs, e_single_i, e_same_t, lin)
            out_abs_perm = m_g00(x_abs, e_single_i, e_same_t, lin, permute_last_attention=True)
            self.assertTrue(torch.equal(out_abs_base.attention[1][0], out_abs_perm.attention[1][0]))
            self.assertTrue(torch.equal(out_abs_perm.attention[1][0, :, 1], torch.zeros(x_abs.shape[1])))
            # On row 1 (both live), weights swap.
            self.assertTrue(torch.equal(out_abs_perm.attention[1][1, :, 0], out_abs_base.attention[1][1, :, 1]))


if __name__ == "__main__":
    unittest.main()
