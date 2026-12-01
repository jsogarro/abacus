"""Contract tests for the light ST-GNN diagnostic variants."""
from __future__ import annotations

import inspect
import json
import sys
import unittest
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT / "scripts" / "diagnostics"))

import torch
from torch import nn

import d066_synthetic  # noqa: E402
from abacus_core.model import training  # noqa: E402
from abacus_core.model.decoder import MLPDecoder  # noqa: E402
from abacus_core.model.loss import fit_target_scale  # noqa: E402
from abacus_core.model.rgat import RGATStack  # noqa: E402
from abacus_core.model.tcn import CausalTCN, HIDDEN_WIDTH  # noqa: E402
from d066_light_stgnn import (  # noqa: E402
    VARIANTS,
    LinearDecoder,
    build_light_stgnn,
    param_count,
)

B, T, N, FEATURES = d066_synthetic.B, d066_synthetic.T, d066_synthetic.N, d066_synthetic.FEATURES
CPI, NBR, HORIZON = d066_synthetic.CPI, d066_synthetic.NBR, d066_synthetic.HORIZON
MANIFEST = PROJECT / "verification" / "d066-leakdown" / "paired-manifest.json"
FORBIDDEN_FACTORY_ARGS = {"hidden", "lags", "rgat_layers", "zero_graph", "dropout", "decoder_zero"}


def _edges() -> tuple[torch.Tensor, torch.Tensor]:
    return torch.tensor([[NBR], [CPI]]), torch.zeros(1, dtype=torch.int64)


def _scale(y: torch.Tensor):
    return fit_target_scale(y, list(range(len(y))))


def _fold_scale_head(seed: int = 0, kind: str = "noise"):
    fold = d066_synthetic.make_fold(seed, kind)
    y = torch.tensor(fold.y_train, dtype=torch.float32)
    return fold, _scale(y), d066_synthetic.build_head(fold)


class LightStgnnTests(unittest.TestCase):
    def test_01_epoch0_ols_parity(self) -> None:
        fold, scale, head = _fold_scale_head()
        model = build_light_stgnn(scale, variant="L1_lin3_rgat1")
        edge_index, edge_type = _edges()
        fte = torch.tensor(fold.f_test, dtype=torch.float32)
        model.eval()
        head.eval()
        with torch.no_grad():
            out = model(fold.x_test, edge_index, edge_type, head(fte))
            ols = float(scale.mean[0]) + head(fte)
        self.assertTrue(torch.equal(out.g, torch.zeros_like(out.g)))
        self.assertTrue(torch.allclose(out.pred[:, 0], ols, atol=1e-6))

    def test_02_causality(self) -> None:
        fold, scale, _ = _fold_scale_head()
        model = build_light_stgnn(scale, variant="L1_lin3_rgat1")
        x = fold.x_train[:4].clone()
        perturbed = x.clone()
        perturbed[:, -1] = perturbed[:, -1] + 10.0
        model.eval()
        with torch.no_grad():
            h0 = model.encoder(x)
            h0_p = model.encoder(perturbed)
        self.assertTrue(torch.allclose(h0[:, :-1], h0_p[:, :-1], atol=1e-6))
        self.assertFalse(torch.allclose(h0[:, -1], h0_p[:, -1], atol=1e-6))

    def test_03_shape_and_model_output_contract(self) -> None:
        fold, scale, head = _fold_scale_head()
        edge_index, edge_type = _edges()
        ftr = torch.tensor(fold.f_train, dtype=torch.float32)
        for key, spec in VARIANTS.items():
            model = build_light_stgnn(scale, variant=key)
            model.eval()
            with torch.no_grad():
                out = model(fold.x_train, edge_index, edge_type, head(ftr))
            batch = fold.x_train.shape[0]
            self.assertEqual(tuple(out.pred.shape), (batch, 1), msg=key)
            self.assertEqual(tuple(out.g.shape), (batch, N), msg=key)
            self.assertEqual(tuple(out.h0.shape), (batch, T, N, spec.hidden), msg=key)
            self.assertTrue(torch.isfinite(out.pred).all(), msg=key)
            self.assertTrue(torch.isfinite(out.g).all(), msg=key)
            self.assertTrue(torch.isfinite(out.h0).all(), msg=key)
            if spec.zero_graph:
                self.assertEqual(out.attention, ())
                self.assertEqual(out.embeddings, ())
            else:
                self.assertEqual(len(out.attention), spec.rgat_layers, msg=key)
                self.assertEqual(len(out.embeddings), spec.rgat_layers, msg=key)
                for attn in out.attention:
                    self.assertEqual(tuple(attn.shape[:3]), (batch, T, edge_index.shape[1]), msg=key)

    def test_04_arm5_zero_graph(self) -> None:
        fold, scale, head = _fold_scale_head()
        model = build_light_stgnn(scale, variant="L1_nograph")
        self.assertTrue(model.zero_graph)
        edge_index, edge_type = _edges()
        ftr = torch.tensor(fold.f_train, dtype=torch.float32)
        model.eval()
        with torch.no_grad():
            out = model(fold.x_train, edge_index, edge_type, head(ftr))
        self.assertEqual(out.attention, ())
        self.assertEqual(out.embeddings, ())
        self.assertTrue(torch.isfinite(out.pred).all())

    def test_05_optimizer_group_contract(self) -> None:
        fold, scale, head = _fold_scale_head()
        model = build_light_stgnn(scale, variant="L1_lin3_rgat1")
        bias_ids = {id(p) for name, p in [*model.named_parameters(), *head.named_parameters()] if name.endswith("bias")}
        for wd in (0.1, 1.0, 3.0, 10.0):
            opt = training.make_optimizer(model, linear_heads=[head], lr=3e-3, weight_decay=wd)
            grouped = {id(p): group["weight_decay"] for group in opt.param_groups for p in group["params"]}
            for parameter in list(model.parameters()) + list(head.parameters()):
                self.assertIn(id(parameter), grouped)
            for parameter in bias_ids:
                self.assertEqual(grouped[parameter], 0.0)

    def test_06_fold_fingerprint_parity(self) -> None:
        if not MANIFEST.is_file():
            self.skipTest("paired-manifest.json is absent; fingerprint parity not checked")
        payload = json.loads(MANIFEST.read_text(encoding="utf-8"))
        if "fold_combined_sha256" not in payload:
            self.skipTest("paired-manifest.json has no fold_combined_sha256; fingerprint parity not checked")
        expected = payload["fold_combined_sha256"]
        got = d066_synthetic.fold_fingerprint(d066_synthetic.make_fold(0, "noise"))["combined"]
        self.assertEqual(got, expected)

    def test_07_epoch0_ols_every_variant(self) -> None:
        fold, scale, head = _fold_scale_head()
        edge_index, edge_type = _edges()
        fte = torch.tensor(fold.f_test, dtype=torch.float32)
        head.eval()
        with torch.no_grad():
            ols = float(scale.mean[0]) + head(fte)
        for key in VARIANTS:
            model = build_light_stgnn(scale, variant=key)
            model.eval()
            with torch.no_grad():
                out = model(fold.x_test, edge_index, edge_type, head(fte))
            self.assertTrue(torch.equal(out.g, torch.zeros_like(out.g)), msg=key)
            self.assertTrue(torch.allclose(out.pred[:, 0], ols, atol=1e-6), msg=key)

    def test_08_l1_mlp_uses_production_decoder(self) -> None:
        _, scale, _ = _fold_scale_head()
        model = build_light_stgnn(scale, variant="L1_mlp")
        self.assertIsInstance(model.decoder, MLPDecoder)
        self.assertEqual(model.decoder.width, 2 * 8)

    def test_09_l1_nograph_is_arm5_not_head_screen(self) -> None:
        fold, scale, head = _fold_scale_head()
        nograph = build_light_stgnn(scale, variant="L1_nograph")
        baseline = build_light_stgnn(scale, variant="L1_lin3_rgat1")
        self.assertEqual(type(nograph.encoder), type(baseline.encoder))
        self.assertEqual(type(nograph.decoder), type(baseline.decoder))
        self.assertIsInstance(nograph.decoder, LinearDecoder)
        self.assertTrue(nograph.zero_graph)
        self.assertFalse(baseline.zero_graph)
        with torch.no_grad():
            n = nograph.decoder.out.weight.numel()
            nograph.decoder.out.weight.copy_(
                torch.arange(1, n + 1, dtype=nograph.decoder.out.weight.dtype).reshape_as(
                    nograph.decoder.out.weight
                )
                * 0.01
            )
            nograph.decoder.out.bias.fill_(0.25)
        edge_index, edge_type = _edges()
        ftr = torch.tensor(fold.f_train, dtype=torch.float32)
        nograph.eval()
        with torch.no_grad():
            out = nograph(fold.x_train, edge_index, edge_type, head(ftr))
            independent = LinearDecoder(VARIANTS["L1_nograph"].hidden)
            independent.out.weight.copy_(nograph.decoder.out.weight)
            independent.out.bias.copy_(nograph.decoder.out.bias)
            expected = independent(torch.cat([out.h0[:, -1], torch.zeros_like(out.h0[:, -1])], dim=-1))
        self.assertEqual(out.attention, ())
        self.assertEqual(out.embeddings, ())
        self.assertTrue(torch.isfinite(out.pred).all())
        self.assertTrue(torch.allclose(out.g, expected, atol=1e-6))
        self.assertFalse(torch.allclose(out.g, torch.zeros_like(out.g)))

    def test_10_factory_signature_is_scale_and_variant(self) -> None:
        sig = inspect.signature(build_light_stgnn)
        self.assertEqual(list(sig.parameters), ["scale", "variant"])
        self.assertIs(sig.parameters["variant"].kind, inspect.Parameter.KEYWORD_ONLY)
        self.assertTrue(FORBIDDEN_FACTORY_ARGS.isdisjoint(sig.parameters))

    def test_11_v1_and_v1_h8_composition(self) -> None:
        _, scale, _ = _fold_scale_head()
        v1 = build_light_stgnn(scale, variant="V1")
        v1h8 = build_light_stgnn(scale, variant="V1_H8")
        light = build_light_stgnn(scale, variant="L1_lin3_rgat1")
        for model in (v1, v1h8):
            self.assertIsInstance(model.encoder, CausalTCN)
            self.assertIsInstance(model.rgat, RGATStack)
            self.assertEqual(len(model.rgat.layers), 2)
            self.assertIsInstance(model.decoder, MLPDecoder)
        self.assertEqual(HIDDEN_WIDTH, 16)
        self.assertEqual(v1.encoder.layers[-1].conv.out_channels, 16)
        self.assertEqual(v1.rgat.layers[0].root.in_features, 16)
        self.assertEqual(v1.decoder.width, 32)
        self.assertEqual(v1h8.encoder.layers[-1].conv.out_channels, 8)
        self.assertEqual(v1h8.rgat.layers[0].root.in_features, 8)
        self.assertEqual(v1h8.decoder.width, 16)
        self.assertGreater(param_count(v1), param_count(v1h8))
        self.assertGreater(param_count(v1h8), param_count(light))

    def test_12_variants_cover_seven_keys(self) -> None:
        expected = {
            "L0_raw_rgat1",
            "L1_lin3_rgat1",
            "L2_lin3_rgat2",
            "L1_mlp",
            "L1_nograph",
            "V1",
            "V1_H8",
        }
        self.assertEqual(set(VARIANTS), expected)
        _, scale, _ = _fold_scale_head()
        for key in expected:
            model = build_light_stgnn(scale, variant=key)
            self.assertIsInstance(model, nn.Module)
            self.assertEqual(model.encoder.horizon if isinstance(model.encoder, CausalTCN) else HORIZON, HORIZON)


if __name__ == "__main__":
    unittest.main()
