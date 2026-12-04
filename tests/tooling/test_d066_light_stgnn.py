"""Contract tests for the light ST-GNN diagnostic variants."""
from __future__ import annotations

import csv
import hashlib
import inspect
import json
import sys
import unittest
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT / "scripts" / "diagnostics"))

import numpy as np
import torch
from torch import nn

import d066_light_synthetic  # noqa: E402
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
VER_DIR = PROJECT / "verification" / "d066-leakdown"
MANIFEST = VER_DIR / "paired-manifest.json"
PINNED_NOISE_SEED0 = "4dc9982eede9f6680ced950e48f2e51a5695ca44a9e458b2e8839082001d6712"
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
        head_ids = {id(p) for p in head.parameters()}
        bias_ids = {id(p) for name, p in [*model.named_parameters(), *head.named_parameters()] if name.endswith("bias")}
        head_lr = training.LEARNING_RATE * training.LINEAR_HEAD_LR_RATIO
        for wd in (0.1, 1.0, 3.0, 10.0):
            opt = training.make_optimizer(
                model, linear_heads=[head], lr=training.LEARNING_RATE, weight_decay=wd
            )
            seen: set[int] = set()
            for group in opt.param_groups:
                for parameter in group["params"]:
                    seen.add(id(parameter))
                    if id(parameter) in head_ids:
                        self.assertEqual(group["lr"], head_lr)
                        expected_wd = 0.0 if id(parameter) in bias_ids else training.LINEAR_HEAD_WEIGHT_DECAY
                    else:
                        self.assertEqual(group["lr"], training.LEARNING_RATE)
                        expected_wd = 0.0 if id(parameter) in bias_ids else wd
                    self.assertEqual(group["weight_decay"], expected_wd)
            self.assertEqual(seen, {id(p) for p in list(model.parameters()) + list(head.parameters())})

    def test_06_fold_fingerprint_parity(self) -> None:
        payload = json.loads(MANIFEST.read_text(encoding="utf-8"))
        expected = payload["fold_fingerprints"]["noise_seed0"]["combined"]
        self.assertEqual(expected, PINNED_NOISE_SEED0)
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
            spec = VARIANTS[key]
            model = build_light_stgnn(scale, variant=key)
            self.assertIsInstance(model, nn.Module)
            if isinstance(model.encoder, CausalTCN):
                self.assertEqual(model.encoder.horizon, HORIZON)
            else:
                self.assertEqual(model.encoder.lags, spec.lags)
                self.assertEqual(model.encoder.identity, spec.identity_encoder)

    def test_13_lag_zero_matches_the_default_fold(self) -> None:
        base = d066_synthetic.make_fold(0, "noise")
        same = d066_light_synthetic.make_fold(0, "noise", lag=0)
        self.assertEqual(
            d066_synthetic.fold_fingerprint(base)["combined"],
            d066_synthetic.fold_fingerprint(same)["combined"],
        )

    def test_14_positive_lag_shifts_the_outcome_only(self) -> None:
        base = d066_synthetic.make_fold(1, "signal")
        lagged = d066_light_synthetic.make_fold(1, "signal", lag=2)
        self.assertTrue(torch.equal(base.x_train, lagged.x_train))
        self.assertTrue(torch.equal(base.x_test, lagged.x_test))
        self.assertFalse(np.array_equal(base.y_test, lagged.y_test))
        for split in ("train", "test"):
            np.testing.assert_allclose(
                getattr(lagged, f"y_{split}") - getattr(base, f"y_{split}"),
                d066_synthetic.COEF["signal"] * (
                    getattr(lagged, f"nbr_{split}") - getattr(base, f"nbr_{split}")
                ),
                rtol=0,
                atol=1e-12,
            )
        self.assertTrue(
            np.allclose(lagged.nbr_test, lagged.x_test[:, -3, NBR, 0].numpy(), atol=1e-6)
        )
        self.assertTrue(np.allclose(base.nbr_test, base.x_test[:, -1, NBR, 0].numpy(), atol=1e-6))
        with self.assertRaises(ValueError):
            d066_light_synthetic.make_fold(0, "noise", lag=-1)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _load_light_rows() -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    with (VER_DIR / "light-results.csv").open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            share = row["recoverable_share"]
            rows.append(
                {
                    "variant": row["variant"],
                    "wd": float(row["wd"]),
                    "kind": row["kind"],
                    "seed": int(row["seed"]),
                    "ratio_vs_ols": float(row["ratio_vs_ols"]),
                    "recoverable_share": None if share == "" else float(share),
                    "mse_model": float(row["mse_model"]),
                    "mse_ols_start": float(row["mse_ols_start"]),
                    "mse_oracle": float(row["mse_oracle"]),
                    "fold_combined_sha256": row["fold_combined_sha256"],
                }
            )
    return rows


class LightPublishedTests(unittest.TestCase):
    def test_csv_hashes_and_row_count_match_the_run_manifest(self) -> None:
        manifest = json.loads((VER_DIR / "light-manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(_sha256(VER_DIR / "light-results.csv"), manifest["light-results.csv"])
        self.assertEqual(_sha256(VER_DIR / "light-mse.csv"), manifest["light-mse.csv"])
        self.assertEqual(manifest["n_fits"], 420)
        self.assertEqual(manifest["script_sha256"], "9dd9e499037bd69f94482af219926f7507e42480b06a394bd99840a62203d8ed")
        self.assertEqual(
            manifest["light_stgnn_sha256"], "b9c83f48186c93e2c72f743fbf7c58206a9f1d6f835914308d8aa004d868604f"
        )
        script = (PROJECT / "scripts" / "diagnostics" / "d066_light_synthetic.py").read_bytes().replace(b"\r\n", b"\n")
        model = (PROJECT / "scripts" / "diagnostics" / "d066_light_stgnn.py").read_bytes().replace(b"\r\n", b"\n")
        self.assertNotEqual(hashlib.sha256(script).hexdigest(), manifest["script_sha256"])
        self.assertNotEqual(hashlib.sha256(model).hexdigest(), manifest["light_stgnn_sha256"])

    def test_cell_means_recompute_from_results(self) -> None:
        rows = _load_light_rows()
        self.assertEqual(len(rows), 420)
        self.assertEqual(len({(r["variant"], r["wd"], r["kind"], r["seed"]) for r in rows}), 420)
        noise = [r for r in rows if r["kind"] == "noise"]
        self.assertEqual(len(noise), 140)
        self.assertTrue(all(r["recoverable_share"] is None for r in noise))
        screen = next(
            r for r in noise if r["variant"] == "L0_raw_rgat1" and r["wd"] == 0.1 and r["seed"] == 0
        )
        self.assertEqual(
            screen["fold_combined_sha256"],
            "4bb4efdf915c141ca147e352c60bb28f8226f6399df540bb8ba0deb617f555c9",
        )
        grouped: dict[tuple[str, float, str], list[dict[str, object]]] = {}
        for row in rows:
            grouped.setdefault((str(row["variant"]), float(row["wd"]), str(row["kind"])), []).append(row)
        with (VER_DIR / "light-mse.csv").open(encoding="utf-8", newline="") as handle:
            mse_rows = list(csv.DictReader(handle))
        self.assertEqual(len(mse_rows), 84)
        by_key = {(r["variant"], float(r["wd"]), r["kind"]): r for r in mse_rows}
        self.assertEqual(set(by_key), set(grouped))
        for key, group in grouped.items():
            published = by_key[key]
            for column, source in (
                ("mse_model_mean", "mse_model"),
                ("mse_ols_start_mean", "mse_ols_start"),
                ("mse_oracle_mean", "mse_oracle"),
                ("ratio_vs_ols_mean", "ratio_vs_ols"),
            ):
                got = sum(float(row[source]) for row in group) / len(group)
                self.assertAlmostEqual(got, float(published[column]), places=8, msg=f"{key} {column}")
            shares = [row["recoverable_share"] for row in group if row["recoverable_share"] is not None]
            if shares:
                got = sum(float(share) for share in shares) / len(shares)
                self.assertAlmostEqual(got, float(published["recoverable_share_mean"]), places=8, msg=str(key))
            else:
                self.assertEqual(published["recoverable_share_mean"], "")

    def test_paired_contrasts_use_within_seed_differences(self) -> None:
        rows = _load_light_rows()
        strong = d066_light_synthetic.paired_metric_deltas(
            rows, ("L1_mlp", 0.1), ("L1_lin3_rgat1", 0.1), "strong"
        )
        noise = d066_light_synthetic.paired_metric_deltas(
            rows, ("L1_mlp", 0.1), ("L1_lin3_rgat1", 0.1), "noise"
        )
        depth = d066_light_synthetic.paired_metric_deltas(
            rows, ("L2_lin3_rgat2", 0.1), ("L1_lin3_rgat1", 0.1), "strong"
        )
        self.assertEqual(sum(diff < 0 for diff in strong), 5)
        self.assertEqual(sum(diff < 0 for diff in noise), 4)
        self.assertEqual(sum(diff > 0 for diff in depth), 5)
        self.assertAlmostEqual(sum(strong) / len(strong), -0.0799, places=4)
        self.assertAlmostEqual(sum(noise) / len(noise), -0.0253, places=4)
        self.assertAlmostEqual(sum(depth) / len(depth), 0.0552, places=4)


if __name__ == "__main__":
    unittest.main()
