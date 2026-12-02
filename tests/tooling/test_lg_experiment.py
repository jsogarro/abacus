"""Unit tests for Wave 2 light-graph experiment runner: T7 fit_cell."""
from __future__ import annotations

import copy
import csv
from dataclasses import FrozenInstanceError, asdict, is_dataclass, replace
import gc
import hashlib
import io
import json
import math
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from unittest import mock
import weakref

import numpy as np
import torch

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT / "src"))
sys.path.insert(0, str(PROJECT / "scripts" / "diagnostics"))

from abacus_core.model.decoder import MLPDecoder  # noqa: E402
import d066_synthetic as syn  # noqa: E402
import lg_experiment as lge  # noqa: E402
import lg_models as lgm  # noqa: E402
import lg_registry as lgr  # noqa: E402
import lg_synthetic as lgs  # noqa: E402

_TINY_CFG = syn.FitConfig(epochs=2)
_B_TINY = 24
_N_TEST_TINY = 12


def _tiny_fold(generator: str, regime: str = "strong", seed: int = 5) -> lgs.GraphFold:
    if generator == "known1hop":
        d066_kind = "signal" if regime == "moderate" else regime
        return lgs.from_d066(syn.make_fold(seed, d066_kind, n_train=_B_TINY, n_test=_N_TEST_TINY))
    if generator == "twohop":
        return lgs.make_two_hop_fold(seed, regime, n_train=_B_TINY, n_test=_N_TEST_TINY)
    if generator == "screened":
        return lgs.make_screened_fold(seed, regime, n_train=_B_TINY, n_test=_N_TEST_TINY)
    if generator == "falseedge":
        return lgs.make_false_edge_fold(seed, regime, n_train=_B_TINY, n_test=_N_TEST_TINY)
    raise ValueError(f"unknown generator {generator!r}")


def _replace_test_arrays(fold: lgs.GraphFold, seed: int) -> lgs.GraphFold:
    rng = np.random.default_rng(seed)
    x_test = torch.tensor(rng.standard_normal(tuple(fold.x_test.shape)), dtype=torch.float32)
    x_test[:, :, :, 1] = 1.0
    f_test = rng.standard_normal(fold.f_test.shape)
    y_test = rng.standard_normal(fold.y_test.shape)
    oracle_test = rng.standard_normal(fold.oracle_test.shape)
    planted_test = rng.standard_normal(fold.planted_test.shape)
    return lgs._build_fold(lgs._FoldInputs(
        x_train=fold.x_train,
        x_test=x_test,
        f_train=fold.f_train,
        f_test=f_test,
        y_train=fold.y_train,
        y_test=y_test,
        oracle_train=fold.oracle_train,
        oracle_test=oracle_test,
        planted_test=planted_test,
        edge_index=fold.edge_index,
        edge_tier=fold.edge_tier,
        edge_is_true=fold.edge_is_true,
        edge_is_fallback=fold.edge_is_fallback,
        edge_q=fold.edge_q,
        edge_sign=fold.edge_sign,
        kind=fold.kind,
        generator=fold.generator,
    ))


def _core_only_fold(fold: lgs.GraphFold) -> lgs.GraphFold:
    """Keep only TIER_CORE edges so the candidate tier is empty."""
    mask = fold.edge_tier == lgs.TIER_CORE
    return lgs._build_fold(lgs._FoldInputs(
        x_train=fold.x_train,
        x_test=fold.x_test,
        f_train=fold.f_train,
        f_test=fold.f_test,
        y_train=fold.y_train,
        y_test=fold.y_test,
        oracle_train=fold.oracle_train,
        oracle_test=fold.oracle_test,
        planted_test=fold.planted_test,
        edge_index=fold.edge_index[:, mask].clone(),
        edge_tier=fold.edge_tier[mask].clone(),
        edge_is_true=fold.edge_is_true[mask].clone(),
        edge_is_fallback=fold.edge_is_fallback[mask].clone(),
        edge_q=None if fold.edge_q is None else fold.edge_q[mask].clone(),
        edge_sign=None if fold.edge_sign is None else fold.edge_sign[mask].clone(),
        kind=fold.kind,
        generator=fold.generator,
    ))


def _perturb_node_x_test(fold: lgs.GraphFold, node: int, delta: float = 50.0) -> lgs.GraphFold:
    x_test = fold.x_test.clone()
    x_test[:, :, node, 0] = x_test[:, :, node, 0] + delta
    return lgs._build_fold(lgs._FoldInputs(
        x_train=fold.x_train,
        x_test=x_test,
        f_train=fold.f_train,
        f_test=fold.f_test,
        y_train=fold.y_train,
        y_test=fold.y_test,
        oracle_train=fold.oracle_train,
        oracle_test=fold.oracle_test,
        planted_test=fold.planted_test,
        edge_index=fold.edge_index,
        edge_tier=fold.edge_tier,
        edge_is_true=fold.edge_is_true,
        edge_is_fallback=fold.edge_is_fallback,
        edge_q=fold.edge_q,
        edge_sign=fold.edge_sign,
        kind=fold.kind,
        generator=fold.generator,
    ))


def _set_readout_nonzero(model: torch.nn.Module, pc2_variant: str) -> None:
    dec = model.decoder
    with torch.no_grad():
        if pc2_variant == "gated_gamma":
            assert isinstance(dec, lgm.GatedLinearReadout)
            dec.out.weight.fill_(0.5)
            dec.out.bias.fill_(0.25)
            dec.gamma.fill_(0.75)
        elif pc2_variant == "dual_output":
            assert isinstance(dec, lgm.ResidualMLPReadout)
            dec.linear.out.weight.fill_(0.5)
            dec.linear.out.bias.fill_(0.25)
            dec.mlp.out.weight.fill_(0.5)
            dec.mlp.out.bias.fill_(0.25)
        else:
            dec.out.weight.fill_(0.5)  # type: ignore[union-attr]
            dec.out.bias.fill_(0.25)  # type: ignore[union-attr]


class FitCellTests(unittest.TestCase):
    def setUp(self) -> None:
        syn.configure_cpu()

    def test_cell_result_is_frozen_dataclass_and_invalid_inputs_raise(self) -> None:
        fold = _tiny_fold("known1hop", "strong", seed=5)
        res = lge.fit_cell(fold, 5, lgm.cell_spec("A00"), cfg=_TINY_CFG)
        self.assertTrue(is_dataclass(res))
        with self.assertRaises(FrozenInstanceError):
            res.status = "tampered"  # type: ignore[misc]
        with self.assertRaises(ValueError):
            lge.fit_cell(fold, 5, lgm.cell_spec("A00"), cfg=_TINY_CFG, rng="bogus")
        for non_net in ("A0M", "A0R", "A1M", "R1"):
            with self.subTest(cell=non_net), self.assertRaises(ValueError):
                lge.fit_cell(fold, 5, lgm.cell_spec(non_net), cfg=_TINY_CFG)

    def test_pc2a_and_pc2b_every_registered_cell_has_variant_and_passes(self) -> None:
        known_variants = set(lgm.VALID_PC2_VARIANTS) | {"frozen_head"}
        folds = {
            gen: _tiny_fold(gen, "strong", seed=5)
            for gen in ("known1hop", "twohop", "falseedge", "screened")
        }
        for spec in lgm.REGISTRY:
            self.assertIn(spec.pc2_variant, known_variants, spec.name)
            if not spec.has_network:
                continue
            fold = folds[spec.generators[0]]
            edges = lgs.edges_for(fold, spec.tiers)
            with self.subTest(cell=spec.name, check="PC2a"):
                model, head, _ = lgm.build_cell(spec, fold, 5, _TINY_CFG)
                _set_readout_nonzero(model, spec.pc2_variant)
                model.eval()
                head.eval()
                fte = torch.tensor(fold.f_test, dtype=torch.float32)
                with torch.no_grad():
                    lin = head(fte)
                    out_zero = lge._forward_model(
                        model, fold.x_test, edges, lin, decoder_zero=True
                    )
                    out_full = lge._forward_model(
                        model, fold.x_test, edges, lin, decoder_zero=False
                    )
                expected = model.target_mean[0] + lin
                self.assertTrue(torch.equal(out_zero.pred[:, 0], expected), spec.name)
                self.assertFalse(torch.equal(out_full.pred[:, 0], expected), spec.name)

            with self.subTest(cell=spec.name, check="PC2b"):
                res = lge.fit_cell(fold, 5, spec, cfg=_TINY_CFG, decoder_zero=True)
                self.assertEqual(res.status, "ok", spec.name)
                assert res.pred_raw is not None and res.pred_head is not None
                np.testing.assert_array_equal(res.pred_raw, res.pred_head)
                if spec.name == "S-anchor" or spec.pc2_variant == "frozen_head":
                    np.testing.assert_array_equal(res.pred_raw, res.pred_ols_start)
                else:
                    self.assertFalse(
                        np.array_equal(res.pred_raw, res.pred_ols_start),
                        f"{spec.name} head did not move during decoder_zero=True training",
                    )

    def test_identity_pairs_g20_a00_and_empty_candidate_tier(self) -> None:
        twohop = _tiny_fold("twohop", "strong", seed=5)
        a00 = lge.fit_cell(twohop, 5, lgm.cell_spec("A00"), cfg=_TINY_CFG)
        g20 = lge.fit_cell(twohop, 5, lgm.cell_spec("G20"), cfg=_TINY_CFG)
        self.assertEqual(a00.init_sha, g20.init_sha)
        self.assertEqual(a00.trained_sha, g20.trained_sha)
        assert a00.pred_raw is not None and g20.pred_raw is not None
        np.testing.assert_array_equal(a00.pred_raw, g20.pred_raw)

        core_only = _core_only_fold(_tiny_fold("screened", "strong", seed=5))
        g00 = lge.fit_cell(core_only, 5, lgm.cell_spec("G00"), cfg=_TINY_CFG)
        g10 = lge.fit_cell(core_only, 5, lgm.cell_spec("G10"), cfg=_TINY_CFG)
        self.assertEqual(g00.init_sha, g10.init_sha)
        self.assertEqual(g00.trained_sha, g10.trained_sha)
        assert g00.pred_raw is not None and g10.pred_raw is not None
        np.testing.assert_array_equal(g00.pred_raw, g10.pred_raw)

        g01 = lge.fit_cell(core_only, 5, lgm.cell_spec("G01"), cfg=_TINY_CFG)
        g11 = lge.fit_cell(core_only, 5, lgm.cell_spec("G11"), cfg=_TINY_CFG)
        self.assertEqual(g01.init_sha, g11.init_sha)
        self.assertEqual(g01.trained_sha, g11.trained_sha)
        assert g01.pred_raw is not None and g11.pred_raw is not None
        np.testing.assert_array_equal(g01.pred_raw, g11.pred_raw)

    def test_p11_on_known1hop_and_falseedge_equals_core_and_differs_from_a11(self) -> None:
        p11_spec = lgm.cell_spec("P11")
        p11_core_spec = replace(p11_spec, tiers="core")
        a11_spec = lgm.cell_spec("A11")
        for gen in ("known1hop", "falseedge"):
            fold = _tiny_fold(gen, "strong", seed=5)
            p11 = lge.fit_cell(fold, 5, p11_spec, cfg=_TINY_CFG)
            p11_core = lge.fit_cell(fold, 5, p11_core_spec, cfg=_TINY_CFG)
            a11 = lge.fit_cell(fold, 5, a11_spec, cfg=_TINY_CFG)
            assert p11.pred_raw is not None and p11_core.pred_raw is not None and a11.pred_raw is not None
            np.testing.assert_array_equal(p11.pred_raw, p11_core.pred_raw)
            self.assertEqual(p11.trained_sha, p11_core.trained_sha)
            self.assertFalse(np.array_equal(p11.pred_raw, a11.pred_raw), gen)

    def test_production_addition_order_replays_pred_raw_bit_for_bit_and_intermediates(self) -> None:
        fold = _tiny_fold("known1hop", "strong", seed=5)
        for name in ("A00", "A0H", "A11", "A11g", "P11", "S-mlp"):
            spec = lgm.cell_spec(name)
            res = lge.fit_cell(fold, 5, spec, cfg=_TINY_CFG)
            self.assertEqual(res.status, "ok", name)
            assert res.pred_raw is not None and res.g_test is not None and res.linear_terms is not None
            assert res.pred_head is not None and res.target_mean is not None and res.target_scale is not None
            assert res.g_train is not None and res.pred_calibrated is not None
            self.assertEqual(res.pred_raw.dtype, np.float32)
            self.assertEqual(res.g_test.dtype, np.float32)
            self.assertEqual(res.linear_terms.dtype, np.float32)
            self.assertEqual(res.pred_head.dtype, np.float32)

            mean_f32 = np.float32(res.target_mean)
            scale_f32 = np.float32(res.target_scale)
            replayed = (mean_f32 + scale_f32 * res.g_test) + res.linear_terms
            np.testing.assert_array_equal(replayed, res.pred_raw)
            np.testing.assert_array_equal(mean_f32 + res.linear_terms, res.pred_head)

            if spec.readout == "mlp":
                assert res.decoder_hidden_train is not None and res.decoder_hidden_test is not None
                self.assertEqual(res.decoder_hidden_train.shape, (_B_TINY, spec.hidden))
                self.assertEqual(res.decoder_hidden_test.shape, (_N_TEST_TINY, spec.hidden))
            else:
                self.assertIsNone(res.decoder_hidden_train)
                self.assertIsNone(res.decoder_hidden_test)

            if name == "A11g":
                self.assertIsNotNone(res.diag_gamma)
            else:
                self.assertIsNone(res.diag_gamma)

    def test_order_invariance_across_cells(self) -> None:
        fold = _tiny_fold("twohop", "strong", seed=5)
        specs = tuple(lgm.cell_spec(n) for n in ("A00", "A0S", "A11", "P11", "G11"))
        fwd = {s.name: lge.fit_cell(fold, 5, s, cfg=_TINY_CFG) for s in specs}
        rev = {s.name: lge.fit_cell(fold, 5, s, cfg=_TINY_CFG) for s in reversed(specs)}
        for name, fwd_res in fwd.items():
            rev_res = rev[name]
            self.assertEqual(fwd_res.init_sha, rev_res.init_sha, name)
            self.assertEqual(fwd_res.trained_sha, rev_res.trained_sha, name)
            assert fwd_res.pred_raw is not None and rev_res.pred_raw is not None
            np.testing.assert_array_equal(fwd_res.pred_raw, rev_res.pred_raw)

    def test_guard_1_replacing_held_out_arrays_leaves_trained_state_and_calibration_equal(self) -> None:
        fold = _tiny_fold("known1hop", "strong", seed=5)
        fold_alt = _replace_test_arrays(fold, seed=999)
        res1 = lge.fit_cell(fold, 5, lgm.cell_spec("A00"), cfg=_TINY_CFG)
        res2 = lge.fit_cell(fold_alt, 5, lgm.cell_spec("A00"), cfg=_TINY_CFG)
        self.assertEqual(res1.init_sha, res2.init_sha)
        self.assertEqual(res1.trained_sha, res2.trained_sha)
        self.assertEqual(res1.target_mean, res2.target_mean)
        self.assertEqual(res1.target_scale, res2.target_scale)
        self.assertEqual(res1.diag_cal_alpha, res2.diag_cal_alpha)
        self.assertEqual(res1.diag_cal_slope, res2.diag_cal_slope)
        self.assertEqual(res1.diag_cal_intercept, res2.diag_cal_intercept)

        # Confirm trained_sha covers buffers (target_mean/target_scale), not just parameters.
        model, head, _ = lgm.build_cell(lgm.cell_spec("A00"), fold, 5, _TINY_CFG)
        sha_before = lge.state_sha256_with_buffers(model, head)
        with torch.no_grad():
            model.target_mean.add_(1.0)
        sha_after = lge.state_sha256_with_buffers(model, head)
        self.assertNotEqual(sha_before, sha_after)

    def test_nonfinite_loss_returns_failed_row_and_next_cell_still_runs(self) -> None:
        fold = _tiny_fold("known1hop", "strong", seed=5)
        call_count = 0
        orig_loss = lge.supervised_loss

        def _failing_loss(*args: object, **kwargs: object) -> torch.Tensor:
            nonlocal call_count
            call_count += 1
            if call_count == 2:
                return torch.tensor(float("nan"), requires_grad=True)
            return orig_loss(*args, **kwargs)  # type: ignore[arg-type]

        with mock.patch.object(lge, "supervised_loss", side_effect=_failing_loss):
            failed = lge.fit_cell(fold, 5, lgm.cell_spec("A00"), cfg=_TINY_CFG)

        self.assertEqual(failed.status, "failed_nonfinite")
        self.assertEqual(failed.error_type, "FloatingPointError")
        self.assertEqual(failed.epoch_failed, 2)
        self.assertEqual(failed.fold_sha256, fold.fold_sha256)
        self.assertEqual(failed.y_test_sha256, fold.y_test_sha256)
        self.assertEqual(len(failed.init_sha), 64)
        self.assertIsNone(failed.trained_sha)
        self.assertIsNone(failed.pred_raw)
        self.assertIsNone(failed.pred_calibrated)
        self.assertIsNone(failed.mse_raw)
        self.assertIsNone(failed.mse_calibrated)
        self.assertIsNone(failed.mse_ols_start)
        self.assertIsNone(failed.mse_oracle)
        self.assertIsNone(failed.ratio)
        self.assertIsNone(failed.share)
        self.assertIsNone(failed.g_train)
        self.assertIsNone(failed.g_test)
        self.assertIsNone(failed.linear_terms)
        np.testing.assert_array_equal(failed.y_test, fold.y_test)
        self.assertEqual(failed.pred_ols_start.shape, fold.y_test.shape)
        self.assertEqual(failed.pred_oracle.shape, fold.y_test.shape)

        ok = lge.fit_cell(fold, 5, lgm.cell_spec("A11"), cfg=_TINY_CFG)
        self.assertEqual(ok.status, "ok")
        self.assertIsNotNone(ok.pred_raw)

    def test_structural_path_perturbation_and_cut_isolation(self) -> None:
        # 1-hop: disconnected node perturbation is bit-identical; live neighbour changes CPI forecast.
        kh = _tiny_fold("known1hop", "strong", seed=5)
        kh_disconn = _perturb_node_x_test(kh, node=20)
        kh_live = _perturb_node_x_test(kh, node=syn.NBR)

        base = lge.fit_cell(kh, 5, lgm.cell_spec("A11"), cfg=_TINY_CFG)
        disconn = lge.fit_cell(kh_disconn, 5, lgm.cell_spec("A11"), cfg=_TINY_CFG)
        live = lge.fit_cell(kh_live, 5, lgm.cell_spec("A11"), cfg=_TINY_CFG)
        assert base.pred_raw is not None and disconn.pred_raw is not None and live.pred_raw is not None
        self.assertEqual(base.trained_sha, disconn.trained_sha)
        np.testing.assert_array_equal(base.pred_raw, disconn.pred_raw)
        self.assertFalse(np.array_equal(base.pred_raw, live.pred_raw))

        # 2-hop: perturbing G1 (node 4) changes CPI forecast on full graph, bit-identical once (4, 1) cut.
        th = _tiny_fold("twohop", "strong", seed=5)
        th_g1 = _perturb_node_x_test(th, node=4)
        th_full = lge.fit_cell(th, 5, lgm.cell_spec("A11"), cfg=_TINY_CFG)
        th_full_g1 = lge.fit_cell(th_g1, 5, lgm.cell_spec("A11"), cfg=_TINY_CFG)
        assert th_full.pred_raw is not None and th_full_g1.pred_raw is not None
        self.assertFalse(np.array_equal(th_full.pred_raw, th_full_g1.pred_raw))

        cut_g1 = frozenset({(4, 1)})
        th_cut = lge.fit_cell(th, 5, lgm.cell_spec("A11"), cfg=_TINY_CFG, cut=cut_g1)
        th_cut_g1 = lge.fit_cell(th_g1, 5, lgm.cell_spec("A11"), cfg=_TINY_CFG, cut=cut_g1)
        assert th_cut.pred_raw is not None and th_cut_g1.pred_raw is not None
        np.testing.assert_array_equal(th_cut.pred_raw, th_cut_g1.pred_raw)

    def test_reference_rng_mode_matches_d066_fit_arm_bit_for_bit(self) -> None:
        raw_fold = syn.make_fold(5, "strong", n_train=_B_TINY, n_test=_N_TEST_TINY)
        gfold = lgs.from_d066(raw_fold)
        arm = syn._fit_arm(raw_fold, 5, _TINY_CFG)
        res = lge.fit_cell(gfold, 5, lgm.cell_spec("A00"), cfg=_TINY_CFG, rng="reference")
        self.assertEqual(res.status, "ok")
        self.assertEqual(res.init_sha, arm.init_state_sha256)
        assert res.pred_raw is not None
        np.testing.assert_array_equal(res.pred_raw, arm.pred_arm)
        np.testing.assert_array_equal(res.pred_ols_start, arm.pred_ols_start)
        np.testing.assert_array_equal(res.pred_oracle, arm.pred_oracle)

    def test_a11g_gamma_in_no_decay_group_and_diagnostics(self) -> None:
        fold = _tiny_fold("falseedge", "strong", seed=5)
        spec = lgm.cell_spec("A11g")
        model, head, _ = lgm.build_cell(spec, fold, 5, _TINY_CFG)
        opt = lge.make_cell_optimizer(spec, model, head, _TINY_CFG)
        assert isinstance(model.decoder, lgm.GatedLinearReadout)
        gamma_groups = [
            grp for grp in opt.param_groups if any(p is model.decoder.gamma for p in grp["params"])
        ]
        self.assertEqual(len(gamma_groups), 1)
        self.assertEqual(gamma_groups[0]["weight_decay"], 0.0)

        res = lge.fit_cell(fold, 5, spec, cfg=_TINY_CFG)
        self.assertEqual(res.status, "ok")
        assert res.diag_rgat_skip_ratio is not None and res.diag_edge_effect_ratio is not None
        assert res.diag_null_attn_mass is not None
        self.assertGreater(res.diag_rgat_skip_ratio, 0.0)
        self.assertGreater(res.diag_edge_effect_ratio, 0.0)
        self.assertGreater(res.diag_null_attn_mass, 0.0)
        self.assertLessEqual(res.diag_null_attn_mass, 1.0)

        # Empty cut gives zero edge_effect_ratio and zero null_attn_mass.
        kh = _tiny_fold("known1hop", "strong", seed=5)
        empty = lge.fit_cell(kh, 5, lgm.cell_spec("A00"), cfg=_TINY_CFG, cut=frozenset({(1, 0)}))
        self.assertEqual(empty.diag_edge_effect_ratio, 0.0)
        self.assertEqual(empty.diag_null_attn_mass, 0.0)

    def test_noise_regime_share_is_none(self) -> None:
        fold = _tiny_fold("known1hop", "noise", seed=5)
        res = lge.fit_cell(fold, 5, lgm.cell_spec("A00"), cfg=_TINY_CFG)
        self.assertEqual(res.status, "ok")
        self.assertIsNone(res.share)
        self.assertIsNone(res.share_calibrated)
        self.assertIsNotNone(res.ratio)

    def test_s_anchor_leaves_head_state_dict_byte_identical(self) -> None:
        """S-anchor: head parameters stay frozen byte-for-byte after training."""
        fold = _tiny_fold("known1hop", "strong", seed=5)
        spec = lgm.cell_spec("S-anchor")
        model, head, scale = lgm.build_cell(spec, fold, 5, _TINY_CFG)
        expected_head_bytes = {
            k: v.detach().cpu().numpy().tobytes() for k, v in head.state_dict().items()
        }
        edges = lgs.edges_for(fold, spec.tiers)
        lge._train_model(
            model,
            head,
            fold,
            edges,
            lge._TrainSpec(5, spec, _TINY_CFG, False, "paired", scale),
        )
        after_head_bytes = {
            k: v.detach().cpu().numpy().tobytes() for k, v in head.state_dict().items()
        }
        self.assertEqual(after_head_bytes, expected_head_bytes)

        res = lge.fit_cell(fold, 5, spec, cfg=_TINY_CFG)
        self.assertEqual(res.status, "ok")
        assert res.pred_head is not None
        np.testing.assert_array_equal(res.pred_head, res.pred_ols_start)
        # Re-verify through decoder_zero=True that forecast equals OLS-start head bit-for-bit.
        res_zero = lge.fit_cell(fold, 5, spec, cfg=_TINY_CFG, decoder_zero=True)
        self.assertEqual(res_zero.status, "ok")
        assert res_zero.pred_raw is not None
        np.testing.assert_array_equal(res_zero.pred_raw, res_zero.pred_ols_start)

    def test_a0w_optimizer_isolates_decoder_out_weight_with_wd_1(self) -> None:
        """A0W: decoder.out.weight sits alone in an optimizer group with weight decay 1.0."""
        fold = _tiny_fold("known1hop", "strong", seed=5)
        spec = lgm.cell_spec("A0W")
        model, head, _ = lgm.build_cell(spec, fold, 5, _TINY_CFG)
        opt = lge.make_cell_optimizer(spec, model, head, _TINY_CFG)
        assert isinstance(model.decoder, MLPDecoder)
        out_w = model.decoder.out.weight
        matching = [grp for grp in opt.param_groups if any(p is out_w for p in grp["params"])]
        self.assertEqual(len(matching), 1)
        self.assertEqual(len(matching[0]["params"]), 1)
        self.assertEqual(matching[0]["weight_decay"], lge.OUT_WEIGHT_DECAY)
        self.assertEqual(lge.OUT_WEIGHT_DECAY, 1.0)


def _perturb_fifth_falseedge_fold(fold: lgs.GraphFold, k: int = 0) -> lgs.GraphFold:
    """Perturb only y_train on fold k so outer falseedge selection changes while inner fold k is untouched."""
    n_train = len(fold.y_train)
    val_mask = (np.arange(n_train) % lge.XFIT_FOLDS) == k
    y_train_new = fold.y_train.copy()
    # Drive three arbitrary high-index null nodes (25, 26, 27) strongly on the omitted fifth only.
    x_np = fold.x_train.detach().cpu().numpy()
    signal = x_np[val_mask, -1, 25, 0] + x_np[val_mask, -1, 26, 0] + x_np[val_mask, -1, 27, 0]
    y_train_new[val_mask] = y_train_new[val_mask] + 500.0 * signal

    null_tr = x_np[:, -1, 2:, 0].astype(np.float64)
    null_nodes = lgs.select_false_edge_nulls(fold.f_train, y_train_new, null_tr)
    sources = (syn.NBR, *null_nodes)
    edge_index = torch.tensor([list(sources), [syn.CPI] * 4], dtype=torch.int64)
    return lgs._build_fold(lgs._FoldInputs(
        x_train=fold.x_train,
        x_test=fold.x_test,
        f_train=fold.f_train,
        f_test=fold.f_test,
        y_train=y_train_new,
        y_test=fold.y_test,
        oracle_train=fold.oracle_train,
        oracle_test=fold.oracle_test,
        planted_test=fold.planted_test,
        edge_index=edge_index,
        edge_tier=fold.edge_tier,
        edge_is_true=fold.edge_is_true,
        edge_is_fallback=fold.edge_is_fallback,
        edge_q=fold.edge_q,
        edge_sign=fold.edge_sign,
        kind=fold.kind,
        generator=fold.generator,
    ))


class FitGatedAndControlsTests(unittest.TestCase):
    def setUp(self) -> None:
        syn.configure_cpu()

    def test_forced_c1_reproduces_base_pred_raw_and_c0_reproduces_pred_head(self) -> None:
        fold = _tiny_fold("known1hop", "strong", seed=5)
        base = lge.fit_cell(fold, 5, lgm.cell_spec("A00"), cfg=_TINY_CFG)
        assert base.pred_raw is not None and base.pred_head is not None
        for name in ("A0M", "A0R"):
            spec = lgm.cell_spec(name)
            res_c1 = lge.fit_gated(fold, 5, base, spec, cfg=_TINY_CFG, fixed_c=1.0)
            res_c0 = lge.fit_gated(fold, 5, base, spec, cfg=_TINY_CFG, fixed_c=0.0)
            self.assertEqual(res_c1.status, "ok")
            self.assertEqual(res_c0.status, "ok")
            assert res_c1.pred_raw is not None and res_c0.pred_raw is not None
            np.testing.assert_array_equal(res_c1.pred_raw, base.pred_raw)
            np.testing.assert_array_equal(res_c0.pred_raw, base.pred_head)

        base_a11 = lge.fit_cell(fold, 5, lgm.cell_spec("A11"), cfg=_TINY_CFG)
        assert base_a11.pred_raw is not None and base_a11.pred_head is not None
        res_a1m_c0 = lge.fit_gated(
            fold, 5, base_a11, lgm.cell_spec("A1M"), cfg=_TINY_CFG, fixed_c=0.0
        )
        assert res_a1m_c0.pred_raw is not None
        np.testing.assert_array_equal(res_a1m_c0.pred_raw, base_a11.pred_head)

    def test_a0m_and_a0r_share_one_c_raw_and_clip_to_their_bounds(self) -> None:
        fold = _tiny_fold("known1hop", "strong", seed=5)
        base = lge.fit_cell(fold, 5, lgm.cell_spec("A00"), cfg=_TINY_CFG)
        a0m = lge.fit_gated(fold, 5, base, lgm.cell_spec("A0M"), cfg=_TINY_CFG)
        self.assertEqual(a0m.status, "ok")
        assert a0m.diag_c_raw is not None and a0m.diag_c is not None
        assert a0m.xfit_oof_g is not None and a0m.xfit_oof_r is not None and a0m.xfit_oof_s is not None
        self.assertGreaterEqual(a0m.diag_c, 0.0)
        self.assertLessEqual(a0m.diag_c, lge.C_SHRINK_MAX)
        self.assertEqual(a0m.xfit_oof_g.shape, (_B_TINY,))
        self.assertEqual(a0m.xfit_oof_r.shape, (_B_TINY,))
        self.assertEqual(a0m.xfit_oof_s.shape, (_B_TINY,))

        # A0R reuses A0M's cross-fit intermediates with zero extra fit_cell calls.
        with mock.patch.object(lge, "fit_cell", side_effect=AssertionError("unexpected refit")):
            a0r = lge.fit_gated(
                fold, 5, base, lgm.cell_spec("A0R"), cfg=_TINY_CFG, xfit_source=a0m
            )
        self.assertEqual(a0r.status, "ok")
        assert a0r.diag_c_raw is not None and a0r.diag_c is not None
        self.assertEqual(a0r.diag_c_raw, a0m.diag_c_raw)
        self.assertGreaterEqual(a0r.diag_c, 0.0)
        self.assertLessEqual(a0r.diag_c, lge.C_RESCALE_MAX)

        # Synthetic OOF with c_raw = 2.0 clips to 1.0 for A0M and 2.0 for A0R; c_raw = 5.0 clips to 3.0.
        oof_g = np.ones(_B_TINY, dtype=np.float64)
        oof_s = np.ones(_B_TINY, dtype=np.float64)
        for target_c_raw, exp_m, exp_r in ((2.0, 1.0, 2.0), (5.0, 1.0, 3.0), (-1.5, 0.0, 0.0)):
            fake_src = replace(
                a0m,
                xfit_oof_g=oof_g,
                xfit_oof_r=np.full(_B_TINY, target_c_raw, dtype=np.float64),
                xfit_oof_s=oof_s,
            )
            m_res = lge.fit_gated(
                fold, 5, base, lgm.cell_spec("A0M"), cfg=_TINY_CFG, xfit_source=fake_src
            )
            r_res = lge.fit_gated(
                fold, 5, base, lgm.cell_spec("A0R"), cfg=_TINY_CFG, xfit_source=fake_src
            )
            self.assertEqual(m_res.diag_c_raw, target_c_raw)
            self.assertEqual(r_res.diag_c_raw, target_c_raw)
            self.assertEqual(m_res.diag_c, exp_m)
            self.assertEqual(r_res.diag_c, exp_r)

    def test_zero_denominator_gives_c_zero(self) -> None:
        fold = _tiny_fold("known1hop", "strong", seed=5)
        base = lge.fit_cell(fold, 5, lgm.cell_spec("A00"), cfg=_TINY_CFG)
        assert base.pred_head is not None
        zero_src = replace(
            base,
            xfit_oof_g=np.zeros(_B_TINY, dtype=np.float64),
            xfit_oof_r=np.ones(_B_TINY, dtype=np.float64),
            xfit_oof_s=np.ones(_B_TINY, dtype=np.float64),
        )
        res = lge.fit_gated(
            fold, 5, base, lgm.cell_spec("A0M"), cfg=_TINY_CFG, xfit_source=zero_src
        )
        self.assertEqual(res.status, "ok")
        self.assertEqual(res.diag_c_raw, 0.0)
        self.assertEqual(res.diag_c, 0.0)
        assert res.pred_raw is not None
        np.testing.assert_array_equal(res.pred_raw, base.pred_head)

    def test_guard_1_replacing_held_out_arrays_leaves_c_byte_identical(self) -> None:
        fold = _tiny_fold("known1hop", "strong", seed=5)
        fold_alt = _replace_test_arrays(fold, seed=777)
        base1 = lge.fit_cell(fold, 5, lgm.cell_spec("A11"), cfg=_TINY_CFG)
        base2 = lge.fit_cell(fold_alt, 5, lgm.cell_spec("A11"), cfg=_TINY_CFG)
        g1 = lge.fit_gated(fold, 5, base1, lgm.cell_spec("A1M"), cfg=_TINY_CFG)
        g2 = lge.fit_gated(fold_alt, 5, base2, lgm.cell_spec("A1M"), cfg=_TINY_CFG)
        self.assertEqual(g1.diag_c_raw, g2.diag_c_raw)
        self.assertEqual(g1.diag_c, g2.diag_c)

        r1_a = lge.fit_ridge_reference(fold, 5)
        r1_b = lge.fit_ridge_reference(fold_alt, 5)
        self.assertEqual(r1_a.diag_c_raw, r1_b.diag_c_raw)
        self.assertEqual(r1_a.diag_c, r1_b.diag_c)

    def test_falseedge_omitted_fifth_perturbation_leaves_inner_split_byte_identical(self) -> None:
        fold = _tiny_fold("falseedge", "strong", seed=5)
        fold_pert = _perturb_fifth_falseedge_fold(fold, k=0)
        # Confirm the perturbation actually changes the outer falseedge graph (otherwise reuse would hide).
        self.assertFalse(
            torch.equal(fold.edge_index, fold_pert.edge_index),
            "perturbation failed to alter outer falseedge graph",
        )

        # Inner split k=0 must have byte-identical graph, head start, scale, and OOF g_i.
        inner_a = lge.make_xfit_inner_fold(fold, k=0, n_folds=lge.XFIT_FOLDS)
        inner_b = lge.make_xfit_inner_fold(fold_pert, k=0, n_folds=lge.XFIT_FOLDS)
        self.assertTrue(torch.equal(inner_a.edge_index, inner_b.edge_index))

        fit_a = lge.fit_cell(inner_a, 5, lgm.cell_spec("A11"), cfg=_TINY_CFG)
        fit_b = lge.fit_cell(inner_b, 5, lgm.cell_spec("A11"), cfg=_TINY_CFG)
        np.testing.assert_array_equal(fit_a.pred_ols_start, fit_b.pred_ols_start)
        self.assertEqual(fit_a.target_scale, fit_b.target_scale)
        assert fit_a.g_test is not None and fit_b.g_test is not None
        np.testing.assert_array_equal(fit_a.g_test, fit_b.g_test)

        # Verify the same test FAILS if the inner split reuses the outer graph.
        reused_b = replace(inner_b, edge_index=fold_pert.edge_index)
        fit_reused = lge.fit_cell(reused_b, 5, lgm.cell_spec("A11"), cfg=_TINY_CFG)
        assert fit_reused.g_test is not None
        self.assertFalse(np.array_equal(fit_a.g_test, fit_reused.g_test))

        # End-to-end through fit_gated and fit_ridge_reference on split k=0 indices.
        val_mask = (np.arange(_B_TINY) % lge.XFIT_FOLDS) == 0
        base_a = lge.fit_cell(fold, 5, lgm.cell_spec("A11"), cfg=_TINY_CFG)
        base_b = lge.fit_cell(fold_pert, 5, lgm.cell_spec("A11"), cfg=_TINY_CFG)
        gated_a = lge.fit_gated(fold, 5, base_a, lgm.cell_spec("A1M"), cfg=_TINY_CFG)
        gated_b = lge.fit_gated(fold_pert, 5, base_b, lgm.cell_spec("A1M"), cfg=_TINY_CFG)
        assert gated_a.xfit_oof_g is not None and gated_b.xfit_oof_g is not None
        assert gated_a.xfit_oof_s is not None and gated_b.xfit_oof_s is not None
        np.testing.assert_array_equal(gated_a.xfit_oof_g[val_mask], gated_b.xfit_oof_g[val_mask])
        np.testing.assert_array_equal(gated_a.xfit_oof_s[val_mask], gated_b.xfit_oof_s[val_mask])

        r1_a = lge.fit_ridge_reference(fold, 5)
        r1_b = lge.fit_ridge_reference(fold_pert, 5)
        assert r1_a.xfit_oof_g is not None and r1_b.xfit_oof_g is not None
        assert r1_a.xfit_oof_s is not None and r1_b.xfit_oof_s is not None
        np.testing.assert_array_equal(r1_a.xfit_oof_g[val_mask], r1_b.xfit_oof_g[val_mask])
        np.testing.assert_array_equal(r1_a.xfit_oof_s[val_mask], r1_b.xfit_oof_s[val_mask])

    def test_failed_crossfit_model_marks_gated_failed_and_leaves_base_untouched(self) -> None:
        fold = _tiny_fold("known1hop", "strong", seed=5)
        base = lge.fit_cell(fold, 5, lgm.cell_spec("A00"), cfg=_TINY_CFG)
        assert base.pred_raw is not None
        base_pred_copy = base.pred_raw.copy()

        orig_fit_cell = lge.fit_cell
        calls = 0

        def _fail_second_split(*args: object, **kwargs: object) -> lge.CellResult:
            nonlocal calls
            calls += 1
            res = orig_fit_cell(*args, **kwargs)  # type: ignore[arg-type]
            if calls == 2:
                return replace(
                    res,
                    status="failed_nonfinite",
                    trained_sha=None,
                    pred_raw=None,
                    pred_calibrated=None,
                    mse_raw=None,
                    ratio=None,
                    share=None,
                    error_type="FloatingPointError",
                    epoch_failed=1,
                )
            return res

        with mock.patch.object(lge, "fit_cell", side_effect=_fail_second_split):
            gated = lge.fit_gated(fold, 5, base, lgm.cell_spec("A0M"), cfg=_TINY_CFG)

        self.assertEqual(gated.status, "failed_nonfinite")
        self.assertEqual(gated.error_type, "FloatingPointError")
        self.assertIsNone(gated.pred_raw)
        self.assertIsNone(gated.mse_raw)
        self.assertEqual(base.status, "ok")
        np.testing.assert_array_equal(base.pred_raw, base_pred_copy)

    def test_r1_zero_correction_identity_and_frozen_cut_application(self) -> None:
        # Empty-edge fold (no CPI in-neighbours): R1 forecast equals pred_ols_start bit-for-bit.
        kh = _tiny_fold("known1hop", "strong", seed=5)
        empty_fold = lgs._build_fold(lgs._FoldInputs(
            x_train=kh.x_train,
            x_test=kh.x_test,
            f_train=kh.f_train,
            f_test=kh.f_test,
            y_train=kh.y_train,
            y_test=kh.y_test,
            oracle_train=kh.oracle_train,
            oracle_test=kh.oracle_test,
            planted_test=kh.planted_test,
            edge_index=torch.empty((2, 0), dtype=torch.int64),
            edge_tier=torch.empty((0,), dtype=torch.int64),
            edge_is_true=torch.empty((0,), dtype=torch.bool),
            edge_is_fallback=torch.empty((0,), dtype=torch.bool),
            edge_q=None,
            edge_sign=None,
            kind=kh.kind,
            generator=kh.generator,
        ))
        r1_empty = lge.fit_ridge_reference(empty_fold, 5)
        self.assertEqual(r1_empty.status, "ok")
        self.assertEqual(r1_empty.diag_c, 0.0)
        assert r1_empty.pred_raw is not None
        np.testing.assert_array_equal(r1_empty.pred_raw, r1_empty.pred_ols_start)

        # Normal R1 with fixed_c=0.0 also equals pred_ols_start bit-for-bit.
        r1_zero_c = lge.fit_ridge_reference(kh, 5, fixed_c=0.0)
        assert r1_zero_c.pred_raw is not None
        np.testing.assert_array_equal(r1_zero_c.pred_raw, r1_zero_c.pred_ols_start)

        # Frozen cut application: A0M cut row inherits base's cut name and applies frozen c with 0 fits.
        cut_base = lge.fit_cell(
            kh, 5, lgm.cell_spec("A00"), cfg=_TINY_CFG, cut=frozenset({(1, 0)}), cut_name="NC1"
        )
        with mock.patch.object(lge, "fit_cell", side_effect=AssertionError("unexpected refit")):
            cut_gated = lge.fit_gated(
                kh, 5, cut_base, lgm.cell_spec("A0M"), cfg=_TINY_CFG, fixed_c=0.5
            )
        self.assertEqual(cut_gated.cut, "NC1")
        self.assertEqual(cut_gated.diag_c, 0.5)

    def test_mc1_and_pc3_controls_run_without_neural_refit(self) -> None:
        kh = _tiny_fold("known1hop", "strong", seed=5)
        base = lge.fit_cell(kh, 5, lgm.cell_spec("A00"), cfg=_TINY_CFG)
        with mock.patch.object(lge, "fit_cell", side_effect=AssertionError("unexpected refit")):
            mc1 = lge.fit_mc1(kh, 5, base)
            pc3_kh = lge.fit_pc3(kh, 5)
            pc3_th = lge.fit_pc3(_tiny_fold("twohop", "strong", seed=5), 5)
            pc3_sc = lge.fit_pc3(_tiny_fold("screened", "moderate", seed=5), 5)
            pc3_noise = lge.fit_pc3(_tiny_fold("known1hop", "noise", seed=5), 5)

        self.assertEqual(mc1.cell, "MC1")
        self.assertEqual(mc1.status, "ok")
        self.assertIsNotNone(mc1.pred_raw)
        self.assertIsNotNone(mc1.diag_cal_alpha)

        for pc3_res in (pc3_kh, pc3_th, pc3_sc):
            self.assertEqual(pc3_res.cell, "PC3")
            self.assertEqual(pc3_res.status, "ok")
            self.assertIsNotNone(pc3_res.pred_raw)
            self.assertIsNotNone(pc3_res.diag_cal_alpha)

        assert pc3_noise.pred_raw is not None
        np.testing.assert_array_equal(pc3_noise.pred_raw, pc3_noise.pred_ols_start)


def _fold_hash(generator: str, regime: str, seed: int) -> str:
    return f"fold-{generator}-{regime}-{seed:02d}"


def _make_row(
    spec: lgm.CellSpec,
    generator: str,
    regime: str,
    seed: int,
    *,
    cut: str = "full",
    ratio: float | None = 1.00,
    share: float | None = 0.20,
    status: str = "ok",
    fold_sha256: str | None = None,
    diag_c: float | None = 0.5,
) -> dict[str, object]:
    if status != "ok":
        ratio = None
        share = None
    elif regime == "noise":
        share = None
    return {
        "registry": spec.registry,
        "generator": generator,
        "regime": regime,
        "seed": seed,
        "cell": spec.name,
        "cut": cut,
        "fold_sha256": fold_sha256 or _fold_hash(generator, regime, seed),
        "status": status,
        "ratio": ratio,
        "share": share,
        "diag_c": diag_c,
    }


def _build_cell_rows(
    cell_names: tuple[str, ...],
    seeds: tuple[int, ...] = lgs.CONFIRM_SEEDS,
    *,
    ratio_by_cell: dict[str, float] | None = None,
    share_by_cell_regime: dict[tuple[str, str], float] | None = None,
    cut_share_by_cell: dict[str, float] | None = None,
) -> list[dict[str, object]]:
    """Build a complete valid row set for ``cell_names`` using ``lge.APPLICABILITY``."""
    ratios = ratio_by_cell or {}
    shares = share_by_cell_regime or {}
    cut_shares = cut_share_by_cell or {}
    rows: list[dict[str, object]] = []
    for name in cell_names:
        spec = lgm.cell_spec(name)
        app = lge.APPLICABILITY[name]
        for gen in spec.generators:
            for reg in ("noise", "moderate", "strong"):
                for seed in seeds:
                    r_val = ratios.get(name, 1.00)
                    s_val = shares.get((name, reg), 0.10 if spec.status == "control" else 0.25)
                    rows.append(_make_row(spec, gen, reg, seed, cut="full", ratio=r_val, share=s_val))
        for gen, cut_name in app.required_cuts:
            rows.extend(
                _make_row(
                    spec,
                    gen,
                    "strong",
                    seed,
                    cut=cut_name,
                    ratio=1.00,
                    share=cut_shares.get(name, 0.005),
                )
                for seed in seeds
            )
    return rows


class EvaluateGatesTests(unittest.TestCase):
    def test_thresholds_pinned_and_applicability_covers_registry_plus_pending(self) -> None:
        self.assertEqual(lge.NOISE_MAX, 1.02)
        self.assertEqual(lge.X_NOISE_MAX, 1.035)
        self.assertEqual(lge.NOISE_PAIRED_TOL, 0.01)
        self.assertEqual(lge.LIFT_MIN, 0.05)
        self.assertEqual(lge.NO_HARM, -0.02)
        self.assertEqual(lge.SEEDS_POSITIVE_MIN, 8)
        self.assertEqual(lge.CUT_MAX, 0.02)
        self.assertEqual(lge.XFIT_FOLDS, 5)
        self.assertEqual(lge.C_SHRINK_MAX, 1.0)
        self.assertEqual(lge.C_RESCALE_MAX, 3.0)
        self.assertEqual(lge.OUT_WEIGHT_DECAY, 1.0)

        self.assertEqual(len(lgm.REGISTRY), 29)
        self.assertEqual(set(lge.APPLICABILITY.keys()), {s.name for s in lgm.REGISTRY})
        sha1 = lge.applicability_sha256()
        sha2 = lge.applicability_sha256()
        self.assertEqual(len(sha1), 64)
        self.assertEqual(sha1, sha2)

        self.assertEqual(lge.APPLICABILITY["A0W"].path_cut, ("twohop", "NC1"))
        self.assertEqual(lge.APPLICABILITY["A0W"].bypass_cuts, (("known1hop", "NC1"), ("twohop", "NC1")))
        self.assertIsNone(lge.APPLICABILITY["S-ea"].path_cut)
        self.assertEqual(lge.APPLICABILITY["S-ea"].required_cuts, ())
        self.assertIsNone(lge.APPLICABILITY["S-anchor"].path_cut)
        self.assertEqual(lge.APPLICABILITY["S-anchor"].required_cuts, ())

    def test_r1_not_applicable_path_bypass_and_no_cut_keys(self) -> None:
        r1_keys = lge.required_keys_for_cell(lgm.cell_spec("R1"), lgs.CONFIRM_SEEDS)
        self.assertTrue(all(key[5] == "full" for key in r1_keys))
        self.assertEqual(len(r1_keys), 3 * 3 * 10)

        rows = _build_cell_rows(
            ("A00", "R1"),
            ratio_by_cell={"A00": 1.00, "R1": 1.005},
            share_by_cell_regime={
                ("A00", "moderate"): 0.10,
                ("A00", "strong"): 0.10,
                ("R1", "moderate"): 0.20,
                ("R1", "strong"): 0.25,
            },
        )
        verdicts = lge.evaluate_gates(rows, registry=tuple(lgm.cell_spec(n) for n in ("A00", "R1")))
        leg = verdicts["R1:legacy"]
        exp = verdicts["R1:exploratory"]
        self.assertEqual(leg.gates["Path"], lge.VERDICT_NOT_APPLICABLE)
        self.assertEqual(leg.gates["Bypass"], lge.VERDICT_NOT_APPLICABLE)
        for gate in ("N1", "N2", "L-strong", "H-moderate"):
            self.assertEqual(leg.gates[gate], lge.VERDICT_PASS, gate)
        # Reference cell never gets the legacy-candidate flag.
        self.assertFalse(leg.passed)
        self.assertFalse(leg.criterion_changed_post_result)
        self.assertTrue(leg.confirmatory)
        self.assertTrue(exp.passed)
        self.assertTrue(exp.criterion_changed_post_result)
        self.assertFalse(exp.confirmatory)

    def test_gq10_g01_and_not_applicable_never_fails_legacy_candidate(self) -> None:
        rows = _build_cell_rows(
            ("G00", "Gq10", "G01", "G11"),
            ratio_by_cell={"G00": 1.00, "Gq10": 1.005, "G01": 1.005, "G11": 1.005},
            share_by_cell_regime={
                ("G00", "moderate"): 0.10,
                ("G00", "strong"): 0.10,
                ("Gq10", "moderate"): 0.20,
                ("Gq10", "strong"): 0.25,
                ("G01", "moderate"): 0.20,
                ("G01", "strong"): 0.25,
                ("G11", "moderate"): 0.20,
                ("G11", "strong"): 0.25,
            },
        )
        verdicts = lge.evaluate_gates(rows, registry=tuple(lgm.cell_spec(n) for n in ("G00", "Gq10", "G01", "G11")))
        for name in ("Gq10", "G01"):
            leg = verdicts[f"{name}:legacy"]
            self.assertEqual(leg.gates["Path"], lge.VERDICT_NOT_APPLICABLE, name)
            self.assertEqual(leg.gates["Bypass"], lge.VERDICT_NOT_APPLICABLE, name)
            self.assertEqual(leg.gates["N1"], lge.VERDICT_PASS, name)
            self.assertEqual(leg.gates["N2"], lge.VERDICT_PASS, name)
            self.assertEqual(leg.gates["L-strong"], lge.VERDICT_PASS, name)
            self.assertEqual(leg.gates["H-moderate"], lge.VERDICT_PASS, name)
            self.assertTrue(leg.passed, f"not_applicable turned {name} legacy verdict to False")

        g11_leg = verdicts["G11:legacy"]
        self.assertEqual(g11_leg.gates["Path"], lge.VERDICT_PASS)
        self.assertEqual(g11_leg.gates["Bypass"], lge.VERDICT_NOT_APPLICABLE)
        self.assertTrue(g11_leg.passed)

    def test_extra_r1_cut_row_and_missing_a11_cut_row_each_raise(self) -> None:
        rows_r1 = _build_cell_rows(("A00", "R1"))
        rows_r1.append(_make_row(lgm.cell_spec("R1"), "twohop", "strong", 11, cut="NC1"))
        with self.assertRaises(ValueError):
            lge.evaluate_gates(rows_r1, registry=tuple(lgm.cell_spec(n) for n in ("A00", "R1")))

        rows_a11 = _build_cell_rows(("A00", "A11"))
        trimmed = [
            r for r in rows_a11
            if not (r["cell"] == "A11" and r["generator"] == "twohop" and r["cut"] == "NC1" and r["seed"] == 11)
        ]
        self.assertEqual(len(trimmed), len(rows_a11) - 1)
        with self.assertRaises(ValueError):
            lge.evaluate_gates(trimmed, registry=tuple(lgm.cell_spec(n) for n in ("A00", "A11")))

    def test_dev_bundle_returns_unevaluated_dev_for_applicable_gates(self) -> None:
        rows = _build_cell_rows(("A00", "A11", "R1"), seeds=lgs.DEV_SEEDS)
        verdicts = lge.evaluate_gates(rows, registry=tuple(lgm.cell_spec(n) for n in ("A00", "A11", "R1")))
        a11_leg = verdicts["A11:legacy"]
        for gate in ("N1", "N2", "L-strong", "H-moderate", "Path", "Bypass"):
            self.assertEqual(a11_leg.gates[gate], lge.VERDICT_UNEVALUATED_DEV, gate)
        self.assertFalse(a11_leg.passed)

        a11_exp = verdicts["A11:exploratory"]
        for gate in ("X-M", "X-S", "X-N"):
            self.assertEqual(a11_exp.gates[gate], lge.VERDICT_UNEVALUATED_DEV, gate)
        self.assertFalse(a11_exp.passed)
        self.assertTrue(a11_exp.criterion_changed_post_result)

        r1_leg = verdicts["R1:legacy"]
        self.assertEqual(r1_leg.gates["Path"], lge.VERDICT_NOT_APPLICABLE)
        self.assertEqual(r1_leg.gates["Bypass"], lge.VERDICT_NOT_APPLICABLE)
        self.assertEqual(r1_leg.gates["N1"], lge.VERDICT_UNEVALUATED_DEV)

    def test_ten_diffs_of_minus_001_pass_no_harm_and_fail_lift(self) -> None:
        rows = _build_cell_rows(
            ("A00", "A11"),
            share_by_cell_regime={
                ("A00", "moderate"): 0.20,
                ("A00", "strong"): 0.20,
                ("A11", "moderate"): 0.19,
                ("A11", "strong"): 0.19,
            },
        )
        verdicts = lge.evaluate_gates(rows, registry=tuple(lgm.cell_spec(n) for n in ("A00", "A11")))
        self.assertEqual(verdicts["A11:legacy"].gates["H-moderate"], lge.VERDICT_PASS)
        self.assertEqual(verdicts["A11:legacy"].gates["L-strong"], lge.VERDICT_FAIL)
        self.assertEqual(verdicts["A11:exploratory"].gates["X-S"], lge.VERDICT_PASS)
        self.assertEqual(verdicts["A11:exploratory"].gates["X-M"], lge.VERDICT_FAIL)

    def test_invalid_oracle_gaps_0_1_2_evaluate_and_3_gives_not_evaluable(self) -> None:
        sub_reg = tuple(lgm.cell_spec(n) for n in ("G00", "Gq10"))
        for n_invalid, expected in (
            (0, lge.VERDICT_PASS),
            (1, lge.VERDICT_PASS),
            (2, lge.VERDICT_PASS),
            (3, lge.VERDICT_NOT_EVALUABLE),
        ):
            rows = _build_cell_rows(
                ("G00", "Gq10"),
                share_by_cell_regime={
                    ("G00", "moderate"): 0.10,
                    ("G00", "strong"): 0.10,
                    ("Gq10", "moderate"): 0.20,
                    ("Gq10", "strong"): 0.25,
                },
            )
            bad_seeds = set(lgs.CONFIRM_SEEDS[:n_invalid])
            for r in rows:
                if r["regime"] == "strong" and r["seed"] in bad_seeds:
                    r["share"] = None
            verdicts = lge.evaluate_gates(rows, registry=sub_reg)
            self.assertEqual(verdicts["Gq10:legacy"].gates["L-strong"], expected, f"n_invalid={n_invalid}")
            self.assertEqual(verdicts["Gq10:exploratory"].gates["X-S"], expected, f"n_invalid={n_invalid}")

    def test_eight_valid_seeds_with_seven_positive_fails_lift(self) -> None:
        rows = _build_cell_rows(
            ("G00", "Gq10"),
            share_by_cell_regime={
                ("G00", "moderate"): 0.10,
                ("G00", "strong"): 0.10,
                ("Gq10", "moderate"): 0.20,
                ("Gq10", "strong"): 0.30,
            },
        )
        # 2 invalid oracle gaps -> 8 valid seeds; flip 1 valid seed negative so 7/8 positive, mean still > 0.05.
        for r in rows:
            if r["regime"] == "strong" and r["seed"] in (11, 12):
                r["share"] = None
            elif r["cell"] == "Gq10" and r["regime"] == "strong" and r["seed"] == 13:
                r["share"] = 0.09
        verdicts = lge.evaluate_gates(rows, registry=tuple(lgm.cell_spec(n) for n in ("G00", "Gq10")))
        self.assertEqual(verdicts["Gq10:legacy"].gates["L-strong"], lge.VERDICT_FAIL)

    def test_duplicate_missing_extra_and_fold_hash_mismatch_raise(self) -> None:
        sub_reg = tuple(lgm.cell_spec(n) for n in ("G00", "Gq10"))
        base_rows = _build_cell_rows(("G00", "Gq10"))

        # Duplicate seed.
        with self.assertRaises(ValueError):
            lge.evaluate_gates([*base_rows, dict(base_rows[0])], registry=sub_reg)

        # Missing seed.
        with self.assertRaises(ValueError):
            lge.evaluate_gates(
                [r for r in base_rows if not (r["cell"] == "Gq10" and r["seed"] == 20)],
                registry=sub_reg,
            )

        # Extra key (wrong generator for Gq10).
        extra = _make_row(lgm.cell_spec("Gq10"), "twohop", "strong", 11)
        with self.assertRaises(ValueError):
            lge.evaluate_gates([*base_rows, extra], registry=sub_reg)

        # Fold-hash mismatch within a pair.
        mismatched = [dict(r) for r in base_rows]
        for r in mismatched:
            if r["cell"] == "Gq10" and r["regime"] == "strong" and r["seed"] == 11:
                r["fold_sha256"] = "different-fold-hash"
        with self.assertRaises(ValueError):
            lge.evaluate_gates(mismatched, registry=sub_reg)

    def test_failed_fit_affects_only_its_contrasts_and_leaves_other_cells_unchanged(self) -> None:
        sub_reg = tuple(lgm.cell_spec(n) for n in ("A00", "A01", "A11"))
        rows = _build_cell_rows(
            ("A00", "A01", "A11"),
            ratio_by_cell={"A00": 1.00, "A01": 1.00, "A11": 1.00},
            share_by_cell_regime={
                ("A00", "moderate"): 0.10,
                ("A00", "strong"): 0.10,
                ("A01", "moderate"): 0.20,
                ("A01", "strong"): 0.25,
                ("A11", "moderate"): 0.20,
                ("A11", "strong"): 0.25,
            },
        )
        for r in rows:
            if (
                r["cell"] == "A11"
                and r["generator"] == "known1hop"
                and r["regime"] == "strong"
                and r["cut"] == "full"
                and r["seed"] == 11
            ):
                r["status"] = "failed_nonfinite"
                r["ratio"] = None
                r["share"] = None

        verdicts = lge.evaluate_gates(rows, registry=sub_reg)
        self.assertEqual(verdicts["A11:legacy"].gates["L-strong"], lge.VERDICT_FAILED_FIT)
        self.assertEqual(verdicts["A11:exploratory"].gates["X-S"], lge.VERDICT_FAILED_FIT)
        self.assertEqual(verdicts["A11:legacy"].gates["N1"], lge.VERDICT_PASS)
        self.assertFalse(verdicts["A11:legacy"].passed)
        # Other cell A01 is completely unaffected.
        self.assertTrue(verdicts["A01:legacy"].passed)
        self.assertTrue(verdicts["A01:exploratory"].passed)

    def test_noise_boundaries_and_exploratory_never_changes_legacy(self) -> None:
        sub_reg = tuple(lgm.cell_spec(n) for n in ("G00", "Gq10"))
        next_above_102 = float(np.nextafter(1.02, np.inf))
        next_above_1035 = float(np.nextafter(1.035, np.inf))
        cases = (
            # Noise ratio boundary checks: cell ratio, control ratio, N1, N2, X-N, legacy pass, exploratory pass.
            (1.02, 1.015, lge.VERDICT_PASS, lge.VERDICT_PASS, lge.VERDICT_PASS, True, True),
            (next_above_102, 1.015, lge.VERDICT_FAIL, lge.VERDICT_PASS, lge.VERDICT_PASS, False, True),
            (1.03, 1.025, lge.VERDICT_FAIL, lge.VERDICT_PASS, lge.VERDICT_PASS, False, True),
            (1.035, 1.030, lge.VERDICT_FAIL, lge.VERDICT_PASS, lge.VERDICT_PASS, False, True),
            (next_above_1035, 1.030, lge.VERDICT_FAIL, lge.VERDICT_PASS, lge.VERDICT_FAIL, False, False),
            (1.036, 1.030, lge.VERDICT_FAIL, lge.VERDICT_PASS, lge.VERDICT_FAIL, False, False),
            # 1.03 <= 1.035 but fails N2 (diff = 0.02 > 0.01) -> X-N must also fail.
            (1.03, 1.01, lge.VERDICT_FAIL, lge.VERDICT_FAIL, lge.VERDICT_FAIL, False, False),
        )
        for c_rat, ctrl_rat, exp_n1, exp_n2, exp_xn, exp_leg, exp_expl in cases:
            with self.subTest(cell_ratio=c_rat, ctrl_ratio=ctrl_rat):
                rows = _build_cell_rows(
                    ("G00", "Gq10"),
                    ratio_by_cell={"G00": ctrl_rat, "Gq10": c_rat},
                    share_by_cell_regime={
                        ("G00", "moderate"): 0.10,
                        ("G00", "strong"): 0.10,
                        ("Gq10", "moderate"): 0.20,
                        ("Gq10", "strong"): 0.25,
                    },
                )
                verdicts = lge.evaluate_gates(rows, registry=sub_reg)
                leg = verdicts["Gq10:legacy"]
                exp = verdicts["Gq10:exploratory"]
                self.assertEqual(leg.gates["N1"], exp_n1)
                self.assertEqual(leg.gates["N2"], exp_n2)
                self.assertEqual(exp.gates["X-N"], exp_xn)
                self.assertEqual(leg.passed, exp_leg)
                self.assertEqual(exp.passed, exp_expl)
                self.assertTrue(exp.criterion_changed_post_result)
                self.assertFalse(exp.confirmatory)

    def test_evaluate_gates_pure_order_invariant_and_ignores_diag_columns(self) -> None:
        sub_reg = tuple(lgm.cell_spec(n) for n in ("A00", "A11"))
        rows = _build_cell_rows(
            ("A00", "A11"),
            ratio_by_cell={"A00": 1.00, "A11": 1.01},
            share_by_cell_regime={
                ("A00", "moderate"): 0.10,
                ("A00", "strong"): 0.10,
                ("A11", "moderate"): 0.20,
                ("A11", "strong"): 0.25,
            },
        )
        v1 = lge.evaluate_gates(rows, registry=sub_reg)
        reversed_rows = [dict(r, diag_c=999.0) for r in reversed(rows)]
        v2 = lge.evaluate_gates(reversed_rows, registry=sub_reg)
        self.assertEqual(v1, v2)

    def test_package_secondary_applicability_and_cell_result_inputs(self) -> None:
        sub_reg = tuple(lgm.cell_spec(n) for n in ("A00", "G00", "P11", "PL0", "S-d32"))
        rows = _build_cell_rows(
            ("A00", "G00", "P11", "PL0", "S-d32"),
            ratio_by_cell={"A00": 1.00, "G00": 1.00, "P11": 1.005, "PL0": 1.005, "S-d32": 1.005},
            share_by_cell_regime={
                ("A00", "moderate"): 0.10,
                ("A00", "strong"): 0.10,
                ("G00", "moderate"): 0.10,
                ("G00", "strong"): 0.10,
                ("P11", "moderate"): 0.20,
                ("P11", "strong"): 0.25,
                ("PL0", "moderate"): 0.20,
                ("PL0", "strong"): 0.25,
                ("S-d32", "moderate"): 0.20,
                ("S-d32", "strong"): 0.25,
            },
        )
        verdicts = lge.evaluate_gates(rows, registry=sub_reg)
        self.assertTrue(verdicts["P11:legacy"].passed)
        self.assertTrue(verdicts["PL0:legacy"].passed)
        # Secondary cell gets not_applicable for Path/Bypass and never the legacy-candidate flag.
        sd32_leg = verdicts["S-d32:legacy"]
        self.assertEqual(sd32_leg.gates["Path"], lge.VERDICT_NOT_APPLICABLE)
        self.assertEqual(sd32_leg.gates["Bypass"], lge.VERDICT_NOT_APPLICABLE)
        self.assertFalse(sd32_leg.passed)
        self.assertTrue(verdicts["S-d32:exploratory"].passed)

        # Also verify evaluate_gates accepts CellResult objects directly.
        dummy_y = np.zeros(2, dtype=np.float64)
        cell_results = [
            lge.CellResult(
                registry=str(r["registry"]),
                generator=str(r["generator"]),
                regime=str(r["regime"]),
                seed=int(r["seed"]),  # type: ignore[arg-type]
                cell=str(r["cell"]),
                cut=str(r["cut"]),
                fold_sha256=str(r["fold_sha256"]),
                y_test_sha256="y-sha",
                init_sha="init-sha",
                trained_sha="trained-sha",
                status=str(r["status"]),
                y_test=dummy_y,
                pred_ols_start=dummy_y,
                pred_oracle=dummy_y,
                ratio=r["ratio"],  # type: ignore[arg-type]
                share=r["share"],  # type: ignore[arg-type]
            )
            for r in rows
        ]
        self.assertEqual(lge.evaluate_gates(cell_results, registry=sub_reg), verdicts)


class ExecutionAndCheckpointsTests(unittest.TestCase):
    def setUp(self) -> None:
        syn.configure_cpu()

    def test_t1_live_registry_pin_3400_fits(self) -> None:
        live = lge.t1_fit_counts(lgm.REGISTRY)
        self.assertEqual(live["sgd_fits"], 3400)
        self.assertEqual(live["unique_sgd_fit_keys"], 3370)
        self.assertEqual(live["repeat_sgd_fits"], 30)
        self.assertEqual(live["max_fits_per_fold"], 50)

    def test_work_unit_order_tier_seed_generator_regime_key(self) -> None:
        units = lge.enumerate_t1_work_units(lgs.DEV_SEEDS, n_train=_B_TINY)
        gen_order = {"known1hop": 0, "twohop": 1, "falseedge": 2, "screened": 3}
        reg_order = {"noise": 0, "moderate": 1, "strong": 2}
        sort_keys = [(u.tier, u.seed, gen_order[u.generator], reg_order[u.regime]) for u in units]
        self.assertEqual(sort_keys, sorted(sort_keys))

        # Within a fold, base/inner/cut units precede derived units.
        fold_units = [
            u for u in units
            if u.seed == 5 and u.generator == "known1hop" and u.regime == "strong"
        ]
        kinds = [u.kind for u in fold_units]
        first_derived = kinds.index("derived")
        self.assertTrue(all(k == "derived" for k in kinds[first_derived:]))

    def test_key_digest_sharding_machine_class_and_g20_repeat_identity(self) -> None:
        mc_a = lge.detect_machine_class()
        mc_b = replace(mc_a, cpu_model=f"{mc_a.cpu_model}-other")
        self.assertNotEqual(lge.machine_class_id(mc_a), lge.machine_class_id(mc_b))

        units = lge.enumerate_t1_work_units((5,), n_train=_B_TINY)
        a00_th = next(
            u for u in units
            if u.generator == "twohop" and u.regime == "strong" and u.cell == "A00" and u.kind == "full"
        )
        g20_th = next(
            u for u in units
            if u.generator == "twohop" and u.regime == "strong" and u.cell == "G20" and u.kind == "full"
        )
        self.assertEqual(a00_th.repeat, 0)
        self.assertEqual(g20_th.repeat, 1)
        self.assertEqual(lge.fit_key_digest(a00_th), lge.fit_key_digest(g20_th))
        self.assertNotEqual(lge.execution_id_digest(a00_th), lge.execution_id_digest(g20_th))

        d_a = lge.key_digest(a00_th, lge.machine_class_id(mc_a))
        d_b = lge.key_digest(a00_th, lge.machine_class_id(mc_b))
        self.assertEqual(len(d_a), 64)
        self.assertNotEqual(d_a, d_b)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.assertEqual(lge.checkpoint_dir(root, d_a), root / "checkpoints" / d_a[:2] / d_a)
            self.assertEqual(lge.lock_file_path(root, d_a), root / "locks" / d_a[:2] / f"{d_a}.lock")

    def test_t1_repeat_is_executed(self) -> None:
        """A3 7.2: A00 and G20 (repeat=1) on twohop both invoke fit_cell once and match bit-for-bit."""
        fold = _tiny_fold("twohop", "strong", seed=5)
        units = [
            u for u in lge.enumerate_t1_work_units((5,), n_train=_B_TINY, n_test=_N_TEST_TINY, cfg=_TINY_CFG)
            if u.generator == "twohop"
            and u.regime == "strong"
            and u.kind == "full"
            and u.cell in {"A00", "G20"}
        ]
        self.assertEqual(len(units), 2)

        calls: list[str] = []
        orig_fit = lge.fit_cell

        def _counting_fit(*args: object, **kwargs: object) -> lge.CellResult:
            spec = args[2]
            assert isinstance(spec, lgm.CellSpec)
            calls.append(spec.name)
            return orig_fit(*args, **kwargs)  # type: ignore[arg-type]

        with tempfile.TemporaryDirectory() as tmp:
            work_root = Path(tmp)
            mc = lge.detect_machine_class()
            with mock.patch.object(lge, "fit_cell", side_effect=_counting_fit):
                summary1 = lge.run_work_units(
                    units,
                    work_root,
                    cfg=_TINY_CFG,
                    n_test=_N_TEST_TINY,
                    fold_cache={(5, "twohop", "strong", _B_TINY, _N_TEST_TINY): fold},
                )
            self.assertEqual(summary1.executed, 2)
            self.assertEqual(summary1.skipped_committed, 0)
            self.assertEqual(calls, ["A00", "G20"])

            mc_id = lge.machine_class_id(mc)
            res_a00 = lge.load_checkpoint_result(lge.checkpoint_dir(work_root, lge.key_digest(units[0], mc_id)))
            res_g20 = lge.load_checkpoint_result(lge.checkpoint_dir(work_root, lge.key_digest(units[1], mc_id)))
            assert res_a00.pred_raw is not None and res_g20.pred_raw is not None
            np.testing.assert_array_equal(res_a00.pred_raw, res_g20.pred_raw)

            # Restart with both committed: fit_cell invoked zero more times.
            calls.clear()
            with mock.patch.object(lge, "fit_cell", side_effect=_counting_fit):
                summary2 = lge.run_work_units(
                    units,
                    work_root,
                    cfg=_TINY_CFG,
                    n_test=_N_TEST_TINY,
                    fold_cache={(5, "twohop", "strong", _B_TINY, _N_TEST_TINY): fold},
                )
            self.assertEqual(summary2.executed, 0)
            self.assertEqual(summary2.skipped_committed, 2)
            self.assertEqual(calls, [])

    def test_commit_is_atomic(self) -> None:
        """A3 7.2: kill between staged writes leaves execution absent; fresh worker refits once."""
        fold = _tiny_fold("known1hop", "strong", seed=5)
        unit = next(
            u for u in lge.enumerate_t1_work_units((5,), n_train=_B_TINY, n_test=_N_TEST_TINY, cfg=_TINY_CFG)
            if u.generator == "known1hop" and u.regime == "strong" and u.cell == "A11" and u.kind == "full"
        )
        mc = lge.detect_machine_class()
        mc_id = lge.machine_class_id(mc)
        digest = lge.key_digest(unit, mc_id)

        with tempfile.TemporaryDirectory() as tmp:
            work_root = Path(tmp)
            ready_flag = work_root / "staged.flag"
            child_code = (
                "import sys, time\n"
                "from pathlib import Path\n"
                f"sys.path.insert(0, {str(PROJECT / 'src')!r})\n"
                f"sys.path.insert(0, {str(PROJECT / 'scripts' / 'diagnostics')!r})\n"
                "import d066_synthetic as syn, lg_experiment as lge\n"
                "syn.configure_cpu()\n"
                f"unit = [u for u in lge.enumerate_t1_work_units((5,), n_train={_B_TINY}, n_test={_N_TEST_TINY}, cfg=syn.FitConfig(epochs=2)) "
                "if u.generator=='known1hop' and u.regime=='strong' and u.cell=='A11' and u.kind=='full'][0]\n"
                f"ready = Path({str(ready_flag)!r})\n"
                "def _pause(_stage_dir):\n"
                "    ready.write_text('ready')\n"
                "    time.sleep(60)\n"
                f"lge.run_work_units([unit], Path({str(work_root)!r}), cfg=syn.FitConfig(epochs=2), "
                f"n_test={_N_TEST_TINY}, _after_stage_hook=_pause, readings_hook=None)\n"
            )
            proc = subprocess.Popen(
                [sys.executable, "-B", "-c", child_code],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
                text=True,
            )
            try:
                deadline = time.monotonic() + 120.0
                while not ready_flag.exists() and time.monotonic() < deadline:
                    if proc.poll() is not None:
                        break
                    time.sleep(0.05)
                if not ready_flag.exists():
                    err_out = proc.stderr.read() if proc.stderr is not None and proc.poll() is not None else ""
                    self.fail(f"child did not reach staging point (rc={proc.poll()}): {err_out}")
                os.kill(proc.pid, signal.SIGKILL)
            finally:
                if proc.poll() is None:
                    proc.kill()
                proc.wait(timeout=15.0)
                if proc.stderr is not None:
                    proc.stderr.close()

            cdir = lge.checkpoint_dir(work_root, digest)
            self.assertFalse(cdir.exists(), "partial commit directory must not exist after kill")

            calls = 0
            orig_fit = lge.fit_cell

            def _count(*args: object, **kwargs: object) -> lge.CellResult:
                nonlocal calls
                calls += 1
                return orig_fit(*args, **kwargs)  # type: ignore[arg-type]

            with mock.patch.object(lge, "fit_cell", side_effect=_count):
                summary = lge.run_work_units(
                    [unit],
                    work_root,
                    cfg=_TINY_CFG,
                    n_test=_N_TEST_TINY,
                    fold_cache={(5, "known1hop", "strong", _B_TINY, _N_TEST_TINY): fold},
                )
            self.assertEqual(summary.executed, 1)
            self.assertEqual(calls, 1)
            self.assertTrue(cdir.is_dir())

    def test_two_workers_race_for_one_key_and_killed_lock_holder(self) -> None:
        fold = _tiny_fold("known1hop", "strong", seed=5)
        unit = next(
            u for u in lge.enumerate_t1_work_units((5,), n_train=_B_TINY, n_test=_N_TEST_TINY, cfg=_TINY_CFG)
            if u.generator == "known1hop" and u.regime == "strong" and u.cell == "A11" and u.kind == "full"
        )
        mc_id = lge.machine_class_id(lge.detect_machine_class())
        digest = lge.key_digest(unit, mc_id)

        # Case 1: Live lock holder blocks second worker; after SIGKILL next worker fits once.
        with tempfile.TemporaryDirectory() as tmp:
            work_root = Path(tmp)
            lpath = lge.lock_file_path(work_root, digest)
            locked_flag = work_root / "locked.flag"
            holder_code = (
                "import fcntl, time\n"
                "from pathlib import Path\n"
                f"lp = Path({str(lpath)!r})\n"
                "lp.parent.mkdir(parents=True, exist_ok=True)\n"
                "fh = lp.open('a+b')\n"
                "fcntl.flock(fh.fileno(), fcntl.LOCK_EX)\n"
                f"Path({str(locked_flag)!r}).write_text('locked')\n"
                "time.sleep(60)\n"
            )
            holder = subprocess.Popen([sys.executable, "-B", "-c", holder_code])
            try:
                deadline = time.monotonic() + 15.0
                while not locked_flag.exists() and time.monotonic() < deadline:
                    time.sleep(0.05)
                self.assertTrue(locked_flag.exists())
                # Second worker must skip the held key without fitting.
                with mock.patch.object(lge, "fit_cell", side_effect=AssertionError("must skip held")):
                    skipped = lge.run_work_units(
                        [unit],
                        work_root,
                        cfg=_TINY_CFG,
                        n_test=_N_TEST_TINY,
                        fold_cache={(5, "known1hop", "strong", _B_TINY, _N_TEST_TINY): fold},
                    )
                self.assertEqual(skipped.skipped_held, 1)
                self.assertEqual(skipped.executed, 0)
                os.kill(holder.pid, signal.SIGKILL)
            finally:
                holder.wait(timeout=10.0)

            # After SIGKILL, kernel released flock -> next owner fits once.
            after_kill = lge.run_work_units(
                [unit],
                work_root,
                cfg=_TINY_CFG,
                n_test=_N_TEST_TINY,
                fold_cache={(5, "known1hop", "strong", _B_TINY, _N_TEST_TINY): fold},
            )
            self.assertEqual(after_kill.executed, 1)
            self.assertTrue(lge.checkpoint_dir(work_root, digest).is_dir())

        # Case 2: Two concurrent subprocess workers race for the same key -> exactly one executes.
        with tempfile.TemporaryDirectory() as tmp:
            work_root = Path(tmp)
            exec_log = work_root / "exec.log"
            racer_code = (
                "import sys\n"
                "from pathlib import Path\n"
                f"sys.path.insert(0, {str(PROJECT / 'src')!r})\n"
                f"sys.path.insert(0, {str(PROJECT / 'scripts' / 'diagnostics')!r})\n"
                "import d066_synthetic as syn, lg_experiment as lge\n"
                "syn.configure_cpu()\n"
                f"unit = [u for u in lge.enumerate_t1_work_units((5,), n_train={_B_TINY}, n_test={_N_TEST_TINY}, cfg=syn.FitConfig(epochs=2)) "
                "if u.generator=='known1hop' and u.regime=='strong' and u.cell=='A11' and u.kind=='full'][0]\n"
                f"res = lge.run_work_units([unit], Path({str(work_root)!r}), cfg=syn.FitConfig(epochs=2), n_test={_N_TEST_TINY})\n"
                f"with Path({str(exec_log)!r}).open('a') as fh:\n"
                "    fh.write(f'{res.executed}\\n')\n"
            )
            p1 = subprocess.Popen([sys.executable, "-B", "-c", racer_code])
            p2 = subprocess.Popen([sys.executable, "-B", "-c", racer_code])
            self.assertEqual(p1.wait(timeout=60.0), 0)
            self.assertEqual(p2.wait(timeout=60.0), 0)
            counts = [int(line.strip()) for line in exec_log.read_text().splitlines() if line.strip()]
            self.assertEqual(sum(counts), 1, f"expected exactly 1 execution across 2 racing workers, got {counts}")

    def test_gated_mc1_and_cut_rows_rebuilt_without_refitting_base(self) -> None:
        fold = _tiny_fold("known1hop", "strong", seed=5)
        all_units = [
            u for u in lge.enumerate_t1_work_units((5,), n_train=_B_TINY, n_test=_N_TEST_TINY, cfg=_TINY_CFG)
            if u.generator == "known1hop" and u.regime == "strong"
        ]
        prereqs = [
            u for u in all_units
            if (u.cell == "A00" and u.kind in {"full", "cut"})
            or (u.cell == "A0M" and u.kind == "inner")
        ]
        derived = [
            u for u in all_units
            if u.kind == "derived" and u.cell in {"A0M", "A0R", "MC1", "PC3", "R1"}
        ]
        self.assertEqual(len(prereqs), 7)  # A00 full + A00 NC1 + 5 A0M inner splits
        self.assertEqual(len(derived), 7)  # A0M full/NC1 + A0R full/NC1 + MC1 + PC3 + R1

        with tempfile.TemporaryDirectory() as tmp:
            work_root = Path(tmp)
            s1 = lge.run_work_units(
                prereqs,
                work_root,
                cfg=_TINY_CFG,
                n_test=_N_TEST_TINY,
                fold_cache={(5, "known1hop", "strong", _B_TINY, _N_TEST_TINY): fold},
            )
            self.assertEqual(s1.executed, 7)

            # Now run all derived units (A0M/A0R full & NC1, MC1, PC3, R1) with fit_cell disabled.
            with mock.patch.object(lge, "fit_cell", side_effect=AssertionError("must not refit base")):
                s2 = lge.run_work_units(
                    derived,
                    work_root,
                    cfg=_TINY_CFG,
                    n_test=_N_TEST_TINY,
                    fold_cache={(5, "known1hop", "strong", _B_TINY, _N_TEST_TINY): fold},
                )
            self.assertEqual(s2.executed, 7)
            self.assertEqual(s2.corrupt, ())

    def test_primary_then_secondary_and_different_class_or_registry_never_reused(self) -> None:
        fold = _tiny_fold("known1hop", "strong", seed=5)
        prim_unit = next(
            u for u in lge.enumerate_t1_work_units((5,), batch="primary", n_train=_B_TINY, n_test=_N_TEST_TINY, cfg=_TINY_CFG)
            if u.generator == "known1hop" and u.regime == "strong" and u.cell == "P11" and u.kind == "full"
        )
        sec_unit = next(
            u for u in lge.enumerate_t1_work_units((5,), batch="secondary", n_train=_B_TINY, n_test=_N_TEST_TINY, cfg=_TINY_CFG)
            if u.generator == "known1hop" and u.regime == "strong" and u.cell == "S-d32" and u.kind == "full"
        )
        with tempfile.TemporaryDirectory() as tmp:
            work_root = Path(tmp)
            s1 = lge.run_work_units(
                [prim_unit],
                work_root,
                cfg=_TINY_CFG,
                n_test=_N_TEST_TINY,
                fold_cache={(5, "known1hop", "strong", _B_TINY, _N_TEST_TINY): fold},
            )
            self.assertEqual(s1.executed, 1)

            # Running primary + secondary skips primary (0 refits) and runs secondary once.
            s2 = lge.run_work_units(
                [prim_unit, sec_unit],
                work_root,
                cfg=_TINY_CFG,
                n_test=_N_TEST_TINY,
                fold_cache={(5, "known1hop", "strong", _B_TINY, _N_TEST_TINY): fold},
            )
            self.assertEqual(s2.skipped_committed, 1)
            self.assertEqual(s2.executed, 1)

            # Different machine class never reuses checkpoint.
            other_mc = replace(lge.detect_machine_class(), cpu_model="other-cpu")
            s3 = lge.run_work_units(
                [prim_unit],
                work_root,
                cfg=_TINY_CFG,
                n_test=_N_TEST_TINY,
                machine_class=other_mc,
                fold_cache={(5, "known1hop", "strong", _B_TINY, _N_TEST_TINY): fold},
            )
            self.assertEqual(s3.executed, 1)
            self.assertEqual(s3.skipped_committed, 0)

            # Tampering registry_sha256 in meta.json causes non-reuse (refitted) and fails block check.
            mc_id = lge.machine_class_id(lge.detect_machine_class())
            cdir = lge.checkpoint_dir(work_root, lge.key_digest(prim_unit, mc_id))
            meta = json.loads((cdir / "meta.json").read_text())
            meta["registry_sha256"] = "0" * 64
            (cdir / "meta.json").write_text(json.dumps(meta))
            block_check = lge.inspect_checkpoints([prim_unit], work_root)
            self.assertEqual(len(block_check.corrupt_keys), 1)

            s4 = lge.run_work_units(
                [prim_unit],
                work_root,
                cfg=_TINY_CFG,
                n_test=_N_TEST_TINY,
                fold_cache={(5, "known1hop", "strong", _B_TINY, _N_TEST_TINY): fold},
            )
            self.assertEqual(s4.executed, 1)

    def test_failed_row_is_terminal_and_corrupt_record_is_listed_error(self) -> None:
        fold = _tiny_fold("known1hop", "strong", seed=5)
        unit_ok = next(
            u for u in lge.enumerate_t1_work_units((5,), n_train=_B_TINY, n_test=_N_TEST_TINY, cfg=_TINY_CFG)
            if u.generator == "known1hop" and u.regime == "strong" and u.cell == "A11" and u.kind == "full"
        )
        unit_fail = next(
            u for u in lge.enumerate_t1_work_units((5,), n_train=_B_TINY, n_test=_N_TEST_TINY, cfg=_TINY_CFG)
            if u.generator == "known1hop" and u.regime == "strong" and u.cell == "A01" and u.kind == "full"
        )
        orig_loss = lge.supervised_loss

        def _nan_loss(*args: object, **kwargs: object) -> torch.Tensor:
            return torch.tensor(float("nan"), requires_grad=True)

        with tempfile.TemporaryDirectory() as tmp:
            work_root = Path(tmp)
            # Commit a terminal failed_nonfinite row.
            with mock.patch.object(lge, "supervised_loss", side_effect=_nan_loss):
                sf = lge.run_work_units(
                    [unit_fail],
                    work_root,
                    cfg=_TINY_CFG,
                    n_test=_N_TEST_TINY,
                    fold_cache={(5, "known1hop", "strong", _B_TINY, _N_TEST_TINY): fold},
                )
            self.assertEqual(sf.executed, 1)
            self.assertEqual(sf.corrupt, ())

            # Failed row is terminal: second run skips it without refitting.
            with mock.patch.object(lge, "supervised_loss", side_effect=orig_loss):
                sf2 = lge.run_work_units(
                    [unit_fail, unit_ok],
                    work_root,
                    cfg=_TINY_CFG,
                    n_test=_N_TEST_TINY,
                    fold_cache={(5, "known1hop", "strong", _B_TINY, _N_TEST_TINY): fold},
                )
            self.assertEqual(sf2.skipped_committed, 1)
            self.assertEqual(sf2.executed, 1)

            chk_ok = lge.inspect_checkpoints([unit_fail, unit_ok], work_root)
            self.assertEqual(chk_ok.terminal_ok, 1)
            self.assertEqual(chk_ok.terminal_failed, 1)
            self.assertEqual(chk_ok.corrupt_keys, ())
            self.assertEqual(chk_ok.missing_keys, ())

            # Corrupt arrays.npz on unit_ok -> reported as corrupt error listed by key, NEVER failed_fit.
            mc_id = lge.machine_class_id(lge.detect_machine_class())
            d_ok = lge.key_digest(unit_ok, mc_id)
            (lge.checkpoint_dir(work_root, d_ok) / "arrays.npz").write_bytes(b"corrupted")
            chk_bad = lge.inspect_checkpoints([unit_fail, unit_ok], work_root)
            self.assertEqual(chk_bad.terminal_failed, 1)
            self.assertEqual(len(chk_bad.corrupt_keys), 1)
            self.assertEqual(chk_bad.corrupt_keys[0][0], d_ok)

    def test_checkpoint_reuse_binds_cfg_dimensions_fold_hash_and_model_sources(self) -> None:
        # 1. script_source_hashes must include src/abacus_core/model/*.py sources.
        hashes = lge.script_source_hashes()
        self.assertIn("src/abacus_core/model/decoder.py", hashes)
        self.assertIn("src/abacus_core/model/rgat.py", hashes)
        self.assertIn("src/abacus_core/model/training.py", hashes)

        unit = next(
            u for u in lge.enumerate_t1_work_units((5,), n_train=_B_TINY)
            if u.generator == "known1hop" and u.regime == "strong" and u.cell == "A11" and u.kind == "full"
        )
        with tempfile.TemporaryDirectory() as tmp:
            work_root = Path(tmp)
            # Commit with epochs=2, n_test=12.
            s1 = lge.run_work_units([unit], work_root, cfg=syn.FitConfig(epochs=2), n_test=_N_TEST_TINY)
            self.assertEqual(s1.executed, 1)
            self.assertEqual(s1.skipped_committed, 0)

            # Change ONLY epoch count on restart -> nothing reused.
            s_ep = lge.run_work_units([unit], work_root, cfg=syn.FitConfig(epochs=3), n_test=_N_TEST_TINY)
            self.assertEqual(s_ep.executed, 1)
            self.assertEqual(s_ep.skipped_committed, 0)

            # Change ONLY n_test on restart -> nothing reused.
            s_nt = lge.run_work_units([unit], work_root, cfg=syn.FitConfig(epochs=2), n_test=8)
            self.assertEqual(s_nt.executed, 1)
            self.assertEqual(s_nt.skipped_committed, 0)

            # Tamper fold_sha256 in meta.json on the committed checkpoint -> reuse must NOT skip it.
            mc_id = lge.machine_class_id(lge.detect_machine_class())
            d_ep2 = lge.key_digest(unit, mc_id, cfg=syn.FitConfig(epochs=2), n_test=_N_TEST_TINY)
            cdir = lge.checkpoint_dir(work_root, d_ep2)
            self.assertTrue(cdir.is_dir())
            meta = json.loads((cdir / "meta.json").read_text(encoding="utf-8"))
            meta["fold_sha256"] = "0" * 64
            (cdir / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
            s_bad_fold = lge.run_work_units(
                [unit], work_root, cfg=syn.FitConfig(epochs=2), n_test=_N_TEST_TINY
            )
            self.assertEqual(s_bad_fold.skipped_committed, 0)
            self.assertEqual(len(s_bad_fold.corrupt), 1)

    def test_prereq_read_verifies_outer_and_inner_fold_hash(self) -> None:
        all_units = [
            u for u in lge.enumerate_t1_work_units((5,), n_train=_B_TINY, n_test=_N_TEST_TINY, cfg=_TINY_CFG)
            if u.generator == "known1hop" and u.regime == "strong"
        ]
        prereqs = [
            u for u in all_units
            if (u.cell == "A00" and u.kind == "full") or (u.cell == "A0M" and u.kind == "inner")
        ]
        a0m_derived = next(
            u for u in all_units if u.cell == "A0M" and u.kind == "derived" and u.cut == "full"
        )
        with tempfile.TemporaryDirectory() as tmp:
            work_root = Path(tmp)
            s1 = lge.run_work_units(prereqs, work_root, cfg=_TINY_CFG, n_test=_N_TEST_TINY)
            self.assertEqual(s1.executed, 6)

            # 1. Corrupt inner split 0's fold_sha256 in meta.json (keeping row/arrays hashes valid).
            inner0 = next(u for u in prereqs if u.kind == "inner" and u.inner_split == 0)
            mc_id = lge.machine_class_id(lge.detect_machine_class())
            d_in0 = lge.key_digest(inner0, mc_id)
            cdir_in0 = lge.checkpoint_dir(work_root, d_in0)
            self.assertTrue(cdir_in0.is_dir())
            orig_in0_meta = (cdir_in0 / "meta.json").read_text(encoding="utf-8")
            meta = json.loads(orig_in0_meta)
            meta["fold_sha256"] = "f" * 64
            (cdir_in0 / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
            s2 = lge.run_work_units([a0m_derived], work_root, cfg=_TINY_CFG, n_test=_N_TEST_TINY)
            self.assertEqual(s2.executed, 0)
            self.assertGreater(s2.deferred, 0)
            (cdir_in0 / "meta.json").write_text(orig_in0_meta, encoding="utf-8")

            # 2. Corrupt outer A00 full prerequisite's fold_sha256 in meta.json -> must also refuse.
            a00_full = next(u for u in prereqs if u.cell == "A00" and u.kind == "full")
            cdir_a00 = lge.checkpoint_dir(work_root, lge.key_digest(a00_full, mc_id))
            self.assertTrue(cdir_a00.is_dir())
            a00_meta = json.loads((cdir_a00 / "meta.json").read_text(encoding="utf-8"))
            a00_meta["fold_sha256"] = "e" * 64
            (cdir_a00 / "meta.json").write_text(json.dumps(a00_meta), encoding="utf-8")
            s3 = lge.run_work_units([a0m_derived], work_root, cfg=_TINY_CFG, n_test=_N_TEST_TINY)
            self.assertEqual(s3.executed, 0)
            self.assertGreater(s3.deferred, 0)

    def test_run_work_units_and_workers_honor_unit_bound_cfg_and_n_test(self) -> None:
        sub_reg = tuple(lgm.cell_spec(n) for n in ("A00", "A11"))
        units = [
            u
            for u in lge.enumerate_t1_work_units(
                (5,), registry=sub_reg, n_train=_B_TINY, n_test=_N_TEST_TINY, cfg=_TINY_CFG
            )
            if u.generator == "known1hop" and u.regime == "strong" and u.kind == "full"
        ]
        self.assertEqual(len(units), 2)
        mc_id = lge.machine_class_id(lge.detect_machine_class())
        with tempfile.TemporaryDirectory() as tmp:
            work_root = Path(tmp)
            # Calling run_work_units without cfg/n_test kwargs must preserve unit-bound values.
            s1 = lge.run_work_units([units[0]], work_root, registry=sub_reg)
            self.assertEqual(s1.executed, 1)
            self.assertEqual(s1.corrupt, ())
            chk1 = lge.inspect_checkpoints([units[0]], work_root, registry=sub_reg)
            self.assertEqual(chk1.terminal_ok, 1)
            self.assertEqual(chk1.missing_keys, ())
            meta1 = json.loads(
                (lge.checkpoint_dir(work_root, lge.key_digest(units[0], mc_id)) / "meta.json").read_text(
                    encoding="utf-8"
                )
            )
            self.assertEqual(meta1["fit_config"], asdict(_TINY_CFG))
            self.assertEqual(meta1["n_test"], _N_TEST_TINY)

            # Calling run_workers without cfg/n_test kwargs must likewise preserve unit-bound values.
            s2 = lge.run_workers([units[1]], work_root, workers=1, registry=sub_reg)
            self.assertEqual(s2.executed, 1)
            self.assertEqual(s2.unresolved_keys, ())
            chk2 = lge.inspect_checkpoints(units, work_root, registry=sub_reg)
            self.assertEqual(chk2.terminal_ok, 2)
            self.assertEqual(chk2.missing_keys, ())

    @staticmethod
    def _find_worker_children(ppid: int) -> list[int]:
        out: list[int] = []
        for entry in Path("/proc").iterdir():
            if not entry.name.isdigit():
                continue
            try:
                text = (entry / "status").read_text(encoding="utf-8")
                cmd = (entry / "cmdline").read_bytes()
            except OSError:
                continue
            if b"resource_tracker" in cmd:
                continue
            for line in text.splitlines():
                if line.startswith("PPid:") and int(line.split()[1]) == ppid:
                    out.append(int(entry.name))
                    break
        return sorted(out)

    def test_run_workers_recovers_when_spawned_worker_is_sigkilled(self) -> None:
        sub_reg = tuple(lgm.cell_spec(n) for n in ("A00", "A01", "A11"))
        units = [
            u
            for u in lge.enumerate_t1_work_units(
                (5,), registry=sub_reg, n_train=_B_TINY, n_test=_N_TEST_TINY, cfg=_TINY_CFG
            )
            if u.generator == "known1hop" and u.regime == "strong" and u.kind == "full"
        ]
        self.assertEqual(len(units), 3)

        with tempfile.TemporaryDirectory() as tmp:
            work_root = Path(tmp)
            killed_pids: list[int] = []
            stop_watcher = threading.Event()
            mypid = os.getpid()

            def _killer() -> None:
                deadline = time.monotonic() + 60.0
                while not stop_watcher.is_set() and time.monotonic() < deadline:
                    locks_dir = work_root / "locks"
                    has_lock = locks_dir.exists() and any(locks_dir.rglob("*.lock"))
                    kids = self._find_worker_children(mypid)
                    if has_lock and kids:
                        try:
                            os.kill(kids[0], signal.SIGKILL)
                        except ProcessLookupError:
                            pass
                        else:
                            killed_pids.append(kids[0])
                            return
                    time.sleep(0.05)

            def _on_alarm(_signum: int, _frame: object) -> None:
                raise TimeoutError("run_workers hung after spawned worker received SIGKILL")

            watcher = threading.Thread(target=_killer, daemon=True)
            prev_handler = signal.signal(signal.SIGALRM, _on_alarm)
            signal.alarm(90)
            watcher.start()
            try:
                summary = lge.run_workers(units, work_root, workers=2, registry=sub_reg)
            finally:
                signal.alarm(0)
                signal.signal(signal.SIGALRM, prev_handler)
                stop_watcher.set()
                watcher.join(timeout=5.0)

            self.assertEqual(len(killed_pids), 1, "watcher did not SIGKILL a spawned worker")
            self.assertEqual(summary.corrupt, ())
            self.assertEqual(summary.unresolved_keys, ())
            chk = lge.inspect_checkpoints(units, work_root, registry=sub_reg)
            self.assertEqual(chk.terminal_ok, 3)
            self.assertEqual(chk.missing_keys, ())
            self.assertEqual(chk.corrupt_keys, ())

    def test_fold_cache_keys_on_n_train_and_n_test_and_evicts_completed_folds(self) -> None:
        u_small = lge.WorkUnit("T1", 5, "known1hop", "strong", "A11", "full", n_train=24, n_test=12, fit_config=_TINY_CFG)
        u_large = lge.WorkUnit("T1", 5, "known1hop", "strong", "A11", "full", n_train=30, n_test=12, fit_config=_TINY_CFG)
        u_nt16 = lge.WorkUnit("T1", 5, "known1hop", "strong", "A11", "full", n_train=24, n_test=16, fit_config=_TINY_CFG)
        with tempfile.TemporaryDirectory() as tmp:
            work_root = Path(tmp)
            seen_shapes: list[tuple[int, int]] = []
            orig_fit = lge.fit_cell

            def _record_fit(fold: lgs.GraphFold, *args: object, **kwargs: object) -> lge.CellResult:
                seen_shapes.append((len(fold.y_train), len(fold.y_test)))
                return orig_fit(fold, *args, **kwargs)  # type: ignore[arg-type]

            # Pre-populate cache with n_test=12 fold before running n_test=16 so n_test in key is exercised directly.
            cache: dict[lge.FoldCacheKey, lgs.GraphFold] = {
                (5, "known1hop", "strong", 24, 12): _tiny_fold("known1hop", "strong", seed=5),
            }
            with mock.patch.object(lge, "fit_cell", side_effect=_record_fit):
                lge.run_work_units([u_nt16], work_root, fold_cache=cache)
                # Pre-populated n_test=12 entry stayed untouched while n_test=16 was built and evicted.
                self.assertIn((5, "known1hop", "strong", 24, 12), cache)
                self.assertNotIn((5, "known1hop", "strong", 24, 16), cache)
                lge.run_work_units([u_small, u_large], work_root, fold_cache=cache)

            self.assertEqual(seen_shapes, [(24, 16), (24, 12), (30, 12)])
            self.assertEqual(len(cache), 0)


def _write_tiny_parity_fixture(
    fixture_dir: Path,
    keys: tuple[tuple[str, int], ...] = (("noise", 5), ("strong", 5)),
) -> tuple[Path, Path]:
    """Record a tiny paired fixture directly via d066_synthetic._fit_arm for T10 tests."""
    fixture_dir.mkdir(parents=True, exist_ok=True)
    csv_path = fixture_dir / "paired.csv"
    npz_path = fixture_dir / "paired-predictions.npz"
    rows: list[dict[str, object]] = []
    arrays: dict[str, np.ndarray] = {}
    for kind, seed in keys:
        fold = syn.make_fold(seed, kind, n_train=_B_TINY, n_test=_N_TEST_TINY)
        head_out = syn._fit_arm(fold, seed, _TINY_CFG, decoder_zero=True)
        full_out = syn._fit_arm(fold, seed, _TINY_CFG, decoder_zero=False)
        rows.append({
            "fold": kind,
            "seed": seed,
            "mse_ols_start": full_out.result.mse_nested,
            "mse_head_only": head_out.result.mse_model,
            "mse_full": full_out.result.mse_model,
            "mse_oracle": full_out.result.mse_oracle,
            "init_state_sha256": full_out.init_state_sha256,
            "fold_combined_sha256": full_out.fold_combined_sha256,
        })
        prefix = f"{kind}_seed{seed}"
        arrays[f"{prefix}_y_test"] = fold.y_test.astype(np.float64, copy=True)
        arrays[f"{prefix}_pred_ols_start"] = full_out.pred_ols_start.astype(np.float64, copy=True)
        arrays[f"{prefix}_pred_head_only"] = head_out.pred_arm.astype(np.float64, copy=True)
        arrays[f"{prefix}_pred_full"] = full_out.pred_arm.astype(np.float64, copy=True)
        arrays[f"{prefix}_pred_oracle"] = full_out.pred_oracle.astype(np.float64, copy=True)

    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    np.savez(npz_path, **arrays)  # type: ignore[arg-type]
    return csv_path, npz_path


def _boundary_and_beyond(val: float, rtol: float, atol: float) -> tuple[float, float]:
    """Return ``(at_boundary, one_ulp_beyond)`` for ``|x - val| <= atol + rtol * |val|``."""
    tol = atol + rtol * abs(val)
    cur = val + tol
    while abs(cur - val) > tol:
        cur = math.nextafter(cur, -math.inf)
    while abs(math.nextafter(cur, math.inf) - val) <= tol:
        cur = math.nextafter(cur, math.inf)
    return cur, math.nextafter(cur, math.inf)


class ParityTests(unittest.TestCase):
    def setUp(self) -> None:
        syn.configure_cpu()
        self.pinned_mc = replace(lge.detect_machine_class(), image_id=lge.PINNED_ARM64_IMAGE_ID)

    def test_parity_passes_on_unmodified_tiny_fixture_and_writes_receipt(self) -> None:
        keys = (("noise", 5), ("strong", 5))
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            csv_path, npz_path = _write_tiny_parity_fixture(root / "fix", keys)
            out_dir = root / "parity"
            receipt = lge.run_parity(
                out_dir,
                paired_csv=csv_path,
                paired_npz=npz_path,
                expected_keys=keys,
                cfg=_TINY_CFG,
                n_train=_B_TINY,
                n_test=_N_TEST_TINY,
                machine_class=self.pinned_mc,
            )
            self.assertTrue(receipt.passed)
            self.assertTrue(receipt.all_bit_exact)
            self.assertTrue(receipt.same_box_repeat_bit_exact)
            self.assertEqual(receipt.rtol, lge.PARITY_RTOL)
            self.assertEqual(receipt.atol, lge.PARITY_ATOL)
            self.assertEqual(lge.PARITY_RTOL, 1e-6)
            self.assertEqual(lge.PARITY_ATOL, 1e-7)
            receipt_file = out_dir / "receipt.json"
            self.assertTrue(receipt_file.is_file())
            with self.assertRaises(ValueError):
                lge.verify_parity_receipt(receipt_file, machine_class=self.pinned_mc)

    def test_parity_fails_on_construction_order_reseed_and_dropped_head_mutations(self) -> None:
        keys = (("strong", 5),)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            csv_path, npz_path = _write_tiny_parity_fixture(root / "fix", keys)

            # Mutation 1: swap construction order in build_cell (decoder before rgat).
            def _swapped_build(
                spec: lgm.CellSpec, fold: lgs.GraphFold, seed: int, cfg: syn.FitConfig
            ) -> tuple[torch.nn.Module, torch.nn.Module, object]:
                from abacus_core.model.decoder import STGNN
                from abacus_core.model.loss import fit_target_scale
                from abacus_core.model.rgat import RGATStack
                from abacus_core.model.tcn import CausalTCN

                torch.manual_seed(seed)
                head = syn.build_head(fold)  # type: ignore[arg-type]
                y = torch.tensor(fold.y_train, dtype=torch.float32)[:, None]
                scale = fit_target_scale(y[:, 0], list(range(len(y))))
                enc = CausalTCN(syn.FEATURES, syn.HORIZON, cfg.hidden)
                dec = MLPDecoder(cfg.hidden, dropout=cfg.dropout)
                rgat = RGATStack(cfg.hidden, dropout=cfg.dropout)
                return STGNN(enc, rgat, dec, [syn.CPI], scale), head, scale

            with (
                mock.patch.object(lgm, "build_cell", side_effect=_swapped_build),
                self.assertRaises(lge.ParityError),
            ):
                lge.run_parity(
                    root / "m1",
                    paired_csv=csv_path,
                    paired_npz=npz_path,
                    expected_keys=keys,
                    cfg=_TINY_CFG,
                    n_train=_B_TINY,
                    n_test=_N_TEST_TINY,
                    machine_class=self.pinned_mc,
                )

            # Mutation 2: reseed per epoch even in reference mode.
            orig_fit = lge.fit_cell

            def _reseeded_ref(*args: object, **kwargs: object) -> lge.CellResult:
                kwargs["rng"] = "paired"
                return orig_fit(*args, **kwargs)  # type: ignore[arg-type]

            with (
                mock.patch.object(lge, "fit_cell", side_effect=_reseeded_ref),
                self.assertRaises(lge.ParityError),
            ):
                lge.run_parity(
                    root / "m2",
                    paired_csv=csv_path,
                    paired_npz=npz_path,
                    expected_keys=keys,
                    cfg=_TINY_CFG,
                    n_train=_B_TINY,
                    n_test=_N_TEST_TINY,
                    machine_class=self.pinned_mc,
                )

            # Mutation 3: drop the head from the optimizer.
            def _no_head_opt(
                _spec: lgm.CellSpec,
                model: torch.nn.Module,
                _head: torch.nn.Module,
                cfg: syn.FitConfig,
            ) -> torch.optim.AdamW:
                from abacus_core.model import training

                return training.make_optimizer(
                    model, linear_heads=(), lr=cfg.lr, weight_decay=cfg.weight_decay
                )

            with (
                mock.patch.object(lge, "make_cell_optimizer", side_effect=_no_head_opt),
                self.assertRaises(lge.ParityError),
            ):
                lge.run_parity(
                    root / "m3",
                    paired_csv=csv_path,
                    paired_npz=npz_path,
                    expected_keys=keys,
                    cfg=_TINY_CFG,
                    n_train=_B_TINY,
                    n_test=_N_TEST_TINY,
                    machine_class=self.pinned_mc,
                )

    def test_parity_fails_on_permuted_same_mse_array_and_wrong_key_order(self) -> None:
        keys = (("noise", 5), ("strong", 5))
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            csv_path, npz_path = _write_tiny_parity_fixture(root / "fix", keys)

            # Reflect one prediction across y_test[0] so MSE is unchanged while ordered array differs.
            with np.load(npz_path, allow_pickle=False) as npz:
                arrs = {k: npz[k].copy() for k in npz.files}
            y0 = float(arrs["strong_seed5_y_test"][0])
            p0 = float(arrs["strong_seed5_pred_full"][0])
            arrs["strong_seed5_pred_full"][0] = 2.0 * y0 - p0
            perm_npz = root / "perm.npz"
            np.savez(perm_npz, **arrs)  # type: ignore[arg-type]
            with self.assertRaises(lge.ParityError):
                lge.run_parity(
                    root / "p_arr",
                    paired_csv=csv_path,
                    paired_npz=perm_npz,
                    expected_keys=keys,
                    cfg=_TINY_CFG,
                    n_train=_B_TINY,
                    n_test=_N_TEST_TINY,
                    machine_class=self.pinned_mc,
                )

            # Wrong key order in paired.csv (reversed rows).
            lines = csv_path.read_text(encoding="utf-8").splitlines()
            bad_csv = root / "reordered.csv"
            bad_csv.write_text("\n".join([lines[0], lines[2], lines[1]]) + "\n", encoding="utf-8")
            with self.assertRaises(lge.ParityError):
                lge.run_parity(
                    root / "p_ord",
                    paired_csv=bad_csv,
                    paired_npz=npz_path,
                    expected_keys=keys,
                    cfg=_TINY_CFG,
                    n_train=_B_TINY,
                    n_test=_N_TEST_TINY,
                    machine_class=self.pinned_mc,
                )

    def test_parity_tolerance_boundary_passes_at_bound_and_fails_one_ulp_beyond(self) -> None:
        keys = (("strong", 5),)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            csv_path, npz_path = _write_tiny_parity_fixture(root / "fix", keys)
            with np.load(npz_path, allow_pickle=False) as npz:
                base_arrs = {k: npz[k].copy() for k in npz.files}

            # Exact boundary on prediction element [0]: note parity checks |actual - expected| <= atol + rtol*|expected|.
            actual_val = float(base_arrs["strong_seed5_pred_full"][0])
            at_bound, beyond = _boundary_and_beyond(actual_val, lge.PARITY_RTOL, lge.PARITY_ATOL)
            # Check in the exact direction parity evaluates (|actual - expected| <= atol + rtol * |expected|).
            while abs(actual_val - at_bound) > lge.PARITY_ATOL + lge.PARITY_RTOL * abs(at_bound):
                at_bound = math.nextafter(at_bound, actual_val)
            while abs(actual_val - beyond) <= lge.PARITY_ATOL + lge.PARITY_RTOL * abs(beyond):
                beyond = math.nextafter(beyond, math.inf if beyond >= actual_val else -math.inf)

            arrs_ok = {k: v.copy() for k, v in base_arrs.items()}
            arrs_ok["strong_seed5_pred_full"][0] = at_bound
            ok_npz = root / "ok_bound.npz"
            np.savez(ok_npz, **arrs_ok)  # type: ignore[arg-type]
            receipt_ok = lge.run_parity(
                root / "out_ok",
                paired_csv=csv_path,
                paired_npz=ok_npz,
                expected_keys=keys,
                cfg=_TINY_CFG,
                n_train=_B_TINY,
                n_test=_N_TEST_TINY,
                machine_class=self.pinned_mc,
            )
            self.assertTrue(receipt_ok.passed)
            self.assertFalse(receipt_ok.all_bit_exact)

            arrs_bad = {k: v.copy() for k, v in base_arrs.items()}
            arrs_bad["strong_seed5_pred_full"][0] = beyond
            bad_npz = root / "bad_bound.npz"
            np.savez(bad_npz, **arrs_bad)  # type: ignore[arg-type]
            with self.assertRaises(lge.ParityError):
                lge.run_parity(
                    root / "out_bad",
                    paired_csv=csv_path,
                    paired_npz=bad_npz,
                    expected_keys=keys,
                    cfg=_TINY_CFG,
                    n_train=_B_TINY,
                    n_test=_N_TEST_TINY,
                    machine_class=self.pinned_mc,
                )

    def test_confirm_cli_guards_receipt_machine_class_and_verification_dir(self) -> None:
        keys = (("noise", 5),)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            approved_path = root / "approved-images.json"
            approved_path.write_text(
                json.dumps({self.pinned_mc.cpu_arch: self.pinned_mc.image_id}),
                encoding="utf-8",
            )
            csv_path, npz_path = _write_tiny_parity_fixture(root / "fix", keys)
            parity_dir = root / "parity"
            lge.run_parity(
                parity_dir,
                paired_csv=csv_path,
                paired_npz=npz_path,
                expected_keys=keys,
                cfg=_TINY_CFG,
                n_train=_B_TINY,
                n_test=_N_TEST_TINY,
                machine_class=self.pinned_mc,
                approved_images=approved_path,
            )
            receipt_path = parity_dir / "receipt.json"

            # Confirm without receipt raises.
            with self.assertRaises(ValueError):
                lge.main([
                    "--experiment",
                    "matrix",
                    "--seeds",
                    "confirm",
                    "--out",
                    str(root / "m"),
                    "--image-id",
                    self.pinned_mc.image_id,
                    "--approved-images",
                    str(approved_path),
                ])

            # Receipt from another machine class fails verification.
            other_mc = replace(self.pinned_mc, cpu_model="different-box")
            with self.assertRaises(ValueError):
                lge.verify_parity_receipt(receipt_path, machine_class=other_mc)

            # Receipt with passed=False fails verification.
            bad_receipt = root / "bad_receipt.json"
            payload = json.loads(receipt_path.read_text(encoding="utf-8"))
            payload["passed"] = False
            bad_receipt.write_text(json.dumps(payload), encoding="utf-8")
            with self.assertRaises(ValueError):
                lge.verify_parity_receipt(bad_receipt, machine_class=self.pinned_mc)

            # Refuses writing output anywhere inside the git work tree (general rule).
            for inside_path in (
                PROJECT / "verification" / "light-graph-dev",
                PROJECT / "tmp-run-out",
            ):
                with self.assertRaises(ValueError):
                    lge.main([
                        "--experiment",
                        "matrix",
                        "--seeds",
                        "dev",
                        "--out",
                        str(inside_path),
                    ])

    def test_parity_receipt_rejects_one_key_and_non_production_receipts_before_worker_launch(
        self,
    ) -> None:
        keys = (("noise", 5),)
        pinned_mc = replace(
            lge.detect_machine_class(),
            image_id=getattr(lge, "PINNED_ARM64_IMAGE_ID", "sha256:16066c728bff70057b7b046db7695e9fb72ef8d2d549ffa8442a0b5311f8b0f9"),
        )
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            csv_path, npz_path = _write_tiny_parity_fixture(root / "fix", keys)
            parity_dir = root / "parity"
            lge.run_parity(
                parity_dir,
                paired_csv=csv_path,
                paired_npz=npz_path,
                expected_keys=keys,
                cfg=_TINY_CFG,
                n_train=_B_TINY,
                n_test=_N_TEST_TINY,
                machine_class=pinned_mc,
            )
            receipt_path = parity_dir / "receipt.json"

            # One-key tiny fixture receipt must be rejected on the matching machine before any worker runs.
            approved_path = root / "approved-images.json"
            approved_path.write_text(
                json.dumps({pinned_mc.cpu_arch: pinned_mc.image_id}), encoding="utf-8"
            )
            with (
                mock.patch.object(lge, "run_workers", side_effect=AssertionError("worker must not launch")),
                self.assertRaises(ValueError),
            ):
                lge.main([
                    "--experiment",
                    "matrix",
                    "--seeds",
                    "confirm",
                    "--out",
                    str(root / "confirm_out"),
                    "--parity-receipt",
                    str(receipt_path),
                    "--image-id",
                    pinned_mc.image_id,
                    "--approved-images",
                    str(approved_path),
                ])

            # Build a complete production-identity receipt and verify it passes, then mutate each required field.
            prod_payload = {
                "passed": True,
                "parity_mode": "tolerance_hard",
                "all_within_tolerance": True,
                "all_bit_exact": True,
                "same_box_repeat_bit_exact": True,
                "rtol": lge.PARITY_RTOL,
                "atol": lge.PARITY_ATOL,
                "base_commit": "d981c410",
                "image_id": pinned_mc.image_id,
                "box_id": lge.detect_box_id(),
                "machine_class": asdict(pinned_mc),
                "machine_class_id": lge.machine_class_id(pinned_mc),
                "script_hashes": lge.script_source_hashes(),
                "registry_sha256": lgm.registry_sha256(),
                "paired_csv_sha256": "1716e0f4352fc2cd97217a500024d550d8a4705552e62708ffcd50460ae69216",
                "paired_npz_sha256": "8f55a53ce26d4ad53e9d2882c2c407a9384c2ea7a0768771d6cc0f030f59a4a0",
                "fit_config": asdict(syn.DEFAULT_FIT_CONFIG),
                "n_train": syn.B,
                "n_test": syn.N_TEST,
                "keys": [
                    {
                        "fold": kind,
                        "seed": seed,
                        "passed": True,
                        "bit_exact": True,
                        "repeat_bit_exact": True,
                        "max_abs_err": 0.0,
                        "max_rel_err": 0.0,
                        "within_tolerance": True,
                        "init_sha_matches_fixture": True,
                    }
                    for kind, seed in lge.PARITY_EXPECTED_KEYS
                ],
            }
            prod_path = root / "prod_receipt.json"
            prod_path.write_text(json.dumps(prod_payload), encoding="utf-8")
            verified = lge.verify_parity_receipt(prod_path, machine_class=pinned_mc)
            self.assertEqual(len(verified.keys), 15)
            self.assertEqual(verified.box_id, lge.detect_box_id())
            self.assertEqual(verified.parity_mode, "tolerance_hard")
            self.assertTrue(verified.all_within_tolerance)

            mutations: list[tuple[str, dict[str, object]]] = [
                ("missing_parity_mode", {k: v for k, v in prod_payload.items() if k != "parity_mode"}),
                ("missing_all_within_tolerance", {k: v for k, v in prod_payload.items() if k != "all_within_tolerance"}),
                ("reordered_keys", {**prod_payload, "keys": list(reversed(prod_payload["keys"]))}),
                (
                    "failed_single_key",
                    {
                        **prod_payload,
                        "keys": [{**prod_payload["keys"][0], "passed": False}, *prod_payload["keys"][1:]],
                    },
                ),
                ("missing_same_box_repeat", {**prod_payload, "same_box_repeat_bit_exact": False}),
                ("different_box_same_class", {**prod_payload, "box_id": "1" * 64}),
                ("missing_box_id", {k: v for k, v in prod_payload.items() if k != "box_id"}),
                ("wrong_csv_sha", {**prod_payload, "paired_csv_sha256": "0" * 64}),
                ("wrong_npz_sha", {**prod_payload, "paired_npz_sha256": "0" * 64}),
                ("wrong_fit_cfg", {**prod_payload, "fit_config": asdict(_TINY_CFG)}),
                ("wrong_n_train", {**prod_payload, "n_train": _B_TINY}),
                ("wrong_n_test", {**prod_payload, "n_test": _N_TEST_TINY}),
                ("wrong_registry_sha", {**prod_payload, "registry_sha256": "0" * 64}),
            ]
            for label, mutated in mutations:
                with self.subTest(mutation=label):
                    mpath = root / f"bad_{label}.json"
                    mpath.write_text(json.dumps(mutated), encoding="utf-8")
                    with self.assertRaises(ValueError):
                        lge.verify_parity_receipt(mpath, machine_class=pinned_mc)

    def test_parity_same_box_repeat_failure_raises_parity_error(self) -> None:
        keys = (("noise", 5),)
        pinned_mc = replace(
            lge.detect_machine_class(),
            image_id=getattr(lge, "PINNED_ARM64_IMAGE_ID", "sha256:16066c728bff70057b7b046db7695e9fb72ef8d2d549ffa8442a0b5311f8b0f9"),
        )
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            csv_path, npz_path = _write_tiny_parity_fixture(root / "fix", keys)
            orig_fit = lge.fit_cell
            call_count = 0

            def _drifting_repeat(*args: object, **kwargs: object) -> lge.CellResult:
                nonlocal call_count
                call_count += 1
                res = orig_fit(*args, **kwargs)  # type: ignore[arg-type]
                if call_count == 3 and res.pred_raw is not None:
                    perturbed = res.pred_raw.copy()
                    perturbed[0] = np.float32(float(perturbed[0]) + 1e-7)
                    return replace(res, pred_raw=perturbed)
                return res

            with (
                mock.patch.object(lge, "fit_cell", side_effect=_drifting_repeat),
                self.assertRaises(lge.ParityError),
            ):
                lge.run_parity(
                    root / "out_drift",
                    paired_csv=csv_path,
                    paired_npz=npz_path,
                    expected_keys=keys,
                    cfg=_TINY_CFG,
                    n_train=_B_TINY,
                    n_test=_N_TEST_TINY,
                    machine_class=pinned_mc,
                )

    def test_approved_image_digest_required_for_parity_and_confirm(self) -> None:
        keys = (("noise", 5),)
        base_mc = lge.detect_machine_class()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            csv_path, npz_path = _write_tiny_parity_fixture(root / "fix", keys)
            # Missing image digest (empty / unpinned) must be rejected.
            for bad_img in ("", "unpinned", "sha256:" + "0" * 64):
                bad_mc = replace(base_mc, image_id=bad_img)
                with self.subTest(image_id=bad_img), self.assertRaises(ValueError):
                    lge.run_parity(
                        root / f"out_{bad_img[:6]}",
                        paired_csv=csv_path,
                        paired_npz=npz_path,
                        expected_keys=keys,
                        cfg=_TINY_CFG,
                        n_train=_B_TINY,
                        n_test=_N_TEST_TINY,
                        machine_class=bad_mc,
                    )

            # Wrong architecture for the ARM64 pinned digest must also be rejected.
            wrong_arch_mc = replace(
                base_mc,
                cpu_arch="x86_64",
                image_id=lge.PINNED_ARM64_IMAGE_ID,
            )
            with self.assertRaises(ValueError):
                lge.run_parity(
                    root / "out_x86",
                    paired_csv=csv_path,
                    paired_npz=npz_path,
                    expected_keys=keys,
                    cfg=_TINY_CFG,
                    n_train=_B_TINY,
                    n_test=_N_TEST_TINY,
                    machine_class=wrong_arch_mc,
                )

            # Confirm and parity CLI refuse absent ABACUS_IMAGE_ID / --image-id (with existing receipt and approval file).
            approved_path = root / "approved-images.json"
            approved_path.write_text(
                json.dumps({base_mc.cpu_arch: lge.PINNED_ARM64_IMAGE_ID}), encoding="utf-8"
            )
            existing_receipt = root / "existing_receipt.json"
            existing_receipt.write_text("{}", encoding="utf-8")
            with mock.patch.dict(os.environ, {}, clear=False):
                os.environ.pop("ABACUS_IMAGE_ID", None)
                os.environ.pop("ABACUS_APPROVED_IMAGES", None)
                self.assertEqual(lge.detect_machine_class().image_id, "")
                with self.assertRaisesRegex(ValueError, "image_id"):
                    lge.main([
                        "--experiment",
                        "parity",
                        "--out",
                        str(root / "cli_p"),
                        "--approved-images",
                        str(approved_path),
                    ])
                with self.assertRaisesRegex(ValueError, "image_id"):
                    lge.main([
                        "--experiment",
                        "matrix",
                        "--seeds",
                        "confirm",
                        "--out",
                        str(root / "cli_c"),
                        "--parity-receipt",
                        str(existing_receipt),
                        "--approved-images",
                        str(approved_path),
                    ])

            # Approved-images JSON file: required by CLI, must live outside repo, rejects mismatched, approves x86_64.
            with mock.patch.dict(os.environ, {}, clear=False):
                os.environ.pop("ABACUS_APPROVED_IMAGES", None)
                for cli_argv in (
                    ["--experiment", "parity", "--out", str(root / "no_app_p"), "--image-id", lge.PINNED_ARM64_IMAGE_ID],
                    [
                        "--experiment", "matrix", "--seeds", "confirm", "--out", str(root / "no_app_c"),
                        "--image-id", lge.PINNED_ARM64_IMAGE_ID, "--parity-receipt", str(existing_receipt),
                    ],
                    [
                        "--experiment", "publish", "--seeds", "confirm", "--work", str(root / "w"),
                        "--out", str(root / "no_app_pub"), "--image-id", lge.PINNED_ARM64_IMAGE_ID,
                    ],
                ):
                    with self.assertRaisesRegex(ValueError, "approved-images"):
                        lge.main(cli_argv)

            # Missing file, inside-repo path, and mismatched digest all raise ValueError.
            with self.assertRaisesRegex(ValueError, "not found"):
                lge.load_approved_images(root / "nonexistent.json")
            with self.assertRaisesRegex(ValueError, "inside the git work tree"):
                lge.load_approved_images(PROJECT / "approved-images.json")

            x86_digest = "sha256:" + "a" * 64
            x86_other = "sha256:" + "b" * 64
            x86_file = root / "x86-approved.json"
            x86_file.write_text(json.dumps({"x86_64": x86_digest}), encoding="utf-8")
            x86_mc_ok = replace(base_mc, cpu_arch="x86_64", image_id=x86_digest)
            x86_mc_bad = replace(base_mc, cpu_arch="x86_64", image_id=x86_other)
            with self.assertRaisesRegex(ValueError, "not in approved"):
                lge.validate_approved_image(x86_mc_bad, approved_images=x86_file)
            lge.validate_approved_image(x86_mc_ok, approved_images=x86_file)
            x86_receipt = lge.run_parity(
                root / "out_x86_ok",
                paired_csv=csv_path,
                paired_npz=npz_path,
                expected_keys=keys,
                cfg=_TINY_CFG,
                n_train=_B_TINY,
                n_test=_N_TEST_TINY,
                machine_class=x86_mc_ok,
                approved_images=x86_file,
            )
            self.assertTrue(x86_receipt.passed)
            self.assertEqual(x86_receipt.image_id, x86_digest)

    def test_parity_signed_zero_passes_tolerance_with_bit_exact_false(self) -> None:
        actual = np.array([0.0, 1.5], dtype=np.float32)
        expected = np.array([-0.0, 1.5], dtype=np.float64)
        bit_exact, max_abs, max_rel = lge._compare_array_parity(
            "signed_zero", actual, expected, (lge.PARITY_RTOL, lge.PARITY_ATOL)
        )
        self.assertFalse(bit_exact)
        self.assertEqual(max_abs, 0.0)
        self.assertEqual(max_rel, 0.0)

    def test_x86_parity_report_only_passes_beyond_tolerance_and_records_errors(self) -> None:
        keys = (("noise", 5), ("strong", 5))
        x86_digest = "sha256:" + "c" * 64
        x86_mc = replace(self.pinned_mc, cpu_arch="x86_64", image_id=x86_digest)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            approved = {"x86_64": frozenset({x86_digest})}
            csv_path, npz_path = _write_tiny_parity_fixture(root / "fix", keys)

            # Perturb strong_seed5 beyond tolerance and mismatch its init_state_sha256.
            with np.load(npz_path, allow_pickle=False) as npz:
                arrs = {k: npz[k].copy() for k in npz.files}
            arrs["strong_seed5_pred_full"][0] = float(arrs["strong_seed5_pred_full"][0]) + 0.05
            shifted_npz = root / "shifted.npz"
            np.savez(shifted_npz, **arrs)  # type: ignore[arg-type]

            with csv_path.open("r", newline="", encoding="utf-8") as fh:
                rows = list(csv.DictReader(fh))
            rows[1]["init_state_sha256"] = "0" * 64
            shifted_csv = root / "shifted.csv"
            with shifted_csv.open("w", newline="", encoding="utf-8") as fh:
                writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
                writer.writeheader()
                writer.writerows(rows)

            out_dir = root / "x86_out"
            receipt = lge.run_parity(
                out_dir,
                paired_csv=shifted_csv,
                paired_npz=shifted_npz,
                expected_keys=keys,
                cfg=_TINY_CFG,
                n_train=_B_TINY,
                n_test=_N_TEST_TINY,
                machine_class=x86_mc,
                approved_images=approved,
            )
            self.assertTrue(receipt.passed)
            self.assertEqual(receipt.parity_mode, "x86_cross_arch_report_only")
            self.assertFalse(receipt.all_within_tolerance)
            self.assertFalse(receipt.all_bit_exact)
            self.assertTrue(receipt.same_box_repeat_bit_exact)

            k_noise, k_strong = receipt.keys
            self.assertTrue(k_noise.passed)
            self.assertTrue(k_noise.within_tolerance)
            self.assertTrue(k_noise.bit_exact)
            self.assertTrue(k_noise.init_sha_matches_fixture)
            self.assertEqual(k_noise.max_abs_err, 0.0)

            self.assertTrue(k_strong.passed)
            self.assertFalse(k_strong.within_tolerance)
            self.assertFalse(k_strong.bit_exact)
            self.assertFalse(k_strong.init_sha_matches_fixture)
            self.assertGreaterEqual(k_strong.max_abs_err, 0.049)
            self.assertGreater(k_strong.max_rel_err, 0.0)

            raw = json.loads((out_dir / "receipt.json").read_text(encoding="utf-8"))
            self.assertEqual(raw["parity_mode"], "x86_cross_arch_report_only")
            self.assertIs(raw["all_within_tolerance"], False)
            self.assertIs(raw["keys"][0]["within_tolerance"], True)
            self.assertIs(raw["keys"][0]["init_sha_matches_fixture"], True)
            self.assertIs(raw["keys"][1]["within_tolerance"], False)
            self.assertIs(raw["keys"][1]["init_sha_matches_fixture"], False)

    def test_x86_parity_hard_stops_on_repeat_fold_digest_shape_nonfinite_and_status(self) -> None:
        keys = (("noise", 5),)
        x86_digest = "sha256:" + "d" * 64
        x86_mc = replace(self.pinned_mc, cpu_arch="x86_64", image_id=x86_digest)
        approved = {"x86_64": frozenset({x86_digest})}
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            csv_path, npz_path = _write_tiny_parity_fixture(root / "fix", keys)

            # 1. Same-box repeat not bit-exact -> ParityError.
            orig_fit = lge.fit_cell
            calls = 0

            def _drifting_repeat(*args: object, **kwargs: object) -> lge.CellResult:
                nonlocal calls
                calls += 1
                res = orig_fit(*args, **kwargs)  # type: ignore[arg-type]
                if calls == 3 and res.pred_raw is not None:
                    perturbed = res.pred_raw.copy()
                    perturbed[0] = np.float32(float(perturbed[0]) + 1e-7)
                    return replace(res, pred_raw=perturbed)
                return res

            with (
                mock.patch.object(lge, "fit_cell", side_effect=_drifting_repeat),
                self.assertRaises(lge.ParityError),
            ):
                lge.run_parity(
                    root / "x86_drift",
                    paired_csv=csv_path,
                    paired_npz=npz_path,
                    expected_keys=keys,
                    cfg=_TINY_CFG,
                    n_train=_B_TINY,
                    n_test=_N_TEST_TINY,
                    machine_class=x86_mc,
                    approved_images=approved,
                )

            # 2. fold_combined_sha256 mismatch -> ParityError.
            with csv_path.open("r", newline="", encoding="utf-8") as fh:
                rows = list(csv.DictReader(fh))
            rows[0]["fold_combined_sha256"] = "f" * 64
            bad_fold_csv = root / "bad_fold.csv"
            with bad_fold_csv.open("w", newline="", encoding="utf-8") as fh:
                writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
                writer.writeheader()
                writer.writerows(rows)
            with self.assertRaises(lge.ParityError):
                lge.run_parity(
                    root / "x86_bad_fold",
                    paired_csv=bad_fold_csv,
                    paired_npz=npz_path,
                    expected_keys=keys,
                    cfg=_TINY_CFG,
                    n_train=_B_TINY,
                    n_test=_N_TEST_TINY,
                    machine_class=x86_mc,
                    approved_images=approved,
                )

            # 3. Shape mismatch -> ParityError.
            with np.load(npz_path, allow_pickle=False) as npz:
                bad_shape_arrs = {k: npz[k].copy() for k in npz.files}
            bad_shape_arrs["noise_seed5_pred_full"] = bad_shape_arrs["noise_seed5_pred_full"][:-1]
            bad_shape_npz = root / "bad_shape.npz"
            np.savez(bad_shape_npz, **bad_shape_arrs)  # type: ignore[arg-type]
            with self.assertRaises(lge.ParityError):
                lge.run_parity(
                    root / "x86_bad_shape",
                    paired_csv=csv_path,
                    paired_npz=bad_shape_npz,
                    expected_keys=keys,
                    cfg=_TINY_CFG,
                    n_train=_B_TINY,
                    n_test=_N_TEST_TINY,
                    machine_class=x86_mc,
                    approved_images=approved,
                )

            # 4. Non-finite output -> ParityError.
            with np.load(npz_path, allow_pickle=False) as npz:
                nan_arrs = {k: npz[k].copy() for k in npz.files}
            nan_arrs["noise_seed5_pred_full"][0] = np.nan
            nan_npz = root / "nan.npz"
            np.savez(nan_npz, **nan_arrs)  # type: ignore[arg-type]
            with self.assertRaises(lge.ParityError):
                lge.run_parity(
                    root / "x86_nan",
                    paired_csv=csv_path,
                    paired_npz=nan_npz,
                    expected_keys=keys,
                    cfg=_TINY_CFG,
                    n_train=_B_TINY,
                    n_test=_N_TEST_TINY,
                    machine_class=x86_mc,
                    approved_images=approved,
                )

            # 5. Non-ok fit status -> ParityError.
            def _failed_fit(*args: object, **kwargs: object) -> lge.CellResult:
                res = orig_fit(*args, **kwargs)  # type: ignore[arg-type]
                return replace(res, status="failed")

            with (
                mock.patch.object(lge, "fit_cell", side_effect=_failed_fit),
                self.assertRaises(lge.ParityError),
            ):
                lge.run_parity(
                    root / "x86_failed_status",
                    paired_csv=csv_path,
                    paired_npz=npz_path,
                    expected_keys=keys,
                    cfg=_TINY_CFG,
                    n_train=_B_TINY,
                    n_test=_N_TEST_TINY,
                    machine_class=x86_mc,
                    approved_images=approved,
                )

    def test_aarch64_parity_hard_stops_one_ulp_beyond_and_init_sha_mismatch(self) -> None:
        keys = (("strong", 5),)
        arm_mc = replace(
            self.pinned_mc,
            cpu_arch="aarch64",
            image_id=lge.PINNED_ARM64_IMAGE_ID,
        )
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            csv_path, npz_path = _write_tiny_parity_fixture(root / "fix", keys)
            receipt_ok = lge.run_parity(
                root / "arm_ok",
                paired_csv=csv_path,
                paired_npz=npz_path,
                expected_keys=keys,
                cfg=_TINY_CFG,
                n_train=_B_TINY,
                n_test=_N_TEST_TINY,
                machine_class=arm_mc,
            )
            self.assertEqual(receipt_ok.parity_mode, "tolerance_hard")
            self.assertTrue(receipt_ok.all_within_tolerance)
            self.assertTrue(receipt_ok.keys[0].within_tolerance)
            self.assertTrue(receipt_ok.keys[0].init_sha_matches_fixture)

            with np.load(npz_path, allow_pickle=False) as npz:
                base_arrs = {k: npz[k].copy() for k in npz.files}
            actual_val = float(base_arrs["strong_seed5_pred_full"][0])
            _at_bound, beyond = _boundary_and_beyond(actual_val, lge.PARITY_RTOL, lge.PARITY_ATOL)
            while abs(actual_val - beyond) <= lge.PARITY_ATOL + lge.PARITY_RTOL * abs(beyond):
                beyond = math.nextafter(beyond, math.inf if beyond >= actual_val else -math.inf)
            base_arrs["strong_seed5_pred_full"][0] = beyond
            beyond_npz = root / "beyond.npz"
            np.savez(beyond_npz, **base_arrs)  # type: ignore[arg-type]
            with self.assertRaises(lge.ParityError):
                lge.run_parity(
                    root / "arm_beyond",
                    paired_csv=csv_path,
                    paired_npz=beyond_npz,
                    expected_keys=keys,
                    cfg=_TINY_CFG,
                    n_train=_B_TINY,
                    n_test=_N_TEST_TINY,
                    machine_class=arm_mc,
                )

            with csv_path.open("r", newline="", encoding="utf-8") as fh:
                rows = list(csv.DictReader(fh))
            rows[0]["init_state_sha256"] = "0" * 64
            bad_init_csv = root / "bad_init.csv"
            with bad_init_csv.open("w", newline="", encoding="utf-8") as fh:
                writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
                writer.writeheader()
                writer.writerows(rows)
            with self.assertRaises(lge.ParityError):
                lge.run_parity(
                    root / "arm_bad_init",
                    paired_csv=bad_init_csv,
                    paired_npz=npz_path,
                    expected_keys=keys,
                    cfg=_TINY_CFG,
                    n_train=_B_TINY,
                    n_test=_N_TEST_TINY,
                    machine_class=arm_mc,
                )

    def test_verify_parity_receipt_enforces_parity_mode_and_accepts_x86_report_only(self) -> None:
        x86_digest = "sha256:" + "e" * 64
        x86_mc = replace(self.pinned_mc, cpu_arch="x86_64", image_id=x86_digest)
        arm_mc = replace(
            self.pinned_mc,
            cpu_arch="aarch64",
            image_id=lge.PINNED_ARM64_IMAGE_ID,
        )
        approved = {
            "x86_64": frozenset({x86_digest}),
            "aarch64": frozenset({lge.PINNED_ARM64_IMAGE_ID}),
        }

        def _make_receipt_payload(
            mc: lge.MachineClass,
            *,
            parity_mode: str,
            all_within: bool,
            init_matches: bool,
        ) -> dict[str, object]:
            return {
                "passed": True,
                "parity_mode": parity_mode,
                "all_within_tolerance": all_within,
                "all_bit_exact": all_within,
                "same_box_repeat_bit_exact": True,
                "rtol": lge.PARITY_RTOL,
                "atol": lge.PARITY_ATOL,
                "base_commit": "460acc84",
                "image_id": mc.image_id,
                "box_id": lge.detect_box_id(),
                "machine_class": asdict(mc),
                "machine_class_id": lge.machine_class_id(mc),
                "script_hashes": lge.script_source_hashes(),
                "registry_sha256": lgm.registry_sha256(),
                "paired_csv_sha256": lge.PINNED_PAIRED_CSV_SHA256,
                "paired_npz_sha256": lge.PINNED_PAIRED_NPZ_SHA256,
                "fit_config": asdict(syn.DEFAULT_FIT_CONFIG),
                "n_train": syn.B,
                "n_test": syn.N_TEST,
                "keys": [
                    {
                        "fold": kind,
                        "seed": seed,
                        "passed": True,
                        "bit_exact": all_within,
                        "repeat_bit_exact": True,
                        "max_abs_err": 0.0 if all_within else 0.03,
                        "max_rel_err": 0.0 if all_within else 0.12,
                        "within_tolerance": all_within,
                        "init_sha_matches_fixture": init_matches,
                    }
                    for kind, seed in lge.PARITY_EXPECTED_KEYS
                ],
            }

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # Valid x86 report-only receipt with out-of-tolerance errors passes on x86_64.
            x86_payload = _make_receipt_payload(
                x86_mc,
                parity_mode="x86_cross_arch_report_only",
                all_within=False,
                init_matches=False,
            )
            x86_path = root / "x86_receipt.json"
            x86_path.write_text(json.dumps(x86_payload), encoding="utf-8")
            verified_x86 = lge.verify_parity_receipt(
                x86_path, machine_class=x86_mc, approved_images=approved
            )
            self.assertEqual(verified_x86.parity_mode, "x86_cross_arch_report_only")
            self.assertFalse(verified_x86.all_within_tolerance)
            self.assertTrue(verified_x86.same_box_repeat_bit_exact)

            # Same x86 report-only receipt verified on aarch64 -> refused.
            with self.assertRaises(ValueError):
                lge.verify_parity_receipt(
                    x86_path, machine_class=arm_mc, approved_images=approved
                )

            # Receipt matching aarch64 provenance but carrying x86_cross_arch_report_only -> refused.
            arm_wrong_mode = _make_receipt_payload(
                arm_mc,
                parity_mode="x86_cross_arch_report_only",
                all_within=False,
                init_matches=False,
            )
            arm_wrong_path = root / "arm_wrong_mode.json"
            arm_wrong_path.write_text(json.dumps(arm_wrong_mode), encoding="utf-8")
            with self.assertRaises(ValueError):
                lge.verify_parity_receipt(
                    arm_wrong_path, machine_class=arm_mc, approved_images=approved
                )

            # Receipt matching x86_64 provenance but carrying tolerance_hard -> refused.
            x86_wrong_mode = _make_receipt_payload(
                x86_mc,
                parity_mode="tolerance_hard",
                all_within=True,
                init_matches=True,
            )
            x86_wrong_path = root / "x86_wrong_mode.json"
            x86_wrong_path.write_text(json.dumps(x86_wrong_mode), encoding="utf-8")
            with self.assertRaises(ValueError):
                lge.verify_parity_receipt(
                    x86_wrong_path, machine_class=x86_mc, approved_images=approved
                )

            # Missing parity_mode on both x86_64 and aarch64 -> refused.
            for tag, target_mc, base_p in (
                ("x86", x86_mc, x86_payload),
                (
                    "arm",
                    arm_mc,
                    _make_receipt_payload(
                        arm_mc, parity_mode="tolerance_hard", all_within=True, init_matches=True
                    ),
                ),
            ):
                missing_mode = {k: v for k, v in base_p.items() if k != "parity_mode"}
                mpath = root / f"missing_mode_{tag}.json"
                mpath.write_text(json.dumps(missing_mode), encoding="utf-8")
                with self.subTest(missing_mode=tag), self.assertRaises(ValueError):
                    lge.verify_parity_receipt(
                        mpath, machine_class=target_mc, approved_images=approved
                    )

            # x86 report-only receipt still rejects failed same-box repeat and altered rtol/atol.
            for label, mutated in (
                ("x86_no_repeat", {**x86_payload, "same_box_repeat_bit_exact": False}),
                ("x86_bad_rtol", {**x86_payload, "rtol": 1e-3}),
                ("x86_bad_atol", {**x86_payload, "atol": 1e-3}),
            ):
                mpath = root / f"{label}.json"
                mpath.write_text(json.dumps(mutated), encoding="utf-8")
                with self.subTest(mutation=label), self.assertRaises(ValueError):
                    lge.verify_parity_receipt(
                        mpath, machine_class=x86_mc, approved_images=approved
                    )

            # aarch64 tolerance_hard receipt refuses out-of-tolerance or init_sha mismatch claims.
            arm_base = _make_receipt_payload(
                arm_mc, parity_mode="tolerance_hard", all_within=True, init_matches=True
            )
            for label, mutated in (
                (
                    "arm_outside_tol",
                    _make_receipt_payload(
                        arm_mc, parity_mode="tolerance_hard", all_within=False, init_matches=True
                    ),
                ),
                (
                    "arm_init_mismatch",
                    _make_receipt_payload(
                        arm_mc, parity_mode="tolerance_hard", all_within=True, init_matches=False
                    ),
                ),
                (
                    "arm_inconsistent_all_within",
                    {**arm_base, "all_within_tolerance": False},
                ),
            ):
                mpath = root / f"{label}.json"
                mpath.write_text(json.dumps(mutated), encoding="utf-8")
                with self.subTest(mutation=label), self.assertRaises(ValueError):
                    lge.verify_parity_receipt(
                        mpath, machine_class=arm_mc, approved_images=approved
                    )


def _synthetic_diag_kwargs(
    unit: lge.WorkUnit, spec_by_name: dict[str, lgm.CellSpec]
) -> dict[str, float]:
    if unit.cell == "head_only":
        return {
            "diag_rgat_skip_ratio": 0.1,
            "diag_edge_effect_ratio": 0.0,
            "diag_null_attn_mass": 0.0,
            "diag_cal_alpha": 1.0,
            "diag_cal_slope": 0.0,
            "diag_cal_intercept": 0.0,
        }
    if unit.cell == "MC1":
        return {"diag_cal_alpha": 1.0, "diag_cal_intercept": 0.0}
    if unit.cell == "PC3":
        return {} if unit.regime == "noise" else {"diag_cal_alpha": 1.0, "diag_cal_intercept": 0.0}
    spec = spec_by_name[unit.cell]
    if spec.has_network:
        diags = {
            "diag_rgat_skip_ratio": 0.2,
            "diag_edge_effect_ratio": 0.1,
            "diag_null_attn_mass": 0.05,
            "diag_cal_alpha": 1.0,
            "diag_cal_slope": 0.5,
            "diag_cal_intercept": 0.0,
        }
        if spec.readout == "gated_linear":
            diags["diag_gamma"] = 0.01
        return diags
    return {
        "diag_c_raw": 0.42,
        "diag_c": 0.42,
        "diag_cal_alpha": 1.0,
        "diag_cal_slope": 0.5,
        "diag_cal_intercept": 0.0,
    }


def _seed_synthetic_checkpoints(
    work_root: Path,
    registry: tuple[lgm.CellSpec, ...],
    seeds: tuple[int, ...],
    *,
    mc: lge.MachineClass | None = None,
    failed_cell: tuple[int, str, str, str, str] | None = None,
    skip_predicate: object = None,
    n_train: int = _B_TINY,
    n_test: int = _N_TEST_TINY,
    cfg: syn.FitConfig = syn.DEFAULT_FIT_CONFIG,
    folds_override: dict[lge.FoldCacheKey, lgs.GraphFold] | None = None,
) -> dict[lge.FoldCacheKey, lgs.GraphFold]:
    """Commit schema-valid synthetic checkpoints (0 SGD) for fast publish/audit tests."""
    resolved_mc = mc or lge.detect_machine_class()
    mc_id = lge.machine_class_id(resolved_mc)
    reg_sha = lgm.registry_sha256(registry)
    app = lge.build_applicability(registry)
    app_sha = lge.applicability_sha256(app)
    s_hashes = lge.script_source_hashes()
    spec_by_name = {s.name: s for s in registry}

    folds: dict[lge.FoldCacheKey, lgs.GraphFold] = {} if folds_override is None else dict(folds_override)
    recorded_folds: set[lge.FoldCacheKey] = set()
    inner_folds: dict[tuple[lge.FoldCacheKey, int, int], lgs.GraphFold] = {}
    units = lge.enumerate_t1_work_units(
        seeds, registry=registry, batch="all", n_train=n_train, n_test=n_test, cfg=cfg
    )
    for unit in units:
        if callable(skip_predicate) and skip_predicate(unit):
            continue
        fk: lge.FoldCacheKey = (unit.seed, unit.generator, unit.regime, n_train, n_test)
        if fk not in folds:
            folds[fk] = lge.make_fold_for(
                unit.generator, unit.regime, unit.seed, n_train=n_train, n_test=n_test
            )
        if fk not in recorded_folds:
            lge._write_prefit_fold_record(work_root, folds[fk], unit.seed, (n_train, n_test), s_hashes)
            recorded_folds.add(fk)
        outer_fold = folds[fk]
        if unit.kind == "inner":
            n_folds = int(dict(spec_by_name[unit.cell].options).get("xfit_folds", lge.XFIT_FOLDS))
            ik = (fk, unit.inner_split, n_folds)
            if ik not in inner_folds:
                inner_folds[ik] = lge.make_xfit_inner_fold(outer_fold, unit.inner_split, n_folds)
            fold = inner_folds[ik]
        else:
            fold = outer_fold

        y_test = fold.y_test.astype(np.float64, copy=True)
        pred_ols = y_test + 1.0  # mse_ols = 1.0
        pred_oracle = y_test + 0.5  # mse_oracle = 0.25 -> oracle gap = 0.75

        is_failed = failed_cell == (unit.seed, unit.generator, unit.regime, unit.cell, unit.cut)
        fmeta = lge.fold_metadata_row(outer_fold, unit.seed)
        empty_cand = lge._candidate_tier_empty(fmeta)
        # Honor identity pairs: G20==A00 on twohop, G10==G00 on empty-candidate screened folds.
        is_ctrl = (
            unit.cell in {"A00", "G00", "head_only", "MC1", "PC3"}
            or (unit.cell == "G20" and unit.generator == "twohop" and unit.cut == "full")
            or (unit.cell == "G10" and empty_cand and unit.cut == "full")
        )
        reg_name = spec_by_name[unit.cell].registry if unit.cell in spec_by_name else "control"

        if is_failed:
            res = lge.CellResult(
                registry=reg_name,
                generator=unit.generator,
                regime=unit.regime,
                seed=unit.seed,
                cell=unit.cell,
                cut=unit.cut,
                fold_sha256=fold.fold_sha256,
                y_test_sha256=fold.y_test_sha256,
                init_sha="a" * 64,
                trained_sha=None,
                status="failed_nonfinite",
                y_test=y_test,
                pred_ols_start=pred_ols,
                pred_oracle=pred_oracle,
                error_type="FloatingPointError",
                epoch_failed=2,
            )
        else:
            if unit.regime == "noise":
                err = 1.0 if is_ctrl else 1.002  # ratio 1.00 vs 1.004004 <= 1.02, diff <= 0.01
            elif unit.cut != "full":
                err = 0.998  # tiny share ~0.005 <= 0.02
            else:
                err = 0.95 if is_ctrl else 0.80  # ctrl share ~0.13, cand share ~0.48 (lift >= 0.05)
            pred_raw = (y_test + err).astype(np.float64)
            pred_cal = pred_raw.copy()
            metrics = lge._score_metrics(
                lge._ScoreInputs(unit.regime, y_test, pred_ols, pred_oracle, pred_raw, pred_cal)
            )
            res = lge.CellResult(
                registry=reg_name,
                generator=unit.generator,
                regime=unit.regime,
                seed=unit.seed,
                cell=unit.cell,
                cut=unit.cut,
                fold_sha256=fold.fold_sha256,
                y_test_sha256=fold.y_test_sha256,
                init_sha="a" * 64,
                trained_sha="b" * 64,
                status="ok",
                y_test=y_test,
                pred_ols_start=pred_ols,
                pred_oracle=pred_oracle,
                pred_raw=pred_raw,
                pred_calibrated=pred_cal,
                mse_raw=metrics.mse_raw,
                mse_calibrated=metrics.mse_calibrated,
                mse_ols_start=metrics.mse_ols_start,
                mse_oracle=metrics.mse_oracle,
                ratio=metrics.ratio,
                ratio_calibrated=metrics.ratio_calibrated,
                share=metrics.share,
                share_calibrated=metrics.share_calibrated,
                **_synthetic_diag_kwargs(unit, spec_by_name),
            )
        digest = lge.key_digest(unit, mc_id)
        cdir = lge.checkpoint_dir(work_root, digest)
        lge._stage_and_commit_checkpoint(
            cdir, unit, res, resolved_mc, (reg_sha, app_sha, s_hashes, None)
        )
    return folds


class PublishAndSummaryTests(unittest.TestCase):
    def setUp(self) -> None:
        syn.configure_cpu()

    def test_publish_refuses_output_inside_git_worktree(self) -> None:
        sub_reg = tuple(lgm.cell_spec(n) for n in ("A00", "R1"))
        with tempfile.TemporaryDirectory() as tmp:
            work_root = Path(tmp) / "work"
            folds = _seed_synthetic_checkpoints(work_root, sub_reg, lgs.DEV_SEEDS)
            for forbidden in (PROJECT, PROJECT / "verification" / "light-graph", PROJECT / "tmp-bundle"):
                with self.subTest(out=str(forbidden)), self.assertRaises(ValueError):
                    lge.publish(
                        work_root,
                        forbidden,
                        seeds=lgs.DEV_SEEDS,
                        registry=sub_reg,
                        fold_cache=folds,
                        n_train=_B_TINY,
                        n_test=_N_TEST_TINY,
                    )

    def test_publish_end_to_end_real_fit_on_dev_seeds_and_no_r1_cuts(self) -> None:
        sub_reg = tuple(lgm.cell_spec(n) for n in ("A00", "A11", "R1"))
        units = lge.enumerate_t1_work_units(lgs.DEV_SEEDS, registry=sub_reg, batch="all", n_train=_B_TINY)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            work_root = root / "work"
            out_dir = root / "matrix"
            summary = lge.run_work_units(
                units, work_root, registry=sub_reg, cfg=_TINY_CFG, n_test=_N_TEST_TINY
            )
            self.assertEqual(summary.corrupt, ())

            manifest = lge.publish(
                work_root,
                out_dir,
                seeds=lgs.DEV_SEEDS,
                registry=sub_reg,
                n_train=_B_TINY,
                n_test=_N_TEST_TINY,
                cfg=_TINY_CFG,
            )
            self.assertEqual(manifest["publication_status"], "FIXTURE_DEV_COMPLETE")
            for fname in ("rows.csv", "folds.csv", "arrays.npz", "summary.csv", "summary.md", "manifest.json", "FIXTURE_COMPLETE"):
                self.assertTrue((out_dir / fname).is_file(), fname)
            self.assertFalse((out_dir / "COMPLETE").exists())
            for fname in ("rows.csv", "folds.csv", "arrays.npz", "summary.csv", "summary.md"):
                expected_sha = manifest["file_sha256"][fname]
                actual_sha = lge.hashlib.sha256((out_dir / fname).read_bytes()).hexdigest()
                self.assertEqual(actual_sha, expected_sha, fname)

            # Confirm R1 has no cut rows in rows.csv and dev verdicts are unevaluated_dev / not_applicable.
            with (out_dir / "rows.csv").open("r", encoding="utf-8", newline="") as fh:
                r1_cuts = {r["cut"] for r in csv.DictReader(fh) if r["cell"] == "R1"}
            self.assertEqual(r1_cuts, {"full"})
            self.assertEqual(manifest["verdicts"]["R1:legacy"]["gates"]["Path"], lge.VERDICT_NOT_APPLICABLE)
            self.assertEqual(manifest["verdicts"]["R1:legacy"]["gates"]["N1"], lge.VERDICT_UNEVALUATED_DEV)

    def test_publish_confirm_a1_determinism_shuffle_and_diag_invariance(self) -> None:
        sub_reg = tuple(
            lgm.cell_spec(n)
            for n in ("A00", "A11", "R1", "G00", "Gq10", "G01", "G11", "P11", "PL0", "S-d32")
        )
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            work_root = root / "work"
            folds = _seed_synthetic_checkpoints(work_root, sub_reg, lgs.CONFIRM_SEEDS)

            out1 = root / "bundle_a"
            out2 = root / "bundle_b"
            m1 = lge.publish(
                work_root, out1, seeds=lgs.CONFIRM_SEEDS, registry=sub_reg,
                fold_cache=folds, n_train=_B_TINY, n_test=_N_TEST_TINY,
            )
            lge.publish(
                work_root, out2, seeds=lgs.CONFIRM_SEEDS, registry=sub_reg,
                fold_cache=folds, n_train=_B_TINY, n_test=_N_TEST_TINY,
            )
            self.assertEqual(m1["publication_status"], "FIXTURE_COMPLETE")
            self.assertTrue((out1 / "FIXTURE_COMPLETE").is_file())
            self.assertFalse((out1 / "COMPLETE").exists())

            # Two runs on the same store produce byte-identical summary.csv and summary.md.
            s1_csv = (out1 / "summary.csv").read_bytes()
            s1_md = (out1 / "summary.md").read_bytes()
            self.assertEqual(s1_csv, (out2 / "summary.csv").read_bytes())
            self.assertEqual(s1_md, (out2 / "summary.md").read_bytes())
            self.assertNotIn(b"\r\n", s1_csv)
            self.assertNotIn(b"\r\n", s1_md)
            self.assertNotIn(str(root).encode(), s1_csv)
            self.assertNotIn(str(root).encode(), s1_md)
            self.assertIn(b"Cells tested: 8", s1_md)
            self.assertIn(b"not_applicable", s1_csv)
            self.assertIn(b"H-P1", s1_md)

            # Shuffling rows.csv and mutating diag_* changes neither summary.csv nor summary.md.
            with (out1 / "rows.csv").open("r", encoding="utf-8", newline="") as fh:
                loaded_rows = list(csv.DictReader(fh))
            mutated = [dict(r, diag_c="9999.0") for r in reversed(loaded_rows)]
            re_csv, re_md = lge.render_a1_summaries(
                mutated,
                registry=sub_reg,
                verdicts=lge.evaluate_gates(
                    [r for r in mutated if r["registry"] != "control"], registry=sub_reg
                ),
                publication_status="FIXTURE_COMPLETE",
                seeds=lgs.CONFIRM_SEEDS,
            )
            self.assertEqual(re_csv.encode("utf-8"), s1_csv)
            self.assertEqual(re_md.encode("utf-8"), s1_md)

    def test_publish_refuses_missing_key_missing_cut_and_primary_only(self) -> None:
        sub_reg = tuple(lgm.cell_spec(n) for n in ("A00", "A11", "S-d32"))
        # Primary only (skipping secondary S-d32) must refuse and name missing keys.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            work_root = root / "work"
            folds = _seed_synthetic_checkpoints(
                work_root, sub_reg, lgs.CONFIRM_SEEDS, skip_predicate=lambda u: u.cell == "S-d32"
            )
            with self.assertRaises(lge.PublishError) as ctx:
                lge.publish(
                    work_root, root / "out", seeds=lgs.CONFIRM_SEEDS, registry=sub_reg,
                    fold_cache=folds, n_train=_B_TINY, n_test=_N_TEST_TINY,
                )
            self.assertIn("missing", str(ctx.exception).lower())

        # Deleting a single required cut key (A11 NC1 on twohop) must refuse.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            work_root = root / "work"
            folds = _seed_synthetic_checkpoints(
                work_root,
                sub_reg,
                lgs.CONFIRM_SEEDS,
                skip_predicate=lambda u: u.cell == "A11" and u.generator == "twohop" and u.cut == "NC1" and u.seed == 11,
            )
            with self.assertRaises(lge.PublishError):
                lge.publish(
                    work_root, root / "out", seeds=lgs.CONFIRM_SEEDS, registry=sub_reg,
                    fold_cache=folds, n_train=_B_TINY, n_test=_N_TEST_TINY,
                )

    def test_publish_a3_terminal_failure_corrupt_record_and_incomplete_blocks(self) -> None:
        sub_reg = tuple(lgm.cell_spec(n) for n in ("A00", "A01", "A11"))

        # 1. One valid terminal failure: block publishes; affected contrasts are failed_fit; other cell passes.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            work_root = root / "work"
            folds = _seed_synthetic_checkpoints(
                work_root,
                sub_reg,
                lgs.CONFIRM_SEEDS,
                failed_cell=(11, "known1hop", "strong", "A11", "full"),
            )
            out_dir = root / "out_fail"
            manifest = lge.publish(
                work_root, out_dir, seeds=lgs.CONFIRM_SEEDS, registry=sub_reg,
                fold_cache=folds, n_train=_B_TINY, n_test=_N_TEST_TINY,
            )
            self.assertEqual(manifest["publication_status"], "FIXTURE_COMPLETE")
            self.assertEqual(manifest["verdicts"]["A11:legacy"]["gates"]["L-strong"], lge.VERDICT_FAILED_FIT)
            self.assertTrue(manifest["verdicts"]["A01:legacy"]["passed"])
            with np.load(out_dir / "arrays.npz", allow_pickle=False) as npz:
                prefix = "architecture__known1hop__strong__seed11__A11__full"
                self.assertIn(f"{prefix}__y_test", npz.files)
                self.assertIn(f"{prefix}__pred_ols_start", npz.files)
                self.assertIn(f"{prefix}__pred_oracle", npz.files)
                self.assertNotIn(f"{prefix}__pred_raw", npz.files)
                self.assertNotIn(f"{prefix}__pred_calibrated", npz.files)

            # 2. Corrupt one checkpoint -> publish refuses listing corrupt key, never a failure row.
            mc_id = lge.machine_class_id(lge.detect_machine_class())
            target_unit = next(
                u
                for u in lge.enumerate_t1_work_units(
                    lgs.CONFIRM_SEEDS, registry=sub_reg, n_train=_B_TINY, n_test=_N_TEST_TINY
                )
                if u.seed == 12 and u.generator == "known1hop" and u.regime == "strong" and u.cell == "A01" and u.kind == "full"
            )
            d_bad = lge.key_digest(target_unit, mc_id)
            (lge.checkpoint_dir(work_root, d_bad) / "arrays.npz").write_bytes(b"corrupt")
            with self.assertRaises(lge.PublishError) as ctx:
                lge.publish(
                    work_root, root / "out_corrupt", seeds=lgs.CONFIRM_SEEDS, registry=sub_reg,
                    fold_cache=folds, n_train=_B_TINY, n_test=_N_TEST_TINY,
                )
            self.assertIn(d_bad, str(ctx.exception))

        # 3. Interruption midway through seed 14 (seeds 11, 12, 13 complete; 14 partial; 15..20 absent):
        #    publishes INCOMPLETE 3/10 with unevaluated_incomplete verdicts and NO COMPLETE marker.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            work_root = root / "work"
            folds = _seed_synthetic_checkpoints(
                work_root,
                sub_reg,
                lgs.CONFIRM_SEEDS,
                skip_predicate=lambda u: u.seed > 14 or (u.seed == 14 and u.cell == "A11"),
            )
            out_inc = root / "out_inc"
            manifest = lge.publish(
                work_root,
                out_inc,
                seeds=lgs.CONFIRM_SEEDS,
                registry=sub_reg,
                fold_cache=folds,
                n_train=_B_TINY,
                n_test=_N_TEST_TINY,
                allow_incomplete=True,
            )
            self.assertEqual(manifest["publication_status"], "FIXTURE_INCOMPLETE 3/10")
            self.assertEqual(manifest["published_seeds"], [11, 12, 13])
            self.assertFalse((out_inc / "COMPLETE").exists())
            self.assertTrue((out_inc / "INCOMPLETE").is_file())
            self.assertIn("FIXTURE_INCOMPLETE 3/10", (out_inc / "summary.csv").read_text(encoding="utf-8"))
            self.assertIn("FIXTURE_INCOMPLETE 3/10", (out_inc / "summary.md").read_text(encoding="utf-8"))
            self.assertEqual(
                manifest["verdicts"]["A11:legacy"]["gates"]["N1"], lge.VERDICT_UNEVALUATED_INCOMPLETE
            )
            self.assertFalse(manifest["verdicts"]["A11:legacy"]["passed"])

        # 4. k < 2 complete blocks -> refused even with allow_incomplete=True.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            work_root = root / "work"
            folds = _seed_synthetic_checkpoints(
                work_root, sub_reg, lgs.CONFIRM_SEEDS, skip_predicate=lambda u: u.seed > 11
            )
            with self.assertRaises(lge.PublishError) as ctx:
                lge.publish(
                    work_root,
                    root / "out_insuff",
                    seeds=lgs.CONFIRM_SEEDS,
                    registry=sub_reg,
                    fold_cache=folds,
                    n_train=_B_TINY,
                    n_test=_N_TEST_TINY,
                    allow_incomplete=True,
                )
            self.assertIn("insufficient", str(ctx.exception).lower())

    def test_class_merge_refuses_mixed_machine_classes(self) -> None:
        sub_reg = tuple(lgm.cell_spec(n) for n in ("A00", "R1"))
        mc_a = lge.detect_machine_class()
        mc_b = replace(mc_a, cpu_model=f"{mc_a.cpu_model}-other")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            work_root = root / "work"
            folds_a = _seed_synthetic_checkpoints(work_root, sub_reg, (5,), mc=mc_a)
            folds_b = _seed_synthetic_checkpoints(work_root, sub_reg, (6,), mc=mc_b)
            with self.assertRaises(lge.PublishError) as ctx:
                lge.publish(
                    work_root,
                    root / "out_mixed",
                    seeds=lgs.DEV_SEEDS,
                    registry=sub_reg,
                    fold_cache={**folds_a, **folds_b},
                    n_train=_B_TINY,
                    n_test=_N_TEST_TINY,
                )
            self.assertIn("machine class", str(ctx.exception).lower())

    def test_publish_refuses_missing_and_corrupt_inner_checkpoints_separately(self) -> None:
        sub_reg = tuple(lgm.cell_spec(n) for n in ("A00", "A0M"))
        units = lge.enumerate_t1_work_units(
            lgs.DEV_SEEDS, registry=sub_reg, batch="all", n_train=_B_TINY, n_test=_N_TEST_TINY
        )
        mc_id = lge.machine_class_id(lge.detect_machine_class())
        inner_unit = next(u for u in units if u.kind == "inner" and u.cell == "A0M" and u.inner_split == 0)
        d_inner = lge.key_digest(inner_unit, mc_id)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            work_base = root / "work_base"
            folds = _seed_synthetic_checkpoints(work_base, sub_reg, lgs.DEV_SEEDS)

            # 1. Deleting an inner checkpoint after A0M derived row commits must fail publish.
            work_del = root / "work_del"
            shutil.copytree(work_base, work_del)
            shutil.rmtree(lge.checkpoint_dir(work_del, d_inner))
            with self.assertRaises(lge.PublishError):
                lge.publish(
                    work_del,
                    root / "out_del",
                    seeds=lgs.DEV_SEEDS,
                    registry=sub_reg,
                    fold_cache=folds,
                    n_train=_B_TINY,
                    n_test=_N_TEST_TINY,
                )

            # 2. Corrupting an inner checkpoint after A0M derived row commits must fail publish.
            work_corrupt = root / "work_corrupt"
            shutil.copytree(work_base, work_corrupt)
            (lge.checkpoint_dir(work_corrupt, d_inner) / "arrays.npz").write_bytes(b"corrupt")
            with self.assertRaises(lge.PublishError) as ctx:
                lge.publish(
                    work_corrupt,
                    root / "out_corrupt",
                    seeds=lgs.DEV_SEEDS,
                    registry=sub_reg,
                    fold_cache=folds,
                    n_train=_B_TINY,
                    n_test=_N_TEST_TINY,
                )
            self.assertIn(d_inner, str(ctx.exception))

    def test_reduced_registry_gets_fixture_status_not_official_complete(self) -> None:
        sub_reg = tuple(lgm.cell_spec(n) for n in ("A00", "A01", "A11"))
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            work_root = root / "work"
            folds = _seed_synthetic_checkpoints(work_root, sub_reg, lgs.CONFIRM_SEEDS)
            out_dir = root / "out_sub"
            manifest = lge.publish(
                work_root,
                out_dir,
                seeds=lgs.CONFIRM_SEEDS,
                registry=sub_reg,
                fold_cache=folds,
                n_train=_B_TINY,
                n_test=_N_TEST_TINY,
            )
            self.assertNotEqual(manifest["publication_status"], "COMPLETE")
            self.assertEqual(manifest["publication_status"], "FIXTURE_COMPLETE")
            self.assertFalse((out_dir / "COMPLETE").exists())
            self.assertTrue((out_dir / "FIXTURE_COMPLETE").is_file())

    def test_publish_rejects_wrong_row_fold_sha256_even_when_y_test_matches(self) -> None:
        sub_reg = tuple(lgm.cell_spec(n) for n in ("A00", "A11"))
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            work_root = root / "work"
            folds = _seed_synthetic_checkpoints(work_root, sub_reg, lgs.DEV_SEEDS)
            # Rewrite every row on one fold to a common bogus fold_sha256 while keeping y_test intact.
            # Test _verify_staged_row_arrays directly against staged rows so it catches it pre-rename.
            out_dir = root / "out_ok"
            lge.publish(
                work_root,
                out_dir,
                seeds=lgs.DEV_SEEDS,
                registry=sub_reg,
                fold_cache=folds,
                n_train=_B_TINY,
                n_test=_N_TEST_TINY,
            )
            with (out_dir / "folds.csv").open("r", encoding="utf-8", newline="") as fh:
                fold_by_id = {
                    (r["generator"], r["regime"], int(r["seed"])): r for r in csv.DictReader(fh)
                }
            with (out_dir / "rows.csv").open("r", encoding="utf-8", newline="") as fh:
                rows = list(csv.DictReader(fh))
                cols = list(rows[0].keys())
            for r in rows:
                if r["generator"] == "known1hop" and r["regime"] == "strong" and int(r["seed"]) == 5:
                    r["fold_sha256"] = "9" * 64
            with (out_dir / "rows.csv").open("w", encoding="utf-8", newline="") as fh:
                w = csv.DictWriter(fh, fieldnames=cols, lineterminator="\n")
                w.writeheader()
                w.writerows(rows)
            with self.assertRaises(lge.PublishError):
                lge._reload_and_verify_staged(out_dir, fold_by_id)

    def test_publish_asserts_identity_pairs_g20_a00_and_empty_candidate_pairs(self) -> None:
        # 1. G20 vs A00 on twohop diverging while each row's metrics stay internally consistent.
        sub_reg = tuple(lgm.cell_spec(n) for n in ("A00", "G00", "G20", "G10", "G01", "G11"))
        mc = lge.detect_machine_class()
        mc_id = lge.machine_class_id(mc)
        reg_sha = lgm.registry_sha256(sub_reg)
        app_sha = lge.applicability_sha256(lge.build_applicability(sub_reg))
        s_hashes = lge.script_source_hashes()

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            work_root = root / "work"
            folds = _seed_synthetic_checkpoints(work_root, sub_reg, lgs.DEV_SEEDS)
            # Re-commit G20 on twohop strong seed 5 with a distinct prediction and matching metrics.
            g20_unit = next(
                u
                for u in lge.enumerate_t1_work_units(
                    lgs.DEV_SEEDS, registry=sub_reg, n_train=_B_TINY, n_test=_N_TEST_TINY
                )
                if u.cell == "G20" and u.generator == "twohop" and u.regime == "strong" and u.seed == 5 and u.cut == "full"
            )
            cdir = lge.checkpoint_dir(work_root, lge.key_digest(g20_unit, mc_id))
            res = lge.load_checkpoint_result(cdir)
            assert res.pred_raw is not None
            alt_pred = (res.pred_raw + 0.05).astype(np.float64)
            m = lge._score_metrics(
                lge._ScoreInputs(res.regime, res.y_test, res.pred_ols_start, res.pred_oracle, alt_pred, alt_pred)
            )
            alt_res = replace(
                res,
                pred_raw=alt_pred,
                pred_calibrated=alt_pred.copy(),
                mse_raw=m.mse_raw,
                mse_calibrated=m.mse_calibrated,
                ratio=m.ratio,
                ratio_calibrated=m.ratio_calibrated,
                share=m.share,
                share_calibrated=m.share_calibrated,
            )
            lge._stage_and_commit_checkpoint(cdir, g20_unit, alt_res, mc, (reg_sha, app_sha, s_hashes, None))
            with self.assertRaises(lge.PublishError):
                lge.publish(
                    work_root,
                    root / "out_g20",
                    seeds=lgs.DEV_SEEDS,
                    registry=sub_reg,
                    fold_cache=folds,
                    n_train=_B_TINY,
                    n_test=_N_TEST_TINY,
                )

        # 2. G10 vs G00 on an empty-candidate screened fold diverging must also fail publish.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            work_root = root / "work"
            folds = _seed_synthetic_checkpoints(work_root, sub_reg, lgs.CONFIRM_SEEDS)
            empty_fk = next(
                fk
                for fk, f in folds.items()
                if fk[1] == "screened" and lge._candidate_tier_empty(lge.fold_metadata_row(f, fk[0]))
            )
            g10_unit = next(
                u
                for u in lge.enumerate_t1_work_units(
                    lgs.CONFIRM_SEEDS, registry=sub_reg, n_train=_B_TINY, n_test=_N_TEST_TINY
                )
                if u.cell == "G10"
                and u.generator == "screened"
                and u.regime == empty_fk[2]
                and u.seed == empty_fk[0]
                and u.cut == "full"
            )
            cdir = lge.checkpoint_dir(work_root, lge.key_digest(g10_unit, mc_id))
            res = lge.load_checkpoint_result(cdir)
            assert res.pred_raw is not None
            alt_pred = (res.pred_raw + 0.05).astype(np.float64)
            m = lge._score_metrics(
                lge._ScoreInputs(res.regime, res.y_test, res.pred_ols_start, res.pred_oracle, alt_pred, alt_pred)
            )
            alt_res = replace(
                res,
                pred_raw=alt_pred,
                pred_calibrated=alt_pred.copy(),
                mse_raw=m.mse_raw,
                mse_calibrated=m.mse_calibrated,
                ratio=m.ratio,
                ratio_calibrated=m.ratio_calibrated,
                share=m.share,
                share_calibrated=m.share_calibrated,
            )
            lge._stage_and_commit_checkpoint(cdir, g10_unit, alt_res, mc, (reg_sha, app_sha, s_hashes, None))
            with self.assertRaises(lge.PublishError):
                lge.publish(
                    work_root,
                    root / "out_g10",
                    seeds=lgs.CONFIRM_SEEDS,
                    registry=sub_reg,
                    fold_cache=folds,
                    n_train=_B_TINY,
                    n_test=_N_TEST_TINY,
                )

        # 3. Identity pair status mismatch (G20 failed while A00 ok on twohop) must fail publish.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            work_root = root / "work"
            folds = _seed_synthetic_checkpoints(
                work_root,
                sub_reg,
                lgs.DEV_SEEDS,
                failed_cell=(5, "twohop", "strong", "G20", "full"),
            )
            with self.assertRaisesRegex(lge.PublishError, "identity pair"):
                lge.publish(
                    work_root,
                    root / "out_g20_status",
                    seeds=lgs.DEV_SEEDS,
                    registry=sub_reg,
                    fold_cache=folds,
                    n_train=_B_TINY,
                    n_test=_N_TEST_TINY,
                )

    def test_scan_work_machine_classes_ignores_dot_directories(self) -> None:
        sub_reg = tuple(lgm.cell_spec(n) for n in ("A00", "R1"))
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            work_root = root / "work"
            folds = _seed_synthetic_checkpoints(work_root, sub_reg, lgs.DEV_SEEDS)
            for debris in (
                work_root / "checkpoints" / "aa" / ".tmp-deadbeef-1-abcd1234",
                work_root / "checkpoints" / "aa" / ".stale-deadbeef-1-abcd1234",
            ):
                debris.mkdir(parents=True, exist_ok=True)
                (debris / "meta.json").write_text("{partial json", encoding="utf-8")
            manifest = lge.publish(
                work_root,
                root / "out_ok",
                seeds=lgs.DEV_SEEDS,
                registry=sub_reg,
                fold_cache=folds,
                n_train=_B_TINY,
                n_test=_N_TEST_TINY,
            )
            self.assertEqual(manifest["published_seeds"], list(lgs.DEV_SEEDS))

    def test_evaluate_gates_raises_when_default_registry_cell_missing(self) -> None:
        rows = _build_cell_rows(("A00", "A11"))
        with self.assertRaises(ValueError):
            lge.evaluate_gates(rows)

    def test_workers_retry_held_and_deferred_and_cli_exits_nonzero_with_unresolved_keys(self) -> None:
        sub_reg = tuple(lgm.cell_spec(n) for n in ("A00", "A0M"))
        all_units = [
            u
            for u in lge.enumerate_t1_work_units(
                (5,), registry=sub_reg, n_train=_B_TINY, n_test=_N_TEST_TINY, cfg=_TINY_CFG
            )
            if u.generator == "known1hop" and u.regime == "strong"
        ]
        # 1. Depth-3 chain in reverse order: A0M NC1 -> A0M full -> (A00 full, A00 NC1, 5 inners) must all resolve.
        chain = [
            next(u for u in all_units if u.cell == "A0M" and u.cut == "NC1"),
            next(u for u in all_units if u.cell == "A0M" and u.cut == "full" and u.kind == "derived"),
            next(u for u in all_units if u.cell == "A00" and u.kind == "cut" and u.cut == "NC1"),
            next(u for u in all_units if u.cell == "A00" and u.kind == "full"),
            *[u for u in all_units if u.cell == "A0M" and u.kind == "inner"],
        ]
        with tempfile.TemporaryDirectory() as tmp:
            work_root = Path(tmp)
            summary = lge.run_work_units(
                chain, work_root, registry=sub_reg, cfg=_TINY_CFG, n_test=_N_TEST_TINY
            )
            self.assertEqual(summary.deferred, 0)
            self.assertEqual(summary.executed, len(chain))

        # 2. Held key released after sibling runs is retried and completes on pass 2.
        u1 = next(u for u in all_units if u.cell == "A00" and u.kind == "full")
        u2 = next(u for u in all_units if u.cell == "A00" and u.kind == "cut" and u.cut == "NC1")
        with tempfile.TemporaryDirectory() as tmp:
            work_root = Path(tmp)
            orig_run = lge._run_one_unit
            held_once = False

            def _hold_first_then_release(env: object, unit: lge.WorkUnit) -> tuple[str, str | None]:
                nonlocal held_once
                if unit == u1 and not held_once:
                    held_once = True
                    return "skipped_held", None
                return orig_run(env, unit)  # type: ignore[arg-type]

            with mock.patch.object(lge, "_run_one_unit", side_effect=_hold_first_then_release):
                s_retry = lge.run_work_units(
                    [u1, u2], work_root, registry=sub_reg, cfg=_TINY_CFG, n_test=_N_TEST_TINY
                )
            self.assertEqual(s_retry.executed, 2)
            self.assertEqual(s_retry.deferred, 0)

        # 3. CLI returns nonzero and lists unresolved keys when a derived unit lacks its prerequisite.
        mc1_unit = next(
            u
            for u in lge.enumerate_t1_work_units((5,), registry=sub_reg, n_train=_B_TINY, n_test=_N_TEST_TINY, cfg=_TINY_CFG)
            if u.generator == "known1hop" and u.regime == "strong" and u.cell == "MC1"
        )
        with tempfile.TemporaryDirectory() as tmp:
            work_root = Path(tmp)
            stderr_buf = io.StringIO()
            with (
                mock.patch.object(lge, "enumerate_t1_work_units", return_value=(mc1_unit,)),
                mock.patch.object(sys, "stderr", stderr_buf),
            ):
                rc = lge.main(["--experiment", "matrix", "--seeds", "dev", "--out", str(work_root)])
            self.assertNotEqual(rc, 0)
            self.assertIn("unresolved", stderr_buf.getvalue().lower())

    def test_closed_form_ridge_numerical_error_commits_failed_row_and_continues(self) -> None:
        sub_reg = tuple(lgm.cell_spec(n) for n in ("A00", "R1"))
        units = [
            u
            for u in lge.enumerate_t1_work_units(
                (5,), registry=sub_reg, n_train=_B_TINY, n_test=_N_TEST_TINY, cfg=_TINY_CFG
            )
            if u.generator == "known1hop"
            and u.regime == "strong"
            and ((u.cell == "R1" and u.kind == "derived") or (u.cell == "PC3" and u.kind == "derived") or (u.cell == "A00" and u.kind == "full"))
        ]
        # Order R1 and PC3 BEFORE A00 so any unhandled ridge exception would abort before A00 runs.
        ordered = [
            next(u for u in units if u.cell == "R1"),
            next(u for u in units if u.cell == "PC3"),
            next(u for u in units if u.cell == "A00"),
        ]
        orig_ridge = lge.leak.fit_ridge_loocv
        ridge_calls = 0

        def _failing_ridge(*args: object, **kwargs: object) -> object:
            nonlocal ridge_calls
            ridge_calls += 1
            if ridge_calls <= 2:
                raise np.linalg.LinAlgError("SVD did not converge")
            return orig_ridge(*args, **kwargs)  # type: ignore[arg-type]

        with tempfile.TemporaryDirectory() as tmp:
            work_root = Path(tmp)
            with mock.patch.object(lge.leak, "fit_ridge_loocv", side_effect=_failing_ridge):
                summary = lge.run_work_units(
                    ordered, work_root, registry=sub_reg, cfg=_TINY_CFG, n_test=_N_TEST_TINY
                )
            self.assertEqual(summary.executed, 3)
            self.assertEqual(summary.corrupt, ())
            mc_id = lge.machine_class_id(lge.detect_machine_class())
            r1_res = lge.load_checkpoint_result(lge.checkpoint_dir(work_root, lge.key_digest(ordered[0], mc_id)))
            pc3_res = lge.load_checkpoint_result(lge.checkpoint_dir(work_root, lge.key_digest(ordered[1], mc_id)))
            a00_res = lge.load_checkpoint_result(lge.checkpoint_dir(work_root, lge.key_digest(ordered[2], mc_id)))
            for failed in (r1_res, pc3_res):
                self.assertEqual(failed.status, "failed_error")
                self.assertEqual(failed.error_type, "LinAlgError")
                self.assertIsNone(failed.pred_raw)
                self.assertIsNone(failed.pred_calibrated)
                self.assertEqual(len(failed.y_test), _N_TEST_TINY)
                self.assertEqual(len(failed.pred_ols_start), _N_TEST_TINY)
                self.assertEqual(len(failed.pred_oracle), _N_TEST_TINY)
            self.assertEqual(a00_res.status, "ok")

    def test_cli_publish_subcommand_invokes_publish_with_configured_machine_class(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            work_root = root / "work"
            out_dir = root / "bundle"
            called: dict[str, object] = {}

            def _fake_publish(w: Path, o: Path, **kw: object) -> dict[str, object]:
                called["work"] = w
                called["out"] = o
                called["kwargs"] = kw
                return {}

            with mock.patch.object(lge, "publish", side_effect=_fake_publish):
                rc = lge.main([
                    "--experiment",
                    "publish",
                    "--work",
                    str(work_root),
                    "--out",
                    str(out_dir),
                    "--seeds",
                    "dev",
                ])
            self.assertEqual(rc, 0)
            self.assertEqual(called["work"], work_root)
            self.assertEqual(called["out"], out_dir)
            mc = called["kwargs"]["machine_class"]  # type: ignore[index]
            self.assertEqual(mc.thread_count, 1)

    def test_inspect_and_publish_stream_one_fold_at_a_time(self) -> None:
        sub_reg = tuple(lgm.cell_spec(n) for n in ("A00", "A0M"))
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            work_root = root / "work"
            _seed_synthetic_checkpoints(work_root, sub_reg, lgs.DEV_SEEDS)
            units = lge.enumerate_t1_work_units(
                lgs.DEV_SEEDS, registry=sub_reg, batch="all", n_train=_B_TINY, n_test=_N_TEST_TINY
            )

            orig_outer = lge.make_fold_for
            orig_inner = lge.make_xfit_inner_fold

            def _run_tracked(fn: object) -> tuple[int, int, int]:
                outer_refs: list[weakref.ref[lgs.GraphFold]] = []
                inner_refs: list[weakref.ref[lgs.GraphFold]] = []
                peak_outer = 0
                peak_inner = 0
                outer_calls = 0

                def _track_outer(*args: object, **kwargs: object) -> lgs.GraphFold:
                    nonlocal peak_outer, outer_calls
                    gc.collect()
                    live = sum(1 for r in outer_refs if r() is not None)
                    peak_outer = max(peak_outer, live)
                    outer_calls += 1
                    f = orig_outer(*args, **kwargs)  # type: ignore[arg-type]
                    outer_refs.append(weakref.ref(f))
                    return f

                def _track_inner(*args: object, **kwargs: object) -> lgs.GraphFold:
                    nonlocal peak_inner
                    gc.collect()
                    live = sum(1 for r in inner_refs if r() is not None)
                    peak_inner = max(peak_inner, live)
                    f = orig_inner(*args, **kwargs)  # type: ignore[arg-type]
                    inner_refs.append(weakref.ref(f))
                    return f

                with (
                    mock.patch.object(lge, "make_fold_for", new=_track_outer),
                    mock.patch.object(lge, "make_xfit_inner_fold", new=_track_inner),
                ):
                    fn()  # type: ignore[operator]
                gc.collect()
                self.assertEqual(sum(1 for r in outer_refs if r() is not None), 0)
                self.assertEqual(sum(1 for r in inner_refs if r() is not None), 0)
                return peak_outer, peak_inner, outer_calls

            p_out_i, p_in_i, calls_i = _run_tracked(
                lambda: lge.inspect_checkpoints(units, work_root, registry=sub_reg)
            )
            self.assertLessEqual(p_out_i, 1, f"inspect_checkpoints retained {p_out_i} live outer folds")
            self.assertEqual(p_in_i, 0, f"inspect_checkpoints retained {p_in_i} live inner folds")
            self.assertEqual(calls_i, 24)

            p_out_p, p_in_p, calls_p = _run_tracked(
                lambda: lge.publish(
                    work_root,
                    root / "out_stream",
                    seeds=lgs.DEV_SEEDS,
                    registry=sub_reg,
                    n_train=_B_TINY,
                    n_test=_N_TEST_TINY,
                )
            )
            self.assertLessEqual(p_out_p, 1, f"publish retained {p_out_p} live outer folds")
            self.assertEqual(p_in_p, 0, f"publish retained {p_in_p} live inner folds")
            self.assertEqual(calls_p, 24)

    def test_full_registry_tiny_fixture_is_not_official_and_prod_dims_are_official(self) -> None:
        alt_reg = tuple(
            replace(s, options=(("heads", 3),)) if s.name == "S-h2" else s
            for s in lgm.REGISTRY
        )
        self.assertTrue(lge._is_official_t1_config(lgm.REGISTRY, syn.B, syn.N_TEST, syn.DEFAULT_FIT_CONFIG))
        self.assertFalse(lge._is_official_t1_config(lgm.REGISTRY, _B_TINY, syn.N_TEST, syn.DEFAULT_FIT_CONFIG))
        self.assertFalse(lge._is_official_t1_config(lgm.REGISTRY, syn.B, _N_TEST_TINY, syn.DEFAULT_FIT_CONFIG))
        self.assertFalse(lge._is_official_t1_config(lgm.REGISTRY, syn.B, syn.N_TEST, _TINY_CFG))
        self.assertFalse(lge._is_official_t1_config(alt_reg, syn.B, syn.N_TEST, syn.DEFAULT_FIT_CONFIG))

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # 1. Full 29-cell registry with tiny dimensions must get FIXTURE_DEV_COMPLETE (never DEV_COMPLETE).
            work_tiny = root / "work_tiny"
            folds_tiny = _seed_synthetic_checkpoints(work_tiny, lgm.REGISTRY, lgs.DEV_SEEDS)
            out_tiny = root / "out_tiny"
            m_tiny = lge.publish(
                work_tiny,
                out_tiny,
                seeds=lgs.DEV_SEEDS,
                registry=lgm.REGISTRY,
                fold_cache=folds_tiny,
                n_train=_B_TINY,
                n_test=_N_TEST_TINY,
            )
            self.assertEqual(m_tiny["publication_status"], "FIXTURE_DEV_COMPLETE")
            self.assertEqual(m_tiny["n_train"], _B_TINY)
            self.assertEqual(m_tiny["n_test"], _N_TEST_TINY)
            self.assertEqual(m_tiny["fit_config"], asdict(syn.DEFAULT_FIT_CONFIG))
            self.assertTrue((out_tiny / "FIXTURE_COMPLETE").is_file())
            self.assertFalse((out_tiny / "COMPLETE").exists())

            # 2. Same 29 names with one altered option gets FIXTURE_DEV_COMPLETE even when dims match syn.B/N_TEST.
            work_alt = root / "work_alt"
            _seed_synthetic_checkpoints(work_alt, alt_reg, lgs.DEV_SEEDS, folds_override=folds_tiny)
            out_alt = root / "out_alt"
            with mock.patch.object(syn, "B", _B_TINY), mock.patch.object(syn, "N_TEST", _N_TEST_TINY):
                m_alt = lge.publish(
                    work_alt,
                    out_alt,
                    seeds=lgs.DEV_SEEDS,
                    registry=alt_reg,
                    fold_cache=folds_tiny,
                    n_train=_B_TINY,
                    n_test=_N_TEST_TINY,
                    cfg=syn.DEFAULT_FIT_CONFIG,
                )
                # 3. Canonical 29-cell registry matching production dims & DEFAULT_FIT_CONFIG gets official DEV_COMPLETE.
                out_prod = root / "out_prod"
                m_prod = lge.publish(
                    work_tiny,
                    out_prod,
                    seeds=lgs.DEV_SEEDS,
                    registry=lgm.REGISTRY,
                    fold_cache=folds_tiny,
                    n_train=_B_TINY,
                    n_test=_N_TEST_TINY,
                    cfg=syn.DEFAULT_FIT_CONFIG,
                )
            self.assertEqual(m_alt["publication_status"], "FIXTURE_DEV_COMPLETE")
            self.assertTrue((out_alt / "FIXTURE_COMPLETE").is_file())
            self.assertEqual(m_prod["publication_status"], "DEV_COMPLETE")
            self.assertTrue((out_prod / "COMPLETE").is_file())
            self.assertFalse((out_prod / "FIXTURE_COMPLETE").exists())

    def test_prefit_fold_record_missing_fails_publish_and_stale_code_record_refreshes(self) -> None:
        sub_reg = tuple(lgm.cell_spec(n) for n in ("A00", "R1"))
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            work_root = root / "work"
            folds = _seed_synthetic_checkpoints(work_root, sub_reg, lgs.DEV_SEEDS)

            # 1. Deleting a pre-fit fold record must fail publish (no silent regeneration bypass).
            rec = lge._fold_record_path(work_root, "known1hop", "strong", 5, (_B_TINY, _N_TEST_TINY))
            self.assertTrue(rec.is_file())
            orig_bytes = rec.read_bytes()
            rec.unlink()
            with self.assertRaisesRegex(lge.PublishError, "pre-fit fold record"):
                lge.publish(
                    work_root,
                    root / "out_missing",
                    seeds=lgs.DEV_SEEDS,
                    registry=sub_reg,
                    fold_cache=folds,
                    n_train=_B_TINY,
                    n_test=_N_TEST_TINY,
                )

            # 2. A stale record from outdated script_hashes is refused by publish until refreshed by run_work_units.
            rec.write_text(
                json.dumps({"schema_version": 1, "script_hashes": {"lg_synthetic.py": "0" * 64}, "row": {}}),
                encoding="utf-8",
            )
            with self.assertRaisesRegex(lge.PublishError, "pre-fit fold record"):
                lge.publish(
                    work_root,
                    root / "out_stale",
                    seeds=lgs.DEV_SEEDS,
                    registry=sub_reg,
                    fold_cache=folds,
                    n_train=_B_TINY,
                    n_test=_N_TEST_TINY,
                )

            # Re-running a unit on that fold refreshes the stale record for current script_hashes.
            u_r1 = next(
                u
                for u in lge.enumerate_t1_work_units(
                    (5,), registry=sub_reg, n_train=_B_TINY, n_test=_N_TEST_TINY
                )
                if u.generator == "known1hop" and u.regime == "strong" and u.cell == "R1"
            )
            lge.run_work_units([u_r1], work_root, registry=sub_reg, fold_cache=dict(folds))
            self.assertEqual(rec.read_bytes(), orig_bytes)
            manifest = lge.publish(
                work_root,
                root / "out_refreshed",
                seeds=lgs.DEV_SEEDS,
                registry=sub_reg,
                fold_cache=folds,
                n_train=_B_TINY,
                n_test=_N_TEST_TINY,
            )
            self.assertEqual(manifest["publication_status"], "FIXTURE_DEV_COMPLETE")

    def test_publish_rejects_missing_required_diag_before_rename(self) -> None:
        sub_reg = tuple(lgm.cell_spec(n) for n in ("A00", "A0M"))
        mc = lge.detect_machine_class()
        mc_id = lge.machine_class_id(mc)
        reg_sha = lgm.registry_sha256(sub_reg)
        app_sha = lge.applicability_sha256(lge.build_applicability(sub_reg))
        s_hashes = lge.script_source_hashes()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            work_root = root / "work"
            folds = _seed_synthetic_checkpoints(work_root, sub_reg, lgs.DEV_SEEDS)
            a0m_unit = next(
                u
                for u in lge.enumerate_t1_work_units(
                    lgs.DEV_SEEDS, registry=sub_reg, n_train=_B_TINY, n_test=_N_TEST_TINY
                )
                if u.cell == "A0M" and u.kind == "derived" and u.cut == "full" and u.seed == 5
            )
            cdir = lge.checkpoint_dir(work_root, lge.key_digest(a0m_unit, mc_id))
            res = lge.load_checkpoint_result(cdir)
            bad_res = replace(res, diag_c=None)
            lge._stage_and_commit_checkpoint(cdir, a0m_unit, bad_res, mc, (reg_sha, app_sha, s_hashes, None))
            out_dir = root / "out_bad_diag"
            with self.assertRaisesRegex(lge.PublishError, "diag_c"):
                lge.publish(
                    work_root,
                    out_dir,
                    seeds=lgs.DEV_SEEDS,
                    registry=sub_reg,
                    fold_cache=folds,
                    n_train=_B_TINY,
                    n_test=_N_TEST_TINY,
                )
            self.assertFalse(out_dir.exists(), "failed staged publish must not leave output directory")


class RegistryWiringWorkUnitTests(unittest.TestCase):
    """Piece 1 (A4 4a): registry-driven work units, T1 byte-identity, A3 builder & readings hook."""

    def test_t1_registry_work_units_are_byte_identical_to_t1_enumerator(self) -> None:
        mc = lge.detect_machine_class(image_id=lge.PINNED_ARM64_IMAGE_ID)
        mc_id = lge.machine_class_id(mc)
        legacy_units = lge.enumerate_t1_work_units((5,))
        reg_units = lge.enumerate_tier_work_units("T1", (5,))
        self.assertEqual(len(reg_units), len(legacy_units))
        for u_reg, u_leg in zip(reg_units, legacy_units, strict=True):
            self.assertEqual(u_reg, u_leg)
            self.assertEqual(lge.fit_key_digest(u_reg), lge.fit_key_digest(u_leg))
            self.assertEqual(lge.execution_id_digest(u_reg), lge.execution_id_digest(u_leg))
            self.assertEqual(lge.key_digest(u_reg, mc_id), lge.key_digest(u_leg, mc_id))
        repeats = [u for u in reg_units if u.repeat == 1]
        self.assertEqual(len(repeats), 3)
        self.assertTrue(all(u.cell == "G20" and u.generator == "twohop" for u in repeats))

    def test_registry_work_units_for_package_tiers_and_non_executable_refusal(self) -> None:
        mc_id = lge.machine_class_id(lge.detect_machine_class(image_id=lge.PINNED_ARM64_IMAGE_ID))
        for bad_tier in ("T2a", "T2b", "T3", "T4a", "T4b", "T4c", "T4d", "A4-Rep"):
            with self.assertRaises(ValueError):
                lge.enumerate_tier_work_units(bad_tier, (5,))

        pkg_h = lge.enumerate_tier_work_units("PkgH", (5,))
        pkg_hb = lge.enumerate_tier_work_units("PkgH-B", (5,))
        pkg_j = lge.enumerate_tier_work_units("PkgJ", (5,))

        self.assertTrue(any(u.kind == "head" and u.cell == "head_only_rjt" for u in pkg_h))
        self.assertTrue(any(u.generator == "nonlin" and u.kind == "head" for u in pkg_h))
        self.assertEqual({u.n_train for u in pkg_hb}, {218, 436})

        rand_units = [
            u
            for u in pkg_j
            if u.generator == "screened"
            and u.regime == "strong"
            and u.edge_token == "rand"
            and u.registry_fit_key != ""
        ]
        by_cfg: dict[str, set[int]] = {}
        digests_by_cfg: dict[str, set[str]] = {}
        for u in rand_units:
            by_cfg.setdefault(u.canonical_cell, set()).add(u.draw)
            digests_by_cfg.setdefault(u.canonical_cell, set()).add(lge.key_digest(u, mc_id))
        self.assertTrue(any(draws == {0, 1, 2} for draws in by_cfg.values()))
        for cfg_key, draws in by_cfg.items():
            self.assertEqual(len(digests_by_cfg[cfg_key]), len(draws))

    def test_package_cell_fits_with_a3_builder_nonlin_rjt_head_and_readings_hook(self) -> None:
        cfg = _TINY_CFG
        mc = lge.detect_machine_class(image_id=lge.PINNED_ARM64_IMAGE_ID)
        hstar_unit = lge.work_unit_for_fit_key(
            lgr.FitKey(
                24,
                "nonlin",
                "strong",
                "full",
                ".".join(lgr.canonicalize(lgr.HSTAR)[k] for k in lgr.FACTOR_ORDER if k != "G"),
                "t",
                0,
                -1,
                0,
            ),
            seed=5,
            levels=lgr.HSTAR,
        )
        v1_unit = lge.work_unit_for_fit_key(
            lgr.FitKey(
                24,
                "nonlin",
                "strong",
                "full",
                ".".join(lgr.V1[k] for k in lgr.FACTOR_ORDER if k != "G"),
                "c",
                0,
                -1,
                0,
            ),
            seed=5,
            levels=lgr.V1,
        )
        rjt_head = lge.work_unit_for_fit_key(
            lgr.FitKey(24, "nonlin", "strong", "head", "rjt", "-", 0, -1, 0),
            seed=5,
        )

        hook_calls: list[str] = []

        def _fake_readings_hook(ctx: lge.ReadingHookContext) -> dict[str, object]:
            hook_calls.append(ctx.spec.name)
            return {"probe_dummy": float(ctx.result.mse_raw or 0.0)}

        with tempfile.TemporaryDirectory() as td:
            work = Path(td) / "work"
            summary = lge.run_work_units(
                (hstar_unit, v1_unit, rjt_head),
                work,
                cfg=cfg,
                n_test=16,
                machine_class=mc,
                readings_hook=_fake_readings_hook,
            )
            self.assertEqual(summary.executed, 3)
            self.assertEqual(summary.corrupt, ())
            self.assertEqual(len(hook_calls), 3)

            mc_id = lge.machine_class_id(mc)
            h_dir = lge.checkpoint_dir(work, lge.key_digest(hstar_unit, mc_id, cfg=cfg, n_test=16))
            v_dir = lge.checkpoint_dir(work, lge.key_digest(v1_unit, mc_id, cfg=cfg, n_test=16))
            h_res = lge.load_checkpoint_result(h_dir)
            v_res = lge.load_checkpoint_result(v_dir)
            self.assertEqual(h_res.status, "ok")
            self.assertEqual(v_res.status, "ok")
            np.testing.assert_array_equal(h_res.pred_ols_start, v_res.pred_ols_start)
            self.assertTrue((h_dir / "readings.json").is_file())
            saved_r = json.loads((h_dir / "readings.json").read_text(encoding="utf-8"))
            self.assertIn("probe_dummy", saved_r)

    def test_package_effective_key_collapses_ea_ew_and_s_and_is_order_independent(self) -> None:
        cfg = syn.FitConfig(epochs=1, lr=3e-3, hidden=16, dropout=0.0)
        mc = lge.detect_machine_class(image_id=lge.PINNED_ARM64_IMAGE_ID)
        mc_id = lge.machine_class_id(mc)
        h_named = lgr.package_h_named_cells()
        hstar_e0 = lgr.canonicalize({**lgr.HSTAR, "EA": "e0"})
        hstar_ew = lgr.canonicalize(h_named["H*.EW=u1"])
        hstar_d32 = lgr.canonicalize(h_named["H*.D=d32"])
        h24_xs = lgr.canonicalize(h_named["H24.xs"])

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            # 1. H* (EA=e1) and H*+EW (EA=e1, EW=u1) on known1hop, twohop, falseedge:
            #    must collapse to EA=e0, EW=u0, fit with status=='ok', and be bit-identical to EA=e0
            #    regardless of whether levels= is passed or None.
            for gen in ("known1hop", "twohop", "falseedge"):
                pair_h = lgr.cell_fit_keys(lgr.HSTAR, gen, "strong", sample_size=syn.B)
                pair_ew = lgr.cell_fit_keys(hstar_ew, gen, "strong", sample_size=syn.B)
                assert pair_h is not None and pair_ew is not None
                fk = pair_h[0][0]
                self.assertEqual(fk, pair_ew[0][0])

                u_explicit = lge.work_unit_for_fit_key(fk, 5, levels=lgr.HSTAR)
                u_from_key = lge.work_unit_for_fit_key(fk, 5)
                u_e0 = lge.work_unit_for_fit_key(fk, 5, levels=hstar_e0)
                u_ew = lge.work_unit_for_fit_key(fk, 5, levels=hstar_ew)
                self.assertEqual(u_explicit, u_from_key)
                self.assertEqual(u_explicit, u_e0)
                self.assertEqual(u_explicit, u_ew)

                w_a = root / f"w_{gen}_exp"
                w_b = root / f"w_{gen}_key"
                lge.run_work_units((u_explicit,), w_a, cfg=cfg, n_test=16, machine_class=mc, readings_hook=None)
                lge.run_work_units((u_from_key,), w_b, cfg=cfg, n_test=16, machine_class=mc, readings_hook=None)
                d = lge.key_digest(u_explicit, mc_id, cfg=cfg, n_test=16)
                r_a = lge.load_checkpoint_result(lge.checkpoint_dir(w_a, d))
                r_b = lge.load_checkpoint_result(lge.checkpoint_dir(w_b, d))
                self.assertEqual(r_a.status, "ok", msg=f"{gen}: {r_a.error_type}")
                self.assertEqual(r_a.init_sha, r_b.init_sha)
                self.assertEqual(r_a.trained_sha, r_b.trained_sha)
                assert r_a.pred_raw is not None and r_b.pred_raw is not None
                np.testing.assert_array_equal(r_a.pred_raw, r_b.pred_raw)

            # 2. Sol's repro: H*.D=d32 on known1hop (EA=e1 -> e0, B=b2 active) built with explicit
            #    levels vs key-only must have identical init_sha, trained_sha, and pred_raw.
            pair_d32 = lgr.cell_fit_keys(hstar_d32, "known1hop", "strong", sample_size=syn.B)
            assert pair_d32 is not None
            fk_d32 = pair_d32[0][0]
            u_d32_exp = lge.work_unit_for_fit_key(fk_d32, 5, levels=hstar_d32)
            u_d32_key = lge.work_unit_for_fit_key(fk_d32, 5)
            self.assertEqual(u_d32_exp, u_d32_key)
            self.assertEqual(json.loads(u_d32_exp.levels_json)["EA"], "e0")
            w_d1, w_d2 = root / "w_d32_1", root / "w_d32_2"
            lge.run_work_units((u_d32_exp,), w_d1, cfg=cfg, n_test=16, machine_class=mc, readings_hook=None)
            lge.run_work_units((u_d32_key,), w_d2, cfg=cfg, n_test=16, machine_class=mc, readings_hook=None)
            d_d32 = lge.key_digest(u_d32_exp, mc_id, cfg=cfg, n_test=16)
            r_d1 = lge.load_checkpoint_result(lge.checkpoint_dir(w_d1, d_d32))
            r_d2 = lge.load_checkpoint_result(lge.checkpoint_dir(w_d2, d_d32))
            self.assertEqual(r_d1.status, "ok")
            self.assertEqual(r_d1.init_sha, r_d2.init_sha)
            self.assertEqual(r_d1.trained_sha, r_d2.trained_sha)
            assert r_d1.pred_raw is not None and r_d2.pred_raw is not None
            np.testing.assert_array_equal(r_d1.pred_raw, r_d2.pred_raw)

            # 3. H24.xs required full key must build with S=s0, not S=xs.
            pair_xs = lgr.cell_fit_keys(h24_xs, "screened", "strong", sample_size=syn.B)
            assert pair_xs is not None
            fk_xs_full = pair_xs[1][0]
            u_xs_exp = lge.work_unit_for_fit_key(fk_xs_full, 5, levels=h24_xs)
            u_xs_key = lge.work_unit_for_fit_key(fk_xs_full, 5)
            self.assertEqual(u_xs_exp, u_xs_key)
            self.assertEqual(json.loads(u_xs_exp.levels_json)["S"], "s0")


class CrossTierReuseTests(unittest.TestCase):
    """Piece 2 (A4 Finding 1): tier-independent reuse across T1 -> PkgH -> PkgH-B -> PkgJ."""

    def test_shared_fit_executes_once_across_t1_pkgh_pkgj_draws_distinct_and_repeat_runs(self) -> None:
        cfg = syn.FitConfig(epochs=1, lr=3e-3, hidden=16, dropout=0.0)
        mc = lge.detect_machine_class(image_id=lge.PINNED_ARM64_IMAGE_ID)
        mc_id = lge.machine_class_id(mc)

        # G10 on screened strong is shared across T1 (G10), PkgH (v1+G=t), and PkgJ (v1.G=t).
        g10_fk = lgr.FitKey(
            109,
            "screened",
            "strong",
            "full",
            ".".join(lgr.canonicalize(lgr.make_levels(G="t"))[k] for k in lgr.FACTOR_ORDER if k != "G"),
            "t",
            0,
            -1,
            0,
        )
        # v1.AN=rjt on screened strong is shared across PkgH (v1+AN) and PkgJ (v1.AN=rjt).
        rjt_lv = lgr.make_levels(AN="rjt")
        rjt_fk = lgr.FitKey(
            109,
            "screened",
            "strong",
            "full",
            ".".join(lgr.canonicalize(rjt_lv)[k] for k in lgr.FACTOR_ORDER if k != "G"),
            "c",
            0,
            -1,
            0,
        )
        hstar_218_fk = lgr.FitKey(
            218,
            "screened",
            "strong",
            "full",
            ".".join(lgr.canonicalize(lgr.HSTAR)[k] for k in lgr.FACTOR_ORDER if k != "G"),
            "t",
            0,
            -1,
            0,
        )
        rand_fks = tuple(
            lgr.FitKey(
                109,
                "screened",
                "strong",
                "full",
                ".".join(lgr.V1[k] for k in lgr.FACTOR_ORDER if k != "G"),
                "rand",
                d,
                -1,
                0,
            )
            for d in range(3)
        )

        self.assertEqual(lge.tier_key_owner(g10_fk), "T1")
        self.assertEqual(lge.tier_key_owner(rjt_fk), "PkgH")
        self.assertEqual(lge.tier_key_owner(hstar_218_fk), "PkgH-B")
        self.assertEqual(lge.tier_key_owner(rand_fks[0]), "PkgJ")

        # Resolve the same shared G10 unit from T1, PkgH, and PkgJ enumerators: identical key_digest.
        t1_units = lge.enumerate_tier_work_units("T1", (5,))
        pkgh_units = lge.enumerate_tier_work_units("PkgH", (5,))
        pkgj_units = lge.enumerate_tier_work_units("PkgJ", (5,))

        u_g10_t1 = next(
            u for u in t1_units if u.cell == "G10" and u.generator == "screened" and u.regime == "strong"
        )
        u_g10_h = next(
            u for u in pkgh_units if lge.key_digest(u, mc_id) == lge.key_digest(u_g10_t1, mc_id)
        )
        u_g10_j = next(
            u for u in pkgj_units if lge.key_digest(u, mc_id) == lge.key_digest(u_g10_t1, mc_id)
        )
        self.assertEqual(u_g10_t1, u_g10_h)
        self.assertEqual(u_g10_t1, u_g10_j)

        # Incremental-only PkgH and PkgJ exclude keys already owned by earlier tiers.
        pkgh_inc_digests = {
            lge.key_digest(u, mc_id)
            for u in lge.enumerate_tier_work_units("PkgH", (5,), incremental_only=True)
        }
        pkgj_inc_digests = {
            lge.key_digest(u, mc_id)
            for u in lge.enumerate_tier_work_units("PkgJ", (5,), incremental_only=True)
        }
        self.assertNotIn(lge.key_digest(u_g10_t1, mc_id), pkgh_inc_digests)
        self.assertNotIn(lge.key_digest(u_g10_t1, mc_id), pkgj_inc_digests)

        u_rjt_h = lge.work_unit_for_fit_key(rjt_fk, 5, levels=rjt_lv)
        u_rjt_j = lge.work_unit_for_fit_key(rjt_fk, 5, levels=rjt_lv)
        self.assertEqual(lge.key_digest(u_rjt_h, mc_id), lge.key_digest(u_rjt_j, mc_id))
        self.assertIn(lge.key_digest(u_rjt_h, mc_id), pkgh_inc_digests)
        self.assertNotIn(lge.key_digest(u_rjt_j, mc_id), pkgj_inc_digests)

        # T1 deliberate repeat: A00 (repeat=0) and G20 (repeat=1) on twohop strong.
        u_a00 = next(
            u for u in t1_units if u.cell == "A00" and u.generator == "twohop" and u.regime == "strong" and u.cut == "full"
        )
        u_g20_rep = next(
            u for u in t1_units if u.cell == "G20" and u.generator == "twohop" and u.regime == "strong" and u.cut == "full"
        )
        self.assertEqual(u_g20_rep.repeat, 1)

        rand_units = tuple(
            lge.work_unit_for_fit_key(fk, 5, levels=lgr.make_levels(G="rand")) for fk in rand_fks
        )
        self.assertEqual(len({lge.key_digest(u, mc_id) for u in rand_units}), 3)

        fit_calls: list[tuple[str, str]] = []
        orig_fit_cell = lge.fit_cell

        def _counting_fit_cell(
            fold: lgs.GraphFold, seed: int, spec: lgm.CellSpec, **kw: object
        ) -> lge.CellResult:
            fit_calls.append((spec.name, fold.generator))
            return orig_fit_cell(fold, seed, spec, **kw)  # type: ignore[arg-type]

        with tempfile.TemporaryDirectory() as td, mock.patch.object(
            lge, "fit_cell", side_effect=_counting_fit_cell
        ):
            work = Path(td) / "work"
            # Run T1 subset (G10 + A00 + G20 repeat) -> 3 executions.
            s_t1 = lge.run_work_units(
                (u_g10_t1, u_a00, u_g20_rep), work, cfg=cfg, n_test=16, machine_class=mc
            )
            self.assertEqual((s_t1.executed, s_t1.skipped_committed), (3, 0))

            # Run PkgH subset (shared G10 + new v1.AN=rjt) -> G10 skipped, rjt executed.
            s_h = lge.run_work_units(
                (u_g10_h, u_rjt_h), work, cfg=cfg, n_test=16, machine_class=mc
            )
            self.assertEqual((s_h.executed, s_h.skipped_committed), (1, 1))

            # Run PkgJ subset (shared G10 + shared v1.AN=rjt + 3 random draws) -> 2 skipped, 3 executed.
            s_j = lge.run_work_units(
                (u_g10_j, u_rjt_j, *rand_units), work, cfg=cfg, n_test=16, machine_class=mc
            )
            self.assertEqual((s_j.executed, s_j.skipped_committed), (3, 2))
            self.assertEqual(len(fit_calls), 7)

            # Verify resolve_checkpoint_for_fit_key authenticates manifest, fold, and machine class.
            resolved_unit, resolved_dir = lge.resolve_checkpoint_for_fit_key(
                work, g10_fk, 5, mc, cfg=cfg, n_test=16
            )
            self.assertEqual(resolved_unit.cell, "G10")
            self.assertTrue((resolved_dir / "meta.json").is_file())

            # Foreign machine class is refused (missing or substituted checkpoint).
            other_mc = replace(mc, cpu_model="Foreign-CPU-Model")
            other_mc_id = lge.machine_class_id(other_mc)
            with self.assertRaises(FileNotFoundError):
                lge.resolve_checkpoint_for_fit_key(work, g10_fk, 5, other_mc, cfg=cfg, n_test=16)
            forged_digest = lge.key_digest(u_g10_t1, other_mc_id, cfg=cfg, n_test=16)
            forged_dir = lge.checkpoint_dir(work, forged_digest)
            forged_dir.parent.mkdir(parents=True, exist_ok=True)
            shutil.copytree(resolved_dir, forged_dir)
            with self.assertRaises(lge.CorruptCheckpointError):
                lge.resolve_checkpoint_for_fit_key(work, g10_fk, 5, other_mc, cfg=cfg, n_test=16)

            # run_workers / inspect_checkpoints validates registry units without stale_registry errors.
            w_summary = lge.run_workers(
                (u_g10_j, u_rjt_j, *rand_units), work, workers=1, cfg=cfg, n_test=16, machine_class=mc
            )
            self.assertEqual((w_summary.executed, w_summary.skipped_committed), (0, 5))
            self.assertEqual(w_summary.corrupt, ())
            self.assertEqual(w_summary.unresolved_keys, ())

            a00_res = lge.load_checkpoint_result(
                lge.checkpoint_dir(work, lge.key_digest(u_a00, mc_id, cfg=cfg, n_test=16))
            )
            g20_res = lge.load_checkpoint_result(
                lge.checkpoint_dir(work, lge.key_digest(u_g20_rep, mc_id, cfg=cfg, n_test=16))
            )
            assert a00_res.pred_raw is not None and g20_res.pred_raw is not None
            np.testing.assert_array_equal(a00_res.pred_raw, g20_res.pred_raw)


def _collect_pkg_fixture_units(
    cells: tuple[lgr.CellEntry, ...],
    seeds: tuple[int, ...],
    mc_id: str,
    n_test: int,
) -> dict[str, lge.WorkUnit]:
    all_units: dict[str, lge.WorkUnit] = {}
    for cell in cells:
        exp = lgr.expand_cell_keys(cell, include_controls=True)
        mv = lgr.matched_v1(cell.levels)
        twin_lv = lgr.canonicalize({**cell.levels, "G": "zero"})
        pairs: list[tuple[lgr.FitKey, dict[str, str] | None]] = [
            (fk.base_key(), dict(cell.levels)) for fk in (*exp.own, *exp.required)
        ]
        pairs.extend((fk.base_key(), None if fk.kind == "head" else mv) for fk in exp.controls)
        for gen in cell.generators:
            prim = lgr.make_levels(G="m") if gen in ("known1hop", "falseedge") else lgr.make_levels(G="c")
            for reg in lgr.REGIMES:
                for lv in (prim, dict(lgr.P11), twin_lv):
                    kp = lgr.cell_fit_keys(lv, gen, reg, sample_size=cell.sample_size)
                    if kp is not None:
                        pairs.extend((fk.base_key(), lv) for fk in (*kp[0], *kp[1]))
                pairs.append((lgr.FitKey(cell.sample_size, gen, reg, "head", "jnt", "-", 0, -1, 0), None))
        for seed in seeds:
            for fk, lv in pairs:
                u = lge._bind_unit(
                    lge.work_unit_for_fit_key(fk, seed, levels=lv), syn.DEFAULT_FIT_CONFIG, n_test
                )
                all_units.setdefault(lge.key_digest(u, mc_id), u)
    return all_units


def _synthetic_pkg_cell_result(
    u: lge.WorkUnit, fold: lgs.GraphFold, *, fail_nonlin_cstr: str | None
) -> lge.CellResult:
    y_test = fold.y_test.astype(np.float64, copy=True)
    ols_head = syn.build_head(fold)  # type: ignore[arg-type]
    with torch.no_grad():
        pred_ols = (
            float(np.mean(fold.y_train))
            + ols_head(torch.tensor(fold.f_test, dtype=torch.float32)).detach().cpu().numpy()
        ).astype(np.float64)
    pred_oracle = lgs.oracle_predict(fold).astype(np.float64)
    is_ctrl = u.cell in {"A00", "G00", "head_only", "head_only_rjt"} or (
        u.levels_json != ""
        and json.loads(u.levels_json) in (lgr.make_levels(G="c"), lgr.make_levels(G="m"))
    )
    is_fail_nonlin = (
        fail_nonlin_cstr is not None and u.generator == "nonlin" and u.cell == fail_nonlin_cstr
    )
    if u.regime == "noise":
        if is_ctrl:
            pred_raw = pred_ols.copy()
        elif is_fail_nonlin:
            pred_raw = pred_ols + 1.5
        elif u.edge_token in {"zero"}:
            offset = (int(hashlib.sha256(u.cell.encode()).hexdigest()[:4], 16) % 50) * 1e-5
            pred_raw = pred_ols + (0.002 + offset)
        else:
            pred_raw = pred_ols + (0.001 + 1e-4 * u.draw)
    elif is_fail_nonlin:
        pred_raw = pred_ols + 0.05 * (pred_oracle - pred_ols)
    elif u.edge_token in {"zero"}:
        offset = (int(hashlib.sha256(u.cell.encode()).hexdigest()[:4], 16) % 50) * 1e-3
        pred_raw = pred_ols + (0.25 + offset) * (pred_oracle - pred_ols)
    elif is_ctrl:
        pred_raw = pred_ols + 0.20 * (pred_oracle - pred_ols)
    else:
        pred_raw = pred_ols + (0.65 - 0.02 * u.draw) * (pred_oracle - pred_ols)
    pred_cal = pred_raw.copy()
    metrics = lge._score_metrics(
        lge._ScoreInputs(u.regime, y_test, pred_ols, pred_oracle, pred_raw, pred_cal)
    )
    reg_lbl = "control" if u.kind == "head" else ("exploratory" if u.registry_fit_key else "architecture")
    n_tr = len(fold.y_train)
    if u.kind == "inner":
        pred_head = (y_test - 0.5).astype(np.float32)
        g_test_arr = np.ones(len(y_test), dtype=np.float32)
        g_train_arr = np.ones(n_tr, dtype=np.float32)
        lin_te = pred_head.copy()
        lin_tr = (fold.y_train - 0.5).astype(np.float32)
    else:
        g_test_arr = np.full(len(y_test), 0.4, dtype=np.float32)
        g_train_arr = np.full(n_tr, 0.4, dtype=np.float32)
        lin_te = (pred_raw - 0.4).astype(np.float32)
        lin_tr = (fold.y_train - 0.4).astype(np.float32)
        pred_head = lin_te.copy()
    return lge.CellResult(
        registry=reg_lbl,
        generator=u.generator,
        regime=u.regime,
        seed=u.seed,
        cell=u.cell,
        cut=u.cut,
        fold_sha256=fold.fold_sha256,
        y_test_sha256=fold.y_test_sha256,
        init_sha="a" * 64,
        trained_sha="b" * 64,
        status="ok",
        y_test=y_test,
        pred_ols_start=pred_ols,
        pred_oracle=pred_oracle,
        pred_raw=pred_raw,
        pred_calibrated=pred_cal,
        mse_raw=metrics.mse_raw,
        mse_calibrated=metrics.mse_calibrated,
        mse_ols_start=metrics.mse_ols_start,
        mse_oracle=metrics.mse_oracle,
        ratio=metrics.ratio,
        ratio_calibrated=metrics.ratio_calibrated,
        share=metrics.share,
        share_calibrated=metrics.share_calibrated,
        g_train=g_train_arr,
        g_test=g_test_arr,
        linear_terms=lin_te,
        linear_terms_train=lin_tr,
        pred_head=pred_head,
        target_mean=0.0,
        target_scale=1.0,
        diag_rgat_skip_ratio=0.1,
        diag_edge_effect_ratio=0.1,
        diag_null_attn_mass=0.0,
        diag_cal_alpha=0.1,
        diag_cal_slope=1.0,
        diag_cal_intercept=0.0,
    )


def _seed_package_fixture(
    work_root: Path,
    *,
    seeds: tuple[int, ...] = lgs.CONFIRM_SEEDS,
    mc: lge.MachineClass | None = None,
    n_test: int = _N_TEST_TINY,
    pkgh_cells: tuple[lgr.CellEntry, ...] | None = None,
    pkgj_cells: tuple[lgr.CellEntry, ...] | None = None,
    fail_nonlin_cstr: str | None = None,
) -> tuple[
    tuple[lgr.CellEntry, ...],
    tuple[lgr.CellEntry, ...],
    dict[lge.FoldCacheKey, lgs.GraphFold],
    lge.MachineClass,
]:
    """Commit schema-valid synthetic checkpoints (0 SGD) for T1 + PkgH + PkgJ fixtures."""
    resolved_mc = mc or lge.detect_machine_class(image_id=lge.PINNED_ARM64_IMAGE_ID)
    mc_id = lge.machine_class_id(resolved_mc)
    reg_sha = lgm.registry_sha256(lgm.REGISTRY)
    app_sha = lge.applicability_sha256(lge.build_applicability(lgm.REGISTRY))
    a4_reg_sha = lge._a4_registry_sha256(reg_sha, app_sha)
    s_hashes = lge.script_source_hashes()

    h_named = lgr.package_h_named_cells()
    j_named = lgr.package_j_named_cells()
    h_by_cstr = {c.canonical_str: c for _, c in lgr.iter_tier("PkgH")}
    j_by_cstr = {c.canonical_str: c for _, c in lgr.iter_tier("PkgJ")}
    if pkgh_cells is None:
        pkgh_cells = tuple(
            h_by_cstr[lgr.canonical_string(lgr.canonicalize(h_named[n]))]
            for n in ("H*", "v1+AN", "v1+G=t")
        )
    if pkgj_cells is None:
        pkgj_cells = tuple(
            j_by_cstr[lgr.canonical_string(lgr.canonicalize(j_named[n]))]
            for n in ("A11.G=c", "v1.AN=rjt", "v1.G=rand")
        )

    all_units = _collect_pkg_fixture_units((*pkgh_cells, *pkgj_cells), seeds, mc_id, n_test)
    folds: dict[lge.FoldCacheKey, lgs.GraphFold] = {}
    inner_folds: dict[tuple[lge.FoldCacheKey, int], lgs.GraphFold] = {}
    for digest, u in all_units.items():
        fk_fold: lge.FoldCacheKey = (u.seed, u.generator, u.regime, u.n_train, n_test)
        if fk_fold not in folds:
            folds[fk_fold] = lge.make_fold_for(
                u.generator, u.regime, u.seed, n_train=u.n_train, n_test=n_test
            )
        target_fold = folds[fk_fold]
        if u.kind == "inner":
            ik = (fk_fold, u.inner_split)
            if ik not in inner_folds:
                inner_folds[ik] = lge.make_xfit_inner_fold(target_fold, u.inner_split, lge.XFIT_FOLDS)
            target_fold = inner_folds[ik]
        res = _synthetic_pkg_cell_result(u, target_fold, fail_nonlin_cstr=fail_nonlin_cstr)
        cdir = lge.checkpoint_dir(work_root, digest)
        readings_payload = {"probe_t1_dummy": float(res.mse_raw or 0.0)} if not u.registry_fit_key else None
        use_reg_sha = a4_reg_sha if u.registry_fit_key else reg_sha
        lge._stage_and_commit_checkpoint(
            cdir, u, res, resolved_mc, (use_reg_sha, app_sha, s_hashes, None, readings_payload)
        )
    return pkgh_cells, pkgj_cells, folds, resolved_mc


def _write_minimal_t1_bundle_manifest(
    t1_bundle_dir: Path, mc: lge.MachineClass, seeds: tuple[int, ...]
) -> Path:
    t1_bundle_dir.mkdir(parents=True, exist_ok=True)
    reg_sha = lgm.registry_sha256(lgm.REGISTRY)
    app_sha = lge.applicability_sha256(lge.build_applicability(lgm.REGISTRY))
    manifest = {
        "schema_version": "lg-checkpoint-v1",
        "tier": "T1",
        "publication_status": "COMPLETE" if seeds == lgs.CONFIRM_SEEDS else "DEV_COMPLETE",
        "published_seeds": list(seeds),
        "registry_sha256": reg_sha,
        "applicability_sha256": app_sha,
        "machine_class": asdict(mc),
        "machine_class_id": lge.machine_class_id(mc),
    }
    mpath = t1_bundle_dir / "manifest.json"
    mpath.write_text(json.dumps(manifest, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    (t1_bundle_dir / "COMPLETE").write_text("COMPLETE\n", encoding="utf-8")
    return mpath


class PackagePublishTests(unittest.TestCase):
    """Piece 3 (A4 4c): t1_a3_manifest, per-package exploratory publish, PkgJ->PkgH citation, verdicts."""

    def test_seal_t1_a3_manifest_leaves_t1_bundle_untouched_and_detects_tampered_reading(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            work = root / "work"
            t1_dir = root / "t1_bundle"
            a3_meta = root / "t1_a3"
            pkgh_cells, _, folds, mc = _seed_package_fixture(work, seeds=lgs.DEV_SEEDS)
            _write_minimal_t1_bundle_manifest(t1_dir, mc, lgs.DEV_SEEDS)
            t1_snapshot = {p.name: p.read_bytes() for p in sorted(t1_dir.iterdir())}

            # Cannot write t1_a3_manifest inside T1 bundle or inside repo.
            with self.assertRaises(ValueError):
                lge.seal_t1_a3_manifest(t1_dir, t1_dir, work_root=work, n_test=_N_TEST_TINY)
            with self.assertRaises(ValueError):
                lge.seal_t1_a3_manifest(t1_dir, PROJECT / "tmp_t1_a3", work_root=work, n_test=_N_TEST_TINY)

            a3_manifest = lge.seal_t1_a3_manifest(
                t1_dir, a3_meta, work_root=work, seeds=lgs.DEV_SEEDS, n_test=_N_TEST_TINY
            )
            # T1 bundle is strictly byte-identical.
            self.assertEqual({p.name: p.read_bytes() for p in sorted(t1_dir.iterdir())}, t1_snapshot)
            self.assertTrue((a3_meta / "t1_a3_manifest.json").is_file())
            self.assertTrue((a3_meta / "t1_tuple_map.csv").is_file())
            with (a3_meta / "t1_tuple_map.csv").open("r", encoding="utf-8", newline="") as fh:
                map_rows = list(csv.DictReader(fh))
            self.assertEqual(len(map_rows), 28)
            self.assertTrue(len(a3_manifest["reading_record_sha256"]) > 0)

            # Tampering one T1 checkpoint's readings.json fails verify_t1_a3_manifest and publish_package.
            first_digest = next(iter(a3_manifest["reading_record_sha256"]))
            r_path = lge.checkpoint_dir(work, first_digest) / "readings.json"
            r_path.write_text('{"probe_t1_dummy": 999.0}\n', encoding="utf-8")
            with self.assertRaises(lge.PublishError):
                lge.verify_t1_a3_manifest(
                    a3_meta / "t1_a3_manifest.json", t1_bundle_dir=t1_dir, work_root=work
                )
            with self.assertRaises((lge.PublishError, lge.CorruptCheckpointError)):
                lge.publish_package(
                    "PkgH",
                    work,
                    root / "pkgh_tampered",
                    seeds=lgs.DEV_SEEDS,
                    cells=pkgh_cells,
                    t1_a3_manifest=a3_meta / "t1_a3_manifest.json",
                    machine_class=mc,
                    n_test=_N_TEST_TINY,
                    fold_cache=folds,
                )

    def test_publish_package_pkgh_pkgj_verdicts_prior_citation_and_machine_class_checks(self) -> None:
        h_named = lgr.package_h_named_cells()
        v1_an_cstr = lgr.canonical_string(lgr.canonicalize(h_named["v1+AN"]))
        hstar_cstr = lgr.canonical_string(lgr.canonicalize(lgr.HSTAR))
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            work = root / "work"
            t1_dir = root / "t1_bundle"
            a3_meta = root / "t1_a3"
            pkgh_cells, pkgj_cells, folds, mc = _seed_package_fixture(
                work, seeds=lgs.CONFIRM_SEEDS, fail_nonlin_cstr=v1_an_cstr
            )
            _write_minimal_t1_bundle_manifest(t1_dir, mc, lgs.CONFIRM_SEEDS)
            lge.seal_t1_a3_manifest(
                t1_dir, a3_meta, work_root=work, seeds=lgs.CONFIRM_SEEDS, n_test=_N_TEST_TINY
            )
            a3_mpath = a3_meta / "t1_a3_manifest.json"

            # Refuses non-package tiers and output inside repo.
            for bad_tier in ("T1", "T2a", "A4-Rep"):
                with self.assertRaises(ValueError):
                    lge.publish_package(
                        bad_tier, work, root / f"bad_{bad_tier}", t1_a3_manifest=a3_mpath
                    )
            with self.assertRaises(ValueError):
                lge.publish_package(
                    "PkgH", work, PROJECT / "tmp_pkg", t1_a3_manifest=a3_mpath
                )

            # Publish PkgH with narrow readings_hook call point.
            hook_seen: list[str] = []
            pkgh_out = root / "pkgh_bundle"
            h_manifest = lge.publish_package(
                "PkgH",
                work,
                pkgh_out,
                seeds=lgs.CONFIRM_SEEDS,
                cells=pkgh_cells,
                t1_a3_manifest=a3_mpath,
                machine_class=mc,
                n_test=_N_TEST_TINY,
                fold_cache=folds,
                readings_hook=lambda ctx: (hook_seen.append(str(ctx["tier"])), {"hook_ran": True})[1],
            )
            self.assertEqual(hook_seen, ["PkgH"])
            self.assertEqual(h_manifest["tier"], "PkgH")
            self.assertEqual(h_manifest["publication_status"], "FIXTURE_COMPLETE")
            self.assertTrue((pkgh_out / "verdicts.json").is_file())
            self.assertEqual(h_manifest["readings_summary"], {"hook_ran": True})

            # A3 verdict rule: H* passes all 5 generators -> exploratory_supported=True, legacy_candidate=False.
            h_verdicts = h_manifest["verdicts"]
            self.assertTrue(h_verdicts[hstar_cstr]["exploratory_supported"])
            self.assertFalse(h_verdicts[hstar_cstr]["legacy_candidate"])
            self.assertEqual(h_verdicts[hstar_cstr]["status"], "exploratory")
            self.assertIn("noise_102_pass", h_verdicts[hstar_cstr]["per_generator"]["nonlin"])
            # v1+AN passes 4 generators but fails nonlin -> NEVER exploratory_supported.
            self.assertFalse(h_verdicts[v1_an_cstr]["exploratory_supported"])
            self.assertFalse(h_verdicts[v1_an_cstr]["legacy_candidate"])
            self.assertEqual(h_verdicts[v1_an_cstr]["gates"]["X-N"], lge.VERDICT_FAIL)

            # PkgJ MUST cite PkgH's manifest.
            with self.assertRaises(lge.PublishError):
                lge.publish_package(
                    "PkgJ",
                    work,
                    root / "pkgj_no_prior",
                    seeds=lgs.CONFIRM_SEEDS,
                    cells=pkgj_cells,
                    t1_a3_manifest=a3_mpath,
                    machine_class=mc,
                    n_test=_N_TEST_TINY,
                    fold_cache=folds,
                )

            # Publish PkgJ citing PkgH's sealed manifest -> succeeds and records PkgH SHA-256.
            pkgj_out = root / "pkgj_bundle"
            j_manifest = lge.publish_package(
                "PkgJ",
                work,
                pkgj_out,
                seeds=lgs.CONFIRM_SEEDS,
                cells=pkgj_cells,
                t1_a3_manifest=a3_mpath,
                prior_manifests={"PkgH": pkgh_out / "manifest.json"},
                machine_class=mc,
                n_test=_N_TEST_TINY,
                fold_cache=folds,
            )
            pkgh_sha = hashlib.sha256((pkgh_out / "manifest.json").read_bytes()).hexdigest()
            self.assertEqual(
                j_manifest["prior_bundle_manifests"]["PkgH"]["manifest_sha256"], pkgh_sha
            )
            self.assertTrue(len(j_manifest["dependencies"]["t1_keys_read"]) > 0)
            self.assertTrue(len(j_manifest["dependencies"]["prior_tier_keys_read"]["PkgH"]) > 0)

            # Mixed machine class is refused.
            other_mc = replace(mc, cpu_model="Other-Box-CPU")
            with self.assertRaises(lge.PublishError):
                lge.publish_package(
                    "PkgH",
                    work,
                    root / "pkgh_wrong_mc",
                    seeds=lgs.CONFIRM_SEEDS,
                    cells=pkgh_cells,
                    t1_a3_manifest=a3_mpath,
                    machine_class=other_mc,
                    n_test=_N_TEST_TINY,
                    fold_cache=folds,
                )

    def test_enumerate_tier_work_units_matches_a4_rev3_counter_sets(self) -> None:
        counts = lgr.count_a4_packages()
        expected = {
            "PkgH": (counts["PkgH"]["unique"], counts["PkgH"]["incremental"]),
            "PkgH-B": (counts["PkgH-B"]["incremental"], counts["PkgH-B"]["incremental"]),
            "PkgJ": (counts["PkgJ"]["unique"], counts["PkgJ"]["incremental"]),
        }
        # Compare exact FitKey sets (not just len()) against lg_registry's counter sets.
        t1_done: set[lgr.FitKey] = set()
        t1_acc = lgr._TierAccumulator(t1_done)
        for _, cell in lgr.iter_tier("T1"):
            t1_acc.add_cell(cell, include_controls=True, i3_at_b2=lgr.A3_I3_B2)
        t1_all = {fk.base_key() for fk in t1_acc.keys | t1_acc.control_keys}
        h_acc = lgr._TierAccumulator(set(t1_all))
        for _, cell in lgr.iter_tier("PkgH"):
            h_acc.add_cell(cell, include_controls=True, i3_at_b2=lgr.A3_I3_B2)
        h_keys = {fk.base_key() for fk in h_acc.keys | h_acc.control_keys | lgr._comparator_keys(syn.B)}
        hb_acc = lgr._TierAccumulator(t1_all | h_keys)
        for _, cell in lgr.iter_tier("PkgH-B"):
            hb_acc.add_cell(cell, include_controls=True, i3_at_b2=lgr.A3_I3_B2)
        hb_keys = {
            fk.base_key()
            for fk in hb_acc.keys | hb_acc.control_keys | lgr._comparator_keys(218) | lgr._comparator_keys(436)
        }
        j_acc = lgr._TierAccumulator(t1_all | h_keys | hb_keys)
        for _, cell in lgr.iter_tier("PkgJ"):
            j_acc.add_cell(cell, include_controls=True, i3_at_b2=lgr.A3_I3_B2)
        j_keys = {fk.base_key() for fk in j_acc.keys | j_acc.control_keys | lgr._comparator_keys(syn.B)}
        expected_key_sets = {
            "PkgH": h_keys,
            "PkgH-B": hb_keys,
            "PkgJ": j_keys,
        }
        for tier, (exp_all, exp_inc) in expected.items():
            all_u = lge.enumerate_tier_work_units(tier, lgr.CONFIRM_SEEDS, incremental_only=False)
            inc_u = lge.enumerate_tier_work_units(tier, lgr.CONFIRM_SEEDS, incremental_only=True)
            self.assertEqual(len(all_u), exp_all, msg=f"{tier} full dependency count mismatch")
            self.assertEqual(len(inc_u), exp_inc, msg=f"{tier} incremental count mismatch")
            one_seed_u = lge.enumerate_tier_work_units(tier, (11,), incremental_only=False)
            enum_fks = {lge._unit_actual_fit_key(u) for u in one_seed_u}
            self.assertEqual(enum_fks, expected_key_sets[tier], msg=f"{tier} FitKey set mismatch")

    def test_t1_a3_manifest_key_map_g20_repeat_init_sha_and_full_template_coverage(self) -> None:
        mc = lge.detect_machine_class(image_id=lge.PINNED_ARM64_IMAGE_ID)
        mc_id = lge.machine_class_id(mc)
        # 1. Every T1 template key maps to a digest produced by enumerate_t1_work_units (Opus MED #5).
        t1_enum_digests = {
            lge.key_digest(u, mc_id) for u in lge.enumerate_t1_work_units((5,))
        }
        for fk in lge._t1_fit_key_to_unit_template():
            u = lge.work_unit_for_fit_key(fk, 5)
            self.assertIn(lge.key_digest(u, mc_id), t1_enum_digests, msg=f"T1 template mismatch for {fk}")
        # 2. T1 G20 deliberate repeat=1 resolves back to T1 G20 (Sol HIGH #7).
        rep_fks = list(lge._t1_repeat_fit_key_to_unit_template())
        self.assertEqual(len(rep_fks), 3)
        g20_rep_u = lge.work_unit_for_fit_key(rep_fks[0], 5)
        self.assertEqual((g20_rep_u.tier, g20_rep_u.cell, g20_rep_u.repeat), ("T1", "G20", 1))
        self.assertIn(lge.key_digest(g20_rep_u, mc_id), t1_enum_digests)

        # 3. seal_t1_a3_manifest records init_sha and resolve_checkpoint_for_fit_key verifies it & key map.
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            work = root / "work"
            t1_dir = root / "t1_bundle"
            a3_meta = root / "t1_a3"
            _, _, folds, _ = _seed_package_fixture(work, seeds=lgs.DEV_SEEDS, mc=mc)
            _write_minimal_t1_bundle_manifest(t1_dir, mc, lgs.DEV_SEEDS)
            a3_man = lge.seal_t1_a3_manifest(
                t1_dir, a3_meta, work_root=work, seeds=lgs.DEV_SEEDS, n_test=_N_TEST_TINY
            )
            self.assertIn(lge._t1_map_key(rep_fks[0], 5), a3_man["t1_key_map"])
            a00_fk = next(
                fk for fk, u in lge._t1_fit_key_to_unit_template().items()
                if u.cell == "A00" and u.generator == "known1hop" and u.regime == "strong" and u.cut == "full"
            )
            # Normal sealing must genuinely populate init_sha from validated row.json BEFORE tamper tests.
            a00_entry = a3_man["t1_key_map"][lge._t1_map_key(a00_fk, 5)]
            self.assertEqual(a00_entry.get("init_sha"), "a" * 64)
            bad_man = copy.deepcopy(a3_man)
            bad_man["t1_key_map"][lge._t1_map_key(a00_fk, 5)]["init_sha"] = "f" * 64
            with self.assertRaisesRegex(lge.CorruptCheckpointError, "init_sha"):
                lge.resolve_checkpoint_for_fit_key(
                    work, a00_fk, 5, mc, n_test=_N_TEST_TINY, fold_cache=folds, t1_a3_manifest=bad_man
                )
            # Mismatched levels_json vs registry_fit_key on dev/discovery seeds (1..20) is refused pre-fit.
            h_named = lgr.package_h_named_cells()
            h_pair = lgr.cell_fit_keys(h_named["H*"], "screened", "strong", sample_size=syn.B)
            assert h_pair is not None
            good_u = lge.work_unit_for_fit_key(h_pair[0][0], 5)
            bad_levels = json.loads(good_u.levels_json)
            bad_levels["D"] = "d32"
            mismatched_u = replace(good_u, levels_json=json.dumps(bad_levels, sort_keys=True))
            with mock.patch.object(lge, "fit_cell") as mock_fit:
                with self.assertRaises(lge.ReplicationGateError):
                    lge.run_work_units((mismatched_u,), work, machine_class=mc, n_test=_N_TEST_TINY)
                mock_fit.assert_not_called()
            # Removing key from t1_key_map also fails resolve_checkpoint_for_fit_key.
            missing_man = copy.deepcopy(a3_man)
            del missing_man["t1_key_map"][lge._t1_map_key(a00_fk, 5)]
            with self.assertRaisesRegex(lge.CorruptCheckpointError, "t1_key_map"):
                lge.resolve_checkpoint_for_fit_key(
                    work, a00_fk, 5, mc, n_test=_N_TEST_TINY, fold_cache=folds, t1_a3_manifest=missing_man
                )

    def test_prefit_rejects_uncollapsed_effective_level_discrepancy(self) -> None:
        h_named = lgr.package_h_named_cells()
        k1_pair = lgr.cell_fit_keys(h_named["H*"], "known1hop", "moderate", sample_size=syn.B)
        assert k1_pair is not None
        good_k1 = lge.work_unit_for_fit_key(k1_pair[0][0], 5)
        self.assertEqual(lge._unit_actual_fit_key(good_k1), k1_pair[0][0].base_key())

        # Sol CRITICAL-FIT 2: flipping EA=e0 -> EA=e1 on known1hop collapses to the same FitKey
        # under fit_unit_config, but would build a model spec with edge_dim=2 if not rejected pre-fit.
        ea_lv = json.loads(good_k1.levels_json)
        self.assertEqual(ea_lv["EA"], "e0")
        ea_lv["EA"] = "e1"
        tampered_ea = replace(good_k1, levels_json=json.dumps(ea_lv, sort_keys=True))
        with self.assertRaisesRegex(lge.ReplicationGateError, "effective"):
            lge._unit_actual_fit_key(tampered_ea)

        # Uncollapsed S=xs on a full s0 unit must also be rejected pre-fit.
        xs_lv = json.loads(good_k1.levels_json)
        xs_lv["S"] = "xs"
        tampered_xs = replace(good_k1, levels_json=json.dumps(xs_lv, sort_keys=True))
        with self.assertRaisesRegex(lge.ReplicationGateError, "effective"):
            lge._unit_actual_fit_key(tampered_xs)

        # Non-canonical levels_json (G=zero with AB=a1) must be rejected before reading/writing checkpoints.
        zero_lv = lgr.canonicalize({**h_named["H*"], "G": "zero"})
        z_pair = lgr.cell_fit_keys(zero_lv, "screened", "moderate", sample_size=syn.B)
        assert z_pair is not None
        good_z = lge.work_unit_for_fit_key(z_pair[0][0], 5)
        bad_z_lv = json.loads(good_z.levels_json)
        bad_z_lv["AB"] = "a1"
        tampered_z = replace(good_z, levels_json=json.dumps(bad_z_lv, sort_keys=True))
        with self.assertRaisesRegex(lge.ReplicationGateError, "canonical"):
            lge._unit_actual_fit_key(tampered_z)

        mc = lge.detect_machine_class(image_id=lge.PINNED_ARM64_IMAGE_ID)
        with tempfile.TemporaryDirectory() as td:
            work = Path(td) / "work"
            with mock.patch.object(lge, "fit_cell") as mock_fit, mock.patch.object(
                lge, "_probe_existing_checkpoint"
            ) as mock_probe:
                with self.assertRaises(lge.ReplicationGateError):
                    lge.run_work_units((tampered_ea,), work, machine_class=mc, n_test=_N_TEST_TINY)
                mock_fit.assert_not_called()
                mock_probe.assert_not_called()

    def test_dev_pilot_emits_effects_and_required_coverage_readings(self) -> None:
        # Sol HIGH 3: clean two-seed DEV_SEEDS pilot publishes frozen effects (with intervals
        # suppressed for k < 3 and tie_status emitted) plus cf.ridge, H24.xr, R1, L.par, L.rand,
        # L.all from default_package_readings_hook so combined package coverage passes for DEV_COMPLETE.
        import lg_audit as lga
        import lg_readings as lgread

        h_named = lgr.package_h_named_cells()
        j_named = lgr.package_j_named_cells()
        h_by_cstr = {c.canonical_str: c for _, c in lgr.iter_tier("PkgH")}
        j_by_cstr = {c.canonical_str: c for _, c in lgr.iter_tier("PkgJ")}
        pkgh_sel = tuple(
            h_by_cstr[lgr.canonical_string(lgr.canonicalize(h_named[n]))]
            for n in ("H*", "H24.xs", "v1+G=t")
        )
        pkgj_sel = tuple(
            j_by_cstr[lgr.canonical_string(lgr.canonicalize(j_named[n]))]
            for n in ("A11.G=c", "A11.G=t")
        )
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            work = root / "work"
            pkgh_cells, pkgj_cells, folds, mc = _seed_package_fixture(
                work, seeds=lgs.DEV_SEEDS, pkgh_cells=pkgh_sel, pkgj_cells=pkgj_sel
            )
            # Attach realistic model readings.json (cf + diag_attn_perm) to one H* checkpoint,
            # matching what default_model_readings_hook writes during a real fit.
            hstar_pair = lgr.cell_fit_keys(h_named["H*"], "screened", "moderate", sample_size=syn.B)
            assert hstar_pair is not None
            hstar_u = lge._bind_unit(
                lge.work_unit_for_fit_key(hstar_pair[0][0], lgs.DEV_SEEDS[0]),
                syn.DEFAULT_FIT_CONFIG,
                _N_TEST_TINY,
            )
            hstar_cdir = lge.checkpoint_dir(work, lge.key_digest(hstar_u, lge.machine_class_id(mc)))
            r_bytes = (
                json.dumps(
                    {
                        "cf": {"cf.loo": {"selected_alpha": 1.0, "mse": 0.5, "ratio_vs_ols": 0.9}},
                        "diag_attn_perm": {
                            "status": "ok",
                            "mse_change": 0.01,
                            "n_eligible_groups": 2,
                            "n_eligible_edges": 4,
                        },
                    },
                    sort_keys=True,
                )
                + "\n"
            ).encode("utf-8")
            (hstar_cdir / "readings.json").write_bytes(r_bytes)
            m_obj = json.loads((hstar_cdir / "meta.json").read_text(encoding="utf-8"))
            m_obj["readings_sha256"] = hashlib.sha256(r_bytes).hexdigest()
            (hstar_cdir / "meta.json").write_text(json.dumps(m_obj, sort_keys=True, indent=2) + "\n", encoding="utf-8")

            t1_dir = root / "t1_bundle"
            a3_dir = root / "t1_a3"
            _write_minimal_t1_bundle_manifest(t1_dir, mc, lgs.DEV_SEEDS)
            lge.seal_t1_a3_manifest(
                t1_dir, a3_dir, work_root=work, seeds=lgs.DEV_SEEDS, n_test=_N_TEST_TINY
            )
            a3_mpath = a3_dir / "t1_a3_manifest.json"

            pkgh_out = root / "pkgh"
            m_h = lge.publish_package(
                "PkgH", work, pkgh_out,
                seeds=lgs.DEV_SEEDS, cells=pkgh_cells,
                t1_a3_manifest=a3_mpath, machine_class=mc, n_test=_N_TEST_TINY, fold_cache=folds,
            )
            pkgj_out = root / "pkgj"
            m_j = lge.publish_package(
                "PkgJ", work, pkgj_out,
                seeds=lgs.DEV_SEEDS, cells=pkgj_cells,
                t1_a3_manifest=a3_mpath, prior_manifests={"PkgH": pkgh_out / "manifest.json"},
                machine_class=mc, n_test=_N_TEST_TINY, fold_cache=folds,
            )
            # 1. Effects evaluated on DEV_SEEDS with k=2, intervals suppressed, tie_status emitted.
            for tier_m in (m_h, m_j):
                es = tier_m["effects_summary"]
                self.assertGreater(es["n_evaluated"], 0)  # type: ignore[index]
                obs_two = [
                    rec for rec in es["evaluated"].values() if rec["n_seeds"] == 2  # type: ignore[index, union-attr]
                ]
                self.assertGreater(len(obs_two), 0)
                for rec in es["evaluated"].values():  # type: ignore[index, union-attr]
                    if rec["status"] == lgread.STATUS_IDENTITY_ZERO:
                        self.assertEqual(rec["mean"], 0.0)
                    else:
                        self.assertEqual(rec["status"], lgread.STATUS_NOT_EVALUABLE)
                        self.assertIsNone(rec["ci_low"])
                        self.assertIsNone(rec["ci_high"])
                    self.assertIn(
                        rec["tie_status"],
                        ("ok", "not_evaluable_all_tied", "not_evaluable", "not_applicable", "pending"),
                    )
                self.assertTrue(
                    all(rec["tie_status"] in ("ok", "not_evaluable_all_tied") for rec in obs_two)
                )

            # 2. Required publication readings emitted by default_package_readings_hook.
            rs_h = m_h["readings_summary"]
            rs_j = m_j["readings_summary"]
            self.assertTrue(rs_h.get("cf.ridge"))  # type: ignore[union-attr]
            self.assertTrue(rs_h.get("H24.xr"))  # type: ignore[union-attr]
            self.assertTrue(rs_h.get("diag_attn_perm"))  # type: ignore[union-attr]
            for lin_key in ("R1", "L.par", "L.rand", "L.all"):
                self.assertTrue(rs_j.get(lin_key), f"missing {lin_key} in PkgJ readings_summary")  # type: ignore[union-attr]

            # 3. Both 2-seed dev bundles pass full package audit.
            lga.audit_package_bundle(pkgh_out, t1_a3_manifest_path=a3_mpath, work_root=work)
            lga.audit_package_bundle(
                pkgj_out, t1_a3_manifest_path=a3_mpath, prior_bundle_dirs={"PkgH": pkgh_out}, work_root=work
            )

            # 4. Combined coverage passes using full registry cells + the exact dev readings/effects produced.
            cov_h, cov_j = root / "cov_h", root / "cov_j"
            cov_h.mkdir()
            cov_j.mkdir()
            shutil.copy2(pkgh_out / "effects.json", cov_h / "effects.json")
            shutil.copy2(pkgj_out / "effects.json", cov_j / "effects.json")
            h_full_cells = [lge._pkg_cell_spec_dict(c) for t in ("PkgH", "PkgH-B") for _, c in lgr.iter_tier(t)]
            j_full_cells = [lge._pkg_cell_spec_dict(c) for _, c in lgr.iter_tier("PkgJ")]
            (cov_h / "manifest.json").write_text(
                json.dumps(
                    {
                        "cells": h_full_cells,
                        "readings_summary": rs_h,
                        "effects_summary": m_h["effects_summary"],
                    }
                ),
                encoding="utf-8",
            )
            (cov_j / "manifest.json").write_text(
                json.dumps(
                    {
                        "cells": j_full_cells,
                        "readings_summary": rs_j,
                        "effects_summary": m_j["effects_summary"],
                    }
                ),
                encoding="utf-8",
            )
            lga.audit_package_coverage(cov_h, cov_j)

    def test_head_only_by_anchor(self) -> None:
        h_named = lgr.package_h_named_cells()
        h_by_cstr = {c.canonical_str: c for _, c in lgr.iter_tier("PkgH")}
        cells = (
            h_by_cstr[lgr.canonical_string(lgr.canonicalize(h_named["H*-AN"]))],
            h_by_cstr[lgr.canonical_string(lgr.canonicalize(h_named["H*"]))],
            h_by_cstr[lgr.canonical_string(lgr.canonicalize(h_named["H*.AN=frz"]))],
            h_by_cstr[lgr.canonical_string(lgr.canonicalize(h_named["H*.AN=rfz"]))],
        )
        expected_labels = {
            "jnt": "head_only",
            "rjt": "head_only_rjt",
            "frz": "head_only_frz",
            "rfz": "head_only_rfz",
        }
        for c in cells:
            self.assertEqual(lge._head_only_label_for_an(c.levels["AN"]), expected_labels[c.levels["AN"]])
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            work = root / "work"
            t1_dir = root / "t1_bundle"
            a3_meta = root / "t1_a3"
            _, _, folds, mc = _seed_package_fixture(work, seeds=lgs.DEV_SEEDS, pkgh_cells=cells, pkgj_cells=())
            _write_minimal_t1_bundle_manifest(t1_dir, mc, lgs.DEV_SEEDS)
            lge.seal_t1_a3_manifest(t1_dir, a3_meta, work_root=work, seeds=lgs.DEV_SEEDS, n_test=_N_TEST_TINY)
            out = root / "pkgh_an"
            lge.publish_package(
                "PkgH",
                work,
                out,
                seeds=lgs.DEV_SEEDS,
                cells=cells,
                t1_a3_manifest=a3_meta / "t1_a3_manifest.json",
                machine_class=mc,
                n_test=_N_TEST_TINY,
                fold_cache=folds,
            )
            with (out / "rows.csv").open("r", encoding="utf-8", newline="") as fh:
                rows = list(csv.DictReader(fh))
            heads = {
                r["cell"]: r
                for r in rows
                if r["role"] == "head_only" and r["generator"] == "screened"
                and r["regime"] == "strong" and r["seed"] == "5"
            }
            self.assertEqual(set(heads), set(expected_labels.values()))
            self.assertEqual(heads["head_only_frz"]["owner_tier"], "closed_form")
            self.assertEqual(heads["head_only_rfz"]["owner_tier"], "closed_form")
            self.assertNotEqual(heads["head_only_frz"]["mse_raw"], heads["head_only_rfz"]["mse_raw"])

    def test_xs_reconstructed(self) -> None:
        import lg_audit as lga
        import lg_readings as lgread

        h_named = lgr.package_h_named_cells()
        h_by_cstr = {c.canonical_str: c for _, c in lgr.iter_tier("PkgH")}
        j_by_cstr = {c.canonical_str: c for _, c in lgr.iter_tier("PkgJ")}
        h24_xs_cstr = lgr.canonical_string(lgr.canonicalize(h_named["H24.xs"]))
        h24_s0_cstr = lgr.canonical_string(lgr.canonicalize({**h_named["H24.xs"], "S": "s0"}))
        frz_cstr = lgr.canonical_string(lgr.canonicalize(h_named["H*.AN=frz"]))
        rfz_cstr = lgr.canonical_string(lgr.canonicalize(h_named["H*.AN=rfz"]))
        xs_cell = h_by_cstr[h24_xs_cstr]
        s0_cell = h_by_cstr[h24_s0_cstr]
        frz_cell = h_by_cstr[frz_cstr]
        rfz_cell = h_by_cstr[rfz_cstr]

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            work = root / "work"
            t1_dir = root / "t1_bundle"
            a3_meta = root / "t1_a3"
            pkgh_cells = (xs_cell, s0_cell, frz_cell, rfz_cell)
            _, _, folds, mc = _seed_package_fixture(
                work, seeds=lgs.DEV_SEEDS, pkgh_cells=pkgh_cells, pkgj_cells=()
            )
            mc_id = lge.machine_class_id(mc)
            _write_minimal_t1_bundle_manifest(t1_dir, mc, lgs.DEV_SEEDS)
            lge.seal_t1_a3_manifest(
                t1_dir, a3_meta, work_root=work, seeds=lgs.DEV_SEEDS, n_test=_N_TEST_TINY
            )
            a3_mpath = a3_meta / "t1_a3_manifest.json"

            # 1. Valid H24.xs + S=s0 + frz/rfz publish & audit cleanly.
            pkgh_out = root / "pkgh_xs"
            h_man = lge.publish_package(
                "PkgH",
                work,
                pkgh_out,
                seeds=lgs.DEV_SEEDS,
                cells=pkgh_cells,
                t1_a3_manifest=a3_mpath,
                machine_class=mc,
                n_test=_N_TEST_TINY,
                fold_cache=folds,
            )
            lga.audit_package_bundle(pkgh_out, t1_a3_manifest_path=a3_mpath, work_root=work)
            self.assertTrue((pkgh_out / "effects.json").is_file())
            self.assertEqual(h_man["effects_sha256"], lgread.effects_sha256(lgread.build_a4_effect_list()))
            self.assertTrue(len(h_man["dependencies"]["inner_keys"]) > 0)

            # H24.xs forecast differs strictly from its S=s0 base (c != 1), and its twin published cleanly.
            with (pkgh_out / "rows.csv").open("r", encoding="utf-8", newline="") as fh:
                pub_rows = list(csv.DictReader(fh))
            xs_row = next(
                r for r in pub_rows
                if r["role"] == "cell" and r["cell"] == h24_xs_cstr and r["generator"] == "screened"
                and r["regime"] == "strong" and r["seed"] == "5"
            )
            s0_row = next(
                r for r in pub_rows
                if r["role"] == "cell" and r["cell"] == h24_s0_cstr and r["generator"] == "screened"
                and r["regime"] == "strong" and r["seed"] == "5"
            )
            self.assertNotEqual(xs_row["mse_raw"], s0_row["mse_raw"])
            xs_twin_cstr = lgr.canonical_string(lgr.canonicalize({**xs_cell.levels, "G": "zero"}))
            self.assertTrue(any(r["role"] == "twin" and r["cell"] == xs_twin_cstr for r in pub_rows))

            # Verify xs clips c to [0, 1] while xr clips c to [0, 3].
            fold_s5 = folds[(5, "screened", "strong", syn.B, _N_TEST_TINY)]
            base_s0 = _synthetic_pkg_cell_result(
                lge.WorkUnit("PkgH", 5, "screened", "strong", h24_s0_cstr, "full"),
                fold_s5,
                fail_nonlin_cstr=None,
            )
            inner_big = []
            for k in range(lge.XFIT_FOLDS):
                val_mask = (np.arange(len(fold_s5.y_train)) % lge.XFIT_FOLDS) == k
                g_val = np.ones(int(val_mask.sum()), dtype=np.float32) * np.float32(0.5)
                head_val = (fold_s5.y_train[val_mask] - 1.0).astype(np.float32)
                inner_big.append(
                    replace(base_s0, g_test=g_val, pred_head=head_val, target_scale=1.0)
                )
            res_xs_clip = lge._assemble_pkg_shrunk_result(fold_s5, base_s0, inner_big, "xs", "xs_chk")
            res_xr_clip = lge._assemble_pkg_shrunk_result(fold_s5, base_s0, inner_big, "xr", "xr_chk")
            self.assertAlmostEqual(float(res_xs_clip.diag_c_raw or 0.0), 2.0, places=5)
            self.assertAlmostEqual(float(res_xs_clip.diag_c or 0.0), 1.0, places=5)
            self.assertAlmostEqual(float(res_xr_clip.diag_c or 0.0), 2.0, places=5)
            self.assertNotEqual(res_xs_clip.mse_raw, res_xr_clip.mse_raw)

            # Frozen anchors AN=frz and AN=rfz get distinct closed-form head-only controls (Sol MED).
            frz_head = next(
                r for r in pub_rows
                if r["role"] == "head_only" and r["cell"] == "head_only_frz"
                and r["generator"] == "screened" and r["regime"] == "strong" and r["seed"] == "5"
            )
            rfz_head = next(
                r for r in pub_rows
                if r["role"] == "head_only" and r["cell"] == "head_only_rfz"
                and r["generator"] == "screened" and r["regime"] == "strong" and r["seed"] == "5"
            )
            self.assertEqual(frz_head["owner_tier"], "closed_form")
            self.assertEqual(rfz_head["owner_tier"], "closed_form")
            self.assertNotEqual(frz_head["mse_raw"], rfz_head["mse_raw"])

            # 2. Edited effects.json is rejected (Gate 6.3).
            bad_eff = root / "bad_effects.json"
            bad_eff.write_text('{"tampered": true}\n', encoding="utf-8")
            with self.assertRaisesRegex(lge.PublishError, "effects.json"):
                lge.publish_package(
                    "PkgH",
                    work,
                    root / "pkgh_bad_eff",
                    seeds=lgs.DEV_SEEDS,
                    cells=(xs_cell,),
                    t1_a3_manifest=a3_mpath,
                    effects_path=bad_eff,
                    machine_class=mc,
                    n_test=_N_TEST_TINY,
                    fold_cache=folds,
                )

            # 3. PkgJ citing a PkgH bundle that does NOT contain a shared PkgH key is refused (HIGH-B).
            j_an_cell = j_by_cstr[lgr.canonical_string(lgr.canonicalize(lgr.package_j_named_cells()["v1.AN=rjt"]))]
            with self.assertRaisesRegex(lge.PublishError, "absent from cited PkgH"):
                _seed_package_fixture(work, seeds=lgs.DEV_SEEDS, pkgh_cells=(), pkgj_cells=(j_an_cell,))
                lge.publish_package(
                    "PkgJ",
                    work,
                    root / "pkgj_uncited_key",
                    seeds=lgs.DEV_SEEDS,
                    cells=(j_an_cell,),
                    t1_a3_manifest=a3_mpath,
                    prior_manifests={"PkgH": pkgh_out / "manifest.json"},
                    machine_class=mc,
                    n_test=_N_TEST_TINY,
                    fold_cache=folds,
                )

            # 4. Deleting one inner checkpoint of H24.xs marks it pending (never falls back to s0, A4 rev 4).
            xs_pair = lgr.cell_fit_keys(xs_cell.levels, "screened", "strong", sample_size=syn.B)
            assert xs_pair is not None
            inner_fk = xs_pair[0][0]
            iu = lge._bind_unit(
                lge.work_unit_for_fit_key(inner_fk, 5, levels=xs_cell.levels), None, _N_TEST_TINY
            )
            missing_inner_d = lge.key_digest(iu, mc_id)
            shutil.rmtree(lge.checkpoint_dir(work, missing_inner_d))
            pend_xs_out = root / "pkgh_missing_inner"
            pend_man = lge.publish_package(
                "PkgH",
                work,
                pend_xs_out,
                seeds=lgs.DEV_SEEDS,
                cells=(xs_cell, s0_cell),
                t1_a3_manifest=a3_mpath,
                machine_class=mc,
                n_test=_N_TEST_TINY,
                fold_cache=folds,
            )
            self.assertEqual(pend_man["verdicts"][h24_xs_cstr]["verdict_status"], "pending")
            self.assertEqual(pend_man["pending_shrunk_cells"][h24_xs_cstr], [missing_inner_d])
            with (pend_xs_out / "rows.csv").open("r", encoding="utf-8", newline="") as fh:
                pend_rows = list(csv.DictReader(fh))
            # Never falls back to s0 on the missing inner fold.
            self.assertFalse(
                any(
                    r["role"] == "cell" and r["cell"] == h24_xs_cstr
                    and r["generator"] == "screened" and r["regime"] == "strong" and r["seed"] == "5"
                    for r in pend_rows
                )
            )
            lga.audit_package_bundle(pend_xs_out, t1_a3_manifest_path=a3_mpath, work_root=work)

            # 5. allow_incomplete=True skips the incomplete seed block cleanly (Opus LOW #1).
            work_inc = root / "work_inc"
            _, _, folds_inc, _ = _seed_package_fixture(
                work_inc, seeds=lgs.CONFIRM_SEEDS, pkgh_cells=(s0_cell,), pkgj_cells=()
            )
            _write_minimal_t1_bundle_manifest(root / "t1_inc", mc, lgs.CONFIRM_SEEDS)
            lge.seal_t1_a3_manifest(
                root / "t1_inc", root / "a3_inc", work_root=work_inc, seeds=lgs.CONFIRM_SEEDS, n_test=_N_TEST_TINY
            )
            s0_pair = lgr.cell_fit_keys(s0_cell.levels, "screened", "strong", sample_size=syn.B)
            assert s0_pair is not None
            u_drop = lge._bind_unit(
                lge.work_unit_for_fit_key(s0_pair[0][0], 11, levels=s0_cell.levels), None, _N_TEST_TINY
            )
            shutil.rmtree(lge.checkpoint_dir(work_inc, lge.key_digest(u_drop, mc_id)))
            inc_man = lge.publish_package(
                "PkgH",
                work_inc,
                root / "pkgh_inc",
                seeds=lgs.CONFIRM_SEEDS,
                cells=(s0_cell,),
                t1_a3_manifest=root / "a3_inc" / "t1_a3_manifest.json",
                machine_class=mc,
                n_test=_N_TEST_TINY,
                fold_cache=folds_inc,
                allow_incomplete=True,
            )
            self.assertEqual(inc_man["publication_status"], "FIXTURE_INCOMPLETE 9/10")
            self.assertEqual(inc_man["skipped_incomplete_seeds"], [11])
            self.assertEqual(inc_man["published_seeds"], list(range(12, 21)))

    def test_pkgh_insufficient(self) -> None:
        """A4 rev 5 sec 5: deleting a PkgH key on a 2-seed fixture yields insufficient (<2) and blocks PkgJ."""
        h_by_cstr = {c.canonical_str: c for _, c in lgr.iter_tier("PkgH")}
        hb_by_cstr = {c.canonical_str: c for _, c in lgr.iter_tier("PkgH-B")}
        j_by_cstr = {c.canonical_str: c for _, c in lgr.iter_tier("PkgJ")}
        hstar_cstr = lgr.canonical_string(lgr.canonicalize(lgr.HSTAR))
        hstar_e6_cstr = lgr.canonical_string(lgr.canonicalize(lgr.package_h_named_cells()["H*.E=l6"]))
        hstar_b218 = lgr.canonical_string(lgr.canonicalize(lgr.HSTAR), sample_size=218)
        a11t_b109 = lgr.canonical_string(lgr.canonicalize(lgr.A11T))

        pkgh_cells = (h_by_cstr[hstar_cstr], h_by_cstr[hstar_e6_cstr], hb_by_cstr[hstar_b218])
        pkgj_cells = (j_by_cstr[a11t_b109],)
        seeds = (11, 12)

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            work = root / "work"
            t1_dir = root / "t1_bundle"
            a3_meta = root / "t1_a3"
            _, _, folds, mc = _seed_package_fixture(
                work, seeds=seeds, pkgh_cells=pkgh_cells, pkgj_cells=pkgj_cells
            )
            mc_id = lge.machine_class_id(mc)
            _write_minimal_t1_bundle_manifest(t1_dir, mc, seeds)
            lge.seal_t1_a3_manifest(
                t1_dir, a3_meta, work_root=work, seeds=seeds, n_test=_N_TEST_TINY
            )
            a3_mpath = a3_meta / "t1_a3_manifest.json"

            # Delete one PkgH B=109 H* checkpoint on seed 11 before PkgH seals -> only 1 complete block (<2).
            h_pair = lgr.cell_fit_keys(lgr.HSTAR, "screened", "strong", sample_size=syn.B)
            assert h_pair is not None
            u_h = lge._bind_unit(
                lge.work_unit_for_fit_key(h_pair[0][0], seeds[0], levels=lgr.HSTAR),
                None,
                _N_TEST_TINY,
            )
            shutil.rmtree(lge.checkpoint_dir(work, lge.key_digest(u_h, mc_id)))

            pkgh_out = root / "pkgh_insufficient"
            with self.assertRaisesRegex(lge.PublishError, "insufficient"):
                lge.publish_package(
                    "PkgH",
                    work,
                    pkgh_out,
                    seeds=seeds,
                    cells=pkgh_cells,
                    t1_a3_manifest=a3_mpath,
                    machine_class=mc,
                    n_test=_N_TEST_TINY,
                    fold_cache=folds,
                    allow_incomplete=True,
                )
            # PkgH produced no bundle and no digest, so PkgJ refuses to start or publish.
            self.assertFalse(pkgh_out.exists())
            with self.assertRaises(lge.PublishError):
                lge.publish_package(
                    "PkgJ",
                    work,
                    root / "pkgj_blocked",
                    seeds=seeds,
                    cells=pkgj_cells,
                    t1_a3_manifest=a3_mpath,
                    prior_manifests={"PkgH": pkgh_out / "manifest.json"},
                    machine_class=mc,
                    n_test=_N_TEST_TINY,
                    fold_cache=folds,
                )
            with self.assertRaises((lge.PublishError, ValueError)):
                lge.main([
                    "--experiment", "run", "--tier", "PkgJ", "--seeds", "dev",
                    "--out", str(root / "work_cli"),
                    "--prior-manifest", f"PkgH={pkgh_out / 'manifest.json'}",
                ])

    def test_pkgj_dependency(self) -> None:
        """A4 rev 5 sec 5: three-block fixture for PkgH->PkgJ refs, INCOMPLETE 2/3, and post-seal tamper."""
        import lg_audit as lga
        import lg_readings as lgread

        h_by_cstr = {c.canonical_str: c for _, c in lgr.iter_tier("PkgH")}
        hb_by_cstr = {c.canonical_str: c for _, c in lgr.iter_tier("PkgH-B")}
        j_by_cstr = {c.canonical_str: c for _, c in lgr.iter_tier("PkgJ")}
        hstar_cstr = lgr.canonical_string(lgr.canonicalize(lgr.HSTAR))
        v1_g_cstr = lgr.canonical_string(lgr.canonicalize(lgr.package_h_named_cells()["v1+G"]))
        hstar_b218 = lgr.canonical_string(lgr.canonicalize(lgr.HSTAR), sample_size=218)
        hstar_b436 = lgr.canonical_string(lgr.canonicalize(lgr.HSTAR), sample_size=436)
        a11t_b109 = lgr.canonical_string(lgr.canonicalize(lgr.A11T))
        a11t_b218 = lgr.canonical_string(lgr.canonicalize(lgr.A11T), sample_size=218)
        a11t_b436 = lgr.canonical_string(lgr.canonicalize(lgr.A11T), sample_size=436)
        a11_gc_cstr = lgr.canonical_string(lgr.canonicalize(lgr.package_j_named_cells()["A11.G=c"]))

        pkgh_cells = (
            h_by_cstr[hstar_cstr],
            h_by_cstr[v1_g_cstr],
            hb_by_cstr[hstar_b218],
            hb_by_cstr[hstar_b436],
            hb_by_cstr[a11t_b218],
            hb_by_cstr[a11t_b436],
        )
        pkgj_cells = (j_by_cstr[a11t_b109], j_by_cstr[a11_gc_cstr])
        seeds = (11, 12, 13)

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            work = root / "work"
            t1_dir = root / "t1_bundle"
            a3_meta = root / "t1_a3"
            _, _, folds, mc = _seed_package_fixture(
                work,
                seeds=seeds,
                pkgh_cells=pkgh_cells,
                pkgj_cells=pkgj_cells,
            )
            mc_id = lge.machine_class_id(mc)
            _write_minimal_t1_bundle_manifest(t1_dir, mc, seeds)
            lge.seal_t1_a3_manifest(
                t1_dir, a3_meta, work_root=work, seeds=seeds, n_test=_N_TEST_TINY
            )
            a3_mpath = a3_meta / "t1_a3_manifest.json"

            # 1. Seal clean 3-block PkgH (including B-block) before PkgJ; verify PkgH evaluates only PkgH effects.
            pkgh_out = root / "pkgh_bundle"
            h_man = lge.publish_package(
                "PkgH",
                work,
                pkgh_out,
                seeds=seeds,
                cells=pkgh_cells,
                t1_a3_manifest=a3_mpath,
                machine_class=mc,
                n_test=_N_TEST_TINY,
                fold_cache=folds,
            )
            lga.audit_package_bundle(pkgh_out, t1_a3_manifest_path=a3_mpath, work_root=work)
            self.assertEqual(h_man["effects_summary"]["package"], "PkgH")
            self.assertTrue(
                all(eid.startswith("PkgH:") for eid in h_man["effects_summary"]["evaluated"])
            )

            # PkgJ evaluates BOTH H* and A11t frozen size effects from sealed PkgH outputs (intervals + pairing).
            pkgj_full = root / "pkgj_full"
            j_ok = lge.publish_package(
                "PkgJ",
                work,
                pkgj_full,
                seeds=seeds,
                cells=pkgj_cells,
                t1_a3_manifest=a3_mpath,
                prior_manifests={"PkgH": pkgh_out / "manifest.json"},
                machine_class=mc,
                n_test=_N_TEST_TINY,
                fold_cache=folds,
            )
            lga.audit_package_bundle(
                pkgj_full,
                t1_a3_manifest_path=a3_mpath,
                prior_bundle_dirs={"PkgH": pkgh_out},
                work_root=work,
            )
            self.assertEqual(j_ok["size_effects"][hstar_cstr]["status"], "ok")
            self.assertEqual(j_ok["size_effects"][a11t_b109]["status"], "ok")
            self.assertTrue(len(j_ok["dependencies"]["prior_tier_keys_read"]["PkgH"]) > 0)
            self.assertTrue(len(j_ok["dependencies"]["prior_tier_keys_read"]["PkgH-B"]) > 0)
            # Astra HIGH 1: PkgJ's prior_tier_keys_read['PkgH'] must include H*'s B=109 Arm 5 twin
            # and H*'s B=109 matched_v1 control (not only the H* cell endpoint itself).
            hstar_twin_lv = lgr.canonicalize({**lgr.HSTAR, "G": "zero"})
            hstar_twin_fk = lgr.cell_fit_keys(hstar_twin_lv, "screened", "strong", sample_size=syn.B)[0][0]
            hstar_twin_d = lge.key_digest(
                lge._bind_unit(lge.work_unit_for_fit_key(hstar_twin_fk, seeds[0], levels=hstar_twin_lv), None, _N_TEST_TINY),
                mc_id,
            )
            self.assertIn(hstar_twin_d, j_ok["dependencies"]["prior_tier_keys_read"]["PkgH"])
            evald = j_ok["effects_summary"]["evaluated"]
            self.assertEqual(j_ok["effects_summary"]["package"], "PkgJ")
            self.assertTrue(all(eid.startswith("PkgJ:") for eid in evald))
            h_sz_id = "PkgJ:size:H*@b218_vs_b109:screened:strong"
            a_sz_id = "PkgJ:size:A11t@b436_vs_b109:screened:strong"
            k1h_sz_id = "PkgJ:size:H*@b218_vs_b109:known1hop:strong"
            j_only_id = "PkgJ:graph:A11.G=t_vs_c:screened:moderate"
            self.assertIn(h_sz_id, evald)
            self.assertIn(a_sz_id, evald)
            self.assertIn(k1h_sz_id, evald)
            self.assertIn(j_only_id, evald)
            self.assertEqual(evald[h_sz_id]["pairing"], lgread.EFFECT_PAIRING_SHARED)
            self.assertEqual(evald[h_sz_id]["n_seeds"], 3)
            self.assertIsNotNone(evald[h_sz_id]["ci_low"])
            self.assertEqual(evald[k1h_sz_id]["pairing"], lgread.EFFECT_PAIRING_DIFFERENT)
            self.assertEqual(evald[j_only_id]["n_seeds"], 3)

            # 2. A4 rev 5 sec 5 + Sol HIGH 6: delete one B=109 H* key, one B=436 A11t key, AND a shared
            # PkgH-owned nonlin control key on seed 11 BEFORE PkgH seals, and keep them ABSENT when PkgJ publishes!
            h109_pair = lgr.cell_fit_keys(lgr.HSTAR, "screened", "strong", sample_size=syn.B)
            a436_pair = lgr.cell_fit_keys(lgr.A11T, "screened", "strong", sample_size=436)
            nl_ctrl_pair = lgr.cell_fit_keys(lgr.V1, "nonlin", "moderate", sample_size=syn.B)
            assert h109_pair is not None and a436_pair is not None and nl_ctrl_pair is not None
            u_h109 = lge._bind_unit(
                lge.work_unit_for_fit_key(h109_pair[0][0], seeds[0], levels=lgr.HSTAR),
                None,
                _N_TEST_TINY,
            )
            u_a436 = lge._bind_unit(
                lge.work_unit_for_fit_key(a436_pair[0][0], seeds[0], levels=lgr.A11T),
                None,
                _N_TEST_TINY,
            )
            u_nl_ctrl = lge._bind_unit(
                lge.work_unit_for_fit_key(nl_ctrl_pair[0][0], seeds[0], levels=lgr.V1),
                None,
                _N_TEST_TINY,
            )
            cdir_h109 = lge.checkpoint_dir(work, lge.key_digest(u_h109, mc_id))
            cdir_a436 = lge.checkpoint_dir(work, lge.key_digest(u_a436, mc_id))
            cdir_nl_ctrl = lge.checkpoint_dir(work, lge.key_digest(u_nl_ctrl, mc_id))
            shutil.rmtree(cdir_h109)
            shutil.rmtree(cdir_a436)
            shutil.rmtree(cdir_nl_ctrl)

            pkgh_inc = root / "pkgh_inc"
            h_inc = lge.publish_package(
                "PkgH",
                work,
                pkgh_inc,
                seeds=seeds,
                cells=pkgh_cells,
                t1_a3_manifest=a3_mpath,
                machine_class=mc,
                n_test=_N_TEST_TINY,
                fold_cache=folds,
                allow_incomplete=True,
            )
            self.assertEqual(h_inc["publication_status"], "FIXTURE_INCOMPLETE 2/3")
            self.assertEqual(h_inc["skipped_incomplete_seeds"], [seeds[0]])
            for vrec in h_inc["verdicts"].values():
                self.assertEqual(
                    vrec["gates"],
                    {
                        "X-M": "unevaluated_incomplete",
                        "X-S": "unevaluated_incomplete",
                        "X-N": "unevaluated_incomplete",
                    },
                )
            lga.audit_package_bundle(
                pkgh_inc, t1_a3_manifest_path=a3_mpath, work_root=work, allow_incomplete=True
            )
            # Keep ALL deleted shared PkgH files ABSENT on disk; default PkgJ publish must succeed
            # without aborting and without dropping seed 11 for independent PkgJ effects!
            pkgj_inc = root / "pkgj_from_inc_pkgh"
            j_inc = lge.publish_package(
                "PkgJ",
                work,
                pkgj_inc,
                seeds=seeds,
                cells=pkgj_cells,
                t1_a3_manifest=a3_mpath,
                prior_manifests={"PkgH": pkgh_inc / "manifest.json"},
                machine_class=mc,
                n_test=_N_TEST_TINY,
                fold_cache=folds,
            )
            lga.audit_package_bundle(
                pkgj_inc,
                t1_a3_manifest_path=a3_mpath,
                prior_bundle_dirs={"PkgH": pkgh_inc},
                work_root=work,
            )
            self.assertEqual(j_inc["size_effects"][hstar_cstr]["status"], "pending")
            self.assertEqual(j_inc["size_effects"][a11t_b109]["status"], "pending")
            self.assertEqual(
                j_inc["size_effects"][a11t_b109]["by_sample_size"]["436"]["missing_pre_seal_seeds"],
                [seeds[0]],
            )
            evald_inc = j_inc["effects_summary"]["evaluated"]
            # PkgJ effects reading a PkgH key (endpoints OR controls, e.g. nonlin) publish with 2 seeds.
            self.assertEqual(evald_inc[h_sz_id]["n_seeds"], 2)
            self.assertEqual(evald_inc[a_sz_id]["n_seeds"], 2)
            j_nonlin_id = "PkgJ:graph:A11.G=t_vs_c:nonlin:moderate"
            self.assertEqual(evald_inc[j_nonlin_id]["n_seeds"], 2)
            # PkgJ effect reading NO PkgH key in its complete support publishes with all 3 seeds.
            self.assertEqual(evald_inc[j_only_id]["n_seeds"], 3)

            # 3. Post-seal corruption of sealed PkgH arrays fails audit and PkgJ publication.
            pkgh_tampered = root / "pkgh_tampered"
            shutil.copytree(pkgh_out, pkgh_tampered)
            with np.load(pkgh_tampered / "arrays.npz", allow_pickle=False) as npz:
                arrs = {k: np.asarray(npz[k]).copy() for k in npz.files}
            first_pred = next(k for k in arrs if k.endswith("__pred_raw"))
            arrs[first_pred] = arrs[first_pred] + 0.25
            (pkgh_tampered / "arrays.npz").write_bytes(lge._arrays_to_npz_bytes(arrs))
            with self.assertRaises(lga.AuditError):
                lga.audit_package_bundle(pkgh_tampered, t1_a3_manifest_path=a3_mpath, work_root=work)
            with self.assertRaises(lge.PublishError):
                lge.publish_package(
                    "PkgJ",
                    work,
                    root / "pkgj_after_tamper",
                    seeds=seeds,
                    cells=pkgj_cells,
                    t1_a3_manifest=a3_mpath,
                    prior_manifests={"PkgH": pkgh_tampered / "manifest.json"},
                    machine_class=mc,
                    n_test=_N_TEST_TINY,
                    fold_cache=folds,
                )

            # 4. Cross-size heldout_sha256 binds inputs + targets: identical y_test with altered X_test fails pairing.
            f_109 = folds[(seeds[0], "screened", "strong", syn.B, _N_TEST_TINY)]
            f_218 = folds[(seeds[0], "screened", "strong", 218, _N_TEST_TINY)]
            self.assertEqual(lgs.heldout_sha256(f_109), lgs.heldout_sha256(f_218))
            f_mut = replace(f_218, x_test=f_218.x_test + np.float32(1.0))
            self.assertEqual(f_mut.y_test_sha256, f_109.y_test_sha256)
            self.assertNotEqual(lgs.heldout_sha256(f_mut), lgs.heldout_sha256(f_109))
            eff_spec = next(e for e in lgread.build_a4_effect_list() if e.effect_id == h_sz_id)
            bad_outcomes = [
                lgread.SeedOutcome(
                    cell=hstar_cstr, generator="screened", regime="strong", seed=seeds[0],
                    fold_sha256=f_109.fold_sha256, status="ok", mse=0.5, ratio=0.8, share=0.2,
                    heldout_sha256=lgs.heldout_sha256(f_109), sample_size=syn.B,
                ),
                lgread.SeedOutcome(
                    cell=hstar_cstr, generator="screened", regime="strong", seed=seeds[0],
                    fold_sha256=f_mut.fold_sha256, status="ok", mse=0.4, ratio=0.7, share=0.3,
                    heldout_sha256=lgs.heldout_sha256(f_mut), sample_size=218,
                ),
            ]
            ev_bad = lgread.evaluate_frozen_effects((eff_spec,), bad_outcomes)[0]
            self.assertEqual(ev_bad.pairing_label, lgread.STATUS_HELDOUT_MISMATCH)
            self.assertEqual(ev_bad.summary.status, lgread.STATUS_HELDOUT_MISMATCH)

    def test_pkgj_dependency_manifest_matches_full_registry_enumeration(self) -> None:
        """Astra HIGH 1: PkgJ publication dependency union matches exact lg_registry counts (18350/6270/12080)."""
        dep_targets = lge._pkgj_effect_dependency_targets()
        j_fks: set[lgr.FitKey] = set()
        for _, cell in lgr.iter_tier("PkgJ"):
            for rq in lge._requests_for_package_cell(cell):
                if rq.closed_form_head is None:
                    j_fks.add(rq.fit_key.base_key())
                    for ifk in rq.inner_fit_keys:
                        j_fks.add(ifk.base_key())
        h_refs: set[lgr.FitKey] = set()
        for tier in ("PkgH", "PkgH-B"):
            for _, cell in lgr.iter_tier(tier):
                for rq in lge._requests_for_package_cell(cell):
                    if rq.closed_form_head is not None:
                        continue
                    bsize = rq.fit_key.sample_size
                    cstr = rq.canonical_str.split("@", 1)[0]
                    is_b = bsize > syn.B
                    is_dep = (cstr, bsize) in dep_targets or (
                        rq.role == "head_only" and (rq.cell_label, bsize) in dep_targets
                    )
                    if is_b or is_dep:
                        h_refs.add(rq.fit_key.base_key())
        pub_fks = j_fks | h_refs
        counts = lgr.count_a4_packages()
        pub_exp = counts["PkgJ_publication"]
        dep_exp = counts["PkgJ_dependencies"]
        owners = {fk: lge.tier_key_owner(fk) for fk in pub_fks}
        self.assertEqual(10 * len(pub_fks), pub_exp["unique"])  # type: ignore[index]
        self.assertEqual(
            10 * sum(1 for ow in owners.values() if ow == "PkgJ"),
            pub_exp["incremental"],  # type: ignore[index]
        )
        self.assertEqual(
            10 * sum(1 for ow in owners.values() if ow != "PkgJ"),
            pub_exp["reused"],  # type: ignore[index]
        )
        self.assertEqual(
            10 * sum(1 for ow in owners.values() if ow == "PkgH"),
            dep_exp["from_PkgH_B109"],  # type: ignore[index]
        )
        self.assertEqual(
            10 * sum(1 for ow in owners.values() if ow == "PkgH-B"),
            dep_exp["from_B_block"],  # type: ignore[index]
        )
        # Removing one H* B=109 twin key breaks exact parity!
        hstar_twin_lv = lgr.canonicalize({**lgr.HSTAR, "G": "zero"})
        hstar_twin_fk = lgr.cell_fit_keys(hstar_twin_lv, "screened", "strong", sample_size=syn.B)[0][0].base_key()
        self.assertIn(hstar_twin_fk, pub_fks)
        self.assertNotEqual(10 * len(pub_fks - {hstar_twin_fk}), pub_exp["unique"])  # type: ignore[index]

    def test_pkgj_ten_block_lead_eligibility_and_restored_row_isolation(self) -> None:
        """Astra HIGH 2 & 4: 10-block PkgJ lead eligibility + restored 10th PkgH row cannot flip cell gate."""
        import lg_audit as lga
        import lg_readings as lgread

        h_by_cstr = {c.canonical_str: c for _, c in lgr.iter_tier("PkgH")}
        hb_by_cstr = {c.canonical_str: c for _, c in lgr.iter_tier("PkgH-B")}
        j_by_cstr = {c.canonical_str: c for _, c in lgr.iter_tier("PkgJ")}
        hstar_cstr = lgr.canonical_string(lgr.canonicalize(lgr.HSTAR))
        v1_g_cstr = lgr.canonical_string(lgr.canonicalize(lgr.package_h_named_cells()["v1+G"]))
        hstar_none_cstr = lgr.canonical_string(lgr.canonicalize(lgr.package_h_named_cells()["H*.G=none"]))
        hstar_b218 = lgr.canonical_string(lgr.canonicalize(lgr.HSTAR), sample_size=218)
        a11t_b109 = lgr.canonical_string(lgr.canonicalize(lgr.A11T))
        a11t_b436 = lgr.canonical_string(lgr.canonicalize(lgr.A11T), sample_size=436)
        a11_gc_cstr = lgr.canonical_string(lgr.canonicalize(lgr.package_j_named_cells()["A11.G=c"]))
        a11_none_cstr = lgr.canonical_string(lgr.canonicalize(lgr.package_j_named_cells()["A11.G=none"]))

        pkgh_cells = (
            h_by_cstr[hstar_cstr],
            h_by_cstr[v1_g_cstr],
            h_by_cstr[hstar_none_cstr],
            hb_by_cstr[hstar_b218],
            hb_by_cstr[a11t_b436],
        )
        # Include A11.G=t, A11.G=c (independent on screened), and A11.G=none (depends on PkgH matched_v1).
        pkgj_cells = (
            j_by_cstr[a11t_b109],
            j_by_cstr[a11_gc_cstr],
            j_by_cstr[a11_none_cstr],
        )
        seeds = lgs.CONFIRM_SEEDS

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            work = root / "work"
            t1_dir = root / "t1_bundle"
            a3_meta = root / "t1_a3"
            orig_synth = _synthetic_pkg_cell_result

            # Give A11.G=t distinctly lower moderate MSE than A11.G=c so PkgJ:graph:A11.G=t_vs_c qualifies!
            def _distinct_a11t(
                u: lge.WorkUnit, fold: lgs.GraphFold, *, fail_nonlin_cstr: str | None
            ) -> lge.CellResult:
                res = orig_synth(u, fold, fail_nonlin_cstr=fail_nonlin_cstr)
                if u.cell == a11t_b109 and u.regime == "moderate" and res.pred_raw is not None:
                    ora = res.pred_oracle
                    ols = res.pred_ols_start
                    better = fold.y_test.astype(np.float64)
                    m = lge._score_metrics(
                        lge._ScoreInputs(u.regime, fold.y_test.astype(np.float64), ols, ora, better, better)
                    )
                    return replace(
                        res,
                        pred_raw=better,
                        pred_calibrated=better.copy(),
                        mse_raw=m.mse_raw,
                        mse_calibrated=m.mse_calibrated,
                        ratio=m.ratio,
                        ratio_calibrated=m.ratio_calibrated,
                        share=m.share,
                        share_calibrated=m.share_calibrated,
                    )
                return res

            with mock.patch(f"{__name__}._synthetic_pkg_cell_result", side_effect=_distinct_a11t):
                _, _, folds, mc = _seed_package_fixture(
                    work, seeds=seeds, pkgh_cells=pkgh_cells, pkgj_cells=pkgj_cells
                )
            mc_id = lge.machine_class_id(mc)
            _write_minimal_t1_bundle_manifest(t1_dir, mc, seeds)
            lge.seal_t1_a3_manifest(t1_dir, a3_meta, work_root=work, seeds=seeds, n_test=_N_TEST_TINY)
            a3_mpath = a3_meta / "t1_a3_manifest.json"

            # Delete one PkgH checkpoint on seed 11 BEFORE PkgH seals -> PkgH publishes INCOMPLETE 9/10.
            h109_pair = lgr.cell_fit_keys(lgr.HSTAR, "screened", "strong", sample_size=syn.B)
            assert h109_pair is not None
            u_h109 = lge._bind_unit(
                lge.work_unit_for_fit_key(h109_pair[0][0], seeds[0], levels=lgr.HSTAR),
                None,
                _N_TEST_TINY,
            )
            cdir_h109 = lge.checkpoint_dir(work, lge.key_digest(u_h109, mc_id))
            bkp_h109 = root / "bkp_h109"
            shutil.copytree(cdir_h109, bkp_h109)
            shutil.rmtree(cdir_h109)

            pkgh_inc = root / "pkgh_inc10"
            h_inc = lge.publish_package(
                "PkgH", work, pkgh_inc, seeds=seeds, cells=pkgh_cells,
                t1_a3_manifest=a3_mpath, machine_class=mc, n_test=_N_TEST_TINY,
                fold_cache=folds, allow_incomplete=True, readings_hook=None,
            )
            self.assertEqual(h_inc["publication_status"], "FIXTURE_INCOMPLETE 9/10")

            # Restore the deleted 10th-block checkpoint on disk (and v1.G=none on seed 11 is also on disk!).
            # PkgJ must NOT use restored unsealed PkgH rows to pass A11.G=none's cell gate!
            shutil.copytree(bkp_h109, cdir_h109)
            pkgj_inc = root / "pkgj_inc10"
            j_inc = lge.publish_package(
                "PkgJ", work, pkgj_inc, seeds=seeds, cells=pkgj_cells,
                t1_a3_manifest=a3_mpath, prior_manifests={"PkgH": pkgh_inc / "manifest.json"},
                machine_class=mc, n_test=_N_TEST_TINY, fold_cache=folds, readings_hook=None,
            )
            lga.audit_package_bundle(
                pkgj_inc, t1_a3_manifest_path=a3_mpath, prior_bundle_dirs={"PkgH": pkgh_inc}, work_root=work
            )

            # Astra HIGH 2: A11.G=none (depends on PkgH v1.G=none matched_v1) CANNOT pass screened gates
            # even with the 10th row restored on disk; A11.G=t (zero PkgH deps on screened) STILL passes!
            v_none_scr = j_inc["verdicts"][a11_none_cstr]["per_generator"]["screened"]
            self.assertEqual(v_none_scr["X-M"], "incomplete")
            self.assertEqual(v_none_scr["X-S"], "incomplete")
            self.assertEqual(v_none_scr["X-N"], "incomplete")
            self.assertFalse(j_inc["verdicts"][a11_none_cstr]["exploratory_supported"])

            v_a11t_scr = j_inc["verdicts"][a11t_b109]["per_generator"]["screened"]
            self.assertEqual(v_a11t_scr["X-M"], lge.VERDICT_PASS)
            self.assertEqual(v_a11t_scr["X-S"], lge.VERDICT_PASS)
            self.assertEqual(v_a11t_scr["X-N"], lge.VERDICT_PASS)

            # Astra HIGH 4: build_lead_list on 10 synthetic blocks selects the independent 10-block
            # PkgJ effect into the sealed lead list while excluding 9-block PkgH-dependent effects!
            lead_dir = root / "leads_10block"
            sealed = lge.build_lead_list(
                pkgh_inc, pkgj_inc, lead_dir,
                t1_a3_manifest_path=a3_mpath, work_root=work, allow_incomplete=True,
            )
            eff_lead_ids = {ld.lead_id for ld in sealed.leads if ld.kind == "effect"}  # type: ignore[attr-defined]
            self.assertIn("PkgJ:graph:A11.G=t_vs_c:screened:moderate", eff_lead_ids)
            self.assertNotIn("PkgJ:graph:A11.G=t_vs_c:nonlin:moderate", eff_lead_ids)
            self.assertNotIn("PkgJ:size:A11t@b436_vs_b109:screened:moderate", eff_lead_ids)
            self.assertNotIn("PkgJ:size:H*@b218_vs_b109:screened:moderate", eff_lead_ids)
            self.assertNotIn("PkgJ:graph:A11.G=none_vs_c:screened:moderate", eff_lead_ids)

            # Sol HIGH 6 / Opus M2: sealing without allow_incomplete refuses incomplete PkgH,
            # while allow_incomplete=True seals and authorizes the independent PkgJ lead for dispatch
            # and keeps excluded PkgH-dependent leads unauthorized!
            approval_sha = "6" * 64
            with self.assertRaises(lge.ReplicationGateError):
                lge.seal_run_manifest(
                    root / "rm_inc_default.json",
                    approved=True,
                    approval_digest=approval_sha,
                    lead_list_dir=lead_dir,
                    discovery_manifests={
                        "PkgH": pkgh_inc / "manifest.json",
                        "PkgJ": pkgj_inc / "manifest.json",
                    },
                    t1_a3_manifest_path=a3_mpath,
                    work_root=work,
                )
            rm_inc = root / "rm_inc_ok.json"
            rm_payload = lge.seal_run_manifest(
                rm_inc,
                approved=True,
                approval_digest=approval_sha,
                lead_list_dir=lead_dir,
                discovery_manifests={
                    "PkgH": pkgh_inc / "manifest.json",
                    "PkgJ": pkgj_inc / "manifest.json",
                },
                t1_a3_manifest_path=a3_mpath,
                work_root=work,
                allow_incomplete=True,
            )
            self.assertTrue(rm_payload.get("allow_incomplete_discovery"))
            auth_inc = lge.ReplicationAuth(
                rm_inc,
                pkgh_inc / "manifest.json",
                pkgj_inc / "manifest.json",
                t1_a3_manifest_path=a3_mpath,
                work_root=work,
                allow_incomplete=True,
            )
            rep_state = lge.verify_replication_auth(auth_inc)
            self.assertIsNotNone(rep_state.a4_approval)

            # Independent PkgJ effect endpoint (A11.G=t on screened/moderate) is authorized on seed 21.
            j_named = lgr.package_j_named_cells()
            indep_pair = lgr.cell_fit_keys(j_named["A11.G=t"], "screened", "moderate", sample_size=syn.B)
            assert indep_pair is not None
            indep_unit = lge.work_unit_for_fit_key(indep_pair[0][0], 21, tier="A4-Rep")
            lge._authorize_replication_unit(indep_unit, auth_inc, rep_state)

            # Excluded PkgH-dependent effect endpoint (A11.G=none on screened/moderate) stays unauthorized.
            dep_pair = lgr.cell_fit_keys(j_named["A11.G=none"], "screened", "moderate", sample_size=syn.B)
            assert dep_pair is not None
            dep_unit = lge.work_unit_for_fit_key(dep_pair[0][0], 21, tier="A4-Rep")
            with self.assertRaises(lge.ReplicationGateError):
                lge._authorize_replication_unit(dep_unit, auth_inc, rep_state)

            # Explicitly disallowing incomplete on ReplicationAuth refuses the incomplete run manifest.
            with self.assertRaises(lge.ReplicationGateError):
                lge.verify_replication_auth(
                    lge.ReplicationAuth(
                        rm_inc,
                        pkgh_inc / "manifest.json",
                        pkgj_inc / "manifest.json",
                        t1_a3_manifest_path=a3_mpath,
                        work_root=work,
                        allow_incomplete=False,
                    )
                )


class PackageCliTests(unittest.TestCase):
    """Piece 4: CLI --experiment run/publish --tier wiring and refusal gates."""

    def test_cli_run_tier_wiring_and_refusals(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            out_dir = root / "work"
            enum_calls: list[tuple[str, tuple[int, ...], bool]] = []
            run_calls: list[tuple[int, Path]] = []

            def _fake_enum(
                tier: str, seeds: tuple[int, ...], *, batch: str = "all", incremental_only: bool = False
            ) -> tuple[lge.WorkUnit, ...]:
                enum_calls.append((tier, tuple(seeds), incremental_only))
                return ()

            def _fake_run(units: tuple[lge.WorkUnit, ...], work_root: Path, **kw: object) -> lge.RunSummary:
                run_calls.append((len(units), work_root))
                return lge.RunSummary(0, 0, 0, 0, (), ())

            # Prepare a real sealed PkgH bundle (with B-block) and one without B-block.
            h_by_cstr = {c.canonical_str: c for _, c in lgr.iter_tier("PkgH")}
            hb_by_cstr = {c.canonical_str: c for _, c in lgr.iter_tier("PkgH-B")}
            hstar_cstr = lgr.canonical_string(lgr.canonicalize(lgr.HSTAR))
            hstar_218 = lgr.canonical_string(lgr.canonicalize(lgr.HSTAR), sample_size=218)
            pkgh_work = root / "pkgh_work"
            _, _, folds, mc = _seed_package_fixture(
                pkgh_work,
                seeds=lgs.DEV_SEEDS,
                pkgh_cells=(h_by_cstr[hstar_cstr], hb_by_cstr[hstar_218]),
                pkgj_cells=(),
                mc=lge.detect_machine_class(),
            )
            _write_minimal_t1_bundle_manifest(root / "t1_b", mc, lgs.DEV_SEEDS)
            lge.seal_t1_a3_manifest(
                root / "t1_b", root / "t1_a3", work_root=pkgh_work, seeds=lgs.DEV_SEEDS, n_test=_N_TEST_TINY
            )
            a3_m = root / "t1_a3" / "t1_a3_manifest.json"
            pkgh_with_b = root / "pkgh_with_b"
            lge.publish_package(
                "PkgH", pkgh_work, pkgh_with_b, seeds=lgs.DEV_SEEDS,
                cells=(h_by_cstr[hstar_cstr], hb_by_cstr[hstar_218]),
                t1_a3_manifest=a3_m, machine_class=mc, n_test=_N_TEST_TINY, fold_cache=folds,
            )
            pkgh_no_b = root / "pkgh_no_b"
            lge.publish_package(
                "PkgH", pkgh_work, pkgh_no_b, seeds=lgs.DEV_SEEDS,
                cells=(h_by_cstr[hstar_cstr],),
                t1_a3_manifest=a3_m, machine_class=mc, n_test=_N_TEST_TINY, fold_cache=folds,
            )

            # PkgJ without --prior-manifest PkgH=... or without B-block is refused pre-dispatch.
            with self.assertRaises(ValueError):
                lge.main(["--experiment", "run", "--tier", "PkgJ", "--seeds", "dev", "--out", str(out_dir)])
            with self.assertRaises(ValueError):
                lge.main([
                    "--experiment", "run", "--tier", "PkgJ", "--seeds", "dev", "--out", str(out_dir),
                    "--prior-manifest", f"PkgH={pkgh_no_b / 'manifest.json'}",
                ])

            with (
                mock.patch.object(lge, "enumerate_tier_work_units", side_effect=_fake_enum),
                mock.patch.object(lge, "run_workers", side_effect=_fake_run),
            ):
                rc1 = lge.main([
                    "--experiment", "run", "--tier", "PkgH", "--seeds", "dev", "--out", str(out_dir)
                ])
                # Even without --incremental-only flag, PkgJ forces incremental_only=True.
                rc2 = lge.main([
                    "--experiment", "run", "--tier", "PkgJ", "--seeds", "dev", "--out", str(out_dir),
                    "--prior-manifest", f"PkgH={pkgh_with_b / 'manifest.json'}",
                ])
                rc3 = lge.main([
                    "--experiment", "run", "--tier", "T1", "--seeds", "dev", "--out", str(out_dir)
                ])
            self.assertEqual((rc1, rc2, rc3), (0, 0, 0))
            self.assertEqual(
                enum_calls,
                [
                    ("PkgH", lgs.DEV_SEEDS, False),
                    ("PkgJ", lgs.DEV_SEEDS, True),
                    ("T1", lgs.DEV_SEEDS, False),
                ],
            )
            self.assertEqual(len(run_calls), 3)

            for bad_tier in ("T2a", "T2b", "T3", "T4a", "T4b", "T4c", "T4d", "A4-Rep"):
                with self.assertRaises(ValueError):
                    lge.main([
                        "--experiment", "run", "--tier", bad_tier, "--seeds", "dev", "--out", str(out_dir)
                    ])
            with self.assertRaises(ValueError):
                lge.main([
                    "--experiment", "run", "--tier", "PkgH", "--seeds", "dev", "--out", str(PROJECT / "bad_out")
                ])

    def test_cli_publish_tier_wiring_and_refusals(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            work_dir = root / "work"
            out_dir = root / "bundle"
            a3_path = root / "t1_a3_manifest.json"
            pkgh_man = root / "pkgh" / "manifest.json"
            pkg_calls: list[tuple[str, Path, Path, dict[str, object]]] = []
            t1_calls: list[tuple[Path, Path]] = []

            def _fake_pub_pkg(tier: str, w: Path, o: Path, **kw: object) -> dict[str, object]:
                pkg_calls.append((tier, w, o, dict(kw)))
                return {}

            def _fake_pub_t1(w: Path, o: Path, **kw: object) -> dict[str, object]:
                t1_calls.append((w, o))
                return {}

            with (
                mock.patch.object(lge, "publish_package", side_effect=_fake_pub_pkg),
                mock.patch.object(lge, "publish", side_effect=_fake_pub_t1),
            ):
                rc_h = lge.main([
                    "--experiment", "publish", "--tier", "PkgH",
                    "--work", str(work_dir), "--out", str(out_dir),
                    "--t1-a3-manifest", str(a3_path), "--seeds", "dev",
                ])
                rc_j = lge.main([
                    "--experiment", "publish", "--tier", "PkgJ",
                    "--work", str(work_dir), "--out", str(out_dir),
                    "--t1-a3-manifest", str(a3_path),
                    "--prior-manifest", f"PkgH={pkgh_man}", "--seeds", "dev",
                ])
                rc_t1 = lge.main([
                    "--experiment", "publish", "--tier", "T1",
                    "--work", str(work_dir), "--out", str(out_dir), "--seeds", "dev",
                ])
            self.assertEqual((rc_h, rc_j, rc_t1), (0, 0, 0))
            self.assertEqual(len(t1_calls), 1)
            self.assertEqual(len(pkg_calls), 2)
            self.assertEqual(pkg_calls[0][0], "PkgH")
            self.assertEqual(pkg_calls[0][3]["t1_a3_manifest"], a3_path)
            self.assertEqual(pkg_calls[1][0], "PkgJ")
            self.assertEqual(pkg_calls[1][3]["prior_manifests"], {"PkgH": pkgh_man})

            for bad_tier in ("T2a", "T3", "A4-Rep"):
                with self.assertRaises(ValueError):
                    lge.main([
                        "--experiment", "publish", "--tier", bad_tier,
                        "--work", str(work_dir), "--out", str(out_dir), "--seeds", "dev",
                    ])
            with self.assertRaises(ValueError):
                lge.main([
                    "--experiment", "publish", "--tier", "PkgH",
                    "--work", str(work_dir), "--out", str(PROJECT / "bad_pub"),
                    "--t1-a3-manifest", str(a3_path), "--seeds", "dev",
                ])
            with self.assertRaises(ValueError):
                lge.main([
                    "--experiment", "publish", "--tier", "PkgH",
                    "--work", str(work_dir), "--out", str(out_dir), "--seeds", "dev",
                ])
            with self.assertRaises(ValueError):
                lge.main([
                    "--experiment", "publish", "--tier", "PkgJ",
                    "--work", str(work_dir), "--out", str(out_dir),
                    "--t1-a3-manifest", str(a3_path),
                    "--prior-manifest", "malformed_no_eq", "--seeds", "dev",
                ])


class ReadingsHookIntegrationTests(unittest.TestCase):
    """Connect readings_hook to lg_readings.py including live diag_attn_perm via lg_models."""

    def test_default_model_readings_hook_computes_cf_probe_and_live_diag_attn_perm(self) -> None:
        import lg_readings as lgread

        cfg = syn.FitConfig(epochs=2, lr=3e-3, hidden=16, dropout=0.0)
        mc = lge.detect_machine_class(image_id=lge.PINNED_ARM64_IMAGE_ID)
        mc_id = lge.machine_class_id(mc)

        # 1. T1 cell (A00 on twohop strong, 2 in-edges into CPI) runs default_model_readings_hook
        # automatically in run_work_units, writing readings.json while keeping forecasts bit-identical.
        fold_two = _tiny_fold("twohop", "strong", seed=5)
        a00_spec = lgm.cell_spec("A00")
        res_no_hook = lge.fit_cell(fold_two, 5, a00_spec, cfg=cfg, readings_hook=None)
        readings_buf: dict[str, object] = {}
        res_with_hook = lge.fit_cell(
            fold_two, 5, a00_spec, cfg=cfg,
            readings_hook=lge.default_model_readings_hook, readings_out=readings_buf,
        )
        assert res_no_hook.pred_raw is not None and res_with_hook.pred_raw is not None
        assert res_no_hook.pred_calibrated is not None and res_with_hook.pred_calibrated is not None
        np.testing.assert_array_equal(res_no_hook.pred_raw, res_with_hook.pred_raw)
        np.testing.assert_array_equal(res_no_hook.pred_calibrated, res_with_hook.pred_calibrated)
        self.assertEqual(res_no_hook.trained_sha, res_with_hook.trained_sha)

        self.assertEqual(set(readings_buf["cf"]), set(lgread.CF_ALPHA_SPECS))  # type: ignore[arg-type]
        probe_keys = list(readings_buf["probe"])  # type: ignore[arg-type]
        self.assertTrue(probe_keys[0].startswith("probe.pb."))
        self.assertIn("probe.pb.h0", probe_keys)
        self.assertIn("probe.pb.h0_h2", probe_keys)
        self.assertIn("probe.e3.h0_h2", probe_keys)

        ap = readings_buf["diag_attn_perm"]  # type: ignore[index]
        self.assertEqual(ap["status"], lgread.STATUS_OK)  # type: ignore[index]
        self.assertGreaterEqual(ap["n_eligible_groups"], 1)  # type: ignore[index]
        self.assertGreaterEqual(ap["n_eligible_edges"], 2)  # type: ignore[index]
        self.assertTrue(math.isfinite(ap["mse_change"]))  # type: ignore[index]
        self.assertEqual(len(ap["g_base"]), len(fold_two.y_test))  # type: ignore[index]
        self.assertEqual(len(ap["g_perm"]), len(fold_two.y_test))  # type: ignore[index]

        # Saved g_base/g_perm support shrunk cells (xs/xr) without refitting (A3 sec 4).
        shrunk_zero = lgread.diag_attn_perm_for_shrunk_cell(
            lgread.ShrunkAttnPermInputs(
                y_test=fold_two.y_test,
                edge_index=np.asarray(ap["edge_index"], dtype=np.int64),  # type: ignore[index]
                edge_type=np.asarray(ap["edge_type"], dtype=np.int64),  # type: ignore[index]
                pred_head=res_with_hook.pred_head,  # type: ignore[arg-type]
                target_scale=float(res_with_hook.target_scale),  # type: ignore[arg-type]
                g_base=np.asarray(ap["g_base"], dtype=np.float64),  # type: ignore[index]
                g_perm=np.asarray(ap["g_perm"], dtype=np.float64),  # type: ignore[index]
                c_raw=0.0,
                s_level="xs",
                sc_level=str(ap["sc_level"]),  # type: ignore[index]
                g_level=str(ap["g_level"]),  # type: ignore[index]
                norm_mode=str(ap["norm_mode"]),  # type: ignore[index]
            )
        )
        self.assertEqual(shrunk_zero.mse_change, 0.0)

        # 2. run_work_units runs default_model_readings_hook automatically and persists readings.json.
        u_a00 = lge.WorkUnit("T1", 5, "twohop", "strong", "A00", "full", n_train=_B_TINY)
        with tempfile.TemporaryDirectory() as td:
            work = Path(td) / "work"
            summary = lge.run_work_units(
                (u_a00,), work, cfg=cfg, n_test=_N_TEST_TINY, machine_class=mc
            )
            self.assertEqual(summary.executed, 1)
            self.assertEqual(summary.corrupt, ())
            cdir = lge.checkpoint_dir(
                work, lge.key_digest(u_a00, mc_id, cfg=cfg, n_test=_N_TEST_TINY)
            )
            self.assertTrue((cdir / "readings.json").is_file())
            meta = json.loads((cdir / "meta.json").read_text(encoding="utf-8"))
            self.assertIn("readings_sha256", meta)
            saved = json.loads((cdir / "readings.json").read_text(encoding="utf-8"))
            self.assertEqual(saved["diag_attn_perm"]["status"], lgread.STATUS_OK)

        # 3. Inapplicable (SC=mean, G=zero) and single-edge (known1hop) diag_attn_perm statuses.
        mean_spec = lgm.cell_spec_from_factors(lgr.make_levels(SC="mean"), name="sc_mean")
        zero_spec = lgm.cell_spec_from_factors(lgr.make_levels(G="zero"), name="g_zero")
        r_mean: dict[str, object] = {}
        r_zero: dict[str, object] = {}
        r_k1h: dict[str, object] = {}
        lge.fit_cell(
            fold_two, 5, mean_spec, cfg=cfg,
            edges_override=lgs.edges_for_a3(fold_two, "c", seed=5),
            readings_hook=lge.default_model_readings_hook, readings_out=r_mean,
        )
        lge.fit_cell(
            fold_two, 5, zero_spec, cfg=cfg,
            edges_override=lgs.edges_for_a3(fold_two, "zero", seed=5),
            readings_hook=lge.default_model_readings_hook, readings_out=r_zero,
        )
        lge.fit_cell(
            _tiny_fold("known1hop", "strong", seed=5), 5, a00_spec, cfg=cfg,
            readings_hook=lge.default_model_readings_hook, readings_out=r_k1h,
        )
        self.assertEqual(r_mean["diag_attn_perm"]["status"], lgread.STATUS_NOT_APPLICABLE)  # type: ignore[index]
        self.assertEqual(r_zero["diag_attn_perm"]["status"], lgread.STATUS_NOT_APPLICABLE)  # type: ignore[index]
        self.assertEqual(r_k1h["diag_attn_perm"]["status"], lgread.STATUS_NO_ELIGIBLE_EDGE)  # type: ignore[index]

        # 4. Live permute path actually changes forecasts and produces nonzero mse_change when readout is live.
        g10_live_spec = lgm.cell_spec_from_factors(
            lgr.make_levels(G="t", N="x", I="i3"), name="live_perm_probe"
        )
        r_live: dict[str, object] = {}
        res_live = lge.fit_cell(
            fold_two, 5, g10_live_spec, cfg=cfg,
            edges_override=lgs.edges_for_a3(fold_two, "t", seed=5),
            readings_hook=lge.default_model_readings_hook, readings_out=r_live,
        )
        ap_live = r_live["diag_attn_perm"]  # type: ignore[index]
        self.assertEqual(ap_live["status"], lgread.STATUS_OK)  # type: ignore[index]
        self.assertNotEqual(ap_live["g_base"], ap_live["g_perm"])  # type: ignore[index]
        self.assertNotEqual(ap_live["mse_change"], 0.0)  # type: ignore[index]
        shrunk_xs = lgread.diag_attn_perm_for_shrunk_cell(
            lgread.ShrunkAttnPermInputs(
                y_test=fold_two.y_test,
                edge_index=np.asarray(ap_live["edge_index"], dtype=np.int64),  # type: ignore[index]
                edge_type=np.asarray(ap_live["edge_type"], dtype=np.int64),  # type: ignore[index]
                pred_head=res_live.pred_head,  # type: ignore[arg-type]
                target_scale=float(res_live.target_scale),  # type: ignore[arg-type]
                g_base=np.asarray(ap_live["g_base"], dtype=np.float64),  # type: ignore[index]
                g_perm=np.asarray(ap_live["g_perm"], dtype=np.float64),  # type: ignore[index]
                c_raw=1.5,
                s_level="xs",
                sc_level=str(ap_live["sc_level"]),  # type: ignore[index]
                g_level=str(ap_live["g_level"]),  # type: ignore[index]
                norm_mode=str(ap_live["norm_mode"]),  # type: ignore[index]
            )
        )
        shrunk_xr = lgread.diag_attn_perm_for_shrunk_cell(
            lgread.ShrunkAttnPermInputs(
                y_test=fold_two.y_test,
                edge_index=np.asarray(ap_live["edge_index"], dtype=np.int64),  # type: ignore[index]
                edge_type=np.asarray(ap_live["edge_type"], dtype=np.int64),  # type: ignore[index]
                pred_head=res_live.pred_head,  # type: ignore[arg-type]
                target_scale=float(res_live.target_scale),  # type: ignore[arg-type]
                g_base=np.asarray(ap_live["g_base"], dtype=np.float64),  # type: ignore[index]
                g_perm=np.asarray(ap_live["g_perm"], dtype=np.float64),  # type: ignore[index]
                c_raw=1.5,
                s_level="xr",
                sc_level=str(ap_live["sc_level"]),  # type: ignore[index]
                g_level=str(ap_live["g_level"]),  # type: ignore[index]
                norm_mode=str(ap_live["norm_mode"]),  # type: ignore[index]
            )
        )
        self.assertNotEqual(shrunk_xs.mse_change, shrunk_xr.mse_change)

    def test_default_package_readings_hook_computes_pair_readings_on_publish(self) -> None:
        import lg_readings as lgread

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            work = root / "work"
            t1_dir = root / "t1_bundle"
            a3_meta = root / "t1_a3"
            pkgh_cells, _, folds, mc = _seed_package_fixture(work, seeds=lgs.DEV_SEEDS)
            _write_minimal_t1_bundle_manifest(t1_dir, mc, lgs.DEV_SEEDS)
            lge.seal_t1_a3_manifest(
                t1_dir, a3_meta, work_root=work, seeds=lgs.DEV_SEEDS, n_test=_N_TEST_TINY
            )
            h_manifest = lge.publish_package(
                "PkgH",
                work,
                root / "pkgh_out",
                seeds=lgs.DEV_SEEDS,
                cells=pkgh_cells,
                t1_a3_manifest=a3_meta / "t1_a3_manifest.json",
                machine_class=mc,
                n_test=_N_TEST_TINY,
                fold_cache=folds,
                readings_hook=lge.default_package_readings_hook,
            )
            summary = h_manifest["readings_summary"]
            self.assertIn("pair_readings", summary)
            first_cell = pkgh_cells[0].canonical_str
            rec = summary["pair_readings"][first_cell]["screened"]["strong"]["5"]
            self.assertEqual(rec["tie"]["status"], lgread.STATUS_OK)
            self.assertEqual(rec["comb50"]["arm5_status"], lgread.STATUS_OK)
            self.assertIsNotNone(rec["comb50"]["delta_vs_arm5"])
            self.assertEqual(rec["enc"]["status"], lgread.STATUS_OK)


class ReplicationDispatchGateTests(unittest.TestCase):
    """Sol CRITICAL #1 & A4 rev 3 (4.8.6, 4.8.8): committed run-manifest & lg_readings dispatch gate."""

    _shared_td: tempfile.TemporaryDirectory[str]
    _pkgh_m: Path
    _pkgj_m: Path
    _bundle_digests: dict[str, str]
    _a3_mpath: Path
    _work_disc: Path

    @classmethod
    def setUpClass(cls) -> None:
        cls._shared_td = tempfile.TemporaryDirectory()
        root = Path(cls._shared_td.name)
        (
            cls._pkgh_m,
            cls._pkgj_m,
            cls._bundle_digests,
            cls._a3_mpath,
            cls._work_disc,
        ) = cls._write_discovery_bundles(root)

    @classmethod
    def tearDownClass(cls) -> None:
        cls._shared_td.cleanup()

    @staticmethod
    def _hstar_rep_unit(gen: str, reg: str, seed: int = 21) -> lge.WorkUnit:
        pair = lgr.cell_fit_keys(lgr.HSTAR, gen, reg, sample_size=syn.B)
        assert pair is not None
        fk = pair[0][0]
        return lge.work_unit_for_fit_key(fk, seed, levels=lgr.HSTAR)

    @staticmethod
    def _write_discovery_bundles(
        root: Path,
    ) -> tuple[Path, Path, dict[str, str], Path, Path]:
        h_by_cstr = {c.canonical_str: c for _, c in lgr.iter_tier("PkgH")}
        hb_by_cstr = {c.canonical_str: c for _, c in lgr.iter_tier("PkgH-B")}
        j_by_cstr = {c.canonical_str: c for _, c in lgr.iter_tier("PkgJ")}
        hstar_cstr = lgr.canonical_string(lgr.canonicalize(lgr.HSTAR))
        v1_g_cstr = lgr.canonical_string(lgr.canonicalize(lgr.package_h_named_cells()["v1+G"]))
        hstar_218 = lgr.canonical_string(lgr.canonicalize(lgr.HSTAR), sample_size=218)
        a11t_cstr = lgr.canonical_string(lgr.canonicalize(lgr.A11T))
        work_disc = root / "work_disc"
        pkgh_cells, pkgj_cells, folds, mc = _seed_package_fixture(
            work_disc,
            seeds=lgs.CONFIRM_SEEDS,
            pkgh_cells=(h_by_cstr[hstar_cstr], h_by_cstr[v1_g_cstr], hb_by_cstr[hstar_218]),
            pkgj_cells=(j_by_cstr[a11t_cstr],),
        )
        t1_dir = root / "t1_disc"
        a3_meta = root / "t1_a3_disc"
        _write_minimal_t1_bundle_manifest(t1_dir, mc, lgs.CONFIRM_SEEDS)
        lge.seal_t1_a3_manifest(
            t1_dir, a3_meta, work_root=work_disc, seeds=lgs.CONFIRM_SEEDS, n_test=_N_TEST_TINY
        )
        a3_mpath = a3_meta / "t1_a3_manifest.json"
        pkgh_dir = root / "pkgh"
        pkgj_dir = root / "pkgj"
        lge.publish_package(
            "PkgH",
            work_disc,
            pkgh_dir,
            seeds=lgs.CONFIRM_SEEDS,
            cells=pkgh_cells,
            t1_a3_manifest=a3_mpath,
            machine_class=mc,
            n_test=_N_TEST_TINY,
            fold_cache=folds,
        )
        lge.publish_package(
            "PkgJ",
            work_disc,
            pkgj_dir,
            seeds=lgs.CONFIRM_SEEDS,
            cells=pkgj_cells,
            t1_a3_manifest=a3_mpath,
            prior_manifests={"PkgH": pkgh_dir / "manifest.json"},
            machine_class=mc,
            n_test=_N_TEST_TINY,
            fold_cache=folds,
        )
        pkgh_path = pkgh_dir / "manifest.json"
        pkgj_path = pkgj_dir / "manifest.json"
        return (
            pkgh_path,
            pkgj_path,
            {
                "PkgH": hashlib.sha256(pkgh_path.read_bytes()).hexdigest(),
                "PkgJ": hashlib.sha256(pkgj_path.read_bytes()).hexdigest(),
            },
            a3_mpath,
            work_disc,
        )

    @staticmethod
    def _make_hstar_effect_lead(gen: str = "screened", reg: str = "moderate") -> object:
        import lg_readings as lgread

        hstar_cstr = lgr.canonical_string(lgr.canonicalize(lgr.HSTAR))
        spec = next(
            e
            for e in lgread.build_a4_effect_list()
            if e.cell_a_canonical == hstar_cstr
            and e.generator == gen
            and e.regime == reg
            and e.cell_a_sample_size == syn.B
            and e.cell_b_sample_size == syn.B
        )
        support = lgread.effect_fit_key_support(
            spec.cell_a_canonical,
            spec.cell_b_canonical,
            spec.generator,
            spec.regime,
            sample_sizes=(spec.cell_a_sample_size, spec.cell_b_sample_size),
        )
        return lgread.LeadSpec(
            lead_id=spec.effect_id,
            kind="effect",
            family=spec.family,
            cell=spec.cell_a_canonical,
            comparator=spec.cell_b_canonical,
            generator=spec.generator,
            regime=spec.regime,
            response=spec.response,
            expected_sign=1,
            discovery_estimate=0.05,
            discovery_ci_low=0.01,
            discovery_ci_high=0.09,
            sample_size_a=spec.cell_a_sample_size,
            sample_size_b=spec.cell_b_sample_size,
            fit_key_support=support,
        )

    def test_replication_dispatch_gate(self) -> None:
        import lg_readings as lgread

        approval_sha = "3" * 64
        eff_sha = lgread.effects_sha256(lgread.build_a4_effect_list())
        mc = lge.detect_machine_class(image_id=lge.PINNED_ARM64_IMAGE_ID)
        lead = self._make_hstar_effect_lead("screened", "moderate")
        u_allowed = self._hstar_rep_unit("screened", "moderate", seed=21)
        # Unselected cell (H*.D=d32) not in any derived discovery lead's support.
        d32_lv = lgr.package_h_named_cells()["H*.D=d32"]
        d32_pair = lgr.cell_fit_keys(d32_lv, "screened", "moderate", sample_size=syn.B)
        assert d32_pair is not None
        u_wrong_gen = lge.work_unit_for_fit_key(d32_pair[0][0], 21, levels=d32_lv)
        u_t1_rep = lge.WorkUnit("T1", 21, "screened", "moderate", "A00", "full")

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            work = root / "work"
            pkgh_m, pkgj_m = self._pkgh_m, self._pkgj_m
            bundle_digests = dict(self._bundle_digests)
            a3_mpath, work_disc = self._a3_mpath, self._work_disc

            lead_dir = root / "leads_valid"
            lge.build_lead_list(
                pkgh_m.parent,
                pkgj_m.parent,
                lead_dir,
                t1_a3_manifest_path=a3_mpath,
                work_root=work_disc,
            )
            rm_path = root / "run_manifest.json"
            lge.seal_run_manifest(
                rm_path,
                approved=True,
                approval_digest=approval_sha,
                lead_list_dir=lead_dir,
                discovery_manifests={"PkgH": pkgh_m, "PkgJ": pkgj_m},
                effects_sha256=eff_sha,
                t1_a3_manifest_path=a3_mpath,
                work_root=work_disc,
            )
            valid_auth = lge.ReplicationAuth(
                run_manifest_path=rm_path,
                pkgh_manifest_path=pkgh_m,
                pkgj_manifest_path=pkgj_m,
                t1_a3_manifest_path=a3_mpath,
                work_root=work_disc,
            )

            # Case 1: seed 21-30 unit before lead digest / without ReplicationAuth refused everywhere.
            with self.assertRaises(lge.ReplicationGateError):
                lge.run_work_units((u_allowed,), work, machine_class=mc, n_test=_N_TEST_TINY)
            with self.assertRaises(lge.ReplicationGateError):
                lge.run_workers((u_allowed,), work, workers=1, machine_class=mc, n_test=_N_TEST_TINY)
            with self.assertRaises(lge.ReplicationGateError):
                lge.run_work_units((u_t1_rep,), work, machine_class=mc, n_test=_N_TEST_TINY)
            env_no_auth = lge._ExecEnv(
                work_root=work,
                mc=mc,
                mc_id=lge.machine_class_id(mc),
                registry=tuple(lgm.REGISTRY),
                spec_by_name={s.name: s for s in lgm.REGISTRY},
                reg_sha=lgm.registry_sha256(lgm.REGISTRY),
                app_sha=lge.applicability_sha256(lge.build_applicability(lgm.REGISTRY)),
                script_hashes=lge.script_source_hashes(),
                fold_cache={},
                inner_fold_cache={},
                after_stage_hook=None,
            )
            with self.assertRaises(lge.ReplicationGateError):
                lge._run_one_unit(env_no_auth, u_allowed)

            # Case 2: listed cell on a generator its lead does NOT name is refused.
            with self.assertRaises(lge.ReplicationGateError):
                lge.run_work_units(
                    (u_wrong_gen,), work, machine_class=mc, n_test=_N_TEST_TINY,
                    replication_auth=valid_auth,
                )

            # Case 2b: forged registry_fit_key label that disagrees with actual executable config is refused.
            forged_label_unit = replace(u_wrong_gen, registry_fit_key=u_allowed.registry_fit_key)
            with self.assertRaises(lge.ReplicationGateError):
                lge.run_work_units(
                    (forged_label_unit,), work, machine_class=mc, n_test=_N_TEST_TINY,
                    replication_auth=valid_auth,
                )

            # Case 3a: unapproved run manifest is refused.
            unapproved_rm = root / "run_manifest_unapproved.json"
            lge.seal_run_manifest(
                unapproved_rm,
                approved=False,
                approval_digest=approval_sha,
                lead_list_dir=lead_dir,
                discovery_manifests={"PkgH": pkgh_m, "PkgJ": pkgj_m},
                effects_sha256=eff_sha,
            )
            with self.assertRaises(lge.ReplicationGateError):
                lge.run_work_units(
                    (u_allowed,), work, machine_class=mc, n_test=_N_TEST_TINY,
                    replication_auth=lge.ReplicationAuth(unapproved_rm, pkgh_m, pkgj_m),
                )

            # Case 3b: re-sealed lead list whose digest disagrees with committed run manifest is refused.
            rogue_dir = root / "leads_rogue"
            lgread.seal_lead_list(
                rogue_dir,
                [self._make_hstar_effect_lead("nonlin", "moderate")],  # type: ignore[list-item]
                effects_sha256=eff_sha,
                discovery_bundle_digests=bundle_digests,
            )
            with self.assertRaises(lge.ReplicationGateError):
                lge.run_work_units(
                    (u_wrong_gen,), work, machine_class=mc, n_test=_N_TEST_TINY,
                    replication_auth=replace(valid_auth, lead_list_dir=rogue_dir),
                )

            # Case 3c: tampered or missing files inside PkgJ discovery bundle are refused.
            bad_pkgj_dir = root / "pkgj_tampered"
            shutil.copytree(pkgj_m.parent, bad_pkgj_dir)
            (bad_pkgj_dir / "rows.csv").unlink()
            with self.assertRaises(lge.ReplicationGateError):
                lge.run_work_units(
                    (u_allowed,), work, machine_class=mc, n_test=_N_TEST_TINY,
                    replication_auth=replace(valid_auth, pkgj_manifest_path=bad_pkgj_dir / "manifest.json"),
                )
            bad_pkgj_dir2 = root / "pkgj_tampered2"
            shutil.copytree(pkgj_m.parent, bad_pkgj_dir2)
            with (bad_pkgj_dir2 / "rows.csv").open("a", encoding="utf-8") as fh:
                fh.write("# tamper\n")
            with self.assertRaises(lge.ReplicationGateError):
                lge.run_work_units(
                    (u_allowed,), work, machine_class=mc, n_test=_N_TEST_TINY,
                    replication_auth=replace(valid_auth, pkgj_manifest_path=bad_pkgj_dir2 / "manifest.json"),
                )

            # Case 3d: fabricated effect lead outside frozen A4 effect list is refused at seal & verify.
            fake_lead = replace(lead, lead_id="L1:screened:moderate")  # type: ignore[arg-type]
            fake_lead_dir = root / "leads_fake"
            lgread.seal_lead_list(
                fake_lead_dir,
                [fake_lead],
                effects_sha256=eff_sha,
                discovery_bundle_digests=bundle_digests,
            )
            with self.assertRaises(lge.ReplicationGateError):
                lge.seal_run_manifest(
                    root / "rm_fake_lead.json",
                    approved=True,
                    approval_digest=approval_sha,
                    lead_list_dir=fake_lead_dir,
                    discovery_manifests={"PkgH": pkgh_m, "PkgJ": pkgj_m},
                    effects_sha256=eff_sha,
                )

            # Case 3e: altered effects_sha256 in run_manifest.json is refused against frozen A4 effects.
            rm_bad_eff = root / "rm_bad_eff.json"
            rm_mut = json.loads(rm_path.read_text(encoding="utf-8"))
            rm_mut["effects_sha256"] = "9" * 64
            rm_bad_eff.write_text(json.dumps(rm_mut), encoding="utf-8")
            with self.assertRaises(lge.ReplicationGateError):
                lge.verify_replication_auth(replace(valid_auth, run_manifest_path=rm_bad_eff))

            # Case 4: empty sealed lead list (derived from zero-lead discovery bundles) gives 0
            # dispatched fits and refuses any seed 21-30 unit.
            h_by_cstr = {c.canonical_str: c for _, c in lgr.iter_tier("PkgH")}
            j_by_cstr = {c.canonical_str: c for _, c in lgr.iter_tier("PkgJ")}
            h_zero = lgr.canonical_string(lgr.canonicalize({**lgr.HSTAR, "G": "zero"}))
            v1_zero = lgr.canonical_string(lgr.canonicalize({**lgr.V1, "G": "zero"}))
            j_zero = lgr.canonical_string(lgr.canonicalize({**lgr.A11T, "G": "zero"}))
            empty_work = root / "work_empty_disc"
            orig_synth = _synthetic_pkg_cell_result

            def _all_fail_noise(
                u: lge.WorkUnit, fold: lgs.GraphFold, *, fail_nonlin_cstr: str | None
            ) -> lge.CellResult:
                is_ctrl = u.cell in {"A00", "G00", "head_only", "head_only_rjt"} or (
                    u.levels_json != ""
                    and json.loads(u.levels_json) in (lgr.make_levels(G="c"), lgr.make_levels(G="m"))
                )
                return orig_synth(
                    u,
                    fold,
                    fail_nonlin_cstr=None if is_ctrl else u.cell,
                ) if u.generator == "nonlin" else (
                    orig_synth(replace(u, generator="nonlin"), fold, fail_nonlin_cstr=u.cell)
                    if (not is_ctrl and u.regime == "noise")
                    else orig_synth(u, fold, fail_nonlin_cstr=None)
                )

            def _all_fail_noise_clean(
                u: lge.WorkUnit, fold: lgs.GraphFold, *, fail_nonlin_cstr: str | None
            ) -> lge.CellResult:
                res = _all_fail_noise(u, fold, fail_nonlin_cstr=fail_nonlin_cstr)
                return replace(res, generator=u.generator)

            with mock.patch(f"{__name__}._synthetic_pkg_cell_result", side_effect=_all_fail_noise_clean):
                ec_h, ec_j, efolds, emc = _seed_package_fixture(
                    empty_work,
                    seeds=lgs.CONFIRM_SEEDS,
                    pkgh_cells=(h_by_cstr[h_zero], h_by_cstr[v1_zero]),
                    pkgj_cells=(j_by_cstr[j_zero],),
                )
            et1_dir = root / "t1_empty"
            ea3_dir = root / "t1_a3_empty"
            _write_minimal_t1_bundle_manifest(et1_dir, emc, lgs.CONFIRM_SEEDS)
            lge.seal_t1_a3_manifest(
                et1_dir, ea3_dir, work_root=empty_work, seeds=lgs.CONFIRM_SEEDS, n_test=_N_TEST_TINY
            )
            ea3_mpath = ea3_dir / "t1_a3_manifest.json"
            eh_dir, ej_dir = root / "pkgh_empty", root / "pkgj_empty"
            lge.publish_package(
                "PkgH", empty_work, eh_dir, seeds=lgs.CONFIRM_SEEDS, cells=ec_h,
                t1_a3_manifest=ea3_mpath, machine_class=emc, n_test=_N_TEST_TINY, fold_cache=efolds,
            )
            lge.publish_package(
                "PkgJ", empty_work, ej_dir, seeds=lgs.CONFIRM_SEEDS, cells=ec_j,
                t1_a3_manifest=ea3_mpath, prior_manifests={"PkgH": eh_dir / "manifest.json"},
                machine_class=emc, n_test=_N_TEST_TINY, fold_cache=efolds,
            )
            empty_dir = root / "leads_empty"
            empty_sealed = lge.build_lead_list(
                eh_dir, ej_dir, empty_dir, t1_a3_manifest_path=ea3_mpath, work_root=empty_work
            )
            self.assertEqual(empty_sealed.leads, ())  # type: ignore[attr-defined]
            empty_rm = root / "run_manifest_empty.json"
            lge.seal_run_manifest(
                empty_rm,
                approved=True,
                approval_digest=approval_sha,
                lead_list_dir=empty_dir,
                discovery_manifests={"PkgH": eh_dir / "manifest.json", "PkgJ": ej_dir / "manifest.json"},
                effects_sha256=eff_sha,
                t1_a3_manifest_path=ea3_mpath,
                work_root=empty_work,
            )
            empty_auth = lge.ReplicationAuth(
                empty_rm, eh_dir / "manifest.json", ej_dir / "manifest.json",
                t1_a3_manifest_path=ea3_mpath, work_root=empty_work,
            )
            empty_summary = lge.run_work_units(
                (), work, machine_class=mc, n_test=_N_TEST_TINY, replication_auth=empty_auth
            )
            self.assertEqual(empty_summary.executed, 0)
            self.assertEqual(empty_summary.unresolved_keys, ())
            with self.assertRaises(lge.ReplicationGateError):
                lge.run_work_units(
                    (u_allowed,), work, machine_class=mc, n_test=_N_TEST_TINY,
                    replication_auth=empty_auth,
                )

            # Positive authorized pass on seed 21 including H*, head_only_rjt, and P11 support keys.
            u_head_rjt = lge.work_unit_for_fit_key(
                lgr.FitKey(syn.B, "screened", "moderate", "head", "rjt", "-", 0, -1, 0), 21
            )
            p11_pair = lgr.cell_fit_keys(lgr.P11, "screened", "moderate", sample_size=syn.B)
            assert p11_pair is not None
            u_p11 = lge.work_unit_for_fit_key(p11_pair[0][0], 21, levels=lgr.P11)

            def _fake_fit(fold: lgs.GraphFold, seed: int, spec: lgm.CellSpec, **kw: object) -> lge.CellResult:
                u = replace(u_allowed, cell=spec.name)
                return _synthetic_pkg_cell_result(u, fold, fail_nonlin_cstr=None)

            with mock.patch.object(lge, "fit_cell", side_effect=_fake_fit):
                ok_summary = lge.run_work_units(
                    (u_allowed, u_head_rjt, u_p11),
                    work,
                    machine_class=mc,
                    n_test=_N_TEST_TINY,
                    replication_auth=valid_auth,
                    readings_hook=None,
                )
            self.assertEqual(ok_summary.executed, 3)
            self.assertEqual(ok_summary.corrupt, ())

    def test_build_lead_list_end_to_end(self) -> None:
        approval_sha = "4" * 64
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            pkgh_m, pkgj_m = self._pkgh_m, self._pkgj_m
            bundle_digests = dict(self._bundle_digests)
            a3_mpath, work_disc = self._a3_mpath, self._work_disc
            lead_dir = root / "built_leads"
            sealed = lge.build_lead_list(
                pkgh_m.parent,
                pkgj_m.parent,
                lead_dir,
                t1_a3_manifest_path=a3_mpath,
                work_root=work_disc,
            )
            self.assertEqual(sealed.discovery_bundle_digests, bundle_digests)  # type: ignore[attr-defined]
            jc_path = lead_dir / "joint_criteria_discovery.json"
            self.assertTrue(jc_path.is_file())
            jc_disc = json.loads(jc_path.read_text(encoding="utf-8"))
            self.assertGreater(len(jc_disc), 0)
            self.assertTrue(all(rec["stage"] == "discovery" for rec in jc_disc))
            rm_path = root / "rm_built.json"
            lge.seal_run_manifest(
                rm_path,
                approved=True,
                approval_digest=approval_sha,
                lead_list_dir=lead_dir,
                discovery_manifests={"PkgH": pkgh_m, "PkgJ": pkgj_m},
            )
            state = lge.verify_replication_auth(
                lge.ReplicationAuth(
                    rm_path, pkgh_m, pkgj_m, t1_a3_manifest_path=a3_mpath, work_root=work_disc
                )
            )
            self.assertIsNotNone(state.a4_approval)

    def test_fleet_confirmation_seeds(self) -> None:
        import lg_readings as lgread

        approval_sha = "3" * 64
        eff_sha = lgread.effects_sha256(lgread.build_a4_effect_list())
        mc = lge.detect_machine_class(image_id=lge.PINNED_ARM64_IMAGE_ID)
        lead = self._make_hstar_effect_lead("screened", "moderate")
        u_seed21 = self._hstar_rep_unit("screened", "moderate", seed=21)
        u_seed31 = self._hstar_rep_unit("screened", "moderate", seed=31)
        u_seed99 = self._hstar_rep_unit("screened", "moderate", seed=99)

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            work = root / "work"
            pkgh_m, pkgj_m = self._pkgh_m, self._pkgj_m
            bundle_digests = dict(self._bundle_digests)
            a4_dir = root / "leads_a4"
            fleet_dir = root / "leads_fleet"
            lge.build_lead_list(
                pkgh_m.parent, pkgj_m.parent, a4_dir,
                t1_a3_manifest_path=self._a3_mpath, work_root=self._work_disc,
            )
            lgread.seal_lead_list(
                fleet_dir,
                [lead],  # type: ignore[list-item]
                effects_sha256=eff_sha,
                discovery_bundle_digests=bundle_digests,
                seed_blocks=(lgr.CONFIRM_SEEDS, tuple(range(31, 41))),
            )
            rm_no_o7 = root / "rm_no_o7.json"
            lge.seal_run_manifest(
                rm_no_o7,
                approved=True,
                approval_digest=approval_sha,
                lead_list_dir=a4_dir,
                discovery_manifests={"PkgH": pkgh_m, "PkgJ": pkgj_m},
                effects_sha256=eff_sha,
            )
            auth_no_o7 = lge.ReplicationAuth(rm_no_o7, pkgh_m, pkgj_m)

            # 1. Every fleet tier refuses seeds 21-30 (both via unit.tier and via dispatch_tier).
            for fleet_tier in ("T2a", "T2b", "T3", "T4a", "T4b", "T4c", "T4d"):
                with self.assertRaises(lge.ReplicationGateError):
                    lge.run_work_units(
                        (u_seed21,), work, machine_class=mc, n_test=_N_TEST_TINY,
                        replication_auth=auth_no_o7, dispatch_tier=fleet_tier,
                    )

            # 2. Seeds 31-40 refused without O7 approval and refused for non-fleet tiers.
            with self.assertRaises(lge.ReplicationGateError):
                lge.run_work_units((u_seed31,), work, machine_class=mc, n_test=_N_TEST_TINY)
            with self.assertRaises(lge.ReplicationGateError):
                lge.run_work_units(
                    (u_seed31,), work, machine_class=mc, n_test=_N_TEST_TINY,
                    replication_auth=auth_no_o7, dispatch_tier="T2a",
                )
            with self.assertRaises(lge.ReplicationGateError):
                lge.run_work_units((u_seed99,), work, machine_class=mc, n_test=_N_TEST_TINY)

            # 3. With committed O7 approval + frozen fleet lead list on seeds 31-40, fleet tier is admitted.
            rm_o7 = root / "rm_o7.json"
            lge.seal_run_manifest(
                rm_o7,
                approved=True,
                approval_digest=approval_sha,
                lead_list_dir=a4_dir,
                discovery_manifests={"PkgH": pkgh_m, "PkgJ": pkgj_m},
                effects_sha256=eff_sha,
                fleet_o7_approved=True,
                fleet_lead_list_dir=fleet_dir,
            )
            auth_o7 = lge.ReplicationAuth(rm_o7, pkgh_m, pkgj_m)
            # Non-fleet tier still refused on seed 31 even with O7 approved.
            with self.assertRaises(lge.ReplicationGateError):
                lge.run_work_units(
                    (u_seed31,), work, machine_class=mc, n_test=_N_TEST_TINY,
                    replication_auth=auth_o7, dispatch_tier="PkgH",
                )

            def _fake_fit(fold: lgs.GraphFold, seed: int, spec: lgm.CellSpec, **kw: object) -> lge.CellResult:
                u = replace(u_seed31, cell=spec.name)
                return _synthetic_pkg_cell_result(u, fold, fail_nonlin_cstr=None)

            with mock.patch.object(lge, "fit_cell", side_effect=_fake_fit):
                ok_fleet = lge.run_work_units(
                    (u_seed31,), work, machine_class=mc, n_test=_N_TEST_TINY,
                    replication_auth=auth_o7, dispatch_tier="T2a", readings_hook=None,
                )
            self.assertEqual(ok_fleet.executed, 1)
            self.assertEqual(lge.read_fleet_confirm_seeds(rm_o7), lge.FLEET_CONFIRM_SEEDS)

            # Removing or altering fleet_confirm_seeds in run_manifest.json refuses dispatch.
            rm_mut = root / "rm_o7_mut.json"
            rm_data = json.loads(rm_o7.read_text(encoding="utf-8"))
            rm_data["fleet_confirm_seeds"] = None
            rm_mut.write_text(json.dumps(rm_data), encoding="utf-8")
            with self.assertRaises(lge.ReplicationGateError):
                lge.run_work_units(
                    (u_seed31,), work, machine_class=mc, n_test=_N_TEST_TINY,
                    replication_auth=lge.ReplicationAuth(rm_mut, pkgh_m, pkgj_m),
                    dispatch_tier="T2a",
                    readings_hook=None,
                )

    def test_random_draws_heldout_digest_and_joint_criteria_replication_handoff(self) -> None:
        """lg_readings handoff: per-draw SeedOutcome/pred_by_draw, heldout_digest, joint_criteria."""
        import lg_readings as lgread

        # 1. Per-draw SeedOutcome(draw=d) + pred_by_draw + heldout_digest on 3-draw rk2 vs k2.
        j_named = lgr.package_j_named_cells()
        k2_cstr = lgr.canonical_string(lgr.canonicalize(j_named["A11.G=k2"]))
        rk2_cstr = lgr.canonical_string(lgr.canonicalize(j_named["A11.G=rk2"]))
        fold = _tiny_fold("screened", "moderate", seed=11)
        h_dig = lgread.heldout_digest(fold.x_test, fold.y_test)
        rows: list[dict[str, str]] = []
        arrays: dict[str, np.ndarray] = {}
        for draw_idx, offset in ((0, 0.2), (1, 0.3), (2, 0.4)):
            r_rk = {
                "role": "cell", "cell": rk2_cstr, "canonical_str": rk2_cstr,
                "generator": "screened", "regime": "moderate", "seed": "11",
                "sample_size": "109", "draw": str(draw_idx), "cut": "full",
                "owner_tier": "PkgJ", "key_digest": f"{draw_idx:064x}",
                "fold_sha256": fold.fold_sha256, "y_test_sha256": fold.y_test_sha256,
                "heldout_sha256": h_dig, "status": "ok",
                "mse_raw": str(0.5 + offset), "ratio": "0.9", "share": "0.1",
            }
            rows.append(r_rk)
            arrays[lge._pkg_array_key(r_rk, "y_test")] = fold.y_test.astype(np.float64)
            arrays[lge._pkg_array_key(r_rk, "pred_raw")] = fold.y_test.astype(np.float64) + offset
        r_k2 = {
            "role": "cell", "cell": k2_cstr, "canonical_str": k2_cstr,
            "generator": "screened", "regime": "moderate", "seed": "11",
            "sample_size": "109", "draw": "0", "cut": "full",
            "owner_tier": "PkgJ", "key_digest": "a" * 64,
            "fold_sha256": fold.fold_sha256, "y_test_sha256": fold.y_test_sha256,
            "heldout_sha256": h_dig, "status": "ok",
            "mse_raw": "0.2", "ratio": "0.6", "share": "0.4",
        }
        rows.append(r_k2)
        arrays[lge._pkg_array_key(r_k2, "y_test")] = fold.y_test.astype(np.float64)
        arrays[lge._pkg_array_key(r_k2, "pred_raw")] = fold.y_test.astype(np.float64) + 0.05

        outcomes, _, y_by_fold, pred_map, pred_by_draw = lge._build_effect_outcome_maps(rows, arrays)
        self.assertEqual(len(outcomes), 4)
        self.assertEqual(len(y_by_fold), 1)
        self.assertEqual(len(pred_map), 2)
        self.assertEqual(len(pred_by_draw), 4)
        # Missing 1 of 3 random draws must turn that seed into failed_fit instead of averaging 2 draws.
        partial_outcomes, _, _, _, _ = lge._build_effect_outcome_maps(rows[1:], arrays)
        avg_partial = lgread.average_draw_outcomes(partial_outcomes)  # type: ignore[arg-type]
        rk2_partial = next(o for o in avg_partial if o.cell == rk2_cstr)
        self.assertEqual(rk2_partial.status, lgread.STATUS_FAILED_FIT)

        # 2. evaluate_replication_report emits joint_criteria + topk_supported (single win = False, both = True).
        eff_map = {e.effect_id: e for e in lgread.build_a4_effect_list()}
        e_rk = eff_map["PkgJ:topk:A11.k2_vs_rk2:screened:moderate"]
        e_none = eff_map["PkgJ:topk:A11.k2_vs_none:screened:moderate"]
        leads = [
            lgread.LeadSpec(
                lead_id=sp.effect_id, kind="effect", family=sp.family,
                cell=sp.cell_a_canonical, comparator=sp.cell_b_canonical,
                generator=sp.generator, regime=sp.regime, response=sp.response,
                expected_sign=1, discovery_estimate=0.2, discovery_ci_low=0.1, discovery_ci_high=0.3,
                sample_size_a=sp.cell_a_sample_size, sample_size_b=sp.cell_b_sample_size,
                fit_key_support=lgread.effect_fit_key_support(
                    sp.cell_a_canonical, sp.cell_b_canonical, sp.generator, sp.regime,
                    sample_sizes=(sp.cell_a_sample_size, sp.cell_b_sample_size),
                ),
            )
            for sp in (e_rk, e_none)
        ]
        with tempfile.TemporaryDirectory() as td:
            ldir = Path(td) / "leads_jc"
            sealed = lgread.seal_lead_list(
                ldir, leads,
                effects_sha256=lgread.effects_sha256(lgread.build_a4_effect_list()),
                discovery_bundle_digests=dict(self._bundle_digests),
            )
            # One-win only (k2 beats none, ties rk2) -> topk_supported is empty.
            rep_one = lge.evaluate_replication_report(
                ldir,
                expected_sha256=sealed.lead_list_sha256,
                evidence=lgread.ReplicationEvidence(
                    effect_outcomes=[
                        *[
                            lgread.SeedOutcome(
                                e_rk.cell_a_canonical, "screened", "moderate", s, f"f{s}", "ok",
                                mse=0.20, heldout_sha256=f"h{s}",
                            )
                            for s in lgr.REPLICATION_SEEDS
                        ],
                        *[
                            lgread.SeedOutcome(
                                e_rk.cell_b_canonical, "screened", "moderate", s, f"f{s}", "ok",
                                mse=0.20, heldout_sha256=f"h{s}", draw=d, n_draws_observed=3,
                            )
                            for s in lgr.REPLICATION_SEEDS for d in range(3)
                        ],
                        *[
                            lgread.SeedOutcome(
                                e_none.cell_b_canonical, "screened", "moderate", s, f"f{s}", "ok",
                                mse=0.80 + 0.01 * s, heldout_sha256=f"h{s}",
                            )
                            for s in lgr.REPLICATION_SEEDS
                        ],
                    ]
                ),
            )
            self.assertEqual(rep_one["topk_supported"], [])
            # Both wins (k2 beats both rk2 and none) -> topk_supported includes A11:screened:k2.
            rep_both = lge.evaluate_replication_report(
                ldir,
                expected_sha256=sealed.lead_list_sha256,
                evidence=lgread.ReplicationEvidence(
                    effect_outcomes=[
                        *[
                            lgread.SeedOutcome(
                                e_rk.cell_a_canonical, "screened", "moderate", s, f"f{s}", "ok",
                                mse=0.20, heldout_sha256=f"h{s}",
                            )
                            for s in lgr.REPLICATION_SEEDS
                        ],
                        *[
                            lgread.SeedOutcome(
                                e_rk.cell_b_canonical, "screened", "moderate", s, f"f{s}", "ok",
                                mse=0.50 + 0.01 * s, heldout_sha256=f"h{s}", draw=d, n_draws_observed=3,
                            )
                            for s in lgr.REPLICATION_SEEDS for d in range(3)
                        ],
                        *[
                            lgread.SeedOutcome(
                                e_none.cell_b_canonical, "screened", "moderate", s, f"f{s}", "ok",
                                mse=0.80 + 0.01 * s, heldout_sha256=f"h{s}",
                            )
                            for s in lgr.REPLICATION_SEEDS
                        ],
                    ]
                ),
            )
            self.assertIn("topk_supported:A11:screened:k2", rep_both["topk_supported"])  # type: ignore[operator]
            self.assertEqual(rep_both["gatv2_supported"], [])

    def test_build_replication_evidence_from_real_checkpoints(self) -> None:
        # Opus M6: wire ReplicationEvidence builder to real checkpoints, covering effect leads,
        # B-block (@b218) cell leads, and multi-draw (rk2) cell leads end-to-end.
        import lg_readings as lgread

        hb_by_cstr = {c.canonical_str: c for _, c in lgr.iter_tier("PkgH-B")}
        j_by_cstr = {c.canonical_str: c for _, c in lgr.iter_tier("PkgJ")}
        a11t_218 = lgr.canonical_string(lgr.canonicalize(lgr.A11T), sample_size=218)
        rk2_cstr = lgr.canonical_string(lgr.make_levels(E="l6", R="lin", G="rk2"))
        eff = next(
            e
            for e in lgread.build_a4_effect_list(generators=("screened",), regimes=("moderate",))
            if e.effect_id == "PkgJ:topk:A11.k2_vs_rk2:screened:moderate"
        )
        k2_entry = j_by_cstr[eff.cell_a_canonical]
        rk2_entry = j_by_cstr[rk2_cstr]
        a11t_218_entry = hb_by_cstr[a11t_218]

        cell_lead_218 = lgread.LeadSpec(
            lead_id=f"cell:{a11t_218}", kind="cell", family="cell",
            cell=a11t_218, comparator="primary_control", generator="screened", regime="all",
            response="exploratory_gates", expected_sign=1, discovery_estimate=1.0,
            discovery_ci_low=None, discovery_ci_high=None, sample_size_a=218, sample_size_b=218,
            fit_key_support=lgread.cell_fit_key_support(a11t_218, ("screened",)),
        )
        cell_lead_rk2 = lgread.LeadSpec(
            lead_id=f"cell:{rk2_cstr}", kind="cell", family="cell",
            cell=rk2_cstr, comparator="primary_control", generator="screened", regime="all",
            response="exploratory_gates", expected_sign=1, discovery_estimate=1.0,
            discovery_ci_low=None, discovery_ci_high=None,
            fit_key_support=lgread.cell_fit_key_support(rk2_cstr, ("screened",)),
        )
        eff_lead = lgread.LeadSpec(
            lead_id=eff.effect_id, kind="effect", family=eff.family,
            cell=eff.cell_a_canonical, comparator=eff.cell_b_canonical,
            generator=eff.generator, regime=eff.regime, response=eff.response,
            expected_sign=1, discovery_estimate=0.2, discovery_ci_low=0.1, discovery_ci_high=0.3,
            sample_size_a=eff.cell_a_sample_size, sample_size_b=eff.cell_b_sample_size,
            fit_key_support=lgread.effect_fit_key_support(
                eff.cell_a_canonical, eff.cell_b_canonical, eff.generator, eff.regime,
                sample_sizes=(eff.cell_a_sample_size, eff.cell_b_sample_size),
            ),
        )
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            work_rep = root / "work_rep"
            _, _, folds, mc = _seed_package_fixture(
                work_rep,
                seeds=lgr.REPLICATION_SEEDS,
                pkgh_cells=(a11t_218_entry,),
                pkgj_cells=(k2_entry, rk2_entry),
            )
            ldir = root / "leads_real"
            sealed = lgread.seal_lead_list(
                ldir,
                (cell_lead_218, cell_lead_rk2, eff_lead),
                effects_sha256=lgread.effects_sha256(lgread.build_a4_effect_list()),
                discovery_bundle_digests=dict(self._bundle_digests),
            )
            report = lge.evaluate_replication_report(
                ldir,
                expected_sha256=sealed.lead_list_sha256,
                work_root=work_rep,
                machine_class=mc,
                n_test=_N_TEST_TINY,
                fold_cache=folds,
            )
            self.assertEqual(report["n_effect_leads"], 1)
            self.assertEqual(report["n_cell_leads"], 2)
            cell_by_id = {c["lead_id"]: c for c in report["cell_results"]}  # type: ignore[union-attr]
            self.assertEqual(cell_by_id[cell_lead_218.lead_id]["status"], "gates_replicated")
            self.assertEqual(cell_by_id[cell_lead_rk2.lead_id]["status"], "gates_replicated")
            eff_res = report["effect_results"][0]  # type: ignore[index]
            self.assertEqual(eff_res["lead_id"], eff.effect_id)
            self.assertEqual(eff_res["k"], len(lgr.REPLICATION_SEEDS))

    def test_seal_and_verify_require_audited_discovery_selection_and_registry_sha(self) -> None:
        # Sol HIGH 4 + Opus M4 + Frozen-registry binding:
        # 1. Separately assembled lead list (ineligible lead added, eligible lead omitted, or flipped sign)
        #    is rejected by BOTH seal_run_manifest and verify_replication_auth.
        # 2. build_lead_list audits both discovery bundles even when t1_a3_manifest_path is omitted.
        # 3. Discovery manifest with tampered registry_sha256 is rejected.
        import lg_readings as lgread

        approval_sha = "5" * 64
        eff_sha = lgread.effects_sha256(lgread.build_a4_effect_list())
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            pkgh_m, pkgj_m = self._pkgh_m, self._pkgj_m
            bundle_digests = dict(self._bundle_digests)
            a3_mpath, work_disc = self._a3_mpath, self._work_disc

            # Derive canonical discovery lead list.
            real_dir = root / "leads_real"
            real_sealed = lge.build_lead_list(
                pkgh_m.parent, pkgj_m.parent, real_dir,
                t1_a3_manifest_path=a3_mpath, work_root=work_disc,
            )
            real_leads = tuple(real_sealed.leads)  # type: ignore[attr-defined]
            self.assertGreater(len(real_leads), 1)

            # (a) Omitting one eligible discovery lead is rejected at seal_run_manifest.
            omit_dir = root / "leads_omit"
            lgread.seal_lead_list(
                omit_dir, real_leads[:-1],
                effects_sha256=eff_sha, discovery_bundle_digests=bundle_digests,
            )
            with self.assertRaisesRegex(lge.ReplicationGateError, "discovery"):
                lge.seal_run_manifest(
                    root / "rm_omit.json", approved=True, approval_digest=approval_sha,
                    lead_list_dir=omit_dir, discovery_manifests={"PkgH": pkgh_m, "PkgJ": pkgj_m},
                )

            # (b) Adding an ineligible frozen effect lead is rejected at seal_run_manifest AND verify_replication_auth.
            extra_lead = self._make_hstar_effect_lead("screened", "moderate")
            extra_dir = root / "leads_extra"
            extra_sealed = lgread.seal_lead_list(
                extra_dir, (*real_leads, extra_lead),  # type: ignore[arg-type]
                effects_sha256=eff_sha, discovery_bundle_digests=bundle_digests,
            )
            with self.assertRaisesRegex(lge.ReplicationGateError, "discovery"):
                lge.seal_run_manifest(
                    root / "rm_extra.json", approved=True, approval_digest=approval_sha,
                    lead_list_dir=extra_dir, discovery_manifests={"PkgH": pkgh_m, "PkgJ": pkgj_m},
                )
            # Even if a hand-crafted run_manifest.json points to extra_dir, verify_replication_auth rejects it!
            forged_rm = root / "rm_forged_extra.json"
            forged_rm.write_text(
                json.dumps(
                    {
                        "schema_version": lge._RUN_MANIFEST_SCHEMA_VERSION,
                        "approved": True,
                        "approval_digest": approval_sha,
                        "lead_list_dir": str(extra_dir.resolve()),
                        "lead_list_sha256": extra_sealed.lead_list_sha256,
                        "effects_sha256": eff_sha,
                        "discovery_bundle_digests": bundle_digests,
                        "fleet_o7_approved": False,
                        "fleet_confirm_seeds": None,
                        "fleet_lead_list_dir": None,
                        "fleet_lead_list_sha256": None,
                        "a4_imports_sha256": None,
                    },
                    sort_keys=True,
                )
                + "\n",
                encoding="utf-8",
            )
            with self.assertRaisesRegex(lge.ReplicationGateError, "discovery"):
                lge.verify_replication_auth(
                    lge.ReplicationAuth(
                        forged_rm, pkgh_m, pkgj_m, t1_a3_manifest_path=a3_mpath, work_root=work_disc
                    )
                )

            # (c) build_lead_list without t1_a3_manifest_path still runs semantic bundle audit and catches tampered verdicts!
            bad_h = root / "pkgh_bad_verdict"
            shutil.copytree(pkgh_m.parent, bad_h)
            v_obj = json.loads((bad_h / "verdicts.json").read_text(encoding="utf-8"))
            first_c = next(iter(v_obj))
            v_obj[first_c]["exploratory_supported"] = not bool(v_obj[first_c]["exploratory_supported"])
            (bad_h / "verdicts.json").write_text(json.dumps(v_obj, sort_keys=True, indent=2) + "\n", encoding="utf-8")
            m_obj = json.loads((bad_h / "manifest.json").read_text(encoding="utf-8"))
            m_obj["verdicts"] = v_obj
            m_obj["file_sha256"]["verdicts.json"] = hashlib.sha256((bad_h / "verdicts.json").read_bytes()).hexdigest()
            (bad_h / "manifest.json").write_text(json.dumps(m_obj, sort_keys=True, indent=2) + "\n", encoding="utf-8")
            with self.assertRaises(Exception):
                lge.build_lead_list(bad_h, pkgj_m.parent, root / "leads_from_bad")

            # (d) Tampered registry_sha256 in discovery manifest is refused by _hash_discovery_manifest.
            bad_reg_h = root / "pkgh_bad_reg"
            shutil.copytree(pkgh_m.parent, bad_reg_h)
            mr = json.loads((bad_reg_h / "manifest.json").read_text(encoding="utf-8"))
            mr["registry_sha256"] = "0" * 64
            (bad_reg_h / "manifest.json").write_text(json.dumps(mr, sort_keys=True, indent=2) + "\n", encoding="utf-8")
            with self.assertRaisesRegex(lge.ReplicationGateError, "registry_sha256"):
                lge._hash_discovery_manifest(bad_reg_h / "manifest.json", "PkgH")


if __name__ == "__main__":
    unittest.main()
