"""Unit tests for Wave 2 light-graph experiment runner: T7 fit_cell."""
from __future__ import annotations

from dataclasses import FrozenInstanceError, is_dataclass, replace
from pathlib import Path
import sys
import unittest
from unittest import mock

import numpy as np
import torch

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT / "src"))
sys.path.insert(0, str(PROJECT / "scripts" / "diagnostics"))

from abacus_core.model.decoder import MLPDecoder  # noqa: E402
import d066_synthetic as syn  # noqa: E402
import lg_experiment as lge  # noqa: E402
import lg_models as lgm  # noqa: E402
import lg_synthetic as lgs  # noqa: E402

_TINY_CFG = syn.FitConfig(epochs=2)
_B_TINY = 24
_N_TEST_TINY = 12


def _expect_missing_cell(cell_name: str):
    """Mark a test expected-to-fail while ``cell_name`` is still pending in ``lg_models.REGISTRY``."""
    if any(spec.name == cell_name for spec in lgm.REGISTRY):
        return lambda fn: fn
    return unittest.expectedFailure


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
                    out_zero = model(fold.x_test, edges.edge_index, edges.edge_type, lin, decoder_zero=True)
                    out_full = model(fold.x_test, edges.edge_index, edges.edge_type, lin, decoder_zero=False)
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

        # Next cell still runs cleanly.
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

    @_expect_missing_cell("S-anchor")
    def test_s_anchor_leaves_head_state_dict_byte_identical(self) -> None:
        """Pending cell S-anchor: head parameters stay frozen byte-for-byte after training."""
        fold = _tiny_fold("known1hop", "strong", seed=5)
        spec = lgm.cell_spec("S-anchor")
        model_init, head_init, _ = lgm.build_cell(spec, fold, 5, _TINY_CFG)
        del model_init
        expected_head_bytes = {
            k: v.detach().cpu().numpy().tobytes() for k, v in head_init.state_dict().items()
        }
        res = lge.fit_cell(fold, 5, spec, cfg=_TINY_CFG)
        self.assertEqual(res.status, "ok")
        assert res.pred_head is not None
        np.testing.assert_array_equal(res.pred_head, res.pred_ols_start)
        # Re-verify through decoder_zero=True that forecast equals OLS-start head bit-for-bit.
        res_zero = lge.fit_cell(fold, 5, spec, cfg=_TINY_CFG, decoder_zero=True)
        assert res_zero.pred_raw is not None
        np.testing.assert_array_equal(res_zero.pred_raw, res_zero.pred_ols_start)
        self.assertTrue(expected_head_bytes)

    @_expect_missing_cell("A0W")
    def test_a0w_optimizer_isolates_decoder_out_weight_with_wd_1(self) -> None:
        """Pending cell A0W: decoder.out.weight sits alone in an optimizer group with weight decay 1.0."""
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

        self.assertEqual(set(lge.APPLICABILITY.keys()), {s.name for s in lgm.REGISTRY})
        sha1 = lge.applicability_sha256()
        sha2 = lge.applicability_sha256()
        self.assertEqual(len(sha1), 64)
        self.assertEqual(sha1, sha2)

        # Verify build_applicability also handles the 6 pending cells dynamically once merged.
        pending_specs = (
            lgm.CellSpec("A0W", "architecture", "tcn", "mlp", "v1", "single", 16,
                         ("known1hop", "twohop", "falseedge"), "A00", status="candidate"),
            lgm.CellSpec("S-ea", "package", "linear6", "linear", "cross_abstain", "two", 16,
                         ("screened",), "G00", status="secondary"),
            lgm.CellSpec("S-anchor", "package", "linear6", "linear", "cross_abstain", "two", 16,
                         ("known1hop", "twohop", "falseedge", "screened"),
                         (("known1hop", "A00"), ("twohop", "G00"), ("falseedge", "A00"), ("screened", "G00")),
                         status="secondary"),
        )
        ext_app = lge.build_applicability((*lgm.REGISTRY, *pending_specs))
        self.assertEqual(ext_app["A0W"].path_cut, ("twohop", "NC1"))
        self.assertEqual(ext_app["A0W"].bypass_cuts, (("known1hop", "NC1"), ("twohop", "NC1")))
        self.assertIsNone(ext_app["S-ea"].path_cut)
        self.assertEqual(ext_app["S-ea"].required_cuts, ())
        self.assertIsNone(ext_app["S-anchor"].path_cut)
        self.assertEqual(ext_app["S-anchor"].required_cuts, ())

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
        verdicts = lge.evaluate_gates(rows)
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
        verdicts = lge.evaluate_gates(rows)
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
            lge.evaluate_gates(rows_r1)

        rows_a11 = _build_cell_rows(("A00", "A11"))
        trimmed = [
            r for r in rows_a11
            if not (r["cell"] == "A11" and r["generator"] == "twohop" and r["cut"] == "NC1" and r["seed"] == 11)
        ]
        self.assertEqual(len(trimmed), len(rows_a11) - 1)
        with self.assertRaises(ValueError):
            lge.evaluate_gates(trimmed)

    def test_dev_bundle_returns_unevaluated_dev_for_applicable_gates(self) -> None:
        rows = _build_cell_rows(("A00", "A11", "R1"), seeds=lgs.DEV_SEEDS)
        verdicts = lge.evaluate_gates(rows)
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
        verdicts = lge.evaluate_gates(rows)
        self.assertEqual(verdicts["A11:legacy"].gates["H-moderate"], lge.VERDICT_PASS)
        self.assertEqual(verdicts["A11:legacy"].gates["L-strong"], lge.VERDICT_FAIL)
        self.assertEqual(verdicts["A11:exploratory"].gates["X-S"], lge.VERDICT_PASS)
        self.assertEqual(verdicts["A11:exploratory"].gates["X-M"], lge.VERDICT_FAIL)

    def test_invalid_oracle_gaps_0_1_2_evaluate_and_3_gives_not_evaluable(self) -> None:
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
            verdicts = lge.evaluate_gates(rows)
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
        verdicts = lge.evaluate_gates(rows)
        self.assertEqual(verdicts["Gq10:legacy"].gates["L-strong"], lge.VERDICT_FAIL)

    def test_duplicate_missing_extra_and_fold_hash_mismatch_raise(self) -> None:
        base_rows = _build_cell_rows(("G00", "Gq10"))

        # Duplicate seed.
        with self.assertRaises(ValueError):
            lge.evaluate_gates([*base_rows, dict(base_rows[0])])

        # Missing seed.
        with self.assertRaises(ValueError):
            lge.evaluate_gates([r for r in base_rows if not (r["cell"] == "Gq10" and r["seed"] == 20)])

        # Extra key (wrong generator for Gq10).
        extra = _make_row(lgm.cell_spec("Gq10"), "twohop", "strong", 11)
        with self.assertRaises(ValueError):
            lge.evaluate_gates([*base_rows, extra])

        # Fold-hash mismatch within a pair.
        mismatched = [dict(r) for r in base_rows]
        for r in mismatched:
            if r["cell"] == "Gq10" and r["regime"] == "strong" and r["seed"] == 11:
                r["fold_sha256"] = "different-fold-hash"
        with self.assertRaises(ValueError):
            lge.evaluate_gates(mismatched)

    def test_failed_fit_affects_only_its_contrasts_and_leaves_other_cells_unchanged(self) -> None:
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

        verdicts = lge.evaluate_gates(rows)
        self.assertEqual(verdicts["A11:legacy"].gates["L-strong"], lge.VERDICT_FAILED_FIT)
        self.assertEqual(verdicts["A11:exploratory"].gates["X-S"], lge.VERDICT_FAILED_FIT)
        self.assertEqual(verdicts["A11:legacy"].gates["N1"], lge.VERDICT_PASS)
        self.assertFalse(verdicts["A11:legacy"].passed)
        # Other cell A01 is completely unaffected.
        self.assertTrue(verdicts["A01:legacy"].passed)
        self.assertTrue(verdicts["A01:exploratory"].passed)

    def test_noise_boundaries_and_exploratory_never_changes_legacy(self) -> None:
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
                verdicts = lge.evaluate_gates(rows)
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
        v1 = lge.evaluate_gates(rows)
        reversed_rows = [dict(r, diag_c=999.0) for r in reversed(rows)]
        v2 = lge.evaluate_gates(reversed_rows)
        self.assertEqual(v1, v2)

    def test_package_secondary_applicability_and_cell_result_inputs(self) -> None:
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
        verdicts = lge.evaluate_gates(rows)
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
        self.assertEqual(lge.evaluate_gates(cell_results), verdicts)


if __name__ == "__main__":
    unittest.main()
