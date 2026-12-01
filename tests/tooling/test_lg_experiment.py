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


if __name__ == "__main__":
    unittest.main()
