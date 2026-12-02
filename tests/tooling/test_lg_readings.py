"""Tests for A3/A4 readings, Package H/J tables, exploratory verdicts, and lead analysis."""

from __future__ import annotations

import json
import math
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np
from scipy import stats as scipy_stats

PROJECT = Path(__file__).resolve().parents[2]
DIAG_DIR = PROJECT / "scripts" / "diagnostics"
if str(DIAG_DIR) not in sys.path:
    sys.path.insert(0, str(DIAG_DIR))

import d066_leakdown as leak  # noqa: E402
import d066_paired as paired  # noqa: E402
import lg_readings as lgr_read  # noqa: E402
import lg_registry as lgr  # noqa: E402


class Group1PairReadingsTests(unittest.TestCase):
    """Group 1: paired summaries, tie, comb50, comb50.arm5, enc, and draw aggregation."""

    def test_paired_summary_hand_computed_t_interval(self) -> None:
        deltas = [1.0, 2.0, 3.0, 4.0, 5.0]
        summary = lgr_read.summarize_paired_deltas(deltas)
        expected_mean = 3.0
        expected_sd = math.sqrt(2.5)
        expected_se = expected_sd / math.sqrt(5)
        t_crit = float(scipy_stats.t.ppf(0.975, df=4))

        self.assertEqual(summary.status, "ok")
        self.assertEqual(summary.k, 5)
        self.assertEqual(summary.n_positive, 5)
        self.assertEqual(summary.interval_label, "pointwise_unadjusted_95pct_t")
        self.assertAlmostEqual(summary.mean, expected_mean, places=12)
        self.assertAlmostEqual(summary.sd, expected_sd, places=12)
        self.assertAlmostEqual(summary.se, expected_se, places=12)
        self.assertAlmostEqual(summary.ci_low, expected_mean - t_crit * expected_se, places=12)
        self.assertAlmostEqual(summary.ci_high, expected_mean + t_crit * expected_se, places=12)

    def test_paired_summary_zero_se_and_small_k(self) -> None:
        zero_se = lgr_read.summarize_paired_deltas([0.25, 0.25, 0.25, 0.25])
        self.assertEqual(zero_se.status, "zero_se")
        self.assertEqual(zero_se.ci_low, 0.25)
        self.assertEqual(zero_se.ci_high, 0.25)
        self.assertEqual(zero_se.sd, 0.0)

        # Constant non-binary fractions (e.g. 0.1) must not yield floating-point nonzero SD.
        non_bin = lgr_read.summarize_paired_deltas([0.1, 0.1, 0.1])
        self.assertEqual(non_bin.status, "zero_se")
        self.assertEqual(non_bin.sd, 0.0)
        self.assertEqual(non_bin.se, 0.0)
        self.assertEqual(non_bin.ci_low, 0.1)
        self.assertEqual(non_bin.ci_high, 0.1)

        small = lgr_read.summarize_paired_deltas([0.1, 0.2])
        self.assertEqual(small.status, "not_evaluable")
        self.assertEqual(small.k, 2)
        self.assertIsNone(small.ci_low)
        self.assertIsNone(small.ci_high)

    def test_tie_hand_computed_bitwise_signed_zero_and_all_tied(self) -> None:
        # Rows 0, 1 tie exactly; rows 2, 3 differ.
        # Row errors: cell=(0, 0, 1, 1) -> se=(0,0,1,1); comp=(0, 0, 3, 1) -> se=(0,0,9,1).
        y = np.array([1.0, 2.0, 0.0, 0.0], dtype=np.float64)
        pred_cell = np.array([1.0, 2.0, 1.0, 1.0], dtype=np.float64)
        pred_comp = np.array([1.0, 2.0, 3.0, -1.0], dtype=np.float64)
        res = lgr_read.compute_tie_reading(y, pred_cell, pred_comp)
        self.assertEqual(res.status, "ok")
        self.assertEqual(res.n_total, 4)
        self.assertEqual(res.n_tied, 2)
        self.assertEqual(res.n_diff, 2)
        self.assertAlmostEqual(res.delta_all, -2.0, places=12)
        self.assertAlmostEqual(res.delta_diff, -4.0, places=12)

        # Bitwise equality: +0.0 and -0.0 have distinct bit patterns and are not tied.
        pos_zero = np.array([0.0, 1.0], dtype=np.float64)
        neg_zero = np.array([-0.0, 1.0], dtype=np.float64)
        signed = lgr_read.compute_tie_reading(np.array([0.0, 1.0]), pos_zero, neg_zero)
        self.assertEqual(signed.n_tied, 1)
        self.assertEqual(signed.n_diff, 1)
        self.assertEqual(signed.status, "ok")

        all_tied = lgr_read.compute_tie_reading(y, pred_comp, pred_comp.copy())
        self.assertEqual(all_tied.status, "not_evaluable_all_tied")
        self.assertEqual(all_tied.n_tied, 4)
        self.assertEqual(all_tied.n_diff, 0)
        self.assertEqual(all_tied.delta_all, 0.0)
        self.assertIsNone(all_tied.delta_diff)

    def test_comb50_arm5_credit_tie_and_package_twin_identity(self) -> None:
        y = np.array([0.0, 0.0, 0.0, 0.0], dtype=np.float64)
        pred_ctrl = np.array([2.0, -2.0, 2.0, -2.0], dtype=np.float64)
        # Cell has opposite error to control -> 50:50 comb has 0 error.
        pred_cell = np.array([-2.0, 2.0, -2.0, 2.0], dtype=np.float64)
        pred_arm5 = pred_ctrl.copy()

        res = lgr_read.compute_comb50_reading(
            y, pred_cell, pred_ctrl, pred_arm5_twin=pred_arm5
        )
        self.assertEqual(res.status, "ok")
        self.assertEqual(res.arm5_status, "ok")
        self.assertAlmostEqual(res.mse_comb, 0.0, places=12)
        self.assertAlmostEqual(res.mse_control, 4.0, places=12)
        self.assertAlmostEqual(res.delta_vs_control, -4.0, places=12)
        self.assertAlmostEqual(res.mse_comb_arm5, 4.0, places=12)
        self.assertAlmostEqual(res.delta_vs_arm5, -4.0, places=12)
        self.assertTrue(res.edges_get_credit)

        # Exact tie (mse_comb == mse_comb_arm5): edges do not get credit (strict <).
        res_exact_tie = lgr_read.compute_comb50_reading(
            y, pred_cell, pred_ctrl, pred_arm5_twin=pred_cell.copy()
        )
        self.assertAlmostEqual(res_exact_tie.delta_vs_arm5, 0.0, places=12)
        self.assertFalse(res_exact_tie.edges_get_credit)

        res_no_credit = lgr_read.compute_comb50_reading(
            y, pred_ctrl, pred_ctrl, pred_arm5_twin=pred_cell
        )
        self.assertFalse(res_no_credit.edges_get_credit)
        self.assertAlmostEqual(res_no_credit.delta_vs_arm5, 4.0, places=12)

        res_not_run = lgr_read.compute_comb50_reading(y, pred_cell, pred_ctrl)
        self.assertEqual(res_not_run.arm5_status, "not_run")
        self.assertIsNone(res_not_run.mse_comb_arm5)
        self.assertIsNone(res_not_run.edges_get_credit)

        # A4 4.2 test_package_twin_identity: AN=rjt/NE=n1/RN=r1 cell must resolve its own twin
        # at the candidate's exact sample size, fold/held-out digest, and authenticated forecast digest.
        cand_fh = "f_twin_11"
        cand_hh = lgr_read.heldout_digest(np.arange(len(y), dtype=np.float64).reshape(-1, 1), y)
        own_pred_sha = lgr_read.array_sha256(pred_arm5)
        for fac, val in (("AN", "rjt"), ("NE", "n1"), ("RN", "r1")):
            cell_lv = lgr.make_levels(E="l6", R="lin", G="t", **{fac: val})
            base_twin_can = lgr.canonical_string(lgr.make_levels(E="l6", R="lin", G="zero"))
            own_twin_can = lgr_read.arm5_twin_canonical(cell_lv, sample_size=109)
            self.assertNotEqual(own_twin_can, base_twin_can)
            cand_in = lgr_read.CandidateForecastInput(
                levels=cell_lv,
                y_test=y,
                pred_cell=pred_cell,
                pred_control=pred_ctrl,
                sample_size=109,
                fold_sha256=cand_fh,
                heldout_sha256=cand_hh,
            )
            # 1. Substituting base twin's canonical ID for this cell must fail.
            with self.assertRaises(ValueError):
                lgr_read.compute_comb50_for_cell(
                    cand_in,
                    arm5_twin=lgr_read.Arm5TwinInput(
                        base_twin_can, pred_arm5, 109, cand_fh, cand_hh, own_pred_sha
                    ),
                )
            # 2. Wrong-size twin (B=436 for B=109 candidate) must fail!
            wrong_size_can = lgr_read.arm5_twin_canonical(cell_lv, sample_size=436)
            with self.assertRaises(ValueError):
                lgr_read.compute_comb50_for_cell(
                    cand_in,
                    arm5_twin=lgr_read.Arm5TwinInput(
                        wrong_size_can, pred_arm5, 436, cand_fh, cand_hh, own_pred_sha
                    ),
                )
            # 3. Swapped forecast under the correct twin label (digest mismatch) must fail!
            swapped_pred = pred_arm5 + 0.5
            with self.assertRaises(ValueError):
                lgr_read.compute_comb50_for_cell(
                    cand_in,
                    arm5_twin=lgr_read.Arm5TwinInput(
                        own_twin_can, swapped_pred, 109, cand_fh, cand_hh, own_pred_sha
                    ),
                )
            # 4. Mismatched fold_sha256 or heldout_sha256 must fail!
            with self.assertRaises(ValueError):
                lgr_read.compute_comb50_for_cell(
                    cand_in,
                    arm5_twin=lgr_read.Arm5TwinInput(
                        own_twin_can, pred_arm5, 109, "wrong_fold", cand_hh, own_pred_sha
                    ),
                )
            with self.assertRaises(ValueError):
                lgr_read.compute_comb50_for_cell(
                    cand_in,
                    arm5_twin=lgr_read.Arm5TwinInput(
                        own_twin_can, pred_arm5, 109, cand_fh, "wrong_heldout", own_pred_sha
                    ),
                )
            # 5. Authenticated own twin passes both comb50.arm5 and twin encompassing!
            valid_twin = lgr_read.Arm5TwinInput(
                own_twin_can, pred_arm5, 109, cand_fh, cand_hh, own_pred_sha
            )
            ok_twin = lgr_read.compute_comb50_for_cell(cand_in, arm5_twin=valid_twin)
            self.assertEqual(ok_twin.arm5_status, "ok")
            self.assertTrue(ok_twin.edges_get_credit)
            enc_twin = lgr_read.compute_twin_enc_for_cell(cand_in, valid_twin)
            self.assertEqual(enc_twin.status, "ok")
            self.assertIsNotNone(enc_twin.lambda_hat)

    def test_enc_weight(self) -> None:
        comp = np.array([1.0, 2.0, 3.0, 4.0, 5.0], dtype=np.float64)
        cell = np.array([2.0, 0.5, 5.5, 3.0, 8.0], dtype=np.float64)
        for lam in (0.0, 0.5, 1.0):
            y = (1.0 - lam) * comp + lam * cell
            res = lgr_read.compute_enc_reading(y, cell, comp)
            self.assertEqual(res.status, "ok")
            self.assertAlmostEqual(res.lambda_hat, lam, places=12)

        # Non-proportional residuals kill an intercept-enabled regression mutant:
        # diff=[1, 2], resid=[1, 0] -> no-intercept slope is (1*1 + 2*0)/(1+4) = 0.2 (intercept OLS = -1.0).
        enc_no_int = lgr_read.compute_enc_reading(
            np.array([1.0, 0.0]), np.array([1.0, 2.0]), np.array([0.0, 0.0])
        )
        self.assertEqual(enc_no_int.status, "ok")
        self.assertAlmostEqual(enc_no_int.lambda_hat, 0.2, places=12)

        all_tied = lgr_read.compute_enc_reading(comp, comp.copy(), comp)
        self.assertEqual(all_tied.status, "not_evaluable_all_tied")
        self.assertIsNone(all_tied.lambda_hat)

        missing = lgr_read.compute_enc_reading(comp, cell, None)
        self.assertEqual(missing.status, "not_run")
        self.assertIsNone(missing.lambda_hat)

    def test_random_draw_aggregation_one_tied_draw_and_partial_arm5(self) -> None:
        comp = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float64)
        cell0 = np.array([2.0, 0.0, 5.0, 3.0], dtype=np.float64)
        cell1 = comp.copy()  # draw 1 is all tied
        cell2 = np.array([0.0, 4.0, 1.0, 6.0], dtype=np.float64)

        y0 = 0.25 * cell0 + 0.75 * comp
        y1 = comp.copy()
        y2 = 0.75 * cell2 + 0.25 * comp

        enc_draws = [
            lgr_read.compute_enc_reading(y0, cell0, comp),
            lgr_read.compute_enc_reading(y1, cell1, comp),
            lgr_read.compute_enc_reading(y2, cell2, comp),
        ]
        agg_enc = lgr_read.aggregate_enc_draws(enc_draws)
        self.assertEqual(agg_enc.status, "ok")
        self.assertEqual(agg_enc.n_draws, 3)
        self.assertEqual(agg_enc.n_evaluable_draws, 2)
        self.assertAlmostEqual(agg_enc.lambda_hat, 0.5, places=12)

        all_tied_enc = lgr_read.aggregate_enc_draws([enc_draws[1], enc_draws[1], enc_draws[1]])
        self.assertEqual(all_tied_enc.status, "not_evaluable_all_tied")
        self.assertEqual(all_tied_enc.n_evaluable_draws, 0)
        self.assertIsNone(all_tied_enc.lambda_hat)

        tie_draws = [
            lgr_read.compute_tie_reading(y0, cell0, comp),
            lgr_read.compute_tie_reading(y1, cell1, comp),
            lgr_read.compute_tie_reading(y2, cell2, comp),
        ]
        agg_tie = lgr_read.aggregate_tie_draws(tie_draws)
        self.assertEqual(agg_tie.status, "ok")
        self.assertEqual(agg_tie.n_evaluable_draws, 2)
        self.assertEqual(agg_tie.n_tied_total, 4)
        expected_delta_all = (tie_draws[0].delta_all + 0.0 + tie_draws[2].delta_all) / 3.0
        expected_delta_diff = (tie_draws[0].delta_diff + tie_draws[2].delta_diff) / 2.0
        self.assertAlmostEqual(agg_tie.delta_all, expected_delta_all, places=12)
        self.assertAlmostEqual(agg_tie.delta_diff, expected_delta_diff, places=12)

        comb_draws = [
            lgr_read.compute_comb50_reading(y0, cell0, comp, pred_arm5_twin=comp),
            lgr_read.compute_comb50_reading(y1, cell1, comp, pred_arm5_twin=comp),
            lgr_read.compute_comb50_reading(y2, cell2, comp, pred_arm5_twin=comp),
        ]
        agg_comb = lgr_read.aggregate_comb50_draws(comb_draws)
        self.assertEqual(agg_comb.n_draws, 3)
        self.assertEqual(agg_comb.arm5_status, "ok")
        self.assertAlmostEqual(
            agg_comb.mse_comb, sum(c.mse_comb for c in comb_draws) / 3.0, places=12
        )
        self.assertAlmostEqual(
            agg_comb.mse_comb_arm5,
            sum(float(c.mse_comb_arm5) for c in comb_draws) / 3.0,
            places=12,
        )
        self.assertNotAlmostEqual(comb_draws[0].mse_comb, comb_draws[2].mse_comb, places=4)

        # Draw 0 has twin ('ok'), draw 1 lacks twin ('not_run') -> aggregated status is 'not_run', never 'ok'.
        partial_comb = lgr_read.aggregate_comb50_draws([
            comb_draws[0],
            lgr_read.compute_comb50_reading(y1, cell1, comp),
            comb_draws[2],
        ])
        self.assertEqual(partial_comb.arm5_status, "not_run")
        self.assertIsNone(partial_comb.mse_comb_arm5)


class Group1ModelAndLinearReadingsTests(unittest.TestCase):
    """Group 1: cf.*, probe.pb.*, probe.e3.*, and closed-form L.* linear rows."""

    def test_cf_readings_match_e3_formula_with_nonzero_target_mean(self) -> None:
        rng = np.random.default_rng(7)
        n_tr, n_te, p = 30, 20, 4
        z_tr = rng.standard_normal((n_tr, p))
        z_te = rng.standard_normal((n_te, p))
        head_tr = rng.standard_normal(n_tr)
        head_te = rng.standard_normal(n_te)
        mu = 5.25
        sd = 2.5
        true_w = np.array([1.2, -0.8, 0.5, 0.0])
        y_tr = mu + head_tr + sd * (z_tr @ true_w)
        y_te = mu + head_te + sd * (z_te @ true_w)

        readings = lgr_read.compute_cf_readings(
            lgr_read.CfInputs(
                z_train=z_tr,
                z_test=z_te,
                y_train=y_tr,
                y_test=y_te,
                head_train=head_tr,
                head_test=head_te,
                target_mean=mu,
                target_scale=sd,
                mse_ols_start=float(np.mean((y_te - (mu + head_te)) ** 2)),
                mse_oracle=0.0,
                regime="moderate",
            )
        )
        self.assertEqual(tuple(readings.keys()), ("cf.loo", "cf.1e-4", "cf.1e-1", "cf.1e2"))
        self.assertAlmostEqual(readings["cf.1e-4"].selected_alpha, 1e-4, places=15)
        self.assertAlmostEqual(readings["cf.1e-1"].selected_alpha, 1e-1, places=15)
        self.assertAlmostEqual(readings["cf.1e2"].selected_alpha, 1e2, places=15)

        # Direct reference check against d066_remedies.py:462 E3 formula with mu != 0.
        g_target = (y_tr - (mu + head_tr)) / sd
        ref = leak.fit_ridge_loocv(z_tr, g_target, z_te, alphas=leak.RIDGE_ALPHAS)
        expected_pred = mu + sd * ref.pred_test + head_te
        np.testing.assert_allclose(readings["cf.loo"].pred_test, expected_pred, rtol=1e-12, atol=1e-12)
        self.assertAlmostEqual(readings["cf.loo"].selected_alpha, ref.selected_alpha, places=15)
        self.assertLess(readings["cf.1e-4"].mse, readings["cf.1e2"].mse)

        # Held-out test target must never leak into fitted ridge alpha.
        readings_alt = lgr_read.compute_cf_readings(
            lgr_read.CfInputs(
                z_train=z_tr,
                z_test=z_te,
                y_train=y_tr,
                y_test=y_te + 999.0,
                head_train=head_tr,
                head_test=head_te,
                target_mean=mu,
                target_scale=sd,
            )
        )
        self.assertEqual(readings["cf.loo"].selected_alpha, readings_alt["cf.loo"].selected_alpha)
        np.testing.assert_array_equal(readings["cf.loo"].pred_test, readings_alt["cf.loo"].pred_test)

    def test_probe_pb_and_e3_ordering_and_hand_computed_share_with_mu(self) -> None:
        rng = np.random.default_rng(13)
        n_tr, n_te = 40, 25
        mu = 3.5
        ols_tr = mu + rng.standard_normal(n_tr)
        ols_te = mu + rng.standard_normal(n_te)
        head_tr = (ols_tr - mu) + 0.1
        head_te = (ols_te - mu) + 0.1
        sd = 1.5

        h2_tr = rng.standard_normal((n_tr, 2))
        h2_te = rng.standard_normal((n_te, 2))
        h0_tr = rng.standard_normal((n_tr, 2))
        h0_te = rng.standard_normal((n_te, 2))
        signal_tr = 2.0 * h2_tr[:, 0] - 1.0 * h2_tr[:, 1]
        signal_te = 2.0 * h2_te[:, 0] - 1.0 * h2_te[:, 1]
        y_tr = ols_tr + signal_tr
        y_te = ols_te + signal_te
        pred_oracle = y_te.copy()
        pred_model = mu + head_te + 0.5 * signal_te

        probes = lgr_read.compute_probe_readings(
            lgr_read.ProbeInputs(
                stages_train={"h0": h0_tr, "h2": h2_tr},
                stages_test={"h0": h0_te, "h2": h2_te},
                y_train=y_tr,
                y_test=y_te,
                pred_ols_start_train=ols_tr,
                pred_ols_start_test=ols_te,
                head_train=head_tr,
                head_test=head_te,
                pred_model_test=pred_model,
                target_mean=mu,
                target_scale=sd,
                mse_oracle=float(np.mean((y_te - pred_oracle) ** 2)),
                regime="strong",
            )
        )
        self.assertEqual(
            tuple(probes.keys()),
            ("probe.pb.h0", "probe.pb.h2", "probe.e3.h0", "probe.e3.h2"),
        )
        pb_h2 = probes["probe.pb.h2"]
        mse_ols = float(np.mean((y_te - ols_te) ** 2))
        self.assertAlmostEqual(pb_h2.ratio_vs_ols_start, pb_h2.mse / mse_ols, places=12)
        expected_share = paired.recoverable_share(mse_ols, pb_h2.mse, 0.0)
        self.assertAlmostEqual(pb_h2.share, expected_share, places=12)
        self.assertGreater(pb_h2.share, 0.999)

        e3_h2 = probes["probe.e3.h2"]
        mse_model = float(np.mean((y_te - pred_model) ** 2))
        self.assertAlmostEqual(e3_h2.ratio_vs_model, e3_h2.mse / mse_model, places=12)
        self.assertLess(e3_h2.ratio_vs_model, 0.01)

    def test_linear_par_inner_split_guard_and_omitted_label_invariance(self) -> None:
        rng = np.random.default_rng(21)
        b_tr, n_te, n_lags, n_nodes = 35, 30, 5, 6
        x_tr = rng.standard_normal((b_tr, n_lags, n_nodes, 2))
        x_te = rng.standard_normal((n_te, n_lags, n_nodes, 2))
        f_tr = rng.standard_normal((b_tr, 2))
        f_te = rng.standard_normal((n_te, 2))
        y_tr = 0.5 * f_tr[:, 0] + 2.5 * x_tr[:, -1, 1, 0] + 0.05 * rng.standard_normal(b_tr)
        y_te = 0.5 * f_te[:, 0] + 2.5 * x_te[:, -1, 1, 0] + 0.05 * rng.standard_normal(n_te)
        pred_oracle = 0.5 * f_te[:, 0] + 2.5 * x_te[:, -1, 1, 0]

        fold_data = lgr_read.LinearFoldArrays(
            x_train=x_tr,
            x_test=x_te,
            f_train=f_tr,
            f_test=f_te,
            y_train=y_tr,
            y_test=y_te,
            pred_oracle=pred_oracle,
            regime="strong",
        )
        par_true = lgr_read.fit_linear_par_row(fold_data, (1,), row_name="L.par.true")
        self.assertEqual(par_true.row_name, "L.par.true")
        self.assertLess(par_true.ratio_vs_ols, 0.1)
        self.assertGreater(par_true.c, 0.5)
        self.assertLessEqual(par_true.c, 1.0)

        # Label-dependent screen rows (c, q, m, k2, k3) refuse cross-fit without inner-split neighbors.
        for g_screen in ("L.par.c", "L.par.q", "L.par.m", "L.par.k2", "L.par.k3"):
            with self.assertRaises(ValueError):
                lgr_read.fit_linear_par_row(fold_data, (1,), row_name=g_screen)

        # Perturbing only split-0 validation labels leaves split-0 inner edges and OOF g byte-identical.
        def _top1_screen(x_in: np.ndarray, f_in: np.ndarray, y_in: np.ndarray) -> tuple[int, ...]:
            corrs = [
                abs(float(np.corrcoef(x_in[:, -1, j, 0], y_in)[0, 1])) for j in range(1, n_nodes)
            ]
            return (1 + int(np.argmax(corrs)),)

        oof_a, edges_a = lgr_read.linear_xfit_oof(
            fold_data, (1,), inner_neighbor_fn=_top1_screen
        )
        y_pert = y_tr.copy()
        val0 = (np.arange(b_tr) % lgr_read.XFIT_FOLDS) == 0
        y_pert[val0] += 1000.0 * x_tr[val0, -1, 4, 0]
        fold_pert = lgr_read.LinearFoldArrays(
            x_train=x_tr,
            x_test=x_te,
            f_train=f_tr,
            f_test=f_te,
            y_train=y_pert,
            y_test=y_te,
            pred_oracle=pred_oracle,
            regime="strong",
        )
        oof_b, edges_b = lgr_read.linear_xfit_oof(
            fold_pert, (1,), inner_neighbor_fn=_top1_screen
        )
        self.assertEqual(edges_a[0], edges_b[0])
        np.testing.assert_array_equal(oof_a[val0], oof_b[val0])

        # Empty neighbors: forecast equals OLS start bit for bit, c == 0.
        par_empty = lgr_read.fit_linear_par_row(
            fold_data, (), row_name="L.par.c", inner_neighbors=((), (), (), (), ())
        )
        self.assertEqual(par_empty.c, 0.0)
        np.testing.assert_array_equal(par_empty.pred_test, par_empty.pred_ols_start)

        all_row = lgr_read.fit_linear_all_row(fold_data)
        self.assertEqual(all_row.row_name, "L.all")
        self.assertEqual(all_row.neighbor_nodes, (1, 2, 3, 4, 5))
        self.assertLess(all_row.ratio_vs_ols, 0.5)

        draw_sets = ((1, 2), (2, 3), (3, 4))
        rand_row = lgr_read.fit_linear_rand_row(fold_data, draw_sets)
        self.assertEqual(rand_row.row_name, "L.rand")
        self.assertEqual(len(rand_row.draw_rows), 3)
        expected_mean_mse = sum(r.mse for r in rand_row.draw_rows) / 3.0
        self.assertAlmostEqual(rand_row.mse, expected_mean_mse, places=12)
        ens_pred = sum(r.pred_test for r in rand_row.draw_rows) / 3.0
        ens_mse = float(np.mean((y_te - ens_pred) ** 2))
        self.assertNotAlmostEqual(rand_row.mse, ens_mse, places=3)

    def test_l2stage_not_applicable(self) -> None:
        # A3 decision: no generator has a parent that depends on its in-neighbours, so L.2stage
        # returns not_applicable with reason no_mediated_path on every generator and computes nothing.
        class _MustNotTouch:
            def __getattr__(self, name: str) -> object:
                raise AssertionError(f"L.2stage must compute nothing, but accessed {name!r}")

        sentinel = _MustNotTouch()
        for gen in lgr.A3_GENERATORS:
            res = lgr_read.fit_linear_two_stage_row(
                sentinel, {1: (4,), 2: (5,)}, generator=gen
            )
            self.assertEqual(res.row_name, "L.2stage")
            self.assertEqual(res.status, "not_applicable")
            self.assertEqual(res.reason, "no_mediated_path")
            self.assertEqual(res.generator, gen)
            self.assertIsNone(res.mse)
            self.assertIsNone(res.ratio_vs_ols)
            self.assertIsNone(res.share)

        with self.assertRaises(ValueError):
            lgr_read.fit_linear_two_stage_row(None, None, generator="unknown_gen")


class Group2AttnPermTests(unittest.TestCase):
    """Group 2: diag_attn_perm over saved attention arrays and permuted predictions."""

    def test_attn_perm_two_edge(self) -> None:
        # Two real in-edges into target 0 in relation 0, with unequal weights and messages.
        edge_index = np.array([[1, 2], [0, 0]], dtype=np.int64)
        edge_type = np.array([0, 0], dtype=np.int64)
        # Saved attention weights [n_test, heads, E] and abstain weights [n_test, heads, 1].
        attn = np.array([[[0.7, 0.2]], [[0.6, 0.3]]], dtype=np.float64)
        abstain = np.array([[[0.1]], [[0.1]]], dtype=np.float64)
        perm_attn, perm_abstain = lgr_read.permute_attention_weights(
            attn, edge_index, edge_type, norm_mode="pr", abstain_weights=abstain
        )
        np.testing.assert_array_equal(
            perm_attn, np.array([[[0.2, 0.7]], [[0.3, 0.6]]], dtype=np.float64)
        )
        # Abstain slot keeps its exact weight.
        np.testing.assert_array_equal(perm_abstain, abstain)

        # Hand-computed forecast change for unequal messages [10.0, 2.0] and target y = [7.4, 6.6].
        messages = np.array([10.0, 2.0], dtype=np.float64)
        pred_base = (attn[:, 0, :] @ messages)  # [7.4, 6.6]
        pred_perm = (perm_attn[:, 0, :] @ messages)  # [3.4, 4.2]
        y_test = pred_base.copy()
        # Base MSE = 0.0; Perm MSE = mean([(7.4-3.4)^2, (6.6-4.2)^2]) = mean([16.0, 5.76]) = 10.88.
        reading = lgr_read.compute_diag_attn_perm(
            lgr_read.AttnPermInputs(
                y_test=y_test,
                edge_index=edge_index,
                edge_type=edge_type,
                norm_mode="pr",
                attn_weights=attn,
                pred_base=pred_base,
                pred_perm=pred_perm,
            )
        )
        self.assertEqual(reading.status, "ok")
        self.assertEqual(reading.n_eligible_groups, 1)
        self.assertEqual(reading.n_eligible_edges, 2)
        self.assertAlmostEqual(reading.mse_base, 0.0, places=12)
        self.assertAlmostEqual(reading.mse_perm, 10.88, places=12)
        self.assertAlmostEqual(reading.mse_change, 10.88, places=12)

        # 3-edge cyclic derangement: [w0, w1, w2] -> [w2, w0, w1] (no fixed point).
        edge_index_3 = np.array([[1, 2, 3], [0, 0, 0]], dtype=np.int64)
        edge_type_3 = np.array([0, 0, 0], dtype=np.int64)
        attn_3 = np.array([0.5, 0.3, 0.2], dtype=np.float64)
        perm_3, _ = lgr_read.permute_attention_weights(attn_3, edge_index_3, edge_type_3, norm_mode="pr")
        np.testing.assert_array_equal(perm_3, np.array([0.2, 0.5, 0.3], dtype=np.float64))

        # Two edges into target 0 in different relations: ineligible under pr, eligible under x.
        edge_type_diff = np.array([0, 1], dtype=np.int64)
        pr_res = lgr_read.compute_diag_attn_perm(
            lgr_read.AttnPermInputs(
                y_test=y_test,
                edge_index=edge_index,
                edge_type=edge_type_diff,
                norm_mode="pr",
                attn_weights=attn,
                pred_base=pred_base,
                pred_perm=pred_perm,
            )
        )
        self.assertEqual(pr_res.status, "not_applicable_no_eligible_edge")
        self.assertIsNone(pr_res.mse_change)

        x_res = lgr_read.compute_diag_attn_perm(
            lgr_read.AttnPermInputs(
                y_test=y_test,
                edge_index=edge_index,
                edge_type=edge_type_diff,
                norm_mode="x",
                attn_weights=attn,
                pred_base=pred_base,
                pred_perm=pred_perm,
            )
        )
        self.assertEqual(x_res.status, "ok")
        self.assertAlmostEqual(x_res.mse_change, 10.88, places=12)

    def test_attn_perm_not_applicable_cases(self) -> None:
        y = np.array([1.0, 2.0], dtype=np.float64)
        edge_index = np.array([[1, 2], [0, 0]], dtype=np.int64)
        edge_type = np.array([0, 0], dtype=np.int64)
        for sc in ("mean", "sig"):
            res = lgr_read.compute_diag_attn_perm(
                lgr_read.AttnPermInputs(
                    y_test=y,
                    edge_index=edge_index,
                    edge_type=edge_type,
                    sc_level=sc,
                    pred_base=y,
                    pred_perm=y + 1.0,
                )
            )
            self.assertEqual(res.status, "not_applicable")
            self.assertIsNone(res.mse_change)

        for g in ("none", "zero"):
            res = lgr_read.compute_diag_attn_perm(
                lgr_read.AttnPermInputs(
                    y_test=y,
                    edge_index=np.zeros((2, 0), dtype=np.int64),
                    edge_type=np.zeros((0,), dtype=np.int64),
                    g_level=g,
                    pred_base=y,
                    pred_perm=y,
                )
            )
            self.assertEqual(res.status, "not_applicable")
            self.assertIsNone(res.mse_change)

        single = lgr_read.compute_diag_attn_perm(
            lgr_read.AttnPermInputs(
                y_test=y,
                edge_index=np.array([[1], [0]], dtype=np.int64),
                edge_type=np.array([0], dtype=np.int64),
                pred_base=y,
                pred_perm=y,
            )
        )
        self.assertEqual(single.status, "not_applicable_no_eligible_edge")
        self.assertIsNone(single.mse_change)

    def test_shrunk_cell_readings(self) -> None:
        edge_index = np.array([[1, 2], [0, 0]], dtype=np.int64)
        edge_type = np.array([0, 0], dtype=np.int64)
        y_test = np.array([2.0, 4.0], dtype=np.float64)
        pred_head = np.array([1.0, 1.0], dtype=np.float64)
        scale = 2.0
        g_base = np.array([0.5, 1.5], dtype=np.float64)  # pred_head + 2*1*g_base = [2.0, 4.0]
        g_perm = np.array([0.0, 0.5], dtype=np.float64)  # pred_head + 2*1*g_perm = [1.0, 2.0]

        # At c_raw = 0.0: xs gives exactly 0.0 while base s0 (c=1.0) is non-zero.
        base_s0 = lgr_read.diag_attn_perm_for_shrunk_cell(
            lgr_read.ShrunkAttnPermInputs(
                y_test=y_test,
                edge_index=edge_index,
                edge_type=edge_type,
                pred_head=pred_head,
                target_scale=scale,
                g_base=g_base,
                g_perm=g_perm,
                c_raw=0.0,
                s_level="s0",
            )
        )
        xs_zero = lgr_read.diag_attn_perm_for_shrunk_cell(
            lgr_read.ShrunkAttnPermInputs(
                y_test=y_test,
                edge_index=edge_index,
                edge_type=edge_type,
                pred_head=pred_head,
                target_scale=scale,
                g_base=g_base,
                g_perm=g_perm,
                c_raw=0.0,
                s_level="xs",
            )
        )
        self.assertEqual(xs_zero.status, "ok")
        self.assertEqual(xs_zero.c, 0.0)
        self.assertEqual(xs_zero.mse_change, 0.0)
        self.assertEqual(base_s0.c, 1.0)
        # Base s0: mse_base = 0, mse_perm = mean([(2-1)^2, (4-2)^2]) = 2.5.
        self.assertAlmostEqual(base_s0.mse_change, 2.5, places=12)

        # At c_raw = 1.75: xs clips to 1.0, xr clips to 1.75 -> distinct hand-computed values.
        xs_clip = lgr_read.diag_attn_perm_for_shrunk_cell(
            lgr_read.ShrunkAttnPermInputs(
                y_test=y_test,
                edge_index=edge_index,
                edge_type=edge_type,
                pred_head=pred_head,
                target_scale=scale,
                g_base=g_base,
                g_perm=g_perm,
                c_raw=1.75,
                s_level="xs",
            )
        )
        xr_clip = lgr_read.diag_attn_perm_for_shrunk_cell(
            lgr_read.ShrunkAttnPermInputs(
                y_test=y_test,
                edge_index=edge_index,
                edge_type=edge_type,
                pred_head=pred_head,
                target_scale=scale,
                g_base=g_base,
                g_perm=g_perm,
                c_raw=1.75,
                s_level="xr",
            )
        )
        self.assertEqual(xs_clip.c, 1.0)
        self.assertEqual(xr_clip.c, 1.75)
        self.assertAlmostEqual(xs_clip.mse_change, 2.5, places=12)
        # xr (c=1.75): pred_base = [1+3.5*0.5, 1+3.5*1.5] = [2.75, 6.25] -> mse_base = mean([0.75^2, 2.25^2]) = 2.8125
        # pred_perm = [1+0, 1+3.5*0.5] = [1.0, 2.75] -> mse_perm = mean([1.0^2, 1.25^2]) = 1.28125
        # mse_change = 1.28125 - 2.8125 = -1.53125
        self.assertAlmostEqual(xr_clip.mse_change, -1.53125, places=12)
        self.assertNotAlmostEqual(xs_clip.mse_change, xr_clip.mse_change, places=4)


class Group3PackageHJTests(unittest.TestCase):
    """Group 3: A4 rev 2 Package H loo/aoi table, Package J comparisons, and frozen effects.json."""

    def test_package_h_and_j_rev2_counts_twins_and_xs_xr_non_collapse(self) -> None:
        self.assertEqual(
            lgr.canonical_string(lgr_read.HSTAR_LEVELS),
            "X.l1.lin.s0.t.x.a1.gat.d16.h1.b2.e1.u0.rjt.n0.z.t0.p0.r0",
        )
        self.assertEqual(lgr_read.H_CHOICES, ("E", "R", "G", "N", "AB", "B", "EA", "AN"))

        h_base = lgr_read.package_h_named_cells()
        self.assertIn("H24.xs", h_base)
        h_with_twins = lgr_read.with_arm5_twins(h_base)
        self.assertEqual(len(h_with_twins), 84)
        self.assertEqual(len({lgr.canonical_string(lv) for lv in h_with_twins.values()}), 62)

        j_base = lgr_read.package_j_named_cells()
        j_with_twins = lgr_read.with_arm5_twins(j_base)
        self.assertEqual(len(j_with_twins), 248)
        self.assertEqual(len({lgr.canonical_string(lv) for lv in j_with_twins.values()}), 97)

        # xs and xr share fit keys, but their clipping multipliers differ -> NOT identity_zero.
        self.assertFalse(
            lgr_read.cells_collapse_identical(
                h_base["H24.xs"], lgr_read.H24_XR_LEVELS, "screened", "moderate"
            )
        )

    def test_package_h_loo_aoi_context_dependent_gnb_and_failed_count(self) -> None:
        seeds = tuple(range(11, 21))
        hstar_id = lgr.canonical_string(lgr_read.HSTAR_LEVELS)
        v1_id = lgr.canonical_string(lgr.V1)
        v1_gt_id = lgr.canonical_string(lgr.make_levels(lgr.V1, G="t"))

        outcomes: list[lgr_read.SeedOutcome] = []
        for gen in ("screened", "twohop"):
            for i, s in enumerate(seeds):
                fhash = f"fold_{gen}_mod_{s}"
                base_mse = 1.0 + 0.01 * i
                mses: dict[str, float] = {
                    hstar_id: base_mse - 0.30,
                    v1_id: base_mse,
                    v1_gt_id: base_mse - 0.05,
                }
                for fac in lgr_read.H_CHOICES:
                    loo_lv = lgr.make_levels(lgr_read.HSTAR_LEVELS, **{fac: lgr.V1[fac]})
                    loo_id = lgr.canonical_string(loo_lv)
                    aoi_base = lgr.make_levels(lgr.V1, G="t") if fac in lgr_read.H_NEEDS_T else lgr.V1
                    aoi_lv = lgr.make_levels(aoi_base, **{fac: lgr_read.HSTAR_LEVELS[fac]})
                    aoi_id = lgr.canonical_string(aoi_lv)
                    jitter = 0.002 * ((s - 15.5) / 5.0)
                    if fac == "E":
                        mses[loo_id] = mses[hstar_id] + 0.10 + jitter
                        mses[aoi_id] = mses[v1_id] - (0.08 + jitter)
                    elif fac == "R":
                        # Both CIs strictly exclude 0 with opposite signs -> context_dependent=True.
                        mses[loo_id] = mses[hstar_id] + 0.12 + jitter
                        mses[aoi_id] = mses[v1_id] - (-0.06 + jitter)
                    elif fac == "AB":
                        # Opposite-sign means, but LOO spans 0 (mean=+0.05, high SD) -> context_dependent=False.
                        wide = (-1.0, 1.0, 3.0, -2.0, 2.0, -1.5, 1.5, -0.5, 0.5, -2.5)[i]
                        mses[loo_id] = mses[hstar_id] + 0.05 + wide
                        mses[aoi_id] = mses[v1_id] - (-0.06 + jitter)
                    elif fac == "G":
                        mses[loo_id] = mses[hstar_id] + 0.07 + jitter
                    else:
                        mses.setdefault(loo_id, mses[hstar_id] + 0.04 + jitter)
                        base_ref = mses[v1_gt_id] if fac in lgr_read.H_NEEDS_T else mses[v1_id]
                        mses.setdefault(aoi_id, base_ref - (0.03 + jitter))
                for cell_id, mse_val in mses.items():
                    outcomes.append(
                        lgr_read.SeedOutcome(
                            cell=cell_id,
                            generator=gen,
                            regime="moderate",
                            seed=s,
                            fold_sha256=fhash,
                            status="ok",
                            mse=mse_val,
                        )
                    )

        rows = lgr_read.build_package_h_loo_aoi_table(
            outcomes, generators=("screened", "twohop"), regimes=("moderate",)
        )
        by_key = {(r.generator, r.choice): r for r in rows}
        self.assertEqual(len(rows), 16)

        row_e = by_key[("screened", "E")]
        self.assertEqual(row_e.loo_label, "E")
        self.assertEqual(row_e.loo_n_failed, 0)
        self.assertEqual(row_e.aoi_n_failed, 0)
        self.assertFalse(row_e.context_dependent)
        self.assertAlmostEqual(row_e.loo.mean, 0.10, places=10)
        self.assertAlmostEqual(row_e.aoi.mean, 0.08, places=10)

        # R: both CIs exclude 0 with opposite signs -> context_dependent=True.
        row_r = by_key[("screened", "R")]
        self.assertTrue(row_r.context_dependent)

        # AB: opposite-sign means but LOO CI spans 0 -> context_dependent=False.
        row_ab = by_key[("screened", "AB")]
        self.assertGreater(row_ab.loo.mean, 0.0)
        self.assertLess(row_ab.loo.ci_low, 0.0)
        self.assertLess(row_ab.aoi.ci_high, 0.0)
        self.assertFalse(row_ab.context_dependent)

        # G: C1 reverts N and B; published label is G+N+B.
        row_g = by_key[("screened", "G")]
        self.assertEqual(row_g.loo_label, "G+N+B")
        self.assertEqual(row_g.loo_level_not_run, ("N", "B"))
        self.assertAlmostEqual(row_g.aoi.mean, 0.05, places=10)

        self.assertEqual(by_key[("screened", "N")].aoi_base_cell, v1_gt_id)
        self.assertEqual(by_key[("screened", "B")].aoi_base_cell, v1_gt_id)
        self.assertEqual(by_key[("screened", "E")].aoi_base_cell, v1_id)

        row_ea_two = by_key[("twohop", "EA")]
        self.assertEqual(row_ea_two.loo.status, "identity_zero")
        self.assertEqual(row_ea_two.aoi.status, "identity_zero")
        self.assertFalse(row_ea_two.context_dependent)

    def test_context_dependent_excludes_g(self) -> None:
        # A4 rev 4 section 2: G is excluded from context_dependent because loo_G+N+B changes G, N, B
        # jointly while aoi_G changes G alone; even a purely additive response (G=+0.30, N+B=-0.50)
        # yields opposite signs with both CIs excluding 0 and MUST NOT be labelled context_dependent.
        seeds = lgr_read.CONFIRM_SEEDS
        hstar_id = lgr.canonical_string(lgr_read.HSTAR_LEVELS)
        v1_id = lgr.canonical_string(lgr.V1)
        v1_gt_id = lgr.canonical_string(lgr.make_levels(lgr.V1, G="t"))
        loo_g_id = lgr.canonical_string(lgr.make_levels(lgr_read.HSTAR_LEVELS, G=lgr.V1["G"]))
        loo_e_id = lgr.canonical_string(lgr.make_levels(lgr_read.HSTAR_LEVELS, E=lgr.V1["E"]))
        aoi_e_id = lgr.canonical_string(lgr.make_levels(lgr.V1, E=lgr_read.HSTAR_LEVELS["E"]))

        outcomes: list[lgr_read.SeedOutcome] = []
        for idx, s in enumerate(seeds):
            fh = f"f_ctx_g_{s}"
            base = 1.0 + 0.01 * idx
            # Additive G: aoi_G = MSE(v1) - MSE(v1+G=t) = +0.30 > 0;
            # loo_G+N+B = MSE(H*-G) - MSE(H*) = -0.20 < 0 (G=+0.30, N+B=-0.50).
            # Non-G factor E: opposite wholly-nonzero signs -> context_dependent=True!
            jitter = 0.005 * (idx % 3 - 1)
            mses = {
                hstar_id: base,
                loo_g_id: base - 0.20 + jitter,
                v1_id: base + 0.30,
                v1_gt_id: base + jitter,
                loo_e_id: base + 0.25 + jitter,  # loo_E = +0.25 (CI > 0)
                aoi_e_id: base + 0.55 + jitter,  # aoi_E = MSE(v1) - MSE(v1+E) = -0.25 (CI < 0)
            }
            for cell_id, mv in mses.items():
                outcomes.append(
                    lgr_read.SeedOutcome(cell_id, "screened", "moderate", s, fh, "ok", mse=mv)
                )

        rows = lgr_read.build_package_h_loo_aoi_table(
            outcomes, generators=("screened",), regimes=("moderate",)
        )
        by_fac = {r.choice: r for r in rows}
        row_g = by_fac["G"]
        self.assertEqual(row_g.loo_label, "G+N+B")
        self.assertLess(row_g.loo.ci_high, 0.0)
        self.assertGreater(row_g.aoi.ci_low, 0.0)
        self.assertFalse(row_g.context_dependent)
        self.assertTrue(by_fac["E"].context_dependent)

    def test_coverage_effective(self) -> None:
        # A4 rev 4 section 2: coverage checks per-panel effective registry keys, exact frozen
        # endpoints per applicable panel, and emitted publication data (never cell names or
        # ID substrings or unverified field-name sets).
        h_cells = lgr_read.with_arm5_twins(lgr_read.package_h_named_cells())
        j_cells = lgr_read.with_arm5_twins(lgr_read.package_j_named_cells())
        b_cells = {
            (f"{name}@b{b_sz}", b_sz): lv
            for b_sz in lgr_read.B_BLOCK_SIZES
            for name, lv in lgr_read.with_arm5_twins(lgr_read.B_BLOCK_CELLS).items()
        }
        all_cells = {
            **{(k, 109): v for k, v in h_cells.items()},
            **{(k, 109): v for k, v in j_cells.items()},
            **b_cells,
        }
        effects = lgr_read.build_a4_effect_list(regimes=("moderate",))
        full_cell_row = {
            "head_only_mse": 1.0,
            "oracle_mse": 0.5,
            "comb50": {"status": "ok"},
            "comb50.arm5": {"status": "ok"},
            "enc": {"status": "ok"},
            "diag_attn_perm": {"status": "ok"},
            "cf.ridge": {"status": "ok"},
            "H24.xs": {"status": "ok"},
            "H24.xr": {"status": "ok"},
            "R1": {"status": "ok"},
            "L.par": {"status": "ok"},
            "L.rand": {"status": "ok"},
            "L.all": {"status": "ok"},
        }
        full_effect_row = {"tie": {"status": "ok"}}
        pub_sample = lgr_read.PublicationCoverageSample(
            cell_rows=(full_cell_row,),
            effect_rows=(full_effect_row,),
        )

        # Full effective per-panel registry + frozen effects + emitted publication rows passes.
        lgr_read.verify_a4_coverage(all_cells, effects, pub_sample)

        # 1. Removing oracle_mse from emitted cell rows fails coverage!
        no_oracle = lgr_read.PublicationCoverageSample(
            cell_rows=({k: v for k, v in full_cell_row.items() if k != "oracle_mse"},),
            effect_rows=(full_effect_row,),
        )
        with self.assertRaises(ValueError):
            lgr_read.verify_a4_coverage(all_cells, effects, no_oracle)

        # 2. Removing diag_attn_perm from emitted cell rows fails coverage!
        no_perm = lgr_read.PublicationCoverageSample(
            cell_rows=({k: v for k, v in full_cell_row.items() if k != "diag_attn_perm"},),
            effect_rows=(full_effect_row,),
        )
        with self.assertRaises(ValueError):
            lgr_read.verify_a4_coverage(all_cells, effects, no_perm)

        # 3. Omitting tie from actual emitted effect rows fails coverage!
        no_tie = lgr_read.PublicationCoverageSample(
            cell_rows=(full_cell_row,),
            effect_rows=({},),
        )
        with self.assertRaises(ValueError):
            lgr_read.verify_a4_coverage(all_cells, effects, no_tie)

        # 4. Giving a named cell a wrong G level while keeping its name fails coverage!
        bad_cells = dict(all_cells)
        bad_cells[("A11.G=k2", 109)] = lgr.make_levels(E="l6", R="lin", G="c")
        with self.assertRaises(ValueError):
            lgr_read.verify_a4_coverage(bad_cells, effects, pub_sample)

        # 5. Dropping ONLY nonlin's topk effects while keeping screened's fails per-panel coverage!
        no_nonlin_topk = tuple(
            e for e in effects if not (e.family == "topk" and e.generator == "nonlin")
        )
        with self.assertRaises(ValueError):
            lgr_read.verify_a4_coverage(all_cells, no_nonlin_topk, pub_sample)

        # 6. Keeping an effect_id string while swapping its cell_b_canonical endpoint fails!
        swapped_effs = tuple(
            lgr_read.EffectSpec(
                effect_id=e.effect_id,
                package=e.package,
                family=e.family,
                cell_a_name=e.cell_a_name,
                cell_a_canonical=e.cell_a_canonical,
                cell_a_sample_size=e.cell_a_sample_size,
                cell_b_name="WRONG",
                cell_b_canonical=lgr.canonical_string(lgr.V1),
                cell_b_sample_size=e.cell_b_sample_size,
                generator=e.generator,
                regime=e.regime,
            )
            if e.effect_id == "PkgJ:topk:A11.k2_vs_rk2:screened:moderate"
            else e
            for e in effects
        )
        with self.assertRaises(ValueError):
            lgr_read.verify_a4_coverage(all_cells, swapped_effs, pub_sample)

    def test_a4_rev5_frozen_effects_families_weights_and_artifact(self) -> None:
        effects = lgr_read.build_a4_effect_list(
            generators=("screened", "twohop", "known1hop"), regimes=("moderate",)
        )
        families = {e.family for e in effects}
        self.assertEqual(
            families,
            {
                "loo",
                "aoi",
                "h_variant",
                "tiers",
                "relax",
                "decoder",
                "shrink",
                "arch",
                "graph",
                "topk",
                "gatv2",
                "attn",
                "ea",
                "var",
                "size",
            },
        )
        ids = {e.effect_id for e in effects}
        self.assertEqual(len(ids), len(effects))

        # A4 rev 5 4.8.2: tiers (H22: H* vs H*.G=q, label 't vs q (with N, B)') and relax (H26: q vs c) on screened/nonlin.
        tiers_scr = [e for e in effects if e.family == "tiers" and e.generator == "screened"]
        relax_scr = [e for e in effects if e.family == "relax" and e.generator == "screened"]
        self.assertEqual(len(tiers_scr), 1)
        self.assertEqual(len(relax_scr), 1)
        self.assertEqual(tiers_scr[0].label, "t vs q (with N, B)")
        self.assertEqual(tiers_scr[0].cell_a_canonical, lgr.canonical_string(lgr_read.HSTAR_LEVELS))
        self.assertEqual(
            tiers_scr[0].cell_b_canonical,
            lgr.canonical_string(lgr.make_levels(lgr_read.HSTAR_LEVELS, G="q")),
        )
        self.assertEqual(
            relax_scr[0].cell_a_canonical,
            lgr.canonical_string(lgr.make_levels(lgr_read.HSTAR_LEVELS, G="q")),
        )
        self.assertEqual(
            relax_scr[0].cell_b_canonical,
            lgr.canonical_string(lgr.make_levels(lgr_read.HSTAR_LEVELS, G="c")),
        )
        self.assertEqual([e for e in effects if e.family in ("tiers", "relax") and e.generator != "screened"], [])

        # A4 rev 5 4.8.2: gatv2 pairs (gv2 vs mean and gv2 vs none at identical arch/G/N/AB/EA).
        gatv2_scr = [e for e in effects if e.family == "gatv2" and e.generator == "screened"]
        self.assertTrue(gatv2_scr)
        self.assertIn("PkgJ:gatv2:A11.G=c.pr.a0.e0.gv2_vs_mean:screened:moderate", ids)
        self.assertIn("PkgJ:gatv2:A11.G=c.pr.a0.e0.gv2_vs_none:screened:moderate", ids)
        self.assertIn("PkgJ:gatv2:A11.G=t.x.a1.e1.gv2_vs_mean:screened:moderate", ids)
        self.assertIn("PkgJ:gatv2:A11.G=t.x.a1.e1.gv2_vs_none:screened:moderate", ids)

        # A4 rev 4 4.8.2: topk family (k2 vs rk2, k3 vs rk3, k2 vs none, k3 vs none) on screened/nonlin only.
        topk_scr = {e.effect_id for e in effects if e.family == "topk" and e.generator == "screened"}
        topk_nonscr = [e for e in effects if e.family == "topk" and e.generator != "screened"]
        self.assertEqual(topk_nonscr, [])
        for arch in ("v1", "A10", "A01", "A11"):
            self.assertIn(f"PkgJ:topk:{arch}.k2_vs_rk2:screened:moderate", topk_scr)
            self.assertIn(f"PkgJ:topk:{arch}.k3_vs_rk3:screened:moderate", topk_scr)
            self.assertIn(f"PkgJ:topk:{arch}.k2_vs_none:screened:moderate", topk_scr)
            self.assertIn(f"PkgJ:topk:{arch}.k3_vs_none:screened:moderate", topk_scr)
        self.assertEqual(len(topk_scr), 16)

        # A4 rev 3 4.8.1: weights -1 on candidate A, +1 on reference B -> MSE(B) - MSE(A) > 0.
        self.assertTrue(all(e.weight_a == -1.0 and e.weight_b == 1.0 for e in effects))
        self.assertTrue(all(e.direction == "mse_b_minus_mse_a_gt_0" for e in effects))
        for e in effects:
            expected_pairing = (
                "different_heldout_rows"
                if (e.family == "size" and e.generator == "known1hop")
                else "matched_heldout_sha256"
            )
            self.assertEqual(e.pairing, expected_pairing)

        # Verify A4 rev 3 4.8.2 exact endpoint conventions:
        # 1. H loo G is labelled G+N+B with A=H*, B=H*-G.
        self.assertIn("PkgH:loo:G+N+B:screened:moderate", ids)
        # 2. H decoder: H*.R=mlp.S=s0 vs H*; shrink: H24.{w1,w10,w100,xs} vs H*.R=mlp.S=s0.
        self.assertIn("PkgH:decoder:H*.R=mlp.S=s0_vs_H*:screened:moderate", ids)
        shrink_scr = {
            e.cell_a_name: e.cell_b_name
            for e in effects
            if e.family == "shrink" and e.generator == "screened"
        }
        self.assertEqual(
            shrink_scr,
            {
                "H24.w1": "H*.R=mlp.S=s0",
                "H24.w10": "H*.R=mlp.S=s0",
                "H24.w100": "H*.R=mlp.S=s0",
                "H24.xs": "H*.R=mlp.S=s0",
            },
        )
        # H24 cells and H22/H26 G=q are isolated in shrink/decoder/tiers/relax, NOT duplicated in h_variant.
        hvar_scr = {e.cell_a_name for e in effects if e.family == "h_variant" and e.generator == "screened"}
        self.assertIn("H*.E=dir", hvar_scr)
        self.assertTrue(hvar_scr.isdisjoint({"H24.w1", "H24.w10", "H24.w100", "H24.xs", "H*.G=q"}))
        # 3. J arch: A10/A01/A11 against v1 at same G (no A11_vs_A10).
        arch_effects = [e for e in effects if e.family == "arch"]
        self.assertTrue(all(e.cell_b_name.startswith("v1.G=") for e in arch_effects))
        # 4. J graph: EVERY applicable G != c as A against c as B.
        graph_scr_a11 = {
            e.cell_a_name: e.cell_b_name
            for e in effects
            if e.family == "graph"
            and e.generator == "screened"
            and e.cell_a_name.startswith("A11.G=")
        }
        expected_g = {"q", "m", "t", "none", "zero", "true", "rand", "k2", "k3", "rk2", "rk3"}
        self.assertEqual(set(graph_scr_a11), {f"A11.G={g}" for g in expected_g})
        self.assertEqual(set(graph_scr_a11.values()), {"A11.G=c"})
        # 5. J attn: all at EA=e0 against A11.G={g}.pr.a0.gat.e0; J ea: each e1 against its e0 twin.
        attn_scr = [e for e in effects if e.family == "attn" and e.generator == "screened"]
        self.assertTrue(attn_scr)
        self.assertTrue(all(".e0" in e.cell_a_name and ".e1" not in e.cell_a_name for e in attn_scr))
        self.assertTrue(
            all(e.cell_b_name in ("A11.G=c.pr.a0.gat.e0", "A11.G=t.pr.a0.gat.e0") for e in attn_scr)
        )
        ea_scr = [e for e in effects if e.family == "ea" and e.generator == "screened"]
        self.assertTrue(ea_scr)
        for e in ea_scr:
            self.assertTrue(e.cell_a_name.endswith(".e1"))
            self.assertEqual(e.cell_b_name, e.cell_a_name[:-3] + ".e0")
        # 6. J size: B-block cells (H*, v1, A11t) at B=218/436 vs B=109.
        size_scr = {e.effect_id for e in effects if e.family == "size" and e.generator == "screened"}
        self.assertEqual(
            size_scr,
            {
                "PkgJ:size:H*@b218_vs_b109:screened:moderate",
                "PkgJ:size:H*@b436_vs_b109:screened:moderate",
                "PkgJ:size:v1@b218_vs_b109:screened:moderate",
                "PkgJ:size:v1@b436_vs_b109:screened:moderate",
                "PkgJ:size:A11t@b218_vs_b109:screened:moderate",
                "PkgJ:size:A11t@b436_vs_b109:screened:moderate",
            },
        )

        # Write, verify, and refuse tampered effects.json.
        with tempfile.TemporaryDirectory() as tmp:
            epath = Path(tmp) / "effects.json"
            written, digest = lgr_read.write_effects_artifact(epath, effects)
            self.assertEqual(digest, lgr_read.effects_sha256(effects))
            loaded = lgr_read.load_and_verify_effects_artifact(written, expected_sha256=digest)
            self.assertEqual(loaded, effects)
            with self.assertRaises(lgr_read.LeadListError):
                lgr_read.load_and_verify_effects_artifact(written, expected_sha256="0" * 64)
            written.write_text(written.read_text(encoding="utf-8") + " ", encoding="utf-8")
            with self.assertRaises(lgr_read.LeadListError):
                lgr_read.load_and_verify_effects_artifact(written, expected_sha256=digest)

        # Evaluate frozen effects: delta = -1*MSE(A) + 1*MSE(B) = MSE(B) - MSE(A) > 0 means A helps.
        target_eff = next(
            e for e in effects if e.effect_id == "PkgJ:graph:A11.G=t_vs_c:twohop:moderate"
        )
        ea_two = next(
            e
            for e in effects
            if e.effect_id == "PkgJ:ea:A11.G=t.pr.a0.gat.e1_vs_e0:twohop:moderate"
        )
        seeds = lgr_read.CONFIRM_SEEDS
        outcomes = []
        preds = {}
        y_vec = np.zeros(4, dtype=np.float64)
        for s in seeds:
            fhash = f"ftwo_{s}"
            hhash = f"htwo_{s}"
            outcomes.append(
                lgr_read.SeedOutcome(
                    target_eff.cell_a_canonical, "twohop", "moderate", s, fhash, "ok",
                    mse=0.80, heldout_sha256=hhash,
                )
            )
            outcomes.append(
                lgr_read.SeedOutcome(
                    target_eff.cell_b_canonical, "twohop", "moderate", s, fhash, "ok",
                    mse=0.95, heldout_sha256=hhash,
                )
            )
            preds[(target_eff.cell_a_canonical, "twohop", "moderate", s, 109)] = np.full(4, 0.89442719)
            preds[(target_eff.cell_b_canonical, "twohop", "moderate", s, 109)] = np.full(4, 0.97467943)
        evals = lgr_read.evaluate_frozen_effects(
            (target_eff, ea_two),
            outcomes,
            y_test_by_fold={("twohop", "moderate", s, 109): y_vec for s in seeds},
            pred_by_outcome=preds,
        )
        by_id = {r.spec.effect_id: r for r in evals}
        self.assertAlmostEqual(by_id[target_eff.effect_id].summary.mean, 0.15, places=12)
        self.assertEqual(by_id[target_eff.effect_id].tie_status, "ok")
        self.assertEqual(by_id[target_eff.effect_id].seeds_observed, seeds)
        self.assertEqual(by_id[ea_two.effect_id].summary.status, "identity_zero")

    def test_cross_size_pairing_and_fold_hash_guard(self) -> None:
        # heldout_digest hashes ordered inputs and targets; permuting rows changes the digest.
        x_a = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float64)
        y_a = np.array([10.0, 20.0], dtype=np.float64)
        h_a = lgr_read.heldout_digest(x_a, y_a)
        h_perm = lgr_read.heldout_digest(x_a[::-1], y_a[::-1])
        self.assertEqual(len(h_a), 64)
        self.assertNotEqual(h_a, h_perm)

        # Cross-size pairing matches by heldout_sha256 on screened, with verified sample sizes.
        rows_b109 = {
            s: lgr_read.SeedOutcome(
                "H*",
                "screened",
                "moderate",
                s,
                f"f109_{s}",
                "ok",
                mse=1.0,
                heldout_sha256=f"h_{s}",
                sample_size=109,
            )
            for s in (11, 12, 13, 14)
        }
        rows_b218 = {
            s: lgr_read.SeedOutcome(
                "H*",
                "screened",
                "moderate",
                s,
                f"f218_{s}",
                "ok",
                mse=0.8,
                heldout_sha256=f"h_{s}",
                sample_size=218,
            )
            for s in (11, 12, 13, 14)
        }
        summary, label, n_failed = lgr_read.pair_cross_size_outcomes(
            rows_b218,
            rows_b109,
            lgr_read.CrossSizeSpec(
                generator="screened",
                regime="moderate",
                sample_size_a=218,
                sample_size_b=109,
                metric="mse",
            ),
        )
        self.assertEqual(label, "matched_heldout_sha256")
        self.assertEqual(n_failed, 0)
        self.assertAlmostEqual(summary.mean, -0.2, places=12)

        # Permuted/mismatched heldout_sha256 is rejected on screened.
        rows_bad = dict(rows_b218)
        rows_bad[12] = lgr_read.SeedOutcome(
            "H*",
            "screened",
            "moderate",
            12,
            "f218_12",
            "ok",
            mse=0.8,
            heldout_sha256="permuted",
            sample_size=218,
        )
        with self.assertRaises(ValueError):
            lgr_read.pair_cross_size_outcomes(
                rows_bad,
                rows_b109,
                lgr_read.CrossSizeSpec(
                    generator="screened",
                    regime="moderate",
                    sample_size_a=218,
                    sample_size_b=109,
                ),
            )

        # screened rows passed under generator='known1hop' must be rejected (no spoofing exception).
        with self.assertRaises(ValueError):
            lgr_read.pair_cross_size_outcomes(
                rows_bad,
                rows_b109,
                lgr_read.CrossSizeSpec(
                    generator="known1hop",
                    regime="moderate",
                    sample_size_a=218,
                    sample_size_b=109,
                ),
            )

        # Genuine known1hop rows use within-seed differences and label different_heldout_rows.
        k1h_109 = {
            s: lgr_read.SeedOutcome(
                "H*",
                "known1hop",
                "moderate",
                s,
                f"k109_{s}",
                "ok",
                mse=1.0,
                heldout_sha256=f"kh109_{s}",
                sample_size=109,
            )
            for s in (11, 12, 13, 14)
        }
        k1h_218 = {
            s: lgr_read.SeedOutcome(
                "H*",
                "known1hop",
                "moderate",
                s,
                f"k218_{s}",
                "ok",
                mse=0.8,
                heldout_sha256=f"kh218_{s}",
                sample_size=218,
            )
            for s in (11, 12, 13, 14)
        }
        summary_k1h, label_k1h, _ = lgr_read.pair_cross_size_outcomes(
            k1h_218,
            k1h_109,
            lgr_read.CrossSizeSpec(
                generator="known1hop",
                regime="moderate",
                sample_size_a=218,
                sample_size_b=109,
                metric="mse",
            ),
        )
        self.assertEqual(label_k1h, "different_heldout_rows")
        self.assertAlmostEqual(summary_k1h.mean, -0.2, places=12)


class Group4VerdictsLeadsAndReplicationTests(unittest.TestCase):
    """Group 4: exploratory verdicts, lead rule, Holm one-sided .05, and sealed lead list."""

    def _make_cell_and_ctrl_outcomes(
        self,
        cell: str,
        ctrl: str,
        generators: tuple[str, ...],
        seeds: tuple[int, ...],
        *,
        noise_ratio: float = 1.03,
        ctrl_noise_ratio: float = 1.025,
        mod_share_delta: float = 0.08,
        strong_share_delta: float = 0.01,
        include_ctrl: bool = True,
        sample_size: int = 109,
    ) -> list[lgr_read.SeedOutcome]:
        out: list[lgr_read.SeedOutcome] = []
        for gen in generators:
            for reg in ("noise", "moderate", "strong"):
                for s in seeds:
                    fhash = f"f_{gen}_{reg}_{s}_b{sample_size}"
                    hhash = f"h_{gen}_{reg}_{s}_b{sample_size}"
                    if reg == "noise":
                        c_rat, k_rat = noise_ratio, ctrl_noise_ratio
                        c_sh, k_sh = None, None
                    elif reg == "moderate":
                        c_rat, k_rat = 0.80, 0.90
                        k_sh = 0.20
                        c_sh = k_sh + mod_share_delta
                    else:
                        c_rat, k_rat = 0.60, 0.62
                        k_sh = 0.50
                        c_sh = k_sh + strong_share_delta
                    out.append(
                        lgr_read.SeedOutcome(
                            cell, gen, reg, s, fhash, "ok", mse=c_rat, ratio=c_rat, share=c_sh,
                            heldout_sha256=hhash, sample_size=sample_size,
                        )
                    )
                    if include_ctrl:
                        out.append(
                            lgr_read.SeedOutcome(
                                ctrl, gen, reg, s, fhash, "ok", mse=k_rat, ratio=k_rat, share=k_sh,
                                heldout_sha256=hhash, sample_size=sample_size,
                            )
                        )
        return out

    def test_exploratory_verdict_1035_beside_102_n2_clause_and_seed_binding(self) -> None:
        # noise_ratio = 1.03: fails legacy N1 (<= 1.02) but passes exploratory X-N (<= 1.035 & N2 <= 0.01).
        gens = ("screened", "nonlin")
        outcomes = self._make_cell_and_ctrl_outcomes(
            "H*", "G00", gens, lgr_read.CONFIRM_SEEDS, noise_ratio=1.03, ctrl_noise_ratio=1.025
        )
        verdicts = lgr_read.evaluate_exploratory_verdicts(
            outcomes,
            cell_generators={"H*": gens},
            control_for_generator={"screened": "G00", "nonlin": "G00"},
            expected_seeds=lgr_read.CONFIRM_SEEDS,
        )
        v = verdicts["H*"]
        self.assertTrue(v.exploratory_supported)
        self.assertFalse(v.legacy_candidate)
        self.assertTrue(v.criterion_changed_post_result)
        self.assertFalse(v.confirmatory)
        self.assertEqual(v.exploratory_gates["X-M"], "pass")
        self.assertEqual(v.exploratory_gates["X-S"], "pass")
        self.assertEqual(v.exploratory_gates["X-N"], "pass")
        self.assertEqual(v.legacy_gates["N1"], "fail")
        self.assertEqual(v.legacy_gates["N2"], "pass")

        # Kills xn_102 mutant: ratio 1.015 <= 1.02 & <= 1.035, but diff 0.015 > 0.01 fails N2 and X-N!
        n2_fail_out = self._make_cell_and_ctrl_outcomes(
            "H*", "G00", ("screened",), lgr_read.CONFIRM_SEEDS, noise_ratio=1.015, ctrl_noise_ratio=1.000
        )
        v_n2 = lgr_read.evaluate_exploratory_verdicts(
            n2_fail_out,
            cell_generators={"H*": ("screened",)},
            control_for_generator={"screened": "G00"},
            expected_seeds=lgr_read.CONFIRM_SEEDS,
        )["H*"]
        self.assertEqual(v_n2.legacy_gates["N1"], "pass")
        self.assertEqual(v_n2.legacy_gates["N2"], "fail")
        self.assertEqual(v_n2.exploratory_gates["X-N"], "fail")
        self.assertFalse(v_n2.exploratory_supported)

        # test_gate_seed_set: replication accepts 21..30 and rejects 1 discovery seed substituted.
        rep_outcomes = self._make_cell_and_ctrl_outcomes(
            "H*", "G00", gens, lgr_read.REPLICATION_SEEDS
        )
        rep_verdicts = lgr_read.evaluate_exploratory_verdicts(
            rep_outcomes,
            cell_generators={"H*": gens},
            control_for_generator={"screened": "G00", "nonlin": "G00"},
            expected_seeds=lgr_read.REPLICATION_SEEDS,
        )
        self.assertTrue(rep_verdicts["H*"].exploratory_supported)

        bad_seeds = (11, *range(22, 31))
        bad_outcomes = self._make_cell_and_ctrl_outcomes("H*", "G00", gens, bad_seeds)
        with self.assertRaises(ValueError):
            lgr_read.evaluate_exploratory_verdicts(
                bad_outcomes,
                cell_generators={"H*": gens},
                control_for_generator={"screened": "G00", "nonlin": "G00"},
                expected_seeds=lgr_read.REPLICATION_SEEDS,
            )

    def test_lead_selection_a4_rev4_rules_and_all_disqualifiers(self) -> None:
        hstar_can = lgr.canonical_string(lgr_read.HSTAR_LEVELS)
        a11t_can = lgr.canonical_string(lgr_read.A11T_LEVELS)
        g00_can = lgr.canonical_string(lgr.V1)
        scr_ok = self._make_cell_and_ctrl_outcomes(
            hstar_can, g00_can, ("screened",), lgr_read.CONFIRM_SEEDS, noise_ratio=1.03, ctrl_noise_ratio=1.025
        )
        nl_fail_xn = self._make_cell_and_ctrl_outcomes(
            hstar_can, g00_can, ("nonlin",), lgr_read.CONFIRM_SEEDS, noise_ratio=1.05, ctrl_noise_ratio=1.02
        )
        a11t_ok = self._make_cell_and_ctrl_outcomes(
            a11t_can,
            g00_can,
            ("screened",),
            lgr_read.CONFIRM_SEEDS,
            noise_ratio=1.02,
            ctrl_noise_ratio=1.02,
            include_ctrl=False,
        )
        verdicts = lgr_read.evaluate_exploratory_verdicts(
            [*scr_ok, *nl_fail_xn, *a11t_ok],
            cell_generators={hstar_can: ("screened", "nonlin"), a11t_can: ("screened",)},
            control_for_generator={"screened": g00_can, "nonlin": g00_can},
        )
        # Filter down to representative frozen effects from build_a4_effect_list.
        all_effs = lgr_read.build_a4_effect_list(
            generators=("screened", "nonlin"), regimes=("moderate", "strong")
        )
        by_eid = {e.effect_id: e for e in all_effs}
        eff_ok = by_eid["PkgH:loo:G+N+B:screened:moderate"]
        eff_j_ok = by_eid["PkgJ:graph:A11.G=t_vs_c:screened:moderate"]
        eff_nl_xn = by_eid["PkgH:loo:G+N+B:nonlin:moderate"]
        eff_strong = by_eid["PkgH:loo:G+N+B:screened:strong"]
        eff_failed = by_eid["PkgH:loo:E:screened:moderate"]
        eff_missing = by_eid["PkgH:loo:R:screened:moderate"]
        eff_wrong_seeds = by_eid["PkgH:loo:N:screened:moderate"]
        eff_mismatch = by_eid["PkgH:loo:AB:screened:moderate"]

        helpful10 = lgr_read.summarize_paired_deltas([0.10, 0.11, 0.09, 0.12, 0.10, 0.11, 0.09, 0.10, 0.11, 0.10])
        helpful9 = lgr_read.summarize_paired_deltas([0.10, 0.11, 0.09, 0.12, 0.10, 0.11, 0.09, 0.10, 0.11])
        helpful3 = lgr_read.summarize_paired_deltas([1.0, 1.0, 1.0])

        effect_results = (
            lgr_read.EffectResult(eff_ok, helpful10, 0, lgr_read.CONFIRM_SEEDS, "ok", "matched_heldout_sha256"),
            # J contrast selected WITHOUT any unregistered extra primary-control gate!
            lgr_read.EffectResult(eff_j_ok, helpful10, 0, lgr_read.CONFIRM_SEEDS, "ok", "matched_heldout_sha256"),
            # Blocked: X-N fails on nonlin.
            lgr_read.EffectResult(eff_nl_xn, helpful10, 0, lgr_read.CONFIRM_SEEDS, "ok", "matched_heldout_sha256"),
            # Blocked: strong regime (only moderate selects effect leads).
            lgr_read.EffectResult(eff_strong, helpful10, 0, lgr_read.CONFIRM_SEEDS, "ok", "matched_heldout_sha256"),
            # Blocked: 1 failed fold on seeds 11-20 (Q9 no imputation).
            lgr_read.EffectResult(eff_failed, helpful9, 1, lgr_read.CONFIRM_SEEDS, "ok", "matched_heldout_sha256"),
            # Blocked: only 3 matching folds [1,1,1] (missing folds).
            lgr_read.EffectResult(eff_missing, helpful3, 0, (11, 12, 13), "ok", "matched_heldout_sha256"),
            # Blocked: wrong seed block (1..10 instead of 11..20).
            lgr_read.EffectResult(eff_wrong_seeds, helpful10, 0, tuple(range(1, 11)), "ok", "matched_heldout_sha256"),
            # Blocked: heldout_mismatch (A4 rev 4 4.8.3 pairing check).
            lgr_read.EffectResult(eff_mismatch, helpful10, 0, lgr_read.CONFIRM_SEEDS, "not_applicable", "heldout_mismatch"),
        )
        leads = lgr_read.select_discovery_leads(verdicts, effect_results=effect_results)
        lead_ids = {ld.lead_id for ld in leads}
        self.assertEqual(
            lead_ids,
            {
                f"cell:{a11t_can}",
                "PkgH:loo:G+N+B:screened:moderate",
                "PkgJ:graph:A11.G=t_vs_c:screened:moderate",
            },
        )

        # Wrong seed block on verdicts itself raises ValueError.
        rep_verdicts = lgr_read.evaluate_exploratory_verdicts(
            self._make_cell_and_ctrl_outcomes(
                a11t_can, g00_can, ("screened",), lgr_read.REPLICATION_SEEDS
            ),
            cell_generators={a11t_can: ("screened",)},
            control_for_generator={"screened": g00_can},
            expected_seeds=lgr_read.REPLICATION_SEEDS,
        )
        with self.assertRaises(ValueError):
            lgr_read.select_discovery_leads(rep_verdicts, effect_results=())

    def test_lead_identical_endpoints(self) -> None:
        # A4 4.8.3 required test: two endpoints with identical forecasts, each beating primary
        # control and passing X-N, give interval [0, 0] and tie=not_evaluable_all_tied -> NO lead!
        hstar_can = lgr.canonical_string(lgr_read.HSTAR_LEVELS)
        loo_e_can = lgr.canonical_string(lgr.make_levels(lgr_read.HSTAR_LEVELS, E=lgr.V1["E"]))
        a11t_can = lgr.canonical_string(lgr_read.A11T_LEVELS)
        a11c_can = lgr.canonical_string(lgr.make_levels(E="l6", R="lin", G="c"))
        g00_can = lgr.canonical_string(lgr.V1)
        seeds = lgr_read.CONFIRM_SEEDS

        # Both endpoints beat primary control and pass X-N (noise_ratio=1.01, mod_share_delta=+0.15).
        outcomes: list[lgr_read.SeedOutcome] = []
        for cell in (hstar_can, loo_e_can, a11t_can, a11c_can):
            for reg in ("noise", "moderate", "strong"):
                for s in seeds:
                    fhash = f"f_id_{reg}_{s}"
                    hhash = f"h_id_{reg}_{s}"
                    mse_v = 1.01 if reg == "noise" else 0.70
                    sh_v = None if reg == "noise" else 0.35
                    outcomes.append(
                        lgr_read.SeedOutcome(
                            cell, "screened", reg, s, fhash, "ok", mse=mse_v, ratio=mse_v,
                            share=sh_v, heldout_sha256=hhash,
                        )
                    )
        for reg in ("noise", "moderate", "strong"):
            for s in seeds:
                fhash = f"f_id_{reg}_{s}"
                hhash = f"h_id_{reg}_{s}"
                mse_v = 1.01 if reg == "noise" else 0.90
                sh_v = None if reg == "noise" else 0.20
                outcomes.append(
                    lgr_read.SeedOutcome(
                        g00_can, "screened", reg, s, fhash, "ok", mse=mse_v, ratio=mse_v,
                        share=sh_v, heldout_sha256=hhash,
                    )
                )

        verdicts = lgr_read.evaluate_exploratory_verdicts(
            outcomes,
            cell_generators={
                hstar_can: ("screened",),
                loo_e_can: ("screened",),
                a11t_can: ("screened",),
                a11c_can: ("screened",),
            },
            control_for_generator={"screened": g00_can},
        )
        all_effs = lgr_read.build_a4_effect_list(generators=("screened",), regimes=("moderate",))
        by_eid = {e.effect_id: e for e in all_effs}
        eff_h = by_eid["PkgH:loo:E:screened:moderate"]
        eff_j = by_eid["PkgJ:graph:A11.G=t_vs_c:screened:moderate"]

        identical_pred = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float64)
        y_vec = np.array([1.5, 2.5, 3.5, 4.5], dtype=np.float64)
        preds = {
            (cell, "screened", "moderate", s, 109): identical_pred.copy()
            for cell in (hstar_can, loo_e_can, a11t_can, a11c_can)
            for s in seeds
        }
        evals = lgr_read.evaluate_frozen_effects(
            (eff_h, eff_j),
            outcomes,
            y_test_by_fold={("screened", "moderate", s, 109): y_vec for s in seeds},
            pred_by_outcome=preds,
        )
        for ev in evals:
            self.assertEqual(ev.summary.status, "zero_se")
            self.assertEqual(ev.summary.ci_low, 0.0)
            self.assertEqual(ev.summary.ci_high, 0.0)
            self.assertEqual(ev.tie_status, "not_evaluable_all_tied")

        # Even if tie_status were forced 'ok', [0, 0] is NOT strictly above 0 (kills ci_ge mutant!).
        forced_ok_tie = tuple(
            lgr_read.EffectResult(ev.spec, ev.summary, 0, seeds, "ok", "matched_fold_sha256")
            for ev in evals
        )
        effect_leads_real = [
            ld for ld in lgr_read.select_discovery_leads(verdicts, effect_results=evals) if ld.kind == "effect"
        ]
        effect_leads_forced = [
            ld for ld in lgr_read.select_discovery_leads(verdicts, effect_results=forced_ok_tie) if ld.kind == "effect"
        ]
        self.assertEqual(effect_leads_real, [])
        self.assertEqual(effect_leads_forced, [])

    def test_holm_one_sided_05_running_max_zero_sd_and_sign_check(self) -> None:
        # Directly kills holm_nomax mutant: raw p=[.021, .022, .80] -> adjusted MUST be [.063, .063, .80]!
        adj = lgr_read.holm_adjust_pvalues((0.021, 0.022, 0.80))
        self.assertAlmostEqual(adj[0], 0.063, places=12)
        self.assertAlmostEqual(adj[1], 0.063, places=12)
        self.assertAlmostEqual(adj[2], 0.80, places=12)

        # End-to-end holm_one_sided_test with p1≈0.021, p2≈0.022, p3>0.5 -> p2 stays >0.05 via running max!
        l2_base = np.array([-1.0, -0.7, -0.4, -0.2, 0.0, 0.2, 0.4, 0.6, 0.9, 1.2], dtype=np.float64)
        l2_base = (l2_base - l2_base.mean()) / l2_base.std(ddof=1)
        t_021 = float(scipy_stats.t.isf(0.021, df=9))
        t_022 = float(scipy_stats.t.isf(0.022, df=9))
        p_021 = lgr_read.ReplicationInput("P1", lgr_read.REPLICATION_SEEDS, ((t_021 / math.sqrt(10.0)) + l2_base).tolist(), expected_sign=1)
        p_022 = lgr_read.ReplicationInput("P2", lgr_read.REPLICATION_SEEDS, ((t_022 / math.sqrt(10.0)) + l2_base).tolist(), expected_sign=1)
        p_neg = lgr_read.ReplicationInput("P3", lgr_read.REPLICATION_SEEDS, [-0.4] * 10, expected_sign=1)
        holm_mono = {r.lead_id: r for r in lgr_read.holm_one_sided_test((p_021, p_022, p_neg), alpha=0.05)}
        self.assertAlmostEqual(holm_mono["P1"].p_adjusted, 0.063, places=4)
        self.assertAlmostEqual(holm_mono["P2"].p_adjusted, 0.063, places=4)
        self.assertEqual(holm_mono["P2"].status, "not_replicated")

        # Kills sd_zero_p mutant: constant positive non-binary [0.1]*10 -> p_value == 0.0 -> replicated!
        c_pos = lgr_read.ReplicationInput("Z_POS", lgr_read.REPLICATION_SEEDS, [0.1] * 10, expected_sign=1)
        c_zero = lgr_read.ReplicationInput("Z_ZERO", lgr_read.REPLICATION_SEEDS, [0.0] * 10, expected_sign=1)
        holm_z = {r.lead_id: r for r in lgr_read.holm_one_sided_test((c_pos, c_zero), alpha=0.05)}
        self.assertEqual(holm_z["Z_POS"].p_value, 0.0)
        self.assertEqual(holm_z["Z_POS"].status, "replicated")
        self.assertEqual(holm_z["Z_ZERO"].p_value, 1.0)
        self.assertEqual(holm_z["Z_ZERO"].status, "not_replicated")

        # ReplicationInput rejects mismatched seeds/deltas length (cannot advertise 10 seeds with 2 deltas).
        with self.assertRaises(ValueError):
            lgr_read.ReplicationInput("BAD", lgr_read.REPLICATION_SEEDS, [1.0, 1.0], expected_sign=1)

    def test_sealed_lead_list_no_overwrite_outside_repo_and_tamper_refusal(self) -> None:
        hstar_can = lgr.canonical_string(lgr_read.HSTAR_LEVELS)
        loo_e_can = lgr.canonical_string(lgr.make_levels(lgr_read.HSTAR_LEVELS, E=lgr.V1["E"]))
        a11t_can = lgr.canonical_string(lgr_read.A11T_LEVELS)
        g00_can = lgr.canonical_string(lgr.V1)
        effects_sha = "b" * 64
        bundle_digests = {"PkgH": "a" * 64, "PkgJ": "c" * 64}

        leads = (
            lgr_read.LeadSpec(
                lead_id=f"cell:{a11t_can}",
                kind="cell",
                family="cell",
                cell=a11t_can,
                comparator="primary_control",
                generator="screened",
                regime="all",
                response="exploratory_gates",
                expected_sign=1,
                discovery_estimate=1.0,
                discovery_ci_low=None,
                discovery_ci_high=None,
            ),
            lgr_read.LeadSpec(
                lead_id="PkgH:loo:E:screened:moderate",
                kind="effect",
                family="loo",
                cell=hstar_can,
                comparator=loo_e_can,
                generator="screened",
                regime="moderate",
                response="held_out_mse",
                expected_sign=1,
                discovery_estimate=0.10,
                discovery_ci_low=0.06,
                discovery_ci_high=0.14,
            ),
            lgr_read.LeadSpec(
                lead_id="PkgJ:graph:A11.G=t_vs_c:screened:moderate",
                kind="effect",
                family="graph",
                cell=a11t_can,
                comparator=lgr.canonical_string(lgr.make_levels(E="l6", R="lin", G="c")),
                generator="screened",
                regime="moderate",
                response="held_out_mse",
                expected_sign=1,
                discovery_estimate=0.12,
                discovery_ci_low=0.08,
                discovery_ci_high=0.16,
            ),
        )

        # Kills outside_repo mutant: refusing to seal inside git worktree.
        with self.assertRaises(lgr_read.LeadListError):
            lgr_read.seal_lead_list(
                PROJECT / "_forbidden_lead_dir",
                leads,
                effects_sha256=effects_sha,
                discovery_bundle_digests=bundle_digests,
            )

        # Rejects non-reserved seed blocks (e.g. replication seeds 1..10).
        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            with self.assertRaises(lgr_read.LeadListError):
                lgr_read.seal_lead_list(
                    tdir / "bad_seeds",
                    leads,
                    effects_sha256=effects_sha,
                    discovery_bundle_digests=bundle_digests,
                    seed_blocks=(lgr_read.CONFIRM_SEEDS, tuple(range(1, 11))),
                )

            sealed_dir = tdir / "leads_sealed"
            sealed = lgr_read.seal_lead_list(
                sealed_dir,
                leads,
                effects_sha256=effects_sha,
                discovery_bundle_digests=bundle_digests,
            )
            self.assertEqual(len(sealed.lead_list_sha256), 64)
            self.assertTrue(sealed.content_path.is_file())

            # Refuses to overwrite an existing sealed lead list directory!
            with self.assertRaises(lgr_read.LeadListError):
                lgr_read.seal_lead_list(
                    sealed_dir,
                    leads[:1],
                    effects_sha256=effects_sha,
                    discovery_bundle_digests=bundle_digests,
                )

            # Separate cell leads (outside Holm!) from effect leads (Holm m=2, NOT m=3!),
            # reconstructed strictly from paired endpoint outcomes (no caller-supplied delta override!).
            # Engineer effect 1 p≈0.020 (< 0.05/2 = 0.025, > 0.05/3 = 0.0167!):
            # If cell lead inflated Holm to m=3, effect 1 would wrongly fail!
            l2_base = np.array([-1.0, -0.7, -0.4, -0.2, 0.0, 0.2, 0.4, 0.6, 0.9, 1.2], dtype=np.float64)
            l2_base = (l2_base - l2_base.mean()) / l2_base.std(ddof=1)
            t_020 = float(scipy_stats.t.isf(0.020, df=9))
            deltas_020 = ((t_020 / math.sqrt(10.0)) + l2_base).tolist()

            a11c_can = lgr.canonical_string(lgr.make_levels(E="l6", R="lin", G="c"))
            rep_eff_outcomes: list[lgr_read.SeedOutcome] = []
            for idx, s in enumerate(lgr_read.REPLICATION_SEEDS):
                fhash = f"f_rep_eff_{s}"
                hhash = f"h_rep_eff_{s}"
                rep_eff_outcomes.append(
                    lgr_read.SeedOutcome(
                        hstar_can, "screened", "moderate", s, fhash, "ok",
                        mse=1.0, heldout_sha256=hhash,
                    )
                )
                rep_eff_outcomes.append(
                    lgr_read.SeedOutcome(
                        loo_e_can, "screened", "moderate", s, fhash, "ok",
                        mse=1.0 + deltas_020[idx], heldout_sha256=hhash,
                    )
                )
                # Effect 2 has 1 failed fold (seed 25) -> stays in Holm m=2 with p=1.0!
                rep_eff_outcomes.append(
                    lgr_read.SeedOutcome(
                        a11t_can,
                        "screened",
                        "moderate",
                        s,
                        fhash,
                        "failed_fit" if s == 25 else "ok",
                        mse=None if s == 25 else 0.70,
                        heldout_sha256=hhash,
                    )
                )
                rep_eff_outcomes.append(
                    lgr_read.SeedOutcome(
                        a11c_can, "screened", "moderate", s, fhash, "ok",
                        mse=0.95, heldout_sha256=hhash,
                    )
                )
            cell_rep_out = self._make_cell_and_ctrl_outcomes(
                a11t_can, g00_can, ("screened",), lgr_read.REPLICATION_SEEDS
            )
            rep_from_out = lgr_read.evaluate_replication(
                sealed_dir,
                expected_sha256=sealed.lead_list_sha256,
                evidence=lgr_read.ReplicationEvidence(
                    effect_outcomes=rep_eff_outcomes,
                    cell_outcomes=cell_rep_out,
                    control_for_generator={"screened": g00_can},
                ),
            )
            by_out_id = {r.lead_id: r for r in rep_from_out.effect_results}
            self.assertEqual(rep_from_out.n_effect_leads, 2)
            self.assertEqual(rep_from_out.n_effects_replicated, 1)
            self.assertEqual(rep_from_out.n_effects_not_replicated, 1)
            self.assertEqual(by_out_id["PkgH:loo:E:screened:moderate"].status, "replicated")
            self.assertEqual(by_out_id["PkgH:loo:E:screened:moderate"].k, 10)
            self.assertEqual(by_out_id["PkgJ:graph:A11.G=t_vs_c:screened:moderate"].status, "not_replicated")
            self.assertEqual(by_out_id["PkgJ:graph:A11.G=t_vs_c:screened:moderate"].k, 9)
            self.assertEqual(by_out_id["PkgJ:graph:A11.G=t_vs_c:screened:moderate"].p_value, 1.0)
            self.assertEqual(rep_from_out.n_cell_leads, 1)
            self.assertEqual(rep_from_out.n_cells_replicated, 1)
            self.assertEqual(rep_from_out.cell_results[0].status, "gates_replicated")

            # Sol HIGH 8 / Opus M5: absent OR mismatched heldout_sha256 on same-size replication
            # marks the affected lead heldout_mismatch with p=1.0 without aborting Holm.
            absent_hh_out = [
                lgr_read.SeedOutcome(
                    o.cell, o.generator, o.regime, o.seed, o.fold_sha256, o.status,
                    mse=o.mse, heldout_sha256=None if o.seed == 21 else o.heldout_sha256,
                )
                for o in rep_eff_outcomes
            ]
            rep_absent = lgr_read.evaluate_replication(
                sealed_dir,
                expected_sha256=sealed.lead_list_sha256,
                evidence=lgr_read.ReplicationEvidence(effect_outcomes=absent_hh_out),
            )
            self.assertEqual(rep_absent.n_effect_leads, 2)
            self.assertEqual(rep_absent.n_effects_replicated, 0)
            self.assertTrue(all(r.status == "heldout_mismatch" and r.p_value == 1.0 for r in rep_absent.effect_results))

            mismatch_hh_out = [
                lgr_read.SeedOutcome(
                    o.cell, o.generator, o.regime, o.seed, o.fold_sha256, o.status,
                    mse=o.mse,
                    heldout_sha256="mismatch" if (o.seed == 21 and o.cell == hstar_can) else o.heldout_sha256,
                )
                for o in rep_eff_outcomes
            ]
            rep_mismatch = lgr_read.evaluate_replication(
                sealed_dir,
                expected_sha256=sealed.lead_list_sha256,
                evidence=lgr_read.ReplicationEvidence(effect_outcomes=mismatch_hh_out),
            )
            by_mm_id = {r.lead_id: r for r in rep_mismatch.effect_results}
            self.assertEqual(by_mm_id["PkgH:loo:E:screened:moderate"].status, "heldout_mismatch")
            self.assertEqual(by_mm_id["PkgH:loo:E:screened:moderate"].p_value, 1.0)
            self.assertEqual(by_mm_id["PkgJ:graph:A11.G=t_vs_c:screened:moderate"].status, "not_replicated")

            # Committed effects_sha256 and discovery_bundle_digests mismatches are refused on load.
            with self.assertRaises(lgr_read.LeadListError):
                lgr_read.load_and_verify_lead_list(
                    sealed_dir,
                    expected_sha256=sealed.lead_list_sha256,
                    expected_effects_sha256="9" * 64,
                )
            with self.assertRaises(lgr_read.LeadListError):
                lgr_read.load_and_verify_lead_list(
                    sealed_dir,
                    expected_sha256=sealed.lead_list_sha256,
                    expected_discovery_bundle_digests={"PkgH": "9" * 64},
                )

            # Kills n_leads mutant: editing manifest n_leads while leaving content intact is refused!
            manifest = json.loads(sealed.manifest_path.read_text(encoding="utf-8"))
            manifest["n_leads"] = 99
            sealed.manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
            with self.assertRaises(lgr_read.LeadListError):
                lgr_read.load_and_verify_lead_list(
                    sealed_dir, expected_sha256=sealed.lead_list_sha256
                )

            # Restore manifest and tamper content file -> refused!
            manifest["n_leads"] = 3
            sealed.manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
            tampered = sealed.content_path.read_text(encoding="utf-8").replace("0.1", "0.9", 1)
            sealed.content_path.write_text(tampered, encoding="utf-8")
            with self.assertRaises(lgr_read.LeadListError):
                lgr_read.load_and_verify_lead_list(
                    sealed_dir, expected_sha256=sealed.lead_list_sha256
                )

    def test_effect_sign(self) -> None:
        # A4 rev 3 4.8.1 required test: A beats B by known delta > 0 -> +delta and lead; swapped -> -delta, no lead.
        effects = lgr_read.build_a4_effect_list(generators=("screened",), regimes=("moderate",))
        eff = next(e for e in effects if e.effect_id == "PkgJ:graph:A11.G=t_vs_c:screened:moderate")
        self.assertEqual(eff.weight_a, -1.0)
        self.assertEqual(eff.weight_b, 1.0)

        swapped = lgr_read.EffectSpec(
            effect_id="PkgJ:graph:swapped_c_vs_t:screened:moderate",
            package=eff.package,
            family=eff.family,
            cell_a_name=eff.cell_b_name,
            cell_a_canonical=eff.cell_b_canonical,
            cell_a_sample_size=eff.cell_b_sample_size,
            cell_b_name=eff.cell_a_name,
            cell_b_canonical=eff.cell_a_canonical,
            cell_b_sample_size=eff.cell_a_sample_size,
            generator=eff.generator,
            regime=eff.regime,
            weight_a=-1.0,
            weight_b=1.0,
            direction=eff.direction,
            response=eff.response,
            pairing=eff.pairing,
            analysis_stage=eff.analysis_stage,
        )
        g00_can = lgr.canonical_string(lgr.V1)
        seeds = lgr_read.CONFIRM_SEEDS
        delta = 0.25
        outcomes: list[lgr_read.SeedOutcome] = []
        preds: dict[tuple[str, str, str, int, int], np.ndarray] = {}
        y_vec = np.zeros(4, dtype=np.float64)
        for idx, s in enumerate(seeds):
            mse_b = 1.00 + 0.01 * idx
            mse_a = mse_b - delta
            for reg in ("noise", "moderate", "strong"):
                fh = f"fsign_{reg}_{s}"
                hh = f"hsign_{reg}_{s}"
                if reg == "moderate":
                    outcomes.append(lgr_read.SeedOutcome(eff.cell_a_canonical, "screened", reg, s, fh, "ok", mse=mse_a, ratio=mse_a, share=0.40, heldout_sha256=hh))
                    outcomes.append(lgr_read.SeedOutcome(eff.cell_b_canonical, "screened", reg, s, fh, "ok", mse=mse_b, ratio=mse_b, share=0.20, heldout_sha256=hh))
                    outcomes.append(lgr_read.SeedOutcome(g00_can, "screened", reg, s, fh, "ok", mse=1.10, ratio=1.10, share=0.10, heldout_sha256=hh))
                else:
                    outcomes.append(lgr_read.SeedOutcome(eff.cell_a_canonical, "screened", reg, s, fh, "ok", mse=1.01, ratio=1.01, share=None if reg == "noise" else 0.50, heldout_sha256=hh))
                    outcomes.append(lgr_read.SeedOutcome(eff.cell_b_canonical, "screened", reg, s, fh, "ok", mse=1.01, ratio=1.01, share=None if reg == "noise" else 0.50, heldout_sha256=hh))
                    outcomes.append(lgr_read.SeedOutcome(g00_can, "screened", reg, s, fh, "ok", mse=1.01, ratio=1.01, share=None if reg == "noise" else 0.50, heldout_sha256=hh))
            preds[(eff.cell_a_canonical, "screened", "moderate", s, 109)] = np.full(4, math.sqrt(mse_a))
            preds[(eff.cell_b_canonical, "screened", "moderate", s, 109)] = np.full(4, math.sqrt(mse_b))

        verdicts = lgr_read.evaluate_exploratory_verdicts(
            outcomes,
            cell_generators={eff.cell_a_canonical: ("screened",), eff.cell_b_canonical: ("screened",)},
            control_for_generator={"screened": g00_can},
        )
        evals = {
            r.spec.effect_id: r
            for r in lgr_read.evaluate_frozen_effects(
                (eff, swapped),
                outcomes,
                y_test_by_fold={("screened", "moderate", s, 109): y_vec for s in seeds},
                pred_by_outcome=preds,
            )
        }
        self.assertAlmostEqual(evals[eff.effect_id].summary.mean, +delta, places=12)
        self.assertAlmostEqual(evals[swapped.effect_id].summary.mean, -delta, places=12)

        # Unregistered swapped spec is rejected against default frozen registry!
        with self.assertRaises(lgr_read.LeadListError):
            lgr_read.select_discovery_leads(verdicts, effect_results=tuple(evals.values()))

        # When both are explicitly registered, +delta becomes a lead and swapped -delta does not!
        effect_leads = [
            ld.lead_id
            for ld in lgr_read.select_discovery_leads(
                verdicts, effect_results=tuple(evals.values()), frozen_effects=(eff, swapped)
            )
            if ld.kind == "effect"
        ]
        self.assertEqual(effect_leads, [eff.effect_id])

    def test_effect_isolation(self) -> None:
        # A4 rev 4 4.8.2 required test:
        # (1) Only decoder helps (shrink effect = 0): decoder gives a lead, shrink gives NO lead.
        # (2) Only attention helps (EA effect = 0): attn gives a lead, ea gives NO lead.
        # (3) k2 and rk2 (averaged over 3 draws within seed) tie and both beat c:
        #     graph (k2_vs_c, rk2_vs_c) gives leads and topk (k2_vs_rk2) gives NO lead!
        effects = lgr_read.build_a4_effect_list(generators=("screened",), regimes=("moderate",))
        by_eid = {e.effect_id: e for e in effects}
        dec_eff = by_eid["PkgH:decoder:H*.R=mlp.S=s0_vs_H*:screened:moderate"]
        shr_eff = by_eid["PkgH:shrink:H24.w10_vs_H*.R=mlp.S=s0:screened:moderate"]
        attn_eff = by_eid["PkgJ:attn:A11.G=t.x.a1.gat.e0_vs_base:screened:moderate"]
        ea_eff = by_eid["PkgJ:ea:A11.G=t.x.a1.gat.e1_vs_e0:screened:moderate"]
        k2_vs_c = by_eid["PkgJ:graph:A11.G=k2_vs_c:screened:moderate"]
        rk2_vs_c = by_eid["PkgJ:graph:A11.G=rk2_vs_c:screened:moderate"]
        k2_vs_rk2 = by_eid["PkgJ:topk:A11.k2_vs_rk2:screened:moderate"]

        g00_can = lgr.canonical_string(lgr.V1)
        seeds = lgr_read.CONFIRM_SEEDS
        cells_mse = {
            dec_eff.cell_b_canonical: 1.00,  # H*
            dec_eff.cell_a_canonical: 0.70,  # H*.R=mlp.S=s0 (decoder helps!)
            shr_eff.cell_a_canonical: 0.70,  # H24.w10 (same MSE as s0 -> shrink = 0!)
            attn_eff.cell_b_canonical: 1.00,  # A11.G=t.pr.a0.gat.e0
            attn_eff.cell_a_canonical: 0.70,  # A11.G=t.x.a1.gat.e0 (attn helps!)
            ea_eff.cell_a_canonical: 0.70,  # A11.G=t.x.a1.gat.e1 (same MSE as e0 -> ea = 0!)
            k2_vs_c.cell_b_canonical: 1.00,  # A11.G=c
            k2_vs_c.cell_a_canonical: 0.75,  # A11.G=k2 (beats c by +0.25)
        }
        rk2_can = k2_vs_rk2.cell_b_canonical
        outcomes: list[lgr_read.SeedOutcome] = []
        preds: dict[tuple[str, str, str, int, int], np.ndarray] = {}
        y_vec = np.zeros(4, dtype=np.float64)
        for s in seeds:
            for reg in ("noise", "moderate", "strong"):
                fh = f"fiso_{reg}_{s}"
                hh = f"hiso_{reg}_{s}"
                outcomes.append(
                    lgr_read.SeedOutcome(
                        g00_can, "screened", reg, s, fh, "ok", mse=1.01, ratio=1.01,
                        share=None if reg == "noise" else 0.10, heldout_sha256=hh,
                    )
                )
                for cell_can, mod_mse in cells_mse.items():
                    mv = mod_mse if reg == "moderate" else 1.01
                    sh = None if reg == "noise" else 0.40
                    outcomes.append(
                        lgr_read.SeedOutcome(
                            cell_can, "screened", reg, s, fh, "ok", mse=mv, ratio=mv,
                            share=sh, heldout_sha256=hh,
                        )
                    )
                    if reg == "moderate":
                        preds[(cell_can, "screened", "moderate", s, 109)] = np.full(4, math.sqrt(mod_mse))
                # rk2: 3 draws within each seed whose mean is exactly 0.75 (ties k2, beats c by +0.25)!
                if reg == "moderate":
                    for draw_i, d_mse in enumerate((0.625, 0.75, 0.875)):
                        outcomes.append(
                            lgr_read.SeedOutcome(
                                rk2_can, "screened", reg, s, fh, "ok", mse=d_mse, ratio=d_mse,
                                share=0.40, heldout_sha256=hh, draw=draw_i,
                            )
                        )
                    preds[(rk2_can, "screened", "moderate", s, 109)] = np.full(4, math.sqrt(0.75))
                else:
                    outcomes.append(
                        lgr_read.SeedOutcome(
                            rk2_can, "screened", reg, s, fh, "ok", mse=1.01, ratio=1.01,
                            share=None if reg == "noise" else 0.40, heldout_sha256=hh,
                        )
                    )

        verdict_cells = {**dict.fromkeys(cells_mse, ("screened",)), rk2_can: ("screened",)}
        # Pass within-seed averaged outcomes to exploratory verdicts.
        avg_outcomes = lgr_read.average_draw_outcomes(outcomes)
        verdicts = lgr_read.evaluate_exploratory_verdicts(
            avg_outcomes,
            cell_generators=verdict_cells,
            control_for_generator={"screened": g00_can},
        )
        evals = lgr_read.evaluate_frozen_effects(
            (dec_eff, shr_eff, attn_eff, ea_eff, k2_vs_c, rk2_vs_c, k2_vs_rk2),
            outcomes,
            y_test_by_fold={("screened", "moderate", s, 109): y_vec for s in seeds},
            pred_by_outcome=preds,
        )
        effect_leads = {
            ld.lead_id
            for ld in lgr_read.select_discovery_leads(verdicts, effect_results=evals)
            if ld.kind == "effect"
        }
        self.assertIn(dec_eff.effect_id, effect_leads)
        self.assertNotIn(shr_eff.effect_id, effect_leads)
        self.assertIn(attn_eff.effect_id, effect_leads)
        self.assertNotIn(ea_eff.effect_id, effect_leads)
        self.assertIn(k2_vs_c.effect_id, effect_leads)
        self.assertIn(rk2_vs_c.effect_id, effect_leads)
        self.assertNotIn(k2_vs_rk2.effect_id, effect_leads)

    def test_topk_missing_draw_and_per_draw_ties(self) -> None:
        # Sol HIGH (:1217): with k2 MSE=1 and rk2 draw losses [0, 0, 9] (mean 3 -> delta=+2),
        # dropping one 0-loss draw MUST mark the seed failed_fit (never average 2 draws to 4.5!)
        # and block lead selection. Also verify per-draw tie readings before draw aggregation
        # and swapped draw payload audit rejection.
        effects = lgr_read.build_a4_effect_list(generators=("screened",), regimes=("moderate",))
        k2_vs_rk2 = next(
            e for e in effects if e.effect_id == "PkgJ:topk:A11.k2_vs_rk2:screened:moderate"
        )
        g00_can = lgr.canonical_string(lgr.V1)
        seeds = lgr_read.CONFIRM_SEEDS
        verdict_outcomes = self._make_cell_and_ctrl_outcomes(
            k2_vs_rk2.cell_a_canonical, g00_can, ("screened",), seeds, noise_ratio=1.01, ctrl_noise_ratio=1.01
        )
        verdicts = lgr_read.evaluate_exploratory_verdicts(
            verdict_outcomes,
            cell_generators={k2_vs_rk2.cell_a_canonical: ("screened",)},
            control_for_generator={"screened": g00_can},
        )
        y_vec = np.zeros(4, dtype=np.float64)
        outcomes: list[lgr_read.SeedOutcome] = []
        preds: dict[tuple[str, str, str, int, int], np.ndarray] = {}
        preds_draw: dict[tuple[str, str, str, int, int, int], np.ndarray] = {}
        for s in seeds:
            fh = f"f_tk_{s}"
            hh = f"h_tk_{s}"
            outcomes.append(
                lgr_read.SeedOutcome(
                    k2_vs_rk2.cell_a_canonical, "screened", "moderate", s, fh, "ok",
                    mse=1.0, heldout_sha256=hh,
                )
            )
            preds[(k2_vs_rk2.cell_a_canonical, "screened", "moderate", s, 109)] = np.ones(4)
            # 3 draws with losses [0, 0, 9]; draw 0 ties k2 on 2 rows, draw 1 on 0 rows, draw 2 on 0 rows.
            for d_i, (d_mse, d_pred) in enumerate(
                (
                    (0.0, np.array([1.0, 1.0, 0.0, 0.0])),
                    (0.0, np.zeros(4)),
                    (9.0, np.full(4, 3.0)),
                )
            ):
                outcomes.append(
                    lgr_read.SeedOutcome(
                        k2_vs_rk2.cell_b_canonical, "screened", "moderate", s, fh, "ok",
                        mse=d_mse, heldout_sha256=hh, draw=d_i,
                    )
                )
                preds_draw[(k2_vs_rk2.cell_b_canonical, "screened", "moderate", s, 109, d_i)] = d_pred

        y_map = {("screened", "moderate", s, 109): y_vec for s in seeds}
        res_full = lgr_read.evaluate_frozen_effects(
            (k2_vs_rk2,), outcomes, y_test_by_fold=y_map, pred_by_outcome=preds, pred_by_draw=preds_draw
        )[0]
        self.assertAlmostEqual(res_full.summary.mean, 2.0, places=12)
        self.assertEqual(res_full.n_failed_seeds, 0)
        self.assertEqual(res_full.tie_status, "ok")
        self.assertEqual(len(res_full.tie_readings), 10)
        # Per-draw tie aggregation: draw 0 had 2 tied rows, draws 1 & 2 had 0 -> total 2 tied per seed!
        self.assertTrue(all(t.n_tied == 2 for t in res_full.tie_readings))
        leads_ok = [
            ld.lead_id
            for ld in lgr_read.select_discovery_leads(verdicts, effect_results=(res_full,))
            if ld.kind == "effect"
        ]
        self.assertEqual(leads_ok, [k2_vs_rk2.effect_id])

        # Swapped draw payload (replacing draw 0's forecast with draw 1's) fails audit!
        swapped_draws = dict(preds_draw)
        swapped_draws[(k2_vs_rk2.cell_b_canonical, "screened", "moderate", 11, 109, 0)] = np.zeros(4)
        with self.assertRaises(ValueError):
            lgr_read.audit_effect_result(
                res_full,
                outcomes,
                forecasts=lgr_read.EffectForecasts(y_map, preds, swapped_draws),
            )

        # Dropping draw 0 on seed 15 leaves only [0, 9] (2/3 draws) -> seed 15 marked failed_fit -> NO lead!
        missing_draw_out = [
            o for o in outcomes if not (o.cell == k2_vs_rk2.cell_b_canonical and o.seed == 15 and o.draw == 0)
        ]
        res_missing = lgr_read.evaluate_frozen_effects(
            (k2_vs_rk2,), missing_draw_out, y_test_by_fold=y_map, pred_by_outcome=preds, pred_by_draw=preds_draw
        )[0]
        self.assertEqual(res_missing.n_failed_seeds, 1)
        self.assertEqual(res_missing.summary.k, 9)
        leads_missing = [
            ld.lead_id
            for ld in lgr_read.select_discovery_leads(verdicts, effect_results=(res_missing,))
            if ld.kind == "effect"
        ]
        self.assertEqual(leads_missing, [])

    def test_lead_reference_side(self) -> None:
        # A4 rev 4 4.8.3 + Sol HIGH (:2692): substituting primary control for B changes the effect's
        # interval and A-vs-B tie readings and fails audit BOTH when restoring the original spec AND
        # when retaining the substituted spec (because audit binds effect_id to frozen effects.json!).
        effects = lgr_read.build_a4_effect_list(generators=("screened",), regimes=("moderate",))
        eff = next(e for e in effects if e.effect_id == "PkgJ:graph:A11.G=t_vs_c:screened:moderate")
        g00_can = lgr.canonical_string(lgr.V1)
        self.assertNotEqual(eff.cell_b_canonical, g00_can)

        seeds = lgr_read.CONFIRM_SEEDS
        outcomes: list[lgr_read.SeedOutcome] = []
        preds: dict[tuple[str, str, str, int, int], np.ndarray] = {}
        y_vec = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float64)
        for s in seeds:
            fh = f"fref_{s}"
            hh = f"href_{s}"
            outcomes.append(lgr_read.SeedOutcome(eff.cell_a_canonical, "screened", "moderate", s, fh, "ok", mse=0.25, heldout_sha256=hh))
            outcomes.append(lgr_read.SeedOutcome(eff.cell_b_canonical, "screened", "moderate", s, fh, "ok", mse=1.00, heldout_sha256=hh))
            outcomes.append(lgr_read.SeedOutcome(g00_can, "screened", "moderate", s, fh, "ok", mse=2.25, heldout_sha256=hh))
            preds[(eff.cell_a_canonical, "screened", "moderate", s, 109)] = y_vec + np.array([0.5, -0.5, 0.5, -0.5])
            preds[(eff.cell_b_canonical, "screened", "moderate", s, 109)] = y_vec + np.array([0.5, -0.5, 1.32287566, -1.32287566])
            preds[(g00_can, "screened", "moderate", s, 109)] = y_vec + np.array([1.5, -1.5, 1.5, -1.5])

        y_map = {("screened", "moderate", s, 109): y_vec for s in seeds}
        fcasts = lgr_read.EffectForecasts(y_map, preds)
        real_res = lgr_read.evaluate_frozen_effects(
            (eff,), outcomes, y_test_by_fold=y_map, pred_by_outcome=preds
        )[0]
        self.assertAlmostEqual(real_res.summary.mean, 0.75, places=12)
        self.assertEqual(len(real_res.tie_readings), 10)
        self.assertTrue(all(t.n_tied == 2 for t in real_res.tie_readings))
        lgr_read.audit_effect_result(real_res, outcomes, forecasts=fcasts)

        # Tampering with the spec (substituting G00 for B) while keeping effect_id FAILS audit even
        # when ctrl_res retains its substituted spoof_spec!
        spoof_spec = lgr_read.EffectSpec(
            effect_id=eff.effect_id,
            package=eff.package,
            family=eff.family,
            cell_a_name=eff.cell_a_name,
            cell_a_canonical=eff.cell_a_canonical,
            cell_a_sample_size=eff.cell_a_sample_size,
            cell_b_name="G00",
            cell_b_canonical=g00_can,
            cell_b_sample_size=109,
            generator=eff.generator,
            regime=eff.regime,
        )
        ctrl_res = lgr_read.evaluate_frozen_effects(
            (spoof_spec,), outcomes, y_test_by_fold=y_map, pred_by_outcome=preds
        )[0]
        self.assertAlmostEqual(ctrl_res.summary.mean, 2.00, places=12)
        self.assertTrue(all(t.n_tied == 0 for t in ctrl_res.tie_readings))
        with self.assertRaises(ValueError):
            lgr_read.audit_effect_result(ctrl_res, outcomes, forecasts=fcasts)

        # Tampering with only the computed result while restoring original spec also FAILS audit!
        tampered_res = lgr_read.EffectResult(
            spec=eff,
            summary=ctrl_res.summary,
            n_failed_seeds=ctrl_res.n_failed_seeds,
            seeds_observed=ctrl_res.seeds_observed,
            tie_status=ctrl_res.tie_status,
            pairing_label=ctrl_res.pairing_label,
            tie_readings=ctrl_res.tie_readings,
        )
        with self.assertRaises(ValueError):
            lgr_read.audit_effect_result(tampered_res, outcomes, forecasts=fcasts)

        # verify_lead_list_against_frozen_effects rejects unlisted or endpoint-tampered effect leads!
        all_frozen = lgr_read.build_a4_effect_list()
        eff_sha = lgr_read.effects_sha256(all_frozen)
        with tempfile.TemporaryDirectory() as tmp:
            bad_lead = lgr_read.LeadSpec(
                lead_id=eff.effect_id,
                kind="effect",
                family=eff.family,
                cell=eff.cell_a_canonical,
                comparator=g00_can,  # Tampered comparator != frozen eff.cell_b_canonical!
                generator=eff.generator,
                regime=eff.regime,
                response=eff.response,
                expected_sign=1,
                discovery_estimate=2.0,
                discovery_ci_low=1.5,
                discovery_ci_high=2.5,
                fit_key_support=lgr_read.effect_fit_key_support(
                    eff.cell_a_canonical, g00_can, eff.generator, eff.regime
                ),
            )
            s_bad = lgr_read.seal_lead_list(
                Path(tmp) / "bad_eff_lead",
                (bad_lead,),
                effects_sha256=eff_sha,
                discovery_bundle_digests={"PkgH": "a" * 64, "PkgJ": "c" * 64},
            )
            with self.assertRaises(lgr_read.LeadListError):
                lgr_read.verify_lead_list_against_frozen_effects(s_bad)

    def test_lead_unequal_heldout(self) -> None:
        # A4 rev 4 4.8.3 + Sol HIGH (:2001, :2599):
        # (1) known1hop size effect needs X-N at its EXACT sample size (B=218; never borrows B=109!),
        #     10/10 folds, and gets no tie reading.
        # (2) twohop effect with absent OR mismatched heldout_sha256 (or forged different_heldout_rows)
        #     gets heldout_mismatch and is NOT a lead!
        effects = lgr_read.build_a4_effect_list(
            generators=("known1hop", "twohop"), regimes=("moderate",)
        )
        by_eid = {e.effect_id: e for e in effects}
        k1h_size = by_eid["PkgJ:size:H*@b218_vs_b109:known1hop:moderate"]
        two_eff = by_eid["PkgJ:graph:A11.G=t_vs_c:twohop:moderate"]
        self.assertEqual(k1h_size.pairing, "different_heldout_rows")
        self.assertEqual(two_eff.pairing, "matched_heldout_sha256")

        hstar_can = lgr.canonical_string(lgr_read.HSTAR_LEVELS)
        hstar_218 = lgr.canonical_string(lgr_read.HSTAR_LEVELS, sample_size=218)
        a00_can = lgr.canonical_string(lgr.make_levels(G="m"))
        a00_218 = lgr.canonical_string(lgr.make_levels(G="m"), sample_size=218)
        seeds = lgr_read.CONFIRM_SEEDS

        # B=109 passes X-N throughout!
        v_109_outcomes = [
            *self._make_cell_and_ctrl_outcomes(hstar_can, a00_can, ("known1hop",), seeds, noise_ratio=1.01, ctrl_noise_ratio=1.01, sample_size=109),
            *self._make_cell_and_ctrl_outcomes(two_eff.cell_a_canonical, a00_can, ("twohop",), seeds, noise_ratio=1.01, ctrl_noise_ratio=1.01, sample_size=109),
        ]
        verdicts_only_109 = lgr_read.evaluate_exploratory_verdicts(
            v_109_outcomes,
            cell_generators={hstar_can: ("known1hop",), two_eff.cell_a_canonical: ("twohop",)},
            control_for_generator={"known1hop": a00_can, "twohop": a00_can},
        )
        # B=218 FAILING X-N verdict (noise_ratio=1.08 > 1.035) alongside passing B=109:
        v_218_fail = self._make_cell_and_ctrl_outcomes(
            hstar_218, a00_218, ("known1hop",), seeds, noise_ratio=1.08, ctrl_noise_ratio=1.01, sample_size=218
        )
        verdicts_218_fail = {
            **verdicts_only_109,
            **lgr_read.evaluate_exploratory_verdicts(
                v_218_fail,
                cell_generators={hstar_218: ("known1hop",)},
                control_for_generator={"known1hop": a00_218},
            ),
        }
        # B=218 PASSING X-N verdict alongside passing B=109:
        v_218_pass = self._make_cell_and_ctrl_outcomes(
            hstar_218, a00_218, ("known1hop",), seeds, noise_ratio=1.01, ctrl_noise_ratio=1.01, sample_size=218
        )
        verdicts_218_pass = {
            **verdicts_only_109,
            **lgr_read.evaluate_exploratory_verdicts(
                v_218_pass,
                cell_generators={hstar_218: ("known1hop",)},
                control_for_generator={"known1hop": a00_218},
            ),
        }

        same_pred = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float64)
        y_vec = np.array([1.5, 2.5, 3.5, 4.5], dtype=np.float64)
        outcomes: list[lgr_read.SeedOutcome] = []
        preds: dict[tuple[str, str, str, int, int], np.ndarray] = {}
        y_by_fold: dict[tuple[str, str, int, int], np.ndarray] = {}
        for s in seeds:
            outcomes.append(
                lgr_read.SeedOutcome(
                    k1h_size.cell_a_canonical, "known1hop", "moderate", s, f"k218_{s}", "ok",
                    mse=0.70, heldout_sha256=f"kh_a_{s}", sample_size=218,
                )
            )
            outcomes.append(
                lgr_read.SeedOutcome(
                    k1h_size.cell_b_canonical, "known1hop", "moderate", s, f"k109_{s}", "ok",
                    mse=0.90, heldout_sha256=f"kh_b_{s}", sample_size=109,
                )
            )
            preds[(k1h_size.cell_a_canonical, "known1hop", "moderate", s, 218)] = same_pred.copy()
            preds[(k1h_size.cell_b_canonical, "known1hop", "moderate", s, 109)] = same_pred.copy()
            y_by_fold[("known1hop", "moderate", s, 218)] = y_vec
            y_by_fold[("known1hop", "moderate", s, 109)] = y_vec

            # twohop effect with heldout_sha256 mismatch -> heldout_mismatch, NOT a lead!
            outcomes.append(
                lgr_read.SeedOutcome(
                    two_eff.cell_a_canonical, "twohop", "moderate", s, f"tw_{s}", "ok",
                    mse=0.60, heldout_sha256=f"tw_h_a_{s}", sample_size=109,
                )
            )
            outcomes.append(
                lgr_read.SeedOutcome(
                    two_eff.cell_b_canonical, "twohop", "moderate", s, f"tw_{s}", "ok",
                    mse=0.95, heldout_sha256=f"tw_h_b_{s}", sample_size=109,
                )
            )
            preds[(two_eff.cell_a_canonical, "twohop", "moderate", s, 109)] = y_vec + 0.77
            preds[(two_eff.cell_b_canonical, "twohop", "moderate", s, 109)] = y_vec + 0.97
            y_by_fold[("twohop", "moderate", s, 109)] = y_vec

        evals = {
            r.spec.effect_id: r
            for r in lgr_read.evaluate_frozen_effects(
                (k1h_size, two_eff),
                outcomes,
                y_test_by_fold=y_by_fold,
                pred_by_outcome=preds,
            )
        }
        self.assertEqual(evals[k1h_size.effect_id].pairing_label, "different_heldout_rows")
        self.assertEqual(evals[k1h_size.effect_id].tie_status, "not_applicable_different_heldout")
        self.assertEqual(evals[k1h_size.effect_id].tie_readings, ())
        self.assertEqual(evals[two_eff.effect_id].pairing_label, "heldout_mismatch")
        self.assertEqual(evals[two_eff.effect_id].summary.status, "heldout_mismatch")
        self.assertEqual(evals[two_eff.effect_id].tie_readings, ())

        # Missing B=218 verdict (only B=109 passes) -> NO size lead!
        leads_no_218 = [
            ld.lead_id
            for ld in lgr_read.select_discovery_leads(verdicts_only_109, effect_results=tuple(evals.values()))
            if ld.kind == "effect"
        ]
        self.assertEqual(leads_no_218, [])

        # Failing B=218 X-N verdict (while B=109 passes) -> NO size lead!
        leads_fail_218 = [
            ld.lead_id
            for ld in lgr_read.select_discovery_leads(verdicts_218_fail, effect_results=tuple(evals.values()))
            if ld.kind == "effect"
        ]
        self.assertEqual(leads_fail_218, [])

        # Passing B=218 X-N verdict -> known1hop size becomes a lead; twohop mismatch stays blocked!
        leads_pass_218 = [
            ld
            for ld in lgr_read.select_discovery_leads(verdicts_218_pass, effect_results=tuple(evals.values()))
            if ld.kind == "effect"
        ]
        self.assertEqual([ld.lead_id for ld in leads_pass_218], [k1h_size.effect_id])
        self.assertTrue(any("B218|known1hop|moderate|" in fk for fk in leads_pass_218[0].fit_key_support))
        self.assertTrue(any("B109|known1hop|moderate|" in fk for fk in leads_pass_218[0].fit_key_support))

        # Absent heldout_sha256 on same-size twohop -> heldout_mismatch (never accepted on fold_sha256 alone)!
        absent_two = [
            lgr_read.SeedOutcome(
                o.cell, o.generator, o.regime, o.seed, o.fold_sha256, o.status,
                mse=o.mse, heldout_sha256=None, sample_size=o.sample_size,
            )
            for o in outcomes
            if o.generator == "twohop"
        ]
        eval_absent = lgr_read.evaluate_frozen_effects(
            (two_eff,), absent_two, y_test_by_fold=y_by_fold, pred_by_outcome=preds
        )[0]
        self.assertEqual(eval_absent.pairing_label, "heldout_mismatch")
        self.assertEqual(eval_absent.summary.status, "heldout_mismatch")

        # Forged pairing='different_heldout_rows' on twohop is NEVER granted the known1hop size exception!
        forged_two = lgr_read.EffectSpec(
            effect_id=two_eff.effect_id,
            package=two_eff.package,
            family=two_eff.family,
            cell_a_name=two_eff.cell_a_name,
            cell_a_canonical=two_eff.cell_a_canonical,
            cell_a_sample_size=two_eff.cell_a_sample_size,
            cell_b_name=two_eff.cell_b_name,
            cell_b_canonical=two_eff.cell_b_canonical,
            cell_b_sample_size=two_eff.cell_b_sample_size,
            generator="twohop",
            regime="moderate",
            pairing="different_heldout_rows",
        )
        eval_forged = lgr_read.evaluate_frozen_effects(
            (forged_two,), outcomes, y_test_by_fold=y_by_fold, pred_by_outcome=preds
        )[0]
        self.assertEqual(eval_forged.pairing_label, "heldout_mismatch")

        # known1hop size still enforces 10-fold condition (9/10 folds -> no lead).
        missing_outcomes = [o for o in outcomes if not (o.generator == "known1hop" and o.seed == 20)]
        evals_9 = lgr_read.evaluate_frozen_effects(
            (k1h_size,), missing_outcomes, y_test_by_fold=y_by_fold, pred_by_outcome=preds
        )
        leads_9 = [
            ld for ld in lgr_read.select_discovery_leads(verdicts_218_pass, effect_results=evals_9) if ld.kind == "effect"
        ]
        self.assertEqual(leads_9, [])

    def test_holm_incomplete(self) -> None:
        # A4 rev 3 4.8.7 required test: two leads, one incomplete (9/10 folds) and one complete at p=.03:
        # m=2, so first Holm threshold is .025, p_adj=.06 > .05, and the complete lead does NOT replicate!
        hstar_can = lgr.canonical_string(lgr_read.HSTAR_LEVELS)
        loo_e_can = lgr.canonical_string(lgr.make_levels(lgr_read.HSTAR_LEVELS, E=lgr.V1["E"]))
        a11t_can = lgr.canonical_string(lgr_read.A11T_LEVELS)
        a11c_can = lgr.canonical_string(lgr.make_levels(E="l6", R="lin", G="c"))

        lead_complete = lgr_read.LeadSpec(
            lead_id="PkgH:loo:E:screened:moderate",
            kind="effect",
            family="loo",
            cell=hstar_can,
            comparator=loo_e_can,
            generator="screened",
            regime="moderate",
            response="held_out_mse",
            expected_sign=1,
            discovery_estimate=0.10,
            discovery_ci_low=0.06,
            discovery_ci_high=0.14,
        )
        lead_incomplete = lgr_read.LeadSpec(
            lead_id="PkgJ:graph:A11.G=t_vs_c:screened:moderate",
            kind="effect",
            family="graph",
            cell=a11t_can,
            comparator=a11c_can,
            generator="screened",
            regime="moderate",
            response="held_out_mse",
            expected_sign=1,
            discovery_estimate=0.10,
            discovery_ci_low=0.06,
            discovery_ci_high=0.14,
        )
        l2_base = np.array([-1.0, -0.7, -0.4, -0.2, 0.0, 0.2, 0.4, 0.6, 0.9, 1.2], dtype=np.float64)
        l2_base = (l2_base - l2_base.mean()) / l2_base.std(ddof=1)
        t_030 = float(scipy_stats.t.isf(0.030, df=9))
        deltas_030 = ((t_030 / math.sqrt(10.0)) + l2_base).tolist()

        outcomes: list[lgr_read.SeedOutcome] = []
        for idx, s in enumerate(lgr_read.REPLICATION_SEEDS):
            fh = f"finc_{s}"
            hh = f"hinc_{s}"
            outcomes.append(lgr_read.SeedOutcome(hstar_can, "screened", "moderate", s, fh, "ok", mse=1.0, heldout_sha256=hh))
            outcomes.append(
                lgr_read.SeedOutcome(loo_e_can, "screened", "moderate", s, fh, "ok", mse=1.0 + deltas_030[idx], heldout_sha256=hh)
            )
            if s != 30:  # Missing seed 30 on lead_incomplete (only 9/10 folds)!
                outcomes.append(lgr_read.SeedOutcome(a11t_can, "screened", "moderate", s, fh, "ok", mse=0.5, heldout_sha256=hh))
                outcomes.append(lgr_read.SeedOutcome(a11c_can, "screened", "moderate", s, fh, "ok", mse=1.5, heldout_sha256=hh))

        with tempfile.TemporaryDirectory() as tmp:
            sdir = Path(tmp) / "sealed_inc"
            sealed = lgr_read.seal_lead_list(
                sdir,
                (lead_complete, lead_incomplete),
                effects_sha256="b" * 64,
                discovery_bundle_digests={"PkgH": "a" * 64, "PkgJ": "c" * 64},
            )
            report = lgr_read.evaluate_replication(
                sdir,
                expected_sha256=sealed.lead_list_sha256,
                evidence=lgr_read.ReplicationEvidence(effect_outcomes=outcomes),
            )
            by_id = {r.lead_id: r for r in report.effect_results}
            self.assertEqual(report.n_effect_leads, 2)
            self.assertEqual(report.n_effects_replicated, 0)
            self.assertEqual(by_id[lead_incomplete.lead_id].p_value, 1.0)
            self.assertEqual(by_id[lead_incomplete.lead_id].status, "not_replicated")
            self.assertAlmostEqual(by_id[lead_complete.lead_id].p_value, 0.030, places=4)
            self.assertAlmostEqual(by_id[lead_complete.lead_id].p_adjusted, 0.060, places=4)
            self.assertEqual(by_id[lead_complete.lead_id].status, "not_replicated")

            # Missing fold on a cell lead also counts as gates_not_replicated (outside Holm).
            cell_lead = lgr_read.LeadSpec(
                lead_id=f"cell:{hstar_can}",
                kind="cell",
                family="cell",
                cell=hstar_can,
                comparator="primary_control",
                generator="screened",
                regime="all",
                response="exploratory_gates",
                expected_sign=1,
                discovery_estimate=1.0,
                discovery_ci_low=None,
                discovery_ci_high=None,
                fit_key_support=lgr_read.cell_fit_key_support(hstar_can, ("screened",)),
            )
            cdir = Path(tmp) / "sealed_cell_inc"
            c_sealed = lgr_read.seal_lead_list(
                cdir,
                (cell_lead,),
                effects_sha256="b" * 64,
                discovery_bundle_digests={"PkgH": "a" * 64, "PkgJ": "c" * 64},
            )
            g00_can = lgr.canonical_string(lgr.V1)
            partial_cell_out = self._make_cell_and_ctrl_outcomes(
                hstar_can, g00_can, ("screened",), tuple(range(21, 30))  # Missing seed 30!
            )
            c_rep = lgr_read.evaluate_replication(
                cdir,
                expected_sha256=c_sealed.lead_list_sha256,
                evidence=lgr_read.ReplicationEvidence(
                    cell_outcomes=partial_cell_out, control_for_generator={"screened": g00_can}
                ),
            )
            self.assertEqual(c_rep.n_cell_leads, 1)
            self.assertEqual(c_rep.cell_results[0].status, "gates_not_replicated")

    def test_h22_h26_direction(self) -> None:
        # A4 rev 5 4.8.2 required test:
        # With losses ordered t < q < c and X-N passing, BOTH tiers (t vs q) and relax (q vs c) are leads;
        # reversing the order (t > q > c) rejects BOTH!
        effects = lgr_read.build_a4_effect_list(generators=("screened",), regimes=("moderate",))
        by_eid = {e.effect_id: e for e in effects}
        tiers_eff = by_eid["PkgH:tiers:t_vs_q_with_N_B:screened:moderate"]
        relax_eff = by_eid["PkgH:relax:H*.G=q_vs_H*.G=c:screened:moderate"]
        self.assertEqual(tiers_eff.label, "t vs q (with N, B)")

        t_can = tiers_eff.cell_a_canonical
        q_can = tiers_eff.cell_b_canonical
        c_can = relax_eff.cell_b_canonical
        g00_can = lgr.canonical_string(lgr.V1)
        seeds = lgr_read.CONFIRM_SEEDS
        y_vec = np.zeros(4, dtype=np.float64)
        y_map = {("screened", "moderate", s, 109): y_vec for s in seeds}

        def _run_order(mse_t: float, mse_q: float, mse_c: float) -> tuple[dict[str, lgr_read.EffectResult], set[str]]:
            out: list[lgr_read.SeedOutcome] = []
            pr: dict[tuple[str, str, str, int, int], np.ndarray] = {}
            for s in seeds:
                for reg in ("noise", "moderate", "strong"):
                    fh = f"fh22_{reg}_{s}"
                    hh = f"hh22_{reg}_{s}"
                    out.append(
                        lgr_read.SeedOutcome(
                            g00_can, "screened", reg, s, fh, "ok", mse=1.01, ratio=1.01,
                            share=None if reg == "noise" else 0.10, heldout_sha256=hh,
                        )
                    )
                    for cell_can, mod_m in ((t_can, mse_t), (q_can, mse_q), (c_can, mse_c)):
                        mv = mod_m if reg == "moderate" else 1.01
                        out.append(
                            lgr_read.SeedOutcome(
                                cell_can, "screened", reg, s, fh, "ok", mse=mv, ratio=mv,
                                share=None if reg == "noise" else 0.40, heldout_sha256=hh,
                            )
                        )
                        if reg == "moderate":
                            pr[(cell_can, "screened", "moderate", s, 109)] = np.full(4, math.sqrt(mod_m))
            verdicts = lgr_read.evaluate_exploratory_verdicts(
                out,
                cell_generators={t_can: ("screened",), q_can: ("screened",), c_can: ("screened",)},
                control_for_generator={"screened": g00_can},
            )
            ev = lgr_read.evaluate_frozen_effects(
                (tiers_eff, relax_eff), out, y_test_by_fold=y_map, pred_by_outcome=pr
            )
            ev_map = {r.spec.effect_id: r for r in ev}
            leads = {
                ld.lead_id
                for ld in lgr_read.select_discovery_leads(verdicts, effect_results=ev)
                if ld.kind == "effect"
            }
            return ev_map, leads

        ev_fwd, leads_fwd = _run_order(0.60, 0.80, 1.00)
        self.assertAlmostEqual(ev_fwd[tiers_eff.effect_id].summary.mean, 0.20, places=12)
        self.assertAlmostEqual(ev_fwd[relax_eff.effect_id].summary.mean, 0.20, places=12)
        self.assertEqual(leads_fwd, {tiers_eff.effect_id, relax_eff.effect_id})

        ev_rev, leads_rev = _run_order(1.00, 0.80, 0.60)
        self.assertAlmostEqual(ev_rev[tiers_eff.effect_id].summary.mean, -0.20, places=12)
        self.assertAlmostEqual(ev_rev[relax_eff.effect_id].summary.mean, -0.20, places=12)
        self.assertEqual(leads_rev, set())

    def test_joint_criteria(self) -> None:
        # A4 rev 5 4.8.2 required test:
        # Frozen conjunctions topk_supported (k-vs-rk AND k-vs-none) and gatv2_supported
        # (gv2-vs-mean AND gv2-vs-none). One-win-only is NEVER supported; both wins give supported.
        # In replication, a conjunction replicates ONLY if BOTH pairs replicate under Holm!
        effects = lgr_read.build_a4_effect_list(generators=("screened",), regimes=("moderate",))
        by_eid = {e.effect_id: e for e in effects}
        k2_rk2 = by_eid["PkgJ:topk:A11.k2_vs_rk2:screened:moderate"]
        k2_none = by_eid["PkgJ:topk:A11.k2_vs_none:screened:moderate"]
        gv2_mean = by_eid["PkgJ:gatv2:A11.G=c.pr.a0.e0.gv2_vs_mean:screened:moderate"]
        gv2_none = by_eid["PkgJ:gatv2:A11.G=c.pr.a0.e0.gv2_vs_none:screened:moderate"]

        g00_can = lgr.canonical_string(lgr.V1)
        seeds = lgr_read.CONFIRM_SEEDS
        y_vec = np.zeros(4, dtype=np.float64)
        y_map = {("screened", "moderate", s, 109): y_vec for s in seeds}

        def _disc_leads(
            mse_k2: float, mse_rk2: float, mse_none: float, mse_gv2: float, mse_mean: float
        ) -> tuple[lgr_read.LeadSpec, ...]:
            cell_mses = {
                k2_rk2.cell_a_canonical: mse_k2,
                k2_none.cell_b_canonical: mse_none,
                gv2_mean.cell_a_canonical: mse_gv2,
                gv2_mean.cell_b_canonical: mse_mean,
            }
            rk2_can = k2_rk2.cell_b_canonical
            out: list[lgr_read.SeedOutcome] = []
            pr: dict[tuple[str, str, str, int, int], np.ndarray] = {}
            for s in seeds:
                for reg in ("noise", "moderate", "strong"):
                    fh = f"fjc_{reg}_{s}"
                    hh = f"hjc_{reg}_{s}"
                    out.append(
                        lgr_read.SeedOutcome(
                            g00_can, "screened", reg, s, fh, "ok", mse=1.01, ratio=1.01,
                            share=None if reg == "noise" else 0.10, heldout_sha256=hh,
                        )
                    )
                    for can, mod_m in cell_mses.items():
                        mv = mod_m if reg == "moderate" else 1.01
                        out.append(
                            lgr_read.SeedOutcome(
                                can, "screened", reg, s, fh, "ok", mse=mv, ratio=mv,
                                share=None if reg == "noise" else 0.40, heldout_sha256=hh,
                            )
                        )
                        if reg == "moderate":
                            pr[(can, "screened", "moderate", s, 109)] = np.full(4, math.sqrt(mod_m))
                    if reg == "moderate":
                        out.extend(
                            lgr_read.SeedOutcome(
                                rk2_can, "screened", reg, s, fh, "ok", mse=mse_rk2, ratio=mse_rk2,
                                share=0.40, heldout_sha256=hh, draw=d_i,
                            )
                            for d_i in range(3)
                        )
                        pr[(rk2_can, "screened", "moderate", s, 109)] = np.full(4, math.sqrt(mse_rk2))
                    else:
                        out.append(
                            lgr_read.SeedOutcome(
                                rk2_can, "screened", reg, s, fh, "ok", mse=1.01, ratio=1.01,
                                share=None if reg == "noise" else 0.40, heldout_sha256=hh,
                            )
                        )
            verdicts = lgr_read.evaluate_exploratory_verdicts(
                lgr_read.average_draw_outcomes(out),
                cell_generators={**dict.fromkeys(cell_mses, ("screened",)), rk2_can: ("screened",)},
                control_for_generator={"screened": g00_can},
            )
            ev = lgr_read.evaluate_frozen_effects(
                (k2_rk2, k2_none, gv2_mean, gv2_none), out, y_test_by_fold=y_map, pred_by_outcome=pr
            )
            return lgr_read.select_discovery_leads(verdicts, effect_results=ev)

        # Case 1: top-k ties rk2 while beating none; gv2 beats none while tying mean -> NEITHER supported!
        leads_one_win = _disc_leads(mse_k2=0.75, mse_rk2=0.75, mse_none=1.00, mse_gv2=0.75, mse_mean=0.75)
        self.assertFalse(lgr_read.topk_supported(leads_one_win, "A11", "screened", "k2"))
        self.assertFalse(lgr_read.gatv2_supported(leads_one_win, "A11", "screened", "c"))

        # Case 2: reverse one-win-only (k2 beats rk2, ties none; gv2 beats mean, ties none) -> NEITHER supported!
        leads_other_win = _disc_leads(mse_k2=0.75, mse_rk2=1.00, mse_none=0.75, mse_gv2=0.75, mse_mean=1.00)
        self.assertFalse(lgr_read.topk_supported(leads_other_win, "A11", "screened", "k2"))
        self.assertFalse(lgr_read.gatv2_supported(leads_other_win, "A11", "screened", "c"))

        # Case 3: BOTH wins for top-k AND BOTH wins for gatv2 -> BOTH supported!
        leads_both = _disc_leads(mse_k2=0.60, mse_rk2=0.85, mse_none=1.00, mse_gv2=0.60, mse_mean=0.85)
        self.assertTrue(lgr_read.topk_supported(leads_both, "A11", "screened", "k2"))
        self.assertTrue(lgr_read.gatv2_supported(leads_both, "A11", "screened", "c"))
        disc_jc = {d.spec.criterion_id: d for d in lgr_read.evaluate_joint_criteria_discovery(leads_both)}
        self.assertTrue(disc_jc["topk_supported:A11:screened:k2"].supported)
        self.assertTrue(disc_jc["gatv2_supported:A11:screened:c:pr.a0.e0"].supported)

        # Case 4: Cross-(N, AB, EA) mismatch on G=t (one cell wins gv2_vs_mean, ANOTHER wins gv2_vs_none) -> NOT supported!
        t_mean_a = by_eid["PkgJ:gatv2:A11.G=t.pr.a0.e0.gv2_vs_mean:screened:moderate"]
        t_none_b = by_eid["PkgJ:gatv2:A11.G=t.x.a1.e1.gv2_vs_none:screened:moderate"]
        cross_stem_leads = (
            lgr_read.LeadSpec(
                t_mean_a.effect_id, "effect", "gatv2", t_mean_a.cell_a_canonical, t_mean_a.cell_b_canonical,
                "screened", "moderate", "held_out_mse", 1, 0.2, 0.1, 0.3,
            ),
            lgr_read.LeadSpec(
                t_none_b.effect_id, "effect", "gatv2", t_none_b.cell_a_canonical, t_none_b.cell_b_canonical,
                "screened", "moderate", "held_out_mse", 1, 0.2, 0.1, 0.3,
            ),
        )
        self.assertFalse(lgr_read.gatv2_supported(cross_stem_leads, "A11", "screened", "t"))

        # Replication under Holm: conjunction replicates ONLY if BOTH pairs replicate under Holm!
        eff_leads = tuple(ld for ld in leads_both if ld.kind == "effect")
        eff_sha = lgr_read.effects_sha256(lgr_read.build_a4_effect_list())
        both_digests = {"PkgH": "a" * 64, "PkgJ": "c" * 64}
        with tempfile.TemporaryDirectory() as tmp:
            sdir = Path(tmp) / "jc_rep"
            sealed = lgr_read.seal_lead_list(
                sdir, eff_leads, effects_sha256=eff_sha, discovery_bundle_digests=both_digests
            )
            # In replication: gv2 beats BOTH mean and none; k2 beats none ONLY (ties rk2) ->
            # gatv2_supported replicates, topk_supported does NOT!
            rep_out: list[lgr_read.SeedOutcome] = []
            for s in lgr_read.REPLICATION_SEEDS:
                fh = f"fjc_rep_{s}"
                hh = f"hjc_rep_{s}"
                rep_out.append(lgr_read.SeedOutcome(k2_rk2.cell_a_canonical, "screened", "moderate", s, fh, "ok", mse=0.60, heldout_sha256=hh))
                rep_out.extend(
                    lgr_read.SeedOutcome(k2_rk2.cell_b_canonical, "screened", "moderate", s, fh, "ok", mse=0.60, heldout_sha256=hh, draw=d_i)
                    for d_i in range(3)
                )
                rep_out.append(lgr_read.SeedOutcome(k2_none.cell_b_canonical, "screened", "moderate", s, fh, "ok", mse=1.00, heldout_sha256=hh))
                rep_out.append(lgr_read.SeedOutcome(gv2_mean.cell_a_canonical, "screened", "moderate", s, fh, "ok", mse=0.60, heldout_sha256=hh))
                rep_out.append(lgr_read.SeedOutcome(gv2_mean.cell_b_canonical, "screened", "moderate", s, fh, "ok", mse=0.90, heldout_sha256=hh))
            rep = lgr_read.evaluate_replication(
                sdir,
                expected_sha256=sealed.lead_list_sha256,
                evidence=lgr_read.ReplicationEvidence(effect_outcomes=rep_out),
            )
            self.assertFalse(lgr_read.topk_supported(rep, "A11", "screened", "k2"))
            self.assertTrue(lgr_read.gatv2_supported(rep, "A11", "screened", "c"))
            rep_jc = {d.spec.criterion_id: d for d in rep.joint_criteria}
            self.assertFalse(rep_jc["topk_supported:A11:screened:k2"].supported)
            self.assertTrue(rep_jc["gatv2_supported:A11:screened:c:pr.a0.e0"].supported)

    def test_lead_training_fold(self) -> None:
        # A4 rev 5 4.8.3 required test: identical held-out bytes (same heldout_sha256), different
        # training-fold digests (different fold_sha256), and an otherwise positive effect give
        # fold_mismatch and NO lead (in discovery and replication alike)!
        effects = lgr_read.build_a4_effect_list(generators=("screened",), regimes=("moderate",))
        eff = next(e for e in effects if e.effect_id == "PkgJ:graph:A11.G=t_vs_c:screened:moderate")
        g00_can = lgr.canonical_string(lgr.V1)
        seeds = lgr_read.CONFIRM_SEEDS

        verdicts = lgr_read.evaluate_exploratory_verdicts(
            self._make_cell_and_ctrl_outcomes(
                eff.cell_a_canonical, g00_can, ("screened",), seeds, noise_ratio=1.01, ctrl_noise_ratio=1.01
            ),
            cell_generators={eff.cell_a_canonical: ("screened",)},
            control_for_generator={"screened": g00_can},
        )
        x_te = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float64)
        y_te = np.array([1.0, 2.0], dtype=np.float64)
        same_hh = lgr_read.heldout_digest(x_te, y_te)
        outcomes: list[lgr_read.SeedOutcome] = []
        preds: dict[tuple[str, str, str, int, int], np.ndarray] = {}
        y_map: dict[tuple[str, str, int, int], np.ndarray] = {}
        for s in seeds:
            # Identical held-out digest, DIFFERENT training-fold digests!
            outcomes.append(
                lgr_read.SeedOutcome(
                    eff.cell_a_canonical, "screened", "moderate", s, f"train_fold_A_{s}", "ok",
                    mse=0.50, heldout_sha256=same_hh,
                )
            )
            outcomes.append(
                lgr_read.SeedOutcome(
                    eff.cell_b_canonical, "screened", "moderate", s, f"train_fold_B_{s}", "ok",
                    mse=1.00, heldout_sha256=same_hh,
                )
            )
            preds[(eff.cell_a_canonical, "screened", "moderate", s, 109)] = y_te + 0.70710678
            preds[(eff.cell_b_canonical, "screened", "moderate", s, 109)] = y_te + 1.0
            y_map[("screened", "moderate", s, 109)] = y_te

        res = lgr_read.evaluate_frozen_effects(
            (eff,), outcomes, y_test_by_fold=y_map, pred_by_outcome=preds
        )[0]
        self.assertEqual(res.pairing_label, "fold_mismatch")
        self.assertEqual(res.summary.status, "fold_mismatch")
        self.assertEqual(res.tie_readings, ())
        eff_leads = [
            ld for ld in lgr_read.select_discovery_leads(verdicts, effect_results=(res,)) if ld.kind == "effect"
        ]
        self.assertEqual(eff_leads, [])

        # Same training-fold mismatch during replication is also refused with fold_mismatch!
        lead = lgr_read.LeadSpec(
            lead_id=eff.effect_id,
            kind="effect",
            family=eff.family,
            cell=eff.cell_a_canonical,
            comparator=eff.cell_b_canonical,
            generator=eff.generator,
            regime=eff.regime,
            response=eff.response,
            expected_sign=1,
            discovery_estimate=0.5,
            discovery_ci_low=0.4,
            discovery_ci_high=0.6,
            fit_key_support=lgr_read.effect_fit_key_support(
                eff.cell_a_canonical, eff.cell_b_canonical, eff.generator, eff.regime
            ),
        )
        rep_out = [
            lgr_read.SeedOutcome(
                o.cell, o.generator, o.regime, o.seed + 10, o.fold_sha256, o.status,
                mse=o.mse, heldout_sha256=o.heldout_sha256,
            )
            for o in outcomes
        ]
        with tempfile.TemporaryDirectory() as tmp:
            sdir = Path(tmp) / "fold_mm_rep"
            sealed = lgr_read.seal_lead_list(
                sdir,
                (lead,),
                effects_sha256=lgr_read.effects_sha256(lgr_read.build_a4_effect_list()),
                discovery_bundle_digests={"PkgH": "a" * 64, "PkgJ": "c" * 64},
            )
            rep_mm = lgr_read.evaluate_replication(
                sdir,
                expected_sha256=sealed.lead_list_sha256,
                evidence=lgr_read.ReplicationEvidence(effect_outcomes=rep_out),
            )
            self.assertEqual(rep_mm.n_effect_leads, 1)
            self.assertEqual(rep_mm.n_effects_replicated, 0)
            self.assertEqual(rep_mm.effect_results[0].status, "fold_mismatch")
            self.assertEqual(rep_mm.effect_results[0].p_value, 1.0)
            self.assertEqual(rep_mm.effect_results[0].p_adjusted, 1.0)

    def test_fleet_confirmation_seeds(self) -> None:
        # A4 rev 3 4.8.8 required test: every fleet confirmation runs on fresh seeds 31-40;
        # a newly named fleet contrast sharing an endpoint with an A4-replicated effect is refused on 21-30!
        hstar_can = lgr.canonical_string(lgr_read.HSTAR_LEVELS)
        for rep_seed in (21, 25, 30):
            unit_21 = SimpleNamespace(seed=rep_seed, cell=hstar_can, generator="screened", regime="moderate")
            with self.assertRaises(lgr_read.LeadListError):
                lgr_read.verify_fleet_confirmation_unit(unit_21)
        for fleet_seed in (31, 35, 40):
            unit_31 = SimpleNamespace(seed=fleet_seed, cell=hstar_can, generator="screened", regime="moderate")
            lgr_read.verify_fleet_confirmation_unit(unit_31)

    def test_replication_dispatch_gate(self) -> None:
        # A4 rev 3 4.8.5-4.8.6 four-case test:
        # (1) unit enqueued before digest committed -> refused;
        # (2) listed cell on unselected generator OR unselected regime -> refused;
        # (3) list re-sealed locally without recorded approval / matching PkgH+PkgJ digests -> refused;
        # (4) empty lead list seals cleanly, refuses any seed 21-30 unit, and gives 0 dispatched fits!
        hstar_can = lgr.canonical_string(lgr_read.HSTAR_LEVELS)
        loo_e_can = lgr.canonical_string(lgr.make_levels(lgr_read.HSTAR_LEVELS, E=lgr.V1["E"]))
        unlisted_can = lgr.canonical_string(lgr.make_levels(E="stc", R="hop", G="m"))
        both_digests = {"PkgH": "a" * 64, "PkgJ": "c" * 64}

        lead = lgr_read.LeadSpec(
            lead_id="PkgH:loo:E:screened:moderate",
            kind="effect",
            family="loo",
            cell=hstar_can,
            comparator=loo_e_can,
            generator="screened",
            regime="moderate",
            response="held_out_mse",
            expected_sign=1,
            discovery_estimate=0.10,
            discovery_ci_low=0.06,
            discovery_ci_high=0.14,
            fit_key_support=lgr_read.effect_fit_key_support(
                hstar_can, loo_e_can, "screened", "moderate"
            ),
        )
        self.assertTrue(lead.fit_key_support)
        self.assertTrue(all("|screened|moderate|" in fk for fk in lead.fit_key_support))

        # Sealing without both PkgH and PkgJ discovery bundle digests is refused.
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(lgr_read.LeadListError):
                lgr_read.seal_lead_list(
                    Path(tmp) / "missing_pkgj",
                    (lead,),
                    effects_sha256="b" * 64,
                    discovery_bundle_digests={"PkgH": "a" * 64},
                )

            sealed_dir = Path(tmp) / "sealed_leads"
            sealed = lgr_read.seal_lead_list(
                sealed_dir,
                (lead,),
                effects_sha256="b" * 64,
                discovery_bundle_digests=both_digests,
            )
            good_approval = lgr_read.ReplicationApproval(
                approved=True,
                approval_digest="d" * 64,
                lead_list_sha256=sealed.lead_list_sha256,
                lead_list_dir=sealed_dir,
                verified_discovery_bundle_digests=both_digests,
            )

            hstar_fk = lgr.cell_fit_keys(lgr_read.HSTAR_LEVELS, "screened", "moderate")[0][0]
            hstar_fk_strong = lgr.cell_fit_keys(lgr_read.HSTAR_LEVELS, "screened", "strong")[0][0]
            hstar_fk_twohop = lgr.cell_fit_keys(lgr_read.HSTAR_LEVELS, "twohop", "moderate")[0][0]
            unlisted_fk = lgr.cell_fit_keys(
                lgr.make_levels(E="stc", R="hop", G="m"), "screened", "moderate"
            )[0][0]

            # Discovery seed 11 allowed without replication approval.
            unit_disc = SimpleNamespace(
                seed=11, cell=unlisted_can, generator="screened", regime="moderate", registry_fit_key=unlisted_fk
            )
            self.assertIsNone(lgr_read.verify_work_unit_for_replication(unit_disc, approval=None))

            # Case 1: unit enqueued before digest/approval committed -> refused!
            unit_ok = SimpleNamespace(
                seed=21, cell=hstar_can, generator="screened", regime="moderate", registry_fit_key=hstar_fk
            )
            with self.assertRaises(lgr_read.LeadListError):
                lgr_read.verify_work_unit_for_replication(unit_ok, approval=None)

            # Case 2: listed cell on unselected generator OR unselected regime -> refused!
            unit_wrong_gen = SimpleNamespace(
                seed=21, cell=hstar_can, generator="twohop", regime="moderate", registry_fit_key=hstar_fk_twohop
            )
            with self.assertRaises(lgr_read.LeadListError):
                lgr_read.verify_work_unit_for_replication(unit_wrong_gen, approval=good_approval)
            unit_wrong_reg = SimpleNamespace(
                seed=21, cell=hstar_can, generator="screened", regime="strong", registry_fit_key=hstar_fk_strong
            )
            with self.assertRaises(lgr_read.LeadListError):
                lgr_read.verify_work_unit_for_replication(unit_wrong_reg, approval=good_approval)
            unit_unlisted = SimpleNamespace(
                seed=21, cell=unlisted_can, generator="screened", regime="moderate", registry_fit_key=unlisted_fk
            )
            with self.assertRaises(lgr_read.LeadListError):
                lgr_read.verify_work_unit_for_replication(unit_unlisted, approval=good_approval)

            # Case 3: locally re-sealed list without recorded approval or mismatched discovery digests -> refused!
            resealed_dir = Path(tmp) / "resealed_local"
            lgr_read.seal_lead_list(
                resealed_dir,
                (),
                effects_sha256="b" * 64,
                discovery_bundle_digests=both_digests,
            )
            resealed_approval = lgr_read.ReplicationApproval(
                approved=True,
                approval_digest="d" * 64,
                lead_list_sha256=sealed.lead_list_sha256,
                lead_list_dir=resealed_dir,
                verified_discovery_bundle_digests=both_digests,
            )
            with self.assertRaises(lgr_read.LeadListError):
                lgr_read.verify_work_unit_for_replication(unit_ok, approval=resealed_approval)

            unapproved = lgr_read.ReplicationApproval(
                approved=False,
                approval_digest="d" * 64,
                lead_list_sha256=sealed.lead_list_sha256,
                lead_list_dir=sealed_dir,
                verified_discovery_bundle_digests=both_digests,
            )
            with self.assertRaises(lgr_read.LeadListError):
                lgr_read.verify_work_unit_for_replication(unit_ok, approval=unapproved)

            wrong_bundles = lgr_read.ReplicationApproval(
                approved=True,
                approval_digest="d" * 64,
                lead_list_sha256=sealed.lead_list_sha256,
                lead_list_dir=sealed_dir,
                verified_discovery_bundle_digests={"PkgH": "9" * 64, "PkgJ": "c" * 64},
            )
            with self.assertRaises(lgr_read.LeadListError):
                lgr_read.verify_work_unit_for_replication(unit_ok, approval=wrong_bundles)

            # Valid unit in fit-key support (endpoint, P11, executable head|rjt and head|jnt) -> allowed!
            verified = lgr_read.verify_work_unit_for_replication(unit_ok, approval=good_approval)
            self.assertEqual(verified.lead_list_sha256, sealed.lead_list_sha256)

            # w4r-opus HIGH-3 / Sol HIGH (:2502, :2513): executable head keys (jnt/rjt) and P11 in support;
            # NO rule names (t1_head_fit, rjt_head_fit, closed_form_ols, closed_form_ridge, head_only)!
            forbidden_head_tokens = (
                "|t1_head_fit|",
                "|rjt_head_fit|",
                "|closed_form_ols|",
                "|closed_form_ridge|",
                "|head_only|",
            )
            for tok in forbidden_head_tokens:
                self.assertFalse(any(tok in fk for fk in lead.fit_key_support), tok)
            head_rjt_fk = lgr.FitKey(109, "screened", "moderate", "head", "rjt", "-", 0, -1, 0)
            head_jnt_fk = lgr.FitKey(109, "screened", "moderate", "head", "jnt", "-", 0, -1, 0)
            p11_fk = lgr.cell_fit_keys(lgr.P11, "screened", "moderate", sample_size=109)[0][0]
            for exec_fk in (head_rjt_fk, head_jnt_fk, p11_fk):
                u_exec = SimpleNamespace(
                    seed=21, cell="exec", generator="screened", regime="moderate", registry_fit_key=exec_fk
                )
                self.assertIsNotNone(
                    lgr_read.verify_work_unit_for_replication(u_exec, approval=good_approval)
                )

            # AN=jnt lead allows head|jnt and REFUSES head|rjt!
            a11t_can = lgr.canonical_string(lgr_read.A11T_LEVELS)
            a11c_can = lgr.canonical_string(lgr.make_levels(E="l6", R="lin", G="c"))
            jnt_support = lgr_read.effect_fit_key_support(a11t_can, a11c_can, "screened", "moderate")
            self.assertIn(lgr_read.fit_key_token(head_jnt_fk), jnt_support)
            self.assertNotIn(lgr_read.fit_key_token(head_rjt_fk), jnt_support)
            jnt_lead = lgr_read.LeadSpec(
                lead_id="PkgJ:graph:A11.G=t_vs_c:screened:moderate",
                kind="effect",
                family="graph",
                cell=a11t_can,
                comparator=a11c_can,
                generator="screened",
                regime="moderate",
                response="held_out_mse",
                expected_sign=1,
                discovery_estimate=0.10,
                discovery_ci_low=0.05,
                discovery_ci_high=0.15,
                fit_key_support=jnt_support,
            )
            jnt_dir = Path(tmp) / "jnt_leads"
            jnt_sealed = lgr_read.seal_lead_list(
                jnt_dir, (jnt_lead,), effects_sha256="b" * 64, discovery_bundle_digests=both_digests
            )
            jnt_approval = lgr_read.ReplicationApproval(
                approved=True,
                approval_digest="d" * 64,
                lead_list_sha256=jnt_sealed.lead_list_sha256,
                lead_list_dir=jnt_dir,
                verified_discovery_bundle_digests=both_digests,
            )
            self.assertIsNotNone(
                lgr_read.verify_work_unit_for_replication(
                    SimpleNamespace(seed=21, cell="head", generator="screened", regime="moderate", registry_fit_key=head_jnt_fk),
                    approval=jnt_approval,
                )
            )
            with self.assertRaises(lgr_read.LeadListError):
                lgr_read.verify_work_unit_for_replication(
                    SimpleNamespace(seed=21, cell="head", generator="screened", regime="moderate", registry_fit_key=head_rjt_fk),
                    approval=jnt_approval,
                )

            # AN=frz lead emits NO closed_form_ols / frz head key; size effect includes P11, twin, head at BOTH sizes!
            frz_can = lgr.canonical_string(lgr.make_levels(lgr_read.HSTAR_LEVELS, AN="frz"))
            frz_support = lgr_read.effect_fit_key_support(frz_can, a11c_can, "screened", "moderate")
            self.assertFalse(any("closed_form" in fk or "|head|frz|" in fk for fk in frz_support))
            self.assertNotIn(lgr_read.fit_key_token(head_rjt_fk), frz_support)

            size_support = lgr_read.effect_fit_key_support(
                hstar_can, hstar_can, "screened", "moderate", sample_sizes=(218, 109)
            )
            for b_sz in (218, 109):
                p11_b = lgr.cell_fit_keys(lgr.P11, "screened", "moderate", sample_size=b_sz)[0][0]
                twin_b = lgr.cell_fit_keys(
                    lgr.make_levels(lgr_read.HSTAR_LEVELS, G="zero"), "screened", "moderate", sample_size=b_sz
                )[0][0]
                head_rjt_b = lgr.FitKey(b_sz, "screened", "moderate", "head", "rjt", "-", 0, -1, 0)
                head_jnt_b = lgr.FitKey(b_sz, "screened", "moderate", "head", "jnt", "-", 0, -1, 0)
                for req_fk in (p11_b, twin_b, head_rjt_b, head_jnt_b):
                    self.assertIn(lgr_read.fit_key_token(req_fk), size_support)

            # Case 4: empty lead list seals cleanly, refuses any seed 21-30 unit, gives 0 dispatched fits!
            empty_dir = Path(tmp) / "empty_leads"
            empty_sealed = lgr_read.seal_lead_list(
                empty_dir,
                (),
                effects_sha256="b" * 64,
                discovery_bundle_digests=both_digests,
            )
            self.assertEqual(empty_sealed.leads, ())
            self.assertEqual(lgr_read.allowed_replication_fit_keys(empty_sealed), frozenset())
            empty_approval = lgr_read.ReplicationApproval(
                approved=True,
                approval_digest="d" * 64,
                lead_list_sha256=empty_sealed.lead_list_sha256,
                lead_list_dir=empty_dir,
                verified_discovery_bundle_digests=both_digests,
            )
            with self.assertRaises(lgr_read.LeadListError):
                lgr_read.verify_work_unit_for_replication(unit_ok, approval=empty_approval)
            empty_rep = lgr_read.evaluate_replication(
                empty_dir,
                expected_sha256=empty_sealed.lead_list_sha256,
                evidence=lgr_read.ReplicationEvidence(),
            )
            self.assertEqual(empty_rep.n_effect_leads, 0)
            self.assertEqual(empty_rep.n_cell_leads, 0)
            self.assertEqual(empty_rep.n_dispatched_fit_keys, 0)

    def test_bblock_cell_lead_support_and_replication_gates(self) -> None:
        # Sol HIGH 7 / Opus H1 / Opus M6: B-block cell leads carry @b218 into sample_size_a,
        # fit_key_support, and cell-gate replication; multi-draw random cells average cleanly;
        # pre-aggregated random outcomes without explicit complete draw count fail in replication.
        a11t_218 = lgr.canonical_string(lgr_read.A11T_LEVELS, sample_size=218)
        a11t_base = lgr.canonical_string(lgr_read.A11T_LEVELS)
        g00_can = lgr.canonical_string(lgr.V1)
        sup_218 = lgr_read.cell_fit_key_support(a11t_218, ("screened",))
        self.assertTrue(len(sup_218) > 0)
        self.assertTrue(all(tok.startswith("B218|") for tok in sup_218))

        # Construct passing B=218 discovery verdict and select cell lead.
        disc_out_218 = [
            lgr_read.SeedOutcome(
                o.cell, o.generator, o.regime, o.seed, f"{o.fold_sha256}_b218", o.status,
                mse=o.mse, ratio=o.ratio, share=o.share, heldout_sha256=f"{o.heldout_sha256}_b218",
                sample_size=218,
            )
            for o in self._make_cell_and_ctrl_outcomes(
                a11t_base, g00_can, ("screened",), lgr_read.CONFIRM_SEEDS,
                noise_ratio=1.01, ctrl_noise_ratio=1.01,
            )
        ]
        # Add failing B=109 rows to prove B=218 evaluation does not read B=109!
        disc_out_109 = self._make_cell_and_ctrl_outcomes(
            a11t_base, g00_can, ("screened",), lgr_read.CONFIRM_SEEDS,
            noise_ratio=1.50, ctrl_noise_ratio=1.01,
        )
        verdicts = lgr_read.evaluate_exploratory_verdicts(
            [*disc_out_218, *disc_out_109],
            cell_generators={a11t_218: ("screened",)},
            control_for_generator={"screened": g00_can},
        )
        self.assertTrue(verdicts[a11t_218].exploratory_supported)
        leads = lgr_read.select_discovery_leads(verdicts)
        cell_lead = next(ld for ld in leads if ld.kind == "cell" and ld.cell == a11t_218)
        self.assertEqual(cell_lead.sample_size_a, 218)
        self.assertEqual(cell_lead.sample_size_b, 218)
        self.assertTrue(all(tok.startswith("B218|") for tok in cell_lead.fit_key_support))

        # Multi-draw random cell lead (rk2) in replication.
        rk2_can = lgr.canonical_string(lgr.make_levels(E="l6", R="lin", G="rk2"))
        rk2_disc_out: list[lgr_read.SeedOutcome] = []
        for s in lgr_read.CONFIRM_SEEDS:
            for reg in lgr.REGIMES:
                fh, hh = f"f_rk_{reg}_{s}", f"h_rk_{reg}_{s}"
                rk2_disc_out.append(
                    lgr_read.SeedOutcome(
                        g00_can, "screened", reg, s, fh, "ok", mse=1.0, ratio=1.01,
                        share=None if reg == "noise" else 0.10, heldout_sha256=hh,
                    )
                )
                for d_i in range(3):
                    rk2_disc_out.append(
                        lgr_read.SeedOutcome(
                            rk2_can, "screened", reg, s, fh, "ok", mse=0.8, ratio=1.01,
                            share=None if reg == "noise" else 0.30, heldout_sha256=hh, draw=d_i,
                        )
                    )
        rk2_verdicts = lgr_read.evaluate_exploratory_verdicts(
            rk2_disc_out, cell_generators={rk2_can: ("screened",)},
        )
        self.assertTrue(rk2_verdicts[rk2_can].exploratory_supported)
        rk2_lead = lgr_read.select_discovery_leads(rk2_verdicts)[0]

        rep_218 = [
            lgr_read.SeedOutcome(
                o.cell, o.generator, o.regime, o.seed + 10, o.fold_sha256, o.status,
                mse=o.mse, ratio=o.ratio, share=o.share, heldout_sha256=o.heldout_sha256,
                sample_size=218,
            )
            for o in disc_out_218
        ]
        rep_rk2 = [
            lgr_read.SeedOutcome(
                o.cell, o.generator, o.regime, o.seed + 10, o.fold_sha256, o.status,
                mse=o.mse, ratio=o.ratio, share=o.share, heldout_sha256=o.heldout_sha256,
                draw=o.draw,
            )
            for o in rk2_disc_out
        ]
        eff_sha = lgr_read.effects_sha256(lgr_read.build_a4_effect_list())
        with tempfile.TemporaryDirectory() as tmp:
            sdir = Path(tmp) / "bblock_rk2_leads"
            sealed = lgr_read.seal_lead_list(
                sdir,
                (cell_lead, rk2_lead),
                effects_sha256=eff_sha,
                discovery_bundle_digests={"PkgH": "a" * 64, "PkgJ": "b" * 64},
            )
            rep = lgr_read.evaluate_replication(
                sdir,
                expected_sha256=sealed.lead_list_sha256,
                evidence=lgr_read.ReplicationEvidence(cell_outcomes=[*rep_218, *rep_rk2]),
            )
            by_id = {r.lead_id: r for r in rep.cell_results}
            self.assertEqual(by_id[cell_lead.lead_id].status, "gates_replicated")
            self.assertEqual(by_id[rk2_lead.lead_id].status, "gates_replicated")

            # Pre-aggregated rk2 outcome with neither draw IDs nor explicit n_draws_observed must fail replication.
            pre_agg_rk2 = [
                lgr_read.SeedOutcome(
                    o.cell, o.generator, o.regime, o.seed, o.fold_sha256, o.status,
                    mse=o.mse, ratio=o.ratio, share=o.share, heldout_sha256=o.heldout_sha256,
                )
                for o in rep_rk2
                if o.cell == g00_can or o.draw == 0
            ]
            rep_no_draws = lgr_read.evaluate_replication(
                sdir,
                expected_sha256=sealed.lead_list_sha256,
                evidence=lgr_read.ReplicationEvidence(cell_outcomes=[*rep_218, *pre_agg_rk2]),
            )
            by_id_nd = {r.lead_id: r for r in rep_no_draws.cell_results}
            self.assertEqual(by_id_nd[rk2_lead.lead_id].status, "gates_not_replicated")

    def test_replication_fold_mismatch_retains_lead_and_holm_family_size(self) -> None:
        # Sol HIGH 8 / Opus M5: one fold_mismatch lead in replication does not abort Holm;
        # it stays in the family with diagnostic status and p=1.0 so m is preserved.
        effects = lgr_read.build_a4_effect_list(generators=("screened",), regimes=("moderate",))
        e1 = next(e for e in effects if e.family == "graph")
        e2 = next(
            e for e in effects
            if e.family == "arch"
            and {e.cell_a_canonical, e.cell_b_canonical}.isdisjoint({e1.cell_a_canonical, e1.cell_b_canonical})
        )
        leads = tuple(
            lgr_read.LeadSpec(
                lead_id=ef.effect_id,
                kind="effect",
                family=ef.family,
                cell=ef.cell_a_canonical,
                comparator=ef.cell_b_canonical,
                generator=ef.generator,
                regime=ef.regime,
                response=ef.response,
                expected_sign=1,
                discovery_estimate=0.5,
                discovery_ci_low=0.3,
                discovery_ci_high=0.7,
                fit_key_support=lgr_read.effect_fit_key_support(
                    ef.cell_a_canonical, ef.cell_b_canonical, ef.generator, ef.regime
                ),
            )
            for ef in (e1, e2)
        )
        # e2 deltas chosen so one-sided p ~ 0.03 (between 0.025 and 0.05): passes at m=1, fails at m=2!
        e2_deltas = (0.4, -0.2, 0.3, 0.1, 0.45, -0.15, 0.2, 0.25, -0.05, 0.15)
        rep_out: list[lgr_read.SeedOutcome] = []
        for idx, s in enumerate(lgr_read.REPLICATION_SEEDS):
            hh = f"hh_{s}"
            # e1 has fold_mismatch on seed 21.
            rep_out.append(
                lgr_read.SeedOutcome(
                    e1.cell_a_canonical, e1.generator, e1.regime, s,
                    f"fa_{s}" if s == 21 else f"f_{s}", "ok", mse=0.5, heldout_sha256=hh,
                )
            )
            rep_out.append(
                lgr_read.SeedOutcome(
                    e1.cell_b_canonical, e1.generator, e1.regime, s,
                    f"fb_{s}" if s == 21 else f"f_{s}", "ok", mse=1.0, heldout_sha256=hh,
                )
            )
            rep_out.append(
                lgr_read.SeedOutcome(
                    e2.cell_a_canonical, e2.generator, e2.regime, s,
                    f"f_{s}", "ok", mse=1.0 - e2_deltas[idx], heldout_sha256=hh,
                )
            )
            rep_out.append(
                lgr_read.SeedOutcome(
                    e2.cell_b_canonical, e2.generator, e2.regime, s,
                    f"f_{s}", "ok", mse=1.0, heldout_sha256=hh,
                )
            )
        eff_sha = lgr_read.effects_sha256(lgr_read.build_a4_effect_list())
        with tempfile.TemporaryDirectory() as tmp:
            sdir = Path(tmp) / "holm_mm"
            sealed = lgr_read.seal_lead_list(
                sdir,
                leads,
                effects_sha256=eff_sha,
                discovery_bundle_digests={"PkgH": "a" * 64, "PkgJ": "b" * 64},
            )
            rep = lgr_read.evaluate_replication(
                sdir,
                expected_sha256=sealed.lead_list_sha256,
                evidence=lgr_read.ReplicationEvidence(effect_outcomes=rep_out),
            )
            by_id = {r.lead_id: r for r in rep.effect_results}
            self.assertEqual(len(rep.effect_results), 2)
            self.assertEqual(by_id[e1.effect_id].status, "fold_mismatch")
            self.assertEqual(by_id[e1.effect_id].p_value, 1.0)
            self.assertEqual(by_id[e1.effect_id].p_adjusted, 1.0)
            self.assertGreater(by_id[e2.effect_id].p_value, 0.025)
            self.assertLess(by_id[e2.effect_id].p_value, 0.05)
            self.assertAlmostEqual(by_id[e2.effect_id].p_adjusted, 2.0 * by_id[e2.effect_id].p_value, places=12)
            self.assertEqual(by_id[e2.effect_id].status, "not_replicated")

            # When e2 has very small p (< 0.001), e2 STILL replicates despite e1's fold_mismatch!
            rep_out_strong = [
                lgr_read.SeedOutcome(
                    o.cell, o.generator, o.regime, o.seed, o.fold_sha256, o.status,
                    mse=0.5 if o.cell == e2.cell_a_canonical else o.mse,
                    heldout_sha256=o.heldout_sha256,
                )
                for o in rep_out
            ]
            rep2 = lgr_read.evaluate_replication(
                sdir,
                expected_sha256=sealed.lead_list_sha256,
                evidence=lgr_read.ReplicationEvidence(effect_outcomes=rep_out_strong),
            )
            by_id2 = {r.lead_id: r for r in rep2.effect_results}
            self.assertEqual(by_id2[e1.effect_id].status, "fold_mismatch")
            self.assertEqual(by_id2[e2.effect_id].status, "replicated")

    def test_gatv2_ea_only_does_not_establish_scorer_specific_support(self) -> None:
        # Astra HIGH 3: when only EA=e1 helps (gv2 with EA=e1 beats mean and none, while
        # gv2 with EA=e0 ties mean), scorer-specific gatv2_supported MUST be False in both
        # discovery and replication, and the joint win is labelled with changed settings (SC, EA).
        by_eid = {
            e.effect_id: e
            for e in lgr_read.build_a4_effect_list(generators=("screened",), regimes=("moderate",))
        }
        e1_mean = by_eid["PkgJ:gatv2:A11.G=c.pr.a0.e1.gv2_vs_mean:screened:moderate"]
        e1_none = by_eid["PkgJ:gatv2:A11.G=c.pr.a0.e1.gv2_vs_none:screened:moderate"]
        e0_mean = by_eid["PkgJ:gatv2:A11.G=c.pr.a0.e0.gv2_vs_mean:screened:moderate"]
        e0_none = by_eid["PkgJ:gatv2:A11.G=c.pr.a0.e0.gv2_vs_none:screened:moderate"]
        g00_can = lgr.canonical_string(lgr.V1)

        def _build_ea_only_outcomes(seeds: tuple[int, ...]) -> list[lgr_read.SeedOutcome]:
            cell_mses = {
                e1_mean.cell_a_canonical: 0.60,  # EA=e1 helps!
                e0_mean.cell_a_canonical: 1.00,  # SC=gv2 alone ties SC=mean!
                e0_mean.cell_b_canonical: 1.00,  # SC=mean (AB=a0, EA=e0)
                e0_none.cell_b_canonical: 1.00,  # G=none
                g00_can: 1.00,
            }
            out: list[lgr_read.SeedOutcome] = []
            for s in seeds:
                for reg in lgr.REGIMES:
                    fh, hh = f"f_gv_{reg}_{s}", f"h_gv_{reg}_{s}"
                    for can, mm in cell_mses.items():
                        mv = mm if reg == "moderate" else 1.01
                        out.append(
                            lgr_read.SeedOutcome(
                                can, "screened", reg, s, fh, "ok", mse=mv, ratio=mv,
                                share=None if reg == "noise" else 0.40, heldout_sha256=hh,
                            )
                        )
            return out

        disc_out = _build_ea_only_outcomes(lgr_read.CONFIRM_SEEDS)
        verdicts = lgr_read.evaluate_exploratory_verdicts(
            disc_out,
            cell_generators={
                e1_mean.cell_a_canonical: ("screened",),
                e0_mean.cell_a_canonical: ("screened",),
            },
            control_for_generator={"screened": g00_can},
        )
        ev = lgr_read.evaluate_frozen_effects((e1_mean, e1_none, e0_mean, e0_none), disc_out)
        leads = lgr_read.select_discovery_leads(verdicts, effect_results=ev)
        eff_lead_ids = {ld.lead_id for ld in leads if ld.kind == "effect"}
        self.assertEqual(eff_lead_ids, {e1_mean.effect_id, e1_none.effect_id})

        # Scorer-specific support MUST be False in discovery!
        self.assertFalse(lgr_read.gatv2_supported(leads, "A11", "screened", "c"))
        disc_jc = {d.spec.criterion_id: d for d in lgr_read.evaluate_joint_criteria_discovery(leads)}
        joint_e1 = disc_jc["gatv2_joint(SC+EA):A11:screened:c:pr.a0.e1"]
        self.assertTrue(joint_e1.supported)
        self.assertFalse(joint_e1.spec.scorer_specific)
        self.assertEqual(joint_e1.spec.changed_settings, ("SC", "EA"))

        # Same in replication!
        rep_out = _build_ea_only_outcomes(lgr_read.REPLICATION_SEEDS)
        with tempfile.TemporaryDirectory() as tmp:
            sdir = Path(tmp) / "gv2_ea_only"
            sealed = lgr_read.seal_lead_list(
                sdir,
                tuple(ld for ld in leads if ld.kind == "effect"),
                effects_sha256=lgr_read.effects_sha256(lgr_read.build_a4_effect_list()),
                discovery_bundle_digests={"PkgH": "a" * 64, "PkgJ": "b" * 64},
            )
            rep = lgr_read.evaluate_replication(
                sdir,
                expected_sha256=sealed.lead_list_sha256,
                evidence=lgr_read.ReplicationEvidence(effect_outcomes=rep_out),
            )
            self.assertEqual(rep.n_effects_replicated, 2)
            self.assertFalse(lgr_read.gatv2_supported(rep, "A11", "screened", "c"))
            rep_jc = {d.spec.criterion_id: d for d in rep.joint_criteria}
            self.assertTrue(rep_jc["gatv2_joint(SC+EA):A11:screened:c:pr.a0.e1"].supported)
            self.assertFalse(rep_jc["gatv2_supported:A11:screened:c:pr.a0.e0"].supported)

    def test_verify_lead_list_rejects_wrong_expected_sign(self) -> None:
        # Sol HIGH 4: verify_lead_list_against_frozen_effects must enforce expected_sign == +1.
        eff = next(
            e for e in lgr_read.build_a4_effect_list(generators=("screened",), regimes=("moderate",))
            if e.family == "graph"
        )
        bad_sign_lead = lgr_read.LeadSpec(
            lead_id=eff.effect_id,
            kind="effect",
            family=eff.family,
            cell=eff.cell_a_canonical,
            comparator=eff.cell_b_canonical,
            generator=eff.generator,
            regime=eff.regime,
            response=eff.response,
            expected_sign=-1,
            discovery_estimate=0.2,
            discovery_ci_low=0.1,
            discovery_ci_high=0.3,
            sample_size_a=eff.cell_a_sample_size,
            sample_size_b=eff.cell_b_sample_size,
            fit_key_support=lgr_read.effect_fit_key_support(
                eff.cell_a_canonical, eff.cell_b_canonical, eff.generator, eff.regime,
                sample_sizes=(eff.cell_a_sample_size, eff.cell_b_sample_size),
            ),
        )
        eff_sha = lgr_read.effects_sha256(lgr_read.build_a4_effect_list())
        with tempfile.TemporaryDirectory() as tmp:
            sdir = Path(tmp) / "bad_sign"
            sealed = lgr_read.seal_lead_list(
                sdir,
                (bad_sign_lead,),
                effects_sha256=eff_sha,
                discovery_bundle_digests={"PkgH": "a" * 64, "PkgJ": "b" * 64},
            )
            with self.assertRaisesRegex(lgr_read.LeadListError, "expected_sign"):
                lgr_read.verify_lead_list_against_frozen_effects(sealed, expected_effects_sha256=eff_sha)


if __name__ == "__main__":
    unittest.main()
