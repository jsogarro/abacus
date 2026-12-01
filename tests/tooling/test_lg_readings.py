"""Tests for A3/A4 readings, Package H/J tables, exploratory verdicts, and lead analysis."""

from __future__ import annotations

import math
from pathlib import Path
import sys
import tempfile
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
import lg_synthetic as lgs  # noqa: E402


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

        # A4 4.2 test_package_twin_identity: AN=rjt/NE=n1/RN=r1 cell must resolve its own twin,
        # never the base architecture's twin.
        for fac, val in (("AN", "rjt"), ("NE", "n1"), ("RN", "r1")):
            cell_lv = lgr.make_levels(E="l6", R="lin", G="t", **{fac: val})
            base_twin_can = lgr.canonical_string(lgr.make_levels(E="l6", R="lin", G="zero"))
            own_twin_can = lgr_read.arm5_twin_canonical(cell_lv)
            self.assertNotEqual(own_twin_can, base_twin_can)
            # Substituting base twin's canonical ID for this cell must fail.
            with self.assertRaises(ValueError):
                lgr_read.compute_comb50_for_cell(
                    cell_lv,
                    y,
                    pred_cell,
                    pred_ctrl,
                    twin_canonical=base_twin_can,
                    pred_arm5_twin=pred_arm5,
                )
            ok_twin = lgr_read.compute_comb50_for_cell(
                cell_lv,
                y,
                pred_cell,
                pred_ctrl,
                twin_canonical=own_twin_can,
                pred_arm5_twin=pred_arm5,
            )
            self.assertEqual(ok_twin.arm5_status, "ok")
            self.assertTrue(ok_twin.edges_get_credit)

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
            fold_data, (), row_name="L.par.c", inner_neighbor_nodes=((), (), (), (), ())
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

    def test_linear_two_stage_mediated_and_real_twohop_fold(self) -> None:
        rng = np.random.default_rng(31)
        b_tr, n_te, n_lags, n_nodes = 50, 40, 4, 7
        x_tr = rng.standard_normal((b_tr, n_lags, n_nodes, 2))
        x_te = rng.standard_normal((n_te, n_lags, n_nodes, 2))
        x_tr[:, -1, 1, 0] = 1.5 * x_tr[:, -1, 4, 0] + 0.05 * rng.standard_normal(b_tr)
        x_te[:, -1, 1, 0] = 1.5 * x_te[:, -1, 4, 0] + 0.05 * rng.standard_normal(n_te)
        x_tr[:, -1, 2, 0] = -1.2 * x_tr[:, -1, 5, 0] + 0.05 * rng.standard_normal(b_tr)
        x_te[:, -1, 2, 0] = -1.2 * x_te[:, -1, 5, 0] + 0.05 * rng.standard_normal(n_te)
        f_tr = rng.standard_normal((b_tr, 2))
        f_te = rng.standard_normal((n_te, 2))
        y_tr = 0.4 * f_tr[:, 0] + 2.0 * x_tr[:, -1, 1, 0] + 1.5 * x_tr[:, -1, 2, 0]
        y_te = 0.4 * f_te[:, 0] + 2.0 * x_te[:, -1, 1, 0] + 1.5 * x_te[:, -1, 2, 0]

        fold_data = lgr_read.LinearFoldArrays(
            x_train=x_tr,
            x_test=x_te,
            f_train=f_tr,
            f_test=f_te,
            y_train=y_tr,
            y_test=y_te,
            pred_oracle=y_te.copy(),
            regime="strong",
        )
        res = lgr_read.fit_linear_two_stage_row(fold_data, {1: (4,), 2: (5,), 3: (6,)})
        self.assertEqual(res.row_name, "L.2stage")
        self.assertLess(res.ratio_vs_ols, 0.1)
        self.assertGreater(res.share, 0.9)

        # On the actual make_two_hop_fold (P1-P3 are iid N(0,1)), Stage 1 has zero population
        # slope on P so L.2stage stays finite and near OLS start (does not leak held-out rows).
        twohop = lgs.make_two_hop_fold(5, "strong", n_train=24, n_test=12)
        th_arrays = lgr_read.LinearFoldArrays(
            x_train=twohop.x_train.numpy(),
            x_test=twohop.x_test.numpy(),
            f_train=twohop.f_train,
            f_test=twohop.f_test,
            y_train=twohop.y_train,
            y_test=twohop.y_test,
            pred_oracle=lgs.oracle_predict(twohop),
            regime="strong",
        )
        res_th = lgr_read.fit_linear_two_stage_row(th_arrays, {1: (4,), 2: (5,), 3: (6,)})
        self.assertTrue(math.isfinite(res_th.mse))
        self.assertTrue(math.isfinite(res_th.ratio_vs_ols))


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

    def test_a4_rev2_frozen_effects_families_artifact_and_evaluation(self) -> None:
        effects = lgr_read.build_a4_effect_list(
            generators=("screened", "twohop"), regimes=("moderate",)
        )
        families = {e.family for e in effects}
        self.assertEqual(
            families, {"loo", "aoi", "h_variant", "arch", "graph", "attn", "var", "size"}
        )
        ids = {e.effect_id for e in effects}
        self.assertEqual(len(ids), len(effects))

        # Verify A4 4.8.2 exact endpoint conventions:
        # 1. H loo G is labelled G+N+B with A=H*, B=H*-G.
        self.assertIn("PkgH:loo:G+N+B:screened:moderate", ids)
        # 2. H variants include H*.E=dir, H24.xs, H24.xr against H*.
        self.assertIn("PkgH:h_variant:H*.E=dir_vs_H*:screened:moderate", ids)
        self.assertIn("PkgH:h_variant:H24.xs_vs_H*:screened:moderate", ids)
        self.assertIn("PkgH:h_variant:H24.xr_vs_H*:screened:moderate", ids)
        # 3. J arch: A10/A01/A11 against v1 at same G (no A11_vs_A10).
        arch_effects = [e for e in effects if e.family == "arch"]
        self.assertTrue(all(e.cell_b_name.startswith("v1.G=") for e in arch_effects))
        # 4. J graph: EVERY applicable G != c as A against c as B (including m, q, none, zero, rand, rk2, rk3).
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
        # 5. J attn: every cell against A11.G={g}.pr.a0.gat.e0; Stage 1 before Stage 2 (EA=e1).
        attn_scr = [e for e in effects if e.family == "attn" and e.generator == "screened"]
        self.assertTrue(
            all(e.cell_b_name in ("A11.G=c.pr.a0.gat.e0", "A11.G=t.pr.a0.gat.e0") for e in attn_scr)
        )
        attn_stages = [e.analysis_stage for e in attn_scr]
        self.assertEqual(attn_stages, sorted(attn_stages))
        self.assertIn(1, attn_stages)
        self.assertIn(2, attn_stages)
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
        # All effects share weight_a=+1, weight_b=-1, direction=mse_b_minus_mse_a_gt_0, response=held_out_mse.
        self.assertTrue(all(e.weight_a == 1.0 and e.weight_b == -1.0 for e in effects))
        self.assertTrue(all(e.direction == "mse_b_minus_mse_a_gt_0" for e in effects))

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

        # Evaluate frozen effects: delta = MSE(B) - MSE(A) > 0 means A helps.
        target_eff = [e for e in effects if e.effect_id == "PkgJ:graph:A11.G=t_vs_c:twohop:moderate"][0]
        ea_two = [
            e
            for e in effects
            if e.effect_id == "PkgJ:attn:A11.G=t.pr.a0.gat.e1_vs_base:twohop:moderate"
        ][0]
        seeds = lgr_read.CONFIRM_SEEDS
        outcomes = []
        preds = {}
        y_vec = np.zeros(4, dtype=np.float64)
        for s in seeds:
            fhash = f"ftwo_{s}"
            outcomes.append(
                lgr_read.SeedOutcome(target_eff.cell_a_canonical, "twohop", "moderate", s, fhash, "ok", mse=0.80)
            )
            outcomes.append(
                lgr_read.SeedOutcome(target_eff.cell_b_canonical, "twohop", "moderate", s, fhash, "ok", mse=0.95)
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
        # MSE(B) - MSE(A) = 0.95 - 0.80 = +0.15 > 0 (A helps!).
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
            generator="screened",
            regime="moderate",
            sample_size_a=218,
            sample_size_b=109,
            metric="mse",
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
                generator="screened",
                regime="moderate",
                sample_size_a=218,
                sample_size_b=109,
            )

        # screened rows passed under generator='known1hop' must be rejected (no spoofing exception).
        with self.assertRaises(ValueError):
            lgr_read.pair_cross_size_outcomes(
                rows_bad,
                rows_b109,
                generator="known1hop",
                regime="moderate",
                sample_size_a=218,
                sample_size_b=109,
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
            generator="known1hop",
            regime="moderate",
            sample_size_a=218,
            sample_size_b=109,
            metric="mse",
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
    ) -> list[lgr_read.SeedOutcome]:
        out: list[lgr_read.SeedOutcome] = []
        for gen in generators:
            for reg in ("noise", "moderate", "strong"):
                for s in seeds:
                    fhash = f"f_{gen}_{reg}_{s}"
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
                        lgr_read.SeedOutcome(cell, gen, reg, s, fhash, "ok", mse=c_rat, ratio=c_rat, share=c_sh)
                    )
                    out.append(
                        lgr_read.SeedOutcome(ctrl, gen, reg, s, fhash, "ok", mse=k_rat, ratio=k_rat, share=k_sh)
                    )
        return out

    def test_exploratory_verdict_1035_beside_102_and_seed_set_binding(self) -> None:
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
        # Legacy N1 (<= 1.02) is reported beside 1.035 and fails here.
        self.assertEqual(v.legacy_gates["N1"], "fail")
        self.assertEqual(v.legacy_gates["N2"], "pass")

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

    def test_lead_selection_and_xn_guard(self) -> None:
        # Cell H* is exploratory_supported on screened, fails X-N on nonlin.
        scr_ok = self._make_cell_and_ctrl_outcomes(
            "H*", "G00", ("screened",), lgr_read.CONFIRM_SEEDS, noise_ratio=1.03, ctrl_noise_ratio=1.025
        )
        nl_fail_xn = self._make_cell_and_ctrl_outcomes(
            "H*", "G00", ("nonlin",), lgr_read.CONFIRM_SEEDS, noise_ratio=1.05, ctrl_noise_ratio=1.02
        )
        verdicts = lgr_read.evaluate_exploratory_verdicts(
            [*scr_ok, *nl_fail_xn],
            cell_generators={"H*": ("screened", "nonlin")},
            control_for_generator={"screened": "G00", "nonlin": "G00"},
        )
        self.assertFalse(verdicts["H*"].exploratory_supported)
        self.assertEqual(verdicts["H*"].per_generator_gates["screened"]["X-N"], "pass")
        self.assertEqual(verdicts["H*"].per_generator_gates["nonlin"]["X-N"], "fail")

        # Helpful marginal on screened moderate (X-N pass -> selected),
        # helpful marginal on nonlin moderate (X-N fail -> rejected),
        # helpful marginal on screened strong (not moderate -> rejected).
        helpful_sum = lgr_read.summarize_paired_deltas([0.10, 0.11, 0.09, 0.12, 0.10, 0.11, 0.09, 0.10, 0.11, 0.10])
        null_sum = lgr_read.summarize_paired_deltas([-0.05, 0.05, -0.02, 0.02, 0.0, 0.01, -0.01, 0.03, -0.03, 0.0])
        loo_rows = (
            lgr_read.LooAoiRow("E", "E", "screened", "moderate", "H*", "H*-E", (), "v1", "v1+E", helpful_sum, null_sum, 0, 0, False),
            lgr_read.LooAoiRow("E", "E", "nonlin", "moderate", "H*", "H*-E", (), "v1", "v1+E", helpful_sum, null_sum, 0, 0, False),
            lgr_read.LooAoiRow("E", "E", "screened", "strong", "H*", "H*-E", (), "v1", "v1+E", helpful_sum, null_sum, 0, 0, False),
        )
        j_helpful_mse = lgr_read.summarize_paired_deltas([-0.10, -0.11, -0.09, -0.12, -0.10, -0.11, -0.09, -0.10, -0.11, -0.10])
        j_comps = (
            lgr_read.ComparisonResult(
                "primary_control:H*_vs_G00",
                "primary_control",
                1,
                "H*",
                "H*",
                "G00",
                "G00",
                "screened",
                "moderate",
                "mse",
                -1,
                j_helpful_mse,
                0,
            ),
        )
        leads = lgr_read.select_discovery_leads(
            verdicts, loo_aoi_rows=loo_rows, j_comparisons=j_comps
        )
        lead_ids = {ld.lead_id for ld in leads}
        self.assertEqual(lead_ids, {"loo:E:screened:moderate", "j_contrast:primary_control:H*_vs_G00:screened:moderate"})

    def test_holm_one_sided_05_step_down_and_sign_check(self) -> None:
        # Three frozen leads:
        # L1: strong positive in expected sign (+1) -> p << 0.05/3 -> replicated
        # L2: moderate positive -> p around 0.020 <= 0.05/2 = 0.025 -> replicated
        # L3: wrong sign (negative when expected +1) -> p > 0.5 -> not_replicated (never dropped)
        l1 = lgr_read.ReplicationInput("L1", lgr_read.REPLICATION_SEEDS, [0.50, 0.55, 0.48, 0.52, 0.51, 0.49, 0.53, 0.50, 0.52, 0.51], expected_sign=1)
        # Choose L2 with t ≈ 2.38, df=9 -> one-sided p ≈ 0.0206 (<= 0.025, > 0.0167).
        l2_base = np.array([-1.0, -0.7, -0.4, -0.2, 0.0, 0.2, 0.4, 0.6, 0.9, 1.2], dtype=np.float64)
        l2_base = (l2_base - l2_base.mean()) / l2_base.std(ddof=1)
        l2_vals = (2.38 / math.sqrt(10.0)) + l2_base
        l2 = lgr_read.ReplicationInput("L2", lgr_read.REPLICATION_SEEDS, l2_vals.tolist(), expected_sign=1)
        l3 = lgr_read.ReplicationInput("L3", lgr_read.REPLICATION_SEEDS, [-0.4, -0.5, -0.3, -0.45, -0.35, -0.42, -0.38, -0.41, -0.39, -0.44], expected_sign=1)

        holm = lgr_read.holm_one_sided_test((l1, l2, l3), alpha=0.05)
        by_id = {r.lead_id: r for r in holm}
        self.assertEqual(len(holm), 3)
        self.assertEqual(by_id["L1"].status, "replicated")
        self.assertEqual(by_id["L2"].status, "replicated")
        self.assertEqual(by_id["L3"].status, "not_replicated")
        self.assertGreater(by_id["L3"].p_value, 0.5)
        self.assertLessEqual(by_id["L2"].p_adjusted, 0.05)

        # Verify step-down stop: if L1 fails (p=0.03 > 0.05/3), L2 (p=0.035) cannot replicate either.
        l1_weak = lgr_read.ReplicationInput("L1", lgr_read.REPLICATION_SEEDS, ((2.15 / math.sqrt(10.0)) + l2_base).tolist(), expected_sign=1)
        l2_weak = lgr_read.ReplicationInput("L2", lgr_read.REPLICATION_SEEDS, ((2.05 / math.sqrt(10.0)) + l2_base).tolist(), expected_sign=1)
        holm_stop = lgr_read.holm_one_sided_test((l1_weak, l2_weak, l3), alpha=0.05)
        self.assertTrue(all(r.status == "not_replicated" for r in holm_stop))

    def test_sealed_lead_list_and_tamper_refusal(self) -> None:
        leads = (
            lgr_read.LeadSpec(
                lead_id="loo:E:screened:moderate",
                kind="loo",
                cell="H*",
                comparator="H*-E",
                generator="screened",
                regime="moderate",
                response="mse",
                expected_sign=1,
                discovery_estimate=0.10,
                discovery_ci_low=0.06,
                discovery_ci_high=0.14,
            ),
            lgr_read.LeadSpec(
                lead_id="j_contrast:A11_vs_G00:screened:moderate",
                kind="j_contrast",
                cell="A11",
                comparator="G00",
                generator="screened",
                regime="moderate",
                response="mse",
                expected_sign=-1,
                discovery_estimate=-0.12,
                discovery_ci_low=-0.16,
                discovery_ci_high=-0.08,
            ),
        )
        rep_obs = {
            "loo:E:screened:moderate": lgr_read.ReplicationInput(
                "loo:E:screened:moderate",
                lgr_read.REPLICATION_SEEDS,
                [0.12, 0.10, 0.11, 0.09, 0.13, 0.11, 0.10, 0.12, 0.11, 0.10],
                expected_sign=1,
            ),
            "j_contrast:A11_vs_G00:screened:moderate": lgr_read.ReplicationInput(
                "j_contrast:A11_vs_G00:screened:moderate",
                lgr_read.REPLICATION_SEEDS,
                [0.02, 0.01, -0.01, 0.03, 0.00, 0.02, 0.01, -0.02, 0.01, 0.02],
                expected_sign=-1,
            ),
        }

        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            # Replication must refuse without a sealed lead list.
            with self.assertRaises(lgr_read.LeadListError):
                lgr_read.evaluate_replication(tdir / "missing", rep_obs)

            sealed_dir = tdir / "leads_sealed"
            sealed = lgr_read.seal_lead_list(
                sealed_dir,
                leads,
                source_bundle_sha256="a" * 64,
            )
            self.assertEqual(len(sealed.lead_list_sha256), 64)
            content_path = sealed_dir / f"lead_list.{sealed.lead_list_sha256}.json"
            self.assertTrue(content_path.is_file())

            # Valid sealed lead list executes replication and reports both leads (never dropped).
            report = lgr_read.evaluate_replication(
                sealed_dir, rep_obs, expected_sha256=sealed.lead_list_sha256
            )
            self.assertEqual(report.lead_list_sha256, sealed.lead_list_sha256)
            self.assertEqual(report.n_leads, 2)
            self.assertEqual(report.n_replicated, 1)
            self.assertEqual(report.n_not_replicated, 1)
            res_by_id = {r.lead_id: r for r in report.results}
            self.assertEqual(res_by_id["loo:E:screened:moderate"].status, "replicated")
            self.assertEqual(res_by_id["j_contrast:A11_vs_G00:screened:moderate"].status, "not_replicated")

            # Substituting a discovery seed into replication observations is refused.
            bad_rep = dict(rep_obs)
            bad_rep["loo:E:screened:moderate"] = lgr_read.ReplicationInput(
                "loo:E:screened:moderate",
                (11, *range(22, 31)),
                [0.12] * 10,
                expected_sign=1,
            )
            with self.assertRaises(lgr_read.LeadListError):
                lgr_read.evaluate_replication(sealed_dir, bad_rep)

            # Tampering with the sealed content-addressed lead list after sealing is refused!
            tampered_text = content_path.read_text(encoding="utf-8").replace("0.1", "0.9", 1)
            content_path.write_text(tampered_text, encoding="utf-8")
            with self.assertRaises(lgr_read.LeadListError):
                lgr_read.load_and_verify_lead_list(sealed_dir)
            with self.assertRaises(lgr_read.LeadListError):
                lgr_read.evaluate_replication(sealed_dir, rep_obs)

            # Even re-sealing to a different lead list is refused when checked against committed SHA-256!
            re_sealed_dir = tdir / "leads_resealed"
            lgr_read.seal_lead_list(
                re_sealed_dir,
                leads[:1],
                source_bundle_sha256="a" * 64,
            )
            with self.assertRaises(lgr_read.LeadListError):
                lgr_read.evaluate_replication(
                    re_sealed_dir, rep_obs, expected_sha256=sealed.lead_list_sha256
                )


if __name__ == "__main__":
    unittest.main()
