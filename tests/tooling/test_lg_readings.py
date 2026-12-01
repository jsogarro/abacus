"""Tests for A3/A4 readings, Package H/J tables, exploratory verdicts, and lead analysis."""

from __future__ import annotations

import math
from pathlib import Path
import sys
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

        small = lgr_read.summarize_paired_deltas([0.1, 0.2])
        self.assertEqual(small.status, "not_evaluable")
        self.assertEqual(small.k, 2)
        self.assertIsNone(small.ci_low)
        self.assertIsNone(small.ci_high)

    def test_tie_hand_computed_and_all_tied(self) -> None:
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
        # mse_cell_all = (0+0+1+1)/4 = 0.5, mse_comp_all = (0+0+9+1)/4 = 2.5 -> delta_all = -2.0
        # mse_cell_diff = (1+1)/2 = 1.0, mse_comp_diff = (9+1)/2 = 5.0 -> delta_diff = -4.0
        self.assertAlmostEqual(res.delta_all, -2.0, places=12)
        self.assertAlmostEqual(res.delta_diff, -4.0, places=12)

        all_tied = lgr_read.compute_tie_reading(y, pred_comp, pred_comp.copy())
        self.assertEqual(all_tied.status, "not_evaluable_all_tied")
        self.assertEqual(all_tied.n_tied, 4)
        self.assertEqual(all_tied.n_diff, 0)
        self.assertEqual(all_tied.delta_all, 0.0)
        self.assertIsNone(all_tied.delta_diff)

    def test_comb50_and_arm5_credit_and_availability(self) -> None:
        y = np.array([0.0, 0.0, 0.0, 0.0], dtype=np.float64)
        pred_ctrl = np.array([2.0, -2.0, 2.0, -2.0], dtype=np.float64)
        # Cell has opposite error to control -> 50:50 comb has 0 error.
        pred_cell = np.array([-2.0, 2.0, -2.0, 2.0], dtype=np.float64)
        # Arm 5 twin matches control -> 50:50 comb has error 2^2 = 4.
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

        # When Arm 5 twin beats or ties cell combination, edges do not get credit.
        res_no_credit = lgr_read.compute_comb50_reading(
            y, pred_ctrl, pred_ctrl, pred_arm5_twin=pred_cell
        )
        self.assertFalse(res_no_credit.edges_get_credit)
        self.assertAlmostEqual(res_no_credit.delta_vs_arm5, 4.0, places=12)

        # Missing Arm 5 twin reports not_run (availability decided by twin key).
        res_not_run = lgr_read.compute_comb50_reading(y, pred_cell, pred_ctrl)
        self.assertEqual(res_not_run.arm5_status, "not_run")
        self.assertIsNone(res_not_run.mse_comb_arm5)
        self.assertIsNone(res_not_run.edges_get_credit)

    def test_enc_weight(self) -> None:
        comp = np.array([1.0, 2.0, 3.0, 4.0, 5.0], dtype=np.float64)
        cell = np.array([2.0, 0.5, 5.5, 3.0, 8.0], dtype=np.float64)
        for lam in (0.0, 0.5, 1.0):
            y = (1.0 - lam) * comp + lam * cell
            res = lgr_read.compute_enc_reading(y, cell, comp)
            self.assertEqual(res.status, "ok")
            self.assertAlmostEqual(res.lambda_hat, lam, places=12)

        all_tied = lgr_read.compute_enc_reading(comp, comp.copy(), comp)
        self.assertEqual(all_tied.status, "not_evaluable_all_tied")
        self.assertIsNone(all_tied.lambda_hat)

        missing = lgr_read.compute_enc_reading(comp, cell, None)
        self.assertEqual(missing.status, "not_run")
        self.assertIsNone(missing.lambda_hat)

    def test_random_draw_aggregation_one_tied_draw(self) -> None:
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
            agg_comb.mse_comb,
            sum(c.mse_comb for c in comb_draws) / 3.0,
            places=12,
        )
        self.assertAlmostEqual(
            agg_comb.mse_comb_arm5,
            sum(float(c.mse_comb_arm5) for c in comb_draws) / 3.0,
            places=12,
        )
        # Distinct draw payloads yield distinct per-draw MSEs (swapping draws changes per-draw rows).
        self.assertNotAlmostEqual(comb_draws[0].mse_comb, comb_draws[2].mse_comb, places=4)


class Group1ModelAndLinearReadingsTests(unittest.TestCase):
    """Group 1: cf.*, probe.pb.*, probe.e3.*, and closed-form L.* linear rows."""

    def test_cf_readings_match_e3_formula_and_fixed_alphas(self) -> None:
        rng = np.random.default_rng(7)
        n_tr, n_te, p = 30, 20, 4
        z_tr = rng.standard_normal((n_tr, p))
        z_te = rng.standard_normal((n_te, p))
        pred_head_tr = rng.standard_normal(n_tr)
        pred_head_te = rng.standard_normal(n_te)
        sd = 2.5
        true_w = np.array([1.2, -0.8, 0.5, 0.0])
        y_tr = pred_head_tr + sd * (z_tr @ true_w)
        y_te = pred_head_te + sd * (z_te @ true_w)

        readings = lgr_read.compute_cf_readings(
            lgr_read.CfInputs(
                z_train=z_tr,
                z_test=z_te,
                y_train=y_tr,
                y_test=y_te,
                pred_head_train=pred_head_tr,
                pred_head_test=pred_head_te,
                target_scale=sd,
                mse_ols_start=float(np.mean((y_te - pred_head_te) ** 2)),
                mse_oracle=0.0,
                regime="moderate",
            )
        )
        self.assertEqual(tuple(readings.keys()), ("cf.loo", "cf.1e-4", "cf.1e-1", "cf.1e2"))
        self.assertAlmostEqual(readings["cf.1e-4"].selected_alpha, 1e-4, places=15)
        self.assertAlmostEqual(readings["cf.1e-1"].selected_alpha, 1e-1, places=15)
        self.assertAlmostEqual(readings["cf.1e2"].selected_alpha, 1e2, places=15)

        # Direct reference check against d066_leakdown.fit_ridge_loocv (E3 target).
        g_target = (y_tr - pred_head_tr) / sd
        ref = leak.fit_ridge_loocv(z_tr, g_target, z_te, alphas=leak.RIDGE_ALPHAS)
        expected_pred = pred_head_te + sd * ref.pred_test
        np.testing.assert_allclose(readings["cf.loo"].pred_test, expected_pred, rtol=1e-12, atol=1e-12)
        self.assertAlmostEqual(readings["cf.loo"].selected_alpha, ref.selected_alpha, places=15)
        # Near-noiseless linear target => cf.1e-4 beats cf.1e2 decisively.
        self.assertLess(readings["cf.1e-4"].mse, readings["cf.1e2"].mse)

        # Held-out test target must never leak into fitted ridge alpha.
        readings_alt = lgr_read.compute_cf_readings(
            lgr_read.CfInputs(
                z_train=z_tr,
                z_test=z_te,
                y_train=y_tr,
                y_test=y_te + 999.0,
                pred_head_train=pred_head_tr,
                pred_head_test=pred_head_te,
                target_scale=sd,
            )
        )
        self.assertEqual(readings["cf.loo"].selected_alpha, readings_alt["cf.loo"].selected_alpha)
        np.testing.assert_array_equal(readings["cf.loo"].pred_test, readings_alt["cf.loo"].pred_test)

    def test_probe_pb_and_e3_ordering_and_hand_computed_share(self) -> None:
        rng = np.random.default_rng(13)
        n_tr, n_te = 40, 25
        ols_tr = rng.standard_normal(n_tr)
        ols_te = rng.standard_normal(n_te)
        head_tr = ols_tr + 0.1
        head_te = ols_te + 0.1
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
        pred_model = head_te + 0.5 * signal_te

        probes = lgr_read.compute_probe_readings(
            lgr_read.ProbeInputs(
                stages_train={"h0": h0_tr, "h2": h2_tr},
                stages_test={"h0": h0_te, "h2": h2_te},
                y_train=y_tr,
                y_test=y_te,
                pred_ols_start_train=ols_tr,
                pred_ols_start_test=ols_te,
                pred_head_train=head_tr,
                pred_head_test=head_te,
                pred_model_test=pred_model,
                target_scale=sd,
                mse_oracle=float(np.mean((y_te - pred_oracle) ** 2)),
                regime="strong",
            )
        )
        # Q10: summaries lead with probe.pb before probe.e3.
        self.assertEqual(
            tuple(probes.keys()),
            ("probe.pb.h0", "probe.pb.h2", "probe.e3.h0", "probe.e3.h2"),
        )
        # h2 linearly generates the full signal -> probe.pb.h2 closes nearly 100% of OLS->oracle gap.
        pb_h2 = probes["probe.pb.h2"]
        mse_ols = float(np.mean((y_te - ols_te) ** 2))
        self.assertAlmostEqual(pb_h2.ratio_vs_ols_start, pb_h2.mse / mse_ols, places=12)
        expected_share = paired.recoverable_share(mse_ols, pb_h2.mse, 0.0)
        self.assertAlmostEqual(pb_h2.share, expected_share, places=12)
        self.assertGreater(pb_h2.share, 0.999)

        # probe.e3.h2 measures MSE ratio to the trained network's forecast.
        e3_h2 = probes["probe.e3.h2"]
        mse_model = float(np.mean((y_te - pred_model) ** 2))
        self.assertAlmostEqual(e3_h2.ratio_vs_model, e3_h2.mse / mse_model, places=12)
        self.assertLess(e3_h2.ratio_vs_model, 0.01)

    def test_linear_par_rand_all_and_empty_neighbors(self) -> None:
        rng = np.random.default_rng(21)
        b_tr, n_te, n_lags, n_nodes = 35, 30, 5, 6
        x_tr = rng.standard_normal((b_tr, n_lags, n_nodes, 2))
        x_te = rng.standard_normal((n_te, n_lags, n_nodes, 2))
        f_tr = rng.standard_normal((b_tr, 2))
        f_te = rng.standard_normal((n_te, 2))
        # Planted signal on node 1 last lag.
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

        # Empty neighbors: forecast equals OLS start bit for bit, c == 0.
        par_empty = lgr_read.fit_linear_par_row(fold_data, (), row_name="L.par.c")
        self.assertEqual(par_empty.c, 0.0)
        np.testing.assert_array_equal(par_empty.pred_test, par_empty.pred_ols_start)

        # L.all uses all nodes 1..N-1.
        all_row = lgr_read.fit_linear_all_row(fold_data)
        self.assertEqual(all_row.row_name, "L.all")
        self.assertEqual(all_row.neighbor_nodes, (1, 2, 3, 4, 5))
        self.assertLess(all_row.ratio_vs_ols, 0.5)

        # L.rand averages per-draw losses (not loss of averaged forecast).
        draw_sets = ((1, 2), (2, 3), (3, 4))
        rand_row = lgr_read.fit_linear_rand_row(fold_data, draw_sets)
        self.assertEqual(rand_row.row_name, "L.rand")
        self.assertEqual(len(rand_row.draw_rows), 3)
        expected_mean_mse = sum(r.mse for r in rand_row.draw_rows) / 3.0
        self.assertAlmostEqual(rand_row.mse, expected_mean_mse, places=12)
        ens_pred = sum(r.pred_test for r in rand_row.draw_rows) / 3.0
        ens_mse = float(np.mean((y_te - ens_pred) ** 2))
        self.assertNotAlmostEqual(rand_row.mse, ens_mse, places=3)

    def test_linear_two_stage_recovers_mediated_signal(self) -> None:
        rng = np.random.default_rng(31)
        b_tr, n_te, n_lags, n_nodes = 50, 40, 4, 7
        x_tr = rng.standard_normal((b_tr, n_lags, n_nodes, 2))
        x_te = rng.standard_normal((n_te, n_lags, n_nodes, 2))
        # Mediated two-hop: G1 (node 4) -> P1 (node 1), G2 (node 5) -> P2 (node 2), P1+P2 -> CPI.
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
        self.assertLess(res.ratio_vs_ols, 0.05)
        self.assertGreater(res.share, 0.95)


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


if __name__ == "__main__":
    unittest.main()
