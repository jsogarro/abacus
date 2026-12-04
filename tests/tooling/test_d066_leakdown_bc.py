"""Amendment A Wave B+C tests: train-only ridge LOOCV, full-lag B1, FWL B0, stage probes, ranking, dynamics, C decomposition, A-prime parity, audit, and host launcher."""

from __future__ import annotations

import builtins
import contextlib
import csv
import dataclasses
import io
import json
import math
import os
from pathlib import Path
import sys
import tempfile
import threading
import unittest
from unittest import mock

import numpy as np
import torch
from torch.nn import functional

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT / "scripts" / "diagnostics"))
import d066_bc_launch as bc_launch  # noqa: E402
import d066_leakdown as bc  # noqa: E402
import d066_paired as paired  # noqa: E402
import d066_synthetic as syn  # noqa: E402

from abacus_core.model.ar_skip import skip_concat  # noqa: E402
from abacus_core.model.decoder import STGNN  # noqa: E402


@contextlib.contextmanager
def forbid_real_data():  # type: ignore[no-untyped-def]
    """Raise on any open() under data/ or verification/6a-*."""
    real_open = io.open

    def guarded(file: object, *args: object, **kwargs: object):  # type: ignore[no-untyped-def]
        if isinstance(file, (str, bytes, os.PathLike)):
            path = Path(os.fsdecode(file)).resolve()
            parts = path.relative_to(PROJECT).parts if path.is_relative_to(PROJECT) else ()
            if parts[:1] == ("data",) or (parts[:1] == ("verification",) and parts[1:2] and parts[1].startswith("6a-")):
                raise AssertionError(f"real data opened: {path}")
        return real_open(file, *args, **kwargs)  # type: ignore[arg-type]

    with mock.patch.object(builtins, "open", guarded), mock.patch.object(io, "open", guarded):
        yield


def _bruteforce_ridge_loocv(x_train: np.ndarray, y_train: np.ndarray, alpha: float) -> float:
    """Explicit n-fold LOO refitting on train-standardized X with unpenalized intercept."""
    x = np.asarray(x_train, dtype=np.float64)
    if x.ndim == 1:
        x = x[:, None]
    y = np.asarray(y_train, dtype=np.float64)
    mean = x.mean(axis=0)
    std = x.std(axis=0, ddof=0)
    z = np.zeros_like(x)
    nz = std > 0.0
    z[:, nz] = (x[:, nz] - mean[nz]) / std[nz]
    n, p = z.shape
    pen = np.diag([0.0] + [alpha] * p)
    sq_err = []
    for i in range(n):
        mask = np.ones(n, dtype=bool)
        mask[i] = False
        a_tr = np.column_stack([np.ones(n - 1), z[mask]])
        coef = np.linalg.solve(a_tr.T @ a_tr + pen, a_tr.T @ y[mask])
        pred_i = float(np.concatenate(([1.0], z[i])) @ coef)
        sq_err.append((y[i] - pred_i) ** 2)
    return float(np.mean(sq_err))


class RidgeProbeTests(unittest.TestCase):
    def test_analytic_loocv_matches_bruteforce_across_full_rank_rank_deficient_and_wide(self) -> None:
        rng = np.random.default_rng(7)
        y = rng.standard_normal(18)
        x_full = rng.standard_normal((18, 5))
        x_rank_def = np.column_stack([x_full[:, 0], x_full[:, 0] * 2.0, np.full(18, 3.5), x_full[:, 1]])
        x_wide = rng.standard_normal((10, 24))
        y_wide = rng.standard_normal(10)
        x_1d = rng.standard_normal((18, 1))
        for x_tr, y_tr in ((x_full, y), (x_rank_def, y), (x_wide, y_wide), (x_1d, y)):
            x_te = rng.standard_normal((7, x_tr.shape[1]))
            fit = bc.fit_ridge_loocv(x_tr, y_tr, x_te)
            self.assertEqual(tuple(fit.loo_mse_by_alpha.keys()), bc.RIDGE_ALPHAS)
            for alpha in bc.RIDGE_ALPHAS:
                expected = _bruteforce_ridge_loocv(x_tr, y_tr, alpha)
                with self.subTest(shape=x_tr.shape, alpha=alpha):
                    if x_tr.shape[1] > len(y_tr) and alpha == 0.0001:
                        # 1 - leverage is ~3.45e-6 here: LOO cancellation amplifies
                        # float64 rounding (observed error up to 1.92e-10).
                        self.assertAlmostEqual(fit.loo_mse_by_alpha[alpha], expected, delta=1e-9)
                    else:
                        self.assertAlmostEqual(fit.loo_mse_by_alpha[alpha], expected, places=10)
            best = min(bc.RIDGE_ALPHAS, key=lambda a: (fit.loo_mse_by_alpha[a], a))
            self.assertEqual(fit.selected_alpha, best)

    def test_zero_sd_columns_mapped_to_zero_and_exact_tie_picks_smallest_alpha(self) -> None:
        x_tr_zero = np.zeros((16, 1), dtype=np.float64)
        x_te_nonzero = np.linspace(-5.0, 5.0, 9, dtype=np.float64)[:, None]
        y_tr = np.linspace(1.0, 4.0, 16, dtype=np.float64)
        fit = bc.fit_ridge_loocv(x_tr_zero, y_tr, x_te_nonzero)
        self.assertEqual(fit.selected_alpha, 0.0001)
        np.testing.assert_allclose(fit.slopes, np.zeros(1), atol=1e-15)
        np.testing.assert_allclose(fit.pred_test, np.full(9, y_tr.mean()), atol=1e-14)

        rng = np.random.default_rng(11)
        x_tr_mix = np.column_stack([np.full(20, 7.0), rng.standard_normal(20)])
        x_te_mix = np.column_stack([rng.standard_normal(10) * 50.0, rng.standard_normal(10)])
        y_mix = 2.0 * x_tr_mix[:, 1] + 0.1 * rng.standard_normal(20)
        fit_mix = bc.fit_ridge_loocv(x_tr_mix, y_mix, x_te_mix)
        self.assertEqual(fit_mix.slopes[0], 0.0)
        self.assertTrue(np.isfinite(fit_mix.pred_test).all())
        x_te_perturbed = x_te_mix.copy()
        x_te_perturbed[:, 0] += 9999.0
        np.testing.assert_array_equal(fit_mix.pred_test, bc.fit_ridge_loocv(x_tr_mix, y_mix, x_te_perturbed).pred_test)

    def test_penalty_applies_to_slopes_only_not_intercept(self) -> None:
        rng = np.random.default_rng(13)
        x_tr = rng.standard_normal((25, 4))
        x_te = rng.standard_normal((12, 4))
        y_tr = 0.5 * x_tr[:, 0] + 0.3 * rng.standard_normal(25)
        shift = 1000.0
        a = bc.fit_ridge_loocv(x_tr, y_tr, x_te)
        b = bc.fit_ridge_loocv(x_tr, y_tr + shift, x_te)
        self.assertEqual(a.selected_alpha, b.selected_alpha)
        np.testing.assert_allclose(a.slopes, b.slopes, rtol=1e-10, atol=1e-10)
        self.assertAlmostEqual(b.intercept - a.intercept, shift, places=10)
        np.testing.assert_allclose(b.pred_test - a.pred_test, shift, rtol=1e-10, atol=1e-10)

    def test_train_only_invariance_and_feature_and_label_leak_mutants_killed(self) -> None:
        rng = np.random.default_rng(17)
        x_tr = rng.standard_normal((24, 6))
        y_tr = 1.5 * x_tr[:, 0] + rng.standard_normal(24) * 0.5
        x_te = rng.standard_normal((15, 6))
        y_te = 1.5 * x_te[:, 0] + rng.standard_normal(15) * 0.5
        x_te_alt = x_te.copy()
        x_te_alt[1:] += 500.0

        a = bc.fit_ridge_loocv(x_tr, y_tr, x_te)
        b = bc.fit_ridge_loocv(x_tr, y_tr, x_te_alt)
        self.assertEqual(a.selected_alpha, b.selected_alpha)
        np.testing.assert_array_equal(a.slopes, b.slopes)
        self.assertEqual(a.intercept, b.intercept)
        self.assertEqual(a.pred_test[0], b.pred_test[0])

        # Feature-leak mutant: scaling on train+test combined shifts sentinel prediction.
        def mutant_leaky_scale(x_train: np.ndarray, y_train: np.ndarray, x_test: np.ndarray) -> float:
            both = np.vstack([x_train, x_test])
            mean, std = both.mean(axis=0), both.std(axis=0, ddof=0)
            return float(bc.fit_ridge_loocv((x_train - mean) / std, y_train, (x_test - mean) / std).pred_test[0])

        self.assertNotEqual(mutant_leaky_scale(x_tr, y_tr, x_te), mutant_leaky_scale(x_tr, y_tr, x_te_alt))

        # Label-leak mutant: selecting alpha by held-out y_test MSE changes selected alpha when y_test shifts.
        def mutant_select_by_y_test(y_test_in: np.ndarray) -> float:
            best_a, best_m = bc.RIDGE_ALPHAS[0], math.inf
            for alpha in bc.RIDGE_ALPHAS:
                pred = bc.fit_ridge_loocv(x_tr, y_tr, x_te, alphas=(alpha,)).pred_test
                m = float(np.mean((pred - y_test_in) ** 2))
                if m < best_m:
                    best_m, best_a = m, alpha
            return best_a

        self.assertNotEqual(mutant_select_by_y_test(y_te), mutant_select_by_y_test(np.zeros_like(y_te)))

    def test_docstring_documents_conditional_loocv_and_rejects_invalid_inputs(self) -> None:
        doc = (bc.fit_ridge_loocv.__doc__ or "").lower()
        self.assertIn("conditional", doc)
        self.assertIn("standardization", doc)
        with self.assertRaises(ValueError):
            bc.fit_ridge_loocv(np.zeros((1, 2)), np.zeros(1), np.zeros((3, 2)))
        with self.assertRaises(ValueError):
            bc.fit_ridge_loocv(np.array([[np.nan], [1.0], [2.0]]), np.zeros(3), np.zeros((2, 1)))
        with self.assertRaises(ValueError):
            bc.fit_ridge_loocv(np.zeros((4, 2)), np.zeros(4), np.zeros((2, 3)))


class ResidualOracleAndB1LagTests(unittest.TestCase):
    def test_residual_form_oracle_uses_independent_float64_head_and_is_train_only(self) -> None:
        fold = syn.make_fold(0, "strong", n_train=30, n_test=25, n_nodes=4)
        pred_fwl = bc.fit_residual_oracle_control(fold)
        pred_joint = syn._oracle_predict(fold)
        np.testing.assert_allclose(pred_fwl, pred_joint, rtol=1e-11, atol=1e-11)

        # Perturb non-sentinel test rows: sentinel row 0 must stay bit-identical.
        f_test_alt, nbr_test_alt, y_test_alt = fold.f_test.copy(), fold.nbr_test.copy(), fold.y_test.copy()
        f_test_alt[1:] += 100.0
        nbr_test_alt[1:] -= 50.0
        y_test_alt[1:] += 999.0
        alt_fold = dataclasses.replace(fold, f_test=f_test_alt, nbr_test=nbr_test_alt, y_test=y_test_alt)
        self.assertEqual(pred_fwl[0], bc.fit_residual_oracle_control(alt_fold)[0])

        # Combined train+test projection mutant is killed.
        def mutant_combined_projection(f_in: syn.Fold) -> float:
            all_f = np.vstack([
                np.column_stack([np.ones(len(f_in.y_train)), f_in.f_train]),
                np.column_stack([np.ones(len(f_in.y_test)), f_in.f_test]),
            ])
            n_tr = len(f_in.y_train)
            head_c = np.linalg.lstsq(all_f[:n_tr], f_in.y_train, rcond=None)[0]
            p_coef = np.linalg.lstsq(all_f, np.concatenate([f_in.nbr_train, f_in.nbr_test]), rcond=None)[0]
            u_tr = f_in.nbr_train - all_f[:n_tr] @ p_coef
            u_te = f_in.nbr_test - all_f[n_tr:] @ p_coef
            slope = float(np.linalg.lstsq(u_tr[:, None], f_in.y_train - all_f[:n_tr] @ head_c, rcond=None)[0][0])
            return float((all_f[n_tr:] @ head_c + u_te * slope)[0])

        self.assertNotEqual(mutant_combined_projection(fold), mutant_combined_projection(alt_fold))

    def test_b1_uses_full_ordered_neighbour_lag_window_and_kills_scalar_origin_mutant(self) -> None:
        syn.configure_cpu()
        base = syn.make_fold(3, "noise", n_train=syn.B, n_test=120, n_nodes=4)
        # Plant a pure earlier-lag signal at step -6 (independent of origin step -1 because noise neighbour is iid).
        lag_idx = -6
        lag_tr = base.x_train[:, lag_idx, syn.NBR, 0].numpy().astype(np.float64)
        lag_te = base.x_test[:, lag_idx, syn.NBR, 0].numpy().astype(np.float64)
        fold = dataclasses.replace(base, y_train=base.y_train + 4.0 * lag_tr, y_test=base.y_test + 4.0 * lag_te)

        cfg = syn.FitConfig(epochs=1, hidden=4)
        model, head, scale = bc._build_initial_components(fold, 3, cfg)
        ols_tr, ols_te = bc._ols_start_predictions(fold, head, scale)
        ctx = bc._ProbeContext(fold, 3, ols_tr, ols_te, bc._mse(ols_te, fold.y_test), syn.oracle_mse(fold))
        ridge_calls: list[tuple[np.ndarray, np.ndarray]] = []
        real_ridge = bc.fit_ridge_loocv

        def spy_ridge(x_tr: np.ndarray, y_tr: np.ndarray, x_te: np.ndarray) -> bc.RidgeProbeFit:
            ridge_calls.append((np.asarray(x_tr, dtype=np.float64).copy(), np.asarray(x_te, dtype=np.float64).copy()))
            return real_ridge(x_tr, y_tr, x_te)

        with mock.patch.object(bc, "fit_ridge_loocv", side_effect=spy_ridge):
            recs = {r.stage: r for r in bc._probe_model_stages(ctx, model, head, "untrained")}

        # B1_input is the first ridge call (B0 is raw): assert exact ordered [n, T] neighbour lag window.
        b1_x_tr, b1_x_te = ridge_calls[0]
        expected_tr = fold.x_train[:, :, syn.NBR, 0].numpy().astype(np.float64)
        expected_te = fold.x_test[:, :, syn.NBR, 0].numpy().astype(np.float64)
        self.assertEqual(b1_x_tr.shape, (syn.B, syn.T))
        self.assertEqual(b1_x_te.shape, (120, syn.T))
        np.testing.assert_array_equal(b1_x_tr, expected_tr)
        np.testing.assert_array_equal(b1_x_te, expected_te)

        # Full 31-lag window B1 recovers the earlier-lag signal; scalar-origin mutant cannot.
        b1_mse = recs["B1_input"].mse_stage
        scalar_mutant_fit = bc.fit_ridge_loocv(fold.nbr_train[:, None], fold.y_train - ols_tr, fold.nbr_test[:, None])
        scalar_mutant_mse = bc._mse(ols_te + scalar_mutant_fit.pred_test, fold.y_test)
        self.assertLess(b1_mse, 0.25 * scalar_mutant_mse)
        self.assertGreater(scalar_mutant_mse, 10.0)


class RankingAndClassificationTests(unittest.TestCase):
    def _make_stage_rows(
        self,
        trained_by_stage: dict[str, list[float | None]],
        untrained_by_stage: dict[str, list[float | None]] | None = None,
    ) -> list[bc.StageProbeRecord]:
        untrained = untrained_by_stage or {
            stage: [0.0 if v is not None else None for v in vals]
            for stage, vals in trained_by_stage.items()
        }
        records: list[bc.StageProbeRecord] = []
        for stage, tr_vals in trained_by_stage.items():
            for seed, tr_share in enumerate(tr_vals):
                un_share = untrained[stage][seed]
                for mode, share in (("trained", tr_share), ("untrained", un_share)):
                    mse_ols, mse_oracle = (4.0, 1.0) if share is not None else (1.0, 1.2)
                    mse_stage = mse_ols - share * (mse_ols - mse_oracle) if share is not None else 1.05
                    records.append(
                        bc.StageProbeRecord(
                            fold="strong",
                            seed=seed,
                            model_state=mode,
                            stage=stage,
                            is_control=stage in bc.CONTROL_STAGES,
                            mse_stage=mse_stage,
                            mse_ols_start=mse_ols,
                            mse_oracle=mse_oracle,
                            ratio_vs_ols_start=mse_stage / mse_ols,
                            delta_vs_ols_start=mse_stage - mse_ols,
                            recoverable_share=share,
                            recoverable_status="defined" if share is not None else "undefined_nonpositive_gap",
                            selected_alpha=0.01 if stage not in bc.RAW_STAGES else None,
                            train_loo_mse=0.5 if stage not in bc.RAW_STAGES else None,
                            pred_test=np.zeros(4, dtype=np.float64),
                        ),
                    )
        return records

    def test_stage_ranking_single_drop_and_untrained_control_and_noise_parity_labels(self) -> None:
        trained = {
            "B1_input": [0.95] * 5,
            "B2_tcn_h0_nbr": [0.88] * 5,
            "B4_rgat_h2_cpi": [0.84] * 5,
            "B5_skip_concat_cpi": [0.82] * 5,
            "B6_decoder_hidden_cpi": [0.78] * 5,
            "B7_g_cpi_raw": [0.10] * 5,
            "B8_forecast": [0.09] * 5,
        }
        untrained = {
            "B1_input": [0.95] * 5,
            "B2_tcn_h0_nbr": [0.85] * 5,
            "B4_rgat_h2_cpi": [0.20] * 5,
            "B5_skip_concat_cpi": [0.20] * 5,
            "B6_decoder_hidden_cpi": [0.20] * 5,
            "B7_g_cpi_raw": [0.0] * 5,
            "B8_forecast": [0.0] * 5,
        }
        summary = bc.rank_stage_drops(
            self._make_stage_rows(trained, untrained),
            noise_mean_full_vs_head_ratio=1.033,
        )
        self.assertEqual(summary["status"], "single_stage_readout_recovery_drop")
        self.assertEqual(summary["bottleneck_stages"], ["B7_g_cpi_raw"])
        self.assertEqual(summary["prior_ranking"], list(bc.HEERA_PRIOR_ORDER))
        self.assertTrue(summary["noise_parity_failure"])
        self.assertEqual(summary["stage_controls"]["B2_tcn_h0_nbr"]["label"], "present_without_demonstrated_learned_encoding")
        self.assertEqual(summary["stage_controls"]["B4_rgat_h2_cpi"]["label"], "learned_gain_over_untrained")
        self.assertAlmostEqual(float(summary["ordered_drops"][0]["drop"]), 0.68, places=12)
        self.assertFalse(bc.rank_stage_drops(self._make_stage_rows(trained, untrained), noise_mean_full_vs_head_ratio=1.02)["noise_parity_failure"])

    def test_stage_ranking_joint_tie_within_0p01_and_separation_above_0p01(self) -> None:
        tied = {
            "B1_input": [0.90] * 5,
            "B2_tcn_h0_nbr": [0.60] * 5,
            "B4_rgat_h2_cpi": [0.58] * 5,
            "B5_skip_concat_cpi": [0.57] * 5,
            "B6_decoder_hidden_cpi": [0.56] * 5,
            "B7_g_cpi_raw": [0.268] * 5,
            "B8_forecast": [0.260] * 5,
        }
        res_tied = bc.rank_stage_drops(self._make_stage_rows(tied), noise_mean_full_vs_head_ratio=1.01)
        self.assertEqual(res_tied["status"], "joint_readout_recovery_drop")
        self.assertEqual(res_tied["bottleneck_stages"], ["B2_tcn_h0_nbr", "B7_g_cpi_raw"])

        separated = {**tied, "B7_g_cpi_raw": [0.271] * 5}
        res_sep = bc.rank_stage_drops(self._make_stage_rows(separated), noise_mean_full_vs_head_ratio=1.01)
        self.assertEqual(res_sep["status"], "single_stage_readout_recovery_drop")
        self.assertEqual(res_sep["bottleneck_stages"], ["B2_tcn_h0_nbr"])

    def test_no_stage_identified_when_below_threshold_or_invalid_oracle_gap_or_short_seeds(self) -> None:
        flat = {
            "B1_input": [0.30] * 5,
            "B2_tcn_h0_nbr": [0.25] * 5,
            "B4_rgat_h2_cpi": [0.21] * 5,
            "B5_skip_concat_cpi": [0.18] * 5,
            "B6_decoder_hidden_cpi": [0.14] * 5,
            "B7_g_cpi_raw": [0.10] * 5,
            "B8_forecast": [0.09] * 5,
        }
        res_flat = bc.rank_stage_drops(self._make_stage_rows(flat), noise_mean_full_vs_head_ratio=1.0)
        self.assertEqual(res_flat["status"], "no stage identified")
        self.assertEqual(res_flat["bottleneck_stages"], [])

        one_bad = {
            "B1_input": [0.95, 0.95, 0.95, 0.95, None],
            "B2_tcn_h0_nbr": [0.90, 0.90, 0.90, 0.90, None],
            "B4_rgat_h2_cpi": [0.85, 0.85, 0.85, 0.85, None],
            "B5_skip_concat_cpi": [0.80, 0.80, 0.80, 0.80, None],
            "B6_decoder_hidden_cpi": [0.75, 0.75, 0.75, 0.75, None],
            "B7_g_cpi_raw": [0.10, 0.10, 0.10, 0.10, None],
            "B8_forecast": [0.09, 0.09, 0.09, 0.09, None],
        }
        res_bad = bc.rank_stage_drops(self._make_stage_rows(one_bad), noise_mean_full_vs_head_ratio=1.0)
        self.assertEqual(res_bad["status"], "no stage identified")
        self.assertEqual(res_bad["n_valid_seeds"], 4)
        self.assertIsNone(res_bad["stage_mean_shares"])

        four_only = {k: v[:4] for k, v in flat.items()}
        res_four = bc.rank_stage_drops(self._make_stage_rows(four_only), noise_mean_full_vs_head_ratio=1.0)
        self.assertEqual(res_four["status"], "no stage identified")
        self.assertIsNone(res_four["stage_mean_shares"])

    def test_strong_c_classification_exact_boundaries_and_ratio_of_means_mutant_killed(self) -> None:
        self.assertEqual(bc.classify_strong_c([0.99] * 5)["label"], "inert")
        self.assertEqual(bc.classify_strong_c([1.01] * 5)["label"], "inert")
        self.assertEqual(bc.classify_strong_c([0.9899] * 5)["label"], "lift")
        self.assertEqual(bc.classify_strong_c([1.0101] * 5)["label"], "diluting")
        self.assertEqual(bc.classify_strong_c([0.95] * 4)["label"], "insufficient_seeds")

        head_mses = [10.0, 1.0, 1.0, 1.0, 1.0]
        full_mses = [9.5, 1.01, 1.01, 1.01, 1.01]
        seedwise_ratios = [f / h for f, h in zip(full_mses, head_mses, strict=True)]
        ratio_of_means = sum(full_mses) / sum(head_mses)
        mean_of_ratios = float(np.mean(seedwise_ratios))
        self.assertLess(ratio_of_means, 0.99)
        self.assertTrue(0.99 <= mean_of_ratios <= 1.01)
        result = bc.classify_strong_c(seedwise_ratios)
        self.assertEqual(result["label"], "inert")
        self.assertAlmostEqual(float(result["mean_ratio"]), mean_of_ratios, places=14)
        self.assertNotEqual(result["label"], bc.classify_strong_c([ratio_of_means] * 5)["label"])


class ProductionBCTests(unittest.TestCase):
    def setUp(self) -> None:
        syn.configure_cpu()

    def _tiny_fold(self, kind: str = "noise", seed: int = 0) -> syn.Fold:
        return syn.make_fold(seed, kind, n_train=20, n_test=12, n_nodes=4)

    def test_uses_production_components_and_mentions_no_real_data(self) -> None:
        src = (PROJECT / "scripts" / "diagnostics" / "d066_leakdown.py").read_text()
        for symbol in (
            "STGNN", "CausalTCN", "RGATStack", "MLPDecoder", "ArHead",
            "fit_ar_head", "skip_concat", "fit_target_scale", "supervised_loss",
            "make_optimizer", "fit_fixed_epochs",
        ):
            self.assertIn(symbol, src)
        self.assertNotIn("class STGNN", src)
        for banned in ('"data"', "'data'", "/data/", "verification/6a", "6a-arm1", "read_csv", "read_parquet"):
            self.assertNotIn(banned, src)

    def test_c1_c2_c3_c4_c5_forward_contracts_parity_and_b0_stage_exact_fwl(self) -> None:
        fold = self._tiny_fold("noise", seed=0)
        cfg = syn.FitConfig(epochs=2, hidden=8)
        with forbid_real_data():
            out = bc.fit_bc_fold(fold, seed=0, cfg=cfg, run_phase_b=True)
            ref_head = syn._fit_arm(fold, 0, cfg, decoder_zero=True)
            ref_full = syn._fit_arm(fold, 0, cfg, decoder_zero=False)

        self.assertEqual(out.decomposition.fold_fingerprint["combined"], syn.fold_fingerprint(fold)["combined"])
        self.assertEqual(out.decomposition.init_model_sha256, out.untrained_model_sha256)
        self.assertEqual(out.decomposition.trained_state_sha256["C1_head_only"], ref_head.trained_state_sha256)
        self.assertEqual(out.decomposition.trained_state_sha256["C2_full"], ref_full.trained_state_sha256)
        np.testing.assert_array_equal(out.decomposition.predictions["C0_ols_start"], ref_full.pred_ols_start)
        np.testing.assert_array_equal(out.decomposition.predictions["C1_head_only"], ref_head.pred_arm)
        np.testing.assert_array_equal(out.decomposition.predictions["C2_full"], ref_full.pred_arm)
        np.testing.assert_array_equal(out.decomposition.predictions["oracle_exact"], ref_full.pred_oracle)
        self.assertEqual(out.decomposition.g_test_max_abs["C1_head_only"], 0.0)

        # C5 oracle_head rowwise forecasts match exact float64 oracle to float32 precision.
        np.testing.assert_allclose(
            out.decomposition.predictions["C5_oracle_head"],
            out.decomposition.predictions["oracle_exact"],
            rtol=1e-5,
            atol=1e-5,
        )

        # Actual B0 stage records (trained & untrained) match exact float64 joint oracle to machine precision.
        by_key = {(r.model_state, r.stage): r for r in out.stage_records}
        for mode in ("trained", "untrained"):
            np.testing.assert_allclose(
                by_key[(mode, "B0_oracle_residual_control")].pred_test,
                out.decomposition.predictions["oracle_exact"],
                rtol=1e-11,
                atol=1e-11,
            )
        # B8 forecast identities: trained == C2_full, untrained == C0_ols_start.
        np.testing.assert_array_equal(by_key[("trained", "B8_forecast")].pred_test, out.decomposition.predictions["C2_full"])
        np.testing.assert_array_equal(by_key[("untrained", "B8_forecast")].pred_test, out.decomposition.predictions["C0_ols_start"])

        # C4 frozen head leaves head weights bit-identical while updating STGNN weights.
        self.assertEqual(out.decomposition.head_weight_start, out.decomposition.head_weight_by_variant["C4_frozen_head"])
        self.assertNotEqual(out.decomposition.init_model_sha256, out.decomposition.trained_model_sha256["C4_frozen_head"])

        # Spy on STGNN.forward args across C3, C4, and C5 with separate head-presence, requires_grad, and tensor checks.
        calls: list[tuple[bool, bool, bool | None, bool, int, np.ndarray | None]] = []
        orig_forward = STGNN.forward

        def spy_forward(
            self_mod: STGNN,
            x: torch.Tensor,
            edge_index: torch.Tensor,
            edge_type: torch.Tensor,
            linear_terms: torch.Tensor | None = None,
            *,
            decoder_zero: bool = False,
        ) -> object:
            calls.append((
                self_mod.training,
                linear_terms is not None,
                None if linear_terms is None else bool(linear_terms.requires_grad),
                decoder_zero,
                int(x.shape[0]),
                None if linear_terms is None else linear_terms.detach().cpu().numpy().copy(),
            ))
            return orig_forward(self_mod, x, edge_index, edge_type, linear_terms, decoder_zero=decoder_zero)

        ref_ols_head = syn.build_head(fold)
        ref_ols_head.eval()
        with torch.no_grad():
            expected_head_tr = ref_ols_head(torch.tensor(fold.f_train, dtype=torch.float32)).numpy()
            expected_head_te = ref_ols_head(torch.tensor(fold.f_test, dtype=torch.float32)).numpy()

        with mock.patch.object(STGNN, "forward", autospec=True, side_effect=spy_forward):
            calls.clear()
            bc._fit_c3_g_only(fold, 0, cfg)
            self.assertEqual(
                [(tr, pres, req, dz, bs) for tr, pres, req, dz, bs, _ in calls],
                [
                    (True, False, None, False, len(fold.y_train)),
                    (True, False, None, False, len(fold.y_train)),
                    (False, False, None, False, len(fold.y_test)),
                ],
            )

            calls.clear()
            bc._fit_c4_frozen_head(fold, 0, cfg)
            train_calls = [c for c in calls if c[0]]
            eval_calls = [c for c in calls if not c[0]]
            self.assertEqual(len(train_calls), cfg.epochs)
            self.assertGreaterEqual(len(eval_calls), 1)
            for _tr, pres, req, dz, bs, vals in train_calls:
                self.assertTrue(pres)
                self.assertFalse(req)
                self.assertFalse(dz)
                self.assertEqual(bs, len(fold.y_train))
                self.assertIsNotNone(vals)
                np.testing.assert_array_equal(vals, expected_head_tr)
            for _tr, pres, req, dz, bs, vals in eval_calls:
                self.assertTrue(pres)
                self.assertFalse(req)
                self.assertFalse(dz)
                self.assertIsNotNone(vals)
                expected_vec = expected_head_tr if bs == len(fold.y_train) else expected_head_te
                np.testing.assert_array_equal(vals, expected_vec)

            calls.clear()
            bc._fit_c5_oracle_head(fold, 0, cfg)
            self.assertEqual(
                [(tr, pres, req, dz, bs) for tr, pres, req, dz, bs, _ in calls],
                [(False, True, False, True, len(fold.y_test))],
            )

    def test_eval_extraction_switches_from_train_mode_matches_named_tensors_and_kills_dropout_mutant(self) -> None:
        fold = self._tiny_fold("noise", seed=1)
        cfg = syn.FitConfig(epochs=2, hidden=8, dropout=0.5)
        model, head, _scale = bc._build_initial_components(fold, 1, cfg)

        # Start in train() mode with high dropout: _extract_representations MUST switch to eval() mode.
        model.train()
        head.train()
        r1 = bc._extract_representations(model, head, fold.x_train, fold.f_train)
        self.assertFalse(model.training)
        self.assertFalse(head.training)
        model.train()
        head.train()
        r2 = bc._extract_representations(model, head, fold.x_train, fold.f_train)
        for name in r1:
            np.testing.assert_array_equal(r1[name], r2[name])

        # Verify every named extracted tensor matches explicit production forward tensors in eval mode.
        model.eval()
        head.eval()
        edge_index, edge_type = bc._graph_tensors()
        with torch.no_grad():
            out = model(fold.x_train, edge_index, edge_type, head(torch.tensor(fold.f_train, dtype=torch.float32)), decoder_zero=False)
            z = skip_concat(out.h0, out.embeddings[1], out.h0.shape[1] - 1)
            dec_h = functional.elu(model.decoder.hidden(z))
        np.testing.assert_array_equal(r1["B2_tcn_h0_nbr"], out.h0[:, -1, syn.NBR, :].numpy().astype(np.float64))
        np.testing.assert_array_equal(r1["B3_tcn_h0_cpi_control"], out.h0[:, -1, syn.CPI, :].numpy().astype(np.float64))
        np.testing.assert_array_equal(r1["B4_rgat_h2_cpi"], out.embeddings[1][:, -1, syn.CPI, :].numpy().astype(np.float64))
        np.testing.assert_array_equal(r1["B5_skip_concat_cpi"], z[:, syn.CPI, :].numpy().astype(np.float64))
        np.testing.assert_array_equal(r1["B6_decoder_hidden_cpi"], dec_h[:, syn.CPI, :].numpy().astype(np.float64))
        np.testing.assert_array_equal(r1["B7_g_cpi_calibrated"], out.g[:, syn.CPI : syn.CPI + 1].numpy().astype(np.float64))
        np.testing.assert_array_equal(r1["g_cpi_raw_vec"], out.g[:, syn.CPI].numpy().astype(np.float64))
        np.testing.assert_array_equal(r1["B8_forecast"], out.pred[:, 0].numpy().astype(np.float64))

        # Dropout train-mode mutant breaks determinism and is killed.
        model.train()
        with torch.no_grad():
            z1 = model(fold.x_train, edge_index, edge_type, head(torch.tensor(fold.f_train, dtype=torch.float32)))
            z2 = model(fold.x_train, edge_index, edge_type, head(torch.tensor(fold.f_train, dtype=torch.float32)))
        self.assertFalse(torch.equal(z1.embeddings[1], z2.embeddings[1]))

        # Untrained g_cpi_raw equals OLS-start identically; untrained g_cpi_calibrated picks smallest alpha.
        bc_out = bc.fit_bc_fold(fold, seed=1, cfg=cfg, run_phase_b=True)
        by_key = {(r.model_state, r.stage): r for r in bc_out.stage_records}
        self.assertEqual(by_key[("untrained", "B7_g_cpi_raw")].mse_stage, bc_out.decomposition.mses["C0_ols_start"])
        self.assertEqual(by_key[("untrained", "B7_g_cpi_calibrated")].selected_alpha, 0.0001)

    def test_dynamics_logs_every_epoch_and_head_displacement_matches_freezing(self) -> None:
        fold = self._tiny_fold("noise", seed=0)
        cfg = syn.FitConfig(epochs=3, hidden=8)
        out = bc.fit_bc_fold(fold, seed=0, cfg=cfg, run_phase_b=True)
        c2_dyn = [d for d in out.dynamics if d.variant == "C2_full"]
        c4_dyn = [d for d in out.dynamics if d.variant == "C4_frozen_head"]
        self.assertEqual([d.epoch for d in c2_dyn], [1, 2, 3])
        self.assertEqual([d.epoch for d in c4_dyn], [1, 2, 3])
        for rec in c2_dyn:
            self.assertTrue(math.isfinite(rec.train_loss))
            self.assertGreater(rec.disp_model_decay, 0.0)
            self.assertGreater(rec.disp_head_decay, 0.0)
            self.assertAlmostEqual(rec.attn_layer1_true_edge_train_mean, 1.0, places=6)
            self.assertAlmostEqual(rec.attn_layer2_true_edge_test_mean, 1.0, places=6)
        for rec in c4_dyn:
            self.assertGreater(rec.disp_model_decay, 0.0)
            self.assertEqual(rec.grad_norm_head_decay, 0.0)
            self.assertEqual(rec.disp_head_decay, 0.0)

    def test_separate_heldout_labels_vs_features_invariance(self) -> None:
        fold = self._tiny_fold("noise", seed=2)
        cfg = syn.FitConfig(epochs=2, hidden=8)
        base = bc.fit_bc_fold(fold, seed=2, cfg=cfg, run_phase_b=True)

        # Perturbation 1: held-out LABELS ONLY -> EVERY test prediction (all rows) & fitted param must be bit-identical.
        y_te_alt = fold.y_test.copy()
        y_te_alt[1:] += 80.0
        labels_only = bc.fit_bc_fold(dataclasses.replace(fold, y_test=y_te_alt), seed=2, cfg=cfg, run_phase_b=True)
        self.assertEqual(base.decomposition.trained_state_sha256, labels_only.decomposition.trained_state_sha256)
        for variant, pred in base.decomposition.predictions.items():
            np.testing.assert_array_equal(pred, labels_only.decomposition.predictions[variant])
        self.assertNotEqual(base.decomposition.mses["C2_full"], labels_only.decomposition.mses["C2_full"])
        for ra, rb in zip(base.stage_records, labels_only.stage_records, strict=True):
            self.assertEqual(ra.selected_alpha, rb.selected_alpha)
            np.testing.assert_array_equal(ra.pred_test, rb.pred_test)

        # Perturbation 2: held-out FEATURES ONLY (y_test & sentinel row 0 unchanged) -> params & sentinel row 0 bit-identical.
        x_te_alt, f_te_alt, nbr_te_alt = fold.x_test.clone(), fold.f_test.copy(), fold.nbr_test.copy()
        x_te_alt[1:] += 25.0
        f_te_alt[1:] -= 15.0
        nbr_te_alt[1:] += 40.0
        feats_only = bc.fit_bc_fold(
            dataclasses.replace(fold, x_test=x_te_alt, f_test=f_te_alt, nbr_test=nbr_te_alt),
            seed=2,
            cfg=cfg,
            run_phase_b=True,
        )
        self.assertEqual(base.decomposition.trained_state_sha256, feats_only.decomposition.trained_state_sha256)
        for variant, pred in base.decomposition.predictions.items():
            self.assertEqual(pred[0], feats_only.decomposition.predictions[variant][0], f"sentinel drifted on {variant}")
        for ra, rb in zip(base.stage_records, feats_only.stage_records, strict=True):
            self.assertEqual(ra.selected_alpha, rb.selected_alpha)
            self.assertEqual(ra.train_loo_mse, rb.train_loo_mse)
            self.assertEqual(ra.pred_test[0], rb.pred_test[0], f"sentinel drifted on {ra.model_state}/{ra.stage}")
        for da, db in zip(base.dynamics, feats_only.dynamics, strict=True):
            self.assertEqual(da.train_loss, db.train_loss)
            self.assertEqual(da.grad_norm_model_decay, db.grad_norm_model_decay)
            self.assertEqual(da.disp_model_decay, db.disp_model_decay)
            self.assertEqual(da.g_train_l2, db.g_train_l2)

    def test_mutant_wrong_fold_and_unfrozen_c4_head_are_detected(self) -> None:
        fold_a = self._tiny_fold("noise", seed=0)
        fold_b = self._tiny_fold("noise", seed=1)
        cfg = syn.FitConfig(epochs=1, hidden=8)

        real_fit_c1 = bc._fit_c1_head_only

        def wrong_fold_c1(fold: syn.Fold, seed: int, fit_cfg: syn.FitConfig) -> bc._VariantFit:
            del fold
            return real_fit_c1(fold_b, seed, fit_cfg)

        with mock.patch.object(bc, "_fit_c1_head_only", side_effect=wrong_fold_c1), \
                self.assertRaisesRegex(RuntimeError, "shared Fold"):
            bc.fit_bc_fold(fold_a, seed=0, cfg=cfg, run_phase_b=False)

        captured_heads: list[torch.nn.Module] = []
        real_build_head = syn.build_head

        def capture_head(fold: syn.Fold) -> torch.nn.Module:
            h = real_build_head(fold)
            captured_heads.append(h)
            return h

        real_fit_epochs = syn.training.fit_fixed_epochs

        def tamper_head_in_c4(
            modules: list[torch.nn.Module],
            step: object,
            optimizer: torch.optim.Optimizer,
            epochs: int = 1,
        ) -> list[float]:
            losses = real_fit_epochs(modules, step, optimizer, epochs)  # type: ignore[arg-type]
            with torch.no_grad():
                captured_heads[-1].linear.weight.add_(0.01)  # type: ignore[union-attr]
            return losses

        with mock.patch.object(syn, "build_head", side_effect=capture_head), \
                mock.patch.object(syn.training, "fit_fixed_epochs", side_effect=tamper_head_in_c4), \
                self.assertRaisesRegex(RuntimeError, "frozen head"):
            bc._fit_c4_frozen_head(fold_a, 0, cfg)


class RunnerAndAuditTests(unittest.TestCase):
    _IMAGE_ID = "sha256:" + "a" * 64

    def _make_plan(self, tmp: str) -> Path:
        plan = Path(tmp) / "plan.md"
        plan.write_text("# Amendment A Wave B+C test plan\n")
        return plan

    def _outputs(self, tmp: str) -> bc.LeakdownOutputs:
        root = Path(tmp)
        return bc.LeakdownOutputs(
            stages_csv=root / "stages.csv",
            decomposition_csv=root / "decomposition.csv",
            dynamics_csv=root / "dynamics.csv",
            manifest=root / "bc-manifest.json",
            predictions=root / "bc-predictions.npz",
        )

    def _stub_preds_for_fold(self, fold: syn.Fold) -> dict[str, np.ndarray]:
        y = fold.y_test.astype(np.float64)
        return {
            "C0_ols_start": y + 1.0,
            "C1_head_only": y + 1.01,
            "C2_full": y + (0.95 if fold.kind == "strong" else 1.02),
            "C3_g_only": y + 1.2,
            "C4_frozen_head": y + 0.98,
            "C5_oracle_head": y + (0.40 if fold.kind != "noise" else 0.99),
            "oracle_exact": y + (0.40 if fold.kind != "noise" else 0.99),
        }

    def _make_paired_ref(
        self,
        tmp: str,
        kinds: tuple[str, ...],
        seeds: tuple[int, ...],
        *,
        image_id: str | None = None,
    ) -> bc.PairedReference:
        ref_dir = Path(tmp) / "paired_ref"
        ref_dir.mkdir(parents=True, exist_ok=True)
        csv_path = ref_dir / "paired.csv"
        npz_path = ref_dir / "paired-predictions.npz"
        man_path = ref_dir / "paired-manifest.json"
        fps: dict[str, dict[str, str]] = {}
        arrays: dict[str, np.ndarray] = {}
        csv_rows: list[dict[str, object]] = []
        for kind in kinds:
            for seed in seeds:
                fold = syn.make_fold(seed, kind)
                prefix = f"{kind}_seed{seed}"
                fps[prefix] = syn.fold_fingerprint(fold)
                preds = self._stub_preds_for_fold(fold)
                arrays[f"{prefix}_y_test"] = fold.y_test.astype(np.float64)
                arrays[f"{prefix}_pred_ols_start"] = preds["C0_ols_start"]
                arrays[f"{prefix}_pred_head_only"] = preds["C1_head_only"]
                arrays[f"{prefix}_pred_full"] = preds["C2_full"]
                arrays[f"{prefix}_pred_oracle"] = preds["oracle_exact"]
                csv_rows.append({"fold": kind, "seed": seed})
        bc._write_csv(csv_path, csv_rows)
        bc._write_predictions(npz_path, arrays)
        manifest = {
            "status": "complete",
            "generator_script_sha256": bc._file_sha256(Path(syn.__file__).resolve()),
            "runner_script_sha256": bc._file_sha256(Path(paired.__file__).resolve()),
            "model_source_sha256": bc._model_source_hashes(),
            "image_id": self._IMAGE_ID if image_id is None else image_id,
            "fold_fingerprints": fps,
            "output_sha256": {
                "paired_csv": bc._file_sha256(csv_path),
                "paired_predictions_npz": bc._file_sha256(npz_path),
            },
        }
        bc._write_manifest(man_path, manifest)
        man_sha = bc._file_sha256(man_path)
        return bc.PairedReference(
            manifest_file=man_path,
            csv_file=csv_path,
            predictions_file=npz_path,
            expected_manifest_sha256=man_sha,
            expected_csv_sha256=bc._file_sha256(csv_path),
            expected_predictions_sha256=bc._file_sha256(npz_path),
            expected_paired_helper_sha256=bc._file_sha256(Path(paired.__file__).resolve()),
            pinned_manifest_sha256=man_sha,
        )

    def _valid_prov(self, plan: Path, paired_ref: bc.PairedReference) -> bc.LeakdownProvenance:
        return bc.LeakdownProvenance(
            base_commit="e8aa03c2",
            head_commit="e8aa03c2",
            code_commit="uncommitted working tree on e8aa03c2",
            image_id=self._IMAGE_ID,
            plan_file=plan,
            plan_sha256=bc._file_sha256(plan),
            expected_generator_sha256=bc._file_sha256(Path(syn.__file__).resolve()),
            expected_runner_sha256=bc._file_sha256(Path(bc.__file__).resolve()),
            expected_test_sha256=bc._file_sha256(Path(__file__).resolve()),
            paired_ref=paired_ref,
        )

    def _stub_fit_bc_fold(
        self,
        fold: syn.Fold,
        seed: int,
        cfg: syn.FitConfig = syn.DEFAULT_FIT_CONFIG,
        *,
        run_phase_b: bool = True,
    ) -> bc.BCFoldResult:
        y = fold.y_test.astype(np.float64)
        preds = self._stub_preds_for_fold(fold)
        mses = {k: float(np.mean((p - y) ** 2)) for k, p in preds.items()}
        ols, oracle = mses["C0_ols_start"], mses["oracle_exact"]
        rec = {
            k: (None if fold.kind == "noise" else paired.recoverable_share(ols, mses[k], oracle))
            for k in ("C1_head_only", "C2_full", "C3_g_only", "C4_frozen_head", "C5_oracle_head")
        }
        status = (
            "not_applicable_noise"
            if fold.kind == "noise"
            else ("defined" if rec["C2_full"] is not None else "undefined_nonpositive_gap")
        )
        decomp = bc.DecompositionRecord(
            fold=fold.kind,
            seed=seed,
            mses=mses,
            recoverable=rec,
            recoverable_status=status,
            g_test_max_abs={k: (0.0 if k == "C1_head_only" else 0.1) for k in ("C1_head_only", "C2_full", "C3_g_only", "C4_frozen_head")},
            init_model_sha256="1" * 64,
            trained_model_sha256=dict.fromkeys(("C1_head_only", "C2_full", "C3_g_only", "C4_frozen_head"), "2" * 64),
            trained_state_sha256=dict.fromkeys(("C1_head_only", "C2_full", "C3_g_only", "C4_frozen_head"), "3" * 64),
            head_weight_start=(0.1,),
            head_weight_by_variant={"C1_head_only": (0.11,), "C2_full": (0.12,), "C4_frozen_head": (0.1,)},
            fold_fingerprint=syn.fold_fingerprint(fold),
            y_test=y.copy(),
            predictions=preds,
        )
        stages: list[bc.StageProbeRecord] = []
        if run_phase_b:
            for model_state in ("trained", "untrained"):
                for idx, stage in enumerate(bc.ALL_STAGES):
                    if stage == "B0_oracle_residual_control":
                        p_stage = preds["oracle_exact"].copy()
                    elif stage == "B1_input":
                        p_stage = y + 0.45
                    elif stage == "B8_forecast":
                        p_stage = (preds["C2_full"] if model_state == "trained" else preds["C0_ols_start"]).copy()
                    elif stage == "B7_g_cpi_raw" and model_state == "untrained":
                        p_stage = preds["C0_ols_start"].copy()
                    else:
                        offset = 0.45 + 0.05 * idx if model_state == "trained" else 1.0
                        p_stage = y + offset
                    m_stage = float(np.mean((p_stage - y) ** 2))
                    sh = None if fold.kind == "noise" else paired.recoverable_share(ols, m_stage, oracle)
                    stages.append(
                        bc.StageProbeRecord(
                            fold=fold.kind,
                            seed=seed,
                            model_state=model_state,
                            stage=stage,
                            is_control=stage in bc.CONTROL_STAGES,
                            mse_stage=m_stage,
                            mse_ols_start=ols,
                            mse_oracle=oracle,
                            ratio_vs_ols_start=m_stage / ols,
                            delta_vs_ols_start=m_stage - ols,
                            recoverable_share=sh,
                            recoverable_status="not_applicable_noise" if fold.kind == "noise" else "defined",
                            selected_alpha=None if stage in bc.RAW_STAGES else 0.01,
                            train_loo_mse=None if stage in bc.RAW_STAGES else 0.5,
                            pred_test=p_stage,
                        ),
                    )
        dynamics = [
            bc.EpochDynamicsRecord(
                fold=fold.kind,
                seed=seed,
                variant=variant,
                epoch=ep,
                train_loss=1.0 / ep,
                g_train_l2=0.1,
                g_train_rms=0.01,
                g_train_abs_mean=0.01,
                g_test_l2=0.2,
                g_test_rms=0.01,
                g_test_abs_mean=0.01,
                grad_norm_model_decay=0.5,
                grad_norm_model_no_decay=0.1,
                grad_norm_head_decay=0.0 if variant == "C4_frozen_head" else 0.05,
                grad_norm_head_no_decay=0.0 if variant == "C4_frozen_head" else 0.01,
                disp_model_decay=0.02 * ep,
                disp_model_no_decay=0.005 * ep,
                disp_head_decay=0.0 if variant == "C4_frozen_head" else 0.002 * ep,
                disp_head_no_decay=0.0 if variant == "C4_frozen_head" else 0.001 * ep,
                decoder_out_weight_norm=0.01 * ep,
                decoder_out_bias_abs=0.001 * ep,
                attn_layer1_true_edge_train_mean=1.0,
                attn_layer2_true_edge_train_mean=1.0,
                attn_layer1_true_edge_test_mean=1.0,
                attn_layer2_true_edge_test_mean=1.0,
            )
            for variant in bc.DYNAMICS_VARIANTS
            for ep in range(1, cfg.epochs + 1)
        ]
        return bc.BCFoldResult(
            decomposition=decomp,
            stage_records=tuple(stages),
            dynamics=tuple(dynamics),
            untrained_model_sha256="1" * 64,
        )

    def _run_stub_bc(
        self,
        seeds: tuple[int, ...],
        mutate: object | None,
        *,
        kinds: tuple[str, ...] = ("noise", "strong"),
        phase_b_kinds: tuple[str, ...] = ("noise", "strong"),
        epochs: int = 2,
    ) -> dict[str, object]:
        with tempfile.TemporaryDirectory() as tmp:
            plan = self._make_plan(tmp)
            outs = self._outputs(tmp)
            pref = self._make_paired_ref(tmp, kinds, seeds)
            spec = bc.BCRunSpec(
                provenance=self._valid_prov(plan, pref),
                kinds=kinds,
                phase_b_kinds=phase_b_kinds,
                seeds=seeds,
                cfg=syn.FitConfig(epochs=epochs),
            )
            real_promote = bc._promote_generation

            def promote_then_mutate(o: bc.LeakdownOutputs, gen: tuple[Path, Path, Path, Path] | None) -> tuple[Path, Path, Path, Path]:
                res = real_promote(o, gen)
                if mutate is not None:
                    mutate(o)  # type: ignore[operator]
                return res

            with mock.patch.object(bc, "fit_bc_fold", side_effect=self._stub_fit_bc_fold), \
                    mock.patch.object(bc, "_promote_generation", side_effect=promote_then_mutate):
                if mutate is None:
                    bc.run_bc(outs, lambda _m: None, spec)
                    bc.verify_bc_outputs(outs)
                else:
                    with self.assertRaises(RuntimeError):
                        bc.run_bc(outs, lambda _m: None, spec)
            return json.loads(outs.manifest.read_text())

    @staticmethod
    def _corrupt_csv_cell(path: Path, col: str, new_val: str | None = None, *, row_idx: int = 0) -> None:
        with path.open(newline="") as fh:
            rows = list(csv.DictReader(fh))
        rows[row_idx][col] = str(float(rows[row_idx][col]) + 0.5) if new_val is None else new_val
        bc._write_csv(path, rows)

    @staticmethod
    def _omit_seed_one(o: bc.LeakdownOutputs) -> None:
        for csv_path in (o.decomposition_csv, o.stages_csv, o.dynamics_csv):
            with csv_path.open(newline="") as fh:
                rows = list(csv.DictReader(fh))
            bc._write_csv(csv_path, [r for r in rows if int(r["seed"]) == 0])
        with np.load(o.predictions, allow_pickle=False) as npz:
            kept = {k: npz[k].copy() for k in npz.files if "_seed0_" in k}
        bc._write_predictions(o.predictions, kept)

    @staticmethod
    def _delete_stage_and_npz(o: bc.LeakdownOutputs) -> None:
        with o.stages_csv.open(newline="") as fh:
            rows = list(csv.DictReader(fh))
        dropped = rows.pop(0)
        bc._write_csv(o.stages_csv, rows)
        drop_key = f"{dropped['fold']}_seed{dropped['seed']}_stage_{dropped['model_state']}_{dropped['stage']}"
        with np.load(o.predictions, allow_pickle=False) as npz:
            kept = {k: npz[k].copy() for k in npz.files if k != drop_key}
        bc._write_predictions(o.predictions, kept)

    @staticmethod
    def _rename_stage_and_npz(o: bc.LeakdownOutputs) -> None:
        with o.stages_csv.open(newline="") as fh:
            rows = list(csv.DictReader(fh))
        target = next(r for r in rows if r["stage"] == "B2_tcn_h0_nbr")
        old_key = f"{target['fold']}_seed{target['seed']}_stage_{target['model_state']}_{target['stage']}"
        target["stage"] = "B2_renamed"
        new_key = f"{target['fold']}_seed{target['seed']}_stage_{target['model_state']}_B2_renamed"
        bc._write_csv(o.stages_csv, rows)
        with np.load(o.predictions, allow_pickle=False) as npz:
            updated = {(new_key if k == old_key else k): npz[k].copy() for k in npz.files}
        bc._write_predictions(o.predictions, updated)

    @staticmethod
    def _add_extra_dynamics_variant(o: bc.LeakdownOutputs) -> None:
        with o.dynamics_csv.open(newline="") as fh:
            rows = list(csv.DictReader(fh))
        rows.append({**rows[0], "variant": "C9_bogus"})
        bc._write_csv(o.dynamics_csv, rows)

    @staticmethod
    def _mutate_npz(o: bc.LeakdownOutputs, transform: object) -> None:
        with np.load(o.predictions, allow_pickle=False) as npz:
            updated = {k: transform(npz[k]) for k in npz.files}  # type: ignore[operator]
        bc._write_predictions(o.predictions, updated)

    @staticmethod
    def _corrupt_npz_key(o: bc.LeakdownOutputs, key: str, delta: float) -> None:
        with np.load(o.predictions, allow_pickle=False) as npz:
            updated = {k: (npz[k] + delta if k == key else npz[k].copy()) for k in npz.files}
        bc._write_predictions(o.predictions, updated)

    @staticmethod
    def _drop_last_dynamics_row(o: bc.LeakdownOutputs) -> None:
        with o.dynamics_csv.open(newline="") as fh:
            rows = list(csv.DictReader(fh))
        bc._write_csv(o.dynamics_csv, rows[:-1])

    def test_protected_and_colliding_output_paths_refused(self) -> None:
        ver = PROJECT / "verification" / "d066-leakdown"
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for protected in ("reproduction.csv", "manifest.json", "paired.csv", "paired-manifest.json", "paired-predictions.npz"):
                with self.assertRaises(ValueError):
                    bc.LeakdownOutputs(
                        stages_csv=ver / protected,
                        decomposition_csv=root / "d.csv",
                        dynamics_csv=root / "y.csv",
                        manifest=root / "m.json",
                        predictions=root / "p.npz",
                    )
            with self.assertRaises(ValueError):
                bc.LeakdownOutputs(
                    stages_csv=root / "same.csv",
                    decomposition_csv=root / "same.csv",
                    dynamics_csv=root / "y.csv",
                    manifest=root / "m.json",
                    predictions=root / "p.npz",
                )
            with self.assertRaises(ValueError):
                bc.LeakdownOutputs(
                    stages_csv=root / "s.csv",
                    decomposition_csv=root / "d.csv",
                    dynamics_csv=root / "y.csv",
                    manifest=root / "m.json",
                    predictions=root / "p.bin",
                )

    def test_default_identity_counts_and_audit_mutants_killed(self) -> None:
        # Full default identity grid on stubs: 15 decomp rows, 200 stage rows, 600 dynamics rows.
        clean = self._run_stub_bc(
            syn.SEEDS,
            None,
            kinds=bc.PHASE_C_KINDS,
            phase_b_kinds=bc.PHASE_B_KINDS,
            epochs=syn.training.EPOCHS,
        )
        self.assertEqual(clean["status"], "complete")
        self.assertEqual(clean["completed_runs"], 15)
        self.assertTrue(clean["paired_parity_verified"])
        self.assertEqual(clean["audit_row_counts"], {"decomposition": 15, "stages": 200, "dynamics": 600})

        mutants: tuple[tuple[tuple[int, ...], object, str], ...] = (
            ((0,), lambda o: self._corrupt_csv_cell(o.stages_csv, "mse_stage"), "mismatch"),
            ((0,), lambda o: self._corrupt_csv_cell(o.decomposition_csv, "mse_full"), "mismatch"),
            ((0,), lambda o: self._corrupt_csv_cell(o.decomposition_csv, "recoverable_full", row_idx=1), "mismatch"),
            ((0,), lambda o: self._corrupt_csv_cell(o.decomposition_csv, "recoverable_status", "bogus", row_idx=1), "status"),
            ((0,), lambda o: self._corrupt_csv_cell(o.decomposition_csv, "fold_combined_sha256", "0" * 64), "fold_combined_sha256"),
            ((0, 1), self._omit_seed_one, "set mismatch"),
            ((0,), self._delete_stage_and_npz, "stage identity set mismatch"),
            ((0,), self._rename_stage_and_npz, "stage identity set mismatch"),
            ((0,), self._add_extra_dynamics_variant, "dynamics identity set mismatch"),
            ((0,), lambda o: self._mutate_npz(o, lambda a: a[::-1].copy()), "y_test hash mismatch"),
            ((0,), lambda o: self._mutate_npz(o, lambda a: a[:499].copy()), "row count mismatch"),
            ((0,), self._drop_last_dynamics_row, "dynamics"),
        )
        for seeds, mut, needle in mutants:
            manifest = self._run_stub_bc(seeds, mut)
            self.assertEqual(manifest["status"], "interrupted")
            self.assertIsNone(manifest["finished_utc"])
            self.assertIn(needle, str(manifest["error"]))

    @staticmethod
    def _reflect_c5_around_y(o: bc.LeakdownOutputs) -> None:
        # Reflection p' = 2*y - p preserves mse_oracle_head bit-for-bit; only elementwise C5 vs oracle audit kills it.
        with np.load(o.predictions, allow_pickle=False) as npz:
            y = npz["noise_seed0_y_test"]
            c5 = npz["noise_seed0_decomp_C5_oracle_head"]
            updated = {k: npz[k].copy() for k in npz.files}
            updated["noise_seed0_decomp_C5_oracle_head"] = 2.0 * y - c5
        bc._write_predictions(o.predictions, updated)

    def test_stage_and_paired_forecast_identity_mutants_killed(self) -> None:
        # Corrupting B8_trained, B8_untrained, B0, or C2 vs A-prime paired archive must fail audit.
        def shift_b8_trained_consistently(o: bc.LeakdownOutputs) -> None:
            self._corrupt_npz_key(o, "noise_seed0_stage_trained_B8_forecast", 0.25)
            with o.stages_csv.open(newline="") as fh:
                rows = list(csv.DictReader(fh))
            with np.load(o.predictions, allow_pickle=False) as npz:
                y = npz["noise_seed0_y_test"]
                p_st = npz["noise_seed0_stage_trained_B8_forecast"]
                m_st = float(np.mean((p_st - y) ** 2))
            for r in rows:
                if (r["fold"], r["seed"], r["model_state"], r["stage"]) == ("noise", "0", "trained", "B8_forecast"):
                    m_ols = float(r["mse_ols_start"])
                    r["mse_stage"] = str(m_st)
                    r["ratio_vs_ols_start"] = str(m_st / m_ols)
                    r["delta_vs_ols_start"] = str(m_st - m_ols)
            bc._write_csv(o.stages_csv, rows)

        def shift_b0_consistently(o: bc.LeakdownOutputs) -> None:
            for mode in ("trained", "untrained"):
                self._corrupt_npz_key(o, f"noise_seed0_stage_{mode}_B0_oracle_residual_control", 0.25)
            with o.stages_csv.open(newline="") as fh:
                rows = list(csv.DictReader(fh))
            with np.load(o.predictions, allow_pickle=False) as npz:
                y = npz["noise_seed0_y_test"]
                m_st = float(np.mean((npz["noise_seed0_stage_trained_B0_oracle_residual_control"] - y) ** 2))
            for r in rows:
                if (r["fold"], r["seed"], r["stage"]) == ("noise", "0", "B0_oracle_residual_control"):
                    m_ols = float(r["mse_ols_start"])
                    r["mse_stage"] = str(m_st)
                    r["ratio_vs_ols_start"] = str(m_st / m_ols)
                    r["delta_vs_ols_start"] = str(m_st - m_ols)
            bc._write_csv(o.stages_csv, rows)

        for mut, needle in (
            (shift_b8_trained_consistently, "B8_forecast"),
            (shift_b0_consistently, "B0_oracle_residual_control"),
            (self._reflect_c5_around_y, "C5_oracle_head"),
        ):
            manifest = self._run_stub_bc((0,), mut, kinds=("noise",), phase_b_kinds=("noise",))
            self.assertEqual(manifest["status"], "interrupted")
            self.assertIn(needle, str(manifest["error"]))

        # Paired A-prime forecast drift mutant (C2_full differs from paired archive) is caught before complete.
        def drift_c2_from_paired(fold: syn.Fold, seed: int, cfg: syn.FitConfig = syn.DEFAULT_FIT_CONFIG, *, run_phase_b: bool = True) -> bc.BCFoldResult:
            res = self._stub_fit_bc_fold(fold, seed, cfg, run_phase_b=run_phase_b)
            bad_preds = {**res.decomposition.predictions, "C2_full": res.decomposition.predictions["C2_full"] + 0.05}
            bad_mses = {**res.decomposition.mses, "C2_full": float(np.mean((bad_preds["C2_full"] - res.decomposition.y_test) ** 2))}
            bad_dec = dataclasses.replace(res.decomposition, predictions=bad_preds, mses=bad_mses)
            bad_stages = tuple(
                dataclasses.replace(
                    s,
                    pred_test=bad_preds["C2_full"],
                    mse_stage=bad_mses["C2_full"],
                    ratio_vs_ols_start=bad_mses["C2_full"] / s.mse_ols_start,
                    delta_vs_ols_start=bad_mses["C2_full"] - s.mse_ols_start,
                )
                if (s.model_state, s.stage) == ("trained", "B8_forecast")
                else s
                for s in res.stage_records
            )
            return dataclasses.replace(res, decomposition=bad_dec, stage_records=bad_stages)

        with tempfile.TemporaryDirectory() as tmp:
            plan = self._make_plan(tmp)
            outs = self._outputs(tmp)
            pref = self._make_paired_ref(tmp, ("noise",), (0,))
            spec = bc.BCRunSpec(
                provenance=self._valid_prov(plan, pref),
                kinds=("noise",),
                phase_b_kinds=("noise",),
                seeds=(0,),
                cfg=syn.FitConfig(epochs=2),
            )
            with mock.patch.object(bc, "fit_bc_fold", side_effect=drift_c2_from_paired), \
                    self.assertRaisesRegex(RuntimeError, "A-prime"):
                bc.run_bc(outs, lambda _m: None, spec)
            self.assertEqual(json.loads(outs.manifest.read_text())["status"], "interrupted")

    def test_prefit_paired_reference_checks_block_before_any_fit(self) -> None:
        # Both runner and launcher independently pin the reviewed Wave A-prime manifest SHA-256.
        expected_pin = "d742c6f4e409043171d1e237468372e73fd2d0d106d7ce250a0cd11903235e1f"
        self.assertEqual(bc.PINNED_PAIRED_MANIFEST_SHA256, expected_pin)
        self.assertEqual(bc_launch.PINNED_PAIRED_MANIFEST_SHA256, expected_pin)
        self.assertEqual(
            bc._file_sha256(PROJECT / "verification" / "d066-leakdown" / "paired-manifest.json"),
            expected_pin,
        )

        with tempfile.TemporaryDirectory() as tmp:
            plan = self._make_plan(tmp)
            outs = self._outputs(tmp)
            # An internally consistent replaced paired manifest + matching live digest MUST fail default pin pre-fit.
            replaced = self._make_paired_ref(tmp, ("noise",), (0,))
            default_pinned_ref = bc.PairedReference(
                manifest_file=replaced.manifest_file,
                csv_file=replaced.csv_file,
                predictions_file=replaced.predictions_file,
                expected_manifest_sha256=replaced.expected_manifest_sha256,
                expected_csv_sha256=replaced.expected_csv_sha256,
                expected_predictions_sha256=replaced.expected_predictions_sha256,
                expected_paired_helper_sha256=replaced.expected_paired_helper_sha256,
            )
            spec_pin = bc.BCRunSpec(
                provenance=self._valid_prov(plan, default_pinned_ref),
                kinds=("noise",),
                phase_b_kinds=("noise",),
                seeds=(0,),
            )
            with mock.patch.object(bc, "fit_bc_fold", side_effect=AssertionError("must abort pre-fit")), \
                    self.assertRaisesRegex(ValueError, "pinned"):
                bc.run_bc(outs, lambda _m: None, spec_pin)
            self.assertFalse(outs.manifest.exists())

            # Wrong image_id in paired manifest must abort before reserving outputs or fitting.
            bad_img_ref = self._make_paired_ref(tmp, ("noise",), (0,), image_id="sha256:" + "f" * 64)
            spec = bc.BCRunSpec(
                provenance=self._valid_prov(plan, bad_img_ref),
                kinds=("noise",),
                phase_b_kinds=("noise",),
                seeds=(0,),
            )
            with mock.patch.object(bc, "fit_bc_fold", side_effect=AssertionError("must abort pre-fit")), \
                    self.assertRaisesRegex(ValueError, "image_id"):
                bc.run_bc(outs, lambda _m: None, spec)
            self.assertFalse(outs.manifest.exists())

            # Wrong fold fingerprint in paired manifest must abort before fitting.
            good_ref = self._make_paired_ref(tmp, ("noise",), (0,))
            parsed = json.loads(good_ref.manifest_file.read_text())
            parsed["fold_fingerprints"]["noise_seed0"]["x_train"] = "0" * 64
            bc._write_manifest(good_ref.manifest_file, parsed)
            new_sha = bc._file_sha256(good_ref.manifest_file)
            tampered_ref = dataclasses.replace(
                good_ref,
                expected_manifest_sha256=new_sha,
                pinned_manifest_sha256=new_sha,
            )
            spec_fp = bc.BCRunSpec(
                provenance=self._valid_prov(plan, tampered_ref),
                kinds=("noise",),
                phase_b_kinds=("noise",),
                seeds=(0,),
            )
            with mock.patch.object(bc, "fit_bc_fold", side_effect=AssertionError("must abort pre-fit")), \
                    self.assertRaisesRegex(ValueError, "fold fingerprint"):
                bc.run_bc(outs, lambda _m: None, spec_fp)
            self.assertFalse(outs.manifest.exists())

    def test_concurrent_reservation_cli_isolation_and_interruption_checkpoint(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            plan = self._make_plan(tmp)
            outs = self._outputs(tmp)
            pref = self._make_paired_ref(tmp, ("noise",), (0,))
            spec = bc.BCRunSpec(
                provenance=self._valid_prov(plan, pref),
                kinds=("noise",),
                phase_b_kinds=("noise",),
                seeds=(0,),
                cfg=syn.FitConfig(epochs=2),
            )
            barrier = threading.Barrier(2)
            outcomes: list[str] = []

            def worker() -> None:
                barrier.wait()
                try:
                    bc.run_bc(outs, lambda _m: None, spec)
                    outcomes.append("ok")
                except FileExistsError:
                    outcomes.append("exists")

            with mock.patch.object(bc, "fit_bc_fold", side_effect=self._stub_fit_bc_fold):
                t1, t2 = threading.Thread(target=worker), threading.Thread(target=worker)
                t1.start()
                t2.start()
                t1.join()
                t2.join()
            self.assertEqual(sorted(outcomes), ["exists", "ok"])

        with tempfile.TemporaryDirectory() as tmp:
            plan = self._make_plan(tmp)
            pref = self._make_paired_ref(tmp, ("noise",), (0, 1))
            valid = self._valid_prov(plan, pref)
            with self.assertRaises(ValueError):
                dataclasses.replace(valid, code_commit="TBD")
            outs2 = self._outputs(tmp)
            calls = 0

            def fail_on_second(
                fold: syn.Fold,
                seed: int,
                cfg: syn.FitConfig = syn.DEFAULT_FIT_CONFIG,
                *,
                run_phase_b: bool = True,
            ) -> bc.BCFoldResult:
                nonlocal calls
                calls += 1
                if calls == 2:
                    raise KeyboardInterrupt("simulated mid-run interruption")
                return self._stub_fit_bc_fold(fold, seed, cfg, run_phase_b=run_phase_b)

            spec2 = bc.BCRunSpec(
                provenance=valid,
                kinds=("noise",),
                phase_b_kinds=("noise",),
                seeds=(0, 1),
                cfg=syn.FitConfig(epochs=2),
            )
            with mock.patch.object(bc, "fit_bc_fold", side_effect=fail_on_second), \
                    self.assertRaises(KeyboardInterrupt):
                bc.run_bc(outs2, lambda _m: None, spec2)
            manifest = json.loads(outs2.manifest.read_text())
            self.assertEqual(manifest["status"], "interrupted")
            self.assertEqual(manifest["completed_runs"], 1)
            for key, fname in manifest["checkpoint_files"].items():
                self.assertEqual(bc._file_sha256(outs2.manifest.parent / fname), manifest["output_sha256"][key])

        with mock.patch.object(syn, "reproduction", side_effect=AssertionError("must not run historical")), \
                mock.patch.object(paired, "run_paired", side_effect=AssertionError("must not run paired")), \
                mock.patch.object(bc, "run_bc", side_effect=AssertionError("must not run bc")):
            for bad_argv in ([], ["--help"], ["--bogus"], ["--base", "e8aa03c2"]):
                with self.assertRaises(SystemExit), \
                        contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                    bc.main(bad_argv)


class BCHostLauncherTests(unittest.TestCase):
    def _mock_cmd(self, argv: list[str], *, cwd: Path) -> str:
        del cwd
        if argv[:3] == ["git", "rev-parse", "origin/main"]:
            return "e8aa03c200000000000000000000000000000000"
        if argv[:3] == ["git", "rev-parse", "HEAD"]:
            return "e8aa03c200000000000000000000000000000000"
        if argv[:3] == ["git", "status", "--porcelain"]:
            return " M .gitignore"
        if argv[:3] == ["docker", "image", "inspect"]:
            return "sha256:" + "c" * 64
        raise AssertionError(f"unexpected command: {argv}")

    def test_stdlib_only_and_no_real_data_references(self) -> None:
        src = (PROJECT / "scripts" / "diagnostics" / "d066_bc_launch.py").read_text()
        for banned in ("import numpy", "import torch", "import pandas", '"data"', "'data'", "/data/", "verification/6a", "read_csv"):
            self.assertNotIn(banned, src)

    def test_dry_run_mounts_and_pins_paired_reference_snapshots_outside_repo(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            plan_file = Path(tmp) / "amendment-plan.md"
            plan_file.write_text("# Wave B+C plan\n")
            snap_dir = Path(tmp) / "vault-snaps"

            with mock.patch.object(bc_launch, "_run_cmd", side_effect=self._mock_cmd):
                buf = io.StringIO()
                with contextlib.redirect_stdout(buf):
                    rc = bc_launch.main([
                        "--dry-run", "--plan-file", str(plan_file),
                        "--snapshot-dir", str(snap_dir),
                        "--kinds", "noise", "strong",
                        "--phase-b-kinds", "noise", "strong",
                        "--seeds", "0",
                    ])
                self.assertEqual(rc, 0)
                self.assertFalse(snap_dir.exists())
                parsed = json.loads(buf.getvalue())
                self.assertEqual(parsed["image_id"], "sha256:" + "c" * 64)
                self.assertEqual(parsed["plan_sha256"], bc_launch._file_sha256(plan_file))
                self.assertEqual(
                    parsed["paired_manifest_sha256"],
                    bc_launch._file_sha256(PROJECT / "verification" / "d066-leakdown" / "paired-manifest.json"),
                )
                self.assertEqual(
                    parsed["paired_csv_sha256"],
                    bc_launch._file_sha256(PROJECT / "verification" / "d066-leakdown" / "paired.csv"),
                )
                self.assertEqual(
                    parsed["paired_predictions_sha256"],
                    bc_launch._file_sha256(PROJECT / "verification" / "d066-leakdown" / "paired-predictions.npz"),
                )
                argv = parsed["docker_argv"]
                self.assertIn("sha256:" + "c" * 64, argv)
                self.assertIn("scripts/diagnostics/d066_leakdown.py", argv)
                self.assertTrue(any(a.endswith(",target=/plan/amendment-plan.md,readonly") for a in argv))
                self.assertTrue(any(a.endswith(",target=/paired-ref/paired-manifest.json,readonly") for a in argv))
                self.assertTrue(any(a.endswith(",target=/paired-ref/paired.csv,readonly") for a in argv))
                self.assertTrue(any(a.endswith(",target=/paired-ref/paired-predictions.npz,readonly") for a in argv))
                self.assertIn("--expected-paired-manifest-sha256", argv)
                self.assertIn("--expected-paired-predictions-sha256", argv)

                plan = bc_launch.derive_host_launch_plan(
                    plan_file,
                    bc_launch.BCHostLaunchOptions(
                        snapshot_dir=snap_dir,
                        kinds=("noise", "strong"),
                        phase_b_kinds=("noise", "strong"),
                        seeds=(0,),
                    ),
                )
                snaps = bc_launch.snapshot_executed_sources(plan)
                self.assertEqual(set(snaps), {"generator", "paired", "runner", "test", "launcher"})
                self.assertEqual(bc_launch._file_sha256(Path(snaps["runner"])), plan.runner_sha256)

                bad_plan = dataclasses.replace(plan, snapshot_dir=str(PROJECT / "verification" / "snaps"))
                with self.assertRaises(ValueError):
                    bc_launch.snapshot_executed_sources(bad_plan)

                # Launcher rejects an internally consistent replaced paired manifest with a non-pinned digest.
                fake_root = Path(tmp) / "fake_repo"
                for rel in (
                    "scripts/diagnostics/d066_synthetic.py",
                    "scripts/diagnostics/d066_paired.py",
                    "scripts/diagnostics/d066_leakdown.py",
                    "tests/tooling/test_d066_leakdown_bc.py",
                ):
                    dst = fake_root / rel
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    dst.write_bytes((PROJECT / rel).read_bytes())
                ver_dst = fake_root / "verification" / "d066-leakdown"
                ver_dst.mkdir(parents=True, exist_ok=True)
                (ver_dst / "paired.csv").write_text("fold,seed\nnoise,0\n")
                (ver_dst / "paired-predictions.npz").write_bytes(b"replaced-archive")
                (ver_dst / "paired-manifest.json").write_text(json.dumps({
                    "status": "complete",
                    "output_sha256": {
                        "paired_csv": bc_launch._file_sha256(ver_dst / "paired.csv"),
                        "paired_predictions_npz": bc_launch._file_sha256(ver_dst / "paired-predictions.npz"),
                    },
                }))
                with self.assertRaisesRegex(ValueError, "pinned"):
                    bc_launch.derive_host_launch_plan(
                        plan_file,
                        bc_launch.BCHostLaunchOptions(project_root=fake_root, snapshot_dir=snap_dir),
                    )

        for bad_argv in ([], ["--help"], ["--dry", "--plan-file", "x"]):
            with self.assertRaises(SystemExit), \
                    contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                bc_launch.main(bad_argv)


if __name__ == "__main__":
    unittest.main()
