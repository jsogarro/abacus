"""Amendment A Wave D tests: learnability generator, nesting, common test, nuisance correlation, controls, audit, and launcher."""

from __future__ import annotations

import ast
import builtins
from collections.abc import Mapping
import contextlib
import csv
import dataclasses
import hashlib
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

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT / "scripts" / "diagnostics"))
import d066_d_launch as d_launch  # noqa: E402
import d066_leakdown as bc  # noqa: E402
import d066_learnability as learn  # noqa: E402
import d066_paired as paired  # noqa: E402
import d066_synthetic as syn  # noqa: E402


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


class LearnabilityGeneratorTests(unittest.TestCase):
    def test_predeclared_grid_constants_and_120_cell_count(self) -> None:
        self.assertEqual(learn.D_CONDITIONS, ("noise", "strong"))
        self.assertEqual(learn.D_TRAIN_SIZES, (109, 218, 436))
        self.assertEqual(learn.D_MASTER_TRAIN, 436)
        self.assertEqual(learn.D_N_TEST, 500)
        self.assertEqual(learn.D_NUISANCE_COUNTS, (29, 5))
        self.assertEqual(learn.D_NUISANCE_REGIMES, ("iid", "persistent_correlated"))
        self.assertEqual(learn.D_SEEDS, (0, 1, 2, 3, 4))
        self.assertEqual(learn.D_NUISANCE_RHO, 0.9)
        self.assertEqual(learn.D_NUISANCE_PAIRWISE_CORR, 0.3)

        cells = learn.build_cell_grid()
        self.assertEqual(len(cells), 120)
        self.assertEqual(len(set(cells)), 120)
        self.assertEqual({c.n_nodes for c in cells}, {31, 7})
        for cell in cells:
            self.assertEqual(cell.n_nodes, 2 + cell.n_nuisance)

    def test_nested_train_prefixes_and_common_held_out_set_across_b_kills_mutants(self) -> None:
        with forbid_real_data():
            master = learn.make_learnability_master(
                0, "strong", n_nuisance=5, nuisance_regime="persistent_correlated",
            )
            folds = {b: learn.slice_train_prefix(master, b) for b in learn.D_TRAIN_SIZES}

        self.assertEqual(master.n_nodes, 7)
        self.assertEqual(tuple(folds[109].x_train.shape), (109, syn.T, 7, syn.FEATURES))
        self.assertEqual(tuple(folds[218].x_train.shape), (218, syn.T, 7, syn.FEATURES))
        self.assertEqual(tuple(folds[436].x_train.shape), (436, syn.T, 7, syn.FEATURES))

        # Exact prefix nesting: 109 is prefix of 218 which is prefix of 436.
        for small, big in ((109, 218), (218, 436), (109, 436)):
            self.assertTrue(torch.equal(folds[small].x_train, folds[big].x_train[:small]))
            np.testing.assert_array_equal(folds[small].f_train, folds[big].f_train[:small])
            np.testing.assert_array_equal(folds[small].y_train, folds[big].y_train[:small])
            np.testing.assert_array_equal(folds[small].nbr_train, folds[big].nbr_train[:small])

        # Exact common 500-row held-out set across all B values.
        for b in (218, 436):
            self.assertTrue(torch.equal(folds[109].x_test, folds[b].x_test))
            np.testing.assert_array_equal(folds[109].f_test, folds[b].f_test)
            np.testing.assert_array_equal(folds[109].y_test, folds[b].y_test)
            np.testing.assert_array_equal(folds[109].nbr_test, folds[b].nbr_test)
            self.assertEqual(len(folds[b].y_test), 500)

        # Mutant 1: non-nested redraw by B (like calling syn.make_fold separately per B) breaks nesting and common test.
        redraw_109 = syn.make_fold(0, "strong", n_train=109, n_test=500, n_nodes=7)
        redraw_218 = syn.make_fold(0, "strong", n_train=218, n_test=500, n_nodes=7)
        self.assertFalse(torch.equal(redraw_109.x_train, redraw_218.x_train[:109]))
        self.assertFalse(np.array_equal(redraw_109.y_test, redraw_218.y_test))

        # Mutant 2: permuting or redrawing test set for B=218 is caught by assert_master_nesting_and_common_test.
        bad_folds = {
            **folds,
            218: dataclasses.replace(folds[218], y_test=folds[218].y_test[::-1].copy()),
        }
        with self.assertRaisesRegex(ValueError, "common held-out"):
            learn.verify_master_nesting(master, bad_folds)

        bad_prefix = {
            **folds,
            109: dataclasses.replace(folds[109], y_train=folds[109].y_train + 1.0),
        }
        with self.assertRaisesRegex(ValueError, "nested training prefix"):
            learn.verify_master_nesting(master, bad_prefix)

    def test_core_processes_labels_and_head_invariant_across_nuisance_counts_and_regimes(self) -> None:
        combos = [(n_nuis, reg) for n_nuis in learn.D_NUISANCE_COUNTS for reg in learn.D_NUISANCE_REGIMES]
        for cond in learn.D_CONDITIONS:
            masters = {
                (n_nuis, reg): learn.make_learnability_master(
                    2, cond, n_nuisance=n_nuis, nuisance_regime=reg, split=learn.SplitSizes(40, 30),
                )
                for n_nuis, reg in combos
            }
            ref = masters[(29, "iid")]
            ref_fold = ref.fold_master
            ref_ols = syn.build_head(ref_fold)
            ref_oracle = syn._oracle_predict(ref_fold)
            for key, m in masters.items():
                f = m.fold_master
                self.assertEqual(m.core_fingerprint, ref.core_fingerprint, f"core drift for {cond} {key}")
                self.assertTrue(torch.equal(f.x_train[:, :, :2, :], ref_fold.x_train[:, :, :2, :]))
                self.assertTrue(torch.equal(f.x_test[:, :, :2, :], ref_fold.x_test[:, :, :2, :]))
                np.testing.assert_array_equal(f.f_train, ref_fold.f_train)
                np.testing.assert_array_equal(f.f_test, ref_fold.f_test)
                np.testing.assert_array_equal(f.y_train, ref_fold.y_train)
                np.testing.assert_array_equal(f.y_test, ref_fold.y_test)
                np.testing.assert_array_equal(f.nbr_train, ref_fold.nbr_train)
                np.testing.assert_array_equal(f.nbr_test, ref_fold.nbr_test)
                # Identical core yields identical OLS head weights and exact oracle predictions.
                np.testing.assert_array_equal(
                    syn.build_head(f).linear.weight.detach().numpy(),
                    ref_ols.linear.weight.detach().numpy(),
                )
                np.testing.assert_array_equal(syn._oracle_predict(f), ref_oracle)

            # Mutated core mismatch across regimes is caught by verify_core_invariance.
            bad_f = dataclasses.replace(masters[(5, "iid")].fold_master, y_test=ref_fold.y_test + 0.1)
            bad_m = dataclasses.replace(
                masters[(5, "iid")],
                fold_master=bad_f,
                core_fingerprint=learn.core_fingerprint(bad_f),
            )
            with self.assertRaisesRegex(ValueError, "core invariance"):
                learn.verify_core_invariance([ref, bad_m])

        # Coupled-RNG mutant (like syn.make_fold drawing x with n_nodes first) leaks n_nodes into core draws.
        coupled_31 = syn.make_fold(2, "strong", n_train=40, n_test=30, n_nodes=31)
        coupled_7 = syn.make_fold(2, "strong", n_train=40, n_test=30, n_nodes=7)
        self.assertFalse(np.array_equal(coupled_31.y_test, coupled_7.y_test))

    def test_nuisance_regime_correlation_and_persistence_properties_and_kills_mutants(self) -> None:
        # Large synthetic draw for tight empirical verification of AR(1) rho=0.9 and innovation corr=0.3.
        iid_m = learn.make_learnability_master(
            1, "strong", n_nuisance=5, nuisance_regime="iid", split=learn.SplitSizes(600, 400),
        )
        pc_m = learn.make_learnability_master(
            1, "strong", n_nuisance=5, nuisance_regime="persistent_correlated", split=learn.SplitSizes(600, 400),
        )
        x_iid = np.concatenate([iid_m.fold_master.x_train.numpy(), iid_m.fold_master.x_test.numpy()], axis=0)
        x_pc = np.concatenate([pc_m.fold_master.x_train.numpy(), pc_m.fold_master.x_test.numpy()], axis=0)

        def lag1_corr(arr: np.ndarray) -> float:
            a = arr[:, :-1, :, :].reshape(-1)
            b = arr[:, 1:, :, :].reshape(-1)
            return float(np.corrcoef(a, b)[0, 1])

        def offdiag_node_corrs(arr: np.ndarray) -> np.ndarray:
            mat = np.transpose(arr, (2, 0, 1, 3)).reshape(arr.shape[2], -1)
            c = np.corrcoef(mat)
            m = c.shape[0]
            return c[np.triu_indices(m, k=1)]

        nuis_iid = x_iid[:, :, 2:, :]
        nuis_pc = x_pc[:, :, 2:, :]

        # iid nuisance: per-pair and per-channel lag-1 ~ 0, cross-node ~ 0, unit variance.
        self.assertLess(abs(lag1_corr(nuis_iid)), 0.03)
        self.assertLess(float(np.max(np.abs(offdiag_node_corrs(nuis_iid)))), 0.04)
        self.assertAlmostEqual(float(np.var(nuis_iid)), 1.0, delta=0.05)

        # persistent_correlated nuisance: check EVERY pair (j, k) and EVERY channel c in 0..5.
        rho = learn.D_NUISANCE_RHO
        innov_pc = (nuis_pc[:, 1:, :, :] - rho * nuis_pc[:, :-1, :, :]) / math.sqrt(1.0 - rho * rho)
        pair_corrs_5 = offdiag_node_corrs(innov_pc)
        self.assertEqual(len(pair_corrs_5), 10)
        self.assertLess(float(np.max(np.abs(pair_corrs_5 - 0.3))), 0.035)
        self.assertLess(float(np.max(np.abs(offdiag_node_corrs(nuis_pc) - 0.3))), 0.05)
        for ch in range(syn.FEATURES):
            ch_pc = nuis_pc[:, :, :, ch : ch + 1]
            ch_innov = innov_pc[:, :, :, ch : ch + 1]
            self.assertAlmostEqual(lag1_corr(ch_pc), rho, delta=0.03)
            self.assertAlmostEqual(float(np.var(ch_pc)), 1.0, delta=0.09)
            ch_pairs = offdiag_node_corrs(ch_innov)
            self.assertLess(float(np.max(np.abs(ch_pairs - 0.3))), 0.06)
        # Distinct feature channels remain independent.
        ch_mat = np.transpose(innov_pc, (3, 0, 1, 2)).reshape(syn.FEATURES, -1)
        ch_offdiag = np.corrcoef(ch_mat)[np.triu_indices(syn.FEATURES, k=1)]
        self.assertLess(float(np.max(np.abs(ch_offdiag))), 0.03)

        # CPI and NBR retain their declared processes and stay uncorrelated with nuisance nodes.
        cpi_pc = x_pc[:, :, syn.CPI : syn.CPI + 1, 0:1]
        nbr_pc = x_pc[:, :, syn.NBR : syn.NBR + 1, 0:1]
        self.assertAlmostEqual(lag1_corr(cpi_pc), 0.8, delta=0.03)
        self.assertAlmostEqual(lag1_corr(nbr_pc), 0.9, delta=0.03)
        cpi_vec = x_pc[:, :, syn.CPI, 0].reshape(-1)
        nbr_vec = x_pc[:, :, syn.NBR, 0].reshape(-1)
        for j in range(5):
            nuis_j = nuis_pc[:, :, j, 0].reshape(-1)
            self.assertLess(abs(float(np.corrcoef(cpi_vec, nuis_j)[0, 1])), 0.05)
            self.assertLess(abs(float(np.corrcoef(nbr_vec, nuis_j)[0, 1])), 0.05)

        # Noise condition NBR stays iid (lag-1 ~ 0) even under persistent_correlated nuisance regime.
        noise_pc = learn.make_learnability_master(
            1, "noise", n_nuisance=5, nuisance_regime="persistent_correlated", split=learn.SplitSizes(400, 200),
        )
        x_noise_pc = np.concatenate([noise_pc.fold_master.x_train.numpy(), noise_pc.fold_master.x_test.numpy()], axis=0)
        self.assertLess(abs(lag1_corr(x_noise_pc[:, :, syn.NBR : syn.NBR + 1, 0:1])), 0.04)

        # Verify N=31 (n_nuisance=29): test all 406 nuisance pairs separately for EACH feature channel 0..5.
        pc_29 = learn.make_learnability_master(
            3, "strong", n_nuisance=29, nuisance_regime="persistent_correlated", split=learn.SplitSizes(450, 250),
        )
        x_29 = np.concatenate([pc_29.fold_master.x_train.numpy(), pc_29.fold_master.x_test.numpy()], axis=0)[:, :, 2:, :]
        innov_29 = (x_29[:, 1:, :, :] - rho * x_29[:, :-1, :, :]) / math.sqrt(1.0 - rho * rho)
        for ch in range(syn.FEATURES):
            ch_pairs_29 = offdiag_node_corrs(innov_29[:, :, :, ch : ch + 1])
            self.assertEqual(len(ch_pairs_29), 406)
            self.assertAlmostEqual(float(ch_pairs_29.mean()), 0.3, delta=0.025)
            self.assertLess(float(np.max(np.abs(ch_pairs_29 - 0.3))), 0.06)
        ch_mat_29 = np.transpose(innov_29, (3, 0, 1, 2)).reshape(syn.FEATURES, -1)
        self.assertLess(float(np.max(np.abs(np.corrcoef(ch_mat_29)[np.triu_indices(syn.FEATURES, k=1)]))), 0.03)

        # Mutants killed:
        # 1) Zero-correlation AR(1) mutant fails per-pair 0.3 check.
        rng = np.random.default_rng(99)
        zero_corr_innov = rng.standard_normal(innov_pc.shape)
        self.assertLess(abs(float(offdiag_node_corrs(zero_corr_innov).mean())), 0.05)
        # 2) Heterogeneous-covariance mutant with exact grand mean 0.3 fools mean check but is killed by per-pair check.
        hetero_cov = np.array([
            [1.0, 0.6, 0.6, 0.1, 0.1],
            [0.6, 1.0, 0.6, 0.1, 0.1],
            [0.6, 0.6, 1.0, 0.1, 0.1],
            [0.1, 0.1, 0.1, 1.0, 0.6],
            [0.1, 0.1, 0.1, 0.6, 1.0],
        ], dtype=np.float64)
        self.assertAlmostEqual(float(hetero_cov[np.triu_indices(5, k=1)].mean()), 0.3, places=12)
        hetero_innov = np.einsum("mn,stnc->stmc", np.linalg.cholesky(hetero_cov), zero_corr_innov)
        hetero_pairs = offdiag_node_corrs(hetero_innov)
        self.assertAlmostEqual(float(hetero_pairs.mean()), 0.3, delta=0.03)
        self.assertGreater(float(np.max(np.abs(hetero_pairs - 0.3))), 0.20)
        # 3) Opposing-channel-error mutant outside first 5 nodes (N=29): fools pooled-channel AND first-5 checks, killed per-channel.
        base_29 = np.full((29, 29), 0.3, dtype=np.float64)
        np.fill_diagonal(base_29, 1.0)
        cov_even, cov_odd = base_29.copy(), base_29.copy()
        for idx in range(6, 28, 2):
            cov_even[idx, idx + 1] = cov_even[idx + 1, idx] = 0.55
            cov_odd[idx, idx + 1] = cov_odd[idx + 1, idx] = 0.05
        chol_even, chol_odd = np.linalg.cholesky(cov_even), np.linalg.cholesky(cov_odd)
        z_29 = rng.standard_normal(innov_29.shape)
        opp_29 = np.empty_like(z_29)
        for ch in range(syn.FEATURES):
            chol = chol_even if ch % 2 == 0 else chol_odd
            opp_29[:, :, :, ch] = np.einsum("mn,stn->stm", chol, z_29[:, :, :, ch])
        # Pooled across channels looks clean (< 0.05 error) and first 5 nodes look clean (< 0.06 error),
        # but per-channel 406-pair check kills it (> 0.20 error).
        self.assertLess(float(np.max(np.abs(offdiag_node_corrs(opp_29) - 0.3))), 0.05)
        self.assertLess(float(np.max(np.abs(offdiag_node_corrs(opp_29[:, :, :5, 0:1]) - 0.3))), 0.06)
        max_per_ch_err = max(
            float(np.max(np.abs(offdiag_node_corrs(opp_29[:, :, :, ch : ch + 1]) - 0.3)))
            for ch in range(syn.FEATURES)
        )
        self.assertGreater(max_per_ch_err, 0.20)
        # 4) Correlating CPI with nuisance mutant fails CPI-nuisance independence check.
        leaked_cpi = 0.5 * cpi_vec + 0.5 * nuis_pc[:, :, 0, 0].reshape(-1)
        self.assertGreater(abs(float(np.corrcoef(leaked_cpi, nuis_pc[:, :, 0, 0].reshape(-1))[0, 1])), 0.4)

    def test_train_and_test_namespaces_equal_size_rows_differ_and_kills_shared_ns_mutants(self) -> None:
        for regime in learn.D_NUISANCE_REGIMES:
            m = learn.make_learnability_master(
                0, "strong", n_nuisance=5, nuisance_regime=regime, split=learn.SplitSizes(40, 40),
            )
            fm = m.fold_master
            self.assertFalse(torch.equal(fm.x_train[:, :, :2, :], fm.x_test[:, :, :2, :]))
            self.assertFalse(torch.equal(fm.x_train[:, :, 2:, :], fm.x_test[:, :, 2:, :]))
            self.assertFalse(np.array_equal(fm.f_train, fm.f_test))
            self.assertFalse(np.array_equal(fm.y_train, fm.y_test))
            self.assertFalse(np.array_equal(fm.nbr_train, fm.nbr_test))

            # Mutant A: equating _CORE_TEST_NS to _CORE_TRAIN_NS makes core train/test identical.
            with mock.patch.object(learn, "_CORE_TEST_NS", learn._CORE_TRAIN_NS):
                m_core_dup = learn.make_learnability_master(
                    0, "strong", n_nuisance=5, nuisance_regime=regime, split=learn.SplitSizes(40, 40),
                )
            self.assertTrue(torch.equal(m_core_dup.fold_master.x_train[:, :, :2, :], m_core_dup.fold_master.x_test[:, :, :2, :]))
            np.testing.assert_array_equal(m_core_dup.fold_master.y_train, m_core_dup.fold_master.y_test)

            # Mutant B: equating _NUIS_TEST_NS to _NUIS_TRAIN_NS makes nuisance train/test identical.
            with mock.patch.object(learn, "_NUIS_TEST_NS", learn._NUIS_TRAIN_NS):
                m_nuis_dup = learn.make_learnability_master(
                    0, "strong", n_nuisance=5, nuisance_regime=regime, split=learn.SplitSizes(40, 40),
                )
            self.assertTrue(torch.equal(m_nuis_dup.fold_master.x_train[:, :, 2:, :], m_nuis_dup.fold_master.x_test[:, :, 2:, :]))

    def test_train_and_test_streams_independent_and_invalid_inputs_rejected(self) -> None:
        a = learn.make_learnability_master(0, "strong", n_nuisance=5, nuisance_regime="iid", split=learn.SplitSizes(40, 20))
        b = learn.make_learnability_master(0, "strong", n_nuisance=5, nuisance_regime="iid", split=learn.SplitSizes(40, 50))
        c = learn.make_learnability_master(0, "strong", n_nuisance=5, nuisance_regime="iid", split=learn.SplitSizes(25, 20))
        self.assertTrue(torch.equal(a.fold_master.x_train, b.fold_master.x_train))
        np.testing.assert_array_equal(a.fold_master.y_train, b.fold_master.y_train)
        self.assertTrue(torch.equal(a.fold_master.x_test, c.fold_master.x_test))
        np.testing.assert_array_equal(a.fold_master.y_test, c.fold_master.y_test)

        with self.assertRaises(ValueError):
            learn.make_learnability_master(0, "signal", n_nuisance=5, nuisance_regime="iid")
        with self.assertRaises(ValueError):
            learn.make_learnability_master(0, "strong", n_nuisance=0, nuisance_regime="iid")
        with self.assertRaises(ValueError):
            learn.make_learnability_master(0, "strong", n_nuisance=5, nuisance_regime="bogus")
        with self.assertRaises(ValueError):
            learn.make_learnability_master(-1, "strong", n_nuisance=5, nuisance_regime="iid")
        with self.assertRaises(ValueError):
            learn.slice_train_prefix(a, 41)
        with self.assertRaises(ValueError):
            learn.slice_train_prefix(a, 1)


class LearnabilityFitControlTests(unittest.TestCase):
    def test_fit_d_cell_reuses_bc_on_same_fold_and_preserves_stage_identities(self) -> None:
        syn.configure_cpu()
        master = learn.make_learnability_master(
            0, "strong", n_nuisance=5, nuisance_regime="persistent_correlated", split=learn.SplitSizes(24, 20),
        )
        fold = learn.slice_train_prefix(master, 20)
        cell_id = learn.DCellId("strong", 20, 5, "persistent_correlated", 0)
        cfg = syn.FitConfig(epochs=2, hidden=4)

        c2_calls = 0
        probe_calls: list[tuple[str, int, str]] = []
        real_c2 = bc._fit_c2_full
        real_probe = bc._probe_model_stages

        def spy_c2(*args: object, **kwargs: object) -> bc._VariantFit:
            nonlocal c2_calls
            c2_calls += 1
            return real_c2(*args, **kwargs)  # type: ignore[arg-type]

        def spy_probe(ctx: bc._ProbeContext, model: object, head: object, model_state: str) -> list[bc.StageProbeRecord]:
            probe_calls.append((model_state, len(ctx.fold.y_train), syn.fold_fingerprint(ctx.fold)["combined"]))
            return real_probe(ctx, model, head, model_state)  # type: ignore[arg-type]

        with forbid_real_data(), \
                mock.patch.object(bc, "_fit_c2_full", side_effect=spy_c2), \
                mock.patch.object(bc, "_probe_model_stages", side_effect=spy_probe):
            res = learn.fit_d_cell(cell_id, fold, cfg)

        self.assertEqual(c2_calls, 1)
        expected_fp = syn.fold_fingerprint(fold)["combined"]
        self.assertEqual(probe_calls, [("trained", 20, expected_fp), ("untrained", 20, expected_fp)])
        self.assertEqual(res.cell_id, cell_id)
        self.assertEqual(res.fold_fingerprint["combined"], expected_fp)
        self.assertEqual(len(res.stage_records), 2 * len(bc.ALL_STAGES))

        by_key = {(s.model_state, s.stage): s for s in res.stage_records}
        np.testing.assert_array_equal(by_key[("trained", "B8_forecast")].pred_test, res.pred_full)
        np.testing.assert_array_equal(by_key[("untrained", "B8_forecast")].pred_test, res.pred_ols_start)
        np.testing.assert_array_equal(by_key[("untrained", "B7_g_cpi_raw")].pred_test, res.pred_ols_start)
        np.testing.assert_allclose(
            by_key[("trained", "B0_oracle_residual_control")].pred_test, res.pred_oracle, rtol=1e-10, atol=1e-10,
        )
        np.testing.assert_array_equal(
            by_key[("trained", "B1_input")].pred_test, by_key[("untrained", "B1_input")].pred_test,
        )
        self.assertEqual(res.recoverable_status, "defined")
        expected_share = (res.mse_ols_start - res.mse_full) / (res.mse_ols_start - res.mse_oracle)
        self.assertAlmostEqual(float(res.recoverable_full or 0.0), expected_share, places=12)

        # Wrong-fold mutant: if C2 receives a different fold, fit_d_cell rejects the fold mismatch.
        wrong_fold = learn.slice_train_prefix(
            learn.make_learnability_master(1, "strong", n_nuisance=5, nuisance_regime="iid", split=learn.SplitSizes(24, 20)),
            20,
        )

        def mutant_wrong_fold(_f: syn.Fold, seed: int, fit_cfg: syn.FitConfig) -> bc._VariantFit:
            return real_c2(wrong_fold, seed, fit_cfg)

        with mock.patch.object(bc, "_fit_c2_full", side_effect=mutant_wrong_fold), \
                self.assertRaisesRegex(RuntimeError, "exact shared Fold"):
            learn.fit_d_cell(cell_id, fold, cfg)

        # Wrong-B intermediate ridge mutant with the exact same held-out test rows must be killed.
        wrong_b_fold = learn.slice_train_prefix(master, 12)
        self.assertTrue(torch.equal(wrong_b_fold.x_test, fold.x_test))
        np.testing.assert_array_equal(wrong_b_fold.y_test, fold.y_test)

        def mutant_wrong_b_intermediate_probe(
            ctx: bc._ProbeContext,
            model: object,
            head: object,
            model_state: str,
        ) -> list[bc.StageProbeRecord]:
            true_recs = real_probe(ctx, model, head, model_state)  # type: ignore[arg-type]
            if model_state != "trained":
                return true_recs
            wrong_ctx = bc._ProbeContext(
                wrong_b_fold, ctx.seed, ctx.ols_start_train[:12], ctx.ols_start_test, ctx.mse_ols, ctx.mse_oracle,
            )
            wrong_by_stage = {r.stage: r for r in real_probe(wrong_ctx, model, head, model_state)}  # type: ignore[arg-type]
            return [wrong_by_stage[r.stage] if r.stage == "B2_tcn_h0_nbr" else r for r in true_recs]

        with mock.patch.object(bc, "_probe_model_stages", side_effect=mutant_wrong_b_intermediate_probe), \
                self.assertRaisesRegex(RuntimeError, "B-prefix binding"):
            learn.fit_d_cell(cell_id, fold, cfg)

    def test_train_only_invariance_kills_test_label_and_feature_leak_mutants(self) -> None:
        syn.configure_cpu()
        master = learn.make_learnability_master(
            0, "strong", n_nuisance=5, nuisance_regime="iid", split=learn.SplitSizes(24, 16),
        )
        base = learn.slice_train_prefix(master, 20)
        cell_id = learn.DCellId("strong", 20, 5, "iid", 0)
        cfg = syn.FitConfig(epochs=2, hidden=4)

        y_alt = base.y_test.copy()
        y_alt[1:] += 250.0
        fold_y_alt = dataclasses.replace(base, y_test=y_alt)

        x_alt = base.x_test.clone()
        x_alt[1:] += 40.0
        f_alt = base.f_test.copy()
        f_alt[1:] -= 30.0
        nbr_alt = base.nbr_test.copy()
        nbr_alt[1:] += 15.0
        fold_x_alt = dataclasses.replace(base, x_test=x_alt, f_test=f_alt, nbr_test=nbr_alt)

        res_base = learn.fit_d_cell(cell_id, base, cfg)
        res_y = learn.fit_d_cell(cell_id, fold_y_alt, cfg)
        res_x = learn.fit_d_cell(cell_id, fold_x_alt, cfg)

        for alt in (res_y, res_x):
            self.assertEqual(res_base.trained_state_sha256, alt.trained_state_sha256)
            self.assertEqual(res_base.pred_ols_start[0], alt.pred_ols_start[0])
            self.assertEqual(res_base.pred_full[0], alt.pred_full[0])
            self.assertEqual(res_base.pred_oracle[0], alt.pred_oracle[0])
            base_st = {(s.model_state, s.stage): s for s in res_base.stage_records}
            alt_st = {(s.model_state, s.stage): s for s in alt.stage_records}
            for key, rec in base_st.items():
                self.assertEqual(rec.selected_alpha, alt_st[key].selected_alpha)
                self.assertEqual(rec.pred_test[0], alt_st[key].pred_test[0])

        # Test-row-oracle-fit mutant shifts sentinel row 0 prediction when y_test[1:] changes.
        def mutant_test_row_oracle(fold_in: syn.Fold) -> float:
            a = np.column_stack([np.ones(len(fold_in.y_test)), fold_in.f_test, fold_in.nbr_test])
            coef = np.linalg.lstsq(a, fold_in.y_test, rcond=None)[0]
            return float((a @ coef)[0])

        self.assertNotEqual(mutant_test_row_oracle(base), mutant_test_row_oracle(fold_y_alt))

    def test_noise_recoverable_is_blank_and_nonpositive_gap_is_undefined(self) -> None:
        syn.configure_cpu()
        master = learn.make_learnability_master(
            0, "noise", n_nuisance=5, nuisance_regime="iid", split=learn.SplitSizes(24, 16),
        )
        fold = learn.slice_train_prefix(master, 20)
        res = learn.fit_d_cell(learn.DCellId("noise", 20, 5, "iid", 0), fold, syn.FitConfig(epochs=1, hidden=4))
        self.assertIsNone(res.recoverable_full)
        self.assertEqual(res.recoverable_status, "not_applicable_noise")
        for st in res.stage_records:
            self.assertIsNone(st.recoverable_share)
            self.assertEqual(st.recoverable_status, "not_applicable_noise")

        # Strong cell with oracle worse than OLS-start must mark share undefined, never divide by <= 0.
        strong_m = learn.make_learnability_master(
            0, "strong", n_nuisance=5, nuisance_regime="iid", split=learn.SplitSizes(24, 16),
        )
        s_fold = learn.slice_train_prefix(strong_m, 20)
        with mock.patch.object(syn, "_oracle_predict", return_value=s_fold.y_test + 100.0):
            s_res = learn.fit_d_cell(
                learn.DCellId("strong", 20, 5, "iid", 0), s_fold, syn.FitConfig(epochs=1, hidden=4),
            )
        self.assertIsNone(s_res.recoverable_full)
        self.assertEqual(s_res.recoverable_status, "undefined_nonpositive_gap")
        self.assertTrue(all(st.recoverable_share is None for st in s_res.stage_records))


class LearnabilitySummaryTests(unittest.TestCase):
    def _stub_cell(
        self,
        condition: str,
        seed: int,
        mse_ols: float,
        mse_full: float,
        mse_oracle: float,
        *,
        n_train: int = 109,
        n_nuisance: int = 29,
        regime: str = "iid",
    ) -> learn.DCellResult:
        cid = learn.DCellId(condition, n_train, n_nuisance, regime, seed)
        if condition == "noise":
            rec, status = None, "not_applicable_noise"
        else:
            rec = paired.recoverable_share(mse_ols, mse_full, mse_oracle)
            status = "defined" if rec is not None else "undefined_nonpositive_gap"
        y = np.zeros(4, dtype=np.float64)
        stages = tuple(
            bc.StageProbeRecord(
                fold=condition,
                seed=seed,
                model_state=mode,
                stage=stage,
                is_control=stage in bc.CONTROL_STAGES,
                mse_stage=mse_full if stage == "B8_forecast" and mode == "trained" else mse_ols,
                mse_ols_start=mse_ols,
                mse_oracle=mse_oracle,
                ratio_vs_ols_start=(mse_full if stage == "B8_forecast" and mode == "trained" else mse_ols) / mse_ols,
                delta_vs_ols_start=(mse_full if stage == "B8_forecast" and mode == "trained" else mse_ols) - mse_ols,
                recoverable_share=None if condition == "noise" else (rec if stage == "B8_forecast" and mode == "trained" else (0.8 if stage == "B1_input" else 0.0)),
                recoverable_status=status,
                selected_alpha=None if stage in bc.RAW_STAGES else 1.0,
                train_loo_mse=None if stage in bc.RAW_STAGES else 0.5,
                pred_test=y.copy(),
            )
            for mode in ("trained", "untrained")
            for stage in bc.ALL_STAGES
        )
        return learn.DCellResult(
            cell_id=cid,
            mse_ols_start=mse_ols,
            mse_full=mse_full,
            mse_oracle=mse_oracle,
            recoverable_full=rec,
            recoverable_status=status,
            g_max_full=0.1,
            init_model_sha256="a" * 64,
            trained_model_sha256="b" * 64,
            trained_state_sha256="c" * 64,
            fold_fingerprint={"combined": "d" * 64, "y_test": "e" * 64},
            test_set_sha256="f" * 64,
            y_test=y.copy(),
            pred_ols_start=y.copy(),
            pred_full=y.copy(),
            pred_oracle=y.copy(),
            stage_records=stages,
        )

    def test_summarize_d_five_seed_recovery_noise_control_and_valid_seed_gate(self) -> None:
        cells = [
            *[self._stub_cell("strong", s, 5.0, 4.0 - 0.1 * s, 1.0) for s in range(5)],
            *[self._stub_cell("noise", s, 1.0, 1.01 + 0.005 * s, 0.99) for s in range(5)],
        ]
        summary = learn.summarize_d(cells)
        grp = summary["by_cell_group"]["B109_nuis29_iid"]  # type: ignore[index]
        self.assertEqual(grp["strong"]["n_seeds"], 5)
        self.assertEqual(grp["strong"]["n_valid_recoverable_seeds"], 5)
        # Shares for s=0..4 are (5-(4-0.1s))/4 = 0.25, 0.275, 0.30, 0.325, 0.35 -> mean 0.30
        self.assertAlmostEqual(grp["strong"]["recoverable_full"]["mean"], 0.30, places=12)
        self.assertAlmostEqual(grp["strong"]["mse_oracle"]["mean"], 1.0, places=12)
        # Noise ratios: 1.01, 1.015, 1.02, 1.025, 1.03 -> mean 1.02 (exact boundary passes!)
        self.assertAlmostEqual(grp["noise"]["ratio_full_vs_ols_start"]["mean"], 1.02, places=12)
        self.assertFalse(grp["noise"]["noise_parity_failure"])
        self.assertIsNone(grp["noise"]["recoverable_full"])
        ranking = grp["phase_b_stage_ranking"]
        self.assertNotIn("noise_mean_full_vs_head_ratio", ranking)
        self.assertAlmostEqual(ranking["noise_mean_full_vs_ols_start_ratio"], 1.02, places=12)
        self.assertFalse(ranking["noise_parity_failure"])

        # Pushing one noise seed slightly above 1.02 trips noise_parity_failure in both noise summary and ranking.
        cells_bad_noise = [*cells[:-1], self._stub_cell("noise", 4, 1.0, 1.035, 0.99)]
        expected_bad_mean = float(np.mean([1.01, 1.015, 1.02, 1.025, 1.035]))
        grp_bad = learn.summarize_d(cells_bad_noise)["by_cell_group"]["B109_nuis29_iid"]  # type: ignore[index]
        self.assertTrue(grp_bad["noise"]["noise_parity_failure"])
        self.assertNotIn("noise_mean_full_vs_head_ratio", grp_bad["phase_b_stage_ranking"])
        self.assertAlmostEqual(
            grp_bad["phase_b_stage_ranking"]["noise_mean_full_vs_ols_start_ratio"], expected_bad_mean, places=12,
        )
        self.assertTrue(grp_bad["phase_b_stage_ranking"]["noise_parity_failure"])

        # One seed with non-positive oracle gap suppresses 5-seed mean recoverable share & stage ranking.
        cells_4valid = [*cells[:4], self._stub_cell("strong", 4, 5.0, 4.0, 5.5), *cells[5:]]
        grp_4 = learn.summarize_d(cells_4valid)["by_cell_group"]["B109_nuis29_iid"]  # type: ignore[index]
        self.assertEqual(grp_4["strong"]["n_valid_recoverable_seeds"], 4)
        self.assertIsNone(grp_4["strong"]["recoverable_full"])
        self.assertEqual(grp_4["phase_b_stage_ranking"]["status"], "no stage identified")


class LearnabilityRunnerAuditTests(unittest.TestCase):
    def _make_plan(self, tmp: str) -> Path:
        p = Path(tmp) / "amendment-plan.md"
        p.write_text("# Amendment A Wave D plan\n")
        return p

    def _outputs(self, tmp: str) -> learn.LearnabilityOutputs:
        root = Path(tmp) / "out"
        return learn.LearnabilityOutputs(
            learnability_csv=root / "learnability.csv",
            stages_csv=root / "learnability-stages.csv",
            manifest=root / "d-manifest.json",
            predictions=root / "d-predictions.npz",
        )

    def _baseline_ref(self) -> learn.BaselineEvidenceReference:
        ver = PROJECT / "verification" / "d066-leakdown"
        return learn.BaselineEvidenceReference(
            paired_manifest_file=ver / "paired-manifest.json",
            paired_csv_file=ver / "paired.csv",
            paired_predictions_file=ver / "paired-predictions.npz",
            bc_manifest_file=ver / "bc-manifest.json",
            bc_stages_file=ver / "stages.csv",
            bc_decomposition_file=ver / "decomposition.csv",
            bc_dynamics_file=ver / "dynamics.csv",
            bc_predictions_file=ver / "bc-predictions.npz",
            expected_paired_manifest_sha256=learn._file_sha256(ver / "paired-manifest.json"),
            expected_bc_manifest_sha256=learn._file_sha256(ver / "bc-manifest.json"),
            expected_paired_helper_sha256=learn._file_sha256(PROJECT / "scripts" / "diagnostics" / "d066_paired.py"),
            expected_bc_helper_sha256=learn._file_sha256(PROJECT / "scripts" / "diagnostics" / "d066_leakdown.py"),
        )

    def _make_receipt(
        self,
        tmp: str,
        plan: Path,
        *,
        image_id: str | None = None,
        overrides: dict[str, object] | None = None,
    ) -> Path:
        ver = PROJECT / "verification" / "d066-leakdown"
        p_man = json.loads((ver / "paired-manifest.json").read_text())
        payload: dict[str, object] = {
            "wave": "D",
            "status": "approved",
            "image_id": p_man["image_id"] if image_id is None else image_id,
            "plan_sha256": learn._file_sha256(plan),
            "synthetic_sha256": learn._file_sha256(PROJECT / "scripts" / "diagnostics" / "d066_synthetic.py"),
            "paired_sha256": learn._file_sha256(PROJECT / "scripts" / "diagnostics" / "d066_paired.py"),
            "bc_leakdown_sha256": learn._file_sha256(PROJECT / "scripts" / "diagnostics" / "d066_leakdown.py"),
            "learnability_sha256": learn._file_sha256(PROJECT / "scripts" / "diagnostics" / "d066_learnability.py"),
            "test_sha256": learn._file_sha256(PROJECT / "tests" / "tooling" / "test_d066_learnability.py"),
            "launcher_sha256": learn._file_sha256(PROJECT / "scripts" / "diagnostics" / "d066_d_launch.py"),
            "paired_manifest_sha256": learn.PINNED_PAIRED_MANIFEST_SHA256,
            "bc_manifest_sha256": learn.PINNED_BC_MANIFEST_SHA256,
        }
        if overrides:
            payload.update(overrides)
        receipt = Path(tmp) / "d066-d-approved-receipt.json"
        receipt.write_text(json.dumps(payload, indent=2) + "\n")
        return receipt

    def _valid_prov(
        self,
        plan: Path,
        baseline_ref: learn.BaselineEvidenceReference | None = None,
        receipt: Path | None = None,
    ) -> learn.LearnabilityProvenance:
        ver = PROJECT / "verification" / "d066-leakdown"
        p_man = json.loads((ver / "paired-manifest.json").read_text())
        rec_path = self._make_receipt(str(plan.parent), plan) if receipt is None else receipt
        return learn.LearnabilityProvenance(
            base_commit=p_man["base_commit"],
            head_commit=p_man["head_commit"],
            code_commit=p_man["code_commit"],
            image=p_man["image"],
            image_id=p_man["image_id"],
            plan_file=plan,
            plan_sha256=learn._file_sha256(plan),
            expected_synthetic_sha256=learn._file_sha256(PROJECT / "scripts" / "diagnostics" / "d066_synthetic.py"),
            expected_learnability_sha256=learn._file_sha256(PROJECT / "scripts" / "diagnostics" / "d066_learnability.py"),
            expected_test_sha256=learn._file_sha256(PROJECT / "tests" / "tooling" / "test_d066_learnability.py"),
            expected_launcher_sha256=learn._file_sha256(PROJECT / "scripts" / "diagnostics" / "d066_d_launch.py"),
            approval_receipt_file=rec_path,
            expected_receipt_sha256=learn._file_sha256(rec_path),
            baseline_ref=self._baseline_ref() if baseline_ref is None else baseline_ref,
        )

    @staticmethod
    def _stub_fit_d_cell(
        cell_id: learn.DCellId,
        fold: syn.Fold,
        cfg: syn.FitConfig = syn.DEFAULT_FIT_CONFIG,
    ) -> learn.DCellResult:
        del cfg
        fp = syn.fold_fingerprint(fold)
        test_fp = learn.test_set_fingerprint(fold)["combined"]
        # Deterministic core-only OLS-start and oracle (depends only on core f/y/nbr, invariant across nuisance).
        f_tr = np.column_stack([np.ones(len(fold.y_train)), fold.f_train])
        f_te = np.column_stack([np.ones(len(fold.y_test)), fold.f_test])
        head_c = np.linalg.lstsq(f_tr, fold.y_train, rcond=None)[0]
        pred_ols = (f_te @ head_c).astype(np.float64)
        pred_oracle = syn._oracle_predict(fold).astype(np.float64)
        # Full model varies slightly with nuisance count/regime and B.
        gain = 0.2 if cell_id.condition == "strong" else -0.005
        pred_full = (pred_ols + gain * (pred_oracle - pred_ols)).astype(np.float64)
        mse_ols = bc._mse(pred_ols, fold.y_test)
        mse_full = bc._mse(pred_full, fold.y_test)
        mse_oracle = bc._mse(pred_oracle, fold.y_test)
        if cell_id.condition == "noise":
            rec, status = None, "not_applicable_noise"
        else:
            rec = paired.recoverable_share(mse_ols, mse_full, mse_oracle)
            status = "defined" if rec is not None else "undefined_nonpositive_gap"

        b1_pred = (pred_ols + 0.7 * (pred_oracle - pred_ols)).astype(np.float64)
        stages: list[bc.StageProbeRecord] = []
        for mode in ("trained", "untrained"):
            for stage in bc.ALL_STAGES:
                if stage == "B0_oracle_residual_control":
                    p = pred_oracle.copy()
                elif stage == "B1_input":
                    p = b1_pred.copy()
                elif stage in ("B8_forecast", "B7_g_cpi_raw"):
                    p = pred_full.copy() if mode == "trained" else pred_ols.copy()
                else:
                    p = (pred_ols + (0.25 if mode == "trained" else 0.02) * (pred_oracle - pred_ols)).astype(np.float64)
                m_st = bc._mse(p, fold.y_test)
                st_share = None if cell_id.condition == "noise" else paired.recoverable_share(mse_ols, m_st, mse_oracle)
                st_status = (
                    "not_applicable_noise"
                    if cell_id.condition == "noise"
                    else ("defined" if st_share is not None else "undefined_nonpositive_gap")
                )
                stages.append(bc.StageProbeRecord(
                    fold=cell_id.condition,
                    seed=cell_id.seed,
                    model_state=mode,
                    stage=stage,
                    is_control=stage in bc.CONTROL_STAGES,
                    mse_stage=m_st,
                    mse_ols_start=mse_ols,
                    mse_oracle=mse_oracle,
                    ratio_vs_ols_start=m_st / mse_ols,
                    delta_vs_ols_start=m_st - mse_ols,
                    recoverable_share=st_share,
                    recoverable_status=st_status,
                    selected_alpha=None if stage in bc.RAW_STAGES else 1.0,
                    train_loo_mse=None if stage in bc.RAW_STAGES else 0.4,
                    pred_test=p,
                ))
        return learn.DCellResult(
            cell_id=cell_id,
            mse_ols_start=mse_ols,
            mse_full=mse_full,
            mse_oracle=mse_oracle,
            recoverable_full=rec,
            recoverable_status=status,
            g_max_full=0.15,
            init_model_sha256="1" * 64,
            trained_model_sha256="2" * 64,
            trained_state_sha256="3" * 64,
            fold_fingerprint=fp,
            test_set_sha256=test_fp,
            y_test=fold.y_test.copy(),
            pred_ols_start=pred_ols,
            pred_full=pred_full,
            pred_oracle=pred_oracle,
            stage_records=tuple(stages),
        )

    def _run_stub_d(
        self,
        *,
        conditions: tuple[str, ...] = ("noise", "strong"),
        train_sizes: tuple[int, ...] = (109, 218),
        nuisance_counts: tuple[int, ...] = (29, 5),
        nuisance_regimes: tuple[str, ...] = ("iid", "persistent_correlated"),
        seeds: tuple[int, ...] = (0,),
        master_train_size: int = 218,
        n_test: int = 20,
        mutate: object | None = None,
    ) -> dict[str, object]:
        with tempfile.TemporaryDirectory() as tmp:
            plan = self._make_plan(tmp)
            outs = self._outputs(tmp)
            spec = learn.DRunSpec(
                provenance=self._valid_prov(plan),
                conditions=conditions,
                train_sizes=train_sizes,
                nuisance_counts=nuisance_counts,
                nuisance_regimes=nuisance_regimes,
                seeds=seeds,
                master_train_size=master_train_size,
                n_test=n_test,
                cfg=syn.FitConfig(epochs=2, hidden=4),
            )
            real_promote = learn._promote_generation

            def hook_promote(o: learn.LearnabilityOutputs, committed: tuple[Path, Path, Path] | None) -> tuple[Path, Path, Path]:
                res = real_promote(o, committed)
                if mutate is not None:
                    mutate(o)  # type: ignore[operator]
                return res

            with mock.patch.object(learn, "fit_d_cell", side_effect=self._stub_fit_d_cell), \
                    mock.patch.object(learn, "_promote_generation", side_effect=hook_promote), \
                    contextlib.suppress(RuntimeError):
                learn.run_d(outs, lambda _m: None, spec)
            return json.loads(outs.manifest.read_text())

    def test_protected_outputs_and_pinned_baseline_manifests_enforced(self) -> None:
        ver = PROJECT / "verification" / "d066-leakdown"
        expected_paired_pin = "d742c6f4e409043171d1e237468372e73fd2d0d106d7ce250a0cd11903235e1f"
        expected_bc_pin = "cde7f8ecf79b54e190ab83271444ef739a75973d7a85719f7ff560dfbecc0a0a"
        self.assertEqual(learn.PINNED_PAIRED_MANIFEST_SHA256, expected_paired_pin)
        self.assertEqual(d_launch.PINNED_PAIRED_MANIFEST_SHA256, expected_paired_pin)
        self.assertEqual(learn.PINNED_BC_MANIFEST_SHA256, expected_bc_pin)
        self.assertEqual(d_launch.PINNED_BC_MANIFEST_SHA256, expected_bc_pin)
        self.assertEqual(learn._file_sha256(ver / "paired-manifest.json"), expected_paired_pin)
        self.assertEqual(learn._file_sha256(ver / "bc-manifest.json"), expected_bc_pin)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name in (
                "reproduction.csv", "manifest.json",
                "paired.csv", "paired-manifest.json", "paired-predictions.npz",
                "stages.csv", "decomposition.csv", "dynamics.csv", "bc-manifest.json", "bc-predictions.npz",
                "README.md", "analysis.md",
            ):
                with self.assertRaises(ValueError):
                    learn.LearnabilityOutputs(
                        learnability_csv=ver / name,
                        stages_csv=root / "s.csv",
                        manifest=root / "m.json",
                        predictions=root / "p.npz",
                    )
            with self.assertRaises(ValueError):
                learn.LearnabilityOutputs(
                    learnability_csv=root / "same.csv",
                    stages_csv=root / "same.csv",
                    manifest=root / "m.json",
                    predictions=root / "p.npz",
                )
            with self.assertRaises(ValueError):
                learn.LearnabilityOutputs(
                    learnability_csv=root / "l.csv",
                    stages_csv=root / "s.csv",
                    manifest=root / "m.json",
                    predictions=root / "p.bin",
                )

            # Tampered pinned BC manifest SHA-256 must abort before reserving outputs or fitting.
            plan = self._make_plan(tmp)
            outs = self._outputs(tmp)
            bad_ref = dataclasses.replace(self._baseline_ref(), expected_bc_manifest_sha256="0" * 64)
            spec = learn.DRunSpec(
                provenance=self._valid_prov(plan, bad_ref),
                conditions=("noise",),
                train_sizes=(20,),
                nuisance_counts=(5,),
                nuisance_regimes=("iid",),
                seeds=(0,),
                master_train_size=20,
                n_test=10,
            )
            with mock.patch.object(learn, "fit_d_cell", side_effect=AssertionError("must abort pre-fit")), \
                    self.assertRaisesRegex(ValueError, "pinned"):
                learn.run_d(outs, lambda _m: None, spec)
            self.assertFalse(outs.manifest.exists())

    @staticmethod
    def _corrupt_csv_cell(path: Path, col: str, val: str | None = None, row_idx: int = 0) -> None:
        with path.open(newline="") as fh:
            rows = list(csv.DictReader(fh))
        rows[row_idx][col] = str(float(rows[row_idx][col]) + 0.05) if val is None else val
        bc._write_csv(path, rows)

    @staticmethod
    def _drop_last_cell_consistently(o: learn.LearnabilityOutputs) -> None:
        with o.learnability_csv.open(newline="") as fh:
            rows = list(csv.DictReader(fh))
        dropped = learn._cell_id_from_row(rows[-1]).cell_key
        bc._write_csv(o.learnability_csv, rows[:-1])
        with o.stages_csv.open(newline="") as fh:
            srows = [r for r in csv.DictReader(fh) if learn._cell_id_from_row(r).cell_key != dropped]
        bc._write_csv(o.stages_csv, srows)
        with np.load(o.predictions, allow_pickle=False) as npz:
            kept = {k: npz[k].copy() for k in npz.files if not k.startswith(f"{dropped}_")}
        bc._write_predictions(o.predictions, kept)

    @staticmethod
    def _drop_last_stage_consistently(o: learn.LearnabilityOutputs) -> None:
        with o.stages_csv.open(newline="") as fh:
            rows = list(csv.DictReader(fh))
        last = rows[-1]
        drop_key = f"{learn._cell_id_from_row(last).cell_key}_stage_{last['model_state']}_{last['stage']}"
        bc._write_csv(o.stages_csv, rows[:-1])
        with np.load(o.predictions, allow_pickle=False) as npz:
            kept = {k: npz[k].copy() for k in npz.files if k != drop_key}
        bc._write_predictions(o.predictions, kept)

    @staticmethod
    def _mutate_npz(o: learn.LearnabilityOutputs, transform: object) -> None:
        with np.load(o.predictions, allow_pickle=False) as npz:
            updated = {k: transform(npz[k]) for k in npz.files}  # type: ignore[operator]
        bc._write_predictions(o.predictions, updated)

    @staticmethod
    def _add_extra_npz_key(o: learn.LearnabilityOutputs) -> None:
        with np.load(o.predictions, allow_pickle=False) as npz:
            updated = {k: npz[k].copy() for k in npz.files}
        updated["unexpected_orphan_key"] = np.zeros(5, dtype=np.float64)
        bc._write_predictions(o.predictions, updated)

    @staticmethod
    def _drift_stage_consistently(o: learn.LearnabilityOutputs, stage: str, modes: tuple[str, ...]) -> None:
        with o.learnability_csv.open(newline="") as fh:
            first = next(csv.DictReader(fh))
        prefix = learn._cell_id_from_row(first).cell_key
        with np.load(o.predictions, allow_pickle=False) as npz:
            updated = {k: npz[k].copy() for k in npz.files}
            for mode in modes:
                key = f"{prefix}_stage_{mode}_{stage}"
                updated[key] = updated[key] + 0.25
            y = updated[f"{prefix}_y_test"]
            new_mse = bc._mse(updated[f"{prefix}_stage_{modes[0]}_{stage}"], y)
        bc._write_predictions(o.predictions, updated)
        with o.stages_csv.open(newline="") as fh:
            srows = list(csv.DictReader(fh))
        for r in srows:
            if learn._cell_id_from_row(r).cell_key == prefix and r["model_state"] in modes and r["stage"] == stage:
                m_ols = float(r["mse_ols_start"])
                r["mse_stage"] = str(new_mse)
                r["ratio_vs_ols_start"] = str(new_mse / m_ols)
                r["delta_vs_ols_start"] = str(new_mse - m_ols)
        bc._write_csv(o.stages_csv, srows)

    def _drift_ols_between_regimes(
        self,
        cid: learn.DCellId,
        fold: syn.Fold,
        cfg: syn.FitConfig = syn.DEFAULT_FIT_CONFIG,
    ) -> learn.DCellResult:
        res = self._stub_fit_d_cell(cid, fold, cfg)
        if cid.nuisance_regime != "persistent_correlated":
            return res
        shifted_ols = res.pred_ols_start + 0.2
        new_m_ols = bc._mse(shifted_ols, res.y_test)
        new_stages = tuple(
            dataclasses.replace(
                st,
                pred_test=shifted_ols.copy() if st.model_state == "untrained" and st.stage in ("B8_forecast", "B7_g_cpi_raw") else st.pred_test,
                mse_stage=new_m_ols if st.model_state == "untrained" and st.stage in ("B8_forecast", "B7_g_cpi_raw") else st.mse_stage,
                mse_ols_start=new_m_ols,
                ratio_vs_ols_start=(new_m_ols if st.model_state == "untrained" and st.stage in ("B8_forecast", "B7_g_cpi_raw") else st.mse_stage) / new_m_ols,
                delta_vs_ols_start=(new_m_ols if st.model_state == "untrained" and st.stage in ("B8_forecast", "B7_g_cpi_raw") else st.mse_stage) - new_m_ols,
            )
            for st in res.stage_records
        )
        return dataclasses.replace(res, pred_ols_start=shifted_ols, mse_ols_start=new_m_ols, stage_records=new_stages)

    def test_full_120_cell_default_grid_and_audit_mutants_killed(self) -> None:
        # Full default 120-cell identity grid (all 2 conditions x 3 B x 2 nuisance x 2 regimes x 5 seeds).
        clean = self._run_stub_d(
            conditions=learn.D_CONDITIONS,
            train_sizes=learn.D_TRAIN_SIZES,
            nuisance_counts=learn.D_NUISANCE_COUNTS,
            nuisance_regimes=learn.D_NUISANCE_REGIMES,
            seeds=learn.D_SEEDS,
            master_train_size=learn.D_MASTER_TRAIN,
            n_test=40,
        )
        self.assertEqual(clean["status"], "complete_noncanonical")
        self.assertFalse(clean["canonical_publication"])
        self.assertEqual(clean["completed_runs"], 120)
        self.assertEqual(clean["expected_runs"], 120)
        self.assertEqual(clean["audit_row_counts"], {"learnability": 120, "stages": 2400})
        self.assertFalse(clean["baseline_reference_not_comparable_directly"]["comparable_directly"])  # type: ignore[index]
        self.assertEqual(len(clean["summary"]["by_cell_group"]), 12)  # type: ignore[index,arg-type]

        # Explicit default 500-row held-out contract check (non-canonical temp output -> complete_noncanonical).
        clean_500 = self._run_stub_d(
            conditions=("noise", "strong"),
            train_sizes=(109,),
            nuisance_counts=(5,),
            nuisance_regimes=("iid",),
            seeds=(0,),
            master_train_size=109,
            n_test=learn.D_N_TEST,
        )
        self.assertEqual(clean_500["status"], "complete_noncanonical")
        self.assertFalse(clean_500["canonical_publication"])
        self.assertEqual(clean_500["audit_row_counts"], {"learnability": 2, "stages": 40})

        mutants: tuple[tuple[object, str], ...] = (
            (lambda o: self._corrupt_csv_cell(o.learnability_csv, "mse_full"), "mismatch"),
            (lambda o: self._corrupt_csv_cell(o.stages_csv, "mse_stage"), "mismatch"),
            (lambda o: self._corrupt_csv_cell(o.learnability_csv, "recoverable_status", "bogus"), "not_applicable_noise"),
            (self._drop_last_cell_consistently, "cell set mismatch"),
            (self._drop_last_stage_consistently, "stage identity set mismatch"),
            (lambda o: self._mutate_npz(o, lambda a: a[::-1].copy()), "y_test hash mismatch"),
            (lambda o: self._mutate_npz(o, lambda a: a[:-1].copy()), "row count mismatch"),
            (self._add_extra_npz_key, "unexpected keys"),
            (lambda o: self._drift_stage_consistently(o, "B8_forecast", ("trained",)), "B8_forecast"),
            (lambda o: self._drift_stage_consistently(o, "B0_oracle_residual_control", ("trained", "untrained")), "B0_oracle_residual_control"),
        )
        for mut, needle in mutants:
            man = self._run_stub_d(
                conditions=("noise",),
                train_sizes=(109, 218),
                nuisance_counts=(5,),
                nuisance_regimes=("iid",),
                seeds=(0,),
                master_train_size=218,
                n_test=20,
                mutate=mut,
            )
            self.assertEqual(man["status"], "interrupted")
            self.assertIsNone(man["finished_utc"])
            self.assertIn(needle, str(man["error"]))

        with tempfile.TemporaryDirectory() as tmp:
            plan = self._make_plan(tmp)
            outs = self._outputs(tmp)
            spec = learn.DRunSpec(
                provenance=self._valid_prov(plan),
                conditions=("noise",),
                train_sizes=(109,),
                nuisance_counts=(5,),
                nuisance_regimes=("iid", "persistent_correlated"),
                seeds=(0,),
                master_train_size=109,
                n_test=20,
                cfg=syn.FitConfig(epochs=1, hidden=4),
            )
            with mock.patch.object(learn, "fit_d_cell", side_effect=self._drift_ols_between_regimes), \
                    self.assertRaisesRegex(RuntimeError, "core OLS-start/oracle invariance"):
                learn.run_d(outs, lambda _m: None, spec)
            self.assertEqual(json.loads(outs.manifest.read_text())["status"], "interrupted")

    def test_concurrent_reservation_interruption_checkpoint_and_cli_isolation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            plan = self._make_plan(tmp)
            outs = self._outputs(tmp)
            spec = learn.DRunSpec(
                provenance=self._valid_prov(plan),
                conditions=("noise",),
                train_sizes=(20,),
                nuisance_counts=(5,),
                nuisance_regimes=("iid",),
                seeds=(0,),
                master_train_size=20,
                n_test=10,
                cfg=syn.FitConfig(epochs=1, hidden=4),
            )
            barrier = threading.Barrier(2)
            outcomes: list[str] = []

            def worker() -> None:
                barrier.wait()
                try:
                    learn.run_d(outs, lambda _m: None, spec)
                    outcomes.append("ok")
                except FileExistsError:
                    outcomes.append("exists")

            with mock.patch.object(learn, "fit_d_cell", side_effect=self._stub_fit_d_cell):
                t1, t2 = threading.Thread(target=worker), threading.Thread(target=worker)
                t1.start()
                t2.start()
                t1.join()
                t2.join()
            self.assertEqual(sorted(outcomes), ["exists", "ok"])

        # Mid-run interruption preserves last consistent atomic checkpoint generation.
        with tempfile.TemporaryDirectory() as tmp:
            plan = self._make_plan(tmp)
            outs = self._outputs(tmp)
            spec = learn.DRunSpec(
                provenance=self._valid_prov(plan),
                conditions=("noise",),
                train_sizes=(20, 40),
                nuisance_counts=(5,),
                nuisance_regimes=("iid",),
                seeds=(0,),
                master_train_size=40,
                n_test=10,
                cfg=syn.FitConfig(epochs=1, hidden=4),
            )
            calls = 0

            def fail_second(cid: learn.DCellId, fold: syn.Fold, cfg: syn.FitConfig = syn.DEFAULT_FIT_CONFIG) -> learn.DCellResult:
                nonlocal calls
                calls += 1
                if calls == 2:
                    raise KeyboardInterrupt("simulated mid-run crash")
                return self._stub_fit_d_cell(cid, fold, cfg)

            with mock.patch.object(learn, "fit_d_cell", side_effect=fail_second), \
                    self.assertRaises(KeyboardInterrupt):
                learn.run_d(outs, lambda _m: None, spec)
            man = json.loads(outs.manifest.read_text())
            self.assertEqual(man["status"], "interrupted")
            self.assertEqual(man["completed_runs"], 1)
            self.assertEqual(man["checkpoint_generation"], 1)
            for key, fname in man["checkpoint_files"].items():
                self.assertEqual(learn._file_sha256(outs.manifest.parent / fname), man["output_sha256"][key])

        # Mismatched generator/runner hash aborts pre-fit before reserving outputs.
        with tempfile.TemporaryDirectory() as tmp:
            plan = self._make_plan(tmp)
            outs = self._outputs(tmp)
            bad_prov = dataclasses.replace(self._valid_prov(plan), expected_learnability_sha256="f" * 64)
            spec = learn.DRunSpec(
                provenance=bad_prov,
                conditions=("noise",),
                train_sizes=(20,),
                nuisance_counts=(5,),
                nuisance_regimes=("iid",),
                seeds=(0,),
                master_train_size=20,
                n_test=10,
            )
            with mock.patch.object(learn, "fit_d_cell", side_effect=AssertionError("must abort pre-fit")), \
                    self.assertRaisesRegex(ValueError, "provenance mismatch"):
                learn.run_d(outs, lambda _m: None, spec)
            self.assertFalse(outs.manifest.exists())

    def test_canonical_publication_requires_exact_120_cells_2400_stages_500_rows(self) -> None:
        self.assertTrue(learn.is_canonical_output(learn.LearnabilityOutputs()))
        with tempfile.TemporaryDirectory() as tmp:
            plan = self._make_plan(tmp)
            prov = self._valid_prov(plan)
            self.assertFalse(learn.is_canonical_output(self._outputs(tmp)))
            self.assertTrue(learn.is_canonical_grid(learn.DRunSpec(provenance=prov)))

            # Split-directory non-canonical outputs must be rejected pre-reservation so basenames always resolve.
            dir_a, dir_b = Path(tmp) / "dir_a", Path(tmp) / "dir_b"
            with self.assertRaisesRegex(ValueError, "same parent directory"):
                learn.LearnabilityOutputs(
                    learnability_csv=dir_a / "l.csv",
                    stages_csv=dir_a / "s.csv",
                    manifest=dir_a / "m.json",
                    predictions=dir_b / "p.npz",
                )

            # Temporary canonical bundle with pre-existing sentinel manifest (never depends on live canonical absence).
            canon_dir = Path(tmp) / "canon"
            canon_dir.mkdir()
            canon_role_paths = (
                (canon_dir / "learnability.csv").resolve(),
                (canon_dir / "learnability-stages.csv").resolve(),
                (canon_dir / "d-manifest.json").resolve(),
                (canon_dir / "d-predictions.npz").resolve(),
            )
            sentinel_bytes = b'{"status": "sentinel_existing_canonical"}\n'
            canon_role_paths[2].write_bytes(sentinel_bytes)

            with mock.patch.object(learn, "_CANONICAL_ROLE_PATHS", canon_role_paths), \
                    mock.patch.object(learn, "_CANONICAL_OUTPUTS", frozenset(canon_role_paths)):
                # Redirecting ONLY predictions or swapping canonical roles fails pre-reservation; sentinel untouched.
                with self.assertRaisesRegex(ValueError, "canonical"):
                    learn.LearnabilityOutputs(
                        learnability_csv=canon_role_paths[0],
                        stages_csv=canon_role_paths[1],
                        manifest=canon_role_paths[2],
                        predictions=canon_dir / "redirected.npz",
                    )
                with self.assertRaisesRegex(ValueError, "canonical"):
                    learn.LearnabilityOutputs(
                        learnability_csv=canon_role_paths[1],
                        stages_csv=canon_role_paths[0],
                        manifest=canon_role_paths[2],
                        predictions=canon_role_paths[3],
                    )
                self.assertEqual(canon_role_paths[2].read_bytes(), sentinel_bytes)

                # Missing seed, replaced seed (0,1,2,3,99), reduced n_test=499, reduced B all abort before reservation.
                bad_specs = (
                    learn.DRunSpec(provenance=prov, seeds=(0, 1, 2, 3)),
                    learn.DRunSpec(provenance=prov, seeds=(0, 1, 2, 3, 99)),
                    learn.DRunSpec(provenance=prov, n_test=499),
                    learn.DRunSpec(provenance=prov, train_sizes=(109, 218)),
                    learn.DRunSpec(provenance=prov, cfg=syn.FitConfig(epochs=2)),
                )
                temp_canon_outs = learn.LearnabilityOutputs(*canon_role_paths)
                for bad in bad_specs:
                    self.assertFalse(learn.is_canonical_grid(bad))
                    with mock.patch.object(learn, "_reserve_fresh_outputs", side_effect=AssertionError("must never reserve")), \
                            mock.patch.object(learn, "fit_d_cell", side_effect=AssertionError("must abort pre-fit")), \
                            self.assertRaisesRegex(ValueError, "canonical"):
                        learn.run_d(temp_canon_outs, lambda _m: None, bad)
                self.assertEqual(canon_role_paths[2].read_bytes(), sentinel_bytes)

            # Live canonical defaults also reject non-canonical grids before reservation without assuming file absence.
            with mock.patch.object(learn, "_reserve_fresh_outputs", side_effect=AssertionError("must never reserve")), \
                    mock.patch.object(learn, "fit_d_cell", side_effect=AssertionError("must abort pre-fit")), \
                    self.assertRaisesRegex(ValueError, "canonical"):
                learn.run_d(learn.LearnabilityOutputs(), lambda _m: None, learn.DRunSpec(provenance=prov, seeds=(0, 1, 2, 3)))

            # verify_d_outputs with canonical=True rejects a replaced-seed or reduced-cell output set.
            outs = self._outputs(tmp)
            replaced_spec = learn.DRunSpec(
                provenance=prov,
                conditions=("noise",),
                train_sizes=(109,),
                nuisance_counts=(5,),
                nuisance_regimes=("iid",),
                seeds=(0, 1, 2, 3, 99),
                master_train_size=109,
                n_test=20,
                cfg=syn.FitConfig(epochs=1, hidden=4),
            )
            with mock.patch.object(learn, "fit_d_cell", side_effect=self._stub_fit_d_cell):
                learn.run_d(outs, lambda _m: None, replaced_spec)
            noncanon_man = json.loads(outs.manifest.read_text())
            self.assertFalse(noncanon_man["canonical_publication"])
            self.assertEqual(noncanon_man["status"], "complete_noncanonical")
            self.assertEqual(noncanon_man["approved_receipt_sha256"], prov.expected_receipt_sha256)
            bad_contract = learn.DVerificationContract(
                expected_cells=learn.build_cell_grid(
                    conditions=("noise",), train_sizes=(109,), nuisance_counts=(5,),
                    nuisance_regimes=("iid",), seeds=(0, 1, 2, 3, 99),
                ),
                expected_n_test=20,
                canonical=True,
            )
            with self.assertRaisesRegex(RuntimeError, "canonical"):
                learn.verify_d_outputs(outs, bad_contract)

    def test_approved_receipt_blocks_stale_plan_or_source(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            plan = self._make_plan(tmp)
            stale_receipt = self._make_receipt(tmp, plan)
            plan.write_text("# Edited plan after approval\n")
            outs = self._outputs(tmp)
            spec = learn.DRunSpec(
                provenance=self._valid_prov(plan, receipt=stale_receipt),
                conditions=("noise",),
                train_sizes=(20,),
                nuisance_counts=(5,),
                nuisance_regimes=("iid",),
                seeds=(0,),
                master_train_size=20,
                n_test=10,
            )
            with mock.patch.object(learn, "fit_d_cell", side_effect=AssertionError("must abort pre-fit")), \
                    self.assertRaisesRegex(ValueError, "approval receipt"):
                learn.run_d(outs, lambda _m: None, spec)
            self.assertFalse(outs.manifest.exists())

            plan2 = Path(tmp) / "plan2.md"
            plan2.write_text("# Clean plan\n")
            bad_src_receipt = self._make_receipt(tmp, plan2, overrides={"learnability_sha256": "0" * 64})
            spec_bad_src = learn.DRunSpec(
                provenance=self._valid_prov(plan2, receipt=bad_src_receipt),
                conditions=("noise",),
                train_sizes=(20,),
                nuisance_counts=(5,),
                nuisance_regimes=("iid",),
                seeds=(0,),
                master_train_size=20,
                n_test=10,
            )
            with mock.patch.object(learn, "fit_d_cell", side_effect=AssertionError("must abort pre-fit")), \
                    self.assertRaisesRegex(ValueError, "approval receipt"):
                learn.run_d(outs, lambda _m: None, spec_bad_src)
            self.assertFalse(outs.manifest.exists())

    def test_preflight_holds_hashes_only_and_regeneration_drift_aborts(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            plan = self._make_plan(tmp)
            spec = learn.DRunSpec(
                provenance=self._valid_prov(plan),
                conditions=("noise", "strong"),
                train_sizes=(20, 40),
                nuisance_counts=(5,),
                nuisance_regimes=("iid",),
                seeds=(0,),
                master_train_size=40,
                n_test=10,
            )
            preflight = learn._preflight_hash_grid(spec)

            def assert_no_tensors(obj: object) -> None:
                self.assertNotIsInstance(obj, (syn.Fold, learn.LearnabilityMaster, torch.Tensor, np.ndarray))
                if isinstance(obj, Mapping):
                    for k, v in obj.items():
                        assert_no_tensors(k)
                        assert_no_tensors(v)
                elif isinstance(obj, (list, tuple, set)):
                    for item in obj:
                        assert_no_tensors(item)

            assert_no_tensors(dataclasses.asdict(preflight))

            outs = self._outputs(tmp)
            real_make = learn.make_learnability_master
            gen_calls = 0

            def drift_on_runtime(*args: object, **kwargs: object) -> learn.LearnabilityMaster:
                nonlocal gen_calls
                gen_calls += 1
                m = real_make(*args, **kwargs)  # type: ignore[arg-type]
                if gen_calls > 2:
                    bad_f = dataclasses.replace(m.fold_master, y_test=m.fold_master.y_test + 1.0)
                    return dataclasses.replace(
                        m,
                        fold_master=bad_f,
                        master_fingerprint=syn.fold_fingerprint(bad_f),
                        test_fingerprint=learn.test_set_fingerprint(bad_f),
                        core_fingerprint=learn.core_fingerprint(bad_f),
                    )
                return m

            with mock.patch.object(learn, "make_learnability_master", side_effect=drift_on_runtime), \
                    mock.patch.object(learn, "fit_d_cell", side_effect=AssertionError("must abort before fit")), \
                    self.assertRaisesRegex(RuntimeError, "preflight"):
                learn.run_d(outs, lambda _m: None, spec)

    def test_post_manifest_replace_interruption_preserves_published_generation(self) -> None:
        # Boundary A: interrupt right AFTER manifest.replace and BEFORE in-memory manifest.update(candidate).
        class _FailUpdateOnGen2(dict):  # type: ignore[type-arg]
            def update(self, *args: object, **kwargs: object) -> None:
                if args and isinstance(args[0], Mapping) and args[0].get("checkpoint_generation") == 2 and args[0].get("status") == "running":
                    raise KeyboardInterrupt("interrupted after manifest.replace before manifest.update")
                super().update(*args, **kwargs)  # type: ignore[arg-type]

        with tempfile.TemporaryDirectory() as tmp:
            plan = self._make_plan(tmp)
            outs = self._outputs(tmp)
            spec = learn.DRunSpec(
                provenance=self._valid_prov(plan),
                conditions=("noise",),
                train_sizes=(20, 40),
                nuisance_counts=(5,),
                nuisance_regimes=("iid",),
                seeds=(0,),
                master_train_size=40,
                n_test=10,
                cfg=syn.FitConfig(epochs=1, hidden=4),
            )
            real_init_manifest = learn._initial_d_manifest

            def tracked_init(s: learn.DRunSpec, data: learn._ManifestInputs) -> dict[str, object]:
                return _FailUpdateOnGen2(real_init_manifest(s, data))

            with mock.patch.object(learn, "fit_d_cell", side_effect=self._stub_fit_d_cell), \
                    mock.patch.object(learn, "_initial_d_manifest", side_effect=tracked_init), \
                    self.assertRaises(KeyboardInterrupt):
                learn.run_d(outs, lambda _m: None, spec)
            man = json.loads(outs.manifest.read_text())
            self.assertEqual(man["status"], "interrupted")
            self.assertEqual(man["checkpoint_generation"], 2)
            self.assertEqual(man["completed_runs"], 2)
            self.assertEqual(set(man["checkpoint_files"]), {"learnability_csv", "learnability_stages_csv", "d_predictions_npz"})
            for key, fname in man["checkpoint_files"].items():
                fpath = outs.manifest.parent / fname
                self.assertTrue(fpath.is_file(), f"published checkpoint file deleted: {fpath}")
                self.assertEqual(learn._file_sha256(fpath), man["output_sha256"][key])

        # Boundary B: interrupt AFTER final terminal manifest publication must NOT overwrite terminal status with interrupted.
        with tempfile.TemporaryDirectory() as tmp:
            plan = self._make_plan(tmp)
            outs = self._outputs(tmp)
            spec = learn.DRunSpec(
                provenance=self._valid_prov(plan),
                conditions=("noise",),
                train_sizes=(20,),
                nuisance_counts=(5,),
                nuisance_regimes=("iid",),
                seeds=(0,),
                master_train_size=20,
                n_test=10,
                cfg=syn.FitConfig(epochs=1, hidden=4),
            )
            real_write_manifest = bc._write_manifest

            def crash_after_terminal_publish(path: Path, payload: Mapping[str, object]) -> None:
                real_write_manifest(path, payload)
                if payload.get("status") in ("complete", "complete_noncanonical"):
                    raise KeyboardInterrupt("interrupted right after final terminal manifest publish")

            with mock.patch.object(learn, "fit_d_cell", side_effect=self._stub_fit_d_cell), \
                    mock.patch.object(bc, "_write_manifest", side_effect=crash_after_terminal_publish), \
                    self.assertRaises(KeyboardInterrupt):
                learn.run_d(outs, lambda _m: None, spec)
            man_final = json.loads(outs.manifest.read_text())
            self.assertEqual(man_final["status"], "complete_noncanonical")
            self.assertIsNotNone(man_final["finished_utc"])
            self.assertIsNone(man_final["interrupted_utc"])
            for key, fname in man_final["checkpoint_files"].items():
                self.assertEqual(learn._file_sha256(outs.manifest.parent / fname), man_final["output_sha256"][key])

    def test_canonical_complete_terminal_interruption_preserves_exact_bytes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            plan = self._make_plan(tmp)
            canon_dir = Path(tmp) / "canon"
            canon_dir.mkdir()
            canon_role_paths = (
                (canon_dir / "learnability.csv").resolve(),
                (canon_dir / "learnability-stages.csv").resolve(),
                (canon_dir / "d-manifest.json").resolve(),
                (canon_dir / "d-predictions.npz").resolve(),
            )
            spec = learn.DRunSpec(
                provenance=self._valid_prov(plan),
                conditions=("noise",),
                train_sizes=(20,),
                nuisance_counts=(5,),
                nuisance_regimes=("iid",),
                seeds=(0,),
                master_train_size=20,
                n_test=10,
                cfg=syn.FitConfig(epochs=1, hidden=4),
            )
            real_write_manifest = bc._write_manifest
            published_bytes: list[bytes] = []

            def crash_after_canonical_complete(path: Path, payload: Mapping[str, object]) -> None:
                real_write_manifest(path, payload)
                if payload.get("status") == "complete":
                    published_bytes.append(path.read_bytes())
                    raise KeyboardInterrupt("interrupted immediately after canonical complete publish")

            with mock.patch.object(learn, "_CANONICAL_ROLE_PATHS", canon_role_paths), \
                    mock.patch.object(learn, "_CANONICAL_OUTPUTS", frozenset(canon_role_paths)), \
                    mock.patch.object(learn, "is_canonical_grid", return_value=True), \
                    mock.patch.object(learn, "verify_d_outputs", return_value={"learnability": 120, "stages": 2400}), \
                    mock.patch.object(learn, "fit_d_cell", side_effect=self._stub_fit_d_cell), \
                    mock.patch.object(bc, "_write_manifest", side_effect=crash_after_canonical_complete), \
                    self.assertRaises(KeyboardInterrupt):
                learn.run_d(learn.LearnabilityOutputs(*canon_role_paths), lambda _m: None, spec)

            self.assertEqual(len(published_bytes), 1)
            self.assertEqual(canon_role_paths[2].read_bytes(), published_bytes[0])
            man = json.loads(canon_role_paths[2].read_text())
            self.assertEqual(man["status"], "complete")
            self.assertTrue(man["canonical_publication"])
            self.assertIsNone(man["interrupted_utc"])

            # Mutant removing "complete" from the terminal guard overwrites canonical complete with interrupted.
            mutant_path = Path(tmp) / "mutant-manifest.json"
            mutant_path.write_bytes(published_bytes[0])
            disk_m = learn._read_disk_manifest(mutant_path)
            if disk_m is None:
                self.fail("expected mutant manifest dict")
            if disk_m.get("status") not in ("complete_noncanonical",):
                bc._write_manifest(mutant_path, {**disk_m, "status": "interrupted"})
            self.assertEqual(json.loads(mutant_path.read_text())["status"], "interrupted")

        # CLI rejects missing/help/bogus/abbreviated arguments without triggering any runner.
        with mock.patch.object(syn, "reproduction", side_effect=AssertionError("no historical")), \
                mock.patch.object(paired, "run_paired", side_effect=AssertionError("no paired")), \
                mock.patch.object(bc, "run_bc", side_effect=AssertionError("no bc")), \
                mock.patch.object(learn, "run_d", side_effect=AssertionError("no d")):
            for bad_argv in ([], ["--help"], ["--bogus"], ["--base", "e8aa03c2"]):
                with self.assertRaises(SystemExit), \
                        contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                    learn.main(bad_argv)


class DHostLauncherTests(unittest.TestCase):
    def _mock_cmd(self, argv: list[str], *, cwd: Path) -> str:
        del cwd
        if argv[:3] == ["git", "rev-parse", "origin/main"]:
            return "e8aa03c200000000000000000000000000000000"
        if argv[:3] == ["git", "rev-parse", "HEAD"]:
            return "e8aa03c200000000000000000000000000000000"
        if argv[:3] == ["git", "status", "--porcelain"]:
            return " M .gitignore"
        if argv[:3] == ["docker", "image", "inspect"]:
            return "sha256:" + "d" * 64
        raise AssertionError(f"unexpected command: {argv}")

    def test_launcher_is_stdlib_only_and_reads_no_real_data(self) -> None:
        src_path = PROJECT / "scripts" / "diagnostics" / "d066_d_launch.py"
        src = src_path.read_text()
        tree = ast.parse(src)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    self.assertIn(alias.name.split(".")[0], sys.stdlib_module_names)
            elif isinstance(node, ast.ImportFrom) and node.module is not None:
                self.assertIn(node.module.split(".")[0], sys.stdlib_module_names)
        for banned in ('"data"', "'data'", "/data/", "verification/6a", "read_csv"):
            self.assertNotIn(banned, src)

    def _write_receipt(
        self,
        tmp: str,
        plan_file: Path,
        *,
        project_root: Path = PROJECT,
        image_id: str = "sha256:" + "d" * 64,
        overrides: dict[str, object] | None = None,
    ) -> Path:
        diag = project_root / "scripts" / "diagnostics"
        payload: dict[str, object] = {
            "wave": "D",
            "status": "approved",
            "image_id": image_id,
            "plan_sha256": d_launch._file_sha256(plan_file),
            "synthetic_sha256": d_launch._file_sha256(diag / "d066_synthetic.py"),
            "paired_sha256": d_launch._file_sha256(diag / "d066_paired.py"),
            "bc_leakdown_sha256": d_launch._file_sha256(diag / "d066_leakdown.py"),
            "learnability_sha256": d_launch._file_sha256(diag / "d066_learnability.py"),
            "test_sha256": d_launch._file_sha256(project_root / "tests" / "tooling" / "test_d066_learnability.py"),
            "launcher_sha256": d_launch._file_sha256(PROJECT / "scripts" / "diagnostics" / "d066_d_launch.py"),
            "paired_manifest_sha256": d_launch.PINNED_PAIRED_MANIFEST_SHA256,
            "bc_manifest_sha256": d_launch.PINNED_BC_MANIFEST_SHA256,
        }
        if overrides:
            payload.update(overrides)
        receipt = Path(tmp) / "d066-d-approved-receipt.json"
        receipt.write_text(json.dumps(payload, indent=2) + "\n")
        return receipt

    def test_dry_run_derives_hashes_pins_baselines_and_snapshots_privately(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            plan_file = Path(tmp) / "amendment-plan.md"
            plan_file.write_text("# Wave D plan\n")
            snap_dir = Path(tmp) / "vault-d-snaps"
            receipt = self._write_receipt(tmp, plan_file)

            with mock.patch.object(d_launch, "_run_cmd", side_effect=self._mock_cmd):
                buf = io.StringIO()
                with contextlib.redirect_stdout(buf):
                    rc = d_launch.main([
                        "--dry-run", "--plan-file", str(plan_file),
                        "--approved-receipt", str(receipt),
                        "--snapshot-dir", str(snap_dir),
                    ])
                self.assertEqual(rc, 0)
                self.assertFalse(snap_dir.exists())
                parsed = json.loads(buf.getvalue())
                self.assertTrue(parsed["approved_receipt_verified"])
                self.assertEqual(parsed["approved_receipt_sha256"], d_launch._file_sha256(receipt))
                self.assertEqual(parsed["image_id"], "sha256:" + "d" * 64)
                self.assertEqual(parsed["plan_sha256"], hashlib.sha256(plan_file.read_bytes()).hexdigest())
                self.assertEqual(
                    parsed["learnability_sha256"],
                    d_launch._file_sha256(PROJECT / "scripts" / "diagnostics" / "d066_learnability.py"),
                )
                self.assertEqual(parsed["paired_manifest_sha256"], d_launch.PINNED_PAIRED_MANIFEST_SHA256)
                self.assertEqual(parsed["bc_manifest_sha256"], d_launch.PINNED_BC_MANIFEST_SHA256)
                argv = parsed["docker_argv"]
                self.assertIn("sha256:" + "d" * 64, argv)
                self.assertIn("scripts/diagnostics/d066_learnability.py", argv)
                self.assertTrue(any(a.endswith(",target=/plan/amendment-plan.md,readonly") for a in argv))
                self.assertTrue(any(a.endswith(",target=/plan/approved-receipt.json,readonly") for a in argv))
                self.assertTrue(any(a.endswith(",target=/baseline-ref/paired-manifest.json,readonly") for a in argv))
                self.assertTrue(any(a.endswith(",target=/baseline-ref/bc-manifest.json,readonly") for a in argv))
                self.assertIn("--expected-learnability-sha256", argv)
                self.assertIn("--expected-launcher-sha256", argv)
                self.assertIn("--approved-receipt", argv)
                self.assertIn("--expected-receipt-sha256", argv)
                self.assertIn("--expected-bc-manifest-sha256", argv)

                # Snapshot copies and SHA-256 verifies exact plan bytes + approved receipt + all 6 Python sources.
                plan = d_launch.derive_host_launch_plan(
                    plan_file,
                    receipt,
                    d_launch.DHostLaunchOptions(snapshot_dir=snap_dir),
                )
                snaps = d_launch.snapshot_executed_sources(plan)
                self.assertEqual(
                    set(snaps),
                    {"plan", "approved_receipt", "synthetic", "paired", "bc_leakdown", "learnability", "test", "launcher"},
                )
                self.assertEqual(d_launch._file_sha256(Path(snaps["plan"])), plan.plan_sha256)
                self.assertEqual(d_launch._file_sha256(Path(snaps["approved_receipt"])), plan.approved_receipt_sha256)
                self.assertEqual(d_launch._file_sha256(Path(snaps["learnability"])), plan.learnability_sha256)

                # Refuses missing --approved-receipt on both --dry-run and --execute.
                for missing_argv in (
                    ["--execute", "--plan-file", str(plan_file), "--snapshot-dir", str(snap_dir)],
                    ["--dry-run", "--plan-file", str(plan_file), "--snapshot-dir", str(snap_dir)],
                ):
                    with self.assertRaises(SystemExit), \
                            contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                        d_launch.main(missing_argv)

                # Refuses non-canonical grid overrides on canonical outputs (missing/replaced seed).
                with self.assertRaisesRegex(ValueError, "canonical"):
                    d_launch.derive_host_launch_plan(
                        plan_file,
                        receipt,
                        d_launch.DHostLaunchOptions(snapshot_dir=snap_dir, seeds=(0, 1, 2, 3, 99)),
                    )

                # Refuses private snapshots or receipt inside the repository.
                bad_plan = dataclasses.replace(plan, snapshot_dir=str(PROJECT / "verification" / "snaps"))
                with self.assertRaises(ValueError):
                    d_launch.snapshot_executed_sources(bad_plan)
                in_repo_receipt = PROJECT / "verification" / "d066-leakdown" / "bc-manifest.json"
                with self.assertRaisesRegex(ValueError, "outside the repository"):
                    d_launch.derive_host_launch_plan(
                        plan_file,
                        in_repo_receipt,
                        d_launch.DHostLaunchOptions(snapshot_dir=snap_dir),
                    )

                # Edited live plan fails with stale approved receipt.
                edited_plan = Path(tmp) / "edited-plan.md"
                edited_plan.write_text("# Wave D plan (edited after approval)\n")
                with self.assertRaisesRegex(ValueError, "approved receipt"):
                    d_launch.derive_host_launch_plan(
                        edited_plan,
                        receipt,
                        d_launch.DHostLaunchOptions(snapshot_dir=snap_dir),
                    )

                # Edited live source in fake_repo fails with stale approved receipt; replaced baseline fails pin check.
                fake_root = Path(tmp) / "fake_repo"
                for rel in (
                    "scripts/diagnostics/d066_synthetic.py",
                    "scripts/diagnostics/d066_paired.py",
                    "scripts/diagnostics/d066_leakdown.py",
                    "scripts/diagnostics/d066_learnability.py",
                    "tests/tooling/test_d066_learnability.py",
                ):
                    dst = fake_root / rel
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    dst.write_bytes((PROJECT / rel).read_bytes())
                ver_dst = fake_root / "verification" / "d066-leakdown"
                ver_dst.mkdir(parents=True, exist_ok=True)
                for fn in (
                    "paired-manifest.json", "paired.csv", "paired-predictions.npz",
                    "bc-manifest.json", "stages.csv", "decomposition.csv", "dynamics.csv", "bc-predictions.npz",
                ):
                    (ver_dst / fn).write_bytes((PROJECT / "verification" / "d066-leakdown" / fn).read_bytes())
                (fake_root / "scripts" / "diagnostics" / "d066_learnability.py").write_text("# edited live source\n")
                with self.assertRaisesRegex(ValueError, "approved receipt"):
                    d_launch.derive_host_launch_plan(
                        plan_file,
                        receipt,
                        d_launch.DHostLaunchOptions(project_root=fake_root, snapshot_dir=snap_dir),
                    )

                (fake_root / "scripts" / "diagnostics" / "d066_learnability.py").write_bytes(
                    (PROJECT / "scripts" / "diagnostics" / "d066_learnability.py").read_bytes(),
                )
                (ver_dst / "bc-manifest.json").write_text(json.dumps({"status": "complete", "output_sha256": {}}))
                with self.assertRaisesRegex(ValueError, "pinned"):
                    d_launch.derive_host_launch_plan(
                        plan_file,
                        receipt,
                        d_launch.DHostLaunchOptions(project_root=fake_root, snapshot_dir=snap_dir),
                    )

        for bad_argv in ([], ["--help"], ["--dry", "--plan-file", "x"]):
            with self.assertRaises(SystemExit), \
                    contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                d_launch.main(bad_argv)


if __name__ == "__main__":
    unittest.main()
