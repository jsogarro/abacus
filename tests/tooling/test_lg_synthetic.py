"""Tests for light-graph synthetic fold generators, tiering and screen checks (T5, T6)."""
from __future__ import annotations

from collections.abc import Callable
import dataclasses
import hashlib
import inspect
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest import mock

import numpy as np
from scipy import stats as scipy_stats
import torch

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT / "scripts" / "diagnostics"))
sys.path.insert(0, str(PROJECT / "src"))

import d066_leakdown as leak  # noqa: E402
import d066_synthetic as syn  # noqa: E402
import lg_models as lgm  # noqa: E402
import lg_synthetic as lg  # noqa: E402


def _edges_equal(a: lg.GraphEdges, b: lg.GraphEdges) -> bool:
    if not (torch.equal(a.edge_index, b.edge_index) and torch.equal(a.edge_type, b.edge_type)):
        return False
    if (a.edge_q is None) != (b.edge_q is None):
        return False
    if a.edge_q is not None and not torch.equal(a.edge_q, b.edge_q):
        return False
    if (a.edge_sign is None) != (b.edge_sign is None):
        return False
    return a.edge_sign is None or torch.equal(a.edge_sign, b.edge_sign)


def _edge_pairs(edges: lg.GraphEdges) -> list[tuple[int, int]]:
    return [
        (int(edges.edge_index[0, i]), int(edges.edge_index[1, i]))
        for i in range(edges.edge_index.shape[1])
    ]


class SeedAndStreamTests(unittest.TestCase):
    def test_stream_seed_matches_sha256_spec(self) -> None:
        expected = int.from_bytes(hashlib.sha256(b"twohop:train:7").digest()[:8], "big")
        self.assertEqual(lg.stream_seed("twohop:train", 7), expected)
        self.assertNotEqual(lg.stream_seed("twohop:train", 7), lg.stream_seed("twohop:test", 7))

    def test_seed_sets_pairwise_disjoint_and_confirm_excludes_parity(self) -> None:
        sets = {
            "parity": set(lg.PARITY_SEEDS),
            "dev": set(lg.DEV_SEEDS),
            "confirm": set(lg.CONFIRM_SEEDS),
            "replication": set(lg.REPLICATION_SEEDS),
            "screen_check": set(lg.SCREEN_CHECK_SEEDS),
        }
        names = list(sets)
        for i, a in enumerate(names):
            for b in names[i + 1 :]:
                self.assertTrue(sets[a].isdisjoint(sets[b]), f"{a} and {b} overlap")
        self.assertEqual(lg.PARITY_SEEDS, tuple(range(5)))
        self.assertEqual(lg.DEV_SEEDS, (5, 6))
        self.assertEqual(lg.CONFIRM_SEEDS, tuple(range(11, 21)))
        self.assertEqual(lg.REPLICATION_SEEDS, tuple(range(21, 31)))
        self.assertEqual(lg.SCREEN_CHECK_SEEDS, tuple(range(1000, 1200)))
        self.assertTrue(sets["confirm"].isdisjoint(set(range(5))))


class FromD066Tests(unittest.TestCase):
    def test_preserves_arrays_maps_signal_to_moderate_and_digests(self) -> None:
        for d066_kind, expected_kind in (("noise", "noise"), ("signal", "moderate"), ("strong", "strong")):
            raw = syn.make_fold(5, d066_kind, n_train=24, n_test=30)
            gf = lg.from_d066(raw)
            self.assertEqual(gf.generator, "known1hop")
            self.assertEqual(gf.kind, expected_kind)
            self.assertTrue(torch.equal(gf.x_train, raw.x_train))
            self.assertTrue(torch.equal(gf.x_test, raw.x_test))
            np.testing.assert_array_equal(gf.f_train, raw.f_train)
            np.testing.assert_array_equal(gf.f_test, raw.f_test)
            np.testing.assert_array_equal(gf.y_train, raw.y_train)
            np.testing.assert_array_equal(gf.y_test, raw.y_test)
            self.assertEqual(gf.oracle_train.shape, (24, 1))
            self.assertEqual(gf.oracle_test.shape, (30, 1))
            np.testing.assert_array_equal(gf.oracle_train[:, 0], raw.nbr_train)
            np.testing.assert_array_equal(gf.oracle_test[:, 0], raw.nbr_test)
            np.testing.assert_array_equal(gf.planted_test, syn.COEF[d066_kind] * raw.nbr_test)
            self.assertAlmostEqual(lg.oracle_mse(gf), syn.oracle_mse(raw), places=12)
            self.assertEqual(gf.y_test_sha256, syn.fold_fingerprint(raw)["y_test"])
            self.assertEqual(len(gf.fold_sha256), 64)
            self.assertTrue(torch.equal(gf.edge_index, torch.tensor([[1], [0]], dtype=torch.int64)))
            self.assertTrue(torch.equal(gf.edge_tier, torch.tensor([0], dtype=torch.int64)))
            self.assertTrue(torch.equal(gf.edge_is_true, torch.tensor([d066_kind != "noise"], dtype=torch.bool)))
            self.assertTrue(torch.equal(gf.edge_is_fallback, torch.tensor([False], dtype=torch.bool)))
            self.assertIsNone(gf.edge_q)
            self.assertIsNone(gf.edge_sign)

    def test_two_on_known1hop_keeps_edge_in_rel0_and_equals_core(self) -> None:
        gf = lg.from_d066(syn.make_fold(5, "strong", n_train=24, n_test=20))
        e_two = lg.edges_for(gf, "two")
        e_core = lg.edges_for(gf, "core")
        self.assertTrue(_edges_equal(e_two, e_core))
        self.assertEqual(_edge_pairs(e_two), [(1, 0)])
        self.assertTrue(torch.equal(e_two.edge_type, torch.tensor([0], dtype=torch.int64)))
        self.assertIsNone(e_two.edge_q)

    def test_cut_nc1_on_known1hop_empties_graph(self) -> None:
        gf = lg.from_d066(syn.make_fold(5, "strong", n_train=24, n_test=20))
        e = lg.edges_for(gf, "single", cut=frozenset({(1, 0)}))
        self.assertEqual(tuple(e.edge_index.shape), (2, 0))
        self.assertEqual(tuple(e.edge_type.shape), (0,))

    def test_merged10_raises_without_q_values(self) -> None:
        gf = lg.from_d066(syn.make_fold(5, "strong", n_train=24, n_test=20))
        with self.assertRaises(ValueError):
            lg.edges_for(gf, "merged10")


class TwoHopFoldTests(unittest.TestCase):
    def test_reproducible_and_separate_train_test_streams(self) -> None:
        a = lg.make_two_hop_fold(5, "strong", n_train=24, n_test=30)
        b = lg.make_two_hop_fold(5, "strong", n_train=24, n_test=30)
        c = lg.make_two_hop_fold(6, "strong", n_train=24, n_test=30)
        self.assertEqual(a.fold_sha256, b.fold_sha256)
        self.assertEqual(a.y_test_sha256, b.y_test_sha256)
        self.assertTrue(torch.equal(a.x_train, b.x_train))
        self.assertTrue(torch.equal(a.x_test, b.x_test))
        np.testing.assert_array_equal(a.y_train, b.y_train)
        np.testing.assert_array_equal(a.y_test, b.y_test)
        self.assertNotEqual(a.fold_sha256, c.fold_sha256)

        # Changing n_test must not alter the training stream at all.
        d = lg.make_two_hop_fold(5, "strong", n_train=24, n_test=5)
        self.assertTrue(torch.equal(a.x_train, d.x_train))
        np.testing.assert_array_equal(a.f_train, d.f_train)
        np.testing.assert_array_equal(a.y_train, d.y_train)
        np.testing.assert_array_equal(a.oracle_train, d.oracle_train)

    def test_unknown_kind_raises(self) -> None:
        with self.assertRaises(ValueError):
            lg.make_two_hop_fold(5, "signal", n_train=24, n_test=10)

    def test_planted_tiers_and_edges_for_modes(self) -> None:
        gf = lg.make_two_hop_fold(5, "strong", n_train=24, n_test=20)
        self.assertEqual(gf.generator, "twohop")
        self.assertTrue(torch.all(gf.x_train[:, :, :, 1] == 1.0))
        self.assertTrue(torch.all(gf.x_test[:, :, :, 1] == 1.0))
        self.assertIsNone(gf.edge_q)
        self.assertIsNone(gf.edge_sign)
        self.assertFalse(bool(gf.edge_is_fallback.any()))

        # Planted tiers: path 1 (4->1, 1->0) core; path 2 (5->2 cand, 2->0 core); decoy (6->3, 3->0) cand.
        e_two = lg.edges_for(gf, "two")
        by_pair = dict(zip(_edge_pairs(e_two), e_two.edge_type.tolist(), strict=True))
        self.assertEqual(by_pair, {
            (4, 1): 0, (1, 0): 0,
            (5, 2): 1, (2, 0): 0,
            (6, 3): 1, (3, 0): 1,
        })
        truth_by_pair = dict(zip(_edge_pairs(e_two), gf.edge_is_true.tolist(), strict=True))
        self.assertEqual(truth_by_pair, {
            (4, 1): True, (1, 0): True,
            (5, 2): True, (2, 0): True,
            (6, 3): False, (3, 0): False,
        })

        # Noise regime marks all edges false.
        gf_noise = lg.make_two_hop_fold(5, "noise", n_train=24, n_test=20)
        self.assertFalse(bool(gf_noise.edge_is_true.any()))

        # Core keeps only the three tier-0 edges.
        e_core = lg.edges_for(gf, "core")
        self.assertEqual(set(_edge_pairs(e_core)), {(4, 1), (1, 0), (2, 0)})
        self.assertTrue(torch.all(e_core.edge_type == 0))

        # merged20 on twohop equals single (all 6 edges in rel 0).
        e_m20 = lg.edges_for(gf, "merged20")
        e_single = lg.edges_for(gf, "single")
        self.assertTrue(_edges_equal(e_m20, e_single))
        self.assertEqual(len(_edge_pairs(e_single)), 6)
        self.assertTrue(torch.all(e_single.edge_type == 0))

        # merged10 raises on twohop (no q-values).
        with self.assertRaises(ValueError):
            lg.edges_for(gf, "merged10")

        # cut removes exactly the named edges (NC1 and NC2).
        e_nc1 = lg.edges_for(gf, "single", cut=frozenset({(4, 1), (5, 2), (6, 3)}))
        self.assertEqual(set(_edge_pairs(e_nc1)), {(1, 0), (2, 0), (3, 0)})
        e_nc2 = lg.edges_for(gf, "two", cut=frozenset({(5, 2)}))
        self.assertNotIn((5, 2), _edge_pairs(e_nc2))
        self.assertEqual(len(_edge_pairs(e_nc2)), 5)

    def test_large_n_correlations_and_zero_self_lag(self) -> None:
        gf = lg.make_two_hop_fold(5, "strong", n_train=20_000, n_test=10)
        x_np = gf.x_train.numpy()
        y = gf.y_train

        # P1, P2, P3 inputs uncorrelated with y (|r| < 0.1 at n = 20,000).
        for p_node in (1, 2, 3):
            r = float(np.corrcoef(x_np[:, -1, p_node, 0], y)[0, 1])
            self.assertLess(abs(r), 0.1, f"P{p_node} correlation {r} not near 0")

        # CPI own-history coefficient within 0.05 of 0.
        s_t = x_np[:, -1, 0, 0]
        sin1, cos1 = gf.f_train[:, 6], gf.f_train[:, 7]
        g1_t, g2_t = gf.oracle_train[:, 0], gf.oracle_train[:, 1]
        design = np.column_stack([np.ones(len(y)), s_t, sin1, cos1, g1_t, g2_t])
        coef = np.linalg.lstsq(design, y, rcond=None)[0]
        self.assertLess(abs(float(coef[1])), 0.05)

        # Also check marginal OLS on [1, f_train] gives CPI s_T coefficient near 0.
        coef_head = np.linalg.lstsq(np.column_stack([np.ones(len(y)), gf.f_train]), y, rcond=None)[0]
        self.assertLess(abs(float(coef_head[1])), 0.05)

    def test_independent_ols_oracle_and_planted_correlation(self) -> None:
        for kind in ("moderate", "strong"):
            gf = lg.make_two_hop_fold(5, kind, n_train=109, n_test=500)
            g1_tr = gf.x_train[:, -1, 4, 0].numpy().astype(np.float64)
            g2_tr = gf.x_train[:, -1, 5, 0].numpy().astype(np.float64)
            g1_te = gf.x_test[:, -1, 4, 0].numpy().astype(np.float64)
            g2_te = gf.x_test[:, -1, 5, 0].numpy().astype(np.float64)

            # Independent OLS on [1, f, g1_T, g2_T] read directly from node channels 4 and 5.
            a_oracle = np.column_stack([np.ones(len(gf.y_train)), gf.f_train, g1_tr, g2_tr])
            b_oracle = np.column_stack([np.ones(len(gf.y_test)), gf.f_test, g1_te, g2_te])
            coef = np.linalg.lstsq(a_oracle, gf.y_train, rcond=None)[0]
            mse_indep = float(np.mean((b_oracle @ coef - gf.y_test) ** 2))
            self.assertAlmostEqual(lg.oracle_mse(gf), mse_indep, places=5)

            # Oracle's grandparent correction correlates > 0.99 with planted_test at B = 109.
            gp_correction = np.column_stack([g1_te, g2_te]) @ coef[-2:]
            self.assertGreater(float(np.corrcoef(gp_correction, gf.planted_test)[0, 1]), 0.99)

            # In large samples, pred_oracle - pred_ols_start also correlates > 0.99 with planted_test.
            big = lg.make_two_hop_fold(5, kind, n_train=5000, n_test=500)
            a_base = np.column_stack([np.ones(len(big.y_train)), big.f_train])
            b_base = np.column_stack([np.ones(len(big.y_test)), big.f_test])
            pred_ols_start = b_base @ np.linalg.lstsq(a_base, big.y_train, rcond=None)[0]
            corr = float(np.corrcoef(lg.oracle_predict(big) - pred_ols_start, big.planted_test)[0, 1])
            self.assertGreater(corr, 0.99, f"{kind} oracle correction correlation {corr} <= 0.99")

    def test_edge_in_two_tiers_raises(self) -> None:
        gf = lg.make_two_hop_fold(5, "strong", n_train=24, n_test=10)
        dup_index = torch.tensor([[1, 1], [0, 0]], dtype=torch.int64)
        dup_tier = torch.tensor([0, 1], dtype=torch.int64)
        dup_bool = torch.tensor([True, True], dtype=torch.bool)
        with self.assertRaises(ValueError):
            dataclasses.replace(
                gf,
                edge_index=dup_index,
                edge_tier=dup_tier,
                edge_is_true=dup_bool,
                edge_is_fallback=torch.zeros(2, dtype=torch.bool),
            )
        # Also verify edges_for itself rejects a bypassed object with an edge in two tiers.
        bypassed = SimpleNamespace(
            edge_index=dup_index,
            edge_tier=dup_tier,
            edge_is_fallback=torch.zeros(2, dtype=torch.bool),
            edge_q=None,
            edge_sign=None,
        )
        with self.assertRaises(ValueError):
            lg.edges_for(bypassed, "two")  # type: ignore[arg-type]

    def test_unknown_tiers_mode_raises(self) -> None:
        gf = lg.make_two_hop_fold(5, "strong", n_train=24, n_test=10)
        with self.assertRaises(ValueError):
            lg.edges_for(gf, "bogus")


class LeakageGuard1AndDigestTests(unittest.TestCase):
    def test_guard1_replacing_held_out_leaves_head_and_scale_identical(self) -> None:
        gf = lg.make_two_hop_fold(5, "strong", n_train=24, n_test=20)
        other = lg.make_two_hop_fold(6, "strong", n_train=24, n_test=20)
        swapped = dataclasses.replace(
            gf,
            x_test=other.x_test,
            f_test=other.f_test,
            y_test=other.y_test + 100.0,
            oracle_test=other.oracle_test,
            planted_test=other.planted_test,
        )
        cfg = syn.FitConfig(epochs=2)
        m1, h1, s1 = lgm.build_cell(lgm.cell_spec("A00"), gf, 5, cfg)
        m2, h2, s2 = lgm.build_cell(lgm.cell_spec("A00"), swapped, 5, cfg)

        self.assertTrue(torch.equal(h1.linear.weight, h2.linear.weight))
        self.assertTrue(torch.equal(h1.linear.bias, h2.linear.bias))
        self.assertTrue(torch.equal(s1.mean, s2.mean))
        self.assertTrue(torch.equal(s1.scale, s2.scale))
        self.assertTrue(torch.equal(m1.target_mean, m2.target_mean))
        self.assertTrue(torch.equal(m1.target_scale, m2.target_scale))

        # Compare returned head and scale against independently computed train-only values.
        y_tr_f32 = gf.y_train.astype(np.float32).astype(np.float64)
        self.assertAlmostEqual(float(s1.mean[0]), float(np.mean(y_tr_f32)), places=6)
        self.assertAlmostEqual(float(s1.scale[0]), float(np.std(y_tr_f32, ddof=0)), places=6)
        self.assertGreater(abs(float(s1.mean[0]) - float(np.mean(np.concatenate([gf.y_train, swapped.y_test])))), 1.0)

        design = np.column_stack([np.ones(len(gf.y_train), dtype=np.float64), gf.f_train])
        coef, *_ = np.linalg.lstsq(design, gf.y_train - float(gf.y_train.mean()), rcond=None)
        np.testing.assert_allclose(h1.linear.weight.detach().numpy().ravel(), coef[1:], atol=1e-5, rtol=1e-5)
        self.assertAlmostEqual(float(h1.linear.bias.detach()[0]), float(coef[0]), places=5)

    def test_y_test_sha256_is_ordered_bytes_digest(self) -> None:
        gf = lg.make_two_hop_fold(5, "strong", n_train=24, n_test=20)
        expected = hashlib.sha256(np.ascontiguousarray(gf.y_test, dtype=np.float64).tobytes()).hexdigest()
        self.assertEqual(gf.y_test_sha256, expected)
        permuted = np.flip(gf.y_test).copy()
        self.assertNotEqual(
            hashlib.sha256(np.ascontiguousarray(permuted, dtype=np.float64).tobytes()).hexdigest(),
            gf.y_test_sha256,
        )


def _independent_ols_t_p(
    f_train: np.ndarray, y_train: np.ndarray, cand_train: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Full OLS y ~ 1 + f_train + c_j per candidate (independent check of FWL)."""
    n_obs, n_cand = cand_train.shape
    df = n_obs - 12
    t_vals = np.empty(n_cand, dtype=np.float64)
    p_vals = np.empty(n_cand, dtype=np.float64)
    ones = np.ones(n_obs, dtype=np.float64)
    for j in range(n_cand):
        x = np.column_stack([ones, f_train, cand_train[:, j]])
        coef, *_ = np.linalg.lstsq(x, y_train, rcond=None)
        resid = y_train - x @ coef
        sigma2 = float(resid @ resid) / df
        xtx_inv = np.linalg.inv(x.T @ x)
        se = float(np.sqrt(sigma2 * xtx_inv[-1, -1]))
        t_vals[j] = float(coef[-1]) / se
        p_vals[j] = float(2.0 * scipy_stats.t.sf(abs(t_vals[j]), df))
    return t_vals, p_vals


def _make_q_fixture(
    n_obs: int, n_cand: int, target_p: dict[int, float], *, seed: int = 123
) -> tuple[np.ndarray, np.ndarray]:
    """Construct orthogonal residual arrays whose t-tests hit exact two-sided p-values."""
    df = n_obs - 12
    rng = np.random.default_rng(seed)
    # Build orthonormal basis Q of size [n_obs, n_cand + 1] so each candidate is orthogonal to others.
    q_mat, _ = np.linalg.qr(rng.standard_normal((n_obs, n_cand + 1)))
    # Base noise vector lives on column n_cand; each candidate gets a controlled correlation with resid_y.
    u_noise = q_mat[:, n_cand]
    cand = q_mat[:, :n_cand].copy()
    # We construct resid_y = u_noise + sum_j alpha_j * cand_j, then solve for exact r_j per candidate.
    # For a single non-null or mutually orthogonal non-nulls, simpler: make y = u_noise (unit norm),
    # and set cand_j = r_j * u_noise + sqrt(1 - r_j^2) * q_j so corr(y, cand_j) == r_j exactly!
    resid_y = u_noise.copy()
    for j in range(n_cand):
        p_val = target_p.get(j, 0.9)
        t_target = float(scipy_stats.t.isf(p_val / 2.0, df))
        r_target = t_target / np.sqrt(df + t_target * t_target)
        cand[:, j] = r_target * resid_y + np.sqrt(1.0 - r_target * r_target) * q_mat[:, j]
    return resid_y, cand


class BhAdjustAndScreenTiersTests(unittest.TestCase):
    def test_bh_adjust_exact_example_and_edge_cases(self) -> None:
        q = lg.bh_adjust([0.01, 0.04, 0.03, 0.5])
        np.testing.assert_allclose(q, [0.04, 0.04 * 4 / 3, 0.04 * 4 / 3, 0.5], rtol=0, atol=1e-15)
        self.assertEqual(lg.bh_adjust([]).shape, (0,))
        np.testing.assert_allclose(lg.bh_adjust([0.02, 0.02]), [0.02, 0.02], atol=1e-15)
        with self.assertRaises(ValueError):
            lg.bh_adjust([-0.01, 0.5])
        with self.assertRaises(ValueError):
            lg.bh_adjust([0.5, 1.01])
        with self.assertRaises(ValueError):
            lg.bh_adjust([float("nan")])

    def test_guard2_screen_tiers_accepts_train_arrays_only(self) -> None:
        sig = inspect.signature(lg.screen_tiers)
        self.assertEqual(list(sig.parameters), ["resid_train", "cand_resid_train"])

    def test_screen_tiers_matches_independent_full_ols_and_tiers_disjoint(self) -> None:
        gf = lg.make_screened_fold(5, "strong", n_train=109, n_test=20)
        cand_train = gf.x_train[:, -1, 1:, 0].numpy().astype(np.float64)
        t_ols, p_ols = _independent_ols_t_p(gf.f_train, gf.y_train, cand_train)
        q_ols = lg.bh_adjust(p_ols)

        resid_y = lg.residualise_on_head(gf.f_train, gf.y_train)
        resid_c = lg.residualise_on_head(gf.f_train, cand_train)
        screen = lg.screen_tiers(resid_y, resid_c)

        np.testing.assert_allclose(screen.q, q_ols, rtol=1e-5, atol=1e-6)
        np.testing.assert_array_equal(screen.sign, np.sign(t_ols))
        core_set, cand_set = set(screen.core), set(screen.candidate)
        self.assertTrue(core_set.isdisjoint(cand_set))
        if screen.fallback is not None:
            self.assertEqual(len(screen.core), 0)
            self.assertNotIn(screen.fallback, cand_set)

    def test_empty_core_fallback_and_q_008_fixture(self) -> None:
        # Candidate 0 has p = 0.08 / 29 -> BH q == 0.08; candidate 1 has p = 0.16 * 2 / 29 -> BH q == 0.16.
        resid_y, cand = _make_q_fixture(109, 29, {0: 0.08 / 29.0, 1: 0.16 * 2.0 / 29.0})
        screen = lg.screen_tiers(resid_y, cand)
        self.assertEqual(screen.core, ())
        self.assertEqual(screen.fallback, 0)
        self.assertAlmostEqual(float(screen.q[0]), 0.08, places=12)
        self.assertAlmostEqual(float(screen.q[1]), 0.16, places=12)
        self.assertNotIn(0, screen.candidate)
        self.assertEqual(screen.candidate, (1,))

        # Verify fold edge assembly puts node 1 (cand 0) in relation 0 as fallback, out of candidate, q == 0.08.
        edges = lg.build_screened_edges(screen, np.zeros(29, dtype=np.float64))
        edge_index, edge_tier, edge_is_true, edge_is_fallback, edge_q, edge_sign = edges
        pairs = [(int(edge_index[0, i]), int(edge_index[1, i])) for i in range(edge_index.shape[1])]
        self.assertEqual(pairs, [(1, 0), (2, 0)])
        self.assertEqual(edge_tier.tolist(), [0, 1])
        self.assertEqual(edge_is_fallback.tolist(), [True, False])
        self.assertFalse(bool(edge_is_true.any()))
        self.assertAlmostEqual(float(edge_q[0]), 0.08, places=12)
        self.assertAlmostEqual(float(edge_q[1]), 0.16, places=12)
        self.assertEqual(edge_sign.shape, (2,))

        # Wrap into a GraphFold and verify edges_for("two"), edges_for("core"), edges_for("merged10").
        base = lg.make_screened_fold(5, "noise", n_train=24, n_test=10)
        gf = dataclasses.replace(
            base,
            edge_index=edge_index,
            edge_tier=edge_tier,
            edge_is_true=edge_is_true,
            edge_is_fallback=edge_is_fallback,
            edge_q=edge_q,
            edge_sign=edge_sign,
        )
        e_two = lg.edges_for(gf, "two")
        self.assertEqual(_edge_pairs(e_two), [(1, 0), (2, 0)])
        self.assertEqual(e_two.edge_type.tolist(), [0, 1])
        self.assertAlmostEqual(float(e_two.edge_q[0]), 0.08, places=12)

        e_core = lg.edges_for(gf, "core")
        self.assertEqual(_edge_pairs(e_core), [(1, 0)])
        self.assertEqual(e_core.edge_type.tolist(), [0])

        e_m10 = lg.edges_for(gf, "merged10")
        self.assertEqual(_edge_pairs(e_m10), [(1, 0)])
        self.assertEqual(e_m10.edge_type.tolist(), [0])

    def test_merged10_uses_fallback_when_no_q_le_010(self) -> None:
        # Smallest q == 0.18 (> 0.10): merged10 must fall back to the fallback edge in rel 0.
        resid_y, cand = _make_q_fixture(109, 29, {3: 0.18 / 29.0})
        screen = lg.screen_tiers(resid_y, cand)
        self.assertEqual(screen.core, ())
        self.assertEqual(screen.fallback, 3)
        self.assertEqual(screen.candidate, ())
        self.assertAlmostEqual(float(screen.q[3]), 0.18, places=12)

        edges = lg.build_screened_edges(screen, np.zeros(29, dtype=np.float64))
        base = lg.make_screened_fold(5, "noise", n_train=24, n_test=10)
        gf = dataclasses.replace(
            base,
            edge_index=edges[0],
            edge_tier=edges[1],
            edge_is_true=edges[2],
            edge_is_fallback=edges[3],
            edge_q=edges[4],
            edge_sign=edges[5],
        )
        e_m10 = lg.edges_for(gf, "merged10")
        self.assertEqual(_edge_pairs(e_m10), [(4, 0)])
        self.assertEqual(e_m10.edge_type.tolist(), [0])
        self.assertAlmostEqual(float(e_m10.edge_q[0]), 0.18, places=12)

    def test_nonfinite_residuals_raise(self) -> None:
        rng = np.random.default_rng(77)
        resid_y = rng.standard_normal(40)
        cand = rng.standard_normal((40, 5))
        for bad_val in (np.nan, np.inf, -np.inf):
            bad_y = resid_y.copy()
            bad_y[3] = bad_val
            bad_c = cand.copy()
            bad_c[5, 2] = bad_val
            with self.subTest(target="resid_train", val=bad_val), self.assertRaises(ValueError):
                lg.conditional_t_stats(bad_y, cand)
            with self.subTest(target="cand_resid_train", val=bad_val), self.assertRaises(ValueError):
                lg.conditional_t_stats(resid_y, bad_c)
            with self.subTest(target="screen_tiers_y", val=bad_val), self.assertRaises(ValueError):
                lg.screen_tiers(bad_y, cand)
            with self.subTest(target="screen_tiers_c", val=bad_val), self.assertRaises(ValueError):
                lg.screen_tiers(resid_y, bad_c)


class _RecordingRng:
    """Thin proxy over np.random.Generator recording the final 1-D standard_normal innovation draw."""

    def __init__(self, inner: np.random.Generator) -> None:
        self._inner = inner
        self.last_1d: np.ndarray | None = None

    def standard_normal(self, size: int | tuple[int, ...] | None = None) -> np.ndarray:
        out = self._inner.standard_normal(size)
        if isinstance(size, int):
            self.last_1d = out.copy()
        return out

    def integers(self, *args: object, **kwargs: object) -> object:
        return self._inner.integers(*args, **kwargs)  # type: ignore[call-overload]


class ScreenedFoldTests(unittest.TestCase):
    def test_base_label_equation_with_controlled_innovations_and_large_n(self) -> None:
        real_default_rng = np.random.default_rng
        for kind, beta_fn in (
            ("noise", lambda x: np.zeros(x.shape[0], dtype=np.float64)),
            ("moderate", lambda x: 0.22 * x[:, -1, 1:7, 0].sum(axis=1)),
            ("strong", lambda x: 0.22 * x[:, -1, 1:7, 0].sum(axis=1) + 1.0 * x[:, -1, 7, 0]),
        ):
            recorders: list[_RecordingRng] = []

            def make_rng(seed: int, _rec: list[_RecordingRng] = recorders) -> _RecordingRng:
                rec = _RecordingRng(real_default_rng(seed))
                _rec.append(rec)
                return rec

            with mock.patch.object(np.random, "default_rng", side_effect=make_rng):
                gf = lg.make_screened_fold(5, kind, n_train=60, n_test=80)
            self.assertEqual(len(recorders), 2)
            for x_t, y_arr, rec in (
                (gf.x_train, gf.y_train, recorders[0]),
                (gf.x_test, gf.y_test, recorders[1]),
            ):
                assert rec.last_1d is not None
                x_np = x_t.numpy().astype(np.float64)
                expected = (
                    0.7 * x_np[:, -1, 0, 0]
                    + 0.5 * x_np[:, -1, 0, 2]
                    + 0.3 * x_np[:, -1, 0, 3]
                    + beta_fn(x_np)
                    + np.sqrt(syn.NOISE_VAR) * rec.last_1d
                )
                np.testing.assert_allclose(y_arr, expected, atol=1e-5, rtol=1e-5)

        # Large-n OLS check on noise fold verifies base coefficients and innovation SD independently.
        big = lg.make_screened_fold(5, "noise", n_train=109, n_test=10_000)
        x_te = big.x_test.numpy().astype(np.float64)
        design = np.column_stack([
            np.ones(len(big.y_test)), x_te[:, -1, 0, 0], x_te[:, -1, 0, 2], x_te[:, -1, 0, 3],
        ])
        coef, *_ = np.linalg.lstsq(design, big.y_test, rcond=None)
        resid_sd = float(np.std(big.y_test - design @ coef, ddof=0))
        np.testing.assert_allclose(coef, [0.0, 0.7, 0.5, 0.3], atol=0.04)
        self.assertAlmostEqual(resid_sd, 0.8, delta=0.03)

    def test_frozen_label_equation_betas_and_oracle_per_regime(self) -> None:
        noise = lg.make_screened_fold(5, "noise", n_train=109, n_test=120)
        mod = lg.make_screened_fold(5, "moderate", n_train=109, n_test=120)
        strong = lg.make_screened_fold(5, "strong", n_train=109, n_test=120)

        for gf in (noise, mod, strong):
            self.assertEqual(gf.generator, "screened")
            self.assertTrue(torch.all(gf.x_train[:, :, :, 1] == 1.0))
            self.assertTrue(torch.all(gf.x_test[:, :, :, 1] == 1.0))
            self.assertIsNotNone(gf.edge_q)
            self.assertIsNotNone(gf.edge_sign)

        # Oracle column counts: 0 (noise), 6 (moderate: nodes 1..6), 7 (strong: nodes 1..7).
        self.assertEqual(noise.oracle_train.shape, (109, 0))
        self.assertEqual(noise.oracle_test.shape, (120, 0))
        self.assertEqual(mod.oracle_train.shape, (109, 6))
        self.assertEqual(mod.oracle_test.shape, (120, 6))
        self.assertEqual(strong.oracle_train.shape, (109, 7))
        self.assertEqual(strong.oracle_test.shape, (120, 7))

        # Shared RNG streams across regimes let us verify exact beta vectors on train and test.
        np.testing.assert_array_equal(noise.planted_test, np.zeros(120))
        np.testing.assert_allclose(mod.y_train - noise.y_train, 0.22 * mod.oracle_train.sum(axis=1), atol=1e-12)
        np.testing.assert_allclose(mod.y_test - noise.y_test, mod.planted_test, atol=1e-12)
        np.testing.assert_allclose(mod.planted_test, 0.22 * mod.oracle_test.sum(axis=1), atol=1e-12)
        np.testing.assert_allclose(strong.y_train - mod.y_train, 1.0 * strong.oracle_train[:, 6], atol=1e-12)
        np.testing.assert_allclose(strong.y_test - mod.y_test, 1.0 * strong.oracle_test[:, 6], atol=1e-12)
        np.testing.assert_allclose(
            strong.planted_test,
            0.22 * strong.oracle_test[:, :6].sum(axis=1) + 1.0 * strong.oracle_test[:, 6],
            atol=1e-12,
        )

        # Independent OLS oracle check on all three regimes.
        for gf in (noise, mod, strong):
            a = np.column_stack([np.ones(len(gf.y_train)), gf.f_train, gf.oracle_train])
            b = np.column_stack([np.ones(len(gf.y_test)), gf.f_test, gf.oracle_test])
            pred = b @ np.linalg.lstsq(a, gf.y_train, rcond=None)[0]
            self.assertAlmostEqual(lg.oracle_mse(gf), float(np.mean((pred - gf.y_test) ** 2)), places=12)

        # True-edge flags match true parent set for each regime.
        self.assertFalse(bool(noise.edge_is_true.any()))
        for gf, true_nodes in ((mod, set(range(1, 7))), (strong, set(range(1, 8)))):
            for i in range(gf.edge_index.shape[1]):
                src = int(gf.edge_index[0, i])
                self.assertEqual(bool(gf.edge_is_true[i]), src in true_nodes)

    def test_screened_held_out_invariance_and_unknown_kind(self) -> None:
        a = lg.make_screened_fold(5, "moderate", n_train=109, n_test=200)
        b = lg.make_screened_fold(5, "moderate", n_train=109, n_test=7)
        self.assertTrue(torch.equal(a.x_train, b.x_train))
        np.testing.assert_array_equal(a.y_train, b.y_train)
        self.assertTrue(torch.equal(a.edge_index, b.edge_index))
        self.assertTrue(torch.equal(a.edge_tier, b.edge_tier))
        self.assertTrue(torch.equal(a.edge_is_fallback, b.edge_is_fallback))
        self.assertTrue(torch.equal(a.edge_q, b.edge_q))
        self.assertTrue(torch.equal(a.edge_sign, b.edge_sign))

        # Guard 1: replacing held-out draws (same n_test, different test stream) leaves screen byte-identical.
        orig_stream_seed = lg.stream_seed

        def alt_test_stream(component: str, seed: int) -> int:
            return orig_stream_seed(component, 999 if component.endswith(":test") else seed)

        with mock.patch.object(lg, "stream_seed", side_effect=alt_test_stream):
            c = lg.make_screened_fold(5, "moderate", n_train=109, n_test=200)
        self.assertFalse(np.array_equal(a.y_test, c.y_test))
        self.assertTrue(torch.equal(a.edge_index, c.edge_index))
        self.assertTrue(torch.equal(a.edge_tier, c.edge_tier))
        self.assertTrue(torch.equal(a.edge_is_fallback, c.edge_is_fallback))
        self.assertTrue(torch.equal(a.edge_q, c.edge_q))
        self.assertTrue(torch.equal(a.edge_sign, c.edge_sign))

        with self.assertRaises(ValueError):
            lg.make_screened_fold(5, "signal", n_train=24, n_test=10)


class FalseEdgeFoldTests(unittest.TestCase):
    def test_base_label_equation_and_neighbour_rho(self) -> None:
        real_default_rng = np.random.default_rng
        for kind, coef in (("noise", 0.0), ("moderate", 1.0), ("strong", 2.0)):
            recorders: list[_RecordingRng] = []

            def make_rng(seed: int, _rec: list[_RecordingRng] = recorders) -> _RecordingRng:
                rec = _RecordingRng(real_default_rng(seed))
                _rec.append(rec)
                return rec

            with mock.patch.object(np.random, "default_rng", side_effect=make_rng):
                gf = lg.make_false_edge_fold(5, kind, n_train=60, n_test=80)
            self.assertEqual(len(recorders), 2)
            for x_t, y_arr, rec in (
                (gf.x_train, gf.y_train, recorders[0]),
                (gf.x_test, gf.y_test, recorders[1]),
            ):
                assert rec.last_1d is not None
                x_np = x_t.numpy().astype(np.float64)
                expected = (
                    0.7 * x_np[:, -1, 0, 0]
                    + 0.5 * x_np[:, -1, 0, 2]
                    + 0.3 * x_np[:, -1, 0, 3]
                    + coef * x_np[:, -1, 1, 0]
                    + np.sqrt(syn.NOISE_VAR) * rec.last_1d
                )
                np.testing.assert_allclose(y_arr, expected, atol=1e-5, rtol=1e-5)

        # Large-n OLS check on noise fold + lag-1 autocorrelation of node 1 channel 0.
        big_noise = lg.make_false_edge_fold(5, "noise", n_train=109, n_test=10_000)
        x_te = big_noise.x_test.numpy().astype(np.float64)
        design = np.column_stack([
            np.ones(len(big_noise.y_test)), x_te[:, -1, 0, 0], x_te[:, -1, 0, 2], x_te[:, -1, 0, 3],
        ])
        coef_ols, *_ = np.linalg.lstsq(design, big_noise.y_test, rcond=None)
        resid_sd = float(np.std(big_noise.y_test - design @ coef_ols, ddof=0))
        np.testing.assert_allclose(coef_ols, [0.0, 0.7, 0.5, 0.3], atol=0.04)
        self.assertAlmostEqual(resid_sd, 0.8, delta=0.03)

        big_mod = lg.make_false_edge_fold(5, "moderate", n_train=40, n_test=2000)
        big_strong = lg.make_false_edge_fold(5, "strong", n_train=40, n_test=2000)
        nbr_mod = big_mod.x_test[:, :, 1, 0].numpy().astype(np.float64)
        nbr_strong = big_strong.x_test[:, :, 1, 0].numpy().astype(np.float64)
        rho_mod = float(np.corrcoef(nbr_mod[:, :-1].ravel(), nbr_mod[:, 1:].ravel())[0, 1])
        rho_strong = float(np.corrcoef(nbr_strong[:, :-1].ravel(), nbr_strong[:, 1:].ravel())[0, 1])
        self.assertLess(abs(rho_mod), 0.05)
        self.assertAlmostEqual(rho_strong, 0.9, delta=0.03)

    def test_four_edges_top_abs_t_nulls_and_held_out_invariance(self) -> None:
        for kind, coef in (("noise", 0.0), ("moderate", 1.0), ("strong", 2.0)):
            gf = lg.make_false_edge_fold(5, kind, n_train=109, n_test=100)
            self.assertEqual(gf.generator, "falseedge")
            self.assertEqual(gf.kind, kind)
            self.assertTrue(torch.all(gf.x_train[:, :, :, 1] == 1.0))
            self.assertIsNone(gf.edge_q)
            self.assertIsNone(gf.edge_sign)
            self.assertFalse(bool(gf.edge_is_fallback.any()))

            # Exactly four in-edges into CPI, all in relation 0: node 1 + 3 nulls.
            pairs = [(int(gf.edge_index[0, i]), int(gf.edge_index[1, i])) for i in range(gf.edge_index.shape[1])]
            self.assertEqual(len(pairs), 4)
            self.assertTrue(all(dst == 0 for _, dst in pairs))
            self.assertEqual(pairs[0], (1, 0))
            self.assertEqual(gf.edge_tier.tolist(), [0, 0, 0, 0])
            self.assertEqual(gf.edge_is_true.tolist(), [kind != "noise", False, False, False])

            # Independently verify the 3 nulls are the top-|t| nulls on train rows.
            null_cand_train = gf.x_train[:, -1, 2:, 0].numpy().astype(np.float64)
            t_ols, _ = _independent_ols_t_p(gf.f_train, gf.y_train, null_cand_train)
            top3 = sorted(int(idx) + 2 for idx in np.argsort(-np.abs(t_ols), kind="mergesort")[:3])
            self.assertEqual([src for src, _ in pairs[1:]], top3)

            # Oracle is node 1's origin value; planted_test == coef * oracle_test[:, 0].
            self.assertEqual(gf.oracle_train.shape, (109, 1))
            np.testing.assert_allclose(gf.planted_test, coef * gf.oracle_test[:, 0], atol=1e-12)

            # edges_for("two") keeps all 4 edges in relation 0 and equals "core"; "merged10" raises.
            e_two = lg.edges_for(gf, "two")
            e_core = lg.edges_for(gf, "core")
            self.assertTrue(_edges_equal(e_two, e_core))
            self.assertEqual(len(_edge_pairs(e_two)), 4)
            self.assertTrue(torch.all(e_two.edge_type == 0))
            self.assertIsNone(e_two.edge_q)
            with self.assertRaises(ValueError):
                lg.edges_for(gf, "merged10")

            # Held-out invariance: replacing held-out rows with fresh draws leaves selection byte-identical.
            orig_stream_seed = lg.stream_seed

            def alt_test_stream(
                component: str,
                seed: int,
                _orig: Callable[[str, int], int] = orig_stream_seed,
            ) -> int:
                return _orig(component, 999 if component.endswith(":test") else seed)

            with mock.patch.object(lg, "stream_seed", side_effect=alt_test_stream):
                gf_alt = lg.make_false_edge_fold(5, kind, n_train=109, n_test=100)
            self.assertFalse(np.array_equal(gf.y_test, gf_alt.y_test))
            self.assertTrue(torch.equal(gf.edge_index, gf_alt.edge_index))
            self.assertTrue(torch.equal(gf.edge_tier, gf_alt.edge_tier))
            self.assertTrue(torch.equal(gf.edge_is_true, gf_alt.edge_is_true))

        with self.assertRaises(ValueError):
            lg.make_false_edge_fold(5, "signal", n_train=24, n_test=10)


class ScreenCheckTests(unittest.TestCase):
    def test_screen_check_structure_tables_and_band_checks(self) -> None:
        result = lg.run_screen_check(seeds=(1000, 1001, 1002, 1003, 1004))
        self.assertEqual(result.n_seeds, 5)
        self.assertIn("noise", result.discoveries)
        self.assertIn("moderate", result.discoveries)
        self.assertIn("strong", result.discoveries)
        self.assertEqual(sorted(result.discoveries["moderate"]["parents"]), list(range(1, 7)))
        self.assertEqual(sorted(result.discoveries["strong"]["parents"]), list(range(1, 8)))
        for regime in ("noise", "moderate", "strong"):
            fb = result.fallback[regime]
            self.assertEqual(fb["n_folds"], 5)
            self.assertGreaterEqual(fb["fallback_share"], 0.0)
            self.assertLessEqual(fb["fallback_share"], 1.0)
        # 2 noise discovery + 1 noise fallback + 6*2 moderate parents + 1 strong node 7 = 16 checks.
        self.assertEqual(len(result.band_checks), 16)
        self.assertEqual(result.generator_out_of_band, not result.all_passed)
        rendered = lg.format_screen_check(result)
        self.assertIn("Discoveries", rendered)
        self.assertIn("Fallback", rendered)

    def test_per_seed_records_support_recall_and_fdp_split_by_fallback(self) -> None:
        seeds = (1000, 1001, 1002, 1003, 1004)
        result = lg.run_screen_check(seeds=seeds)
        expected_true = {"noise": 0, "moderate": 6, "strong": 7}
        for regime, n_true in expected_true.items():
            per_seed = result.discoveries[regime]["per_seed"]
            self.assertEqual(len(per_seed), len(seeds))
            self.assertEqual([row["seed"] for row in per_seed], list(seeds))
            self.assertEqual(
                sum(int(row["is_fallback"]) for row in per_seed),
                result.fallback[regime]["n_fallback"],
            )
            for row in per_seed:
                self.assertEqual(row["n_true_parents"], n_true)
                self.assertEqual(set(row["slices"].keys()), {"q05", "q10", "q20", "q05_20"})
                for sl in row["slices"].values():
                    self.assertGreaterEqual(sl["discoveries"], sl["true_discoveries"])
                    self.assertGreaterEqual(sl["true_discoveries"], 0)
            # Reconstructing mean FDP from per_seed matches discoveries[regime]["mean_fdp"] exactly.
            for key in ("q05", "q10", "q20", "q05_20"):
                fdps = [
                    0.0
                    if r["slices"][key]["discoveries"] == 0
                    else (r["slices"][key]["discoveries"] - r["slices"][key]["true_discoveries"])
                    / r["slices"][key]["discoveries"]
                    for r in per_seed
                ]
                self.assertAlmostEqual(float(np.mean(fdps)), result.discoveries[regime]["mean_fdp"][key], places=12)

    def test_band_bounds_pinned_and_boundary_failures_set_out_of_band(self) -> None:
        expected_bounds: list[tuple[str, float | None, float | None]] = [
            ("noise_any_q05", None, 0.09),
            ("noise_any_q20", None, 0.275),
            ("noise_fallback_share", 0.91, None),
        ]
        for node in range(1, 7):
            expected_bounds.append((f"moderate_parent_{node}_core", 0.15, 0.60))
            expected_bounds.append((f"moderate_parent_{node}_candidate", 0.15, 0.50))
        expected_bounds.append(("strong_parent_7_core", 0.95, None))

        result = lg.run_screen_check(seeds=(1000, 1001))
        actual_bounds = [(c.name, c.lower, c.upper) for c in result.band_checks]
        self.assertEqual(actual_bounds, expected_bounds)

        def make_stats(
            *,
            n_q05: float = 0.09,
            n_q20: float = 0.275,
            n_fb: float = 0.91,
            mod_core: dict[int, float] | None = None,
            mod_cand: dict[int, float] | None = None,
            strong7: float = 0.95,
        ) -> tuple[dict[str, dict[str, object]], dict[str, dict[str, object]]]:
            mc = dict.fromkeys(range(1, 7), 0.15) if mod_core is None else mod_core
            md = dict.fromkeys(range(1, 7), 0.15) if mod_cand is None else mod_cand
            disc: dict[str, dict[str, object]] = {
                "noise": {"p_any_q05": n_q05, "p_any_q20": n_q20},
                "moderate": {
                    "parents": {
                        n: {"core_rate": mc[n], "candidate_rate": md[n]} for n in range(1, 7)
                    },
                },
                "strong": {"parents": {7: {"core_rate": strong7}}},
            }
            fb: dict[str, dict[str, object]] = {"noise": {"fallback_share": n_fb}, "moderate": {}, "strong": {}}
            return disc, fb

        # Inclusive lower/upper boundaries all pass.
        disc_low, fb_low = make_stats()
        with mock.patch.object(
            lg, "_screen_regime_stats", side_effect=lambda reg, _s: (disc_low[reg], fb_low[reg])
        ):
            res_low = lg.run_screen_check(seeds=(1000,))
        self.assertTrue(res_low.all_passed)
        self.assertFalse(res_low.generator_out_of_band)

        disc_hi, fb_hi = make_stats(
            mod_core=dict.fromkeys(range(1, 7), 0.60),
            mod_cand=dict.fromkeys(range(1, 7), 0.50),
        )
        with mock.patch.object(
            lg, "_screen_regime_stats", side_effect=lambda reg, _s: (disc_hi[reg], fb_hi[reg])
        ):
            res_hi = lg.run_screen_check(seeds=(1000,))
        self.assertTrue(res_hi.all_passed)
        self.assertFalse(res_hi.generator_out_of_band)

        # Each bound pushed just outside fails the exact named check and flips generator_out_of_band.
        eps = 1e-9
        cases: list[tuple[str, dict[str, object]]] = [
            ("noise_any_q05", {"n_q05": 0.09 + eps}),
            ("noise_any_q20", {"n_q20": 0.275 + eps}),
            ("noise_fallback_share", {"n_fb": 0.91 - eps}),
            ("strong_parent_7_core", {"strong7": 0.95 - eps}),
        ]
        for node in range(1, 7):
            low_c = dict.fromkeys(range(1, 7), 0.30)
            low_c[node] = 0.15 - eps
            hi_c = dict.fromkeys(range(1, 7), 0.30)
            hi_c[node] = 0.60 + eps
            low_d = dict.fromkeys(range(1, 7), 0.30)
            low_d[node] = 0.15 - eps
            hi_d = dict.fromkeys(range(1, 7), 0.30)
            hi_d[node] = 0.50 + eps
            cases.extend([
                (f"moderate_parent_{node}_core", {"mod_core": low_c}),
                (f"moderate_parent_{node}_core", {"mod_core": hi_c}),
                (f"moderate_parent_{node}_candidate", {"mod_cand": low_d}),
                (f"moderate_parent_{node}_candidate", {"mod_cand": hi_d}),
            ])
        for expected_name, overrides in cases:
            disc_f, fb_f = make_stats(**overrides)  # type: ignore[arg-type]
            with (
                self.subTest(failing=expected_name),
                mock.patch.object(
                    lg, "_screen_regime_stats", side_effect=lambda reg, _s, _d=disc_f, _f=fb_f: (_d[reg], _f[reg])
                ),
            ):
                res_f = lg.run_screen_check(seeds=(1000,))
                failed = [c.name for c in res_f.band_checks if not c.passed]
                self.assertEqual(failed, [expected_name])
                self.assertFalse(res_f.all_passed)
                self.assertTrue(res_f.generator_out_of_band)

    def test_accumulate_screen_fold_exact_rates_on_hand_built_folds(self) -> None:
        base = lg.make_screened_fold(5, "moderate", n_train=24, n_test=4)
        true_nodes = tuple(range(1, 7))
        acc = lg._RegimeAccumulator(
            true_nodes=true_nodes,
            parent_core=dict.fromkeys(true_nodes, 0),
            parent_cand=dict.fromkeys(true_nodes, 0),
            parent_q_slice=dict.fromkeys(true_nodes, 0),
            fdp_slices={"q05": [], "q10": [], "q20": [], "q05_20": []},
        )

        # Fold 0 (discovery core): 1 (true, q=.02, core), 8 (false, q=.04, core),
        #                          2 (true, q=.08, cand), 9 (false, q=.15, cand).
        f0 = dataclasses.replace(
            base,
            edge_index=torch.tensor([[1, 2, 8, 9], [0, 0, 0, 0]], dtype=torch.int64),
            edge_tier=torch.tensor([0, 1, 0, 1], dtype=torch.int64),
            edge_is_true=torch.tensor([True, True, False, False], dtype=torch.bool),
            edge_is_fallback=torch.tensor([False, False, False, False], dtype=torch.bool),
            edge_q=torch.tensor([0.02, 0.08, 0.04, 0.15], dtype=torch.float64),
            edge_sign=torch.tensor([1.0, 1.0, -1.0, 1.0], dtype=torch.float64),
        )
        # Fold 1 (fallback core, true parent with q=.08): 3 (true, q=.08, core+fb), 10 (false, q=.18, cand).
        f1 = dataclasses.replace(
            base,
            edge_index=torch.tensor([[3, 10], [0, 0]], dtype=torch.int64),
            edge_tier=torch.tensor([0, 1], dtype=torch.int64),
            edge_is_true=torch.tensor([True, False], dtype=torch.bool),
            edge_is_fallback=torch.tensor([True, False], dtype=torch.bool),
            edge_q=torch.tensor([0.08, 0.18], dtype=torch.float64),
            edge_sign=torch.tensor([1.0, -1.0], dtype=torch.float64),
        )
        # Fold 2 (fallback core, false parent with q=.50): 11 (false, q=.50, core+fb).
        f2 = dataclasses.replace(
            base,
            edge_index=torch.tensor([[11], [0]], dtype=torch.int64),
            edge_tier=torch.tensor([0], dtype=torch.int64),
            edge_is_true=torch.tensor([False], dtype=torch.bool),
            edge_is_fallback=torch.tensor([True], dtype=torch.bool),
            edge_q=torch.tensor([0.50], dtype=torch.float64),
            edge_sign=torch.tensor([-1.0], dtype=torch.float64),
        )

        for seed, fold in ((1000, f0), (1001, f1), (1002, f2)):
            lg._accumulate_screen_fold(acc, fold, "moderate", seed)

        self.assertEqual(acc.any_q05, 1)
        self.assertEqual(acc.any_q10, 2)
        self.assertEqual(acc.any_q20, 2)
        self.assertEqual(acc.n_fallback, 2)
        self.assertEqual(acc.fallback_true, 1)
        # Core is strictly q <= .05 (node 1 only; nodes 2 and 3 at q=.08 must NOT count as core).
        self.assertEqual(acc.parent_core, {1: 1, 2: 0, 3: 0, 4: 0, 5: 0, 6: 0})
        # Candidate tier excludes fallback node 3.
        self.assertEqual(acc.parent_cand, {1: 0, 2: 1, 3: 0, 4: 0, 5: 0, 6: 0})
        # Raw (.05, .20] slice includes both node 2 and fallback node 3.
        self.assertEqual(acc.parent_q_slice, {1: 0, 2: 1, 3: 1, 4: 0, 5: 0, 6: 0})

        np.testing.assert_allclose(acc.fdp_slices["q05"], [0.5, 0.0, 0.0], atol=1e-12)
        np.testing.assert_allclose(acc.fdp_slices["q10"], [1.0 / 3.0, 0.0, 0.0], atol=1e-12)
        np.testing.assert_allclose(acc.fdp_slices["q20"], [0.5, 0.5, 0.0], atol=1e-12)
        np.testing.assert_allclose(acc.fdp_slices["q05_20"], [0.5, 0.5, 0.0], atol=1e-12)

        self.assertEqual([r["is_fallback"] for r in acc.per_seed], [False, True, True])
        self.assertEqual(acc.per_seed[0]["slices"]["q05"], {"discoveries": 2, "true_discoveries": 1})
        self.assertEqual(acc.per_seed[0]["slices"]["q10"], {"discoveries": 3, "true_discoveries": 2})
        self.assertEqual(acc.per_seed[1]["slices"]["q10"], {"discoveries": 1, "true_discoveries": 1})
        self.assertEqual(acc.per_seed[2]["slices"]["q20"], {"discoveries": 0, "true_discoveries": 0})


class A3FoldSideTests(unittest.TestCase):
    def test_screen_stats_matches_screen_and_excluded_from_fold_sha256(self) -> None:
        fold = lg.make_screened_fold(5, "strong", n_train=40, n_test=12)
        self.assertIsNotNone(fold.screen_stats)
        assert fold.screen_stats is not None
        self.assertEqual(fold.screen_stats.candidates, tuple(range(1, syn.N)))
        self.assertEqual(fold.screen_stats.t_stat.shape, (syn.N - 1,))
        self.assertEqual(fold.screen_stats.p_val.shape, (syn.N - 1,))
        self.assertEqual(fold.screen_stats.q_val.shape, (syn.N - 1,))
        self.assertEqual(fold.screen_stats.sign.shape, (syn.N - 1,))
        self.assertEqual(len(fold.screen_stats.sha256), 64)

        # Selected fold edges must agree bit-for-bit with screen_stats on the same candidates.
        assert fold.edge_q is not None and fold.edge_sign is not None
        for i in range(fold.edge_index.shape[1]):
            src = int(fold.edge_index[0, i])
            self.assertEqual(float(fold.edge_q[i]), float(fold.screen_stats.q_val[src - 1]))
            self.assertEqual(float(fold.edge_sign[i]), float(fold.screen_stats.sign[src - 1]))

        # screen_stats is NOT part of fold_sha256, preserving T1 fold digests unchanged.
        without_stats = lg._build_fold(lg._FoldInputs(
            x_train=fold.x_train, x_test=fold.x_test, f_train=fold.f_train, f_test=fold.f_test,
            y_train=fold.y_train, y_test=fold.y_test, oracle_train=fold.oracle_train,
            oracle_test=fold.oracle_test, planted_test=fold.planted_test,
            edge_index=fold.edge_index, edge_tier=fold.edge_tier, edge_is_true=fold.edge_is_true,
            edge_is_fallback=fold.edge_is_fallback, edge_q=fold.edge_q, edge_sign=fold.edge_sign,
            kind=fold.kind, generator=fold.generator,
        ))
        self.assertEqual(fold.fold_sha256, without_stats.fold_sha256)

    def test_heldout_sha256_invariant_to_n_train_and_sensitive_to_permutation(self) -> None:
        for make_fn in (lg.make_screened_fold, lg.make_two_hop_fold, lg.make_false_edge_fold):
            f_small = make_fn(5, "moderate", n_train=24, n_test=16)
            f_large = make_fn(5, "moderate", n_train=48, n_test=16)
            self.assertEqual(lg.heldout_sha256(f_small), lg.heldout_sha256(f_large))
            perm = np.arange(16)[::-1].copy()
            permuted = dataclasses.replace(
                f_small,
                x_test=f_small.x_test[torch.tensor(perm, dtype=torch.int64)],
                f_test=f_small.f_test[perm],
                y_test=f_small.y_test[perm],
            )
            self.assertNotEqual(lg.heldout_sha256(f_small), lg.heldout_sha256(permuted))

    def test_frozen_universes_and_label_free_random_permutations(self) -> None:
        for gen in ("screened", "nonlin", "known1hop", "falseedge"):
            uni = lg.frozen_edge_universe(gen)
            self.assertEqual(tuple(uni.keys()), (0,))
            self.assertEqual(uni[0], tuple(range(1, syn.N)))
        uni_two = lg.frozen_edge_universe("twohop")
        self.assertEqual(tuple(uni_two.keys()), (0, 1, 2, 3))
        for tgt, srcs in uni_two.items():
            self.assertEqual(len(srcs), syn.N - 1)
            self.assertNotIn(tgt, srcs)

        # Permutations depend only on (generator, regime, seed, draw) via stream_seed("draw:...").
        p0 = lg.random_edge_permutations("screened", "moderate", 5, 0)
        p0_again = lg.random_edge_permutations("screened", "moderate", 5, 0)
        p1 = lg.random_edge_permutations("screened", "moderate", 5, 1)
        self.assertEqual(p0, p0_again)
        self.assertNotEqual(p0, p1)
        self.assertEqual(sorted(p0[0]), list(range(1, syn.N)))

        # Per-fit prefixes: rand matches m in-degree per target; rk2/rk3 take fixed prefix 2/3 into CPI.
        fold_scr = lg.make_screened_fold(5, "strong", n_train=40, n_test=12)
        m_deg = int(lg.edges_for(fold_scr, "merged20").edge_index.shape[1])
        e_rand = lg.edges_for_a3(fold_scr, "rand", seed=5, draw=0)
        self.assertEqual(int(e_rand.edge_index.shape[1]), m_deg)
        perm_scr = lg.random_edge_permutations("screened", "strong", 5, 0)[0]
        self.assertEqual(sorted(e_rand.edge_index[0].tolist()), sorted(perm_scr[:m_deg]))
        e_rk2 = lg.edges_for_a3(fold_scr, "rk2", seed=5, draw=0)
        e_rk3 = lg.edges_for_a3(fold_scr, "rk3", seed=5, draw=0)
        self.assertEqual(sorted(e_rk2.edge_index[0].tolist()), sorted(perm_scr[:2]))
        self.assertEqual(sorted(e_rk3.edge_index[0].tolist()), sorted(perm_scr[:3]))
        assert e_rk2.edge_q is not None and fold_scr.screen_stats is not None
        for i in range(2):
            src = int(e_rk2.edge_index[0, i])
            self.assertEqual(float(e_rk2.edge_q[i]), float(fold_scr.screen_stats.q_val[src - 1]))

        # twohop rand preserves per-target in-degree of m graph across targets 0, 1, 2, 3.
        fold_two = lg.make_two_hop_fold(5, "strong", n_train=24, n_test=12)
        e_two_rand = lg.edges_for_a3(fold_two, "rand", seed=5, draw=0)
        tgts = e_two_rand.edge_index[1].tolist()
        self.assertEqual((tgts.count(0), tgts.count(1), tgts.count(2), tgts.count(3)), (3, 1, 1, 1))
        self.assertIsNone(e_two_rand.edge_q)

    def test_top_k_tie_breaking_including_multiple_infinities(self) -> None:
        t = np.zeros(syn.N - 1, dtype=np.float64)
        # Multiple +/-inf ties at candidate indices 4, 1, 7 (nodes 5, 2, 8) -> lower index wins: nodes 2, 5, 8.
        t[4] = np.inf
        t[1] = -np.inf
        t[7] = np.inf
        t[0] = 5.0
        stats = lg.ScreenStats(
            candidates=tuple(range(1, syn.N)),
            t_stat=t,
            p_val=np.zeros(syn.N - 1, dtype=np.float64),
            q_val=np.zeros(syn.N - 1, dtype=np.float64),
            sign=np.sign(t),
            sha256="0" * 64,
        )
        self.assertEqual(lg.top_k_sources(stats, 2), (2, 5))
        self.assertEqual(lg.top_k_sources(stats, 3), (2, 5, 8))

        # Finite ties: equal |t| = 3.0 at indices 9, 2, 5 -> nodes 3, 6, 10.
        t_fin = np.zeros(syn.N - 1, dtype=np.float64)
        t_fin[9] = -3.0
        t_fin[2] = 3.0
        t_fin[5] = -3.0
        stats_fin = dataclasses.replace(stats, t_stat=t_fin, sign=np.sign(t_fin))
        self.assertEqual(lg.top_k_sources(stats_fin, 2), (3, 6))
        self.assertEqual(lg.top_k_sources(stats_fin, 3), (3, 6, 10))

    def test_g_true_reads_generator_beta_not_edge_is_true(self) -> None:
        # On a tiny screened moderate fold, BH screen misses some of nodes 1..6, yet G=true returns all 1..6.
        fold_mod = lg.make_screened_fold(5, "moderate", n_train=24, n_test=12)
        self.assertLess(int(fold_mod.edge_is_true.sum()), 6)
        e_true_mod = lg.edges_for_a3(fold_mod, "true")
        self.assertEqual(_edge_pairs(e_true_mod), [(i, 0) for i in range(1, 7)])

        fold_str = lg.make_screened_fold(5, "strong", n_train=24, n_test=12)
        self.assertEqual(_edge_pairs(lg.edges_for_a3(fold_str, "true")), [(i, 0) for i in range(1, 8)])

        fold_noise = lg.make_screened_fold(5, "noise", n_train=24, n_test=12)
        self.assertEqual(_edge_pairs(lg.edges_for_a3(fold_noise, "true")), [])

        fold_two = lg.make_two_hop_fold(5, "strong", n_train=24, n_test=12)
        self.assertEqual(_edge_pairs(lg.edges_for_a3(fold_two, "true")), [(1, 0), (2, 0), (4, 1), (5, 2)])
        self.assertEqual(_edge_pairs(lg.edges_for_a3(lg.make_two_hop_fold(5, "noise", n_train=24, n_test=12), "true")), [])

        fold_fe = lg.make_false_edge_fold(5, "strong", n_train=24, n_test=12)
        self.assertEqual(_edge_pairs(lg.edges_for_a3(fold_fe, "true")), [(1, 0)])
        self.assertEqual(_edge_pairs(lg.edges_for_a3(lg.make_false_edge_fold(5, "noise", n_train=24, n_test=12), "true")), [])

        fold_k1 = lg.from_d066(syn.make_fold(5, "strong", n_train=24, n_test=12))
        self.assertEqual(_edge_pairs(lg.edges_for_a3(fold_k1, "true")), [(1, 0)])
        self.assertEqual(_edge_pairs(lg.edges_for_a3(lg.from_d066(syn.make_fold(5, "noise", n_train=24, n_test=12)), "true")), [])

    def test_section73_inner_split_omitted_label_and_outer_degree_invariance(self) -> None:
        n_train = 40
        train_idx = list(range(8, n_train))
        val_idx = list(range(8))
        cfg = syn.FitConfig(epochs=2)

        def _rebuild_outer_with_y(fold: lg.GraphFold, new_y: np.ndarray) -> lg.GraphFold:
            if fold.generator in lg.SCREENED_LIKE_GENERATORS:
                cand = fold.x_train[:, -1, 1:, 0].numpy().astype(np.float64)
                st = lg.compute_screen_stats(fold.f_train, new_y, cand)
                sc = lg._tiers_from_stats(st)
                beta = lg._screened_beta(fold.kind)
                ei, et, eit, eif, eq, es = lg.build_screened_edges(sc, beta)
                return dataclasses.replace(
                    fold, y_train=new_y, edge_index=ei, edge_tier=et,
                    edge_is_true=eit, edge_is_fallback=eif, edge_q=eq, edge_sign=es, screen_stats=st,
                )
            if fold.generator == "falseedge":
                null_c = fold.x_train[:, -1, 2:, 0].numpy().astype(np.float64)
                nulls = lg.select_false_edge_nulls(fold.f_train, new_y, null_c)
                ei = torch.tensor([[syn.NBR, *nulls], [syn.CPI] * 4], dtype=torch.int64)
                return dataclasses.replace(fold, y_train=new_y, edge_index=ei)
            return dataclasses.replace(fold, y_train=new_y)

        folds = (
            lg.from_d066(syn.make_fold(5, "strong", n_train=n_train, n_test=12)),
            lg.make_two_hop_fold(5, "strong", n_train=n_train, n_test=12),
            lg.make_false_edge_fold(5, "strong", n_train=n_train, n_test=12),
            lg.make_screened_fold(5, "moderate", n_train=n_train, n_test=12),
        )
        for fold in folds:
            y_pert = fold.y_train.copy()
            # Perturb ONLY the omitted fifth's labels strongly and rebuild outer screen/null metadata.
            y_pert[val_idx] = y_pert[val_idx] + 50.0 * fold.x_train[val_idx, -1, 15, 0].numpy() + 100.0
            fold_pert = _rebuild_outer_with_y(fold, y_pert)

            inner_a = lg.build_inner_split_fold(fold, train_idx, val_idx)
            inner_b = lg.build_inner_split_fold(fold_pert, train_idx, val_idx)
            self.assertTrue(_edges_equal(lg.edges_for(inner_a, "two"), lg.edges_for(inner_b, "two")))
            if inner_a.screen_stats is not None:
                assert inner_b.screen_stats is not None
                self.assertEqual(inner_a.screen_stats.sha256, inner_b.screen_stats.sha256)
            e_rand_a = lg.edges_for_a3(inner_a, "rand", seed=5, draw=0)
            e_rand_b = lg.edges_for_a3(inner_b, "rand", seed=5, draw=0)
            self.assertTrue(_edges_equal(e_rand_a, e_rand_b))

            # Ridge alpha selected on inner training rows must be identical.
            ra = leak.fit_ridge_loocv(inner_a.f_train, inner_a.y_train - float(inner_a.y_train.mean()), inner_a.f_test)
            rb = leak.fit_ridge_loocv(inner_b.f_train, inner_b.y_train - float(inner_b.y_train.mean()), inner_b.f_test)
            self.assertEqual(ra.selected_alpha, rb.selected_alpha)

            e_inner = lg.edges_for(inner_a, "core")
            f_val = torch.tensor(inner_a.f_test, dtype=torch.float32)
            for an_tok in ("jnt", "frz", "rfz", "rjt"):
                spec = lgm.cell_spec_from_factors({**lgm.A3_V1_FACTORS, "AN": an_tok})
                m_a, h_a, s_a = lgm.build_cell(spec, inner_a, 5, cfg)
                m_b, h_b, s_b = lgm.build_cell(spec, inner_b, 5, cfg)
                self.assertTrue(torch.equal(s_a.mean, s_b.mean))
                self.assertTrue(torch.equal(s_a.scale, s_b.scale))
                for k in h_a.state_dict():
                    self.assertTrue(torch.equal(h_a.state_dict()[k], h_b.state_dict()[k]), f"{fold.generator}/{an_tok}")
                self.assertTrue(torch.equal(m_a.target_mean, m_b.target_mean))
                # Compare out-of-fold graph term g_i with a non-zero readout weight.
                with torch.no_grad():
                    m_a.decoder.out.weight.fill_(0.25)
                    m_b.decoder.out.weight.fill_(0.25)
                    m_a.eval()
                    m_b.eval()
                    out_a = m_a(inner_a.x_test, e_inner.edge_index, e_inner.edge_type, h_a(f_val))
                    out_b = m_b(inner_b.x_test, e_inner.edge_index, e_inner.edge_type, h_b(f_val))
                self.assertTrue(bool((out_a.g != 0).any()))
                self.assertTrue(torch.equal(out_a.g, out_b.g))
                self.assertTrue(torch.equal(out_a.pred, out_b.pred))

        # Explicit outer-degree-change fixture: rebuild outer graph & stats on scr_changed so outer degree truly differs.
        scr = lg.make_screened_fold(6, "moderate", n_train=syn.B, n_test=12)
        tr_out, va_out = list(range(22, syn.B)), list(range(22))
        outer_deg_base = int(lg.edges_for(scr, "merged20").edge_index.shape[1])
        self.assertGreater(outer_deg_base, 1)
        y_boost = scr.y_train.copy()
        y_boost[va_out] = 1e4 * np.arange(1, len(va_out) + 1, dtype=np.float64)
        scr_changed = _rebuild_outer_with_y(scr, y_boost)
        outer_deg_changed = int(lg.edges_for(scr_changed, "merged20").edge_index.shape[1])
        self.assertNotEqual(outer_deg_base, outer_deg_changed)
        assert scr.screen_stats is not None and scr_changed.screen_stats is not None
        self.assertNotEqual(scr.screen_stats.sha256, scr_changed.screen_stats.sha256)

        in_orig = lg.build_inner_split_fold(scr, tr_out, va_out)
        in_chgd = lg.build_inner_split_fold(scr_changed, tr_out, va_out)
        assert in_orig.screen_stats is not None and in_chgd.screen_stats is not None
        self.assertEqual(in_orig.screen_stats.sha256, in_chgd.screen_stats.sha256)
        self.assertTrue(_edges_equal(lg.edges_for(in_orig, "two"), lg.edges_for(in_chgd, "two")))
        self.assertTrue(_edges_equal(
            lg.edges_for_a3(in_orig, "rand", seed=5, draw=0),
            lg.edges_for_a3(in_chgd, "rand", seed=5, draw=0),
        ))

    def test_inner_lag_buffers(self) -> None:
        # Perturbing ONLY the omitted fifth's inputs must leave split k's ValueLagExtractor buffers & probe pred byte-identical.
        fold = lg.make_screened_fold(5, "strong", n_train=40, n_test=12)
        train_idx = list(range(8, 40))
        val_idx = list(range(8))
        x_pert = fold.x_train.clone()
        x_pert[val_idx] = x_pert[val_idx] * 25.0 + 100.0
        fold_pert = dataclasses.replace(fold, x_train=x_pert)

        in_a = lg.build_inner_split_fold(fold, train_idx, val_idx)
        in_b = lg.build_inner_split_fold(fold_pert, train_idx, val_idx)
        spec = lgm.cell_spec_from_factors({**lgm.A3_V1_FACTORS, "E": "dir", "R": "lin"})
        cfg = syn.FitConfig(epochs=2)
        m_a, h_a, _ = lgm.build_cell(spec, in_a, 5, cfg)
        m_b, h_b, _ = lgm.build_cell(spec, in_b, 5, cfg)
        assert isinstance(m_a.encoder, lgm.ValueLagExtractor) and isinstance(m_b.encoder, lgm.ValueLagExtractor)
        assert m_a.encoder.mean is not None and m_b.encoder.mean is not None
        assert m_a.encoder.scale is not None and m_b.encoder.scale is not None
        self.assertTrue(torch.equal(m_a.encoder.mean, m_b.encoder.mean))
        self.assertTrue(torch.equal(m_a.encoder.scale, m_b.encoder.scale))
        probe_x = fold.x_test[:4]
        probe_f = torch.tensor(fold.f_test[:4], dtype=torch.float32)
        edges = lg.edges_for(in_a, "core")
        # Non-zero readout ensures standardised lag features actually reach the probe prediction.
        with torch.no_grad():
            m_a.decoder.out.weight.fill_(0.25)
            m_b.decoder.out.weight.fill_(0.25)
        m_a.eval()
        m_b.eval()
        with torch.no_grad():
            out_a = m_a(probe_x, edges.edge_index, edges.edge_type, h_a(probe_f))
            out_b = m_b(probe_x, edges.edge_index, edges.edge_type, h_b(probe_f))
        self.assertTrue(bool((out_a.g != 0).any()))
        self.assertTrue(torch.equal(out_a.g, out_b.g))
        self.assertTrue(torch.equal(out_a.pred, out_b.pred))
        # Mutant check: reusing outer buffers fitted on fold_pert.x_train must change the prediction.
        m_outer, _, _ = lgm.build_cell(spec, fold_pert, 5, cfg)
        with torch.no_grad():
            m_outer.decoder.out.weight.fill_(0.25)
            m_outer.eval()
            out_outer = m_outer(probe_x, edges.edge_index, edges.edge_type, h_a(probe_f))
        self.assertFalse(torch.equal(out_a.pred, out_outer.pred))


class NonlinGeneratorTests(unittest.TestCase):
    def test_nonlin_generator(self) -> None:
        # 1. Exact planted formula on a fixed candidate array (catches dropping c4*c5 from y).
        cand = np.zeros((4, syn.N - 1), dtype=np.float64)
        cand[:, 0] = np.array([-2.0, 0.5, 1.5, -0.1])
        cand[:, 1] = np.array([1.0, -3.0, 2.0, 0.0])
        cand[:, 2] = np.array([0.0, 0.25, -1.0, 3.0])
        cand[:, 3] = np.array([2.0, -1.5, 0.5, -2.0])
        cand[:, 4] = np.array([3.0, 2.0, -4.0, -1.5])
        cand[:, 5] = np.array([-0.5, 4.0, 0.0, 1.25])
        a, a_s = 0.35, 0.80

        p_noise, o_noise = lg.nonlin_planted_and_oracle(cand, "noise", a=0.0, a_s=0.0)
        np.testing.assert_array_equal(p_noise, np.zeros(4))
        self.assertEqual(o_noise.shape, (4, 0))

        expected_h = np.column_stack([
            np.maximum(cand[:, 0], 0.0),
            np.maximum(cand[:, 1], 0.0),
            np.maximum(cand[:, 2], 0.0),
            cand[:, 3] * cand[:, 4],
        ])
        expected_mod = a * expected_h.sum(axis=1)
        p_mod, o_mod = lg.nonlin_planted_and_oracle(cand, "moderate", a=a, a_s=0.0)
        np.testing.assert_allclose(p_mod, expected_mod, atol=1e-15, rtol=0.0)
        np.testing.assert_array_equal(o_mod, expected_h)
        # Verify the product term actually contributes to p_mod (not silently dropped).
        self.assertFalse(np.allclose(p_mod, a * expected_h[:, :3].sum(axis=1)))

        expected_h6 = np.maximum(cand[:, 5], 0.0)
        p_str, o_str = lg.nonlin_planted_and_oracle(cand, "strong", a=a, a_s=a_s)
        np.testing.assert_allclose(p_str, expected_mod + a_s * expected_h6, atol=1e-15, rtol=0.0)
        np.testing.assert_array_equal(o_str, np.column_stack([expected_h, expected_h6]))

        # 1b. Drive _draw_nonlin_split with controlled candidates & innovations and verify the full generated y equation.
        n_fix = 4
        s_fix = np.linspace(-1.0, 2.0, n_fix * syn.T, dtype=np.float64).reshape(n_fix, syn.T)
        months_fix = np.array([0, 3, 6, 9], dtype=np.int64)
        ang_fix = 2.0 * np.pi * months_fix / 12.0
        eps_fix = np.array([0.5, -1.25, 0.75, -0.25], dtype=np.float64)

        class _FixedDrawRng:
            def __init__(self) -> None:
                self.ar_idx = 0

            def standard_normal(self, size: int | tuple[int, ...]) -> np.ndarray:
                if isinstance(size, tuple):
                    return np.zeros(size, dtype=np.float64)
                return eps_fix.copy()

            def integers(self, _low: int, _high: int, _size: int) -> np.ndarray:
                return months_fix.copy()

        def _fake_ar1(rng: object, _n: int, _steps: int, _rho: float) -> np.ndarray:
            idx = rng.ar_idx  # type: ignore[attr-defined]
            rng.ar_idx += 1  # type: ignore[attr-defined]
            if idx == 0:
                return s_fix.copy()
            col = np.zeros((n_fix, syn.T), dtype=np.float64)
            col[:, -1] = cand[:, idx - 1]
            return col

        base_y = (
            0.7 * s_fix[:, -1]
            + 0.5 * np.sin(ang_fix)
            + 0.3 * np.cos(ang_fix)
            + np.sqrt(syn.NOISE_VAR) * eps_fix
        )
        with mock.patch.object(syn, "_ar1", side_effect=_fake_ar1):
            _, _, y_n, o_n, _, _ = lg._draw_nonlin_split(_FixedDrawRng(), n_fix, "noise", (0.0, 0.0))  # type: ignore[arg-type]
            _, _, y_m, o_m, _, _ = lg._draw_nonlin_split(_FixedDrawRng(), n_fix, "moderate", (a, 0.0))  # type: ignore[arg-type]
            _, _, y_s, o_s, _, _ = lg._draw_nonlin_split(_FixedDrawRng(), n_fix, "strong", (a, a_s))  # type: ignore[arg-type]
        np.testing.assert_allclose(y_n, base_y, atol=1e-13, rtol=0.0)
        np.testing.assert_allclose(y_m, base_y + expected_mod, atol=1e-13, rtol=0.0)
        np.testing.assert_allclose(y_s, base_y + expected_mod + a_s * expected_h6, atol=1e-13, rtol=0.0)
        # Dropping a * c4 * c5 from generated y would break the exact check above.
        self.assertFalse(np.allclose(y_m, base_y + a * expected_h[:, :3].sum(axis=1)))
        np.testing.assert_array_equal(o_n, np.empty((n_fix, 0)))
        np.testing.assert_array_equal(o_m, expected_h)
        np.testing.assert_array_equal(o_s, np.column_stack([expected_h, expected_h6]))

        # 2. Fixed seed reproduces fold bytes; noise has zero planted term; oracle matches planted terms.
        f1 = lg.make_nonlin_fold(5, "strong", amplitudes=(a, a_s), n_train=24, n_test=16)
        f2 = lg.make_nonlin_fold(5, "strong", amplitudes=(a, a_s), n_train=24, n_test=16)
        self.assertEqual(f1.generator, "nonlin")
        self.assertEqual(f1.fold_sha256, f2.fold_sha256)
        assert f1.screen_stats is not None and f2.screen_stats is not None
        self.assertEqual(f1.screen_stats.sha256, f2.screen_stats.sha256)

        f_noise = lg.make_nonlin_fold(5, "noise", n_train=24, n_test=16)
        np.testing.assert_array_equal(f_noise.planted_test, np.zeros(16))
        self.assertEqual(f_noise.oracle_train.shape, (24, 0))
        self.assertEqual(f_noise.oracle_test.shape, (16, 0))

        # Recompute oracle columns and planted_test directly from x_test channel 0 at the last lag.
        cand_te = f1.x_test[:, -1, 1:, 0].numpy().astype(np.float64)
        ref_planted, ref_oracle = lg.nonlin_planted_and_oracle(cand_te, "strong", a=a, a_s=a_s)
        np.testing.assert_allclose(f1.oracle_test, ref_oracle, atol=1e-6, rtol=1e-6)
        np.testing.assert_allclose(f1.planted_test, ref_planted, atol=1e-6, rtol=1e-6)

        # 3. Held-out digest identical across B = 109, 218, 436.
        ho_109 = lg.heldout_sha256(lg.make_nonlin_fold(5, "moderate", amplitudes=(a, 0.0), n_train=109, n_test=16))
        ho_218 = lg.heldout_sha256(lg.make_nonlin_fold(5, "moderate", amplitudes=(a, 0.0), n_train=218, n_test=16))
        ho_436 = lg.heldout_sha256(lg.make_nonlin_fold(5, "moderate", amplitudes=(a, 0.0), n_train=436, n_test=16))
        self.assertEqual(ho_109, ho_218)
        self.assertEqual(ho_109, ho_436)

        # 4. Shares no RNG stream with screened at the same seed.
        scr = lg.make_screened_fold(5, "strong", n_train=24, n_test=16)
        self.assertFalse(torch.equal(f1.x_train, scr.x_train))
        self.assertFalse(torch.equal(f1.x_test, scr.x_test))
        self.assertNotEqual(lg.heldout_sha256(f1), lg.heldout_sha256(scr))

        # 5. G=true gives planted parents (1..5 moderate, 1..6 strong, empty noise) and A3 graph controls work.
        f_mod = lg.make_nonlin_fold(5, "moderate", amplitudes=(a, 0.0), n_train=24, n_test=16)
        self.assertEqual(_edge_pairs(lg.edges_for_a3(f_mod, "true")), [(i, 0) for i in range(1, 6)])
        self.assertEqual(_edge_pairs(lg.edges_for_a3(f1, "true")), [(i, 0) for i in range(1, 7)])
        self.assertEqual(_edge_pairs(lg.edges_for_a3(f_noise, "true")), [])
        self.assertEqual(int(lg.edges_for_a3(f1, "k2").edge_index.shape[1]), 2)
        self.assertEqual(int(lg.edges_for_a3(f1, "rk3", seed=5, draw=0).edge_index.shape[1]), 3)

    def test_nonlin_calibration_and_screen_record(self) -> None:
        self.assertEqual(lg.NONLIN_AMP_GRID[0], 0.05)
        self.assertEqual(lg.NONLIN_AMP_GRID[-1], 2.0)
        self.assertEqual(len(lg.NONLIN_AMP_GRID), 40)
        self.assertEqual(lg.NONLIN_AMPLITUDES, (0.45, 1.90))

        # Calibrating on DEV_SEEDS with the extended grid returns exactly the frozen NONLIN_AMPLITUDES.
        cal = lg.calibrate_nonlin_amplitudes(lg.DEV_SEEDS)
        self.assertTrue(cal.qualified)
        self.assertEqual((cal.a, cal.a_s), lg.NONLIN_AMPLITUDES)
        assert cal.a is not None and cal.a_s is not None
        assert cal.nonlin_moderate_gain is not None and cal.nonlin_strong_gain is not None
        self.assertGreaterEqual(cal.nonlin_moderate_gain, cal.screened_moderate_gain)
        self.assertGreaterEqual(
            cal.nonlin_strong_gain - cal.nonlin_moderate_gain,
            cal.screened_strong_gain - cal.screened_moderate_gain,
        )
        # Minimality: stepping one grid point lower fails the threshold.
        idx_a = lg.NONLIN_AMP_GRID.index(cal.a)
        prev_a = lg.NONLIN_AMP_GRID[idx_a - 1]
        prev_gain = float(np.median([
            lg.ols_start_mse(f) - lg.oracle_mse(f)
            for f in (lg.make_nonlin_fold(s, "moderate", amplitudes=(prev_a, 0.0)) for s in lg.DEV_SEEDS)
        ]))
        self.assertLess(prev_gain, cal.screened_moderate_gain)
        idx_as = lg.NONLIN_AMP_GRID.index(cal.a_s)
        prev_as = lg.NONLIN_AMP_GRID[idx_as - 1]
        prev_str_gain = float(np.median([
            lg.ols_start_mse(f) - lg.oracle_mse(f)
            for f in (lg.make_nonlin_fold(s, "strong", amplitudes=(cal.a, prev_as)) for s in lg.DEV_SEEDS)
        ]))
        self.assertLess(
            prev_str_gain - cal.nonlin_moderate_gain,
            cal.screened_strong_gain - cal.screened_moderate_gain,
        )

        # make_nonlin_fold uses NONLIN_AMPLITUDES by default.
        f_def = lg.make_nonlin_fold(5, "strong", n_train=24, n_test=16)
        f_exp = lg.make_nonlin_fold(5, "strong", amplitudes=lg.NONLIN_AMPLITUDES, n_train=24, n_test=16)
        self.assertEqual(f_def.fold_sha256, f_exp.fold_sha256)

        rec = lg.run_nonlin_screen_record(seeds=lg.DEV_SEEDS)
        self.assertEqual(rec["n_seeds"], 2)
        self.assertEqual((rec["a"], rec["a_s"]), lg.NONLIN_AMPLITUDES)
        self.assertEqual(set(rec["regimes"]), {"noise", "moderate", "strong"})
        self.assertEqual(set(rec["regimes"]["moderate"]["parents"]), set(range(1, 6)))
        self.assertEqual(set(rec["regimes"]["strong"]["parents"]), set(range(1, 7)))


if __name__ == "__main__":
    unittest.main()

