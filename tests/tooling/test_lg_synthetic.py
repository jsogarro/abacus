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

from abacus_core.model.loss import fit_target_scale  # noqa: E402
import d066_synthetic as syn  # noqa: E402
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
            y_test=other.y_test,
            oracle_test=other.oracle_test,
            planted_test=other.planted_test,
        )
        h1, h2 = syn.build_head(gf), syn.build_head(swapped)
        self.assertTrue(torch.equal(h1.linear.weight, h2.linear.weight))
        self.assertTrue(torch.equal(h1.linear.bias, h2.linear.bias))

        y1 = torch.tensor(gf.y_train, dtype=torch.float32)
        y2 = torch.tensor(swapped.y_train, dtype=torch.float32)
        s1 = fit_target_scale(y1, list(range(len(y1))))
        s2 = fit_target_scale(y2, list(range(len(y2))))
        self.assertTrue(torch.equal(s1.mean, s2.mean))
        self.assertTrue(torch.equal(s1.scale, s2.scale))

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


class ScreenedFoldTests(unittest.TestCase):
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


if __name__ == "__main__":
    unittest.main()

