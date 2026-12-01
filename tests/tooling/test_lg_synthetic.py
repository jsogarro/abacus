"""Tests for light-graph synthetic fold generators, tiering and screen checks (T5, T6)."""
from __future__ import annotations

import dataclasses
import hashlib
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

import numpy as np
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
    if a.edge_sign is not None and not torch.equal(a.edge_sign, b.edge_sign):
        return False
    return True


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
        self.assertEqual(lg.PARITY_SEEDS, tuple(range(0, 5)))
        self.assertEqual(lg.DEV_SEEDS, (5, 6))
        self.assertEqual(lg.CONFIRM_SEEDS, tuple(range(11, 21)))
        self.assertEqual(lg.REPLICATION_SEEDS, tuple(range(21, 31)))
        self.assertEqual(lg.SCREEN_CHECK_SEEDS, tuple(range(1000, 1200)))
        self.assertTrue(sets["confirm"].isdisjoint(set(range(0, 5))))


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


if __name__ == "__main__":
    unittest.main()
