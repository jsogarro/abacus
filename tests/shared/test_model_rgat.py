"""Task 4.2.4: relation-specific graph attention (WIRGAT, D-050 to D-052)."""
import unittest

import torch

from abacus_core.model.edges import RELATION_MACRO_TO_CORPORATE, RELATION_MACRO_TO_MACRO
from abacus_core.model.rgat import NUM_RELATIONS, RelationalGraphAttention


def graph(pairs, relation=RELATION_MACRO_TO_MACRO):
    edge_index = torch.tensor(pairs, dtype=torch.int64).reshape(-1, 2).T.contiguous()
    edge_type = torch.full((edge_index.shape[1],), relation, dtype=torch.int64)
    return edge_index, edge_type


class LayerTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.layer = RelationalGraphAttention(5, 7)
        self.x = torch.randn(2, 4, 6, 5)                     # [B, T, N, F]

    def test_shapes(self):
        ei, et = graph([(0, 3), (1, 3), (2, 4)])
        out, attention = self.layer(self.x, ei, et)
        self.assertEqual(tuple(out.shape), (2, 4, 6, 7))
        self.assertEqual(tuple(attention.shape), (2, 4, 3))
        self.assertEqual(NUM_RELATIONS, 3)

    def test_attention_sums_to_one_per_target_and_relation(self):
        ei, et = graph([(0, 3), (1, 3), (2, 3), (0, 4)])
        _, attention = self.layer(self.x, ei, et)
        torch.testing.assert_close(attention[..., :3].sum(-1), torch.ones(2, 4))
        torch.testing.assert_close(attention[..., 3], torch.ones(2, 4))

    def test_isolated_and_fully_masked_targets_are_root_only(self):
        ei, et = graph([(0, 3), (1, 3)])
        present = torch.ones(2, 6, dtype=torch.bool)
        present[:, [0, 1]] = False                           # every source of node 3 absent
        out, attention = self.layer(self.x, ei, et, present)
        root = self.layer.root(self.x)
        self.assertFalse(bool(torch.isnan(out).any()))
        torch.testing.assert_close(out[:, :, 3], root[:, :, 3])    # all sources masked
        torch.testing.assert_close(out[:, :, 5], root[:, :, 5])    # no in-edges at all
        self.assertTrue(bool((attention == 0).all()))

    def test_empty_graph(self):
        ei = torch.zeros(2, 0, dtype=torch.int64)
        et = torch.zeros(0, dtype=torch.int64)
        out, attention = self.layer(self.x, ei, et)
        torch.testing.assert_close(out, self.layer.root(self.x))
        self.assertEqual(tuple(attention.shape), (2, 4, 0))

    def test_masked_source_sends_nothing(self):
        ei, et = graph([(0, 3), (1, 3)])
        present = torch.ones(2, 6, dtype=torch.bool)
        present[1, 1] = False                                # absent in batch item 1 only
        base, _ = self.layer(self.x, ei, et, present)
        moved = self.x.clone()
        moved[:, :, 1] += 100.0
        out, _ = self.layer(moved, ei, et, present)
        torch.testing.assert_close(out[1, :, 3], base[1, :, 3])
        self.assertFalse(torch.allclose(out[0, :, 3], base[0, :, 3]))   # still present in item 0

    def test_relations_have_their_own_parameters(self):
        ei, et = graph([(0, 3)], RELATION_MACRO_TO_MACRO)
        base, _ = self.layer(self.x, ei, et)
        with torch.no_grad():
            self.layer.weight[RELATION_MACRO_TO_CORPORATE].add_(1.0)
            self.layer.attn_src[RELATION_MACRO_TO_CORPORATE].add_(1.0)
        out, _ = self.layer(self.x, ei, et)
        torch.testing.assert_close(out, base)              # relation 1 untouched by relation-0 edges
        ei1, et1 = graph([(0, 3)], RELATION_MACRO_TO_CORPORATE)
        out1, _ = self.layer(self.x, ei1, et1)
        self.assertFalse(torch.allclose(out1[:, :, 3], base[:, :, 3]))

    def test_permutation_equivariance(self):
        ei, et = graph([(0, 3), (1, 3), (2, 4), (5, 0)])
        perm = torch.tensor([4, 2, 0, 5, 1, 3])            # new position i holds old node perm[i]
        inverse = torch.argsort(perm)
        out, attention = self.layer(self.x, ei, et)
        out_p, attention_p = self.layer(self.x[:, :, perm], inverse[ei], et)
        torch.testing.assert_close(out_p, out[:, :, perm])
        torch.testing.assert_close(attention_p, attention)

    def test_bad_graph_is_refused(self):
        for ei, et in (
            graph([(0, 3)], relation=3),
            graph([(0, 6)]),
            graph([(-1, 3)]),
            (torch.zeros(3, 1, dtype=torch.int64), torch.zeros(1, dtype=torch.int64)),
            (torch.zeros(2, 2, dtype=torch.int64), torch.zeros(1, dtype=torch.int64)),
        ):
            with self.subTest(ei=ei, et=et), self.assertRaises(ValueError):
                self.layer(self.x, ei, et)

    def test_bad_node_present_is_refused(self):
        ei, et = graph([(0, 3)])
        with self.assertRaises(ValueError):
            self.layer(self.x, ei, et, torch.ones(2, 5, dtype=torch.bool))


if __name__ == "__main__":
    unittest.main()
