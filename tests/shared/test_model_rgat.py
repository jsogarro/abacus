"""Task 4.2.4: relation-specific graph attention (WIRGAT, D-050 to D-052)."""
import unittest

import torch

from abacus_core.model.edges import RELATION_MACRO_TO_CORPORATE, RELATION_MACRO_TO_MACRO
from abacus_core.model.invariants import assert_no_future_dependence
from abacus_core.model.rgat import (
    NUM_RELATIONS, RGAT_LAYERS, RelationalGraphAttention, RGATStack, _group_softmax,
    node_present_by_step,
)
from abacus_core.model.tcn import CausalTCN
from abacus_core.model.tensors import OBSERVED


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

    def test_attention_is_normalised_within_each_relation(self):
        # WIRGAT, not ARGAT (D-051): edges of two relations into one target form two groups.
        ei0, et0 = graph([(0, 3), (1, 3)], RELATION_MACRO_TO_MACRO)
        ei1, et1 = graph([(2, 3), (4, 3), (5, 3)], RELATION_MACRO_TO_CORPORATE)
        _, attention = self.layer(self.x, torch.cat([ei0, ei1], 1), torch.cat([et0, et1]))
        torch.testing.assert_close(attention[..., :2].sum(-1), torch.ones(2, 4))
        torch.testing.assert_close(attention[..., 2:].sum(-1), torch.ones(2, 4))

    def test_gradients_are_finite_when_every_source_is_absent(self):
        ei, et = graph([(0, 3), (1, 3)])
        present = torch.ones(2, 4, 6, dtype=torch.bool)
        present[..., [0, 1]] = False
        x = self.x.clone().requires_grad_(True)
        out, attention = self.layer(x, ei, et, present)
        (out.sum() + attention.sum()).backward()
        self.assertTrue(bool(torch.isfinite(x.grad).all()))
        for name, parameter in self.layer.named_parameters():
            with self.subTest(parameter=name):
                self.assertTrue(bool(torch.isfinite(parameter.grad).all()))

    def test_softmax_buffers_follow_the_input_device(self):
        # CI has no GPU; the meta device stands in for "not the CPU" (a CUDA input on CPU buffers raises).
        score = torch.zeros(3, 4, device="meta")
        group = torch.tensor([0, 0, 1, 1], device="meta")
        self.assertEqual(_group_softmax(score, group, 2).device.type, "meta")

    def test_isolated_and_fully_masked_targets_are_root_only(self):
        ei, et = graph([(0, 3), (1, 3)])
        present = torch.ones(2, 4, 6, dtype=torch.bool)
        present[..., [0, 1]] = False                         # every source of node 3 absent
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
        present = torch.ones(2, 4, 6, dtype=torch.bool)
        present[1, :, 1] = False                             # absent in batch item 1 only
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
            self.layer(self.x, ei, et, torch.ones(2, 4, 5, dtype=torch.bool))
        with self.assertRaises(ValueError):                  # the old window-wide [B, N] form
            self.layer(self.x, ei, et, torch.ones(2, 6, dtype=torch.bool))

    def test_a_positive_infinite_score_takes_the_whole_group(self):
        weight = _group_softmax(torch.tensor([[float("inf"), 0.0, float("-inf")]]), torch.tensor([0, 0, 0]), 1)
        torch.testing.assert_close(weight, torch.tensor([[1.0, 0.0, 0.0]]))

    def test_half_precision_gradients_are_finite_when_a_group_is_empty(self):
        score = torch.tensor([[float("-inf"), float("-inf"), 0.5]], dtype=torch.float16, requires_grad=True)
        _group_softmax(score, torch.tensor([0, 0, 1]), 2).sum().backward()
        self.assertTrue(bool(torch.isfinite(score.grad).all()))

    def test_wrong_dtypes_are_refused_with_a_clear_error(self):
        ei, et = graph([(0, 3), (1, 3)])
        present = torch.ones(2, 4, 6, dtype=torch.bool)
        for args in (
            (ei.float(), et, None),                        # float node indices
            (ei, et.float(), None),                        # float relation ids
            (ei, et, present.to(torch.uint8)),             # 0/1 mask that is not bool
            (ei, et, present.float()),
        ):
            with self.subTest(dtypes=[None if a is None else a.dtype for a in args]):
                with self.assertRaises(ValueError):
                    self.layer(self.x, *args)

    def test_matches_a_per_edge_reference(self):
        # The layer written out edge by edge, as WIRGAT states it, with the root term added.
        torch.manual_seed(3)
        layer = RelationalGraphAttention(5, 7)
        ei0, et0 = graph([(0, 3), (1, 3), (2, 4), (3, 4)], RELATION_MACRO_TO_MACRO)
        ei1, et1 = graph([(5, 3), (0, 4)], RELATION_MACRO_TO_CORPORATE)
        ei, et = torch.cat([ei0, ei1], 1), torch.cat([et0, et1])
        present = torch.ones(2, 4, 6, dtype=torch.bool)
        present[0, :2, 1] = False
        out, attention = layer(self.x, ei, et, present)
        with torch.no_grad():
            expected = layer.root(self.x).clone()
            expected_attention = torch.zeros_like(attention)
            for b in range(2):
                for t in range(4):
                    for target in range(6):
                        for r in range(NUM_RELATIONS):
                            edges = [e for e in range(ei.shape[1])
                                     if int(ei[1, e]) == target and int(et[e]) == r
                                     and present[b, t, ei[0, e]] and present[b, t, target]]
                            if not edges:
                                continue
                            w = layer.weight[r]
                            h_target = self.x[b, t, target] @ w
                            scores = torch.stack([
                                torch.nn.functional.leaky_relu(
                                    (self.x[b, t, ei[0, e]] @ w) @ layer.attn_src[r] + h_target @ layer.attn_dst[r], 0.2)
                                for e in edges])
                            alpha = torch.softmax(scores, 0)
                            for a, e in zip(alpha, edges):
                                expected[b, t, target] += a * (self.x[b, t, ei[0, e]] @ w)
                                expected_attention[b, t, e] = a
        torch.testing.assert_close(out, expected)
        torch.testing.assert_close(attention, expected_attention)

    def test_absent_target_receives_nothing(self):
        # D-038 drops every edge touching an absent node, the target side included.
        ei, et = graph([(0, 3), (1, 3)])
        present = torch.ones(2, 4, 6, dtype=torch.bool)
        present[0, :, 3] = False
        out, attention = self.layer(self.x, ei, et, present)
        torch.testing.assert_close(out[0, :, 3], self.layer.root(self.x)[0, :, 3])
        self.assertTrue(bool((attention[0] == 0).all()))
        self.assertTrue(bool((attention[1] > 0).all()))

    def test_mask_applies_step_by_step(self):
        ei, et = graph([(0, 3), (1, 3)])
        present = torch.ones(2, 4, 6, dtype=torch.bool)
        present[:, :2, 1] = False                            # node 1 first observed at step 2
        _, attention = self.layer(self.x, ei, et, present)
        self.assertTrue(bool((attention[:, :2, 1] == 0).all()))
        self.assertTrue(bool((attention[:, 2:, 1] > 0).all()))

    def test_presence_by_step_is_cumulative_and_matches_the_window_rule_at_the_origin(self):
        observed = torch.tensor([[[0, 0], [1, 0], [0, 0]]], dtype=torch.float32)   # [B=1, T=3, N=2]
        present = node_present_by_step(observed)
        self.assertEqual(present.tolist(), [[[False, False], [True, False], [True, False]]])
        self.assertEqual(present[:, -1].tolist(), observed.bool().any(dim=1).tolist())

    def test_each_relation_is_initialised_as_its_own_matrix(self):
        # Xavier on the 3-D tensor folds the relation axis into the fans and shrinks every W_r.
        layer = RelationalGraphAttention(16, 16)
        bound = (6 / (16 + 16)) ** 0.5
        for r in range(NUM_RELATIONS):
            with self.subTest(relation=r):
                peak = float(layer.weight.detach()[r].abs().max())
                self.assertGreater(peak, 0.9 * bound)
                self.assertLessEqual(peak, bound)

    def test_receiver_term_changes_attention(self):
        ei, et = graph([(0, 3), (1, 3)])
        _, base = self.layer(self.x, ei, et)
        with torch.no_grad():
            self.layer.attn_dst.zero_()
        _, flat = self.layer(self.x, ei, et)
        self.assertFalse(torch.allclose(base, flat))

    def test_attention_vectors_belong_to_their_relation(self):
        ei0, et0 = graph([(0, 3), (1, 3)], RELATION_MACRO_TO_MACRO)
        ei1, et1 = graph([(0, 3), (1, 3)], RELATION_MACRO_TO_CORPORATE)
        _, base0 = self.layer(self.x, ei0, et0)
        _, base1 = self.layer(self.x, ei1, et1)
        with torch.no_grad():
            self.layer.attn_src[RELATION_MACRO_TO_CORPORATE].mul_(-5.0)
        _, out0 = self.layer(self.x, ei0, et0)
        _, out1 = self.layer(self.x, ei1, et1)
        torch.testing.assert_close(out0, base0)           # relation 0 does not read relation 1's vector
        self.assertFalse(torch.allclose(out1, base1))     # relation 1 does

    def test_dropout_is_active_in_training_and_off_in_evaluation(self):
        ei, et = graph([(0, 3), (1, 3), (2, 3)])
        layer = RelationalGraphAttention(5, 7, dropout=0.5)
        layer.eval()
        first, _ = layer(self.x, ei, et)
        second, _ = layer(self.x, ei, et)
        torch.testing.assert_close(first, second)
        layer.train()
        torch.manual_seed(1)
        trained, _ = layer(self.x, ei, et)
        self.assertFalse(torch.allclose(trained[:, :, 3], first[:, :, 3]))

    def test_returned_attention_is_before_dropout(self):
        # Task 6a.2.5 persists this tensor; it must be the softmax, not the dropped-out copy.
        ei, et = graph([(0, 3), (1, 3), (2, 3)])
        layer = RelationalGraphAttention(5, 7, dropout=0.5).train()
        torch.manual_seed(1)
        _, attention = layer(self.x, ei, et)
        torch.testing.assert_close(attention.sum(-1), torch.ones(2, 4))


class _Composed(torch.nn.Module):
    """TCN then R-GAT on a fixed graph, so the Invariant 2 check sees one module.

    The presence mask is derived from ``x`` inside the module, so perturbing the
    future also perturbs the mask, as it would in training.
    """

    def __init__(self, edge_index, edge_type):
        super().__init__()
        self.tcn = CausalTCN(in_features=5, horizon=6)
        self.rgat = RGATStack(hidden=16, dropout=0.1)
        self.register_buffer("edge_index", edge_index)
        self.register_buffer("edge_type", edge_type)

    def forward(self, x):
        present = node_present_by_step(x[..., OBSERVED])
        return self.rgat(self.tcn(x), self.edge_index, self.edge_type, present).h


class StackTests(unittest.TestCase):
    def test_two_layers_shapes_and_attention_exposed(self):
        torch.manual_seed(0)
        stack = RGATStack(hidden=16)
        ei, et = graph([(0, 3), (1, 3), (3, 0)])
        out = stack(torch.randn(2, 4, 6, 16), ei, et)
        self.assertEqual(RGAT_LAYERS, 2)
        self.assertEqual(len(stack.layers), 2)
        self.assertEqual(tuple(out.h.shape), (2, 4, 6, 16))
        self.assertEqual([tuple(a.shape) for a in out.attention], [(2, 4, 3), (2, 4, 3)])

    def test_stack_has_no_future_dependence(self):
        torch.manual_seed(0)
        ei, et = graph([(1, 0), (2, 0), (3, 1), (0, 2)])
        x = torch.randn(2, 31, 4, 5)
        x[..., OBSERVED] = 1.0
        x[:, :20, 1, OBSERVED] = 0.0                       # node 1 first observed at step 20
        x[:, :, 3, OBSERVED] = 0.0                         # node 3 never observed in the window
        assert_no_future_dependence(_Composed(ei, et), x)

    def test_every_layer_embedding_is_exposed(self):
        # PR-10.6: node embeddings are retrievable, h1 (after the ELU) as well as h2.
        torch.manual_seed(0)
        stack = RGATStack(hidden=8).eval()
        ei, et = graph([(0, 1), (2, 1)])
        x = torch.randn(2, 3, 4, 8)
        out = stack(x, ei, et)
        self.assertEqual(len(out.embeddings), RGAT_LAYERS)
        first, _ = stack.layers[0](x, ei, et)
        torch.testing.assert_close(out.embeddings[0], torch.nn.functional.elu(first))
        self.assertIs(out.embeddings[-1], out.h)

    def test_stack_drops_out_each_layer_input(self):
        torch.manual_seed(0)
        stack = RGATStack(hidden=8, dropout=0.5)
        for layer in stack.layers:
            layer.dropout.p = 0.0                          # leave only the stack's input dropout
        ei, et = graph([(0, 1), (2, 1)])
        x = torch.randn(2, 3, 4, 8)
        evaluated = stack.eval()(x, ei, et).h
        trained = stack.train()(x, ei, et).h
        self.assertFalse(torch.allclose(trained, evaluated))

    def test_elu_sits_between_the_layers_and_not_after_the_last(self):
        torch.manual_seed(0)
        stack = RGATStack(hidden=8)
        ei, et = graph([(0, 1), (2, 1)])
        x = torch.randn(2, 3, 4, 8)
        seen = []
        stack.layers[1].register_forward_pre_hook(lambda _m, args: seen.append(args[0]))
        out = stack(x, ei, et)
        first, _ = stack.layers[0](x, ei, et)
        torch.testing.assert_close(seen[0], torch.nn.functional.elu(first))
        last, _ = stack.layers[1](seen[0], ei, et)
        torch.testing.assert_close(out.h, last)            # nothing applied after layer 2

    def test_unused_relations_get_no_gradient(self):
        torch.manual_seed(0)
        stack = RGATStack(hidden=8)
        ei, et = graph([(0, 1), (2, 1)])
        stack(torch.randn(2, 3, 4, 8), ei, et).h.sum().backward()
        for layer in stack.layers:
            self.assertGreater(float(layer.weight.grad[RELATION_MACRO_TO_MACRO].abs().sum()), 0.0)
            self.assertEqual(float(layer.weight.grad[1:].abs().sum()), 0.0)

    def test_macro_to_macro_pathway_learns_the_true_edge(self):
        """Acceptance (only macro to macro is testable at V1): the target copies source 0, not source 1."""
        torch.manual_seed(0)
        stack = RGATStack(hidden=8)
        readout = torch.nn.Linear(8, 1)
        ei, et = graph([(0, 3), (1, 3)])
        optimiser = torch.optim.Adam([*stack.parameters(), *readout.parameters()], lr=0.02)

        def sample(n):
            # Attention is content-based, so iid nodes are indistinguishable: feature 7 marks
            # node 0, standing in for the node-specific signal a real encoder output carries.
            x = torch.randn(n, 1, 4, 8)
            x[..., 7] = 0.0
            x[:, :, 0, 7] = 1.0
            return x

        for _ in range(400):
            x = sample(64)
            y = x[:, 0, 0, 0]                                      # node 3's label is node 0's feature 0
            optimiser.zero_grad()
            loss = torch.nn.functional.mse_loss(readout(stack(x, ei, et).h[:, 0, 3]).squeeze(-1), y)
            loss.backward()
            optimiser.step()
        self.assertLess(loss.item(), 0.05)
        attention = stack(sample(256), ei, et).attention
        # The signal may route through either layer; whichever carries it must suppress edge 1 to 3.
        self.assertGreater(max(a[..., 0].mean().item() for a in attention), 0.8)

    def test_layers_defaults_to_two_and_rejects_below_one(self):
        self.assertEqual(len(RGATStack(hidden=8).layers), RGAT_LAYERS)
        self.assertEqual(len(RGATStack(hidden=8, layers=1).layers), 1)
        for bad in (0, -1, 1.0, True):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                RGATStack(hidden=8, layers=bad)


if __name__ == "__main__":
    unittest.main()
