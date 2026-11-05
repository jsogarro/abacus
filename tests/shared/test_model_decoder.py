"""Tasks 4.2.5 and 4.2.6: MLP decoder g and the composed ST-GNN outputs (A-2, PR-10.6, D-061)."""
import math
import unittest
from unittest import mock

import torch

from abacus_core.model.decoder import MLPDecoder, ModelOutput, STGNN
from abacus_core.model.loss import TargetScale
from abacus_core.model.rgat import RGAT_LAYERS, RGATStack
from abacus_core.model.tcn import CausalTCN
from abacus_core.model.tensors import OBSERVED

H, N, T, B, F = 4, 5, 8, 3, 6
NO_EDGES = (torch.zeros(2, 0, dtype=torch.int64), torch.zeros(0, dtype=torch.int64))


def graph(pairs):
    edge_index = torch.tensor(pairs, dtype=torch.int64).reshape(-1, 2).T.contiguous()
    return edge_index, torch.zeros(edge_index.shape[1], dtype=torch.int64)


def model(target_nodes=(0, 2, 4), *, zero_graph=False, mean=None, scale=None, dropout=0.0):
    torch.manual_seed(0)
    k = len(target_nodes)
    s = TargetScale(mean if mean is not None else torch.zeros(k), scale if scale is not None else torch.ones(k))
    return STGNN(CausalTCN(F, horizon=1, hidden=H), RGATStack(H, dropout=dropout),
                 MLPDecoder(H, dropout=dropout), target_nodes, s, zero_graph=zero_graph)


def inputs():
    torch.manual_seed(1)
    x = torch.randn(B, T, N, F)
    x[..., OBSERVED] = 1.0
    return x


def randomise_output_layer(m):
    with torch.no_grad():                         # the zero init makes g = 0; tests of g's wiring need it live
        m.decoder.out.weight.normal_()
        m.decoder.out.bias.normal_()


class HalfSum(torch.nn.Module):
    """Stands in for g: sums one half of the decoder input, h0 (first) or h2 (second)."""

    def __init__(self, second):
        super().__init__()
        self.second = second

    def forward(self, z):
        return z[..., H:].sum(-1) if self.second else z[..., :H].sum(-1)


class DecoderTests(unittest.TestCase):
    def test_shape(self):
        self.assertEqual(MLPDecoder(H)(torch.randn(B, N, 2 * H)).shape, (B, N))

    def test_zero_initialised_output(self):
        torch.testing.assert_close(MLPDecoder(H)(torch.randn(B, N, 2 * H)), torch.zeros(B, N))

    def test_rejects_wrong_width(self):
        with self.assertRaises(ValueError):
            MLPDecoder(H)(torch.randn(B, N, H))


class STGNNTests(unittest.TestCase):
    def test_outputs_retrievable(self):
        out = model()(inputs(), *graph([(1, 0), (2, 0), (3, 1)]))
        self.assertIsInstance(out, ModelOutput)
        self.assertEqual(out.pred.shape, (B, 3))
        self.assertEqual(out.g.shape, (B, N))
        self.assertEqual(out.h0.shape, (B, T, N, H))
        self.assertEqual(len(out.attention), RGAT_LAYERS)
        self.assertEqual(out.attention[0].shape, (B, T, 3))
        self.assertEqual(len(out.embeddings), RGAT_LAYERS)
        self.assertEqual(out.embeddings[-1].shape, (B, T, N, H))

    def test_centred_linear_head_reproduces_ols_at_init(self):     # D-061 contract, A-2 nesting
        torch.manual_seed(2)
        y = torch.randn(B) + 2.5
        ar_terms, components = torch.randn(B, 1), torch.randn(B, 1) + 2.0     # uncentred, like Route A's
        design = torch.cat([ar_terms, components, torch.ones(B, 1)], dim=1)    # joint, with intercept
        mu = y.mean()
        joint = torch.linalg.lstsq(design, (y - mu)[:, None]).solution.squeeze(-1)    # fitted on y − μ
        uncentred = torch.linalg.lstsq(design, y[:, None]).solution.squeeze(-1)
        ar_head = design[:, [0, 2]] @ joint[[0, 2]]                          # AR head owns the intercept
        decomposition_head = design[:, [1]] @ joint[[1]]
        m = model(mean=torch.stack([mu, torch.tensor(0.0), torch.tensor(0.0)]))
        out = m(inputs(), *graph([(1, 0)]), linear_terms=ar_head + decomposition_head)
        torch.testing.assert_close(out.pred[:, 0], design @ uncentred)  # the plain joint OLS fit: mean once

    def test_rescales_to_raw_units(self):
        m = model(mean=torch.tensor([1.0, 2.0, 3.0]), scale=torch.tensor([10.0, 20.0, 30.0]))
        randomise_output_layer(m)
        out = m(inputs(), *graph([(1, 0)]))
        g = out.g[:, torch.tensor([0, 2, 4])]
        torch.testing.assert_close(out.pred, torch.tensor([1.0, 2.0, 3.0]) + torch.tensor([10.0, 20.0, 30.0]) * g)

    def test_permuted_target_nodes(self):
        a, b = model((0, 2, 4)), model((4, 0, 2))
        randomise_output_layer(a)
        weights = {k: v for k, v in a.state_dict().items() if not k.startswith("target_")}
        b.load_state_dict(weights, strict=False)        # keep b's own target_index buffer
        x, ei = inputs(), graph([(1, 0), (3, 4)])
        torch.testing.assert_close(b(x, *ei).pred, a(x, *ei).pred[:, [2, 0, 1]])

    def test_zero_graph_ignores_edges(self):
        m = model(zero_graph=True)
        randomise_output_layer(m)
        x = inputs()
        with_edges = m(x, *graph([(1, 0), (2, 0), (3, 4)])).pred
        torch.testing.assert_close(with_edges, m(x, *NO_EDGES).pred, rtol=0, atol=0)

    def test_zero_graph_returns_no_graph_outputs(self):          # untrained R-GAT must not feed RQ3
        out = model(zero_graph=True)(inputs(), *graph([(1, 0)]))
        self.assertEqual((out.attention, out.embeddings), ((), ()))

    def test_graph_changes_output_when_not_zeroed(self):
        m = model()
        randomise_output_layer(m)
        x = inputs()
        self.assertFalse(torch.equal(m(x, *graph([(1, 0), (2, 0)])).pred, m(x, *NO_EDGES).pred))

    def test_gradient_reaches_encoder(self):
        m = model()
        randomise_output_layer(m)
        m(inputs(), *graph([(1, 0)])).pred.sum().backward()
        self.assertTrue(any(p.grad is not None and bool(p.grad.abs().sum() > 0) for p in m.encoder.parameters()))

    def test_eval_mode_outputs_repeatable(self):                 # RQ3 retrieval with dropout off
        m = model(dropout=0.3)
        randomise_output_layer(m)
        m.eval()
        x, ei = inputs(), graph([(1, 0), (2, 0)])
        with torch.no_grad():
            a, b = m(x, *ei), m(x, *ei)
        for left, right in [(a.pred, b.pred), (a.attention[-1], b.attention[-1]), (a.embeddings[-1], b.embeddings[-1])]:
            torch.testing.assert_close(left, right, rtol=0, atol=0)

    def test_decoder_reads_h0_then_h2_at_the_origin(self):           # A-2: g([h0 ‖ h2]) at the last step
        x, ei = inputs(), graph([(1, 0), (2, 0)])
        for zero_graph in (False, True):
            with self.subTest(zero_graph=zero_graph), torch.no_grad():
                m = model(zero_graph=zero_graph)
                m.eval()
                m.decoder = HalfSum(second=False)
                out = m(x, *ei)
                torch.testing.assert_close(out.g, out.h0[:, -1].sum(-1))
                m.decoder = HalfSum(second=True)
                out = m(x, *ei)
                expected = torch.zeros(B, N) if zero_graph else out.embeddings[-1][:, -1].sum(-1)
                torch.testing.assert_close(out.g, expected)

    def test_forward_consumes_the_shared_skip_concat(self):          # D-059, D-061: one concat, one set of checks
        for zero_graph in (False, True):
            with self.subTest(zero_graph=zero_graph), \
                    mock.patch("abacus_core.model.decoder.skip_concat", side_effect=RuntimeError("consumed")):
                with self.assertRaisesRegex(RuntimeError, "consumed"):
                    model(zero_graph=zero_graph)(inputs(), *graph([(1, 0)]))

    def test_the_decoder_input_is_bitwise_the_all_node_origin_concat(self):
        seen = []

        class Recorder(torch.nn.Module):
            def forward(self, z):
                seen.append(z)
                return z.sum(-1)

        x, ei = inputs(), graph([(1, 0), (2, 0)])
        for zero_graph in (False, True):
            with self.subTest(zero_graph=zero_graph), torch.no_grad():
                seen.clear()
                m = model(zero_graph=zero_graph)
                m.eval()
                m.decoder = Recorder()
                out = m(x, *ei)
                h2 = torch.zeros(B, N, H) if zero_graph else out.embeddings[-1][:, -1]
                self.assertTrue(torch.equal(seen[0], torch.cat([out.h0[:, -1], h2], dim=-1)))
                self.assertEqual(seen[0].shape, (B, N, 2 * H))

    def test_absent_node_sends_no_message(self):                     # D-052 through the composed model
        m = model()
        m.eval()
        ei = graph([(2, 0)])
        x = inputs()
        other = x.clone()
        other[:, :, 2] = torch.randn(B, T, F)
        h2 = {}
        for observed in (0.0, 1.0):
            for name, panel in (("x", x), ("other", other)):
                panel[:, :, 2, OBSERVED] = observed
                with torch.no_grad():
                    h2[observed, name] = m(panel, *ei).embeddings[-1][:, -1, 0]
        torch.testing.assert_close(h2[0.0, "x"], h2[0.0, "other"], rtol=0, atol=0)
        self.assertFalse(torch.equal(h2[1.0, "x"], h2[1.0, "other"]))   # present, node 2 does reach node 0

    def test_rejects_bad_target_nodes(self):
        for bad in [(), (0, 0), (0, N), (-1,), (0.7, 2), (True, 2)]:
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                model(bad)(inputs(), *graph([(1, 0)]))

    def test_rejects_bad_linear_terms(self):
        with self.assertRaises(ValueError):
            model()(inputs(), *graph([(1, 0)]), linear_terms=torch.zeros(B, 1))

    def test_rejects_bad_scale(self):
        bad = [(torch.zeros(3), torch.ones(3)), (torch.zeros(2), torch.ones(3)), (torch.zeros(3), torch.ones(2)),
               (torch.zeros(2), torch.tensor([1.0, 0.0])), (torch.tensor([0.0, math.nan]), torch.ones(2))]
        for mean, scale in bad:
            with self.subTest(mean=mean, scale=scale), self.assertRaises(ValueError):
                model((0, 1), mean=mean, scale=scale)


if __name__ == "__main__":
    unittest.main()
