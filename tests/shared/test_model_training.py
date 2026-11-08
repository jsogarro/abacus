"""Task 4.3.2: AdamW groups with lower decay on linear heads, fixed epochs, no early stopping (PR-3.8, PR-10.2, PR-10.5, PR-19.6, D-064)."""
import inspect
import math
import os
import unittest
from unittest import mock

import torch
from torch import nn

from abacus_core.model.decoder import MLPDecoder, STGNN
from abacus_core.model.loss import TargetScale, supervised_loss
from abacus_core.model.rgat import RGATStack
from abacus_core.model.tcn import CausalTCN
from abacus_core.model.tensors import OBSERVED
from abacus_core.model.training import (
    DROPOUT, EPOCHS, LEARNING_RATE, LINEAR_HEAD_LR_RATIO, LINEAR_HEAD_WEIGHT_DECAY, WEIGHT_DECAY, fit_fixed_epochs,
    make_optimizer, param_groups,
)

SCALE = TargetScale(torch.zeros(2), torch.ones(2))


def setup(seed=0):
    torch.manual_seed(seed)
    m = STGNN(CausalTCN(6, horizon=1, hidden=4), RGATStack(4, dropout=0.1), MLPDecoder(4, dropout=0.1),
              (0, 1), SCALE)
    head = nn.Linear(3, 1)                         # stands in for the 4.2.4a AR head
    x = torch.randn(6, 8, 3, 6)
    x[..., OBSERVED] = 1.0
    ei = torch.tensor([[1, 2], [0, 0]])
    et = torch.zeros(2, dtype=torch.int64)
    ar_in, y = torch.randn(6, 3), torch.randn(6, 2)
    mask = torch.ones(6, 2, dtype=torch.bool)

    def step():
        out = m(x, ei, et, linear_terms=head(ar_in).squeeze(-1))
        return supervised_loss(out.pred, y, mask, SCALE, lam=0.2, n_aux=1)

    return m, head, step


def decay_by_id(groups):
    return {id(p): g["weight_decay"] for g in groups for p in g["params"]}


class ParamGroupTests(unittest.TestCase):
    def test_every_parameter_in_exactly_one_group(self):
        m, head, _ = setup()
        ids = [id(p) for g in param_groups(m, linear_heads=[head]) for p in g["params"]]
        self.assertEqual(len(ids), len(set(ids)))
        self.assertEqual(set(ids), {id(p) for p in [*m.parameters(), *head.parameters()]})

    def test_decay_values(self):
        m, head, _ = setup()
        by_id = decay_by_id(param_groups(m, linear_heads=[head]))
        self.assertEqual(by_id[id(m.decoder.hidden.weight)], WEIGHT_DECAY)
        self.assertEqual(by_id[id(m.decoder.hidden.bias)], 0.0)
        self.assertEqual(by_id[id(head.weight)], LINEAR_HEAD_WEIGHT_DECAY)
        self.assertEqual(by_id[id(head.bias)], 0.0)                     # no bias decays, head or model (D-064)
        self.assertLess(LINEAR_HEAD_WEIGHT_DECAY, WEIGHT_DECAY)

    def test_no_linear_heads_is_valid(self):
        m, _, _ = setup()
        self.assertEqual(sum(len(g["params"]) for g in param_groups(m)), len(list(m.parameters())))

    def test_rejects_linear_head_decay_not_lower(self):
        m, head, _ = setup()
        for wd in [WEIGHT_DECAY, 2 * WEIGHT_DECAY]:
            with self.subTest(wd=wd), self.assertRaises(ValueError):
                param_groups(m, linear_heads=[head], linear_head_weight_decay=wd)

    def test_head_inside_model_goes_to_head_group(self):            # 4.2.4a may register its head on STGNN
        m, head, _ = setup()
        m.ar_head = head
        groups = param_groups(m, linear_heads=[head])
        ids = [id(p) for g in groups for p in g["params"]]
        self.assertEqual(sorted(ids), sorted(id(p) for p in m.parameters()))
        self.assertEqual(decay_by_id(groups)[id(head.weight)], LINEAR_HEAD_WEIGHT_DECAY)
        self.assertEqual(decay_by_id(groups)[id(head.bias)], 0.0)

    def test_optimizer_groups_and_head_lr_ratio(self):              # the ratio, not a value, is frozen
        m, head, _ = setup()
        for lr in [LEARNING_RATE, 1e-4]:
            optimizer = make_optimizer(m, linear_heads=[head], lr=lr)
            self.assertIsInstance(optimizer, torch.optim.AdamW)
            lr_by_id = {id(p): g["lr"] for g in optimizer.param_groups for p in g["params"]}
            self.assertEqual(lr_by_id[id(m.decoder.hidden.weight)], lr)
            self.assertEqual(lr_by_id[id(head.weight)], lr * LINEAR_HEAD_LR_RATIO)
            self.assertEqual(lr_by_id[id(head.bias)], lr * LINEAR_HEAD_LR_RATIO)

    def test_rejects_head_lr_not_lower(self):
        m, head, _ = setup()
        for head_lr in [LEARNING_RATE, 2 * LEARNING_RATE]:
            with self.subTest(head_lr=head_lr), self.assertRaises(ValueError):
                make_optimizer(m, linear_heads=[head], linear_head_lr=head_lr)

    def test_param_groups_alone_keep_the_head_lr_ratio(self):       # a caller may build AdamW from these groups
        m, head, _ = setup()
        for lr in [LEARNING_RATE, 1e-4]:
            optimizer = torch.optim.AdamW(param_groups(m, linear_heads=[head], lr=lr), lr=lr)
            lr_by_id = {id(p): g["lr"] for g in optimizer.param_groups for p in g["params"]}
            self.assertEqual(lr_by_id[id(head.weight)], lr * LINEAR_HEAD_LR_RATIO)

    def test_rejects_invalid_rates_and_decays(self):                # AdamW does not validate group overrides
        m, head, _ = setup()
        bad = [{"lr": 0.0}, {"lr": -1e-3}, {"lr": math.nan}, {"lr": math.inf},
               {"linear_head_lr": 0.0}, {"linear_head_lr": -1e-3}, {"linear_head_lr": math.nan},
               {"weight_decay": -0.1}, {"weight_decay": math.inf}, {"linear_head_weight_decay": -0.01},
               {"linear_head_weight_decay": math.nan}]
        for kwargs in bad:
            for build in (make_optimizer, param_groups):
                with self.subTest(kwargs=kwargs, build=build.__name__), self.assertRaises(ValueError):
                    build(m, linear_heads=[head], **kwargs)

    def test_rejects_duplicate_head_parameter(self):
        m, head, _ = setup()
        with self.assertRaises(ValueError):
            param_groups(m, linear_heads=[head, head])

    def test_frozen_defaults(self):                                  # D-064: a change here is a protocol change
        self.assertEqual((DROPOUT, LEARNING_RATE, LINEAR_HEAD_LR_RATIO, WEIGHT_DECAY, LINEAR_HEAD_WEIGHT_DECAY, EPOCHS),
                         (0.1, 3e-3, 0.1, 1e-1, 1e-2, 20))


class FixedEpochTests(unittest.TestCase):
    def test_runs_exactly_the_budget(self):
        m, head, step = setup()
        losses = fit_fixed_epochs([m, head], step, make_optimizer(m, linear_heads=[head]), epochs=7)
        self.assertEqual(len(losses), 7)
        self.assertTrue(all(math.isfinite(v) for v in losses))

    def test_no_validation_input(self):                                # PR-3.8: no early stopping possible
        parameters = inspect.signature(fit_fixed_epochs).parameters
        self.assertEqual(set(parameters), {"modules", "step", "optimizer", "epochs"})
        self.assertEqual(parameters["epochs"].default, EPOCHS)

    def test_training_mode_set(self):
        m, head, step = setup()
        m.eval()
        fit_fixed_epochs([m, head], step, make_optimizer(m, linear_heads=[head]), epochs=1)
        self.assertTrue(m.training)

    def test_rejects_non_finite_loss(self):
        m, _, _ = setup()
        with self.assertRaises(FloatingPointError):
            fit_fixed_epochs([m], lambda: sum(p.sum() for p in m.parameters()) * math.nan, make_optimizer(m), epochs=1)

    def test_training_reduces_the_loss_and_moves_parameters(self):
        m, head, step = setup()
        params = [*m.parameters(), *head.parameters()]
        before = [p.detach().clone() for p in params]
        losses = fit_fixed_epochs([m, head], step, make_optimizer(m, linear_heads=[head]), epochs=100)
        self.assertLess(losses[-1], 0.5 * losses[0])
        self.assertFalse(torch.equal(head.weight.detach(), before[len(list(m.parameters()))]))
        self.assertFalse(torch.equal(m.decoder.out.weight.detach(), torch.zeros_like(m.decoder.out.weight)))

    def test_rejects_non_finite_gradient_before_stepping(self):
        m, _, _ = setup()
        weight = m.decoder.hidden.weight
        before = weight.detach().clone()

        def step():                                                     # finite loss, NaN gradient (sqrt at 0)
            return torch.sqrt(weight.sum() * 0.0)

        with self.assertRaises(FloatingPointError):
            fit_fixed_epochs([m], step, make_optimizer(m), epochs=1)
        self.assertTrue(torch.equal(weight.detach(), before))

    def test_a_cpu_fit_never_asks_the_driver_whether_a_stream_is_capturing(self):
        # AdamW.step's CUDA-graph check calls torch.cuda.is_current_stream_capturing() whenever
        # is_available() is true. On a GPU box that creates a CUDA context in the caller, and a
        # process holding one cannot fork CUDA workers (the 2026-11-08 full-run failure). A CPU fit
        # must hide the GPU from that check and put the environment back afterwards.
        m, head, step = setup()
        visible = lambda: os.environ.get("CUDA_VISIBLE_DEVICES") != ""      # NVML's view of CUDA_VISIBLE_DEVICES
        before = dict(os.environ)
        with mock.patch("torch.backends.cuda.is_built", return_value=True), \
                mock.patch("torch.cuda.is_available", side_effect=visible), \
                mock.patch("torch.cuda.is_current_stream_capturing",
                           side_effect=AssertionError("a CPU fit touched the CUDA driver")) as capturing:
            fit_fixed_epochs([m, head], step, make_optimizer(m, linear_heads=[head]), epochs=2)
        capturing.assert_not_called()
        self.assertEqual(dict(os.environ), before)

    def test_rejects_bad_epochs(self):
        m, _, step = setup()
        for epochs in [0, -1, 2.0, True]:
            with self.subTest(epochs=epochs), self.assertRaises(ValueError):
                fit_fixed_epochs([m], step, make_optimizer(m), epochs=epochs)

    def test_deterministic(self):                                      # PR-19.6
        previous = torch.are_deterministic_algorithms_enabled()
        threads = torch.get_num_threads()
        torch.use_deterministic_algorithms(True)
        torch.set_num_threads(1)
        try:
            runs = []
            for _ in range(2):
                m, head, step = setup(seed=3)
                losses = fit_fixed_epochs([m, head], step, make_optimizer(m, linear_heads=[head]), epochs=5)
                runs.append((losses, [p.detach().clone() for p in [*m.parameters(), *head.parameters()]]))
            self.assertEqual(runs[0][0], runs[1][0])
            for a, b in zip(runs[0][1], runs[1][1]):
                self.assertTrue(torch.equal(a.view(torch.int32), b.view(torch.int32)))
        finally:
            torch.use_deterministic_algorithms(previous)
            torch.set_num_threads(threads)


if __name__ == "__main__":
    unittest.main()
