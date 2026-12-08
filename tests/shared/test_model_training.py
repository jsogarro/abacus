"""Task 4.3.2: AdamW groups with lower decay on linear heads, fixed epochs, no early stopping (PR-3.8, PR-10.2, PR-10.5, PR-19.6, D-064)."""
import contextlib
import inspect
import math
import struct
import unittest
from unittest import mock

import torch
from abacus_core.model.decoder import STGNN, MLPDecoder
from abacus_core.model.loss import TargetScale, supervised_loss
from abacus_core.model.rgat import RGATStack
from abacus_core.model.tcn import CausalTCN
from abacus_core.model.tensors import OBSERVED
from abacus_core.model.training import (
    DROPOUT,
    EPOCHS,
    LEARNING_RATE,
    LINEAR_HEAD_LR_RATIO,
    LINEAR_HEAD_WEIGHT_DECAY,
    WEIGHT_DECAY,
    TrainingDivergence,
    fit_fixed_epochs,
    make_optimizer,
    param_groups,
)
from torch import nn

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
        self.assertEqual(set(parameters), {"modules", "step", "optimizer", "epochs", "checkpoints", "on_checkpoint"})
        self.assertEqual(parameters["epochs"].default, EPOCHS)
        self.assertEqual(parameters["checkpoints"].default, ())
        self.assertIsNone(parameters["on_checkpoint"].default)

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


def _float_bits(values):
    return [struct.pack("!d", v) for v in values]


def _reference_fit_fixed_epochs(
    modules,
    step,
    optimizer,
    epochs=EPOCHS,
    *,
    checkpoints=(),
    on_checkpoint=None,
):
    """Pre-single-sync loop kept test-local to verify bit-identity and divergence parity."""
    if type(epochs) is not int or epochs < 1:
        raise ValueError("epochs must be a positive integer")
    if checkpoints:
        if any(type(k) is not int for k in checkpoints):
            raise ValueError("checkpoints must be integers")
        if checkpoints != tuple(sorted(checkpoints)) or len(set(checkpoints)) != len(checkpoints):
            raise ValueError("checkpoints must be strictly ascending")
        if checkpoints[0] < 1:
            raise ValueError("checkpoints must be positive")
        if checkpoints[-1] != epochs:
            raise ValueError("the last checkpoint must equal epochs")
    marked = set(checkpoints)
    for module in modules:
        module.train()
    losses = []
    for completed in range(1, epochs + 1):
        optimizer.zero_grad(set_to_none=True)
        loss = step()
        if not bool(torch.isfinite(loss)):
            raise TrainingDivergence("non-finite training loss", completed, losses)
        torch.autograd.backward(loss)
        grads = [p.grad for group in optimizer.param_groups for p in group["params"] if p.grad is not None]
        if not all(bool(torch.isfinite(grad).all()) for grad in grads):
            raise TrainingDivergence("non-finite training gradient", completed, losses)
        optimizer.step()
        losses.append(float(loss.detach()))
        if completed in marked and on_checkpoint is not None:
            on_checkpoint(completed)
            for module in modules:
                module.train()
    return losses


def _setup_with_eval(seed=0, dropout=0.1):
    torch.manual_seed(seed)
    m = STGNN(CausalTCN(6, horizon=1, hidden=4), RGATStack(4, dropout=dropout), MLPDecoder(4, dropout=dropout),
              (0, 1), SCALE)
    head = nn.Linear(3, 1)
    x = torch.randn(6, 8, 3, 6)
    x[..., OBSERVED] = 1.0
    ei = torch.tensor([[1, 2], [0, 0]])
    et = torch.zeros(2, dtype=torch.int64)
    ar_in, y = torch.randn(6, 3), torch.randn(6, 2)
    mask = torch.ones(6, 2, dtype=torch.bool)
    x_test = torch.randn(4, 8, 3, 6)
    x_test[..., OBSERVED] = 1.0
    ar_test = torch.randn(4, 3)

    def step():
        out = m(x, ei, et, linear_terms=head(ar_in).squeeze(-1))
        return supervised_loss(out.pred, y, mask, SCALE, lam=0.2, n_aux=1)

    def predict():
        m.eval()
        head.eval()
        with torch.no_grad():
            return m(x_test, ei, et, linear_terms=head(ar_test).squeeze(-1)).pred.detach().clone()

    return m, head, step, predict


def _count_host_transfers(modules, step, optimizer, epochs, *, checkpoints=(), on_checkpoint=None):
    """Count Tensor->host sync operations invoked by fit_fixed_epochs outside step/optimizer/callbacks."""
    paused = 0
    transfers = []

    def wrap_paused(fn):
        def wrapped(*args, **kwargs):
            nonlocal paused
            paused += 1
            try:
                return fn(*args, **kwargs)
            finally:
                paused -= 1
        return wrapped

    def make_transfer_spy(name, original):
        def wrapped(tensor, *args, **kwargs):
            nonlocal paused
            if paused == 0:
                transfers.append(name)
                paused += 1
                try:
                    return original(tensor, *args, **kwargs)
                finally:
                    paused -= 1
            return original(tensor, *args, **kwargs)
        return wrapped

    traced_step = wrap_paused(step)
    traced_checkpoint = wrap_paused(on_checkpoint) if on_checkpoint is not None else None
    methods = ("__bool__", "__float__", "__int__", "item", "tolist", "numpy", "cpu")
    with contextlib.ExitStack() as stack:
        stack.enter_context(mock.patch.object(optimizer, "zero_grad", wrap_paused(optimizer.zero_grad)))
        stack.enter_context(mock.patch.object(optimizer, "step", wrap_paused(optimizer.step)))
        for name in methods:
            original = getattr(torch.Tensor, name)
            stack.enter_context(mock.patch.object(torch.Tensor, name, make_transfer_spy(name, original)))
        losses = fit_fixed_epochs(
            modules, traced_step, optimizer, epochs=epochs,
            checkpoints=checkpoints, on_checkpoint=traced_checkpoint,
        )
    return losses, transfers


@contextlib.contextmanager
def _deterministic_cpu():
    previous = torch.are_deterministic_algorithms_enabled()
    threads = torch.get_num_threads()
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)
    try:
        yield
    finally:
        torch.use_deterministic_algorithms(previous)
        torch.set_num_threads(threads)


class SingleSyncEpochTests(unittest.TestCase):
    def test_non_finite_loss_divergence_matches_reference(self):
        with _deterministic_cpu():
            for bad in (math.nan, math.inf, -math.inf):
                for fail_epoch in (1, 4):
                    with self.subTest(bad=bad, fail_epoch=fail_epoch):
                        outcomes = []
                        for runner in (_reference_fit_fixed_epochs, fit_fixed_epochs):
                            m, head, base_step = setup(seed=5)
                            initial = [p.detach().clone() for p in [*m.parameters(), *head.parameters()]]
                            opt = make_optimizer(m, linear_heads=[head])
                            calls = {"n": 0}

                            def step():
                                calls["n"] += 1
                                loss = base_step()
                                if calls["n"] == fail_epoch:
                                    return loss * bad
                                return loss

                            with self.assertRaises(TrainingDivergence) as ctx:
                                runner([m, head], step, opt, epochs=6)
                            all_params = [*m.parameters(), *head.parameters()]
                            params = [p.detach().clone() for p in all_params]
                            grads = [None if p.grad is None else p.grad.detach().clone() for p in all_params]
                            outcomes.append((ctx.exception, params, grads, initial))

                        expected_err, expected_params, expected_grads, _ = outcomes[0]
                        actual_err, actual_params, actual_grads, initial_params = outcomes[1]
                        self.assertIs(type(actual_err), TrainingDivergence)
                        self.assertEqual(str(actual_err), "non-finite training loss")
                        self.assertEqual(str(actual_err), str(expected_err))
                        self.assertEqual(actual_err.epoch, fail_epoch)
                        self.assertEqual(actual_err.epoch, expected_err.epoch)
                        self.assertEqual(len(actual_err.losses), fail_epoch - 1)
                        self.assertEqual(_float_bits(actual_err.losses), _float_bits(expected_err.losses))
                        for a, b in zip(actual_params, expected_params, strict=True):
                            self.assertTrue(torch.equal(a.view(torch.int32), b.view(torch.int32)))
                        for g_actual, g_expected in zip(actual_grads, expected_grads):
                            if g_expected is None:
                                self.assertIsNone(g_actual)
                            else:
                                self.assertIsNotNone(g_actual)
                                self.assertTrue(torch.equal(g_actual.view(torch.int32), g_expected.view(torch.int32)))

                        if fail_epoch == 1:
                            for a, b in zip(actual_params, initial_params, strict=True):
                                self.assertTrue(torch.equal(a.view(torch.int32), b.view(torch.int32)))
                        else:
                            m_clean, head_clean, step_clean = setup(seed=5)
                            clean_losses = fit_fixed_epochs(
                                [m_clean, head_clean], step_clean,
                                make_optimizer(m_clean, linear_heads=[head_clean]), epochs=fail_epoch - 1,
                            )
                            self.assertEqual(_float_bits(actual_err.losses), _float_bits(clean_losses))
                            for a, b in zip(actual_params, [*m_clean.parameters(), *head_clean.parameters()], strict=True):
                                self.assertTrue(torch.equal(a.view(torch.int32), b.detach().view(torch.int32)))

            # Non-finite tensor without requires_grad must still raise TrainingDivergence, not RuntimeError.
            m, head, base_step = setup(seed=5)
            opt = make_optimizer(m, linear_heads=[head])
            calls = {"n": 0}

            def gradless_nan_step():
                calls["n"] += 1
                return base_step() if calls["n"] == 1 else torch.tensor(math.nan)

            with self.assertRaises(TrainingDivergence) as ctx:
                fit_fixed_epochs([m, head], gradless_nan_step, opt, epochs=3)
            self.assertEqual(str(ctx.exception), "non-finite training loss")
            self.assertEqual(ctx.exception.epoch, 2)
            self.assertEqual(len(ctx.exception.losses), 1)
            self.assertTrue(all(p.grad is None for p in [*m.parameters(), *head.parameters()]))

            # A finite tensor without requires_grad must still raise the reference loop's exact RuntimeError.
            gradless_errors = []
            for runner in (_reference_fit_fixed_epochs, fit_fixed_epochs):
                m_g, head_g, _ = setup(seed=5)
                opt_g = make_optimizer(m_g, linear_heads=[head_g])
                with self.assertRaises(RuntimeError) as ctx_g:
                    runner([m_g, head_g], lambda: torch.tensor(1.0), opt_g, epochs=1)
                gradless_errors.append(ctx_g.exception)
            self.assertIs(type(gradless_errors[1]), type(gradless_errors[0]))
            self.assertEqual(str(gradless_errors[1]), str(gradless_errors[0]))

    def test_non_finite_gradient_divergence_matches_reference(self):
        with _deterministic_cpu():
            for bad in (math.nan, math.inf, -math.inf):
                for fail_epoch in (1, 4):
                    with self.subTest(bad=bad, fail_epoch=fail_epoch):
                        outcomes = []
                        for runner in (_reference_fit_fixed_epochs, fit_fixed_epochs):
                            m, head, step = setup(seed=6)
                            initial = [p.detach().clone() for p in [*m.parameters(), *head.parameters()]]
                            opt = make_optimizer(m, linear_heads=[head])
                            calls = {"n": 0}

                            def poison_grad(grad):
                                calls["n"] += 1
                                if calls["n"] == fail_epoch:
                                    return torch.full_like(grad, bad)
                                return grad

                            handle = m.decoder.hidden.weight.register_hook(poison_grad)
                            try:
                                with self.assertRaises(TrainingDivergence) as ctx:
                                    runner([m, head], step, opt, epochs=6)
                            finally:
                                handle.remove()
                            params = [p.detach().clone() for p in [*m.parameters(), *head.parameters()]]
                            outcomes.append((ctx.exception, params, initial))

                        expected_err, expected_params, _ = outcomes[0]
                        actual_err, actual_params, initial_params = outcomes[1]
                        self.assertIs(type(actual_err), TrainingDivergence)
                        self.assertEqual(str(actual_err), "non-finite training gradient")
                        self.assertEqual(str(actual_err), str(expected_err))
                        self.assertEqual(actual_err.epoch, fail_epoch)
                        self.assertEqual(actual_err.epoch, expected_err.epoch)
                        self.assertEqual(len(actual_err.losses), fail_epoch - 1)
                        self.assertEqual(_float_bits(actual_err.losses), _float_bits(expected_err.losses))
                        for a, b in zip(actual_params, expected_params, strict=True):
                            self.assertTrue(torch.equal(a.view(torch.int32), b.view(torch.int32)))

                        if fail_epoch == 1:
                            for a, b in zip(actual_params, initial_params, strict=True):
                                self.assertTrue(torch.equal(a.view(torch.int32), b.view(torch.int32)))
                        else:
                            m_clean, head_clean, step_clean = setup(seed=6)
                            clean_losses = fit_fixed_epochs(
                                [m_clean, head_clean], step_clean,
                                make_optimizer(m_clean, linear_heads=[head_clean]), epochs=fail_epoch - 1,
                            )
                            self.assertEqual(_float_bits(actual_err.losses), _float_bits(clean_losses))
                            for a, b in zip(actual_params, [*m_clean.parameters(), *head_clean.parameters()], strict=True):
                                self.assertTrue(torch.equal(a.view(torch.int32), b.detach().view(torch.int32)))

    def test_exactly_one_host_transfer_per_epoch(self):
        m, head, step = setup(seed=0)
        opt = make_optimizer(m, linear_heads=[head])
        losses, transfers = _count_host_transfers([m, head], step, opt, epochs=5)
        self.assertEqual(len(losses), 5)
        self.assertEqual(len(transfers), 5, f"expected 1 host transfer per epoch, saw {transfers}")

        m_ckpt, head_ckpt, step_ckpt = setup(seed=1)
        opt_ckpt = make_optimizer(m_ckpt, linear_heads=[head_ckpt])
        seen = []
        losses_ckpt, transfers_ckpt = _count_host_transfers(
            [m_ckpt, head_ckpt], step_ckpt, opt_ckpt, epochs=4,
            checkpoints=(2, 4), on_checkpoint=seen.append,
        )
        self.assertEqual(seen, [2, 4])
        self.assertEqual(len(losses_ckpt), 4)
        self.assertEqual(len(transfers_ckpt), 4, f"expected 1 host transfer per epoch, saw {transfers_ckpt}")

        # Parameters with no gradients (empty grads list) still sync exactly once per epoch.
        orphan = nn.Linear(2, 1)
        external = torch.tensor(1.5, requires_grad=True)
        losses_empty, transfers_empty = _count_host_transfers(
            [orphan], lambda: external * external, make_optimizer(orphan), epochs=3,
        )
        self.assertEqual(len(losses_empty), 3)
        self.assertEqual(len(transfers_empty), 3, f"expected 1 host transfer per epoch, saw {transfers_empty}")

    def test_50_epoch_cpu_fit_bit_identical_to_reference(self):
        with _deterministic_cpu():
            for dropout in (0.0, 0.1):
                for checkpoints in ((), (10, 30, 50)):
                    with self.subTest(dropout=dropout, checkpoints=checkpoints):
                        runs = []
                        for runner in (_reference_fit_fixed_epochs, fit_fixed_epochs):
                            m, head, step, predict = _setup_with_eval(seed=7, dropout=dropout)
                            opt = make_optimizer(m, linear_heads=[head])
                            snaps = {}
                            on_ckpt = (lambda k, p=predict, s=snaps: s.__setitem__(k, p())) if checkpoints else None
                            losses = runner([m, head], step, opt, epochs=50, checkpoints=checkpoints, on_checkpoint=on_ckpt)
                            final_pred = predict()
                            params = [p.detach().clone() for p in [*m.parameters(), *head.parameters()]]
                            runs.append((losses, final_pred, params, snaps))

                        ref_losses, ref_pred, ref_params, ref_snaps = runs[0]
                        new_losses, new_pred, new_params, new_snaps = runs[1]
                        self.assertEqual(len(new_losses), 50)
                        self.assertEqual(_float_bits(new_losses), _float_bits(ref_losses))
                        self.assertTrue(torch.equal(new_pred.view(torch.int32), ref_pred.view(torch.int32)))
                        for a, b in zip(new_params, ref_params, strict=True):
                            self.assertTrue(torch.equal(a.view(torch.int32), b.view(torch.int32)))
                        self.assertEqual(set(new_snaps), set(ref_snaps))
                        for k in checkpoints:
                            self.assertTrue(torch.equal(new_snaps[k].view(torch.int32), ref_snaps[k].view(torch.int32)))


if __name__ == "__main__":
    unittest.main()
