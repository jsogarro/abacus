"""Task 4.2.2 — INVARIANT 2 (PR-19.2): the temporal encoder cannot see the future.

A standing CI check: it sits in tests/shared, so the required
``abacus-shared-tests`` job runs it on every pull request to main.

The last test class is the reason the first can be trusted. A check that has
never been seen to fail proves nothing, so the same assertion is run against
encoders that DO look ahead, and must reject every one of them.
"""
import unittest
from unittest import mock

import torch
from torch import nn

from abacus_core.model.invariants import CausalityViolation, assert_no_future_dependence
from abacus_core.model.tcn import DILATIONS_BY_HORIZON, CausalTCN
from abacus_core.model.tensors import FEATURE_NAMES

FEATURES = len(FEATURE_NAMES)


def batch(steps: int, seed: int = 0) -> torch.Tensor:
    return torch.randn(3, steps, 4, FEATURES, generator=torch.Generator().manual_seed(seed))


class Invariant2Tests(unittest.TestCase):
    def test_every_horizon_is_causal_on_a_window_longer_than_the_receptive_field(self):
        for horizon in DILATIONS_BY_HORIZON:
            with self.subTest(horizon=horizon):
                torch.manual_seed(horizon)
                model = CausalTCN(in_features=FEATURES, horizon=horizon)
                assert_no_future_dependence(model, batch(model.receptive_field + 7))

    def test_causal_in_training_mode_weights_too(self):
        """The check restores the mode it found, and holds after a gradient step."""
        torch.manual_seed(0)
        model = CausalTCN(in_features=FEATURES, horizon=6)
        optimiser = torch.optim.SGD(model.parameters(), lr=0.1)
        model(batch(31)).sum().backward()
        optimiser.step()
        model.train()
        assert_no_future_dependence(model, batch(31, seed=1))
        self.assertTrue(model.training)

    def test_a_causal_module_with_dropout_passes_and_is_left_untouched(self):
        """Stochastic layers must not read as leaks, and the check has no side effects."""
        torch.manual_seed(0)
        model = _CausalWithDropout()
        before = {name: value.clone() for name, value in model.state_dict().items()}
        rng = torch.get_rng_state()
        assert_no_future_dependence(model, batch(22))
        self.assertTrue(model.training)
        model.eval()
        assert_no_future_dependence(model, batch(22))
        self.assertFalse(model.training)
        model.train()
        self.assertTrue(torch.equal(torch.get_rng_state(), rng))
        after = model.state_dict()
        self.assertTrue(all(torch.equal(before[name], after[name]) for name in before))

    def test_accelerator_random_state_is_restored_when_cuda_is_initialised(self):
        """The check reseeds every generator, so it must put the CUDA ones back too."""
        saved = [torch.zeros(3)]
        with mock.patch.object(torch.cuda, "is_initialized", return_value=True), \
                mock.patch.object(torch.cuda, "get_rng_state_all", return_value=saved) as get_all, \
                mock.patch.object(torch.cuda, "set_rng_state_all") as set_all:
            assert_no_future_dependence(CausalTCN(in_features=FEATURES, horizon=1), batch(4))
        get_all.assert_called_once_with()
        set_all.assert_called_once_with(saved)

    def test_gradient_of_a_past_output_with_respect_to_a_future_input_is_exactly_zero(self):
        torch.manual_seed(0)
        model = CausalTCN(in_features=FEATURES, horizon=6).eval()
        x = batch(40).requires_grad_(True)
        step = 20
        model(x)[:, step].sum().backward()
        self.assertTrue(torch.equal(x.grad[:, step + 1:], torch.zeros_like(x.grad[:, step + 1:])))
        self.assertGreater(float(x.grad[:, : step + 1].abs().sum()), 0.0)


class _Centred(nn.Module):
    """Symmetric padding: every output step sees one step ahead."""

    def __init__(self) -> None:
        super().__init__()
        self.conv = nn.Conv1d(FEATURES, 4, kernel_size=3, padding=1)

    def forward(self, x):
        b, t, n, f = x.shape
        out = self.conv(x.permute(0, 2, 3, 1).reshape(b * n, f, t))
        return out.reshape(b, n, -1, t).permute(0, 3, 1, 2)


class _NormalisedOverTime(nn.Module):
    """A causal encoder followed by a mean over the whole window."""

    def __init__(self) -> None:
        super().__init__()
        self.encoder = CausalTCN(in_features=FEATURES, horizon=1)

    def forward(self, x):
        out = self.encoder(x)
        return out - out.mean(dim=1, keepdim=True)


class _LastStepOnly(nn.Module):
    """Leaks only from the final step: catches a check that perturbs too little."""

    def forward(self, x):
        return x[..., :1] + x[:, -1:, :, :1]


class _BatchNormOverTime(nn.Module):
    """Causal in eval mode; in training mode its batch statistics span the whole window."""

    def __init__(self) -> None:
        super().__init__()
        self.norm = nn.BatchNorm1d(FEATURES)

    def forward(self, x):
        b, t, n, f = x.shape
        return self.norm(x.reshape(b * t * n, f)).reshape(b, t, n, f)


class _FirstStepPeeksOneAhead(nn.Module):
    def forward(self, x):
        out = x.clone()
        out[:, 0] = out[:, 0] + x[:, 1]
        return out


class _PenultimateStepPeeksAtTheLast(nn.Module):
    def forward(self, x):
        out = x.clone()
        out[:, -2] = out[:, -2] + x[:, -1]
        return out


class _LeaksOnlyLargeValues(nn.Module):
    def forward(self, x):
        return x + torch.relu(x[:, -1:] - 5.0)


class _LeaksOnePartInAMillion(nn.Module):
    def forward(self, x):
        return x + 1e-6 * x[:, -1:]


class _CausalWithDropout(nn.Module):
    """Causal, but stochastic in training mode."""

    def __init__(self) -> None:
        super().__init__()
        self.encoder = CausalTCN(in_features=FEATURES, horizon=1)
        self.drop = nn.Dropout(0.5)

    def forward(self, x):
        return self.drop(self.encoder(x))


class _CachesItsFirstAnswer(nn.Module):
    """Leaks from the last step, then replays that answer on every later call."""

    def __init__(self) -> None:
        super().__init__()
        self.cached = None

    def forward(self, x):
        if self.cached is None:
            self.cached = x + x[:, -1:]
        return self.cached


class _CountsItsCalls(nn.Module):
    """Causal, but its output depends on how many times it has been called."""

    def __init__(self) -> None:
        super().__init__()
        self.calls = 0

    def forward(self, x):
        self.calls += 1
        return x + float(self.calls)


class _LeaksOnlyInEvaluationMode(nn.Module):
    def forward(self, x):
        return x if self.training else x + x[:, -1:]


class _LeaksAboveOneHundred(nn.Module):
    def forward(self, x):
        return x + torch.relu(x[:, -1:] - 100.0)


class _LeaksThroughHeavyDropout(nn.Module):
    """One future value reaches the past only when dropout happens to keep it."""

    def __init__(self) -> None:
        super().__init__()
        self.drop = nn.Dropout(0.9)

    def forward(self, x):
        return x + self.drop(x[:, -1:, :1, :1])


class _LeaksUnderSomeRandomStatesOnly(nn.Module):
    """Leaks when a draw from the global generator is high. Seed 0 draws about 0.50, seed 1 about 0.76."""

    def forward(self, x):
        return x + (torch.rand(()) > 0.7) * x[:, -1:]


class _FlipsTheSignOfZero(nn.Module):
    """Past outputs are zero, with the sign bit taken from a future input."""

    def forward(self, x):
        return torch.copysign(torch.zeros_like(x), x[:, -1:])


class _LeaksIntoAnEarlierStepOnly(nn.Module):
    """Step 0 reads step 2 whenever step 1 is zero: invisible at t = 0, visible at t = 1."""

    def forward(self, x):
        out = x.clone()
        out[:, 0] = out[:, 0] + (x[:, 1] == 0) * x[:, 2]
        return out


class TheCheckCanFailTests(unittest.TestCase):
    def test_a_module_that_keeps_state_between_calls_gets_no_help_from_it(self):
        with self.assertRaises(CausalityViolation):
            assert_no_future_dependence(_CachesItsFirstAnswer(), batch(8))
        assert_no_future_dependence(_CountsItsCalls(), batch(8))       # causal: must pass

    def test_a_leak_that_exists_only_in_evaluation_mode_is_rejected(self):
        leaky = _LeaksOnlyInEvaluationMode()
        self.assertTrue(leaky.training)
        with self.assertRaises(CausalityViolation):
            assert_no_future_dependence(leaky, batch(8))

    def test_leaks_that_need_a_large_value_or_a_lucky_mask_are_rejected(self):
        for leaky in (_LeaksAboveOneHundred(), _LeaksThroughHeavyDropout(),
                      _LeaksUnderSomeRandomStatesOnly()):
            with self.subTest(module=type(leaky).__name__), self.assertRaises(CausalityViolation):
                assert_no_future_dependence(leaky, batch(8))

    def test_a_sign_bit_is_a_leak(self):
        """-0.0 == 0.0 numerically. The invariant says bit-identical."""
        with self.assertRaises(CausalityViolation):
            assert_no_future_dependence(_FlipsTheSignOfZero(), batch(8))

    def test_an_earlier_step_is_rechecked_at_every_later_step(self):
        x = batch(8)
        x[:, 1] = 0.0          # the condition holds until step 1 itself is perturbed
        x[:, 2] = 0.0          # so the baseline for step 0 carries no leak to lose at t = 0
        with self.assertRaises(CausalityViolation):
            assert_no_future_dependence(_LeaksIntoAnEarlierStepOnly(), x)

    def test_a_leak_that_exists_only_in_training_mode_is_rejected(self):
        with self.assertRaises(CausalityViolation):
            assert_no_future_dependence(_BatchNormOverTime(), batch(20))

    def test_narrow_leaks_are_rejected(self):
        for leaky in (_FirstStepPeeksOneAhead(), _PenultimateStepPeeksAtTheLast(),
                      _LeaksOnlyLargeValues(), _LeaksOnePartInAMillion()):
            with self.subTest(module=type(leaky).__name__), self.assertRaises(CausalityViolation):
                assert_no_future_dependence(leaky, batch(20))

    def test_the_shortest_window_is_checked_not_skipped(self):
        assert_no_future_dependence(CausalTCN(in_features=FEATURES, horizon=1), batch(2))
        with self.assertRaises(CausalityViolation):
            assert_no_future_dependence(_FirstStepPeeksOneAhead(), batch(2))
        with self.assertRaises(ValueError):
            assert_no_future_dependence(CausalTCN(in_features=FEATURES, horizon=1), torch.zeros(5))

    def test_lookahead_encoders_are_rejected(self):
        for leaky in (_Centred(), _NormalisedOverTime(), _LastStepOnly()):
            with self.subTest(module=type(leaky).__name__):
                torch.manual_seed(0)
                with self.assertRaises(CausalityViolation):
                    assert_no_future_dependence(leaky, batch(20))

    def test_right_padding_the_real_encoder_is_rejected(self):
        """Mutate the real encoder: move its padding to the right."""
        torch.manual_seed(0)
        model = CausalTCN(in_features=FEATURES, horizon=6)
        for layer in model.layers:
            pad = layer.left_pad
            layer.forward = (
                lambda x, conv=layer.conv, pad=pad: conv(nn.functional.pad(x, (0, pad)))
            )
        with self.assertRaises(CausalityViolation):
            assert_no_future_dependence(model, batch(40))

    def test_too_short_a_time_axis_is_refused_not_passed(self):
        model = CausalTCN(in_features=FEATURES, horizon=1)
        with self.assertRaises(ValueError):
            assert_no_future_dependence(model, batch(1))


if __name__ == "__main__":
    unittest.main()
