"""Model invariants as callable assertions — Task 4.2.2.

One function, used by the standing CI check on synthetic input and by the
real-data dry run (Task 4.2.3) on real tensors, so both prove the same thing.
"""
from __future__ import annotations

import copy

import torch
from torch import Tensor, nn

__all__ = ("CausalityViolation", "assert_no_future_dependence")


class CausalityViolation(AssertionError):
    """An output step changed when only later input steps were changed."""


def _forward(module: nn.Module, x: Tensor, seed: int) -> Tensor:
    """One forward pass with the global generator pinned, so dropout repeats."""
    torch.manual_seed(seed)
    output: Tensor = module(x)
    return output


def assert_no_future_dependence(module: nn.Module, x: Tensor, *, seed: int = 0) -> None:
    """INVARIANT 2 (PR-19.2): the encoder cannot see the future.

    For every step ``t``, every input at ``t + 1`` or later is replaced with
    noise and the outputs at steps ``<= t`` must be bit-identical to the
    unperturbed ones. ``x`` and the module's output carry time on axis 1.
    The check is exact (``torch.equal``), not a tolerance: a tolerance would
    pass a small leak.

    It runs in BOTH evaluation and training mode. A layer such as batch
    normalisation is causal in evaluation mode and pools the whole window in
    training mode, and training is where a leak does its damage. The global
    generator is pinned before every forward pass so a stochastic layer such
    as dropout draws the same mask each time and does not read as a leak.

    The check works on a deep copy and restores the CPU generator and every
    CUDA generator, so the module's mode, weights and running statistics and
    the caller's random stream are left exactly as they were. Other
    accelerator backends expose no generator state to save, so on those the
    caller's stream is reseeded.
    """
    if x.dim() < 2 or x.shape[1] < 2:
        raise ValueError("x needs a time axis of length at least 2 on axis 1")
    probe = copy.deepcopy(module)
    rng_state = torch.get_rng_state()
    cuda_states = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
    try:
        with torch.no_grad():
            noise = torch.Generator().manual_seed(seed)
            steps = x.shape[1]
            for training in (False, True):
                probe.train(training)
                baseline = _forward(probe, x, seed)
                for step in range(steps - 1):
                    perturbed = x.clone()
                    future = perturbed[:, step + 1:]
                    future.copy_(10.0 * torch.randn(future.shape, generator=noise))
                    output = _forward(probe, perturbed, seed)
                    if not torch.equal(output[:, : step + 1], baseline[:, : step + 1]):
                        mode = "training" if training else "evaluation"
                        raise CausalityViolation(
                            f"in {mode} mode, outputs at steps <= {step} changed when "
                            f"only inputs after step {step} were perturbed"
                        )
    finally:
        torch.set_rng_state(rng_state)
        if cuda_states is not None:
            torch.cuda.set_rng_state_all(cuda_states)
