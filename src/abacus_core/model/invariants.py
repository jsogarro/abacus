"""Model invariants as callable assertions — Task 4.2.2.

One function, used by the standing CI check on synthetic input and by the
real-data dry run (Task 4.2.3) on real tensors, so both prove the same thing.
"""
from __future__ import annotations

import torch
from torch import Tensor, nn

__all__ = ("CausalityViolation", "assert_no_future_dependence")


class CausalityViolation(AssertionError):
    """An output step changed when only later input steps were changed."""


def assert_no_future_dependence(module: nn.Module, x: Tensor, *, seed: int = 0) -> None:
    """INVARIANT 2 (PR-19.2): the encoder cannot see the future.

    For every step ``t``, every input at ``t + 1`` or later is replaced with
    noise and the outputs at steps ``<= t`` must be bit-identical to the
    unperturbed ones. ``x`` and the module's output carry time on axis 1.
    The check is exact (``torch.equal``), not a tolerance: a tolerance would
    pass a small leak.
    """
    if x.dim() < 2 or x.shape[1] < 2:
        raise ValueError("x needs a time axis of length at least 2 on axis 1")
    was_training = module.training
    module.eval()
    try:
        with torch.no_grad():
            generator = torch.Generator().manual_seed(seed)
            baseline: Tensor = module(x)
            steps = x.shape[1]
            for step in range(steps - 1):
                perturbed = x.clone()
                future = perturbed[:, step + 1:]
                future.copy_(10.0 * torch.randn(future.shape, generator=generator))
                output: Tensor = module(perturbed)
                if not torch.equal(output[:, : step + 1], baseline[:, : step + 1]):
                    raise CausalityViolation(
                        f"outputs at steps <= {step} changed when only inputs after "
                        f"step {step} were perturbed"
                    )
    finally:
        module.train(was_training)
