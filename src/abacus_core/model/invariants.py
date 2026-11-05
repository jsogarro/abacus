"""Model invariants as callable assertions — Task 4.2.2.

One function, used by the standing CI check on synthetic input and by the
real-data dry run (Task 4.2.3) on real tensors, so both prove the same thing.
"""
from __future__ import annotations

import copy
from collections.abc import Mapping
from typing import cast

import pandas as pd
import torch
from torch import Tensor, nn

from ..experiment_contracts import ContractViolation

__all__ = (
    "PERTURBATION_SCALES",
    "RANDOM_STATES",
    "CausalityViolation",
    "assert_no_future_dependence",
    "assert_publication_lags",
)


class CausalityViolation(AssertionError):
    """An output step changed when only later input steps were changed."""


#: Noise scales tried at every step. A leak that only appears above a
#: threshold needs a large one; a leak that saturates needs a small one.
PERTURBATION_SCALES: tuple[float, ...] = (1.0, 10.0, 1000.0)

#: How many random states each mode is checked under. A stochastic layer can
#: hide a leak under one mask and show it under another.
RANDOM_STATES = 4


def _forward(module: nn.Module, x: Tensor, training: bool, seed: int) -> Tensor:
    """One forward pass on a fresh copy, in a fixed mode, from a fixed random state.

    A fresh copy for every call means no state the module keeps between calls
    (a cache, a counter, running statistics) can make two calls agree or
    disagree for a reason that has nothing to do with the input.
    """
    probe = copy.deepcopy(module)
    probe.train(training)
    torch.manual_seed(seed)
    output: Tensor = probe(x)
    return output


def _same_bits(left: Tensor, right: Tensor) -> bool:
    """Bit-for-bit equality: -0.0 differs from 0.0, and NaN equals the same NaN."""
    if left.shape != right.shape or left.dtype != right.dtype:
        return False
    return torch.equal(
        left.detach().cpu().contiguous().view(torch.uint8),
        right.detach().cpu().contiguous().view(torch.uint8),
    )


def assert_no_future_dependence(module: nn.Module, x: Tensor, *, seed: int = 0) -> None:
    """INVARIANT 2 (PR-19.2): the encoder cannot see the future.

    For every step ``t``, every input at ``t + 1`` or later is replaced with
    noise and the outputs at steps ``<= t`` must be bit-identical to the
    unperturbed ones. ``x`` and the module's output carry time on axis 1.

    What it varies, so that a leak has fewer places to hide:

    * both modes. A layer such as batch normalisation is causal in evaluation
      mode and pools the whole window in training mode; a leak can also sit
      behind ``if not self.training``.
    * several random states per mode. The generators are pinned before each
      forward pass, so a stochastic layer such as dropout draws the same mask
      for the baseline and the perturbed call and does not read as a leak,
      and a leak that one mask hides another can show.
    * several noise scales at every step.
    * a fresh copy of the module for every forward pass, so nothing it stores
      between calls can stand in for, or hide, a dependence on the input.

    The comparison is on the bits, not the values: a sign carried on a zero
    is a leak, and a tolerance would pass a small one.

    This is a test, not a proof. It can only reject a leak that shows under
    one of the states, scales and positions it tries. It runs on copies and
    restores the CPU generator and every CUDA generator, so the caller's
    module and random stream are left as they were; other accelerator
    backends expose no generator state to save.
    """
    if x.dim() < 2 or x.shape[1] < 2:
        raise ValueError("x needs a time axis of length at least 2 on axis 1")
    rng_state = torch.get_rng_state()
    cuda_states = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
    try:
        with torch.no_grad():
            noise = torch.Generator().manual_seed(seed)
            steps = x.shape[1]
            for training in (False, True):
                mode = "training" if training else "evaluation"
                for state in range(seed, seed + RANDOM_STATES):
                    baseline = _forward(module, x, training, state)
                    for step in range(steps - 1):
                        for scale in PERTURBATION_SCALES:
                            perturbed = x.clone()
                            future = perturbed[:, step + 1:]
                            future.copy_(scale * torch.randn(future.shape, generator=noise))
                            output = _forward(module, perturbed, training, state)
                            if not _same_bits(output[:, : step + 1], baseline[:, : step + 1]):
                                raise CausalityViolation(
                                    f"in {mode} mode, outputs at steps <= {step} changed when "
                                    f"only inputs after step {step} were perturbed "
                                    f"(noise scale {scale:g}, random state {state})"
                                )
    finally:
        torch.set_rng_state(rng_state)
        if cuda_states is not None:
            torch.cuda.set_rng_state_all(cuda_states)


def assert_publication_lags(
    history: pd.DataFrame,
    origin: pd.Timestamp,
    lags: Mapping[str, int],
    exceptions: Mapping[tuple[str, str], tuple[str, str]],
) -> frozenset[tuple[str, str]]:
    """INVARIANT 9 (PR-19.9): each series' last reference month is the origin month minus its lag.

    ``history`` is the monthly as-of slice (``PeriodIndex``), one column per series
    in ``lags``. ``exceptions`` maps ``(series, 'YYYY-MM-DD' origin)`` to the frozen
    ``(last_ref, expected)`` months. A later reference month always fails: it is a
    look-ahead. An earlier one passes only for the exact frozen record. Returns the
    exception keys this origin used.
    """
    if not isinstance(history.index, pd.PeriodIndex):
        raise ContractViolation("publication lags: history must be indexed by monthly periods.")
    stamp = origin.strftime("%Y-%m-%d")
    used: set[tuple[str, str]] = set()
    for series, lag in lags.items():
        if series not in history.columns:
            raise ContractViolation(f"publication lags: {series} missing from history at {stamp}.")
        expected = origin.to_period("M") - lag
        found = history[series].last_valid_index()
        if found is None:
            raise ContractViolation(f"publication lags: {series} has no observed value at {stamp}.")
        last = cast(pd.Period, found)
        if last > expected:
            raise ContractViolation(
                f"publication lags: {series} at {stamp} reaches {last}, past {expected}. Look-ahead."
            )
        key = (series, stamp)
        frozen = exceptions.get(key)
        if last == expected:
            if frozen is not None:
                raise ContractViolation(
                    f"publication lags: {series} at {stamp} is on lag but frozen as a shortfall."
                )
            continue
        if frozen != (str(last), str(expected)):
            raise ContractViolation(
                f"publication lags: {series} at {stamp} ends {last}, expected {expected}; "
                f"frozen record {frozen}."
            )
        used.add(key)
    return frozenset(used)
