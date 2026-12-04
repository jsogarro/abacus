"""Causal dilated temporal convolutional encoder — Task 4.2.1 (PR-10.4).

Every convolution pads on the LEFT only, by exactly ``(kernel - 1) * dilation``
steps, so the output at step ``t`` is a function of inputs at steps ``<= t``
and of nothing else. There is no right padding, no normalisation across time
and no pooling: any of those would let a later month reach an earlier output.

One encoder is shared across nodes. Input ``[batch, time, nodes, features]``,
output ``[batch, time, nodes, hidden]``.
"""
from __future__ import annotations

from collections.abc import Sequence
from types import MappingProxyType

import torch
from torch import Tensor, nn
from torch.nn import functional

__all__ = (
    "KERNEL_SIZE",
    "HIDDEN_WIDTH",
    "DILATIONS_BY_HORIZON",
    "RECEPTIVE_FIELD_BAND",
    "RECEPTIVE_FIELD_CAP",
    "receptive_field",
    "dilations_for_horizon",
    "CausalTCN",
    "LagLinearEncoder",
)

KERNEL_SIZE = 3
HIDDEN_WIDTH = 16                 # PR-11.1 starting default
RECEPTIVE_FIELD_CAP = 36          # PR-10.4 hard cap, months

#: PR-10.4 fixes {1,2,4} at h = 1 and {1,2,4,8} at h = 6 and 12. It fixes only
#: the 18-24 month band at h = 3; (1, 2, 4, 4) gives 23 with the same kernel.
DILATIONS_BY_HORIZON = MappingProxyType({
    1: (1, 2, 4),
    3: (1, 2, 4, 4),
    6: (1, 2, 4, 8),
    12: (1, 2, 4, 8),
})

#: Inclusive receptive-field band in months per horizon (A-4, PR-10.4).
RECEPTIVE_FIELD_BAND = MappingProxyType({
    1: (13, 15),
    3: (18, 24),
    6: (24, 31),
    12: (24, 31),
})


def receptive_field(kernel_size: int, dilations: Sequence[int]) -> int:
    """Months of input one output step can see: ``1 + (k - 1) * sum(dilations)``."""
    return 1 + (kernel_size - 1) * sum(dilations)


def dilations_for_horizon(horizon: int) -> tuple[int, ...]:
    """The pre-registered dilation set for a horizon on the ladder 1, 3, 6, 12."""
    if horizon not in DILATIONS_BY_HORIZON:
        raise ValueError(f"no dilation set is registered for horizon {horizon!r}")
    return DILATIONS_BY_HORIZON[horizon]


class _CausalConv(nn.Module):
    """One dilated convolution with strict left padding."""

    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, dilation: int) -> None:
        super().__init__()
        self.left_pad = (kernel_size - 1) * dilation
        self.conv = nn.Conv1d(in_channels, out_channels, kernel_size, dilation=dilation)

    def forward(self, x: Tensor) -> Tensor:
        padded = functional.pad(x, (self.left_pad, 0))
        out: Tensor = self.conv(padded)
        return out


class CausalTCN(nn.Module):
    """Shared causal encoder: ``[B, T, N, F]`` to ``[B, T, N, hidden]``."""

    def __init__(
        self,
        in_features: int,
        horizon: int,
        hidden: int = HIDDEN_WIDTH,
        kernel_size: int = KERNEL_SIZE,
    ) -> None:
        super().__init__()
        self.horizon = horizon
        self.dilations = dilations_for_horizon(horizon)
        self.receptive_field = receptive_field(kernel_size, self.dilations)
        low, high = RECEPTIVE_FIELD_BAND[horizon]
        if not low <= self.receptive_field <= min(high, RECEPTIVE_FIELD_CAP):
            raise ValueError(
                f"receptive field {self.receptive_field} is outside the pre-registered "
                f"{low}-{high} month band at h={horizon}"
            )
        widths = [in_features] + [hidden] * len(self.dilations)
        self.layers = nn.ModuleList(
            _CausalConv(widths[index], widths[index + 1], kernel_size, dilation)
            for index, dilation in enumerate(self.dilations)
        )

    def forward(self, x: Tensor) -> Tensor:
        if x.dim() != 4:
            raise ValueError("expected input of shape [batch, time, nodes, features]")
        batch, time, nodes, features = x.shape
        hidden = x.permute(0, 2, 3, 1).reshape(batch * nodes, features, time)
        for layer in self.layers:
            hidden = torch.relu(layer(hidden))
        return hidden.reshape(batch, nodes, -1, time).permute(0, 3, 1, 2)


class LagLinearEncoder(nn.Module):
    """Causal lag-linear encoder: ``[B, T, N, F]`` to ``[B, T, N, hidden]``.

    One ``Conv1d`` of kernel ``lags`` with left padding ``lags − 1`` and no
    activation. Step ``t`` reads steps ``t − lags + 1 … t``, so the origin
    step reads the last ``lags`` months of the window it is given.
    """

    def __init__(self, in_features: int, hidden: int, lags: int) -> None:
        super().__init__()
        if type(lags) is not int or lags < 1:
            raise ValueError("lags must be a positive integer")
        if type(hidden) is not int or hidden < 1:
            raise ValueError("hidden must be a positive integer")
        if type(in_features) is not int or in_features < 1:
            raise ValueError("in_features must be a positive integer")
        self.lags = lags
        self.left_pad = lags - 1
        self.conv = nn.Conv1d(in_features, hidden, kernel_size=lags, bias=True)

    def forward(self, x: Tensor) -> Tensor:
        if x.dim() != 4:
            raise ValueError("expected input of shape [batch, time, nodes, features]")
        batch, time, nodes, features = x.shape
        hidden = x.permute(0, 2, 3, 1).reshape(batch * nodes, features, time)
        out: Tensor = self.conv(functional.pad(hidden, (self.left_pad, 0)))
        return out.reshape(batch, nodes, -1, time).permute(0, 3, 1, 2)
