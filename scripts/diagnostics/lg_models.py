"""Light-graph model components for the synthetic comparison harness."""
from __future__ import annotations

import sys
from pathlib import Path

import torch
from torch import Tensor, nn
from torch.nn import functional

PROJECT = Path(__file__).resolve().parents[2]
if str(PROJECT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT / "src"))

from abacus_core.model.decoder import MLPDecoder  # noqa: E402
from abacus_core.model.tcn import HIDDEN_WIDTH, KERNEL_SIZE, dilations_for_horizon, receptive_field  # noqa: E402
from abacus_core.model.tensors import VALUE  # noqa: E402

__all__ = (
    "CausalLinearLagEncoder",
    "LinearReadout",
    "GatedLinearReadout",
    "ResidualMLPReadout",
    "HopwiseMLPDecoder",
)


class CausalLinearLagEncoder(nn.Module):
    """Single left-padded Conv1d over all lags; no activation or normalisation."""

    def __init__(self, in_features: int, horizon: int, hidden: int = HIDDEN_WIDTH) -> None:
        super().__init__()
        self.in_features = in_features
        self.horizon = horizon
        self.hidden = hidden
        self.lags = receptive_field(KERNEL_SIZE, dilations_for_horizon(horizon))
        self.left_pad = self.lags - 1
        self.conv = nn.Conv1d(in_features, hidden, kernel_size=self.lags)

    def forward(self, x: Tensor) -> Tensor:
        if x.dim() != 4:
            raise ValueError("expected input of shape [batch, time, nodes, features]")
        if self.in_features == 1:
            if x.shape[-1] < 1:
                raise ValueError("expected at least 1 input feature channel")
            # A11v passes the full 6-channel panel into STGNN so node_present still reads OBSERVED.
            x = x[..., VALUE : VALUE + 1]
        elif x.shape[-1] != self.in_features:
            raise ValueError(f"expected {self.in_features} input features, got {x.shape[-1]}")
        batch, time, nodes, features = x.shape
        series = x.permute(0, 2, 3, 1).reshape(batch * nodes, features, time)
        out: Tensor = self.conv(functional.pad(series, (self.left_pad, 0)))
        return out.reshape(batch, nodes, -1, time).permute(0, 3, 1, 2)


class LinearReadout(nn.Module):
    """Zero-initialised linear graph readout: ``[B, N, width]`` to ``[B, N]``."""

    def __init__(self, width: int) -> None:
        super().__init__()
        self.width = width
        self.out = nn.Linear(width, 1)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, z: Tensor) -> Tensor:
        if z.shape[-1] != self.width:
            raise ValueError(f"expected readout input width {self.width}, got {z.shape[-1]}")
        out: Tensor = self.out(z)
        return out.squeeze(-1)


class GatedLinearReadout(nn.Module):
    """Default-init linear readout scaled by scalar ``gamma`` initialised to 0."""

    def __init__(self, width: int) -> None:
        super().__init__()
        self.width = width
        self.out = nn.Linear(width, 1)
        self.gamma = nn.Parameter(torch.zeros(()))

    def forward(self, z: Tensor) -> Tensor:
        if z.shape[-1] != self.width:
            raise ValueError(f"expected readout input width {self.width}, got {z.shape[-1]}")
        out: Tensor = self.out(z)
        return self.gamma * out.squeeze(-1)


class ResidualMLPReadout(nn.Module):
    """Sum of a zero-init linear readout and a parallel v1 MLPDecoder."""

    def __init__(self, hidden: int, *, dropout: float = 0.0) -> None:
        super().__init__()
        self.width = 2 * hidden
        self.linear = LinearReadout(2 * hidden)
        self.mlp = MLPDecoder(hidden, dropout=dropout)

    def forward(self, z: Tensor) -> Tensor:
        if z.shape[-1] != self.width:
            raise ValueError(f"expected readout input width {self.width}, got {z.shape[-1]}")
        return self.linear(z) + self.mlp(z)


class HopwiseMLPDecoder(nn.Module):
    """MLP decoder over ``[h0 || h1 || h2]``: ``[B, N, 3H]`` to ``[B, N]``, zero at init."""

    def __init__(self, hidden: int, *, dropout: float = 0.0) -> None:
        super().__init__()
        self.width = 3 * hidden
        self.hidden = nn.Linear(3 * hidden, hidden)
        self.out = nn.Linear(hidden, 1)
        self.dropout = nn.Dropout(dropout)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, z: Tensor) -> Tensor:
        if z.shape[-1] != self.width:
            raise ValueError(f"expected readout input width {self.width}, got {z.shape[-1]}")
        hidden: Tensor = functional.elu(self.hidden(z))
        out: Tensor = self.out(self.dropout(hidden))
        return out.squeeze(-1)
