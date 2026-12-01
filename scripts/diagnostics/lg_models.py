"""Light-graph model components for the synthetic comparison harness."""
from __future__ import annotations

import sys
from pathlib import Path

from torch import Tensor, nn
from torch.nn import functional

PROJECT = Path(__file__).resolve().parents[2]
if str(PROJECT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT / "src"))

from abacus_core.model.tcn import HIDDEN_WIDTH, KERNEL_SIZE, dilations_for_horizon, receptive_field  # noqa: E402
from abacus_core.model.tensors import VALUE  # noqa: E402

__all__ = (
    "CausalLinearLagEncoder",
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
