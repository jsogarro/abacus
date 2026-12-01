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
from abacus_core.model.rgat import (  # noqa: E402
    NUM_RELATIONS,
    RGAT_LAYERS,
    RGATStack,
    RelationalGraphAttention,
    _check_graph,
    _group_softmax,
)
from abacus_core.model.tcn import (  # noqa: E402
    HIDDEN_WIDTH,
    KERNEL_SIZE,
    CausalTCN,
    dilations_for_horizon,
    receptive_field,
)
from abacus_core.model.tensors import VALUE  # noqa: E402

__all__ = (
    "CausalLinearLagEncoder",
    "SignPreservingTCN",
    "LinearReadout",
    "GatedLinearReadout",
    "ResidualMLPReadout",
    "HopwiseMLPDecoder",
    "CrossRelationAttention",
    "CrossRelationStack",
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


class SignPreservingTCN(CausalTCN):
    """CausalTCN with the final ReLU removed so negative activations survive."""

    def forward(self, x: Tensor) -> Tensor:
        if x.dim() != 4:
            raise ValueError("expected input of shape [batch, time, nodes, features]")
        batch, time, nodes, features = x.shape
        hidden = x.permute(0, 2, 3, 1).reshape(batch * nodes, features, time)
        last = len(self.layers) - 1
        for depth, layer in enumerate(self.layers):
            hidden = layer(hidden)
            if depth < last:
                hidden = torch.relu(hidden)
        return hidden.reshape(batch, nodes, -1, time).permute(0, 3, 1, 2)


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
        out: Tensor = self.linear(z) + self.mlp(z)
        return out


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


class CrossRelationAttention(RelationalGraphAttention):
    """R-GAT layer normalised across relations per target, with an optional abstain slot."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        *,
        num_relations: int = NUM_RELATIONS,
        dropout: float = 0.0,
        negative_slope: float = 0.2,
        abstain: bool = True,
    ) -> None:
        super().__init__(
            in_features,
            out_features,
            num_relations=num_relations,
            dropout=dropout,
            negative_slope=negative_slope,
        )
        self.abstain = abstain
        self.abstain_logit: nn.Parameter | None = (
            nn.Parameter(torch.zeros(())) if abstain else None
        )

    def forward(
        self,
        x: Tensor,
        edge_index: Tensor,
        edge_type: Tensor,
        node_present: Tensor | None = None,
    ) -> tuple[Tensor, Tensor]:
        if x.dim() != 4:
            raise ValueError("expected input of shape [batch, time, nodes, features]")
        batch, time, nodes, features = x.shape
        _check_graph(edge_index, edge_type, nodes, self.num_relations)
        source, target = edge_index[0], edge_index[1]
        flat = x.reshape(batch * time, nodes, features)
        projected = torch.einsum("mnf,rfo->mrno", flat, self.weight)
        sends = (projected * self.attn_src[:, None, :]).sum(-1)
        receives = (projected * self.attn_dst[:, None, :]).sum(-1)
        message = projected[:, edge_type, source]
        score = functional.leaky_relu(
            sends[:, edge_type, source] + receives[:, edge_type, target], self.negative_slope
        )
        if node_present is not None:
            if node_present.dtype != torch.bool:
                raise ValueError("node_present must be a bool tensor")
            if tuple(node_present.shape) != (batch, time, nodes):
                raise ValueError("node_present must have shape [batch, time, nodes]")
            present = node_present.reshape(batch * time, nodes)
            live = present[:, source] & present[:, target]
            score = score.masked_fill(~live, float("-inf"))
        target_group = target.to(torch.int64)
        if self.abstain_logit is not None:
            abstain_score = self.abstain_logit.expand(batch * time, nodes)
            abstain_group = torch.arange(nodes, device=target.device, dtype=torch.int64)
            # Abstain carries a zero message, so only the real-edge weights multiply messages.
            attention = _group_softmax(
                torch.cat([score, abstain_score], dim=1),
                torch.cat([target_group, abstain_group]),
                nodes,
            )[:, : score.shape[1]]
        else:
            attention = _group_softmax(score, target_group, nodes)
        weighted = self.dropout(attention).unsqueeze(-1) * message
        out = self.root(flat).index_add(1, target, weighted)
        return out.reshape(batch, time, nodes, -1), attention.reshape(batch, time, -1)


class CrossRelationStack(RGATStack):
    """Two cross-relation R-GAT layers: ELU between them, none after."""

    def __init__(
        self,
        hidden: int = HIDDEN_WIDTH,
        *,
        dropout: float = 0.0,
        num_relations: int = NUM_RELATIONS,
        abstain: bool = True,
    ) -> None:
        # Skip RGATStack.__init__ so we do not consume RNG draws on discarded v1 layers.
        nn.Module.__init__(self)
        self.abstain = abstain
        self.layers = nn.ModuleList(
            CrossRelationAttention(
                hidden,
                hidden,
                num_relations=num_relations,
                dropout=dropout,
                abstain=abstain,
            )
            for _ in range(RGAT_LAYERS)
        )
        self.dropout = nn.Dropout(dropout)
