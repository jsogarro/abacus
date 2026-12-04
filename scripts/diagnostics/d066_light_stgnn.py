"""Light ST-GNN replacements: lag-linear encoder, linear decoder, variant factory.

Diagnostic only. This module does not replace the production ``STGNN``.
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import NamedTuple

_SRC = str(Path(__file__).resolve().parents[2] / "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

import torch  # noqa: E402
from torch import Tensor, nn  # noqa: E402
from torch.nn import functional  # noqa: E402

from abacus_core.model.decoder import MLPDecoder, STGNN  # noqa: E402
from abacus_core.model.loss import TargetScale  # noqa: E402
from abacus_core.model.rgat import RGATOutput, RGATStack, RelationalGraphAttention  # noqa: E402
from abacus_core.model.tcn import CausalTCN  # noqa: E402

FEATURES, HORIZON, CPI = 6, 6, 0


class Variant(NamedTuple):
    encoder: str
    hidden: int
    lags: int
    rgat_layers: int
    decoder: str
    zero_graph: bool
    dropout: float
    identity_encoder: bool = False


VARIANTS: dict[str, Variant] = {
    "L0_raw_rgat1": Variant("lag", 6, 1, 1, "linear", False, 0.0, True),
    "L1_lin3_rgat1": Variant("lag", 8, 3, 1, "linear", False, 0.0),
    "L2_lin3_rgat2": Variant("lag", 8, 3, 2, "linear", False, 0.0),
    "L1_mlp": Variant("lag", 8, 3, 1, "mlp", False, 0.0),
    "L1_nograph": Variant("lag", 8, 3, 1, "linear", True, 0.0),
    "V1": Variant("tcn", 16, 3, 2, "mlp", False, 0.1),
    "V1_H8": Variant("tcn", 8, 3, 2, "mlp", False, 0.1),
}


class LagLinearEncoder(nn.Module):
    """Single causal Conv1d over lags, no activation. Identity when H = F and L = 1."""

    def __init__(
        self,
        in_features: int = FEATURES,
        hidden: int = 8,
        lags: int = 3,
        identity_if_matched: bool = False,
    ) -> None:
        super().__init__()
        self.in_features = in_features
        self.hidden = hidden
        self.lags = lags
        if identity_if_matched:
            if lags != 1 or hidden != in_features:
                raise ValueError("identity_if_matched requires lags == 1 and hidden == in_features")
            self.identity = True
            return
        self.identity = False
        self.left_pad = lags - 1
        self.conv = nn.Conv1d(in_features, hidden, kernel_size=lags, bias=True)

    def forward(self, x: Tensor) -> Tensor:
        if x.dim() != 4:
            raise ValueError("expected input of shape [batch, time, nodes, features]")
        if self.identity:
            return x
        batch, time, nodes, features = x.shape
        hidden = x.permute(0, 2, 3, 1).reshape(batch * nodes, features, time)
        hidden = functional.pad(hidden, (self.left_pad, 0))
        hidden = self.conv(hidden)
        return hidden.reshape(batch, nodes, -1, time).permute(0, 3, 1, 2)


class LinearDecoder(nn.Module):
    """g(·): [B, N, 2H] → [B, N], zero at initialisation (D-061)."""

    def __init__(self, hidden: int) -> None:
        super().__init__()
        self.width = 2 * hidden
        self.out = nn.Linear(self.width, 1)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, z: Tensor) -> Tensor:
        if z.shape[-1] != self.width:
            raise ValueError(f"expected decoder input width {self.width}")
        return self.out(z).squeeze(-1)


class LightRGATStack(nn.Module):
    """One-layer R-GAT with the production layer and the same dropout/ELU pattern as RGATStack."""

    def __init__(self, hidden: int, *, layers: int = 1, dropout: float = 0.0) -> None:
        super().__init__()
        if layers < 1:
            raise ValueError("layers must be a positive integer")
        self.layers = nn.ModuleList(
            RelationalGraphAttention(hidden, hidden, dropout=dropout) for _ in range(layers)
        )
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        h0: Tensor,
        edge_index: Tensor,
        edge_type: Tensor,
        node_present: Tensor | None = None,
    ) -> RGATOutput:
        h = h0
        attention: list[Tensor] = []
        embeddings: list[Tensor] = []
        for depth, layer in enumerate(self.layers):
            h, alpha = layer(self.dropout(h), edge_index, edge_type, node_present)
            attention.append(alpha)
            if depth < len(self.layers) - 1:
                h = functional.elu(h)
            embeddings.append(h)
        return RGATOutput(h, tuple(attention), tuple(embeddings))


def build_light_stgnn(scale: TargetScale, *, variant: str) -> STGNN:
    """Compose a production STGNN from a VARIANTS row. `variant` is the only switch."""
    if variant not in VARIANTS:
        raise ValueError(f"unknown variant {variant!r}; expected one of {sorted(VARIANTS)}")
    spec = VARIANTS[variant]
    if spec.encoder == "tcn":
        encoder: nn.Module = CausalTCN(FEATURES, HORIZON, spec.hidden)
    else:
        encoder = LagLinearEncoder(
            FEATURES, spec.hidden, lags=spec.lags, identity_if_matched=spec.identity_encoder
        )
    if spec.rgat_layers == 2:
        rgat: nn.Module = RGATStack(spec.hidden, dropout=spec.dropout)
    else:
        rgat = LightRGATStack(spec.hidden, layers=spec.rgat_layers, dropout=spec.dropout)
    if spec.decoder == "mlp":
        decoder: nn.Module = MLPDecoder(spec.hidden, dropout=spec.dropout)
    else:
        decoder = LinearDecoder(spec.hidden)
    return STGNN(encoder, rgat, decoder, [CPI], scale, zero_graph=spec.zero_graph)


def param_count(model: nn.Module) -> int:
    return sum(int(p.numel()) for p in model.parameters())
