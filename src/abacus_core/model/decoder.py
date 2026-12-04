"""Tasks 4.2.5 and 4.2.6: MLP decoder g(·) and the composed ST-GNN forward pass.

A-2: forecast = linear heads + g([h⁰ ‖ h²]) read at the origin step, through
``ar_skip.skip_concat``. g is shared across nodes and outputs standardised units;
each target is rescaled by its training-window mean and SD (D-061). The last layer
starts at zero so the linear heads are the default at step 0. ``linear_terms`` is
the seam for the AR head (4.2.4a) and the decomposition head (4.2.5a): they predict
the centred CPI target y − μ_CPI, so the mean is counted once. Their joint design is
the AR columns with Energy-minus-Core and Food-minus-Core spread columns (DU-006,
which reparameterises A-4's component forecasts). Attention and embeddings are
returned per layer and per step (PR-10.6); RQ3 reads the origin step ``[:, -1]``.
Under Arm 5 (``zero_graph``) the R-GAT is untrained and its outputs are not returned.
"""
from __future__ import annotations

from collections.abc import Sequence
from typing import NamedTuple

import torch
from torch import Tensor, nn
from torch.nn import functional

from abacus_core.model.ar_skip import skip_concat
from abacus_core.model.loss import TargetScale, check_target_scale
from abacus_core.model.rgat import RGAT_LAYERS, RGATOutput, RGATStack, node_present_by_step
from abacus_core.model.tcn import CausalTCN, LagLinearEncoder
from abacus_core.model.tensors import OBSERVED

ZERO_GRAPH_ARM = "arm5"             # A-2: Arm 5 zeroes h² for every node; walkforward keeps this name as an alias.


class MLPDecoder(nn.Module):
    """g(·): ``[B, N, 2H]`` to ``[B, N]``, zero at initialisation (D-061)."""

    def __init__(self, hidden: int, *, dropout: float = 0.0) -> None:
        super().__init__()
        self.width = 2 * hidden
        self.hidden = nn.Linear(2 * hidden, hidden)
        self.out = nn.Linear(hidden, 1)
        self.dropout = nn.Dropout(dropout)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, z: Tensor) -> Tensor:
        if z.shape[-1] != self.width:
            raise ValueError(f"expected decoder input width {self.width}")
        hidden: Tensor = functional.elu(self.hidden(z))
        out: Tensor = self.out(self.dropout(hidden))
        return out.squeeze(-1)


class LinearDecoder(nn.Module):
    """g(·): ``[B, N, 2H]`` to ``[B, N]`` as one linear map, zero at initialisation (D-061)."""

    def __init__(self, hidden: int) -> None:
        super().__init__()
        self.width = 2 * hidden
        self.out = nn.Linear(2 * hidden, 1)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, z: Tensor) -> Tensor:
        if z.shape[-1] != self.width:
            raise ValueError(f"expected decoder input width {self.width}")
        out: Tensor = self.out(z)
        return out.squeeze(-1)


class ModelOutput(NamedTuple):
    pred: Tensor                     # [B, K] raw units; target 0 is the CPI forecast incl. linear_terms
    g: Tensor                        # [B, N] decoder output, standardised units
    h0: Tensor                       # [B, T, N, H] encoder output (the skip path)
    attention: tuple[Tensor, ...]    # one [B, T, E] per R-GAT layer, PR-10.6; () under Arm 5
    embeddings: tuple[Tensor, ...]   # h¹, h² as [B, T, N, H], PR-10.6; () under Arm 5


class STGNN(nn.Module):
    """Encoder, two R-GAT layers, skip concat and g; target 0 must be CPI (D-061)."""

    target_index: Tensor
    target_mean: Tensor
    target_scale: Tensor

    def __init__(
        self,
        encoder: nn.Module,
        rgat: RGATStack,
        decoder: nn.Module,
        target_nodes: Sequence[int],
        scale: TargetScale,
        *,
        zero_graph: bool = False,
    ) -> None:
        super().__init__()
        nodes = tuple(target_nodes)
        if not nodes or len(set(nodes)) != len(nodes) or any(type(n) is not int or n < 0 for n in nodes):
            raise ValueError("target_nodes must be nonempty, unique, non-negative integers")
        check_target_scale(scale, len(nodes))
        self.encoder, self.rgat, self.decoder = encoder, rgat, decoder
        self.zero_graph = zero_graph          # Arm 5 (A-2): h² zeroed for every node
        self.register_buffer("target_index", torch.tensor(nodes, dtype=torch.int64))
        self.register_buffer("target_mean", scale.mean.clone())
        self.register_buffer("target_scale", scale.scale.clone())

    def forward(
        self,
        x: Tensor,
        edge_index: Tensor,
        edge_type: Tensor,
        linear_terms: Tensor | None = None,
        *,
        decoder_zero: bool = False,
    ) -> ModelOutput:
        if int(self.target_index.max()) >= x.shape[2]:
            raise ValueError("target_nodes refers to a node outside the panel")
        h0 = self.encoder(x)
        graph: RGATOutput | None
        if self.zero_graph:                   # Arm 5: skip the R-GAT; h² is zero for every node
            graph = None
            h2 = torch.zeros_like(h0)
        else:
            graph = self.rgat(h0, edge_index, edge_type, node_present_by_step(x[..., OBSERVED]))
            h2 = graph.h
        g = self.decoder(skip_concat(h0, h2, h0.shape[1] - 1))
        if decoder_zero:
            # The A.7.1 head screen holds the decoder *identically* at zero, so the
            # forecast is exactly ``target_mean + linear_terms`` — the joint OLS
            # start the heads were initialised with, and nothing else.  Zeroing
            # here rather than bypassing the call keeps one code path and one
            # identity for every caller: the flag is the whole contract.
            g = torch.zeros_like(g)
        pred = self.target_mean + self.target_scale * g[:, self.target_index]
        if linear_terms is not None:
            if tuple(linear_terms.shape) != (x.shape[0],):
                raise ValueError("linear_terms must have shape [batch]")
            pred = torch.cat([pred[:, :1] + linear_terms[:, None], pred[:, 1:]], dim=1)
        if graph is None:
            return ModelOutput(pred, g, h0, (), ())
        return ModelOutput(pred, g, h0, graph.attention, graph.embeddings)


def build_stgnn(
    *,
    network: str,
    in_features: int,
    horizon: int,
    hidden: int,
    dropout: float,
    target_nodes: Sequence[int],
    scale: TargetScale,
    arm: str,
    lags: int | None = None,
    rgat_layers: int = RGAT_LAYERS,
) -> STGNN:
    """The only production constructor: encoder, then R-GAT, then decoder, in that order.

    ``network="v1"`` is today's triple. ``network="v2"`` is the lag-linear encoder,
    an R-GAT of ``rgat_layers`` layers, and the linear decoder. The factory never
    sets ``decoder_zero``. Arm 5 (``arm == ZERO_GRAPH_ARM``) sets ``zero_graph``.
    """
    if network == "v1":
        encoder: nn.Module = CausalTCN(in_features, horizon, hidden=hidden)
        rgat = RGATStack(hidden, dropout=dropout, layers=rgat_layers)
        decoder: nn.Module = MLPDecoder(hidden, dropout=dropout)
    elif network == "v2":
        if type(lags) is not int:
            raise ValueError("v2 requires an integer lags")
        encoder = LagLinearEncoder(in_features, hidden, lags)
        rgat = RGATStack(hidden, dropout=dropout, layers=rgat_layers)
        decoder = LinearDecoder(hidden)
    else:
        raise ValueError(f"network must be 'v1' or 'v2', got {network!r}")
    return STGNN(
        encoder, rgat, decoder, target_nodes, scale,
        zero_graph=arm == ZERO_GRAPH_ARM,
    )
