"""Task 4.2.4: relation-specific graph attention (R-GAT), plain PyTorch.

WIRGAT form (Busbridge et al. 2019): one weight matrix and one pair of
attention vectors per relation, attention normalised over a target's in-edges
within each relation, messages summed across relations plus a root transform
(D-051). Edges are binary: ``edge_weight`` is not read (D-050). The layer runs
on every time step with the fold's fixed graph, so it mixes nodes but never
time steps; ``node_present`` is per step and an edge is live only while both
of its ends are present (D-052). ``torch_geometric`` is not imported (D-041).
"""
from __future__ import annotations

from typing import NamedTuple

import torch
from torch import Tensor, nn
from torch.nn import functional

from abacus_core.model.edges import (
    RELATION_CORPORATE_TO_CORPORATE, RELATION_MACRO_TO_CORPORATE, RELATION_MACRO_TO_MACRO,
)
from abacus_core.model.tcn import HIDDEN_WIDTH

NUM_RELATIONS = 1 + max(
    RELATION_MACRO_TO_MACRO, RELATION_MACRO_TO_CORPORATE, RELATION_CORPORATE_TO_CORPORATE
)
RGAT_LAYERS = 2  # PR-10.5


def node_present_by_step(observed: Tensor) -> Tensor:
    """``[B, T, N]`` observed flags to ``[B, T, N]`` presence: observed at or before each step.

    At the origin step this is D-038's window rule; earlier steps never read later months (D-052).
    """
    return observed.bool().cumsum(dim=1) > 0


def _check_graph(edge_index: Tensor, edge_type: Tensor, nodes: int, relations: int) -> None:
    if edge_index.dtype not in (torch.int32, torch.int64) or edge_type.dtype not in (torch.int32, torch.int64):
        raise ValueError("edge_index and edge_type must be integer tensors (int32 or int64)")
    if edge_index.dim() != 2 or edge_index.shape[0] != 2:
        raise ValueError("edge_index must have shape [2, E]")
    if tuple(edge_type.shape) != (edge_index.shape[1],):
        raise ValueError("edge_type must have one entry per edge")
    if edge_index.numel() and not (0 <= int(edge_index.min()) and int(edge_index.max()) < nodes):
        raise ValueError(f"edge_index refers to a node outside 0..{nodes - 1}")
    if edge_type.numel() and not (0 <= int(edge_type.min()) and int(edge_type.max()) < relations):
        raise ValueError(f"edge_type outside the {relations} relation slots")


def _group_softmax(score: Tensor, group: Tensor, groups: int) -> Tensor:
    """Softmax of ``score`` [M, E] within each group id in ``group`` [E].

    Entries at ``-inf`` (masked sources) get weight 0; a group whose entries
    are all ``-inf`` gets all zeros rather than NaN. A ``+inf`` score is
    clamped to the largest finite value, so it takes its group instead of NaN.
    """
    score = score.clamp(max=torch.finfo(score.dtype).max)
    index = group.expand_as(score)
    peak = torch.full((score.shape[0], groups), float("-inf"), dtype=score.dtype, device=score.device)
    peak = peak.scatter_reduce(1, index, score, reduce="amax", include_self=True)
    peak = torch.where(torch.isinf(peak), torch.zeros_like(peak), peak)
    weight = torch.exp(score - peak.gather(1, index))
    total = torch.zeros_like(peak).scatter_add(1, index, weight)
    denominator = total.gather(1, index)
    # A live group's peak contributes exp(0) = 1, so its denominator is >= 1; clamping at 1
    # changes nothing there and keeps an empty group's unused branch finite in any dtype.
    return torch.where(denominator > 0, weight / denominator.clamp_min(1.0), torch.zeros_like(weight))


class RelationalGraphAttention(nn.Module):
    """One R-GAT layer: ``[B, T, N, F]`` to ``[B, T, N, out]`` plus attention ``[B, T, E]``."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        *,
        num_relations: int = NUM_RELATIONS,
        dropout: float = 0.0,
        negative_slope: float = 0.2,
    ) -> None:
        super().__init__()
        self.num_relations = num_relations
        self.negative_slope = negative_slope
        self.weight = nn.Parameter(torch.empty(num_relations, in_features, out_features))
        self.attn_src = nn.Parameter(torch.empty(num_relations, out_features))
        self.attn_dst = nn.Parameter(torch.empty(num_relations, out_features))
        self.root = nn.Linear(in_features, out_features)
        self.dropout = nn.Dropout(dropout)
        for relation_weight in self.weight:
            nn.init.xavier_uniform_(relation_weight)   # per W_r: the 3-D fans would shrink each one
        nn.init.xavier_uniform_(self.attn_src)
        nn.init.xavier_uniform_(self.attn_dst)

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
        flat = x.reshape(batch * time, nodes, features)                  # [M, N, F], batch-major
        # Project each node once per relation, then gather per edge; messages are still [M, E, O].
        projected = torch.einsum("mnf,rfo->mrno", flat, self.weight)      # [M, R, N, O]
        sends = (projected * self.attn_src[:, None, :]).sum(-1)           # [M, R, N]
        receives = (projected * self.attn_dst[:, None, :]).sum(-1)
        message = projected[:, edge_type, source]                         # [M, E, O]
        score = functional.leaky_relu(
            sends[:, edge_type, source] + receives[:, edge_type, target], self.negative_slope
        )                                                                 # [M, E]
        if node_present is not None:
            if node_present.dtype != torch.bool:
                raise ValueError("node_present must be a bool tensor")
            if tuple(node_present.shape) != (batch, time, nodes):
                raise ValueError("node_present must have shape [batch, time, nodes]")
            present = node_present.reshape(batch * time, nodes)              # [M, N], batch-major
            live = present[:, source] & present[:, target]                    # D-038: both ends present
            score = score.masked_fill(~live, float("-inf"))
        group = target * self.num_relations + edge_type
        attention = _group_softmax(score, group, nodes * self.num_relations)
        weighted = self.dropout(attention).unsqueeze(-1) * message
        out = self.root(flat).index_add(1, target, weighted)
        return out.reshape(batch, time, nodes, -1), attention.reshape(batch, time, -1)


class RGATOutput(NamedTuple):
    h: Tensor                        # [B, T, N, hidden] node embeddings after both layers (h²)
    attention: tuple[Tensor, ...]    # one [B, T, E] per layer, retrievable per PR-10.6
    embeddings: tuple[Tensor, ...]   # every layer's node embeddings (h¹ after the ELU, then h²), PR-10.6


class RGATStack(nn.Module):
    """R-GAT layers on the encoder output: ELU between them, none after (D-051).

    ``layers`` defaults to :data:`RGAT_LAYERS` (2). One layer is that argument
    set to 1. ``layers < 1`` raises.
    """

    def __init__(
        self,
        hidden: int = HIDDEN_WIDTH,
        *,
        dropout: float = 0.0,
        num_relations: int = NUM_RELATIONS,
        layers: int = RGAT_LAYERS,
    ) -> None:
        super().__init__()
        if type(layers) is not int or layers < 1:
            raise ValueError("layers must be a positive integer")
        self.layers = nn.ModuleList(
            RelationalGraphAttention(hidden, hidden, num_relations=num_relations, dropout=dropout)
            for _ in range(layers)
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
