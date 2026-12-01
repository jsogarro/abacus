"""Light-graph model components and 29-ID cell registry for the synthetic comparison harness."""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
import sys
from types import MappingProxyType
from typing import NamedTuple, cast

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional

_THIS_DIR = Path(__file__).resolve().parent
PROJECT = _THIS_DIR.parents[1]
if str(PROJECT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT / "src"))
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from abacus_core.model import training  # noqa: E402
from abacus_core.model.ar_skip import ArHead  # noqa: E402
from abacus_core.model.decoder import MLPDecoder, ModelOutput, STGNN  # noqa: E402
from abacus_core.model.loss import TargetScale, fit_target_scale  # noqa: E402
from abacus_core.model.rgat import (  # noqa: E402
    NUM_RELATIONS,
    RGAT_LAYERS,
    RGATOutput,
    RGATStack,
    RelationalGraphAttention,
    _check_graph,
    _group_softmax,
    node_present_by_step,
)
from abacus_core.model.tcn import (  # noqa: E402
    HIDDEN_WIDTH,
    KERNEL_SIZE,
    CausalTCN,
    dilations_for_horizon,
    receptive_field,
)
from abacus_core.model.tensors import OBSERVED, VALUE  # noqa: E402
import d066_leakdown as leak  # noqa: E402
import d066_synthetic as syn  # noqa: E402
import lg_synthetic as lgs  # noqa: E402

__all__ = (
    "A3_FACTORS",
    "A3_FACTOR_ORDER",
    "A3_GRAPH_INERT",
    "A3_P11_FACTORS",
    "A3_RANDOM_EDGES",
    "A3_SCREENED_LIKE",
    "A3_V1_FACTORS",
    "EDGE_ATTR_Q_FLOOR",
    "EDGE_Q_FLOOR",
    "HAR_WINDOWS",
    "OUT_WEIGHT_DECAY",
    "READOUT_I3_STD",
    "REGISTRY",
    "REVIN_EPS",
    "VALID_HEAD_MODES",
    "VALID_NORMALISATIONS",
    "VALID_PC2_VARIANTS",
    "VALID_REGISTRIES",
    "VALID_SCORINGS",
    "VALID_STATUSES",
    "A3STGNN",
    "CausalLinearLagEncoder",
    "CellSpec",
    "CrossRelationAttention",
    "CrossRelationStack",
    "DirectLagOutput",
    "DirectLagSTGNN",
    "DirectLagStack",
    "EdgeAttrSTGNN",
    "FlexMLPDecoder",
    "GatedLinearReadout",
    "HARLagEncoder",
    "HopwiseMLPDecoder",
    "HopwiseSTGNN",
    "LinearReadout",
    "ResidualMLPReadout",
    "SignPreservingTCN",
    "ValueLagExtractor",
    "apply_readout_init",
    "build_cell",
    "build_edge_attr",
    "build_edge_weights",
    "canon_factors",
    "cell_fit_keys",
    "cell_param_groups",
    "cell_spec",
    "cell_spec_from_factors",
    "collapsed_factors",
    "edge_token",
    "extract_value_lags",
    "factor_cell_id",
    "fit_unit_config",
    "make_cell_optimizer",
    "normalize_revin_channel_zero",
    "registry_sha256",
    "unit_config",
)

EDGE_ATTR_Q_FLOOR: float = 1e-300
EDGE_Q_FLOOR: float = 1e-12
HAR_WINDOWS: tuple[int, ...] = (1, 3, 6, 12)
REVIN_EPS: float = 1e-8
READOUT_I3_STD: float = 1e-3
VALID_NORMALISATIONS = frozenset({"pr", "x"})
VALID_SCORINGS = frozenset({"gat", "mean", "gv2", "sig"})
VALID_HEAD_MODES = frozenset({"h1", "h2c", "h2a", "h2g"})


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


class HARLagEncoder(nn.Module):
    """Causal multi-horizon (1, 3, 6, 12) window means per channel followed by a linear map."""

    def __init__(
        self,
        in_features: int,
        hidden: int = HIDDEN_WIDTH,
        *,
        windows: tuple[int, ...] = HAR_WINDOWS,
    ) -> None:
        super().__init__()
        self.in_features = in_features
        self.hidden = hidden
        self.windows = windows
        self.proj = nn.Linear(len(windows) * in_features, hidden)

    def forward(self, x: Tensor) -> Tensor:
        if x.dim() != 4 or x.shape[-1] != self.in_features:
            raise ValueError(f"expected input of shape [batch, time, nodes, {self.in_features}]")
        time = x.shape[1]
        zeros = torch.zeros((x.shape[0], 1, x.shape[2], x.shape[3]), dtype=x.dtype, device=x.device)
        csum = torch.cat([zeros, x.cumsum(dim=1)], dim=1)
        idx = torch.arange(1, time + 1, device=x.device)
        parts: list[Tensor] = []
        for w in self.windows:
            start = (idx - w).clamp_min(0)
            denom = (idx - start).to(x.dtype)[None, :, None, None]
            parts.append((csum[:, 1:] - csum[:, start]) / denom)
        out: Tensor = self.proj(torch.cat(parts, dim=-1))
        return out


def normalize_revin_channel_zero(x: Tensor) -> Tensor:
    """Per-window, per-node standardisation of channel 0 only; sd < 1e-8 maps to 0."""
    if x.dim() != 4 or x.shape[-1] < 1:
        raise ValueError("expected input of shape [batch, time, nodes, features >= 1]")
    vals = x[..., VALUE]
    mean = vals.mean(dim=1, keepdim=True)
    sd = vals.std(dim=1, correction=0, keepdim=True)
    low_var = sd < REVIN_EPS
    safe_sd = torch.where(low_var, torch.ones_like(sd), sd)
    normed = torch.where(low_var, torch.zeros_like(vals), (vals - mean) / safe_sd)
    return torch.cat([normed.unsqueeze(-1), x[..., 1:]], dim=-1)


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


class FlexMLPDecoder(nn.Module):
    """MLP decoder with configurable input width (e.g. ``31 + d`` for ``E=dir``), zero at init."""

    def __init__(self, in_width: int, hidden: int, *, dropout: float = 0.0) -> None:
        super().__init__()
        self.width = in_width
        self.hidden = nn.Linear(in_width, hidden)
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


class ResidualMLPReadout(nn.Module):
    """Sum of a zero-init linear readout and a parallel zero-init MLP decoder."""

    def __init__(self, hidden: int, *, dropout: float = 0.0, in_width: int | None = None) -> None:
        super().__init__()
        width = 2 * hidden if in_width is None else in_width
        self.width = width
        self.linear = LinearReadout(width)
        self.mlp: nn.Module = (
            MLPDecoder(hidden, dropout=dropout)
            if width == 2 * hidden
            else FlexMLPDecoder(width, hidden, dropout=dropout)
        )

    def forward(self, z: Tensor) -> Tensor:
        if z.shape[-1] != self.width:
            raise ValueError(f"expected readout input width {self.width}, got {z.shape[-1]}")
        out: Tensor = self.linear(z) + self.mlp(z)
        return out


class HopwiseMLPDecoder(nn.Module):
    """MLP decoder over ``[h0 || h1 || h2]``: ``[B, N, in_width]`` to ``[B, N]``, zero at init."""

    def __init__(self, hidden: int, *, dropout: float = 0.0, in_width: int | None = None) -> None:
        super().__init__()
        width = 3 * hidden if in_width is None else in_width
        self.width = width
        self.hidden = nn.Linear(width, hidden)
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


def apply_readout_init(decoder: nn.Module, init_mode: str) -> None:
    """Apply readout output-layer initialisation: ``z`` (zero) or ``i3`` (N(0, 1e-3^2))."""
    if init_mode == "z":
        return
    if init_mode != "i3":
        raise ValueError(f"unknown readout init_mode {init_mode!r}")
    if isinstance(decoder, GatedLinearReadout):
        raise TypeError("I=i3 is not defined for GatedLinearReadout (collapse rule C5)")
    targets: list[nn.Linear] = []
    if isinstance(decoder, ResidualMLPReadout):
        targets.append(decoder.linear.out)
        if isinstance(decoder.mlp, (MLPDecoder, FlexMLPDecoder)):
            targets.append(decoder.mlp.out)
    elif isinstance(decoder, (MLPDecoder, FlexMLPDecoder, LinearReadout, HopwiseMLPDecoder)):
        targets.append(decoder.out)
    else:
        raise TypeError(f"unsupported decoder type for apply_readout_init: {type(decoder).__name__}")
    with torch.no_grad():
        for layer in targets:
            nn.init.normal_(layer.weight, mean=0.0, std=READOUT_I3_STD)
            nn.init.zeros_(layer.bias)


def build_edge_attr(edge_q: Tensor, edge_sign: Tensor) -> Tensor:
    """Two-component edge attributes ``[-log10 max(q, 1e-300), sign(t)]`` matching T1 ``S-ea``."""
    if edge_q.dim() != 1 or edge_q.shape != edge_sign.shape:
        raise ValueError(
            f"edge_q {tuple(edge_q.shape)} and edge_sign {tuple(edge_sign.shape)} must be 1-D with matching shape"
        )
    neg_log_q = -torch.log10(edge_q.to(torch.float64).clamp_min(EDGE_ATTR_Q_FLOOR))
    return torch.stack([neg_log_q, edge_sign.to(torch.float64)], dim=-1).to(torch.float32)


def build_edge_weights(edge_q: Tensor, edge_index: Tensor, nodes: int) -> tuple[Tensor, bool]:
    """Per-target normalised message weights ``w / max(w)`` with ``w = -log10 max(q, 1e-12)``."""
    if edge_q.dim() != 1 or edge_index.dim() != 2 or edge_index.shape[0] != 2:
        raise ValueError("edge_q must be 1-D and edge_index must be [2, E]")
    if int(edge_q.shape[0]) != int(edge_index.shape[1]):
        raise ValueError("edge_q length must match edge_index edge count")
    if edge_q.numel() == 0:
        return torch.empty(0, dtype=torch.float32, device=edge_q.device), False
    w = -torch.log10(edge_q.to(torch.float64).clamp_min(EDGE_Q_FLOOR))
    target = edge_index[1].to(torch.int64)
    max_w = torch.zeros(nodes, dtype=torch.float64, device=w.device)
    max_w = max_w.scatter_reduce(0, target, w, reduce="amax", include_self=True)
    denom = max_w[target]
    pos = denom > 0.0
    safe_denom = torch.where(pos, denom, torch.ones_like(denom))
    norm_w = torch.where(pos, w / safe_denom, torch.zeros_like(w))
    ew_all_zero = bool((denom == 0.0).any())
    return norm_w.to(torch.float32), ew_all_zero


def _group_positions(group: Tensor) -> dict[int, list[int]]:
    by_group: dict[int, list[int]] = {}
    for pos, gid in enumerate(group.tolist()):
        by_group.setdefault(int(gid), []).append(pos)
    return by_group


def _cyclic_shift_attention(
    attn: Tensor, group: Tensor, live: Tensor | None = None
) -> Tensor:
    """Cyclically shift live real-edge attention weights by +1 within each group of size >= 2."""
    n_edges = int(group.shape[0])
    if n_edges < 2:
        return attn
    by_group = _group_positions(group)
    if live is None or bool(live.all()):
        perm = list(range(n_edges))
        for positions in by_group.values():
            if len(positions) >= 2:
                for dst_pos, src_pos in zip(positions, positions[-1:] + positions[:-1], strict=True):
                    perm[dst_pos] = src_pos
        return attn[:, perm]
    out = attn.clone()
    for row_idx, row_live in enumerate(live.tolist()):
        for positions in by_group.values():
            active = [pos for pos in positions if row_live[pos]]
            if len(active) >= 2:
                for dst_pos, src_pos in zip(active, active[-1:] + active[:-1], strict=True):
                    out[row_idx, dst_pos] = attn[row_idx, src_pos]
    return out


def _resolve_stack_head_plan(heads: int, head_mode: str | None) -> tuple[tuple[int, str], ...]:
    if head_mode is None:
        return ((heads, "concat"), (heads, "concat"))
    if head_mode == "h1":
        return ((1, "concat"), (1, "concat"))
    if head_mode == "h2c":
        return ((2, "concat"), (2, "concat"))
    if head_mode == "h2a":
        return ((2, "avg"), (2, "avg"))
    if head_mode == "h2g":
        return ((2, "concat"), (2, "avg"))
    raise ValueError(f"unknown head_mode {head_mode!r}")


class _CausalInterHopConv(nn.Module):
    """Causal Conv1d(d, d, 3) applied over time on ``h1`` between graph hops (TC=t1)."""

    def __init__(self, hidden: int, kernel_size: int = KERNEL_SIZE) -> None:
        super().__init__()
        self.left_pad = kernel_size - 1
        self.conv = nn.Conv1d(hidden, hidden, kernel_size=kernel_size)

    def forward(self, h: Tensor) -> Tensor:
        batch, time, nodes, width = h.shape
        series = h.permute(0, 2, 3, 1).reshape(batch * nodes, width, time)
        out: Tensor = self.conv(functional.pad(series, (self.left_pad, 0)))
        return out.reshape(batch, nodes, width, time).permute(0, 3, 1, 2)


class CrossRelationAttention(RelationalGraphAttention):
    """Generalised R-GAT layer covering T1 and A3 graph flags; bit-identical to v1 at defaults."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        *,
        num_relations: int = NUM_RELATIONS,
        dropout: float = 0.0,
        negative_slope: float = 0.2,
        abstain: bool = True,
        heads: int = 1,
        num_bases: int | None = None,
        edge_dim: int = 0,
        normalisation: str = "x",
        scoring: str = "gat",
        head_mode: str = "concat",
        use_edge_weights: bool = False,
    ) -> None:
        self._validate_init(
            out_features=out_features,
            abstain=abstain,
            heads=heads,
            num_bases=num_bases,
            edge_dim=edge_dim,
            normalisation=normalisation,
            scoring=scoring,
            head_mode=head_mode,
        )
        self.out_features = out_features
        self.heads = heads
        self.head_mode = head_mode
        self.head_dim = out_features if head_mode == "avg" else out_features // heads
        self.proj_width = self.heads * self.head_dim
        self.num_bases = num_bases
        self.edge_dim = edge_dim
        self.abstain = abstain
        self.normalisation = normalisation
        self.scoring = scoring
        self.use_edge_weights = use_edge_weights

        self._init_weights(in_features, out_features, num_relations, dropout, negative_slope)
        self.abstain_logit: nn.Parameter | None = (
            nn.Parameter(torch.zeros(())) if abstain else None
        )
        self.edge_proj: nn.Linear | None = (
            nn.Linear(edge_dim, 1, bias=False) if edge_dim > 0 else None
        )
        if self.edge_proj is not None:
            nn.init.zeros_(self.edge_proj.weight)

    @staticmethod
    def _validate_init(
        *,
        out_features: int,
        abstain: bool,
        heads: int,
        num_bases: int | None,
        edge_dim: int,
        normalisation: str,
        scoring: str,
        head_mode: str,
    ) -> None:
        if head_mode not in ("concat", "avg"):
            raise ValueError(f"head_mode must be 'concat' or 'avg', got {head_mode!r}")
        if heads < 1 or (head_mode == "concat" and out_features % heads != 0):
            raise ValueError(f"invalid heads={heads} for out_features={out_features} and head_mode={head_mode!r}")
        if num_bases is not None and num_bases < 1:
            raise ValueError(f"num_bases must be >= 1, got {num_bases}")
        if edge_dim < 0:
            raise ValueError(f"edge_dim must be >= 0, got {edge_dim}")
        if normalisation not in VALID_NORMALISATIONS:
            raise ValueError(f"unknown normalisation {normalisation!r}")
        if scoring not in VALID_SCORINGS:
            raise ValueError(f"unknown scoring {scoring!r}")
        if scoring == "mean" and (abstain or edge_dim > 0):
            raise ValueError("SC=mean has no attention logits; abstain and edge_dim are not supported (C4)")
        if scoring == "sig" and abstain:
            raise ValueError("SC=sig uses unnormalised sigmoid gates; abstain is not supported (C3)")

    def _init_weights(
        self,
        in_features: int,
        out_features: int,
        num_relations: int,
        dropout: float,
        negative_slope: float,
    ) -> None:
        if self.num_bases is None and self.head_mode == "concat":
            super().__init__(
                in_features,
                out_features,
                num_relations=num_relations,
                dropout=dropout,
                negative_slope=negative_slope,
            )
            self.bases: nn.Parameter | None = None
            self.basis_coeff: nn.Parameter | None = None
            self.root_bias: nn.Parameter | None = None
            if self.scoring == "mean":
                self.register_parameter("attn_src", None)
                self.register_parameter("attn_dst", None)
            elif self.scoring == "gv2":
                self.register_parameter("attn_dst", None)
            return

        # Skip RelationalGraphAttention.__init__ so dead weight/root parameters are not registered.
        nn.Module.__init__(self)
        self.num_relations = num_relations
        self.negative_slope = negative_slope
        self.dropout = nn.Dropout(dropout)
        if self.num_bases is None:
            self.weight = nn.Parameter(torch.empty(num_relations, in_features, self.proj_width))
            self.root = nn.Linear(in_features, out_features)
            for rel_w in self.weight:
                nn.init.xavier_uniform_(rel_w)
            self.bases = None
            self.basis_coeff = None
            self.root_bias = None
        else:
            n_rel_mats = num_relations * (self.heads if self.head_mode == "avg" else 1)
            self.bases = nn.Parameter(torch.empty(self.num_bases, in_features, out_features))
            # One coefficient vector per relation (or relation-head under avg) plus one for the root.
            self.basis_coeff = nn.Parameter(torch.empty(n_rel_mats + 1, self.num_bases))
            self.root_bias = nn.Parameter(torch.zeros(out_features))
            for basis in self.bases:
                nn.init.xavier_uniform_(basis)
            nn.init.xavier_uniform_(self.basis_coeff)
        # Draw attn_src/attn_dst in the same RNG positions across scorers so later layers stay paired.
        attn_src = nn.Parameter(torch.empty(num_relations, self.proj_width))
        attn_dst = nn.Parameter(torch.empty(num_relations, self.proj_width))
        nn.init.xavier_uniform_(attn_src)
        nn.init.xavier_uniform_(attn_dst)
        if self.scoring in ("gat", "sig"):
            self.attn_src = attn_src
            self.attn_dst = attn_dst
        elif self.scoring == "gv2":
            self.attn_src = attn_src
            self.register_parameter("attn_dst", None)
        else:
            self.register_parameter("attn_src", None)
            self.register_parameter("attn_dst", None)

    def _resolve_weights(self, flat: Tensor) -> tuple[Tensor, Tensor]:
        if self.bases is not None and self.basis_coeff is not None and self.root_bias is not None:
            all_weights = torch.einsum("kb,bfo->kfo", self.basis_coeff, self.bases)
            root_out = flat @ all_weights[-1] + self.root_bias
            if self.head_mode == "avg":
                rel_w = all_weights[:-1].reshape(
                    self.num_relations, self.heads, flat.shape[-1], self.out_features
                ).permute(0, 2, 1, 3).reshape(self.num_relations, flat.shape[-1], self.proj_width)
                return rel_w, root_out
            return all_weights[: self.num_relations], root_out
        return self.weight, self.root(flat)

    def _edge_bias(
        self, edge_attr: Tensor | None, n_edges: int, dtype: torch.dtype, device: torch.device
    ) -> Tensor | None:
        if self.edge_proj is None:
            return None
        if n_edges == 0:
            return torch.zeros(0, dtype=dtype, device=device)
        if edge_attr is None:
            raise ValueError("edge_attr is required when edge_dim > 0")
        if tuple(edge_attr.shape) != (n_edges, self.edge_dim):
            raise ValueError(f"expected edge_attr of shape ({n_edges}, {self.edge_dim}), got {tuple(edge_attr.shape)}")
        bias: Tensor = self.edge_proj(edge_attr.to(dtype=dtype, device=device)).squeeze(-1)
        return bias

    def _live_mask(
        self,
        node_present: Tensor | None,
        source: Tensor,
        target: Tensor,
        shape: tuple[int, int, int],
    ) -> Tensor | None:
        if node_present is None:
            return None
        if node_present.dtype != torch.bool:
            raise ValueError("node_present must be a bool tensor")
        if tuple(node_present.shape) != shape:
            raise ValueError("node_present must have shape [batch, time, nodes]")
        present = node_present.reshape(shape[0] * shape[1], shape[2])
        return present[:, source] & present[:, target]

    def _group_spec(self, target: Tensor, edge_type: Tensor, nodes: int) -> tuple[Tensor, int]:
        t64 = target.to(torch.int64)
        if self.normalisation == "pr":
            return t64 * self.num_relations + edge_type.to(torch.int64), nodes * self.num_relations
        return t64, nodes

    def _normalise(self, score: Tensor, group: Tensor, n_groups: int) -> Tensor:
        if self.abstain_logit is None:
            return _group_softmax(score, group, n_groups)
        abstain_score = self.abstain_logit.expand(score.shape[0], n_groups)
        abstain_group = torch.arange(n_groups, device=group.device, dtype=torch.int64)
        # Abstain carries a zero message, so only the real-edge weights multiply messages.
        return _group_softmax(
            torch.cat([score, abstain_score], dim=1),
            torch.cat([group, abstain_group]),
            n_groups,
        )[:, : score.shape[1]]

    def _score_single_head(
        self, projected: Tensor, source: Tensor, target: Tensor, edge_type: Tensor
    ) -> Tensor:
        if self.scoring == "mean":
            return torch.zeros((projected.shape[0], int(source.shape[0])), dtype=projected.dtype, device=projected.device)
        if self.scoring == "gv2":
            pair = functional.leaky_relu(
                projected[:, edge_type, source] + projected[:, edge_type, target], self.negative_slope
            )
            return (pair * self.attn_src[edge_type][None, :, :]).sum(-1)
        sends = (projected * self.attn_src[:, None, :]).sum(-1)
        receives = (projected * self.attn_dst[:, None, :]).sum(-1)
        return functional.leaky_relu(
            sends[:, edge_type, source] + receives[:, edge_type, target], self.negative_slope
        )

    def _score_multi_head(
        self, proj_h: Tensor, source: Tensor, target: Tensor, edge_type: Tensor
    ) -> Tensor:
        if self.scoring == "mean":
            return torch.zeros(
                (proj_h.shape[0], int(source.shape[0]), self.heads), dtype=proj_h.dtype, device=proj_h.device
            )
        src_h = self.attn_src.reshape(self.num_relations, self.heads, self.head_dim)
        if self.scoring == "gv2":
            pair = functional.leaky_relu(
                proj_h[:, edge_type, source] + proj_h[:, edge_type, target], self.negative_slope
            )
            return (pair * src_h[edge_type][None, :, :, :]).sum(-1)
        dst_h = self.attn_dst.reshape(self.num_relations, self.heads, self.head_dim)
        sends_h = (proj_h * src_h[:, None, :, :]).sum(-1)
        receives_h = (proj_h * dst_h[:, None, :, :]).sum(-1)
        return functional.leaky_relu(
            sends_h[:, edge_type, source] + receives_h[:, edge_type, target], self.negative_slope
        )

    def _weights_from_scores(
        self,
        score: Tensor,
        group: Tensor,
        n_groups: int,
        live: Tensor | None,
        *,
        permute_attention: bool,
    ) -> Tensor:
        if self.scoring == "sig":
            attn = torch.sigmoid(score)
            if live is not None:
                attn = attn.masked_fill(~live, 0.0)
            return attn
        if live is not None:
            score = score.masked_fill(~live, float("-inf"))
        attn = self._normalise(score, group, n_groups)
        return _cyclic_shift_attention(attn, group, live) if permute_attention else attn

    def _apply_edge_weight(self, message: Tensor, edge_weight: Tensor | None) -> Tensor:
        if not self.use_edge_weights or edge_weight is None or message.shape[1] == 0:
            return message
        ew = edge_weight.to(dtype=message.dtype, device=message.device)
        if message.dim() == 3:
            return message * ew[None, :, None]
        return message * ew[None, :, None, None]

    def forward(
        self,
        x: Tensor,
        edge_index: Tensor,
        edge_type: Tensor,
        node_present: Tensor | None = None,
        *,
        edge_attr: Tensor | None = None,
        edge_weight: Tensor | None = None,
        permute_attention: bool = False,
    ) -> tuple[Tensor, Tensor]:
        if x.dim() != 4:
            raise ValueError("expected input of shape [batch, time, nodes, features]")
        batch, time, nodes, features = x.shape
        _check_graph(edge_index, edge_type, nodes, self.num_relations)
        source, target = edge_index[0], edge_index[1]
        flat = x.reshape(batch * time, nodes, features)
        rel_weight, root_out = self._resolve_weights(flat)
        projected = torch.einsum("mnf,rfo->mrno", flat, rel_weight)
        live = self._live_mask(node_present, source, target, (batch, time, nodes))
        edge_bias = self._edge_bias(edge_attr, int(edge_index.shape[1]), projected.dtype, projected.device)
        group, n_groups = self._group_spec(target, edge_type, nodes)

        if self.heads == 1:
            # Score must run before message gather because autograd sums grads into projected in op-creation order (192b9ab8 parity).
            score = self._score_single_head(projected, source, target, edge_type)
            message = self._apply_edge_weight(projected[:, edge_type, source], edge_weight)
            if edge_bias is not None:
                score = score + edge_bias[None, :]
            attention = self._weights_from_scores(score, group, n_groups, live, permute_attention=permute_attention)
            weighted = self.dropout(attention).unsqueeze(-1) * message
            out = root_out.index_add(1, target, weighted)
            return out.reshape(batch, time, nodes, -1), attention.reshape(batch, time, -1)

        m = batch * time
        proj_h = projected.reshape(m, self.num_relations, nodes, self.heads, self.head_dim)
        # Score must run before message gather because autograd sums grads into projected in op-creation order (192b9ab8 parity).
        score_h = self._score_multi_head(proj_h, source, target, edge_type)
        message_h = self._apply_edge_weight(proj_h[:, edge_type, source], edge_weight)
        if edge_bias is not None:
            score_h = score_h + edge_bias[None, :, None]
        if self.scoring == "sig":
            attn_h = torch.sigmoid(score_h)
            if live is not None:
                attn_h = attn_h.masked_fill(~live[:, :, None], 0.0)
        else:
            if live is not None:
                score_h = score_h.masked_fill(~live[:, :, None], float("-inf"))
            flat_attn = self._normalise(
                score_h.permute(0, 2, 1).reshape(m * self.heads, -1), group, n_groups
            )
            if permute_attention:
                live_h = (
                    None
                    if live is None
                    else live.unsqueeze(1).expand(m, self.heads, -1).reshape(m * self.heads, -1)
                )
                flat_attn = _cyclic_shift_attention(flat_attn, group, live_h)
            attn_h = flat_attn.reshape(m, self.heads, -1).permute(0, 2, 1)
        weighted_h = self.dropout(attn_h).unsqueeze(-1) * message_h
        agg = weighted_h.mean(dim=2) if self.head_mode == "avg" else weighted_h.reshape(m, -1, self.proj_width)
        out = root_out.index_add(1, target, agg)
        return out.reshape(batch, time, nodes, -1), attn_h.mean(dim=-1).reshape(batch, time, -1)


class CrossRelationStack(RGATStack):
    """Two generalised R-GAT layers: ELU (and optional TC=t1 conv) between them, none after."""

    def __init__(
        self,
        hidden: int = HIDDEN_WIDTH,
        *,
        dropout: float = 0.0,
        num_relations: int = NUM_RELATIONS,
        abstain: bool = True,
        heads: int = 1,
        num_bases: int | None = None,
        edge_dim: int = 0,
        normalisation: str = "x",
        scoring: str = "gat",
        head_mode: str | None = None,
        use_edge_weights: bool = False,
        temporal_conv: bool = False,
    ) -> None:
        # Skip RGATStack.__init__ so we do not consume RNG draws on discarded v1 layers.
        nn.Module.__init__(self)
        self.hidden = hidden
        self.abstain = abstain
        self.heads = heads
        self.head_mode = head_mode
        self.num_bases = num_bases
        self.edge_dim = edge_dim
        self.normalisation = normalisation
        self.scoring = scoring
        self.use_edge_weights = use_edge_weights
        plan = _resolve_stack_head_plan(heads, head_mode)
        self.layers = nn.ModuleList(
            CrossRelationAttention(
                hidden,
                hidden,
                num_relations=num_relations,
                dropout=dropout,
                abstain=abstain,
                heads=layer_heads,
                num_bases=num_bases,
                edge_dim=edge_dim,
                normalisation=normalisation,
                scoring=scoring,
                head_mode=layer_mode,
                use_edge_weights=use_edge_weights,
            )
            for layer_heads, layer_mode in plan
        )
        self.inter_hop_conv: _CausalInterHopConv | None = (
            _CausalInterHopConv(hidden) if temporal_conv else None
        )
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        h0: Tensor,
        edge_index: Tensor,
        edge_type: Tensor,
        node_present: Tensor | None = None,
        *,
        edge_attr: Tensor | None = None,
        edge_weight: Tensor | None = None,
        permute_last_attention: bool = False,
    ) -> RGATOutput:
        h = h0
        attention: list[Tensor] = []
        embeddings: list[Tensor] = []
        last = len(self.layers) - 1
        for depth, layer in enumerate(self.layers):
            h, alpha = layer(
                self.dropout(h),
                edge_index,
                edge_type,
                node_present,
                edge_attr=edge_attr,
                edge_weight=edge_weight,
                permute_attention=permute_last_attention and depth == last,
            )
            attention.append(alpha)
            if depth < last:
                h = functional.elu(h)
                if self.inter_hop_conv is not None:
                    h = self.inter_hop_conv(h)
            embeddings.append(h)
        return RGATOutput(h, tuple(attention), tuple(embeddings))


def extract_value_lags(x: Tensor, lags: int) -> Tensor:
    """Extract causal left-padded channel-0 value lags: ``[B, T, N, F]`` to ``[B, T, N, lags]``."""
    if x.dim() != 4 or x.shape[-1] < 1:
        raise ValueError("expected input of shape [batch, time, nodes, features >= 1]")
    values = x[..., VALUE].permute(0, 2, 1)  # [B, N, T]
    padded = functional.pad(values, (lags - 1, 0))
    return padded.unfold(-1, lags, 1).permute(0, 2, 1, 3)


class ValueLagExtractor(nn.Module):
    """Parameter-free causal extractor turning ``[B, T, N, F]`` into ``[B, T, N, lags]``."""

    mean: Tensor | None
    scale: Tensor | None

    def __init__(
        self,
        horizon: int,
        *,
        mean: Tensor | None = None,
        scale: Tensor | None = None,
    ) -> None:
        super().__init__()
        self.horizon = horizon
        self.lags = receptive_field(KERNEL_SIZE, dilations_for_horizon(horizon))
        if (mean is None) != (scale is None):
            raise ValueError("mean and scale must both be provided or both be None")
        self.register_buffer("mean", None if mean is None else mean.detach().clone().to(torch.float32))
        self.register_buffer("scale", None if scale is None else scale.detach().clone().to(torch.float32))

    @classmethod
    def from_train(cls, horizon: int, x_train: Tensor) -> ValueLagExtractor:
        """Fit per-node channel-0 mean and population SD strictly on training rows."""
        if x_train.dim() != 4 or x_train.shape[-1] < 1:
            raise ValueError("expected x_train of shape [batch, time, nodes, features >= 1]")
        vals = x_train[..., VALUE].to(torch.float64)
        mean = vals.mean(dim=(0, 1))
        sd = vals.std(dim=(0, 1), correction=0)
        scale = torch.where(sd > 0, sd, torch.ones_like(sd))
        return cls(horizon, mean=mean, scale=scale)

    def forward(self, x: Tensor) -> Tensor:
        if x.dim() != 4 or x.shape[-1] < 1:
            raise ValueError("expected input of shape [batch, time, nodes, features >= 1]")
        values = x[..., VALUE]
        if self.mean is not None and self.scale is not None:
            values = (values - self.mean) / self.scale
        padded = functional.pad(values.permute(0, 2, 1), (self.lags - 1, 0))
        return padded.unfold(-1, self.lags, 1).permute(0, 2, 1, 3)


class DirectLagOutput(NamedTuple):
    h: Tensor                        # [B, T, N, hidden] or [B, N, hidden]
    skip: Tensor                     # [B, T, N, lags] or [B, N, lags]
    attention: tuple[Tensor, ...]
    embeddings: tuple[Tensor, ...]


class DirectLagStack(nn.Module):
    """Generalised cross-relation stack reading raw value lags directly (``lags -> hidden -> hidden``)."""

    def __init__(
        self,
        lags: int = 31,
        hidden: int = HIDDEN_WIDTH,
        *,
        dropout: float = 0.0,
        num_relations: int = NUM_RELATIONS,
        abstain: bool = True,
        heads: int = 1,
        num_bases: int | None = None,
        edge_dim: int = 0,
        normalisation: str = "x",
        scoring: str = "gat",
        head_mode: str | None = None,
        use_edge_weights: bool = False,
        temporal_conv: bool = False,
    ) -> None:
        super().__init__()
        self.lags = lags
        self.hidden = hidden
        self.abstain = abstain
        plan = _resolve_stack_head_plan(heads, head_mode)
        in_widths = (lags, hidden)
        self.layers = nn.ModuleList(
            CrossRelationAttention(
                in_w,
                hidden,
                num_relations=num_relations,
                dropout=dropout,
                abstain=abstain,
                heads=layer_heads,
                num_bases=num_bases,
                edge_dim=edge_dim,
                normalisation=normalisation,
                scoring=scoring,
                head_mode=layer_mode,
                use_edge_weights=use_edge_weights,
            )
            for in_w, (layer_heads, layer_mode) in zip(in_widths, plan, strict=True)
        )
        self.inter_hop_conv: _CausalInterHopConv | None = (
            _CausalInterHopConv(hidden) if temporal_conv else None
        )
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        x: Tensor,
        edge_index: Tensor,
        edge_type: Tensor,
        node_present: Tensor | None = None,
        *,
        edge_attr: Tensor | None = None,
        edge_weight: Tensor | None = None,
        permute_last_attention: bool = False,
    ) -> DirectLagOutput:
        if x.dim() == 3:
            if x.shape[-1] != self.lags:
                raise ValueError(f"expected 3-D lag input width {self.lags}, got {x.shape[-1]}")
            skip_4d = x.unsqueeze(1)
            present_4d = None if node_present is None else node_present.unsqueeze(1)
            squeeze_time = True
        elif x.dim() == 4:
            skip_4d = x if x.shape[-1] == self.lags else extract_value_lags(x, self.lags)
            present_4d = node_present
            squeeze_time = False
        else:
            raise ValueError("expected input of shape [B, N, lags] or [B, T, N, features]")

        h = skip_4d
        attention: list[Tensor] = []
        embeddings: list[Tensor] = []
        last = len(self.layers) - 1
        for depth, layer in enumerate(self.layers):
            h, alpha = layer(
                self.dropout(h),
                edge_index,
                edge_type,
                present_4d,
                edge_attr=edge_attr,
                edge_weight=edge_weight,
                permute_attention=permute_last_attention and depth == last,
            )
            attention.append(alpha)
            if depth < last:
                h = functional.elu(h)
                if self.inter_hop_conv is not None:
                    h = self.inter_hop_conv(h)
            embeddings.append(h)

        if squeeze_time:
            return DirectLagOutput(
                h.squeeze(1),
                skip_4d.squeeze(1),
                tuple(a.squeeze(1) for a in attention),
                tuple(e.squeeze(1) for e in embeddings),
            )
        return DirectLagOutput(h, skip_4d, tuple(attention), tuple(embeddings))


class DirectLagSTGNN(STGNN):
    """STGNN subclass concatenating raw value lags ``h0`` (width L) with ``h2`` (width H)."""

    def forward(
        self,
        x: Tensor,
        edge_index: Tensor,
        edge_type: Tensor,
        linear_terms: Tensor | None = None,
        *,
        decoder_zero: bool = False,
        permute_last_attention: bool = False,
    ) -> ModelOutput:
        if int(self.target_index.max()) >= x.shape[2]:
            raise ValueError("target_nodes refers to a node outside the panel")
        h0 = self.encoder(x)
        origin = h0.shape[1] - 1
        graph: DirectLagOutput | None
        rgat = cast(DirectLagStack, self.rgat)
        if self.zero_graph:
            graph = None
            h2_origin = torch.zeros(
                (h0.shape[0], h0.shape[2], rgat.hidden), dtype=h0.dtype, device=h0.device
            )
        else:
            graph = rgat(
                h0,
                edge_index,
                edge_type,
                node_present_by_step(x[..., OBSERVED]),
                permute_last_attention=permute_last_attention,
            )
            h2_origin = graph.h[:, origin]
        g = self.decoder(torch.cat([h0[:, origin], h2_origin], dim=-1))
        if decoder_zero:
            g = torch.zeros_like(g)
        pred = self.target_mean + self.target_scale * g[:, self.target_index]
        if linear_terms is not None:
            if tuple(linear_terms.shape) != (x.shape[0],):
                raise ValueError("linear_terms must have shape [batch]")
            pred = torch.cat([pred[:, :1] + linear_terms[:, None], pred[:, 1:]], dim=1)
        if graph is None:
            return ModelOutput(pred, g, h0, (), ())
        return ModelOutput(pred, g, h0, graph.attention, graph.embeddings)


class EdgeAttrSTGNN(STGNN):
    """STGNN subclass forwarding continuous ``edge_attr`` into ``CrossRelationStack``."""

    def forward(
        self,
        x: Tensor,
        edge_index: Tensor,
        edge_type: Tensor,
        linear_terms: Tensor | None = None,
        *,
        decoder_zero: bool = False,
        edge_attr: Tensor | None = None,
        permute_last_attention: bool = False,
    ) -> ModelOutput:
        if int(self.target_index.max()) >= x.shape[2]:
            raise ValueError("target_nodes refers to a node outside the panel")
        h0 = self.encoder(x)
        graph: RGATOutput | None
        if self.zero_graph:
            graph = None
            h2 = torch.zeros_like(h0)
        else:
            rgat = cast(CrossRelationStack, self.rgat)
            graph = rgat(
                h0,
                edge_index,
                edge_type,
                node_present_by_step(x[..., OBSERVED]),
                edge_attr=edge_attr,
                permute_last_attention=permute_last_attention,
            )
            h2 = graph.h
        origin = h0.shape[1] - 1
        g = self.decoder(torch.cat([h0[:, origin], h2[:, origin]], dim=-1))
        if decoder_zero:
            g = torch.zeros_like(g)
        pred = self.target_mean + self.target_scale * g[:, self.target_index]
        if linear_terms is not None:
            if tuple(linear_terms.shape) != (x.shape[0],):
                raise ValueError("linear_terms must have shape [batch]")
            pred = torch.cat([pred[:, :1] + linear_terms[:, None], pred[:, 1:]], dim=1)
        if graph is None:
            return ModelOutput(pred, g, h0, (), ())
        return ModelOutput(pred, g, h0, graph.attention, graph.embeddings)


class HopwiseSTGNN(STGNN):
    """STGNN subclass feeding ``[h0 || h1 || h2]`` at the origin step into ``HopwiseMLPDecoder``."""

    def forward(
        self,
        x: Tensor,
        edge_index: Tensor,
        edge_type: Tensor,
        linear_terms: Tensor | None = None,
        *,
        decoder_zero: bool = False,
        permute_last_attention: bool = False,
    ) -> ModelOutput:
        if int(self.target_index.max()) >= x.shape[2]:
            raise ValueError("target_nodes refers to a node outside the panel")
        h0 = self.encoder(x)
        origin = h0.shape[1] - 1
        graph: RGATOutput | None
        if self.zero_graph:
            graph = None
            zeros = torch.zeros_like(h0[:, origin])
            z = torch.cat([h0[:, origin], zeros, zeros], dim=-1)
        else:
            present = node_present_by_step(x[..., OBSERVED])
            if permute_last_attention:
                if isinstance(self.rgat, CrossRelationStack):
                    graph = self.rgat(h0, edge_index, edge_type, present, permute_last_attention=True)
                else:
                    graph = _forward_v1_rgat_permuted(self.rgat, h0, edge_index, edge_type, present)
            else:
                graph = self.rgat(h0, edge_index, edge_type, present)
            z = torch.cat([h0[:, origin], graph.embeddings[0][:, origin], graph.embeddings[1][:, origin]], dim=-1)
        g = self.decoder(z)
        if decoder_zero:
            g = torch.zeros_like(g)
        pred = self.target_mean + self.target_scale * g[:, self.target_index]
        if linear_terms is not None:
            if tuple(linear_terms.shape) != (x.shape[0],):
                raise ValueError("linear_terms must have shape [batch]")
            pred = torch.cat([pred[:, :1] + linear_terms[:, None], pred[:, 1:]], dim=1)
        if graph is None:
            return ModelOutput(pred, g, h0, (), ())
        return ModelOutput(pred, g, h0, graph.attention, graph.embeddings)


def _forward_v1_rgat_permuted(
    rgat: RGATStack,
    h0: Tensor,
    edge_index: Tensor,
    edge_type: Tensor,
    node_present: Tensor | None,
) -> RGATOutput:
    """Run a v1 ``RGATStack`` with cyclic attention permutation on its final layer."""
    h = h0
    attention: list[Tensor] = []
    embeddings: list[Tensor] = []
    last = len(rgat.layers) - 1
    for depth, raw_layer in enumerate(rgat.layers):
        layer = cast(RelationalGraphAttention, raw_layer)
        inp = rgat.dropout(h)
        if depth < last:
            h, alpha = layer(inp, edge_index, edge_type, node_present)
            h = functional.elu(h)
        else:
            batch, time, nodes, features = inp.shape
            _check_graph(edge_index, edge_type, nodes, layer.num_relations)
            source, target = edge_index[0], edge_index[1]
            flat = inp.reshape(batch * time, nodes, features)
            projected = torch.einsum("mnf,rfo->mrno", flat, layer.weight)
            sends = (projected * layer.attn_src[:, None, :]).sum(-1)
            receives = (projected * layer.attn_dst[:, None, :]).sum(-1)
            score = functional.leaky_relu(
                sends[:, edge_type, source] + receives[:, edge_type, target],
                layer.negative_slope,
            )
            live: Tensor | None = None
            if node_present is not None:
                present = node_present.reshape(batch * time, nodes)
                live = present[:, source] & present[:, target]
                score = score.masked_fill(~live, float("-inf"))
            group = target.to(torch.int64) * layer.num_relations + edge_type.to(torch.int64)
            attn_flat = _cyclic_shift_attention(
                _group_softmax(score, group, nodes * layer.num_relations), group, live
            )
            weighted = layer.dropout(attn_flat).unsqueeze(-1) * projected[:, edge_type, source]
            out = layer.root(flat).index_add(1, target, weighted)
            h = out.reshape(batch, time, nodes, -1)
            alpha = attn_flat.reshape(batch, time, -1)
        attention.append(alpha)
        embeddings.append(h)
    return RGATOutput(h, tuple(attention), tuple(embeddings))


class A3STGNN(STGNN):
    """Generalised STGNN supporting all Amendment A3 factors while staying bit-identical to v1 at defaults."""

    node_embedding: nn.Parameter | None

    def __init__(
        self,
        encoder: CausalTCN,
        rgat: RGATStack,
        decoder: MLPDecoder,
        target_nodes: Sequence[int],
        scale: TargetScale,
        *,
        zero_graph: bool = False,
        graph_hidden: int = HIDDEN_WIDTH,
        hopwise: bool = False,
        revin: bool = False,
        node_embedding_shape: tuple[int, int] | None = None,
    ) -> None:
        super().__init__(encoder, rgat, decoder, target_nodes, scale, zero_graph=zero_graph)
        self.graph_hidden = graph_hidden
        self.hopwise = hopwise
        self.revin = revin
        if node_embedding_shape is not None:
            self.node_embedding = nn.Parameter(torch.zeros(node_embedding_shape, dtype=torch.float32))
        else:
            self.register_parameter("node_embedding", None)

    def _run_graph(
        self,
        h0: Tensor,
        edge_index: Tensor,
        edge_type: Tensor,
        present: Tensor,
        *,
        edge_attr: Tensor | None,
        edge_weight: Tensor | None,
        permute_last_attention: bool,
    ) -> RGATOutput | DirectLagOutput:
        if isinstance(self.rgat, (CrossRelationStack, DirectLagStack)):
            res: RGATOutput | DirectLagOutput = self.rgat(
                h0,
                edge_index,
                edge_type,
                present,
                edge_attr=edge_attr,
                edge_weight=edge_weight,
                permute_last_attention=permute_last_attention,
            )
            return res
        if permute_last_attention:
            return _forward_v1_rgat_permuted(self.rgat, h0, edge_index, edge_type, present)
        out: RGATOutput = self.rgat(h0, edge_index, edge_type, present)
        return out

    def forward(
        self,
        x: Tensor,
        edge_index: Tensor,
        edge_type: Tensor,
        linear_terms: Tensor | None = None,
        *,
        decoder_zero: bool = False,
        edge_attr: Tensor | None = None,
        edge_weight: Tensor | None = None,
        permute_last_attention: bool = False,
    ) -> ModelOutput:
        if int(self.target_index.max()) >= x.shape[2]:
            raise ValueError("target_nodes refers to a node outside the panel")
        # RN=r1 must not erase constant-1 OBSERVED channels before presence masking.
        present = node_present_by_step(x[..., OBSERVED])
        x_in = normalize_revin_channel_zero(x) if self.revin else x
        h0: Tensor = self.encoder(x_in)
        if self.node_embedding is not None:
            if int(self.node_embedding.shape[0]) != x.shape[2]:
                raise ValueError(
                    f"node_embedding expects {int(self.node_embedding.shape[0])} nodes, got {x.shape[2]}"
                )
            h0 = h0 + self.node_embedding[None, None, :, :]
        origin = h0.shape[1] - 1
        graph: RGATOutput | DirectLagOutput | None
        if self.zero_graph:
            graph = None
            zeros_d = torch.zeros(
                (h0.shape[0], h0.shape[2], self.graph_hidden), dtype=h0.dtype, device=h0.device
            )
            z = torch.cat([h0[:, origin], zeros_d, zeros_d], dim=-1) if self.hopwise else torch.cat(
                [h0[:, origin], zeros_d], dim=-1
            )
        else:
            graph = self._run_graph(
                h0,
                edge_index,
                edge_type,
                present,
                edge_attr=edge_attr,
                edge_weight=edge_weight,
                permute_last_attention=permute_last_attention,
            )
            if self.hopwise:
                z = torch.cat(
                    [h0[:, origin], graph.embeddings[0][:, origin], graph.embeddings[1][:, origin]],
                    dim=-1,
                )
            else:
                z = torch.cat([h0[:, origin], graph.h[:, origin]], dim=-1)
        g = self.decoder(z)
        if decoder_zero:
            g = torch.zeros_like(g)
        pred = self.target_mean + self.target_scale * g[:, self.target_index]
        if linear_terms is not None:
            if tuple(linear_terms.shape) != (x.shape[0],):
                raise ValueError("linear_terms must have shape [batch]")
            pred = torch.cat([pred[:, :1] + linear_terms[:, None], pred[:, 1:]], dim=1)
        if graph is None:
            return ModelOutput(pred, g, h0, (), ())
        return ModelOutput(pred, g, h0, graph.attention, graph.embeddings)


OUT_WEIGHT_DECAY: float = 1.0  # A0W: 10x WEIGHT_DECAY, fixed before any fit

VALID_REGISTRIES = frozenset({"architecture", "graph", "package"})
VALID_STATUSES = frozenset({"control", "candidate", "reference", "secondary", "exploratory"})
VALID_PC2_VARIANTS = frozenset({
    "standard",
    "gated_gamma",
    "dual_output",
    "frozen_head",
    "gated_c0",
    "zero_correction",
})

_ARCH_GENERATORS: tuple[str, ...] = ("known1hop", "twohop", "falseedge")
_GRAPH_GENERATORS: tuple[str, ...] = ("screened", "twohop")
_ALL_GENERATORS: tuple[str, ...] = ("known1hop", "twohop", "falseedge", "screened")
_PKG_CONTROLS: tuple[tuple[str, str], ...] = (
    ("known1hop", "A00"),
    ("twohop", "G00"),
    ("falseedge", "A00"),
    ("screened", "G00"),
)


@dataclass(frozen=True)
class CellSpec:
    """Specification of one light-graph cell."""

    name: str
    registry: str
    encoder: str
    readout: str
    attention: str
    tiers: str
    hidden: int
    generators: tuple[str, ...]
    control: str | tuple[tuple[str, str], ...] | None
    options: tuple[tuple[str, bool | int | float | str], ...] = ()
    status: str = "candidate"
    pc2_variant: str = "standard"
    base_cell: str | None = None

    def __post_init__(self) -> None:
        if self.registry not in VALID_REGISTRIES:
            raise ValueError(f"unknown registry {self.registry!r}")
        if self.status not in VALID_STATUSES:
            raise ValueError(f"unknown eligibility status {self.status!r}")
        if self.pc2_variant not in VALID_PC2_VARIANTS:
            raise ValueError(f"unknown pc2_variant {self.pc2_variant!r}")
        if self.tiers not in lgs.VALID_TIERS:
            raise ValueError(f"unknown tiers mode {self.tiers!r}")

    @property
    def has_network(self) -> bool:
        return self.base_cell is None and self.encoder != "none"

    def control_for(self, generator: str) -> str | None:
        if self.control is None or isinstance(self.control, str):
            return self.control
        mapping = dict(self.control)
        if generator not in mapping:
            raise ValueError(f"cell {self.name!r} has no control for generator {generator!r}")
        return mapping[generator]


# Full 29-ID registry in exact plan table order (13 architecture + 7 graph + 9 package).
REGISTRY: tuple[CellSpec, ...] = (
    # Architecture registry (13 cells)
    CellSpec("A00", "architecture", "tcn", "mlp", "v1", "single", 16, _ARCH_GENERATORS, None,
             status="control", pc2_variant="standard"),
    CellSpec("A0M", "architecture", "tcn", "mlp", "v1", "single", 16, _ARCH_GENERATORS, "A00",
             options=(("c_max", 1.0), ("xfit_folds", 5)), status="candidate", pc2_variant="gated_c0", base_cell="A00"),
    CellSpec("A0R", "architecture", "tcn", "mlp", "v1", "single", 16, _ARCH_GENERATORS, "A00",
             options=(("c_max", 3.0), ("xfit_folds", 5), ("xfit_source", "A0M")),
             status="candidate", pc2_variant="gated_c0", base_cell="A00"),
    CellSpec("A0W", "architecture", "tcn", "mlp", "v1", "single", 16, _ARCH_GENERATORS, "A00",
             options=(("out_weight_decay", OUT_WEIGHT_DECAY),), status="candidate", pc2_variant="standard"),
    CellSpec("A0S", "architecture", "sign_tcn", "mlp", "v1", "single", 16, _ARCH_GENERATORS, "A00",
             status="candidate", pc2_variant="standard"),
    CellSpec("A0H", "architecture", "tcn", "hopwise_mlp", "v1", "single", 16, _ARCH_GENERATORS, "A00",
             status="candidate", pc2_variant="standard"),
    CellSpec("A10", "architecture", "linear6", "mlp", "v1", "single", 16, _ARCH_GENERATORS, "A00",
             status="candidate", pc2_variant="standard"),
    CellSpec("A01", "architecture", "tcn", "linear", "v1", "single", 16, _ARCH_GENERATORS, "A00",
             status="candidate", pc2_variant="standard"),
    CellSpec("A11", "architecture", "linear6", "linear", "v1", "single", 16, _ARCH_GENERATORS, "A00",
             status="candidate", pc2_variant="standard"),
    CellSpec("A11v", "architecture", "linear1", "linear", "v1", "single", 16, _ARCH_GENERATORS, "A00",
             status="candidate", pc2_variant="standard"),
    CellSpec("A11g", "architecture", "linear6", "gated_linear", "v1", "single", 16, _ARCH_GENERATORS, "A00",
             options=(("gamma_no_decay", True),), status="candidate", pc2_variant="gated_gamma"),
    CellSpec("A1M", "architecture", "linear6", "linear", "v1", "single", 16, _ARCH_GENERATORS, "A00",
             options=(("c_max", 1.0), ("xfit_folds", 5)), status="candidate", pc2_variant="gated_c0", base_cell="A11"),
    CellSpec("R1", "architecture", "none", "ridge_loocv", "none", "single", 0, _ARCH_GENERATORS, "A00",
             options=(("c_max", 1.0), ("xfit_folds", 5)), status="reference", pc2_variant="zero_correction"),
    # Graph registry (7 cells)
    CellSpec("G00", "graph", "tcn", "mlp", "v1", "core", 16, _GRAPH_GENERATORS, None,
             status="control", pc2_variant="standard"),
    CellSpec("Gq10", "graph", "tcn", "mlp", "v1", "merged10", 16, ("screened",), "G00",
             status="candidate", pc2_variant="standard"),
    CellSpec("G20", "graph", "tcn", "mlp", "v1", "merged20", 16, _GRAPH_GENERATORS, "G00",
             status="candidate", pc2_variant="standard"),
    CellSpec("G10", "graph", "tcn", "mlp", "v1", "two", 16, _GRAPH_GENERATORS, "G00",
             status="candidate", pc2_variant="standard"),
    CellSpec("G1X", "graph", "tcn", "mlp", "cross_no_abstain", "two", 16, _GRAPH_GENERATORS, "G00",
             status="candidate", pc2_variant="standard"),
    CellSpec("G01", "graph", "tcn", "mlp", "cross_abstain", "core", 16, _GRAPH_GENERATORS, "G00",
             status="candidate", pc2_variant="standard"),
    CellSpec("G11", "graph", "tcn", "mlp", "cross_abstain", "two", 16, _GRAPH_GENERATORS, "G00",
             status="candidate", pc2_variant="standard"),
    # Package registry (2 primary + 7 secondary)
    CellSpec("P11", "package", "linear6", "linear", "cross_abstain", "two", 16, _ALL_GENERATORS, _PKG_CONTROLS,
             status="candidate", pc2_variant="standard"),
    CellSpec("PL0", "package", "linear6", "linear", "v1", "core", 16, _GRAPH_GENERATORS, "G00",
             status="candidate", pc2_variant="standard"),
    CellSpec("S-d32", "package", "linear6", "linear", "cross_abstain", "two", 32, _ALL_GENERATORS, _PKG_CONTROLS,
             status="secondary", pc2_variant="standard"),
    CellSpec("S-h2", "package", "linear6", "linear", "cross_abstain", "two", 16, _ALL_GENERATORS, _PKG_CONTROLS,
             options=(("heads", 2),), status="secondary", pc2_variant="standard"),
    CellSpec("S-b2", "package", "linear6", "linear", "cross_abstain", "two", 16, _ALL_GENERATORS, _PKG_CONTROLS,
             options=(("num_bases", 2),), status="secondary", pc2_variant="standard"),
    CellSpec("S-ea", "package", "linear6", "linear", "cross_abstain", "two", 16, ("screened",), "G00",
             options=(("edge_dim", 2),), status="secondary", pc2_variant="standard"),
    CellSpec("S-direct", "package", "direct_lags", "linear", "cross_abstain", "two", 16, _ALL_GENERATORS, _PKG_CONTROLS,
             status="secondary", pc2_variant="standard"),
    CellSpec("S-anchor", "package", "linear6", "linear", "cross_abstain", "two", 16, _ALL_GENERATORS, _PKG_CONTROLS,
             options=(("freeze_head", True),), status="secondary", pc2_variant="frozen_head"),
    CellSpec("S-mlp", "package", "linear6", "residual_mlp", "cross_abstain", "two", 16, _ALL_GENERATORS, _PKG_CONTROLS,
             status="secondary", pc2_variant="dual_output"),
)

_REGISTRY_BY_NAME: MappingProxyType[str, CellSpec] = MappingProxyType({spec.name: spec for spec in REGISTRY})

# Amendment A3 factor table (Section 3; first level of every factor is v1).
A3_FACTORS: MappingProxyType[str, tuple[str, ...]] = MappingProxyType({
    "E": ("tcn", "stc", "l6", "l1", "dir", "har"),
    "R": ("mlp", "lin", "gam", "hop", "rml"),
    "S": ("s0", "xs", "xr", "w1", "w10", "w100"),
    "G": ("c", "q", "m", "t", "none", "zero", "true", "rand", "k2", "k3", "rk2", "rk3"),
    "N": ("pr", "x"),
    "AB": ("a0", "a1"),
    "SC": ("gat", "mean", "gv2", "sig"),
    "D": ("d16", "d24", "d32"),
    "H": ("h1", "h2c", "h2a", "h2g"),
    "B": ("b0", "b2"),
    "EA": ("e0", "e1"),
    "EW": ("u0", "u1"),
    "AN": ("jnt", "frz", "rfz", "rjt"),
    "NE": ("n0", "n1"),
    "I": ("z", "i3"),
    "TC": ("t0", "t1"),
    "W": ("p0", "p10", "p30"),
    "RN": ("r0", "r1"),
})
A3_FACTOR_ORDER: tuple[str, ...] = tuple(A3_FACTORS)
A3_V1_FACTORS: MappingProxyType[str, str] = MappingProxyType({k: v[0] for k, v in A3_FACTORS.items()})
A3_P11_FACTORS: MappingProxyType[str, str] = MappingProxyType({
    **A3_V1_FACTORS,
    "E": "l6",
    "R": "lin",
    "G": "t",
    "N": "x",
    "AB": "a1",
})
A3_GRAPH_INERT: MappingProxyType[str, str] = MappingProxyType({
    "N": "pr",
    "AB": "a0",
    "SC": "gat",
    "H": "h1",
    "B": "b0",
    "EA": "e0",
    "EW": "u0",
})
A3_SCREENED_LIKE: tuple[str, ...] = ("screened", "nonlin")
A3_RANDOM_EDGES: tuple[str, ...] = ("rand", "rk2", "rk3")

_E_TO_ENCODER: MappingProxyType[str, str] = MappingProxyType({
    "tcn": "tcn",
    "stc": "sign_tcn",
    "l6": "linear6",
    "l1": "linear1",
    "dir": "direct_lags",
    "har": "har",
})
_R_TO_READOUT: MappingProxyType[str, str] = MappingProxyType({
    "mlp": "mlp",
    "lin": "linear",
    "gam": "gated_linear",
    "hop": "hopwise_mlp",
    "rml": "residual_mlp",
})
_D_TO_HIDDEN: MappingProxyType[str, int] = MappingProxyType({"d16": 16, "d24": 24, "d32": 32})
_S_TO_OUT_WD: MappingProxyType[str, float] = MappingProxyType({"w1": 1.0, "w10": 10.0, "w100": 100.0})
_W_TO_GRAPH_WD: MappingProxyType[str, float] = MappingProxyType({"p0": 0.1, "p10": 10.0, "p30": 30.0})
_G_TO_TIERS: MappingProxyType[str, str] = MappingProxyType({
    "c": "core",
    "q": "merged10",
    "m": "merged20",
    "t": "two",
})
_SCREENED_ONLY_G = frozenset({"q", "k2", "k3", "rk2", "rk3"})
_TWO_REL_TOKENS = frozenset({"t", "t|NC1", "t|NC2", "fold:2rel"})


def _validate_factors(factors: Mapping[str, str]) -> dict[str, str]:
    missing = set(A3_FACTOR_ORDER) - set(factors)
    extra = set(factors) - set(A3_FACTOR_ORDER)
    if missing or extra:
        raise ValueError(f"factor dict mismatch: missing={sorted(missing)}, extra={sorted(extra)}")
    out: dict[str, str] = {}
    for key in A3_FACTOR_ORDER:
        val = factors[key]
        if val not in A3_FACTORS[key]:
            raise ValueError(f"invalid level {val!r} for factor {key!r}; expected one of {A3_FACTORS[key]}")
        out[key] = val
    return out


def canon_factors(factors: Mapping[str, str]) -> dict[str, str]:
    """Apply Amendment A3 definitional collapse rules C1-C5 (generator-independent)."""
    c = _validate_factors(factors)
    if c["G"] in ("none", "zero"):
        c.update(A3_GRAPH_INERT)
        if c["G"] == "zero":
            c["TC"] = "t0"
    if c["G"] != "t":
        c["N"] = "pr"
        c["B"] = "b0"
    if c["SC"] == "sig":
        c["N"] = "pr"
        c["AB"] = "a0"
    if c["SC"] == "mean":
        c["AB"] = "a0"
        c["EA"] = "e0"
    if c["R"] == "gam":
        c["I"] = "z"
    return c


def collapsed_factors(factors: Mapping[str, str]) -> tuple[str, ...]:
    """Return factor names rewritten to base by C1-C5 (for ``level_not_run`` provenance)."""
    raw = _validate_factors(factors)
    can = canon_factors(raw)
    return tuple(key for key in A3_FACTOR_ORDER if raw[key] != can[key])


def factor_cell_id(factors: Mapping[str, str]) -> str:
    """Canonical ``X.<E>.<R>...`` cell ID for an Amendment A3 factor dict."""
    can = canon_factors(factors)
    return "X." + ".".join(can[k] for k in A3_FACTOR_ORDER)


def _edge_token_single_target(generator: str, regime: str, g: str, b2: bool, cut: str | None) -> str | None:
    if g in _SCREENED_ONLY_G:
        return None
    if g == "true":
        if regime == "noise":
            return "none"
        return "fold" if generator == "known1hop" else "nbr_only"
    if g == "rand":
        return "rand"
    if cut == "NC1":
        return "none"
    return "fold:2rel" if (g == "t" and b2) else "fold"


def _edge_token_twohop(regime: str, g: str, cut: str | None) -> str | None:
    if g in _SCREENED_ONLY_G:
        return None
    if g == "true":
        return "none" if regime == "noise" else "true"
    if g == "rand":
        return "rand"
    return f"{g}|{cut}" if cut else g


def edge_token(
    generator: str,
    regime: str,
    g: str,
    b2: bool,
    cut: str | None = None,
) -> str | None:
    """Edge-set token actually fitted on ``(generator, regime)``; ``None`` if not applicable."""
    if g not in A3_FACTORS["G"]:
        raise ValueError(f"unknown edge-set level {g!r}")
    if g in ("zero", "none"):
        return g
    if generator in ("known1hop", "falseedge"):
        return _edge_token_single_target(generator, regime, g, b2, cut)
    if generator == "twohop":
        return _edge_token_twohop(regime, g, cut)
    if generator in A3_SCREENED_LIKE:
        return "none" if (g == "true" and regime == "noise") else g
    raise ValueError(f"unknown generator {generator!r}")


def unit_config(
    factors: Mapping[str, str],
    generator: str,
    tok: str,
    *,
    i3_at_b2: bool = False,
) -> dict[str, str]:
    """Effective-level unit config matching ``a3_count.unit_cfg`` (``S=xr -> xs``; base-fit key uses ``fit_unit_config``)."""
    u = canon_factors(factors)
    u.pop("G")
    if u["S"] == "xr":
        u["S"] = "xs"
    if tok in ("zero", "none"):
        u.update(A3_GRAPH_INERT)
        if tok == "zero":
            u["TC"] = "t0"
    if generator not in A3_SCREENED_LIKE:
        u["EA"] = "e0"
        u["EW"] = "u0"
    if tok not in _TWO_REL_TOKENS or tok in ("fold", "fold:2rel"):
        # Identity I1: one non-empty relation makes cross-relation softmax identical to per-relation.
        u["N"] = "pr"
    i3_tok = tok == "fold" or (i3_at_b2 and tok == "fold:2rel")
    if generator == "known1hop" and i3_tok and u["AB"] == "a0" and u["SC"] in ("gat", "mean", "gv2"):
        # Identity I3: one live in-edge with no abstain yields weight 1 under gat, mean, and gv2.
        u["SC"] = "gat"
    return u


def fit_unit_config(
    factors: Mapping[str, str],
    generator: str,
    tok: str,
    *,
    i3_at_b2: bool = False,
) -> dict[str, str]:
    """Model config used in full and inner fit keys (Section 5: ``S in {xs, xr} -> s0``)."""
    u = unit_config(factors, generator, tok, i3_at_b2=i3_at_b2)
    if u["S"] == "xs":
        u["S"] = "s0"
    return u


def _config_str(u: Mapping[str, str]) -> str:
    return ".".join(u[k] for k in A3_FACTOR_ORDER if k != "G")


def cell_fit_keys(
    factors: Mapping[str, str],
    generator: str,
    regime: str,
    *,
    bsize: int = syn.B,
    cuts: Sequence[str] = (),
    i3_at_b2: bool = False,
) -> tuple[list[tuple[int, str, str, str, str, str, int, int]], list[tuple[int, str, str, str, str, str, int, int]]] | None:
    """Return ``(own, required)`` Section 5 fit keys for a cell on ``(generator, regime)``, or ``None`` if n/a."""
    c = canon_factors(factors)
    tok = edge_token(generator, regime, c["G"], c["B"] == "b2")
    if tok is None:
        return None
    u_eff = unit_config(c, generator, tok, i3_at_b2=i3_at_b2)
    base_cfg = _config_str(fit_unit_config(c, generator, tok, i3_at_b2=i3_at_b2))
    draws = range(3) if c["G"] in A3_RANDOM_EDGES else (0,)
    own: list[tuple[int, str, str, str, str, str, int, int]] = []
    req: list[tuple[int, str, str, str, str, str, int, int]] = []
    if u_eff["S"] == "xs":
        own.extend((bsize, generator, regime, "inner", base_cfg, tok, d, k) for d in draws for k in range(5))
        req.extend((bsize, generator, regime, "full", base_cfg, tok, d, -1) for d in draws)
    else:
        own.extend((bsize, generator, regime, "full", base_cfg, tok, d, -1) for d in draws)
    for cut in cuts:
        ct = edge_token(generator, regime, c["G"], c["B"] == "b2", cut)
        if ct is not None:
            cut_cfg = _config_str(fit_unit_config(c, generator, ct, i3_at_b2=i3_at_b2))
            req.append((bsize, generator, regime, "full", cut_cfg, ct, 0, -1))
    return own, req


def _graph_options_from_factors(c: Mapping[str, str]) -> list[tuple[str, bool | int | float | str]]:
    opts: list[tuple[str, bool | int | float | str]] = [("edge_set", c["G"])]
    if c["G"] == "zero":
        opts.append(("zero_graph", True))
    if c["N"] != "pr":
        opts.append(("normalisation", c["N"]))
    if c["SC"] != "gat":
        opts.append(("scoring", c["SC"]))
    if c["H"] != "h1":
        opts.append(("head_mode", c["H"]))
        if c["H"] == "h2c":
            opts.append(("heads", 2))
    if c["B"] == "b2":
        opts.append(("num_bases", 2))
    if c["EA"] == "e1":
        opts.append(("edge_dim", 2))
    if c["EW"] == "u1":
        opts.append(("use_edge_weights", True))
    if c["TC"] == "t1":
        opts.append(("temporal_conv", True))
    return opts


def _options_from_factors(c: Mapping[str, str]) -> list[tuple[str, bool | int | float | str]]:
    opts = _graph_options_from_factors(c)
    if c["S"] in ("xs", "xr"):
        opts.extend((("shrink", c["S"]), ("c_max", 1.0 if c["S"] == "xs" else 3.0), ("xfit_folds", 5)))
    elif c["S"] in _S_TO_OUT_WD:
        opts.append(("out_weight_decay", _S_TO_OUT_WD[c["S"]]))
    if c["R"] == "gam" and c["S"] not in _S_TO_OUT_WD:
        opts.append(("gamma_no_decay", True))
    if c["AN"] != "jnt":
        opts.append(("anchor", c["AN"]))
        if c["AN"] in ("frz", "rfz"):
            opts.append(("freeze_head", True))
    if c["NE"] == "n1":
        opts.append(("node_embedding", True))
    if c["I"] == "i3":
        opts.append(("readout_init", "i3"))
    if c["W"] != "p0":
        opts.append(("graph_weight_decay", _W_TO_GRAPH_WD[c["W"]]))
    if c["RN"] == "r1":
        opts.append(("revin", True))
    return opts


def cell_spec_from_factors(
    factors: Mapping[str, str],
    *,
    name: str | None = None,
    canonicalize: bool = True,
    generators: tuple[str, ...] = (*_ALL_GENERATORS, "nonlin"),
    status: str = "exploratory",
) -> CellSpec:
    """Build a ``CellSpec`` from an Amendment A3 18-factor mapping."""
    c = canon_factors(factors) if canonicalize else _validate_factors(factors)
    opts = _options_from_factors(c)
    is_v1_graph = (
        c["N"] == "pr"
        and c["AB"] == "a0"
        and c["SC"] == "gat"
        and c["H"] == "h1"
        and c["B"] == "b0"
        and c["EA"] == "e0"
        and c["EW"] == "u0"
        and c["TC"] == "t0"
    )
    if is_v1_graph:
        attention = "v1"
    else:
        attention = "cross_abstain" if c["AB"] == "a1" else "cross_no_abstain"
        if c["N"] == "pr":
            opts.append(("normalisation", "pr"))
    if c["AN"] in ("frz", "rfz"):
        pc2_variant = "frozen_head"
    elif c["R"] == "gam":
        pc2_variant = "gated_gamma"
    elif c["R"] == "rml":
        pc2_variant = "dual_output"
    elif c["S"] in ("xs", "xr"):
        pc2_variant = "gated_c0"
    else:
        pc2_variant = "standard"
    cell_name = name if name is not None else ("X." + ".".join(c[k] for k in A3_FACTOR_ORDER))
    return CellSpec(
        name=cell_name,
        registry="package",
        encoder=_E_TO_ENCODER[c["E"]],
        readout=_R_TO_READOUT[c["R"]],
        attention=attention,
        tiers=_G_TO_TIERS.get(c["G"], "single"),
        hidden=_D_TO_HIDDEN[c["D"]],
        generators=generators,
        control=None,
        options=tuple(opts),
        status=status,
        pc2_variant=pc2_variant,
    )


def cell_spec(name: str) -> CellSpec:
    if name not in _REGISTRY_BY_NAME:
        raise KeyError(f"unknown cell {name!r}")
    return _REGISTRY_BY_NAME[name]


def registry_sha256(registry: Sequence[CellSpec] = REGISTRY) -> str:
    """Stable SHA-256 digest over the registry's canonical JSON representation."""
    payload = [asdict(spec) for spec in registry]
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


def _copy_matching_tensors(dst: nn.Module, src: nn.Module) -> None:
    src_state = src.state_dict()
    dst_state = dst.state_dict()
    with torch.no_grad():
        for name, dst_tensor in dst_state.items():
            src_tensor = src_state.get(name)
            if src_tensor is not None and src_tensor.shape == dst_tensor.shape:
                dst_tensor.copy_(src_tensor)


def _build_encoder(
    spec: CellSpec, seed: int, v1_encoder: CausalTCN, cfg: syn.FitConfig, x_train: Tensor
) -> nn.Module:
    if spec.encoder == "tcn" and spec.hidden == cfg.hidden:
        return v1_encoder
    opts = dict(spec.options)
    if spec.encoder == "direct_lags":
        # RN=r1 already standardises channel 0 per window before the encoder; keeping from_train would
        # rescale constant windows and double-standardise, so RN=r1 uses the bare ValueLagExtractor.
        return ValueLagExtractor(syn.HORIZON) if opts.get("revin", False) else ValueLagExtractor.from_train(
            syn.HORIZON, x_train
        )
    torch.manual_seed(lgs.stream_seed(f"encoder:{spec.encoder}:{spec.hidden}", seed))
    if spec.encoder == "tcn":
        enc: nn.Module = CausalTCN(syn.FEATURES, syn.HORIZON, spec.hidden)
        _copy_matching_tensors(enc, v1_encoder)
    elif spec.encoder == "sign_tcn":
        enc = SignPreservingTCN(syn.FEATURES, syn.HORIZON, spec.hidden)
        _copy_matching_tensors(enc, v1_encoder)
    elif spec.encoder == "linear6":
        enc = CausalLinearLagEncoder(syn.FEATURES, syn.HORIZON, spec.hidden)
    elif spec.encoder == "linear1":
        enc = CausalLinearLagEncoder(1, syn.HORIZON, spec.hidden)
    elif spec.encoder == "har":
        enc = HARLagEncoder(syn.FEATURES, spec.hidden)
    else:
        raise ValueError(f"unsupported encoder {spec.encoder!r}")
    return enc


def _rgat_stream_tag(
    spec: CellSpec,
    *,
    heads: int,
    head_mode: str | None,
    num_bases: int | None,
    edge_dim: int,
    temporal_conv: bool,
) -> str:
    # Keep T1 stream tags exact; map cross_no_abstain to v1 only when no T1 non-16 cell uses it.
    attn_tag = "cross_abstain" if spec.attention == "cross_abstain" else "v1"
    if spec.attention == "cross_no_abstain" and spec.name in _REGISTRY_BY_NAME:
        attn_tag = spec.attention
    tag = f"rgat:{spec.encoder}:{attn_tag}:{spec.hidden}:h{heads}:b{num_bases}:e{edge_dim}"
    if head_mode in ("h2a", "h2g"):
        tag = f"{tag}:hm{head_mode}"
    if temporal_conv:
        tag = f"{tag}:tc1"
    return tag


def _pair_uncopied_roots(
    rgat: nn.Module, spec: CellSpec, seed: int, cfg: syn.FitConfig
) -> None:
    """Pair uncopied ``root`` weights across aliases while preserving ``S-d32`` and ``S-direct`` T1 streams."""
    ref_tag = f"rgat:{spec.encoder}:cross_abstain:{spec.hidden}:h1:bNone:e0"
    torch.manual_seed(lgs.stream_seed(ref_tag, seed))
    if spec.encoder == "direct_lags":
        lags = receptive_field(KERNEL_SIZE, dilations_for_horizon(syn.HORIZON))
        ref_rgat: nn.Module = DirectLagStack(lags=lags, hidden=spec.hidden, dropout=cfg.dropout, abstain=True)
    else:
        ref_rgat = CrossRelationStack(spec.hidden, dropout=cfg.dropout, abstain=True)
    dst_layers = cast(nn.ModuleList, rgat.layers)
    ref_layers = cast(nn.ModuleList, ref_rgat.layers)
    with torch.no_grad():
        for raw_dst, raw_ref in zip(dst_layers, ref_layers, strict=True):
            dst_root = cast(nn.Linear, raw_dst.root)
            ref_root = cast(nn.Linear, raw_ref.root)
            # Only replace root tensors that v1_rgat (hidden x hidden) could not copy.
            if tuple(dst_root.weight.shape) != (cfg.hidden, cfg.hidden):
                dst_root.weight.copy_(ref_root.weight)
            if tuple(dst_root.bias.shape) != (cfg.hidden,):
                dst_root.bias.copy_(ref_root.bias)


def _build_rgat(spec: CellSpec, seed: int, v1_rgat: RGATStack, cfg: syn.FitConfig) -> nn.Module:
    opts = dict(spec.options)
    heads = int(opts.get("heads", 1))
    head_mode_raw = opts.get("head_mode")
    head_mode = None if head_mode_raw is None else str(head_mode_raw)
    num_bases_raw = opts.get("num_bases")
    num_bases = None if num_bases_raw is None else int(num_bases_raw)
    edge_dim = int(opts.get("edge_dim", 0))
    normalisation = str(opts.get("normalisation", "pr" if spec.attention == "v1" else "x"))
    scoring = str(opts.get("scoring", "gat"))
    use_edge_weights = bool(opts.get("use_edge_weights", False))
    temporal_conv = bool(opts.get("temporal_conv", False))
    is_plain_v1 = (
        spec.attention == "v1"
        and spec.encoder != "direct_lags"
        and heads == 1
        and head_mode in (None, "h1")
        and num_bases is None
        and edge_dim == 0
        and normalisation == "pr"
        and scoring == "gat"
        and not use_edge_weights
        and not temporal_conv
    )
    if is_plain_v1 and spec.hidden == cfg.hidden:
        return v1_rgat
    stream_tag = _rgat_stream_tag(
        spec,
        heads=heads,
        head_mode=head_mode,
        num_bases=num_bases,
        edge_dim=edge_dim,
        temporal_conv=temporal_conv,
    )
    torch.manual_seed(lgs.stream_seed(stream_tag, seed))
    if spec.encoder == "direct_lags":
        lags = receptive_field(KERNEL_SIZE, dilations_for_horizon(syn.HORIZON))
        rgat: nn.Module = DirectLagStack(
            lags=lags,
            hidden=spec.hidden,
            dropout=cfg.dropout,
            abstain=spec.attention == "cross_abstain",
            heads=heads,
            num_bases=num_bases,
            edge_dim=edge_dim,
            normalisation=normalisation,
            scoring=scoring,
            head_mode=head_mode,
            use_edge_weights=use_edge_weights,
            temporal_conv=temporal_conv,
        )
    elif is_plain_v1:
        rgat = RGATStack(spec.hidden, dropout=cfg.dropout)
    elif spec.attention in ("cross_no_abstain", "cross_abstain"):
        rgat = CrossRelationStack(
            spec.hidden,
            dropout=cfg.dropout,
            abstain=spec.attention == "cross_abstain",
            heads=heads,
            num_bases=num_bases,
            edge_dim=edge_dim,
            normalisation=normalisation,
            scoring=scoring,
            head_mode=head_mode,
            use_edge_weights=use_edge_weights,
            temporal_conv=temporal_conv,
        )
    else:
        raise ValueError(f"unsupported attention {spec.attention!r}")
    _copy_matching_tensors(rgat, v1_rgat)
    if num_bases is None and (spec.hidden != cfg.hidden or spec.encoder == "direct_lags"):
        _pair_uncopied_roots(rgat, spec, seed, cfg)
    return rgat


def _build_readout(spec: CellSpec, seed: int, v1_decoder: MLPDecoder, cfg: syn.FitConfig) -> nn.Module:
    opts = dict(spec.options)
    readout_init = str(opts.get("readout_init", "z"))
    skip_width = (
        receptive_field(KERNEL_SIZE, dilations_for_horizon(syn.HORIZON))
        if spec.encoder == "direct_lags"
        else spec.hidden
    )
    if spec.readout == "mlp" and spec.hidden == cfg.hidden and skip_width == spec.hidden and readout_init == "z":
        return v1_decoder
    torch.manual_seed(lgs.stream_seed(f"readout:{spec.readout}:{spec.hidden}", seed))
    dec: nn.Module
    if spec.readout == "mlp":
        dec = (
            MLPDecoder(spec.hidden, dropout=cfg.dropout)
            if skip_width == spec.hidden
            else FlexMLPDecoder(skip_width + spec.hidden, spec.hidden, dropout=cfg.dropout)
        )
        _copy_matching_tensors(dec, v1_decoder)
    elif spec.readout == "hopwise_mlp":
        in_width = None if skip_width == spec.hidden else skip_width + 2 * spec.hidden
        dec = HopwiseMLPDecoder(spec.hidden, dropout=cfg.dropout, in_width=in_width)
        _copy_matching_tensors(dec, v1_decoder)
    elif spec.readout == "linear":
        dec = LinearReadout(skip_width + spec.hidden)
    elif spec.readout == "gated_linear":
        dec = GatedLinearReadout(skip_width + spec.hidden)
    elif spec.readout == "residual_mlp":
        in_width = None if skip_width == spec.hidden else skip_width + spec.hidden
        res = ResidualMLPReadout(spec.hidden, dropout=cfg.dropout, in_width=in_width)
        _copy_matching_tensors(res.mlp, v1_decoder)
        dec = res
    else:
        raise ValueError(f"unsupported readout {spec.readout!r}")
    if readout_init != "z":
        torch.manual_seed(lgs.stream_seed(f"readout_init:{readout_init}:{spec.readout}:{spec.hidden}", seed))
        apply_readout_init(dec, readout_init)
    return dec


def _apply_ridge_anchor(head: ArHead, fold: lgs.GraphFold) -> None:
    """Initialise ``head.linear`` from pinned ``fit_ridge_loocv`` on the fold's training rows."""
    mu = float(fold.y_train.mean())
    fit = leak.fit_ridge_loocv(fold.f_train, fold.y_train - mu, fold.f_train[:1])
    raw_w = np.where(fit.x_std > 0.0, fit.slopes / fit.x_std, 0.0)
    raw_b = fit.intercept - float(np.dot(raw_w, fit.x_mean))
    with torch.no_grad():
        head.linear.weight.copy_(torch.tensor(raw_w, dtype=head.linear.weight.dtype).unsqueeze(0))
        head.linear.bias.fill_(raw_b)


def _needs_a3_stgnn(spec: CellSpec, opts: Mapping[str, bool | int | float | str]) -> bool:
    if spec.name not in _REGISTRY_BY_NAME:
        return True
    return any(
        opts.get(key)
        for key in ("zero_graph", "revin", "node_embedding", "use_edge_weights", "temporal_conv")
    )


def build_cell(
    spec: CellSpec,
    fold: lgs.GraphFold,
    seed: int,
    cfg: syn.FitConfig = syn.DEFAULT_FIT_CONFIG,
) -> tuple[STGNN, ArHead, TargetScale]:
    """Build a cell with d066-paired v1 initialisation and restored post-init RNG state ``S``."""
    if not spec.has_network:
        if spec.base_cell is not None:
            raise ValueError(
                f"cell {spec.name!r} has no network of its own; build its base cell {spec.base_cell!r}"
            )
        raise ValueError(f"cell {spec.name!r} is closed-form and has no neural network to build")

    torch.manual_seed(seed)
    head = syn.build_head(cast(syn.Fold, fold))
    y = torch.tensor(fold.y_train, dtype=torch.float32)[:, None]
    scale = fit_target_scale(y[:, 0], list(range(len(y))))
    # Follow d066_synthetic._fit_arm's exact construction order before recording RNG state S.
    v1_encoder = CausalTCN(syn.FEATURES, syn.HORIZON, cfg.hidden)
    v1_rgat = RGATStack(cfg.hidden, dropout=cfg.dropout)
    v1_decoder = MLPDecoder(cfg.hidden, dropout=cfg.dropout)
    saved_rng = torch.get_rng_state()

    try:
        encoder = _build_encoder(spec, seed, v1_encoder, cfg, fold.x_train)
        rgat = _build_rgat(spec, seed, v1_rgat, cfg)
        decoder = _build_readout(spec, seed, v1_decoder, cfg)
    finally:
        torch.set_rng_state(saved_rng)

    opts = dict(spec.options)
    anchor = str(opts.get("anchor", "frz" if opts.get("freeze_head", False) else "jnt"))
    if anchor in ("rfz", "rjt"):
        _apply_ridge_anchor(head, fold)
    if anchor in ("frz", "rfz") or bool(opts.get("freeze_head", False)):
        for param in head.parameters():
            param.requires_grad_(False)

    if _needs_a3_stgnn(spec, opts):
        h0_width = (
            receptive_field(KERNEL_SIZE, dilations_for_horizon(syn.HORIZON))
            if spec.encoder == "direct_lags"
            else spec.hidden
        )
        ne_shape = (int(fold.x_train.shape[2]), h0_width) if bool(opts.get("node_embedding", False)) else None
        model: STGNN = A3STGNN(
            cast(CausalTCN, encoder),
            cast(RGATStack, rgat),
            cast(MLPDecoder, decoder),
            [syn.CPI],
            scale,
            zero_graph=bool(opts.get("zero_graph", False)),
            graph_hidden=spec.hidden,
            hopwise=spec.readout == "hopwise_mlp",
            revin=bool(opts.get("revin", False)),
            node_embedding_shape=ne_shape,
        )
        return model, head, scale

    if spec.readout == "hopwise_mlp":
        model_cls: type[STGNN] = HopwiseSTGNN
    elif spec.encoder == "direct_lags":
        model_cls = DirectLagSTGNN
    elif int(opts.get("edge_dim", 0)) > 0:
        model_cls = EdgeAttrSTGNN
    else:
        # A3STGNN preserves STGNN state_dict and forward bit-for-bit while exposing permute_last_attention.
        model = A3STGNN(
            cast(CausalTCN, encoder),
            cast(RGATStack, rgat),
            cast(MLPDecoder, decoder),
            [syn.CPI],
            scale,
            graph_hidden=spec.hidden,
        )
        return model, head, scale
    model = model_cls(
        cast(CausalTCN, encoder),
        cast(RGATStack, rgat),
        cast(MLPDecoder, decoder),
        [syn.CPI],
        scale,
    )
    return model, head, scale


def _pop_named_param(
    groups: list[dict[str, object]], model: nn.Module, param_name: str
) -> nn.Parameter:
    params = dict(model.named_parameters())
    if param_name not in params:
        raise ValueError(f"model has no parameter named {param_name!r}")
    target = params[param_name]
    target_id = id(target)
    for group in groups:
        group_params = cast(list[nn.Parameter], group["params"])
        group["params"] = [p for p in group_params if id(p) != target_id]
    return target


def _out_decay_param_names(spec: CellSpec) -> tuple[str, ...]:
    if spec.readout == "residual_mlp":
        return ("decoder.linear.out.weight", "decoder.mlp.out.weight")
    if spec.readout == "gated_linear":
        return ("decoder.out.weight", "decoder.gamma")
    return ("decoder.out.weight",)


def cell_param_groups(
    spec: CellSpec,
    model: STGNN,
    head: ArHead,
    cfg: syn.FitConfig = syn.DEFAULT_FIT_CONFIG,
) -> list[dict[str, object]]:
    """Build AdamW parameter groups for ``spec``, applying cell-specific decay overrides."""
    opts = dict(spec.options)
    freeze_head = bool(opts.get("freeze_head", False)) or opts.get("anchor") in ("frz", "rfz")
    graph_wd = float(opts.get("graph_weight_decay", cfg.weight_decay))
    groups = training.param_groups(
        model,
        linear_heads=() if freeze_head else [head],
        lr=cfg.lr,
        weight_decay=graph_wd,
    )
    if "out_weight_decay" in opts:
        out_params = [_pop_named_param(groups, model, name) for name in _out_decay_param_names(spec)]
        groups.append({
            "params": out_params,
            "weight_decay": float(opts["out_weight_decay"]),
            "lr": cfg.lr,
        })
    elif opts.get("gamma_no_decay", False):
        gamma = _pop_named_param(groups, model, "decoder.gamma")
        cast(list[nn.Parameter], groups[1]["params"]).append(gamma)
    return groups


def make_cell_optimizer(
    spec: CellSpec,
    model: STGNN,
    head: ArHead,
    cfg: syn.FitConfig = syn.DEFAULT_FIT_CONFIG,
) -> torch.optim.AdamW:
    """Build the AdamW optimizer for ``spec`` from ``cell_param_groups``."""
    return torch.optim.AdamW(cell_param_groups(spec, model, head, cfg), lr=cfg.lr)
