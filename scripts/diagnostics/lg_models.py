"""Light-graph model components and draft cell registry for the synthetic comparison harness."""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
import sys
from types import MappingProxyType
from typing import cast

import torch
from torch import Tensor, nn
from torch.nn import functional

_THIS_DIR = Path(__file__).resolve().parent
PROJECT = _THIS_DIR.parents[1]
if str(PROJECT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT / "src"))
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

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
import d066_synthetic as syn  # noqa: E402
import lg_synthetic as lgs  # noqa: E402

__all__ = (
    "CausalLinearLagEncoder",
    "SignPreservingTCN",
    "LinearReadout",
    "GatedLinearReadout",
    "ResidualMLPReadout",
    "HopwiseMLPDecoder",
    "HopwiseSTGNN",
    "CrossRelationAttention",
    "CrossRelationStack",
    "VALID_REGISTRIES",
    "VALID_STATUSES",
    "VALID_PC2_VARIANTS",
    "PENDING_CONFIRMATION",
    "PENDING_STATUS",
    "CellSpec",
    "REGISTRY",
    "cell_spec",
    "registry_sha256",
    "build_cell",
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
            graph = self.rgat(h0, edge_index, edge_type, node_present_by_step(x[..., OBSERVED]))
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


VALID_REGISTRIES = frozenset({"architecture", "graph", "package"})
VALID_STATUSES = frozenset({"control", "candidate", "reference", "secondary"})
VALID_PC2_VARIANTS = frozenset({"standard", "gated_gamma", "dual_output", "gated_c0", "zero_correction"})

PENDING_CONFIRMATION: tuple[str, ...] = (
    "A0W",
    "S-h2",
    "S-b2",
    "S-ea",
    "S-direct",
    "S-anchor",
)

PENDING_STATUS: MappingProxyType[str, str] = MappingProxyType({
    "A0W": "candidate",
    "S-h2": "secondary",
    "S-b2": "secondary",
    "S-ea": "secondary",
    "S-direct": "secondary",
    "S-anchor": "secondary",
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
    """Draft specification of one light-graph cell."""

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


# Draft registry of the 23 built IDs in plan table order (the 6 PENDING_CONFIRMATION IDs are omitted).
REGISTRY: tuple[CellSpec, ...] = (
    # Architecture registry (12 built; A0W pending)
    CellSpec("A00", "architecture", "tcn", "mlp", "v1", "single", 16, _ARCH_GENERATORS, None,
             status="control", pc2_variant="standard"),
    CellSpec("A0M", "architecture", "tcn", "mlp", "v1", "single", 16, _ARCH_GENERATORS, "A00",
             options=(("c_max", 1.0), ("xfit_folds", 5)), status="candidate", pc2_variant="gated_c0", base_cell="A00"),
    CellSpec("A0R", "architecture", "tcn", "mlp", "v1", "single", 16, _ARCH_GENERATORS, "A00",
             options=(("c_max", 3.0), ("xfit_folds", 5), ("xfit_source", "A0M")),
             status="candidate", pc2_variant="gated_c0", base_cell="A00"),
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
    # Graph registry (7 built)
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
    # Package registry (4 built; S-h2, S-b2, S-ea, S-direct, S-anchor pending)
    CellSpec("P11", "package", "linear6", "linear", "cross_abstain", "two", 16, _ALL_GENERATORS, _PKG_CONTROLS,
             status="candidate", pc2_variant="standard"),
    CellSpec("PL0", "package", "linear6", "linear", "v1", "core", 16, _GRAPH_GENERATORS, "G00",
             status="candidate", pc2_variant="standard"),
    CellSpec("S-d32", "package", "linear6", "linear", "cross_abstain", "two", 32, _ALL_GENERATORS, _PKG_CONTROLS,
             status="secondary", pc2_variant="standard"),
    CellSpec("S-mlp", "package", "linear6", "residual_mlp", "cross_abstain", "two", 16, _ALL_GENERATORS, _PKG_CONTROLS,
             status="secondary", pc2_variant="dual_output"),
)

_REGISTRY_BY_NAME: MappingProxyType[str, CellSpec] = MappingProxyType({spec.name: spec for spec in REGISTRY})


def cell_spec(name: str) -> CellSpec:
    if name not in _REGISTRY_BY_NAME:
        raise KeyError(f"unknown cell {name!r}")
    return _REGISTRY_BY_NAME[name]


def registry_sha256(registry: Sequence[CellSpec] = REGISTRY) -> str:
    """Stable SHA-256 digest over the draft registry's canonical JSON representation."""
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


def _build_encoder(spec: CellSpec, seed: int, v1_encoder: CausalTCN, cfg: syn.FitConfig) -> nn.Module:
    if spec.encoder == "tcn" and spec.hidden == cfg.hidden:
        return v1_encoder
    torch.manual_seed(lgs.stream_seed(f"encoder:{spec.encoder}:{spec.hidden}", seed))
    if spec.encoder == "tcn":
        enc: nn.Module = CausalTCN(syn.FEATURES, syn.HORIZON, spec.hidden)
        _copy_matching_tensors(enc, v1_encoder)
        return enc
    if spec.encoder == "sign_tcn":
        enc = SignPreservingTCN(syn.FEATURES, syn.HORIZON, spec.hidden)
        _copy_matching_tensors(enc, v1_encoder)
        return enc
    if spec.encoder == "linear6":
        return CausalLinearLagEncoder(syn.FEATURES, syn.HORIZON, spec.hidden)
    if spec.encoder == "linear1":
        return CausalLinearLagEncoder(1, syn.HORIZON, spec.hidden)
    raise ValueError(f"unsupported encoder {spec.encoder!r}")


def _build_rgat(spec: CellSpec, seed: int, v1_rgat: RGATStack, cfg: syn.FitConfig) -> RGATStack:
    if spec.attention == "v1" and spec.hidden == cfg.hidden:
        return v1_rgat
    torch.manual_seed(lgs.stream_seed(f"rgat:{spec.attention}:{spec.hidden}", seed))
    if spec.attention == "v1":
        rgat: RGATStack = RGATStack(spec.hidden, dropout=cfg.dropout)
    elif spec.attention == "cross_no_abstain":
        rgat = CrossRelationStack(spec.hidden, dropout=cfg.dropout, abstain=False)
    elif spec.attention == "cross_abstain":
        rgat = CrossRelationStack(spec.hidden, dropout=cfg.dropout, abstain=True)
    else:
        raise ValueError(f"unsupported attention {spec.attention!r}")
    _copy_matching_tensors(rgat, v1_rgat)
    return rgat


def _build_readout(spec: CellSpec, seed: int, v1_decoder: MLPDecoder, cfg: syn.FitConfig) -> nn.Module:
    if spec.readout == "mlp" and spec.hidden == cfg.hidden:
        return v1_decoder
    torch.manual_seed(lgs.stream_seed(f"readout:{spec.readout}:{spec.hidden}", seed))
    if spec.readout == "mlp":
        dec: nn.Module = MLPDecoder(spec.hidden, dropout=cfg.dropout)
        _copy_matching_tensors(dec, v1_decoder)
        return dec
    if spec.readout == "hopwise_mlp":
        return HopwiseMLPDecoder(spec.hidden, dropout=cfg.dropout)
    if spec.readout == "linear":
        return LinearReadout(2 * spec.hidden)
    if spec.readout == "gated_linear":
        return GatedLinearReadout(2 * spec.hidden)
    if spec.readout == "residual_mlp":
        res = ResidualMLPReadout(spec.hidden, dropout=cfg.dropout)
        _copy_matching_tensors(res.mlp, v1_decoder)
        return res
    raise ValueError(f"unsupported readout {spec.readout!r}")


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
        encoder = _build_encoder(spec, seed, v1_encoder, cfg)
        rgat = _build_rgat(spec, seed, v1_rgat, cfg)
        decoder = _build_readout(spec, seed, v1_decoder, cfg)
    finally:
        torch.set_rng_state(saved_rng)

    model_cls: type[STGNN] = HopwiseSTGNN if spec.readout == "hopwise_mlp" else STGNN
    model = model_cls(
        cast(CausalTCN, encoder),
        rgat,
        cast(MLPDecoder, decoder),
        [syn.CPI],
        scale,
    )
    return model, head, scale
