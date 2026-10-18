"""Edge indices — Task 4.1.3.

Turns one fold's ``EdgeSet`` into the plain tensors a graph layer reads, in
PyG ``edge_index`` layout: shape ``[2, E]``, row 0 the source node, row 1 the
target, so messages flow cause to effect (D-027).

``torch_geometric`` is deliberately not imported. It ships no type
information, so importing it here fails this package's strict mypy gate; and
the layout is only a tensor convention, which needs no import to honour.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import NamedTuple

import torch
from torch import Tensor

from ..experiment_contracts import ContractViolation, EdgeSet

__all__ = (
    "RELATION_MACRO_TO_MACRO",
    "RELATION_MACRO_TO_CORPORATE",
    "RELATION_CORPORATE_TO_CORPORATE",
    "EdgeKey",
    "EdgeIndex",
    "build_edge_index",
)

RELATION_MACRO_TO_MACRO = 0          # the only relation active in V1
RELATION_MACRO_TO_CORPORATE = 1      # reserved, V2
RELATION_CORPORATE_TO_CORPORATE = 2  # reserved, V4


class EdgeKey(NamedTuple):
    """What one graph is keyed by: arm x horizon x fold x node count."""

    arm: str
    horizon: int
    fold_id: int
    n_nodes: int


@dataclass(frozen=True)
class EdgeIndex:
    """One fold's graph as tensors. ``E`` may be zero."""

    key: EdgeKey
    node_ids: tuple[str, ...]
    edge_index: Tensor   # [2, E] int64; row 0 source, row 1 target
    edge_type: Tensor    # [E] int64 relation id
    edge_weight: Tensor  # [E] float32


def _weight(
    edgeset: EdgeSet,
    weights: Mapping[tuple[str, str], float] | None,
    source: str,
    target: str,
) -> float:
    """One edge's weight as it will be stored: finite and non-negative in float32."""
    if weights is None:
        return 1.0
    if (source, target) not in weights:
        raise ContractViolation(f"fold {edgeset.fold_id}: edge {source}->{target} has no weight")
    stored = torch.tensor(float(weights[(source, target)]), dtype=torch.float32)
    if not bool(torch.isfinite(stored)) or float(stored) < 0.0:
        raise ContractViolation(
            f"fold {edgeset.fold_id}: edge {source}->{target} has weight "
            f"{weights[(source, target)]!r}, which is not finite and non-negative in float32"
        )
    return float(stored)


def build_edge_index(
    edgeset: EdgeSet,
    node_ids: Sequence[str],
    *,
    weights: Mapping[tuple[str, str], float] | None = None,
    present: Sequence[bool] | None = None,
    relation: int = RELATION_MACRO_TO_MACRO,
) -> EdgeIndex:
    """Convert an ``EdgeSet`` to ``edge_index`` form over a fixed node order.

    Edges are sorted by (source position, target position), so the same
    ``EdgeSet`` always yields the same tensors whatever order it listed its
    edges in. ``weights`` defaults to 1.0 per edge (the binary form); pass
    the Phase 3 side record's weights for the weighted form; every edge
    must then have one, finite and non-negative once stored as float32
    (``-log10(q)`` is infinite at q = 0, and that must fail here). ``present``
    marks which nodes exist for this fold: an edge touching an absent node
    is dropped, because an absent node has nothing to send or receive.
    """
    nodes = tuple(node_ids)
    if len(set(nodes)) != len(nodes):
        raise ContractViolation("node_ids must be unique")
    if edgeset.horizon is None:
        raise ContractViolation("an EdgeSet without a horizon cannot be keyed")
    position = {node: index for index, node in enumerate(nodes)}
    if present is not None and len(present) != len(nodes):
        raise ContractViolation("present must have one entry per node")
    keep = [True] * len(nodes) if present is None else [bool(flag) for flag in present]

    rows: list[tuple[int, int, float]] = []
    for source, target in edgeset.edges:
        if source not in position or target not in position:
            raise ContractViolation(
                f"fold {edgeset.fold_id}: edge {source}->{target} names a node outside node_ids"
            )
        if not (keep[position[source]] and keep[position[target]]):
            continue
        rows.append((position[source], position[target], _weight(edgeset, weights, source, target)))
    if len({(source, target) for source, target, _ in rows}) != len(rows):
        raise ContractViolation(f"fold {edgeset.fold_id}: duplicate edge")
    rows.sort()

    index = torch.tensor([[row[0] for row in rows], [row[1] for row in rows]], dtype=torch.int64)
    return EdgeIndex(
        key=EdgeKey(edgeset.arm, edgeset.horizon, edgeset.fold_id, len(nodes)),
        node_ids=nodes,
        edge_index=index.reshape(2, len(rows)),
        edge_type=torch.full((len(rows),), relation, dtype=torch.int64),
        edge_weight=torch.tensor([row[2] for row in rows], dtype=torch.float32),
    )
