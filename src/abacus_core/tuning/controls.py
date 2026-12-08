"""Tasks 6a.2.3 / 6b.2.4: Arm 4's degree-preserving rewire.

Arm 4 keeps Arm 1's architecture and replaces only the graph's topology with
one deterministic rewire.  The unit of change is a directed two-edge switch

    (a, b), (c, d)  ->  (a, d), (c, b)

which leaves every node's in-degree and out-degree, the edge count and the
node order untouched.  A switch is legal only when ``a != c``, ``b != d``, it
creates no self-loop or duplicate, and both new pairs are inside the supplied
admissible ordered-pair family (the D-033 family the notebook enumerates).

Determinism
-----------
The draw is seeded from the fixed, versioned :data:`REWIRE_NAMESPACE` and the
source key ``(horizon, fold, floor)``.  Python's salted ``hash()`` and the
global training RNG are never used, so the same key yields the same graph in
every process and every seed of the model.  Input edge order cannot change
the result: the edges are canonicalised into the supplied node order before
any draw.

Budget and degeneracy
---------------------
An *attempt* is one proposed switch, accepted or rejected.  The budget is the
hard-coded point STOP-2b's plateau test selected — ``max(1000, 100 * E)``
attempts (``E`` the source edge count) — and remains an explicit parameter so
the test can re-check it; it is never adapted at run time.

A key is *degenerate* when no legal switch exists over all edge pairs.  That
is decided by an exact enumeration, not by a failed random draw, and a
degenerate key returns the source graph unchanged with ``degenerate=True``
and zero attempts.  If legal switches exist but the budget accepts none, the
source graph is returned unchanged with ``degenerate=False`` and the attempt
count reported — the caller decides what that means; it is never presented as
a successful randomisation.  Constraints are never relaxed, no edge is
dropped, and nothing is redrawn after seeing an outcome.

Output
------
The final tensors are built by :func:`abacus_core.model.edges.build_edge_index`
(D-041 sorted order, duplicate check, binary ``edge_type`` 0).  The rewired
graph is carried as an :class:`~abacus_core.experiment_contracts.EdgeSet`
with ``estimator="rewired"`` and ``arm="arm4"``: the contract fits because the
source supplies the fold, lag order and estimation window, and the rewire
changes only ``edges``, ``estimator`` and ``arm``.  Old q-values are
deliberately not carried over.
"""
from __future__ import annotations

import hashlib
import json
import random
import re
import struct
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from itertools import combinations
from pathlib import Path
from typing import Final, NamedTuple, cast

import numpy as np
import torch
from numpy.typing import NDArray
from torch import Tensor

from ..experiment_contracts import ContractViolation, EdgeSet, last_label_eligible_origin
from ..model.artefacts import iter_fits, read_fit
from ..model.edges import (
    RELATION_MACRO_TO_MACRO,
    EdgeIndex,
    EdgeKey,
    build_edge_index,
)
from ..model.run_specs import RunSpec
from ..model.walkforward import ZERO_GRAPH_ARM
from ..timing import FoldWindow
from .protocol import OOS_SEEDS
from .registry import DF_FLOORS, GRANGER_LAG_COUNT

__all__ = (
    "REWIRE_NAMESPACE",
    "POWER_REWIRE_NAMESPACE_RELATION_1",
    "combine_typed_edge_index",
    "ATTEMPTS_PER_EDGE",
    "MIN_ATTEMPTS",
    "CHOSEN_ATTEMPT_BUDGET",
    "ARM1_DIGEST_SCHEMA",
    "GRAPH_DIGEST_SCHEMA",
    "REWIRE_REPORT_SCHEMA",
    "LOW_CHANGE_THRESHOLD",
    "RewireKey",
    "RewireResult",
    "Arm1Digest",
    "PreflightKey",
    "PreflightReport",
    "default_attempt_budget",
    "rewire_seed",
    "rewire_edges",
    "digest_of_graph",
    "write_arm1_digest",
    "read_arm1_digest",
    "check_arm1_source_graphs",
    "empty_graph",
    "source_edgeset",
    "ControlGraph",
    "control_graph",
    "write_rewire_report",
    "worker_device_class",
)

#: Versioned seed namespace.  Changing the algorithm must bump this string so
#: a re-run never silently reproduces a different draw under the same name.
REWIRE_NAMESPACE: Final = "abacus-arm4-rewire-v1"

#: Arm 4 rewire of DU-015 relation-1 edges. Relation 0 keeps ``REWIRE_NAMESPACE``.
POWER_REWIRE_NAMESPACE_RELATION_1: Final = "abacus-arm4-rewire-v1-relation1"

#: STOP-2b's choice, as ``(attempts per edge, floor)``.  The plateau test in
#: ``tests/shared/test_tuning_controls.py`` recomputes the budget ladder on
#: synthetic 30-node graphs and asserts this stays the smallest point within
#: five percentage points of its 10x reference.  It is a constant, never
#: adapted at run time.
CHOSEN_ATTEMPT_BUDGET: Final = (100, 1_000)

#: Decision 3's starting budget: this many attempts per source edge ...
ATTEMPTS_PER_EDGE: Final = CHOSEN_ATTEMPT_BUDGET[0]

#: ... with this floor, so a small graph still gets a real draw.
MIN_ATTEMPTS: Final = CHOSEN_ATTEMPT_BUDGET[1]

#: Identifies what the Arm 1 source-graph digest file covers.
ARM1_DIGEST_SCHEMA: Final = "abacus-arm1-source-graph-digest-v1"

#: Identifies the per-key Arm 4/5 graph provenance report written beside the control fits.
REWIRE_REPORT_SCHEMA: Final = "abacus-arm4-rewire-report-v1"

#: Identifies what :func:`digest_of_graph` hashes, so a later encoding change
#: is a visible schema change rather than a silent shift in every digest.
GRAPH_DIGEST_SCHEMA: Final = "abacus-arm1-graph-digest-v1"

#: Descriptive only (decision 3): a key under half its edges changed is
#: reported as "low-change".  Nothing gates on it.
LOW_CHANGE_THRESHOLD: Final = 0.50

_SHA256 = re.compile(r"[0-9a-f]{64}")

type IntArray = NDArray[np.generic]
type GraphTensors = tuple[IntArray | Tensor, IntArray | Tensor, tuple[str, ...]]

Edge = tuple[str, str]


class RewireKey(NamedTuple):
    """The source key the seed is derived from: horizon x fold x df floor."""

    horizon: int
    fold_id: int
    floor: int


@dataclass(frozen=True)
class RewireResult:
    """One key's rewire, its audit counts and the graph in both representations.

    ``edges`` is canonical: sorted by source then target position in
    ``node_ids``.  ``attempts`` counts every proposed switch; ``accepted``
    counts the legal ones that were applied.  ``changed_edges`` counts source
    edges absent from the rewired graph (equal to the rewired edges absent
    from the source, because the edge count is preserved).
    """

    key: RewireKey
    node_ids: tuple[str, ...]
    source_edges: tuple[Edge, ...]
    edges: tuple[Edge, ...]
    seed: int
    attempt_budget: int
    attempts: int
    accepted: int
    changed_edges: int
    changed_fraction: float
    degenerate: bool
    edge_set: EdgeSet
    edge_index: EdgeIndex

    @property
    def unchanged(self) -> bool:
        """Whether the returned graph has exactly the source topology."""
        return self.changed_edges == 0


def default_attempt_budget(n_edges: int) -> int:
    """The hard-coded budget: :data:`ATTEMPTS_PER_EDGE` per edge, with the floor.

    STOP-2b's plateau test selected the ladder point in
    :data:`CHOSEN_ATTEMPT_BUDGET`; this function applies it and never adapts
    it to an observed outcome.
    """
    if isinstance(n_edges, bool) or not isinstance(n_edges, int) or n_edges < 0:
        raise ContractViolation("the source edge count must be a non-negative integer")
    per_edge, floor = CHOSEN_ATTEMPT_BUDGET
    return max(floor, per_edge * n_edges)


def rewire_seed(key: RewireKey, namespace: str = REWIRE_NAMESPACE) -> int:
    """The stable seed for ``key``, derived from SHA-256, never ``hash()``.

    The payload is the versioned namespace and the three key components with
    fixed separators, so the value is identical in every process regardless
    of ``PYTHONHASHSEED``.
    """
    if not namespace:
        raise ContractViolation("the rewire seed namespace must not be empty")
    payload = f"{namespace}|{key.horizon}|{key.fold_id}|{key.floor}".encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "big")


def _canonical(
    edges: Sequence[Edge], position: dict[str, int], where: str,
) -> tuple[Edge, ...]:
    """Validate a simple directed graph and sort it into the node order."""
    seen: set[Edge] = set()
    canonical: list[Edge] = []
    for edge in edges:
        if isinstance(edge, (str, bytes, bytearray)) or len(tuple(edge)) != 2:
            raise ContractViolation(f"{where} entries must be (source, target) pairs")
        source, target = str(edge[0]), str(edge[1])
        if source not in position or target not in position:
            raise ContractViolation(
                f"{where}: edge {source}->{target} names a node outside node_ids"
            )
        if source == target:
            raise ContractViolation(f"{where}: edge {source}->{target} is a self-loop")
        pair = (source, target)
        if pair in seen:
            raise ContractViolation(f"{where}: duplicate edge {source}->{target}")
        seen.add(pair)
        canonical.append(pair)
    canonical.sort(key=lambda pair: (position[pair[0]], position[pair[1]]))
    return tuple(canonical)


def _switch(
    first: Edge,
    second: Edge,
    edges: set[Edge],
    family: frozenset[Edge],
) -> tuple[Edge, Edge] | None:
    """The two new edges if this pair's switch is legal, else ``None``.

    ``edges`` is the current graph, including ``first`` and ``second``.  With
    ``a != c`` and ``b != d`` the new pairs differ from both removed pairs, so
    a membership test against the whole set is the duplicate test.
    """
    a, b = first
    c, d = second
    if a == c or b == d:
        return None
    if a == d or c == b:          # the two self-loops a switch could create
        return None
    new_first, new_second = (a, d), (c, b)
    if new_first not in family or new_second not in family:
        return None
    if new_first in edges or new_second in edges:
        return None
    return new_first, new_second


def _has_legal_switch(edges: Sequence[Edge], family: frozenset[Edge]) -> bool:
    """The exact degenerate test: is any edge pair switchable at all?"""
    current = set(edges)
    return any(
        _switch(edges[i], edges[j], current, family) is not None
        for i, j in combinations(range(len(edges)), 2)
    )


def rewire_edges(
    source: EdgeSet,
    node_ids: Sequence[str],
    admissible: Sequence[Edge],
    *,
    floor: int,
    attempt_budget: int | None = None,
    namespace: str = REWIRE_NAMESPACE,
) -> RewireResult:
    """Degree-preserving rewire of ``source`` for the key it carries.

    ``node_ids`` is the notebook's node order and is preserved verbatim;
    ``admissible`` is the D-033 ordered-pair family (``candidate_pairs``),
    which must contain every source edge.  ``floor`` selects the family's df
    floor and completes the seed key with ``source.horizon`` and
    ``source.fold.fold_id``.

    ``attempt_budget`` defaults to :func:`default_attempt_budget` of the
    source edge count.  A budget of zero is legal and is the explicit
    "legal switches exist but none were accepted" case.
    """
    nodes = tuple(str(node) for node in node_ids)
    position = {node: index for index, node in enumerate(nodes)}
    if len(position) != len(nodes):
        raise ContractViolation("node_ids must be unique")

    horizon = source.horizon
    if horizon is None:
        raise ContractViolation("an EdgeSet without a horizon cannot be keyed")
    if isinstance(floor, bool) or not isinstance(floor, int) or floor not in DF_FLOORS:
        raise ContractViolation(f"df floor must be one of the approved floors {DF_FLOORS}")
    if attempt_budget is not None and (
        isinstance(attempt_budget, bool)
        or not isinstance(attempt_budget, int)
        or attempt_budget < 0
    ):
        raise ContractViolation("attempt_budget must be a non-negative integer")

    key = RewireKey(horizon=horizon, fold_id=source.fold.fold_id, floor=floor)
    seed = rewire_seed(key, namespace)

    source_edges = _canonical(source.edges, position, "source")
    family = frozenset((str(pair[0]), str(pair[1])) for pair in admissible)
    for edge in source_edges:
        if edge not in family:
            raise ContractViolation(
                f"source edge {edge[0]}->{edge[1]} is outside the admissible family"
            )

    budget = default_attempt_budget(len(source_edges)) if attempt_budget is None else attempt_budget
    degenerate = not _has_legal_switch(source_edges, family)

    current = list(source_edges)
    current_set = set(current)
    accepted = 0
    attempts = 0
    if not degenerate:
        rng = random.Random(seed)
        for _ in range(budget):
            attempts += 1
            i, j = sorted(rng.sample(range(len(current)), 2))
            switch = _switch(current[i], current[j], current_set, family)
            if switch is None:
                continue
            new_first, new_second = switch
            current_set.remove(current[i])
            current_set.remove(current[j])
            current_set.update(switch)
            current[i] = new_first
            current[j] = new_second
            current.sort(key=lambda pair: (position[pair[0]], position[pair[1]]))
            accepted += 1

    final_edges = tuple(current)
    changed_edges = len(set(source_edges) - current_set)
    if changed_edges != len(current_set - set(source_edges)):
        raise AssertionError("a degree-preserving switch must change the same edges both ways")
    changed_fraction = changed_edges / len(source_edges) if source_edges else 0.0

    edge_set = EdgeSet(
        fold=source.fold,
        edges=final_edges,
        estimator="rewired",
        arm="arm4",
        lag_order=source.lag_order,
        estimation_start=source.estimation_start,
        estimation_end=source.estimation_end,
        horizon=horizon,
        excluded_pairs=source.excluded_pairs,
    )
    edge_index = build_edge_index(edge_set, nodes)

    return RewireResult(
        key=key,
        node_ids=nodes,
        source_edges=source_edges,
        edges=final_edges,
        seed=seed,
        attempt_budget=budget,
        attempts=attempts,
        accepted=accepted,
        changed_edges=changed_edges,
        changed_fraction=changed_fraction,
        degenerate=degenerate,
        edge_set=edge_set,
        edge_index=edge_index,
    )


# ---- Arm 1 source-graph digest, preflight and Arm 5's empty graph ----------


@dataclass(frozen=True)
class Arm1Digest:
    """The parsed Arm 1 source-graph digest file.

    ``graphs`` maps ``(horizon, fold_id, df_floor)`` to the canonical graph
    digest :func:`digest_of_graph` computes.  The file carries no forecasts,
    losses or outcomes by construction.
    """

    freeze_digest: str
    device_class: Mapping[str, str | None]
    graphs: Mapping[tuple[int, int, int], str]


@dataclass(frozen=True)
class PreflightKey:
    """One ``(horizon, fold_id, df_floor)`` key's exact rewire outcome."""

    horizon: int
    fold_id: int
    floor: int
    digest: str
    source_edges: int
    attempt_budget: int
    attempts: int
    accepted: int
    changed_edges: int
    changed_fraction: float
    degenerate: bool
    low_change: bool

    @property
    def key(self) -> tuple[int, int, int]:
        return (self.horizon, self.fold_id, self.floor)


@dataclass(frozen=True)
class PreflightReport:
    """Counts and per-key outcomes for the offline Arm 1 preflight."""

    freeze_digest: str
    device_class: Mapping[str, str | None]
    digest_path: Path
    n_roots: int
    n_fits: int
    keys: tuple[PreflightKey, ...]

    @property
    def total(self) -> int:
        return len(self.keys)

    @property
    def degenerate_count(self) -> int:
        return sum(1 for key in self.keys if key.degenerate)

    @property
    def low_change_count(self) -> int:
        return sum(1 for key in self.keys if key.low_change)


class _FitCopy(NamedTuple):
    case: str
    horizon: int
    fold_id: int
    seed: int
    floor: int
    node_ids: tuple[str, ...]
    edge_index: IntArray
    edge_type: IntArray
    digest: str
    device_class: dict[str, str | None]


class _GraphState(NamedTuple):
    node_ids: tuple[str, ...]
    edges: tuple[Edge, ...]
    digest: str


def _int_array(value: IntArray | Tensor, where: str) -> IntArray:
    """A CPU int64 copy of a tensor or array, refusing anything not integral."""
    if isinstance(value, Tensor):
        array = value.detach().to("cpu").numpy()
    else:
        array = np.asarray(value)
    if array.dtype.kind not in "iu":
        raise ValueError(f"{where} must be an integer array, not {array.dtype}")
    return cast("IntArray", np.ascontiguousarray(array, dtype=np.int64))


def digest_of_graph(
    edge_index: IntArray | Tensor,
    edge_type: IntArray | Tensor,
    node_ids: Sequence[str],
) -> str:
    """The canonical SHA-256 of one graph's tensors and node order.

    Edges are sorted into ``(source position, target position)`` order before
    hashing, so the digest identifies the graph rather than the order a
    caller happened to list its edges in.  The node order is hashed as given:
    two graphs over the same edges but a different node order differ, because
    a different order changes every edge's tensor coordinates.  The encoding
    is an explicit schema tag, NUL-separated node names and big-endian int64
    triples — no pickle and nothing process-dependent.
    """
    nodes = tuple(node_ids)
    if any(type(node) is not str for node in nodes):
        raise ValueError("node_ids must be strings")
    if len(set(nodes)) != len(nodes):
        raise ValueError("node_ids must be unique")

    index = _int_array(edge_index, "edge_index")
    types = _int_array(edge_type, "edge_type")
    if index.ndim != 2 or index.shape[0] != 2:
        raise ValueError("edge_index must have shape [2, E]")
    if types.ndim != 1 or types.shape[0] != index.shape[1]:
        raise ValueError("edge_type must have shape [E]")

    pairs: list[tuple[int, int, int]] = []
    seen: set[tuple[int, int]] = set()
    for column in range(index.shape[1]):
        source, target = int(index[0, column]), int(index[1, column])
        if not (0 <= source < len(nodes) and 0 <= target < len(nodes)):
            raise ValueError(f"edge {source}->{target} names a node outside node_ids")
        if (source, target) in seen:
            raise ValueError(f"duplicate edge {source}->{target}")
        seen.add((source, target))
        pairs.append((source, target, int(types[column])))
    pairs.sort()

    digest = hashlib.sha256()
    digest.update(GRAPH_DIGEST_SCHEMA.encode("ascii") + b"\x00")
    for node in nodes:
        digest.update(node.encode("utf-8") + b"\x00")
    digest.update(b"\x01")
    for source, target, relation in pairs:
        digest.update(struct.pack(">qqq", source, target, relation))
    return digest.hexdigest()


def combine_typed_edge_index(
    edges_by_relation: Mapping[int, Sequence[Edge]],
    template: EdgeSet,
    node_ids: Sequence[str],
) -> EdgeIndex:
    """Build each relation with ``build_edge_index``, concatenate, re-sort.

    A repeated ``(source, target)`` across relations raises, matching
    :func:`digest_of_graph`. The original screen still calls
    ``build_edge_index`` once with a single relation.
    """
    nodes = tuple(str(node) for node in node_ids)
    parts: list[EdgeIndex] = []
    seen: set[Edge] = set()
    for relation, pairs in sorted(edges_by_relation.items()):
        if type(relation) is not int or relation < 0:
            raise ContractViolation(f"relation {relation!r} is not a non-negative integer")
        ordered = tuple((str(source), str(target)) for source, target in pairs)
        for pair in ordered:
            if pair in seen:
                raise ContractViolation(
                    f"fold {template.fold_id}: duplicate edge {pair[0]}->{pair[1]}"
                )
            seen.add(pair)
        subset = replace(template, edges=ordered)
        parts.append(build_edge_index(subset, nodes, relation=relation))
    if not parts:
        empty = replace(template, edges=())
        return build_edge_index(empty, nodes, relation=RELATION_MACRO_TO_MACRO)

    columns: list[tuple[int, int, int, float]] = []
    for part in parts:
        for index in range(int(part.edge_index.shape[1])):
            source = int(part.edge_index[0, index])
            target = int(part.edge_index[1, index])
            columns.append(
                (
                    source,
                    target,
                    int(part.edge_type[index]),
                    float(part.edge_weight[index]),
                )
            )
    columns.sort(key=lambda row: (row[0], row[1]))
    if not columns:
        edge_index = torch.zeros((2, 0), dtype=torch.int64)
        types = torch.zeros((0,), dtype=torch.int64)
        weights = torch.zeros((0,), dtype=torch.float32)
    else:
        edge_index = torch.tensor(
            [[row[0] for row in columns], [row[1] for row in columns]],
            dtype=torch.int64,
        )
        types = torch.tensor([row[2] for row in columns], dtype=torch.int64)
        weights = torch.tensor([row[3] for row in columns], dtype=torch.float32)
    return EdgeIndex(
        key=parts[0].key,
        node_ids=nodes,
        edge_index=edge_index,
        edge_type=types,
        edge_weight=weights,
    )


def empty_graph(node_ids: Sequence[str], horizon: int, fold_id: int, floor: int) -> EdgeIndex:
    """Arm 5's canonical empty graph: ``edge_index`` ``[2, 0]``, ``edge_type`` ``[0]``.

    ``floor`` is the spec's selected df floor.  Arm 5's graph does not depend
    on it, but validating it here catches a spec wired to an unapproved floor
    before a fit starts.
    """
    nodes = tuple(str(node) for node in node_ids)
    if len(set(nodes)) != len(nodes):
        raise ContractViolation("node_ids must be unique")
    if type(horizon) is not int or horizon <= 0:
        raise ContractViolation("horizon must be a positive integer")
    if type(fold_id) is not int or fold_id < 0:
        raise ContractViolation("fold_id must be a non-negative integer")
    if type(floor) is not int or floor not in DF_FLOORS:
        raise ContractViolation(f"df floor must be one of the approved floors {DF_FLOORS}")
    return EdgeIndex(
        key=EdgeKey(ZERO_GRAPH_ARM, horizon, fold_id, len(nodes)),
        node_ids=nodes,
        edge_index=torch.zeros((2, 0), dtype=torch.int64),
        edge_type=torch.zeros((0,), dtype=torch.int64),
        edge_weight=torch.zeros((0,), dtype=torch.float32),
    )


def source_edgeset(
    record: object,
    *,
    fold: FoldWindow,
    horizon: int,
    excluded_pairs: Sequence[Edge] = (),
) -> EdgeSet:
    """The actual Arm 1 ``EdgeSet`` behind a ``GraphRecord``, provenance included.

    ``GraphRecord`` owns the final edges, estimator and lag order, but not the
    overlap exclusion set; the caller passes the notebook's ``overlap_pairs``.
    Using this instead of a synthetic ``estimator="granger"`` carrier keeps a
    Spearman fallback's ``estimator="correlation"`` and ``lag_order=1``.
    """
    raw_edges = cast(Sequence[Sequence[str]], getattr(record, "final_edges"))
    return EdgeSet(
        fold=fold,
        edges=tuple((str(edge[0]), str(edge[1])) for edge in raw_edges),
        estimator=str(getattr(record, "estimator")),
        arm="arm1",
        lag_order=int(cast(int, getattr(record, "lag_order"))),
        estimation_start=fold.train_start,
        estimation_end=last_label_eligible_origin(fold, horizon),
        horizon=horizon,
        excluded_pairs=frozenset((str(pair[0]), str(pair[1])) for pair in excluded_pairs),
    )


@dataclass(frozen=True)
class ControlGraph:
    """One Arm 4/5 graph and the per-key provenance report beside the fit."""

    arm: str
    edge_index: EdgeIndex
    report: Mapping[str, object]


def control_graph(
    arm: str,
    *,
    node_ids: Sequence[str],
    horizon: int,
    fold_id: int,
    floor: int,
    source: EdgeSet | None = None,
    source_edge_index: EdgeIndex | None = None,
    source_fallback: bool = False,
    admissible: Sequence[Edge] = (),
    attempt_budget: int | None = None,
    relation_sources: Mapping[int, EdgeSet] | None = None,
) -> ControlGraph:
    """Arm 4's rewired graph or Arm 5's empty graph, with its provenance.

    Arm 4 requires the actual Arm 1 ``EdgeSet`` and its ``EdgeIndex``.  The
    source ``EdgeSet`` carries the estimator, lag order and overlap exclusions;
    ``source_fallback`` records the ``GraphRecord`` fallback flag, which is not
    an ``EdgeSet`` field.  Arm 5 ignores the source and records the zero-graph
    status.  Arm 1 is not a control and is refused.

    ``relation_sources`` is the power-screen path: one ``EdgeSet`` per relation.
    The original-screen path and report keys are unchanged when it is omitted
    or when relation 1 is empty.
    """
    nodes = tuple(str(node) for node in node_ids)
    if arm == "arm5":
        empty = empty_graph(nodes, horizon, fold_id, floor)
        report: dict[str, object] = {
            "arm": arm,
            "horizon": horizon,
            "fold_id": fold_id,
            "floor": floor,
            "source_estimator": None,
            "source_fallback": False,
            "source_lag_order": 0,
            "source_excluded_pairs": [],
            "source_graph_digest": None,
            "rewired_graph_digest": digest_of_graph(empty.edge_index, empty.edge_type, nodes),
            "seed": None,
            "attempt_budget": 0,
            "attempts": 0,
            "accepted": 0,
            "changed_edges": 0,
            "changed_fraction": 0.0,
            "degenerate": False,
            "low_change": False,
            "empty_graph": True,
        }
        return ControlGraph(arm=arm, edge_index=empty, report=report)
    if arm != "arm4":
        raise ContractViolation("control_graph accepts only arm4 and arm5")
    if source is None or source_edge_index is None:
        raise ContractViolation("arm4 needs the Arm 1 source EdgeSet and EdgeIndex")
    if relation_sources is not None:
        relation_1 = relation_sources.get(1)
        if relation_1 is not None and relation_1.edges:
            return _control_graph_power(
                source=source,
                source_edge_index=source_edge_index,
                relation_sources=relation_sources,
                node_ids=nodes,
                horizon=horizon,
                fold_id=fold_id,
                floor=floor,
                source_fallback=source_fallback,
                admissible=admissible,
                attempt_budget=attempt_budget,
            )
    rewired = rewire_edges(
        source, nodes, admissible, floor=floor, attempt_budget=attempt_budget,
    )
    report = {
        "arm": arm,
        "horizon": horizon,
        "fold_id": fold_id,
        "floor": floor,
        "source_estimator": source.estimator,
        "source_fallback": bool(source_fallback),
        "source_lag_order": source.lag_order,
        "source_excluded_pairs": [list(pair) for pair in sorted(source.excluded_pairs)],
        "source_graph_digest": digest_of_graph(
            source_edge_index.edge_index, source_edge_index.edge_type, nodes,
        ),
        "rewired_graph_digest": digest_of_graph(
            rewired.edge_index.edge_index, rewired.edge_index.edge_type, nodes,
        ),
        "seed": rewired.seed,
        "attempt_budget": rewired.attempt_budget,
        "attempts": rewired.attempts,
        "accepted": rewired.accepted,
        "changed_edges": rewired.changed_edges,
        "changed_fraction": rewired.changed_fraction,
        "degenerate": rewired.degenerate,
        "low_change": rewired.changed_fraction < LOW_CHANGE_THRESHOLD,
        "empty_graph": False,
    }
    return ControlGraph(arm=arm, edge_index=rewired.edge_index, report=report)


def _relation_block(result: RewireResult) -> dict[str, object]:
    return {
        "seed": result.seed,
        "attempts": result.attempts,
        "accepted": result.accepted,
        "changed_edges": result.changed_edges,
        "degenerate": result.degenerate,
    }


def _control_graph_power(
    *,
    source: EdgeSet,
    source_edge_index: EdgeIndex,
    relation_sources: Mapping[int, EdgeSet],
    node_ids: tuple[str, ...],
    horizon: int,
    fold_id: int,
    floor: int,
    source_fallback: bool,
    admissible: Sequence[Edge],
    attempt_budget: int | None,
) -> ControlGraph:
    """Per-relation Arm 4 rewire for the power screen."""
    if 0 not in relation_sources or 1 not in relation_sources:
        raise ContractViolation("the power-screen rewire needs relation 0 and relation 1 sources")
    rel0 = relation_sources[0]
    rel1 = relation_sources[1]
    family = tuple((str(pair[0]), str(pair[1])) for pair in admissible)
    rel1_pairs = frozenset((str(edge[0]), str(edge[1])) for edge in rel1.edges)
    admissible_0 = [pair for pair in family if pair not in rel1_pairs]
    rewired_0 = rewire_edges(
        rel0, node_ids, admissible_0, floor=floor, attempt_budget=attempt_budget,
        namespace=REWIRE_NAMESPACE,
    )
    rewired_0_pairs = frozenset(rewired_0.edges)
    admissible_1 = [pair for pair in family if pair not in rewired_0_pairs]
    rewired_1 = rewire_edges(
        rel1, node_ids, admissible_1, floor=floor, attempt_budget=attempt_budget,
        namespace=POWER_REWIRE_NAMESPACE_RELATION_1,
    )
    combined = combine_typed_edge_index(
        {0: rewired_0.edges, 1: rewired_1.edges},
        replace(source, edges=rewired_0.edges + rewired_1.edges, estimator="rewired", arm="arm4"),
        node_ids,
    )
    source_pairs = set(rel0.edges) | set(rel1.edges)
    rewired_pairs = set(rewired_0.edges) | set(rewired_1.edges)
    changed_edges = len(source_pairs - rewired_pairs)
    changed_fraction = changed_edges / len(source_pairs) if source_pairs else 0.0
    report: dict[str, object] = {
        "arm": "arm4",
        "horizon": horizon,
        "fold_id": fold_id,
        "floor": floor,
        "source_estimator": source.estimator,
        "source_fallback": bool(source_fallback),
        "source_lag_order": source.lag_order,
        "source_excluded_pairs": [list(pair) for pair in sorted(source.excluded_pairs)],
        "source_graph_digest": digest_of_graph(
            source_edge_index.edge_index, source_edge_index.edge_type, node_ids,
        ),
        "rewired_graph_digest": digest_of_graph(
            combined.edge_index, combined.edge_type, node_ids,
        ),
        "seed": rewired_0.seed,
        "attempt_budget": rewired_0.attempt_budget + rewired_1.attempt_budget,
        "attempts": rewired_0.attempts + rewired_1.attempts,
        "accepted": rewired_0.accepted + rewired_1.accepted,
        "changed_edges": changed_edges,
        "changed_fraction": changed_fraction,
        "degenerate": bool(rewired_0.degenerate and rewired_1.degenerate),
        "low_change": changed_fraction < LOW_CHANGE_THRESHOLD,
        "empty_graph": False,
        "relations": {
            "0": _relation_block(rewired_0),
            "1": _relation_block(rewired_1),
        },
    }
    return ControlGraph(arm="arm4", edge_index=combined, report=report)


def write_rewire_report(
    path: Path | str,
    entries: Sequence[Mapping[str, object]],
    *,
    freeze_digest: str,
    period: str,
    arms: Sequence[str],
    node_ids: Sequence[str],
) -> Path:
    """Write the per-key Arm 4/5 provenance report and return its path."""
    target = Path(path)
    ordered = sorted(
        entries,
        key=lambda entry: (
            int(str(entry["horizon"])), int(str(entry["fold_id"])),
            int(str(entry["floor"])), str(entry["arm"]),
        ),
    )
    document = {
        "schema": REWIRE_REPORT_SCHEMA,
        "freeze_digest": _require_digest(freeze_digest, "freeze_digest"),
        "period": str(period),
        "arms": [str(arm) for arm in arms],
        "node_ids": [str(node) for node in node_ids],
        "keys": ordered,
    }
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(document, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return target


def worker_device_class(device: str) -> dict[str, str | None]:
    """``device_class`` from a spawned worker, not the notebook parent."""
    from multiprocessing import get_context

    from ..model.device import device_class

    with get_context("spawn").Pool(1) as pool:
        result = pool.apply(device_class, (device,))
    if not isinstance(result, dict):
        raise ContractViolation("worker device_class did not return an object")
    return {str(key): (None if value is None else str(value)) for key, value in result.items()}


def _root_paths(roots: Path | str | Sequence[Path | str]) -> tuple[Path, ...]:
    paths: tuple[Path, ...]
    if isinstance(roots, (str, Path)):
        paths = (Path(roots),)
    else:
        paths = tuple(Path(root) for root in roots)
    if not paths:
        raise ValueError("at least one Arm 1 root is required")
    return paths


def _require_digest(value: object, where: str) -> str:
    if type(value) is not str or _SHA256.fullmatch(value) is None:
        raise ValueError(f"{where} must be a 64-character lowercase SHA-256 digest")
    return value


def _device_class(value: object, where: str) -> dict[str, str | None]:
    if not isinstance(value, dict) or not value:
        raise ValueError(f"{where} must be a non-empty object")
    result: dict[str, str | None] = {}
    for key, item in value.items():
        if type(key) is not str:
            raise ValueError(f"{where} keys must be strings")
        if item is not None and type(item) is not str:
            raise ValueError(f"{where}[{key!r}] must be a string or null")
        result[key] = item
    if type(result.get("device")) is not str:
        raise ValueError(f"{where} must name its device")
    return result


def _named_edges(index: IntArray, node_ids: Sequence[str]) -> tuple[Edge, ...]:
    return tuple(
        (node_ids[int(index[0, column])], node_ids[int(index[1, column])])
        for column in range(index.shape[1])
    )


def _fit_copies(root: Path, freeze_digest: str) -> list[_FitCopy]:
    """Every Arm 1 fit under ``root``, read under ``freeze_digest``."""
    copies: list[_FitCopy] = []
    for path in iter_fits(root, arm="arm1"):
        persisted = read_fit(path, freeze_digest=freeze_digest)
        identity = persisted.record.get("identity")
        if not isinstance(identity, dict):
            raise ValueError(f"{path}: forecasts.json carries no fit identity")
        case = identity.get("case")
        horizon = identity.get("horizon")
        fold_id = identity.get("fold_id")
        seed = identity.get("seed")
        arm = identity.get("arm")
        if (
            type(case) is not str
            or type(horizon) is not int
            or type(fold_id) is not int
            or type(seed) is not int
            or type(arm) is not str
        ):
            raise ValueError(f"{path}: the fit identity is malformed")
        if arm != "arm1" or persisted.manifest.arm != "arm1":
            raise ValueError(f"{path}: the fit is not an Arm 1 fit")
        raw_nodes = persisted.record.get("node_ids")
        if not isinstance(raw_nodes, list) or any(type(node) is not str for node in raw_nodes):
            raise ValueError(f"{path}: node_ids must be a list of strings")
        node_ids = tuple(str(node) for node in raw_nodes)
        floor = persisted.manifest.hyperparameters.get("df_floor")
        if type(floor) is not int:
            raise ValueError(f"{path}: the manifest records no integer df_floor")
        index = persisted.arrays.get("edge_index")
        types = persisted.arrays.get("edge_type")
        if index is None or types is None:
            raise ValueError(f"{path}: outputs.npz lacks edge_index or edge_type")
        copies.append(_FitCopy(
            case=case,
            horizon=horizon,
            fold_id=fold_id,
            seed=seed,
            floor=floor,
            node_ids=node_ids,
            edge_index=_int_array(index, f"{path}: edge_index"),
            edge_type=_int_array(types, f"{path}: edge_type"),
            digest=digest_of_graph(index, types, node_ids),
            device_class=_device_class(
                persisted.record.get("device_class"), f"{path}: device_class",
            ),
        ))
    return copies


def write_arm1_digest(
    roots: Path | str | Sequence[Path | str],
    out: Path | str,
    *,
    specs: Sequence[RunSpec],
    folds: Mapping[tuple[int, int], FoldWindow],
    freeze_digest: str,
    admissible: Sequence[Edge],
    expected_seeds: Sequence[int] = OOS_SEEDS,
    attempt_budget: int | None = None,
) -> PreflightReport:
    """Write the Arm 1 source-graph digest file and report the all-keys preflight.

    ``specs`` is the verified Arm 1 OOS matrix (both cases, every seed): the
    expected fits are derived from it, never from whichever files a root
    happens to hold.  ``folds`` supplies the notebook's ``FoldWindow`` per
    ``(horizon, fold_id)``; ``admissible`` is the D-033 ordered-pair family
    (``candidate_pairs``), the only family the rewire may use.

    The file records one canonical digest per ``(horizon, fold_id, df_floor)``
    plus the freeze digest and the single device class every fit ran on.  It
    never contains forecasts, losses or outcomes.  ``attempt_budget`` is the
    rewire's explicit budget (the plateau test's seam); ``None`` uses
    :func:`default_attempt_budget`.
    """
    root_paths = _root_paths(roots)
    out_path = Path(out)
    freeze = _require_digest(freeze_digest, "freeze_digest")
    seeds = tuple(expected_seeds)
    if not seeds or any(type(seed) is not int or seed < 0 for seed in seeds):
        raise ValueError("expected_seeds must be a non-empty sequence of non-negative integers")
    if len(set(seeds)) != len(seeds):
        raise ValueError("expected_seeds must be unique")

    arm1_specs = tuple(specs)
    if not arm1_specs:
        raise ValueError("specs must hold the Arm 1 OOS matrix")
    for spec in arm1_specs:
        if spec.arm != "arm1":
            raise ValueError(f"specs must all be Arm 1; found {spec.arm!r}")

    expected = {(spec.case, spec.horizon, spec.fold_id, spec.seed) for spec in arm1_specs}
    if len(expected) != len(arm1_specs):
        raise ValueError("specs hold duplicate fits")
    floors = {
        (spec.case, spec.horizon, spec.fold_id, spec.seed): spec.df_floor
        for spec in arm1_specs
    }
    cells: dict[tuple[str, int, int], set[int]] = {}
    for spec in arm1_specs:
        cells.setdefault((spec.case, spec.horizon, spec.fold_id), set()).add(spec.seed)
    for cell, found in cells.items():
        if found != set(seeds):
            raise ValueError(
                f"specs for {cell} hold seeds {sorted(found)}, not the expected {sorted(seeds)}"
            )

    copies: list[_FitCopy] = []
    for root in root_paths:
        copies.extend(_fit_copies(root, freeze))

    by_key: dict[tuple[str, int, int, int], _FitCopy] = {}
    for copy in copies:
        fit_key = (copy.case, copy.horizon, copy.fold_id, copy.seed)
        if fit_key in by_key:
            raise ValueError(f"overlapping Arm 1 roots both hold the fit {fit_key}")
        if fit_key not in floors:
            raise ValueError(f"the Arm 1 roots hold a fit outside the spec matrix: {fit_key}")
        if floors[fit_key] != copy.floor:
            raise ValueError(
                f"fit {fit_key} records df_floor {copy.floor}, but its spec selects "
                f"{floors[fit_key]}"
            )
        by_key[fit_key] = copy

    missing = sorted(expected - set(by_key))
    if missing:
        raise ValueError(f"the Arm 1 roots lack expected fits {missing}")

    device_class = copies[0].device_class
    for copy in copies[1:]:
        if copy.device_class != device_class:
            raise ValueError(
                "the Arm 1 fits ran on more than one device class: "
                f"{device_class!r} and {copy.device_class!r}"
            )

    states: dict[tuple[int, int, int], _GraphState] = {}
    for copy in by_key.values():
        graph_key = (copy.horizon, copy.fold_id, copy.floor)
        state = states.get(graph_key)
        if state is None:
            states[graph_key] = _GraphState(
                node_ids=copy.node_ids,
                edges=_named_edges(copy.edge_index, copy.node_ids),
                digest=copy.digest,
            )
            continue
        if copy.node_ids != state.node_ids:
            raise ValueError(
                f"Arm 1 fits disagree on the node order for {graph_key}: "
                f"{state.node_ids!r} and {copy.node_ids!r} ({copy.case}, seed {copy.seed})"
            )
        if copy.digest != state.digest:
            raise ValueError(
                f"Arm 1 fits disagree on the graph for {graph_key} "
                f"({copy.case}, seed {copy.seed})"
            )

    document = {
        "schema": ARM1_DIGEST_SCHEMA,
        "freeze_digest": freeze,
        "device_class": dict(device_class),
        "graphs": {f"{h},{f},{d}": states[(h, f, d)].digest for h, f, d in sorted(states)},
    }

    keys: list[PreflightKey] = []
    for graph_key in sorted(states):
        horizon, fold_id, floor = graph_key
        state = states[graph_key]
        fold = folds.get((horizon, fold_id))
        if not isinstance(fold, FoldWindow):
            raise ValueError(
                f"folds has no FoldWindow for (horizon, fold_id) = {graph_key[:2]}"
            )
        if fold.fold_id != fold_id:
            raise ValueError(
                f"folds[(horizon, fold_id) = {graph_key[:2]}] is fold {fold.fold_id}, "
                f"not {fold_id}"
            )
        source = EdgeSet(
            fold=fold,
            edges=state.edges,
            estimator="granger",
            arm="arm1",
            lag_order=GRANGER_LAG_COUNT,
            estimation_start=fold.train_start,
            estimation_end=last_label_eligible_origin(fold, horizon),
            horizon=horizon,
        )
        rewired = rewire_edges(
            source, state.node_ids, admissible, floor=floor, attempt_budget=attempt_budget,
        )
        keys.append(PreflightKey(
            horizon=horizon,
            fold_id=fold_id,
            floor=floor,
            digest=state.digest,
            source_edges=len(state.edges),
            attempt_budget=rewired.attempt_budget,
            attempts=rewired.attempts,
            accepted=rewired.accepted,
            changed_edges=rewired.changed_edges,
            changed_fraction=rewired.changed_fraction,
            degenerate=rewired.degenerate,
            low_change=rewired.changed_fraction < LOW_CHANGE_THRESHOLD,
        ))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(document, indent=2, sort_keys=True) + "\n", encoding="utf-8",
    )

    return PreflightReport(
        freeze_digest=freeze,
        device_class=device_class,
        digest_path=out_path,
        n_roots=len(root_paths),
        n_fits=len(by_key),
        keys=tuple(keys),
    )


def read_arm1_digest(path: Path | str) -> Arm1Digest:
    """Parse and validate an Arm 1 source-graph digest file.

    A missing or unreadable file raises ``OSError``; malformed content raises
    ``ValueError``.  Either way the caller stops before any fit.
    """
    target = Path(path)
    document = json.loads(target.read_text(encoding="utf-8"))
    if not isinstance(document, dict):
        raise ValueError(f"{target}: the Arm 1 digest file is not a JSON object")
    schema = document.get("schema")
    if schema != ARM1_DIGEST_SCHEMA:
        raise ValueError(f"{target}: schema {schema!r} is not {ARM1_DIGEST_SCHEMA!r}")
    freeze = _require_digest(document.get("freeze_digest"), f"{target}: freeze_digest")
    device_class = _device_class(document.get("device_class"), f"{target}: device_class")
    raw_graphs = document.get("graphs")
    if not isinstance(raw_graphs, dict) or not raw_graphs:
        raise ValueError(f"{target}: graphs must be a non-empty object")
    graphs: dict[tuple[int, int, int], str] = {}
    for raw_key, raw_digest in raw_graphs.items():
        if type(raw_key) is not str:
            raise ValueError(f"{target}: a graphs key is not a string")
        parts = raw_key.split(",")
        if len(parts) != 3:
            raise ValueError(f"{target}: graphs key {raw_key!r} is not h,fold,floor")
        try:
            key = (int(parts[0]), int(parts[1]), int(parts[2]))
        except ValueError as error:
            raise ValueError(f"{target}: graphs key {raw_key!r} is not h,fold,floor") from error
        if raw_key != f"{key[0]},{key[1]},{key[2]}":
            raise ValueError(f"{target}: graphs key {raw_key!r} is not canonical h,fold,floor")
        if key[0] <= 0 or key[1] < 0 or key[2] <= 0:
            raise ValueError(f"{target}: graphs key {raw_key!r} has a non-positive component")
        if key in graphs:
            raise ValueError(f"{target}: duplicate graphs key {raw_key!r}")
        graphs[key] = _require_digest(raw_digest, f"{target}: graphs[{raw_key!r}]")
    return Arm1Digest(freeze_digest=freeze, device_class=device_class, graphs=graphs)


def check_arm1_source_graphs(
    rebuilt: Mapping[tuple[int, int, int], GraphTensors],
    digest: Arm1Digest,
    *,
    freeze_digest: str | None = None,
    control_device_class: Mapping[str, str | None] | None = None,
) -> None:
    """The pre-fit hard stop: every rebuilt Arm 1 source graph must match the file.

    ``rebuilt`` holds the tensors and node order the control run is about to
    use, keyed ``(horizon, fold_id, df_floor)``.  A key the file requires but
    ``rebuilt`` lacks, a key ``rebuilt`` holds that the file does not mention,
    a digest mismatch, a different freeze (when ``freeze_digest`` is supplied)
    or a different device class (when ``control_device_class`` is supplied)
    stops the run with the offending keys.  The rebuilt keys and the file's
    keys must be the same set.  A partial rebuild is refused.
    """
    if freeze_digest is not None and freeze_digest != digest.freeze_digest:
        raise ValueError(
            f"the Arm 1 digest file records freeze {digest.freeze_digest}, "
            f"not the loaded freeze {freeze_digest}"
        )
    if control_device_class is not None and (
        dict(control_device_class) != dict(digest.device_class)
    ):
        raise ValueError(
            f"the Arm 1 digest file records device class {dict(digest.device_class)!r}, "
            f"not the control run's {dict(control_device_class)!r}"
        )
    missing = sorted(set(digest.graphs) - set(rebuilt))
    unexpected = sorted(set(rebuilt) - set(digest.graphs))
    mismatched = sorted(
        key for key in set(digest.graphs) & set(rebuilt)
        if digest_of_graph(*rebuilt[key]) != digest.graphs[key]
    )
    if missing or unexpected or mismatched:
        raise ValueError(
            "the rebuilt Arm 1 source graphs do not match the digest file: "
            f"missing {missing}, unexpected {unexpected}, mismatched {mismatched}"
        )

