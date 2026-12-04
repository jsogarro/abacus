"""The canonical validation-input bundle: assemble once, persist, load by path (D-092).

Task 6a.EXE pregate 2.  ``CanonicalInputs`` is assembled by the notebook from objects
it already has, written here as a manifest-checked derived artefact, and loaded by
``run-validation --inputs <path>``.  ``src`` never reads provider data directly and
never reaches into the notebook, so this module is the one seam between the two.

WHY A MANIFEST AND NOT JUST FILES
    PR-3.12 requires the out-of-sample run to be authorised by a verified freeze, and
    that is only checkable if the graphs the freeze was selected on are the graphs the
    OOS fits use.  A freeze records digests; those digests are only meaningful if the
    bundle they describe is the bundle that loads.  So every payload file carries a
    SHA-256 in ``manifest.json``, the manifest carries a ``content_digest`` over those
    pairs, and ``load_bundle`` verifies all of it before returning anything.  A
    mismatch raises and names the file or field.

THE THREE GRAPH DIGESTS, AND WHY THEY AGGREGATE
    ``CellFreeze`` carries one ``GraphProvenance`` per ``(horizon, supervision)``, but
    the Arm 1 graph is built per fold, so one digest has to stand for 40.
    ``graph_digest_for`` computes it exactly as D-092 registers:

        SHA-256 over the canonical JSON of the sorted ``(fold_id, digest)`` pairs for
        that horizon at the selected floor.

    Any fold's graph changing moves the cell's digest.  Digesting one representative
    fold would not, and widening ``GraphProvenance`` to a per-fold mapping would
    re-open a record format ``check_freeze`` already validates.

WHAT THIS MODULE IS NOT
    It fits nothing, reads no provider file and runs no search.  It is the payload
    format, the manifest, the loader and the two freeze checks.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import re
import time
from typing import Final, NamedTuple, TypeAlias

import numpy as np
from numpy.typing import NDArray
import pandas as pd
import torch

from ..model.fold_fit import FoldGraph
from ..timing import VALIDATION_LABEL_BOUND, FoldWindow
from .freeze import FreezeRecord
from .graph import GraphRecord
from .power_screen import PowerGraphRecord
from .providers import CanonicalInputs

__all__: tuple[str, ...] = (
    "BUNDLE_SCHEMA",
    "BundleDigests",
    "BundleError",
    "BundleManifest",
    "LoadedBundle",
    "ScoredOrigins",
    "code_digest",
    "fold_graph_from_record",
    "fold_set_digest",
    "graph_digest_for",
    "load_bundle",
    "scored_origins",
    "verify_freeze_graphs",
    "write_bundle",
)

#: Bumped whenever the payload layout changes; the loader refuses anything else.
BUNDLE_SCHEMA: Final = "abacus-canonical-inputs-v1"

MANIFEST: Final = "manifest.json"
INDEX: Final = "index.json"
LEVELS: Final = "levels.npy"
LABEL_KNOWN_AT: Final = "label_known_at.npy"
ENDPOINT_KNOWN_AT: Final = "endpoint_known_at.npy"
PROXY_OLDEST_LEVELS: Final = "proxy_oldest_levels.npy"
ASOF_FRAMES: Final = "asof_frames.npz"
HISTORIES: Final = "histories.npz"
GRAPHS: Final = "graphs.npz"

#: Digest kinds a freeze's ``GraphProvenance`` needs, one per field it carries.
_DIGEST_KINDS: Final = ("candidate_digest", "raw_digest", "final_digest")

_SHA256: Final = re.compile(r"[0-9a-f]{64}")

#: The array dtypes a bundle payload carries.
Array: TypeAlias = NDArray[np.float64] | NDArray[np.int64] | NDArray[np.datetime64]


class BundleError(ValueError):
    """Raised when a bundle is malformed, mismatched or incomplete."""


class BundleDigests(NamedTuple):
    """The four digests and the fallback flag one ``(horizon, fold, floor)`` graph carries."""

    candidate_digest: str
    raw_digest: str
    final_digest: str
    record_digest: str
    fallback: bool


@dataclass(frozen=True)
class BundleManifest:
    """What identifies a bundle: its schema, its code, its folds and its bytes."""

    schema: str
    code_commit: str
    code_digest: str
    fold_set_digest: str
    content_digest: str
    files: tuple[tuple[str, str], ...]
    counts: Mapping[str, int]
    generated_at_utc: str
    environment: Mapping[str, object] | None = None

    def to_json(self) -> dict[str, object]:
        return {
            "schema": self.schema,
            "code_commit": self.code_commit,
            "code_digest": self.code_digest,
            "fold_set_digest": self.fold_set_digest,
            "content_digest": self.content_digest,
            "files": [list(pair) for pair in self.files],
            "counts": dict(self.counts),
            "generated_at_utc": self.generated_at_utc,
            "environment": None if self.environment is None else dict(self.environment),
        }


@dataclass(frozen=True)
class LoadedBundle:
    """A verified bundle: the inputs, the manifest, and each graph's four digests."""

    inputs: CanonicalInputs
    manifest: BundleManifest
    graph_digests: Mapping[tuple[int, int, int], BundleDigests]
    screen: str = "original"


def _canonical_json(value: object) -> bytes:
    """Stable bytes for a digest input: sorted keys, no whitespace, ASCII only."""
    try:
        return json.dumps(
            value, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False
        ).encode("utf-8")
    except (TypeError, ValueError) as error:  # pragma: no cover - defensive
        raise BundleError(f"a digest input is not finite JSON: {error}") from error


def _sha256(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _require_digest(value: object, where: str) -> str:
    if type(value) is not str or not _SHA256.fullmatch(value):
        raise BundleError(f"{where} must be a lowercase SHA-256 hex digest, got {value!r}")
    return value


def code_digest(project_root: str | Path) -> str:
    """SHA-256 over every ``*.py`` under ``src/abacus_core``, path-sorted.

    Deliberately wider than ``materialize``'s top-level-only digest: a bundle's content
    is a function of ``tuning/graph.py``, ``tuning/providers.py`` and ``model/`` as much
    as of the top-level modules, so a subpackage edit must move this digest.
    """
    root = Path(project_root) / "src" / "abacus_core"
    if not root.is_dir():
        raise BundleError(f"no source tree at {root}")
    entries: list[tuple[str, str]] = []
    for path in sorted(root.rglob("*.py")):
        relative = path.relative_to(root).as_posix()
        entries.append((relative, _sha256(path.read_bytes())))
    if not entries:
        raise BundleError(f"no Python sources under {root}")
    return _sha256(_canonical_json(entries))


def _fold_block(window: FoldWindow) -> dict[str, object]:
    """The eight constructor fields, as JSON.  Everything else is derived by ``FoldWindow``."""
    return {
        "fold_id": int(window.fold_id),
        "train_positions": [int(value) for value in window.train_positions],
        "validation_positions": [int(value) for value in window.validation_positions],
        "test_positions": [int(value) for value in window.test_positions],
        "purge_positions": [int(value) for value in window.purge_positions],
        "embargo_positions": [int(value) for value in window.embargo_positions],
        "month_ends": [value.isoformat() for value in window.month_ends],
        "policy_identity": str(window.policy_identity),
    }


def _ints(block: Mapping[str, object], name: str) -> tuple[int, ...]:
    value = block[name]
    if not isinstance(value, list):
        raise BundleError(f"fold field {name} must be a list")
    return tuple(int(item) for item in value)


def _window_from_block(block: Mapping[str, object]) -> FoldWindow:
    try:
        month_ends = block["month_ends"]
        if not isinstance(month_ends, list):
            raise BundleError("fold field month_ends must be a list")
        return FoldWindow(
            train_positions=_ints(block, "train_positions"),
            validation_positions=_ints(block, "validation_positions"),
            test_positions=_ints(block, "test_positions"),
            purge_positions=_ints(block, "purge_positions"),
            embargo_positions=_ints(block, "embargo_positions"),
            month_ends=tuple(pd.Timestamp(str(item)) for item in month_ends),
            policy_identity=str(block["policy_identity"]),
            fold_id=int(str(block["fold_id"])),
        )
    except (KeyError, TypeError, ValueError) as error:
        raise BundleError(f"a fold block is malformed: {error}") from error


def fold_set_digest(inputs: CanonicalInputs) -> str:
    """SHA-256 over every fold's constructor fields, horizon-then-fold sorted."""
    blocks = [
        [int(horizon), _fold_block(window)]
        for horizon in sorted(inputs.folds)
        for window in inputs.folds[horizon]
    ]
    return _sha256(_canonical_json(blocks))


def _typed_edge(edge: object) -> tuple[str, str, int]:
    relation = getattr(edge, "relation", None)
    source = getattr(edge, "source", None)
    target = getattr(edge, "target", None)
    if source is not None and target is not None:
        return str(source), str(target), 0 if relation is None else int(relation)
    if isinstance(edge, (tuple, list)) and len(edge) >= 2:
        rel = int(edge[2]) if len(edge) > 2 else 0
        return str(edge[0]), str(edge[1]), rel
    raise BundleError(f"graph record edge {edge!r} is not a pair")


def fold_graph_from_record(record: GraphRecord | PowerGraphRecord, nodes: Sequence[str]) -> FoldGraph:
    """The engine's unweighted fold graph for one record, in ``build_edge_index`` order.

    ``FoldGraph`` carries ``edge_index``, ``edge_type`` and ``df_floor`` and no weights.
    An original-screen ``GraphRecord`` stamps every edge relation 0. A
    ``PowerGraphRecord`` carries relation 0 and relation 1 from the two BH
    thresholds. Columns stay sorted by ``(source position, target position)``.
    """
    order = tuple(str(node) for node in nodes)
    if len(set(order)) != len(order):
        raise BundleError("the node order repeats a node")
    if tuple(str(node) for node in record.node_set) != order:
        raise BundleError(
            f"h={record.horizon} fold {record.fold_id} floor {record.floor}: the record's "
            "node set is not the bundle's node order"
        )
    position = {node: index for index, node in enumerate(order)}
    rows: list[tuple[int, int, int]] = []
    pairs: list[tuple[int, int]] = []
    for edge in record.final_edges:
        source, target, relation = _typed_edge(edge)
        if source not in position or target not in position:
            raise BundleError(
                f"h={record.horizon} fold {record.fold_id} floor {record.floor}: edge "
                f"{source}->{target} names a node outside the bundle's node order"
            )
        src, tgt = position[source], position[target]
        rows.append((src, tgt, relation))
        pairs.append((src, tgt))
    if len(set(pairs)) != len(pairs):
        raise BundleError(
            f"h={record.horizon} fold {record.fold_id} floor {record.floor}: a duplicate edge"
        )
    rows.sort()
    index = torch.tensor(
        [[row[0] for row in rows], [row[1] for row in rows]], dtype=torch.int64
    ).reshape(2, len(rows))
    edge_type = torch.tensor([row[2] for row in rows], dtype=torch.int64)
    return FoldGraph(
        edge_index=index,
        edge_type=edge_type,
        df_floor=int(record.floor),
        record_digest=_require_digest(record.record_digest, "record.record_digest"),
    )


class ScoredOrigins(NamedTuple):
    """What PR-3.14's trim keeps at one horizon: the folds, their origins, and the scored subset."""

    folds: tuple[int, ...]
    evaluated: tuple[str, ...]
    scored: tuple[str, ...]


def scored_origins(bundle: LoadedBundle, horizon: int) -> ScoredOrigins:
    """The folds and origins one cell's horizon is *scored* over, after PR-3.14's trim.

    The engine fits every validation fold but scores only the origins
    ``search.scoring_membership`` keeps, and the 6a.EXE validation matrix enumerates the
    trimmed folds.  A freeze naming the untrimmed set would therefore authorise a spec the
    matrix refuses to enumerate, so this returns the trimmed folds as well as the labels.
    ``scored`` is a subset of ``evaluated``.
    """
    from ..timing import scoreable_validation_origins

    windows = tuple(sorted(bundle.inputs.folds.get(horizon, ()), key=lambda window: window.fold_id))
    if not windows:
        raise BundleError(f"the bundle holds no folds at h={horizon}")
    trim = scoreable_validation_origins(windows, horizon)
    kept = set(trim.fold_ids)
    # ``trim.positions`` are grid positions, so membership is a position test.
    scored_positions = set(trim.positions)
    folds: list[int] = []
    evaluated: list[str] = []
    scored: list[str] = []
    for window in windows:
        if window.fold_id not in kept:
            continue
        folds.append(int(window.fold_id))
        for position in window.test_positions:
            label = pd.Timestamp(window.month_ends[position]).strftime("%Y-%m")
            evaluated.append(label)
            if position in scored_positions:
                scored.append(label)
    if not scored:
        raise BundleError(f"h={horizon}: PR-3.14's trim keeps no scoreable origin")
    return ScoredOrigins(folds=tuple(folds), evaluated=tuple(evaluated), scored=tuple(scored))


def _require_bool(value: object, where: str) -> bool:
    if type(value) is not bool:
        raise BundleError(f"{where} must be true or false, not {value!r}")
    return value


def _pairs_digest(pairs: Sequence[tuple[str, str]]) -> str:
    return _sha256(_canonical_json(sorted([str(a), str(b)] for a, b in pairs)))


def _graph_digests(record: GraphRecord | PowerGraphRecord) -> BundleDigests:
    if isinstance(record, PowerGraphRecord):
        return BundleDigests(
            candidate_digest=_require_digest(record.candidate_digest, "PowerGraphRecord.candidate_digest"),
            raw_digest=_require_digest(record.raw_digest, "PowerGraphRecord.raw_digest"),
            final_digest=_require_digest(record.final_digest, "PowerGraphRecord.final_digest"),
            record_digest=_require_digest(record.record_digest, "PowerGraphRecord.record_digest"),
            fallback=bool(record.fallback),
        )
    return BundleDigests(
        candidate_digest=_pairs_digest(record.candidates),
        raw_digest=_pairs_digest(record.raw_survivors),
        final_digest=_require_digest(record.final_edges_digest, "GraphRecord.final_edges_digest"),
        record_digest=_require_digest(record.record_digest, "GraphRecord.record_digest"),
        fallback=bool(record.fallback),
    )


def _in_node_order(frame: pd.DataFrame, nodes: Sequence[str], what: str) -> None:
    """Refuse a named frame whose columns are not ``nodes`` in order.

    The frames are stored as bare ``.npy`` arrays and rebuilt with ``columns=nodes``,
    so a named frame in another order would round-trip to a digest-valid bundle with
    its values under the wrong names.  ``CanonicalInputs`` checks the names, not the
    order, so the check belongs here, where the order is what the format assumes.
    """
    if list(frame.columns) != list(nodes):
        raise BundleError(
            f"{what} columns are not node_ids in order: "
            f"{[str(column) for column in frame.columns][:4]}... != {list(nodes)[:4]}..."
        )


def _grid(levels: pd.DataFrame) -> pd.PeriodIndex:
    if not isinstance(levels.index, pd.PeriodIndex) or levels.index.freqstr != "M":
        raise BundleError("levels must be indexed by a monthly PeriodIndex")
    return levels.index


def _check_same_grid(frame: pd.DataFrame, grid: pd.PeriodIndex, where: str) -> None:
    if not isinstance(frame.index, pd.PeriodIndex) or not frame.index.equals(grid):
        raise BundleError(f"{where} must share the levels month grid")


def _series_positions(series: "pd.Series[float]", grid: pd.PeriodIndex, where: str) -> NDArray[np.int64]:
    """The series' grid positions, so a history round-trips exactly and its prefix is checked."""
    if not isinstance(series.index, pd.PeriodIndex) or not series.index.equals(
        grid[: len(series)]
    ):
        raise BundleError(f"{where} must be a prefix of the levels month grid")
    return np.arange(len(series), dtype=np.int64)


def _write_npy(path: Path, array: Array) -> None:
    np.save(path, np.asarray(array))


def _write_npz(path: Path, arrays: Mapping[str, Array]) -> None:
    with path.open("wb") as handle:
        np.savez(handle, **{name: np.asarray(value) for name, value in arrays.items()})


def write_bundle(
    inputs: CanonicalInputs,
    records: Sequence[GraphRecord | PowerGraphRecord],
    out: str | Path,
    *,
    code_commit: str,
    project_root: str | Path,
    generated_at_utc: str | None = None,
    environment: Mapping[str, object] | None = None,
    screen: str = "original",
) -> str:
    """Write ``inputs`` plus its graph records as a verified bundle; return its content digest.

    ``records`` must cover exactly the keys of ``inputs.graphs``: a bundle whose graphs
    and graph records disagree is refused rather than written, because the freeze check
    would then verify one set of digests against a different set of edges.
    """
    if not isinstance(code_commit, str) or not code_commit.strip():
        raise BundleError("code_commit must be a nonempty string")
    target = Path(out)
    if target.exists():
        raise BundleError(f"{target} already exists; write a new bundle to a new root")
    grid = _grid(inputs.levels)
    nodes = tuple(inputs.node_ids)
    _in_node_order(inputs.levels, nodes, LEVELS)
    if inputs.endpoint_known_at is not None:
        _in_node_order(inputs.endpoint_known_at, nodes, ENDPOINT_KNOWN_AT)
    if inputs.proxy_oldest_levels is not None:
        _in_node_order(inputs.proxy_oldest_levels, nodes, PROXY_OLDEST_LEVELS)
    for position, frame in inputs.asof_frames.items():
        _in_node_order(frame, nodes, f"asof_frames[{position}]")

    if screen not in ("original", "power"):
        raise BundleError(f"screen must be 'original' or 'power', got {screen!r}")
    by_key: dict[tuple[int, int, int], GraphRecord | PowerGraphRecord] = {}
    for record in records:
        if isinstance(record, PowerGraphRecord) != (screen == "power"):
            raise BundleError(f"graph record type does not match screen {screen!r}")
        key = (int(record.horizon), int(record.fold_id), int(record.floor))
        if key in by_key:
            raise BundleError(f"two graph records for {key}")
        by_key[key] = record
    if set(by_key) != set(inputs.graphs):
        missing = sorted(set(inputs.graphs) - set(by_key))[:5]
        extra = sorted(set(by_key) - set(inputs.graphs))[:5]
        raise BundleError(
            f"graph records do not cover the bundle's graphs; missing {missing}, unexpected {extra}"
        )
    for key, graph in inputs.graphs.items():
        if graph.df_floor != key[2]:
            raise BundleError(f"graph {key} records floor {graph.df_floor}, not its key's {key[2]}")
        # The digest attests to the record's edges, so the tensors the engine fits on must
        # be those same edges.  Without this, a graph and its record could disagree and the
        # freeze would vouch for edges no fit ever saw.
        expected = fold_graph_from_record(by_key[key], nodes)
        if graph.edge_index.tolist() != expected.edge_index.tolist():
            raise BundleError(
                f"graph {key} does not carry the edges its record names "
                f"({graph.edge_index.shape[1]} against {expected.edge_index.shape[1]})"
            )
        if graph.edge_type.tolist() != expected.edge_type.tolist():
            raise BundleError(f"graph {key} does not carry its record's relation types")
        # The label alone cannot tell one fold's floor-15 graph from another's, so a
        # graph that names its record must name *this* record.
        if graph.record_digest and graph.record_digest != expected.record_digest:
            raise BundleError(
                f"graph {key} names record {graph.record_digest}, but its own record is "
                f"{expected.record_digest}"
            )

    target.mkdir(parents=True)
    digests: dict[str, str] = {}

    def record_file(name: str) -> None:
        digests[name] = _sha256((target / name).read_bytes())

    # --- scalar structure -------------------------------------------------
    index: dict[str, object] = {
        "schema": BUNDLE_SCHEMA,
        "node_ids": list(nodes),
        "seasonal_nodes": list(inputs.seasonal_nodes),
        "target_nodes": [int(value) for value in inputs.target_nodes],
        "lag_months": int(inputs.lag_months),
        "label_bound": str(inputs.label_bound),
        "default_label_bound": str(VALIDATION_LABEL_BOUND),
        "grid": [str(period) for period in grid],
        "proxy_nodes": list(inputs.proxy_nodes),
        "proxy_first_vintage": (
            None
            if inputs.proxy_first_vintage is None
            else {name: str(value) for name, value in inputs.proxy_first_vintage.items()}
        ),
        "folds": {
            str(int(horizon)): [_fold_block(window) for window in inputs.folds[horizon]]
            for horizon in sorted(inputs.folds)
        },
        "asof_positions": sorted(int(position) for position in inputs.asof_frames),
        "cpi_positions": sorted(int(position) for position in inputs.cpi_histories),
        "component_positions": sorted(int(position) for position in inputs.component_histories),
        **({"screen": screen} if screen != "original" else {}),
        "graphs": [
            {
                "horizon": int(horizon),
                "fold_id": int(fold_id),
                "df_floor": int(floor),
                "candidate_digest": _graph_digests(by_key[(horizon, fold_id, floor)]).candidate_digest,
                "raw_digest": _graph_digests(by_key[(horizon, fold_id, floor)]).raw_digest,
                "final_digest": _graph_digests(by_key[(horizon, fold_id, floor)]).final_digest,
                "record_digest": _graph_digests(by_key[(horizon, fold_id, floor)]).record_digest,
                "fallback": _graph_digests(by_key[(horizon, fold_id, floor)]).fallback,
            }
            for horizon, fold_id, floor in sorted(inputs.graphs)
        ],
    }
    (target / INDEX).write_bytes(_canonical_json(index))
    record_file(INDEX)

    # --- frames -----------------------------------------------------------
    _write_npy(target / LEVELS, inputs.levels.to_numpy(dtype=np.float64))
    record_file(LEVELS)
    _write_npy(
        target / LABEL_KNOWN_AT,
        np.array([pd.Timestamp(value).value for value in inputs.label_known_at], dtype=np.int64),
    )
    record_file(LABEL_KNOWN_AT)

    if inputs.endpoint_known_at is not None:
        _check_same_grid(inputs.endpoint_known_at, grid, "endpoint_known_at")
        _write_npy(
            target / ENDPOINT_KNOWN_AT,
            inputs.endpoint_known_at.to_numpy(dtype="datetime64[ns]"),
        )
        record_file(ENDPOINT_KNOWN_AT)
    # ``None`` is a legitimate value: ``providers`` already treats it as "no publication
    # mask" and passes ``label_known_by=None``.  The bundle must not be stricter than the
    # provider that will read it.

    if inputs.proxy_oldest_levels is None:
        if inputs.proxy_nodes:
            raise BundleError("proxy nodes need proxy_oldest_levels")
    else:
        _check_same_grid(inputs.proxy_oldest_levels, grid, "proxy_oldest_levels")
        _write_npy(target / PROXY_OLDEST_LEVELS, inputs.proxy_oldest_levels.to_numpy(dtype=np.float64))
        record_file(PROXY_OLDEST_LEVELS)

    asof_arrays: dict[str, Array] = {}
    for position in sorted(inputs.asof_frames):
        frame = inputs.asof_frames[position]
        if tuple(frame.columns) != nodes:
            raise BundleError(f"asof frame {position} does not carry the node order")
        _check_same_grid(frame, grid, f"asof frame {position}")
        asof_arrays[f"asof_{int(position)}"] = frame.to_numpy(dtype=np.float64)
    _write_npz(target / ASOF_FRAMES, asof_arrays)
    record_file(ASOF_FRAMES)

    history_arrays: dict[str, Array] = {}
    for position in sorted(inputs.cpi_histories):
        series = inputs.cpi_histories[position]
        _series_positions(series, grid, f"cpi history {position}")
        history_arrays[f"cpi_{int(position)}"] = series.to_numpy(dtype=np.float64)
    for position in sorted(inputs.component_histories):
        for node, series in inputs.component_histories[position].items():
            _series_positions(series, grid, f"component history {position}/{node}")
            history_arrays[f"comp_{int(position)}_{node}"] = series.to_numpy(dtype=np.float64)
    _write_npz(target / HISTORIES, history_arrays)
    record_file(HISTORIES)

    graph_arrays: dict[str, Array] = {}
    for horizon, fold_id, floor in sorted(inputs.graphs):
        graph = inputs.graphs[(horizon, fold_id, floor)]
        stem = f"g_{int(horizon)}_{int(fold_id)}_{int(floor)}"
        graph_arrays[f"{stem}_edge_index"] = graph.edge_index.detach().cpu().numpy().astype(np.int64)
        graph_arrays[f"{stem}_edge_type"] = graph.edge_type.detach().cpu().numpy().astype(np.int64)
    _write_npz(target / GRAPHS, graph_arrays)
    record_file(GRAPHS)

    # --- manifest last ----------------------------------------------------
    content_digest = _sha256(_canonical_json(sorted(digests.items())))
    manifest = BundleManifest(
        schema=BUNDLE_SCHEMA,
        code_commit=code_commit,
        code_digest=code_digest(project_root),
        fold_set_digest=fold_set_digest(inputs),
        content_digest=content_digest,
        files=tuple(sorted(digests.items())),
        counts={
            "folds": sum(len(windows) for windows in inputs.folds.values()),
            "horizons": len(inputs.folds),
            "graphs": len(inputs.graphs),
            "asof_frames": len(inputs.asof_frames),
            "cpi_histories": len(inputs.cpi_histories),
            "component_histories": len(inputs.component_histories),
            "nodes": len(nodes),
        },
        generated_at_utc=generated_at_utc
        or time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        environment=None if environment is None else dict(environment),
    )
    (target / MANIFEST).write_bytes(_canonical_json(manifest.to_json()))
    return content_digest


def _read_manifest(target: Path) -> BundleManifest:
    path = target / MANIFEST
    if not path.is_file():
        raise BundleError(f"{target} holds no {MANIFEST}; it is not a finished bundle")
    try:
        document = json.loads(path.read_bytes())
    except (OSError, ValueError) as error:
        raise BundleError(f"{MANIFEST} is unreadable: {error}") from error
    if not isinstance(document, dict):
        raise BundleError(f"{MANIFEST} must be a JSON object")
    schema = document.get("schema")
    if schema != BUNDLE_SCHEMA:
        raise BundleError(f"bundle schema {schema!r} is not {BUNDLE_SCHEMA!r}")
    files = document.get("files")
    if not isinstance(files, list):
        raise BundleError(f"{MANIFEST} carries no file digests")
    pairs = tuple((str(name), _require_digest(digest, f"digest of {name}")) for name, digest in files)
    counts = document.get("counts")
    if not isinstance(counts, dict):
        raise BundleError(f"{MANIFEST} carries no counts")
    environment = document.get("environment")
    if environment is not None and not isinstance(environment, dict):
        raise BundleError(f"{MANIFEST} carries an environment that is not an object")
    return BundleManifest(
        schema=str(schema),
        code_commit=str(document.get("code_commit", "")),
        code_digest=_require_digest(document.get("code_digest"), "code_digest"),
        fold_set_digest=_require_digest(document.get("fold_set_digest"), "fold_set_digest"),
        content_digest=_require_digest(document.get("content_digest"), "content_digest"),
        files=pairs,
        counts={str(name): int(value) for name, value in counts.items()},
        generated_at_utc=str(document.get("generated_at_utc", "")),
        environment=None if environment is None else {str(name): value for name, value in environment.items()},
    )


def load_bundle(path: str | Path) -> LoadedBundle:
    """Read and verify a bundle, then rebuild its ``CanonicalInputs``.

    Every payload file's digest is checked against the manifest and the manifest's
    ``content_digest`` against those pairs, before a single value is interpreted.  A
    mismatch names the file, so a hand-edited or half-written bundle is refused rather
    than loaded.
    """
    target = Path(path)
    if not target.is_dir():
        raise BundleError(f"{target} is not a bundle directory")
    manifest = _read_manifest(target)
    listed = {name for name, _digest in manifest.files} | {MANIFEST}
    for name, digest in manifest.files:
        candidate = target / name
        if not candidate.is_file():
            raise BundleError(f"{name} is missing from the bundle")
        if _sha256(candidate.read_bytes()) != digest:
            raise BundleError(f"{name} does not match its manifest digest")
    if _sha256(_canonical_json(sorted(manifest.files))) != manifest.content_digest:
        raise BundleError("the manifest's content_digest does not match its file digests")
    # A file the manifest does not name is not part of the bundle, so nothing verified it.
    # Refusing it stops an extra payload travelling with a bundle whose digest is clean.
    unlisted = sorted(
        child.name for child in target.iterdir() if child.is_file() and child.name not in listed
    )
    if unlisted:
        raise BundleError(f"the bundle holds files its manifest does not name: {unlisted}")

    index = json.loads((target / INDEX).read_bytes())
    screen = index.get("screen", "original")
    if screen not in ("original", "power"):
        raise BundleError(f"unknown bundle screen {screen!r}")
    grid = pd.PeriodIndex([str(period) for period in index["grid"]], freq="M")
    nodes = tuple(str(name) for name in index["node_ids"])

    levels = pd.DataFrame(np.load(target / LEVELS), index=grid, columns=list(nodes))
    label_known_at = tuple(
        pd.Timestamp(value) for value in np.load(target / LABEL_KNOWN_AT).tolist()
    )
    endpoint_known_at = (
        pd.DataFrame(np.load(target / ENDPOINT_KNOWN_AT), index=grid, columns=list(nodes))
        if (target / ENDPOINT_KNOWN_AT).is_file()
        else None
    )
    proxy_oldest_levels = (
        pd.DataFrame(np.load(target / PROXY_OLDEST_LEVELS), index=grid, columns=list(nodes))
        if (target / PROXY_OLDEST_LEVELS).is_file()
        else None
    )

    with np.load(target / ASOF_FRAMES) as asof:
        asof_frames = {
            int(position): pd.DataFrame(asof[f"asof_{position}"], index=grid, columns=list(nodes))
            for position in index["asof_positions"]
        }
    with np.load(target / HISTORIES) as histories:
        cpi_histories = {
            int(position): pd.Series(histories[f"cpi_{position}"], index=grid[: len(histories[f"cpi_{position}"])])
            for position in index["cpi_positions"]
        }
        component_histories: dict[int, dict[str, pd.Series[float]]] = {
            int(position): {} for position in index["component_positions"]
        }
        for key in histories.files:
            if not key.startswith("comp_"):
                continue
            _, position, node = key.split("_", 2)
            values = histories[key]
            component_histories[int(position)][node] = pd.Series(
                values, index=grid[: len(values)]
            )

    graphs: dict[tuple[int, int, int], FoldGraph] = {}
    digests: dict[tuple[int, int, int], BundleDigests] = {}
    with np.load(target / GRAPHS) as arrays:
        for block in index["graphs"]:
            key = (int(block["horizon"]), int(block["fold_id"]), int(block["df_floor"]))
            stem = f"g_{key[0]}_{key[1]}_{key[2]}"
            graphs[key] = FoldGraph(
                edge_index=torch.from_numpy(arrays[f"{stem}_edge_index"]),
                edge_type=torch.from_numpy(arrays[f"{stem}_edge_type"]),
                df_floor=key[2],
                record_digest=_require_digest(block["record_digest"], f"{key} record_digest"),
            )
            digests[key] = BundleDigests(
                candidate_digest=_require_digest(block["candidate_digest"], f"{key} candidate_digest"),
                raw_digest=_require_digest(block["raw_digest"], f"{key} raw_digest"),
                final_digest=_require_digest(block["final_digest"], f"{key} final_digest"),
                record_digest=_require_digest(block["record_digest"], f"{key} record_digest"),
                fallback=_require_bool(block["fallback"], f"{key} fallback"),
            )

    folds = {
        int(horizon): tuple(_window_from_block(block) for block in blocks)
        for horizon, blocks in index["folds"].items()
    }
    proxy_first_vintage = (
        None
        if index["proxy_first_vintage"] is None
        else {str(name): pd.Timestamp(value) for name, value in index["proxy_first_vintage"].items()}
    )

    inputs = CanonicalInputs(
        folds=folds,
        asof_frames=asof_frames,
        cpi_histories=cpi_histories,
        component_histories=component_histories,
        levels=levels,
        node_ids=nodes,
        seasonal_nodes=tuple(str(name) for name in index["seasonal_nodes"]),
        target_nodes=tuple(int(value) for value in index["target_nodes"]),
        lag_months=int(index["lag_months"]),
        label_known_at=label_known_at,
        graphs=graphs,
        # Stored as an ISO string and rebuilt as a Timestamp: DateLike admits str, but a
        # round trip that returns a different type would make two identical bundles unequal.
        label_bound=pd.Timestamp(str(index["label_bound"])),
        endpoint_known_at=endpoint_known_at,
        proxy_nodes=tuple(str(name) for name in index["proxy_nodes"]),
        proxy_first_vintage=proxy_first_vintage,
        proxy_oldest_levels=proxy_oldest_levels,
    )
    if fold_set_digest(inputs) != manifest.fold_set_digest:
        raise BundleError("the rebuilt fold set does not match the manifest's fold_set_digest")
    # The label bound is what stops a validation label reaching past 2009-12.  The manifest
    # records it *and* the approved value, so a bundle built under another bound is refused
    # here rather than quietly scoring labels the validation period must not see.
    approved_bound = pd.Timestamp(str(index["default_label_bound"])).to_period("M")
    if approved_bound != pd.Timestamp(str(VALIDATION_LABEL_BOUND)).to_period("M"):
        raise BundleError(
            f"the bundle was written against label bound {approved_bound}, not the approved "
            f"{VALIDATION_LABEL_BOUND}"
        )
    if pd.Timestamp(str(inputs.label_bound)).to_period("M") != approved_bound:
        raise BundleError(
            f"the bundle's label bound is {inputs.label_bound}, not the approved "
            f"{VALIDATION_LABEL_BOUND}"
        )
    return LoadedBundle(inputs=inputs, manifest=manifest, graph_digests=digests, screen=screen)


def graph_digest_for(bundle: LoadedBundle, horizon: int, floor: int, kind: str) -> str:
    """One cell's graph digest: SHA-256 over the sorted ``(fold_id, digest)`` pairs (D-092).

    ``kind`` is one of ``candidate_digest``, ``raw_digest``, ``final_digest``.  Raises
    when the bundle holds no graph for that horizon at that floor, rather than returning
    a value computed over an empty set.
    """
    if kind not in _DIGEST_KINDS:
        raise BundleError(f"digest kind {kind!r} is not one of {_DIGEST_KINDS}")
    pairs = [
        [int(fold_id), getattr(digests, kind)]
        for (h, fold_id, f), digests in bundle.graph_digests.items()
        if h == int(horizon) and f == int(floor)
    ]
    if not pairs:
        raise BundleError(f"the bundle holds no graph for horizon {horizon} at df floor {floor}")
    return _sha256(_canonical_json(sorted(pairs)))


def verify_freeze_graphs(bundle: LoadedBundle, record: FreezeRecord) -> None:
    """Refuse a freeze whose ``GraphProvenance`` disagrees with this bundle.

    Every cell is checked at the floor its own selected configuration names.  A mismatch
    names the cell, the horizon, the floor and both digests, so a graph rebuilt after
    the freeze cannot pass as the graph the settings were selected on.
    """
    for cell_freeze in record.cells:
        horizon = int(cell_freeze.cell.horizon)
        floor = int(cell_freeze.selected.df_floor)
        provenance = cell_freeze.graph
        if int(provenance.df_floor) != floor:
            raise BundleError(
                f"cell h={horizon} {cell_freeze.cell.supervision}: the graph provenance records "
                f"floor {provenance.df_floor}, but the selected configuration is floor {floor}"
            )
        for kind in _DIGEST_KINDS:
            frozen = _require_digest(getattr(provenance, kind), f"{kind} of h={horizon}")
            recomputed = graph_digest_for(bundle, horizon, floor, kind)
            if frozen != recomputed:
                raise BundleError(
                    f"cell h={horizon} {cell_freeze.cell.supervision} floor {floor}: {kind} "
                    f"disagrees with the bundle (frozen {frozen}, bundle {recomputed})"
                )
