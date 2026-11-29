"""Phase 3 as a one-time, manifest-checked build (Tasks 1.3.0, 3.1.1, 3.1.2, 3.1.3, 3.4.2, D-033).

``build_phase3`` computes, from the frozen inputs only, what the notebook computes inline today and with
the same functions: the as-of histories and their Arm 1 transforms, the Granger HAC-Wald tables, the raw
and final BH edge sets.  ``write_phase3`` publishes it as a directory of ``.npy`` arrays and canonical JSON
under a manifest of SHA-256 digests; ``load_phase3`` verifies all of it and returns the same build;
``check_phase3`` rebuilds and compares every file digest.  A store that is absent, corrupt or stale raises:
nothing here falls back to computing.

Format: one float64 C-contiguous ``.npy`` per frame, one ``.npy`` per Granger column per horizon (string
columns as integer codes through a vocabulary in ``layout.json``), edge sets as canonical JSON.  Never npz,
gzip or text floats: zip timestamps and decimal rounding would break byte identity.  The fixed-b reference
arrays are stored while they total at most ``FIXEDB_STORE_LIMIT_BYTES``; above that only their keys and
digest are stored and ``Phase3Build.regenerate_fixedb`` rebuilds them (they are seed-deterministic).

``python -m abacus_core.phase3_build build|check --project-root P --out DIR [--workers N]``.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
import tempfile
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Final, TypeAlias

import numpy as np
import numpy.typing as npt
import pandas as pd
from threadpoolctl import threadpool_limits

from abacus_core import arm1_graph, asof_history
from abacus_core.experiment_contracts import EdgeSet
from abacus_core.model.graph_parallel import (
    Key,
    KeyRecorder,
    Ref,
    assert_single_thread,
    build_fixedb_refs,
    environment_record,
    fixedb_digest,
    graph_workers,
    parallel_map,
    tables_digest,
)
from abacus_core.tuning.bundle import _canonical_json, _sha256, code_digest

__all__ = (
    "FULL_SPEC",
    "Phase3Build",
    "Phase3BundleError",
    "Phase3Spec",
    "build_phase3",
    "check_phase3",
    "load_phase3",
    "write_phase3",
)

SCHEMA: Final = "abacus-phase3-bundle-v1"
MANIFEST: Final = "manifest.json"
LAYOUT: Final = "layout.json"
FIXEDB_STORE_LIMIT_BYTES: Final = 256 * 10**6
EVENTS_CSV: Final = "data/derived-v5/master_events.csv"
FEATURES_CSV: Final = "data/derived-v5/master_features_source-preview-v5-monthly-native-level-v1.csv"
FROZEN_CONFIG: Final = "config/frozen_series_config_v1.json"
REGISTRY_CONFIG: Final = "config/alfred_series.json"
METADATA_CONFIG: Final = "config/series_config_metadata_v1.json"
INPUT_FILES: Final = (EVENTS_CSV, FEATURES_CSV, FROZEN_CONFIG, REGISTRY_CONFIG, METADATA_CONFIG)
FRAME_KINDS: Final = ("hist", "z", "d")
FULL_FOLDS: Final = 104

Pair: TypeAlias = tuple[str, str]
EdgePair: TypeAlias = tuple[EdgeSet, dict[str, object]]
Json: TypeAlias = dict[str, object]


class Phase3BundleError(ValueError):
    """The store is absent, malformed, stale or differs from a rebuild; the message names the file or field."""


@dataclass(frozen=True)
class Phase3Spec:
    """Which folds and horizons to build; the default is the notebook's 104 folds and four horizons."""

    fold_ids: tuple[int, ...] = tuple(range(FULL_FOLDS))
    horizons: tuple[int, ...] = arm1_graph.HORIZONS
    frozen_sha256: str = asof_history.t311_FROZEN_CONFIG_SHA256

    def to_json(self) -> Json:
        return {"fold_ids": list(self.fold_ids), "horizons": list(self.horizons), "frozen_sha256": self.frozen_sha256}

    @classmethod
    def from_json(cls, value: object) -> Phase3Spec:
        if not isinstance(value, dict):
            raise Phase3BundleError("layout.json: spec is not an object")
        return cls(
            fold_ids=tuple(int(v) for v in value["fold_ids"]),
            horizons=tuple(int(v) for v in value["horizons"]),
            frozen_sha256=str(value["frozen_sha256"]),
        )


FULL_SPEC: Final = Phase3Spec()


@dataclass
class Phase3Build:
    """Everything the notebook's Phase 3 cells hold, as plain data; edge sets are re-derived on demand."""

    spec: Phase3Spec
    project_root: Path
    nodes: tuple[str, ...]
    overlap_pairs: tuple[Pair, ...]
    month_ends: pd.DatetimeIndex
    asof: dict[int, pd.Timestamp]
    hist: dict[int, pd.DataFrame]
    z: dict[int, pd.DataFrame]
    d: dict[int, pd.DataFrame]
    proxy: dict[int, tuple[str, ...]]
    tables: dict[Key, pd.DataFrame]
    raw_json: dict[Key, Json]
    final_json: dict[Key, Json]
    family: tuple[Pair, ...]
    fixedb: dict[Key, Ref]
    fixedb_keys: tuple[Key, ...]
    fixedb_digest: str
    tables_digest: str
    edges_digest: str
    code_digest: str
    input_digests: dict[str, str]
    environment: Json
    stage_seconds: dict[str, float] = field(default_factory=dict)

    def folds(self) -> dict[int, tuple[object, ...]]:
        return {h: arm1_graph.rolling_folds_for_horizon(self.month_ends, h) for h in self.spec.horizons}

    def _derive(self) -> tuple[dict[Key, EdgePair], dict[Key, EdgePair]]:
        return _derive_edges(self.tables, self.z, self.folds(), self.nodes, self.overlap_pairs)

    def raw_edges(self) -> dict[Key, EdgePair]:
        """The raw (EdgeSet, record) per (fold, h), re-derived from the stored tables and checked against the stored JSON."""
        raw, _final = self._derive()
        _same_json(raw, self.raw_json, "raw edges")
        return raw

    def final_edges(self) -> dict[Key, EdgePair]:
        """The final (EdgeSet, record) per (fold, h), re-derived from the stored tables and z and checked against the stored JSON."""
        _raw, final = self._derive()
        _same_json(final, self.final_json, "final edges")
        return final

    def edge_cache(self) -> dict[Key, dict[str, object]]:
        """The D-033 edge cache the notebook builds, from the verified final edges."""
        cache: dict[Key, dict[str, object]] = arm1_graph.build_edge_cache(
            self.folds(), self.final_edges(), self.tables, list(self.overlap_pairs), list(self.nodes),
        )
        return cache

    def regenerate_fixedb(self, workers: int) -> dict[Key, Ref]:
        """The fixed-b references when the store held only their keys; refuses a result whose digest differs."""
        refs = build_fixedb_refs(self.fixedb_keys, arm1_graph.fixedb_reference, workers, {})
        if fixedb_digest(refs) != self.fixedb_digest:
            raise Phase3BundleError("regenerated fixed-b references differ from the recorded fixedb_digest")
        return dict(refs)


# ---------------------------------------------------------------------------------------------- inputs


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def input_digests(project_root: Path) -> dict[str, str]:
    """SHA-256 of every frozen input file, keyed by its path under the project root."""
    found: dict[str, str] = {}
    for relative in INPUT_FILES:
        path = project_root / relative
        if not path.is_file():
            raise Phase3BundleError(f"frozen input missing: {relative}")
        found[relative] = _file_sha256(path)
    return found


@dataclass(frozen=True)
class _Inputs:
    frozen: dict[str, object]
    flags: dict[str, str]
    nodes: tuple[str, ...]
    policies: dict[str, dict[str, object]]
    first_vintages: dict[str, str]
    events: dict[str, pd.DataFrame]
    month_ends: pd.DatetimeIndex
    overlap: tuple[Pair, ...]


def _load_inputs(root: Path, spec: Phase3Spec) -> _Inputs:
    frozen = asof_history.load_frozen_config(root / FROZEN_CONFIG, spec.frozen_sha256)
    flags: dict[str, str] = asof_history.arm1_flags(frozen)
    nodes = (frozen["node_set"]["target"], *frozen["node_set"]["predictors"])
    registry = json.loads((root / REGISTRY_CONFIG).read_text(encoding="utf-8"))
    meta = json.loads((root / METADATA_CONFIG).read_text(encoding="utf-8"))
    by_id = {row["id"]: row for row in registry["series"]}
    policies: dict[str, dict[str, object]] = {}
    for series in nodes:
        row, series_spec = by_id[series], frozen["series"][series]
        policies[series] = {
            "series": series,
            "native_cadence": row["native_cadence"],
            "mode": row["aggregation"]["mode"],
            "period_policy": row["period_policy"],
            "cross_month_week": row["aggregation"]["cross_month_week"],
            "L_s": series_spec["publication_lag_months"],
            "arm1_class": series_spec["arm1_class"],
            "log_or_arcsinh": series_spec.get("log_or_arcsinh"),
            "vintage_class": meta["series"][series]["vintage_class"],
        }
    first_vintages = {series: meta["series"][series]["first_vintage"] for series in nodes}
    events: dict[str, pd.DataFrame] = asof_history.load_events_by_series(root / EVENTS_CSV, nodes)
    origin = pd.read_csv(root / FEATURES_CSV, usecols=["origin"])["origin"]
    month_ends = pd.DatetimeIndex(pd.to_datetime(origin)).drop_duplicates().sort_values()
    overlap = tuple((str(a), str(b)) for a, b in frozen["construction_overlap_pairs"])
    return _Inputs(frozen, flags, tuple(nodes), policies, first_vintages, events, month_ends, overlap)


# ----------------------------------------------------------------------------------------------- edges


def _derive_edges(
    tables: Mapping[Key, pd.DataFrame], z: Mapping[int, pd.DataFrame],
    folds: Mapping[int, Sequence[object]], nodes: Sequence[str], overlap: Sequence[Pair],
) -> tuple[dict[Key, EdgePair], dict[Key, EdgePair]]:
    """The notebook's 3.1.3 and 3.4.2 loops: raw BH edge sets, then the final graphs with the fallback."""
    raw: dict[Key, EdgePair] = {}
    final: dict[Key, EdgePair] = {}
    for fold_id, h in sorted(tables):
        raw[(fold_id, h)] = arm1_graph.raw_arm1_edgeset(
            tables[(fold_id, h)], folds[h][fold_id], h, list(nodes), list(overlap),
        )
    for fold_id, h in sorted(raw):
        raw_es, raw_rec = raw[(fold_id, h)]
        final[(fold_id, h)] = arm1_graph.final_arm1_graph(
            raw_es, raw_rec, z[fold_id], raw_es.fold, h, raw_rec["node_set"], raw_es.excluded_pairs,
        )
    return raw, final


def _jsonable(value: object) -> object:
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, bool) or value is None or isinstance(value, str):
        return value
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        return value if np.isfinite(value) else str(value)
    if isinstance(value, Mapping):
        return [[*key, _jsonable(item)] for key, item in sorted(value.items())]
    if isinstance(value, (set, frozenset)):
        return sorted(_jsonable(item) for item in value)  # type: ignore[type-var]
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    return str(value)


def _edge_json(edgeset: EdgeSet, record: Mapping[str, object]) -> Json:
    return {
        "edges": [list(pair) for pair in edgeset.edges],
        "statistic": _jsonable(edgeset.statistic),
        "p_value": _jsonable(edgeset.p_value),
        "estimator": edgeset.estimator,
        "arm": edgeset.arm,
        "lag_order": edgeset.lag_order,
        "horizon": edgeset.horizon,
        "estimation_start": str(edgeset.estimation_start),
        "estimation_end": str(edgeset.estimation_end),
        "excluded_pairs": _jsonable(edgeset.excluded_pairs),
        "record": {name: _jsonable(item) for name, item in record.items()},
    }


def _graph_json(graphs: Mapping[Key, EdgePair]) -> dict[Key, Json]:
    return {key: _edge_json(*graphs[key]) for key in sorted(graphs)}


def _same_json(graphs: Mapping[Key, EdgePair], stored: Mapping[Key, Json], what: str) -> None:
    if sorted(graphs) != sorted(stored):
        raise Phase3BundleError(f"{what}: stored keys differ from the re-derived keys")
    for key in sorted(graphs):
        if _canonical_json(_edge_json(*graphs[key])) != _canonical_json(stored[key]):
            raise Phase3BundleError(f"{what}: stored edges for (fold, h) {key} differ from the re-derivation")


# ------------------------------------------------------------------------------------------------ build


def build_phase3(project_root: str | Path, *, workers: int, spec: Phase3Spec = FULL_SPEC) -> Phase3Build:
    """Compute Phase 3 from the frozen inputs, in the notebook's order and with its functions."""
    root = Path(project_root)
    seconds: dict[str, float] = {}
    clock = time.perf_counter()

    def lap(stage: str) -> None:
        nonlocal clock
        now = time.perf_counter()
        seconds[stage] = now - clock
        clock = now

    digests = input_digests(root)
    code = code_digest(root)
    inputs = _load_inputs(root, spec)
    nodes = inputs.nodes
    overlap = inputs.overlap
    horizons = spec.horizons
    folds = {h: arm1_graph.rolling_folds_for_horizon(inputs.month_ends, h) for h in horizons}
    full = spec == FULL_SPEC
    if full:
        _assert_full(inputs, folds)
    asof: dict[int, pd.Timestamp] = {}
    for fold_id in spec.fold_ids:
        asof[fold_id] = folds[horizons[0]][fold_id].test_start
        if any(folds[h][fold_id].test_start != asof[fold_id] for h in horizons):
            raise Phase3BundleError(f"fold {fold_id}: horizons disagree on the as-of date")
    lap("inputs")

    def fold_inputs(fold_id: int) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, tuple[str, ...]]:
        stamp = asof[fold_id]
        hist, flag_frame = asof_history.monthly_history_asof(
            inputs.events, stamp, inputs.policies, inputs.first_vintages, fallback=True,
        )
        hist = hist.loc[: stamp.to_period("M")]
        rep = asof_history.represent_levels(hist, inputs.policies)
        z = asof_history.apply_arm1(rep, inputs.flags)
        d = asof_history.one_month_change(rep)
        proxy_flag = flag_frame.groupby("series")["vintage_proxy"].any()
        return hist, z, d, tuple(sorted(proxy_flag.index[proxy_flag.astype(bool)]))

    z_by_fold: dict[int, pd.DataFrame] = {}
    d_by_fold: dict[int, pd.DataFrame] = {}
    hist_by_fold: dict[int, pd.DataFrame] = {}
    proxy_by_fold: dict[int, tuple[str, ...]] = {}
    refs: Mapping[Key, Ref]
    with threadpool_limits(1):
        assert_single_thread()
        environment: Json = dict(environment_record())
        lap("setup")
        for fold_id, item in zip(spec.fold_ids, parallel_map(fold_inputs, spec.fold_ids, workers), strict=True):
            hist_by_fold[fold_id], z_by_fold[fold_id], d_by_fold[fold_id], proxy_by_fold[fold_id] = item
        lap("asof")

        order: list[Key] = [(fold_id, h) for fold_id in spec.fold_ids for h in horizons]

        def family(key: Key, ref_cache: object) -> pd.DataFrame:
            fold_id, h = key
            table: pd.DataFrame = arm1_graph.run_granger_family(
                d_by_fold[fold_id], z_by_fold[fold_id], folds[h][fold_id], h,
                list(nodes), list(overlap), ref_cache,
            )
            return table

        def family_keys(key: Key) -> set[Key]:
            recorder = KeyRecorder()
            if arm1_graph.primary_reference(key[1]) == "fixedb":   # the h = 1 wild bootstrap reads no fixed-b key
                family(key, recorder)
            return recorder.keys

        found = parallel_map(family_keys, order, workers)
        lap("discovery")
        pinned = arm1_graph.FIXEDB_PINNED_QUANTILES
        existing = {key: arm1_graph.fixedb_reference(*key) for key in pinned}
        refs = build_fixedb_refs(
            set().union(*found), arm1_graph.fixedb_reference, workers, existing, verify=pinned,
        )
        arm1_graph.assert_fixedb_pins(refs)
        lap("fixedb")
        tables = dict(zip(order, parallel_map(lambda key: family(key, refs), order, workers), strict=True))
        lap("families")

    raw, final = _derive_edges(tables, z_by_fold, folds, nodes, overlap)
    if full and len(tables) != FULL_FOLDS * len(arm1_graph.HORIZONS):
        raise Phase3BundleError(f"expected 416 Granger tables, built {len(tables)}")
    admissible, _excluded = arm1_graph.candidate_pairs(list(nodes), list(overlap))
    lap("edges")
    return Phase3Build(
        spec=spec, project_root=root, nodes=nodes, overlap_pairs=overlap, month_ends=inputs.month_ends,
        asof=asof, hist=hist_by_fold, z=z_by_fold, d=d_by_fold, proxy=proxy_by_fold, tables=tables,
        raw_json=_graph_json(raw), final_json=_graph_json(final),
        family=tuple((str(a), str(b)) for a, b in admissible),
        fixedb=dict(refs), fixedb_keys=tuple(sorted(refs)), fixedb_digest=fixedb_digest(refs),
        tables_digest=tables_digest(tables), edges_digest=str(arm1_graph.edges_digest(final)),
        code_digest=code, input_digests=digests, environment=environment, stage_seconds=seconds,
    )


def _assert_full(inputs: _Inputs, folds: Mapping[int, Sequence[object]]) -> None:
    """The notebook's own shape checks for the 104-fold run."""
    from abacus_core.model.invariants import CONSTRUCTION_OVERLAP_PAIRS

    expected = [
        pd.Timestamp(f"{year}-{month:02d}-01") + pd.offsets.MonthEnd(0)
        for year in range(2000, 2026) for month in (1, 4, 7, 10)
    ]
    if len(inputs.nodes) != 30 or inputs.nodes[0] != "CPIAUCNS":
        raise Phase3BundleError("the frozen node set is not the 30 nodes with CPIAUCNS first")
    if inputs.overlap != tuple(tuple(pair) for pair in CONSTRUCTION_OVERLAP_PAIRS):
        raise Phase3BundleError("the frozen overlap pairs differ from CONSTRUCTION_OVERLAP_PAIRS")
    if len(inputs.month_ends) != 432:
        raise Phase3BundleError(f"expected 432 month ends, found {len(inputs.month_ends)}")
    for h, fold_list in folds.items():
        if len(fold_list) != FULL_FOLDS or [f.test_start for f in fold_list] != expected:  # type: ignore[attr-defined]
            raise Phase3BundleError(f"horizon {h}: the folds are not the 104 quarterly as-of dates")


# ------------------------------------------------------------------------------------------------ write


def _npy_bytes(array: npt.NDArray[np.generic]) -> bytes:
    import io

    buffer = io.BytesIO()
    np.save(buffer, np.ascontiguousarray(array), allow_pickle=False)
    return buffer.getvalue()


def _check_frame(frame: pd.DataFrame, columns: list[str], where: str) -> tuple[str, int]:
    if list(frame.columns) != columns:
        raise Phase3BundleError(f"{where}: columns differ between folds")
    index = frame.index
    if not isinstance(index, pd.PeriodIndex) or len(index) == 0:
        raise Phase3BundleError(f"{where}: index is not a non-empty PeriodIndex")
    if not index.equals(pd.period_range(index[0], periods=len(index), freq="M")):
        raise Phase3BundleError(f"{where}: index is not a continuous monthly range")
    if index.name != "ref_month":
        raise Phase3BundleError(f"{where}: index name is {index.name!r}")
    return str(index[0]), len(index)


def _table_payload(build: Phase3Build) -> tuple[Json, dict[str, bytes]]:
    """Per horizon and column: the column of every fold's table, concatenated in fold order."""
    files: dict[str, bytes] = {}
    first = build.tables[min(build.tables)]
    columns = list(first.columns)
    spec: dict[str, Json] = {}
    vocab: dict[str, list[str]] = {}
    for name in columns:
        dtype = first[name].dtype
        if any(table[name].dtype != dtype for table in build.tables.values()):
            raise Phase3BundleError(f"Granger column {name!r} changes dtype between tables")
        kind = "str" if dtype == object else "num"
        spec[name] = {"dtype": str(dtype), "kind": kind}
        if kind == "str":
            vocab[name] = sorted({str(v) for table in build.tables.values() for v in table[name]})
    rows: dict[str, list[int]] = {}
    for h in build.spec.horizons:
        keys = [(f, h) for f in build.spec.fold_ids]
        rows[str(h)] = [len(build.tables[key]) for key in keys]
        for name in columns:
            joined = pd.concat([build.tables[key][name] for key in keys], ignore_index=True)
            if spec[name]["kind"] == "str":
                codes = {word: i for i, word in enumerate(vocab[name])}
                array: npt.NDArray[np.generic] = np.array([codes[str(v)] for v in joined], dtype=np.int32)
            else:
                array = joined.to_numpy()
            files[f"tables/h{h}/{name}.npy"] = _npy_bytes(array)
    return {"columns": columns, "spec": spec, "vocab": vocab, "rows": rows}, files


def _payload(build: Phase3Build, store_fixedb: bool) -> dict[str, bytes]:
    files: dict[str, bytes] = {}
    columns = list(build.hist[build.spec.fold_ids[0]].columns)
    frames: dict[str, Json] = {}
    for fold_id in build.spec.fold_ids:
        entry: Json = {"asof": build.asof[fold_id].isoformat(), "proxy": list(build.proxy[fold_id])}
        for kind in FRAME_KINDS:
            frame: pd.DataFrame = {"hist": build.hist, "z": build.z, "d": build.d}[kind][fold_id]
            start, length = _check_frame(frame, columns, f"{kind} fold {fold_id}")
            entry[kind] = {"start": start, "n": length}
            files[f"asof/{fold_id:03d}_{kind}.npy"] = _npy_bytes(frame.to_numpy(dtype=np.float64))
        frames[str(fold_id)] = entry
    table_layout, table_files = _table_payload(build)
    files.update(table_files)
    for name, graphs in (("raw", build.raw_json), ("final", build.final_json)):
        files[f"edges/{name}.json"] = _canonical_json({f"{f},{h}": graphs[(f, h)] for f, h in sorted(graphs)})
    if store_fixedb:
        for (n, length), ref in sorted(build.fixedb.items()):
            files[f"fixedb/{n}_{length}.npy"] = _npy_bytes(np.asarray(ref, dtype=np.float64))
    layout: Json = {
        "spec": build.spec.to_json(),
        "nodes": list(build.nodes),
        "overlap_pairs": [list(pair) for pair in build.overlap_pairs],
        "month_ends": [stamp.isoformat() for stamp in build.month_ends],
        "frame_columns": columns,
        "frame_index_name": "ref_month",
        "folds": frames,
        "tables": table_layout,
        "family": [list(pair) for pair in build.family],
        "fixedb": {"mode": "stored" if store_fixedb else "regenerate", "keys": [list(k) for k in build.fixedb_keys]},
    }
    files[LAYOUT] = _canonical_json(layout)
    return files


def _content_digest(pairs: Sequence[tuple[str, str]]) -> str:
    return _sha256(_canonical_json(sorted(list(pair) for pair in pairs)))


def write_phase3(build: Phase3Build, out_dir: str | Path, *, code_commit: str | None = None) -> Path:
    """Stage next to ``out_dir`` and publish by rename; an existing ``out_dir`` is refused."""
    target = Path(out_dir)
    if target.exists() or target.is_symlink():
        raise Phase3BundleError(f"{target} already exists; choose a new directory")
    total = sum(ref.nbytes for ref in build.fixedb.values())
    files = _payload(build, store_fixedb=total <= FIXEDB_STORE_LIMIT_BYTES)
    pairs = [(path, _sha256(data)) for path, data in files.items()]
    manifest: Json = {
        "schema": SCHEMA,
        "code_commit": code_commit,
        "code_digest": build.code_digest,
        "content_digest": _content_digest(pairs),
        "files": sorted(list(pair) for pair in pairs),
        "inputs": build.input_digests,
        "environment": build.environment,
        "tables_digest": build.tables_digest,
        "edges_digest": build.edges_digest,
        "fixedb_digest": build.fixedb_digest,
    }
    target.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix=f".{target.name}.staging-", dir=target.parent))
    try:
        for path, data in files.items():
            destination = stage / path
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes(data)
        (stage / MANIFEST).write_bytes(json.dumps(manifest, sort_keys=True, indent=1, allow_nan=False).encode("utf-8") + b"\n")
        stage.chmod(0o755)
        if target.exists() or target.is_symlink():
            raise Phase3BundleError(f"{target} appeared during publication; retry")
        os.replace(stage, target)
    finally:
        if stage.exists():
            shutil.rmtree(stage, ignore_errors=True)
    return target


# ------------------------------------------------------------------------------------------------- load


def _read_manifest(store: Path) -> Json:
    path = store / MANIFEST
    if not path.is_file():
        raise Phase3BundleError(f"no Phase 3 store at {store}: {MANIFEST} is missing")
    try:
        manifest = json.loads(path.read_text(encoding="utf-8"))
    except ValueError as error:
        raise Phase3BundleError(f"{MANIFEST} is not valid JSON: {error}") from error
    if not isinstance(manifest, dict) or manifest.get("schema") != SCHEMA:
        raise Phase3BundleError(f"{MANIFEST}: schema is not {SCHEMA}")
    for name in ("code_digest", "content_digest", "files", "inputs", "tables_digest", "edges_digest", "fixedb_digest"):
        if name not in manifest:
            raise Phase3BundleError(f"{MANIFEST}: field {name} is missing")
    return manifest


def _manifest_files(manifest: Mapping[str, object]) -> dict[str, str]:
    files = manifest["files"]
    if not isinstance(files, list):
        raise Phase3BundleError(f"{MANIFEST}: files is not a list")
    return {str(path): str(sha) for path, sha in files}


def _verify_store(store: Path, manifest: Mapping[str, object]) -> None:
    files = _manifest_files(manifest)
    for path, sha in sorted(files.items()):
        target = store / path
        if not target.is_file():
            raise Phase3BundleError(f"{path}: listed in the manifest but missing from the store")
        if _file_sha256(target) != sha:
            raise Phase3BundleError(f"{path}: SHA-256 differs from the manifest")
    on_disk = {p.relative_to(store).as_posix() for p in store.rglob("*") if p.is_file()} - {MANIFEST}
    if on_disk != files.keys():
        raise Phase3BundleError(f"files not in the manifest: {sorted(on_disk - files.keys())}")
    if _content_digest(list(files.items())) != manifest["content_digest"]:
        raise Phase3BundleError(f"{MANIFEST}: content_digest does not match the file digests")


def _verify_inputs(root: Path, manifest: Mapping[str, object]) -> None:
    if code_digest(root) != manifest["code_digest"]:
        raise Phase3BundleError("stale: code_digest differs from the current src/abacus_core tree")
    recorded = manifest["inputs"]
    current = input_digests(root)
    if not isinstance(recorded, dict) or recorded.keys() != current.keys():
        raise Phase3BundleError(f"{MANIFEST}: inputs does not list {sorted(current)}")
    for name, sha in current.items():
        if recorded[name] != sha:
            raise Phase3BundleError(f"stale: frozen input {name} differs from the digest the store was built from")


def _load_npy(store: Path, path: str, dtype: str | None = None) -> npt.NDArray[np.generic]:
    array: npt.NDArray[np.generic] = np.load(store / path, allow_pickle=False)
    if dtype is not None and str(array.dtype) != dtype:
        raise Phase3BundleError(f"{path}: dtype {array.dtype}, expected {dtype}")
    return array


def _frame(store: Path, path: str, entry: Mapping[str, object], columns: list[str], name: str) -> pd.DataFrame:
    array = _load_npy(store, path, "float64")
    index = pd.period_range(str(entry["start"]), periods=int(str(entry["n"])), freq="M", name=name)
    if array.shape != (len(index), len(columns)):
        raise Phase3BundleError(f"{path}: shape {array.shape} does not match the layout")
    return pd.DataFrame(array, index=index, columns=columns)


def _tables(store: Path, layout: Mapping[str, object], spec: Phase3Spec) -> dict[Key, pd.DataFrame]:
    info = layout["tables"]
    assert isinstance(info, dict)
    out: dict[Key, pd.DataFrame] = {}
    for h in spec.horizons:
        counts: list[int] = info["rows"][str(h)]
        cuts = np.concatenate([[0], np.cumsum(counts)])
        columns: dict[str, npt.NDArray[np.generic]] = {}
        for name in info["columns"]:
            meta = info["spec"][name]
            array = _load_npy(store, f"tables/h{h}/{name}.npy")
            if meta["kind"] == "str":
                words = np.array(info["vocab"][name], dtype=object)
                columns[name] = words[array]
            else:
                columns[name] = array
        for position, fold_id in enumerate(spec.fold_ids):
            part = {name: values[cuts[position]:cuts[position + 1]] for name, values in columns.items()}
            frame = pd.DataFrame(part)
            for name in info["columns"]:
                frame[name] = frame[name].astype(info["spec"][name]["dtype"])
            out[(fold_id, h)] = frame
    return out


def load_phase3(out_dir: str | Path, project_root: str | Path, *, verify: bool = True) -> Phase3Build:
    """Read a store and, unless ``verify`` is off, check every digest against the files, the code and the frozen inputs."""
    store, root = Path(out_dir), Path(project_root)
    manifest = _read_manifest(store)
    if verify:
        _verify_store(store, manifest)
        _verify_inputs(root, manifest)
    layout = json.loads((store / LAYOUT).read_text(encoding="utf-8"))
    spec = Phase3Spec.from_json(layout["spec"])
    columns: list[str] = layout["frame_columns"]
    name: str = layout["frame_index_name"]
    asof: dict[int, pd.Timestamp] = {}
    proxy: dict[int, tuple[str, ...]] = {}
    frames: dict[str, dict[int, pd.DataFrame]] = {kind: {} for kind in FRAME_KINDS}
    for fold_id in spec.fold_ids:
        entry = layout["folds"][str(fold_id)]
        asof[fold_id] = pd.Timestamp(entry["asof"])
        proxy[fold_id] = tuple(entry["proxy"])
        for kind in FRAME_KINDS:
            frames[kind][fold_id] = _frame(store, f"asof/{fold_id:03d}_{kind}.npy", entry[kind], columns, name)
    keys = tuple((int(n), int(length)) for n, length in layout["fixedb"]["keys"])
    refs: dict[Key, Ref] = {}
    if layout["fixedb"]["mode"] == "stored":
        refs = {key: _load_npy(store, f"fixedb/{key[0]}_{key[1]}.npy", "float64") for key in keys}  # type: ignore[misc]
    graphs: dict[str, dict[Key, Json]] = {}
    for graph in ("raw", "final"):
        stored = json.loads((store / f"edges/{graph}.json").read_text(encoding="utf-8"))
        graphs[graph] = {(int(k.split(",")[0]), int(k.split(",")[1])): value for k, value in stored.items()}
    return Phase3Build(
        spec=spec, project_root=root, nodes=tuple(layout["nodes"]),
        overlap_pairs=tuple((str(a), str(b)) for a, b in layout["overlap_pairs"]),
        month_ends=pd.DatetimeIndex([pd.Timestamp(s) for s in layout["month_ends"]]),
        asof=asof, hist=frames["hist"], z=frames["z"], d=frames["d"], proxy=proxy,
        tables=_tables(store, layout, spec), raw_json=graphs["raw"], final_json=graphs["final"],
        family=tuple((str(a), str(b)) for a, b in layout["family"]),
        fixedb=refs, fixedb_keys=keys, fixedb_digest=str(manifest["fixedb_digest"]),
        tables_digest=str(manifest["tables_digest"]), edges_digest=str(manifest["edges_digest"]),
        code_digest=str(manifest["code_digest"]), input_digests={str(k): str(v) for k, v in dict(manifest["inputs"]).items()},  # type: ignore[call-overload]
        environment=dict(manifest.get("environment") or {}),  # type: ignore[call-overload]
    )


# ------------------------------------------------------------------------------------------- check


def check_phase3(out_dir: str | Path, project_root: str | Path, *, workers: int) -> Json:
    """Rebuild into a fresh directory and compare every file digest to the store; raises naming the differences."""
    store = Path(out_dir)
    manifest = _read_manifest(store)
    recorded = _manifest_files(manifest)
    # ponytail: the rebuild reads the spec from the store's own layout, so a store cannot be checked against a different shape.
    spec = Phase3Spec.from_json(json.loads((store / LAYOUT).read_text(encoding="utf-8"))["spec"])
    with tempfile.TemporaryDirectory(prefix="phase3-check-") as scratch:
        fresh_dir = write_phase3(build_phase3(project_root, workers=workers, spec=spec), Path(scratch) / "store")
        fresh = _manifest_files(_read_manifest(fresh_dir))
    differing = sorted(
        path for path in recorded.keys() | fresh.keys() if recorded.get(path) != fresh.get(path)
    )
    for path in recorded:
        target = store / path
        if not target.is_file() or _file_sha256(target) != recorded[path]:
            differing.append(path)
    if differing:
        raise Phase3BundleError(f"the rebuild differs from the store in: {sorted(set(differing))}")
    return {"ok": True, "files": len(recorded), "content_digest": manifest["content_digest"]}


# ------------------------------------------------------------------------------------------------- CLI


def _summary(build: Phase3Build, manifest: Mapping[str, object]) -> Json:
    return {
        "content_digest": manifest["content_digest"],
        "edges_digest": build.edges_digest,
        "tables_digest": build.tables_digest,
        "fixedb_digest": build.fixedb_digest,
        "fixedb_keys": len(build.fixedb_keys),
        "fixedb_bytes": sum(ref.nbytes for ref in build.fixedb.values()),
        "stage_seconds": {name: round(value, 1) for name, value in build.stage_seconds.items()},
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="abacus_core.phase3_build")
    parser.add_argument("command", choices=("build", "check"))
    parser.add_argument("--project-root", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--workers", type=int, default=None)
    parser.add_argument("--code-commit", default=None)
    args = parser.parse_args(argv)
    workers = args.workers if args.workers is not None else graph_workers()
    started = time.perf_counter()
    try:
        if args.command == "build":
            build = build_phase3(args.project_root, workers=workers)
            stamp = time.perf_counter()
            write_phase3(build, args.out, code_commit=args.code_commit)
            build.stage_seconds["write"] = time.perf_counter() - stamp
            result = _summary(build, _read_manifest(Path(args.out)))
        else:
            result = check_phase3(args.out, args.project_root, workers=workers)
    except Phase3BundleError as error:
        print(json.dumps({"ok": False, "error": str(error)}), file=sys.stderr)
        return 1
    result["workers"] = workers
    result["wall_seconds"] = round(time.perf_counter() - started, 1)
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
