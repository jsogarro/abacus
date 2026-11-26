"""Out-of-sample graph diagnostics: descriptive tables over fitted Arm 1 graphs.

Reads saved fits, panels, a rewire report, optional rebuilt ``GraphRecord``s
and the validation selection file. Writes CSV/JSON tables. Scores nothing of
its own, fits nothing, and changes no registered quantity (D-109). Arm 1
against Arm 4 is the edge comparison. An Arm 1 vs Arm 5 gap on a fold where
CPI has no incoming edge is consistent with the root transform and is not a
CPI-edge effect; it also includes retraining.
"""
from __future__ import annotations

import gzip
import hashlib
import json
import math
import os
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Final, Literal

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from ..evaluation import mase_score
from ..model.artefacts import PersistedFit, iter_fits, read_fit, read_panel
from ..tuning.graph import GraphRecord, PairExclusion
from ..tuning.oos import load_authority

__all__ = (
    "CPI_NODE",
    "POST_HOC_LABEL",
    "GraphDiagnosticsError",
    "attention_entropy",
    "degrees_from_edges",
    "explanation_splits",
    "file_sha256",
    "floor_choice_table",
    "join_explanation",
    "load_rewire_flags",
    "load_sa_exception_series",
    "model_use_table",
    "rank_across_folds",
    "rank_per_fold",
    "require_env",
    "rollup_table",
    "assert_floor30_parity",
    "run_offline_diagnostics",
    "run_screen_diagnostics",
    "screen_cpi_pairs",
    "screen_table",
    "series_degree_table",
    "structure_table",
    "two_hop_reach",
    "verify_offline_explanation_hash",
    "write_graph_diagnostics",
    "write_screen_records_gz",
)

CPI_NODE: Final = "CPIAUCNS"
POST_HOC_LABEL: Final = "post hoc, descriptive, does not replace the verdict"
_PHASES: Final = ("offline", "screen")
_EXCLUSION_REASONS: Final[tuple[PairExclusion, ...]] = (
    "overlap",
    "insufficient_df",
    "rank_deficient",
)


class GraphDiagnosticsError(ValueError):
    """A diagnostic input is missing, mismatched, or internally inconsistent."""


def _as_int(value: object) -> int:
    if isinstance(value, bool) or isinstance(value, bytes):
        raise GraphDiagnosticsError(f"not an integer: {value!r}")
    if isinstance(value, int):
        return value
    return int(str(value).removesuffix(".0"))


def _as_float(value: object) -> float:
    if isinstance(value, bool) or isinstance(value, bytes):
        raise GraphDiagnosticsError(f"not a float: {value!r}")
    return float(str(value))


def _fit_identity(fit: PersistedFit) -> dict[str, object]:
    identity = fit.record["identity"]
    if not isinstance(identity, dict):
        raise GraphDiagnosticsError("identity is not a dict")
    return identity


def _node_ids(fit: PersistedFit) -> tuple[str, ...]:
    raw = fit.record["node_ids"]
    if not isinstance(raw, Sequence) or isinstance(raw, (str, bytes)):
        raise GraphDiagnosticsError("node_ids is not a sequence")
    return tuple(str(name) for name in raw)


def require_env(name: str) -> str:
    """The non-empty value of ``name``. Raises naming the variable when unset."""
    value = os.environ.get(name)
    if not value:
        raise GraphDiagnosticsError(f"set {name}")
    return value


def file_sha256(path: Path) -> str:
    """SHA-256 of the file's bytes."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_sa_exception_series(export_path: Path) -> tuple[str, ...]:
    """``SA_EXCEPTION_SERIES`` as assigned in the notebook export, not a copy."""
    import ast

    tree = ast.parse(export_path.read_text(encoding="utf-8"), filename=str(export_path))
    for node in tree.body:
        if not isinstance(node, ast.Assign):
            continue
        if len(node.targets) != 1 or not isinstance(node.targets[0], ast.Name):
            continue
        if node.targets[0].id != "SA_EXCEPTION_SERIES":
            continue
        value = ast.literal_eval(node.value)
        if not (isinstance(value, tuple) and all(isinstance(item, str) for item in value)):
            raise GraphDiagnosticsError(f"{export_path}: SA_EXCEPTION_SERIES is not a tuple of strings")
        return tuple(value)
    raise GraphDiagnosticsError(f"{export_path}: SA_EXCEPTION_SERIES is not assigned")


def degrees_from_edges(
    edge_index: NDArray[np.int64], n_nodes: int,
) -> tuple[NDArray[np.int64], NDArray[np.int64]]:
    """In-degree and out-degree in node-index order. ``edge_index`` is ``[2, E]``."""
    incoming = np.zeros(n_nodes, dtype=np.int64)
    outgoing = np.zeros(n_nodes, dtype=np.int64)
    if edge_index.size == 0:
        return incoming, outgoing
    if edge_index.ndim != 2 or edge_index.shape[0] != 2:
        raise GraphDiagnosticsError("edge_index must have shape [2, E]")
    for source, target in zip(edge_index[0].tolist(), edge_index[1].tolist(), strict=True):
        if not (0 <= int(source) < n_nodes and 0 <= int(target) < n_nodes):
            raise GraphDiagnosticsError(f"edge {source}->{target} is outside 0..{n_nodes - 1}")
        outgoing[int(source)] += 1
        incoming[int(target)] += 1
    return incoming, outgoing


def two_hop_reach(edge_index: NDArray[np.int64], target: int, n_nodes: int) -> int:
    """Distinct nodes other than ``target`` with a directed path of length 1 or 2 into it."""
    incoming: dict[int, set[int]] = defaultdict(set)
    if edge_index.size:
        for source, dest in zip(edge_index[0].tolist(), edge_index[1].tolist(), strict=True):
            incoming[int(dest)].add(int(source))
    hop1 = set(incoming.get(target, ()))
    hop2 = {node for mid in hop1 for node in incoming.get(mid, ())}
    return len((hop1 | hop2) - {target})


def attention_entropy(weights: NDArray[np.float64]) -> float | None:
    """Normalized entropy H/log(k) of one origin's in-edge attention. ``None`` when k ≤ 1."""
    values = np.asarray(weights, dtype=np.float64).reshape(-1)
    values = values[np.isfinite(values)]
    if values.size <= 1:
        return None
    total = float(values.sum())
    if not np.isfinite(total) or total <= 0:
        return None
    probs = values / total
    entropy = float(-(probs * np.log(probs, where=probs > 0)).sum())
    return entropy / math.log(values.size)


def _rank_key(degrees: Mapping[str, int], series: str) -> int:
    return 1 + sum(1 for other, value in degrees.items() if value > degrees[series])


def rank_per_fold(
    in_degree: Mapping[str, int],
    *,
    cut: int,
    cpi: str = CPI_NODE,
) -> list[dict[str, object]]:
    """Top-``cut`` series by incoming edges. Ties expand the list. CPI is always shown."""
    if cut < 1:
        raise GraphDiagnosticsError("cut must be a positive integer")
    if cpi not in in_degree:
        raise GraphDiagnosticsError(f"{cpi} is missing from the in-degree map")
    qualified = [name for name, value in in_degree.items() if value >= 1]
    inside = [name for name in qualified if sum(1 for other in qualified if in_degree[other] > in_degree[name]) < cut]
    rows: list[dict[str, object]] = []
    seen: set[str] = set()
    for name in inside:
        rows.append({
            "series": name,
            "in_degree": int(in_degree[name]),
            "rank_in": _rank_key(in_degree, name),
            "cpi_added": False,
        })
        seen.add(name)
    if cpi not in seen:
        rows.append({
            "series": cpi,
            "in_degree": int(in_degree[cpi]),
            "rank_in": _rank_key(in_degree, cpi),
            "cpi_added": True,
        })
    return rows


def rank_across_folds(
    appearances: Mapping[str, int],
    in_mean: Mapping[str, float],
    *,
    cut: int,
    cpi: str = CPI_NODE,
) -> list[dict[str, object]]:
    """Top-``cut`` series by per-fold list appearances. Ties on count break on mean in-degree."""
    if cut < 1:
        raise GraphDiagnosticsError("cut must be a positive integer")
    names = list(appearances)
    strictly_ahead = {
        name: sum(
            1 for other in names
            if appearances[other] > appearances[name]
            or (appearances[other] == appearances[name] and in_mean[other] > in_mean[name])
        )
        for name in names
    }
    inside = [name for name in names if strictly_ahead[name] < cut]
    rows = [
        {
            "series": name,
            "appearances": int(appearances[name]),
            "in_mean": float(in_mean[name]),
            "rank": 1 + strictly_ahead[name],
            "cpi_added": False,
        }
        for name in inside
    ]
    seen = {name for name in inside}
    if cpi not in seen:
        rows.append({
            "series": cpi,
            "appearances": int(appearances.get(cpi, 0)),
            "in_mean": float(in_mean.get(cpi, 0.0)),
            "rank": 1 + strictly_ahead.get(cpi, len(names)),
            "cpi_added": True,
        })
    return rows


def load_rewire_flags(path: Path) -> dict[tuple[int, int, int], dict[str, object]]:
    """Arm 4 source-graph flags keyed ``(horizon, fold_id, floor)``."""
    document = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(document, dict) or document.get("schema") != "abacus-arm4-rewire-report-v1":
        raise GraphDiagnosticsError(f"{path}: not an Arm 4 rewire report")
    raw_keys = document.get("keys")
    if not isinstance(raw_keys, list):
        raise GraphDiagnosticsError(f"{path}: keys must be a list")
    flags: dict[tuple[int, int, int], dict[str, object]] = {}
    for entry in raw_keys:
        if not isinstance(entry, dict) or entry.get("arm") != "arm4":
            continue
        key = (int(entry["horizon"]), int(entry["fold_id"]), int(entry["floor"]))
        flags[key] = {
            "fallback": bool(entry["source_fallback"]),
            "source_estimator": entry.get("source_estimator"),
        }
    return flags


def _json_cell(value: object) -> str:
    return json.dumps(value, sort_keys=True, allow_nan=False, separators=(",", ":"))


def _edge_set(edge_index: NDArray[np.int64]) -> frozenset[tuple[int, int]]:
    if edge_index.size == 0:
        return frozenset()
    return frozenset(zip(map(int, edge_index[0]), map(int, edge_index[1]), strict=True))


def structure_table(
    arm1_root: Path,
    *,
    freeze_digest: str,
    rewire_flags: Mapping[tuple[int, int, int], Mapping[str, object]],
    sa_exception_series: Sequence[str],
    predictors: Sequence[str],
) -> pd.DataFrame:
    """One row per ``(case, horizon, fold_id, df_floor)`` from Arm 1 seed-0 graphs."""
    sa_nodes = set(sa_exception_series)
    by_group: dict[tuple[str, int, int], list[PersistedFit]] = defaultdict(list)
    for path in iter_fits(arm1_root, arm="arm1"):
        fit = read_fit(path, freeze_digest=freeze_digest)
        identity = _fit_identity(fit)
        by_group[(str(identity["case"]), _as_int(identity["horizon"]), _as_int(identity["fold_id"]))].append(fit)

    rows: list[dict[str, object]] = []
    graphs: dict[tuple[str, int, int], NDArray[np.int64]] = {}
    for (case, horizon, fold_id), fits in sorted(by_group.items()):
        seed0 = [item for item in fits if _as_int(_fit_identity(item)["seed"]) == 0]
        if len(seed0) != 1:
            raise GraphDiagnosticsError(f"{case} h={horizon} fold {fold_id}: expected one seed-0 Arm 1 fit")
        representative = seed0[0]
        nodes = _node_ids(representative)
        if not nodes or nodes[0] != CPI_NODE:
            raise GraphDiagnosticsError(f"{case} h={horizon} fold {fold_id}: node_ids[0] is not {CPI_NODE}")
        edge_index = np.asarray(representative.arrays["edge_index"], dtype=np.int64)
        for item in fits:
            other = _node_ids(item)
            if other != nodes:
                raise GraphDiagnosticsError(f"{case} h={horizon} fold {fold_id}: node order differs across seeds")
            if not np.array_equal(np.asarray(item.arrays["edge_index"]), edge_index):
                raise GraphDiagnosticsError(f"{case} h={horizon} fold {fold_id}: graph differs across seeds")
        floor = _as_int(representative.manifest.hyperparameters["df_floor"])
        n_nodes = len(nodes)
        incoming, outgoing = degrees_from_edges(edge_index, n_nodes)
        n_isolate = int(((incoming == 0) & (outgoing == 0)).sum())
        cpi_in = int(incoming[0])
        sources = sorted(nodes[int(src)] for src, dst in zip(edge_index[0], edge_index[1], strict=True) if int(dst) == 0) if edge_index.size else []
        flags = rewire_flags.get((horizon, fold_id, floor), {})
        aux = {
            name: int(incoming[nodes.index(name)])
            for name in predictors
            if case == "forecast_all" and name in nodes
        }
        n_sa = 0
        if edge_index.size:
            for src, dst in zip(edge_index[0].tolist(), edge_index[1].tolist(), strict=True):
                if nodes[int(src)] in sa_nodes or nodes[int(dst)] in sa_nodes:
                    n_sa += 1
        graphs[(case, horizon, fold_id)] = edge_index
        rows.append({
            "case": case,
            "horizon": horizon,
            "fold_id": fold_id,
            "df_floor": floor,
            "n_edges": int(edge_index.shape[1]) if edge_index.size else 0,
            "in_degree": _json_cell(incoming.tolist()),
            "out_degree": _json_cell(outgoing.tolist()),
            "n_isolate": n_isolate,
            "isolate_fraction": n_isolate / n_nodes,
            "cpi_in_degree": cpi_in,
            "cpi_sources": _json_cell(sources),
            "cpi_reach_2hop": two_hop_reach(edge_index, 0, n_nodes),
            "graph_isolated_cpi": cpi_in == 0,
            "aux_in_degree": _json_cell(aux),
            "n_sa_exception": n_sa,
            "fallback": bool(flags.get("fallback", False)),
            "source_estimator": flags.get("source_estimator"),
            "node_ids": _json_cell(list(nodes)),
        })

    shared: dict[tuple[int, int, int], NDArray[np.int64]] = {}
    for (case, horizon, fold_id), edge_index in graphs.items():
        floor = _as_int(next(
            row["df_floor"] for row in rows
            if row["case"] == case and row["horizon"] == horizon and row["fold_id"] == fold_id
        ))
        shared_key = (horizon, fold_id, floor)
        previous = shared.get(shared_key)
        if previous is None:
            shared[shared_key] = edge_index
        elif not np.array_equal(previous, edge_index):
            raise GraphDiagnosticsError(
                f"h={horizon} fold {fold_id} floor {floor}: the two cases disagree on the graph"
            )

    frame = pd.DataFrame(rows)
    if frame.empty:
        raise GraphDiagnosticsError(f"{arm1_root}: no Arm 1 fits")
    frame = frame.sort_values(["case", "horizon", "fold_id"]).reset_index(drop=True)
    jaccard: list[float] = []
    previous_edge: dict[tuple[str, int], frozenset[tuple[int, int]]] = {}
    for row in frame.itertuples(index=False):
        case_h = (str(row.case), _as_int(row.horizon))
        current = _edge_set(graphs[(str(row.case), _as_int(row.horizon), _as_int(row.fold_id))])
        prior = previous_edge.get(case_h)
        jaccard.append(float("nan") if prior is None else (len(current & prior) / len(current | prior) if current or prior else 1.0))
        previous_edge[case_h] = current
    frame["jaccard_prev"] = jaccard
    return frame


def _forecast_map(fit: PersistedFit) -> dict[str, float]:
    forecasts = fit.record["forecasts"]
    if not isinstance(forecasts, list):
        raise GraphDiagnosticsError("forecasts is not a list")
    values: dict[str, float] = {}
    for item in forecasts:
        if not isinstance(item, dict):
            raise GraphDiagnosticsError("forecast entry is not a dict")
        values[str(item["origin"])] = _as_float(item["value"])
    return values


def _cpi_attention_columns(edge_index: NDArray[np.int64]) -> NDArray[np.int64]:
    if edge_index.size == 0:
        return np.zeros(0, dtype=np.int64)
    return np.flatnonzero(np.asarray(edge_index[1]) == 0).astype(np.int64)


def model_use_table(
    arm1_root: Path,
    control_root: Path,
    *,
    freeze_digest: str,
    arm1_panel: Path,
    arm4_panel: Path,
    arm5_panel: Path,
) -> pd.DataFrame:
    """One row per ``(case, horizon, fold_id)`` comparing Arm 1 to Arms 4 and 5."""
    fits: dict[tuple[str, str, int, int, int], PersistedFit] = {}
    for arm, root in (("arm1", arm1_root), ("arm4", control_root), ("arm5", control_root)):
        for path in iter_fits(root, arm=arm):
            fit = read_fit(path, freeze_digest=freeze_digest)
            identity = _fit_identity(fit)
            key = (str(identity["case"]), str(identity["arm"]), _as_int(identity["horizon"]),
                   _as_int(identity["fold_id"]), _as_int(identity["seed"]))
            fits[key] = fit

    denominators: dict[tuple[int, int], float] = {}
    panels: dict[str, pd.DataFrame] = {}
    for name, path in (("arm1", arm1_panel), ("arm4", arm4_panel), ("arm5", arm5_panel)):
        stored = read_panel(path, freeze_digest=freeze_digest)
        panels[name] = stored.panel
        for fold_id, horizon, scale in stored.mase_reference.itertuples(index=False):
            denominators[(int(fold_id), int(horizon))] = float(scale)

    groups = sorted({(case, horizon, fold_id) for case, arm, horizon, fold_id, _seed in fits if arm == "arm1"})
    rows: list[dict[str, object]] = []
    for case, horizon, fold_id in groups:
        arm1_maps = []
        for seed in range(5):
            arm1_fit = fits.get((case, "arm1", horizon, fold_id, seed))
            if arm1_fit is None:
                raise GraphDiagnosticsError(f"{case} h={horizon} fold {fold_id}: missing Arm 1 seed {seed}")
            arm1_maps.append(_forecast_map(arm1_fit))
        origins = sorted(arm1_maps[0])
        if any(sorted(item) != origins for item in arm1_maps):
            raise GraphDiagnosticsError(f"{case} h={horizon} fold {fold_id}: Arm 1 seeds disagree on origins")

        def _control(arm: str) -> tuple[float, bool, float]:
            maps = []
            for seed in range(5):
                control_fit = fits.get((case, arm, horizon, fold_id, seed))
                if control_fit is None:
                    raise GraphDiagnosticsError(f"{case} h={horizon} fold {fold_id}: missing {arm} seed {seed}")
                maps.append(_forecast_map(control_fit))
            max_abs = 0.0
            equal = True
            gaps: list[float] = []
            for origin in origins:
                arm1_values = np.array([item[origin] for item in arm1_maps], dtype=np.float64)
                control_values = np.array([item[origin] for item in maps], dtype=np.float64)
                diff = np.abs(arm1_values - control_values)
                max_abs = max(max_abs, float(diff.max()))
                equal = equal and bool(np.array_equal(arm1_values, control_values))
                gaps.append(abs(float(arm1_values.mean()) - float(control_values.mean())))
            return max_abs, equal, float(np.median(gaps))

        arm4_max, arm4_eq, arm4_gap = _control("arm4")
        arm5_max, arm5_eq, arm5_gap = _control("arm5")
        spreads = [float(np.std([item[origin] for item in arm1_maps], ddof=0)) for origin in origins]
        seed_spread = float(np.median(spreads))
        seed0 = fits[(case, "arm1", horizon, fold_id, 0)]
        arrays = seed0.arrays
        edge_index = np.asarray(arrays["edge_index"], dtype=np.int64)
        columns = _cpi_attention_columns(edge_index)
        entropies: dict[str, float | None] = {"cpi_attention_entropy_l0": None, "cpi_attention_entropy_l1": None}
        for layer in (0, 1):
            name = f"attention_{layer}"
            if name not in arrays or columns.size <= 1:
                continue
            layer_values = [
                attention_entropy(np.asarray(arrays[name][row, columns], dtype=np.float64))
                for row in range(np.asarray(arrays[name]).shape[0])
            ]
            finite = [value for value in layer_values if value is not None]
            entropies[f"cpi_attention_entropy_l{layer}"] = (float(np.median(finite)) if finite else None)
        ratio: float | None = None
        if "embedding_2" in arrays and "h0" in arrays:
            h2 = np.asarray(arrays["embedding_2"], dtype=np.float64)
            h0 = np.asarray(arrays["h0"], dtype=np.float64)
            ratios = []
            for row in range(h2.shape[0]):
                denom = float(np.linalg.norm(h0[row, 0]))
                if denom > 0 and np.isfinite(denom):
                    ratios.append(float(np.linalg.norm(h2[row, 0])) / denom)
            ratio = float(np.median(ratios)) if ratios else None

        def _fold_mase(arm: str) -> float:
            frame = panels[arm]
            subset = frame[(frame["case"] == case) & (frame["arm"] == arm) & (frame["h"] == horizon)
                           & (frame["fold_id"] == fold_id) & frame["scored"]]
            if subset.empty:
                return float("nan")
            return float(mase_score(subset, denominators).per_fold.iloc[0])

        mase1 = _fold_mase("arm1")
        mase4 = _fold_mase("arm4")
        mase5 = _fold_mase("arm5")
        rows.append({
            "case": case,
            "horizon": horizon,
            "fold_id": fold_id,
            "arm1_vs_arm4_max_abs": arm4_max,
            "arm1_vs_arm5_max_abs": arm5_max,
            "arm1_eq_arm4_bitwise": arm4_eq,
            "arm1_eq_arm5_bitwise": arm5_eq,
            "seed_spread": seed_spread,
            "ens_gap_arm4": arm4_gap,
            "ens_gap_arm5": arm5_gap,
            "inert_vs_noise_arm4": arm4_gap < seed_spread,
            "inert_vs_noise": arm5_gap < seed_spread,
            **entropies,
            "cpi_h2_over_h0": ratio,
            "mase_delta_arm4": mase4 - mase1,
            "mase_delta_arm5": mase5 - mase1,
        })
    return pd.DataFrame(rows).sort_values(["case", "horizon", "fold_id"]).reset_index(drop=True)


def floor_choice_table(selection_path: Path) -> pd.DataFrame:
    """Per cell, loss spread across G15/G20/G30 for each (head, neural) evaluated at all three floors."""
    document = json.loads(selection_path.read_text(encoding="utf-8"))
    rows: list[dict[str, object]] = []
    for selection in document["selections"]:
        cell_id = str(selection["cell_id"])
        winner = str(selection["candidate_id"])
        grouped: dict[str, dict[int, float]] = defaultdict(dict)
        for item in selection["trace"]:
            candidate = str(item["candidate_id"])
            if not candidate.startswith("C-") or "-G" not in candidate:
                continue
            stem, _, floor_text = candidate.rpartition("-G")
            grouped[stem][int(floor_text)] = float(item["loss"])
        for stem, losses in grouped.items():
            if set(losses) != {15, 20, 30}:
                continue
            values = [losses[15], losses[20], losses[30]]
            winner_floor = int(winner.rsplit("-G", 1)[1]) if winner.startswith(stem + "-G") else None
            others = [losses[floor] for floor in (15, 20, 30) if floor != winner_floor]
            rows.append({
                "cell_id": cell_id,
                "head_neural": stem,
                "loss_g15": losses[15],
                "loss_g20": losses[20],
                "loss_g30": losses[30],
                "spread": max(values) - min(values),
                "winner_candidate": winner,
                "winner_is_this_stem": winner.startswith(stem + "-G"),
                "winner_margin": (min(others) - losses[winner_floor]) if winner_floor in losses else float("nan"),
            })
    return pd.DataFrame(rows)


def series_degree_table(structure: pd.DataFrame) -> pd.DataFrame:
    """One row per ``(horizon, df_floor, series)``. Shared floors are counted once."""
    graphs: dict[tuple[int, int, int], tuple[list[str], list[int], list[int]]] = {}
    for row in structure.itertuples(index=False):
        key = (_as_int(row.horizon), _as_int(row.df_floor), _as_int(row.fold_id))
        nodes = [str(name) for name in json.loads(str(row.node_ids))]
        incoming = [_as_int(value) for value in json.loads(str(row.in_degree))]
        outgoing = [_as_int(value) for value in json.loads(str(row.out_degree))]
        previous = graphs.get(key)
        if previous is None:
            graphs[key] = (nodes, incoming, outgoing)
        elif previous != (nodes, incoming, outgoing):
            raise GraphDiagnosticsError(f"h={key[0]} floor {key[1]} fold {key[2]}: shared-floor graphs disagree")
    by_series: dict[tuple[int, int, str], list[tuple[int, int]]] = defaultdict(list)
    for (horizon, floor, _fold), (nodes, incoming, outgoing) in graphs.items():
        for name, indeg, outdeg in zip(nodes, incoming, outgoing, strict=True):
            by_series[(horizon, floor, name)].append((int(indeg), int(outdeg)))
    rows: list[dict[str, object]] = []
    grouped: dict[tuple[int, int], list[dict[str, object]]] = defaultdict(list)
    for (horizon, floor, name), pairs in by_series.items():
        ins = [item[0] for item in pairs]
        outs = [item[1] for item in pairs]
        totals = [item[0] + item[1] for item in pairs]
        grouped[(horizon, floor)].append({
            "horizon": horizon,
            "df_floor": floor,
            "series": name,
            "in_sum": int(sum(ins)),
            "in_mean": float(np.mean(ins)),
            "in_median": float(np.median(ins)),
            "out_sum": int(sum(outs)),
            "out_mean": float(np.mean(outs)),
            "out_median": float(np.median(outs)),
            "total_sum": int(sum(totals)),
            "total_mean": float(np.mean(totals)),
            "total_median": float(np.median(totals)),
            "n_folds": len(pairs),
            "n_folds_in_zero": sum(1 for value in ins if value == 0),
        })
    for _group, items in grouped.items():
        degrees = {str(item["series"]): _as_int(item["in_sum"]) for item in items}
        for item in items:
            item["rank_in"] = _rank_key(degrees, str(item["series"]))
            rows.append(item)
    return pd.DataFrame(rows).sort_values(["horizon", "df_floor", "rank_in", "series"]).reset_index(drop=True)


def fold_rank_table(structure: pd.DataFrame) -> pd.DataFrame:
    """Per-fold top 5 and top 10, counting a shared ``(horizon, df_floor)`` graph once."""
    seen: set[tuple[int, int, int]] = set()
    rows: list[dict[str, object]] = []
    for row in structure.itertuples(index=False):
        key = (_as_int(row.horizon), _as_int(row.df_floor), _as_int(row.fold_id))
        if key in seen:
            continue
        seen.add(key)
        nodes = json.loads(str(row.node_ids))
        incoming = json.loads(str(row.in_degree))
        degrees = {str(name): int(value) for name, value in zip(nodes, incoming, strict=True)}
        for cut in (5, 10):
            for item in rank_per_fold(degrees, cut=cut):
                rows.append({
                    "horizon": key[0], "df_floor": key[1], "fold_id": key[2], "cut": cut, **item,
                })
    return pd.DataFrame(rows)


def across_rank_table(structure: pd.DataFrame, fold_rank: pd.DataFrame, degrees: pd.DataFrame) -> pd.DataFrame:
    """Across-fold top 3 from the top 5 and top 5 from the top 10."""
    means = {
        (_as_int(row.horizon), _as_int(row.df_floor), str(row.series)): _as_float(row.in_mean)
        for row in degrees.itertuples(index=False)
    }
    rows: list[dict[str, object]] = []
    for (horizon, floor), group in fold_rank.groupby(["horizon", "df_floor"], sort=True):
        horizon_i, floor_i = _as_int(horizon), _as_int(floor)
        for membership_cut, across_cut in ((5, 3), (10, 5)):
            subset = group[group["cut"] == membership_cut]
            counts: dict[str, int] = defaultdict(int)
            for _fold_id, fold_rows in subset.groupby("fold_id"):
                for series in fold_rows["series"]:
                    counts[str(series)] += 1
            in_mean = {name: means[(horizon_i, floor_i, name)] for name in counts}
            for item in rank_across_folds(counts, in_mean, cut=across_cut):
                rows.append({
                    "horizon": horizon_i,
                    "df_floor": floor_i,
                    "list": f"top{across_cut}_from_top{membership_cut}",
                    **item,
                })
    return pd.DataFrame(rows)


def screen_table(records: Sequence[GraphRecord], *, fitted_keys: set[tuple[int, int, int]]) -> pd.DataFrame:
    """One row per ``(horizon, fold_id, df_floor)`` from rebuilt screen records."""
    by_fold: dict[tuple[int, int], dict[int, set[tuple[str, str]]]] = defaultdict(dict)
    rows: list[dict[str, object]] = []
    for record in records:
        key = (record.horizon, record.fold_id, record.floor)
        survivors = set(record.raw_survivors)
        by_fold[(record.horizon, record.fold_id)][record.floor] = survivors
        excluded_counts = Counter(item.reason for item in record.excluded)
        cpi_excluded = Counter(item.reason for item in record.excluded if item.effect == CPI_NODE)
        cpi_tested = [(cause, effect) for cause, effect in record.tested if effect == CPI_NODE]
        cpi_p = [record.p_raw[pair] for pair in cpi_tested]
        cpi_q = [record.q_bh[pair] for pair in cpi_tested]
        q_values = list(record.q_bh.values())
        p_values = list(record.p_raw.values())
        rows.append({
            "horizon": record.horizon,
            "fold_id": record.fold_id,
            "df_floor": record.floor,
            "fitted": key in fitted_keys,
            "family_size": record.family_size,
            "n_overlap": int(excluded_counts["overlap"]),
            "n_insufficient_df": int(excluded_counts["insufficient_df"]),
            "n_rank_deficient": int(excluded_counts["rank_deficient"]),
            "n_bh": record.n_bh,
            "n_by": record.n_by,
            "n_by_floor_limited": record.horizon == 1,
            "n_bh_F": record.n_bh_F,
            "fallback": record.fallback,
            "n_bh_at_q010": sum(1 for value in q_values if value <= 0.10),
            "n_bh_at_q020": sum(1 for value in q_values if value <= 0.20),
            "n_raw_p_lt_005": sum(1 for value in p_values if value < 0.05),
            "cpi_tested": len(cpi_tested),
            "cpi_excluded_overlap": int(cpi_excluded["overlap"]),
            "cpi_excluded_insufficient_df": int(cpi_excluded["insufficient_df"]),
            "cpi_excluded_rank_deficient": int(cpi_excluded["rank_deficient"]),
            "cpi_min_p": (min(cpi_p) if cpi_p else float("nan")),
            "cpi_min_q": (min(cpi_q) if cpi_q else float("nan")),
            "cpi_n_at_q005": sum(1 for pair in cpi_tested if record.q_bh[pair] <= 0.05),
            "cpi_n_at_q010": sum(1 for pair in cpi_tested if record.q_bh[pair] <= 0.10),
            "cpi_n_at_q020": sum(1 for pair in cpi_tested if record.q_bh[pair] <= 0.20),
        })
    frame = pd.DataFrame(rows)
    same: dict[tuple[int, int], bool] = {}
    for fold_key, floors in by_fold.items():
        same[fold_key] = len(floors) == 3 and len({frozenset(value) for value in floors.values()}) == 1
    frame["same_survivors_across_floors"] = [
        same[(_as_int(row.horizon), _as_int(row.fold_id))] for row in frame.itertuples(index=False)
    ]
    return frame.sort_values(["horizon", "fold_id", "df_floor"]).reset_index(drop=True)


def screen_cpi_pairs(records: Sequence[GraphRecord], *, fitted_keys: set[tuple[int, int, int]]) -> list[dict[str, object]]:
    """CPI-effect pairs on fitted keys only."""
    rows: list[dict[str, object]] = []
    for record in records:
        key = (record.horizon, record.fold_id, record.floor)
        if key not in fitted_keys:
            continue
        tested = set(record.tested)
        for cause, effect in record.candidates:
            if effect != CPI_NODE:
                continue
            if (cause, effect) in tested:
                rows.append({
                    "horizon": record.horizon, "fold_id": record.fold_id, "df_floor": record.floor,
                    "cause": cause, "effect": effect, "status": "tested",
                    "p_raw": record.p_raw[(cause, effect)], "q_bh": record.q_bh[(cause, effect)],
                    "reason": None, "df_resid": None,
                })
            else:
                match = next(item for item in record.excluded if (item.cause, item.effect) == (cause, effect))
                rows.append({
                    "horizon": record.horizon, "fold_id": record.fold_id, "df_floor": record.floor,
                    "cause": cause, "effect": effect, "status": "excluded",
                    "p_raw": None, "q_bh": None, "reason": match.reason, "df_resid": match.df_resid,
                })
    return rows


def join_explanation(
    structure: pd.DataFrame,
    model_use: pd.DataFrame,
    screen: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """One row per structure key. Screen columns are omitted when ``screen`` is None."""
    merged = structure.merge(model_use, on=["case", "horizon", "fold_id"], how="left", validate="one_to_one")
    if merged["arm1_eq_arm4_bitwise"].isna().any():
        raise GraphDiagnosticsError("a structure row has no matching model-use row")
    if screen is None:
        return merged
    with_screen = merged.merge(
        screen, on=["horizon", "fold_id", "df_floor"], how="left", validate="many_to_one",
    )
    if with_screen["family_size"].isna().any():
        raise GraphDiagnosticsError("a structure row has no matching screen row")
    return with_screen


def _median(values: Iterable[object]) -> float:
    finite: list[float] = []
    for value in values:
        if value is None:
            continue
        number = _as_float(value)
        if np.isfinite(number):
            finite.append(number)
    return float(np.median(finite)) if finite else float("nan")


def explanation_splits(explanation: pd.DataFrame, *, include_screen: bool) -> pd.DataFrame:
    """Group-bys of the joined file, labelled post hoc."""
    rows: list[dict[str, object]] = []
    for (case, horizon), group in explanation.groupby(["case", "horizon"], sort=True):
        isolated = group[group["graph_isolated_cpi"] == True]  # noqa: E712
        other = group[group["graph_isolated_cpi"] == False]  # noqa: E712
        n_iso, n_not = len(isolated), len(other)
        rows.append(_split_row(case, horizon, True, "isolation", "n_folds", n_iso, n_iso))
        rows.append(_split_row(case, horizon, False, "isolation", "n_folds", n_not, n_not))
        for isolated_flag, subset in ((True, isolated), (False, other)):
            rows.append(_split_row(case, horizon, isolated_flag, "h2_over_h0", "median",
                                   _median(subset["cpi_h2_over_h0"]), len(subset)))
            rows.append(_split_row(case, horizon, isolated_flag, "inert_vs_noise_arm4", "n_true",
                                   int(subset["inert_vs_noise_arm4"].sum()) if len(subset) else 0, len(subset)))
            rows.append(_split_row(case, horizon, isolated_flag, "inert_vs_noise", "n_true",
                                   int(subset["inert_vs_noise"].sum()) if len(subset) else 0, len(subset)))
            rows.append(_split_row(case, horizon, isolated_flag, "mase_delta_arm4", "median",
                                   _median(subset["mase_delta_arm4"]), len(subset)))
            rows.append(_split_row(case, horizon, isolated_flag, "mase_delta_arm5", "median",
                                   _median(subset["mase_delta_arm5"]), len(subset)))
            entropy_rows = subset[subset["cpi_in_degree"] >= 2]
            for column in ("cpi_attention_entropy_l0", "cpi_attention_entropy_l1"):
                rows.append(_split_row(case, horizon, isolated_flag, column, "median",
                                       _median(entropy_rows[column]), len(entropy_rows)))
            if include_screen:
                rows.append(_split_row(case, horizon, isolated_flag, "cpi_tested", "sum",
                                       int(subset["cpi_tested"].sum()) if len(subset) else 0, len(subset)))
                for reason, column in (
                    ("overlap", "cpi_excluded_overlap"),
                    ("insufficient_df", "cpi_excluded_insufficient_df"),
                    ("rank_deficient", "cpi_excluded_rank_deficient"),
                ):
                    rows.append(_split_row(case, horizon, isolated_flag, f"cpi_excluded_{reason}", "sum",
                                           int(subset[column].sum()) if len(subset) else 0, len(subset)))
                rows.append(_split_row(case, horizon, isolated_flag, "cpi_min_p", "median",
                                       _median(subset["cpi_min_p"]), len(subset)))
                rows.append(_split_row(case, horizon, isolated_flag, "cpi_min_q", "median",
                                       _median(subset["cpi_min_q"]), len(subset)))
                rows.append(_split_row(case, horizon, isolated_flag, "cpi_n_at_q010_positive", "n_folds",
                                       int((subset["cpi_n_at_q010"] > 0).sum()) if len(subset) else 0, len(subset)))
                rows.append(_split_row(case, horizon, isolated_flag, "cpi_n_at_q020_positive", "n_folds",
                                       int((subset["cpi_n_at_q020"] > 0).sum()) if len(subset) else 0, len(subset)))
    return pd.DataFrame(rows)


def _split_row(
    case: object, horizon: object, isolated: bool, split: str, metric: str, value: object, n_folds: int,
) -> dict[str, object]:
    return {
        "case": case, "horizon": horizon, "isolated": isolated, "split": split, "metric": metric,
        "value": value, "n_folds": n_folds, "post_hoc": POST_HOC_LABEL,
    }


def rollup_table(structure: pd.DataFrame, screen: pd.DataFrame | None = None) -> pd.DataFrame:
    """Per ``(case, horizon)`` over test folds at the frozen floor."""
    rows: list[dict[str, object]] = []
    for (case, horizon), group in structure.groupby(["case", "horizon"], sort=True):
        fallback = group["fallback"].astype(bool)
        isolated = group["graph_isolated_cpi"].astype(bool)
        band = group["isolate_fraction"].between(0.30, 0.60, inclusive="both")
        row: dict[str, object] = {
            "case": case,
            "horizon": horizon,
            "n_folds": len(group),
            "fallback_rate": float(fallback.mean()),
            "n_isolated_fallback": int((isolated & fallback).sum()),
            "n_isolated_not_fallback": int((isolated & ~fallback).sum()),
            "n_not_isolated_fallback": int((~isolated & fallback).sum()),
            "n_not_isolated_not_fallback": int((~isolated & ~fallback).sum()),
            "n_outside_isolate_band": int((~band).sum()),
            "median_n_edges": float(group["n_edges"].median()),
            "median_jaccard_prev": float(group["jaccard_prev"].median()),
            "graph_isolated_cpi_rate": float(isolated.mean()),
            "median_cpi_reach_2hop": float(group["cpi_reach_2hop"].median()),
        }
        if screen is not None:
            floor = int(group["df_floor"].iloc[0])
            matched = screen[(screen["horizon"] == horizon) & (screen["df_floor"] == floor)
                             & screen["fold_id"].isin(group["fold_id"])]
            row.update({
                "median_n_bh": float(matched["n_bh"].median()) if len(matched) else float("nan"),
                "median_n_by": float(matched["n_by"].median()) if len(matched) else float("nan"),
                "median_family_size": float(matched["family_size"].median()) if len(matched) else float("nan"),
                "median_n_insufficient_df": float(matched["n_insufficient_df"].median()) if len(matched) else float("nan"),
            })
        rows.append(row)
    return pd.DataFrame(rows)


def verify_offline_explanation_hash(offline_dir: Path) -> str:
    """SHA-256 of the offline ``explanation.csv``; stops if it disagrees with the manifest."""
    explanation = offline_dir / "explanation.csv"
    manifest_path = offline_dir / "manifest.json"
    digest = file_sha256(explanation)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    recorded = manifest.get("explanation_sha256")
    if recorded != digest:
        raise GraphDiagnosticsError(
            f"{explanation}: sha256 {digest} does not match the offline manifest {recorded}"
        )
    return digest


def _refuse_nonempty(out_dir: Path) -> None:
    if out_dir.exists() and any(out_dir.iterdir()):
        raise GraphDiagnosticsError(f"{out_dir} is not empty")
    out_dir.mkdir(parents=True, exist_ok=True)


def write_graph_diagnostics(
    out_dir: Path,
    *,
    phase: Literal["offline", "screen"],
    structure: pd.DataFrame,
    model_use: pd.DataFrame,
    floor_choice: pd.DataFrame,
    manifest: Mapping[str, object],
    screen: pd.DataFrame | None = None,
    cpi_pairs: Sequence[Mapping[str, object]] | None = None,
    offline_dir: Path | None = None,
) -> None:
    """Write the committed diagnostic tables. Refuses a non-empty ``out_dir``."""
    if phase not in _PHASES:
        raise GraphDiagnosticsError(f"phase must be one of {_PHASES}")
    if phase == "offline" and screen is not None:
        raise GraphDiagnosticsError("the offline phase does not write screen columns")
    if phase == "screen":
        if screen is None or offline_dir is None:
            raise GraphDiagnosticsError("the screen phase needs screen rows and the offline directory")
        verify_offline_explanation_hash(offline_dir)
    _refuse_nonempty(out_dir)
    if phase == "screen":
        assert offline_dir is not None and screen is not None
        offline_explanation = pd.read_csv(offline_dir / "explanation.csv")
        offline_splits = pd.read_csv(offline_dir / "explanation_splits.csv")
        overlap = [
            column for column in screen.columns
            if column in offline_explanation.columns and column not in ("horizon", "fold_id", "df_floor")
        ]
        explanation = offline_explanation.merge(
            screen.drop(columns=overlap), on=["horizon", "fold_id", "df_floor"], how="left", validate="many_to_one",
        )
        if explanation["family_size"].isna().any():
            raise GraphDiagnosticsError("a copied explanation row has no matching screen row")
        screen_only = explanation_splits(explanation, include_screen=True)
        extra = screen_only[~screen_only.apply(
            lambda row: (
                row["case"], row["horizon"], _as_bool(row["isolated"]), row["split"], row["metric"],
            ) in _split_keys(offline_splits),
            axis=1,
        )]
        splits = pd.concat([offline_splits, extra], ignore_index=True)
    else:
        explanation = join_explanation(structure, model_use)
        splits = explanation_splits(explanation, include_screen=False)

    degrees = series_degree_table(structure)
    fold_rank = fold_rank_table(structure)
    across = across_rank_table(structure, fold_rank, degrees)
    rollup = rollup_table(structure, screen)
    frames = {
        "structure.csv": structure,
        "model_use.csv": model_use,
        "explanation.csv": explanation,
        "explanation_splits.csv": splits,
        "floor_choice.csv": floor_choice,
        "rollup.csv": rollup,
        "node_degree.csv": degrees,
        "fold_rank.csv": fold_rank,
        "across_rank.csv": across,
    }
    if screen is not None:
        frames["screen.csv"] = screen
    for name, frame in frames.items():
        frame.to_csv(out_dir / name, index=False)
    if cpi_pairs is not None:
        with (out_dir / "screen_cpi_pairs.jsonl").open("w", encoding="utf-8") as handle:
            for row in cpi_pairs:
                handle.write(json.dumps(dict(row), sort_keys=True, allow_nan=False, separators=(",", ":")) + "\n")
    payload = dict(manifest)
    payload["phases"] = [phase]
    payload["explanation_sha256"] = file_sha256(out_dir / "explanation.csv")
    payload["row_counts"] = {name: int(len(frame)) for name, frame in frames.items()}
    if phase == "screen":
        assert offline_dir is not None
        payload["offline_explanation"] = str(offline_dir / "explanation.csv")
        payload["offline_explanation_sha256"] = file_sha256(offline_dir / "explanation.csv")
    (out_dir / "manifest.json").write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _as_bool(value: object) -> bool:
    if isinstance(value, str):
        return value.strip().lower() in {"true", "1", "yes"}
    return bool(value)


def _split_keys(frame: pd.DataFrame) -> set[tuple[object, object, bool, object, object]]:
    return set(zip(
        frame["case"], frame["horizon"], frame["isolated"].map(_as_bool), frame["split"], frame["metric"],
        strict=True,
    ))


def assert_floor30_parity(records: Sequence[GraphRecord], t342: pd.DataFrame) -> None:
    """Stop when a floor-30 rebuilt record disagrees with 3.4.2's ``fold_diagnostics``."""
    by_key = {(_as_int(row.fold_id), _as_int(row.h)): row for row in t342.itertuples(index=False)}
    for record in records:
        if record.floor != 30:
            continue
        row = by_key.get((record.fold_id, record.horizon))
        if row is None:
            raise GraphDiagnosticsError(
                f"h={record.horizon} fold {record.fold_id}: no 3.4.2 fold_diagnostics row at floor 30"
            )
        n_isolate = sum(1 for node in record.node_set
                        if sum(1 for _c, effect in record.final_edges if effect == node) == 0
                        and sum(1 for cause, _e in record.final_edges if cause == node) == 0)
        if _as_int(row.n_isolate) != n_isolate:
            raise GraphDiagnosticsError(
                f"h={record.horizon} fold {record.fold_id}: n_isolate {n_isolate} != 3.4.2 {_as_int(row.n_isolate)}"
            )
        if _as_int(row.n_bh) != record.n_bh:
            raise GraphDiagnosticsError(
                f"h={record.horizon} fold {record.fold_id}: n_bh {record.n_bh} != 3.4.2 {_as_int(row.n_bh)}"
            )
        if bool(row.fallback) != record.fallback:
            raise GraphDiagnosticsError(
                f"h={record.horizon} fold {record.fold_id}: fallback {record.fallback} != 3.4.2 {bool(row.fallback)}"
            )


def run_screen_diagnostics(
    *,
    records: Sequence[GraphRecord],
    fitted_keys: set[tuple[int, int, int]],
    offline_dir: Path,
    out_dir: Path,
    gzip_path: Path,
    t342_diagnostics: pd.DataFrame,
    extra_manifest: Mapping[str, object] | None = None,
) -> None:
    """Hash-check the offline explanation, check floor-30 parity, and write the screen folder."""
    verify_offline_explanation_hash(offline_dir)
    assert_floor30_parity(records, t342_diagnostics)
    structure = pd.read_csv(offline_dir / "structure.csv")
    model_use = pd.read_csv(offline_dir / "model_use.csv")
    floor_choice = pd.read_csv(offline_dir / "floor_choice.csv")
    screen = screen_table(records, fitted_keys=fitted_keys)
    pairs = screen_cpi_pairs(records, fitted_keys=fitted_keys)
    manifest = {
        "offline_dir": str(offline_dir),
        **dict(extra_manifest or {}),
    }
    write_graph_diagnostics(
        out_dir, phase="screen", structure=structure, model_use=model_use,
        floor_choice=floor_choice, screen=screen, cpi_pairs=pairs, offline_dir=offline_dir,
        manifest=manifest,
    )
    write_screen_records_gz(gzip_path, records, fitted_keys=fitted_keys)
    t342_diagnostics.to_csv(out_dir / "t342_floor30.csv", index=False)


def write_screen_records_gz(path: Path, records: Sequence[GraphRecord], *, fitted_keys: set[tuple[int, int, int]]) -> None:
    """Compact gzip JSONL of full ``GraphRecord.to_dict()`` rows. Not a git path."""
    with gzip.open(path, "wt", encoding="utf-8") as handle:
        for record in records:
            payload = record.to_dict()
            payload["fitted"] = (record.horizon, record.fold_id, record.floor) in fitted_keys
            handle.write(json.dumps(payload, sort_keys=True, allow_nan=False, separators=(",", ":")) + "\n")


def run_offline_diagnostics(
    *,
    arm1_root: Path,
    control_root: Path,
    freeze_path: Path,
    expect_path: Path,
    selection_path: Path,
    rewire_report_path: Path,
    arm1_panel: Path,
    arm4_panel: Path,
    arm5_panel: Path,
    sa_exception_series: Sequence[str],
    predictors: Sequence[str],
    out_dir: Path,
    extra_manifest: Mapping[str, object] | None = None,
) -> None:
    """Build and write the offline diagnostic folder."""
    freeze, _expect = load_authority(freeze_path, expect_path)
    digest = freeze.freeze_digest
    flags = load_rewire_flags(rewire_report_path)
    structure = structure_table(
        arm1_root, freeze_digest=digest, rewire_flags=flags,
        sa_exception_series=sa_exception_series, predictors=predictors,
    )
    model_use = model_use_table(
        arm1_root, control_root, freeze_digest=digest,
        arm1_panel=arm1_panel, arm4_panel=arm4_panel, arm5_panel=arm5_panel,
    )
    floor_choice = floor_choice_table(selection_path)
    manifest = {
        "arm1_root": str(arm1_root),
        "control_root": str(control_root),
        "freeze_path": str(freeze_path),
        "freeze_digest": digest,
        "selection_sha256": file_sha256(selection_path),
        "rewire_report_sha256": file_sha256(rewire_report_path),
        **dict(extra_manifest or {}),
    }
    write_graph_diagnostics(
        out_dir, phase="offline", structure=structure, model_use=model_use,
        floor_choice=floor_choice, manifest=manifest,
    )
