"""One small real-data Phase 3 run, reduced to digests.

``compute_digests`` takes an object exposing the Phase 3 functions by attribute, so the
same run can be driven through the notebook-extracted definitions (which produced the
recorded golden) and through the package modules that now own them.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from abacus_core.model.graph_parallel import tables_digest

FOLD_IDS = (0, 40, 103)
HORIZONS = (1, 3)
GRANGER_NODE_COUNT = 14


def frame_digest(frame: pd.DataFrame) -> str:
    digest = hashlib.sha256()
    digest.update(json.dumps([str(c) for c in frame.columns]).encode())
    digest.update(json.dumps([str(i) for i in frame.index]).encode())
    values = frame.to_numpy(dtype=float)
    digest.update(np.ascontiguousarray(np.where(np.isnan(values), np.nan, values)).tobytes())
    return digest.hexdigest()


def text_digest(frame: pd.DataFrame) -> str:
    return hashlib.sha256(frame.to_csv(index=False).encode("utf-8")).hexdigest()


def compute_digests(api: Any, root: Path) -> dict[str, Any]:
    frozen = api.load_frozen_config(root / "config" / "frozen_series_config_v1.json")
    flags = api.arm1_flags(frozen)
    nodes = [frozen["node_set"]["target"], *frozen["node_set"]["predictors"]]
    registry = json.loads((root / "config" / "alfred_series.json").read_text(encoding="utf-8"))
    meta = json.loads((root / "config" / "series_config_metadata_v1.json").read_text(encoding="utf-8"))
    by_id = {row["id"]: row for row in registry["series"]}
    policies = {}
    for series in nodes:
        row, spec = by_id[series], frozen["series"][series]
        policies[series] = {
            "series": series,
            "native_cadence": row["native_cadence"],
            "mode": row["aggregation"]["mode"],
            "period_policy": row["period_policy"],
            "cross_month_week": row["aggregation"]["cross_month_week"],
            "L_s": spec["publication_lag_months"],
            "arm1_class": spec["arm1_class"],
            "log_or_arcsinh": spec.get("log_or_arcsinh"),
            "vintage_class": meta["series"][series]["vintage_class"],
        }
    first_vintages = {series: meta["series"][series]["first_vintage"] for series in nodes}
    events = api.load_events_by_series(root / "data" / "derived-v5" / "master_events.csv", nodes)

    month_ends = pd.date_range("1990-01-31", "2025-12-31", freq="ME")
    folds = {h: api.rolling_folds_for_horizon(month_ends, h) for h in HORIZONS}
    granger_nodes = nodes[:GRANGER_NODE_COUNT]
    overlap = [
        tuple(pair) for pair in frozen["construction_overlap_pairs"]
        if pair[0] in granger_nodes and pair[1] in granger_nodes
    ]

    out: dict[str, Any] = {
        "frozen_config_sha256": api.t311_FROZEN_CONFIG_SHA256,
        "flags_digest": api.flags_digest(flags),
        "folds": {},
    }
    ref_cache: dict[Any, Any] = {}
    tables = {}
    final_edges = {}
    for fold_id in FOLD_IDS:
        asof = folds[1][fold_id].test_start
        hist, flag_frame = api.monthly_history_asof(events, asof, policies, first_vintages, fallback=True)
        hist = hist.loc[: asof.to_period("M")]
        rep = api.represent_levels(hist, policies)
        z = api.apply_arm1(rep, flags)
        d = api.one_month_change(rep)
        record: dict[str, Any] = {
            "asof": str(asof.date()),
            "hist": frame_digest(hist),
            "flags_frame": text_digest(flag_frame),
            "rep": frame_digest(rep),
            "z": frame_digest(z),
            "d": frame_digest(d),
            "horizons": {},
        }
        for h in HORIZONS:
            fold = folds[h][fold_id]
            table = api.run_granger_family(
                d[granger_nodes], z[granger_nodes], fold, h, granger_nodes, overlap, ref_cache, cpi_id=None,
            )
            raw, raw_record = api.raw_arm1_edgeset(table, fold, h, granger_nodes, overlap)
            final, final_record = api.final_arm1_graph(raw, raw_record, z[granger_nodes], fold, h, granger_nodes, overlap)
            tables[(fold_id, h)] = table
            final_edges[(fold_id, h)] = (final, final_record)
            record["horizons"][str(h)] = {
                "table": tables_digest({(fold_id, h): table}),
                "raw_edges": api.edges_digest({(fold_id, h): (raw, raw_record)}),
                "final_edges": api.edges_digest({(fold_id, h): (final, final_record)}),
                "fallback": bool(final_record["fallback"]),
                "n_edges": len(final.edges),
            }
        out["folds"][str(fold_id)] = record
    out["tables_digest"] = tables_digest(tables)
    out["edges_digest"] = api.edges_digest(final_edges)
    cache = api.build_edge_cache(folds, final_edges, tables, overlap, granger_nodes)
    out["edge_cache_coverage"] = text_digest(api.edge_cache_coverage(cache))
    out["fixedb_keys"] = sorted(f"{n},{L}" for n, L in ref_cache)
    return out
