"""One small real-data Phase 3 run, reduced to exact digests plus continuous Granger table values.

``compute_digests`` takes an object exposing the Phase 3 functions by attribute, so the
same run can be driven through the notebook-extracted definitions (which produced the
recorded golden) and through the package modules that now own them. Continuous Granger
table outputs are verified numerically within measured BLAS ULP tolerance rather than
by ``float.hex()`` hashing, while discrete table cells, NaN/finite masks, edges, and
all upstream panels stay exact.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
import subprocess
import sys
import tempfile
import types
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from abacus_core import arm1_graph, asof_history

FOLD_IDS = (0, 40, 103)
HORIZONS = (1, 3)
GRANGER_NODE_COUNT = 14
# Disable AVX-512 vector transcendentals (np.log AVX512F/AVX512_SKX and
# np.arcsinh AVX512_SKX) before NumPy import so exact rep/z/d digests match
# non-AVX-512 CPUs.
GOLDEN_NPY_DISABLE_CPU_FEATURES = "AVX512F,AVX512_SKX"
DISCRETE_TABLE_COLUMNS = (
    "fold_id", "h", "cause", "effect", "status", "n_obs", "df_resid", "reference",
)
CONTINUOUS_TABLE_COLUMNS = (
    "stat_primary", "p_raw", "stat", "wald", "p_F", "stat_ols", "p_ols",
)
EXPECTED_TABLE_COLUMNS = DISCRETE_TABLE_COLUMNS + CONTINUOUS_TABLE_COLUMNS
# Measured OpenBLAS arm64 vs amd64 ULP drift across all 6 golden tables (992 tested rows):
# max abs 1.970e-9 (wald, fold 40 h=1 row 30), max rel 6.676e-10 (p_F, fold 40 h=1 row 30).
# Each cell must satisfy abs(got - ref) <= min(TABLE_MAX_ABS, TABLE_RTOL * abs(ref)),
# capping large stats (e.g. wald ~ 105) at 5e-8 while keeping tiny positive p-values
# under a strict 1e-8 relative bound (~15x rel / ~25x abs headroom).
TABLE_RTOL = 1e-8
TABLE_MAX_ABS = 5e-8


def frame_digest(frame: pd.DataFrame) -> str:
    digest = hashlib.sha256()
    digest.update(json.dumps([str(c) for c in frame.columns]).encode())
    digest.update(json.dumps([str(i) for i in frame.index]).encode())
    values = frame.to_numpy(dtype=float)
    digest.update(np.ascontiguousarray(np.where(np.isnan(values), np.nan, values)).tobytes())
    return digest.hexdigest()


def text_digest(frame: pd.DataFrame) -> str:
    return hashlib.sha256(frame.to_csv(index=False).encode("utf-8")).hexdigest()


def _validate_table_columns(table: pd.DataFrame) -> None:
    if tuple(table.columns) != EXPECTED_TABLE_COLUMNS:
        raise ValueError(f"unexpected Granger table columns: {tuple(table.columns)}")


def _discrete_token(column: str, value: object) -> str:
    if column in ("fold_id", "h"):
        if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
            raise TypeError(f"expected integer in {column}, got {value!r}")
        return str(int(value))
    if column in ("n_obs", "df_resid"):
        if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)):
            raise TypeError(f"expected numeric count in {column}, got {value!r}")
        if pd.isna(value):
            return "nan"
        number = float(value)
        if not math.isfinite(number):
            return repr(number)
        return str(int(number)) if number.is_integer() else number.hex()
    return f"str:{value}" if isinstance(value, str) else f"other:{value!r}"


def _float_state(value: object) -> str:
    if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)):
        raise TypeError(f"expected numeric value in continuous Granger column, got {value!r}")
    number = float(value)
    if math.isnan(number):
        return "nan"
    if math.isinf(number):
        return "+inf" if number > 0 else "-inf"
    return "finite"


def discrete_tables_digest(results: Mapping[tuple[int, int], pd.DataFrame]) -> str:
    """Exact SHA-256 over Granger table schema, discrete columns, and continuous NaN/finite masks."""
    digest = hashlib.sha256()
    n_discrete = len(DISCRETE_TABLE_COLUMNS)
    for (fold_id, h), table in sorted(((int(f), int(k)), t) for (f, k), t in results.items()):
        _validate_table_columns(table)
        digest.update(f"{fold_id},{h},{len(table)}\n".encode("ascii"))
        for row in table.itertuples(index=False, name=None):
            tokens = [
                _discrete_token(col, cell)
                for col, cell in zip(DISCRETE_TABLE_COLUMNS, row[:n_discrete], strict=True)
            ]
            tokens.extend(_float_state(cell) for cell in row[n_discrete:])
            digest.update((json.dumps(tokens, separators=(",", ":")) + "\n").encode("utf-8"))
    return digest.hexdigest()


def extract_table_values(results: Mapping[tuple[int, int], pd.DataFrame]) -> dict[str, list[list[float]]]:
    """Continuous column values for every tested row in each Granger table, in row order."""
    n_discrete = len(DISCRETE_TABLE_COLUMNS)
    status_idx = DISCRETE_TABLE_COLUMNS.index("status")
    extracted: dict[str, list[list[float]]] = {}
    for (fold_id, h), table in sorted(((int(f), int(k)), t) for (f, k), t in results.items()):
        _validate_table_columns(table)
        rows: list[list[float]] = []
        for row_idx, row in enumerate(table.itertuples(index=False, name=None)):
            continuous = row[n_discrete:]
            if row[status_idx] == "tested":
                values = [_as_finite_float(cell, f"{fold_id},{h}[{row_idx}]") for cell in continuous]
                rows.append(values)
            elif any(_float_state(cell) != "nan" for cell in continuous):
                raise ValueError(f"non-tested row {fold_id},{h}[{row_idx}] has non-NaN continuous cell")
        extracted[f"{fold_id},{h}"] = rows
    return extracted


def _as_finite_float(value: object, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)):
        raise TypeError(f"expected finite number at {label}, got {value!r}")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"non-finite value at {label}: {number!r}")
    return number


def _assert_table_rows_close(
    key: str,
    actual_rows: Sequence[Sequence[object]],
    expected_rows: Sequence[Sequence[object]],
    rtol: float,
    max_abs: float,
) -> None:
    if len(actual_rows) != len(expected_rows):
        raise AssertionError(f"table_values[{key!r}] row count {len(actual_rows)} != {len(expected_rows)}")
    n_cols = len(CONTINUOUS_TABLE_COLUMNS)
    failures = 0
    first_failure = ""
    worst_abs = 0.0
    worst_rel = 0.0
    for row_idx, (got_row, ref_row) in enumerate(zip(actual_rows, expected_rows, strict=True)):
        if len(got_row) != n_cols or len(ref_row) != n_cols:
            raise AssertionError(f"table_values[{key!r}][{row_idx}] width mismatch")
        for col_name, got_raw, ref_raw in zip(CONTINUOUS_TABLE_COLUMNS, got_row, ref_row, strict=True):
            try:
                got = _as_finite_float(got_raw, f"{key}[{row_idx}].{col_name}")
                ref = _as_finite_float(ref_raw, f"{key}[{row_idx}].{col_name}")
            except (TypeError, ValueError) as exc:
                raise AssertionError(str(exc)) from exc
            abs_diff = abs(got - ref)
            allowed = min(max_abs, rtol * abs(ref))
            if abs_diff > allowed:
                rel_diff = abs_diff / abs(ref) if ref != 0.0 else math.inf
                failures += 1
                worst_abs = max(worst_abs, abs_diff)
                worst_rel = max(worst_rel, rel_diff)
                if not first_failure:
                    first_failure = (
                        f"{key}[{row_idx}].{col_name}: got={got!r} ref={ref!r} "
                        f"abs={abs_diff:.3e} rel={rel_diff:.3e} allowed={allowed:.3e}"
                    )
    if failures:
        raise AssertionError(
            f"table_values[{key!r}] exceeded tolerance (rtol={rtol}, max_abs={max_abs}): "
            f"{failures} cell(s), max_abs={worst_abs:.3e}, max_rel={worst_rel:.3e}; first: {first_failure}"
        )


def _diff_exact_paths(
    actual: Mapping[str, Any],
    expected: Mapping[str, Any],
    prefix: str = "",
) -> list[str]:
    paths: list[str] = []
    for key in sorted(set(actual) | set(expected)):
        path = f"{prefix}.{key}" if prefix else str(key)
        if key not in actual or key not in expected:
            paths.append(path)
        elif isinstance(actual[key], Mapping) and isinstance(expected[key], Mapping):
            paths.extend(_diff_exact_paths(actual[key], expected[key], path))
        elif actual[key] != expected[key]:
            paths.append(path)
    return paths


def assert_golden_matches(
    actual: Mapping[str, Any],
    recorded: Mapping[str, Any],
    *,
    rtol: float = TABLE_RTOL,
    max_abs: float = TABLE_MAX_ABS,
) -> None:
    """Assert exact parity on all discrete/non-table keys and tolerance parity on continuous table values."""
    if "table_values" not in actual or "table_values" not in recorded:
        raise AssertionError("golden payload missing 'table_values'")
    actual_exact = {k: v for k, v in actual.items() if k != "table_values"}
    recorded_exact = {k: v for k, v in recorded.items() if k != "table_values"}
    if actual_exact != recorded_exact:
        differing = _diff_exact_paths(actual_exact, recorded_exact)
        raise AssertionError(f"exact golden keys differ: {differing}")

    expected_keys = sorted(
        f"{fold_id},{h}"
        for fold_id, fold in recorded["folds"].items()
        for h in fold["horizons"]
    )
    actual_tables = actual["table_values"]
    recorded_tables = recorded["table_values"]
    if not expected_keys or sorted(actual_tables) != expected_keys or sorted(recorded_tables) != expected_keys:
        raise AssertionError(
            f"table_values keys mismatch: actual={sorted(actual_tables)} "
            f"recorded={sorted(recorded_tables)} expected={expected_keys}"
        )
    for key in expected_keys:
        _assert_table_rows_close(key, actual_tables[key], recorded_tables[key], rtol, max_abs)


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
                "table_discrete": discrete_tables_digest({(fold_id, h): table}),
                "raw_edges": api.edges_digest({(fold_id, h): (raw, raw_record)}),
                "final_edges": api.edges_digest({(fold_id, h): (final, final_record)}),
                "fallback": bool(final_record["fallback"]),
                "n_edges": len(final.edges),
            }
        out["folds"][str(fold_id)] = record
    out["tables_discrete_digest"] = discrete_tables_digest(tables)
    out["edges_digest"] = api.edges_digest(final_edges)
    cache = api.build_edge_cache(folds, final_edges, tables, overlap, granger_nodes)
    out["edge_cache_coverage"] = text_digest(api.edge_cache_coverage(cache))
    out["fixedb_keys"] = sorted(f"{n},{L}" for n, L in ref_cache)
    out["table_numeric_columns"] = list(CONTINUOUS_TABLE_COLUMNS)
    out["table_values"] = extract_table_values(tables)
    return out


def golden_subprocess_env(
    base_env: Mapping[str, str] | None = None,
    *,
    disable_features: str = GOLDEN_NPY_DISABLE_CPU_FEATURES,
) -> dict[str, str]:
    env = dict(os.environ if base_env is None else base_env)
    env.pop("NPY_ENABLE_CPU_FEATURES", None)
    existing = [tok for tok in re.split(r"[\s,]+", env.get("NPY_DISABLE_CPU_FEATURES", "").strip()) if tok]
    requested = [tok for tok in re.split(r"[\s,]+", disable_features.strip()) if tok]
    env["NPY_DISABLE_CPU_FEATURES"] = ",".join(dict.fromkeys([*existing, *requested]))
    return env


def compute_digests_in_subprocess(root: Path) -> dict[str, Any]:
    with tempfile.TemporaryDirectory() as tmpdir:
        out_path = Path(tmpdir) / "phase3_golden_actual.json"
        proc = subprocess.run(
            [sys.executable, str(Path(__file__).resolve()), str(root), str(out_path)],
            env=golden_subprocess_env(),
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode != 0:
            raise RuntimeError(
                f"phase3 golden subprocess failed (exit {proc.returncode}): "
                f"{proc.stderr.strip() or proc.stdout.strip()}"
            )
        return dict(json.loads(out_path.read_text(encoding="utf-8")))


def _run_cli(argv: Sequence[str]) -> None:
    root, out_path = Path(argv[0]), Path(argv[1])
    api = types.SimpleNamespace(
        **{k: v for module in (asof_history, arm1_graph) for k, v in vars(module).items()}
    )
    out_path.write_text(json.dumps(compute_digests(api, root), allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    _run_cli(sys.argv[1:])
