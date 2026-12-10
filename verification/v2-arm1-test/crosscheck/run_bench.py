"""Run the notebook's benchmark cells (bridge, SARIMA, XGBoost, harness, persist) outside the notebook.

The cells are the notebook export's own text, executed in one namespace in notebook order. The graph,
model and STGNN cells are skipped (the benchmarks read none of their names). Four marked substitutions
fan the per-(fold, h) fits and the per-origin feature snapshot out to forked workers; each fit is the
notebook's own call, one thread, and results are merged back in the notebook's own order.
"""
import json
import os
import sys
import time
import traceback
from pathlib import Path

EXPORT = Path("/work/notebook/Abacus_Unified_STGNN_FINAL.py")
REF_FREEZE = Path(os.environ["BENCH_REF_FREEZE"])
WORKERS = int(os.environ.get("BENCH_WORKERS", "40"))

RUN_CELLS = list(range(1, 27)) + [27, 49, 50, 51, 52, 53, 54, 62, 63, 64, 65, 66, 67, 68, 69]
CELL27_STOP = "if PHASE3_BUILD is None:\n    t312_fold_source = t312_fold_inputs"

SUBS = {
    62: [
        ("t511_forecasts, t511_failures, t511_fallbacks = t511_fit_candidate_on_folds(",
         "t511_forecasts, t511_failures, t511_fallbacks = bench_par_fit(t511_fit_candidate_on_folds, 3, ", 1),
        ("t511_test_forecasts, t511_test_failures, t511_test_fallbacks = t511_fit_candidate_on_folds(",
         "t511_test_forecasts, t511_test_failures, t511_test_fallbacks = bench_par_fit(t511_fit_candidate_on_folds, 3, ", 1),
    ],
    63: [
        ("""t521_origin_z = {}
for t521_position, t521_origin in enumerate(month_ends):
    t521_hist, _t521_flags = monthly_history_asof(
        t311_events_by_series, t521_origin, t311_policies, t311_first_vintages, fallback=True,
    )
    t521_hist = t521_hist.loc[:t521_origin.to_period("M")]
    t521_origin_z[t521_position] = apply_arm1(represent_levels(t521_hist, t311_policies), t311_flags)
""",
         """def bench_t521_one(t521_origin):
    t521_hist, _t521_flags = monthly_history_asof(
        t311_events_by_series, t521_origin, t311_policies, t311_first_vintages, fallback=True,
    )
    t521_hist = t521_hist.loc[:t521_origin.to_period("M")]
    return apply_arm1(represent_levels(t521_hist, t311_policies), t311_flags)


t521_origin_z = dict(enumerate(bench_map(bench_t521_one, list(month_ends))))
""", 1),
    ],
    64: [
        ("t522_forecasts = t522_fit_candidate_on_folds(t522_candidate, T522_VALIDATION_FOLDS)",
         "t522_forecasts = bench_par_fit(t522_fit_candidate_on_folds, 1, t522_candidate, T522_VALIDATION_FOLDS)", 1),
        ("XGBOOST_FORECASTS.update(t522_fit_candidate_on_folds(",
         "XGBOOST_FORECASTS.update(bench_par_fit(t522_fit_candidate_on_folds, 1, ", 1),
    ],
}


def log(*parts):
    print(time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), *parts, flush=True)


def split_cells(text):
    cells, current = [], []
    for line in text.splitlines(keepends=True):
        if line.startswith("# In["):
            cells.append("".join(current))
            current = []
        else:
            current.append(line)
    cells.append("".join(current))
    return cells[1:]          # cells[0] is the export header, before the first "# In[ ]:"


def bench_map(fn, items):
    from abacus_core.model.walkforward import map_forked
    return list(map_forked(fn, items, WORKERS))


def bench_par_fit(fit_fn, n_out, candidate, folds_by_h):
    """fit_fn(candidate, folds_by_h), one (h, fold) per worker, merged in the notebook's (h, fold) order."""
    items = [(h, fold) for h, folds in folds_by_h.items() for fold in folds]
    results = bench_map(lambda item: fit_fn(candidate, {item[0]: (item[1],)}), items)
    if n_out == 1:
        merged = {}
        for part in results:
            merged.update(part)
        return merged
    merged = tuple({} for _ in range(n_out))
    for part in results:
        for into, piece in zip(merged, part, strict=True):
            into.update(piece)
    return merged


def frozen_records(path, families):
    return [r for r in json.loads(Path(path).read_text(encoding="utf-8")) if r["family"] in families]


def check_freeze(root, families):
    ours = frozen_records(Path(root) / "benchmarks" / "freeze.json", families)
    ref = frozen_records(REF_FREEZE, families)
    for r in ours:
        log("  ours", r["family"], r["h"], r["candidate_id"], repr(r["pooled_mse"]))
    if ours != ref:
        for r in ref:
            log("  ref ", r["family"], r["h"], r["candidate_id"], repr(r["pooled_mse"]))
        raise SystemExit(f"BENCH_FREEZE_MISMATCH {families}: this run's winners differ from {REF_FREEZE}")
    log(f"BENCH_FREEZE_MATCH {families}: identical to the Arm 1 run's freeze, to the last digit")


def main():
    os.chdir("/work/notebook")                    # the kernel's cwd under execute_notebook.py
    os.environ.setdefault("MPLBACKEND", "Agg")
    cells = split_cells(EXPORT.read_text(encoding="utf-8"))
    log("export cells", len(cells), "workers", WORKERS)
    assert len(cells) == 74, len(cells)
    g = {"__name__": "__main__", "bench_map": bench_map, "bench_par_fit": bench_par_fit}
    start = time.perf_counter()
    for n in RUN_CELLS:
        src = cells[n - 1]
        if n == 27:
            assert src.count(CELL27_STOP) == 1
            src = src[: src.index(CELL27_STOP)]
        for old, new, count in SUBS.get(n, ()):
            assert src.count(old) == count, (n, old[:60], src.count(old))
            src = src.replace(old, new)
        first = next((ln for ln in src.splitlines() if ln.strip()), "")[:100]
        log(f"cell {n}/74 start: {first}")
        t0 = time.perf_counter()
        try:
            exec(compile(src, f"<cell {n}>", "exec"), g)
        except SystemExit:
            raise
        except BaseException:
            traceback.print_exc()
            log(f"cell {n}/74 FAILED after {time.perf_counter() - t0:.1f} s")
            sys.exit(1)
        log(f"cell {n}/74 ok {time.perf_counter() - t0:.1f} s")
        if n == 27:
            g["t312_threads"].restore_original_limits()       # as the end of 3.4.1 does, before any benchmark
        if n == 53:
            check_freeze(g["T6A_ROOT"], {"bridge"})
        if n == 62:
            check_freeze(g["T6A_ROOT"], {"bridge", "sarima"})
    log(f"BENCH_DONE {time.perf_counter() - start:.1f} s")


if __name__ == "__main__":
    main()
