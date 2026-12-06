"""Score the v2 Arm 1 STGNN test panel against the recorded, freeze-matching benchmark panels.

Runs the notebook export's own cells in one namespace: setup, the cheap benchmarks, 6a-root, t5bench-load with
ABACUS_BENCH_ROOT (the recorded benchmark panels, checked against the v2 tuning freeze), the 6a.2.4 audit and
tables, then 6b.2.1-run once per case. Two marked substitutions point 6b.2.1-run at the v2 panel (panels/stgnn-v2,
model_id "stgnn-v2"). Nothing is fitted. Writes the decision tables as CSV under SCORE_OUT.
"""
import json
import os
import sys
import time
import traceback
from pathlib import Path

import pandas as pd

EXPORT = Path("/work/notebook/Abacus_Unified_STGNN_FINAL.py")
OUT = Path(os.environ["SCORE_OUT"])
V1_ROOT = Path(os.environ["SCORE_V1_ROOT"])
CASES = ("cpi_only", "forecast_all")

SETUP_CELLS = list(range(1, 27)) + [27, 49, 50, 51, 52, 53, 54, 55, 62, 64, 66, 67]
CELL27_STOP = "if PHASE3_BUILD is None:\n    t312_fold_source = t312_fold_inputs"
CELL72_SUBS = [
    ('t6b21_model_dir = t6b21_root / "panels" / "stgnn"', 't6b21_model_dir = t6b21_root / "panels" / "stgnn-v2"', 1),
    ('            model_id="stgnn",\n', '            model_id="stgnn-v2",\n', 1),
]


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
    return cells[1:]


def run_cell(g, n, src):
    first = next((ln for ln in src.splitlines() if ln.strip()), "")[:100]
    log(f"cell {n}/74 start: {first}")
    t0 = time.perf_counter()
    try:
        exec(compile(src, f"<cell {n}>", "exec"), g)
    except BaseException:
        traceback.print_exc()
        log(f"cell {n}/74 FAILED after {time.perf_counter() - t0:.1f} s")
        sys.exit(1)
    log(f"cell {n}/74 ok {time.perf_counter() - t0:.1f} s")


def gw(pair):
    stats = [s for s in pair.statistics if s.statistic == "giacomini_white"]
    return stats[0] if stats else None


def pair_rows(case, reports):
    rows = []
    for h, report in sorted(reports.items()):
        for pair in report.pairs:
            stat = gw(pair)
            rows.append({
                "case": case, "h": h, "benchmark": pair.benchmark_id,
                "required": pair.required_origins, "paired": pair.paired_observations,
                "stgnn_mase_median_pair": pair.model_mase_median,
                "benchmark_mase_median_pair": pair.benchmark_mase_median,
                "stgnn_mase_median_own": pair.model_own_mase_median,
                "benchmark_mase_median_own": pair.benchmark_own_mase_median,
                "gw_z": None if stat is None else stat.signed_statistic,
                "gw_p": None if stat is None else stat.p_value,
                "gw_verdict": None if stat is None else stat.verdict,
                "gw_status": None if stat is None else stat.status,
                "mean_sq_loss_diff": None if stat is None else stat.mean_squared_loss_difference,
            })
    return rows


def v1_vs_v2(g):
    from abacus_core import inference
    from abacus_core.model.artefacts import read_panel

    v2_root = Path(os.environ["ABACUS_6B_ROOT"])
    v2 = read_panel(v2_root / "panels" / "stgnn-v2", freeze_digest=g["t6b21_model_freeze"])
    v1_freeze = json.loads(Path(os.environ["ABACUS_6A_V1_FREEZE"]).read_text(encoding="utf-8"))["freeze_digest"]
    v1 = read_panel(V1_ROOT / "panels" / "stgnn", freeze_digest=v1_freeze)
    scales = {}
    for ref in (v2.mase_reference, v1.mase_reference):
        for row in ref.itertuples(index=False):
            key = (int(row.fold_id), int(row.h))
            value = float(row.scale)
            if key in scales and scales[key] != value:
                raise RuntimeError(f"MASE scale differs at {key}: {scales[key]} vs {value}")
            scales[key] = value
    rows = []
    for case in CASES:
        for h in g["HORIZONS"]:
            ids = set(g["t6a_test_ids"][h])
            required = pd.DataFrame(
                [(f.fold_id, h, o) for f in g["t312_folds"][h] if f.fold_id in ids for o in f.test_origins],
                columns=["fold_id", "h", "origin"],
            )
            frames = {}
            for label, stored in (("stgnn-v2", v2), ("stgnn", v1)):
                sel = stored.panel.loc[(stored.panel["h"] == h) & (stored.panel["case"] == case) & (stored.panel["arm"] == "arm1")]
                frames[label] = inference._panel_frame(sel, label=f"{label} panel", model_id=label, horizon=h)
            pair = inference.compare_arm_pair(
                frames["stgnn-v2"], frames["stgnn"], model_id="stgnn-v2", control_id="stgnn-v1",
                horizon=h, mase_denominators=scales, required_origins=required,
            )
            stat = gw(pair)
            rows.append({
                "case": case, "h": h, "required": pair.required_origins, "paired": pair.paired_observations,
                "v2_mase_median": pair.model_mase_median, "v1_mase_median": pair.benchmark_mase_median,
                "gw_z": None if stat is None else stat.signed_statistic,
                "gw_p": None if stat is None else stat.p_value,
                "gw_verdict": None if stat is None else stat.verdict,
                "mean_sq_loss_diff_v2_minus_v1": None if stat is None else stat.mean_squared_loss_difference,
            })
    return pd.DataFrame(rows)


def main():
    os.chdir("/work/notebook")
    OUT.mkdir(parents=True, exist_ok=False)
    cells = split_cells(EXPORT.read_text(encoding="utf-8"))
    assert len(cells) == 74, len(cells)
    g = {"__name__": "__main__"}
    for n in SETUP_CELLS:
        src = cells[n - 1]
        if n == 27:
            assert src.count(CELL27_STOP) == 1
            src = src[: src.index(CELL27_STOP)]
        run_cell(g, n, src)
        if n == 27:
            g["t312_threads"].restore_original_limits()
        if n == 64:                                   # the one name 6a.2.4 reads from the skipped 5.2.1-defs cell
            exec("from abacus_core.benchmarks.xgboost_baseline import FullPoolXGBoostBenchmark", g)
    src72 = cells[71]
    for old, new, count in CELL72_SUBS:
        assert src72.count(old) == count, (old, src72.count(old))
        src72 = src72.replace(old, new)
    all_rows = []
    gates = []
    for case in CASES:
        os.environ["ABACUS_6B_CASE"] = case
        run_cell(g, 72, src72)
        all_rows += pair_rows(case, g["t6b21_reports"])
        gates.append({"case": case, "h6_gate": g["t6b21_gate"].status})
    pairs = pd.DataFrame(all_rows)
    pairs.to_csv(OUT / "stgnn-v2-vs-benchmarks-test.csv", index=False)
    pd.DataFrame(gates).to_csv(OUT / "h6-gate.csv", index=False)

    mase = {}
    for case in CASES:
        sel = pairs[pairs["case"] == case]
        mase[f"STGNN v2 {case}"] = sel.groupby("h")["stgnn_mase_median_own"].first()
    for bench in pairs["benchmark"].unique():
        sel = pairs[(pairs["benchmark"] == bench) & (pairs["case"] == CASES[0])]
        mase[bench] = sel.set_index("h")["benchmark_mase_median_own"]
    mase_table = pd.DataFrame(mase).T
    mase_table.to_csv(OUT / "median-mase-test.csv")

    gw_table = pairs.assign(cell=pairs.apply(
        lambda r: "n/a" if r["gw_p"] is None or pd.isna(r["gw_p"])
        else f"{r['gw_verdict']} p={r['gw_p']:.3f} z={r['gw_z']:+.2f}", axis=1))
    gw_wide = gw_table.pivot_table(index=["case", "benchmark"], columns="h", values="cell", aggfunc="first")
    gw_wide.to_csv(OUT / "gw-test.csv")

    v12 = v1_vs_v2(g)
    v12.to_csv(OUT / "v2-vs-v1-arm1-test.csv", index=False)

    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    log("MEDIAN MASE (test, own scored rows)")
    print(mase_table.round(4).to_string(), flush=True)
    log("GIACOMINI-WHITE (test): verdict, p, z; z<0 favours STGNN v2")
    print(gw_wide.to_string(), flush=True)
    log("H6 GATE")
    print(pd.DataFrame(gates).to_string(index=False), flush=True)
    log("V2 vs V1 ARM 1 (test): MASE medians and GW; z<0 favours v2")
    print(v12.round(4).to_string(index=False), flush=True)
    log("SCORE_DONE", OUT)


if __name__ == "__main__":
    main()
