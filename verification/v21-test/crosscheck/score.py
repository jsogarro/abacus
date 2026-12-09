"""Score a recorded STGNN test panel against the freeze-matching benchmark panels and Arm 1 comparators.

Runs the notebook export's own cells in one namespace: setup, the cheap benchmarks, 6a-root, t5bench-load
with ABACUS_BENCH_ROOT (the recorded benchmark panels, checked against the tuning freeze), the 6a.2.4 audit
and tables, then 6b.2.1-run once per case. Two marked substitutions point 6b.2.1-run at the requested panel
directory and model_id. Nothing is fitted. Writes the decision tables as CSV under --out.
"""

import argparse
import os
import time
from pathlib import Path
from typing import NamedTuple

import pandas as pd

CASES = ("cpi_only", "forecast_all")
SETUP_CELLS = [*range(1, 27), 27, 49, 50, 51, 52, 53, 54, 55, 62, 64, 66, 67]
CELL27_STOP = "if PHASE3_BUILD is None:\n    t312_fold_source = t312_fold_inputs"


class Comparator(NamedTuple):
    tag: str
    panel_dir: Path
    freeze_path: Path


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


def run_cell(namespace, n, src):
    first = next((ln for ln in src.splitlines() if ln.strip()), "")[:100]
    log(f"cell {n}/74 start: {first}")
    t0 = time.perf_counter()
    ok = False
    try:
        exec(compile(src, f"<cell {n}>", "exec"), namespace)  # noqa: S102 -- executes notebook export cells
        ok = True
    finally:
        status = "ok" if ok else "FAILED"
        log(f"cell {n}/74 {status} {time.perf_counter() - t0:.1f} s")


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


def parse_compare(spec):
    parts = spec.split(":")
    if len(parts) != 3 or not all(parts):
        raise ValueError(f"--compare expects TAG:PANEL_DIR:FREEZE_JSON, got {spec!r}")
    return Comparator(parts[0], Path(parts[1]), Path(parts[2]))


def compare_arm1(namespace, args, comp):
    from abacus_core import inference
    from abacus_core.model.artefacts import read_panel
    from abacus_core.tuning.freeze import load_frozen

    model_panel_dir = args.model_root / "panels" / args.model_id
    model = read_panel(model_panel_dir, freeze_digest=namespace["t6b21_model_freeze"])
    comp_freeze = load_frozen(comp.freeze_path).freeze_digest
    other = read_panel(comp.panel_dir, freeze_digest=comp_freeze)

    scales = {}
    for ref in (model.mase_reference, other.mase_reference):
        for row in ref.itertuples(index=False):
            key = (int(row.fold_id), int(row.h))
            value = float(row.scale)
            if key in scales and scales[key] != value:
                raise RuntimeError(f"MASE scale differs at {key}: {scales[key]} vs {value}")
            scales[key] = value

    control_id = f"stgnn-{comp.tag}"
    rows = []
    for case in CASES:
        for h in namespace["HORIZONS"]:
            ids = set(namespace["t6a_test_ids"][h])
            required = pd.DataFrame(
                [(f.fold_id, h, o) for f in namespace["t312_folds"][h] if f.fold_id in ids for o in f.test_origins],
                columns=["fold_id", "h", "origin"],
            )
            frames = {}
            for label, stored in ((args.model_id, model), (control_id, other)):
                sel = stored.panel.loc[
                    (stored.panel["h"] == h) & (stored.panel["case"] == case) & (stored.panel["arm"] == "arm1")
                ]
                frames[label] = inference._panel_frame(sel, label=f"{label} panel", model_id=label, horizon=h)
            pair = inference.compare_arm_pair(
                frames[args.model_id], frames[control_id], model_id=args.model_id, control_id=control_id,
                horizon=h, mase_denominators=scales, required_origins=required,
            )
            stat = gw(pair)
            rows.append({
                "case": case, "h": h, "required": pair.required_origins, "paired": pair.paired_observations,
                f"{args.tag}_mase_median": pair.model_mase_median,
                f"{comp.tag}_mase_median": pair.benchmark_mase_median,
                "gw_z": None if stat is None else stat.signed_statistic,
                "gw_p": None if stat is None else stat.p_value,
                "gw_verdict": None if stat is None else stat.verdict,
                f"mean_sq_loss_diff_{args.tag}_minus_{comp.tag}": (
                    None if stat is None else stat.mean_squared_loss_difference
                ),
            })
    return pd.DataFrame(rows)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-root", type=Path, required=True)
    parser.add_argument("--model-id", required=True)
    parser.add_argument("--tag", required=True)
    parser.add_argument("--display-name", default=None)
    parser.add_argument("--freeze", type=Path, required=True)
    parser.add_argument("--expect", type=Path, required=True)
    parser.add_argument("--v1-freeze", type=Path, default=None)
    parser.add_argument("--bench-root", type=Path, default=Path("/work/verification/6a-arm1-oos/root"))
    parser.add_argument("--network", choices=("v1", "v2"), default="v2")
    parser.add_argument("--screen", choices=("original", "power"), default="power")
    parser.add_argument("--export", type=Path, default=Path("/work/notebook/Abacus_Unified_STGNN_FINAL.py"))
    parser.add_argument(
        "--compare", action="append", default=[], metavar="TAG:PANEL_DIR:FREEZE_JSON",
        help="Arm 1 comparator panel to score against --model-id (repeatable)",
    )
    parser.add_argument("--out", type=Path, required=True)
    return parser.parse_args()


def configure_env(args):
    os.environ.pop("ABACUS_6A_ROOT", None)
    os.environ.pop("ABACUS_6A_SENTINEL", None)
    os.environ["ABACUS_BENCH_ROOT"] = str(args.bench_root)
    os.environ["ABACUS_6A_FULL"] = "1"
    os.environ["ABACUS_6A_PERIOD"] = "test"
    os.environ["ABACUS_6A_FREEZE"] = str(args.freeze)
    os.environ["ABACUS_6A_EXPECT"] = str(args.expect)
    if args.v1_freeze is not None:
        os.environ["ABACUS_6A_V1_FREEZE"] = str(args.v1_freeze)
    os.environ["ABACUS_6A_NETWORK"] = args.network
    os.environ["ABACUS_6A_SCREEN"] = args.screen
    os.environ["ABACUS_6B_INFERENCE"] = "1"
    os.environ["ABACUS_6B_PERIOD"] = "test"
    os.environ["ABACUS_6B_ROOT"] = str(args.model_root)
    os.environ["ABACUS_6B_ARM"] = "arm1"


def run_setup_cells(cells):
    from abacus_core.benchmarks.xgboost_baseline import FullPoolXGBoostBenchmark

    namespace = {"__name__": "__main__"}
    for n in SETUP_CELLS:
        src = cells[n - 1]
        if n == 27:
            if src.count(CELL27_STOP) != 1:
                raise RuntimeError(f"cell 27 stop anchor count is {src.count(CELL27_STOP)}, expected 1")
            src = src[: src.index(CELL27_STOP)]
        run_cell(namespace, n, src)
        if n == 27:
            namespace["t312_threads"].restore_original_limits()
        if n == 64:  # the one name 6a.2.4 reads from the skipped 5.2.1-defs cell
            namespace["FullPoolXGBoostBenchmark"] = FullPoolXGBoostBenchmark
    return namespace


def run_inference_cases(namespace, cell72_src, model_id):
    subs = [
        (
            't6b21_model_dir = t6b21_root / "panels" / "stgnn"',
            f't6b21_model_dir = t6b21_root / "panels" / {model_id!r}',
            1,
        ),
        (
            '            model_id="stgnn",\n',
            f'            model_id={model_id!r},\n',
            1,
        ),
    ]
    src72 = cell72_src
    for old, new, count in subs:
        if src72.count(old) != count:
            raise RuntimeError(f"cell 72 anchor {old!r} count is {src72.count(old)}, expected {count}")
        src72 = src72.replace(old, new)

    all_rows, gates = [], []
    for case in CASES:
        os.environ["ABACUS_6B_CASE"] = case
        run_cell(namespace, 72, src72)
        all_rows += pair_rows(case, namespace["t6b21_reports"])
        gates.append({"case": case, "h6_gate": namespace["t6b21_gate"].status})
    return pd.DataFrame(all_rows), pd.DataFrame(gates)


def write_benchmark_tables(out_dir, pairs, gates, tag, display_name):
    pairs.to_csv(out_dir / f"stgnn-{tag}-vs-benchmarks-test.csv", index=False)
    gates.to_csv(out_dir / "h6-gate.csv", index=False)

    mase = {}
    for case in CASES:
        sel = pairs[pairs["case"] == case]
        mase[f"{display_name} {case}"] = sel.groupby("h")["stgnn_mase_median_own"].first()
    for bench in pairs["benchmark"].unique():
        sel = pairs[(pairs["benchmark"] == bench) & (pairs["case"] == CASES[0])]
        mase[bench] = sel.set_index("h")["benchmark_mase_median_own"]
    mase_table = pd.DataFrame(mase).T
    mase_table.to_csv(out_dir / "median-mase-test.csv")

    gw_table = pairs.assign(cell=pairs.apply(
        lambda r: "n/a" if r["gw_p"] is None or pd.isna(r["gw_p"])
        else f"{r['gw_verdict']} p={r['gw_p']:.3f} z={r['gw_z']:+.2f}", axis=1,
    ))
    gw_wide = gw_table.pivot_table(index=["case", "benchmark"], columns="h", values="cell", aggfunc="first")
    gw_wide.to_csv(out_dir / "gw-test.csv")

    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    log("MEDIAN MASE (test, own scored rows)")
    print(mase_table.round(4).to_string(), flush=True)
    log(f"GIACOMINI-WHITE (test): verdict, p, z; z<0 favours {display_name}")
    print(gw_wide.to_string(), flush=True)
    log("H6 GATE")
    print(gates.to_string(index=False), flush=True)


def main():
    args = parse_args()
    comparators = [parse_compare(spec) for spec in args.compare]
    display_name = args.display_name or f"STGNN {args.tag}"

    configure_env(args)
    os.chdir(args.export.parent)
    args.out.mkdir(parents=True, exist_ok=True)

    cells = split_cells(args.export.read_text(encoding="utf-8"))
    if len(cells) != 74:
        raise RuntimeError(f"expected 74 notebook cells, found {len(cells)}")

    namespace = run_setup_cells(cells)
    pairs, gates = run_inference_cases(namespace, cells[71], args.model_id)
    write_benchmark_tables(args.out, pairs, gates, args.tag, display_name)

    for comp in comparators:
        cmp_df = compare_arm1(namespace, args, comp)
        cmp_df.to_csv(args.out / f"{args.tag}-vs-{comp.tag}-arm1-test.csv", index=False)
        log(f"{args.tag.upper()} vs {comp.tag.upper()} ARM 1 (test): MASE medians and GW; z<0 favours {args.tag}")
        print(cmp_df.round(4).to_string(index=False), flush=True)

    log("SCORE_DONE", args.out)


if __name__ == "__main__":
    main()
