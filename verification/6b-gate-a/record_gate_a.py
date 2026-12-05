"""Record the 6b.2.1 battery (GATE-A) on a recorded Arm 1 run. Fits nothing.

The notebook's 6b.2.1 cell prints its result and writes no file. This script executes that same
cell, unchanged, once per supervision case, and serialises the reports the cell built. It adds no
statistic of its own. The cell needs the notebook's fold geometry; this script builds only that,
with the package functions the notebook itself calls, instead of running the notebook's Phase 3
graph build, which the cell does not read.

Usage, from the project root, in the project image:

    python verification/6b-gate-a/record_gate_a.py --out <new directory> --commit <git commit>

It refuses an output directory that already exists.
"""
from __future__ import annotations

import argparse
import contextlib
import dataclasses
import io
import json
import math
import os
from pathlib import Path
from typing import Any

import pandas as pd

from abacus_core import inference
from abacus_core.arm1_graph import HORIZONS, rolling_folds_for_horizon
from abacus_core.model.run_specs import test_fold_ids
from abacus_core.timing import scoreable_validation_origins
from abacus_core.tuning.bundle import code_digest

PROJECT_ROOT = Path(__file__).resolve().parents[2]
NOTEBOOK = PROJECT_ROOT / "notebook" / "Abacus_Unified_STGNN_FINAL.ipynb"
FEATURES_CSV = PROJECT_ROOT / "data" / "derived-v5" / "master_features_source-preview-v5-monthly-native-level-v1.csv"
ARM1_ROOT = PROJECT_ROOT / "verification" / "6a-arm1-oos" / "root"
FREEZE = PROJECT_ROOT / "verification" / "6a-freeze" / "freeze.json"
EXPECT = PROJECT_ROOT / "verification" / "6a-freeze" / "inputs" / "expect.json"
CELL_ID = "t6b21-run"
CASES = ("cpi_only", "forecast_all")
ARM = "arm1"
PERIOD = "test"
GATING_HORIZON = 6
DESCRIPTIVE_HORIZON = 12
SCHEMA = "abacus-6b-gate-a-report-v1"
# Per-fold MASE tuples are left out: the record holds the pair-level aggregates the report tables cite.
OMITTED_PAIR_FIELDS = ("model_mase_per_fold", "benchmark_mase_per_fold")


def geometry() -> dict[str, Any]:
    """The names the 6b.2.1 cell reads from the notebook, built as the notebook builds them."""
    features = pd.read_csv(FEATURES_CSV, float_precision="round_trip")
    month_ends = pd.DatetimeIndex(pd.to_datetime(features["origin"])).drop_duplicates().sort_values()
    if len(month_ends) != 432:
        raise RuntimeError(f"expected 432 month ends, found {len(month_ends)}")
    if tuple(HORIZONS) != tuple(inference.SUPPORTED_HORIZONS):
        raise RuntimeError("the graph horizons and the inference horizons differ")
    folds = {h: rolling_folds_for_horizon(month_ends, h) for h in HORIZONS}
    if any(len(fold_list) != 104 for fold_list in folds.values()):
        raise RuntimeError("expected 104 folds at every horizon")
    return {
        "HORIZONS": HORIZONS,
        "T5_BENCH_ROOT": None,
        "t312_folds": folds,
        "t312_trim": {h: scoreable_validation_origins(folds[h], h) for h in HORIZONS},
        "t6a_test_ids": {h: test_fold_ids(folds[h]) for h in HORIZONS},
    }


def cell_source() -> str:
    cells = {cell.get("id"): cell for cell in json.loads(NOTEBOOK.read_text(encoding="utf-8"))["cells"]}
    return "".join(cells[CELL_ID]["source"])


def cell_environment(case: str) -> dict[str, str]:
    return {
        "ABACUS_6B_INFERENCE": "1",
        "ABACUS_6B_ROOT": str(ARM1_ROOT),
        "ABACUS_6B_CASE": case,
        "ABACUS_6B_ARM": ARM,
        "ABACUS_6B_PERIOD": PERIOD,
        "ABACUS_6A_FREEZE": str(FREEZE),
        "ABACUS_6A_EXPECT": str(EXPECT),
    }


def run_cell(source: str, names: dict[str, Any], case: str) -> tuple[dict[str, Any], str]:
    """Execute the notebook cell for one case; return its namespace and what it printed."""
    saved = dict(os.environ)
    namespace = dict(names)
    printed = io.StringIO()
    try:
        for name in [name for name in os.environ if name.startswith("ABACUS_")]:
            del os.environ[name]
        os.environ.update(cell_environment(case))
        with contextlib.redirect_stdout(printed):
            exec(compile(source, CELL_ID, "exec"), namespace)  # noqa: S102 - the committed notebook cell
    finally:
        os.environ.clear()
        os.environ.update(saved)
    return namespace, printed.getvalue()


def plain(value: Any) -> Any:
    """JSON-safe copy: tuples become lists and a non-finite float becomes null."""
    if isinstance(value, dict):
        return {key: plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [plain(item) for item in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def pair_record(pair: inference.PairReport) -> dict[str, Any]:
    record = dataclasses.asdict(pair)
    for name in OMITTED_PAIR_FIELDS:
        record.pop(name)
    record["statistics"] = {statistic["statistic"]: statistic for statistic in record["statistics"]}
    return record


def horizon_report(namespace: dict[str, Any], case: str, horizon: int, identity: dict[str, Any]) -> dict[str, Any]:
    report: inference.BatteryReport = namespace["t6b21_reports"][horizon]
    if (report.case, report.arm, report.period, report.horizon) != (case, ARM, PERIOD, horizon):
        raise RuntimeError(f"the cell's report is not {case}/{ARM}/{PERIOD}/h={horizon}")
    record: dict[str, Any] = {
        "schema": SCHEMA,
        "case": case,
        "arm": ARM,
        "period": PERIOD,
        "horizon": horizon,
        "gating": horizon == GATING_HORIZON,
        "descriptive": horizon == DESCRIPTIVE_HORIZON,
        "alpha": report.alpha,
        "model_id": report.model_id,
        "synthetic": report.synthetic,
        "scope": report.scope,
        "identity": identity,
        "provenance": dict(report.provenance),
        "pairs": [pair_record(pair) for pair in report.pairs],
        "gate": None,
    }
    if horizon == GATING_HORIZON:
        record["gate"] = dataclasses.asdict(namespace["t6b21_gate"])
    return plain(record)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", required=True, type=Path, help="a directory that does not exist yet")
    parser.add_argument("--commit", required=True, help="the git commit this checkout is at (the image has no git)")
    arguments = parser.parse_args()
    arguments.out.mkdir(parents=True, exist_ok=False)

    names = geometry()
    source = cell_source()
    output_lines: list[str] = []
    for case in CASES:
        namespace, printed = run_cell(source, names, case)
        identity = {
            "code_commit": arguments.commit,
            "code_digest": code_digest(PROJECT_ROOT),
            "notebook_cell": CELL_ID,
            "tuning_freeze_digest": namespace["t6b21_model_freeze"],
            "benchmark_freeze_digest": namespace["t6b21_benchmark_freeze"],
            "model_panel": dict(namespace["t6b21_model"].manifest),
            "benchmark_panel": dict(namespace["t6b21_benchmark"].manifest),
        }
        output_lines.append(f"# case={case} arm={ARM} period={PERIOD}\n{printed}")
        for horizon in HORIZONS:
            path = arguments.out / f"{case}-h{horizon:02d}.json"
            with path.open("x", encoding="utf-8") as handle:
                handle.write(json.dumps(horizon_report(namespace, case, horizon, identity), indent=2, sort_keys=True) + "\n")
    with (arguments.out / "cell-output.txt").open("x", encoding="utf-8") as handle:
        handle.write("".join(output_lines))
    print(f"wrote {len(CASES) * len(HORIZONS)} reports and cell-output.txt under {arguments.out}")


if __name__ == "__main__":
    main()
