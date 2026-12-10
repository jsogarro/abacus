"""Rebuild attribution/attribution.json from the saved test panels, without fitting.

The control run persisted its panels under the v2 model ids (stgnn-v2, stgnn-v2-arm4,
stgnn-v2-arm5). evaluate_attribution only accepts the registered ids (stgnn,
stgnn-arm4, stgnn-arm5), so the model_id column is relabelled on load; everything
else is read from the saved panels, the freeze and the rewire report.

Usage:
  run_attribution.py --arm1-root <root> --control-root <root> --freeze <freeze.json> --out <file>
"""
import argparse
import json
from pathlib import Path

from abacus_core import attribution
from abacus_core.model.artefacts import read_panel
from abacus_core.tuning.freeze import load_frozen
from abacus_core.tuning.protocol import OOS_SEEDS

SOURCE_MODEL_IDS = {"arm1": "stgnn-v2", "arm4": "stgnn-v2-arm4", "arm5": "stgnn-v2-arm5"}


def load_arm(root, arm, freeze_digest, node_ids):
    stored = read_panel(root / "panels" / SOURCE_MODEL_IDS[arm], freeze_digest=freeze_digest)
    panel = stored.panel.copy()
    panel["model_id"] = attribution.ARM_MODEL_IDS[arm]
    return attribution.ArmPanel(
        arm=arm, panel=panel, manifest=stored.manifest, node_ids=node_ids, seeds=OOS_SEEDS,
    ), stored


def flatten(report):
    rows = []
    for variant in (report.headline, report.excluding_degenerate, report.excluding_low_change):
        for case in variant.cases:
            for pair in case.pairs:
                rows.append({
                    "variant": variant.label,
                    "case": case.case,
                    "h": case.horizon,
                    "control": pair.control_arm,
                    "gate": case.gate,
                    "arm1_mase_median": pair.report.model_mase_median,
                    "control_mase_median": pair.report.benchmark_mase_median,
                    "mase_delta_median": pair.adjusted_mase_delta_median,
                    "mase_delta_mean": pair.adjusted_mase_delta_mean,
                    "gw_verdict": pair.gw.verdict,
                    "gw_p": pair.gw.p_value,
                    "gw_signed": pair.gw.signed_statistic,
                    "gw_n": pair.gw.n_obs,
                    "gw_significant": pair.gw.significant,
                    "mean_sq_loss_diff": pair.gw.mean_squared_loss_difference,
                })
    return {
        "rows": rows,
        "degenerate": len(report.degenerate_keys),
        "low_change": len(report.low_change_keys),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm1-root", type=Path, required=True)
    parser.add_argument("--control-root", type=Path, required=True)
    parser.add_argument("--freeze", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    freeze = load_frozen(args.freeze)
    rewire = json.loads((args.control_root / "rewire_report.json").read_text(encoding="utf-8"))
    node_ids = tuple(rewire["node_ids"])

    arms, stored = {}, {}
    for arm in attribution.ARM_ORDER:
        root = args.arm1_root if arm == "arm1" else args.control_root
        arms[arm], stored[arm] = load_arm(root, arm, freeze.freeze_digest, node_ids)

    # The design's required origins, taken from Arm 1's persisted rows: 191 per horizon, the
    # 192 fold-geometry origins less the run's test exclusions. The notebook builds the same frame
    # from the fold geometry; the paired sets, and so every verdict, are identical.
    required_origins = (
        arms["arm1"].panel[["fold_id", "h", "origin"]]
        .drop_duplicates()
        .sort_values(["h", "fold_id", "origin"], kind="stable")
        .reset_index(drop=True)
    )
    selected_floors = {
        (cell.cell.horizon, cell.cell.supervision): cell.selected.df_floor for cell in freeze.cells
    }
    arm4_keys = [entry for entry in rewire["keys"] if entry["arm"] == "arm4"]
    degenerate_keys = tuple(
        (int(entry["horizon"]), int(entry["fold_id"]), int(entry["floor"]))
        for entry in arm4_keys if entry["degenerate"]
    )
    changed_fractions = {
        (int(entry["horizon"]), int(entry["fold_id"]), int(entry["floor"])): float(entry["changed_fraction"])
        for entry in arm4_keys
    }

    report = attribution.evaluate_attribution(
        arm1=arms["arm1"], arm4=arms["arm4"], arm5=arms["arm5"],
        mase_reference=stored["arm1"].mase_reference,
        required_origins=required_origins,
        selected_floors=selected_floors,
        degenerate_keys=degenerate_keys,
        changed_fractions=changed_fractions,
    )
    args.out.write_text(json.dumps(flatten(report), indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
