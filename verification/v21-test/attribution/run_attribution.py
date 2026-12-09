"""Rebuild attribution/attribution.json from saved test panels, without fitting.

The v2 and v2.1 runs persist their panels under variant model ids (e.g. stgnn-v2 /
stgnn-v2_1 and their -arm4 / -arm5 counterparts). evaluate_attribution only accepts
the registered ids (stgnn, stgnn-arm4, stgnn-arm5), so the model_id column is
relabelled on load; everything else is read from the saved panels, the freeze and
the rewire report.

Usage:
  run_attribution.py --arm1-root <root> --control-root <root> --freeze <freeze.json>
      --arm1-id <model_id> [--expect <expect.json> --v1-freeze <freeze.json>
      --network v2 --screen power] --out <file>
"""

import argparse
import json
from pathlib import Path

from abacus_core import attribution
from abacus_core.model.artefacts import read_panel
from abacus_core.tuning.cli import expected_context
from abacus_core.tuning.freeze import load_frozen, require_frozen
from abacus_core.tuning.protocol import OOS_SEEDS


def verify_freeze(freeze, *, expect_path, v1_freeze_path, network, screen):
    if expect_path is None:
        return
    if screen == "power" or network == "v2":
        if v1_freeze_path is None:
            raise RuntimeError("verifying a v2 or power freeze requires --v1-freeze")
        variant = {"network": network}
        if screen == "power":
            from abacus_core.tuning.power_registry import SCREEN_POLICY
            variant["screen"] = "power"
            variant["screen_policy"] = dict(SCREEN_POLICY)
        if network == "v2":
            from abacus_core.tuning.v2_registry import NETWORK_POLICY
            variant["network_policy"] = dict(NETWORK_POLICY)
        expected = expected_context(
            str(expect_path), variant=variant, v1_freeze_path=str(v1_freeze_path),
        )
    else:
        expected = expected_context(str(expect_path))
    require_frozen(freeze, expected)


def load_arm(root, arm, source_model_id, freeze_digest, node_ids):
    stored = read_panel(root / "panels" / source_model_id, freeze_digest=freeze_digest)
    panel = stored.panel.copy()
    present = sorted(set(panel["model_id"].tolist()))
    if present != [source_model_id]:
        raise RuntimeError(f"{arm} panel has model_id(s) {present}, expected [{source_model_id!r}]")
    panel["model_id"] = attribution.ARM_MODEL_IDS[arm]
    return attribution.ArmPanel(
        arm=arm, panel=panel, manifest=stored.manifest, node_ids=node_ids, seeds=OOS_SEEDS,
    ), stored


def flatten(report):
    rows = [
        {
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
        }
        for variant in (report.headline, report.excluding_degenerate, report.excluding_low_change)
        for case in variant.cases
        for pair in case.pairs
    ]
    return {
        "rows": rows,
        "degenerate": len(report.degenerate_keys),
        "low_change": len(report.low_change_keys),
    }


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm1-root", type=Path, required=True)
    parser.add_argument("--control-root", type=Path, required=True)
    parser.add_argument("--freeze", type=Path, required=True)
    parser.add_argument("--expect", type=Path, default=None)
    parser.add_argument("--v1-freeze", type=Path, default=None)
    parser.add_argument("--network", choices=("v1", "v2"), default="v2")
    parser.add_argument("--screen", choices=("original", "power"), default="power")
    parser.add_argument("--arm1-id", required=True)
    parser.add_argument("--arm4-id", default=None)
    parser.add_argument("--arm5-id", default=None)
    parser.add_argument("--out", type=Path, required=True)
    return parser.parse_args()


def main():
    args = parse_args()

    freeze = load_frozen(args.freeze)
    verify_freeze(
        freeze,
        expect_path=args.expect,
        v1_freeze_path=args.v1_freeze,
        network=args.network,
        screen=args.screen,
    )
    rewire = json.loads((args.control_root / "rewire_report.json").read_text(encoding="utf-8"))
    if rewire.get("freeze_digest") != freeze.freeze_digest:
        raise RuntimeError(
            f"rewire_report freeze_digest {rewire.get('freeze_digest')!r} != freeze {freeze.freeze_digest!r}"
        )
    if rewire.get("period") != "test":
        raise RuntimeError(f"rewire_report period is {rewire.get('period')!r}, expected 'test'")
    node_ids = tuple(rewire["node_ids"])

    source_ids = {
        "arm1": args.arm1_id,
        "arm4": args.arm4_id or f"{args.arm1_id}-arm4",
        "arm5": args.arm5_id or f"{args.arm1_id}-arm5",
    }
    arms, stored = {}, {}
    for arm in attribution.ARM_ORDER:
        root = args.arm1_root if arm == "arm1" else args.control_root
        arms[arm], stored[arm] = load_arm(root, arm, source_ids[arm], freeze.freeze_digest, node_ids)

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
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(flatten(report), indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
