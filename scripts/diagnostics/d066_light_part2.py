"""Part 2 gates on the light screen. Does not overwrite the 420-fit outputs.

Lag gate: outcome uses the neighbour at delay k, the node series stays raw.
Budget gate: V1 and L1 at wd=0.1, longer training or a larger step.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[2]
OUT = PROJECT / "verification" / "d066-leakdown"
for _p in (PROJECT / "src", PROJECT / "scripts" / "diagnostics"):
    _s = str(_p)
    if _s not in sys.path:
        sys.path.insert(0, _s)

import torch  # noqa: E402

import d066_light_synthetic as light  # noqa: E402

LAG_VARIANTS = ("L0_raw_rgat1", "L1_lin3_rgat1", "V1")
LAG_WDS = (0.1, 1.0)
LAGS = (1, 2, 6)
BUDGET_VARIANTS = ("V1", "L1_lin3_rgat1")
BUDGET_SETTINGS = (
    ("epochs200", 200, 3e-3),
    ("lr3e-2", 20, 3e-2),
)
RESULT_FIELDS = (
    "gate",
    "variant",
    "wd",
    "kind",
    "seed",
    "lag",
    "setting",
    "lr",
    "epochs",
    "epochs_completed",
    "diverged",
    "mse_ols_start",
    "mse_model",
    "mse_oracle",
    "ratio_vs_ols",
    "recoverable_share",
    "g_test_abs",
    "g_cpi_abs",
    "param_count",
)
CURVE_FIELDS = ("variant", "setting", "kind", "seed", "epoch", "loss")


def _csv_cell(value: object) -> object:
    if value is None:
        return ""
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, float):
        return f"{value:.10g}"
    return value


def _done_keys(path: Path, key_fields: tuple[str, ...]) -> set[tuple[str, ...]]:
    if not path.is_file():
        return set()
    with path.open(encoding="utf-8", newline="") as handle:
        return {tuple(row[field] for field in key_fields) for row in csv.DictReader(handle)}


def _append_row(path: Path, fields: tuple[str, ...], row: dict[str, object]) -> None:
    new_file = not path.is_file()
    with path.open("a", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
        if new_file:
            writer.writeheader()
        writer.writerow({field: _csv_cell(row[field]) for field in fields})


def _result_row(gate: str, setting: str, fit: dict[str, object]) -> dict[str, object]:
    row = {field: fit.get(field, "") for field in RESULT_FIELDS}
    row["gate"] = gate
    row["setting"] = setting
    return row


def run_lag(results_path: Path) -> int:
    keys = ("variant", "wd", "kind", "seed", "lag")
    done = _done_keys(results_path, keys)
    ran = 0
    for lag in LAGS:
        for variant in LAG_VARIANTS:
            for wd in LAG_WDS:
                for kind in light.KINDS:
                    for seed in light.SEEDS:
                        identity = (variant, f"{wd:g}", kind, str(seed), str(lag))
                        if identity in done:
                            continue
                        fit = light.fit_one(variant, wd, kind, seed, lag=lag)
                        _append_row(results_path, RESULT_FIELDS, _result_row("lag", f"k={lag}", fit))
                        ran += 1
                        print(
                            f"[lag {ran}] {variant} wd={wd:g} {kind} seed={seed} k={lag} "
                            f"mse={fit['mse_model']:.4f} share={fit['recoverable_share']} "
                            f"gcpi={fit['g_cpi_abs']:.6g}",
                            flush=True,
                        )
    return ran


def run_budget(results_path: Path, curves_path: Path) -> int:
    keys = ("variant", "setting", "kind", "seed")
    done = _done_keys(results_path, keys)
    ran = 0
    for setting, epochs, lr in BUDGET_SETTINGS:
        for variant in BUDGET_VARIANTS:
            for kind in light.KINDS:
                for seed in light.SEEDS:
                    identity = (variant, setting, kind, str(seed))
                    if identity in done:
                        continue
                    fit = light.fit_one(variant, 0.1, kind, seed, epochs=epochs, lr=lr)
                    _append_row(results_path, RESULT_FIELDS, _result_row("budget", setting, fit))
                    for epoch, loss in enumerate(fit["loss_curve"], start=1):
                        _append_row(
                            curves_path,
                            CURVE_FIELDS,
                            {
                                "variant": variant,
                                "setting": setting,
                                "kind": kind,
                                "seed": seed,
                                "epoch": epoch,
                                "loss": loss,
                            },
                        )
                    ran += 1
                    print(
                        f"[budget {ran}] {variant} {setting} {kind} seed={seed} "
                        f"epochs={fit['epochs_completed']}/{epochs} diverged={fit['diverged']} "
                        f"mse={fit['mse_model']:.4f} share={fit['recoverable_share']}",
                        flush=True,
                    )
    return ran


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--gate", choices=("lag", "budget"), required=True)
    args = parser.parse_args(argv)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True, warn_only=True)
    OUT.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    if args.gate == "lag":
        path = OUT / "part2-lag-results.csv"
        ran = run_lag(path)
    else:
        path = OUT / "part2-budget-results.csv"
        ran = run_budget(path, OUT / "part2-budget-curves.csv")
    wall = time.monotonic() - started
    manifest = {
        "gate": args.gate,
        "fits_this_process": ran,
        "wall_seconds": round(wall, 1),
        "python": sys.version,
        "torch": torch.__version__,
    }
    (OUT / f"part2-{args.gate}-manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"PART2_{args.gate.upper()}_DONE fits={ran} wall={wall:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
