"""Compare a benchmark refit's persisted test panel with the recorded v1 panel.

Pairs rows on (model_id, case, fold_id, h, origin) and reports, per family, the rows
compared, the rows with a missing forecast on either side, the largest absolute
forecast difference, and how many rows differ at all.

Usage: compare_benchmarks.py <refit-root> <v1-root>
Both roots hold panels/benchmarks-test/panel.csv.
"""
import argparse
import csv
from collections import defaultdict
from pathlib import Path

PANEL = Path("panels") / "benchmarks-test" / "panel.csv"


def load(root):
    with open(root / PANEL, newline="", encoding="utf-8") as handle:
        return {(r["model_id"], r["case"], r["fold_id"], r["h"], r["origin"]): r for r in csv.DictReader(handle)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("refit_root", type=Path)
    parser.add_argument("v1_root", type=Path)
    args = parser.parse_args()

    refit, v1 = load(args.refit_root), load(args.v1_root)
    if set(refit) != set(v1):
        raise SystemExit("PANEL_KEYS_DIFFER: the two panels do not cover the same rows")

    stats = defaultdict(lambda: {"compared": 0, "missing": 0, "max": 0.0, "differing": 0})
    for key, row in refit.items():
        stat = stats[key[0]]
        left, right = row["forecast"], v1[key]["forecast"]
        if left == "" or right == "":
            stat["missing"] += 1
            continue
        diff = abs(float(left) - float(right))
        stat["compared"] += 1
        stat["max"] = max(stat["max"], diff)
        if diff != 0.0:
            stat["differing"] += 1

    print(f"{'family':22s} {'compared':>8s} {'missing':>7s} {'max_abs_diff':>12s} {'differing':>9s}")
    for family in sorted(stats):
        stat = stats[family]
        print(f"{family:22s} {stat['compared']:8d} {stat['missing']:7d} {stat['max']:12.3e} {stat['differing']:9d}")


if __name__ == "__main__":
    main()
