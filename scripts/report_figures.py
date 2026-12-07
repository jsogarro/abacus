"""Draw report Figures 4.1, 4.2 and 4.3 from files committed on origin/main.

Every input is read with ``git show origin/main:<path>``, never from the working
tree.  Each figure is checked against the figures quoted in the report before it
is saved; a failed check skips that figure and the script exits non-zero.

Figure 4.2 needs one CPIAUCNS value per month.  Twelve months carry two
vintages, a first release and a later revision (January to August 2000 and May
to August 2016); the script keeps the row with the later ``known_at``.
Measured on origin/main ``a2f25b8`` on 2026-12-05, not asserted: keeping first
releases instead moves the index level by at most 0.2 and the twelve-month log
change by at most 0.12 percentage points, and every check below still passes.

    python scripts/report_figures.py [--ref origin/main] [--out report_figures]

The report's figures were drawn at ``a2f25b8``.  ``--ref`` defaults to
``origin/main``, which moves with each fetch, so read the report's exact data
with:

    python scripts/report_figures.py --ref a2f25b8
"""
from __future__ import annotations

import argparse
import io
import json
import subprocess
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from matplotlib.ticker import PercentFormatter

FEATURES = "data/derived-v5/master_features_source-preview-v5-monthly-native-level-v1.csv"
EVENTS = "data/derived-v5/master_events.csv"
ATTRIBUTION = "verification/6a-arm45-oos/attribution/attribution.json"

WIDTH_IN = 6.5
DPI = 300
STYLE = {
    "font.size": 10,
    "axes.labelsize": 10,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 9,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.facecolor": "white",
    "axes.spines.top": False,
    "axes.spines.right": False,
}


class CheckFailed(Exception):
    pass


def git_bytes(ref: str, path: str) -> bytes:
    return subprocess.run(
        ["git", "show", f"{ref}:{path}"], check=True, capture_output=True
    ).stdout


def check(label: str, got: float, want: float, places: int, results: list[str]) -> None:
    ok = round(got, places) == round(want, places)
    results.append(f"{'PASS' if ok else 'FAIL'}  {label}: got {got:.{places}f}, want {want:.{places}f}")
    if not ok:
        raise CheckFailed(label)


def figure_4_1(ref: str, out: Path, results: list[str]) -> Path:
    frame = pd.read_csv(io.BytesIO(git_bytes(ref, FEATURES)), dtype=str, keep_default_na=False)
    values = [c for c in frame.columns if c.endswith("__value")]
    if len(values) != 33 or len(frame) != 432:
        raise CheckFailed(f"shape: {len(values)} value columns, {len(frame)} origins")
    origin = pd.to_datetime(frame["origin"])
    share = 100.0 * frame[values].ne("").sum(axis=1) / len(values)
    year = origin.dt.year
    check("4.1 overall", float(share.mean()), 52.03, 2, results)
    for y, want in ((1990, 5.56), (2000, 30.30), (2010, 44.95), (2020, 100.0), (2025, 99.75)):
        check(f"4.1 mean {y}", float(share[year == y].mean()), want, 2, results)
    if origin.min().to_period("M") != pd.Period("1990-01") or origin.max().to_period("M") != pd.Period("2025-12"):
        raise CheckFailed(f"4.1 span {origin.min()} to {origin.max()}")

    fig, ax = plt.subplots(figsize=(WIDTH_IN, 3.0))
    ax.plot(origin, share, color="black", linewidth=1.2)
    ax.set_ylim(0, 100)
    ax.set_xlim(origin.min(), origin.max())
    ax.yaxis.set_major_formatter(PercentFormatter())
    ax.set_ylabel("Source series available")
    ax.set_xlabel("Forecast origin")
    ax.grid(axis="y", color="0.85", linewidth=0.6)
    return save(fig, out / "figure_4_1_source_availability.png")


def figure_4_2(ref: str, out: Path, results: list[str]) -> Path:
    events = pd.read_csv(io.BytesIO(git_bytes(ref, EVENTS)), dtype=str, keep_default_na=False)
    cpi = events[events["series"] == "CPIAUCNS"]
    # A few months carry a first release and a later revision.  Keep the latest
    # known_at per period_start so each month has one value.
    revised = int(cpi["period_start"].duplicated().sum())
    cpi = cpi.sort_values("known_at").drop_duplicates("period_start", keep="last")
    results.append(f"note  4.2 kept the latest vintage for {revised} months with a revision")
    level = pd.to_numeric(cpi["value"].where(cpi["value"] != ""), errors="coerce")
    series = pd.Series(level.to_numpy(), index=pd.PeriodIndex(cpi["period_start"], freq="M")).sort_index()
    full = pd.period_range(series.index.min(), series.index.max(), freq="M")
    series = series.reindex(full)  # absent months become NaN; nothing is interpolated
    change = 100.0 * (np.log(series) - np.log(series.shift(12)))

    missing = [str(m) for m in series[series.isna()].index]
    ok = missing == ["2025-10"]
    results.append(f"{'PASS' if ok else 'FAIL'}  4.2 missing months: {missing}, want ['2025-10']")
    if not ok:
        raise CheckFailed("4.2 missing months")
    lo, hi = change.idxmin(), change.idxmax()
    check(f"4.2 minimum ({lo})", float(change.min()), -2.12, 2, results)
    check(f"4.2 maximum ({hi})", float(change.max()), 8.67, 2, results)
    if str(lo) != "2009-07" or str(hi) != "2022-06":
        results.append(f"FAIL  4.2 extreme months: min {lo}, max {hi}")
        raise CheckFailed("4.2 extreme months")
    results.append("PASS  4.2 extreme months: min 2009-07, max 2022-06")

    x = series.index.to_timestamp()
    fig, (top, bottom) = plt.subplots(2, 1, figsize=(WIDTH_IN, 4.6), sharex=True)
    top.plot(x, series.to_numpy(), color="black", linewidth=1.2)
    top.set_ylabel("Index (1982–84 = 100)")
    bottom.plot(x, change.to_numpy(), color="black", linewidth=1.2)
    bottom.axhline(0, color="0.5", linewidth=0.8)
    bottom.set_ylabel("12-month log change (%)")
    bottom.set_xlabel("Month")
    bottom.set_xlim(x.min(), x.max())
    for ax in (top, bottom):
        ax.grid(axis="y", color="0.85", linewidth=0.6)
    fig.align_ylabels((top, bottom))
    return save(fig, out / "figure_4_2_cpi_level_and_change.png")


def figure_4_3(ref: str, out: Path, results: list[str]) -> Path:
    document = json.loads(git_bytes(ref, ATTRIBUTION))
    cases = [c for c in document["headline"]["cases"] if c["horizon"] == 6]
    order = ("cpi_only", "forecast_all")
    controls = (("arm4", "Rewired graph"), ("arm5", "No graph"))
    delta: dict[tuple[str, str], float] = {}
    for case in cases:
        for pair in case["pairs"]:
            delta[(case["case"], pair["control_arm"])] = float(pair["adjusted_mase_delta_median"])
    want = {
        ("cpi_only", "arm4"): -0.031, ("cpi_only", "arm5"): -0.013,
        ("forecast_all", "arm4"): -0.024, ("forecast_all", "arm5"): -0.017,
    }
    if set(delta) != set(want):
        raise CheckFailed(f"4.3 keys {sorted(delta)}")
    for key, value in want.items():
        check(f"4.3 {key[0]} {key[1]}", delta[key], value, 3, results)

    fig, ax = plt.subplots(figsize=(WIDTH_IN, 3.4))
    width = 0.36
    fills = (("0.25", ""), ("white", "///"))
    centers = np.arange(len(order))
    for i, ((arm, label), (face, hatch)) in enumerate(zip(controls, fills)):
        heights = [delta[(case, arm)] for case in order]
        ax.bar(centers + (i - 0.5) * width, heights, width, label=label,
               color=face, hatch=hatch, edgecolor="black", linewidth=0.8)
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_xticks(centers, ["CPI only", "Forecast all"])
    ax.set_ylabel("Median adjusted-MASE delta\n(control minus Arm 1)")
    ax.legend(frameon=False)
    ax.grid(axis="y", color="0.85", linewidth=0.6)
    ax.set_axisbelow(True)
    return save(fig, out / "figure_4_3_attribution_h6.png")


def save(fig: Figure, path: Path) -> Path:
    fig.tight_layout()
    fig.savefig(path, dpi=DPI)
    plt.close(fig)
    return path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--ref", default="origin/main")
    parser.add_argument("--out", default="report_figures")
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(STYLE)
    failed = False
    for draw in (figure_4_1, figure_4_2, figure_4_3):
        results: list[str] = []
        try:
            path = draw(args.ref, out, results)
            results.append(f"saved {path}")
        except CheckFailed as error:
            failed = True
            results.append(f"NOT SAVED ({error})")
        print("\n".join(results))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
