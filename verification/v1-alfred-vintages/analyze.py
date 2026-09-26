#!/usr/bin/env python3
"""V-1 analysis: observation vs vintage start, and fold-1 masking.

Reads only the persisted CSVs. No network. Runs inside the pinned image
because the fold geometry comes from the real build_monthly_folds at the
blueprint per-horizon configuration, not a hand-built window.
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, "/work/src")
from abacus_core import timing  # noqa: E402

HERE = Path(__file__).resolve().parent
STUDY_STARTS = (1990, 2000, 2015)
BLUEPRINT_HORIZONS = (1, 3, 6, 12)
HEADLINE_HORIZON = 6


def load() -> tuple[list[dict[str, str]], list[str]]:
    vintages = {r["series_id"]: r for r in csv.DictReader(open(HERE / "earliest_vintages.csv"))}
    first_obs = {r["series_id"]: r["first_observation"]
                 for r in csv.DictReader(open(HERE / "first_observations.csv"))}
    rows = []
    for series_id, row in vintages.items():
        rows.append({
            "series_id": series_id,
            "group": row["group"],
            "first_observation": first_obs.get(series_id, ""),
            "first_vintage": row["earliest_vintage"],
        })
    part_c = [r["series_id"] for r in rows if r["group"] == "part_c"]
    return rows, part_c


def gap_years(first_obs: str, first_vintage: str) -> float | None:
    if not first_obs or not first_vintage:
        return None
    a, b = pd.Timestamp(first_obs), pd.Timestamp(first_vintage)
    return (b - a).days / 365.25


def fold_one(study_start: int, horizon: int) -> timing.FoldWindow:
    """Fold 0 at the blueprint per-horizon configuration, from the real builder."""
    index = pd.date_range(f"{study_start}-01-31", "2026-08-31", freq="ME")
    policy = timing.TimingPolicy(
        mode="rolling",
        rolling_window_years=10,
        validation_months=0,
        test_months=12,
        embargo_months=max(3, horizon - 1),
        purge_months=horizon,
        rolling_status="verified",
        stage_id="V-1",
    )
    folds = timing.build_monthly_folds(index, policy, n_folds=None, min_train_months=1)
    if not folds:
        raise SystemExit(f"no fold fits for study_start={study_start} horizon={horizon}")
    return folds[0]


def classify(vintage: str, train_start: pd.Timestamp, train_end: pd.Timestamp) -> str:
    """Availability of one series across fold 1's training window."""
    if not vintage:
        return "masked"
    stamp = pd.Timestamp(vintage)
    if stamp <= train_start:
        return "available"
    if stamp <= train_end:
        return "partial"
    return "masked"


def main() -> int:
    rows, part_c = load()
    for row in rows:
        row["gap"] = gap_years(row["first_observation"], row["first_vintage"])

    rows.sort(key=lambda r: (r["first_vintage"] or "9999-99-99", r["series_id"]))

    out: list[str] = []
    out.append("# V-1: observation history vs ALFRED vintage history\n")
    out.append("Sorted by first vintage date. `gap` is how long the series had been "
               "published before ALFRED began archiving real-time snapshots of it.\n")
    out.append("| Series | Group | First observation | First vintage | Gap (years) |")
    out.append("| --- | --- | --- | --- | --- |")
    for row in rows:
        gap = f"{row['gap']:.1f}" if row["gap"] is not None else "—"
        out.append(f"| `{row['series_id']}` | {row['group']} | "
                   f"{row['first_observation'] or '**none**'} | "
                   f"{row['first_vintage'] or '**none**'} | {gap} |")

    part_c_rows = [r for r in rows if r["group"] == "part_c"]
    gaps = sorted(r["gap"] for r in part_c_rows if r["gap"] is not None)
    median = gaps[len(gaps) // 2]
    out.append(f"\nPart C gap: min {gaps[0]:.1f}y, median {median:.1f}y, max {gaps[-1]:.1f}y "
               f"(n = {len(gaps)}).\n")

    out.append("\n## Fold 1 masking by study start\n")
    out.append("Fold 1 is fold 0 from `build_monthly_folds` at the blueprint per-horizon "
               "configuration: rolling, 10-year span, purge h, embargo max(3, h-1), "
               "12-month test, no validation block.\n")
    out.append("A predictor is **available** if its first vintage is at or before the "
               "training window opens, **partial** if the vintage begins inside the "
               "window, and **masked** if it has no vintage by the time the window "
               "closes — nothing to fit on.\n")

    for horizon in BLUEPRINT_HORIZONS:
        out.append(f"\n### h = {horizon}\n")
        out.append("| Study start | Train window (fold 1) | Available | Partial | Masked |")
        out.append("| --- | --- | --- | --- | --- |")
        for study_start in STUDY_STARTS:
            fold = fold_one(study_start, horizon)
            train_start = pd.Timestamp(fold.train_start)
            train_end = pd.Timestamp(fold.train_end)
            counts = {"available": 0, "partial": 0, "masked": 0}
            for row in part_c_rows:
                counts[classify(row["first_vintage"], train_start, train_end)] += 1
            out.append(f"| {study_start} | {train_start.date()} → {train_end.date()} | "
                       f"{counts['available']} | {counts['partial']} | "
                       f"**{counts['masked']}** / {len(part_c_rows)} |")

    out.append(f"\n### Which series are masked at h = {HEADLINE_HORIZON}\n")
    for study_start in STUDY_STARTS:
        fold = fold_one(study_start, HEADLINE_HORIZON)
        train_start = pd.Timestamp(fold.train_start)
        train_end = pd.Timestamp(fold.train_end)
        masked = [r["series_id"] for r in part_c_rows
                  if classify(r["first_vintage"], train_start, train_end) == "masked"]
        partial = [r["series_id"] for r in part_c_rows
                   if classify(r["first_vintage"], train_start, train_end) == "partial"]
        out.append(f"\n**{study_start}** — {len(masked)} masked, {len(partial)} partial")
        out.append(f"- masked: {', '.join(f'`{s}`' for s in masked) if masked else '_none_'}")
        out.append(f"- partial: {', '.join(f'`{s}`' for s in partial) if partial else '_none_'}")

    report = "\n".join(out) + "\n"
    (HERE / "observation_vs_vintage.md").write_text(report)
    print(report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
