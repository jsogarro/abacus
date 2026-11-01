#!/usr/bin/env python3
"""Ex-ante classification of the swept pool. No network; reads _pool_swept.json."""
import json
from datetime import date
from pathlib import Path

HERE = Path(__file__).resolve().parent
CUTOFF = date(2000, 12, 31)          # "after 2000" == later than 2000-12-31
COVERAGE_TARGET = 0.80               # PR-3.2's threshold

# Market-quoted prices, rates, and spreads derived from them. These are not
# subject to statistical revision, so a late first vintage does not taint them:
# today's value for month t IS the value that was observable at t.
MARKET = {
    "DCOILWTICO", "DCOILBRENTEU", "DHHNGSP", "GASREGW",
    "FEDFUNDS", "GS10", "TB3MS", "T5YIE", "T10YIE", "T10Y3M", "DTWEXBGS",
}
# D-006 (Heera, 2026-09-19): the IMF commodity indices are treated as market
# prices because a rebasing is not a restatement — the 2015 rebase rescales
# the whole history by a constant, which cancels in a log change.
IMF_REBASED = {"PFOODINDEXM", "PALLFNFINDEXM"}
# Constructed indices whose movement is a genuine revision, not a rebase, so
# D-006's reasoning does not reach them. Left flagged for a human call.
BORDERLINE = {"NFCI", "CSUSHPINSA"}

rows = json.load(open(HERE / "_pool_swept.json"))

def classify(r):
    if not r["first_vintage"]:
        return "UNAVAILABLE", "not on FRED — no vintage data to classify"
    v = date.fromisoformat(r["first_vintage"])
    if r["id"] in MARKET:
        return "GREEN", "market-quoted price/rate; not revised, so the late first vintage is immaterial"
    if r["id"] in IMF_REBASED:
        return "GREEN", "IMF commodity index; market price per D-006 — the 2015 rebasing is not a restatement"
    if v > CUTOFF:
        return "VINTAGE TAINTED", f"first vintage {v} is after 2000; no PIT value exists before it"
    return "CLEAN", f"first vintage {v} is at or before 2000 and the series is revision-prone"

for r in rows:
    r["class"], r["reason"] = classify(r)
    if r["first_observation"] and r["first_vintage"]:
        a, b = date.fromisoformat(r["first_observation"]), date.fromisoformat(r["first_vintage"])
        r["gap"] = round((b - a).days / 365.25, 1)
    else:
        r["gap"] = None

order = {"GREEN": 0, "CLEAN": 1, "VINTAGE TAINTED": 2, "UNAVAILABLE": 3}
rows.sort(key=lambda r: (order[r["class"]], r["first_vintage"] or "9999", r["id"]))

PART = {"C": "Part C", "D": "Part D", "target/RouteA": "target-surrogate"}


def write_csv() -> None:
    import csv as _csv
    with (HERE / "pool_classified.csv").open("w", newline="") as fh:
        w = _csv.writer(fh)
        w.writerow(["series_id", "row", "first_observation", "first_vintage",
                    "gap_years", "part", "classification", "reason"])
        for r in rows:
            w.writerow([r["id"], r["no"], r["first_observation"] or "",
                        r["first_vintage"] or "", r["gap"] if r["gap"] is not None else "",
                        PART[r["part"]], r["class"], r["reason"]])


def write_table() -> None:
    from collections import Counter
    out = ["# Extended vintage classification: 52 candidates\n",
           "Pool: Heera's 51-predictor tab (C-1 to C-30, D-31 to D-51) plus the",
           "target-and-surrogates tab, resolved to FRED IDs. Six rows could not be",
           "swept and are listed at the end of this file.\n",
           "Sorted by classification, then first vintage.\n",
           "| Series | Row | First obs | First vintage | Gap (y) | Part | Class | Reason |",
           "| --- | --- | --- | --- | --- | --- | --- | --- |"]
    for r in rows:
        out.append(f"| `{r['id']}` | {r['no']} | {r['first_observation'] or '—'} | "
                   f"{r['first_vintage'] or '—'} | "
                   f"{r['gap'] if r['gap'] is not None else '—'} | {PART[r['part']]} | "
                   f"**{r['class']}** | {r['reason']} |")
    c = Counter(r["class"] for r in rows)
    out.append("\n## Counts\n")
    out.append("| Class | Count |")
    out.append("| --- | --- |")
    for k in ("GREEN", "CLEAN", "VINTAGE TAINTED", "UNAVAILABLE"):
        out.append(f"| {k} | {c.get(k, 0)} |")
    out.append(f"| **Total** | **{sum(c.values())}** |")
    out.append("\n## By part\n")
    for part in ("C", "D", "target/RouteA"):
        sub = Counter(r["class"] for r in rows if r["part"] == part)
        out.append(f"- **{PART[part]}**: " + ", ".join(f"{k} {v}" for k, v in sorted(sub.items())))
    out.append("\n## Classification rules\n")
    out.append("- **GREEN** — a market-quoted price, rate or spread derived from them. Not")
    out.append("  revised, so a late first vintage is immaterial: today's value for month t")
    out.append("  is the value observable at t. A-5's own table already exempts this class")
    out.append("  from vintage retrieval.")
    out.append("- **CLEAN** — first vintage at or before 2000-12-31 and the series is")
    out.append("  revision-prone, so a genuine point-in-time value exists across the study.")
    out.append("- **VINTAGE TAINTED** — first vintage after 2000-12-31. No point-in-time")
    out.append("  value exists before that date.")
    out.append("- **UNAVAILABLE** — the row resolves to no usable FRED series.")
    out.append("\nThe two IMF commodity indices are GREEN by **D-006** (Heera, 2026-09-19):")
    out.append("a rebasing is not a restatement, so the 2015 rebase rescales the whole")
    out.append("history by a constant that cancels in a log change.")
    out.append("\n## Still flagged for a human call\n")
    out.append("- **`NFCI` (C-30)** — the Chicago Fed re-estimates the index across its whole")
    out.append("  history as its input series are revised. That is a revision, not a rebase,")
    out.append("  so D-006's reasoning does not reach it. Kept TAINTED.")
    out.append("- **`CSUSHPINSA` (C-24)** — Case-Shiller revises as late-recorded sales")
    out.append("  arrive, concentrated in the most recent months, which are exactly the")
    out.append("  observations a forecast origin depends on. Kept TAINTED.")
    out.append("\n## Not swept\n")
    out.append("Four rows carry no resolvable FRED ID in Heera's sheet and were not guessed at:")
    out.append("D-40 (Michigan 5-10yr, \"MICH5YR\" unverified), D-49 (SPF via Philadelphia Fed")
    out.append("RTDRC), D-50 (BLS New Tenant Rent research series), D-51 (Atlanta Fed BIE).")
    out.append("\nTwo more resolved to IDs FRED rejects with")
    out.append("`400 \"The series does not exist\"`: D-44 `SPGSCI` and D-45")
    out.append("`GOLDAMGBD228NLBM` — the latter confirming the sheet's own warning that LBMA")
    out.append("data has been withdrawn from FRED.")
    (HERE / "pool_classified.md").write_text("\n".join(out) + "\n")


def write_coverage() -> None:
    """The >=80% date under three readings of A-5's 'candidate pool'."""
    green = {r["id"] for r in rows if r["class"] == "GREEN"}
    vintages = sorted({r["first_vintage"] for r in rows if r["first_vintage"]})

    def build(members, always):
        n = len(members)
        def at(d):
            c = sum(1 for r in members if r["id"] in always)
            c += sum(1 for r in members if r["id"] not in always and r["first_vintage"]
                     and date.fromisoformat(r["first_vintage"]) <= d)
            return c
        hit = next((v for v in vintages if at(date.fromisoformat(v)) / n >= COVERAGE_TARGET), None)
        return n, at, hit

    readings = [
        ("(a) all candidates in the denominator",
         "GREEN series counted like any other: covered only from their own first vintage.",
         *build(rows, set())),
        ("(b) GREEN excluded from the denominator",
         "A-5 exempts never-revised market prices from vintage retrieval, so they are "
         "removed from the pool the gate measures.", *build([r for r in rows if r["class"] != "GREEN"], set())),
        ("(c) GREEN counted as covered at every date",
         "Same exemption, applied by treating market prices as always available rather "
         "than by removing them.", *build(rows, green)),
    ]

    out = ["# Study start under three readings of A-5's \"candidate pool\"\n",
           "PR-3.2 sets `study start = max(1990, earliest date at which >=80% of the",
           "candidate pool has vintage coverage)`. A-5 does not say whether the",
           "never-revised market prices it exempts from vintage retrieval are inside",
           "that pool. Three readings are defensible; all three are computed here.\n",
           "| Reading | n | 1990-01-01 | 2000-01-01 | 2015-01-01 | >=80% first met |",
           "| --- | --- | --- | --- | --- | --- |"]
    for label, _why, n, at, hit in readings:
        cells = []
        for y in (1990, 2000, 2015):
            c = at(date(y, 1, 1))
            cells.append(f"{c}/{n} = {c/n:.1%}")
        out.append(f"| {label} | {n} | " + " | ".join(cells) + f" | **{hit or 'never'}** |")
    out.append("\n## What each reading assumes\n")
    for label, why, _n, _at, _hit in readings:
        out.append(f"- **{label}** — {why}")
    out.append("\n## Consequences\n")
    out.append("**No reading permits a 1990 start.** The best is 34.6%, under the reading")
    out.append("most favourable to an early start.\n")
    out.append("**No reading permits the documented 2000-2025 fallback either.** The best is")
    out.append("53.8%. `docs/preregistration.md` line 63 offers that fallback and the")
    out.append("document provides no third branch, so the gate as written cannot be")
    out.append("satisfied at any start date the rest of the design can absorb.\n")
    out.append("All three qualifying dates fall in 2013-2015. The spread between readings")
    out.append("is about 18 months, which is far less than the gap to either 1990 or 2000:")
    out.append("the choice of reading does not rescue the study period.\n")
    out.append("A 2015 start leaves roughly 130 months against the 432-month index that")
    out.append("produces PR-3.6's 116/114/109/97 labels per fold and 26 folds.")
    (HERE / "coverage_by_start_date.md").write_text("\n".join(out) + "\n")

write_csv()
write_table()
write_coverage()

hdr = ["Row", "Series ID", "First obs", "First vintage", "Gap (y)", "Part", "Class", "Reason"]
print("| " + " | ".join(hdr) + " |")
print("|" + "---|" * len(hdr))
for r in rows:
    part = {"C": "Part C", "D": "Part D"}.get(r["part"], "target/Route A")
    flag = " ⚠" if r["id"] in BORDERLINE else ""
    print(f"| {r['no']} | `{r['id']}` | {r['first_observation'] or '—'} | "
          f"{r['first_vintage'] or '—'} | {r['gap'] if r['gap'] is not None else '—'} | "
          f"{part} | **{r['class']}**{flag} | {r['reason']} |")

from collections import Counter
print("\n### Counts")
c = Counter(r["class"] for r in rows)
for k in ("GREEN", "CLEAN", "VINTAGE TAINTED", "UNAVAILABLE"):
    print(f"- {k}: {c.get(k,0)}")
print(f"- TOTAL classified: {sum(c.values())}")
print("\n### By part")
for part in ("C", "D", "target/RouteA"):
    sub = Counter(r["class"] for r in rows if r["part"] == part)
    label = {"C": "Part C", "D": "Part D"}.get(part, "target/Route A")
    print(f"- {label}: " + ", ".join(f"{k} {v}" for k, v in sorted(sub.items())))
json.dump(rows, open(HERE / "_pool_classified.json", "w"), indent=1)
