#!/usr/bin/env python3
"""V-1 extension: sweep the full Heera pool (51 predictors + target + surrogates).

Same throwaway status and persistence as fetch_vintages.py: one call per series
per endpoint, raw response written before parsing, anything already on disk is
never re-called. Reads the pool from _pool.json (built from Heera's two CSV
tabs), not from config/alfred_series.json.
"""
from __future__ import annotations
import csv, json, re, sys, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from fetch_vintages import api_key, fetch, earliest_vintage          # noqa: E402
from fetch_first_obs import fetch_first_obs, first_observation_date  # noqa: E402



def resolve(raw: str) -> str | None:
    """The primary FRED ID in a sheet cell, or None if the row names none.

    Heera's cells carry daggers, parenthetical SA alternatives, verification
    caveats and occasional slash-separated alternatives. The rule is: take the
    text before any parenthetical or em-dash aside, then before any slash or
    plus, strip the dagger, and accept it only if what remains looks like a
    FRED ID. A cell that does not yield one is reported, never guessed at.
    """
    head = re.split(r"\s*[(\u2014]", raw.strip())[0]
    head = head.split("/")[0].strip().rstrip("\u2020").strip()
    head = head.split("+")[0].strip()
    return head if re.fullmatch(r"[A-Z0-9]{2,30}", head) else None


def build_pool() -> list[dict[str, str]]:
    """Resolve both CSV tabs to FRED IDs; print any row that cannot resolve."""
    rows: list[dict[str, str]] = []
    unresolved: list[tuple[str, str, str]] = []
    with (HERE / "predictors_51.csv").open() as fh:
        for r in csv.DictReader(fh):
            sid = resolve(r["Series ticker / ID"])
            part = "C" if r["No."].startswith("C-") else "D"
            (rows.append({"no": r["No."], "part": part, "id": sid,
                          "raw": r["Series ticker / ID"], "name": r["Name"]})
             if sid else unresolved.append((r["No."], r["Name"], r["Series ticker / ID"])))
    with (HERE / "targets_surrogates.csv").open() as fh:
        for r in csv.DictReader(fh):
            sid = resolve(r["Series ticker/ID"])
            (rows.append({"no": "T-" + r["No."], "part": "target/RouteA", "id": sid,
                          "raw": r["Series ticker/ID"], "name": r["Name"]})
             if sid else unresolved.append(("T-" + r["No."], r["Name"], r["Series ticker/ID"])))
    if unresolved:
        print(f"{len(unresolved)} row(s) carry no resolvable FRED ID and are excluded:")
        for no, name, raw in unresolved:
            print(f"  {no:<6} {name[:44]:<46} raw: {raw}")
        print()
    json.dump(rows, open(HERE / "_pool.json", "w"), indent=1)
    return rows


pool = build_pool()
key = api_key()
out = []
for i, row in enumerate(pool, 1):
    sid = row["id"]
    print(f"[{i:>2}/{len(pool)}] {sid}")
    try:
        v = earliest_vintage(fetch(sid, key, all_releases=False, refresh=False),
                             all_releases=False)
    except SystemExit as e:
        print(f"    vintages FAILED: {e}"); v = None
    try:
        o = first_observation_date(fetch_first_obs(sid, key, refresh=False))
    except SystemExit as e:
        print(f"    firstobs FAILED: {e}"); o = None
    out.append({**row, "first_vintage": v, "first_observation": o})
    time.sleep(0.4)

json.dump(out, open(HERE / "_pool_swept.json", "w"), indent=1)
bad = [r["id"] for r in out if not r["first_vintage"] or not r["first_observation"]]
print(f"\nswept {len(out)}; incomplete: {bad or 'none'}")
