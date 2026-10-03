# 1.1.4a one-off data checks (Section 7). Not pasted into the notebook.
# Steps: 7.3 integrity, 7.4 first vintage, 7.5 revision scan, 7.6 grid sanity,
# and the Section 8.4 Invariant 9 dry run (completed calendar months only).

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

def repo_root(start: Path) -> Path:
    marker = Path("data/derived-v5/master_events.csv")
    for candidate in (start.resolve(), *start.resolve().parents):
        if (candidate / marker).is_file():
            return candidate
    raise FileNotFoundError("master_events.csv was not found")


ROOT = repo_root(Path(__file__).resolve())
EVENTS = ROOT / "data" / "derived-v5" / "master_events.csv"
MANIFEST = ROOT / "data" / "derived-v5" / "master_events.manifest.json"
REGISTRY = ROOT / "config" / "alfred_series.json"
CONTRACT = ROOT / "config" / "macro_data_contract.json"
EARLIEST = ROOT / "verification" / "v1-alfred-vintages" / "earliest_vintages.csv"
REPORT = ROOT / "notebook" / "oneoff_checks_report.md"
METADATA = ROOT / "config" / "series_config_metadata_v1.json"
# Owner 2026-10-01: operative first vintage is the events-file date. The CSV
# date is the ALFRED-source first vintage and is informational only.
ACCEPTED_VINTAGE_GAP = {
    "CPIAUCNS": ("1990-02-21", "1949-03-24"),
    "CPIUFDNS": ("1990-02-21", "1949-03-24"),
}

EVENT_COLUMNS = {
    "series",
    "period_start",
    "period_end",
    "known_at",
    "value",
    "version",
    "source",
    "units",
    "adjustment",
    "state",
}

# Appendix A.1 GREEN rows. IMF indices are GREEN by D-006, including a 2015 rebase.
MARKET_GREEN = ("DCOILWTICO", "GASREGW", "DHHNGSP", "FEDFUNDS", "GS10")
D006_GREEN = ("PFOODINDEXM", "PALLFNFINDEXM")
ROUTE_A = ("CPILFENS", "CPIUFDNS", "CPIENGNS")
# Appendix A.1 L_s. Nodes are model_v1 minus Route A (D-05).
L_S = {
    "CPIAUCNS": 1,
    "MEDCPIM158SFRBCLE": 1,
    "TRMMEANCPIM158SFRBCLE": 1,
    "CORESTICKM159SFRBATL": 1,
    "PPIACO": 2,
    "WPUFD49207": 2,
    "WPUID61": 2,
    "WPUID62": 2,
    "IR": 2,
    "DCOILWTICO": 1,
    "GASREGW": 1,
    "DHHNGSP": 1,
    "PFOODINDEXM": 1,
    "PALLFNFINDEXM": 1,
    "UNRATENSA": 1,
    "PAYNSA": 1,
    "CEU3000000007": 1,
    "CEU0500000008": 1,
    "ICNSA": 1,
    "IPB50001N": 2,
    "RSAFSNA": 2,
    "HOUSTNSA": 2,
    "PERMITNSA": 2,
    "CSUSHPINSA": 3,
    "FEDFUNDS": 1,
    "GS10": 1,
    "M2NS": 2,
    "TOTALNS": 2,
    "MICH": 1,
    "NFCI": 1,
}


def _sha256_lf(path: Path) -> tuple[str, str, int]:
    """Working-tree SHA-256, plus SHA-256 after CRLF is normalized to LF."""
    raw = path.read_bytes()
    normalized = raw.replace(b"\r\n", b"\n")
    return hashlib.sha256(raw).hexdigest(), hashlib.sha256(normalized).hexdigest(), len(raw)


def _infer_cadence(start: pd.Series, end: pd.Series) -> tuple[str, float]:
    """Map period widths to M/D/W/Q. Point dates use month-end vs Monday share."""
    width = (end - start).dt.days
    median = int(width.median())
    if 27 <= median <= 31:
        calendar = (
            (start.dt.day == 1)
            & end.dt.is_month_end
            & (start.dt.to_period("M") == end.dt.to_period("M"))
        )
        return "M", float(calendar.mean())
    if median == 6:
        return "W", float((width == 6).mean())
    if 89 <= median <= 92:
        return "Q", float(((width >= 89) & (width <= 92)).mean())
    if median == 0:
        point = width == 0
        month_end = float((point & end.dt.is_month_end).mean())
        monday = float((point & (end.dt.dayofweek == 0)).mean())
        if month_end >= 0.95:
            return "M", month_end
        if monday >= 0.95:
            return "W", monday
        return "D", float(point.mean())
    return "OTHER", 0.0


def _write(lines: list[str]) -> None:
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _month_ordinal(dates: pd.Series) -> np.ndarray:
    return (dates.dt.year.to_numpy(dtype=np.int64) * 12 + dates.dt.month.to_numpy(dtype=np.int64))


def _invariant9(finite: pd.DataFrame, first_vintage: pd.Series) -> tuple[list[str], list[str]]:
    """Real-time completed-month dry run. Shortfalls are STOP-A3."""
    origins = pd.date_range("2000-01-31", "2025-12-31", freq="ME")
    if len(origins) != 312:
        raise RuntimeError(f"expected 312 month-end origins, got {len(origins)}")
    origin_ord = _month_ordinal(pd.Series(origins))
    summary = [
        "## 8.4 Invariant 9 dry run",
        "",
        "Real-time slice only (`known_at <= origin`), finite rows, completed calendar months "
        "(`period_end <= origin`). Reference month is the calendar month of `period_end`. "
        "`last_ref_after_truncation = min(last_ref, expected)` with `expected = origin month - L_s`. "
        "A shortfall is `last_ref < expected`.",
        "",
        "| series | L_s | origins_checked | last_ref_later | last_ref_equal | shortfalls |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    shortfalls: list[str] = []
    for series, lag in L_S.items():
        block = finite.loc[
            finite["series"] == series, ["known_at", "period_end", "value"]
        ]
        block = block.loc[block["value"].notna()]
        ready = np.maximum(block["known_at"].to_numpy(), block["period_end"].to_numpy())
        ref = _month_ordinal(block["period_end"])
        admit = origins.searchsorted(ready, side="left")
        order = np.argsort(admit, kind="mergesort")
        admit = admit[order]
        ref = ref[order]
        cum = np.maximum.accumulate(ref)
        pos = np.searchsorted(admit, np.arange(len(origins)), side="right") - 1
        fv = pd.Timestamp(first_vintage.loc[series])
        later = equal = short = checked = 0
        for i, origin in enumerate(origins):
            if origin < fv:
                continue
            checked += 1
            expected = int(origin_ord[i] - lag)
            if pos[i] < 0:
                short += 1
                shortfalls.append(f"{series} {origin.date().isoformat()} last_ref=missing expected={expected}")
                continue
            last = int(cum[pos[i]])
            if last > expected:
                later += 1
            elif last == expected:
                equal += 1
            else:
                short += 1
                last_p = pd.Period(year=(last - 1) // 12, month=(last - 1) % 12 + 1, freq="M")
                exp_p = pd.Period(year=(expected - 1) // 12, month=(expected - 1) % 12 + 1, freq="M")
                shortfalls.append(
                    f"{series} {origin.date().isoformat()} last_ref={last_p} expected={exp_p}"
                )
        summary.append(
            f"| {series} | {lag} | {checked} | {later} | {equal} | {short} |"
        )
    summary.append("")
    summary.append(f"- truncation shortfalls: {len(shortfalls)}")
    return summary, shortfalls


def _revision_disclosure(finite: pd.DataFrame, model_v1: list[str]) -> dict[str, dict[str, object]]:
    """Share of reference periods revised, and the largest consecutive relative change."""
    keys = ["series", "period_start", "period_end"]
    nunique = finite.groupby(keys, observed=True)["value"].nunique()
    n_periods = nunique.groupby("series", observed=True).size()
    revised_counts = nunique[nunique > 1].groupby("series", observed=True).size()
    ordered = finite.sort_values(keys + ["version"]).drop_duplicates(keys + ["version"])
    ordered["prev_value"] = ordered.groupby(keys, observed=True)["value"].shift(1)
    ordered["prev_version"] = ordered.groupby(keys, observed=True)["version"].shift(1)
    changed = ordered.loc[ordered["prev_value"].notna() & (ordered["value"] != ordered["prev_value"])].copy()
    changed["relative"] = (changed["value"] - changed["prev_value"]).abs() / changed["prev_value"].abs()
    changed.loc[changed["prev_value"] == 0, "relative"] = np.nan
    finite_rel = changed.loc[changed["relative"].notna()]
    zero_base = set(changed.loc[changed["prev_value"] == 0, "series"].astype(str))
    best: dict[str, pd.Series] = {}
    if len(finite_rel):
        best = {str(series): finite_rel.loc[idx] for series, idx in finite_rel.groupby("series")["relative"].idxmax().items()}
    out: dict[str, dict[str, object]] = {}
    for series in model_v1:
        revised_n = int(revised_counts.loc[series]) if series in revised_counts.index else 0
        total_n = int(n_periods.loc[series]) if series in n_periods.index else 0
        row = best.get(series)
        detail = None
        largest: float | None = None
        if row is not None:
            largest = float(row["relative"])
            detail = {
                "period_start": pd.Timestamp(row["period_start"]).date().isoformat(),
                "period_end": pd.Timestamp(row["period_end"]).date().isoformat(),
                "earlier_version": str(row["prev_version"]),
                "earlier_value": float(row["prev_value"]),
                "later_version": str(row["version"]),
                "later_value": float(row["value"]),
            }
        out[series] = {
            "revised_reference_periods": revised_n,
            "reference_periods": total_n,
            "revised_share": (revised_n / total_n) if total_n else None,
            "largest_relative_revision": largest if revised_n else 0.0,
            "largest_relative_revision_detail": detail,
            "zero_base_revision": series in zero_base,
            "definition": (
                "revised_share = revised reference periods / finite reference periods. "
                "largest_relative_revision is the maximum consecutive |v - v_prev| / |v_prev| "
                "across versions of one reference period, skipping a zero earlier value. "
                "zero_base_revision marks a 0 to non-zero correction, which has no finite relative size."
            ),
        }
    return out


def _write_revision_metadata(disclosure: dict[str, dict[str, object]]) -> None:
    payload = json.loads(METADATA.read_text(encoding="utf-8"))
    series = payload.setdefault("series", {})
    for name, stats in disclosure.items():
        entry = series.setdefault(name, {})
        entry["revision_disclosure"] = stats
    payload["stop4_resolution"] = {
        "date": "2026-10-01",
        "green_series_unchanged": list(MARKET_GREEN),
        "note": (
            "GREEN remains the Blueprint A-5 / Part C market-quoted class. "
            "The 7.5 counts are a disclosure, not an exclusion criterion. "
            "No class rule was changed."
        ),
    }
    METADATA.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _write_vintage_metadata(events_sha: str) -> None:
    reason = (
        "The events file only holds vintages with data from 1990-01 onward. "
        "1949-03-24 is the ALFRED-source first vintage from earliest_vintages.csv "
        "and is informational. The operative first vintage is the events-derived date. "
        "Vintage class stays CLEAN. No as-of date in these tasks precedes 1990-02-21."
    )
    if METADATA.is_file():
        payload = json.loads(METADATA.read_text(encoding="utf-8"))
    else:
        payload = {
            "schema": "abacus-series-config-metadata-v1",
            "status": "partial",
            "partial_reason": "STOP-3 resolution only. The rest of the metadata schema is assembled in Part A.",
        }
    payload["events_sha256_lf"] = events_sha
    series = payload.setdefault("series", {})
    for name in ("CPIAUCNS", "CPIUFDNS"):
        entry = series.setdefault(name, {})
        entry["first_vintage"] = "1990-02-21"
        entry["first_vintage_basis"] = "events min known_at minus 1 day"
        entry["vintage_class"] = "CLEAN"
        entry["alfred_source_first_vintage"] = {
            "date": "1949-03-24",
            "source": "verification/v1-alfred-vintages/earliest_vintages.csv",
            "label": "informational",
            "reason": reason,
        }
    METADATA.parent.mkdir(parents=True, exist_ok=True)
    METADATA.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def main() -> int:
    lines: list[str] = ["# One-off checks report (Section 7)", ""]
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    registry = json.loads(REGISTRY.read_text(encoding="utf-8"))
    contract = json.loads(CONTRACT.read_text(encoding="utf-8"))
    model_v1 = list(contract["selection"]["model_v1"])
    by_id = {row["id"]: row for row in registry["series"]}

    # 7.3 — owner 2026-10-01: integrity hash is LF-normalized bytes, not the CRLF working tree.
    raw_sha, sha, raw_bytes = _sha256_lf(EVENTS)
    lines.append("## 7.3 Data integrity")
    lines.append("")
    lines.append("events_sha256_lf: " + sha)
    lines.append("")
    lines.append(f"- events_sha256_working_tree: `{raw_sha}` ({raw_bytes} bytes)")
    lines.append(f"- events_sha256_lf: `{sha}`")
    lines.append(f"- manifest file_sha256: `{manifest['file_sha256']}`")
    lines.append(f"- manifest row_count: {manifest['row_count']}")
    lines.append(f"- manifest column_count: {manifest['column_count']}")
    lines.append("- integrity rule: SHA-256 of the file after CRLF is replaced with LF. Owner accepted this on 2026-10-01. The CSV was not edited.")
    lines.append("")
    if sha != manifest["file_sha256"]:
        lines.append("STOP-2: LF-normalized events SHA-256 does not match the manifest.")
        _write(lines)
        return 2

    events = pd.read_csv(
        EVENTS,
        usecols=list(EVENT_COLUMNS),
        dtype={
            "series": "string",
            "value": "float64",
            "version": "string",
            "source": "string",
            "units": "string",
            "adjustment": "string",
            "state": "string",
        },
        parse_dates=["period_start", "period_end"],
    )
    events["known_at"] = pd.to_datetime(events["known_at"], utc=True).dt.tz_localize(None)
    columns_ok = set(events.columns) == EVENT_COLUMNS
    rows_ok = len(events) == manifest["row_count"]
    series_ok = set(events["series"].unique()) == set(model_v1)
    state_counts = events["state"].value_counts(dropna=False).to_dict()
    lines.append(f"- columns match the 10-field schema: {columns_ok}")
    lines.append(f"- row count {len(events)} matches manifest: {rows_ok}")
    lines.append(f"- series set equals model_v1 ({len(model_v1)} ids): {series_ok}")
    lines.append(f"- state counts: `{state_counts}`")
    lines.append("")
    if not (columns_ok and rows_ok and series_ok):
        extra = sorted(set(events["series"].unique()) - set(model_v1))
        missing = sorted(set(model_v1) - set(events["series"].unique()))
        lines.append(f"STOP-2: extra series {extra}; missing series {missing}.")
        _write(lines)
        return 2
    if len(model_v1) != 33:
        lines.append(f"STOP-2: model_v1 length is {len(model_v1)}, expected 33.")
        _write(lines)
        return 2

    finite = events.loc[events["state"] == "finite"].copy()
    lines.append(f"- finite rows used for vintage and revision scans: {len(finite)}")
    lines.append("")

    # 7.4 — operative first vintage is min(known_at) minus 1 day.
    lines.append("## 7.4 First-vintage reconciliation")
    lines.append("")
    fv = events.groupby("series", observed=True)["known_at"].min() - pd.Timedelta(days=1)
    v1 = pd.read_csv(EARLIEST, dtype={"series_id": "string", "earliest_vintage": "string"})
    v1 = v1.set_index("series_id")["earliest_vintage"]
    obs_start = events.groupby("series", observed=True)["period_start"].min()
    mismatches: list[str] = []
    lines.append("| series | operative_first_vintage | earliest_vintages.csv | observation_start |")
    lines.append("|---|---|---|---|")
    for series in model_v1:
        derived = fv.loc[series].date().isoformat()
        recorded = str(v1.loc[series]) if series in v1.index else "MISSING"
        start = obs_start.loc[series].date().isoformat()
        accepted = ACCEPTED_VINTAGE_GAP.get(series)
        if accepted is not None and (derived, recorded) == accepted:
            flag = " informational ALFRED source"
        elif derived == recorded:
            flag = ""
        else:
            flag = " MISMATCH"
            mismatches.append(series)
        lines.append(f"| {series} | {derived} | {recorded} | {start}{flag} |")
    lines.append("")
    lines.append(
        "STOP-3 cleared for CPIAUCNS and CPIUFDNS. Operative first vintage is the "
        "events-derived date 1990-02-21. earliest_vintages.csv 1949-03-24 is the "
        "ALFRED-source first vintage, labelled informational, because the events file "
        "only holds vintages with data from 1990-01 onward. Vintage class stays CLEAN. "
        "No as-of date in these tasks precedes 1990-02-21."
    )
    early_rows = []
    for series in model_v1:
        if obs_start.loc[series] < pd.Timestamp("1990-01-01"):
            row = events.loc[
                (events["series"] == series) & (events["period_start"] == obs_start.loc[series])
            ].iloc[0]
            early_rows.append(
                f"{series} period_start {obs_start.loc[series].date().isoformat()} "
                f"period_end {pd.Timestamp(row.period_end).date().isoformat()}"
            )
    lines.append(
        "- observation_start on disk before 1990-01-01: "
        + ("none" if not early_rows else "; ".join(early_rows))
    )
    lines.append("")
    if mismatches or set(v1.index) != set(model_v1):
        lines.append(f"STOP-3: first-vintage disagreements: {mismatches or 'series-set mismatch'}.")
        _write(lines)
        return 3
    _write_vintage_metadata(sha)

    # 7.5
    lines.append("## 7.5 Market-price revision check")
    lines.append("")
    lines.append("Distinct `value`s are counted on `state == finite` rows, per (`series`, `period_start`, `period_end`).")
    lines.append("")
    lines.append(
        "STOP-4 cleared 2026-10-01. DCOILWTICO, GASREGW, DHHNGSP, FEDFUNDS and GS10 stay GREEN. "
        "The class is the Blueprint A-5 / Part C market-quoted class. The counts below are a disclosure, "
        "not an exclusion criterion. classify.py was not changed."
    )
    lines.append("")
    disclosure = _revision_disclosure(finite, model_v1)
    _write_revision_metadata(disclosure)
    lines.append(
        "| series | revised_reference_periods | reference_periods | revised_share | largest_relative_revision | zero_base | green_role |"
    )
    lines.append("|---|---:|---:|---:|---:|---|---|")
    for series in model_v1:
        stats = disclosure[series]
        if series in MARKET_GREEN:
            role = "GREEN market price"
        elif series in D006_GREEN:
            role = "GREEN D-006 (rebase allowed)"
        else:
            role = ""
        largest = stats["largest_relative_revision"]
        largest_text = "n/a" if largest is None else f"{largest:.6g}"
        share = stats["revised_share"]
        share_text = "n/a" if share is None else f"{share:.6f}"
        lines.append(
            f"| {series} | {stats['revised_reference_periods']} | {stats['reference_periods']} | "
            f"{share_text} | {largest_text} | {stats['zero_base_revision']} | {role} |"
        )
    lines.append("")

    # 7.6
    lines.append("## 7.6 Monthly-grid sanity")
    lines.append("")
    inverted = int((events["period_end"] < events["period_start"]).sum())
    dup = int(events.duplicated(["series", "period_start", "period_end", "version"]).sum())
    lines.append(f"- rows with period_end < period_start: {inverted}")
    lines.append(f"- duplicate (series, period_start, period_end, version) rows: {dup}")
    lines.append("")
    lines.append("| series | registry_cadence | inferred_cadence | agreement_share | known_at_before_period_end |")
    lines.append("|---|---|---|---:|---:|")
    cadence_bad: list[str] = []
    for series in model_v1:
        block = events.loc[events["series"] == series, ["period_start", "period_end", "known_at"]]
        intervals = block[["period_start", "period_end"]].drop_duplicates()
        inferred, share = _infer_cadence(intervals["period_start"], intervals["period_end"])
        declared = by_id[series]["native_cadence"]
        early_release = int((block["known_at"] < block["period_end"]).sum())
        if inferred != declared or share < 0.95:
            cadence_bad.append(f"{series}: inferred {inferred} ({share:.4f}) vs registry {declared}")
        lines.append(
            f"| {series} | {declared} | {inferred} | {share:.4f} | {early_release} |"
        )
    lines.append("")
    lines.append(
        "`known_at < period_end` rows are legal releases that precede the period end. "
        "They must be excluded by the completed-period filter in 9.2."
    )
    lines.append("")
    grid_failed = bool(inverted or dup or cadence_bad)
    if grid_failed:
        lines.append("7.6 failed.")
        for item in cadence_bad:
            lines.append(f"- {item}")
        lines.append("")

    nodes = [series for series in model_v1 if series not in ROUTE_A]
    if set(nodes) != set(L_S) or len(nodes) != 30:
        lines.append(f"STOP-A1: node set {nodes} does not match the Appendix A.1 L_s table.")
        _write(lines)
        return 7
    inv_lines, shortfalls = _invariant9(finite, fv)
    lines.extend(inv_lines)
    if shortfalls:
        lines.append("STOP-A3 shortfalls, grouped by series then origin:")
        lines.append("")
        for item in shortfalls:
            lines.append(f"- {item}")
        lines.append("")
    _write(lines)
    print(f"wrote {REPORT}")
    print(f"events_sha256_lf {sha}")
    print(f"rows {len(events)} series {events['series'].nunique()} finite {len(finite)}")
    print(f"invariant9_shortfalls {len(shortfalls)}")
    if grid_failed:
        return 6
    if shortfalls:
        return 8
    return 0


if __name__ == "__main__":
    sys.exit(main())
