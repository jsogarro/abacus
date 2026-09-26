#!/usr/bin/env python3
"""Task 1.1.4, verification V-1: earliest ALFRED vintage per candidate series.

THROWAWAY. Not part of the pipeline, not importable by it, not tracked by git
(``verification/`` has no ``!`` entry in the deny-all .gitignore). Stdlib only,
so it runs on the host without touching the pinned image's dependency set.

WHAT IT DOES
    One ALFRED call per series, raw response persisted to raw/<SERIES>.json
    before anything is parsed. A re-run reads the persisted file and does not
    call again, so the pool is fetched exactly once ever unless --refresh.

    From each response it takes the earliest vintage date, then reports, for
    every candidate study start from 1990 to 2005, the fraction of the pool
    whose earliest vintage is at or before that start. The blueprint rule is
    study_start = max(1990, earliest date with >= COVERAGE_TARGET coverage).

ENDPOINT CHOICE
    Default is fred/series/vintagedates, which returns exactly the list of
    real-time vintage dates for a series and nothing else. The task named
    get_series_all_releases; that is fredapi's wrapper over
    fred/series/observations with realtime_start=1776-07-04 and
    realtime_end=9999-12-31, which returns every vintage of every observation.
    For the daily series in this pool (DCOILWTICO back to 1986, DHHNGSP, and
    the weekly ones) that is a very large payload to answer a question whose
    whole content is one date. Pass --all-releases to do it the literal way
    instead; both persist their raw response and both take the same minimum.

THE POOL
    config/alfred_series.json holds 33 entries. Per
    research/exogenous_predictors_COMBINED_verified_2026-09-07.md and
    docs/data-pipeline.md, those are 1 target + 29 retained Part C entries +
    3 Route A decomposition inputs, the last of which that document states are
    "not additional Part C candidate nodes". The coverage denominator is
    therefore the 29, not 33. All 33 are fetched anyway, so no second call is
    ever needed whichever denominator turns out to be wanted.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
CONFIG = REPO / "config" / "alfred_series.json"
RAW = HERE / "raw"

FRED_BASE = "https://api.stlouisfed.org/fred/"
COVERAGE_TARGET = 0.80
STUDY_START_YEARS = range(1990, 2006)

#: Route A decomposition inputs. The evidence document is explicit that these
#: are not Part C candidate nodes, so they are fetched but not counted.
ROUTE_A = ("CPILFENS", "CPIUFDNS", "CPIENGNS")


def api_key() -> str:
    """FRED_API_KEY from the environment, or the first line of --key-file."""
    key = os.environ.get("FRED_API_KEY", "").strip()
    if key:
        return key
    for candidate in (HERE / "api_key.txt", Path.home() / ".fred_api_key"):
        if candidate.is_file():
            text = candidate.read_text().strip()
            if text:
                return text
    sys.exit(
        "No API key. Set FRED_API_KEY, or write the key to\n"
        f"  {HERE / 'api_key.txt'}\n"
        f"  {Path.home() / '.fred_api_key'}\n"
        "Either path is outside git's allowlist, so the key cannot be committed."
    )


def load_pool() -> tuple[list[str], str, list[str], list[str]]:
    """Return (all_ids, target_id, part_c_ids, route_a_ids) in config order."""
    config = json.loads(CONFIG.read_text())
    entries = config["series"]
    all_ids = [entry["id"] for entry in entries]
    targets = [entry["id"] for entry in entries if entry["role"] == "target_history"]
    if len(targets) != 1:
        sys.exit(f"expected exactly one target_history entry, found {targets}")
    route_a = [sid for sid in all_ids if sid in ROUTE_A]
    part_c = [sid for sid in all_ids if sid != targets[0] and sid not in ROUTE_A]
    return all_ids, targets[0], part_c, route_a


def fetch(series_id: str, key: str, *, all_releases: bool, refresh: bool) -> dict:
    """One call, raw response persisted before parsing. Cached unless --refresh."""
    RAW.mkdir(parents=True, exist_ok=True)
    suffix = "all_releases" if all_releases else "vintagedates"
    path = RAW / f"{series_id}.{suffix}.json"
    if path.is_file() and not refresh:
        print(f"  {series_id:<22} cached ({path.stat().st_size:,} bytes)")
        return json.loads(path.read_text())

    if all_releases:
        endpoint = "series/observations"
        params = {
            "series_id": series_id,
            "api_key": key,
            "file_type": "json",
            "realtime_start": "1776-07-04",
            "realtime_end": "9999-12-31",
        }
    else:
        endpoint = "series/vintagedates"
        params = {
            "series_id": series_id,
            "api_key": key,
            "file_type": "json",
            "limit": "10000",
        }

    url = FRED_BASE + endpoint + "?" + urllib.parse.urlencode(params)
    last_error: Exception | None = None
    for attempt in range(4):
        try:
            with urllib.request.urlopen(url, timeout=120) as response:
                body = response.read()
            break
        except urllib.error.HTTPError as error:
            detail = error.read().decode("utf-8", "replace")[:300]
            # 429 is the documented rate limit; 5xx is transient. Anything else
            # (a bad key, an unknown series) is not worth retrying.
            if error.code not in (429, 500, 502, 503, 504):
                sys.exit(f"{series_id}: HTTP {error.code} {detail}")
            last_error = error
            time.sleep(5 * (attempt + 1))
        except urllib.error.URLError as error:
            last_error = error
            time.sleep(5 * (attempt + 1))
    else:
        sys.exit(f"{series_id}: giving up after retries: {last_error}")

    path.write_bytes(body)
    payload = json.loads(body)
    print(f"  {series_id:<22} fetched ({len(body):,} bytes) -> {path.name}")
    return payload


def earliest_vintage(payload: dict, *, all_releases: bool) -> str | None:
    """The earliest real-time date the response exposes, as YYYY-MM-DD."""
    if all_releases:
        dates = {
            row["realtime_start"]
            for row in payload.get("observations", [])
            if row.get("realtime_start")
        }
    else:
        dates = set(payload.get("vintage_dates", []))
    # ALFRED uses 1776-07-04 as "unknown / start of time"; it is a sentinel,
    # not a vintage, and counting it would make every series look complete.
    dates.discard("1776-07-04")
    return min(dates) if dates else None


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--all-releases", action="store_true",
                        help="use series/observations over the full realtime range")
    parser.add_argument("--refresh", action="store_true",
                        help="re-call even where a persisted response exists")
    args = parser.parse_args()

    key = api_key()
    all_ids, target, part_c, route_a = load_pool()
    print(f"{len(all_ids)} series in {CONFIG.relative_to(REPO)}: "
          f"1 target ({target}), {len(part_c)} Part C, {len(route_a)} Route A\n")

    results: dict[str, str | None] = {}
    for index, series_id in enumerate(all_ids, start=1):
        print(f"[{index:>2}/{len(all_ids)}]", end=" ")
        payload = fetch(series_id, key, all_releases=args.all_releases, refresh=args.refresh)
        results[series_id] = earliest_vintage(payload, all_releases=args.all_releases)
        time.sleep(0.6)   # FRED documents 120 requests/minute

    def group(series_id: str) -> str:
        if series_id == target:
            return "target"
        return "route_a" if series_id in route_a else "part_c"

    rows = sorted(
        ((sid, results[sid], group(sid)) for sid in all_ids),
        key=lambda row: (row[1] or "9999-99-99", row[0]),
    )

    csv_path = HERE / "earliest_vintages.csv"
    with csv_path.open("w") as handle:
        handle.write("series_id,group,earliest_vintage\n")
        for sid, vintage, grp in rows:
            handle.write(f"{sid},{grp},{vintage or ''}\n")

    # Coverage over the Part C pool only.
    pool = [results[sid] for sid in part_c]
    missing = sum(1 for vintage in pool if vintage is None)
    coverage: list[tuple[int, int, float]] = []
    for year in STUDY_START_YEARS:
        cutoff = f"{year}-01-01"
        covered = sum(1 for vintage in pool if vintage is not None and vintage <= cutoff)
        coverage.append((year, covered, covered / len(pool)))

    qualifying = [year for year, _, fraction in coverage if fraction >= COVERAGE_TARGET]
    study_start = max(1990, min(qualifying)) if qualifying else None

    lines: list[str] = []
    lines.append("# V-1: earliest ALFRED vintage per candidate series\n")
    lines.append(f"Generated {dt.datetime.now().isoformat(timespec='seconds')} · "
                 f"endpoint `{'series/observations (all releases)' if args.all_releases else 'series/vintagedates'}` · "
                 f"raw responses in `raw/`\n")
    lines.append(f"Pool for coverage: the {len(part_c)} Part C entries (M02-M30). "
                 f"`{target}` is the target and {', '.join(route_a)} are Route A "
                 f"decomposition inputs, fetched but not counted.\n")

    lines.append("\n## Earliest vintage by series\n")
    lines.append("| Series | Group | Earliest vintage |")
    lines.append("| --- | --- | --- |")
    for sid, vintage, grp in rows:
        lines.append(f"| `{sid}` | {grp} | {vintage or '**none**'} |")

    lines.append(f"\n## Part C coverage by candidate study start (n = {len(part_c)})\n")
    lines.append("| Study start | Series covered | Coverage | Meets 80% |")
    lines.append("| --- | --- | --- | --- |")
    for year, covered, fraction in coverage:
        mark = "yes" if fraction >= COVERAGE_TARGET else "no"
        lines.append(f"| {year}-01-01 | {covered}/{len(part_c)} | {fraction:6.1%} | {mark} |")

    lines.append("\n## Result\n")
    if study_start is None:
        lines.append(f"**No candidate study start from {STUDY_START_YEARS.start} to "
                     f"{STUDY_START_YEARS.stop - 1} reaches {COVERAGE_TARGET:.0%} coverage.**")
    else:
        earliest_qualifying = min(qualifying)
        lines.append(f"Earliest year reaching {COVERAGE_TARGET:.0%} coverage: "
                     f"**{earliest_qualifying}**.")
        lines.append(f"Blueprint rule `max(1990, ...)` gives "
                     f"**study_start = {study_start}-01-01**.")
    if missing:
        lines.append(f"\n{missing} Part C series returned no vintage date at all; "
                     "they are counted as not covered at every start.")

    report = "\n".join(lines) + "\n"
    (HERE / "report.md").write_text(report)
    print("\n" + report)
    print(f"wrote {csv_path.relative_to(REPO)} and {(HERE / 'report.md').relative_to(REPO)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
