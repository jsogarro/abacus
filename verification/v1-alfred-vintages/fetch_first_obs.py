#!/usr/bin/env python3
"""V-1 second column: first observation date per series.

Companion to fetch_vintages.py, same throwaway status and same persistence
pattern: one call per series, raw response written to raw/ before parsing, a
re-run reads the persisted file instead of calling again.

series/observations with limit=1 and sort_order=asc returns the single oldest
observation of the series as currently published, so its ``date`` is the start
of the observation history. No realtime parameters are sent, so this is the
latest vintage's view — deliberately, because the question is how far back the
series observes, not when ALFRED began archiving it.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from fetch_vintages import FRED_BASE, RAW, api_key, load_pool  # noqa: E402


def fetch_first_obs(series_id: str, key: str, *, refresh: bool) -> dict:
    RAW.mkdir(parents=True, exist_ok=True)
    path = RAW / f"{series_id}.firstobs.json"
    if path.is_file() and not refresh:
        print(f"  {series_id:<22} cached ({path.stat().st_size:,} bytes)")
        return json.loads(path.read_text())

    params = {
        "series_id": series_id,
        "api_key": key,
        "file_type": "json",
        "limit": "1",
        "sort_order": "asc",
    }
    url = FRED_BASE + "series/observations?" + urllib.parse.urlencode(params)
    last_error: Exception | None = None
    for attempt in range(4):
        try:
            with urllib.request.urlopen(url, timeout=120) as response:
                body = response.read()
            break
        except urllib.error.HTTPError as error:
            detail = error.read().decode("utf-8", "replace")[:300]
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
    print(f"  {series_id:<22} fetched ({len(body):,} bytes) -> {path.name}")
    return json.loads(body)


def first_observation_date(payload: dict) -> str | None:
    observations = payload.get("observations", [])
    return observations[0]["date"] if observations else None


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--refresh", action="store_true")
    args = parser.parse_args()

    key = api_key()
    all_ids, target, part_c, route_a = load_pool()
    print(f"{len(all_ids)} series\n")

    results: dict[str, str | None] = {}
    for index, series_id in enumerate(all_ids, start=1):
        print(f"[{index:>2}/{len(all_ids)}]", end=" ")
        results[series_id] = first_observation_date(
            fetch_first_obs(series_id, key, refresh=args.refresh)
        )
        time.sleep(0.6)

    out = HERE / "first_observations.csv"
    with out.open("w") as handle:
        handle.write("series_id,first_observation\n")
        for series_id in all_ids:
            handle.write(f"{series_id},{results[series_id] or ''}\n")
    print(f"\nwrote {out}")
    missing = [s for s, v in results.items() if v is None]
    if missing:
        print(f"no observation returned for: {missing}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
