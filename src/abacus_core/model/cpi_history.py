"""Read the pinned, contemporaneously released CPI input lookback.

The thirteen pre-sample levels supplement model inputs only. They never extend
the forecast grid or replace any event in the published 1990–2025 sample.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import cast

import pandas as pd

from abacus_core.temporal import EVENT_COLUMNS, validate_events

LOOKBACK_SHA256 = "df9f4139af1299149b2e5644603241dd5be21946d092ffef223eb668c312e2b0"


def load_cpi_lookback(path: Path) -> pd.DataFrame:
    """Verify the immutable receipt bundle and read its normalized finite events.

    Publication dates retain ALFRED's realtime_start plus one day convention.
    Callers must select known_at <= origin and apply the registered lag before
    constructing any feature; this function returns all thirteen source events.
    """
    if path.is_symlink() or not path.is_file() or path.stat().st_size > 65536:
        raise ValueError("Invalid CPI lookback artifact")
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != LOOKBACK_SHA256:
        raise ValueError("CPI lookback receipt bundle digest mismatch")
    document = json.loads(raw)
    if document["schema"] != "abacus-cpi-lookback-v1":
        raise ValueError("Unsupported CPI lookback schema")
    frame = pd.DataFrame(document["events"])
    for column in ("period_start", "period_end", "known_at"):
        frame[column] = pd.to_datetime(frame[column])
    return validate_events(frame)


def verify_cpi_lookback_source(path: Path) -> None:
    """Offline receipt/normalizer verification, used by the isolated data gate.

    The provider module is imported only here; notebook readers never enter an
    acquisition seam or import a provider client.
    """
    from abacus_core.alfred import normalize_alfred_observations, validate_alfred_page
    from abacus_core.types import JSONValue

    events = load_cpi_lookback(path)
    document = json.loads(path.read_bytes())
    receipts = document["receipts"]
    if len(receipts) != 2:
        raise ValueError("Expected metadata and one complete observations page")
    payloads = []
    for receipt in receipts:
        body = receipt["entity_utf8"].encode("utf-8")
        if (hashlib.sha256(body).hexdigest() != receipt["entity_sha256"]
                or receipt["status_code"] != 200 or receipt["body_kind"] != "http_entity_bytes"):
            raise ValueError("Invalid CPI HTTP entity evidence")
        payloads.append(json.loads(body))
    metadata = payloads[0]["seriess"][0]
    if (metadata["id"], metadata["frequency"], metadata["seasonal_adjustment"]) != (
            "CPIAUCNS", "Monthly", "Not Seasonally Adjusted"):
        raise ValueError("Unexpected CPI metadata")
    expected = {"series_id": "CPIAUCNS", "file_type": "json"}
    if receipts[0]["endpoint"] != "series" or receipts[0]["params"] != expected:
        raise ValueError("Unexpected CPI metadata request")
    request = {**expected, "observation_start": "1988-12-01", "observation_end": "1989-12-31",
               "realtime_start": "1776-07-04", "realtime_end": "9999-12-31", "output_type": 1,
               "limit": 100000, "offset": 0, "sort_order": "asc"}
    if receipts[1]["endpoint"] != "series/observations" or receipts[1]["params"] != request:
        raise ValueError("Unexpected CPI observation request")
    count, rows = validate_alfred_page(cast(dict[str, JSONValue], payloads[1]), offset=0, page_limit=100000)
    if count != 13 or len(rows) != 13:
        raise ValueError("Incomplete CPI lookback archive")
    normalized = normalize_alfred_observations(
        "CPIAUCNS", rows, native_cadence="M", provider_frequency="Monthly", period_policy="calendar_month")
    pd.testing.assert_frame_equal(events[list(EVENT_COLUMNS)], normalized[list(EVENT_COLUMNS)], check_dtype=False)
    months = pd.period_range("1988-12", "1989-12", freq="M")
    if (not events["period_end"].dt.to_period("M").equals(pd.Series(months))
            or not (events["known_at"] <= pd.Timestamp("1990-01-31")).all()):
        raise ValueError("CPI lookback bounds or release dates differ")
