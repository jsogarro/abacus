"""Offline ALFRED client, exact-byte receipts and canonical-boundary regressions.

Self-contained provider fixtures; no saved implementation or private artifacts.
All acquisition uses a fake key, transport and aware UTC clock.
"""
from __future__ import annotations

import copy
from contextlib import redirect_stderr, redirect_stdout
from dataclasses import FrozenInstanceError
from datetime import datetime, timedelta, timezone
import importlib
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import traceback
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import pandas as pd

from abacus_core import alfred, series, temporal
from abacus_core.alfred_types import AcquisitionResult, RequestScope, ResponseReceipt
from abacus_core.transport import RequestsTransport, ResponseData, TransportError
from abacus_core.types import FetchOptions

ROOT = Path(__file__).resolve().parents[2]
LEGACY_ROOT = ROOT / "resources/history/dm1-v1"
KEY = "INJECTED-S2-ALFRED-KEY-ONLY"
NOW = datetime(2026, 9, 12, 17, 30, 45, 123456, timezone.utc)


def observation(day="2020-01-01", start="2020-02-10", value="100", end="9999-12-31"):
    return {"date": day, "realtime_start": start, "realtime_end": end, "value": value}


def body(payload):
    # Preserve formatting and non-ASCII bytes, which cannot survive a JSON
    # serialization round trip byte-identically.
    return (" \n" + json.dumps(payload, ensure_ascii=False, indent=2) + "\n").encode("utf-8")


def page(rows=None, **fields):
    rows = [observation()] if rows is None else rows
    return {"count": len(rows), "offset": 0, "observations": rows, **fields}


def cpi_aucs_l_response_rows(payload):
    """Consume the provider's full JSON page shape without logging its body."""
    count, rows = alfred.validate_alfred_page(
        payload, offset=payload.get("offset", 0),
        page_limit=payload.get("limit", alfred.FRED_PAGE_LIMIT),
        expected_count=payload.get("count"),
    )
    if count != len(rows):
        raise AssertionError("The fixture represents a complete CPIAUCSL response page")
    return rows


def metadata(sid="CPIAUCSL", frequency="Monthly", short="M", **fields):
    return {"seriess": [{"id": sid, "frequency": frequency, "frequency_short": short,
                         "title": "Fixture café", **fields}]}


class ByteTransport:
    def __init__(self, responses):
        self.queue = list(responses)
        self.calls = []

    def get(self, url, *, params, timeout):
        self.calls.append((url, dict(params), timeout))
        item = self.queue.pop(0)
        if isinstance(item, BaseException):
            raise item
        if isinstance(item, dict):
            return ResponseData(200, body(item))
        if isinstance(item, bytes):
            return ResponseData(200, item)
        return item


class JSONResponse:
    def __init__(self, payload, status=200):
        self.payload = payload
        self.status_code = status

    def json(self):
        return self.payload

    def raise_for_status(self):
        return None


class AlfredClientTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.registry, cls.contract = series.load_series_config(LEGACY_ROOT)
        cls.declarations = {row["id"]: row for row in cls.registry["series"]}

    def setUp(self):
        self.network = patch("socket.socket.connect", side_effect=AssertionError("forbidden network"))
        self.network_mock = self.network.start()
        self.addCleanup(self.network.stop)
        self.addCleanup(lambda: self.assertEqual(self.network_mock.call_count, 0))
        self.environment_provider = alfred._read_fred_key
        self.keys = patch.object(alfred, "_read_fred_key", side_effect=AssertionError("real key access"))
        self.key_guard = self.keys.start()
        self.addCleanup(self.keys.stop)
        self.addCleanup(lambda: self.assertEqual(self.key_guard.call_count, 0))

    def client(self, responses, *, key_provider=None, clock=None, **kwargs):
        transport = ByteTransport(responses)
        key = key_provider if key_provider is not None else Mock(return_value=KEY)
        clock = clock if clock is not None else Mock(return_value=NOW)
        return alfred.AlfredClient(transport, key, clock, **kwargs), transport, key, clock

    def acquire(self, responses, **kwargs):
        client, transport, key, clock = self.client(responses)
        result = client.acquire(["CPIAUCSL"], "2020-01-01", "2020-12-31", **kwargs)
        return result, transport, key, clock

    def normalize(self, rows, **kwargs):
        return alfred.normalize_alfred_observations(
            "CPIAUCSL", rows, **({"native_cadence": "M", "provider_frequency": "Monthly",
                                 "period_policy": "calendar_month"} | kwargs))

    def assert_safe_error(self, action, canary=KEY, error_type=RuntimeError):
        output = io.StringIO()
        with redirect_stdout(output), redirect_stderr(output):
            try:
                action()
            except error_type as error:
                details = (str(error), error.args, vars(error), error.__cause__, error.__context__)
                self.assertNotIn(canary, repr(details) + traceback.format_exc())
                self.assertIsNone(error.__context__)
                if hasattr(error, "errors"):
                    self.assertNotIn(canary, repr(error.errors()))
            else:
                self.fail("Expected visible sanitized failure")
        self.assertEqual(output.getvalue(), "")

    def test_constructor_and_empty_ids_do_not_touch_dependencies(self):
        client, http, key, clock = self.client([])
        self.assertEqual(http.calls, [])
        key.assert_not_called()
        clock.assert_not_called()
        result = client.acquire([], "2020-01-01", "2020-12-31")
        self.assertTrue(result.events.empty)
        self.assertEqual(result.receipts, ())
        self.assertEqual(result.raw_observations, ())
        self.assertEqual(result.events.attrs["alfred_acquisition"], {})
        key.assert_not_called()
        clock.assert_not_called()
        with self.assertRaisesRegex(ValueError, "either"):
            alfred.AlfredClient(http, key, clock, legacy_transport=lambda *_: JSONResponse({}))

    def test_actual_entity_bytes_and_retrieval_are_separate_from_declared_dates(self):
        meta = body(metadata())
        raw = body(page([observation(end="2020-05-09"), observation(start="2020-05-10", value="120")]))
        result, http, key, clock = self.acquire([meta, raw])
        self.assertEqual([receipt.entity_bytes for receipt in result.receipts], [meta, raw])
        self.assertEqual([receipt.body_kind for receipt in result.receipts], ["http_entity_bytes"] * 2)
        self.assertTrue(all(receipt.status_code == 200 for receipt in result.receipts))
        self.assertEqual([receipt.retrieved_at_utc for receipt in result.receipts], [NOW, NOW])
        self.assertEqual(result.events.known_at.tolist(), [pd.Timestamp("2020-02-11"), pd.Timestamp("2020-05-11")])
        self.assertIsNone(result.events.known_at.dt.tz)
        self.assertEqual(result.events.raw_realtime_end.tolist(), ["2020-05-09", "9999-12-31"])
        self.assertEqual(result.date_provenance.precision, "day")
        self.assertIsNone(result.date_provenance.verified_source_release_timestamp)
        self.assertIn("not certified", result.date_provenance.scoring_truth_policy)
        self.assertEqual(result.date_provenance.to_dict(), result.events.attrs["date_provenance"])
        self.assertEqual(result.provenance, result.events.attrs["alfred_provenance"])
        self.assertIn("same-count distinct-row", result.provenance["pagination_limitation"])
        self.assertEqual(temporal.events_asof(result.events, "2020-04-01").value.tolist(), [100.])
        self.assertEqual(temporal.first_disclosed(result.events).value.tolist(), [100.])
        self.assertIs(alfred.validate_events, temporal.validate_events)
        self.assertIs(alfred.events_asof, temporal.events_asof)
        self.assertIs(alfred.first_disclosed, temporal.first_disclosed)
        key.assert_called_once_with()
        self.assertEqual(clock.call_count, 2)
        self.assertTrue(all(call[2] == 30 for call in http.calls))
        self.assertNotIn(KEY, repr(result) + repr(result.receipts) + json.dumps(result.events.attrs))

    def test_individual_receipts_capture_each_successful_page_clock(self):
        ticks = [NOW + timedelta(seconds=i) for i in range(3)]
        clock = Mock(side_effect=ticks)
        client, http, _, _ = self.client([
            metadata(), page([observation()], count="2", offset="0", limit=1),
            page([observation("2020-02-01", "2020-03-10")], count="2", offset="1", limit=1),
        ], clock=clock)
        result = client.acquire(["CPIAUCSL"], "2020-01-01", "2020-12-31", options=FetchOptions(7, 1, 1))
        self.assertEqual([r.retrieved_at_utc for r in result.receipts], ticks)
        self.assertEqual([r.scope.params["offset"] for r in result.receipts[1:]], [0, 1])
        self.assertTrue(all(call[2] == 7 for call in http.calls))
        scope = result.receipts[-1].scope.to_dict()
        self.assertEqual(scope["params"]["output_type"], 1)
        self.assertEqual(scope["params"]["realtime_start"], "1776-07-04")
        self.assertEqual(scope["params"]["realtime_end"], "9999-12-31")
        self.assertNotIn("api_key", scope["params"])

    def test_mutating_every_public_container_cannot_mutate_acquisition_snapshot(self):
        rows = [observation(value=".", end="2020-03-09"), observation(start="2020-03-10")]
        result, _, _, _ = self.acquire([metadata(), page(rows)])
        original = result.events
        changed = result.events
        changed.loc[0, "value"] = -999
        changed.attrs["raw_observations"][0]["value"] = "different"
        changed.attrs["alfred_acquisition"]["CPIAUCSL"]["metadata"]["response"]["seriess"].clear()
        result.raw_observations[0]["date"] = "changed"
        result.raw_missing_observations[0]["value"] = 10
        result.provenance["provider"] = "changed"
        receipt = result.receipts[0]
        receipt.payload["seriess"][0]["title"] = "changed"
        receipt.scope.params["series_id"] = "changed"
        receipt.scope.to_dict()["params"].clear()
        receipt.legacy_evidence()["response"].clear()
        pd.testing.assert_frame_equal(result.events, original)
        self.assertEqual(result.events.attrs, original.attrs)
        self.assertEqual(result.raw_missing_observations[0]["value"], ".")
        self.assertEqual(receipt.payload["seriess"][0]["title"], "Fixture café")
        self.assertEqual(receipt.scope.params["series_id"], "CPIAUCSL")
        with self.assertRaises(FrozenInstanceError):
            receipt.entity_bytes = b"changed"
        with self.assertRaises(FrozenInstanceError):
            result.acquisitions = ()

    def test_constructor_copies_input_frames_attrs_rows_scopes_and_payloads(self):
        frame = self.normalize([observation()])
        raw = frame.attrs["raw_observations"]
        scope_params = {"series_id": "CPIAUCSL", "nested": [1]}
        scope = RequestScope("series", scope_params)
        payload = metadata()
        receipt = ResponseReceipt(scope, NOW, 200, "unavailable_legacy_json", None, payload)
        result = AcquisitionResult(frame, raw, [], (), {"provider": "ALFRED"})
        scope_params["nested"].append(2)
        payload["seriess"].clear()
        raw[0]["value"] = "changed"
        frame.loc[0, "value"] = 7
        self.assertEqual(scope.params["nested"], [1])
        self.assertEqual(len(receipt.payload["seriess"]), 1)
        self.assertEqual(result.events.value.tolist(), [100.])
        self.assertEqual(result.raw_observations[0]["value"], "100")
        for kind, raw in (("http_entity_bytes", None), ("unavailable_legacy_json", b"{}")):
            with self.assertRaisesRegex(ValueError, "byte availability"):
                ResponseReceipt(scope, NOW, 200, kind, raw, {})

    def test_legacy_json_only_is_unavailable_not_reencoded_original_bytes(self):
        responses = [metadata(), page()]
        source = copy.deepcopy(responses)
        def legacy(url, params, timeout):
            self.assertEqual(params["api_key"], KEY)
            return JSONResponse(responses.pop(0))
        client = alfred.AlfredClient(key_provider=lambda: KEY, clock=lambda: NOW, legacy_transport=legacy)
        result = client.acquire(["CPIAUCSL"], "2020-01-01", "2020-12-31")
        self.assertTrue(all(r.body_kind == "unavailable_legacy_json" and r.entity_bytes is None for r in result.receipts))
        self.assertEqual([r.payload for r in result.receipts], source)
        evidence = result.events.attrs["alfred_acquisition"]["CPIAUCSL"]
        self.assertEqual(set(evidence), {"metadata", "observation_pages"})
        self.assertEqual(set(evidence["metadata"]), {"retrieved_at_utc", "request_scope", "response"})
        json.dumps(result.events.attrs, allow_nan=False)

    def test_sensitive_bytes_are_withheld_and_all_json_sidecars_are_redacted(self):
        dangerous = metadata()
        dangerous["extra"] = {"keep": [True, None, 3, 2.5], "api_key": KEY,
                              "Authorization": "Bearer " + KEY, "url": "https://u:p@invalid/a",
                              "escaped": KEY, "token": "unrelated-secret", KEY: "hidden field"}
        encoded = body(dangerous).replace(KEY.encode(), b"\\u0049" + KEY[1:].encode())
        result, _, _, _ = self.acquire([encoded, body(page())])
        self.assertEqual(result.receipts[0].body_kind, "withheld_sensitive_entity")
        self.assertIsNone(result.receipts[0].entity_bytes)
        self.assertEqual(result.receipts[0].payload["extra"],
                         {"keep": [True, None, 3, 2.5], "url": "[redacted]", "escaped": "[redacted]"})
        self.assertEqual(result.receipts[1].body_kind, "http_entity_bytes")
        durable = repr(result) + repr(result.receipts) + repr(result.acquisitions)
        durable += json.dumps(result.events.attrs) + repr(result.raw_observations)
        durable += repr([r.payload for r in result.receipts]) + repr([r.scope.to_dict() for r in result.receipts])
        self.assertNotIn(KEY, durable)
        self.assertNotIn("unrelated-secret", durable)
        self.assertNotIn("https://u:p@", durable)

    def test_raw_http_mode_rejects_duplicate_nonfinite_invalid_utf8_and_wrong_roots(self):
        invalid = [b'{"count":1,"count":2}', b'{"x":{"a":1,"a":2}}',
                   b'{"x":NaN}', b'{"x":Infinity}', b'{"x":1e999}', b'\xff',
                   '{"x":1}'.encode("utf-16"), b'[]', b'null', b'"text"',
                   b'{"bad":' + KEY.encode() + b'}']
        for raw in invalid:
            with self.subTest(raw=raw[:20]):
                client, http, _, clock = self.client([raw])
                self.assert_safe_error(lambda: client.acquire(["CPIAUCSL"], "2020-01-01", "2020-12-31"))
                self.assertEqual(len(http.calls), 1)
                clock.assert_not_called()

    def test_raw_mode_pagination_completeness_offset_count_size_duplicates(self):
        first = observation()
        cases = [
            [page([first], count=2), page([], count=2, offset=1)],
            [page([first], count=2), page([observation("2020-02-01", "2020-03-10")], count=3, offset=1)],
            [page([first], offset=1)], [page([first], count=0)],
            [page([first], count=2), page([first], count=2, offset=1)],
            [page([first], count=2), page([dict(first, value="101")], count=2, offset=1)],
            [page([first], limit=0)], [page([first], limit=100001)],
            [page([first, observation("2020-02-01", "2020-03-10")], limit=1)],
            [{"observations": [first]}], [page([first], count=True)],
            [page([first], offset="01")], [page([first], limit=None)],
            [page([first], count="9" * 5000)], [{"count": 1, "observations": ["bad"]}],
        ]
        for pages in cases:
            with self.subTest(pages=repr(pages)[:100]), self.assertRaises(ValueError):
                self.acquire([metadata(), *pages])

    def test_new_http_retry_classification_counts_and_no_failure_receipts(self):
        for status in (408, 429, 500, 502, 503, 504):
            with self.subTest(status=status):
                result, http, _, clock = self.acquire([
                    ResponseData(status, KEY.encode()), metadata(), page()])
                self.assertEqual(len(http.calls), 3)
                self.assertEqual(len(result.receipts), 2)
                self.assertEqual(clock.call_count, 2)
        for problem, count in ((TransportError(retryable=True), 3),
                               (TransportError(retryable=False), 1),
                               (ResponseData(403, KEY.encode()), 1),
                               (ResponseData(503, KEY.encode()), 3),
                               (RuntimeError(KEY), 1), (ValueError(KEY), 1), (OSError(KEY), 1)):
            with self.subTest(problem=type(problem).__name__):
                client, http, _, clock = self.client([problem] * 3)
                self.assert_safe_error(lambda: client.acquire(["CPIAUCSL"], "2020-01-01", "2020-12-31"))
                self.assertEqual(len(http.calls), count)
                clock.assert_not_called()

    def test_http_response_properties_fail_safely(self):
        class Broken:
            @property
            def status_code(self):
                raise OSError(KEY)
        class BrokenBody:
            status_code = 200
            @property
            def content(self):
                raise RuntimeError(KEY)
        for response in (Broken(), BrokenBody(), SimpleNamespace(status_code=200, content=KEY),
                         SimpleNamespace(status_code=True, content=b"{}"),
                         SimpleNamespace(status_code=600, content=b"{}"),
                         SimpleNamespace(content=b"{}")):
            client, _, _, _ = self.client([response])
            self.assert_safe_error(lambda: client.acquire(["CPIAUCSL"], "2020-01-01", "2020-12-31"))

    def test_key_provider_failures_have_no_secret_context_or_http_calls(self):
        for provider in (Mock(side_effect=ValueError(KEY)), Mock(side_effect=RuntimeError(KEY)),
                         lambda: None, lambda: "", lambda: 42):
            client, http, _, clock = self.client([], key_provider=provider)
            self.assert_safe_error(lambda: client.acquire(["CPIAUCSL"], "2020-01-01", "2020-12-31"))
            self.assertEqual(http.calls, [])
            clock.assert_not_called()

    def test_clock_must_be_actual_aware_utc_and_failures_are_sanitized(self):
        for clock in (Mock(side_effect=ValueError(KEY)), lambda: NOW.replace(tzinfo=None),
                      lambda: NOW.astimezone(timezone(timedelta(hours=2))), lambda: KEY, lambda: None):
            client, http, _, _ = self.client([metadata()], clock=clock)
            self.assert_safe_error(lambda: client.acquire(["CPIAUCSL"], "2020-01-01", "2020-12-31"))
            self.assertEqual(len(http.calls), 1)

    def test_invalid_scope_declarations_and_snapshot_fail_before_dependencies(self):
        client, http, key, clock = self.client([])
        calls = [lambda: client.acquire(["CPIAUCSL"], "2020-01-01", "2020-12-31", as_of="2020-05-01"),
                 lambda: client.acquire("CPIAUCSL", "2020-01-01", "2020-12-31"),
                 lambda: client.acquire([True], "2020-01-01", "2020-12-31"),
                 lambda: client.acquire(["CPIAUCSL"] * 2, "2020-01-01", "2020-12-31"),
                 lambda: client.acquire([], "2020-02-01", "2020-01-01"),
                 lambda: client.acquire([], "2020-02-30", "2020-12-31")]
        for declaration in ([], True, "CPIAUCSL", [True], [{"id": "CPIAUCSL"}],
                            [self.declarations["CPIAUCSL"]] * 2):
            calls.append(lambda declaration=declaration: client.acquire(
                ["CPIAUCSL"], "2020-01-01", "2020-12-31", declarations=declaration))
        for action in calls:
            with self.assertRaises(ValueError):
                action()
        self.assertEqual(http.calls, [])
        key.assert_not_called()
        clock.assert_not_called()

    def test_missing_before_first_and_invalid_archive_timelines(self):
        rows = [observation(value=None, end="2020-03-09"), observation(start="2020-03-10", end="2020-05-09"),
                observation(start="2020-05-10", value="120")]
        result, _, _, _ = self.acquire([metadata(), page(rows)])
        self.assertEqual(len(result.raw_observations), 3)
        self.assertEqual(result.raw_missing_observations[0]["value"], None)
        self.assertTrue(temporal.events_asof(result.events, "2020-03-10").empty)
        before_first = temporal.events_asof_state(result.events, "2020-03-10")
        self.assertEqual(before_first[["version", "state"]].to_dict("records"), [
            {"version": "2020-02-10", "state": "missing"}])
        self.assertEqual(temporal.first_disclosed(result.events).value.tolist(), [100.])
        for rows in ([], [observation(value=".")], [observation(end="2020-03-09")],
                     [observation(end="2020-03-09"), observation(start="2020-03-09", value=".")],
                     [observation(end="2020-03-09"), observation(start="2020-03-11", value=".")],
                     [observation(end="2020-03-09"),
                      observation(start="2020-03-10", end="2020-04-09", value=".")],
                     [observation(end="2020-03-09"),
                      observation(start="2020-03-10", end="2020-04-09", value="."),
                      observation(start="2020-03-10", end="2020-04-09", value=None)]):
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                self.acquire([metadata(), page(rows)])

    def test_withdrawal_tombstone_preserves_archive_and_asof_consumers(self):
        rows = [
            observation(end="2020-03-09", value="100"),
            observation(start="2020-03-10", end="2020-05-09", value="101"),
            observation(start="2020-05-10", end="2020-06-09", value="."),
            observation(start="2020-06-10", value="102"),
        ]
        result, _, _, _ = self.acquire([metadata(), page(rows)])
        expected_raw_missing = [{"series": "CPIAUCSL", "date": "2020-01-01",
                                 "realtime_start": "2020-05-10", "realtime_end": "2020-06-09",
                                 "value": "."}]
        expected_tombstone = [{**expected_raw_missing[0], "period_start": "2020-01-01",
                               "period_end": "2020-01-31",
                               "known_at": "2020-05-11T00:00:00.000000Z",
                               "version": "2020-05-10", "state": "withdrawn"}]
        self.assertEqual(result.events.value.tolist(), [100., 101., 102.])
        self.assertEqual(result.events.attrs["raw_missing_observations"], expected_raw_missing)
        self.assertEqual(result.events.attrs["tombstone_observations"], expected_tombstone)
        self.assertEqual(result.raw_missing_observations, (expected_raw_missing[0],))
        self.assertEqual(result.tombstone_events, (expected_tombstone[0],))
        self.assertEqual(result.events.attrs["raw_observations"], [
            {"series": "CPIAUCSL", "date": row["date"],
             "realtime_start": row["realtime_start"], "realtime_end": row["realtime_end"],
             "value": row["value"]} for row in rows])

        origins = ("2020-05-10", "2020-05-11", "2020-06-10", "2020-06-11")
        expected_values = ([101.], [], [], [102.])
        for origin, expected in zip(origins, expected_values):
            with self.subTest(origin=origin):
                self.assertEqual(alfred.events_asof(result.events, origin).value.tolist(), expected)
                self.assertEqual(temporal.events_asof(result.events, origin).value.tolist(), expected)
        state = temporal.events_asof_state(result.events, "2020-05-11")
        self.assertTrue(pd.isna(state.value.iloc[0]))
        self.assertEqual(state[["version", "known_at", "state"]].to_dict("records"), [{
            "version": "2020-05-10", "known_at": pd.Timestamp("2020-05-11"),
            "state": "withdrawn"}])
        reposted = temporal.events_asof(result.events, "2020-06-11", include_tombstones=True)
        self.assertEqual(reposted[["value", "version", "state"]].to_dict("records"), [{
            "value": 102.0, "version": "2020-06-10", "state": "finite"}])
        self.assertEqual(temporal.first_disclosed(result.events).value.tolist(), [100.])

        history = temporal.history_asof(result.events, origins, ["2020-01-31"], "CPIAUCSL")
        self.assertEqual(history[0, 0], 101.)
        self.assertTrue(pd.isna(history[1, 0]))
        self.assertTrue(pd.isna(history[2, 0]))
        self.assertEqual(history[3, 0], 102.)

        features = temporal.causal_node_features(
            result.events, origins, ["CPIAUCSL"], {"CPIAUCSL": "positive_level"}, {"CPIAUCSL": "M"})
        self.assertEqual(features[:, 0, 0].tolist(), [101., 0., 0., 102.])

    def test_sidecar_selectors_bound_attrs_copy_to_callback_not_each_row(self):
        class CopyProbe:
            def __init__(self):
                self.calls = 0

            def __deepcopy__(self, memo):
                self.calls += 1
                return self

        events = self.normalize([
            observation(day=f"2020-{month:02d}-01", start=f"2021-{month:02d}-10",
                        value=str(100 + month))
            for month in range(1, 13)
        ])
        probe = CopyProbe()
        source_marker = {"provider": "fixture", "purpose": "selector-regression"}
        events.attrs["copy_probe"] = probe
        events.attrs["source_marker"] = source_marker
        payload = alfred.make_alfred_temporal_sidecar(
            [], {"CPIAUCSL": "calendar_month"}).payload

        with patch("pandas.core.generic.deepcopy", wraps=copy.deepcopy):
            history = alfred._select_alfred_state_history(events, payload)

        self.assertEqual(len(history), len(events))
        self.assertLess(probe.calls, len(events))
        # The selector now works on an attrs-free copy and copies no metadata
        # at all; the caller reattaches its own copy once on the result.
        self.assertEqual(probe.calls, 0)
        self.assertIs(events.attrs["copy_probe"], probe)

        attached = alfred.attach_alfred_temporal_sidecar(
            events, [], {"CPIAUCSL": "calendar_month"})
        selected = temporal.events_asof_state(attached, "2022-01-01")
        self.assertEqual(attached.attrs["source_marker"], source_marker)
        self.assertEqual(selected.attrs["source_marker"], source_marker)

    def test_terminal_withdrawal_is_an_open_tombstone(self):
        rows = [observation(end="2020-05-09", value="100"),
                observation(start="2020-05-10", value=None)]
        result, _, _, _ = self.acquire([metadata(), page(rows)])
        self.assertEqual(result.events.value.tolist(), [100.])
        self.assertEqual(result.raw_missing_observations[0]["realtime_end"], "9999-12-31")
        self.assertEqual(temporal.events_asof(result.events, "2020-05-10").value.tolist(), [100.])
        self.assertTrue(temporal.events_asof(result.events, "2020-05-11").empty)
        terminal = temporal.events_asof_state(result.events, "2020-05-11")
        self.assertEqual(terminal.state.tolist(), ["withdrawn"])
        self.assertTrue(pd.isna(terminal.value.iloc[0]))

    def test_no_partial_result_when_a_later_series_fails(self):
        client, http, _, _ = self.client([metadata(), page(), metadata("UNRATE"), page([])])
        with self.assertRaisesRegex(ValueError, "no usable"):
            client.acquire(["CPIAUCSL", "UNRATE"], "2020-01-01", "2020-12-31")
        self.assertEqual(len(http.calls), 4)

    def test_configured_full_client_loads_real_typed_registry_and_options(self):
        for purpose, expected in (("model_v1", ["CPIAUCSL", "UNRATE"]),
                                  ("cadence_probes", ["DCOILWTICO", "ICSA", "GDPC1"])):
            responses = []
            dates = {"D": "2020-01-15", "W": "2020-01-04", "Q": "2020-01-01", "M": "2020-01-01"}
            for sid in expected:
                declaration = self.declarations[sid]
                responses.extend([metadata(sid, declaration["provider_frequency"], declaration["native_cadence"],
                                            units=declaration["units"], seasonal_adjustment=declaration["seasonal_adjustment"]),
                                  page([observation(dates[declaration["native_cadence"]], "2020-04-30")])])
            client, http, key, _ = self.client(responses)
            result = client.acquire_from_config(LEGACY_ROOT, "2020-01-01", "2020-12-31", purpose,
                                                 options=FetchOptions(8, 0, 4))
            self.assertEqual(sorted(result.events.series.tolist()), sorted(expected))
            self.assertEqual([a.series_id for a in result.acquisitions], expected)
            self.assertEqual([call[1]["series_id"] for call in http.calls], [sid for sid in expected for _ in range(2)])
            self.assertTrue(all(call[2] == 8 for call in http.calls))
            self.assertEqual(result.events.attrs["period_policies"],
                             {sid: self.declarations[sid]["period_policy"] for sid in expected})
            key.assert_called_once_with()

    def test_supplied_configuration_evidence_has_no_resource_fallback(self):
        evidence = {name: (LEGACY_ROOT / path).read_text() for name, path in self.registry["evidence_documents"].items()}
        client, _, _, _ = self.client([metadata(), page(), metadata("UNRATE"), page()])
        with patch.object(Path, "read_text", side_effect=AssertionError("resource fallback")):
            result = client.acquire_configured(self.registry, self.contract, "2020-01-01", "2020-12-31",
                                                evidence_documents=evidence)
        self.assertEqual(result.events.series.tolist(), ["CPIAUCSL", "UNRATE"])
        invalid = copy.deepcopy(self.registry)
        invalid["series"][0]["id"] = True
        client, http, key, _ = self.client([])
        with self.assertRaises(series.SeriesConfigError):
            client.acquire_configured(invalid, self.contract, "2020-01-01", "2020-12-31",
                                       evidence_documents=evidence)
        self.assertEqual(http.calls, [])
        key.assert_not_called()

    def test_configured_metadata_contradiction_fails_before_observations(self):
        client, http, _, _ = self.client([metadata(units="wrong declared units")])
        with self.assertRaisesRegex(ValueError, "units contradict"):
            client.acquire_from_config(LEGACY_ROOT, "2020-01-01", "2020-12-31")
        self.assertEqual(len(http.calls), 1)

    def test_configured_parser_failure_detaches_secret_bearing_causes(self):
        registry = copy.deepcopy(self.registry)
        registry["series"][0]["metadata"] = {
            "status": "partial", "checked_on": KEY, "verified_fields": ["id"],
            "pending_fields": ["historical_publication_timing"],
        }
        evidence = {name: (LEGACY_ROOT / path).read_text() for name, path in self.registry["evidence_documents"].items()}
        client, http, key, _ = self.client([])
        self.assert_safe_error(lambda: client.acquire_configured(registry, self.contract,
            "2020-01-01", "2020-12-31", evidence_documents=evidence), error_type=series.SeriesConfigError)
        with tempfile.TemporaryDirectory(prefix="abacus-alfred-invalid-config-") as temporary:
            root = Path(temporary)
            (root / "config").mkdir()
            (root / "config/alfred_series.json").write_text("{" + KEY)
            for action in (lambda: client.acquire_from_config(root, "2020-01-01", "2020-12-31"),
                           lambda: alfred.build_macro_frame_from_config(root, "2020-01-01", "2020-12-31")):
                self.assert_safe_error(action, error_type=series.SeriesConfigError)
        with patch.object(series, "load_series_config", side_effect=ValueError(KEY)):
            self.assert_safe_error(lambda: client.acquire_from_config(LEGACY_ROOT, "2020-01-01", "2020-12-31"),
                                   error_type=series.SeriesConfigError)
        self.assertEqual(http.calls, [])
        key.assert_not_called()

    def test_optional_envelope_passes_bounds_and_cannot_silently_narrow_archive(self):
        from abacus_core.contracts import AcquisitionRequestV1
        payload = {"series_ids": ["CPIAUCSL"], "observation_start": "2020-01-01",
                   "observation_end": "2020-12-31", "options": {"timeout": 9, "retries": 0, "page_limit": 2}}
        request = AcquisitionRequestV1(payload)
        client, http, _, _ = self.client([metadata(), page()])
        result = client.acquire_request(request, declarations=[self.declarations["CPIAUCSL"]])
        self.assertEqual(result.events.value.tolist(), [100.])
        self.assertTrue(all(call[2] == 9 for call in http.calls))
        narrowed = AcquisitionRequestV1(payload | {"realtime_start": "2020-01-01"})
        client, http, key, _ = self.client([])
        with self.assertRaisesRegex(ValueError, "full realtime"):
            client.acquire_request(narrowed, declarations=[self.declarations["CPIAUCSL"]])
        self.assertEqual(http.calls, [])
        key.assert_not_called()

    def test_default_requests_client_uses_lazy_adapter_with_injected_key_and_time(self):
        http = ByteTransport([metadata(), page()])
        with patch("abacus_core.transport.RequestsTransport", return_value=http) as factory:
            client = alfred.AlfredClient(key_provider=lambda: KEY, clock=lambda: NOW)
            factory.assert_not_called()
            result = client.acquire(["CPIAUCSL"], "2020-01-01", "2020-12-31")
        self.assertEqual(result.events.value.tolist(), [100.])
        self.assertEqual(len(http.calls), 2)

    def test_actual_requests_adapter_sanitizes_sdk_failures_in_full_client(self):
        import requests
        for exception, count in ((requests.Timeout(KEY), 3), (requests.ConnectionError(KEY), 3),
                                 (RuntimeError(KEY), 1), (ValueError(KEY), 1)):
            client = alfred.AlfredClient(RequestsTransport(), lambda: KEY, lambda: NOW)
            with patch("requests.get", side_effect=exception) as request:
                self.assert_safe_error(lambda: client.acquire(["CPIAUCSL"], "2020-01-01", "2020-12-31"))
                self.assertEqual(request.call_count, count)

    def test_legacy_timeout_and_retry_defaults_forward_even_if_options_default_differs(self):
        def options(*args, **kwargs):
            return FetchOptions(*args, **kwargs)
        with patch.object(alfred, "FetchOptions", side_effect=options) as bounds:
            frame = alfred.build_macro_frame([], "2020-01-01", "2020-12-31", key_provider=lambda: KEY,
                                              clock=lambda: NOW)
        self.assertTrue(frame.empty)
        bounds.assert_called_once_with(30, 2, 100000)
        responses = [metadata(), page()]
        with patch.object(alfred, "utc_now", return_value=NOW):
            frame = alfred.build_macro_frame(["CPIAUCSL"], "2020-01-01", "2020-12-31",
                key_provider=lambda: KEY, timeout=11, retries=0, page_limit=3,
                transport=lambda url, params, timeout: JSONResponse(responses.pop(0)))
        self.assertEqual(frame.value.tolist(), [100.])

    def test_legacy_and_canonical_configuration_forwarders_keep_public_schema(self):
        registry, contract = alfred.load_series_config(LEGACY_ROOT)
        self.assertEqual([r["id"] for r in alfred.selected_series(registry, contract)], ["CPIAUCSL", "UNRATE"])
        responses = [metadata(), page(), metadata("UNRATE"), page()]
        with patch.object(alfred, "_read_fred_key", return_value=KEY), patch.object(alfred, "utc_now", return_value=NOW):
            frame = alfred.build_macro_frame_from_config(LEGACY_ROOT, "2020-01-01", "2020-12-31",
                transport=lambda *_: JSONResponse(responses.pop(0)))
        self.assertEqual(frame.series.tolist(), ["CPIAUCSL", "UNRATE"])
        with self.assertRaises(series.SeriesConfigError):
            alfred.load_series_config()

    def test_legacy_callable_receives_original_timeout_numeric_type(self):
        for timeout in (30, 30.5):
            responses = [metadata(), page()]
            def transport(url, params, actual_timeout):
                self.assertIs(type(actual_timeout), type(timeout))
                self.assertEqual(actual_timeout, timeout)
                return JSONResponse(responses.pop(0))
            frame = alfred.build_macro_frame(["CPIAUCSL"], "2020-01-01", "2020-12-31",
                                              timeout=timeout, key_provider=lambda: KEY,
                                              clock=lambda: NOW, transport=transport)
            self.assertEqual(frame.value.tolist(), [100.])

    def test_legacy_metadata_inference_and_minimal_declarations(self):
        for short, date in (("M", "2020-01-01"), ("D", "2020-01-15"), ("Q", "2020-01-01")):
            result, _, _, _ = self.acquire([{"seriess": [{"frequency_short": short}]},
                                           page([observation(date, "2020-04-30")])])
            self.assertEqual(result.events.attrs["frequencies"], {"CPIAUCSL": short})
        declaration = {"id": "CPIAUCSL", "native_cadence": "M", "period_policy": "calendar_month"}
        for row in ({}, {"frequency": "Monthly"}):
            result, _, _, _ = self.acquire([{"seriess": [row]}, page()], declarations=[declaration])
            self.assertEqual(result.events.attrs["provider_frequencies"], {"CPIAUCSL": "Monthly"})
        invalid = [{}, {"frequency_short": "W"}, {"frequency_short": "A"},
                   {"frequency": "Annual"}, {"frequency_short": "M", "frequency": "Daily"}]
        for row in invalid:
            with self.subTest(metadata=row), self.assertRaises(ValueError):
                self.acquire([{"seriess": [row]}])
        with self.assertRaisesRegex(ValueError, "frequency contradicts"):
            self.acquire([{"seriess": [{"frequency": "Daily"}]}], declarations=[declaration])
        for payload in ({}, {"seriess": []}, {"seriess": [True]}, {"seriess": [{}, {}]}, {"seriess": {}}):
            with self.assertRaisesRegex(ValueError, "metadata is malformed"):
                self.acquire([payload])

    def test_untrusted_legacy_evidence_rejects_nonjson_cycles_without_retained_errors(self):
        circular = []
        circular.append(circular)
        for extra in ({1: "bad field"}, {"bad": object()}, {"bad": float("nan")}, {"bad": circular}):
            payload = metadata() | {"extra": extra}
            client = alfred.AlfredClient(key_provider=lambda: KEY, clock=lambda: NOW,
                legacy_transport=lambda *_: JSONResponse(payload))
            self.assert_safe_error(lambda: client.acquire(["CPIAUCSL"], "2020-01-01", "2020-12-31"),
                                   error_type=ValueError)
        source = metadata() | {"extra": {"api-key": KEY, "safe": [False, 0, 1.25, None]}}
        responses = [source, page()]
        client = alfred.AlfredClient(key_provider=lambda: KEY, clock=lambda: NOW,
            legacy_transport=lambda *_: JSONResponse(responses.pop(0)))
        result = client.acquire(["CPIAUCSL"], "2020-01-01", "2020-12-31")
        source["extra"]["safe"].clear()
        self.assertEqual(result.receipts[0].payload["extra"], {"safe": [False, 0, 1.25, None]})

    def test_legacy_deep_json_extras_remain_accepted(self):
        nested = "legacy extra"
        for _ in range(80):
            nested = [nested]
        responses = [metadata() | {"extra": nested}, page()]
        client = alfred.AlfredClient(key_provider=lambda: KEY, clock=lambda: NOW,
            legacy_transport=lambda *_: JSONResponse(responses.pop(0)))
        result = client.acquire(["CPIAUCSL"], "2020-01-01", "2020-12-31")
        self.assertEqual(result.receipts[0].payload["extra"], nested)
        self.assertEqual(result.receipts[0].body_kind, "unavailable_legacy_json")

    def test_legacy_json_method_and_http_exceptions_are_classified_and_sanitized(self):
        import requests
        class ParserFailure(JSONResponse):
            def json(self):
                raise ValueError(KEY)
        class SDKFailure(JSONResponse):
            def raise_for_status(self):
                raise OSError(KEY)
        for response in (ParserFailure({}), SDKFailure({})):
            self.assert_safe_error(lambda: alfred.fred_get_json("series", {}, transport=lambda *_: response))
        for status, count in ((503, 3), (401, 1), (None, 1)):
            error = requests.HTTPError(KEY)
            error.response = SimpleNamespace(status_code=status) if status is not None else None
            transport = Mock(side_effect=error)
            self.assert_safe_error(lambda: alfred.fred_get_json("series", {}, transport=transport))
            self.assertEqual(transport.call_count, count)
        transport = Mock(side_effect=TransportError(retryable=True))
        self.assert_safe_error(lambda: alfred.fred_get_json("series", {}, transport=transport))
        self.assertEqual(transport.call_count, 3)
        with self.assertRaisesRegex(ValueError, "endpoint must be a string"):
            alfred.fred_get_json(True, {})

    def test_date_and_policy_rejections_preserve_pure_semantics(self):
        for raw, policy in (("2020-W01-1", "calendar_month"), ("2020-01-02", "month_end_sample"),
                            ("2020-01-01", "unsupported"), ("2020-01-01", [])):
            with self.assertRaises(ValueError):
                alfred.alfred_interval(raw, policy)
        for changes in ({"native_cadence": "D"}, {"provider_frequency": "Annual"},
                        {"provider_frequency": "Daily"}):
            with self.assertRaises(ValueError):
                self.normalize([observation()], **changes)
        for row in ([observation()], {}, {"date": "2020-01-01"}):
            with self.assertRaisesRegex(ValueError, "row is malformed"):
                self.normalize([row])
        self.assert_safe_error(lambda: self.normalize([observation(start="2020-99-99")]), error_type=ValueError)

    def test_legacy_extra_nonstring_keys_are_accepted_until_evidence_boundary(self):
        row = observation() | {1: {False: "ignored extra"}}
        before = copy.deepcopy(row)
        frame = self.normalize([row])
        self.assertEqual(frame.value.tolist(), [100.])
        self.assertEqual(row, before)
        declaration = dict(self.declarations["CPIAUCSL"]) | {2: "ignored declaration extra"}
        result, _, _, _ = self.acquire([metadata(), page()], declarations=[declaration])
        self.assertEqual(result.events.value.tolist(), [100.])
        self.assertEqual(declaration[2], "ignored declaration extra")
        payload = {1: "legacy JSON-only payload"}
        self.assertEqual(alfred.fred_get_json("series", {}, transport=lambda *_: JSONResponse(payload)), payload)
        client = alfred.AlfredClient(key_provider=lambda: KEY, clock=lambda: NOW,
            legacy_transport=lambda *_: JSONResponse(metadata() | {1: "invalid evidence key"}))
        with self.assertRaisesRegex(ValueError, "string field names"):
            client.acquire(["CPIAUCSL"], "2020-01-01", "2020-12-31")

    def test_public_metadata_facade_uses_declared_cadence_and_rejects_wrong_id(self):
        payload = metadata()
        before = copy.deepcopy(payload)
        self.assertEqual(alfred.validate_alfred_metadata("CPIAUCSL", payload,
                         declaration=self.declarations["CPIAUCSL"]), ("M", "Monthly", "calendar_month"))
        self.assertEqual(payload, before)
        with self.assertRaisesRegex(ValueError, "declaration id does not match"):
            alfred.validate_alfred_metadata("CPIAUCSL", payload, declaration=self.declarations["UNRATE"])

    def test_public_page_facade_bounds_and_detached_payload(self):
        payload = page()
        count, rows = alfred.validate_alfred_page(payload, offset=0, page_limit=2, expected_count=1)
        self.assertEqual((count, rows), (1, payload["observations"]))
        rows[0]["value"] = "different"
        self.assertEqual(payload["observations"][0]["value"], "100")
        for fields in ({"offset": True}, {"offset": -1}, {"offset": "0"}, {"page_limit": True},
                       {"page_limit": -1}, {"page_limit": 0}, {"page_limit": 100001},
                       {"expected_count": True}, {"expected_count": -1}):
            with self.subTest(fields=fields), self.assertRaisesRegex(ValueError, "page bounds"):
                alfred.validate_alfred_page(payload, **({"offset": 0, "page_limit": 2} | fields))

    def test_cpiaucsl_response_shape_helper_accepts_complete_provider_page_silently(self):
        payload = {
            "realtime_start": "1776-07-04", "realtime_end": "9999-12-31",
            "observation_start": "1947-01-01", "observation_end": "9999-12-31",
            "units": "lin", "output_type": 1, "file_type": "json",
            "order_by": "observation_date", "sort_order": "asc",
            "count": 2, "offset": 0, "limit": 100000,
            "observations": [
                {"realtime_start": "1947-02-01", "realtime_end": "1947-02-28",
                 "date": "1947-01-01", "value": "21.480"},
                {"realtime_start": "1947-03-01", "realtime_end": "9999-12-31",
                 "date": "1947-02-01", "value": "21.620"},
            ],
        }
        output = io.StringIO()
        with redirect_stdout(output), redirect_stderr(output):
            rows = cpi_aucs_l_response_rows(payload)
        self.assertEqual(output.getvalue(), "")
        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[0]["date"], "1947-01-01")
        rows[0]["value"] = "changed"
        self.assertEqual(payload["observations"][0]["value"], "21.480")

    def test_public_source_normalization_keeps_missing_records_and_legacy_frame(self):
        rows = [observation(start="2020-02-01", value=".", end="2020-02-09"), observation()]
        params = {"native_cadence": "M", "provider_frequency": "Monthly", "period_policy": "calendar_month"}
        events, economic = alfred.normalize_alfred_source("CPIAUCSL", rows, **params)
        pd.testing.assert_frame_equal(events, alfred.normalize_alfred_observations("CPIAUCSL", rows, **params))
        self.assertEqual(economic[0].native_value, None)
        self.assertEqual(economic[0].period_end, "2020-01-31")
        self.assertEqual(economic[0].effective_available_at_utc, "2020-02-02T00:00:00.000000Z")
        rows[0]["value"] = 9
        self.assertEqual(economic[0].source.raw_value, ".")
        empty, missing = alfred.normalize_alfred_source("CPIAUCSL", [observation(value=None)], **params)
        self.assertTrue(empty.empty)
        self.assertIsNone(missing[0].native_value)
        for history in ([observation(end="2020-03-01")], [observation(), observation(start="2020-03-01", value=".")]):
            with self.assertRaises(ValueError):
                alfred.normalize_alfred_source("CPIAUCSL", history, **params)

    def test_notebook_key_convention_uses_only_injected_colab_and_environment(self):
        sys.path.insert(0, str(ROOT / "notebook"))
        self.addCleanup(lambda: sys.path.remove(str(ROOT / "notebook")))
        legacy = importlib.import_module("abacus_alfred")
        # Exercise both real provider functions only with a replaced environment
        # object and replaced Colab importer, never ambient credentials.
        for colab_value in ("colab-fixture", 17):
            lookup = Mock(return_value=colab_value)
            with patch.object(legacy.importlib, "import_module", return_value=SimpleNamespace(get=lookup)), \
                    patch.object(legacy.os, "environ", {"FRED_API_KEY": "env-fixture"}):
                self.assertEqual(legacy._read_fred_key(), str(colab_value))
            lookup.assert_called_once_with("FRED_API_KEY")
        for importer in (Mock(side_effect=RuntimeError(KEY)), Mock(return_value=SimpleNamespace(get=lambda _: None))):
            with patch.object(legacy.importlib, "import_module", importer), \
                    patch.object(legacy.os, "environ", {"FRED_API_KEY": "env-fixture"}):
                self.assertEqual(legacy._read_fred_key(), "env-fixture")
        provider = self.environment_provider
        with patch.object(alfred.os, "environ", {"FRED_API_KEY": "env-fixture"}):
            self.assertEqual(provider(), "env-fixture")
        with patch.object(alfred.os, "environ", {}):
            client = alfred.AlfredClient(ByteTransport([]), provider, lambda: NOW)
            with self.assertRaisesRegex(RuntimeError, "FRED_API_KEY not found"):
                client.acquire(["CPIAUCSL"], "2020-01-01", "2020-12-31")


class AlfredInstalledImportTests(unittest.TestCase):
    def test_installed_wheel_import_and_normalization_without_optional_dependencies_or_io(self):
        with tempfile.TemporaryDirectory(prefix="abacus-alfred-wheel-") as temporary:
            root = Path(temporary)
            staging = root / "staging"
            shutil.copytree(ROOT / "src", staging / "src", ignore=shutil.ignore_patterns("__pycache__"))
            shutil.copyfile(ROOT / "pyproject.toml", staging / "pyproject.toml")
            env = {"PYTHONDONTWRITEBYTECODE": "1", "PIP_CONFIG_FILE": os.devnull}
            build = subprocess.run([sys.executable, "-I", "-B", "-m", "build", "--wheel", "--no-isolation",
                                    "--outdir", str(root / "wheels"), str(staging)],
                                   cwd=root, env=env, capture_output=True, text=True, timeout=60)
            self.assertEqual(build.returncode, 0, build.stdout + build.stderr)
            wheel, = (root / "wheels").glob("*.whl")
            site = root / "installed"
            install = subprocess.run([sys.executable, "-I", "-B", "-m", "pip", "install", "--no-deps",
                                      "--no-index", "--no-compile", "--disable-pip-version-check",
                                      "--target", str(site), str(wheel)],
                                     cwd=root, env=env, capture_output=True, text=True, timeout=60)
            self.assertEqual(install.returncode, 0, install.stdout + install.stderr)
            script = r'''
import builtins, importlib.abc, os, pathlib, socket, sys
from unittest.mock import patch
import pandas
sys.path.insert(0, sys.argv[1])
blocked = {"requests", "pydantic", "google", "torch", "torch_geometric", "xgboost",
           "statsmodels", "streamlit", "plotly", "abacus_baselines", "abacus_series", "notebook"}
attempts = []
original_import = builtins.__import__
def guarded(name, *args, **kwargs):
    if name.split(".")[0] in blocked or name == "abacus_core.contracts":
        attempts.append("import:" + name)
        raise AssertionError("optional dependency import")
    return original_import(name, *args, **kwargs)
def forbidden(*args, **kwargs):
    attempts.append("io")
    raise AssertionError("key/network/resource access")
with patch("builtins.__import__", guarded), patch.object(os._Environ, "__getitem__", forbidden), \
     patch("socket.socket.connect", forbidden), patch("socket.create_connection", forbidden), \
     patch.object(pathlib.Path, "read_text", forbidden):
    from abacus_core import alfred
    assert pathlib.Path(alfred.__file__).is_relative_to(sys.argv[1])
    alfred.AlfredClient()
    frame = alfred.normalize_alfred_observations("CPIAUCSL", [
        {"date":"2020-01-01","realtime_start":"2020-02-10","realtime_end":"9999-12-31","value":"100"}],
        native_cadence="M",provider_frequency="Monthly",period_policy="calendar_month")
    assert frame.value.tolist() == [100.]
    assert frame.known_at.iloc[0] == pandas.Timestamp("2020-02-11")
    assert not attempts, attempts
assert not blocked.intersection(sys.modules)
assert "abacus_core.contracts" not in sys.modules
print("installed ALFRED pure import and normalization verified")
'''
            run = subprocess.run([sys.executable, "-I", "-B", "-c", script, str(site)], cwd=root,
                                 env=env, capture_output=True, text=True, timeout=30)
            self.assertEqual(run.returncode, 0, run.stdout + run.stderr)
            self.assertEqual(run.stdout, "installed ALFRED pure import and normalization verified\n")


if __name__ == "__main__":
    unittest.main()
