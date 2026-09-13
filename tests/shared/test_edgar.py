"""Offline contract tests for the typed SEC EDGAR companyfacts adapter."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys
import traceback
from typing import cast
import unittest
from unittest.mock import patch

from abacus_core.edgar import (
    EDGAR_COMPANYFACTS_ENDPOINT,
    EdgarAcquisition,
    EdgarClient,
    EdgarError,
    EdgarFetchOptions,
    EdgarSourceDeclaration,
    RequestsEdgarTransport,
    load_edgar_registry,
    serialize_csv_snapshot,
)
from abacus_core.transport import ResponseData, TransportError


ROOT = Path(__file__).resolve().parents[2]
NOW = datetime(2026, 9, 13, 12, 0, tzinfo=timezone.utc)
USER_AGENT = "Abacus offline fixture admin@example.com"
CIK = "0000104169"


def _fact(
    start: str | None,
    end: str | None,
    filed: str,
    accn: str,
    value: int,
    **extra: object,
) -> dict[str, object]:
    result: dict[str, object] = {
        "filed": filed,
        "accn": accn,
        "form": "10-Q",
        "val": value,
    }
    if start is not None:
        result["start"] = start
    if end is not None:
        result["end"] = end
    result.update(extra)
    return result


def _payload(cik: str = CIK, *, facts: list[dict[str, object]] | None = None) -> dict[str, object]:
    if facts is None:
        facts = [
            _fact(
                "2020-01-01", "2020-03-31", "2020-05-01", "0000104169-20-000001", 100,
                fy=2020, fp="Q1", frame="CY2020Q1",
            ),
            _fact(
                "2020-01-01", "2020-03-31", "2021-05-01", "0000104169-21-000001", 110,
                fy=2020, fp="Q1", frame="CY2020Q1",
            ),
            _fact(
                "2020-04-01", "2020-06-30", "2020-08-01", "0000104169-20-000002", 120,
                fy=2020, fp="Q2", frame="CY2020Q2",
            ),
            # Annual and instant facts remain raw facts but cannot become direct
            # quarterly event rows.
            _fact(
                "2020-01-01", "2020-12-31", "2021-02-01", "0000104169-21-000003", 450,
                form="10-K", fy=2020, fp="FY", frame="CY2020",
            ),
            _fact(None, None, "2020-05-01", "0000104169-20-000004", 999, frame="CY2020Q1I"),
        ]
    return {
        "cik": int(cik),
        "entityName": "Offline fixture company",
        "facts": {
            "us-gaap": {
                "Revenues": {
                    "label": "Revenue",
                    "description": "Offline fixture",
                    "units": {"USD": facts},
                },
            },
        },
    }


def _body(payload: object) -> bytes:
    return json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")


class FakeTransport:
    def __init__(self, responses: list[object]) -> None:
        self.responses = list(responses)
        self.calls: list[tuple[str, dict[str, str], float]] = []

    def get(self, url: str, *, headers: Mapping[str, str], timeout: float) -> ResponseData:
        self.calls.append((url, dict(headers), timeout))
        if not self.responses:
            raise AssertionError("fixture transport exhausted")
        response = self.responses.pop(0)
        if isinstance(response, BaseException):
            raise response
        if not isinstance(response, ResponseData):
            raise AssertionError("fixture response is malformed")
        return response


def _declaration(cik: str = CIK, source_id: str = "WMT") -> EdgarSourceDeclaration:
    return EdgarSourceDeclaration(
        cik=cik,
        source_id=source_id,
        concepts=(
            "Revenues",
            "RevenueFromContractWithCustomerExcludingAssessedTax",
            "RevenueFromContractWithCustomerIncludingAssessedTax",
            "SalesRevenueNet",
            "SalesRevenueGoodsNet",
        ),
        qualification_status="pending_qualification",
        team_approval_status="pending",
        notes="Offline candidate; team approval and live qualification are pending.",
    )


def _client(transport: FakeTransport, *, user_agent: str | None = USER_AGENT) -> EdgarClient:
    return EdgarClient(
        transport=transport,
        user_agent=user_agent,
        clock=lambda: NOW,
        sleeper=lambda _: None,
        monotonic=lambda: 0.0,
    )


class EdgarAdapterTests(unittest.TestCase):
    def acquire(self, *, transport: FakeTransport | None = None) -> tuple[EdgarAcquisition, FakeTransport]:
        fixture = transport or FakeTransport([ResponseData(200, _body(_payload()))])
        result = _client(fixture).acquire(
            [_declaration()],
            "2020-01-01",
            "2020-12-31",
            options=EdgarFetchOptions(min_request_interval_seconds=0),
        )
        return result, fixture

    def assert_code(self, code: str, action: Callable[[], object], *, canary: str | None = None) -> None:
        with self.assertRaises(EdgarError) as raised:
            action()
        error = raised.exception
        self.assertEqual(error.code, code)
        self.assertIsNone(error.__context__)
        self.assertIsNone(error.__cause__)
        if canary is not None:
            self.assertNotIn(canary, str(error))
            self.assertNotIn(canary, repr(error))
            self.assertNotIn(canary, traceback.format_exc())

    def test_successful_mocked_companyfacts_parsing_and_pending_status(self) -> None:
        result, transport = self.acquire()

        self.assertEqual(len(result.raw_facts), 5)
        self.assertEqual(len(result.events), 3)
        self.assertEqual(set(result.events["version"]), {
            "0000104169-20-000001", "0000104169-21-000001", "0000104169-20-000002",
        })
        self.assertEqual(set(result.events["value"]), {100, 110, 120})
        self.assertEqual(
            result.events.loc[result.events["version"] == "0000104169-20-000001", "known_at"].iloc[0],
            datetime(2020, 5, 2),
        )
        self.assertEqual(result.provenance["qualification_status"], "pending_qualification")
        self.assertEqual(
            result.events.attrs["edgar_provenance"]["qualification_status"],
            "pending_qualification",
        )
        self.assertEqual(len(transport.calls), 1)
        url, headers, timeout = transport.calls[0]
        self.assertEqual(url, "https://data.sec.gov" + EDGAR_COMPANYFACTS_ENDPOINT.format(cik=CIK))
        self.assertEqual(headers["User-Agent"], USER_AGENT)
        self.assertNotIn("headers", result.receipts[0].scope.params)
        self.assertEqual(timeout, 30.0)

    def test_accessions_are_versions_and_change_economic_identity(self) -> None:
        result, _ = self.acquire()
        q1 = result.events.loc[result.events["period_end"] == datetime(2020, 3, 31)]
        self.assertEqual(set(q1["version"]), {"0000104169-20-000001", "0000104169-21-000001"})
        self.assertEqual(set(q1["value"]), {100, 110})

        revised_payload = _payload()
        facts = cast(dict[str, object], revised_payload["facts"])
        us_gaap = cast(dict[str, object], facts["us-gaap"])
        revenue = cast(dict[str, object], us_gaap["Revenues"])
        units = cast(dict[str, object], revenue["units"])
        revised_facts = cast(list[dict[str, object]], units["USD"])
        assert isinstance(revised_facts, list)
        revised_facts[1] = dict(revised_facts[1], val=111)
        revised, _ = self.acquire(transport=FakeTransport([ResponseData(200, _body(revised_payload))]))
        self.assertNotEqual(result.economic_content_sha256, revised.economic_content_sha256)
        self.assertIn("0000104169-21-000001", {fact.accn for fact in result.raw_facts})

    def test_csv_snapshot_is_repeatable_and_order_canonical(self) -> None:
        result, _ = self.acquire()
        first = serialize_csv_snapshot(result)
        second = serialize_csv_snapshot(result)
        self.assertEqual(first.files, second.files)
        self.assertEqual(first.snapshot_id, second.snapshot_id)
        self.assertEqual(first.economic_content_sha256, second.economic_content_sha256)
        self.assertTrue(all(data.endswith(b"\n") for _, data in first.files))
        self.assertIn(b'"accn"', first.facts)
        self.assertIn(b'"version"', first.events)

        reordered = type(result)(
            result.events.iloc[::-1].reset_index(drop=True),
            result.raw_facts[::-1],
            result.declarations,
            result.receipts,
            result.provenance,
        )
        reordered_snapshot = serialize_csv_snapshot(reordered)
        self.assertEqual(first.facts, reordered_snapshot.facts)
        self.assertEqual(first.events, reordered_snapshot.events)
        self.assertEqual(first.manifest, reordered_snapshot.manifest)
        self.assertEqual(first.selection, reordered_snapshot.selection)

    def test_bounds_cover_pages_bytes_and_fact_count(self) -> None:
        body = _body(_payload())
        second_body = _body(_payload("0000027419"))
        self.assert_code(
            "response_too_large",
            lambda: _client(FakeTransport([ResponseData(200, body)])).acquire(
                [_declaration()], "2020-01-01", "2020-12-31",
                options=EdgarFetchOptions(max_response_bytes=len(body) - 1),
            ),
        )
        self.assert_code(
            "budget_exceeded",
            lambda: _client(FakeTransport([
                ResponseData(200, body), ResponseData(200, _body(_payload("0000027419"))),
            ])).acquire(
                [_declaration(), _declaration("0000027419", "TARGET")],
                "2020-01-01", "2020-12-31",
                options=EdgarFetchOptions(max_total_bytes=len(body) + len(second_body) - 1),
            ),
        )
        self.assert_code(
            "budget_exceeded",
            lambda: _client(FakeTransport([])).acquire(
                [_declaration(), _declaration("0000027419", "TARGET")],
                "2020-01-01", "2020-12-31",
                options=EdgarFetchOptions(page_limit=1),
            ),
        )
        self.assert_code(
            "budget_exceeded",
            lambda: _client(FakeTransport([ResponseData(200, body)])).acquire(
                [_declaration()], "2020-01-01", "2020-12-31",
                options=EdgarFetchOptions(max_facts=2),
            ),
        )

    def test_retries_are_bounded_and_transport_errors_are_sanitized(self) -> None:
        body = _body(_payload())
        transport = FakeTransport([ResponseData(503, b"temporary"), ResponseData(200, body)])
        result = _client(transport).acquire(
            [_declaration()], "2020-01-01", "2020-12-31",
            options=EdgarFetchOptions(retries=1, min_request_interval_seconds=0),
        )
        self.assertEqual(len(result.events), 3)
        self.assertEqual(len(transport.calls), 2)

        canary = "authorization=fixture-secret"
        failing = FakeTransport([RuntimeError(canary)])
        self.assert_code(
            "transport_error",
            lambda: _client(failing).acquire(
                [_declaration()], "2020-01-01", "2020-12-31",
                options=EdgarFetchOptions(retries=0, min_request_interval_seconds=0),
            ),
            canary=canary,
        )
        retrying = FakeTransport([
            TransportError(retryable=True), TransportError(retryable=True),
        ])
        self.assert_code(
            "retry_exhausted",
            lambda: _client(retrying).acquire(
                [_declaration()], "2020-01-01", "2020-12-31",
                options=EdgarFetchOptions(retries=1, min_request_interval_seconds=0),
            ),
        )

        raw_timeout = FakeTransport([TimeoutError("fixture timeout"), ResponseData(200, body)])
        recovered = _client(raw_timeout).acquire(
            [_declaration()], "2020-01-01", "2020-12-31",
            options=EdgarFetchOptions(retries=1, min_request_interval_seconds=0),
        )
        self.assertEqual(len(recovered.events), 3)
        self.assertEqual(len(raw_timeout.calls), 2)

    def test_requests_transport_keeps_sdk_failures_sanitized(self) -> None:
        import requests

        canary = "https://user:fixture-secret@example.invalid/?token=fixture-secret"
        with patch("requests.get", side_effect=requests.exceptions.Timeout(canary)):
            with self.assertRaises(TransportError) as raised:
                RequestsEdgarTransport().get(
                    "https://data.sec.gov/api/xbrl/companyfacts/CIK0000104169.json",
                    headers={"User-Agent": USER_AGENT},
                    timeout=1,
                )
        error = raised.exception
        self.assertTrue(error.retryable)
        self.assertIsNone(error.__context__)
        self.assertIsNone(error.__cause__)
        self.assertNotIn("fixture-secret", repr(error))
        self.assertNotIn("fixture-secret", "".join(traceback.format_exception(error)))

    def test_sensitive_response_evidence_is_withheld_and_redacted(self) -> None:
        canary = "authorization=fixture-secret"
        payload = _payload()
        payload["headers"] = {"Authorization": canary, "User-Agent": USER_AGENT}
        result, transport = self.acquire(
            transport=FakeTransport([ResponseData(200, _body(payload))]),
        )
        receipt = result.receipts[0]
        self.assertEqual(receipt.body_kind, "withheld_sensitive_entity")
        self.assertIsNone(receipt.entity_bytes)
        self.assertNotIn(canary, repr(result))
        self.assertNotIn(canary, repr(receipt.payload))
        self.assertNotIn(USER_AGENT, repr(receipt.payload))
        self.assertEqual(len(transport.calls), 1)

    def test_malformed_payloads_have_fixed_codes(self) -> None:
        cases: list[tuple[str, object, str]] = [
            ("malformed_response", ["array-root"], "root"),
            ("malformed_facts", {"facts": []}, "facts"),
            (
                "malformed_facts",
                {"cik": int(CIK), "facts": {"us-gaap": {"Revenues": {"units": {"USD": [{"val": 1}]}}}}},
                "missing-fact-field",
            ),
            (
                "duplicate_fact",
                {"cik": int(CIK), "facts": {"us-gaap": {"Revenues": {"units": {"USD": [
                    _fact("2020-01-01", "2020-03-31", "2020-05-01", "0000104169-20-000001", 100),
                    _fact("2020-01-01", "2020-03-31", "2020-05-01", "0000104169-20-000001", 100),
                ]}}}}},
                "duplicate",
            ),
            (
                "no_usable_facts",
                {"cik": int(CIK), "facts": {"us-gaap": {"OtherConcept": {"units": {"USD": []}}}}},
                "no-concept",
            ),
        ]
        for code, payload, label in cases:
            with self.subTest(label=label):
                self.assert_code(
                    code,
                    lambda: _client(
                        FakeTransport([ResponseData(200, _body(payload))]),
                    ).acquire([_declaration()], "2020-01-01", "2020-12-31"),
                )

    def test_missing_user_agent_blocks_live_acquisition_without_transport_call(self) -> None:
        transport = FakeTransport([ResponseData(200, _body(_payload()))])
        with patch.dict(os.environ, {"SEC_USER_AGENT": ""}):
            self.assert_code(
                "user_agent_required",
                lambda: _client(transport, user_agent=None).acquire(
                    [_declaration()], "2020-01-01", "2020-12-31",
                ),
            )
        self.assertEqual(transport.calls, [])

    def test_empty_acquisition_is_side_effect_free_and_explicitly_pending(self) -> None:
        transport = FakeTransport([])
        result = _client(transport, user_agent=None).acquire(
            [], "2020-01-01", "2020-12-31",
        )
        self.assertTrue(result.events.empty)
        self.assertEqual(result.receipts, ())
        self.assertEqual(result.raw_facts, ())
        self.assertEqual(result.provenance["qualification_status"], "pending_qualification")
        self.assertEqual(result.events.attrs, {})
        self.assertEqual(transport.calls, [])

    def test_import_has_no_network_or_credential_access(self) -> None:
        environment = os.environ.copy()
        environment.pop("SEC_USER_AGENT", None)
        environment["PYTHONPATH"] = str(ROOT / "src")
        script = """
import os
import socket
from unittest.mock import patch

real_get = os.environ.get

def guarded_get(key, default=None):
    if key == "SEC_USER_AGENT":
        raise AssertionError("credential access during import")
    return real_get(key, default)

with patch.object(os.environ, "get", side_effect=guarded_get):
    with patch.object(socket.socket, "connect", side_effect=AssertionError("network during import")):
        import abacus_core.edgar

print("imported")
"""
        completed = subprocess.run(
            [sys.executable, "-c", script],
            cwd=ROOT,
            env=environment,
            check=True,
            capture_output=True,
            text=True,
        )
        self.assertEqual(completed.stdout.strip(), "imported")
        self.assertEqual(completed.stderr, "")

    def test_registry_keeps_retailer_selection_and_qualification_pending(self) -> None:
        registry = load_edgar_registry(ROOT / "config" / "edgar_sources.json")
        self.assertEqual(registry.selection_status, "pending_team_approval")
        self.assertEqual(registry.selected_ciks, ())
        self.assertEqual(len(registry.sources), 5)
        self.assertTrue(all(item.team_approval_status == "pending" for item in registry.sources))
        self.assertTrue(all(item.qualification_status == "pending_qualification" for item in registry.sources))
        self.assertNotIn("qualified", repr(registry.to_dict()["selection"]))


if __name__ == "__main__":
    unittest.main()
