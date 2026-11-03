"""Self-contained step-0 wire/identity vectors; no CSV reader, writer or VAULT.

Expected canonical bytes below were independently assembled from the specification
and hashed with OpenSSL, without importing any production projection/serializer.
They are static cross-implementation fixtures for the next reader/writer slice.
"""
from __future__ import annotations

import copy
import hashlib
import json
import subprocess
import sys
import tempfile
import traceback
import unittest
from dataclasses import FrozenInstanceError, replace
from datetime import date, datetime, timezone
from decimal import Decimal
from pathlib import Path
from unittest.mock import patch

from abacus_core.alfred_types import DateProvenance
from abacus_core.contracts import (
    AcquisitionRequestV1, ArchiveManifestV1, ContractValidationError,
    CsvContractValidationError, CsvObservationV1, CsvReceiptV1, CsvSnapshotManifestV1,
    CSV_MANIFEST_COLUMNS_V1, CSV_OBSERVATION_COLUMNS_V1, CSV_RECEIPT_COLUMNS_V1, CSV_SELECTION_COLUMNS_V1,
)
from abacus_core.provenance import (
    AcquisitionArtifactV1, DerivationIdentityV1, EconomicContentV1, EconomicObservationV1,
    IdentityValidationError, ReceiptReferenceV1, SourceIdentityV1, SourceMetadataV1,
    SourceObservationV1, acquisition_artifact_projection_v1, acquisition_artifact_sha256_v1,
    declaration_sha256_v1, derivation_identity_projection_v1, derivation_identity_sha256_v1,
    economic_content_projection_v1, economic_content_sha256_v1, identity_bytes_v1,
)
from abacus_core.types import JSONValueError, SeriesId
from test_foundations import HostileObject, NumericProtocol, OfflineTestCase
from _mypy_cache import shared_mypy_cache_dir


ECONOMIC_BYTES = (
    b'{"interval_bounds":"inclusive_dates","observations":[{"effective_available_at_utc":"2024-02-14T00:00:00.000000Z",'
    b'"missing":false,"native_value_binary64":"0x1.9000000000000p+6","period_end":"2024-01-31","period_start":"2024-01-01",'
    b'"raw_date":"2024-01-01","realtime_end":"9999-12-31","realtime_start":"2024-02-13","series":"CPIAUCSL","version":"2024-02-13"}],'
    b'"provider":"ALFRED","schema_id":"abacus-economic-content-v1","series":[{"availability_convention":"alfred_realtime_start_next_day_utc",'
    b'"native_cadence":"M","period_policy":"calendar_month","seasonal_adjustment":"Seasonally Adjusted","series":"CPIAUCSL","units":"Index"}],"time_scale":"UTC"}'
)
ECONOMIC_SHA256 = "3350433e18b1bbfe17e63113da78974703bdc9f70a9013c1d37e3cbf8cd773af"
ACQUISITION_BYTES = (
    b'{"receipts":[{"body_kind":"unavailable_legacy_json","endpoint":"series","entity_sha256":null,"page_index":0,'
    b'"payload":{"seriess":[{"id":"CPIAUCSL","units":"Index"}]},"receipt_id":"CPIAUCSL:metadata:0","request":{"file_type":"json","series_id":"CPIAUCSL"},'
    b'"retrieved_at_utc":"2026-09-12T12:00:00.000000Z","role":"metadata","series":"CPIAUCSL","status_code":null},'
    b'{"body_kind":"http_entity_bytes","endpoint":"series/observations","entity_sha256":"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",'
    b'"page_index":0,"payload":{"count":1,"limit":100000,"observations":[{"date":"2024-01-01","realtime_end":"9999-12-31","realtime_start":"2024-02-13","value":"100.00"}],"offset":0},'
    b'"receipt_id":"CPIAUCSL:observations:0","request":{"file_type":"json","limit":100000,"observation_end":"2024-01-31","observation_start":"2024-01-01",'
    b'"offset":0,"output_type":1,"realtime_end":"9999-12-31","realtime_start":"1776-07-04","series_id":"CPIAUCSL","sort_order":"asc"},'
    b'"retrieved_at_utc":"2026-09-12T12:00:01.000000Z","role":"observations","series":"CPIAUCSL","status_code":200}],'
    b'"request":{"observation_end":"2024-01-31","observation_start":"2024-01-01","options":{"page_limit":100000,"retries":2,"timeout":30.0},'
    b'"provider":"ALFRED","purpose":"model_v1","realtime_end":"9999-12-31","realtime_start":"1776-07-04","schema_id":"abacus-acquisition-request-v1","series_ids":["CPIAUCSL"]},'
    b'"schema_id":"abacus-acquisition-artifact-v1","source":{"api_origin":"https://api.stlouisfed.org/fred","archive_mode":"full_vintage",'
    b'"metadata_endpoint":"series","observations_endpoint":"series/observations","output_type":1,"provider":"ALFRED","units":"lin","value_semantics":"native_untransformed"}}'
)
ACQUISITION_SHA256 = "6d423208516d47185a6f4e3b13e4199ab2ca8dc7d01728cfa167a7d1e08fc62f"
DERIVATION_BYTES = (
    b'{"code_sha256":"7777777777777777777777777777777777777777777777777777777777777777",'
    b'"config_sha256":"5555555555555555555555555555555555555555555555555555555555555555",'
    b'"economic_content_sha256":"bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb",'
    b'"environment_sha256":"8888888888888888888888888888888888888888888888888888888888888888",'
    b'"ordered_panel":["CPIAUCSL"],"origins_utc":["2024-02-14T00:00:00.000000Z"],'
    b'"resource_sha256":"6666666666666666666666666666666666666666666666666666666666666666",'
    b'"schema_id":"abacus-derivation-identity-v1",'
    b'"source_policy_sha256":"4444444444444444444444444444444444444444444444444444444444444444",'
    b'"target_sha256":"2222222222222222222222222222222222222222222222222222222222222222",'
    b'"timing_sha256":"3333333333333333333333333333333333333333333333333333333333333333",'
    b'"transform_sha256":"1111111111111111111111111111111111111111111111111111111111111111"}'
)
DERIVATION_SHA256 = "a74152b2e4696c3c7d7e51513002b2c70600d27ae821e165cf158531527a6e84"


def request_payload():
    return {"series_ids": ["CPIAUCSL"], "observation_start": "2024-01-01", "observation_end": "2024-01-31"}


def observation_payload():
    return {"series": "CPIAUCSL", "date": "2024-01-01", "realtime_start": "2024-02-13",
            "realtime_end": "9999-12-31", "raw_value_type": "str", "raw_value": "100.00"}


def receipt_payload(metadata=False):
    if metadata:
        return {"receipt_id": "CPIAUCSL:metadata:0", "series": "CPIAUCSL", "role": "metadata", "page_index": 0,
                "endpoint": "series", "request_json": {"series_id": "CPIAUCSL", "file_type": "json"},
                "retrieved_at_utc": "2026-09-12T12:00:00Z", "status_code": None,
                "body_kind": "unavailable_legacy_json", "entity_sha256": None,
                "payload_json": {"seriess": [{"id": "CPIAUCSL", "units": "Index"}]}}
    return {"receipt_id": "CPIAUCSL:observations:0", "series": "CPIAUCSL", "role": "observations", "page_index": 0,
            "endpoint": "series/observations", "request_json": {"series_id": "CPIAUCSL", "file_type": "json",
                "observation_start": "2024-01-01", "observation_end": "2024-01-31", "realtime_start": "1776-07-04",
                "realtime_end": "9999-12-31", "output_type": 1, "limit": 100000, "offset": 0, "sort_order": "asc"},
            "retrieved_at_utc": "2026-09-12T12:00:01Z", "status_code": 200, "body_kind": "http_entity_bytes",
            "entity_sha256": "a" * 64, "payload_json": {"count": 1, "limit": 100000, "offset": 0,
                "observations": [{"date": "2024-01-01", "realtime_start": "2024-02-13", "realtime_end": "9999-12-31", "value": "100.00"}]}}


def manifest_payload():
    return {"archive": {"request": request_payload(), "retrieved_at_utc": "2026-09-12T12:00:01Z", "raw_observation_count": 1},
            "declarations": [{"series": "CPIAUCSL", "declaration_sha256": "c" * 64}],
            "config_sha256": "5" * 64, "resource_sha256": "6" * 64, "source_code_sha256": "7" * 64,
            "series_counts": [{"series": "CPIAUCSL", "observation_count": 1,
                "pages": [{"page_index": 0, "offset": 0, "row_count": 1, "total_count": 1}]}],
            "files": {"observations.csv": {"sha256": "d" * 64, "byte_count": 120, "row_count": 1},
                      "receipts.csv": {"sha256": "e" * 64, "byte_count": 2000, "row_count": 2}},
            "economic_content_sha256": ECONOMIC_SHA256, "acquisition_artifact_sha256": ACQUISITION_SHA256}


def economic():
    metadata = SourceMetadataV1(SeriesId("CPIAUCSL"), "M", "Index", "Seasonally Adjusted", "calendar_month", "alfred_realtime_start_next_day_utc")
    source = CsvObservationV1(observation_payload()).to_source()
    row = EconomicObservationV1(source, "2024-01-01", "2024-01-31", "2024-02-13", "2024-02-14T00:00:00Z", 100.0)
    return EconomicContentV1((metadata,), (row,))


def acquisition():
    return AcquisitionArtifactV1(AcquisitionRequestV1(request_payload()), SourceIdentityV1(), (
        CsvReceiptV1(receipt_payload(True)).to_reference(local_body_availability="not_applicable"),
        CsvReceiptV1(receipt_payload()).to_reference(),
    ))


def derivation():
    return DerivationIdentityV1("b" * 64, "1" * 64, "2" * 64, "3" * 64, "4" * 64,
                                (SeriesId("CPIAUCSL"),), ("2024-02-14T00:00:00Z",), "5" * 64, "6" * 64, "7" * 64, "8" * 64)


def changed(data, path, value):
    result = copy.deepcopy(data)
    target = result
    for part in path[:-1]:
        target = target[part]
    target[path[-1]] = value
    return result


def reference_with(receipt, **changes):
    values = {"receipt_id": receipt.receipt_id, "series": receipt.series, "role": receipt.role,
              "page_index": receipt.page_index, "endpoint": receipt.endpoint, "request": receipt.request,
              "retrieved_at_utc": receipt.retrieved_at_utc, "status_code": receipt.status_code,
              "body_kind": receipt.body_kind, "entity_sha256": receipt.entity_sha256,
              "payload": receipt.payload, "local_body_availability": receipt.local_body_availability}
    return ReceiptReferenceV1(**(values | changes))


class CsvBoundaryTests(OfflineTestCase):
    def assert_rejected(self, constructor, payload, *, encoded=False):
        try:
            constructor.from_json(payload) if encoded else constructor(payload)
        except CsvContractValidationError as error:
            message = "Invalid CSV snapshot contract."
            self.assertEqual(str(error), message)
            self.assertEqual(error.args, (message,))
            self.assertEqual(error.errors(), [{"type": "invalid_csv_contract", "loc": (), "msg": message}])
            self.assertEqual(vars(error), {})
            self.assertIsNone(error.__cause__)
            self.assertIsNone(error.__context__)
            formatted = "".join(traceback.format_exception(error))
            self.assertNotIn("CSV_SECRET_CANARY", formatted)
            self.assertNotIn("HOSTILE_CANARY", formatted)
            self.assertNotIn("pydantic_core", formatted)
            error.errors()[0]["msg"] = "mutated"
            self.assertEqual(error.errors()[0]["msg"], message)
        else:
            self.fail("Malformed CSV contract accepted")

    def test_exact_column_contract(self):
        self.assertEqual(CSV_SELECTION_COLUMNS_V1, ("schema_id", "snapshot_id", "manifest_sha256"))
        self.assertEqual(CSV_MANIFEST_COLUMNS_V1, ("schema_id", "manifest_json"))
        self.assertEqual(CSV_OBSERVATION_COLUMNS_V1, tuple(observation_payload()))
        self.assertEqual(CSV_RECEIPT_COLUMNS_V1, tuple(receipt_payload()))

    def test_manifest_defaults_roundtrip_and_precise_views(self):
        manifest = CsvSnapshotManifestV1(manifest_payload())
        self.assertEqual(manifest.schema_id, "abacus-csv-snapshot-manifest-v1")
        self.assertEqual(manifest.source, SourceIdentityV1())
        self.assertEqual(manifest.request, AcquisitionRequestV1(request_payload()))
        self.assertEqual(manifest.archive, ArchiveManifestV1(manifest_payload()["archive"]))
        self.assertEqual(manifest.request.realtime_end, "9999-12-31")
        self.assertEqual(manifest.archive.retrieved_at_utc, datetime(2026, 9, 12, 12, 0, 1, tzinfo=timezone.utc))
        self.assertEqual(manifest.config_sha256, "5" * 64)
        self.assertEqual(manifest.resource_sha256, "6" * 64)
        self.assertEqual(manifest.source_code_sha256, "7" * 64)
        self.assertEqual(manifest.economic_content_sha256, ECONOMIC_SHA256)
        self.assertEqual(manifest.acquisition_artifact_sha256, ACQUISITION_SHA256)
        self.assertEqual(manifest.declarations[0].declaration_sha256, "c" * 64)
        self.assertEqual(manifest.declarations[0].series, "CPIAUCSL")
        self.assertEqual(manifest.series_counts[0].metadata_receipt_count, 1)
        self.assertEqual(manifest.series_counts[0].pages[0].row_count, 1)
        self.assertEqual(manifest.observations_file.byte_count, 120)
        self.assertEqual(manifest.receipts_file.row_count, 2)
        self.assertEqual(manifest.date_provenance, DateProvenance().to_dict())
        self.assertEqual(manifest.versions, {"serializer": "abacus-csv-utf8-lf-v1", "normalizer": "abacus-alfred-normalizer-v1",
            "observations": "abacus-csv-observations-v1", "receipts": "abacus-csv-receipts-v1", "selection": "abacus-csv-selection-v1"})
        for payload in (manifest.to_dict(), json.loads(manifest.to_json())):
            self.assertEqual(CsvSnapshotManifestV1(payload), manifest)
            self.assertEqual(set(payload["files"]), {"observations.csv", "receipts.csv"})
        self.assertEqual(CsvSnapshotManifestV1.from_json(manifest.to_json().encode()), manifest)

    def test_envelope_and_returned_views_own_mutable_inputs(self):
        original = manifest_payload()
        manifest = CsvSnapshotManifestV1(original)
        serialized = manifest.to_json()
        original["archive"]["request"]["series_ids"].append("UNRATE")
        manifest.to_dict()["declarations"][0]["series"] = "UNRATE"
        manifest.date_provenance["precision"] = "mutated"
        manifest.versions["normalizer"] = "mutated"
        with self.assertRaises(FrozenInstanceError):
            manifest.observations_file.byte_count = 0
        with self.assertRaises(FrozenInstanceError):
            manifest._model = None
        self.assertEqual(manifest.to_json(), serialized)

    def test_every_nested_manifest_object_forbids_unknown_fields(self):
        data = CsvSnapshotManifestV1(manifest_payload()).to_dict()
        paths = [(), ("archive",), ("archive", "request"), ("archive", "request", "options"), ("source",),
                 ("declarations", 0), ("versions",), ("date_provenance",), ("series_counts", 0),
                 ("series_counts", 0, "pages", 0), ("files",), ("files", "observations.csv"), ("files", "receipts.csv")]
        for path in paths:
            with self.subTest(path=path):
                self.assert_rejected(CsvSnapshotManifestV1, changed(data, (*path, "CSV_SECRET_CANARY"), "rejected"))

    def test_manifest_digests_types_and_nonfinite_are_strict(self):
        data = manifest_payload()
        paths = [("config_sha256",), ("resource_sha256",), ("source_code_sha256",), ("economic_content_sha256",),
                 ("acquisition_artifact_sha256",), ("declarations", 0, "declaration_sha256"), ("files", "observations.csv", "sha256")]
        for path in paths:
            for invalid in ("a" * 63, "A" * 64, "../CSV_SECRET_CANARY", None, True, 10, float("nan"), float("inf"), {}):
                with self.subTest(path=path, value=invalid):
                    self.assert_rejected(CsvSnapshotManifestV1, changed(data, path, invalid))

    def test_manifest_numeric_fields_reject_bool_float_string_null(self):
        data = CsvSnapshotManifestV1(manifest_payload()).to_dict()
        paths = [("archive", "raw_observation_count"), ("series_counts", 0, "observation_count"),
                 ("series_counts", 0, "metadata_receipt_count"), ("series_counts", 0, "pages", 0, "page_index"),
                 ("series_counts", 0, "pages", 0, "offset"), ("series_counts", 0, "pages", 0, "row_count"),
                 ("series_counts", 0, "pages", 0, "total_count"), ("files", "receipts.csv", "row_count"),
                 ("files", "observations.csv", "byte_count"), ("source", "output_type")]
        for path in paths:
            for invalid in (True, False, 1.0, "1", None, -1):
                with self.subTest(path=path, value=invalid):
                    self.assert_rejected(CsvSnapshotManifestV1, changed(data, path, invalid))

    def test_native_archive_and_version_meanings_are_fixed(self):
        data = CsvSnapshotManifestV1(manifest_payload()).to_dict()
        changes = [(('schema_id',), "new-version"), (("source", "units"), "pch"), (("source", "output_type"), 4),
                   (("source", "api_origin"), "https://CSV_SECRET_CANARY@example.com/fred"),
                   (("archive", "request", "realtime_start"), "2020-01-01"), (("source", "archive_mode"), "latest"),
                   (("versions", "normalizer"), "unknown"), (("date_provenance", "verified_source_release_timestamp"), "2024-02-13"),
                   (("date_provenance", "verified_source_release_timestamp_status"), "verified")]
        for path, value in changes:
            self.assert_rejected(CsvSnapshotManifestV1, changed(data, path, value))
        # The pre-existing accepted envelope still permits a bounded archive.
        request = AcquisitionRequestV1(request_payload() | {"realtime_start": "2020-01-01"})
        self.assertEqual(request.realtime_start, "2020-01-01")
        with self.assertRaisesRegex(ContractValidationError, "Invalid acquisition or archive contract\\."):
            AcquisitionRequestV1(None)

    def test_manifest_counts_and_order_are_internally_consistent(self):
        data = manifest_payload()
        changes = [(('declarations', 0, 'series'), "UNRATE"), (("series_counts", 0, "series"), "UNRATE"),
                   (("declarations",), []), (("series_counts",), []), (("series_counts", 0, "pages"), []),
                   (("archive", "raw_observation_count"), 2), (("files", "observations.csv", "row_count"), 2),
                   (("files", "receipts.csv", "row_count"), 3), (("series_counts", 0, "pages", 0, "offset"), 1),
                   (("series_counts", 0, "pages", 0, "page_index"), 1), (("series_counts", 0, "pages", 0, "total_count"), 2),
                   (("series_counts", 0, "pages", 0, "row_count"), 0)]
        for path, value in changes:
            with self.subTest(path=path):
                self.assert_rejected(CsvSnapshotManifestV1, changed(data, path, value))
        two = copy.deepcopy(data)
        two["archive"]["raw_observation_count"] = 2
        two["files"]["observations.csv"]["row_count"] = 2
        two["files"]["receipts.csv"]["row_count"] = 3
        two["series_counts"][0]["observation_count"] = 2
        two["series_counts"][0]["pages"] = [{"page_index": i, "offset": i, "row_count": 1, "total_count": 2} for i in (0, 1)]
        self.assertEqual(len(CsvSnapshotManifestV1(two).series_counts[0].pages), 2)

    def test_all_envelopes_reject_duplicate_json_and_unsafe_context(self):
        for cls, data in ((CsvSnapshotManifestV1, manifest_payload()), (CsvObservationV1, observation_payload()), (CsvReceiptV1, receipt_payload())):
            for invalid in ('{"x":{"CSV_SECRET_CANARY":1,"CSV_SECRET_CANARY":2}}', '{"x":NaN}', '{"x":1e999}',
                            '{"x":Infinity}', b'\xff', '{"CSV_SECRET_CANARY":', '[' * 80 + '0' + ']' * 80, 10):
                with self.subTest(cls=cls.__name__):
                    self.assert_rejected(cls, invalid, encoded=True)
            for invalid in (HostileObject(), NumericProtocol(), Decimal("1"), (data,), None, True):
                self.assert_rejected(cls, invalid)

    def test_dates_are_exact_strings_and_utc_is_explicit(self):
        for invalid in (True, None, "2024-02-30", "20240101", "2024-1-01", "2024-01-01T00:00:00Z", date(2024, 1, 1)):
            self.assert_rejected(CsvObservationV1, observation_payload() | {"date": invalid})
            self.assert_rejected(CsvSnapshotManifestV1, changed(manifest_payload(), ("archive", "request", "observation_start"), invalid))
        for invalid in ("2024-02-30T00:00:00Z", "2024-01-01T00:00:00", "2024-01-01T01:00:00+01:00",
                        "2024-01-01", "2024-01-01T00:00:00.1234567Z", datetime.now(timezone.utc), None, True):
            self.assert_rejected(CsvReceiptV1, receipt_payload() | {"retrieved_at_utc": invalid})
        self.assert_rejected(CsvObservationV1, observation_payload() | {"realtime_end": "2024-01-01"})
        self.assertEqual(CsvReceiptV1(receipt_payload() | {"retrieved_at_utc": "2026-09-12T12:00:01.1+00:00"}).to_reference().retrieved_at_utc,
                         "2026-09-12T12:00:01.100000Z")

    def test_raw_scalar_types_missing_and_roundtrip_are_lossless(self):
        for tag, value in (("str", "100.00"), ("str", "."), ("str", ""), ("int", 100), ("float", 100.0), ("float", -0.0), ("null", None)):
            payload = observation_payload() | {"raw_value_type": tag, "raw_value": value}
            boundary = CsvObservationV1(payload)
            raw = boundary.to_source().to_raw_observation()
            self.assertIs(type(raw["value"]), type(value))
            self.assertEqual(raw["value"], value)
            self.assertEqual(raw["realtime_end"], "9999-12-31")
            self.assertEqual(CsvObservationV1.from_json(boundary.to_json()), boundary)
            raw["value"] = "mutated"
            self.assertEqual(boundary.to_source().raw_value, value)
        for tag, value in (("bool", True), ("int", True), ("float", float("inf")), ("float", float("nan")),
                           ("int", 1.0), ("float", 1), ("null", ""), ("str", None), ("str", ["."])):
            self.assert_rejected(CsvObservationV1, observation_payload() | {"raw_value_type": tag, "raw_value": value})
        payload = observation_payload()
        del payload["raw_value"]
        self.assert_rejected(CsvObservationV1, payload)

    def test_receipt_request_has_exact_native_scope_and_no_api_key(self):
        data = receipt_payload()
        edits = [(('request_json', 'api_key'), "CSV_SECRET_CANARY"), (("request_json", "extra"), 1),
                 (("request_json", "series_id"), "UNRATE"), (("request_json", "output_type"), True),
                 (("request_json", "output_type"), 1.0), (("request_json", "limit"), True),
                 (("request_json", "offset"), 1.0), (("request_json", "realtime_start"), "2020-01-01"),
                 (("request_json", "observation_end"), "2020-01-01"), (("request_json", "file_type"), "xml"),
                 (("request_json", "sort_order"), "desc"), (("endpoint",), "series"), (("receipt_id",), "other"),
                 (("page_index",), True), (("status_code",), True), (("status_code",), 500), (("status_code",), 200.0),
                 (("entity_sha256",), None), (("body_kind",), "unavailable_legacy_json")]
        for path, value in edits:
            with self.subTest(path=path):
                self.assert_rejected(CsvReceiptV1, changed(data, path, value))
        for path, value in ((("page_index",), 1), (("endpoint",), "series/observations"), (("request_json", "limit"), 1)):
            self.assert_rejected(CsvReceiptV1, changed(receipt_payload(True), path, value))
        for field in ("entity_sha256", "status_code", "payload_json"):
            missing = receipt_payload(True)
            del missing[field]
            self.assert_rejected(CsvReceiptV1, missing)

    def test_payload_retains_typed_provider_fields_and_rejects_credential_shapes(self):
        for bad in ({"api_key": "CSV_SECRET_CANARY"}, {"headers": {}}, {"nested": [{"value": "secret=CSV_SECRET_CANARY"}]},
                    {"url": "https://CSV_SECRET_CANARY:pass@example.com/x"}, {"nested": {"access-token": "CSV_SECRET_CANARY"}},
                    {"rows": [float("nan")]}, {1: "bad key"}):
            self.assert_rejected(CsvReceiptV1, receipt_payload() | {"payload_json": bad})
        data = receipt_payload() | {"payload_json": {"new_provider_field": [True, 1, 1.0, None, "π"]}}
        receipt = CsvReceiptV1(data)
        self.assertEqual(receipt.to_reference().payload, data["payload_json"])
        self.assertEqual(CsvReceiptV1.from_json(receipt.to_json()), receipt)

    def test_local_body_availability_is_separate_and_truthful(self):
        exact = CsvReceiptV1(receipt_payload())
        for availability in ("not_checked", "raw_bytes_not_distributed", "available_unverified", "verified"):
            ref = exact.to_reference(local_body_availability=availability)
            self.assertEqual(ref.body_kind, "http_entity_bytes")
            self.assertEqual(ref.entity_sha256, "a" * 64)
            self.assertEqual(ref.local_body_availability, availability)
            self.assertNotIn("local_body_availability", exact.to_dict())
        with self.assertRaises(CsvContractValidationError):
            exact.to_reference(local_body_availability="not_applicable")
        for kind in ("unavailable_legacy_json", "withheld_sensitive_entity"):
            weak = CsvReceiptV1(receipt_payload(True) | {"body_kind": kind})
            ref = weak.to_reference(local_body_availability="not_applicable")
            self.assertIsNone(ref.entity_sha256)
            with self.assertRaises(CsvContractValidationError):
                weak.to_reference()

    def test_receipt_copies_inputs_and_each_public_json_view(self):
        data = receipt_payload()
        boundary = CsvReceiptV1(data)
        ref = boundary.to_reference()
        expected = ref.payload
        data["payload_json"]["observations"][0]["value"] = "changed"
        ref.payload["observations"][0]["value"] = "also changed"
        ref.request["series_id"] = "UNRATE"
        self.assertEqual(ref.payload, expected)
        self.assertEqual(ref.request["series_id"], "CPIAUCSL")
        self.assertEqual(boundary.to_reference().payload, expected)
        with self.assertRaises(FrozenInstanceError):
            ref.entity_sha256 = "f" * 64


class IdentityTests(OfflineTestCase):
    def test_independent_static_canonical_bytes_and_sha256_vectors(self):
        for record, project, digest, expected_bytes, expected_sha in (
            (economic(), economic_content_projection_v1, economic_content_sha256_v1, ECONOMIC_BYTES, ECONOMIC_SHA256),
            (acquisition(), acquisition_artifact_projection_v1, acquisition_artifact_sha256_v1, ACQUISITION_BYTES, ACQUISITION_SHA256),
            (derivation(), derivation_identity_projection_v1, derivation_identity_sha256_v1, DERIVATION_BYTES, DERIVATION_SHA256),
        ):
            self.assertEqual(hashlib.sha256(expected_bytes).hexdigest(), expected_sha)
            self.assertEqual(identity_bytes_v1(project(record)), expected_bytes)
            self.assertEqual(digest(record), expected_sha)

    def test_identical_refetch_changes_only_acquisition_identity(self):
        original = acquisition()
        later = replace(original, receipts=tuple(reference_with(r, retrieved_at_utc="2026-09-13T12:00:00Z") for r in original.receipts))
        self.assertNotEqual(acquisition_artifact_sha256_v1(original), acquisition_artifact_sha256_v1(later))
        self.assertEqual(economic_content_sha256_v1(economic()), ECONOMIC_SHA256)

    def test_changed_effective_availability_changes_content(self):
        original = economic()
        shifted = replace(original.observations[0], effective_available_at_utc="2024-02-15T00:00:00Z")
        self.assertNotEqual(economic_content_sha256_v1(replace(original, observations=(shifted,))), ECONOMIC_SHA256)

    def test_numeric_revision_changes_content_acquisition_and_derivation_only_content_reference(self):
        original_content = economic()
        original_row = original_content.observations[0]
        revised_row = replace(original_row, source=replace(original_row.source, raw_value="101.00"), native_value=101.0)
        revised_content = replace(original_content, observations=(revised_row,))
        original_acquisition = acquisition()
        original_receipt = original_acquisition.receipts[1]
        original_payload = original_receipt.payload
        revised_payload = copy.deepcopy(original_payload)
        revised_payload["observations"][0]["value"] = "101.00"
        # Self-contained response-body commitments, without asserting provider
        # authenticity or executing the future reader's body/payload check.
        original_receipt = reference_with(original_receipt, entity_sha256=hashlib.sha256(
            json.dumps(original_payload, sort_keys=True).encode()).hexdigest())
        revised_receipt = reference_with(original_receipt, payload=revised_payload, entity_sha256=hashlib.sha256(
            json.dumps(revised_payload, sort_keys=True).encode()).hexdigest())
        original_acquisition = replace(original_acquisition, receipts=(original_acquisition.receipts[0], original_receipt))
        revised_acquisition = replace(original_acquisition, receipts=(original_acquisition.receipts[0], revised_receipt))
        original_hash = economic_content_sha256_v1(original_content)
        revised_hash = economic_content_sha256_v1(revised_content)
        self.assertNotEqual(original_hash, revised_hash)
        self.assertNotEqual(acquisition_artifact_sha256_v1(original_acquisition), acquisition_artifact_sha256_v1(revised_acquisition))
        self.assertEqual(original_content.series, revised_content.series)
        self.assertEqual(replace(revised_row, source=original_row.source, native_value=original_row.native_value), original_row)
        self.assertEqual(original_receipt.retrieved_at_utc, revised_receipt.retrieved_at_utc)
        self.assertEqual(original_receipt.request, revised_receipt.request)
        before = replace(derivation(), economic_content_sha256=original_hash)
        after = replace(before, economic_content_sha256=revised_hash)
        before_projection = derivation_identity_projection_v1(before)
        after_projection = derivation_identity_projection_v1(after)
        self.assertEqual(before_projection | {"economic_content_sha256": revised_hash}, after_projection)
        self.assertNotEqual(derivation_identity_sha256_v1(before), derivation_identity_sha256_v1(after))

    def test_policy_change_changes_derivation_without_value_revision(self):
        original = derivation()
        for field in ("transform_sha256", "target_sha256", "timing_sha256", "source_policy_sha256", "config_sha256", "resource_sha256", "code_sha256", "environment_sha256", "economic_content_sha256"):
            self.assertNotEqual(derivation_identity_sha256_v1(replace(original, **{field: "f" * 64})), DERIVATION_SHA256)
        self.assertEqual(economic_content_sha256_v1(economic()), ECONOMIC_SHA256)
        self.assertNotIn("fit", derivation_identity_projection_v1(original))

    def test_storage_commitments_are_acyclic_and_not_integrity_proof(self):
        one = CsvSnapshotManifestV1(manifest_payload())
        two = CsvSnapshotManifestV1(changed(manifest_payload(), ("files", "observations.csv", "sha256"), "f" * 64))
        self.assertNotEqual(one.to_json(), two.to_json())
        self.assertEqual(one.economic_content_sha256, two.economic_content_sha256)
        self.assertEqual(one.acquisition_artifact_sha256, two.acquisition_artifact_sha256)
        self.assertEqual(acquisition_artifact_sha256_v1(acquisition()), ACQUISITION_SHA256)
        # Neither envelope reads files. Corrupt-storage rejection belongs to step 1.
        for forbidden in ("files", "manifest_sha256", "selector", "path", "local_body_availability"):
            self.assertNotIn(forbidden, ACQUISITION_BYTES.decode())

    def test_optional_original_bytes_never_change_historical_artifact(self):
        original = acquisition()
        for state in ("raw_bytes_not_distributed", "available_unverified", "verified"):
            changed_receipt = reference_with(original.receipts[1], local_body_availability=state)
            self.assertEqual(acquisition_artifact_sha256_v1(replace(original, receipts=(original.receipts[0], changed_receipt))), ACQUISITION_SHA256)
        weak = reference_with(original.receipts[1], body_kind="withheld_sensitive_entity", entity_sha256=None, local_body_availability="not_applicable")
        self.assertNotEqual(acquisition_artifact_sha256_v1(replace(original, receipts=(original.receipts[0], weak))), ACQUISITION_SHA256)

    def test_payload_type_and_byte_commitments_are_bound_without_claiming_link_verification(self):
        original = acquisition()
        values = []
        for value in (True, 1, 1.0):
            r = reference_with(original.receipts[1], payload={"value": value})
            values.append(acquisition_artifact_sha256_v1(replace(original, receipts=(original.receipts[0], r))))
        self.assertEqual(len(set(values)), 3)
        r = reference_with(original.receipts[1], entity_sha256="f" * 64)
        self.assertNotEqual(acquisition_artifact_sha256_v1(replace(original, receipts=(original.receipts[0], r))), ACQUISITION_SHA256)

    def test_acquisition_sort_order_is_explicit_not_csv_layout(self):
        original = acquisition()
        self.assertEqual(acquisition_artifact_sha256_v1(replace(original, receipts=tuple(reversed(original.receipts)))), ACQUISITION_SHA256)
        r = reference_with(original.receipts[1], receipt_id="CPIAUCSL:observations:1", page_index=1)
        ordered = replace(original, receipts=(*original.receipts, r))
        self.assertEqual(acquisition_artifact_sha256_v1(ordered), acquisition_artifact_sha256_v1(replace(ordered, receipts=tuple(reversed(ordered.receipts)))))
        request = AcquisitionRequestV1(request_payload() | {"series_ids": ["CPIAUCSL", "UNRATE"]})
        second = reference_with(original.receipts[0], receipt_id="UNRATE:metadata:0", series=SeriesId("UNRATE"), request={"series_id": "UNRATE", "file_type": "json"})
        record = replace(original, request=request, receipts=(*original.receipts, second))
        swapped = replace(record, request=AcquisitionRequestV1(request.to_dict() | {"series_ids": ["UNRATE", "CPIAUCSL"]}))
        self.assertNotEqual(acquisition_artifact_sha256_v1(record), acquisition_artifact_sha256_v1(swapped))

    def test_economic_raw_spelling_and_missing_storage_tags_do_not_change_content(self):
        original = economic()
        row = original.observations[0]
        for raw in ("100", "1e2", 100, 100.0):
            changed_row = replace(row, source=replace(row.source, raw_value=raw))
            self.assertEqual(economic_content_sha256_v1(replace(original, observations=(changed_row,))), ECONOMIC_SHA256)
        missing = [replace(row, source=replace(row.source, raw_value=value), native_value=None) for value in (None, ".")]
        self.assertEqual(economic_content_sha256_v1(replace(original, observations=(missing[0],))),
                         economic_content_sha256_v1(replace(original, observations=(missing[1],))))
        negative_zero = replace(row, source=replace(row.source, raw_value=-0.0), native_value=-0.0)
        positive_zero = replace(row, source=replace(row.source, raw_value=0), native_value=0)
        self.assertEqual(economic_content_sha256_v1(replace(original, observations=(negative_zero,))),
                         economic_content_sha256_v1(replace(original, observations=(positive_zero,))))

    def test_economic_order_is_canonical_but_metadata_and_versions_are_bound(self):
        original = economic()
        row = original.observations[0]
        second = replace(row, source=replace(row.source, series=SeriesId("UNRATE")))
        metadata = replace(original.series[0], series=SeriesId("UNRATE"))
        multi = replace(original, series=(*original.series, metadata), observations=(row, second))
        reverse = replace(multi, series=tuple(reversed(multi.series)), observations=(second, row))
        self.assertEqual(economic_content_sha256_v1(multi), economic_content_sha256_v1(reverse))
        for fields in ({"units": "Percent"}, {"seasonal_adjustment": "Not Seasonally Adjusted"}, {"period_policy": "month_end_sample"}):
            self.assertNotEqual(economic_content_sha256_v1(replace(original, series=(replace(original.series[0], **fields),))), ECONOMIC_SHA256)
        self.assertNotEqual(economic_content_sha256_v1(replace(original, observations=(replace(row, version="second"),))), ECONOMIC_SHA256)

    def test_identity_utc_equivalence_and_ordered_origins(self):
        row = economic().observations[0]
        equivalent = replace(row, effective_available_at_utc="2024-02-14T00:00:00.000000+00:00")
        self.assertEqual(economic_content_sha256_v1(replace(economic(), observations=(equivalent,))), ECONOMIC_SHA256)
        identity = replace(derivation(), origins_utc=("2024-02-14T00:00:00Z", "2024-02-15T00:00:00Z"))
        self.assertNotEqual(derivation_identity_sha256_v1(identity), derivation_identity_sha256_v1(replace(identity, origins_utc=tuple(reversed(identity.origins_utc)))))

    def test_projections_do_not_mutate_input_or_share_output_json(self):
        record = acquisition()
        output = acquisition_artifact_projection_v1(record)
        output["request"]["series_ids"].clear()
        output["receipts"][0]["payload"]["seriess"].clear()
        self.assertEqual(acquisition_artifact_sha256_v1(record), ACQUISITION_SHA256)
        content = economic_content_projection_v1(economic())
        content["series"][0]["units"] = "changed"
        self.assertEqual(economic_content_sha256_v1(economic()), ECONOMIC_SHA256)

    def test_economic_scalar_checks_reject_bool_nonfinite_bad_dates_duplicates(self):
        base = economic()
        row = base.observations[0]
        invalid_rows = [replace(row, native_value=value) for value in (True, float("nan"), float("inf"), 10**1000, None, "100")]
        invalid_rows += [replace(row, source=replace(row.source, raw_value=value)) for value in (True, [], float("inf"), None)]
        invalid_rows += [replace(row, **fields) for fields in ({"period_start": "2024-02-30"}, {"period_end": True}, {"version": ""},
            {"effective_available_at_utc": "2024-02-14T00:00:00"}, {"effective_available_at_utc": "2024-02-30T00:00:00Z"})]
        for bad in invalid_rows:
            with self.subTest(row=bad):
                with self.assertRaises(IdentityValidationError):
                    economic_content_sha256_v1(replace(base, observations=(bad,)))
        for bad in (replace(base, series=()), replace(base, series=(*base.series, *base.series)), replace(base, observations=(row, row)),
                    replace(base, series=(replace(base.series[0], native_cadence="X"),)),
                    replace(base, series=(replace(base.series[0], availability_convention="unknown"),)),
                    replace(base, series=(replace(base.series[0], series="invalid"),)),
                    replace(base, series=(replace(base.series[0], units="line\nbreak"),))):
            with self.assertRaises(IdentityValidationError):
                economic_content_sha256_v1(bad)

    def test_acquisition_rejects_invalid_record_roles_body_states_and_scalars(self):
        original = acquisition()
        row = original.receipts[1]
        invalid = [dict(page_index=-1), dict(page_index=True), dict(series=SeriesId("UNRATE")), dict(role="unknown"),
                   dict(receipt_id="wrong"), dict(endpoint="series"), dict(status_code=True), dict(status_code=400),
                   dict(entity_sha256=None), dict(entity_sha256="bad"), dict(local_body_availability="not_applicable"),
                   dict(body_kind="unknown"), dict(body_kind="unavailable_legacy_json"),
                   dict(body_kind="withheld_sensitive_entity", entity_sha256=None), dict(retrieved_at_utc="unknown")]
        for fields in invalid:
            with self.subTest(fields=fields):
                with self.assertRaises(IdentityValidationError):
                    acquisition_artifact_sha256_v1(replace(original, receipts=(original.receipts[0], reference_with(row, **fields))))
        bad_meta = reference_with(original.receipts[0], page_index=1, receipt_id="CPIAUCSL:metadata:1")
        for bad in (replace(original, receipts=(bad_meta,)), replace(original, receipts=(row, row)),
                    replace(original, source=replace(original.source, output_type=True)), replace(original, source=replace(original.source, provider="other"))):
            with self.assertRaises(IdentityValidationError):
                acquisition_artifact_sha256_v1(bad)
        with self.assertRaises(IdentityValidationError):
            reference_with(row, payload=[])

    def test_derivation_rejects_bad_references_and_duplicate_scopes(self):
        for fields in (dict(config_sha256="BAD"), dict(ordered_panel=()), dict(ordered_panel=(SeriesId("CPIAUCSL"),) * 2),
                       dict(origins_utc=("2024-02-14T00:00:00Z",) * 2), dict(origins_utc=("2024-02-14T00:00:00-00:00",)),
                       dict(origins_utc=(True,)), dict(ordered_panel=(True,))):
            with self.assertRaises(IdentityValidationError):
                derivation_identity_sha256_v1(replace(derivation(), **fields))

    def test_generic_identity_json_is_finite_and_type_preserving(self):
        self.assertEqual(identity_bytes_v1({"π": [True, 1, 1.0, None]}), b'{"\\u03c0":[true,1,1.0,null]}')
        for bad in ({"value": float("nan")}, {"value": NumericProtocol()}, {1: "bad key"}):
            with self.assertRaises(JSONValueError):
                identity_bytes_v1(bad)

    def test_declaration_reference_uses_existing_validated_semantics(self):
        # No config/event validation is invented at this projection boundary.
        declaration = {"id": "CPIAUCSL", "native_cadence": "M", "units": "Index", "seasonal_adjustment": "Seasonally Adjusted",
                       "period_policy": "calendar_month", "availability_convention": "alfred_realtime_start_next_day_utc"}
        self.assertEqual(SourceMetadataV1.from_declaration(declaration), economic().series[0])
        expected = b'{"declaration":{"availability_convention":"alfred_realtime_start_next_day_utc","id":"CPIAUCSL","native_cadence":"M","period_policy":"calendar_month","seasonal_adjustment":"Seasonally Adjusted","units":"Index"},"schema_id":"abacus-declaration-reference-v1"}'
        self.assertEqual(declaration_sha256_v1(declaration), hashlib.sha256(expected).hexdigest())
        self.assertEqual(declaration_sha256_v1(dict(reversed(list(declaration.items())))), declaration_sha256_v1(declaration))


class PublicTypingTests(unittest.TestCase):
    def test_positive_consumer_and_exact_negative_diagnostics(self):
        positive = '''from typing import assert_type
from abacus_core.contracts import CsvSnapshotManifestV1, CsvObservationV1, CsvReceiptV1, CsvSeriesCountV1
from abacus_core.provenance import EconomicContentV1, EconomicObservationV1, ReceiptReferenceV1, SourceObservationV1, DerivationIdentityV1, economic_content_projection_v1, acquisition_artifact_sha256_v1, AcquisitionArtifactV1
from abacus_core.types import JSONValue, SeriesId
def use(manifest: CsvSnapshotManifestV1, observation: CsvObservationV1, receipt: CsvReceiptV1, content: EconomicContentV1, artifact: AcquisitionArtifactV1) -> None:
    assert_type(manifest.series_counts, tuple[CsvSeriesCountV1, ...])
    assert_type(manifest.request.series_ids, tuple[SeriesId, ...])
    assert_type(observation.to_source(), SourceObservationV1)
    assert_type(receipt.to_reference(), ReceiptReferenceV1)
    assert_type(receipt.to_reference().payload, dict[str, JSONValue])
    assert_type(economic_content_projection_v1(content), dict[str, JSONValue])
    assert_type(acquisition_artifact_sha256_v1(artifact), str)
'''
        negative = '''from abacus_core.provenance import EconomicContentV1, economic_content_sha256_v1
from abacus_core.contracts import CsvReceiptV1
def bad(receipt: CsvReceiptV1) -> None:
    receipt.to_reference(local_body_availability="legacy")
    economic_content_sha256_v1({})
    EconomicContentV1(series=[], observations=())
'''
        root = Path(__file__).resolve().parents[2]
        with tempfile.TemporaryDirectory(prefix="abacus-csv-contracts-types-", dir="/tmp") as temporary:
            folder = Path(temporary)
            for name, code in (("positive", positive), ("negative", negative)):
                path = folder / f"{name}.py"
                path.write_text(code)
                # This consumer does not exercise every project module override.
                process = subprocess.run([sys.executable, "-B", "-m", "mypy", "--strict", "--no-error-summary", "--no-pretty",
                    "--no-warn-unused-configs",
                    "--cache-dir", str(shared_mypy_cache_dir()), "--config-file", str(root / "pyproject.toml"), str(path)],
                    cwd=folder, capture_output=True, text=True, timeout=60, env={}, check=False)
                self.assertEqual(process.stderr, "")
                if name == "positive":
                    self.assertEqual((process.returncode, process.stdout), (0, ""))
                else:
                    self.assertEqual(process.returncode, 1, process.stdout)
                    self.assertEqual(process.stdout.replace(str(path), "negative.py"),
                        'negative.py:4: error: Argument "local_body_availability" to "to_reference" of "CsvReceiptV1" has incompatible type "Literal[\'legacy\']"; expected "Literal[\'not_checked\', \'raw_bytes_not_distributed\', \'available_unverified\', \'verified\', \'not_applicable\']"  [arg-type]\n'
                        'negative.py:5: error: Argument 1 to "economic_content_sha256_v1" has incompatible type "dict[Never, Never]"; expected "EconomicContentV1"  [arg-type]\n'
                        'negative.py:6: error: Argument "series" to "EconomicContentV1" has incompatible type "list[Never]"; expected "tuple[SourceMetadataV1, ...]"  [arg-type]\n')


if __name__ == "__main__":
    unittest.main()
