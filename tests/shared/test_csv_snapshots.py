"""Independent CSV fixtures and offline source-reader boundary checks.

Fixture bytes use stdlib csv/json, hand-declared full envelopes and independent
identity projections. No production serializer, projection, reader or future
writer supplies expected fixture hashes. Config declarations use the existing
synthetic-evidence fixture; provider histories below are wholly synthetic.
"""
from __future__ import annotations

import copy
import csv
import hashlib
import io
import json
import os
import subprocess
import sys
import tempfile
import traceback
import unittest
from dataclasses import FrozenInstanceError
from datetime import date, timedelta
from pathlib import Path
from unittest.mock import patch

import pandas as pd

from abacus_core import temporal
from abacus_core.cache import ReadLimits, Snapshot, SnapshotAbsent, SnapshotError, SnapshotExpectations, SnapshotStore
from abacus_core.contracts import AcquisitionRequestV1
from test_foundations import OfflineTestCase
from test_series import fixture as config_fixture
from _mypy_cache import shared_mypy_cache_dir


SELECTION = ("schema_id", "snapshot_id", "manifest_sha256")
MANIFEST = ("schema_id", "manifest_json")
OBSERVATIONS = ("series", "date", "realtime_start", "realtime_end", "raw_value_type", "raw_value")
RECEIPTS = ("receipt_id", "series", "role", "page_index", "endpoint", "request_json", "retrieved_at_utc",
            "status_code", "body_kind", "entity_sha256", "payload_json")
SOURCE = {"provider": "ALFRED", "api_origin": "https://api.stlouisfed.org/fred", "metadata_endpoint": "series",
          "observations_endpoint": "series/observations", "output_type": 1, "units": "lin", "archive_mode": "full_vintage",
          "value_semantics": "native_untransformed"}
VERSIONS = {"serializer": "abacus-csv-utf8-lf-v1", "normalizer": "abacus-alfred-normalizer-v1",
            "observations": "abacus-csv-observations-v1", "receipts": "abacus-csv-receipts-v1",
            "selection": "abacus-csv-selection-v1"}
DATE_PROVENANCE = {"raw_realtime_start_source": "ALFRED date-only realtime_start", "precision": "day",
    "known_at_policy": "realtime_start + 1 calendar day at 00:00 UTC", "verified_source_release_timestamp": None,
    "verified_source_release_timestamp_status": "absent_unverified",
    "scoring_truth_policy": "earliest supplied archive, not certified original release"}
INTERVALS = {("CPIAUCSL", "2020-01-01"): ("2020-01-01", "2020-01-31"),
             ("CPIAUCSL", "2020-02-01"): ("2020-02-01", "2020-02-29"),
             ("CPIAUCSL", "2020-03-01"): ("2020-03-01", "2020-03-31"),
             ("UNRATE", "2020-01-01"): ("2020-01-01", "2020-01-31"),
             ("DCOILWTICO", "2020-01-15"): ("2020-01-15", "2020-01-15"),
             ("ICSA", "2020-01-11"): ("2020-01-05", "2020-01-11"),
             ("GDPC1", "2020-01-01"): ("2020-01-01", "2020-03-31")}
GOLDENS = {
    "model_v1": ("97ec37b6027ee20c9a6996f1331fe32d52c7842485f7ff2417fc92a613159785",
                 "604ca438ddaa6daeaeabcbb3964183d601418122d2e8b3b3a698c8bdc6f4fb39"),
    "cadence_probes": ("b6397f2b3cb5da6e055d277b9bbd1d9d43b1649c71d553a2aa27f7293033c01f",
                       "7d63fdd091d01f32ef519f3c864e309ac5025578a00b750d6ee8359d268a2df3"),
}


def jc(value):
    return json.dumps(value, ensure_ascii=True, allow_nan=False, sort_keys=True, separators=(",", ":"))


def sha(data):
    return hashlib.sha256(data).hexdigest()


def wire(columns, rows):
    out = io.StringIO(newline="")
    writer = csv.writer(out, quoting=csv.QUOTE_ALL, lineterminator="\n")
    writer.writerow(columns)
    writer.writerows(rows)
    return out.getvalue().encode("utf-8")


def raw(day, start, value, end="9999-12-31"):
    return {"date": day, "realtime_start": start, "realtime_end": end, "value": value}


def source_fixture_rows():
    return {
        "CPIAUCSL": [raw("2020-01-01", "2020-02-01", ".", "2020-02-09"),
                    raw("2020-01-01", "2020-02-10", "100.00", "2020-03-09"),
                    raw("2020-01-01", "2020-03-10", 101),
                    raw("2020-02-01", "2020-03-01", None, "2020-03-09"),
                    raw("2020-02-01", "2020-03-10", 102.5)],
        "UNRATE": [raw("2020-01-01", "2020-02-07", 3.5)],
        "DCOILWTICO": [raw("2020-01-15", "2020-01-16", "-2.50")],
        "ICSA": [raw("2020-01-11", "2020-01-16", 200)],
        "GDPC1": [raw("2020-01-01", "2020-04-30", 10000.0)],
    }


def withdrawal_fixture_rows():
    rows = source_fixture_rows()
    rows["CPIAUCSL"] = [
        raw("2020-01-01", "2020-02-10", "100.00", "2020-03-09"),
        raw("2020-01-01", "2020-03-10", ".", "2020-04-09"),
        raw("2020-01-01", "2020-04-10", 101),
        raw("2020-02-01", "2020-03-01", None, "2020-03-09"),
        raw("2020-02-01", "2020-03-10", 102.5),
    ]
    return rows


def terminal_withdrawal_fixture_rows():
    rows = source_fixture_rows()
    rows["CPIAUCSL"] = [
        raw("2020-01-01", "2020-02-10", "100.00", "2020-03-09"),
        raw("2020-01-01", "2020-03-10", "."),
    ]
    return rows


def mid_history_withdrawal_fixture_rows():
    rows = source_fixture_rows()
    rows["CPIAUCSL"] = [
        raw("2020-01-01", "2020-02-10", "100.00"),
        raw("2020-02-01", "2020-03-10", "120.00", "2020-04-09"),
        raw("2020-02-01", "2020-04-10", "."),
        raw("2020-03-01", "2020-03-10", "130.00"),
    ]
    return rows


class Fixture:
    def __init__(self, purpose="model_v1", *, source_rows=None, options=None):
        self.registry, self.contract, self.documents = config_fixture()
        self.purpose = purpose
        ids = self.contract["selection"][purpose]
        self.declarations = [next(row for row in self.registry["series"] if row["id"] == sid) for sid in ids]
        self.request = {"schema_id": "abacus-acquisition-request-v1", "provider": "ALFRED", "purpose": purpose,
            "series_ids": ids[:], "observation_start": "2020-01-01", "observation_end": "2020-12-31",
            "realtime_start": "1776-07-04", "realtime_end": "9999-12-31",
            "options": options or {"timeout": 30.0, "retries": 2, "page_limit": 2}}
        self.resources = sha(jc(self.documents).encode())  # explicit fixture resource convention
        self.rows = source_fixture_rows() if source_rows is None else source_rows
        self.observations = []
        self.receipts = []
        self.counts = []
        self.bodies = {}
        for declaration in self.declarations:
            sid = declaration["id"]
            observations = self.rows[sid]
            for row in observations:
                value = row["value"]
                self.observations.append([sid, row["date"], row["realtime_start"], row["realtime_end"],
                    "null" if value is None else type(value).__name__, "" if value is None else str(value)])
            metadata = {"seriess": [{"id": sid, "frequency": declaration["provider_frequency"],
                "frequency_short": declaration["native_cadence"], "units": declaration["units"],
                "seasonal_adjustment": declaration["seasonal_adjustment"], "title": 'Fixture café, "literal"',
                "extra": {"flag": True, "number": 1.0}}]}
            self.add_receipt(sid, "metadata", 0, {"series_id": sid, "file_type": "json"}, metadata)
            pages = []
            limit = self.request["options"]["page_limit"]
            for index, offset in enumerate(range(0, max(1, len(observations)), limit)):
                page = observations[offset:offset + limit]
                parameters = {"series_id": sid, "file_type": "json", "observation_start": "2020-01-01",
                    "observation_end": "2020-12-31", "realtime_start": "1776-07-04", "realtime_end": "9999-12-31",
                    "output_type": 1, "limit": limit, "offset": offset, "sort_order": "asc"}
                payload = {"count": len(observations), "offset": offset, "limit": limit, "observations": copy.deepcopy(page)}
                self.add_receipt(sid, "observations", index, parameters, payload)
                pages.append({"page_index": index, "offset": offset, "row_count": len(page), "total_count": len(observations)})
            self.counts.append({"series": sid, "metadata_receipt_count": 1, "observation_count": len(observations), "pages": pages})
        self.economic = self.economic_projection()
        # None of these three fingerprints calls production identity functions.
        self.manifest = {"schema_id": "abacus-csv-snapshot-manifest-v1", "archive": {
            "schema_id": "abacus-archive-manifest-v1", "request": copy.deepcopy(self.request),
            "retrieved_at_utc": self.receipts[-1]["retrieved_at_utc"].replace(".000000Z", "Z"), "raw_observation_count": len(self.observations),
            "availability_convention": "alfred_realtime_start_next_day_utc"}, "source": copy.deepcopy(SOURCE),
            "declarations": [{"series": d["id"], "declaration_sha256": sha(jc({
                "schema_id": "abacus-declaration-reference-v1", "declaration": d}).encode())} for d in self.declarations],
            "config_sha256": sha(json.dumps({"registry": self.registry, "contract": self.contract},
                ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()),
            "resource_sha256": self.resources, "source_code_sha256": "7" * 64,
            "versions": copy.deepcopy(VERSIONS), "date_provenance": copy.deepcopy(DATE_PROVENANCE),
            "series_counts": self.counts, "files": {}, "economic_content_sha256": sha(jc(self.economic).encode()),
            "acquisition_artifact_sha256": self.acquisition_digest()}

    def add_receipt(self, sid, role, index, request, payload):
        timestamp = f"2026-09-12T12:00:{len(self.receipts):02d}.000000Z"
        body = (" \n" + json.dumps(payload, ensure_ascii=False, indent=2) + "\n").encode()
        digest = sha(body)
        self.bodies[digest] = body
        self.receipts.append({"receipt_id": f"{sid}:{role}:{index}", "series": sid, "role": role, "page_index": index,
            "endpoint": "series" if role == "metadata" else "series/observations", "request_json": request,
            "retrieved_at_utc": timestamp, "status_code": 200, "body_kind": "http_entity_bytes",
            "entity_sha256": digest, "payload_json": payload})

    def economic_projection(self):
        metadata, observations = [], []
        for d in self.declarations:
            metadata.append({"series": d["id"], **{key: d[key] for key in (
                "native_cadence", "units", "seasonal_adjustment", "period_policy", "availability_convention")}})
            for row in self.rows[d["id"]]:
                begin, end = INTERVALS[d["id"], row["date"]]
                missing = row["value"] is None or row["value"] == "."
                observations.append({"series": d["id"], "raw_date": row["date"], "realtime_start": row["realtime_start"],
                    "realtime_end": row["realtime_end"], "period_start": begin, "period_end": end,
                    "version": row["realtime_start"], "effective_available_at_utc":
                        (date.fromisoformat(row["realtime_start"]) + timedelta(days=1)).isoformat() + "T00:00:00.000000Z",
                    "missing": missing, "native_value_binary64": None if missing else float(row["value"]).hex()})
        return {"schema_id": "abacus-economic-content-v1", "provider": "ALFRED", "interval_bounds": "inclusive_dates",
                "time_scale": "UTC", "series": sorted(metadata, key=lambda row: row["series"]),
                "observations": sorted(observations, key=jc)}

    def acquisition_digest(self):
        refs = []
        for receipt in self.receipts:
            refs.append({("request" if key == "request_json" else "payload" if key == "payload_json" else key): value
                         for key, value in receipt.items()})
        order = {sid: i for i, sid in enumerate(self.request["series_ids"])}
        refs.sort(key=lambda r: (order.get(r["series"], 99), r["role"] != "metadata", r["page_index"]))
        return sha(jc({"schema_id": "abacus-acquisition-artifact-v1", "request": self.request, "source": SOURCE,
                       "receipts": refs}).encode())

    def expectations(self):
        return SnapshotExpectations(request=AcquisitionRequestV1(self.request), registry=self.registry, contract=self.contract,
                                    evidence_documents=self.documents, resource_sha256=self.resources)

    def write(self, root, *, observations_bytes=None, receipts_bytes=None, body=False, rehash=True):
        """Test-only serialization; negative tests can recompute outer commitments."""
        if rehash:
            self.manifest["acquisition_artifact_sha256"] = self.acquisition_digest()
        sid = self.manifest["acquisition_artifact_sha256"]
        path = root / "alfred" / self.purpose / "snapshots" / sid
        path.mkdir(parents=True, exist_ok=True)
        observations = wire(OBSERVATIONS, self.observations) if observations_bytes is None else observations_bytes
        receipts = wire(RECEIPTS, [[jc(r[key]) if key in ("request_json", "payload_json") else
            "" if r[key] is None else str(r[key]) for key in RECEIPTS] for r in self.receipts]) if receipts_bytes is None else receipts_bytes
        for name, data, count in (("observations.csv", observations, len(self.observations)), ("receipts.csv", receipts, len(self.receipts))):
            (path / name).write_bytes(data)
            self.manifest["files"][name] = {"sha256": sha(data), "byte_count": len(data), "row_count": count}
        manifest = wire(MANIFEST, [[self.manifest["schema_id"], jc(self.manifest)]])
        (path / "manifest.csv").write_bytes(manifest)
        (root / "alfred" / self.purpose / "selection.csv").write_bytes(wire(SELECTION, [["abacus-csv-selection-v1", sid, sha(manifest)]]))
        if body:
            raw_root = root / "_raw" / "alfred"
            raw_root.mkdir(parents=True, exist_ok=True)
            for digest, data in self.bodies.items():
                (raw_root / (digest + ".body")).write_bytes(data)
        return path


class SnapshotReaderTests(OfflineTestCase):
    def setUp(self):
        super().setUp()
        temporary = tempfile.TemporaryDirectory(prefix="abacus-csv-reader-", dir="/tmp")
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()
        for target in ("abacus_core.alfred._read_fred_key", "abacus_core.alfred.AlfredClient",
                       "abacus_core.alfred._fetch_json", "abacus_core.transport.RequestsTransport"):
            guard = patch(target, side_effect=AssertionError("reader attempted acquisition"))
            mock = guard.start()
            self.addCleanup(guard.stop)
            self.addCleanup(mock.assert_not_called)

    def load(self, fixture, *, root=None, **kwargs):
        return SnapshotStore(root or self.root).read(fixture.purpose, expectations=fixture.expectations(), **kwargs)

    def rejected(self, call, code=None, role=None):
        try:
            call()
        except SnapshotError as error:
            if code:
                self.assertEqual(error.code, code)
            if role:
                self.assertEqual(error.role, role)
            self.assertEqual(error.errors(), [{"code": error.code, "role": error.role}])
            self.assertEqual(error.args, (f"CSV snapshot: {error.code} ({error.role}).",))
            self.assertIsNone(error.__context__)
            self.assertIsNone(error.__cause__)
            self.assertNotIn("PRIVATE_CELL", str(error))
            self.assertNotIn("PRIVATE_CELL", "".join(traceback.format_exception(error)))
            return
        self.fail("invalid source did not raise SnapshotError")

    def case(self, index):
        path = self.root / str(index)
        path.mkdir()
        return path

    def test_independent_monthly_multivintage_missing_pages_and_offline_asof(self):
        fixture = Fixture()
        fixture.write(self.root)
        result = self.load(fixture)
        self.assertIsInstance(result, Snapshot)
        self.assertEqual(result.state, "complete_compatible")
        self.assertEqual(result.snapshot_id, fixture.acquisition_digest())
        self.assertEqual(result.economic_content_sha256, sha(jc(fixture.economic).encode()))
        self.assertEqual((result.economic_content_sha256, result.snapshot_id), GOLDENS[fixture.purpose])
        self.assertEqual(len(result.raw_observations), 6)
        self.assertEqual([row["value"] for row in result.raw_missing_observations], [".", None])
        self.assertEqual(result.events.value.tolist(), [100., 101., 102.5, 3.5])
        self.assertEqual(result.events_asof("2020-03-10").value.tolist(), [100., 3.5])
        self.assertEqual(result.events_asof("2020-03-11T00:00:00Z").value.tolist(), [101., 102.5, 3.5])
        self.assertEqual(result.events_asof("2020-01-01").shape[0], 0)
        self.assertEqual([type(row["value"]) for row in result.raw_observations], [str, str, int, type(None), float, float])
        self.assertTrue(all(row["realtime_end"] == "9999-12-31" for row in result.raw_observations if row["value"] in (101, 102.5, 3.5)))
        self.assertEqual(result.manifest.archive.retrieved_at_utc.isoformat(), "2026-09-12T12:00:05+00:00")
        self.assertEqual(result.provenance["date_provenance"], DATE_PROVENANCE)
        self.assertTrue(all(r.body_kind == "http_entity_bytes" and r.local_body_availability == "raw_bytes_not_distributed"
                            and r.entity_sha256 for r in result.receipts))
        self.assertFalse(hasattr(result.receipts[0], "entity_bytes"))

    def test_cache_round_trip_rehydrates_sidecar_for_detached_asof_views(self):
        fixture = Fixture(source_rows=withdrawal_fixture_rows())
        fixture.write(self.root)
        result = self.load(fixture)

        events = result.events
        sidecar = events.attrs[temporal.TEMPORAL_SIDECAR_ATTR]
        self.assertEqual(sidecar.payload["raw_missing_observations"][0]["value"], ".")
        json.dumps(events.attrs, allow_nan=False)

        def values(origin):
            snapshot = result.events_asof(origin)
            return snapshot.loc[
                (snapshot.series == "CPIAUCSL")
                & (snapshot.period_start == pd.Timestamp("2020-01-01")), "value"].tolist()

        self.assertEqual(values("2020-03-10"), [100.])
        self.assertEqual(values("2020-03-11"), [])
        self.assertEqual(values("2020-04-10"), [])
        self.assertEqual(values("2020-04-11"), [101.])

        detached = events.loc[
            (events.series == "CPIAUCSL")
            & (events.period_start == pd.Timestamp("2020-01-01"))].copy()
        self.assertTrue(temporal.events_asof(detached, "2020-03-11").empty)
        with patch.object(temporal, "events_asof", wraps=temporal.events_asof) as shared_selector:
            result.events_asof("2020-03-11")
        self.assertEqual(shared_selector.call_count, 1)
        sidecar.payload["raw_missing_observations"][0]["value"] = "changed"
        self.assertEqual(result.events.attrs[temporal.TEMPORAL_SIDECAR_ATTR].payload[
            "raw_missing_observations"][0]["value"], ".")

    def test_daily_weekly_quarterly_native_intervals_and_static_identities(self):
        fixture = Fixture("cadence_probes")
        fixture.write(self.root, body=True)
        result = self.load(fixture)
        by_series = {row.source.series: row for row in result.economic_content.observations}
        for sid in ("DCOILWTICO", "ICSA", "GDPC1"):
            row = by_series[sid]
            self.assertEqual((row.period_start, row.period_end), INTERVALS[sid, row.source.date])
        self.assertEqual(result.events_asof("2020-04-30").series.tolist(), ["DCOILWTICO", "ICSA"])
        self.assertEqual(result.events_asof("2020-05-01").series.tolist(), ["DCOILWTICO", "GDPC1", "ICSA"])
        self.assertTrue(all(r.local_body_availability == "verified" for r in result.receipts))
        self.assertEqual(result.economic_content_sha256, sha(jc(fixture.economic).encode()))
        self.assertEqual(result.snapshot_id, fixture.acquisition_digest())
        self.assertEqual((result.economic_content_sha256, result.snapshot_id), GOLDENS[fixture.purpose])

    def test_detached_copy_ownership_and_read_never_changes_files(self):
        fixture = Fixture()
        fixture.write(self.root, body=True)
        expected = fixture.expectations()
        fixture.registry["series"][0]["notes"] = "caller edit"
        expected.declarations[0]["notes"] = "view edit"
        files = {p: p.read_bytes() for p in self.root.rglob("*") if p.is_file()}
        result = SnapshotStore(self.root).read("model_v1", expectations=expected)
        events = result.events
        events.iloc[0, events.columns.get_loc("value")] = 999
        events.attrs["raw_observations"][0]["value"] = "changed"
        result.raw_observations[0]["value"] = "changed"
        result.raw_missing_observations[0]["value"] = "changed"
        result.receipts[0].payload["seriess"].clear()
        result.receipts[0].request.clear()
        result.provenance.clear()
        result.manifest.to_dict().clear()
        self.assertEqual(result.events.value.iloc[0], 100.)
        self.assertEqual(result.raw_observations[0]["value"], ".")
        self.assertEqual(len(result.receipts[0].payload["seriess"]), 1)
        with self.assertRaises(FrozenInstanceError):
            result.economic_content.observations[0].native_value = 12.
        again = SnapshotStore(self.root).read("model_v1", expectations=expected)
        pd.testing.assert_frame_equal(again.events, result.events)
        self.assertEqual(files, {p: p.read_bytes() for p in self.root.rglob("*") if p.is_file()})

    def test_present_original_bytes_are_not_reencoded_and_missing_bodies_do_not_change_identity(self):
        fixture = Fixture()
        fixture.write(self.root)
        absent = self.load(fixture)
        fixture.write(self.root, body=True)
        present = self.load(fixture)
        self.assertEqual(absent.snapshot_id, present.snapshot_id)
        self.assertEqual(absent.economic_content_sha256, present.economic_content_sha256)
        self.assertNotEqual(fixture.bodies[fixture.receipts[0]["entity_sha256"]], jc(fixture.receipts[0]["payload_json"]).encode())
        self.assertEqual(present.receipts[0].local_body_availability, "verified")

    def test_legacy_and_withheld_are_never_upgraded(self):
        fixture = Fixture()
        for i, kind in enumerate(("unavailable_legacy_json", "withheld_sensitive_entity")):
            fixture.receipts[i].update(body_kind=kind, entity_sha256=None, status_code=None)
        fixture.write(self.root, body=True)
        result = self.load(fixture)
        for row in result.receipts[:2]:
            self.assertEqual(row.local_body_availability, "not_applicable")
            self.assertIsNone(row.entity_sha256)

    def test_purpose_absent_and_literally_empty_only(self):
        store = SnapshotStore(self.root / "absent")
        result = store.read("model_v1", expectations=None)
        self.assertEqual(result, SnapshotAbsent("model_v1"))
        self.assertFalse(store.root.exists())
        (self.root / "alfred/model_v1").mkdir(parents=True)
        self.assertEqual(SnapshotStore(self.root).read("model_v1", expectations=None).state, "absent")
        self.assertIsInstance(SnapshotStore(self.root).inspect_manifest("cadence_probes"), SnapshotAbsent)

    def test_orphan_staging_empty_snapshots_and_pending_selection_never_absence(self):
        for name in (".staging", "snapshots", "selection.csv", "selection.csv.pending", "PRIVATE_CELL"):
            with self.subTest(name=name):
                root = self.case(name)
                purpose = root / "alfred/model_v1"
                purpose.mkdir(parents=True)
                (purpose / name).mkdir()
                self.rejected(lambda: SnapshotStore(root).read("model_v1", expectations=None), "ORPHANED_STORE", "purpose")

    def test_companion_coordination_does_not_orphan_model_v1(self):
        fixture = Fixture()
        fixture.write(self.root)
        coordination = self.root / "alfred" / ".writer"
        coordination.mkdir(parents=True)
        (coordination / "qualification_companions.lock").touch()
        (coordination / "qualification_companions.pending").mkdir()

        result = self.load(fixture)

        self.assertIsInstance(result, Snapshot)
        self.assertEqual(result.snapshot_id, fixture.acquisition_digest())

    def test_companion_purpose_cannot_be_read_as_v1(self):
        with self.assertRaises(SnapshotError) as caught:
            SnapshotStore(self.root).read("qualification_companions", expectations=None)
        self.assertEqual((caught.exception.code, caught.exception.role),
                         ("INCOMPATIBLE_SCOPE", "purpose"))

    def test_missing_pinned_history_is_not_absence_even_with_no_resources(self):
        for root in (self.root, self.root / "absent"):
            self.rejected(lambda: SnapshotStore(root).read("model_v1", expectations=None, snapshot_id="1" * 64),
                          "PINNED_SNAPSHOT_MISSING", "snapshot")

    def test_pinned_historical_scope_ignores_current_selector_and_requires_its_resources(self):
        historical = Fixture()
        path = historical.write(self.root)
        original_id = path.name
        current = Fixture(options={"timeout": 31.0, "retries": 2, "page_limit": 2})
        current.write(self.root)
        self.assertNotEqual(current.acquisition_digest(), original_id)
        store = SnapshotStore(self.root)
        envelope = store.inspect_manifest("model_v1", snapshot_id=original_id)
        self.assertEqual(envelope.request.options.timeout, 30.)
        self.rejected(lambda: store.read("model_v1", expectations=None, snapshot_id=original_id),
                      "UNSUPPORTED_HISTORICAL_RESOURCES", "resources")
        self.rejected(lambda: store.read("model_v1", expectations=current.expectations(), snapshot_id=original_id),
                      "INCOMPATIBLE_SCOPE")
        self.assertEqual(store.read("model_v1", expectations=historical.expectations(), snapshot_id=original_id).snapshot_id, original_id)
        (self.root / "alfred/model_v1/selection.csv").write_bytes(b"PRIVATE_CELL")
        self.assertEqual(store.read("model_v1", expectations=historical.expectations(), snapshot_id=original_id).snapshot_id, original_id)
        self.rejected(lambda: store.read("model_v1", expectations=current.expectations()), "INVALID_CSV")

    def test_all_missing_series_have_honest_raw_and_finite_counts(self):
        for all_missing in (False, True):
            rows = source_fixture_rows()
            rows["UNRATE"] = [raw("2020-01-01", "2020-02-07", ".")]
            if all_missing:
                rows["CPIAUCSL"] = [raw("2020-01-01", "2020-02-10", None)]
            fixture = Fixture(source_rows=rows)
            root = self.case(str(all_missing))
            fixture.write(root)
            result = self.load(fixture, root=root)
            self.assertEqual(sum(row["series"] == "UNRATE" for row in result.raw_observations), 1)
            self.assertEqual(sum(row["series"] == "UNRATE" for row in result.raw_missing_observations), 1)
            self.assertNotIn("UNRATE", result.events.series.tolist())
            if all_missing:
                self.assertTrue(result.events.empty)
                self.assertEqual(len(result.raw_missing_observations), 2)
                self.assertTrue(result.events_asof("2021-01-01").empty)

    def test_zero_raw_series_is_recorded_and_never_claimed_usable(self):
        rows = source_fixture_rows()
        rows["UNRATE"] = []
        fixture = Fixture(source_rows=rows)
        fixture.write(self.root)
        result = self.load(fixture)
        self.assertEqual(result.manifest.series_counts[1].observation_count, 0)
        self.assertEqual(result.manifest.series_counts[1].pages[0].row_count, 0)
        self.assertNotIn("UNRATE", result.events.series.tolist())

    def test_complete_zero_row_archive_is_never_typed_absence(self):
        fixture = Fixture(source_rows={"CPIAUCSL": [], "UNRATE": []})
        fixture.write(self.root)
        result = self.load(fixture)
        self.assertIsInstance(result, Snapshot)
        self.assertEqual(result.raw_observations, ())
        self.assertTrue(result.events.empty)
        self.assertEqual(result.manifest.archive.raw_observation_count, 0)

    def test_matched_nonfinite_numeric_strings_reach_central_normalizer(self):
        for i, value in enumerate(("NaN", "inf", "1e999", "PRIVATE_CELL", "")):
            fixture = Fixture()
            fixture.observations[1][-1] = value
            fixture.receipts[1]["payload_json"]["observations"][1]["value"] = value
            root = self.case(i)
            fixture.write(root)
            self.rejected(lambda: self.load(fixture, root=root), "INVALID_OBSERVATIONS", "observations")

    def test_numeric_string_spelling_and_embedded_lf_are_lossless(self):
        fixture = Fixture()
        fixture.observations[1][-1] = " 1e2 \n"
        fixture.receipts[1]["payload_json"]["observations"][1]["value"] = fixture.observations[1][-1]
        fixture.write(self.root)
        result = self.load(fixture)
        self.assertEqual(result.raw_observations[1]["value"], " 1e2 \n")
        self.assertEqual(result.economic_content_sha256, GOLDENS["model_v1"][0])
        self.assertNotEqual(result.snapshot_id, GOLDENS["model_v1"][1])

    def test_retained_entries_can_be_checked_independently_after_a_failure(self):
        first = Fixture()
        path = first.write(self.root)
        second = Fixture(options={"timeout": 31.0, "retries": 2, "page_limit": 2})
        second_path = second.write(self.root)
        (path / "observations.csv").write_bytes(b"PRIVATE_CELL")
        self.rejected(lambda: self.load(first, snapshot_id=path.name), "FILE_COMMITMENT_MISMATCH", "observations")
        self.assertEqual(self.load(second, snapshot_id=second_path.name).snapshot_id, second_path.name)

    def test_unreadable_or_disappearing_files_and_staging_do_not_become_absence(self):
        fixture = Fixture()
        fixture.write(self.root)
        original = os.open
        def missing(path, *args, **kwargs):
            if path == "observations.csv":
                raise FileNotFoundError("PRIVATE_CELL")
            return original(path, *args, **kwargs)
        with patch("abacus_core.cache.os.open", side_effect=missing):
            self.rejected(lambda: self.load(fixture), "INCOMPLETE", "observations")
        (self.root / "alfred/model_v1/.pending").mkdir()
        self.rejected(lambda: self.load(fixture), "ORPHANED_STORE", "purpose")

    def test_manifest_versions_unknown_and_malformed_json(self):
        cases = [lambda f: f.manifest["versions"].update(normalizer="future"),
                 lambda f: f.manifest["versions"].update(serializer="future"),
                 lambda f: f.manifest.update(schema_id="future"),
                 lambda f: f.manifest["archive"].update(schema_id="future"),
                 lambda f: f.manifest["source"].update(output_type=2),
                 lambda f: f.manifest["source"].update(archive_mode="latest"),
                 lambda f: f.manifest["date_provenance"].update(verified_source_release_timestamp="2020-01-01")]
        for i, mutate in enumerate(cases):
            fixture = Fixture()
            mutate(fixture)
            root = self.case(i)
            fixture.write(root)
            self.rejected(lambda: self.load(fixture, root=root))

    def test_native_source_snapshot_rejects_derived_transform_identity(self):
        cases = [(lambda f: f.manifest.update(transform_sha256="a" * 64), "INVALID_CONTRACT"),
                 (lambda f: f.manifest["versions"].update(transform="derived-v1"), "UNSUPPORTED_SCHEMA"),
                 (lambda f: f.manifest["source"].update(value_semantics="derived"), "INVALID_CONTRACT")]
        for i, (mutate, code) in enumerate(cases):
            with self.subTest(i=i):
                fixture = Fixture()
                mutate(fixture)
                root = self.case(f"transform-{i}")
                fixture.write(root)
                self.rejected(lambda: self.load(fixture, root=root), code, "manifest")

    def test_exact_wire_encoding_quoting_width_header_and_final_lf(self):
        fixture = Fixture()
        valid = wire(OBSERVATIONS, fixture.observations)
        invalid = [b"\xef\xbb\xbf" + valid, valid.replace(b"\n", b"\r\n"), valid[:-1], valid + b"\n", b"\xff\n",
            valid.replace(b'"series"', b'series', 1), valid.replace(b'"series"', b'"PRIVATE_CELL"', 1),
            wire(tuple(reversed(OBSERVATIONS)), fixture.observations), wire(OBSERVATIONS, [fixture.observations[0][:-1]]),
            wire(OBSERVATIONS, [fixture.observations[0] + ["extra"]]), valid + b'"unterminated', valid[:-1] + b",",
            valid.replace(b'"series",', b'"series" ,', 1), b"", valid[:-1] + b'"\n']
        for i, data in enumerate(invalid):
            root = self.case(i)
            fixture.write(root, observations_bytes=data)
            self.rejected(lambda: self.load(fixture, root=root), "INVALID_CSV" if data else "INVALID_CONTRACT",
                          "observations" if data else "manifest")

    def test_required_blanks_raw_tags_scalar_dates_and_order_fail_after_file_recommit(self):
        edits = [(0, ""), (1, ""), (2, ""), (3, ""), (1, "2020-02-30"), (1, "20200101"),
                 (2, "2020-2-01"), (3, "9999-13-31"), (3, "2019-01-01"), (4, "bool"), (4, "null"),
                 (4, "int"), (4, "float"), (5, ""), (5, "NaN"), (5, "inf"), (5, "PRIVATE_CELL")]
        for i, (column, text) in enumerate(edits):
            root = self.case(i)
            fixture = Fixture()
            fixture.observations[0][column] = text
            fixture.write(root)
            self.rejected(lambda: self.load(fixture, root=root))
        for i, (kind, text) in enumerate((("int", "01"), ("int", "+1"), ("int", "-0"), ("float", "1"),
                                         ("float", "1.00"), ("float", "nan"), ("float", "1e999"), ("float", "PRIVATE_CELL"))):
            root = self.case(f"scalar{i}")
            fixture = Fixture()
            fixture.observations[0][4:] = [kind, text]
            fixture.write(root)
            self.rejected(lambda: self.load(fixture, root=root), "INVALID_CONTRACT")
        fixture = Fixture()
        fixture.observations.reverse()
        fixture.write(self.root)
        self.rejected(lambda: self.load(fixture), "INVALID_OBSERVATIONS")

    def test_raw_duplicate_natural_keys_rejected_before_event_deduplication(self):
        for i, alter in enumerate((False, True)):
            root = self.case(i)
            fixture = Fixture()
            fixture.observations[1] = fixture.observations[0][:]
            if alter:
                fixture.observations[1][3] = "2020-02-08"
            fixture.write(root)
            with patch("abacus_core.cache.normalize_alfred_source", side_effect=AssertionError("dedup hid duplicate")) as normalize:
                self.rejected(lambda: self.load(fixture, root=root), "DUPLICATE_OBSERVATION")
                normalize.assert_not_called()

    def test_strict_receipt_json_dates_nulls_endpoints_and_credentials(self):
        cases = [("request_json", {"PRIVATE_CELL": "api_key=PRIVATE_CELL"}), ("payload_json", {"authorization": "PRIVATE_CELL"}),
                 ("receipt_id", "PRIVATE_CELL"), ("series", ""), ("role", "unknown"), ("page_index", -1),
                 ("endpoint", "https://user:PRIVATE_CELL@example.test"), ("status_code", 403), ("status_code", True),
                 ("retrieved_at_utc", "2026-09-12T12:00:00Z"), ("retrieved_at_utc", "2026-09-12T12:00:00"),
                 ("body_kind", "legacy"), ("entity_sha256", ""), ("page_index", "01")]
        for i, (key, value) in enumerate(cases):
            root = self.case(i)
            fixture = Fixture()
            fixture.receipts[0][key] = value
            fixture.write(root, rehash=False)
            self.rejected(lambda: self.load(fixture, root=root))
        for i, bad in enumerate(('{"x":1,"x":2}', '{"x":NaN}', '[1]', '{ "x": 1 }', '{"PRIVATE_CELL":', '')):
            root = self.case(f"json{i}")
            fixture = Fixture()
            rows = [[jc(r[key]) if key in ("request_json", "payload_json") else "" if r[key] is None else str(r[key])
                     for key in RECEIPTS] for r in fixture.receipts]
            rows[0][-1] = bad
            fixture.write(root, receipts_bytes=wire(RECEIPTS, rows))
            self.rejected(lambda: self.load(fixture, root=root), "INVALID_JSON", "receipts")

    def test_complete_page_counts_offsets_limits_scope_and_order(self):
        cases = [lambda f: f.receipts[1]["payload_json"].update(count=99),
            lambda f: f.receipts[1]["payload_json"].update(offset=2),
            lambda f: f.receipts[1]["payload_json"].update(limit=0),
            lambda f: f.receipts[1]["payload_json"].update(limit=1),
            lambda f: f.receipts[1]["payload_json"].update(observations=[]),
            lambda f: f.receipts[1]["payload_json"].pop("count"),
            lambda f: f.receipts[1]["payload_json"].update(count=True),
            lambda f: f.receipts[1]["payload_json"].update(count="PRIVATE_CELL"),
            lambda f: f.receipts[1]["request_json"].update(limit=1),
            lambda f: f.receipts[1]["request_json"].update(offset=1),
            lambda f: f.receipts[1]["request_json"].update(observation_start="2020-01-02"),
            lambda f: f.receipts[1]["request_json"].update(realtime_start="2020-01-01"),
            lambda f: f.receipts[1]["payload_json"].update(observation_end="2020-11-30"),
            lambda f: f.receipts[1]["payload_json"].update(output_type=True),
            lambda f: f.receipts[1]["payload_json"].update(units="pch"),
            lambda f: f.receipts.reverse()]
        for i, mutate in enumerate(cases):
            root = self.case(i)
            fixture = Fixture()
            mutate(fixture)
            fixture.write(root)
            self.rejected(lambda: self.load(fixture, root=root))

    def test_central_page_optional_echoes_and_numeric_count_strings(self):
        fixture = Fixture()
        for receipt in fixture.receipts:
            if receipt["role"] == "observations":
                payload = receipt["payload_json"]
                payload["count"] = str(payload["count"])
                payload.pop("offset")
                payload.pop("limit")
                payload.update(units="lin", output_type=1)
        fixture.write(self.root)
        self.assertEqual(len(self.load(fixture).events), 4)

    def test_receipt_flattening_links_every_typed_value_and_series(self):
        cases = [lambda f: f.receipts[1]["payload_json"]["observations"][0].update(value=None),
            lambda f: f.receipts[1]["payload_json"]["observations"][1].update(value=100),
            lambda f: f.receipts[2]["payload_json"]["observations"][0].update(value=101.0),
            lambda f: f.receipts[1]["payload_json"]["observations"][0].update(series="UNRATE"),
            lambda f: f.receipts[1]["payload_json"]["observations"][0].update(value=True),
            lambda f: f.receipts[1]["payload_json"]["observations"][0].pop("value"),
            lambda f: f.receipts[1]["payload_json"]["observations"].__setitem__(1, copy.deepcopy(f.receipts[1]["payload_json"]["observations"][0]))]
        for i, mutate in enumerate(cases):
            root = self.case(i)
            fixture = Fixture()
            mutate(fixture)
            fixture.write(root)
            self.rejected(lambda: self.load(fixture, root=root))

    def test_metadata_contradictions_use_central_facade(self):
        cases = [{"id": "UNRATE"}, {"units": "PRIVATE_CELL"}, {"frequency": "Daily"}, {"frequency_short": "D"},
                 {"seasonal_adjustment": "Not Seasonally Adjusted"}, {"frequency": ""}]
        for i, changes in enumerate(cases):
            root = self.case(i)
            fixture = Fixture()
            fixture.receipts[0]["payload_json"]["seriess"][0].update(changes)
            fixture.write(root)
            self.rejected(lambda: self.load(fixture, root=root), "INVALID_METADATA", "receipts")
        fixture = Fixture()
        fixture.receipts[0]["payload_json"]["seriess"] = []
        fixture.write(self.root)
        self.rejected(lambda: self.load(fixture), "INVALID_METADATA")

    def test_valid_digest_different_body_payload_bool_number_and_number_type_reject(self):
        for i, mutate in enumerate((lambda p: p["seriess"][0].update(units="different"),
                                   lambda p: p["seriess"][0]["extra"].update(flag=1),
                                   lambda p: p["seriess"][0]["extra"].update(number=1))):
            root = self.case(i)
            fixture = Fixture()
            payload = copy.deepcopy(fixture.receipts[0]["payload_json"])
            mutate(payload)
            body = jc(payload).encode()
            digest = sha(body)
            fixture.receipts[0]["entity_sha256"] = digest
            fixture.bodies[digest] = body
            fixture.write(root, body=True)
            self.rejected(lambda: self.load(fixture, root=root), "PAYLOAD_MISMATCH", "raw_body")

    def test_present_body_digest_bad_json_duplicate_keys_nonfinite_and_nonobject(self):
        for i, body in enumerate((b"{PRIVATE_CELL", b'{"x":1,"x":2}', b'{"x":NaN}', b"[]", b"\xff", b"\xef\xbb\xbf{}")):
            root = self.case(i)
            fixture = Fixture()
            digest = sha(body)
            fixture.receipts[0]["entity_sha256"] = digest
            fixture.bodies[digest] = body
            fixture.write(root, body=True)
            self.rejected(lambda: self.load(fixture, root=root), "PAYLOAD_MISMATCH" if body == b"[]" else "INVALID_JSON", "raw_body")
        fixture = Fixture()
        fixture.write(self.root, body=True)
        (self.root / "_raw/alfred" / (fixture.receipts[0]["entity_sha256"] + ".body")).write_bytes(b"{}")
        self.rejected(lambda: self.load(fixture), "BODY_DIGEST_MISMATCH", "raw_body")

    def test_withdrawal_expiry_overlap_gap_and_cadence_errors_keep_central_semantics(self):
        histories = [[raw("2020-01-01", "2020-02-10", "100", "2020-03-09"), raw("2020-01-01", "2020-03-10", ".")],
            [raw("2020-01-01", "2020-02-10", "100", "2020-03-09")],
            [raw("2020-01-01", "2020-02-10", "100", "2020-03-10"), raw("2020-01-01", "2020-03-10", "101")],
            [raw("2020-01-01", "2020-02-10", "100", "2020-03-09"), raw("2020-01-01", "2020-03-11", "101")]]
        root = self.case(0)
        rows = source_fixture_rows()
        rows["CPIAUCSL"] = histories[0]
        fixture = Fixture(source_rows=rows)
        fixture.write(root)
        result = self.load(fixture, root=root)
        self.assertTrue(result.events_asof("2020-03-11").loc[
            lambda frame: frame.series == "CPIAUCSL"].empty)
        for i, history in enumerate(histories[1:], 1):
            root = self.case(i)
            rows = source_fixture_rows()
            rows["CPIAUCSL"] = history
            fixture = Fixture(source_rows=rows)
            fixture.write(root)
            self.rejected(lambda: self.load(fixture, root=root), "INVALID_OBSERVATIONS", "observations")
        fixture = Fixture("cadence_probes")
        fixture.observations[1][1] = "2020-01-10"
        fixture.receipts[3]["payload_json"]["observations"][0]["date"] = "2020-01-10"
        fixture.write(self.root)
        self.rejected(lambda: self.load(fixture), "INVALID_OBSERVATIONS")

    def test_compatibility_declarations_panel_history_resources_and_historical_code(self):
        for i, change in enumerate((lambda f: f.manifest.update(config_sha256="a" * 64),
            lambda f: f.manifest.update(resource_sha256="a" * 64),
            lambda f: f.manifest["declarations"][0].update(declaration_sha256="a" * 64),
            lambda f: f.manifest["archive"]["request"].update(observation_start="2020-02-01"))):
            root = self.case(i)
            fixture = Fixture()
            change(fixture)
            fixture.write(root)
            self.rejected(lambda: self.load(fixture, root=root))
        fixture = Fixture()
        fixture.manifest["source_code_sha256"] = "0" * 64
        fixture.write(self.root)
        result = self.load(fixture)
        self.assertEqual(result.manifest.source_code_sha256, "0" * 64)
        with patch.object(Path, "read_text", side_effect=AssertionError("ambient resource lookup")):
            self.assertEqual(self.load(fixture).snapshot_id, result.snapshot_id)
        fixture.request["series_ids"].reverse()
        self.rejected(fixture.expectations, "INCOMPATIBLE_SCOPE", "resources")

    def test_no_resources_is_incompatible_and_invalid_supplied_resources_are_sanitized(self):
        fixture = Fixture()
        path = fixture.write(self.root)
        self.rejected(lambda: SnapshotStore(self.root).read("model_v1", expectations=None), "INCOMPATIBLE_RESOURCES")
        fixture.documents["combined"] = "PRIVATE_CELL"
        with patch.object(Path, "read_text", side_effect=AssertionError("ambient lookup")):
            self.rejected(fixture.expectations, "INCOMPATIBLE_RESOURCES", "resources")
        fixture = Fixture()
        fixture.manifest["resource_sha256"] = "f" * 64
        fixture.write(self.root)
        self.rejected(lambda: self.load(fixture, snapshot_id=path.name), "UNSUPPORTED_HISTORICAL_RESOURCES")

    def test_manifest_and_file_commitments_counts_and_identities(self):
        for i, change in enumerate((lambda f: f.manifest.update(economic_content_sha256="a" * 64),
            lambda f: f.manifest.update(acquisition_artifact_sha256="a" * 64),
            lambda f: f.manifest["archive"].update(retrieved_at_utc="2026-09-12T12:00:00.000000Z"),
            lambda f: f.manifest["archive"].update(raw_observation_count=0),
            lambda f: f.manifest["series_counts"][0]["pages"][0].update(offset=1))):
            fixture = Fixture()
            change(fixture)
            root = self.case(i)
            fixture.write(root, rehash=False)
            self.rejected(lambda: self.load(fixture, root=root))
        for i, name in enumerate(("observations.csv", "receipts.csv", "manifest.csv")):
            root = self.case(f"file{i}")
            fixture = Fixture()
            path = fixture.write(root)
            (path / name).write_bytes((path / name).read_bytes() + b" ")
            self.rejected(lambda: self.load(fixture, root=root), "FILE_COMMITMENT_MISMATCH")

    def test_selected_manifest_commitment_rejects_provenance_tampering(self):
        fixture = Fixture()
        path = fixture.write(self.root)
        manifest = path / "manifest.csv"
        data = manifest.read_bytes().replace(b"7" * 64, b"8" * 64)
        manifest.write_bytes(data)
        self.rejected(lambda: self.load(fixture), "FILE_COMMITMENT_MISMATCH", "manifest")

    def test_missing_reference_file_manifest_snapshot_or_wrong_directory_identity(self):
        for i, name in enumerate(("observations.csv", "receipts.csv", "manifest.csv")):
            root = self.case(i)
            fixture = Fixture()
            path = fixture.write(root)
            (path / name).unlink()
            self.rejected(lambda: self.load(fixture, root=root), "INCOMPLETE")
        fixture = Fixture()
        path = fixture.write(self.root)
        renamed = path.with_name("1" * 64)
        path.rename(renamed)
        self.rejected(lambda: self.load(fixture), "INCOMPLETE")
        self.rejected(lambda: self.load(fixture, snapshot_id=renamed.name), "IDENTITY_MISMATCH", "snapshot")

    def test_explicit_root_and_path_symlink_guards(self):
        fixture = Fixture()
        for bad in (".", "~/data", self.root / ".." / "PRIVATE_CELL", "/bad\x00path", "/bad\ud800path"):
            self.rejected(lambda: SnapshotStore(bad), "UNSAFE_PATH", "root")
        store = SnapshotStore(self.root)
        for sid in ("../PRIVATE_CELL", "/absolute", "A" * 64, "a" * 63):
            self.rejected(lambda: store.read("model_v1", expectations=None, snapshot_id=sid), "INVALID_CONTRACT")
        invalid_purpose = "PRIVATE_CELL"
        self.rejected(lambda: store.read(invalid_purpose, expectations=None), "INCOMPATIBLE_SCOPE")
        for i, relative in enumerate(("alfred", "alfred/model_v1", "alfred/model_v1/snapshots")):
            root = self.case(i)
            target = self.root / f"target{i}"
            fixture.write(target)
            link = root / relative
            link.parent.mkdir(parents=True, exist_ok=True)
            link.symlink_to(target / relative, target_is_directory=True)
            if relative.endswith("snapshots"):
                (link.parent / "selection.csv").write_bytes((target / "alfred/model_v1/selection.csv").read_bytes())
            self.rejected(lambda: self.load(fixture, root=root), "UNSAFE_PATH")
        target = self.root / "real"
        fixture.write(target)
        link = self.root / "symlink-root"
        link.symlink_to(target, target_is_directory=True)
        self.rejected(lambda: self.load(fixture, root=link), "UNSAFE_PATH")

    def test_symlink_files_raw_paths_fifo_unreadable_and_orphan_snapshot_names(self):
        for i, name in enumerate(("observations.csv", "receipts.csv", "manifest.csv")):
            root = self.case(i)
            fixture = Fixture()
            path = fixture.write(root)
            target = root / "saved"
            (path / name).rename(target)
            (path / name).symlink_to(target)
            self.rejected(lambda: self.load(fixture, root=root), "UNREADABLE")
        fixture = Fixture()
        path = fixture.write(self.root, body=True)
        digest = fixture.receipts[0]["entity_sha256"]
        original = self.root / "_raw/alfred" / (digest + ".body")
        original.unlink()
        os.mkfifo(original)
        self.rejected(lambda: self.load(fixture), "UNSAFE_PATH", "raw_body")
        original.unlink()
        original.symlink_to(self.root / "absent")
        self.rejected(lambda: self.load(fixture), "UNREADABLE", "raw_body")
        original.unlink()
        (path.parent / ".stage").mkdir()
        self.rejected(lambda: self.load(fixture), "ORPHANED_STORE", "snapshot")

    def test_bounds_and_access_failures_are_explicit_and_sanitized(self):
        fixture = Fixture()
        fixture.write(self.root, body=True)
        for limits in (ReadLimits(file_bytes=1), ReadLimits(total_bytes=1), ReadLimits(rows=1), ReadLimits(directory_entries=1)):
            self.rejected(lambda: SnapshotStore(self.root, limits=limits).read("model_v1", expectations=fixture.expectations()), "LIMIT_EXCEEDED")
        for values in ({"file_bytes": 0}, {"rows": True}, {"total_bytes": 1 << 40}, {"directory_entries": -1}):
            self.rejected(lambda: ReadLimits(**values), "LIMIT_EXCEEDED")
        for target in ("abacus_core.cache.os.open", "abacus_core.cache.os.scandir", "abacus_core.cache.os.read"):
            with patch(target, side_effect=PermissionError("PRIVATE_CELL")):
                self.rejected(lambda: self.load(fixture), "UNREADABLE")

    def test_csv_read_does_not_change_process_global_field_limit(self):
        fixture = Fixture()
        fixture.receipts[0]["payload_json"]["extra"] = "x" * 200_000
        fixture.write(self.root)
        before = csv.field_size_limit()
        self.assertIsInstance(self.load(fixture), Snapshot)
        self.assertEqual(csv.field_size_limit(), before)


    def test_state_history_is_built_once_per_snapshot_and_returned_detached(self):
        fixture = Fixture("cadence_probes")
        fixture.write(self.root, body=True)
        result = self.load(fixture)
        with patch.object(temporal, "events_with_state", wraps=temporal.events_with_state) as builder:
            first = result.events_with_state()
            second = result.events_with_state()
        self.assertEqual(builder.call_count, 1)
        pd.testing.assert_frame_equal(first, second)
        first.loc[first.index[0], "value"] = -1.0
        self.assertNotEqual(second["value"].iloc[0], -1.0)
        pd.testing.assert_frame_equal(result.events_with_state(), second)

    def test_immutable_economic_content_is_shared_rather_than_deep_copied(self):
        fixture = Fixture("cadence_probes")
        fixture.write(self.root, body=True)
        result = self.load(fixture)
        with patch("abacus_core.cache.deepcopy", wraps=copy.deepcopy) as copier:
            content = result.economic_content
        self.assertFalse(any(call.args and call.args[0] is result._economic for call in copier.call_args_list))
        self.assertEqual(content, result.economic_content)
        with self.assertRaises(FrozenInstanceError):
            content.observations[0].native_value = 12.


class SnapshotTypingTests(OfflineTestCase):
    def test_public_canaries_exact_diagnostics(self):
        positive = '''from typing import assert_type
from abacus_core.cache import SnapshotStore, SnapshotExpectations, Snapshot, SnapshotAbsent
from abacus_core.contracts import CsvSnapshotManifestV1
from abacus_core.provenance import EconomicContentV1, ReceiptReferenceV1
from abacus_core.alfred_types import RawObservation
def use(store: SnapshotStore, expected: SnapshotExpectations) -> None:
    result = store.read("model_v1", expectations=expected)
    assert_type(result, Snapshot | SnapshotAbsent)
    assert_type(store.inspect_manifest("model_v1"), CsvSnapshotManifestV1 | SnapshotAbsent)
    if isinstance(result, Snapshot):
        assert_type(result.raw_observations, tuple[RawObservation, ...])
        assert_type(result.economic_content, EconomicContentV1)
        assert_type(result.receipts, tuple[ReceiptReferenceV1, ...])
'''
        negative = '''from abacus_core.cache import SnapshotStore, Snapshot
def bad(store: SnapshotStore, snapshot: Snapshot) -> None:
    store.read("wrong", expectations=None)
    store.read("model_v1")
    store.read("model_v1", expectations=None, snapshot_id=123)
    snapshot.events_asof([])
'''
        project = Path(__file__).resolve().parents[2]
        with tempfile.TemporaryDirectory(prefix="abacus-csv-reader-types-", dir="/tmp") as tmp:
            root = Path(tmp)
            for name, code in (("positive", positive), ("negative", negative)):
                path = root / f"{name}.py"
                path.write_text(code)
                # This consumer does not exercise every project module override.
                run = subprocess.run([sys.executable, "-B", "-m", "mypy", "--strict", "--no-error-summary", "--no-pretty",
                    "--no-warn-unused-configs",
                    "--cache-dir", str(shared_mypy_cache_dir()), "--config-file", str(project / "pyproject.toml"), str(path)],
                    cwd=root, env={}, capture_output=True, text=True, timeout=60)
                self.assertEqual(run.stderr, "")
                if name == "positive":
                    self.assertEqual((run.returncode, run.stdout), (0, ""))
                else:
                    self.assertEqual(run.returncode, 1, run.stdout)
                    self.assertEqual(run.stdout.replace(str(path), "negative.py"),
                        'negative.py:3: error: Argument 1 to "read" of "SnapshotStore" has incompatible type "Literal[\'wrong\']"; expected "Literal[\'model_v1\', \'cadence_probes\']"  [arg-type]\n'
                        'negative.py:4: error: Missing named argument "expectations" for "read" of "SnapshotStore"  [call-arg]\n'
                        'negative.py:4: note: "read" defined in "abacus_core.cache"\n'
                        'negative.py:5: error: Argument "snapshot_id" to "read" of "SnapshotStore" has incompatible type "int"; expected "str | None"  [arg-type]\n'
                        'negative.py:6: error: Argument 1 to "events_asof" of "Snapshot" has incompatible type "list[Never]"; expected "str | date | datetime | datetime64 | int | float"  [arg-type]\n')


if __name__ == "__main__":
    unittest.main()
