"""Mandatory offline gate fixtures; no ignored tests, writer, or source imports.

Inputs are tiny synthetic archives, never delivered production observations.
The fixture wire format, receipts and expected economic projection below are
independently declared. Production serialization/projection functions are not
used to manufacture expectations. Semantic mutations recompute outer file,
manifest, selector and acquisition commitments to reach the named validator.
"""
from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import importlib.util
import io
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from unittest.mock import patch


def import_checker():
    spec = importlib.util.spec_from_file_location("csv_quality_gate", Path(__file__).with_name("check_csv_quality.py"))
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


gate = import_checker()
RUNTIME = FIXTURE_RUNTIME = PREPARED = WORK = None
FIXTURE_RESOURCES = None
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
DATES = {"raw_realtime_start_source": "ALFRED date-only realtime_start", "precision": "day",
         "known_at_policy": "realtime_start + 1 calendar day at 00:00 UTC", "verified_source_release_timestamp": None,
         "verified_source_release_timestamp_status": "absent_unverified",
         "scoring_truth_policy": "earliest supplied archive, not certified original release"}
# Explicit expected native metadata, independent of the receipt constructor.
METADATA = {
    "CPIAUCSL": ("M", "Monthly", "Index 1982-1984=100", "Seasonally Adjusted", "calendar_month"),
    "UNRATE": ("M", "Monthly", "Percent", "Seasonally Adjusted", "calendar_month"),
    "DCOILWTICO": ("D", "Daily", "Dollars per Barrel", "Not Seasonally Adjusted", "observation_day"),
    "ICSA": ("W", "Weekly, Ending Saturday", "Number", "Seasonally Adjusted", "week_ending_saturday"),
    "GDPC1": ("Q", "Quarterly", "Billions of Chained 2017 Dollars", "Seasonally Adjusted Annual Rate", "calendar_quarter"),
}
# date, vintage start, vintage end, native raw scalar (type preserved).
ROWS = {
    "CPIAUCSL": [
        ("2001-01-01", "2001-02-05", "2001-02-09", "."),
        ("2001-01-01", "2001-02-10", "2001-03-09", "2.00"),
        ("2001-01-01", "2001-03-10", "9999-12-31", 3),
        ("2001-02-01", "2001-03-01", "2001-03-11", None),
        ("2001-02-01", "2001-03-12", "9999-12-31", 4.5),
    ],
    "UNRATE": [("2001-01-01", "2001-02-02", "9999-12-31", "5")],
    "DCOILWTICO": [("2001-01-15", "2001-01-16", "9999-12-31", "-2.5")],
    "ICSA": [("2001-01-13", "2001-01-18", "9999-12-31", 20)],
    "GDPC1": [("2001-01-01", "2001-04-30", "9999-12-31", 100.0)],
}
# Full expected economic rows: clocks, periods, missingness and binary64 values
# are literal test vectors, not inferred from the rows or the reader.
EXPECTED_ROWS = [
    ("CPIAUCSL", "2001-01-01", "2001-02-05", "2001-02-09", "2001-01-01", "2001-01-31", "2001-02-06", None),
    ("CPIAUCSL", "2001-01-01", "2001-02-10", "2001-03-09", "2001-01-01", "2001-01-31", "2001-02-11", "0x1.0000000000000p+1"),
    ("CPIAUCSL", "2001-01-01", "2001-03-10", "9999-12-31", "2001-01-01", "2001-01-31", "2001-03-11", "0x1.8000000000000p+1"),
    ("CPIAUCSL", "2001-02-01", "2001-03-01", "2001-03-11", "2001-02-01", "2001-02-28", "2001-03-02", None),
    ("CPIAUCSL", "2001-02-01", "2001-03-12", "9999-12-31", "2001-02-01", "2001-02-28", "2001-03-13", "0x1.2000000000000p+2"),
    ("UNRATE", "2001-01-01", "2001-02-02", "9999-12-31", "2001-01-01", "2001-01-31", "2001-02-03", "0x1.4000000000000p+2"),
    ("DCOILWTICO", "2001-01-15", "2001-01-16", "9999-12-31", "2001-01-15", "2001-01-15", "2001-01-17", "-0x1.4000000000000p+1"),
    ("ICSA", "2001-01-13", "2001-01-18", "9999-12-31", "2001-01-07", "2001-01-13", "2001-01-19", "0x1.4000000000000p+4"),
    ("GDPC1", "2001-01-01", "2001-04-30", "9999-12-31", "2001-01-01", "2001-03-31", "2001-05-01", "0x1.9000000000000p+6"),
]


def jc(value):
    return json.dumps(value, ensure_ascii=True, allow_nan=False, sort_keys=True, separators=(",", ":"))


def sha(value):
    return hashlib.sha256(value).hexdigest()


def wire(columns, rows):
    output = io.StringIO(newline="")
    writer = csv.writer(output, quoting=csv.QUOTE_ALL, lineterminator="\n")
    writer.writerow(columns)
    writer.writerows(rows)
    return output.getvalue().encode("utf-8")


class Archive:
    """Test-only complete archive, independently specified from accepted v1 wire contracts."""

    def __init__(self, purpose="model_v1", *, variant=None, start="1990-01-01", end="2024-12-31"):
        self.purpose = purpose
        self.ids = ["CPIAUCSL", "UNRATE"] if purpose == "model_v1" else ["DCOILWTICO", "ICSA", "GDPC1"]
        if variant == "missing_panel":
            self.ids = ["CPIAUCSL"]
        self.request = {"schema_id": "abacus-acquisition-request-v1", "provider": "ALFRED", "purpose": purpose,
                        "series_ids": self.ids[:], "observation_start": start, "observation_end": end,
                        "realtime_start": "1776-07-04", "realtime_end": "9999-12-31",
                        "options": {"timeout": 30.0, "retries": 2, "page_limit": 2}}
        self.rows = copy.deepcopy(ROWS)
        if variant == "empty":
            self.rows["CPIAUCSL"] = []
        elif variant == "empty_unrate":
            self.rows["UNRATE"] = []
        elif variant == "all_missing":
            self.rows["CPIAUCSL"] = [(d, s, e, ".") for d, s, e, _ in self.rows["CPIAUCSL"]]
        self.observations, self.receipts, self.counts, self.bodies = [], [], [], {}
        for sid in self.ids:
            cadence, frequency, units, adjustment, _ = METADATA[sid]
            metadata = {"seriess": [{"id": sid, "frequency_short": cadence, "frequency": frequency,
                                    "units": units, "seasonal_adjustment": adjustment,
                                    "title": "Synthetic café, \"fixture\"", "extra": {"flag": True, "number": 1.0}}]}
            self.receipt(sid, "metadata", 0, {"series_id": sid, "file_type": "json"}, metadata)
            rows = self.rows[sid]
            for day, begin, finish, value in rows:
                self.observations.append([sid, day, begin, finish, "null" if value is None else type(value).__name__,
                                          "" if value is None else str(value)])
            pages = []
            for index, offset in enumerate(range(0, max(1, len(rows)), 2)):
                part = rows[offset:offset + 2]
                request = {"series_id": sid, "file_type": "json", "observation_start": start, "observation_end": end,
                           "realtime_start": "1776-07-04", "realtime_end": "9999-12-31", "output_type": 1,
                           "limit": 2, "offset": offset, "sort_order": "asc"}
                payload = {"count": len(rows), "offset": offset, "limit": 2, "observations": [
                    {"date": d, "realtime_start": s, "realtime_end": e, "value": v} for d, s, e, v in part]}
                self.receipt(sid, "observations", index, request, payload)
                pages.append({"page_index": index, "offset": offset, "row_count": len(part), "total_count": len(rows)})
            self.counts.append({"series": sid, "metadata_receipt_count": 1, "observation_count": len(rows), "pages": pages})
        metadata = [{"series": sid, "native_cadence": METADATA[sid][0], "units": METADATA[sid][2],
                     "seasonal_adjustment": METADATA[sid][3], "period_policy": METADATA[sid][4],
                     "availability_convention": "alfred_realtime_start_next_day_utc"} for sid in self.ids]
        expected = []
        for sid, raw, begin, finish, pbegin, pend, available, value in EXPECTED_ROWS:
            if sid not in self.ids or (variant == "empty" and sid == "CPIAUCSL"):
                continue
            if variant == "empty_unrate" and sid == "UNRATE":
                continue
            if variant == "all_missing" and sid == "CPIAUCSL":
                value = None
            expected.append({"series": sid, "raw_date": raw, "realtime_start": begin, "realtime_end": finish,
                             "period_start": pbegin, "period_end": pend, "version": begin,
                             "effective_available_at_utc": available + "T00:00:00.000000Z",
                             "missing": value is None, "native_value_binary64": value})
        self.economic = {"schema_id": "abacus-economic-content-v1", "provider": "ALFRED", "interval_bounds": "inclusive_dates",
                         "time_scale": "UTC", "series": sorted(metadata, key=lambda r: r["series"]),
                         "observations": sorted(expected, key=jc)}
        resources = FIXTURE_RESOURCES if FIXTURE_RESOURCES is not None else RUNTIME.resources
        declarations = [next(r for r in resources.registry["series"] if r["id"] == sid) for sid in self.ids]
        self.manifest = {"schema_id": "abacus-csv-snapshot-manifest-v1", "archive": {
            "schema_id": "abacus-archive-manifest-v1", "request": copy.deepcopy(self.request),
            "retrieved_at_utc": self.receipts[-1]["retrieved_at_utc"].replace(".000000Z", "Z"),
            "raw_observation_count": len(self.observations), "availability_convention": "alfred_realtime_start_next_day_utc"},
            "source": copy.deepcopy(SOURCE), "declarations": [{"series": d["id"], "declaration_sha256":
            sha(jc({"schema_id": "abacus-declaration-reference-v1", "declaration": d}).encode())} for d in declarations],
            "config_sha256": sha(json.dumps({"registry": resources.registry, "contract": resources.contract},
                ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()),
            "resource_sha256": resources.resource_sha256, "source_code_sha256": "7" * 64,
            "versions": copy.deepcopy(VERSIONS), "date_provenance": copy.deepcopy(DATES), "series_counts": self.counts,
            "files": {}, "economic_content_sha256": sha(jc(self.economic).encode()), "acquisition_artifact_sha256": self.acquisition()}

    def receipt(self, sid, role, index, request, payload):
        body = ("\n " + json.dumps(payload, ensure_ascii=False, indent=2) + "\n").encode()
        digest = sha(body)
        self.bodies[digest] = body
        self.receipts.append({"receipt_id": f"{sid}:{role}:{index}", "series": sid, "role": role, "page_index": index,
            "endpoint": "series" if role == "metadata" else "series/observations", "request_json": request,
            "retrieved_at_utc": f"2026-09-12T12:00:{len(self.receipts):02d}.000000Z", "status_code": 200,
            "body_kind": "http_entity_bytes", "entity_sha256": digest, "payload_json": payload})

    def acquisition(self):
        # The specification projection excludes storage/manifest/selector hashes.
        receipts = [{("request" if k == "request_json" else "payload" if k == "payload_json" else k): v
                     for k, v in r.items()} for r in self.receipts]
        receipts.sort(key=lambda r: (self.ids.index(r["series"]), r["role"] != "metadata", r["page_index"]))
        return sha(jc({"schema_id": "abacus-acquisition-artifact-v1", "request": self.manifest["archive"]["request"]
                      if hasattr(self, "manifest") else self.request, "source": SOURCE, "receipts": receipts}).encode())

    def write(self, root, *, observations=None, receipts=None, bodies=False, selected=True):
        self.manifest["acquisition_artifact_sha256"] = self.acquisition()
        path = root / "alfred" / self.purpose / "snapshots" / self.manifest["acquisition_artifact_sha256"]
        path.mkdir(parents=True, exist_ok=True)
        observations = wire(OBSERVATIONS, self.observations) if observations is None else observations
        receipts = wire(RECEIPTS, [[jc(r[k]) if k in ("request_json", "payload_json") else
            "" if r[k] is None else str(r[k]) for k in RECEIPTS] for r in self.receipts]) if receipts is None else receipts
        for name, data, count in (("observations.csv", observations, len(self.observations)), ("receipts.csv", receipts, len(self.receipts))):
            (path / name).write_bytes(data)
            self.manifest["files"][name] = {"sha256": sha(data), "byte_count": len(data), "row_count": count}
        self.write_manifest(root, path, selected=selected)
        if bodies:
            body_root = root / "_raw/alfred"
            body_root.mkdir(parents=True, exist_ok=True)
            for digest, data in self.bodies.items():
                (body_root / (digest + ".body")).write_bytes(data)
        return path

    def write_manifest(self, root, path, *, selected=True, manifest=None):
        data = wire(MANIFEST, [["abacus-csv-snapshot-manifest-v1", jc(self.manifest)]]) if manifest is None else manifest
        (path / "manifest.csv").write_bytes(data)
        if selected:
            (root / "alfred" / self.purpose / "selection.csv").write_bytes(wire(SELECTION, [
                ["abacus-csv-selection-v1", path.name, sha(data)]]))


class DataTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix="abacus-csv-gate-case-", dir=WORK)
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name).resolve()

    def check(self, root=None):
        with gate.OfflineGuard().watching():
            return FIXTURE_RUNTIME.validate(root or self.root)

    def rejected(self, code, *, role=None, root=None):
        report = self.check(root)
        self.assertEqual(report["exit"], 1)
        self.assertTrue(any(e["code"] == code and (role is None or e["role"] == role) for e in report["entries"]), report)
        return report

    def test_explicit_golden_projection_and_distinct_vintages(self):
        from abacus_core.cache import SnapshotExpectations, SnapshotStore
        from abacus_core.contracts import AcquisitionRequestV1
        fixture = Archive()
        fixture.write(self.root)
        resources = FIXTURE_RESOURCES if FIXTURE_RESOURCES is not None else RUNTIME.resources
        with gate.OfflineGuard().watching():
            snapshot = SnapshotStore(self.root).read("model_v1", expectations=SnapshotExpectations(
                request=AcquisitionRequestV1(fixture.request), registry=resources.registry,
                contract=resources.contract, evidence_documents=resources.documents,
                resource_sha256=resources.resource_sha256))
        self.assertEqual(snapshot.events.value.tolist(), [2.0, 3.0, 4.5, 5.0])
        self.assertEqual([r["value"] for r in snapshot.raw_observations], [".", "2.00", 3, None, 4.5, "5"])
        self.assertEqual([r["value"] for r in snapshot.raw_missing_observations], [".", None])
        self.assertEqual(snapshot.economic_content_sha256, sha(jc(fixture.economic).encode()))
        self.assertEqual(snapshot.snapshot_id, fixture.acquisition())
        self.assertEqual(snapshot.events_asof("2001-03-11").value.tolist(), [3.0, 5.0])
        report = self.check()
        self.assertEqual(report["exit"], 0)
        self.assertEqual(report["entries"][0]["series"], {
            "CPIAUCSL": {"raw": 5, "missing": 2, "finite": 3}, "UNRATE": {"raw": 1, "missing": 0, "finite": 1}})
        self.assertEqual(report["entries"][0]["states"], {
            "CPIAUCSL": {"finite": 3, "missing": 2, "withdrawn": 0},
            "UNRATE": {"finite": 1, "missing": 0, "withdrawn": 0}})
        self.assertEqual(report["entries"][0]["bodies"], {"raw_bytes_not_distributed": 6})

    def test_required_dataset_absent_empty_and_header_only(self):
        self.rejected("DATASET_MISSING")
        (self.root / "alfred/model_v1").mkdir(parents=True)
        self.rejected("DATASET_MISSING")
        f = Archive()
        f.write(self.root)
        (self.root / "alfred/model_v1/selection.csv").write_bytes(wire(SELECTION, []))
        self.rejected("INVALID_CSV", role="selection")

    def test_required_all_missing_and_complete_zero_archive_fail(self):
        for variant, raw, missing in (("all_missing", 5, 5), ("empty", 0, 0)):
            with self.subTest(variant=variant):
                root = self.root / variant
                Archive(variant=variant).write(root)
                report = self.rejected("ALL_VALUES_MISSING", root=root)
                self.assertEqual(report["entries"][0]["series"]["CPIAUCSL"], {"raw": raw, "missing": missing, "finite": 0})
                self.assertEqual(report["entries"][0]["states"]["CPIAUCSL"],
                                 {"finite": 0, "missing": missing, "withdrawn": 0})

    def test_header_only_observations_not_vacuous(self):
        Archive().write(self.root, observations=wire(OBSERVATIONS, []))
        self.rejected("FILE_COMMITMENT_MISMATCH", role="observations")

    def test_null_required_observation_fields(self):
        for column in range(5):
            with self.subTest(column=column):
                f = Archive()
                f.observations[-1][column] = ""
                root = self.root / str(column)
                f.write(root)
                self.rejected("INVALID_CONTRACT", role="observations", root=root)

    def test_required_receipt_fields(self):
        for key in ("receipt_id", "series", "role", "endpoint", "retrieved_at_utc"):
            with self.subTest(key=key):
                f = Archive()
                # Keep request identity generation valid while corrupting the wire.
                data = [[jc(r[k]) if k in ("request_json", "payload_json") else str(r[k]) for k in RECEIPTS]
                        for r in f.receipts]
                data[-1][RECEIPTS.index(key)] = ""
                root = self.root / key
                f.write(root, receipts=wire(RECEIPTS, data))
                self.rejected("INVALID_CONTRACT", role="receipts", root=root)

    def test_duplicate_malformed_headers_encoding_width_and_quoting(self):
        f = Archive()
        valid = wire(OBSERVATIONS, f.observations)
        cases = [wire(("series",) * 6, f.observations), wire(OBSERVATIONS[::-1], f.observations),
                 wire(OBSERVATIONS, [f.observations[0][:-1]]), valid.replace(b'"series"', b'series', 1),
                 b"\xef\xbb\xbf" + valid, valid.replace(b"\n", b"\r\n"), valid + b"\xff"]
        for i, data in enumerate(cases):
            with self.subTest(case=i):
                root = self.root / str(i)
                Archive().write(root, observations=data)
                self.rejected("INVALID_CSV", role="observations", root=root)

    def test_malformed_and_impossible_dates(self):
        for i, (column, value, code) in enumerate(((1, "2001-02-30", "INVALID_CONTRACT"),
                (2, "01/02/2001", "INVALID_CONTRACT"), (3, "", "INVALID_CONTRACT"),
                (2, "9999-12-31", "INVALID_OBSERVATIONS"))):
            with self.subTest(case=i):
                f = Archive()
                f.observations[-1][column] = value
                f.receipts[-1]["payload_json"]["observations"][0][OBSERVATIONS[column]] = value
                root = self.root / str(i)
                f.write(root)
                self.rejected(code, role="observations", root=root)

    def test_duplicate_natural_keys_across_pages(self):
        f = Archive()
        f.observations[2] = f.observations[1][:]
        f.write(self.root)
        self.rejected("DUPLICATE_OBSERVATION", role="observations")

    def test_conflicting_same_start_is_duplicate(self):
        f = Archive()
        f.observations[2][2] = f.observations[1][2]
        f.write(self.root)
        self.rejected("DUPLICATE_OBSERVATION")

    def test_nonfinite_and_invalid_scalar_tags(self):
        cases = [("float", "nan", "INVALID_CONTRACT"), ("float", "inf", "INVALID_CONTRACT"),
                 ("float", "1e999", "INVALID_CONTRACT"), ("bool", "True", "INVALID_CONTRACT"),
                 ("null", "null", "INVALID_CONTRACT"), ("int", "1.0", "INVALID_CONTRACT"),
                 ("str", "NaN", "PAYLOAD_MISMATCH"), ("str", "None", "PAYLOAD_MISMATCH")]
        for i, (kind, text, expected) in enumerate(cases):
            with self.subTest(case=i):
                f = Archive()
                f.observations[-1][4:] = [kind, text]
                root = self.root / str(i)
                f.write(root)
                self.rejected(expected, root=root)

    def test_source_nonfinite_text_reaches_normalizer(self):
        for value in ("NaN", "Infinity", "None", "1e999"):
            with self.subTest(value=value):
                f = Archive()
                f.observations[-1][5] = value
                f.receipts[-1]["payload_json"]["observations"][0]["value"] = value
                root = self.root / value
                f.write(root)
                self.rejected("INVALID_OBSERVATIONS", role="observations", root=root)

    def test_unknown_csv_and_other_orphans_reject_without_cell_disclosure(self):
        Archive().write(self.root)
        (self.root / "PRIVATE_CELL.csv").write_text("PRIVATE_CELL\n")
        report = self.rejected("UNKNOWN_CSV")
        self.assertNotIn("PRIVATE_CELL", jc(report))
        self.assertNotIn(str(self.root), jc(report))
        self.assertEqual(report["accepted"], 1)

    def test_partial_derived_pair_rejects_without_whitelisting(self):
        Archive().write(self.root)
        derived = self.root / "derived"
        derived.mkdir()
        (derived / "master_events.csv").write_bytes(b"not a published master\n")
        self.rejected("DERIVED_INCOMPLETE")

    def test_empty_derived_directory_rejects_as_partial_publication(self):
        Archive().write(self.root)
        (self.root / "derived").mkdir()
        self.rejected("DERIVED_INCOMPLETE")

    def test_unknown_derived_csv_rejects_without_loading(self):
        Archive().write(self.root)
        derived = self.root / "derived"
        derived.mkdir()
        (derived / "unexpected.csv").write_bytes(b"unknown\n")
        self.rejected("UNKNOWN_CSV")

    def test_symlink_and_partial_snapshot_reject(self):
        f = Archive()
        path = f.write(self.root)
        (path / "observations.csv").unlink()
        (path / "observations.csv").symlink_to(self.root / "absent")
        self.rejected("UNSAFE_PATH")
        (path / "observations.csv").unlink()
        self.rejected("INCOMPLETE")

    def test_pending_writer_and_unknown_snapshot_directory_reject(self):
        Archive().write(self.root)
        pending = self.root / "alfred/.writer/model_v1.pending"
        pending.parent.mkdir()
        pending.write_bytes(b"")
        self.rejected("ORPHANED_STORE")
        pending.unlink()
        (self.root / "alfred/model_v1/snapshots/partial").mkdir()
        self.rejected("ORPHANED_STORE")

    def test_missing_panel_and_wrong_selected_scope(self):
        f = Archive(start="2001-01-01", end="2001-12-31")
        f.write(self.root)
        self.rejected("INCOMPATIBLE_SCOPE", role="manifest")
        root = self.root / "missing-panel"
        f = Archive(variant="missing_panel")
        f.write(root)
        self.rejected("INCOMPATIBLE_SCOPE", role="manifest", root=root)

    def test_omitted_series_data_and_native_archive_scope(self):
        f = Archive(variant="empty_unrate")
        f.write(self.root)
        self.rejected("ALL_VALUES_MISSING", role="observations")
        root = self.root / "vintage-scope"
        f = Archive()
        f.manifest["archive"]["request"]["realtime_start"] = "2000-01-01"
        f.write(root)
        self.rejected("INVALID_CONTRACT", role="manifest", root=root)

    def test_selected_resource_commitment_mismatch(self):
        f = Archive()
        f.manifest["resource_sha256"] = "8" * 64
        f.write(self.root)
        self.rejected("UNSUPPORTED_HISTORICAL_RESOURCES")

    def test_retained_different_scope_and_present_cadence_probes(self):
        Archive().write(self.root)
        Archive(start="2001-01-01", end="2002-12-31").write(self.root, selected=False)
        Archive("cadence_probes", start="2001-01-01", end="2001-12-31").write(self.root)
        report = self.check()
        self.assertEqual((report["exit"], report["accepted"]), (0, 3))
        probe = next(e for e in report["entries"] if e["dataset"] == "cadence_probes")
        self.assertEqual(probe["series"], {sid: {"raw": 1, "missing": 0, "finite": 1} for sid in ("DCOILWTICO", "ICSA", "GDPC1")})

    def test_present_empty_probe_fails(self):
        Archive().write(self.root)
        (self.root / "alfred/cadence_probes").mkdir()
        self.rejected("DATASET_MISSING")

    def test_unsupported_historical_resources_continue_independent_entries(self):
        Archive().write(self.root)
        history = Archive(start="2001-01-01", end="2001-12-31")
        history.manifest["resource_sha256"] = "6" * 64
        history.write(self.root, selected=False)
        Archive("cadence_probes").write(self.root)
        report = self.rejected("UNSUPPORTED_HISTORICAL_RESOURCES")
        self.assertEqual(report["accepted"], 2)
        self.assertEqual(report, self.check())

    def test_late_row_failure_continues_retained_entries(self):
        f = Archive()
        f.observations[-1][1] = "PRIVATE_CELL"
        f.write(self.root)
        Archive(start="2001-01-01", end="2002-12-31").write(self.root, selected=False)
        report = self.rejected("INVALID_CONTRACT")
        self.assertEqual(report["accepted"], 1)
        self.assertEqual(report, self.check())
        self.assertNotIn("PRIVATE_CELL", jc(report))

    def test_unreadable_snapshot_continues_independent_entries(self):
        Archive().write(self.root)
        history = Archive(start="2001-01-01", end="2002-12-31").write(self.root, selected=False)
        original_open = os.open
        def inaccessible(path, *args, **kwargs):
            if path == history.name:
                raise PermissionError("synthetic inaccessible directory")
            return original_open(path, *args, **kwargs)
        with patch.object(os, "open", inaccessible):
            report = self.rejected("UNREADABLE")
        self.assertEqual(report["accepted"], 1)
        self.assertTrue(any(e["entry"].startswith("retained:") and e["code"] == "UNSAFE_PATH" for e in report["entries"]))

    def test_origin_code_hash_is_preserved_archival_provenance(self):
        f = Archive()
        self.assertNotIn(f.manifest["source_code_sha256"], RUNTIME.commitments.values())
        f.write(self.root)
        before = {p: p.read_bytes() for p in self.root.rglob("*") if p.is_file()}
        self.assertEqual(self.check()["exit"], 0)
        self.assertEqual(before, {p: p.read_bytes() for p in self.root.rglob("*") if p.is_file()})
        self.assertEqual(f.manifest["source_code_sha256"], "7" * 64)

    def test_manifest_json_duplicate_keys_and_missing_required_field(self):
        f = Archive()
        path = f.write(self.root)
        text = jc(f.manifest).replace('"resource_sha256":', '"resource_sha256":"' + "7" * 64 + '","resource_sha256":', 1)
        f.write_manifest(self.root, path, manifest=wire(MANIFEST, [[f.manifest["schema_id"], text]]))
        self.rejected("INVALID_JSON", role="manifest")
        del f.manifest["config_sha256"]
        f.write_manifest(self.root, path)
        self.rejected("INVALID_CONTRACT", role="manifest")

    def test_page_count_offset_metadata_and_retrieval_completeness(self):
        edits = [
            (lambda f: f.receipts[1]["payload_json"].update(count=99), "INVALID_PAGES"),
            (lambda f: f.receipts[1]["payload_json"].update(offset=1), "INVALID_PAGES"),
            (lambda f: f.receipts[0]["payload_json"]["seriess"][0].update(units="wrong"), "INVALID_METADATA"),
            (lambda f: f.manifest["archive"].update(retrieved_at_utc="2026-09-12T12:00:00Z"), "RETRIEVAL_MISMATCH"),
            (lambda f: f.receipts[-1].update(receipt_id="UNRATE:metadata:0"), "INVALID_CONTRACT"),
            (lambda f: f.receipts[1]["request_json"].update(observation_start="2000-01-01"), "INCOMPATIBLE_SCOPE"),
        ]
        for i, (edit, code) in enumerate(edits):
            with self.subTest(case=i):
                root = self.root / str(i)
                f = Archive()
                edit(f)
                f.write(root)
                self.rejected(code, role="receipts", root=root)

    def test_manifest_count_and_byte_commitments(self):
        f = Archive()
        path = f.write(self.root)
        f.manifest["files"]["observations.csv"]["byte_count"] += 1
        f.write_manifest(self.root, path)
        self.rejected("FILE_COMMITMENT_MISMATCH", role="observations")
        f.manifest["files"]["observations.csv"]["row_count"] += 1
        f.write_manifest(self.root, path)
        self.rejected("INVALID_CONTRACT", role="manifest")

    def test_selector_file_hash_and_cross_file_payload_commitments(self):
        f = Archive()
        path = f.write(self.root)
        (path / "observations.csv").write_bytes((path / "observations.csv").read_bytes() + b"\n")
        self.rejected("FILE_COMMITMENT_MISMATCH", role="observations")
        f.observations[-1][5] = "6"
        f.write(self.root)
        self.rejected("PAYLOAD_MISMATCH", role="receipts")
        (path / "manifest.csv").write_bytes((path / "manifest.csv").read_bytes() + b"\n")
        self.rejected("FILE_COMMITMENT_MISMATCH", role="manifest")

    def test_present_body_truth_and_corrupt_hash(self):
        f = Archive()
        f.write(self.root, bodies=True)
        self.assertEqual(self.check()["entries"][0]["bodies"], {"verified": 6})
        first = next(iter(f.bodies))
        (self.root / "_raw/alfred" / (first + ".body")).write_bytes(b"{}")
        self.rejected("BODY_DIGEST_MISMATCH", role="raw_body")

    def test_valid_digest_body_with_different_payload_and_boolean_number(self):
        for i, changed in enumerate(("different", 1)):
            with self.subTest(case=i):
                root = self.root / str(i)
                f = Archive()
                receipt = f.receipts[0]
                payload = copy.deepcopy(receipt["payload_json"])
                if i == 0:
                    payload["seriess"][0]["title"] = changed
                else:
                    payload["seriess"][0]["extra"]["flag"] = changed
                body = jc(payload).encode()
                receipt["entity_sha256"] = sha(body)
                f.bodies = {sha(body): body}
                f.write(root, bodies=True)
                self.rejected("PAYLOAD_MISMATCH", role="raw_body", root=root)

    def test_legacy_withheld_and_unknown_status_not_upgraded(self):
        f = Archive()
        for i, kind in enumerate(("unavailable_legacy_json", "withheld_sensitive_entity")):
            f.receipts[i].update(body_kind=kind, entity_sha256=None, status_code=None)
        f.write(self.root)
        report = self.check()
        self.assertEqual(report["exit"], 0)
        self.assertEqual(report["entries"][0]["bodies"], {"not_applicable": 2, "raw_bytes_not_distributed": 4})

    def test_unreferenced_raw_body_rejects(self):
        Archive().write(self.root)
        path = self.root / "_raw/alfred" / ("a" * 64 + ".body")
        path.parent.mkdir(parents=True)
        path.write_bytes(b"{}")
        self.rejected("UNVERIFIED_OR_ORPHAN_BODY")


class V3ResourceAssociationTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix="abacus-csv-v3-case-", dir=WORK)
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name).resolve()

    def check(self):
        with gate.OfflineGuard().watching():
            return RUNTIME.validate(self.root)

    def test_selected_legacy_snapshot_cannot_satisfy_active_resources(self):
        Archive().write(self.root)
        report = self.check()
        self.assertEqual(report["exit"], 1, report)
        selected = next(entry for entry in report["entries"] if entry["entry"] == "selected")
        self.assertEqual(selected["code"], "INCOMPATIBLE_RESOURCES", report)

    def test_current_resource_label_cannot_reclassify_legacy_bytes(self):
        fixture = Archive()
        fixture.manifest["config_sha256"] = RUNTIME.resources.config_sha256
        fixture.manifest["resource_sha256"] = RUNTIME.resources.resource_sha256
        fixture.write(self.root)
        report = self.check()
        self.assertEqual(report["exit"], 1, report)
        self.assertTrue(any(entry["code"] == "INCOMPATIBLE_SCOPE" for entry in report["entries"]), report)

    def test_unknown_legacy_resource_identity_is_unresolved(self):
        fixture = Archive()
        fixture.manifest["resource_sha256"] = "9" * 64
        fixture.write(self.root)
        report = self.check()
        self.assertEqual(report["exit"], 1, report)
        self.assertTrue(any(entry["code"] == "UNRESOLVED_RESOURCES" for entry in report["entries"]), report)


class HistoricalDerivedTests(unittest.TestCase):
    def setUp(self):
        from abacus_core import derived

        self.project_root = PREPARED.project_root
        self.data_root = self.project_root / "data"
        self.resources = RUNTIME.historical_resources
        self.assertIsNotNone(self.resources)
        event_manifest = derived._read_manifest(gate.read_file(
            self.data_root / "derived/master_events.manifest.json"
        ))
        self.snapshot_resources = {}
        for source in event_manifest.derivation_identity.source_snapshots:
            path = self.data_root / "alfred/model_v1/snapshots" / source.snapshot_id / "manifest.csv"
            row = next(csv.DictReader(io.StringIO(gate.read_file(path).decode("utf-8"))))
            payload = json.loads(row["manifest_json"])
            self.snapshot_resources[source.snapshot_id] = (
                payload["config_sha256"], payload["resource_sha256"]
            )

    def test_retained_pair_validates_with_archived_binding(self):
        self.assertEqual(gate._validate_derived_pair(
            self.project_root, self.data_root, active=False, resources=self.resources,
            snapshot_resources=self.snapshot_resources,
        ), "ACCEPTED")

    def test_retained_pair_rejects_corrupted_binding(self):
        temporary = tempfile.TemporaryDirectory(prefix="abacus-csv-historical-derived-", dir=WORK)
        self.addCleanup(temporary.cleanup)
        root = Path(temporary.name).resolve()
        directory = root / "derived"
        directory.mkdir()
        for name in (
            "master_events.csv", "master_events.manifest.json",
            "master_features_model-v1-monthly-provisional-v1.csv",
            "master_features_model-v1-monthly-provisional-v1.manifest.json",
        ):
            shutil.copyfile(self.data_root / "derived" / name, directory / name)
        manifest_path = directory / "master_events.manifest.json"
        manifest = json.loads(manifest_path.read_text())
        manifest["derivation_identity"]["config_sha256"] = "0" * 64
        manifest_path.write_text(json.dumps(manifest, sort_keys=True, separators=(",", ":")))
        self.assertEqual(gate._validate_derived_pair(
            self.project_root, root, active=False, resources=self.resources,
            snapshot_resources=self.snapshot_resources,
        ), "DERIVED_STALE")


class GuardTests(unittest.TestCase):
    def caught_attempt(self, action, expected):
        guard = gate.OfflineGuard()
        with self.assertRaises(gate.GateError) as result:
            with guard.watching():
                try:
                    action()
                except Exception:
                    pass
        self.assertEqual(result.exception.code, expected)
        self.assertEqual(guard.attempts, {expected})

    def test_caught_network_attempt_still_fails(self):
        self.caught_attempt(lambda: socket.getaddrinfo("example.invalid", 443), "FORBIDDEN_NETWORK_ATTEMPT")

    def test_caught_key_lookup_still_fails_without_reading_value(self):
        self.caught_attempt(lambda: os.environ["FRED_API_KEY"], "FORBIDDEN_CREDENTIAL_ATTEMPT")

    def test_caught_envfile_open_still_fails_without_reading_file(self):
        self.caught_attempt(lambda: open(Path(WORK) / ".env", "rb"), "FORBIDDEN_CREDENTIAL_ATTEMPT")

    def test_caught_provider_attempt_still_fails_before_constructor(self):
        from abacus_core.alfred import AlfredClient
        self.caught_attempt(lambda: AlfredClient(key_provider=lambda: "NEVER_READ"), "FORBIDDEN_PROVIDER_ATTEMPT")

    def test_caught_fit_attempt_still_fails_before_body(self):
        called = []
        def fit():
            called.append(True)
        self.caught_attempt(fit, "FORBIDDEN_MODEL_ATTEMPT")
        self.assertEqual(called, [])

    def test_seam_is_denied_on_every_call_not_only_the_first(self):
        # The guard lets ordinary code switch its own event off after one call.
        # A seam must never do that: each attempt is still observed and denied.
        called = []
        def fit():
            called.append(True)
        guard = gate.OfflineGuard()
        with self.assertRaises(gate.GateError):
            with guard.watching():
                for _ in range(3):
                    try:
                        fit()
                    except Exception:
                        pass
        self.assertEqual(called, [])
        with self.assertRaises(gate.GateError):
            with gate.OfflineGuard().watching():
                try:
                    fit()
                except Exception:
                    pass
        self.assertEqual(called, [])

    def test_provider_name_outside_the_provider_module_is_allowed(self):
        # "fetch" is a seam only inside abacus_core.alfred; elsewhere it must run,
        # repeatedly, and ordinary functions must keep working after switch-off.
        def fetch():
            return 1
        def ordinary():
            return 2
        with gate.OfflineGuard().watching():
            self.assertEqual([fetch(), ordinary(), fetch(), ordinary()], [1, 2, 1, 2])

    def test_seam_in_another_thread_is_denied(self):
        import threading
        called = []
        def fit():
            called.append(True)
        def worker():
            try:
                fit()
            except Exception:
                pass
        guard = gate.OfflineGuard()
        with self.assertRaises(gate.GateError) as result:
            with guard.watching():
                thread = threading.Thread(target=worker)
                thread.start()
                thread.join()
        self.assertEqual((result.exception.code, called), ("FORBIDDEN_MODEL_ATTEMPT", []))

    def test_guard_releases_its_monitoring_tool(self):
        before = [sys.monitoring.get_tool(i) for i in range(6)]
        with gate.OfflineGuard().watching():
            self.assertIn("abacus-offline-guard", [sys.monitoring.get_tool(i) for i in range(6)])
        self.assertEqual(before, [sys.monitoring.get_tool(i) for i in range(6)])

    def test_caught_subprocess_attempt_still_fails(self):
        self.caught_attempt(lambda: subprocess.run([sys.executable, "-V"], check=True), "FORBIDDEN_PROCESS_ATTEMPT")


class DeliveryTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix="abacus-csv-gate-delivery-", dir=WORK)
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()
        self.clone = self.root / "allowed"
        self.clone.mkdir()
        source = PREPARED.script.parent.parent
        allowed = ["notebook/Abacus_Unified_STGNN_FINAL.ipynb", "notebook/Abacus_Unified_STGNN_FINAL.py", "README.md",
                   "data/README.md", "ci/check_csv_quality.py", "ci/test_csv_quality.py", "ci/requirements-csv-quality.lock",
                   ".github/workflows/csv-quality.yml", ".gitignore"]
        allowed += [str(path.relative_to(source)) for directory in ("src/abacus_core", "config", "resources/evidence")
                    for path in (source / directory).rglob("*")
                    if path.is_file() and path.suffix in (".py", ".json", ".md")]
        history = source / "resources/history/dm1-v1"
        if history.exists():
            allowed += [str(path.relative_to(source)) for path in history.rglob("*")
                        if path.is_file() and path.suffix in (".json", ".md")]
        for name in allowed:
            target = self.clone / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source / name, target)
        # These delivery tests exercise the independent legacy fixture tree.
        # Bind the clone's active resource paths to the archived v1 bytes so a
        # synthetic two-series archive is validated as its declared scope.
        if history.exists():
            for resource in gate.resource_set(history).files:
                target = self.clone / resource.path
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(resource.content)
        self.notebook = self.clone / "notebook/Abacus_Unified_STGNN_FINAL.ipynb"
        self.script = self.notebook.with_suffix(".py")

    def run_gate(self, *, cwd=None, extra_environment=None, require_derived=False, parity_only=False):
        env = gate.isolated_environment(self.root)
        env.update(extra_environment or {})
        command = [sys.executable, "-I", "-B", str(self.clone / "ci/check_csv_quality.py"),
            "--notebook", str(self.notebook), "--script", str(self.script), "--data-root", str(self.clone / "data"),
            "--scratch-root", str(self.root / "run")]
        if require_derived:
            command.append("--require-derived")
        if parity_only:
            command.append("--parity-only")
        result = subprocess.run(command, cwd=cwd or self.root, env=env, capture_output=True, timeout=300)
        return result, json.loads(result.stdout)

    def test_actual_allowlist_tree_from_changed_cwd_and_ambient_decoys(self):
        Archive().write(self.clone / "data")
        decoy = self.root / "decoy"
        (decoy / "src/abacus_core").mkdir(parents=True)
        (decoy / "src/abacus_core/__init__.py").write_text("raise RuntimeError('DECOY_EXECUTED')\n")
        (decoy / "config").mkdir()
        (decoy / "config/alfred_series.json").write_text("DECOY_RESOURCE")
        (decoy / "jupyter_nbconvert_config.py").write_text("raise RuntimeError('DECOY_CONFIG')\n")
        before = {str(p.relative_to(self.clone)): sha(p.read_bytes()) for p in self.clone.rglob("*") if p.is_file()}
        result, report = self.run_gate(cwd=decoy, extra_environment={"PYTHONPATH": str(decoy / "src"), "JUPYTER_CONFIG_DIR": str(decoy)})
        self.assertEqual((result.returncode, report["exit"], report["accepted"]), (0, 0, 1))
        self.assertEqual(result.stderr, b"")
        self.assertEqual(before, {str(p.relative_to(self.clone)): sha(p.read_bytes()) for p in self.clone.rglob("*") if p.is_file()})
        self.assertTrue((self.clone / "src/abacus_core/cache.py").is_file())
        self.assertTrue((self.clone / "config/alfred_series.json").is_file())

    def test_missing_actual_data_fails_in_allowlist_tree(self):
        result, report = self.run_gate()
        self.assertEqual((result.returncode, report["exit"]), (1, 1))
        self.assertEqual(report["entries"][0]["code"], "DATASET_MISSING")

    def test_require_derived_rejects_source_only_delivery(self):
        Archive().write(self.clone / "data")
        result, report = self.run_gate(require_derived=True)
        self.assertEqual((result.returncode, report["exit"]), (1, 1))
        self.assertTrue(any(entry["code"] == "DERIVED_MISSING" for entry in report["entries"]), report)

    def test_present_derived_pair_is_replayed_and_corruption_rejected(self):
        Archive().write(self.clone / "data")
        derived = self.clone / "data/derived-v5"
        derived.mkdir()
        for relative in gate.ACTIVE_DERIVED_FILES:
            (derived / Path(relative).name).write_bytes(b"corrupt\n")
        result, report = self.run_gate()
        self.assertEqual((result.returncode, report["exit"]), (1, 1))
        self.assertTrue(any(entry["code"] == "DERIVED_INVALID" for entry in report["entries"]), report)

    def test_partial_derived_pair_is_rejected_in_child_gate(self):
        Archive().write(self.clone / "data")
        derived = self.clone / "data/derived"
        derived.mkdir()
        (derived / "master_events.csv").write_bytes(b"partial\n")
        result, report = self.run_gate()
        self.assertEqual((result.returncode, report["exit"]), (1, 1))
        self.assertTrue(any(entry["code"] == "DERIVED_INCOMPLETE" for entry in report["entries"]), report)

    def test_unknown_derived_csv_is_rejected_in_child_gate(self):
        Archive().write(self.clone / "data")
        derived = self.clone / "data/derived"
        derived.mkdir()
        (derived / "unexpected.csv").write_bytes(b"unknown\n")
        result, report = self.run_gate()
        self.assertEqual((result.returncode, report["exit"]), (1, 1))
        self.assertTrue(any(entry["code"] == "UNKNOWN_CSV" for entry in report["entries"]), report)

    def test_parity_only_checks_the_export_and_skips_the_data_replay(self):
        # No data directory exists: a replay would report DATASET_MISSING.
        result, report = self.run_gate(require_derived=True, parity_only=True)
        self.assertEqual((result.returncode, report["exit"], report["mode"]), (0, 0, "parity-only"))
        self.assertNotIn("entries", report)
        self.assertEqual(report["script_sha256"], sha(self.script.read_bytes()))

    def test_parity_only_still_rejects_a_mismatched_export(self):
        self.script.write_bytes(self.script.read_bytes() + b"\nraise RuntimeError('MUST_NOT_EXECUTE')\n")
        result, report = self.run_gate(parity_only=True)
        self.assertEqual((result.returncode, report["code"]), (2, "EXPORT_MISMATCH"))

    def test_mismatched_export_fails_before_recovery(self):
        self.script.write_bytes(self.script.read_bytes() + b"\nraise RuntimeError('MUST_NOT_EXECUTE')\n")
        result, report = self.run_gate()
        self.assertEqual((result.returncode, report["code"]), (2, "EXPORT_MISMATCH"))
        self.assertFalse((self.root / "run/recovered").exists())

    def test_damaged_notebook_fails_before_recovery(self):
        self.notebook.write_bytes(b"{}")
        result, report = self.run_gate()
        self.assertEqual(result.returncode, 2)
        self.assertFalse((self.root / "run/recovered").exists())

    def test_wrong_root_and_symlink_inputs_fail_setup(self):
        target = self.notebook.with_name("other.ipynb")
        self.notebook.rename(target)
        self.notebook.symlink_to(target)
        result, report = self.run_gate()
        self.assertEqual((result.returncode, report["code"]), (2, "UNSAFE_PATH"))

    def test_overlapping_roots_fail_before_any_mutation_or_child(self):
        base = self.root / "overlap"
        base.mkdir()
        (base / "README.md").write_bytes(b"existing data must remain unchanged\n")
        for data, scratch in ((base, base), (base, base / "child"), (base / "child", base)):
            with self.subTest(nesting=(data.name, scratch.name)):
                before = {str(p.relative_to(self.root)): p.read_bytes() if p.is_file() else None
                          for p in self.root.rglob("*")}
                output = io.StringIO()
                with patch.object(gate, "child", side_effect=AssertionError("child must not start")) as child:
                    with redirect_stdout(output):
                        status = gate.main(["--notebook", str(self.notebook), "--script", str(self.script),
                            "--data-root", str(data), "--scratch-root", str(scratch)])
                    child.assert_not_called()
                self.assertEqual((status, json.loads(output.getvalue())["code"]), (2, "OVERLAPPING_ROOTS"))
                self.assertEqual(before, {str(p.relative_to(self.root)): p.read_bytes() if p.is_file() else None
                                         for p in self.root.rglob("*")})

    def test_modified_evidence_fails_even_with_matching_notebook_export(self):
        excerpt = self.clone / "resources/evidence/combined.excerpt.md"
        excerpt.write_bytes(excerpt.read_bytes() + b"\nchanged evidence\n")
        result, report = self.run_gate()
        self.assertEqual(result.returncode, 2)
        self.assertEqual(report["code"], "RESOURCE_COMMITMENT_MISMATCH")

    def test_gate_does_not_execute_notebook_or_export(self):
        Archive().write(self.clone / "data")
        notebook = json.loads(self.notebook.read_bytes())
        notebook["cells"][1]["source"] = "raise RuntimeError('NOTEBOOK_MUST_NOT_EXECUTE')\n"
        self.notebook.write_text(json.dumps(notebook))
        self.render()
        result, report = self.run_gate()
        self.assertEqual((result.returncode, report["accepted"]), (0, 1))

    def render(self):
        # Actual pinned exporter; the gate independently verifies its output.
        import nbformat
        from nbconvert.exporters import PythonExporter
        from traitlets.config import Config
        stock = Path(sys.prefix) / "share/jupyter/nbconvert/templates"
        exporter = PythonExporter(config=Config(), template_paths=[str(stock / "python"), str(stock / "base"), str(stock)],
                                  extra_template_basedirs=[], extra_template_paths=[])
        with redirect_stderr(io.StringIO()), gate.OfflineGuard().watching():
            body, _ = exporter.from_notebook_node(nbformat.reads(self.notebook.read_text(), as_version=4))
        self.script.write_bytes(body.encode())

    def test_compatible_checker_update_replays_unchanged_archival_origin(self):
        Archive().write(self.clone / "data")
        before = {p: p.read_bytes() for p in (self.clone / "data").rglob("*") if p.is_file()}
        checker = self.clone / "src/abacus_core/cache.py"
        checker.write_bytes(checker.read_bytes() + b"\n# Compatible reader revision.\n")
        result, report = self.run_gate()
        self.assertEqual((result.returncode, report["exit"]), (0, 0))
        self.assertEqual(before, {p: p.read_bytes() for p in (self.clone / "data").rglob("*") if p.is_file()})


class SelectedSnapshotPassThroughTests(unittest.TestCase):
    """The active-pair check receives the catalog's verified selection instead of replaying it."""

    def test_active_pair_check_forwards_the_selected_snapshot(self):
        from unittest.mock import patch
        sentinel = object()
        with patch("abacus_core.materialize.load_published_features", return_value=object()) as loader:
            code = gate._validate_derived_pair(
                Path("/nonexistent"), Path("/nonexistent"), active=True, resources=None,
                snapshot_resources={}, snapshot=sentinel)
        self.assertEqual(code, "ACCEPTED")
        self.assertIs(loader.call_args.kwargs["snapshot"], sentinel)

    def test_validate_derived_threads_selection_to_active_pair_only(self):
        from types import SimpleNamespace
        from unittest.mock import patch
        sentinel = object()
        calls = []

        def fake_pair(project_root, root, *, active, resources, snapshot_resources, snapshot=None):
            calls.append((active, snapshot))
            return "ACCEPTED"

        with patch.object(gate, "_validate_derived_pair", side_effect=fake_pair):
            gate.validate_derived(
                Path("/nonexistent"), Path("/nonexistent"),
                set(gate.ACTIVE_DERIVED_FILES) | set(gate.LEGACY_DERIVED_FILES),
                SimpleNamespace(schema="abacus-macro-data-contract-v3"),
                None, None, {}, require_derived=True, selected_snapshot=sentinel)
        self.assertEqual(sorted(calls, key=lambda c: c[0]), [(False, None), (True, sentinel)])


def main():
    global RUNTIME, FIXTURE_RUNTIME, PREPARED, WORK, FIXTURE_RESOURCES
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("notebook", "script", "scratch-root"):
        parser.add_argument("--" + name, required=True)
    args = parser.parse_args()
    try:
        WORK = gate.absolute(args.scratch_root)
        gate.require(not WORK.exists() and WORK.parent.is_dir(), "SCRATCH_MUST_BE_NEW")
        WORK.mkdir(mode=0o700)
        PREPARED = gate.prepare_delivery(gate.absolute(args.notebook), gate.absolute(args.script), WORK / "bootstrap")
        with gate.OfflineGuard().watching():
            RUNTIME = gate.load_runtime(PREPARED)
        FIXTURE_RESOURCES = RUNTIME.historical_resources or RUNTIME.resources
        FIXTURE_RUNTIME = gate.Runtime(
            FIXTURE_RESOURCES, None, RUNTIME.commitments, RUNTIME.project_root,
        )
    except Exception as error:
        print(json.dumps({
            "exit": 2,
            "code": "TEST_SETUP_FAILED",
            "detail": getattr(error, "code", type(error).__name__),
            "role": getattr(error, "role", "setup"),
        }, sort_keys=True))
        return 2
    suite = unittest.defaultTestLoader.loadTestsFromModule(sys.modules[__name__])
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    successful = result.wasSuccessful() and result.testsRun > 0 and not result.skipped and not result.expectedFailures
    print(jc({"tests": result.testsRun, "skips": len(result.skipped), "failures": len(result.failures),
              "errors": len(result.errors), "expected_failures": len(result.expectedFailures), "exit": 0 if successful else 1}))
    return 0 if successful else 1


if __name__ == "__main__":
    raise SystemExit(main())
