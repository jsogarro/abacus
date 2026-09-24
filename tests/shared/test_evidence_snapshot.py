"""Independent byte commitments and synthetic failure cases for local authoring.

Real research is read only, freshly captured and rechecked, never restored. All
failure injection uses synthetic research under /tmp/abacus-evidence-snapshot-*.
"""
from __future__ import annotations

import copy
import hashlib
import json
import os
import re
import socket
import sys
import tempfile
import unittest
from contextlib import ExitStack
from dataclasses import FrozenInstanceError, replace
from pathlib import Path
from unittest.mock import patch

from abacus_core.series import SeriesConfigError, canonical_config_digest, validate_series_config

ROOT = Path(__file__).resolve().parents[2]
LEGACY_ROOT = ROOT / "resources/history/dm1-v1"
sys.path.insert(0, str(ROOT / "notebook"))
import _snapshot_evidence as evidence

CONFIG_HASHES = {
    "config/alfred_series.json": "fba3b57245545917162f07ed1090f262cc7cf39121c8cf2c650ac207a3d82663",
    "config/macro_data_contract.json": "dba329048d462ac2ceffd6129ce3be0ad2fbc17033bdffd14974f3869daaabc7",
}
# Decode line boundaries independently, on bytes, including the Unicode line
# separators recognized by the central validator. Offsets are not text indices.
BREAK = re.compile(rb"\r\n|[\n\r\v\f\x1c-\x1e]|\xc2\x85|\xe2\x80[\xa8\xa9]")


def sha(data):
    return hashlib.sha256(data).hexdigest()


def byte_lines(data):
    result = []
    start = 0
    for match in BREAK.finditer(data):
        result.append((start, match.end(), data[start:match.start()].decode("utf-8")))
        start = match.end()
    if start < len(data):
        result.append((start, len(data), data[start:].decode("utf-8")))
    return result


def declarations():
    return tuple(json.loads((LEGACY_ROOT / path).read_bytes()) for path in CONFIG_HASHES)


def references(registry, contract):
    return ([ref for row in registry["series"] for ref in row["evidence"]]
            + [item["evidence"] for item in contract["excluded_inputs"]])


def synthetic_sources(registry, contract, ending="\n", final_newline=True):
    lines = {
        "combined": [
            "# Synthetic combined source", "", "Synthetic scope caveat: π, é, Δ; no qualification.", "",
            "## Synthetic definitions", "### 1.1 Targets and evidence rules", "",
            "Synthetic definition caveat.", "", "## Appendix E. Coverage reconciliation and limits",
            "### Synthetic remaining limits", "", "Synthetic coverage caveat.", "",
            "## Appendix F. Data feasibility and release contract", "", "Synthetic release caveat.", "",
        ],
        "companion": [
            "# Synthetic companion source", "", "Synthetic scope caveat.", "",
            "## How to use this document", "", "- Synthetic glossary caveat.", "",
        ],
    }
    for content in lines.values():
        content.extend(["## Unreferenced section", "", "UNRELATED_SENTINEL must be omitted.", "",
                        "## Referenced section", "", "Synthetic local caveat.", "",
                        "| Locator | Identifier | Detail |", "| --- | --- | --- |"])
    for row in registry["series"]:
        for ref in row["evidence"]:
            lines[ref["document"]].append(f"{ref['locator']} | {row['id']} | synthetic evidence π")
    for item in contract["excluded_inputs"]:
        ref = item["evidence"]
        lines[ref["document"]].append(f"{ref['locator']} | synthetic exclusion")
    duplicate = "| D11  | CF4  UNRATE | synthetic identical duplicate π"
    lines["combined"].extend([duplicate, "| UNREFERENCED_ROW | omit | omit |", duplicate])
    return {name: (ending.join(content) + (ending if final_newline else "")).encode("utf-8")
            for name, content in lines.items()}


def write_fixture(root, *, ending="\n", final_newline=True):
    registry, contract = declarations()
    (root / "config").mkdir(parents=True)
    for path in CONFIG_HASHES:
        (root / path).write_bytes((LEGACY_ROOT / path).read_bytes())
    for name, data in synthetic_sources(registry, contract, ending, final_newline).items():
        path = root / registry["evidence_documents"][name]
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    return registry, contract


class CommitmentAssertions:
    def verify_commitments(self, source_root, snapshot, *, expected_registry_count=38):
        registry, contract = (json.loads((source_root / path).read_bytes()) for path in CONFIG_HASHES)
        manifest = json.loads(snapshot.resources[-1].data)
        resources = {resource.path: resource.data for resource in snapshot.resources}
        self.assertEqual(manifest["schema"], "abacus-evidence-snapshot-v1")
        self.assertEqual(manifest["kind"], "labeled_excerpts_not_full_documents")
        self.assertEqual(manifest["byte_offsets"], "zero_based_half_open")
        self.assertEqual(manifest["source_lines"], "one_based_str_splitlines")
        self.assertEqual(manifest["locator_spans"], "zero_based_indices_into_document_spans")
        self.assertEqual(manifest["registry_count"], expected_registry_count)
        self.assertEqual(manifest["exclusion_count"], len(contract["excluded_inputs"]))
        self.assertEqual(manifest["canonical_config_sha256"], canonical_config_digest(registry, contract))
        self.assertEqual([c["path"] for c in manifest["config_files"]], list(CONFIG_HASHES))
        for commitment in manifest["config_files"]:
            data = (source_root / commitment["path"]).read_bytes()
            self.assertEqual(commitment, {"path": commitment["path"], "byte_length": len(data), "sha256": sha(data)})
        self.assertEqual([doc["name"] for doc in manifest["documents"]], ["combined", "companion"])
        for doc in manifest["documents"]:
            self.assertEqual(doc["original"]["path"], registry["evidence_documents"][doc["name"]])
            original = (source_root / doc["original"]["path"]).read_bytes()
            excerpt = resources[doc["excerpt"]["path"]]
            self.assertIn(b"EVIDENCE EXCERPT", excerpt)
            self.assertIn(b"NOT THE FULL DOCUMENT", excerpt)
            for commitment, data in ((doc["original"], original), (doc["excerpt"], excerpt)):
                self.assertEqual(commitment["sha256"], sha(data))
                self.assertEqual(commitment["byte_length"], len(data))
            lines = byte_lines(original)
            line_to_span = {}
            previous_source = previous_excerpt = 0
            labels = bytearray()
            self.assertTrue(doc["spans"])
            for index, span in enumerate(doc["spans"]):
                start, end, _ = lines[span["source_line"] - 1]
                self.assertEqual((span["source_byte_start"], span["source_byte_end"]), (start, end))
                self.assertGreater(span["source_line"], previous_source)
                self.assertGreaterEqual(span["excerpt_byte_start"], previous_excerpt)
                labels.extend(excerpt[previous_excerpt:span["excerpt_byte_start"]])
                self.assertEqual(original[start:end], excerpt[span["excerpt_byte_start"]:span["excerpt_byte_end"]])
                self.assertEqual(span["excerpt_byte_end"] - span["excerpt_byte_start"], end - start)
                self.assertEqual(span["sha256"], sha(original[start:end]))
                previous_source, previous_excerpt = span["source_line"], span["excerpt_byte_end"]
                line_to_span[span["source_line"]] = index
            labels.extend(excerpt[previous_excerpt:])
            # Everything not committed to a source span is an explicit comment label.
            self.assertEqual(re.sub(rb"<!--.*?-->\n\n?", b"", bytes(labels), flags=re.S), b"")
            locators = {ref["locator"] for ref in references(registry, contract) if ref["document"] == doc["name"]}
            self.assertEqual(set(doc["locators"]), locators)
            for locator in locators:
                expected = [i + 1 for i, (_, _, line) in enumerate(lines) if locator in line]
                self.assertTrue(expected, locator)
                self.assertEqual(doc["locators"][locator], [line_to_span[line] for line in expected])
                self.assertEqual([line for _, _, line in lines if locator in line],
                                 [line for line in excerpt.decode("utf-8").splitlines() if locator in line])
        validate_series_config(registry, contract, evidence_documents=snapshot.evidence_documents())


class EvidenceSnapshotTests(CommitmentAssertions, unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix="abacus-evidence-snapshot-", dir="/tmp")
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name).resolve()
        self.source = self.root / "source"
        self.output = self.root / "output"
        self.output.mkdir()
        self.registry, self.contract = write_fixture(self.source)
        self.candidate = evidence.capture_snapshot(source_root=self.source)
        self.combined = self.source / self.registry["evidence_documents"]["combined"]
        self.original_inputs = {item.path: item.data for item in self.candidate.inputs}

    def publish(self, candidate=None):
        evidence.publish_snapshot(candidate or self.candidate, source_root=self.source, resource_root=self.output)

    def check(self):
        return evidence.recheck_snapshot(source_root=self.source, resource_root=self.output)

    def output_bytes(self):
        return {p: (self.output / p).read_bytes() for p in evidence.RESOURCE_PATHS if (self.output / p).is_file()}

    def assert_inputs_unchanged(self):
        self.assertEqual({p: (self.source / p).read_bytes() for p in self.original_inputs}, self.original_inputs)

    def test_independent_byte_line_hash_and_locator_commitments(self):
        self.verify_commitments(self.source, self.candidate)
        self.assert_inputs_unchanged()

    def test_all_84_references_and_all_38_rows_use_central_full_excerpt_validation(self):
        self.assertEqual(len(self.registry["series"]), 38)
        self.assertEqual(len(references(self.registry, self.contract)), 84)
        full = {name: (self.source / path).read_bytes().decode("utf-8")
                for name, path in self.registry["evidence_documents"].items()}
        for documents in (full, self.candidate.evidence_documents()):
            self.assertIsNone(validate_series_config(self.registry, self.contract, evidence_documents=documents))
        for index in range(84):
            registry, contract = copy.deepcopy((self.registry, self.contract))
            references(registry, contract)[index]["locator"] = "ABSENT_LOCATOR_CANARY"
            for documents in (full, self.candidate.evidence_documents()):
                with self.subTest(reference=index), self.assertRaisesRegex(
                    SeriesConfigError, "^Evidence locator does not resolve locally$"
                ):
                    validate_series_config(registry, contract, evidence_documents=documents)

    def test_exact_id_negative_unrat_cannot_reuse_unrate_lines(self):
        registry, contract = copy.deepcopy((self.registry, self.contract))
        row = next(row for row in registry["series"] if row["id"] == "UNRATE")
        row.update(id="UNRAT", source_url="https://fred.stlouisfed.org/series/UNRAT")
        contract["selection"]["model_v1"] = ["CPIAUCSL", "UNRAT"]
        full = {name: (self.source / path).read_bytes().decode("utf-8")
                for name, path in registry["evidence_documents"].items()}
        for documents in (full, self.candidate.evidence_documents()):
            with self.assertRaisesRegex(SeriesConfigError, "^Evidence does not name the exact series$"):
                validate_series_config(registry, contract, evidence_documents=documents)

    def test_repeated_locators_and_identical_lines_and_multiple_hits_are_retained(self):
        self.verify_commitments(self.source, self.candidate)
        manifest = json.loads(self.candidate.resources[-1].data)
        doc = manifest["documents"][0]
        duplicate = "| D11  | CF4  UNRATE | synthetic identical duplicate π"
        text = self.candidate.evidence_documents()["combined"]
        self.assertEqual(text.splitlines().count(duplicate), 2)
        overlap = set(doc["locators"]["| D11 "]) & set(doc["locators"]["| CF4 "])
        self.assertEqual(len(overlap), 2)
        self.assertGreater(len(doc["locators"]["| CF4 "]), 5)

    def test_enclosing_headings_caveats_table_headers_and_omissions(self):
        for text in self.candidate.evidence_documents().values():
            self.assertIn("# Synthetic", text)
            self.assertIn("Synthetic scope caveat.", text.replace("Synthetic scope caveat: π, é, Δ; no qualification.", "Synthetic scope caveat."))
            self.assertIn("Synthetic local caveat.", text)
            self.assertIn("| Locator | Identifier | Detail |", text)
            self.assertIn("| --- | --- | --- |", text)
            self.assertNotIn("UNRELATED_SENTINEL", text)
            self.assertNotIn("UNREFERENCED_ROW", text)
        combined = self.candidate.evidence_documents()["combined"]
        for label in ("Synthetic definition caveat.", "Synthetic coverage caveat.", "Synthetic release caveat."):
            self.assertIn(label, combined)
        self.assertIn("- Synthetic glossary caveat.", self.candidate.evidence_documents()["companion"])

    def test_utf8_all_line_endings_empty_lines_and_unterminated_last_match(self):
        endings = ("\n", "\r\n", "\r", "\v", "\f", "\x1c", "\x1d", "\x1e", "\x85", "\u2028", "\u2029")
        for number, ending in enumerate(endings):
            for final_newline in (True, False):
                with self.subTest(ending=repr(ending), final_newline=final_newline):
                    root = self.root / f"lines-{number}-{final_newline}"
                    write_fixture(root, ending=ending, final_newline=final_newline)
                    candidate = evidence.capture_snapshot(source_root=root)
                    self.verify_commitments(root, candidate)
                    last = b"synthetic identical duplicate \xcf\x80" + (ending.encode("utf-8") if final_newline else b"")
                    self.assertTrue(candidate.resources[0].data.endswith(last))

    def test_determinism_and_immutable_capture_and_identical_publication_do_not_write(self):
        self.assertEqual(evidence.capture_snapshot(source_root=self.source), self.candidate)
        with self.assertRaises(FrozenInstanceError):
            self.candidate.resources = ()
        texts = self.candidate.evidence_documents()
        texts["combined"] = "mutated caller copy"
        self.assertNotEqual(texts, self.candidate.evidence_documents())
        self.publish()
        before = {p: (self.output / p).stat() for p in evidence.RESOURCE_PATHS}
        real_open = Path.open

        def deny_writes(path, mode="r", *args, **kwargs):
            self.assertNotIn("x", mode)
            self.assertNotIn("w", mode)
            return real_open(path, mode, *args, **kwargs)

        with patch.object(Path, "open", deny_writes):
            self.publish()
            self.assertEqual(self.check(), self.candidate)
        self.assertEqual({p: (self.output / p).stat() for p in evidence.RESOURCE_PATHS}, before)

    def test_original_or_config_drift_before_publication_is_not_restored(self):
        for number, item in enumerate(self.candidate.inputs):
            source = self.root / f"drift-{number}"
            write_fixture(source)
            candidate = evidence.capture_snapshot(source_root=source)
            path = source / item.path
            changed = path.read_bytes() + b"\nUSER_EDIT_CANARY\n"
            path.write_bytes(changed)
            with self.subTest(path=item.path), self.assertRaisesRegex(evidence.SnapshotError, "Input drift"):
                evidence.publish_snapshot(candidate, source_root=source, resource_root=self.output)
            self.assertEqual(path.read_bytes(), changed)
            self.assertEqual(self.output_bytes(), {})

    def test_drift_between_original_reads_rejects_incoherent_capture(self):
        read = evidence._read
        companion = self.registry["evidence_documents"]["companion"]
        changed = self.combined.read_bytes() + b"\nuser concurrent edit\n"

        def edit_after_read(root, path):
            value = read(root, path)
            if path == companion:
                self.combined.write_bytes(changed)
            return value

        with patch.object(evidence, "_read", side_effect=edit_after_read), self.assertRaisesRegex(
            evidence.SnapshotError, "Input drift"
        ):
            evidence.capture_snapshot(source_root=self.source)
        self.assertEqual(self.combined.read_bytes(), changed)

    def test_drift_inside_single_file_read_rejects_even_same_length_change(self):
        fstat = os.fstat
        inode = self.combined.stat().st_ino
        changed = self.combined.read_bytes().replace(b"synthetic evidence", b"synthetic EVIDENCE")
        self.assertEqual(len(changed), len(self.combined.read_bytes()))
        edited = False

        def concurrent_edit(fd):
            nonlocal edited
            before = fstat(fd)
            if before.st_ino == inode and not edited:
                edited = True
                self.combined.write_bytes(changed)
            return before

        with patch.object(os, "fstat", side_effect=concurrent_edit), self.assertRaisesRegex(
            evidence.SnapshotError, "Input drift while reading"
        ):
            evidence.capture_snapshot(source_root=self.source)
        self.assertTrue(edited)
        self.assertEqual(self.combined.read_bytes(), changed)

    def test_drift_during_central_validation_rejects_candidate(self):
        changed = self.combined.read_bytes() + b"\nConcurrent user edit.\n"

        def validate_and_edit(*args, **kwargs):
            validate_series_config(*args, **kwargs)
            self.combined.write_bytes(changed)

        with patch.object(evidence, "validate_series_config", side_effect=validate_and_edit), self.assertRaisesRegex(
            evidence.SnapshotError, "Input drift"
        ):
            evidence.capture_snapshot(source_root=self.source)
        self.assertEqual(self.combined.read_bytes(), changed)

    def test_existing_partial_even_identical_resources_are_rejected_unchanged(self):
        for number, resource in enumerate(self.candidate.resources):
            output = self.root / f"partial-{number}"
            path = output / resource.path
            path.parent.mkdir(parents=True)
            path.write_bytes(resource.data)
            with self.subTest(path=resource.path), self.assertRaises(evidence.SnapshotError):
                evidence.publish_snapshot(self.candidate, source_root=self.source, resource_root=output)
            self.assertEqual(path.read_bytes(), resource.data)
            self.assertEqual([p for p in output.rglob("*") if p.is_file()], [path])
        self.assert_inputs_unchanged()

    def test_conflicting_each_resource_rejects_and_preserves_every_existing_byte(self):
        for number, resource in enumerate(self.candidate.resources):
            output = self.root / f"conflict-{number}"
            output.mkdir()
            evidence.publish_snapshot(self.candidate, source_root=self.source, resource_root=output)
            path = output / resource.path
            path.write_bytes(path.read_bytes() + b"\nUSER_RESOURCE_EDIT\n")
            before = {p: (output / p).read_bytes() for p in evidence.RESOURCE_PATHS}
            with self.subTest(path=resource.path), self.assertRaises(evidence.SnapshotError):
                evidence.publish_snapshot(self.candidate, source_root=self.source, resource_root=output)
            self.assertEqual({p: (output / p).read_bytes() for p in evidence.RESOURCE_PATHS}, before)
        self.assert_inputs_unchanged()

    def test_recheck_rereads_after_prior_success_without_overwriting_current_inputs(self):
        self.publish()
        self.check()
        before = self.output_bytes()
        changed = self.combined.read_bytes() + b"\nNew user context.\n"
        self.combined.write_bytes(changed)
        with self.assertRaises(evidence.SnapshotError):
            self.check()
        self.assertEqual(self.output_bytes(), before)
        self.assertEqual(self.combined.read_bytes(), changed)

    def test_config_whitespace_drift_invalidates_frozen_byte_commitment(self):
        self.publish()
        self.check()
        path = self.source / "config/alfred_series.json"
        path.write_bytes(path.read_bytes() + b"\n")
        with self.assertRaisesRegex(evidence.SnapshotError, "Resource conflicts"):
            self.check()

    def test_recheck_reads_every_resource_after_prior_success(self):
        for number, resource in enumerate(self.candidate.resources):
            output = self.root / f"recheck-{number}"
            output.mkdir()
            evidence.publish_snapshot(self.candidate, source_root=self.source, resource_root=output)
            evidence.recheck_snapshot(source_root=self.source, resource_root=output)
            path = output / resource.path
            changed = path.read_bytes() + b"\nuser resource edit\n"
            path.write_bytes(changed)
            with self.subTest(path=resource.path), self.assertRaises(evidence.SnapshotError):
                evidence.recheck_snapshot(source_root=self.source, resource_root=output)
            self.assertEqual(path.read_bytes(), changed)

    def test_manifest_offsets_lines_locator_map_and_all_hashes_are_enforced(self):
        self.publish()
        pristine = json.loads(self.candidate.resources[-1].data)
        edits = (
            lambda m: m["documents"][0]["spans"][0].update(source_byte_start=1),
            lambda m: m["documents"][0]["spans"][0].update(source_byte_end=1),
            lambda m: m["documents"][0]["spans"][0].update(source_line=2),
            lambda m: m["documents"][0]["spans"][0].update(excerpt_byte_start=1),
            lambda m: m["documents"][0]["spans"][0].update(excerpt_byte_end=1),
            lambda m: m["documents"][0]["spans"][0].update(sha256="0" * 64),
            lambda m: m["documents"][0]["locators"].update({"| D11 ": [0]}),
            lambda m: m["documents"][0]["excerpt"].update(sha256="0" * 64),
            lambda m: m["documents"][0]["original"].update(sha256="0" * 64),
            lambda m: m["config_files"][0].update(sha256="0" * 64),
        )
        path = self.output / evidence.RESOURCE_PATHS[-1]
        for index, edit in enumerate(edits):
            manifest = copy.deepcopy(pristine)
            edit(manifest)
            changed = (json.dumps(manifest, sort_keys=True, indent=2, ensure_ascii=False) + "\n").encode("utf-8")
            path.write_bytes(changed)
            with self.subTest(mutation=index), self.assertRaises(evidence.SnapshotError):
                self.check()
            self.assertEqual(path.read_bytes(), changed)

    def test_fsync_failure_at_each_publication_boundary_cleans_only_own_files(self):
        for fail_at in (1, 2, 3):
            count = 0

            def fail(fd):
                nonlocal count
                count += 1
                if count == fail_at:
                    raise OSError("injected fsync failure")

            with self.subTest(boundary=fail_at), patch.object(os, "fsync", side_effect=fail), self.assertRaises(OSError):
                self.publish()
            self.assertEqual(count, fail_at)
            self.assertEqual(self.output_bytes(), {})
        self.assert_inputs_unchanged()

    def test_partial_write_failure_cleans_own_partial_file(self):
        real_open = Path.open

        def partial_open(path, mode="r", *args, **kwargs):
            stream = real_open(path, mode, *args, **kwargs)
            if mode == "xb":
                write = stream.write

                def partial(data):
                    write(data[:17])
                    stream.flush()
                    raise OSError("injected partial write")

                stream.write = partial
            return stream

        with patch.object(Path, "open", partial_open), self.assertRaises(OSError):
            self.publish()
        self.assertEqual(self.output_bytes(), {})
        self.assert_inputs_unchanged()

    def test_competing_exclusive_creation_at_each_output_never_overwrites_foreign_bytes(self):
        real_open = Path.open
        for number, resource in enumerate(self.candidate.resources):
            output = self.root / f"race-{number}"
            output.mkdir()
            contested = output / resource.path

            def competing_open(path, mode="r", *args, **kwargs):
                if path == contested and mode == "xb":
                    with real_open(path, "xb") as foreign:
                        foreign.write(b"foreign writer")
                return real_open(path, mode, *args, **kwargs)

            with self.subTest(path=resource.path), patch.object(Path, "open", competing_open), self.assertRaises(FileExistsError):
                evidence.publish_snapshot(self.candidate, source_root=self.source, resource_root=output)
            self.assertEqual(contested.read_bytes(), b"foreign writer")
            self.assertEqual([p for p in output.rglob("*") if p.is_file()], [contested])
        self.assert_inputs_unchanged()

    def test_cleanup_preserves_competing_edits_or_replaced_inodes(self):
        for number, replacement in enumerate((False, True)):
            output = self.root / f"cleanup-{number}"
            output.mkdir()
            first = output / evidence.RESOURCE_PATHS[0]
            count = 0

            def foreign_edit(fd):
                nonlocal count
                count += 1
                if count == 2:
                    if replacement:
                        replacement_file = self.root / "foreign-replacement"
                        replacement_file.write_bytes(self.candidate.resources[0].data)
                        replacement_file.replace(first)
                    else:
                        first.write_bytes(b"user modified resource")
                    raise OSError("injected later failure")

            with patch.object(os, "fsync", side_effect=foreign_edit), self.assertRaises(OSError):
                evidence.publish_snapshot(self.candidate, source_root=self.source, resource_root=output)
            self.assertEqual(first.read_bytes(), self.candidate.resources[0].data if replacement else b"user modified resource")
            self.assertEqual([p for p in output.rglob("*") if p.is_file()], [first])

    def test_manifest_last_and_drift_during_final_publication_rolls_back_own_resources(self):
        real_open = Path.open
        changed = self.combined.read_bytes() + b"\nUser edit during publication.\n"
        seen = []

        def drift_at_manifest(path, mode="r", *args, **kwargs):
            if mode == "xb":
                seen.append(path.name)
                if path.name == "snapshot.json":
                    self.assertEqual(len(self.output_bytes()), 2)
                    self.combined.write_bytes(changed)
                else:
                    self.assertFalse((self.output / evidence.RESOURCE_PATHS[-1]).exists())
            return real_open(path, mode, *args, **kwargs)

        with patch.object(Path, "open", drift_at_manifest), self.assertRaisesRegex(evidence.SnapshotError, "Input drift"):
            self.publish()
        self.assertEqual(seen, ["combined.excerpt.md", "companion.excerpt.md", "snapshot.json"])
        self.assertEqual(self.output_bytes(), {})
        self.assertEqual(self.combined.read_bytes(), changed)

    def test_drift_during_promotion_resource_reads_rejects(self):
        self.publish()
        read = evidence._read
        changed = self.combined.read_bytes() + b"\nUser promotion-time edit.\n"

        def drift_after_resource(root, path):
            value = read(root, path)
            if path == evidence.RESOURCE_PATHS[-1]:
                self.combined.write_bytes(changed)
            return value

        before = self.output_bytes()
        with patch.object(evidence, "_read", side_effect=drift_after_resource), self.assertRaisesRegex(evidence.SnapshotError, "Input drift"):
            self.check()
        self.assertEqual(self.output_bytes(), before)
        self.assertEqual(self.combined.read_bytes(), changed)

    def test_explicit_roots_required_and_no_ambient_checkout_fallback(self):
        with self.assertRaises(TypeError):
            evidence.capture_snapshot()
        for root in (Path("."), Path("source"), self.output):
            with self.subTest(root=root), self.assertRaises(evidence.SnapshotError):
                evidence.capture_snapshot(source_root=root)
        with self.assertRaises(evidence.SnapshotError):
            evidence.recheck_snapshot(source_root=self.source, resource_root=Path("."))
        with patch.object(Path, "cwd", side_effect=AssertionError("ambient cwd")):
            self.assertEqual(evidence.capture_snapshot(source_root=self.source), self.candidate)

    def test_no_provider_network_environment_or_optional_model_dependency_attempts(self):
        attempts = []
        before_modules = set(sys.modules)

        def denied(*args, **kwargs):
            attempts.append("forbidden operation")
            raise AssertionError("forbidden operation")

        with ExitStack() as stack:
            for owner, name in ((socket, "socket"), (socket, "getaddrinfo"), (os, "getenv"), (os._Environ, "__getitem__")):
                stack.enter_context(patch.object(owner, name, side_effect=denied))
            self.publish()
            self.assertEqual(self.check(), self.candidate)
        self.assertEqual(attempts, [])
        self.assertFalse({"torch", "pandas", "numpy", "requests", "abacus_core.alfred", "abacus_core.delivery"}
                         & (set(sys.modules) - before_modules))

    def test_source_root_source_file_and_output_symlinks_reject_without_target_changes(self):
        alias = self.root / "alias"
        alias.symlink_to(self.source, target_is_directory=True)
        with self.assertRaises(evidence.SnapshotError):
            evidence.capture_snapshot(source_root=alias)
        foreign = self.root / "foreign.md"
        foreign.write_bytes(self.combined.read_bytes())
        self.combined.unlink()
        self.combined.symlink_to(foreign)
        with self.assertRaises(evidence.SnapshotError):
            evidence.capture_snapshot(source_root=self.source)
        self.assertEqual(foreign.read_bytes(), self.original_inputs[self.registry["evidence_documents"]["combined"]])
        clean_source = self.root / "source-for-output-symlinks"
        write_fixture(clean_source)
        clean_candidate = evidence.capture_snapshot(source_root=clean_source)
        for number, resource in enumerate(self.candidate.resources):
            output = self.root / f"symlink-output-{number}"
            path = output / resource.path
            path.parent.mkdir(parents=True)
            path.symlink_to(self.root / "missing-foreign-target")
            with self.assertRaisesRegex(evidence.SnapshotError, "Symlink resource path"):
                evidence.publish_snapshot(clean_candidate, source_root=clean_source, resource_root=output)
            self.assertTrue(path.is_symlink())
        self.assertFalse((self.root / "missing-foreign-target").exists())

    def test_unsafe_source_paths_reject_before_consulting_external_data(self):
        for value in ("../outside.md", "/tmp/outside.md", "research/../../outside.md", "research/../outside.md", "research/./source.md", "research\\source.md"):
            registry = copy.deepcopy(self.registry)
            registry["evidence_documents"]["combined"] = value
            (self.source / "config/alfred_series.json").write_text(json.dumps(registry), encoding="utf-8")
            with self.subTest(path=value), self.assertRaises(evidence.SnapshotError):
                evidence.capture_snapshot(source_root=self.source)

    def test_invalid_utf8_oversized_and_nonregular_sources_reject(self):
        for data in (b"\xffCANARY", b"x" * (4 * 1024 * 1024 + 1)):
            self.combined.write_bytes(data)
            with self.assertRaises(evidence.SnapshotError) as caught:
                evidence.capture_snapshot(source_root=self.source)
            self.assertNotIn("CANARY", str(caught.exception))
            self.assertEqual(self.combined.read_bytes(), data)
        self.combined.unlink()
        self.combined.mkdir()
        with self.assertRaises(evidence.SnapshotError):
            evidence.capture_snapshot(source_root=self.source)

    def test_bad_config_json_rejects_safely(self):
        for data in (b'{"x":1,"x":2}', b'{"x":NaN}', b'{"x":Infinity}', b'{"CANARY":', b"\xff", b"[]"):
            path = self.source / "config/alfred_series.json"
            path.write_bytes(data)
            with self.subTest(data=data), self.assertRaises(evidence.SnapshotError) as caught:
                evidence.capture_snapshot(source_root=self.source)
            self.assertNotIn("CANARY", str(caught.exception))
            self.assertEqual(path.read_bytes(), data)

    def test_bound_requires_complete_38_registry_even_if_central_accepts_37(self):
        self.registry["series"].pop()
        (self.source / "config/alfred_series.json").write_text(json.dumps(self.registry), encoding="utf-8")
        with self.assertRaisesRegex(evidence.SnapshotError, "complete 38-candidate registry"):
            evidence.capture_snapshot(source_root=self.source)

    def test_missing_context_heading_requires_review_instead_of_silent_omission(self):
        changed = self.combined.read_bytes().replace(b"### 1.1 Targets and evidence rules", b"### Renamed context")
        self.combined.write_bytes(changed)
        with self.assertRaisesRegex(evidence.SnapshotError, "Missing required context heading"):
            evidence.capture_snapshot(source_root=self.source)
        self.assertEqual(self.combined.read_bytes(), changed)

    def test_labels_cannot_add_locator_matches_or_fabricate_evidence(self):
        row = next(row for row in self.registry["series"] if row["id"] == "UNRATE")
        row["evidence"] = [{"document": "combined", "locator": "ABACUS EVIDENCE EXCERPT"}]
        (self.source / "config/alfred_series.json").write_text(json.dumps(self.registry), encoding="utf-8")
        self.combined.write_bytes(self.combined.read_bytes() + b"\nABACUS EVIDENCE EXCERPT UNRATE\n")
        with self.assertRaisesRegex(evidence.SnapshotError, "Locator parity failed"):
            evidence.capture_snapshot(source_root=self.source)

    def test_fabricated_candidate_is_rejected_before_any_output_write(self):
        fake = replace(self.candidate, resources=(evidence.FileBytes("elsewhere.md", b"fabricated"),))
        with self.assertRaisesRegex(evidence.SnapshotError, "Candidate does not match"):
            self.publish(fake)
        self.assertEqual(list(self.output.iterdir()), [])
        self.assert_inputs_unchanged()


class RealEvidenceTests(CommitmentAssertions, unittest.TestCase):
    def test_fresh_real_sources_complete_registry_exclusions_and_exact_id_parity(self):
        before = {path: (LEGACY_ROOT / path).read_bytes() for path in CONFIG_HASHES}
        self.assertEqual({path: sha(data) for path, data in before.items()}, CONFIG_HASHES)
        candidate = evidence.capture_snapshot(source_root=LEGACY_ROOT)
        self.verify_commitments(LEGACY_ROOT, candidate)
        self.assertEqual(evidence.capture_snapshot(source_root=LEGACY_ROOT), candidate)
        registry, contract = declarations()
        self.assertEqual((len(registry["series"]), len(contract["excluded_inputs"])), (38, 8))
        row = next(row for row in registry["series"] if row["id"] == "UNRATE")
        row.update(id="UNRAT", source_url="https://fred.stlouisfed.org/series/UNRAT")
        contract["selection"]["model_v1"] = ["CPIAUCSL", "UNRAT"]
        originals = {name: (LEGACY_ROOT / path).read_bytes().decode("utf-8") for name, path in registry["evidence_documents"].items()}
        for documents in (originals, candidate.evidence_documents()):
            with self.assertRaisesRegex(SeriesConfigError, "^Evidence does not name the exact series$"):
                validate_series_config(registry, contract, evidence_documents=documents)
        for item in candidate.inputs:
            self.assertEqual((LEGACY_ROOT / item.path).read_bytes(), item.data,
                             "Live input drift; do not restore the source")
        self.assertEqual({path: (LEGACY_ROOT / path).read_bytes() for path in CONFIG_HASHES}, before)


class ActiveEvidenceTests(CommitmentAssertions, unittest.TestCase):
    def test_fresh_active_v3_snapshot_matches_the_published_resources(self):
        candidate = evidence.recheck_snapshot(source_root=ROOT, resource_root=ROOT)
        self.verify_commitments(ROOT, candidate, expected_registry_count=33)
        manifest = json.loads(candidate.resources[-1].data)
        self.assertEqual(manifest["registry_count"], 33)
        registry, contract = (json.loads((ROOT / path).read_bytes()) for path in CONFIG_HASHES)
        self.assertEqual(tuple(row["id"] for row in registry["series"]),
                         tuple(contract["selection"]["model_v1"]))
        self.assertEqual(contract["target_policy"]["source_series"], "CPIAUCNS")


if __name__ == "__main__":
    unittest.main()
