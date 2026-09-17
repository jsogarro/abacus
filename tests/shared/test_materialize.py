"""Offline publication checks for the DM1 materialization seam."""

from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch

from abacus_core import materialize
from abacus_core.derived import DerivedIntegrityError, feature_csv_name


PROJECT = Path(__file__).resolve().parents[2]
DATA = PROJECT / "data"
SHORT_ORIGINS = ("1990-01-31", "1990-02-28")


class MaterializeTests(unittest.TestCase):
    def context(self, output: Path) -> materialize._Context:
        context = materialize._context(PROJECT, DATA, output)
        return replace(context, origins=SHORT_ORIGINS)

    def test_real_snapshot_publishes_stateful_pair_and_verified_features(self) -> None:
        with tempfile.TemporaryDirectory(prefix="abacus-materialize-") as directory:
            output = Path(directory).resolve() / "derived"
            context = self.context(output)
            with patch.object(materialize, "_context", return_value=context), patch(
                "abacus_core.alfred._fetch_json", side_effect=AssertionError("network")
            ):
                result = materialize.materialize(
                    PROJECT, DATA, output, generated_at_utc="2026-09-17T00:00:00Z"
                )
                loaded = materialize.load_published_features(PROJECT, DATA, output)

            self.assertFalse(result.reused)
            self.assertEqual(result.events.manifest.row_count, 2899)
            self.assertEqual(result.features.manifest.row_count, 2)
            self.assertEqual(result.events.manifest.development_status, "provisional_development")
            self.assertFalse(result.events.manifest.training_approved)
            self.assertEqual(result.events.frame["state"].tolist().count("withdrawn"), 29)
            self.assertTrue(loaded.pipeline_equal)
            self.assertEqual(len(loaded.frame), 2)
            state_events = context.source.events
            self.assertEqual(state_events["state"].tolist().count("withdrawn"), 29)
            self.assertNotIn("temporal_sidecar", state_events.attrs)

    def test_repeat_reuses_exact_bytes_without_timestamp_conflict(self) -> None:
        with tempfile.TemporaryDirectory(prefix="abacus-materialize-") as directory:
            output = Path(directory).resolve() / "derived"
            context = self.context(output)
            with patch.object(materialize, "_context", return_value=context):
                first = materialize.materialize(
                    PROJECT, DATA, output, generated_at_utc="2026-09-17T00:00:00Z"
                )
                before = {path.name: path.read_bytes() for path in output.iterdir()}
                second = materialize.materialize(
                    PROJECT, DATA, output, generated_at_utc="2027-01-01T00:00:00Z"
                )
                after = {path.name: path.read_bytes() for path in output.iterdir()}

            self.assertFalse(first.reused)
            self.assertTrue(second.reused)
            self.assertEqual(before, after)
            self.assertEqual(second.events.manifest.generated_at_utc, "2026-09-17T00:00:00.000000Z")

    def test_real_loader_and_reuse_reject_fixture_marked_manifests(self) -> None:
        with tempfile.TemporaryDirectory(prefix="abacus-materialize-") as directory:
            output = Path(directory).resolve() / "derived"
            context = self.context(output)
            with patch.object(materialize, "_context", return_value=context):
                materialize.materialize(
                    PROJECT, DATA, output, generated_at_utc="2026-09-17T00:00:00Z"
                )
                feature_manifest = output / (
                    f"{feature_csv_name(context.policy).removesuffix('.csv')}.manifest.json"
                )
                for path in (output / "master_events.manifest.json", feature_manifest):
                    payload = json.loads(path.read_bytes())
                    payload["fixture"] = True
                    payload["development_status"] = "fixture"
                    path.write_bytes(
                        json.dumps(payload, ensure_ascii=True, sort_keys=True, separators=(",", ":")).encode()
                    )
                with self.assertRaises(materialize.MaterializationError):
                    materialize.load_published_features(PROJECT, DATA, output)
                with self.assertRaises(materialize.MaterializationError):
                    materialize.materialize(
                        PROJECT, DATA, output, generated_at_utc="2027-01-01T00:00:00Z"
                    )

    def test_partial_output_and_mutated_bytes_are_rejected_without_overwrite(self) -> None:
        with tempfile.TemporaryDirectory(prefix="abacus-materialize-") as directory:
            output = Path(directory).resolve() / "derived"
            output.mkdir()
            sentinel = output / "master_events.csv"
            sentinel.write_bytes(b"sentinel")
            context = self.context(output)
            with patch.object(materialize, "_context", return_value=context):
                with self.assertRaises(materialize.MaterializationError):
                    materialize.materialize(PROJECT, DATA, output)
            self.assertEqual(sentinel.read_bytes(), b"sentinel")

            output = Path(directory).resolve() / "complete"
            context = self.context(output)
            with patch.object(materialize, "_context", return_value=context):
                materialize.materialize(PROJECT, DATA, output, generated_at_utc="2026-09-17T00:00:00Z")
            csv_path = output / feature_csv_name(context.policy)
            csv_path.write_bytes(csv_path.read_bytes() + b"\n")
            with patch.object(materialize, "_context", return_value=context):
                with self.assertRaises(DerivedIntegrityError):
                    materialize.load_published_features(PROJECT, DATA, output)

    def test_policy_and_source_recheck_rejects_change_before_publication(self) -> None:
        with tempfile.TemporaryDirectory(prefix="abacus-materialize-") as directory:
            root = Path(directory).resolve()
            project = root / "project"
            shutil.copytree(PROJECT / "src", project / "src")
            shutil.copytree(PROJECT / "config", project / "config")
            shutil.copytree(PROJECT / "resources", project / "resources")
            shutil.copytree(PROJECT / "data", project / "data")
            output = root / "new-derived"
            package_file = project / "src" / "abacus_core" / "derived.py"
            policy_file = project / "config" / "feature_policy.json"
            original_policy = policy_file.read_bytes()
            with patch.object(materialize.derived, "__file__", str(package_file)):
                context = materialize._context(project, project / "data", output)
                policy_file.write_bytes(
                    original_policy.replace(b'"status": "provisional"', b'"status": "mutated"')
                )
                with self.assertRaises(materialize.MaterializationError):
                    materialize._recheck(context)
                policy_file.write_bytes(original_policy)
                package_file.write_bytes(package_file.read_bytes() + b"\n")
                with self.assertRaises(materialize.MaterializationError):
                    materialize._recheck(context)
            self.assertFalse(output.exists())

    def test_wrong_package_origin_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory(prefix="abacus-materialize-") as directory:
            root = Path(directory).resolve()
            with self.assertRaises(materialize.MaterializationError):
                materialize._context(root, DATA, root / "derived")


if __name__ == "__main__":
    unittest.main()
