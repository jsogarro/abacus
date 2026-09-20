"""Offline publication checks for the DM1 materialization seam."""

from __future__ import annotations

import copy
import csv
from dataclasses import replace
import hashlib
from io import StringIO
import json
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch

from abacus_core import materialize
from abacus_core.derived import DerivedIntegrityError, feature_csv_name
from abacus_core.series import canonical_config_digest


PROJECT = Path(__file__).resolve().parents[2]
LEGACY_ROOT = PROJECT / "resources/history/dm1-v1"
DATA = PROJECT / "data"
LEGACY_SNAPSHOT_ID = "369d461f91e0794ee56a31a4bc4b0eacf20b211672bb70ec570c30c86bdc92e0"
SHORT_ORIGINS = ("1990-01-31", "1990-02-28")


def source_preview_inputs() -> tuple[dict, dict, dict, str]:
    registry = json.loads((LEGACY_ROOT / "config/alfred_series.json").read_text(encoding="utf-8"))
    contract = json.loads((LEGACY_ROOT / "config/macro_data_contract.json").read_text(encoding="utf-8"))
    legacy_cpi = next(row for row in registry["series"] if row["id"] == "CPIAUCSL")
    nsa_cpi = copy.deepcopy(legacy_cpi)
    nsa_cpi.update(
        id="CPIAUCNS",
        title="Consumer Price Index for All Urban Consumers: All Items in U.S. City Average",
        seasonal_adjustment="Not Seasonally Adjusted",
        source_url="https://fred.stlouisfed.org/series/CPIAUCNS",
        model_deferral_reason=None,
    )
    legacy_cpi["model_deferral_reason"] = "Legacy SA CPI is retained for the v1 contract only."
    registry["series"].append(nsa_cpi)
    contract.update(
        schema="abacus-macro-data-contract-v3",
        selection={
            "model_v1": ["CPIAUCNS", "UNRATE"],
            "cadence_probes": [],
            "purpose": "Native source-level preview; no target labels or model activation.",
        },
        target_policy={
            "schema": "abacus-target-policy-v2", "source_series": "CPIAUCNS",
            "role": "target_history", "cadence": "M",
            "seasonal_adjustment": "Not Seasonally Adjusted", "transformation": "identity",
            "channels": ["level"], "target_outputs": [], "preview_only": True,
            "final_primary_target_approved": False, "final_horizon_approved": False,
            "proposal_1Q_resolved": False, "training_enabled": False, "inference_enabled": False,
        },
        source_request={
            "purpose": "model_v1", "observation_start": "1990-01-01",
            "observation_end": "2025-12-31", "realtime_start": "1776-07-04",
            "realtime_end": "9999-12-31",
        },
    )
    series = []
    for declaration in (nsa_cpi, next(row for row in registry["series"] if row["id"] == "UNRATE")):
        aggregation = declaration["aggregation"]
        series.append({
            "series": declaration["id"], "units": declaration["units"],
            "adjustment": declaration["seasonal_adjustment"],
            "native_cadence": declaration["native_cadence"],
            "period_policy": declaration["period_policy"],
            "period_selection": "latest_available",
            "aggregation_mode": aggregation["mode"],
            "cross_month_week": aggregation["cross_month_week"],
            "include_level": True, "include_mom": False, "include_yoy": False,
        })
    payload = {
        "schema_id": "abacus-source-preview-policy-v1", "status": "provisional",
        "training_approved": False, "inference_approved": False, "purpose": "source_preview",
        "requested_start": "1990-01-01", "requested_end": "2025-12-31",
        "grid_start": "1990-01-31T00:00:00Z", "grid_end": "2025-12-31T00:00:00Z",
        "grid_cadence": "ME", "grid_timezone": "UTC",
        "feature_policy": {
            "schema_id": "abacus-feature-policy-v1",
            "policy_id": "source-preview-v5-monthly-native-level-v1", "series": series,
        },
    }
    return registry, contract, payload, canonical_config_digest(registry, contract)


def inputs_for(context: materialize._Context) -> materialize._Inputs:
    """Pin the recheck's re-derived inputs to a fixture context (legacy resources)."""
    resources, evidence, _registry, _contract = materialize._resources(LEGACY_ROOT)
    return materialize._Inputs(
        context.project_root, context.data_root, context.output_root, context.code_digest,
        resources, evidence, context.registry, context.contract, context.config_digest,
        context.policy_envelope, context.policy, context.origins, context.binding_config_digest,
    )


class MaterializeTests(unittest.TestCase):
    def legacy_data(self, root: Path) -> Path:
        snapshot = DATA / "alfred" / "model_v1" / "snapshots" / LEGACY_SNAPSHOT_ID
        target = root / "alfred" / "model_v1" / "snapshots" / LEGACY_SNAPSHOT_ID
        shutil.copytree(snapshot, target)
        manifest = (target / "manifest.csv").read_bytes()
        selection = StringIO(newline="")
        writer = csv.writer(selection, quoting=csv.QUOTE_ALL, lineterminator="\n")
        writer.writerow(("schema_id", "snapshot_id", "manifest_sha256"))
        writer.writerow(("abacus-csv-selection-v1", LEGACY_SNAPSHOT_ID, hashlib.sha256(manifest).hexdigest()))
        selection_path = root / "alfred" / "model_v1" / "selection.csv"
        selection_path.parent.mkdir(parents=True, exist_ok=True)
        selection_path.write_text(selection.getvalue(), encoding="utf-8", newline="")
        return root

    def context(self, output: Path) -> materialize._Context:
        # The committed model_v1 cache is the legacy CPIAUCSL/UNRATE fixture;
        # bind its resource identity explicitly to the immutable archive while
        # retaining the actual checkout as the imported package root.
        data_root = self.legacy_data(output.parent / f"{output.name}-data")
        read_resources = materialize._resources
        read_json = materialize._read_json
        read_config = materialize.load_series_config

        def legacy_resources(_project_root: Path):
            return read_resources(LEGACY_ROOT)

        def legacy_policy(path: Path):
            if path == PROJECT / "config/feature_policy.json":
                return read_json(LEGACY_ROOT / "config/feature_policy.json")
            return read_json(path)

        def legacy_config(_project_root: Path, *, evidence_documents=None):
            return read_config(LEGACY_ROOT, evidence_documents=evidence_documents)

        with patch.object(materialize, "_resources", side_effect=legacy_resources), patch.object(
            materialize, "_read_json", side_effect=legacy_policy
        ), patch.object(materialize, "load_series_config", side_effect=legacy_config):
            context = materialize._context(PROJECT, data_root, output)
        return replace(context, origins=SHORT_ORIGINS)

    def test_real_snapshot_publishes_stateful_pair_and_verified_features(self) -> None:
        with tempfile.TemporaryDirectory(prefix="abacus-materialize-") as directory:
            output = Path(directory).resolve() / "derived"
            context = self.context(output)
            with patch.object(materialize, "_context", return_value=context), patch.object(
                materialize, "_inputs", return_value=inputs_for(context)
            ), patch(
                "abacus_core.alfred._fetch_json", side_effect=AssertionError("network")
            ):
                result = materialize.materialize(
                    PROJECT, context.data_root, output, generated_at_utc="2026-09-17T00:00:00Z"
                )
                loaded = materialize.load_published_features(PROJECT, context.data_root, output)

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
            with patch.object(materialize, "_context", return_value=context), patch.object(
                materialize, "_inputs", return_value=inputs_for(context)
            ):
                first = materialize.materialize(
                    PROJECT, context.data_root, output, generated_at_utc="2026-09-17T00:00:00Z"
                )
                before = {path.name: path.read_bytes() for path in output.iterdir()}
                second = materialize.materialize(
                    PROJECT, context.data_root, output, generated_at_utc="2027-01-01T00:00:00Z"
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
            with patch.object(materialize, "_context", return_value=context), patch.object(
                materialize, "_inputs", return_value=inputs_for(context)
            ):
                materialize.materialize(
                    PROJECT, context.data_root, output, generated_at_utc="2026-09-17T00:00:00Z"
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
                    materialize.load_published_features(PROJECT, context.data_root, output)
                with self.assertRaises(materialize.MaterializationError):
                    materialize.materialize(
                        PROJECT, context.data_root, output, generated_at_utc="2027-01-01T00:00:00Z"
                    )

    def test_partial_output_and_mutated_bytes_are_rejected_without_overwrite(self) -> None:
        with tempfile.TemporaryDirectory(prefix="abacus-materialize-") as directory:
            output = Path(directory).resolve() / "derived"
            output.mkdir()
            sentinel = output / "master_events.csv"
            sentinel.write_bytes(b"sentinel")
            context = self.context(output)
            with patch.object(materialize, "_context", return_value=context), patch.object(
                materialize, "_inputs", return_value=inputs_for(context)
            ):
                with self.assertRaises(materialize.MaterializationError):
                    materialize.materialize(PROJECT, context.data_root, output)
            self.assertEqual(sentinel.read_bytes(), b"sentinel")

            output = Path(directory).resolve() / "complete"
            context = self.context(output)
            with patch.object(materialize, "_context", return_value=context), patch.object(
                materialize, "_inputs", return_value=inputs_for(context)
            ):
                materialize.materialize(PROJECT, context.data_root, output, generated_at_utc="2026-09-17T00:00:00Z")
            csv_path = output / feature_csv_name(context.policy)
            csv_path.write_bytes(csv_path.read_bytes() + b"\n")
            with patch.object(materialize, "_context", return_value=context), patch.object(
                materialize, "_inputs", return_value=inputs_for(context)
            ):
                with self.assertRaises(DerivedIntegrityError):
                    materialize.load_published_features(PROJECT, context.data_root, output)

    def test_policy_and_source_recheck_rejects_change_before_publication(self) -> None:
        with tempfile.TemporaryDirectory(prefix="abacus-materialize-") as directory:
            root = Path(directory).resolve()
            project = root / "project"
            shutil.copytree(PROJECT / "src", project / "src")
            shutil.copytree(LEGACY_ROOT / "config", project / "config")
            shutil.copytree(LEGACY_ROOT / "resources", project / "resources")
            shutil.copytree(LEGACY_ROOT / "research", project / "research")
            self.legacy_data(project / "data")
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

    def test_source_preview_policy_validates_nsa_level_channels_and_month_grid(self) -> None:
        registry, contract, payload, digest = source_preview_inputs()
        loaded, policy, origins = materialize._source_preview_policy(
            payload, registry, contract, digest
        )
        self.assertEqual(loaded, payload)
        self.assertEqual(policy.policy_id, "source-preview-v5-monthly-native-level-v1")
        self.assertEqual(len(origins), 432)
        self.assertEqual((origins[0], origins[-1]), ("1990-01-31", "2025-12-31"))
        self.assertEqual(
            [(item.series, item.include_level, item.include_mom, item.include_yoy)
             for item in policy.series],
            [("CPIAUCNS", True, False, False), ("UNRATE", True, False, False)],
        )

    def test_source_preview_policy_rejects_channel_reordering_and_nonlevel_or_wrong_metadata(self) -> None:
        registry, contract, payload, digest = source_preview_inputs()
        cases = []
        reordered = copy.deepcopy(payload)
        reordered["feature_policy"]["series"].reverse()
        cases.append(reordered)
        changes = copy.deepcopy(payload)
        changes["feature_policy"]["series"][0]["include_mom"] = True
        cases.append(changes)
        wrong_units = copy.deepcopy(payload)
        wrong_units["feature_policy"]["series"][0]["units"] = "Percent"
        cases.append(wrong_units)
        for candidate in cases:
            with self.subTest(candidate=candidate):
                with self.assertRaises(materialize.MaterializationError):
                    materialize._source_preview_policy(candidate, registry, contract, digest)

    def test_source_preview_policy_rejects_legacy_contract_or_arbitrary_range(self) -> None:
        registry, contract, payload, digest = source_preview_inputs()
        legacy = copy.deepcopy(contract)
        legacy["schema"] = "abacus-macro-data-contract-v1"
        legacy.pop("source_request")
        with self.assertRaises(materialize.MaterializationError):
            materialize._source_preview_policy(payload, registry, legacy, digest)
        changed = copy.deepcopy(payload)
        changed["requested_end"] = "2024-12-31"
        with self.assertRaises(materialize.MaterializationError):
            materialize._source_preview_policy(changed, registry, contract, digest)

    def test_source_preview_materializes_to_default_v5_and_rejects_legacy_output(self) -> None:
        registry, contract, payload, digest = source_preview_inputs()
        with tempfile.TemporaryDirectory(prefix="abacus-source-preview-") as directory:
            legacy_context = self.context(Path(directory).resolve() / "legacy-output")
            events = legacy_context.source.events
            events.loc[events["series"] == "CPIAUCSL", "series"] = "CPIAUCNS"
            declarations = tuple(
                next(row for row in registry["series"] if row["id"] == series)
                for series in contract["selection"]["model_v1"]
            )
            preview_source = materialize.derived.SourceSnapshotV1(
                source=legacy_context.source.source,
                snapshot_id=legacy_context.source.snapshot_id,
                series=tuple(
                    materialize.derived.SourceSeriesV1(
                        series=row["id"], units=row["units"], adjustment=row["seasonal_adjustment"]
                    )
                    for row in declarations
                ),
                events=events,
            )
            source_result = (legacy_context.expectations, legacy_context.replay, preview_source, digest)
            legacy_resources = materialize._resources(LEGACY_ROOT)
            read_json = materialize._read_json

            def preview_resources(_project_root: Path):
                return legacy_resources[0], legacy_resources[1], registry, contract

            def preview_policy(path: Path):
                if path == PROJECT / "config/feature_policy.json":
                    return payload
                return read_json(path)

            def preview_config(_project_root: Path, *, evidence_documents=None):
                return registry, contract

            with patch.object(materialize, "_resources", side_effect=preview_resources), patch.object(
                materialize, "_read_json", side_effect=preview_policy
            ), patch.object(materialize, "load_series_config", side_effect=preview_config), patch.object(
                materialize, "_source_snapshot", return_value=source_result
            ), patch("abacus_core.alfred._fetch_json", side_effect=AssertionError("network")):
                context = materialize._context(PROJECT, legacy_context.data_root, None)
                result = materialize.materialize(
                    PROJECT, legacy_context.data_root, None, generated_at_utc="2026-09-19T00:00:00Z"
                )
                loaded = materialize.load_published_features(PROJECT, legacy_context.data_root, None)
                with self.assertRaises(materialize.MaterializationError):
                    materialize._context(
                        PROJECT, legacy_context.data_root, legacy_context.data_root / "derived"
                    )

            self.assertEqual(context.output_root, legacy_context.data_root / "derived-v5")
            self.assertEqual(result.output_root, context.output_root)
            self.assertTrue(result.output_root.is_dir())
            self.assertTrue(loaded.pipeline_equal)
            self.assertEqual(len(loaded.frame), 432)
            self.assertFalse((legacy_context.data_root / "derived").exists())


if __name__ == "__main__":
    unittest.main()


class RecheckByDigestTests(unittest.TestCase):
    """The pre-publication recheck must not replay the snapshot.

    It compares the bytes on disk against the commitments the loaded context
    already verified, plus the code, configuration, policy and environment
    digests.  Replaying 689,671 rows to answer "did anything change" cost
    seven to ten minutes, three times per materialization.
    """

    def temp_project(self, root: Path) -> tuple[Path, Path]:
        project = root / "project"
        shutil.copytree(PROJECT / "src", project / "src")
        shutil.copytree(LEGACY_ROOT / "config", project / "config")
        shutil.copytree(LEGACY_ROOT / "resources", project / "resources")
        shutil.copytree(LEGACY_ROOT / "research", project / "research")
        MaterializeTests().legacy_data(project / "data")
        return project, project / "src" / "abacus_core" / "derived.py"

    def test_recheck_verifies_bytes_without_replaying_the_snapshot(self) -> None:
        from abacus_core import cache

        with tempfile.TemporaryDirectory(prefix="abacus-recheck-") as directory:
            root = Path(directory).resolve()
            project, package_file = self.temp_project(root)
            snapshot_dir = project / "data" / "alfred" / "model_v1" / "snapshots" / LEGACY_SNAPSHOT_ID
            with patch.object(materialize.derived, "__file__", str(package_file)):
                context = materialize._context(project, project / "data", root / "out")
                with patch.object(cache.SnapshotStore, "read", side_effect=AssertionError("snapshot replayed")):
                    materialize._recheck(context)
                    for name in ("observations.csv", "receipts.csv", "manifest.csv"):
                        path = snapshot_dir / name
                        original = path.read_bytes()
                        path.write_bytes(original + b"\n")
                        with self.subTest(changed=name), self.assertRaises(materialize.MaterializationError):
                            materialize._recheck(context)
                        path.write_bytes(original)
                    materialize._recheck(context)

    def test_recheck_rejects_in_place_rewrite_that_restates_identity_digests(self) -> None:
        """Fresh file commitments with the old identity digests must not pass."""
        from abacus_core import cache

        with tempfile.TemporaryDirectory(prefix="abacus-recheck-tamper-") as directory:
            root = Path(directory).resolve()
            project, package_file = self.temp_project(root)
            store = project / "data" / "alfred" / "model_v1"
            snapshot_dir = store / "snapshots" / LEGACY_SNAPSHOT_ID
            with patch.object(materialize.derived, "__file__", str(package_file)):
                context = materialize._context(project, project / "data", root / "out")
                observations = snapshot_dir / "observations.csv"
                rewritten = observations.read_bytes() + b"\n"
                observations.write_bytes(rewritten)
                manifest_path = snapshot_dir / "manifest.csv"
                row = next(csv.DictReader(StringIO(manifest_path.read_text(encoding="utf-8"))))
                payload = json.loads(row["manifest_json"])
                payload["files"]["observations.csv"]["sha256"] = hashlib.sha256(rewritten).hexdigest()
                payload["files"]["observations.csv"]["byte_count"] = len(rewritten)
                buffer = StringIO(newline="")
                writer = csv.writer(buffer, quoting=csv.QUOTE_ALL, lineterminator="\n")
                writer.writerow(("schema_id", "manifest_json"))
                writer.writerow((row["schema_id"], json.dumps(payload, sort_keys=True, separators=(",", ":"))))
                manifest_bytes = buffer.getvalue().encode("utf-8")
                manifest_path.write_bytes(manifest_bytes)
                selection = StringIO(newline="")
                writer = csv.writer(selection, quoting=csv.QUOTE_ALL, lineterminator="\n")
                writer.writerow(("schema_id", "snapshot_id", "manifest_sha256"))
                writer.writerow(("abacus-csv-selection-v1", LEGACY_SNAPSHOT_ID, hashlib.sha256(manifest_bytes).hexdigest()))
                (store / "selection.csv").write_text(selection.getvalue(), encoding="utf-8", newline="")
                # Consistent on disk: verify_bytes alone would pass this rewrite.
                self.assertIsInstance(cache.SnapshotStore(project / "data").verify_bytes("model_v1"),
                                      cache.CsvSnapshotManifestV1)
                with self.assertRaises(materialize.MaterializationError):
                    materialize._recheck(context)


class SnapshotPassThroughTests(unittest.TestCase):
    """A caller that already replayed the selected snapshot can hand it in."""

    def test_load_published_features_accepts_verified_snapshot_without_replay(self) -> None:
        from abacus_core import cache

        tests = MaterializeTests()
        with tempfile.TemporaryDirectory(prefix="abacus-passthrough-") as directory:
            output = Path(directory).resolve() / "derived"
            context = tests.context(output)
            with patch.object(materialize, "_context", return_value=context), patch.object(
                materialize, "_inputs", return_value=inputs_for(context)
            ), patch("abacus_core.alfred._fetch_json", side_effect=AssertionError("network")):
                materialize.materialize(PROJECT, context.data_root, output, generated_at_utc="2026-09-17T00:00:00Z")
            # Real _context, real _inputs pinned to the legacy resources, no replay allowed.
            read_resources = materialize._resources
            with patch.object(materialize, "_inputs", return_value=inputs_for(context)), patch.object(
                cache.SnapshotStore, "read", side_effect=AssertionError("snapshot replayed")
            ), patch.object(materialize, "_resources", side_effect=lambda _p: read_resources(LEGACY_ROOT)), patch.object(
                materialize, "load_series_config",
                side_effect=lambda _p, *, evidence_documents=None: (context.registry, context.contract),
            ):
                loaded = materialize.load_published_features(
                    PROJECT, context.data_root, output, snapshot=context.replay
                )
            self.assertTrue(loaded.pipeline_equal)

    def test_supplied_snapshot_must_match_the_requested_window(self) -> None:
        """Same configuration, different observation window: rejected before any replay."""
        from abacus_core import cache

        tests = MaterializeTests()
        with tempfile.TemporaryDirectory(prefix="abacus-window-") as directory:
            context = tests.context(Path(directory).resolve() / "derived")
            request = context.replay.manifest.request.to_dict()
            read_resources = materialize._resources
            read_config = materialize.load_series_config
            with patch.object(materialize, "_resources", side_effect=lambda _p: read_resources(LEGACY_ROOT)), patch.object(
                materialize, "load_series_config",
                side_effect=lambda _p, *, evidence_documents=None: read_config(LEGACY_ROOT, evidence_documents=evidence_documents),
            ), patch.object(cache.SnapshotStore, "read", side_effect=AssertionError("snapshot replayed")):
                accepted = materialize._source_snapshot(
                    PROJECT, context.data_root, str(request["observation_start"]),
                    str(request["observation_end"]), replay=context.replay)
                self.assertIs(accepted[1], context.replay)
                with self.assertRaisesRegex(materialize.MaterializationError, "does not match"):
                    materialize._source_snapshot(
                        PROJECT, context.data_root, str(request["observation_start"]), "2031-12-31",
                        replay=context.replay)

    def test_mismatched_snapshot_is_rejected_before_any_replay(self) -> None:
        from abacus_core import cache

        tests = MaterializeTests()
        with tempfile.TemporaryDirectory(prefix="abacus-mismatch-") as directory:
            context = tests.context(Path(directory).resolve() / "derived")
            # The checkout's own configuration requests 33 series; the legacy replay holds two.
            with patch.object(cache.SnapshotStore, "read", side_effect=AssertionError("snapshot replayed")):
                with self.assertRaisesRegex(materialize.MaterializationError, "does not match"):
                    materialize._source_snapshot(PROJECT, context.data_root, "1990-01-01", "2025-12-31",
                                                 replay=context.replay)
