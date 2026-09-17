"""Fixture-only checks for the DM1 master derivation contracts."""

from __future__ import annotations

import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from typing import cast

import pandas as pd
from pandas.testing import assert_frame_equal

from abacus_core import alfred, derived
from abacus_core.temporal import EVENT_COLUMNS, validate_events, validate_tombstone_events


CONFIG_SHA256 = "1" * 64
CODE_SHA256 = "2" * 64
ENVIRONMENT_SHA256 = "3" * 64
FIXTURE_TIME = "2026-09-13T12:00:00Z"


def event_frame(rows: list[list[object]]) -> pd.DataFrame:
    return validate_events(pd.DataFrame(rows, columns=list(EVENT_COLUMNS)))


def source_snapshot(snapshot_id: str = "a" * 64) -> derived.SourceSnapshotV1:
    rows: list[list[object]] = []
    cpi_values = [100.0, 110.0, 121.0, 118.0, 119.0, 120.0, 121.0, 122.0, 123.0,
                  124.0, 125.0, 126.0, 127.0]
    unrate_values = [3.5, 3.6, 3.7, 3.8, 3.9, 4.0, 4.1, 4.2, 4.3, 4.4, 4.5, 4.6, 4.7]
    for series, values, prefix in (
        ("CPI", cpi_values, "cpi"),
        ("UNRATE", unrate_values, "unrate"),
    ):
        for index, value in enumerate(values):
            start = pd.Timestamp("2020-01-01") + pd.DateOffset(months=index)
            end = start + pd.offsets.MonthEnd(0)
            known = end if index in (2, 12) else end + pd.Timedelta(days=5)
            rows.append([
                series, start, end, known, value, f"{prefix}-{index + 1}",
            ])
    # A revision becomes available after the first two fixture origins.
    rows.append(["CPI", "2020-01-01", "2020-01-31", "2020-04-05", 101.0, "cpi-jan-revised"])
    return derived.SourceSnapshotV1(
        source="fixture-alfred",
        snapshot_id=snapshot_id,
        series=(
            derived.SourceSeriesV1(series="CPI", units="Index units", adjustment="SA"),
            derived.SourceSeriesV1(series="UNRATE", units="percent", adjustment="NSA"),
        ),
        events=event_frame(rows),
    )


def feature_policy() -> derived.FeaturePolicyV1:
    return derived.FeaturePolicyV1(
        policy_id="fixture-per-origin-v1",
        series=(
            derived.FeatureSeriesPolicyV1(
                series="CPI",
                units="Index units",
                adjustment="SA",
                native_cadence="M",
                period_policy="calendar_month",
                aggregation_mode="passthrough",
                include_level=True,
                include_mom=True,
                include_yoy=True,
            ),
            derived.FeatureSeriesPolicyV1(
                series="UNRATE",
                units="percent",
                adjustment="NSA",
                native_cadence="M",
                period_policy="calendar_month",
                aggregation_mode="passthrough",
                include_level=True,
            ),
        ),
    )


def latest_feature_policy() -> derived.FeaturePolicyV1:
    policy = feature_policy()
    return derived.FeaturePolicyV1(
        policy_id="fixture-latest-v1",
        series=tuple(
            item.model_copy(update={"period_selection": "latest_available"})
            for item in policy.series
        ),
    )


def stateful_source_snapshot(snapshot_id: str = "b" * 64) -> derived.SourceSnapshotV1:
    events = alfred.normalize_alfred_observations(
        "CPI",
        [
            {"date": "2020-01-01", "realtime_start": "2020-02-10",
             "realtime_end": "2020-03-09", "value": 100},
            {"date": "2020-01-01", "realtime_start": "2020-03-10",
             "realtime_end": "2020-04-09", "value": "."},
            {"date": "2020-01-01", "realtime_start": "2020-04-10",
             "realtime_end": "9999-12-31", "value": 101},
            {"date": "2020-02-01", "realtime_start": "2020-03-10",
             "realtime_end": "9999-12-31", "value": 110},
        ],
        native_cadence="M",
        provider_frequency="Monthly",
        period_policy="calendar_month",
    )
    return derived.SourceSnapshotV1(
        source="fixture-alfred-stateful",
        snapshot_id=snapshot_id,
        series=(derived.SourceSeriesV1(series="CPI", units="Index units", adjustment="SA"),),
        events=events,
    )


ORIGINS = ("2020-03-31", "2020-04-30", "2021-01-31")


def feature_identity(
    source: derived.SourceSnapshotV1 = source_snapshot(),
    *,
    code_sha256: str = CODE_SHA256,
) -> derived.MasterDerivationIdentityV1:
    return derived.make_derivation_identity(
        (source,),
        feature_policy(),
        config_sha256=CONFIG_SHA256,
        code_sha256=code_sha256,
        environment_sha256=ENVIRONMENT_SHA256,
    )


class PolicyAndEventTests(unittest.TestCase):
    def test_policy_columns_are_explicit_and_event_union_keeps_revisions(self) -> None:
        policy = feature_policy()
        columns = tuple(spec.name for spec in derived._feature_column_specs(policy))
        self.assertEqual(columns[:2], ("origin", "policy_id"))
        self.assertIn("CPI__mom__numerator_version", columns)
        self.assertIn("CPI__mom__denominator_version", columns)
        self.assertIn("CPI__yoy__missing", columns)
        self.assertIn("UNRATE__level__release_age_days", columns)

        result = derived.derive_master_events((source_snapshot(),))

        self.assertEqual(tuple(result.columns), derived.MASTER_EVENT_COLUMNS_V1)
        january = result.loc[
            (result["series"] == "CPI") & (result["period_start"] == "2020-01-01")
        ]
        self.assertEqual(january["value"].tolist(), [100.0, 101.0])
        self.assertEqual(result["source"].unique().tolist(), ["fixture-alfred"])
        self.assertEqual(result["adjustment"].unique().tolist(), ["SA", "NSA"])

    def test_event_artifact_is_deterministic_and_fixture_labeled(self) -> None:
        source = source_snapshot()
        first = derived.build_master_events(
            (source,),
            config_sha256=CONFIG_SHA256,
            code_sha256=CODE_SHA256,
            environment_sha256=ENVIRONMENT_SHA256,
            generated_at_utc=FIXTURE_TIME,
        )
        second = derived.build_master_events(
            (source,),
            config_sha256=CONFIG_SHA256,
            code_sha256=CODE_SHA256,
            environment_sha256=ENVIRONMENT_SHA256,
            generated_at_utc=FIXTURE_TIME,
        )

        self.assertEqual(first.csv_bytes, second.csv_bytes)
        self.assertEqual(first.manifest_bytes, second.manifest_bytes)
        self.assertTrue(first.fixture)
        self.assertEqual(first.manifest.dataset, "master_events")
        self.assertEqual(first.manifest.row_count, len(first.frame))

    def test_event_coverage_counts_the_deduplicated_union(self) -> None:
        first = source_snapshot("a" * 64)
        second = source_snapshot("b" * 64)
        artifact = derived.build_master_events(
            (first, second),
            config_sha256=CONFIG_SHA256,
            code_sha256=CODE_SHA256,
            environment_sha256=ENVIRONMENT_SHA256,
            generated_at_utc=FIXTURE_TIME,
        )
        identity = derived.make_derivation_identity(
            (first, second),
            config_sha256=CONFIG_SHA256,
            code_sha256=CODE_SHA256,
            environment_sha256=ENVIRONMENT_SHA256,
            dataset="master_events",
        )
        with tempfile.TemporaryDirectory(prefix="abacus-dm1-dedup-events-") as directory:
            csv_path, manifest_path = derived.write_master_artifact(directory, artifact)
            loaded = derived.load_master_events(
                csv_path, manifest_path, expected_identity=identity,
            )

        self.assertEqual(artifact.manifest.row_count, len(first.events))
        self.assertEqual(loaded.manifest.coverage, artifact.manifest.coverage)

    def test_stateful_event_roundtrip_preserves_withdrawal_and_replacement(self) -> None:
        source = stateful_source_snapshot()
        artifact = derived.build_master_events(
            (source,),
            config_sha256=CONFIG_SHA256,
            code_sha256=CODE_SHA256,
            environment_sha256=ENVIRONMENT_SHA256,
            generated_at_utc=FIXTURE_TIME,
            fixture=False,
        )

        self.assertEqual(tuple(artifact.frame.columns), derived.MASTER_EVENT_COLUMNS_V2)
        self.assertEqual(artifact.manifest.schema_id, "abacus-master-manifest-v2")
        self.assertEqual(artifact.manifest.policy_id, derived.MASTER_EVENTS_POLICY_ID_V2)
        self.assertEqual(artifact.manifest.development_status, "provisional_development")
        self.assertFalse(artifact.manifest.fixture)
        self.assertFalse(artifact.manifest.training_approved)
        jan = artifact.frame.loc[artifact.frame["period_start"] == "2020-01-01"]
        self.assertEqual(jan["state"].tolist(), ["finite", "withdrawn", "finite"])
        self.assertEqual(jan["value"].tolist(), [100.0, None, 101.0])

        identity = derived.make_derivation_identity(
            (source,),
            config_sha256=CONFIG_SHA256,
            code_sha256=CODE_SHA256,
            environment_sha256=ENVIRONMENT_SHA256,
            dataset="master_events",
        )
        with tempfile.TemporaryDirectory(prefix="abacus-dm1-stateful-") as directory:
            csv_path, manifest_path = derived.write_master_artifact(directory, artifact)
            loaded = derived.load_master_events(
                csv_path, manifest_path, expected_identity=identity,
            )

        assert_frame_equal(loaded.frame, artifact.frame, check_exact=True)
        self.assertEqual(loaded.identity.policy_id, derived.MASTER_EVENTS_POLICY_ID_V2)


class FeatureDerivationTests(unittest.TestCase):
    def test_per_origin_values_and_exact_change_operands(self) -> None:
        result = derived.derive_master_features((source_snapshot(),), ORIGINS, feature_policy())

        self.assertEqual(result["origin"].tolist(), list(ORIGINS))
        self.assertEqual(result.loc[0, "CPI__level__value"], 121.0)
        self.assertAlmostEqual(cast(float, result.loc[0, "CPI__mom__value"]), 0.1)
        self.assertEqual(result.loc[0, "CPI__mom__numerator_version"], "cpi-3")
        self.assertEqual(result.loc[0, "CPI__mom__denominator_version"], "cpi-2")
        self.assertEqual(result.loc[0, "CPI__mom__denominator_period_end"], "2020-02-29")
        self.assertTrue(bool(result.loc[1, "CPI__level__missing"]))
        self.assertAlmostEqual(
            cast(float, result.loc[2, "CPI__yoy__value"]), 127.0 / 101.0 - 1.0
        )
        self.assertEqual(result.loc[2, "CPI__yoy__denominator_version"], "cpi-jan-revised")

    def test_post_origin_release_does_not_change_earlier_feature_rows(self) -> None:
        original = source_snapshot("a" * 64)
        changed_rows = pd.concat(
            (
                original.events,
                pd.DataFrame(
                    [
                        [
                            "CPI",
                            pd.Timestamp("2020-01-01"),
                            pd.Timestamp("2020-01-31"),
                            pd.Timestamp("2020-05-05"),
                            999.0,
                            "cpi-jan-post-origin",
                        ]
                    ],
                    columns=list(EVENT_COLUMNS),
                ),
            ),
            ignore_index=True,
        )
        changed = derived.SourceSnapshotV1(
            source=original.source,
            snapshot_id="b" * 64,
            series=original.series,
            events=changed_rows,
        )
        before = derived.derive_master_features((original,), ORIGINS, feature_policy())
        after = derived.derive_master_features((changed,), ORIGINS, feature_policy())

        assert_frame_equal(before.iloc[:2], after.iloc[:2], check_exact=True)
        self.assertNotEqual(
            before.loc[2, "CPI__yoy__denominator_version"],
            after.loc[2, "CPI__yoy__denominator_version"],
        )

    def test_latest_state_excludes_withdrawn_period_without_resurrecting_old_value(self) -> None:
        source = stateful_source_snapshot()
        policy = derived.FeaturePolicyV1(
            policy_id="fixture-stateful-latest-v1",
            series=(derived.FeatureSeriesPolicyV1(
                series="CPI",
                units="Index units",
                adjustment="SA",
                native_cadence="M",
                period_policy="calendar_month",
                aggregation_mode="passthrough",
                period_selection="latest_available",
                include_level=True,
                include_mom=True,
            ),),
        )
        result = derived.derive_master_features(
            (source,), ("2020-03-31", "2020-04-30", "2020-05-31"), policy
        )

        # February is finite by March 31, but its January denominator is
        # withdrawn; the old January value must not be revived.
        self.assertEqual(result.loc[0, "CPI__level__value"], 110.0)
        self.assertTrue(bool(result.loc[0, "CPI__mom__missing"]))
        self.assertEqual(result.loc[0, "CPI__mom__missing_reason"], "missing_denominator")
        # The April replacement restores the exact January denominator and
        # yields February MoM, with the replacement version in the operands.
        self.assertEqual(result.loc[1, "CPI__level__value"], 110.0)
        self.assertAlmostEqual(result.loc[1, "CPI__mom__value"], 110.0 / 101.0 - 1.0)
        self.assertEqual(result.loc[1, "CPI__mom__denominator_version"], "2020-04-10")

    def test_explicit_state_rows_do_not_revive_withdrawn_denominator(self) -> None:
        events = validate_tombstone_events(pd.DataFrame([
            ["CPI", "2020-01-01", "2020-01-31", "2020-02-11", 100.0, "v1", "finite"],
            ["CPI", "2020-01-01", "2020-01-31", "2020-03-11", None, "v2", "withdrawn"],
            ["CPI", "2020-02-01", "2020-02-29", "2020-03-11", 110.0, "v3", "finite"],
        ], columns=[*EVENT_COLUMNS, "state"]))
        source = derived.SourceSnapshotV1(
            source="fixture-explicit-state",
            snapshot_id="e" * 64,
            series=(derived.SourceSeriesV1(series="CPI", units="Index units", adjustment="SA"),),
            events=events,
        )
        policy = derived.FeaturePolicyV1(
            policy_id="fixture-explicit-state-v1",
            series=(derived.FeatureSeriesPolicyV1(
                series="CPI",
                units="Index units",
                adjustment="SA",
                native_cadence="M",
                period_policy="calendar_month",
                aggregation_mode="passthrough",
                period_selection="latest_available",
                include_level=True,
                include_mom=True,
            ),),
        )

        result = derived.derive_master_features((source,), ("2020-03-31",), policy)

        self.assertFalse(source.events.attrs)
        self.assertTrue(bool(result.loc[0, "CPI__mom__missing"]))
        self.assertEqual(result.loc[0, "CPI__mom__missing_reason"], "missing_denominator")

    def test_release_lag_uses_latest_completed_month_for_change_operands(self) -> None:
        rows: list[list[object]] = []
        for index, value in enumerate((100.0, 110.0, 121.0)):
            start = pd.Timestamp("2020-01-01") + pd.DateOffset(months=index)
            end = start + pd.offsets.MonthEnd(0)
            rows.append([
                "CPI", start, end, end + pd.Timedelta(days=10), value, f"cpi-{index + 1}"
            ])
        source = derived.SourceSnapshotV1(
            source="fixture-release-lag",
            snapshot_id="c" * 64,
            series=(derived.SourceSeriesV1(series="CPI", units="Index units", adjustment="SA"),),
            events=event_frame(rows),
        )
        policy = derived.FeaturePolicyV1(
            policy_id="fixture-release-lag-v1",
            series=(derived.FeatureSeriesPolicyV1(
                series="CPI",
                units="Index units",
                adjustment="SA",
                native_cadence="M",
                period_policy="calendar_month",
                aggregation_mode="passthrough",
                period_selection="latest_available",
                include_level=True,
                include_mom=True,
                include_yoy=False,
            ),),
        )

        result = derived.derive_master_features((source,), ("2020-03-31",), policy)
        self.assertEqual(result.loc[0, "CPI__level__period_end"], "2020-02-29")
        self.assertEqual(result.loc[0, "CPI__level__value"], 110.0)
        self.assertAlmostEqual(result.loc[0, "CPI__mom__value"], 0.1)
        self.assertEqual(result.loc[0, "CPI__mom__numerator_period_end"], "2020-02-29")
        self.assertEqual(result.loc[0, "CPI__mom__denominator_period_end"], "2020-01-31")

    def test_verified_loader_pipeline_equality_and_run_hash(self) -> None:
        source = source_snapshot()
        policy = feature_policy()
        artifact = derived.build_master_features(
            (source,), ORIGINS, policy,
            config_sha256=CONFIG_SHA256,
            code_sha256=CODE_SHA256,
            environment_sha256=ENVIRONMENT_SHA256,
            generated_at_utc=FIXTURE_TIME,
        )
        with tempfile.TemporaryDirectory(prefix="abacus-dm1-fixture-") as directory:
            csv_path, manifest_path = derived.write_master_artifact(directory, artifact)
            loaded = derived.load_master_features(
                csv_path,
                manifest_path,
                policy=policy,
                expected_identity=feature_identity(source),
            )
            with self.assertRaises(derived.DerivedIntegrityError):
                derived.record_feature_consumption("fixture-run-before-equality", loaded)
            derived.assert_features_pipeline_equal(loaded, (source,), ORIGINS, policy)
            record = derived.record_feature_consumption("fixture-run-1", loaded)

        self.assertFalse(loaded.recomputed)
        self.assertEqual(loaded.file_sha256, hashlib.sha256(artifact.csv_bytes).hexdigest())
        self.assertEqual(record.feature_file_sha256, loaded.file_sha256)
        self.assertEqual(record.materialization, "verified_file")
        self.assertEqual(record.derivation_identity, loaded.manifest.derivation_identity)

    def test_stale_identity_requires_and_accepts_explicit_recompute(self) -> None:
        source = source_snapshot()
        policy = feature_policy()
        stale = derived.build_master_features(
            (source,), ORIGINS, policy,
            config_sha256=CONFIG_SHA256,
            code_sha256=CODE_SHA256,
            environment_sha256=ENVIRONMENT_SHA256,
            generated_at_utc=FIXTURE_TIME,
        )
        current_identity = feature_identity(source, code_sha256="4" * 64)
        replacement = derived.build_master_features(
            (source,), ORIGINS, policy,
            config_sha256=CONFIG_SHA256,
            code_sha256="4" * 64,
            environment_sha256=ENVIRONMENT_SHA256,
            generated_at_utc=FIXTURE_TIME,
        )
        calls: list[str] = []
        with tempfile.TemporaryDirectory(prefix="abacus-dm1-stale-") as directory:
            csv_path, manifest_path = derived.write_master_artifact(directory, stale)
            with self.assertRaises(derived.DerivedRecomputeRequired):
                derived.load_master_features(
                    csv_path, manifest_path, policy=policy, expected_identity=current_identity,
                )

            def recompute() -> derived.MasterArtifact:
                calls.append("recompute")
                return replacement

            loaded = derived.load_master_features(
                csv_path,
                manifest_path,
                policy=policy,
                expected_identity=current_identity,
                recompute=recompute,
            )

        self.assertEqual(calls, ["recompute"])
        self.assertTrue(loaded.recomputed)
        derived.assert_features_pipeline_equal(loaded, (source,), ORIGINS, policy)
        self.assertEqual(loaded.manifest.derivation_identity, current_identity)
        self.assertEqual(
            derived.record_feature_consumption("fixture-run-2", loaded).materialization,
            "recomputed",
        )

    def test_stale_policy_identity_requires_explicit_recompute(self) -> None:
        source = source_snapshot()
        stale_policy = feature_policy()
        current_policy = derived.FeaturePolicyV1(
            policy_id="fixture-per-origin-v2",
            series=stale_policy.series,
        )
        stale = derived.build_master_features(
            (source,), ORIGINS, stale_policy,
            config_sha256=CONFIG_SHA256,
            code_sha256=CODE_SHA256,
            environment_sha256=ENVIRONMENT_SHA256,
            generated_at_utc=FIXTURE_TIME,
        )
        current_identity = derived.make_derivation_identity(
            (source,), current_policy,
            config_sha256=CONFIG_SHA256,
            code_sha256=CODE_SHA256,
            environment_sha256=ENVIRONMENT_SHA256,
        )
        replacement = derived.build_master_features(
            (source,), ORIGINS, current_policy,
            config_sha256=CONFIG_SHA256,
            code_sha256=CODE_SHA256,
            environment_sha256=ENVIRONMENT_SHA256,
            generated_at_utc=FIXTURE_TIME,
        )
        with tempfile.TemporaryDirectory(prefix="abacus-dm1-policy-stale-") as directory:
            csv_path, manifest_path = derived.write_master_artifact(directory, stale)
            with self.assertRaises(derived.DerivedRecomputeRequired):
                derived.load_master_features(
                    csv_path,
                    manifest_path,
                    policy=current_policy,
                    expected_identity=current_identity,
                )
            loaded = derived.load_master_features(
                csv_path,
                manifest_path,
                policy=current_policy,
                expected_identity=current_identity,
                recompute=lambda: replacement,
            )

        self.assertTrue(loaded.recomputed)
        self.assertEqual(loaded.manifest.policy_id, current_policy.policy_id)
        self.assertEqual(loaded.manifest.derivation_identity, current_identity)
        derived.assert_features_pipeline_equal(loaded, (source,), ORIGINS, current_policy)


class StrictLoadingTests(unittest.TestCase):
    @staticmethod
    def _tamper_coverage(manifest_path: Path) -> None:
        payload = json.loads(manifest_path.read_bytes())
        record = payload["coverage"][0]
        record["available_rows"] = 0
        record["missing_rows"] = record["total_rows"]
        manifest_path.write_bytes(
            json.dumps(payload, ensure_ascii=True, sort_keys=True, separators=(",", ":")).encode()
        )

    def test_event_loader_rejects_tampered_coverage(self) -> None:
        source = source_snapshot()
        artifact = derived.build_master_events(
            (source,),
            config_sha256=CONFIG_SHA256,
            code_sha256=CODE_SHA256,
            environment_sha256=ENVIRONMENT_SHA256,
            generated_at_utc=FIXTURE_TIME,
        )
        identity = derived.make_derivation_identity(
            (source,),
            config_sha256=CONFIG_SHA256,
            code_sha256=CODE_SHA256,
            environment_sha256=ENVIRONMENT_SHA256,
            dataset="master_events",
        )
        with tempfile.TemporaryDirectory(prefix="abacus-dm1-coverage-events-") as directory:
            _, manifest_path = derived.write_master_artifact(directory, artifact)
            self._tamper_coverage(manifest_path)
            with self.assertRaises(derived.DerivedIntegrityError):
                derived.load_master_events(
                    Path(directory) / artifact.csv_name,
                    manifest_path,
                    expected_identity=identity,
                )

    def test_feature_loader_rejects_tampered_coverage(self) -> None:
        source = source_snapshot()
        policy = feature_policy()
        artifact = derived.build_master_features(
            (source,), ORIGINS, policy,
            config_sha256=CONFIG_SHA256,
            code_sha256=CODE_SHA256,
            environment_sha256=ENVIRONMENT_SHA256,
            generated_at_utc=FIXTURE_TIME,
        )
        with tempfile.TemporaryDirectory(prefix="abacus-dm1-coverage-features-") as directory:
            csv_path, manifest_path = derived.write_master_artifact(directory, artifact)
            self._tamper_coverage(manifest_path)
            with self.assertRaises(derived.DerivedIntegrityError):
                derived.load_master_features(
                    csv_path,
                    manifest_path,
                    policy=policy,
                    expected_identity=feature_identity(source),
                )

    def test_event_loader_checks_current_identity_and_sidecar(self) -> None:
        source = source_snapshot()
        artifact = derived.build_master_events(
            (source,),
            config_sha256=CONFIG_SHA256,
            code_sha256=CODE_SHA256,
            environment_sha256=ENVIRONMENT_SHA256,
            generated_at_utc=FIXTURE_TIME,
        )
        identity = derived.make_derivation_identity(
            (source,),
            config_sha256=CONFIG_SHA256,
            code_sha256=CODE_SHA256,
            environment_sha256=ENVIRONMENT_SHA256,
            dataset="master_events",
        )
        with tempfile.TemporaryDirectory(prefix="abacus-dm1-events-") as directory:
            csv_path, manifest_path = derived.write_master_artifact(directory, artifact)
            loaded = derived.load_master_events(
                csv_path, manifest_path, expected_identity=identity,
            )
            self.assertEqual(tuple(loaded.frame.columns), derived.MASTER_EVENT_COLUMNS_V1)
            self.assertEqual(loaded.frame.to_dict(orient="records"), artifact.frame.to_dict(orient="records"))

            csv_path.write_bytes(csv_path.read_bytes().replace(b'"100.0"', b'"100.1"', 1))
            with self.assertRaises(derived.DerivedIntegrityError):
                derived.load_master_events(csv_path, manifest_path, expected_identity=identity)


if __name__ == "__main__":
    unittest.main()
