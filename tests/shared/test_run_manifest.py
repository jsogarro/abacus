"""Offline tests for canonical run manifest persistence."""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest
from collections.abc import Callable
from unittest.mock import patch

import numpy as np

from abacus_core.experiment_contracts import ContractViolation, ExperimentRun
from abacus_core.seeding import SeedRecord
from abacus_core.run_manifest import (
    RunManifestError,
    config_digest,
    read_manifest,
    resolve_code_commit,
    write_manifest,
)

COMMIT = "ea5335f16352aeb4b129715d58cc1dff7666ec98"
CONFIG_HASH = "c0" * 32
#: The live lock, so a fixture run is admissible. PR-19.7 refuses any other digest
#: once the pre-registration is frozen; `"ab" * 32` is the shape to fall back to if
#: the lock is ever cleared.
PREREG_HASH = ExperimentRun.FROZEN_PREREG_HASH or "ab" * 32


def make_run(**changes: object) -> ExperimentRun:
    fields: dict[str, object] = {
        "run_id": "R1",
        "code_commit": COMMIT,
        "config_hash": CONFIG_HASH,
        "prereg_hash": PREREG_HASH,
        "seed": 1,
        "hyperparameters": {"lr": 0.001, "model": {"hidden": 16}},
        "arm": "arm1",
        "timestamp": dt.datetime(2026, 9, 19, 12, 0),
        "gpu_hours": 0.0,
    }
    fields.update(changes)
    return ExperimentRun(**fields)


def load_document(path: Path) -> dict[str, object]:
    decoded: object = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(decoded, dict):
        raise AssertionError("manifest fixture must be an object")
    return {key: value for key, value in decoded.items() if type(key) is str}


def write_document(path: Path, document: object) -> None:
    path.write_text(json.dumps(document, allow_nan=True), encoding="utf-8")


def document_digest(document: dict[str, object]) -> str:
    """Recompute the document digest independently of the module under test."""
    payload = {name: document[name] for name in document if name != "document_hash"}
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"),
                         ensure_ascii=True, allow_nan=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def reseal(document: dict[str, object]) -> dict[str, object]:
    """Restamp the document digest, as a legitimate rewrite of the file would."""
    document["document_hash"] = document_digest(document)
    return document


def make_record(seed: int = 1) -> SeedRecord:
    return SeedRecord(seed, "randomized", "3.12.8", "2.0.2")


def object_field(value: object, field: str) -> dict[str, object]:
    if not isinstance(value, dict):
        raise AssertionError(f"{field} must be an object")
    return {key: item for key, item in value.items() if type(key) is str}


class ConfigDigestTests(unittest.TestCase):
    def test_order_and_integral_numeric_types_are_normalized(self) -> None:
        first = config_digest({"model": {"hidden": 16, "dropout": 0.1}, "lr": 0.001})
        second = config_digest({"lr": 0.001, "model": {"dropout": 0.1, "hidden": 16.0}})
        third = config_digest({"model": {"hidden": np.int64(16), "dropout": 0.1}, "lr": 0.001})
        self.assertEqual(first, second)
        self.assertEqual(first, third)
        self.assertNotEqual(first, config_digest({"model": {"hidden": 16.5}, "lr": 0.001}))

    def test_invalid_values_are_contract_violations(self) -> None:
        for config in (
            {"value": float("nan")},
            {"value": float("inf")},
            {"value": object()},
            {1: "not a string key"},
        ):
            with self.subTest(config=repr(config)):
                with self.assertRaises(ContractViolation):
                    config_digest(config)

    def test_recursive_config_is_a_contract_violation(self) -> None:
        config: dict[str, object] = {}
        config["self"] = config
        with self.assertRaisesRegex(ContractViolation, "recursive"):
            config_digest(config)


class CommitResolverTests(unittest.TestCase):
    def test_explicit_commit_precedence_and_empty_env_mapping(self) -> None:
        with patch("abacus_core.run_manifest.subprocess.run") as run_git:
            self.assertEqual(
                resolve_code_commit(env={"ABACUS_CODE_COMMIT": COMMIT, "GITHUB_SHA": "bad"}),
                COMMIT,
            )
            self.assertEqual(resolve_code_commit(env={"GITHUB_SHA": COMMIT}), COMMIT)
            run_git.assert_not_called()

        with patch(
            "abacus_core.run_manifest.subprocess.run",
            return_value=subprocess.CompletedProcess(["git"], 0, stdout=f" {COMMIT}\n"),
        ) as run_git:
            self.assertEqual(resolve_code_commit(env={}, cwd=Path("/tmp/repository")), COMMIT)
            run_git.assert_called_once_with(
                ["git", "rev-parse", "HEAD"],
                cwd=Path("/tmp/repository"),
                env={},
                capture_output=True,
                text=True,
                check=True,
                timeout=10,
            )

    def test_default_environment_is_used_only_when_env_is_none(self) -> None:
        with patch.dict(os.environ, {"ABACUS_CODE_COMMIT": COMMIT}, clear=True):
            self.assertEqual(resolve_code_commit(), COMMIT)

    def test_present_but_invalid_preferred_value_does_not_fall_back(self) -> None:
        for env in (
            {"ABACUS_CODE_COMMIT": "", "GITHUB_SHA": COMMIT},
            {"ABACUS_CODE_COMMIT": f" {COMMIT} ", "GITHUB_SHA": COMMIT},
            {"GITHUB_SHA": "abbreviated"},
        ):
            with self.subTest(env=env):
                with patch("abacus_core.run_manifest.subprocess.run") as run_git:
                    with self.assertRaises(ContractViolation):
                        resolve_code_commit(env=env)
                    run_git.assert_not_called()

    def test_git_failures_name_the_environment_override(self) -> None:
        failures: tuple[BaseException, ...] = (
            FileNotFoundError("git unavailable"),
            subprocess.CalledProcessError(128, ["git", "rev-parse", "HEAD"]),
            subprocess.TimeoutExpired(["git", "rev-parse", "HEAD"], 10),
        )
        for failure in failures:
            with self.subTest(failure=type(failure).__name__):
                with patch("abacus_core.run_manifest.subprocess.run", side_effect=failure):
                    with self.assertRaisesRegex(RunManifestError, "ABACUS_CODE_COMMIT") as raised:
                        resolve_code_commit(env={})
                    self.assertIs(raised.exception.__cause__, failure)

    def test_successful_git_command_must_return_a_full_commit(self) -> None:
        for stdout in ("", "1234567\n", "G" * 40):
            with self.subTest(stdout=stdout):
                completed = subprocess.CompletedProcess(["git"], 0, stdout=stdout)
                with patch("abacus_core.run_manifest.subprocess.run", return_value=completed):
                    with self.assertRaises(ContractViolation):
                        resolve_code_commit(env={})


class ManifestTests(unittest.TestCase):
    def test_round_trip_has_exact_versioned_shape_and_identity(self) -> None:
        run = make_run(
            timestamp=dt.datetime(
                2026, 9, 19, 12, 0, tzinfo=dt.timezone(dt.timedelta(hours=-4))
            )
        )
        record = make_record()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "run.json"
            self.assertEqual(write_manifest(run, path, seed_record=record), run.manifest_hash)
            document = load_document(path)
            self.assertEqual(
                set(document),
                {"schema", "run", "manifest_hash", "seed_record", "document_hash"},
            )
            self.assertEqual(document["document_hash"], document_digest(document))
            self.assertEqual(document["schema"], "abacus-run-manifest-v1")
            self.assertEqual(document["manifest_hash"], run.manifest_hash)
            self.assertEqual(document["seed_record"], record.to_dict())
            self.assertEqual(
                set(object_field(document["run"], "run")),
                {
                    "run_id", "code_commit", "config_hash", "prereg_hash", "seed",
                    "arm", "hyperparameters", "timestamp", "gpu_hours",
                },
            )
            restored = read_manifest(path)
        self.assertEqual(restored.manifest_hash, run.manifest_hash)
        self.assertEqual(restored.timestamp, run.timestamp)
        self.assertEqual(restored.timestamp.utcoffset(), dt.timedelta(hours=-4))
        self.assertEqual(dict(restored.hyperparameters), dict(run.hyperparameters))

    def test_default_seed_record_is_null(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "run.json"
            write_manifest(make_run(), path)
            self.assertIsNone(load_document(path)["seed_record"])
            self.assertEqual(read_manifest(path).manifest_hash, make_run().manifest_hash)

    def test_write_hash_matches_the_normalized_values_it_persists(self) -> None:
        baseline = make_run().manifest_hash
        run = make_run()
        model = run.hyperparameters["model"]
        self.assertIsInstance(model, dict)
        model["hidden"] = 16.0
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "run.json"
            digest = write_manifest(run, path)
            self.assertEqual(digest, baseline)
            self.assertEqual(read_manifest(path).manifest_hash, baseline)

    def test_identity_tampering_is_rejected(self) -> None:
        for field, value in (("manifest_hash", "f" * 64), ("arm", "arm2")):
            with self.subTest(field=field):
                with tempfile.TemporaryDirectory() as directory:
                    path = Path(directory) / "run.json"
                    write_manifest(make_run(), path)
                    document = load_document(path)
                    if field == "manifest_hash":
                        document[field] = value
                    else:
                        run_object = object_field(document["run"], "run")
                        run_object[field] = value
                        document["run"] = run_object
                    write_document(path, reseal(document))
                    with self.assertRaisesRegex(RunManifestError, "manifest hash"):
                        read_manifest(path)

    def test_timestamp_run_id_and_gpu_hours_do_not_change_identity(self) -> None:
        run = make_run()
        other = make_run(
            run_id="R2", timestamp=dt.datetime(2027, 1, 2, 3, 4, 5), gpu_hours=2.5
        )
        self.assertEqual(other.manifest_hash, run.manifest_hash)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "run.json"
            write_manifest(run, path)
            document = load_document(path)
            run_object = object_field(document["run"], "run")
            run_object.update(
                run_id="R2", timestamp="2027-01-02T03:04:05+02:00", gpu_hours=2.5
            )
            document["run"] = run_object
            write_document(path, reseal(document))
            restored = read_manifest(path)
        self.assertEqual(restored.manifest_hash, run.manifest_hash)
        self.assertEqual(restored.run_id, "R2")
        self.assertEqual(restored.gpu_hours, 2.5)

    def test_supported_metadata_round_trips_without_affecting_identity(self) -> None:
        run = make_run()
        record = make_record()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "run.json"
            write_manifest(run, path, seed_record=record)
            document = load_document(path)
            stored_record = object_field(document["seed_record"], "seed_record")
            stored_record["python_version"] = "99.0"
            stored_record["numpy_version"] = "99.0"
            document["seed_record"] = stored_record
            write_document(path, reseal(document))
            self.assertEqual(read_manifest(path).manifest_hash, run.manifest_hash)
            self.assertEqual(load_document(path)["seed_record"], stored_record)

    def test_editing_any_field_outside_run_identity_is_detected(self) -> None:
        def edit_nested(document: dict[str, object], section: str, **changes: object) -> None:
            nested = object_field(document[section], section)
            nested.update(changes)
            document[section] = nested

        cases: tuple[tuple[str, Callable[[dict[str, object]], None]], ...] = (
            ("run.run_id", lambda d: edit_nested(d, "run", run_id="FORGED")),
            ("run.timestamp", lambda d: edit_nested(d, "run", timestamp="1999-01-01T00:00:00")),
            ("run.gpu_hours", lambda d: edit_nested(d, "run", gpu_hours=99999.0)),
            ("seed_record.numpy_version",
             lambda d: edit_nested(d, "seed_record", numpy_version="1.19.0")),
            ("seed_record.python_version",
             lambda d: edit_nested(d, "seed_record", python_version="2.7.18")),
            ("seed_record deleted", lambda d: d.update(seed_record=None)),
        )
        for label, edit in cases:
            with self.subTest(field=label):
                with tempfile.TemporaryDirectory() as directory:
                    path = Path(directory) / "run.json"
                    write_manifest(make_run(), path, seed_record=make_record())
                    document = load_document(path)
                    edit(document)
                    write_document(path, document)
                    with self.assertRaisesRegex(RunManifestError, "document hash"):
                        read_manifest(path)

    def test_document_hash_must_be_present_and_a_digest(self) -> None:
        for value in (None, "", "zz" * 32, "f" * 63, 1):
            with self.subTest(value=value):
                with tempfile.TemporaryDirectory() as directory:
                    path = Path(directory) / "run.json"
                    write_manifest(make_run(), path)
                    document = load_document(path)
                    document["document_hash"] = value
                    write_document(path, document)
                    with self.assertRaises(RunManifestError):
                        read_manifest(path)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "run.json"
            write_manifest(make_run(), path)
            document = load_document(path)
            del document["document_hash"]
            write_document(path, document)
            with self.assertRaisesRegex(RunManifestError, "must contain exactly"):
                read_manifest(path)

    def test_seed_record_must_match_and_have_exact_valid_fields(self) -> None:
        record = make_record(2)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "run.json"
            with self.assertRaisesRegex(RunManifestError, "seed"):
                write_manifest(make_run(), path, seed_record=record)
            with self.assertRaisesRegex(RunManifestError, "SeedRecord"):
                write_manifest(make_run(), path, seed_record=record.to_dict())
            write_manifest(make_run(), path, seed_record=make_record())
            original = load_document(path)
            mutations: tuple[Callable[[dict[str, object]], object], ...] = (
                lambda item: item.update(seed=2),
                lambda item: item.update(extra="field"),
                lambda item: item.update(python_hash_seed=1),
                lambda item: item.update(numpy_version=None),
            )
            for mutate in mutations:
                with self.subTest(mutation=mutate):
                    document = dict(original)
                    metadata = object_field(document["seed_record"], "seed_record")
                    mutate(metadata)
                    document["seed_record"] = metadata
                    write_document(path, document)
                    with self.assertRaises(RunManifestError):
                        read_manifest(path)

    def test_invalid_top_level_and_run_shapes_are_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "run.json"
            write_manifest(make_run(), path)
            original = load_document(path)
            mutations: tuple[Callable[[dict[str, object]], object], ...] = (
                lambda item: item.update(schema="future-version"),
                lambda item: item.update(extra="field"),
                lambda item: item.pop("manifest_hash"),
                lambda item: item.update(run=[]),
            )
            for mutate in mutations:
                with self.subTest(mutation=mutate):
                    document = dict(original)
                    mutate(document)
                    write_document(path, document)
                    with self.assertRaises(RunManifestError):
                        read_manifest(path)

            run_mutations: tuple[Callable[[dict[str, object]], object], ...] = (
                lambda item: item.update(extra="field"),
                lambda item: item.pop("arm"),
                lambda item: item.update(arm=1),
                lambda item: item.update(timestamp="not a time"),
                lambda item: item.update(seed=True),
                lambda item: item.update(seed=-1),
                lambda item: item.update(gpu_hours=True),
                lambda item: item.update(gpu_hours=-1),
                lambda item: item.update(gpu_hours=float("inf")),
                lambda item: item.update(code_commit="short"),
                lambda item: item.update(config_hash="z" * 64),
                lambda item: item.update(hyperparameters={"nested": [float("nan")]}),
            )
            for mutate in run_mutations:
                with self.subTest(run_mutation=mutate):
                    document = dict(original)
                    run_object = object_field(document["run"], "run")
                    mutate(run_object)
                    document["run"] = run_object
                    write_document(path, document)
                    with self.assertRaises(RunManifestError):
                        read_manifest(path)

    def test_bad_json_constants_utf8_and_missing_files_are_manifest_errors(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "run.json"
            write_manifest(make_run(), path)
            document = load_document(path)
            stored_hash = document["manifest_hash"]
            self.assertIsInstance(stored_hash, str)
            raw = path.read_text(encoding="utf-8")
            field = f'"manifest_hash":{json.dumps(stored_hash)}'
            self.assertIn(field, raw)
            path.write_text(raw.replace(field, f"{field},{field}", 1), encoding="utf-8")
            with self.assertRaises(RunManifestError):
                read_manifest(path)
            for content in (b"{", b"[]", b"NaN", b"{\"value\": 1e999}"):
                with self.subTest(content=content):
                    path.write_bytes(content)
                    with self.assertRaises(RunManifestError):
                        read_manifest(path)
            path.write_bytes(b"\xff")
            with self.assertRaisesRegex(RunManifestError, str(path)):
                read_manifest(path)
            missing = Path(directory) / "missing.json"
            with self.assertRaisesRegex(RunManifestError, str(missing)):
                read_manifest(missing)

    def test_invalid_write_does_not_replace_existing_destination(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "run.json"
            path.write_bytes(b"previous manifest\n")
            run = make_run(hyperparameters={"nested": {"value": 1}})
            nested = run.hyperparameters["nested"]
            self.assertIsInstance(nested, dict)
            nested["value"] = float("nan")
            with self.assertRaises((RunManifestError, ContractViolation, ValueError)):
                write_manifest(run, path)
            self.assertEqual(path.read_bytes(), b"previous manifest\n")
            self.assertEqual(list(Path(directory).glob(".run.json.*.tmp")), [])

    def test_recursive_hyperparameters_are_manifest_errors_before_write(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "run.json"
            path.write_bytes(b"previous manifest\n")
            run = make_run()
            model = run.hyperparameters["model"]
            self.assertIsInstance(model, dict)
            model["self"] = model
            with self.assertRaisesRegex(RunManifestError, "Invalid run values"):
                write_manifest(run, path)
            self.assertEqual(path.read_bytes(), b"previous manifest\n")
            self.assertEqual(list(Path(directory).glob(".run.json.*.tmp")), [])

    def test_successful_write_atomically_overwrites_destination(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "run.json"
            path.write_bytes(b"old\n")
            run = make_run()
            digest = write_manifest(run, path)
            self.assertEqual(digest, run.manifest_hash)
            self.assertEqual(read_manifest(path).manifest_hash, digest)
            self.assertEqual(list(Path(directory).glob(".run.json.*.tmp")), [])

    def test_replace_failure_preserves_destination_and_cleans_temp(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "run.json"
            path.write_bytes(b"previous manifest\n")
            with patch("abacus_core.run_manifest.os.replace", side_effect=OSError("blocked")):
                with self.assertRaisesRegex(RunManifestError, str(path)):
                    write_manifest(make_run(), path)
            self.assertEqual(path.read_bytes(), b"previous manifest\n")
            self.assertEqual(list(Path(directory).glob(".run.json.*.tmp")), [])


class PublicApiTests(unittest.TestCase):
    def test_module_exports_only_the_requested_api(self) -> None:
        from abacus_core import run_manifest

        self.assertEqual(
            run_manifest.__all__,
            ("RunManifestError", "config_digest", "resolve_code_commit", "write_manifest", "read_manifest"),
        )


if __name__ == "__main__":
    unittest.main()
