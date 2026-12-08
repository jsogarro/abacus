from __future__ import annotations

import base64
import hashlib
import io
import json
import os
import stat
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest import mock

from _vast_helpers import load_script

ROOT = Path(__file__).resolve().parents[2]
MODULE_PATH = ROOT / "scripts/vast/manage.py"
vast_manage = load_script(MODULE_PATH, "vast_manage")
REAL_DEFAULT_STATE = vast_manage.DEFAULT_STATE
REAL_DEFAULT_LOCK_PATH = vast_manage.DEFAULT_LOCK_PATH
TEST_SSH_KEY = "ssh-ed25519 " + base64.b64encode(b"fixture-public-key-blob").decode("ascii")


def valid_config() -> dict[str, object]:
    return {
        "schema_version": 1,
        "label": "abacus-gpu",
        "vast_cli_version": "1.11.0",
        "operator_ssh_key_fingerprint": vast_manage._public_key_fingerprint(TEST_SSH_KEY),
        "template": {
            "name": "Ubuntu 22.04 VM",
            "image": "docker.io/vastai/kvm",
            "hash": "template-hash-123",
            "image_digest": None,
            "disk_gb": 130,
        },
        "rental": {
            "type": "on-demand",
            "max_hourly_usd": 2.0,
            "max_total_usd": 50.0,
            "max_runtime_hours": 12,
        },
        "requirements": {
            "gpu_name": "RTX_5090",
            "num_gpus": 1,
            "gpu_ram_mb": 32000,
            "cpu_ram_mb": 64000,
            "cpu_cores_effective": 8,
            "vms_enabled": True,
            "verified": True,
            "rentable": True,
        },
        "source_sha": "a" * 40,
        "runtime_name": "abacus-gpu-runtime",
        "runtime_lock_sha256": "b" * 64,
    }


def valid_offer(**overrides: object) -> dict[str, object]:
    offer: dict[str, object] = {
        "id": 912345,
        "gpu_name": "RTX 5090",
        "num_gpus": 1,
        "gpu_ram": 32768,
        "cpu_ram": 65536,
        "cpu_cores_effective": 8,
        "disk_space": 256,
        "dph_total": 1.25,
        "duration": 86400,
        "vms_enabled": True,
        "verified": True,
        "rentable": True,
        "is_bid": False,
        "storage_cost": 0.12,
        "inet_up_cost": 0.004,
        "inet_down_cost": 0.003,
        "public_ipaddr": "198.51.100.20",
        "hostname": "private-host.example",
    }
    offer.update(overrides)
    return offer


def valid_instance(instance_id: int = 771122, **overrides: object) -> dict[str, object]:
    instance: dict[str, object] = {
        "id": instance_id,
        "label": "abacus-gpu",
        "template_hash_id": "template-hash-123",
        "image_uuid": "docker.io/vastai/kvm",
        "gpu_name": "RTX 5090",
        "num_gpus": 1,
        "gpu_ram": 32768,
        "cpu_ram": 65536,
        "cpu_cores_effective": 8,
        "disk_space": 130,
        "actual_status": "running",
        "dph_total": 1.25,
    }
    instance.update(overrides)
    return instance


class FakeVastCli:
    """Route mocked CLI calls by documented command shape, with no account access."""

    def __init__(
        self,
        *,
        inventories: list[list[dict[str, object]]] | None = None,
        offers: list[dict[str, object]] | None = None,
        create_failures: int = 0,
        start_failures: int = 0,
        destroy_failures: int = 0,
        create_output: dict[str, object] | None = None,
        detail_statuses: dict[int, list[str | None]] | None = None,
        start_detail_statuses: list[str | None] | None = None,
        ssh_keys: list[dict[str, object]] | None = None,
        stop_verification_fails: bool = False,
        credit: float | None = 1000.0,
    ) -> None:
        self.inventories = list(inventories or [[]])
        self.last_inventory: list[dict[str, object]] = []
        self.offers = offers or [valid_offer()]
        self.create_failures = create_failures
        self.start_failures = start_failures
        self.destroy_failures = destroy_failures
        self.create_output = create_output or {"success": True, "new_contract": 771122}
        self.detail_statuses = detail_statuses or {}
        self.start_detail_statuses = list(start_detail_statuses or [])
        self.ssh_keys = ssh_keys if ssh_keys is not None else [
            {"id": 1, "key": TEST_SSH_KEY, "deleted_at": None}
        ]
        self.stop_verification_fails = stop_verification_fails
        self.credit = credit
        self.stop_was_called = False
        self.stopped_instances: set[int] = set()
        self.started_instances: set[int] = set()
        self.created_labels: dict[int, str] = {}
        self.calls: list[list[str]] = []

    def __call__(self, command: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        self.calls.append(command)
        if kwargs != {
            "capture_output": True,
            "text": True,
            "timeout": vast_manage.COMMAND_TIMEOUT_SECONDS,
            "check": False,
        }:
            raise AssertionError(f"unexpected subprocess options: {kwargs}")
        args = command[1:]
        if args == ["--version"]:
            return subprocess.CompletedProcess(command, 0, "vastai 1.11.0\n", "")
        if args == ["show", "ssh-keys", "--raw"]:
            return subprocess.CompletedProcess(command, 0, json.dumps(self.ssh_keys), "")
        if args == ["show", "user", "--raw"]:
            payload: dict[str, object] = {} if self.credit is None else {"credit": self.credit}
            return subprocess.CompletedProcess(command, 0, json.dumps(payload), "")
        if args == ["show", "instances", "--raw"]:
            if self.inventories:
                self.last_inventory = self.inventories.pop(0)
            return subprocess.CompletedProcess(command, 0, json.dumps(self.last_inventory), "")
        if len(args) == 4 and args[:2] == ["show", "instance"] and args[3] == "--raw":
            if self.stop_was_called and self.stop_verification_fails:
                return subprocess.CompletedProcess(command, 1, "", "unavailable")
            instance_id = int(args[2])
            instance = next(
                (dict(item) for item in self.last_inventory if item.get("id") == instance_id),
                valid_instance(
                    instance_id,
                    **({"label": self.created_labels[instance_id]} if instance_id in self.created_labels else {}),
                ),
            )
            statuses = self.detail_statuses.get(instance_id, [])
            if statuses:
                instance["actual_status"] = statuses.pop(0)
            if instance_id in self.stopped_instances:
                instance["actual_status"] = "stopped"
            if instance_id in self.started_instances:
                instance["actual_status"] = (
                    self.start_detail_statuses.pop(0)
                    if self.start_detail_statuses else "running"
                )
            return subprocess.CompletedProcess(command, 0, json.dumps(instance), "")
        if args[:2] == ["search", "offers"]:
            return subprocess.CompletedProcess(command, 0, json.dumps(self.offers), "")
        if args[:2] == ["create", "instance"]:
            if self.create_failures:
                self.create_failures -= 1
                raise subprocess.TimeoutExpired(command, vast_manage.COMMAND_TIMEOUT_SECONDS)
            if "--label" in args:
                new_id = self.create_output.get("new_contract")
                if isinstance(new_id, int):
                    self.created_labels[new_id] = args[args.index("--label") + 1]
            return subprocess.CompletedProcess(command, 0, json.dumps(self.create_output), "")
        if args[:2] == ["stop", "instance"]:
            self.stop_was_called = True
            self.stopped_instances.add(int(args[2]))
            return subprocess.CompletedProcess(command, 0, '{"success": true}', "")
        if args[:2] == ["start", "instance"]:
            if self.start_failures:
                self.start_failures -= 1
                return subprocess.CompletedProcess(command, 17, "", "unavailable")
            self.started_instances.add(int(args[2]))
            return subprocess.CompletedProcess(command, 0, '{"success": true}', "")
        if args[:2] == ["destroy", "instance"]:
            if self.destroy_failures:
                self.destroy_failures -= 1
                raise subprocess.TimeoutExpired(command, vast_manage.COMMAND_TIMEOUT_SECONDS)
            return subprocess.CompletedProcess(command, 0, '{"success": true}', "")
        raise AssertionError(f"unexpected Vast CLI command: {command}")


class ConfigTests(unittest.TestCase):
    def test_shared_example_fails_closed_until_operator_sets_key_and_source(self) -> None:
        example = json.loads((ROOT / "infra/vast/instance.example.json").read_text())
        with self.assertRaisesRegex(vast_manage.PlanError, "operator_ssh_key_fingerprint"):
            vast_manage.validate_config(example)

    def test_missing_and_malformed_limits_are_rejected(self) -> None:
        config = valid_config()
        config["rental"]["max_hourly_usd"] = None  # type: ignore[index]
        with self.assertRaisesRegex(vast_manage.PlanError, "max_hourly_usd"):
            vast_manage.validate_config(config)

    def test_hourly_and_runtime_ceilings_are_enforced(self) -> None:
        config = valid_config()
        config["rental"]["max_hourly_usd"] = vast_manage.MAX_HOURLY_USD_CEILING + 0.01  # type: ignore[index]
        with self.assertRaisesRegex(vast_manage.PlanError, "max_hourly_usd must not exceed"):
            vast_manage.validate_config(config)
        config = valid_config()
        config["rental"]["max_runtime_hours"] = vast_manage.MAX_RUNTIME_HOURS_CEILING + 1  # type: ignore[index]
        with self.assertRaisesRegex(vast_manage.PlanError, "max_runtime_hours must not exceed"):
            vast_manage.validate_config(config)
        config = valid_config()
        config["rental"]["max_hourly_usd"] = vast_manage.MAX_HOURLY_USD_CEILING  # type: ignore[index]
        config["rental"]["max_runtime_hours"] = 20  # type: ignore[index]
        config["rental"]["max_total_usd"] = vast_manage.MAX_TOTAL_USD_CEILING  # type: ignore[index]
        vast_manage.validate_config(config)

    def test_single_run_total_is_capped_at_100_usd(self) -> None:
        self.assertEqual(vast_manage.MAX_TOTAL_USD_CEILING, 100.0)
        config = valid_config()
        config["rental"]["max_total_usd"] = 100.01  # type: ignore[index]
        with self.assertRaisesRegex(vast_manage.PlanError, "max_total_usd must not exceed"):
            vast_manage.validate_config(config)

    def test_shared_example_rental_limits_are_within_ceilings(self) -> None:
        example = json.loads((ROOT / "infra/vast/instance.example.json").read_text())
        with self.assertRaises(vast_manage.PlanError) as error:
            vast_manage.validate_config(example)
        self.assertNotIn("rental", str(error.exception))

    def test_invalid_gpu_and_non_vm_offer_requirements_are_rejected(self) -> None:
        config = valid_config()
        config["requirements"]["gpu_name"] = "RTX_5090; create instance"  # type: ignore[index]
        config["requirements"]["vms_enabled"] = False  # type: ignore[index]
        with self.assertRaises(vast_manage.PlanError) as error:
            vast_manage.validate_config(config)
        self.assertIn("gpu_name", str(error.exception))
        self.assertIn("vms_enabled must be true", str(error.exception))

    def test_unknown_secret_fields_are_rejected(self) -> None:
        config = valid_config()
        config["api_key"] = "should-not-be-stored"
        with self.assertRaisesRegex(vast_manage.PlanError, "secret-like fields"):
            vast_manage.validate_config(config)

    def test_missing_optional_image_digest_is_reported_as_null(self) -> None:
        config_value = valid_config()
        del config_value["template"]["image_digest"]  # type: ignore[index]
        plan = vast_manage.build_plan(vast_manage.validate_config(config_value), [])
        self.assertIsNone(plan["template"]["image_digest"])

    def test_invalid_template_disk_and_nonfinite_budget_are_rejected(self) -> None:
        config = valid_config()
        config["template"]["disk_gb"] = 129  # type: ignore[index]
        config["rental"]["max_total_usd"] = float("inf")  # type: ignore[index]
        with self.assertRaises(vast_manage.PlanError) as error:
            vast_manage.validate_config(config)
        self.assertIn("at least 130 GB", str(error.exception))
        self.assertIn("finite number", str(error.exception))

    def test_unrepresentable_resource_integer_is_rejected(self) -> None:
        config = valid_config()
        config["requirements"]["gpu_ram_mb"] = 10**400  # type: ignore[index]
        with self.assertRaisesRegex(vast_manage.PlanError, "positive finite integer"):
            vast_manage.validate_config(config)

    def test_config_rejects_duplicate_keys_and_invalid_utf8(self) -> None:
        content = json.dumps(valid_config()).replace(
            '"max_hourly_usd": 2.0',
            '"max_hourly_usd": 0.5, "max_hourly_usd": 2.0',
        )
        with tempfile.TemporaryDirectory() as temporary_directory:
            path = Path(temporary_directory) / "instance.json"
            path.write_text(content, encoding="utf-8")
            with self.assertRaisesRegex(vast_manage.PlanError, "duplicate JSON object key"):
                vast_manage.load_config(path)

            path.write_bytes(b"\xff\xfe")
            with self.assertRaisesRegex(vast_manage.PlanError, "valid UTF-8"):
                vast_manage.load_config(path)

    def test_config_wraps_oversized_json_integer_error(self) -> None:
        digit_limit = sys.get_int_max_str_digits()
        if digit_limit == 0:
            self.skipTest("Python integer string conversion limit is disabled")
        digits = "9" * (digit_limit + 1)
        content = json.dumps(valid_config()).replace(
            '"max_hourly_usd": 2.0', f'"max_hourly_usd": {digits}'
        )
        with tempfile.TemporaryDirectory() as temporary_directory:
            path = Path(temporary_directory) / "instance.json"
            path.write_text(content, encoding="utf-8")
            with self.assertRaisesRegex(vast_manage.PlanError, "not valid finite JSON"):
                vast_manage.load_config(path)

    def test_state_status_must_be_a_string(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            path = Path(temporary_directory) / "state.json"
            state = vast_manage._state_for_create(
                vast_manage.validate_config(valid_config()), valid_offer()
            )
            state["status"] = []
            vast_manage._write_state(path, state)
            with self.assertRaisesRegex(vast_manage.PlanError, "unknown operation status"):
                vast_manage._load_state(path)

    def test_decimal_id_parser_rejects_unbounded_values(self) -> None:
        self.assertIsNone(vast_manage._positive_id("9" * 4301))
        self.assertIsNone(vast_manage._positive_id(10**20))
        self.assertIsNotNone(vast_manage._positive_id(10**19))


class ReadOnlyPlanTests(unittest.TestCase):
    def test_nominal_32gb_64gb_example_matches_reported_vast_capacity(self) -> None:
        example = json.loads(
            (ROOT / "infra/vast/instance.example.json").read_text(encoding="utf-8")
        )
        requirements = example["requirements"]
        self.assertEqual(requirements["gpu_ram_mb"], 32000)
        self.assertEqual(requirements["cpu_ram_mb"], 64000)

        config = vast_manage.validate_config(valid_config())
        self.assertEqual(config["requirements"]["gpu_ram_mb"], requirements["gpu_ram_mb"])
        self.assertEqual(config["requirements"]["cpu_ram_mb"], requirements["cpu_ram_mb"])
        reported_offer = valid_offer(
            id=59190598,
            gpu_ram=32607,
            cpu_ram=64275,
            dph_total=0.7440740740740741,
            verified=None,
            verification="verified",
        )
        offers = [
            reported_offer,
            valid_offer(id=59190599, gpu_ram=31999, cpu_ram=64275),
            valid_offer(id=59190600, gpu_ram=32607, cpu_ram=63999),
        ]
        plan = vast_manage.build_plan(config, offers)
        self.assertEqual([offer["offer_id"] for offer in plan["offers"]], [59190598])

    def test_plan_formats_units_and_never_prints_host_address(self) -> None:
        config = vast_manage.validate_config(valid_config())
        payload = vast_manage.build_plan(config, [valid_offer()])
        rendered = json.dumps(payload)
        self.assertTrue(payload["read_only"])
        self.assertEqual(payload["template"]["hash"], "template-hash-123")
        self.assertEqual(payload["offers"][0]["host_capacity"]["gpu_ram_mb"], 32768)
        self.assertEqual(payload["offers"][0]["host_capacity"]["disk_capacity_gb"], 256)
        self.assertEqual(
            payload["offers"][0]["rates"]["total_offer_usd_per_hour_for_requested_storage"],
            1.25,
        )
        self.assertEqual(payload["offers"][0]["rates"]["storage_usd_per_gb_month"], 0.12)
        self.assertEqual(payload["offers"][0]["rates"]["upload_usd_per_gb"], 0.004)
        self.assertEqual(
            payload["offers"][0]["cost_projection"]["active_period_total_usd_at_max_runtime"],
            15.0,
        )
        self.assertEqual(
            payload["offers"][0]["cost_projection"]["all_in_total_cap_status"],
            "unknown_until_transfer_and_storage_retention_are_bounded",
        )
        self.assertFalse(payload["offers"][0]["cost_projection"]["post_stop_storage_bounded"])
        self.assertNotIn("198.51.100.20", rendered)
        self.assertNotIn("private-host.example", rendered)

    def test_over_budget_offer_is_not_eligible(self) -> None:
        config = valid_config()
        config["rental"]["max_total_usd"] = 10.0  # type: ignore[index]
        plan = vast_manage.build_plan(vast_manage.validate_config(config), [valid_offer()])
        self.assertFalse(plan["offers"][0]["active_period_estimate_within_caps"])

    def test_incompatible_vm_gpu_or_duration_offers_are_filtered(self) -> None:
        config = vast_manage.validate_config(valid_config())
        offers = [
            valid_offer(vms_enabled=False),
            valid_offer(gpu_ram=24576),
            valid_offer(duration=3600),
            valid_offer(is_bid=True),
            valid_offer(id=998877),
        ]
        plan = vast_manage.build_plan(config, offers)
        self.assertEqual([offer["offer_id"] for offer in plan["offers"]], [998877])

    def test_inventory_resource_matching_checks_image_when_template_hash_is_missing(self) -> None:
        config = vast_manage.validate_config(valid_config())
        identity = vast_manage._resource_identity(config)
        self.assertFalse(
            vast_manage._resource_matches(
                valid_instance(template_hash_id=None, image_uuid="different/image"), identity
            )
        )
        self.assertTrue(
            vast_manage._resource_matches(
                valid_instance(template_hash_id=None, image_uuid="docker.io/vastai/kvm"), identity
            )
        )

    def test_identity_accepts_the_tag_vast_resolves_for_an_untagged_image(self) -> None:
        # Live Vast reports the template's image with the tag it resolved
        # (observed 2026-11-08: docker.io/vastai/kvm:cuda-12.9.1-auto).
        config = vast_manage.validate_config(valid_config())
        identity = vast_manage._resource_identity(config)
        state = {"instance_id": 4242, "label": identity["label"], "identity": identity}
        tagged = valid_instance(id=4242, image_uuid="docker.io/vastai/kvm:cuda-12.9.1-auto")
        self.assertTrue(vast_manage._resource_matches(tagged, identity))
        self.assertTrue(vast_manage._known_state_identity_matches(tagged, state))
        for other in ("docker.io/vastai/kvm-evil", "docker.io/vastai/kvm-evil:tag", "different/image:tag"):
            impostor = valid_instance(id=4242, image_uuid=other)
            self.assertFalse(vast_manage._resource_matches(impostor, identity), other)
            self.assertFalse(vast_manage._known_state_identity_matches(impostor, state), other)

    def test_provider_instance_fields_match_saved_template_and_image_identity(self) -> None:
        config = vast_manage.validate_config(valid_config())
        identity = vast_manage._resource_identity(config)
        instance = valid_instance()
        state = vast_manage._state_for_create(config, valid_offer(), instance=instance)
        parsed = vast_manage._parse_instance_list(
            json.dumps({"instances": [instance], "total_instances": 1})
        )

        self.assertEqual(parsed, [instance])
        self.assertTrue(vast_manage._resource_matches(parsed[0], identity))
        self.assertTrue(vast_manage._known_state_resource_matches(parsed[0], state))
        self.assertFalse(
            vast_manage._resource_matches(
                valid_instance(template_hash_id="different-template-hash"), identity
            )
        )

    def test_a_recorded_image_digest_must_match_the_instance(self) -> None:
        digest = "sha256:" + "c" * 64
        config_value = valid_config()
        config_value["template"]["image_digest"] = digest  # type: ignore[index]
        config = vast_manage.validate_config(config_value)
        identity = vast_manage._resource_identity(config)
        state = vast_manage._state_for_create(config, valid_offer(), instance=valid_instance(image_digest=digest))
        self.assertEqual(identity["image_digest"], digest)
        for instance, expected in (
            (valid_instance(image_digest=digest), True),
            (valid_instance(image_digest="sha256:" + "d" * 64), False),
            (valid_instance(), False),  # a digest was pinned and the instance reports none
        ):
            with self.subTest(reported=instance.get("image_digest")):
                self.assertIs(vast_manage._resource_matches(instance, identity), expected)
                self.assertIs(vast_manage._known_state_identity_matches(instance, state), expected)

    def test_version_mismatch_stops_before_offer_search(self) -> None:
        calls: list[list[str]] = []

        def runner(command: list[str], **_: object) -> subprocess.CompletedProcess[str]:
            calls.append(command)
            return subprocess.CompletedProcess(command, 0, "vastai 1.10.0\n", "")

        config = vast_manage.validate_config(valid_config())
        with self.assertRaisesRegex(vast_manage.PlanError, "exactly 1.11.0"):
            vast_manage.run_plan(config, runner=runner)
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0][1:], ["--version"])

    def test_plan_uses_raw_on_demand_storage_query_and_no_mutating_command(self) -> None:
        calls: list[list[str]] = []
        replies = iter((
            subprocess.CompletedProcess(["vastai", "--version"], 0, "vastai 1.11.0\n", ""),
            subprocess.CompletedProcess(
                ["vastai", "search", "offers"], 0, json.dumps([valid_offer()]), ""
            ),
        ))

        def runner(command: list[str], **_: object) -> subprocess.CompletedProcess[str]:
            calls.append(command)
            return next(replies)

        config = vast_manage.validate_config(valid_config())
        plan = vast_manage.run_plan(config, runner=runner)
        self.assertEqual(len(plan["offers"]), 1)
        self.assertEqual(calls[0][1:], ["--version"])
        search = calls[1]
        self.assertEqual(search[1:3], ["search", "offers"])
        self.assertIn("gpu_ram>=32.000", search[3])
        self.assertIn("cpu_ram>=64.000", search[3])
        self.assertIn("vms_enabled=true", search[3])
        self.assertIn("duration>=0.500000000000", search[3])
        self.assertIn("--type", search)
        self.assertIn("on-demand", search)
        self.assertEqual(search[search.index("--storage") + 1], "130")
        self.assertIn("--raw", search)
        self.assertFalse(any(token in {"create", "stop", "destroy"} for token in search))

    def test_query_rounding_keeps_exact_caps_for_local_validation(self) -> None:
        config_value = valid_config()
        config_value["rental"]["max_runtime_hours"] = 1.0  # type: ignore[index]
        config_value["rental"]["max_hourly_usd"] = 1.000000001  # type: ignore[index]
        config = vast_manage.validate_config(config_value)
        calls: list[list[str]] = []
        replies = iter((
            subprocess.CompletedProcess(["vastai", "--version"], 0, "vastai 1.11.0\n", ""),
            subprocess.CompletedProcess(
                ["vastai", "search", "offers"],
                0,
                json.dumps([valid_offer(duration=3600, dph_total=1.000000001)]),
                "",
            ),
        ))

        def runner(command: list[str], **_: object) -> subprocess.CompletedProcess[str]:
            calls.append(command)
            return next(replies)

        plan = vast_manage.run_plan(config, runner=runner)
        query = calls[1][3]
        self.assertIn("duration>=0.041666666666", query)
        self.assertIn("dph_total<=1.00000001", query)
        self.assertEqual([offer["offer_id"] for offer in plan["offers"]], [912345])

    def test_local_offer_filter_rejects_price_above_exact_cap(self) -> None:
        config_value = valid_config()
        config_value["rental"]["max_hourly_usd"] = 1.000000001  # type: ignore[index]
        config = vast_manage.validate_config(config_value)
        plan = vast_manage.build_plan(config, [valid_offer(dph_total=1.000000002)])
        self.assertEqual(plan["offers"], [])

    def test_local_offer_filter_rejects_negative_prices(self) -> None:
        config = vast_manage.validate_config(valid_config())
        offers = [
            valid_offer(dph_total=-1.0),
            valid_offer(storage_cost=-0.1),
            valid_offer(inet_up_cost=-0.1),
            valid_offer(inet_down_cost=-0.1),
        ]
        plan = vast_manage.build_plan(config, offers)
        self.assertEqual(plan["offers"], [])

    def test_malformed_json_and_cli_failures_are_sanitized(self) -> None:
        calls = 0

        def malformed(command: list[str], **_: object) -> subprocess.CompletedProcess[str]:
            nonlocal calls
            calls += 1
            stdout = "vastai 1.11.0" if calls == 1 else "not-json"
            return subprocess.CompletedProcess(command, 0, stdout, "")

        config = vast_manage.validate_config(valid_config())
        with self.assertRaisesRegex(vast_manage.PlanError, "malformed JSON"):
            vast_manage.run_plan(config, runner=malformed)

        def failed(command: list[str], **_: object) -> subprocess.CompletedProcess[str]:
            return subprocess.CompletedProcess(command, 17, "", "api_key=do-not-print")

        with self.assertRaises(vast_manage.PlanError) as error:
            vast_manage.run_plan(config, runner=failed)
        self.assertNotIn("do-not-print", str(error.exception))


class LifecycleTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary_directory.cleanup)
        self.state_file = Path(self.temporary_directory.name) / "private" / "vast-instance.json"
        original_state_path = vast_manage.DEFAULT_STATE
        vast_manage.DEFAULT_STATE = self.state_file
        self.addCleanup(setattr, vast_manage, "DEFAULT_STATE", original_state_path)
        original_lock_path = vast_manage.DEFAULT_LOCK_PATH
        vast_manage.DEFAULT_LOCK_PATH = Path(self.temporary_directory.name) / "private" / "vast-account.lock"
        self.addCleanup(setattr, vast_manage, "DEFAULT_LOCK_PATH", original_lock_path)
        outputs_dir = Path(self.temporary_directory.name) / "vast-outputs" / "verified-run"
        outputs_dir.mkdir(parents=True)
        timing_bytes = b'{"exit_code": 0}\n'
        (outputs_dir / "timing.json").write_bytes(timing_bytes)
        (outputs_dir / "VERIFIED").write_text(
            f"# instance_id=771122\n# run=verified-run\n{hashlib.sha256(timing_bytes).hexdigest()}  ./timing.json\n",
            encoding="utf-8",
        )
        self.verified_output_dir = outputs_dir
        env_patcher = mock.patch.dict(
            os.environ,
            {
                "VASTAI_BIN": str(Path(self.temporary_directory.name) / "nonexistent-vastai"),
                "ABACUS_VAST_OUTPUTS": str(outputs_dir.parent),
            },
            clear=False,
        )
        env_patcher.start()
        self.addCleanup(env_patcher.stop)
        self.assertTrue(vast_manage.DEFAULT_STATE.is_relative_to(Path(self.temporary_directory.name)))
        self.assertTrue(vast_manage.DEFAULT_LOCK_PATH.is_relative_to(Path(self.temporary_directory.name)))
        self.assertTrue(Path(os.environ["VASTAI_BIN"]).is_relative_to(Path(self.temporary_directory.name)))
        self.config = vast_manage.validate_config(valid_config())

    def create(self, config: dict[str, object], offer_id: int, **kwargs: object) -> dict[str, object]:
        return vast_manage.run_create(
            config,
            offer_id,
            acknowledge_manual_runtime=True,
            **kwargs,
        )

    def test_create_rechecks_selected_offer_and_total_cap_before_mutation(self) -> None:
        config_value = valid_config()
        config_value["rental"]["max_total_usd"] = 10.0  # type: ignore[index]
        config = vast_manage.validate_config(config_value)
        cli = FakeVastCli()
        with self.assertRaisesRegex(vast_manage.PlanError, "total cap"):
            self.create(config, 912345, state_file=self.state_file, runner=cli)
        self.assertFalse(any(call[1:3] == ["create", "instance"] for call in cli.calls))
        self.assertFalse(self.state_file.exists())

    def test_create_uses_pinned_cli_raw_args_and_private_atomic_state(self) -> None:
        cli = FakeVastCli()
        result = self.create(self.config, 912345, state_file=self.state_file, runner=cli)
        self.assertEqual(result["action"], "created")
        self.assertEqual(result["instance_id"], 771122)
        self.assertEqual(result["actual_status"], "running")
        create_call = next(call for call in cli.calls if call[1:3] == ["create", "instance"])
        self.assertEqual(create_call[3], "912345")
        self.assertEqual(create_call[create_call.index("--template_hash") + 1], "template-hash-123")
        self.assertEqual(create_call[create_call.index("--disk") + 1], "130")
        self.assertEqual(create_call[create_call.index("--label") + 1], "abacus-gpu")
        self.assertIn("--cancel-unavail", create_call)
        self.assertEqual(create_call[-1], "--raw")
        self.assertTrue(all(isinstance(call, list) for call in cli.calls))
        state = json.loads(self.state_file.read_text(encoding="utf-8"))
        self.assertEqual(state["status"], "ready")
        self.assertEqual(state["instance_id"], 771122)
        self.assertEqual(state["selected_offer"]["offer_id"], 912345)
        self.assertEqual(state["provenance"]["source_sha"], "a" * 40)
        self.assertFalse(result["cost_control"]["runtime_limit_is_automatically_enforced"])
        self.assertIn("manually", result["billing_note"])
        self.assertEqual(stat.S_IMODE(self.state_file.stat().st_mode), 0o600)
        lock_file = vast_manage.DEFAULT_LOCK_PATH
        self.assertEqual(stat.S_IMODE(lock_file.stat().st_mode), 0o600)

    def test_create_requires_explicit_acknowledgement_of_manual_runtime(self) -> None:
        cli = FakeVastCli()
        with self.assertRaisesRegex(vast_manage.PlanError, "acknowledge-manual-runtime"):
            vast_manage.run_create(
                self.config, 912345, state_file=self.state_file, runner=cli
            )
        self.assertEqual(cli.calls, [])

    def test_create_rejects_alternate_state_path_to_prevent_duplicate_rentals(self) -> None:
        cli = FakeVastCli()
        alternate = self.state_file.with_name("alternate-state.json")
        with self.assertRaisesRegex(vast_manage.PlanError, "account-wide default state file"):
            self.create(self.config, 912345, state_file=alternate, runner=cli)
        self.assertEqual(cli.calls, [])
        self.assertFalse(alternate.parent.exists())

    def test_create_requires_exact_operator_ssh_key_registered(self) -> None:
        cli = FakeVastCli(ssh_keys=[])
        with self.assertRaisesRegex(vast_manage.PlanError, "operator SSH key is not registered"):
            self.create(self.config, 912345, state_file=self.state_file, runner=cli)
        self.assertFalse(any(call[1:3] == ["search", "offers"] for call in cli.calls))
        self.assertFalse(any(call[1:3] == ["create", "instance"] for call in cli.calls))

    def test_repeated_create_reconciles_existing_resource_without_duplicate(self) -> None:
        cli = FakeVastCli()
        first = self.create(self.config, 912345, state_file=self.state_file, runner=cli)
        cli.inventories.append([valid_instance()])
        second = self.create(self.config, 912345, state_file=self.state_file, runner=cli)
        self.assertEqual(first["instance_id"], second["instance_id"])
        self.assertEqual(second["action"], "reconciled")
        self.assertEqual(sum(call[1:3] == ["create", "instance"] for call in cli.calls), 1)

    def test_pending_create_rejects_config_identity_drift(self) -> None:
        state = vast_manage._state_for_create(
            self.config, valid_offer(), status="create_uncertain"
        )
        vast_manage._write_state(self.state_file, state)
        changed_value = valid_config()
        changed_value["template"]["hash"] = "different-template-hash"  # type: ignore[index]
        changed_config = vast_manage.validate_config(changed_value)
        cli = FakeVastCli(inventories=[[valid_instance(template_hash_id="different-template-hash")]])
        with self.assertRaisesRegex(vast_manage.PlanError, "differ from the persisted lifecycle identity"):
            self.create(changed_config, 912345, state_file=self.state_file, runner=cli)
        self.assertFalse(any(call[1:3] == ["create", "instance"] for call in cli.calls))

    def test_unresolved_state_rejects_changed_label(self) -> None:
        state = vast_manage._state_for_create(
            self.config, valid_offer(), status="create_uncertain"
        )
        vast_manage._write_state(self.state_file, state)
        changed_value = valid_config()
        changed_value["label"] = "abacus-gpu-next"
        changed_config = vast_manage.validate_config(changed_value)
        cli = FakeVastCli()

        with self.assertRaisesRegex(vast_manage.PlanError, "different configured label"):
            self.create(changed_config, 912345, state_file=self.state_file, runner=cli)
        self.assertFalse(any(call[1:3] == ["create", "instance"] for call in cli.calls))

    def test_confirmed_destroy_allows_create_with_new_label(self) -> None:
        destroyed_instance = valid_instance(actual_status="destroyed")
        state = vast_manage._state_for_create(
            self.config,
            valid_offer(),
            status="destroyed",
            instance=destroyed_instance,
        )
        vast_manage._write_state(self.state_file, state)

        changed_value = valid_config()
        changed_value["label"] = "abacus-gpu-next"
        changed_config = vast_manage.validate_config(changed_value)
        cli = FakeVastCli(
            create_output={"success": True, "new_contract": 771123},
        )

        def runner(command: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
            result = cli(command, **kwargs)
            if command[1:3] == ["create", "instance"]:
                cli.last_inventory = [
                    valid_instance(771123, label="abacus-gpu-next", actual_status="running")
                ]
            return result

        result = self.create(
            changed_config,
            912345,
            state_file=self.state_file,
            runner=runner,
        )

        self.assertTrue(result["created"])
        self.assertEqual(result["instance_id"], 771123)
        self.assertEqual(json.loads(self.state_file.read_text())["label"], "abacus-gpu-next")

    def test_destroyed_state_blocks_new_label_while_old_label_is_live(self) -> None:
        state = vast_manage._state_for_create(
            self.config,
            valid_offer(),
            status="destroyed",
            instance=valid_instance(actual_status="destroyed"),
        )
        vast_manage._write_state(self.state_file, state)
        changed_value = valid_config()
        changed_value["label"] = "abacus-gpu-next"
        changed_config = vast_manage.validate_config(changed_value)
        cli = FakeVastCli(inventories=[[valid_instance(actual_status="running")]])

        with self.assertRaisesRegex(vast_manage.PlanError, "previously destroyed label still has live resources"):
            self.create(changed_config, 912345, state_file=self.state_file, runner=cli)
        self.assertFalse(any(call[1:3] == ["create", "instance"] for call in cli.calls))

    def test_repeated_create_preserves_stopped_status_for_explicit_restart(self) -> None:
        cli = FakeVastCli()
        self.create(self.config, 912345, state_file=self.state_file, runner=cli)
        cli.inventories.append([valid_instance(actual_status="stopped")])
        result = self.create(self.config, 912345, state_file=self.state_file, runner=cli)
        self.assertEqual(result["action"], "already_stopped")
        self.assertEqual(result["actual_status"], "stopped")
        self.assertEqual(json.loads(self.state_file.read_text())["status"], "stopped")
        self.assertEqual(sum(call[1:3] == ["create", "instance"] for call in cli.calls), 1)

    def test_preexisting_matching_resource_is_adopted_without_offer_search(self) -> None:
        cli = FakeVastCli(inventories=[[valid_instance()]])
        result = self.create(self.config, 912345, state_file=self.state_file, runner=cli)
        self.assertEqual(result["action"], "reconciled")
        self.assertFalse(any(call[1:3] == ["search", "offers"] for call in cli.calls))
        self.assertFalse(any(call[1:3] == ["create", "instance"] for call in cli.calls))
        state = json.loads(self.state_file.read_text(encoding="utf-8"))
        self.assertIsNone(state["selected_offer"])
        self.assertEqual(state["provenance"]["status"], "unknown_for_preexisting_resource")

    def test_create_timeout_adopts_inventory_match_without_retry(self) -> None:
        instance = valid_instance()
        cli = FakeVastCli(inventories=[[], [instance]], create_failures=1)
        result = self.create(self.config, 912345, state_file=self.state_file, runner=cli)
        self.assertEqual(result["action"], "reconciled_after_uncertain_create")
        self.assertEqual(result["instance_id"], 771122)
        self.assertEqual(sum(call[1:3] == ["create", "instance"] for call in cli.calls), 1)
        state = json.loads(self.state_file.read_text(encoding="utf-8"))
        self.assertEqual(state["status"], "ready")

    def test_ambiguous_timeout_keeps_all_candidate_identities(self) -> None:
        cli = FakeVastCli(
            inventories=[[], [valid_instance(771122), valid_instance(772233)]],
            create_failures=1,
        )
        with self.assertRaisesRegex(vast_manage.PlanError, "771122, 772233"):
            self.create(self.config, 912345, state_file=self.state_file, runner=cli)
        state = json.loads(self.state_file.read_text(encoding="utf-8"))
        self.assertEqual(state["status"], "create_uncertain")
        self.assertEqual(state["candidate_instance_ids"], [771122, 772233])
        self.assertEqual(sum(call[1:3] == ["create", "instance"] for call in cli.calls), 1)

    def test_uncertain_create_requires_separate_reviewed_reconcile_before_retry(self) -> None:
        cli = FakeVastCli(inventories=[[], []], create_failures=1)
        with self.assertRaisesRegex(vast_manage.PlanError, "no matching label"):
            self.create(self.config, 912345, state_file=self.state_file, runner=cli)
        state = json.loads(self.state_file.read_text(encoding="utf-8"))
        self.assertEqual(state["status"], "create_uncertain")
        self.assertEqual(state["candidate_instance_ids"], [])

        with self.assertRaisesRegex(vast_manage.PlanError, "remains blocked"):
            self.create(self.config, 912345, state_file=self.state_file, runner=cli)
        self.assertEqual(sum(call[1:3] == ["create", "instance"] for call in cli.calls), 1)

        with self.assertRaisesRegex(vast_manage.PlanError, "Review the account UI"):
            vast_manage.run_reconcile(self.config, state_file=self.state_file, runner=cli)
        state = json.loads(self.state_file.read_text(encoding="utf-8"))
        self.assertEqual(state["status"], "create_uncertain")
        self.assertEqual(state["reconciliation"]["label_match_count"], 0)

        reviewed = vast_manage.run_reconcile(
            self.config,
            confirm_no_instance_and_no_pending_create_after_review="abacus-gpu",
            state_file=self.state_file,
            runner=cli,
        )
        self.assertEqual(reviewed["resolution"], "operator_confirmed_no_matching_instance")
        state = json.loads(self.state_file.read_text(encoding="utf-8"))
        self.assertEqual(state["status"], "resolved_absent")
        self.assertTrue(
            state["reconciliation"]["operator_confirmed_absent_after_authoritative_review"]
        )

        created = self.create(self.config, 912345, state_file=self.state_file, runner=cli)
        self.assertTrue(created["created"])
        final_state = json.loads(self.state_file.read_text(encoding="utf-8"))
        self.assertEqual(final_state["status"], "ready")
        self.assertTrue(final_state["prior_resolution"]["operator_confirmed_absent_after_authoritative_review"])
        self.assertEqual(sum(call[1:3] == ["create", "instance"] for call in cli.calls), 2)

    def test_readiness_timeout_retains_instance_id_for_recovery(self) -> None:
        cli = FakeVastCli(detail_statuses={771122: ["loading", "loading"]})
        now = [0.0]

        def monotonic() -> float:
            return now[0]

        def sleeper(seconds: float) -> None:
            now[0] += seconds

        with self.assertRaisesRegex(vast_manage.PlanError, "bounded timeout"):
            self.create(
                self.config,
                912345,
                state_file=self.state_file,
                runner=cli,
                readiness_timeout_seconds=1,
                poll_interval_seconds=1,
                monotonic=monotonic,
                sleeper=sleeper,
            )
        state = json.loads(self.state_file.read_text(encoding="utf-8"))
        self.assertEqual(state["status"], "readiness_timeout")
        self.assertEqual(state["instance_id"], 771122)

    def test_stop_uses_recorded_identity_and_reports_storage_billing(self) -> None:
        state = vast_manage._state_for_create(self.config, valid_offer(), status="ready")
        state["instance_id"] = 771122
        vast_manage._write_state(self.state_file, state)
        cli = FakeVastCli()
        result = vast_manage.run_stop(self.config, state_file=self.state_file, runner=cli)
        self.assertEqual(result["action"], "stop")
        self.assertEqual(result["actual_status"], "stopped")
        self.assertIn("storage charges continue", result["billing_note"])
        stop_call = next(call for call in cli.calls if call[1:3] == ["stop", "instance"])
        self.assertEqual(stop_call[3], "771122")
        self.assertEqual(stop_call[-1], "--raw")

    def test_stop_verification_failure_is_reported_as_uncertain(self) -> None:
        state = vast_manage._state_for_create(self.config, valid_offer(), status="ready")
        state["instance_id"] = 771122
        vast_manage._write_state(self.state_file, state)
        cli = FakeVastCli(stop_verification_fails=True)
        with self.assertRaisesRegex(vast_manage.PlanError, "could not be confirmed"):
            vast_manage.run_stop(self.config, state_file=self.state_file, runner=cli)
        self.assertEqual(json.loads(self.state_file.read_text())["status"], "stop_uncertain")

    def test_status_reports_only_recorded_instance_fields(self) -> None:
        state = vast_manage._state_for_create(self.config, valid_offer(), status="stopped")
        state["instance_id"] = 771122
        vast_manage._write_state(self.state_file, state)
        cli = FakeVastCli()
        cli.last_inventory = [valid_instance(actual_status="stopped", hostname="private-host")]

        result = vast_manage.run_status(self.config, state_file=self.state_file, runner=cli)

        self.assertEqual(result["actual_status"], "stopped")
        self.assertEqual(result["listed_hourly_usd"], 1.25)
        self.assertNotIn("hostname", result)
        self.assertFalse(any(call[1:3] == ["start", "instance"] for call in cli.calls))

    def test_underallocated_recorded_instance_can_be_stopped_or_destroyed(self) -> None:
        state = vast_manage._state_for_create(self.config, valid_offer(), status="ready")
        state["instance_id"] = 771122
        vast_manage._write_state(self.state_file, state)
        undersized = valid_instance(cpu_ram=63999, actual_status="running")
        cli = FakeVastCli(inventories=[[]])
        cli.last_inventory = [undersized]

        status = vast_manage.run_status(self.config, state_file=self.state_file, runner=cli)
        self.assertFalse(status["requirements_match"])
        with self.assertRaisesRegex(vast_manage.PlanError, "does not meet the configured resource requirements"):
            vast_manage.run_start(
                self.config,
                acknowledge_manual_runtime=True,
                confirm_remaining_budget_reviewed=True,
                state_file=self.state_file,
                runner=cli,
            )
        stopped = vast_manage.run_stop(self.config, state_file=self.state_file, runner=cli)
        self.assertEqual(stopped["actual_status"], "stopped")
        self.assertTrue(any(call[1:3] == ["stop", "instance"] for call in cli.calls))

        state["status"] = "stopped"
        vast_manage._write_state(self.state_file, state)
        cli.last_inventory = [valid_instance(cpu_ram=64000, actual_status="stopped")]
        destroyed = vast_manage.run_destroy(
            self.config,
            771122,
            acknowledge_data_loss=True,
            output_dir=self.verified_output_dir,
            state_file=self.state_file,
            runner=cli,
        )
        self.assertTrue(destroyed["destroyed"])
        self.assertTrue(any(call[1:3] == ["destroy", "instance"] for call in cli.calls))

    def test_missing_allocation_evidence_does_not_count_as_requirements_match(self) -> None:
        state = vast_manage._state_for_create(self.config, valid_offer(), status="stopped")
        state["instance_id"] = 771122
        vast_manage._write_state(self.state_file, state)
        identity_only = {
            "id": 771122,
            "label": "abacus-gpu",
            "template_hash_id": "template-hash-123",
            "actual_status": "stopped",
            "dph_total": 1.25,
        }
        cli = FakeVastCli()
        cli.last_inventory = [identity_only]

        status = vast_manage.run_status(self.config, state_file=self.state_file, runner=cli)
        self.assertFalse(status["requirements_match"])
        with self.assertRaisesRegex(vast_manage.PlanError, "does not meet the configured resource requirements"):
            vast_manage.run_start(
                self.config,
                acknowledge_manual_runtime=True,
                confirm_remaining_budget_reviewed=True,
                state_file=self.state_file,
                runner=cli,
            )
        self.assertFalse(any(call[1:3] == ["start", "instance"] for call in cli.calls))

    def test_start_waits_through_stopped_and_loading_statuses(self) -> None:
        state = vast_manage._state_for_create(self.config, valid_offer(), status="stopped")
        state["instance_id"] = 771122
        state["created_at"] = vast_manage._utc_now().isoformat()  # a known, tiny prior spend
        vast_manage._write_state(self.state_file, state)
        cli = FakeVastCli(start_detail_statuses=["stopped", "loading", "running"])
        cli.last_inventory = [valid_instance(actual_status="stopped")]
        now = [0]

        def monotonic() -> int:
            return now[0]

        def sleeper(seconds: float) -> None:
            now[0] += int(seconds)

        result = vast_manage.run_start(
            self.config,
            acknowledge_manual_runtime=True,
            confirm_remaining_budget_reviewed=True,
            state_file=self.state_file,
            runner=cli,
            monotonic=monotonic,
            sleeper=sleeper,
        )

        self.assertEqual(result["actual_status"], "running")
        self.assertEqual(now[0], 20)
        self.assertEqual(json.loads(self.state_file.read_text())["status"], "ready")

    def test_start_rejects_config_identity_drift_but_stop_remains_available(self) -> None:
        state = vast_manage._state_for_create(self.config, valid_offer(), status="stopped")
        state["instance_id"] = 771122
        vast_manage._write_state(self.state_file, state)
        changed_value = valid_config()
        changed_value["requirements"]["cpu_ram_mb"] = 131072  # type: ignore[index]
        changed_config = vast_manage.validate_config(changed_value)
        cli = FakeVastCli()
        cli.last_inventory = [valid_instance(actual_status="running")]

        with self.assertRaisesRegex(vast_manage.PlanError, "differ from the persisted lifecycle identity"):
            vast_manage.run_start(
                changed_config,
                acknowledge_manual_runtime=True,
                confirm_remaining_budget_reviewed=True,
                state_file=self.state_file,
                runner=cli,
            )
        self.assertFalse(any(call[1:3] == ["start", "instance"] for call in cli.calls))

        stopped = vast_manage.run_stop(changed_config, state_file=self.state_file, runner=cli)
        self.assertEqual(stopped["actual_status"], "stopped")
        self.assertTrue(any(call[1:3] == ["stop", "instance"] for call in cli.calls))

    def test_start_requires_manual_runtime_acknowledgement(self) -> None:
        cli = FakeVastCli()
        with self.assertRaisesRegex(vast_manage.PlanError, "acknowledge-manual-runtime"):
            vast_manage.run_start(self.config, state_file=self.state_file, runner=cli)
        with self.assertRaisesRegex(vast_manage.PlanError, "confirm-remaining-budget-reviewed"):
            vast_manage.run_start(
                self.config,
                acknowledge_manual_runtime=True,
                state_file=self.state_file,
                runner=cli,
            )
        self.assertEqual(cli.calls, [])

    def test_start_checks_live_cost_then_starts_exact_stopped_instance(self) -> None:
        state = vast_manage._state_for_create(self.config, valid_offer(), status="stopped")
        state["instance_id"] = 771122
        state["created_at"] = vast_manage._utc_now().isoformat()  # a known, tiny prior spend
        state["last_actual_status"] = "stopped"
        vast_manage._write_state(self.state_file, state)
        cli = FakeVastCli()
        cli.last_inventory = [valid_instance(actual_status="stopped")]

        result = vast_manage.run_start(
            self.config,
            acknowledge_manual_runtime=True,
            confirm_remaining_budget_reviewed=True,
            state_file=self.state_file,
            runner=cli,
        )

        self.assertEqual(result["action"], "start")
        self.assertEqual(result["actual_status"], "running")
        start_call = next(call for call in cli.calls if call[1:3] == ["start", "instance"])
        self.assertEqual(start_call[3], "771122")
        self.assertEqual(start_call[-1], "--raw")
        self.assertEqual(json.loads(self.state_file.read_text())["status"], "ready")

    def test_start_refuses_when_live_rate_or_active_total_exceeds_configured_cap(self) -> None:
        config_value = valid_config()
        config_value["rental"]["max_total_usd"] = 10.0  # type: ignore[index]
        config = vast_manage.validate_config(config_value)
        state = vast_manage._state_for_create(config, valid_offer(), status="stopped")
        state["instance_id"] = 771122
        vast_manage._write_state(self.state_file, state)
        cli = FakeVastCli()
        cli.last_inventory = [valid_instance(actual_status="stopped")]

        with self.assertRaisesRegex(vast_manage.PlanError, "active-runtime estimate"):
            vast_manage.run_start(
                config,
                acknowledge_manual_runtime=True,
                confirm_remaining_budget_reviewed=True,
                state_file=self.state_file,
                runner=cli,
            )
        self.assertFalse(any(call[1:3] == ["start", "instance"] for call in cli.calls))

        cli.last_inventory = [valid_instance(actual_status="stopped", dph_total=2.5)]
        with self.assertRaisesRegex(vast_manage.PlanError, "hourly price exceeds"):
            vast_manage.run_start(
                self.config,
                acknowledge_manual_runtime=True,
                confirm_remaining_budget_reviewed=True,
                state_file=self.state_file,
                runner=cli,
            )
        self.assertFalse(any(call[1:3] == ["start", "instance"] for call in cli.calls))

    def test_uncertain_start_requires_reconcile_before_retry(self) -> None:
        instance = valid_instance(actual_status="stopped")
        state = vast_manage._state_for_create(self.config, valid_offer(), status="stopped")
        state["instance_id"] = 771122
        state["created_at"] = vast_manage._utc_now().isoformat()  # a known, tiny prior spend
        vast_manage._write_state(self.state_file, state)
        cli = FakeVastCli(inventories=[[instance]], start_failures=1)
        cli.last_inventory = [instance]

        with self.assertRaisesRegex(vast_manage.PlanError, "run reconcile before retrying"):
            vast_manage.run_start(
                self.config,
                acknowledge_manual_runtime=True,
                confirm_remaining_budget_reviewed=True,
                state_file=self.state_file,
                runner=cli,
            )
        self.assertEqual(json.loads(self.state_file.read_text())["status"], "start_uncertain")
        with self.assertRaisesRegex(vast_manage.PlanError, "before create"):
            self.create(self.config, 912345, state_file=self.state_file, runner=cli)
        self.assertEqual(json.loads(self.state_file.read_text())["status"], "start_uncertain")
        cli.last_inventory = [valid_instance(actual_status="running")]
        with self.assertRaisesRegex(vast_manage.PlanError, "run the separate reconcile command"):
            vast_manage.run_start(
                self.config,
                acknowledge_manual_runtime=True,
                confirm_remaining_budget_reviewed=True,
                state_file=self.state_file,
                runner=cli,
            )
        self.assertEqual(json.loads(self.state_file.read_text())["status"], "start_uncertain")
        self.assertEqual(sum(call[1:3] == ["start", "instance"] for call in cli.calls), 1)

        cli.inventories = [[instance]]
        result = vast_manage.run_reconcile(self.config, state_file=self.state_file, runner=cli)
        self.assertEqual(result["actual_status"], "stopped")
        cli.last_inventory = [instance]
        restarted = vast_manage.run_start(
            self.config,
            acknowledge_manual_runtime=True,
            confirm_remaining_budget_reviewed=True,
            state_file=self.state_file,
            runner=cli,
        )
        self.assertEqual(restarted["actual_status"], "running")
        self.assertEqual(sum(call[1:3] == ["start", "instance"] for call in cli.calls), 2)

    def test_other_lifecycle_actions_cannot_clear_uncertain_destroy(self) -> None:
        state = vast_manage._state_for_create(self.config, valid_offer(), status="destroy_uncertain")
        state["instance_id"] = 771122
        vast_manage._write_state(self.state_file, state)
        cli = FakeVastCli()
        cli.last_inventory = [valid_instance(actual_status="running")]

        with self.assertRaisesRegex(vast_manage.PlanError, "lifecycle outcome is unresolved"):
            vast_manage.run_start(
                self.config,
                acknowledge_manual_runtime=True,
                confirm_remaining_budget_reviewed=True,
                state_file=self.state_file,
                runner=cli,
            )
        with self.assertRaisesRegex(vast_manage.PlanError, "lifecycle outcome is unresolved"):
            vast_manage.run_stop(self.config, state_file=self.state_file, runner=cli)
        self.assertEqual(json.loads(self.state_file.read_text())["status"], "destroy_uncertain")
        self.assertFalse(any(call[1:3] == ["start", "instance"] for call in cli.calls))
        self.assertFalse(any(call[1:3] == ["stop", "instance"] for call in cli.calls))

        pending_start = vast_manage._state_for_create(
            self.config, valid_offer(), status="start_uncertain"
        )
        pending_start["instance_id"] = 771122
        vast_manage._write_state(self.state_file, pending_start)
        cli.last_inventory = [valid_instance(actual_status="stopped")]
        with self.assertRaisesRegex(vast_manage.PlanError, "lifecycle outcome is unresolved"):
            vast_manage.run_stop(self.config, state_file=self.state_file, runner=cli)
        self.assertEqual(json.loads(self.state_file.read_text())["status"], "start_uncertain")
        self.assertFalse(any(call[1:3] == ["stop", "instance"] for call in cli.calls))

    def test_reconcile_resolves_destroyed_instance_without_allowing_repeat_destroy(self) -> None:
        state = vast_manage._state_for_create(self.config, valid_offer(), status="destroy_uncertain")
        state["instance_id"] = 771122
        vast_manage._write_state(self.state_file, state)
        cli = FakeVastCli(inventories=[[valid_instance(actual_status="destroyed")]])

        result = vast_manage.run_reconcile(self.config, state_file=self.state_file, runner=cli)

        self.assertEqual(result["resolution"], "recorded_instance_destroyed")
        self.assertEqual(json.loads(self.state_file.read_text())["status"], "destroyed")
        with self.assertRaisesRegex(vast_manage.PlanError, "records that the instance was destroyed"):
            vast_manage.run_destroy(
                self.config,
                771122,
                acknowledge_data_loss=True,
                state_file=self.state_file,
                runner=cli,
            )
        self.assertFalse(any(call[1:3] == ["destroy", "instance"] for call in cli.calls))

    def test_destroy_requires_acknowledgement_exact_identity_and_confirms_absence(self) -> None:
        state = vast_manage._state_for_create(self.config, valid_offer(), status="ready")
        state["instance_id"] = 771122
        vast_manage._write_state(self.state_file, state)
        cli = FakeVastCli(inventories=[[]])
        with self.assertRaisesRegex(vast_manage.PlanError, "acknowledgement"):
            vast_manage.run_destroy(
                self.config, 771122, acknowledge_data_loss=False,
                state_file=self.state_file, runner=cli,
            )
        with self.assertRaisesRegex(vast_manage.PlanError, "exactly match"):
            vast_manage.run_destroy(
                self.config, 771123, acknowledge_data_loss=True,
                state_file=self.state_file, runner=cli,
            )
        self.assertFalse(any(call[1:3] == ["destroy", "instance"] for call in cli.calls))

        result = vast_manage.run_destroy(
            self.config, 771122, acknowledge_data_loss=True,
            output_dir=self.verified_output_dir,
            state_file=self.state_file, runner=cli,
        )
        self.assertTrue(result["destroyed"])
        destroy_call = next(call for call in cli.calls if call[1:3] == ["destroy", "instance"])
        self.assertEqual(destroy_call[3:5], ["771122", "-y"])
        self.assertEqual(destroy_call[-1], "--raw")
        self.assertEqual(json.loads(self.state_file.read_text())["status"], "destroyed")

    def test_uncertain_destroy_stays_blocked_until_separate_reviewed_reconcile(self) -> None:
        state = vast_manage._state_for_create(self.config, valid_offer(), status="ready")
        state["instance_id"] = 771122
        vast_manage._write_state(self.state_file, state)
        cli = FakeVastCli(inventories=[[]], destroy_failures=1)
        with self.assertRaisesRegex(vast_manage.PlanError, "state remains blocked"):
            vast_manage.run_destroy(
                self.config, 771122, acknowledge_data_loss=True,
                output_dir=self.verified_output_dir,
                state_file=self.state_file, runner=cli,
            )
        state = json.loads(self.state_file.read_text(encoding="utf-8"))
        self.assertEqual(state["status"], "destroy_uncertain")
        self.assertEqual(state["instance_id"], 771122)
        self.assertFalse(any(call[1:3] == ["create", "instance"] for call in cli.calls))

        with self.assertRaisesRegex(vast_manage.PlanError, "confirm-instance-absent-after-review"):
            vast_manage.run_reconcile(self.config, state_file=self.state_file, runner=cli)
        result = vast_manage.run_reconcile(
            self.config,
            confirm_instance_absent_after_review=771122,
            state_file=self.state_file,
            runner=cli,
        )
        self.assertEqual(result["resolution"], "operator_confirmed_recorded_instance_absent")
        state = json.loads(self.state_file.read_text(encoding="utf-8"))
        self.assertEqual(state["status"], "resolved_absent")
        self.assertEqual(state["resolved_previous_instance_id"], 771122)

    def test_uncertain_destroy_cannot_repeat_until_reconciled(self) -> None:
        instance = valid_instance()
        state = vast_manage._state_for_create(self.config, valid_offer(), status="ready")
        state["instance_id"] = 771122
        vast_manage._write_state(self.state_file, state)
        cli = FakeVastCli(
            inventories=[[instance], [instance], []],
            destroy_failures=1,
        )
        with self.assertRaisesRegex(vast_manage.PlanError, "destroy result is uncertain"):
            vast_manage.run_destroy(
                self.config, 771122, acknowledge_data_loss=True,
                output_dir=self.verified_output_dir,
                state_file=self.state_file, runner=cli,
            )
        with self.assertRaisesRegex(vast_manage.PlanError, "separate reconcile command"):
            vast_manage.run_destroy(
                self.config, 771122, acknowledge_data_loss=True,
                output_dir=self.verified_output_dir,
                state_file=self.state_file, runner=cli,
            )
        self.assertEqual(sum(call[1:3] == ["destroy", "instance"] for call in cli.calls), 1)

        reconciliation = vast_manage.run_reconcile(
            self.config, state_file=self.state_file, runner=cli
        )
        self.assertEqual(reconciliation["resolution"], "recorded_instance_present")
        result = vast_manage.run_destroy(
            self.config, 771122, acknowledge_data_loss=True,
            output_dir=self.verified_output_dir,
            state_file=self.state_file, runner=cli,
        )
        self.assertTrue(result["destroyed"])
        self.assertEqual(sum(call[1:3] == ["destroy", "instance"] for call in cli.calls), 2)

    def test_state_lock_rejects_concurrent_lifecycle_operation(self) -> None:
        first_path = vast_manage._validated_state_path(self.state_file)
        second_path = Path(self.temporary_directory.name) / "other" / "state.json"
        with vast_manage._state_lock(first_path):
            with self.assertRaisesRegex(vast_manage.PlanError, "another lifecycle operation"):
                with vast_manage._state_lock(second_path):
                    self.fail("second lifecycle lock must not be acquired")

    def test_state_paths_reject_shared_writable_parent_and_permissive_file(self) -> None:
        shared = Path(self.temporary_directory.name) / "shared"
        shared.mkdir()
        shared.chmod(0o777)
        with self.assertRaisesRegex(vast_manage.PlanError, "group/world-writable"):
            vast_manage._validated_state_path(shared / "state.json")

        private = Path(self.temporary_directory.name) / "private-existing"
        private.mkdir(mode=0o700)
        state_path = private / "state.json"
        state_path.write_text("{}", encoding="utf-8")
        state_path.chmod(0o644)
        with self.assertRaisesRegex(vast_manage.PlanError, "mode 0600"):
            vast_manage._validated_state_path(state_path)

    def test_default_state_works_when_dot_local_is_world_writable(self) -> None:
        # Teammates' ~/.local is not guaranteed private (here it was 0777), so the
        # default state must live in a directory the tool creates itself under $HOME.
        home = Path(self.temporary_directory.name) / "home"
        home.mkdir(mode=0o750)
        (home / ".local" / "state").mkdir(parents=True)
        (home / ".local").chmod(0o777)
        for default in (REAL_DEFAULT_STATE, REAL_DEFAULT_LOCK_PATH):
            relocated = home / default.relative_to(Path.home())
            vast_manage._validated_state_path(relocated)
            self.assertEqual(stat.S_IMODE(relocated.parent.stat().st_mode), 0o700)

    def test_state_file_inside_git_worktree_is_rejected(self) -> None:
        with self.assertRaisesRegex(vast_manage.PlanError, "outside every Git worktree"):
            vast_manage._validated_state_path(ROOT / "private-state.json")

    # --- post-create cost visibility and failure messaging ---

    T0 = datetime(2026, 1, 1, 12, 0, 0, tzinfo=timezone.utc)

    def ready_state(self, **extra: object) -> dict[str, object]:
        state = vast_manage._state_for_create(self.config, valid_offer(), status="ready")
        state["instance_id"] = 771122
        state.update(extra)
        vast_manage._write_state(self.state_file, state)
        return state

    def test_create_records_created_at_and_runtime_deadline(self) -> None:
        self.create(
            self.config, 912345, state_file=self.state_file, runner=FakeVastCli(),
            clock=lambda: self.T0,
        )
        state = json.loads(self.state_file.read_text(encoding="utf-8"))
        self.assertEqual(state["created_at"], self.T0.isoformat())
        self.assertEqual(state["runtime_deadline"], (self.T0 + timedelta(hours=12)).isoformat())

    def test_status_reports_elapsed_spend_and_no_warning_within_limits(self) -> None:
        self.ready_state(created_at=self.T0.isoformat(),
                         runtime_deadline=(self.T0 + timedelta(hours=12)).isoformat())
        result = vast_manage.run_status(
            self.config, state_file=self.state_file, runner=FakeVastCli(),
            clock=lambda: self.T0 + timedelta(hours=6),
        )
        cost = result["cost_visibility"]
        self.assertEqual(cost["elapsed_hours"], 6.0)
        self.assertEqual(cost["estimated_spend_usd"], 7.5)
        self.assertIsNone(cost["warning"])

    def test_status_warns_after_deadline_and_after_total_estimate(self) -> None:
        self.ready_state(created_at=self.T0.isoformat(),
                         runtime_deadline=(self.T0 + timedelta(hours=12)).isoformat())
        late = vast_manage.run_status(
            self.config, state_file=self.state_file, runner=FakeVastCli(),
            clock=lambda: self.T0 + timedelta(hours=13),
        )
        self.assertIn("runtime deadline", late["cost_visibility"]["warning"])
        over = vast_manage.run_status(
            self.config, state_file=self.state_file, runner=FakeVastCli(),
            clock=lambda: self.T0 + timedelta(hours=41),
        )
        self.assertIn("max_total_usd", over["cost_visibility"]["warning"])

    def test_a_stopped_box_past_its_deadline_is_not_told_to_stop(self) -> None:
        self.ready_state(status="stopped", created_at=self.T0.isoformat(),
                         runtime_deadline=(self.T0 + timedelta(hours=12)).isoformat())
        late = vast_manage.run_status(
            self.config, state_file=self.state_file, runner=FakeVastCli(),
            clock=lambda: self.T0 + timedelta(hours=13),
        )
        self.assertIsNone(late["cost_visibility"]["warning"])
        over = vast_manage.run_status(
            self.config, state_file=self.state_file, runner=FakeVastCli(),
            clock=lambda: self.T0 + timedelta(hours=41),
        )
        self.assertIn("max_total_usd", over["cost_visibility"]["warning"])
        self.assertNotIn("stop the instance", over["cost_visibility"]["warning"])

    def test_status_loads_old_state_without_timestamps(self) -> None:
        self.ready_state()
        result = vast_manage.run_status(
            self.config, state_file=self.state_file, runner=FakeVastCli(),
            clock=lambda: self.T0,
        )
        self.assertIsNone(result["cost_visibility"]["elapsed_hours"])
        self.assertIsNone(result["cost_visibility"]["estimated_spend_usd"])

    def test_start_sets_fresh_deadline_and_reports_cost(self) -> None:
        state = vast_manage._state_for_create(self.config, valid_offer(), status="stopped")
        state["instance_id"] = 771122
        state["created_at"] = self.T0.isoformat()
        vast_manage._write_state(self.state_file, state)
        cli = FakeVastCli()
        cli.last_inventory = [valid_instance(actual_status="stopped")]
        now = self.T0 + timedelta(hours=2)
        result = vast_manage.run_start(
            self.config, acknowledge_manual_runtime=True,
            confirm_remaining_budget_reviewed=True,
            state_file=self.state_file, runner=cli, clock=lambda: now,
        )
        saved = json.loads(self.state_file.read_text(encoding="utf-8"))
        self.assertEqual(saved["runtime_deadline"], (now + timedelta(hours=12)).isoformat())
        self.assertEqual(result["cost_visibility"]["elapsed_hours"], 2.0)

    def _stopped_since(self, created_at: object) -> None:
        state = vast_manage._state_for_create(self.config, valid_offer(), status="stopped")
        state["instance_id"] = 771122
        if created_at is not None:
            state["created_at"] = created_at.isoformat()  # type: ignore[attr-defined]
        vast_manage._write_state(self.state_file, state)

    def _start(self, hours_after_create: float, cli: FakeVastCli) -> dict[str, object]:
        return vast_manage.run_start(
            self.config, acknowledge_manual_runtime=True, confirm_remaining_budget_reviewed=True,
            state_file=self.state_file, runner=cli,
            clock=lambda: self.T0 + timedelta(hours=hours_after_create),
        )

    def test_start_refuses_when_prior_spend_plus_this_start_would_break_the_total_cap(self) -> None:
        # $1.25/h, 12 h per start, $50 cap: 30 h of prior spend is $37.50, and 37.50 + 15 > 50.
        self._stopped_since(self.T0)
        cli = FakeVastCli()
        cli.last_inventory = [valid_instance(actual_status="stopped")]
        with self.assertRaisesRegex(vast_manage.PlanError, "cumulative"):
            self._start(30, cli)
        self.assertFalse(any(call[1:3] == ["start", "instance"] for call in cli.calls))
        self.assertEqual(json.loads(self.state_file.read_text())["status"], "stopped")

    def test_start_allows_a_restart_that_exactly_fits_the_remaining_budget(self) -> None:
        # 28 h prior = $35.00; 35.00 + 15.00 = 50.00, which is not over the cap.
        self._stopped_since(self.T0)
        cli = FakeVastCli()
        cli.last_inventory = [valid_instance(actual_status="stopped")]
        self.assertEqual(self._start(28, cli)["action"], "start")

    def test_start_refuses_when_prior_spend_is_unknown(self) -> None:
        self._stopped_since(None)
        cli = FakeVastCli()
        cli.last_inventory = [valid_instance(actual_status="stopped")]
        with self.assertRaisesRegex(vast_manage.PlanError, "prior spend is unknown"):
            self._start(1, cli)
        self.assertFalse(any(call[1:3] == ["start", "instance"] for call in cli.calls))

    def test_create_starts_the_running_clock(self) -> None:
        self.create(self.config, 912345, state_file=self.state_file, runner=FakeVastCli(), clock=lambda: self.T0)
        state = json.loads(self.state_file.read_text(encoding="utf-8"))
        self.assertEqual(state["running_since"], self.T0.isoformat())
        self.assertEqual(state["running_hours"], 0.0)

    def test_stop_banks_the_hours_the_box_ran(self) -> None:
        self.ready_state(created_at=self.T0.isoformat(), running_since=self.T0.isoformat(), running_hours=0.5)
        vast_manage.run_stop(
            self.config, state_file=self.state_file, runner=FakeVastCli(),
            clock=lambda: self.T0 + timedelta(hours=1),
        )
        state = json.loads(self.state_file.read_text(encoding="utf-8"))
        self.assertEqual(state["running_hours"], 1.5)
        self.assertIsNone(state["running_since"])

    def test_reconcile_to_stopped_banks_the_hours_the_box_ran(self) -> None:
        state = vast_manage._state_for_create(self.config, valid_offer(), status="stop_requested")
        state.update(instance_id=771122, created_at=self.T0.isoformat(),
                     running_since=self.T0.isoformat(), running_hours=0.0)
        vast_manage._write_state(self.state_file, state)
        cli = FakeVastCli(inventories=[[valid_instance(771122, actual_status="exited")]],
                          detail_statuses={771122: ["exited", "exited"]})
        vast_manage.run_reconcile(
            self.config, state_file=self.state_file, runner=cli,
            clock=lambda: self.T0 + timedelta(hours=2),
        )
        saved = json.loads(self.state_file.read_text(encoding="utf-8"))
        self.assertEqual(saved["running_hours"], 2.0)
        self.assertIsNone(saved["running_since"])

    def test_a_box_stopped_for_two_days_after_one_hour_can_still_start_to_fetch_outputs(self) -> None:
        # Stopped hours bill storage, not the GPU: 1 h x $1.25 + 47 h of disk is about $3, far below the
        # $50 cap. Charging the stopped hours at the GPU rate stranded the outputs on the disk.
        self._stopped_since(self.T0)
        state = json.loads(self.state_file.read_text(encoding="utf-8"))
        state.update(running_hours=1.0, running_since=None)
        vast_manage._write_state(self.state_file, state)
        cli = FakeVastCli()
        cli.last_inventory = [valid_instance(actual_status="stopped")]
        self.assertEqual(self._start(48, cli)["action"], "start")
        restarted = json.loads(self.state_file.read_text(encoding="utf-8"))
        self.assertEqual(restarted["running_since"], (self.T0 + timedelta(hours=48)).isoformat())

    def test_refusal_says_how_to_reach_the_outputs(self) -> None:
        self._stopped_since(self.T0)
        state = json.loads(self.state_file.read_text(encoding="utf-8"))
        state.update(running_hours=30.0, running_since=None)  # 30 h x $1.25 = $37.50 already run
        vast_manage._write_state(self.state_file, state)
        cli = FakeVastCli()
        cli.last_inventory = [valid_instance(actual_status="stopped")]
        with self.assertRaisesRegex(vast_manage.PlanError, "max_total_usd.*outputs"):
            self._start(31, cli)

    def test_start_accepts_the_exited_status_vast_reports_for_a_stopped_vm(self) -> None:
        # A stopped Vast VM reports actual_status "exited"; that left start refusing and
        # the stop recorded as stop_requested, which then blocked start as unresolved.
        state = vast_manage._state_for_create(self.config, valid_offer(), status="stop_requested")
        state["instance_id"] = 771122
        state["created_at"] = self.T0.isoformat()
        vast_manage._write_state(self.state_file, state)
        cli = FakeVastCli(inventories=[[valid_instance(771122, actual_status="exited")]],
                          detail_statuses={771122: ["exited", "exited"]})
        reconciled = vast_manage.run_reconcile(self.config, state_file=self.state_file, runner=cli)
        self.assertEqual(json.loads(self.state_file.read_text(encoding="utf-8"))["status"], "stopped", reconciled)
        result = vast_manage.run_start(
            self.config, acknowledge_manual_runtime=True,
            confirm_remaining_budget_reviewed=True,
            state_file=self.state_file, runner=cli, clock=lambda: self.T0,
        )
        self.assertIn(771122, cli.started_instances)
        self.assertEqual(result["instance_id"], 771122)

    def test_readiness_failures_say_instance_may_still_be_billing(self) -> None:
        cli = FakeVastCli(detail_statuses={771122: ["exited"]})
        with self.assertRaises(vast_manage.PlanError) as error:
            self.create(self.config, 912345, state_file=self.state_file, runner=cli)
        message = str(error.exception)
        self.assertIn("may still be billing", message)
        self.assertIn("manage.py stop", message)
        self.assertIn("manage.py destroy", message)

    def test_transient_show_instance_error_is_retried(self) -> None:
        cli = FakeVastCli()
        failures = [2]

        def runner(command: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
            if command[1:3] == ["show", "instance"] and failures[0]:
                failures[0] -= 1
                return subprocess.CompletedProcess(command, 1, "", "flaky")
            return cli(command, **kwargs)

        sleeps: list[float] = []
        result = self.create(
            self.config, 912345, state_file=self.state_file, runner=runner,
            sleeper=sleeps.append,
        )
        self.assertEqual(result["action"], "created")
        self.assertEqual(len(sleeps), 2)

    def test_persistent_show_instance_error_gives_up_after_three_with_billing_warning(self) -> None:
        cli = FakeVastCli()
        attempts = [0]

        def runner(command: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
            if command[1:3] == ["show", "instance"]:
                attempts[0] += 1
                return subprocess.CompletedProcess(command, 1, "", "down")
            return cli(command, **kwargs)

        with self.assertRaisesRegex(vast_manage.PlanError, "may still be billing"):
            self.create(
                self.config, 912345, state_file=self.state_file, runner=runner,
                sleeper=lambda seconds: None,
            )
        self.assertEqual(attempts[0], 3)
        self.assertEqual(json.loads(self.state_file.read_text())["instance_id"], 771122)

    def test_keyboard_interrupt_while_polling_saves_state_and_warns(self) -> None:
        cli = FakeVastCli()

        def runner(command: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
            if command[1:3] == ["show", "instance"]:
                raise KeyboardInterrupt
            return cli(command, **kwargs)

        stderr = io.StringIO()
        with redirect_stderr(stderr), self.assertRaises(KeyboardInterrupt):
            self.create(self.config, 912345, state_file=self.state_file, runner=runner)
        self.assertIn("771122", stderr.getvalue())
        self.assertIn("may still be billing", stderr.getvalue())
        self.assertEqual(json.loads(self.state_file.read_text())["instance_id"], 771122)

    def test_state_write_failure_after_create_names_instance_and_label(self) -> None:
        original = vast_manage._write_state

        def failing(path: Path, state: dict[str, object]) -> None:
            if state.get("instance_id") == 771122:
                raise vast_manage.PlanError("private lifecycle state could not be written atomically")
            original(path, state)

        vast_manage._write_state = failing
        self.addCleanup(setattr, vast_manage, "_write_state", original)
        with self.assertRaises(vast_manage.PlanError) as error:
            self.create(self.config, 912345, state_file=self.state_file, runner=FakeVastCli())
        self.assertIn("771122", str(error.exception))
        self.assertIn("abacus-gpu", str(error.exception))

    def test_interrupt_at_create_call_leaves_creating_state_on_disk(self) -> None:
        cli = FakeVastCli()

        def runner(command: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
            if command[1:3] == ["create", "instance"]:
                raise KeyboardInterrupt
            return cli(command, **kwargs)

        with self.assertRaises(KeyboardInterrupt):
            self.create(self.config, 912345, state_file=self.state_file, runner=runner)
        self.assertEqual(json.loads(self.state_file.read_text())["status"], "creating")


REAL_RUN = {name: getattr(vast_manage, f"run_{name}") for name in ("create", "start")}


class MainCommandLineTests(unittest.TestCase):
    """main() for every command: what it accepts, what it refuses, and what it hands to run_*."""

    def setUp(self) -> None:
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.config = Path(temporary.name) / "instance.json"
        self.config.write_text(json.dumps(valid_config()), encoding="utf-8")
        # Tests that let the real run_create / run_start answer must never reach the real ~/.abacus.
        for name, value in (("DEFAULT_STATE", self.config.parent / "state.json"),
                            ("DEFAULT_LOCK_PATH", self.config.parent / "account.lock")):
            patcher = mock.patch.object(vast_manage, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)
        env_patcher = mock.patch.dict(
            os.environ,
            {
                "HOME": str(self.config.parent / "home"),
                "VASTAI_BIN": str(self.config.parent / "nonexistent-vastai"),
                "ABACUS_VAST_OUTPUTS": str(self.config.parent / "vast-outputs"),
            },
            clear=False,
        )
        env_patcher.start()
        self.addCleanup(env_patcher.stop)
        for key in ("ABACUS_VAST_MAX_HOURLY_USD", "ABACUS_VAST_MAX_TOTAL_USD"):
            os.environ.pop(key, None)
        self.calls: dict[str, dict[str, object]] = {}
        for name in ("plan", "create", "status", "start", "stop", "destroy", "reconcile"):
            patcher = mock.patch.object(vast_manage, f"run_{name}", side_effect=self._record(name))
            patcher.start()
            self.addCleanup(patcher.stop)

    def _record(self, name: str):
        def run(*args: object, **kwargs: object) -> dict[str, object]:
            self.calls[name] = {"args": args[1:], **kwargs}
            return {"action": name}
        return run

    def main(self, *argv: str, unpatched: bool = False) -> tuple[int, str, str]:
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            try:
                code = vast_manage.main(list(argv))
            except SystemExit as exit_:  # argparse refusals
                code = exit_.code
        return code, out.getvalue(), err.getvalue()

    def cmd(self, command: str, *flags: str) -> tuple[int, str, str]:
        return self.main(command, "--config", str(self.config), *flags)

    ACK = "--acknowledge-manual-runtime"
    BUDGET = "--confirm-remaining-budget-reviewed"

    def assertRefused(self, command: str, *flags: str, mentioning: str | None = None) -> None:
        code, out, err = self.cmd(command, *flags)
        self.assertEqual(code, 2, (command, flags, err))
        self.assertEqual(out, "")
        self.assertEqual(self.calls, {}, (command, flags))
        if mentioning:
            self.assertIn(mentioning, err)

    def test_validate_prints_confirmation_and_calls_nothing(self) -> None:
        code, out, _ = self.cmd("validate")
        self.assertEqual(code, 0)
        self.assertIn(f"Configuration is complete and valid: {self.config}", out)
        self.assertEqual(self.calls, {})

    def test_every_command_prints_its_result_as_json(self) -> None:
        for command, flags in (
            ("plan", ()), ("status", ()), ("stop", ()),
            ("create", ("--offer-id", "5", self.ACK)),
            ("start", (self.ACK, self.BUDGET)),
            ("destroy", ("--instance-id", "7", "--ack-data-loss")),
            ("reconcile", ()),
        ):
            with self.subTest(command=command):
                code, out, _ = self.cmd(command, *flags)
                self.assertEqual(code, 0)
                self.assertEqual(json.loads(out), {"action": command})

    def test_vastai_bin_reaches_every_run_function(self) -> None:
        for command, flags in (
            ("plan", ()), ("status", ()), ("stop", ()), ("reconcile", ()),
            ("create", ("--offer-id", "5", self.ACK)), ("start", (self.ACK, self.BUDGET)),
            ("destroy", ("--instance-id", "7")),
        ):
            with self.subTest(command=command):
                self.calls.clear()
                self.assertEqual(self.cmd(command, "--vastai-bin", "/x/vastai", *flags)[0], 0)
                self.assertEqual(self.calls[command]["binary"], "/x/vastai")

    def test_create_passes_offer_ack_and_polling_bounds(self) -> None:
        self.cmd("create", "--offer-id", "5", self.ACK, "--readiness-timeout-seconds", "300", "--poll-interval-seconds", "3")
        call = self.calls["create"]
        self.assertEqual(call["args"], (5,))
        self.assertIs(call["acknowledge_manual_runtime"], True)
        self.assertEqual((call["readiness_timeout_seconds"], call["poll_interval_seconds"]), (300, 3))

    def test_create_polling_defaults(self) -> None:
        self.cmd("create", "--offer-id", "5", self.ACK)
        self.assertEqual(
            (self.calls["create"]["readiness_timeout_seconds"], self.calls["create"]["poll_interval_seconds"]), (1200, 10)
        )

    def test_start_passes_both_acknowledgements(self) -> None:
        self.cmd("start", self.ACK, self.BUDGET, "--readiness-timeout-seconds", "60")
        call = self.calls["start"]
        self.assertIs(call["acknowledge_manual_runtime"], True)
        self.assertIs(call["confirm_remaining_budget_reviewed"], True)
        self.assertEqual(call["readiness_timeout_seconds"], 60)

    def test_destroy_passes_the_id_and_the_data_loss_flag(self) -> None:
        self.cmd("destroy", "--instance-id", "7", "--ack-data-loss")
        self.assertEqual(self.calls["destroy"]["args"], (7,))
        self.assertIs(self.calls["destroy"]["acknowledge_data_loss"], True)
        self.calls.clear()
        self.cmd("destroy", "--instance-id", "7")
        self.assertIs(self.calls["destroy"]["acknowledge_data_loss"], False)

    def test_reconcile_passes_its_confirmations(self) -> None:
        self.cmd("reconcile", "--confirm-no-instance-and-no-pending-create-after-review", "yes-reviewed",
                 "--confirm-instance-absent-after-review", "9")
        call = self.calls["reconcile"]
        self.assertEqual(call["confirm_no_instance_and_no_pending_create_after_review"], "yes-reviewed")
        self.assertEqual(call["confirm_instance_absent_after_review"], 9)

    def test_flags_that_belong_to_another_command_are_refused(self) -> None:
        offer, instance, data_loss = ("--offer-id", "5"), ("--instance-id", "7"), ("--ack-data-loss",)
        review = ("--confirm-instance-absent-after-review", "9")
        refused = {
            "validate": [offer, instance, data_loss, (self.ACK,), (self.BUDGET,), review],
            "plan": [offer, instance, data_loss, (self.ACK,), (self.BUDGET,)],
            "status": [offer, instance, data_loss, (self.ACK,), (self.BUDGET,), review],
            "stop": [offer, instance, data_loss, (self.ACK,), (self.BUDGET,), review],
            "create": [(*offer, self.ACK, *instance), (*offer, self.ACK, *data_loss), (*offer, self.ACK, self.BUDGET),
                       (*offer, self.ACK, *review)],
            "start": [(self.ACK, self.BUDGET, *offer), (self.ACK, self.BUDGET, *instance),
                      (self.ACK, self.BUDGET, *data_loss), (self.ACK, self.BUDGET, *review)],
            "destroy": [(*instance, *offer), (*instance, self.ACK), (*instance, self.BUDGET), (*instance, *review)],
            "reconcile": [offer, instance, data_loss, (self.ACK,), (self.BUDGET,)],
        }
        for command, variants in refused.items():
            for flags in variants:
                with self.subTest(command=command, flags=flags):
                    self.assertRefused(command, *flags)

    def test_abbreviated_flags_are_refused(self) -> None:
        # A prefix of an acknowledgement must not count as the acknowledgement.
        for command, flags in (
            ("create", ("--offer-id", "5", "--ack")),
            ("create", ("--offer", "5", self.ACK)),
            ("create", ("--offer-id", "5", self.ACK, "--readiness", "60")),
            ("create", ("--offer-id", "5", self.ACK, "--poll", "3")),
            ("start", ("--ack", self.BUDGET)),
            ("start", (self.ACK, "--confirm")),
            ("destroy", ("--instance", "7")),
            ("destroy", ("--instance-id", "7", "--ack")),
            ("reconcile", ("--confirm-instance", "9")),
            ("plan", ("--conf", str(self.config))),
        ):
            with self.subTest(command=command, flags=flags):
                self.assertRefused(command, *flags)

    def test_create_and_destroy_require_their_ids(self) -> None:
        self.assertRefused("create", self.ACK, mentioning="--offer-id")
        self.assertRefused("destroy", "--ack-data-loss", mentioning="--instance-id")

    def test_create_and_start_refuse_without_their_acknowledgements(self) -> None:
        # Real run_create / run_start answer here, so these pin what the user is told.
        for command, flags, mentioning in (
            ("create", ("--offer-id", "5"), "--acknowledge-manual-runtime"),
            ("start", (), "--acknowledge-manual-runtime"),
            ("start", (self.ACK,), "--confirm-remaining-budget-reviewed"),
            ("start", (self.BUDGET,), "--acknowledge-manual-runtime"),
        ):
            with self.subTest(command=command, flags=flags), \
                    mock.patch.object(vast_manage, f"run_{command}", REAL_RUN[command]):
                code, out, err = self.cmd(command, "--vastai-bin", "/nonexistent/vastai", *flags)
                self.assertEqual(code, 2)
                self.assertEqual(out, "")
                self.assertIn(mentioning, err)

    def test_command_line_tests_never_point_at_the_real_home(self) -> None:
        for path in (vast_manage.DEFAULT_STATE, vast_manage.DEFAULT_LOCK_PATH):
            self.assertTrue(path.is_relative_to(self.config.parent), path)

    def test_ids_must_be_positive_integers(self) -> None:
        for flags in (("--offer-id", "0"), ("--offer-id", "-3"), ("--offer-id", "x")):
            with self.subTest(flags=flags):
                self.assertRefused("create", self.ACK, *flags)
        self.assertRefused("destroy", "--instance-id", "0")

    def test_unknown_command_and_missing_command_are_refused(self) -> None:
        self.assertEqual(self.main("launch")[0], 2)
        self.assertEqual(self.main()[0], 2)

    def test_a_missing_config_is_refused_with_exit_2(self) -> None:
        code, out, err = self.main("status", "--config", str(self.config.parent / "absent.json"))
        self.assertEqual((code, out), (2, ""))
        self.assertTrue(err.strip())

    def test_a_plan_error_from_a_run_function_is_printed_with_exit_2(self) -> None:
        with mock.patch.object(vast_manage, "run_status", side_effect=vast_manage.PlanError("no instance recorded")):
            code, out, err = self.cmd("status")
        self.assertEqual((code, out, err), (2, "", "no instance recorded\n"))


class MultiBoxCapsVerifyCreditTests(unittest.TestCase):
    """Per-box state files, per-run price caps, VERIFIED destroy guard, and pre-launch credit gate."""

    def setUp(self) -> None:
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.tmp = Path(temporary.name)
        self.state_dir = self.tmp / "private"
        self.default_state = self.state_dir / "vast-instance.json"
        self.lock_path = self.state_dir / "vast-account.lock"
        self.outputs_dir = self.tmp / "vast-outputs"
        self.config_path = self.tmp / "instance.json"
        self.config_path.write_text(json.dumps(valid_config()), encoding="utf-8")
        for attr, value in (
            ("DEFAULT_STATE", self.default_state),
            ("DEFAULT_LOCK_PATH", self.lock_path),
        ):
            patcher = mock.patch.object(vast_manage, attr, value)
            patcher.start()
            self.addCleanup(patcher.stop)
        env_patcher = mock.patch.dict(
            os.environ,
            {
                "HOME": str(self.tmp / "home"),
                "VASTAI_BIN": str(self.tmp / "nonexistent-vastai"),
                "ABACUS_VAST_OUTPUTS": str(self.outputs_dir),
            },
            clear=False,
        )
        env_patcher.start()
        self.addCleanup(env_patcher.stop)
        for key in ("ABACUS_VAST_MAX_HOURLY_USD", "ABACUS_VAST_MAX_TOTAL_USD"):
            os.environ.pop(key, None)
        # Guard: never touch the operator's real ~/.abacus state or real vastai binary.
        self.assertTrue(vast_manage.DEFAULT_STATE.is_relative_to(self.tmp))
        self.assertTrue(vast_manage.DEFAULT_LOCK_PATH.is_relative_to(self.tmp))
        self.assertTrue(Path(os.environ["HOME"]).is_relative_to(self.tmp))
        self.assertTrue(Path(os.environ["VASTAI_BIN"]).is_relative_to(self.tmp))

    def run_cli(self, *argv: str) -> tuple[int, str, str]:
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            try:
                code = vast_manage.main(list(argv))
            except SystemExit as exc:
                code = exc.code if isinstance(exc.code, int) else 2
        return code, out.getvalue(), err.getvalue()

    def patch_cli(self, cli: object) -> mock._patch[object]:
        orig_run_cli = vast_manage._run_cli
        return mock.patch.object(
            vast_manage,
            "_run_cli",
            side_effect=lambda binary, args, *, runner=None: orig_run_cli(binary, args, runner=cli),
        )

    def write_verified(
        self,
        directory: Path,
        *,
        instance_id: int = 771122,
        run_name: str | None = None,
        files: dict[str, bytes] | None = None,
    ) -> Path:
        directory.mkdir(parents=True, exist_ok=True)
        payloads = {"timing.json": b'{"exit_code": 0}\n'} if files is None else files
        lines = []
        for rel in sorted(payloads):
            target = directory / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(payloads[rel])
            lines.append(f"{hashlib.sha256(payloads[rel]).hexdigest()}  ./{rel}\n")
        marker = directory / "VERIFIED"
        effective_run = directory.name if run_name is None else run_name
        marker.write_text(
            f"# instance_id={instance_id}\n# run={effective_run}\n" + "".join(lines),
            encoding="utf-8",
        )
        return marker

    # --- 1. Per-box state files ---

    def test_box_and_state_file_accepted_by_every_subcommand(self) -> None:
        calls: dict[str, dict[str, object]] = {}

        def recorder(name: str):
            def run(*args: object, **kwargs: object) -> dict[str, object]:
                calls[name] = {"args": args, **kwargs}
                return {"action": name}
            return run

        patches = [
            mock.patch.object(vast_manage, f"run_{name}", side_effect=recorder(name))
            for name in ("plan", "create", "status", "start", "stop", "destroy", "reconcile")
        ]
        for p in patches:
            p.start()
            self.addCleanup(p.stop)

        subcommands = (
            ("validate", ()),
            ("plan", ()),
            ("status", ()),
            ("stop", ()),
            ("reconcile", ()),
            ("create", ("--offer-id", "5", "--acknowledge-manual-runtime")),
            ("start", ("--acknowledge-manual-runtime", "--confirm-remaining-budget-reviewed")),
            ("destroy", ("--instance-id", "7", "--ack-data-loss")),
        )
        for cmd, flags in subcommands:
            with self.subTest(mode="box", command=cmd):
                calls.clear()
                code, _, err = self.run_cli(cmd, "--config", str(self.config_path), "--box", "head", *flags)
                self.assertEqual(code, 0, err)
                if cmd in ("create", "status", "start", "stop", "destroy", "reconcile"):
                    self.assertEqual(calls[cmd]["state_file"], self.state_dir / "head.json")
            custom = self.tmp / "custom" / f"{cmd}.json"
            with self.subTest(mode="state-file", command=cmd):
                calls.clear()
                code, _, err = self.run_cli(cmd, "--config", str(self.config_path), "--state-file", str(custom), *flags)
                self.assertEqual(code, 0, err)
                if cmd in ("create", "status", "start", "stop", "destroy", "reconcile"):
                    self.assertEqual(calls[cmd]["state_file"], custom)

    def test_box_and_state_file_together_or_unsafe_box_label_refused(self) -> None:
        code, _, _ = self.run_cli(
            "status", "--config", str(self.config_path),
            "--box", "head", "--state-file", str(self.tmp / "x.json"),
        )
        self.assertEqual(code, 2)
        code, _, _ = self.run_cli("status", "--config", str(self.config_path), "--box", "../escape")
        self.assertEqual(code, 2)

    def test_two_box_labels_write_two_files_and_never_mix(self) -> None:
        live_inventory: list[dict[str, object]] = []
        next_ids = iter((101, 202))
        base_offer = valid_offer()

        def fake_runner(command: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
            args = command[1:]
            if args == ["--version"]:
                return subprocess.CompletedProcess(command, 0, "vastai 1.11.0\n", "")
            if args == ["show", "ssh-keys", "--raw"]:
                return subprocess.CompletedProcess(command, 0, json.dumps([{"id": 1, "key": TEST_SSH_KEY, "deleted_at": None}]), "")
            if args == ["show", "user", "--raw"]:
                return subprocess.CompletedProcess(command, 0, json.dumps({"credit": 500.0}), "")
            if args == ["show", "instances", "--raw"]:
                return subprocess.CompletedProcess(command, 0, json.dumps(live_inventory), "")
            if args[:2] == ["search", "offers"]:
                return subprocess.CompletedProcess(command, 0, json.dumps([base_offer]), "")
            if args[:2] == ["create", "instance"]:
                label = args[args.index("--label") + 1]
                new_id = next(next_ids)
                live_inventory.append(valid_instance(new_id, label=label, actual_status="running"))
                return subprocess.CompletedProcess(command, 0, json.dumps({"success": True, "new_contract": new_id}), "")
            if len(args) == 4 and args[:2] == ["show", "instance"] and args[3] == "--raw":
                inst_id = int(args[2])
                inst = next(item for item in live_inventory if item["id"] == inst_id)
                return subprocess.CompletedProcess(command, 0, json.dumps(inst), "")
            if args[:2] == ["stop", "instance"]:
                inst_id = int(args[2])
                for item in live_inventory:
                    if item["id"] == inst_id:
                        item["actual_status"] = "stopped"
                return subprocess.CompletedProcess(command, 0, '{"success": true}', "")
            if args[:2] == ["destroy", "instance"]:
                inst_id = int(args[2])
                live_inventory[:] = [item for item in live_inventory if item["id"] != inst_id]
                return subprocess.CompletedProcess(command, 0, '{"success": true}', "")
            raise AssertionError(f"unexpected command: {command}")

        with self.patch_cli(fake_runner):
            c1, out1, err1 = self.run_cli(
                "create", "--config", str(self.config_path), "--box", "head",
                "--offer-id", "912345", "--acknowledge-manual-runtime",
            )
            self.assertEqual(c1, 0, err1)
            self.assertEqual(json.loads(out1)["instance_id"], 101)

            c2, out2, err2 = self.run_cli(
                "create", "--config", str(self.config_path), "--box", "spare",
                "--offer-id", "912345", "--acknowledge-manual-runtime",
            )
            self.assertEqual(c2, 0, err2)
            self.assertEqual(json.loads(out2)["instance_id"], 202)

            head_state_path = self.state_dir / "head.json"
            spare_state_path = self.state_dir / "spare.json"
            self.assertTrue(head_state_path.is_file())
            self.assertTrue(spare_state_path.is_file())
            self.assertFalse(self.default_state.exists())
            self.assertEqual(json.loads(head_state_path.read_text())["instance_id"], 101)
            self.assertEqual(json.loads(spare_state_path.read_text())["instance_id"], 202)

            # Stop head; spare must remain running and untouched.
            cs, _, errs = self.run_cli("stop", "--config", str(self.config_path), "--box", "head")
            self.assertEqual(cs, 0, errs)
            self.assertEqual(json.loads(head_state_path.read_text())["status"], "stopped")
            self.assertEqual(json.loads(spare_state_path.read_text())["status"], "ready")

            # Verified marker on head authorizes destroying head only, never spare.
            self.write_verified(self.outputs_dir / "head" / "run-1", instance_id=101, run_name="run-1")
            cd_spare, _, err_spare = self.run_cli(
                "destroy", "--config", str(self.config_path), "--box", "spare",
                "--instance-id", "202", "--ack-data-loss", "--run", "run-1",
            )
            self.assertEqual(cd_spare, 2)
            self.assertIn("VERIFIED", err_spare)
            self.assertEqual(json.loads(spare_state_path.read_text())["status"], "ready")

            cd_head, _, err_head = self.run_cli(
                "destroy", "--config", str(self.config_path), "--box", "head",
                "--instance-id", "101", "--ack-data-loss", "--run", "run-1",
            )
            self.assertEqual(cd_head, 0, err_head)
            self.assertEqual(json.loads(head_state_path.read_text())["status"], "destroyed")
            self.assertEqual(json.loads(spare_state_path.read_text())["status"], "ready")

    def test_state_file_without_box_derives_label_from_stem_and_never_adopts_head_box(self) -> None:
        head_instance = valid_instance(101, label="abacus-gpu", actual_status="running")
        live_inventory: list[dict[str, object]] = [head_instance]
        base_offer = valid_offer()

        def fake_runner(command: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
            args = command[1:]
            if args == ["--version"]:
                return subprocess.CompletedProcess(command, 0, "vastai 1.11.0\n", "")
            if args == ["show", "ssh-keys", "--raw"]:
                return subprocess.CompletedProcess(command, 0, json.dumps([{"id": 1, "key": TEST_SSH_KEY, "deleted_at": None}]), "")
            if args == ["show", "user", "--raw"]:
                return subprocess.CompletedProcess(command, 0, json.dumps({"credit": 500.0}), "")
            if args == ["show", "instances", "--raw"]:
                return subprocess.CompletedProcess(command, 0, json.dumps(live_inventory), "")
            if args[:2] == ["search", "offers"]:
                return subprocess.CompletedProcess(command, 0, json.dumps([base_offer]), "")
            if args[:2] == ["create", "instance"]:
                label = args[args.index("--label") + 1]
                live_inventory.append(valid_instance(202, label=label, actual_status="running"))
                return subprocess.CompletedProcess(command, 0, json.dumps({"success": True, "new_contract": 202}), "")
            if len(args) == 4 and args[:2] == ["show", "instance"] and args[3] == "--raw":
                inst_id = int(args[2])
                inst = next(item for item in live_inventory if item["id"] == inst_id)
                return subprocess.CompletedProcess(command, 0, json.dumps(inst), "")
            raise AssertionError(f"unexpected command: {command}")

        spare_path = self.tmp / "spare-box.json"
        colliding_path = self.tmp / "abacus-gpu.json"
        with self.patch_cli(fake_runner):
            # Stem colliding with the default config label must be refused.
            c_bad, _, err_bad = self.run_cli(
                "create", "--config", str(self.config_path),
                "--state-file", str(colliding_path),
                "--offer-id", "912345", "--acknowledge-manual-runtime",
            )
            self.assertEqual(c_bad, 2)
            self.assertIn("label", err_bad.lower())

            # Distinct stem creates its own instance labeled "spare-box" and never adopts head 101.
            c_ok, out_ok, err_ok = self.run_cli(
                "create", "--config", str(self.config_path),
                "--state-file", str(spare_path),
                "--offer-id", "912345", "--acknowledge-manual-runtime",
            )
            self.assertEqual(c_ok, 0, err_ok)
            result = json.loads(out_ok)
            self.assertTrue(result["created"])
            self.assertEqual(result["instance_id"], 202)
            self.assertEqual(result["label"], "spare-box")
            saved = json.loads(spare_path.read_text(encoding="utf-8"))
            self.assertEqual(saved["label"], "spare-box")
            self.assertEqual(saved["instance_id"], 202)

    # --- 2. Per-run price caps ---

    def test_price_cap_defaults_unchanged(self) -> None:
        cfg = valid_config()
        cfg["rental"]["max_hourly_usd"] = 5.01  # type: ignore[index]
        over = self.tmp / "over.json"
        over.write_text(json.dumps(cfg), encoding="utf-8")
        code, _, err = self.run_cli("validate", "--config", str(over))
        self.assertEqual(code, 2)
        self.assertIn("max_hourly_usd must not exceed", err)

    def test_price_cap_flag_beats_env_beats_default(self) -> None:
        expensive = valid_offer(id=555, dph_total=11.0)
        cli = FakeVastCli(offers=[expensive])

        # Default ($2/h in config, $5/h ceiling): $11/h offer is excluded.
        with self.patch_cli(cli):
            code, out, err = self.run_cli("plan", "--config", str(self.config_path))
            self.assertEqual(code, 0, err)
            self.assertEqual(json.loads(out)["offers"], [])

        # Env beats default: $12/h and $200 total admits the $11/h offer (11 * 12 = $132 <= $200).
        with mock.patch.dict(os.environ, {"ABACUS_VAST_MAX_HOURLY_USD": "12", "ABACUS_VAST_MAX_TOTAL_USD": "200"}), \
                self.patch_cli(cli):
            code, out, err = self.run_cli("plan", "--config", str(self.config_path))
            self.assertEqual(code, 0, err)
            plan = json.loads(out)
            self.assertEqual([o["offer_id"] for o in plan["offers"]], [555])
            self.assertTrue(plan["offers"][0]["active_period_estimate_within_caps"])
            self.assertEqual(plan["caps"]["max_hourly_usd"], 12.0)
            self.assertEqual(plan["caps"]["max_total_usd"], 200.0)

        # Flag beats env (tighter): env=12, flag=10 rejects the $11/h offer.
        with mock.patch.dict(os.environ, {"ABACUS_VAST_MAX_HOURLY_USD": "12", "ABACUS_VAST_MAX_TOTAL_USD": "200"}), \
                self.patch_cli(cli):
            code, out, err = self.run_cli(
                "plan", "--config", str(self.config_path),
                "--max-hourly-usd", "10", "--max-total-usd", "200",
            )
            self.assertEqual(code, 0, err)
            self.assertEqual(json.loads(out)["offers"], [])

        # Flag beats env (higher): env=8, flag=15 admits the $11/h offer.
        with mock.patch.dict(os.environ, {"ABACUS_VAST_MAX_HOURLY_USD": "8", "ABACUS_VAST_MAX_TOTAL_USD": "90"}), \
                self.patch_cli(cli):
            code, out, err = self.run_cli(
                "plan", "--config", str(self.config_path),
                "--max-hourly-usd", "15", "--max-total-usd", "200",
            )
            self.assertEqual(code, 0, err)
            plan = json.loads(out)
            self.assertEqual([o["offer_id"] for o in plan["offers"]], [555])
            self.assertTrue(plan["offers"][0]["active_period_estimate_within_caps"])

    def test_price_cap_none_without_no_price_ceiling_is_refused(self) -> None:
        for flags, env in (
            (("--max-hourly-usd", "none"), {}),
            (("--max-total-usd", "none"), {}),
            ((), {"ABACUS_VAST_MAX_HOURLY_USD": "none"}),
            ((), {"ABACUS_VAST_MAX_TOTAL_USD": "none"}),
        ):
            with self.subTest(flags=flags, env=env), mock.patch.dict(os.environ, env, clear=False):
                code, out, err = self.run_cli("validate", "--config", str(self.config_path), *flags)
                self.assertEqual(code, 2, (flags, env, out, err))
                self.assertIn("--no-price-ceiling", err)

    def test_price_cap_none_with_no_price_ceiling_succeeds_and_is_logged(self) -> None:
        expensive = valid_offer(id=888, dph_total=25.0)
        cli = FakeVastCli(offers=[expensive])
        with self.patch_cli(cli):
            code, _out, err = self.run_cli(
                "create", "--config", str(self.config_path),
                "--box", "uncapped",
                "--offer-id", "888", "--acknowledge-manual-runtime",
                "--max-hourly-usd", "none", "--max-total-usd", "none",
                "--no-price-ceiling",
            )
        self.assertEqual(code, 0, err)
        self.assertIn("--no-price-ceiling", err)
        search_call = next(c for c in cli.calls if c[1:3] == ["search", "offers"])
        self.assertNotIn("dph_total<=", search_call[3])
        state = json.loads((self.state_dir / "uncapped.json").read_text(encoding="utf-8"))
        self.assertTrue(state.get("no_price_ceiling"))

    # --- 3. Guarded destroy ---

    def test_destroy_without_verified_refused(self) -> None:
        config = vast_manage.validate_config(valid_config())
        state = vast_manage._state_for_create(config, valid_offer(), status="ready")
        state["instance_id"] = 771122
        vast_manage._write_state(self.default_state, state)
        cli = FakeVastCli(inventories=[[]])

        with self.patch_cli(cli):
            code, _, err = self.run_cli(
                "destroy", "--config", str(self.config_path),
                "--instance-id", "771122", "--ack-data-loss",
            )
        self.assertEqual(code, 2)
        self.assertIn("VERIFIED", err)
        self.assertIn("--force-unverified", err)
        self.assertFalse(any(c[1:3] == ["destroy", "instance"] for c in cli.calls))

        # An empty VERIFIED file does not satisfy the guard.
        (self.outputs_dir / "run-1").mkdir(parents=True, exist_ok=True)
        (self.outputs_dir / "run-1" / "VERIFIED").write_text("", encoding="utf-8")
        with self.patch_cli(cli):
            code, _, err = self.run_cli(
                "destroy", "--config", str(self.config_path),
                "--instance-id", "771122", "--ack-data-loss", "--run", "run-1",
            )
        self.assertEqual(code, 2)
        self.assertFalse(any(c[1:3] == ["destroy", "instance"] for c in cli.calls))

    def test_destroy_requires_output_dir_or_run_and_rejects_stale_verified(self) -> None:
        config = vast_manage.validate_config(valid_config())
        state = vast_manage._state_for_create(config, valid_offer(), status="ready")
        state["instance_id"] = 771122
        vast_manage._write_state(self.default_state, state)
        cli = FakeVastCli(inventories=[[]])

        # Stale VERIFIED in an old child dir must NOT allow destroy when --output-dir / --run is omitted.
        self.write_verified(self.outputs_dir / "last-month", instance_id=771122, run_name="last-month")
        with self.patch_cli(cli):
            code, _, err = self.run_cli(
                "destroy", "--config", str(self.config_path),
                "--instance-id", "771122", "--ack-data-loss",
            )
        self.assertEqual(code, 2)
        self.assertIn("--output-dir", err)
        self.assertIn("--run", err)
        self.assertFalse(any(c[1:3] == ["destroy", "instance"] for c in cli.calls))

        # VERIFIED stamped for a different instance_id is refused.
        self.write_verified(self.outputs_dir / "wrong-inst", instance_id=999999, run_name="wrong-inst")
        with self.patch_cli(cli):
            code, _, err = self.run_cli(
                "destroy", "--config", str(self.config_path),
                "--instance-id", "771122", "--ack-data-loss", "--run", "wrong-inst",
            )
        self.assertEqual(code, 2)
        self.assertIn("instance", err.lower())
        self.assertFalse(any(c[1:3] == ["destroy", "instance"] for c in cli.calls))

        # VERIFIED stamped for a different run name is refused.
        self.write_verified(self.outputs_dir / "run-new", instance_id=771122, run_name="run-old")
        with self.patch_cli(cli):
            code, _, err = self.run_cli(
                "destroy", "--config", str(self.config_path),
                "--instance-id", "771122", "--ack-data-loss", "--run", "run-new",
            )
        self.assertEqual(code, 2)
        self.assertIn("run", err.lower())
        self.assertFalse(any(c[1:3] == ["destroy", "instance"] for c in cli.calls))

        # VERIFIED matching both instance_id and run succeeds.
        self.write_verified(self.outputs_dir / "run-ok", instance_id=771122, run_name="run-ok")
        with self.patch_cli(cli):
            code, out, err = self.run_cli(
                "destroy", "--config", str(self.config_path),
                "--instance-id", "771122", "--ack-data-loss", "--run", "run-ok",
            )
        self.assertEqual(code, 0, err)
        self.assertTrue(json.loads(out)["destroyed"])

    def test_destroy_output_dir_accepts_matching_verified_and_refuses_mismatch(self) -> None:
        config = vast_manage.validate_config(valid_config())
        state = vast_manage._state_for_create(config, valid_offer(), status="ready")
        state["instance_id"] = 771122
        vast_manage._write_state(self.default_state, state)
        cli = FakeVastCli(inventories=[[]])

        # --output-dir with mismatched run name in VERIFIED is refused.
        bad_run_dir = self.tmp / "custom-out" / "run-actual"
        self.write_verified(bad_run_dir, instance_id=771122, run_name="run-other")
        with self.patch_cli(cli):
            code, _, err = self.run_cli(
                "destroy", "--config", str(self.config_path),
                "--instance-id", "771122", "--ack-data-loss", "--output-dir", str(bad_run_dir),
            )
        self.assertEqual(code, 2)
        self.assertIn("run", err.lower())
        self.assertFalse(any(c[1:3] == ["destroy", "instance"] for c in cli.calls))

        # --output-dir with mismatched instance_id in VERIFIED is refused.
        bad_inst_dir = self.tmp / "custom-out" / "run-wrong-inst"
        self.write_verified(bad_inst_dir, instance_id=888888, run_name="run-wrong-inst")
        with self.patch_cli(cli):
            code, _, err = self.run_cli(
                "destroy", "--config", str(self.config_path),
                "--instance-id", "771122", "--ack-data-loss", "--output-dir", str(bad_inst_dir),
            )
        self.assertEqual(code, 2)
        self.assertIn("instance", err.lower())
        self.assertFalse(any(c[1:3] == ["destroy", "instance"] for c in cli.calls))

        # --output-dir with matching instance_id and directory-name run succeeds without --run.
        good_dir = self.tmp / "custom-out" / "run-direct"
        self.write_verified(good_dir, instance_id=771122, run_name="run-direct")
        with self.patch_cli(cli):
            code, out, err = self.run_cli(
                "destroy", "--config", str(self.config_path),
                "--instance-id", "771122", "--ack-data-loss", "--output-dir", str(good_dir),
            )
        self.assertEqual(code, 0, err)
        self.assertTrue(json.loads(out)["destroyed"])

    def test_verify_output_marker_refuses_duplicate_headers(self) -> None:
        dup_inst = self.outputs_dir / "dup-inst"
        dup_inst.mkdir(parents=True)
        (dup_inst / "VERIFIED").write_text(
            "# instance_id=771122\n# instance_id=771122\n# run=dup-inst\n" + "a" * 64 + "  ./a.json\n",
            encoding="utf-8",
        )
        with self.assertRaisesRegex(vast_manage.PlanError, "duplicate instance_id"):
            vast_manage._verify_output_marker(dup_inst, expected_instance_id=771122, expected_run="dup-inst")

        dup_run = self.outputs_dir / "dup-run"
        dup_run.mkdir(parents=True)
        (dup_run / "VERIFIED").write_text(
            "# instance_id=771122\n# run=dup-run\n# run=dup-run\n" + "a" * 64 + "  ./a.json\n",
            encoding="utf-8",
        )
        with self.assertRaisesRegex(vast_manage.PlanError, "duplicate run"):
            vast_manage._verify_output_marker(dup_run, expected_instance_id=771122, expected_run="dup-run")

    def test_verify_output_marker_refuses_bad_run_name(self) -> None:
        bad_run = self.outputs_dir / "bad-run"
        bad_run.mkdir(parents=True)
        (bad_run / "VERIFIED").write_text(
            "# instance_id=771122\n# run=../escape\n" + "a" * 64 + "  ./a.json\n",
            encoding="utf-8",
        )
        with self.assertRaisesRegex(vast_manage.PlanError, "invalid run name"):
            vast_manage._verify_output_marker(bad_run, expected_instance_id=771122, expected_run="bad-run")

        config = vast_manage.validate_config(valid_config())
        with self.assertRaisesRegex(vast_manage.PlanError, "--run"):
            vast_manage.run_destroy(
                config, 771122, acknowledge_data_loss=True, run_name="../escape", state_file=self.default_state,
            )

    def test_verify_output_marker_refuses_malformed_line(self) -> None:
        bad_line = self.outputs_dir / "bad-line"
        bad_line.mkdir(parents=True)
        (bad_line / "VERIFIED").write_text(
            "# instance_id=771122\n# run=bad-line\nnot-a-sha256  ./timing.json\n",
            encoding="utf-8",
        )
        with self.assertRaisesRegex(vast_manage.PlanError, "malformed entry"):
            vast_manage._verify_output_marker(bad_line, expected_instance_id=771122, expected_run="bad-line")

        bad_hdr = self.outputs_dir / "bad-hdr"
        bad_hdr.mkdir(parents=True)
        (bad_hdr / "VERIFIED").write_text(
            "# instance_id=771122\n# run=bad-hdr\n# extra=1\n" + "a" * 64 + "  ./timing.json\n",
            encoding="utf-8",
        )
        with self.assertRaisesRegex(vast_manage.PlanError, "unexpected header"):
            vast_manage._verify_output_marker(bad_hdr, expected_instance_id=771122, expected_run="bad-hdr")

    def test_verify_output_marker_refuses_empty_manifest(self) -> None:
        empty_manifest = self.outputs_dir / "headers-only"
        empty_manifest.mkdir(parents=True)
        (empty_manifest / "VERIFIED").write_text(
            "# instance_id=771122\n# run=headers-only\n",
            encoding="utf-8",
        )
        with self.assertRaisesRegex(vast_manage.PlanError, "no verified files"):
            vast_manage._verify_output_marker(
                empty_manifest, expected_instance_id=771122, expected_run="headers-only"
            )

    def test_verify_output_marker_hashes_disk_files_and_rejects_missing_mismatched_extra(self) -> None:
        run_dir = self.outputs_dir / "disk-check"
        timing_bytes = b'{"exit_code": 0}\n'
        nb_bytes = b"notebook-output-bytes"
        self.write_verified(
            run_dir,
            instance_id=771122,
            run_name="disk-check",
            files={"timing.json": timing_bytes, "nb/out.ipynb": nb_bytes},
        )
        # Intact files on disk pass.
        vast_manage._verify_output_marker(run_dir, expected_instance_id=771122, expected_run="disk-check")

        # Missing file listed in VERIFIED is refused.
        (run_dir / "timing.json").unlink()
        with self.assertRaisesRegex(vast_manage.PlanError, "missing"):
            vast_manage._verify_output_marker(run_dir, expected_instance_id=771122, expected_run="disk-check")
        (run_dir / "timing.json").write_bytes(timing_bytes)

        # Corrupted file (same byte length, wrong SHA-256) is refused.
        (run_dir / "nb/out.ipynb").write_bytes(b"X" + nb_bytes[1:])
        with self.assertRaisesRegex(vast_manage.PlanError, "mismatch"):
            vast_manage._verify_output_marker(run_dir, expected_instance_id=771122, expected_run="disk-check")
        (run_dir / "nb/out.ipynb").write_bytes(nb_bytes)

        # Extra unverified file on disk is refused.
        extra = run_dir / "unverified.txt"
        extra.write_text("rogue", encoding="utf-8")
        with self.assertRaisesRegex(vast_manage.PlanError, "extra"):
            vast_manage._verify_output_marker(run_dir, expected_instance_id=771122, expected_run="disk-check")
        extra.unlink()

        # Symlinked output file is refused.
        real_copy = self.tmp / "real-timing.json"
        real_copy.write_bytes(timing_bytes)
        (run_dir / "timing.json").unlink()
        (run_dir / "timing.json").symlink_to(real_copy)
        with self.assertRaisesRegex(vast_manage.PlanError, "symlink|regular"):
            vast_manage._verify_output_marker(run_dir, expected_instance_id=771122, expected_run="disk-check")
        (run_dir / "timing.json").unlink()
        (run_dir / "timing.json").write_bytes(timing_bytes)

        # End-to-end destroy CLI refuses when a listed file is missing on disk.
        config = vast_manage.validate_config(valid_config())
        state = vast_manage._state_for_create(config, valid_offer(), status="ready")
        state["instance_id"] = 771122
        vast_manage._write_state(self.default_state, state)
        (run_dir / "timing.json").unlink()
        cli = FakeVastCli(inventories=[[]])
        with self.patch_cli(cli):
            code, _, err = self.run_cli(
                "destroy", "--config", str(self.config_path),
                "--instance-id", "771122", "--ack-data-loss", "--run", "disk-check",
            )
        self.assertEqual(code, 2)
        self.assertIn("missing", err.lower())
        self.assertFalse(any(c[1:3] == ["destroy", "instance"] for c in cli.calls))

    def test_session_verify_sha256_py_output_passes_manage_verify_output_marker(self) -> None:
        # Extract the exact VERIFY_SHA256_PY script from session.sh and run it to test the real cross-script contract.
        session_text = (ROOT / "scripts/vast/session.sh").read_text(encoding="utf-8")
        marker_start = "readonly VERIFY_SHA256_PY='"
        start_idx = session_text.index(marker_start) + len(marker_start)
        end_idx = session_text.index("'\n# Exits 0 iff", start_idx)
        verify_script = session_text[start_idx:end_idx]

        run_dir = self.outputs_dir / "run-contract"
        (run_dir / "nb").mkdir(parents=True)
        (run_dir / "timing.json").write_text('{"ok": true}\n', encoding="utf-8")
        (run_dir / "nb" / "out.ipynb").write_text("notebook-bytes", encoding="utf-8")

        import hashlib
        manifest_lines = []
        for rel in ("nb/out.ipynb", "timing.json"):
            digest = hashlib.sha256((run_dir / rel).read_bytes()).hexdigest()
            manifest_lines.append(f"{digest}  ./{rel}\n")

        proc = subprocess.run(
            [sys.executable, "-c", verify_script, str(run_dir), "771122", "run-contract"],
            input="".join(manifest_lines),
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertTrue((run_dir / "VERIFIED").is_file())

        # manage._verify_output_marker accepts the exact VERIFIED file session.sh produces.
        vast_manage._verify_output_marker(
            run_dir, expected_instance_id=771122, expected_run="run-contract"
        )
        # And rejects it for any other instance_id or run name.
        with self.assertRaisesRegex(vast_manage.PlanError, "instance"):
            vast_manage._verify_output_marker(
                run_dir, expected_instance_id=888888, expected_run="run-contract"
            )
        with self.assertRaisesRegex(vast_manage.PlanError, "run"):
            vast_manage._verify_output_marker(
                run_dir, expected_instance_id=771122, expected_run="other-run"
            )

        # Contract with provenance: missing header emitted by session.sh's VERIFY_SHA256_PY.
        miss_dir = self.outputs_dir / "run-contract-missing-prov"
        miss_dir.mkdir(parents=True)
        (miss_dir / "timing.json").write_text('{"ok": true}\n', encoding="utf-8")
        miss_digest = hashlib.sha256((miss_dir / "timing.json").read_bytes()).hexdigest()
        proc_miss = subprocess.run(
            [sys.executable, "-c", verify_script, str(miss_dir), "771122", "run-contract-missing-prov", "missing"],
            input=f"{miss_digest}  ./timing.json\n",
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc_miss.returncode, 0, proc_miss.stderr)
        self.assertIn("# provenance: missing\n", (miss_dir / "VERIFIED").read_text(encoding="utf-8"))
        vast_manage._verify_output_marker(
            miss_dir, expected_instance_id=771122, expected_run="run-contract-missing-prov"
        )
        # Duplicate provenance header is still refused.
        dup_prov = self.outputs_dir / "run-dup-prov"
        dup_prov.mkdir(parents=True)
        (dup_prov / "VERIFIED").write_text(
            f"# instance_id=771122\n# run=run-dup-prov\n# provenance: missing\n# provenance: missing\n{miss_digest}  ./timing.json\n",
            encoding="utf-8",
        )
        with self.assertRaisesRegex(vast_manage.PlanError, "duplicate provenance"):
            vast_manage._verify_output_marker(
                dup_prov, expected_instance_id=771122, expected_run="run-dup-prov"
            )

    def test_destroy_allows_force_unverified_only_with_ack_data_loss(self) -> None:
        config = vast_manage.validate_config(valid_config())
        state = vast_manage._state_for_create(config, valid_offer(), status="ready")
        state["instance_id"] = 771122
        vast_manage._write_state(self.default_state, state)
        cli = FakeVastCli(inventories=[[]])

        # --force-unverified alone (without --ack-data-loss) is refused.
        with self.patch_cli(cli):
            code, _, err = self.run_cli(
                "destroy", "--config", str(self.config_path),
                "--instance-id", "771122", "--force-unverified",
            )
        self.assertEqual(code, 2)
        self.assertIn("--ack-data-loss", err)
        self.assertFalse(any(c[1:3] == ["destroy", "instance"] for c in cli.calls))

        # Both --ack-data-loss and --force-unverified succeeds.
        with self.patch_cli(cli):
            code, out, err = self.run_cli(
                "destroy", "--config", str(self.config_path),
                "--instance-id", "771122", "--ack-data-loss", "--force-unverified",
            )
        self.assertEqual(code, 0, err)
        self.assertTrue(json.loads(out)["destroyed"])

    # --- 4. Pre-launch credit gate ---

    def test_credit_gate_requires_planned_hours_when_enabled(self) -> None:
        cli = FakeVastCli(credit=500.0)
        for flags in (
            ("--planned-boxes", "2"),
            ("--pilot-usd", "10"),
        ):
            with self.subTest(flags=flags), self.patch_cli(cli):
                code, _, err = self.run_cli(
                    "create", "--config", str(self.config_path),
                    "--offer-id", "912345", "--acknowledge-manual-runtime", *flags,
                )
                self.assertEqual(code, 2)
                self.assertIn("--planned-hours", err)
        self.assertEqual(cli.calls, [])

    def test_check_credit_flag_removed(self) -> None:
        code, _, err = self.run_cli(
            "create", "--config", str(self.config_path),
            "--offer-id", "912345", "--acknowledge-manual-runtime", "--check-credit",
        )
        self.assertEqual(code, 2)
        self.assertIn("unrecognized arguments", err)

    def test_status_succeeds_while_another_process_holds_state_lock(self) -> None:
        config = vast_manage.validate_config(valid_config())
        state = vast_manage._state_for_create(config, valid_offer(), status="ready")
        state["instance_id"] = 771122
        vast_manage._write_state(self.default_state, state)
        vast_manage._validated_state_path(self.lock_path)

        # Hold an exclusive flock on DEFAULT_LOCK_PATH from a separate OS process.
        holder = subprocess.Popen(
            [
                sys.executable, "-c",
                "import fcntl, os, sys; fd = os.open(sys.argv[1], os.O_CREAT | os.O_RDWR, 0o600); "
                "os.fchmod(fd, 0o600); fcntl.flock(fd, fcntl.LOCK_EX); print('LOCKED', flush=True); "
                "sys.stdin.read()",
                str(self.lock_path),
            ],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        def cleanup_holder() -> None:
            holder.kill()
            holder.wait()
            for pipe in (holder.stdin, holder.stdout, holder.stderr):
                if pipe is not None:
                    pipe.close()

        self.addCleanup(cleanup_holder)
        assert holder.stdout is not None and holder.stdin is not None
        self.assertEqual(holder.stdout.readline().strip(), "LOCKED")

        try:
            cli = FakeVastCli()
            status = vast_manage.run_status(config, state_file=self.default_state, runner=cli)
            self.assertEqual(status["action"], "status")
            self.assertEqual(status["actual_status"], "running")

            # Mutating lifecycle calls must still be serialized by the exclusive lock.
            with self.assertRaisesRegex(vast_manage.PlanError, "another lifecycle operation"):
                vast_manage.run_stop(config, state_file=self.default_state, runner=cli)
        finally:
            holder.stdin.close()
            holder.wait(timeout=10)
            holder.stdout.close()
            if holder.stderr is not None:
                holder.stderr.close()

    def test_credit_gate_includes_other_running_boxes_remaining_burn(self) -> None:
        t0 = datetime(2026, 12, 7, 12, 0, 0, tzinfo=timezone.utc)
        # Other running box: $10/h with 4h remaining until runtime_deadline -> $40 remaining burn.
        head_cfg = valid_config()
        head_cfg["label"] = "head"
        head_cfg["rental"]["max_hourly_usd"] = 15.0  # type: ignore[index]
        head_cfg["rental"]["max_total_usd"] = 200.0  # type: ignore[index]
        head_cfg["rental"]["max_runtime_hours"] = 6  # type: ignore[index]
        validated_head = vast_manage.validate_config(
            head_cfg, max_hourly_usd_ceiling=15.0, max_total_usd_ceiling=200.0
        )
        head_state = vast_manage._state_for_create(
            validated_head, valid_offer(dph_total=10.0), status="ready"
        )
        head_state["instance_id"] = 101
        head_state["created_at"] = (t0 - timedelta(hours=2)).isoformat()
        head_state["runtime_deadline"] = (t0 + timedelta(hours=4)).isoformat()
        vast_manage._write_state(self.state_dir / "head.json", head_state)

        # A stopped third box must NOT contribute remaining GPU burn.
        stopped_cfg = valid_config()
        stopped_cfg["label"] = "idle"
        stopped_state = vast_manage._state_for_create(
            vast_manage.validate_config(stopped_cfg), valid_offer(dph_total=10.0), status="stopped"
        )
        stopped_state["instance_id"] = 103
        stopped_state["runtime_deadline"] = (t0 + timedelta(hours=10)).isoformat()
        vast_manage._write_state(self.state_dir / "idle.json", stopped_state)

        # New spare box: $10/h * 5h = $50.00 + $40.00 other running burn = $90.00 total projected.
        # Credit $100.00 -> usable $85.00 < $90.00 -> MUST REFUSE (would have passed without head's burn!).
        offer = valid_offer(id=912345, dph_total=10.0)
        cli_low = FakeVastCli(offers=[offer], credit=100.00)
        with self.patch_cli(cli_low), mock.patch.object(vast_manage, "_utc_now", return_value=t0):
            code, _, err = self.run_cli(
                "create", "--config", str(self.config_path),
                "--box", "spare",
                "--offer-id", "912345", "--acknowledge-manual-runtime",
                "--max-hourly-usd", "15", "--max-total-usd", "200",
                "--planned-hours", "5",
            )
        self.assertEqual(code, 2, err)
        self.assertIn("FAIL", err)
        self.assertIn("90.00", err)
        self.assertFalse(any(c[1:3] == ["create", "instance"] for c in cli_low.calls))

        # Credit $106.00 -> usable $90.10 >= $90.00 -> PASSES.
        cli_ok = FakeVastCli(offers=[offer], credit=106.00)
        with self.patch_cli(cli_ok), mock.patch.object(vast_manage, "_utc_now", return_value=t0):
            code_ok, out_ok, err_ok = self.run_cli(
                "create", "--config", str(self.config_path),
                "--box", "spare",
                "--offer-id", "912345", "--acknowledge-manual-runtime",
                "--max-hourly-usd", "15", "--max-total-usd", "200",
                "--planned-hours", "5",
            )
        self.assertEqual(code_ok, 0, err_ok)
        self.assertIn("PASS", err_ok)
        self.assertIn("90.00", err_ok)
        self.assertEqual(json.loads(out_ok)["credit_gate"]["other_running_boxes_burn_usd"], 40.0)

    def test_credit_gate_counts_overdue_ready_box_with_conservative_floor(self) -> None:
        t0 = datetime(2026, 12, 7, 12, 0, 0, tzinfo=timezone.utc)
        head_cfg = valid_config()
        head_cfg["label"] = "overdue"
        head_cfg["rental"]["max_hourly_usd"] = 15.0  # type: ignore[index]
        head_cfg["rental"]["max_total_usd"] = 200.0  # type: ignore[index]
        head_cfg["rental"]["max_runtime_hours"] = 6  # type: ignore[index]
        validated = vast_manage.validate_config(
            head_cfg, max_hourly_usd_ceiling=15.0, max_total_usd_ceiling=200.0
        )
        overdue_state = vast_manage._state_for_create(
            validated, valid_offer(dph_total=10.0), status="ready"
        )
        overdue_state["instance_id"] = 105
        # Advisory deadline is 10h in the past, but box is STILL ready/billing -> conservative floor = max_hours (6h = $60).
        overdue_state["runtime_deadline"] = (t0 - timedelta(hours=10)).isoformat()
        vast_manage._write_state(self.state_dir / "overdue.json", overdue_state)

        # New box spend = $10/h * 3h = $30.00 + $60.00 overdue floor = $90.00 > $85.00 usable ($100 credit) -> REFUSED.
        offer = valid_offer(id=912345, dph_total=10.0)
        cli_low = FakeVastCli(offers=[offer], credit=100.00)
        with self.patch_cli(cli_low), mock.patch.object(vast_manage, "_utc_now", return_value=t0):
            code, _, err = self.run_cli(
                "create", "--config", str(self.config_path),
                "--box", "spare",
                "--offer-id", "912345", "--acknowledge-manual-runtime",
                "--max-hourly-usd", "15", "--max-total-usd", "200",
                "--planned-hours", "3",
            )
        self.assertEqual(code, 2, err)
        self.assertIn("FAIL", err)
        self.assertIn("other_running_burn=$60.00", err)
        self.assertIn("90.00", err)

        # With $106 credit ($90.10 usable >= $90.00), create passes and records $60.0 other-box burn.
        cli_ok = FakeVastCli(offers=[offer], credit=106.00)
        with self.patch_cli(cli_ok), mock.patch.object(vast_manage, "_utc_now", return_value=t0):
            code_ok, out_ok, err_ok = self.run_cli(
                "create", "--config", str(self.config_path),
                "--box", "spare",
                "--offer-id", "912345", "--acknowledge-manual-runtime",
                "--max-hourly-usd", "15", "--max-total-usd", "200",
                "--planned-hours", "3",
            )
        self.assertEqual(code_ok, 0, err_ok)
        self.assertEqual(json.loads(out_ok)["credit_gate"]["other_running_boxes_burn_usd"], 60.0)

    def test_credit_gate_counts_uncertain_and_failed_readiness_boxes_with_conservative_floor(self) -> None:
        t0 = datetime(2026, 12, 7, 12, 0, 0, tzinfo=timezone.utc)
        offer = valid_offer(id=912345, dph_total=10.0)
        uncertain_statuses = (
            "stop_uncertain",
            "readiness_timeout",
            "readiness_failed",
            "create_uncertain",
            "stop_requested",
            "destroy_uncertain",
        )
        for idx, status in enumerate(uncertain_statuses, start=200):
            with self.subTest(status=status):
                box_path = self.state_dir / f"box-{status}.json"
                cfg = valid_config()
                cfg["label"] = f"box-{status}"
                cfg["rental"]["max_hourly_usd"] = 15.0  # type: ignore[index]
                cfg["rental"]["max_total_usd"] = 200.0  # type: ignore[index]
                cfg["rental"]["max_runtime_hours"] = 6  # type: ignore[index]
                validated = vast_manage.validate_config(
                    cfg, max_hourly_usd_ceiling=15.0, max_total_usd_ceiling=200.0
                )
                state = vast_manage._state_for_create(
                    validated, valid_offer(dph_total=10.0), status=status
                )
                if status != "create_uncertain":
                    state["instance_id"] = idx
                    # Even with a short or past deadline, uncertain boxes keep the conservative max_hours floor ($60).
                    state["runtime_deadline"] = (t0 + timedelta(hours=1)).isoformat()
                vast_manage._write_state(box_path, state)
                try:
                    # New box $30 + $60 uncertain floor = $90 > $85 usable ($100 credit) -> REFUSED.
                    cli_low = FakeVastCli(offers=[offer], credit=100.00)
                    with self.patch_cli(cli_low), mock.patch.object(vast_manage, "_utc_now", return_value=t0):
                        code, _, err = self.run_cli(
                            "create", "--config", str(self.config_path),
                            "--box", "spare",
                            "--offer-id", "912345", "--acknowledge-manual-runtime",
                            "--max-hourly-usd", "15", "--max-total-usd", "200",
                            "--planned-hours", "3",
                        )
                    self.assertEqual(code, 2, (status, err))
                    self.assertIn("FAIL", err)
                    self.assertIn("other_running_burn=$60.00", err)
                    self.assertFalse(any(c[1:3] == ["create", "instance"] for c in cli_low.calls))

                    # At $106 credit ($90.10 usable >= $90.00), passes and reports $60.0 burn.
                    cli_ok = FakeVastCli(offers=[offer], credit=106.00)
                    with self.patch_cli(cli_ok), mock.patch.object(vast_manage, "_utc_now", return_value=t0):
                        code_ok, out_ok, err_ok = self.run_cli(
                            "create", "--config", str(self.config_path),
                            "--box", "spare",
                            "--offer-id", "912345", "--acknowledge-manual-runtime",
                            "--max-hourly-usd", "15", "--max-total-usd", "200",
                            "--planned-hours", "3",
                        )
                    self.assertEqual(code_ok, 0, (status, err_ok))
                    self.assertEqual(json.loads(out_ok)["credit_gate"]["other_running_boxes_burn_usd"], 60.0)
                finally:
                    (self.state_dir / "spare.json").unlink(missing_ok=True)
                    box_path.unlink(missing_ok=True)

    def test_credit_gate_uses_running_since_fallback_when_deadline_missing(self) -> None:
        t0 = datetime(2026, 12, 7, 12, 0, 0, tzinfo=timezone.utc)
        legacy_cfg = valid_config()
        legacy_cfg["label"] = "legacy"
        legacy_cfg["rental"]["max_hourly_usd"] = 15.0  # type: ignore[index]
        legacy_cfg["rental"]["max_total_usd"] = 200.0  # type: ignore[index]
        legacy_cfg["rental"]["max_runtime_hours"] = 6  # type: ignore[index]
        validated = vast_manage.validate_config(
            legacy_cfg, max_hourly_usd_ceiling=15.0, max_total_usd_ceiling=200.0
        )
        legacy_state = vast_manage._state_for_create(
            validated, valid_offer(dph_total=10.0), status="ready"
        )
        legacy_state["instance_id"] = 106
        legacy_state.pop("runtime_deadline", None)
        # Ran 4h out of 6h max -> 2h remaining -> $20 remaining burn (falling back to full 6h would be $60).
        legacy_state["running_since"] = (t0 - timedelta(hours=4)).isoformat()
        vast_manage._write_state(self.state_dir / "legacy.json", legacy_state)

        offer = valid_offer(id=912345, dph_total=10.0)
        cli = FakeVastCli(offers=[offer], credit=100.00)
        with self.patch_cli(cli), mock.patch.object(vast_manage, "_utc_now", return_value=t0):
            code, out, err = self.run_cli(
                "create", "--config", str(self.config_path),
                "--box", "spare",
                "--offer-id", "912345", "--acknowledge-manual-runtime",
                "--max-hourly-usd", "15", "--max-total-usd", "200",
                "--planned-hours", "6",
            )
        self.assertEqual(code, 0, err)
        self.assertEqual(json.loads(out)["credit_gate"]["other_running_boxes_burn_usd"], 20.0)

        # When running_since exceeds max_hours while still ready, conservative floor is max_hours ($60).
        (self.state_dir / "spare.json").unlink()
        legacy_state["running_since"] = (t0 - timedelta(hours=10)).isoformat()
        vast_manage._write_state(self.state_dir / "legacy.json", legacy_state)
        cli2 = FakeVastCli(offers=[offer], credit=100.00)
        with self.patch_cli(cli2), mock.patch.object(vast_manage, "_utc_now", return_value=t0):
            code2, _, err2 = self.run_cli(
                "create", "--config", str(self.config_path),
                "--box", "spare2",
                "--offer-id", "912345", "--acknowledge-manual-runtime",
                "--max-hourly-usd", "15", "--max-total-usd", "200",
                "--planned-hours", "3",
            )
        self.assertEqual(code2, 2, err2)
        self.assertIn("FAIL", err2)
        self.assertIn("other_running_burn=$60.00", err2)

    def test_credit_gate_scans_default_state_dir_when_creating_with_custom_state_file(self) -> None:
        t0 = datetime(2026, 12, 7, 12, 0, 0, tzinfo=timezone.utc)
        # Running box lives in DEFAULT_STATE.parent (~/.abacus/vast/head.json): 4h * $10/h = $40 remaining burn.
        head_cfg = valid_config()
        head_cfg["label"] = "head"
        head_cfg["rental"]["max_hourly_usd"] = 15.0  # type: ignore[index]
        head_cfg["rental"]["max_total_usd"] = 200.0  # type: ignore[index]
        head_cfg["rental"]["max_runtime_hours"] = 6  # type: ignore[index]
        validated = vast_manage.validate_config(
            head_cfg, max_hourly_usd_ceiling=15.0, max_total_usd_ceiling=200.0
        )
        head_state = vast_manage._state_for_create(
            validated, valid_offer(dph_total=10.0), status="ready"
        )
        head_state["instance_id"] = 107
        head_state["runtime_deadline"] = (t0 + timedelta(hours=4)).isoformat()
        vast_manage._write_state(self.state_dir / "head.json", head_state)

        # Create uses a custom --state-file in a separate directory; DEFAULT_STATE.parent must still be scanned.
        custom_dir = self.tmp / "separate-state-dir"
        custom_dir.mkdir(mode=0o700)
        custom_state = custom_dir / "worker.json"
        offer = valid_offer(id=912345, dph_total=10.0)
        cli = FakeVastCli(offers=[offer], credit=100.00)
        with self.patch_cli(cli), mock.patch.object(vast_manage, "_utc_now", return_value=t0):
            code, _, err = self.run_cli(
                "create", "--config", str(self.config_path),
                "--state-file", str(custom_state),
                "--offer-id", "912345", "--acknowledge-manual-runtime",
                "--max-hourly-usd", "15", "--max-total-usd", "200",
                "--planned-hours", "5",
            )
        self.assertEqual(code, 2, err)
        self.assertIn("FAIL", err)
        self.assertIn("90.00", err)
        self.assertIn("other_running_burn=$40.00", err)
        self.assertFalse(any(c[1:3] == ["create", "instance"] for c in cli.calls))

    def test_credit_gate_refuses_above_85_percent_and_prints_fail_and_reserve(self) -> None:
        # Offer $10/h * 4h * 2 boxes + $6 pilot = $86.00 projected = 0.86 * $100 credit -> FAIL (reserve $15.00).
        offer = valid_offer(id=912345, dph_total=10.0)
        cli = FakeVastCli(offers=[offer], credit=100.00)
        with self.patch_cli(cli):
            code, out, err = self.run_cli(
                "create", "--config", str(self.config_path),
                "--offer-id", "912345", "--acknowledge-manual-runtime",
                "--max-hourly-usd", "15", "--max-total-usd", "200",
                "--planned-hours", "4", "--planned-boxes", "2", "--pilot-usd", "6",
            )
        self.assertEqual(code, 2)
        self.assertEqual(out, "")
        self.assertIn("100.00", err)
        self.assertIn("86.00", err)
        self.assertIn("15.00", err)
        self.assertIn("reserve", err.lower())
        self.assertIn("FAIL", err)
        self.assertFalse(any(c[1:3] == ["create", "instance"] for c in cli.calls))
        self.assertFalse(self.default_state.exists())

    def test_credit_gate_passes_at_exact_85_percent_and_prints_pass_and_reserve(self) -> None:
        # Offer $10/h * 4h * 2 boxes + $5 pilot = $85.00 projected = 0.85 * $100 credit -> PASS (reserve $15.00).
        offer = valid_offer(id=912345, dph_total=10.0)
        cli = FakeVastCli(offers=[offer], credit=100.00)
        with self.patch_cli(cli):
            code, out, err = self.run_cli(
                "create", "--config", str(self.config_path),
                "--box", "box-exact-85",
                "--offer-id", "912345", "--acknowledge-manual-runtime",
                "--max-hourly-usd", "15", "--max-total-usd", "200",
                "--planned-hours", "4", "--planned-boxes", "2", "--pilot-usd", "5",
            )
        self.assertEqual(code, 0, err)
        self.assertIn("100.00", err)
        self.assertIn("85.00", err)
        self.assertIn("15.00", err)
        self.assertIn("reserve", err.lower())
        self.assertIn("PASS", err)
        payload = json.loads(out)
        self.assertTrue(payload["created"])
        self.assertEqual(payload["credit_gate"]["reserve_usd"], 15.0)

    def test_credit_gate_passes_for_2x_case_within_85_percent_and_defaults(self) -> None:
        offer = valid_offer(id=912345, dph_total=10.0)
        # Old 2x case: 10 * 4 * 2 + 20 = $100 projected <= 0.85 * $200 ($170 usable, $30 reserve) -> PASS.
        cli = FakeVastCli(offers=[offer], credit=200.00)
        with self.patch_cli(cli):
            code, out, err = self.run_cli(
                "create", "--config", str(self.config_path),
                "--box", "box-2x",
                "--offer-id", "912345", "--acknowledge-manual-runtime",
                "--max-hourly-usd", "15", "--max-total-usd", "200",
                "--planned-hours", "4", "--planned-boxes", "2", "--pilot-usd", "20",
            )
        self.assertEqual(code, 0, err)
        self.assertIn("200.00", err)
        self.assertIn("100.00", err)
        self.assertIn("30.00", err)
        self.assertIn("PASS", err)
        self.assertTrue(json.loads(out)["created"])
        # Remove box-2x state before testing the independent single-box defaults scenario.
        (self.state_dir / "box-2x.json").unlink()

        # Defaults (--planned-boxes 1, --pilot-usd 0): 10 * 5 = $50 <= 0.85 * $120 ($102 usable, $18 reserve) -> PASS.
        cli2 = FakeVastCli(offers=[offer], credit=120.00)
        with self.patch_cli(cli2):
            code2, out2, err2 = self.run_cli(
                "create", "--config", str(self.config_path),
                "--box", "box-above",
                "--offer-id", "912345", "--acknowledge-manual-runtime",
                "--max-hourly-usd", "15", "--max-total-usd", "200",
                "--planned-hours", "5",
            )
        self.assertEqual(code2, 0, err2)
        self.assertIn("120.00", err2)
        self.assertIn("50.00", err2)
        self.assertIn("18.00", err2)
        self.assertIn("PASS", err2)
        self.assertTrue(json.loads(out2)["created"])

    def test_credit_gate_always_runs_on_create_and_fails_closed_when_credit_unreadable(self) -> None:
        # Plain create (no --check-credit, no --planned-hours) must STILL check credit and fail closed.
        cli_unreadable = FakeVastCli(offers=[valid_offer()], credit=None)
        with self.patch_cli(cli_unreadable):
            code, out, err = self.run_cli(
                "create", "--config", str(self.config_path),
                "--offer-id", "912345", "--acknowledge-manual-runtime",
            )
        self.assertEqual(code, 2)
        self.assertEqual(out, "")
        self.assertIn("credit", err.lower())
        self.assertFalse(any(c[1:3] == ["create", "instance"] for c in cli_unreadable.calls))
        self.assertFalse(self.default_state.exists())

        # Default offer is $1.25/h * 12h = $15.00 projected; $10 credit (usable $8.50) must FAIL.
        cli_low = FakeVastCli(offers=[valid_offer()], credit=10.0)
        with self.patch_cli(cli_low):
            code_low, _, err_low = self.run_cli(
                "create", "--config", str(self.config_path),
                "--offer-id", "912345", "--acknowledge-manual-runtime",
            )
        self.assertEqual(code_low, 2)
        self.assertIn("FAIL", err_low)
        self.assertFalse(any(c[1:3] == ["create", "instance"] for c in cli_low.calls))

        # Sufficient credit passes and prints PASS + reserve even without --check-credit.
        cli_ok = FakeVastCli(offers=[valid_offer()], credit=100.0)
        with self.patch_cli(cli_ok):
            code_ok, out_ok, err_ok = self.run_cli(
                "create", "--config", str(self.config_path),
                "--offer-id", "912345", "--acknowledge-manual-runtime",
            )
        self.assertEqual(code_ok, 0, err_ok)
        self.assertIn("PASS", err_ok)
        self.assertIn("15.00", err_ok)
        self.assertTrue(json.loads(out_ok)["created"])


if __name__ == "__main__":
    unittest.main()
