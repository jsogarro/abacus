from __future__ import annotations

import base64
import contextlib
import importlib.util
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest import mock


ROOT = Path(__file__).resolve().parents[2]
MODULE_PATH = ROOT / "scripts/vast/sync_access.py"
SPEC = importlib.util.spec_from_file_location("vast_sync_access", MODULE_PATH)
assert SPEC is not None and SPEC.loader is not None
vast_access = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(vast_access)


def ssh_ed25519(comment: str) -> str:
    algorithm = b"ssh-ed25519"
    public_bytes = hashlib.sha256(comment.encode("utf-8")).digest()
    blob = len(algorithm).to_bytes(4, "big") + algorithm + len(public_bytes).to_bytes(4, "big") + public_bytes
    return f"ssh-ed25519 {base64.b64encode(blob).decode('ascii')} {comment}"


def ssh_rsa(bits: int) -> str:
    def mpint(value: int) -> bytes:
        raw = value.to_bytes((value.bit_length() + 8) // 8, "big")
        return len(raw).to_bytes(4, "big") + raw

    algorithm = b"ssh-rsa"
    blob = len(algorithm).to_bytes(4, "big") + algorithm + mpint(65537) + mpint((1 << (bits - 1)) | 1)
    return f"ssh-rsa {base64.b64encode(blob).decode('ascii')} rsa-{bits}"


OPERATOR_KEY = ssh_ed25519("operator")
ALICE_KEY = ssh_ed25519("alice")
ALICE_OLD_KEY = ssh_ed25519("alice-old")
BOB_KEY = ssh_ed25519("bob")
CAROL_KEY = ssh_ed25519("carol")


def raw_config() -> dict[str, object]:
    return {
        "schema_version": 1,
        "connection": {
            "host": "192.0.2.10",
            "port": 2222,
            "ssh_user": "vast-admin",
            "identity_file": None,
            "known_hosts_file": None,
        },
        "operator": {"username": "abacus-operator", "public_key": OPERATOR_KEY},
        "members": [
            {"username": "alice", "public_key": ALICE_KEY, "enabled": True},
            {"username": "bob", "public_key": BOB_KEY, "enabled": False},
            {"username": "carol", "public_key": CAROL_KEY, "enabled": True},
        ],
        "paths": {"launcher": None, "outputs": None},
    }


def snapshot() -> dict[str, object]:
    return {
        "schema_version": 1,
        "host": "192.0.2.10",
        "accounts": {
            "abacus-operator": {
                "enabled": True,
                "managed": True,
                "managed_keys": [OPERATOR_KEY],
            },
            "alice": {"enabled": True, "managed": True, "managed_keys": [ALICE_OLD_KEY]},
            "bob": {"enabled": True, "managed": True, "managed_keys": [BOB_KEY]},
            "former": {"enabled": True, "managed": True, "managed_keys": [CAROL_KEY]},
        },
    }


def remote_source_for(state_dir: Path, source: str) -> str:
    return source.replace(
        'STATE_DIR = "/var/lib/abacus"',
        f"STATE_DIR = {json.dumps(str(state_dir))}",
    ).replace("ROOT_UID = 0", f"ROOT_UID = {os.getuid()}")


class ConfigTests(unittest.TestCase):
    def test_public_key_accepts_multiword_comment(self) -> None:
        key = ssh_ed25519("Alice work laptop")

        self.assertEqual(
            vast_access.validate_public_key(key, "test key"),
            " ".join(key.split()[:2]),
        )

    def test_private_and_malformed_public_keys_are_rejected(self) -> None:
        for key in ("-----BEGIN OPENSSH PRIVATE KEY-----", "ssh-ed25519 not-base64", "ssh-rsa " + base64.b64encode(b"x").decode()):
            with self.subTest(key=key), self.assertRaises(vast_access.AccessError):
                vast_access.validate_public_key(key, "test key")

    def test_rsa_keys_below_2048_bits_are_rejected(self) -> None:
        with self.assertRaisesRegex(vast_access.AccessError, "2048"):
            vast_access.validate_public_key(ssh_rsa(1024), "test key")
        key = ssh_rsa(2048)
        self.assertEqual(vast_access.validate_public_key(key, "test key"), " ".join(key.split()[:2]))

    def test_system_accounts_are_rejected_as_members(self) -> None:
        for name in ("root", "daemon"):
            config = raw_config()
            config["members"][0]["username"] = name  # type: ignore[index]
            with self.subTest(name=name), self.assertRaisesRegex(vast_access.AccessError, "safe non-system"):
                vast_access.validate_config(config)

    def test_unsafe_or_duplicate_users_and_keys_are_rejected(self) -> None:
        invalid_user = raw_config()
        invalid_user["members"][0]["username"] = "../../alice"  # type: ignore[index]
        with self.assertRaisesRegex(vast_access.AccessError, "safe non-system"):
            vast_access.validate_config(invalid_user)

        duplicate_user = raw_config()
        duplicate_user["members"][1]["username"] = "alice"  # type: ignore[index]
        with self.assertRaisesRegex(vast_access.AccessError, "duplicate team username"):
            vast_access.validate_config(duplicate_user)

        duplicate_key = raw_config()
        duplicate_key["members"][1]["public_key"] = ALICE_KEY  # type: ignore[index]
        with self.assertRaisesRegex(vast_access.AccessError, "assigned to more than one"):
            vast_access.validate_config(duplicate_key)

        same_key_different_comment = raw_config()
        same_key_different_comment["members"][0]["public_key"] = OPERATOR_KEY.rsplit(" ", 1)[0] + " renamed"  # type: ignore[index]
        with self.assertRaisesRegex(vast_access.AccessError, "assigned to more than one"):
            vast_access.validate_config(same_key_different_comment)

    def test_connection_rejects_shell_metacharacters_and_invalid_port(self) -> None:
        config = raw_config()
        config["connection"]["host"] = "vm.example.test; touch /tmp/pwned"  # type: ignore[index]
        with self.assertRaisesRegex(vast_access.AccessError, "DNS name or IP"):
            vast_access.validate_config(config)
        config = raw_config()
        config["connection"]["port"] = True  # type: ignore[index]
        with self.assertRaisesRegex(vast_access.AccessError, "integer from 1 to 65535"):
            vast_access.validate_config(config)

    def test_checked_in_example_contains_no_identity_or_guessed_paths(self) -> None:
        example = json.loads((ROOT / "infra/vast/team.example.json").read_text(encoding="utf-8"))
        self.assertIsNone(example["operator"]["username"])
        self.assertIsNone(example["operator"]["public_key"])
        self.assertEqual(example["members"], [])
        self.assertIsNone(example["paths"]["launcher"])
        self.assertIsNone(example["paths"]["outputs"])


class PlanningTests(unittest.TestCase):
    def setUp(self) -> None:
        self.config = vast_access.validate_config(raw_config())

    def test_plan_covers_add_remove_create_disable_and_operator_recovery(self) -> None:
        plan = vast_access.build_plan(self.config, snapshot())
        actions = {(item["action"], item["username"]) for item in plan["actions"]}
        self.assertIn(("add_key", "alice"), actions)
        self.assertIn(("remove_key", "alice"), actions)
        self.assertIn(("disable_account", "bob"), actions)
        self.assertIn(("remove_key", "bob"), actions)
        self.assertIn(("create_account", "carol"), actions)
        self.assertIn(("disable_account", "former"), actions)
        self.assertNotIn(("remove_key", "abacus-operator"), actions)
        self.assertIn("user home and output data", plan["preserves"])
        self.assertTrue(any("root-owned" in note for note in plan["notes"]))
        self.assertTrue(any("existing sessions" in note for note in plan["notes"]))
        self.assertEqual(plan["member_login_commands"]["alice"], "ssh -p 2222 alice@192.0.2.10")
        self.assertNotIn("bob", plan["member_login_commands"])
        self.assertFalse(any(item["action"] in {"delete_account", "delete_home"} for item in plan["actions"]))

    def test_plan_is_idempotent_after_target_state_matches(self) -> None:
        config = vast_access.validate_config(raw_config())
        config["members"] = [{
            "username": "alice",
            "public_key": vast_access.validate_public_key(ALICE_KEY, "test key"),
            "enabled": True,
        }]
        current = {
            "schema_version": 1,
            "host": "192.0.2.10",
            "accounts": {
                "abacus-operator": {"enabled": True, "managed": True, "managed_keys": [OPERATOR_KEY]},
                "alice": {"enabled": True, "managed": True, "managed_keys": [ALICE_KEY]},
            },
        }
        self.assertEqual(vast_access.build_plan(config, current)["actions"], [])

    def test_plan_formats_ipv6_login_command_without_brackets(self) -> None:
        config_value = raw_config()
        config_value["connection"]["host"] = "2001:db8::10"  # type: ignore[index]
        config = vast_access.validate_config(config_value)
        current = snapshot()
        current["host"] = "2001:db8::10"

        plan = vast_access.build_plan(config, current)

        self.assertEqual(
            plan["member_login_commands"]["alice"],
            "ssh -p 2222 alice@2001:db8::10",
        )

    def test_snapshot_from_another_host_and_unmanaged_account_conflicts_fail(self) -> None:
        other_host = snapshot()
        other_host["host"] = "198.51.100.20"
        with self.assertRaisesRegex(vast_access.AccessError, "host does not match"):
            vast_access.build_plan(self.config, other_host)

        unmanaged = snapshot()
        unmanaged["accounts"]["alice"]["managed"] = False  # type: ignore[index]
        with self.assertRaisesRegex(vast_access.AccessError, "refusing to take it over"):
            vast_access.build_plan(self.config, unmanaged)

    def test_remote_marker_merge_preserves_unmanaged_and_operator_recovery_keys(self) -> None:
        namespace: dict[str, object] = {}
        exec(vast_access.REMOTE_CORE, namespace)
        merge_block = namespace["merge_block"]
        existing = "command=\"backup\" ssh-ed25519 AAAA unmanaged\n"
        existing += vast_access.TEAM_BEGIN + "\n" + ALICE_OLD_KEY + "\n" + vast_access.TEAM_END + "\n"
        updated = merge_block(existing, vast_access.TEAM_BEGIN, vast_access.TEAM_END, [ALICE_KEY])  # type: ignore[operator]
        self.assertIn("command=\"backup\" ssh-ed25519 AAAA unmanaged", updated)
        self.assertIn(ALICE_KEY, updated)
        self.assertNotIn(ALICE_OLD_KEY, updated)

        recovery = merge_block(
            updated,
            vast_access.OPERATOR_BEGIN,
            vast_access.OPERATOR_END,
            [OPERATOR_KEY],
            append_existing=True,
        )  # type: ignore[operator]
        rotated = merge_block(
            recovery,
            vast_access.OPERATOR_BEGIN,
            vast_access.OPERATOR_END,
            [CAROL_KEY],
            append_existing=True,
        )  # type: ignore[operator]
        self.assertIn(OPERATOR_KEY, rotated)
        self.assertIn(CAROL_KEY, rotated)

    def test_remote_helper_never_deletes_accounts_or_adds_privileged_groups(self) -> None:
        self.assertNotIn("userdel", vast_access.REMOTE_CORE)
        self.assertNotIn("groupadd", vast_access.REMOTE_CORE)
        self.assertNotIn("docker", vast_access.REMOTE_CORE.lower())
        self.assertIn("usermod", vast_access.REMOTE_CORE)

    def test_remote_ledger_retains_disabled_former_accounts_for_restoration(self) -> None:
        namespace: dict[str, object] = {}
        exec(vast_access.REMOTE_CORE, namespace)
        ledger = namespace["managed_member_ledger"]
        self.assertEqual(ledger(["alice", "former"], ["alice"]), ["alice", "former"])  # type: ignore[operator]
        self.assertEqual(ledger(["alice", "former"], ["former", "new"]), ["alice", "former", "new"])  # type: ignore[operator]


class SSHContractTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary_directory.cleanup)
        root = Path(self.temporary_directory.name)
        identity = root / "id_ed25519"
        identity.write_text("fixture private key", encoding="utf-8")
        identity.chmod(0o600)
        known_hosts = root / "known_hosts"
        known_hosts.write_text("192.0.2.10 ssh-ed25519 AAAAfixture\n", encoding="utf-8")
        config_value = raw_config()
        config_value["connection"]["identity_file"] = str(identity)  # type: ignore[index]
        config_value["connection"]["known_hosts_file"] = str(known_hosts)  # type: ignore[index]
        self.config = vast_access.validate_config(config_value)

    def test_ssh_command_uses_argument_array_strict_host_key_and_bounded_runner(self) -> None:
        calls: list[tuple[list[str], dict[str, object]]] = []

        def runner(command: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
            calls.append((command, kwargs))
            return subprocess.CompletedProcess(command, 0, '{"schema_version":1,"accounts":{}}', "")

        response = vast_access.run_remote(self.config, {"mode": "snapshot"}, runner=runner)
        command, options = calls[0]
        self.assertEqual(response["host"], "192.0.2.10")
        self.assertIn("StrictHostKeyChecking=yes", command)
        self.assertIn("BatchMode=yes", command)
        self.assertIn("IdentitiesOnly=yes", command)
        self.assertTrue(any(value.startswith("UserKnownHostsFile=") for value in command))
        self.assertEqual(options["timeout"], vast_access.COMMAND_TIMEOUT_SECONDS)
        self.assertEqual(options["check"], False)
        self.assertEqual(options["input"], '{"mode": "snapshot"}')
        self.assertEqual(command[-1], vast_access.REMOTE_COMMAND)

    def test_ssh_command_formats_ipv6_literal_without_brackets(self) -> None:
        config = dict(self.config)
        config["connection"] = {**self.config["connection"], "host": "2001:db8::10"}

        command = vast_access.build_ssh_command(config)

        self.assertIn("vast-admin@2001:db8::10", command)
        self.assertNotIn("vast-admin@[2001:db8::10]", command)

    def test_ssh_identity_file_must_not_be_group_or_world_readable(self) -> None:
        identity = Path(self.config["connection"]["identity_file"])
        identity.chmod(0o644)
        with self.assertRaisesRegex(vast_access.AccessError, "permissions must exclude"):
            vast_access.build_ssh_command(self.config)

    def test_apply_requires_exact_host_confirmation_before_any_ssh_call(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            config_path = Path(temporary_directory) / "team.json"
            config_path.write_text(json.dumps(raw_config()), encoding="utf-8")
            calls: list[list[str]] = []

            def runner(command: list[str], **_: object) -> subprocess.CompletedProcess[str]:
                calls.append(command)
                return subprocess.CompletedProcess(command, 0, "{}", "")

            stderr = io.StringIO()
            with contextlib.redirect_stderr(stderr):
                status = vast_access.main(
                    ["--config", str(config_path), "--apply", "--confirm-host", "wrong.example"],
                    runner=runner,
                )
            self.assertEqual(status, 2)
            self.assertEqual(calls, [])
            self.assertIn("exactly match", stderr.getvalue())

    def test_live_apply_uses_mocked_snapshot_then_explicit_apply_payload(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            config_path = Path(temporary_directory) / "team.json"
            config_value = raw_config()
            config_value["connection"]["identity_file"] = self.config["connection"]["identity_file"]  # type: ignore[index]
            config_value["connection"]["known_hosts_file"] = self.config["connection"]["known_hosts_file"]  # type: ignore[index]
            config_path.write_text(json.dumps(config_value), encoding="utf-8")
            replies = iter((
                json.dumps({"schema_version": 1, "accounts": {}}),
                json.dumps({
                    "schema_version": 1,
                    "accounts": {
                        "abacus-operator": {"enabled": True, "managed": True, "managed_keys": [OPERATOR_KEY]},
                        "alice": {"enabled": True, "managed": True, "managed_keys": [ALICE_KEY]},
                        "carol": {"enabled": True, "managed": True, "managed_keys": [CAROL_KEY]},
                    },
                }),
            ))
            calls: list[tuple[list[str], dict[str, object]]] = []

            def runner(command: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
                calls.append((command, kwargs))
                return subprocess.CompletedProcess(command, 0, next(replies), "")

            stdout = io.StringIO()
            with contextlib.redirect_stdout(stdout):
                status = vast_access.main(
                    ["--config", str(config_path), "--apply", "--confirm-host", "192.0.2.10"],
                    runner=runner,
                )
            self.assertEqual(status, 0)
            self.assertEqual(len(calls), 2)
            self.assertEqual(json.loads(calls[0][1]["input"])["mode"], "snapshot")
            payload = json.loads(calls[1][1]["input"])
            self.assertEqual(payload["mode"], "apply")
            self.assertEqual(payload["operator"]["username"], "abacus-operator")
            self.assertIn('"applied": true', stdout.getvalue())

    def test_root_ssh_user_is_rejected(self) -> None:
        config = dict(self.config)
        config["connection"] = {**self.config["connection"], "ssh_user": "root"}
        with self.assertRaisesRegex(vast_access.AccessError, "non-root"):
            vast_access.build_ssh_command(config)

    def test_apply_step_gets_longer_timeout_and_partial_apply_message(self) -> None:
        seen: list[object] = []

        def timeout(command: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
            seen.append(kwargs["timeout"])
            raise subprocess.TimeoutExpired("ssh", kwargs["timeout"])  # type: ignore[arg-type]

        self.assertGreater(vast_access.APPLY_TIMEOUT_SECONDS, vast_access.COMMAND_TIMEOUT_SECONDS)
        with self.assertRaisesRegex(vast_access.AccessError, "partially applied.*re-run") as error:
            vast_access.run_remote(self.config, {"mode": "apply"}, runner=timeout)
        self.assertEqual(seen, [vast_access.APPLY_TIMEOUT_SECONDS])
        self.assertIn("timed out", str(error.exception))

        with self.assertRaises(vast_access.AccessError) as snapshot_error:
            vast_access.run_remote(self.config, {"mode": "snapshot"}, runner=timeout)
        self.assertEqual(seen[-1], vast_access.COMMAND_TIMEOUT_SECONDS)
        self.assertNotIn("partially", str(snapshot_error.exception))

    def test_apply_failing_to_converge_exits_with_status_2(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            config_path = Path(temporary_directory) / "team.json"
            config_value = raw_config()
            config_value["connection"]["identity_file"] = self.config["connection"]["identity_file"]  # type: ignore[index]
            config_value["connection"]["known_hosts_file"] = self.config["connection"]["known_hosts_file"]  # type: ignore[index]
            config_path.write_text(json.dumps(config_value), encoding="utf-8")
            replies = iter(json.dumps({"schema_version": 1, "accounts": {}}) for _ in range(2))

            def runner(command: list[str], **_: object) -> subprocess.CompletedProcess[str]:
                return subprocess.CompletedProcess(command, 0, next(replies), "")

            stderr = io.StringIO()
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(stderr):
                status = vast_access.main(
                    ["--config", str(config_path), "--apply", "--confirm-host", "192.0.2.10"],
                    runner=runner,
                )
            self.assertEqual(status, 2)
            self.assertIn("without satisfying", stderr.getvalue())

    def test_timeout_and_remote_failure_are_sanitized(self) -> None:
        def timeout(*_: object, **__: object) -> subprocess.CompletedProcess[str]:
            raise subprocess.TimeoutExpired("ssh", vast_access.COMMAND_TIMEOUT_SECONDS)

        with self.assertRaisesRegex(vast_access.AccessError, "failed or timed out"):
            vast_access.run_remote(self.config, {"mode": "snapshot"}, runner=timeout)

        def failed(command: list[str], **_: object) -> subprocess.CompletedProcess[str]:
            return subprocess.CompletedProcess(command, 255, "", "private-key-value")

        with self.assertRaisesRegex(vast_access.AccessError, "host reachability") as error:
            vast_access.run_remote(self.config, {"mode": "snapshot"}, runner=failed)
        self.assertNotIn("private-key-value", str(error.exception))

    def test_complete_remote_helper_reads_its_json_stdin_in_a_fresh_process(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            state_dir = Path(temporary_directory) / "state"
            helper = remote_source_for(state_dir, vast_access.REMOTE_HELPER)
            result = subprocess.run(
                [sys.executable, "-c", helper],
                input='{"mode":"snapshot","member_usernames":[],"operator_username":""}',
                capture_output=True,
                text=True,
                timeout=5,
                check=False,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(json.loads(result.stdout), {"schema_version": 1, "accounts": {}})


class RemoteApplyTests(unittest.TestCase):
    def namespace(self, existing: set[str]) -> dict[str, object]:
        namespace: dict[str, object] = {}
        exec(vast_access.REMOTE_CORE, namespace)
        namespace["account"] = lambda name: object() if name in existing else None
        namespace["ensure_account"] = lambda _name: None
        namespace["set_account_enabled"] = lambda _name: None
        namespace["disable_account"] = lambda _name: None
        namespace["save_state"] = lambda _state, _fd: None
        namespace["snapshot"] = lambda _state, _requested: {"schema_version": 1, "accounts": {}}
        self.blocks: list[tuple[str, bool]] = []
        namespace["set_block"] = lambda name, _b, _e, _keys, append_existing=False: self.blocks.append((name, append_existing))
        return namespace

    def payload(self) -> dict[str, object]:
        return {
            "operator": {"username": "abacus-operator", "public_key": OPERATOR_KEY},
            "members": [{"username": "alice", "public_key": ALICE_KEY, "enabled": True}],
        }

    def test_apply_refuses_existing_account_missing_from_ledger(self) -> None:
        namespace = self.namespace({"alice"})
        state = {"operator_username": "abacus-operator", "managed_members": []}
        with self.assertRaisesRegex(ValueError, "untracked account"):
            namespace["apply"](self.payload(), state, 0)  # type: ignore[operator]
        self.assertEqual(self.blocks, [])

    def test_apply_retains_operator_recovery_keys_and_replaces_member_keys(self) -> None:
        namespace = self.namespace(set())
        state: dict[str, object] = {}
        namespace["apply"](self.payload(), state, 0)  # type: ignore[operator]
        self.assertEqual(self.blocks, [("abacus-operator", True), ("alice", False)])
        self.assertEqual(state["managed_members"], ["alice"])

    def test_secure_home_makes_home_root_owned_without_a_writable_window(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            info = SimpleNamespace(pw_dir=temporary_directory, pw_uid=os.getuid())
            namespace: dict[str, object] = {}
            exec(vast_access.REMOTE_CORE, namespace)
            manager = mock.Mock()
            with mock.patch("os.fchown", manager.fchown), mock.patch("os.fchmod", manager.fchmod):
                fd = namespace["secure_home"](info)  # type: ignore[operator]
            os.close(fd)
            self.assertEqual(
                manager.mock_calls,
                [mock.call.fchmod(fd, 0o555), mock.call.fchown(fd, 0, 0), mock.call.fchmod(fd, 0o755)],
            )


class RemoteSecurityTests(unittest.TestCase):
    def test_expired_account_is_disabled_even_when_shell_and_unmanaged_key_remain(self) -> None:
        namespace: dict[str, object] = {}
        exec(vast_access.REMOTE_CORE, namespace)
        shadow_expiry = namespace["shadow_expiry"]
        account_enabled = namespace["account_enabled"]
        expiry = shadow_expiry(
            "alice",
            "alice:!:20000:0:99999:7::1:\noperator:!:20000:0:99999:7:::\n",
        )  # type: ignore[operator]
        self.assertEqual(expiry, 1)
        self.assertFalse(account_enabled("/bin/bash", expiry, today=20000))  # type: ignore[operator]
        self.assertFalse(account_enabled("/usr/sbin/nologin", 30000, today=20000))  # type: ignore[operator]
        self.assertTrue(account_enabled("/bin/bash", -1, today=20000))  # type: ignore[operator]
        self.assertTrue(account_enabled("/bin/bash", 30000, today=20000))  # type: ignore[operator]
        with self.assertRaisesRegex(ValueError, "expiration could not be verified"):
            shadow_expiry(  # type: ignore[operator]
                "alice",
                "alice:!:20000:0:99999:7::1:\nalice:!:20000:0:99999:7::1:\n",
            )

    def test_enable_and_disable_clear_or_set_account_expiry(self) -> None:
        namespace: dict[str, object] = {}
        exec(vast_access.REMOTE_CORE, namespace)
        calls: list[list[str]] = []
        namespace["run"] = calls.append
        namespace["set_account_enabled"]("alice")  # type: ignore[operator]
        namespace["disable_account"]("alice")  # type: ignore[operator]
        self.assertEqual(
            calls,
            [
                ["usermod", "--expiredate", "", "--shell", "/bin/bash", "--unlock", "alice"],
                ["usermod", "--expiredate", "1", "--lock", "--shell", "/usr/sbin/nologin", "alice"],
            ],
        )

    def test_authorized_keys_publication_uses_descriptors_and_preserves_unmanaged_keys(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            home = Path(temporary_directory) / "home"
            ssh_dir = home / ".ssh"
            ssh_dir.mkdir(parents=True, mode=0o700)
            authorized_keys = ssh_dir / "authorized_keys"
            authorized_keys.write_text(
                "ssh-ed25519 AAAA unmanaged\n"
                + vast_access.TEAM_BEGIN + "\n"
                + ALICE_OLD_KEY + "\n"
                + vast_access.TEAM_END + "\n",
                encoding="utf-8",
            )
            authorized_keys.chmod(0o600)
            info = SimpleNamespace(
                pw_dir=str(home),
                pw_uid=os.getuid(),
                pw_gid=os.getgid(),
                pw_name="alice",
                pw_shell="/bin/bash",
            )
            namespace: dict[str, object] = {}
            exec(vast_access.REMOTE_CORE, namespace)
            namespace["ensure_account"] = lambda _username: info
            with mock.patch("os.fchown") as fchown:
                namespace["set_block"]("alice", vast_access.TEAM_BEGIN, vast_access.TEAM_END, [ALICE_KEY])  # type: ignore[operator]
            contents = authorized_keys.read_text(encoding="utf-8")
            self.assertIn("ssh-ed25519 AAAA unmanaged", contents)
            self.assertIn(ALICE_KEY, contents)
            self.assertNotIn(ALICE_OLD_KEY, contents)
            self.assertEqual(authorized_keys.stat().st_mode & 0o777, 0o644)
            self.assertEqual(ssh_dir.stat().st_mode & 0o777, 0o755)
            self.assertEqual(home.stat().st_mode & 0o777, 0o755)
            self.assertTrue(all(call.args[1:] == (0, 0) for call in fchown.call_args_list))
        self.assertNotIn("os.chown(", vast_access.REMOTE_CORE)
        self.assertNotIn("os.chmod(", vast_access.REMOTE_CORE)
        self.assertIn(
            'os.replace(temporary_name, "authorized_keys", src_dir_fd=ssh_fd, dst_dir_fd=ssh_fd)',
            vast_access.REMOTE_CORE,
        )

    def test_authorized_keys_sync_rejects_symlink_ssh_directory(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            home = root / "home"
            home.mkdir()
            outside = root / "outside"
            outside.mkdir()
            sentinel = outside / "authorized_keys"
            sentinel.write_text("keep this file\n", encoding="utf-8")
            (home / ".ssh").symlink_to(outside, target_is_directory=True)
            info = SimpleNamespace(pw_dir=str(home), pw_uid=os.getuid(), pw_gid=os.getgid())
            namespace: dict[str, object] = {}
            exec(vast_access.REMOTE_CORE, namespace)
            namespace["ensure_account"] = lambda _username: info
            with mock.patch("os.fchown"):
                with self.assertRaises(OSError):
                    namespace["set_block"]("alice", vast_access.TEAM_BEGIN, vast_access.TEAM_END, [ALICE_KEY])  # type: ignore[operator]
            self.assertEqual(sentinel.read_text(encoding="utf-8"), "keep this file\n")

    def test_authorized_keys_sync_rejects_a_fifo_without_waiting_for_a_writer(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            home = Path(temporary_directory) / "home"
            ssh_dir = home / ".ssh"
            ssh_dir.mkdir(parents=True, mode=0o700)
            os.mkfifo(ssh_dir / "authorized_keys")
            info = SimpleNamespace(pw_dir=str(home), pw_uid=os.getuid(), pw_gid=os.getgid())
            namespace: dict[str, object] = {}
            exec(vast_access.REMOTE_CORE, namespace)
            namespace["ensure_account"] = lambda _username: info
            with mock.patch("os.fchown"):
                with self.assertRaisesRegex(ValueError, "safe regular file"):
                    namespace["set_block"]("alice", vast_access.TEAM_BEGIN, vast_access.TEAM_END, [ALICE_KEY])  # type: ignore[operator]

    def test_remote_state_operations_wait_for_the_host_lock(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            state_dir = Path(temporary_directory) / "state"
            core = remote_source_for(state_dir, vast_access.REMOTE_CORE)
            helper = remote_source_for(state_dir, vast_access.REMOTE_HELPER)
            lock_holder = core + (
                "\ndirectory_fd = open_state_directory()\n"
                "lock_fd = open_state_lock(directory_fd)\n"
                "fcntl.flock(lock_fd, fcntl.LOCK_EX)\n"
                "print('locked', flush=True)\n"
                "sys.stdin.readline()\n"
                "os.close(lock_fd)\n"
                "os.close(directory_fd)\n"
            )
            holder = subprocess.Popen(
                [sys.executable, "-c", lock_holder],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )
            self.assertIsNotNone(holder.stdout)
            self.assertEqual(holder.stdout.readline(), "locked\n")
            reader = subprocess.Popen(
                [sys.executable, "-c", helper],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )
            self.assertIsNotNone(reader.stdin)
            reader.stdin.write('{"mode":"snapshot","member_usernames":[],"operator_username":""}')
            reader.stdin.close()
            reader.stdin = None
            time.sleep(0.15)
            self.assertIsNone(reader.poll(), "snapshot returned while another remote operation held the lock")
            self.assertIsNotNone(holder.stdin)
            holder.stdin.write("\n")
            holder.stdin.close()
            holder.stdin = None
            holder_stdout, holder_stderr = holder.communicate(timeout=5)
            result_stdout, result_stderr = reader.communicate(timeout=5)
            self.assertEqual(holder.returncode, 0, holder_stderr)
            self.assertEqual(reader.returncode, 0, result_stderr)
            self.assertEqual(json.loads(result_stdout), {"schema_version": 1, "accounts": {}})

    def test_remote_state_is_atomically_saved_with_private_permissions(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            state_dir = Path(temporary_directory) / "state"
            source = remote_source_for(state_dir, vast_access.REMOTE_CORE) + (
                "\nos.fchown = lambda *_args: None\n"
                "\ndirectory_fd = open_state_directory()\n"
                "lock_fd = open_state_lock(directory_fd)\n"
                "fcntl.flock(lock_fd, fcntl.LOCK_EX)\n"
                "state = {'operator_username': 'abacus_operator', 'managed_members': ['alice']}\n"
                "save_state(state, directory_fd)\n"
                "print(json.dumps(load_state(directory_fd), sort_keys=True))\n"
                "os.close(lock_fd)\n"
                "os.close(directory_fd)\n"
            )
            result = subprocess.run(
                [sys.executable, "-c", source],
                capture_output=True,
                text=True,
                timeout=5,
                check=False,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(
                json.loads(result.stdout),
                {"managed_members": ["alice"], "operator_username": "abacus_operator"},
            )
            self.assertEqual((state_dir / "team-access.json").stat().st_mode & 0o777, 0o600)
            self.assertEqual(list(state_dir.glob(".team-access.*")), [])


if __name__ == "__main__":
    unittest.main()
