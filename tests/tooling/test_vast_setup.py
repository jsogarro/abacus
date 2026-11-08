from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[2]
SETUP_SCRIPT = ROOT / "scripts/vast/setup.sh"
RUNTIME_LOCK = ROOT / "infra/vast/requirements-gpu.lock"
INSTANCE_EXAMPLE = ROOT / "infra/vast/instance.example.json"


def run_shell(body: str, *arguments: str, env: dict[str, str] | None = None) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["bash", "-c", 'source "$1"; shift; ' + body, "vast-setup-test", str(SETUP_SCRIPT), *arguments],
        check=False,
        capture_output=True,
        text=True,
        env=env,
    )


class VastSetupTests(unittest.TestCase):
    def test_config_pins_the_checked_gpu_runtime_lock(self) -> None:
        config = json.loads(INSTANCE_EXAMPLE.read_text(encoding="utf-8"))
        lock_digest = hashlib.sha256(RUNTIME_LOCK.read_bytes()).hexdigest()

        self.assertEqual(config["runtime_lock_sha256"], lock_digest)
        self.assertEqual(config["template"]["hash"], "2c18cabd8f2f0525c2ff8446f5d4e063")
        self.assertEqual(config["rental"], {
            "type": "on-demand",
            "max_hourly_usd": 1.0,
            "max_total_usd": 100.0,
            "max_runtime_hours": 6,
        })
        self.assertEqual(config["operator_ssh_key_fingerprint"], None)
        self.assertEqual(config["source_sha"], None)
        self.assertIn("torch==2.8.0+cu128", RUNTIME_LOCK.read_text(encoding="utf-8"))
        self.assertIn("torch-geometric==2.6.1", RUNTIME_LOCK.read_text(encoding="utf-8"))
        self.assertIn("pydantic==2.13.5", RUNTIME_LOCK.read_text(encoding="utf-8"))

    def test_platform_gate_accepts_ubuntu_2204_and_fails_closed_otherwise(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            release_file = Path(temporary_directory) / "os-release"
            release_file.write_text('ID="ubuntu"\nVERSION_ID="22.04"\n', encoding="utf-8")
            accepted = run_shell('check_os_release_file "$1"', str(release_file))
            self.assertEqual(accepted.returncode, 0, accepted.stderr)

            release_file.write_text('ID="debian"\nVERSION_ID="12"\n', encoding="utf-8")
            rejected = run_shell('check_os_release_file "$1"', str(release_file))
            self.assertNotEqual(rejected.returncode, 0)
            self.assertIn("expected Ubuntu 22.04", rejected.stderr)

    def test_gpu_gate_checks_card_count_and_cuda_128_driver_floor(self) -> None:
        accepted = run_shell(
            'check_nvidia_inventory RTX_5090 1 570.26 "$1"',
            "NVIDIA GeForce RTX 5090, 570.26.03",
        )
        self.assertEqual(accepted.returncode, 0, accepted.stderr)

        for inventory in (
            "NVIDIA GeForce RTX 5090, 570.25.99",
            "NVIDIA GeForce RTX 4090, 570.26.03",
            "NVIDIA GeForce RTX 5090, 570.26.03\nNVIDIA GeForce RTX 5090, 570.26.03",
        ):
            with self.subTest(inventory=inventory):
                rejected = run_shell(
                    'check_nvidia_inventory RTX_5090 1 570.26 "$1"', inventory
                )
                self.assertNotEqual(rejected.returncode, 0)

    def test_config_parser_reads_and_validates_runtime_lock_digest(self) -> None:
        lock_digest = hashlib.sha256(RUNTIME_LOCK.read_bytes()).hexdigest()
        valid_values = f"{'a' * 40}|abacus-gpu-runtime|RTX_5090|1|{lock_digest}"
        parsed = run_shell(
            'parse_config_values "$1"; printf "%s\\n" "$RUNTIME_LOCK_SHA256"',
            valid_values,
        )
        self.assertEqual(parsed.returncode, 0, parsed.stderr)
        self.assertEqual(parsed.stdout.strip(), lock_digest)

        invalid_values = f"{'a' * 40}|abacus-gpu-runtime|RTX_5090|1|not-a-sha256"
        rejected = run_shell('parse_config_values "$1"', invalid_values)
        self.assertNotEqual(rejected.returncode, 0)

    def test_config_resolution_rejects_traversal_and_symlinked_parent_escape(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            temporary_root = Path(temporary_directory)
            repository = temporary_root / "repo"
            config_directory = repository / "infra" / "vast"
            config_directory.mkdir(parents=True)
            config_path = config_directory / "instance.json"
            config_path.write_text("{}\n", encoding="utf-8")
            outside_config = temporary_root / "outside.json"
            outside_config.write_text("do not read\n", encoding="utf-8")

            accepted = run_shell(
                'resolve_private_config "$1" "$2"; '
                'printf "%s|%s\\n" "$RESOLVED_CONFIG_PATH" "$RESOLVED_CONFIG_RELATIVE"',
                str(repository),
                "infra/vast/instance.json",
            )
            self.assertEqual(accepted.returncode, 0, accepted.stderr)
            self.assertEqual(
                accepted.stdout.strip(),
                f"{config_path.resolve()}|infra/vast/instance.json",
            )

            traversal = run_shell(
                'resolve_private_config "$1" "$2"',
                str(repository),
                "../outside.json",
            )
            self.assertNotEqual(traversal.returncode, 0)
            self.assertIn("parent-directory traversal", traversal.stderr)

            symlinked_parent = temporary_root / "symlinked-repo"
            (symlinked_parent / "infra").mkdir(parents=True)
            outside_directory = temporary_root / "external-configs"
            outside_directory.mkdir()
            (outside_directory / "instance.json").write_text("external\n", encoding="utf-8")
            (symlinked_parent / "infra" / "vast").symlink_to(outside_directory)
            symlink_escape = run_shell(
                'resolve_private_config "$1" "$2"',
                str(symlinked_parent),
                "infra/vast/instance.json",
            )
            self.assertNotEqual(symlink_escape.returncode, 0)
            self.assertIn("below the real Abacus worktree", symlink_escape.stderr)

    def test_pre_pull_config_reader_extracts_hardware_and_hash_fields(self) -> None:
        config = {
            "source_sha": "a" * 40,
            "runtime_name": "abacus-gpu-runtime",
            "runtime_lock_sha256": "b" * 64,
            "requirements": {"gpu_name": "RTX_5090", "num_gpus": 1},
        }
        with tempfile.TemporaryDirectory() as temporary_directory:
            config_path = Path(temporary_directory) / "instance.json"
            config_path.write_text(json.dumps(config), encoding="utf-8")
            parsed = run_shell(
                'load_config_fields_for_preflight "$1"; '
                'printf "%s|%s|%s|%s|%s\\n" "$SOURCE_SHA" "$RUNTIME_NAME" '
                '"$GPU_NAME" "$GPU_COUNT" "$RUNTIME_LOCK_SHA256"',
                str(config_path),
            )
            self.assertEqual(parsed.returncode, 0, parsed.stderr)
            self.assertEqual(
                parsed.stdout.strip(),
                "a" * 40 + "|abacus-gpu-runtime|RTX_5090|1|" + "b" * 64,
            )

            config["requirements"]["num_gpus"] = True
            config_path.write_text(json.dumps(config), encoding="utf-8")
            rejected = run_shell('load_config_fields_for_preflight "$1"', str(config_path))
            self.assertNotEqual(rejected.returncode, 0)

    def test_runtime_lock_verification_checks_digest_and_required_torch_pins(self) -> None:
        lock_digest = hashlib.sha256(RUNTIME_LOCK.read_bytes()).hexdigest()
        accepted = run_shell(
            'verify_runtime_lock "$1" "$2"', str(RUNTIME_LOCK), lock_digest
        )
        self.assertEqual(accepted.returncode, 0, accepted.stderr)

        rejected = run_shell(
            'verify_runtime_lock "$1" "$2"', str(RUNTIME_LOCK), "0" * 64
        )
        self.assertNotEqual(rejected.returncode, 0)

        with tempfile.TemporaryDirectory() as temporary_directory:
            incomplete_lock = Path(temporary_directory) / "requirements-gpu.lock"
            incomplete_lock.write_text(
                "torch==2.8.0+cu128\ntorch-geometric==2.6.1\n",
                encoding="utf-8",
            )
            rejected = run_shell(
                'verify_runtime_lock "$1" "$2"',
                str(incomplete_lock),
                hashlib.sha256(incomplete_lock.read_bytes()).hexdigest(),
            )
            self.assertNotEqual(rejected.returncode, 0)

            incomplete_lock.write_text(
                "torch==2.8.0+cu128\n"
                "torch-geometric==2.6.1\n"
                "pydantic==2.13.4\n",
                encoding="utf-8",
            )
            rejected = run_shell(
                'verify_runtime_lock "$1" "$2"',
                str(incomplete_lock),
                hashlib.sha256(incomplete_lock.read_bytes()).hexdigest(),
            )
            self.assertNotEqual(rejected.returncode, 0)

    def test_missing_base_image_pulls_the_exact_digest(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            bin_directory = Path(temporary_directory) / "bin"
            bin_directory.mkdir()
            log_file = Path(temporary_directory) / "docker-calls.txt"
            fake_docker = bin_directory / "docker"
            fake_docker.write_text(
                "#!/bin/sh\n"
                f"printf '%s\\n' \"$*\" >> {str(log_file)!r}\n"
                "if [ \"$1\" = image ] && [ \"$2\" = inspect ]; then\n"
                "  [ \"$(grep -c '^image inspect' \"$ABACUS_DOCKER_CALLS\")\" -ge 2 ]\n"
                "  exit $?\n"
                "fi\n"
                "if [ \"$1\" = pull ]; then exit 0; fi\n"
                "exit 2\n",
                encoding="utf-8",
            )
            fake_docker.chmod(0o755)
            environment = os.environ.copy()
            environment["PATH"] = f"{bin_directory}:{environment['PATH']}"
            environment["ABACUS_DOCKER_CALLS"] = str(log_file)
            image = "python:3.12.8-slim-bookworm@sha256:" + "a" * 64

            result = run_shell('ensure_base_image "$1"', image, env=environment)

            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(
                log_file.read_text(encoding="utf-8").splitlines(),
                [f"image inspect {image}", f"pull {image}", f"image inspect {image}"],
            )

    def test_runtime_image_template_keeps_hash_and_binary_guards(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            dockerfile = Path(temporary_directory) / "Dockerfile"
            image = "python:3.12.8-slim-bookworm@sha256:" + "a" * 64
            result = run_shell(
                'render_runtime_dockerfile "$1" "$2"', str(dockerfile), image
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            rendered = dockerfile.read_text(encoding="utf-8")

        self.assertIn(f"FROM {image}", rendered)
        self.assertIn("--require-hashes", rendered)
        self.assertIn("--only-binary=:all:", rendered)
        self.assertIn("https://download.pytorch.org/whl/cu128", rendered)
        self.assertIn(
            'RUN echo /work/src > "$(python -c \'import sysconfig; '
            'print(sysconfig.get_paths()["purelib"])\')/abacus-work-src.pth"',
            rendered,
        )
        self.assertNotIn("apt-get", rendered)
        self.assertNotIn("nvidia-driver", rendered)

    def test_runtime_probe_accepts_only_pinned_versions(self) -> None:
        accepted = run_shell(
            'parse_runtime_probe "$1"; '
            'printf "%s|%s|%s|%s\\n" "$PYTHON_VERSION" "$PYTORCH_VERSION" '
            '"$CUDA_VERSION" "$ABACUS_CORE_IMPORT_PATH"',
            "3.12.8|2.8.0+cu128|12.8|/work/src/abacus_core/__init__.py",
        )
        self.assertEqual(accepted.returncode, 0, accepted.stderr)
        self.assertEqual(
            accepted.stdout.strip(),
            "3.12.8|2.8.0+cu128|12.8|/work/src/abacus_core/__init__.py",
        )

        rejected = run_shell(
            'parse_runtime_probe "$1"',
            "3.12.8|2.8.0|12.8|/work/src/abacus_core/__init__.py",
        )
        self.assertNotEqual(rejected.returncode, 0)

    def test_import_smoke_probe_uses_readonly_staged_source_mount(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            temporary_root = Path(temporary_directory)
            bin_directory = temporary_root / "bin"
            bin_directory.mkdir()
            argument_file = temporary_root / "docker-arguments.bin"
            fake_docker = bin_directory / "docker"
            fake_docker.write_text(
                "#!/bin/sh\n"
                "printf '%s\\0' \"$@\" > \"$ABACUS_DOCKER_ARGUMENTS\"\n"
                "printf '%s\\n' '3.12.8|2.8.0+cu128|12.8|/work/src/abacus_core/__init__.py'\n",
                encoding="utf-8",
            )
            fake_docker.chmod(0o755)
            environment = os.environ.copy()
            environment["PATH"] = f"{bin_directory}:{environment['PATH']}"
            environment["ABACUS_DOCKER_ARGUMENTS"] = str(argument_file)
            source_snapshot = temporary_root / "releases" / ("a" * 40)
            (source_snapshot / "src" / "abacus_core").mkdir(parents=True)
            image = "abacus-gpu:fixture"

            result = run_shell(
                'run_runtime_probe "$1" "$2"',
                image,
                str(source_snapshot),
                env=environment,
            )

            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(
                result.stdout.strip(),
                "3.12.8|2.8.0+cu128|12.8|/work/src/abacus_core/__init__.py",
            )
            arguments = [item.decode() for item in argument_file.read_bytes().split(b"\0")[:-1]]
            self.assertIn("--network", arguments)
            self.assertIn("none", arguments)
            mount_index = arguments.index("--mount")
            self.assertEqual(
                arguments[mount_index + 1],
                f"type=bind,source={source_snapshot},target=/work,readonly",
            )
            self.assertEqual(arguments[arguments.index("--workdir") + 1], "/work")
            # The probe imports code from the staged source, so it runs unprivileged and read-only.
            self.assertEqual(arguments[arguments.index("--cap-drop") + 1], "ALL")
            self.assertEqual(arguments[arguments.index("--security-opt") + 1], "no-new-privileges")
            self.assertIn("--read-only", arguments)
            self.assertEqual(arguments[arguments.index("--tmpfs") + 1], "/tmp")
            self.assertEqual(arguments[arguments.index("--user") + 1], f"{os.getuid()}:{os.getgid()}")
            self.assertIn("HOME=/tmp", arguments)
            probe_code = arguments[arguments.index("-c") + 1]
            self.assertIn("import abacus_core", probe_code)
            self.assertIn("import abacus_core.materialize", probe_code)
            self.assertIn("Path(abacus_core.__file__).resolve()", probe_code)
            self.assertIn('source_import_path == sys.argv[4]', probe_code)

    def test_runtime_manifest_records_name_and_is_idempotent(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            (root / "provenance").mkdir()
            arguments = (
                str(root),
                "a" * 40,
                "b" * 64,
                "python:3.12.8-slim-bookworm@sha256:" + "c" * 64,
                "NVIDIA GeForce RTX 5090",
                "570.26.03",
                "abacus-gpu:fixture",
                "sha256:" + "d" * 64,
                "abacus-gpu-runtime",
                "3.12.8|2.8.0+cu128|12.8|/work/src/abacus_core/__init__.py",
            )
            result = run_shell(
                'first=$(write_runtime_manifest "$@"); '
                'second=$(write_runtime_manifest "$@"); '
                '[[ "$first" == "$second" ]]',
                *arguments,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            manifests = list((root / "provenance").glob("runtime-*.json"))
            self.assertEqual(len(manifests), 1)
            manifest = json.loads(manifests[0].read_text(encoding="utf-8"))
            self.assertEqual(manifest["runtime_name"], "abacus-gpu-runtime")
            self.assertEqual(
                manifest["abacus_core_import_path"],
                "/work/src/abacus_core/__init__.py",
            )
            self.assertEqual(manifest["gpu_device_probe"], "deferred_to_preflight")

    def _manifest_arguments(self, root: Path, *, driver: str = "570.26.03", image_id: str = "d") -> tuple[str, ...]:
        return (
            str(root), "a" * 40, "b" * 64, "python:3.12.8-slim-bookworm@sha256:" + "c" * 64,
            "NVIDIA GeForce RTX 5090", driver, "abacus-gpu:fixture", "sha256:" + image_id * 64,
            "abacus-gpu-runtime", "3.12.8|2.8.0+cu128|12.8|/work/src/abacus_core/__init__.py",
        )

    def _write_manifest(self, root: Path, **kwargs: str) -> subprocess.CompletedProcess[str]:
        return run_shell('write_runtime_manifest "$@"', *self._manifest_arguments(root, **kwargs))

    def _live_manifests(self, root: Path) -> dict[str, str]:
        return {
            path.name: json.loads(path.read_text(encoding="utf-8"))["runtime_image_id"]
            for path in (root / "provenance").glob("runtime-*.json")
        }

    def test_rebuilt_image_for_the_same_source_supersedes_the_old_manifest(self) -> None:
        # `docker image prune` loses the image; the rebuild has a new id. That used to fail
        # setup with "already exists with different contents" and leave a hand-delete as the fix.
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            (root / "provenance").mkdir()
            self.assertEqual(self._write_manifest(root).returncode, 0)

            rebuilt = self._write_manifest(root, image_id="e")

            self.assertEqual(rebuilt.returncode, 0, rebuilt.stderr)
            self.assertEqual(list(self._live_manifests(root).values()), ["sha256:" + "e" * 64])
            archived = list((root / "provenance" / "superseded").glob("runtime-*.json.*"))
            self.assertEqual(len(archived), 1)
            self.assertIn("sha256:" + "d" * 64, archived[0].read_text(encoding="utf-8"))
            self.assertIn("superseded", rebuilt.stderr)

    def test_rebuild_plus_driver_change_leaves_exactly_one_pinned_image(self) -> None:
        # Two manifests with two image ids make serve_notebook refuse to run at all.
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            (root / "provenance").mkdir()
            self._write_manifest(root, driver="570.26.03")

            result = self._write_manifest(root, driver="575.51.03", image_id="e")

            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(list(self._live_manifests(root).values()), ["sha256:" + "e" * 64])

    def test_driver_change_without_a_rebuild_keeps_both_manifests(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            (root / "provenance").mkdir()
            self._write_manifest(root, driver="570.26.03")

            result = self._write_manifest(root, driver="575.51.03")

            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(len(self._live_manifests(root)), 2)
            self.assertEqual(len(set(self._live_manifests(root).values())), 1)
            self.assertFalse((root / "provenance" / "superseded").exists())

    def test_same_image_with_a_different_manifest_still_fails_with_recovery_steps(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            (root / "provenance").mkdir()
            self._write_manifest(root)
            path = next((root / "provenance").glob("runtime-*.json"))
            path.write_text(path.read_text(encoding="utf-8").replace("2.8.0+cu128", "2.7.0+cu126"), encoding="utf-8")

            result = self._write_manifest(root)

            self.assertNotEqual(result.returncode, 0)
            self.assertIn("different contents", result.stderr)
            self.assertIn(str(path), result.stderr)
            self.assertIn("superseded", result.stderr)  # where to move it, then rerun setup
            self.assertIn("2.7.0+cu126", path.read_text(encoding="utf-8"))  # never rewritten in place

    def _build_in_errexit_free_context(self, root: Path, lock_file: Path, docker_body: str) -> tuple[subprocess.CompletedProcess[str], list[str]]:
        # setup.sh calls build_runtime_image as `... || return 1`, where `set -e` is off, so each
        # step inside must report its own failure instead of relying on errexit.
        bin_directory = root / "bin"
        bin_directory.mkdir()
        log = root / "docker.log"
        fake = bin_directory / "docker"
        fake.write_text(f'#!/bin/sh\nprintf \'%s\\n\' "$*" >> "{log}"\n{docker_body}\n', encoding="utf-8")
        fake.chmod(0o755)
        (root / "release").mkdir()
        environment = {**os.environ, "PATH": f"{bin_directory}:{os.environ['PATH']}"}
        result = run_shell(
            'if build_runtime_image "$@"; then echo REPORTED_SUCCESS; fi',
            str(root), str(lock_file), "a" * 40, "b" * 64,
            "python:3.12.8-slim-bookworm@sha256:" + "c" * 64, str(root / "release"),
            env=environment,
        )
        return result, log.read_text(encoding="utf-8").splitlines() if log.exists() else []

    def test_a_failed_docker_build_is_reported_as_a_build_failure_and_nothing_runs(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            lock_file = root / "requirements-gpu.lock"
            lock_file.write_text("torch==2.8.0\n", encoding="utf-8")

            result, calls = self._build_in_errexit_free_context(
                root, lock_file, '[ "$1" = image ] && exit 1\n[ "$1" = build ] && exit 1\nexit 0'
            )

            self.assertNotIn("REPORTED_SUCCESS", result.stdout)
            self.assertIn("docker build failed", result.stderr)
            self.assertNotIn("probe", result.stderr)  # not misreported as a failed probe
            self.assertFalse([call for call in calls if call.startswith("run")], calls)

    def test_a_missing_lock_file_stops_the_build_before_docker_is_called(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)

            result, calls = self._build_in_errexit_free_context(root, root / "absent.lock", "exit 0")

            self.assertNotIn("REPORTED_SUCCESS", result.stdout)
            self.assertIn("could not copy the runtime lock", result.stderr)
            self.assertEqual(calls, [])

    def test_runtime_manifest_fails_when_temporary_file_cannot_be_created(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            (root / "provenance").mkdir()
            arguments = (
                str(root),
                "a" * 40,
                "b" * 64,
                "python:3.12.8-slim-bookworm@sha256:" + "c" * 64,
                "NVIDIA GeForce RTX 5090",
                "570.26.03",
                "abacus-gpu:fixture",
                "sha256:" + "d" * 64,
                "abacus-gpu-runtime",
                "3.12.8|2.8.0+cu128|12.8|/work/src/abacus_core/__init__.py",
            )

            result = run_shell(
                'mktemp() { return 1; }; '
                'if write_runtime_manifest "$@"; then exit 9; else exit 0; fi',
                *arguments,
            )

            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("could not create temporary runtime provenance file", result.stderr)
            self.assertEqual(list((root / "provenance").glob("runtime-*.json")), [])

    def test_runtime_manifest_fails_when_temporary_file_cannot_be_written(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            provenance = root / "provenance"
            provenance.mkdir()
            arguments = (
                str(root),
                "a" * 40,
                "b" * 64,
                "python:3.12.8-slim-bookworm@sha256:" + "c" * 64,
                "NVIDIA GeForce RTX 5090",
                "570.26.03",
                "abacus-gpu:fixture",
                "sha256:" + "d" * 64,
                "abacus-gpu-runtime",
                "3.12.8|2.8.0+cu128|12.8|/work/src/abacus_core/__init__.py",
            )

            result = run_shell(
                'mktemp() { local path="${1/XXXXXX/blocked}"; '
                'ln -s /dev/full "$path"; printf "%s\\n" "$path"; }; '
                'if write_runtime_manifest "$@"; then exit 9; else exit 0; fi',
                *arguments,
            )

            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("could not write temporary runtime provenance file", result.stderr)
            self.assertEqual(list(provenance.glob("runtime-*.json")), [])
            self.assertEqual(list(provenance.glob(".runtime.*")), [])

    def test_runtime_manifest_fails_when_atomic_publish_fails(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            (root / "provenance").mkdir()
            arguments = (
                str(root),
                "a" * 40,
                "b" * 64,
                "python:3.12.8-slim-bookworm@sha256:" + "c" * 64,
                "NVIDIA GeForce RTX 5090",
                "570.26.03",
                "abacus-gpu:fixture",
                "sha256:" + "d" * 64,
                "abacus-gpu-runtime",
                "3.12.8|2.8.0+cu128|12.8|/work/src/abacus_core/__init__.py",
            )

            result = run_shell(
                'mv() { return 1; }; '
                'if write_runtime_manifest "$@"; then exit 9; else exit 0; fi',
                *arguments,
            )

            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("could not publish runtime provenance file", result.stderr)
            self.assertEqual(list((root / "provenance").glob("runtime-*.json")), [])
            self.assertEqual(list((root / "provenance").glob(".runtime.*")), [])

    def test_setup_keeps_previous_source_active_until_runtime_build_succeeds(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            old_sha = "a" * 40
            new_sha = "b" * 40
            old_release = root / "releases" / old_sha
            new_release = root / "releases" / new_sha
            old_release.mkdir(parents=True)
            new_release.mkdir(parents=True)
            (old_release / ".abacus-source-sha").write_text(old_sha, encoding="utf-8")
            (new_release / ".abacus-source-sha").write_text(new_sha, encoding="utf-8")
            old_release.chmod(0o500)
            new_release.chmod(0o500)
            (root / "shared").mkdir()
            (root / "shared" / "current").symlink_to(old_release)

            result = run_shell(
                'build_runtime_image() { return 1; }; '
                'write_runtime_manifest() { printf "unexpected manifest\\n" >&2; return 1; }; '
                'if complete_runtime_setup "$@"; then exit 9; else exit 0; fi',
                str(root),
                "requirements-gpu.lock",
                new_sha,
                "c" * 64,
                "python:3.12.8-slim-bookworm@sha256:" + "d" * 64,
                str(new_release),
                "RTX_5090",
                "570.26.03",
                "abacus-gpu-runtime",
            )

            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertNotIn("unexpected manifest", result.stderr)
            self.assertEqual((root / "shared" / "current").resolve(), old_release.resolve())

    def _run_main_with_shims(self, *, machine: str, uid: str) -> subprocess.CompletedProcess[str]:
        with tempfile.TemporaryDirectory() as temporary_directory:
            bin_directory = Path(temporary_directory) / "bin"
            bin_directory.mkdir()
            for name, output in (("uname", machine), ("id", uid)):
                shim = bin_directory / name
                shim.write_text(f"#!/bin/sh\nprintf '%s\\n' {output!r}\n", encoding="utf-8")
                shim.chmod(0o755)
            environment = os.environ.copy()
            environment["PATH"] = f"{bin_directory}:{environment['PATH']}"
            return run_shell(
                'resolve_private_config() { RESOLVED_CONFIG_PATH=/dev/null; RESOLVED_CONFIG_RELATIVE=x; }; '
                'read_pinned_python_base() { printf "base\\n"; }; '
                'check_os_release_file() { return 0; }; '
                'main --root "$1/data"',
                temporary_directory,
                env=environment,
            )

    def test_main_refuses_non_x86_64_hosts(self) -> None:
        result = self._run_main_with_shims(machine="aarch64", uid="1000")

        self.assertNotEqual(result.returncode, 0)
        self.assertIn("pinned for Linux x86_64; host architecture is aarch64", result.stderr)

    def test_main_refuses_to_run_as_root(self) -> None:
        result = self._run_main_with_shims(machine="x86_64", uid="0")

        self.assertNotEqual(result.returncode, 0)
        self.assertIn("run setup as the unprivileged operator account", result.stderr)

    def test_existing_writable_source_snapshot_is_refused(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            source_sha = "a" * 40
            release = root / "releases" / source_sha
            release.mkdir(parents=True)
            (release / ".abacus-source-sha").write_text(source_sha, encoding="utf-8")
            release.chmod(0o755)

            result = run_shell(
                'stage_source_snapshot "$1" "$2" "$3"', str(root / "unused-repo"), str(root), source_sha
            )

            self.assertNotEqual(result.returncode, 0)
            self.assertIn("existing source snapshot is writable", result.stderr)

    def test_existing_runtime_image_with_foreign_provenance_labels_is_refused(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            bin_directory = root / "bin"
            bin_directory.mkdir()
            log_file = root / "docker-calls.txt"
            fake_docker = bin_directory / "docker"
            fake_docker.write_text(
                "#!/bin/sh\n"
                f"printf '%s\\n' \"$*\" >> {str(log_file)!r}\n"
                "if [ \"$1\" = image ] && [ \"$2\" = inspect ]; then\n"
                "  printf 'someone-else|x|y\\n'; exit 0\n"
                "fi\n"
                "exit 2\n",
                encoding="utf-8",
            )
            fake_docker.chmod(0o755)
            environment = os.environ.copy()
            environment["PATH"] = f"{bin_directory}:{environment['PATH']}"
            lock = root / "requirements-gpu.lock"
            lock.write_text("torch==2.8.0+cu128\n", encoding="utf-8")

            result = run_shell(
                'trap \'rm -rf "$BUILD_CONTEXT"\' EXIT; '
                'build_runtime_image "$@"',
                str(root),
                str(lock),
                "a" * 40,
                "b" * 64,
                "python:3.12.8-slim-bookworm@sha256:" + "c" * 64,
                str(root),
                env=environment,
            )

            self.assertNotEqual(result.returncode, 0)
            self.assertIn("different provenance labels", result.stderr)
            self.assertNotIn("build ", log_file.read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
