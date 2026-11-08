from __future__ import annotations

import base64
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[2]
PREFLIGHT = ROOT / "scripts/vast/preflight.sh"
LOCK = ROOT / "infra/vast/requirements-gpu.lock"
SOURCE_SHA = "a" * 40
IMAGE_ID = "sha256:" + "b" * 64
DRIVER = "570.26.03"
GPU_NAME = "NVIDIA GeForce RTX 5090"


def _public_key_fingerprint() -> str:
    from importlib.util import module_from_spec, spec_from_file_location
    import sys

    module_path = ROOT / "scripts/vast/manage.py"
    spec = spec_from_file_location("vast_preflight_test_manage", module_path)
    if spec is None or spec.loader is None:
        raise AssertionError("could not load manage.py fixture helper")
    module = module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    key = "ssh-ed25519 " + base64.b64encode(b"fixture-public-key").decode("ascii")
    return module._public_key_fingerprint(key)


def _config(lock_digest: str) -> dict[str, object]:
    return {
        "schema_version": 1,
        "label": "abacus-gpu",
        "vast_cli_version": "1.11.0",
        "operator_ssh_key_fingerprint": _public_key_fingerprint(),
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
            "gpu_ram_mb": 32768,
            "cpu_ram_mb": 65536,
            "cpu_cores_effective": 8,
            "vms_enabled": True,
            "verified": True,
            "rentable": True,
        },
        "source_sha": SOURCE_SHA,
        "runtime_name": "abacus-gpu-runtime",
        "runtime_lock_sha256": lock_digest,
    }


def _probe(
    *,
    torch_version: str = "2.8.0+cu128",
    cuda_version: str = "12.8",
    cuda_available: bool = True,
    device_count: int = 1,
    device_name: str | None = GPU_NAME,
    capability: str | None = "12.0",
    operation_device: str | None = "cuda:0",
    operation_status: str = "passed",
    failure_code: str | None = None,
) -> dict[str, object]:
    return {
        "torch_version": torch_version,
        "cuda_version": cuda_version,
        "cuda_available": cuda_available,
        "device_count": device_count,
        "device_name": device_name,
        "gpu_compute_capability": capability,
        "operation": "float32_8x8_matrix_multiply",
        "operation_device": operation_device,
        "operation_status": operation_status,
        "failure_code": failure_code,
    }


class VastPreflightTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary_directory.cleanup)
        self.temporary = Path(self.temporary_directory.name)
        self.root = self.temporary / "abacus"
        for name in ("releases", "shared", "outputs", "provenance"):
            (self.root / name).mkdir(parents=True)
        self.release = self.root / "releases" / SOURCE_SHA
        self.release.mkdir()
        (self.release / ".abacus-source-sha").write_text(SOURCE_SHA + "\n", encoding="utf-8")
        (self.root / "shared" / "current").symlink_to(self.release, target_is_directory=True)
        (self.root / "outputs" / "preserve.txt").write_text("keep this output\n", encoding="utf-8")

        self.config_path = self.temporary / "instance.json"
        lock_digest = hashlib.sha256(LOCK.read_bytes()).hexdigest()
        self.config_path.write_text(json.dumps(_config(lock_digest)), encoding="utf-8")
        self.image = f"abacus-gpu:{SOURCE_SHA[:12]}-{lock_digest[:12]}"
        self.manifest_path = self.root / "provenance" / f"runtime-{SOURCE_SHA}-{lock_digest[:12]}-{DRIVER}.json"
        self.manifest_path.write_text(
            json.dumps(
                {
                    "schema_version": 1,
                    "source_sha": SOURCE_SHA,
                    "runtime_name": "abacus-gpu-runtime",
                    "runtime_lock_sha256": lock_digest,
                    "python_base_image": "python:3.12.8-slim-bookworm@sha256:" + "c" * 64,
                    "python_version": "3.12.8",
                    "torch_version": "2.8.0+cu128",
                    "cuda_runtime_version": "12.8",
                    "abacus_core_import_path": "/work/src/abacus_core/__init__.py",
                    "gpu_name": GPU_NAME,
                    "nvidia_driver_version": DRIVER,
                    "runtime_image": self.image,
                    "runtime_image_id": IMAGE_ID,
                    "gpu_device_probe": "deferred_to_preflight",
                }
            ),
            encoding="utf-8",
        )

        self.bin_directory = self.temporary / "bin"
        self.bin_directory.mkdir()
        self.docker_log = self.temporary / "docker.log"
        self.probe_file = self.temporary / "probe.json"
        self._write_executable(
            self.bin_directory / "nvidia-smi",
            "#!/bin/sh\n"
            "[ \"$2\" = '--format=csv,noheader' ] || exit 4\n"
            "if [ \"$1\" = '--query-gpu=name,driver_version' ]; then\n"
            "  printf '%s\\n' \"$FAKE_GPU_INVENTORY\"\n"
            "elif [ \"$1\" = '--query-gpu=name,compute_cap' ]; then\n"
            "  printf '%s\\n' \"$FAKE_GPU_COMPUTE\"\n"
            "else exit 3; fi\n",
        )
        self._write_executable(
            self.bin_directory / "uname",
            "#!/bin/sh\n[ \"$1\" = '-m' ] && printf 'x86_64\\n'\n",
        )
        self._write_executable(
            self.bin_directory / "docker",
            "#!/bin/sh\n"
            "if [ \"$1\" = image ] && [ \"$2\" = inspect ]; then\n"
            "  printf 'image inspect\\n' >> \"$FAKE_DOCKER_LOG\"\n"
            "  printf '%s\\n' \"$FAKE_RUNTIME_IMAGE_ID\"\n"
            "  exit 0\n"
            "fi\n"
            "if [ \"$1\" = run ]; then\n"
            "  case \" $* \" in *' --pull=never '* ) ;; *) exit 91 ;; esac\n"
            "  case \" $* \" in *' --network none '* ) ;; *) exit 92 ;; esac\n"
            "  case \" $* \" in *' --gpus all '* ) ;; *) exit 93 ;; esac\n"
            "  case \" $* \" in *\"$FAKE_EXPECTED_MOUNT\"* ) ;; *) exit 94 ;; esac\n"
            "  case \" $* \" in *' unittest '* )\n"
            "    case \" $* \" in *' --read-only '* ) ;; *) exit 95 ;; esac\n"
            "    printf 'gpu-tier\\n' >> \"$FAKE_DOCKER_LOG\"\n"
            "    printf '%s\\n' \"$*\" > \"$FAKE_DOCKER_LOG.gpu-args\"\n"
            "    printf '%s\\n' \"$FAKE_GPU_TIER_OUTPUT\" >&2\n"
            "    exit \"${FAKE_GPU_TIER_STATUS:-0}\" ;;\n"
            "  esac\n"
            "  printf '%s\\n' \"$*\" > \"$FAKE_DOCKER_LOG.probe-args\"\n"
            "  printf 'run\\n' >> \"$FAKE_DOCKER_LOG\"\n"
            "  cat \"$FAKE_PROBE_FILE\"\n"
            "  exit \"${FAKE_DOCKER_RUN_STATUS:-0}\"\n"
            "fi\n"
            "exit 90\n",
        )
        self._write_probe(_probe())

    def _write_executable(self, path: Path, content: str) -> None:
        path.write_text(content, encoding="utf-8")
        path.chmod(0o755)

    def _write_probe(self, value: dict[str, object]) -> None:
        self.probe_file.write_text(json.dumps(value), encoding="utf-8")

    def _run(
        self,
        *,
        inventory: str | None = None,
        docker_status: str = "0",
        image_id: str = IMAGE_ID,
        root: Path | None = None,
        gpu_tier: tuple[str, str] | None = None,
    ) -> subprocess.CompletedProcess[str]:
        environment = os.environ.copy()
        selected_inventory = inventory or f"{GPU_NAME}, {DRIVER}"
        selected_gpu = selected_inventory.split(",", maxsplit=1)[0].strip()
        environment.update(
            {
                "PATH": f"{self.bin_directory}:{environment['PATH']}",
                "FAKE_GPU_INVENTORY": selected_inventory,
                "FAKE_GPU_COMPUTE": f"{selected_gpu}, 12.0",
                "FAKE_DOCKER_LOG": str(self.docker_log),
                "FAKE_RUNTIME_IMAGE_ID": image_id,
                "FAKE_PROBE_FILE": str(self.probe_file),
                "FAKE_EXPECTED_MOUNT": f"source={self.release.resolve()},target=/work,readonly",
                "FAKE_DOCKER_RUN_STATUS": docker_status,
                "FAKE_GPU_TIER_STATUS": gpu_tier[0] if gpu_tier else "0",
                "FAKE_GPU_TIER_OUTPUT": gpu_tier[1] if gpu_tier else "Ran 3 tests in 0.1s\n\nOK",
                "GPU_PREFLIGHT_SECRET_SENTINEL": "never-record-this-value",
            }
        )
        return subprocess.run(
            [
                "bash",
                str(PREFLIGHT),
                "--root",
                str(root or self.root),
                "--config",
                str(self.config_path),
            ],
            check=False,
            capture_output=True,
            text=True,
            env=environment,
        )

    def _evidence(self, result: subprocess.CompletedProcess[str]) -> tuple[Path, dict[str, object]]:
        match = re.search(r"^Sanitized evidence: (.+)$", result.stdout, flags=re.MULTILINE)
        self.assertIsNotNone(match, result.stdout + result.stderr)
        path = Path(match.group(1))
        self.assertTrue(path.is_file())
        return path, json.loads(path.read_text(encoding="utf-8"))

    def test_offline_cuda_fixture_records_each_readiness_boundary(self) -> None:
        result = self._run()

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("Host GPU visibility: PASS", result.stdout)
        self.assertIn("CUDA runtime: PASS", result.stdout)
        self.assertIn("Abacus fit/device use: NOT TESTED", result.stdout)
        _, evidence = self._evidence(result)
        self.assertEqual(evidence["readiness_status"], "passed")
        self.assertEqual(evidence["host"]["architecture"], "x86_64")
        self.assertEqual(
            evidence["host"]["devices"],
            [{"name": GPU_NAME, "driver_version": DRIVER, "compute_capability": "12.0"}],
        )
        self.assertEqual(evidence["cuda_runtime"]["torch_version"], "2.8.0+cu128")
        self.assertEqual(evidence["cuda_runtime"]["cuda_version"], "12.8")
        self.assertEqual(evidence["cuda_runtime"]["gpu_compute_capability"], "12.0")
        self.assertEqual(evidence["cuda_runtime"]["operation_device"], "cuda:0")
        self.assertEqual(evidence["abacus_fit_device_usage"], "not_tested")
        self.assertNotIn("never-record-this-value", json.dumps(evidence))
        self.assertEqual((self.root / "outputs" / "preserve.txt").read_text(), "keep this output\n")

        docker_calls = self.docker_log.read_text(encoding="utf-8").splitlines()
        self.assertEqual(docker_calls, ["image inspect", "run"])
        self.assertNotIn("vastai", "\n".join(docker_calls))
        self.assertNotIn("ssh ", "\n".join(docker_calls))

    def test_gpu_tier_absent_prints_notice_and_passes(self) -> None:
        result = self._run()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("GPU test tier: SKIPPED", result.stdout)
        self.assertNotIn("gpu-tier", self.docker_log.read_text().splitlines())

    def test_gpu_tier_runs_in_pinned_image_when_present(self) -> None:
        (self.release / "tests" / "gpu").mkdir(parents=True)
        result = self._run()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("GPU test tier: PASS", result.stdout)
        self.assertEqual(self.docker_log.read_text().splitlines(), ["image inspect", "run", "gpu-tier"])

    def test_gpu_tier_runs_as_the_operator_so_it_can_read_the_private_snapshot(self) -> None:
        # setup.sh stages the source 0750 for the operator; a capability-free root
        # container cannot open it, and Python 3.12 rejects `-t .` for a directory
        # with no __init__.py. Both made a real RTX 5090 run report no tests.
        (self.release / "tests" / "gpu").mkdir(parents=True)
        result = self._run()
        self.assertEqual(result.returncode, 0, result.stderr)
        arguments = Path(f"{self.docker_log}.gpu-args").read_text(encoding="utf-8").split()
        self.assertIn(f"{os.getuid()}:{os.getgid()}", arguments)
        self.assertEqual(arguments[arguments.index(f"{os.getuid()}:{os.getgid()}") - 1], "--user")
        self.assertEqual(arguments[-4:], ["unittest", "discover", "-s", "tests/gpu"])

    def test_cuda_probe_runs_unprivileged_with_a_read_only_root(self) -> None:
        result = self._run()
        self.assertEqual(result.returncode, 0, result.stderr)
        arguments = Path(f"{self.docker_log}.probe-args").read_text(encoding="utf-8").split()
        for flag, value in (("--cap-drop", "ALL"), ("--security-opt", "no-new-privileges"),
                            ("--tmpfs", "/tmp"), ("--user", f"{os.getuid()}:{os.getgid()}")):
            self.assertEqual(arguments[arguments.index(flag) + 1], value, flag)
        self.assertIn("--read-only", arguments)
        self.assertIn("HOME=/tmp", arguments)

    def test_gpu_tier_failure_fails_preflight(self) -> None:
        (self.release / "tests" / "gpu").mkdir(parents=True)
        result = self._run(gpu_tier=("1", "Ran 3 tests in 0.1s\n\nFAILED (failures=1)"))
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("GPU test tier: FAIL", result.stdout)
        _, evidence = self._evidence(result)
        self.assertEqual(evidence["readiness_status"], "failed")
        self.assertIn("gpu_tests_failed", evidence["failure_codes"])

    def test_gpu_tier_zero_tests_fails_preflight(self) -> None:
        (self.release / "tests" / "gpu").mkdir(parents=True)
        result = self._run(gpu_tier=("0", "Ran 0 tests in 0.0s\n\nNO TESTS RAN"))
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("GPU test tier: FAIL", result.stdout)

    def test_embedded_cuda_probe_is_valid_python_without_running_a_gpu(self) -> None:
        extracted = subprocess.run(
            ["bash", "-c", 'source "$1"; runtime_probe_code', "preflight-fixture", str(PREFLIGHT)],
            check=False,
            capture_output=True,
            text=True,
        )
        self.assertEqual(extracted.returncode, 0, extracted.stderr)
        compiled = subprocess.run(
            [sys.executable, "-c", "import sys; compile(sys.stdin.read(), '<cuda-probe>', 'exec')"],
            input=extracted.stdout,
            check=False,
            capture_output=True,
            text=True,
        )
        self.assertEqual(compiled.returncode, 0, compiled.stderr)

    def test_cpu_fallback_fails_and_preserves_failure_evidence(self) -> None:
        self._write_probe(
            _probe(
                cuda_available=False,
                device_count=0,
                device_name=None,
                capability=None,
                operation_device=None,
                operation_status="not_run",
                failure_code="cuda_unavailable",
            )
        )
        result = self._run(docker_status="1")

        self.assertNotEqual(result.returncode, 0)
        _, evidence = self._evidence(result)
        self.assertEqual(evidence["host"]["gpu_visibility_status"], "passed")
        self.assertEqual(evidence["cuda_runtime"]["status"], "failed")
        self.assertFalse(evidence["cuda_runtime"]["cuda_available"])
        self.assertEqual(evidence["cuda_runtime"]["failure_code"], "cuda_unavailable")
        self.assertEqual(evidence["readiness_status"], "failed")

    def test_incompatible_cuda_operation_fails_readiness(self) -> None:
        self._write_probe(
            _probe(operation_status="failed", failure_code="cuda_operation_failed")
        )
        result = self._run(docker_status="1")

        self.assertNotEqual(result.returncode, 0)
        _, evidence = self._evidence(result)
        self.assertEqual(evidence["cuda_runtime"]["operation_status"], "failed")
        self.assertEqual(evidence["cuda_runtime"]["failure_code"], "cuda_operation_failed")
        self.assertEqual(evidence["abacus_fit_device_usage"], "not_tested")

    def test_torch_pin_mismatch_fails_readiness(self) -> None:
        self._write_probe(
            _probe(torch_version="2.7.0+cu128", operation_status="not_run", failure_code="torch_version_mismatch")
        )
        result = self._run(docker_status="1")

        self.assertNotEqual(result.returncode, 0)
        _, evidence = self._evidence(result)
        self.assertEqual(evidence["cuda_runtime"]["torch_version"], "2.7.0+cu128")
        self.assertEqual(evidence["cuda_runtime"]["failure_code"], "torch_version_mismatch")

    def test_wrong_host_gpu_or_driver_fails_before_runtime_container(self) -> None:
        result = self._run(inventory="NVIDIA GeForce RTX 4090, 570.25.99")

        self.assertNotEqual(result.returncode, 0)
        _, evidence = self._evidence(result)
        self.assertEqual(evidence["host"]["gpu_visibility_status"], "failed")
        self.assertEqual(evidence["cuda_runtime"]["status"], "not_run")
        self.assertEqual(evidence["cuda_runtime"]["operation_status"], "not_run")
        calls = self.docker_log.read_text().splitlines() if self.docker_log.exists() else []
        self.assertFalse(any(call.startswith("run ") for call in calls))

    def test_runtime_image_id_mismatch_fails_before_running_container(self) -> None:
        result = self._run(image_id="sha256:" + "e" * 64)

        self.assertNotEqual(result.returncode, 0)
        _, evidence = self._evidence(result)
        self.assertIn("runtime_image_id_mismatch", json.dumps(evidence))
        self.assertEqual(evidence["cuda_runtime"]["status"], "not_run")
        self.assertEqual(self.docker_log.read_text().splitlines(), ["image inspect"])

    def test_invalid_private_config_is_rejected_before_any_probe(self) -> None:
        config = json.loads(self.config_path.read_text(encoding="utf-8"))
        config["schema_version"] = 2
        self.config_path.write_text(json.dumps(config), encoding="utf-8")

        result = self._run()

        self.assertNotEqual(result.returncode, 0)
        self.assertIn("private instance config is invalid", result.stderr)
        self.assertFalse(self.docker_log.exists())
        self.assertEqual(list((self.root / "provenance").glob("gpu-preflight-*.json")), [])

    def test_symlinked_data_root_is_rejected(self) -> None:
        linked_root = self.temporary / "linked-abacus"
        linked_root.symlink_to(self.root, target_is_directory=True)

        result = self._run(root=linked_root)

        self.assertNotEqual(result.returncode, 0)
        self.assertIn("missing or is a symbolic link", result.stderr)
        self.assertFalse(self.docker_log.exists())


if __name__ == "__main__":
    unittest.main()
