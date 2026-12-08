from __future__ import annotations

import ast
import contextlib
import inspect
import io
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

from _vast_helpers import load_script
from _vast_helpers import stub as write_stub

SCRIPT = Path(__file__).resolve().parents[2] / "scripts/vast/serve_notebook.py"
MODULE = load_script(SCRIPT, "vast_notebook")


class VastNotebookTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.sha = "a" * 40
        release = self.root / "releases" / self.sha
        release.mkdir(parents=True)
        (release / ".abacus-source-sha").write_text(self.sha + "\n", encoding="utf-8")
        (self.root / "shared").mkdir()
        (self.root / "shared" / "current").symlink_to(release, target_is_directory=True)
        (self.root / "outputs").mkdir()
        (self.root / "provenance").mkdir()
        self.image_id = "sha256:" + "b" * 64
        (self.root / "provenance" / "runtime-test.json").write_text(json.dumps({
            "source_sha": self.sha,
            "runtime_image": "abacus-gpu:test",
            "runtime_image_id": self.image_id,
        }), encoding="utf-8")

    def test_uses_pinned_gpu_image_and_localhost_only_port(self) -> None:
        with mock.patch.object(MODULE.subprocess, "run", return_value=subprocess.CompletedProcess([], 0, self.image_id + "\n", "")):
            command = MODULE.docker_command(self.root, 8888)
        self.assertIn("127.0.0.1:8888:8888", command)
        self.assertIn("--gpus", command)
        self.assertIn("all", command)
        self.assertIn(f"type=bind,source={(self.root / 'releases' / self.sha).resolve()},target=/work,readonly", command)
        self.assertIn(f"type=bind,source={self.root / 'outputs'},target=/outputs", command)
        self.assertIn("abacus-gpu:test", command)

    def _commands(self) -> list[list[str]]:
        with mock.patch.object(MODULE.subprocess, "run", return_value=subprocess.CompletedProcess([], 0, self.image_id + "\n", "")):
            return [MODULE.docker_command(self.root, 8888), MODULE.execute_command(self.root, "run-1")]

    def test_container_gets_the_staged_commit(self) -> None:
        mixed = "AbCdEf0123" * 4
        release = self.root / "releases" / mixed
        release.mkdir()
        (release / ".abacus-source-sha").write_text(mixed, encoding="utf-8")
        (self.root / "shared" / "current").unlink()
        (self.root / "shared" / "current").symlink_to(release, target_is_directory=True)
        (self.root / "provenance" / "runtime-test.json").write_text(json.dumps({
            "source_sha": mixed, "runtime_image": "abacus-gpu:test", "runtime_image_id": self.image_id,
        }), encoding="utf-8")
        for command in self._commands():
            flag = command.index(f"ABACUS_CODE_COMMIT={mixed.lower()}")
            self.assertEqual(command[flag - 1], "--env")
            self.assertLess(flag, command.index("abacus-gpu:test"))        # a docker option, not an argument to the image

    def test_sha256_marker_forwards_no_commit(self) -> None:
        sha = "d" * 64
        release = self.root / "releases" / sha
        release.mkdir()
        (release / ".abacus-source-sha").write_text(sha, encoding="utf-8")
        (self.root / "shared" / "current").unlink()
        (self.root / "shared" / "current").symlink_to(release, target_is_directory=True)
        (self.root / "provenance" / "runtime-test.json").write_text(json.dumps({
            "source_sha": sha, "runtime_image": "abacus-gpu:test", "runtime_image_id": self.image_id,
        }), encoding="utf-8")
        for command in self._commands():
            self.assertFalse(any(a.startswith("ABACUS_CODE_COMMIT=") for a in command))

    def test_rejects_image_provenance_mismatch(self) -> None:
        with mock.patch.object(MODULE.subprocess, "run", return_value=subprocess.CompletedProcess([], 0, "sha256:wrong\n", "")):
            with self.assertRaisesRegex(MODULE.NotebookError, "does not match"):
                MODULE.docker_command(self.root, 8888)

    def test_rejects_ambiguous_runtime(self) -> None:
        (self.root / "provenance" / "runtime-other.json").write_text(json.dumps({
            "source_sha": self.sha,
            "runtime_image": "abacus-gpu:other",
            "runtime_image_id": "sha256:" + "c" * 64,
        }), encoding="utf-8")
        with self.assertRaisesRegex(MODULE.NotebookError, "exactly one"):
            MODULE.runtime_for(self.root)

    def test_rejects_ports_outside_unprivileged_range(self) -> None:
        for port in (0, 1023, 65536):
            with self.subTest(port=port), mock.patch.object(MODULE.subprocess, "run") as run:
                with self.assertRaisesRegex(MODULE.NotebookError, "port must be between"):
                    MODULE.docker_command(self.root, port)
                run.assert_not_called()

    def test_rejects_shared_current_that_is_not_the_pinned_release(self) -> None:
        other = self.root / "releases" / "other"
        other.mkdir()
        (other / ".abacus-source-sha").write_text(self.sha + "\n", encoding="utf-8")
        (self.root / "shared" / "current").unlink()
        (self.root / "shared" / "current").symlink_to(other, target_is_directory=True)
        with self.assertRaisesRegex(MODULE.NotebookError, "not the pinned release"):
            MODULE.runtime_for(self.root)

    def test_container_drops_privileges(self) -> None:
        with mock.patch.object(MODULE.subprocess, "run", return_value=subprocess.CompletedProcess([], 0, self.image_id + "\n", "")):
            command = MODULE.docker_command(self.root, 8888)
        self.assertEqual(command[command.index("--security-opt") + 1], "no-new-privileges")
        self.assertEqual(command[command.index("--cap-drop") + 1], "ALL")
        self.assertLess(command.index("--cap-drop"), command.index("abacus-gpu:test"))

    def test_execute_command_runs_notebook_headless_into_outputs(self) -> None:
        with mock.patch.object(MODULE.subprocess, "run", return_value=subprocess.CompletedProcess([], 0, self.image_id + "\n", "")):
            command = MODULE.execute_command(self.root, "run-1")
        self.assertNotIn("--publish", command)
        self.assertEqual(command[command.index("--cap-drop") + 1], "ALL")
        self.assertIn(f"type=bind,source={(self.root / 'releases' / self.sha).resolve()},target=/work,readonly", command)
        tail = command[command.index("abacus-gpu:test") + 1:]
        self.assertEqual(tail, [
            "python", "scripts/vast/execute_notebook.py", "notebook/Abacus_Unified_STGNN_FINAL.ipynb",
            "/outputs/run-1/Abacus_Unified_STGNN_FINAL.ipynb", "/outputs/run-1/notebook.log",
        ])

    def test_execute_forwards_only_abacus_6a_settings(self) -> None:
        settings = {"ABACUS_6A_FULL": "1", "ABACUS_6A_PERIOD": "validation", "FRED_API_KEY": "secret", "PATH": "/x"}
        with mock.patch.object(MODULE.subprocess, "run", return_value=subprocess.CompletedProcess([], 0, self.image_id + "\n", "")), \
                mock.patch.dict(MODULE.os.environ, settings, clear=True):
            command = MODULE.execute_command(self.root, "run-1")
        envs = [command[i + 1] for i, part in enumerate(command) if part == "--env"]
        self.assertIn("ABACUS_6A_FULL=1", envs)
        self.assertIn("ABACUS_6A_PERIOD=validation", envs)
        self.assertFalse([e for e in envs if e.startswith(("FRED_API_KEY", "PATH="))])
        self.assertLess(command.index("ABACUS_6A_FULL=1"), command.index("abacus-gpu:test"))

    def test_timed_execute_records_forwarded_settings(self) -> None:
        clock = iter([0.0, 2.0])
        results = [
            subprocess.CompletedProcess([], 0, self.image_id + "\n", ""),
            subprocess.CompletedProcess([], 0, "GPU\n", ""),
            subprocess.CompletedProcess([], 0, "570.86.15\n", ""),
            subprocess.CompletedProcess([], 0, "", ""),
        ]
        with mock.patch.object(MODULE.subprocess, "run", side_effect=results), \
                mock.patch.dict(MODULE.os.environ, {"ABACUS_6A_FULL": "1"}, clear=True):
            MODULE.timed_execute(self.root, "run-3", monotonic=lambda: next(clock))
        record = json.loads((self.root / "outputs" / "run-3" / "timing.json").read_text(encoding="utf-8"))
        self.assertEqual(record["settings"], {"ABACUS_6A_FULL": "1"})

    def test_execute_rejects_unsafe_run_names(self) -> None:
        for name in ("", "../x", "a/b", ".hidden"):
            with self.subTest(name=name), mock.patch.object(MODULE.subprocess, "run") as run:
                with self.assertRaisesRegex(MODULE.NotebookError, "run name"):
                    MODULE.execute_command(self.root, name)
                run.assert_not_called()

    def test_timed_execute_writes_timing_record(self) -> None:
        clock = iter([100.0, 165.5])
        results = [
            subprocess.CompletedProcess([], 0, self.image_id + "\n", ""),  # image inspect
            subprocess.CompletedProcess([], 0, "NVIDIA GeForce RTX 5090\n", ""),  # nvidia-smi
            subprocess.CompletedProcess([], 0, "570.86.15\n575.0\n", ""),  # driver version
            subprocess.CompletedProcess([], 0, "", ""),  # notebook run
        ]
        with mock.patch.object(MODULE.subprocess, "run", side_effect=results):
            code = MODULE.timed_execute(self.root, "run-1", monotonic=lambda: next(clock))
        self.assertEqual(code, 0)
        record = json.loads((self.root / "outputs" / "run-1" / "timing.json").read_text(encoding="utf-8"))
        self.assertEqual(record["wall_seconds"], 65.5)
        self.assertEqual(record["exit_code"], 0)
        self.assertEqual(record["source_sha"], self.sha)
        self.assertEqual(record["runtime_image_id"], self.image_id)
        self.assertEqual(record["gpus"], ["NVIDIA GeForce RTX 5090"])
        self.assertEqual(record.get("gpu_driver"), "570.86.15")

    def test_timed_execute_keeps_container_output_in_the_run_directory(self) -> None:
        results = [
            subprocess.CompletedProcess([], 0, self.image_id + "\n", ""),
            subprocess.CompletedProcess([], 0, "GPU\n", ""),
            subprocess.CompletedProcess([], 0, "580\n", ""),
            subprocess.CompletedProcess([], 1, "", ""),
        ]
        with mock.patch.object(MODULE.subprocess, "run", side_effect=results) as run:
            MODULE.timed_execute(self.root, "run-9", monotonic=iter([0.0, 1.0]).__next__)
        kwargs = run.call_args_list[-1].kwargs
        self.assertEqual(Path(kwargs["stdout"].name), self.root / "outputs" / "run-9" / "run.log")
        self.assertIs(kwargs["stderr"], subprocess.STDOUT)

    def test_timed_execute_records_failure_exit_code(self) -> None:
        clock = iter([0.0, 1.0])
        results = [
            subprocess.CompletedProcess([], 0, self.image_id + "\n", ""),
            subprocess.CompletedProcess([], 9, "", ""),
            subprocess.CompletedProcess([], 9, "", ""),
            subprocess.CompletedProcess([], 3, "", ""),
        ]
        with mock.patch.object(MODULE.subprocess, "run", side_effect=results):
            code = MODULE.timed_execute(self.root, "run-2", monotonic=lambda: next(clock))
        self.assertEqual(code, 3)
        record = json.loads((self.root / "outputs" / "run-2" / "timing.json").read_text(encoding="utf-8"))
        self.assertEqual(record["exit_code"], 3)
        self.assertEqual(record["gpus"], [])
        self.assertIn("gpu_driver", record)
        self.assertIsNone(record["gpu_driver"])

    def test_timed_execute_survives_missing_driver_query(self) -> None:
        results = [
            subprocess.CompletedProcess([], 0, self.image_id + "\n", ""),
            subprocess.CompletedProcess([], 0, "GPU\n", ""),
            FileNotFoundError("nvidia-smi"),
            subprocess.CompletedProcess([], 0, "", ""),
        ]
        with mock.patch.object(MODULE.subprocess, "run", side_effect=results):
            code = MODULE.timed_execute(self.root, "run-7", monotonic=iter([0.0, 1.0]).__next__)
        self.assertEqual(code, 0)
        record = json.loads((self.root / "outputs" / "run-7" / "timing.json").read_text(encoding="utf-8"))
        self.assertIn("gpu_driver", record)
        self.assertIsNone(record["gpu_driver"])

    def test_timed_execute_refuses_existing_run_directory(self) -> None:
        (self.root / "outputs" / "run-1").mkdir()
        with mock.patch.object(MODULE.subprocess, "run") as run:
            with self.assertRaisesRegex(MODULE.NotebookError, "already exists"):
                MODULE.timed_execute(self.root, "run-1")
            run.assert_not_called()

    def test_containers_pin_deterministic_cuda_env(self) -> None:
        with mock.patch.object(MODULE.subprocess, "run", return_value=subprocess.CompletedProcess([], 0, self.image_id + "\n", "")):
            for command in (MODULE.docker_command(self.root, 8888), MODULE.execute_command(self.root, "run-1")):
                envs = [command[i + 1] for i, part in enumerate(command) if part == "--env"]
                self.assertIn("CUBLAS_WORKSPACE_CONFIG=:4096:8", envs)
                self.assertIn("PYTORCH_NVML_BASED_CUDA_CHECK=1", envs)

    def _timed(self, name: str, popen, run_code: int = 0, affinity=None):
        results = [
            subprocess.CompletedProcess([], 0, self.image_id + "\n", ""),
            subprocess.CompletedProcess([], 0, "GPU\n", ""),
            subprocess.CompletedProcess([], 0, "570.86.15\n", ""),
            run_code if isinstance(run_code, BaseException) else subprocess.CompletedProcess([], run_code, "", ""),
        ]
        clock = iter([0.0, 1.0])
        patches = [mock.patch.object(MODULE.subprocess, "run", side_effect=results),
                   mock.patch.object(MODULE.subprocess, "Popen", popen)]
        if affinity is not None:
            patches.append(mock.patch.object(MODULE.os, "sched_getaffinity", create=True, return_value=affinity))
        with contextlib.ExitStack() as stack:
            for patch in patches:
                stack.enter_context(patch)
            try:
                MODULE.timed_execute(self.root, name, monotonic=lambda: next(clock))
            except BaseException:
                if not isinstance(run_code, BaseException):
                    raise
        path = self.root / "outputs" / name / "timing.json"
        return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None

    def test_timed_execute_samples_gpu_and_records_stats(self) -> None:
        sampler = mock.MagicMock()
        created = {}

        def popen(command, **kwargs):
            created["command"] = command
            kwargs["stdout"].write("10, 1000\n90, 4096\n50, 2048\n")
            kwargs["stdout"].flush()
            return sampler

        record = self._timed("run-4", popen, affinity={0, 1, 2})
        self.assertEqual(created["command"][0], "nvidia-smi")
        self.assertIn("-lms", created["command"])
        self.assertTrue((self.root / "outputs" / "run-4" / "nvidia-smi.csv").is_file())
        sampler.terminate.assert_called_once()
        sampler.wait.assert_called()
        self.assertEqual(record["gpu_util_mean"], 50.0)
        self.assertEqual(record["gpu_util_max"], 90)
        self.assertEqual(record["gpu_mem_used_mib_max"], 4096)
        self.assertEqual(record["cpu_count"], 3)

    def test_timed_execute_records_missing_sampler_and_still_runs(self) -> None:
        record = self._timed("run-5", mock.Mock(side_effect=FileNotFoundError("nvidia-smi")))
        self.assertEqual(record["exit_code"], 0)
        self.assertIsNone(record["gpu_util_mean"])
        self.assertIsNone(record["gpu_util_max"])
        self.assertIsNone(record["gpu_mem_used_mib_max"])
        self.assertIn("nvidia-smi", record["gpu_sampler_error"])

    def test_timed_execute_stops_sampler_when_run_raises(self) -> None:
        sampler = mock.MagicMock()
        self._timed("run-6", lambda command, **kw: sampler, run_code=OSError("docker gone"))
        sampler.terminate.assert_called_once()
        sampler.wait.assert_called()

    def test_both_containers_run_with_a_read_only_root_and_a_tmpfs_tmp(self) -> None:
        with mock.patch.object(MODULE.subprocess, "run", return_value=subprocess.CompletedProcess([], 0, self.image_id + "\n", "")):
            for command in (MODULE.docker_command(self.root, 8888), MODULE.execute_command(self.root, "run-1")):
                self.assertIn("--read-only", command)
                self.assertEqual(command[command.index("--tmpfs") + 1], "/tmp")
                self.assertLess(command.index("--read-only"), command.index("abacus-gpu:test"))

    def test_headless_run_has_no_network_but_jupyter_keeps_the_bridge_for_its_published_port(self) -> None:
        with mock.patch.object(MODULE.subprocess, "run", return_value=subprocess.CompletedProcess([], 0, self.image_id + "\n", "")):
            execute = MODULE.execute_command(self.root, "run-1")
            jupyter = MODULE.docker_command(self.root, 8888)
        self.assertEqual(execute[execute.index("--network") + 1], "none")
        self.assertNotIn("--network", jupyter)
        self.assertIn("127.0.0.1:8888:8888", jupyter)

    def test_headless_container_is_named_so_a_deadline_can_stop_it(self) -> None:
        with mock.patch.object(MODULE.subprocess, "run", return_value=subprocess.CompletedProcess([], 0, self.image_id + "\n", "")):
            command = MODULE.execute_command(self.root, "run-1")
        self.assertEqual(command[command.index("--name") + 1], "abacus-run-run-1")

    def _timed_with_deadline(self, name: str, max_hours: float | None, run_result):
        results = [
            subprocess.CompletedProcess([], 0, self.image_id + "\n", ""),
            subprocess.CompletedProcess([], 0, "GPU\n", ""),
            subprocess.CompletedProcess([], 0, "570.86.15\n", ""),
            run_result,
            subprocess.CompletedProcess([], 0, "", ""),  # docker stop, when the deadline fires
        ]
        with mock.patch.object(MODULE.subprocess, "run", side_effect=results) as run, \
                mock.patch.object(MODULE.subprocess, "Popen", mock.MagicMock()):
            code = MODULE.timed_execute(self.root, name, monotonic=iter([0.0, 7200.0]).__next__, max_hours=max_hours)
        record = json.loads((self.root / "outputs" / name / "timing.json").read_text(encoding="utf-8"))
        return code, record, run.call_args_list

    def test_a_run_past_its_deadline_is_stopped_gracefully_and_recorded(self) -> None:
        expired = subprocess.TimeoutExpired(["docker", "run"], 3600)

        code, record, calls = self._timed_with_deadline("run-8", 1.0, expired)

        self.assertEqual(code, 124)
        self.assertTrue(record["timed_out"])
        self.assertEqual(record["max_hours"], 1.0)
        self.assertEqual(record["exit_code"], 124)
        self.assertEqual(calls[3].kwargs["timeout"], 3600.0)
        stop = calls[4].args[0]
        self.assertEqual(stop[:2], ["docker", "stop"])  # SIGTERM first, so the notebook saves
        self.assertEqual(stop[-1], "abacus-run-run-8")
        self.assertFalse(record["stop_failed"])

    def test_a_failed_docker_stop_is_recorded_and_still_writes_timing(self) -> None:
        expired = subprocess.TimeoutExpired(["docker", "run"], 3600)
        for stop_result in (subprocess.CompletedProcess([], 1, "", "no such container"),
                            subprocess.TimeoutExpired(["docker", "stop"], 120)):
            with self.subTest(stop=type(stop_result).__name__):
                name = f"run-stop-{type(stop_result).__name__}"
                results = [
                    subprocess.CompletedProcess([], 0, self.image_id + "\n", ""),
                    subprocess.CompletedProcess([], 0, "GPU\n", ""),
                    subprocess.CompletedProcess([], 0, "570.86.15\n", ""),
                    expired, stop_result,
                ]
                with mock.patch.object(MODULE.subprocess, "run", side_effect=results), \
                        mock.patch.object(MODULE.subprocess, "Popen", mock.MagicMock()), \
                        contextlib.redirect_stderr(__import__("io").StringIO()) as err:
                    code = MODULE.timed_execute(self.root, name, monotonic=iter([0.0, 7200.0]).__next__, max_hours=1.0)
                self.assertIn("docker ps", err.getvalue())
                record = json.loads((self.root / "outputs" / name / "timing.json").read_text(encoding="utf-8"))
                self.assertEqual(code, 124)
                self.assertTrue(record["timed_out"])
                self.assertTrue(record["stop_failed"])

    def test_a_run_inside_its_deadline_is_not_marked_timed_out(self) -> None:
        code, record, calls = self._timed_with_deadline("run-9", 1.0, subprocess.CompletedProcess([], 0, "", ""))

        self.assertEqual(code, 0)
        self.assertFalse(record["timed_out"])
        self.assertEqual(len(calls), 4)  # no docker stop

    def test_without_a_deadline_the_run_has_no_timeout(self) -> None:
        _, record, calls = self._timed_with_deadline("run-10", None, subprocess.CompletedProcess([], 0, "", ""))

        self.assertIsNone(calls[3].kwargs.get("timeout"))
        self.assertIsNone(record["max_hours"])
        self.assertFalse(record["timed_out"])

    def test_max_hours_flag_and_env_reach_the_run_and_must_be_positive(self) -> None:
        for argv, env, expected in (
            (["--execute", "r", "--max-hours", "2.5"], {}, 2.5),
            (["--execute", "r"], {"ABACUS_RUN_MAX_HOURS": "4"}, 4.0),
            (["--execute", "r"], {}, None),
        ):
            self.patch_config(None)
            with self.subTest(argv=argv, env=env), \
                    mock.patch.object(MODULE.sys, "argv", ["serve_notebook.py", *argv]), \
                    mock.patch.dict(MODULE.os.environ, env, clear=False), \
                    mock.patch.object(MODULE, "timed_execute", return_value=0) as timed:
                MODULE.os.environ.pop("ABACUS_RUN_MAX_HOURS", None) if not env else None
                self.assertEqual(MODULE.main(), 0)
                self.assertEqual(timed.call_args.kwargs.get("max_hours"), expected)
        for bad in ("0", "-1", "abc", "nan"):
            with self.subTest(bad=bad), \
                    mock.patch.object(MODULE.sys, "argv", ["serve_notebook.py", "--execute", "r", "--max-hours", bad]), \
                    mock.patch.object(MODULE, "timed_execute") as timed, \
                    self.assertRaises(SystemExit):
                MODULE.main()
            timed.assert_not_called()
            timed.assert_not_called()

    def patch_config(self, max_runtime_hours: float | None, *, present: bool = True) -> None:
        path = self.root / "instance.json"
        path.unlink(missing_ok=True)
        if present and max_runtime_hours is not None:
            path.write_text(json.dumps({"rental": {"max_runtime_hours": max_runtime_hours}}), encoding="utf-8")
        patcher = mock.patch.object(MODULE, "CONFIG_PATH", path)
        patcher.start()
        self.addCleanup(patcher.stop)

    def _main_execute(self, *extra: str, env: dict[str, str] | None = None) -> tuple[object, str]:
        with mock.patch.object(MODULE.sys, "argv", ["serve_notebook.py", "--execute", "r", *extra]), \
                mock.patch.dict(MODULE.os.environ, env or {}), \
                mock.patch.object(MODULE, "timed_execute", return_value=0) as timed, \
                contextlib.redirect_stderr(__import__("io").StringIO()) as err:
            MODULE.os.environ.pop("ABACUS_RUN_MAX_HOURS", None) if not env else None
            MODULE.main()
        return timed.call_args.kwargs.get("max_hours"), err.getvalue()

    def test_headless_run_defaults_to_the_configs_max_runtime_hours(self) -> None:
        self.patch_config(6)
        self.assertEqual(self._main_execute()[0], 6.0)

    def test_flag_and_env_override_the_config_limit(self) -> None:
        self.patch_config(6)
        self.assertEqual(self._main_execute("--max-hours", "2")[0], 2.0)
        self.assertEqual(self._main_execute(env={"ABACUS_RUN_MAX_HOURS": "3"})[0], 3.0)

    def test_headless_run_without_a_readable_config_warns_that_it_has_no_limit(self) -> None:
        self.patch_config(None, present=False)
        hours, err = self._main_execute()
        self.assertIsNone(hours)
        self.assertIn("no time limit", err)

    def test_a_config_without_a_usable_limit_is_treated_as_missing(self) -> None:
        self.patch_config(0)
        (self.root / "instance.json").write_text('{"rental": {"max_runtime_hours": "x"}}', encoding="utf-8")
        hours, err = self._main_execute()
        self.assertIsNone(hours)
        self.assertIn("no time limit", err)

    def test_a_bad_deadline_in_the_environment_is_a_usage_error_not_a_traceback(self) -> None:
        with mock.patch.object(MODULE.sys, "argv", ["serve_notebook.py", "--execute", "r"]), \
                mock.patch.dict(MODULE.os.environ, {"ABACUS_RUN_MAX_HOURS": "soon"}), \
                mock.patch.object(MODULE, "timed_execute") as timed, \
                self.assertRaises(SystemExit) as raised:
            MODULE.main()
        self.assertEqual(raised.exception.code, 2)
        timed.assert_not_called()


class VastHardeningTests(unittest.TestCase):
    """Box hardening, explicit GPU device mounts, env forwarding, H4 proof, canary, and per-GPU MPS."""

    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name) / "abacus"
        self.sha = "a" * 40
        release = self.root / "releases" / self.sha
        release.mkdir(parents=True)
        (release / ".abacus-source-sha").write_text(self.sha + "\n", encoding="utf-8")
        (self.root / "shared").mkdir()
        (self.root / "shared" / "current").symlink_to(release, target_is_directory=True)
        (self.root / "outputs").mkdir()
        (self.root / "provenance").mkdir()
        self.image_id = "sha256:" + "b" * 64
        (self.root / "provenance" / "runtime-test.json").write_text(json.dumps({
            "source_sha": self.sha,
            "runtime_image": "abacus-gpu:test",
            "runtime_image_id": self.image_id,
        }), encoding="utf-8")
        self.fake_dev = Path(self.temporary.name) / "dev"
        self.fake_dev.mkdir()

    def _inspect_ok(self) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess([], 0, self.image_id + "\n", "")

    def test_container_launch_has_no_rm_fixed_name_detached_and_outputs_mount(self) -> None:
        with mock.patch.object(MODULE.subprocess, "run", return_value=self._inspect_ok()), \
                mock.patch.object(MODULE, "DEV_DIR", self.fake_dev):
            headless = [
                (MODULE.execute_command(self.root, "run-1"), "abacus-run-run-1"),
                (MODULE.detached_command(self.root, "abacus-v21"), "abacus-v21"),
            ]
            jupyter = MODULE.docker_command(self.root, 8888)
        for command, expected_name in headless:
            with self.subTest(name=expected_name):
                opts = command[:command.index("abacus-gpu:test")]
                self.assertNotIn("--rm", opts)
                self.assertIn("--detach", opts)
                self.assertEqual(opts[opts.index("--name") + 1], expected_name)
                self.assertEqual(opts[opts.index("--gpus") + 1], "all")
                self.assertIn(f"type=bind,source={self.root / 'outputs'},target=/outputs", opts)
        j_opts = jupyter[:jupyter.index("abacus-gpu:test")]
        self.assertNotIn("--rm", j_opts)
        self.assertNotIn("--detach", j_opts)
        self.assertEqual(j_opts[j_opts.index("--name") + 1], "abacus-jupyter-8888")
        self.assertEqual(j_opts[j_opts.index("--gpus") + 1], "all")
        self.assertIn(f"type=bind,source={self.root / 'outputs'},target=/outputs", j_opts)

    def test_jupyter_cli_runs_attached_and_removes_stale_same_name_container_first(self) -> None:
        results = [
            self._inspect_ok(),
            subprocess.CompletedProcess([], 1, "", "No such container"),  # first launch: nothing stale
            subprocess.CompletedProcess([], 0, "", ""),  # first docker run
            self._inspect_ok(),
            subprocess.CompletedProcess([], 0, "abacus-jupyter-8888\n", ""),  # second launch: stale removed
            subprocess.CompletedProcess([], 0, "", ""),  # second docker run
        ]
        with mock.patch.object(MODULE.subprocess, "run", side_effect=results) as run, \
                mock.patch.object(MODULE, "DEV_DIR", self.fake_dev), \
                contextlib.redirect_stdout(__import__("io").StringIO()):
            self.assertEqual(MODULE.main(["--root", str(self.root), "--port", "8888"]), 0)
            self.assertEqual(MODULE.main(["--root", str(self.root), "--port", "8888"]), 0)
        self.assertEqual(run.call_count, 6)
        for offset in (0, 3):
            self.assertEqual(run.call_args_list[offset + 1].args[0], ["docker", "rm", "abacus-jupyter-8888"])
            launch_cmd = run.call_args_list[offset + 2].args[0]
            opts = launch_cmd[:launch_cmd.index("abacus-gpu:test")]
            self.assertNotIn("--detach", opts)
            self.assertNotIn("--rm", opts)
            self.assertEqual(opts[opts.index("--name") + 1], "abacus-jupyter-8888")

    def test_container_launch_passes_every_existing_nvidia_device_node(self) -> None:
        expected_nodes = [
            "nvidia0", "nvidia1", "nvidia2",
            "nvidiactl", "nvidia-uvm", "nvidia-uvm-tools", "nvidia-modeset",
        ]
        for name in (*expected_nodes, "null", "nvme0n1"):
            (self.fake_dev / name).touch()
        (self.fake_dev / "nvidia-caps").mkdir()

        with mock.patch.object(MODULE.subprocess, "run", return_value=self._inspect_ok()), \
                mock.patch.object(MODULE, "DEV_DIR", self.fake_dev):
            commands = [
                MODULE.docker_command(self.root, 8888),
                MODULE.execute_command(self.root, "run-1"),
                MODULE.detached_command(self.root, "abacus-v21"),
            ]
        for command in commands:
            opts = command[:command.index("abacus-gpu:test")]
            devices = [opts[i + 1] for i, part in enumerate(opts) if part == "--device"]
            self.assertEqual(opts[opts.index("--gpus") + 1], "all")
            for node in expected_nodes:
                self.assertIn(f"/dev/{node}", devices)
            for excluded in ("/dev/nvidia-caps", "/dev/null", "/dev/nvme0n1"):
                self.assertNotIn(excluded, devices)

    def test_partial_dev_listing_only_emits_existing_nodes(self) -> None:
        for name in ("nvidia0", "nvidiactl", "nvidia-uvm"):
            (self.fake_dev / name).touch()
        with mock.patch.object(MODULE.subprocess, "run", return_value=self._inspect_ok()), \
                mock.patch.object(MODULE, "DEV_DIR", self.fake_dev):
            command = MODULE.execute_command(self.root, "run-1")
        opts = command[:command.index("abacus-gpu:test")]
        devices = [opts[i + 1] for i, part in enumerate(opts) if part == "--device"]
        self.assertEqual(set(devices), {"/dev/nvidia0", "/dev/nvidiactl", "/dev/nvidia-uvm"})

    def test_timed_execute_container_has_no_rm_and_passes_nvidia_devices(self) -> None:
        for name in ("nvidia0", "nvidiactl"):
            (self.fake_dev / name).touch()
        results = [
            self._inspect_ok(),
            subprocess.CompletedProcess([], 0, "GPU\n", ""),
            subprocess.CompletedProcess([], 0, "580.0\n", ""),
            subprocess.CompletedProcess([], 0, "", ""),
        ]
        with mock.patch.object(MODULE.subprocess, "run", side_effect=results) as run, \
                mock.patch.object(MODULE.subprocess, "Popen", mock.MagicMock()), \
                mock.patch.object(MODULE, "DEV_DIR", self.fake_dev):
            code = MODULE.timed_execute(self.root, "run-hard", monotonic=iter([0.0, 1.0]).__next__)
        self.assertEqual(code, 0)
        docker_args = run.call_args_list[3].args[0]
        opts = docker_args[:docker_args.index("abacus-gpu:test")]
        self.assertNotIn("--rm", opts)
        self.assertNotIn("--detach", opts)
        self.assertEqual(opts[opts.index("--name") + 1], "abacus-run-run-hard")
        devices = [opts[i + 1] for i, part in enumerate(opts) if part == "--device"]
        self.assertEqual(set(devices), {"/dev/nvidia0", "/dev/nvidiactl"})

    def test_forwards_runtime_env_vars_and_defaults_omp_num_threads_to_one(self) -> None:
        with mock.patch.object(MODULE.subprocess, "run", return_value=self._inspect_ok()), \
                mock.patch.dict(MODULE.os.environ, {}, clear=True):
            for command in (
                MODULE.docker_command(self.root, 8888),
                MODULE.execute_command(self.root, "run-1"),
                MODULE.detached_command(self.root, "abacus-v21"),
            ):
                opts = command[:command.index("abacus-gpu:test")]
                envs = [opts[i + 1] for i, part in enumerate(opts) if part == "--env"]
                self.assertIn("OMP_NUM_THREADS=1", envs)
                for unset in ("ABACUS_BENCH_ROOT=", "ABACUS_PHASE3_BUNDLE=", "MKL_NUM_THREADS=", "OPENBLAS_NUM_THREADS="):
                    self.assertFalse(any(e.startswith(unset) for e in envs), envs)

        configured = {
            "ABACUS_BENCH_ROOT": "/outputs/bench",
            "ABACUS_PHASE3_BUNDLE": "/outputs/phase3",
            "OMP_NUM_THREADS": "4",
            "MKL_NUM_THREADS": "2",
            "OPENBLAS_NUM_THREADS": "3",
            "SECRET_KEY": "nope",
        }
        with mock.patch.object(MODULE.subprocess, "run", return_value=self._inspect_ok()), \
                mock.patch.dict(MODULE.os.environ, configured, clear=True):
            for command in (
                MODULE.docker_command(self.root, 8888),
                MODULE.execute_command(self.root, "run-1"),
                MODULE.detached_command(self.root, "abacus-v21"),
            ):
                opts = command[:command.index("abacus-gpu:test")]
                envs = [opts[i + 1] for i, part in enumerate(opts) if part == "--env"]
                self.assertIn("ABACUS_BENCH_ROOT=/outputs/bench", envs)
                self.assertIn("ABACUS_PHASE3_BUNDLE=/outputs/phase3", envs)
                self.assertIn("OMP_NUM_THREADS=4", envs)
                self.assertNotIn("OMP_NUM_THREADS=1", envs)
                self.assertEqual([e for e in envs if e.startswith("OMP_NUM_THREADS=")], ["OMP_NUM_THREADS=4"])
                self.assertIn("MKL_NUM_THREADS=2", envs)
                self.assertIn("OPENBLAS_NUM_THREADS=3", envs)
                self.assertFalse(any(e.startswith("SECRET_KEY=") for e in envs))

    def test_h4_proof_commands_reload_then_nvidia_smi_and_new_torch_process(self) -> None:
        commands = MODULE.h4_proof_commands("abacus-v21", 8)
        self.assertEqual(commands, [
            ["systemctl", "daemon-reload"],
            ["docker", "exec", "abacus-v21", "nvidia-smi", "-L"],
            [
                "docker", "exec", "abacus-v21", "python", "-c",
                "import torch; assert torch.cuda.is_available() and torch.cuda.device_count()==8",
            ],
        ])

    def test_run_h4_proof_returns_zero_on_pass_and_nonzero_on_any_step_failure(self) -> None:
        ok = subprocess.CompletedProcess([], 0, "GPU 0: RTX 5090\n", "")
        with mock.patch.object(MODULE.subprocess, "run", side_effect=[ok, ok, ok]) as run:
            self.assertEqual(MODULE.run_h4_proof("abacus-v21", 4), 0)
        self.assertEqual(run.call_count, 3)

        for fail_step, code in ((0, 1), (1, 9), (2, 1)):
            with self.subTest(fail_step=fail_step):
                seq = [ok, ok, ok]
                seq[fail_step] = subprocess.CompletedProcess([], code, "", "failed")
                with mock.patch.object(MODULE.subprocess, "run", side_effect=seq) as run, \
                        contextlib.redirect_stderr(__import__("io").StringIO()):
                    result = MODULE.run_h4_proof("abacus-v21", 4)
                self.assertEqual(result, code)
                self.assertEqual(run.call_count, fail_step + 1)

    def test_canary_runs_every_5_min_and_logs_one_timestamped_line_per_probe(self) -> None:
        self.assertEqual(MODULE.CANARY_INTERVAL_SECONDS, 300)
        log_path = self.root / "outputs" / "canary.log"
        sleeps: list[float] = []
        stamps = iter(["2026-12-07T18:00:00Z", "2026-12-07T18:05:00Z"])
        results = [
            subprocess.CompletedProcess([], 0, "GPU 0: RTX 5090\nGPU 1: RTX 5090\n", ""),
            subprocess.CompletedProcess([], 9, "", "Failed to initialize NVML"),
        ]
        with mock.patch.object(MODULE.subprocess, "run", side_effect=results) as run:
            code = MODULE.run_canary(
                "abacus-v21",
                log_path=log_path,
                max_iterations=2,
                sleep=sleeps.append,
                now=lambda: next(stamps),
            )
        self.assertEqual(code, 9)
        self.assertEqual(sleeps, [300])
        self.assertEqual(run.call_count, 2)
        for call in run.call_args_list:
            self.assertEqual(call.args[0], ["docker", "exec", "abacus-v21", "nvidia-smi", "-L"])
        lines = log_path.read_text(encoding="utf-8").splitlines()
        self.assertEqual(len(lines), 2)
        self.assertTrue(lines[0].startswith("2026-12-07T18:00:00Z "))
        self.assertIn("GPU 0: RTX 5090", lines[0])
        self.assertIn("GPU 1: RTX 5090", lines[0])
        self.assertTrue(lines[1].startswith("2026-12-07T18:05:00Z "))
        self.assertIn("Failed to initialize NVML", lines[1])

    def test_mps_start_refuses_without_mps_and_emits_n_distinct_daemons_with_mps(self) -> None:
        with self.assertRaisesRegex(MODULE.NotebookError, "--mps"):
            MODULE.mps_start_commands("abacus-v21", 4)
        with self.assertRaisesRegex(MODULE.NotebookError, "--mps"):
            MODULE.mps_start_commands("abacus-v21", 4, mps=False)

        commands = MODULE.mps_start_commands("abacus-v21", 4, mps=True)
        self.assertEqual(len(commands), 4)
        pipe_dirs: set[str] = set()
        log_dirs: set[str] = set()
        for i, cmd in enumerate(commands):
            self.assertEqual(cmd[:2], ["docker", "exec"])
            self.assertIn("abacus-v21", cmd)
            env_map = dict(
                cmd[j + 1].split("=", 1) for j, part in enumerate(cmd) if part == "--env"
            )
            self.assertEqual(env_map.get("CUDA_DEVICE_ORDER"), "PCI_BUS_ID")
            self.assertEqual(env_map.get("CUDA_VISIBLE_DEVICES"), str(i))
            self.assertEqual(env_map.get("CUDA_MPS_PIPE_DIRECTORY"), f"{MODULE.MPS_PIPE_PREFIX}{i}")
            self.assertEqual(env_map.get("CUDA_MPS_LOG_DIRECTORY"), f"{MODULE.MPS_LOG_PREFIX}{i}")
            pipe_dirs.add(env_map["CUDA_MPS_PIPE_DIRECTORY"])
            log_dirs.add(env_map["CUDA_MPS_LOG_DIRECTORY"])
            self.assertIn("nvidia-cuda-mps-control -d", " ".join(cmd))
        self.assertEqual(len(pipe_dirs), 4)
        self.assertEqual(len(log_dirs), 4)

    def test_mps_pipe_prefix_matches_walkforward_worker_pinning(self) -> None:
        walkforward_path = Path(__file__).resolve().parents[2] / "src/abacus_core/model/walkforward.py"
        try:
            from abacus_core.model import walkforward as wf
            mps_env_name = wf._MPS_PIPE_PREFIX_ENV
            mps_pipe_prefix_fn = wf._mps_pipe_prefix
            pin_worker_gpu_fn = wf._pin_worker_gpu
        except ModuleNotFoundError:
            tree = ast.parse(walkforward_path.read_text(encoding="utf-8"), filename=str(walkforward_path))
            wanted = {
                "_WORKER_GPUS_ENV", "_MPS_PIPE_PREFIX_ENV",
                "_mps_pipe_prefix", "_pipe_dir_matches_gpu", "_pin_worker_gpu",
            }
            selected: list[ast.stmt] = [
                node for node in tree.body
                if (isinstance(node, ast.FunctionDef) and node.name in wanted)
                or (isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) and node.target.id in wanted)
            ]
            fake_torch = type("FakeTorch", (), {"cuda": type("FakeCuda", (), {"is_initialized": staticmethod(lambda: False)})()})()
            ns: dict[str, object] = {"os": os, "re": re, "torch": fake_torch, "Final": object}
            exec(  # noqa: S102  # fallback executes selected AST nodes from walkforward.py when torch is absent
                compile(ast.Module(body=selected, type_ignores=[]), str(walkforward_path), "exec"), ns,
            )
            mps_env_name = ns["_MPS_PIPE_PREFIX_ENV"]
            mps_pipe_prefix_fn = ns["_mps_pipe_prefix"]
            pin_worker_gpu_fn = ns["_pin_worker_gpu"]

        self.assertIn(mps_env_name, MODULE.FORWARDED_VARS)
        with mock.patch.object(MODULE.subprocess, "run", return_value=self._inspect_ok()), \
                mock.patch.dict(MODULE.os.environ, {}, clear=True):
            launch_cmd = MODULE.detached_command(self.root, "abacus-v21", mps=True)
        launch_env = dict(
            launch_cmd[j + 1].split("=", 1) for j, part in enumerate(launch_cmd) if part == "--env"
        )
        start_cmds = MODULE.mps_start_commands("abacus-v21", 4, mps=True)
        stop_cmds = MODULE.mps_stop_commands("abacus-v21", 4)
        for i in range(4):
            start_env = dict(start_cmds[i][j + 1].split("=", 1) for j, part in enumerate(start_cmds[i]) if part == "--env")
            stop_env = dict(stop_cmds[i][j + 1].split("=", 1) for j, part in enumerate(stop_cmds[i]) if part == "--env")
            with mock.patch.dict(os.environ, {mps_env_name: launch_env[mps_env_name]}, clear=True):
                prefix = mps_pipe_prefix_fn(has_worker_gpus=True)
                pin_worker_gpu_fn(str(i), prefix)
                worker_pipe = os.environ["CUDA_MPS_PIPE_DIRECTORY"]
                worker_order = os.environ["CUDA_DEVICE_ORDER"]
            self.assertEqual(worker_pipe, start_env["CUDA_MPS_PIPE_DIRECTORY"])
            self.assertEqual(worker_pipe, stop_env["CUDA_MPS_PIPE_DIRECTORY"])
            self.assertEqual(worker_order, start_env.get("CUDA_DEVICE_ORDER"))
            self.assertEqual(worker_order, stop_env.get("CUDA_DEVICE_ORDER"))

    def test_mps_stop_sends_quit_to_each_gpu_daemon(self) -> None:
        commands = MODULE.mps_stop_commands("abacus-v21", 3)
        self.assertEqual(len(commands), 3)
        for i, cmd in enumerate(commands):
            self.assertEqual(cmd[:2], ["docker", "exec"])
            self.assertIn("abacus-v21", cmd)
            envs = [cmd[j + 1] for j, part in enumerate(cmd) if part == "--env"]
            self.assertIn("CUDA_DEVICE_ORDER=PCI_BUS_ID", envs)
            self.assertIn(f"CUDA_VISIBLE_DEVICES={i}", envs)
            self.assertIn(f"CUDA_MPS_PIPE_DIRECTORY={MODULE.MPS_PIPE_PREFIX}{i}", envs)
            joined = " ".join(cmd)
            self.assertIn("quit", joined)
            self.assertIn("nvidia-cuda-mps-control", joined)

    def test_cli_mps_start_refuses_without_mps_flag(self) -> None:
        with mock.patch.object(MODULE.subprocess, "run") as run, \
                contextlib.redirect_stderr(__import__("io").StringIO()) as err:
            code = MODULE.main(["mps-start", "4", "--container", "abacus-v21"])
        self.assertEqual(code, 1)
        self.assertIn("--mps", err.getvalue())
        run.assert_not_called()

    def test_forwards_worker_gpus_and_refuses_mps_pipe_prefix_without_mps(self) -> None:
        env_gpus = {"ABACUS_WORKER_GPUS": "0,1,2,3", "UNAPPROVED_VAR": "secret"}
        with mock.patch.object(MODULE.subprocess, "run", return_value=self._inspect_ok()), \
                mock.patch.dict(MODULE.os.environ, env_gpus, clear=True):
            self.assertEqual(MODULE.forwarded_settings(), {"ABACUS_WORKER_GPUS": "0,1,2,3"})
            for command in (
                MODULE.docker_command(self.root, 8888),
                MODULE.execute_command(self.root, "run-1"),
                MODULE.detached_command(self.root, "abacus-v21"),
            ):
                opts = command[:command.index("abacus-gpu:test")]
                envs = [opts[i + 1] for i, part in enumerate(opts) if part == "--env"]
                self.assertIn("ABACUS_WORKER_GPUS=0,1,2,3", envs)
                self.assertFalse(any(e.startswith("UNAPPROVED_VAR=") for e in envs))

        env_mps = {
            "ABACUS_WORKER_GPUS": "0,1,2,3",
            "ABACUS_MPS_PIPE_PREFIX": "/tmp/nvidia-mps-",  # noqa: S108  # literal /tmp fixture path, never opened
            "UNAPPROVED_VAR": "secret",
        }
        with mock.patch.object(MODULE.subprocess, "run", return_value=self._inspect_ok()), \
                mock.patch.dict(MODULE.os.environ, env_mps, clear=True):
            self.assertEqual(MODULE.forwarded_settings(), {
                "ABACUS_MPS_PIPE_PREFIX": "/tmp/nvidia-mps-",  # noqa: S108  # literal /tmp fixture path, never opened
                "ABACUS_WORKER_GPUS": "0,1,2,3",
            })
            # With --mps (mps=True), both vars reach the container.
            for command in (
                MODULE.execute_command(self.root, "run-1", mps=True),
                MODULE.detached_command(self.root, "abacus-v21", mps=True),
            ):
                opts = command[:command.index("abacus-gpu:test")]
                envs = [opts[i + 1] for i, part in enumerate(opts) if part == "--env"]
                self.assertIn("ABACUS_WORKER_GPUS=0,1,2,3", envs)
                self.assertIn("ABACUS_MPS_PIPE_PREFIX=/tmp/nvidia-mps-", envs)
                self.assertFalse(any(e.startswith("UNAPPROVED_VAR=") for e in envs))

            # Without --mps (mps=False), a set ABACUS_MPS_PIPE_PREFIX must be refused.
            for label, fn in (
                ("docker_command", lambda: MODULE.docker_command(self.root, 8888)),
                ("execute_command", lambda: MODULE.execute_command(self.root, "run-1")),
                ("detached_command", lambda: MODULE.detached_command(self.root, "abacus-v21")),
            ):
                with self.subTest(caller=label), self.assertRaisesRegex(MODULE.NotebookError, "--mps"):
                    fn()

    def test_mps_launch_sets_mps_pipe_prefix_and_refuses_mismatch(self) -> None:
        self.assertEqual(MODULE.MPS_PIPE_PREFIX, "/tmp/nvidia-mps-")  # noqa: S108  # literal /tmp fixture path, never opened
        with mock.patch.object(MODULE.subprocess, "run", return_value=self._inspect_ok()), \
                mock.patch.dict(MODULE.os.environ, {}, clear=True):
            command = MODULE.detached_command(self.root, "abacus-v21", mps=True)
        opts = command[:command.index("abacus-gpu:test")]
        envs = [opts[i + 1] for i, part in enumerate(opts) if part == "--env"]
        self.assertIn("ABACUS_MPS_PIPE_PREFIX=/tmp/nvidia-mps-", envs)

        # Matching caller value is accepted once without duplication.
        with mock.patch.object(MODULE.subprocess, "run", return_value=self._inspect_ok()), \
                mock.patch.dict(MODULE.os.environ, {"ABACUS_MPS_PIPE_PREFIX": "/tmp/nvidia-mps-"}, clear=True):  # noqa: S108  # literal /tmp fixture path, never opened
            command = MODULE.detached_command(self.root, "abacus-v21", mps=True)
        opts = command[:command.index("abacus-gpu:test")]
        envs = [opts[i + 1] for i, part in enumerate(opts) if part == "--env"]
        self.assertEqual(
            [e for e in envs if e.startswith("ABACUS_MPS_PIPE_PREFIX=")],
            ["ABACUS_MPS_PIPE_PREFIX=/tmp/nvidia-mps-"],
        )

        # Mismatched caller value is refused before launch.
        with (
            mock.patch.object(MODULE.subprocess, "run", return_value=self._inspect_ok()),
            mock.patch.dict(MODULE.os.environ, {"ABACUS_MPS_PIPE_PREFIX": "/tmp/other-mps-"}, clear=True),  # noqa: S108  # literal /tmp fixture path, never opened
            self.assertRaisesRegex(MODULE.NotebookError, "ABACUS_MPS_PIPE_PREFIX"),
        ):
            MODULE.detached_command(self.root, "abacus-v21", mps=True)

        with (
            mock.patch.object(MODULE.subprocess, "run", return_value=self._inspect_ok()) as run,
            mock.patch.dict(MODULE.os.environ, {"ABACUS_MPS_PIPE_PREFIX": "/tmp/other-mps-"}, clear=True),  # noqa: S108  # literal /tmp fixture path, never opened
            contextlib.redirect_stderr(__import__("io").StringIO()) as err,
        ):
            code = MODULE.main(["launch", "--root", str(self.root), "--name", "abacus-v21", "--mps", "--gpus", "2"])
        self.assertEqual(code, 1)
        self.assertIn("ABACUS_MPS_PIPE_PREFIX", err.getvalue())
        self.assertEqual(run.call_count, 1)  # only image inspect; neither docker run nor mps-start ran

    def test_detached_command_does_not_expose_unused_network_parameter(self) -> None:
        self.assertNotIn("network", inspect.signature(MODULE.detached_command).parameters)

    def test_cli_mps_start_and_stop_and_h4_proof_dispatch(self) -> None:
        ok = subprocess.CompletedProcess([], 0, "", "")
        with mock.patch.object(MODULE.subprocess, "run", return_value=ok) as run:
            self.assertEqual(MODULE.main(["mps-start", "2", "--container", "abacus-v21", "--mps"]), 0)
        self.assertEqual(run.call_count, 2)

        with mock.patch.object(MODULE.subprocess, "run", return_value=ok) as run:
            self.assertEqual(MODULE.main(["mps-stop", "2", "--container", "abacus-v21"]), 0)
        self.assertEqual(run.call_count, 2)

        with mock.patch.object(MODULE.subprocess, "run", return_value=ok) as run:
            self.assertEqual(MODULE.main(["h4-proof", "--container", "abacus-v21", "--gpus", "4"]), 0)
        self.assertEqual(run.call_count, 3)

        with mock.patch.object(MODULE.subprocess, "run", return_value=ok) as run:
            self.assertEqual(MODULE.main(["canary", "--container", "abacus-v21", "--iterations", "1"]), 0)
        self.assertEqual(run.call_count, 1)

    def test_cli_launch_starts_mps_only_when_flag_is_passed(self) -> None:
        ok = subprocess.CompletedProcess([], 0, "", "")
        with mock.patch.object(MODULE.subprocess, "run", side_effect=[self._inspect_ok(), ok]) as run, \
                mock.patch.object(MODULE, "DEV_DIR", self.fake_dev):
            code = MODULE.main(["launch", "--root", str(self.root), "--name", "abacus-v21"])
        self.assertEqual(code, 0)
        self.assertEqual(run.call_count, 2)  # inspect + docker run; no MPS

        with mock.patch.object(MODULE.subprocess, "run", side_effect=[self._inspect_ok(), ok, ok, ok]) as run, \
                mock.patch.object(MODULE, "DEV_DIR", self.fake_dev), \
                mock.patch.dict(MODULE.os.environ, {}, clear=True):
            code = MODULE.main(["launch", "--root", str(self.root), "--name", "abacus-v21", "--mps", "--gpus", "2"])
        self.assertEqual(code, 0)
        self.assertEqual(run.call_count, 4)  # inspect + docker run + 2 MPS daemons
        launch_cmd = run.call_args_list[1].args[0]
        launch_envs = [launch_cmd[i + 1] for i, part in enumerate(launch_cmd) if part == "--env"]
        self.assertIn(f"ABACUS_MPS_PIPE_PREFIX={MODULE.MPS_PIPE_PREFIX}", launch_envs)


class VastMpsExecuteTests(unittest.TestCase):
    """M1: unattended --execute --mps entry script, timing record, and mps-check."""

    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name) / "abacus"
        self.sha = "a" * 40
        release = self.root / "releases" / self.sha
        release.mkdir(parents=True)
        (release / ".abacus-source-sha").write_text(self.sha + "\n", encoding="utf-8")
        (self.root / "shared").mkdir()
        (self.root / "shared" / "current").symlink_to(release, target_is_directory=True)
        (self.root / "outputs").mkdir()
        (self.root / "provenance").mkdir()
        self.image_id = "sha256:" + "b" * 64
        (self.root / "provenance" / "runtime-test.json").write_text(json.dumps({
            "source_sha": self.sha,
            "runtime_image": "abacus-gpu:test",
            "runtime_image_id": self.image_id,
        }), encoding="utf-8")
        self.fake_dev = Path(self.temporary.name) / "dev"
        self.fake_dev.mkdir()
        for node in ("nvidia0", "nvidia1", "nvidiactl"):
            (self.fake_dev / node).touch()

    def _inspect_ok(self) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess([], 0, self.image_id + "\n", "")

    def test_execute_without_mps_auto_detects_worker_gpus_and_keeps_direct_runner(self) -> None:
        with mock.patch.object(MODULE.subprocess, "run", return_value=self._inspect_ok()), \
                mock.patch.object(MODULE, "DEV_DIR", self.fake_dev), \
                mock.patch.dict(MODULE.os.environ, {"ABACUS_6A_FULL": "1"}, clear=True):
            default_cmd = MODULE.execute_command(self.root, "run-1")
            explicit_off = MODULE.execute_command(self.root, "run-1", mps=False)
        self.assertEqual(default_cmd, explicit_off)
        img_idx = default_cmd.index("abacus-gpu:test")
        opts, tail = default_cmd[:img_idx], default_cmd[img_idx + 1:]
        envs = [opts[i + 1] for i, part in enumerate(opts) if part == "--env"]
        self.assertIn("ABACUS_WORKER_GPUS=0,1", envs)
        self.assertFalse(any(e.startswith("ABACUS_MPS_PIPE_PREFIX=") for e in envs))
        self.assertEqual(tail, [
            "python", "scripts/vast/execute_notebook.py", "notebook/Abacus_Unified_STGNN_FINAL.ipynb",
            "/outputs/run-1/Abacus_Unified_STGNN_FINAL.ipynb", "/outputs/run-1/notebook.log",
        ])

    def test_timed_execute_auto_detects_worker_gpus_from_nvidia_smi_in_both_modes(self) -> None:
        empty_dev = Path(self.temporary.name) / "empty-dev"
        empty_dev.mkdir()
        for run_name, mps in (("run-nomps-fallback", False), ("run-mps-smi", True)):
            with self.subTest(run_name=run_name, mps=mps):
                results = [
                    self._inspect_ok(),
                    subprocess.CompletedProcess([], 0, "RTX 5090\nRTX 5090\nRTX 5090\n", ""),
                    subprocess.CompletedProcess([], 0, "580.0\n", ""),
                    subprocess.CompletedProcess([], 0, "", ""),
                ]
                with mock.patch.object(MODULE.subprocess, "run", side_effect=results) as run, \
                        mock.patch.object(MODULE.subprocess, "Popen", mock.MagicMock()), \
                        mock.patch.object(MODULE, "DEV_DIR", empty_dev), \
                        mock.patch.dict(MODULE.os.environ, {}, clear=True):
                    code = MODULE.timed_execute(
                        self.root, run_name, monotonic=iter([0.0, 1.0]).__next__, mps=mps,
                    )
                self.assertEqual(code, 0)
                docker_args = run.call_args_list[3].args[0]
                opts = docker_args[:docker_args.index("abacus-gpu:test")]
                envs = [opts[i + 1] for i, part in enumerate(opts) if part == "--env"]
                self.assertIn("ABACUS_WORKER_GPUS=0,1,2", envs)
                if mps:
                    self.assertIn("ABACUS_MPS_PIPE_PREFIX=/tmp/nvidia-mps-", envs)
                else:
                    self.assertFalse(any(e.startswith("ABACUS_MPS_PIPE_PREFIX=") for e in envs))
                record = json.loads((self.root / "outputs" / run_name / "timing.json").read_text(encoding="utf-8"))
                self.assertEqual(record["gpu_ids"], ["0", "1", "2"])

    def test_launch_mps_rolls_back_started_daemons_and_stops_container_on_failure(self) -> None:
        ok = subprocess.CompletedProcess([], 0, "", "")
        fail = subprocess.CompletedProcess([], 1, "", "mps start error")
        # GPU 0 succeeds, GPU 1 fails -> exactly one quit (GPU 0) + docker stop container.
        seq = [self._inspect_ok(), ok, ok, fail, ok, ok]
        with mock.patch.object(MODULE.subprocess, "run", side_effect=seq) as run, \
                mock.patch.object(MODULE, "DEV_DIR", self.fake_dev), \
                mock.patch.dict(MODULE.os.environ, {}, clear=True), \
                contextlib.redirect_stderr(io.StringIO()) as err:
            code = MODULE.main(["launch", "--root", str(self.root), "--name", "abacus-v21", "--mps", "--gpus", "2"])
        self.assertEqual(code, 1)
        self.assertIn("MPS", err.getvalue())
        self.assertIn("abacus-v21", err.getvalue())
        self.assertEqual(run.call_count, 6)
        quit_cmd = run.call_args_list[4].args[0]
        self.assertEqual(quit_cmd[:2], ["docker", "exec"])
        quit_envs = [quit_cmd[i + 1] for i, part in enumerate(quit_cmd) if part == "--env"]
        self.assertIn("CUDA_VISIBLE_DEVICES=0", quit_envs)
        self.assertIn("CUDA_MPS_PIPE_DIRECTORY=/tmp/nvidia-mps-0", quit_envs)
        self.assertIn("quit", " ".join(quit_cmd))
        self.assertEqual(run.call_args_list[5].args[0], ["docker", "stop", "abacus-v21"])

        # GPU 0 fails immediately -> no quit commands, container still stopped.
        seq0 = [self._inspect_ok(), ok, fail, ok]
        with mock.patch.object(MODULE.subprocess, "run", side_effect=seq0) as run0, \
                mock.patch.object(MODULE, "DEV_DIR", self.fake_dev), \
                mock.patch.dict(MODULE.os.environ, {}, clear=True), \
                contextlib.redirect_stderr(io.StringIO()) as err0:
            code0 = MODULE.main(["launch", "--root", str(self.root), "--name", "abacus-v21", "--mps", "--gpus", "2"])
        self.assertEqual(code0, 1)
        self.assertIn("abacus-v21", err0.getvalue())
        self.assertEqual(run0.call_count, 4)
        self.assertEqual(run0.call_args_list[3].args[0], ["docker", "stop", "abacus-v21"])

        # Help text documents that --execute --mps is unaffected.
        with contextlib.redirect_stdout(io.StringIO()) as help_out, self.assertRaises(SystemExit) as exited:
            MODULE.main(["launch", "--help"])
        self.assertEqual(exited.exception.code, 0)
        self.assertIn("--execute --mps", help_out.getvalue())

    def test_execute_with_mps_wraps_entry_script_and_sets_env(self) -> None:
        with mock.patch.object(MODULE.subprocess, "run", return_value=self._inspect_ok()), \
                mock.patch.object(MODULE, "DEV_DIR", self.fake_dev), \
                mock.patch.dict(MODULE.os.environ, {}, clear=True):
            cmd = MODULE.execute_command(self.root, "run-mps", mps=True)
        img_idx = cmd.index("abacus-gpu:test")
        opts, tail = cmd[:img_idx], cmd[img_idx + 1:]
        envs = [opts[i + 1] for i, part in enumerate(opts) if part == "--env"]
        self.assertIn("ABACUS_MPS_PIPE_PREFIX=/tmp/nvidia-mps-", envs)
        self.assertIn("ABACUS_WORKER_GPUS=0,1", envs)
        self.assertEqual(tail[:2], ["sh", "-c"])
        script = tail[2]
        self.assertIn("nvidia-cuda-mps-control -d", script)
        self.assertIn("trap ", script)
        self.assertIn("quit", script)
        self.assertIn("scripts/vast/execute_notebook.py", script)
        self.assertIn("/outputs/run-mps/Abacus_Unified_STGNN_FINAL.ipynb", script)

        with mock.patch.object(MODULE.subprocess, "run", return_value=self._inspect_ok()), \
                mock.patch.object(MODULE, "DEV_DIR", self.fake_dev), \
                mock.patch.dict(MODULE.os.environ, {"ABACUS_WORKER_GPUS": "2,5"}, clear=True):
            custom = MODULE.execute_command(self.root, "run-mps", mps=True)
        c_envs = [custom[i + 1] for i, part in enumerate(custom[:custom.index("abacus-gpu:test")]) if part == "--env"]
        self.assertIn("ABACUS_WORKER_GPUS=2,5", c_envs)
        self.assertIn("ABACUS_MPS_PIPE_PREFIX=/tmp/nvidia-mps-", c_envs)

        with (
            mock.patch.object(MODULE.subprocess, "run", return_value=self._inspect_ok()),
            mock.patch.object(MODULE, "DEV_DIR", self.fake_dev),
            mock.patch.dict(MODULE.os.environ, {"ABACUS_MPS_PIPE_PREFIX": "/tmp/wrong-"}, clear=True),  # noqa: S108  # literal /tmp fixture path, never opened
            self.assertRaisesRegex(MODULE.NotebookError, "ABACUS_MPS_PIPE_PREFIX"),
        ):
            MODULE.execute_command(self.root, "run-mps", mps=True)

    def _make_entry_harness(
        self,
        *,
        create_socket: bool = True,
        python_exit: int = 0,
        python_sleep: bool = False,
        gpu_lines: str = "GPU 0: RTX 5090\nGPU 1: RTX 5090\n",
        fail_gpu: str | None = None,
    ) -> tuple[Path, Path, Path, Path, Path]:
        work = Path(self.temporary.name) / f"entry-{time.monotonic_ns()}"
        bin_dir = work / "bin"
        bin_dir.mkdir(parents=True)
        mps_log = work / "mps.log"
        mps_log.touch()
        py_log = work / "py.log"
        py_log.touch()
        pid_file = work / "py.pid"
        sig_file = work / "py.sig"
        pipe_prefix = work / "pipe-"
        log_prefix = work / "log-"
        create_line = 'touch "$CUDA_MPS_PIPE_DIRECTORY/control"' if create_socket else ":"
        fail_guard = f'[ "$CUDA_VISIBLE_DEVICES" = "{fail_gpu}" ] && exit 1' if fail_gpu is not None else ":"
        write_stub(
            bin_dir,
            "nvidia-cuda-mps-control",
            f'''if [ "${{1:-}}" = "-d" ]; then
  {fail_guard}
  printf 'start %s %s %s %s\\n' "$CUDA_VISIBLE_DEVICES" "$CUDA_MPS_PIPE_DIRECTORY" "$CUDA_MPS_LOG_DIRECTORY" "${{CUDA_DEVICE_ORDER:-}}" >> "{mps_log}"
  {create_line}
  exit 0
fi
cmd=$(cat)
printf 'ctrl %s %s %s %s\\n' "$CUDA_VISIBLE_DEVICES" "$CUDA_MPS_PIPE_DIRECTORY" "$cmd" "${{CUDA_DEVICE_ORDER:-}}" >> "{mps_log}"
''',
        )
        write_stub(bin_dir, "nvidia-smi", f"printf '{gpu_lines}'")
        if python_sleep:
            py_path = bin_dir / "python"
            py_path.write_text(
                f"#!{sys.executable}\n"
                "import os, pathlib, signal, time\n"
                f"sig_file = pathlib.Path({str(sig_file)!r})\n"
                "def handler(signum, _frame):\n"
                "    sig_file.write_text(signal.Signals(signum).name + '\\n', encoding='utf-8')\n"
                "    raise SystemExit(0)\n"
                "signal.signal(signal.SIGTERM, handler)\n"
                f"pathlib.Path({str(py_log)!r}).write_text('started\\n', encoding='utf-8')\n"
                f"pathlib.Path({str(pid_file)!r}).write_text(str(os.getpid()), encoding='utf-8')\n"
                "time.sleep(30)\n",
                encoding="utf-8",
            )
            py_path.chmod(0o755)
        else:
            write_stub(
                bin_dir,
                "python",
                f'''printf 'run %s | %s | %s\\n' "$ABACUS_WORKER_GPUS" "$ABACUS_MPS_PIPE_PREFIX" "$*" >> "{py_log}"
exit {python_exit}
''',
            )
        return bin_dir, mps_log, py_log, pipe_prefix, log_prefix

    def _entry_shell(self) -> str:
        return shutil.which("dash") or "/bin/sh"

    def test_mps_entry_script_starts_daemons_runs_notebook_and_stops_on_exit(self) -> None:
        for expected_exit in (0, 7):
            with self.subTest(expected_exit=expected_exit):
                bin_dir, mps_log, py_log, pipe_prefix, log_prefix = self._make_entry_harness(
                    create_socket=True, python_exit=expected_exit,
                )
                script = MODULE.mps_entry_script(
                    "run-mps",
                    pipe_prefix=str(pipe_prefix),
                    log_prefix=str(log_prefix),
                    wait_seconds=2,
                )
                env = {
                    "PATH": f"{bin_dir}:/usr/bin:/bin",
                    "ABACUS_WORKER_GPUS": "0,1",
                    "ABACUS_MPS_PIPE_PREFIX": str(pipe_prefix),
                }
                res = subprocess.run([self._entry_shell(), "-c", script], check=False, capture_output=True, text=True, env=env)
                self.assertEqual(res.returncode, expected_exit, res.stderr)
                mps_lines = mps_log.read_text(encoding="utf-8").splitlines()
                self.assertIn(f"start 0 {pipe_prefix}0 {log_prefix}0 PCI_BUS_ID", mps_lines)
                self.assertIn(f"start 1 {pipe_prefix}1 {log_prefix}1 PCI_BUS_ID", mps_lines)
                self.assertIn(f"ctrl 0 {pipe_prefix}0 quit PCI_BUS_ID", mps_lines)
                self.assertIn(f"ctrl 1 {pipe_prefix}1 quit PCI_BUS_ID", mps_lines)
                py_lines = py_log.read_text(encoding="utf-8").splitlines()
                self.assertEqual(len(py_lines), 1)
                self.assertIn(f"run 0,1 | {pipe_prefix} | scripts/vast/execute_notebook.py", py_lines[0])

    def test_mps_entry_script_forwards_sigterm_and_sigint_with_exact_codes_and_cleanup(self) -> None:
        for sig, expected_code, expected_name in (
            (signal.SIGTERM, 143, "SIGTERM"),
            (signal.SIGINT, 130, "SIGINT"),
        ):
            with self.subTest(signal=expected_name):
                bin_dir, mps_log, _, pipe_prefix, log_prefix = self._make_entry_harness(
                    create_socket=True, python_sleep=True,
                )
                pid_file = bin_dir.parent / "py.pid"
                sig_file = bin_dir.parent / "py.sig"
                script = MODULE.mps_entry_script(
                    f"run-{expected_name.lower()}",
                    pipe_prefix=str(pipe_prefix),
                    log_prefix=str(log_prefix),
                    wait_seconds=2,
                )
                env = {
                    "PATH": f"{bin_dir}:/usr/bin:/bin",
                    "ABACUS_WORKER_GPUS": "0,1",
                    "ABACUS_MPS_PIPE_PREFIX": str(pipe_prefix),
                }
                with subprocess.Popen(
                    [self._entry_shell(), "-c", script], env=env,
                    stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                ) as proc:
                    try:
                        deadline = time.monotonic() + 5.0
                        while not pid_file.is_file() and time.monotonic() < deadline:
                            time.sleep(0.05)
                        self.assertTrue(pid_file.is_file(), "stub python never started")
                        proc.send_signal(sig)
                        proc.wait(timeout=5)
                    finally:
                        if proc.poll() is None:
                            proc.kill()
                            proc.wait()
                    returncode = proc.returncode
                self.assertEqual(returncode, expected_code)
                self.assertTrue(sig_file.is_file(), f"child did not receive SIGTERM on {expected_name}")
                self.assertEqual(sig_file.read_text(encoding="utf-8").strip(), "SIGTERM")
                mps_lines = mps_log.read_text(encoding="utf-8").splitlines()
                self.assertIn(f"ctrl 0 {pipe_prefix}0 quit PCI_BUS_ID", mps_lines)
                self.assertIn(f"ctrl 1 {pipe_prefix}1 quit PCI_BUS_ID", mps_lines)

    def test_mps_entry_script_discovers_gpus_when_unset_and_fails_when_none_visible(self) -> None:
        bin_dir, mps_log, py_log, pipe_prefix, log_prefix = self._make_entry_harness(create_socket=True, python_exit=0)
        script = MODULE.mps_entry_script(
            "run-auto", pipe_prefix=str(pipe_prefix), log_prefix=str(log_prefix), wait_seconds=2,
        )
        env = {"PATH": f"{bin_dir}:/usr/bin:/bin", "ABACUS_MPS_PIPE_PREFIX": str(pipe_prefix)}
        res = subprocess.run([self._entry_shell(), "-c", script], check=False, capture_output=True, text=True, env=env)
        self.assertEqual(res.returncode, 0, res.stderr)
        self.assertIn(f"run 0,1 | {pipe_prefix} |", py_log.read_text(encoding="utf-8"))
        mps_lines = mps_log.read_text(encoding="utf-8").splitlines()
        self.assertIn(f"ctrl 0 {pipe_prefix}0 quit PCI_BUS_ID", mps_lines)
        self.assertIn(f"ctrl 1 {pipe_prefix}1 quit PCI_BUS_ID", mps_lines)

        bin_empty, mps_empty, py_empty, pipe_empty, log_empty = self._make_entry_harness(gpu_lines="")
        script_empty = MODULE.mps_entry_script(
            "run-none", pipe_prefix=str(pipe_empty), log_prefix=str(log_empty), wait_seconds=1,
        )
        res_empty = subprocess.run(
            [self._entry_shell(), "-c", script_empty], check=False, capture_output=True, text=True,
            env={"PATH": f"{bin_empty}:/usr/bin:/bin", "ABACUS_MPS_PIPE_PREFIX": str(pipe_empty)},
        )
        self.assertNotEqual(res_empty.returncode, 0)
        self.assertIn("no GPUs visible for MPS", res_empty.stderr)
        self.assertEqual(py_empty.read_text(encoding="utf-8"), "")
        self.assertEqual(mps_empty.read_text(encoding="utf-8"), "")

    def test_mps_entry_script_reports_daemon_start_failure_and_aborts_on_mkdir_error(self) -> None:
        bin_dir, mps_log, py_log, pipe_prefix, log_prefix = self._make_entry_harness(
            create_socket=True, fail_gpu="1",
        )
        script = MODULE.mps_entry_script(
            "run-fail", pipe_prefix=str(pipe_prefix), log_prefix=str(log_prefix), wait_seconds=1,
        )
        env = {
            "PATH": f"{bin_dir}:/usr/bin:/bin",
            "ABACUS_WORKER_GPUS": "0,1",
            "ABACUS_MPS_PIPE_PREFIX": str(pipe_prefix),
        }
        res = subprocess.run([self._entry_shell(), "-c", script], check=False, capture_output=True, text=True, env=env)
        self.assertNotEqual(res.returncode, 0)
        self.assertIn("error: MPS daemon failed to start on GPU 1", res.stderr)
        self.assertEqual(py_log.read_text(encoding="utf-8"), "")
        self.assertIn(f"ctrl 0 {pipe_prefix}0 quit PCI_BUS_ID", mps_log.read_text(encoding="utf-8").splitlines())

        # Guards `set -e`: a failing mkdir must abort immediately before launching daemons or python.
        bin_mk, mps_mk, py_mk, pipe_mk, log_mk = self._make_entry_harness(create_socket=True)
        write_stub(bin_mk, "mkdir", "exit 1")
        script_mk = MODULE.mps_entry_script(
            "run-mkdir", pipe_prefix=str(pipe_mk), log_prefix=str(log_mk), wait_seconds=1,
        )
        res_mk = subprocess.run(
            [self._entry_shell(), "-c", script_mk], check=False, capture_output=True, text=True,
            env={
                "PATH": f"{bin_mk}:/usr/bin:/bin",
                "ABACUS_WORKER_GPUS": "0",
                "ABACUS_MPS_PIPE_PREFIX": str(pipe_mk),
            },
        )
        self.assertNotEqual(res_mk.returncode, 0)
        self.assertEqual(py_mk.read_text(encoding="utf-8"), "")
        self.assertEqual(mps_mk.read_text(encoding="utf-8"), "")

    def test_mps_entry_script_fails_nonzero_when_pipe_socket_never_appears(self) -> None:
        bin_dir, mps_log, py_log, pipe_prefix, log_prefix = self._make_entry_harness(create_socket=False)
        script = MODULE.mps_entry_script(
            "run-miss", pipe_prefix=str(pipe_prefix), log_prefix=str(log_prefix), wait_seconds=1,
        )
        env = {
            "PATH": f"{bin_dir}:/usr/bin:/bin",
            "ABACUS_WORKER_GPUS": "0,1",
            "ABACUS_MPS_PIPE_PREFIX": str(pipe_prefix),
        }
        res = subprocess.run(["/bin/sh", "-c", script], check=False, capture_output=True, text=True, env=env)
        self.assertNotEqual(res.returncode, 0)
        self.assertIn("control", res.stderr)
        self.assertEqual(py_log.read_text(encoding="utf-8"), "")
        mps_lines = mps_log.read_text(encoding="utf-8").splitlines()
        self.assertIn(f"ctrl 0 {pipe_prefix}0 quit PCI_BUS_ID", mps_lines)
        self.assertIn(f"ctrl 1 {pipe_prefix}1 quit PCI_BUS_ID", mps_lines)

    def test_timed_execute_records_mps_flag_and_gpu_ids_and_cli_forwards_mps(self) -> None:
        for run_name, mps, extra_env, expected_ids in (
            ("run-off", False, {}, ["0", "1"]),
            ("run-on", True, {}, ["0", "1"]),
            ("run-custom", True, {"ABACUS_WORKER_GPUS": "1,3"}, ["1", "3"]),
        ):
            with self.subTest(run_name=run_name):
                results = [
                    self._inspect_ok(),
                    subprocess.CompletedProcess([], 0, "RTX 5090\nRTX 5090\n", ""),
                    subprocess.CompletedProcess([], 0, "580.0\n", ""),
                    subprocess.CompletedProcess([], 0, "", ""),
                ]
                with mock.patch.object(MODULE.subprocess, "run", side_effect=results), \
                        mock.patch.object(MODULE.subprocess, "Popen", mock.MagicMock()), \
                        mock.patch.object(MODULE, "DEV_DIR", self.fake_dev), \
                        mock.patch.dict(MODULE.os.environ, extra_env, clear=True):
                    code = MODULE.timed_execute(
                        self.root, run_name, monotonic=iter([0.0, 2.0]).__next__, mps=mps,
                    )
                self.assertEqual(code, 0)
                record = json.loads((self.root / "outputs" / run_name / "timing.json").read_text(encoding="utf-8"))
                self.assertIs(record["mps"], mps)
                self.assertEqual(record["gpu_ids"], expected_ids)

        with mock.patch.object(MODULE, "timed_execute", return_value=0) as timed, \
                mock.patch.object(MODULE, "configured_max_hours", return_value=2.0), \
                contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(MODULE.main(["--root", str(self.root), "--execute", "r", "--mps"]), 0)
        self.assertIs(timed.call_args.kwargs.get("mps"), True)

        with mock.patch.object(MODULE, "timed_execute", return_value=0) as timed, \
                mock.patch.object(MODULE, "configured_max_hours", return_value=2.0), \
                contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(MODULE.main(["--root", str(self.root), "--execute", "r"]), 0)
        self.assertIs(timed.call_args.kwargs.get("mps"), False)

        with contextlib.redirect_stderr(io.StringIO()) as err:
            self.assertEqual(MODULE.main(["--root", str(self.root), "--port", "8888", "--mps"]), 1)
        self.assertIn("--execute", err.getvalue())

    def test_mps_check_exits_zero_only_when_every_gpu_has_mps_server(self) -> None:
        gpus_out = subprocess.CompletedProcess([], 0, "0, GPU-aaa\n1, GPU-bbb\n", "")
        all_ok = subprocess.CompletedProcess(
            [], 0, "101, nvidia-cuda-mps-server, GPU-aaa\n102, /usr/bin/nvidia-cuda-mps-server, GPU-bbb\n", "",
        )
        with mock.patch.object(MODULE.subprocess, "run", side_effect=[gpus_out, all_ok]) as run, \
                contextlib.redirect_stdout(io.StringIO()) as out:
            code = MODULE.main(["mps-check", "--container", "abacus-run-1"])
        self.assertEqual(code, 0)
        self.assertEqual(run.call_count, 2)
        for call in run.call_args_list:
            cmd = call.args[0]
            envs = [cmd[i + 1] for i, part in enumerate(cmd) if part == "--env"]
            self.assertIn("CUDA_DEVICE_ORDER=PCI_BUS_ID", envs)
        self.assertIn("--query-gpu=index,uuid", " ".join(run.call_args_list[0].args[0]))
        self.assertIn("--query-compute-apps=pid,process_name,gpu_uuid", " ".join(run.call_args_list[1].args[0]))
        lines = out.getvalue().splitlines()
        self.assertEqual(len(lines), 2)
        self.assertIn("GPU 0 (GPU-aaa)", lines[0])
        self.assertIn("OK", lines[0])
        self.assertIn("GPU 1 (GPU-bbb)", lines[1])
        self.assertIn("OK", lines[1])

        missing_one = subprocess.CompletedProcess(
            [], 0, "101, nvidia-cuda-mps-server, GPU-aaa\n202, python, GPU-bbb\n", "",
        )
        with mock.patch.object(MODULE.subprocess, "run", side_effect=[gpus_out, missing_one]), \
                contextlib.redirect_stdout(io.StringIO()) as out:
            code = MODULE.main(["mps-check", "--container", "abacus-run-1"])
        self.assertEqual(code, 1)
        self.assertIn("OK", out.getvalue().splitlines()[0])
        self.assertIn("MISSING", out.getvalue().splitlines()[1])

        no_gpus = subprocess.CompletedProcess([], 0, "", "")
        with mock.patch.object(MODULE.subprocess, "run", side_effect=[no_gpus]), \
                contextlib.redirect_stderr(io.StringIO()):
            self.assertNotEqual(MODULE.run_mps_check("abacus-run-1"), 0)

        query_failed = subprocess.CompletedProcess([], 9, "", "NVML failed")
        with mock.patch.object(MODULE.subprocess, "run", side_effect=[gpus_out, query_failed]), \
                contextlib.redirect_stderr(io.StringIO()):
            self.assertNotEqual(MODULE.run_mps_check("abacus-run-1"), 0)


if __name__ == "__main__":
    unittest.main()
