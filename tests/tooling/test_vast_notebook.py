from __future__ import annotations

import contextlib
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest import mock

from _vast_helpers import load_script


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


if __name__ == "__main__":
    unittest.main()
