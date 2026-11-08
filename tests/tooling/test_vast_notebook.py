from __future__ import annotations

import contextlib
import importlib.util
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest import mock


SCRIPT = Path(__file__).resolve().parents[2] / "scripts/vast/serve_notebook.py"
SPEC = importlib.util.spec_from_file_location("vast_notebook", SCRIPT)
assert SPEC and SPEC.loader
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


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
        self.assertEqual(tail[:3], ["python", "-m", "nbconvert"])
        self.assertIn("--execute", tail)
        self.assertIn("--ExecutePreprocessor.allow_errors=False", tail)
        self.assertIn("--output-dir=/outputs/run-1", tail)
        self.assertEqual(tail[-1], "notebook/Abacus_Unified_STGNN_FINAL.ipynb")

    def test_execute_forwards_only_abacus_6a_settings(self) -> None:
        settings = {"ABACUS_6A_FULL": "1", "ABACUS_6A_PERIOD": "validation",
                    "ABACUS_6A_ROOT": "/tmp/wrong", "FRED_API_KEY": "secret", "PATH": "/x"}
        with mock.patch.object(MODULE.subprocess, "run", return_value=subprocess.CompletedProcess([], 0, self.image_id + "\n", "")), \
                mock.patch.dict(MODULE.os.environ, settings, clear=True):
            command = MODULE.execute_command(self.root, "run-1")
        envs = [command[i + 1] for i, part in enumerate(command) if part == "--env"]
        self.assertIn("ABACUS_6A_FULL=1", envs)
        self.assertIn("ABACUS_6A_PERIOD=validation", envs)
        self.assertIn("ABACUS_6A_ROOT=/outputs/run-1/six_a", envs)
        self.assertNotIn("ABACUS_6A_ROOT=/tmp/wrong", envs)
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
        self.assertEqual(record["settings"], {"ABACUS_6A_FULL": "1", "ABACUS_6A_ROOT": "/outputs/run-3/six_a"})

    def test_headless_run_preserves_fit_timing_separately_from_wrapper_timing(self) -> None:
        calls = 0

        def run(command, **kwargs):
            nonlocal calls
            calls += 1
            if calls == 4:
                envs = [command[i + 1] for i, part in enumerate(command) if part == "--env"]
                self.assertIn("ABACUS_6A_ROOT=/outputs/run-8/six_a", envs)
                fit_dir = self.root / "outputs" / "run-8" / "six_a"
                fit_dir.mkdir()
                (fit_dir / "timing.json").write_text('{"run_scope":"timing_subset"}\n', encoding="utf-8")
            return subprocess.CompletedProcess(command, 0,
                                               self.image_id + "\n" if calls == 1 else "GPU\n" if calls == 2 else
                                               "570.86.15\n" if calls == 3 else "", "")

        with mock.patch.object(MODULE.subprocess, "run", side_effect=run), \
                mock.patch.dict(MODULE.os.environ, {"ABACUS_6A_FULL": "1", "ABACUS_6A_TIMING_HORIZON": "1",
                                                   "ABACUS_6A_TIMING_FOLDS": "40,41,42,43"}, clear=True):
            self.assertEqual(MODULE.timed_execute(self.root, "run-8", monotonic=iter([0.0, 1.0]).__next__), 0)
        fit = json.loads((self.root / "outputs" / "run-8" / "six_a" / "timing.json").read_text())
        wrapper = json.loads((self.root / "outputs" / "run-8" / "timing.json").read_text())
        self.assertEqual(fit["run_scope"], "timing_subset")
        self.assertEqual(wrapper["exit_code"], 0)
        self.assertEqual(wrapper["settings"]["ABACUS_6A_TIMING_FOLDS"], "40,41,42,43")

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


if __name__ == "__main__":
    unittest.main()
