from __future__ import annotations

import contextlib
import fnmatch
import io
import json
import os
import shlex
import shutil
import subprocess
import sys
import tempfile
import time
import unittest
import unittest.mock
from pathlib import Path
from typing import Any

from _vast_helpers import load_script

ROOT = Path(__file__).resolve().parents[2]
watch = load_script(ROOT / "scripts/vast/watch_run.py", "vast_watch_run")

OK = {"exit_code": 0}
TRACEBACK = "Traceback (most recent call last):\n  ...\nabacus_core.contracts.ContractViolation: fold 39 missing\n"
OOM = "torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 2.00 GiB\n"
NVML_TRACEBACK = (
    "Traceback (most recent call last):\n"
    "  File \"walkforward.py\", line 776, in _map_spawned\n"
    "RuntimeError: Can't initialize NVML\n"
)


class ClassifyTests(unittest.TestCase):
    def test_categories(self) -> None:
        self.assertEqual(watch.classify(OK, ""), "success")
        self.assertEqual(watch.classify({"exit_code": 1}, OOM), "infra")
        self.assertEqual(watch.classify({"exit_code": 137}, "Killed\n"), "infra")
        self.assertEqual(watch.classify({"exit_code": 1}, "nbclient DeadKernelError: Kernel died\n"), "infra")
        self.assertEqual(watch.classify({"exit_code": 1}, TRACEBACK), "code")
        self.assertEqual(watch.classify({"exit_code": 3}, "nothing recognisable"), "code")
        self.assertEqual(watch.classify({"exit_code": 124, "timed_out": True}, TRACEBACK), "halt")
        self.assertEqual(watch.classify({"exit_code": 1}, TRACEBACK, stalled=True), "infra")
        for tail in ("OSError: [Errno 28] No space left on device", "CUDA error: unspecified launch failure",
                     "torch.distributed.DistBackendError: NCCL error"):
            self.assertEqual(watch.classify({"exit_code": 1}, tail), "infra", tail)

    def test_oom_halves_workers_down_to_one(self) -> None:
        self.assertTrue(watch.is_oom(OOM))
        self.assertFalse(watch.is_oom("Killed"))
        self.assertEqual(watch.halved_workers({"ABACUS_6A_WORKERS": "4"})["ABACUS_6A_WORKERS"], "2")
        self.assertEqual(watch.halved_workers({"ABACUS_6A_WORKERS": "1"})["ABACUS_6A_WORKERS"], "1")
        self.assertEqual(watch.halved_workers({})["ABACUS_6A_WORKERS"], "2")

    def test_nvml_and_cuda_mps_tracebacks_classify_as_infra_not_code(self) -> None:
        tails = (
            NVML_TRACEBACK,
            "Traceback (most recent call last):\n  pynvml.NVMLError: NVML initialization failed\n",
            "Traceback (most recent call last):\n  RuntimeError: CUDA driver initialization failed\n",
            "Traceback (most recent call last):\n  RuntimeError: Found no CUDA-capable device\n",
            "Traceback (most recent call last):\n  RuntimeError: CUDA unavailable on worker\n",
            "Traceback (most recent call last):\n  AssertionError: torch.cuda.is_available() is False\n",
            "Traceback (most recent call last):\n  concurrent.futures.process.BrokenProcessPool: terminated\n",
            "Traceback (most recent call last):\n  RuntimeError: CUDA error: cudaErrorDevicesUnavailable\n",
            "Traceback (most recent call last):\n  nvidia-cuda-mps-server exited with status 1\n",
        )
        for tail in tails:
            self.assertEqual(watch.classify({"exit_code": 1}, tail), "infra", tail)
            self.assertFalse(watch.is_oom(tail), tail)

    def test_pytorch_nvml_env_var_in_traceback_is_not_infra(self) -> None:
        tail = (
            "Traceback (most recent call last):\n"
            "  File \"walkforward.py\", line 832, in _run\n"
            "WorkerSetupError: PYTORCH_NVML_BASED_CUDA_CHECK=1 mismatch in worker\n"
        )
        self.assertEqual(watch.classify({"exit_code": 1}, tail), "code")

    def test_mps_signatures_classify_as_infra_and_extract_cause(self) -> None:
        cases = (
            ("nvidia-cuda-mps-control failed to start\n", "nvidia-cuda-mps"),
            ("RuntimeError: CUDA_ERROR_MPS_CONNECTION_FAILED\n", "CUDA_ERROR_MPS"),
            ("RuntimeError: CUDA error: all CUDA-capable devices are busy or unavailable\n",
             "all CUDA-capable devices are busy"),
            ("error: MPS daemon failed to start on GPU 0\n", "MPS daemon failed to start"),
            ("error: MPS control socket /tmp/nvidia-mps-0/control did not appear within 30s\n",
             "MPS control socket"),
        )
        for tail, expected_cause in cases:
            self.assertEqual(watch.classify({"exit_code": 1}, tail), "infra", tail)
            self.assertEqual(watch.mps_failure_cause(tail), expected_cause, tail)
            self.assertFalse(watch.is_oom(tail), tail)

        for non_infra in (
            "WorkerSetupError: ABACUS_MPS_PIPE_PREFIX not set\n",
            "WorkerSetupError: MPS pipe directory /tmp/nvidia-mps-0 does not match GPU id 1\n",
        ):
            self.assertEqual(watch.classify({"exit_code": 1}, non_infra), "code", non_infra)
            self.assertIsNone(watch.mps_failure_cause(non_infra), non_infra)
            self.assertIsNone(watch.mps_failure_cause(non_infra, under_mps=True), non_infra)


class DecideTests(unittest.TestCase):
    def setUp(self) -> None:
        # Spend $10 at start, $2/h for 5 h per attempt, $50 extra: ceiling $70, one attempt $10.
        self.budget = watch.Budget.start(10.0, 2.0, 5.0, 50.0)
        self.caps = watch.Caps(infra_retries=2, code_fixes=1)

    def test_ceiling(self) -> None:
        self.assertEqual(self.budget.ceiling_usd, 70.0)
        self.assertTrue(self.budget.allows_another(60.0))
        self.assertFalse(self.budget.allows_another(60.01))
        self.assertFalse(self.budget.allows_another(None))

    def test_ceiling_never_exceeds_the_configured_total_cap(self) -> None:
        self.assertEqual(watch.Budget.start(10.0, 2.0, 5.0, 50.0, total_cap_usd=40.0).ceiling_usd, 40.0)
        self.assertEqual(watch.Budget.start(10.0, 2.0, 5.0, 50.0, total_cap_usd=None).ceiling_usd, 70.0)

    def test_actions(self) -> None:
        decide = watch.decide
        self.assertEqual(decide("success", watch.Used(), self.caps, self.budget, 999.0), "finish")
        self.assertEqual(decide("infra", watch.Used(infra=1), self.caps, self.budget, 20.0), "relaunch")
        self.assertEqual(decide("infra", watch.Used(infra=2), self.caps, self.budget, 20.0), "halt")
        self.assertEqual(decide("code", watch.Used(), self.caps, self.budget, 20.0), "fix")
        self.assertEqual(decide("code", watch.Used(fixes=1), self.caps, self.budget, 20.0), "halt")
        self.assertEqual(decide("infra", watch.Used(), self.caps, self.budget, 61.0), "halt")
        self.assertEqual(decide("code", watch.Used(), self.caps, self.budget, None), "halt")
        self.assertEqual(decide("halt", watch.Used(), self.caps, self.budget, 20.0), "halt")

    def test_default_infra_retries_is_three(self) -> None:
        self.assertEqual(watch.Caps().infra_retries, 3)


class LaunchAndArgumentTests(unittest.TestCase):
    def test_launch_line_is_detached_and_quoted(self) -> None:
        line = watch.launch_script("run-1", {"ABACUS_6A_FREEZE": "/outputs/a b;rm -rf ~"}, 6.0)
        self.assertIn("nohup setsid python3 scripts/vast/serve_notebook.py", line)
        self.assertIn("--execute run-1 --max-hours 6.0", line)
        self.assertNotIn("--mps", line)
        self.assertIn("ABACUS_6A_FREEZE='/outputs/a b;rm -rf ~'", line)
        self.assertTrue(line.rstrip().endswith("&"))

        mps_line = watch.launch_script("run-1", {"ABACUS_6A_FREEZE": "/outputs/x"}, 6.0, mps=True)
        self.assertIn("--execute run-1 --max-hours 6.0 --mps ", mps_line)

    def test_only_forwarded_settings_are_accepted(self) -> None:
        self.assertEqual(watch.parse_env(["ABACUS_6A_FULL=1"]), {"ABACUS_6A_FULL": "1"})
        self.assertEqual(
            watch.parse_env([
                "ABACUS_6A_FULL=1",
                "ABACUS_WORKER_GPUS=0,1,2,3",
                "ABACUS_MPS_PIPE_PREFIX=/tmp/nvidia-mps-",
            ]),
            {
                "ABACUS_6A_FULL": "1",
                "ABACUS_WORKER_GPUS": "0,1,2,3",
                "ABACUS_MPS_PIPE_PREFIX": "/tmp/nvidia-mps-",  # noqa: S108  # literal /tmp fixture path, never opened
            },
        )
        for bad in (
            "PATH=/x", "ABACUS_6A_FULL", "LD_PRELOAD=x", "ABACUS_6A_X;touch /tmp/p=1", "ABACUS_6A_ =1",
            "ABACUS_OTHER=1", "ABACUS_WORKER_GPUS", "ABACUS_MPS_PIPE_PREFIX", "ABACUS_BENCH_ROOT",
        ):
            with self.assertRaises(Exception):
                watch.parse_env([bad])

    def test_forwarded_vars_imported_from_serve_notebook_and_reach_launch_line(self) -> None:
        serve = load_script(ROOT / "scripts/vast/serve_notebook.py", "vast_serve_notebook_parity")
        self.assertFalse(hasattr(watch, "EXTRA_ENV_KEYS"))
        self.assertEqual(watch.FORWARDED_VARS, serve.FORWARDED_VARS)
        self.assertIs(watch.FORWARDED_VARS, watch._serve_notebook.FORWARDED_VARS)

        pairs = [f"{name}=/val/{idx}" for idx, name in enumerate(serve.FORWARDED_VARS)]
        parsed = watch.parse_env(pairs)
        self.assertEqual(set(parsed), set(serve.FORWARDED_VARS))

        bench_env = watch.parse_env([
            "ABACUS_BENCH_ROOT=/work/verification/6a-arm1-oos/root",
            "ABACUS_PHASE3_BUNDLE=/outputs/phase3",
            "OMP_NUM_THREADS=1",
        ])
        line = watch.launch_script("run-1", bench_env, 6.0)
        self.assertIn("ABACUS_BENCH_ROOT=/work/verification/6a-arm1-oos/root", line)
        self.assertIn("ABACUS_PHASE3_BUNDLE=/outputs/phase3", line)
        self.assertIn("OMP_NUM_THREADS=1", line)

        # Dynamically follows serve_notebook.FORWARDED_VARS rather than a stale copy.
        with unittest.mock.patch.object(watch._serve_notebook, "FORWARDED_VARS", ("ABACUS_BENCH_ROOT",)):
            self.assertEqual(watch.parse_env(["ABACUS_BENCH_ROOT=/x"]), {"ABACUS_BENCH_ROOT": "/x"})
            with self.assertRaises(watch.argparse.ArgumentTypeError):
                watch.parse_env(["OMP_NUM_THREADS=1"])

    def test_run_name_leaves_room_for_suffixes(self) -> None:
        self.assertIsNone(watch.RUN_NAME.fullmatch("x" * 49))
        self.assertTrue(watch.RUN_NAME.fullmatch("x" * 48))

    def test_cli_defaults_and_new_options(self) -> None:
        captured: dict[str, Any] = {}

        class DummyWatcher:
            def __init__(self, **kwargs: Any) -> None:
                captured.update(kwargs)

            def watch(self) -> str:
                return "success"

        with (
            unittest.mock.patch.object(watch, "Watcher", DummyWatcher),
            unittest.mock.patch.object(watch, "configured_total_cap", return_value=None),
        ):
            rc = watch.main(["--run", "run-1", "--max-hours", "4"])
            self.assertEqual(rc, 0)
            self.assertEqual(captured["interval"], 120.0)
            self.assertEqual(captured["caps"].infra_retries, 3)
            self.assertEqual(captured["heartbeat_max_age_minutes"], 10.0)
            self.assertEqual(captured["heartbeat_grace_minutes"], 20.0)
            self.assertIsNone(captured["heartbeat_file"])
            self.assertIsNone(captured["hc_target"])
            self.assertFalse(captured["mps"])
            self.assertTrue(captured["mps_fallback"])
            self.assertEqual(captured["sync_dir"], watch.REPO_ROOT / "vast-outputs" / "sync")

            captured.clear()
            rc = watch.main([
                "--run", "run-1", "--max-hours", "4", "--interval", "60",
                "--hc-target", "t2xy", "--heartbeat-file", "outputs/{run}/records/heartbeat.json",
                "--heartbeat-grace-minutes", "15",
                "--sync-dir", "/tmp/custom-sync",  # noqa: S108  # literal /tmp fixture path, never opened
                "--mps", "--no-mps-fallback",
            ])
            self.assertEqual(rc, 0)
            self.assertEqual(captured["interval"], 60.0)
            self.assertEqual(captured["hc_target"], "t2xy")
            self.assertEqual(captured["heartbeat_file"], "outputs/{run}/records/heartbeat.json")
            self.assertEqual(captured["heartbeat_grace_minutes"], 15.0)
            self.assertEqual(captured["sync_dir"], Path("/tmp/custom-sync"))  # noqa: S108  # literal /tmp fixture path, never opened
            self.assertTrue(captured["mps"])
            self.assertFalse(captured["mps_fallback"])

    def test_cli_box_and_cap_flags_and_env(self) -> None:
        captured: dict[str, Any] = {}

        class DummyWatcher:
            def __init__(self, **kwargs: Any) -> None:
                captured.update(kwargs)

            def watch(self) -> str:
                return "success"

        with tempfile.TemporaryDirectory() as tmp:
            config = Path(tmp) / "instance.json"
            config.write_text(json.dumps({"rental": {"max_total_usd": 100.0}}), encoding="utf-8")
            with (
                unittest.mock.patch.object(watch, "Watcher", DummyWatcher),
                unittest.mock.patch.object(watch, "CONFIG", config),
                unittest.mock.patch.dict(os.environ, {}, clear=False),
            ):
                os.environ.pop("ABACUS_VAST_MAX_HOURLY_USD", None)
                os.environ.pop("ABACUS_VAST_MAX_TOTAL_USD", None)
                rc = watch.main([
                    "--run", "run-1", "--max-hours", "4",
                    "--box", "spare", "--max-hourly-usd", "12", "--max-total-usd", "300",
                ])
                self.assertEqual(rc, 0)
                self.assertEqual(captured["total_cap_usd"], 300.0)
                self.assertEqual(captured["box"].box, "spare")
                self.assertEqual(captured["box"].max_hourly_usd, "12")
                self.assertEqual(captured["box"].max_total_usd, "300")
                self.assertEqual(captured["outputs_dir"], watch.REPO_ROOT / "vast-outputs" / "spare")
                self.assertEqual(captured["sync_dir"], watch.REPO_ROOT / "vast-outputs" / "sync" / "spare")
                self.assertEqual(captured["log_path"], watch.REPO_ROOT / "vast-outputs" / "spare" / "run-1.watch.md")

                captured.clear()
                rc = watch.main([
                    "--run", "run-1", "--max-hours", "4",
                    "--max-total-usd", "none", "--no-price-ceiling",
                ])
                self.assertEqual(rc, 0)
                self.assertIsNone(captured["total_cap_usd"])
                self.assertTrue(captured["box"].no_price_ceiling)

                with self.assertRaises(SystemExit) as cm:
                    watch.main(["--run", "run-1", "--max-hours", "4", "--max-total-usd", "none"])
                self.assertEqual(cm.exception.code, 2)

                with self.assertRaises(SystemExit) as cm2:
                    watch.main(["--run", "run-1", "--max-hours", "4", "--box", "../evil"])
                self.assertEqual(cm2.exception.code, 2)

    def test_cli_refuses_max_hours_above_configured_runtime_unless_caps_raised(self) -> None:
        captured: dict[str, Any] = {}

        class DummyWatcher:
            def __init__(self, **kwargs: Any) -> None:
                captured.update(kwargs)

            def watch(self) -> str:
                return "success"

        with tempfile.TemporaryDirectory() as tmp:
            config = Path(tmp) / "instance.json"
            config.write_text(
                json.dumps({"rental": {"max_total_usd": 100.0, "max_runtime_hours": 12.0}}),
                encoding="utf-8",
            )
            with (
                unittest.mock.patch.object(watch, "Watcher", DummyWatcher),
                unittest.mock.patch.object(watch, "CONFIG", config),
                unittest.mock.patch.dict(os.environ, {}, clear=False),
            ):
                os.environ.pop("ABACUS_VAST_MAX_HOURLY_USD", None)
                os.environ.pop("ABACUS_VAST_MAX_TOTAL_USD", None)
                with self.assertRaises(SystemExit) as cm:
                    watch.main(["--run", "run-1", "--max-hours", "24"])
                self.assertEqual(cm.exception.code, 2)

                # Price flags alone must NOT bypass max_runtime_hours.
                for extra in (
                    ["--max-total-usd", "500"],
                    ["--max-hourly-usd", "10"],
                    ["--no-price-ceiling"],
                ):
                    with self.assertRaises(SystemExit) as cm_price:
                        watch.main(["--run", "run-1", "--max-hours", "24", *extra])
                    self.assertEqual(cm_price.exception.code, 2, extra)

                # Only explicit --allow-over-max-runtime overrides configured max_runtime_hours.
                rc = watch.main([
                    "--run", "run-1", "--max-hours", "24",
                    "--max-total-usd", "500", "--allow-over-max-runtime",
                ])
                self.assertEqual(rc, 0)
                self.assertNotIn("max_runtime_hours", captured)

    def test_configured_hourly_cap_precedence_and_no_price_ceiling(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            config = Path(tmp) / "instance.json"
            config.write_text(json.dumps({"rental": {"max_hourly_usd": 4.5}}), encoding="utf-8")
            with unittest.mock.patch.object(watch, "CONFIG", config):
                self.assertEqual(watch.configured_hourly_cap(environ={}), 4.5)
                self.assertEqual(
                    watch.configured_hourly_cap(environ={"ABACUS_VAST_MAX_HOURLY_USD": "8.0"}),
                    8.0,
                )
                self.assertEqual(
                    watch.configured_hourly_cap("12.5", environ={"ABACUS_VAST_MAX_HOURLY_USD": "8.0"}),
                    12.5,
                )
                self.assertIsNone(watch.configured_hourly_cap(no_price_ceiling=True, environ={}))
                self.assertIsNone(watch.configured_hourly_cap("none", no_price_ceiling=True, environ={}))

    def test_cli_honours_abacus_vast_outputs_env_and_validates_workers(self) -> None:
        captured: dict[str, Any] = {}

        class DummyWatcher:
            def __init__(self, **kwargs: Any) -> None:
                captured.update(kwargs)

            def watch(self) -> str:
                return "success"

        with (
            unittest.mock.patch.object(watch, "Watcher", DummyWatcher),
            unittest.mock.patch.object(watch, "configured_total_cap", return_value=None),
            unittest.mock.patch.object(watch, "configured_max_runtime_hours", return_value=None),
            unittest.mock.patch.dict(os.environ, {"ABACUS_VAST_OUTPUTS": "/tmp/custom-vast-out"}),  # noqa: S108  # literal /tmp fixture path, never opened
        ):
            rc = watch.main(["--run", "run-1", "--max-hours", "4", "--box", "spare"])
            self.assertEqual(rc, 0)
            self.assertEqual(captured["outputs_dir"], Path("/tmp/custom-vast-out/spare"))  # noqa: S108  # literal /tmp fixture path, never opened
            self.assertEqual(captured["sync_dir"], Path("/tmp/custom-vast-out/sync/spare"))  # noqa: S108  # literal /tmp fixture path, never opened
            self.assertEqual(captured["log_path"], Path("/tmp/custom-vast-out/spare/run-1.watch.md"))  # noqa: S108  # literal /tmp fixture path, never opened

            for bad_workers in ("ABACUS_6A_WORKERS=abc", "ABACUS_6A_WORKERS=0", "ABACUS_6A_WORKERS=-2"):
                with self.assertRaises(SystemExit) as cm:
                    watch.main(["--run", "run-1", "--max-hours", "4", "--env", bad_workers])
                self.assertEqual(cm.exception.code, 2)

    def test_cli_refuses_unreadable_config_without_total_cap_override(self) -> None:
        class DummyWatcher:
            def __init__(self, **_kwargs: Any) -> None:
                pass

            def watch(self) -> str:
                return "success"

        with (
            tempfile.TemporaryDirectory() as tmp,
            unittest.mock.patch.object(watch, "Watcher", DummyWatcher),
            unittest.mock.patch.object(watch, "CONFIG", Path(tmp) / "missing.json"),
            unittest.mock.patch.dict(os.environ, {}, clear=False),
        ):
            os.environ.pop("ABACUS_VAST_MAX_TOTAL_USD", None)
            os.environ.pop("ABACUS_VAST_MAX_HOURLY_USD", None)
            with self.assertRaises(SystemExit) as cm:
                watch.main(["--run", "run-1", "--max-hours", "4"])
            self.assertEqual(cm.exception.code, 2)

            # Explicit flag, env var, or --no-price-ceiling allows running without config.
            self.assertEqual(watch.main(["--run", "run-1", "--max-hours", "4", "--max-total-usd", "200"]), 0)
            self.assertEqual(watch.main(["--run", "run-1", "--max-hours", "4", "--no-price-ceiling"]), 0)
            with unittest.mock.patch.dict(os.environ, {"ABACUS_VAST_MAX_TOTAL_USD": "200"}):
                self.assertEqual(watch.main(["--run", "run-1", "--max-hours", "4"]), 0)

    def test_cli_rejects_non_finite_float_flags(self) -> None:
        class DummyWatcher:
            def __init__(self, **_kwargs: Any) -> None:
                pass

            def watch(self) -> str:
                return "success"

        with (
            unittest.mock.patch.object(watch, "Watcher", DummyWatcher),
            unittest.mock.patch.object(watch, "configured_total_cap", return_value=100.0),
            unittest.mock.patch.object(watch, "configured_hourly_cap", return_value=5.0),
            unittest.mock.patch.object(watch, "configured_max_runtime_hours", return_value=None),
        ):
            bad_cases = [
                ["--max-hours", "nan"],
                ["--max-hours", "inf"],
                ["--max-hours", "-inf"],
                ["--max-hours", "4", "--extra-usd", "nan"],
                ["--max-hours", "4", "--extra-usd", "inf"],
                ["--max-hours", "4", "--extra-usd", "-1"],
                ["--max-hours", "4", "--interval", "nan"],
                ["--max-hours", "4", "--interval", "inf"],
                ["--max-hours", "4", "--stall-minutes", "nan"],
                ["--max-hours", "4", "--stall-minutes", "0"],
                ["--max-hours", "4", "--heartbeat-max-age-minutes", "inf"],
                ["--max-hours", "4", "--heartbeat-grace-minutes", "nan"],
                ["--max-hours", "4", "--mps-check-delay-seconds", "inf"],
                ["--max-hours", "4", "--mps-check-deadline-seconds", "nan"],
            ]
            for extra in bad_cases:
                with self.subTest(args=extra), self.assertRaises(SystemExit) as cm:
                    watch.main(["--run", "run-1", *extra])
                self.assertEqual(cm.exception.code, 2, extra)


class ProbeScriptTests(unittest.TestCase):
    def run_probe(
        self,
        home: Path,
        bin_dir: str = "empty-bin",
        heartbeat_file: str | None = None,
        records_root: str | None = None,
    ) -> dict:
        env = {"HOME": str(home), "PATH": str(home / bin_dir)}
        cmd = [sys.executable, "-", "run-1"]
        if heartbeat_file is not None or records_root is not None:
            cmd.append(heartbeat_file or "")
        if records_root is not None:
            cmd.append(records_root)
        result = subprocess.run(cmd, input=watch.PROBE_PY, capture_output=True,
                                text=True, env=env, check=True)
        return json.loads(result.stdout)

    def test_probe_reads_timing_and_tails_without_docker(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp)
            run = home / "abacus/outputs/run-1"
            run.mkdir(parents=True)
            (run / "notebook.log").write_text("cell 3/9 start\n" + TRACEBACK, encoding="utf-8")
            (run / "run.log").write_text("container says hi\n", encoding="utf-8")
            value = self.run_probe(home)
            self.assertIsNone(value["timing"])
            self.assertFalse(value["alive"])
            self.assertEqual(value["log_size"], (run / "notebook.log").stat().st_size)
            self.assertIn("ContractViolation", value["tail"])
            self.assertIn("container says hi", value["tail"])
            (run / "timing.json").write_text(json.dumps({"exit_code": 0}), encoding="utf-8")
            self.assertEqual(self.run_probe(home)["timing"], {"exit_code": 0})

    def test_probe_sums_the_run_container_cpu_time(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp)
            (home / "bin").mkdir()
            docker = home / "bin" / "docker"
            docker.write_text('#!/bin/sh\n[ "$1" = top ] && [ "$2" = abacus-run-run-1 ] && '
                              'printf "TIME\\n00:01:30\\n1-00:00:10\\n02:00\\n" && exit 0\n'
                              '[ "$1" = ps ] && echo abc123\n', encoding="utf-8")
            docker.chmod(0o755)
            value = self.run_probe(home, "bin")
            self.assertEqual(value["cpu_seconds"], 90 + 86410 + 120)
            self.assertTrue(value["alive"])

    def test_probe_reports_heartbeat_age_for_default_and_custom_path(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp)
            run = home / "abacus/outputs/run-1"
            run.mkdir(parents=True)
            self.assertIsNone(self.run_probe(home)["heartbeat_age_seconds"])

            hb = run / "heartbeat.json"
            hb.write_text(json.dumps({"utc": "2026-12-07T00:00:00Z"}), encoding="utf-8")
            old = time.time() - 900
            os.utime(hb, (old, old))
            age = self.run_probe(home)["heartbeat_age_seconds"]
            self.assertIsNotNone(age)
            self.assertGreaterEqual(age, 890.0)

            custom = run / "records/heartbeat.json"
            custom.parent.mkdir(parents=True)
            custom.write_text(json.dumps({"utc": "2026-12-07T12:00:00Z"}), encoding="utf-8")
            custom_age = self.run_probe(home, heartbeat_file="outputs/run-1/records/heartbeat.json")["heartbeat_age_seconds"]
            self.assertIsNotNone(custom_age)
            self.assertLess(custom_age, 60.0)

    def test_probe_reports_run_log_exists_and_container_exists(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp)
            before = self.run_probe(home)
            self.assertFalse(before["run_log_exists"])
            self.assertFalse(before["container_exists"])

            run = home / "abacus/outputs/run-1"
            run.mkdir(parents=True)
            (run / "run.log").write_text("", encoding="utf-8")
            with_log = self.run_probe(home)
            self.assertTrue(with_log["run_log_exists"])
            self.assertFalse(with_log["container_exists"])

            (home / "bin").mkdir()
            docker = home / "bin" / "docker"
            # Exited container: `docker ps -a -q` returns id, `docker ps -q` does not.
            docker.write_text(
                '#!/bin/sh\n'
                'if [ "$1" = ps ] && [ "$2" = -a ]; then echo abc123; exit 0; fi\n'
                'exit 0\n',
                encoding="utf-8",
            )
            docker.chmod(0o755)
            with_exited = self.run_probe(home, "bin")
            self.assertFalse(with_exited["alive"])
            self.assertTrue(with_exited["container_exists"])

    def test_probe_detects_records_and_reads_launch_metadata(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp)
            run = home / "abacus/outputs/run-1"
            run.mkdir(parents=True)
            empty = self.run_probe(home)
            self.assertFalse(empty["has_records"])
            self.assertIsNone(empty["launch_meta"])

            # Hidden temp file does not count as a record; real job/sentinel record does.
            rec_dir = home / "abacus/outputs/run-1/root/sentinel-records"
            rec_dir.mkdir(parents=True)
            (rec_dir / ".job1.pkl.tmp").write_bytes(b"tmp")
            self.assertFalse(self.run_probe(home, records_root="outputs/run-1/root")["has_records"])
            (rec_dir / "job1.pkl").write_bytes(b"done")
            self.assertTrue(self.run_probe(home, records_root="outputs/run-1/root")["has_records"])

            meta = {"env": {"ABACUS_6A_WORKERS": "4"}, "mps": True, "max_hours": 5.0, "source_sha": "a" * 40}
            (run / "launch.json").write_text(json.dumps(meta), encoding="utf-8")
            self.assertEqual(self.run_probe(home)["launch_meta"], meta)


class BoxTests(unittest.TestCase):
    def runner(self, stdout: str, code: int = 0):
        def run(command, **kwargs):
            self.commands.append(command)
            return subprocess.CompletedProcess(command, code, stdout, "")
        self.commands: list = []
        return run

    def test_status_keeps_an_unknown_spend_unknown(self) -> None:
        value = {"actual_status": "running", "listed_hourly_usd": 0.5, "cost_visibility": {"estimated_spend_usd": None}}
        box = watch.Box(self.runner(json.dumps(value)))
        self.assertEqual(box.status(), {"actual_status": "running", "spend_usd": None, "hourly_usd": 0.5})
        self.assertEqual(watch.Box(self.runner("", code=2)).status(), {})

    def test_resolve_reads_host_and_port_every_time(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            state = Path(tmp) / "state.json"
            state.write_text(json.dumps({"instance_id": 123}), encoding="utf-8")
            with unittest.mock.patch.object(watch, "STATE_FILE", state):
                box = watch.Box(self.runner("ssh://root@203.0.113.7:2222\n"))
                self.assertTrue(box.resolve())
                self.assertEqual((box.host, box.port), ("203.0.113.7", "2222"))
                self.assertEqual(self.commands[-1][-2:], ["ssh-url", "123"])
                box.run_cmd = self.runner("ssh://root@198.51.100.9:4444\n")
                self.assertTrue(box.resolve())
                self.assertEqual((box.host, box.port), ("198.51.100.9", "4444"))
                box.run_cmd = self.runner("no url here")
                self.assertFalse(box.resolve())

    def test_probe_forwards_custom_heartbeat_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            state = Path(tmp) / "state.json"
            state.write_text(json.dumps({"instance_id": 123}), encoding="utf-8")
            seen: list[list[str]] = []
            payload = json.dumps({
                "timing": None, "log_size": 12, "tail": "", "alive": True,
                "cpu_seconds": 3.0, "heartbeat_age_seconds": 45.0,
            })

            def runner(command: list[str], **_kwargs: Any) -> subprocess.CompletedProcess[str]:
                seen.append(command)
                if "ssh-url" in command:
                    return subprocess.CompletedProcess(command, 0, "ssh://root@203.0.113.7:2222\n", "")
                return subprocess.CompletedProcess(command, 0, payload, "")

            with unittest.mock.patch.object(watch, "STATE_FILE", state):
                box = watch.Box(runner)
                probe = box.probe("run-1", "outputs/run-1/records/heartbeat.json")
                self.assertIsNotNone(probe)
                self.assertEqual(probe.heartbeat_age_seconds, 45.0)
                self.assertIn("outputs/run-1/records/heartbeat.json", seen[-1][-1])

    def test_box_label_routes_state_file_and_all_helper_calls(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            state_dir = Path(tmp)
            default_state = state_dir / "vast-instance.json"
            default_state.write_text(json.dumps({"instance_id": 111}), encoding="utf-8")
            (state_dir / "spare.json").write_text(json.dumps({"instance_id": 222}), encoding="utf-8")
            seen: list[list[str]] = []

            def runner(command: list[str], **_kwargs: Any) -> subprocess.CompletedProcess[str]:
                seen.append(command)
                if "ssh-url" in command:
                    return subprocess.CompletedProcess(command, 0, "ssh://root@203.0.113.9:3333\n", "")
                if "status" in command:
                    return subprocess.CompletedProcess(command, 0, json.dumps({"actual_status": "running"}), "")
                return subprocess.CompletedProcess(command, 0, "", "")

            with unittest.mock.patch.object(watch, "STATE_FILE", default_state):
                box = watch.Box(runner, box="spare")
                self.assertTrue(box.resolve())
                self.assertEqual(seen[-1][-2:], ["ssh-url", "222"])
                box.status()
                self.assertIn("--box", seen[-1])
                self.assertEqual(seen[-1][seen[-1].index("--box") + 1], "spare")
                self.assertTrue(box.fetch("run-1"))
                self.assertIn("--box", seen[-1])
                self.assertEqual(seen[-1][seen[-1].index("--box") + 1], "spare")
                self.assertTrue(box.restage())
                self.assertIn("--box", seen[-1])
                self.assertEqual(seen[-1][seen[-1].index("--box") + 1], "spare")

    def test_cap_args_forwarded_to_status_fetch_and_restage(self) -> None:
        seen: list[list[str]] = []

        def runner(command: list[str], **_kwargs: Any) -> subprocess.CompletedProcess[str]:
            seen.append(command)
            return subprocess.CompletedProcess(command, 0, "{}", "")

        box = watch.Box(runner, box="spare", max_hourly_usd="12", max_total_usd="300")
        box.status()
        box.fetch("run-1")
        box.restage()
        self.assertEqual(len(seen), 3)
        for cmd in seen:
            self.assertIn("--box", cmd)
            self.assertEqual(cmd[cmd.index("--box") + 1], "spare")
            self.assertIn("--max-hourly-usd", cmd)
            self.assertEqual(cmd[cmd.index("--max-hourly-usd") + 1], "12")
            self.assertIn("--max-total-usd", cmd)
            self.assertEqual(cmd[cmd.index("--max-total-usd") + 1], "300")

        seen.clear()
        box_none = watch.Box(runner, max_total_usd="none", no_price_ceiling=True)
        box_none.restage()
        self.assertIn("--max-total-usd", seen[0])
        self.assertEqual(seen[0][seen[0].index("--max-total-usd") + 1], "none")
        self.assertIn("--no-price-ceiling", seen[0])

    def test_configured_total_cap_respects_flag_env_config_and_none(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            config = Path(tmp) / "instance.json"
            config.write_text(json.dumps({"rental": {"max_total_usd": 100.0}}), encoding="utf-8")
            with unittest.mock.patch.object(watch, "CONFIG", config):
                self.assertEqual(watch.configured_total_cap(environ={}), 100.0)
                self.assertEqual(
                    watch.configured_total_cap(environ={"ABACUS_VAST_MAX_TOTAL_USD": "300"}),
                    300.0,
                )
                self.assertEqual(
                    watch.configured_total_cap(max_total_usd="450", environ={"ABACUS_VAST_MAX_TOTAL_USD": "300"}),
                    450.0,
                )
                self.assertIsNone(
                    watch.configured_total_cap(max_total_usd="none", no_price_ceiling=True, environ={}),
                )
                with self.assertRaises(ValueError):
                    watch.configured_total_cap(max_total_usd="none", no_price_ceiling=False, environ={})

    def test_restage_passes_provisional_only_when_requested(self) -> None:
        seen: list[list[str]] = []

        def runner(command: list[str], **_kwargs: Any) -> subprocess.CompletedProcess[str]:
            seen.append(command)
            return subprocess.CompletedProcess(command, 0, "", "")

        box = watch.Box(runner, box="spare")
        self.assertTrue(box.restage())
        self.assertNotIn("--provisional", seen[-1])
        self.assertTrue(box.restage(provisional=True))
        self.assertIn("--provisional", seen[-1])
        self.assertIn("up", seen[-1])

    def test_box_config_override_routes_status_and_restage_env(self) -> None:
        seen: list[tuple[list[str], dict[str, str] | None]] = []

        def runner(command: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
            seen.append((command, kwargs.get("env")))
            return subprocess.CompletedProcess(command, 0, "{}", "")

        custom_cfg = Path("/tmp/instance.spare.json")  # noqa: S108  # literal /tmp fixture path, never opened
        box = watch.Box(runner, box="spare")
        box.config = custom_cfg
        box.status()
        self.assertEqual(seen[-1][0][seen[-1][0].index("--config") + 1], str(custom_cfg))
        box.restage(provisional=True)
        self.assertIsNotNone(seen[-1][1])
        assert seen[-1][1] is not None
        self.assertEqual(seen[-1][1]["ABACUS_VAST_CONFIG"], str(custom_cfg))

    def test_ssh_and_rsync_include_abacus_vast_ssh_key(self) -> None:
        seen: list[list[str]] = []

        def runner(command: list[str], **_kwargs: Any) -> subprocess.CompletedProcess[str]:
            seen.append(command)
            if "ssh-url" in command:
                return subprocess.CompletedProcess(command, 0, "ssh://root@203.0.113.7:2222\n", "")
            return subprocess.CompletedProcess(command, 0, "", "")

        with tempfile.TemporaryDirectory() as tmp:
            state = Path(tmp) / "state.json"
            state.write_text(json.dumps({"instance_id": 123}), encoding="utf-8")
            with (
                unittest.mock.patch.object(watch, "STATE_FILE", state),
                unittest.mock.patch.dict(os.environ, {"ABACUS_VAST_SSH_KEY": "/tmp/vast_id_ed25519"}),  # noqa: S108  # literal /tmp fixture path, never opened
            ):
                box = watch.Box(runner)
                box.host, box.port = "203.0.113.7", "2222"
                box.ssh("true")
                ssh_cmd = seen[-1]
                self.assertIn("-i", ssh_cmd)
                self.assertEqual(ssh_cmd[ssh_cmd.index("-i") + 1], "/tmp/vast_id_ed25519")  # noqa: S108  # literal /tmp fixture path, never opened

                seen.clear()
                box.sync("run-1", Path(tmp) / "sync")
                rsync_cmd = next(cmd for cmd in seen if Path(cmd[0]).name == "rsync")
                transport = rsync_cmd[rsync_cmd.index("-e") + 1]
                self.assertIn("-i /tmp/vast_id_ed25519", transport)

    def test_parse_cap_value_reuses_manage_parser(self) -> None:
        with unittest.mock.patch.object(
            watch._vast_manage, "_parse_cap_value", side_effect=watch._vast_manage.PlanError("from manage")
        ) as spy:
            with self.assertRaisesRegex(ValueError, "from manage"):
                watch.parse_cap_value("bad", flag_name="--max-total-usd", no_price_ceiling=False)
            spy.assert_called_once()

    def test_box_mps_check_invokes_serve_notebook_mps_check(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            state = Path(tmp) / "state.json"
            state.write_text(json.dumps({"instance_id": 123}), encoding="utf-8")
            seen: list[list[str]] = []
            rc_and_out = [(0, "gpu0: ok\ngpu1: ok\n"), (1, "gpu1: missing nvidia-cuda-mps-server\n")]

            def runner(command: list[str], **_kwargs: Any) -> subprocess.CompletedProcess[str]:
                seen.append(command)
                if "ssh-url" in command:
                    return subprocess.CompletedProcess(command, 0, "ssh://root@203.0.113.7:2222\n", "")
                code, out = rc_and_out.pop(0)
                return subprocess.CompletedProcess(command, code, out, "")

            with unittest.mock.patch.object(watch, "STATE_FILE", state):
                box = watch.Box(runner)
                ok1, detail1 = box.mps_check("run-1")
                self.assertTrue(ok1)
                self.assertIn("gpu0: ok", detail1)
                self.assertIn(
                    "python3 scripts/vast/serve_notebook.py mps-check --container abacus-run-run-1",
                    seen[-1][-1],
                )
                ok2, detail2 = box.mps_check("run-1")
                self.assertFalse(ok2)
                self.assertIn("missing nvidia-cuda-mps-server", detail2)


class LaunchConfirmTests(unittest.TestCase):
    """Box.launch confirms startup by probing after launch SSH regardless of SSH exit code."""

    def _make_box_and_runner(
        self,
        tmp: Path,
        *,
        launch_rc: int,
        probes: list[dict[str, Any] | None],
        status_payload: dict[str, Any] | None = None,
    ) -> tuple[Any, list[str], list[float]]:
        state = tmp / "state.json"
        state.write_text(json.dumps({"instance_id": 123}), encoding="utf-8")
        launch_cmds: list[str] = []
        written_meta: list[dict[str, Any]] = []
        sleeps: list[float] = []
        queue = list(probes)
        status_json = json.dumps(
            status_payload
            or {
                "actual_status": "running",
                "listed_hourly_usd": 2.0,
                "cost_visibility": {"estimated_spend_usd": 10.0},
            }
        )

        def runner(command: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
            result = subprocess.CompletedProcess(command, 0, "", "")
            if "ssh-url" in command:
                result = subprocess.CompletedProcess(command, 0, "ssh://root@203.0.113.7:2222\n", "")
            elif any(part.endswith("manage.py") for part in command):
                result = subprocess.CompletedProcess(command, 0, status_json, "")
            elif any(part.endswith("session.sh") for part in command) and "fetch" in command:
                result = subprocess.CompletedProcess(command, 0, "", "")
            elif command[0] == "ssh" and kwargs.get("input") == watch.PROBE_PY:
                item = queue.pop(0) if queue else None
                result = (
                    subprocess.CompletedProcess(command, 255, "", "ssh unreachable")
                    if item is None
                    else subprocess.CompletedProcess(command, 0, json.dumps(item), "")
                )
            elif command[0] == "ssh" and kwargs.get("input") == getattr(watch, "WRITE_LAUNCH_META_PY", object()):
                # Remote cmd is: python3 - <run> <json>
                parts = shlex.split(command[-1])
                written_meta.append(json.loads(parts[-1]))
            elif command[0] == "ssh" and "serve_notebook.py" in command[-1]:
                launch_cmds.append(command[-1])
                result = subprocess.CompletedProcess(command, launch_rc, "", "ssh dropped" if launch_rc else "")
            elif command[0] == "vastai":
                result = subprocess.CompletedProcess(command, 1, "", "")
            return result

        box = watch.Box(runner, sleep=sleeps.append)
        box._test_written_meta = written_meta  # type: ignore[attr-defined]
        return (box, state), launch_cmds, sleeps

    def _probe_dict(
        self,
        *,
        alive: bool = False,
        run_log_exists: bool = False,
        container_exists: bool = False,
        timing: dict[str, Any] | None = None,
        launch_meta: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        return {
            "timing": timing,
            "log_size": 10 if (alive or timing is not None) else 0,
            "tail": "",
            "alive": alive,
            "cpu_seconds": 0.0,
            "heartbeat_age_seconds": 5.0 if alive else None,
            "run_log_exists": run_log_exists,
            "container_exists": container_exists,
            "launch_meta": launch_meta,
        }

    def test_launch_rc_255_confirmed_by_probe_watches_run_to_success(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            probes: list[dict[str, Any] | None] = [
                self._probe_dict(),  # pre-launch check: nothing exists
                None,  # first confirm probe after rc 255: SSH blip
                self._probe_dict(alive=True, run_log_exists=True, container_exists=True),  # confirmed!
                self._probe_dict(alive=True, run_log_exists=True, container_exists=True),  # wait poll 1
                self._probe_dict(timing=OK, run_log_exists=True, container_exists=True),  # wait poll 2: done
            ]
            (box, state), launch_cmds, box_sleeps = self._make_box_and_runner(tmp_path, launch_rc=255, probes=probes)
            alerts: list[str] = []
            now = [0.0]

            def wsleep(sec: float) -> None:
                now[0] += sec

            with unittest.mock.patch.object(watch, "STATE_FILE", state):
                watcher = watch.Watcher(
                    run="run-1", env={"ABACUS_6A_WORKERS": "4"}, max_hours=5.0, box=box,
                    log_path=tmp_path / "watch.md", outputs_dir=tmp_path,
                    fixer=lambda *_: None, set_sha=lambda *_: tmp_path / "bak",
                    notifier=alerts.append, sleep=wsleep, clock=lambda: now[0], interval=120.0,
                )
                outcome = watcher.loop()

            self.assertEqual(outcome, "success")
            self.assertEqual(len(launch_cmds), 1)
            self.assertEqual(box_sleeps, [watch.LAUNCH_CONFIRM_DELAYS[0]])
            log = (tmp_path / "watch.md").read_text(encoding="utf-8")
            self.assertIn("launched `run-1`", log)
            self.assertNotIn("could not launch", log)

    def test_launch_rc_255_with_nothing_started_reports_could_not_launch(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            not_started = self._probe_dict()
            probes: list[dict[str, Any] | None] = [not_started] * (len(watch.LAUNCH_CONFIRM_DELAYS) + 2)
            (box, state), launch_cmds, box_sleeps = self._make_box_and_runner(tmp_path, launch_rc=255, probes=probes)
            alerts: list[str] = []

            with unittest.mock.patch.object(watch, "STATE_FILE", state):
                watcher = watch.Watcher(
                    run="run-1", env={"ABACUS_6A_WORKERS": "4"}, max_hours=5.0, box=box,
                    log_path=tmp_path / "watch.md", outputs_dir=tmp_path,
                    fixer=lambda *_: None, set_sha=lambda *_: tmp_path / "bak",
                    notifier=alerts.append, sleep=lambda _: None, clock=lambda: 0.0, interval=120.0,
                )
                outcome = watcher.loop()

            self.assertEqual(outcome, "halt")
            self.assertEqual(len(launch_cmds), 1)
            self.assertEqual(tuple(box_sleeps), watch.LAUNCH_CONFIRM_DELAYS)
            self.assertGreaterEqual(sum(box_sleeps), 90.0)
            self.assertLessEqual(sum(box_sleeps), 180.0)
            log = (tmp_path / "watch.md").read_text(encoding="utf-8")
            self.assertIn("could not launch `run-1`", log)
            self.assertTrue(any("could not launch `run-1`" in a for a in alerts))

    def test_launch_rc_0_still_confirms_via_probe_and_accepts_run_log_alone(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            # rc 0 with only run.log present -> confirmed started
            probes_ok: list[dict[str, Any] | None] = [
                self._probe_dict(),
                self._probe_dict(run_log_exists=True),
            ]
            (box_ok, state_ok), cmds_ok, _ = self._make_box_and_runner(tmp_path, launch_rc=0, probes=probes_ok)
            with unittest.mock.patch.object(watch, "STATE_FILE", state_ok):
                self.assertTrue(box_ok.launch("run-1", {}, 5.0))
            self.assertEqual(len(cmds_ok), 1)

            # rc 0 with nothing started across all retries -> not launched
            probes_fail: list[dict[str, Any] | None] = [self._probe_dict()] * (len(watch.LAUNCH_CONFIRM_DELAYS) + 2)
            (box_fail, state_fail), cmds_fail, sleeps_fail = self._make_box_and_runner(
                tmp_path, launch_rc=0, probes=probes_fail
            )
            with unittest.mock.patch.object(watch, "STATE_FILE", state_fail):
                self.assertFalse(box_fail.launch("run-1", {}, 5.0))
            self.assertEqual(len(cmds_fail), 1)
            self.assertEqual(tuple(sleeps_fail), watch.LAUNCH_CONFIRM_DELAYS)

    def test_launch_never_relaunches_while_container_exists(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            cfg = tmp_path / "instance.json"
            cfg.write_text(json.dumps({"source_sha": "a" * 40}), encoding="utf-8")
            matching = {"env": {}, "mps": False, "max_hours": 5.0, "source_sha": "a" * 40}
            # Running container already exists with matching launch.json -> adopt without issuing launch_script
            probes_alive: list[dict[str, Any] | None] = [
                self._probe_dict(alive=True, container_exists=True, run_log_exists=True, launch_meta=matching),
            ]
            (box_a, state_a), cmds_a, sleeps_a = self._make_box_and_runner(tmp_path, launch_rc=0, probes=probes_alive)
            box_a.config = cfg
            with unittest.mock.patch.object(watch, "STATE_FILE", state_a):
                self.assertTrue(box_a.launch("run-1", {}, 5.0))
                self.assertTrue(box_a.last_launch_adopted)
            self.assertEqual(cmds_a, [])
            self.assertEqual(sleeps_a, [])

            # Exited container already exists -> refuse without issuing launch_script
            probes_dead: list[dict[str, Any] | None] = [
                self._probe_dict(alive=False, container_exists=True),
            ]
            (box_d, state_d), cmds_d, sleeps_d = self._make_box_and_runner(tmp_path, launch_rc=0, probes=probes_dead)
            box_d.config = cfg
            with unittest.mock.patch.object(watch, "STATE_FILE", state_d):
                self.assertFalse(box_d.launch("run-1", {}, 5.0))
            self.assertEqual(cmds_d, [])
            self.assertEqual(sleeps_d, [])

    def test_launch_writes_metadata_and_adoption_verifies_or_alarms_on_mismatch(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            cfg = tmp_path / "instance.json"
            cfg.write_text(json.dumps({"source_sha": "b" * 40}), encoding="utf-8")
            expected_meta = {
                "env": {"ABACUS_6A_WORKERS": "4"},
                "mps": True,
                "max_hours": 5.0,
                "source_sha": "b" * 40,
            }

            # 1. Fresh launch writes launch.json and logs 'launched'.
            probes_fresh: list[dict[str, Any] | None] = [
                self._probe_dict(),
                self._probe_dict(alive=True, run_log_exists=True, container_exists=True),
                self._probe_dict(timing=OK, run_log_exists=True, container_exists=True),
            ]
            (box_f, state_f), cmds_f, _ = self._make_box_and_runner(tmp_path, launch_rc=0, probes=probes_fresh)
            box_f.config = cfg
            with unittest.mock.patch.object(watch, "STATE_FILE", state_f):
                w_fresh = watch.Watcher(
                    run="run-1", env={"ABACUS_6A_WORKERS": "4"}, max_hours=5.0, mps=True, box=box_f,
                    log_path=tmp_path / "fresh.md", outputs_dir=tmp_path,
                    fixer=lambda *_: None, set_sha=lambda *_: tmp_path / "bak",
                    notifier=lambda _: None, sleep=lambda _: None, clock=lambda: 0.0, interval=120.0,
                )
                self.assertEqual(w_fresh.loop(), "success")
            self.assertEqual(len(cmds_f), 1)
            self.assertEqual(box_f._test_written_meta, [expected_meta])  # type: ignore[attr-defined]
            fresh_log = (tmp_path / "fresh.md").read_text(encoding="utf-8")
            self.assertIn("launched `run-1`", fresh_log)
            self.assertNotIn("adopted `run-1`", fresh_log)

            # 2. Adopting a live run with matching launch.json logs 'adopted' (not 'launched') and watches.
            probes_adopt: list[dict[str, Any] | None] = [
                self._probe_dict(alive=True, container_exists=True, run_log_exists=True, launch_meta=expected_meta),
                self._probe_dict(timing=OK, container_exists=True, run_log_exists=True, launch_meta=expected_meta),
            ]
            (box_a, state_a), cmds_a, _ = self._make_box_and_runner(tmp_path, launch_rc=0, probes=probes_adopt)
            box_a.config = cfg
            with unittest.mock.patch.object(watch, "STATE_FILE", state_a):
                w_adopt = watch.Watcher(
                    run="run-1", env={"ABACUS_6A_WORKERS": "4"}, max_hours=5.0, mps=True, box=box_a,
                    log_path=tmp_path / "adopt.md", outputs_dir=tmp_path,
                    fixer=lambda *_: None, set_sha=lambda *_: tmp_path / "bak",
                    notifier=lambda _: None, sleep=lambda _: None, clock=lambda: 0.0, interval=120.0,
                )
                self.assertEqual(w_adopt.loop(), "success")
            self.assertEqual(cmds_a, [])
            adopt_log = (tmp_path / "adopt.md").read_text(encoding="utf-8")
            self.assertIn("adopted `run-1`", adopt_log)
            self.assertNotIn("launched `run-1`", adopt_log)

            # 3. Adopting a live run with mismatched or missing launch.json halts with ALARM.
            for label, bad_meta in (
                ("missing launch.json", None),
                ("mps mismatch", {**expected_meta, "mps": False}),
                ("env mismatch", {**expected_meta, "env": {"ABACUS_6A_WORKERS": "2"}}),
                ("max_hours mismatch", {**expected_meta, "max_hours": 10.0}),
                ("source_sha mismatch", {**expected_meta, "source_sha": "c" * 40}),
            ):
                with self.subTest(label):
                    probes_bad: list[dict[str, Any] | None] = [
                        self._probe_dict(alive=True, container_exists=True, run_log_exists=True, launch_meta=bad_meta),
                    ]
                    (box_b, state_b), cmds_b, _ = self._make_box_and_runner(tmp_path, launch_rc=0, probes=probes_bad)
                    box_b.config = cfg
                    alerts_b: list[str] = []
                    with unittest.mock.patch.object(watch, "STATE_FILE", state_b):
                        w_bad = watch.Watcher(
                            run="run-1", env={"ABACUS_6A_WORKERS": "4"}, max_hours=5.0, mps=True, box=box_b,
                            log_path=tmp_path / f"bad-{label.replace(' ', '_')}.md", outputs_dir=tmp_path,
                            fixer=lambda *_: None, set_sha=lambda *_, p=tmp_path: p / "bak",
                            notifier=alerts_b.append, sleep=lambda _: None, clock=lambda: 0.0, interval=120.0,
                        )
                        self.assertEqual(w_bad.loop(), "halt")
                    self.assertEqual(cmds_b, [])
                    self.assertTrue(any("ALARM" in a and "launch.json" in a for a in alerts_b), alerts_b)

    def test_launch_refuses_stale_run_dir_with_run_log_or_timing_and_no_live_container(self) -> None:
        for label, stale_probe in (
            ("stale run.log", self._probe_dict(alive=False, run_log_exists=True)),
            ("stale timing.json", self._probe_dict(alive=False, timing=OK)),
        ):
            with self.subTest(label), tempfile.TemporaryDirectory() as tmp:
                tmp_path = Path(tmp)
                probes: list[dict[str, Any] | None] = [stale_probe] * 3
                (box, state), launch_cmds, box_sleeps = self._make_box_and_runner(
                    tmp_path, launch_rc=0, probes=probes
                )
                alerts: list[str] = []
                with unittest.mock.patch.object(watch, "STATE_FILE", state):
                    watcher = watch.Watcher(
                        run="run-1", env={"ABACUS_6A_WORKERS": "4"}, max_hours=5.0, box=box,
                        log_path=tmp_path / "watch.md", outputs_dir=tmp_path,
                        fixer=lambda *_: None, set_sha=lambda *_, p=tmp_path: p / "bak",
                        notifier=alerts.append, sleep=lambda _: None, clock=lambda: 0.0, interval=120.0,
                    )
                    outcome = watcher.loop()
                self.assertEqual(outcome, "halt")
                self.assertEqual(launch_cmds, [])
                self.assertEqual(box_sleeps, [])
                log = (tmp_path / "watch.md").read_text(encoding="utf-8")
                self.assertIn("run dir already exists", log)
                self.assertTrue(any("run dir already exists" in a for a in alerts))


class BoxFailureTests(unittest.TestCase):
    """A hung or failing helper command must never raise out of Box: the watcher would die silently."""

    def raising(self, error: BaseException):
        def run(command, **kwargs):
            raise error
        return run

    def test_helper_timeouts_and_missing_tools_are_failures_not_crashes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            state = Path(tmp) / "state.json"
            state.write_text(json.dumps({"instance_id": 123}), encoding="utf-8")
            with unittest.mock.patch.object(watch, "STATE_FILE", state):
                for error in (subprocess.TimeoutExpired(["x"], 60), FileNotFoundError("vastai")):
                    box = watch.Box(self.raising(error))
                    box.host, box.port = "203.0.113.7", "22"
                    self.assertEqual(box.status(), {})
                    self.assertFalse(box.resolve())
                    self.assertIsNone(box.probe("run-1"))
                    self.assertFalse(box.launch("run-1", {}, 1.0))
                    self.assertFalse(box.fetch("run-1"))
                    self.assertFalse(box.restage())
                    self.assertFalse(box.sync("run-1", Path(tmp) / "sync").ok)
                    self.assertFalse(box.mps_check("run-1")[0])
                    self.assertIsNone(box.credit_status())
                    box.stop_container("run-1")

    def test_garbled_output_and_missing_state_are_failures(self) -> None:
        def run(command, **kwargs):
            return subprocess.CompletedProcess(command, 0, "warning: not json\n", "")
        box = watch.Box(run)
        self.assertEqual(box.status(), {})
        with unittest.mock.patch.object(watch, "STATE_FILE", Path("/nonexistent/state.json")):
            self.assertFalse(box.resolve())


class SetSourceShaTests(unittest.TestCase):
    def test_per_box_config_copy_is_mode_600_and_leaves_shared_config_untouched(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            config = Path(tmp) / "instance.json"
            config.write_text(json.dumps({"source_sha": "a" * 40}), encoding="utf-8")
            with unittest.mock.patch.object(watch, "CONFIG", config):
                copy_path = watch.set_source_sha("b" * 40, "run-2", box="spare")
                self.assertEqual(copy_path, Path(tmp) / "instance.spare.json")
                self.assertEqual(json.loads(config.read_text())["source_sha"], "a" * 40)
                self.assertEqual(json.loads(copy_path.read_text())["source_sha"], "b" * 40)
                self.assertEqual(copy_path.stat().st_mode & 0o777, 0o600)
                self.assertEqual(sorted(p.name for p in Path(tmp).iterdir()),
                                 ["instance.json", "instance.spare.json"])

                run_copy = watch.set_source_sha("c" * 40, "run-2")
                self.assertEqual(run_copy, Path(tmp) / "instance.run-2.json")
                self.assertEqual(json.loads(config.read_text())["source_sha"], "a" * 40)
                self.assertEqual(json.loads(run_copy.read_text())["source_sha"], "c" * 40)
                self.assertEqual(run_copy.stat().st_mode & 0o777, 0o600)


class FakeBox:
    """Each attempt plays a scripted list of probes; None is an unreachable poll."""

    def __init__(self, attempts: list[list], *, spend: float | None = 10.0, actual: str = "running") -> None:
        self.attempts = attempts
        self.spend = spend
        self.actual = actual
        self.box: str | None = None
        self.config: Path | None = None
        self.launched: list[tuple[str, dict]] = []
        self.launched_mps: list[bool] = []
        self.mps_checks: list[str] = []
        self.mps_check_result: tuple[bool, str] = (True, "all GPUs have nvidia-cuda-mps-server")
        self.calls: list[str] = []
        self.restage_provisional: list[bool] = []
        self.restage_ok = True
        self.fetch_ok = True
        self.last_launch_error: str | None = None
        self.last_launch_adopted: bool = False
        self.probe_calls: list[tuple[str, str | None, str | None]] = []

    def status(self) -> dict:
        return {"actual_status": self.actual, "spend_usd": self.spend, "hourly_usd": 2.0}

    def launch(self, run: str, env: dict, max_hours: float, *, mps: bool = False) -> bool:
        self.launched.append((run, dict(env)))
        self.launched_mps.append(mps)
        self.script = list(self.attempts.pop(0)) if self.attempts else []
        return True

    def mps_check(self, run: str) -> tuple[bool, str]:
        self.mps_checks.append(run)
        return self.mps_check_result

    def probe(self, run: str, heartbeat_file: str | None = None, records_root: str | None = None):
        self.probe_calls.append((run, heartbeat_file, records_root))
        return self.script.pop(0) if self.script else watch.Probe(OK, 1, "", False)

    def sync(self, run: str, local_dir: Path, *, live: bool = False) -> Any:
        return watch.SyncResult(ok=True, files_checked=0)

    def credit_status(self) -> Any:
        return None

    def stop_container(self, run: str) -> None:
        self.calls.append(f"stop {run}")

    def fetch(self, run: str) -> bool:
        self.calls.append(f"fetch {run}")
        return self.fetch_ok

    def restage(self, *, provisional: bool = False) -> bool:
        self.calls.append("restage")
        self.restage_provisional.append(provisional)
        self.actual = "running"
        return self.restage_ok


def done(timing: dict, tail: str = "") -> object:
    return watch.Probe(timing, 10, tail, False)


def running(size: int, cpu: float = 0.0) -> object:
    return watch.Probe(None, size, "", True, cpu)


class WatcherTests(unittest.TestCase):
    def make(self, box: FakeBox, **kwargs) -> Any:
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.tmp = Path(temporary.name)
        self.alerts: list[str] = []
        self.now = [0.0]
        self.fixes: list[tuple] = []
        self.shas: list[str] = []
        fix_result = kwargs.pop("fix_result", "f" * 40)

        def sleep(seconds: float) -> None:
            self.now[0] += seconds

        def fixer(*args):
            self.fixes.append(args)
            return fix_result

        defaults = dict(
            run="run-1", env={"ABACUS_6A_WORKERS": "4"}, max_hours=5.0, box=box, log_path=self.tmp / "watch.md",
            outputs_dir=self.tmp, fixer=fixer, set_sha=lambda sha, run: self.shas.append(sha) or self.tmp / "bak",
            notifier=self.alerts.append,
            sleep=sleep, clock=lambda: self.now[0], interval=300.0, stall_minutes=45.0,
        )
        defaults.update(kwargs)
        return watch.Watcher(**defaults)

    def log(self) -> str:
        return (self.tmp / "watch.md").read_text(encoding="utf-8")

    def test_success_copies_back_and_alerts(self) -> None:
        box = FakeBox([[running(1), running(2), done(OK)]])
        self.assertEqual(self.make(box).loop(), "success")
        self.assertEqual([run for run, _ in box.launched], ["run-1"])
        self.assertEqual(box.calls, ["fetch run-1"])
        self.assertIn("succeeded", self.alerts[-1])
        self.assertNotIn("PROVISIONAL", self.alerts[-1])

    def test_stalled_log_is_stopped_and_relaunched(self) -> None:
        stall = [running(5)] * 11  # 10 unchanged polls x 5 min = 50 min > 45
        box = FakeBox([stall + [done({"exit_code": 1})], [done(OK)]])
        self.assertEqual(self.make(box).loop(), "success")
        self.assertIn("stop run-1", box.calls)
        self.assertEqual([run for run, _ in box.launched], ["run-1", "run-1-retry1"])

    def test_setup_idle_under_the_stall_limit_is_left_alone(self) -> None:
        box = FakeBox([[running(5)] * 8 + [done(OK)]])  # 35 min unchanged
        self.assertEqual(self.make(box).loop(), "success")
        self.assertNotIn("stop run-1", box.calls)

    def test_long_cell_that_keeps_using_cpu_is_not_stopped(self) -> None:
        busy = [running(5, cpu=600.0 * i) for i in range(20)]  # log flat for 100 min, CPU climbing
        box = FakeBox([busy + [done(OK)]])
        self.assertEqual(self.make(box).loop(), "success")
        self.assertNotIn("stop run-1", box.calls)
        self.assertEqual(len(box.launched), 1)

    def test_stall_stop_that_never_writes_timing_still_ends_the_attempt(self) -> None:
        stall = [running(5)] * 11
        box = FakeBox([stall + [watch.Probe(None, 5, "", False)], [done(OK)]])
        self.assertEqual(self.make(box).loop(), "success")
        self.assertEqual([run for run, _ in box.launched], ["run-1", "run-1-retry1"])
        self.assertIn("`run-1` ended: infra, exit None", self.log())

    def test_relaunch_forwards_worker_gpus_and_mps_pipe_prefix(self) -> None:
        env = watch.parse_env([
            "ABACUS_6A_WORKERS=8",
            "ABACUS_WORKER_GPUS=0,1,2,3",
            "ABACUS_MPS_PIPE_PREFIX=/tmp/nvidia-mps-",
        ])
        box = FakeBox([[done({"exit_code": 1}, "CUDA out of memory")], [done(OK)]])
        self.assertEqual(self.make(box, env=env).loop(), "success")
        self.assertEqual([run for run, _ in box.launched], ["run-1", "run-1-retry1"])
        for _, launched_env in box.launched:
            self.assertEqual(launched_env["ABACUS_WORKER_GPUS"], "0,1,2,3")
            self.assertEqual(launched_env["ABACUS_MPS_PIPE_PREFIX"], "/tmp/nvidia-mps-")  # noqa: S108  # literal /tmp fixture path, never opened
        self.assertEqual(box.launched[1][1]["ABACUS_6A_WORKERS"], "4")
        script = watch.launch_script("run-1-retry1", box.launched[1][1], 5.0)
        self.assertIn("ABACUS_WORKER_GPUS=0,1,2,3", script)
        self.assertIn("ABACUS_MPS_PIPE_PREFIX=/tmp/nvidia-mps-", script)

    def test_unreachable_while_running_halts_without_a_second_run(self) -> None:
        box = FakeBox([[running(1)] + [None] * 6])
        self.assertEqual(self.make(box).loop(), "halt")
        self.assertNotIn("restage", box.calls)
        self.assertEqual(len(box.launched), 1)

    def test_non_oom_relaunch_keeps_workers(self) -> None:
        box = FakeBox([[done({"exit_code": 137}, "Killed")], [done(OK)]])
        self.assertEqual(self.make(box).loop(), "success")
        self.assertEqual(box.launched[1][1]["ABACUS_6A_WORKERS"], "4")

    def test_spend_is_rechecked_after_the_autofix_session(self) -> None:
        box = FakeBox([[done({"exit_code": 1}, TRACEBACK)], [done(OK)]])
        watcher = self.make(box, extra_usd=0.0)
        original = box.status

        def status():
            value = original()
            value["spend_usd"] = 15.0 if self.fixes else 10.0  # the 3 h fix session billed $5
            return value

        box.status = status
        self.assertEqual(watcher.loop(), "halt")
        self.assertEqual(len(box.launched), 1)
        self.assertIn("instance.json", self.alerts[-1])  # says the config now points at the fix
        self.assertNotIn("restage", box.calls)  # no restage either: it bills for up to 2 h

    def test_spend_is_rechecked_after_restaging_the_fix(self) -> None:
        box = FakeBox([[done({"exit_code": 1}, TRACEBACK)], [done(OK)]])
        watcher = self.make(box, extra_usd=0.0)
        original = box.status

        def status():
            value = original()
            value["spend_usd"] = 15.0 if "restage" in box.calls else 10.0
            return value

        box.status = status
        self.assertEqual(watcher.loop(), "halt")
        self.assertEqual(len(box.launched), 1)

    def test_success_alert_says_when_outputs_were_not_copied_back(self) -> None:
        sleeps: list[float] = []
        box = FakeBox([[done(OK)]])
        box.fetch_ok = False
        watcher = self.make(box, sleep=lambda s: sleeps.append(s) or self.now.__setitem__(0, self.now[0] + s))
        self.assertEqual(watcher.loop(), "halt")
        self.assertIn("ALARM", self.alerts[-1])
        self.assertIn("NOT copied back", self.alerts[-1])
        self.assertEqual(box.calls.count("fetch run-1"), 4)
        self.assertEqual(sleeps[1:], [30.0, 60.0, 120.0])

    def test_status_and_fetch_retry_with_backoff_under_lock_contention(self) -> None:
        sleeps: list[float] = []
        box = FakeBox([[done(OK)]])
        status_results = iter([{}, {}, {"actual_status": "running", "spend_usd": 10.0, "hourly_usd": 2.0},
                               {"actual_status": "running", "spend_usd": 10.0, "hourly_usd": 2.0}])
        fetch_results = iter([False, False, True])
        box.status = lambda: next(status_results)
        box.fetch = lambda run: box.calls.append(f"fetch {run}") or next(fetch_results)
        watcher = self.make(box, sleep=lambda s: sleeps.append(s) or self.now.__setitem__(0, self.now[0] + s))
        self.assertEqual(watcher.loop(), "success")
        self.assertEqual(box.calls, ["fetch run-1", "fetch run-1", "fetch run-1"])
        # 2 status retries (30, 60), 1 poll (300), 2 fetch retries (30, 60).
        self.assertEqual(sleeps, [30.0, 60.0, 300.0, 30.0, 60.0])

    def test_first_launch_refused_when_budget_or_max_hours_exceeds_remaining_cap(self) -> None:
        # $95 spent of $100 cap at $2/h -> only 2.5 h left; --max-hours 5 must refuse before launch.
        box = FakeBox([[done(OK)]], spend=95.0)
        watcher = self.make(box, max_hours=5.0, total_cap_usd=100.0)
        self.assertEqual(watcher.loop(), "halt")
        self.assertEqual(box.launched, [])
        self.assertTrue(any("not launching" in m for m in self.alerts), self.alerts)

        # $10 spent of $100 cap at $2/h -> 45 h left; --max-hours 60 must refuse before launch.
        box2 = FakeBox([[done(OK)]], spend=10.0)
        watcher2 = self.make(box2, max_hours=60.0, total_cap_usd=100.0)
        self.assertEqual(watcher2.loop(), "halt")
        self.assertEqual(box2.launched, [])

    def test_a_crash_is_reported_not_silent(self) -> None:
        box = FakeBox([[done(OK)]])

        def status():
            raise RuntimeError("boom")

        box.status = status
        self.assertEqual(self.make(box).watch(), "halt")
        self.assertIn("crashed", self.alerts[-1])
        self.assertIn("box left up", self.alerts[-1])

    def test_oom_relaunch_halves_workers(self) -> None:
        box = FakeBox([[done({"exit_code": 1}, OOM)], [done(OK)]])
        watcher = self.make(
            box,
            env={
                "ABACUS_6A_WORKERS": "4",
                "ABACUS_BENCH_ROOT": "/outputs/v1-bench",
                "ABACUS_PHASE3_BUNDLE": "/outputs/p3",
            },
        )
        self.assertEqual(watcher.loop(), "success")
        self.assertEqual(box.launched[0][1]["ABACUS_BENCH_ROOT"], "/outputs/v1-bench")
        self.assertEqual(box.launched[1][1]["ABACUS_6A_WORKERS"], "2")
        self.assertEqual(box.launched[1][1]["ABACUS_BENCH_ROOT"], "/outputs/v1-bench")
        self.assertEqual(box.launched[1][1]["ABACUS_PHASE3_BUNDLE"], "/outputs/p3")

    def test_infra_retries_are_capped(self) -> None:
        killed = [done({"exit_code": 137}, "Killed")]
        box = FakeBox([killed, killed, killed, killed, [done(OK)]])
        self.assertEqual(self.make(box).loop(), "halt")
        self.assertEqual(len(box.launched), 4)
        self.assertIn("halted", self.alerts[-1])

    def test_three_infra_retries_succeed_under_default_cap(self) -> None:
        nvml = [done({"exit_code": 1}, NVML_TRACEBACK)]
        box = FakeBox([nvml, nvml, nvml, [done(OK)]])
        self.assertEqual(self.make(box).loop(), "success")
        self.assertEqual([run for run, _ in box.launched], ["run-1", "run-1-retry1", "run-1-retry2", "run-1-retry3"])
        self.assertEqual(self.fixes, [])
        self.assertEqual(box.launched[1][1]["ABACUS_6A_WORKERS"], "4")

    def test_dead_launcher_without_timing_is_infra(self) -> None:
        box = FakeBox([[running(1), watch.Probe(None, 1, "", False)], [done(OK)]])
        self.assertEqual(self.make(box).loop(), "success")
        self.assertEqual(len(box.launched), 2)

    def test_code_failure_runs_one_autofix_and_marks_it_provisional(self) -> None:
        box = FakeBox([[done({"exit_code": 1}, TRACEBACK)], [done(OK)]])
        self.assertEqual(self.make(box).loop(), "success")
        self.assertEqual(len(self.fixes), 1)
        run, attempt, _sha, outputs, tail, model = self.fixes[0]
        self.assertEqual((run, attempt, model), ("run-1", 1, "sonnet"))
        self.assertEqual(outputs, self.tmp / "run-1")
        self.assertIn("ContractViolation", tail)
        self.assertEqual(self.shas, ["f" * 40])
        self.assertEqual(box.calls, ["fetch run-1", "restage", "fetch run-1-autofix1"])
        self.assertEqual(box.restage_provisional, [True])
        self.assertEqual(box.config, self.tmp / "bak")
        self.assertEqual(box.launched[1][0], "run-1-autofix1")
        self.assertIn("PROVISIONAL", self.alerts[-1])

    def test_second_code_failure_halts(self) -> None:
        failed = [done({"exit_code": 1}, TRACEBACK)]
        box = FakeBox([failed, failed])
        self.assertEqual(self.make(box).loop(), "halt")
        self.assertEqual(len(self.fixes), 1)

    def test_autofix_without_a_pushed_commit_halts_before_restaging(self) -> None:
        box = FakeBox([[done({"exit_code": 1}, TRACEBACK)]])
        self.assertEqual(self.make(box, fix_result=None).loop(), "halt")
        self.assertEqual(self.shas, [])
        self.assertNotIn("restage", box.calls)

    def test_stopped_box_is_restaged_then_relaunched(self) -> None:
        box = FakeBox([[running(1), None], [done(OK)]])
        original = box.probe

        def probe(run, heartbeat_file=None, records_root=None):
            step = original(run, heartbeat_file, records_root)
            if step is None:
                box.actual = "stopped"
            return step

        box.probe = probe
        self.assertEqual(self.make(box).loop(), "success")
        self.assertEqual(box.calls[0], "restage")
        self.assertEqual(box.restage_provisional, [False])
        self.assertEqual(box.launched[1][0], "run-1-retry1")

    def test_transient_probe_and_status_failure_recovers_without_relaunch(self) -> None:
        # Both probe() and status() fail once (actual=None) then recover on the next poll:
        # must treat unknown status as a single miss, never restage or launch a duplicate run.
        box = FakeBox([[running(1), None, running(2), done(OK)]])
        status_calls = [0]
        original_status = box.status

        def flaky_status():
            status_calls[0] += 1
            if 2 <= status_calls[0] <= 5:  # all tries of spend() during the single probe miss fail
                return {}
            return original_status()

        box.status = flaky_status
        self.assertEqual(self.make(box).loop(), "success")
        self.assertEqual([run for run, _ in box.launched], ["run-1"])
        self.assertNotIn("restage", box.calls)

    def test_persistent_unknown_status_halts_without_launching_second_run(self) -> None:
        # Even if spend is still known (or recovers right after wait() returns "unknown"),
        # loop() must halt instead of restaging beside a box never shown dead.
        box = FakeBox([[running(1)] + [None] * watch.UNREACHABLE_LIMIT])
        status_calls = [0]
        original_status = box.status

        def unknown_actual_status():
            status_calls[0] += 1
            if status_calls[0] >= 2:
                return {"actual_status": None, "spend_usd": 10.0, "hourly_usd": 2.0}
            return original_status()

        box.status = unknown_actual_status
        self.assertEqual(self.make(box).loop(), "halt")
        self.assertEqual([run for run, _ in box.launched], ["run-1"])
        self.assertNotIn("restage", box.calls)
        self.assertIn("unreachable with unknown box status", (self.tmp / "watch.md").read_text(encoding="utf-8"))

    def test_transient_loading_status_counts_as_miss_and_recovers_without_relaunch(self) -> None:
        # Transient Vast statuses (e.g. 'loading', 'created', 'rebooting', 'frozen') are not in
        # manage.TERMINAL_INSTANCE_STATUSES and must count as a miss rather than ending wait() early.
        for transient in ("loading", "created", "rebooting", "frozen"):
            with self.subTest(status=transient):
                box = FakeBox([[running(1), None, running(2), done(OK)]])
                status_calls = [0]
                original_status = box.status

                def transient_status(state: str = transient, calls: list[int] = status_calls, orig=original_status):
                    calls[0] += 1
                    if calls[0] == 2:
                        return {"actual_status": state, "spend_usd": 10.0, "hourly_usd": 2.0}
                    return orig()

                box.status = transient_status
                self.assertEqual(self.make(box).loop(), "success")
                self.assertEqual([run for run, _ in box.launched], ["run-1"])
                self.assertNotIn("restage", box.calls)

        # Even if a box stays 'loading' for UNREACHABLE_LIMIT polls, loop() must halt rather than restage.
        stuck = FakeBox([[running(1)] + [None] * watch.UNREACHABLE_LIMIT])
        stuck_calls = [0]
        orig = stuck.status

        def stuck_loading():
            stuck_calls[0] += 1
            if stuck_calls[0] >= 2:
                return {"actual_status": "loading", "spend_usd": 10.0, "hourly_usd": 2.0}
            return orig()

        stuck.status = stuck_loading
        self.assertEqual(self.make(stuck).loop(), "halt")
        self.assertEqual([run for run, _ in stuck.launched], ["run-1"])
        self.assertNotIn("restage", stuck.calls)
        self.assertIn("unreachable with loading box status", (self.tmp / "watch.md").read_text(encoding="utf-8"))

    def test_infra_restart_of_provisional_autofix_run_keeps_provisional_flag(self) -> None:
        # Attempt 1 fails in code -> autofix restages with provisional=True -> attempt 2 hits
        # stopped box -> infra restart MUST also pass provisional=True and keep PROVISIONAL alert.
        box = FakeBox([[done({"exit_code": 1}, TRACEBACK)], [running(1), None], [done(OK)]])
        original_probe = box.probe

        def probe(run, heartbeat_file=None, records_root=None):
            step = original_probe(run, heartbeat_file, records_root)
            if step is None:
                box.actual = "stopped"
            return step

        box.probe = probe
        self.assertEqual(self.make(box).loop(), "success")
        self.assertEqual(box.restage_provisional, [True, True])
        self.assertIn("PROVISIONAL", self.alerts[-1])

    def test_unknown_spend_never_launches(self) -> None:
        box = FakeBox([[done(OK)]], spend=None)
        self.assertEqual(self.make(box).loop(), "halt")
        self.assertEqual(box.launched, [])

    def test_spend_past_the_ceiling_halts_instead_of_relaunching(self) -> None:
        box = FakeBox([[done({"exit_code": 137}, "Killed")], [done(OK)]])
        watcher = self.make(box, extra_usd=0.0)  # ceiling = start spend + one attempt
        original = box.status

        def status():
            value = original()
            value["spend_usd"] = 15.0 if box.launched else 10.0
            return value

        box.status = status
        self.assertEqual(watcher.loop(), "halt")
        self.assertEqual(len(box.launched), 1)

    def test_default_watcher_poll_interval_is_120s(self) -> None:
        box = FakeBox([[done(OK)]])
        watcher = watch.Watcher(run="run-1", env={}, max_hours=1.0, box=box, log_path=Path("/tmp/w.md"))  # noqa: S108  # literal /tmp fixture path, never opened
        self.assertEqual(watcher.interval, 120.0)

    def test_stale_heartbeat_raises_alarm_and_never_autofixes(self) -> None:
        hc_calls: list[tuple[str, str]] = []
        stale = watch.Probe(None, 5, "", True, 0.0, heartbeat_age_seconds=601.0)
        fresh = watch.Probe(None, 6, "", True, 0.0, heartbeat_age_seconds=30.0)
        box = FakeBox([[stale, stale, fresh, stale, done(OK)]])
        watcher = self.make(box, hc_target="t2xy", hc_sender=lambda t, m: hc_calls.append((t, m)) or True)
        self.assertEqual(watcher.loop(), "success")
        self.assertEqual(self.fixes, [])
        self.assertNotIn("stop run-1", box.calls)
        heartbeat_alarms = [msg for msg in self.alerts if "ALARM" in msg and "heartbeat" in msg]
        self.assertEqual(len(heartbeat_alarms), 2)
        hc_alarms = [msg for target, msg in hc_calls if target == "t2xy" and "ALARM" in msg and "heartbeat" in msg]
        self.assertEqual(len(hc_alarms), 2)

    def test_fresh_heartbeat_does_not_alarm(self) -> None:
        fresh = watch.Probe(None, 5, "", True, 0.0, heartbeat_age_seconds=599.0)
        box = FakeBox([[fresh, done(OK)]])
        self.assertEqual(self.make(box).loop(), "success")
        self.assertFalse(any("ALARM" in msg for msg in self.alerts))

    def test_missing_heartbeat_alarms_after_grace_period_and_never_autofixes(self) -> None:
        hc_calls: list[tuple[str, str]] = []
        # interval=300s (5 min), grace=20 min:
        # polls 1..4 (5, 10, 15, 20 min) -> within grace (no alarm)
        # poll 5 (25 min) -> missing > 20 min -> ALARM (once)
        # poll 6 (30 min) -> still missing -> no duplicate alarm
        # poll 7 (35 min) -> heartbeat appears fresh -> resets
        # poll 8 (40 min) -> done(OK)
        probes = [
            running(1), running(2), running(3), running(4),
            running(5), running(6),
            watch.Probe(None, 7, "", True, 0.0, heartbeat_age_seconds=10.0),
            done(OK),
        ]
        box = FakeBox([probes])
        watcher = self.make(
            box,
            heartbeat_file="outputs/{run}/heartbeat.json",
            heartbeat_grace_minutes=20.0,
            hc_target="t2xy",
            hc_sender=lambda t, m: hc_calls.append((t, m)) or True,
        )
        self.assertEqual(watcher.loop(), "success")
        self.assertEqual(self.fixes, [])
        self.assertNotIn("stop run-1", box.calls)
        missing_alarms = [m for m in self.alerts if "ALARM" in m and "missing" in m and "heartbeat" in m]
        self.assertEqual(len(missing_alarms), 1, missing_alarms)
        hc_missing = [m for t, m in hc_calls if t == "t2xy" and "ALARM" in m and "missing" in m]
        self.assertEqual(len(hc_missing), 1, hc_missing)

    def test_plain_run_without_heartbeat_file_never_alarms_missing_heartbeat(self) -> None:
        # Plain notebook runs write no heartbeat.json; past 20-min grace must NOT raise a false alarm.
        probes = [running(1), running(2), running(3), running(4), running(5), running(6), done(OK)]
        box = FakeBox([probes])
        watcher = self.make(box, heartbeat_file=None, heartbeat_grace_minutes=20.0)
        self.assertEqual(watcher.loop(), "success")
        self.assertFalse(any("ALARM" in msg and "heartbeat" in msg for msg in self.alerts), self.alerts)

    def test_sentinel_run_defaults_to_sentinel_records_heartbeat_and_alarms_if_missing(self) -> None:
        # ABACUS_6A_SENTINEL=1 defaults heartbeat to <ROOT>/sentinel-records/heartbeat.json (mapped from /outputs).
        probes = [running(1), running(2), running(3), running(4), running(5), done(OK)]
        box = FakeBox([probes])
        watcher = self.make(
            box,
            env={"ABACUS_6A_SENTINEL": "1", "ABACUS_6A_ROOT": "/outputs/{run}/root"},
            heartbeat_file=None,
            heartbeat_grace_minutes=20.0,
        )
        self.assertEqual(watcher.loop(), "success")
        self.assertEqual(box.probe_calls[0][1], "outputs/run-1/root/sentinel-records/heartbeat.json")
        missing_alarms = [m for m in self.alerts if "ALARM" in m and "missing" in m and "heartbeat" in m]
        self.assertEqual(len(missing_alarms), 1, missing_alarms)

    def test_env_run_placeholder_expands_distinct_roots_across_retries_mps_and_autofix(self) -> None:
        # Attempt 1 (run-1): MPS infra error -> MPS fallback (run-1-retry1) -> OOM (run-1-retry2) ->
        # code failure -> autofix (run-1-autofix1) -> success. Every attempt gets a distinct ABACUS_6A_ROOT.
        mps_err = [done({"exit_code": 1}, "RuntimeError: CUDA_ERROR_MPS_CONNECTION_FAILED\n")]
        oom = [done({"exit_code": 1}, "torch.OutOfMemoryError: CUDA out of memory\n")]
        code_err = [done({"exit_code": 1}, TRACEBACK)]
        box = FakeBox([mps_err, oom, code_err, [done(OK)]])
        watcher = self.make(
            box,
            env={"ABACUS_6A_WORKERS": "4", "ABACUS_6A_ROOT": "/outputs/{run}/root"},
            mps=True,
        )
        self.assertEqual(watcher.loop(), "success")
        self.assertEqual(
            [(name, env["ABACUS_6A_ROOT"]) for name, env in box.launched],
            [
                ("run-1", "/outputs/run-1/root"),
                ("run-1-retry1", "/outputs/run-1-retry1/root"),
                ("run-1-retry2", "/outputs/run-1-retry2/root"),
                ("run-1-autofix1", "/outputs/run-1-autofix1/root"),
            ],
        )
        # OOM still halves workers while preserving {run} template expansion.
        self.assertEqual(box.launched[2][1]["ABACUS_6A_WORKERS"], "2")
        self.assertEqual(box.launched[3][1]["ABACUS_6A_WORKERS"], "2")

    def test_live_hourly_rate_above_hourly_cap_halts_unless_uncapped(self) -> None:
        # FakeBox reports hourly_usd=2.0: cap=1.5 halts without launching; cap=2.0 or None launches.
        box_over = FakeBox([[done(OK)]])
        self.assertEqual(self.make(box_over, hourly_cap_usd=1.5).loop(), "halt")
        self.assertEqual(box_over.launched, [])
        self.assertTrue(any("hourly rate" in a and "$2.00/h" in a for a in self.alerts), self.alerts)

        box_ok = FakeBox([[done(OK)]])
        self.assertEqual(self.make(box_ok, hourly_cap_usd=2.0).loop(), "success")
        self.assertEqual(len(box_ok.launched), 1)

        box_uncapped = FakeBox([[done(OK)]])
        self.assertEqual(self.make(box_uncapped, hourly_cap_usd=None).loop(), "success")
        self.assertEqual(len(box_uncapped.launched), 1)

        # Restaged box whose live hourly rate jumps above hourly_cap_usd halts before relaunch.
        box_jump = FakeBox([[running(1), None], [done(OK)]])
        orig_probe = box_jump.probe
        orig_status = box_jump.status

        def probe_stop(run, heartbeat_file=None, records_root=None):
            step = orig_probe(run, heartbeat_file, records_root)
            if step is None:
                box_jump.actual = "stopped"
            return step

        def status_jump():
            val = orig_status()
            if "restage" in box_jump.calls:
                val["hourly_usd"] = 3.0
            return val

        box_jump.probe = probe_stop
        box_jump.status = status_jump
        self.assertEqual(self.make(box_jump, hourly_cap_usd=2.5).loop(), "halt")
        self.assertEqual([r for r, _ in box_jump.launched], ["run-1"])
        self.assertTrue(any("hourly rate" in a and "$3.00/h" in a for a in self.alerts), self.alerts)

    def test_missing_heartbeat_within_grace_period_does_not_alarm(self) -> None:
        # 3 polls x 5 min = 15 min <= 20 min grace -> no alarm
        box = FakeBox([[running(1), running(2), running(3), done(OK)]])
        watcher = self.make(box, heartbeat_grace_minutes=20.0)
        self.assertEqual(watcher.loop(), "success")
        self.assertFalse(any("ALARM" in msg for msg in self.alerts), self.alerts)

    def test_failing_alert_command_does_not_raise_or_stop_watcher(self) -> None:
        def boom_notifier(_msg: str) -> None:
            raise subprocess.SubprocessError("osascript crashed")

        def boom_hc(_target: str, _msg: str) -> bool:
            raise OSError("hc binary missing")

        stale = watch.Probe(None, 5, "", True, 0.0, heartbeat_age_seconds=700.0)
        box = FakeBox([[stale, done(OK)]])
        watcher = self.make(box, notifier=boom_notifier, hc_target="t2xy", hc_sender=boom_hc)
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            self.assertEqual(watcher.loop(), "success")
        output = buf.getvalue()
        self.assertRegex(output, r"\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}Z ALARM:")
        self.assertIn("alert notifier failed (SubprocessError: osascript crashed)", output)
        self.assertIn("hc alert to `t2xy` failed (OSError: hc binary missing)", output)
        self.assertRegex(output, r"\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}Z `run-1` succeeded")

    def test_hc_alerts_fire_on_alarm_stall_infra_and_completion(self) -> None:
        hc_calls: list[tuple[str, str]] = []
        stall = [running(5)] * 11
        box = FakeBox([
            [watch.Probe(None, 5, "", True, 0.0, heartbeat_age_seconds=650.0), *stall, done({"exit_code": 1}, NVML_TRACEBACK)],
            [done(OK)],
        ])
        watcher = self.make(box, hc_target="t2xy", hc_sender=lambda t, m: hc_calls.append((t, m)) or True)
        self.assertEqual(watcher.loop(), "success")
        msgs = [msg for target, msg in hc_calls if target == "t2xy"]
        self.assertTrue(any("ALARM" in m and "heartbeat" in m for m in msgs), msgs)
        self.assertTrue(any("no log or CPU progress" in m for m in msgs), msgs)
        self.assertTrue(any("ended: infra" in m for m in msgs), msgs)
        self.assertTrue(any("succeeded" in m for m in msgs), msgs)

    def test_watcher_syncs_every_poll_logs_ok_and_alarms_on_mismatch(self) -> None:
        hc_calls: list[tuple[str, str]] = []
        sync_results = [
            watch.SyncResult(ok=True, files_checked=3),
            watch.SyncResult(ok=False, files_checked=3, mismatched=("records/job1.pkl",)),
            watch.SyncResult(ok=True, files_checked=3),
        ]
        sync_calls: list[tuple[str, Path, bool]] = []

        class SyncFakeBox(FakeBox):
            def sync(self, run: str, local_dir: Path, *, live: bool = False) -> Any:
                sync_calls.append((run, local_dir, live))
                return sync_results.pop(0)

        box = SyncFakeBox([[running(1), running(2), done(OK)]])
        watcher = self.make(
            box,
            hc_target="t2xy",
            hc_sender=lambda t, m: hc_calls.append((t, m)) or True,
        )
        watcher.sync_dir = self.tmp / "sync"
        self.assertEqual(watcher.loop(), "success")
        self.assertEqual(len(sync_calls), 3)
        self.assertEqual(sync_calls[0], ("run-1", self.tmp / "sync" / "run-1", True))
        self.assertEqual(sync_calls[1], ("run-1", self.tmp / "sync" / "run-1", True))
        self.assertEqual(sync_calls[2], ("run-1", self.tmp / "sync" / "run-1", False))
        self.assertEqual(self.fixes, [])
        log = self.log()
        self.assertIn("sync `run-1` OK", log)
        self.assertIn("ALARM: sync `run-1` MISMATCH", log)
        self.assertIn("records/job1.pkl", log)
        self.assertTrue(any("MISMATCH" in msg for _, msg in hc_calls))

    def test_sync_mismatch_alarm_is_deduplicated_per_episode(self) -> None:
        hc_calls: list[tuple[str, str]] = []
        sync_results = [
            watch.SyncResult(ok=False, files_checked=3, mismatched=("records/job1.pkl",)),
            watch.SyncResult(ok=False, files_checked=3, mismatched=("records/job1.pkl",)),
            watch.SyncResult(ok=True, files_checked=3),
            watch.SyncResult(ok=False, files_checked=3, mismatched=("records/job2.pkl",)),
            watch.SyncResult(ok=True, files_checked=3),
        ]

        class SyncFakeBox(FakeBox):
            def sync(self, run: str, local_dir: Path, *, live: bool = False) -> Any:
                return sync_results.pop(0)

        box = SyncFakeBox([[running(1), running(2), running(3), running(4), done(OK)]])
        watcher = self.make(box, hc_target="t2xy", hc_sender=lambda t, m: hc_calls.append((t, m)) or True)
        watcher.sync_dir = self.tmp / "sync"
        self.assertEqual(watcher.loop(), "success")
        mismatch_alarms = [m for m in self.alerts if "ALARM" in m and "MISMATCH" in m]
        self.assertEqual(len(mismatch_alarms), 2, mismatch_alarms)
        hc_mismatches = [m for _, m in hc_calls if "ALARM" in m and "MISMATCH" in m]
        self.assertEqual(len(hc_mismatches), 2, hc_mismatches)

    def test_final_sync_retries_and_alarms_without_failing_verified_fetch(self) -> None:
        # 1. Transient final sync failure retries with HELPER_RETRY_BACKOFFS and succeeds cleanly.
        retry_results = [
            watch.SyncResult(ok=True, files_checked=3),
            watch.SyncResult(ok=False, files_checked=6, mismatched=("notebook.log",)),
            watch.SyncResult(ok=False, files_checked=6, mismatched=("notebook.log",)),
            watch.SyncResult(ok=True, files_checked=6),
        ]
        sleeps_retry: list[float] = []

        class RetryingFinalSyncBox(FakeBox):
            def sync(self, run: str, local_dir: Path, *, live: bool = False) -> Any:
                return retry_results.pop(0)

        box_retry = RetryingFinalSyncBox([[running(1), done(OK)]])
        watcher_retry = self.make(box_retry, sleep=sleeps_retry.append)
        watcher_retry.sync_dir = self.tmp / "sync"
        self.assertEqual(watcher_retry.loop(), "success")
        self.assertEqual(retry_results, [])
        self.assertEqual(sleeps_retry, [300.0, 300.0, 30.0, 60.0])
        self.assertFalse(any("final off-box sync failed" in a for a in self.alerts), self.alerts)

        # 2. If final sync still fails after all retries, but fetch succeeded, alarm and still return "success".
        for first_live_ok in (True, False):
            hc_calls: list[tuple[str, str]] = []
            final_tries = 1 + len(watch.HELPER_RETRY_BACKOFFS)
            sync_results = [
                watch.SyncResult(ok=first_live_ok, files_checked=3, mismatched=() if first_live_ok else ("records/job1.pkl",)),
                *[watch.SyncResult(ok=False, files_checked=6, mismatched=("notebook.log",))] * final_tries,
            ]
            sleeps_fail: list[float] = []

            class FailingFinalSyncBox(FakeBox):
                def sync(self, run: str, local_dir: Path, *, live: bool = False, _q: list[Any] = sync_results) -> Any:
                    return _q.pop(0)

            box = FailingFinalSyncBox([[running(1), done(OK)]])
            watcher = self.make(
                box, sleep=sleeps_fail.append,
                hc_target="t2xy", hc_sender=lambda t, m, _c=hc_calls: _c.append((t, m)) or True,
            )
            watcher.sync_dir = self.tmp / "sync"
            self.assertEqual(watcher.loop(), "success", f"first_live_ok={first_live_ok}")
            self.assertEqual(sync_results, [])
            self.assertEqual(sleeps_fail[-len(watch.HELPER_RETRY_BACKOFFS):], list(watch.HELPER_RETRY_BACKOFFS))
            self.assertEqual(self.fixes, [])
            self.assertIn("ALARM", self.alerts[-1])
            self.assertIn("final off-box sync failed", self.alerts[-1])
            self.assertTrue(any("ALARM" in m and "final off-box sync failed" in m for _, m in hc_calls), hc_calls)

    def test_mps_flag_forwarded_and_mps_check_polls_until_pass_or_deadline(self) -> None:
        # 1. Long setup past mps_check_deadline_seconds with NO records yet (e.g. 50 min > 30 min):
        #    polls from +300s, logs 'waiting for first record' once (no 'mps-check pending' spam),
        #    NEVER false-alarms before a record exists, and passes once workers connect.
        check_times: list[float] = []
        results_seq = [
            (False, "gpu0: no nvidia-cuda-mps-server yet"),
            (False, "gpu0: no nvidia-cuda-mps-server yet"),
            (False, "gpu0: no nvidia-cuda-mps-server yet"),
            (False, "gpu0: no nvidia-cuda-mps-server yet"),
            (True, "all GPUs have nvidia-cuda-mps-server"),
        ]

        class TimedMpsBox(FakeBox):
            def mps_check(self, run: str) -> tuple[bool, str]:
                check_times.append(self.clock_ref[0])
                self.mps_checks.append(run)
                return results_seq.pop(0)

        # interval=300s, delay=300s, deadline=600s: polls at 300, 600, 900, 1200 (all past 600s deadline,
        # no records yet -> no alarm!), then passes at 1500s; poll at 1800s does not re-check.
        box = TimedMpsBox([[running(1), running(2), running(3), running(4), running(5), running(6), done(OK)]])
        watcher = self.make(box, interval=300.0, mps=True, mps_check_delay_seconds=300.0, mps_check_deadline_seconds=600.0)
        box.clock_ref = self.now
        self.assertEqual(watcher.loop(), "success")
        self.assertEqual(box.launched_mps, [True])
        self.assertEqual(check_times, [300.0, 600.0, 900.0, 1200.0, 1500.0])
        log = self.log()
        self.assertIn("mps-check OK", log)
        self.assertEqual(log.count("waiting for first record"), 1, log)
        self.assertNotIn("mps-check pending", log)
        self.assertFalse(any("ALARM" in m and "mps-check" in m for m in self.alerts), self.alerts)

        # 2. If a job/sentinel record appears BEFORE mps_check_delay_seconds, mps-check starts immediately.
        rec_times: list[float] = []

        class RecordMpsBox(FakeBox):
            def mps_check(self, run: str) -> tuple[bool, str]:
                rec_times.append(self.clock_ref[0])
                return super().mps_check(run)

        rec_probe = watch.Probe(None, 2, "", True, 0.0, has_records=True)
        box_rec = RecordMpsBox([[running(1), rec_probe, running(3), done(OK)]])
        watcher_rec = self.make(box_rec, interval=60.0, mps=True, mps_check_delay_seconds=300.0)
        box_rec.clock_ref = self.now
        self.assertEqual(watcher_rec.loop(), "success")
        self.assertEqual(rec_times, [120.0])

        # 3. Deadline clock starts when probe.has_records first turns True:
        #    polls at 300, 600 (no records -> waiting once, no alarm); record appears at 900 (first_record_at=900);
        #    fails at 900, 1200 (< 900+600 -> pending, no alarm); fails at 1500 (>= 900+600 -> ALARM once);
        #    fails at 1800 -> no duplicate alarm.
        hc_calls: list[tuple[str, str]] = []
        alarm_times: list[float] = []
        def rec(sz: int) -> Any:
            return watch.Probe(None, sz, "", True, 0.0, has_records=True)
        box_fail = FakeBox([[running(1), running(2), rec(3), rec(4), rec(5), rec(6), done(OK)]])
        box_fail.mps_check_result = (False, "gpu3 missing nvidia-cuda-mps-server")

        def record_alert(msg: str) -> None:
            self.alerts.append(msg)
            if "ALARM" in msg and "mps-check" in msg:
                alarm_times.append(self.now[0])

        watcher_fail = self.make(
            box_fail, interval=300.0, mps=True,
            mps_check_delay_seconds=300.0, mps_check_deadline_seconds=600.0,
            notifier=record_alert,
            hc_target="t2xy", hc_sender=lambda t, m: hc_calls.append((t, m)) or True,
        )
        self.assertEqual(watcher_fail.loop(), "success")
        self.assertEqual(len(box_fail.mps_checks), 6)
        self.assertEqual(self.fixes, [])
        self.assertNotIn("stop run-1", box_fail.calls)
        self.assertEqual(alarm_times, [1500.0])
        mps_alarms = [m for m in self.alerts if "ALARM" in m and "mps-check" in m]
        self.assertEqual(len(mps_alarms), 1, mps_alarms)
        hc_mps_alarms = [m for _, m in hc_calls if "ALARM" in m and "mps-check" in m]
        self.assertEqual(len(hc_mps_alarms), 1, hc_mps_alarms)

        # 4. With mps=False, mps-check is never called.
        box_off = FakeBox([[running(1), running(2), running(3), done(OK)]])
        self.assertEqual(self.make(box_off, interval=120.0, mps=False).loop(), "success")
        self.assertEqual(box_off.launched_mps, [False])
        self.assertEqual(box_off.mps_checks, [])

    def test_mps_infra_failure_falls_back_once_without_mps_and_stays_off(self) -> None:
        hc_calls: list[tuple[str, str]] = []
        mps_err = [done({"exit_code": 1}, "RuntimeError: CUDA_ERROR_MPS_CONNECTION_FAILED\n")]
        killed = [done({"exit_code": 137}, "Killed\n")]
        box = FakeBox([mps_err, killed, [done(OK)]])
        watcher = self.make(
            box,
            env={"ABACUS_6A_WORKERS": "4", "ABACUS_MPS_PIPE_PREFIX": "/tmp/nvidia-mps-"},  # noqa: S108  # literal /tmp fixture path, never opened
            mps=True,
            hc_target="t2xy",
            hc_sender=lambda t, m: hc_calls.append((t, m)) or True,
        )
        self.assertEqual(watcher.loop(), "success")
        self.assertEqual(box.launched_mps, [True, False, False])
        self.assertEqual(self.fixes, [])
        self.assertNotIn("ABACUS_MPS_PIPE_PREFIX", box.launched[1][1])
        expected_msg = "MPS disabled after CUDA_ERROR_MPS; relaunching without MPS"
        self.assertTrue(any(expected_msg in m and "ALARM" in m for m in self.alerts), self.alerts)
        self.assertTrue(any(expected_msg in m and "ALARM" in m for _, m in hc_calls), hc_calls)

    def test_mps_fallback_allows_one_relaunch_even_at_infra_cap_but_not_twice(self) -> None:
        mps_err = [done({"exit_code": 1}, "nvidia-cuda-mps-server died\n")]
        box = FakeBox([mps_err, mps_err, [done(OK)]])
        watcher = self.make(box, caps=watch.Caps(infra_retries=0, code_fixes=1), mps=True)
        self.assertEqual(watcher.loop(), "halt")
        self.assertEqual(box.launched_mps, [True, False])
        self.assertTrue(
            any("MPS disabled after nvidia-cuda-mps; relaunching without MPS" in m for m in self.alerts),
            self.alerts,
        )

    def test_no_mps_fallback_keeps_mps_enabled_and_does_not_disable(self) -> None:
        busy = [done({"exit_code": 1}, "RuntimeError: CUDA error: all CUDA-capable devices are busy\n")]
        box = FakeBox([busy, [done(OK)]])
        watcher = self.make(box, mps=True, mps_fallback=False)
        self.assertEqual(watcher.loop(), "success")
        self.assertEqual(box.launched_mps, [True, True])
        self.assertFalse(any("MPS disabled" in m for m in self.alerts), self.alerts)

    def test_mps_failure_past_budget_ceiling_halts_without_fallback_relaunch(self) -> None:
        mps_err = [done({"exit_code": 1}, "RuntimeError: CUDA_ERROR_MPS_CONNECTION_FAILED\n")]
        box = FakeBox([mps_err, [done(OK)]])
        watcher = self.make(box, extra_usd=0.0, mps=True)  # ceiling = 10 + 10 = $20; attempt_worst = $10
        original = box.status

        def status():
            value = original()
            value["spend_usd"] = 15.0 if box.launched else 10.0  # $15 + $10 > $20 ceiling
            return value

        box.status = status
        self.assertEqual(watcher.loop(), "halt")
        self.assertEqual(len(box.launched), 1)
        self.assertFalse(any("MPS disabled" in m for m in self.alerts), self.alerts)

    def test_mps_daemon_start_failure_takes_mps_fallback_not_autofix(self) -> None:
        for tail, expected_cause in (
            ("error: MPS daemon failed to start on GPU 0\n", "MPS daemon failed to start"),
            ("error: MPS control socket /tmp/nvidia-mps-0/control did not appear within 30s\n", "MPS control socket"),
        ):
            box = FakeBox([[done({"exit_code": 1}, tail)], [done(OK)]])
            watcher = self.make(box, mps=True)
            self.assertEqual(watcher.loop(), "success", tail)
            self.assertEqual(self.fixes, [], tail)
            self.assertEqual(box.launched_mps, [True, False], tail)
            self.assertTrue(
                any(f"MPS disabled after {expected_cause}; relaunching without MPS" in m for m in self.alerts),
                self.alerts,
            )

    def test_cuda_nvml_and_worker_setup_failures_under_mps_take_mps_fallback(self) -> None:
        cases = (
            ("RuntimeError: CUDA probe failed on GPU 2\n", "CUDA probe failed on GPU"),
            ("RuntimeError: Worker GPU setup failed on rank 1\n", "Worker GPU setup failed"),
            ("UserWarning: CUDA initialization: Unexpected error from cudaGetDeviceCount()\n", "CUDA initialization:"),
            (NVML_TRACEBACK, "Can't initialize NVML"),
        )
        for tail, expected_cause in cases:
            with self.subTest(cause=expected_cause):
                self.assertEqual(watch.classify({"exit_code": 1}, tail), "infra")
                # Without --mps, non-MPS CUDA/NVML errors are not tagged as MPS-caused.
                self.assertIsNone(watch.mps_failure_cause(tail))
                self.assertEqual(watch.mps_failure_cause(tail, under_mps=True), expected_cause)

                box = FakeBox([[done({"exit_code": 1}, tail)], [done(OK)]])
                watcher = self.make(
                    box,
                    env={"ABACUS_6A_WORKERS": "4", "ABACUS_MPS_PIPE_PREFIX": "/tmp/nvidia-mps-"},  # noqa: S108  # literal /tmp fixture path, never opened
                    mps=True,
                )
                self.assertEqual(watcher.loop(), "success")
                self.assertEqual(self.fixes, [])
                self.assertEqual(box.launched_mps, [True, False])
                self.assertNotIn("ABACUS_MPS_PIPE_PREFIX", box.launched[1][1])
                self.assertTrue(
                    any(f"MPS disabled after {expected_cause}; relaunching without MPS" in m for m in self.alerts),
                    self.alerts,
                )


class AlertTests(unittest.TestCase):
    def test_send_hc_alert_invokes_hc_send_and_never_raises(self) -> None:
        seen: list[list[str]] = []

        def ok_runner(cmd: list[str], **_kwargs: Any) -> subprocess.CompletedProcess[str]:
            seen.append(cmd)
            return subprocess.CompletedProcess(cmd, 0, "", "")

        self.assertTrue(watch.send_hc_alert("t2xy", "hello world", runner=ok_runner))
        self.assertEqual(seen[-1][-3:], ["send", "t2xy", "hello world"])

        def fail_runner(cmd: list[str], **_kwargs: Any) -> subprocess.CompletedProcess[str]:
            return subprocess.CompletedProcess(cmd, 1, "", "no such target")

        self.assertFalse(watch.send_hc_alert("t2xy", "hello", runner=fail_runner))

        for exc in (FileNotFoundError("hc"), subprocess.TimeoutExpired(["hc"], 30)):
            def raise_runner(_cmd: list[str], _e: BaseException = exc, **_kwargs: Any) -> Any:
                raise _e

            self.assertFalse(watch.send_hc_alert("t2xy", "hello", runner=raise_runner))


class SyncTests(unittest.TestCase):
    @staticmethod
    def _rsync_copy_tree(src_root: Path, dst_root: Path, excludes: list[str]) -> None:
        for src in src_root.rglob("*"):
            if not src.is_file() or any(fnmatch.fnmatch(src.name, pat) for pat in excludes):
                continue
            dst = dst_root / src.relative_to(src_root)
            dst.parent.mkdir(parents=True, exist_ok=True)
            if dst.is_file():
                s_st, d_st = src.stat(), dst.stat()
                if s_st.st_size == d_st.st_size and int(s_st.st_mtime) == int(d_st.st_mtime):
                    continue
            shutil.copy2(src, dst)

    @classmethod
    def _fake_rsync(cls, command: list[str], fake_home: Path) -> subprocess.CompletedProcess[str]:
        excludes = [command[idx + 1] for idx, arg in enumerate(command) if arg == "--exclude" and idx + 1 < len(command)]
        src_spec, dst_spec = command[-2], command[-1]
        src_root = fake_home / src_spec.split(":", 1)[1].rstrip("/")
        dst_root = Path(dst_spec.rstrip("/"))
        dst_root.mkdir(parents=True, exist_ok=True)
        if not src_root.is_dir():
            return subprocess.CompletedProcess(command, 23, "", "source missing")
        cls._rsync_copy_tree(src_root, dst_root, excludes)
        if "--delete" in command:
            for dst in list(dst_root.rglob("*")):
                if (
                    dst.is_file()
                    and not any(fnmatch.fnmatch(dst.name, pat) for pat in excludes)
                    and not (src_root / dst.relative_to(dst_root)).is_file()
                ):
                    dst.unlink()
        return subprocess.CompletedProcess(command, 0, "", "")

    def _make_fake_remote_runner(self, fake_home: Path):
        """Simulate vastai ssh-url, rsync -a (size+mtime skip, --exclude), and real remote sh/sha256sum."""
        def runner(command: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
            exe = Path(command[0]).name
            if exe == "vastai" or "ssh-url" in command:
                return subprocess.CompletedProcess(command, 0, "ssh://root@203.0.113.7:2222\n", "")
            if exe == "rsync":
                return self._fake_rsync(command, fake_home)
            if exe == "ssh":
                remote_cmd = command[-1]
                env = {**os.environ, "HOME": str(fake_home)}
                return subprocess.run(
                    ["sh", "-c", remote_cmd],
                    input=kwargs.get("input"),
                    capture_output=True,
                    text=True,
                    env=env,
                    check=False,
                )
            return subprocess.CompletedProcess(command, 1, "", f"unexpected command: {command}")

        return runner

    def test_sync_round_trip_restores_deleted_file_and_detects_corrupted_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fake_home = root / "remote-home"
            remote_run = fake_home / "abacus" / "outputs" / "run-1"
            (remote_run / "records").mkdir(parents=True)
            (remote_run / "records" / "job1.pkl").write_bytes(b"record-payload-001")
            (remote_run / "records" / ".job2.pkl.tmp").write_bytes(b"in-flight-temp")
            (remote_run / "heartbeat.json").write_text('{"done": 1}\n', encoding="utf-8")
            (remote_run / "notebook.log").write_text("cell 1 ok\n", encoding="utf-8")

            state = root / "state.json"
            state.write_text(json.dumps({"instance_id": 123}), encoding="utf-8")
            local_dir = root / "local-sync" / "run-1"

            with unittest.mock.patch.object(watch, "STATE_FILE", state):
                box = watch.Box(self._make_fake_remote_runner(fake_home))

                # 1. Initial sync copies all durable files (excluding temp files) and hashes match.
                res1 = box.sync("run-1", local_dir)
                self.assertTrue(res1.ok, res1)
                self.assertEqual(res1.files_checked, 3)
                self.assertEqual((local_dir / "records" / "job1.pkl").read_bytes(), b"record-payload-001")
                self.assertFalse((local_dir / "records" / ".job2.pkl.tmp").exists())

                # 2. Deleting a local file is restored on the next sync round-trip.
                target = local_dir / "records" / "job1.pkl"
                target.unlink()
                self.assertFalse(target.exists())
                res2 = box.sync("run-1", local_dir)
                self.assertTrue(res2.ok, res2)
                self.assertEqual(target.read_bytes(), b"record-payload-001")

                # 3. Corrupting a local file (preserving size+mtime so rsync -a skips it) is detected.
                st = target.stat()
                target.write_bytes(b"CORRUPT-yload-001!")
                os.utime(target, (st.st_atime, st.st_mtime))
                res3 = box.sync("run-1", local_dir)
                self.assertFalse(res3.ok)
                self.assertEqual(res3.mismatched, ("records/job1.pkl",))

                # 4. Direct manifest verification also detects arbitrary-length corruption and missing files.
                remote_manifest = watch.local_sha256_manifest(remote_run)
                target.write_bytes(b"short")
                bad = watch.compare_manifests(remote_manifest, watch.local_sha256_manifest(local_dir))
                self.assertFalse(bad.ok)
                self.assertIn("records/job1.pkl", bad.mismatched)

    def test_live_sync_ignores_growing_mutable_files_and_final_sync_verifies_all(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fake_home = root / "remote-home"
            remote_run = fake_home / "abacus" / "outputs" / "run-1"
            (remote_run / "records").mkdir(parents=True)
            (remote_run / "records" / "job1.pkl").write_bytes(b"record-payload-001")
            (remote_run / "nvidia-smi.csv").write_text("ts,util\n1,90\n", encoding="utf-8")
            (remote_run / "notebook.log").write_text("cell 1 start\n", encoding="utf-8")
            (remote_run / "run.log").write_text("started\n", encoding="utf-8")
            (remote_run / "heartbeat.json").write_text('{"done": 1}\n', encoding="utf-8")
            (remote_run / "Abacus_Unified_STGNN_FINAL.ipynb").write_text('{"cells": []}\n', encoding="utf-8")

            state = root / "state.json"
            state.write_text(json.dumps({"instance_id": 123}), encoding="utf-8")
            local_dir = root / "local-sync" / "run-1"
            base_runner = self._make_fake_remote_runner(fake_home)
            grow_between_rsync_and_hash = [True]

            def live_runner(command: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
                res = base_runner(command, **kwargs)
                if Path(command[0]).name == "rsync" and grow_between_rsync_and_hash[0]:
                    # Simulate a live run appending to telemetry/logs/heartbeat after rsync finishes.
                    with (remote_run / "nvidia-smi.csv").open("a", encoding="utf-8") as handle:
                        handle.write("2,95\n")
                    with (remote_run / "notebook.log").open("a", encoding="utf-8") as handle:
                        handle.write("cell 2 running\n")
                    with (remote_run / "run.log").open("a", encoding="utf-8") as handle:
                        handle.write("progress\n")
                    (remote_run / "heartbeat.json").write_text('{"done": 2, "cell": "pass2"}\n', encoding="utf-8")
                    (remote_run / "Abacus_Unified_STGNN_FINAL.ipynb").write_text('{"cells": [1]}\n', encoding="utf-8")
                return res

            with unittest.mock.patch.object(watch, "STATE_FILE", state):
                box = watch.Box(live_runner)

                # Phase 1 (live): growing nvidia-smi.csv, *.log, heartbeat.json do not trigger MISMATCH,
                # yet are still rsynced locally and immutable records are verified.
                res_live = box.sync("run-1", local_dir, live=True)
                self.assertTrue(res_live.ok, res_live)
                self.assertEqual(res_live.files_checked, 1)
                self.assertTrue((local_dir / "nvidia-smi.csv").is_file())
                self.assertTrue((local_dir / "notebook.log").is_file())
                self.assertTrue((local_dir / "heartbeat.json").is_file())

                # Phase 1 (live): real corruption of an immutable record is still caught.
                rec = local_dir / "records" / "job1.pkl"
                st = rec.stat()
                rec.write_bytes(b"CORRUPT-yload-001!")
                os.utime(rec, (st.st_atime, st.st_mtime))
                res_bad = box.sync("run-1", local_dir, live=True)
                self.assertFalse(res_bad.ok)
                self.assertEqual(res_bad.mismatched, ("records/job1.pkl",))

                # Phase 2 (final, timing.json written, writes stopped): full verification checks ALL files.
                rec.unlink()
                grow_between_rsync_and_hash[0] = False
                (remote_run / "timing.json").write_text('{"exit_code": 0}\n', encoding="utf-8")
                res_final = box.sync("run-1", local_dir, live=False)
                self.assertTrue(res_final.ok, res_final)
                self.assertEqual(res_final.files_checked, 7)

                # Phase 2 (final): corrupting nvidia-smi.csv or notebook.log IS now detected.
                for mutable_name in ("nvidia-smi.csv", "notebook.log"):
                    p = local_dir / mutable_name
                    st_m = p.stat()
                    p.write_bytes(b"X" * st_m.st_size)
                    os.utime(p, (st_m.st_atime, st_m.st_mtime))
                res_final_bad = box.sync("run-1", local_dir, live=False)
                self.assertFalse(res_final_bad.ok)
                self.assertEqual(res_final_bad.mismatched, ("notebook.log", "nvidia-smi.csv"))

    def test_sync_mkdir_oserror_returns_failure_instead_of_raising(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            state = root / "state.json"
            state.write_text(json.dumps({"instance_id": 123}), encoding="utf-8")
            blocker = root / "not-a-dir"
            blocker.write_text("file", encoding="utf-8")
            with unittest.mock.patch.object(watch, "STATE_FILE", state):
                box = watch.Box(self._make_fake_remote_runner(root))
                res = box.sync("run-1", blocker)
                self.assertFalse(res.ok)
                self.assertIsNotNone(res.error)

    def test_sync_constructs_exact_rsync_argv_and_manifest_command(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            state = root / "state.json"
            state.write_text(json.dumps({"instance_id": 123}), encoding="utf-8")
            local_dir = root / "local-sync" / "run-1"
            seen: list[list[str]] = []

            def runner(command: list[str], **_kwargs: Any) -> subprocess.CompletedProcess[str]:
                seen.append(command)
                if "ssh-url" in command:
                    return subprocess.CompletedProcess(command, 0, "ssh://root@203.0.113.7:2222\n", "")
                return subprocess.CompletedProcess(command, 0, "", "")

            with (
                unittest.mock.patch.object(watch, "STATE_FILE", state),
                unittest.mock.patch.dict(os.environ, {}, clear=False),
            ):
                os.environ.pop("ABACUS_VAST_SSH_KEY", None)
                os.environ.pop("RSYNC_BIN", None)
                box = watch.Box(runner)

                res_live = box.sync("run-1", local_dir, live=True)
                self.assertTrue(res_live.ok, res_live)
                rsync_cmd = next(cmd for cmd in seen if Path(cmd[0]).name == "rsync")
                expected_ssh = "ssh -o StrictHostKeyChecking=accept-new -o BatchMode=yes -o ConnectTimeout=10 -p 2222"
                self.assertEqual(
                    rsync_cmd,
                    [
                        "rsync", "-a", "--delete",
                        "--exclude", ".*.tmp", "--exclude", "*.partial",
                        "-e", expected_ssh,
                        f"{watch.OPERATOR}@203.0.113.7:abacus/outputs/run-1/",
                        f"{local_dir}/",
                    ],
                )
                ssh_live_cmd = next(cmd[-1] for cmd in seen if Path(cmd[0]).name == "ssh")
                self.assertIn("nvidia-smi.csv", ssh_live_cmd)
                self.assertIn("*.log", ssh_live_cmd)
                self.assertIn("heartbeat.json", ssh_live_cmd)
                self.assertIn("*.ipynb", ssh_live_cmd)

                seen.clear()
                res_final = box.sync("run-1", local_dir, live=False)
                self.assertTrue(res_final.ok, res_final)
                ssh_final_cmd = next(cmd[-1] for cmd in seen if Path(cmd[0]).name == "ssh")
                self.assertNotIn("nvidia-smi.csv", ssh_final_cmd)
                self.assertNotIn("*.log", ssh_final_cmd)
                self.assertNotIn("heartbeat.json", ssh_final_cmd)
                self.assertNotIn("*.ipynb", ssh_final_cmd)

    def test_sync_error_returns_cover_every_failure_branch(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            state = root / "state.json"
            state.write_text(json.dumps({"instance_id": 123}), encoding="utf-8")
            local_dir = root / "local-sync" / "run-1"

            # 1. SSH resolve failure
            with unittest.mock.patch.object(watch, "STATE_FILE", root / "missing-state.json"):
                res_resolve = watch.Box(lambda cmd, **kw: subprocess.CompletedProcess(cmd, 0, "", "")).sync("run-1", local_dir)
                self.assertFalse(res_resolve.ok)
                self.assertIn("SSH", res_resolve.error or "")

            def make_runner(*, rsync_rc: int = 0, ssh_rc: int = 0, ssh_out: str = ""):
                def runner(command: list[str], **_kwargs: Any) -> subprocess.CompletedProcess[str]:
                    exe = Path(command[0]).name
                    if "ssh-url" in command:
                        return subprocess.CompletedProcess(command, 0, "ssh://root@203.0.113.7:2222\n", "")
                    if exe == "rsync":
                        return subprocess.CompletedProcess(command, rsync_rc, "", "rsync err" if rsync_rc else "")
                    if exe == "ssh":
                        return subprocess.CompletedProcess(command, ssh_rc, ssh_out, "ssh err" if ssh_rc else "")
                    return subprocess.CompletedProcess(command, 1, "", "")
                return runner

            with unittest.mock.patch.object(watch, "STATE_FILE", state):
                # 2. rsync non-zero exit
                res_rsync = watch.Box(make_runner(rsync_rc=23)).sync("run-1", local_dir)
                self.assertFalse(res_rsync.ok)
                self.assertEqual(res_rsync.error, "rsync failed (exit 23)")

                # 3. remote sha256sum non-zero exit
                res_sha = watch.Box(make_runner(ssh_rc=2)).sync("run-1", local_dir)
                self.assertFalse(res_sha.ok)
                self.assertEqual(res_sha.error, "remote sha256sum failed (exit 2)")

                # 4. malformed remote manifest line
                res_bad_manifest = watch.Box(make_runner(ssh_out="not-a-valid-sha-line\n")).sync("run-1", local_dir)
                self.assertFalse(res_bad_manifest.ok)
                self.assertIn("malformed sha256sum line", res_bad_manifest.error or "")

                # 5. OSError reading local files for hashing
                valid_line = f"{'a' * 64}  ./records/job1.pkl\n"
                with unittest.mock.patch.object(watch, "local_sha256_manifest", side_effect=OSError("disk read error")):
                    res_local_err = watch.Box(make_runner(ssh_out=valid_line)).sync("run-1", local_dir)
                    self.assertFalse(res_local_err.ok)
                    self.assertIn("disk read error", res_local_err.error or "")

                # 6. remote manifest names a file missing locally
                res_missing = watch.Box(make_runner(ssh_out=valid_line)).sync("run-1", local_dir)
                self.assertFalse(res_missing.ok)
                self.assertEqual(res_missing.missing, ("records/job1.pkl",))

    def test_sync_deletes_stale_local_files_and_compare_manifests_reports_local_only(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fake_home = root / "remote-home"
            remote_run = fake_home / "abacus" / "outputs" / "run-1"
            (remote_run / "records").mkdir(parents=True)
            (remote_run / "records" / "job1.pkl").write_bytes(b"record-1")
            state = root / "state.json"
            state.write_text(json.dumps({"instance_id": 123}), encoding="utf-8")
            local_dir = root / "local-sync" / "run-1"
            (local_dir / "records").mkdir(parents=True)
            stale = local_dir / "records" / "stale.pkl"
            stale.write_bytes(b"leftover")
            excluded = local_dir / "records" / ".keep.tmp"
            excluded.write_bytes(b"excluded-temp")

            with unittest.mock.patch.object(watch, "STATE_FILE", state):
                box = watch.Box(self._make_fake_remote_runner(fake_home))
                res = box.sync("run-1", local_dir)
                self.assertTrue(res.ok, res)
                self.assertFalse(stale.exists())
                self.assertTrue(excluded.exists())

            # Direct compare_manifests reports local-only files as extra and fails ok.
            diff = watch.compare_manifests({"a.pkl": "1" * 64}, {"a.pkl": "1" * 64, "orphan.pkl": "2" * 64})
            self.assertFalse(diff.ok)
            self.assertEqual(diff.extra, ("orphan.pkl",))

            # Watcher._sync_poll includes extra=... in its mismatch alarm.
            class ExtraBox(FakeBox):
                def sync(self, run: str, local_dir: Path, *, live: bool = False) -> Any:
                    return watch.SyncResult(ok=False, files_checked=1, extra=("orphan.pkl",))

            alerts: list[str] = []
            w = watch.Watcher(
                run="run-1", env={}, max_hours=1.0, box=ExtraBox([[done(OK)]]),
                log_path=root / "w.md", outputs_dir=root, sync_dir=root / "sync",
                notifier=alerts.append, sleep=lambda _: None, clock=lambda: 0.0,
            )
            self.assertEqual(w.loop(), "success")
            self.assertTrue(any("extra=orphan.pkl" in a for a in alerts), alerts)


class CreditBurnTests(unittest.TestCase):
    def _cli_runner(self, user_payload: Any, instances_payload: Any):
        commands: list[list[str]] = []

        def runner(command: list[str], **_kwargs: Any) -> subprocess.CompletedProcess[str]:
            commands.append(command)
            if command[1:4] == ["show", "user", "--raw"]:
                return subprocess.CompletedProcess(command, 0, json.dumps(user_payload), "")
            if command[1:4] == ["show", "instances", "--raw"]:
                return subprocess.CompletedProcess(command, 0, json.dumps(instances_payload), "")
            return subprocess.CompletedProcess(command, 1, "", f"unexpected: {command}")

        return runner, commands

    def test_box_credit_status_sums_only_running_instances_dph(self) -> None:
        instances = [
            {"id": 1, "actual_status": "running", "dph_total": 6.0},
            {"id": 2, "actual_status": "running", "dph": 4.0},
            {"id": 3, "actual_status": "stopped", "dph_total": 8.0},
            {"id": 4, "cur_state": "exited", "dph_total": 5.0},
        ]
        runner, commands = self._cli_runner({"credit": 25.0}, instances)
        box = watch.Box(runner)
        status = box.credit_status()
        self.assertIsNotNone(status)
        self.assertEqual(status.credit_usd, 25.0)
        self.assertEqual(status.burn_per_hour_usd, 10.0)
        self.assertAlmostEqual(status.hours_left, 2.5)
        self.assertEqual(commands[0][-3:], ["show", "user", "--raw"])
        self.assertEqual(commands[1][-3:], ["show", "instances", "--raw"])

    def test_credit_alerts_at_3h_and_1h_and_never_stops_run(self) -> None:
        # Burn rate is $10/h across two running instances (stopped instance ignored).
        # Sequence of credit readings:
        #   poll 1: $40 (4.0 h left) -> no alert
        #   poll 2: $25 (2.5 h left) -> first alert (< 3 h)
        #   poll 3: $20 (2.0 h left) -> no duplicate alert
        #   poll 4: $5  (0.5 h left) -> second alert (< 1 h)
        #   poll 5: $3  (0.3 h left) -> no duplicate alert
        credit_readings = iter([40.0, 25.0, 20.0, 5.0, 3.0])
        instances = [
            {"id": 1, "actual_status": "running", "dph_total": 6.0},
            {"id": 2, "actual_status": "running", "dph_total": 4.0},
            {"id": 3, "actual_status": "stopped", "dph_total": 12.0},
        ]

        def cli_runner(command: list[str], **_kwargs: Any) -> subprocess.CompletedProcess[str]:
            if command[1:4] == ["show", "user", "--raw"]:
                return subprocess.CompletedProcess(command, 0, json.dumps({"credit": next(credit_readings)}), "")
            if command[1:4] == ["show", "instances", "--raw"]:
                return subprocess.CompletedProcess(command, 0, json.dumps(instances), "")
            return subprocess.CompletedProcess(command, 1, "", "")

        real_box = watch.Box(cli_runner)

        class CreditFakeBox(FakeBox):
            def credit_status(self) -> Any:
                return real_box.credit_status()

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            alerts: list[str] = []
            hc_calls: list[tuple[str, str]] = []
            now = [0.0]

            def sleep(seconds: float) -> None:
                now[0] += seconds

            box = CreditFakeBox([[running(1), running(2), running(3), running(4), done(OK)]])
            watcher = watch.Watcher(
                run="run-1",
                env={"ABACUS_6A_WORKERS": "4"},
                max_hours=5.0,
                box=box,
                log_path=tmp_path / "watch.md",
                outputs_dir=tmp_path,
                notifier=alerts.append,
                hc_target="t2xy",
                hc_sender=lambda t, m: hc_calls.append((t, m)) or True,
                sleep=sleep,
                clock=lambda: now[0],
                interval=120.0,
            )
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                self.assertEqual(watcher.loop(), "success")

            self.assertNotIn("stop run-1", box.calls)
            credit_alerts = [m for m in alerts if "credit" in m.lower()]
            self.assertEqual(len(credit_alerts), 2, credit_alerts)
            self.assertIn("2.50 h", credit_alerts[0])
            self.assertIn("< 3 h", credit_alerts[0])
            self.assertIn("0.50 h", credit_alerts[1])
            self.assertIn("< 1 h", credit_alerts[1])

            hc_credit = [m for target, m in hc_calls if target == "t2xy" and "credit" in m.lower()]
            self.assertEqual(len(hc_credit), 2, hc_credit)

            # Verify timestamped lines were printed for both alerts.
            out_lines = [line for line in buf.getvalue().splitlines() if "credit" in line.lower()]
            self.assertEqual(len(out_lines), 2, out_lines)
            for line in out_lines:
                self.assertRegex(line, r"^\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}Z ALARM:")

    def test_credit_four_hours_left_produces_no_alert(self) -> None:
        instances = [{"id": 1, "actual_status": "running", "dph_total": 10.0}]
        runner, _ = self._cli_runner({"credit": 40.0}, instances)
        real_box = watch.Box(runner)

        class CreditFakeBox(FakeBox):
            def credit_status(self) -> Any:
                return real_box.credit_status()

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            alerts: list[str] = []
            hc_calls: list[tuple[str, str]] = []
            now = [0.0]
            box = CreditFakeBox([[running(1), done(OK)]])
            watcher = watch.Watcher(
                run="run-1", env={}, max_hours=5.0, box=box, log_path=tmp_path / "watch.md",
                outputs_dir=tmp_path, notifier=alerts.append, hc_target="t2xy",
                hc_sender=lambda t, m: hc_calls.append((t, m)) or True,
                sleep=lambda s: now.__setitem__(0, now[0] + s), clock=lambda: now[0], interval=120.0,
            )
            self.assertEqual(watcher.loop(), "success")
            self.assertFalse(any("credit" in m.lower() for m in alerts))
            self.assertFalse(any("credit" in m.lower() for _, m in hc_calls))


if __name__ == "__main__":
    unittest.main()
