"""Tests for spawned-pool rebuild-once recovery on BrokenProcessPool and CUDA/NVML infra errors (T9)."""
from __future__ import annotations

import functools
import io
import json
import os
import re
import tempfile
import unittest
from contextlib import redirect_stderr
from pathlib import Path
from unittest import mock

import torch
from _spawn_probe import run_pool_script

from abacus_core.model import walkforward

_run_pool_script = functools.partial(run_pool_script, timeout=120, deterministic=True)


def _call_counts(state_dir: Path, n_items: int) -> list[int]:
    return [len(list(state_dir.glob(f"call_{i}_*.mark"))) for i in range(n_items)]


class InfraPatternClassificationTests(unittest.TestCase):
    def test_matches_nvml_and_cuda_unavailable_family(self) -> None:
        infra_errors: tuple[BaseException, ...] = (
            RuntimeError("Can't initialize NVML"),
            RuntimeError("NVML initialization failed"),
            RuntimeError("CUDA driver initialization failed"),
            RuntimeError("Found no CUDA-capable device"),
            RuntimeError("CUDA unavailable on worker"),
            RuntimeError("CUDA is not available; run on device='cpu' or on a GPU box"),
            AssertionError("torch.cuda.is_available() is False"),
            RuntimeError("CUDA error: cudaErrorDevicesUnavailable"),
            RuntimeError("nvidia-cuda-mps-server exited with status 1"),
            walkforward.WorkerError("NVMLError: NVML failed\nTraceback (most recent call last):\n  ..."),
            walkforward.WorkerSetupError("Can't initialize NVML"),
        )
        for error in infra_errors:
            with self.subTest(error=repr(error)):
                self.assertTrue(walkforward._is_pool_infra_error(error))

    def test_rejects_non_infra_and_env_settings_errors(self) -> None:
        non_infra: tuple[BaseException, ...] = (
            ValueError("bad fold input"),
            RuntimeError("the head fails"),
            RuntimeError("CUDA out of memory"),
            OSError("No space left on device"),
            walkforward.WorkerSetupError(
                "a spawned worker sees PYTORCH_NVML_BASED_CUDA_CHECK='1', the parent None"
            ),
            walkforward.WorkerSetupError(
                "CUDA_MPS_PIPE_DIRECTORY='/tmp/nvidia-mps-1' does not match GPU id '0'"
            ),
            walkforward.WorkerError(
                "ValueError: bad input\nTraceback (most recent call last):\n"
                "  File 'walkforward.py', line 1: PYTORCH_NVML_BASED_CUDA_CHECK"
            ),
        )
        for error in non_infra:
            with self.subTest(error=repr(error)):
                self.assertFalse(walkforward._is_pool_infra_error(error))


class SpawnPoolRebuildTests(unittest.TestCase):
    def test_nvml_failure_once_rebuilds_once_preserves_order_initializer_and_skips_yielded_items(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            state_dir = Path(tmp)
            done = _run_pool_script(
                f"""
state_dir = Path({tmp!r})
clean_dir = state_dir / "clean"
clean_dir.mkdir()
shared = {{"tag": "rebuild-shared", "vals": [1, 2, 3]}}
clean_items = [(str(clean_dir), i, "ok", 0, None) for i in range(6)]
clean_results = list(
    walkforward._map_spawned(
        probe.rebuild_worker,
        clean_items,
        2,
        describe=lambda it: f"item {{it[1]}}",
        shared=shared,
    )
)
probe_calls = []
walkforward._probe_cuda_spawned = lambda *a, **kw: (probe_calls.append([list(a[0]) if a[0] is not None else None, a[1]]), True)[1]
items = [
    (str(state_dir), i, "nvml" if i == 2 else "ok", 1 if i == 2 else 0, 1 if i == 2 else None)
    for i in range(6)
]
results = []
for idx, row in enumerate(
    walkforward._map_spawned(
        probe.rebuild_worker,
        items,
        2,
        describe=lambda it: f"item {{it[1]}}",
        shared=shared,
    )
):
    results.append(row)
    (state_dir / f"yielded_{{idx}}.mark").write_text("1")
print(json.dumps({{
    "clean": [r[0] for r in clean_results],
    "results": results,
    "probe_calls": probe_calls,
}}))
""",
                env={"ABACUS_WORKER_GPUS": "2,5", "ABACUS_MPS_PIPE_PREFIX": "/tmp/nvidia-mps-"},  # noqa: S108  # literal /tmp fixture path, never opened
            )
            self.assertEqual(done.returncode, 0, done.stderr[-2000:])
            out = json.loads(done.stdout.strip().splitlines()[-1])
            results = out["results"]
            self.assertEqual([r[0] for r in results], out["clean"])
            self.assertEqual([r[0] for r in results], [0, 10, 20, 30, 40, 50])
            self.assertEqual(out["probe_calls"], [[["2", "5"], "/tmp/nvidia-mps-"]])  # noqa: S108  # literal /tmp fixture path, never opened
            # Shared payload and GPU/MPS pinning survive the rebuild on every item.
            for row in results:
                self.assertEqual(row[2], {"tag": "rebuild-shared", "vals": [1, 2, 3]})
                self.assertEqual(row[3], "0")
                self.assertIn(row[4], ("/tmp/nvidia-mps-2", "/tmp/nvidia-mps-5"))  # noqa: S108  # literal /tmp fixture path, never opened
            # Earlier-yielded items (0 and 1) must NOT be refitted.
            counts = _call_counts(state_dir, 6)
            self.assertEqual(counts[0], 1, f"item 0 refitted: {counts}")
            self.assertEqual(counts[1], 1, f"item 1 refitted: {counts}")
            self.assertEqual(counts[2], 2, f"item 2 should fail once then succeed: {counts}")
            # Exactly one stderr rebuild line naming the waited-on item and cause.
            rebuild_lines = [line for line in done.stderr.splitlines() if "rebuild" in line.lower()]
            self.assertEqual(len(rebuild_lines), 1, done.stderr)
            self.assertIn("item 2", rebuild_lines[0])
            self.assertIn("Can't initialize NVML", rebuild_lines[0])

    def test_same_nvml_failure_twice_reraises_without_second_rebuild(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            state_dir = Path(tmp)
            # Fails on attempts 1 and 2, would succeed on attempt 3 (catches unlimited-rebuild mutations).
            done = _run_pool_script(
                f"""
state_dir = Path({tmp!r})
probe_calls = []
walkforward._probe_cuda_spawned = lambda *a, **kw: (probe_calls.append(1), True)[1]
items = [
    (str(state_dir), i, "nvml" if i == 2 else "ok", 2 if i == 2 else 0, 1 if i == 2 else None)
    for i in range(6)
]
raised = None
yielded = []
try:
    for idx, row in enumerate(
        walkforward._map_spawned(
            probe.rebuild_worker,
            items,
            2,
            describe=lambda it: f"item {{it[1]}}",
        )
    ):
        yielded.append(row[0])
        (state_dir / f"yielded_{{idx}}.mark").write_text("1")
except Exception as error:
    raised = [type(error).__name__, str(error)]
print(json.dumps({{"raised": raised, "yielded": yielded, "probe_calls": len(probe_calls)}}))
""",
            )
            self.assertEqual(done.returncode, 0, done.stderr[-2000:])
            out = json.loads(done.stdout.strip().splitlines()[-1])
            self.assertEqual(out["raised"], ["RuntimeError", "Can't initialize NVML"])
            self.assertEqual(out["yielded"], [0, 10])
            self.assertEqual(out["probe_calls"], 1)
            counts = _call_counts(state_dir, 6)
            self.assertEqual(counts[0], 1)
            self.assertEqual(counts[1], 1)
            self.assertEqual(counts[2], 2)
            rebuild_lines = [line for line in done.stderr.splitlines() if "rebuild" in line.lower()]
            self.assertEqual(len(rebuild_lines), 1, done.stderr)

    def test_non_infra_exception_reraises_immediately_with_no_rebuild(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            state_dir = Path(tmp)
            # Fails once with ValueError; would succeed on attempt 2 if mistakenly retried.
            done = _run_pool_script(
                f"""
state_dir = Path({tmp!r})
probe_calls = []
walkforward._probe_cuda_spawned = lambda *a, **kw: (probe_calls.append(1), True)[1]
items = [
    (str(state_dir), i, "non_infra" if i == 2 else "ok", 1 if i == 2 else 0, 1 if i == 2 else None)
    for i in range(6)
]
raised = None
yielded = []
try:
    for idx, row in enumerate(
        walkforward._map_spawned(
            probe.rebuild_worker,
            items,
            2,
            describe=lambda it: f"item {{it[1]}}",
        )
    ):
        yielded.append(row[0])
        (state_dir / f"yielded_{{idx}}.mark").write_text("1")
except Exception as error:
    raised = [type(error).__name__, str(error)]
print(json.dumps({{"raised": raised, "yielded": yielded, "probe_calls": len(probe_calls)}}))
""",
            )
            self.assertEqual(done.returncode, 0, done.stderr[-2000:])
            out = json.loads(done.stdout.strip().splitlines()[-1])
            self.assertEqual(out["raised"], ["ValueError", "bad fold input"])
            self.assertEqual(out["yielded"], [0, 10])
            self.assertEqual(out["probe_calls"], 0)
            counts = _call_counts(state_dir, 6)
            self.assertEqual(counts[2], 1)
            rebuild_lines = [line for line in done.stderr.splitlines() if "rebuild" in line.lower()]
            self.assertEqual(rebuild_lines, [], done.stderr)

    def test_broken_process_pool_once_rebuilds_once_and_matches_clean_run(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            state_dir = Path(tmp)
            done = _run_pool_script(
                f"""
state_dir = Path({tmp!r})
clean_dir = state_dir / "clean"
clean_dir.mkdir()
shared = {{"k": "v"}}
clean_items = [(str(clean_dir), i, "ok", 0, None) for i in range(6)]
clean_results = list(
    walkforward._map_spawned(
        probe.rebuild_worker,
        clean_items,
        2,
        describe=lambda it: f"item {{it[1]}}",
        shared=shared,
    )
)
probe_calls = []
walkforward._probe_cuda_spawned = lambda *a, **kw: (probe_calls.append(1), True)[1]
items = [
    (str(state_dir), i, "exit" if i == 2 else "ok", 1 if i == 2 else 0, 1 if i == 2 else None)
    for i in range(6)
]
results = []
for idx, row in enumerate(
    walkforward._map_spawned(
        probe.rebuild_worker,
        items,
        2,
        describe=lambda it: f"item {{it[1]}}",
        shared=shared,
    )
):
    results.append(row)
    (state_dir / f"yielded_{{idx}}.mark").write_text("1")
print(json.dumps({{
    "clean": [r[0] for r in clean_results],
    "results": results,
    "probe_calls": len(probe_calls),
}}))
""",
            )
            self.assertEqual(done.returncode, 0, done.stderr[-2000:])
            out = json.loads(done.stdout.strip().splitlines()[-1])
            results = out["results"]
            self.assertEqual([r[0] for r in results], out["clean"])
            self.assertEqual([r[0] for r in results], [0, 10, 20, 30, 40, 50])
            self.assertTrue(all(r[2] == {"k": "v"} for r in results))
            self.assertEqual(out["probe_calls"], 1)
            counts = _call_counts(state_dir, 6)
            self.assertEqual(counts[0], 1, f"item 0 refitted: {counts}")
            self.assertEqual(counts[1], 1, f"item 1 refitted: {counts}")
            self.assertEqual(counts[2], 2, f"item 2 should exit once then succeed: {counts}")
            rebuild_lines = [line for line in done.stderr.splitlines() if "rebuild" in line.lower()]
            self.assertEqual(len(rebuild_lines), 1, done.stderr)
            self.assertIn("item 2", rebuild_lines[0])
            self.assertIn("BrokenProcessPool", rebuild_lines[0])

    def test_broken_process_pool_twice_reraises_without_second_rebuild(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            state_dir = Path(tmp)
            done = _run_pool_script(
                f"""
state_dir = Path({tmp!r})
probe_calls = []
walkforward._probe_cuda_spawned = lambda *a, **kw: (probe_calls.append(1), True)[1]
items = [
    (str(state_dir), i, "exit" if i == 2 else "ok", 2 if i == 2 else 0, 1 if i == 2 else None)
    for i in range(6)
]
raised = None
try:
    for idx, row in enumerate(
        walkforward._map_spawned(
            probe.rebuild_worker,
            items,
            2,
            describe=lambda it: f"item {{it[1]}}",
        )
    ):
        (state_dir / f"yielded_{{idx}}.mark").write_text("1")
except Exception as error:
    raised = [type(error).__name__, str(error)]
print(json.dumps({{"raised": raised, "probe_calls": len(probe_calls)}}))
""",
            )
            self.assertEqual(done.returncode, 0, done.stderr[-2000:])
            out = json.loads(done.stdout.strip().splitlines()[-1])
            self.assertIsNotNone(out["raised"])
            self.assertEqual(out["raised"][0], "RuntimeError")
            self.assertIn("item 2", out["raised"][1])
            self.assertEqual(out["probe_calls"], 1)
            counts = _call_counts(state_dir, 6)
            self.assertEqual(counts[2], 2)

    def test_broken_process_pool_during_submit_rebuilds_once_and_preserves_order(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            state_dir = Path(tmp)
            done = _run_pool_script(
                f"""
from concurrent.futures import ProcessPoolExecutor

state_dir = Path({tmp!r})
probe_calls = []
walkforward._probe_cuda_spawned = lambda *a, **kw: (probe_calls.append(1), True)[1]
pools = []
real_submit = ProcessPoolExecutor.submit
def spy_submit(self, fn, *args, **kwargs):
    if not pools or pools[-1] is not self:
        pools.append(self)
    return real_submit(self, fn, *args, **kwargs)
ProcessPoolExecutor.submit = spy_submit

def lazy():
    for i in range(6):
        if i == 5:
            # Wait deterministically until the executor marks itself broken after item 2 calls os._exit(1).
            deadline = time.monotonic() + 30.0
            while not (pools and getattr(pools[0], "_broken", None)) and time.monotonic() < deadline:
                time.sleep(0.02)
            assert pools and getattr(pools[0], "_broken", None), "pool did not break before yielding item 5"
        yield (str(state_dir), i, "exit" if i == 2 else "ok", 1 if i == 2 else 0, 1 if i == 2 else None)

results = []
try:
    for idx, row in enumerate(
        walkforward._map_spawned(
            probe.rebuild_worker,
            lazy(),
            2,
            describe=lambda it: f"item {{it[1]}}",
        )
    ):
        results.append(row)
        (state_dir / f"yielded_{{idx}}.mark").write_text("1")
finally:
    ProcessPoolExecutor.submit = real_submit
print(json.dumps({{"results": [r[0] for r in results], "probe_calls": len(probe_calls)}}))
""",
            )
            self.assertEqual(done.returncode, 0, done.stderr[-2000:])
            out = json.loads(done.stdout.strip().splitlines()[-1])
            self.assertEqual(out["results"], [0, 10, 20, 30, 40, 50])
            self.assertEqual(out["probe_calls"], 1)
            counts = _call_counts(state_dir, 6)
            self.assertEqual(counts[0], 1)
            self.assertEqual(counts[1], 1)
            self.assertEqual(counts[2], 2)
            rebuild_lines = [line for line in done.stderr.splitlines() if "rebuild" in line.lower()]
            self.assertEqual(len(rebuild_lines), 1, done.stderr)
            self.assertIn("submitting", rebuild_lines[0])
            self.assertIn("item 2", rebuild_lines[0])
            self.assertIn("BrokenProcessPool", rebuild_lines[0])

    def test_failed_cuda_probe_skips_rebuild_and_reraises_original_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            state_dir = Path(tmp)
            done = _run_pool_script(
                f"""
state_dir = Path({tmp!r})
probe_calls = []
walkforward._probe_cuda_spawned = lambda *a, **kw: (probe_calls.append(1), False)[1]
items = [(str(state_dir), i, "nvml" if i == 0 else "ok", 1 if i == 0 else 0, None) for i in range(3)]
raised = None
try:
    list(walkforward._map_spawned(probe.rebuild_worker, items, 2, describe=lambda it: f"item {{it[1]}}"))
except Exception as error:
    raised = [type(error).__name__, str(error)]
print(json.dumps({{"raised": raised, "probe_calls": len(probe_calls)}}))
""",
            )
            self.assertEqual(done.returncode, 0, done.stderr[-2000:])
            out = json.loads(done.stdout.strip().splitlines()[-1])
            self.assertEqual(out["raised"][0], "RuntimeError")
            self.assertIn("Can't initialize NVML", out["raised"][1])
            self.assertIn("probe failed on GPU default", out["raised"][1])
            self.assertEqual(out["probe_calls"], 1)
            self.assertEqual(_call_counts(state_dir, 3)[0], 1)
            rebuild_lines = [line for line in done.stderr.splitlines() if "rebuild" in line.lower()]
            self.assertEqual(rebuild_lines, [], done.stderr)

    def test_real_cuda_probe_runs_in_fresh_spawned_process_without_initializing_parent_cuda(self) -> None:
        done = _run_pool_script(
            """
ok = walkforward._probe_cuda_spawned()
print(json.dumps({"ok": ok, "parent_cuda_initialized": bool(torch.cuda.is_initialized())}))
""",
        )
        self.assertEqual(done.returncode, 0, done.stderr[-2000:])
        out = json.loads(done.stdout.strip().splitlines()[-1])
        self.assertFalse(out["parent_cuda_initialized"])
        self.assertEqual(out["ok"], bool(torch.cuda.is_available()))

    def test_real_probe_child_with_unavailable_cuda_exits_nonzero_and_logs_gpu_to_stderr(self) -> None:
        for label, probe_call, env, expected_gpu in (
            ("unusable_gpu_id", 'walkforward._probe_cuda_spawned(("999",))', {}, "999"),
            ("empty_cuda_visible_devices", "walkforward._probe_cuda_spawned()", {"CUDA_VISIBLE_DEVICES": ""}, "default"),
        ):
            with self.subTest(case=label):
                done = _run_pool_script(
                    f"""
ok = {probe_call}
print(json.dumps({{
    "ok": ok,
    "failed_gpu": walkforward._last_probe_failed_gpu,
    "parent_cuda_initialized": bool(torch.cuda.is_initialized()),
}}))
""",
                    env=env,
                )
                self.assertEqual(done.returncode, 0, done.stderr[-2000:])
                out = json.loads(done.stdout.strip().splitlines()[-1])
                self.assertFalse(out["ok"])
                self.assertEqual(out["failed_gpu"], expected_gpu)
                self.assertFalse(out["parent_cuda_initialized"])
                probe_lines = [
                    line for line in done.stderr.splitlines() if f"CUDA probe failed on GPU {expected_gpu}:" in line
                ]
                self.assertEqual(len(probe_lines), 1, done.stderr)
                self.assertRegex(
                    probe_lines[0],
                    rf"CUDA probe failed on GPU {re.escape(expected_gpu)}: (?:RuntimeError|AssertionError): \S+",
                )

    def test_cuda_probe_checks_every_gpu_id_and_fails_when_one_is_bad(self) -> None:
        for label, gpu_ids, fail_gpu, expected_ok, expected_probed in (
            ("all_pass", ("0", "1", "2"), "", True, ["0", "1", "2"]),
            ("second_gpu_fails", ("0", "1", "2"), "1", False, ["0", "1"]),
            ("last_gpu_fails", ("0", "1", "2"), "2", False, ["0", "1", "2"]),
            ("deduplicates_gpu_ids", ("0", "1", "0"), "", True, ["0", "1"]),
        ):
            with self.subTest(case=label), tempfile.TemporaryDirectory() as tmp:
                done = _run_pool_script(
                    f"""
walkforward._run_cuda_probe_child = probe.fake_cuda_probe_child
ok = walkforward._probe_cuda_spawned({gpu_ids!r}, "/tmp/nvidia-mps-")
print(json.dumps({{"ok": ok, "parent_pid": os.getpid()}}))
""",
                    env={
                        "ABACUS_FAKE_PROBE_DIR": tmp,
                        "ABACUS_FAKE_PROBE_FAIL_GPU": fail_gpu,
                    },
                )
                self.assertEqual(done.returncode, 0, done.stderr[-2000:])
                out = json.loads(done.stdout.strip().splitlines()[-1])
                self.assertEqual(out["ok"], expected_ok)
                records = [json.loads(p.read_text()) for p in sorted(Path(tmp).glob("*.json"))]
                self.assertEqual(sorted(r["gpu_id"] for r in records), sorted(expected_probed))
                # Every probe ran in its own fresh spawned child process (distinct PIDs, none equal to parent).
                pids = [r["pid"] for r in records]
                self.assertEqual(len(set(pids)), len(expected_probed))
                self.assertNotIn(out["parent_pid"], pids)
                self.assertTrue(all(r["mps_pipe_prefix"] == "/tmp/nvidia-mps-" for r in records))  # noqa: S108  # literal /tmp fixture path, never opened

    def test_bad_non_first_gpu_fails_probe_and_does_not_burn_rebuild(self) -> None:
        with tempfile.TemporaryDirectory() as state_tmp, tempfile.TemporaryDirectory() as probe_tmp:
            state_dir = Path(state_tmp)
            done = _run_pool_script(
                f"""
state_dir = Path({state_tmp!r})
walkforward._run_cuda_probe_child = probe.fake_cuda_probe_child
items = [(str(state_dir), i, "nvml" if i == 0 else "ok", 1 if i == 0 else 0, None) for i in range(3)]
raised = None
try:
    list(walkforward._map_spawned(probe.rebuild_worker, items, 2, describe=lambda it: f"item {{it[1]}}"))
except Exception as error:
    raised = [type(error).__name__, str(error)]
print(json.dumps({{"raised": raised}}))
""",
                env={
                    "ABACUS_WORKER_GPUS": "0,1",
                    "ABACUS_FAKE_PROBE_DIR": probe_tmp,
                    "ABACUS_FAKE_PROBE_FAIL_GPU": "1",
                },
            )
            self.assertEqual(done.returncode, 0, done.stderr[-2000:])
            out = json.loads(done.stdout.strip().splitlines()[-1])
            self.assertEqual(out["raised"][0], "RuntimeError")
            self.assertIn("Can't initialize NVML", out["raised"][1])
            self.assertIn("probe failed on GPU 1", out["raised"][1])
            self.assertEqual(_call_counts(state_dir, 3)[0], 1)
            records = [json.loads(p.read_text()) for p in Path(probe_tmp).glob("*.json")]
            self.assertEqual(sorted(r["gpu_id"] for r in records), ["0", "1"])
            rebuild_lines = [line for line in done.stderr.splitlines() if "rebuild" in line.lower()]
            self.assertEqual(rebuild_lines, [], done.stderr)

    def test_broken_process_pool_with_failed_probe_names_failed_gpu_in_reraised_error(self) -> None:
        with tempfile.TemporaryDirectory() as state_tmp, tempfile.TemporaryDirectory() as probe_tmp:
            done = _run_pool_script(
                f"""
state_dir = Path({state_tmp!r})
walkforward._run_cuda_probe_child = probe.fake_cuda_probe_child
items = [(str(state_dir), i, "exit" if i == 0 else "ok", 1 if i == 0 else 0, None) for i in range(3)]
raised = None
try:
    list(walkforward._map_spawned(probe.rebuild_worker, items, 2, describe=lambda it: f"item {{it[1]}}"))
except Exception as error:
    raised = [type(error).__name__, str(error)]
print(json.dumps({{"raised": raised}}))
""",
                env={
                    "ABACUS_WORKER_GPUS": "0,1",
                    "ABACUS_FAKE_PROBE_DIR": probe_tmp,
                    "ABACUS_FAKE_PROBE_FAIL_GPU": "1",
                },
            )
            self.assertEqual(done.returncode, 0, done.stderr[-2000:])
            out = json.loads(done.stdout.strip().splitlines()[-1])
            self.assertEqual(out["raised"][0], "RuntimeError")
            self.assertIn("item 0", out["raised"][1])
            self.assertIn("probe failed on GPU 1", out["raised"][1])


class CudaProbeLifecycleTests(unittest.TestCase):
    """Cover _probe_cuda_spawned's success, non-zero exit, timeout->terminate, and timeout->terminate->kill paths."""

    def _run_with_fake_procs(
        self,
        specs: list[tuple[list[bool], int | None]],
        *,
        gpu_ids: tuple[str, ...] | None = None,
        mps_pipe_prefix: str | None = None,
        timeout: float = 12.5,
    ) -> tuple[bool, list[mock.MagicMock], list[tuple[object, tuple[object, ...]]]]:
        created: list[mock.MagicMock] = []
        calls: list[tuple[object, tuple[object, ...]]] = []

        def make_proc(*, target: object, args: tuple[object, ...]) -> mock.MagicMock:
            alive_seq, exitcode = specs[len(created)]
            proc = mock.MagicMock()
            proc.is_alive.side_effect = list(alive_seq)
            proc.exitcode = exitcode
            created.append(proc)
            calls.append((target, args))
            return proc

        fake_ctx = mock.MagicMock()
        fake_ctx.Process.side_effect = make_proc
        with mock.patch.object(walkforward.multiprocessing, "get_context", return_value=fake_ctx) as get_ctx:
            ok = walkforward._probe_cuda_spawned(gpu_ids, mps_pipe_prefix, timeout=timeout)
        get_ctx.assert_called_with("spawn")
        return ok, created, calls

    def test_probe_success_and_nonzero_exit_paths(self) -> None:
        ok, procs, calls = self._run_with_fake_procs(
            [([False], 0), ([False], 0)],
            gpu_ids=("2", "5"),
            mps_pipe_prefix="/tmp/nvidia-mps-",  # noqa: S108  # literal /tmp fixture path, never opened
            timeout=15.0,
        )
        self.assertTrue(ok)
        self.assertEqual(
            calls,
            [
                (walkforward._run_cuda_probe_child, ("2", "/tmp/nvidia-mps-")),  # noqa: S108  # literal /tmp fixture path, never opened
                (walkforward._run_cuda_probe_child, ("5", "/tmp/nvidia-mps-")),  # noqa: S108  # literal /tmp fixture path, never opened
            ],
        )
        for proc in procs:
            proc.start.assert_called_once_with()
            proc.join.assert_called_once_with(timeout=15.0)
            proc.terminate.assert_not_called()
            proc.kill.assert_not_called()

        ok_fail, fail_procs, _ = self._run_with_fake_procs(
            [([False], 0), ([False], 1)],
            gpu_ids=("2", "5"),
            timeout=15.0,
        )
        self.assertFalse(ok_fail)
        self.assertEqual(len(fail_procs), 2)
        fail_procs[1].terminate.assert_not_called()
        fail_procs[1].kill.assert_not_called()

    def test_probe_timeout_terminates_then_returns_false(self) -> None:
        ok, procs, _ = self._run_with_fake_procs([([True, False], None)], timeout=7.5)
        self.assertFalse(ok)
        proc = procs[0]
        proc.start.assert_called_once_with()
        self.assertEqual(proc.join.call_args_list, [mock.call(timeout=7.5), mock.call(timeout=10.0)])
        proc.terminate.assert_called_once_with()
        proc.kill.assert_not_called()

    def test_probe_timeout_kills_when_terminate_does_not_stop_child(self) -> None:
        ok, procs, _ = self._run_with_fake_procs([([True, True], None)], timeout=7.5)
        self.assertFalse(ok)
        proc = procs[0]
        proc.start.assert_called_once_with()
        self.assertEqual(
            proc.join.call_args_list,
            [mock.call(timeout=7.5), mock.call(timeout=10.0), mock.call(timeout=5.0)],
        )
        proc.terminate.assert_called_once_with()
        proc.kill.assert_called_once_with()

    def test_probe_child_sets_cuda_device_order_and_prints_one_stderr_line_on_failure(self) -> None:
        class _Exited(BaseException):
            def __init__(self, code: int) -> None:
                self.code = code

        def fake_exit(code: int) -> None:
            raise _Exited(code)

        for label, gpu_id, mps_prefix, expected_visible, expected_pipe, expected_target in (
            ("pinned_gpu_mps", "3", "/tmp/nvidia-mps-", "0", "/tmp/nvidia-mps-3", "GPU 3"),  # noqa: S108  # literal /tmp fixture path, never opened
            ("pinned_gpu_no_mps", "3", None, "3", None, "GPU 3"),
            ("default_gpu", None, None, None, None, "GPU default"),
        ):
            with self.subTest(case=label, mode="success"):
                seen_env: list[tuple[str | None, str | None, str | None]] = []

                def fake_probe(
                    _: int,
                    env_log: list[tuple[str | None, str | None, str | None]] = seen_env,
                ) -> float:
                    env_log.append((
                        os.environ.get("CUDA_VISIBLE_DEVICES"),
                        os.environ.get("CUDA_MPS_PIPE_DIRECTORY"),
                        os.environ.get("CUDA_DEVICE_ORDER"),
                    ))
                    return 2.0

                clean_env = {
                    k: v for k, v in os.environ.items()
                    if k not in ("CUDA_VISIBLE_DEVICES", "CUDA_MPS_PIPE_DIRECTORY", "CUDA_DEVICE_ORDER")
                }
                stderr_buf = io.StringIO()
                with (
                    mock.patch.dict(os.environ, clean_env, clear=True),
                    mock.patch.object(torch.cuda, "is_initialized", return_value=False),
                    mock.patch.object(walkforward, "_cuda_probe", side_effect=fake_probe),
                    mock.patch.object(walkforward.os, "_exit", side_effect=fake_exit),
                    redirect_stderr(stderr_buf),
                    self.assertRaises(_Exited) as caught,
                ):
                    walkforward._run_cuda_probe_child(gpu_id, mps_prefix)
                self.assertEqual(caught.exception.code, 0)
                self.assertEqual(seen_env, [(expected_visible, expected_pipe, "PCI_BUS_ID")])
                self.assertEqual(stderr_buf.getvalue(), "")

            with self.subTest(case=label, mode="exception"):
                clean_env = {
                    k: v for k, v in os.environ.items()
                    if k not in ("CUDA_VISIBLE_DEVICES", "CUDA_MPS_PIPE_DIRECTORY", "CUDA_DEVICE_ORDER")
                }
                stderr_buf = io.StringIO()
                with (
                    mock.patch.dict(os.environ, clean_env, clear=True),
                    mock.patch.object(torch.cuda, "is_initialized", return_value=False),
                    mock.patch.object(walkforward, "_cuda_probe", side_effect=RuntimeError("driver reset\nline2")),
                    mock.patch.object(walkforward.os, "_exit", side_effect=fake_exit),
                    redirect_stderr(stderr_buf),
                    self.assertRaises(_Exited) as caught,
                ):
                    walkforward._run_cuda_probe_child(gpu_id, mps_prefix)
                self.assertEqual(caught.exception.code, 1)
                lines = stderr_buf.getvalue().splitlines()
                self.assertEqual(len(lines), 1, stderr_buf.getvalue())
                self.assertIn(expected_target, lines[0])
                self.assertIn("RuntimeError: driver reset", lines[0])

    def test_probe_child_wrong_result_exits_one_and_logs_expected_value(self) -> None:
        class _Exited(BaseException):
            def __init__(self, code: int) -> None:
                self.code = code

        def fake_exit(code: int) -> None:
            raise _Exited(code)

        clean_env = {
            k: v for k, v in os.environ.items()
            if k not in ("CUDA_VISIBLE_DEVICES", "CUDA_MPS_PIPE_DIRECTORY", "CUDA_DEVICE_ORDER")
        }
        stderr_buf = io.StringIO()
        with (
            mock.patch.dict(os.environ, clean_env, clear=True),
            mock.patch.object(torch.cuda, "is_initialized", return_value=False),
            mock.patch.object(walkforward, "_cuda_probe", return_value=1.0),
            mock.patch.object(walkforward.os, "_exit", side_effect=fake_exit),
            redirect_stderr(stderr_buf),
            self.assertRaises(_Exited) as caught,
        ):
            walkforward._run_cuda_probe_child("3", None)
        self.assertEqual(caught.exception.code, 1)
        self.assertEqual(
            stderr_buf.getvalue().splitlines(),
            ["CUDA probe failed on GPU 3: RuntimeError: CUDA probe returned 1.0, expected 2.0"],
        )

    def test_real_spawned_probe_child_exits_one_within_timeout_and_logs_exact_line(self) -> None:
        done = run_pool_script(
            """
import multiprocessing
ctx = multiprocessing.get_context("spawn")
proc = ctx.Process(target=walkforward._run_cuda_probe_child, args=("999", None))
proc.start()
proc.join(timeout=20.0)
alive = proc.is_alive()
if alive:
    proc.kill()
    proc.join(timeout=5.0)
print(json.dumps({"alive": alive, "exitcode": proc.exitcode}))
""",
            timeout=30,
            deterministic=True,
        )
        self.assertEqual(done.returncode, 0, done.stderr[-2000:])
        out = json.loads(done.stdout.strip().splitlines()[-1])
        self.assertFalse(out["alive"])
        self.assertEqual(out["exitcode"], 1)
        probe_lines = [
            line for line in done.stderr.splitlines() if "CUDA probe failed on GPU 999:" in line
        ]
        self.assertEqual(len(probe_lines), 1, done.stderr)
        self.assertRegex(
            probe_lines[0],
            r"^CUDA probe failed on GPU 999: (?:RuntimeError|AssertionError): \S+",
        )

    def test_outcome_preserves_original_error_when_exception_reducer_raises_oserror(self) -> None:
        class _UnpicklableError(Exception):
            def __reduce__(self) -> tuple[object, ...]:
                raise OSError("cannot serialize")

        def fail() -> object:
            raise _UnpicklableError("NVML unavailable")

        payload = walkforward._outcome(fail)
        with self.assertRaises(walkforward.WorkerError) as caught:
            walkforward._unwrap(payload)
        self.assertIn("NVML unavailable", str(caught.exception))
        self.assertTrue(walkforward._is_pool_infra_error(caught.exception))


if __name__ == "__main__":
    unittest.main()
