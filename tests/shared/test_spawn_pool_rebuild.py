"""Tests for spawned-pool rebuild-once recovery on BrokenProcessPool and CUDA/NVML infra errors (T9)."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import torch
from abacus_core.model import walkforward

_POOL_SCRIPT = """
import json, os, sys, tempfile, time, torch
from pathlib import Path
sys.path[:0] = json.loads(sys.argv[1])
import _spawn_probe as probe
from abacus_core.model import walkforward
torch.use_deterministic_algorithms(True)
torch.set_num_threads(1)
"""


def _run_pool_script(
    body: str,
    *,
    env: dict[str, str | None] | None = None,
    timeout: float = 120,
) -> subprocess.CompletedProcess[str]:
    merged = dict(os.environ)
    for key in ("ABACUS_WORKER_GPUS", "ABACUS_MPS_PIPE_PREFIX", "CUDA_VISIBLE_DEVICES", "CUDA_MPS_PIPE_DIRECTORY"):
        merged.pop(key, None)
    for key, value in (env or {}).items():
        if value is None:
            merged.pop(key, None)
        else:
            merged[key] = value
    return subprocess.run(
        [sys.executable, "-c", _POOL_SCRIPT + body, json.dumps(sys.path)],
        capture_output=True,
        text=True,
        check=False,
        timeout=timeout,
        env=merged,
    )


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
walkforward._probe_cuda_spawned = lambda *a, **kw: (probe_calls.append((a, kw)), True)[1]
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
    "probe_calls": len(probe_calls),
}}))
""",
                env={"ABACUS_WORKER_GPUS": "2,5", "ABACUS_MPS_PIPE_PREFIX": "/tmp/nvidia-mps-"},
            )
            self.assertEqual(done.returncode, 0, done.stderr[-2000:])
            out = json.loads(done.stdout.strip().splitlines()[-1])
            results = out["results"]
            self.assertEqual([r[0] for r in results], out["clean"])
            self.assertEqual([r[0] for r in results], [0, 10, 20, 30, 40, 50])
            self.assertEqual(out["probe_calls"], 1)
            # Shared payload and GPU/MPS pinning survive the rebuild on every item.
            for row in results:
                self.assertEqual(row[2], {"tag": "rebuild-shared", "vals": [1, 2, 3]})
                self.assertIn(row[3], ("2", "5"))
                self.assertEqual(row[4], f"/tmp/nvidia-mps-{row[3]}")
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
state_dir = Path({tmp!r})
probe_calls = []
walkforward._probe_cuda_spawned = lambda *a, **kw: (probe_calls.append(1), True)[1]
def lazy():
    for i in range(6):
        if i == 5:
            # Wait until item 2 has already exited and broken the pool before yielding item 5.
            deadline = time.monotonic() + 30.0
            while not (state_dir / "call_2_1.mark").exists() and time.monotonic() < deadline:
                time.sleep(0.02)
            time.sleep(1.5)
        yield (str(state_dir), i, "exit" if i == 2 else "ok", 1 if i == 2 else 0, 1 if i == 2 else None)

results = []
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
            self.assertEqual(out["raised"], ["RuntimeError", "Can't initialize NVML"])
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


if __name__ == "__main__":
    unittest.main()
