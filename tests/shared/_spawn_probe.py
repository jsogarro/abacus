"""Top-level functions for spawned-pool tests: a spawned worker imports them by name, which a ``python -c`` script's own functions cannot be."""
from __future__ import annotations

import json
import multiprocessing
import os
import subprocess
import sys
import time
from collections.abc import Mapping
from pathlib import Path

import torch

_POOL_SCRIPT = """
import json, multiprocessing, os, pickle, sys, tempfile, time, torch
from pathlib import Path
sys.path[:0] = json.loads(sys.argv[1])
import _spawn_probe as probe
from abacus_core.model import walkforward
"""

_DETERMINISTIC_PREAMBLE = """
torch.use_deterministic_algorithms(True)
torch.set_num_threads(1)
"""


def run_pool_script(
    body: str,
    *,
    env: Mapping[str, str | None] | None = None,
    timeout: float = 240,
    deterministic: bool = False,
) -> subprocess.CompletedProcess[str]:
    """Run ``body`` in a fresh ``python -c`` process with ABACUS_* and CUDA visibility env scrubbed."""
    merged = {
        key: value
        for key, value in os.environ.items()
        if not key.startswith("ABACUS_")
        and key not in ("CUDA_VISIBLE_DEVICES", "CUDA_MPS_PIPE_DIRECTORY", "CUDA_DEVICE_ORDER")
    }
    for key, value in (env or {}).items():
        if value is None:
            merged.pop(key, None)
        else:
            merged[key] = value
    preamble = _POOL_SCRIPT + (_DETERMINISTIC_PREAMBLE if deterministic else "")
    return subprocess.run(
        [sys.executable, "-c", preamble + body, json.dumps(sys.path)],
        capture_output=True,
        text=True,
        check=False,
        timeout=timeout,
        env=merged,
    )


class TwoArgError(Exception):
    """An exception whose ``__init__`` takes other arguments than the message it passes on, as ``SnapshotError`` does."""

    def __init__(self, code: str, role: str) -> None:
        super().__init__(f"snapshot {code} ({role})")


class PrefixedError(Exception):
    """A one-argument exception that adds a prefix, as ``DeliveryError`` does; a plain unpickle prefixes it twice."""

    def __init__(self, code: str) -> None:
        super().__init__(f"delivery: {code}")


def where(_: object) -> tuple[str, int, int]:
    return multiprocessing.get_start_method(), os.getpid(), torch.get_num_threads()


def raise_for(item: int) -> int:
    if item == 0:
        raise TwoArgError("CSV", "master")
    if item == 1:
        raise PrefixedError("late")
    if item == 2:
        raise ValueError("plain")
    return item


def _note_pid() -> None:
    (Path(os.environ["SPAWN_PROBE_LOG"]) / f"{os.getpid()}.pid").write_text("x")


def hold(item: int) -> int:
    """Record this worker's pid under ``$SPAWN_PROBE_LOG``; item 0 fails soon, the rest sit for a long time."""
    _note_pid()
    if item == 0:
        time.sleep(1)
        raise RuntimeError("the head fails")
    time.sleep(int(os.environ["SPAWN_PROBE_SLEEP"]))
    return item


def where_then_hold(item: int) -> int:
    """Record the pid; item 0 returns at once, the rest sit for a long time."""
    _note_pid()
    if item != 0:
        time.sleep(int(os.environ["SPAWN_PROBE_SLEEP"]))
    return item


def die(item: int) -> int:
    os._exit(1)


def gpu_env(delay: float) -> tuple[int, str | None, str | None]:
    if delay > 0:
        time.sleep(delay)
    return (
        os.getpid(),
        os.environ.get("CUDA_VISIBLE_DEVICES"),
        os.environ.get("CUDA_MPS_PIPE_DIRECTORY"),
    )


def gpu_env_barrier(item: tuple[str, int]) -> tuple[int, str | None, str | None]:
    """Wait until every worker in the pool has started, then return its pid and GPU/MPS env."""
    marker_dir, expected = item
    root = Path(marker_dir)
    (root / f"{os.getpid()}.ready").write_text("1")
    deadline = time.monotonic() + 30.0
    while len(list(root.glob("*.ready"))) < expected and time.monotonic() < deadline:
        time.sleep(0.05)
    return (
        os.getpid(),
        os.environ.get("CUDA_VISIBLE_DEVICES"),
        os.environ.get("CUDA_MPS_PIPE_DIRECTORY"),
    )


def gpu_env_order(item: tuple[str, int]) -> tuple[int, str | None, str | None]:
    """Barrier-synced worker returning (pid, CUDA_VISIBLE_DEVICES, CUDA_DEVICE_ORDER)."""
    pid, visible, _ = gpu_env_barrier(item)
    return pid, visible, os.environ.get("CUDA_DEVICE_ORDER")


def read_shared(item: int) -> tuple[object, int]:
    from abacus_core.model import walkforward

    return walkforward._spawned_shared(), item


def _record_call(state_dir: Path, item: int) -> int:
    """Create one unique marker file per call to ``item`` and return the 1-based attempt number."""
    attempt = 1
    while True:
        marker = state_dir / f"call_{item}_{attempt}.mark"
        try:
            fd = os.open(str(marker), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            attempt += 1
        else:
            os.close(fd)
            return attempt


def _wait_marker(path: Path, timeout: float = 30.0) -> None:
    deadline = time.monotonic() + timeout
    while not path.exists() and time.monotonic() < deadline:
        time.sleep(0.02)


def rebuild_worker(
    item: tuple[str, int, str, int, int | None],
) -> tuple[int, int, object, str | None, str | None]:
    """Worker for T9 rebuild tests: count attempts, inject failure for ``fail_times``, then return result + env."""
    from abacus_core.model import walkforward

    state_dir_str, index, mode, fail_times, wait_for_yielded = item
    state_dir = Path(state_dir_str)
    attempt = _record_call(state_dir, index)
    if wait_for_yielded is not None and attempt <= fail_times:
        _wait_marker(state_dir / f"yielded_{wait_for_yielded}.mark")
    if attempt <= fail_times:
        if mode == "nvml":
            raise RuntimeError("Can't initialize NVML")
        if mode == "cuda_unavail":
            raise RuntimeError("Found no CUDA-capable device")
        if mode == "non_infra":
            raise ValueError("bad fold input")
        if mode == "exit":
            os._exit(1)
    shared = walkforward._spawned_shared() if walkforward._worker_shared is not walkforward._NO_SHARED else None
    return (
        index * 10,
        os.getpid(),
        shared,
        os.environ.get("CUDA_VISIBLE_DEVICES"),
        os.environ.get("CUDA_MPS_PIPE_DIRECTORY"),
    )


def fake_cuda_probe_child(gpu_id: str | None, mps_pipe_prefix: str | None) -> None:
    """Spawned-child stand-in for ``_run_cuda_probe_child``: record PID/GPU and fail on one configured GPU id."""
    out_dir = Path(os.environ["ABACUS_FAKE_PROBE_DIR"])
    tag = "none" if gpu_id is None else gpu_id
    (out_dir / f"{os.getpid()}_{tag}.json").write_text(
        json.dumps({"pid": os.getpid(), "gpu_id": gpu_id, "mps_pipe_prefix": mps_pipe_prefix})
    )
    fail_gpu = os.environ.get("ABACUS_FAKE_PROBE_FAIL_GPU")
    os._exit(1 if fail_gpu and gpu_id == fail_gpu else 0)



