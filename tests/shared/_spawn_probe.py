"""Top-level functions for spawned-pool tests: a spawned worker imports them by name, which a ``python -c`` script's own functions cannot be."""
import multiprocessing
import os
import time
from pathlib import Path

import torch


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


def read_shared(item: int) -> tuple[object, int]:
    from abacus_core.model import walkforward

    return walkforward._spawned_shared(), item


