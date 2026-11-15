"""Tasks 3.1.2, 3.4.1: building the Arm 1 Granger graphs in forked worker processes (D-082).

The notebook fans the per-fold and per-(fold, horizon) work out through ``parallel_map``
and rebuilds nothing about the statistics: every regression, every fixed-b reference and
every BH pass still runs whole in one process, and the results come back in input order.
Each worker runs with one BLAS/OpenMP thread, asserted. Every fixed-b reference is built
before the fan-out into a read-only map, so a miss raises at once instead of computing in
whichever worker happened to reach it. ``EdgeSet`` cannot be pickled (it holds
``MappingProxyType`` views), so workers return tables, frames and plain data and the
parent builds every EdgeSet.
"""
from __future__ import annotations

import hashlib
import math
import os
import platform
import time
from collections.abc import Callable, Iterable, Mapping
from importlib.metadata import version
from typing import TypeVar

import numpy as np
import numpy.typing as npt
import pandas as pd
from threadpoolctl import threadpool_info, threadpool_limits

from abacus_core.model.walkforward import map_forked

_T = TypeVar("_T")
_R = TypeVar("_R")
Key = tuple[int, int]
Ref = npt.NDArray[np.float64]

CGROUP_DIR = "/sys/fs/cgroup"
HEADROOM_BYTES = 4 * 2**30
# ponytail: one budget for every fan-out; a per-stage budget only if a small-RAM box needs one.
# Measured 2026-11-08 in the project image (arm64, forked workers, /proc/self/smaps_rollup
# Private_Clean + Private_Dirty, peak minus at-fork): the two largest fixed-b builds 169 MiB, one
# fold's families 56 MiB, one E-LEAK fold 86 MiB. 256 MiB is 1.5x the largest. Private growth, not
# RSS, which counts the pages a worker shares with the parent.
GRAPH_TASK_PEAK_BYTES = 256 * 2**20
# ponytail: an estimate, not a measurement (no GPU here to measure a CUDA context); measure on the box and replace.
FIT_WORKER_BYTES = 2 * 2**30
THREAD_ENV = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")
TABLE_COLUMNS = (
    "fold_id", "h", "cause", "effect", "status", "n_obs", "df_resid", "reference",
    "stat_primary", "p_raw", "stat", "wald", "p_F", "stat_ols", "p_ols",
)


def _cgroup_text(cgroup_dir: str, name: str) -> str | None:
    try:
        with open(os.path.join(cgroup_dir, name), encoding="ascii") as handle:
            return handle.read().strip()
    except OSError:
        return None


def usable_cpus(cgroup_dir: str = CGROUP_DIR) -> int:
    """CPUs this process may run on: the affinity mask, or a lower cgroup ``cpu.max`` quota."""
    try:
        count = len(os.sched_getaffinity(0))
    except AttributeError:
        count = os.cpu_count() or 1
    quota = _cgroup_text(cgroup_dir, "cpu.max")
    if quota is not None:
        parts = quota.split()
        if len(parts) == 2 and parts[0] != "max":
            try:
                count = min(count, max(1, math.ceil(int(parts[0]) / int(parts[1]))))
            except (ValueError, ZeroDivisionError):
                pass
    return count


def _available_bytes(meminfo: str, cgroup_dir: str) -> int | None:
    """The smaller of MemAvailable and the container's remaining limit; ``None`` when neither is readable."""
    found: list[int] = []
    try:
        with open(meminfo, encoding="ascii") as handle:
            for line in handle:
                if line.startswith("MemAvailable:"):
                    found.append(int(line.split()[1]) * 1024)
    except (OSError, ValueError, IndexError):
        pass
    limit, current = _cgroup_text(cgroup_dir, "memory.max"), _cgroup_text(cgroup_dir, "memory.current")
    if limit is not None and current is not None and limit != "max":
        try:
            found.append(int(limit) - int(current))
        except ValueError:
            pass
    return min(found) if found else None


def _positive_int_env(env: Mapping[str, str], name: str) -> int | None:
    raw = env.get(name)
    if raw is None:
        return None
    try:
        value = int(raw)
    except ValueError:
        value = 0
    if value < 1:
        raise ValueError(f"{name} must be a positive integer, got {raw!r}")
    return value


def _cap_by_ram(wanted: int, per_worker: int, label: str, meminfo: str, cgroup_dir: str) -> int:
    """``wanted``, or fewer workers if the available memory (less headroom) cannot hold them; never below 1."""
    available = _available_bytes(meminfo, cgroup_dir)
    if available is None:
        return wanted
    capped = max(1, (available - HEADROOM_BYTES) // per_worker)
    if capped < wanted:
        print(f"{label} capped {wanted}->{capped} by RAM")
        return capped
    return wanted


def graph_workers(environ: Mapping[str, str] | None = None, meminfo: str = "/proc/meminfo",
                  cgroup_dir: str = CGROUP_DIR) -> int:
    """Worker count: ``ABACUS_GRAPH_WORKERS`` or usable CPUs - 1, capped by memory, never below 1.

    A positive integer in the environment, else ``ValueError``. The cap is printed, never silent.
    """
    env = os.environ if environ is None else environ
    wanted = _positive_int_env(env, "ABACUS_GRAPH_WORKERS") or max(1, usable_cpus(cgroup_dir) - 1)
    return _cap_by_ram(wanted, GRAPH_TASK_PEAK_BYTES, "graph_workers", meminfo, cgroup_dir)


def fit_workers(environ: Mapping[str, str] | None = None, meminfo: str = "/proc/meminfo",
                cgroup_dir: str = CGROUP_DIR) -> int:
    """6a.EXE fit workers: ``ABACUS_6A_WORKERS`` or min(6, usable CPUs), capped by memory, never below 1.

    Each fit worker holds its own torch (about 270 MiB on a CPU) and, for a spawned CUDA worker, a CUDA
    context, plus the inputs of the groups in flight. The cap is printed, never silent.
    """
    env = os.environ if environ is None else environ
    wanted = _positive_int_env(env, "ABACUS_6A_WORKERS") or min(6, usable_cpus(cgroup_dir))
    return _cap_by_ram(wanted, FIT_WORKER_BYTES, "fit_workers", meminfo, cgroup_dir)


def assert_single_thread() -> None:
    """G1: every BLAS/OpenMP pool in this process runs one thread."""
    for pool in threadpool_info():
        if pool["num_threads"] != 1:
            raise AssertionError(f"{pool['internal_api']} at {pool['filepath']} runs {pool['num_threads']} threads")


def parallel_map(fn: Callable[[_T], _R], items: Iterable[_T], workers: int) -> list[_R]:
    """``[fn(item) for item in items]`` in input order, forked when ``workers > 1`` (G1, G3).

    Each call runs with one thread per pool. A worker's exception re-raises here at that item,
    in input order, so the first failure is the one a serial run would have met.
    """
    def task(item: _T) -> _R:
        with threadpool_limits(1):
            assert_single_thread()
            return fn(item)

    return list(map_forked(task, items, workers, device="cpu"))


class KeyRecorder:
    """A discovery ``ref_cache``: claims every key and records the ones the code reads."""

    def __init__(self) -> None:
        self.keys: set[Key] = set()

    def __contains__(self, key: object) -> bool:
        return True

    def __getitem__(self, key: Key) -> Ref:
        self.keys.add((int(key[0]), int(key[1])))
        return np.zeros(1)


class FrozenRefs(dict[Key, Ref]):
    """G2: the fixed-b references, read-only. A miss raises before anything is computed."""

    def __contains__(self, key: object) -> bool:
        return True

    def __missing__(self, key: Key) -> Ref:
        raise KeyError(f"fixed-b key {key} not precomputed")

    def __setitem__(self, key: Key, value: Ref) -> None:
        raise KeyError(f"fixed-b key {key} not precomputed")

    def get(self, key: Key, default: object = None) -> Ref:
        return self[key]

    def __reduce__(self) -> tuple[type[FrozenRefs], tuple[dict[Key, Ref]]]:
        return FrozenRefs, (dict(self),)


def build_fixedb_refs(keys: Iterable[Key], reference_fn: Callable[[int, int], Ref], workers: int,
                      existing: Mapping[Key, Ref], verify: Iterable[Key] = ()) -> FrozenRefs:
    """``existing`` plus every missing key, built in workers; keys in ``verify`` are rebuilt and compared.

    The result is a ``FrozenRefs`` holding its keys in sorted order. A ``verify`` key whose
    worker-built reference differs from the parent's raises ``STOP-312-FIXEDB``.
    """
    have = {(int(n), int(L)): ref for (n, L), ref in existing.items()}
    checks = {(int(n), int(L)) for n, L in verify}
    missing_checks = checks - have.keys()
    if missing_checks:
        raise KeyError(f"cannot verify keys that are not in existing: {sorted(missing_checks)}")
    todo = ({(int(n), int(L)) for n, L in keys} - have.keys()) | checks
    # ponytail: largest first so the long builds start early; a cost model only if the tail dominates
    order = sorted(todo, key=lambda key: (key[0] * (key[1] + 1), key), reverse=True)
    built = parallel_map(lambda key: reference_fn(key[0], key[1]), order, workers)
    for key, ref in zip(order, built, strict=True):
        if key in checks:
            if not np.array_equal(ref, have[key]):
                raise AssertionError(f"STOP-312-FIXEDB worker-built reference {key} differs from the parent's")
        else:
            have[key] = ref
    return FrozenRefs(sorted(have.items(), key=lambda item: item[0]))


def fixedb_digest(refs: Mapping[Key, Ref]) -> str:
    """SHA-256 over the sorted keys and each reference's bytes (a printed diagnostic, never pinned)."""
    digest = hashlib.sha256()
    for key, ref in sorted(((int(n), int(L)), r) for (n, L), r in refs.items()):
        array = np.ascontiguousarray(ref, dtype=np.float64)
        digest.update(f"{key[0]},{key[1]},{array.size}\n".encode("ascii"))
        digest.update(array.tobytes())
    return digest.hexdigest()


def _token(value: object) -> str:
    if isinstance(value, (int, float, np.integer, np.floating)):
        return float(value).hex()
    return str(value)


def tables_digest(results: Mapping[Key, pd.DataFrame]) -> str:
    """G4: SHA-256 over every cell of every Granger table, floats by ``float.hex``, in key then row order.

    A diagnostic: printed, compared between the two builds of one run, never pinned. It sees
    what ``EDGES_DIGEST`` cannot, a change in a p-value that moves no edge.
    """
    digest = hashlib.sha256()
    for (fold_id, h), table in sorted(((int(f), int(k)), t) for (f, k), t in results.items()):
        if tuple(table.columns) != TABLE_COLUMNS:
            raise ValueError(f"unexpected Granger table columns: {tuple(table.columns)}")
        digest.update(f"{fold_id},{h},{len(table)}\n".encode("ascii"))
        for row in table.itertuples(index=False, name=None):
            digest.update(("\t".join(_token(cell) for cell in row) + "\n").encode("utf-8"))
    return digest.hexdigest()


def environment_record() -> dict[str, object]:
    """G6: the libraries and thread pools that produced the digests, so a cross-machine mismatch is attributable."""
    return {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "scipy": version("scipy"),
        "statsmodels": version("statsmodels"),
        "pandas": pd.__version__,
        "machine": platform.machine(),
        "thread_env": {name: os.environ.get(name) for name in THREAD_ENV},
        "cpu_max": _cgroup_text(CGROUP_DIR, "cpu.max"),
        "usable_cpus": usable_cpus(),
        "pools": [
            {key: pool.get(key) for key in ("internal_api", "architecture", "version", "filepath", "num_threads")}
            for pool in threadpool_info()
        ],
    }


def pass2_plan(n_folds: int, workers: int) -> tuple[list[int], int]:
    """G5: the second build runs the folds in reverse order at half the workers (never the same count when W > 1)."""
    return list(reversed(range(n_folds))), max(1, workers // 2)


def graph_wall(stage: str, started: float) -> float:
    """Print the seconds since ``started`` for ``stage`` and return the clock for the next stage."""
    now = time.perf_counter()
    print(f"graph_wall stage={stage} seconds={now - started:.1f}")
    return now
